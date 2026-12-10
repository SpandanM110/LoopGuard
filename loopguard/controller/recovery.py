"""Safety controller enforcing validated decisions, atomic idempotency, and audit logging."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Literal

from loopguard.controller.validator import PolicyValidator, SafetyConfig, ValidationResult
from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import (
    ProgressFeatures,
    RecoveryAction,
    RecoveryDecision,
    ToolRiskLevel,
    Trajectory,
)

IdempotencyState = Literal["UNSEEN", "IN_FLIGHT", "SUCCEEDED", "FAILED", "IN_DOUBT"]


class InMemoryIdempotencyStore:
    """Thread-safe atomic reservation store (UNSEEN -> IN_FLIGHT -> SUCCEEDED/FAILED/IN_DOUBT)."""

    def __init__(self) -> None:
        self._states: dict[str, IdempotencyState] = {}
        self._lock = threading.Lock()

    def reserve(self, fingerprint: str) -> bool:
        """Atomically reserve an unseen or definitively failed fingerprint."""
        with self._lock:
            state = self._states.get(fingerprint, "UNSEEN")
            if state in ("IN_FLIGHT", "SUCCEEDED", "IN_DOUBT"):
                return False
            self._states[fingerprint] = "IN_FLIGHT"
            return True

    def complete(self, fingerprint: str, succeeded: bool, uncertain: bool = False) -> bool:
        """Mark an IN_FLIGHT reservation as SUCCEEDED, IN_DOUBT, or FAILED (no-op if not IN_FLIGHT)."""
        with self._lock:
            if self._states.get(fingerprint) != "IN_FLIGHT":
                return False
            if uncertain:
                self._states[fingerprint] = "IN_DOUBT"
            else:
                self._states[fingerprint] = "SUCCEEDED" if succeeded else "FAILED"
            return True

    def reconcile(self, fingerprint: str, succeeded: bool) -> bool:
        """Explicitly reconcile an IN_DOUBT operation after external verification."""
        with self._lock:
            if self._states.get(fingerprint) not in ("IN_DOUBT", "IN_FLIGHT"):
                return False
            self._states[fingerprint] = "SUCCEEDED" if succeeded else "FAILED"
            return True

    def get_state(self, fingerprint: str) -> IdempotencyState:
        with self._lock:
            return self._states.get(fingerprint, "UNSEEN")


class SQLiteIdempotencyStore:
    """Durable SQLite-backed atomic reservation store using explicit BEGIN IMMEDIATE."""

    def __init__(self, db_path: str | Path = ".loopguard_idempotency.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS idempotency (fingerprint TEXT PRIMARY KEY, state TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, isolation_level=None, timeout=15.0)

    def reserve(self, fingerprint: str) -> bool:
        """Acquire write lock via BEGIN IMMEDIATE before reading state."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT state FROM idempotency WHERE fingerprint = ?", (fingerprint,)
                ).fetchone()
                if row is not None and row[0] in ("IN_FLIGHT", "SUCCEEDED", "IN_DOUBT"):
                    conn.execute("ROLLBACK")
                    return False
                conn.execute(
                    "INSERT INTO idempotency(fingerprint, state) VALUES(?, 'IN_FLIGHT') "
                    "ON CONFLICT(fingerprint) DO UPDATE SET state = 'IN_FLIGHT'",
                    (fingerprint,),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def complete(self, fingerprint: str, succeeded: bool, uncertain: bool = False) -> bool:
        """Transition ONLY from IN_FLIGHT -> SUCCEEDED/IN_DOUBT/FAILED so stale completions cannot overwrite."""
        final_state: IdempotencyState = (
            "IN_DOUBT" if uncertain else ("SUCCEEDED" if succeeded else "FAILED")
        )
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    "UPDATE idempotency SET state = ? WHERE fingerprint = ? AND state = 'IN_FLIGHT'",
                    (final_state, fingerprint),
                )
                changed = cur.rowcount > 0
                conn.execute("COMMIT")
                return changed
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def reconcile(self, fingerprint: str, succeeded: bool) -> bool:
        """Explicitly reconcile an IN_DOUBT operation after external verification."""
        final_state: IdempotencyState = "SUCCEEDED" if succeeded else "FAILED"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    "UPDATE idempotency SET state = ? WHERE fingerprint = ? AND state IN ('IN_DOUBT', 'IN_FLIGHT')",
                    (final_state, fingerprint),
                )
                changed = cur.rowcount > 0
                conn.execute("COMMIT")
                return changed
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_state(self, fingerprint: str) -> IdempotencyState:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT state FROM idempotency WHERE fingerprint = ?", (fingerprint,)
                ).fetchone()
                return row[0] if row is not None else "UNSEEN"  # type: ignore[return-value]
            finally:
                conn.close()


class SafetyController:
    """Wraps PolicyValidator with exception-safe inference, fail-closed auth, schema validation, and atomic idempotency."""

    def __init__(
        self,
        config: SafetyConfig | None = None,
        approved_tools: set[str] | None = None,
        tool_risk_levels: dict[str, ToolRiskLevel] | None = None,
        strict_tool_authorization: bool = True,
        idempotency_store: InMemoryIdempotencyStore | SQLiteIdempotencyStore | None = None,
        tool_arg_schemas: dict[str, Any] | None = None,
        require_tool_arg_schemas: bool = False,
        strict_arg_types: bool = False,
    ) -> None:
        self.config = config or SafetyConfig()
        self.validator = PolicyValidator(self.config)
        self.approved_tools = approved_tools
        self.tool_risk_levels = tool_risk_levels or {}
        self.strict_tool_authorization = strict_tool_authorization
        self.idempotency_store = idempotency_store or InMemoryIdempotencyStore()
        self.tool_arg_schemas = tool_arg_schemas or {}
        self.require_tool_arg_schemas = require_tool_arg_schemas
        self.strict_arg_types = strict_arg_types
        self._lock = threading.Lock()
        self.audit_log: list[dict[str, Any]] = []

    def normalize_and_validate_tool_arguments(
        self, tool_name: str, arguments: Any, strict_types: bool | None = None
    ) -> tuple[bool, dict[str, Any], str | None]:
        """Validate and normalize tool arguments, returning the exact dict to execute."""
        if not isinstance(arguments, dict):
            return False, {}, "Tool arguments must be a dictionary"
        schema = self.tool_arg_schemas.get(tool_name)
        if schema is None:
            if self.require_tool_arg_schemas:
                return False, {}, f"Missing required argument schema for tool '{tool_name}'"
            return True, dict(arguments), None
        use_strict = self.strict_arg_types if strict_types is None else strict_types
        # Pydantic BaseModel class support
        if isinstance(schema, type) and hasattr(schema, "model_validate"):
            try:
                validated_model = schema.model_validate(arguments, strict=use_strict)
                return True, validated_model.model_dump(), None
            except Exception as exc:
                return False, {}, f"Argument schema validation failed: {exc}"
        if isinstance(schema, dict):
            required = schema.get("required", [])
            for req in required:
                if req not in arguments or arguments[req] is None or arguments[req] == "":
                    return False, {}, f"Missing or empty required argument: {req}"
            allowed = schema.get("allowed_keys")
            if allowed is not None:
                extra = set(arguments.keys()) - set(allowed)
                if extra:
                    return False, {}, f"Unexpected arguments: {sorted(extra)}"
            types_map: dict[str, Any] = schema.get("types", {})
            for key, expected_type in types_map.items():
                if key in arguments:
                    val = arguments[key]
                    # Reject Python bool->int subtype coercion unless bool is explicitly expected
                    bool_expected = (
                        expected_type is bool
                        or (isinstance(expected_type, tuple) and bool in expected_type)
                    )
                    if isinstance(val, bool) and not bool_expected:
                        return False, {}, f"Invalid type for argument '{key}': bool not accepted as {expected_type}"
                    if not isinstance(val, expected_type):
                        return False, {}, f"Invalid type for argument '{key}'"
            return True, dict(arguments), None
        return True, dict(arguments), None

    def validate_tool_arguments(self, tool_name: str, arguments: Any) -> tuple[bool, str | None]:
        """Backward-compatible boolean wrapper around normalize_and_validate_tool_arguments."""
        ok, _, err = self.normalize_and_validate_tool_arguments(tool_name, arguments)
        return ok, err

    @staticmethod
    def max_risk(pre_risk: ToolRiskLevel, reported_risk: ToolRiskLevel) -> ToolRiskLevel:
        """Prevent untrusted executor responses from lowering pre-execution risk classification."""
        order: dict[ToolRiskLevel, int] = {"low": 0, "medium": 1, "high": 2, "destructive": 3}
        return pre_risk if order.get(pre_risk, 2) >= order.get(reported_risk, 0) else reported_risk

    def get_tool_risk(self, tool_name: str) -> ToolRiskLevel:
        """Return pre-execution risk classification; unknown tools fail closed as 'high'."""
        return self.tool_risk_levels.get(tool_name, "high")

    def is_tool_authorized(self, tool_name: str) -> bool:
        """Check tool authorization. Fails closed in strict_tool_authorization mode."""
        if self.strict_tool_authorization:
            if self.approved_tools is None or tool_name not in self.approved_tools:
                return False
            if tool_name not in self.tool_risk_levels:
                return False
            return True
        if self.approved_tools is not None:
            return tool_name in self.approved_tools
        return True

    def evaluate_policy_safely(
        self,
        policy: RecoveryPolicy,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
    ) -> ValidationResult:
        """Invoke a policy safely and validate its output, failing closed on errors."""
        raw_decision: RecoveryDecision | None = None
        inference_error: str | None = None

        try:
            raw_decision = policy.decide(
                task=task,
                trajectory=trajectory,
                features=features,
                available_actions=available_actions,
            )
        except Exception as exc:
            inference_error = str(exc)

        if inference_error is not None:
            result = self.validator.validate(
                decision=None,
                features=features,
                available_actions=available_actions,
                approved_tools=self.approved_tools,
            )
            result.violations.insert(0, f"Policy inference exception: {inference_error}")
        else:
            result = self.validator.validate(
                decision=raw_decision,
                features=features,
                available_actions=available_actions,
                approved_tools=self.approved_tools,
            )

        with self._lock:
            self.audit_log.append(
                {
                    "task_id": trajectory.task_id,
                    "step": len(trajectory.events),
                    "raw_action": raw_decision.action if isinstance(raw_decision, RecoveryDecision) else None,
                    "approved_action": result.approved_decision.action,
                    "is_valid": result.is_valid,
                    "fallback_applied": result.fallback_applied,
                    "violations": result.violations,
                }
            )
        return result

    @staticmethod
    def _call_fingerprint(tool_name: str, arguments: dict[str, Any]) -> str:
        payload = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_idempotency_key(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Return deterministic idempotency key for downstream service propagation."""
        return f"lg_{self._call_fingerprint(tool_name, arguments)}"

    def reserve_tool_execution(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        risk_level: ToolRiskLevel,
    ) -> bool:
        """Atomically reserve a non-low-risk tool call (UNSEEN -> IN_FLIGHT)."""
        if risk_level == "low":
            return True
        fp = self._call_fingerprint(tool_name, arguments)
        return self.idempotency_store.reserve(fp)

    def complete_tool_execution(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        risk_level: ToolRiskLevel,
        error: str | None,
        uncertain: bool = False,
    ) -> None:
        """Transition an in-flight non-low-risk tool call to SUCCEEDED, IN_DOUBT, or FAILED."""
        if risk_level == "low":
            return
        fp = self._call_fingerprint(tool_name, arguments)
        self.idempotency_store.complete(fp, succeeded=(error is None), uncertain=uncertain)

    def can_execute_tool(self, tool_name: str, arguments: dict[str, Any], risk_level: ToolRiskLevel) -> bool:
        if risk_level == "low":
            return True
        fp = self._call_fingerprint(tool_name, arguments)
        return self.idempotency_store.get_state(fp) not in ("IN_FLIGHT", "SUCCEEDED", "IN_DOUBT")

    def record_tool_outcome(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        risk_level: ToolRiskLevel,
        error: str | None,
        uncertain: bool = False,
    ) -> None:
        self.complete_tool_execution(tool_name, arguments, risk_level, error, uncertain=uncertain)
