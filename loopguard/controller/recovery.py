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

IdempotencyState = Literal["UNSEEN", "IN_FLIGHT", "SUCCEEDED", "FAILED"]


class InMemoryIdempotencyStore:
    """Thread-safe atomic reservation store (UNSEEN -> IN_FLIGHT -> SUCCEEDED/FAILED)."""

    def __init__(self) -> None:
        self._states: dict[str, IdempotencyState] = {}
        self._lock = threading.Lock()

    def reserve(self, fingerprint: str) -> bool:
        """Atomically reserve an unseen or previously failed fingerprint."""
        with self._lock:
            state = self._states.get(fingerprint, "UNSEEN")
            if state in ("IN_FLIGHT", "SUCCEEDED"):
                return False
            self._states[fingerprint] = "IN_FLIGHT"
            return True

    def complete(self, fingerprint: str, succeeded: bool) -> None:
        """Mark an in-flight reservation as SUCCEEDED or FAILED."""
        with self._lock:
            self._states[fingerprint] = "SUCCEEDED" if succeeded else "FAILED"

    def get_state(self, fingerprint: str) -> IdempotencyState:
        with self._lock:
            return self._states.get(fingerprint, "UNSEEN")


class SQLiteIdempotencyStore:
    """Durable SQLite-backed atomic reservation store shared across restarts."""

    def __init__(self, db_path: str | Path = ".loopguard_idempotency.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS idempotency (fingerprint TEXT PRIMARY KEY, state TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, isolation_level="IMMEDIATE")

    def reserve(self, fingerprint: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT state FROM idempotency WHERE fingerprint = ?", (fingerprint,)
            ).fetchone()
            if row is not None and row[0] in ("IN_FLIGHT", "SUCCEEDED"):
                return False
            conn.execute(
                "INSERT INTO idempotency(fingerprint, state) VALUES(?, 'IN_FLIGHT') "
                "ON CONFLICT(fingerprint) DO UPDATE SET state = 'IN_FLIGHT'",
                (fingerprint,),
            )
            return True

    def complete(self, fingerprint: str, succeeded: bool) -> None:
        final_state = "SUCCEEDED" if succeeded else "FAILED"
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO idempotency(fingerprint, state) VALUES(?, ?) "
                "ON CONFLICT(fingerprint) DO UPDATE SET state = ?",
                (fingerprint, final_state, final_state),
            )

    def get_state(self, fingerprint: str) -> IdempotencyState:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT state FROM idempotency WHERE fingerprint = ?", (fingerprint,)
            ).fetchone()
            return row[0] if row is not None else "UNSEEN"  # type: ignore[return-value]


class SafetyController:
    """Wraps PolicyValidator with exception-safe inference, fail-closed auth, and atomic idempotency."""

    def __init__(
        self,
        config: SafetyConfig | None = None,
        approved_tools: set[str] | None = None,
        tool_risk_levels: dict[str, ToolRiskLevel] | None = None,
        strict_tool_authorization: bool = True,
        idempotency_store: InMemoryIdempotencyStore | SQLiteIdempotencyStore | None = None,
    ) -> None:
        self.config = config or SafetyConfig()
        self.validator = PolicyValidator(self.config)
        self.approved_tools = approved_tools
        self.tool_risk_levels = tool_risk_levels or {}
        self.strict_tool_authorization = strict_tool_authorization
        self.idempotency_store = idempotency_store or InMemoryIdempotencyStore()
        self._lock = threading.Lock()
        self.audit_log: list[dict[str, Any]] = []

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
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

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
    ) -> None:
        """Transition an in-flight non-low-risk tool call to SUCCEEDED or FAILED."""
        if risk_level == "low":
            return
        fp = self._call_fingerprint(tool_name, arguments)
        self.idempotency_store.complete(fp, succeeded=(error is None))

    # Backwards-compatible aliases
    def can_execute_tool(self, tool_name: str, arguments: dict[str, Any], risk_level: ToolRiskLevel) -> bool:
        if risk_level == "low":
            return True
        fp = self._call_fingerprint(tool_name, arguments)
        return self.idempotency_store.get_state(fp) not in ("IN_FLIGHT", "SUCCEEDED")

    def record_tool_outcome(
        self, tool_name: str, arguments: dict[str, Any], risk_level: ToolRiskLevel, error: str | None
    ) -> None:
        self.complete_tool_execution(tool_name, arguments, risk_level, error)
