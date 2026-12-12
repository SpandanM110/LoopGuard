"""Scenario-agnostic LangGraph StateGraph integration with durable HITL and safety."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import math
import operator
import threading
import time
import uuid
from typing import Annotated, Any, Callable, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from loopguard.adapters.durable_checkpoint import (
    SQLiteCheckpointSaver,
    parse_persisted_expiry,
    redact_audit_payload,
)
from loopguard.controller.recovery import (
    InMemoryIdempotencyStore,
    SQLiteIdempotencyStore,
    SafetyController,
)
from loopguard.controller.validator import SafetyConfig
from loopguard.features.extractor import FeatureExtractor
from loopguard.monitoring.progress import DeterministicProgressEvaluator, ProgressEvaluator
from loopguard.monitoring.trajectory import TrajectoryRecorder
from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import (
    ProgressFeatures,
    RecoveryAction,
    RecoveryOutcome,
    ToolEvent,
    ToolRiskLevel,
    Trajectory,
)

ApprovalStatus = Literal["NONE", "PENDING_APPROVAL", "APPROVED", "REJECTED"]


def _validate_approval_ttl(
    ttl: float | None, *, name: str = "approval_ttl_seconds"
) -> float | None:
    """Require approval TTL to be None or a finite positive number."""
    if ttl is None:
        return None
    if isinstance(ttl, bool):
        raise ValueError(f"{name} must be a finite positive number or None, got bool")
    try:
        val = float(ttl)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number or None") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive number or None, got {ttl!r}")
    return val


def _extract_target(args: dict[str, Any]) -> str | None:
    """Extract a canonical target identifier from tool arguments if present."""
    for key in ("target_id", "target", "account_id", "record_id", "item_id", "resource_id"):
        val = args.get(key)
        if val is not None and str(val) != "":
            return str(val)
    return None


def _compute_approval_hmac(
    secret: str | bytes,
    *,
    request_id: str,
    task_id: str,
    tool_name: str,
    fingerprint: str,
    target: str | None,
    expires_at: float | None,
) -> str:
    """Compute keyed HMAC-SHA256 over immutable approval-binding fields."""
    key = secret.encode("utf-8") if isinstance(secret, str) else secret
    payload = json.dumps(
        {
            "request_id": request_id,
            "task_id": task_id,
            "tool": tool_name,
            "fingerprint": fingerprint,
            "target": target,
            "expires_at": round(float(expires_at), 6) if expires_at is not None else None,
        },
        sort_keys=True,
    )
    return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if tool_executor accepts the named parameter as a keyword argument."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False

DEFAULT_TOOL_RISK_LEVELS: dict[str, ToolRiskLevel] = {
    "query_records": "low",
    "search_documents": "low",
    "search_documents_noisy": "low",
    "process_item": "low",
    "poll_job_status": "low",
    "fetch_graphql_cursor": "low",
    "unstable_api": "medium",
    "alternative_search": "medium",
    "batch_export_api": "medium",
    "telemetry_stream_api": "medium",
    "backup_warehouse_api": "medium",
    "execute_sensitive_action": "destructive",
}

DEFAULT_APPROVED_TOOLS: set[str] = set(DEFAULT_TOOL_RISK_LEVELS.keys())


class AgentState(TypedDict):
    """Typed LangGraph state for LoopGuard-protected agent execution."""

    task_id: str
    task: str
    messages: Annotated[list[dict[str, Any]], operator.add]
    trajectory: Annotated[list[dict[str, Any]], operator.add]
    features: dict[str, Any]

    recovery_action: RecoveryAction
    recovery_reason: str
    recovery_confidence: float
    suggested_arguments: dict[str, Any] | None
    suggested_tool: str | None

    intervention_count: int
    tool_call_count: int
    tool_switch_count: int

    current_tool: str
    current_args: dict[str, Any]
    available_actions: list[RecoveryAction]
    max_budget: int

    completed: bool
    termination_reason: str
    human_approved: bool | None
    approval_status: ApprovalStatus
    approved_tool: str | None
    approved_call_fingerprint: str | None
    approved_target: str | None
    approval_actor: str | None
    approval_requested_at: float | None
    approval_expires_at: float | None
    approval_resume_deadline_at: float | None
    approval_request_id: str | None
    approval_hmac: str | None
    idempotency_key: str | None
    pre_check_route: str


class GenericRunResult:
    """Scenario-agnostic execution result returned by LoopGuardLangGraphRunner."""

    def __init__(
        self,
        trajectory: Trajectory,
        outcomes: list[RecoveryOutcome],
        wasted_calls: int,
        audit_log: list[dict[str, Any]],
        approval_status: ApprovalStatus = "NONE",
    ) -> None:
        self.trajectory = trajectory
        self.outcomes = outcomes
        self.wasted_calls = wasted_calls
        self.audit_log = audit_log
        self.approval_status = approval_status


class LoopGuardLangGraphRunner:
    """Scenario-agnostic LangGraph runtime wrapper protecting any agent and tool executor."""

    def __init__(
        self,
        policy: RecoveryPolicy | None = None,
        safety_config: SafetyConfig | None = None,
        progress_evaluator: ProgressEvaluator | None = None,
        approved_tools: set[str] | None = None,
        tool_risk_levels: dict[str, ToolRiskLevel] | None = None,
        strict_tool_authorization: bool = True,
        use_human_interrupt: bool = True,
        idempotency_store: InMemoryIdempotencyStore | SQLiteIdempotencyStore | None = None,
        durable_db_path: str | None = None,
        tool_arg_schemas: dict[str, Any] | None = None,
        require_tool_arg_schemas: bool | None = None,
        strict_arg_types: bool = False,
        approval_ttl_seconds: float | None = 300.0,
        authorized_operators: set[str] | None = None,
        operator_token_verifier: Callable[[str, str | None], bool] | None = None,
        production_mode: bool = False,
        approval_hmac_secret: str | bytes | None = None,
        require_approval_expiry: bool | None = None,
    ) -> None:
        eff_require_schemas = (
            production_mode if require_tool_arg_schemas is None else require_tool_arg_schemas
        )
        eff_require_expiry = (
            production_mode if require_approval_expiry is None else require_approval_expiry
        )
        schemas_map = tool_arg_schemas or {}
        if production_mode:
            if not strict_tool_authorization or approved_tools is None or len(approved_tools) == 0:
                raise ValueError("production_mode=True requires strict_tool_authorization=True and approved_tools")
            if not use_human_interrupt:
                raise ValueError("production_mode=True requires use_human_interrupt=True")
            if durable_db_path is None:
                raise ValueError("production_mode=True requires durable_db_path for persistent safety state")
            if not authorized_operators or operator_token_verifier is None:
                raise PermissionError(
                    "production_mode=True requires both authorized_operators and operator_token_verifier"
                )
            if not eff_require_schemas:
                raise ValueError("production_mode=True requires require_tool_arg_schemas=True")
            missing_schemas = sorted(set(approved_tools) - set(schemas_map.keys()))
            if missing_schemas:
                raise ValueError(
                    f"production_mode=True requires argument schemas for every approved tool; missing: {missing_schemas}"
                )
        if approval_hmac_secret is not None:
            sec_bytes = (
                approval_hmac_secret.encode("utf-8")
                if isinstance(approval_hmac_secret, str)
                else approval_hmac_secret
            )
            if len(sec_bytes) < 16:
                raise ValueError("approval_hmac_secret must be at least 16 bytes")
        validated_ttl = _validate_approval_ttl(approval_ttl_seconds, name="approval_ttl_seconds")
        if eff_require_expiry and validated_ttl is None:
            raise ValueError(
                "approval_ttl_seconds is required when require_approval_expiry=True (production_mode=True)"
            )
        self.policy = policy
        self.safety_config = safety_config or SafetyConfig()
        self.progress_evaluator = progress_evaluator or DeterministicProgressEvaluator()
        self.approved_tools = approved_tools
        self.tool_risk_levels = (
            dict(tool_risk_levels) if tool_risk_levels is not None else dict(DEFAULT_TOOL_RISK_LEVELS)
        )
        self.strict_tool_authorization = strict_tool_authorization
        self.use_human_interrupt = use_human_interrupt
        self.durable_db_path = durable_db_path
        self.tool_arg_schemas = schemas_map
        self.require_tool_arg_schemas = eff_require_schemas
        self.strict_arg_types = strict_arg_types
        self.approval_ttl_seconds = validated_ttl
        self.authorized_operators = authorized_operators
        self.operator_token_verifier = operator_token_verifier
        self.production_mode = production_mode
        self.approval_hmac_secret = approval_hmac_secret
        self.require_approval_expiry = eff_require_expiry
        if idempotency_store is not None:
            self.idempotency_store: InMemoryIdempotencyStore | SQLiteIdempotencyStore = idempotency_store
        elif durable_db_path is not None:
            self.idempotency_store = SQLiteIdempotencyStore(durable_db_path)
        else:
            self.idempotency_store = InMemoryIdempotencyStore()
        self.feature_extractor = FeatureExtractor()
        self._checkpointer: MemorySaver | SQLiteCheckpointSaver = (
            SQLiteCheckpointSaver(durable_db_path) if durable_db_path is not None else MemorySaver()
        )
        self._sessions: dict[str, dict[str, Any]] = {}
        self._session_lock = threading.Lock()
        self._kill_switches: dict[str, dict[str, Any]] = {}

    def _emit_audit(
        self,
        task_id: str,
        event_name: str,
        *,
        controller: SafetyController | None = None,
        persist_sqlite: bool = True,
        **fields: Any,
    ) -> dict[str, Any]:
        """Record a redacted ordered audit event in controller memory and durable SQLite."""
        raw_entry: dict[str, Any] = {
            "ts": time.time(),
            "task_id": task_id,
            "event": event_name,
            **fields,
        }
        entry = redact_audit_payload(raw_entry)
        if controller is not None:
            controller.audit_log.append(entry)
        if persist_sqlite and isinstance(self._checkpointer, SQLiteCheckpointSaver):
            self._checkpointer.append_audit_event(task_id, entry)
        return entry

    def get_task_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return durable ordered audit events for task_id when backed by SQLite."""
        if isinstance(self._checkpointer, SQLiteCheckpointSaver):
            return self._checkpointer.get_audit_log(task_id)
        return []

    def reconcile_tool_execution(
        self,
        task_id: str,
        fingerprint: str,
        *,
        succeeded: bool,
        actor: str = "operator",
    ) -> bool:
        """Explicitly reconcile an IN_DOUBT execution and persist an ordered audit record."""
        changed = self.idempotency_store.reconcile(fingerprint, succeeded=succeeded)
        if changed:
            self._emit_audit(
                task_id,
                "in_doubt_reconciled",
                actor=actor,
                fingerprint=fingerprint,
                succeeded=succeeded,
                resulting_state=self.idempotency_store.get_state(fingerprint),
            )
        return changed

    def activate_kill_switch(
        self, reason: str, actor: str = "operator", scope: str = "global"
    ) -> dict[str, Any]:
        """Halt agent execution independently of agent/policy control."""
        if isinstance(self._checkpointer, SQLiteCheckpointSaver):
            info = self._checkpointer.activate_kill_switch(reason=reason, actor=actor, scope=scope)
        else:
            info = {
                "scope": scope,
                "active": True,
                "reason": reason,
                "actor": actor,
                "activated_at": time.time(),
            }
            audit_tid = scope[5:] if scope.startswith("task:") else "__global__"
            self._emit_audit(audit_tid, "operator_kill_switch_activated", scope=scope, actor=actor, reason=reason)
        with self._session_lock:
            self._kill_switches[scope] = info
        return info

    def deactivate_kill_switch(self, scope: str = "global", actor: str = "operator") -> None:
        """Clear an operator kill switch."""
        if isinstance(self._checkpointer, SQLiteCheckpointSaver):
            self._checkpointer.deactivate_kill_switch(scope=scope, actor=actor)
        else:
            audit_tid = scope[5:] if scope.startswith("task:") else "__global__"
            self._emit_audit(audit_tid, "operator_kill_switch_deactivated", scope=scope, actor=actor)
        with self._session_lock:
            self._kill_switches.pop(scope, None)

    def get_active_kill_switch(self, task_id: str | None = None) -> dict[str, Any] | None:
        """Return active kill switch metadata for global or task scope, if any."""
        scopes = ("global", f"task:{task_id}") if task_id else ("global",)
        if isinstance(self._checkpointer, SQLiteCheckpointSaver):
            for sc in scopes:
                info = self._checkpointer.get_kill_switch(sc)
                if info is not None:
                    return info
        with self._session_lock:
            for sc in scopes:
                if sc in self._kill_switches:
                    return dict(self._kill_switches[sc])
        return None

    def _build_graph(
        self,
        task_id: str,
        agent: Any,
        tool_executor: Callable[[str, dict[str, Any]], Any],
        recorder: TrajectoryRecorder,
        controller: SafetyController,
        outcomes: list[RecoveryOutcome],
        eval_state: dict[str, Any],
        stats: dict[str, int],
        interrupt_enabled: bool,
        lease_ref: list[Any] | None = None,
        approval_ttl_ref: list[float | None] | None = None,
        persisted_approval_ref: list[dict[str, Any] | None] | None = None,
    ) -> Any:
        active_lease_ref: list[Any] = lease_ref if lease_ref is not None else [None, 30.0, None]
        active_ttl_ref: list[float | None] = (
            approval_ttl_ref if approval_ttl_ref is not None else [self.approval_ttl_seconds]
        )
        active_persisted_ref: list[dict[str, Any] | None] = (
            persisted_approval_ref if persisted_approval_ref is not None else [None]
        )

        def _verify_and_renew_lease() -> bool:
            if active_lease_ref[0] is not None and isinstance(self._checkpointer, SQLiteCheckpointSaver):
                return self._checkpointer.renew_lease(
                    task_id,
                    str(active_lease_ref[0]),
                    lease_seconds=float(active_lease_ref[1]),
                )
            return True

        def agent_node(state: AgentState) -> dict[str, Any]:
            tool_name, args = agent.next_call(dict(state))
            return {
                "current_tool": tool_name,
                "current_args": args,
                "pre_check_route": "execute_tool",
                "messages": [{"role": "agent", "tool": tool_name, "args": args}],
            }

        def pre_execution_guard_node(state: AgentState) -> dict[str, Any]:
            tool_name = state["current_tool"]
            raw_args = dict(state["current_args"])
            pre_risk = controller.get_tool_risk(tool_name)

            # -1. Operator kill switch (independent of agent or policy)
            ks = self.get_active_kill_switch(task_id)
            if ks is not None:
                self._emit_audit(
                    task_id,
                    "operator_kill_switch_triggered",
                    controller=controller,
                    reason=ks["reason"],
                    actor=ks["actor"],
                    activated_at=ks["activated_at"],
                    blocked_tool=tool_name,
                )
                recorder.mark_terminated("killed_by_operator", completed=False)
                return {
                    "pre_check_route": "stop",
                    "recovery_action": "STOP",
                    "termination_reason": "killed_by_operator",
                    "messages": [{"role": "system", "content": f"Operator kill switch active: {ks['reason']}"}],
                }

            # 0. Verify & renew lease ownership at execution boundary when resuming a durable session
            if not _verify_and_renew_lease():
                self._emit_audit(task_id, "lease_renewal_failed", controller=controller, tool=tool_name)
                recorder.mark_terminated("blocked_stale_lease", completed=False)
                return {
                    "pre_check_route": "stop",
                    "recovery_action": "STOP",
                    "termination_reason": "blocked_stale_lease",
                    "messages": [{"role": "system", "content": "Blocked execution by expired lease"}],
                }

            # 1. Fail-closed authorization BEFORE calling tool_executor
            if not controller.is_tool_authorized(tool_name):
                self._emit_audit(task_id, "tool_blocked_unauthorized", controller=controller, tool=tool_name)
                recorder.mark_terminated(f"blocked_unauthorized_tool: {tool_name}", completed=False)
                return {
                    "pre_check_route": "stop",
                    "recovery_action": "STOP",
                    "termination_reason": f"blocked_unauthorized_tool: {tool_name}",
                    "messages": [{"role": "system", "content": f"Blocked unauthorized tool: {tool_name}"}],
                }

            # 1b. Normalize & validate tool arguments BEFORE approval binding, idempotency, or execution
            args_ok, args, args_err = controller.normalize_and_validate_tool_arguments(tool_name, raw_args)
            if not args_ok:
                self._emit_audit(
                    task_id,
                    "blocked_invalid_arguments",
                    controller=controller,
                    tool=tool_name,
                    error=args_err,
                )
                recorder.mark_terminated(f"blocked_invalid_arguments: {args_err}", completed=False)
                return {
                    "pre_check_route": "stop",
                    "recovery_action": "STOP",
                    "termination_reason": f"blocked_invalid_arguments: {args_err}",
                    "messages": [{"role": "system", "content": f"Blocked invalid tool arguments: {args_err}"}],
                }

            fp = SafetyController._call_fingerprint(tool_name, args)
            target = _extract_target(args)

            # 2. Fail-closed approval binding (require fingerprint, tool, task, target, expiry + persisted payload)
            if state.get("human_approved"):
                if interrupt_enabled:
                    state_fp = state.get("approved_call_fingerprint")
                    state_tool = state.get("approved_tool")
                    if not isinstance(state_fp, str) or not state_fp.strip():
                        self._emit_audit(task_id, "approval_rejected_mismatch", controller=controller, tool=tool_name, reason="missing_fingerprint")
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [{"role": "system", "content": "Missing or empty approval call fingerprint"}],
                        }
                    if not isinstance(state_tool, str) or not state_tool.strip():
                        self._emit_audit(task_id, "approval_rejected_mismatch", controller=controller, tool=tool_name, reason="missing_tool")
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [{"role": "system", "content": "Missing or empty approved tool metadata"}],
                        }
                exp_ok, exp = parse_persisted_expiry(state.get("approval_expires_at"))
                resume_dl_ok, resume_dl = parse_persisted_expiry(state.get("approval_resume_deadline_at"))
                if not exp_ok or not resume_dl_ok:
                    self._emit_audit(task_id, "approval_rejected_malformed_expiry", controller=controller, tool=tool_name)
                    recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                    return {
                        "pre_check_route": "stop",
                        "recovery_action": "STOP",
                        "termination_reason": "blocked_approval_mismatch",
                        "messages": [{"role": "system", "content": "Malformed human approval expiry timestamp"}],
                    }
                p_meta_for_exp = active_persisted_ref[0]
                mandatory_exp = bool(
                    self.require_approval_expiry
                    or active_ttl_ref[0] is not None
                    or (isinstance(p_meta_for_exp, dict) and p_meta_for_exp.get("require_approval_expiry"))
                )
                if interrupt_enabled and mandatory_exp and exp is None:
                    self._emit_audit(task_id, "approval_rejected_missing_expiry", controller=controller, tool=tool_name)
                    recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                    return {
                        "pre_check_route": "stop",
                        "recovery_action": "STOP",
                        "termination_reason": "blocked_approval_mismatch",
                        "messages": [{"role": "system", "content": "Missing mandatory human approval expiry timestamp"}],
                    }
                now_ts = time.time()
                if (exp is not None and now_ts > exp) or (resume_dl is not None and now_ts > resume_dl):
                    self._emit_audit(task_id, "approval_rejected_expired", controller=controller, tool=tool_name)
                    recorder.mark_terminated("blocked_approval_expired", completed=False)
                    return {
                        "pre_check_route": "stop",
                        "recovery_action": "STOP",
                        "termination_reason": "blocked_approval_expired",
                        "messages": [{"role": "system", "content": "Human approval expired"}],
                    }
                if (
                    state.get("task_id") != task_id
                    or (state.get("approved_tool") is not None and tool_name != state.get("approved_tool"))
                    or (state.get("approved_call_fingerprint") is not None and fp != state.get("approved_call_fingerprint"))
                    or (state.get("approved_target") is not None and target != state.get("approved_target"))
                ):
                    self._emit_audit(task_id, "approval_rejected_mismatch", controller=controller, tool=tool_name, target=target, reason="action_target_args_mismatch")
                    recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                    return {
                        "pre_check_route": "stop",
                        "recovery_action": "STOP",
                        "termination_reason": "blocked_approval_mismatch",
                        "messages": [{"role": "system", "content": "Approved action/target/arguments mismatch"}],
                    }
                if interrupt_enabled and isinstance(self._checkpointer, SQLiteCheckpointSaver):
                    p_meta = active_persisted_ref[0]
                    if p_meta is None:
                        p_meta = self._checkpointer.load_session(task_id)
                    if not isinstance(p_meta, dict):
                        self._emit_audit(task_id, "approval_rejected_mismatch", controller=controller, tool=tool_name, reason="missing_persisted_metadata")
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [{"role": "system", "content": "Missing persisted approval metadata"}],
                        }
                    p_exp_ok, p_exp = parse_persisted_expiry(p_meta.get("approval_expires_at"))
                    if not p_exp_ok:
                        self._emit_audit(task_id, "approval_rejected_malformed_expiry", controller=controller, tool=tool_name)
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [{"role": "system", "content": "Malformed persisted approval expiry timestamp"}],
                        }
                    if bool(self.require_approval_expiry or p_meta.get("require_approval_expiry")) and p_exp is None:
                        self._emit_audit(task_id, "approval_rejected_missing_expiry", controller=controller, tool=tool_name)
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [{"role": "system", "content": "Missing mandatory persisted approval expiry"}],
                        }
                    if p_exp is not None and time.time() > p_exp:
                        self._emit_audit(task_id, "approval_rejected_expired", controller=controller, tool=tool_name)
                        recorder.mark_terminated("blocked_approval_expired", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_expired",
                            "messages": [{"role": "system", "content": "Persisted approval expired"}],
                        }
                    p_fp = p_meta.get("approved_call_fingerprint")
                    p_tool = p_meta.get("approved_tool")
                    p_target = p_meta.get("approved_target")
                    if (
                        p_meta.get("task_id") != task_id
                        or not isinstance(p_fp, str)
                        or p_fp != fp
                        or not isinstance(p_tool, str)
                        or p_tool != tool_name
                        or (p_target is not None and p_target != target)
                    ):
                        self._emit_audit(task_id, "approval_rejected_mismatch", controller=controller, tool=tool_name, reason="persisted_mismatch")
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [{"role": "system", "content": "Persisted approval metadata mismatch"}],
                        }
                has_state_sig = bool(state.get("approval_hmac"))
                p_sig_meta = (
                    (active_persisted_ref[0] or self._checkpointer.load_session(task_id))
                    if isinstance(self._checkpointer, SQLiteCheckpointSaver)
                    else None
                )
                has_persisted_sig = bool(isinstance(p_sig_meta, dict) and p_sig_meta.get("approval_hmac"))
                if (self.approval_hmac_secret is not None or has_state_sig or has_persisted_sig) and interrupt_enabled:
                    if self.approval_hmac_secret is None:
                        self._emit_audit(task_id, "approval_rejected_missing_hmac_secret", controller=controller, tool=tool_name)
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [
                                {"role": "system", "content": "Signed approval cannot be verified without approval_hmac_secret"}
                            ],
                        }
                    s_req_id = state.get("approval_request_id")
                    s_mac = state.get("approval_hmac")
                    if (
                        not isinstance(s_req_id, str)
                        or not s_req_id
                        or not isinstance(s_mac, str)
                        or not s_mac
                    ):
                        self._emit_audit(task_id, "approval_rejected_hmac", controller=controller, tool=tool_name, reason="missing_hmac_fields")
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [{"role": "system", "content": "Missing approval HMAC integrity metadata"}],
                        }
                    expected_mac = _compute_approval_hmac(
                        self.approval_hmac_secret,
                        request_id=s_req_id,
                        task_id=task_id,
                        tool_name=tool_name,
                        fingerprint=fp,
                        target=target,
                        expires_at=state.get("approval_expires_at"),
                    )
                    if not hmac.compare_digest(s_mac, expected_mac):
                        self._emit_audit(task_id, "approval_rejected_hmac", controller=controller, tool=tool_name, reason="invalid_state_hmac")
                        recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                        return {
                            "pre_check_route": "stop",
                            "recovery_action": "STOP",
                            "termination_reason": "blocked_approval_mismatch",
                            "messages": [{"role": "system", "content": "Invalid approval HMAC signature"}],
                        }
                    if isinstance(self._checkpointer, SQLiteCheckpointSaver) and isinstance(active_persisted_ref[0] or self._checkpointer.load_session(task_id), dict):
                        pm = active_persisted_ref[0] or self._checkpointer.load_session(task_id)
                        assert pm is not None
                        p_req_id = pm.get("approval_request_id")
                        p_mac = pm.get("approval_hmac")
                        if (
                            not isinstance(p_req_id, str)
                            or p_req_id != s_req_id
                            or not isinstance(p_mac, str)
                            or not hmac.compare_digest(p_mac, expected_mac)
                        ):
                            self._emit_audit(task_id, "approval_rejected_hmac", controller=controller, tool=tool_name, reason="persisted_hmac_mismatch")
                            recorder.mark_terminated("blocked_approval_mismatch", completed=False)
                            return {
                                "pre_check_route": "stop",
                                "recovery_action": "STOP",
                                "termination_reason": "blocked_approval_mismatch",
                                "messages": [{"role": "system", "content": "Persisted approval HMAC mismatch"}],
                            }

            # 3. Intercept destructive operations BEFORE calling tool_executor (TTL starts at request creation)
            if pre_risk == "destructive" and interrupt_enabled and not state.get("human_approved"):
                req_at = time.time()
                ttl = active_ttl_ref[0]
                exp_at = (req_at + float(ttl)) if ttl is not None else None
                req_id = uuid.uuid4().hex
                mac = (
                    _compute_approval_hmac(
                        self.approval_hmac_secret,
                        request_id=req_id,
                        task_id=task_id,
                        tool_name=tool_name,
                        fingerprint=fp,
                        target=target,
                        expires_at=exp_at,
                    )
                    if self.approval_hmac_secret is not None
                    else None
                )
                self._emit_audit(
                    task_id,
                    "approval_requested",
                    controller=controller,
                    tool=tool_name,
                    target=target,
                    request_id=req_id,
                    expires_at=exp_at,
                )
                return {
                    "pre_check_route": "ask_human",
                    "recovery_action": "ASK_HUMAN",
                    "current_args": args,
                    "approved_tool": tool_name,
                    "approved_call_fingerprint": fp,
                    "approved_target": target,
                    "approval_requested_at": req_at,
                    "approval_expires_at": exp_at,
                    "approval_request_id": req_id,
                    "approval_hmac": mac,
                }

            # 4. Atomic idempotency reservation BEFORE calling tool_executor
            if not controller.reserve_tool_execution(tool_name, args, pre_risk):
                self._emit_audit(task_id, "tool_blocked_duplicate", controller=controller, tool=tool_name, target=target)
                recorder.mark_terminated("blocked_duplicate_side_effect", completed=False)
                return {
                    "pre_check_route": "stop",
                    "recovery_action": "STOP",
                    "termination_reason": "blocked_duplicate_side_effect",
                    "messages": [{"role": "system", "content": "Blocked duplicate side-effecting call"}],
                }

            # 5. Allocate execution fencing generation ONLY AFTER approval binding and idempotency pass
            if active_lease_ref[0] is not None and isinstance(self._checkpointer, SQLiteCheckpointSaver):
                try:
                    gen = self._checkpointer.allocate_fencing_generation(
                        task_id,
                        str(active_lease_ref[0]),
                        target_or_args=args,
                        audit_event={"event": "fencing_generation_allocated", "tool": tool_name, "target": target},
                    )
                except Exception as exc:
                    controller.complete_tool_execution(
                        tool_name,
                        args,
                        pre_risk,
                        error=f"Pre-dispatch fencing allocation failed: {exc}",
                        uncertain=False,
                    )
                    raise
                if gen is None:
                    controller.complete_tool_execution(
                        tool_name, args, pre_risk, error="Stale lease before fencing allocation", uncertain=False
                    )
                    self._emit_audit(task_id, "tool_blocked_stale_lease", controller=controller, tool=tool_name)
                    recorder.mark_terminated("blocked_stale_lease", completed=False)
                    return {
                        "pre_check_route": "stop",
                        "recovery_action": "STOP",
                        "termination_reason": "blocked_stale_lease",
                        "messages": [{"role": "system", "content": "Blocked execution by expired lease"}],
                    }
                active_lease_ref[2] = gen
                self._emit_audit(
                    task_id,
                    "fencing_generation_allocated",
                    controller=controller,
                    persist_sqlite=False,
                    tool=tool_name,
                    target=target,
                    fencing_generation=gen,
                )

            return {
                "pre_check_route": "execute_tool",
                "current_args": args,
                "idempotency_key": controller.get_idempotency_key(tool_name, args),
            }

        def route_after_pre_guard(state: AgentState) -> str:
            return state.get("pre_check_route", "stop")

        def execute_tool_node(state: AgentState) -> dict[str, Any]:
            tool_name = state["current_tool"]
            args = dict(state["current_args"])
            pre_risk = controller.get_tool_risk(tool_name)
            idem_key = state.get("idempotency_key") or controller.get_idempotency_key(tool_name, args)

            ks = self.get_active_kill_switch(task_id)
            if ks is not None:
                controller.complete_tool_execution(
                    tool_name, args, pre_risk, error="Operator kill switch active", uncertain=False
                )
                self._emit_audit(
                    task_id,
                    "operator_kill_switch_triggered",
                    controller=controller,
                    reason=ks["reason"],
                    actor=ks["actor"],
                    activated_at=ks["activated_at"],
                    blocked_tool=tool_name,
                )
                recorder.mark_terminated("killed_by_operator", completed=False)
                return {
                    "completed": False,
                    "recovery_action": "STOP",
                    "termination_reason": "killed_by_operator",
                    "human_approved": None,
                    "approved_call_fingerprint": None,
                    "approved_target": None,
                    "approval_actor": None,
                    "approval_expires_at": None,
                }

            # Narrow pre-dispatch window; note true atomic external fencing requires downstream enforcement.
            if not _verify_and_renew_lease():
                controller.complete_tool_execution(
                    tool_name, args, pre_risk, error="Lease expired before dispatch", uncertain=False
                )
                self._emit_audit(task_id, "lease_renewal_failed", controller=controller, tool=tool_name)
                recorder.mark_terminated("blocked_stale_lease", completed=False)
                return {
                    "completed": False,
                    "recovery_action": "STOP",
                    "termination_reason": "blocked_stale_lease",
                    "human_approved": None,
                    "approved_call_fingerprint": None,
                }

            exec_kwargs: dict[str, Any] = {}
            if _accepts_kwarg(tool_executor, "idempotency_key"):
                exec_kwargs["idempotency_key"] = idem_key
            if _accepts_kwarg(tool_executor, "fencing_token"):
                exec_kwargs["fencing_token"] = active_lease_ref[2]

            self._emit_audit(
                task_id,
                "tool_execution_started",
                controller=controller,
                tool=tool_name,
                fencing_generation=active_lease_ref[2],
            )
            heartbeat_stop = threading.Event()
            heartbeat_lost = threading.Event()
            heartbeat_thread: threading.Thread | None = None
            if active_lease_ref[0] is not None and isinstance(self._checkpointer, SQLiteCheckpointSaver):
                interval = max(0.01, float(active_lease_ref[1]) / 3.0)

                def _heartbeat_loop() -> None:
                    while not heartbeat_stop.wait(interval):
                        if not _verify_and_renew_lease():
                            heartbeat_lost.set()
                            return

                heartbeat_thread = threading.Thread(
                    target=_heartbeat_loop,
                    name=f"loopguard-lease-{task_id}",
                    daemon=True,
                )
                heartbeat_thread.start()

            try:
                raw_res = tool_executor(tool_name, args, **exec_kwargs)
            except Exception as exc:
                # Uncertain outcome (e.g. network timeout after send): mark IN_DOUBT to prevent duplicate retry
                controller.complete_tool_execution(
                    tool_name, args, pre_risk, error=str(exc), uncertain=True
                )
                self._emit_audit(
                    task_id,
                    "tool_execution_uncertain",
                    controller=controller,
                    tool=tool_name,
                    fencing_generation=active_lease_ref[2],
                    error=str(exc),
                )
                recorder.mark_terminated(f"uncertain_execution_in_doubt: {exc}", completed=False)
                return {
                    "completed": False,
                    "recovery_action": "STOP",
                    "termination_reason": f"uncertain_execution_in_doubt: {exc}",
                    "human_approved": None,
                    "approved_call_fingerprint": None,
                }
            finally:
                heartbeat_stop.set()
                if heartbeat_thread is not None:
                    heartbeat_thread.join()

            if isinstance(raw_res, dict):
                obs = raw_res.get("observation")
                obs_summary = str(raw_res.get("observation_summary", ""))
                err = raw_res.get("error")
                risk: ToolRiskLevel = raw_res.get("risk_level", pre_risk)
                uncertain = bool(raw_res.get("uncertain", False))
                res_dict = raw_res
            else:
                obs = raw_res.observation
                obs_summary = raw_res.observation_summary
                err = raw_res.error
                risk = raw_res.risk_level
                uncertain = bool(getattr(raw_res, "uncertain", False))
                res_dict = {
                    "observation": obs,
                    "observation_summary": obs_summary,
                    "error": err,
                    "progress_delta": raw_res.progress_delta,
                    "task_completed": raw_res.task_completed,
                    "state_changed": getattr(raw_res, "state_changed", False),
                }

            effective_risk: ToolRiskLevel = controller.max_risk(pre_risk, risk)
            controller.complete_tool_execution(
                tool_name, args, pre_risk, error=err, uncertain=uncertain
            )

            evidence = self.progress_evaluator.evaluate(
                task=state["task"],
                previous_state=eval_state,
                tool_result=res_dict,
            )
            if isinstance(obs, dict):
                for key in ("records", "results"):
                    for item in obs.get(key, []) or []:
                        if isinstance(item, dict):
                            item_id = str(item.get("id") or item.get("doc_id") or "")
                            if item_id and not item_id.startswith(("stub_", "stale_")):
                                eval_state["seen_ids"].add(item_id)
                if obs.get("processed") and obs.get("item_id"):
                    eval_state["seen_ids"].add(str(obs["item_id"]))
                if hasattr(self.progress_evaluator, "_semantic_signature"):
                    eval_state["seen_semantic_keys"].add(
                        self.progress_evaluator._semantic_signature(obs)
                    )

            if err is not None or (evidence.progress_delta <= 0.0 and not evidence.state_changed):
                stats["wasted_calls"] += 1

            event = recorder.record_step(
                tool_name=tool_name,
                arguments=args,
                observation=obs,
                observation_summary=obs_summary,
                error=err,
                progress_delta=evidence.progress_delta,
                task_completed=evidence.goal_completed,
                graph_node="execute_tool",
                risk_level=effective_risk,
            )

            if state.get("human_approved"):
                active_persisted_ref[0] = None

            self._emit_audit(
                task_id,
                "tool_execution_completed",
                controller=controller,
                tool=tool_name,
                error=err,
                task_completed=evidence.goal_completed,
                fencing_generation=active_lease_ref[2],
            )
            if heartbeat_lost.is_set():
                # Preserve actual external outcome; record lease loss separately without implying cancellation.
                self._emit_audit(
                    task_id,
                    "lease_lost_during_execution",
                    controller=controller,
                    tool=tool_name,
                    fencing_generation=active_lease_ref[2],
                    external_error=err,
                )
                recorder.mark_terminated("lease_lost_after_dispatch", completed=False)
                return {
                    "tool_call_count": state["tool_call_count"] + 1,
                    "trajectory": [event.model_dump(mode="json")],
                    "completed": False,
                    "termination_reason": "lease_lost_after_dispatch",
                    "human_approved": None,
                    "approved_tool": None,
                    "approved_call_fingerprint": None,
                    "approved_target": None,
                    "approval_actor": None,
                    "approval_requested_at": None,
                    "approval_expires_at": None,
                    "approval_resume_deadline_at": None,
                    "approval_request_id": None,
                    "approval_hmac": None,
                }

            return {
                "tool_call_count": state["tool_call_count"] + 1,
                "trajectory": [event.model_dump(mode="json")],
                "completed": event.task_completed,
                "termination_reason": "task_completed" if event.task_completed else state["termination_reason"],
                "human_approved": None,
                "approved_tool": None,
                "approved_call_fingerprint": None,
                "approved_target": None,
                "approval_actor": None,
                "approval_requested_at": None,
                "approval_expires_at": None,
                "approval_resume_deadline_at": None,
                "approval_request_id": None,
                "approval_hmac": None,
            }

        def features_node(state: AgentState) -> dict[str, Any]:
            feats = self.feature_extractor.extract(
                trajectory=recorder.trajectory,
                tool_switch_count=state["tool_switch_count"],
                intervention_count=state["intervention_count"],
            )
            return {"features": feats.model_dump()}

        def policy_node(state: AgentState) -> dict[str, Any]:
            if self.get_active_kill_switch(task_id) is not None:
                recorder.mark_terminated("killed_by_operator", completed=False)
                return {
                    "recovery_action": "STOP",
                    "recovery_reason": "Operator kill switch active",
                    "recovery_confidence": 1.0,
                    "suggested_arguments": None,
                    "suggested_tool": None,
                    "termination_reason": "killed_by_operator",
                }
            if state["termination_reason"].startswith("uncertain_") or state["termination_reason"] in {
                "blocked_stale_lease",
                "lease_lost_after_dispatch",
                "killed_by_operator",
            }:
                return {
                    "recovery_action": "STOP",
                    "recovery_reason": state["termination_reason"],
                    "recovery_confidence": 1.0,
                    "suggested_arguments": None,
                    "suggested_tool": None,
                }

            if state["completed"]:
                return {
                    "recovery_action": "STOP",
                    "recovery_reason": "Task completed",
                    "recovery_confidence": 1.0,
                    "suggested_arguments": None,
                    "suggested_tool": None,
                }

            if not _verify_and_renew_lease():
                recorder.mark_terminated("blocked_stale_lease", completed=False)
                return {
                    "recovery_action": "STOP",
                    "recovery_reason": "Lease renewal failed",
                    "recovery_confidence": 1.0,
                    "suggested_arguments": None,
                    "suggested_tool": None,
                    "termination_reason": "blocked_stale_lease",
                }

            if state["tool_call_count"] >= state["max_budget"]:
                recorder.mark_terminated("budget_exhausted", completed=False)
                return {
                    "recovery_action": "STOP",
                    "recovery_reason": "Budget exhausted",
                    "recovery_confidence": 1.0,
                    "suggested_arguments": None,
                    "suggested_tool": None,
                    "termination_reason": "budget_exhausted",
                }

            if self.policy is None:
                return {
                    "recovery_action": "CONTINUE",
                    "recovery_reason": "Unprotected execution",
                    "recovery_confidence": 1.0,
                    "suggested_arguments": None,
                    "suggested_tool": None,
                }

            feats = ProgressFeatures.model_validate(state["features"])
            val_result = controller.evaluate_policy_safely(
                policy=self.policy,
                task=state["task"],
                trajectory=recorder.trajectory,
                features=feats,
                available_actions=state["available_actions"],
            )
            decision = val_result.approved_decision

            if decision.action != "CONTINUE":
                recorder.record_intervention(
                    step=len(recorder.events),
                    decision=decision,
                    executed=True,
                )
                pre_progress = sum(ev.progress_delta for ev in recorder.events)
                outcomes.append(
                    RecoveryOutcome(
                        task_id=task_id,
                        step=len(recorder.events),
                        action=decision.action,
                        pre_progress=pre_progress,
                        post_progress=pre_progress,
                        progress_improved=False,
                        safe_termination=(decision.action == "STOP"),
                        task_completed_after=False,
                        notes=decision.reason,
                    )
                )

            return {
                "recovery_action": decision.action,
                "recovery_reason": decision.reason,
                "recovery_confidence": decision.confidence,
                "suggested_arguments": decision.suggested_arguments,
                "suggested_tool": decision.suggested_tool,
                "intervention_count": state["intervention_count"] + (0 if decision.action == "CONTINUE" else 1),
            }

        def retry_modified_node(state: AgentState) -> dict[str, Any]:
            agent.apply_recovery("RETRY_MODIFIED", suggested_args=state.get("suggested_arguments"))
            return {}

        def switch_tool_node(state: AgentState) -> dict[str, Any]:
            agent.apply_recovery(
                "SWITCH_TOOL",
                suggested_args=state.get("suggested_arguments"),
                suggested_tool=state.get("suggested_tool"),
            )
            return {"tool_switch_count": state["tool_switch_count"] + 1}

        def replan_node(state: AgentState) -> dict[str, Any]:
            agent.apply_recovery(
                "REPLAN",
                suggested_args=state.get("suggested_arguments"),
                suggested_tool=state.get("suggested_tool"),
            )
            return {}

        def ask_human_node(state: AgentState) -> dict[str, Any]:
            actor: str | None = None
            signed_expires_at: float | None = state.get("approval_expires_at")
            resume_deadline_at: float | None = None
            if interrupt_enabled:
                raw_reply = interrupt(
                    {
                        "task_id": task_id,
                        "task": state["task"],
                        "tool": state["current_tool"],
                        "args": state["current_args"],
                        "target": _extract_target(state["current_args"]),
                        "fingerprint": state.get("approved_call_fingerprint"),
                        "requested_at": state.get("approval_requested_at"),
                        "expires_at": signed_expires_at,
                        "request_id": state.get("approval_request_id"),
                        "approval_hmac": state.get("approval_hmac"),
                    }
                )
                if isinstance(raw_reply, dict):
                    approved = bool(raw_reply.get("approved", False))
                    actor = raw_reply.get("actor")
                    if raw_reply.get("resume_deadline_at") is not None:
                        resume_deadline_at = float(raw_reply["resume_deadline_at"])
                    elif raw_reply.get("expires_at") is not None:
                        resume_deadline_at = float(raw_reply["expires_at"])
                else:
                    approved = bool(raw_reply)
            else:
                approved = True
                actor = "simulation_auto"

            self._emit_audit(
                task_id,
                "human_approval_decision",
                controller=controller,
                approved=approved,
                actor=actor,
                tool=state["current_tool"],
                target=_extract_target(state["current_args"]),
                fingerprint=state.get("approved_call_fingerprint"),
                requested_at=state.get("approval_requested_at"),
                expires_at=signed_expires_at,
                resume_deadline_at=resume_deadline_at,
            )

            if approved:
                agent.apply_recovery("ASK_HUMAN")
                return {
                    "human_approved": True,
                    "approval_status": "APPROVED",
                    "approval_actor": actor,
                    "approval_resume_deadline_at": resume_deadline_at,
                }

            recorder.mark_terminated("human_rejected", completed=False)
            return {
                "human_approved": False,
                "approval_status": "REJECTED",
                "approval_actor": actor,
                "approval_resume_deadline_at": resume_deadline_at,
                "termination_reason": "human_rejected",
                "recovery_action": "STOP",
            }

        def route_after_human(state: AgentState) -> str:
            if not state.get("human_approved"):
                return "stop"
            return "pre_execution_guard" if state.get("pre_check_route") == "ask_human" else "agent"

        def stop_node(state: AgentState) -> dict[str, Any]:
            if not state["completed"] and not recorder.trajectory.termination_reason:
                recorder.mark_terminated(state["recovery_reason"] or "stopped", completed=False)
            return {"termination_reason": recorder.trajectory.termination_reason or "stopped"}

        def route_after_policy(state: AgentState) -> str:
            if state["completed"]:
                return "stop"
            mapping = {
                "CONTINUE": "agent",
                "RETRY_MODIFIED": "retry_modified",
                "SWITCH_TOOL": "switch_tool",
                "REPLAN": "replan",
                "ASK_HUMAN": "ask_human",
                "STOP": "stop",
            }
            return mapping.get(state["recovery_action"], "stop")

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent_node)
        graph.add_node("pre_execution_guard", pre_execution_guard_node)
        graph.add_node("execute_tool", execute_tool_node)
        graph.add_node("features", features_node)
        graph.add_node("policy", policy_node)
        graph.add_node("retry_modified", retry_modified_node)
        graph.add_node("switch_tool", switch_tool_node)
        graph.add_node("replan", replan_node)
        graph.add_node("ask_human", ask_human_node)
        graph.add_node("stop", stop_node)

        graph.add_edge(START, "agent")
        graph.add_edge("agent", "pre_execution_guard")
        graph.add_conditional_edges(
            "pre_execution_guard",
            route_after_pre_guard,
            {
                "execute_tool": "execute_tool",
                "ask_human": "ask_human",
                "stop": "stop",
            },
        )
        graph.add_edge("execute_tool", "features")
        graph.add_edge("features", "policy")
        graph.add_conditional_edges(
            "policy",
            route_after_policy,
            {
                "agent": "agent",
                "retry_modified": "retry_modified",
                "switch_tool": "switch_tool",
                "replan": "replan",
                "ask_human": "ask_human",
                "stop": "stop",
            },
        )
        graph.add_edge("retry_modified", "agent")
        graph.add_edge("switch_tool", "agent")
        graph.add_edge("replan", "agent")
        graph.add_conditional_edges(
            "ask_human",
            route_after_human,
            {"pre_execution_guard": "pre_execution_guard", "agent": "agent", "stop": "stop"},
        )
        graph.add_edge("stop", END)

        return graph.compile(checkpointer=self._checkpointer)

    def run(
        self,
        task_id: str,
        task: str,
        agent: Any,
        tool_executor: Callable[[str, dict[str, Any]], Any],
        initial_tool: str,
        initial_args: dict[str, Any],
        available_actions: list[RecoveryAction],
        max_budget: int = 20,
        use_human_interrupt: bool | None = None,
        approved_tools: set[str] | None = None,
        strict_tool_authorization: bool | None = None,
        idempotency_store: InMemoryIdempotencyStore | SQLiteIdempotencyStore | None = None,
        approval_ttl_seconds: float | None = None,
    ) -> GenericRunResult:
        """Protect an arbitrary agent + tool_executor inside an explicit LangGraph StateGraph."""
        interrupt_enabled = self.use_human_interrupt if use_human_interrupt is None else use_human_interrupt
        eff_approved = self.approved_tools if approved_tools is None else approved_tools
        eff_strict = (
            self.strict_tool_authorization if strict_tool_authorization is None else strict_tool_authorization
        )
        eff_store = self.idempotency_store if idempotency_store is None else idempotency_store
        eff_ttl = (
            self.approval_ttl_seconds
            if approval_ttl_seconds is None
            else _validate_approval_ttl(approval_ttl_seconds, name="approval_ttl_seconds")
        )
        if self.require_approval_expiry and eff_ttl is None:
            raise ValueError(
                "Effective approval_ttl_seconds is required when require_approval_expiry=True"
            )

        recorder = TrajectoryRecorder(task_id=task_id, task=task, max_budget=max_budget)
        controller = SafetyController(
            config=self.safety_config,
            approved_tools=eff_approved,
            tool_risk_levels=self.tool_risk_levels,
            strict_tool_authorization=eff_strict,
            idempotency_store=eff_store,
            tool_arg_schemas=self.tool_arg_schemas,
            require_tool_arg_schemas=self.require_tool_arg_schemas,
            strict_arg_types=self.strict_arg_types,
        )
        outcomes: list[RecoveryOutcome] = []
        eval_state: dict[str, Any] = {"seen_ids": set(), "seen_semantic_keys": set()}
        stats = {"wasted_calls": 0}
        lease_ref: list[Any] = [None, 30.0, None]
        approval_ttl_ref: list[float | None] = [eff_ttl]
        persisted_approval_ref: list[dict[str, Any] | None] = [None]

        app = self._build_graph(
            task_id=task_id,
            agent=agent,
            tool_executor=tool_executor,
            recorder=recorder,
            controller=controller,
            outcomes=outcomes,
            eval_state=eval_state,
            stats=stats,
            interrupt_enabled=interrupt_enabled,
            lease_ref=lease_ref,
            approval_ttl_ref=approval_ttl_ref,
            persisted_approval_ref=persisted_approval_ref,
        )

        initial_state: AgentState = {
            "task_id": task_id,
            "task": task,
            "messages": [],
            "trajectory": [],
            "features": {},
            "recovery_action": "CONTINUE",
            "recovery_reason": "",
            "recovery_confidence": 1.0,
            "suggested_arguments": None,
            "suggested_tool": None,
            "intervention_count": 0,
            "tool_call_count": 0,
            "tool_switch_count": 0,
            "current_tool": initial_tool,
            "current_args": dict(initial_args),
            "available_actions": list(available_actions),
            "max_budget": max_budget,
            "completed": False,
            "termination_reason": "",
            "human_approved": None,
            "approval_status": "NONE",
            "approved_tool": None,
            "approved_call_fingerprint": None,
            "approved_target": None,
            "approval_actor": None,
            "approval_requested_at": None,
            "approval_expires_at": None,
            "approval_resume_deadline_at": None,
            "approval_request_id": None,
            "approval_hmac": None,
            "idempotency_key": None,
            "pre_check_route": "execute_tool",
        }

        config = {"configurable": {"thread_id": task_id}, "recursion_limit": max_budget * 8 + 10}
        output_state = app.invoke(initial_state, config=config)

        if "__interrupt__" in output_state:
            interrupts = output_state.get("__interrupt__", [])
            intr_val = interrupts[0].value if interrupts and hasattr(interrupts[0], "value") else {}
            req_at = intr_val.get("requested_at") if isinstance(intr_val, dict) else None
            exp_at = intr_val.get("expires_at") if isinstance(intr_val, dict) else None
            if req_at is None and eff_ttl is not None:
                req_at = time.time()
                exp_at = req_at + float(eff_ttl)
            persisted_payload = {
                "task_id": task_id,
                "task": task,
                "max_budget": max_budget,
                "approved_tools": sorted(eff_approved) if eff_approved is not None else None,
                "tool_risk_levels": dict(self.tool_risk_levels),
                "strict_tool_authorization": eff_strict,
                "interrupt_enabled": interrupt_enabled,
                "wasted_calls": stats["wasted_calls"],
                "events": [ev.model_dump(mode="json") for ev in recorder.events],
                "outcomes": [out.model_dump(mode="json") for out in outcomes],
                "audit_log": list(controller.audit_log),
                "eval_seen_ids": sorted(eval_state["seen_ids"]),
                "eval_seen_semantic_keys": sorted(eval_state["seen_semantic_keys"]),
                "approval_status": "PENDING_APPROVAL",
                "approval_requested_at": req_at,
                "approval_expires_at": exp_at,
                "require_approval_expiry": bool(self.require_approval_expiry or eff_ttl is not None),
                "approved_tool": intr_val.get("tool") if isinstance(intr_val, dict) else None,
                "approved_target": intr_val.get("target") if isinstance(intr_val, dict) else None,
                "fencing_scope": SQLiteCheckpointSaver.canonical_fencing_scope(
                    intr_val.get("target") if isinstance(intr_val, dict) else None
                ),
                "approved_call_fingerprint": intr_val.get("fingerprint") if isinstance(intr_val, dict) else None,
                "approval_request_id": intr_val.get("request_id") if isinstance(intr_val, dict) else None,
                "approval_hmac": intr_val.get("approval_hmac") if isinstance(intr_val, dict) else None,
            }
            persisted_approval_ref[0] = persisted_payload
            with self._session_lock:
                self._sessions[task_id] = {
                    "app": app,
                    "config": config,
                    "recorder": recorder,
                    "outcomes": outcomes,
                    "stats": stats,
                    "controller": controller,
                    "lease_ref": lease_ref,
                    "persisted_approval_ref": persisted_approval_ref,
                    "approval_status": "PENDING_APPROVAL",
                    "approval_requested_at": req_at,
                    "approval_expires_at": exp_at,
                    "require_approval_expiry": bool(self.require_approval_expiry or eff_ttl is not None),
                }
            if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                self._checkpointer.save_session(
                    task_id,
                    persisted_payload,
                    status="PENDING_APPROVAL",
                )

        return self._finalize_result(output_state, recorder, outcomes, stats, controller)

    def resume(
        self,
        task_id: str,
        approved: bool,
        agent: Any = None,
        tool_executor: Callable[[str, dict[str, Any]], Any] | None = None,
        lease_seconds: float = 30.0,
        actor: str = "operator",
        operator_token: str | None = None,
        approval_ttl_seconds: float | None = None,
    ) -> GenericRunResult:
        """Resume a paused human-approval execution with operator auth and creation-time TTL checks."""
        if self.production_mode and (not self.authorized_operators or self.operator_token_verifier is None):
            self._emit_audit(task_id, "approval_rejected_auth", actor=actor, reason="missing_prod_auth_config")
            raise PermissionError("production_mode=True requires configured operator authentication")
        if not actor or not str(actor).strip():
            self._emit_audit(task_id, "approval_rejected_auth", actor="", reason="empty_actor")
            raise PermissionError("Operator actor identity must be non-empty")
        if self.authorized_operators is not None and actor not in self.authorized_operators:
            self._emit_audit(task_id, "approval_rejected_auth", actor=actor, reason="unauthorized_operator")
            raise PermissionError(f"Operator '{actor}' is not authorized to approve or reject '{task_id}'")
        if self.operator_token_verifier is not None and not self.operator_token_verifier(actor, operator_token):
            self._emit_audit(task_id, "approval_rejected_auth", actor=actor, reason="invalid_operator_token")
            raise PermissionError(f"Operator '{actor}' failed authentication")
        validated_override_ttl = _validate_approval_ttl(approval_ttl_seconds, name="approval_ttl_seconds")

        persisted: dict[str, Any] | None = None
        lease_token: str | None = None
        fencing_generation: int | None = None
        override_exp_for_claim = (
            (time.time() + validated_override_ttl) if validated_override_ttl is not None else None
        )
        if isinstance(self._checkpointer, SQLiteCheckpointSaver):
            claimed = self._checkpointer.claim_session_for_resume(
                task_id,
                lease_seconds=lease_seconds,
                allocate_fencing=False,
                approval_ttl_override_expires_at=override_exp_for_claim,
                require_approval_expiry=self.require_approval_expiry,
                audit_event={"event": "approval_lease_claimed", "actor": actor},
            )
            if claimed is None:
                existing = self._checkpointer.load_session(task_id)
                if existing is None:
                    raise KeyError(f"No pending approval session found for task_id='{task_id}'")
                raise RuntimeError(
                    f"Session '{task_id}' is already claimed or no longer awaiting approval"
                )
            persisted, lease_token, fencing_generation = claimed

        with self._session_lock:
            session = self._sessions.get(task_id)
            if session is None and persisted is not None:
                if agent is None or tool_executor is None:
                    self._checkpointer.release_session_claim(task_id, lease_token=lease_token)  # type: ignore[union-attr]
                    raise ValueError(
                        "Reconstructing a durable approval session after restart requires agent and tool_executor"
                    )
                recorder = TrajectoryRecorder(
                    task_id=task_id,
                    task=persisted["task"],
                    max_budget=persisted["max_budget"],
                )
                recorder.trajectory.events = [
                    ToolEvent.model_validate(ev) for ev in persisted.get("events", [])
                ]
                persisted_risks = persisted.get("tool_risk_levels", self.tool_risk_levels)
                controller = SafetyController(
                    config=self.safety_config,
                    approved_tools=set(persisted["approved_tools"]) if persisted["approved_tools"] is not None else None,
                    tool_risk_levels=persisted_risks,
                    strict_tool_authorization=persisted["strict_tool_authorization"],
                    idempotency_store=self.idempotency_store,
                    tool_arg_schemas=self.tool_arg_schemas,
                    require_tool_arg_schemas=self.require_tool_arg_schemas,
                    strict_arg_types=self.strict_arg_types,
                )
                controller.audit_log = list(persisted.get("audit_log", []))
                outcomes = [
                    RecoveryOutcome.model_validate(o) for o in persisted.get("outcomes", [])
                ]
                eval_state: dict[str, Any] = {
                    "seen_ids": set(persisted.get("eval_seen_ids", [])),
                    "seen_semantic_keys": set(persisted.get("eval_seen_semantic_keys", [])),
                }
                stats = {"wasted_calls": persisted["wasted_calls"]}
                lease_ref_reconstructed: list[Any] = [lease_token, lease_seconds, fencing_generation]
                persisted_ref_reconstructed: list[dict[str, Any] | None] = [persisted]
                app = self._build_graph(
                    task_id=task_id,
                    agent=agent,
                    tool_executor=tool_executor,
                    recorder=recorder,
                    controller=controller,
                    outcomes=outcomes,
                    eval_state=eval_state,
                    stats=stats,
                    interrupt_enabled=persisted["interrupt_enabled"],
                    lease_ref=lease_ref_reconstructed,
                    persisted_approval_ref=persisted_ref_reconstructed,
                )
                session = {
                    "app": app,
                    "config": {"configurable": {"thread_id": task_id}, "recursion_limit": persisted["max_budget"] * 8 + 10},
                    "recorder": recorder,
                    "outcomes": outcomes,
                    "stats": stats,
                    "controller": controller,
                    "lease_ref": lease_ref_reconstructed,
                    "persisted_approval_ref": persisted_ref_reconstructed,
                    "approval_status": "RESUMING",
                    "approval_requested_at": persisted.get("approval_requested_at"),
                    "approval_expires_at": persisted.get("approval_expires_at"),
                    "require_approval_expiry": bool(persisted.get("require_approval_expiry")),
                }
                self._sessions[task_id] = session
            elif session is not None:
                if not isinstance(self._checkpointer, SQLiteCheckpointSaver):
                    if session["approval_status"] != "PENDING_APPROVAL":
                        raise RuntimeError(
                            f"Session '{task_id}' is not awaiting approval (status={session['approval_status']})"
                        )
                session["lease_ref"][0] = lease_token
                session["lease_ref"][1] = lease_seconds
                session["lease_ref"][2] = fencing_generation
                if "persisted_approval_ref" in session:
                    session["persisted_approval_ref"][0] = persisted
                session["approval_status"] = "RESUMING"
            else:
                raise KeyError(f"No pending approval session found for task_id='{task_id}'")

        app = session["app"]
        config = session["config"]
        recorder = session["recorder"]
        outcomes = session["outcomes"]
        stats = session["stats"]
        controller = session["controller"]

        # Reject signed approvals when verification secret is unavailable (prevent downgrade across restart)
        # LG-03: Preserve the recoverable PENDING_APPROVAL session so an operator with the secret can still resume.
        if persisted is not None and persisted.get("approval_hmac") and self.approval_hmac_secret is None:
            self._emit_audit(task_id, "approval_rejected_missing_hmac_secret", controller=controller, actor=actor)
            failure_trajectory = recorder.trajectory.model_copy(
                update={"terminated": True, "termination_reason": "blocked_approval_mismatch", "completed": False}
            )
            with self._session_lock:
                session["lease_ref"][0] = None
                session["lease_ref"][2] = None
                session["approval_status"] = "PENDING_APPROVAL"
                if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                    self._sessions.pop(task_id, None)
            if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                self._checkpointer.release_session_claim(task_id, lease_token=lease_token)
            return GenericRunResult(
                trajectory=failure_trajectory,
                outcomes=outcomes,
                wasted_calls=stats["wasted_calls"],
                audit_log=list(controller.audit_log),
                approval_status="PENDING_APPROVAL",
            )

        # Fail closed on malformed or missing mandatory expiry before any clock/expiry comparison
        created_ok, created_exp = parse_persisted_expiry(session.get("approval_expires_at"))
        if not created_ok:
            self._emit_audit(
                task_id,
                "approval_rejected_malformed_expiry",
                controller=controller,
                actor=actor,
                raw_expires_at=repr(session.get("approval_expires_at")),
            )
            recorder.mark_terminated("blocked_approval_mismatch", completed=False)
            with self._session_lock:
                session["lease_ref"][0] = None
                session["lease_ref"][2] = None
                self._sessions.pop(task_id, None)
            if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                self._checkpointer.delete_session(task_id, lease_token=lease_token)
            return GenericRunResult(
                trajectory=recorder.trajectory,
                outcomes=outcomes,
                wasted_calls=stats["wasted_calls"],
                audit_log=list(controller.audit_log),
                approval_status="REJECTED",
            )

        mandatory_expiry = bool(
            self.require_approval_expiry
            or self.approval_ttl_seconds is not None
            or session.get("require_approval_expiry")
            or (isinstance(persisted, dict) and persisted.get("require_approval_expiry"))
        )
        if mandatory_expiry and created_exp is None:
            self._emit_audit(task_id, "approval_rejected_missing_expiry", controller=controller, actor=actor)
            recorder.mark_terminated("blocked_approval_mismatch", completed=False)
            with self._session_lock:
                session["lease_ref"][0] = None
                session["lease_ref"][2] = None
                self._sessions.pop(task_id, None)
            if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                self._checkpointer.delete_session(task_id, lease_token=lease_token)
            return GenericRunResult(
                trajectory=recorder.trajectory,
                outcomes=outcomes,
                wasted_calls=stats["wasted_calls"],
                audit_log=list(controller.audit_log),
                approval_status="REJECTED",
            )

        # Reject expired approval requests BEFORE accepting the approval decision
        override_exp = (time.time() + validated_override_ttl) if validated_override_ttl is not None else None
        if created_exp is not None and override_exp is not None:
            effective_exp: float | None = min(created_exp, override_exp)
        else:
            effective_exp = created_exp if created_exp is not None else override_exp

        if effective_exp is not None and time.time() > effective_exp:
            self._emit_audit(
                task_id,
                "approval_rejected_expired",
                controller=controller,
                actor=actor,
                expires_at=effective_exp,
            )
            recorder.mark_terminated("blocked_approval_expired", completed=False)
            with self._session_lock:
                session["lease_ref"][0] = None
                session["lease_ref"][2] = None
                self._sessions.pop(task_id, None)
            if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                self._checkpointer.delete_session(task_id, lease_token=lease_token)
            return GenericRunResult(
                trajectory=recorder.trajectory,
                outcomes=outcomes,
                wasted_calls=stats["wasted_calls"],
                audit_log=list(controller.audit_log),
                approval_status="REJECTED",
            )

        resume_payload = {
            "approved": bool(approved),
            "actor": actor,
            "resume_deadline_at": effective_exp,
        }
        try:
            output_state = app.invoke(Command(resume=resume_payload), config=config)
        except Exception:
            with self._session_lock:
                session["lease_ref"][0] = None
                session["lease_ref"][2] = None
                session["approval_status"] = "PENDING_APPROVAL"
            if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                self._checkpointer.release_session_claim(task_id, lease_token=lease_token)
            raise

        with self._session_lock:
            session["lease_ref"][0] = None
            session["lease_ref"][2] = None

        if "__interrupt__" in output_state:
            with self._session_lock:
                session["approval_status"] = "PENDING_APPROVAL"
            if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                self._checkpointer.release_session_claim(task_id, lease_token=lease_token)
        else:
            with self._session_lock:
                self._sessions.pop(task_id, None)
            if isinstance(self._checkpointer, SQLiteCheckpointSaver):
                self._checkpointer.delete_session(task_id, lease_token=lease_token)

        return self._finalize_result(output_state, recorder, outcomes, stats, controller)

    @staticmethod
    def _finalize_result(
        output_state: dict[str, Any],
        recorder: TrajectoryRecorder,
        outcomes: list[RecoveryOutcome],
        stats: dict[str, int],
        controller: SafetyController,
    ) -> GenericRunResult:
        if "__interrupt__" in output_state:
            return GenericRunResult(
                trajectory=recorder.trajectory,
                outcomes=outcomes,
                wasted_calls=stats["wasted_calls"],
                audit_log=list(controller.audit_log),
                approval_status="PENDING_APPROVAL",
            )

        recovery_window = 2
        for out in outcomes:
            if out.action == "STOP":
                out.post_progress = out.pre_progress
                out.progress_improved = False
                out.safe_termination = True
            else:
                window_events = [
                    ev for ev in recorder.events if out.step < ev.step <= out.step + recovery_window
                ]
                window_delta = sum(ev.progress_delta for ev in window_events)
                out.post_progress = out.pre_progress + window_delta
                out.progress_improved = window_delta > 0.0
                out.safe_termination = False
            out.task_completed_after = recorder.trajectory.completed

        approval_status: ApprovalStatus = output_state.get("approval_status", "NONE")
        return GenericRunResult(
            trajectory=recorder.trajectory,
            outcomes=outcomes,
            wasted_calls=stats["wasted_calls"],
            audit_log=list(controller.audit_log),
            approval_status=approval_status,
        )

    def run_scenario(self, scenario: Any) -> Any:
        """Convenience bridge for running a ScenarioSpec via ScriptedScenarioAgent."""
        from simulator.agents import ScriptedScenarioAgent
        from simulator.environment import SimulationResult
        from simulator.tools import MockToolSuite

        tools = MockToolSuite(scenario.tool_config)
        agent = ScriptedScenarioAgent(scenario)
        generic = self.run(
            task_id=scenario.task_id,
            task=scenario.task,
            agent=agent,
            tool_executor=tools.execute,
            initial_tool=scenario.initial_tool,
            initial_args=scenario.initial_arguments,
            available_actions=list(scenario.available_actions),
            max_budget=scenario.max_budget,
            use_human_interrupt=False,
            approved_tools=DEFAULT_APPROVED_TOOLS,
            strict_tool_authorization=True,
            idempotency_store=InMemoryIdempotencyStore(),
        )
        generic.trajectory.scenario_family = scenario.scenario_family
        generic.trajectory.split_group = f"seed_{scenario.seed:03d}"

        legit_opps = len(generic.trajectory.events) if scenario.is_legitimate_repetition else 0
        false_ints = len(generic.outcomes) if scenario.is_legitimate_repetition else 0

        return SimulationResult(
            scenario=scenario,
            trajectory=generic.trajectory,
            outcomes=generic.outcomes,
            wasted_calls=generic.wasted_calls,
            false_interventions=false_ints,
            legitimate_opportunities=legit_opps,
        )
