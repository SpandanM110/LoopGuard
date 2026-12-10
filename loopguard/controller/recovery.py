"""Safety controller enforcing validated decisions, idempotency, and audit logging."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from loopguard.controller.validator import PolicyValidator, SafetyConfig, ValidationResult
from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import (
    ProgressFeatures,
    RecoveryAction,
    RecoveryDecision,
    ToolRiskLevel,
    Trajectory,
)


class SafetyController:
    """Wraps PolicyValidator with exception-safe inference and side-effect protection."""

    def __init__(
        self,
        config: SafetyConfig | None = None,
        approved_tools: set[str] | None = None,
        tool_risk_levels: dict[str, ToolRiskLevel] | None = None,
    ) -> None:
        self.config = config or SafetyConfig()
        self.validator = PolicyValidator(self.config)
        self.approved_tools = approved_tools
        self.tool_risk_levels = tool_risk_levels or {}
        self._succeeded_side_effects: set[str] = set()
        self._lock = threading.Lock()
        self.audit_log: list[dict[str, Any]] = []

    def get_tool_risk(self, tool_name: str) -> ToolRiskLevel:
        """Return pre-execution risk classification; unknown tools fail closed as 'high'."""
        return self.tool_risk_levels.get(tool_name, "high")

    def is_tool_authorized(self, tool_name: str) -> bool:
        """Return True if tool_name is permitted by approved_tools (when configured)."""
        if self.approved_tools is None:
            return True
        return tool_name in self.approved_tools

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

    def can_execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        risk_level: ToolRiskLevel,
    ) -> bool:
        """Prevent duplicate execution of succeeded side-effecting operations (thread-safe)."""
        if risk_level == "low":
            return True
        fp = self._call_fingerprint(tool_name, arguments)
        with self._lock:
            return fp not in self._succeeded_side_effects

    def record_tool_outcome(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        risk_level: ToolRiskLevel,
        error: str | None,
    ) -> None:
        """Record successful non-low-risk tool calls for idempotency enforcement (thread-safe)."""
        if risk_level != "low" and error is None:
            fp = self._call_fingerprint(tool_name, arguments)
            with self._lock:
                self._succeeded_side_effects.add(fp)
