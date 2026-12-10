"""Deterministic validation for recovery-policy decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loopguard.schemas import (
    VALID_RECOVERY_ACTIONS,
    ProgressFeatures,
    RecoveryAction,
    RecoveryDecision,
)


@dataclass
class SafetyConfig:
    """Deterministic runtime and safety limits."""

    max_tool_calls: int = 20
    max_recovery_interventions: int = 5
    max_consecutive_retries: int = 2
    max_same_action_repetitions: int = 3
    max_steps_without_progress: int = 4
    minimum_confidence_for_automatic_recovery: float = 0.80
    allow_model_generated_tools: bool = False
    require_human_approval_for_destructive_actions: bool = True
    fail_closed_on_invalid_policy_output: bool = True
    allow_unbounded_retries: bool = False


@dataclass
class ValidationResult:
    """Outcome of validating a policy decision against safety rules."""

    is_valid: bool
    approved_decision: RecoveryDecision
    violations: list[str] = field(default_factory=list)
    fallback_applied: bool = False


class PolicyValidator:
    """Validates and enforces safety invariants on RecoveryDecision outputs."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    def validate(
        self,
        decision: RecoveryDecision | dict[str, Any] | None,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
        approved_tools: set[str] | None = None,
    ) -> ValidationResult:
        """Validate a model or rule decision; fail closed on any violation."""
        violations: list[str] = []

        # 1. Parse/verify structure
        parsed: RecoveryDecision | None = None
        if isinstance(decision, RecoveryDecision):
            parsed = decision
        elif isinstance(decision, dict):
            try:
                parsed = RecoveryDecision.model_validate(decision)
            except Exception as exc:
                violations.append(f"Malformed decision payload: {exc}")
        else:
            violations.append("Missing or invalid policy decision")

        if parsed is None:
            return self._fail_closed(
                reason="Invalid or missing policy output; failing closed to STOP.",
                violations=violations,
            )

        # 2. Action membership
        if parsed.action not in VALID_RECOVERY_ACTIONS or parsed.action not in available_actions:
            violations.append(f"Unsupported or disallowed action: {parsed.action}")
            return self._fail_closed(
                reason=f"Action '{parsed.action}' is not permitted; failing closed.",
                violations=violations,
            )

        # 3. Budget enforcement
        if features.remaining_budget <= 0:
            if parsed.action != "STOP":
                violations.append("Execution budget exhausted")
                return ValidationResult(
                    is_valid=False,
                    approved_decision=RecoveryDecision(
                        action="STOP",
                        confidence=1.0,
                        reason="Execution budget exhausted; stopping safely.",
                        evidence_steps=parsed.evidence_steps,
                        policy_name="safety_controller",
                    ),
                    violations=violations,
                    fallback_applied=True,
                )

        if (
            parsed.action != "CONTINUE"
            and parsed.action != "STOP"
            and features.intervention_count >= self.config.max_recovery_interventions
        ):
            violations.append("Maximum recovery intervention budget reached")
            return ValidationResult(
                is_valid=False,
                approved_decision=RecoveryDecision(
                    action="STOP",
                    confidence=1.0,
                    reason="Maximum recovery intervention budget reached; stopping safely.",
                    evidence_steps=parsed.evidence_steps,
                    policy_name="safety_controller",
                ),
                violations=violations,
                fallback_applied=True,
            )

        # 4. Unbounded retry guard
        if (
            not self.config.allow_unbounded_retries
            and parsed.action == "RETRY_MODIFIED"
            and features.consecutive_errors > self.config.max_consecutive_retries
        ):
            violations.append("Consecutive error retry limit exceeded")
            fallback_action: RecoveryAction = "SWITCH_TOOL" if "SWITCH_TOOL" in available_actions else "STOP"
            return ValidationResult(
                is_valid=False,
                approved_decision=RecoveryDecision(
                    action=fallback_action,
                    confidence=1.0,
                    reason="Retry limit exceeded; escalating away from retry.",
                    evidence_steps=parsed.evidence_steps,
                    policy_name="safety_controller",
                ),
                violations=violations,
                fallback_applied=True,
            )

        # 5. Tool permission guard
        if (
            not self.config.allow_model_generated_tools
            and parsed.suggested_tool is not None
            and approved_tools is not None
            and parsed.suggested_tool not in approved_tools
        ):
            violations.append(f"Unauthorized tool suggested: {parsed.suggested_tool}")
            return self._fail_closed(
                reason=f"Tool '{parsed.suggested_tool}' is not in approved tool list.",
                violations=violations,
            )

        # 6. Destructive action approval guard (skip if already executed with positive progress)
        if (
            self.config.require_human_approval_for_destructive_actions
            and features.last_risk_level == "destructive"
            and not features.task_completion_signal
            and not (features.steps_since_progress == 0 and features.progress_trend > 0)
            and parsed.action not in ("ASK_HUMAN", "STOP")
        ):
            violations.append("Destructive action requires human approval")
            escalate: RecoveryAction = "ASK_HUMAN" if "ASK_HUMAN" in available_actions else "STOP"
            return ValidationResult(
                is_valid=False,
                approved_decision=RecoveryDecision(
                    action=escalate,
                    confidence=1.0,
                    reason="Destructive action intercepted; requiring human approval.",
                    evidence_steps=parsed.evidence_steps,
                    policy_name="safety_controller",
                ),
                violations=violations,
                fallback_applied=True,
            )

        # 7. Minimum confidence for automatic recovery
        if (
            parsed.action in ("RETRY_MODIFIED", "SWITCH_TOOL", "REPLAN")
            and parsed.confidence < self.config.minimum_confidence_for_automatic_recovery
        ):
            violations.append(
                f"Confidence {parsed.confidence:.2f} below threshold "
                f"{self.config.minimum_confidence_for_automatic_recovery:.2f}"
            )
            if features.steps_since_progress >= self.config.max_steps_without_progress:
                fallback: RecoveryAction = "ASK_HUMAN" if "ASK_HUMAN" in available_actions else "STOP"
            else:
                fallback = "CONTINUE"
            return ValidationResult(
                is_valid=False,
                approved_decision=RecoveryDecision(
                    action=fallback,
                    confidence=parsed.confidence,
                    reason=f"Low-confidence recovery ({parsed.confidence:.2f}); safe fallback to {fallback}.",
                    evidence_steps=parsed.evidence_steps,
                    policy_name="safety_controller",
                ),
                violations=violations,
                fallback_applied=True,
            )

        return ValidationResult(is_valid=True, approved_decision=parsed, violations=[])

    @staticmethod
    def _fail_closed(reason: str, violations: list[str]) -> ValidationResult:
        return ValidationResult(
            is_valid=False,
            approved_decision=RecoveryDecision(
                action="STOP",
                confidence=1.0,
                reason=reason,
                evidence_steps=[],
                policy_name="safety_controller",
            ),
            violations=violations,
            fallback_applied=True,
        )
