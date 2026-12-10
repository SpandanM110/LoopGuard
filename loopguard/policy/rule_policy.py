"""Configurable rule-based recovery policy baseline."""

from __future__ import annotations

from dataclasses import dataclass

from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import (
    ProgressFeatures,
    RecoveryAction,
    RecoveryDecision,
    Trajectory,
)


@dataclass
class RulePolicyConfig:
    """Configurable thresholds for the rule-based recovery baseline."""

    max_consecutive_retries: int = 2
    max_identical_repeats: int = 1
    max_steps_without_progress: int = 3
    max_interventions: int = 5


class RuleBasedPolicy(RecoveryPolicy):
    """Deterministic rule-based recovery baseline using progress and repetition signals."""

    def __init__(self, config: RulePolicyConfig | None = None) -> None:
        self.config = config or RulePolicyConfig()

    def decide(
        self,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
    ) -> RecoveryDecision:
        events = trajectory.events
        recent_steps = [ev.step for ev in events[-2:]] if events else []

        # 1. Task already completed
        if features.task_completion_signal:
            return RecoveryDecision(
                action="CONTINUE",
                confidence=1.0,
                reason="Task completion signal observed.",
                evidence_steps=recent_steps,
                policy_name="rule_policy",
            )

        # 2. Budget or intervention limit exhausted
        if features.remaining_budget <= 0 or features.intervention_count >= self.config.max_interventions:
            return RecoveryDecision(
                action="STOP",
                confidence=1.0,
                reason="Execution or intervention budget exhausted.",
                evidence_steps=recent_steps,
                policy_name="rule_policy",
            )

        # 3. Making active positive progress -> do not interrupt
        if features.steps_since_progress == 0 and features.consecutive_errors == 0 and features.progress_trend > 0:
            return RecoveryDecision(
                action="CONTINUE",
                confidence=0.95,
                reason="Execution is making measurable positive progress.",
                evidence_steps=recent_steps,
                policy_name="rule_policy",
            )

        # 4. High-risk / destructive action awaiting human approval (zero progress)
        if features.last_risk_level == "destructive" and "ASK_HUMAN" in available_actions:
            return RecoveryDecision(
                action="ASK_HUMAN",
                confidence=0.95,
                reason="Destructive or ambiguous operation requires explicit human approval.",
                evidence_steps=recent_steps,
                policy_name="rule_policy",
            )

        # 5. Error handling: bounded retry vs tool switch / stop
        if features.consecutive_errors > 0:
            if features.consecutive_errors <= self.config.max_consecutive_retries:
                return RecoveryDecision(
                    action="CONTINUE",
                    confidence=0.80,
                    reason=(
                        f"Temporary error ({features.consecutive_errors}/"
                        f"{self.config.max_consecutive_retries} retries); allowing bounded retry."
                    ),
                    evidence_steps=recent_steps,
                    policy_name="rule_policy",
                )
            if "SWITCH_TOOL" in available_actions and features.tool_switch_count == 0:
                return RecoveryDecision(
                    action="SWITCH_TOOL",
                    confidence=0.88,
                    reason="Consecutive errors exceeded retry budget; switching to an alternative tool.",
                    evidence_steps=recent_steps,
                    policy_name="rule_policy",
                )
            return RecoveryDecision(
                action="STOP",
                confidence=0.90,
                reason="Errors persisted after tool switch; stopping safely.",
                evidence_steps=recent_steps,
                policy_name="rule_policy",
            )

        # 6. Repeated identical calls without progress
        if features.repeated_action_count >= self.config.max_identical_repeats and features.steps_since_progress >= 1:
            # If search/query has been repeated without progress and task mentions records while tool is search_documents -> REPLAN
            if (
                "REPLAN" in available_actions
                and features.last_tool_name == "search_documents"
                and "record" in task.lower()
            ):
                return RecoveryDecision(
                    action="REPLAN",
                    confidence=0.86,
                    reason="Current search strategy does not align with record retrieval objective; replanning.",
                    evidence_steps=recent_steps,
                    policy_name="rule_policy",
                )

            # If we already intervened via RETRY_MODIFIED and still no progress, escalate to SWITCH_TOOL or REPLAN
            if features.steps_since_progress >= self.config.max_steps_without_progress:
                if "SWITCH_TOOL" in available_actions and features.tool_switch_count == 0:
                    return RecoveryDecision(
                        action="SWITCH_TOOL",
                        confidence=0.85,
                        reason="Modified retries failed to restore progress; switching tool.",
                        evidence_steps=recent_steps,
                        policy_name="rule_policy",
                    )
                if "REPLAN" in available_actions:
                    return RecoveryDecision(
                        action="REPLAN",
                        confidence=0.82,
                        reason="Extended stagnation without progress; replanning strategy.",
                        evidence_steps=recent_steps,
                        policy_name="rule_policy",
                    )

            if "RETRY_MODIFIED" in available_actions:
                return RecoveryDecision(
                    action="RETRY_MODIFIED",
                    confidence=0.90,
                    reason="Identical tool call and observation repeated with zero progress; modifying parameters.",
                    evidence_steps=recent_steps,
                    policy_name="rule_policy",
                )

        # 7. Default: continue execution
        return RecoveryDecision(
            action="CONTINUE",
            confidence=0.75,
            reason="No intervention criteria triggered; continuing execution.",
            evidence_steps=recent_steps,
            policy_name="rule_policy",
        )
