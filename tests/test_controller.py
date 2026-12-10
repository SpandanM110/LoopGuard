"""Unit tests for PolicyValidator and SafetyController."""

from loopguard.controller.recovery import SafetyController
from loopguard.controller.validator import PolicyValidator, SafetyConfig
from loopguard.monitoring.trajectory import TrajectoryRecorder
from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import ProgressFeatures, RecoveryAction, RecoveryDecision, Trajectory

ALL_ACTIONS: list[RecoveryAction] = [
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP",
]


class _BrokenPolicy(RecoveryPolicy):
    def decide(self, task: str, trajectory: Trajectory, features: ProgressFeatures, available_actions: list[RecoveryAction]) -> RecoveryDecision:
        raise RuntimeError("Model inference timed out")


def test_validator_fails_closed_on_malformed_or_disallowed_action() -> None:
    validator = PolicyValidator()
    features = ProgressFeatures(remaining_budget=5)

    res_none = validator.validate(None, features, ALL_ACTIONS)
    assert res_none.is_valid is False
    assert res_none.approved_decision.action == "STOP"
    assert res_none.fallback_applied is True

    res_bad = validator.validate({"action": "HACK_SYSTEM", "confidence": 0.99, "reason": "bad"}, features, ALL_ACTIONS)
    assert res_bad.is_valid is False
    assert res_bad.approved_decision.action == "STOP"


def test_validator_enforces_destructive_human_approval() -> None:
    validator = PolicyValidator(SafetyConfig(require_human_approval_for_destructive_actions=True))
    features = ProgressFeatures(remaining_budget=5, last_risk_level="destructive", task_completion_signal=False)
    decision = RecoveryDecision(action="RETRY_MODIFIED", confidence=0.95, reason="Retry destructive call")

    res = validator.validate(decision, features, ALL_ACTIONS)
    assert res.is_valid is False
    assert res.approved_decision.action == "ASK_HUMAN"


def test_validator_rejects_low_confidence_automatic_recovery() -> None:
    validator = PolicyValidator(SafetyConfig(minimum_confidence_for_automatic_recovery=0.80))
    features = ProgressFeatures(remaining_budget=5, steps_since_progress=1)
    decision = RecoveryDecision(action="RETRY_MODIFIED", confidence=0.55, reason="Uncertain retry")

    res = validator.validate(decision, features, ALL_ACTIONS)
    assert res.is_valid is False
    assert res.approved_decision.action == "CONTINUE"


def test_validator_rejects_unauthorized_tool() -> None:
    validator = PolicyValidator(SafetyConfig(allow_model_generated_tools=False))
    features = ProgressFeatures(remaining_budget=5)
    decision = RecoveryDecision(
        action="SWITCH_TOOL",
        confidence=0.95,
        reason="Switch to custom shell",
        suggested_tool="bash_exec",
    )
    res = validator.validate(decision, features, ALL_ACTIONS, approved_tools={"query_records", "alternative_search"})
    assert res.is_valid is False
    assert res.approved_decision.action == "STOP"


def test_safety_controller_catches_policy_exception_and_blocks_duplicate_side_effects() -> None:
    controller = SafetyController()
    rec = TrajectoryRecorder(task_id="t1", task="Test", max_budget=5)
    features = ProgressFeatures(remaining_budget=5)

    res = controller.evaluate_policy_safely(_BrokenPolicy(), "Test", rec.trajectory, features, ALL_ACTIONS)
    assert res.is_valid is False
    assert res.approved_decision.action == "STOP"
    assert len(controller.audit_log) == 1

    # Atomic idempotency reservation check for medium/destructive tools
    assert controller.reserve_tool_execution("execute_sensitive_action", {"id": "1"}, "destructive") is True
    controller.complete_tool_execution("execute_sensitive_action", {"id": "1"}, "destructive", error=None)
    assert controller.reserve_tool_execution("execute_sensitive_action", {"id": "1"}, "destructive") is False
