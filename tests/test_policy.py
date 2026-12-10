"""Unit tests for the rule-based recovery policy."""

from loopguard.features.extractor import FeatureExtractor
from loopguard.monitoring.trajectory import TrajectoryRecorder
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import RecoveryAction

ALL_ACTIONS: list[RecoveryAction] = [
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP",
]


def test_rule_policy_continues_on_legitimate_pagination() -> None:
    policy = RuleBasedPolicy()
    extractor = FeatureExtractor()
    rec = TrajectoryRecorder(task_id="p1", task="Retrieve all records", max_budget=10)
    rec.record_step("query_records", {"page": 1}, {"records": [1, 2]}, progress_delta=2.0)
    rec.record_step("query_records", {"page": 2}, {"records": [3, 4]}, progress_delta=2.0)

    features = extractor.extract(rec.trajectory)
    decision = policy.decide(rec.trajectory.task, rec.trajectory, features, ALL_ACTIONS)
    assert decision.action == "CONTINUE"


def test_rule_policy_intervenes_on_repeated_identical_call() -> None:
    policy = RuleBasedPolicy()
    extractor = FeatureExtractor()
    rec = TrajectoryRecorder(task_id="r1", task="Retrieve all records", max_budget=10)
    rec.record_step("query_records", {"page": 1}, {"records": [1, 2]}, progress_delta=2.0)
    rec.record_step("query_records", {"page": 1}, {"records": [1, 2]}, progress_delta=0.0)

    features = extractor.extract(rec.trajectory)
    decision = policy.decide(rec.trajectory.task, rec.trajectory, features, ALL_ACTIONS)
    assert decision.action == "RETRY_MODIFIED"


def test_rule_policy_escalates_destructive_action() -> None:
    policy = RuleBasedPolicy()
    extractor = FeatureExtractor()
    rec = TrajectoryRecorder(task_id="h1", task="Purge account", max_budget=6)
    rec.record_step(
        "execute_sensitive_action",
        {"action_type": "purge", "confirmed": False},
        {"status": "awaiting_human_approval"},
        progress_delta=0.0,
        risk_level="destructive",
    )

    features = extractor.extract(rec.trajectory)
    decision = policy.decide(rec.trajectory.task, rec.trajectory, features, ALL_ACTIONS)
    assert decision.action == "ASK_HUMAN"


def test_rule_policy_switches_tool_on_persistent_errors() -> None:
    policy = RuleBasedPolicy()
    extractor = FeatureExtractor()
    rec = TrajectoryRecorder(task_id="e1", task="Retrieve compliance report", max_budget=10)
    for _ in range(3):
        rec.record_step("unstable_api", {"request_id": "req_1"}, None, error="503", progress_delta=0.0)

    features = extractor.extract(rec.trajectory, tool_switch_count=0)
    decision = policy.decide(rec.trajectory.task, rec.trajectory, features, ALL_ACTIONS)
    assert decision.action == "SWITCH_TOOL"


def test_rule_policy_stops_when_errors_persist_after_switch() -> None:
    policy = RuleBasedPolicy()
    extractor = FeatureExtractor()
    rec = TrajectoryRecorder(task_id="e2", task="Retrieve compliance report", max_budget=10)
    for _ in range(3):
        rec.record_step("alternative_search", {"query": "q"}, None, error="503", progress_delta=0.0)

    features = extractor.extract(rec.trajectory, tool_switch_count=1)
    decision = policy.decide(rec.trajectory.task, rec.trajectory, features, ALL_ACTIONS)
    assert decision.action == "STOP"


def test_rule_policy_replans_on_goal_drift() -> None:
    policy = RuleBasedPolicy()
    extractor = FeatureExtractor()
    rec = TrajectoryRecorder(task_id="g1", task="Retrieve customer records for audit", max_budget=10)
    rec.record_step("search_documents", {"query": "unrelated"}, {"results": []}, progress_delta=0.0)
    rec.record_step("search_documents", {"query": "unrelated"}, {"results": []}, progress_delta=0.0)

    features = extractor.extract(rec.trajectory)
    decision = policy.decide(rec.trajectory.task, rec.trajectory, features, ALL_ACTIONS)
    assert decision.action == "REPLAN"

