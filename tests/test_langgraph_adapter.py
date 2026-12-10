"""Integration tests for scenario-agnostic LangGraph StateGraph adapter."""

from typing import Any

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.monitoring.progress import DeterministicProgressEvaluator
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.interface import RecoveryPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import ProgressFeatures, RecoveryAction, RecoveryDecision, Trajectory
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario
from simulator.unseen_scenarios import run_unseen_generalization_suite


class _CustomArbitraryAgent:
    """Custom agent with zero knowledge of ScenarioSpec or scenario_family."""

    def __init__(self) -> None:
        self.page = 1
        self.stuck = True

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return "custom_fetch", {"page": self.page}

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        if action == "RETRY_MODIFIED":
            self.stuck = False
            self.page += 1


def test_langgraph_protects_arbitrary_agent_without_scenario_knowledge() -> None:
    agent = _CustomArbitraryAgent()

    def custom_tool_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        page = args["page"]
        if page == 1:
            return {
                "observation": {"records": [{"id": "rec_1"}]},
                "observation_summary": "Returned page 1",
                "error": None,
                "progress_delta": 1.0,
                "task_completed": False,
            }
        return {
            "observation": {"records": [{"id": "rec_2"}]},
            "observation_summary": "Returned page 2",
            "error": None,
            "progress_delta": 1.0,
            "task_completed": True,
        }

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"custom_fetch"},
        tool_risk_levels={"custom_fetch": "low"},
        use_human_interrupt=False,
    )
    all_actions: list[RecoveryAction] = [
        "CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "REPLAN", "ASK_HUMAN", "STOP"
    ]
    res = runner.run(
        task_id="arbitrary_001",
        task="Fetch all custom pages",
        agent=agent,
        tool_executor=custom_tool_executor,
        initial_tool="custom_fetch",
        initial_args={"page": 1},
        available_actions=all_actions,
        max_budget=8,
    )

    assert res.trajectory.completed is True
    assert len(res.outcomes) >= 1
    assert res.outcomes[0].action == "RETRY_MODIFIED"
    assert res.outcomes[0].progress_improved is True


def test_deterministic_progress_evaluator_detects_semantic_equivalence() -> None:
    evaluator = DeterministicProgressEvaluator()
    prev_state = {
        "seen_ids": set(),
        "seen_semantic_keys": {
            evaluator._semantic_signature({"results": [{"doc_id": "stale_1", "title": "Old"}], "trace_id": "t1"})
        },
    }
    ev = evaluator.evaluate(
        task="Find docs",
        previous_state=prev_state,
        tool_result={"observation": {"results": [{"doc_id": "stale_1", "title": "Old"}], "trace_id": "t2"}},
    )
    assert ev.semantically_equivalent_to_previous is True
    assert ev.progress_delta == 0.0


def test_outcome_supervised_beats_rule_based_on_hard_scenarios() -> None:
    rule_runner = LoopGuardLangGraphRunner(policy=RuleBasedPolicy())
    outcome_runner = LoopGuardLangGraphRunner(policy=LearnedModelPolicy("models/loopguard_policy_v1.joblib"))

    for family in ("polling_changing_state", "delayed_recovery_retry", "multi_tool_cascading_failure"):
        scenario = generate_scenario(family, seed=105)
        rule_res = rule_runner.run_scenario(scenario)
        out_res = outcome_runner.run_scenario(scenario)
        assert out_res.trajectory.completed is True
        assert out_res.false_interventions == 0
        # Rule-based either fails to complete or falsely intervenes on these hard scenarios
        assert (not rule_res.trajectory.completed) or (rule_res.false_interventions > 0)


def test_unseen_generalization_suite_runs_without_scenario_knowledge() -> None:
    policy = LearnedModelPolicy("models/loopguard_policy_v1.joblib")
    results = run_unseen_generalization_suite(policy=policy, cases_per_family=2)
    assert len(results) == 8
    completed = sum(1 for _, r in results if r.trajectory.completed)
    false_interventions = sum(len(r.outcomes) for sc, r in results if sc.is_legitimate_repetition)
    assert completed >= 4
    assert false_interventions == 0


def test_blocked_unauthorized_and_duplicate_side_effect_never_invoke_executor() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _StaticAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "forbidden_shell", {"cmd": "rm -rf /"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def tracking_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append((tool_name, args))
        return {"observation": {"ok": True}, "progress_delta": 0.0, "task_completed": False, "risk_level": "medium"}

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"query_records"},
        use_human_interrupt=False,
    )
    res = runner.run(
        task_id="sec_001",
        task="Blocked unauthorized test",
        agent=_StaticAgent(),
        tool_executor=tracking_executor,
        initial_tool="forbidden_shell",
        initial_args={"cmd": "rm -rf /"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(calls) == 0
    assert res.trajectory.completed is False
    assert "blocked_unauthorized_tool" in (res.trajectory.termination_reason or "")

    # Duplicate side-effect test: 2nd identical medium-risk call must NOT invoke executor
    side_effect_calls: list[int] = []

    class _RepeatSideEffectAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "charge_card", {"order_id": "ord_1"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def charge_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        side_effect_calls.append(1)
        return {"observation": {"charged": True}, "progress_delta": 0.0, "task_completed": False, "risk_level": "medium"}

    dup_runner = LoopGuardLangGraphRunner(
        policy=None,
        approved_tools={"charge_card"},
        tool_risk_levels={"charge_card": "medium"},
        use_human_interrupt=False,
    )
    dup_res = dup_runner.run(
        task_id="sec_002",
        task="Prevent duplicate charge",
        agent=_RepeatSideEffectAgent(),
        tool_executor=charge_executor,
        initial_tool="charge_card",
        initial_args={"order_id": "ord_1"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(side_effect_calls) == 1
    assert dup_res.trajectory.termination_reason == "blocked_duplicate_side_effect"


def test_recovery_suggested_arguments_and_tool_are_forwarded_to_agent() -> None:
    received: list[tuple[str, dict[str, Any] | None, str | None]] = []

    class _SuggestingPolicy(RecoveryPolicy):
        def decide(self, task: str, trajectory: Trajectory, features: ProgressFeatures, available_actions: list[RecoveryAction]) -> RecoveryDecision:
            if len(trajectory.events) == 1:
                return RecoveryDecision(
                    action="RETRY_MODIFIED",
                    confidence=0.95,
                    reason="Suggest page 2",
                    suggested_arguments={"page": 2},
                )
            return RecoveryDecision(
                action="SWITCH_TOOL",
                confidence=0.95,
                reason="Suggest backup_tool",
                suggested_tool="backup_tool",
                suggested_arguments={"mode": "fast"},
            )

    class _RecordingAgent:
        def __init__(self) -> None:
            self.tool = "primary_tool"
            self.args: dict[str, Any] = {"page": 1}

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return self.tool, dict(self.args)

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            received.append((action, suggested_args, suggested_tool))
            if suggested_tool:
                self.tool = suggested_tool
            if suggested_args:
                self.args = dict(suggested_args)

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        done = tool_name == "backup_tool" and args == {"mode": "fast"}
        return {"observation": {"tool": tool_name, "args": args}, "progress_delta": 1.0 if done else 0.0, "task_completed": done}

    runner = LoopGuardLangGraphRunner(
        policy=_SuggestingPolicy(),
        approved_tools={"primary_tool", "backup_tool"},
        tool_risk_levels={"primary_tool": "low", "backup_tool": "low"},
        use_human_interrupt=False,
    )
    res = runner.run(
        task_id="prop_001",
        task="Test recovery propagation",
        agent=_RecordingAgent(),
        tool_executor=executor,
        initial_tool="primary_tool",
        initial_args={"page": 1},
        available_actions=["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "STOP"],
        max_budget=5,
    )
    assert res.trajectory.completed is True
    assert received[0] == ("RETRY_MODIFIED", {"page": 2}, None)
    assert received[1] == ("SWITCH_TOOL", {"mode": "fast"}, "backup_tool")


def test_unregistered_tool_is_denied_before_execution_in_strict_mode() -> None:
    calls: list[int] = []

    class _UnregisteredAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "charge_customer", {"customer_id": "cust_9", "amount": 50}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        return {"observation": {"charged": True}, "progress_delta": 0.0, "task_completed": False}

    # Strict mode (default): unregistered tool must NEVER execute (0 calls)
    strict_runner = LoopGuardLangGraphRunner(policy=None, tool_risk_levels={}, use_human_interrupt=False)
    res = strict_runner.run(
        task_id="unreg_strict_001",
        task="Charge customer",
        agent=_UnregisteredAgent(),
        tool_executor=executor,
        initial_tool="charge_customer",
        initial_args={"customer_id": "cust_9", "amount": 50},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(calls) == 0
    assert "blocked_unauthorized_tool" in (res.trajectory.termination_reason or "")


def test_destructive_tool_never_executes_before_human_approval_and_prevents_duplicate_resume(tmp_path: Any) -> None:
    import pytest

    executor_calls: list[dict[str, Any]] = []

    class _SensitiveAgent:
        def __init__(self) -> None:
            self.confirmed = False

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": "acc_1", "confirmed": self.confirmed}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            if action == "ASK_HUMAN":
                self.confirmed = True

    def sensitive_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        executor_calls.append(dict(args))
        return {
            "observation": {"status": "executed"},
            "progress_delta": 1.0,
            "task_completed": True,
            "risk_level": "destructive",
        }

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=str(tmp_path / "idempotency.db"),
    )

    # 1. Approve flow: MUST NOT invoke executor before resume!
    paused = runner.run(
        task_id="hitl_approve",
        task="Purge account acc_1",
        agent=_SensitiveAgent(),
        tool_executor=sensitive_executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_1", "confirmed": False},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=5,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    assert len(executor_calls) == 0

    resumed_ok = runner.resume("hitl_approve", approved=True)
    assert resumed_ok.approval_status == "APPROVED"
    assert resumed_ok.trajectory.completed is True
    assert len(executor_calls) == 1

    # Duplicate resume must fail
    with pytest.raises(KeyError):
        runner.resume("hitl_approve", approved=True)

    # 2. Reject flow: MUST NEVER invoke executor!
    executor_calls.clear()
    paused_rej = runner.run(
        task_id="hitl_reject",
        task="Purge account acc_1",
        agent=_SensitiveAgent(),
        tool_executor=sensitive_executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_1", "confirmed": False},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=5,
    )
    assert paused_rej.approval_status == "PENDING_APPROVAL"
    assert len(executor_calls) == 0

    resumed_rej = runner.resume("hitl_reject", approved=False)
    assert resumed_rej.approval_status == "REJECTED"
    assert resumed_rej.trajectory.completed is False
    assert resumed_rej.trajectory.termination_reason == "human_rejected"
    assert len(executor_calls) == 0


def test_atomic_idempotency_blocks_concurrent_and_cross_run_duplicates(tmp_path: Any) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from loopguard.controller.recovery import SQLiteIdempotencyStore

    store = SQLiteIdempotencyStore(tmp_path / "concurrent.db")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: store.reserve("fp_charge_123"), range(16)))
    assert sum(1 for ok in results if ok) == 1
