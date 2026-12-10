"""Integration tests for scenario-agnostic LangGraph StateGraph adapter."""

from typing import Any

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.monitoring.progress import DeterministicProgressEvaluator
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import RecoveryAction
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

    runner = LoopGuardLangGraphRunner(policy=RuleBasedPolicy())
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
