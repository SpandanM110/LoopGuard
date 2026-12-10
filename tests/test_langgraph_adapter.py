"""Integration tests for LangGraph StateGraph adapter."""

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.policy.rule_policy import RuleBasedPolicy
from simulator.scenarios import generate_all_scenarios


def test_langgraph_runner_executes_all_eight_scenarios_with_rule_policy() -> None:
    scenarios = generate_all_scenarios(cases_per_family=1, start_seed=0)
    runner = LoopGuardLangGraphRunner(policy=RuleBasedPolicy())

    results = [runner.run_scenario(s) for s in scenarios]
    assert len(results) == 8
    assert all(r.trajectory.completed for r in results)
    assert sum(r.false_interventions for r in results) == 0
