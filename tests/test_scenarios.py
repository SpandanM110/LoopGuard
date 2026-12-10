"""Integration tests for deterministic scenarios and P0 benchmark."""

from loopguard.evaluation.metrics import compute_benchmark_metrics
from loopguard.policy.rule_policy import RuleBasedPolicy
from simulator.environment import SimulationEnvironment
from simulator.scenarios import generate_all_scenarios, get_scenario_families


def test_all_eight_scenario_families_exist() -> None:
    families = get_scenario_families()
    assert len(families) == 8
    scenarios = generate_all_scenarios(cases_per_family=2)
    assert len(scenarios) == 16


def test_rule_based_outperforms_unprotected_with_zero_false_interventions() -> None:
    scenarios = generate_all_scenarios(cases_per_family=3, start_seed=0)
    env = SimulationEnvironment()
    policy = RuleBasedPolicy()

    unprotected = [env.run(s, policy=None) for s in scenarios]
    rule_based = [env.run(s, policy=policy) for s in scenarios]

    unprotected_metrics = compute_benchmark_metrics("unprotected", unprotected)
    rule_metrics = compute_benchmark_metrics(
        "rule_based",
        rule_based,
        baseline_wasted_calls=unprotected_metrics.wasted_tool_calls,
    )

    assert rule_metrics.task_completion_rate > unprotected_metrics.task_completion_rate
    assert rule_metrics.false_intervention_rate == 0.0
    assert rule_metrics.wasted_call_reduction is not None
    assert rule_metrics.wasted_call_reduction > 0.0
