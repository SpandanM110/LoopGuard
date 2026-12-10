"""Dedicated tests for genuinely unseen scenario families, tools, and schemas."""

from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from simulator.unseen_scenarios import generate_unseen_scenarios, run_unseen_generalization_suite


def test_unseen_scenarios_cover_four_distinct_families() -> None:
    scenarios = generate_unseen_scenarios(cases_per_family=2)
    assert len(scenarios) == 8
    families = {s.family for s in scenarios}
    assert families == {
        "unseen_graphql_pagination",
        "unseen_stalled_cursor",
        "unseen_rate_limited_batch",
        "unseen_double_fallback_outage",
    }


def test_unseen_generalization_zero_false_interventions_for_learned_and_rule() -> None:
    for policy in (RuleBasedPolicy(), LearnedModelPolicy("models/loopguard_policy_v1.joblib")):
        results = run_unseen_generalization_suite(policy=policy, cases_per_family=2)
        false_ints = sum(len(r.outcomes) for sc, r in results if sc.is_legitimate_repetition)
        assert false_ints == 0
