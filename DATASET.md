# LoopGuard Dataset Design

## Objective

Train and evaluate recovery policies on **outcome-verified labels** (not merely rule-imitation labels) so the model learns when static rules fail or falsely intervene.

## Dataset Splits & Leakage Prevention

Generated via `python -m training.generate_dataset`:

| Dataset | Train (`seed_000`–`049`) | Validation (`seed_050`–`059`) | Held-Out Test (`seed_060`–`074`) | Total | Counterexamples |
|---|---:|---:|---:|---:|---:|
| **Outcome-Supervised** (`data/{train,validation,test}.jsonl`) | 1,722 | 348 | 517 | **2,587** | **262** |
| **Rule-Imitation Baseline** (`data/rule_imitation_*.jsonl`) | 1,722 | 348 | 517 | **2,587** | 0 |

Each record is tagged with `split_group` (`seed_XXX`), `label_source` (`outcome_verified`, `outcome_counterexample`, or `rule_policy_generated`), and `quality` (`outcome_verified` or `synthetic_rule`), with zero `split_group` overlap across splits verified by `tests/test_learned_policy.py`.

## Scenario Families (12 Total)

- Original 8: `repeated_identical_calls`, `legitimate_pagination`, `temporary_api_failure`, `persistent_api_failure`, `repeated_search_results`, `goal_drift`, `high_risk_ambiguity`, `productive_repetition`
- Hard 4 (where static thresholds fail): `polling_changing_state`, `semantically_equivalent_observations`, `delayed_recovery_retry`, `multi_tool_cascading_failure`
