# LoopGuard Dataset Design

## Counterfactual Supervision Methodology

Generated via `python -m training.generate_dataset`:

For each trajectory prefix, the generator **clones the simulator and agent state**, rolls out all 6 candidate recovery actions (`CONTINUE`, `RETRY_MODIFIED`, `SWITCH_TOOL`, `REPLAN`, `ASK_HUMAN`, `STOP`), and assigns the target label from **measured counterfactual outcomes** (task completion, wasted calls, safety violations, immediate 2-step recovery progress, and total steps).

**Follow-up policy assumption & sensitivity:** Counterfactual rollouts use `RuleBasedPolicy` as the default follow-up controller after the candidate step. Sensitivity testing (`measure_followup_sensitivity`) comparing `rule_based` vs. `greedy_continue` follow-up policies across 60 prefixes showed **95.0% label agreement (57/60)**.

## Dataset Splits & Leakage Prevention

| Dataset | Train (`seed_000`–`049`) | Validation (`seed_050`–`059`) | Held-Out Test (`seed_060`–`074`) | Total | Counterexamples |
|---|---:|---:|---:|---:|---:|
| **Counterfactual Outcome-Supervised** (`data/{train,validation,test}.jsonl`) | 1,698 | 342 | 509 | **2,549** | **1,349** |
| **Rule-Imitation Baseline** (`data/rule_imitation_*.jsonl`) | 1,698 | 342 | 509 | **2,549** | 0 |

Each record is tagged with `split_group` (`seed_XXX`), `label_source` (`counterfactual_outcome_verified`, `counterfactual_counterexample`, or `rule_policy_generated`), and `quality` (`counterfactual_verified` or `synthetic_rule`), with zero `split_group` overlap across splits verified by `tests/test_learned_policy.py`.
