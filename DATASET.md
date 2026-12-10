# LoopGuard Dataset Design

## Objective

Train and evaluate recovery policies that distinguish **unproductive stagnation** from **legitimate repetition** (e.g., pagination, batch item processing, bounded retries) using only task context and execution history.

## Dataset Splits & Leakage Prevention

Generated via `python -m training.generate_dataset`:

| Split | Examples | Seed Range | Purpose |
|---|---:|---|---|
| Training (`data/train.jsonl`) | 1,427 | `seed_000`–`seed_064` | Policy training |
| Validation (`data/validation.jsonl`) | 242 | `seed_065`–`seed_075` | Hyperparameter & threshold validation |
| Held-out Test (`data/test.jsonl`) | 377 | `seed_076`–`seed_092` | Unseen evaluation |
| **Total** | **2,046** | **93 distinct seeds** | **Zero seed/group overlap** |

Each record is tagged with `split_group` (`seed_XXX`) and deduplicated by `(task, trajectory, target_action)`. Unit tests in `tests/test_learned_policy.py` assert disjoint `split_group` sets across all three splits.

## Scenario Families & Hard Negatives

All eight scenario families are represented:
- `repeated_identical_calls` (`RETRY_MODIFIED`)
- `legitimate_pagination` (`CONTINUE` — hard negative)
- `temporary_api_failure` (bounded `CONTINUE` retries)
- `persistent_api_failure` (`SWITCH_TOOL` / `STOP`)
- `repeated_search_results` (`RETRY_MODIFIED` / `SWITCH_TOOL`)
- `goal_drift` (`REPLAN`)
- `high_risk_ambiguity` (`ASK_HUMAN`)
- `productive_repetition` (`CONTINUE` — hard negative)

## Adaption SFT Format

`python -m training.prepare_adaption` exports `data/processed/adaption_{train,validation,test}.jsonl` in chat instruction/completion format (`system`, `user`, `assistant` JSON) for **Adaption Adaptive Data + AutoScientist SFT**.
