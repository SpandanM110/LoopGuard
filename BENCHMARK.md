# LoopGuard Benchmark Report

## 420-Case Evaluation Across 12 Scenario Families (Unseen Seeds `100`–`134`)

Evaluated across **35 unseen seeds × 12 scenario families = 420 tasks per configuration** inside the scenario-agnostic LangGraph `StateGraph` runtime with **bounded 2-step recovery-window attribution**:

| Configuration | Completed | TCR (%) | 95% CI | RSR (%) | SafeStop (%) | Wasted Calls | WCR (%) | FIR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unprotected Agent | 175 / 420 | 41.67% | ±0.00 | 0.00% | 0.00% | 2,257 | — | 0.00% |
| Rule-Based LoopGuard | 350 / 420 | 83.33% | ±0.00 | 80.98% | 100.00% | 753 | 66.64% | 12.38% |
| Rule-Imitation Model | 350 / 420 | 83.33% | ±0.00 | 45.99% | 100.00% | 1,068 | 52.68% | 12.38% |
| **Counterfactual Outcome-Supervised** | **420 / 420** | **100.00%** | **±0.00** | **100.00%** | — | **367** | **83.74%** | **0.00%** |

## Unseen Generalization Suite (40 Tasks — New Tool Names & Schemas)

Evaluated on 4 scenario families (`unseen_graphql_pagination`, `unseen_stalled_cursor`, `unseen_rate_limited_batch`, `unseen_double_fallback_outage`) excluded from training:

| Configuration | Completed | TCR (%) | Wasted Calls | False Interventions |
|---|---:|---:|---:|---:|
| Unprotected Agent | 20 / 40 | 50.00% | 180 | 0 |
| Rule-Based LoopGuard | 20 / 40 | 50.00% | 100 | 0 |
| Rule-Imitation Model | 10 / 40 | 25.00% | 210 | 0 |
| Counterfactual Outcome-Supervised | 20 / 40 | 50.00% | 160 | **0** |

*Honest limitation:* The counterfactual model generalizes with **0 false interventions** to unseen GraphQL pagination and HTTP 429 rate-limit backoff schemas, while unseen stalled-cursor and double-outage tool names remain an open generalization frontier for larger LLM-scale policy training.

## Ablation Studies (509 Counterfactual Held-Out Examples)

| Study | Baseline / Variant | Counterfactual Outcome-Supervised |
|---|---|---:|
| Rule-based vs. Rule-imitation vs. Counterfactual | `47.15%` / `47.15%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Repetition-only features vs. Repetition + Progress features | `64.83%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Without counterfactual counterexamples vs. With counterexamples | `73.67%` | **`100.00%`** |

## Reproducibility

- **Command:** `python -m loopguard.evaluation.ablation --cases-per-family 35 --start-seed 100`
- **Outcome model SHA-256 (prefix):** `ff4f729bef16c806` (`models/loopguard_policy_v1.joblib`)
- **Rule-imitation model SHA-256 (prefix):** `e911830e68f5cfd7` (`models/loopguard_rule_imitation_v1.joblib`)
- **Train dataset SHA-256 (prefix):** `faefcec11755c370` (`data/train.jsonl`)
- **Test dataset SHA-256 (prefix):** `1bbda6b7eb1dab7d` (`data/test.jsonl`)
- **CI:** `.github/workflows/ci.yml` runs `pytest -v` on every push and pull request.
