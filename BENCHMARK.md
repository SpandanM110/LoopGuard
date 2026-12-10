# LoopGuard Benchmark Report

## 420-Case Evaluation Across 12 Scenario Families (Unseen Seeds `100`–`134`)

Evaluated across **35 unseen seeds × 12 scenario families = 420 tasks per configuration** inside the scenario-agnostic LangGraph `StateGraph` runtime with **bounded 2-step recovery-window attribution** and **95% Wilson score binomial confidence intervals** (`wilson_score_95`):

| Configuration | Completed | TCR (%) | 95% Wilson CI | RSR (%) | SafeStop (%) | Wasted Calls | WCR (%) | FIR (%) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Unprotected Agent | 175 / 420 | 41.67% | `[37.05%, 46.44%]` | 0.00% | 0.00% | 2,257 | — | 0.00% |
| Rule-Based LoopGuard | 350 / 420 | 83.33% | `[79.47%, 86.59%]` | 80.98% | 100.00% | 753 | 66.64% | 12.38% |
| Rule-Imitation Model | 350 / 420 | 83.33% | `[79.47%, 86.59%]` | 45.99% | 100.00% | 1,068 | 52.68% | 12.38% |
| **Counterfactual Outcome-Supervised** | **420 / 420** | **100.00%** | **`[99.09%, 100.00%]`** | **100.00%** | — | **367** | **83.74%** | **0.00%** |

## Unseen Generalization Suite (40 Tasks — New Tool Names & Schemas)

Evaluated on 4 scenario families (`unseen_graphql_pagination`, `unseen_stalled_cursor`, `unseen_rate_limited_batch`, `unseen_double_fallback_outage`) excluded from training (raw artifact: [`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json)):

| Configuration | Completed | TCR (%) | 95% Wilson CI | Wasted Calls | False Interventions |
|---|---:|---:|---|---:|---:|
| Unprotected Agent | 20 / 40 | 50.00% | `[35.20%, 64.80%]` | 180 | 0 |
| Rule-Based LoopGuard | 20 / 40 | 50.00% | `[35.20%, 64.80%]` | 100 | 0 |
| Rule-Imitation Model | 10 / 40 | 25.00% | `[14.19%, 40.19%]` | 210 | 0 |
| Counterfactual Outcome-Supervised | 20 / 40 | 50.00% | `[35.20%, 64.80%]` | 160 | **0** |

*Preliminary finding:* On completely unseen tool names and schemas, the counterfactual model achieves **50.00% TCR** with **0 false interventions** (matching `RuleBasedPolicy`'s 50.00% TCR and outperforming `RuleImitation`'s 25.00%, though `RuleBasedPolicy` wastes fewer calls at 100 vs. 160). This is an initial generalization baseline, not yet a demonstrated advantage over rules on unseen schemas.

## Ablation Studies (509 Counterfactual Held-Out Examples)

| Study | Baseline / Variant | Counterfactual Outcome-Supervised |
|---|---|---:|
| Rule-based vs. Rule-imitation vs. Counterfactual | `47.15%` / `47.15%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Repetition-only features vs. Repetition + Progress features | `64.83%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Without counterfactual counterexamples vs. With counterexamples | `73.67%` | **`100.00%`** |

## Reproducibility

- **Command:** `python -m loopguard.evaluation.ablation --cases-per-family 35 --start-seed 100`
- **Raw Artifacts:** [`benchmarks/results/p2_400_benchmark.json`](benchmarks/results/p2_400_benchmark.json), [`benchmarks/results/p2_ablations.json`](benchmarks/results/p2_ablations.json), [`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json)
- **Outcome model SHA-256 (prefix):** `ff4f729bef16c806` (`models/loopguard_policy_v1.joblib`)
- **Rule-imitation model SHA-256 (prefix):** `e911830e68f5cfd7` (`models/loopguard_rule_imitation_v1.joblib`)
- **Train / Test dataset SHA-256 (prefix):** `faefcec11755c370` / `1bbda6b7eb1dab7d`
- **CI:** `.github/workflows/ci.yml` runs `pytest -v` (29 tests) on every push and pull request.
