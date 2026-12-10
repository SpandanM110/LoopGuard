# LoopGuard Benchmark Report

## 420-Case Evaluation Across 12 Scenario Families (Unseen Seeds `100`–`134`)

Evaluated across **35 unseen seeds × 12 scenario families = 420 tasks per configuration** inside the scenario-agnostic LangGraph `StateGraph` runtime with **bounded 2-step recovery-window attribution**, **95% Wilson score intervals**, and **exploratory cluster-aware 95% bootstrap CIs** (1,000 replicates resampling the 12 scenario-family clusters; exploratory due to small cluster count $N=12$):

| Configuration | Completed | TCR (%) | Wilson 95% CI | Cluster Bootstrap 95% CI | RSR (%) | Wasted Calls | WCR (%) | FIR (%) |
|---|---:|---:|---|---|---:|---:|---:|---:|
| Unprotected Agent | 175 / 420 | 41.67% | `[37.05%, 46.44%]` | `[16.67%, 66.67%]` | 0.00% | 2,257 | — | 0.00% |
| Rule-Based LoopGuard | 350 / 420 | 83.33% | `[79.47%, 86.59%]` | `[58.33%, 100.00%]` | 80.98% | 753 | 66.64% | 12.38% |
| Rule-Imitation Model | 350 / 420 | 83.33% | `[79.47%, 86.59%]` | `[58.33%, 100.00%]` | 45.99% | 1,068 | 52.68% | 12.38% |
| **Counterfactual Outcome-Supervised** | **420 / 420** | **100.00%** | **`[99.09%, 100.00%]`** | **`[100.00%, 100.00%]`** | **100.00%** | **367** | **83.74%** | **0.00%** |

- **Paired Comparison (Counterfactual Outcome-Supervised vs. Rule-Based on 420 tasks):** `350` both pass, **`70` only Outcome-Supervised passes**, `0` only Rule-Based passes (**+16.67 percentage points** paired TCR gain).

## Unseen Generalization & Cross-Family Evaluation

1. **Unseen Tool & Schema Suite (40 tasks, [`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json)):**
   - Unprotected: `50.00%` TCR `[35.20%, 64.80%]` (`180` wasted, `0` FIR)
   - Rule-Based: `50.00%` TCR `[35.20%, 64.80%]` (`100` wasted, `0` FIR)
   - Rule-Imitation: `25.00%` TCR `[14.19%, 40.19%]` (`210` wasted, `0` FIR)
   - Counterfactual Outcome-Supervised: `50.00%` TCR `[35.20%, 64.80%]` (`160` wasted, `0` FIR)
2. **Leave-Two-Families-Out Cross-Family Split ([`benchmarks/results/leave_family_out.json`](benchmarks/results/leave_family_out.json)):**
   - Trained on 10 families (`1,423` examples), tested on 2 completely held-out families (`delayed_recovery_retry`, `polling_changing_state`, `82` examples): **`0.00%` cross-family accuracy** (`0/82`).
   - *Interpretation:* Seed-level held-out evaluation reaches `100%` within the 12 known families, but **cross-family generalization to entirely unseen failure patterns remains an open challenge** requiring broader training coverage or LLM-scale policy generalization.

## Ablation Studies (509 Counterfactual Held-Out Examples)

| Study | Baseline / Variant | Counterfactual Outcome-Supervised |
|---|---|---:|
| Rule-based vs. Rule-imitation vs. Counterfactual | `47.15%` / `47.15%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Repetition-only features vs. Repetition + Progress features | `64.83%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Without counterfactual counterexamples vs. With counterexamples | `73.67%` | **`100.00%`** |

## Reproducibility

- **Command:** `python -m loopguard.evaluation.ablation --cases-per-family 35 --start-seed 100`
- **Raw Artifacts:** [`benchmarks/results/p2_400_benchmark.json`](benchmarks/results/p2_400_benchmark.json), [`benchmarks/results/p2_ablations.json`](benchmarks/results/p2_ablations.json), [`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json), [`benchmarks/results/leave_family_out.json`](benchmarks/results/leave_family_out.json)
- **Outcome / Imitation Model SHA-256 (prefix):** `ff4f729bef16c806` / `e911830e68f5cfd7`
- **Train / Test Dataset SHA-256 (prefix):** `faefcec11755c370` / `1bbda6b7eb1dab7d`
- **CI:** `.github/workflows/ci.yml` runs `pytest -v` (31 tests) on every push and pull request.
