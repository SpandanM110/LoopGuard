# LoopGuard Benchmark Report

## 480-Task Evaluation Across 12 Scenario Families (Unseen Seeds `100`–`139`)

Evaluated across **40 unseen seeds × 12 synthetic scenario families = 480 tasks per configuration** inside the scenario-agnostic LangGraph `StateGraph` runtime with **bounded 2-step recovery-window attribution**, **95% Wilson score intervals**, and **exploratory cluster-aware 95% bootstrap CIs** (1,000 replicates resampling the 12 scenario-family clusters; exploratory due to small cluster count $N=12$):

- **Bounded 2-step recovery attribution (`RSR` vs. `Safe Termination Rate`):** Non-`STOP` interventions (`RETRY_MODIFIED`, `SWITCH_TOOL`, `REPLAN`, `ASK_HUMAN`) are credited toward Recovery Success Rate (`RSR`) only if net `progress_delta > 0` occurs within steps `(out.step, out.step + 2]`, preventing later unrelated steps from inflating recovery credit. `STOP` actions are tracked separately under `Safe Termination Rate` (`safe_termination=True`) rather than counted as task recoveries.

| Configuration | Completed | TCR (%) | Wilson 95% CI | Cluster Bootstrap 95% CI | RSR (%) | Wasted Calls | WCR (%) | FIR (%) |
|---|---:|---:|---|---|---:|---:|---:|---:|
| Unprotected Agent | 200 / 480 | 41.67% | `[37.34%, 46.13%]` | `[16.67%, 66.67%]` | 0.00% | 2,580 | — | 0.00% |
| Rule-Based LoopGuard | 400 / 480 | 83.33% | `[79.74%, 86.40%]` | `[58.33%, 100.00%]` | 80.95% | 860 | 66.67% | 12.50% |
| Rule-Imitation Model | 400 / 480 | 83.33% | `[79.74%, 86.40%]` | `[58.33%, 100.00%]` | 45.95% | 1,220 | 52.71% | 12.50% |
| **Counterfactual Outcome-Supervised** | **480 / 480** | **100.00%** | **`[99.21%, 100.00%]`** | **`[100.00%, 100.00%]`** | **100.00%** | **420** | **83.72%** | **0.00%** |

- **Paired Comparison (Counterfactual Outcome-Supervised vs. Rule-Based on 480 tasks):** `400` both pass, **`80` only Outcome-Supervised passes**, `0` only Rule-Based passes (**+16.67 percentage points** paired TCR gain inside the 12 synthetic scenario families).

## Unseen Generalization & Cross-Family Evaluation *(Always Read Alongside the 100% Headline Score)*

1. **Unseen Tool & Schema Suite (40 tasks, [`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json)):**
   - Unprotected: `50.00%` TCR `[35.20%, 64.80%]` (`180` wasted, `0` FIR)
   - Rule-Based: `50.00%` TCR `[35.20%, 64.80%]` (`100` wasted, `0` FIR)
   - Rule-Imitation: `25.00%` TCR `[14.19%, 40.19%]` (`200` wasted, `0` FIR)
   - Counterfactual Outcome-Supervised: `50.00%` TCR `[35.20%, 64.80%]` (`170` wasted, `0` FIR)
2. **Leave-Two-Families-Out Cross-Family Split ([`benchmarks/results/leave_family_out.json`](benchmarks/results/leave_family_out.json)) & 12-Family LOFO Calibration ([`benchmarks/results/leave_one_family_out.json`](benchmarks/results/leave_one_family_out.json)):**
   - Trained on 10 families (`1,423` examples), tested on 2 completely held-out families (`delayed_recovery_retry`, `polling_changing_state`, `82` examples): **`0.00%` cross-family accuracy** (`0/82`).
   - Across 12 Leave-One-Family-Out splits (3 seeds: `42, 101, 202`), full-model macro LOFO accuracy is **`21.42%`** with out-of-distribution **`ECE = 0.6841`** (`numeric_only`: `39.68%` LOFO, `ECE = 0.5952`; `domain_agnostic_balanced`: `37.50%` LOFO, `ECE = 0.6107`).
   - *Interpretation & Scope Limit (`K-01`/`K-08`):* Seed-level held-out evaluation reaches `100%` within the 12 synthetic simulator families, but **synthetic simulator performance does not establish universal recovery or production reliability across unseen tools**. Deterministic `PolicyValidator`/`SafetyController` guardrails are mandatory, and `RuleBasedPolicy` remains recommended as the default for out-of-distribution deployments.

## Ablation Studies (509 Counterfactual Held-Out Examples)

| Study | Baseline / Variant | Counterfactual Outcome-Supervised |
|---|---|---:|
| Rule-based vs. Rule-imitation vs. Counterfactual | `47.15%` / `47.15%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Repetition-only features vs. Repetition + Progress features | `64.83%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Without counterfactual counterexamples vs. With counterexamples | `73.67%` | **`100.00%`** |

## Reproducibility & Provenance

- **Preserved Generating Commit:** [`8226317feaeaa8d946214b7e3f56472936ed6f79`](https://github.com/SpandanM110/LoopGuard/commit/8226317feaeaa8d946214b7e3f56472936ed6f79) *(retained as historical benchmark provenance; do not overwrite `benchmarks/results/p2_480_benchmark.json` unless intentionally running a new experiment into a new output directory)*
- **Command:** `python -m loopguard.evaluation.ablation --cases-per-family 40 --start-seed 100`
- **Raw Artifacts:** [`benchmarks/results/p2_480_benchmark.json`](benchmarks/results/p2_480_benchmark.json), [`benchmarks/results/p2_ablations.json`](benchmarks/results/p2_ablations.json), [`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json), [`benchmarks/results/leave_one_family_out.json`](benchmarks/results/leave_one_family_out.json), [`benchmarks/results/leave_family_out.json`](benchmarks/results/leave_family_out.json)
- **Outcome / Imitation Model SHA-256 (prefix):** `ff4f729bef16c806` / `e911830e68f5cfd7`
- **Train / Validation / Test Dataset SHA-256 (prefix):** `faefcec11755c370` / `3304526c5b715dc8` / `1bbda6b7eb1dab7d`
- **CI (Python 3.12):** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `pip check`, `ruff check .`, `pip-audit -r requirements-lock.txt`, `pytest -v`, Compose config validation, and `docker compose build` on every push and pull request.
