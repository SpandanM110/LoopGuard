# LoopGuard Benchmark Report

## 420-Case Evaluation Across 12 Scenario Families (Unseen Seeds `100`–`134`)

Evaluated across **35 unseen seeds × 12 scenario families = 420 tasks per configuration** inside the scenario-agnostic LangGraph `StateGraph` runtime (`python -m loopguard.evaluation.ablation --cases-per-family 35`):

| Configuration | Completed | TCR (%) | RSR (%) | SafeStop (%) | Wasted Calls | WCR (%) | FIR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unprotected Agent | 175 / 420 | 41.67% | 0.00% | 0.00% | 2,257 | — | 0.00% |
| Rule-Based LoopGuard | 350 / 420 | 83.33% | 80.98% | 100.00% | 753 | 66.64% | 12.38% |
| Rule-Imitation Model | 350 / 420 | 83.33% | 80.98% | 100.00% | 753 | 66.64% | 12.38% |
| **Outcome-Supervised Adaptive** | **420 / 420** | **100.00%** | **100.00%** | — | **718** | **68.19%** | **0.00%** |

### Why Outcome-Supervised Beats Rule-Based & Rule-Imitation
- **Rule-Imitation reproduces rule failures:** Training on rule-generated labels matches `RuleBasedPolicy` (`83.33%` TCR, `12.38%` FIR).
- **Hard scenarios separate static rules from learned outcome-supervised recovery:**
  - `polling_changing_state`: Static rules falsely intervene (`12.38%` overall FIR) because `progress_delta == 0` during intermediate polls, whereas the outcome-supervised model recognizes changing observations and chooses `CONTINUE` (`0.00%` FIR).
  - `delayed_recovery_retry`: Static rules give up after `max_consecutive_retries=2`, whereas the outcome-supervised model allows a 3rd retry when budget permits and completes the task.
  - `multi_tool_cascading_failure`: Static rules hit `STOP` after the alternative tool fails, whereas the outcome-supervised model `REPLAN`s to `query_records` and completes the task.

## Ablation Studies (517 Outcome-Verified Held-Out Examples)

| Study | Baseline / Variant | Outcome-Supervised |
|---|---|---:|
| Rule-based vs. Rule-imitation vs. Outcome-supervised | `89.94%` / `89.94%` (`16.42%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Repetition-only features vs. Repetition + Progress features | `80.27%` (`20.15%` FIR) | **`100.00%`** (`0.00%` FIR) |
| Without outcome counterexamples vs. With counterexamples | `89.94%` | **`100.00%`** |

Raw artifacts are saved in `benchmarks/results/p2_400_benchmark.json`, `benchmarks/results/p2_ablations.json`, and `benchmarks/results/p1_model_evaluation.json`.
