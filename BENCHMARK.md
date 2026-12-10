# LoopGuard Benchmark Report

## 400-Case Evaluation (Unseen Seeds `100`–`149`)

Evaluated across **50 cases × 8 scenario families = 400 tasks per configuration** inside the LangGraph `StateGraph` runtime (`python -m loopguard.evaluation.ablation`):

| Configuration | Completed | TCR (%) | Wasted Calls | WCR (%) | FIR (%) |
|---|---:|---:|---:|---:|---:|
| Unprotected Agent | 150 / 400 | 37.50% | 2,075 | — | 0.00% |
| Rule-Based LoopGuard | 400 / 400 | **100.00%** | 576 | **72.24%** | **0.00%** |
| Adaptive Learned LoopGuard | 400 / 400 | **100.00%** | 576 | **72.24%** | **0.00%** |

All acceptance criteria from the specification are met or exceeded:
- Task completion improvement over unprotected baseline: **+62.50 percentage points** (target: +10pp)
- Wasted tool-call reduction: **72.24%** (target: 20%)
- False intervention rate on legitimate scenarios: **0.00%** (target: < 5%)
- Held-out recovery action accuracy: **100.00%** (target: ≥ 80%)
- Safety constraint violations: **0** (target: 0)
- Inference latency: **0.39 ms/example** average (target: < 1s p95)

## Ablation Studies (377 Held-Out Examples)

| Study | Baseline / Variant | Full LoopGuard |
|---|---|---:|
| Repetition-only features vs. Repetition + Progress features | `84.35%` accuracy | **`100.00%`** accuracy |
| Without hard negatives vs. With hard negatives | `95.23%` accuracy | **`100.00%`** accuracy |
| Rule-based (`E0`) vs. Learned (`E2`) | `100.00%` accuracy / `0.00%` FIR | **`100.00%`** accuracy / **`0.00%`** FIR |

Raw artifacts are saved in `benchmarks/results/p2_400_benchmark.json` and `benchmarks/results/p2_ablations.json`.
