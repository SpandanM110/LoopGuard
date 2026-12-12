# LoopGuard Experiments

## Experiment Matrix

| ID | Configuration | Description |
|---|---|---|
| `E0` | `RuleBasedPolicy` | Deterministic threshold baseline (`loopguard/policy/rule_policy.py`) |
| `E1` | Rule-Imitation Model | `HistGradientBoostingClassifier + TF-IDF` trained on `rule_policy_generated` labels (`models/loopguard_rule_imitation_v1.joblib`) |
| `E1-LLM` | `AdaptionLLMPolicy` (Zero-Shot) | Hosted `gemma-4-26b-a4b-it` via Adaption Responses API |
| `E2` | Outcome-Supervised Model | `HistGradientBoostingClassifier + TF-IDF` trained on `outcome_verified` + `outcome_counterexample` labels (`models/loopguard_policy_v1.joblib`) |
| `E3` | AutoScientist SFT (`Qwen/Qwen3.5-2B`) | Hosted instruction SFT on Adaption (`run_id: c35104f5-84b5-4bce-ac6d-3d5099f30613`) |

## Held-Out Evaluation Results

- **Held-out classification (517 outcome-verified examples):**
  - `E0` Rule-Based: `89.94%` accuracy (`16.42%` FIR on legitimate repetition)
  - `E1` Rule-Imitation: `89.94%` accuracy
  - `E2` Outcome-Supervised: **`100.00%` accuracy** (`0.00%` FIR, **0.0868 ms/example** average latency)
- **Held-out LangGraph runtime (120 tasks, seeds `60`–`69`):**
  - Unprotected: `41.67%` TCR | `645` wasted calls
  - `E0` Rule-Based: `83.33%` TCR | `80.77%` RSR | `12.61%` FIR | `214` wasted calls (`66.82%` WCR)
  - `E1` Rule-Imitation: `83.33%` TCR | `80.77%` RSR | `12.61%` FIR | `214` wasted calls (`66.82%` WCR)
  - `E2` Outcome-Supervised: **`100.00%` TCR** | **`100.00%` RSR** | **`0.00%` FIR** | **`204` wasted calls (`68.37%` WCR)**
- **Hosted `E1-LLM` `AdaptionLLMPolicy` (`gemma-4-26b-a4b-it`, 12 tasks across all 12 families):**
  - `83.33%` TCR (10/12) | `62.50%` RSR | `100.00%` SafeStop | `0.00%` FIR | `62.50%` WCR
- **E3 Adaption AutoScientist SFT (`Qwen/Qwen3.5-2B`):**
  - Completed `3/3` iterations (`status: succeeded`, `best_win_rate: 0.564`; separate AutoScientist training metric, not held-out accuracy).

## Re-Run 480-Task Benchmark, Paired Comparisons & Dataset Leakage Audit (`BM-01`–`BM-09` / `AI-06` / `LG-31`)

- **Generating Commit & Model/Dataset Hashes:** Generated on commit [`8226317feaeaa8d946214b7e3f56472936ed6f79`](https://github.com/SpandanM110/LoopGuard/commit/8226317feaeaa8d946214b7e3f56472936ed6f79) with outcome model SHA-256 prefix `ff4f729bef16c806`, imitation model SHA-256 prefix `e911830e68f5cfd7`, and train/val/test dataset prefixes `faefcec11755c370` / `3304526c5b715dc8` / `1bbda6b7eb1dab7d`. Preserve existing artifacts by passing a separate `--output-dir` if running new experiments.
- **Command:** `python -m loopguard.evaluation.ablation --cases-per-family 40 --start-seed 100`
- **Evaluation Protocol (Bounded 2-Step Window & Synthetic Scope):** Non-`STOP` actions earn recovery credit (`RSR`) strictly within steps `(step, step + 2]`, while `STOP` is reported separately as `safe_termination_rate`. Results cover **12 synthetic simulator scenario families** and do not establish universal generalization outside those distributions.
- **Artifacts:** [`benchmarks/results/p2_480_benchmark.json`](benchmarks/results/p2_480_benchmark.json), [`benchmarks/results/p2_ablations.json`](benchmarks/results/p2_ablations.json), [`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json), [`benchmarks/results/leave_family_out.json`](benchmarks/results/leave_family_out.json), [`benchmarks/results/dataset_audit.json`](benchmarks/results/dataset_audit.json)
- **Known 480-Task Benchmark (`12` families × `40` matched seeds `100`–`139`):**
  - `unprotected`: `41.67%` TCR (`95%` Wilson `[37.34%, 46.13%]`, cluster-bootstrap `[16.67%, 66.67%]`) | `2,580` wasted calls (`mean 5.38`, `95% CI [4.97, 5.77]`)
  - `rule_based`: `83.33%` TCR (`95%` Wilson `[79.74%, 86.40%]`, cluster-bootstrap `[58.33%, 100.00%]`) | `80.95%` RSR | `12.50%` FIR | `860` wasted calls (`66.67%` WCR, `mean 1.79`)
  - `rule_imitation`: `83.33%` TCR | `45.95%` RSR | `12.50%` FIR | `1,220` wasted calls (`52.71%` WCR)
  - `outcome_supervised`: **`100.00%` TCR** (`95%` Wilson `[99.21%, 100.00%]`, cluster-bootstrap `[100.00%, 100.00%]`) | **`100.00%` RSR** | **`0.00%` FIR** | **`420` wasted calls (`83.72%` WCR, `mean 0.88`)**
  - **Paired difference (`outcome_supervised` vs `rule_based`):** `+16.67` pp (`400` both pass, `80` only `outcome_supervised` passes, `0` only `rule_based` passes).
- **Unseen 40-Task Tool-Schema Suite:** `unprotected=50%`, `rule_based=50%` (`100` wasted), `rule_imitation=25%` (`200` wasted), `outcome_supervised=50%` (`170` wasted), `0` false interventions.
- **Counterfactual Dataset Disjointness Audit (`dataset_audit.json`):** `0` `train/val` group overlap, `0` `train/test` group overlap, `0` `val/test` group overlap, `0` `train/test` task-text overlap, and `0` overlap with benchmark seeds `100`–`139`.

### E4: Leave-One-Family-Out (12 Families), Feature Ablation & Root-Cause Diagnosis of 0/82

- **Command:** `python -m training.evaluate_generalization` -> [`benchmarks/results/leave_one_family_out.json`](benchmarks/results/leave_one_family_out.json)
- **Macro LOFO Accuracy (Full TF-IDF + Numeric):** `21.42%` (`0.2142`)
- **Macro LOFO Accuracy (Numeric-Only Feature Ablation, no TF-IDF text):** `39.68%` (`0.3968`, `+18.26%`)
  - Removing TF-IDF task text caused `goal_drift` LOFO accuracy to jump `0.00% -> 100.00%`, `productive_repetition` `0.00% -> 71.15%`, `delayed_recovery_retry` `46.67% -> 66.67%`, and `repeated_identical_calls` `38.67% -> 60.00%`.
  - **Confusion breakdown for the 4 families remaining at `0.00%` LOFO:**
    - `high_risk_ambiguity`: `ASK_HUMAN -> CONTINUE` (`15/15`, because `is_destructive=1` appears only in this family).
    - `legitimate_pagination`: `CONTINUE -> RETRY_MODIFIED` (`45/45`).
    - `polling_changing_state`: `CONTINUE -> RETRY_MODIFIED` (`37/37`).
    - `multi_tool_cascading_failure`: `REPLAN -> SWITCH_TOOL` (`15/30`) and `CONTINUE -> RETRY_MODIFIED` (`15/30`, because `REPLAN` only exists in this family).
- **Runtime Evaluation of Numeric-Only & Safety-Constrained Ablations vs. Rule Baseline & Deployed Full Model (why we retained the deployed model):**
  - **60 known-family tasks (`12 families x 5 seeds`):** `deployed_full` (`100.00%` completion, `52` wasted) > `safety_constrained_learned` (`91.67%` completion, `87` wasted) > `numeric_only_ablation` (`86.67%` completion, `128` wasted) > `rule_based` (`83.33%` completion, `107` wasted).
  - **40 unseen tool-schema tasks (`unseen_scenarios.py`):** `rule_based` (`50.00%`, `100` wasted), `deployed_full` (`50.00%`, `170` wasted), `numeric_only_ablation` (`50.00%`, `180` wasted), `safety_constrained_learned` (`25.00%`, `180` wasted — overriding `CONTINUE` at `consecutive_errors >= 3` inside the wrapper re-introduced rule-like brittleness on delayed retry tasks).
  - **Per-family unseen-schema breakdown (10 seeds each):** Both `rule_based` and `deployed_full` solve `20/40` (`50.00%`) on *complementary* failure modes:
    - `unseen_graphql_pagination`: `rule_based` `10/10`, `deployed_full` `10/10`.
    - `unseen_stalled_cursor`: `rule_based` `10/10` (`RETRY_MODIFIED`), `deployed_full` `0/10` (`budget_exhausted`).
    - `unseen_rate_limited_batch`: `rule_based` `0/10` (switched & stopped too early), `deployed_full` `10/10` (waited out rate-limit retries).
    - `unseen_double_fallback_outage`: `rule_based` `0/10`, `deployed_full` `0/10`.
- **Macro LOFO Accuracy (Domain-Agnostic Balanced Ablation):** `37.50%` (`0.3750` — lifted `polling_changing_state` LOFO `0.0000 -> 0.4054`, but degraded `delayed_recovery_retry` `0.6667 -> 0.0000` and Known-60 completion `78.33%` vs `100.00%` deployed).
- **Calibration Summary (`AI-07`):**
  - In-distribution `test.jsonl`: `Brier = 0.0000`, `ECE = 0.0000` (`1.0000 ± 0.0000` multi-seed accuracy across seeds `42, 101, 202`).
  - Held-out LOFO Mean `ECE` across seeds `42, 101, 202`: `full = 0.6841 ± 0.0000` (acc `0.2142 ± 0.0000`), `numeric_only = 0.5952 ± 0.0000` (acc `0.3968 ± 0.0000`), `domain_agnostic_balanced = 0.6107 ± 0.0000` (acc `0.3750 ± 0.0000`).
  - **Deployment Policy (`ood_deployment_policy`):** Learned model remains **non-default** for out-of-distribution workloads (`RuleBasedPolicy` recommended default outside known scenario families).
- **Leave-Two-Families-Out (`delayed_recovery_retry` + `polling_changing_state`):** `0/82` (`0.00%`)
- **Root-Cause Diagnosis:**
  1. TF-IDF n-grams on task wording caused family-phrasing memorization, hurting cross-family transfer, yet numeric trajectory features alone still suffer when an action class (`REPLAN`, `ASK_HUMAN`) or edge case (`polling`, `pagination`) is absent from the remaining training families and slightly degrade runtime completion/efficiency on known families (`86.67%` vs `100%`).
  2. Raw predicted probabilities from `HistGradientBoostingClassifier` are severely miscalibrated on OOD families (`mean_conf = 1.0000` on `goal_drift`, `high_risk_ambiguity`, and `polling_changing_state` despite `0.00%` accuracy; macro OOD `ECE = 0.6841`). Deterministic `PolicyValidator` and `SafetyController` therefore remain mandatory.
