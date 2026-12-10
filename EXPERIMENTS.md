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

### E4: Leave-One-Family-Out (12 Families), Feature Ablation & Root-Cause Diagnosis of 0/82

- **Command:** `python -m training.evaluate_generalization` -> [`benchmarks/results/leave_one_family_out.json`](benchmarks/results/leave_one_family_out.json)
- **Macro LOFO Accuracy (Full TF-IDF + Numeric):** `21.42%` (`0.2142`)
- **Macro LOFO Accuracy (Numeric-Only Feature Ablation, no TF-IDF text):** `39.68%` (`0.3968`, `+18.26%` lift!)
  - Removing TF-IDF task text caused `goal_drift` LOFO accuracy to jump `0.00% -> 100.00%`, `productive_repetition` `0.00% -> 71.15%`, `delayed_recovery_retry` `46.67% -> 66.67%`, and `repeated_identical_calls` `38.67% -> 60.00%`.
- **Leave-Two-Families-Out (`delayed_recovery_retry` + `polling_changing_state`):** `0/82` (`0.00%`)
- **Root-Cause Diagnosis:**
  1. TF-IDF n-grams on task wording caused the classifier to memorize family-specific phrasing instead of progress invariants.
  2. In the dataset, `delayed_recovery_retry` (`225` examples) and `polling_changing_state` (`187` examples) are the **only** families where `CONTINUE` is the counterfactual target despite `consecutive_errors >= 2` or `repeated_action_count >= 2` (with changing observations). When both are held out, the remaining 10 training families contain zero positive `CONTINUE` examples in those feature regions.
  3. Raw predicted probabilities from `HistGradientBoostingClassifier` are overconfident on OOD families (e.g., `mean_conf = 1.0000` on `goal_drift`, `high_risk_ambiguity`, and `polling_changing_state` despite `0.00%` accuracy). Therefore, confidence-based fallback (`0.55`) catches only a subset of OOD failures, and deterministic `PolicyValidator` + `SafetyController` remain mandatory.
