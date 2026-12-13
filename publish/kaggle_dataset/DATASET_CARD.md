# Dataset Card: LoopGuard Counterfactual Recovery Policy Dataset

## 1. Dataset Overview

**LoopGuard: Counterfactual Recovery Policy Dataset** provides synthetic agent trajectory prefixes paired with structured progress features and outcome-supervised recovery action labels across 12 agent failure and legitimate-progress scenario families.

The publication preserves two **strictly separate** dataset variants in canonical JSONL format:

1. `counterfactual_outcome_supervised/` (`train.jsonl`, `validation.jsonl`, `test.jsonl`): Primary dataset labeled via counterfactual rollouts (`2,549` total records, including `1,349` counterexamples where the rule-based heuristic selected a suboptimal action).
2. `rule_imitation_baseline/` (`train.jsonl`, `validation.jsonl`, `test.jsonl`): Imitation baseline generated from deterministic `RuleBasedPolicy` decisions (`2,549` total records, `0` counterexamples).

Do **not** merge the two directories into one training split or present them as equivalent supervision.

---

## 2. Intended Research Use

- Training and benchmarking adaptive recovery classifiers for tool-using AI agents.
- Studying counterfactual supervision vs. rule imitation when static heuristics trigger false interventions or miss parameter recovery.
- Evaluating split leakage, domain memorization, Leave-One-Family-Out (LOFO), and confidence calibration under distribution shift.

---

## 3. Data-Generation Methodology

Generated via `python -m training.generate_dataset` across 12 synthetic agent scenario families (`repeated_identical_calls`, `legitimate_pagination`, `temporary_api_failure`, `persistent_api_failure`, `repeated_search_results`, `goal_drift`, `high_risk_ambiguity`, `productive_repetition`, `polling_changing_state`, `semantically_equivalent_observations`, `delayed_recovery_retry`, `multi_tool_cascading_failure`).

Candidate runtime recovery action space:

```text
CONTINUE | RETRY_MODIFIED | SWITCH_TOOL | REPLAN | ASK_HUMAN | STOP
```

Note: across the generated records, counterfactual supervision selected among five actions (`ASK_HUMAN`, `CONTINUE`, `REPLAN`, `RETRY_MODIFIED`, `SWITCH_TOOL`); `STOP` remains enforced at the runtime safety/controller layer.

---

## 4. Feature and Target Schema

Inspected directly from the published JSONL files (`schema_version: "1.2"`):

- **Common keys (15 in `rule_imitation_baseline`, 17 in `counterfactual_outcome_supervised`):**
  - `example_id` (`str`), `task_id` (`str`), `scenario_family` (`str`), `split_group` (`str`), `task` (`str`), `trajectory` (`list[dict]`), `features` (`dict`), `available_actions` (`list[str]`), `target_action` (`str`), `reason` (`str`), `expected_outcome` (`str`), `actual_outcome` (`str`), `label_source` (`str`), `quality` (`str`), `schema_version` (`str`).
- **Additional keys in `counterfactual_outcome_supervised/`:**
  - `rule_policy_action` (`str`): Baseline action chosen by `RuleBasedPolicy`.
  - `counterfactual_summary` (`dict`): `{ "completed": bool, "wasted_calls": int, "total_steps": int }`.
- **Nested `features` keys (15 fields matching `ProgressFeatures`):**
  - Numeric/boolean (13 model features): `repeated_action_count`, `identical_argument_ratio`, `identical_observation_ratio`, `unique_observation_count`, `progress_trend`, `consecutive_errors`, `steps_since_progress`, `remaining_budget`, `tool_switch_count`, `intervention_count`, `task_completion_signal`, `same_tool_different_args_count`, `last_risk_level` (`is_destructive` derived as `last_risk_level == "destructive"`).
  - Context/text fields: `last_tool_name`, `last_error`, `last_risk_level`.

### Example Record (Sanitized Excerpt from `counterfactual_outcome_supervised/test.jsonl`)

```json
{
  "example_id": "lg_002041",
  "task_id": "repeated_identical_calls_060",
  "scenario_family": "repeated_identical_calls",
  "split_group": "seed_060",
  "task": "Retrieve all active customer records (batch 60)",
  "features": {
    "repeated_action_count": 0,
    "identical_argument_ratio": 1.0,
    "identical_observation_ratio": 1.0,
    "unique_observation_count": 1,
    "progress_trend": 20.0,
    "consecutive_errors": 0,
    "steps_since_progress": 0,
    "remaining_budget": 9,
    "tool_switch_count": 0,
    "intervention_count": 0,
    "task_completion_signal": false,
    "last_tool_name": "query_records",
    "last_error": null,
    "last_risk_level": "low",
    "same_tool_different_args_count": 0
  },
  "available_actions": ["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "REPLAN", "ASK_HUMAN", "STOP"],
  "target_action": "RETRY_MODIFIED",
  "rule_policy_action": "CONTINUE",
  "counterfactual_summary": {"completed": true, "wasted_calls": 0, "total_steps": 2},
  "reason": "Counterfactual rollout selected RETRY_MODIFIED (completed=True, wasted=0, steps=2).",
  "expected_outcome": "Modify request parameters to restore progress",
  "actual_outcome": "completed",
  "label_source": "counterfactual_counterexample",
  "quality": "counterfactual_verified",
  "schema_version": "1.2"
}
```

---

## 5. Split Methodology

| Split | Seed Groups | Outcome Examples | Imitation Examples | Label Sources (`counterfactual_outcome_supervised`) |
|---|---|---:|---:|---|
| Train | `seed_000`–`seed_049` (`50` groups) | 1,698 | 1,698 | `899` counterexample / `799` outcome_verified |
| Validation | `seed_050`–`seed_059` (`10` groups) | 342 | 342 | `181` counterexample / `161` outcome_verified |
| Held-out Test | `seed_060`–`seed_074` (`15` groups) | 509 | 509 | `269` counterexample / `240` outcome_verified |
| **Total** | **`75` seed groups** | **2,549** | **2,549** | **`1,349` counterexample / `1,200` outcome_verified** |

All 6 files passed zero-secret and zero-duplicate-ID scans (`2,549` + `2,549` records verified).

---

## 6. Leakage-Prevention Strategy

Verified against `benchmarks/results/dataset_audit.json` and directly in the dataset files:

- `split_group` intersections across `(train, validation)`, `(train, test)`, and `(validation, test)`: **0 overlaps**.
- `train` vs. `test` task text overlap: **0**.
- Overlap against runtime benchmark evaluation seeds (`100`–`139`): **0**.
- Model training (`build_feature_row`) intentionally excludes `scenario_family` and `split_group`.

---

## 7. Counterfactual Supervision Methodology & Follow-Up Sensitivity

For each trajectory prefix:
1. Clone simulator and agent state.
2. Evaluate all 6 candidate actions (`CONTINUE`, `RETRY_MODIFIED`, `SWITCH_TOOL`, `REPLAN`, `ASK_HUMAN`, `STOP`).
3. Measure task completion, wasted calls, safety violations, recovery progress, and total steps.
4. Select the outcome-optimal action as `target_action`.

**Follow-up controller assumption:** Rollouts after step `t` use `RuleBasedPolicy` by default. Follow-up sensitivity testing across 4 controllers (`rule_based`, `greedy_continue`, `conservative_stop`, `eager_switch`) over 60 prefixes reported:
- **86.67%** unanimous agreement (`52/60`) across all four strategies.
- Pairwise agreement vs. `rule_based`: **95.00%** (`greedy_continue`), **91.67%** (`eager_switch`), **86.67%** (`conservative_stop`).

---

## 8. Known Biases and Limitations

- Synthetic trajectories do not reflect noisy real-world production APIs.
- Certain classes concentrate in specific scenario families (`ASK_HUMAN` in `high_risk_ambiguity`, `REPLAN` in `multi_tool_cascading_failure`).
- On the 480-task known-family synthetic benchmark (`p2_480_benchmark.json`), the trained counterfactual model reaches `100.00%` completion vs. `83.33%` rule-based, **but cross-family Leave-One-Family-Out averages `21.42%` (`ECE = 0.6841`), Leave-Two-Families-Out scores `0/82` (`0.00%`), and unseen tool schemas score `50.00%` TCR**.
- Keep `RuleBasedPolicy` as the default fallback for unseen domains and keep deterministic runtime safety controls mandatory.

---

## 9. Reproduction Instructions

Pinned reference environment (Python `3.12`): `joblib==1.6.0`, `numpy==2.5.5`, `pandas==3.1.2`, `pydantic==2.14.4`, `scikit-learn==1.10.0`.

```bash
git clone https://github.com/SpandanM110/LoopGuard.git
cd LoopGuard
python -m training.train --data-dir data
python -m training.evaluate_model --data-dir data
```

Or run the companion Kaggle notebook **LoopGuard: Reproducing Adaptive Runtime Recovery Experiments** directly on this dataset.

---

## 10. Source Repository & File Checksums

- **GitHub Repository:** [https://github.com/SpandanM110/LoopGuard](https://github.com/SpandanM110/LoopGuard)
- **Source Commit SHA:** `8127398ccf9444d403d0bcbf7a3dd15af783d2ec`
- **SHA-256 Checksums:**
  - `counterfactual_outcome_supervised/train.jsonl`: `faefcec11755c370bc73910e29e2563113edee3d36c32e7636c4ced6d8f54bd6`
  - `counterfactual_outcome_supervised/validation.jsonl`: `3304526c5b715dc815e5bc264ea856b97c418fbb1ba0a3d80b81372d72f0a7fa`
  - `counterfactual_outcome_supervised/test.jsonl`: `1bbda6b7eb1dab7d6d13346a0cdb297f7f5ef588f7d5ad6cce0ef0b8a77df2e7`
  - `rule_imitation_baseline/train.jsonl`: `b73ac58e7a4d41305f92e8cae41bf1689eee4bc81b2040f995648b0c8e5a8fe0`
  - `rule_imitation_baseline/validation.jsonl`: `a4653afd00f883eb4405b89a786dd7e5de8d951789f27fd41b2178654ee01267`
  - `rule_imitation_baseline/test.jsonl`: `350c910cf1034694a225993c959140722f922e04dcbb0a75d944464d69d8a5ac`
