# LoopGuard Experiments

## Experiment Matrix

| ID | Configuration | Description |
|---|---|---|
| `E0` | `RuleBasedPolicy` | Deterministic threshold baseline (`loopguard/policy/rule_policy.py`) |
| `E1` | Naive Loop Detector | Interrupts on any repeated tool call without progress awareness |
| `E2` | `LearnedModelPolicy` | `HistGradientBoostingClassifier + TF-IDF` trained on canonical dataset (`models/loopguard_policy_v1.joblib`) |
| `E3`–`E5` | Adaption SFT / DPO | Exported instruction-tuning splits (`data/processed/adaption_*.jsonl`) for LLM-scale adaptation |

## Reproducing Experiments

```powershell
# 1. Generate leakage-free dataset & Adaption SFT splits
python -m training.generate_dataset
python -m training.prepare_adaption

# 2. Train E2 model & save versioned artifact
python -m training.train

# 3. Evaluate E1 vs E2 on held-out test set & LangGraph runtime
python -m training.evaluate_model

# 4. Run 400-case benchmark & 5 ablation studies
python -m loopguard.evaluation.ablation
```

## Key Findings (Held-Out Test Set, 377 Examples)

- **E1 Naive Loop Detector:** `45.62%` accuracy — fails on legitimate pagination and productive repetition because it lacks task-level progress features.
- **E2 Learned Policy:** `100.00%` accuracy across all 6 recovery actions at **0.39 ms/example** average inference latency.
