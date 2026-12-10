# LoopGuard Experiments

## Experiment Matrix

| ID | Configuration | Description |
|---|---|---|
| `E0` | `RuleBasedPolicy` | Deterministic threshold baseline (`loopguard/policy/rule_policy.py`) |
| `E1` | Naive Loop Detector | Interrupts on any repeated tool call without progress awareness |
| `E1-LLM` | `AdaptionLLMPolicy` (Zero-Shot) | Hosted `gemma-4-26b-a4b-it` via Adaption Responses API |
| `E2` | `LearnedModelPolicy` | `HistGradientBoostingClassifier + TF-IDF` trained on canonical dataset (`models/loopguard_policy_v1.joblib`) |
| `E3` | AutoScientist SFT (`Qwen/Qwen3.5-2B`) | Hosted instruction SFT on Adaption (`run_id: c35104f5-84b5-4bce-ac6d-3d5099f30613`) |
| `E4`–`E5` | Adaption SFT / DPO | Exported instruction-tuning splits (`data/processed/adaption_*.jsonl`) for further alignment |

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

# 5. Upload dataset & launch AutoScientist SFT on Adaption (requires ADAPTION_API_KEY in .env)
python -m training.run_adaption
```

## Key Findings

- **E1 Naive Loop Detector (377 held-out examples):** `45.62%` accuracy — fails on legitimate pagination and productive repetition because it lacks task-level progress features.
- **E1-LLM Zero-Shot `AdaptionLLMPolicy` (`gemma-4-26b-a4b-it`, 18-example stratified held-out sample):** `61.11%` accuracy (`11/18`) at **0.97 s/example** average latency.
- **E2 Learned Policy (377 held-out examples):** `100.00%` accuracy across all 6 recovery actions at **0.39 ms/example** average inference latency.
- **E3 Adaption AutoScientist SFT (`Qwen/Qwen3.5-2B` on 1,427 training examples):** Completed `3 / 3` iterations (`status: succeeded`, `best_win_rate: 0.564`, checkpoint downloadable via `Adaption().autoscientist.download('c35104f5-84b5-4bce-ac6d-3d5099f30613')`).
