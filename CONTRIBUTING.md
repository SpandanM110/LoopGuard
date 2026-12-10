# Contributing to LoopGuard

## Local Development Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest -v
```

## Extending LoopGuard

1. **Adding a Recovery Policy:** Subclass `RecoveryPolicy` in `loopguard/policy/interface.py` and implement `decide(task, trajectory, features, available_actions) -> RecoveryDecision`. Keep safety enforcement in `PolicyValidator` / `SafetyController`.
2. **Adding a Progress Evaluator:** Subclass `ProgressEvaluator` in `loopguard/monitoring/progress.py` and implement `evaluate(task, previous_state, tool_result) -> ProgressEvidence`.
3. **Integrating an Agent:** Implement `next_call(state) -> tuple[str, dict]` and `apply_recovery(action, suggested_args=None, suggested_tool=None)` and pass it to `LoopGuardLangGraphRunner.run(...)` with an explicit `approved_tools` allowlist.
4. **Reproducing Benchmarks & Generalization Checks:**
   - `python -m training.evaluate_generalization` (12-family LOFO + confidence calibration)
   - `python -m loopguard.evaluation.ablation` (ablation studies)
