# Contributing to LoopGuard

## Local Development Setup (Python 3.12)

LoopGuard is validated on **Python 3.12** using the pinned [`requirements-lock.txt`](requirements-lock.txt) lockfile and pinned [`requirements-ci.txt`](requirements-ci.txt) audit tooling.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
pip install -r requirements-ci.txt
pip install -e . --no-deps
pip check
ruff check .
pip-audit -r requirements-lock.txt
pytest -v
```

## Extending LoopGuard

1. **Adding a Recovery Policy:** Subclass `RecoveryPolicy` in `loopguard/policy/interface.py` and implement `decide(task, trajectory, features, available_actions) -> RecoveryDecision`. Keep safety enforcement in `PolicyValidator` / `SafetyController`.
2. **Adding a Progress Evaluator:** Subclass `ProgressEvaluator` in `loopguard/monitoring/progress.py` and implement `evaluate(task, previous_state, tool_result) -> ProgressEvidence`.
3. **Integrating an Agent:** Implement `next_call(state) -> tuple[str, dict]` and `apply_recovery(action, suggested_args=None, suggested_tool=None)` and pass it to `LoopGuardLangGraphRunner.run(...)` with an explicit `approved_tools` allowlist.
4. **Reproducing Benchmarks & Generalization Checks:**
   - `python -m training.evaluate_generalization` (12-family LOFO + confidence calibration)
   - `python -m loopguard.evaluation.ablation --cases-per-family 40 --start-seed 100` (480-task benchmark & ablation studies)
