# Known Limitations & Unsupported Guarantees

1. **Cross-Family Generalization (`0/82` L2FO, `21.42%` Macro LOFO):**
   - While `LearnedModelPolicy` achieves strong performance across unseen seeds within the 12 known scenario families, **Leave-One-Family-Out** across all 12 families averages **21.42% accuracy**, and **Leave-Two-Families-Out** (`delayed_recovery_retry` + `polling_changing_state`) scores **0/82 (0.00%)**.
   - **Root cause:** When families representing unique positive-`CONTINUE` edge cases (retryable transient errors, polling with changing backend state) are held out, the remaining training families contain zero positive `CONTINUE` examples in those feature regions, and TF-IDF task text features do not transfer across unseen task phrasing.
2. **Out-of-Distribution Confidence Calibration:**
   - Raw probabilities from `HistGradientBoostingClassifier` can be overconfident (`mean_conf = 1.00`) even when accuracy on a held-out family is `0.00%`. Confidence thresholding (`0.55`) catches only a subset of OOD failures; therefore, deterministic `PolicyValidator` and `SafetyController` remain mandatory.
3. **Unseen Tool Schemas (`50%` Completion):**
   - On the 40-task unseen tool-schema suite (`simulator/unseen_scenarios.py`), the counterfactual model matches `RuleBasedPolicy` at `50%` completion while using more wasted calls (`160` vs `100`).
4. **External Side-Effect Fencing Requires Downstream Support:**
   - LoopGuard's SQLite lease checks, scoped execution heartbeats, and monotonic `fencing_generation` integers narrow the pre-dispatch window and keep healthy executors alive. However, **true atomic fencing against a network-partitioned or GC-paused stale worker** requires the downstream tool/service to validate `fencing_token` and deduplicate `idempotency_key`.
5. **Simulator vs. Production Progress Signals:**
   - Real-world LangGraph deployments must provide domain-specific `ProgressEvaluator` implementations rather than relying on mock tool `progress_delta` values.
