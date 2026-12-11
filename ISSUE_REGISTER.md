# LoopGuard — Consolidated Issue Register

**Tracking Baseline:** Post-`4c14ba2` full-hardening & integration pass (December 11, 2026)  
**Evidence Standard:** Statuses strictly separate **Verified**, **Partially Verified** (local fixtures / standalone test server vs live remote SaaS or host Docker daemon), **Open (Research Limitation)**, and **Pending Host Verification**.

---

## 1. Runtime Correctness & Security (`LG-01` – `LG-17`)

| ID | Priority | Item | Status | Verification Evidence |
| :--- | :---: | :--- | :--- | :--- |
| **LG-01** | P1 | Signed approval HMAC bypass without secret across restart | **Verified / Closed** | `loopguard/adapters/langgraph_adapter.py`; `tests/test_security_matrix.py::test_signed_approval_restart_without_secret_fails_closed` |
| **LG-02** | P1 | Non-finite/invalid TTL bypass (`NaN`, `inf`, `<= 0`, `bool`) | **Verified / Closed** | `_validate_approval_ttl` across `__init__`/`run()`/`resume()`; `test_approval_ttl_validation_rejects_invalid_values_across_entry_points` |
| **LG-03** | P2 | Missing HMAC secret destroys recoverable pending approval | **Verified / Closed** | `release_session_claim` preserves `PENDING_APPROVAL`; `test_signed_approval_restart_without_secret_fails_closed` |
| **LG-04** | P1 | Approval tampering, replay & binding integrity | **Verified / Closed** | `test_approval_hmac_integrity_blocks_forged_or_missing_signature`, `test_fail_closed_when_approval_metadata_missing_empty_or_persisted_mismatch` |
| **LG-05** | P1 | Rejected/expired/mismatched approvals consume fencing generation | **Verified / Closed** | Non-allocating `claim_session_for_resume(allocate_fencing=False)`; `test_rejected_and_expired_approvals_do_not_advance_fencing_generation`, `test_approval_binding_mismatch_does_not_allocate_fencing_generation` |
| **LG-06** | P1 | Idempotency conflicts & uncertain execution (`IN_DOUBT`) | **Verified / Closed** | `SQLiteIdempotencyStore`; `test_downstream_idempotency_key_reuse_conflict_rejected`, `test_downstream_crash_and_in_doubt_reconciliation` |
| **LG-07** | P1 | Stale workers executing past lease / fencing generation | **Verified / Closed** | `tests/test_durable_safety.py::test_concurrent_delayed_worker_a_rejected_at_downstream_boundary`, `test_full_runner_cross_task_fencing_integration_against_downstream_ledger` |
| **LG-08** | P1 | Production allowlist, arg schemas, operator auth & malformed expiry | **Verified / Closed** | `parse_persisted_expiry`; `test_production_mode_fails_closed_without_operator_auth`, `test_malformed_persisted_approval_expiry_fails_closed`, `test_approval_clock_jump_forward_and_backward_behavior` |
| **LG-09** | P1 | Validate persisted SQLite `lease_expires_at` consistently | **Verified / Closed** | `parse_persisted_expiry` in `verify_lease()`, `renew_lease()` (`BEGIN IMMEDIATE` read before update avoiding SQLite `TEXT >= REAL`), `allocate_fencing_generation()`, `claim_session_for_resume()`; `test_corrupted_lease_expires_at_fails_verify_renew_and_fencing` |
| **LG-10** | P1 | Explicit mandatory vs optional approval expiry contract | **Verified / Closed** | `require_approval_expiry` parameter (defaults to `production_mode`); rejects missing expiry (`approval_rejected_missing_expiry`) when mandatory while preserving explicit optional non-expiring runs; `test_mandatory_vs_optional_approval_expiry_contract`; documented in `EXECUTOR_CONTRACT.md` |
| **LG-11** | P3 | Complete SQLite sidecar rules in `.gitignore` | **Verified / Closed** | `.gitignore` ignores `*.db`, `*.db-wal`, `*.db-shm`, `*.sqlite`, `*.sqlite-wal`, `*.sqlite-shm`, `*.sqlite3`, `*.sqlite3-wal`, `*.sqlite3-shm` |
| **LG-12** | P1 | True cross-process (`spawn`) approval resume concurrency | **Verified / Closed** | `tests/test_durable_safety.py::test_true_multiprocess_approval_resume_race_exactly_once`, `test_two_runner_approval_race_allows_only_one_resume`, `test_real_multiprocessing_cross_process_sqlite_locking` |
| **LG-13** | P1 | Crash recovery across resume & downstream boundaries | **Verified / Closed** | `tests/test_durable_safety.py::test_crash_recovery_matrix_across_resume_stages`, `test_durable_approval_resumes_across_runner_restart_and_recovers_from_resume_error`, `test_crash_after_external_execution_blocks_duplicate_until_reconciled`, `test_kill_switch_on_resume_crash_recovery_and_no_secret_leakage` |
| **LG-14** | P1 | Lease expiry, renewal & fencing under contention | **Verified / Closed** | `tests/test_durable_safety.py::test_lease_expiry_renewal_and_fencing_contention_lifecycle`, `test_stale_worker_blocked_at_execution_boundary_after_lease_expiry`, `test_single_long_executor_call_heartbeats_lease_and_blocks_takeover` |
| **LG-15** | P1 | All approval rejection paths preserve zero calls & zero fencing | **Verified / Closed** | Covered across `tests/test_security_matrix.py` (`test_rejected_and_expired_approvals_do_not_advance_fencing_generation`, `test_approval_hmac_integrity_blocks_forged_or_missing_signature`, `test_malformed_persisted_approval_expiry_fails_closed`, `test_mandatory_vs_optional_approval_expiry_contract`) |
| **LG-16** | P1 | Kill-switch coverage across execution, recovery & resume | **Verified / Closed** | `test_operator_kill_switch_halts_execution_and_cannot_be_overridden`, `test_kill_switch_blocks_retry_switch_and_replan_paths`, `test_kill_switch_on_resume_crash_recovery_and_no_secret_leakage`, `tests/test_api.py::test_full_api_approval_lifecycle_across_restart_and_kill_switch` |
| **LG-17** | P2 | Audit consistency without secret leakage | **Verified / Closed** | `test_kill_switch_on_resume_crash_recovery_and_no_secret_leakage` & `tests/test_api.py::test_full_api_approval_lifecycle_across_restart_and_kill_switch` |

---

## 2. Adaptive Intelligence (`AI-01` – `AI-10`)

| ID | Priority | Item | Status | Honest Assessment & Evidence |
| :--- | :---: | :--- | :--- | :--- |
| **AI-01** | P1 | Improve unseen-family generalization | **Open (Research Limitation)** | Unseen-40 completion remains `50%` across `rule_based`, `deployed_full`, `numeric_only`, `domain_agnostic_balanced`; TF-IDF task-text leakage diagnosed in `EXPERIMENTS.md` |
| **AI-02** | P1 | Improve LOFO & L2FO performance | **Open (Research Limitation)** | Macro LOFO: `0.2142` (full), `0.3968` (numeric-only), `0.3750` (domain-agnostic balanced; `polling_changing_state` lifted `0.0000 -> 0.4054`, `goal_drift = 1.0000`); L2FO `0/82` |
| **AI-03** | P1 | Improve `ASK_HUMAN` & `REPLAN` selection | **Open (Research Limitation)** | Monopolized labels in single families (`high_risk_ambiguity`, `multi_tool_cascading_failure`); deterministic `PolicyValidator` enforces safety |
| **AI-04** | P1 | Pagination & polling discrimination | **Partially Verified** | Verified on simulator benchmarks + independent SQLite billing API (`tests/test_api.py::test_independent_agent_and_service_recovery_through_api`); live third-party SaaS open |
| **AI-05** | P1 | `ProgressEvaluator` validation on external trajectories | **Partially Verified** | Custom `BillingProgressEvaluator` + `DeterministicProgressEvaluator` tested without simulator conventions (`examples/independent_agent.py`, `test_progress_evaluator_real_world_non_simulator_edge_cases`); live third-party APIs open |
| **AI-06** | P2 | Independent counterfactual dataset audit | **Open** | Training counterfactual rollouts remain simulator-generated (`training/generate_dataset.py`) |
| **AI-07** | P2 | OOD detection & confidence calibration | **Partially Verified (Measured)** | Added Brier/ECE metrics in `training/evaluate_generalization.py`: ID `ECE=0.0000` vs LOFO OOD `ECE=0.6841` (`full`) / `0.5952` (`numeric_only`) / `0.6107` (`domain_agnostic_balanced`); low-confidence & corrupted artifact fallbacks tested |
| **AI-08** | P2 | Safety-constrained learned policy | **Open (Experimental)** | Kept non-default (`Unseen-40` completion `25%` vs `50%`) |
| **AI-09** | P2 | Noisy, misleading & prompt-injected tool outputs | **Verified (Local Suite)** | `test_noisy_misleading_and_prompt_injected_outputs_handled_safely` + `test_prompt_injection_to_unauthorized_tool_denied` |
| **AI-10** | P2 | Adaptation & fail-closed behavior under changing schemas | **Verified (Safety) / Open (Adaptation)** | `test_changing_tool_schemas_fail_closed` verifies fail-closed blocking; zero-shot schema-drift completion remains `50%` |

---

## 3. Benchmarking & Scientific Evidence (`BM-01` – `BM-09`)

| ID | Priority | Item | Status | Evidence / Notes |
| :--- | :---: | :--- | :--- | :--- |
| **BM-01, BM-09** | P1–P2 | Re-run benchmark & record git SHA / artifact hashes | **Verified (`evaluate_generalization`) / Partial (`p2_400_benchmark`)** | `python -m training.evaluate_generalization` regenerated [`leave_one_family_out.json`](file:///c:/Users/HP/Desktop/LoopGuard/benchmarks/results/leave_one_family_out.json) with git SHA, command, and dataset/model SHA-256 hashes |
| **BM-02..BM-08** | P1–P2 | Multi-seed checks, paired comparisons, Wilson + cluster bootstrap CIs, leakage check | **Implemented & Reproduced** | `multi_seed_test_accuracy` (`42, 101`) added to `evaluate_generalization.py`; `loopguard/evaluation/ablation.py` provides Wilson 95% CIs, cluster bootstrap CIs, and paired diffs; `test_dataset_splits_have_zero_group_leakage` passes |

---

## 4. Security Verification Matrix (`SEC-01` – `SEC-20`)

See [`SECURITY_TEST_MATRIX.md`](file:///c:/Users/HP/Desktop/LoopGuard/SECURITY_TEST_MATRIX.md#L50-L71) for the 1-to-1 boundary, named automated test, and limitation mapping for every single requirement **`SEC-01` through `SEC-20`**. All 20 items now map directly to named passing tests (with `SEC-14` & `SEC-07` also verified across the `/api/v1/*` FastAPI layer in `tests/test_api.py`).

---

## 5. External Integration, API & UI (`API-01` – `API-08`, `UI-01` – `UI-10`)

| ID Range | Scope | Status | Verification Evidence |
| :--- | :--- | :--- | :--- |
| **API-01, API-02** | Independent LangGraph agent + SQLite external billing service (`0` simulator imports) | **Verified (Local Service)** | `examples/independent_agent.py` + `tests/test_api.py::test_independent_agent_and_service_recovery_through_api` |
| **API-03..API-07** | Authenticated `/api/v1/*` lifecycle (`execute`, inspect `pending`, `resume` across restart, kill switch, `401`/`403`/`404`/`422`/`503` error contracts) | **Verified** | `app/main.py` + `tests/test_api.py::test_api_authentication_authorization_and_error_contracts` & `test_full_api_approval_lifecycle_across_restart_and_kill_switch` |
| **API-08** | Executor, fencing, idempotency, `ProgressEvaluator` & approval contract docs | **Verified** | [`EXECUTOR_CONTRACT.md`](file:///c:/Users/HP/Desktop/LoopGuard/EXECUTOR_CONTRACT.md) |
| **UI-01..UI-10** | Streamlit dashboard interactive views & smoke check | **Partially Verified** | `app/dashboard.py` passes `AppTest` with `0` exceptions; dedicated deep observability UI cards (`UI-06`/`UI-07`) remain enhancement work |

---

## 6. Deployment, Packaging & Documentation (`DEP-01` – `DEP-10`, `DOC-01` – `DOC-08`)

| ID Range | Scope | Status | Verification / Notes |
| :--- | :--- | :--- | :--- |
| **DEP-02, DEP-04, DEP-05, DEP-06, DEP-07, DEP-09** | Locked deps, Compose persistent volumes + API healthcheck, `.env.example`, schema migration, runbook | **Verified (Config / Local)** | `requirements-lock.txt`, `docker-compose.yml`, `.env.example`, `app/main.py` `/api/v1/health/detailed`, `EXECUTOR_CONTRACT.md`, `pip check` |
| **DEP-01, DEP-03** | Clean-clone install & live Docker Compose build/up on Windows host daemon | **Pending Host Verification** | `docker version` reported `//./pipe/docker_engine` unavailable in sandbox |
| **DOC-01..DOC-08** | Issue register, security matrix, experiments, executor contract & limitations | **Reconciled / Demo Prep Open** | Reconciled in `ISSUE_REGISTER.md`, `SECURITY_TEST_MATRIX.md`, `EXPERIMENTS.md`, `EXECUTOR_CONTRACT.md`; judge live demo rehearsal open |
