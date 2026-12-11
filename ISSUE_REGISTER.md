# LoopGuard — Consolidated Issue Register

**Reviewed Repository Baseline:** [`70369e1`](https://github.com/SpandanM110/LoopGuard/commit/70369e10ad83329d5a9238deadb1041d7f3d7cf2) + December 11, 2026 P1/P2 Closure Pass  
**Evidence Standard:** Statuses use **VERIFIED** (implementation + named positive/negative tests executed), **PARTIAL** (local/partial coverage with remaining scope noted), **OPEN** (implementation or clean-host verification missing), or **OPEN (Research Limitation)**.

---

## 1. Runtime Correctness & Security (`LG-01` – `LG-17`)

| ID | Priority | Item | Status | Evidence / Notes |
| :--- | :---: | :--- | :--- | :--- |
| **LG-01** | P1 | Signed approval HMAC bypass without secret across restart | **VERIFIED** | `tests/test_security_matrix.py::test_signed_approval_restart_without_secret_fails_closed` |
| **LG-02** | P1 | Non-finite/invalid TTL bypass (`NaN`, `inf`, `<= 0`, `bool`) | **VERIFIED** | `tests/test_security_matrix.py::test_approval_ttl_validation_rejects_invalid_values_across_entry_points` |
| **LG-03** | P2 | Missing HMAC secret preserves recoverable `PENDING_APPROVAL` | **VERIFIED** | `release_session_claim`; `test_signed_approval_restart_without_secret_fails_closed` |
| **LG-04** | P1 | Approval tampering, replay & binding integrity | **VERIFIED** | `test_approval_hmac_integrity_blocks_forged_or_missing_signature`, `test_fail_closed_when_approval_metadata_missing_empty_or_persisted_mismatch` |
| **LG-05** | P1 | Rejected/expired/mismatched approvals consume fencing gen | **VERIFIED** | `test_rejected_and_expired_approvals_do_not_advance_fencing_generation`, `test_approval_binding_mismatch_does_not_allocate_fencing_generation` |
| **LG-06** | P1 | Idempotency conflicts & uncertain execution (`IN_DOUBT`) | **VERIFIED** | `test_downstream_idempotency_key_reuse_conflict_rejected`, `test_downstream_crash_and_in_doubt_reconciliation` |
| **LG-07** | P1 | Stale workers executing past lease / fencing generation | **VERIFIED** | `test_concurrent_delayed_worker_a_rejected_at_downstream_boundary`, `test_full_runner_cross_task_fencing_integration_against_downstream_ledger` |
| **LG-08** | P1 | Production allowlist, schemas, operator auth & malformed expiry | **VERIFIED** | `test_production_mode_fails_closed_without_operator_auth`, `test_malformed_persisted_approval_expiry_fails_closed`, `test_approval_clock_jump_forward_and_backward_behavior` |
| **LG-09** | P1 | Validate persisted SQLite `lease_expires_at` consistently | **VERIFIED** | `parse_persisted_expiry` in `verify_lease()`, `renew_lease()`, `allocate_fencing_generation()`, `claim_session_for_resume()`; `test_corrupted_lease_expires_at_fails_verify_renew_and_fencing` |
| **LG-10** | P1 | Explicit mandatory vs optional approval expiry contract | **VERIFIED** | `require_approval_expiry` defaults to `production_mode`; `test_mandatory_vs_optional_approval_expiry_contract`; documented in [`EXECUTOR_CONTRACT.md`](EXECUTOR_CONTRACT.md) |
| **LG-11** | P3 | Complete SQLite sidecar rules in `.gitignore` | **VERIFIED** | `.gitignore` covers `*.db*`, `*.sqlite*`, `*.sqlite3*` (`-wal`/`-shm`) |
| **LG-12** | P1 | True cross-process (`spawn`) approval resume concurrency | **VERIFIED** | `tests/test_durable_safety.py::test_true_multiprocess_approval_resume_race_exactly_once` |
| **LG-13** | P1 | Crash recovery across resume & subprocess termination boundaries | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_exhaustive_crash_boundary_matrix_and_subprocess_restart` (`os._exit(1)` crash after claim/fencing, post-commit `IN_DOUBT`, explicit `reconcile`) |
| **LG-14** | P1 | Lease expiry, renewal & fencing under synchronized contention | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_simultaneous_multiprocess_lease_renewal_reclamation_and_downstream_contention` + `test_lease_expiry_renewal_and_fencing_contention_lifecycle` |
| **LG-15** | P1 | Exhaustive 13-case negative approval rejection matrix | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_exhaustive_approval_rejection_matrix` |
| **LG-16** | P1 | Kill-switch coverage across execution, recovery, resume & `IN_DOUBT` | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_kill_switch_full_lifecycle_and_audit_contract`, `test_kill_switch_blocks_retry_switch_and_replan_paths` |
| **LG-17** | P2 | Audit consistency & redaction across security transitions | **PARTIAL** | Transition durability & secret non-leakage tested in `test_kill_switch_full_lifecycle_and_audit_contract`; arbitrary opaque executor payloads remain caller-sanitized |

---

## 2. Deployment & API Readiness (`NEW-01` – `NEW-06`, `API-01` – `API-08`, `DEP-01` – `DEP-10`)

| ID | Priority | Item | Status | Evidence / Notes |
| :--- | :---: | :--- | :--- | :--- |
| **NEW-01 / DEP-04** | P1 | Compose loads `.env`, strict startup & template `.env.example` | **VERIFIED (Config) / OPEN (Host Docker Run)** | `docker-compose.yml` uses `.env` + `LOOPGUARD_STRICT_STARTUP=1`; startup/placeholder tests pass locally; live container run pending Docker daemon |
| **NEW-02 / DEP-07** | P1 | Separate liveness (`/health`, `/api/v1/health/live`) from readiness (`/api/v1/health/ready`, `503`) | **VERIFIED** | `app/main.py` checks model artifact, non-placeholder credentials, and SQLite DB connectivity; `tests/test_api.py::test_liveness_readiness_separation_and_legacy_demo_isolation` |
| **NEW-03 / API-01 / API-02** | P1 | Separate HTTP billing service subprocess + separately authored LangGraph `StateGraph` | **VERIFIED (Local Subprocess HTTP)** | [`examples/billing_http_service.py`](examples/billing_http_service.py) + `IndependentLangGraphAgent` (`StateGraph`) tested across real TCP localhost sockets in `tests/test_external_http_integration.py` |
| **NEW-04 / DEP-05** | P2 | CI and `Dockerfile` install from `requirements-lock.txt` | **VERIFIED (Config) / OPEN (Docker Build)** | `.github/workflows/ci.yml` & `Dockerfile` both install `requirements-lock.txt` + `pip install -e . --no-deps`; `pip check` clean |
| **NEW-05 / API-07** | P2 | Real `uvicorn` server process kill & restart preserving durable HITL resume | **VERIFIED** | `tests/test_external_http_integration.py::test_real_subprocess_api_restart_and_separate_http_billing_service` |
| **NEW-06** | P2 | Isolate legacy demo routes (`/run`, `/scenarios`, `/benchmark`) behind `LOOPGUARD_DISABLE_LEGACY_DEMO=1` | **VERIFIED** | Enabled in `docker-compose.yml` and tested (`403`) in `test_liveness_readiness_separation_and_legacy_demo_isolation` & `test_real_subprocess_api_restart_and_separate_http_billing_service` |
| **API-03..API-06, API-08** | P1–P2 | Authenticated `/api/v1/*` lifecycle, HTTP timeout `IN_DOUBT`, `/reconcile`, error contracts & `EXECUTOR_CONTRACT.md` | **VERIFIED** | Covered in `app/main.py`, [`EXECUTOR_CONTRACT.md`](EXECUTOR_CONTRACT.md), `tests/test_api.py`, and `tests/test_external_http_integration.py` |
| **DEP-01..DEP-03** | P1 | Clean-clone install & live `docker build` / `docker compose up` on Windows Docker daemon | **OPEN (Pending Host Verification)** | `docker version` inside sandbox failed (`//./pipe/docker_engine` unreachable); requires running Docker Desktop on host |

---

## 3. Adaptive Intelligence & Benchmarking (`AI-01` – `AI-10`, `BM-01` – `BM-09`)

| ID | Priority | Item | Status | Evidence / Honest Limits |
| :--- | :---: | :--- | :--- | :--- |
| **AI-01 / AI-02 / AI-03** | P1 | Cross-family generalization (LOFO / L2FO / held-out `ASK_HUMAN` & `REPLAN`) | **OPEN (Research Limitation)** | Macro LOFO accuracy: `0.2142` (`full`), `0.3968` (`numeric_only`), `0.3750` (`domain_agnostic_balanced`); L2FO `0/82`; Unseen-40 `50%`; policy NOT promoted as universal OOD solver |
| **AI-04 / AI-05** | P1 | Pagination/polling discrimination & `ProgressEvaluator` outside simulator | **PARTIAL** | Verified against `IndependentBillingService` over local HTTP subprocesses & `BillingProgressEvaluator`; live third-party SaaS APIs open |
| **AI-06 / BM-07** | P2 | Counterfactual dataset leakage & provenance audit | **VERIFIED (Local Audit)** | [`benchmarks/results/dataset_audit.json`](benchmarks/results/dataset_audit.json) (`0` group overlap, `0` task overlap, `0` overlap with seeds `100`–`139`); synthetic simulator provenance disclosed |
| **AI-07 / AI-08** | P2 | OOD calibration (`Brier`/`ECE`) & safety-constrained policy | **OPEN (Research Limitation)** | In-distribution `ECE=0.0000` vs LOFO mean `ECE=0.6841` (`full`); `safety_constrained_learned` scores `25%` on Unseen-40; deterministic `PolicyValidator` enforces safety |
| **AI-09 / AI-10** | P2 | Noisy/prompt-injected outputs & fail-closed drifted tool schemas | **VERIFIED** | `test_noisy_misleading_and_prompt_injected_outputs_handled_safely`, `test_changing_tool_schemas_fail_closed` |
| **BM-01..BM-09** | P1–P2 | 480-task matched-seed suite, Wilson & cluster bootstrap CIs, paired diffs, reproducibility metadata | **PARTIAL / REPRODUCED** | Re-run cleanly via `python -m loopguard.evaluation.ablation` and `python -m training.evaluate_generalization` (with `git_commit` + artifact hashes); multi-seed OOD expansion remains open |

---

## 4. Security Coverage & Product (`SEC-01` – `SEC-20`, `UI-01` – `UI-10`, `DOC-01` – `DOC-08`)

| Scope | Status | Reference |
| :--- | :--- | :--- |
| **`SEC-01` – `SEC-20`** | **VERIFIED** (`SEC-13`/`SEC-17`/`SEC-07` scoped clearly) | Individual test mapping in [`SECURITY_TEST_MATRIX.md`](SECURITY_TEST_MATRIX.md) |
| **`UI-01` – `UI-10`** | **PARTIAL** | `app/dashboard.py` passes `AppTest` (`0` exceptions); deeper UI cards for live fencing/reconciliation/kill-switch audit remain enhancement work |
| **`DOC-01` – `DOC-08`** | **VERIFIED (Docs & Local Demo)** / **OPEN (Host Docker Check & Live Pitch)** | `SECURITY.md`, `ARCHITECTURE.md`, `EXPERIMENTS.md`, `LIMITATIONS.md`, `EXECUTOR_CONTRACT.md`, `ISSUE_REGISTER.md`, and deterministic E2E demo [`examples/hackathon_demo.py`](examples/hackathon_demo.py) |
