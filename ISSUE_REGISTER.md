# LoopGuard — Consolidated Issue Register

**Reviewed Baseline:** [`5332d41`](https://github.com/SpandanM110/LoopGuard/commit/5332d41d303b2287d9b1be8e3bc4047ccfc8c82d) + Post-`5332d41` P0/P1 Closure Pass (December 11, 2026)  
**Evidence Standard:** Statuses distinguish **VERIFIED** (implementation + named positive/negative tests executed after final edits), **PARTIAL** (local/subprocess evidence while host container or third-party production validation remains open), and **OPEN** / **OPEN (Research Limitation)**.

---

## 1. Runtime Correctness & Security (`LG-01` – `LG-17`, `NEW-08` – `NEW-09`)

| ID | Priority | Item | Status | Evidence / Notes |
| :--- | :---: | :--- | :--- | :--- |
| **NEW-08** | P0 | Repair `SQLiteCheckpointSaver.put()` return contract & remove duplicate audit method definitions | **VERIFIED** | Removed duplicate `append_audit_event`/`get_audit_log` definitions; `put()` returns `RunnableConfig`; safe `ROLLBACK` cleanup; `tests/test_durable_safety.py::test_sqlite_checkpoint_saver_put_contract_roundtrip_rollback_and_langgraph_restart` |
| **NEW-09** | P0 | Secure independent billing HTTP endpoints (`X-Service-Token`) & remove production host port `8001` | **VERIFIED (App & Config) / OPEN (Live Host Compose)** | `examples/billing_http_service.py` enforces constant-time `X-Service-Token` (`LOOPGUARD_BILLING_SERVICE_TOKEN` >= 16 bytes, `503`/`401`/`403`); `docker-compose.yml` removes `8001:8001` (`docker-compose.dev.yml` restricts optional port to `127.0.0.1:8001:8001`); `app/main.py` requires & sends token; `tests/test_external_http_integration.py::test_billing_http_service_auth_and_compose_hardening` |
| **LG-01..LG-11** | P1–P3 | HMAC bypass, TTL validation, missing-secret recovery, tampering, fencing on rejection, `IN_DOUBT`, stale workers, schema/auth fail-closed, `lease_expires_at`, mandatory expiry, `.gitignore` sidecars | **VERIFIED** | Covered in [`SECURITY_TEST_MATRIX.md`](SECURITY_TEST_MATRIX.md) (rows 14–42) and [`EXECUTOR_CONTRACT.md`](EXECUTOR_CONTRACT.md) |
| **LG-12** | P1 | True cross-process (`spawn`) approval resume concurrency | **VERIFIED** | `tests/test_durable_safety.py::test_true_multiprocess_approval_resume_race_exactly_once` |
| **LG-13** | P1 | Crash recovery & genuine post-HMAC/pre-fencing fault-injection + `os._exit(1)` crash across resume, renewal & `IN_DOUBT` reconciliation | **VERIFIED** | Distinguishes wrong operator token from post-HMAC pre-fencing DB fault & spawned `os._exit(1)` crash; `tests/test_runtime_closure_matrix.py::test_exhaustive_crash_boundary_matrix_and_subprocess_restart` & `test_crash_injection_at_auth_hmac_dispatch_renewal_and_reconcile` |
| **LG-14** | P1 | Lease expiry, synchronized renewal-vs-reclamation boundary race & downstream fencing | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_synchronized_multiprocess_renewal_vs_reclamation_at_exact_expiry_boundary` & `test_simultaneous_multiprocess_lease_renewal_reclamation_and_downstream_contention` |
| **LG-15** | P1 | 13-case negative approval rejection matrix | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_exhaustive_approval_rejection_matrix` |
| **LG-16** | P1 | Kill-switch coverage across execution, recovery, pending/resume, `IN_DOUBT` & restart | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_kill_switch_full_lifecycle_and_audit_contract`, `tests/test_durable_safety.py::test_kill_switch_blocks_retry_switch_and_replan_paths` |
| **LG-17** | P1 | Transactional SQLite state+audit writes (`BEGIN IMMEDIATE`), free-text secret scrubbing & durable audit log (`lg_audit_log`) | **VERIFIED** | `_insert_audit_tx` commits inside the same `BEGIN IMMEDIATE` transaction as `save_session`, `allocate_fencing_generation`, `claim_session_for_resume`, `activate_kill_switch`, `deactivate_kill_switch`, `release_session_claim`, `delete_session`; `redact_audit_payload()` scrubs free-text Bearer/API/inline secrets; `tests/test_durable_safety.py::test_audit_free_text_redaction_and_atomic_sqlite_rollback` & `test_durable_audit_ordering_redaction_and_restart_survival` |

---

## 2. Deployment, Readiness & External Integration (`NEW-01` – `NEW-07`, `API-01` – `API-10`, `DEP-01` – `DEP-10`)

| ID | Priority | Item | Status | Evidence / Notes |
| :--- | :---: | :--- | :--- | :--- |
| **NEW-01 / DEP-04** | P1 | Compose loads `.env`, strict startup & `.env.example` template (`LOOPGUARD_BILLING_SERVICE_TOKEN` included) | **VERIFIED (Config) / OPEN (Host Docker Run)** | `docker-compose.yml` defines isolated `billing` (internal-only), `api`, `dashboard` using `.env`; `docker-compose.dev.yml` adds loopback override; live host Compose run pending host Docker daemon access |
| **NEW-02 / DEP-07** | P1 | Separate liveness (`/health`, `/api/v1/health/live`) from readiness (`/api/v1/health/ready`, `503`) | **VERIFIED** | `tests/test_api.py::test_liveness_readiness_separation_and_legacy_demo_isolation` |
| **NEW-03 / API-01 / API-02** | P1 | Separate HTTP billing service with isolated DB + `StateGraph` agent + Compose `billing` container | **PARTIAL (Local Subprocess Verified / Compose Host Run Open)** | API subprocess has zero access to `billing` SQLite file & uses `X-Service-Token`; Compose defines dedicated internal `billing` + `billing_data` volume; verified across local TCP subprocesses in `tests/test_external_http_integration.py` |
| **NEW-04 / DEP-05** | P2 | CI and `Dockerfile` install pinned `requirements-lock.txt` | **VERIFIED (CI & Config) / OPEN (Docker Build)** | `.github/workflows/ci.yml` & `Dockerfile` install `requirements-lock.txt`; `pip check` clean (`No broken requirements found.`) |
| **NEW-05 / API-07** | P2 | Actual `uvicorn` API server termination & restart preserving durable resume + lifespan WAL flush | **VERIFIED** | `tests/test_external_http_integration.py::test_real_subprocess_api_restart_and_separate_http_billing_service` & `test_graceful_sigterm_shutdown_and_client_disconnect_preservation` |
| **NEW-06** | P2 | Legacy demo routes gated behind `LOOPGUARD_DISABLE_LEGACY_DEMO=1` (`403`) | **VERIFIED** | Enabled in `docker-compose.yml` & tested in `tests/test_api.py` and `tests/test_external_http_integration.py` |
| **NEW-07** | P1 | Remote billing HTTP readiness probe when `LOOPGUARD_BILLING_SERVICE_URL` is configured | **VERIFIED** | `_evaluate_readiness()` validates token config & probes `GET {url}/health`; returns `503` when billing HTTP service stops or token is missing while `/api/v1/health/live` stays `200` |
| **API-03..API-06, API-08** | P1–P2 | Authenticated `/api/v1/*` lifecycle, `/audit`, `/reconcile`, HTTP timeout `IN_DOUBT` & `EXECUTOR_CONTRACT.md` | **VERIFIED** | [`app/main.py`](app/main.py), [`EXECUTOR_CONTRACT.md`](EXECUTOR_CONTRACT.md), `tests/test_api.py`, `tests/test_external_http_integration.py` |
| **API-09 / P1-02..P1-04** | P1 | Duplicate `task_id` conflict (`409`), disconnect idempotent replay, lifespan WAL checkpointing & API rejection/kill-switch parity | **VERIFIED** | `lg_task_registry` in [`durable_checkpoint.py`](loopguard/adapters/durable_checkpoint.py); `tests/test_api.py::test_api_duplicate_task_conflict_and_idempotent_replay`, `test_api_approval_rejection_matrix_and_kill_switch_parity`, `tests/test_external_http_integration.py::test_graceful_sigterm_shutdown_and_client_disconnect_preservation` |
| **API-10 / P1-07** | P1 | Second independent domain workflow (read-only KB search & archive recovery with Pydantic schemas) | **VERIFIED** | [`examples/kb_retrieval_workflow.py`](examples/kb_retrieval_workflow.py) & `tests/test_langgraph_adapter.py::test_second_domain_kb_retrieval_workflow_with_pydantic_normalization` |
| **DEP-01..DEP-03** | P1 | Clean-clone install & live `docker build` / `docker compose up` on Windows host daemon | **OPEN (Pending Host Docker Daemon Outside Sandbox)** | Sandbox denies reading host Docker client config (`C:\Users\HP\.docker\config.json`); host Docker verification remains external |

---

## 3. Adaptive Intelligence & Benchmarking (`AI-01` – `AI-10`, `BM-01` – `BM-09`)

| ID | Priority | Item | Status | Honest Evidence / Limits |
| :--- | :---: | :--- | :--- | :--- |
| **AI-01 / AI-02 / AI-03** | P1 | Cross-family generalization (LOFO / L2FO / held-out `ASK_HUMAN` & `REPLAN`) | **OPEN (Research Limitation)** | 3-seed `(42, 101, 202)` Macro LOFO: `0.2142 ± 0.0` (`full`), `0.3968 ± 0.0` (`numeric_only`), `0.3750 ± 0.0` (`domain_agnostic_balanced`); L2FO `0/82`; Unseen-40 `50%`; `ood_deployment_policy.learned_policy_default_for_ood=false` (`RuleBasedPolicy` default for OOD) |
| **AI-04 / AI-05** | P1 | Pagination/polling discrimination & `ProgressEvaluator` on external trajectories | **PARTIAL** | Verified across both HTTP billing (`examples/independent_agent.py`) and KB retrieval (`examples/kb_retrieval_workflow.py`); third-party production SaaS APIs open |
| **AI-06 / BM-07** | P2 | Counterfactual dataset leakage & provenance audit | **VERIFIED (Local Audit)** | [`benchmarks/results/dataset_audit.json`](benchmarks/results/dataset_audit.json) (`0` split/task/eval-seed overlap); synthetic simulator provenance disclosed |
| **AI-07 / AI-08** | P2 | OOD calibration (`Brier`/`ECE`) & safety-constrained policy | **OPEN (Research Limitation)** | In-distribution `ECE=0.0000` vs 3-seed LOFO mean `ECE=0.6841 ± 0.0` (`full`), `0.5952` (`numeric_only`); `safety_constrained_learned` `25%` on Unseen-40 |
| **AI-09 / AI-10** | P2 | Noisy/prompt-injected outputs & fail-closed drifted tool schemas | **VERIFIED (Safety) / OPEN (Schema Adaptation)** | `test_noisy_misleading_and_prompt_injected_outputs_handled_safely`, `test_changing_tool_schemas_fail_closed` |
| **BM-01..BM-09** | P1–P2 | 480-task matched-seed suite (`git_commit`, Wilson/bootstrap CIs, paired diffs), 3-seed LOFO & calibration | **VERIFIED (480 Known + 3-Seed LOFO) / OOD Limited** | Canonical 480-task [`benchmarks/results/p2_400_benchmark.json`](benchmarks/results/p2_400_benchmark.json) & 3-seed LOFO [`benchmarks/results/leave_one_family_out.json`](benchmarks/results/leave_one_family_out.json); cross-family OOD accuracy remains open research |

---

## 4. Security Matrix, UI & Presentation (`SEC-01` – `SEC-20`, `UI-01` – `UI-10`, `DOC-01` – `DOC-08`)

| Scope | Status | Reference |
| :--- | :--- | :--- |
| **`SEC-01` – `SEC-20`** | **VERIFIED** (`SEC-07`/`SEC-13` scoped honestly) | Granular 1-to-1 boundary/test mapping (57 rows) in [`SECURITY_TEST_MATRIX.md`](SECURITY_TEST_MATRIX.md) |
| **`UI-01` – `UI-10`** | **VERIFIED (Interactive Showcase & `AppTest`)** | [`app/dashboard.py`](app/dashboard.py) displays canonical 480-task metrics, calibration summary, fencing/idempotency/audit panels & `alt=` accessibility names; passes [`tests/test_dashboard.py`](tests/test_dashboard.py) (`AppTest`) & live Streamlit Agent API with `0` console warnings |
| **`DOC-01` – `DOC-08`** | **VERIFIED (Docs & 3x E2E Demo)** / **OPEN (Host Docker Check & Live Pitch)** | Reconciled `README.md`, `BENCHMARK.md`, `SECURITY.md`, `ARCHITECTURE.md`, `EXPERIMENTS.md`, `LIMITATIONS.md`, `EXECUTOR_CONTRACT.md`, `SECURITY_TEST_MATRIX.md`, `ISSUE_REGISTER.md`; 3 consecutive clean runs of [`examples/hackathon_demo.py`](examples/hackathon_demo.py) |
