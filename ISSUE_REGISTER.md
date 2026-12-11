# LoopGuard — Consolidated Issue Register

**Reviewed Baseline:** [`cee5431`](https://github.com/SpandanM110/LoopGuard/commit/cee54313ab978258e66a6728692de8b5a159ebf6) + Post-`cee5431` Closure Pass (December 11, 2026)  
**Evidence Standard:** Statuses distinguish **VERIFIED** (implementation + named positive/negative tests executed), **PARTIAL** (local/subprocess evidence while host container or third-party production validation remains open), and **OPEN** / **OPEN (Research Limitation)**.

---

## 1. Runtime Correctness & Security (`LG-01` – `LG-17`)

| ID | Priority | Item | Status | Evidence / Notes |
| :--- | :---: | :--- | :--- | :--- |
| **LG-01..LG-11** | P1–P3 | HMAC bypass, TTL validation, missing-secret recovery, tampering, fencing on rejection, `IN_DOUBT`, stale workers, schema/auth fail-closed, `lease_expires_at`, mandatory expiry, `.gitignore` sidecars | **VERIFIED** | Covered in [`SECURITY_TEST_MATRIX.md`](SECURITY_TEST_MATRIX.md) (rows 14–42) and [`EXECUTOR_CONTRACT.md`](EXECUTOR_CONTRACT.md) |
| **LG-12** | P1 | True cross-process (`spawn`) approval resume concurrency | **VERIFIED** | `tests/test_durable_safety.py::test_true_multiprocess_approval_resume_race_exactly_once` |
| **LG-13** | P1 | Crash recovery & fault-injection across resume, auth, HMAC, fencing, dispatch, renewal, post-commit `IN_DOUBT`, and reconciliation | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_exhaustive_crash_boundary_matrix_and_subprocess_restart` & `test_crash_injection_at_auth_hmac_dispatch_renewal_and_reconcile` |
| **LG-14** | P1 | Lease expiry, synchronized renewal-vs-reclamation boundary race & downstream fencing | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_synchronized_multiprocess_renewal_vs_reclamation_at_exact_expiry_boundary` & `test_simultaneous_multiprocess_lease_renewal_reclamation_and_downstream_contention` |
| **LG-15** | P1 | 13-case negative approval rejection matrix | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_exhaustive_approval_rejection_matrix` |
| **LG-16** | P1 | Kill-switch coverage across execution, recovery, pending/resume, `IN_DOUBT` & restart | **VERIFIED** | `tests/test_runtime_closure_matrix.py::test_kill_switch_full_lifecycle_and_audit_contract`, `tests/test_durable_safety.py::test_kill_switch_blocks_retry_switch_and_replan_paths` |
| **LG-17** | P2 | Durable ordered audit log (`lg_audit_log`) & secret redaction across restarts | **VERIFIED (Local Runtime)** | `SQLiteCheckpointSaver.lg_audit_log` + `redact_audit_payload`; `test_durable_audit_ordering_redaction_and_restart_survival` |

---

## 2. Deployment, Readiness & External Integration (`NEW-01` – `NEW-07`, `API-01` – `API-08`, `DEP-01` – `DEP-10`)

| ID | Priority | Item | Status | Evidence / Notes |
| :--- | :---: | :--- | :--- | :--- |
| **NEW-01 / DEP-04** | P1 | Compose loads `.env`, strict startup & `.env.example` template | **VERIFIED (Config) / OPEN (Host Docker Run)** | `docker-compose.yml` defines isolated `billing`, `api`, `dashboard` using `.env`; live container startup pending host Docker daemon |
| **NEW-02 / DEP-07** | P1 | Separate liveness (`/health`, `/api/v1/health/live`) from readiness (`/api/v1/health/ready`, `503`) | **VERIFIED** | `tests/test_api.py::test_liveness_readiness_separation_and_legacy_demo_isolation` |
| **NEW-03 / API-01 / API-02** | P1 | Separate HTTP billing service with isolated DB + `StateGraph` agent + Compose `billing` container | **PARTIAL (Local Subprocess Verified / Compose Host Run Open)** | API subprocess has zero access to `billing` SQLite file; Compose defines dedicated `billing` + `billing_data` volume; verified across local TCP subprocesses in `tests/test_external_http_integration.py` |
| **NEW-04 / DEP-05** | P2 | CI and `Dockerfile` install pinned `requirements-lock.txt` | **VERIFIED (CI & Config) / OPEN (Docker Build)** | `.github/workflows/ci.yml` & `Dockerfile` install `requirements-lock.txt`; `pip check` clean |
| **NEW-05 / API-07** | P2 | Actual `uvicorn` API server termination & restart preserving durable resume | **VERIFIED** | `tests/test_external_http_integration.py::test_real_subprocess_api_restart_and_separate_http_billing_service` |
| **NEW-06** | P2 | Legacy demo routes gated behind `LOOPGUARD_DISABLE_LEGACY_DEMO=1` (`403`) | **VERIFIED** | Enabled in `docker-compose.yml` & tested in `tests/test_api.py` and `tests/test_external_http_integration.py` |
| **NEW-07** | P1 | Remote billing HTTP readiness probe when `LOOPGUARD_BILLING_SERVICE_URL` is configured | **VERIFIED** | `_evaluate_readiness()` probes `GET {url}/health`; returns HTTP `503` (`remote_billing_ready: false`) when billing HTTP service stops while `/api/v1/health/live` stays `200` |
| **API-03..API-06, API-08** | P1–P2 | Authenticated `/api/v1/*` lifecycle, `/audit`, `/reconcile`, HTTP timeout `IN_DOUBT` & `EXECUTOR_CONTRACT.md` | **VERIFIED** | [`app/main.py`](app/main.py), [`EXECUTOR_CONTRACT.md`](EXECUTOR_CONTRACT.md), `tests/test_api.py`, `tests/test_external_http_integration.py` |
| **DEP-01..DEP-03** | P1 | Clean-clone install & live `docker build` / `docker compose up` on Windows host daemon | **OPEN (Pending Host Docker Daemon)** | Windows Docker Engine named pipe (`//./pipe/docker_engine`) unavailable inside sandbox |

---

## 3. Adaptive Intelligence & Benchmarking (`AI-01` – `AI-10`, `BM-01` – `BM-09`)

| ID | Priority | Item | Status | Honest Evidence / Limits |
| :--- | :---: | :--- | :--- | :--- |
| **AI-01 / AI-02 / AI-03** | P1 | Cross-family generalization (LOFO / L2FO / held-out `ASK_HUMAN` & `REPLAN`) | **OPEN (Research Limitation)** | Macro LOFO: `0.2142` (`full`), `0.3968` (`numeric_only`), `0.3750` (`domain_agnostic_balanced`); L2FO `0/82`; Unseen-40 `50%`; learned policy stays non-default for OOD |
| **AI-04 / AI-05** | P1 | Pagination/polling discrimination & `ProgressEvaluator` on external trajectories | **PARTIAL** | Verified over local HTTP billing subprocess (`tests/test_external_http_integration.py`); third-party production SaaS APIs open |
| **AI-06 / BM-07** | P2 | Counterfactual dataset leakage & provenance audit | **VERIFIED (Local Audit)** | [`benchmarks/results/dataset_audit.json`](benchmarks/results/dataset_audit.json) (`0` split/task/eval-seed overlap); synthetic simulator provenance disclosed |
| **AI-07 / AI-08** | P2 | OOD calibration (`Brier`/`ECE`) & safety-constrained policy | **OPEN (Research Limitation)** | In-distribution `ECE=0.0000` vs LOFO mean `ECE=0.6841` (`full`); `safety_constrained_learned` `25%` on Unseen-40 |
| **AI-09 / AI-10** | P2 | Noisy/prompt-injected outputs & fail-closed drifted tool schemas | **VERIFIED (Safety) / OPEN (Schema Adaptation)** | `test_noisy_misleading_and_prompt_injected_outputs_handled_safely`, `test_changing_tool_schemas_fail_closed` |
| **BM-01..BM-09** | P1–P2 | 480-task matched-seed suite (`git_commit`, Wilson/bootstrap CIs, paired diffs), LOFO/ECE | **PARTIAL / REPRODUCED** | Reproduced via `loopguard.evaluation.ablation` & `training.evaluate_generalization`; multi-seed OOD expansion remains open |

---

## 4. Security Matrix, UI & Presentation (`SEC-01` – `SEC-20`, `UI-01` – `UI-10`, `DOC-01` – `DOC-08`)

| Scope | Status | Reference |
| :--- | :--- | :--- |
| **`SEC-01` – `SEC-20`** | **VERIFIED** (`SEC-07`/`SEC-13` scoped honestly) | Granular 1-to-1 boundary/test mapping in [`SECURITY_TEST_MATRIX.md`](SECURITY_TEST_MATRIX.md) |
| **`UI-01` – `UI-10`** | **PARTIAL** | `app/dashboard.py` passes `AppTest` (`0` exceptions); deeper UI cards for live fencing/`IN_DOUBT`/audit remain enhancement work |
| **`DOC-01` – `DOC-08`** | **VERIFIED (Docs & E2E Demo)** / **OPEN (Host Docker Check & Live Pitch)** | `SECURITY.md`, `ARCHITECTURE.md`, `EXPERIMENTS.md`, `LIMITATIONS.md`, `EXECUTOR_CONTRACT.md`, `ISSUE_REGISTER.md`, [`examples/hackathon_demo.py`](examples/hackathon_demo.py) |
