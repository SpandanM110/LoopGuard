# LoopGuard — Consolidated Issue Register

**Tracking Baseline:** Post-`3c18ccd` release-hardening pass (December 2026)  
**Policy on Claims:** Statuses below reflect directly verified code paths, reproduced CLI/script outputs, and executed test suites. Known adaptive-generalization limitations and sandbox-unavailable Docker daemon checks are reported transparently rather than overstated.

---

## 1. Runtime & Security Issues (`LG-01` – `LG-08`)

| ID | Priority | Summary | Status | Evidence |
| :--- | :---: | :--- | :--- | :--- |
| **LG-01** | P1 | Signed approval bypasses HMAC check on restart without secret | **Closed** | `langgraph_adapter.py`; `test_signed_approval_restart_without_secret_fails_closed` |
| **LG-02** | P1 | `NaN`/`inf`/non-positive TTL bypasses expiry checks | **Closed** | `_validate_approval_ttl` across `__init__`/`run()`/`resume()`; parametrized TTL tests |
| **LG-03** | P2 | Missing HMAC secret deleted recoverable pending approval session | **Closed** | `resume()` preserves `PENDING_APPROVAL` via `release_session_claim` & recovers cleanly once secret is restored |
| **LG-04** | P1 | Approval metadata tampering, replay, missing fields, HMAC forgery | **Closed** | Fail-closed persisted + state HMAC-SHA256 binding verified in `tests/test_security_matrix.py` |
| **LG-05** | P1 | Rejected/expired/mismatched approvals consuming fencing generation | **Closed** | Non-allocating claim (`allocate_fencing=False`); generation allocated post-binding & idempotency |
| **LG-06** | P1 | Idempotency key reuse conflicts & uncertain execution (`IN_DOUBT`) | **Closed** | `SQLiteIdempotencyStore` + `DownstreamLedgerService` conflict/reconciliation tests |
| **LG-07** | P1 | Stale workers executing past lease/fencing generation | **Closed** | Resource-scoped monotonic generation, lease heartbeat, cross-process tests |
| **LG-08** | P1 | Production mode fail-closed tool allowlist, arg schemas, operator auth, malformed expiry, clock jumps | **Closed** | Added `parse_persisted_expiry` fail-closed handling + clock-jump regression tests |

---

## 2. Adaptive Intelligence Issues (`AI-01` – `AI-08`)

| ID | Priority | Summary | Status | Evidence / Honest Assessment |
| :--- | :---: | :--- | :--- | :--- |
| **AI-01** | P1 | Cross-family generalization to unseen scenario families | **Open (Documented Limitation)** | Macro LOFO accuracy: `0.2142` (full), `0.3968` (numeric-only); Unseen-40 completion: `50%` |
| **AI-02** | P1 | Leave-One/Two-Family-Out robustness | **Open (Documented Limitation)** | `leave_one_family_out.json` & `leave_family_out.json`; no generalization claim overfitted |
| **AI-03** | P1 | Consistent `ASK_HUMAN` & `REPLAN` selection on held-out families | **Open (Documented Limitation)** | Confusion matrices show held-out errors (e.g., `high_risk_ambiguity` `ASK_HUMAN->CONTINUE`) |
| **AI-04** | P1 | Legitimate pagination & changing-state polling misclassification mitigation | **Verified** | Covered in 12-family benchmark + non-simulator generic runner tests |
| **AI-05** | P1 | `ProgressEvaluator` validation on real non-simulator trajectories | **Verified** | `test_progress_evaluator_real_world_non_simulator_edge_cases` & generic runner API tests |
| **AI-06** | P2 | Independent counterfactual dataset audit beyond synthetic sim | **Open (Future Work)** | Current counterfactual rollouts originate inside `simulator/` |
| **AI-07** | P2 | OOD & calibrated confidence fallback under distribution shift | **Partial / Mitigated** | Low-confidence model fallback + corrupted artifact fallback tested (`tests/test_security_matrix.py`) |
| **AI-08** | P2 | `safety_constrained_learned` policy readiness as default | **Open (Experimental)** | Kept non-default (`Unseen-40` completion `25%` vs `50%` rule-based); transparently reported |

---

## 3. Benchmarking & Evaluation (`BM-01` – `BM-08`)

| ID | Scope | Status | Verification |
| :--- | :--- | :--- | :--- |
| **BM-01..BM-08** | Multi-seed counterfactual training, 2-step attribution window, 12-family + unseen-40 suite, LOFO/L2FO, numeric-only ablation, paired/Wilson/cluster bootstrap | **Verified / Reproduced** | Reproduced via `.venv\Scripts\python.exe -m training.evaluate_generalization`; metrics match `EXPERIMENTS.md` & `LIMITATIONS.md` |

---

## 4. Security Matrix Coverage (`SEC-01` – `SEC-18`)

| ID Range | Coverage Areas | Status | Verification |
| :--- | :--- | :--- | :--- |
| **SEC-01..SEC-18** | Unauthorized tool block, budget bound, confidence/corrupted-artifact fallback, task isolation, creation-time TTL, operator token auth, Pydantic/dict arg validation (incl. `bool`-as-`int`), SQLite/multiprocess downstream fencing, idempotency conflict & `IN_DOUBT`, global/resource scope alignment, kill switch, fail-closed HMAC & missing-secret session recovery, malformed persisted expiry, clock jumps | **Verified** | Covered by 42 tests in `tests/test_security_matrix.py` + `tests/test_durable_safety.py` |

---

## 5. Product, API & Demo (`PD-01` – `PD-10`)

| ID Range | Component | Status | Verification |
| :--- | :--- | :--- | :--- |
| **PD-01..PD-10** | FastAPI app, Streamlit dashboard (`app/dashboard.py`), SQLite downstream ledger demo (`examples/external_service_demo.py`), SHA-256 artifact check, docs suite (`README.md`, `SECURITY.md`, `SECURITY_TEST_MATRIX.md`, `ARCHITECTURE.md`, `EXPERIMENTS.md`, `LIMITATIONS.md`) | **Verified** | `external_service_demo` run verified (`PENDING_APPROVAL` -> `committed: True`); `AppTest` smoke check executed |

---

## 6. Deployment & Packaging Hygiene (`DEP-01` – `DEP-08`)

| ID Range | Item | Status | Notes |
| :--- | :--- | :--- | :--- |
| **DEP-01..DEP-05** | `requirements.txt`, `pyproject.toml`, `.env.example`, `.gitignore` (ignores `.env`, `*.db*`, `*.sqlite*`), `pip check` | **Verified** | `pip check`: `No broken requirements found.` |
| **DEP-06..DEP-08** | Clean Docker build & `docker compose up` runtime check | **Pending Host Verification** | `Dockerfile` and `docker-compose.yml` present; Windows Docker named pipe is inaccessible from sandbox |
