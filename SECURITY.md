# LoopGuard Security Model

## Threat Model & Trust Boundaries

LoopGuard sits between an untrusted or fallible **Agent / LLM Policy** and **Tool Executors** that may perform side-effecting or destructive operations.

| Boundary | Trusted | Untrusted / Fallible |
|---|---|---|
| Tool authorization | `SafetyConfig`, `approved_tools` allowlist, `tool_risk_levels` registry | Agent tool selections & arguments |
| Human approval | Operator `resume()` decision, `SQLiteCheckpointSaver` durable state | Agent state mutations, replay attempts |
| Recovery policy | `PolicyValidator`, `SafetyController` | Learned model outputs, LLM/Adaption responses |
| Execution & fencing | `SQLiteIdempotencyStore` (`BEGIN IMMEDIATE`), monotonic `fencing_generation`, downstream services | Stale workers, network timeouts, process crashes |
| Emergency stop | Operator kill switch (`lg_kill_switch`) | Agent/policy attempts to continue or override |

| Protected HTTP API | Authenticated `/api/v1/*` (`X-Operator-Id`/`X-Operator-Token`, readiness `503` when misconfigured), `LOOPGUARD_DISABLE_LEGACY_DEMO=1` | Public/legacy `/run`, `/scenarios`, `/benchmark` demo routes |
| Billing HTTP service | Internal Docker service (`billing:8001`, no host port in `docker-compose.yml`), `X-Service-Token` (`LOOPGUARD_BILLING_SERVICE_TOKEN`, `hmac.compare_digest()`) on `/tools/execute` & `/refunds/{resource_id}` | Direct host access or unauthenticated downstream calls |

## Implemented Security Guarantees

1. **Fail-Closed Tool Authorization (`strict_tool_authorization=True`):** Unregistered tools are denied before `tool_executor` is invoked and default to `"high"` risk.
2. **Pre-Execution Destructive Interception & Mandatory TTL (`LG-10`):** `destructive` operations pause **before** `tool_executor` is called (`PENDING_APPROVAL -> RESUMING -> APPROVED/REJECTED`). In `production_mode=True`, `require_approval_expiry=True` requires finite positive `approval_ttl_seconds` and rejects missing or corrupted persisted timestamps fail closed (`parse_persisted_expiry`).
3. **Action-Bound Human Approval & Keyed HMAC:** Approval is bound to `(request_id, task_id, tool_name, normalized_arguments, target, expires_at)` with optional HMAC-SHA256 verification and is consumed after one execution (no replay across subsequent tool calls or restarts). Misconfigured restarts lacking `approval_hmac_secret` fail closed (`approval_rejected_missing_hmac_secret`) while preserving `PENDING_APPROVAL` durably (`release_session_claim`).
4. **Atomic Cross-Process Claiming & Resource-Scoped Fencing (`LG-09`, `LG-12`, `LG-14`):** `claim_session_for_resume()` atomically transitions `PENDING_APPROVAL -> RESUMING` under a bounded `lease_token` and validates persisted `lease_expires_at` via `parse_persisted_expiry()` (avoiding SQLite `TEXT >= REAL` coercion); resource-scoped monotonic `fencing_generation` is allocated via `allocate_fencing_generation()` **only after** approval binding and idempotency reservation pass.
5. **Uncertain Execution (`IN_DOUBT`) Protection:** Timeouts, connection failures, or exceptions during `tool_executor` mark the reservation `IN_DOUBT` instead of `FAILED`, blocking automatic retries until explicit operator reconciliation (`reconcile()` / `POST /api/v1/reconcile`).
6. **Operator Kill Switch:** Persisted in `lg_kill_switch` independently of any agent or policy; halts new dispatches, loop-recovery retries, tool switches, replans, and pending approval resumes while keeping `IN_DOUBT` reconciliation unambiguous.
7. **Policy Fail-Closed Validation & OOD Fallback:** Malformed, disallowed, or low-confidence (`< 0.55`) policy outputs fail closed or fall back safely to `RuleBasedPolicy`. Model artifact SHA-256 verification resolves model-specific metadata (`<stem>_metadata.json` / `artifact_path`).
8. **Service-to-Service Billing Boundary (`NEW-09`) & Atomic Transactional Audit (`LG-17`):** Production `docker-compose.yml` keeps the independent billing HTTP service internal-only (host port binding `127.0.0.1:8001:8001` lives only in opt-in `docker-compose.dev.yml`), while `/tools/execute` and `/refunds/{resource_id}` require `X-Service-Token` validated via `hmac.compare_digest()` against `LOOPGUARD_BILLING_SERVICE_TOKEN` (>= 16 non-placeholder bytes). Durable `SQLiteCheckpointSaver` state mutations (`save_session`, `allocate_fencing_generation`, `claim_session_for_resume`, `activate_kill_switch`, `deactivate_kill_switch`, `release_session_claim`, `delete_session`) write corresponding `lg_audit_log` entries inside the same `BEGIN IMMEDIATE` transaction, and `redact_audit_payload()` scrubs both sensitive keys (`secret`, `password`, `operator_token`, `service_token`, `x-service-token`, `approval_hmac_secret`, `api_key`, `authorization`, `credential`, `lease_token`, `private_key`, `bearer`) and embedded free-text patterns (`Authorization: ...`, `Bearer ...`, `pt_live_...`, `sk-...`, `AIza...`, basic-auth URL credentials, inline `token=`/`secret=`/`password=`/`api_key=` values) while keeping numeric `fencing_token=<N>` visible.

## Known Security & Deployment Limitations

- Local SQLite lease checks and heartbeats narrow the pre-dispatch window, but **true atomic external fencing** against a network-partitioned or GC-paused stale worker requires downstream services (such as [`examples/billing_http_service.py`](examples/billing_http_service.py) / [`DownstreamLedgerService`](examples/external_service_demo.py)) to atomically validate `fencing_token` and request-bound `idempotency_key` inside the side-effect transaction.
- Legacy routes (`/run`, `/scenarios`, `/benchmark`) are unauthenticated demonstration routes when `LOOPGUARD_DISABLE_LEGACY_DEMO=0`; production deployments must set `LOOPGUARD_DISABLE_LEGACY_DEMO=1` (enabled in `docker-compose.yml`) and supply non-placeholder `.env` secrets (`LOOPGUARD_STRICT_STARTUP=1`).
- Keyed approval HMAC (`approval_hmac_secret`, >= 16 bytes loaded from environment/secret manager) is optional for *new* unsigned approvals in `production_mode=True`; however, once an approval record carries a signature (`approval_hmac`), any restarted or resuming runner **requires** `approval_hmac_secret` and fails closed. Rotating `approval_hmac_secret` invalidates outstanding pending approvals signed by the previous key.
- Wall-clock `time.time()` is used for persisted approval and lease expiry checks (`SEC-20`); large host NTP backward clock shifts extend wall-clock validity up to any bounded resume deadline override (`min(created_exp, override_exp)`).
- Trajectory JSON logs should not be fed raw secrets by tool executors; LoopGuard does not automatically scrub arbitrary secret formats inside opaque tool observations.
