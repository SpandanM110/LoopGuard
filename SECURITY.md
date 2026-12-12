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
| Protected HTTP API | Authenticated `/api/v1/*` (`X-Operator-Id`/`X-Operator-Token`, `LOOPGUARD_STRICT_STARTUP=1`), `LOOPGUARD_DISABLE_LEGACY_DEMO=1` | Public/legacy `/run`, `/scenarios`, `/benchmark` demo routes |
| Billing HTTP service | Internal Docker/VPC service (`billing:8001`, no host port in `docker-compose.yml`), `X-Service-Token` (`LOOPGUARD_BILLING_SERVICE_TOKEN`, `hmac.compare_digest()`) | Direct host access or unauthenticated downstream calls |
| Demo Dashboard UI | Sandbox simulator / isolated temp HITL demo DB (`127.0.0.1:8501` loopback or headless excluded via `docker-compose.prod.yml`) | Public internet exposure without authenticated TLS proxy |
| Hosted inference (`AdaptionLLMPolicy`) | Allowlisted `prepare_hosted_policy_payload()` sanitizer + `LOOPGUARD_ALLOW_HOSTED_POLICY=false` default | Unsanitized raw observations/trajectories, external retention if opted in |

## Implemented Security Guarantees

1. **Fail-Closed Tool Authorization (`strict_tool_authorization=True`):** Unregistered tools are denied before `tool_executor` is invoked and default to `"high"` risk.
2. **Pre-Execution Destructive Interception & Mandatory TTL (`LG-10`):** `destructive` operations pause **before** `tool_executor` is called (`PENDING_APPROVAL -> RESUMING -> APPROVED/REJECTED`). In `production_mode=True`, `require_approval_expiry=True` requires finite positive `approval_ttl_seconds` and rejects missing or corrupted persisted timestamps fail closed (`parse_persisted_expiry`).
3. **Action-Bound Human Approval & Keyed HMAC:** Approval is bound to `(request_id, task_id, tool_name, normalized_arguments, target, expires_at)` with optional HMAC-SHA256 verification and is consumed after one execution (no replay across subsequent tool calls or restarts). Misconfigured restarts lacking `approval_hmac_secret` fail closed (`approval_rejected_missing_hmac_secret`) while preserving `PENDING_APPROVAL` durably (`release_session_claim`).
4. **Atomic Cross-Process Claiming & Resource-Scoped Fencing (`LG-09`, `LG-12`, `LG-14`):** `claim_session_for_resume()` atomically transitions `PENDING_APPROVAL -> RESUMING` under a bounded `lease_token` and validates persisted `lease_expires_at` via `parse_persisted_expiry()` (avoiding SQLite `TEXT >= REAL` coercion); resource-scoped monotonic `fencing_generation` is allocated via `allocate_fencing_generation()` **only after** approval binding and idempotency reservation pass.
5. **Uncertain Execution (`IN_DOUBT`) Protection:** Timeouts, connection failures, or exceptions during `tool_executor` mark the reservation `IN_DOUBT` instead of `FAILED`, blocking automatic retries until explicit operator reconciliation (`reconcile()` / `POST /api/v1/reconcile`).
6. **Operator Kill Switch:** Persisted in `lg_kill_switch` independently of any agent or policy; halts new dispatches, loop-recovery retries, tool switches, replans, and pending approval resumes while keeping `IN_DOUBT` reconciliation unambiguous.
7. **Policy Fail-Closed Validation & OOD Fallback:** Malformed, disallowed, or low-confidence (`< 0.55`) policy outputs fail closed or fall back safely to `RuleBasedPolicy`. Model artifact SHA-256 verification resolves model-specific metadata (`<stem>_metadata.json` / `artifact_path`).
8. **Service-to-Service Billing Boundary (`NEW-09`) & Atomic Transactional Audit (`LG-17`):** Production [`docker-compose.yml`](docker-compose.yml) keeps `billing` internal-only (host port binding `127.0.0.1:8001:8001` lives only in opt-in [`docker-compose.dev.yml`](docker-compose.dev.yml)), while `/tools/execute` and `/refunds/{resource_id}` enforce `hmac.compare_digest()` against `LOOPGUARD_BILLING_SERVICE_TOKEN` (>= 16 non-placeholder bytes). State mutations write corresponding `lg_audit_log` entries inside the same `BEGIN IMMEDIATE` transaction, and `redact_audit_payload()` scrubs sensitive keys and embedded free-text patterns while keeping numeric `fencing_token=<N>` visible.
9. **Dashboard Surface Isolation (`LG-25`):** The Streamlit dashboard (`app/dashboard.py`) is an **unauthenticated demonstration UI** bound strictly to `127.0.0.1:8501:8501` in `docker-compose.yml` with zero shared access to `/app/data`, `/app/billing_data`, or `.env` runtime credentials. Headless production deployments should add [`docker-compose.prod.yml`](docker-compose.prod.yml) (`profiles: ["demo"]`) or place Streamlit behind an authenticated TLS reverse proxy. It cannot bypass `/api/v1/*` operator auth.
10. **Hosted Inference Privacy Boundary (`LG-26`):** `AdaptionLLMPolicy` is disabled by default (`LOOPGUARD_ALLOW_HOSTED_POLICY=false`) even when `ADAPTION_API_KEY` is present. When explicitly opted in (`LOOPGUARD_ALLOW_HOSTED_POLICY=true` or `allow_hosted_inference=True`), `prepare_hosted_policy_payload()` transmits only allowlisted fields (`task`, scrubbed `recent_steps` without raw `observation` payloads, bounded `features`, `available_actions`) after stripping/redacting sensitive keys (`token`, `secret`, `password`, `api_key`, `cookie`, `credential`, `authorization`, `private_key`, etc.) and free-text patterns (Bearer/JWT/PEM keys/inline secrets/basic-auth URLs). Failures during payload preparation or provider HTTP calls fall back deterministically (`RuleBasedPolicy`) and report only exception type names (`type(exc).__name__`), never raw SDK exception strings containing headers or request payloads.
11. **Development vs. Production Configuration Separation (`LG-27`):** [`.env.example`](.env.example) is explicitly labeled **development-only** (`LOOPGUARD_DISABLE_LEGACY_DEMO=0`, `LOOPGUARD_STRICT_STARTUP=0`). Production deployments must use [`.env.production.example`](.env.production.example) (`LOOPGUARD_DISABLE_LEGACY_DEMO=1`, `LOOPGUARD_STRICT_STARTUP=1`, `LOOPGUARD_ALLOW_HOSTED_POLICY=false`) with generated random secrets; both `app/main.py` and `examples/billing_http_service.py` fail closed (`503` / startup abort) on missing or placeholder credentials, weak exact strings, or strict startup without `LOOPGUARD_DISABLE_LEGACY_DEMO=1`.

## Production Ingress, TLS & API Abuse Controls (`LG-32`)

LoopGuard does not include an in-process HTTP rate limiter; deploy the FastAPI service behind a trusted reverse proxy / ingress controller (e.g., Nginx, Envoy, Caddy, or cloud ALB) enforcing:

1. **TLS Termination:** Terminate TLS 1.2+ at ingress. Never transmit `X-Operator-Token`, `X-Service-Token`, or approval requests over plaintext HTTP across untrusted networks.
2. **Network Segmentation:** Expose `:8000` only to trusted reverse-proxy / VPC subnets; keep `billing:8001` strictly on the private internal Compose/VPC network; keep `dashboard:8501` loopback-only (`127.0.0.1:8501`) or disabled (`docker-compose.prod.yml`) unless fronted by an authenticated HTTPS proxy.
3. **Ingress Rate Limits & Request-Body Caps:** Enforce per-IP/per-client rate limits at the proxy on auth-sensitive and mutating routes (`/api/v1/tasks/execute`, `/api/v1/approvals/*/resume`, `/api/v1/reconcile`, `/api/v1/kill-switch`), plus tight ingress body-size limits (e.g., `256 KB`).
4. **Minimal Health Surface:** `/health`, `/api/v1/health/live`, and `/api/v1/health/ready` intentionally return minimal readiness booleans without stack traces or secret metadata.

## Known Security & Operational Limitations

- Local SQLite lease checks and heartbeats narrow the pre-dispatch window, but **true atomic external fencing** requires cooperative downstream validation of `fencing_token` + `idempotency_key` + canonical request fingerprint inside the external mutation transaction.
- Enabling `LOOPGUARD_ALLOW_HOSTED_POLICY=true` sends sanitized step summaries to external Adaption infrastructure; operators must review provider data-retention agreements before enabling hosted inference for regulated data.
- Arbitrary third-party tool observations fed into local audit logs must be sanitized by callers; LoopGuard redacts known key names and patterns, not arbitrary unstructured custom formats.
- Wall-clock `time.time()` is used for persisted expiry checks (`SEC-20`), and single-host Docker deployment uses WAL SQLite named volumes (no multi-host active-active failover).
