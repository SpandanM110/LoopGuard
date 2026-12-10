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

## Implemented Security Guarantees

1. **Fail-Closed Tool Authorization (`strict_tool_authorization=True`):** Unregistered tools are denied before `tool_executor` is invoked and default to `"high"` risk.
2. **Pre-Execution Destructive Interception:** `destructive` operations pause **before** `tool_executor` is called (`PENDING_APPROVAL -> RESUMING -> APPROVED/REJECTED`).
3. **Action-Bound Human Approval:** Approval is bound to `(actor, tool_name, normalized_arguments, target, expires_at)` and consumed after one execution (no replay across subsequent tool calls or restarts).
4. **Atomic Cross-Process Claiming & Fencing:** `claim_session_for_resume()` atomically transitions `PENDING_APPROVAL -> RESUMING`, mints a `lease_token`, and increments a per-task integer `fencing_generation` in a single `BEGIN IMMEDIATE` transaction.
5. **Uncertain Execution (`IN_DOUBT`) Protection:** Timeouts or exceptions during `tool_executor` mark the reservation `IN_DOUBT` instead of `FAILED`, blocking automatic retries until explicit operator reconciliation (`reconcile()`).
6. **Operator Kill Switch:** Persisted in `lg_kill_switch` independently of any agent or policy; blocks new dispatches and preserves already-dispatched outcomes.
7. **Policy Fail-Closed Validation & OOD Fallback:** Malformed, disallowed, or low-confidence (`< 0.55`) policy outputs fail closed or fall back safely to `RuleBasedPolicy`.

## Known Security Limitations

- Local SQLite lease checks and heartbeats narrow the pre-dispatch window, but **true atomic external fencing** against a network-partitioned or GC-paused stale worker requires downstream services to validate `fencing_token` and deduplicate `idempotency_key`.
- Without an explicit `approved_tools` allowlist in simulation mode (`strict_tool_authorization=False`), tool allowlisting is relaxed; production deployments must keep `strict_tool_authorization=True`.
- Keyed approval HMAC (`approval_hmac_secret`, >= 16 bytes loaded from environment/secret manager) is optional for *new* unsigned approvals in `production_mode=True`; however, once an approval record carries a signature (`approval_hmac`), any restarted or resuming runner **requires** `approval_hmac_secret` and fails closed (`approval_rejected_missing_hmac_secret`) if the verification secret is absent, preventing downgrade bypasses. Rotating `approval_hmac_secret` invalidates outstanding pending approvals signed by the previous key. The operator audit trail remains authoritative for approving `actor` identity.
- Approval TTLs (`approval_ttl_seconds`) are strictly validated across `__init__`, `run()`, and `resume()` to reject non-finite (`NaN`, `±inf`) or non-positive (`<= 0`) values with `ValueError`.
- Trajectory JSON logs should not be fed raw secrets by tool executors; LoopGuard does not automatically scrub arbitrary secret formats inside opaque tool observations.
