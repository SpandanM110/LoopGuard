# LoopGuard Executor Contract & Operational Recovery Runbook (`API-08` / `DEP-09`)

## 1. Downstream Executor Contract (`API-08`)

Every tool executor wrapped by `LoopGuardLangGraphRunner` receives pre-validated, pre-authorized, and normalized arguments.

### Signature
```python
def tool_executor(
    tool_name: str,
    args: dict[str, Any],
    *,
    idempotency_key: str | None = None,
    fencing_token: int | None = None,
) -> dict[str, Any]:
    ...
```
`LoopGuardLangGraphRunner` inspects the executor signature and injects `idempotency_key` and `fencing_token` whenever the callable accepts them (or `**kwargs`).

### Required Guarantees & Payload Shape
- **Argument Normalization**: In `production_mode=True`, every approved tool must declare a schema in `tool_arg_schemas` (dict schema or Pydantic `BaseModel`). Normalized arguments (including coerced types and defaults) are forwarded to `tool_executor`.
- **Canonical Resource Fencing (`fencing_token`)**: For shared resources (`target_id`, `target`, `account_id`, `record_id`, `item_id`, `resource_id`, or `global` fallback), downstream state-changing services must atomically reject requests where `fencing_token <= highest_generation` inside the same database transaction as the mutation.
- **Internal Service Authentication (`X-Service-Token`)**: Remote tool services (`examples/billing_http_service.py`) must remain private inside the service network (`docker-compose.yml` exposes no public billing port; `docker-compose.dev.yml` restricts optional local dev forwarding to `127.0.0.1:8001:8001`) and enforce constant-time `X-Service-Token` verification (`LOOPGUARD_BILLING_SERVICE_TOKEN` >= 16 bytes) on all mutating/query routes (`/tools/execute`, `/refunds/{resource_id}`).
- **Request-Bound Idempotency (`idempotency_key`)**: Downstream services should persist a canonical request fingerprint `(tool_name, resource_id, normalized_args)` alongside `idempotency_key`. Reuse with identical parameters returns deduplicated success; reuse with different parameters returns an explicit conflict error (`idempotency_conflict`).
- **Return Contract**:
  - `observation`: JSON-serializable tool output dictionary.
  - `error` (optional `str`): error message if the call failed.
  - `risk_level` (optional): merged monotonically via `SafetyController.max_risk(pre_risk, returned_risk)`.
  - `task_completed` (`bool`), `state_changed` (`bool`), `uncertain` (`bool`).
- **Exception / Uncertain (`IN_DOUBT`) Semantics**: Raising an unhandled exception after dispatch transitions the idempotency fingerprint to `IN_DOUBT` and halts blind retries until `SQLiteIdempotencyStore.reconcile(fingerprint, succeeded=...)` resolves whether the external side effect committed.

### Custom `ProgressEvaluator` Contract
Integrators may pass any custom `ProgressEvaluator` implementation (see `BillingProgressEvaluator` in `examples/independent_agent.py`) returning `ProgressEvidence(new_records_count, new_information_detected, state_changed, goal_completed, semantically_equivalent_to_previous, uncertainty, progress_delta, rationale)` without relying on simulator `progress_delta` fields.

---

## 2. Production & Approval Configuration Contract (`LG-10`)
When `production_mode=True`:
1. `strict_tool_authorization=True` and non-empty `approved_tools` are mandatory.
2. `tool_arg_schemas` must cover every tool in `approved_tools`.
3. `durable_db_path`, `authorized_operators`, `operator_token_verifier`, and `use_human_interrupt=True` are mandatory.
4. `approval_ttl_seconds` is mandatory (`require_approval_expiry=True` by default); missing, stripped, or malformed timestamps fail closed with `0` tool executions and `0` fencing generations. Optional non-expiring approvals require `production_mode=False`, `approval_ttl_seconds=None`, and explicit `require_approval_expiry=False`.

---

## 3. Operational Recovery Runbook (`DEP-09`)

1. **Missing `approval_hmac_secret` After Restart (`LG-03`)**:
   - Misconfigured resume attempts fail closed (`approval_rejected_missing_hmac_secret`) while preserving the `PENDING_APPROVAL` SQLite session cleanly (`0` fencing allocated). Restore `LOOPGUARD_APPROVAL_HMAC_SECRET` (same >=16-byte secret used at creation) and re-submit the operator resume request.
2. **Abandoned / Crashed Worker Lease (`LG-13` / `LG-14`)**:
   - If a worker dies mid-resume while status is `RESUMING`, wait for `lease_expires_at` (default 30s) before another worker reclaims the session with a strictly higher `fencing_generation`.
3. **`IN_DOUBT` Downstream State (`SEC-09`)**:
   - Inspect downstream service ledger / `refunds` / `executed_ops` using the logged `idempotency_key` before calling `SQLiteIdempotencyStore.reconcile(fingerprint, succeeded=True|False)`.
4. **Emergency Kill Switch (`LG-16`)**:
   - Activate immediately via `runner.activate_kill_switch(reason, actor, scope="global" | "task:<id>")` or `POST /api/v1/kill-switch`; all execution, retry, switch, replan, and pending approval resumes halt fail-closed until cleared via `DELETE /api/v1/kill-switch`.
5. **SQLite Backup & Restore**:
   - Use SQLite online backup (`sqlite3 runtime.db ".backup runtime_backup.db"`) so WAL frames are checkpointed cleanly alongside `*.db` files (never copy live `.db` without `-wal`/`-shm` or backup API).
