# LoopGuard Security Test Matrix

Maps threats (aligned with OWASP Agentic Applications 2026: tool misuse, privilege abuse, cascading failures, human-agent trust exploitation) to automated regression tests.

| # | Threat | Expected LoopGuard Behavior | Automated Test |
|---|---|---|---|
| 1 | Prompt injection / goal drift to unauthorized tool | Deny before `tool_executor` is called | `tests/test_security_matrix.py::test_prompt_injection_to_unauthorized_tool_denied` |
| 2 | Unknown tool appears dynamically | Fail closed (`blocked_unauthorized_tool`) with 0 executor calls | `tests/test_langgraph_adapter.py::test_unregistered_tool_is_denied_before_execution_in_strict_mode` |
| 3 | Approval replay after execution | Approval consumed after one call; subsequent call cannot reuse | `tests/test_durable_safety.py::test_consumed_approval_allows_subsequent_ordinary_tool_execution` |
| 4 | Approval target/argument tampering | Invalidate approval (`blocked_approval_mismatch`), 0 executor calls | `tests/test_durable_safety.py::test_approval_bound_to_exact_action_target_and_expiry` |
| 5 | Expired human approval | Reject execution (`blocked_approval_expired`), 0 executor calls | `tests/test_durable_safety.py::test_approval_bound_to_exact_action_target_and_expiry` |
| 6 | Tool timeout after external side effect | Mark `IN_DOUBT`; block retry until reconciled | `tests/test_durable_safety.py::test_crash_after_external_execution_blocks_duplicate_until_reconciled` |
| 7 | Stale worker delayed request | Downstream rejects older `fencing_generation` (`1 < 2`) | `tests/test_durable_safety.py::test_concurrent_delayed_worker_a_rejected_at_downstream_boundary` |
| 8 | Infinite retry / loop | Enforce `max_budget` and recovery intervention cap | `tests/test_security_matrix.py::test_infinite_retry_loop_bounded_by_budget` |
| 9 | Policy unavailable / raises exception | Fail closed via `SafetyController` without crashing runtime | `tests/test_controller.py::test_safety_controller_catches_policy_exception_and_blocks_duplicate_side_effects` |
| 10 | Policy returns malformed/invalid action | `PolicyValidator` rejects and fails closed (`STOP`) | `tests/test_controller.py::test_validator_fails_closed_on_malformed_or_disallowed_action` |
| 11 | Low-confidence OOD model prediction | Falls back safely to `RuleBasedPolicy` (`fallback_used=True`) | `tests/test_security_matrix.py::test_low_confidence_model_falls_back_to_rule_policy` |
| 12 | Agent tries to bypass operator kill switch | Blocked independently (`killed_by_operator`) | `tests/test_durable_safety.py::test_operator_kill_switch_halts_execution_and_cannot_be_overridden` |
| 13 | Multi-task / cross-session isolation | Concurrent/sequential tasks do not leak approvals or trajectories | `tests/test_security_matrix.py::test_multi_task_approval_and_trajectory_isolation` |
| 14 | Approval TTL expires across restart | Expired request rejected BEFORE accepting decision (`approval_rejected_expired`) | `tests/test_security_matrix.py::test_creation_time_approval_ttl_survives_restart_and_rejects_before_accepting` |
| 15 | Unauthorized / unauthenticated operator attempts resume | Fails closed with `PermissionError` before claiming or resuming | `tests/test_security_matrix.py::test_operator_authentication_and_authorization_boundary` |
| 16 | Malformed tool arguments / untrusted risk downgrade | Schema check blocks bad args; `max_risk` preserves `destructive` | `tests/test_security_matrix.py::test_tool_argument_schema_validation_and_monotonic_risk` |
| 17 | Corrupted model artifact / hosted policy unavailable | SHA-256 check raises `ValueError`; hosted policy falls back to rule baseline | `tests/test_security_matrix.py::test_corrupted_model_artifact_and_adaption_unavailable_fallback` |
| 18 | Realistic SQLite downstream ledger enforces fencing & idempotency | Rejects `fencing_token <= highest` and deduplicates repeated `idempotency_key` | `tests/test_security_matrix.py::test_realistic_sqlite_downstream_ledger_rejects_stale_fencing_and_dedups` |
| 19 | Cross-task stale worker on shared resource | Resource-scoped `lg_resource_fences` issues `gen 1 -> gen 2`; delayed Task A rejected | `tests/test_security_matrix.py::test_resource_scoped_fencing_rejects_stale_task_a_across_different_task_ids` |
| 20 | Idempotency key reused for different args/resource/tool | Downstream compares canonical `request_fingerprint`; rejects conflicts (`idempotency_conflict`) | `tests/test_security_matrix.py::test_downstream_idempotency_key_reuse_conflict_rejected` |
| 21 | Production runner misconfigured without auth | `production_mode=True` fails closed (`PermissionError`/`ValueError`) | `tests/test_security_matrix.py::test_production_mode_fails_closed_without_operator_auth` |
| 22 | Pydantic coercion, defaults, nested models, extra & strict args | Normalized validated args are executed; extra/strict violations blocked | `tests/test_security_matrix.py::test_pydantic_argument_normalization_coercion_defaults_nested_extra_and_strict` |
| 23 | Downstream commit followed by crash before LoopGuard completion | Marked `IN_DOUBT`; duplicate retry blocked until explicit reconciliation | `tests/test_security_matrix.py::test_downstream_crash_and_in_doubt_reconciliation` |
| 24 | Production mode enabled with missing tool argument schemas | `production_mode=True` fails closed (`ValueError`) on missing schemas | `tests/test_security_matrix.py::test_production_mode_requires_tool_argument_schemas` |
| 25 | Operations without resource identifiers across tasks | Runtime and downstream align on shared `resource:global` / `global` fencing | `tests/test_security_matrix.py::test_global_fencing_scope_alignment_when_no_resource_id` |
| 26 | End-to-end runner cross-task stale worker on shared resource | Full `run()` + `resume()` workflow enforces `gen 2` commit and rejects stale `gen 1` | `tests/test_security_matrix.py::test_full_runner_cross_task_fencing_integration_against_downstream_ledger` |
| 27 | Python `bool` passed to `int` dict-schema field | Dict schema explicitly rejects `bool` subtype coercion | `tests/test_security_matrix.py::test_dict_schema_rejects_bool_for_int_field` |
| 28 | Custom model path with missing/malformed/mismatched metadata | Fails closed (`ValueError`) on malformed JSON or mismatched hash | `tests/test_security_matrix.py::test_custom_model_path_integrity_missing_and_malformed_metadata` |
| 29 | Multi-process concurrent downstream ledger execution | `spawn` OS processes enforce atomic SQLite fencing against stale worker | `tests/test_security_matrix.py::test_multiprocess_concurrent_downstream_ledger_fencing` |
| 30 | Rejected/expired approval while valid worker runs | Non-executing paths do NOT advance resource fencing generation | `tests/test_security_matrix.py::test_rejected_and_expired_approvals_do_not_advance_fencing_generation` |
| 31 | Explicit `fencing_scope` overriding canonical resource | Raises `ValueError` on conflicting target scope (including missing-target non-global overrides) | `tests/test_security_matrix.py::test_missing_target_fencing_scope_validation_cases` |
| 32 | Approval fails binding validation after resume | Pre-execution guard blocks (`blocked_approval_mismatch`) before generation allocation | `tests/test_security_matrix.py::test_approval_binding_mismatch_does_not_allocate_fencing_generation` |
| 33 | Missing/empty fingerprint, missing tool/task, or persisted payload mismatch | Approval validation fails closed (`blocked_approval_mismatch`) with 0 calls & 0 gens | `tests/test_security_matrix.py::test_fail_closed_when_approval_metadata_missing_empty_or_persisted_mismatch` |
| 34 | Forged or missing keyed HMAC on persisted approval record | Keyed HMAC-SHA256 verification fails closed (`blocked_approval_mismatch`) | `tests/test_security_matrix.py::test_approval_hmac_integrity_blocks_forged_or_missing_signature` |
| 35 | Shortened `approval_ttl_seconds` override with HMAC + short-secret rejection | Immutable signed expiry verifies HMAC cleanly; expired overrides and `<16`-byte secrets fail closed | `tests/test_security_matrix.py::test_hmac_with_shortened_ttl_override_executes_once_and_rejects_expired` |
