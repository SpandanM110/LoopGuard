# LoopGuard Architecture

LoopGuard is an adaptive runtime recovery layer for tool-using AI agents built on **LangGraph**. It separates **policy recommendation** from **deterministic safety enforcement** so that learned recovery policies can improve task completion without compromising execution safety.

## System Flow

```mermaid
flowchart TD
    U["User Task"] --> A["LangGraph Agent Node"]
    A --> T["Tool Execution Node"]
    T --> M["Trajectory Monitor"]
    M --> F["Progress Feature Extractor"]
    F --> P["Recovery Policy (Rule / Learned)"]
    P --> V["PolicyValidator (Fail-Closed)"]
    V --> C["SafetyController"]

    C -->|"CONTINUE"| A
    C -->|"RETRY_MODIFIED"| R["Modified Retry Node"]
    C -->|"SWITCH_TOOL"| W["Switch Tool Node"]
    C -->|"REPLAN"| RP["Replan Node"]
    C -->|"ASK_HUMAN"| H["Human Approval (interrupt)"]
    C -->|"STOP"| X["Safe Termination"]

    R --> A
    W --> A
    RP --> A
    H --> A
```

## Architecture Layers

1. **LangGraph Adapter (`loopguard/adapters/langgraph_adapter.py`)**
   - Defines typed `AgentState` with `operator.add` reducers for `messages` and `trajectory`.
   - Compiles an explicit `StateGraph` with `MemorySaver` (in-memory dev/sim) or `SQLiteCheckpointSaver` (durable HITL / `production_mode=True`) checkpointing and conditional routing across all six recovery actions.
   - Enforces pre-execution authorization, argument schema normalization, keyed HMAC-SHA256 approval binding, creation-time approval TTL (`require_approval_expiry`), `IN_DOUBT` uncertain-outcome protection, and operator kill switches before `tool_executor` dispatch.
2. **Trajectory Monitor (`loopguard/monitoring/trajectory.py`, `progress.py`)**
   - Records ordered `ToolEvent`s with deterministic SHA-256 observation hashes, errors, timestamps, and progress deltas.
   - Persists trajectories to JSONL for deterministic replay and auditability.
3. **Progress Feature Extractor (`loopguard/features/extractor.py`)**
   - Computes task-aware repetition, argument/observation similarity, progress trend, consecutive errors, steps since progress, and remaining budget.
   - Never consumes scenario labels or split metadata.
4. **Recovery Policy (`loopguard/policy/`)**
   - `RecoveryPolicy` interface implemented by `RuleBasedPolicy` (`rule_policy.py`) and `LearnedModelPolicy` (`model_policy.py`).
5. **Safety Controller (`loopguard/controller/validator.py`, `recovery.py`)**
   - `PolicyValidator` enforces fail-closed validation, execution/intervention budgets, retry caps, tool allowlists, destructive-action human approval, and minimum confidence thresholds (`0.80`).
   - `SafetyController` wraps inference in exception handling, enforces side-effect idempotency, and logs every decision.
6. **Outcome Evaluator & Benchmark (`loopguard/evaluation/`)**
   - Measures Task Completion Rate (TCR), Recovery Success Rate (RSR), False Intervention Rate (FIR), and Wasted Call Reduction (WCR).

## Resource Identity & Fencing Integration Contract

Downstream integrations requiring distributed stale-worker rejection and idempotent execution must align on two contracts shared with [`SQLiteCheckpointSaver`](loopguard/adapters/durable_checkpoint.py) and [`DownstreamLedgerService`](examples/external_service_demo.py):

1. **Canonical Resource Scope:** Both LoopGuard (`SQLiteCheckpointSaver.canonical_fencing_scope`) and downstream receivers resolve target identity from `target_id`, `target`, `account_id`, `record_id`, `item_id`, or `resource_id`, yielding `resource:<id>` (or the shared `resource:global` scope when no target identifier is present). Explicit or persisted `fencing_scope` values are always validated against the canonical target scope (including requiring `resource:global` when no target is set), and execution fencing generations are allocated **only** after pre-execution authorization, schema normalization, exact approval-binding validation, and idempotency reservation all succeed (never on rejected, expired, or mismatched approvals). Integrations must pass a stable resource identifier for operations that share mutable state.
2. **Atomic Generation & Fingerprint Enforcement:**
   - Downstream tools accepting `fencing_token: int` must atomically reject `fencing_token <= highest_generation` for the same resource scope inside their commit transaction.
   - Downstream tools accepting `idempotency_key: str` must bind the key to a canonical `(tool, resource_id, normalized_args)` fingerprint, deduplicating identical retries while rejecting conflicting reuse.
3. **Production Mode Defaults & HTTP API Boundary (`app/main.py`):**
   - `LoopGuardLangGraphRunner(..., production_mode=True)` fails closed unless `strict_tool_authorization=True`, non-empty `approved_tools`, `require_tool_arg_schemas=True` with schemas for every approved tool, `use_human_interrupt=True`, `durable_db_path`, `authorized_operators`, `operator_token_verifier`, and finite positive `approval_ttl_seconds` (when `require_approval_expiry=True`) are all configured.
   - Protected `/api/v1/*` HTTP endpoints enforce `X-Operator-Id` / `X-Operator-Token` authentication, expose readiness (`/api/v1/health/ready`, HTTP `503` when credentials, model, or SQLite DB are unavailable) separately from liveness (`/health`, `/api/v1/health/live`), and isolate legacy simulator demo routes behind `LOOPGUARD_DISABLE_LEGACY_DEMO=1`. See [`EXECUTOR_CONTRACT.md`](EXECUTOR_CONTRACT.md) for external HTTP/Python integration contracts.
