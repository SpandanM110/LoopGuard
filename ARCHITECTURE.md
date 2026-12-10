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
   - Compiles an explicit `StateGraph` with `MemorySaver` checkpointing and conditional routing across all six recovery actions.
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
