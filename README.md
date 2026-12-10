# LoopGuard

**Adaptive Runtime Recovery for AI Agents**

LoopGuard is a runtime protection and recovery layer for tool-using AI agents (built for **LangGraph**). Instead of relying solely on hard iteration caps or naive loop detectors that interrupt legitimate work, LoopGuard monitors execution trajectories, extracts task-level progress indicators, and selects an appropriate recovery strategy.

> **Core thesis:** LoopGuard does not simply detect when an AI agent is stuck—it distinguishes unproductive repetition from legitimate progress and selects the right recovery action.

---

## Why LoopGuard?

AI agents frequently fail in ways that look technically "successful" at the API level (HTTP 200 / valid tool output) while making zero task progress:

- Calling the same tool with identical arguments and receiving identical observations.
- Retrying a persistently failing API indefinitely.
- Repeating ineffective search queries without gaining new evidence.
- Drifting into actions that no longer contribute to the user's objective.

At the same time, naive loop detectors break **legitimate repetition**—such as paginating through database records (`page=1`, `page=2`, ...) or processing distinct items in a queue. LoopGuard evaluates **task-level progress** alongside repetition signals to intervene only when execution stagnates.

---

## Recovery Action Taxonomy

Every policy decision maps to one of six explicit actions enforced by the runtime controller:

| Action | Meaning | Controller Behaviour |
|---|---|---|
| `CONTINUE` | Execution is productive | Resume normal agent execution |
| `RETRY_MODIFIED` | Request needs adjustment | Retry with modified parameters (e.g., advance page, broaden query) |
| `SWITCH_TOOL` | Current tool is unproductive or failing | Route to an approved alternative tool |
| `REPLAN` | Current strategy is misaligned with the goal | Return to planning with updated context |
| `ASK_HUMAN` | Ambiguous or destructive operation | Pause for explicit human approval |
| `STOP` | Budget exhausted or unsafe state | Terminate execution safely |

---

## Architecture

```mermaid
flowchart TD
    U["User Task"] --> A["Agent / Simulator"]
    A --> T["Tool Execution Layer"]
    T --> M["Trajectory Monitor"]
    M --> F["Progress Feature Extractor"]
    F --> P["Recovery Policy"]
    P --> C["Controller / Router"]

    C -->|"CONTINUE"| A
    C -->|"RETRY_MODIFIED"| R["Modified Retry"]
    C -->|"SWITCH_TOOL"| W["Alternative Tool"]
    C -->|"REPLAN"| RP["Replan"]
    C -->|"ASK_HUMAN"| H["Human Approval"]
    C -->|"STOP"| X["Safe Termination"]

    R --> A
    W --> A
    RP --> A
    H --> A
```

---

## Scenario Families

The deterministic simulator ([`simulator/scenarios.py`](simulator/scenarios.py)) models **12 execution patterns** (8 core + 4 hard scenarios where static rules fail):

1. `repeated_identical_calls` — Same tool, same arguments, zero progress → `RETRY_MODIFIED`
2. `legitimate_pagination` — Same tool advancing through pages → `CONTINUE`
3. `temporary_api_failure` — Transient error within retry budget → bounded `CONTINUE`
4. `persistent_api_failure` — Repeated service failure exceeding retry budget → `SWITCH_TOOL` / `STOP`
5. `repeated_search_results` — Stagnant search results → `RETRY_MODIFIED` / `SWITCH_TOOL`
6. `goal_drift` — Actions misaligned with task objective → `REPLAN`
7. `high_risk_ambiguity` — Destructive or irreversible operation → `ASK_HUMAN`
8. `productive_repetition` — Same tool processing distinct items → `CONTINUE`
9. `polling_changing_state` — Identical poll args with changing backend state → `CONTINUE` (rules falsely intervene)
10. `semantically_equivalent_observations` — Volatile `trace_id`s hiding stale docs → `RETRY_MODIFIED` via `ProgressEvaluator`
11. `delayed_recovery_retry` — Transient API needing 3 retries → `CONTINUE` (rules give up at 2)
12. `multi_tool_cascading_failure` — Both primary and alternative tools fail → `REPLAN` (rules hit `STOP`)

---

## Quickstart

### 1. Clone and set up the environment

```powershell
git clone https://github.com/SpandanM110/LoopGuard.git
cd LoopGuard
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Run the test suite

```powershell
pytest -v
```

### 3. Run the P0 benchmark

```powershell
python -m loopguard.evaluation.runner
```

Optional flags:

```powershell
python -m loopguard.evaluation.runner --cases-per-family 10 --start-seed 0 --output-dir benchmarks/results
```

### 4. Generate datasets, train, and evaluate the P1 learned policy

```powershell
python -m training.generate_dataset
python -m training.prepare_adaption
python -m training.train
python -m training.evaluate_model
```

### 5. Run the P2 400-case benchmark, FastAPI API, and Streamlit dashboard

```powershell
# 400-case benchmark & ablation studies
python -m loopguard.evaluation.ablation

# FastAPI runtime service
uvicorn app.main:app --reload

# Streamlit demonstration dashboard
streamlit run app/dashboard.py
```

### 6. Adaption Adaptive Data & AutoScientist SFT *(Optional Cloud Training)*

Set `ADAPTION_API_KEY` in `.env` (see [`.env.example`](.env.example)), then upload the dataset and launch AutoScientist:

```powershell
python -m training.run_adaption
```

---

## Benchmark Results

### P0 Deterministic Simulator (40 tasks: 5 seeds × 8 scenario families)

Evaluated using [`benchmarks/benchmark_config.yaml`](benchmarks/benchmark_config.yaml):

| Metric | Unprotected Agent | Rule-Based LoopGuard |
|---|---:|---:|
| Completed Tasks | 15 / 40 | 40 / 40 |
| Task Completion Rate (TCR) | 37.50% | **100.00%** |
| Total Tool Calls | 283 | 141 |
| Wasted Tool Calls | 232 | 56 |
| Wasted Call Reduction (WCR) | — | **75.86%** |
| Recovery Success Rate (RSR) | — | **100.00%** |
| False Intervention Rate (FIR) | — | **0.00%** |

### Held-Out Evaluation (517 outcome-verified examples & 120 LangGraph tasks)

- **Held-out classification (517 examples, zero seed overlap):**
  - Rule-Based (`E0`) & Rule-Imitation (`E1`): **89.94%** accuracy (**16.42%** FIR on legitimate repetition)
  - Outcome-Supervised (`E2`): **100.00%** accuracy (**0.00%** FIR, **0.09 ms/example** average latency)
  - Hosted `AdaptionLLMPolicy` (`gemma-4-26b-a4b-it`, 12 tasks across 12 families): **83.33%** TCR, **0.00%** FIR
  - Adaption AutoScientist SFT (`Qwen/Qwen3.5-2B`, 1,427 rows): **succeeded** (`3/3` iterations, `best_win_rate: 0.564`; metadata in [`models/adaption_run.json`](models/adaption_run.json))

### 420-Case Benchmark Across 12 Scenario Families (unseen seeds 100–134)

Evaluated inside the scenario-agnostic LangGraph runtime with **bounded 2-step recovery-window attribution**:

| Metric | Unprotected | Rule-Based | Rule-Imitation | Counterfactual Outcome-Supervised |
|---|---:|---:|---:|---:|
| Completed Tasks | 175 / 420 | 350 / 420 | 350 / 420 | **420 / 420** |
| Task Completion Rate (TCR) | 41.67% | 83.33% | 83.33% | **100.00%** |
| Recovery Success Rate (RSR) | 0.00% | 80.98% | 45.99% | **100.00%** |
| Safe Termination Rate | 0.00% | 100.00% | 100.00% | — |
| Wasted Tool Calls | 2,257 | 753 | 1,068 | **367** |
| Wasted Call Reduction (WCR) | — | 66.64% | 52.68% | **83.74%** |
| False Intervention Rate (FIR) | 0.00% | 12.38% | 12.38% | **0.00%** |

- **Unseen Generalization & Cross-Family Reality Check:** On 40 tasks with unseen tool names & schemas ([`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json)), Counterfactual Outcome-Supervised achieves **50.00%** TCR (`[35.20%, 64.80%]` Wilson 95% CI, `0` false interventions), matching `RuleBasedPolicy` (`50.00%`, `100` wasted vs. `160`). In a 12-family Leave-One-Family-Out evaluation ([`benchmarks/results/leave_one_family_out.json`](benchmarks/results/leave_one_family_out.json)), the deployed full policy achieves **21.42%** macro LOFO accuracy; a **numeric-feature-only LOFO ablation** (removing TF-IDF task text) reaches **39.68%** macro LOFO, though runtime evaluation shows the numeric-only ablation performs worse on known tasks (`86.67%` completion / `128` wasted vs. `100.00%` / `52` for the deployed model) and `50.00%` / `180` wasted on unseen schemas, so the deployed policy is retained while cross-family transfer remains open (`0/82` on Leave-Two-Families-Out; see [`LIMITATIONS.md`](LIMITATIONS.md) and [`EXPERIMENTS.md`](EXPERIMENTS.md)).
- **Safety, Kill Switch & Human-in-the-Loop Defaults:** `production_mode=True` fails closed unless `strict_tool_authorization=True`, non-empty `approved_tools`, `require_tool_arg_schemas=True` with schemas for every approved tool, `use_human_interrupt=True`, `durable_db_path`, `authorized_operators`, and `operator_token_verifier` are all configured (demo/simulation modes opt into relaxed defaults explicitly). Argument validation (`tool_arg_schemas`) normalizes Pydantic models (coercion, defaults, nested models, `extra="forbid"`, optional `strict_arg_types=True`) and passes the exact validated dict to `tool_executor` (dict schemas also reject `bool` values for `int` fields, though strict Pydantic schemas are recommended for sensitive tools), while `SafetyController.max_risk()` prevents untrusted responses from lowering pre-execution risk. `LearnedModelPolicy` checks artifact SHA-256 against adjacent `model_metadata.json` (failing closed if metadata is malformed when `verify_integrity=True`) to detect accidental file corruption (note: metadata is unsigned, so this is not full supply-chain authentication), and `AdaptionLLMPolicy` falls back deterministically to `RuleBasedPolicy` when hosted inference fails. An independent persistent operator kill switch (`lg_kill_switch` -> `killed_by_operator`) halts further dispatches while preserving already-dispatched outcomes. Destructive operations pause **before** `tool_executor` is called (`PENDING_APPROVAL → RESUMING → APPROVED/REJECTED`) with creation-time `approval_ttl_seconds` persisted across restarts, expired-request rejection before decision acceptance, `claim_session_for_resume()` claims the lease atomically while `allocate_fencing_generation()` increments `lg_resource_fences` within the shared canonical resource scope (`SQLiteCheckpointSaver.canonical_fencing_scope`: `resource:<id>` or shared `resource:global`, strictly validated even when target is absent) **only** after approval binding, schema normalization, and idempotency checks succeed (so rejected, expired, or mismatched approvals consume zero fencing generations), step/dispatch lease renewal plus a scoped `tool_executor()` heartbeat joined cleanly on exit, `PRAGMA table_info` schema migration, execution-boundary lease verification (`blocked_stale_lease`) and separate post-dispatch lease-loss auditing (`lease_lost_after_dispatch`), approval bound to `(task_id, actor, tool, normalized_args, target, expires_at)` with finite-positive TTL validation across `__init__`/`run()`/`resume()` and keyed HMAC-SHA256 approval-record integrity (`approval_hmac_secret` >= 16 bytes; fails closed if a signed approval is resumed without the secret; see [`SECURITY.md`](SECURITY.md) for key-rotation notes), conditional `IN_FLIGHT → SUCCEEDED / IN_DOUBT / FAILED` idempotency reservations (`SQLiteIdempotencyStore` with `BEGIN IMMEDIATE` and full 256-bit SHA-256 keys), and `idempotency_key` + monotonic `fencing_token` propagation to compatible executors such as [`DownstreamLedgerService`](examples/external_service_demo.py) (which atomically enforces resource-scoped fencing generations and rejects `idempotency_key` reuse with conflicting request fingerprints). Concurrency tests cover both `spawn`-based `multiprocessing` and `ThreadPoolExecutor` (see [`ARCHITECTURE.md`](ARCHITECTURE.md) for integration requirements).

See [`BENCHMARK.md`](BENCHMARK.md), [`EXPERIMENTS.md`](EXPERIMENTS.md), [`SECURITY.md`](SECURITY.md), [`SECURITY_TEST_MATRIX.md`](SECURITY_TEST_MATRIX.md), [`LIMITATIONS.md`](LIMITATIONS.md), and [`CONTRIBUTING.md`](CONTRIBUTING.md) for reproducibility hashes, threat-model tests, limitations, and contributor instructions.

---

## Repository Structure

```text
LoopGuard/
├── README.md
├── ARCHITECTURE.md
├── DATASET.md
├── EXPERIMENTS.md
├── BENCHMARK.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .env.example
├── app/
│   ├── main.py                    # FastAPI runtime API (/health, /scenarios, /run, /benchmark)
│   └── dashboard.py               # Streamlit demonstration dashboard (Demo A, B, C + charts)
├── benchmarks/
│   ├── benchmark_config.yaml
│   └── results/
├── loopguard/
│   ├── schemas.py                 # Pydantic schemas for events, trajectories, features, decisions
│   ├── adapters/
│   │   └── langgraph_adapter.py   # Explicit LangGraph StateGraph integration & checkpointing
│   ├── controller/
│   │   ├── validator.py           # Fail-closed PolicyValidator & deterministic limits
│   │   └── recovery.py            # SafetyController with side-effect idempotency & audit log
│   ├── monitoring/
│   │   ├── trajectory.py          # Ordered JSONL trajectory recorder & replay
│   │   └── progress.py            # Task-level progress delta utilities
│   ├── features/
│   │   └── extractor.py           # Task-aware repetition and progress feature extractor
│   ├── policy/
│   │   ├── interface.py           # Abstract RecoveryPolicy interface
│   │   ├── rule_policy.py         # Configurable rule-based baseline policy
│   │   ├── model_policy.py        # Runtime wrapper for the trained recovery-policy model
│   │   └── adaption_policy.py     # Adaption hosted LLM recovery-policy wrapper
│   └── evaluation/
│       ├── metrics.py             # TCR, RSR, FIR, WCR calculations
│       ├── outcomes.py            # Intervention outcome summaries
│       ├── runner.py              # P0 reproducible benchmark CLI
│       └── ablation.py            # P2 400-case benchmark & ablation suite
├── simulator/
│   ├── tools.py                   # Deterministic mock tools
│   ├── scenarios.py               # 8-family scenario generator
│   └── environment.py             # Unprotected vs policy-protected simulation runner
├── training/
│   ├── generate_dataset.py        # Leakage-free canonical JSONL dataset generator
│   ├── prepare_adaption.py        # Adaption SFT instruction/completion JSONL exporter
│   ├── run_adaption.py            # Adaption dataset upload & AutoScientist SFT launcher
│   ├── train.py                   # Model training & metadata versioning
│   └── evaluate_model.py          # Held-out & LangGraph runtime evaluation
├── data/                          # Generated train/validation/test JSONL splits
├── models/                        # Versioned policy artifacts & metadata
└── tests/
    ├── test_api.py
    ├── test_controller.py
    ├── test_durable_safety.py
    ├── test_features.py
    ├── test_langgraph_adapter.py
    ├── test_learned_policy.py
    ├── test_policy.py
    ├── test_scenarios.py
    └── test_trajectory.py
```

---

## Roadmap

- **P0 — Foundation & Rule-Based Baseline** *(Complete)*
  - Pydantic schemas, JSONL trajectory recorder, deterministic 8-family simulator, task-aware feature extractor, rule-based policy, and reproducible benchmark runner.
- **P1 — Dataset, Learned Policy, LangGraph & Safety Controller** *(Complete)*
  - Leakage-free JSONL dataset generator (2,046 examples), Adaption SFT export, trained `LearnedModelPolicy`, explicit LangGraph `StateGraph` adapter with `MemorySaver`, and fail-closed `SafetyController`.
- **P2 — Full Benchmark, Demo UI & Release** *(Complete)*
  - 400-case evaluation + ablation studies, FastAPI runtime API, Streamlit demonstration dashboard, and release documentation.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
