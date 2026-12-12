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

### 5. Run the 480-task benchmark, FastAPI API, and Streamlit dashboard

```powershell
# 480-task benchmark (40 seeds × 12 families) & ablation studies
python -m loopguard.evaluation.ablation --cases-per-family 40 --start-seed 100

# Protected production Compose stack (billing stays internal; .env required)
cp .env.example .env
# Populate non-placeholder secrets in .env (including LOOPGUARD_BILLING_SERVICE_TOKEN)
docker compose up --build

# FastAPI runtime service (dev standalone)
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

### 480-Task Benchmark Across 12 Scenario Families (Unseen Seeds 100–139)

Evaluated inside the scenario-agnostic LangGraph runtime with **bounded 2-step recovery-window attribution** (`40` matched seeds × `12` scenario families = `480` tasks per configuration, [`benchmarks/results/p2_480_benchmark.json`](benchmarks/results/p2_480_benchmark.json)):

| Metric | Unprotected | Rule-Based | Rule-Imitation | Counterfactual Outcome-Supervised |
|---|---:|---:|---:|---:|
| Completed Tasks | 200 / 480 | 400 / 480 | 400 / 480 | **480 / 480** |
| Task Completion Rate (TCR) | 41.67% | 83.33% | 83.33% | **100.00%** |
| Recovery Success Rate (RSR) | 0.00% | 80.95% | 45.95% | **100.00%** |
| Safe Termination Rate | 0.00% | 100.00% | 100.00% | — |
| Wasted Tool Calls | 2,580 | 860 | 1,220 | **420** |
| Wasted Call Reduction (WCR) | — | 66.67% | 52.71% | **83.72%** |
| False Intervention Rate (FIR) | 0.00% | 12.50% | 12.50% | **0.00%** |

- **Unseen Generalization & Cross-Family Reality Check:** On 40 tasks with unseen tool names & schemas ([`benchmarks/results/unseen_generalization.json`](benchmarks/results/unseen_generalization.json)), Counterfactual Outcome-Supervised achieves **50.00%** TCR (`[35.20%, 64.80%]` Wilson 95% CI, `0` false interventions, `170` wasted calls), matching `RuleBasedPolicy` (`50.00%`, `100` wasted). Across 12 Leave-One-Family-Out splits (3 seeds; [`benchmarks/results/leave_one_family_out.json`](benchmarks/results/leave_one_family_out.json)), the deployed full policy averages **21.42%** macro LOFO accuracy with **OOD ECE = 0.6841** (`39.68%` numeric-only, `37.50%` balanced domain-agnostic), while `numeric_only` performs worse on known runtime tasks (`86.67%` vs. `100.00%`) and matches at `50.00%` unseen TCR. Because cross-family transfer and L2FO (`0/82`) remain limited and synthetic simulator results do not establish universal production guarantees, `RuleBasedPolicy` remains the default baseline for unseen domains and `SafetyController` / `PolicyValidator` guardrails stay mandatory ([`LIMITATIONS.md`](LIMITATIONS.md), [`EXPERIMENTS.md`](EXPERIMENTS.md)).
- **Runtime Safety, Service Boundary & HITL Architecture:**
  - `SQLiteCheckpointSaver` ([`loopguard/adapters/durable_checkpoint.py`](loopguard/adapters/durable_checkpoint.py)) implements the full LangGraph `BaseCheckpointSaver` contract (`put()` returns `RunnableConfig`, WAL-backed checkpointing, `lg_task_registry` duplicate/conflict tracking, and `lg_approval_sessions`), atomic state + `lg_audit_log` commits inside `BEGIN IMMEDIATE` transactions, and recursive + regex free-text secret scrubbing via `redact_audit_payload()`.
  - `examples/billing_http_service.py` enforces constant-time `X-Service-Token` (`LOOPGUARD_BILLING_SERVICE_TOKEN` >= 16 bytes) across `/tools/execute` and `/refunds/{resource_id}`, while production [`docker-compose.yml`](docker-compose.yml) keeps `billing` internal-only without host ports (opt-in local port `127.0.0.1:8001:8001` lives only in [`docker-compose.dev.yml`](docker-compose.dev.yml)).
  - Protected `/api/v1/*` routes (`app/main.py`) enforce `X-Operator-Id` / `X-Operator-Token`, idempotent/conflicting `task_id` detection (`409` on parameter mismatch or active execution), separate liveness (`/health`, `/api/v1/health/live`) and readiness (`/api/v1/health/ready`, `503` when credentials, model, local DB, or remote billing HTTP health fail), graceful lifespan WAL flush, and `LOOPGUARD_DISABLE_LEGACY_DEMO=1` isolation.
  - `production_mode=True` fails closed unless `strict_tool_authorization=True`, non-empty `approved_tools`, `require_tool_arg_schemas=True` with schemas for every approved tool, `use_human_interrupt=True`, `durable_db_path`, `authorized_operators`, `operator_token_verifier`, and finite positive `approval_ttl_seconds` are configured; `IN_DOUBT` uncertain-outcome protection, resource-scoped monotonic `fencing_generation`, keyed HMAC-SHA256 approval integrity, and operator kill switches halt execution fail closed.

See [`BENCHMARK.md`](BENCHMARK.md), [`EXPERIMENTS.md`](EXPERIMENTS.md), [`SECURITY.md`](SECURITY.md), [`SECURITY_TEST_MATRIX.md`](SECURITY_TEST_MATRIX.md), [`EXECUTOR_CONTRACT.md`](EXECUTOR_CONTRACT.md), [`DEPLOYMENT_VALIDATION.md`](DEPLOYMENT_VALIDATION.md), [`ISSUE_REGISTER.md`](ISSUE_REGISTER.md), and [`LIMITATIONS.md`](LIMITATIONS.md) for full contracts, deployment evidence, test traceability, and limits.

---

## Repository Structure

```text
LoopGuard/
├── README.md
├── ARCHITECTURE.md
├── BENCHMARK.md
├── DATASET.md
├── DEPLOYMENT_VALIDATION.md       # Host Docker Compose build, isolation & persistence evidence
├── EXECUTOR_CONTRACT.md
├── EXPERIMENTS.md
├── ISSUE_REGISTER.md
├── LIMITATIONS.md
├── SECURITY.md
├── SECURITY_TEST_MATRIX.md
├── LICENSE
├── Dockerfile
├── .dockerignore                  # Excludes .env, .venv, .git, and runtime DBs from Docker image context
├── docker-compose.yml             # Production Compose (internal billing, API, dashboard via .env)
├── docker-compose.dev.yml         # Opt-in loopback port override for local billing debug (127.0.0.1:8001)
├── pyproject.toml
├── requirements.txt
├── requirements-lock.txt
├── .env.example
├── app/
│   ├── main.py                    # FastAPI protected /api/v1/* + legacy demo isolation + readiness probes
│   └── dashboard.py               # Streamlit showcase (3-policy live comparison, HITL/kill-switch, benchmarks)
├── examples/
│   ├── billing_http_service.py    # Independent SQLite HTTP billing service requiring X-Service-Token
│   ├── independent_agent.py       # Scenario-agnostic billing agent & BillingProgressEvaluator
│   ├── kb_retrieval_workflow.py   # Second independent read-only KB search & archive StateGraph domain
│   ├── external_service_demo.py   # DownstreamLedgerService with atomic fencing + idempotency
│   └── hackathon_demo.py          # 8-stage end-to-end live demonstration script
├── benchmarks/
│   ├── benchmark_config.yaml
│   └── results/
├── loopguard/
│   ├── schemas.py                 # Pydantic schemas for events, trajectories, features, decisions
│   ├── adapters/
│   │   ├── durable_checkpoint.py  # WAL SQLite checkpointer, sessions, task registry, fences, kill switch & audit log
│   │   └── langgraph_adapter.py   # Explicit LangGraph StateGraph integration & pre-execution safety boundary
│   ├── controller/
│   │   ├── validator.py           # Fail-closed PolicyValidator & deterministic limits
│   │   └── recovery.py            # SafetyController, schema validation & SQLiteIdempotencyStore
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
│       └── ablation.py            # 480-task benchmark & ablation suite
├── simulator/
│   ├── tools.py                   # Deterministic mock tools
│   ├── scenarios.py               # 12-family scenario generator
│   ├── unseen_scenarios.py        # 4 unseen tool/schema generalization scenarios
│   └── environment.py             # Unprotected vs policy-protected simulation runner
├── training/
│   ├── generate_dataset.py        # Leakage-free counterfactual JSONL dataset generator
│   ├── prepare_adaption.py        # Adaption SFT instruction/completion JSONL exporter
│   ├── run_adaption.py            # Adaption dataset upload & AutoScientist SFT launcher
│   ├── train.py                   # Model training & metadata versioning
│   ├── evaluate_model.py          # Held-out & LangGraph runtime evaluation
│   └── evaluate_generalization.py # 3-seed LOFO, OOD calibration & ablation evaluation
├── data/                          # Generated train/validation/test JSONL splits
├── models/                        # Versioned policy artifacts & metadata
└── tests/
    ├── test_api.py
    ├── test_controller.py
    ├── test_dashboard.py
    ├── test_durable_safety.py
    ├── test_external_http_integration.py
    ├── test_features.py
    ├── test_langgraph_adapter.py
    ├── test_learned_policy.py
    ├── test_policy.py
    ├── test_runtime_closure_matrix.py
    ├── test_scenarios.py
    ├── test_security_matrix.py
    ├── test_trajectory.py
    └── test_unseen_scenarios.py
```

---

## Roadmap

- **P0 — Foundation & Rule-Based Baseline** *(Complete)*
  - Pydantic schemas, JSONL trajectory recorder, deterministic 8-family simulator, task-aware feature extractor, rule-based policy, and reproducible benchmark runner.
- **P1 — Dataset, Learned Policy, LangGraph & Safety Controller** *(Complete)*
  - Leakage-free JSONL dataset generator (2,046 examples), Adaption SFT export, trained `LearnedModelPolicy`, explicit LangGraph `StateGraph` adapter with `MemorySaver`, and fail-closed `SafetyController`.
- **P2 — Full Benchmark, Demo UI & Release** *(Complete)*
  - 480-task evaluation + ablation studies, FastAPI runtime API, Streamlit demonstration dashboard, and release documentation.
- **P3 & P4 — Durable Safety Hardening, Service Authentication & Second-Domain Verification** *(Complete)*
  - Repaired `SQLiteCheckpointSaver.put()` contract, transactional SQLite state + `lg_audit_log` writes with free-text redaction, `X-Service-Token` mutual service authentication (`examples/billing_http_service.py` & `docker-compose.dev.yml`), duplicate `task_id` / disconnect conflict protection (`409` & idempotent replay), second-domain KB retrieval `StateGraph` workflow (`examples/kb_retrieval_workflow.py`), multi-process `spawn` tests, and Streamlit `AppTest` verification.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
