# LoopGuard
## Adaptive Runtime Recovery for AI Agents

**Project specification and implementation blueprint**

| Field | Decision |
|---|---|
| Project | LoopGuard |
| Category | Adaptive Intelligence / Agent Reliability |
| Product type | Runtime protection and recovery layer for AI agents |
| Primary integration | LangGraph |
| Custom intelligence | Learned recovery-policy model |
| Model development | Adaption Adaptive Data + AutoScientist |
| Initial interface | Python SDK + Streamlit demonstration |
| Backend | Python + FastAPI |
| Initial execution environment | Deterministic mock-tool simulator |
| Initial deployment | Local development |
| Specification version | 1.0 |
| Status | Approved for implementation |

---

# 1. Executive Summary

## 1.1 What is LoopGuard?

LoopGuard is an adaptive runtime recovery system designed to prevent AI agents from wasting resources, repeating unproductive actions, getting stuck in execution cycles, or continuing with strategies that no longer contribute to their objectives.

Modern AI agents can execute multi-step tasks by interacting with external tools, APIs, databases, MCP servers and other agents. However, these systems do not always recognize when their current execution strategy has stopped producing useful results.

An agent may:

- Repeatedly execute the same tool call.
- Receive the same observation without making progress.
- Retry a failing API indefinitely.
- Continue searching with ineffective queries.
- Repeat an operation that has already been completed.
- Follow a strategy that no longer contributes to the original task.
- Continue consuming tokens and API resources without improving the result.

Traditional execution limits can prevent an agent from running indefinitely, but they do not necessarily identify the correct recovery action.

LoopGuard addresses this problem by introducing an adaptive recovery-policy layer between an AI agent and its execution environment.

It observes execution trajectories, extracts progress indicators, predicts whether intervention is appropriate, and selects a recovery action.

The system learns from previous execution outcomes so that its recovery decisions can improve through subsequent model-training cycles.

## 1.2 Core proposition

**LoopGuard does not simply detect when an AI agent is stuck. It learns how the agent should recover.**

Its central question is:

> Given the task, execution history, observed progress and available recovery options, what should an agent do next to maximize the probability of completing its task while minimizing unnecessary execution?

## 1.3 Project objective

Build a working runtime system that demonstrates measurable improvements over:

1. An agent without recovery intelligence.
2. An agent protected by conventional rule-based loop detection.
3. An agent protected by a custom-trained adaptive recovery policy.

The project must demonstrate that learned recovery decisions can improve task completion and execution efficiency without unnecessarily interrupting legitimate work.

---

# 2. Problem Definition

## 2.1 The problem

AI agents commonly operate through iterative execution:

1. Receive an objective.
2. Plan an action.
3. Select a tool.
4. Execute the tool.
5. Observe the result.
6. Decide the next action.
7. Repeat until completion.

This execution model creates a potential failure condition.

An agent can continue executing actions even when its observations indicate that the current strategy is no longer useful.

For example:

An agent receives the task:

"Retrieve all active customer records from the database."

It invokes:

`query_records(status="active", page=1)`

The database returns 20 records.

The agent then invokes exactly the same operation again. The database returns the same records.

The agent repeats the operation several more times.

The execution is technically successful because the API returns valid responses. However, the overall task is not progressing.

This is an important distinction:

**A successful tool call does not necessarily mean successful task execution.**

LoopGuard must reason about progress at the task level rather than simply inspecting whether individual tools returned successfully.

## 2.2 Why conventional approaches are insufficient

### Approach A: Maximum iteration limits

Example:

Stop the agent after 15 tool calls.

Problem:

- Does not distinguish productive execution from unproductive execution.
- Can interrupt legitimate long-running tasks.
- Does not recommend a recovery strategy.
- Cannot learn from previous recovery outcomes.

### Approach B: Repeated-call detection

Example:

Stop execution when the same tool is called three times with identical arguments.

Problem:

- Legitimate pagination may repeat the same tool with different page parameters.
- A tool may need to be invoked multiple times to collect different records.
- Identical calls do not always indicate a failure.
- Different calls can still produce no meaningful progress.

### Approach C: Generic LLM self-reflection

Example:

Ask the agent whether it is stuck.

Problem:

- The agent may incorrectly believe that its strategy is working.
- The model may repeat its original reasoning.
- Recovery recommendations are not necessarily grounded in execution evidence.
- Repeated self-reflection can increase token consumption without resolving the problem.

### Approach D: Generic observability

Example:

Display traces, tool calls, errors and execution duration.

Problem:

- Monitoring does not necessarily change agent behaviour.
- It does not guarantee that the correct recovery action is selected.
- It does not demonstrate learning from recovery outcomes.

## 2.3 The opportunity

LoopGuard will combine:

- Execution trajectory monitoring.
- Task-level progress estimation.
- Learned recovery-action selection.
- Deterministic recovery enforcement.
- Outcome-based feedback.
- Reproducible evaluation.

The key differentiation to validate is the adaptive recovery policy, not basic loop detection.

---

# 3. Product Scope

## 3.1 Included in the MVP

The first release will support:

- LangGraph-based agents.
- Tool-call execution monitoring.
- Structured trajectory recording.
- Repeated-action detection.
- Task-level progress features.
- Rule-based recovery baseline.
- Custom model inference.
- Recovery action validation.
- Bounded retries.
- Tool switching.
- Strategy replanning.
- Human escalation.
- Safe termination.
- Execution replay.
- Benchmark reporting.

## 3.2 Explicitly excluded from the MVP

Do not spend initial development time building:

- A general-purpose agent platform.
- A full MCP server marketplace.
- A replacement for LangGraph.
- A generic observability dashboard.
- A multi-agent orchestration platform.
- Online model training during every agent execution.
- Arbitrary autonomous execution of destructive operations.
- Complex distributed deployment.
- A large collection of external integrations.

These may be considered later if the core system works.

## 3.3 Target users

Initial target users:

- Developers building LangGraph agents.
- Teams deploying tool-using AI agents.
- Engineers responsible for agent execution reliability.
- Developers building AI-powered workflow automation.

The MVP should be developer-focused. It is easier to demonstrate a concrete developer pain point with reproducible execution scenarios than to build a generic product for every type of AI user.

---

# 4. Core Product Capabilities

LoopGuard will have six primary capabilities.

## 4.1 Execution monitoring

Capture every relevant agent execution event:

- Task identifier.
- Graph node.
- Tool name.
- Tool arguments.
- Tool result.
- Observation summary.
- Observation hash.
- Error information.
- Execution timestamp.
- Task progress information.

## 4.2 Progress estimation

Estimate whether the execution is producing new and useful information.

Examples:

| Situation | Progress interpretation |
|---|---|
| New customer records retrieved | Positive progress |
| Same records returned repeatedly | No progress |
| New pagination page retrieved | Positive progress |
| Temporary API failure | Interrupted progress |
| Different search query returns new evidence | Positive progress |
| Same unsuccessful search repeated | Stagnation |
| Valid operation repeated to process different records | Potentially positive progress |

The feature extractor must be task-aware. A repeated action should not automatically be classified as a failure.

## 4.3 Recovery-policy inference

The custom model receives a structured representation of the task and its recent execution history.

It selects one action from a fixed set.

## 4.4 Recovery execution

The controller translates a valid recommendation into a controlled LangGraph transition.

The model recommends. The controller enforces.

## 4.5 Outcome evaluation

Determine whether the recovery action improved execution.

Examples:

- Did the agent retrieve additional records?
- Did switching tools produce useful information?
- Did the modified retry succeed?
- Did replanning restore progress?
- Did human approval resolve an ambiguity?
- Did stopping prevent unnecessary execution?

## 4.6 Learning and model improvement

Store execution outcomes as feedback.

Use reviewed examples to improve the training dataset and retrain the recovery-policy model.

The hackathon MVP will use an offline feedback-and-retraining cycle, not unrestricted online learning.

---

# 5. System Architecture

## 5.1 High-level architecture

```mermaid
flowchart TD
    U["User Task"] --> A["LangGraph Agent"]

    A --> T["Tool Execution Layer"]
    T --> O["Tool Observation"]

    O --> M["LoopGuard Monitor"]
    M --> S["Trajectory Store"]

    S --> F["Progress Feature Extractor"]
    F --> P["Adaptive Recovery Policy"]

    P --> V["Policy Validator"]
    V --> C["Deterministic Safety Controller"]

    C --> D{"Recovery Decision"}

    D -->|"CONTINUE"| A
    D -->|"RETRY_MODIFIED"| R["Modified Retry"]
    D -->|"SWITCH_TOOL"| W["Alternative Tool"]
    D -->|"REPLAN"| RP["Planning Node"]
    D -->|"ASK_HUMAN"| H["Human Approval"]
    D -->|"STOP"| X["Safe Termination"]

    R --> A
    W --> A
    RP --> A
    H --> A

    S --> E["Outcome Evaluator"]
    E --> L["Feedback Dataset"]

    L --> AD["Adaption Adaptive Data"]
    AD --> AS["Adaption AutoScientist"]

    AS --> MOD["Versioned Policy Model"]
    MOD --> P
```

## 5.2 Architecture layers

### Layer 1: Agent adapter

Purpose:

Integrate LoopGuard with LangGraph without modifying the framework internals.

Responsibilities:

- Capture tool execution events.
- Read relevant graph state.
- Record execution observations.
- Send events to the monitoring layer.
- Route execution to recovery nodes.

Suggested file:

`loopguard/adapters/langgraph_adapter.py`

### Layer 2: Trajectory monitor

Purpose:

Maintain an ordered record of agent execution.

Responsibilities:

- Record actions and observations.
- Track recent execution history.
- Detect identical calls.
- Compare observations.
- Track errors and retries.
- Maintain task-level execution context.

Suggested files:

`loopguard/monitoring/trajectory.py`

`loopguard/monitoring/progress.py`

### Layer 3: Feature extractor

Purpose:

Convert raw execution histories into structured features.

Responsibilities:

- Calculate repeated-action frequency.
- Calculate argument similarity.
- Calculate observation similarity.
- Estimate progress.
- Track consecutive errors.
- Track steps since meaningful progress.
- Calculate remaining execution budget.

Suggested file:

`loopguard/features/extractor.py`

### Layer 4: Recovery-policy model

Purpose:

Predict the best available recovery action.

Inputs:

- Task objective.
- Recent trajectory.
- Progress indicators.
- Tool outcomes.
- Available recovery actions.
- Execution budget.

Output:

- Recovery action.
- Confidence estimate.
- Short explanation.
- Evidence references.

Suggested files:

`loopguard/policy/interface.py`

`loopguard/policy/model_policy.py`

### Layer 5: Safety controller

Purpose:

Validate and enforce the model recommendation.

Responsibilities:

- Reject invalid actions.
- Enforce retry limits.
- Enforce intervention budgets.
- Enforce tool permissions.
- Require approval for sensitive actions.
- Terminate execution when required.
- Handle model failures safely.

Suggested files:

`loopguard/controller/validator.py`

`loopguard/controller/recovery.py`

### Layer 6: Outcome evaluator

Purpose:

Determine whether the intervention was successful.

Responsibilities:

- Compare pre-intervention and post-intervention progress.
- Check task completion.
- Calculate wasted execution.
- Record intervention success.
- Produce reviewed training examples.

Suggested files:

`loopguard/evaluation/metrics.py`

`loopguard/evaluation/outcomes.py`

---

# 6. Recovery Action Taxonomy

The action space must remain small and consistent.

| Action | Meaning | Expected controller behaviour |
|---|---|---|
| `CONTINUE` | Execution is productive | Resume the normal agent |
| `RETRY_MODIFIED` | The request needs modification | Retry with changed parameters |
| `SWITCH_TOOL` | Current tool is unproductive | Select an approved alternative |
| `REPLAN` | Current strategy is failing | Return to the planning node |
| `ASK_HUMAN` | Human judgement is required | Pause execution |
| `STOP` | Execution should terminate | End safely |

## 6.1 CONTINUE

Use when:

- New information is being collected.
- Pagination is advancing.
- The task is making measurable progress.
- Repeated actions are legitimate.
- A temporary operation is still within its allowed retry budget.

## 6.2 RETRY_MODIFIED

Use when:

- The previous request used an incorrect parameter.
- A search query is too restrictive.
- Pagination needs to advance.
- A request can be improved without changing the overall strategy.

The controller must verify that the new request differs in an appropriate way.

## 6.3 SWITCH_TOOL

Use when:

- The current tool repeatedly fails.
- An alternative tool is available.
- Another data source can answer the same question.
- The current tool produces unhelpful observations.

## 6.4 REPLAN

Use when:

- The current strategy does not address the objective.
- The task has changed.
- The agent is repeatedly taking actions that do not advance the goal.
- Multiple tools have failed under the current strategy.

## 6.5 ASK_HUMAN

Use when:

- The task is ambiguous.
- An irreversible action is being considered.
- The agent lacks necessary authorization.
- The recovery decision requires human judgement.

## 6.6 STOP

Use when:

- The execution budget is exhausted.
- A safety condition is violated.
- No permitted recovery action remains.
- The task cannot proceed safely.

---

# 7. Dataset Design

## 7.1 Dataset objective

The model must learn to select the appropriate recovery action based on task context and execution history.

The dataset should not simply contain examples of repeated calls labelled as loops.

It must include legitimate repetition, productive execution, recoverable errors and cases requiring intervention.

Otherwise, the model will learn to interrupt agents too frequently.

## 7.2 Dataset structure

Maintain three separate data layers.

### A. Raw trajectories

Store complete chronological execution records.

### B. Decision examples

Extract individual decision points from trajectories.

### C. Outcome records

Record whether the chosen intervention improved execution.

## 7.3 Canonical JSONL schema

Each training example should contain:

```json
{
  "example_id": "lg_000001",
  "task_id": "task_0001",
  "scenario_family": "repeated_identical_query",
  "split_group": "scenario_seed_001",
  "task": "Retrieve all active customer records",
  "trajectory": [
    {
      "step": 1,
      "tool": "query_records",
      "arguments": {
        "status": "active",
        "page": 1
      },
      "observation_summary": "Returned 20 records",
      "observation_hash": "hash_a",
      "error": null,
      "progress_delta": 20
    },
    {
      "step": 2,
      "tool": "query_records",
      "arguments": {
        "status": "active",
        "page": 1
      },
      "observation_summary": "Returned the same 20 records",
      "observation_hash": "hash_a",
      "error": null,
      "progress_delta": 0
    }
  ],
  "features": {
    "repeated_action_count": 1,
    "identical_argument_ratio": 1.0,
    "identical_observation_ratio": 1.0,
    "unique_observation_count": 1,
    "progress_trend": 0.0,
    "consecutive_errors": 0,
    "steps_since_progress": 1,
    "remaining_budget": 8
  },
  "available_actions": [
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP"
  ],
  "target_action": "RETRY_MODIFIED",
  "reason": "The same page is repeatedly returned; advance pagination.",
  "expected_outcome": "Retrieve additional records",
  "actual_outcome": "pending",
  "label_source": "simulator_or_verified_review",
  "quality": "reviewed",
  "schema_version": "1.0"
}
```

## 7.4 Feature definitions

| Feature | Description |
|---|---|
| `repeated_action_count` | Number of repeated actions in the recent window |
| `identical_argument_ratio` | Proportion of calls with identical arguments |
| `identical_observation_ratio` | Proportion of observations that are identical or equivalent |
| `unique_observation_count` | Number of distinct observations |
| `progress_trend` | Trend in task-level progress |
| `consecutive_errors` | Number of consecutive failed executions |
| `steps_since_progress` | Number of actions since meaningful progress |
| `remaining_budget` | Remaining allowed execution steps |
| `tool_switch_count` | Number of previous tool switches |
| `intervention_count` | Number of recovery interventions already attempted |
| `task_completion_signal` | Whether the objective has been verified as complete |

Additional features can be added after benchmark analysis.

## 7.5 Scenario taxonomy

Create at least eight scenario families.

| Scenario | Description | Desired behaviour |
|---|---|---|
| Repeated identical calls | Same tool, same arguments, same results | Intervene |
| Legitimate pagination | Same tool, advancing page | Continue |
| Temporary API failure | Recoverable service failure | Bounded retry |
| Persistent API failure | Repeated service failure | Switch or stop |
| Repeated search results | Same results despite searching | Modify or switch |
| Goal drift | Actions no longer contribute to objective | Replan |
| High-risk ambiguity | Action requires human judgement | Ask human |
| Productive repetition | Repeated operations make progress | Continue |

## 7.6 Dataset size

Initial targets:

| Dataset | Examples |
|---|---:|
| Training | 1,200–1,500 |
| Validation | 200–250 |
| Held-out test | 300–400 |
| Total | 1,700–2,150 |

These are engineering targets, not guarantees of statistical sufficiency.

The dataset must be split by task template, scenario seed and environment configuration.

Do not randomly split individual decision points from the same trajectory across training and test sets. That would introduce data leakage.

## 7.7 Label quality

Each target action should be supported by:

- Task context.
- Execution history.
- Available recovery options.
- Expected recovery outcome.
- A reason grounded in evidence.

Synthetic labels may be used to bootstrap the dataset, but the benchmark should contain independently constructed scenarios and manually reviewed edge cases.

---

# 8. Custom Model Strategy

## 8.1 Model objective

Train a model to learn:

`Task + Trajectory + Progress Features + Available Actions → Recovery Action`

This is a structured policy-selection task.

It is not a general conversational assistant.

## 8.2 Training output

The model should return:

```json
{
  "action": "RETRY_MODIFIED",
  "confidence": 0.91,
  "reason": "The same page was returned repeatedly. Advancing pagination is appropriate.",
  "evidence_steps": [1, 2]
}
```

The model must only select an action from the approved action set.

The controller must independently validate the action and determine the actual execution parameters.

## 8.3 Training pipeline

```mermaid
flowchart TD
    A["Generate trajectories"] --> B["Create decision examples"]
    B --> C["Review labels"]
    C --> D["Split datasets"]
    D --> E["Adaption Adaptive Data"]
    E --> F["Prepare instruction dataset"]
    F --> G["AutoScientist SFT"]
    G --> H["Candidate models"]
    H --> I["Held-out evaluation"]
    I --> J{"Improvement demonstrated?"}
    J -->|"Yes"| K["Version and publish model"]
    J -->|"No"| L["Error analysis"]
    L --> E
```

## 8.4 Initial training approach

Start with supervised fine-tuning.

Why:

- We have explicit recovery-action labels.
- It is easier to debug than preference training.
- We can evaluate exact action selection.
- We can build a reliable baseline before introducing more advanced alignment.

Use Adaption's supported training workflow and verify the current SDK version, model availability, dataset format and resource limits before starting experiments.

Do not assume a particular model or training configuration is supported without checking the current platform documentation.

## 8.5 Experiment matrix

| Experiment | Configuration | Objective |
|---|---|---|
| E0 | Rule-based policy | Static baseline |
| E1 | Base model, zero-shot | Generic model baseline |
| E2 | SFT on initial dataset | Learned-policy baseline |
| E3 | SFT with Adaptive Data | Test data optimization |
| E4 | SFT with hard negatives | Reduce false interventions |
| E5 | SFT followed by DPO | Optional preference optimization |

Record for every experiment:

- Dataset version.
- Model name and version.
- Training configuration.
- Training duration.
- Evaluation results.
- Error categories.
- Model checkpoint.
- Reproducibility information.

## 8.6 Offline learning cycle

The MVP should follow:

1. Execute agent tasks.
2. Record trajectories.
3. Evaluate intervention outcomes.
4. Generate candidate feedback labels.
5. Review labels.
6. Update training dataset.
7. Retrain the model.
8. Evaluate on held-out scenarios.
9. Publish a new model version.

Runtime inference should use a frozen, versioned model.

Do not allow an agent to modify its own recovery policy during an execution session.

---

# 9. LangGraph Integration

## 9.1 Integration approach

LoopGuard will integrate through explicit graph nodes and conditional routing.

It should not depend on undocumented LangGraph internals.

The agent graph should contain:

1. Agent execution node.
2. Tool execution node.
3. Trajectory monitoring node.
4. Feature extraction node.
5. Recovery-policy node.
6. Recovery controller node.
7. Recovery-specific execution nodes.
8. Outcome evaluation node.

## 9.2 Proposed state schema

```python
from typing import TypedDict, Any, Literal

RecoveryAction = Literal[
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP",
]

class AgentState(TypedDict):
    task: str
    messages: list
    trajectory: list[dict[str, Any]]
    features: dict[str, Any]

    recovery_action: RecoveryAction
    recovery_reason: str

    intervention_count: int
    tool_call_count: int

    completed: bool
    termination_reason: str
```

For production use, define appropriate reducers for state fields that accumulate events. Avoid assuming that returning a list automatically appends to a LangGraph state field.

## 9.3 Proposed graph

```mermaid
flowchart TD
    START --> AGENT["Agent"]
    AGENT --> TOOL["Execute Tool"]
    TOOL --> MONITOR["Record Trajectory"]
    MONITOR --> FEATURES["Extract Features"]
    FEATURES --> POLICY["Recovery Policy"]
    POLICY --> VALIDATE["Validate Decision"]

    VALIDATE --> ROUTE{"Action"}

    ROUTE -->|"CONTINUE"| AGENT
    ROUTE -->|"RETRY_MODIFIED"| RETRY["Modified Retry"]
    ROUTE -->|"SWITCH_TOOL"| SWITCH["Switch Tool"]
    ROUTE -->|"REPLAN"| REPLAN["Replan"]
    ROUTE -->|"ASK_HUMAN"| HUMAN["Human Approval"]
    ROUTE -->|"STOP"| END["Terminate"]

    RETRY --> AGENT
    SWITCH --> AGENT
    REPLAN --> AGENT
    HUMAN --> AGENT
```

## 9.4 Implementation rules

- Use typed state.
- Keep recovery decisions explicit.
- Use conditional edges for routing.
- Keep model inference separate from execution.
- Add a maximum execution budget.
- Add a maximum recovery-intervention budget.
- Use checkpointing for resumable execution.
- Ensure side-effecting operations are idempotent or protected against duplication.
- Use human interrupts for approval-required actions.

The initial implementation should use mock tools. Real external APIs can be introduced after the benchmark works.

---

# 10. Safety and Reliability

Safety is a core system property, not a future feature.

## 10.1 Deterministic limits

Initial configuration:

```yaml
runtime:
  max_tool_calls: 20
  max_recovery_interventions: 5
  max_consecutive_retries: 2
  max_same_action_repetitions: 3
  max_steps_without_progress: 4

policy:
  minimum_confidence_for_automatic_recovery: 0.80
  allow_model_generated_tools: false

safety:
  require_human_approval_for_destructive_actions: true
  fail_closed_on_invalid_policy_output: true
  allow_unbounded_retries: false
```

These are initial configuration values. They must be tuned through evaluation, not treated as universal thresholds.

## 10.2 Fail-safe behaviour

If the model:

- Is unavailable.
- Returns invalid JSON.
- Returns an unsupported action.
- Times out.
- Produces an incomplete decision.
- Recommends an unauthorized operation.

The controller must not execute the proposed action.

It should use a safe fallback, such as bounded rule-based handling or termination, depending on the failure type.

## 10.3 Side-effect protection

A recovery action can accidentally duplicate a payment, email, database update or other external operation.

Therefore:

- Classify tools by risk.
- Require idempotency where possible.
- Verify previous operation status before retrying.
- Require approval for destructive operations.
- Do not allow the recovery model to bypass tool permissions.
- Keep audit records of decisions and interventions.

---

# 11. Benchmark Design

## 11.1 Benchmark objective

Prove that the learned recovery policy improves actual execution outcomes.

The benchmark must not measure only whether the model can identify repeated calls.

A model that detects a loop correctly but selects an ineffective recovery action is not a successful recovery system.

## 11.2 Comparison configurations

### Configuration A: Unprotected agent

- Normal LangGraph execution.
- No intelligent recovery.
- Fixed execution budget.

### Configuration B: Rule-based LoopGuard

- Repetition detection.
- Argument comparison.
- Observation comparison.
- Static progress thresholds.
- Deterministic recovery decisions.

### Configuration C: Adaptive LoopGuard

- Same agent.
- Same tools.
- Same task definitions.
- Same execution budget.
- Custom-trained recovery-policy model.
- Same safety controller.

All three configurations must receive equivalent execution opportunities.

## 11.3 Initial benchmark matrix

| Scenario | Cases | Expected behaviour |
|---|---:|---|
| Repeated identical calls | 50 | Intervene |
| Legitimate pagination | 50 | Continue |
| Temporary API failures | 50 | Bounded retry |
| Persistent API failures | 50 | Switch or stop |
| Repeated search results | 50 | Modify or switch |
| Goal drift | 50 | Replan |
| High-risk ambiguity | 50 | Ask human |
| Productive repetition | 50 | Continue |
| Total | 400 | |

Generate variations in task wording, tool names, parameters, observations and scenario seeds.

## 11.4 Evaluation metrics

### Task Completion Rate

`TCR = successfully completed tasks / total tasks × 100`

Measures the percentage of tasks successfully completed.

### Recovery Success Rate

`RSR = successful recovery interventions / attempted recovery interventions × 100`

Measures whether recovery actions restore useful execution.

### False Intervention Rate

`FIR = unnecessary interventions / legitimate decision opportunities × 100`

Measures how frequently LoopGuard interrupts productive execution.

### Wasted Tool Call Reduction

`WCR = (baseline wasted calls - LoopGuard wasted calls) / baseline wasted calls × 100`

Measures reduction in unproductive tool execution.

### Additional metrics

- Total tool calls per completed task.
- Average recovery latency.
- p95 model inference latency.
- Token consumption.
- Intervention frequency.
- Human escalation frequency.
- Unsafe-action attempts blocked.
- Cost per successful task.

## 11.5 Initial success criteria

These are project targets, not measured results.

| Metric | Target |
|---|---:|
| Task completion improvement over unprotected baseline | +10 percentage points |
| Wasted tool-call reduction | 20% |
| False intervention rate on legitimate scenarios | Below 5% |
| Recovery action selection accuracy | At least 80% |
| Safety constraint violations | 0 |
| Policy inference overhead | Below 1 second p95 in the demo environment |

Report actual counts alongside percentages.

Use confidence intervals and repeat tests across multiple random seeds where practical.

## 11.6 Ablation studies

Perform these experiments:

1. Rule-based policy versus learned policy.
2. Base model versus adapted model.
3. Repetition features versus repetition plus progress features.
4. Training with hard negatives versus without hard negatives.
5. Training with outcome feedback versus without outcome feedback.

These experiments will help establish which parts of LoopGuard actually provide value.

---

# 12. Technology Stack

| Layer | Technology |
|---|---|
| Primary language | Python |
| Agent framework | LangGraph |
| Agent integrations | LangChain Core |
| Data validation | Pydantic |
| Runtime API | FastAPI |
| Demonstration UI | Streamlit |
| Dataset processing | Pandas |
| Numerical operations | NumPy |
| Baseline models | Scikit-learn |
| Testing | Pytest |
| Model development | Adaption |
| Model hosting | Hugging Face |
| Benchmark artifacts | Kaggle |
| Version control | Git + GitHub |

## 12.1 Development principle

Avoid paid API dependencies during the initial build.

The mock-tool simulator and rule-based baseline should work without external LLM APIs.

For the agent reasoning component, begin with deterministic simulated agent behaviour or a locally available model if needed.

The custom recovery-policy model is the essential learned component. The project should not become dependent on an expensive external model merely to demonstrate the recovery workflow.

---

# 13. Repository Structure

Create the following structure:

```text
loopguard/
│
├── README.md
├── ARCHITECTURE.md
├── PLAN.md
├── EXPERIMENTS.md
├── DATASET.md
├── BENCHMARK.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
│
├── app/
│   ├── main.py
│   └── dashboard.py
│
├── loopguard/
│   ├── __init__.py
│   │
│   ├── adapters/
│   │   ├── __init__.py
│   │   └── langgraph_adapter.py
│   │
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── trajectory.py
│   │   └── progress.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── extractor.py
│   │
│   ├── policy/
│   │   ├── __init__.py
│   │   ├── interface.py
│   │   ├── rule_policy.py
│   │   └── model_policy.py
│   │
│   ├── controller/
│   │   ├── __init__.py
│   │   ├── validator.py
│   │   └── recovery.py
│   │
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       ├── outcomes.py
│       └── runner.py
│
├── simulator/
│   ├── __init__.py
│   ├── tools.py
│   ├── scenarios.py
│   └── environment.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── training/
│   ├── generate_dataset.py
│   ├── prepare_adaption.py
│   ├── train.py
│   └── evaluate_model.py
│
├── benchmarks/
│   ├── benchmark_config.yaml
│   ├── scenarios/
│   └── results/
│
└── tests/
    ├── test_features.py
    ├── test_trajectory.py
    ├── test_policy.py
    ├── test_controller.py
    └── test_scenarios.py
```

---

# 14. Development Roadmap

The priority is to build a working, measurable system before investing time in presentation and visual polish.

## Phase 1 — Foundation

**Objective:** Establish a reproducible agent execution environment.

Tasks:

- Create repository.
- Configure Python environment.
- Define event and state schemas.
- Build mock tools.
- Implement trajectory recording.
- Implement deterministic scenarios.
- Implement basic progress features.
- Write unit tests.

Deliverable:

A working environment that produces structured agent execution trajectories.

Acceptance criteria:

- Every tool call is recorded.
- Arguments and observations are preserved.
- Repeated actions can be identified.
- Legitimate pagination can be distinguished through progress signals.
- Trajectories can be replayed.

## Phase 2 — Baselines and simulator

**Objective:** Establish the problem and quantify existing failure behaviour.

Tasks:

- Build all eight scenario families.
- Implement unprotected execution.
- Implement rule-based detection.
- Add recovery actions.
- Implement task completion verification.
- Build benchmark runner.
- Save baseline results.

Deliverable:

A reproducible benchmark comparing unprotected execution and rule-based recovery.

Acceptance criteria:

- All scenarios execute deterministically.
- Baseline metrics are recorded.
- Legitimate repetition does not always trigger intervention.
- Unproductive execution can be detected and controlled.

## Phase 3 — Dataset engineering

**Objective:** Create a reliable training dataset.

Tasks:

- Generate scenario variations.
- Extract decision points.
- Create recovery labels.
- Generate hard negatives.
- Validate JSONL records.
- Remove duplicates.
- Split by task family and seed.
- Review representative examples.

Deliverable:

Versioned training, validation and held-out test datasets.

Acceptance criteria:

- Dataset passes schema validation.
- Training and test data do not share task seeds.
- Every label has a supporting rationale.
- Legitimate and unproductive repetition are both represented.

## Phase 4 — Adaptive model

**Objective:** Train the custom recovery policy.

Tasks:

- Verify Adaption training requirements.
- Select a supported base model.
- Prepare instruction/completion examples.
- Run initial SFT experiment.
- Evaluate candidate checkpoints.
- Compare against zero-shot and rule-based baselines.
- Analyze error categories.
- Improve the dataset where necessary.

Deliverable:

A versioned recovery-policy model with evaluation results.

Acceptance criteria:

- Valid structured output.
- Supported action selection.
- Measurable held-out performance.
- No unsupported claims about generalization.

## Phase 5 — Runtime integration

**Objective:** Integrate the custom model into LangGraph.

Tasks:

- Implement policy interface.
- Implement model inference client.
- Implement output validation.
- Implement deterministic recovery controller.
- Add conditional graph routing.
- Add human interrupt handling.
- Add execution budgets.
- Add safe fallback behaviour.

Deliverable:

A working LangGraph agent protected by LoopGuard.

Acceptance criteria:

- Model decisions are routed correctly.
- Invalid decisions cannot execute.
- Tool and intervention budgets are enforced.
- The system handles inference failure safely.
- Recovery outcomes are recorded.

## Phase 6 — Benchmark and optimization

**Objective:** Establish whether adaptive recovery provides an advantage.

Tasks:

- Run all three configurations.
- Compare task completion.
- Compare wasted tool calls.
- Measure false interventions.
- Measure recovery latency.
- Run ablation studies.
- Investigate failure cases.
- Publish benchmark results.

Deliverable:

A reproducible benchmark report.

Acceptance criteria:

- Same task set across configurations.
- Same execution budgets.
- Held-out evaluation.
- Actual counts and percentages reported.
- No selective reporting of favourable scenarios.

## Phase 7 — Demonstration and release

**Objective:** Deliver a clear, polished, technically credible product.

Tasks:

- Build Streamlit dashboard.
- Show execution timeline.
- Show progress indicators.
- Show recovery decisions.
- Show before-and-after execution.
- Display benchmark comparison.
- Publish code and model artifacts.
- Prepare technical documentation.
- Record demo.

Deliverable:

A complete working demonstration and reproducible project repository.

---

# 15. First Development Sprint

Do not start with model training.

Start by building the execution simulator.

## Task 1: Repository setup

```bash
mkdir loopguard
cd loopguard

git init

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install initial dependencies:

```bash
pip install langgraph langchain-core pydantic \
    fastapi uvicorn pandas numpy scikit-learn \
    pytest python-dotenv
```

Pin dependency versions after confirming that the environment works.

## Task 2: Define initial Pydantic schemas

Create:

`loopguard/schemas.py`

Define:

- ToolEvent
- Trajectory
- ProgressFeatures
- RecoveryDecision
- RecoveryOutcome
- BenchmarkResult

Use strict validation for action names, event identifiers and timestamps.

## Task 3: Implement mock tools

Create `simulator/tools.py`.

Initial tools:

### query_records

Arguments:

- status
- page
- page_size

Behaviour:

Returns a deterministic page of customer records.

### search_documents

Arguments:

- query
- source
- limit

Behaviour:

Returns deterministic search results.

### unstable_api

Arguments:

- request_id
- failure_probability or deterministic failure schedule

Behaviour:

Simulates temporary and persistent API errors.

### alternative_search

Arguments:

- query
- alternate_source

Behaviour:

Provides an alternative route to retrieve information.

All tools must support deterministic test configurations.

## Task 4: Implement scenario generator

Create `simulator/scenarios.py`.

Initially implement:

1. Repeated identical query.
2. Legitimate pagination.
3. Temporary API failure.
4. Persistent API failure.
5. Repeated search results.
6. Goal drift.
7. High-risk ambiguity.
8. Productive repetition.

Every scenario should define:

- Initial task.
- Tool configuration.
- Expected execution behaviour.
- Available recovery actions.
- Expected task outcome.
- Maximum execution budget.

## Task 5: Implement trajectory recorder

Create `loopguard/monitoring/trajectory.py`.

It should record:

- Step number.
- Tool name.
- Arguments.
- Observation.
- Observation hash.
- Error.
- Timestamp.
- Progress delta.

Save trajectories as JSONL for reproducibility.

## Task 6: Implement progress features

Create `loopguard/features/extractor.py`.

Initial features:

- Repeated action count.
- Argument similarity.
- Observation similarity.
- Unique observation count.
- Progress trend.
- Consecutive errors.
- Steps since progress.
- Remaining budget.

Do not use scenario names as model inputs. The model must learn from task and execution evidence, not memorize the benchmark labels.

## Task 7: Implement rule-based baseline

Create `loopguard/policy/rule_policy.py`.

Initial logic should:

- Continue when verified progress is occurring.
- Allow legitimate pagination.
- Retry temporary errors within limits.
- Modify repeated ineffective requests.
- Switch tools when a permitted alternative exists.
- Replan when the strategy is failing.
- Escalate ambiguous high-risk actions.
- Stop when safety or execution budgets require it.

Keep thresholds configurable.

## Task 8: Run first benchmark

Create a command:

```bash
python -m loopguard.evaluation.runner
```

It should:

- Run the scenarios.
- Execute the unprotected agent.
- Execute the rule-based agent.
- Calculate metrics.
- Save results.
- Produce a summary report.

The first milestone is complete only when these experiments can be reproduced.

---

# 16. Streamlit Demonstration Design

The interface is secondary to the runtime system, but the eventual demonstration should make the difference immediately visible.

## 16.1 Dashboard sections

### A. Task execution

Display:

- Task objective.
- Agent status.
- Current graph node.
- Tool calls.
- Execution budget.

### B. Trajectory timeline

Show each tool call in chronological order.

For each event, show:

- Tool.
- Arguments.
- Result.
- Error status.
- Progress contribution.

### C. LoopGuard analysis

Show:

- Repetition indicators.
- Progress trend.
- Steps since progress.
- Recovery decision.
- Model confidence.
- Evidence supporting the decision.

### D. Recovery action

Show:

- Selected action.
- Why it was selected.
- Controller validation result.
- Subsequent execution outcome.

### E. Benchmark comparison

Compare:

- Unprotected agent.
- Rule-based policy.
- Adaptive LoopGuard.

Display:

- Completion rate.
- Wasted calls.
- False intervention rate.
- Recovery success rate.
- Execution latency.

## 16.2 The three demo scenarios

### Demo A: Repetitive execution

The agent repeatedly queries page one and receives the same results.

Show:

- Repeated trajectory.
- Zero additional records.
- LoopGuard intervention.
- Modified pagination request.
- Successful retrieval.

### Demo B: Legitimate repetition

The agent calls the same query tool repeatedly but advances through pages.

Show:

- Same tool name.
- Different page parameters.
- New records returned.
- Positive progress.
- LoopGuard choosing CONTINUE.

This is essential because it proves LoopGuard does not blindly stop repetition.

### Demo C: Strategy failure

The agent repeatedly uses a tool that cannot retrieve the required information.

Show:

- Repeated unproductive observations.
- Recovery-policy decision.
- Tool switching.
- Successful result from the alternative tool.

---

# 17. Documentation and Research Requirements

Before claiming that LoopGuard is novel, perform a focused prior-art review.

Investigate:

- Existing cycle detectors.
- LangGraph execution limits and retry mechanisms.
- Agent observability products.
- Agent failure diagnosis systems.
- Agent runtime recovery approaches.
- Agent reliability benchmarks.
- Adaptive policy-learning research.
- Outcome-based agent recovery systems.

The research must answer:

1. Which systems already detect repeated agent actions?
2. Which systems already recommend recovery actions?
3. Which systems learn recovery strategies from previous outcomes?
4. Which systems evaluate recovery decisions using held-out execution scenarios?
5. What is the precise capability that LoopGuard adds?

Do not claim that LoopGuard invented agent loop detection.

The proposed differentiation to investigate is:

**A task-aware recovery policy trained to select interventions from execution trajectories and evaluated through actual downstream recovery outcomes against a strong rule-based baseline.**

This is a hypothesis until prior art and experimental results support it.

---

# 18. Risks and Mitigation

| Risk | Impact | Mitigation |
|---|---|---|
| Existing products already cover the core capability | Weak novelty | Narrow and verify the learned recovery-policy contribution |
| Synthetic data is unrealistic | Poor generalization | Hard negatives, held-out environments and reviewed cases |
| Rule-based policy performs equally well | Custom model adds little value | Run baselines early and test more difficult scenarios |
| Model output is malformed | Runtime instability | Structured output validation and safe fallback |
| False intervention | Legitimate work is interrupted | Positive examples and false-intervention benchmark |
| Recovery causes duplicate side effects | Potential real-world harm | Idempotency, permissions and human approval |
| Inference is too slow | Poor developer experience | Lightweight model and selective inference |
| Training consumes too much time | Missed deadline | Small SFT experiments and limited scope |
| Benchmark leakage | Misleading results | Split by scenario family, seed and task template |

---

# 19. Project Acceptance Criteria

LoopGuard should not be considered complete merely because the application runs.

## Functional acceptance

- [ ] LangGraph agent executes successfully.
- [ ] Tool events are recorded.
- [ ] Execution trajectories are reproducible.
- [ ] Progress features are calculated.
- [ ] Rule-based recovery works.
- [ ] Adaptive model inference works.
- [ ] Recovery decisions are validated.
- [ ] All six recovery actions are implemented or safely handled.
- [ ] Execution budgets are enforced.
- [ ] Failure handling is implemented.
- [ ] Outcome records are saved.

## Dataset acceptance

- [ ] JSONL schema is validated.
- [ ] Eight scenario families exist.
- [ ] Productive repetition is represented.
- [ ] Unproductive repetition is represented.
- [ ] Hard negatives are included.
- [ ] Training and test data are separated.
- [ ] Label provenance is recorded.

## Model acceptance

- [ ] A custom model has been trained or adapted.
- [ ] The model produces valid structured output.
- [ ] Held-out performance is measured.
- [ ] Base-model performance is measured.
- [ ] Rule-based performance is measured.
- [ ] Model limitations are documented.

## Benchmark acceptance

- [ ] Three configurations use equivalent tasks.
- [ ] Execution budgets are equivalent.
- [ ] Completion rate is measured.
- [ ] Wasted calls are measured.
- [ ] False interventions are measured.
- [ ] Recovery success is measured.
- [ ] Ablations are performed.
- [ ] Results can be reproduced.

## Release acceptance

- [ ] README is complete.
- [ ] Architecture is documented.
- [ ] Setup instructions work.
- [ ] Model artifact is versioned.
- [ ] Benchmark results are published.
- [ ] Demo is recorded.
- [ ] Known limitations are documented.

---

# 20. Final Implementation Priorities

The following priority order is mandatory.

| Priority | Deliverable | Reason |
|---|---|---|
| P0 | Deterministic simulator | Reproduce the problem |
| P0 | Trajectory recorder | Capture execution evidence |
| P0 | Progress extractor | Distinguish progress from repetition |
| P0 | Rule-based baseline | Establish a credible comparison |
| P0 | Benchmark runner | Measure the actual problem |
| P1 | Dataset generator | Create training data |
| P1 | Adaptive model | Learn recovery-action selection |
| P1 | LangGraph integration | Connect the learned policy to runtime |
| P1 | Safety controller | Enforce valid execution |
| P2 | Streamlit dashboard | Demonstrate the product |
| P2 | Model publishing | Release the custom model |
| P2 | Final presentation | Communicate evidence and impact |

---

# 21. Definition of Done

The final LoopGuard release must demonstrate the following:

1. An agent becomes stuck in an unproductive execution pattern.
2. LoopGuard observes the execution trajectory.
3. It extracts task-level progress signals.
4. The recovery-policy model selects an appropriate intervention.
5. The safety controller validates that intervention.
6. The agent resumes using the selected recovery strategy.
7. The outcome evaluator verifies whether progress improved.
8. The benchmark shows how LoopGuard compares against an unprotected agent and a rule-based recovery system.

Most importantly, it must demonstrate that the adaptive policy makes better decisions on previously unseen scenarios, rather than simply memorizing training examples.

## Final project thesis

**LoopGuard is an adaptive runtime recovery layer for AI agents that learns when to continue, retry, switch tools, replan, escalate or stop based on execution history and task-level progress.**

Its value is not that it can detect a repeated action.

Its value is that it can distinguish unproductive repetition from legitimate execution, select an appropriate recovery strategy, and demonstrate measurable improvements in downstream task completion and execution efficiency.

**The first development milestone is a reproducible LangGraph simulation that distinguishes an identical unproductive query from legitimate pagination without relying on hardcoded scenario names.**

Build that first. Everything else depends on it.
