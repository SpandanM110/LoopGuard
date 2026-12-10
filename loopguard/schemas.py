"""Strict Pydantic schemas for LoopGuard events, trajectories, features, and evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

RecoveryAction = Literal[
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP",
]

VALID_RECOVERY_ACTIONS: tuple[str, ...] = (
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP",
)

ToolRiskLevel = Literal["low", "medium", "high", "destructive"]


def _ensure_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string")
    return stripped


class ToolEvent(BaseModel):
    """Single tool execution event recorded in a trajectory."""

    event_id: str
    task_id: str
    step: int = Field(..., ge=1)
    graph_node: str = "tool_execution"
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    observation: Any = None
    observation_summary: str = ""
    observation_hash: str
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    progress_delta: float = 0.0
    task_completed: bool = False
    risk_level: ToolRiskLevel = "low"

    @field_validator("event_id", "task_id", "tool_name", "observation_hash", "graph_node")
    @classmethod
    def validate_non_empty_strings(cls, v: str, info: Any) -> str:
        return _ensure_non_empty(v, info.field_name)

    @field_validator("timestamp")
    @classmethod
    def validate_utc_timestamp(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v


class Trajectory(BaseModel):
    """Ordered execution record for a single agent task."""

    task_id: str
    task: str
    scenario_family: str | None = None
    split_group: str | None = None
    events: list[ToolEvent] = Field(default_factory=list)
    max_budget: int = Field(default=20, gt=0)
    completed: bool = False
    termination_reason: str | None = None
    interventions: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("task_id", "task")
    @classmethod
    def validate_ids(cls, v: str, info: Any) -> str:
        return _ensure_non_empty(v, info.field_name)


class ProgressFeatures(BaseModel):
    """Structured features extracted from trajectory history (no scenario labels)."""

    repeated_action_count: int = Field(default=0, ge=0)
    identical_argument_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    identical_observation_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    unique_observation_count: int = Field(default=0, ge=0)
    progress_trend: float = 0.0
    consecutive_errors: int = Field(default=0, ge=0)
    steps_since_progress: int = Field(default=0, ge=0)
    remaining_budget: int = Field(default=0, ge=0)
    tool_switch_count: int = Field(default=0, ge=0)
    intervention_count: int = Field(default=0, ge=0)
    task_completion_signal: bool = False
    last_tool_name: str = ""
    last_error: str | None = None
    last_risk_level: ToolRiskLevel = "low"
    same_tool_different_args_count: int = Field(default=0, ge=0)


class RecoveryDecision(BaseModel):
    """Policy decision recommending a recovery action."""

    action: RecoveryAction
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str
    evidence_steps: list[int] = Field(default_factory=list)
    suggested_arguments: dict[str, Any] | None = None
    suggested_tool: str | None = None
    policy_name: str = "rule_policy"
    policy_version: str = "1.0.0"
    fallback_used: bool = False
    constraints_checked: list[str] = Field(default_factory=list)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, v: str) -> str:
        return _ensure_non_empty(v, "reason")


class ProgressEvidence(BaseModel):
    """Structured task-level progress evidence returned by a ProgressEvaluator."""

    new_records_count: int = Field(default=0, ge=0)
    new_information_detected: bool = False
    state_changed: bool = False
    goal_completed: bool = False
    semantically_equivalent_to_previous: bool = False
    uncertainty: float = Field(default=0.0, ge=0.0, le=1.0)
    progress_delta: float = 0.0
    rationale: str = ""


class RecoveryOutcome(BaseModel):
    """Outcome evaluation for a recovery intervention."""

    task_id: str
    step: int = Field(..., ge=1)
    action: RecoveryAction
    pre_progress: float
    post_progress: float
    progress_improved: bool
    safe_termination: bool = False
    task_completed_after: bool
    wasted_calls_avoided: int = Field(default=0, ge=0)
    notes: str = ""

    @field_validator("task_id")
    @classmethod
    def validate_task_id(cls, v: str) -> str:
        return _ensure_non_empty(v, "task_id")


class BenchmarkResult(BaseModel):
    """Aggregated benchmark metrics for a policy configuration."""

    config_name: str
    total_tasks: int = Field(..., ge=0)
    completed_tasks: int = Field(..., ge=0)
    task_completion_rate: float = Field(..., ge=0.0, le=100.0)
    attempted_interventions: int = Field(default=0, ge=0)
    non_stop_interventions: int = Field(default=0, ge=0)
    successful_interventions: int = Field(default=0, ge=0)
    recovery_success_rate: float = Field(default=0.0, ge=0.0, le=100.0)
    stop_interventions: int = Field(default=0, ge=0)
    safe_terminations: int = Field(default=0, ge=0)
    safe_termination_rate: float = Field(default=0.0, le=100.0)
    intervened_tasks: int = Field(default=0, ge=0)
    tasks_completed_after_intervention: int = Field(default=0, ge=0)
    task_completion_after_intervention_rate: float = Field(default=0.0, ge=0.0, le=100.0)
    legitimate_opportunities: int = Field(default=0, ge=0)
    false_interventions: int = Field(default=0, ge=0)
    false_intervention_rate: float = Field(default=0.0, ge=0.0, le=100.0)
    total_tool_calls: int = Field(default=0, ge=0)
    wasted_tool_calls: int = Field(default=0, ge=0)
    wasted_call_reduction: float | None = None
    avg_calls_per_completed_task: float = Field(default=0.0, ge=0.0)
    scenario_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
