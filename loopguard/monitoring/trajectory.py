"""Ordered trajectory recording, hashing, JSONL persistence, and replay."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loopguard.schemas import RecoveryDecision, ToolEvent, ToolRiskLevel, Trajectory


def compute_observation_hash(observation: Any, error: str | None = None) -> str:
    """Compute a deterministic hash for a tool observation and optional error."""
    payload = {"observation": observation, "error": error}
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


class TrajectoryRecorder:
    """Records agent tool calls, observations, and recovery interventions."""

    def __init__(
        self,
        task_id: str,
        task: str,
        max_budget: int = 20,
        scenario_family: str | None = None,
        split_group: str | None = None,
    ) -> None:
        self.trajectory = Trajectory(
            task_id=task_id,
            task=task,
            max_budget=max_budget,
            scenario_family=scenario_family,
            split_group=split_group,
        )

    @property
    def events(self) -> list[ToolEvent]:
        return self.trajectory.events

    def record_step(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        observation: Any = None,
        observation_summary: str = "",
        error: str | None = None,
        progress_delta: float = 0.0,
        task_completed: bool = False,
        graph_node: str = "tool_execution",
        risk_level: ToolRiskLevel = "low",
        timestamp: datetime | None = None,
    ) -> ToolEvent:
        """Append a single tool execution event to the trajectory."""
        step_num = len(self.trajectory.events) + 1
        obs_hash = compute_observation_hash(observation, error)
        event = ToolEvent(
            event_id=f"{self.trajectory.task_id}_step_{step_num:03d}",
            task_id=self.trajectory.task_id,
            step=step_num,
            graph_node=graph_node,
            tool_name=tool_name,
            arguments=arguments,
            observation=observation,
            observation_summary=observation_summary or self._summarize(observation, error),
            observation_hash=obs_hash,
            error=error,
            timestamp=timestamp or datetime.now(timezone.utc),
            progress_delta=progress_delta,
            task_completed=task_completed,
            risk_level=risk_level,
        )
        self.trajectory.events.append(event)
        if task_completed:
            self.trajectory.completed = True
            self.trajectory.termination_reason = "task_completed"
        return event

    def record_intervention(
        self,
        step: int,
        decision: RecoveryDecision,
        executed: bool = True,
    ) -> None:
        """Record a recovery intervention made by LoopGuard."""
        self.trajectory.interventions.append(
            {
                "step": step,
                "action": decision.action,
                "confidence": decision.confidence,
                "reason": decision.reason,
                "evidence_steps": decision.evidence_steps,
                "policy_name": decision.policy_name,
                "executed": executed,
            }
        )

    def mark_terminated(self, reason: str, completed: bool = False) -> None:
        """Mark the trajectory as terminated with a reason."""
        self.trajectory.completed = completed
        self.trajectory.termination_reason = reason

    def replay(self) -> list[ToolEvent]:
        """Return a copy of the ordered execution events for replay."""
        return list(self.trajectory.events)

    def to_jsonl_line(self) -> str:
        """Serialize trajectory to a single JSONL line."""
        return self.trajectory.model_dump_json()

    @staticmethod
    def save_trajectories_jsonl(trajectories: list[Trajectory], path: str | Path) -> Path:
        """Save multiple trajectories to a JSONL file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for traj in trajectories:
                f.write(traj.model_dump_json() + "\n")
        return out_path

    @staticmethod
    def load_trajectories_jsonl(path: str | Path) -> list[Trajectory]:
        """Load trajectories from a JSONL file."""
        in_path = Path(path)
        trajectories: list[Trajectory] = []
        with in_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    trajectories.append(Trajectory.model_validate_json(stripped))
        return trajectories

    @staticmethod
    def _summarize(observation: Any, error: str | None) -> str:
        if error:
            return f"Error: {error}"
        if isinstance(observation, dict):
            if "records" in observation:
                return f"Returned {len(observation['records'])} records"
            if "results" in observation:
                return f"Returned {len(observation['results'])} results"
            if "message" in observation:
                return str(observation["message"])
        text = str(observation)
        return text[:160]
