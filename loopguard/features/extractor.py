"""Task-aware progress and repetition feature extraction."""

from __future__ import annotations

from loopguard.schemas import ProgressFeatures, Trajectory


class FeatureExtractor:
    """Converts raw execution trajectories into structured ProgressFeatures.

    Never reads scenario labels or split metadata so policies learn/decide purely
    from task and execution evidence.
    """

    def __init__(self, window_size: int = 5) -> None:
        self.window_size = max(2, window_size)

    def extract(
        self,
        trajectory: Trajectory,
        tool_switch_count: int = 0,
        intervention_count: int = 0,
    ) -> ProgressFeatures:
        """Extract structured progress features from the current trajectory."""
        events = trajectory.events
        if not events:
            return ProgressFeatures(
                remaining_budget=trajectory.max_budget,
                tool_switch_count=tool_switch_count,
                intervention_count=intervention_count,
            )

        recent = events[-self.window_size :]
        last = events[-1]

        repeated_action_count = sum(
            1
            for ev in recent[:-1]
            if ev.tool_name == last.tool_name and ev.arguments == last.arguments
        )
        same_tool_different_args_count = sum(
            1
            for ev in recent[:-1]
            if ev.tool_name == last.tool_name and ev.arguments != last.arguments
        )

        identical_arg_matches = sum(1 for ev in recent if ev.arguments == last.arguments)
        identical_obs_matches = sum(1 for ev in recent if ev.observation_hash == last.observation_hash)

        identical_argument_ratio = identical_arg_matches / len(recent)
        identical_observation_ratio = identical_obs_matches / len(recent)
        unique_observation_count = len({ev.observation_hash for ev in events})

        progress_trend = sum(ev.progress_delta for ev in recent) / len(recent)

        consecutive_errors = 0
        for ev in reversed(events):
            if ev.error is not None:
                consecutive_errors += 1
            else:
                break

        steps_since_progress = 0
        for ev in reversed(events):
            if ev.progress_delta <= 0.0:
                steps_since_progress += 1
            else:
                break

        remaining_budget = max(0, trajectory.max_budget - len(events))
        task_completion_signal = any(ev.task_completed for ev in events)

        return ProgressFeatures(
            repeated_action_count=repeated_action_count,
            identical_argument_ratio=round(identical_argument_ratio, 4),
            identical_observation_ratio=round(identical_observation_ratio, 4),
            unique_observation_count=unique_observation_count,
            progress_trend=round(progress_trend, 4),
            consecutive_errors=consecutive_errors,
            steps_since_progress=steps_since_progress,
            remaining_budget=remaining_budget,
            tool_switch_count=tool_switch_count,
            intervention_count=intervention_count,
            task_completion_signal=task_completion_signal,
            last_tool_name=last.tool_name,
            last_error=last.error,
            last_risk_level=last.risk_level,
            same_tool_different_args_count=same_tool_different_args_count,
        )
