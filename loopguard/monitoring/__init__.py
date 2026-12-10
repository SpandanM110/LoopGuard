"""Execution monitoring and trajectory recording."""

from loopguard.monitoring.progress import (
    compute_cumulative_progress,
    estimate_progress_delta,
    is_productive_step,
)
from loopguard.monitoring.trajectory import TrajectoryRecorder, compute_observation_hash

__all__ = [
    "TrajectoryRecorder",
    "compute_observation_hash",
    "compute_cumulative_progress",
    "estimate_progress_delta",
    "is_productive_step",
]
