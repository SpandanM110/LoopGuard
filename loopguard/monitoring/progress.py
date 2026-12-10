"""Task-level progress estimation utilities."""

from __future__ import annotations

from typing import Any

from loopguard.schemas import ToolEvent


def is_productive_step(event: ToolEvent) -> bool:
    """Return True when an execution step produced positive progress without error."""
    return event.error is None and event.progress_delta > 0.0


def compute_cumulative_progress(events: list[ToolEvent]) -> float:
    """Sum progress deltas across a trajectory."""
    return sum(event.progress_delta for event in events)


def estimate_progress_delta(
    previous_events: list[ToolEvent],
    observation_hash: str,
    error: str | None = None,
    explicit_delta: float | None = None,
) -> float:
    """Estimate progress delta from observation novelty when explicit delta is not provided."""
    if error is not None:
        return 0.0
    if explicit_delta is not None:
        return explicit_delta
    seen_hashes = {ev.observation_hash for ev in previous_events if ev.error is None}
    return 1.0 if observation_hash not in seen_hashes else 0.0
