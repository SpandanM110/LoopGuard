"""Task-level progress estimation and ProgressEvaluator contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from loopguard.schemas import ProgressEvidence, ToolEvent


class ProgressEvaluator(ABC):
    """Contract for evaluating whether a tool result advances the task objective."""

    @abstractmethod
    def evaluate(
        self,
        task: str,
        previous_state: dict[str, Any],
        tool_result: dict[str, Any],
    ) -> ProgressEvidence:
        """Return structured progress evidence comparing tool_result against previous_state."""
        raise NotImplementedError


class DeterministicProgressEvaluator(ProgressEvaluator):
    """Task-aware deterministic progress evaluator.

    Detects newly retrieved record/doc IDs, state transitions, goal completion,
    and semantically equivalent observations (even when timestamps/request IDs differ).
    """

    def evaluate(
        self,
        task: str,
        previous_state: dict[str, Any],
        tool_result: dict[str, Any],
    ) -> ProgressEvidence:
        error = tool_result.get("error")
        if error is not None:
            return ProgressEvidence(
                new_records_count=0,
                new_information_detected=False,
                state_changed=False,
                goal_completed=False,
                semantically_equivalent_to_previous=False,
                uncertainty=0.1,
                progress_delta=0.0,
                rationale=f"Tool execution failed: {error}",
            )

        observation = tool_result.get("observation")
        seen_ids: set[str] = set(previous_state.get("seen_ids", []))
        seen_semantic: set[str] = set(previous_state.get("seen_semantic_keys", []))

        new_ids: list[str] = []
        if isinstance(observation, dict):
            for key in ("records", "results"):
                items = observation.get(key)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            item_id = str(item.get("id") or item.get("doc_id") or "")
                            if item_id and item_id not in seen_ids and not item_id.startswith(("stub_", "stale_")):
                                new_ids.append(item_id)
            if observation.get("processed") and observation.get("item_id"):
                item_id = str(observation["item_id"])
                if item_id not in seen_ids:
                    new_ids.append(item_id)

        semantic_key = self._semantic_signature(observation)
        is_sem_equiv = semantic_key in seen_semantic and len(new_ids) == 0

        explicit_delta = float(tool_result.get("progress_delta", 0.0))
        new_info = len(new_ids) > 0 or (explicit_delta > 0.0 and not is_sem_equiv)
        state_changed = new_info or bool(tool_result.get("state_changed", False))
        goal_completed = bool(tool_result.get("task_completed", False))
        delta = float(len(new_ids)) if new_ids else (0.0 if is_sem_equiv else explicit_delta)

        return ProgressEvidence(
            new_records_count=len(new_ids),
            new_information_detected=new_info,
            state_changed=state_changed,
            goal_completed=goal_completed,
            semantically_equivalent_to_previous=is_sem_equiv,
            uncertainty=0.0 if state_changed else 0.15,
            progress_delta=delta,
            rationale=(
                f"Retrieved {len(new_ids)} new items."
                if new_ids
                else ("Semantically equivalent observation without new progress." if is_sem_equiv else "Evaluated state transition.")
            ),
        )

    @staticmethod
    def _semantic_signature(observation: Any) -> str:
        """Strip volatile metadata (timestamps, request_id, attempt) to detect semantic equivalence."""
        if not isinstance(observation, dict):
            return str(observation)
        filtered = {
            k: v
            for k, v in observation.items()
            if k not in ("timestamp", "request_id", "trace_id", "latency_ms", "attempt")
        }
        return str(sorted(filtered.items()))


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
