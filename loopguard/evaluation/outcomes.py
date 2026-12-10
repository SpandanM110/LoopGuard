"""Outcome evaluation helpers."""

from __future__ import annotations

from typing import Any

from loopguard.schemas import RecoveryOutcome


def summarize_outcomes(outcomes: list[RecoveryOutcome]) -> dict[str, Any]:
    """Summarize a list of recovery outcomes."""
    total = len(outcomes)
    improved = sum(1 for o in outcomes if o.progress_improved)
    completed = sum(1 for o in outcomes if o.task_completed_after)
    return {
        "total_interventions": total,
        "improved_count": improved,
        "completed_after_count": completed,
        "improvement_rate": round(improved / total * 100.0, 2) if total else 0.0,
    }
