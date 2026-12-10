"""Learned recovery-policy model wrapper for LoopGuard runtime inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from loopguard.policy.interface import RecoveryPolicy
from loopguard.schemas import (
    ProgressFeatures,
    RecoveryAction,
    RecoveryDecision,
    Trajectory,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "loopguard_policy_v1.joblib"


def build_feature_row(task: str, features: ProgressFeatures) -> dict[str, Any]:
    """Convert task text and ProgressFeatures into a flat model input dict.

    Intentionally excludes scenario_family and split_group to prevent leakage.
    """
    return {
        "text": f"{task} | tool={features.last_tool_name} | error={features.last_error or 'none'} | risk={features.last_risk_level}",
        "repeated_action_count": features.repeated_action_count,
        "identical_argument_ratio": features.identical_argument_ratio,
        "identical_observation_ratio": features.identical_observation_ratio,
        "unique_observation_count": features.unique_observation_count,
        "progress_trend": features.progress_trend,
        "consecutive_errors": features.consecutive_errors,
        "steps_since_progress": features.steps_since_progress,
        "remaining_budget": features.remaining_budget,
        "tool_switch_count": features.tool_switch_count,
        "intervention_count": features.intervention_count,
        "task_completion_signal": int(features.task_completion_signal),
        "same_tool_different_args_count": features.same_tool_different_args_count,
        "is_destructive": int(features.last_risk_level == "destructive"),
    }


class LearnedModelPolicy(RecoveryPolicy):
    """Runtime inference wrapper for the trained LoopGuard recovery-policy model."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at {self.model_path}. "
                "Run `python -m training.train` first."
            )
        self.pipeline = joblib.load(self.model_path)

    def decide(
        self,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
    ) -> RecoveryDecision:
        import pandas as pd

        row = build_feature_row(task, features)
        df = pd.DataFrame([row])

        probs = self.pipeline.predict_proba(df)[0]
        classes: list[str] = list(self.pipeline.classes_)

        # Rank predictions by probability and pick the highest-scoring allowed action
        ranked = sorted(zip(classes, probs), key=lambda pair: pair[1], reverse=True)
        chosen_action: RecoveryAction = "STOP"
        chosen_conf = 0.0
        for cls_name, prob in ranked:
            if cls_name in available_actions:
                chosen_action = cls_name  # type: ignore[assignment]
                chosen_conf = float(prob)
                break

        recent_steps = [ev.step for ev in trajectory.events[-2:]] if trajectory.events else []
        reason = (
            f"Learned policy selected {chosen_action} "
            f"(confidence={chosen_conf:.2f}, steps_since_progress={features.steps_since_progress}, "
            f"repeated={features.repeated_action_count}, errors={features.consecutive_errors})."
        )
        return RecoveryDecision(
            action=chosen_action,
            confidence=round(chosen_conf, 4),
            reason=reason,
            evidence_steps=recent_steps,
            policy_name="learned_model_policy",
        )
