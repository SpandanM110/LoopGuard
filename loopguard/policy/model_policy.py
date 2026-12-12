"""Learned recovery-policy model wrapper for LoopGuard runtime inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from loopguard.policy.interface import RecoveryPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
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
        "text": f"{task} | error={features.last_error or 'none'} | risk={features.last_risk_level}",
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

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        confidence_threshold: float = 0.55,
        fallback_policy: RecoveryPolicy | None = None,
        expected_sha256: str | None = None,
        verify_integrity: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at {self.model_path}. "
                "Run `python -m training.train` first."
            )
        self.confidence_threshold = confidence_threshold
        self.fallback_policy: RecoveryPolicy = fallback_policy or RuleBasedPolicy()
        self.model_version = "1.2.0"
        meta_sha256: str | None = None
        candidates = [
            self.model_path.parent / f"{self.model_path.stem}_metadata.json",
            self.model_path.parent / f"{self.model_path.stem.removeprefix('loopguard_').removesuffix('_v1')}_metadata.json",
            self.model_path.parent / "model_metadata.json",
        ]
        meta_path = next((p for p in candidates if p.exists()), self.model_path.parent / "model_metadata.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    raise ValueError("Metadata JSON must be an object")
                meta_artifact = meta.get("artifact_path")
                same_artifact = (
                    meta_artifact is None
                    or Path(str(meta_artifact).replace("\\", "/")).name == self.model_path.name
                )
                if same_artifact:
                    self.model_version = str(meta.get("model_version", self.model_version))
                    meta_sha256 = meta.get("artifact_sha256")
            except Exception as exc:
                if verify_integrity:
                    raise ValueError(f"Invalid model metadata at {meta_path}: {exc}") from exc
        target_hash = expected_sha256 or (meta_sha256 if verify_integrity and meta_sha256 is not None else None)
        if target_hash is not None:
            actual_hash = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
            if actual_hash != target_hash:
                raise ValueError(
                    f"Model artifact integrity mismatch for {self.model_path}: "
                    f"expected {target_hash}, got {actual_hash}"
                )
        self.artifact_sha256 = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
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
        ranked = sorted(zip(classes, probs, strict=True), key=lambda pair: pair[1], reverse=True)
        chosen_action: RecoveryAction = "STOP"
        chosen_conf = 0.0
        for cls_name, prob in ranked:
            if cls_name in available_actions:
                chosen_action = cls_name  # type: ignore[assignment]
                chosen_conf = float(prob)
                break

        recent_steps = [ev.step for ev in trajectory.events[-2:]] if trajectory.events else []
        constraints = ["available_actions", f"confidence>={self.confidence_threshold:.2f}"]
        if chosen_conf < self.confidence_threshold:
            fb = self.fallback_policy.decide(
                task=task,
                trajectory=trajectory,
                features=features,
                available_actions=available_actions,
            )
            return RecoveryDecision(
                action=fb.action,
                confidence=fb.confidence,
                reason=f"OOD/low-confidence fallback ({chosen_conf:.2f} < {self.confidence_threshold:.2f}): {fb.reason}",
                evidence_steps=recent_steps or fb.evidence_steps,
                suggested_arguments=fb.suggested_arguments,
                suggested_tool=fb.suggested_tool,
                policy_name="learned_model_policy",
                policy_version=self.model_version,
                fallback_used=True,
                constraints_checked=constraints + ["ood_rule_fallback"],
            )

        reason = (
            f"Learned policy v{self.model_version} selected {chosen_action} "
            f"(confidence={chosen_conf:.2f}, steps_since_progress={features.steps_since_progress}, "
            f"repeated={features.repeated_action_count}, errors={features.consecutive_errors})."
        )
        return RecoveryDecision(
            action=chosen_action,
            confidence=round(chosen_conf, 4),
            reason=reason,
            evidence_steps=recent_steps,
            policy_name="learned_model_policy",
            policy_version=self.model_version,
            fallback_used=False,
            constraints_checked=constraints,
        )
