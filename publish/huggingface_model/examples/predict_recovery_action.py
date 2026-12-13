"""Minimal reproducible inference example for LoopGuard's published recovery-policy model.

Canonical feature construction lives in:
https://github.com/SpandanM110/LoopGuard/blob/main/loopguard/policy/model_policy.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def _canonical_feature_row(task: str, features_payload: dict[str, Any]) -> dict[str, Any]:
    """Build the canonical feature row using LoopGuard's repository implementation when importable."""
    repo_root = Path(__file__).resolve().parents[3]
    if repo_root.exists() and str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    try:
        from loopguard.policy.model_policy import build_feature_row
        from loopguard.schemas import ProgressFeatures

        feats = ProgressFeatures.model_validate(features_payload)
        return build_feature_row(task, feats)
    except ImportError:
        last_err = features_payload.get("last_error") or "none"
        last_risk = features_payload["last_risk_level"]
        return {
            "text": f"{task} | error={last_err} | risk={last_risk}",
            "repeated_action_count": features_payload["repeated_action_count"],
            "identical_argument_ratio": features_payload["identical_argument_ratio"],
            "identical_observation_ratio": features_payload["identical_observation_ratio"],
            "unique_observation_count": features_payload["unique_observation_count"],
            "progress_trend": features_payload["progress_trend"],
            "consecutive_errors": features_payload["consecutive_errors"],
            "steps_since_progress": features_payload["steps_since_progress"],
            "remaining_budget": features_payload["remaining_budget"],
            "tool_switch_count": features_payload["tool_switch_count"],
            "intervention_count": features_payload["intervention_count"],
            "task_completion_signal": int(features_payload["task_completion_signal"]),
            "same_tool_different_args_count": features_payload["same_tool_different_args_count"],
            "is_destructive": int(last_risk == "destructive"),
        }


def main() -> None:
    """Verify artifact checksum, build a ProgressFeatures row, and predict a recovery action."""
    root = Path(__file__).resolve().parent.parent
    model_path = root / "loopguard_policy_v1.joblib"
    metadata = json.loads((root / "model_metadata.json").read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual_sha != metadata["artifact_sha256"]:
        raise ValueError("Model checksum verification failed; refusing to deserialize untrusted artifact.")

    pipeline = joblib.load(model_path)

    # Example derived directly from held-out counterfactual test record lg_002041
    task = "Retrieve all active customer records (batch 60)"
    features_payload = {
        "repeated_action_count": 0,
        "identical_argument_ratio": 1.0,
        "identical_observation_ratio": 1.0,
        "unique_observation_count": 1,
        "progress_trend": 20.0,
        "consecutive_errors": 0,
        "steps_since_progress": 0,
        "remaining_budget": 9,
        "tool_switch_count": 0,
        "intervention_count": 0,
        "task_completion_signal": False,
        "last_error": None,
        "last_risk_level": "low",
        "same_tool_different_args_count": 0,
    }
    feature_row = _canonical_feature_row(task, features_payload)
    df = pd.DataFrame([feature_row])

    probs = pipeline.predict_proba(df)[0]
    classes = [str(c) for c in pipeline.classes_]
    ranked = sorted(zip(classes, probs, strict=True), key=lambda item: item[1], reverse=True)
    print(f"Predicted recovery action: {ranked[0][0]} (confidence={ranked[0][1]:.4f})")
    print("Class probabilities:", {cls_name: round(float(prob), 4) for cls_name, prob in ranked})


if __name__ == "__main__":
    main()
