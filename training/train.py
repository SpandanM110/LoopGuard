"""Train the LoopGuard custom recovery-policy model on generated JSONL data."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from loopguard.policy.model_policy import build_feature_row
from loopguard.schemas import ProgressFeatures

NUMERIC_COLS = [
    "repeated_action_count",
    "identical_argument_ratio",
    "identical_observation_ratio",
    "unique_observation_count",
    "progress_trend",
    "consecutive_errors",
    "steps_since_progress",
    "remaining_budget",
    "tool_switch_count",
    "intervention_count",
    "task_completion_signal",
    "same_tool_different_args_count",
    "is_destructive",
]


def load_jsonl_as_dataframe(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Load canonical LoopGuard JSONL into model feature DataFrame and target labels."""
    rows: list[dict[str, Any]] = []
    labels: list[str] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            feats = ProgressFeatures.model_validate(rec["features"])
            rows.append(build_feature_row(rec["task"], feats))
            labels.append(rec["target_action"])
    return pd.DataFrame(rows), labels


def train_model(
    data_dir: str | Path = "data",
    model_out: str | Path = "models/loopguard_policy_v1.joblib",
    metadata_out: str | Path = "models/model_metadata.json",
    prefix: str = "",
) -> dict[str, Any]:
    """Train and save the versioned LoopGuard recovery-policy model."""
    start = time.perf_counter()
    base = Path(data_dir)
    X_train, y_train = load_jsonl_as_dataframe(base / f"{prefix}train.jsonl")
    X_val, y_val = load_jsonl_as_dataframe(base / f"{prefix}validation.jsonl")

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=128, ngram_range=(1, 2)), "text"),
            ("num", StandardScaler(), NUMERIC_COLS),
        ],
        sparse_threshold=0.0,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    max_depth=6,
                    learning_rate=0.08,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    val_preds = pipeline.predict(X_val)
    val_acc = float(accuracy_score(y_val, val_preds))
    duration = round(time.perf_counter() - start, 3)

    out_path = Path(model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_path)

    metadata = {
        "model_version": "1.2.0",
        "model_type": "HistGradientBoostingClassifier + TF-IDF (Counterfactual Outcome-Supervised)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_duration_sec": duration,
        "train_examples": len(y_train),
        "validation_examples": len(y_val),
        "validation_accuracy": round(val_acc, 4),
        "classes": list(pipeline.classes_),
        "artifact_path": str(out_path),
        "artifact_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    Path(metadata_out).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Trained {metadata['model_type']} in {duration}s | Validation Accuracy: {val_acc:.4f}")
    print("\nValidation Classification Report:")
    print(classification_report(y_val, val_preds, zero_division=0))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LoopGuard recovery-policy model.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model-out", type=str, default="models/loopguard_policy_v1.joblib")
    parser.add_argument("--metadata-out", type=str, default="models/model_metadata.json")
    parser.add_argument("--prefix", type=str, default="")
    args = parser.parse_args()
    train_model(args.data_dir, args.model_out, args.metadata_out, prefix=args.prefix)


if __name__ == "__main__":
    main()
