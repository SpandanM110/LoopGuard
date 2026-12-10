"""Reproducible leave-one-family-out and confidence calibration evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from loopguard.policy.model_policy import build_feature_row
from loopguard.schemas import ProgressFeatures
from training.train import NUMERIC_COLS


def _load_records(paths: tuple[str, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def _to_df(records: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    labels = []
    for rec in records:
        feats = ProgressFeatures.model_validate(rec["features"])
        rows.append(build_feature_row(rec["task"], feats))
        labels.append(rec["target_action"])
    return pd.DataFrame(rows), labels


def _make_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=128, ngram_range=(1, 2)), "text"),
            ("num", StandardScaler(), NUMERIC_COLS),
        ],
        sparse_threshold=0.0,
    )
    return Pipeline(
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


def run_lofo_and_calibration(
    out_path: str | Path = "benchmarks/results/leave_one_family_out.json",
    confidence_threshold: float = 0.55,
) -> dict[str, Any]:
    train_val = _load_records(("data/train.jsonl", "data/validation.jsonl"))
    test_recs = _load_records(("data/test.jsonl",))
    families = sorted({r["scenario_family"] for r in train_val + test_recs})

    per_family: dict[str, dict[str, Any]] = {}
    accs: list[float] = []

    for held in families:
        tr = [r for r in train_val if r["scenario_family"] != held]
        te = [r for r in test_recs if r["scenario_family"] == held]
        if not te:
            continue
        X_tr, y_tr = _to_df(tr)
        X_te, y_te = _to_df(te)
        pipe = _make_pipeline()
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)
        preds = pipe.predict(X_te)
        max_confs = np.max(probs, axis=1)
        acc = float(accuracy_score(y_te, preds))
        accs.append(acc)
        per_family[held] = {
            "train_examples": len(tr),
            "test_examples": len(te),
            "accuracy": round(acc, 4),
            "mean_confidence": round(float(np.mean(max_confs)), 4),
            "low_confidence_rate": round(float(np.mean(max_confs < confidence_threshold)), 4),
        }

    macro_lofo_acc = round(float(np.mean(accs)), 4) if accs else 0.0
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "confidence_threshold": confidence_threshold,
        "num_families": len(per_family),
        "macro_leave_one_family_out_accuracy": macro_lofo_acc,
        "per_family": per_family,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_lofo_and_calibration()
    print(f"Macro LOFO accuracy across {res['num_families']} families: {res['macro_leave_one_family_out_accuracy']:.4f}")
    for fam, stats in res["per_family"].items():
        print(
            f"  {fam}: acc={stats['accuracy']:.4f}, "
            f"mean_conf={stats['mean_confidence']:.4f}, "
            f"low_conf_rate={stats['low_confidence_rate']:.4f} (n={stats['test_examples']})"
        )
