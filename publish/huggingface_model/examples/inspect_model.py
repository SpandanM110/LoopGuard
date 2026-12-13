"""Verify SHA-256 integrity and inspect the published LoopGuard recovery-policy artifact."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib


def main() -> None:
    """Validate artifact checksum against model_metadata.json and print pipeline details."""
    root = Path(__file__).resolve().parent.parent
    model_path = root / "loopguard_policy_v1.joblib"
    meta_path = root / "model_metadata.json"

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    expected_sha256 = metadata["artifact_sha256"]
    if actual_sha256 != expected_sha256:
        raise ValueError(f"Checksum mismatch: expected {expected_sha256}, got {actual_sha256}")

    pipeline = joblib.load(model_path)
    print(f"Model version : {metadata['model_version']}")
    print(f"Model type    : {metadata['model_type']}")
    print(f"Artifact bytes: {model_path.stat().st_size}")
    print(f"SHA-256 match : {actual_sha256}")
    print(f"Pipeline steps: {[name for name, _ in pipeline.steps]}")
    print(f"Learned classes ({len(pipeline.classes_)}): {list(pipeline.classes_)}")
    print("Note: Runtime supports 6 recovery actions; STOP is enforced at controller/validator level.")


if __name__ == "__main__":
    main()
