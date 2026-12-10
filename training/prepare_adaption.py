"""Export canonical LoopGuard datasets into Adaption SFT instruction/completion JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are LoopGuard, an adaptive runtime recovery policy for AI agents. "
    "Given a task objective, recent tool trajectory, progress features, and available actions, "
    "return a JSON object with keys: action, confidence, reason, evidence_steps."
)


def format_adaption_example(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a canonical LoopGuard JSONL record into chat SFT format."""
    user_payload = {
        "task": record["task"],
        "trajectory": record["trajectory"][-5:],
        "features": record["features"],
        "available_actions": record["available_actions"],
    }
    assistant_payload = {
        "action": record["target_action"],
        "confidence": 0.95,
        "reason": record["reason"],
        "evidence_steps": [step["step"] for step in record["trajectory"][-2:]],
    }
    return {
        "example_id": record["example_id"],
        "split_group": record["split_group"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload)},
            {"role": "assistant", "content": json.dumps(assistant_payload)},
        ],
    }


def export_adaption_splits(data_dir: str | Path = "data") -> dict[str, int]:
    """Convert train, validation, and test JSONL files into Adaption SFT format."""
    base = Path(data_dir)
    processed = base / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    for split in ("train", "validation", "test"):
        src = base / f"{split}.jsonl"
        dst = processed / f"adaption_{split}.jsonl"
        written = 0
        with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
            for line in fin:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                fout.write(json.dumps(format_adaption_example(rec)) + "\n")
                written += 1
        counts[split] = written

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Adaption SFT datasets.")
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()
    counts = export_adaption_splits(args.data_dir)
    print(f"Exported Adaption SFT splits: {counts}")


if __name__ == "__main__":
    main()
