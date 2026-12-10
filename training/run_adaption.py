"""Upload LoopGuard dataset to Adaption Adaptive Data and launch AutoScientist SFT."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from adaption import Adaption


def build_instruction_jsonl(
    src_path: str | Path = "data/processed/adaption_train.jsonl",
    dst_path: str | Path = "data/processed/adaption_sft_flat.jsonl",
) -> Path:
    """Convert chat-formatted Adaption JSONL into flat prompt/completion JSONL for upload."""
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            msgs = rec["messages"]
            sys_msg = msgs[0]["content"]
            user_msg = msgs[1]["content"]
            assistant_msg = msgs[2]["content"]
            fout.write(
                json.dumps(
                    {
                        "prompt": f"{sys_msg}\n\n{user_msg}",
                        "completion": assistant_msg,
                    }
                )
                + "\n"
            )
    return dst


def upload_and_launch_autoscientist(
    dataset_path: str | Path = "data/processed/adaption_sft_flat.jsonl",
    model: str = "Qwen/Qwen3.5-2B",
    launch_training: bool = True,
    max_iterations: int = 3,
    target_win_rate: float = 0.85,
    dataset_id: str | None = None,
    processing_mode: str = "raw",
    out_meta: str | Path = "models/adaption_run.json",
) -> dict[str, Any]:
    """Upload dataset to Adaption (or reuse dataset_id) and optionally launch AutoScientist SFT."""
    load_dotenv()
    client = Adaption()

    flat_path = build_instruction_jsonl(dst_path=dataset_path)
    if dataset_id is None:
        upload_res = client.datasets.upload_file(
            str(flat_path),
            name=f"loopguard-recovery-sft-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M')}",
            processing_mode=processing_mode,  # type: ignore[arg-type]
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        dataset_id = upload_res.dataset_id

    run_info: dict[str, Any] = {
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "dataset_file": str(flat_path),
        "model": model,
        "autoscientist_run_id": None,
        "autoscientist_status": "not_launched",
    }

    if launch_training:
        status_obj = client.datasets.get_status(dataset_id)
        if getattr(status_obj, "status", None) not in ("ready", "succeeded"):
            print(f"Waiting for dataset {dataset_id} (current status: {getattr(status_obj, 'status', 'unknown')})...")
            client.datasets.wait_for_completion(dataset_id)

        run = client.autoscientist.create(
            dataset_id=dataset_id,
            model=model,
            training_method="instruction",
            max_iterations=max_iterations,
            target_win_rate=target_win_rate,
        )
        run_info["autoscientist_run_id"] = getattr(run, "run_id", None) or getattr(run, "id", None)
        run_info["autoscientist_status"] = getattr(run, "status", "submitted")

    out_path = Path(out_meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    return run_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload LoopGuard dataset and launch AutoScientist.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--dataset-id", type=str, default=None)
    parser.add_argument("--processing-mode", type=str, default="raw", choices=["raw", "adapt"])
    parser.add_argument("--upload-only", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--target-win-rate", type=float, default=0.85)
    args = parser.parse_args()

    info = upload_and_launch_autoscientist(
        model=args.model,
        launch_training=not args.upload_only,
        max_iterations=args.max_iterations,
        target_win_rate=args.target_win_rate,
        dataset_id=args.dataset_id,
        processing_mode=args.processing_mode,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
