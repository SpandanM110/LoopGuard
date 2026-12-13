"""Verify staged publication bundles and publish to Hugging Face / Kaggle once authenticated."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "PUBLICATION_MANIFEST.json"
HF_DIR = ROOT / "huggingface_model"
KAGGLE_DATASET_DIR = ROOT / "kaggle_dataset"
KAGGLE_NOTEBOOK_DIR = ROOT / "kaggle_notebook"


def verify_staged_integrity() -> dict[str, object]:
    """Verify staged model, JSONL split counts, and SHA-256 digests against PUBLICATION_MANIFEST.json."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    model_file = HF_DIR / str(manifest["model_artifact"])
    if not model_file.exists():
        raise FileNotFoundError(f"Missing model artifact: {model_file}")
    actual_model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if actual_model_sha != manifest["model_sha256"]:
        raise ValueError(
            f"Model SHA-256 mismatch: expected {manifest['model_sha256']}, got {actual_model_sha}"
        )

    splits = manifest["dataset_splits"]
    for variant, items in splits.items():
        for split_name, spec in items.items():
            fp = KAGGLE_DATASET_DIR / variant / f"{split_name}.jsonl"
            if not fp.exists():
                raise FileNotFoundError(f"Missing staged dataset file: {fp}")
            actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            if actual_sha != spec["sha256"]:
                raise ValueError(f"Checksum mismatch for {fp}: {actual_sha} != {spec['sha256']}")
            count = sum(1 for line in fp.read_text(encoding="utf-8").splitlines() if line.strip())
            if count != spec["count"]:
                raise ValueError(f"Count mismatch for {fp}: {count} != {spec['count']}")

    print("[OK] All staged Hugging Face and Kaggle artifacts passed SHA-256 and split-count verification.")
    return manifest


def publish_huggingface(repo_id: str, private: bool = False) -> str:
    """Upload the verified Hugging Face model directory via huggingface_hub or fallback `hf` CLI."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        whoami = api.whoami()
        owner = repo_id if "/" in repo_id else f"{whoami['name']}/{repo_id}"
        api.create_repo(repo_id=owner, repo_type="model", exist_ok=True, private=private)
        api.upload_folder(
            folder_path=str(HF_DIR),
            repo_id=owner,
            repo_type="model",
            commit_message="Publish LoopGuard counterfactual recovery policy v1.2.0",
        )
        url = f"https://huggingface.co/{owner}"
    except ImportError:
        hf_bin = shutil.which("hf") or shutil.which("huggingface-cli")
        if hf_bin is None:
            raise RuntimeError(
                "Neither `huggingface_hub` nor `hf` CLI found in active environment."
            ) from None
        create_cmd = [hf_bin, "repo", "create", repo_id, "--type", "model", "--exist-ok"]
        if private:
            create_cmd.append("--private")
        subprocess.run(create_cmd, check=True)
        subprocess.run(
            [
                hf_bin,
                "upload",
                repo_id,
                str(HF_DIR),
                ".",
                "--repo-type",
                "model",
                "--commit-message",
                "Publish LoopGuard counterfactual recovery policy v1.2.0",
            ],
            check=True,
        )
        url = f"https://huggingface.co/{repo_id}"
    print(f"[PUBLISHED] Hugging Face model repo: {url}")
    return url


def publish_kaggle(dataset_slug: str, notebook_slug: str) -> tuple[str, str]:
    """Upload the verified Kaggle dataset and notebook using configured Kaggle credentials."""
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin is None:
        raise RuntimeError("`kaggle` CLI not found on PATH. Install with `pip install kaggle`.")
    cred_file = Path.home() / ".kaggle" / "kaggle.json"
    token_file = Path.home() / ".kaggle" / "access_token"
    has_env = bool(os.getenv("KAGGLE_API_TOKEN")) or bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    if not cred_file.exists() and not token_file.exists() and not has_env:
        raise RuntimeError(
            f"Missing Kaggle credentials ({token_file}, {cred_file}, or KAGGLE_API_TOKEN)."
        )

    ds_meta_path = KAGGLE_DATASET_DIR / "dataset-metadata.json"
    ds_meta = json.loads(ds_meta_path.read_text(encoding="utf-8"))
    ds_meta["id"] = dataset_slug
    ds_meta_path.write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")

    try:
        subprocess.run(
            [
                kaggle_bin,
                "datasets",
                "version",
                "-p",
                str(KAGGLE_DATASET_DIR),
                "-t",
                "-r",
                "zip",
                "-m",
                "v1.2.0 counterfactual & rule-imitation splits",
            ],
            check=True,
        )
    except subprocess.CalledProcessError:
        subprocess.run(
            [kaggle_bin, "datasets", "create", "-p", str(KAGGLE_DATASET_DIR), "-u", "-t", "-r", "zip"],
            check=True,
        )

    nb_meta_path = KAGGLE_NOTEBOOK_DIR / "kernel-metadata.json"
    nb_meta = json.loads(nb_meta_path.read_text(encoding="utf-8"))
    nb_meta["id"] = notebook_slug
    nb_meta["dataset_sources"] = [dataset_slug]
    nb_meta_path.write_text(json.dumps(nb_meta, indent=2) + "\n", encoding="utf-8")

    subprocess.run([kaggle_bin, "kernels", "push", "-p", str(KAGGLE_NOTEBOOK_DIR)], check=True)

    ds_url = f"https://www.kaggle.com/datasets/{dataset_slug}"
    nb_url = f"https://www.kaggle.com/code/{notebook_slug}"
    print(f"[PUBLISHED] Kaggle dataset : {ds_url}")
    print(f"[PUBLISHED] Kaggle notebook: {nb_url}")
    return ds_url, nb_url


def main() -> None:
    """CLI entrypoint for verification and controlled publication."""
    parser = argparse.ArgumentParser(description="Verify & publish LoopGuard Hugging Face / Kaggle bundles.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify local SHA-256 and counts.")
    parser.add_argument("--hf-repo", type=str, default=None, help="Target HF repo (e.g., SpandanM110/loopguard-recovery-policy).")
    parser.add_argument("--kaggle-dataset", type=str, default=None, help="Target Kaggle dataset slug (user/slug).")
    parser.add_argument("--kaggle-notebook", type=str, default=None, help="Target Kaggle notebook slug (user/slug).")
    parser.add_argument("--private", action="store_true", help="Create HF repo as private if requested.")
    args = parser.parse_args()

    manifest = verify_staged_integrity()
    if args.verify_only:
        return

    updated = False
    if args.hf_repo:
        manifest["huggingface_model_url"] = publish_huggingface(args.hf_repo, private=args.private)
        updated = True
    if args.kaggle_dataset and args.kaggle_notebook:
        ds_url, nb_url = publish_kaggle(args.kaggle_dataset, args.kaggle_notebook)
        manifest["kaggle_dataset_url"] = ds_url
        manifest["kaggle_notebook_url"] = nb_url
        updated = True
    if updated:
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Updated {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
