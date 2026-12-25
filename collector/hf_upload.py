"""Batch-upload parsed .jsonl.zst replay shards to a Hugging Face Dataset repo.

Used by GitHub Actions harvester (.github/workflows/harvest.yml) or manually.
Requires HF_TOKEN and HF_DATASET_REPO env vars (or --repo flag).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.hf_sync import ensure_repo, list_shards, upload_folder_to_hf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", ""))
    ap.add_argument("--private", action="store_true", default=False)
    ap.add_argument("--path-in-repo", default="shards")
    ap.add_argument("--msg", default="harvest batch")
    args = ap.parse_args()

    if not args.repo:
        print("Missing --repo or HF_DATASET_REPO env var", file=sys.stderr)
        return 1

    sdir = Path(args.shards_dir)
    local_files = sorted(sdir.glob("*.jsonl.zst"))
    if not local_files:
        print("No .jsonl.zst files to upload.")
        return 0

    ensure_repo(args.repo, repo_type="dataset", private=args.private)
    existing = set(Path(p).name for p in list_shards(args.repo, prefix=f"{args.path_in_repo}/"))
    new_files = [p for p in local_files if p.name not in existing]
    print(f"[hf-upload] {len(new_files)} new shards ({len(local_files) - len(new_files)} already on HF)")
    if not new_files:
        return 0

    upload_folder_to_hf(
        local_dir=sdir,
        repo_id=args.repo,
        path_in_repo=args.path_in_repo,
        repo_type="dataset",
        commit_message=f"{args.msg}: {len(new_files)} shards",
    )
    print(f"[hf-upload] uploaded to https://huggingface.co/datasets/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
