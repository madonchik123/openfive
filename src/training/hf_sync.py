"""Hugging Face Hub sync helper for OpenFive datasets & smart-save checkpoints.

Works identically from:
  - Local PC (HF_TOKEN env var or `huggingface-cli login`)
  - GitHub Actions (secrets.HF_TOKEN)
  - Kaggle Notebooks (Kaggle Secrets -> HF_TOKEN)
  - Google Colab (Colab Secrets / Drive -> HF_TOKEN)
  - Modal (modal.Secret -> HF_TOKEN)

Never prints or logs token values.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def _require_hf():
    try:
        from huggingface_hub import HfApi, hf_hub_download, list_repo_files  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Install huggingface_hub first: pip install huggingface_hub"
        ) from exc
    token = os.environ.get("HF_TOKEN") or None
    return HfApi(token=token), hf_hub_download, list_repo_files, token


def ensure_repo(repo_id: str, repo_type: str = "dataset", private: bool = True) -> None:
    api, _, _, _ = _require_hf()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)


def list_shards(repo_id: str, prefix: str = "shards/", suffix: str = ".jsonl.zst") -> list[str]:
    _, _, list_repo_files, token = _require_hf()
    files = list_repo_files(repo_id=repo_id, repo_type="dataset", token=token)
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(suffix))


def upload_folder_to_hf(
    local_dir: str | Path,
    repo_id: str,
    path_in_repo: str,
    repo_type: str = "dataset",
    commit_message: str = "openfive sync",
) -> None:
    api, _, _, _ = _require_hf()
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=path_in_repo,
        commit_message=commit_message,
    )


def upload_file_to_hf(
    local_path: str | Path,
    repo_id: str,
    path_in_repo: str,
    repo_type: str = "dataset",
    commit_message: str = "openfive file upload",
) -> None:
    api, _, _, _ = _require_hf()
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )


def download_shard(repo_id: str, filename: str, cache_dir: Optional[str | Path] = None) -> Path:
    _, hf_hub_download, _, token = _require_hf()
    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        token=token,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    return Path(local)


def download_latest_checkpoint(
    repo_id: str,
    run_id: str,
    local_run_dir: str | Path,
    repo_type: str = "dataset",
) -> bool:
    """Downloads latest.json + its referenced step folder from HF Hub into local_run_dir."""
    import json
    from huggingface_hub import snapshot_download  # type: ignore

    _, _, list_repo_files, token = _require_hf()
    prefix = f"checkpoints/{run_id}/"
    try:
        files = list_repo_files(repo_id=repo_id, repo_type=repo_type, token=token)
    except Exception:
        return False

    latest_rel = f"{prefix}latest.json"
    if latest_rel not in files:
        return False

    out_dir = Path(local_run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, hf_hub_download, _, _ = _require_hf()
    latest_path = hf_hub_download(
        repo_id=repo_id,
        filename=latest_rel,
        repo_type=repo_type,
        token=token,
    )
    ptr = json.loads(Path(latest_path).read_text(encoding="utf-8"))
    step_dir = ptr.get("latest_dir", "")
    if not step_dir:
        return False

    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        token=token,
        allow_patterns=[f"{prefix}latest.json", f"{prefix}{step_dir}/*", f"{prefix}best/*"],
        local_dir=str(out_dir.parent.parent if out_dir.parent.name == "checkpoints" else out_dir),
    )
    return (out_dir / "latest.json").exists()
