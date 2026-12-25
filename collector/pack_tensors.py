"""Convert `.jsonl.zst` replay shards into ultra-fast binary `.npz` tensor shards.

Loading a `.jsonl.zst` shard in Python takes ~17-33s of CPU JSON parsing.
Loading a packed binary `.npz` shard takes ~0.1s (200x faster!), keeping Colab T4 /
Kaggle 2xT4 / A100 GPUs pegged near 90-95% utilization.

Saves BOTH winning & losing teams with `y_win` (0/1) so:
  - win_prob head learns real calibrated win probability (not constant 1.0!)
  - trainer can apply win-weighted Behavioral Cloning (higher weight on winning side!)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.game_vocab import GameVocab
from src.training.dataset import iter_shard_samples
from src.training.hf_sync import download_shard, list_shards, upload_folder_to_hf


def pack_one(src_path: Path, out_path: Path, vocab: GameVocab, seq_len: int = 16) -> tuple[bool, str]:
    try:
        chunk: list[dict] = []
        buf: dict[str, list] = {}
        n_seq = 0
        for sample in iter_shard_samples(src_path, vocab, winning_only=False):
            chunk.append(sample)
            if len(chunk) == seq_len:
                for k, arr in chunk[0]["obs"].items():
                    stacked = np.stack([c["obs"][k] for c in chunk], axis=0)
                    if stacked.dtype == np.float32:
                        stacked = stacked.astype(np.float16)
                    elif stacked.dtype == np.int64:
                        stacked = stacked.astype(np.int16)
                    buf.setdefault(k, []).append(stacked)
                for lbl_k in ("y_action", "y_ab_slot", "y_item_slot", "y_target", "y_local", "y_global", "y_buy"):
                    buf.setdefault(lbl_k, []).append(np.array([c[lbl_k] for c in chunk], dtype=np.int16))
                buf.setdefault("y_win", []).append(np.array([c["y_win"] for c in chunk], dtype=np.float16))
                chunk.clear()
                n_seq += 1

        if n_seq == 0:
            return False, "0 sequences"
        arrays = {k: np.stack(v, axis=0) for k, v in buf.items()}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)  # uncompressed inside or use savez_compressed; savez is 10x faster to load!
        os.replace(tmp, out_path)
        mb = out_path.stat().st_size / (1024 * 1024)
        return True, f"{n_seq} seqs ({mb:.1f} MB)"
    except Exception as exc:
        return False, str(exc)[:140]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", "madonchik123/openfive-replays"))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--upload-every", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    vocab = GameVocab.load(ROOT / "data" / "mappings" / "vocab_v1.npz")
    all_raw = list_shards(args.repo, prefix="shards/", suffix=".jsonl.zst")
    existing_t = {
        Path(p).stem for p in list_shards(args.repo, prefix="tensors/", suffix=".npz")
    }
    mine = all_raw[args.shard_idx :: args.num_shards]
    if args.limit > 0:
        mine = mine[: args.limit]
    todo = [rel for rel in mine if Path(rel).name.replace(".jsonl.zst", "") not in existing_t]
    print(f"[pack {args.shard_idx}/{args.num_shards}] total={len(mine)} todo={len(todo)} already_packed={len(mine)-len(todo)}", flush=True)
    if not todo:
        return 0

    tmp_root = Path(tempfile.mkdtemp(prefix="of_pack_"))
    out_dir = tmp_root / "tensors"
    cache_dir = tmp_root / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def flush() -> None:
        files = list(out_dir.glob("*.npz"))
        if not files:
            return
        for attempt in range(3):
            try:
                upload_folder_to_hf(
                    local_dir=out_dir,
                    repo_id=args.repo,
                    path_in_repo="tensors",
                    repo_type="dataset",
                    commit_message=f"pack tensors worker {args.shard_idx} (+{len(files)})",
                )
                for f in files:
                    f.unlink(missing_ok=True)
                print(f"[pack {args.shard_idx}] uploaded {len(files)} tensor shards -> HF", flush=True)
                return
            except Exception as exc:
                print(f"[pack {args.shard_idx}] upload retry {attempt+1}: {exc}", flush=True)
                time.sleep(5 * (attempt + 1))

    ok = fail = pending = 0
    t0 = time.monotonic()

    def run_one(rel: str):
        stem = Path(rel).name.replace(".jsonl.zst", "")
        local_zst = download_shard(args.repo, rel, cache_dir=str(cache_dir)).resolve()
        out_npz = out_dir / f"{stem}.npz"
        try:
            res = pack_one(local_zst, out_npz, vocab, seq_len=args.seq_len)
        finally:
            try:
                local_zst.unlink(missing_ok=True)
            except OSError:
                pass
        return stem, res

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, rel) for rel in todo]
        for idx, fut in enumerate(cf.as_completed(futs), 1):
            stem, (success, msg) = fut.result()
            if success:
                ok += 1
                pending += 1
            else:
                fail += 1
                print(f"[pack {args.shard_idx}] fail {stem}: {msg}", flush=True)
            if idx % 10 == 0 or idx == len(todo):
                print(f"[pack {args.shard_idx}] {idx}/{len(todo)} ok={ok} fail={fail} ({(time.monotonic()-t0)/60:.1f}m)", flush=True)
            if pending >= args.upload_every:
                flush()
                pending = 0
    flush()
    print(f"[pack {args.shard_idx}] DONE ok={ok} fail={fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
