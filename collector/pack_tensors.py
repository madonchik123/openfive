"""Convert `.jsonl.zst` replay shards into ultra-fast binary `.npz` tensor shards (OpenFive v3).

Upgrades vs v2 packer:
  - Uses `iter_hero_sequences` so every sequence is ONE hero in chronological time order
    (real LSTM memory for fog-of-war chasing & cooldown tracking!).
  - Stores v3 Fog-of-War & precision labels (`y_local_sub`, `y_enemy_fog_grid`,
    `y_enemy_fog_delta`, `y_enemy_fog_mask`, `y_macro_wp`, `y_death_10s`).
  - Defaults to `np.savez_compressed` (shrinks shards ~10-15x on HF/Colab/Kaggle disk!).
  - Can write to `tensors_v3/` on HF so existing v2 `tensors/` stays untouched.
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
from src.training.dataset import OBS_KEYS, iter_hero_sequences
from src.training.hf_sync import download_shard, list_shards, upload_folder_to_hf


def pack_one(
    src_path: Path,
    out_path: Path,
    vocab: GameVocab,
    seq_len: int = 16,
    compress: bool = True,
) -> tuple[bool, str]:
    try:
        buf: dict[str, list] = {}
        n_seq = 0
        for chunk in iter_hero_sequences(src_path, vocab, seq_len=seq_len, winning_only=False, simulate_fog=True):
            for k in OBS_KEYS:
                stacked = np.stack([c["obs"][k] for c in chunk], axis=0)
                if stacked.dtype == np.float32:
                    stacked = stacked.astype(np.float16)
                elif stacked.dtype == np.int64:
                    stacked = stacked.astype(np.int16)
                buf.setdefault(k, []).append(stacked)
            for lbl_k in ("y_action", "y_ab_slot", "y_item_slot", "y_target", "y_local", "y_global", "y_buy", "y_macro_wp"):
                buf.setdefault(lbl_k, []).append(np.array([c[lbl_k] for c in chunk], dtype=np.int16))
            buf.setdefault("y_win", []).append(np.array([c["y_win"] for c in chunk], dtype=np.float16))
            buf.setdefault("y_death_10s", []).append(np.array([c["y_death_10s"] for c in chunk], dtype=np.float16))
            buf.setdefault("y_local_sub", []).append(np.stack([c["y_local_sub"] for c in chunk], axis=0).astype(np.float16))
            buf.setdefault("y_enemy_fog_grid", []).append(np.stack([c["y_enemy_fog_grid"] for c in chunk], axis=0).astype(np.int16))
            buf.setdefault("y_enemy_fog_delta", []).append(np.stack([c["y_enemy_fog_delta"] for c in chunk], axis=0).astype(np.float16))
            buf.setdefault("y_enemy_fog_mask", []).append(np.stack([c["y_enemy_fog_mask"] for c in chunk], axis=0).astype(bool))
            n_seq += 1

        if n_seq == 0:
            return False, "0 sequences"
        arrays = {k: np.stack(v, axis=0) for k, v in buf.items()}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Note: np.savez* auto-appends ".npz" if the path does not end with ".npz"!
        tmp = out_path.parent.parent / f"{out_path.stem}.tmp.npz"
        if compress:
            np.savez_compressed(tmp, **arrays)
        else:
            np.savez(tmp, **arrays)
        os.replace(tmp, out_path)
        mb = out_path.stat().st_size / (1024 * 1024)
        return True, f"{n_seq} hero-seqs ({mb:.1f} MB)"
    except Exception as exc:
        return False, str(exc)[:140]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", "madonchik123/openfive-replays"))
    ap.add_argument("--out-prefix", default="tensors_v3", help="HF folder prefix (tensors_v3 keeps v2 safe!)")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--upload-every", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--uncompressed", action="store_true")
    args = ap.parse_args()

    vocab = GameVocab.load(ROOT / "data" / "mappings" / "vocab_v1.npz")
    all_raw = list_shards(args.repo, prefix="shards/", suffix=".jsonl.zst")
    existing_t = {
        Path(p).stem for p in list_shards(args.repo, prefix=f"{args.out_prefix}/", suffix=".npz")
    }
    mine = all_raw[args.shard_idx :: args.num_shards]
    if args.limit > 0:
        mine = mine[: args.limit]
    todo = [rel for rel in mine if Path(rel).name.replace(".jsonl.zst", "") not in existing_t]
    print(f"[pack-v3 {args.shard_idx}/{args.num_shards}] out={args.out_prefix}/ total={len(mine)} todo={len(todo)}", flush=True)
    if not todo:
        return 0

    tmp_root = Path(tempfile.mkdtemp(prefix="of_pack_"))
    out_dir = tmp_root / args.out_prefix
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
                    path_in_repo=args.out_prefix,
                    repo_type="dataset",
                    commit_message=f"pack {args.out_prefix} worker {args.shard_idx} (+{len(files)})",
                )
                for f in files:
                    f.unlink(missing_ok=True)
                print(f"[pack-v3 {args.shard_idx}] uploaded {len(files)} shards -> {args.out_prefix}/", flush=True)
                return
            except Exception as exc:
                print(f"[pack-v3 {args.shard_idx}] upload retry {attempt+1}: {exc}", flush=True)
                time.sleep(5 * (attempt + 1))

    ok = fail = pending = 0
    t0 = time.monotonic()

    def run_one(rel: str):
        stem = Path(rel).name.replace(".jsonl.zst", "")
        local_zst = download_shard(args.repo, rel, cache_dir=str(cache_dir)).resolve()
        out_npz = out_dir / f"{stem}.npz"
        try:
            res = pack_one(local_zst, out_npz, vocab, seq_len=args.seq_len, compress=not args.uncompressed)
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
                print(f"[pack-v3 {args.shard_idx}] fail {stem}: {msg}", flush=True)
            if idx % 10 == 0 or idx == len(todo):
                print(f"[pack-v3 {args.shard_idx}] {idx}/{len(todo)} ok={ok} fail={fail} ({(time.monotonic()-t0)/60:.1f}m)", flush=True)
            if pending >= args.upload_every:
                flush()
                pending = 0
    flush()
    print(f"[pack-v3 {args.shard_idx}] DONE ok={ok} fail={fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
