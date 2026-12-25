"""High-throughput parallel replay worker for GitHub Actions (128-way with 16x8 matrix).

- Concurrent ThreadPoolExecutor downloads + Rust extract-v2 parses + zstd(level=3)
- Deletes every raw .dem.bz2 and uncompressed .jsonl immediately
- Uploads incrementally to Hugging Face Hub every `--upload-every` matches so shards
  appear live in the dataset within ~30-60 seconds and zero work is lost!
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.training.hf_sync import list_shards, upload_folder_to_hf


def process_one(row: dict, bin_path: str, tmp_dir: Path, out_dir: Path, z_level: int, existing: set[str]) -> tuple[str, bool, str]:
    mid = str(row["match_id"])
    tag = row.get("source", "pub")
    fname = f"{tag}_{mid}.jsonl.zst"
    if fname in existing:
        return mid, True, "skipped"

    dem = tmp_dir / f"{mid}.dem.bz2"
    raw = tmp_dir / f"{mid}.jsonl"
    out = out_dir / fname
    t0 = time.monotonic()
    try:
        url = f"http://replay{row['cluster']}.valve.net/570/{mid}_{row['salt']}.dem.bz2"
        req = urllib.request.Request(url, headers={"User-Agent": "openfive/0.2"})
        with urllib.request.urlopen(req, timeout=20) as resp, dem.open("wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
                if time.monotonic() - t0 > 60.0:
                    raise TimeoutError("total download exceeded 60s")
        subprocess.run(
            [bin_path, "extract-v2", str(dem), mid, str(raw)],
            check=True,
            capture_output=True,
            timeout=120,
        )
        comp = zstd.ZstdCompressor(level=z_level).compress(raw.read_bytes())
        tmp_out = out.with_suffix(".zst.tmp")
        tmp_out.write_bytes(comp)
        os.replace(tmp_out, out)
        return mid, True, f"{len(comp)/(1024*1024):.1f}MB in {time.monotonic()-t0:.1f}s"
    except Exception as exc:
        return mid, False, str(exc)[:140]
    finally:
        for p in (dem, raw):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def flush_upload(out_dir: Path, repo: str, shard_id: str, pending_n: int) -> None:
    if not repo or pending_n == 0:
        return
    files = list(out_dir.glob("*.jsonl.zst"))
    if not files:
        return
    for attempt in range(3):
        try:
            upload_folder_to_hf(
                local_dir=out_dir,
                repo_id=repo,
                path_in_repo="shards",
                repo_type="dataset",
                commit_message=f"v2 harvest shard {shard_id} (+{len(files)} shards)",
            )
            for f in files:
                f.unlink(missing_ok=True)
            print(f"[shard {shard_id}] uploaded {len(files)} shards -> HF ({repo})", flush=True)
            return
        except Exception as exc:
            print(f"[shard {shard_id}] upload retry {attempt+1} failed: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salts", required=True)
    ap.add_argument("--parser", required=True)
    ap.add_argument("--shard-id", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--upload-every", type=int, default=30)
    ap.add_argument("--zstd-level", type=int, default=3)
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", ""))
    args = ap.parse_args()

    tmp_dir = Path("tmp_dem")
    out_dir = Path("out_shards")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in Path(args.salts).read_text(encoding="utf-8").splitlines() if l.strip()]
    existing: set[str] = set()
    if args.repo:
        try:
            existing = {Path(p).name for p in list_shards(args.repo, prefix="shards/")}
        except Exception as exc:
            print(f"[shard {args.shard_id}] warn listing HF: {exc}", flush=True)

    print(
        f"[shard {args.shard_id}] starting {len(rows)} jobs | workers={args.workers} | "
        f"zstd={args.zstd_level} | upload_every={args.upload_every} | existing_hf={len(existing)}",
        flush=True,
    )
    t_start = time.monotonic()
    ok = fail = skip = pending = 0
    upload_lock = threading.Lock()

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(process_one, r, args.parser, tmp_dir, out_dir, args.zstd_level, existing)
            for r in rows
        ]
        for idx, fut in enumerate(cf.as_completed(futs), 1):
            mid, success, msg = fut.result()
            if msg == "skipped":
                skip += 1
            elif success:
                ok += 1
                pending += 1
            else:
                fail += 1
                print(f"[shard {args.shard_id}] fail {mid}: {msg}", flush=True)

            if idx % 10 == 0 or idx == len(rows):
                rate = idx / max(0.01, (time.monotonic() - t_start) / 60.0)
                print(
                    f"[shard {args.shard_id}] {idx}/{len(rows)} ok={ok} fail={fail} skip={skip} ({rate:.1f}/min)",
                    flush=True,
                )
            if pending >= args.upload_every:
                with upload_lock:
                    flush_upload(out_dir, args.repo, args.shard_id, pending)
                    pending = 0

    with upload_lock:
        flush_upload(out_dir, args.repo, args.shard_id, pending)
    print(f"[shard {args.shard_id}] DONE in {(time.monotonic()-t_start)/60.0:.1f}m | ok={ok} fail={fail} skip={skip}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
