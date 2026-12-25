"""End-to-end disk-safe replay harvesting pipeline for OpenFive.

1. Auto-refreshes Webshare proxies (if >24h old)
2. Collects pro & high-MMR Immortal match IDs from OpenDota (skipping already-parsed IDs)
3. Fetches replay salts via C:\\Scripts\\dc_brain\\bot\\salts.js
4. Streams each .dem.bz2 -> Rust openfive_replay extract -> zstd shard (.jsonl.zst)
5. Deletes every raw .dem.bz2 and uncompressed .jsonl IMMEDIATELY so C: never fills up!

Usage:
    python collector/pipeline.py --pro 20 --immortal 80 --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
PARSER_BIN = ROOT / "parser" / "target" / "release" / "openfive_replay.exe"
SHARDS_DIR = ROOT / "data" / "shards"
TEMP_DIR = ROOT / "data" / "replays"
SEEN_FILE = ROOT / "data" / "ids" / "seen_ids.txt"
LOCK = threading.Lock()


def load_seen() -> set[str]:
    if not SEEN_FILE.exists():
        return set()
    return {x.strip() for x in SEEN_FILE.read_text(encoding="utf-8").splitlines() if x.strip()}


def mark_seen(match_id: str) -> None:
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOCK, SEEN_FILE.open("a", encoding="utf-8") as fh:
        fh.write(f"{match_id}\n")


def process_one(row: dict, src_tag: str, level: int = 6) -> tuple[bool, str]:
    mid = str(row["match_id"])
    cluster = row["cluster"]
    salt = row["salt"]
    out_zst = SHARDS_DIR / f"{src_tag}_{mid}.jsonl.zst"
    if out_zst.exists():
        mark_seen(mid)
        return True, f"{mid}: cached"

    url = f"http://replay{cluster}.valve.net/570/{mid}_{salt}.dem.bz2"
    dem_path = TEMP_DIR / f"{mid}.dem.bz2"
    dem_part = TEMP_DIR / f"{mid}.dem.bz2.part"
    raw_jsonl = TEMP_DIR / f"{mid}.jsonl"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "openfive/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp, dem_part.open("wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        os.replace(dem_part, dem_path)

        res = subprocess.run(
            [str(PARSER_BIN), "extract-v2", str(dem_path), mid, str(raw_jsonl)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res.returncode != 0:
            return False, f"{mid}: extract failed: {res.stderr.strip()[-200:]}"

        comp = zstd.ZstdCompressor(level=level).compress(raw_jsonl.read_bytes())
        tmp_zst = out_zst.with_suffix(".zst.tmp")
        tmp_zst.write_bytes(comp)
        os.replace(tmp_zst, out_zst)
        mark_seen(mid)
        return True, f"{mid}: ok ({len(comp) / (1024 * 1024):.2f} MB)"
    except Exception as exc:
        return False, f"{mid}: error: {exc}"
    finally:
        for p in (dem_part, dem_path, raw_jsonl):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro", type=int, default=10)
    ap.add_argument("--immortal", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-duration", type=int, default=1200)
    ap.add_argument("--min-rank", type=int, default=75)
    ap.add_argument("--hours", type=float, default=72.0)
    ap.add_argument("--batch-name", default="latest")
    ap.add_argument("--salts-minutes", type=int, default=20)
    ap.add_argument("--force-refresh-proxies", action="store_true")
    args = ap.parse_args()

    if not PARSER_BIN.exists():
        print(f"Missing parser binary: {PARSER_BIN}", file=sys.stderr)
        return 1

    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    ids_file = ROOT / "data" / "ids" / f"{args.batch_name}.txt"
    salts_file = ROOT / "data" / "salts" / f"{args.batch_name}.jsonl"

    collect_cmd = [
        sys.executable, str(ROOT / "collector" / "collect_ids.py"),
        "--out", str(ids_file),
        "--pro", str(args.pro),
        "--immortal", str(args.immortal),
        "--min-duration", str(args.min_duration),
        "--min-rank", str(args.min_rank),
        "--hours", str(args.hours),
        "--skip", str(SEEN_FILE),
    ]
    if subprocess.call(collect_cmd) != 0:
        return 1

    fetch_cmd = [
        sys.executable, str(ROOT / "collector" / "fetch_salts.py"),
        "--ids", str(ids_file),
        "--out", str(salts_file),
        "--minutes", str(args.salts_minutes),
    ]
    if args.force_refresh_proxies:
        fetch_cmd.append("--force-refresh")
    if subprocess.call(fetch_cmd) != 0:
        return 1

    meta_map: dict[str, str] = {}
    meta_path = ids_file.with_suffix(".meta.jsonl")
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                meta_map[str(m["match_id"])] = m.get("source", "pub")

    seen = load_seen()
    jobs: list[tuple[dict, str]] = []
    if salts_file.exists():
        for line in salts_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            mid = str(r["match_id"])
            if r.get("salt") and r.get("replay_state", 0) == 0 and mid not in seen:
                jobs.append((r, meta_map.get(mid, "pub")))

    print(f"[pipeline] parsing {len(jobs)} replays with {args.workers} workers (stream -> zstd -> delete)")
    ok = 0
    fail = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_one, r, tag) for r, tag in jobs]
        for idx, fut in enumerate(cf.as_completed(futs), 1):
            success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail += 1
                print(msg, file=sys.stderr)
            if idx % 10 == 0 or idx == len(jobs):
                print(f"[pipeline] {idx}/{len(jobs)} done (ok={ok}, fail={fail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
