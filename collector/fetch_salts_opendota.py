"""Fetch Dota 2 replay salts & clusters from OpenDota API using rotating proxies.

Verified live limits (no API key):
  - 60 requests/minute per IP  (X-Rate-Limit-Remaining-Minute)
  - 3,000 requests/day per IP  (X-Rate-Limit-Remaining-Day)

Outputs the EXACT same JSONL schema as dc_brain/bot/salts.js so the Rust parser
and pipeline work identically, and writes unresolved IDs to --deferred-out so
Steam GC (or a later retry) can fill any gaps.

Usage:
    python collector/fetch_salts_opendota.py --ids data/ids/batch.txt --out data/salts/batch.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from refresh_proxies import parse_proxies, refresh

ROOT = Path(__file__).resolve().parent.parent
PROXIES_FILE = ROOT / "data" / "secrets" / "proxies.txt"
API_BASE = "https://api.opendota.com/api/matches"


def to_proxy_url(line: str) -> str:
    if "://" in line:
        return line
    parts = line.split(":")
    if len(parts) == 4:
        host, port, user, pwd = parts
        return f"http://{user}:{pwd}@{host}:{port}"
    return f"http://{line}"


@dataclass
class Lane:
    name: str
    proxy_url: str | None
    remaining_day: int
    remaining_min: int = 55
    next_ok_ts: float = 0.0
    used: int = 0
    dead: bool = False


class Pool:
    def __init__(self, lanes: list[Lane], rpm: int):
        self.lanes = lanes
        self.min_interval = 60.0 / max(1, rpm)
        self.lock = threading.Lock()
        self.cursor = 0

    def acquire(self) -> Lane | None:
        while True:
            with self.lock:
                now = time.monotonic()
                alive = [ln for ln in self.lanes if not ln.dead and ln.remaining_day > 0]
                if not alive:
                    return None
                ready = [ln for ln in alive if ln.next_ok_ts <= now and ln.remaining_min > 1]
                if ready:
                    ln = ready[self.cursor % len(ready)]
                    self.cursor += 1
                    ln.next_ok_ts = now + self.min_interval
                    return ln
                soonest = min(ln.next_ok_ts for ln in alive)
                wait_s = max(0.05, min(2.0, soonest - now))
            time.sleep(wait_s)

    def update(self, ln: Lane, rem_day: int | None, rem_min: int | None, ok: bool, rate_limited: bool = False) -> None:
        with self.lock:
            ln.used += 1
            if rem_day is not None:
                ln.remaining_day = min(ln.remaining_day, rem_day)
            if rem_min is not None:
                ln.remaining_min = rem_min
                if rem_min <= 2:
                    ln.next_ok_ts = max(ln.next_ok_ts, time.monotonic() + 15.0)
            if rate_limited:
                ln.remaining_min = 0
                ln.next_ok_ts = time.monotonic() + 60.0
            elif not ok and ln.used >= 5 and rem_day is None and rem_min is None:
                ln.dead = True


def fetch_one(match_id: str, ln: Lane, timeout: float = 20.0) -> tuple[dict | None, int | None, int | None, bool, bool]:
    url = f"{API_BASE}/{match_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "openfive/0.1"})
    handlers = []
    if ln.proxy_url:
        handlers.append(urllib.request.ProxyHandler({"http": ln.proxy_url, "https": ln.proxy_url}))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(req, timeout=timeout) as resp:
            rem_day_raw = resp.headers.get("X-Rate-Limit-Remaining-Day")
            rem_min_raw = resp.headers.get("X-Rate-Limit-Remaining-Minute")
            rem_day = int(rem_day_raw) if rem_day_raw and rem_day_raw.isdigit() else None
            rem_min = int(rem_min_raw) if rem_min_raw and rem_min_raw.isdigit() else None
            data = json.load(resp)
            salt = data.get("replay_salt")
            cluster = data.get("cluster")
            if salt and cluster:
                row = {
                    "match_id": int(match_id),
                    "cluster": int(cluster),
                    "salt": int(salt),
                    "replay_state": 0,
                    "source": "opendota",
                    "radiant_win": data.get("radiant_win"),
                    "duration": data.get("duration"),
                }
                return row, rem_day, rem_min, True, False
            return None, rem_day, rem_min, True, False
    except urllib.error.HTTPError as err:
        rem_day_raw = err.headers.get("X-Rate-Limit-Remaining-Day") if err.headers else None
        rem_min_raw = err.headers.get("X-Rate-Limit-Remaining-Minute") if err.headers else None
        rem_day = int(rem_day_raw) if rem_day_raw and rem_day_raw.isdigit() else None
        rem_min = int(rem_min_raw) if rem_min_raw and rem_min_raw.isdigit() else None
        return None, rem_day, rem_min, err.code == 404, err.code == 429
    except Exception:
        return None, None, None, False, False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deferred-out", default=None)
    ap.add_argument("--per-ip-daily", type=int, default=2000, help="Polite cap below OpenDota's 3000/day/IP limit")
    ap.add_argument("--rpm", type=int, default=40, help="Polite cap below OpenDota's 60/min/IP limit")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--use-direct", action="store_true", help="Include direct IP alongside proxies")
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    if not args.no_refresh:
        try:
            refresh(force=False)
        except Exception as exc:
            print(f"[opendota-salts] proxy refresh warning: {exc}", file=sys.stderr)

    lanes: list[Lane] = []
    if PROXIES_FILE.exists():
        raw_proxies = parse_proxies(PROXIES_FILE.read_text(encoding="utf-8"))
        for i, line in enumerate(raw_proxies):
            lanes.append(Lane(name=f"proxy-{i+1}", proxy_url=to_proxy_url(line), remaining_day=args.per_ip_daily))
    if args.use_direct or not lanes:
        lanes.append(Lane(name="direct", proxy_url=None, remaining_day=args.per_ip_daily))

    ids = [ln.strip() for ln in Path(args.ids).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    already: set[str] = set()
    if args.append and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    already.add(str(json.loads(line)["match_id"]))
                except Exception:
                    pass
    todo = [mid for mid in ids if mid not in already]
    print(f"[opendota-salts] {len(todo)} matches to query across {len(lanes)} IP lane(s) (cap {args.per_ip_daily}/day, {args.rpm}/min per IP)")

    if not todo:
        return 0

    pool = Pool(lanes, rpm=args.rpm)
    resolved: list[dict] = []
    deferred: list[str] = []
    lock = threading.Lock()

    def worker(mid: str) -> None:
        last_row = None
        for attempt in range(2):
            ln = pool.acquire()
            if ln is None:
                break
            row, r_day, r_min, ok, rl = fetch_one(mid, ln)
            pool.update(ln, r_day, r_min, ok, rl)
            if row is not None:
                last_row = row
                break
            if ok and attempt == 0:
                break  # API answered cleanly with no salt cached; no point retrying
        with lock:
            if last_row is not None:
                resolved.append(last_row)
            else:
                deferred.append(mid)

    with cf.ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(lanes)))) as ex:
        list(ex.map(worker, todo))

    mode = "a" if args.append else "w"
    with out_path.open(mode, encoding="utf-8") as fh:
        for row in resolved:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    if args.deferred_out:
        dp = Path(args.deferred_out)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text("\n".join(deferred) + ("\n" if deferred else ""), encoding="utf-8")

    alive_n = sum(1 for ln in lanes if not ln.dead and ln.remaining_day > 0)
    print(f"[opendota-salts] done: resolved={len(resolved)}, deferred={len(deferred)}, alive_lanes={alive_n}/{len(lanes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
