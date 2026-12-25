"""Collect Dota 2 pro and high-MMR Immortal match IDs from OpenDota.

Outputs:
  - <out>           : plain match_id list (one per line) for dc_brain/bot/salts.js
  - <out>.meta.jsonl: metadata per match (source, league, duration, avg_rank_tier, radiant_win)

Usage:
    python collector/collect_ids.py --out data/ids/sample.txt --pro 5 --immortal 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.opendota.com/api"


def fetch_json(url: str, tries: int = 4):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "openfive/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except Exception as err:
            if attempt == tries - 1:
                raise
            print(f"retry {attempt + 1} after {err}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))


def load_skip(paths: list[str]) -> set[str]:
    skip: set[str] = set()
    for p in paths:
        fp = Path(p)
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    skip.add(line)
    return skip


def collect_pro(count: int, min_duration: int, skip: set[str]) -> list[dict]:
    if count <= 0:
        return []
    out: list[dict] = []
    seen: set[str] = set()
    cursor: int | None = None
    for _ in range(15):
        url = f"{API}/proMatches" + (f"?less_than_match_id={cursor}" if cursor else "")
        rows = fetch_json(url)
        if not rows:
            break
        cursor = min(int(r["match_id"]) for r in rows if r.get("match_id"))
        for r in rows:
            mid = str(r.get("match_id", ""))
            dur = int(r.get("duration") or 0)
            if not mid or mid in skip or mid in seen or dur < min_duration:
                continue
            seen.add(mid)
            out.append({
                "match_id": int(mid),
                "source": "pro",
                "duration": dur,
                "start_time": r.get("start_time"),
                "league_name": r.get("league_name"),
                "radiant_win": r.get("radiant_win"),
                "avg_rank_tier": 90,
            })
            if len(out) >= count:
                return out
        time.sleep(0.5)
    return out


def collect_immortal(count: int, min_duration: int, min_rank: int, hours: float, skip: set[str]) -> list[dict]:
    if count <= 0:
        return []
    limit = min(5000, max(int(count * 3), count + 500))
    sql = (
        f"select match_id, duration, start_time, avg_rank_tier, radiant_win "
        f"from public_matches "
        f"where avg_rank_tier >= {int(min_rank)} "
        f"and duration >= {int(min_duration)} "
        f"and game_mode in (1, 2, 22) "
        f"and start_time < extract(epoch from now())::int - 3600 "
        f"and start_time >= extract(epoch from now())::int - {int(hours * 3600)} "
        f"order by start_time desc "
        f"limit {limit}"
    )
    rows = fetch_json(f"{API}/explorer?sql={urllib.parse.quote(sql)}").get("rows", [])
    out: list[dict] = []
    seen: set[str] = set()
    for r in rows:
        mid = str(r.get("match_id", ""))
        if not mid or mid in skip or mid in seen:
            continue
        seen.add(mid)
        out.append({
            "match_id": int(mid),
            "source": "immortal",
            "duration": int(r.get("duration") or 0),
            "start_time": r.get("start_time"),
            "league_name": None,
            "radiant_win": r.get("radiant_win"),
            "avg_rank_tier": r.get("avg_rank_tier"),
        })
        if len(out) >= count:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pro", type=int, default=0)
    ap.add_argument("--immortal", type=int, default=0)
    ap.add_argument("--min-duration", type=int, default=1200)
    ap.add_argument("--min-rank", type=int, default=75, help="75 = Immortal/high Divine")
    ap.add_argument("--hours", type=float, default=72.0)
    ap.add_argument("--skip", action="append", default=[])
    args = ap.parse_args()

    skip = load_skip(args.skip)
    matches: list[dict] = []
    matches.extend(collect_pro(args.pro, args.min_duration, skip))
    existing = skip | {str(m["match_id"]) for m in matches}
    matches.extend(collect_immortal(args.immortal, args.min_duration, args.min_rank, args.hours, existing))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(str(m["match_id"]) for m in matches) + ("\n" if matches else ""),
        encoding="utf-8",
    )
    meta_path = out_path.with_suffix(".meta.jsonl")
    meta_path.write_text(
        "\n".join(json.dumps(m, separators=(",", ":")) for m in matches) + ("\n" if matches else ""),
        encoding="utf-8",
    )
    pro_n = sum(1 for m in matches if m["source"] == "pro")
    imm_n = sum(1 for m in matches if m["source"] == "immortal")
    print(f"wrote {len(matches)} match ids ({pro_n} pro, {imm_n} immortal) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
