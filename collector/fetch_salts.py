"""Fetch replay salts via C:\\Scripts\\dc_brain\\bot\\salts.js after optional proxy refresh.

Keeps credentials strictly inside C:\\Scripts\\dc_brain\\bot\\ and data/secrets/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from refresh_proxies import refresh

DC_BRAIN_BOT = Path(r"C:\Scripts\dc_brain\bot")
ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", default=str(ROOT / "data" / "salts" / ".budget.json"))
    ap.add_argument("--health", default=str(ROOT / "data" / "salts" / ".health.json"))
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--inflight", type=int, default=4)
    ap.add_argument("--account-daily", type=int, default=100)
    ap.add_argument("--ip-daily", type=int, default=500)
    ap.add_argument("--accounts-per-ip", type=int, default=4)
    ap.add_argument("--minutes", type=int, default=15)
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--force-refresh", action="store_true")
    ap.add_argument("--no-canary", action="store_true")
    ap.add_argument("--fallback-opendota", action="store_true", help="Fallback to OpenDota API via proxies for unresolved IDs")
    ap.add_argument("--prefer-opendota", action="store_true", help="Query OpenDota via proxies FIRST (zero Steam account usage), then GC for gaps")
    args = ap.parse_args()

    if not args.no_refresh:
        refresh(force=args.force_refresh)

    ids_path = Path(args.ids).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.state).resolve().parent.mkdir(parents=True, exist_ok=True)
    Path(args.health).resolve().parent.mkdir(parents=True, exist_ok=True)
    deferred_path = out_path.with_suffix(".deferred.txt")

    if args.prefer_opendota:
        od_cmd = [
            sys.executable, str(ROOT / "collector" / "fetch_salts_opendota.py"),
            "--ids", str(ids_path),
            "--out", str(out_path),
            "--deferred-out", str(deferred_path),
            "--no-refresh",
        ]
        subprocess.run(od_cmd)
        if not deferred_path.exists() or not deferred_path.read_text(encoding="utf-8").strip():
            return 0
        ids_path = deferred_path

    cmd = [
        "node",
        str(DC_BRAIN_BOT / "salts.js"),
        str(ids_path),
        str(out_path),
        "--state", str(Path(args.state).resolve()),
        "--health", str(Path(args.health).resolve()),
        "--proxies",
        "--concurrency", str(args.concurrency),
        "--inflight", str(args.inflight),
        "--account-daily", str(args.account_daily),
        "--ip-daily", str(args.ip_daily),
        "--accounts-per-ip", str(args.accounts_per_ip),
        "--minutes", str(args.minutes),
        "--deferred-out", str(deferred_path),
    ]
    if args.no_canary:
        cmd.append("--no-canary")

    res = subprocess.run(cmd, cwd=str(DC_BRAIN_BOT))
    if args.fallback_opendota and deferred_path.exists() and deferred_path.read_text(encoding="utf-8").strip():
        print("[fetch_salts] Steam GC left deferred matches; falling back to OpenDota via proxies...")
        od_cmd = [
            sys.executable, str(ROOT / "collector" / "fetch_salts_opendota.py"),
            "--ids", str(deferred_path),
            "--out", str(out_path),
            "--deferred-out", str(out_path.with_suffix(".unresolved.txt")),
            "--no-refresh",
            "--append",
        ]
        subprocess.run(od_cmd)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
