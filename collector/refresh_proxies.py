"""Refresh the rotating proxy list from the saved Webshare URL.

Reads the download URL from data/secrets/webshare_url.txt (never hardcoded or printed),
validates `host:port:user:pass` entries, and writes both:
  - data/secrets/proxies.txt
  - C:\\Scripts\\dc_brain\\bot\\.proxies (if that folder exists)

Usage:
    python collector/refresh_proxies.py            # refresh only if older than 24h
    python collector/refresh_proxies.py --force    # refresh immediately
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECRETS_DIR = ROOT / "data" / "secrets"
URL_FILE = SECRETS_DIR / "webshare_url.txt"
OUT_LOCAL = SECRETS_DIR / "proxies.txt"
OUT_DC_BRAIN = Path(r"C:\Scripts\dc_brain\bot\.proxies")
MAX_AGE_SECONDS = 24 * 3600


def parse_proxies(raw: str) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for line in raw.splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        parts = item.split(":")
        if len(parts) not in (2, 4) and "://" not in item:
            continue
        if item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def is_stale(path: Path, max_age: float) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return True
    return (time.time() - path.stat().st_mtime) >= max_age


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def refresh(force: bool = False, max_age: float = MAX_AGE_SECONDS) -> int:
    if not force and not is_stale(OUT_LOCAL, max_age):
        age_h = (time.time() - OUT_LOCAL.stat().st_mtime) / 3600.0
        count = len(parse_proxies(OUT_LOCAL.read_text(encoding="utf-8")))
        print(f"proxies are fresh ({age_h:.1f}h old, {count} entries); skipping fetch")
        return count

    url = os.environ.get("OPENFIVE_PROXY_URL", "").strip()
    if not url and URL_FILE.exists():
        url = URL_FILE.read_text(encoding="utf-8").strip()
    if not url:
        raise RuntimeError(f"Missing proxy source URL in OPENFIVE_PROXY_URL or {URL_FILE}")

    req = urllib.request.Request(url, headers={"User-Agent": "openfive/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8", errors="replace")

    proxies = parse_proxies(raw)
    if not proxies:
        raise RuntimeError("Proxy endpoint returned 0 valid entries; keeping previous file")

    payload = "\n".join(proxies) + "\n"
    write_atomic(OUT_LOCAL, payload)
    if OUT_DC_BRAIN.parent.exists():
        write_atomic(OUT_DC_BRAIN, payload)
        print(f"updated {OUT_LOCAL} and {OUT_DC_BRAIN} ({len(proxies)} proxies)")
    else:
        print(f"updated {OUT_LOCAL} ({len(proxies)} proxies)")
    return len(proxies)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-age-hours", type=float, default=24.0)
    args = ap.parse_args()
    try:
        refresh(force=args.force, max_age=args.max_age_hours * 3600.0)
        return 0
    except Exception as exc:
        print(f"proxy refresh failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
