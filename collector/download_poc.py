"""Download 1 pro and 1 Immortal replay from data/salts/poc.jsonl for PoC inspection."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPLAY_DIR = ROOT / "data" / "replays"
REPLAY_DIR.mkdir(parents=True, exist_ok=True)

meta: dict[str, str] = {}
with (ROOT / "data" / "ids" / "poc.meta.jsonl").open(encoding="utf-8") as fh:
    for line in fh:
        row = json.loads(line)
        meta[str(row["match_id"])] = row["source"]

picked: dict[str, dict] = {}
with (ROOT / "data" / "salts" / "poc.jsonl").open(encoding="utf-8") as fh:
    for line in fh:
        row = json.loads(line)
        mid = str(row["match_id"])
        src = meta.get(mid, "unknown")
        print(
            f"match={mid} src={src} cluster={row.get('cluster')} "
            f"state={row.get('replay_state')} has_salt={bool(row.get('salt'))}"
        )
        if row.get("salt") and row.get("replay_state", 0) == 0 and src not in picked:
            picked[src] = row

for src, row in picked.items():
    url = f"http://replay{row['cluster']}.valve.net/570/{row['match_id']}_{row['salt']}.dem.bz2"
    out = REPLAY_DIR / f"{src}_{row['match_id']}.dem.bz2"
    if out.exists():
        print(f"already exists: {out} ({out.stat().st_size / (1024 * 1024):.1f} MB)")
        continue
    req = urllib.request.Request(url, headers={"User-Agent": "openfive/0.1"})
    tmp = out.with_suffix(out.suffix + ".part")
    total = 0
    with urllib.request.urlopen(req, timeout=90) as resp, tmp.open("wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            total += len(chunk)
    tmp.replace(out)
    print(f"downloaded {out} ({total / (1024 * 1024):.1f} MB)")
