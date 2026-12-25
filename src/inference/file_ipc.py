"""Ultra-low-latency constant-size File IPC bridge for Umbrella Lua v2.1.1.

Protocol (zero folder creation needed — flat files directly inside Engine.GetCheatDirectory()):
  - Lua -> Python: `openfive_state.ipc`   (overwritten in place, O(1) ~4-8 KB forever!)
  - Python -> Lua: `openfive_action.ipc`  (atomically replaced via os.replace, O(1) <1 KB forever!)
  - Framing:       `<seq>|<json>|END\n`   (torn writes ignored cleanly, zero crashes)
  - Optional log:  `openfive_record.jsonl` (drained & rotated automatically into runs/live_records.jsonl
                                            whenever it grows, so it never bloats the cheat folder!)

Usage:
    python -m src.inference.file_ipc --ipc-dir "C:\\path\\to\\umbrella"
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
STATE_NAME = "openfive_state.ipc"
ACTION_NAME = "openfive_action.ipc"
RECORD_NAME = "openfive_record.jsonl"
ARCHIVE_RECORD = ROOT / "runs" / "live_records.jsonl"
MAX_RECORD_BYTES = 1_000_000  # rotate/drain past 1 MB


def parse_frame(raw: str) -> tuple[int, dict[str, Any]] | None:
    if not (raw.endswith("|END\n") or raw.endswith("|END")):
        return None
    sep = raw.find("|")
    if sep <= 0:
        return None
    try:
        seq = int(raw[:sep])
    except ValueError:
        return None
    tail = 5 if raw.endswith("\n") else 4
    body = raw[sep + 1 : len(raw) - tail]
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None
    return (seq, obj) if isinstance(obj, dict) else None


def write_action_atomic(action_path: Path, seq: int, action: dict[str, Any]) -> None:
    payload = f"{seq}|{json.dumps(action, separators=(',', ':'))}|END\n"
    tmp = action_path.with_suffix(".ipc.tmp")
    tmp.write_text(payload, encoding="utf-8")
    for _ in range(8):
        try:
            os.replace(tmp, action_path)
            return
        except PermissionError:
            time.sleep(0.002)
    try:
        action_path.write_text(payload, encoding="utf-8")
    except OSError:
        pass


def drain_records(ipc_dir: Path, force: bool = False) -> int:
    src = ipc_dir / RECORD_NAME
    if not src.exists():
        return 0
    size = src.stat().st_size
    if size == 0 or (not force and size < MAX_RECORD_BYTES):
        return 0
    try:
        data = src.read_bytes()
        src.write_bytes(b"")
    except OSError:
        return 0
    ARCHIVE_RECORD.parent.mkdir(parents=True, exist_ok=True)
    with ARCHIVE_RECORD.open("ab") as fh:
        fh.write(data)
    return len(data)


def noop_policy(_obs: dict[str, Any]) -> dict[str, Any]:
    return {"action": "hold"}


def run_loop(
    ipc_dir: Path,
    policy_fn: Callable[[dict[str, Any]], dict[str, Any]],
    poll_sec: float = 0.002,
    max_ticks: int = 0,
    pause_fn: Callable[[], bool] | None = None,
) -> None:
    state_path = ipc_dir / STATE_NAME
    action_path = ipc_dir / ACTION_NAME
    last_seq = -1
    last_drain = time.monotonic()
    handled = 0

    print(f"[file-ipc] watching {state_path} (poll={poll_sec*1000:.1f}ms, O(1) constant size)")
    while max_ticks <= 0 or handled < max_ticks:
        if pause_fn is not None and pause_fn():
            time.sleep(0.5)
            continue
        if state_path.exists():
            try:
                raw = state_path.read_text(encoding="utf-8")
            except OSError:
                raw = ""
            parsed = parse_frame(raw)
            if parsed is not None:
                seq, obs = parsed
                if seq != last_seq:
                    last_seq = seq
                    t0 = time.perf_counter()
                    act = policy_fn(obs)
                    act["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    write_action_atomic(action_path, seq, act)
                    handled += 1
                    if handled % 100 == 0:
                        print(f"[file-ipc] seq={seq} handled={handled} latency={act['latency_ms']}ms")

        now = time.monotonic()
        if now - last_drain >= 30.0:
            moved = drain_records(ipc_dir)
            if moved:
                print(f"[file-ipc] drained {moved/1024:.1f} KB live records -> {ARCHIVE_RECORD}")
            last_drain = now

        time.sleep(poll_sec)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipc-dir", required=True, help="Path returned by Engine.GetCheatDirectory()")
    ap.add_argument("--poll-ms", type=float, default=2.0)
    ap.add_argument("--ckpt", default="", help="Optional path to trained model.pt")
    ap.add_argument("--config", default=str(ROOT / "configs" / "colab_t4.yaml"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    ipc_dir = Path(args.ipc_dir)
    if not ipc_dir.exists():
        raise FileNotFoundError(f"IPC directory does not exist: {ipc_dir}")

    policy_fn: Callable[[dict[str, Any]], dict[str, Any]] = noop_policy
    if args.ckpt:
        from src.inference.live_policy import LivePolicy
        policy_fn = LivePolicy(Path(args.ckpt), Path(args.config), ROOT, device_str=args.device)

    try:
        run_loop(ipc_dir, policy_fn, poll_sec=args.poll_ms / 1000.0)
    except KeyboardInterrupt:
        drain_records(ipc_dir, force=True)
        print("\n[file-ipc] stopped cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
