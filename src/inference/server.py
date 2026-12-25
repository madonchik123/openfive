"""Local HTTP bridge server for Umbrella Lua v2.1.1 (OpenFive live client).

Listens on http://127.0.0.1:17555:
  - POST /step   : receives Fog-of-War-safe state JSON, returns action command JSON
  - POST /record : appends live (state, human_order) events to runs/live_records.jsonl
                   for DAgger / human-in-the-loop fine-tuning
  - GET  /health : readiness check

Currently runs in safe baseline/echo mode until a trained checkpoint is exported.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
RECORD_PATH = ROOT / "runs" / "live_records.jsonl"


def make_handler(
    policy_fn: Callable[[dict[str, Any]], dict[str, Any]],
    lock: threading.Lock | None = None,
    on_http_step: Callable[[], None] | None = None,
):
    policy_lock = lock or threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"ok": True, "ts": time.time()})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            payload = self._read_json()
            if self.path == "/step":
                if on_http_step is not None:
                    on_http_step()
                t0 = time.perf_counter()
                with policy_lock:
                    action = policy_fn(payload)
                action["tick"] = payload.get("tick", 0)
                action["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                self._send_json(200, action)
            elif self.path == "/record":
                RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
                payload["recv_ts"] = time.time()
                with RECORD_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, separators=(",", ":")) + "\n")
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"error": "not_found"})

    return Handler


def noop_policy(_obs: dict[str, Any]) -> dict[str, Any]:
    return {"action": "noop"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17555)
    ap.add_argument("--ckpt", default="", help="Optional path to trained model.pt")
    ap.add_argument("--config", default=str(ROOT / "configs" / "colab_t4.yaml"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ipc-dir", default="", help="Optional disk IPC dir to watch alongside HTTP")
    ap.add_argument("--poll-ms", type=float, default=5.0)
    args = ap.parse_args()

    policy_fn: Callable[[dict[str, Any]], dict[str, Any]] = noop_policy
    if args.ckpt:
        from src.inference.live_policy import LivePolicy
        policy_fn = LivePolicy(Path(args.ckpt), Path(args.config), ROOT, device_str=args.device)

    policy_lock = threading.Lock()
    last_http_ts = [0.0]

    def mark_http_active() -> None:
        last_http_ts[0] = time.monotonic()

    def http_is_active() -> bool:
        return (time.monotonic() - last_http_ts[0]) < 3.0

    if args.ipc_dir:
        from src.inference.file_ipc import run_loop
        ipc_dir = Path(args.ipc_dir)
        if not ipc_dir.exists():
            raise FileNotFoundError(f"IPC directory does not exist: {ipc_dir}")

        def locked_policy(obs: dict[str, Any]) -> dict[str, Any]:
            with policy_lock:
                return policy_fn(obs)

        t = threading.Thread(
            target=run_loop,
            args=(ipc_dir, locked_policy),
            kwargs={"poll_sec": args.poll_ms / 1000.0, "pause_fn": http_is_active},
            daemon=True,
        )
        t.start()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(policy_fn, policy_lock, mark_http_active))
    print(f"[openfive-server] listening on http://{args.host}:{args.port} (HTTP default + optional Disk IPC)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[openfive-server] shutting down")
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
