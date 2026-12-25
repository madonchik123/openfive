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
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
RECORD_PATH = ROOT / "runs" / "live_records.jsonl"


def make_handler(policy_fn: Callable[[dict[str, Any]], dict[str, Any]]):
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
                t0 = time.perf_counter()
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
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(noop_policy))
    print(f"[openfive-server] listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[openfive-server] shutting down")
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
