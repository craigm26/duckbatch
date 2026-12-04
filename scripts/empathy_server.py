#!/usr/bin/env python3
"""Optional local HTTP sidecar for Microduck speech-reactive empathy.

Mirrors `scripts/route_server.py`: standard library `ThreadingHTTPServer`,
one model, one lock, zero storage, no hosted default.

    python scripts/empathy_server.py --mode native --model-dir records/e002-microduck-minilm-l6/model
    python scripts/empathy_server.py --mode reachy --model-dir ~/.cache/reachy-gestures

    GET  /health   -> {"ok": true, "mode": "...", "emotions": [...]}
    POST /empathy  {"text": "...", "kind": "react", "expressiveness": "when_sure"}
    POST /cancel   {} -> bumps cancellation generation counter
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from duckbatch.empathy import (  # noqa: E402
    MICRODUCK_EMOTIONS,
    Expressiveness,
    NativeMicroduckRouter,
    ReachyMappedRouter,
)

MAX_TEXT = 1000


def make_handler(router, mode: str, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                return self._send(200, {
                    "ok": True,
                    "format": "microduck-empathy/1",
                    "mode": mode,
                    "emotions": list(MICRODUCK_EMOTIONS),
                    "generation": router.gate.generation,
                })
            self._send(404, {"error": "GET /health, POST /empathy, or POST /cancel"})

        def do_POST(self):  # noqa: N802
            if self.path == "/cancel":
                gen = router.cancel()
                return self._send(200, {"ok": True, "generation": gen})
            if self.path != "/empathy":
                return self._send(404, {"error": "POST /empathy or POST /cancel"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(min(length, 16_384)) or b"{}")
                text = str(body.get("text", "")).strip()
                kind = str(body.get("kind", "react"))
                level = Expressiveness(str(body.get("expressiveness", "when_sure")))
                allow_filler = bool(body.get("allow_filler", False))
            except (ValueError, json.JSONDecodeError) as exc:
                return self._send(400, {"error": str(exc)})
            if not text:
                return self._send(400, {"error": "there is no text to classify"})
            if len(text) > MAX_TEXT:
                return self._send(413, {"error": f"at most {MAX_TEXT} characters"})
            if kind not in ("react", "say"):
                return self._send(400, {"error": "kind must be 'react' or 'say'"})

            with lock:
                dec = router.decide(text, kind=kind, expressiveness=level, allow_filler=allow_filler)
            self._send(200, {
                "emotion": dec.emotion,
                "probability": round(dec.probability, 4),
                "sound": dec.sound,
                "preempted_by": dec.preempted_by,
                "filler": dec.filler,
                "should_play": dec.should_play,
                "rpc": dec.to_rpc(),
                "latency_ms": round(dec.latency_ms, 2),
                "generation": dec.generation,
            })

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["reachy", "native"], required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--onnx-name", default="model_qint8.onnx")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8772)
    args = ap.parse_args()

    if args.mode == "reachy":
        router = ReachyMappedRouter(args.model_dir, onnx_name=args.onnx_name, threads=args.threads)
    else:
        router = NativeMicroduckRouter(args.model_dir, onnx_name=args.onnx_name, threads=args.threads)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(router, args.mode, threading.Lock()))
    print(f"empathy_server ({args.mode}) listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
