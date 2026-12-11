"""A rendezvous on loopback, for testing `lane_api` with no network, no token and no duck.

Speaks the two routes the lane uses, the way `wire.py` documents Pollen's service: `GET /events` is
an SSE stream that starts with a `welcome`, and `POST /send` takes `setPeerStatus`, `startSession`
(answered in the body), `endSession` and `peer` envelopes. A `peer` envelope's `rpc` with an id is
answered on the stream, as a duck's control lane would. Everything that arrives is recorded in
order, headers included, so a test can read what was sent and in which order.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ANSWERS = {
    "robot.subscribe": {"accepted": True, "walk": "alpha_walking.onnx", "skills": []},
    "robot.stop": None,
    "robot.mode": {"mode": "walk", "autonomous": False},
}


class FakeRendezvous:
    def __init__(self, send_delay_s: float = 0.0):
        self.send_delay_s = send_delay_s
        self.block_with: int | None = None          # set to 429 to refuse every POST
        self.retry_after = "30"
        self.received: list[dict] = []              # {"path", "headers", "body"} in arrival order
        self._lock = threading.Lock()
        self._streams: list[queue.Queue] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):          # quiet
                pass

            def _record(self, body):
                with fake._lock:
                    fake.received.append({"path": self.path, "headers": dict(self.headers), "body": body})

            def do_GET(self):
                self._record(None)
                if self.path != "/events":
                    self.send_error(404)
                    return
                if fake.block_with:
                    self._refuse()
                    return
                q: queue.Queue = queue.Queue()
                with fake._lock:
                    fake._streams.append(q)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                q.put({"type": "welcome", "peerId": "consumer-1"})
                try:
                    while True:
                        try:
                            msg = q.get(timeout=0.2)
                        except queue.Empty:
                            continue
                        if msg is None:
                            self.wfile.write(b"0\r\n\r\n")
                            return
                        data = f"data: {json.dumps(msg)}\n\n".encode()
                        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

            def do_POST(self):
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                self._record(body)
                if fake.send_delay_s:
                    time.sleep(fake.send_delay_s)
                if fake.block_with:
                    self._refuse()
                    return
                kind = body.get("type")
                answer: dict = {"status": "ok"}
                if kind == "startSession":
                    answer = {"type": "sessionStarted", "sessionId": "session-1"}
                elif kind == "peer":
                    rpc = body.get("rpc") or {}
                    if rpc.get("id") is not None:
                        fake.push({"type": "peer", "sessionId": "session-1",
                                   "rpc": {"jsonrpc": "2.0", "id": rpc["id"],
                                           "result": ANSWERS.get(rpc.get("method"), {"ok": True})}})
                self._json(200, answer)

            def _refuse(self):
                payload = b"<html>slow down</html>"
                self.send_response(fake.block_with)
                self.send_header("retry-after", fake.retry_after)
                self.send_header("server", "fake-edge")
                self.send_header("content-type", "text/html")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def push(self, message: dict) -> None:
        """A message to every open stream: an rpc answer, or a notification from the duck."""
        with self._lock:
            streams = list(self._streams)
        for q in streams:
            q.put(message)

    def end_streams(self) -> None:
        self.push(None)  # type: ignore[arg-type]

    def rpc_methods(self) -> list[str]:
        """The rpc methods that arrived in `peer` envelopes, in order."""
        with self._lock:
            return [r["body"]["rpc"].get("method") for r in self.received
                    if r["body"] and r["body"].get("type") == "peer"]

    def close(self) -> None:
        self.end_streams()
        self.server.shutdown()
        self.server.server_close()
