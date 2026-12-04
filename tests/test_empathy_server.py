"""Tests for the stdlib HTTP sidecar (`scripts/empathy_server.py`)."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from duckbatch.empathy import StubEmpathyRouter


def _load_server_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "empathy_server", root / "scripts" / "empathy_server.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _request(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode())


def test_empathy_server_health_classify_stop_and_cancel():
    mod = _load_server_module()
    router = StubEmpathyRouter(
        lambda text, kind: (
            {"impatient": 0.92, "none": 0.08}
            if "hurry" in text.lower()
            else {"none": 0.96, "curious": 0.04}
        )
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), mod.make_handler(router, "native", threading.Lock()))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        status, body = _request(f"{base}/health")
        assert status == 200
        assert body["ok"] is True
        assert body["format"] == "microduck-empathy/1"
        assert "impatient" in body["emotions"]
        assert body["generation"] == 0

        # Positive classification
        status, body = _request(f"{base}/empathy", {"text": "Hurry up already!", "kind": "react"})
        assert status == 200
        assert body["emotion"] == "impatient"
        assert body["should_play"] is True
        assert body["rpc"] == {"method": "robot.do", "params": {"skill": "impatient"}}

        # Stop preemption bumps generation
        status, body = _request(f"{base}/empathy", {"text": "STOP!"})
        assert status == 200
        assert body["preempted_by"] == "stop"
        assert body["should_play"] is False
        assert body["rpc"] is None
        assert body["generation"] == 1

        # Explicit command preemption
        status, body = _request(f"{base}/empathy", {"text": "kick left"})
        assert status == 200
        assert body["preempted_by"] == "command"
        assert body["should_play"] is False

        # Neutral sentence stays silent at when_sure, uses benign filler at every_turn
        status, body = _request(f"{base}/empathy", {"text": "The bus arrives at four."})
        assert status == 200
        assert body["emotion"] == "none"
        assert body["should_play"] is False

        status, body = _request(
            f"{base}/empathy",
            {"text": "The bus arrives at four.", "expressiveness": "every_turn", "allow_filler": True},
        )
        assert status == 200
        assert body["emotion"] in ("mmh", "curious")
        assert body["filler"] is True

        # POST /cancel bumps generation
        status, body = _request(f"{base}/cancel", {})
        assert status == 200
        assert body["generation"] == 2

        # Validation errors
        status, _ = _request(f"{base}/empathy", {"text": ""})
        assert status == 400
        status, _ = _request(f"{base}/empathy", {"text": "x" * 1001})
        assert status == 413
    finally:
        server.shutdown()
        server.server_close()
