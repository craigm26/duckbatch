"""Wander's control lane as a library: connect, call, notify_move, subscribe, and stop_now().

For any program that drives a duck through Pollen's rendezvous and is not this Space: an agent host
on a Pi, a test bench, a script. It speaks the same wire as `wire.py` (a `peer` envelope carrying
an `rpc` key, `POST /send` out and one `GET /events` stream back), with four things a caller that
moves a duck needs and the Space did not:

**`stop_now()` skips the queue.** Everything else this lane sends waits its turn in a paced queue,
so a burst of move ticks cannot spend the rendezvous's 1200 requests a minute on one token. A stop
does not wait behind them. It drops every queued notification (a move queued before a stop must
never arrive after it), posts `robot.stop` on its own connection at once, and if a move was already
on the wire when it was called, a second `robot.stop` follows that move out. `robot.stop` zeroes the
twist and the duck stays standing. It is a software stop: 0 PL/SIL, never an emergency stop, and it
can only reach a duck while the lane is up. Keep a hand ready to pick the duck up.

**A `429` is a value, not an exception.** A rate limit on this token blocks everything the token
does, the stop included, so it must not be lost in an `except` somewhere. Every send answers
`True`, a `LaneBlocked` or a `LaneDown`. Both refusals are falsy, so `if not lane.notify_move(...)`
reads right, and both carry what happened. Once blocked, the lane stays blocked and sends nothing
(moves and calls answer the same `LaneBlocked` without touching the network) until the caller asks
for `unblock()` after the `Retry-After` has passed. `stop_now()` alone still tries once each time it
is called, because a stop that might land is worth one more request.

**It says who it is.** Every request carries a `User-Agent` that names the calling program and this
library, with a link, which is what Pollen asked third-party clients of the rendezvous to send
(pollen-robotics/microduck#329). An unnamed client is also what an edge proxy rate-limits first
(`rendezvous.USER_AGENT` has the story).

**The token comes from one file, named by the operator.** `Lane(token_file=...)` is the only way in.
Nothing here reads an environment variable, looks in a default place, or opens a file inside this
repository, and nothing logs the token or puts it in a `repr`. The file must be readable by its
owner only, like an ssh key.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import queue
import re
import socket
import stat
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from control import RpcError
from lane import TimedRpc

logger = logging.getLogger(__name__)

# Pollen's rendezvous, `mediad::relay::DEFAULT_RENDEZVOUS`. Written out rather than taken from
# `rendezvous.py`, whose default can be changed by an environment variable: this module reads none.
PRODUCTION_URL = "https://pollen-robotics-reachy-mini-central.hf.space"

LIBRARY = "duckbatch-lane/0.1"
LINK = "+https://github.com/craigm26/duckbatch"

# The rendezvous allows 1200 requests per 60 s per token. This lane keeps to half of that, at no
# more than ten a second, so a client that ticks at 4 Hz has room for its calls and a stop.
BUDGET = 600
WINDOW_S = 60.0
SEND_EVERY_S = 0.1
MAX_QUEUE = 40
BLOCKED_DEFAULT_S = 60.0       # a 429 that does not say how long
CONNECT_TIMEOUT_S = 20.0
READ_TIMEOUT_S = 90.0          # the stream pings every 30 s; silence for 90 is a dead stream
CALL_TIMEOUT_S = 10.0

_REPO = Path(__file__).resolve().parents[1]
_CLIENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._/()+:;-]{0,79}")


# -- what a send answers ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LaneBlocked:
    """The rendezvous answered `429`: everything this token sends is refused for a while.

    Falsy, so a caller that only checks truth still reads a refusal.
    """
    method: str
    retry_after_s: float | None = None
    until: float = 0.0                       # the lane's clock, when `unblock()` may be asked
    answered_by: str = ""                    # telltale headers, never the token
    status: int = 429

    def __bool__(self) -> bool:
        return False

    def __str__(self) -> str:
        wait = f", retry after {self.retry_after_s:.0f} s" if self.retry_after_s is not None else ""
        return f"LANE BLOCKED: {self.method} refused with HTTP {self.status}{wait}"


@dataclass(frozen=True)
class LaneDown:
    """The lane is not there: never connected, closed, the stream ended, or no answer in time."""
    method: str
    reason: str

    def __bool__(self) -> bool:
        return False

    def __str__(self) -> str:
        return f"LANE DOWN: {self.method}: {self.reason}"


Sent = bool  # True: posted (a call answers its result instead)


class TokenFileError(Exception):
    """The token file the operator named cannot be used. Never quotes the file's contents."""


class _Token:
    """A bearer token that will not print itself."""
    __slots__ = ("_value",)

    def __init__(self, value: str):
        self._value = value

    def header(self) -> str:
        return f"Bearer {self._value}"

    def __repr__(self) -> str:
        return "<token from the operator's file, not shown>"

    __str__ = __repr__


def read_token(path: str | os.PathLike[str] | None) -> _Token:
    """Read the token from the file the operator named, and nowhere else."""
    if path is None or str(path).strip() == "":
        raise TokenFileError("no token file given: the operator passes its path, and nothing here "
                             "looks for one anywhere else")
    p = Path(path).expanduser()
    try:
        resolved = p.resolve(strict=True)
    except (OSError, RuntimeError):
        raise TokenFileError(f"the token file {p} does not exist") from None
    if resolved == _REPO or _REPO in resolved.parents:
        raise TokenFileError(f"{p} is inside this repository; a token never lives in a repo")
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode):
        raise TokenFileError(f"{p} is not a regular file")
    if os.name == "posix" and info.st_mode & 0o077:
        raise TokenFileError(f"{p} can be read by others (mode {stat.filemode(info.st_mode)}); "
                             "make it owner-only, chmod 600")
    if info.st_size > 4096:
        raise TokenFileError(f"{p} is too large to be a token")
    value = resolved.read_text(encoding="utf-8", errors="strict").strip()
    if not value or any(c.isspace() for c in value) or not value.isprintable():
        raise TokenFileError(f"{p} does not hold one token on one line")
    return _Token(value)


def user_agent(client: str) -> str:
    """`<client> duckbatch-lane/0.1 (independent third-party client; +link)`."""
    if not isinstance(client, str) or not _CLIENT.fullmatch(client):
        raise ValueError("client: a short name for the calling program, letters, digits and "
                         "` ._/()+:;-`, up to 80 characters")
    return f"{client} {LIBRARY} (independent third-party client; {LINK})"


_TELLTALE = ("retry-after", "server", "via", "x-request-id", "cf-ray", "content-type")


def _answered_by(headers: Any) -> str:
    return ", ".join(f"{k}={headers[k]}" for k in _TELLTALE if k in headers)


def _retry_after(headers: Any) -> float | None:
    try:
        return max(0.0, float(headers.get("retry-after")))
    except (TypeError, ValueError):
        return None


# -- the lane --------------------------------------------------------------------------------------
# Calls that only read. `stop_now` keeps these queued; every other queued send is dropped.
READS = frozenset({"robot.state", "robot.health", "robot.skills", "robot.mode", "robot.subscribe",
                   "tof.stream"})


@dataclass
class _Item:
    envelope: dict[str, Any]
    is_call: bool


class Lane:
    """One control session with one duck, through the rendezvous.

    Also the runner's `Lane` (`call`, `notify`, `latest`), so `runner.Runner(Lane(...))` works.
    """

    def __init__(self, token_file: str | os.PathLike[str], peer_id: str, client: str, *,
                 base: str = PRODUCTION_URL, send_every_s: float = SEND_EVERY_S, budget: int = BUDGET,
                 window_s: float = WINDOW_S, max_queue: int = MAX_QUEUE,
                 call_timeout_s: float = CALL_TIMEOUT_S, clock: Callable[[], float] = time.monotonic):
        self._token = read_token(token_file)
        if not peer_id:
            raise ValueError("peer_id: which duck, as the rendezvous lists it")
        self.peer_id = peer_id
        self.user_agent = user_agent(client)
        self._client = client
        self.base = base.rstrip("/")
        self.send_every_s = send_every_s
        self.budget = budget
        self.window_s = window_s
        self.max_queue = max_queue
        self.call_timeout_s = call_timeout_s
        self.clock = clock

        self.rpc = TimedRpc(timeout=call_timeout_s)
        self._ids = itertools.count(1_000_000)     # stop_now's ids, apart from the Rpc's own
        self._queue: deque[_Item] = deque()
        self._cv = threading.Condition()
        self._sent_at = -1e9
        self._spent, self._window = 0, time.monotonic()
        self._in_flight: str | None = None
        self._stop_epoch = 0
        self._blocked: LaneBlocked | None = None
        self._down: str | None = "not connected"
        self._session_id: str | None = None
        self._closing = threading.Event()
        self._stop_lock = threading.Lock()
        self._sessions: dict[str, Any] = {}
        self._stream: Any = None
        self._welcome: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        self._threads: list[threading.Thread] = []
        self.sent: deque[str] = deque(maxlen=200)  # methods posted, in order: for a status card
        self._stop_ids: set[int] = set()
        self.stop_answered_at: float | None = None  # the lane's clock, when the duck last answered a stop

    def __repr__(self) -> str:
        state = "blocked" if self._blocked is not None else (self._down or "up")
        return f"<Lane {self._client!r} to {self.peer_id[:8]} at {self.base}: {state}>"

    # -- state ------------------------------------------------------------------------------------
    @property
    def blocked(self) -> LaneBlocked | None:
        return self._blocked

    @property
    def down(self) -> str | None:
        return self._down

    def unblock(self) -> bool:
        """Clear a 429 once its `Retry-After` has passed. Nothing queued before it comes back."""
        b = self._blocked
        if b is None:
            return True
        if self.clock() < b.until:
            return False
        self._blocked = None
        return True

    # -- connect and close ------------------------------------------------------------------------
    def connect(self) -> Sent | LaneBlocked | LaneDown:
        """Open the stream, say who is listening, and start a session with the duck."""
        import requests  # here, so `LaneBlocked` can be imported without an HTTP stack

        for name in ("stream", "post", "stop"):
            s = requests.Session()
            s.headers["User-Agent"] = self.user_agent
            self._sessions[name] = s
        try:
            stream = self._sessions["stream"].get(
                f"{self.base}/events",
                headers={"authorization": self._token.header(), "accept": "text/event-stream"},
                stream=True, timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S))
        except requests.RequestException as e:
            return self._fail("connect", f"the rendezvous could not be reached: {type(e).__name__}")
        if stream.status_code == 429:
            return self._mark_blocked("connect", stream.headers)
        if stream.status_code != 200:
            return self._fail("connect", f"the event stream answered HTTP {stream.status_code}")
        self._stream = stream
        pump = threading.Thread(target=self._pump, name="lane-stream", daemon=True)
        pump.start()
        self._threads.append(pump)
        try:
            self._welcome.get(timeout=CONNECT_TIMEOUT_S)
        except queue.Empty:
            return self._fail("connect", "the rendezvous opened the stream and never said hello")

        for message in ({"type": "setPeerStatus", "roles": ["listener"], "meta": {"name": self._client}},
                        {"type": "startSession", "peerId": self.peer_id}):
            answer = self._post("post", message, message["type"])
            if answer is not True and not isinstance(answer, dict):
                return answer
        if not isinstance(answer, dict) or answer.get("type") != "sessionStarted":
            kind = answer.get("type") if isinstance(answer, dict) else None
            why = (f"the duck is busy with {answer.get('activeApp') or 'something else'}"
                   if kind == "sessionRejected" else f"startSession answered {kind or 'nothing'}")
            return self._fail("connect", why)
        self._session_id = answer.get("sessionId")
        self._down = None
        self.rpc.bound_to(self._enqueue_call)
        sender = threading.Thread(target=self._send_loop, name="lane-send", daemon=True)
        sender.start()
        self._threads.append(sender)
        logger.info("lane up: session %s with %s", (self._session_id or "?")[:8], self.peer_id[:8])
        return True

    def close(self) -> None:
        """End the session. Does not stop the duck: call `stop_now()` first if it is moving."""
        self._closing.set()
        if self._session_id and self._blocked is None:
            self._post("stop", {"type": "endSession", "sessionId": self._session_id}, "endSession")
        self._session_id = None
        self._down = self._down or "closed"
        with self._cv:
            self._queue.clear()
            self._cv.notify_all()
        self._drop_stream()
        for s in self._sessions.values():
            s.close()
        self.rpc.abandon("the lane was closed")

    def _drop_stream(self) -> None:
        """Close the event stream without waiting on the thread that is blocked reading it.

        Closing a response another thread is reading from waits for that read, which on a quiet
        stream is up to the 90 s read timeout. So the socket is shut first, which ends the read at
        once, and the close itself runs on a thread of its own.
        """
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            sock = stream.raw._fp.fp.raw._sock
        except AttributeError:
            sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        threading.Thread(target=stream.close, name="lane-stream-close", daemon=True).start()

    # -- the calls --------------------------------------------------------------------------------
    def call(self, method: str, params: dict[str, Any] | None = None,
             timeout: float | None = None) -> Any:
        """One answered call, through the paced queue. Its result, or `LaneBlocked`/`LaneDown`.

        A refusal from the duck itself (an error with a JSON-RPC code) is raised as `RpcError`, as
        it is everywhere else in wander: that is the duck answering, not the lane failing.
        """
        refused = self._refusal(method)
        if refused is not None:
            return refused
        try:
            return self.rpc.call(method, params, timeout=timeout)
        except RpcError as e:
            if e.code is not None:
                raise
            return self._blocked if self._blocked is not None else LaneDown(method, e.message)

    def subscribe(self, hz: float = 2.0) -> Any:
        return self.call("robot.subscribe", {"hz": hz})

    def notify_move(self, vx: float, vy: float = 0.0, vyaw: float = 0.0) -> Sent | LaneBlocked | LaneDown:
        return self.notify("robot.move", {"vx": float(vx), "vy": float(vy), "vyaw": float(vyaw)})

    def notify(self, method: str, params: dict[str, Any]) -> Sent | LaneBlocked | LaneDown:
        """A continuous intent (`robot.move`, `robot.head`), queued. `True` once queued."""
        refused = self._refusal(method)
        if refused is not None:
            return refused
        with self._cv:
            while len(self._queue) >= self.max_queue:
                old = next((i for i in self._queue if not i.is_call), None)
                if old is None:
                    return LaneDown(method, "the send queue is full of calls")
                self._queue.remove(old)            # a newer intent supersedes the oldest one
            self._queue.append(_Item({"jsonrpc": "2.0", "method": method, "params": params}, False))
            self._cv.notify_all()
        return True

    def latest(self, method: str) -> tuple[Any, float | None]:
        return self.rpc.notifications.get(method), self.rpc.arrived.get(method)

    def queued(self) -> int:
        with self._cv:
            return len(self._queue)

    def stop_now(self) -> Sent | LaneBlocked | LaneDown:
        """`robot.stop`, now, ahead of everything queued. The duck stays standing.

        Drops every queued send that is not a read (`READS`) first, notifications and calls alike,
        so nothing that moves the duck and was queued before the stop arrives after it. A dropped
        call answers `LaneDown` ("dropped by stop"). Tries once even while the lane is blocked.
        Answers whether the stop was POSTed, not whether the duck stopped: read `robot.state` for
        that, and if it does not show, pick the duck up.
        """
        with self._cv:
            dropped = [i for i in self._queue if not (i.is_call and i.envelope.get("method") in READS)]
            self._queue = deque(i for i in self._queue if i.is_call and i.envelope.get("method") in READS)
            self._stop_epoch += 1
            chased = self._in_flight is not None and not self._in_flight.startswith("robot.stop")
        for item in dropped:
            if item.is_call:
                self._fail_call(item.envelope, f"dropped by stop: {item.envelope.get('method', '?')}")
        if self._session_id is None:
            return LaneDown("robot.stop", self._down or "no session")
        if chased:
            logger.info("a send was on the wire when the stop was called; another stop follows it")
        return self._post_stop()

    # -- underneath -------------------------------------------------------------------------------
    def _refusal(self, method: str) -> LaneBlocked | LaneDown | None:
        if self._blocked is not None:
            return LaneBlocked(method, self._blocked.retry_after_s, self._blocked.until,
                               self._blocked.answered_by, self._blocked.status)
        if self._down is not None:
            return LaneDown(method, self._down)
        return None

    def _post_stop(self) -> Sent | LaneBlocked | LaneDown:
        envelope = {"jsonrpc": "2.0", "id": next(self._ids), "method": "robot.stop", "params": {}}
        self._stop_ids.add(envelope["id"])
        with self._stop_lock:                  # one stop at a time on the stop connection
            return self._post("stop", {"type": "peer", "sessionId": self._session_id, "rpc": envelope},
                              "robot.stop", exempt=True)

    def _enqueue_call(self, envelope: dict[str, Any]) -> bool:
        if self._blocked is not None or self._down is not None:
            return False
        with self._cv:
            self._queue.append(_Item(envelope, True))
            self._cv.notify_all()
        return True

    def _send_loop(self) -> None:
        while not self._closing.is_set():
            with self._cv:
                while not self._queue and not self._closing.is_set():
                    self._cv.wait(0.5)
                if self._closing.is_set():
                    return
                now = time.monotonic()            # pacing is real time; `clock` is the Retry-After's
                if now - self._window >= self.window_s:
                    self._spent, self._window = 0, now
                wait = max(self.send_every_s - (now - self._sent_at),
                           (self._window + self.window_s - now) if self._spent >= self.budget else 0.0)
                if wait > 0:
                    self._cv.wait(wait)
                    continue
                item = self._queue.popleft()
                epoch = self._stop_epoch
                method = item.envelope.get("method", "?")
                self._in_flight = method
            answer = self._post("post", {"type": "peer", "sessionId": self._session_id,
                                         "rpc": item.envelope}, method)
            with self._cv:
                self._in_flight = None
                stopped_meanwhile = self._stop_epoch != epoch
            if answer is not True and item.is_call:
                self._fail_call(item.envelope, str(answer))
            if stopped_meanwhile and method != "robot.stop" and self._session_id is not None:
                self._post_stop()              # the move that was on the wire does not get the last word

    def _fail_call(self, envelope: dict[str, Any], why: str) -> None:
        # No `code`: `call` reads that as the lane failing, not the duck refusing.
        self.rpc.on_message(json.dumps({"jsonrpc": "2.0", "id": envelope.get("id"),
                                        "error": {"message": why}}))

    def _count(self) -> None:
        with self._cv:
            now = time.monotonic()
            if now - self._window >= self.window_s:
                self._spent, self._window = 0, now
            self._spent += 1
            self._sent_at = now

    def _post(self, session: str, message: dict[str, Any], method: str,
              exempt: bool = False) -> Sent | dict[str, Any] | LaneBlocked | LaneDown:
        import requests

        if self._blocked is not None and not exempt:
            return self._refusal(method)  # type: ignore[return-value]
        self._count()
        try:
            answer = self._sessions[session].post(
                f"{self.base}/send", headers={"authorization": self._token.header()},
                json=message, timeout=CONNECT_TIMEOUT_S)
        except requests.RequestException as e:
            logger.warning("POST /send for %s failed: %s", method, type(e).__name__)
            return LaneDown(method, f"POST /send failed: {type(e).__name__}")
        self.sent.append(method)
        if answer.status_code == 429:
            return self._mark_blocked(method, answer.headers)
        if answer.status_code != 200:
            logger.warning("POST /send for %s answered HTTP %s", method, answer.status_code)
            if answer.status_code in (400, 401, 403):
                return self._fail(method, f"the rendezvous answered HTTP {answer.status_code}")
            return LaneDown(method, f"the rendezvous answered HTTP {answer.status_code}")
        try:
            body = answer.json()
        except ValueError:
            return True
        return body if isinstance(body, dict) and body.get("type") else True

    def _mark_blocked(self, method: str, headers: Any) -> LaneBlocked:
        retry = _retry_after(headers)
        blocked = LaneBlocked(method, retry, self.clock() + (retry if retry is not None else BLOCKED_DEFAULT_S),
                              _answered_by(headers))
        with self._cv:
            if self._blocked is None or blocked.until > self._blocked.until:
                self._blocked = blocked             # a later 429 extends the block, never shortens it
                logger.warning("%s (answered by: %s)", blocked, blocked.answered_by or "nothing said")
            dropped = list(self._queue)
            self._queue.clear()
        for item in dropped:
            if item.is_call:
                self._fail_call(item.envelope, str(blocked))
        return blocked

    def _fail(self, method: str, why: str) -> LaneDown:
        self._down = why
        logger.warning("lane down: %s: %s", method, why)
        self.rpc.abandon(why)
        with self._cv:
            self._queue.clear()
            self._cv.notify_all()
        return LaneDown(method, why)

    def _pump(self) -> None:
        buffer = ""
        stream = self._stream
        try:
            for chunk in stream.iter_content(chunk_size=None):
                if self._closing.is_set():
                    return
                buffer += chunk.decode("utf-8", "replace").replace("\r\n", "\n")
                while "\n\n" in buffer:
                    frame, _, buffer = buffer.partition("\n\n")
                    data = "".join(line[5:].strip() for line in frame.split("\n") if line.startswith("data:"))
                    if data:
                        self._handle(data)
        except Exception as e:  # noqa: BLE001 - a reader torn down mid-read raises whatever it was in
            if not self._closing.is_set():
                self._fail("stream", f"the event stream failed: {type(e).__name__}")
            return
        if not self._closing.is_set():
            self._fail("stream", "the rendezvous closed the event stream")

    def _handle(self, data: str) -> None:
        try:
            message = json.loads(data)
        except ValueError:
            return
        kind = message.get("type")
        if kind == "welcome":
            try:
                self._welcome.put_nowait(message)
            except queue.Full:
                pass
        elif kind == "peer" and message.get("rpc") is not None:
            rpc = message["rpc"]
            if isinstance(rpc, dict) and rpc.get("id") in self._stop_ids and "error" not in rpc:
                self._stop_ids.discard(rpc["id"])
                self.stop_answered_at = self.clock()
            self.rpc.on_message(json.dumps(rpc))
        elif kind in ("endSession", "sessionRejected"):
            self._session_id = None
            self._fail("stream", f"the session ended: {message.get('reason') or 'no reason given'}")


def connect(token_file: str | os.PathLike[str], peer_id: str, client: str, **kw: Any) -> Lane:
    """A connected `Lane`, or `LaneError` saying why not."""
    lane = Lane(token_file, peer_id, client, **kw)
    result = lane.connect()
    if result is not True:
        lane.close()
        raise LaneError(str(result), result)
    return lane


class LaneError(Exception):
    """`connect()` could not open a lane. `.result` is the `LaneBlocked` or `LaneDown`."""

    def __init__(self, message: str, result: Any):
        super().__init__(message)
        self.result = result
