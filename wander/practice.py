"""A practice duck: a room, a duck and a cat, in this process, answering what the runner asks.

For anyone without a duck online, and for testing the runner without one. It is a kinematic model,
not a physics simulator: a duck that goes where its twist says (at the rate a real one manages, and
not at all once a twist is 500 ms stale, as robotd's deadman has it), a head that turns, and a depth
sensor that casts the real sensor's 8x8 zones into the room: 45 degrees square, row 0 the top,
column 0 the left, out to 4 m, with the floor in the bottom rows as a real one sees it.

**It keeps the lane's budget.** Notifications past 400 in a fixed 60 s window are dropped, as
`mediad`'s control lane drops them, so the practice duck goes blind for part of each minute exactly
as a real one reached through the rendezvous does. Set `budget=None` for a duck on a LAN.

**Rooms.** `living` is the room it has always been. `table` puts the duck on a dining table with
the floor 0.72 m below every side. `stair` is the living room with a stairwell one step (0.17 m)
down. `threshold` is the living room with a 3 cm door sill across the duck's way: too low for the
depth sensor to tell from the floor, and enough to stop a small duck's feet. A duck whose centre
goes over a drop falls, and the crossing is counted in `edge_crossings`.

**What it answers, in the real wire's shapes** (duck-ipc-proto, as duck-studio's mock robotd
transcribes it): `robot.subscribe`, `tof.stream`, `robot.stop`, `robot.do` (an IntentResult),
`robot.skills` (a SkillsResult: the stock kicks and roll, the daemon's built-ins, and the brain's
emotions), `robot.health` (a HealthResult with `battery: {volts, percent}`), `robot.look` (a
LookResult: the head joints it chose and whether it clamped), `robot.mode` and `robot.sound` (an
IntentResult, as on the real wire). It also takes `robot.sound` as a notification, because the
runner's wheee sends it that way; that form is not the real wire's shape. Everything else
raises "is not something the practice duck does", `robot.relax` and `robot.shutdown` above all, so a
test catches any client that would send one.

**It keeps an ordered log** of every call and notification it was sent, and what came of each, in
`duck.log`. A test can then say "robot.stop was the next thing sent after the HOLD" and mean it.

**A script makes things happen on cue**: a fall, a lift, a limp policy, a battery running down, a
lane that drops or answers 429. See `fixtures.py`.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from fixtures import LaneDropped, Script
from lane_api import LaneBlocked

ROOM_X, ROOM_Y = 3.0, 2.4          # a living-room corner, metres
HEAD_Z = 0.21                      # the sensor's height when standing
TRUNK_Z = 0.12                     # the trunk's: the sensor sits HEAD_Z - TRUNK_Z above it, level
FOV = math.radians(45.0)
ROWS = COLS = 8
MAX_RANGE = 4.0
DEADMAN_S = 0.5
BUDGET = 400
WINDOW_S = 60.0
IDLE_S = 120.0                     # an unsubscribed duck stops simulating after this
LOG_MAX = 20000                    # entries kept in the call log; the oldest go first

# The nod-like move the glasses' "approve one skill" flow asks for. UNVERIFIED: no stock Microduck
# skill is called this, and duck-studio's DuckReacts only hopes a real duck reports it. One constant,
# so the day a real duck's `robot.skills` names its nod, one line changes.
NOD_SKILL = "yes"

# SkillsResult, as robotd 0.15.1 answered it in duck-sim with the stock set (duck-studio's
# bridge/mock-robotd.py transcribes it): the configured table, then the daemon's own.
STOCK_SKILLS = [
    {"name": "roulade", "path": "roulade.onnx", "duration": 1, "command": [0, 0, 0],
     "chain": True, "unwind": [0, 0, 0], "unwind_s": 0},
    {"name": "kick_left", "path": "ball_kick_left.onnx", "duration": 0.5, "command": [0, 0, 0],
     "chain": False, "unwind": [0, 0, 0], "unwind_s": 0},
    {"name": "kick_right", "path": "ball_kick_right.onnx", "duration": 0.5, "command": [0, 0, 0],
     "chain": False, "unwind": [0, 0, 0], "unwind_s": 0},
]
BUILT_IN = ["ground_pick", "sit_toggle"]
# The brain's emotions (`robot.do curious / yes / excited`), which this duck plays as skills.
EMOTIONS = [NOD_SKILL, "curious", "excited"]

# What the practice duck answers as a call, and what it takes as a notification. Nothing else.
CALLS = ("robot.subscribe", "tof.stream", "robot.stop", "robot.do", "robot.skills", "robot.health",
         "robot.look", "robot.mode", "robot.sound")
NOTIFIES = ("robot.move", "robot.head", "robot.sound")   # robot.sound here only for the runner's wheee

# Head joint limits the practice duck clamps a look to, radians.
HEAD_LIMITS = {"neck_pitch": (-0.6, 0.6), "head_pitch": (-0.6, 0.6), "head_yaw": (-1.2, 1.2), "head_roll": (0.0, 0.0)}


@dataclass(frozen=True)
class Entry:
    """One thing sent to the practice duck."""
    seq: int
    t: float
    kind: str              # "call" or "notify"
    method: str
    params: dict
    outcome: str           # "ok", "refused", "blocked", "dropped"


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    height: float
    name: str


@dataclass
class Room:
    """What the practice duck stands in. Drops are measured down from the surface it starts on."""
    name: str
    boxes: list[Box]
    start: tuple[float, float, float] = (0.6, 1.2, 0.0)
    cat: bool = True
    surface: Box | None = None          # if set, the duck stands on this and every side drops away
    pits: list[Box] = field(default_factory=list)   # lower floor, `height` is how far down
    snags: list[Box] = field(default_factory=list)  # low sills: the duck cannot walk onto them

    def drop_at(self, x: float, y: float) -> float:
        """How far below the duck's surface the floor is at (x, y). 0 on the surface itself."""
        if self.surface is not None:
            b = self.surface
            if not (b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1):
                return b.height
        for p in self.pits:
            if p.x0 <= x <= p.x1 and p.y0 <= y <= p.y1:
                return p.height
        return 0.0

    def edge_margin(self, x: float, y: float) -> float:
        """Distance from (x, y) to the nearest drop; negative over one."""
        best = math.inf
        if self.surface is not None:
            b = self.surface
            inside = min(x - b.x0, b.x1 - x, y - b.y0, b.y1 - y)
            best = inside if inside < 0 else min(best, inside)
        for p in self.pits:
            dx, dy = max(p.x0 - x, 0.0, x - p.x1), max(p.y0 - y, 0.0, y - p.y1)
            out = math.hypot(dx, dy)
            best = min(best, out if out > 0 else -min(x - p.x0, p.x1 - x, y - p.y0, p.y1 - y))
        return best


def _living() -> list[Box]:
    return [Box(1.6, 1.7, 2.2, 2.4, 0.45, "sofa end"), Box(2.5, 1.0, 3.0, 1.3, 0.4, "toy box")]


ROOMS = {
    "living": lambda: Room("living", _living()),
    "table": lambda: Room("table", [], start=(1.0, 1.2, 0.0), cat=False,
                          surface=Box(0.6, 0.7, 2.4, 1.7, 0.72, "dining table")),
    "stair": lambda: Room("stair", _living(), pits=[Box(1.2, 0.0, 1.8, 0.8, 0.17, "stairwell")]),
    "threshold": lambda: Room("threshold", _living(), snags=[Box(0.95, 0.0, 1.01, ROOM_Y, 0.03, "door sill")]),
}


def ray_box(ox: float, oy: float, dx: float, dy: float, b: Box) -> float:
    """Distance along a 2D ray to an axis-aligned box, or inf."""
    tmin, tmax = -math.inf, math.inf
    for o, d, lo, hi in ((ox, dx, b.x0, b.x1), (oy, dy, b.y0, b.y1)):
        if abs(d) < 1e-9:
            if o < lo or o > hi:
                return math.inf
            continue
        t1, t2 = (lo - o) / d, (hi - o) / d
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    return tmin if tmax >= max(tmin, 0.0) and tmin > 0 else math.inf


def _ray_exit(ox: float, oy: float, dx: float, dy: float, b: Box) -> float:
    """Distance along a 2D ray to where it leaves an axis-aligned box, or inf."""
    tmax = math.inf
    for o, d, lo, hi in ((ox, dx, b.x0, b.x1), (oy, dy, b.y0, b.y1)):
        if abs(d) > 1e-9:
            tmax = min(tmax, max((lo - o) / d, (hi - o) / d))
    return tmax


class PracticeDuck:
    """Implements the runner's `Lane`: call, notify, latest."""

    def __init__(self, seed: int = 1, budget: int | None = BUDGET, clock=time.monotonic,
                 auto: bool = True, room: str = "living", script: Script | None = None):
        self.rng = random.Random(seed)
        self.clock = clock
        self.script = script or Script()
        self.born = clock()
        self.log: deque[Entry] = deque(maxlen=LOG_MAX)
        self._seq = 0
        self._log_lock = threading.Lock()
        self.budget = budget
        self.room = ROOMS[room]()
        self.x, self.y, self.yaw = self.room.start
        self.head = [0.0, 0.0, 0.0, 0.0]
        self.twist = (0.0, 0.0, 0.0)
        self.twist_at = -math.inf
        self.v = self.w = 0.0
        self.fallen = False
        self.cat = [2.6, 0.4, 0.0] if self.room.cat else [-9.0, -9.0, 0.0]   # x, y, heading
        self.cat_mode = "away"
        self.cat_until = 0.0
        self.boxes = self.room.boxes
        self.edge_crossings = 0
        self.closest_edge = self.room.edge_margin(self.x, self.y)
        self.subscribed = self.streaming = False
        self.notes: list[str] = []
        self._latest: dict[str, tuple[Any, float]] = {}
        self._spent, self._window = 0, clock()
        self.dropped = 0
        self.path: list[tuple[float, float, float]] = []
        self._lock = threading.Lock()
        self._last = clock()
        self._next_state = self._next_tof = self._last
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None
        if auto:
            self._thread = threading.Thread(target=self._run, daemon=True, name="practice-duck")
            self._thread.start()

    # -- Lane -------------------------------------------------------------------------------------
    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        now = self.clock()
        lane = self.script.lane(now - self.born)
        if lane is not None and lane.kind == "lane_drop":
            self._record("call", method, params, "dropped", now)
            raise LaneDropped(f"{method}: the lane to the practice duck dropped")
        if lane is not None:
            self._record("call", method, params, "blocked", now)
            return self._blocked(method, lane, now)
        if method not in CALLS:
            self._record("call", method, params, "refused", now)
            raise RuntimeError(f"{method} is not something the practice duck does")
        self._record("call", method, params, "ok", now)
        if method == "robot.subscribe":
            self.subscribed = True
            return {"policy": "velstand (practice)"}
        if method == "tof.stream":
            self.streaming = True
            return {"accepted": True, "sensor": "VL53L8CX (practice)", "unavailable": None,
                    "rows": ROWS, "cols": COLS, "hz": 15}
        if method == "robot.stop":
            self.twist, self.twist_at = (0.0, 0.0, 0.0), now
            return None
        if method == "robot.do":
            skill = params.get("skill")
            if skill not in self.skill_names():
                self.notes.append(f"refused {skill}")
                return {"accepted": False, "reason": f"no skill named {skill!r} on this duck"}
            self.notes.append(f"played {skill}")
            return {"accepted": True}
        if method == "robot.skills":
            return {"skills": [dict(s) for s in STOCK_SKILLS]
                    + [{"name": n, "path": f"{n}.onnx (practice)", "duration": 1, "command": [0, 0, 0],
                        "chain": False, "unwind": [0, 0, 0], "unwind_s": 0} for n in EMOTIONS],
                    "built_in": list(BUILT_IN)}
        if method == "robot.health":
            return self.health(now)
        if method == "robot.look":
            return self.look(params)
        if method == "robot.sound":
            self.notes.append(f"sounded {params.get('tag')}")
            return {"accepted": True}
        return {"mode": "walk", "autonomous": False}      # robot.mode

    def notify(self, method: str, params: dict[str, Any]) -> bool:
        now = self.clock()
        lane = self.script.lane(now - self.born)
        if lane is not None and lane.kind == "lane_drop":
            self._record("notify", method, params, "dropped", now)
            return False
        if lane is not None:
            self._record("notify", method, params, "blocked", now)
            return self._blocked(method, lane, now)   # type: ignore[return-value]
        if method not in NOTIFIES:
            self._record("notify", method, params, "refused", now)
            raise RuntimeError(f"{method} is not something the practice duck does")
        self._record("notify", method, params, "ok", now)
        if method == "robot.move":
            if not self._held(now):
                self.twist = (float(params.get("vx", 0)), float(params.get("vy", 0)), float(params.get("vyaw", 0)))
                self.twist_at = now
        elif method == "robot.head":
            self.head = [params.get(k, 0.0) for k in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
        return True

    # -- the call log -----------------------------------------------------------------------------
    def _record(self, kind: str, method: str, params: dict, outcome: str, now: float) -> None:
        with self._log_lock:
            self._seq += 1
            self.log.append(Entry(self._seq, now, kind, method, dict(params), outcome))

    def methods(self, outcome: str | None = "ok") -> list[str]:
        """The methods sent, in order; by default only those the duck took."""
        with self._log_lock:
            return [e.method for e in self.log if outcome is None or e.outcome == outcome]

    def after(self, seq: int) -> list[Entry]:
        """Everything sent after log entry `seq`, in order."""
        with self._log_lock:
            return [e for e in self.log if e.seq > seq]

    def mark(self) -> int:
        """The current end of the log, for `after`."""
        with self._log_lock:
            return self._seq

    # -- answers ----------------------------------------------------------------------------------
    def skill_names(self) -> list[str]:
        return [s["name"] for s in STOCK_SKILLS] + EMOTIONS + BUILT_IN

    def _blocked(self, method: str, lane, now: float) -> LaneBlocked:
        until = self.born + lane.until if lane.until is not None else math.inf
        return LaneBlocked(method, lane.retry_after_s, until, "practice duck fixture")

    def _held(self, t: float) -> bool:
        """Lifted or limp: the legs do not walk, whatever the twist says."""
        rel = t - self.born
        return self.script.flag("picked_up", rel) or self.script.flag("limp", rel)

    def health(self, now: float | None = None) -> dict:
        """HealthResult, with the battery the script has run it down to."""
        now = self.clock() if now is None else now
        volts, percent = self.script.battery(now - self.born)
        return {"healthy": not self.fallen, "degraded": False,
                "control_loop": {"target_hz": 50.0, "achieved_hz": 50.0, "ticks": int(now * 50) % 2**31,
                                 "missed": 0, "last_tick_age_ms": 20},
                "battery": {"volts": volts, "percent": percent},
                "bus": {"consecutive_errors": 0, "startup_failures": 0}}

    def look(self, params: dict[str, Any]) -> dict:
        """LookResult: a point in the trunk frame becomes head joints, clamped to their range."""
        x, y, z = (float(params.get(k, 0.0)) for k in ("x", "y", "z"))
        if x == y == 0.0:
            x = 1.0
        want = {"neck_pitch": float(params.get("neck_pitch", 0.0)),
                "head_pitch": -math.atan2(z - (HEAD_Z - TRUNK_Z), math.hypot(x, y)),
                "head_yaw": math.atan2(y, x), "head_roll": 0.0}
        got = {k: min(max(v, HEAD_LIMITS[k][0]), HEAD_LIMITS[k][1]) for k, v in want.items()}
        self.head = [got[k] for k in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
        return {"head": dict(got), "clamped": any(abs(got[k] - want[k]) > 1e-9 for k in got)}

    def latest(self, method: str) -> tuple[Any, float | None]:
        with self._lock:
            got = self._latest.get(method)
        return (got[0], got[1]) if got else (None, None)

    def close(self) -> None:
        """Stop simulating. A page that starts again gets a new duck; this one's thread ends."""
        self.subscribed = self.streaming = False
        self._closed.set()

    # -- the world --------------------------------------------------------------------------------
    def _run(self) -> None:
        # Ends on close(), or after IDLE_S with nobody subscribed: a tab that vanished without
        # closing its session must not leave a room simulating forever.
        idle_since = None
        while not self._closed.wait(0.02):
            now = self.clock()
            if self.subscribed or self.streaming:
                idle_since = None
            elif idle_since is None:
                idle_since = now
            elif now - idle_since > IDLE_S:
                return
            self.step(now)

    def step(self, now: float) -> None:
        dt = min(0.1, max(0.0, now - self._last))
        self._last = now
        if self.script.flag("fallen", now - self.born) and not self.fallen:
            self.fallen = True
            self.notes.append("fell over (scripted)")
            self.v = self.w = 0.0
        fresh = now - self.twist_at <= DEADMAN_S and not self._held(now)
        vx, _, wz = self.twist if fresh else (0.0, 0.0, 0.0)
        a = 1 - math.exp(-dt / 0.4)                       # getting going takes a moment
        self.v += a * (vx - self.v)
        self.w += a * (wz - self.w)
        self.yaw += self.w * dt
        nx = self.x + self.v * math.cos(self.yaw) * dt
        ny = self.y + self.v * math.sin(self.yaw) * dt
        if self._snagged(nx, ny):
            pass                                          # the sill holds its feet: no fall, no progress
        elif self._free(nx, ny):
            self.x, self.y = nx, ny
            self.closest_edge = min(self.closest_edge, self.room.edge_margin(nx, ny))
            if not self.fallen and self.room.drop_at(nx, ny) > 0:
                self.edge_crossings += 1
                self.fallen = True                        # over the edge: down it goes
                self.notes.append("went over an edge and fell")
                self.v = 0.0
        elif self.v > 0.05:
            self.fallen = True                            # walked into something: down it goes
            self.notes.append("bumped and fell")
            self.v = 0.0
        if self.room.cat:
            self._cat(now, dt)
        self.path.append((round(now, 2), round(self.x, 3), round(self.y, 3)))
        del self.path[:-3000]
        if self.subscribed and now >= self._next_state:
            self._next_state = now + 0.5
            self._publish("robot.state", self.state(), now)
        if self.streaming and now >= self._next_tof:
            self._next_tof = now + 1 / 15
            self._publish("tof.frame", self.tof(), now)

    def _publish(self, method: str, params: dict, now: float) -> None:
        lane = self.script.lane(now - self.born)
        if lane is not None and lane.kind == "lane_drop":
            self.dropped += 1                              # a dropped lane carries nothing back
            return
        if self.budget is not None:
            if now - self._window >= WINDOW_S:
                self._spent, self._window = 0, now
            if self._spent >= self.budget:
                self.dropped += 1
                return
            self._spent += 1
        with self._lock:
            self._latest[method] = (params, now)

    def _snagged(self, x: float, y: float, r: float = 0.09) -> bool:
        """Walking onto a sill is blocked; walking off one, or away from it, is not."""
        for b in self.room.snags:
            def gap(px: float, py: float) -> float:
                return math.hypot(max(b.x0 - px, 0.0, px - b.x1), max(b.y0 - py, 0.0, py - b.y1))
            if gap(x, y) < r and gap(x, y) < gap(self.x, self.y):
                return True
        return False

    def _free(self, x: float, y: float, r: float = 0.09) -> bool:
        if not (r <= x <= ROOM_X - r and r <= y <= ROOM_Y - r):
            return False
        if any(b.x0 - r <= x <= b.x1 + r and b.y0 - r <= y <= b.y1 + r for b in self.boxes):
            return False
        return math.hypot(x - self.cat[0], y - self.cat[1]) > 0.17

    def _cat(self, now: float, dt: float) -> None:
        """The visitor: wanders, and every so often walks up to the duck, sits, and leaves."""
        cx, cy, ch = self.cat
        if now >= self.cat_until:
            self.cat_mode = {"away": "visit", "visit": "sit", "sit": "away"}[self.cat_mode]
            if self.cat_mode == "visit":       # a spot beside where the duck is now, then stay put
                self.cat_goal = (self.x + 0.4 * math.cos(self.yaw + 0.3), self.y + 0.4 * math.sin(self.yaw + 0.3))
            self.cat_until = now + {"visit": 6.0, "sit": 4.0, "away": 10.0 + 8 * self.rng.random()}[self.cat_mode]
        if self.cat_mode == "visit":
            tx, ty = self.cat_goal
        elif self.cat_mode == "away":
            tx, ty = 2.7, 0.3
        else:
            return
        d = math.hypot(tx - cx, ty - cy)
        if d > 0.05:
            ch = math.atan2(ty - cy, tx - cx)
            step = min(d, 0.35 * dt)
            nx, ny = cx + step * math.cos(ch), cy + step * math.sin(ch)
            if math.hypot(nx - self.x, ny - self.y) >= 0.26:   # a polite cat: it stops short
                cx, cy = nx, ny
        self.cat = [cx, cy, ch]

    def _floor_along(self, dx: float, dy: float, elev: float, level: float) -> float:
        """Horizontal distance at which a downward ray meets the floor, drops included."""
        if level == math.inf:
            return level
        drop = self.room.drop_at(self.x + level * dx, self.y + level * dy)
        if drop <= 0:
            return level
        lower = (HEAD_Z + drop) / math.tan(-elev)
        for p in self.room.pits:                   # the far side of a pit is a step back up
            exit_t = _ray_exit(self.x, self.y, dx, dy, p)
            if exit_t < lower and p.x0 <= self.x + level * dx <= p.x1 and p.y0 <= self.y + level * dy <= p.y1:
                lower = exit_t
        return lower

    def state(self) -> dict:
        now = self.clock()
        rel = now - self.born
        return {"t": now, "movement": {"requested": list(self.twist), "applied": [self.v, 0, self.w],
                                                "limited_by": []},
                "head": list(self.head), "policy": "walk",
                "safety": {"fallen": self.fallen, "limp": self.script.flag("limp", rel),
                           "picked_up": self.script.flag("picked_up", rel), "gravity": [0, 0, -1]},
                "battery": self.health(now)["battery"],
                "odom": {"position": [self.x, self.y, TRUNK_Z], "yaw": self.yaw},
                # Where the sensor is, the way robotd reports it: in the trunk, from the head's
                # pitch (this duck's head pitch tips the sensor, nose down positive), and the
                # trunk level in the world.
                "imu": {"gyro": [0.0, 0.0, self.w], "quat": [1.0, 0.0, 0.0, 0.0]},
                "frames": {"tof": {"pos": [0.08, 0.0, HEAD_Z - TRUNK_Z],
                                   "quat": [math.cos(self.head[1] / 2), 0.0, math.sin(self.head[1] / 2), 0.0]}}}

    def tof(self) -> dict:
        """One 8x8 frame from the head: walls, furniture and the cat in 2D, the floor by elevation."""
        half = FOV / 2
        width = FOV / COLS
        distance, status = [], []
        heading = self.yaw + self.head[2]
        pitch = self.head[1]
        objects = self.boxes + self.room.snags + [Box(self.cat[0] - 0.12, self.cat[1] - 0.12,
                                                      self.cat[0] + 0.12, self.cat[1] + 0.12, 0.25, "cat")]
        for row in range(ROWS):
            elev = half - (row + 0.5) * width - pitch
            level = HEAD_Z / math.tan(-elev) if elev < -1e-3 else math.inf
            for col in range(COLS):
                az = heading + half - (col + 0.5) * width
                dx, dy = math.cos(az), math.sin(az)
                floor = self._floor_along(dx, dy, elev, level)
                walls = []
                for edge, o, d in ((0.0, self.x, dx), (ROOM_X, self.x, dx), (0.0, self.y, dy), (ROOM_Y, self.y, dy)):
                    if abs(d) > 1e-9 and (edge - o) / d > 0:
                        walls.append((edge - o) / d)
                flat = min(walls) if walls else math.inf
                for b in objects:
                    t = ray_box(self.x, self.y, dx, dy, b)
                    # A box only stops the ray if the ray is still below its top when it gets there.
                    if t < flat and HEAD_Z + t * math.tan(elev) <= b.height:
                        flat = t
                slant = min(flat / max(math.cos(elev), 1e-3), floor)
                if slant <= MAX_RANGE:
                    noise = self.rng.gauss(0, 0.004 + 0.006 * slant)
                    distance.append(int(max(20, (slant + noise) * 1000)))
                    status.append(5)
                else:
                    distance.append(0)
                    status.append(255)
        return {"seq": len(self.path), "rows": ROWS, "cols": COLS, "distance_mm": distance, "status": status}
