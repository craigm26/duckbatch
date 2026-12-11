"""Things that happen to a practice duck on cue: a fall, a lift, a limp policy, a battery running
down, a lane that drops, and a `429`.

A script is a list of events on the duck's own clock, in seconds after the duck was made. Give it to
`PracticeDuck(script=...)` and the duck reports each one where a real duck would: the fall, lift and
limp flags in `robot.state`'s `safety` block, the battery in `robot.health` and `robot.state`, and
the lane's two failures in how `call` and `notify` answer.

    script = (Script()
              .fallen(at=2.0)
              .picked_up(at=5.0, until=7.0)
              .battery_drop(at=0.0, over_s=30.0, to_volts=7.0, to_percent=10.0)
              .lane_429(at=10.0, until=70.0, retry_after_s=60.0))

**What each lane failure looks like from the caller's side.**

- `lane_drop`: every `call` raises `LaneDropped`, every `notify` answers `False`, and no state or
  depth arrives. The duck itself keeps its last twist until robotd's 500 ms deadman zeroes it,
  because nothing more reaches it.
- `lane_429`: every `call` and `notify` answers a `lane_api.LaneBlocked`, which is falsy, so a caller
  that only checks truth still sees a refusal. Notifications still arrive: a 429 is on the sending
  token, not on the robot's stream. Nothing sent reaches the duck, so the deadman zeroes it here too.

No event is random. A script runs the same way every time on the same clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field

FLAGS = ("fallen", "picked_up", "limp")
LANE = ("lane_drop", "lane_429")
KINDS = FLAGS + LANE + ("battery",)

# The practice duck's battery before any script touches it: duck-ipc-proto's HealthResult as the
# mock robotd transcribes it (`battery: {volts: 7.9, percent: 64.0}`).
START_VOLTS = 7.9
START_PERCENT = 64.0


class LaneDropped(ConnectionError):
    """The lane to the practice duck is gone, as a scripted `lane_drop` has it."""


@dataclass(frozen=True)
class Event:
    kind: str
    at: float                                  # seconds after the duck was made
    until: float | None = None                 # None: for the rest of the run
    volts: float | None = None                 # battery only: where it ends up
    percent: float | None = None
    over_s: float = 0.0                        # battery only: how long the drop takes
    retry_after_s: float | None = None         # lane_429 only: what the 429 says

    def active(self, t: float) -> bool:
        return t >= self.at and (self.until is None or t < self.until)


@dataclass
class Script:
    events: list[Event] = field(default_factory=list)

    def _add(self, event: Event) -> "Script":
        if event.kind not in KINDS:
            raise ValueError(f"{event.kind!r} is not a fixture event; it is one of {', '.join(KINDS)}")
        if event.at < 0 or (event.until is not None and event.until <= event.at):
            raise ValueError(f"{event.kind}: `until` must come after `at`, and `at` cannot be negative")
        self.events.append(event)
        self.events.sort(key=lambda e: e.at)
        return self

    def fallen(self, at: float) -> "Script":
        """A fall. A fallen duck does not get up by itself, so this one has no `until`."""
        return self._add(Event("fallen", at))

    def picked_up(self, at: float, until: float | None = None) -> "Script":
        return self._add(Event("picked_up", at, until))

    def limp(self, at: float, until: float | None = None) -> "Script":
        return self._add(Event("limp", at, until))

    def battery_drop(self, at: float, to_volts: float, to_percent: float, over_s: float = 0.0) -> "Script":
        if not 0.0 <= to_percent <= 100.0 or to_volts <= 0:
            raise ValueError("battery_drop: percent is 0 to 100, and volts are above zero")
        return self._add(Event("battery", at, None, volts=to_volts, percent=to_percent, over_s=max(0.0, over_s)))

    def lane_drop(self, at: float, until: float | None = None) -> "Script":
        return self._add(Event("lane_drop", at, until))

    def lane_429(self, at: float, until: float | None = None, retry_after_s: float | None = 60.0) -> "Script":
        return self._add(Event("lane_429", at, until, retry_after_s=retry_after_s))

    # -- reading it -------------------------------------------------------------------------------
    def flag(self, kind: str, t: float) -> bool:
        return any(e.kind == kind and e.active(t) for e in self.events)

    def lane(self, t: float) -> Event | None:
        """The lane failure in force at `t`, a drop first: a dropped lane cannot also answer 429."""
        live = [e for e in self.events if e.kind in LANE and e.active(t)]
        live.sort(key=lambda e: LANE.index(e.kind))
        return live[0] if live else None

    def battery(self, t: float) -> tuple[float, float]:
        """(volts, percent) at `t`. Each drop starts from wherever the last one left it."""
        volts, percent = START_VOLTS, START_PERCENT
        for e in self.events:
            if e.kind != "battery" or t < e.at:
                continue
            k = 1.0 if e.over_s <= 0 else min(1.0, (t - e.at) / e.over_s)
            volts += k * (e.volts - volts)
            percent += k * (e.percent - percent)
        return round(volts, 3), round(percent, 2)
