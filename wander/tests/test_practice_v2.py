"""Practice duck v2: the verbs an agent host asks for, in the real wire's shapes; fixtures that make
things happen on cue; and an ordered log of everything sent. No hardware, no simulator."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import practice  # noqa: E402
from fixtures import LaneDropped, Script  # noqa: E402
from lane_api import LaneBlocked  # noqa: E402
from practice import CALLS, NOD_SKILL, PracticeDuck  # noqa: E402


def duck_at(script=None, t0=0.0):
    t = [t0]
    duck = PracticeDuck(budget=None, clock=lambda: t[0], auto=False, script=script)
    return duck, t


def run(duck, t, seconds, dt=0.05):
    for _ in range(int(round(seconds / dt))):
        t[0] += dt
        duck.step(t[0])


# -- the verbs, in their shapes ---------------------------------------------------------------------
def test_skills_is_a_skills_result_with_the_nod():
    duck, _ = duck_at()
    got = duck.call("robot.skills")
    assert set(got) == {"skills", "built_in"}
    for s in got["skills"]:
        assert {"name", "path", "duration", "command", "chain", "unwind", "unwind_s"} <= set(s)
    names = [s["name"] for s in got["skills"]] + got["built_in"]
    assert NOD_SKILL in names and {"kick_left", "kick_right", "roulade", "ground_pick", "sit_toggle"} <= set(names)


def test_the_nod_name_is_one_constant():
    src = Path(practice.__file__).read_text()
    assert src.count(f'"{NOD_SKILL}"') == 1, "the nod's name lives in NOD_SKILL and nowhere else"


def test_health_is_a_health_result_with_a_battery():
    duck, _ = duck_at()
    got = duck.call("robot.health")
    assert {"healthy", "degraded", "control_loop", "battery", "bus"} <= set(got)
    assert set(got["battery"]) == {"volts", "percent"}
    assert "loop" not in got and "hz" not in got["control_loop"]


def test_look_is_a_look_result_and_turns_the_head():
    duck, _ = duck_at()
    got = duck.call("robot.look", {"x": 1.0, "y": 1.0, "z": 0.09})
    assert set(got) == {"head", "clamped"} and "accepted" not in got
    assert got["head"]["head_yaw"] == pytest.approx(math.pi / 4)
    assert duck.head[2] == pytest.approx(math.pi / 4)
    behind = duck.call("robot.look", {"x": -1.0, "y": 0.1, "z": 0.0})
    assert behind["clamped"] is True


def test_mode_answers_mode_and_autonomous():
    duck, _ = duck_at()
    assert duck.call("robot.mode") == {"mode": "walk", "autonomous": False}


def test_do_answers_an_intent_result():
    duck, _ = duck_at()
    assert duck.call("robot.do", {"skill": NOD_SKILL}) == {"accepted": True}
    refused = duck.call("robot.do", {"skill": "moonwalk"})
    assert refused["accepted"] is False and "moonwalk" in refused["reason"]


@pytest.mark.parametrize("method", ["robot.relax", "robot.shutdown", "robot.rebootMotors", "robot.loadPolicy",
                                    "robot.setSkill", "robot.removeSkill", "map.wipe", "robot.enable"])
def test_dangerous_and_unknown_calls_still_raise(method):
    duck, _ = duck_at()
    with pytest.raises(RuntimeError, match="is not something the practice duck does"):
        duck.call(method, {})
    with pytest.raises(RuntimeError, match="is not something the practice duck does"):
        duck.notify(method, {})
    assert duck.log[-1].outcome == "refused" and duck.log[-1].method == method


def test_relax_and_shutdown_are_not_answered_calls():
    assert "robot.relax" not in CALLS and "robot.shutdown" not in CALLS


# -- the deadman -------------------------------------------------------------------------------------
def test_a_stale_twist_is_zeroed_after_500_ms():
    duck, t = duck_at()
    duck.notify("robot.move", {"vx": 0.1, "vy": 0.0, "vyaw": 0.0})
    run(duck, t, 0.4)
    assert duck.v > 0.0
    run(duck, t, 2.0)                       # nothing new sent: the twist goes stale at 0.5 s
    assert duck.v < 0.01


# -- the ordered log ---------------------------------------------------------------------------------
def test_the_log_keeps_calls_and_notifies_in_order():
    duck, t = duck_at()
    duck.call("robot.subscribe", {"hz": 2})
    duck.notify("robot.move", {"vx": 0.1, "vy": 0, "vyaw": 0})
    t[0] += 0.25
    duck.notify("robot.move", {"vx": 0.1, "vy": 0, "vyaw": 0})
    hold = duck.mark()                      # the HOLD happens here
    duck.call("robot.stop", {})
    duck.notify("robot.head", {"neck_pitch": 0, "head_pitch": 0, "head_yaw": 0, "head_roll": 0})
    assert duck.methods() == ["robot.subscribe", "robot.move", "robot.move", "robot.stop", "robot.head"]
    after = duck.after(hold)
    assert after[0].method == "robot.stop" and after[0].kind == "call"
    assert not any(e.method == "robot.move" for e in after)
    seqs = [e.seq for e in duck.log]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


# -- fixtures on robot.state -------------------------------------------------------------------------
def state_at(script, seconds):
    duck, t = duck_at(script)
    duck.call("robot.subscribe", {"hz": 2})
    run(duck, t, seconds)
    got, _ = duck.latest("robot.state")
    return duck, got


@pytest.mark.parametrize("flag,make", [
    ("fallen", lambda s: s.fallen(at=1.0)),
    ("picked_up", lambda s: s.picked_up(at=1.0, until=3.0)),
    ("limp", lambda s: s.limp(at=1.0, until=3.0)),
])
def test_each_safety_fixture_shows_on_the_state_stream(flag, make):
    _, before = state_at(make(Script()), 0.6)
    assert before["safety"][flag] is False
    _, during = state_at(make(Script()), 1.6)
    assert during["safety"][flag] is True
    if flag != "fallen":
        _, later = state_at(make(Script()), 3.6)
        assert later["safety"][flag] is False


def test_a_lifted_duck_does_not_walk():
    duck, t = duck_at(Script().picked_up(at=0.0))
    x0 = duck.x
    for _ in range(20):
        duck.notify("robot.move", {"vx": 0.1, "vy": 0, "vyaw": 0})
        run(duck, t, 0.1)
    assert duck.x == x0


def test_the_battery_falls_as_scripted_on_health_and_state():
    script = Script().battery_drop(at=1.0, over_s=10.0, to_volts=7.0, to_percent=10.0)
    duck, t = duck_at(script)
    duck.call("robot.subscribe", {})
    start = duck.call("robot.health")["battery"]
    run(duck, t, 6.0)
    mid = duck.call("robot.health")["battery"]
    run(duck, t, 10.0)
    end = duck.call("robot.health")["battery"]
    assert start["percent"] > mid["percent"] > end["percent"] == 10.0
    assert start["volts"] > mid["volts"] > end["volts"] == 7.0
    state, _ = duck.latest("robot.state")
    assert state["battery"] == end


def test_a_dropped_lane_raises_returns_false_and_goes_quiet():
    duck, t = duck_at(Script().lane_drop(at=1.0))
    duck.call("robot.subscribe", {})
    run(duck, t, 0.8)
    _, arrived = duck.latest("robot.state")
    duck.notify("robot.move", {"vx": 0.1, "vy": 0, "vyaw": 0})
    run(duck, t, 0.4)
    with pytest.raises(LaneDropped):
        duck.call("robot.stop", {})
    assert duck.notify("robot.move", {"vx": 0.1, "vy": 0, "vyaw": 0}) is False
    run(duck, t, 2.0)
    assert duck.latest("robot.state")[1] == arrived      # nothing has come back since the drop
    assert duck.v < 0.01                                 # and the deadman stopped it
    assert duck.log[-1].outcome == "dropped"


def test_a_429_answers_lane_blocked_and_keeps_the_stream():
    duck, t = duck_at(Script().lane_429(at=1.0, until=5.0, retry_after_s=30.0))
    duck.call("robot.subscribe", {})
    run(duck, t, 1.2)
    got = duck.call("robot.stop", {})
    assert isinstance(got, LaneBlocked) and not got and got.retry_after_s == 30.0
    sent = duck.notify("robot.move", {"vx": 0.1, "vy": 0, "vyaw": 0})
    assert isinstance(sent, LaneBlocked) and not sent
    _, before = duck.latest("robot.state")
    run(duck, t, 1.0)
    assert duck.latest("robot.state")[1] > before        # the robot's stream still arrives
    assert duck.twist == (0.0, 0.0, 0.0)                 # the blocked move never reached it
    run(duck, t, 3.0)
    assert duck.call("robot.mode") == {"mode": "walk", "autonomous": False}   # over after `until`


def test_a_script_rejects_what_it_cannot_mean():
    with pytest.raises(ValueError):
        Script().picked_up(at=2.0, until=1.0)
    with pytest.raises(ValueError):
        Script().battery_drop(at=0.0, to_volts=7.0, to_percent=140.0)


def test_sound_is_a_call_answered_with_an_intent_result():
    duck, _ = duck_at()
    assert duck.call("robot.sound", {"tag": "greet"}) == {"accepted": True}
