"""wander's control lane as a library, against a rendezvous on loopback. No real lane, no real token:
every token here is a made-up string in a temporary file."""
import logging
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lane_api  # noqa: E402
from fake_rendezvous import FakeRendezvous  # noqa: E402
from lane_api import Lane, LaneBlocked, LaneDown, LaneError, TokenFileError, read_token, user_agent  # noqa: E402

FAKE_TOKEN = "hf_fakeTOKENfortestsONLY0123456789"


@pytest.fixture
def token_file(tmp_path):
    p = tmp_path / "lane-token"
    p.write_text(FAKE_TOKEN + "\n")
    os.chmod(p, 0o600)
    return p


@pytest.fixture
def fake():
    f = FakeRendezvous()
    yield f
    f.close()


def wait_for(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def open_lane(token_file, fake, **kw):
    lane = Lane(token_file, "duck-peer-1", "lane-tests", base=fake.url, **kw)
    assert lane.connect() is True
    return lane


# -- the token ---------------------------------------------------------------------------------------
def test_no_token_file_no_lane():
    with pytest.raises(TokenFileError, match="no token file given"):
        read_token(None)
    with pytest.raises(TokenFileError):
        read_token("")


def test_the_token_is_never_taken_from_the_environment(monkeypatch, fake):
    monkeypatch.setenv("HF_TOKEN", FAKE_TOKEN)
    with pytest.raises(TokenFileError):
        Lane(None, "duck-peer-1", "lane-tests", base=fake.url)   # type: ignore[arg-type]


def test_a_token_others_can_read_is_refused(token_file):
    os.chmod(token_file, 0o644)
    with pytest.raises(TokenFileError, match="chmod 600") as e:
        read_token(token_file)
    assert FAKE_TOKEN not in str(e.value)


def test_a_token_inside_the_repo_is_refused():
    inside = Path(lane_api.__file__)                 # any file in the repo will do
    with pytest.raises(TokenFileError, match="inside this repository"):
        read_token(inside)


def test_a_file_that_is_not_one_token_is_refused(tmp_path):
    p = tmp_path / "two"
    p.write_text("secretHALF1 secretHALF2\n")
    os.chmod(p, 0o600)
    with pytest.raises(TokenFileError) as e:
        read_token(p)
    assert "secretHALF" not in str(e.value)


def test_the_token_does_not_print_itself(token_file, fake):
    token = read_token(token_file)
    assert FAKE_TOKEN not in repr(token) and FAKE_TOKEN not in str(token)
    lane = Lane(token_file, "duck-peer-1", "lane-tests", base=fake.url)
    assert FAKE_TOKEN not in repr(lane) and FAKE_TOKEN not in str(vars(lane))


def test_the_token_never_reaches_a_log(token_file, fake, caplog):
    caplog.set_level(logging.DEBUG)
    lane = open_lane(token_file, fake)
    lane.subscribe()
    lane.notify_move(0.05)
    lane.stop_now()
    fake.block_with = 429
    lane.notify_move(0.05)
    assert wait_for(lambda: lane.blocked is not None) or lane.stop_now() is not True
    lane.close()
    text = "\n".join(r.getMessage() for r in caplog.records) + caplog.text
    assert text and FAKE_TOKEN not in text
    # and it did go out, as a bearer token, so the test above is not vacuous
    assert any(r["headers"].get("authorization") == f"Bearer {FAKE_TOKEN}" for r in fake.received)


# -- who we are --------------------------------------------------------------------------------------
def test_every_request_names_the_client(token_file, fake):
    lane = open_lane(token_file, fake)
    lane.subscribe()
    lane.stop_now()
    lane.close()
    agents = {r["headers"].get("User-Agent") for r in fake.received}
    assert agents == {user_agent("lane-tests")}
    ua = agents.pop()
    assert ua.startswith("lane-tests duckbatch-lane/") and "third-party" in ua and "+https://" in ua


def test_a_client_name_is_required():
    for bad in ("", "x" * 200, "bad\nname", None):
        with pytest.raises(ValueError):
            user_agent(bad)   # type: ignore[arg-type]


# -- calls and the stop --------------------------------------------------------------------------------
def test_connect_then_call_answers_on_the_stream(token_file, fake):
    lane = open_lane(token_file, fake)
    assert lane.call("robot.mode") == {"mode": "walk", "autonomous": False}
    lane.close()
    kinds = [r["body"].get("type") for r in fake.received if r["body"]]
    assert kinds[:2] == ["setPeerStatus", "startSession"] and "endSession" in kinds


def test_notifications_from_the_duck_are_kept(token_file, fake):
    lane = open_lane(token_file, fake)
    fake.push({"type": "peer", "sessionId": "session-1",
               "rpc": {"jsonrpc": "2.0", "method": "robot.state", "params": {"safety": {"fallen": False}}}})
    assert wait_for(lambda: lane.latest("robot.state")[0] is not None)
    assert lane.latest("robot.state")[0] == {"safety": {"fallen": False}}
    lane.close()


def test_stop_now_goes_ahead_of_twenty_queued_moves(token_file, fake):
    lane = open_lane(token_file, fake, send_every_s=0.2)
    for _ in range(20):
        assert lane.notify_move(0.1) is True
    assert lane.queued() >= 18
    assert lane.stop_now() is True
    assert lane.queued() == 0
    assert wait_for(lambda: lane.stop_answered_at is not None)
    time.sleep(0.5)                              # anything still on its way gets here
    methods = fake.rpc_methods()
    first_stop = methods.index("robot.stop")
    assert first_stop <= 1, methods              # at most the one move already on the wire
    assert "robot.move" not in methods[first_stop:], "no move after the stop"
    lane.close()


def test_a_queued_motion_call_is_dropped_by_stop_and_never_follows_it(token_file, fake):
    import threading
    lane = open_lane(token_file, fake, send_every_s=0.3)
    for _ in range(3):
        assert lane.notify_move(0.1) is True
    answers = {}
    t = threading.Thread(target=lambda: answers.setdefault(
        "do", lane.call("robot.do", {"skill": "kick_left"}, timeout=3.0)))
    t.start()
    assert wait_for(lambda: lane.queued() >= 3)
    assert lane.stop_now() is True
    t.join(timeout=5.0)
    got = answers["do"]
    assert isinstance(got, LaneDown) and not got and "dropped by stop" in got.reason
    time.sleep(0.8)
    methods = fake.rpc_methods()
    after = methods[methods.index("robot.stop"):]
    assert "robot.do" not in methods, methods
    assert "robot.move" not in after, methods
    lane.close()


def test_stop_keeps_queued_reads(token_file, fake):
    lane = open_lane(token_file, fake, send_every_s=0.3)
    lane.notify_move(0.1)
    lane.notify_move(0.1)
    import threading
    answers = {}
    t = threading.Thread(target=lambda: answers.setdefault("mode", lane.call("robot.mode", timeout=3.0)))
    t.start()
    assert wait_for(lambda: lane.queued() >= 2)
    assert lane.stop_now() is True
    t.join(timeout=5.0)
    assert answers["mode"] == {"mode": "walk", "autonomous": False}
    lane.close()


def test_a_later_429_extends_the_block(token_file, fake):
    t = [0.0]
    lane = open_lane(token_file, fake, clock=lambda: t[0])
    fake.block_with = 429
    fake.retry_after = "5"
    assert isinstance(lane.call("robot.mode", timeout=3.0), LaneBlocked)
    assert lane.blocked.until == 5.0
    t[0] = 4.0
    fake.retry_after = "30"
    assert isinstance(lane.stop_now(), LaneBlocked)     # the stop still tries, and is refused again
    assert lane.blocked.until == 34.0
    t[0] = 6.0
    fake.block_with = None
    assert lane.unblock() is False               # the newer window has not ended
    lane.close()


def test_a_move_on_the_wire_when_stop_is_called_is_followed_by_another_stop(token_file):
    fake = FakeRendezvous(send_delay_s=0.3)      # every POST takes a while
    try:
        lane = open_lane(token_file, fake)
        lane.notify_move(0.1)
        assert wait_for(lambda: fake.rpc_methods() == ["robot.move"])   # it is in flight now
        assert lane.stop_now() is True
        assert wait_for(lambda: fake.rpc_methods().count("robot.stop") == 2)
        assert fake.rpc_methods()[-1] == "robot.stop"
        lane.close()
    finally:
        fake.close()


def test_a_429_is_lane_blocked_and_blocks_further_sends(token_file, fake):
    lane = open_lane(token_file, fake)
    fake.block_with = 429
    lane.notify_move(0.1)
    assert wait_for(lambda: lane.blocked is not None)
    blocked = lane.blocked
    assert isinstance(blocked, LaneBlocked) and not blocked
    assert blocked.retry_after_s == 30.0 and "fake-edge" in blocked.answered_by
    before = len(fake.received)
    fake.block_with = None                       # even once the edge would let it through ...
    for _ in range(5):
        assert isinstance(lane.notify_move(0.1), LaneBlocked)
    assert isinstance(lane.call("robot.mode"), LaneBlocked)
    time.sleep(0.3)
    assert len(fake.received) == before          # ... nothing more was sent
    assert lane.unblock() is False               # and not before the Retry-After
    lane.close()


def test_a_blocked_lane_still_tries_one_stop(token_file, fake):
    lane = open_lane(token_file, fake)
    fake.block_with = 429
    lane.notify_move(0.1)
    assert wait_for(lambda: lane.blocked is not None)
    got = lane.stop_now()
    assert isinstance(got, LaneBlocked) and not got
    assert fake.rpc_methods()[-1] == "robot.stop"
    lane.close()


def test_a_429_while_a_call_waits_answers_the_call_lane_blocked(token_file, fake):
    lane = open_lane(token_file, fake)
    fake.block_with = 429
    assert isinstance(lane.call("robot.mode", timeout=3.0), LaneBlocked)
    lane.close()


def test_unblock_after_retry_after(token_file, fake):
    t = [0.0]
    lane = open_lane(token_file, fake, clock=lambda: t[0])
    fake.block_with = 429
    fake.retry_after = "5"
    assert isinstance(lane.call("robot.mode", timeout=3.0), LaneBlocked)
    assert lane.unblock() is False
    t[0] = 6.0
    fake.block_with = None
    assert lane.unblock() is True
    assert lane.call("robot.mode") == {"mode": "walk", "autonomous": False}
    lane.close()


def test_a_lane_that_is_not_connected_answers_lane_down(token_file, fake):
    lane = Lane(token_file, "duck-peer-1", "lane-tests", base=fake.url)
    for got in (lane.notify_move(0.1), lane.call("robot.mode"), lane.stop_now()):
        assert isinstance(got, LaneDown) and not got


def test_a_stream_that_ends_takes_the_lane_down(token_file, fake):
    lane = open_lane(token_file, fake)
    fake.end_streams()
    assert wait_for(lambda: lane.down is not None)
    assert isinstance(lane.notify_move(0.1), LaneDown)
    lane.close()


def test_connect_refused_with_429_raises_lane_error_carrying_lane_blocked(token_file, fake):
    fake.block_with = 429
    with pytest.raises(LaneError) as e:
        lane_api.connect(token_file, "duck-peer-1", "lane-tests", base=fake.url)
    assert isinstance(e.value.result, LaneBlocked)


def test_the_queue_is_paced_and_bounded(token_file, fake):
    lane = open_lane(token_file, fake, send_every_s=0.5, max_queue=5)
    for _ in range(12):
        assert lane.notify_move(0.1) is True
    assert lane.queued() <= 5
    lane.stop_now()
    lane.close()


def test_the_module_reads_no_environment_and_no_default_path():
    src = Path(lane_api.__file__).read_text()
    for banned in ("os.environ", "getenv", "get_token", "huggingface_hub", ".cache/huggingface", "HF_TOKEN"):
        assert banned not in src, banned
