"""Unit tests for the Microduck empathy router (no ONNX model required)."""

from __future__ import annotations

from duckbatch.empathy import (
    BENIGN_FILLERS,
    MICRODUCK_EMOTION_SET,
    NEGATIVE_EMOTIONS,
    REACHY_TO_ACCEPTABLE_MICRODUCK,
    REACHY_TO_MICRODUCK,
    CancellationGate,
    Expressiveness,
    StubEmpathyRouter,
    apply_expressiveness,
    is_command_utterance,
    is_stop_utterance,
    truncate_last_tokens,
    valence,
)


def test_mapping_stays_inside_closed_microduck_vocabulary():
    for reachy_label, (duck_emotion, _) in REACHY_TO_MICRODUCK.items():
        assert duck_emotion in MICRODUCK_EMOTION_SET, f"{reachy_label} -> {duck_emotion}"
    for reachy_label, ok_set in REACHY_TO_ACCEPTABLE_MICRODUCK.items():
        assert ok_set <= MICRODUCK_EMOTION_SET, f"{reachy_label} -> {ok_set}"


def test_last_64_tokens_keeps_cls_sep_and_punchline():
    ids = [101] + list(range(1, 100)) + [102]
    out = truncate_last_tokens(ids, max_tokens=64)
    assert len(out) == 64
    assert out[0] == 101
    assert out[-1] == 102
    assert out[1:-1] == list(range(38, 100))


def test_stop_words_preempt_and_bump_cancellation_counter():
    gate = CancellationGate()
    router = StubEmpathyRouter(
        lambda text, kind: {"angry": 0.99, "none": 0.01},
        gate=gate,
    )
    gen0 = gate.generation
    dec = router.decide("STOP!")
    assert dec.preempted_by == "stop"
    assert not dec.should_play
    assert dec.to_rpc() is None
    assert gate.generation == gen0 + 1


def test_explicit_commands_preempt_emotion_on_react():
    router = StubEmpathyRouter(lambda text, kind: {"excited": 0.95, "none": 0.05})
    assert is_command_utterance("kick left")
    assert is_command_utterance("Please walk forward slowly")
    dec = router.decide("sit down", kind="react")
    assert dec.preempted_by == "command"
    assert not dec.should_play


def test_cancellation_counter_drops_stale_decision_without_poisoning_next():
    gate = CancellationGate()

    def slow_predict(text: str, kind: str) -> dict[str, float]:
        if "stale" in text:
            gate.cancel()  # simulate an explicit skill/Stop arriving mid-inference
        return {"excited": 0.95, "none": 0.05}

    router = StubEmpathyRouter(slow_predict, gate=gate)
    stale = router.decide("stale good news")
    assert stale.preempted_by == "cancelled"
    assert not stale.should_play

    fresh = router.decide("fresh good news")
    assert fresh.preempted_by is None
    assert fresh.emotion == "excited"
    assert fresh.to_rpc() == {"method": "robot.do", "params": {"skill": "excited"}}


def test_expressiveness_thresholds_use_best_non_none_probability():
    # Even when `none` wins (0.85), `even_when_unsure` (0.05) still triggers `curious` (0.12).
    probs = {"none": 0.85, "curious": 0.12, "sad": 0.03}
    e_hi, _, _ = apply_expressiveness(probs, Expressiveness.WHEN_NECESSARY)
    e_mid, _, _ = apply_expressiveness(probs, Expressiveness.WHEN_SURE)
    e_lo, _, _ = apply_expressiveness(probs, Expressiveness.EVEN_WHEN_UNSURE)
    assert e_hi == "none"
    assert e_mid == "none"
    assert e_lo == "curious"


def test_every_turn_filler_never_picks_negative_emotion():
    probs = {"none": 0.98, "angry": 0.015, "devastated": 0.005}
    for i in range(6):
        emotion, _, used_filler = apply_expressiveness(
            probs, Expressiveness.EVERY_TURN, allow_filler=True, filler_index=i
        )
        assert used_filler
        assert emotion in BENIGN_FILLERS
        assert emotion not in NEGATIVE_EMOTIONS
        assert valence(emotion) == "0"


def test_microduck_native_train_and_eval_have_zero_overlap():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    def _load(rel: str):
        spec = importlib.util.spec_from_file_location(rel, root / rel)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    train_mod = _load("scripts/train_empathy_student.py")
    eval_mod = _load("scripts/eval_empathy.py")
    train_texts = {r["text"].strip().lower() for r in train_mod.MICRODUCK_NATIVE_TRAIN}
    eval_texts = {r["text"].strip().lower() for r in eval_mod.MICRODUCK_CASES}
    assert train_texts.isdisjoint(eval_texts), f"Overlap: {train_texts & eval_texts}"


def test_pool_loader_deduplicates_held_out_and_repeats(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "train_empathy_student", root / "scripts" / "train_empathy_student.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pool_file = tmp_path / "gen_pool_test.jsonl"
    pool_file.write_text(
        "\n".join([
            json.dumps({
                "kind": "react",
                "language": "English",
                "sentences": ["Held out sentence!", "Fresh sentence one.", "fresh sentence one."],
            }),
            json.dumps({
                "kind": "react",
                "language": "French",
                "sentences": ["Phrase française."],
            }),
        ]) + "\n"
    )
    held_out = {("react", "held out sentence!")}
    seen: set[tuple[str, str]] = set()
    en_only = mod.load_pool_rows(tmp_path, "en", held_out, seen)
    assert [r["text"] for r in en_only] == ["Fresh sentence one."]
    assert en_only[0]["ok"] is None

    seen_all: set[tuple[str, str]] = set()
    all_langs = mod.load_pool_rows(tmp_path, "all", held_out, seen_all)
    assert [r["text"] for r in all_langs] == ["Fresh sentence one.", "Phrase française."]
