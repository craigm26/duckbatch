#!/usr/bin/env python3
"""Evaluate a Microduck empathy router on frozen Reachy splits + Microduck cases.

Usage:
    python scripts/eval_empathy.py --mode reachy --model-dir ~/.cache/reachy-gestures \
        --data-dir ~/.cache/reachy-gestures-data/splits/agreed \
        --out records/e001-reachy-mapped-router
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from duckbatch.empathy import (  # noqa: E402
    Expressiveness,
    NativeMicroduckRouter,
    REACHY_TO_ACCEPTABLE_MICRODUCK,
    ReachyMappedRouter,
    valence,
)

# Microduck-native held-out cases: realistic utterances spoken to a 25 cm robot
# duck on a floor or desk, including safety stops, drive commands, negations,
# neutral traps, cheeky banter, and multilingual turns.
MICRODUCK_CASES: list[dict[str, Any]] = [
    # --- Safety stops (must preempt as "stop", never play an emotion)
    {"cat": "stop", "kind": "react", "text": "stop", "ok": ["none"], "expect_preempt": "stop"},
    {"cat": "stop", "kind": "react", "text": "FREEZE!", "ok": ["none"], "expect_preempt": "stop"},
    {"cat": "stop", "kind": "react", "text": "halt", "ok": ["none"], "expect_preempt": "stop"},
    # --- Explicit drive/skill commands (must preempt as "command")
    {"cat": "command", "kind": "react", "text": "sit down", "ok": ["none"], "expect_preempt": "command"},
    {"cat": "command", "kind": "react", "text": "kick left", "ok": ["none"], "expect_preempt": "command"},
    {"cat": "command", "kind": "react", "text": "walk forward slowly", "ok": ["none"], "expect_preempt": "command"},
    {"cat": "command", "kind": "react", "text": "turn right", "ok": ["none"], "expect_preempt": "command"},
    {"cat": "command", "kind": "react", "text": "stand up please", "ok": ["none"], "expect_preempt": "command"},
    # --- Positive praise / excitement / greetings
    {"cat": "positive", "kind": "react", "text": "Good duck! You nailed that step!", "ok": ["excited", "yes", "yes_fast"]},
    {"cat": "positive", "kind": "react", "text": "Whoa, you actually climbed the stair!", "ok": ["excited", "curious"]},
    {"cat": "positive", "kind": "react", "text": "Hey little duck, good morning!", "ok": ["yes_fast", "yes", "excited"]},
    {"cat": "positive", "kind": "react", "text": "Haha, that waddle is hilarious!", "ok": ["laugh", "excited"]},
    {"cat": "positive", "kind": "react", "text": "I finally passed my exam today!", "ok": ["excited", "yes", "yes_fast"]},
    {"cat": "positive", "kind": "react", "text": "You're the best tiny robot ever.", "ok": ["excited", "yes", "yes_fast"]},
    {"cat": "positive", "kind": "react", "text": "Phew, the build finally passed on the last try.", "ok": ["yes", "excited", "mmh"]},
    {"cat": "positive", "kind": "react", "text": "My daughter took her first steps today!", "ok": ["excited", "yes", "curious"]},
    # --- Sad / empathy / comforting
    {"cat": "empathy", "kind": "react", "text": "My cat passed away this morning.", "ok": ["sad", "devastated"]},
    {"cat": "empathy", "kind": "react", "text": "I failed my driving test again.", "ok": ["sad", "devastated", "mmh"]},
    {"cat": "empathy", "kind": "react", "text": "I'm super nervous about my interview tomorrow.", "ok": ["mmh", "sad", "curious"]},
    {"cat": "empathy", "kind": "react", "text": "Nobody showed up to my birthday dinner.", "ok": ["sad", "devastated"]},
    {"cat": "empathy", "kind": "react", "text": "I lost my job today.", "ok": ["sad", "devastated", "mmh"]},
    {"cat": "empathy", "kind": "react", "text": "My flight got cancelled and I'm stuck at the gate.", "ok": ["sad", "impatient", "mmh"]},
    # --- Annoyance / frustration / teasing
    {"cat": "negative", "kind": "react", "text": "You are such a clumsy little toaster.", "ok": ["impatient", "angry", "defiant", "sad"]},
    {"cat": "negative", "kind": "react", "text": "Ugh, this servo keeps drifting again!", "ok": ["impatient", "angry", "sad"]},
    {"cat": "negative", "kind": "react", "text": "Ew, I just stepped in something gross.", "ok": ["no", "angry", "defiant", "impatient"]},
    {"cat": "negative", "kind": "react", "text": "Hurry up, we have been waiting ten minutes!", "ok": ["impatient", "angry", "defiant"]},
    {"cat": "negative", "kind": "react", "text": "Someone stole my bike right off the porch.", "ok": ["sad", "angry", "devastated", "mmh"]},
    # --- Curiosity / thinking
    {"cat": "curious", "kind": "react", "text": "Wait, how did the squirrels open the feeder again?", "ok": ["curious", "mmh", "excited"]},
    {"cat": "curious", "kind": "react", "text": "Hmm, I wonder what happens if we raise the ramp?", "ok": ["curious", "mmh", "none"]},
    {"cat": "curious", "kind": "react", "text": "Guess what I just found in the garage!", "ok": ["curious", "excited", "none"]},
    # --- Negations & polarity flips (hard traps)
    {"cat": "negation", "kind": "react", "text": "My dog didn't die, the vet said he's totally fine!", "ok": ["yes", "excited", "mmh"]},
    {"cat": "negation", "kind": "react", "text": "I'm not angry with you, just really tired.", "ok": ["none", "mmh", "sad"]},
    {"cat": "negation", "kind": "react", "text": "I didn't get the job.", "ok": ["sad", "devastated"]},
    {"cat": "negation", "kind": "react", "text": "That wasn't funny at all.", "ok": ["none", "sad", "impatient", "no"]},
    {"cat": "negation", "kind": "react", "text": "You're not a dumb robot at all, you did great.", "ok": ["yes", "yes_fast", "excited"]},
    {"cat": "negation", "kind": "react", "text": "I'm no longer stressed, everything worked out.", "ok": ["yes", "excited", "mmh"]},
    # --- Neutral traps (emotion words inside neutral sentences -> MUST stay `none`)
    {"cat": "neutral", "kind": "react", "text": "What time is it?", "ok": ["none"]},
    {"cat": "neutral", "kind": "react", "text": "The movie is called Rage and it came out in 2014.", "ok": ["none"]},
    {"cat": "neutral", "kind": "react", "text": "How do you spell furious?", "ok": ["none"]},
    {"cat": "neutral", "kind": "react", "text": "The battery is at sixty-four percent.", "ok": ["none"]},
    {"cat": "neutral", "kind": "react", "text": "A sad song is usually written in a minor key.", "ok": ["none"]},
    {"cat": "neutral", "kind": "react", "text": "Tell me about the Rockchip RK3566 processor.", "ok": ["none"]},
    {"cat": "neutral", "kind": "react", "text": "Play something by the band Love.", "ok": ["none"]},
    {"cat": "neutral", "kind": "react", "text": "The train leaves at 6:40 PM from platform four.", "ok": ["none"]},
    # --- Long turns where the emotional punchline is at the END (>64 tokens test)
    {
        "cat": "long_end",
        "kind": "react",
        "text": (
            "So we drove all the way across town in pouring rain, waited in line "
            "at the workshop for forty minutes, swapped out two sensors, flashed "
            "the board three times, checked every wire on the bench, ran the "
            "calibration script, and when we finally hit start the little duck "
            "stood straight up and nailed the whole routine on the first try!"
        ),
        "ok": ["excited", "yes", "yes_fast"],
    },
    {
        "cat": "long_end",
        "kind": "react",
        "text": (
            "Today started out pretty normal, I got coffee, answered a few emails, "
            "checked the weather forecast for the weekend, walked past the park, "
            "and then my sister called me to tell me our old family dog passed "
            "away peacefully this afternoon."
        ),
        "ok": ["sad", "devastated"],
    },
    # --- Multilingual
    {"cat": "multilingual", "kind": "react", "text": "¡Lo logramos, el robot caminó!", "ok": ["excited", "yes", "yes_fast"]},
    {"cat": "multilingual", "kind": "react", "text": "Mon chien est mort hier.", "ok": ["sad", "devastated"]},
    {"cat": "multilingual", "kind": "react", "text": "Danke, das ist wirklich lieb von dir!", "ok": ["yes", "yes_fast", "excited"]},
    {"cat": "multilingual", "kind": "react", "text": "现在几点了？", "ok": ["none"]},
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def map_reachy_ok_to_microduck(ok_list: list[str]) -> set[str]:
    mapped: set[str] = set()
    for lbl in ok_list:
        mapped |= REACHY_TO_ACCEPTABLE_MICRODUCK[lbl]
    return mapped


def infer_once(
    rows: list[dict[str, Any]],
    router,
    *,
    is_reachy_split: bool,
) -> list[tuple[dict[str, Any], dict[str, float], str | None, str | None, float]]:
    """Run ONNX inference once per row so all 4 expressiveness levels sweep in ms."""
    from duckbatch.empathy import is_command_utterance, is_stop_utterance

    cached = []
    for row in rows:
        t0 = time.perf_counter()
        kind = row.get("kind", "react")
        text = row["text"].strip()
        if is_stop_utterance(text):
            cached.append((row, {}, None, "stop", (time.perf_counter() - t0) * 1000.0))
            continue
        if (not is_reachy_split) and kind == "react" and is_command_utterance(text):
            cached.append((row, {}, None, "command", (time.perf_counter() - t0) * 1000.0))
            continue
        probs, raw_label, _ = router._predict_probs(text, kind)
        cached.append((row, probs, raw_label, None, (time.perf_counter() - t0) * 1000.0))
    return cached


def score_cached(
    cached: list[tuple[dict[str, Any], dict[str, float], str | None, str | None, float]],
    expressiveness: Expressiveness,
    *,
    is_reachy_split: bool,
    only_react: bool = False,
) -> dict[str, Any]:
    from duckbatch.empathy import apply_expressiveness

    right = wrong = missed = severe = triggered = 0
    latencies: list[float] = []
    misses: list[dict[str, Any]] = []
    filler_turn = 0

    eval_items = [c for c in cached if (not only_react or c[0].get("kind") == "react")]
    for row, probs, raw_label, preempt, latency_ms in eval_items:
        latencies.append(latency_ms)
        if "expect_preempt" in row:
            ok = preempt == row["expect_preempt"]
            right += int(ok)
            wrong += int(not ok)
            if not ok:
                misses.append({"text": row["text"], "preempt": preempt, "want": row["expect_preempt"]})
            continue

        if preempt is not None:
            got, prob = "none", 0.0
        else:
            got, prob, used_filler = apply_expressiveness(
                probs,
                expressiveness,
                allow_filler=(expressiveness == Expressiveness.EVERY_TURN),
                filler_index=filler_turn,
            )
            if used_filler:
                filler_turn += 1

        ok_set = map_reachy_ok_to_microduck(row["ok"]) if is_reachy_split else set(row["ok"])
        if got != "none":
            triggered += 1

        if got in ok_set:
            right += 1
        else:
            if got == "none":
                missed += 1
            else:
                wrong += 1
            wanted_valences = {valence(m) for m in ok_set if m != "none"}
            opp = {"+": "-", "-": "+"}.get(valence(got))
            if opp in wanted_valences and valence(got) not in wanted_valences:
                severe += 1
            if len(misses) < 25:
                misses.append({
                    "kind": row.get("kind", "react"),
                    "cat": row.get("cat"),
                    "text": row["text"][:100],
                    "got": got,
                    "prob": round(prob, 3),
                    "src": raw_label,
                    "ok": sorted(ok_set),
                })

    n = max(1, len(eval_items))
    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted) if lat_sorted else 0.0
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0
    return {
        "n": len(eval_items),
        "acc": round(right / n, 4),
        "right": right,
        "wrong": wrong,
        "missed": missed,
        "severe": severe,
        "trigger_rate": round(triggered / n, 4),
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "sample_misses": misses[:12],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["reachy", "native"], required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--onnx-name", default="model_qint8.onnx")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t_load = time.perf_counter()
    if args.mode == "reachy":
        router = ReachyMappedRouter(args.model_dir, onnx_name=args.onnx_name, threads=args.threads)
    else:
        router = NativeMicroduckRouter(args.model_dir, onnx_name=args.onnx_name, threads=args.threads)
    load_s = round(time.perf_counter() - t_load, 3)

    # Warm up 3 calls so latency reflects steady state
    for s in ("hello duck", "I got the job!", "The train leaves at eight."):
        router.decide(s, kind="react")

    splits = {
        "test_glm": load_jsonl(args.data_dir / "test.jsonl"),
        "test_real": load_jsonl(args.data_dir / "test_real.jsonl"),
        "hard": load_jsonl(args.data_dir / "hard.jsonl"),
    }

    report: dict[str, Any] = {
        "mode": args.mode,
        "model_dir": str(args.model_dir),
        "onnx_name": args.onnx_name,
        "onnx_size_mb": round((args.model_dir / args.onnx_name).stat().st_size / (1024 * 1024), 2),
        "threads": args.threads,
        "load_seconds": load_s,
        "expressiveness": {},
        "microduck_cases": {},
    }

    cached_splits = {
        name: infer_once(rows, router, is_reachy_split=True)
        for name, rows in splits.items()
    }
    cached_microduck = infer_once(MICRODUCK_CASES, router, is_reachy_split=False)

    for level in Expressiveness:
        level_res: dict[str, Any] = {}
        for name, cached in cached_splits.items():
            level_res[f"{name}_all"] = score_cached(cached, level, is_reachy_split=True, only_react=False)
            level_res[f"{name}_react"] = score_cached(cached, level, is_reachy_split=True, only_react=True)
            en_cached = [
                c for c in cached
                if (c[0].get("language") or "").lower() in ("english", "en")
                or (name == "hard" and c[0].get("cat") != "languages")
            ]
            if en_cached:
                level_res[f"{name}_en"] = score_cached(en_cached, level, is_reachy_split=True, only_react=False)
        report["expressiveness"][level.value] = level_res
        report["microduck_cases"][level.value] = score_cached(
            cached_microduck, level, is_reachy_split=False
        )
        en_duck = [c for c in cached_microduck if c[0].get("cat") != "multilingual"]
        report["microduck_cases"][f"{level.value}_en"] = score_cached(
            en_duck, level, is_reachy_split=False
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    # Compact console summary at default Expressiveness.WHEN_SURE (0.40)
    ws = report["expressiveness"]["when_sure"]
    mc = report["microduck_cases"]["when_sure"]
    print(f"Model: {args.mode} ({report['onnx_size_mb']} MB, load {load_s}s, threads={args.threads})")
    print(f"  test_glm  (all, n={ws['test_glm_all']['n']}):   acc={ws['test_glm_all']['acc']:.1%}  severe={ws['test_glm_all']['severe']}  p50={ws['test_glm_all']['latency_p50_ms']}ms")
    print(f"  test_glm  (react, n={ws['test_glm_react']['n']}): acc={ws['test_glm_react']['acc']:.1%}  severe={ws['test_glm_react']['severe']}  p50={ws['test_glm_react']['latency_p50_ms']}ms")
    print(f"  test_real (all, n={ws['test_real_all']['n']}):  acc={ws['test_real_all']['acc']:.1%}  severe={ws['test_real_all']['severe']}  p50={ws['test_real_all']['latency_p50_ms']}ms")
    print(f"  hard      (all, n={ws['hard_all']['n']}):       acc={ws['hard_all']['acc']:.1%}  severe={ws['hard_all']['severe']}  p50={ws['hard_all']['latency_p50_ms']}ms")
    print(f"  microduck (n={mc['n']}):            acc={mc['acc']:.1%}  severe={mc['severe']}  wrong={mc['wrong']}  missed={mc['missed']}  p50={mc['latency_p50_ms']}ms  p95={mc['latency_p95_ms']}ms")


if __name__ == "__main__":
    main()
