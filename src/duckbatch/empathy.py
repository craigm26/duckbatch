"""Speech-reactive empathy router for the Pollen Microduck.

Maps a spoken or typed user turn (or a companion reply) to Microduck's closed
emotion library (`robotd/emotions/`: 13 `robot.do` skills + `none`, with
optional `DuckSound` companion tags) using a small local int8 ONNX encoder.

Design lessons carried over from HuggingFaceM4/reachy-gestures:
  1. Whole-turn scoring, keeping the LAST 64 tokens (people put the emotional
     point at the end; splitting multi-sentence turns drops accuracy and spikes
     opposite-feeling mistakes).
  2. Expressiveness thresholds apply to the best non-`none` emotion probability,
     not the winning class, so lowering the threshold actually makes the duck
     more expressive without letting random negative emotions fire on neutral
     text.
  3. Stop words (`stop`, `freeze`, `halt`) preempt classification immediately,
     and a monotonic cancellation counter drops any in-flight decision started
     before an explicit Stop / drive / skill order without wedging later turns.
  4. Runs on 1 CPU thread off the control loop — never inside `robotd`'s 50 Hz
     policy loop and never inside `microduck-bridge.py`.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# Exact 13 emotions shipped in upstream `pollen-robotics/microduck/robotd/emotions/`
# plus `"none"` (stay neutral).
MICRODUCK_EMOTIONS: tuple[str, ...] = (
    "angry",
    "curious",
    "defiant",
    "devastated",
    "excited",
    "impatient",
    "laugh",
    "mmh",
    "mock",
    "no",
    "sad",
    "yes",
    "yes_fast",
    "none",
)

MICRODUCK_EMOTION_SET: frozenset[str] = frozenset(MICRODUCK_EMOTIONS)

# Seven `robot.sound` tags from `DuckKit/DuckSound.swift`.
DUCK_SOUNDS: tuple[str, ...] = (
    "alarm",
    "greet",
    "inquire",
    "peck",
    "chirp",
    "coo",
    "wheee",
)

# Valence sets for measuring severe (opposite-feeling) errors:
# playing a positive emotion on bad news or a negative one on good news.
POSITIVE_EMOTIONS: frozenset[str] = frozenset(
    {"excited", "laugh", "yes", "yes_fast"}
)
NEGATIVE_EMOTIONS: frozenset[str] = frozenset(
    {"angry", "defiant", "devastated", "impatient", "mock", "no", "sad"}
)
NEUTRAL_EMOTIONS: frozenset[str] = frozenset({"curious", "mmh", "none"})

# Benign emotions allowed as fillers in `Expressiveness.EVERY_TURN` mode.
# Negative emotions are NEVER used as neutral fillers.
BENIGN_FILLERS: tuple[str, ...] = ("mmh", "curious")

# Stop words mirrored from `DuckStudio/Sources/DuckListener.swift` (`StopWords`).
# Checked before any model runs so safety stops are never delayed or misread as
# an emotion (e.g. "no" or "stop" triggering `no` instead of halting).
_STOP_RE = re.compile(
    r"^\s*(stop|freeze|halt|hold on|abort|emergency stop)(?:\s*[!.,?]*)\s*$",
    re.IGNORECASE,
)

# Explicit imperative robot commands that should be routed to `DuckOrderMatcher`
# / `AskTheDuck` rather than answered with a passive emotion reaction.
_COMMAND_RE = re.compile(
    r"^\s*(?:please\s+|hey\s+duck\s*,?\s*)?"
    r"(walk|turn|sit(?:\s+down)?|stand(?:\s+up)?|kick(?:\s+(?:left|right))?|"
    r"quack|roulade|roll|spin|come\s+here|go\s+(?:forward|back|left|right)|"
    r"look\s+(?:left|right|up|down))\b",
    re.IGNORECASE,
)


def valence(emotion: str) -> str:
    if emotion in POSITIVE_EMOTIONS:
        return "+"
    if emotion in NEGATIVE_EMOTIONS:
        return "-"
    return "0"


class Expressiveness(str, Enum):
    """Four-level expressiveness setting, matching Reachy Mini v1.3.0 semantics."""

    WHEN_NECESSARY = "when_necessary"
    WHEN_SURE = "when_sure"
    EVEN_WHEN_UNSURE = "even_when_unsure"
    EVERY_TURN = "every_turn"

    @property
    def threshold(self) -> float:
        return {
            Expressiveness.WHEN_NECESSARY: 0.80,
            Expressiveness.WHEN_SURE: 0.40,
            Expressiveness.EVEN_WHEN_UNSURE: 0.05,
            Expressiveness.EVERY_TURN: 0.05,
        }[self]


# Deterministic Day-0 mapping from `HuggingFaceM4/reachy-gestures` labels to
# Microduck's 13 `robot.do` emotions + optional `DuckSound` companion tag.
# Each entry is (microduck_emotion, optional_duck_sound).
REACHY_TO_MICRODUCK: dict[str, tuple[str, str | None]] = {
    "success1": ("excited", "chirp"),
    "success2": ("excited", "wheee"),
    "laughing2": ("laugh", None),
    "grateful1": ("yes", "coo"),
    "loving1": ("excited", "coo"),
    "welcoming2": ("yes_fast", "greet"),
    "helpful1": ("yes", "chirp"),
    "surprised1": ("curious", "inquire"),
    "amazed1": ("excited", None),
    "relief1": ("yes", "coo"),
    "calming1": ("mmh", "coo"),
    "thoughtful2": ("mmh", None),
    "understanding2": ("yes", None),
    "yes1": ("yes", None),
    "no1": ("no", None),
    "uncertain1": ("curious", "inquire"),
    "resigned1": ("sad", None),
    "downcast1": ("sad", None),
    "fear1": ("devastated", "alarm"),
    "disgusted1": ("no", None),
    "irritated1": ("impatient", None),
    "rage1": ("angry", None),
    "none": ("none", None),
}

# Acceptable Microduck emotions corresponding to each Reachy label when scoring
# mapped predictions on the frozen Reachy splits (preserves valence & intent).
REACHY_TO_ACCEPTABLE_MICRODUCK: dict[str, frozenset[str]] = {
    "success1": frozenset({"excited", "yes", "yes_fast"}),
    "success2": frozenset({"excited", "yes_fast"}),
    "laughing2": frozenset({"laugh", "excited"}),
    "grateful1": frozenset({"yes", "yes_fast", "excited"}),
    "loving1": frozenset({"excited", "yes"}),
    "welcoming2": frozenset({"yes_fast", "yes", "excited", "curious"}),
    "helpful1": frozenset({"yes", "yes_fast", "excited"}),
    "surprised1": frozenset({"curious", "excited"}),
    "amazed1": frozenset({"excited", "curious"}),
    "relief1": frozenset({"yes", "excited", "mmh"}),
    "calming1": frozenset({"mmh", "sad", "curious"}),
    "thoughtful2": frozenset({"mmh", "curious"}),
    "understanding2": frozenset({"yes", "mmh"}),
    "yes1": frozenset({"yes", "yes_fast"}),
    "no1": frozenset({"no", "defiant"}),
    "uncertain1": frozenset({"curious", "mmh"}),
    "resigned1": frozenset({"sad", "mmh", "impatient"}),
    "downcast1": frozenset({"sad", "devastated"}),
    "fear1": frozenset({"devastated", "sad", "curious"}),
    "disgusted1": frozenset({"no", "angry", "defiant"}),
    "irritated1": frozenset({"impatient", "angry", "defiant", "no"}),
    "rage1": frozenset({"angry", "defiant", "impatient"}),
    "none": frozenset({"none"}),
}


@dataclass(frozen=True)
class EmpathyDecision:
    """One closed-set emotion decision returned by the router."""

    emotion: str
    probability: float
    sound: str | None = None
    source_label: str | None = None
    preempted_by: str | None = None  # "stop" | "command" | "cancelled" | None
    filler: bool = False
    latency_ms: float = 0.0
    generation: int = 0

    @property
    def should_play(self) -> bool:
        return self.preempted_by is None and self.emotion != "none"

    def to_rpc(self) -> dict[str, Any] | None:
        """Exact `robotd` JSON-RPC line (`robot.do <emotion>`), or None."""
        if not self.should_play:
            return None
        return {"method": "robot.do", "params": {"skill": self.emotion}}


class CancellationGate:
    """Monotonic generation counter for superseding in-flight emotion decisions.

    Replaces chained async queues: any explicit Stop, drive input, or skill
    invocation calls `cancel()`. Decisions started before the bump return
    `preempted_by="cancelled"` and never block or poison subsequent turns.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gen = 0

    @property
    def generation(self) -> int:
        with self._lock:
            return self._gen

    def cancel(self) -> int:
        with self._lock:
            self._gen += 1
            return self._gen

    def is_valid(self, snapshot: int) -> bool:
        with self._lock:
            return self._gen == snapshot


def is_stop_utterance(text: str) -> bool:
    return bool(_STOP_RE.match(text))


def is_command_utterance(text: str) -> bool:
    return bool(_COMMAND_RE.match(text))


def truncate_last_tokens(ids: Sequence[int], max_tokens: int = 64) -> list[int]:
    """Keep `[CLS, *last(max_tokens - 2), SEP]` so long turns preserve the end."""
    if len(ids) <= max_tokens:
        return list(ids)
    return [ids[0], *ids[1:-1][-(max_tokens - 2) :], ids[-1]]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def apply_expressiveness(
    probs: Mapping[str, float],
    expressiveness: Expressiveness = Expressiveness.WHEN_SURE,
    *,
    allow_filler: bool = False,
    filler_index: int = 0,
) -> tuple[str, float, bool]:
    """Pick the best non-`none` emotion if its probability clears the threshold.

    Returns `(emotion, probability, used_filler)`.
    """
    non_none = [(k, float(v)) for k, v in probs.items() if k != "none"]
    if not non_none:
        return "none", 0.0, False
    best_label, best_prob = max(non_none, key=lambda kv: kv[1])
    if best_prob >= expressiveness.threshold:
        return best_label, best_prob, False
    if expressiveness == Expressiveness.EVERY_TURN and allow_filler:
        filler = BENIGN_FILLERS[filler_index % len(BENIGN_FILLERS)]
        return filler, best_prob, True
    return "none", best_prob, False


class BaseEmpathyRouter:
    """Common preemption, cancellation, and expressiveness wrapper."""

    def __init__(
        self,
        *,
        expressiveness: Expressiveness = Expressiveness.WHEN_SURE,
        preempt_commands: bool = True,
        gate: CancellationGate | None = None,
    ) -> None:
        self.expressiveness = expressiveness
        self.preempt_commands = preempt_commands
        self.gate = gate or CancellationGate()
        self._filler_turn = 0

    def cancel(self) -> int:
        return self.gate.cancel()

    def _predict_probs(self, text: str, kind: str) -> tuple[dict[str, float], str | None, str | None]:
        """Subclasses return `(microduck_probs, raw_source_label, companion_sound)`."""
        raise NotImplementedError

    def decide(
        self,
        text: str,
        *,
        kind: str = "react",
        expressiveness: Expressiveness | None = None,
        allow_filler: bool = False,
        preempt_commands: bool | None = None,
    ) -> EmpathyDecision:
        t0 = time.perf_counter()
        gen = self.gate.generation
        cleaned = text.strip()
        if not cleaned:
            return EmpathyDecision("none", 0.0, generation=gen)

        if is_stop_utterance(cleaned):
            new_gen = self.gate.cancel()
            return EmpathyDecision(
                "none",
                0.0,
                preempted_by="stop",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                generation=new_gen,
            )

        check_cmd = self.preempt_commands if preempt_commands is None else preempt_commands
        if check_cmd and kind == "react" and is_command_utterance(cleaned):
            return EmpathyDecision(
                "none",
                0.0,
                preempted_by="command",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                generation=gen,
            )

        level = expressiveness or self.expressiveness
        probs, raw_label, sound = self._predict_probs(cleaned, kind)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not self.gate.is_valid(gen):
            return EmpathyDecision(
                "none",
                0.0,
                preempted_by="cancelled",
                latency_ms=elapsed_ms,
                generation=self.gate.generation,
            )

        emotion, prob, used_filler = apply_expressiveness(
            probs,
            level,
            allow_filler=allow_filler,
            filler_index=self._filler_turn,
        )
        if used_filler:
            self._filler_turn += 1
            sound = None
        if emotion == "none":
            sound = None

        return EmpathyDecision(
            emotion=emotion,
            probability=prob,
            sound=sound,
            source_label=raw_label,
            filler=used_filler,
            latency_ms=elapsed_ms,
            generation=gen,
        )


def _load_onnx_session(model_path: Path, threads: int = 1):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


class ReachyMappedRouter(BaseEmpathyRouter):
    """Day-0 Microduck router backed by `HuggingFaceM4/reachy-gestures` int8 ONNX.

    Runs the 118 MB int8 MiniLM-L12 encoder on 1 CPU thread, computes exact
    Reachy gesture probabilities, and maps the winning non-`none` Reachy class
    to Microduck's 13 emotions + optional `DuckSound` companion tag.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        onnx_name: str = "model_qint8.onnx",
        threads: int = 1,
        expressiveness: Expressiveness = Expressiveness.WHEN_SURE,
        preempt_commands: bool = True,
        gate: CancellationGate | None = None,
    ) -> None:
        super().__init__(
            expressiveness=expressiveness,
            preempt_commands=preempt_commands,
            gate=gate,
        )
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.session = _load_onnx_session(self.model_dir / onnx_name, threads=threads)
        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self.heads = dict(np.load(self.model_dir / "gesture_heads.npz"))
        self.labels: dict[str, list[str]] = json.loads(
            (self.model_dir / "gesture_labels.json").read_text()
        )

    def encode(self, text: str) -> np.ndarray:
        ids = truncate_last_tokens(self.tokenizer.encode(text).ids, max_tokens=64)
        input_ids = np.array([ids], dtype=np.int64)
        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": np.ones_like(input_ids),
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)
        hidden = self.session.run(None, feed)[0][0]
        emb = hidden.mean(axis=0)
        norm = float(np.linalg.norm(emb))
        return emb / max(norm, 1e-12)

    def predict_reachy(self, text: str, kind: str = "react") -> dict[str, float]:
        emb = self.encode(text)
        logits = self.heads[f"{kind}_weight"] @ (emb * 10.0) + self.heads[f"{kind}_bias"]
        probs = softmax(logits)
        return {lbl: float(p) for lbl, p in zip(self.labels[kind], probs)}

    def _predict_probs(
        self, text: str, kind: str
    ) -> tuple[dict[str, float], str | None, str | None]:
        reachy_probs = self.predict_reachy(text, kind=kind)
        # Aggregate probability mass onto Microduck emotions by summing mapped
        # Reachy classes (so e.g. `success1 + amazed1` reinforces `excited`),
        # and keep track of the highest-scoring Reachy source label for sound/audit.
        non_none_reachy = [(k, v) for k, v in reachy_probs.items() if k != "none"]
        top_reachy, _ = max(non_none_reachy, key=lambda kv: kv[1])
        _, companion_sound = REACHY_TO_MICRODUCK[top_reachy]

        duck_probs: dict[str, float] = {e: 0.0 for e in MICRODUCK_EMOTIONS}
        for r_label, p in reachy_probs.items():
            m_emotion, _ = REACHY_TO_MICRODUCK[r_label]
            duck_probs[m_emotion] += p
        return duck_probs, top_reachy, companion_sound


class NativeMicroduckRouter(BaseEmpathyRouter):
    """Microduck-native student router (`model_qint8.onnx` + `microduck_head.npz`).

    Directly outputs probabilities over Microduck's 13 emotions + `none`
    (with optional `say` head if trained with dual heads).
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        onnx_name: str = "model_qint8.onnx",
        threads: int = 1,
        expressiveness: Expressiveness = Expressiveness.WHEN_SURE,
        preempt_commands: bool = True,
        gate: CancellationGate | None = None,
    ) -> None:
        super().__init__(
            expressiveness=expressiveness,
            preempt_commands=preempt_commands,
            gate=gate,
        )
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.session = _load_onnx_session(self.model_dir / onnx_name, threads=threads)
        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self.meta = json.loads((self.model_dir / "microduck_empathy.json").read_text())
        self.labels: list[str] = list(self.meta["labels"])
        self.scale: float = float(self.meta.get("scale", 10.0))
        self.heads = dict(np.load(self.model_dir / "microduck_heads.npz"))

    def encode(self, text: str) -> np.ndarray:
        ids = truncate_last_tokens(self.tokenizer.encode(text).ids, max_tokens=64)
        input_ids = np.array([ids], dtype=np.int64)
        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": np.ones_like(input_ids),
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)
        hidden = self.session.run(None, feed)[0][0]
        emb = hidden.mean(axis=0)
        norm = float(np.linalg.norm(emb))
        return emb / max(norm, 1e-12)

    def _predict_probs(
        self, text: str, kind: str
    ) -> tuple[dict[str, float], str | None, str | None]:
        emb = self.encode(text)
        head_key = kind if f"{kind}_weight" in self.heads else "react"
        logits = self.heads[f"{head_key}_weight"] @ (emb * self.scale) + self.heads[f"{head_key}_bias"]
        probs = softmax(logits)
        duck_probs = {lbl: float(p) for lbl, p in zip(self.labels, probs)}
        top_non_none = max(
            ((k, v) for k, v in duck_probs.items() if k != "none"),
            key=lambda kv: kv[1],
        )[0]
        sound_map = {
            "excited": "chirp",
            "curious": "inquire",
            "yes_fast": "greet",
            "devastated": "alarm",
        }
        return duck_probs, top_non_none, sound_map.get(top_non_none)


class StubEmpathyRouter(BaseEmpathyRouter):
    """Deterministic stub for unit tests (no ONNX file required)."""

    def __init__(
        self,
        fn: Callable[[str, str], dict[str, float]],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._fn = fn

    def _predict_probs(
        self, text: str, kind: str
    ) -> tuple[dict[str, float], str | None, str | None]:
        probs = self._fn(text, kind)
        return probs, None, None
