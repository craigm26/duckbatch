#!/usr/bin/env python3
"""Train and export a Microduck-native 13-emotion + `none` student encoder.

Produces a compact int8 ONNX model (`model_qint8.onnx`) + `microduck_heads.npz`
+ `microduck_empathy.json` + `tokenizer.json` compatible with
`duckbatch.empathy.NativeMicroduckRouter` and `scripts/export_empathy_coreml.py`.

Default local CPU recipe (`--base sentence-transformers/all-MiniLM-L6-v2`):
  - Uses English agreed rows from `HuggingFaceM4/reachy-gestures-data` (5,534
    rows) plus curated Microduck-personality training rows (`impatient`,
    `defiant`, `mock`, `curious`, `devastated`, `yes_fast`) with zero overlap
    against `eval_empathy.MICRODUCK_CASES`.
  - Combines Reachy's multi-label acceptable-set loss with soft-target KL
    distillation from `HuggingFaceM4/reachy-gestures` (118M teacher) so the
    compact 6-layer (~22 MB int8) student inherits dark-knowledge calibration.
  - On a GPU / HF Job, pass `--languages all --base sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
    to train a full 15-language Microduck-native model across all 29,674 rows.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from duckbatch.empathy import (  # noqa: E402
    MICRODUCK_EMOTIONS,
    REACHY_TO_ACCEPTABLE_MICRODUCK,
    REACHY_TO_MICRODUCK,
    ReachyMappedRouter,
    truncate_last_tokens,
)

LABEL_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(MICRODUCK_EMOTIONS)}

# Curated Microduck-native training examples targeting the emotions Reachy Mini
# did not supervise natively (`impatient`, `defiant`, `mock`, `curious`,
# `devastated`, `yes_fast`) plus Microduck-domain neutral traps and negations.
# Strictly disjoint from `eval_empathy.MICRODUCK_CASES`.
MICRODUCK_NATIVE_TRAIN: list[dict[str, Any]] = [
    # --- impatient (Reachy mapped these to calming1 -> mmh!)
    {"kind": "react", "text": "Come on, move faster already!", "best": "impatient", "ok": ["impatient", "angry"]},
    {"kind": "react", "text": "Are we seriously still waiting on this?", "best": "impatient", "ok": ["impatient", "angry"]},
    {"kind": "react", "text": "I have been standing here forever, let's go!", "best": "impatient", "ok": ["impatient"]},
    {"kind": "react", "text": "Speed it up, we're going to be late!", "best": "impatient", "ok": ["impatient", "angry"]},
    {"kind": "react", "text": "Why is this taking so long today?", "best": "impatient", "ok": ["impatient", "angry"]},
    {"kind": "react", "text": "Tick tock, anytime now!", "best": "impatient", "ok": ["impatient"]},
    {"kind": "react", "text": "Still loading? Come on!", "best": "impatient", "ok": ["impatient", "angry"]},
    {"kind": "react", "text": "We've been stuck in this queue for twenty minutes!", "best": "impatient", "ok": ["impatient", "sad"]},
    {"kind": "react", "text": "Can we please get a move on?", "best": "impatient", "ok": ["impatient"]},
    {"kind": "react", "text": "This compiler is taking ages, ugh.", "best": "impatient", "ok": ["impatient", "angry"]},
    {"kind": "react", "text": "Don't stall, just do it already!", "best": "impatient", "ok": ["impatient", "defiant"]},
    {"kind": "react", "text": "Seriously, five more minutes of waiting?!", "best": "impatient", "ok": ["impatient", "angry"]},
    # --- defiant
    {"kind": "react", "text": "Bet you can't even stay standing on that rug.", "best": "defiant", "ok": ["defiant", "impatient"]},
    {"kind": "react", "text": "You're way too small to climb anything.", "best": "defiant", "ok": ["defiant", "angry"]},
    {"kind": "react", "text": "I doubt a tiny plastic duck can beat me.", "best": "defiant", "ok": ["defiant", "mock"]},
    {"kind": "react", "text": "No way you're going to make that kick.", "best": "defiant", "ok": ["defiant"]},
    {"kind": "react", "text": "You're just a glorified wind-up toy.", "best": "defiant", "ok": ["defiant", "angry", "impatient"]},
    {"kind": "react", "text": "I don't think you have it in you.", "best": "defiant", "ok": ["defiant", "sad"]},
    {"kind": "react", "text": "Stay in the corner, you're useless.", "best": "defiant", "ok": ["defiant", "angry", "sad"]},
    {"kind": "react", "text": "You'll probably fall over immediately.", "best": "defiant", "ok": ["defiant", "impatient"]},
    # --- mock / playful banter
    {"kind": "react", "text": "Oh look at me, I'm a fancy genius engineer!", "best": "mock", "ok": ["mock", "laugh"]},
    {"kind": "react", "text": "Totally meant to trip over that cable, right?", "best": "mock", "ok": ["mock", "laugh"]},
    {"kind": "react", "text": "Sure, blame the floor again, classic move.", "best": "mock", "ok": ["mock", "laugh"]},
    {"kind": "react", "text": "Wow, five whole millimeters, what a marathon!", "best": "mock", "ok": ["mock", "laugh"]},
    {"kind": "react", "text": "Look who thinks they're the boss of the living room.", "best": "mock", "ok": ["mock", "laugh"]},
    {"kind": "react", "text": "Oh yeah, real smooth landing there, champ.", "best": "mock", "ok": ["mock", "laugh"]},
    # --- curious
    {"kind": "react", "text": "Wait, what is that blinking red light over there?", "best": "curious", "ok": ["curious", "mmh"]},
    {"kind": "react", "text": "Hold on, did you just hear a weird noise from the hallway?", "best": "curious", "ok": ["curious"]},
    {"kind": "react", "text": "Wait a second, how does that magnet stick to the wall?", "best": "curious", "ok": ["curious", "mmh"]},
    {"kind": "react", "text": "Huh, why did the ball roll backwards?", "best": "curious", "ok": ["curious", "mmh"]},
    {"kind": "react", "text": "Ooh, look what I brought back from the shop!", "best": "curious", "ok": ["curious", "excited"]},
    {"kind": "react", "text": "I wonder what's inside this mystery box.", "best": "curious", "ok": ["curious", "mmh"]},
    {"kind": "react", "text": "Wait, how did that squirrel get all the way onto the roof?", "best": "curious", "ok": ["curious", "excited"]},
    {"kind": "react", "text": "Hold up, is that a new gadget on the bench?", "best": "curious", "ok": ["curious"]},
    {"kind": "react", "text": "Hmm, what happens if we tilt the board slightly?", "best": "curious", "ok": ["curious", "mmh"]},
    {"kind": "react", "text": "Guess what I found tucked behind the couch!", "best": "curious", "ok": ["curious", "excited"]},
    # --- yes_fast (enthusiastic greeting / quick cheer)
    {"kind": "react", "text": "Hey buddy, welcome back!", "best": "yes_fast", "ok": ["yes_fast", "yes", "excited"]},
    {"kind": "react", "text": "Good morning little robot!", "best": "yes_fast", "ok": ["yes_fast", "yes", "excited"]},
    {"kind": "react", "text": "Hi there duck, ready to play?", "best": "yes_fast", "ok": ["yes_fast", "excited", "curious"]},
    {"kind": "react", "text": "Hello my tiny friend!", "best": "yes_fast", "ok": ["yes_fast", "yes", "excited"]},
    {"kind": "react", "text": "Yo duck, what's up!", "best": "yes_fast", "ok": ["yes_fast", "yes", "curious"]},
    {"kind": "react", "text": "Ready for a quick run on the floor?", "best": "yes_fast", "ok": ["yes_fast", "yes", "excited"]},
    # --- devastated (acute loss / shock)
    {"kind": "react", "text": "Our family dog passed away last night.", "best": "devastated", "ok": ["devastated", "sad"]},
    {"kind": "react", "text": "Everything in the studio burned down in the fire.", "best": "devastated", "ok": ["devastated", "sad"]},
    {"kind": "react", "text": "I crashed the car and it's completely totaled.", "best": "devastated", "ok": ["devastated", "sad"]},
    {"kind": "react", "text": "We lost all our photos when the drive died.", "best": "devastated", "ok": ["devastated", "sad"]},
    {"kind": "react", "text": "My grandfather died this afternoon.", "best": "devastated", "ok": ["devastated", "sad"]},
    {"kind": "react", "text": "The whole project got cancelled after a year of work.", "best": "devastated", "ok": ["devastated", "sad"]},
    # --- neutral Microduck / tech statements (MUST stay `none`)
    {"kind": "react", "text": "The servo bus voltage is seven point four volts.", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "The policy runs at fifty hertz on the board.", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "Can you tell me what day of the week it is?", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "The book is titled Fury and has three hundred pages.", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "There are fifteen actuators in the bipedal assembly.", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "What is the capital of Portugal?", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "How do you spell devastated?", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "The Wi-Fi channel is set to thirty-six.", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "The package weighs eight hundred grams.", "best": "none", "ok": ["none"]},
    {"kind": "react", "text": "Please check whether the timer is set for nine.", "best": "none", "ok": ["none"]},
    # --- tricky negations
    {"kind": "react", "text": "I'm not mad at all, just need a nap.", "best": "none", "ok": ["none", "mmh"]},
    {"kind": "react", "text": "Good news, the vet said our cat is going to recover completely!", "best": "excited", "ok": ["excited", "yes", "yes_fast"]},
    {"kind": "react", "text": "You're not broken at all, you walked super straight!", "best": "excited", "ok": ["excited", "yes", "yes_fast"]},
    {"kind": "react", "text": "I'm not worried anymore, the bill was a mistake.", "best": "yes", "ok": ["yes", "excited", "mmh"]},
    {"kind": "react", "text": "I didn't make the team this season.", "best": "sad", "ok": ["sad", "devastated"]},
    {"kind": "react", "text": "That joke wasn't funny.", "best": "none", "ok": ["none", "no", "impatient"]},
]


def map_reachy_row(row: dict[str, Any]) -> dict[str, Any]:
    best, _ = REACHY_TO_MICRODUCK[row["best"]]
    ok_set: set[str] = set()
    for lbl in row["ok"]:
        ok_set |= REACHY_TO_ACCEPTABLE_MICRODUCK[lbl]
    ok_set.add(best)
    return {
        "kind": row["kind"],
        "text": row["text"],
        "best": best,
        "ok": sorted(ok_set),
        "language": row.get("language", ""),
        "teacher_probs": None,
    }


def load_mapped_split(path: Path, languages: str) -> list[dict[str, Any]]:
    rows = []
    for line in path.open():
        if not line.strip():
            continue
        raw = json.loads(line)
        lang = (raw.get("language") or "").lower()
        if languages == "en" and lang not in ("english", "en"):
            continue
        rows.append(map_reachy_row(raw))
    return rows


def load_pool_rows(
    pools_dir: Path,
    languages: str,
    held_out: set[tuple[str, str]],
    seen: set[tuple[str, str]],
    max_pool_rows: int = 0,
) -> list[dict[str, Any]]:
    """Unpack `pools/*.jsonl` unlabelled sentences with strict held-out deduplication."""
    out: list[dict[str, Any]] = []
    for pool_file in sorted(pools_dir.glob("*.jsonl")):
        for line in pool_file.open():
            if not line.strip():
                continue
            req = json.loads(line)
            lang = (req.get("language") or "").lower()
            if languages == "en" and lang and lang not in ("english", "en"):
                continue
            kind = req["kind"]
            for sent in req.get("sentences", []):
                cleaned = sent.strip()
                if not cleaned:
                    continue
                key = (kind, cleaned.lower())
                if key in held_out or key in seen:
                    continue
                seen.add(key)
                out.append({
                    "kind": kind,
                    "text": cleaned,
                    "best": None,
                    "ok": None,
                    "language": req.get("language", ""),
                    "teacher_probs": None,
                })
                if max_pool_rows > 0 and len(out) >= max_pool_rows:
                    return out
    return out


def attach_teacher_probs(
    rows: list[dict[str, Any]],
    teacher_dir: Path,
    threads: int,
    *,
    device: str = "cpu",
    batch_size: int = 256,
) -> None:
    print(f"Computing soft teacher probabilities from {teacher_dir} on {len(rows)} rows ({device})...", flush=True)
    t0 = time.perf_counter()
    if device == "cuda" and (teacher_dir / "model.safetensors").exists():
        # Fast batched GPU teacher scoring for 100k–370k unlabelled distillation pools.
        t_tok = AutoTokenizer.from_pretrained(teacher_dir)
        t_enc = AutoModel.from_pretrained(teacher_dir, torch_dtype=torch.bfloat16).to(device).eval()
        r_heads = dict(np.load(teacher_dir / "gesture_heads.npz"))
        r_labels = json.loads((teacher_dir / "gesture_labels.json").read_text())
        head_w = {k: torch.from_numpy(r_heads[f"{k}_weight"]).to(device) for k in ("react", "say")}
        head_b = {k: torch.from_numpy(r_heads[f"{k}_bias"]).to(device) for k in ("react", "say")}
        # Precompute projection matrix from Reachy labels -> 14 Microduck emotions
        proj: dict[str, np.ndarray] = {}
        for k in ("react", "say"):
            mat = np.zeros((len(r_labels[k]), len(MICRODUCK_EMOTIONS)), dtype=np.float32)
            for i, r_lbl in enumerate(r_labels[k]):
                m_lbl, _ = REACHY_TO_MICRODUCK[r_lbl]
                mat[i, LABEL_TO_IDX[m_lbl]] = 1.0
            proj[k] = mat

        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                chunk = rows[start : start + batch_size]
                batch = {k: v.to(device) for k, v in tokenize_last64(t_tok, [r["text"] for r in chunk], 64).items()}
                hidden = t_enc(**batch).last_hidden_state.float()
                emb = mean_pool_norm(hidden, batch["attention_mask"], scale=10.0)
                for kind in ("react", "say"):
                    idxs = [i for i, r in enumerate(chunk) if r["kind"] == kind]
                    if not idxs:
                        continue
                    logits = emb[idxs] @ head_w[kind].T + head_b[kind]
                    r_probs = logits.softmax(-1).cpu().numpy()
                    m_probs = r_probs @ proj[kind]
                    for pos, i in enumerate(idxs):
                        chunk[i]["teacher_probs"] = m_probs[pos].tolist()
    else:
        teacher = ReachyMappedRouter(teacher_dir, threads=threads)
        for row in rows:
            probs, _, _ = teacher._predict_probs(row["text"], row["kind"])
            row["teacher_probs"] = [probs[lbl] for lbl in MICRODUCK_EMOTIONS]
    print(f"Teacher soft targets computed in {time.perf_counter() - t0:.1f}s", flush=True)


def tokenize_last64(tokenizer, texts: list[str], max_len: int = 64) -> dict[str, torch.Tensor]:
    encoded = [truncate_last_tokens(tokenizer.encode(t, truncation=False), max_len) for t in texts]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    width = max(len(ids) for ids in encoded)
    input_ids = torch.full((len(encoded), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(encoded), width), dtype=torch.long)
    for i, ids in enumerate(encoded):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn[i, : len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attn}


def mean_pool_norm(hidden: torch.Tensor, mask: torch.Tensor, scale: float = 10.0) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * m).sum(1) / m.sum(1).clamp_min(1e-6)
    return nn.functional.normalize(pooled, dim=-1) * scale


def export_onnx_qint8(run_dir: Path) -> dict[str, float]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = AutoModel.from_pretrained(run_dir, torch_dtype=torch.float32).eval()
    input_names = ["input_ids", "attention_mask"]
    if model.config.model_type in ("bert", "xlm-roberta"):
        input_names.append("token_type_ids")

    example = {
        "input_ids": torch.full((1, 8), 5, dtype=torch.int64),
        "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        "token_type_ids": torch.zeros((1, 8), dtype=torch.int64),
    }

    class EncoderWrapper(nn.Module):
        def __init__(self, enc: nn.Module) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, *args: torch.Tensor) -> torch.Tensor:
            return self.enc(**dict(zip(input_names, args))).last_hidden_state

    axes = {name: {0: "batch", 1: "sequence"} for name in input_names} | {
        "token_embeddings": {0: "batch", 1: "sequence"}
    }
    fp32_path = run_dir / "model.onnx"
    qint8_path = run_dir / "model_qint8.onnx"
    torch.onnx.export(
        EncoderWrapper(model),
        tuple(example[n] for n in input_names),
        str(fp32_path),
        input_names=input_names,
        output_names=["token_embeddings"],
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(fp32_path),
        str(qint8_path),
        weight_type=QuantType.QInt8,
        per_channel=False,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )
    sizes = {
        "model.onnx": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "model_qint8.onnx": round(qint8_path.stat().st_size / (1024 * 1024), 2),
    }
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--pools-dir", type=Path, default=None, help="Optional directory of unlabelled pools/*.jsonl for 370k distillation")
    ap.add_argument("--max-pool-rows", type=int, default=0, help="Cap unlabelled pool rows (0 = all)")
    ap.add_argument("--teacher-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--languages", choices=["en", "all"], default="en")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--head-lr", type=float, default=3e-3)
    ap.add_argument("--best-weight", type=float, default=0.35)
    ap.add_argument("--distill-weight", type=float, default=0.5)
    ap.add_argument("--distill-temp", type=float, default=2.0)
    ap.add_argument("--native-repeat", type=int, default=6, help="Upsample Microduck-native personality rows")
    ap.add_argument("--freeze-bottom", type=int, default=2, help="Freeze embeddings + bottom N encoder layers")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(args.threads)

    train_rows = load_mapped_split(args.data_dir / "train.jsonl", args.languages)
    val_rows = load_mapped_split(args.data_dir / "val.jsonl", args.languages)
    print(f"Loaded {len(train_rows)} train, {len(val_rows)} val ({args.languages}) on {device}", flush=True)

    if args.pools_dir is not None and args.pools_dir.exists():
        held_out: set[tuple[str, str]] = set()
        for split_name in ("val", "test", "test_real", "hard"):
            sp = args.data_dir / f"{split_name}.jsonl"
            if sp.exists():
                for line in sp.open():
                    if line.strip():
                        r = json.loads(line)
                        held_out.add((r["kind"], r["text"].strip().lower()))
        seen = {(r["kind"], r["text"].strip().lower()) for r in train_rows}
        pool_rows = load_pool_rows(args.pools_dir, args.languages, held_out, seen, max_pool_rows=args.max_pool_rows)
        print(f"Added {len(pool_rows)} deduplicated unlabelled pool rows from {args.pools_dir}", flush=True)
        train_rows.extend(pool_rows)

    if args.teacher_dir is not None and args.distill_weight > 0:
        attach_teacher_probs(train_rows, args.teacher_dir, threads=args.threads, device=device)

    # Append upsampled Microduck-native personality rows (no teacher override — we
    # specifically want ground-truth Microduck labels for impatient/defiant/mock/curious).
    native_rows = [dict(r, teacher_probs=None) for r in MICRODUCK_NATIVE_TRAIN]
    train_rows.extend(native_rows * args.native_repeat)
    print(f"Total train rows with Microduck personality aug: {len(train_rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    encoder = AutoModel.from_pretrained(args.base).to(device)
    dim = encoder.config.hidden_size
    num_classes = len(MICRODUCK_EMOTIONS)
    scale = 10.0
    heads = nn.ModuleDict({
        "react": nn.Linear(dim, num_classes),
        "say": nn.Linear(dim, num_classes),
    }).to(device)

    # Optionally freeze embeddings + bottom N transformer layers for fast, low-overfit CPU training.
    if args.freeze_bottom > 0:
        if hasattr(encoder, "embeddings"):
            for p in encoder.embeddings.parameters():
                p.requires_grad = False
        if hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
            for layer in encoder.encoder.layer[: args.freeze_bottom]:
                for p in layer.parameters():
                    p.requires_grad = False

    trainable_enc = [p for p in encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": trainable_enc, "lr": args.lr, "weight_decay": 0.01},
            {"params": heads.parameters(), "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)

    @torch.no_grad()
    def eval_val(threshold: float = 0.40) -> tuple[float, int]:
        encoder.eval()
        heads.eval()
        right = severe = 0
        none_idx = LABEL_TO_IDX["none"]
        for start in range(0, len(val_rows), 64):
            chunk = val_rows[start : start + 64]
            batch = {k: v.to(device) for k, v in tokenize_last64(tokenizer, [r["text"] for r in chunk], args.max_len).items()}
            emb = mean_pool_norm(encoder(**batch).last_hidden_state, batch["attention_mask"], scale=scale)
            for idx_in_chunk, row in enumerate(chunk):
                logits = heads[row["kind"]](emb[idx_in_chunk : idx_in_chunk + 1])[0]
                probs = logits.softmax(-1).cpu().numpy()
                best_non_none = max((i for i in range(num_classes) if i != none_idx), key=lambda i: probs[i])
                got = MICRODUCK_EMOTIONS[best_non_none] if probs[best_non_none] >= threshold else "none"
                if got in row["ok"]:
                    right += 1
                else:
                    from duckbatch.empathy import valence as _val
                    wanted = {_val(m) for m in row["ok"] if m != "none"}
                    opp = {"+": "-", "-": "+"}.get(_val(got))
                    if opp in wanted and _val(got) not in wanted:
                        severe += 1
        encoder.train()
        heads.train()
        return right / max(1, len(val_rows)), severe

    best_val = -1.0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_rows)
        encoder.train()
        heads.train()
        running_loss = 0.0
        n_batches = 0
        t_ep = time.perf_counter()

        for start in range(0, len(train_rows), args.batch):
            chunk = train_rows[start : start + args.batch]
            batch = {k: v.to(device) for k, v in tokenize_last64(tokenizer, [r["text"] for r in chunk], args.max_len).items()}
            emb = mean_pool_norm(encoder(**batch).last_hidden_state, batch["attention_mask"], scale=scale)

            loss = torch.tensor(0.0, device=device)
            count = 0
            for kind in ("react", "say"):
                idxs = [i for i, r in enumerate(chunk) if r["kind"] == kind]
                if not idxs:
                    continue
                sub_rows = [chunk[i] for i in idxs]
                logits = heads[kind](emb[idxs])
                row_loss = torch.zeros(len(sub_rows), dtype=torch.float32, device=device)

                labelled = [i for i, r in enumerate(sub_rows) if r["ok"] is not None]
                if labelled:
                    ok = torch.zeros((len(labelled), num_classes), device=device)
                    best_t = torch.empty(len(labelled), dtype=torch.long, device=device)
                    for pos, i in enumerate(labelled):
                        for lbl in sub_rows[i]["ok"]:
                            ok[pos, LABEL_TO_IDX[lbl]] = 1.0
                        best_t[pos] = LABEL_TO_IDX[sub_rows[i]["best"]]
                    sub_logits = logits[labelled]
                    log_probs = sub_logits.log_softmax(-1)
                    set_loss = -(log_probs + torch.log(ok.clamp_min(1e-12))).logsumexp(-1)
                    ce_loss = nn.functional.cross_entropy(sub_logits, best_t, label_smoothing=0.05, reduction="none")
                    row_loss[labelled] = row_loss[labelled] + set_loss + args.best_weight * ce_loss

                if args.distill_weight > 0:
                    has_teacher = [i for i, r in enumerate(sub_rows) if r["teacher_probs"] is not None]
                    if has_teacher:
                        t_probs = torch.tensor(
                            [sub_rows[i]["teacher_probs"] for i in has_teacher],
                            dtype=torch.float32,
                            device=device,
                        ).clamp_min(1e-6)
                        T = args.distill_temp
                        t_soft = (t_probs.log() / T).softmax(-1)
                        s_log_soft = (logits[has_teacher] / T).log_softmax(-1)
                        kl = nn.functional.kl_div(s_log_soft, t_soft, reduction="none").sum(-1) * (T * T)
                        # Unlabelled pool rows train purely on soft KL (weight 1.0); labelled rows blend.
                        weights = torch.tensor(
                            [1.0 if sub_rows[i]["ok"] is None else args.distill_weight for i in has_teacher],
                            dtype=torch.float32,
                            device=device,
                        )
                        row_loss[has_teacher] = row_loss[has_teacher] + weights * kl

                loss = loss + row_loss.sum()
                count += len(sub_rows)

            loss = loss / max(1, count)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(trainable_enc) + list(heads.parameters()), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

        val_acc, val_sev = eval_val(0.40)
        ep_s = round(time.perf_counter() - t_ep, 1)
        rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            "val_acc_040": round(val_acc, 4),
            "val_severe_040": val_sev,
            "seconds": ep_s,
        }
        history.append(rec)
        print(f"Epoch {epoch}/{args.epochs}: {json.dumps(rec)}", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {
                "encoder": {k: v.cpu().clone() for k, v in encoder.state_dict().items()},
                "heads": {k: v.cpu().clone() for k, v in heads.state_dict().items()},
            }

    if best_state is not None:
        encoder.load_state_dict(best_state["encoder"])
        heads.load_state_dict(best_state["heads"])

    model_dir = args.out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    np.savez(
        model_dir / "microduck_heads.npz",
        react_weight=heads["react"].weight.detach().cpu().numpy().astype(np.float32),
        react_bias=heads["react"].bias.detach().cpu().numpy().astype(np.float32),
        say_weight=heads["say"].weight.detach().cpu().numpy().astype(np.float32),
        say_bias=heads["say"].bias.detach().cpu().numpy().astype(np.float32),
    )

    print("Exporting ONNX float32 + int8...", flush=True)
    onnx_sizes = export_onnx_qint8(model_dir)
    # Remove intermediate float32 ONNX? Keep model_qint8.onnx and drop bulky model.onnx
    # (PyTorch safetensors stay in model_dir for CoreML export on Mac).
    (model_dir / "model.onnx").unlink(missing_ok=True)

    meta = {
        "format": "microduck-empathy/1",
        "base_model": args.base,
        "languages": args.languages,
        "labels": list(MICRODUCK_EMOTIONS),
        "scale": scale,
        "max_tokens": args.max_len,
        "train_seconds": round(time.perf_counter() - t_start, 1),
        "onnx_sizes_mb": onnx_sizes,
        "history": history,
    }
    (model_dir / "microduck_empathy.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved trained student to {model_dir} (qint8={onnx_sizes['model_qint8.onnx']} MB)", flush=True)


if __name__ == "__main__":
    main()
