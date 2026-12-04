#!/usr/bin/env python3
"""Train a Microduck-native 14-class head (`react` + `say`) on top of the frozen
370k-distilled `HuggingFaceM4/reachy-gestures` multilingual int8 encoder.

Why: Reachy's encoder already learned 20-language negation & emotional geometry
from 370k Qwen3-Embedding-8B distilled rows, while `microduck_heads.npz` is only
43 KB and natively supervises Microduck's 13 `robotd/emotions/` + `none`
(including `impatient`, `defiant`, `mock`, `curious`, `devastated`, `yes_fast`).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from duckbatch.empathy import MICRODUCK_EMOTIONS, truncate_last_tokens  # noqa: E402
from train_empathy_student import (  # noqa: E402
    LABEL_TO_IDX,
    MICRODUCK_NATIVE_TRAIN,
    load_mapped_split,
)


def encode_corpus(
    model_dir: Path,
    texts: list[str],
    *,
    threads: int = 4,
    batch_size: int = 32,
) -> np.ndarray:
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.no_truncation()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_dir / "model_qint8.onnx"), opts, providers=["CPUExecutionProvider"])
    in_names = {i.name for i in session.get_inputs()}
    pad_id = 1  # XLM-R / multilingual MiniLM pad token id

    all_ids = [truncate_last_tokens(tok.encode(t).ids, 64) for t in texts]
    # Sort by length to minimize padding waste during batched ONNX encoding
    order = sorted(range(len(all_ids)), key=lambda i: len(all_ids[i]))
    out = np.zeros((len(texts), 384), dtype=np.float32)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [all_ids[i] for i in idxs]
        width = max(len(s) for s in seqs)
        input_ids = np.full((len(seqs), width), pad_id, dtype=np.int64)
        attn = np.zeros((len(seqs), width), dtype=np.int64)
        for r, s in enumerate(seqs):
            input_ids[r, : len(s)] = s
            attn[r, : len(s)] = 1
        feed: dict[str, np.ndarray] = {"input_ids": input_ids, "attention_mask": attn}
        if "token_type_ids" in in_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)
        hidden = session.run(None, feed)[0]
        mask = attn[..., None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-6)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        pooled = pooled / np.maximum(norms, 1e-12)
        for r, orig_i in enumerate(idxs):
            out[orig_i] = pooled[r]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=12000, help="Stratified subset of multilingual agreed train rows")
    ap.add_argument("--native-repeat", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    t0 = time.perf_counter()
    all_train = load_mapped_split(args.data_dir / "train.jsonl", "all")
    val_rows = load_mapped_split(args.data_dir / "val.jsonl", "all")

    if len(all_train) > args.max_rows:
        # Keep all English rows + stratified sample of non-English rows
        en = [r for r in all_train if (r.get("language") or "").lower() in ("english", "en")]
        non_en = [r for r in all_train if (r.get("language") or "").lower() not in ("english", "en")]
        random.shuffle(non_en)
        train_rows = en + non_en[: max(0, args.max_rows - len(en))]
    else:
        train_rows = all_train

    native_rows = [dict(r) for r in MICRODUCK_NATIVE_TRAIN]
    # Encode unique texts once
    base_texts = [r["text"] for r in train_rows]
    native_texts = [r["text"] for r in native_rows]
    val_texts = [r["text"] for r in val_rows]

    print(f"Encoding {len(base_texts)} train + {len(native_texts)} native + {len(val_texts)} val texts...", flush=True)
    t_enc = time.perf_counter()
    emb_base = encode_corpus(args.backbone_dir, base_texts, threads=args.threads)
    emb_native = encode_corpus(args.backbone_dir, native_texts, threads=args.threads)
    emb_val = encode_corpus(args.backbone_dir, val_texts, threads=args.threads)
    print(f"Encoded in {time.perf_counter() - t_enc:.1f}s", flush=True)

    # Concatenate upsampled native rows
    full_rows = train_rows + native_rows * args.native_repeat
    full_emb = np.concatenate([emb_base] + [emb_native] * args.native_repeat, axis=0)

    num_classes = len(MICRODUCK_EMOTIONS)
    scale = 10.0
    heads = nn.ModuleDict({
        "react": nn.Linear(384, num_classes),
        "say": nn.Linear(384, num_classes),
    })

    # Initialize native heads by transferring Reachy's existing linear weights
    # (warm start preserves all 370k-distilled decision boundaries from step 0!)
    reachy_heads = dict(np.load(args.backbone_dir / "gesture_heads.npz"))
    reachy_labels = json.loads((args.backbone_dir / "gesture_labels.json").read_text())
    from duckbatch.empathy import REACHY_TO_MICRODUCK
    with torch.no_grad():
        for kind in ("react", "say"):
            w_acc = np.zeros((num_classes, 384), dtype=np.float32)
            b_acc = np.zeros((num_classes,), dtype=np.float32)
            cnt = np.zeros((num_classes,), dtype=np.float32)
            rw = reachy_heads[f"{kind}_weight"]
            rb = reachy_heads[f"{kind}_bias"]
            for i, r_lbl in enumerate(reachy_labels[kind]):
                m_lbl, _ = REACHY_TO_MICRODUCK[r_lbl]
                j = LABEL_TO_IDX[m_lbl]
                w_acc[j] += rw[i]
                b_acc[j] += rb[i]
                cnt[j] += 1.0
            for j in range(num_classes):
                if cnt[j] > 0:
                    heads[kind].weight[j].copy_(torch.from_numpy(w_acc[j] / cnt[j]))
                    heads[kind].bias[j].fill_(float(b_acc[j] / cnt[j]))

    # Pre-build tensors per kind
    kind_data: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for kind in ("react", "say"):
        idxs = [i for i, r in enumerate(full_rows) if r["kind"] == kind]
        x = torch.from_numpy(full_emb[idxs]) * scale
        ok = torch.zeros((len(idxs), num_classes), dtype=torch.float32)
        best = torch.empty(len(idxs), dtype=torch.long)
        for pos, i in enumerate(idxs):
            for lbl in full_rows[i]["ok"]:
                ok[pos, LABEL_TO_IDX[lbl]] = 1.0
            best[pos] = LABEL_TO_IDX[full_rows[i]["best"]]
        kind_data[kind] = (x, ok, best)

    opt = torch.optim.AdamW(heads.parameters(), lr=8e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def eval_val(thr: float = 0.40) -> tuple[float, int]:
        from duckbatch.empathy import valence as _val
        none_idx = LABEL_TO_IDX["none"]
        right = severe = 0
        with torch.no_grad():
            for i, row in enumerate(val_rows):
                x = torch.from_numpy(emb_val[i : i + 1]) * scale
                p = heads[row["kind"]](x)[0].softmax(-1).numpy()
                best_j = max((j for j in range(num_classes) if j != none_idx), key=lambda j: p[j])
                got = MICRODUCK_EMOTIONS[best_j] if p[best_j] >= thr else "none"
                if got in row["ok"]:
                    right += 1
                else:
                    wanted = {_val(m) for m in row["ok"] if m != "none"}
                    opp = {"+": "-", "-": "+"}.get(_val(got))
                    if opp in wanted and _val(got) not in wanted:
                        severe += 1
        return right / max(1, len(val_rows)), severe

    best_score = (-1.0, 0)
    best_state = None
    for ep in range(1, args.epochs + 1):
        for kind in ("react", "say"):
            x, ok, best_t = kind_data[kind]
            perm = torch.randperm(x.shape[0])
            for start in range(0, x.shape[0], 256):
                b = perm[start : start + 256]
                logits = heads[kind](x[b])
                lp = logits.log_softmax(-1)
                set_loss = -(lp + torch.log(ok[b].clamp_min(1e-12))).logsumexp(-1)
                ce_loss = nn.functional.cross_entropy(logits, best_t[b], label_smoothing=0.05, reduction="none")
                loss = (set_loss + 0.35 * ce_loss).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        sched.step()
        if ep in (1, 10, 20, 30, args.epochs):
            acc, sev = eval_val(0.40)
            print(f"Epoch {ep:2d}/{args.epochs}: val_acc={acc:.4f} val_severe={sev}", flush=True)
            if (acc, -sev) > best_score:
                best_score = (acc, -sev)
                best_state = {k: v.cpu().clone() for k, v in heads.state_dict().items()}

    if best_state is not None:
        heads.load_state_dict(best_state)

    model_dir = args.out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    # Symlink backbone ONNX & tokenizer so we don't duplicate 130 MB on disk
    for fname in ("model_qint8.onnx", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
        dst = model_dir / fname
        src = args.backbone_dir / fname
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())

    np.savez(
        model_dir / "microduck_heads.npz",
        react_weight=heads["react"].weight.detach().cpu().numpy().astype(np.float32),
        react_bias=heads["react"].bias.detach().cpu().numpy().astype(np.float32),
        say_weight=heads["say"].weight.detach().cpu().numpy().astype(np.float32),
        say_bias=heads["say"].bias.detach().cpu().numpy().astype(np.float32),
    )
    meta = {
        "format": "microduck-empathy/1",
        "base_model": "HuggingFaceM4/reachy-gestures (frozen multilingual MiniLM-L12 qint8) + native Microduck 14-class heads",
        "languages": "all",
        "labels": list(MICRODUCK_EMOTIONS),
        "scale": scale,
        "max_tokens": 64,
        "train_rows": len(train_rows),
        "native_aug_rows": len(native_rows) * args.native_repeat,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "head_size_kb": round((model_dir / "microduck_heads.npz").stat().st_size / 1024, 1),
    }
    (model_dir / "microduck_empathy.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved native-head model to {model_dir} (head={meta['head_size_kb']} KB, total {meta['train_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
