#!/usr/bin/env python3
"""Convert a trained Microduck empathy student checkpoint into a CoreML `.mlpackage`.

Run on macOS (Apple Silicon / Xcode) where `coremltools` is installed:

    pip install coremltools torch transformers numpy
    python scripts/export_empathy_coreml.py \
        --run records/e002-microduck-minilm-l6/model \
        --out records/e002-microduck-minilm-l6/MicroduckEmpathy.mlpackage

What it exports:
  - Inputs:  `input_ids` (int32, 1 x 1..64), `attention_mask` (int32, 1 x 1..64)
  - Outputs: `react_probs` (float32, 1 x 14), `say_probs` (float32, 1 x 14)
  - Fuses mean-pooling, L2 normalization (* scale), and both 14-class Microduck
    linear heads directly into the CoreML graph so `StudioEmpathy` only needs
    to tokenize (last 64 tokens) and read probabilities straight back.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel


class FusedEmpathyEncoder(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        react_w: np.ndarray,
        react_b: np.ndarray,
        say_w: np.ndarray,
        say_b: np.ndarray,
        scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.scale = scale
        self.react = nn.Linear(react_w.shape[1], react_w.shape[0])
        self.say = nn.Linear(say_w.shape[1], say_w.shape[0])
        with torch.no_grad():
            self.react.weight.copy_(torch.from_numpy(react_w))
            self.react.bias.copy_(torch.from_numpy(react_b))
            self.say.weight.copy_(torch.from_numpy(say_w))
            self.say.bias.copy_(torch.from_numpy(say_b))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
        normed = nn.functional.normalize(pooled, dim=-1) * self.scale
        react_probs = torch.softmax(self.react(normed), dim=-1)
        say_probs = torch.softmax(self.say(normed), dim=-1)
        return react_probs, say_probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="Trained student directory")
    ap.add_argument("--out", type=Path, required=True, help="Destination .mlpackage path")
    ap.add_argument("--palettize-int8", action="store_true", help="Apply 8-bit linear weight palettization (macOS/iOS 17+)")
    args = ap.parse_args()

    try:
        import coremltools as ct
    except ImportError as exc:
        raise SystemExit(
            "coremltools is required to build .mlpackage (run this script on macOS with `pip install coremltools`)."
        ) from exc

    meta = json.loads((args.run / "microduck_empathy.json").read_text())
    heads = np.load(args.run / "microduck_heads.npz")
    encoder = AutoModel.from_pretrained(args.run, torch_dtype=torch.float32).eval()
    fused = FusedEmpathyEncoder(
        encoder,
        heads["react_weight"],
        heads["react_bias"],
        heads["say_weight"],
        heads["say_bias"],
        scale=float(meta.get("scale", 10.0)),
    ).eval()

    example_ids = torch.full((1, 16), 5, dtype=torch.int32)
    example_mask = torch.ones((1, 16), dtype=torch.int32)
    traced = torch.jit.trace(fused, (example_ids, example_mask))

    seq_dim = ct.RangeDim(lower_bound=2, upper_bound=64, default=16)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, seq_dim), dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=(1, seq_dim), dtype=np.int32),
        ],
        outputs=[
            ct.TensorType(name="react_probs", dtype=np.float32),
            ct.TensorType(name="say_probs", dtype=np.float32),
        ],
    )

    if args.palettize_int8:
        op_config = ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
        config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
        mlmodel = ct.optimize.coreml.linear_quantize_weights(mlmodel, config=config)

    mlmodel.author = "duckbatch"
    mlmodel.license = "Apache-2.0"
    mlmodel.short_description = "Microduck 13-emotion + none speech-reactive empathy classifier (Not Pollen's)."
    mlmodel.user_defined_metadata["labels"] = json.dumps(meta["labels"])
    mlmodel.user_defined_metadata["base_model"] = str(meta.get("base_model", ""))
    mlmodel.user_defined_metadata["max_tokens"] = "64"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(args.out))
    print(f"Saved CoreML package to {args.out}")


if __name__ == "__main__":
    main()
