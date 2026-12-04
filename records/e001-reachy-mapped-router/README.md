# e001 — Reachy-mapped Microduck empathy router (Day-0 baseline)

Date: 2026-12-04  
Host: ARM64 Cortex-A76 (4-core Linux, 1 ORT thread) — *note: latency is measured here, not on iPhone ANE or RK3566 A55*.  
Model: `HuggingFaceM4/reachy-gestures` (`model_qint8.onnx`, 112.61 MB, `gesture_heads.npz`, `tokenizer.json`).  
Code: `src/duckbatch/empathy.py`, `scripts/eval_empathy.py`, `tests/test_empathy.py` (7/7 pass).

## What was measured

`ReachyMappedRouter` runs Reachy Mini's int8 MiniLM-L12 encoder on 1 CPU thread, keeps the **last 64 tokens** of the whole turn, aggregates probability mass across `REACHY_TO_MICRODUCK` into Microduck's closed 13-emotion + `none` vocabulary (`robotd/emotions/`), applies the 4-level Expressiveness threshold to `max_{e != none} P(e)`, and preempts stop words and explicit drive/skill commands ahead of the model.

Cold model load: **1.125 s**.  
Steady-state inference (1 thread, Cortex-A76): **p50 8.3–13.0 ms**, **p95 11.6–19.2 ms**.

| Expressiveness | Threshold | GLM `react` (n=187) acc / trig / sev | Real text (n=411) acc / trig / sev | Hard cases (n=119) acc / sev | Microduck suite (n=50) acc / sev |
|---|---:|---|---|---|---|
| `when_necessary` | 0.80 | 77.0% / 40.6% / **0** | 94.4% / 21.2% / **0** | 82.3% / **0** | 94.0% / **0** |
| `when_sure` (default) | 0.40 | **86.1%** / 54.0% / **1** | **94.7%** / 22.9% / **1** | **86.6%** / **0** | **98.0%** / **0** |
| `even_when_unsure` | 0.05 | 85.0% / 59.9% / 4 | 92.7% / 26.8% / 1 | 85.7% / **0** | 98.0% / **0** |
| `every_turn`* | 0.05 + filler | 54.0% / 100% / 4 | 21.2% / 100% / 1 | 59.7% / **0** | 80.0% / **0** |

\* `every_turn` intentionally pads `none` turns with neutral fillers (`mmh`/`curious`), which lowers accuracy against `none`-labelled ground truth while keeping severe opposite-feeling errors unchanged (**0** on `hard` and `microduck`).

## Key observations

1. **Strong Day-0 baseline with near-zero opposite-feeling errors**: At `when_sure` (0.40), the mapped router hits **94.7%** on real multilingual text (1 severe error in 411 turns), **86.6%** on hard negation/trap cases (0 severe), and **49/50 (98.0%)** on the Microduck suite (0 severe, 100% stop & command preemption).
2. **Where mapping falls short**: The single Microduck miss (*"Hurry up, we have been waiting ten minutes!"*) fired Reachy's `calming1` → `mmh` (p=0.64) instead of `impatient`. Reachy has no `impatient`, `defiant`, `mock`, or native `curious` classes, and its 112.6 MB multilingual vocab table is large for an iOS bundle or RK3566.
3. **Why Step 3 (native student) matters**: A Microduck-native head trained directly on the 13 `robotd/emotions/` classes + `none` on a smaller backbone (e.g., `MiniLM-L6-v2` / `bge-small` / compact multilingual) can cut size ~4–5× and natively learn `impatient`, `curious`, `defiant`, and `mock`.
