# e002 — Compact Microduck-native MiniLM-L6-v2 student (21.8 MB int8 ONNX)

Date: 2026-12-04  
Host: ARM64 Cortex-A76 (4-core Linux; trained on 4 CPU threads, benchmarked on 1 ORT thread).  
Base model: `sentence-transformers/all-MiniLM-L6-v2` (22.7M params, Apache-2.0), top 4 layers + dual 14-class Microduck heads fine-tuned for 4 epochs on 5,534 English rows from `HuggingFaceM4/reachy-gestures-data` (distilled with KL from `HuggingFaceM4/reachy-gestures` at T=2.0) + 64×6 curated Microduck-native personality rows (`impatient`, `defiant`, `mock`, `curious`, `devastated`, `yes_fast`).  
Export: `model/model_qint8.onnx` (**21.8 MB** — **5.2× smaller** than `e001`), `model/microduck_heads.npz`, `model/microduck_empathy.json`. CoreML conversion ready via `scripts/export_empathy_coreml.py`.

## Measured results (1 ORT thread, Cortex-A76, default `when_sure = 0.40`)

Cold load: **0.229 s** (vs `1.375 s` for `e001`, **6.0× faster**).  
Steady-state latency: **p50 4.0–6.3 ms**, **p95 5.5 ms** on Microduck cases (**~2× faster** than `e001`).

| Split | `n` | `e001` (112.6 MB multiling) | `e002` (21.8 MB EN student) | Offer bar (`empathy-layer.md`) |
|---|---:|---|---|---|
| `microduck` (English) | 46 | 97.8% (0 sev) | **95.7%** (1 sev) | ≥85%, 0 sev |
| `microduck` (all) | 50 | 98.0% (0 sev) | 92.0% (1 sev) | ≥85%, 0 sev |
| `test_real` (English) | 104 | 94.2% (1 sev) | 86.5% (4 sev) | ≥90% |
| `test_glm` (English) | 107 | 90.6% (1 sev) | 62.6% (10 sev) | — |
| `hard` (English) | 84 | 82.1% (0 sev) | 73.8% (8 sev) | ≤2 sev |
| `test_real` (20 langs) | 411 | 94.7% (1 sev) | 82.2% (6 sev) | — |

## Honest verdict (why the Offer Rule works)

- **Footprint & speed win decisively**: 21.8 MB int8 ONNX, 0.23 s load, 4.3 ms p50 on 1 ARM64 core — right inside the RK3566 and iOS app-bundle budget — and it natively fixed the `impatient` miss from `e001` (*"Hurry up, we have been waiting ten minutes!"*).
- **Does NOT yet pass the Studio offer bar on CPU-only training data**: Training on only 5.5k English rows (instead of Reachy’s 370k unlabelled distillation pool) leaves negation flips fragile (`"My dog didn't die, the vet said he's totally fine!"` → `sad`, 8 severe errors on `hard_en`, 86.5% on `test_real_en`).
- **How to clear the bar at 21.8 MB**: Run `scripts/train_empathy_student.py` on a GPU / HF Job over the full 370k pool (`pools/*.jsonl`) with all 6 layers unfrozen for 12–15 epochs at T=4 (the exact step that added +10–15 pts in the Reachy Mini blog).
