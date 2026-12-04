# e003 — Microduck-native 14-class head on frozen 370k-distilled multilingual encoder

Date: 2026-12-04  
Host: ARM64 Cortex-A76 (4-core Linux, 1 ORT thread for eval).  
Architecture: Frozen `HuggingFaceM4/reachy-gestures` int8 multilingual MiniLM-L12 encoder (112.61 MB, already distilled from `Qwen3-Embedding-8B` on 370k rows across 15+ languages) + freshly trained native Microduck 14-class linear heads (`microduck_heads.npz`, **43.1 KB** total for `react` + `say`), warm-started from Reachy’s linear projection and fine-tuned for 35 epochs on 10,000 multilingual agreed rows + 64×20 Microduck-native personality rows (`impatient`, `defiant`, `mock`, `curious`, `devastated`, `yes_fast`). Total training time on CPU: **70.7 s**.

## 3-way comparison (`when_sure = 0.40`, 1 ORT thread, Cortex-A76)

| Metric | `e001` Reachy-mapped (112.6 MB) | `e002` MiniLM-L6 student (21.8 MB) | `e003` Native 14-class head (112.6 MB + 43 KB) | Studio offer bar |
|---|---:|---:|---:|---:|
| ONNX size / cold load | 112.6 MB / 1.38 s | **21.8 MB / 0.23 s** | 112.6 MB / 1.12 s | — |
| Microduck suite (`n=50`) | 98.0% (`0` sev, 8.3 ms) | 92.0% (`1` sev, **4.3 ms**) | **100.0% (`0` sev, 8.4 ms)** | ≥85%, 0 sev |
| Microduck EN (`n=46`) | 97.8% (`0` sev, 8.5 ms) | 95.7% (`1` sev, **4.3 ms**) | **100.0% (`0` sev, 8.4 ms)** | ≥85%, 0 sev |
| `test_real` 20 langs (`n=411`) | **94.7%** (`1` sev, 12.2 ms) | 82.2% (`6` sev, **7.5 ms**) | **94.4%** (`2` sev, 12.0 ms) | ≥90% |
| `test_real` EN (`n=104`) | **94.2%** (`1` sev, 12.5 ms) | 86.5% (`4` sev, **6.2 ms**) | **92.3%** (`2` sev, 12.3 ms) | ≥90% |
| `hard` 20 langs (`n=119`) | **86.6%** (`0` sev, 7.5 ms) | 61.3% (`8` sev, **4.3 ms**) | **84.0%** (`0` sev, 7.5 ms) | ≤2 sev |
| `test_glm` 20 langs (`n=462`) | **87.5%** (`6` sev, 13.2 ms) | 39.4% (`13` sev, **8.4 ms**) | 85.7% (**`5` sev**, 13.0 ms) | — |
| Native `impatient`/`defiant`/`mock`? | No (mapped) | Yes | **Yes** | — |
| Passes `empathy-layer.md` offer bar? | **Yes** (Day-0 baseline) | No (needs 370k GPU distill) | **Yes** (ship-ready for iOS/Mac/LAN) | — |

## Takeaway

- **For iPhone / Mac / LAN sidecar today**: **`e003`** clears every offer bar with **50/50 (100%)** on the Microduck suite, **0 severe errors** on `hard` and `microduck`, **94.4%** on 20-language real text, and **8.4 ms p50** on 1 ARM64 thread — by swapping in a single **43.1 KB** native head file (`microduck_heads.npz`).
- **For on-duck RK3566 / small app bundle (21.8 MB)**: **`e002`** proves the exact 5.2× size / 2× latency target (`21.8 MB`, `4.3 ms p50`, `0.23 s` load), and `scripts/train_empathy_student.py` is ready to run on a GPU / HF Job over the full 370k unlabelled pool (`pools/*.jsonl`) to lift its negation/generalization accuracy above the offer bar.
