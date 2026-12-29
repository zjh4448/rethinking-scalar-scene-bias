# Efficiency report

**Date:** 2026-12-30  
**Scope:** parameter counts, inference latency, peak GPU memory, training time, and external-baseline timing for the frozen final method.  
**No training was run for this report, and no `dataset_final_v2` images were read.** Main-model timing uses one development-split 512×512, 4 spp view. External-baseline timings are read from the already-recorded single final-v2 summary; input conditions are the same 4 spp, 512×512, RGB-only setting.

## Hardware and protocol

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB).
- Main-model inference: batch 1, 512×512, 4 spp, CUDA, `torch.no_grad()`, model eval mode.
- Timing: 30 warmup iterations, 200 timed iterations, CUDA events; reported as mean ± std.
- Peak memory: `torch.cuda.max_memory_allocated()`, model and input/activations only; excludes CUDA context and disk I/O.
- Training times: wall-clock from training-log creation to last write for seeds 43/44. Those runs were executed with four-worker parallel training, so per-run wall-clock is not an isolated single-model benchmark.
- Main-model timing input: `dataset/test/cornell-box/view_0000/spp_004.exr` (development split), not v2.

## 1. Parameter counts

| Model | Parameters |
|---|---:|
| A-120 base (RGB-only) | 90,686 |
| Delta head | 21,651 |
| SceneBias head | 5,857 |
| G-buffer model (10-channel) | 91,197 |

Derived totals:

- A-120 + delta: **112,337**
- A-120 + SceneBias: **96,543**

## 2. Inference latency (512×512, 4 spp, batch 1, GPU)

| Pipeline | Mean | Median | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| A-120 base | 12.21 ms | 12.23 ms | 0.38 ms | 11.49 ms | 13.67 ms |
| Delta head only (precomputed features) | 3.35 ms | 3.45 ms | 0.34 ms | 2.91 ms | 4.03 ms |
| A-120 + delta (full pipeline) | 15.75 ms | 15.78 ms | 0.32 ms | 15.15 ms | 16.67 ms |
| A-120 + SceneBias | 13.46 ms | 13.39 ms | 0.30 ms | 12.84 ms | 15.11 ms |
| G-buffer model | 12.61 ms | 12.55 ms | 0.29 ms | 12.03 ms | 14.21 ms |

The delta head adds about **3.5 ms** over the base when its input features are available; the full base+delta pipeline is about **15.8 ms**.

## 3. Peak GPU memory

| Pipeline | Peak allocated |
|---|---:|
| A-120 base | 273.9 MB |
| Delta head only (precomputed features) | 213.5 MB |
| A-120 + delta (full pipeline) | 346.5 MB |
| A-120 + SceneBias | 273.9 MB |
| G-buffer model | 274.4 MB |

The full base+delta pipeline peaks at about **346 MB** under this protocol.

## 4. Training cost

Per-scene wall-clock for seeds 43/44, under four-worker parallel training:

| Scene | A-120, 120 epochs | Delta, 30 epochs | G-buffer, 120 epochs |
|---|---:|---:|---:|
| Cornell Box | 3.32 h | 0.87 h | 5.56 h |
| Kitchen | 1.33 h | 0.34 h | 5.14 h |
| Living Room | 1.34 h | 0.57 h | 4.95 h |
| Bathroom | 0.79 h | 0.11 h | 5.20 h |

Summary over the four scenes:

- A-120 120 epochs: mean **1.69 h**, range **0.79–3.32 h**.
- Delta 30 epochs: mean **0.47 h**, range **0.11–0.87 h**.
- G-buffer 120 epochs: mean **5.21 h**, range **4.95–5.56 h**.

These are observed wall-clock values under concurrent training, not isolated per-model timings. The scene-to-scene spread is large; report the range, not just the mean.

## 5. External-baseline latency (from final v2 summary)

Filter execution time only, same 4 spp, 512×512, RGB-only inputs:

| Method | Mean filter time | Notes |
|---|---:|---|
| Bilateral | 17.11 ms | OpenCV bilateral, per image |
| OIDN | 135.57 ms | per image; default device as executed by the v2 baseline script |
| OIDN setup | 35.00 ms | one-time device/filter setup |

Bilateral per-scene means: 19.25 / 13.68 / 17.80 / 17.73 ms (Cornell / Kitchen / Living / Bathroom).  
OIDN per-scene means: 137.05 / 134.70 / 133.40 / 137.12 ms.

## 6. Training cost vs inference cost

- **Training cost (per scene):** A-120 120 epochs plus delta 30 epochs. The observed range is roughly 0.9–4.2 h of combined wall-clock per scene under four-worker parallel training. Scene-specific training is the dominant cost.
- **Inference cost:** about 12.2 ms for the RGB base and 15.8 ms for the full base+delta pipeline on the RTX 4060 Laptop GPU, with ~346 MB peak allocated memory.
- **External baselines:** Bilateral ~17.1 ms and OIDN ~135.6 ms per image, plus 35 ms one-time OIDN setup.
- The main method is scene-specific supervised training; the external baselines are off-the-shelf. Latency and quality comparisons are therefore not like-for-like training-regime comparisons.
- Main-model timings are on CUDA; the external-baseline timings were recorded by the v2 script using its own default OIDN device and OpenCV CPU implementation. Do not treat the latency comparison as hardware-matched.

## Outputs

- `output_n2n\efficiency\efficiency_results.json`
- `configs\efficiency\run_efficiency.py`
- `output_n2n\efficiency\run_efficiency.log`

Final v2 images were not read by the efficiency script; only the recorded external-baseline timing summary was used.
