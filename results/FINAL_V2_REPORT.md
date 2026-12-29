# Final v2 evaluation report

**Date:** 2026-12-30  
**Status:** the single frozen evaluation on `dataset_final_v2/test` completed with exit code 0 (`FINAL_V2_COMPLETE.json`, failed=false). The split is now used and must not be reused for tuning or additional exploration.

## Protocol

- Data: `dataset_final_v2/test`; 4 scenes × 10 views; 512×512.
- Main: A-120 base vs A-120 + delta-only L1.
- Seeds 42/43/44 at 4 spp.
- Seed 42 full 1/2/4/8/16/32/64 spp sweep.
- LOSO: four held-out folds.
- External: Raw, Bilateral, OIDN (HDR-on, RGB-only) at 4 spp.
- G-buffer: A-120-initialized G-buffer reference at 4 spp.
- SceneBias: seed-42 length-matched control at 4 spp.
- Metrics: PIR-PSNR, fixed-range PSNR, SSIM, FLIP HDR.

## Main 3-seed results at 4 spp

Mean ± standard deviation over seeds 42/43/44.

| Scene | Base PSNR | A-120+delta PSNR | ΔPSNR | Base FLIP | Delta FLIP |
|---|---:|---:|---:|---:|---:|
| Cornell Box | 51.144 ± 0.293 | 51.462 ± 0.561 | +0.318 | 0.0938 | 0.0881 |
| Kitchen | 39.749 ± 0.174 | 40.355 ± 0.252 | +0.606 | 0.1652 | 0.1641 |
| Living Room | 47.243 ± 0.051 | 48.734 ± 0.217 | +1.491 | 0.2632 | 0.2395 |
| Bathroom | 33.546 ± 0.269 | 34.178 ± 0.300 | +0.632 | 0.2646 | 0.2597 |

Overall scene-mean PSNR by seed: seed 42 42.900→43.629; seed 43 43.060→43.967; seed 44 42.801→43.451. Mean overall improvement ≈ +0.762 dB.

All four scenes improve in mean PSNR at 4 spp; all four mean FLIP values improve. Individual seed runs can still regress on individual metrics (for example, Cornell seed 44 PSNR is essentially flat/slightly negative), so report mean and variance, not only the mean.

## Seed-42 spp sweep

Each cell is base PSNR → delta PSNR (ΔPSNR).

| spp | Cornell | Kitchen | Living | Bathroom |
|---:|---|---|---|---|
| 1 | 45.14→45.67 (+0.53) | 33.10→33.38 (+0.29) | 40.90→42.16 (+1.26) | 25.60→25.89 (+0.30) |
| 2 | 48.46→49.02 (+0.56) | 36.93→37.36 (+0.43) | 44.26→45.85 (+1.59) | 30.34→30.93 (+0.59) |
| 4 | 51.41→51.80 (+0.39) | 39.65→40.12 (+0.47) | 47.19→48.69 (+1.49) | 33.35→33.91 (+0.56) |
| 8 | 54.03→54.23 (+0.21) | 41.40→41.91 (+0.51) | 49.64→50.86 (+1.23) | 35.27→35.67 (+0.40) |
| 16 | 55.73→55.35 (-0.38) | 42.62→43.18 (+0.56) | 51.80→52.52 (+0.72) | 36.38→36.60 (+0.22) |
| 32 | 57.21→56.39 (-0.82) | 43.31→43.89 (+0.59) | 53.19→53.47 (+0.28) | 37.04→37.14 (+0.10) |
| 64 | 58.18→56.95 (-1.23) | 43.67→44.25 (+0.58) | 54.16→54.08 (-0.08) | 37.31→37.33 (+0.02) |

Key point: the refinement is a **very-low-sample** improvement. It helps Cornell up to 8 spp but hurts at 16/32/64; Living turns slightly negative at 64; Kitchen and Bathroom remain positive. Do not claim uniform improvement across 1–64 spp.

## LOSO held-out folds

| Held-out scene | Base PSNR | Delta PSNR | ΔPSNR | Base FLIP | Delta FLIP |
|---|---:|---:|---:|---:|---:|
| Cornell Box | 51.887 | 51.089 | **-0.798** | 0.1957 | 0.1823 |
| Kitchen | 38.405 | 38.628 | +0.223 | 0.1753 | 0.1782 |
| Living Room | 46.978 | 46.954 | -0.024 | 0.3217 | 0.3311 |
| Bathroom | 30.560 | 30.790 | +0.230 | 0.3056 | 0.3065 |

Mean held-out ΔPSNR ≈ **-0.092 dB**. Cornell remains the clearest failure; FLIP improves only on Cornell. This supports the paper's generalization-limitation claim.

## External baselines at 4 spp

Mean over the four scenes:

| Method | PSNR | FLIP |
|---|---:|---:|
| Raw | 39.409 | 0.3780 |
| Bilateral | 39.580 | 0.3633 |
| OIDN (HDR-on, RGB-only) | 40.146 | 0.3679 |

The main 3-seed delta mean PSNR is ≈ 43.682 dB, above these off-the-shelf baselines. This comparison is **not** like-for-like: A-120 and delta are trained per scene on 500 views, while Raw/Bilateral/OIDN are untrained/off-the-shelf zero-shot baselines. Do not present it as a SOTA claim.

## G-buffer reference (seed 42)

| Scene | Seed-42 delta PSNR / FLIP | G-buffer init PSNR / FLIP |
|---|---:|---:|
| Cornell Box | 51.800 / 0.0870 | **52.194 / 0.0819** |
| Kitchen | 40.123 / 0.1644 | **40.792 / 0.1556** |
| Living Room | **48.686 / 0.2449** | 48.272 / 0.2354 |
| Bathroom | 33.908 / 0.2613 | **34.316 / 0.2380** |

The initialized G-buffer model is higher PSNR in 3/4 scenes and better FLIP in 4/4, but Living Room delta remains higher in PSNR. Report it as a strong G-buffer reference/upper-bound attempt, not a strict PSNR upper bound on every scene.

## SceneBias length-matched control (seed 42)

| Scene | Base PSNR / FLIP | SceneBias PSNR / FLIP | Delta PSNR / FLIP |
|---|---:|---:|---:|
| Cornell Box | 51.405 / 0.0959 | **51.983 / 0.0927** | 51.800 / 0.0870 |
| Kitchen | 39.655 / 0.1636 | **40.306 / 0.1662** | 40.123 / 0.1644 |
| Living Room | 47.193 / 0.2500 | 47.613 / 0.2448 | **48.686 / 0.2449** |
| Bathroom | 33.348 / 0.2540 | 33.781 / 0.2567 | **33.908 / 0.2613** |

At the final split, the seed-42 delta beats SceneBias in PSNR in 2/4 scenes (Living, Bathroom) and in FLIP in 2/4 (Cornell, Kitchen). This is weaker than the development-split impression and must be reported honestly. The 3-seed delta mean beats the single seed-42 SceneBias in 3/4 PSNR, but that mixes seed variance with a single control seed; prefer the matched seed-42 comparison.

## Bottom line

- The main 3-seed 4 spp result is positive in all four scenes.
- The method is a very-low-sample refinement, not a uniform 1–64 spp improvement.
- LOSO generalization is weak (mean -0.092 dB; Cornell -0.798 dB).
- SceneBias remains a strong, non-uniform baseline.
- The G-buffer reference is strong but not a strict upper bound.
- The final split is now consumed; no more v2 tuning or additional final runs.
