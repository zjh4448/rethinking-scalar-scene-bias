# A-120-initialized G-buffer report (development test)

**Date:** 2026-12-29  
**Status:** four A-120-initialized G-buffer models trained and evaluated on `dataset/test`. Official numbers must come from the single `dataset_final_v2/test` run.

## Difference from the first G-buffer run

- The first run trained a 10-channel G-buffer model from scratch.
- This rerun copies all RGB weights from the seed-42 A-120 base, initializes the 7 AOV channels to zero, and then trains for 120 epochs.
- At initialization, the model is numerically equivalent to A-120 on RGB-only input (max output difference ~4.8e-7).
- It is a stronger reference because it starts at A-120 performance and can only add AOV information.

## Results

| Scene | A-120 base PSNR / FLIP | SceneBias PSNR / FLIP | A-120+delta PSNR / FLIP | G-buffer init PSNR / FLIP |
|---|---:|---:|---:|---:|
| Cornell Box | 52.157 / 0.0958 | 52.477 / 0.0924 | 52.864 / 0.0865 | **53.083 / 0.0821** |
| Kitchen | 39.714 / 0.1643 | 40.359 / 0.1673 | 40.171 / 0.1656 | **40.833 / 0.1549** |
| Living Room | 47.116 / 0.2506 | 47.521 / 0.2455 | 48.699 / 0.2459 | **48.145 / 0.2363** |
| Bathroom | 32.835 / 0.2516 | 33.270 / 0.2544 | 33.362 / 0.2592 | **33.842 / 0.2384** |

## Interpretation

- The initialized G-buffer model improves PSNR over A-120 base in all four scenes.
- It improves PSNR over A-120+delta in three of four scenes; on Living Room, A-120+delta is still higher (48.699 vs 48.145, about +0.554 dB).
- It improves FLIP over A-120+delta in all four scenes.
- Therefore, it is a strong **G-buffer reference/upper-bound attempt**, not a strict PSNR upper bound on every scene. Do not describe it as dominating all RGB-only methods in every metric.
- Compared with the first G-buffer run, A-120 initialization substantially improves PSNR; it does not uniformly improve FLIP.
- The result supports the paper's choice to keep the main method RGB-only and to report G-buffer separately.

## Outputs

- `output_n2n\gbuffer_init\A_120_gbuffer_init_<scene>\eval\summary.json`
- `output_n2n\gbuffer_init\A_120_gbuffer_init_<scene>\eval\metrics.json`
- `output_n2n\gbuffer_init\A_120_gbuffer_init_<scene>\train.log`

No commit/push; `dataset_final_v2` was not used.
