# Seeds 42/43/44 report (development test)

**Date:** 2026-12-29  
**Status:** seeds 43/44 trained and evaluated on the development split. The official 3-seed numbers must come from the single final evaluation on `dataset_final_v2/test`.

## Setup

- Four scenes: Cornell Box, Kitchen, Living Room, Bathroom.
- Seeds 42, 43, 44.
- Each seed has its own A-120 base and delta-only L1 head.
- Seed 42 A-120 is the existing 120-epoch model (training was resumed at epoch 60; total run 120 epochs).
- Seeds 43/44 A-120 were trained from scratch for 120 epochs; no seed-42 base was reused.
- Delta training: 30 epochs, L1, frozen base.
- Evaluation: development split `dataset/test`, 4 spp input, 4096 GT, 10 views per scene.

## Three-seed results

| Scene | Base PSNR mean±std | Delta PSNR mean±std | ΔPSNR mean±std | Base FLIP mean±std | Delta FLIP mean±std |
|---|---:|---:|---:|---:|---:|
| Cornell Box | 51.869 ± 0.283 | 52.284 ± 0.686 | +0.414 ± 0.419 | 0.09353 ± 0.00201 | 0.08755 ± 0.00120 |
| Kitchen | 39.814 ± 0.146 | 40.391 ± 0.226 | +0.577 ± 0.104 | 0.16654 ± 0.00673 | 0.16579 ± 0.00293 |
| Living Room | 47.143 ± 0.045 | 48.673 ± 0.207 | +1.530 ± 0.249 | 0.26383 ± 0.01147 | 0.24069 ± 0.00458 |
| Bathroom | 33.063 ± 0.312 | 33.681 ± 0.336 | +0.618 ± 0.093 | 0.26192 ± 0.00969 | 0.25698 ± 0.00276 |

Mean ΔPSNR over the four scene means: approximately **+0.785 dB**.

## Observations

- Mean PSNR improves in all four scenes.
- Kitchen, Living Room, and Bathroom improve in all three seeds.
- Cornell: seeds 42 and 43 improve; seed 44 is a small regression (51.592 → 51.527, about -0.065 dB). The three-seed mean is still +0.414 dB.
- Mean FLIP improves in all four scenes, but this is driven by different seeds in each scene; individual seeds can regress. Kitchen seed 42 and Bathroom seed 42 FLIP are slightly worse than their bases.
- The 3-seed mean is consistent with the seed-42 within-scene main result, but seed variance is non-negligible (especially Cornell PSNR).
- Do not use these development-test numbers as final paper numbers. They are a stability/quality check for the seeds pipeline.

## Outputs

- `output_n2n\seeds_43_44\SEEDS_42_43_44_DEV_SUMMARY.json`
- `output_n2n\seeds_43_44\A_120_<scene>_seed<43|44>\checkpoints\best_model.pth`
- `output_n2n\seeds_43_44\delta_L1_<scene>_seed<43|44>\refiner.pth`
- Per-seed evaluation: `output_n2n\seeds_43_44\delta_L1_<scene>_seed<43|44>\eval\metrics.json`

No commit or push was performed. `dataset_final_v2` was not used.
