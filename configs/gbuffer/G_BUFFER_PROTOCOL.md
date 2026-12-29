# G-buffer upper-bound protocol

**Date:** 2026-12-29  
**Purpose:** a separate AOV-based upper bound, not the main method. The main method remains RGB-only and no-G-buffer.

## Model

- Architecture: the same TinyDenoiser as the A-120 base.
- Input channels: 10.
  - channels 0–2: log-domain noisy RGB (the 4 spp input, `eps = 0.001`);
  - channels 3–5: albedo RGB (linear, as stored);
  - channels 6–8: shading normal XYZ (as stored);
  - channel 9: inverse depth `1 / (1 + depth)`.
- Output: 3-channel log-domain RGB estimate.
- Parameters: 91,197 (slightly more than the 90,686-parameter RGB-only A-120).
- No SceneBias; no delta head; this is a standalone upper-bound denoiser.

## Training

- Four scenes.
- Same train/val split as A-120: 4 spp input, 32 spp target.
- From scratch for 120 epochs, seed 42, L1, same augmentations and optimizer settings as the A-120 config.
- The AOVs are treated as clean auxiliary inputs, as is standard for an upper bound.
- Checkpoints: `output_n2n\gbuffer\A_120_gbuffer_<scene>\checkpoints\best_model.pth`.

## A-120-initialized variant

- Same 10-channel architecture and training budget.
- RGB weights are copied from the seed-42 A-120 base; the seven AOV channels are initialized to zero.
- At initialization the model is numerically equivalent to A-120 on RGB-only input.
- This is the stronger upper-bound attempt. Outputs: `output_n2n\gbuffer_init\A_120_gbuffer_init_<scene>`.

## Evaluation

- 4 spp input, 4096 spp GT, 10 views per scene.
- Same PIR-PSNR, fixed-range PSNR, SSIM, and FLIP protocol as the main method.
- Development split for preparation: `dataset/test`.
- Official upper-bound numbers: only from the single `dataset_final_v2/test` final run.
- Never merge into the main RGB-only table; report separately.

## Files

- Configs: `configs\gbuffer\config_gbuffer_<scene>.yaml`.
- Training/eval runner: `configs\gbuffer\run_gbuffer.py`.
- Evaluation script: `eval_gbuffer.py`.
- Data loader support: `dataset\dataset.py` (`data.use_gbuffer`), `dataset\utils.py` (`read_exr_gray`), `dataset\transforms.py` (shared augmentation for AOVs).
