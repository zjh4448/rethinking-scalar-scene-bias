# Code package: Rethinking Scalar Scene Bias

This package accompanies the manuscript:

> **Rethinking Scalar Scene Bias: A Correction-Space Analysis and Additive Residual Refinement for Low-Sample Monte Carlo Denoising**

It contains the implementation, configuration files, diagnostic scripts, and reference result summaries for the final method and the reported controls. The main method is RGB-only and uses no G-buffers.

## Important: what is not included

The following are intentionally **not** included:

- the rendered training/validation/final-test image datasets;
- the independent final-test split (`dataset_final_v2/test`);
- checkpoints, logs, and intermediate outputs;
- the final-test images that were reserved for the single final run.

The final-test split is available from the corresponding author for verification and is not released for tuning. The paper reports the final split once. The code package is designed to be used after generating or obtaining the datasets separately.

## Environment

Use Python 3.12 (Python 3.10+ should also work) and install:

```bash
pip install -r requirements.txt
```

For data generation, install the separate Mitsuba 3 environment:

```bash
pip install -r data_generation/requirements.txt
```

The training/evaluation code was run with PyTorch on CUDA. CPU execution is possible but not representative for the reported inference timings.

## Directory layout

- `models/`: TinyDenoiser, additive delta head, SceneBias head, EMA, losses.
- `dataset/`: EXR loading, log-domain conversion, paired dataset, transforms.
- `train.py`: base denoiser training.
- `train_refinement.py`: delta-head training on a frozen base.
- `train_scenebias_on_base.py`: length-matched SceneBias head training.
- `eval_final.py`, `run_final_eval.py`: final base+delta evaluation and spp sweep.
- `eval_refinement.py`: evaluation of delta heads (including LOSO).
- `eval_scenebias_on_base.py`: SceneBias control evaluation.
- `eval_external_baselines.py`: Raw/Bilateral/OIDN baseline evaluation.
- `eval_gbuffer.py`: G-buffer reference evaluation.
- `FLIP.py`, `evaluate.py`: metric/utility code used by the evaluators.
- `configs/redesign_seed42/`: seed-42 A-120 and delta configs and runners.
- `configs/seeds_43_44/`: seed-43/44 base+delta runner and summary.
- `configs/loso/`: LOSO fold configs and runner.
- `configs/gbuffer/`, `configs/gbuffer_init/`: G-buffer reference runners.
- `configs/final_v2/`: single final-evaluation runner and summary script.
- `configs/efficiency/`: efficiency measurement script.
- `diagnostics/`: correction-space, rank, LOSO, and linear-domain observability diagnostic scripts and result JSON.
- `data_generation/`: Mitsuba 3 data-generation/validation scripts and configs.
- `results/`: reference reports and summary JSON from the final runs.
- `tests/`: lightweight unit tests.

## Data preparation

Scene assets are not bundled. The original data-generation README and downloader are in `data_generation/`:

```bash
cd data_generation
python download_assets.py
python generate_dataset.py --config config.yaml
python validate_dataset.py --config config.yaml --splits train val --check-brightness
```

The independent final test split was generated with `config_final_test_v2.yaml`:

```bash
cd data_generation
python generate_dataset.py --config config_final_test_v2.yaml
python validate_dataset.py --config config_final_test_v2.yaml --splits test --check-brightness
python check_final_v2_independence.py
```

The validation results are summarized in `results/DATA_AUDIT.md`.

## Training and evaluation

The runners compute the project root relative to their own location. Place this package at the project root (or adjust paths in the configs/runners) before running.

- Seed 42 base and delta: use the configs in `configs/redesign_seed42/` with `train.py` and `train_refinement.py`, or the provided runner scripts.
- Seeds 43/44: `python configs/seeds_43_44/run_seeds.py --workers 4`
- LOSO: `python configs/loso/run_loso.py --workers 4`
- G-buffer reference (from scratch): `python configs/gbuffer/run_gbuffer.py --workers 4`
- G-buffer reference (A-120-initialized): `python configs/gbuffer_init/run_gbuffer_init.py --workers 4`
- Length-matched SceneBias: `python configs/redesign_seed42/run_scenebias_lengthmatched.py`
- Final v2 evaluation: `python configs/final_v2/run_final_v2.py` (after the required checkpoints and final split are available; this must be run once)
- Efficiency: `python configs/efficiency/run_efficiency.py`

The final-evaluation runner and the data-audit scripts are intentionally strict about the reserved final split. Do not use the final test split for model selection or tuning.

## Observability diagnostic

The linear-domain observability study in the paper is a development-split diagnostic. It is not part of the final A-120+delta method and does not use `dataset_final_v2/test`.

```bash
python diagnostics/low_frequency_observability_linear.py
python diagnostics/llo_pilot.py
python diagnostics/llo_loso_pilot.py
```

These scripts require the development test split and the corresponding A-120/LOSO checkpoints. The diagnostic outputs are in the `diagnostics/*json` files; `diagnostics/RNIP_THEORY_REPORT.md` summarizes the theory and the pilot.

## Reference results

- `results/FINAL_V2_REPORT.md`: final 3-seed, spp sweep, LOSO, baselines, G-buffer, SceneBias, and efficiency results.
- `results/FINAL_V2_SUMMARY.json`: machine-readable final summary.
- `results/SEEDS_42_43_44_REPORT.md`: three-seed development summary.
- `results/G_BUFFER_INIT_REPORT.md`: A-120-initialized G-buffer reference.
- `results/EFFICIENCY_REPORT.md`: parameter, latency, memory, and training-cost measurements.
- `results/DATA_AUDIT.md`: dataset integrity and independence checks.

## Scope and limitations

The method is a very-low-sample refinement. It improves the three-seed mean PSNR at 4 spp on four scenes, but it is not uniformly better than a length-matched SceneBias control, does not transfer reliably across scenes in LOSO, and degrades on Cornell at 16–64 spp. The G-buffer reference is not a strict PSNR upper bound. These limitations are part of the paper's claim.

## Citation and license

The manuscript citation will be added after publication. This code package is released under the **MIT License** (see `LICENSE`). `CITATION.cff` contains the author and repository metadata.

Corresponding author: Wenjun Yang (88136697@qq.com).
