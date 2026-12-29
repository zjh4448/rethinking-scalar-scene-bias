# New Mitsuba 3 data-generation pipeline

This directory is a **from-scratch** data generator for the CVMJ revision.
It does not use the old `ai_py.zip` code or any old rendered data.

## Status

The full data-generation code is now implemented, and the full 4-scene dataset
has been generated and validated. See `DATASET_REPORT.md` for counts, size,
retry statistics, and validation results.

The full data-generation code:

- loads Mitsuba 3 scenes;
- installs an AOV integrator (beauty + albedo + shading normal + depth);
- samples multiple camera poses and randomized lights;
- generates train/val/test splits;
- renders 4/32/4096 spp and test multi-spp images;
- writes linear EXR files;
- records timings, seeds, camera/light parameters, and licenses in `manifest.json`;
- supports resume and full-dataset validation.

It still does not distribute the generated dataset externally (e.g., S3/cloud).

A step-by-step reproduction guide is in
[`REPRODUCE.md`](REPRODUCE.md). The scene archives can be fetched and verified
with `download_assets.py`.

## Scene assets

Started with four Bitterli/Mitsuba 3 scenes that have explicit licenses:

| Scene | Source | License |
|---|---|---|
| Cornell Box | <https://benedikt-bitterli.me/resources/mitsuba/cornell-box.zip> | CC0 |
| Kitchen | <https://benedikt-bitterli.me/resources/mitsuba/kitchen.zip> | CC BY 3.0 |
| Living Room | <https://benedikt-bitterli.me/resources/mitsuba/living-room.zip> | CC BY 3.0 |
| Bathroom | <https://benedikt-bitterli.me/resources/mitsuba/bathroom.zip> | CC0 |

Each extracted scene keeps its own `LICENSE.txt`. The archive URLs, sizes,
licenses, and SHA-256 checksums are in
`data_generation/assets/assets_manifest.json`.

Sponza and San Miguel are not yet part of this download. They can be added later if the final paper needs the two classic scenes.

## Environment

The project venv already has Mitsuba 3.10.0, NumPy, PyYAML, Pillow, and OpenEXR.

If recreating the environment:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r data_generation\requirements.txt
```

## Full dataset generation

The full generator is `generate_dataset.py`. It samples a new camera pose and a
new light configuration for every view, and writes train/val/test splits.

```bash
python data_generation/generate_dataset.py
```

Default settings (from `config.yaml`):

- four scenes: Cornell Box, Kitchen, Living Room, Bathroom;
- 512×512;
- 500 train / 100 val / 10 test views per scene;
- 4 spp input and 32 spp N2N target for train/val;
- test inputs at 1, 2, 4, 8, 16, 32, 64 spp plus 4096 spp ground truth;
- Albedo, Normal, and Depth AOVs for every view.

Camera and light randomization:

- camera position jitter: 2% of scene bounding-box diagonal (forward-biased);
- camera target jitter: 4% of diagonal;
- FOV jitter: ±10%;
- global light intensity: 0.75–1.25;
- per-emitter intensity: 0.85–1.15;
- light color: 0.94–1.06 per channel;
- near-black/inside-geometry camera poses are rejected (linear mean below
  0.002) and resampled up to 20 times.

Train, val, and test use separate deterministic seed ranges. The generator skips
views whose expected files already exist, so an interrupted run can be resumed.
Use `--overwrite` to force a full rerender, or `--limit N` for a small test.

Output layout:

```text
dataset/
├── train/<scene>/
│   ├── view_0000_sample_0.exr
│   ├── view_0000_sample_1.exr
│   ├── view_0000_albedo.exr
│   ├── view_0000_normal.exr
│   ├── view_0000_depth.exr
│   └── manifest.json
├── val/<scene>/...
└── test/<scene>/
    └── view_0000/
        ├── spp_001.exr ... spp_064.exr
        ├── ground_truth.exr
        ├── albedo.exr
        ├── normal.exr
        ├── depth.exr
        └── manifest.json
```

After generation:

```bash
# Structural validation (file names, counts, EXR headers, duplicate cameras)
python data_generation/validate_dataset.py

# Also decode every train/val target and test ground truth and reject near-black views
python data_generation/validate_dataset.py --check-brightness
```

## Smoke run

The earlier smoke test is still available:

```bash
# 256-pixel, two-scene, 4/32/4096 spp
python data_generation/render_smoke.py --scenes cornell-box kitchen --resolution 256

# 512-pixel, two-scene, 4/32/4096 spp
python data_generation/render_smoke.py --scenes cornell-box kitchen --resolution 512 --out smoke_512

# Validate the 512 smoke outputs and channel statistics
python data_generation/validate_smoke.py --smoke-dir data_generation/smoke_512
```

The generator writes:

```text
smoke/
└── cornell-box/
    └── view_0000/
        ├── view_0000_sample_0.exr     # 4 spp
        ├── view_0000_sample_1.exr     # 32 spp
        ├── ground_truth.exr           # 4096 spp
        ├── albedo.exr
        ├── normal.exr
        ├── depth.exr
        ├── *_preview.png
        └── manifest.json
```

`render_smoke.py` uses each scene's existing camera. Multi-view camera/light
sampling is the next implementation step.

## AOV channel layout

The current Mitsuba AOV integrator output has 10 channels:

| Channels | Content |
|---|---|
| 0:3 | beauty RGB (child path integrator `my_image`) |
| 3:6 | albedo RGB |
| 6:9 | shading normal XYZ |
| 9 | depth |

This layout is recorded in each `manifest.json` and is what `common.py` splits.

## Measured smoke timings

On the RTX 4060 Laptop GPU, 512×512:

| Scene | 4 spp | 32 spp | 4096 spp |
|---|---:|---:|---:|
| Cornell Box | 0.04 s | 0.11 s | 6.66 s |
| Kitchen | 0.63 s | 0.19 s | 16.18 s |

The 4096 spp numbers include AOV generation. These are a single warm run each, not a benchmark.

A harmless `jitc_llvm_init(): LLVM API initialization failed` warning is printed when the CUDA variant initializes; CUDA rendering still works in these tests.

## Next steps

1. Add multi-view camera sampling.
2. Add train/val/test split generation.
3. Add light variation.
4. Add `validate_dataset.py`.
5. Generate the full 4-scene dataset.
6. Replace the old data-release instructions in the main README and paper.
