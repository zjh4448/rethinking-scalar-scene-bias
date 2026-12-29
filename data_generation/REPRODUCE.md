# Reproducing the generated dataset

This directory contains the complete, from-scratch Mitsuba 3 data-generation
pipeline used for the CVMJ revision. It does not use the old `ai_py.zip` code or
old rendered data.

## Requirements

- Windows or Linux;
- Python 3.12 (the original run used Python 3.12);
- an NVIDIA GPU and a working Mitsuba CUDA variant (`cuda_ad_rgb` is currently
  hardcoded in the scripts);
- approximately 25 GB free disk space for the generated dataset;
- network access for the four scene archives, unless they are already in
  `assets/`.

The original run used an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB).

## 1. Environment

From the repository root:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r data_generation\requirements.txt
```

On Linux, activate with `source venv/bin/activate` instead.

`data_generation/requirements.txt` contains:

- Mitsuba 3.10.0
- NumPy
- PyYAML
- Pillow
- OpenEXR

## 2. Scene assets

The four scene archives and their SHA-256 checksums are recorded in
`data_generation/assets/assets_manifest.json`. Download and verify them:

```powershell
python data_generation\download_assets.py
```

Verify existing archives without downloading:

```powershell
python data_generation\download_assets.py --verify-only
```

The script downloads from the Bitterli Mitsuba scene pages, checks each archive
hash, and extracts the scene. Each scene keeps its own license file; see
`data_generation/assets/README.md`.

## 3. Smoke test

```powershell
python data_generation\render_smoke.py --scenes cornell-box kitchen --resolution 256
python data_generation\render_smoke.py --scenes cornell-box kitchen --resolution 512 --out smoke_512
python data_generation\validate_smoke.py --smoke-dir smoke_512
```

This runs the unmodified scene camera, 4/32/4096 spp, and writes beauty plus
Albedo/Depth/Normal AOVs.

## 4. Full dataset

```powershell
python data_generation\generate_dataset.py
```

Default configuration from `data_generation/config.yaml`:

- 4 scenes: Cornell Box, Kitchen, Living Room, Bathroom;
- 512×512;
- 500 train + 100 val + 10 test views per scene;
- train/val: independent 4 spp input and 32 spp target seeds;
- test: 1/2/4/8/16/32/64 spp inputs and a 4096 spp ground truth;
- Albedo, Normal, and Depth AOVs for every view.

The generator samples a new camera pose and a new light configuration for each
view, rejects near-black camera poses, and resumes if a view already exists.
The full run used for the report produced:

- 12,440 EXR files;
- 12 manifests;
- 22.74 GB;
- 2440 views: 2000 train, 400 val, 40 test.

The full generation took roughly 40 minutes on the RTX 4060 Laptop GPU.

To render only a small subset:

```powershell
python data_generation\generate_dataset.py --scenes cornell-box --limit 5 --splits train test
```

Use `--overwrite` to regenerate existing files.

## 5. Validate

```powershell
python data_generation\validate_dataset.py --check-brightness
```

This checks file counts, manifests, EXR resolution/channel layouts, duplicate
camera and light signatures, and decodes the train/val targets and test ground
truth images to reject near-black views.

The reported final run passed with **0 errors**.

## Expected output layout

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
└── test/<scene>/view_XXXX/
    ├── spp_001.exr ... spp_064.exr
    ├── ground_truth.exr
    ├── albedo.exr
    ├── normal.exr
    ├── depth.exr
    └── manifest.json
```

## Determinism and seeds

Seed ranges for each scene/split are stored in `data_generation/config.yaml`,
under `dataset.seeds`. Camera/light sampling and render seeds are deterministic
given those values. The camera/light parameters and render seeds for every view
are also written into each `manifest.json`.

The AOV channel order is documented in `data_generation/README.md` and is:

- 0:3 beauty RGB;
- 3:6 albedo RGB;
- 6:9 shading normal XYZ;
- 9 depth.

## Notes

- Mitsuba prints a non-fatal `jitc_llvm_init(): LLVM API initialization failed`
  warning on this machine; CUDA rendering and validation still succeed.
- The full dataset and trained checkpoints are not part of the source tree.
  Only the generation pipeline, assets, manifests, and reports are intended for
  release.
- The training/evaluation configs still need to be adapted to the new
  per-scene dataset layout.
