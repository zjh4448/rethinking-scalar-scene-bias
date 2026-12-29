# Smoke-test report

**Date:** 2026-12-27  
**Code path:** `<project-root>`  
**Status:** initial data-generation pipeline smoke test; not the full dataset.

---

## 1. Scene assets prepared

Four open-licensed Bitterli/Mitsuba 3 scenes were downloaded and extracted under
`data_generation/assets/`:

| Scene | License | Source |
|---|---|---|
| Cornell Box | CC0 | <https://benedikt-bitterli.me/resources/mitsuba/cornell-box.zip> |
| Kitchen | CC BY 3.0 | <https://benedikt-bitterli.me/resources/mitsuba/kitchen.zip> |
| Living Room | CC BY 3.0 | <https://benedikt-bitterli.me/resources/mitsuba/living-room.zip> |
| Bathroom | CC0 | <https://benedikt-bitterli.me/resources/mitsuba/bathroom.zip> |

Sponza and San Miguel are not yet in the repository; they remain optional
additional scenes for later.

All four downloaded scenes were also loaded with the AOV integrator and
rendered at 128×128, 1 spp. The output was `(128, 128, 10)` for both Living
Room and Bathroom, so all four assets are usable by the generator.

---

## 2. Generator

New code under `data_generation/`:

- `common.py` — AOV-integrator scene preparation, rendering, channel splitting,
  previews, and JSON writing.
- `render_smoke.py` — 4/32/4096 smoke renderer.
- `config.yaml` — scene, license, resolution, spp, seed, and AOV configuration.
- `requirements.txt` — Mitsuba 3.10, NumPy, PyYAML, Pillow.
- `assets/README.md` — asset provenance and licenses.

The generator uses a Mitsuba 3 AOV integrator with a child path integrator.
It produces 10 channels:

| Channels | Content |
|---|---|
| 0:3 | beauty RGB |
| 3:6 | albedo RGB |
| 6:9 | shading normal XYZ |
| 9 | depth |

The channel layout was verified by comparing the first three AOV channels
against a standalone path render; they matched to floating-point precision.

---

## 3. Smoke runs performed

### Settings

- Scenes: Cornell Box, Kitchen;
- one view per scene (the scene's default sensor);
- resolutions: 256×256 and 512×512;
- spp: 4 (input), 32 (N2N target), 4096 (reference);
- independent seeds: 1000, 2000, 3000;
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB;
- Mitsuba variant: `cuda_ad_rgb`.

### Outputs

Both `data_generation/smoke/` (256) and `data_generation/smoke_512/` (512)
contain, for each scene/view:

- `view_0000_sample_0.exr` — 4 spp;
- `view_0000_sample_1.exr` — 32 spp;
- `ground_truth.exr` — 4096 spp;
- `albedo.exr`, `normal.exr`, `depth.exr`;
- preview PNGs;
- `manifest.json`.

### Measured timings at 512×512 (single warm run)

| Scene | 4 spp | 32 spp | 4096 spp |
|---|---:|---:|---:|
| Cornell Box | 0.04 s | 0.11 s | 6.63 s |
| Kitchen | 0.10 s | 0.19 s | 16.69 s |

These are single-run smoke timings, not a benchmark. The 4096 spp timings
include AOV generation.

---

## 4. Validation performed

- EXR files open and have the expected shapes: beauty 512×512×3, albedo
  512×512×3, normal 512×512×3, depth 512×512.
- AOV channel order verified numerically against a standalone path render.
- 4 spp, 32 spp, and 4096 spp are not identical; different seeds were used.
- Mean absolute beauty differences on the 512 smoke images:

| Scene | `|4-32|` | `|32-GT|` | `|4-GT|` |
|---|---:|---:|---:|
| Cornell Box | 0.0148 | 0.0052 | 0.0139 |
| Kitchen | 0.1324 | 0.0524 | 0.1213 |

- Preview images were generated for beauty, ground truth, albedo, normal, and
  depth, and visually inspected for alignment.
- Normal values are in [-1, 1]; depth is positive.

A harmless warning is printed at CUDA initialization:

```text
jitc_llvm_init(): LLVM API initialization failed ..
```

Rendering still succeeds on the CUDA variant.

---

## 5. What is not done yet

- Multiple camera views per scene;
- train/val/test split;
- camera/light randomization;
- full 500/100/10 data generation;
- full dataset validation (`validate_dataset.py`);
- final data manifest across scenes;
- replacing old data-release instructions in the main README and paper.

The next implementation step is multi-view camera sampling and the split
generator.

---

## 6. Scene-set deviation from the planning document

The initial plan named Sponza and San Miguel. The implemented asset set uses
four Bitterli/Mitsuba 3 scenes because:

- all four have explicit licenses;
- they already contain Mitsuba 3 cameras, materials, and lights;
- they avoid building a new scene/materials setup for San Miguel;
- they keep the download size small.

Sponza and San Miguel can still be added as optional fifth/sixth scenes.
