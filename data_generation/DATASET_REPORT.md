# Full dataset report

**Date:** 2026-12-27  
**Code path:** `<project-root>`  
**Status:** full 4-scene dataset generated and validated.

---

## 1. Dataset

| Scene | Train | Val | Test |
|---|---:|---:|---:|
| Cornell Box | 500 | 100 | 10 |
| Kitchen | 500 | 100 | 10 |
| Living Room | 500 | 100 | 10 |
| Bathroom | 500 | 100 | 10 |
| **Total** | **2000** | **400** | **40** |

- 512×512.
- Train/val: 4 spp input → 32 spp N2N target.
- Test: 1, 2, 4, 8, 16, 32, 64 spp inputs + 4096 spp ground truth.
- Every view also has Albedo, Normal, and Depth AOVs.
- 12,440 EXR files in total: 10,000 train, 2,000 val, 440 test.
- 22.74 GB of EXR data.
- 12 manifests (one per scene/split).

### Image role counts

| Role | Count |
|---|---:|
| Train/val 4 spp noisy input | 2400 |
| Train/val 32 spp noisy N2N target | 2400 |
| Test multi-spp noisy inputs (1-64 spp) | 280 |
| **Noisy images total** | **5080** |
| Test 4096 spp ground truth | **40** |
| AOV EXRs (Albedo/Normal/Depth) | 7320 |
| **All EXR files** | **12,440** |

The 32 spp train/val target is a **noisy N2N target**, not a clean ground truth.
Only the 40 test `ground_truth.exr` files are 4096 spp references.

## 2. Output structure

```text
dataset/
├── train/<scene>/
│   ├── view_0000_sample_0.exr   # 4 spp
│   ├── view_0000_sample_1.exr   # 32 spp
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

## 3. Randomization

Camera:

- position jitter: 2% of scene bounding-box diagonal, forward-biased;
- target jitter: 4% of diagonal;
- FOV jitter: ±10%;
- small roll variation.

Lighting:

- global intensity: 0.75–1.25;
- per-emitter intensity: 0.85–1.15;
- per-channel color: 0.94–1.06.

Train, val, and test use separate deterministic seed ranges. The test inputs
share one seed across sample counts so the multi-spp images are nested; the
4096 spp ground truth uses an independent seed.

## 4. Validation

Command:

```bash
python data_generation/validate_dataset.py --check-brightness
```

Result:

- 12 scene/split manifests;
- 4 scenes × 500/100/10 views;
- 0 errors;
- all EXR headers, resolutions, and channel layouts checked;
- no duplicate camera signatures across splits;
- no duplicate light signatures across splits;
- all 2440 train/val target and test ground-truth images decoded and checked
  for near-black views.

Near-black views were rejected during generation (linear mean below 0.002).
Of 2440 views, 2390 needed one attempt, 45 needed two, and 5 needed three.

## 5. Generation notes

Two intermediate full runs were discarded during development:

1. A light-base reference bug caused later views to become progressively darker.
   The generator now reconstructs light values from stored base scalars.
2. Some camera poses moved into room walls and produced near-black images.
   Camera sampling is now forward-biased, and every view is checked and resampled
   if it is near-black.

The final run was regenerated from scratch. The test preview sheet is at
`data_generation/test_contact_sheet.png`.

## 6. Remaining work

- Adapt the training/evaluation configs and scripts to the new per-scene,
  multi-view test layout.
- Start the actual training runs.
- Update the paper and release text after the new results exist.
- Optionally add Sponza/San Miguel as extra scenes.
