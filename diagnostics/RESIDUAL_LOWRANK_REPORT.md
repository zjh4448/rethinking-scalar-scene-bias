# Residual low-rank oracle analysis

**Date:** 2026-12-28  
**Question:** Is the base correction `T = Y - B` low-rank enough to justify an Adaptive Residual Basis (ARB) architecture?

## Setup

- Base: frozen A-120 for each scene.
- Input: 4 spp.
- Target: validation 32 spp N2N target; separate check against test 4096 spp GT.
- Metrics:
  - pixel-color PCA: 3-channel correction vectors;
  - patch PCA: 16x16x3 patches, 64 random patches per view;
  - image PCA: flattened correction maps across views.
- Scenes: Cornell Box, Kitchen, Living Room, Bathroom.
- Validation: 20 views per scene; GT check: 10 test views per scene.

## Validation 32-spp target results

All scenes combined:

| Representation | K=1 | K=4 | K=16 | K=32 | K for 90% |
|---|---:|---:|---:|---:|---:|
| T patch | 3.06% | 7.80% | 20.61% | 33.50% | 198 |
| R patch | 12.82% | 15.85% | 26.70% | 38.85% | 179 |
| T color | 95.52% | - | - | - | 1 |
| T image | 2.95% | 11.39% | 41.04% | - | 48 |

Per scene T patch K=4 energy:

- Cornell: 8.27%
- Kitchen: 8.33%
- Living Room: 8.38%
- Bathroom: 8.17%

## Test 4096-spp GT results

All scenes combined:

| Representation | K=1 | K=4 | K=16 | K=32 | K for 90% |
|---|---:|---:|---:|---:|---:|
| T patch | 23.77% | 33.65% | 51.11% | 64.37% | 122 |
| R patch | 12.55% | 15.95% | 27.72% | 40.54% | 173 |
| T color | 93.51% | - | - | - | 1 |
| T image | 9.53% | 28.31% | 75.45% | - | 23 |

Per scene T patch K=4 energy:

- Cornell: 35.14%
- Kitchen: 26.72%
- Living Room: 30.52%
- Bathroom: 32.85%

## Interpretation

1. **Spatial/patch correction is not low-rank.**
   - On 4096-spp GT, K=4 explains only 26.7–35.1% of patch energy.
   - On the actual 32-spp training target, K=4 explains only about 8%.
   - K=32 still leaves most patch energy unexplained.
   - This does not support a K=4/8 Adaptive Residual Basis.

2. **Color is strongly low-rank.**
   - A single global color direction explains >93% of T energy on GT and >95% on the 32-spp target.
   - This is consistent with a dominant color/brightness correction direction, but it does not capture spatial detail.

3. **Target noise matters.**
   - Patch rank is much higher with the 32-spp target than with 4096-spp GT.
   - A low-rank ARB trained on the 32-spp target is therefore even less viable.

## Decision

**Do not implement ARB as proposed.**

The low-rank residual assumption does not hold at the spatial/patch level. A K=4 or K=8 residual basis would leave most correction energy unexplained.

The only robust low-rank structure is in the color direction; that is not enough for a spatial residual-basis architecture.

## Literature search

- No direct hit for `cross-scene residual dictionary` or `shared residual basis` in low-sample Monte Carlo denoising.
- [Low-Rank Residual Diffusion Models, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Tan_Low-Rank_Residual_Diffusion_Models_CVPR_2026_paper.html) already establishes a low-rank residual assumption for restoration.
- [Residual dictionary learning for image super-resolution](https://dl.acm.org/doi/pdf/10.1145/3507548.3507563) exists.
- Hypernetwork-based sample-adaptive image restoration exists (e.g. [Sample Adaptive Equivariant Network](https://browse-export.arxiv.org/abs/2605.13744)), and multi-scene hypernetworks exist in other tasks ([HyperPose](https://openaccess.thecvf.com/content/CVPR2025/papers/Ferens_HyperPose_Hypernetwork-Infused_Camera_Pose_Localization_and_an_Extended_Cambridge_Landmarks_CVPR_2025_paper.pdf)).
- No direct hit for a scene-adaptive hypernetwork in low-sample Monte Carlo denoising.

## Recommendation

Stop the ARB direction. Do not use a low-rank spatial basis.

If an architecture-level change is still required, the remaining options are:

1. a scene-adaptive hypernetwork (requires multi-scene base training);
2. a test-time adaptation algorithm;
3. a different parameterization not based on spatial low-rank residuals.

Otherwise, return to delta-only and make the paper's core contribution the scalar-gain failure analysis plus cross-scene/generalization evidence.
