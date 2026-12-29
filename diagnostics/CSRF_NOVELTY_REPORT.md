# CSRF novelty search

**Date:** 2026-12-28  
**Question:** Does a low-rank/chromatic correction basis combined with a full-rank spatial residual head already exist for RGB-only low-sample Monte Carlo denoising?  
**Candidate architecture:** Chromatic-Spatial Residual Factorization (CSRF): learned shared color basis `V`, per-pixel coefficient maps `C`, plus a full-rank 3-channel spatial residual `S`; `delta = VᵀC + S`.

## Search scope and sources

Queries covered:

- Monte Carlo denoising + low-rank / residual / scene-adaptive / RGB-only / G-buffer-free;
- kernel-predicting convolutional networks;
- low-rank color basis / color subspace / color basis projection;
- low-rank residual image restoration;
- self-supervised post-correction for Monte Carlo denoising.

Sources queried through the academic search tools and site-specific web search:

- arXiv, OpenAlex, Crossref;
- ACM Digital Library;
- IEEE Xplore;
- CVF Open Access;
- Springer / SciOpen / ACM book pages.

Coverage limitations:

- Semantic Scholar returned HTTP 429 for several queries.
- The DBLP API endpoint returned malformed JSON.
- Several publisher papers were closed-access; their abstracts/metadata were used, not full method sections.
- This is a targeted novelty search, not a systematic review. "Not found" means not found in the queried sources.

## Closest prior work

| Work | Task | Method | Relation to CSRF |
|---|---|---|---|
| [Wong & Wong, CVMJ 2019](https://doi.org/10.1007/s41095-019-0142-3) | MC rendering denoising | Deep residual learning: standard ResNet direct noisy→clean mapping; uses depth, normal, albedo | **Direct prior for deep residual learning in the target journal.** Generic residual refinement is not novel. It uses auxiliary features, not a low-rank color basis. |
| [Yuan & Zheng, The Visual Computer 2018](https://doi.org/10.1007/s00371-017-1360-2) | Adaptive MC rendering/denoising | Robust PCA preprocessing plus patch propagation/feature filtering | Prior that **PCA/low-rank** is useful for MC noise. Classical, not a learned neural color basis + spatial residual head. |
| [Bako et al., TOG 2017](https://doi.org/10.1145/3072959.3073708) | MC denoising | Kernel-predicting convolutional networks | Kernel prediction is established; different correction parameterization. |
| [Fan et al., CGF 2022](https://doi.org/10.1111/cgf.14338) | Real-time MC denoising | Weight-sharing kernel prediction network | Kernel prediction prior; no low-rank color factorization. |
| [Lee et al., IEEE Access 2024](https://doi.org/10.1109/ACCESS.2024.3369588) | Real-time MC denoising | Multi-scale kernel prediction + temporal accumulation + fusion + refinement module | Residual/refinement stage is established in MC denoising. |
| [Back et al., SIGGRAPH 2022](https://doi.org/10.1145/3528233.3530730) | MC denoising post-correction | Self-supervised post-processing network for pre-trained denoisers, adapted on the noisy test image | Strong prior for **post-correction/refinement and test-time generalization**. Not a low-rank color basis. |
| [Tan & Yuan, CVPR 2026](https://doi.org/10.1109/CVPR54509.2026.03335) | Image restoration (deraining, deblurring, deshading) | Low-rank residual diffusion with adaptive rank selection | Low-rank residual modeling is prior art in restoration, but not MC denoising and not a color basis + spatial residual head. |
| [Su et al., LNCS 2026](https://doi.org/10.1007/978-981-92-3520-9_20) | Low-light image enhancement | Multi-scale dynamic color basis projection; spatially-variant color transform using global color bases | Closest conceptual prior for **global color bases + spatially varying coefficients**, but different task and architecture. |
| [Noizet et al., The Visual Computer 2026](https://doi.org/10.1007/s00371-026-04374-5) | MC denoising | Spectral Monte Carlo denoising | Different color representation (spectral, not RGB-only). |

## Verdict

**No direct duplicate was found** in the queried sources for the exact CSRF combination:

- RGB-only, low-sample Monte Carlo denoising;
- learned shared low-rank/chromatic basis;
- per-pixel coefficient maps;
- plus a full-rank spatial residual head.

However, **the architectural novelty is narrow, not high**:

1. Residual learning/refinement for MC denoising is already established, including in CVMJ (Wong & Wong 2019) and SIGGRAPH post-correction (Back et al. 2022).
2. Low-rank/PCA for MC noise is already established (Yuan & Zheng 2018).
3. Low-rank residual modeling in image restoration is established (Low-Rank Residual Diffusion, CVPR 2026).
4. Global color bases with spatially varying coefficients are established in adjacent enhancement work (Su et al. 2026).
5. Kernel prediction plus refinement modules are established in MC denoising (Bako 2017; Lee et al. 2024).

So CSRF would be a **new combination/factorization** for this specific MC denoising setting, but not a fundamentally new paradigm. A reviewer could reasonably call it "an incremental combination of residual learning, low-rank color modeling, and spatial refinement."

## Implication for the proposed architecture

- If CSRF is pursued, the **novel claim must be precise**:
  - "We show empirically that MC correction is strongly low-rank in color but not in spatial patches; based on this, we introduce a chromatic-spatial factorized refinement head."
  - Do **not** claim "first low-rank residual" or "first color basis" or "first residual refinement."
- The architecture is better positioned as part of an **analysis-driven method paper** than as a new general denoising backbone.
- If the goal is a stronger method contribution, CSRF alone may not be enough. It would need either:
  - a genuinely new mechanism beyond this factorization; or
  - a stronger theoretical/empirical result that the factorization breaks a previously unrecognized limitation; or
  - a clear, consistent empirical advantage over both SceneBias and delta, which the current seed-42 evidence does not yet show.
- A self-supervised test-time adaptation direction would overlap with Back et al. 2022; it should not be presented as new without a clear distinction.

## References

- Wong, K.-M., Wong, T.-T. Deep residual learning for denoising Monte Carlo renderings. Computational Visual Media 5, 239–255 (2019). https://doi.org/10.1007/s41095-019-0142-3
- Yuan, H., Zheng, C. Adaptive rendering based on robust principal component analysis. The Visual Computer 34, 551–562 (2018). https://doi.org/10.1007/s00371-017-1360-2
- Bako, S. et al. Kernel-predicting convolutional networks for denoising Monte Carlo renderings. ACM TOG (2017). https://doi.org/10.1145/3072959.3073708
- Fan, H. et al. Real-time Monte Carlo denoising with weight sharing kernel prediction network. CGF (2022). https://doi.org/10.1111/cgf.14338
- Lee, J. et al. Real-Time Monte Carlo Denoising With Adaptive Fusion Network. IEEE Access (2024). https://doi.org/10.1109/ACCESS.2024.3369588
- Back, J. et al. Self-Supervised Post-Correction for Monte Carlo Denoising. SIGGRAPH (2022). https://doi.org/10.1145/3528233.3530730
- Tan, J., Yuan, J. Low-Rank Residual Diffusion Models. CVPR (2026). https://doi.org/10.1109/CVPR54509.2026.03335
- Su, S. et al. Norm-Driven Illumination and Color Adaptive Wavelet Network for Illumination Adaptation. LNCS (2026). https://doi.org/10.1007/978-981-92-3520-9_20
- Noizet, M. et al. Spectral Monte Carlo denoising. The Visual Computer (2026). https://doi.org/10.1007/s00371-026-04374-5

## Library records added

- `p_9dcf8e10f895` — Wong & Wong 2019, CVMJ
- `p_92e016411594` — Yuan & Zheng 2018, robust PCA for MC denoising
- `p_f6f12719f3cf` — Lee et al. 2024, adaptive fusion with refinement
- `p_10297dc474a9` — Tan & Yuan 2026, Low-Rank Residual Diffusion
- `p_49b1331a9f15` — Su et al. 2026, color adaptive wavelet network
- `p_2c37bb955fd6` — Noizet et al. 2026, spectral MC denoising
- `p_86f4d73dd29d` — Back et al. 2022, self-supervised post-correction

The full comparison matrix is stored in the research project under ID `prj_1e7f53c26a56a493`.
