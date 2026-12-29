# Stochastic Range–Null Identifiability for Monte Carlo Corrections

**Date:** 2026-12-30  
**Status:** theory + development/LOSO pilot. This is a proposed strong-innovation framework, not a completed or fully validated method.

## 1. Experimental decomposition

The existing results support four facts:

1. Scalar SceneBias is a parallel-only correction `(1-w)R`, while the target correction `T=Y-B` has 7.0–35.9% energy orthogonal to `R`.
2. The correction is strongly low-rank in color (single direction explains 93.5–95.5%) but not in spatial patches (K=4 explains 7.8% on the 32-spp target and 33.7% on 4096-spp GT).
3. The additive delta head improves 4-spp in-scene PSNR but fails to dominate a length-matched SceneBias and degrades on LOSO (mean about -0.092 dB; Cornell -0.798 dB).
4. The LOSO failures are systematic tone/contrast shifts, and the whole pipeline is trained in log domain, where the MC estimator is no longer unbiased.

## 2. New analysis: linear vs log observability

We compared `T=Y-B` and `R=X-B` after Gaussian low-pass filtering at σ=8/16/32. Mean cosine over 4 scenes × 10 views:

| Domain | Band | σ=8 | σ=16 | σ=32 |
|---|---:|---:|---:|---:|
| Linear | low | 0.807 | 0.915 | 0.966 |
| Log | low | 0.731 | 0.750 | 0.776 |
| Linear | high | 0.091 | 0.094 | 0.097 |
| Log | high | 0.084 | 0.084 | 0.090 |

The low-frequency target correction is observable from the low-frequency base residual in linear radiance, but much less so in log domain. The high-frequency component is not observable from a single low-sample input.

## 3. Theory: stochastic range–null identifiability

Let `X` be an unbiased linear-radiance MC estimate of `Y`, `B` a deterministic base denoiser, `T=Y-B`, and `R=X-B`. Let `L` be a linear low-frequency operator and `H=I-L` its high-frequency complement.

Because `L` is linear and `X` is unbiased,

```
E[L(X-B)] = L(Y-B) = L(T).
```

So the **range component** `L(T)` is statistically identifiable from `L(R)` without ground truth.

The **null component** `H(T)` is not identifiable from a single low-sample observation: `H(X)` removes the low-frequency averaging that suppresses MC noise, so its SNR is low. Without a prior, any estimator of `H(T)` has irreducible risk; the Bayes/MMSE estimator is a shrinkage/prior-based estimate of the null component, not the raw high-frequency residual.

The log transform breaks the unbiasedness relation:

```
E[log(X+eps)] != log(Y+eps),
```

so the low-frequency range component is biased in log domain. This explains the weaker log-domain calibration and provides a principled reason to perform range estimation in linear radiance.

### Corollary for SceneBias and delta

- SceneBias is a **scalar shrinkage** along `R`, i.e. a one-dimensional range-only estimator.
- An unconstrained delta head tries to learn both the identifiable range component and the unidentifiable null component; the latter is where scene overfitting and tone drift enter.
- The principled architecture should **compute the range component analytically** and **learn only the null component**.

## 4. Proposed architecture: RNC-Net

**RNC-Net = Range–Null Correction Network**

```
X_lin, B_lin
C_range = L(X_lin - B_lin)        # identifiable, parameter-free, linear domain
B1_lin = B_lin + C_range
B1_log = log(B1_lin + eps)

C_null = H(Head(e1, d1, B1_log, X_log - B1_log))  # learned prior for unidentifiable part
y = B1_log + C_null
```

Components:

- **Range branch**: linear-domain low-frequency correction; no training; unbiased under MC.
- **Null branch**: small CNN; learns the prior for the unidentifiable high-frequency component.

The decomposition is not a post-hoc calibration: the range component is part of the architecture, and the null branch is trained only for the component that cannot be identified analytically.

## 5. Pilot evidence for the range branch

The parameter-free range branch alone improves the base on all four development scenes and all four LOSO folds. Examples at σ=8:

| Fold | Base PSNR / FLIP | Base + range |
|---|---:|---:|
| Cornell | 52.640 / 0.1933 | 52.888 / 0.1556 |
| Kitchen | 38.468 / 0.1786 | 38.583 / 0.1758 |
| Living | 46.865 / 0.3194 | 47.075 / 0.3041 |
| Bathroom | 30.043 / 0.3108 | 30.111 / 0.2419 |

Most notably, Cornell LOSO improves by +0.248 dB with the range branch, whereas the learned delta head degrades it by -0.798 dB.

## 6. Novelty search

No direct duplicate was found for the exact MC-specific statement:

> the correction's low-frequency range component is identifiable from the base residual in linear radiance, while its high-frequency null component is not.

Closest work:

- range–null space decomposition for inverse problems and diffusion restoration;
- low-pass pyramid / multi-scale MC denoising;
- log-domain training and tone-mapping Noise2Noise;
- normalization-equivariant networks;
- self-supervised post-correction.

The general range–null decomposition is known. The new claims must be the **stochastic MC identifiability theorem**, the **linear-vs-log bias analysis**, and the **RNC-Net architecture**, not merely "use a low-pass filter."

## 7. Why this is a strong-innovation package

It provides all of:

1. a new theoretical statement about what is identifiable in a stochastic MC correction;
2. a new architecture that separates the identifiable and unidentifiable components;
3. a parameter-free branch that improves all LOSO folds;
4. a testable explanation of why log-domain correction and scene-specific heads drift;
5. a clear link to the existing correction-space analysis.

It is not a combination of SceneBias and delta: it changes what is computed analytically and what is learned.

## 8. Required validation before claiming strong innovation

- Prove the range–null identifiability statement and the high-frequency non-identifiability/minimax argument.
- Train the null branch (HFL) on top of the range branch.
- Compare base, delta, SceneBias, range-only, and range+null.
- Run linear-domain vs log-domain range branch controls.
- Ablate the low-pass scale, the null-branch target, and the head inputs.
- Validate on more scenes and a fresh final test split (v3; v2 is consumed).
- Report negative results; do not claim SOTA.

## 9. Kill criteria

If the null branch cannot recover the delta head's 4-spp PSNR while preserving the range branch's LOSO gains, the full RNC-Net is not a strong architecture. In that case, the fallback is an analysis-first paper on stochastic range–null identifiability + the parameter-free range branch, not a new network claim.
