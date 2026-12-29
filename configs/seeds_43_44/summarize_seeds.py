"""Summarize the 3-seed development-test results for A-120 and A-120+delta."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output_n2n" / "seeds_43_44"
SCENES = {
    "cornell-box": "cornell",
    "kitchen": "kitchen",
    "living-room": "living-room",
    "bathroom": "bathroom",
}
SEEDS = (42, 43, 44)
KEYS = ("pir_psnr", "psnr_fixed", "ssim", "flip")


def metric_path(scene_suffix: str, seed: int) -> Path:
    if seed == 42:
        return (
            ROOT
            / "output_n2n"
            / "redesign_seed42"
            / f"delta_L1_{scene_suffix}"
            / "eval"
            / "metrics.json"
        )
    return OUT / f"delta_L1_{scene_suffix}_seed{seed}" / "eval" / "metrics.json"


def mean_metrics(rows, field):
    arr = np.asarray([r[field] for r in rows], dtype=float)
    mean = arr.mean(0)
    return {k: float(mean[i]) for i, k in enumerate(KEYS)}


def main() -> int:
    result = {"split": "dataset/test (development)", "spp": 4, "seeds": list(SEEDS), "scenes": {}}
    for scene, suffix in SCENES.items():
        per_seed = []
        for seed in SEEDS:
            p = metric_path(suffix, seed)
            if not p.exists():
                print(f"missing: {p}")
                return 1
            rows = json.loads(p.read_text(encoding="utf-8"))
            per_seed.append(
                {
                    "seed": seed,
                    "base": mean_metrics(rows, "base"),
                    "delta": mean_metrics(rows, "refined"),
                }
            )
        result["scenes"][scene] = {"per_seed": per_seed, "summary": {}}
        for side in ("base", "delta"):
            for key in KEYS:
                vals = [s[side][key] for s in per_seed]
                result["scenes"][scene]["summary"].setdefault(side, {})[key] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                }
        deltas = [
            s["delta"]["pir_psnr"] - s["base"]["pir_psnr"] for s in per_seed
        ]
        result["scenes"][scene]["summary"]["delta_psnr_vs_base"] = {
            "mean": float(np.mean(deltas)),
            "std": float(np.std(deltas, ddof=1)),
        }
        print(
            f"{scene:14s} base PSNR {np.mean([s['base']['pir_psnr'] for s in per_seed]):.3f} "
            f"delta PSNR {np.mean([s['delta']['pir_psnr'] for s in per_seed]):.3f} "
            f"DeltaPSNR {np.mean(deltas):+.3f}"
        )

    out = OUT / "SEEDS_42_43_44_DEV_SUMMARY.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
