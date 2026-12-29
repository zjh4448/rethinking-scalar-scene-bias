"""Summarize the four length-matched SceneBias controls against delta."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output_n2n" / "redesign_seed42"
SCENES = {
    "cornell-box": {"suffix": "cornell", "name": "Cornell Box"},
    "kitchen": {"suffix": "kitchen", "name": "Kitchen"},
    "living-room": {"suffix": "living-room", "name": "Living Room"},
    "bathroom": {"suffix": "bathroom", "name": "Bathroom"},
}
KEYS = ("pir_psnr", "psnr_fixed", "ssim", "flip")


def mean_metrics(rows, field):
    arr = np.asarray([r[field] for r in rows], dtype=float)
    mean = arr.mean(0)
    return {k: float(mean[i]) for i, k in enumerate(KEYS)}


def main() -> int:
    result = {"scenes": {}}
    for scene, meta in SCENES.items():
        suffix = meta["suffix"]
        sb_rows = json.loads(
            (OUT / f"scenebias_A120_{suffix}" / "eval" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        delta_rows = json.loads(
            (OUT / f"delta_L1_{suffix}" / "eval" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        base = mean_metrics(sb_rows, "base")
        sb = mean_metrics(sb_rows, "scenebias")
        delta = mean_metrics(delta_rows, "refined")
        result["scenes"][scene] = {
            "name": meta["name"],
            "base": base,
            "scenebias": sb,
            "delta": delta,
            "delta_psnr_vs_base": float(delta["pir_psnr"] - base["pir_psnr"]),
            "delta_flip_vs_base": float(delta["flip"] - base["flip"]),
            "scenebias_psnr_vs_base": float(sb["pir_psnr"] - base["pir_psnr"]),
            "scenebias_flip_vs_base": float(sb["flip"] - base["flip"]),
            "delta_psnr_vs_scenebias": float(delta["pir_psnr"] - sb["pir_psnr"]),
            "delta_flip_vs_scenebias": float(delta["flip"] - sb["flip"]),
            "w_mean": float(np.mean([r["w_mean"] for r in sb_rows])),
            "w_gt1": float(np.mean([r["w_gt1"] for r in sb_rows])),
        }

    for scene, row in result["scenes"].items():
        print(
            f"{scene:14s} base {row['base']['pir_psnr']:.3f}/{row['base']['flip']:.4f} "
            f"SB {row['scenebias']['pir_psnr']:.3f}/{row['scenebias']['flip']:.4f} "
            f"delta {row['delta']['pir_psnr']:.3f}/{row['delta']['flip']:.4f}"
        )

    out = OUT / "SCENBIAS_LENGTHMATCHED_SUMMARY.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
