"""Test whether the low-frequency correction is observable from the base residual.

For each development view:
    x = 4 spp input in log domain
    y = 4096 spp GT in log domain
    B = frozen A-120 base output
    T = y - B   (target correction)
    R = x - B   (base residual)

Theory: since x is an unbiased MC estimate, for a sufficiently low-passed image
    lowpass(x) ~= lowpass(y),
and therefore lowpass(T) ~= lowpass(R).  The high-frequency part should not be
observable this way.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.utils import read_exr_rgb, to_log_domain  # noqa: E402
from models.refinement import ResidualRefinement  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402

SCENES = ("cornell-box", "kitchen", "living-room", "bathroom")
SUFFIX = {"cornell-box": "cornell", "kitchen": "kitchen", "living-room": "living-room", "bathroom": "bathroom"}


def lp(arr, sigma):
    return np.stack([gaussian_filter(arr[c], sigma=sigma, mode="reflect") for c in range(3)])


def hp(arr, sigma):
    return arr - lp(arr, sigma)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {"sigmas": [8, 16, 32], "per_scene": {}, "summary": {}}
    all_rows = []

    for scene in SCENES:
        cfg = yaml.safe_load(
            (ROOT / f"configs/redesign_seed42/config_A_120_{SUFFIX[scene]}.yaml").read_text(encoding="utf-8")
        )
        base = TinyDenoiser(features=cfg["model"]["features"], use_scene_bias=False).to(device)
        base.load_state_dict(
            torch.load(
                ROOT / f"output_n2n/redesign_seed42/A_120_{SUFFIX[scene]}/checkpoints/best_model.pth",
                map_location=device,
                weights_only=False,
            )["model_state_dict"]
        )
        base.eval()
        refiner = ResidualRefinement(use_gate=False).to(device)
        refiner.load_state_dict(
            torch.load(
                ROOT / f"output_n2n/redesign_seed42/delta_L1_{SUFFIX[scene]}/refiner.pth",
                map_location=device,
                weights_only=False,
            )["model_state_dict"]
        )
        refiner.eval()

        rows = []
        for i in range(10):
            d = ROOT / "dataset" / "test" / scene / f"view_{i:04d}"
            x = to_log_domain(torch.from_numpy(read_exr_rgb(str(d / "spp_004.exr"))).float().unsqueeze(0).to(device), 0.001)
            y = torch.log(torch.from_numpy(read_exr_rgb(str(d / "ground_truth.exr"))).float().unsqueeze(0).to(device) + 0.001)
            with torch.no_grad():
                e1, d1, B = base.extract_features(x)
                R_t = x - B
                T_t = y - B

            T = T_t[0].cpu().numpy()
            R = R_t[0].cpu().numpy()
            row = {"view": i}
            for s in result["sigmas"]:
                T_low = lp(T, s)
                R_low = lp(R, s)
                T_high = hp(T, s)
                R_high = hp(R, s)
                rel_low = np.linalg.norm(T_low - R_low) / (np.linalg.norm(T_low) + 1e-12)
                rel_high = np.linalg.norm(T_high - R_high) / (np.linalg.norm(T_high) + 1e-12)
                row[str(s)] = {"low_rel_error": float(rel_low), "high_rel_error": float(rel_high)}
            rows.append(row)
            all_rows.append(row)
        result["per_scene"][scene] = rows

    for s in result["sigmas"]:
        vals = [r[str(s)]["low_rel_error"] for r in all_rows]
        hvals = [r[str(s)]["high_rel_error"] for r in all_rows]
        result["summary"][str(s)] = {
            "low_rel_error_mean": float(np.mean(vals)),
            "low_rel_error_std": float(np.std(vals, ddof=1)),
            "high_rel_error_mean": float(np.mean(hvals)),
            "high_rel_error_std": float(np.std(hvals, ddof=1)),
        }

    out = ROOT / "diagnostics" / "low_frequency_observability_results.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
