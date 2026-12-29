"""Compare low-frequency observability of the correction in linear vs log domain.

T = Y - B, R = X - B.  In linear radiance, X is an unbiased MC estimate, so
lowpass(X) ~= lowpass(Y) and lowpass(T) ~= lowpass(R).  In log domain this
relation is biased by the nonlinear log transform at low sample counts.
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

from dataset.utils import from_log_domain, read_exr_rgb, to_log_domain  # noqa: E402
from models.refinement import ResidualRefinement  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402

SCENES = ("cornell-box", "kitchen", "living-room", "bathroom")
SUFFIX = {"cornell-box": "cornell", "kitchen": "kitchen", "living-room": "living-room", "bathroom": "bathroom"}


def lp(arr, sigma):
    return np.stack([gaussian_filter(arr[c], sigma=sigma, mode="reflect") for c in range(3)])


def hp(arr, sigma):
    return arr - lp(arr, sigma)


def metrics(A, B):
    return {
        "rel_error": float(np.linalg.norm(A - B) / (np.linalg.norm(A) + 1e-12)),
        "cosine": float(np.sum(A * B) / ((np.linalg.norm(A) * np.linalg.norm(B)) + 1e-12)),
        "norm_A": float(np.linalg.norm(A)),
        "norm_B": float(np.linalg.norm(B)),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {"sigmas": [8, 16, 32], "per_scene": {}, "summary": {}}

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

            xl = from_log_domain(x, 0.001)[0].cpu().numpy()
            yl = from_log_domain(y, 0.001)[0].cpu().numpy()
            Bl = from_log_domain(B, 0.001)[0].cpu().numpy()
            T_lin = yl - Bl
            R_lin = xl - Bl
            T_log = y[0].cpu().numpy()
            R_log = (x - B)[0].cpu().numpy()
            row = {"view": i}
            for s in result["sigmas"]:
                row[str(s)] = {
                    "linear_low": metrics(lp(T_lin, s), lp(R_lin, s)),
                    "linear_high": metrics(hp(T_lin, s), hp(R_lin, s)),
                    "log_low": metrics(lp(T_log, s), lp(R_log, s)),
                    "log_high": metrics(hp(T_log, s), hp(R_log, s)),
                }
            rows.append(row)
        result["per_scene"][scene] = rows

    for s in result["sigmas"]:
        for domain in ("linear", "log"):
            for band in ("low", "high"):
                key = f"{domain}_{band}"
                vals = [r[str(s)][key]["cosine"] for rows in result["per_scene"].values() for r in rows]
                rels = [r[str(s)][key]["rel_error"] for rows in result["per_scene"].values() for r in rows]
                result["summary"].setdefault(f"{domain}_{band}", {})[str(s)] = {
                    "cosine_mean": float(np.mean(vals)),
                    "rel_error_mean": float(np.mean(rels)),
                }
    out = ROOT / "diagnostics" / "low_frequency_observability_linear_results.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
