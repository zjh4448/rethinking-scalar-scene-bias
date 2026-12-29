"""Pilot: replace the low-frequency correction with the linear-domain observable one."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.ndimage import gaussian_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.utils import from_log_domain, read_exr_rgb, to_log_domain  # noqa: E402
from FLIP import compute_flip_score  # noqa: E402
from models.refinement import ResidualRefinement  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402

SCENES = ("cornell-box", "kitchen", "living-room", "bathroom")
SUFFIX = {"cornell-box": "cornell", "kitchen": "kitchen", "living-room": "living-room", "bathroom": "bathroom"}


def lp(arr, sigma):
    return np.stack([gaussian_filter(arr[c], sigma=sigma, mode="reflect") for c in range(3)])


def metrics(pred_log, gt):
    pred = from_log_domain(torch.from_numpy(pred_log).unsqueeze(0), 0.001)[0].numpy()
    gt_hwc = gt.transpose(1, 2, 0)
    pred_hwc = pred.transpose(1, 2, 0)
    dr = float(gt.max() - gt.min())
    return [
        float(peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=dr)),
        float(structural_similarity(gt_hwc, pred_hwc, channel_axis=2, data_range=dr)),
        float(compute_flip_score(pred, gt)),
    ]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {}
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

            B_lin = from_log_domain(B, 0.001)[0].cpu().numpy()
            X_lin = from_log_domain(x, 0.001)[0].cpu().numpy()
            Y_lin = from_log_domain(y, 0.001)[0].cpu().numpy()
            B_log = B[0].cpu().numpy()
            row = {"view": i, "base": metrics(B_log, Y_lin), "llo": {}}
            for s in (8, 16, 32):
                C_low = lp(X_lin - B_lin, s)
                y_lin = np.maximum(B_lin + C_low, 0.0)
                y_log = np.log(y_lin + 0.001)
                row["llo"][str(s)] = metrics(y_log, Y_lin)
            rows.append(row)
        result[scene] = rows
        print(scene, "base", np.mean([r["base"] for r in rows], axis=0))
        for s in (8, 16, 32):
            print("  llo", s, np.mean([r["llo"][str(s)] for r in rows], axis=0))
    (ROOT / "diagnostics" / "llo_pilot_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
