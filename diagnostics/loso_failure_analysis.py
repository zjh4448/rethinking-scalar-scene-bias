"""LOSO failure analysis: luminance/contrast and delta behavior.

Evaluates each LOSO fold on all four original test scenes (development split).
For each fold/scene combination it records:
  * mean delta luminance and mean target-correction luminance;
  * base/refined/GT luminance means and standard deviations;
  * y/B and GT/B contrast ratios;
  * mean |delta| and base/refined log-domain absolute error.

This is a diagnostic only.  It never uses ``dataset_final_v2`` and does not
change any model or protocol.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.utils import read_exr_rgb, to_log_domain  # noqa: E402
from models.refinement import ResidualRefinement  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402

FOLDS = ("cornell-box", "kitchen", "living-room", "bathroom")
SCENES = FOLDS


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"split": "dataset/test (development)", "spp": 4, "folds": {}}

    for fold in FOLDS:
        cfg = yaml.safe_load(
            (ROOT / f"configs/loso/config_LOSO_A_120_exclude_{fold}.yaml").read_text(
                encoding="utf-8"
            )
        )
        base = TinyDenoiser(features=cfg["model"]["features"], use_scene_bias=False).to(device)
        base.load_state_dict(
            torch.load(
                ROOT
                / f"output_n2n/loso/A_120_exclude_{fold}/checkpoints/best_model.pth",
                map_location=device,
                weights_only=False,
            )["model_state_dict"]
        )
        base.eval()
        refiner = ResidualRefinement(use_gate=False).to(device)
        refiner.load_state_dict(
            torch.load(
                ROOT / f"output_n2n/loso/delta_L1_exclude_{fold}/refiner.pth",
                map_location=device,
                weights_only=False,
            )["model_state_dict"]
        )
        refiner.eval()

        results["folds"][fold] = {"heldout_scene": fold, "scenes": {}}
        for scene in SCENES:
            rows = []
            for i in range(10):
                d = ROOT / "dataset/test" / scene / f"view_{i:04d}"
                x = to_log_domain(
                    torch.from_numpy(read_exr_rgb(str(d / "spp_004.exr"))).float().unsqueeze(0).to(device),
                    0.001,
                )
                y = torch.log(
                    torch.from_numpy(read_exr_rgb(str(d / "ground_truth.exr"))).float().unsqueeze(0).to(device)
                    + 0.001
                )
                with torch.no_grad():
                    e1, d1, B = base.extract_features(x)
                    R = x - B
                    delta, _ = refiner(e1, d1, B, R)
                    y_pred = B + delta

                B_np = B[0].cpu().numpy()
                Y_np = y[0].cpu().numpy()
                D_np = delta[0].cpu().numpy()
                P_np = y_pred[0].cpu().numpy()
                T_np = Y_np - B_np

                B_lum = B_np.mean(axis=0)
                Y_lum = Y_np.mean(axis=0)
                P_lum = P_np.mean(axis=0)
                T_lum = T_np.mean(axis=0)
                D_lum = D_np.mean(axis=0)

                eps = 1e-12
                rows.append(
                    {
                        "view": i,
                        "D_mean_lum": float(D_lum.mean()),
                        "T_mean_lum": float(T_lum.mean()),
                        "B_lum_mean": float(B_lum.mean()),
                        "B_lum_std": float(B_lum.std()),
                        "y_lum_mean": float(P_lum.mean()),
                        "y_lum_std": float(P_lum.std()),
                        "GT_lum_mean": float(Y_lum.mean()),
                        "GT_lum_std": float(Y_lum.std()),
                        "contrast_ratio_y_over_B": float(P_lum.std() / (B_lum.std() + eps)),
                        "contrast_ratio_GT_over_B": float(Y_lum.std() / (B_lum.std() + eps)),
                        "D_abs_mean": float(np.mean(np.abs(D_np))),
                        "base_abs_err": float(np.mean(np.abs(B_np - Y_np))),
                        "refined_abs_err": float(np.mean(np.abs(P_np - Y_np))),
                        "D_mean_rgb": [float(v) for v in D_np.mean(axis=(1, 2))],
                        "T_mean_rgb": [float(v) for v in T_np.mean(axis=(1, 2))],
                    }
                )

            keys = [k for k in rows[0] if k not in ("view", "D_mean_rgb", "T_mean_rgb")]
            agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
            agg["D_mean_rgb"] = [float(v) for v in np.mean([r["D_mean_rgb"] for r in rows], axis=0)]
            agg["T_mean_rgb"] = [float(v) for v in np.mean([r["T_mean_rgb"] for r in rows], axis=0)]
            results["folds"][fold]["scenes"][scene] = {"aggregate": agg, "views": rows}
            print(
                fold,
                scene,
                {k: round(v, 5) for k, v in agg.items() if isinstance(v, float)},
                flush=True,
            )

    out = ROOT / "diagnostics/loso_failure_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
