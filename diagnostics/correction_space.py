"""Correction-space analysis: T = Y - B, R = X - B, D = delta output.

Computes parallel/orthogonal decomposition of the base correction and of the
refinement head output on the test views.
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


SCENES = ["cornell-box", "kitchen", "living-room", "bathroom"]
CONFIG_NAMES = {"cornell-box": "cornell", "kitchen": "kitchen", "living-room": "living-room", "bathroom": "bathroom"}
DELTA_NAMES = {"cornell-box": "cornell", "kitchen": "kitchen", "living-room": "living-room", "bathroom": "bathroom"}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {"per_scene": {}, "per_view": []}
    all_rows = []

    for scene in SCENES:
        cfg = yaml.safe_load(
            (ROOT / f"configs/redesign_seed42/config_A_120_{CONFIG_NAMES[scene]}.yaml").read_text(encoding="utf-8")
        )
        base = TinyDenoiser(features=cfg["model"]["features"], use_scene_bias=False).to(device)
        base.load_state_dict(
            torch.load(
                ROOT / f"output_n2n/redesign_seed42/A_120_{CONFIG_NAMES[scene]}/checkpoints/best_model.pth",
                map_location=device,
                weights_only=False,
            )["model_state_dict"]
        )
        base.eval()
        refiner = ResidualRefinement(use_gate=False).to(device)
        refiner.load_state_dict(
            torch.load(
                ROOT / f"output_n2n/redesign_seed42/delta_L1_{DELTA_NAMES[scene]}/refiner.pth",
                map_location=device,
                weights_only=False,
            )["model_state_dict"]
        )
        refiner.eval()

        rows = []
        for i in range(10):
            d = ROOT / "dataset/test" / scene / f"view_{i:04d}"
            x = to_log_domain(torch.from_numpy(read_exr_rgb(str(d / "spp_004.exr"))).float().unsqueeze(0).to(device), 0.001)
            y = torch.log(torch.from_numpy(read_exr_rgb(str(d / "ground_truth.exr"))).float().unsqueeze(0).to(device) + 0.001)
            with torch.no_grad():
                e1, d1, B = base.extract_features(x)
                R = x - B
                delta, _ = refiner(e1, d1, B, R)
                D = delta

            T = (y - B)[0].cpu().numpy()
            R_np = R[0].cpu().numpy()
            D_np = D[0].cpu().numpy()

            # Per-pixel scalar projection of T onto R (best possible scalar-gain E).
            rr = (R_np * R_np).sum(0) + 1e-8
            alpha = (T * R_np).sum(0) / rr
            E_parallel = alpha[None, :, :] * R_np
            T_parallel = (T * R_np).sum(0, keepdims=True) / rr[None] * R_np
            T_perp = T - T_parallel
            D_parallel = (D_np * R_np).sum(0, keepdims=True) / rr[None] * R_np
            D_perp = D_np - D_parallel

            def l1(a):
                return float(np.mean(np.abs(a)))

            row = {
                "scene": scene,
                "view": i,
                "T_abs": l1(T),
                "T_parallel_abs": l1(T_parallel),
                "T_perp_abs": l1(T_perp),
                "E_oracle_res_abs": l1(T - E_parallel),
                "delta_res_abs": l1(T - D_np),
                "D_abs": l1(D_np),
                "D_parallel_abs": l1(D_parallel),
                "D_perp_abs": l1(D_perp),
                "T_perp_minus_D_perp_abs": l1(T_perp - D_perp),
                "orth_frac_T": float((T_perp ** 2).sum() / ((T ** 2).sum() + 1e-12)),
                "orth_frac_D": float((D_perp ** 2).sum() / ((D_np ** 2).sum() + 1e-12)),
                "alpha_mean": float(alpha.mean()),
                "D_mean_rgb": [float(v) for v in D_np.mean(axis=(1, 2))],
                "T_mean_rgb": [float(v) for v in T.mean(axis=(1, 2))],
            }
            rows.append(row)
            all_rows.append(row)

        keys = [k for k in rows[0] if k not in ("scene", "view", "D_mean_rgb", "T_mean_rgb")]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        agg["D_mean_rgb"] = [float(v) for v in np.mean([r["D_mean_rgb"] for r in rows], axis=0)]
        agg["T_mean_rgb"] = [float(v) for v in np.mean([r["T_mean_rgb"] for r in rows], axis=0)]
        result["per_scene"][scene] = {"aggregate": agg, "views": rows}
        result["per_view"].extend(rows)
        print(scene, {k: round(v, 5) for k, v in agg.items() if isinstance(v, float)}, flush=True)

    out = ROOT / "diagnostics/correction_space_results.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
