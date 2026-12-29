"""Evaluate a trained residual refinement head on the Cornell test views."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dataset.utils import from_log_domain, read_exr_rgb, to_log_domain  # noqa: E402
from FLIP import compute_flip_score  # noqa: E402
from models.refinement import ResidualRefinement  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate(pred_log, gt):
    pred = from_log_domain(pred_log, 0.001)[0].cpu().numpy()
    gt_hwc = gt.transpose(1, 2, 0)
    pred_hwc = pred.transpose(1, 2, 0)
    pir = peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=float(gt.max() - gt.min()))
    fixed = peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=1.0)
    ssim = structural_similarity(gt_hwc, pred_hwc, channel_axis=2, data_range=float(gt.max() - gt.min()))
    flip = compute_flip_score(pred, gt)
    return [float(pir), float(fixed), float(ssim), float(flip)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/redesign_seed42/config_A_120_cornell.yaml")
    parser.add_argument("--base", type=Path, default=ROOT / "output_n2n/redesign_seed42/A_120_cornell/checkpoints/best_model.pth")
    parser.add_argument("--refiner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", default="cornell-box")
    parser.add_argument("--data-root", type=Path, default=ROOT / "dataset/test")
    parser.add_argument("--allow-old-final-test", action="store_true")
    args = parser.parse_args()

    old_final = (ROOT / "dataset_final/test").resolve()
    if args.data_root.resolve() == old_final and not args.allow_old_final_test:
        parser.error(
            "dataset_final/test is the contaminated split; use "
            "dataset_final_v2/test for the final report"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = TinyDenoiser(features=config["model"].get("features", [32, 48, 64]), use_scene_bias=False).to(device)
    base.load_state_dict(torch.load(args.base, map_location=device, weights_only=False)["model_state_dict"])
    base.eval()
    ck = torch.load(args.refiner, map_location=device, weights_only=False)
    refiner = ResidualRefinement(use_gate=ck.get("use_gate", False)).to(device)
    refiner.load_state_dict(ck["model_state_dict"])
    refiner.eval()

    rows = []
    for i in range(10):
        d = args.data_root / args.scene / f"view_{i:04d}"
        gt = read_exr_rgb(str(d / "ground_truth.exr"))
        inp = torch.from_numpy(read_exr_rgb(str(d / "spp_004.exr"))).float().unsqueeze(0).to(device)
        x = to_log_domain(inp, 0.001)
        with torch.no_grad():
            e1, d1, B = base.extract_features(x)
            R = x - B
            delta, gate = refiner(e1, d1, B, R)
            y = B + (gate * R if gate is not None else 0.0) + delta
            gt_t = torch.from_numpy(gt).float().unsqueeze(0).to(device)
            err = (B - torch.log(gt_t + 0.001)).abs().mean(1)
        base_m = evaluate(B, gt)
        ref_m = evaluate(y, gt)
        row = {
            "view": i,
            "base": base_m,
            "refined": ref_m,
            "delta_mean": float(delta.mean()),
            "delta_abs_mean": float(delta.abs().mean()),
        }
        if gate is not None:
            g = gate[0].mean(0).cpu().numpy()
            row.update(
                {
                    "gate_mean": float(gate.mean()),
                    "gate_abs_mean": float(gate.abs().mean()),
                    "gate_gt_1": float((gate > 1).float().mean()),
                    "gate_corr_error": float(
                        np.corrcoef(g.ravel(), err[0].cpu().numpy().ravel())[0, 1]
                    ),
                }
            )
        rows.append(row)
        print(
            f"view {i}: base PIR={base_m[0]:.2f} refined PIR={ref_m[0]:.2f} "
            f"base FLIP={base_m[3]:.4f} refined FLIP={ref_m[3]:.4f}",
            flush=True,
        )
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    a = np.array([r["refined"] for r in rows], dtype=float)
    b = np.array([r["base"] for r in rows], dtype=float)
    print("base mean PIR/fixed/SSIM/FLIP", np.round(b.mean(0), 4))
    print("refined mean PIR/fixed/SSIM/FLIP", np.round(a.mean(0), 4))
    print("delta abs mean", float(np.mean([r["delta_abs_mean"] for r in rows])))
    print("saved", args.out)


if __name__ == "__main__":
    main()
