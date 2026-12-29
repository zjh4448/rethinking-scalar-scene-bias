"""Evaluate an original SceneBias head trained on a frozen A base."""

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
from models.scene_bias import SceneBias  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def metrics(pred_log, gt):
    pred = from_log_domain(pred_log, 0.001)[0].cpu().numpy()
    pred_hwc = pred.transpose(1, 2, 0)
    gt_hwc = gt.transpose(1, 2, 0)
    dr = float(gt.max() - gt.min())
    return [
        float(peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=dr)),
        float(peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=1.0)),
        float(structural_similarity(gt_hwc, pred_hwc, channel_axis=2, data_range=dr)),
        float(compute_flip_score(pred, gt)),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/redesign_seed42/config_A_120_cornell.yaml")
    parser.add_argument("--base", type=Path, default=ROOT / "output_n2n/redesign_seed42/A_120_cornell/checkpoints/best_model.pth")
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--scene", default="cornell-box")
    parser.add_argument("--data-root", type=Path, default=ROOT / "dataset/test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--allow-old-final-test",
        action="store_true",
        help="permit the contaminated dataset_final/test split for audit only",
    )
    args = parser.parse_args()

    old_final = (ROOT / "dataset_final/test").resolve()
    if args.data_root.resolve() == old_final and not args.allow_old_final_test:
        parser.error(
            "dataset_final/test is the contaminated split; use "
            "dataset_final_v2/test for the final report, or pass "
            "--allow-old-final-test only for an audit run"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = TinyDenoiser(features=config["model"].get("features", [32, 48, 64]), use_scene_bias=False).to(device)
    base.load_state_dict(torch.load(args.base, map_location=device, weights_only=False)["model_state_dict"])
    base.eval()
    ck = torch.load(args.head, map_location=device, weights_only=False)
    head = SceneBias(in_ch=32).to(device)
    head.load_state_dict(ck["model_state_dict"])
    head.eval()
    w_min = float(ck.get("w_min", 0.0))
    w_max = float(ck.get("w_max", 1.5))
    bias_scale = float(ck.get("bias_scale", 1.0))

    rows = []
    for i in range(10):
        d = args.data_root / args.scene / f"view_{i:04d}"
        gt = read_exr_rgb(str(d / "ground_truth.exr"))
        inp = torch.from_numpy(read_exr_rgb(str(d / "spp_004.exr"))).float().unsqueeze(0).to(device)
        x = to_log_domain(inp, 0.001)
        gt_t = torch.from_numpy(gt).float().unsqueeze(0).to(device)
        gt_log = torch.log(gt_t + 0.001)
        with torch.no_grad():
            e1, d1, B = base.extract_features(x)
            bias = head(e1)
            w = torch.clamp(1.0 - bias * bias_scale, w_min, w_max)
            y = x - w * (x - B)
            err = (B - gt_log).abs().mean(1)
        w_np = w[0, 0].cpu().numpy()
        b_np = bias[0, 0].cpu().numpy()
        e_np = err[0].cpu().numpy()
        row = {
            "view": i,
            "base": metrics(B, gt),
            "scenebias": metrics(y, gt),
            "w_mean": float(w_np.mean()),
            "w_min": float(w_np.min()),
            "w_max": float(w_np.max()),
            "w_gt1": float((w_np > 1).mean()),
            "corr_bias_error": float(np.corrcoef(b_np.ravel(), e_np.ravel())[0, 1]),
        }
        rows.append(row)
        print(
            f"view {i}: base PIR={row['base'][0]:.2f} sb PIR={row['scenebias'][0]:.2f} "
            f"base FLIP={row['base'][3]:.4f} sb FLIP={row['scenebias'][3]:.4f} "
            f"w_mean={row['w_mean']:.3f}",
            flush=True,
        )
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    a = np.array([r["scenebias"] for r in rows], dtype=float)
    b = np.array([r["base"] for r in rows], dtype=float)
    print("base mean PIR/fixed/SSIM/FLIP", np.round(b.mean(0), 4))
    print("scenebias mean PIR/fixed/SSIM/FLIP", np.round(a.mean(0), 4))
    print("w_mean", float(np.mean([r["w_mean"] for r in rows])), "w_gt1", float(np.mean([r["w_gt1"] for r in rows])))
    print("saved", args.out)


if __name__ == "__main__":
    main()
