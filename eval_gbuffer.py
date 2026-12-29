"""Evaluate the G-buffer upper-bound model on an explicit dataset split.

The G-buffer model is not the main method.  It receives RGB plus
albedo/normal/inverse-depth and is trained as a separate upper-bound model.
"""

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

from dataset.utils import (  # noqa: E402
    from_log_domain,
    read_exr_gray,
    read_exr_rgb,
    to_log_domain,
)
from FLIP import compute_flip_score  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_tensor(pred_log, gt):
    pred = from_log_domain(pred_log, 0.001)[0].detach().cpu().numpy()
    pred_hwc = pred.transpose(1, 2, 0)
    gt_hwc = gt.transpose(1, 2, 0)
    data_range = float(gt.max() - gt.min())
    return [
        float(peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=data_range)),
        float(peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=1.0)),
        float(structural_similarity(gt_hwc, pred_hwc, channel_axis=2, data_range=data_range)),
        float(compute_flip_score(pred, gt)),
    ]


def gbuffer_input(view_dir, device):
    inp = read_exr_rgb(str(view_dir / "spp_004.exr"))
    albedo = read_exr_rgb(str(view_dir / "albedo.exr"))
    normal = read_exr_rgb(str(view_dir / "normal.exr"))
    depth = read_exr_gray(str(view_dir / "depth.exr"))
    depth = 1.0 / (1.0 + depth)
    x = to_log_domain(torch.from_numpy(inp).float().unsqueeze(0).to(device), 0.001)
    extra = torch.from_numpy(np.concatenate([albedo, normal, depth], axis=0)).float()
    extra = extra.unsqueeze(0).to(device)
    return torch.cat([x, extra], dim=1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scene", default="cornell-box")
    parser.add_argument("--data-root", type=Path, default=ROOT / "dataset/test")
    parser.add_argument("--out", type=Path, required=True)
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
    model = TinyDenoiser(
        in_ch=int(config["model"].get("in_ch", 3)),
        features=config["model"].get("features", [32, 48, 64]),
        use_scene_bias=False,
    ).to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    rows = []
    for i in range(10):
        d = args.data_root / args.scene / f"view_{i:04d}"
        gt = read_exr_rgb(str(d / "ground_truth.exr"))
        inp = read_exr_rgb(str(d / "spp_004.exr"))
        x = to_log_domain(torch.from_numpy(inp).float().unsqueeze(0).to(device), 0.001)
        with torch.no_grad():
            g_in = gbuffer_input(d, device)
            y = model(g_in)
        rows.append(
            {
                "view": i,
                "raw": evaluate_tensor(x, gt),
                "gbuffer": evaluate_tensor(y, gt),
            }
        )
        print(
            f"view {i}: raw PIR={rows[-1]['raw'][0]:.2f} "
            f"gbuffer PIR={rows[-1]['gbuffer'][0]:.2f}",
            flush=True,
        )

    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    keys = ["pir_psnr", "psnr_fixed", "ssim", "flip"]
    summary = {"groups": []}
    for name in ("raw", "gbuffer"):
        vals = np.asarray([r[name] for r in rows], dtype=float).mean(0)
        summary[name] = dict(zip(keys, [float(v) for v in vals]))
    summary["scene"] = args.scene
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
