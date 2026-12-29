"""Visualize the LOSO Cornell held-out base-vs-delta comparison.

Uses the development test split only.  Outputs:
  * a full-frame and crop comparison of input/base/delta/GT;
  * an error-map figure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import Rectangle
from skimage.metrics import peak_signal_noise_ratio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.utils import from_log_domain, read_exr_rgb, to_log_domain  # noqa: E402
from FLIP import compute_flip_score  # noqa: E402
from models.refinement import ResidualRefinement  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402


def make_vis(img, vmax, gamma=2.2):
    return np.clip(img, 0.0, vmax) ** (1.0 / gamma) / (vmax ** (1.0 / gamma))


def psnr(pred, gt):
    data_range = float(gt.max() - gt.min())
    return float(
        peak_signal_noise_ratio(
            gt.transpose(1, 2, 0), pred.transpose(1, 2, 0), data_range=data_range
        )
    )


def main() -> int:
    fold = "cornell-box"
    view = 0
    crop_size = 256

    cfg = yaml.safe_load(
        (ROOT / f"configs/loso/config_LOSO_A_120_exclude_{fold}.yaml").read_text(
            encoding="utf-8"
        )
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = TinyDenoiser(features=cfg["model"]["features"], use_scene_bias=False).to(device)
    base.load_state_dict(
        torch.load(
            ROOT / f"output_n2n/loso/A_120_exclude_{fold}/checkpoints/best_model.pth",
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

    d = ROOT / "dataset/test" / fold / f"view_{view:04d}"
    inp = read_exr_rgb(str(d / "spp_004.exr"))
    gt = read_exr_rgb(str(d / "ground_truth.exr"))
    x = to_log_domain(torch.from_numpy(inp).float().unsqueeze(0).to(device), 0.001)
    with torch.no_grad():
        e1, d1, B = base.extract_features(x)
        R = x - B
        delta, _ = refiner(e1, d1, B, R)
        y = B + delta

    inp_np = inp
    B_np = from_log_domain(B, 0.001)[0].detach().cpu().numpy()
    y_np = from_log_domain(y, 0.001)[0].detach().cpu().numpy()
    gt_np = gt
    delta_np = delta[0].detach().cpu().numpy()

    vmax = float(np.percentile(gt_np, 99.5))
    panels = [
        ("Input 4 spp", inp_np),
        ("A-120 LOSO base", B_np),
        ("A-120 + delta (LOSO)", y_np),
        ("Ground truth 4096 spp", gt_np),
    ]

    base_psnr, base_flip = psnr(B_np, gt_np), float(
        compute_flip_score(B_np, gt_np)
    )
    delta_psnr, delta_flip = psnr(y_np, gt_np), float(
        compute_flip_score(y_np, gt_np)
    )
    panel_titles = [
        panels[0][0],
        f"{panels[1][0]}\nPSNR {base_psnr:.2f} dB, FLIP {base_flip:.4f}",
        f"{panels[2][0]}\nPSNR {delta_psnr:.2f} dB, FLIP {delta_flip:.4f}",
        panels[3][0],
    ]

    # Pick the 256x256 window with the largest mean |delta|.
    mag = np.abs(delta_np).mean(0)
    best = (-1.0, 0, 0)
    for yy in range(0, mag.shape[0] - crop_size + 1, 16):
        for xx in range(0, mag.shape[1] - crop_size + 1, 16):
            score = float(mag[yy : yy + crop_size, xx : xx + crop_size].mean())
            if score > best[0]:
                best = (score, yy, xx)
    _, cy, cx = best

    out_dir = ROOT / "output_n2n/loso/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.8))
    for col, (title, img) in enumerate(panels):
        full = make_vis(img.transpose(1, 2, 0), vmax)
        crop = make_vis(img[:, cy : cy + crop_size, cx : cx + crop_size].transpose(1, 2, 0), vmax)
        axes[0, col].imshow(full)
        axes[0, col].set_title(panel_titles[col], fontsize=12)
        axes[0, col].axis("off")
        axes[1, col].imshow(crop)
        axes[1, col].axis("off")
        rect = Rectangle((cx, cy), crop_size, crop_size, fill=False, edgecolor="yellow", linewidth=1.2)
        axes[0, col].add_patch(rect)

    axes[0, 0].set_ylabel("Full view", fontsize=12)
    axes[1, 0].set_ylabel("Crop", fontsize=12)
    fig.suptitle(
        "LOSO held-out Cornell (exclude Cornell fold), development test view_0000\n"
        "shared tone mapping; crop is the 256x256 window with largest mean |delta|",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = out_dir / "cornell_loso_view0000_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Error maps: absolute log-domain error, shared scale.
    eps = 1e-6
    base_err = np.abs(np.log(B_np + eps) - np.log(gt_np + eps)).mean(0)
    delta_err = np.abs(np.log(y_np + eps) - np.log(gt_np + eps)).mean(0)
    err_max = max(float(base_err.max()), float(delta_err.max()))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    im = axes[0].imshow(base_err, cmap="inferno", vmin=0, vmax=err_max)
    axes[0].set_title("Base abs log error")
    im2 = axes[1].imshow(delta_err, cmap="inferno", vmin=0, vmax=err_max)
    axes[1].set_title("Refined abs log error")
    dm = axes[2].imshow(delta_np.mean(0), cmap="RdBu_r", vmin=-0.1, vmax=0.1)
    axes[2].set_title("mean delta luminance")
    axes[3].imshow(mag, cmap="magma")
    axes[3].set_title("mean |delta|")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    fig.colorbar(dm, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle("LOSO Cornell held-out view_0000 error and correction maps", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out2 = out_dir / "cornell_loso_view0000_error_maps.png"
    fig.savefig(out2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "fold": fold,
        "view": view,
        "crop": {"y": cy, "x": cx, "size": crop_size},
        "base": {"psnr": base_psnr, "flip": base_flip},
        "delta": {"psnr": delta_psnr, "flip": delta_flip},
        "tone_map_vmax_percentile_99_5": vmax,
    }
    (out_dir / "cornell_loso_view0000_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print("saved", out)
    print("saved", out2)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
