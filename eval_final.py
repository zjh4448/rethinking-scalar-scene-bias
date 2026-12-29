"""Final-test evaluation for the frozen A-120 base and delta-only refiner.

This script is intentionally separate from model selection: it defaults to the
clean held-out final test split (``dataset_final_v2/test``) and writes one
metrics file per scene.  It supports the 1--64 spp sweep without changing
training.

The earlier ``dataset_final/test`` split was found to have been used
prematurely and is blocked by default; it can only be evaluated with the
explicit ``--allow-old-final-test`` flag for audit purposes, never for the
paper's final report.

Example:
    python eval_final.py --scenes kitchen --spp-list 4 \
        --base output_n2n/redesign_seed42/A_120_kitchen/checkpoints/best_model.pth \
        --refiner output_n2n/redesign_seed42/delta_L1_kitchen/refiner.pth \
        --out output_n2n/final_eval_v2/seed42/4spp/kitchen
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dataset.utils import from_log_domain, read_exr_rgb, to_log_domain  # noqa: E402
from FLIP import compute_flip_score  # noqa: E402
from models.refinement import ResidualRefinement  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402


def evaluate_tensor(pred_log, gt):
    """Return [PIR-PSNR, fixed-range PSNR, SSIM, FLIP]."""
    pred = from_log_domain(pred_log, 0.001)[0].detach().cpu().numpy()
    gt_hwc = gt.transpose(1, 2, 0)
    pred_hwc = pred.transpose(1, 2, 0)
    data_range = float(gt.max() - gt.min())
    pir = peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=data_range)
    fixed = peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=1.0)
    ssim = structural_similarity(gt_hwc, pred_hwc, channel_axis=2, data_range=data_range)
    flip = compute_flip_score(pred, gt)
    return [float(pir), float(fixed), float(ssim), float(flip)]


def load_base(checkpoint, device):
    model = TinyDenoiser(features=[32, 48, 64], use_scene_bias=False).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "dataset_final_v2/test")
    parser.add_argument("--scenes", default="cornell-box,kitchen,living-room,bathroom")
    parser.add_argument("--spp-list", default="4", help="comma-separated, e.g. 1,2,4,8")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--refiner", type=Path, default=None)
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_base(args.base, device)

    refiner = None
    if args.refiner is not None:
        ck = torch.load(args.refiner, map_location=device, weights_only=False)
        refiner = ResidualRefinement(use_gate=ck.get("use_gate", False)).to(device)
        refiner.load_state_dict(ck["model_state_dict"])
        refiner.eval()

    spp_list = [int(v) for v in args.spp_list.split(",")]
    scenes = [s for s in args.scenes.split(",") if s]
    rows = []

    for scene in scenes:
        for spp in spp_list:
            for view in range(10):
                d = args.data_root / scene / f"view_{view:04d}"
                gt = read_exr_rgb(str(d / "ground_truth.exr"))
                inp = torch.from_numpy(read_exr_rgb(str(d / f"spp_{spp:03d}.exr"))).float().unsqueeze(0).to(device)
                x = to_log_domain(inp, 0.001)
                with torch.no_grad():
                    e1, d1, B = base.extract_features(x)
                    raw = evaluate_tensor(x, gt)
                    base_m = evaluate_tensor(B, gt)
                    if refiner is None:
                        y, delta = B, None
                    else:
                        residual = x - B
                        delta, gate = refiner(e1, d1, B, residual)
                        y = B + (gate * residual if gate is not None else 0.0) + delta
                    refined = evaluate_tensor(y, gt) if refiner is not None else None

                row = {
                    "scene": scene,
                    "spp": spp,
                    "view": view,
                    "raw": raw,
                    "base": base_m,
                    "refined": refined,
                }
                if delta is not None:
                    row["delta_mean"] = float(delta.mean())
                    row["delta_abs_mean"] = float(delta.abs().mean())
                rows.append(row)
                if refiner is not None:
                    print(
                        f"{scene} {spp:02d}spp view {view}: base PIR={base_m[0]:.2f} "
                        f"FLIP={base_m[3]:.4f} | refined PIR={refined[0]:.2f} FLIP={refined[3]:.4f}",
                        flush=True,
                    )

    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    summary = {"args": {k: str(v) for k, v in vars(args).items()}, "groups": []}
    keys = ["pir_psnr", "psnr_fixed", "ssim", "flip"]
    for scene in scenes:
        for spp in spp_list:
            group = [r for r in rows if r["scene"] == scene and r["spp"] == spp]
            entry = {"scene": scene, "spp": spp, "views": len(group)}
            for name in ("raw", "base", "refined"):
                vals = [r[name] for r in group if r[name] is not None]
                if vals:
                    mean = np.asarray(vals, dtype=float).mean(0)
                    entry[name] = dict(zip(keys, [float(v) for v in mean]))
            if refiner is not None:
                base_flip = np.asarray([r["base"][3] for r in group])
                ref_flip = np.asarray([r["refined"][3] for r in group])
                entry["delta_psnr_vs_base"] = float(entry["refined"]["pir_psnr"] - entry["base"]["pir_psnr"])
                entry["delta_flip_vs_base"] = float(entry["refined"]["flip"] - entry["base"]["flip"])
                entry["views_flip_worse"] = int((ref_flip > base_flip).sum())
            summary["groups"].append(entry)

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
