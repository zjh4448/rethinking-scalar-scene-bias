"""Oracle low-rank analysis using test 4096-spp ground truth instead of the 32-spp target."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.utils import read_exr_rgb, to_log_domain  # noqa: E402
from diagnostics.residual_lowrank import SCENES, CONFIG_NAMES, energy_spectrum  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", type=int, default=10)
    parser.add_argument("--patch", type=int, default=16)
    parser.add_argument("--patches-per-view", type=int, default=64)
    parser.add_argument("--out", type=Path, default=ROOT / "diagnostics/residual_lowrank_gt_results.json")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_T, all_R, all_TC, all_RC, all_TI, all_RI = [], [], [], [], [], []
    per_scene = {}

    for scene in SCENES:
        cfg_path = ROOT / f"configs/redesign_seed42/config_A_120_{CONFIG_NAMES[scene]}.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        base = TinyDenoiser(features=cfg["model"]["features"], use_scene_bias=False).to(device)
        base.load_state_dict(
            torch.load(
                ROOT / f"output_n2n/redesign_seed42/A_120_{CONFIG_NAMES[scene]}/checkpoints/best_model.pth",
                map_location=device,
                weights_only=False,
            )["model_state_dict"]
        )
        base.eval()

        t_patch, r_patch, t_color, r_color, t_image, r_image = [], [], [], [], [], []
        for i in range(args.views):
            d = ROOT / "dataset/test" / scene / f"view_{i:04d}"
            x = to_log_domain(torch.from_numpy(read_exr_rgb(str(d / "spp_004.exr"))).float().unsqueeze(0).to(device), 0.001)
            y = torch.log(torch.from_numpy(read_exr_rgb(str(d / "ground_truth.exr"))).float().unsqueeze(0).to(device) + 0.001)
            with torch.no_grad():
                _, _, B = base.extract_features(x)
                T = (y - B).detach().cpu().numpy()[0]
                R = (x - B).detach().cpu().numpy()[0]
            _, H, W = T.shape
            for arr, patches, colors, images in [
                (T, t_patch, t_color, t_image),
                (R, r_patch, r_color, r_image),
            ]:
                for _ in range(args.patches_per_view):
                    top = rng.integers(0, H - args.patch + 1)
                    left = rng.integers(0, W - args.patch + 1)
                    patches.append(arr[:, top:top + args.patch, left:left + args.patch].reshape(-1))
                flat = arr.reshape(3, -1).T
                sel = rng.choice(flat.shape[0], size=min(4096, flat.shape[0]), replace=False)
                colors.append(flat[sel])
                ys = rng.integers(0, H, size=1024)
                xs = rng.integers(0, W, size=1024)
                images.append(arr[:, ys, xs].reshape(-1))

        per_scene[scene] = {
            "T_patch": energy_spectrum(np.stack(t_patch), [1, 2, 4, 8, 16, 32]),
            "R_patch": energy_spectrum(np.stack(r_patch), [1, 2, 4, 8, 16, 32]),
            "T_color": energy_spectrum(np.concatenate(t_color, axis=0), [1, 2, 3]),
            "R_color": energy_spectrum(np.concatenate(r_color, axis=0), [1, 2, 3]),
            "T_image": energy_spectrum(np.stack(t_image), [1, 2, 4, 8, 16]),
            "R_image": energy_spectrum(np.stack(r_image), [1, 2, 4, 8, 16]),
        }
        all_T.extend(t_patch)
        all_R.extend(r_patch)
        all_TC.append(np.concatenate(t_color, axis=0))
        all_RC.append(np.concatenate(r_color, axis=0))
        all_TI.extend(t_image)
        all_RI.extend(r_image)
        print(scene, per_scene[scene]["T_patch"], flush=True)

    result = {
        "views_per_scene": args.views,
        "patch": args.patch,
        "patches_per_view": args.patches_per_view,
        "source": "test 4096-spp ground truth",
        "per_scene": per_scene,
        "all_scene_shared": {
            "T_patch": energy_spectrum(np.stack(all_T), [1, 2, 4, 8, 16, 32]),
            "R_patch": energy_spectrum(np.stack(all_R), [1, 2, 4, 8, 16, 32]),
            "T_color": energy_spectrum(np.concatenate(all_TC, axis=0), [1, 2, 3]),
            "R_color": energy_spectrum(np.concatenate(all_RC, axis=0), [1, 2, 3]),
            "T_image": energy_spectrum(np.stack(all_TI), [1, 2, 4, 8, 16]),
            "R_image": energy_spectrum(np.stack(all_RI), [1, 2, 4, 8, 16]),
        },
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["all_scene_shared"], indent=2))


if __name__ == "__main__":
    main()
