"""Oracle low-rank analysis of base correction T = Y - B and residual R = X - B.

Uses validation data (4 spp input, 32 spp N2N target) and the frozen A-120 base.
Reports pixel-color, patch-pattern, and view-map PCA energy for T and R.
"""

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

from dataset.dataset import N2NDataset  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402


SCENES = ["cornell-box", "kitchen", "living-room", "bathroom"]
CONFIG_NAMES = {
    "cornell-box": "cornell",
    "kitchen": "kitchen",
    "living-room": "living-room",
    "bathroom": "bathroom",
}


def load_config(scene: str):
    name = CONFIG_NAMES[scene]
    path = ROOT / f"configs/redesign_seed42/config_A_120_{name}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def energy_spectrum(X: np.ndarray, ks):
    X = X.astype(np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    # SVD on centered matrix; rows are samples.
    s = np.linalg.svd(X, compute_uv=False)
    e = s * s
    total = e.sum()
    if total <= 0:
        return {str(k): 0.0 for k in ks}, None
    cum = np.cumsum(e) / total
    out = {}
    for k in ks:
        out[str(k)] = float(cum[min(k, len(cum)) - 1])
    k90 = int(np.searchsorted(cum, 0.90) + 1)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    return out, {"k90": k90 if k90 <= len(cum) else None, "k95": k95 if k95 <= len(cum) else None, "rank": int(len(e))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", type=int, default=20)
    parser.add_argument("--patch", type=int, default=16)
    parser.add_argument("--patches-per-view", type=int, default=64)
    parser.add_argument("--out", type=Path, default=ROOT / "diagnostics/residual_lowrank_results.json")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_T_patch, all_R_patch = [], []
    all_T_color, all_R_color = [], []
    all_T_image, all_R_image = [], []
    per_scene = {}
    ys = xs = None

    for scene in SCENES:
        cfg = load_config(scene)
        ds = N2NDataset(cfg["data"]["val_dir"], cfg, mode="val")
        base = TinyDenoiser(features=cfg["model"]["features"], use_scene_bias=False).to(device)
        base.load_state_dict(
            torch.load(
                ROOT / f"output_n2n/redesign_seed42/A_120_{CONFIG_NAMES[scene]}/checkpoints/best_model.pth",
                map_location=device,
                weights_only=False,
            )["model_state_dict"]
        )
        base.eval()

        t_patch, r_patch = [], []
        t_color, r_color = [], []
        t_image, r_image = [], []

        n = min(args.views, len(ds))
        for idx in range(n):
            sample = ds[idx]
            x = sample["input"].unsqueeze(0).to(device)
            y = sample["target"].to(device)
            with torch.no_grad():
                _, _, B = base.extract_features(x)
                T = (y - B[0]).detach().cpu().numpy()
                R = (x[0] - B[0]).detach().cpu().numpy()

            _, H, W = T.shape
            if ys is None:
                ys = rng.integers(0, H, size=1024)
                xs = rng.integers(0, W, size=1024)
                # ensure same pixel positions across all views/scenes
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
                images.append(arr[:, ys, xs].reshape(-1))

        per_scene[scene] = {
            "T_patch": energy_spectrum(np.stack(t_patch), [1, 2, 4, 8, 16, 32]),
            "R_patch": energy_spectrum(np.stack(r_patch), [1, 2, 4, 8, 16, 32]),
            "T_color": energy_spectrum(np.concatenate(t_color, axis=0), [1, 2, 3]),
            "R_color": energy_spectrum(np.concatenate(r_color, axis=0), [1, 2, 3]),
            "T_image": energy_spectrum(np.stack(t_image), [1, 2, 4, 8, 16]),
            "R_image": energy_spectrum(np.stack(r_image), [1, 2, 4, 8, 16]),
            "T_abs_mean": float(np.mean([np.mean(np.abs(p)) for p in t_patch])),
            "R_abs_mean": float(np.mean([np.mean(np.abs(p)) for p in r_patch])),
        }
        all_T_patch.extend(t_patch)
        all_R_patch.extend(r_patch)
        all_T_color.append(np.concatenate(t_color, axis=0))
        all_R_color.append(np.concatenate(r_color, axis=0))
        all_T_image.extend(t_image)
        all_R_image.extend(r_image)
        print(f"{scene}: T_patch={per_scene[scene]['T_patch']}", flush=True)

    result = {
        "views_per_scene": min(args.views, 100),
        "patch": args.patch,
        "patches_per_view": args.patches_per_view,
        "per_scene": per_scene,
        "all_scene_shared": {
            "T_patch": energy_spectrum(np.stack(all_T_patch), [1, 2, 4, 8, 16, 32]),
            "R_patch": energy_spectrum(np.stack(all_R_patch), [1, 2, 4, 8, 16, 32]),
            "T_color": energy_spectrum(np.concatenate(all_T_color, axis=0), [1, 2, 3]),
            "R_color": energy_spectrum(np.concatenate(all_R_color, axis=0), [1, 2, 3]),
            "T_image": energy_spectrum(np.stack(all_T_image), [1, 2, 4, 8, 16]),
            "R_image": energy_spectrum(np.stack(all_R_image), [1, 2, 4, 8, 16]),
        },
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved", args.out)
    print(json.dumps(result["all_scene_shared"], indent=2))


if __name__ == "__main__":
    main()
