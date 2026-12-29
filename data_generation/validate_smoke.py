"""Validate smoke-test EXR outputs and print basic channel statistics."""

from __future__ import annotations

import argparse
from pathlib import Path

import mitsuba as mi
import numpy as np

NAMES = [
    "view_0000_sample_0.exr",
    "view_0000_sample_1.exr",
    "ground_truth.exr",
    "albedo.exr",
    "normal.exr",
    "depth.exr",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-dir",
        default="smoke_512",
        help="Path to the smoke output root (default: data_generation/smoke_512)",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    smoke_root = Path(args.smoke_dir)
    if not smoke_root.is_absolute():
        smoke_root = here / smoke_root
    if not smoke_root.exists():
        raise FileNotFoundError(smoke_root)

    mi.set_variant("cuda_ad_rgb")
    scene_dirs = sorted(p for p in smoke_root.iterdir() if p.is_dir())
    for scene_dir in scene_dirs:
        view_dir = scene_dir / "view_0000"
        if not view_dir.exists():
            continue
        print(f"\n=== {scene_dir.name} ===")
        imgs = {}
        for name in NAMES:
            path = view_dir / name
            if not path.exists():
                raise FileNotFoundError(path)
            b = mi.Bitmap(str(path))
            imgs[name] = np.array(b, copy=False)
            arr = imgs[name]
            print(
                f"{name:26s} shape={arr.shape} "
                f"mean={float(arr.mean()):.5f} std={float(arr.std()):.5f}"
            )

        print(
            "  mean |4-32| =",
            float(np.mean(np.abs(imgs[NAMES[0]] - imgs[NAMES[1]]))),
        )
        print(
            "  mean |32-GT| =",
            float(np.mean(np.abs(imgs[NAMES[1]] - imgs[NAMES[2]]))),
        )
        print(
            "  mean |4-GT| =",
            float(np.mean(np.abs(imgs[NAMES[0]] - imgs[NAMES[2]]))),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
