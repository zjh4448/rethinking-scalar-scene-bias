"""Validate the generated multi-view dataset.

Checks file existence, split counts, manifest entries, EXR headers (resolution
and channel names), and obvious train/val/test camera duplicates.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mitsuba as mi
import numpy as np
import OpenEXR
import yaml

BEAUTY_CHANNELS = {"R", "G", "B"}
SINGLE_CHANNEL = {"Y"}


def read_header(path: Path):
    f = OpenEXR.InputFile(str(path))
    header = f.header()
    dw = header["dataWindow"]
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    channels = set(header["channels"].keys())
    return width, height, channels


def check_exr(path: Path, resolution: int, expected_channels, errors):
    if not path.exists():
        errors.append(f"missing: {path}")
        return
    if path.stat().st_size == 0:
        errors.append(f"empty: {path}")
        return
    try:
        w, h, ch = read_header(path)
    except Exception as e:
        errors.append(f"cannot read EXR {path}: {e}")
        return
    if (w, h) != (resolution, resolution):
        errors.append(f"wrong size {w}x{h}: {path}")
    if ch != expected_channels:
        errors.append(f"wrong channels {sorted(ch)}: {path}")


def check_brightness(path: Path, threshold: float, errors):
    if not path.exists():
        return
    try:
        arr = np.array(mi.Bitmap(str(path)), copy=False)
        mean = float(arr.mean())
    except Exception as e:
        errors.append(f"cannot decode {path}: {e}")
        return
    if not np.isfinite(mean) or mean < threshold:
        errors.append(f"near-black image (mean={mean:.3g}): {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--check-brightness",
        action="store_true",
        help="Decode every train/val target and test ground truth and reject near-black views.",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="splits to validate; default is train val test",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = here / config_path
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["dataset"]
    splits = args.splits or ["train", "val", "test"]
    root = Path(data_cfg["output_dir"])
    if not root.is_absolute():
        root = (here / root).resolve()
    resolution = int(data_cfg["resolution"])
    test_spps = [int(s) for s in data_cfg["test_spps"]]
    scenes = data_cfg["scenes"]
    counts = data_cfg["splits"]

    errors = []
    summary = []
    split_camera_sigs = defaultdict(dict)
    split_light_sigs = defaultdict(dict)
    if args.check_brightness:
        mi.set_variant("cuda_ad_rgb")
    brightness_min = float(
        data_cfg["camera"].get("brightness_min_mean", 0.002)
    )

    for scene in scenes:
        for split in splits:
            scene_dir = root / split / scene
            manifest_path = scene_dir / "manifest.json"
            if not manifest_path.exists():
                errors.append(f"missing manifest: {manifest_path}")
                continue

            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)

            expected_count = int(counts[split])
            if len(manifest.get("views", [])) != expected_count:
                errors.append(
                    f"{manifest_path}: expected {expected_count} views, "
                    f"got {len(manifest.get('views', []))}"
                )

            for view_info in manifest.get("views", []):
                i = int(view_info["view"])
                cam = view_info["camera"]
                sig = (
                    round(float(cam["origin"][0]), 6),
                    round(float(cam["origin"][1]), 6),
                    round(float(cam["origin"][2]), 6),
                    round(float(cam["target"][0]), 6),
                    round(float(cam["target"][1]), 6),
                    round(float(cam["target"][2]), 6),
                )
                if sig in split_camera_sigs[scene]:
                    errors.append(
                        f"{scene}: duplicate camera signature across "
                        f"{split_camera_sigs[scene][sig]} and {split}"
                    )
                else:
                    split_camera_sigs[scene][sig] = split

                light = view_info["light"]
                light_sig = (
                    round(float(light["global_scale"]), 6),
                    tuple(
                        round(float(x), 6)
                        for x in light["per_emitter_scales"]
                    ),
                    tuple(round(float(x), 6) for x in light["color"]),
                )
                if light_sig in split_light_sigs[scene]:
                    errors.append(
                        f"{scene}: duplicate light signature across "
                        f"{split_light_sigs[scene][light_sig]} and {split}"
                    )
                else:
                    split_light_sigs[scene][light_sig] = split

                if split in ("train", "val"):
                    prefix = scene_dir / f"view_{i:04d}"
                    for suffix, expected_ch in [
                        ("_sample_0.exr", BEAUTY_CHANNELS),
                        ("_sample_1.exr", BEAUTY_CHANNELS),
                        ("_albedo.exr", BEAUTY_CHANNELS),
                        ("_normal.exr", BEAUTY_CHANNELS),
                        ("_depth.exr", SINGLE_CHANNEL),
                    ]:
                        check_exr(
                            scene_dir / f"{prefix.name}{suffix}",
                            resolution,
                            expected_ch,
                            errors,
                        )
                    if args.check_brightness:
                        check_brightness(
                            scene_dir / f"{prefix.name}_sample_1.exr",
                            brightness_min,
                            errors,
                        )
                else:
                    view_dir = scene_dir / f"view_{i:04d}"
                    for s in test_spps:
                        check_exr(
                            view_dir / f"spp_{s:03d}.exr",
                            resolution,
                            BEAUTY_CHANNELS,
                            errors,
                        )
                    for name, expected_ch in [
                        ("ground_truth.exr", BEAUTY_CHANNELS),
                        ("albedo.exr", BEAUTY_CHANNELS),
                        ("normal.exr", BEAUTY_CHANNELS),
                        ("depth.exr", SINGLE_CHANNEL),
                    ]:
                        check_exr(
                            view_dir / name,
                            resolution,
                            expected_ch,
                            errors,
                        )
                    if args.check_brightness:
                        check_brightness(
                            view_dir / "ground_truth.exr",
                            brightness_min,
                            errors,
                        )

            summary.append((scene, split, len(manifest.get("views", []))))

    print("=== dataset summary ===")
    for scene, split, n in summary:
        print(f"{scene:14s} {split:5s} views={n}")
    print(f"\nchecked {len(summary)} scene/split manifests")
    print(f"errors: {len(errors)}")
    if errors:
        for e in errors[:50]:
            print("  ERROR:", e)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more")
        return 1
    print("dataset validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
