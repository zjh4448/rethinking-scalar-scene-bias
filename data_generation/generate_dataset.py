"""Generate the full multi-view, randomized-camera/light dataset.

This generator uses the original Bitterli scene cameras as a reference and
samples small camera perturbations plus randomized light intensities.  It is
written from scratch and does not use the old ai_py.zip code.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import mitsuba as mi
import numpy as np
import yaml

from common import (
    load_scene,
    render_spp,
    split_aov_channels,
    write_json,
    write_rgb,
)

TRAIN_INPUT_SPP = 4
TRAIN_TARGET_SPP = 32
GT_SPP = 4096


def _arr3(value):
    return np.asarray(value, dtype=np.float64).reshape(3)


def build_scene_state(scene):
    """Capture camera/light base state and scene bounds."""
    params = mi.traverse(scene)
    camera_key = next(
        k for k in params.keys() if k.endswith(".to_world") and "Camera" in k
    )
    matrix = np.asarray(params[camera_key].matrix, dtype=np.float64)
    origin = np.asarray(matrix[:3, 3], dtype=np.float64).reshape(3).copy()
    right = np.asarray(matrix[:3, 0], dtype=np.float64).reshape(3).copy()
    up = np.asarray(matrix[:3, 1], dtype=np.float64).reshape(3).copy()
    forward = np.asarray(matrix[:3, 2], dtype=np.float64).reshape(3).copy()

    bbox = scene.bbox()
    mn = _arr3(bbox.min)
    mx = _arr3(bbox.max)
    center = (mn + mx) * 0.5
    diag = float(np.linalg.norm(mx - mn))

    # Target is the point on the original viewing ray closest to the bbox center.
    target0 = origin + forward * float(np.dot(center - origin, forward))

    fov_key = None
    for k in params.keys():
        if k.endswith(".x_fov") and "Camera" in k:
            fov_key = k
            break
    base_fov = float(params[fov_key][0]) if fov_key is not None else None

    light_base = {}
    light_keys = []
    for k in sorted(params.keys()):
        if k.endswith(".emitter.radiance.value"):
            light_keys.append(k)
            base_arr = np.asarray(params[k], dtype=np.float64).reshape(-1)
            light_base[k] = tuple(float(x) for x in base_arr[:3])
        elif k.endswith(".scale") and "Emitter" in k:
            light_keys.append(k)
            light_base[k] = float(np.asarray(params[k], dtype=np.float64).reshape(-1)[0])

    if not light_keys:
        raise RuntimeError("No light parameters found in scene")

    return {
        "params": params,
        "camera_key": camera_key,
        "fov_key": fov_key,
        "base_fov": base_fov,
        "origin": origin,
        "target0": target0,
        "right": right,
        "up": up,
        "forward": forward,
        "center": center,
        "diag": diag,
        "light_keys": light_keys,
        "light_base": light_base,
    }


def apply_view(state, rng, cfg):
    """Sample one camera pose + light configuration and apply it to the scene."""
    origin = state["origin"]
    target0 = state["target0"]
    right = state["right"]
    up = state["up"]
    forward = state["forward"]
    diag = state["diag"]

    cam_cfg = cfg["camera"]
    pos_j = cam_cfg["position_jitter_fraction"] * diag
    tgt_j = cam_cfg["target_jitter_fraction"] * diag
    fov_j = cam_cfg["fov_jitter_fraction"]

    pos = (
        origin
        + right * rng.uniform(-pos_j, pos_j)
        + up * rng.uniform(-pos_j, pos_j)
        + forward * rng.uniform(0.0, pos_j)
    )
    target = (
        target0
        + right * rng.uniform(-tgt_j, tgt_j)
        + up * rng.uniform(-tgt_j, tgt_j)
    )
    # A small roll avoids a perfectly fixed camera-up direction.
    roll = rng.uniform(-0.05, 0.05)
    up_new = up + right * roll

    new_transform = mi.ScalarTransform4f.look_at(
        origin=pos.tolist(),
        target=target.tolist(),
        up=up_new.tolist(),
    )

    params = state["params"]
    params[state["camera_key"]] = new_transform

    fov_factor = 1.0
    if state["fov_key"] is not None:
        fov_factor = 1.0 + rng.uniform(-fov_j, fov_j)
        params[state["fov_key"]] = state["base_fov"] * fov_factor

    light_cfg = cfg["light"]
    global_scale = rng.uniform(*light_cfg["global_intensity"])
    per_emitter_scales = [
        rng.uniform(*light_cfg["per_emitter_intensity"])
        for _ in state["light_keys"]
    ]
    color = [rng.uniform(*light_cfg["color_temperature"]) for _ in range(3)]
    color3 = mi.Color3f(*color)

    for idx, key in enumerate(state["light_keys"]):
        base = state["light_base"][key]
        factor = global_scale * per_emitter_scales[idx]
        if key.endswith(".emitter.radiance.value"):
            # Reconstruct from the stored base values; do not hold references to
            # the live scene parameters, otherwise repeated views would compound
            # the light scale.
            base_color = mi.Color3f(*base)
            params[key] = base_color * factor * color3
        else:
            params[key] = float(base) * global_scale

    params.update()

    return {
        "camera": {
            "origin": pos.tolist(),
            "target": target.tolist(),
            "up": up_new.tolist(),
            "fov_factor": fov_factor,
            "base_origin": origin.tolist(),
            "base_target": target0.tolist(),
        },
        "light": {
            "global_scale": global_scale,
            "per_emitter_scales": per_emitter_scales,
            "color": color,
            "keys": state["light_keys"],
        },
    }


def render_and_save(scene, spp, seed):
    arr, elapsed = render_spp(scene, spp, seed)
    channels = split_aov_channels(arr)
    return channels, elapsed


def train_files_exist(prefix: Path):
    return all(
        (prefix.parent / f"{prefix.name}{suffix}").exists()
        for suffix in (
            "_sample_0.exr",
            "_sample_1.exr",
            "_albedo.exr",
            "_normal.exr",
            "_depth.exr",
        )
    )


def test_files_exist(view_dir: Path, test_spps):
    names = [f"spp_{s:03d}.exr" for s in test_spps] + [
        "ground_truth.exr",
        "albedo.exr",
        "normal.exr",
        "depth.exr",
    ]
    return all((view_dir / n).exists() for n in names)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--splits", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--test-spps", type=int, nargs="*", default=None)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = here / config_path
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["dataset"]
    scenes = args.scenes or data_cfg["scenes"]
    splits = args.splits or ["train", "val", "test"]
    resolution = args.resolution or data_cfg["resolution"]
    test_spps = args.test_spps or data_cfg["test_spps"]
    out_root = Path(data_cfg["output_dir"])
    if not out_root.is_absolute():
        out_root = (here / out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    aovs = cfg.get("aovs", "albedo:albedo,normals:sh_normal,depth:depth")

    for scene_name in scenes:
        scene_info = cfg["scenes"][scene_name]
        scene_xml = (here / scene_info["xml"]).resolve()
        print(f"\n=== scene: {scene_name} ===")
        scene = load_scene(scene_xml, aovs, resolution, resolution)
        state = build_scene_state(scene)

        for split in splits:
            n_views = int(data_cfg["splits"][split])
            if args.limit is not None:
                n_views = min(n_views, args.limit)

            split_seed = int(data_cfg["seeds"][scene_name][split])
            split_dir = out_root / split / scene_name
            split_dir.mkdir(parents=True, exist_ok=True)
            manifest_views = []
            print(f"\n-- {scene_name} / {split}: {n_views} views --")

            max_attempts = int(data_cfg["camera"].get("max_attempts", 20))
            min_mean = float(data_cfg["camera"].get("brightness_min_mean", 0.002))

            for i in range(n_views):
                rng = random.Random(split_seed + i * 1009)
                base_seed = split_seed + i * 100000

                if split in ("train", "val"):
                    prefix = split_dir / f"view_{i:04d}"
                    if train_files_exist(prefix) and not args.overwrite:
                        view_info = apply_view(state, rng, data_cfg)
                        manifest_views.append(
                            {
                                "view": i,
                                "seeds": {
                                    "input_4spp": base_seed + 1,
                                    "target_32spp": base_seed + 2,
                                },
                                **view_info,
                            }
                        )
                        continue

                    # Reject camera poses that end up inside geometry.  A pose in
                    # a wall produces an almost black linear image.
                    for attempt in range(max_attempts):
                        view_info = apply_view(state, rng, data_cfg)
                        ch4, t4 = render_and_save(
                            scene, TRAIN_INPUT_SPP, base_seed + 1
                        )
                        mean4 = float(np.mean(ch4["beauty"]))
                        if np.isfinite(mean4) and mean4 >= min_mean:
                            break
                    else:
                        raise RuntimeError(
                            f"Could not find a non-black camera for "
                            f"{scene_name}/{split}/view_{i:04d}"
                        )

                    ch32, t32 = render_and_save(
                        scene, TRAIN_TARGET_SPP, base_seed + 2
                    )
                    write_rgb(prefix.parent / f"{prefix.name}_sample_0.exr", ch4["beauty"])
                    write_rgb(prefix.parent / f"{prefix.name}_sample_1.exr", ch32["beauty"])
                    write_rgb(prefix.parent / f"{prefix.name}_albedo.exr", ch4["albedo"])
                    write_rgb(prefix.parent / f"{prefix.name}_normal.exr", ch4["normal"])
                    write_rgb(prefix.parent / f"{prefix.name}_depth.exr", ch4["depth"])
                    manifest_views.append(
                        {
                            "view": i,
                            "attempts": attempt + 1,
                            "seeds": {
                                "input_4spp": base_seed + 1,
                                "target_32spp": base_seed + 2,
                            },
                            **view_info,
                        }
                    )
                    print(
                        f"  [{i + 1}/{n_views}] {prefix.name}: "
                        f"4spp={t4:.2f}s 32spp={t32:.2f}s attempts={attempt + 1}"
                    )
                else:
                    view_dir = split_dir / f"view_{i:04d}"
                    view_dir.mkdir(parents=True, exist_ok=True)
                    if test_files_exist(view_dir, test_spps) and not args.overwrite:
                        view_info = apply_view(state, rng, data_cfg)
                        manifest_views.append(
                            {
                                "view": i,
                                "seeds": {
                                    "test_inputs": base_seed + 1,
                                    "ground_truth": base_seed + 2,
                                },
                                **view_info,
                            }
                        )
                        continue

                    # Same input seed across sample counts gives nested test
                    # images; the ground truth uses an independent seed.
                    for attempt in range(max_attempts):
                        view_info = apply_view(state, rng, data_cfg)
                        ch4, t4 = render_and_save(scene, 4, base_seed + 1)
                        mean4 = float(np.mean(ch4["beauty"]))
                        if np.isfinite(mean4) and mean4 >= min_mean:
                            break
                    else:
                        raise RuntimeError(
                            f"Could not find a non-black camera for "
                            f"{scene_name}/{split}/view_{i:04d}"
                        )

                    if 4 in test_spps:
                        write_rgb(view_dir / "spp_004.exr", ch4["beauty"])
                    for s in test_spps:
                        if int(s) == 4:
                            continue
                        ch, _ = render_and_save(scene, int(s), base_seed + 1)
                        write_rgb(view_dir / f"spp_{int(s):03d}.exr", ch["beauty"])
                    gt, t_gt = render_and_save(scene, GT_SPP, base_seed + 2)
                    write_rgb(view_dir / "ground_truth.exr", gt["beauty"])
                    write_rgb(view_dir / "albedo.exr", ch4["albedo"])
                    write_rgb(view_dir / "normal.exr", ch4["normal"])
                    write_rgb(view_dir / "depth.exr", ch4["depth"])
                    manifest_views.append(
                        {
                            "view": i,
                            "attempts": attempt + 1,
                            "seeds": {
                                "test_inputs": base_seed + 1,
                                "ground_truth": base_seed + 2,
                            },
                            **view_info,
                        }
                    )
                    print(
                        f"  [{i + 1}/{n_views}] {view_dir.name}: "
                        f"{len(test_spps)} spp + 4096 GT ({t_gt:.2f}s GT) "
                        f"attempts={attempt + 1}"
                    )

            manifest = {
                "scene": scene_name,
                "split": split,
                "resolution": resolution,
                "spp": {
                    "input": TRAIN_INPUT_SPP,
                    "target": TRAIN_TARGET_SPP,
                    "ground_truth": GT_SPP,
                    "test": test_spps,
                },
                "views": manifest_views,
            }
            write_json(split_dir / "manifest.json", manifest)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
