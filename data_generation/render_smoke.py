"""Render a small smoke test for the new data-generation pipeline.

This uses the unmodified camera of each downloaded Bitterli/Mitsuba 3 scene.
It is a pipeline validation, not the final multi-view dataset generator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from common import (
    load_scene,
    render_spp,
    split_aov_channels,
    tonemap_preview,
    write_json,
    write_rgb,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--spp", type=int, nargs="*", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    config_path = (here / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    smoke = cfg.get("smoke", {})
    scenes = args.scenes or smoke.get("scenes", [])
    resolution = args.resolution or smoke.get("resolution", cfg.get("resolution", 512))
    spps = args.spp or smoke.get("spps", [4, 32, 4096])
    seeds = smoke.get("seeds", {4: 1000, 32: 2000, 4096: 3000})
    if args.out:
        out_path = Path(args.out)
        out_root = out_path if out_path.is_absolute() else (here / out_path)
    else:
        out_root = here / smoke.get("output_dir", "smoke")
    out_root.mkdir(parents=True, exist_ok=True)

    aovs = cfg.get("aovs", "albedo:albedo,normals:sh_normal,depth:depth")

    for scene_name in scenes:
        scene_info = cfg["scenes"][scene_name]
        scene_xml = (here / scene_info["xml"]).resolve()
        print(f"\n=== {scene_name} ===")
        print("xml:", scene_xml)
        scene = load_scene(scene_xml, aovs, resolution, resolution)

        view_dir = out_root / scene_name / "view_0000"
        view_dir.mkdir(parents=True, exist_ok=True)

        manifest = {
            "scene": scene_name,
            "scene_xml": str(scene_xml),
            "license": scene_info.get("license"),
            "resolution": resolution,
            "variant": "cuda_ad_rgb",
            "camera": "scene default sensor",
            "seed": {str(k): int(v) for k, v in seeds.items()},
            "spp": {"input": 4, "target": 32, "ground_truth": 4096},
            "aovs": aovs,
            "channels": {
                "beauty": "0:3",
                "albedo": "3:6",
                "normal": "6:9",
                "depth": "9",
            },
            "timings_sec": {},
            "files": [],
        }

        result = {}
        for spp in spps:
            seed = int(seeds[str(spp)] if str(spp) in seeds else seeds.get(spp, 1000 + spp))
            print(f"rendering {spp} spp ...")
            arr, elapsed = render_spp(scene, int(spp), seed)
            result[int(spp)] = arr
            manifest["timings_sec"][str(spp)] = round(float(elapsed), 3)
            print(f"  {spp} spp: {arr.shape} in {elapsed:.2f} s")

        # The AOV integrator's channel order is:
        # beauty RGB, albedo RGB, shading normal XYZ, depth.
        channels_4 = split_aov_channels(result[4])

        files = {
            "view_0000_sample_0.exr": channels_4["beauty"],       # 4 spp input
            "view_0000_sample_1.exr": split_aov_channels(result[32])["beauty"],  # 32 spp target
            "ground_truth.exr": split_aov_channels(result[4096])["beauty"],
            "albedo.exr": channels_4["albedo"],
            "normal.exr": channels_4["normal"],
            "depth.exr": channels_4["depth"],
        }
        for name, arr in files.items():
            path = view_dir / name
            write_rgb(path, arr)
            manifest["files"].append(name)

        # Save previews for quick visual inspection.
        for name, arr in {
            "view_0000_sample_0_preview.png": files["view_0000_sample_0.exr"],
            "view_0000_sample_1_preview.png": files["view_0000_sample_1.exr"],
            "ground_truth_preview.png": files["ground_truth.exr"],
        }.items():
            preview = tonemap_preview(arr)
            Image.fromarray(preview).save(view_dir / name)

        albedo_preview = tonemap_preview(files["albedo.exr"])
        Image.fromarray(albedo_preview).save(view_dir / "albedo_preview.png")

        normal = np.clip(files["normal.exr"] * 0.5 + 0.5, 0, 1)
        Image.fromarray((normal * 255.0 + 0.5).astype(np.uint8)).save(
            view_dir / "normal_preview.png"
        )

        depth = np.clip(files["depth.exr"][..., 0], 0, None)
        dmax = float(depth.max()) if depth.size else 1.0
        if dmax > 0:
            depth = depth / dmax
        depth_rgb = np.repeat(depth[..., None], 3, axis=-1)
        Image.fromarray((depth_rgb * 255.0 + 0.5).astype(np.uint8)).save(
            view_dir / "depth_preview.png"
        )

        manifest["files"].extend(
            [
                "albedo_preview.png",
                "normal_preview.png",
                "depth_preview.png",
            ]
        )

        write_json(view_dir / "manifest.json", manifest)
        print("wrote:", view_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
