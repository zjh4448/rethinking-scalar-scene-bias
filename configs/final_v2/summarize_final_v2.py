"""Summarize the single final v2 evaluation outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output_n2n" / "final_eval_v2"
SCENES = {
    "cornell-box": "cornell",
    "kitchen": "kitchen",
    "living-room": "living-room",
    "bathroom": "bathroom",
}
KEYS = ("pir_psnr", "psnr_fixed", "ssim", "flip")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean_rows(rows, field):
    vals = np.asarray([r[field] for r in rows], dtype=float).mean(0)
    return dict(zip(KEYS, [float(v) for v in vals]))


def main():
    result = {"data_root": str(ROOT / "dataset_final_v2" / "test"), "scenes": {}, "loso": {}, "external": {}, "gbuffer": {}, "scenebias": {}}

    # Seed 42 full sweep.
    seed42 = {}
    for scene in SCENES:
        s = load(OUT / "main" / "seed42" / "spp_sweep" / scene / "summary.json")
        seed42[scene] = {}
        for g in s["groups"]:
            seed42[scene][str(g["spp"])] = {
                "raw": g["raw"], "base": g["base"], "refined": g["refined"],
                "delta_psnr_vs_base": g["delta_psnr_vs_base"],
                "delta_flip_vs_base": g["delta_flip_vs_base"],
            }
    result["seed42_sweep"] = seed42

    # Three-seed 4 spp.
    all_seed = {}
    for scene in SCENES:
        per_seed = []
        for seed in (42, 43, 44):
            if seed == 42:
                g = next(x for x in load(OUT / "main" / "seed42" / "spp_sweep" / scene / "summary.json")["groups"] if x["spp"] == 4)
            else:
                g = next(x for x in load(OUT / "main" / f"seed{seed}" / "4spp" / scene / "summary.json")["groups"] if x["spp"] == 4)
            per_seed.append({"seed": seed, "base": g["base"], "refined": g["refined"]})
        summary = {}
        for side in ("base", "refined"):
            summary[side] = {}
            for key in KEYS:
                vals = [p[side][key] for p in per_seed]
                summary[side][key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
        sim = [p["refined"]["pir_psnr"] - p["base"]["pir_psnr"] for p in per_seed]
        summary["delta_psnr_vs_base"] = {"mean": float(np.mean(sim)), "std": float(np.std(sim, ddof=1))}
        all_seed[scene] = {"per_seed": per_seed, "summary": summary}
    result["main_3seed_4spp"] = all_seed
    # Overall per-seed scene means.
    overall = []
    for seed in (42, 43, 44):
        b = np.mean([np.mean([p["base"]["pir_psnr"] for p in all_seed[s]["per_seed"] if p["seed"] == seed]) for s in SCENES])
        r = np.mean([np.mean([p["refined"]["pir_psnr"] for p in all_seed[s]["per_seed"] if p["seed"] == seed]) for s in SCENES])
        overall.append({"seed": seed, "base_psnr": float(b), "refined_psnr": float(r)})
    result["main_3seed_overall"] = overall

    # LOSO held-out.
    for fold in SCENES:
        rows = load(OUT / "loso" / fold / "metrics.json")
        result["loso"][fold] = {
            "base": mean_rows(rows, "base"),
            "refined": mean_rows(rows, "refined"),
        }
        result["loso"][fold]["delta_psnr_vs_base"] = float(result["loso"][fold]["refined"]["pir_psnr"] - result["loso"][fold]["base"]["pir_psnr"])

    # External baselines.
    ext = load(OUT / "external_baselines_4spp" / "summary.json")
    for g in ext["groups"]:
        result["external"][g["scene"]] = g["methods"]
    result["external_mean"] = ext.get("mean_over_scenes", [])

    # G-buffer init.
    for suffix in SCENES.values():
        s = load(OUT / "gbuffer_init" / suffix / "summary.json")
        result["gbuffer"][suffix] = {"raw": s["raw"], "gbuffer": s["gbuffer"]}

    # SceneBias.
    for suffix in SCENES.values():
        rows = load(OUT / "scenebias" / suffix / "metrics.json")
        result["scenebias"][suffix] = {
            "base": mean_rows(rows, "base"),
            "scenebias": mean_rows(rows, "scenebias"),
        }

    (OUT / "FINAL_V2_SUMMARY.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["main_3seed_overall"], indent=2))
    print("saved", OUT / "FINAL_V2_SUMMARY.json")


if __name__ == "__main__":
    main()
