"""Measure parameter counts, inference latency, peak GPU memory, and training time.

This script never reads dataset_final_v2 images.  Timing uses a development-split
512x512 4 spp view.  External-baseline timings are read from the already
recorded final-v2 report because those numbers are part of that single run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEV_VIEW = ROOT / "dataset" / "test" / "cornell-box" / "view_0000"
OUT = ROOT / "output_n2n" / "efficiency"


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_base(config, checkpoint, device):
    from models.unet import TinyDenoiser

    model = TinyDenoiser(
        features=config["model"].get("features", [32, 48, 64]),
        use_scene_bias=False,
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def load_refiner(checkpoint, device):
    from models.refinement import ResidualRefinement

    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    model = ResidualRefinement(use_gate=ck.get("use_gate", False)).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def load_scenebias(checkpoint, device):
    from models.scene_bias import SceneBias

    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    model = SceneBias(in_ch=32).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


def load_gbuffer(config, checkpoint, device):
    from models.unet import TinyDenoiser

    model = TinyDenoiser(
        in_ch=int(config["model"].get("in_ch", 10)),
        features=config["model"].get("features", [32, 48, 64]),
        use_scene_bias=False,
    ).to(device)
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def bench_cuda(fn, warmup=30, runs=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    arr = np.asarray(times, dtype=float)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "std_ms": float(arr.std(ddof=1)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "runs": runs,
    }


def bench_cpu(fn, warmup=5, runs=30):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=float)
    return {"mean_ms": float(arr.mean()), "median_ms": float(np.median(arr)), "std_ms": float(arr.std(ddof=1)), "runs": runs}


def peak_memory(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))


def log_duration_hours(path):
    st = path.stat()
    birth = getattr(st, "st_birthtime", st.st_ctime)
    return (st.st_mtime - birth) / 3600.0


def main():
    from dataset.utils import read_exr_gray, read_exr_rgb, to_log_domain

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    if device.type == "cuda":
        print("gpu", torch.cuda.get_device_name(0), flush=True)

    rgb = read_exr_rgb(str(DEV_VIEW / "spp_004.exr"))
    x = to_log_domain(torch.from_numpy(rgb).float().unsqueeze(0).to(device), 0.001)
    albedo = read_exr_rgb(str(DEV_VIEW / "albedo.exr"))
    normal = read_exr_rgb(str(DEV_VIEW / "normal.exr"))
    depth = read_exr_gray(str(DEV_VIEW / "depth.exr"))
    depth = 1.0 / (1.0 + depth)
    gb_extra = torch.from_numpy(np.concatenate([albedo, normal, depth], axis=0)).float().unsqueeze(0).to(device)
    gx = torch.cat([x, gb_extra], dim=1)

    cfg = load_config(ROOT / "configs" / "redesign_seed42" / "config_A_120_cornell.yaml")
    base_ckpt = ROOT / "output_n2n" / "redesign_seed42" / "A_120_cornell" / "checkpoints" / "best_model.pth"
    refiner_ckpt = ROOT / "output_n2n" / "redesign_seed42" / "delta_L1_cornell" / "refiner.pth"
    sb_ckpt = ROOT / "output_n2n" / "redesign_seed42" / "scenebias_A120_cornell" / "scenebias.pth"
    gb_cfg = load_config(ROOT / "configs" / "gbuffer_init" / "config_gbuffer_init_cornell.yaml")
    gb_ckpt = ROOT / "output_n2n" / "gbuffer_init" / "A_120_gbuffer_init_cornell" / "checkpoints" / "best_model.pth"

    result = {
        "protocol": {
            "input": "512x512, 4 spp, development split view",
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "training_time_note": "wall-clock from log file creation to last write; seeds 43/44 ran under four-worker parallel training",
        },
        "params": {},
        "inference": {},
        "peak_memory_mb": {},
        "training_time_hours": {},
        "external_baseline_timing": {},
    }

    base = load_base(cfg, base_ckpt, device)
    result["params"]["A_120_base"] = count_params(base)
    with torch.no_grad():
        result["inference"]["A_120_base"] = bench_cuda(lambda: base(x)) if device.type == "cuda" else bench_cpu(lambda: base(x))
        result["peak_memory_mb"]["A_120_base"] = peak_memory(lambda: base(x)) if device.type == "cuda" else None

    refiner = load_refiner(refiner_ckpt, device)
    result["params"]["delta_head"] = count_params(refiner)
    with torch.no_grad():
        e1, d1, B = base.extract_features(x)
        R = x - B
        result["inference"]["delta_head_only"] = bench_cuda(lambda: refiner(e1, d1, B, R)) if device.type == "cuda" else bench_cpu(lambda: refiner(e1, d1, B, R))
        if device.type == "cuda":
            result["peak_memory_mb"]["delta_head_only"] = peak_memory(lambda: refiner(e1, d1, B, R))

        def full():
            e1, d1, B = base.extract_features(x)
            R = x - B
            delta, gate = refiner(e1, d1, B, R)
            return B + delta

        result["inference"]["A_120_plus_delta"] = bench_cuda(full) if device.type == "cuda" else bench_cpu(full)
        if device.type == "cuda":
            result["peak_memory_mb"]["A_120_plus_delta"] = peak_memory(full)

    del full, e1, d1, B, R, refiner
    torch.cuda.empty_cache()

    sb, sb_ck = load_scenebias(sb_ckpt, device)
    result["params"]["SceneBias"] = count_params(sb)
    with torch.no_grad():
        def sb_full():
            e1, d1, B = base.extract_features(x)
            bias = sb(e1)
            w = torch.clamp(1.0 - bias * float(sb_ck.get("bias_scale", 1.0)), float(sb_ck.get("w_min", 0.0)), float(sb_ck.get("w_max", 1.5)))
            return x - w * (x - B)
        result["inference"]["A_120_plus_SceneBias"] = bench_cuda(sb_full) if device.type == "cuda" else bench_cpu(sb_full)
        if device.type == "cuda":
            result["peak_memory_mb"]["A_120_plus_SceneBias"] = peak_memory(sb_full)

    del sb_full, sb, base
    torch.cuda.empty_cache()

    gb = load_gbuffer(gb_cfg, gb_ckpt, device)
    result["params"]["G_buffer_model"] = count_params(gb)
    with torch.no_grad():
        result["inference"]["G_buffer_model"] = bench_cuda(lambda: gb(gx)) if device.type == "cuda" else bench_cpu(lambda: gb(gx))
        if device.type == "cuda":
            result["peak_memory_mb"]["G_buffer_model"] = peak_memory(lambda: gb(gx))

    # Training wall-clock from full seed-43/44 runs.
    for label, pattern in (
        ("A_120_120epochs", "A_120_*_seed*/train.log"),
        ("delta_30epochs", "delta_L1_*_seed*/train.log"),
    ):
        logs = sorted((ROOT / "output_n2n" / "seeds_43_44").glob(pattern))
        durations = []
        for p in logs:
            # Skip seed 42 or any accidental non-seed path.
            if not any(tag in p.as_posix() for tag in ("seed43", "seed44")):
                continue
            durations.append({"run": p.parent.name, "hours": log_duration_hours(p)})
        result["training_time_hours"][label] = durations

    gb_logs = sorted((ROOT / "output_n2n" / "gbuffer").glob("A_120_gbuffer_*/train.log"))
    result["training_time_hours"]["G_buffer_120epochs"] = [
        {"run": p.parent.name, "hours": log_duration_hours(p)} for p in gb_logs
    ]

    # External baseline timings already recorded in the final v2 run.
    ext = json.loads((ROOT / "output_n2n" / "final_eval_v2" / "external_baselines_4spp" / "summary.json").read_text(encoding="utf-8"))
    for method in ("bilateral", "oidn"):
        vals = [g["methods"][method]["mean_filter_ms"] for g in ext["groups"]]
        result["external_baseline_timing"][method] = {
            "mean_filter_ms": float(np.mean(vals)),
            "per_scene_ms": {g["scene"]: float(g["methods"][method]["mean_filter_ms"]) for g in ext["groups"]},
        }
    result["external_baseline_timing"]["oidn_setup_ms"] = float(ext["protocol"]["oidn"]["setup_ms"])
    result["external_baseline_timing"]["note"] = "recorded in the single final-v2 run; same 4 spp, 512x512 RGB-only inputs"

    (OUT / "efficiency_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("saved", OUT / "efficiency_results.json")


if __name__ == "__main__":
    main()
