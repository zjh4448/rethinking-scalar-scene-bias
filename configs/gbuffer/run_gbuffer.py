"""Train/evaluate the G-buffer upper-bound model on four scenes.

The model is a separate TinyDenoiser with 10 input channels:
log-RGB (3), albedo (3), normal (3), and inverse depth (1).
It is an upper bound only; the main method remains RGB-only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SEED42_DIR = ROOT / "configs" / "redesign_seed42"
OUT_DIR = ROOT / "configs" / "gbuffer"
RUN_ROOT = ROOT / "output_n2n" / "gbuffer"
SCENES = {
    "cornell-box": "cornell",
    "kitchen": "kitchen",
    "living-room": "living-room",
    "bathroom": "bathroom",
}


def config_path(suffix: str) -> Path:
    return OUT_DIR / f"config_gbuffer_{suffix}.yaml"


def make_configs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scene, suffix in SCENES.items():
        source = SEED42_DIR / f"config_A_120_{suffix}.yaml"
        with source.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["data"] = dict(cfg["data"])
        cfg["data"]["use_gbuffer"] = True
        cfg["model"] = dict(cfg["model"])
        cfg["model"]["in_ch"] = 10
        cfg["output"] = dict(cfg["output"])
        run = RUN_ROOT / f"A_120_gbuffer_{suffix}"
        cfg["output"]["checkpoint_dir"] = str(run / "checkpoints")
        cfg["output"]["log_dir"] = str(run / "logs")
        cfg["output"]["vis_dir"] = str(run / "visualizations")
        with config_path(suffix).open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"wrote {config_path(suffix)}", flush=True)


def run_one(scene: str, suffix: str) -> int:
    cfg = config_path(suffix)
    out = RUN_ROOT / f"A_120_gbuffer_{suffix}"
    ckpt = out / "checkpoints" / "best_model.pth"
    out.mkdir(parents=True, exist_ok=True)

    print(f"===== G-buffer {scene}: train start =====", flush=True)
    with (out / "train.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "train.py"), "--config", str(cfg)],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"===== G-buffer {scene}: train exit={proc.returncode} =====", flush=True)
    if proc.returncode != 0:
        return proc.returncode
    if not ckpt.exists():
        print(f"missing checkpoint: {ckpt}", flush=True)
        return 3

    print(f"===== G-buffer {scene}: eval start =====", flush=True)
    with (out / "eval.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval_gbuffer.py"),
                "--config",
                str(cfg),
                "--checkpoint",
                str(ckpt),
                "--scene",
                scene,
                "--out",
                str(out / "eval"),
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"===== G-buffer {scene}: eval exit={proc.returncode} =====", flush=True)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    make_configs()
    jobs = [(scene, suffix) for scene, suffix in SCENES.items()]
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, scene, suffix) for scene, suffix in jobs]
        for future in as_completed(futures):
            failed = failed or future.result()
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
