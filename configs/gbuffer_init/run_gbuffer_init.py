"""Train G-buffer models initialized from RGB-only A-120 (AOV channels zero).

This is a stronger upper-bound attempt: the model starts at the A-120
solution and can only benefit from the extra AOV channels.  It is still a
separate model, not the main RGB-only method.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GBUFFER_DIR = ROOT / "configs" / "gbuffer"
OUT_DIR = ROOT / "configs" / "gbuffer_init"
RUN_ROOT = ROOT / "output_n2n" / "gbuffer_init"
SCENES = {
    "cornell-box": "cornell",
    "kitchen": "kitchen",
    "living-room": "living-room",
    "bathroom": "bathroom",
}
A120_ROOT = ROOT / "output_n2n" / "redesign_seed42"


def config_path(suffix: str) -> Path:
    return OUT_DIR / f"config_gbuffer_init_{suffix}.yaml"


def make_configs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scene, suffix in SCENES.items():
        source = GBUFFER_DIR / f"config_gbuffer_{suffix}.yaml"
        with source.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        run = RUN_ROOT / f"A_120_gbuffer_init_{suffix}"
        cfg["output"] = dict(cfg["output"])
        cfg["output"]["checkpoint_dir"] = str(run / "checkpoints")
        cfg["output"]["log_dir"] = str(run / "logs")
        cfg["output"]["vis_dir"] = str(run / "visualizations")
        with config_path(suffix).open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"wrote {config_path(suffix)}", flush=True)


def run_one(scene: str, suffix: str) -> int:
    cfg = config_path(suffix)
    out = RUN_ROOT / f"A_120_gbuffer_init_{suffix}"
    ckpt = out / "checkpoints" / "best_model.pth"
    init = A120_ROOT / f"A_120_{suffix}" / "checkpoints" / "best_model.pth"
    if not init.exists():
        print(f"missing A-120 init checkpoint: {init}", flush=True)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    print(f"===== G-buffer-init {scene}: train start =====", flush=True)
    with (out / "train.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "train.py"),
                "--config",
                str(cfg),
                "--init-model",
                str(init),
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"===== G-buffer-init {scene}: train exit={proc.returncode} =====", flush=True)
    if proc.returncode != 0:
        return proc.returncode
    if not ckpt.exists():
        print(f"missing checkpoint: {ckpt}", flush=True)
        return 3

    print(f"===== G-buffer-init {scene}: eval start =====", flush=True)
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
    print(f"===== G-buffer-init {scene}: eval exit={proc.returncode} =====", flush=True)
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
