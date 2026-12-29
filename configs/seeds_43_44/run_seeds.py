"""Train A-120 from scratch and delta heads for seeds 43 and 44.

For each scene and seed:
1. create a config from the seed-42 A-120 config (same training settings,
   different training seed and output directories);
2. train A-120 for 120 epochs from scratch (no resume);
3. train the delta-only L1 head for 30 epochs on the frozen base;
4. evaluate the base and delta on the development test split.

The final official numbers must come from a later single evaluation on
``dataset_final_v2/test``.  This runner only uses the development split.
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
OUT_DIR = ROOT / "configs" / "seeds_43_44"
RUN_ROOT = ROOT / "output_n2n" / "seeds_43_44"
SCENES = {
    "cornell-box": "cornell",
    "kitchen": "kitchen",
    "living-room": "living-room",
    "bathroom": "bathroom",
}
SEEDS = (43, 44)


def config_path(scene_suffix: str, seed: int) -> Path:
    return OUT_DIR / f"config_A_120_{scene_suffix}_seed{seed}.yaml"


def make_configs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scene, suffix in SCENES.items():
        source = SEED42_DIR / f"config_A_120_{suffix}.yaml"
        with source.open("r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f)
        for seed in SEEDS:
            cfg = dict(base_cfg)
            cfg["training"] = dict(base_cfg["training"])
            cfg["training"]["seed"] = seed
            run = RUN_ROOT / f"A_120_{suffix}_seed{seed}"
            cfg["output"] = dict(base_cfg["output"])
            cfg["output"]["checkpoint_dir"] = str(run / "checkpoints")
            cfg["output"]["log_dir"] = str(run / "logs")
            cfg["output"]["vis_dir"] = str(run / "visualizations")
            with config_path(suffix, seed).open("w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            print(f"wrote {config_path(suffix, seed)}", flush=True)


def run_job(scene: str, suffix: str, seed: int) -> int:
    cfg = config_path(suffix, seed)
    base_out = RUN_ROOT / f"A_120_{suffix}_seed{seed}"
    delta_out = RUN_ROOT / f"delta_L1_{suffix}_seed{seed}"
    base_ckpt = base_out / "checkpoints" / "best_model.pth"

    base_out.mkdir(parents=True, exist_ok=True)
    print(f"===== seed {seed} {scene}: base start =====", flush=True)
    with (base_out / "train.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "train.py"), "--config", str(cfg)],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"===== seed {seed} {scene}: base exit={proc.returncode} =====", flush=True)
    if proc.returncode != 0:
        return proc.returncode

    if not base_ckpt.exists():
        print(f"missing base checkpoint: {base_ckpt}", flush=True)
        return 3

    delta_out.mkdir(parents=True, exist_ok=True)
    print(f"===== seed {seed} {scene}: delta start =====", flush=True)
    with (delta_out / "train.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "train_refinement.py"),
                "--config",
                str(cfg),
                "--base",
                str(base_ckpt),
                "--out",
                str(delta_out),
                "--epochs",
                "30",
                "--seed",
                str(seed),
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"===== seed {seed} {scene}: delta exit={proc.returncode} =====", flush=True)
    if proc.returncode != 0:
        return proc.returncode

    eval_out = delta_out / "eval"
    print(f"===== seed {seed} {scene}: eval start =====", flush=True)
    with (delta_out / "eval.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval_refinement.py"),
                "--config",
                str(cfg),
                "--base",
                str(base_ckpt),
                "--refiner",
                str(delta_out / "refiner.pth"),
                "--scene",
                scene,
                "--out",
                str(eval_out),
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"===== seed {seed} {scene}: eval exit={proc.returncode} =====", flush=True)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    make_configs()
    jobs = [(scene, suffix, seed) for scene, suffix in SCENES.items() for seed in SEEDS]
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_job, scene, suffix, seed) for scene, suffix, seed in jobs]
        for future in as_completed(futures):
            failed = failed or future.result()
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
