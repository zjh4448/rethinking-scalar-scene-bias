"""Evaluate every LOSO fold on every original test scene (development split).

This builds a 4x4 matrix: each fold is evaluated on its held-out scene and on
the three scenes seen during training.  It uses `dataset/test` only, never the
reserved `dataset_final_v2` split.  The matrix is for LOSO failure analysis and
must not be used as the paper's final-test numbers.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parent
FOLDS = ("cornell-box", "kitchen", "living-room", "bathroom")
SCENES = FOLDS


def run_one(fold: str, scene: str) -> int:
    config = CONFIG_DIR / f"config_LOSO_A_120_exclude_{fold}.yaml"
    base = ROOT / "output_n2n" / "loso" / f"A_120_exclude_{fold}" / "checkpoints" / "best_model.pth"
    refiner = ROOT / "output_n2n" / "loso" / f"delta_L1_exclude_{fold}" / "refiner.pth"
    out = ROOT / "output_n2n" / "loso" / "eval_matrix" / fold / scene
    out.mkdir(parents=True, exist_ok=True)
    print(f"eval fold={fold} scene={scene}", flush=True)
    with (out / "eval.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval_refinement.py"),
                "--config",
                str(config),
                "--base",
                str(base),
                "--refiner",
                str(refiner),
                "--scene",
                scene,
                "--out",
                str(out),
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"exit fold={fold} scene={scene}: {proc.returncode}", flush=True)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    failed = 0
    pairs = [(fold, scene) for fold in FOLDS for scene in SCENES]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, fold, scene) for fold, scene in pairs]
        for future in as_completed(futures):
            failed = failed or future.result()
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
