"""Train the four leave-one-scene-out folds.

Each fold trains a shared A-120 base on three scenes, then the delta-only L1
refiner on those same three scenes.  The held-out scene is excluded from both
the train and validation directories by the config's ``exclude_scenes`` entry.

Examples:
    python configs/loso/run_loso.py
    python configs/loso/run_loso.py --folds cornell-box kitchen --workers 2
    python configs/loso/run_loso.py --skip-base --folds cornell-box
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


def paths_for(fold: str):
    config = CONFIG_DIR / f"config_LOSO_A_120_exclude_{fold}.yaml"
    base_out = ROOT / "output_n2n" / "loso" / f"A_120_exclude_{fold}"
    delta_out = ROOT / "output_n2n" / "loso" / f"delta_L1_exclude_{fold}"
    base_ckpt = base_out / "checkpoints" / "best_model.pth"
    return config, base_out, delta_out, base_ckpt


def run_fold(fold: str, skip_base: bool, skip_delta: bool, delta_epochs: int, seed: int) -> int:
    config, base_out, delta_out, base_ckpt = paths_for(fold)
    if not config.exists():
        print(f"missing config: {config}", flush=True)
        return 2

    failed = 0
    if not skip_base:
        base_out.mkdir(parents=True, exist_ok=True)
        print(f"===== LOSO base {fold}: start =====", flush=True)
        with (base_out / "train.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "train.py"), "--config", str(config)],
                cwd=str(ROOT),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print(f"===== LOSO base {fold}: exit={proc.returncode} =====", flush=True)
        failed = failed or proc.returncode
        if proc.returncode != 0:
            return failed

    if not skip_delta:
        if not base_ckpt.exists():
            print(f"missing base checkpoint: {base_ckpt}", flush=True)
            return 3
        delta_out.mkdir(parents=True, exist_ok=True)
        print(f"===== LOSO delta {fold}: start =====", flush=True)
        with (delta_out / "train.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train_refinement.py"),
                    "--config",
                    str(config),
                    "--base",
                    str(base_ckpt),
                    "--out",
                    str(delta_out),
                    "--epochs",
                    str(delta_epochs),
                    "--seed",
                    str(seed),
                ],
                cwd=str(ROOT),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print(f"===== LOSO delta {fold}: exit={proc.returncode} =====", flush=True)
        failed = failed or proc.returncode

    return failed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--skip-delta", action="store_true")
    parser.add_argument("--delta-epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    folds = [f for f in args.folds if f]
    unknown = sorted(set(folds) - set(FOLDS))
    if unknown:
        parser.error(f"unknown folds: {unknown}")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    failed = 0
    if args.workers == 1:
        for fold in folds:
            failed = failed or run_fold(
                fold, args.skip_base, args.skip_delta, args.delta_epochs, args.seed
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    run_fold,
                    fold,
                    args.skip_base,
                    args.skip_delta,
                    args.delta_epochs,
                    args.seed,
                )
                for fold in folds
            ]
            for future in as_completed(futures):
                failed = failed or future.result()
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
