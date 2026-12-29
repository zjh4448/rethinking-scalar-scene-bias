"""Train and evaluate length-matched SceneBias heads on A-120 bases.

Cornell R1 already exists at
``output_n2n/redesign_seed42/scenebias_A120_cornell``.  This runner fills in
Kitchen, Living Room, and Bathroom with the same frozen A-120 base, the same
30-epoch head budget, and the fixed SceneBias parameterization
(w in [0, 1.5], pure L1).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parent
SCENES = ("kitchen", "living-room", "bathroom")


def run_one(scene: str) -> int:
    config = CONFIG_DIR / f"config_A_120_{scene}.yaml"
    base = ROOT / "output_n2n" / "redesign_seed42" / f"A_120_{scene}" / "checkpoints" / "best_model.pth"
    out = ROOT / "output_n2n" / "redesign_seed42" / f"scenebias_A120_{scene}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"===== SceneBias {scene}: train start =====", flush=True)
    with (out / "train.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "train_scenebias_on_base.py"),
                "--config",
                str(config),
                "--scenebias-config",
                str(ROOT / "config_E.yaml"),
                "--base",
                str(base),
                "--out",
                str(out),
                "--epochs",
                "30",
                "--seed",
                "42",
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"===== SceneBias {scene}: train exit={proc.returncode} =====", flush=True)
    if proc.returncode != 0:
        return proc.returncode

    print(f"===== SceneBias {scene}: eval start =====", flush=True)
    with (out / "eval.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval_scenebias_on_base.py"),
                "--config",
                str(config),
                "--base",
                str(base),
                "--head",
                str(out / "scenebias.pth"),
                "--scene",
                scene,
                "--out",
                str(out / "eval"),
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"===== SceneBias {scene}: eval exit={proc.returncode} =====", flush=True)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, scene) for scene in SCENES]
        for future in as_completed(futures):
            failed = failed or future.result()
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
