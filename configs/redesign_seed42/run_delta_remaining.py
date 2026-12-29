"""Train delta-only refinement on Kitchen, Living Room, Bathroom A-120 bases."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parent
SCENES = ["kitchen", "living-room", "bathroom"]


def run_one(scene: str) -> int:
    config = CONFIG_DIR / f"config_A_120_{scene}.yaml"
    base = ROOT / "output_n2n" / "redesign_seed42" / f"A_120_{scene}" / "checkpoints" / "best_model.pth"
    out = ROOT / "output_n2n" / "redesign_seed42" / f"delta_L1_{scene}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"===== delta {scene}: start =====", flush=True)
    with (out / "train.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable, str(ROOT / "train_refinement.py"),
                "--config", str(config),
                "--base", str(base),
                "--out", str(out),
                "--epochs", "30",
            ],
            cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
        )
    print(f"===== delta {scene}: exit={proc.returncode} =====", flush=True)
    return proc.returncode


def main() -> int:
    failed = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_one, scene) for scene in SCENES]
        for future in as_completed(futures):
            rc = future.result()
            failed = failed or rc
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
