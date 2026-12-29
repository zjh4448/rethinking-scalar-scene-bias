"""Run the final-test spp sweep for the frozen base and delta refiner.

Examples:
    python run_final_eval.py --seed 42
    python run_final_eval.py --seed 43 \
        --base-template "output_n2n/final_seed43/A_120_{scene}/checkpoints/best_model.pth" \
        --refiner-template "output_n2n/final_seed43/delta_L1_{scene}/refiner.pth" \
        --out-root output_n2n/final_eval_v2/seed43/spp_sweep

Each scene is evaluated by ``eval_final.py``; this wrapper only builds the
per-scene checkpoint paths and the output directory.  The default split is the
clean ``dataset_final_v2/test``; the earlier contaminated split is blocked by
``eval_final.py``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Dataset folder name -> checkpoint folder suffix.
SCENES = {
    "cornell-box": "cornell",
    "kitchen": "kitchen",
    "living-room": "living-room",
    "bathroom": "bathroom",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenes", default="cornell-box,kitchen,living-room,bathroom")
    parser.add_argument("--spp-list", default="1,2,4,8,16,32,64")
    parser.add_argument("--data-root", type=Path, default=ROOT / "dataset_final_v2/test")
    parser.add_argument(
        "--base-template",
        default="output_n2n/redesign_seed42/A_120_{scene}/checkpoints/best_model.pth",
    )
    parser.add_argument(
        "--refiner-template",
        default="output_n2n/redesign_seed42/delta_L1_{scene}/refiner.pth",
    )
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    out_root = args.out_root or (ROOT / "output_n2n" / "final_eval_v2" / f"seed{args.seed}" / "spp_sweep")
    failed = 0
    for dataset_scene in [s for s in args.scenes.split(",") if s]:
        scene = SCENES[dataset_scene]
        base = ROOT / args.base_template.format(scene=scene)
        refiner = ROOT / args.refiner_template.format(scene=scene)
        out = out_root / dataset_scene
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            args.python,
            str(ROOT / "eval_final.py"),
            "--data-root", str(args.data_root),
            "--scenes", dataset_scene,
            "--spp-list", args.spp_list,
            "--base", str(base),
            "--refiner", str(refiner),
            "--out", str(out),
        ]
        print(f"start {dataset_scene} spp={args.spp_list}", flush=True)
        with (out / "eval.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        print(f"exit {dataset_scene}: {proc.returncode}", flush=True)
        failed = failed or proc.returncode
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
