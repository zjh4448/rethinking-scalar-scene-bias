"""Run the single frozen final evaluation on dataset_final_v2/test."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "dataset_final_v2" / "test"
OUT = ROOT / "output_n2n" / "final_eval_v2"
SCENES = {
    "cornell-box": "cornell",
    "kitchen": "kitchen",
    "living-room": "living-room",
    "bathroom": "bathroom",
}
SEEDS = (42, 43, 44)


def seed_inputs(seed: int, suffix: str):
    if seed == 42:
        base = ROOT / "output_n2n" / "redesign_seed42" / f"A_120_{suffix}" / "checkpoints" / "best_model.pth"
        refiner = ROOT / "output_n2n" / "redesign_seed42" / f"delta_L1_{suffix}" / "refiner.pth"
    else:
        base = ROOT / "output_n2n" / "seeds_43_44" / f"A_120_{suffix}_seed{seed}" / "checkpoints" / "best_model.pth"
        refiner = ROOT / "output_n2n" / "seeds_43_44" / f"delta_L1_{suffix}_seed{seed}" / "refiner.pth"
    return base, refiner


def make_commands():
    cmds = []

    # Seed 42: full 1-64 spp sweep. Seeds 43/44: 4 spp for the 3-seed table.
    cmds.append((
        "main_seed42_spp_sweep",
        [
            sys.executable, str(ROOT / "run_final_eval.py"),
            "--seed", "42",
            "--spp-list", "1,2,4,8,16,32,64",
            "--data-root", str(V2),
            "--base-template", "output_n2n/redesign_seed42/A_120_{scene}/checkpoints/best_model.pth",
            "--refiner-template", "output_n2n/redesign_seed42/delta_L1_{scene}/refiner.pth",
            "--out-root", str(OUT / "main" / "seed42" / "spp_sweep"),
        ],
    ))
    for seed in (43, 44):
        base_t = f"output_n2n/seeds_43_44/A_120_{{scene}}_seed{seed}/checkpoints/best_model.pth"
        ref_t = f"output_n2n/seeds_43_44/delta_L1_{{scene}}_seed{seed}/refiner.pth"
        cmds.append((
            f"main_seed{seed}_4spp",
            [
                sys.executable, str(ROOT / "run_final_eval.py"),
                "--seed", str(seed),
                "--spp-list", "4",
                "--data-root", str(V2),
                "--base-template", base_t,
                "--refiner-template", ref_t,
                "--out-root", str(OUT / "main" / f"seed{seed}" / "4spp"),
            ],
        ))

    # Official LOSO: each fold evaluated on its held-out scene.
    for fold, suffix in SCENES.items():
        cfg = ROOT / "configs" / "loso" / f"config_LOSO_A_120_exclude_{fold}.yaml"
        base = ROOT / "output_n2n" / "loso" / f"A_120_exclude_{fold}" / "checkpoints" / "best_model.pth"
        refiner = ROOT / "output_n2n" / "loso" / f"delta_L1_exclude_{fold}" / "refiner.pth"
        cmds.append((
            f"loso_{fold}",
            [
                sys.executable, str(ROOT / "eval_refinement.py"),
                "--config", str(cfg),
                "--base", str(base),
                "--refiner", str(refiner),
                "--scene", fold,
                "--data-root", str(V2),
                "--out", str(OUT / "loso" / fold),
            ],
        ))

    cmds.append((
        "external_baselines_4spp",
        [
            sys.executable, str(ROOT / "eval_external_baselines.py"),
            "--data-root", str(V2),
            "--spp-list", "4",
            "--methods", "raw,bilateral,oidn",
            "--out", str(OUT / "external_baselines_4spp"),
        ],
    ))

    for scene, suffix in SCENES.items():
        cfg = ROOT / "configs" / "gbuffer_init" / f"config_gbuffer_init_{suffix}.yaml"
        ckpt = ROOT / "output_n2n" / "gbuffer_init" / f"A_120_gbuffer_init_{suffix}" / "checkpoints" / "best_model.pth"
        cmds.append((
            f"gbuffer_init_{suffix}",
            [
                sys.executable, str(ROOT / "eval_gbuffer.py"),
                "--config", str(cfg),
                "--checkpoint", str(ckpt),
                "--scene", scene,
                "--data-root", str(V2),
                "--out", str(OUT / "gbuffer_init" / suffix),
            ],
        ))

    for scene, suffix in SCENES.items():
        cfg = ROOT / "configs" / "redesign_seed42" / f"config_A_120_{suffix}.yaml"
        base = ROOT / "output_n2n" / "redesign_seed42" / f"A_120_{suffix}" / "checkpoints" / "best_model.pth"
        head = ROOT / "output_n2n" / "redesign_seed42" / f"scenebias_A120_{suffix}" / "scenebias.pth"
        cmds.append((
            f"scenebias_{suffix}",
            [
                sys.executable, str(ROOT / "eval_scenebias_on_base.py"),
                "--config", str(cfg),
                "--base", str(base),
                "--head", str(head),
                "--scene", scene,
                "--data-root", str(V2),
                "--out", str(OUT / "scenebias" / suffix),
            ],
        ))
    return cmds


def check_inputs(cmds) -> list[str]:
    errors = []
    for seed in SEEDS:
        for suffix in SCENES.values():
            base, refiner = seed_inputs(seed, suffix)
            if not base.exists():
                errors.append(f"seed {seed} {suffix}: missing {base}")
            if not refiner.exists():
                errors.append(f"seed {seed} {suffix}: missing {refiner}")
    # Check all absolute paths that look like model/config inputs.
    for name, cmd in cmds:
        for token in cmd:
            if token.startswith(str(ROOT)) and token.endswith((".pth", ".yaml")):
                if not Path(token).exists():
                    errors.append(f"{name}: missing {token}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not V2.exists():
        print(f"missing final split: {V2}")
        return 2
    for scene in SCENES:
        views = sorted((V2 / scene).glob("view_*"))
        if len(views) != 10:
            print(f"{scene}: expected 10 views, found {len(views)}")
            return 2

    cmds = make_commands()
    errors = check_inputs(cmds)
    if errors:
        for e in errors:
            print(e)
        return 2

    if args.dry_run:
        for name, cmd in cmds:
            print(f"{name}: {' '.join(cmd)}")
        return 0

    if (OUT / "FINAL_V2_COMPLETE.json").exists():
        print(f"final v2 run already complete: {OUT}")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "FINAL_V2_STARTED.json").write_text(
        json.dumps({"started": datetime.now().isoformat(), "data_root": str(V2)}, indent=2),
        encoding="utf-8",
    )

    failed = 0
    for name, cmd in cmds:
        log_path = OUT / "logs" / f"{name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"start {name}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        print(f"exit {name}: {proc.returncode}", flush=True)
        failed = failed or proc.returncode
        if proc.returncode != 0:
            break

    (OUT / "FINAL_V2_COMPLETE.json").write_text(
        json.dumps(
            {
                "finished": datetime.now().isoformat(),
                "data_root": str(V2),
                "failed": bool(failed),
                "stages": [name for name, _ in cmds],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
