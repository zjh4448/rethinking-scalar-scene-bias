"""Check that the fresh final-test v2 split is complete and independent.

The check covers:
* ten test views per scene and the expected manifest count;
* no exact duplicate camera or light signature inside the new split or against
  the original dataset and the older, prematurely accessed final split;
* new test seed numbers do not collide with the seed schedules used by the
  original dataset or the older final split.

This is a structural/independence check only.  It does not evaluate a model.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCENES = ("cornell-box", "kitchen", "living-room", "bathroom")
SPLITS = ("train", "val", "test")


def load_manifest(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def camera_signature(view):
    cam = view["camera"]
    return tuple(
        round(float(x), 6) for x in (*cam["origin"], *cam["target"])
    )


def light_signature(view):
    light = view["light"]
    return (
        round(float(light["global_scale"]), 6),
        tuple(round(float(x), 6) for x in light["per_emitter_scales"]),
        tuple(round(float(x), 6) for x in light["color"]),
    )


def seed_values(cfg, scene, split):
    s = int(cfg["dataset"]["seeds"][scene][split])
    n = int(cfg["dataset"]["splits"][split])
    values = set()
    for i in range(n):
        base = s + i * 100000
        values.update((base, base + 1, base + 2))
    return values


def main() -> int:
    original_cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    old_final_cfg = yaml.safe_load(
        (HERE / "config_final_test.yaml").read_text(encoding="utf-8")
    )
    new_cfg = yaml.safe_load(
        (HERE / "config_final_test_v2.yaml").read_text(encoding="utf-8")
    )

    new_root = ROOT / "dataset_final_v2" / "test"
    old_root = ROOT / "dataset_final" / "test"
    orig_root = ROOT / "dataset"

    errors = []
    seed_collisions = []
    duplicate_cameras = []
    duplicate_lights = []
    counts = {}

    # All old seed values, globally across scenes, to be conservative.
    old_seed_values = set()
    for cfg in (original_cfg, old_final_cfg):
        for scene in SCENES:
            for split in SPLITS:
                old_seed_values |= seed_values(cfg, scene, split)

    for scene in SCENES:
        new_manifest = load_manifest(new_root / scene / "manifest.json")
        new_views = new_manifest.get("views", [])
        counts[scene] = len(new_views)
        if len(new_views) != 10:
            errors.append(f"{scene}: expected 10 new test views, got {len(new_views)}")

        new_test_seeds = seed_values(new_cfg, scene, "test")
        collisions = sorted(new_test_seeds & old_seed_values)
        if collisions:
            seed_collisions.append({"scene": scene, "values": collisions})
            errors.append(f"{scene}: new test seeds collide with old seeds: {collisions[:5]}")

        # New split internal duplicates.
        for kind, fn, bucket in (
            ("camera", camera_signature, duplicate_cameras),
            ("light", light_signature, duplicate_lights),
        ):
            seen = {}
            for view in new_views:
                sig = fn(view)
                if sig in seen:
                    errors.append(
                        f"{scene}: duplicate {kind} signature inside v2 "
                        f"(views {seen[sig]} and {view['view']})"
                    )
                    bucket.append({"scene": scene, "views": [seen[sig], view["view"]]})
                seen[sig] = view["view"]

        # Compare against the original dataset and the old final split.
        old_views = []
        for split in SPLITS:
            p = orig_root / split / scene / "manifest.json"
            if p.exists():
                old_views.extend(load_manifest(p).get("views", []))
        old_views.extend(
            load_manifest(old_root / scene / "manifest.json").get("views", [])
        )
        old_cameras = {camera_signature(v) for v in old_views}
        old_lights = {light_signature(v) for v in old_views}
        for view in new_views:
            if camera_signature(view) in old_cameras:
                errors.append(
                    f"{scene}: v2 camera duplicates an old view (new view {view['view']})"
                )
                duplicate_cameras.append({"scene": scene, "view": view["view"], "source": "old"})
            if light_signature(view) in old_lights:
                errors.append(
                    f"{scene}: v2 light duplicates an old view (new view {view['view']})"
                )
                duplicate_lights.append({"scene": scene, "view": view["view"], "source": "old"})

    result = {
        "new_split": str(new_root),
        "v2_test_seeds": {
            scene: int(new_cfg["dataset"]["seeds"][scene]["test"]) for scene in SCENES
        },
        "view_counts": counts,
        "old_seed_collisions": seed_collisions,
        "duplicate_cameras": duplicate_cameras,
        "duplicate_lights": duplicate_lights,
        "errors": errors,
    }
    out = ROOT / "data_generation" / "final_test_v2_independence.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in result.items() if k != "errors"}, indent=2))
    print(f"errors: {len(errors)}")
    if errors:
        for e in errors[:20]:
            print("  ERROR:", e)
        return 1
    print("final-test v2 independence check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
