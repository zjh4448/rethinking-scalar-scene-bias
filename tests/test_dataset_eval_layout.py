"""Regression checks for the new per-scene, multi-view data layout."""

from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.dataset import N2NDataset
from evaluate import discover_scenes, iter_views


def test_scene_filter_and_direct_scene_loaders():
    with (ROOT / "config_A.yaml").open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["data"]["scene"] = "cornell-box"
    train = N2NDataset(ROOT / "dataset" / "train", config, mode="train")
    val = N2NDataset(ROOT / "dataset" / "val", config, mode="val")
    assert len(train) == 500
    assert len(val) == 100

    direct = N2NDataset(
        ROOT / "dataset" / "train" / "cornell-box",
        config,
        mode="train",
    )
    assert len(direct) == 500


def test_evaluator_discovers_scenes_and_views():
    test_root = ROOT / "dataset" / "test"
    scenes = discover_scenes(test_root)
    assert scenes == ["bathroom", "cornell-box", "kitchen", "living-room"]
    for scene in scenes:
        views = iter_views(test_root / scene)
        assert len(views) == 10
