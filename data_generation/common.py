"""Utilities for the new Mitsuba 3 data-generation pipeline.

This module is written from scratch for the CVMJ revision.
It does not use the old ai_py.zip scripts.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import mitsuba as mi
import numpy as np


AOV_XML_TEMPLATE = """<integrator type="aov">
        <string name="aovs" value="{aovs}"/>
        <integrator type="path" name="my_image">
            <integer name="max_depth" value="65"/>
        </integrator>
    </integrator>"""


def ensure_aov_scene(scene_xml: Path, aovs: str) -> Path:
    """Create a sibling AOV XML file and return its path.

    The Bitterli Mitsuba 3 scenes use a top-level path integrator.  We replace
    that integrator with an AOV integrator whose child is the original path
    integrator.  The sub-integrator is named ``my_image`` so its RGB output is
    easy to identify in the channel layout.
    """
    scene_xml = Path(scene_xml)
    if not scene_xml.exists():
        raise FileNotFoundError(scene_xml)

    text = scene_xml.read_text(encoding="utf-8")
    if '<integrator type="aov">' in text:
        return scene_xml

    replacement = AOV_XML_TEMPLATE.format(aovs=aovs)
    new_text, n = re.subn(
        r'<integrator\b[^>]*>.*?</integrator>',
        replacement,
        text,
        count=1,
        flags=re.S,
    )
    if n != 1:
        raise RuntimeError(f"Could not replace integrator in {scene_xml}")

    out_xml = scene_xml.with_name(scene_xml.stem + "_aov.xml")
    out_xml.write_text(new_text, encoding="utf-8")
    return out_xml


def load_scene(scene_xml: Path, aovs: str, resx: int, resy: int) -> "mi.Scene":
    mi.set_variant("cuda_ad_rgb")
    aov_xml = ensure_aov_scene(scene_xml, aovs)
    return mi.load_file(str(aov_xml), spp=1, resx=resx, resy=resy)


def render_spp(scene, spp: int, seed: int):
    """Render one image and return the numpy array (H, W, channels)."""
    t0 = time.perf_counter()
    img = mi.render(scene, spp=spp, seed=seed)
    arr = img.numpy()
    elapsed = time.perf_counter() - t0
    return arr, elapsed


def split_aov_channels(arr: np.ndarray):
    """Split channels from the AOV integrator.

    The current Mitsuba AOV order is:
      0:3  beauty RGB (child path integrator ``my_image``)
      3:6  albedo RGB
      6:9  shading normal XYZ
      9    depth
    """
    if arr.ndim != 3 or arr.shape[-1] != 10:
        raise ValueError(f"Expected (H, W, 10) AOV output, got {arr.shape}")
    return {
        "beauty": arr[..., 0:3],
        "albedo": arr[..., 3:6],
        "normal": arr[..., 6:9],
        "depth": arr[..., 9:10],
    }


def write_rgb(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    mi.util.write_bitmap(str(path), arr)


def tonemap_preview(arr: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    img = np.asarray(arr, dtype=np.float32)

    def _j(x):
        x = np.clip(x, 0, None)
        return x / (1.0 + x)

    img = _j(img)
    img = np.clip(img, 0, 1) ** (1.0 / gamma)
    return (img * 255.0 + 0.5).astype(np.uint8)


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
