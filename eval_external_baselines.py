"""Evaluate the RGB-only external baselines on an explicit dataset split.

The three baselines are:

* ``raw``       -- the unmodified low-spp input;
* ``bilateral`` -- OpenCV bilateral filtering with the per-spp schedule used by
                   the project's reference baseline;
* ``oidn``      -- Intel Open Image Denoise's ``RT`` filter with color input
                   only (no albedo, normal, or depth).

Metrics follow the same per-image, ground-truth-range protocol as
``eval_refinement.py`` / ``eval_final.py``: PIR-PSNR, fixed-range PSNR, SSIM,
and FLIP.  The dataset root is deliberately required on the command line so a
run cannot silently select ``dataset_final/test``.

This script performs no training and no model selection.  Its default root is
therefore not a reserved split; pass the final split only for the single frozen
final run.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np
import psutil

from dataset.utils import read_exr_rgb, write_exr_rgb
from FLIP import compute_flip_score
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent

# Per-spp bilateral parameters (diameter, sigma_color, sigma_space) used by the
# released reference baseline.  They are frozen here and must not be tuned on
# the held-out final test split.
BILATERAL_PARAMS = {
    1: (5, 0.3, 10),
    2: (5, 0.2, 10),
    4: (5, 0.1, 10),
    8: (5, 0.08, 8),
    16: (5, 0.05, 8),
    32: (5, 0.03, 6),
    64: (5, 0.02, 6),
}

SCENES = ("cornell-box", "kitchen", "living-room", "bathroom")
METRIC_KEYS = ("pir_psnr", "psnr_fixed", "ssim", "flip")


def measure(fn):
    """Run ``fn`` and return (result, elapsed_ms, rss_delta_mb)."""
    process = psutil.Process()
    rss_before = process.memory_info().rss
    start = time.perf_counter()
    result = fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    rss_after = process.memory_info().rss
    return result, elapsed_ms, (rss_after - rss_before) / (1024.0 ** 2)


def bilateral_filter(img_hwc, spp):
    import cv2

    d, sigma_color, sigma_space = BILATERAL_PARAMS[spp]
    return cv2.bilateralFilter(
        np.ascontiguousarray(img_hwc, dtype=np.float32),
        d,
        sigma_color,
        sigma_space,
    )


def _set_oidn_filter_bool(oidn_module, filter_handle, name, value):
    """Set an OIDN bool filter parameter through the bundled C library.

    The 0.2.1 Python binding exposes images and execution but not the
    ``oidnSetFilter1b`` entry point, so the ``hdr`` switch has to be set
    through the same DLL with ctypes.
    """
    lib = oidn_module.__dict__.get("__lib_oidn")
    if lib is None:
        raise RuntimeError("cannot access the loaded OIDN library")
    function = lib.oidnSetFilter1b
    function.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
    function.restype = None
    function(ctypes.c_void_p(filter_handle), name.encode("ascii"), bool(value))


class OIDNDenoiser:
    """Reusable RGB-only OIDN RT filter.

    The device and filter are created once per image size.  Timing reported by
    the caller covers only ``ExecuteFilter``, not device creation.
    """

    def __init__(self, hdr=True):
        import oidn

        self._oidn = oidn
        self.hdr = bool(hdr)
        self.device = oidn.NewDevice(oidn.DEVICE_TYPE_DEFAULT)
        oidn.CommitDevice(self.device)
        self._filter = None
        self._buf = None
        self.setup_ms = 0.0

    def _ensure(self, height, width):
        if self._filter is not None and self._buf.shape[:2] == (height, width):
            return
        oidn = self._oidn
        if self._filter is not None:
            oidn.ReleaseFilter(self._filter)
        self._buf = np.zeros((height, width, 3), dtype=np.float32)
        start = time.perf_counter()
        f = oidn.NewFilter(self.device, "RT")
        oidn.SetSharedFilterImage(
            f, "color", self._buf, oidn.FORMAT_FLOAT3, width, height, 0, 0, 0
        )
        oidn.SetSharedFilterImage(
            f, "output", self._buf, oidn.FORMAT_FLOAT3, width, height, 0, 0, 0
        )
        # OIDN's default is LDR (clamp to [0,1]); the rendered data are HDR.
        _set_oidn_filter_bool(oidn, f, "hdr", self.hdr)
        _set_oidn_filter_bool(oidn, f, "srgb", False)
        oidn.CommitFilter(f)
        self.setup_ms += (time.perf_counter() - start) * 1000.0
        self._filter = f

    def denoise(self, img_hwc):
        img = np.ascontiguousarray(img_hwc, dtype=np.float32)
        height, width, _ = img.shape
        self._ensure(height, width)
        self._buf[...] = img
        self._oidn.ExecuteFilter(self._filter)
        return self._buf.copy()

    def close(self):
        if self._filter is not None:
            self._oidn.ReleaseFilter(self._filter)
            self._filter = None
        self._oidn.ReleaseDevice(self.device)
        self.device = None


def compute_metrics(pred_hwc, gt_hwc):
    data_range = float(gt_hwc.max() - gt_hwc.min())
    if data_range <= 0:
        raise ValueError("ground truth has zero dynamic range")
    pred_chw = np.ascontiguousarray(pred_hwc.transpose(2, 0, 1), dtype=np.float32)
    gt_chw = np.ascontiguousarray(gt_hwc.transpose(2, 0, 1), dtype=np.float32)
    pir = peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=data_range)
    fixed = peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=1.0)
    ssim = structural_similarity(
        gt_hwc, pred_hwc, channel_axis=2, data_range=data_range
    )
    flip = compute_flip_score(pred_chw, gt_chw)
    if flip is None:
        raise RuntimeError(
            "FLIP is unavailable; install flip-evaluator before running final metrics"
        )
    return [float(pir), float(fixed), float(ssim), float(flip)]


def find_views(scene_dir, requested_views):
    if requested_views:
        return [f"view_{v:04d}" for v in requested_views]
    return sorted(
        p.name
        for p in scene_dir.iterdir()
        if p.is_dir() and p.name.startswith("view_")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="explicit split root, e.g. dataset/test",
    )
    parser.add_argument(
        "--scenes",
        default=",".join(SCENES),
        help="comma-separated scene folder names",
    )
    parser.add_argument("--spp-list", default="1,2,4,8,16,32,64")
    parser.add_argument(
        "--views",
        default=None,
        help="comma-separated view indices; omit for all views",
    )
    parser.add_argument(
        "--methods",
        default="raw,bilateral,oidn",
        help="comma-separated subset of raw,bilateral,oidn",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="also write linear EXR outputs for bilateral/OIDN",
    )
    parser.add_argument(
        "--oidn-hdr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="tell OIDN the input is HDR (default: true; OIDN otherwise clamps to [0,1])",
    )
    parser.add_argument(
        "--allow-old-final-test",
        action="store_true",
        help="permit the contaminated dataset_final/test split for audit only",
    )
    args = parser.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    unknown = sorted(set(methods) - {"raw", "bilateral", "oidn"})
    if unknown:
        parser.error(f"unknown methods: {unknown}")
    spp_list = [int(v) for v in args.spp_list.split(",")]
    for spp in spp_list:
        if spp not in BILATERAL_PARAMS:
            parser.error(
                f"bilateral parameters are not defined for {spp} spp; "
                f"choose from {sorted(BILATERAL_PARAMS)}"
            )
    scenes = [s for s in args.scenes.split(",") if s]
    requested_views = (
        [int(v) for v in args.views.split(",")] if args.views is not None else None
    )

    if not args.data_root.is_dir():
        parser.error(f"data root does not exist: {args.data_root}")
    old_final = (ROOT / "dataset_final/test").resolve()
    if args.data_root.resolve() == old_final and not args.allow_old_final_test:
        parser.error(
            "dataset_final/test is the contaminated split; use "
            "dataset_final_v2/test for the final report, or pass "
            "--allow-old-final-test only for an audit run"
        )
    args.out.mkdir(parents=True, exist_ok=True)

    denoiser = OIDNDenoiser(hdr=args.oidn_hdr) if "oidn" in methods else None
    if denoiser is not None:
        print(
            f"OIDN version: {getattr(denoiser._oidn, 'oidn_version', 'unknown')}; "
            f"Python binding: {getattr(denoiser._oidn, 'oidn_py_version', 'unknown')}",
            flush=True,
        )

    rows = []
    protocol = {
        "data_root": str(args.data_root),
        "scenes": scenes,
        "spp_list": spp_list,
        "views": requested_views,
        "methods": methods,
        "metrics": list(METRIC_KEYS),
        "metric_protocol": "PIR-PSNR and SSIM use per-image GT range; fixed PSNR uses range 1; FLIP HDR.",
        "bilateral": {
            "implementation": "cv2.bilateralFilter",
            "linear_domain": True,
            "per_spp": {
                str(k): {"d": v[0], "sigma_color": v[1], "sigma_space": v[2]}
                for k, v in BILATERAL_PARAMS.items()
            },
        },
        "oidn": {
            "filter": "RT",
            "input": "RGB only, no auxiliary maps",
            "linear_domain": True,
            "hdr": bool(args.oidn_hdr),
            "srgb": False,
        },
        "note": "No training or selection is performed by this script.",
    }
    pkg = {}
    try:
        import cv2

        pkg["opencv"] = cv2.__version__
    except Exception:
        pass
    try:
        import oidn

        pkg["oidn"] = getattr(oidn, "oidn_version", "unknown")
        pkg["oidn_py"] = getattr(oidn, "oidn_py_version", "unknown")
    except Exception:
        pass
    protocol["package_versions"] = pkg

    try:
        for scene in scenes:
            scene_root = args.data_root / scene
            if not scene_root.is_dir():
                print(f"WARNING: scene directory missing: {scene_root}", flush=True)
                continue
            for view_name in find_views(scene_root, requested_views):
                view_dir = scene_root / view_name
                gt = read_exr_rgb(str(view_dir / "ground_truth.exr")).transpose(1, 2, 0)
                gt = np.ascontiguousarray(gt, dtype=np.float32)
                for spp in spp_list:
                    inp = read_exr_rgb(
                        str(view_dir / f"spp_{spp:03d}.exr")
                    ).transpose(1, 2, 0)
                    inp = np.ascontiguousarray(inp, dtype=np.float32)
                    row = {"scene": scene, "view": view_name, "spp": spp, "methods": {}}
                    for method in methods:
                        runtime = {}
                        if method == "raw":
                            pred = inp
                        elif method == "bilateral":
                            pred, runtime["filter_ms"], runtime["rss_delta_mb"] = (
                                measure(lambda: bilateral_filter(inp, spp))
                            )
                        else:
                            pred, runtime["filter_ms"], runtime["rss_delta_mb"] = (
                                measure(lambda: denoiser.denoise(inp))
                            )
                        row["methods"][method] = {
                            "metrics": compute_metrics(pred, gt),
                            **runtime,
                        }
                        if args.save_images and method != "raw":
                            img_dir = args.out / "images" / method / scene / view_name
                            img_dir.mkdir(parents=True, exist_ok=True)
                            write_exr_rgb(
                                str(img_dir / f"denoised_spp_{spp:03d}.exr"),
                                np.ascontiguousarray(pred.transpose(2, 0, 1)),
                            )
                    rows.append(row)
                    vals = " ".join(
                        f"{m}={row['methods'][m]['metrics'][0]:.2f}"
                        for m in methods
                    )
                    print(
                        f"{scene} {view_name} {spp:02d}spp: {vals}",
                        flush=True,
                    )
    finally:
        if denoiser is not None:
            denoiser.close()
            protocol["oidn"]["setup_ms"] = denoiser.setup_ms

    (args.out / "metrics.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    (args.out / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    summary = {
        "protocol": protocol,
        "groups": [],
    }
    for scene in scenes:
        for spp in spp_list:
            group = [
                r for r in rows if r["scene"] == scene and r["spp"] == spp
            ]
            if not group:
                continue
            entry = {"scene": scene, "spp": spp, "views": len(group), "methods": {}}
            for method in methods:
                arr = np.asarray(
                    [r["methods"][method]["metrics"] for r in group], dtype=float
                )
                entry["methods"][method] = {
                    k: float(arr[:, i].mean()) for i, k in enumerate(METRIC_KEYS)
                }
                if "filter_ms" in group[0]["methods"][method]:
                    entry["methods"][method]["mean_filter_ms"] = float(
                        np.mean(
                            [r["methods"][method]["filter_ms"] for r in group]
                        )
                    )
                    entry["methods"][method]["mean_rss_delta_mb"] = float(
                        np.mean(
                            [r["methods"][method]["rss_delta_mb"] for r in group]
                        )
                    )
            summary["groups"].append(entry)

    # Equal-weight mean over scenes at each spp.
    summary["mean_over_scenes"] = []
    for spp in spp_list:
        entry = {"spp": spp, "methods": {}}
        for method in methods:
            vals = []
            for scene in scenes:
                g = [
                    r for r in rows if r["scene"] == scene and r["spp"] == spp
                ]
                if not g:
                    continue
                arr = np.asarray(
                    [r["methods"][method]["metrics"] for r in g], dtype=float
                )
                vals.append(arr.mean(0))
            if vals:
                mean = np.mean(vals, axis=0)
                entry["methods"][method] = {
                    k: float(mean[i]) for i, k in enumerate(METRIC_KEYS)
                }
        summary["mean_over_scenes"].append(entry)

    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"saved: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
