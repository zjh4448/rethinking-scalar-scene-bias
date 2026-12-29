"""Supervised oracle-w diagnostic for SceneBias head inputs.

This is a diagnostic, not a proposed method.  It asks whether a head that
reads only e1, or e1 plus the base residual, can be supervised to predict the
oracle per-pixel residual-scaling weight.

Training targets are computed from the N2N 32 spp training target, never from
test GT.  Test GT is used only to compute the diagnostic oracle and metrics.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.dataset import N2NDataset  # noqa: E402
from dataset.utils import from_log_domain, read_exr_rgb, to_log_domain  # noqa: E402
from FLIP import compute_flip_score  # noqa: E402
from models.scene_bias import SceneBias  # noqa: E402
from models.unet import TinyDenoiser  # noqa: E402


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_stage1(config_path: Path, checkpoint: Path, device: torch.device):
    config = load_config(str(config_path))
    model = TinyDenoiser(
        features=config["model"].get("features", [32, 48, 64]),
        use_scene_bias=True,
        scene_bias_config=config["model"].get("scene_bias_config"),
    ).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, config


def build_head(in_channels: int, device: torch.device) -> SceneBias:
    head = SceneBias(in_ch=in_channels).to(device)
    return head


@torch.no_grad()
def features_and_base(stage1, x):
    e1 = stage1.enc1(x)
    base = stage1(x)  # denoised_init because the Stage-1 SceneBias is untouched
    residual = x - base
    return e1, base, residual


def oracle_weight(x, base, target, w_min=0.0, w_max=1.5):
    noise = x - base
    desired = x - target
    denom = (noise * noise).sum(1, keepdim=True).clamp_min(1e-8)
    w = (noise * desired).sum(1, keepdim=True) / denom
    return torch.clamp(w, w_min, w_max)


def head_input(mode, e1, residual):
    if mode == "e1":
        return e1
    if mode == "e1r":
        return torch.cat([e1, residual], dim=1)
    raise ValueError(mode)


@torch.no_grad()
def validation_loss(stage1, head, loader, mode, device):
    head.eval()
    total = 0.0
    count = 0
    for batch in loader:
        x = batch["input"].to(device)
        target = batch["target"].to(device)
        e1, base, residual = features_and_base(stage1, x)
        inp = head_input(mode, e1, residual)
        w_hat = torch.clamp(
            1.0 - head(inp) * 1.0, 0.0, 1.5
        )
        w_oracle = oracle_weight(x, base, target)
        total += F.l1_loss(w_hat, w_oracle, reduction="sum").item()
        count += w_hat.numel()
    return total / max(count, 1)


def train_head(stage1, head, train_loader, val_loader, mode, config, device):
    head.train()
    optimizer = torch.optim.Adam(head.parameters(), lr=config["training"].get("lr", 5e-4))
    best_val = float("inf")
    best_state = None
    for epoch in range(1, 31):
        total = 0.0
        count = 0
        for batch in train_loader:
            x = batch["input"].to(device)
            target = batch["target"].to(device)
            with torch.no_grad():
                e1, base, residual = features_and_base(stage1, x)
                w_oracle = oracle_weight(x, base, target)
                bias_target = 1.0 - w_oracle
                inp = head_input(mode, e1, residual)
            optimizer.zero_grad(set_to_none=True)
            bias_pred = head(inp)
            loss = F.l1_loss(bias_pred, bias_target)
            loss.backward()
            optimizer.step()
            total += loss.item() * bias_pred.numel()
            count += bias_pred.numel()
        train_loss = total / max(count, 1)
        val = validation_loss(stage1, head, val_loader, mode, device)
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == 30:
            print(
                f"  epoch {epoch:2d}: train_w_L1={train_loss:.5f} "
                f"val_w_L1={val:.5f} best={best_val:.5f}",
                flush=True,
            )
    head.load_state_dict(best_state)
    return head, best_val


def eval_metrics(pred_log, gt):
    pred_chw = from_log_domain(pred_log, 0.001)[0].cpu().numpy()
    pred_hwc = pred_chw.transpose(1, 2, 0)
    gt_hwc = gt.transpose(1, 2, 0)
    dr = float(gt.max() - gt.min())
    psnr = peak_signal_noise_ratio(gt_hwc, pred_hwc, data_range=dr)
    ssim = structural_similarity(gt_hwc, pred_hwc, channel_axis=2, data_range=dr)
    flip = compute_flip_score(pred_chw, gt)
    return float(psnr), float(ssim), float(flip)


@torch.no_grad()
def evaluate(args, stage1, head, mode, device):
    _, config = build_stage1(args.config, args.stage1, device)
    stereo = TinyDenoiser(
        features=config["model"].get("features", [32, 48, 64]),
        use_scene_bias=True,
        scene_bias_config=config["model"].get("scene_bias_config"),
    ).to(device)
    ck = torch.load(args.stage2, map_location=device, weights_only=False)
    stereo.load_state_dict(ck["model_state_dict"])
    stereo.eval()
    head.eval()

    per_view = []
    for i in range(10):
        d = ROOT / "dataset" / "test" / args.scene / f"view_{i:04d}"
        gt = read_exr_rgb(str(d / "ground_truth.exr"))
        inp = torch.from_numpy(read_exr_rgb(str(d / "spp_004.exr"))).float().unsqueeze(0).to(device)
        gt_t = torch.from_numpy(gt).float().unsqueeze(0).to(device)
        x = to_log_domain(inp, 0.001)
        e1, base, residual = features_and_base(stage1, x)
        gt_log = torch.log(gt_t + 0.001)
        w_oracle = oracle_weight(x, base, gt_log)
        inp_head = head_input(mode, e1, residual)
        w_hat = torch.clamp(1.0 - head(inp_head), 0.0, 1.5)
        with torch.no_grad():
            w_e = torch.clamp(
                1.0 - stereo.scene_bias(e1) * stereo.bias_scale,
                stereo.w_min,
                stereo.w_max,
            )
            out_e = x - w_e * (x - base)
            out_hat = x - w_hat * (x - base)
            out_oracle = x - w_oracle * (x - base)
        corr = float(
            np.corrcoef(
                w_hat[0, 0].cpu().numpy().ravel(),
                w_oracle[0, 0].cpu().numpy().ravel(),
            )[0, 1]
        )
        corr_e = float(
            np.corrcoef(
                w_e[0, 0].cpu().numpy().ravel(),
                w_oracle[0, 0].cpu().numpy().ravel(),
            )[0, 1]
        )
        row = {
            "view": i,
            "corr_w_hat_oracle": corr,
            "corr_w_e_oracle": corr_e,
            "base": eval_metrics(base, gt),
            "oracle": eval_metrics(out_oracle, gt),
            "E": eval_metrics(out_e, gt),
            "supervised": eval_metrics(out_hat, gt),
        }
        per_view.append(row)
        print(
            f"  view {i}: corr(hat,oracle)={corr:.3f} "
            f"corr(E,oracle)={corr_e:.3f} "
            f"PSNR base/oracle/E/hat="
            f"{row['base'][0]:.2f}/{row['oracle'][0]:.2f}/"
            f"{row['E'][0]:.2f}/{row['supervised'][0]:.2f}",
            flush=True,
        )
    return per_view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config_E.yaml")
    parser.add_argument("--stage1", type=Path, default=ROOT / "output_n2n/F/checkpoints/stage1_best_model.pth")
    parser.add_argument("--stage2", type=Path, default=ROOT / "output_n2n/F/checkpoints/stage2_best_model.pth")
    parser.add_argument("--scene", default="cornell-box")
    parser.add_argument("--mode", choices=["e1", "e1r"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1, config = build_stage1(args.config, args.stage1, device)
    in_ch = 32 if args.mode == "e1" else 35
    head = build_head(in_ch, device)
    print(f"Supervised oracle diagnostic: mode={args.mode}, head params={sum(p.numel() for p in head.parameters())}", flush=True)
    if args.eval_only:
        ckpt = torch.load(args.out / "head.pth", map_location=device, weights_only=False)
        head.load_state_dict(ckpt["model_state_dict"])
        best_val = ckpt["best_val_w_l1"]
    else:
        train_ds = N2NDataset(config["data"]["train_dir"], config, mode="train")
        val_ds = N2NDataset(config["data"]["val_dir"], config, mode="val")
        train_loader = DataLoader(
            train_ds,
            batch_size=config["training"]["batch_size"],
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
        )
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
        head, best_val = train_head(stage1, head, train_loader, val_loader, args.mode, config, device)
        torch.save({"model_state_dict": head.state_dict(), "mode": args.mode, "best_val_w_l1": best_val}, args.out / "head.pth")
    rows = evaluate(args, stage1, head, args.mode, device)
    (args.out / "metrics.json").write_text(json.dumps({"mode": args.mode, "best_val_w_l1": best_val, "views": rows}, indent=2), encoding="utf-8")
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
