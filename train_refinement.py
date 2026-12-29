"""Train a small additive residual refinement head on a frozen base denoiser."""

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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dataset.dataset import N2NDataset  # noqa: E402
from models.refinement import ResidualRefinement  # noqa: E402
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


def gradient_l1(a, b):
    if a.ndim == 3:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
    ax = (a[:, :, :, 1:] - a[:, :, :, :-1]) - (b[:, :, :, 1:] - b[:, :, :, :-1])
    ay = (a[:, :, 1:, :] - a[:, :, :-1, :]) - (b[:, :, 1:, :] - b[:, :, :-1, :])
    return ax.abs().mean() + ay.abs().mean()


def ssim_loss(a, b, window_size=11, sigma=1.5):
    """Differentiable SSIM-like loss on log-domain images (no [0,1] assumption)."""
    if a.ndim == 3:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
    channels = a.shape[1]
    coords = torch.arange(window_size, device=a.device, dtype=a.dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).view(1, 1, window_size, window_size)
    window = window.repeat(channels, 1, 1, 1)
    pad = window_size // 2
    mu_a = F.conv2d(a, window, padding=pad, groups=channels)
    mu_b = F.conv2d(b, window, padding=pad, groups=channels)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sig_a2 = F.conv2d(a * a, window, padding=pad, groups=channels) - mu_a2
    sig_b2 = F.conv2d(b * b, window, padding=pad, groups=channels) - mu_b2
    sig_ab = F.conv2d(a * b, window, padding=pad, groups=channels) - mu_ab
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_ab + c1) * (2 * sig_ab + c2)) / (
        (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2) + 1e-8
    )
    return 1.0 - ssim.mean()


def build_base(config, checkpoint, device):
    model = TinyDenoiser(
        features=config["model"].get("features", [32, 48, 64]),
        use_scene_bias=False,
    ).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def predict(base, refiner, x):
    e1, d1, B = base.extract_features(x)
    R = x - B
    delta, gate = refiner(e1, d1, B, R)
    if gate is not None:
        y = B + gate * R + delta
    else:
        y = B + delta
    return y, delta


def evaluate(base, refiner, loader, device, grad_weight, delta_weight, ssim_weight=0.0):
    refiner.eval()
    total = 0.0
    count = 0
    for batch in loader:
        x = batch["input"].to(device)
        target = batch["target"].to(device)
        y, delta = predict(base, refiner, x)
        loss = F.l1_loss(y, target) + grad_weight * gradient_l1(y, target)
        if ssim_weight:
            loss = loss + ssim_weight * ssim_loss(y, target)
        if delta_weight:
            loss = loss + delta_weight * delta.abs().mean()
        total += loss.item() * target.numel()
        count += target.numel()
    return total / max(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/redesign_seed42/config_A_120_cornell.yaml")
    parser.add_argument("--base", type=Path, default=ROOT / "output_n2n/redesign_seed42/A_120_cornell/checkpoints/best_model.pth")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--gradient-weight", type=float, default=0.0)
    parser.add_argument("--ssim-weight", type=float, default=0.0)
    parser.add_argument("--delta-weight", type=float, default=0.0)
    parser.add_argument("--use-gate", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = build_base(config, args.base, device)
    refiner = ResidualRefinement(use_gate=args.use_gate).to(device)
    print(
        f"Refiner: gate={args.use_gate}, "
        f"params={sum(p.numel() for p in refiner.parameters())}",
        flush=True,
    )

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

    optimizer = torch.optim.Adam(refiner.parameters(), lr=config["training"]["lr"])
    best_val = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        refiner.train()
        total = 0.0
        count = 0
        for batch in train_loader:
            x = batch["input"].to(device)
            target = batch["target"].to(device)
            with torch.no_grad():
                e1, d1, B = base.extract_features(x)
                R = x - B
            delta, gate = refiner(e1, d1, B, R)
            y = B + (gate * R if gate is not None else 0.0) + delta
            loss = F.l1_loss(y, target) + args.gradient_weight * gradient_l1(y, target)
            if args.ssim_weight:
                loss = loss + args.ssim_weight * ssim_loss(y, target)
            if args.delta_weight:
                loss = loss + args.delta_weight * delta.abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * target.numel()
            count += target.numel()
        train_loss = total / max(count, 1)
        val = evaluate(base, refiner, val_loader, device, args.gradient_weight, args.delta_weight, args.ssim_weight)
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in refiner.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:2d}: train={train_loss:.5f} val={val:.5f} best={best_val:.5f}", flush=True)

    refiner.load_state_dict(best_state)
    torch.save(
        {
            "model_state_dict": refiner.state_dict(),
            "base_config": str(args.config),
            "base_checkpoint": str(args.base),
            "use_gate": args.use_gate,
            "best_val_loss": best_val,
        },
        args.out / "refiner.pth",
    )
    (args.out / "run_info.json").write_text(
        json.dumps(
            {
                "base": str(args.base),
                "use_gate": args.use_gate,
                "gradient_weight": args.gradient_weight,
                "ssim_weight": args.ssim_weight,
                "delta_weight": args.delta_weight,
                "best_val_loss": best_val,
                "epochs": args.epochs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
