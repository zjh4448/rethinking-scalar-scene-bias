"""Train only the original SceneBias head on a frozen A base."""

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/redesign_seed42/config_A_120_cornell.yaml")
    parser.add_argument("--scenebias-config", type=Path, default=ROOT / "config_E.yaml")
    parser.add_argument("--base", type=Path, default=ROOT / "output_n2n/redesign_seed42/A_120_cornell/checkpoints/best_model.pth")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    config = load_config(args.config)
    sb_cfg = load_config(args.scenebias_config).get("model", {}).get("scene_bias_config", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = TinyDenoiser(
        features=config["model"].get("features", [32, 48, 64]),
        use_scene_bias=False,
    ).to(device)
    base.load_state_dict(torch.load(args.base, map_location=device, weights_only=False)["model_state_dict"])
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    head = SceneBias(in_ch=sb_cfg.get("in_ch", 32)).to(device)
    w_min = float(sb_cfg.get("w_min", 0.0))
    w_max = float(sb_cfg.get("w_max", 1.5))
    bias_scale = float(sb_cfg.get("bias_scale", 1.0))
    print(
        f"SceneBias on frozen base: params={sum(p.numel() for p in head.parameters())}, "
        f"w=[{w_min},{w_max}], hidden={sb_cfg.get('in_ch', 32)}",
        flush=True,
    )

    train_ds = N2NDataset(config["data"]["train_dir"], config, mode="train")
    val_ds = N2NDataset(config["data"]["val_dir"], config, mode="val")
    train_loader = DataLoader(train_ds, batch_size=config["training"]["batch_size"], shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    optimizer = torch.optim.Adam(head.parameters(), lr=config["training"]["lr"])

    def forward_batch(x):
        with torch.no_grad():
            e1, d1, B = base.extract_features(x)
        bias = head(e1)
        w = torch.clamp(1.0 - bias * bias_scale, w_min, w_max)
        return x - w * (x - B), w

    best_val = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        head.train()
        total = 0.0
        count = 0
        for batch in train_loader:
            x = batch["input"].to(device)
            target = batch["target"].to(device)
            y, _ = forward_batch(x)
            loss = F.l1_loss(y, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * target.numel()
            count += target.numel()
        head.eval()
        val_total = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["input"].to(device)
                target = batch["target"].to(device)
                y, _ = forward_batch(x)
                val_total += F.l1_loss(y, target, reduction="sum").item()
                val_count += target.numel()
        val = val_total / max(val_count, 1)
        train = total / max(count, 1)
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:2d}: train={train:.5f} val={val:.5f} best={best_val:.5f}", flush=True)

    head.load_state_dict(best_state)
    torch.save(
        {
            "model_state_dict": head.state_dict(),
            "base_config": str(args.config),
            "base_checkpoint": str(args.base),
            "w_min": w_min,
            "w_max": w_max,
            "bias_scale": bias_scale,
            "best_val_loss": best_val,
        },
        args.out / "scenebias.pth",
    )
    (args.out / "run_info.json").write_text(
        json.dumps(
            {
                "base": str(args.base),
                "w_min": w_min,
                "w_max": w_max,
                "bias_scale": bias_scale,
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
