"""Initialize a 10-channel G-buffer TinyDenoiser from an RGB-only A-120 model."""

from __future__ import annotations

import torch


def load_rgb_into_gbuffer(model, checkpoint_path: str, map_location: str = "cpu") -> None:
    ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    rgb_state = ckpt["model_state_dict"]
    gb_state = model.state_dict()
    new_state = {}
    expanded = []

    for key, target in gb_state.items():
        if key not in rgb_state:
            new_state[key] = target
            continue
        source = rgb_state[key].to(target.device)
        if source.shape == target.shape:
            new_state[key] = source
            continue
        if key == "enc1.dw1.weight":
            out = torch.zeros_like(target)
            out[: source.shape[0]] = source
            new_state[key] = out
            expanded.append(key)
        elif key in ("enc1.pw1.weight", "enc1.skip.weight"):
            out = torch.zeros_like(target)
            out[:, : source.shape[1]] = source
            new_state[key] = out
            expanded.append(key)
        else:
            raise ValueError(f"Unexpected shape mismatch for {key}: {source.shape} vs {target.shape}")

    model.load_state_dict(new_state)
    print(f"initialized G-buffer model from {checkpoint_path}; expanded {expanded}", flush=True)
