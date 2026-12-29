"""Regression checks for the corrected two-stage training protocol."""

from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.unet import TinyDenoiser
from train import configure_stage_mode


def test_scene_bias_starts_with_identity_weight():
    model = TinyDenoiser(use_scene_bias=True)
    model.eval()
    feat = torch.randn(1, 32, 16, 16)
    bias = model.scene_bias(feat)
    assert torch.count_nonzero(bias).item() == 0

    weight = torch.clamp(1.0 - bias * model.bias_scale, 0.0, 1.0)
    assert torch.allclose(weight, torch.ones_like(weight))


def test_stage2_keeps_backbone_batchnorm_in_eval_mode():
    model = TinyDenoiser(use_scene_bias=True)

    configure_stage_mode(model, True, epoch=1, phase1_epochs=1)
    assert model.training is True

    configure_stage_mode(model, True, epoch=2, phase1_epochs=1)
    assert model.training is False
    assert model.scene_bias.training is True

    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns
    assert all(bn.training is False for bn in bns)


def test_scene_bias_weight_upper_bound_can_exceed_one():
    model = TinyDenoiser(
        use_scene_bias=True,
        scene_bias_config={'w_min': 0.0, 'w_max': 1.5},
    )
    final = model.scene_bias.net[-1]
    with torch.no_grad():
        final.weight.zero_()
        final.bias.fill_(-0.5)
    model.eval()
    bias = model.scene_bias(torch.randn(1, 32, 8, 8))
    w = torch.clamp(1.0 - bias * model.bias_scale, model.w_min, model.w_max)
    assert torch.allclose(w, torch.full_like(w, 1.5))
