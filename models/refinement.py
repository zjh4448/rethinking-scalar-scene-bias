"""Scene-adaptive residual refinement head.

The prototype is deliberately small.  It reads the base denoiser's shallow
feature, decoder feature, base output, and the base residual.  Its additive
delta branch is zero-initialised, so training starts exactly from the frozen
base output.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualRefinement(nn.Module):
    def __init__(
        self,
        e1_ch: int = 32,
        d1_ch: int = 32,
        hidden: int = 24,
        use_gate: bool = False,
        delta_scale: float = 1.0,
    ):
        super().__init__()
        self.use_gate = use_gate
        self.delta_scale = delta_scale
        in_ch = e1_ch + d1_ch + 3 + 3 + 3  # e1, d1, base, residual, |residual|

        self.trunk = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.delta_head = nn.Conv2d(hidden, 3, 3, padding=1)
        nn.init.zeros_(self.delta_head.weight)
        if self.delta_head.bias is not None:
            nn.init.zeros_(self.delta_head.bias)

        if use_gate:
            self.gate_head = nn.Conv2d(hidden, 3, 3, padding=1)
            nn.init.zeros_(self.gate_head.weight)
            if self.gate_head.bias is not None:
                nn.init.zeros_(self.gate_head.bias)
        else:
            self.gate_head = None

    def forward(self, e1, d1, base, residual):
        feat = torch.cat([e1, d1, base, residual, residual.abs()], dim=1)
        h = self.trunk(feat)
        delta = self.delta_head(h) * self.delta_scale
        gate = self.gate_head(h) if self.gate_head is not None else None
        return delta, gate
