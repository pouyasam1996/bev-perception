"""CPFPN neck (official: projects/mmdet3d_plugin/models/necks/cp_fpn.py), the level the head
uses only. The official neck also returns the stride-32 lateral, which inference never reads
(position_level 0)."""

import torch
from torch import nn
from torch.nn import functional as F


class CPFPN(nn.Module):
    """Goal: one 256-channel stride-16 map from C4 and C5.

    Inputs: c4 (N, 1024, h, w), c5 (N, 2048, h/2, w/2). Output: (N, 256, h, w):
    conv3x3(lateral0(c4) + nearest_upsample(lateral1(c5)))."""

    def __init__(self, in_channels: tuple[int, int] = (1024, 2048), out_channels: int = 256):
        super().__init__()
        self.lateral0 = nn.Conv2d(in_channels[0], out_channels, 1)
        self.lateral1 = nn.Conv2d(in_channels[1], out_channels, 1)
        self.output = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, c4: torch.Tensor, c5: torch.Tensor) -> torch.Tensor:
        lateral = self.lateral0(c4)
        lateral = lateral + F.interpolate(self.lateral1(c5), size=lateral.shape[2:], mode="nearest")
        return self.output(lateral)
