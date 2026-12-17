"""Small pieces of the StreamPETR head, written to give the same numbers as the official ones
(thirdparty/StreamPETR/projects/mmdet3d_plugin/models/utils/{positional_encoding,misc}.py).
Where the official code has an unusual detail (y before x, sin/cos interleaving), it is kept:
the checkpoint was trained with it."""

import math

import torch
from torch import nn


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """log(x / (1 - x)) with x clamped to [0, 1] and both terms to >= eps (as mmdet's)."""
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


def _sine_features(pos: torch.Tensor, num_feats: int, temperature: float) -> torch.Tensor:
    """pos (...,) -> (..., num_feats): sin on even frequencies, cos on odd, interleaved."""
    dim_t = torch.arange(num_feats, dtype=torch.float32, device=pos.device)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / num_feats)
    x = pos[..., None] / dim_t
    return torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), dim=-1).flatten(-2)


def pos2posemb3d(pos: torch.Tensor, num_feats: int = 128, temperature: float = 10000):
    """Goal: sine embedding of normalized 3D points (official pos2posemb3d).

    Input: pos (..., 3) in [0, 1]. Output: (..., 3 * num_feats), ordered y, x, z."""
    pos = pos * (2 * math.pi)
    px = _sine_features(pos[..., 0], num_feats, temperature)
    py = _sine_features(pos[..., 1], num_feats, temperature)
    pz = _sine_features(pos[..., 2], num_feats, temperature)
    return torch.cat((py, px, pz), dim=-1)


def pos2posemb1d(pos: torch.Tensor, num_feats: int = 256, temperature: float = 10000):
    """Goal: sine embedding of a scalar, here a memory entry's age in s.

    Input: pos (..., 1). Output: (..., num_feats)."""
    return _sine_features(pos[..., 0] * (2 * math.pi), num_feats, temperature)


def nerf_encoding(x: torch.Tensor, num_freqs: int = 6) -> torch.Tensor:
    """Goal: NeRF-style encoding of the ego-motion vector (official nerf_positional_encoding).

    Input: x (..., F). Output: (..., 2 * num_freqs * F): [sin(x), cos(x), sin(2x), cos(2x), ...]
    with frequencies 1, 2, 4, ... 2^(num_freqs - 1)."""
    freqs = 2.0 ** torch.linspace(0.0, num_freqs - 1, num_freqs, dtype=x.dtype, device=x.device)
    parts = []
    for f in freqs:
        parts += [torch.sin(x * f), torch.cos(x * f)]
    return torch.cat(parts, dim=-1)


class MLN(nn.Module):
    """Motion-aware layer norm: LayerNorm(x) scaled and shifted by an MLP of a condition c."""

    def __init__(self, c_dim: int, f_dim: int = 256):
        super().__init__()
        self.reduce = nn.Sequential(nn.Linear(c_dim, f_dim), nn.ReLU())
        self.gamma = nn.Linear(f_dim, f_dim)
        self.beta = nn.Linear(f_dim, f_dim)
        self.ln = nn.LayerNorm(f_dim, elementwise_affine=False)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        c = self.reduce(c)
        return self.gamma(c) * self.ln(x) + self.beta(c)


class SEGate(nn.Module):
    """x * sigmoid(MLP(x_se)): the image feature gates its position embedding (SELayer_Linear)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv_reduce = nn.Linear(channels, channels)
        self.conv_expand = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, x_se: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.conv_expand(torch.relu(self.conv_reduce(x_se))))


def feature_centers(height: int, width: int, stride: int, device) -> torch.Tensor:
    """Goal: pixel centre of each feature cell, as the official `locations` then x pad size.

    Inputs: feature map size (cells), stride (px per cell). Output: (height, width, 2) float32,
    (u, v) in input-image pixels: (k * stride + stride // 2). Computed through the official
    normalize-then-rescale steps so the float rounding matches."""
    pad_h, pad_w = height * stride, width * stride
    xs = (
        torch.arange(0, stride * width, stride, dtype=torch.float32, device=device) + stride // 2
    ) / pad_w
    ys = (
        torch.arange(0, stride * height, stride, dtype=torch.float32, device=device) + stride // 2
    ) / pad_h
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx * pad_w, yy * pad_h), dim=-1)
