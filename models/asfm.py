"""Fusion modules: ASFM (eq. 12-14), concatenation and cross-attention baselines (Fig. 4)."""
import torch
from torch import nn
from models.lif_neuron import LIF, per_step
from models.temporal_attention import SpikingAttention


class _Generator(nn.Module):
    """Cat -> Conv1d -> Linear -> BatchNorm -> LIF."""

    def __init__(self, channels, length, lif_kw):
        super().__init__()
        self.conv = nn.Conv1d(2 * channels, channels, 3, padding=1)
        self.linear = nn.Linear(length, length)
        self.bn = nn.BatchNorm1d(channels)
        self.lif = LIF(**lif_kw)

    def forward(self, fc, ft):
        x = torch.cat([fc, ft], dim=2)                   # [B,T,2C,L]
        y = per_step(lambda z: self.bn(self.linear(self.conv(z))), x)
        return self.lif(y)


class ASFM(nn.Module):
    def __init__(self, channels, length, lif_kw):
        super().__init__()
        self.generator = _Generator(channels, length, lif_kw)

    def forward(self, fc, ft):
        if fc.shape != ft.shape:
            raise ValueError("branch outputs must have the same shape")
        w = self.generator(fc, ft)
        return fc * w + ft * (1 - w)                     # complementary binary selection


class CatFusion(_Generator):
    pass


class CrossFusion(nn.Module):
    """Q from temporal (z), K from channel (y), V from the concatenation (eq. 16-19)."""

    def __init__(self, channels, kernel, heads, dropout, lif_kw):
        super().__init__()
        self.attn = SpikingAttention(channels, channels, 2 * channels, channels, kernel, heads,
                                     dropout, lif_kw)

    def forward(self, fc, ft):
        return self.attn(ft, fc, torch.cat([fc, ft], dim=2))
