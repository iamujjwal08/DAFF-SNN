"""Spike encoders. Parameter counts for 22 channels: DS 594 and Conv 1496 (as in paper Fig. 6)."""
import torch
from torch import nn
from models.lif_neuron import LIF, per_step


class DSEncoder(nn.Module):
    def __init__(self, channels, lif_kw):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv1d(channels, channels, 1, bias=False),
            nn.BatchNorm1d(channels))
        self.lif = LIF(**lif_kw)

    def forward(self, x):
        return self.lif(per_step(self.net, x))


class ConvEncoder(nn.Module):
    def __init__(self, channels, lif_kw):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(channels, channels, 3, padding=1, bias=False),
                                 nn.BatchNorm1d(channels))
        self.lif = LIF(**lif_kw)

    def forward(self, x):
        return self.lif(per_step(self.net, x))


class PoissonEncoder(nn.Module):
    """Bernoulli spikes; rate = min-max scaled amplitude per window and channel. Stochastic."""

    def forward(self, x):
        lo = x.amin(dim=(1, 3), keepdim=True)
        hi = x.amax(dim=(1, 3), keepdim=True)
        return torch.bernoulli((x - lo) / (hi - lo + 1e-6))


def build_encoder(kind, channels, lif_kw):
    if kind == "ds":
        return DSEncoder(channels, lif_kw)
    if kind == "conv":
        return ConvEncoder(channels, lif_kw)
    if kind == "poisson":
        return PoissonEncoder()
    raise ValueError(f"unknown encoder {kind}")
