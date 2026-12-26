"""Channel-attention SNN (eq. 6-7): binary mask W = LIF(BN(Conv(x))), X = W * x, then scaling.

Choices: BN before the LIF (otherwise the mask rarely fires); 'filtering' keeps zeros in place
(C' = C, so batches keep a fixed shape); 'scaling' is a 1x1 convolution + BN."""
from torch import nn
from models.lif_neuron import LIF, per_step


class ChannelAttention(nn.Module):
    def __init__(self, channels, kernel, lif_kw):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
                                  nn.BatchNorm1d(channels))
        self.lif = LIF(**lif_kw)
        self.scale = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.BatchNorm1d(channels))

    def forward(self, x):
        mask = self.lif(per_step(self.conv, x))
        return per_step(self.scale, mask * x)
