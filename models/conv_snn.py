from torch import nn
from models.lif_neuron import LIF, per_step


class ConvSNNBlock(nn.Module):
    """MaxPool1d(2,2) -> Conv1d(3) -> BatchNorm1d -> LIF (eq. 5)."""

    def __init__(self, in_ch, out_ch, lif_kw):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool1d(2, 2), nn.Conv1d(in_ch, out_ch, 3, padding=1),
                                 nn.BatchNorm1d(out_ch))
        self.lif = LIF(**lif_kw)

    def forward(self, x):
        return self.lif(per_step(self.net, x))
