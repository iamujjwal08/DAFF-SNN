
import torch
from torch import nn

from models.lif_neuron import LIF, per_step


class DenseBlock(nn.Module):
    def __init__(self, in_features, units, dropout, lif_kw):
        super().__init__()

        self.fc1 = nn.Linear(in_features, units[0])
        self.fc2 = nn.Linear(units[0], units[1])

        self.lif1 = LIF(**lif_kw)
        self.lif2 = LIF(**lif_kw)

        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(units[1], 1)

    def forward(self, x):
        # Expected input: [batch, time, channels, samples]
        x = x.flatten(2)

        # First dense layer
        fc1_input = self.drop(per_step(self.fc1, x))
        x = self.lif1(fc1_input)

        # Second dense layer
        fc2_input = self.drop(per_step(self.fc2, x))
        x = self.lif2(fc2_input)

        # Classification output
        output = per_step(self.classifier, x)
        return output.mean(dim=1).squeeze(-1)
