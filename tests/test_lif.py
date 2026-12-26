import math
import torch
from models.lif_neuron import LIF, ATanSpike


def test_dynamics():
    x = torch.tensor([0.6, 0.6, 0.8, 0.0]).reshape(1, 4, 1)
    # U = 0.6, 0.9, 1.25 (spike, reset to 0), 0
    assert LIF()(x).flatten().tolist() == [0, 0, 1, 0]


def test_surrogate_is_derivative_of_eq21():
    x = torch.tensor([0.3], requires_grad=True)
    ATanSpike.apply(x, 2.0).sum().backward()
    assert math.isclose(x.grad.item(), 1 / (1 + (math.pi * 0.3) ** 2), rel_tol=1e-5)
