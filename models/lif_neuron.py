"""LIF neuron (paper eq. 1-3) with arctangent surrogate gradient (eq. 21).

Eq. 20 as printed does not equal the derivative of eq. 21; the true derivative
alpha / (2 (1 + (pi/2 alpha x)^2)) is used here."""
import math
import torch
from torch import nn


class ATanSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,), a = ctx.saved_tensors, ctx.alpha
        return grad * a / 2 / (1 + (math.pi / 2 * a * x) ** 2), None


class LIF(nn.Module):
    """Input [B, T, ...]. Membrane state runs over T and starts at zero for every sample."""

    def __init__(self, threshold=1.0, v_reset=0.0, beta=0.5, alpha=2.0):
        super().__init__()
        self.threshold, self.v_reset, self.beta, self.alpha = threshold, v_reset, beta, alpha
        self.spikes, self.neuron_steps = 0.0, 0

    def forward(self, x):
        if x.dim() < 3:
            raise ValueError(f"LIF expects [B, T, ...], got {tuple(x.shape)}")
        h = torch.zeros_like(x[:, 0])
        out = []
        for t in range(x.shape[1]):
            u = h + x[:, t]
            s = ATanSpike.apply(u - self.threshold, self.alpha)
            h = self.v_reset * s + self.beta * u * (1 - s)
            out.append(s)
        y = torch.stack(out, dim=1)
        self.spikes, self.neuron_steps = float(y.detach().sum()), y.numel()
        return y


def per_step(module, x):
    """Apply an ordinary layer to every time step: [B, T, ...] -> [B, T, ...]."""
    y = module(x.flatten(0, 1))
    return y.unflatten(0, x.shape[:2])
