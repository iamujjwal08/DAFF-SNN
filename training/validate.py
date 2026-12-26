import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def predict(model, dataset, batch_size: int):
    """Return (labels, probabilities, mean BCE, average spike probability)."""
    model.eval()
    ys, ps, spikes, loss = [], [], [], 0.0
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        z = model(x)
        loss += float(torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum"))
        ys.append(y.numpy())
        ps.append(torch.sigmoid(z).numpy())
        spikes.append(model.spike_probability() * len(y))
    y, p = np.concatenate(ys), np.concatenate(ps)
    return y.astype(int), p, loss / len(y), float(sum(spikes) / len(y))
