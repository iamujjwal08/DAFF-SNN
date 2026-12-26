import numpy as np
import torch
from torch.utils.data import Sampler, WeightedRandomSampler


class BalancedBatchSampler(Sampler):
    """Every batch holds round(batch_size * pos_fraction) positives (at least 1 of each class)."""

    def __init__(self, labels, batch_size: int, pos_fraction: float = 0.25, seed: int = 0):
        labels = np.asarray(labels)
        self.pos, self.neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        if batch_size < 2 or not len(self.pos) or not len(self.neg):
            raise ValueError("need batch_size >= 2 and both classes")
        self.k = min(batch_size - 1, max(1, round(batch_size * pos_fraction)))
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0
        self.n_batches = int(np.ceil(len(self.neg) / (batch_size - self.k)))

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        need_n = self.n_batches * (self.batch_size - self.k)
        need_p = self.n_batches * self.k
        neg = np.concatenate([rng.permutation(self.neg) for _ in range(need_n // len(self.neg) + 1)])
        pos = np.concatenate([rng.permutation(self.pos) for _ in range(need_p // len(self.pos) + 1)])
        for b in range(self.n_batches):
            n = self.batch_size - self.k
            batch = np.concatenate([pos[b * self.k:(b + 1) * self.k], neg[b * n:(b + 1) * n]])
            yield rng.permutation(batch).tolist()


def weighted_sampler(labels, seed: int = 0):
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2)
    if (counts == 0).any():
        raise ValueError("need both classes")
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(1.0 / counts[labels]), len(labels), True, generator=g)
