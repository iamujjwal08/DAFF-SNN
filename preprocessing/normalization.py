"""Per-channel z-score fitted on TRAINING windows only."""
import numpy as np


class ChannelNormalizer:
    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, store, indices, max_windows: int = 4000, seed: int = 0):
        indices = np.asarray(indices)
        if len(indices) > max_windows:          # streamed estimate from a random training subset
            indices = np.random.default_rng(seed).choice(indices, max_windows, replace=False)
        n, s, ss = 0, 0.0, 0.0
        for i in indices:
            w = store.window(i).astype(np.float64)
            n += w.shape[1]
            s = s + w.sum(1)
            ss = ss + (w * w).sum(1)
        mean = s / n
        self.mean = mean.astype(np.float32)
        self.std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-8)).astype(np.float32)
        return self

    def transform(self, x):
        if self.mean is None:
            raise RuntimeError("normalizer is not fitted")
        return (x - self.mean[:, None]) / self.std[:, None]

    def state(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, s):
        return cls(np.array(s["mean"], np.float32), np.array(s["std"], np.float32))
