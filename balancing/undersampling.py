import numpy as np


def undersample(indices, labels, ratio: float, seed: int, extra_negatives=()):
    """Keep every positive, draw ratio x N_pos negatives (+ hard negatives). Data is untouched."""
    indices = np.asarray(indices)
    y = labels[indices]
    pos, neg = indices[y == 1], indices[y == 0]
    if not len(pos):
        raise ValueError("no positive windows to undersample against")
    hard = np.intersect1d(neg, np.asarray(extra_negatives, dtype=np.int64))
    pool = np.setdiff1d(neg, hard)
    want = max(0, min(len(pool), int(round(ratio * len(pos))) - len(hard)))
    chosen = np.random.default_rng(seed).choice(pool, want, replace=False)
    return np.sort(np.concatenate([pos, hard, chosen]))
