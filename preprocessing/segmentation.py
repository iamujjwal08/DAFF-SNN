"""Window index and seizure labels."""
import numpy as np


def window_starts(n_samples: int, win: int, stride: int) -> np.ndarray:
    if n_samples < win:
        return np.zeros(0, dtype=np.int64)
    return np.arange(0, n_samples - win + 1, stride, dtype=np.int64)


def label_windows(starts, win: int, sfreq: float, events, min_overlap: float) -> np.ndarray:
    """1 if the fraction of the window inside any seizure is >= min_overlap."""
    labels = np.zeros(len(starts), dtype=np.int8)
    if not len(starts):
        return labels
    t0 = np.asarray(starts) / sfreq
    t1 = t0 + win / sfreq
    overlap = np.zeros(len(starts))
    for onset, offset in events:
        overlap += np.clip(np.minimum(t1, offset) - np.maximum(t0, onset), 0, None)
    labels[overlap / (win / sfreq) >= min_overlap - 1e-9] = 1
    return labels


def to_time_steps(x, time_steps: int):
    """(..., C, N) -> (..., T, C, L) keeping order; trailing N % T samples are dropped."""
    step = x.shape[-1] // time_steps
    x = x[..., : step * time_steps]
    x = x.reshape(*x.shape[:-1], time_steps, step)
    return x.swapaxes(-3, -2)
