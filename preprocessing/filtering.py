"""Zero-phase Butterworth band-pass in second-order sections."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(x: np.ndarray, sfreq: float, low: float, high: float, order: int = 4) -> np.ndarray:
    if not 0 < low < high < sfreq / 2:
        raise ValueError("invalid band edges")
    sos = butter(order, [low, high], btype="bandpass", fs=sfreq, output="sos")
    padlen = min(x.shape[1] - 1, int(3 * sfreq / low))   # default padding is too short for 0.1 Hz
    out = np.empty(x.shape, dtype=np.float32)
    for c in range(x.shape[0]):                 # channel-by-channel keeps memory low
        out[c] = sosfiltfilt(sos, x[c].astype(np.float64), padlen=padlen)
    return out
