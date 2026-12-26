"""Chooses how a raw recording is preprocessed before it is cached.

contaminated : raw EDF signal, no filtering, no denoising (artefacts left in)
tvd          : Total Variation Denoising only (preprocessing/tvd.py)
bandpass     : the existing preprocessing, 0.1-50 Hz zero-phase Butterworth (the paper's)
"""
import numpy as np
from preprocessing.filtering import bandpass
from preprocessing.tvd import tvd_eeg

MODES = ("contaminated", "tvd", "bandpass")


def apply_preprocessing(raw: np.ndarray, sfreq: float, d: dict) -> np.ndarray:
    mode = d.get("preprocessing", "bandpass")
    if mode == "contaminated":
        return raw.astype(np.float32, copy=True)
    if mode == "tvd":
        t = d["tvd"]
        return tvd_eeg(raw, t["lambda_scale"], t["mode"])
    if mode == "bandpass":
        return bandpass(raw, sfreq, *d["bandpass"], order=d["filter_order"])
    raise ValueError(f"data.preprocessing must be one of {MODES}, got {mode!r}")
