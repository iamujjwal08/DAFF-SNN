"""SYNTHETIC CHB-like EDFs for code testing only. Scores on this data mean nothing."""
import mne
import numpy as np


def make(raw_dir, channels, subjects=4, files=3, seconds=200, fs=256):
    rng = np.random.default_rng(0)
    for s in range(1, subjects + 1):
        pid = f"chb{s:02d}"
        d = raw_dir / pid
        d.mkdir(parents=True, exist_ok=True)
        lines = [f"Data Sampling Rate: {fs} Hz", ""]
        for f in range(1, files + 1):
            x = rng.normal(0, 20e-6, (len(channels), seconds * fs))
            lines += [f"File Name: {pid}_{f:02d}.edf"]
            if f <= 3:
                a, b = 60, 90
                t = np.arange((b - a) * fs) / fs
                x[:, a * fs:b * fs] += 60e-6 * np.sin(2 * np.pi * 4 * t)
                lines += ["Number of Seizures in File: 1", f"Seizure Start Time: {a} seconds",
                          f"Seizure End Time: {b} seconds", ""]
            else:
                lines += ["Number of Seizures in File: 0", ""]
            info = mne.create_info(list(channels), fs, "eeg")
            mne.export.export_raw(d / f"{pid}_{f:02d}.edf", mne.io.RawArray(x, info, verbose="ERROR"),
                                  fmt="edf", overwrite=True, verbose="ERROR")
        (d / f"{pid}-summary.txt").write_text("\n".join(lines))
