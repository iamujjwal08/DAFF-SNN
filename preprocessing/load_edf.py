"""EDF loading with a fixed 22-channel bipolar montage."""
import logging
import re
import mne
import numpy as np

mne.set_log_level("ERROR")


class MissingChannels(ValueError):
    pass


def canonical(name: str) -> str:
    """Upper-case and strip MNE's duplicate suffix (T8-P8-0 -> T8-P8)."""
    name = name.strip().upper()
    return re.sub(r"^([A-Z]+\d*-[A-Z]+\d+)-\d$", r"\1", name)


def channel_indices(ch_names, wanted) -> list:
    first = {}
    for i, n in enumerate(ch_names):
        first.setdefault(canonical(n), i)        # duplicates: keep the first copy
    missing = [w for w in wanted if w.upper() not in first]
    if missing:
        raise MissingChannels(f"missing {missing}")
    return [first[w.upper()] for w in wanted]


def load_edf(path, wanted, sfreq: int):
    """Return (C x N array in microvolts, original channel names)."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    if int(round(raw.info["sfreq"])) != sfreq:
        raise ValueError(f"sampling rate {raw.info['sfreq']} != {sfreq}")
    idx = channel_indices(raw.ch_names, wanted)
    data = raw.get_data(picks=idx).astype(np.float32) * 1e6
    bad = ~np.isfinite(data)
    if bad.any():
        logging.warning("%s: %d non-finite samples set to 0", path, int(bad.sum()))
        data[bad] = 0.0
    return data, list(raw.ch_names)
