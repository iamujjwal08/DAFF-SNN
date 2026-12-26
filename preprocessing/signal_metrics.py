"""RMS, MSE/RMSE (raw vs filtered) and a residual-based SNR estimate.

CHB-MIT has no artefact-free reference, so none of these is a true denoising SNR or
reconstruction error. RMSC is not defined in the DAFF-SNN paper and is not computed."""
import numpy as np


def rms(x, axis=-1):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))


def mse(x, y, axis=-1):
    return np.mean(np.square(np.asarray(x, np.float64) - y), axis=axis)


def residual_snr_db(raw, filtered, axis=-1):
    """10 log10( var(filtered) / var(raw - filtered) ). The residual is not pure noise."""
    sig = np.var(np.asarray(filtered, np.float64), axis=axis)
    res = np.var(np.asarray(raw, np.float64) - filtered, axis=axis)
    return 10 * np.log10((sig + 1e-12) / (res + 1e-12))


def recording_metrics(raw, filt, mask, channels, patient, recording) -> list:
    """One row per channel and segment class (mask marks ictal samples)."""
    rows = []
    for cls, m in (("all", slice(None)), ("seizure", mask), ("non_seizure", ~mask)):
        if cls != "all" and not m.any():
            continue
        for c, name in enumerate(channels):
            r, f = raw[c][m], filt[c][m]
            e = float(mse(r, f))
            rows.append(dict(patient=patient, recording=recording, channel=name, segment=cls,
                             n_samples=int(r.size), rms_raw_uv=float(rms(r)),
                             rms_filtered_uv=float(rms(f)), mse_raw_vs_filtered=e,
                             rmse_raw_vs_filtered=e ** 0.5,
                             residual_snr_db=float(residual_snr_db(r, f))))
    return rows
