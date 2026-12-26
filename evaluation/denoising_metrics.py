"""Denoising metrics for (contaminated, denoised) channel pairs.

Always computed (no clean reference needed):
  rms_contaminated, rms_denoised         RMS = sqrt(mean(x^2))
  cf_contaminated, cf_denoised           Crest factor CF = max|x| / RMS
  cc                                     Pearson correlation between contaminated and denoised
  mse_difference, rmse_difference        mean((contaminated - denoised)^2) and its square root
  residual_snr_db                        10 log10( var(denoised) / var(contaminated - denoised) )
                                         RESIDUAL-BASED. The residual is whatever the method removed,
                                         not known noise, so this is NOT a true SNR.
Only with a clean reference (reference_metrics):
  rrmse                                  ||clean - denoised|| / ||clean||
  true_input_snr_db                      10 log10( sum clean^2 / sum (contaminated - clean)^2 )
  true_output_snr_db                     10 log10( sum clean^2 / sum (denoised - clean)^2 )
  snr_improvement_db                     output - input
RMS-C is deliberately NOT computed: no exact definition was supplied, and none is invented here.
"""
import numpy as np

EPS = 1e-12


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def crest_factor(x):
    r = rms(x)
    return float(np.max(np.abs(x)) / r) if r > 0 else float("nan")


def pearson(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def channel_metrics(con, den) -> dict:
    con, den = np.asarray(con, np.float64), np.asarray(den, np.float64)
    res = con - den
    mse = float(np.mean(res ** 2))
    return dict(rms_contaminated=rms(con), rms_denoised=rms(den), rms_residual=rms(res),
                cf_contaminated=crest_factor(con), cf_denoised=crest_factor(den),
                cc=pearson(con, den), mse_difference=mse, rmse_difference=mse ** 0.5,
                residual_snr_db=float(10 * np.log10((den.var() + EPS) / (res.var() + EPS))))


def reference_metrics(clean, con, den) -> dict:
    clean, con, den = (np.asarray(v, np.float64) for v in (clean, con, den))
    if not (clean.shape == con.shape == den.shape):
        raise ValueError("clean, contaminated and denoised must have the same shape")
    p = np.sum(clean ** 2)
    if p <= 0:
        raise ValueError("clean reference is all zero")
    snr_in = 10 * np.log10(p / (np.sum((con - clean) ** 2) + EPS))
    snr_out = 10 * np.log10(p / (np.sum((den - clean) ** 2) + EPS))
    return dict(rrmse=float(np.sqrt(np.sum((clean - den) ** 2) / p)), true_input_snr_db=float(snr_in),
                true_output_snr_db=float(snr_out), snr_improvement_db=float(snr_out - snr_in))


def evaluate(contaminated: dict, denoised: dict, clean: dict = None):
    """dicts name -> (C, N) arrays. Returns channel rows (list of dict)."""
    rows = []
    for name in contaminated:
        x, d = contaminated[name], denoised[name]
        if x.shape != d.shape:
            raise ValueError(f"{name}: shape changed {x.shape} -> {d.shape}")
        for c in range(x.shape[0]):
            r = dict(simulation=name, channel=c + 1, samples=x.shape[1], **channel_metrics(x[c], d[c]))
            if clean is not None and name in clean:
                r.update(reference_metrics(clean[name][c], x[c], d[c]))
            rows.append(r)
    return rows
