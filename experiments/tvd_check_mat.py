"""Sanity-check TVD on Contaminated_Data.mat (54 simulated 19-channel recordings, keys simN_con).

The file has NO seizure labels and NO clean reference, so it cannot give seizure metrics or a true
denoising SNR. It is used only to see what TVD does to contaminated signals (RMS, total variation,
residual size) for a few lambda_scale values.
Usage: python experiments/tvd_check_mat.py path/to/Contaminated_Data.mat [out_dir]
"""
import csv
import re
import sys
from pathlib import Path
import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.tvd import noise_sigma, tvd_eeg      # noqa: E402


def main(mat, out="results/tvd_mat_check", scales=(0.5, 1.0, 2.0, 4.0)):
    m = sio.loadmat(mat)
    keys = sorted((k for k in m if re.fullmatch(r"sim\d+_con", k)), key=lambda k: int(k[3:-4]))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in keys:
        x = np.asarray(m[k], np.float64)
        sig = np.mean([noise_sigma(c) for c in x])
        for s in scales:
            d = tvd_eeg(x, s, "direct").astype(np.float64)
            res = x - d
            rows.append(dict(
                recording=k, channels=x.shape[0], samples=x.shape[1], lambda_scale=s,
                mean_noise_sigma=sig, rms_input=float(np.sqrt((x ** 2).mean())),
                rms_tvd=float(np.sqrt((d ** 2).mean())), rms_residual=float(np.sqrt((res ** 2).mean())),
                total_variation_input=float(np.abs(np.diff(x, axis=1)).sum(1).mean()),
                total_variation_tvd=float(np.abs(np.diff(d, axis=1)).sum(1).mean())))
    with (out / "tvd_on_contaminated_mat.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.asarray(m[keys[0]], np.float64)[0, :1000]
    fig, ax = plt.subplots(len(scales), 1, figsize=(9, 2 * len(scales)), sharex=True)
    for a, s in zip(ax, scales):
        a.plot(x, lw=.7, label="contaminated"); a.plot(tvd_eeg(x[None], s)[0], lw=1, label=f"TVD, lambda_scale={s}")
        a.legend(loc="upper right", fontsize=7)
    ax[-1].set_xlabel("sample (first channel, first 1000 samples of %s)" % keys[0]); fig.tight_layout()
    fig.savefig(out / "tvd_example.png", dpi=150)
    print(f"{len(keys)} recordings -> {out}")
    for s in scales:
        r = [x for x in rows if x["lambda_scale"] == s]
        print(f"lambda_scale {s}: mean RMS input {np.mean([a['rms_input'] for a in r]):.2f}, "
              f"TVD {np.mean([a['rms_tvd'] for a in r]):.2f}, residual {np.mean([a['rms_residual'] for a in r]):.2f}, "
              f"TV kept {100*np.mean([a['total_variation_tvd']/a['total_variation_input'] for a in r]):.1f}%")


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3]))
