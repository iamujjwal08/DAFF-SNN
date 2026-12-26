"""All figures are drawn from computed values only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve
from evaluation.metrics import confusion


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def class_distribution(by_patient, total, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw=dict(width_ratios=[1, 3]))
    ax[0].bar(["non-seizure", "seizure"], [total["non_seizure_windows"], total["seizure_windows"]])
    ax[0].set_yscale("log")
    ax[0].set_title(f"seizure = {total['seizure_pct']:.2f} %")
    ax[1].bar([r["patient"] for r in by_patient], [r["seizure_pct"] for r in by_patient])
    ax[1].set_ylabel("seizure windows (%)")
    ax[1].tick_params(axis="x", rotation=90)
    _save(fig, path)


def signal_quality(df, fig_dir):
    allc = df[df.segment == "all"]
    for col, title, name in (("residual_snr_db", "residual-based SNR (dB, not true SNR)", "snr_distribution"),
                             ("mse_raw_vs_filtered", "MSE raw vs filtered (uV^2)", "mse_distribution")):
        fig, ax = plt.subplots()
        ax.hist(allc[col], bins=40)
        ax.set_xlabel(title)
        if name.startswith("mse"):
            ax.set_yscale("log")
        _save(fig, fig_dir / f"{name}.png")
    for level in ("patient", "channel"):
        g = allc.groupby(level)[["rms_raw_uv", "rms_filtered_uv"]].mean()
        fig, ax = plt.subplots(figsize=(12, 4))
        g.plot.bar(ax=ax)
        ax.set_ylabel("RMS (uV)")
        _save(fig, fig_dir / f"rms_by_{level}.png")


def raw_vs_filtered(raw, filt, sfreq, channel, path):
    t = np.arange(len(raw)) / sfreq
    fig, ax = plt.subplots(2, 1, figsize=(10, 4), sharex=True)
    ax[0].plot(t, raw, lw=0.6)
    ax[0].set_title(f"raw {channel} (uV)")
    ax[1].plot(t, filt, lw=0.6)
    ax[1].set_title("0.1-50 Hz filtered")
    _save(fig, path)


def training_curves(history, out):
    e = [h["epoch"] for h in history]
    for name, keys in (("loss_curve", ["train_loss", "val_loss"]),
                       ("accuracy_curve", ["train_accuracy", "val_accuracy"]),
                       ("precision_recall_f1", ["val_precision", "val_recall", "val_f1"])):
        fig, ax = plt.subplots()
        for k in keys:
            ax.plot(e, [h[k] for h in history], label=k)
        ax.set_xlabel("epoch")
        ax.legend()
        _save(fig, out / f"{name}.png")


def test_figures(y, p, thr, out):
    tp, tn, fp, fn = confusion(y, p, thr)
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots()
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="black" if v <= cm.max() / 2 else "white")
    ax.set_xticks([0, 1], ["non-seizure", "seizure"])
    ax.set_yticks([0, 1], ["non-seizure", "seizure"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    _save(fig, out / "confusion_matrix.png")
    if len(np.unique(y)) < 2:
        return
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    for name, x, v, xl, yl in (("roc_curve", fpr, tpr, "FPR", "TPR"),
                               ("pr_curve", rec, prec, "recall", "precision")):
        fig, ax = plt.subplots()
        ax.plot(x, v)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        _save(fig, out / f"{name}.png")


def patient_comparison(rows, path):
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(rows))
    for i, k in enumerate(("recall", "specificity", "f1")):
        ax.bar(x + (i - 1) * 0.27, [r[k] for r in rows], 0.27, label=k)
    ax.set_xticks(x, [r["fold"] for r in rows], rotation=90)
    ax.legend()
    _save(fig, path)


def comparison(rows, path, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(rows))
    for i, k in enumerate(("recall_mean", "precision_mean", "f1_mean", "pr_auc_mean")):
        ax.bar(x + (i - 1.5) * 0.2, [r[k] for r in rows], 0.2, label=k.replace("_mean", ""))
    ax.set_xticks(x, [str(r["variant"]) for r in rows])
    ax.set_title(title + " (held-out test)")
    ax.legend()
    _save(fig, path)
