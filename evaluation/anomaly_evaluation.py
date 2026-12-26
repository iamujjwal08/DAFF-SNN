"""Save and visualize unsupervised anomaly scores. No seizure metrics are computed."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_anomaly_results(scores, metadata, cfg, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    percentile = float(cfg["anomaly"]["threshold_percentile"])
    threshold = float(np.percentile(scores, percentile))
    flagged = scores >= threshold

    result = pd.DataFrame(metadata)
    result["anomaly_score"] = scores
    result["outlier_flag"] = flagged.astype(np.int8)
    result = result.sort_values("anomaly_score", ascending=False)
    result.to_csv(output_dir / "anomaly_scores.csv", index=False)

    plt.figure(figsize=(11, 5))
    plt.hist(scores, bins=40)
    plt.axvline(threshold, linestyle="--", label=f"{percentile:g}th percentile")
    plt.xlabel("Anomaly score (higher = more unusual)")
    plt.ylabel("Number of windows")
    plt.title("Unsupervised EEG anomaly-score distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "anomaly_score_distribution.png", dpi=180)
    plt.close()

    summary = {
        "windows_scored": int(len(scores)),
        "threshold_percentile": percentile,
        "anomaly_score_threshold": threshold,
        "windows_flagged": int(flagged.sum()),
        "flagged_fraction": float(flagged.mean()),
        "interpretation": (
            "Outlier flags indicate windows unusual relative to the fitted "
            "training-simulation distribution. They are not seizure labels."
        )
    }
    pd.Series(summary).to_json(output_dir / "anomaly_summary.json", indent=2)
    return summary
