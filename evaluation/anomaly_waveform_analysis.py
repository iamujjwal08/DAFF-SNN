"""
Visual validation of Isolation Forest anomaly candidates in synthetic EEG.

Default project layout:
    data/denoised_mat/Denoised_Data_TVD.mat
    results/synthetic_daff_snn/anomaly_scores/anomaly_scores.csv
    results/synthetic_daff_snn/features/window_metadata.csv

Run from the project root:
    python evaluation/anomaly_waveform_analysis.py

Optional:
    python evaluation/anomaly_waveform_analysis.py --mat path/to/Denoised_Data_TVD.mat
    python evaluation/anomaly_waveform_analysis.py --channels 19 --max-normal 1

The script plots each flagged window against an unflagged reference window.
It uses sample indices, not seconds, because the synthetic dataset's sampling
frequency has not been supplied. A plotted anomaly is an outlier candidate,
not a confirmed seizure or clinically abnormal event.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot flagged synthetic EEG windows against unflagged references."
    )
    parser.add_argument(
        "--mat",
        type=Path,
        default=Path("results/denoised_mat/Denoised_Data_TVD.mat"),
        help="MAT file containing sim1_denoised ... simN_denoised.",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("results/synthetic_daff_snn/anomaly_scores/anomaly_scores.csv"),
        help="CSV containing anomaly scores and outlier flags.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("results/synthetic_daff_snn/features/window_metadata.csv"),
        help="CSV containing window metadata.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/synthetic_daff_snn/anomaly_waveforms"),
        help="Directory in which plots and the comparison CSV are saved.",
    )
    parser.add_argument("--channels", type=int, default=19)
    parser.add_argument("--prefix", default="sim")
    parser.add_argument("--suffix", default="_denoised")
    parser.add_argument(
        "--max-normal",
        type=int,
        default=1,
        help="Number of unflagged reference windows to plot per flagged window (default: 1).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="Output image resolution.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    """Resolve a relative path against the current working directory."""
    return path if path.is_absolute() else Path.cwd() / path


def load_signal(mat_data: dict, simulation: int, prefix: str, suffix: str,
                expected_channels: int) -> np.ndarray:
    variable = f"{prefix}{simulation}{suffix}"
    if variable not in mat_data:
        raise KeyError(
            f"MAT variable '{variable}' was not found. "
            "Check --prefix/--suffix and the MAT file contents."
        )

    signal = np.asarray(mat_data[variable], dtype=np.float64)
    signal = np.squeeze(signal)

    if signal.ndim != 2:
        raise ValueError(
            f"{variable} must be a 2D channels-by-samples or samples-by-channels "
            f"array; received shape {signal.shape}."
        )

    # Convert to [channels, samples].
    if signal.shape[0] == expected_channels:
        pass
    elif signal.shape[1] == expected_channels:
        signal = signal.T
    else:
        raise ValueError(
            f"{variable} has shape {signal.shape}; neither dimension matches "
            f"--channels={expected_channels}."
        )

    if not np.isfinite(signal).all():
        raise ValueError(f"{variable} contains NaN or infinite values.")

    return signal


def validate_tables(scores: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    required_scores = {
        "simulation", "start_sample", "end_sample_exclusive",
        "window_samples", "anomaly_score", "outlier_flag"
    }
    required_metadata = {
        "simulation", "start_sample", "end_sample_exclusive", "window_samples"
    }

    missing_scores = required_scores - set(scores.columns)
    missing_metadata = required_metadata - set(metadata.columns)

    if missing_scores:
        raise ValueError(f"Anomaly CSV is missing columns: {sorted(missing_scores)}")
    if missing_metadata:
        raise ValueError(f"Metadata CSV is missing columns: {sorted(missing_metadata)}")

    keys = ["simulation", "start_sample", "end_sample_exclusive"]
    merged = scores.merge(
        metadata,
        on=keys,
        how="left",
        suffixes=("_score", "_metadata"),
        indicator=True,
        validate="one_to_one",
    )

    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(
            f"{unmatched} anomaly-score rows did not match window metadata. "
            "Check that both CSVs came from the same pipeline run."
        )

    merged = merged.drop(columns="_merge")
    merged["outlier_flag"] = merged["outlier_flag"].astype(int)
    return merged


def choose_reference(flagged_row: pd.Series, all_rows: pd.DataFrame) -> pd.Series:
    """Prefer an unflagged window from the same simulation."""
    normal = all_rows[all_rows["outlier_flag"] == 0].copy()
    if normal.empty:
        raise ValueError("No unflagged windows are available as references.")

    same_sim = normal[normal["simulation"] == flagged_row["simulation"]]
    if not same_sim.empty:
        # If multiple same-simulation references exist, choose the one closest
        # to the median normal anomaly score.
        target = normal["anomaly_score"].median()
        return same_sim.iloc[(same_sim["anomaly_score"] - target).abs().argmin()]

    # Fallback: choose a normal window with a score near the normal median.
    target = normal["anomaly_score"].median()
    return normal.iloc[(normal["anomaly_score"] - target).abs().argmin()]


def extract_window(mat_data: dict, row: pd.Series, args: argparse.Namespace) -> np.ndarray:
    simulation = int(row["simulation"])
    signal = load_signal(
        mat_data, simulation, args.prefix, args.suffix, args.channels
    )
    start = int(row["start_sample"])
    end = int(row["end_sample_exclusive"])

    if start < 0 or end <= start or end > signal.shape[1]:
        raise ValueError(
            f"Invalid window [{start}:{end}] for simulation {simulation}, "
            f"which has {signal.shape[1]} samples."
        )

    window = signal[:, start:end]
    expected = end - start
    if window.shape[1] != expected:
        raise ValueError(
            f"Simulation {simulation} window [{start}:{end}] contains "
            f"{window.shape[1]} samples, expected {expected}."
        )
    return window


def plot_pair(flagged: np.ndarray, normal: np.ndarray,
              flagged_row: pd.Series, normal_row: pd.Series,
              output_path: Path, dpi: int) -> None:
    channels, samples = flagged.shape
    if normal.shape[0] != channels:
        raise ValueError("Flagged and reference windows have different channel counts.")

    fig, axes = plt.subplots(
        channels, 1, figsize=(15, max(12, channels * 1.15)),
        sharex=True, constrained_layout=True
    )
    if channels == 1:
        axes = [axes]

    x_flag = np.arange(flagged.shape[1])
    x_normal = np.arange(normal.shape[1])

    for ch, ax in enumerate(axes):
        ax.plot(
            x_flag, flagged[ch], linewidth=0.8,
            label="Flagged window" if ch == 0 else None
        )
        ax.plot(
            x_normal, normal[ch], linewidth=0.8, alpha=0.75,
            label="Unflagged reference" if ch == 0 else None
        )
        ax.set_ylabel(f"Ch {ch + 1}", rotation=0, labelpad=24, va="center")
        ax.grid(True, alpha=0.25)

    sim_f = int(flagged_row["simulation"])
    start_f = int(flagged_row["start_sample"])
    end_f = int(flagged_row["end_sample_exclusive"])
    score = float(flagged_row["anomaly_score"])

    sim_n = int(normal_row["simulation"])
    start_n = int(normal_row["start_sample"])
    end_n = int(normal_row["end_sample_exclusive"])

    fig.suptitle(
        f"Flagged Sim {sim_f} [{start_f}:{end_f}] | "
        f"score={score:.6f}\n"
        f"Reference Sim {sim_n} [{start_n}:{end_n}] — "
        "waveforms shown in sample units",
        fontsize=12
    )
    axes[-1].set_xlabel("Sample within window (sampling frequency not specified)")
    axes[0].legend(loc="upper right")
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()

    mat_path = resolve_path(args.mat)
    scores_path = resolve_path(args.scores)
    metadata_path = resolve_path(args.metadata)
    output_dir = resolve_path(args.output)

    for path in (mat_path, scores_path, metadata_path):
        if not path.exists():
            print(f"ERROR: File not found: {path}", file=sys.stderr)
            return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading MAT file: {mat_path}")
    try:
        mat_data = loadmat(mat_path)
    except NotImplementedError:
        print(
            "ERROR: This MAT file may be MATLAB v7.3/HDF5. "
            "Convert it to v7 or adapt the loader to h5py.",
            file=sys.stderr
        )
        return 1

    scores = pd.read_csv(scores_path)
    metadata = pd.read_csv(metadata_path)
    rows = validate_tables(scores, metadata)

    flagged = rows[rows["outlier_flag"] == 1].copy()
    normal = rows[rows["outlier_flag"] == 0].copy()

    if flagged.empty:
        print("No flagged windows found. No comparison plots were generated.")
        return 0
    if normal.empty:
        print("ERROR: No unflagged windows available for comparison.", file=sys.stderr)
        return 1

    flagged = flagged.sort_values("anomaly_score", ascending=False)
    report_rows = []

    print(f"Matched windows: {len(rows)}")
    print(f"Flagged windows: {len(flagged)}")
    print(f"Unflagged windows: {len(normal)}")
    print(f"Saving plots to: {output_dir}")

    for rank, (_, flagged_row) in enumerate(flagged.iterrows(), start=1):
        reference_row = choose_reference(flagged_row, rows)

        flagged_window = extract_window(mat_data, flagged_row, args)
        normal_window = extract_window(mat_data, reference_row, args)

        filename = (
            f"anomaly_rank_{rank:02d}_sim_{int(flagged_row['simulation']):02d}"
            f"_start_{int(flagged_row['start_sample'])}.png"
        )
        plot_pair(
            flagged_window, normal_window,
            flagged_row, reference_row,
            output_dir / filename, args.dpi
        )

        report_rows.append({
            "anomaly_rank": rank,
            "flagged_simulation": int(flagged_row["simulation"]),
            "flagged_start_sample": int(flagged_row["start_sample"]),
            "flagged_end_sample_exclusive": int(flagged_row["end_sample_exclusive"]),
            "anomaly_score": float(flagged_row["anomaly_score"]),
            "reference_simulation": int(reference_row["simulation"]),
            "reference_start_sample": int(reference_row["start_sample"]),
            "reference_end_sample_exclusive": int(reference_row["end_sample_exclusive"]),
            "reference_anomaly_score": float(reference_row["anomaly_score"]),
            "reference_selection": (
                "same simulation" if int(reference_row["simulation"]) ==
                int(flagged_row["simulation"]) else "global normal-median fallback"
            ),
            "plot_file": filename,
        })

        print(
            f"[{rank}/{len(flagged)}] Sim {int(flagged_row['simulation'])}, "
            f"samples {int(flagged_row['start_sample'])}:"
            f"{int(flagged_row['end_sample_exclusive'])}, "
            f"score={float(flagged_row['anomaly_score']):.6f}; "
            f"reference Sim {int(reference_row['simulation'])}"
        )

    report_path = output_dir / "anomaly_waveform_comparison.csv"
    pd.DataFrame(report_rows).to_csv(report_path, index=False)

    print("\nCompleted.")
    print(f"Plots: {output_dir}")
    print(f"Comparison table: {report_path}")
    print(
        "Reminder: these are statistical outlier candidates, not confirmed "
        "seizures or clinically validated abnormalities."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
