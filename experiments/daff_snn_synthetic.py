"""End-to-end unlabeled synthetic EEG feature-learning + anomaly-scoring pipeline.

Run from project root:
    python experiments/daff_snn_synthetic.py --config config/synthetic_config.yaml

This script does not train a seizure classifier and does not produce seizure labels.
"""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import scipy.io as sio
import torch
import yaml

from models.daff_snn import DAFFSNN
from training.self_supervised import set_seed, train_self_supervised
from training.anomaly_training import fit_anomaly_detector, score_anomalies
from evaluation.feature_analysis import extract_features, save_feature_outputs
from evaluation.anomaly_evaluation import save_anomaly_results


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_windows(cfg, project_root):
    data_cfg = cfg["data"]
    mat_path = Path(data_cfg["mat_path"])
    if not mat_path.is_absolute():
        mat_path = project_root / mat_path
    if not mat_path.exists():
        raise FileNotFoundError(f"Denoised MAT file not found: {mat_path}")

    mat = sio.loadmat(mat_path)
    all_windows, metadata = [], []
    nwin = int(data_cfg["window_samples"])
    stride = int(data_cfg["stride_samples"])
    channels = int(data_cfg["channels"])
    max_per_sim = int(cfg["training"].get("max_windows_per_simulation", 0))

    for sim in range(1, int(data_cfg["simulations"]) + 1):
        key = f"{data_cfg['variable_prefix']}{sim}{data_cfg['variable_suffix']}"
        if key not in mat:
            raise KeyError(f"MAT variable missing: {key}")
        signal = np.asarray(mat[key], dtype=np.float32)
        if signal.ndim != 2:
            raise ValueError(f"{key} must be 2D; got {signal.shape}")
        if signal.shape[0] != channels and signal.shape[1] == channels:
            signal = signal.T
        if signal.shape[0] != channels:
            raise ValueError(f"{key}: expected {channels} channels, got {signal.shape}")
        if not np.isfinite(signal).all():
            raise ValueError(f"{key} contains NaN/Inf.")

        starts = list(range(0, signal.shape[1] - nwin + 1, stride))
        if max_per_sim > 0:
            starts = starts[:max_per_sim]
        for start in starts:
            all_windows.append(signal[:, start:start+nwin])
            metadata.append({
                "simulation": sim,
                "start_sample": start,
                "end_sample_exclusive": start + nwin,
                "window_samples": nwin
            })

    if not all_windows:
        raise ValueError(
            f"No complete {nwin}-sample windows found. Check signal lengths "
            "and window_samples in the YAML."
        )
    return np.stack(all_windows).astype(np.float32), metadata


def split_by_simulation(metadata, fraction, seed):
    sims = np.array(sorted({m["simulation"] for m in metadata}))
    rng = np.random.default_rng(seed)
    rng.shuffle(sims)
    n_train = max(1, min(len(sims)-1, int(round(len(sims) * fraction))))
    train_sims = set(sims[:n_train].tolist())
    train_idx = np.array([i for i, m in enumerate(metadata) if m["simulation"] in train_sims])
    all_idx = np.arange(len(metadata))
    return train_idx, all_idx, sorted(train_sims)


def normalize_from_training(windows, train_idx):
    # One mean/std per channel, fitted only on training simulations.
    train = windows[train_idx]
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    std = np.maximum(std, 1e-6)
    normalized = (windows - mean) / std
    return normalized.astype(np.float32), mean.reshape(-1), std.reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/synthetic_config.yaml")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg = load_config(cfg_path)
    set_seed(int(cfg["training"]["seed"]))

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cpu")  # CPU-safe default; YAML device is not trusted to assume GPU.
    print(f"Device: {device}")

    windows, metadata = load_windows(cfg, PROJECT_ROOT)
    train_idx, all_idx, train_sims = split_by_simulation(
        metadata,
        float(cfg["training"]["train_simulation_fraction"]),
        int(cfg["training"]["seed"])
    )
    normalized, norm_mean, norm_std = normalize_from_training(windows, train_idx)

    print(f"Loaded windows: {len(windows)}")
    print(f"Training simulations: {train_sims}")
    print(f"Training windows: {len(train_idx)}")
    print(f"Input windows: [N, {cfg['data']['channels']}, {cfg['data']['window_samples']}]")
    print("No sampling frequency was provided; windows are expressed in samples, not seconds.")

    output_root = PROJECT_ROOT / cfg["output"]["root"]
    feature_dir = output_root / "features"
    score_dir = output_root / "anomaly_scores"
    plot_dir = output_root / "plots"
    output_root.mkdir(parents=True, exist_ok=True)

    # Persist normalization so the exact transformation is reproducible.
    np.savez(output_root / "normalization_train_only.npz", mean=norm_mean, std=norm_std)

    time_steps = int(cfg["data"]["time_steps"])
    samples_per_step = int(cfg["data"]["samples_per_step"])
    if cfg["data"]["window_samples"] != time_steps * samples_per_step:
        raise ValueError("window_samples must equal time_steps * samples_per_step.")

    model = DAFFSNN(
        cfg["model"],
        channels=int(cfg["data"]["channels"]),
        step_len=samples_per_step
    )

    checkpoint = PROJECT_ROOT / cfg["output"]["checkpoint"]
    history = train_self_supervised(
        model, normalized[train_idx], cfg, device, checkpoint
    )
    with open(output_root / "self_supervised_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Extract embeddings for all windows. Model is the self-supervised DAFF-SNN.
    features = extract_features(
        model, normalized, cfg, device,
        batch_size=max(2, int(cfg["training"]["batch_size"]))
    )
    save_feature_outputs(features, metadata, feature_dir)

    detector_path = output_root / "isolation_forest.joblib"
    detector = fit_anomaly_detector(features[train_idx], cfg, detector_path)
    scores = score_anomalies(detector, features)
    summary = save_anomaly_results(scores, metadata, cfg, score_dir)

    with open(output_root / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "input_mat": str(cfg["data"]["mat_path"]),
            "window_samples": cfg["data"]["window_samples"],
            "stride_samples": cfg["data"]["stride_samples"],
            "channels": cfg["data"]["channels"],
            "time_steps": cfg["data"]["time_steps"],
            "samples_per_step": cfg["data"]["samples_per_step"],
            "train_simulations": train_sims,
            "total_windows": len(windows),
            "feature_shape": list(features.shape),
            "seizure_labels_used": False,
            "sampling_frequency_known": False,
            "summary": summary
        }, f, indent=2)

    print("\nPipeline completed.")
    print(f"Features: {feature_dir}")
    print(f"Anomaly scores: {score_dir}")
    print(f"Plots: {feature_dir} and {score_dir}")
    print("Interpretation: anomaly/outlier scores only; NOT seizure diagnoses.")


if __name__ == "__main__":
    main()
