"""Feature extraction and descriptive analysis for DAFF-SNN embeddings."""
from pathlib import Path
import numpy as np
import pandas as pd

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from training.self_supervised import to_model_input, embedding_from_forward


@torch.no_grad()
def extract_features(model, windows, cfg, device, batch_size=8):
    model.eval()
    all_features = []
    for start in range(0, len(windows), batch_size):
        batch = torch.from_numpy(
            windows[start:start + batch_size].astype(np.float32)
        ).to(device)
        x = to_model_input(batch, int(cfg["data"]["time_steps"]))
        # The hook captures the dense.lif2 representation during this forward pass.
        z = embedding_from_forward(model, x)
        all_features.append(z.detach().cpu().numpy())
    if not all_features:
        raise ValueError("No windows available for feature extraction.")
    return np.concatenate(all_features, axis=0)


def save_feature_outputs(features, metadata, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "daff_snn_features.npy", features)
    df = pd.DataFrame(metadata)
    df.to_csv(output_dir / "window_metadata.csv", index=False)

    summary = pd.DataFrame({
        "feature_index": np.arange(features.shape[1]),
        "mean": features.mean(axis=0),
        "std": features.std(axis=0),
        "min": features.min(axis=0),
        "max": features.max(axis=0)
    })
    summary.to_csv(output_dir / "feature_summary.csv", index=False)

    # PCA-like 2D view via SVD; descriptive only, not a classifier.
    centered = features - features.mean(axis=0, keepdims=True)
    if len(features) >= 2 and features.shape[1] >= 2:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        xy = centered @ vt[:2].T
        plt.figure(figsize=(8, 6))
        plt.scatter(xy[:, 0], xy[:, 1], s=12, alpha=0.7)
        plt.title("DAFF-SNN embedding projection (SVD)")
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.tight_layout()
        plt.savefig(output_dir / "feature_projection.png", dpi=180)
        plt.close()
