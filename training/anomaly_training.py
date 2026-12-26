"""Fit an unsupervised outlier model to DAFF-SNN embeddings.

IsolationForest learns the distribution of the training simulations. Its output
is an outlier score, NOT a seizure probability or clinical seizure prediction.
"""
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


def fit_anomaly_detector(train_features: np.ndarray, cfg: dict, output_path):
    if train_features.ndim != 2 or len(train_features) < 10:
        raise ValueError("Need at least 10 training feature vectors.")
    acfg = cfg["anomaly"]
    detector = IsolationForest(
        n_estimators=200,
        contamination=float(acfg["contamination"]),
        random_state=int(acfg["random_state"]),
        n_jobs=-1
    )
    detector.fit(train_features)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, output_path)
    return detector


def score_anomalies(detector, features: np.ndarray) -> np.ndarray:
    # sklearn decision_function: lower = more unusual. Negate so higher = more anomalous.
    return -detector.decision_function(features)
