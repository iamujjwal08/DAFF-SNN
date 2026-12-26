"""Turn a strategy name into (training indices, sampler settings, loss, augmentation flag)."""
from dataclasses import dataclass
import numpy as np
from balancing.class_weights import positive_weight
from balancing.undersampling import undersample

STRATEGIES = ("none", "weighted_bce", "focal", "balanced_sampler", "undersample", "augment", "combined")


@dataclass
class Plan:
    indices: np.ndarray
    balanced: bool
    augment: bool
    loss: str
    pos_weight: float
    alpha: float


def build_plan(cfg, labels, train_idx, hard=(), epoch: int = 0) -> Plan:
    c = cfg["imbalance"]
    name = c["strategy"]
    if name not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    idx = np.asarray(train_idx)
    if name in ("undersample", "combined"):      # negatives re-drawn every epoch
        idx = undersample(idx, labels, c["neg_pos_ratio"], cfg["train"]["seed"] + epoch, hard)
    pw = positive_weight(labels[train_idx])
    alpha = 1 - 1 / (1 + pw) if c["focal_alpha"] == "auto" else float(c["focal_alpha"])
    loss = {"weighted_bce": "weighted_bce", "focal": "focal"}.get(name, "bce")
    return Plan(idx, name in ("balanced_sampler", "combined"), name in ("augment", "combined"),
                loss, pw if loss == "weighted_bce" else 1.0, alpha)
