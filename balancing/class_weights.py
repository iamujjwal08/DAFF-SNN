import numpy as np


def positive_weight(train_labels) -> float:
    """N_neg / N_pos, from TRAINING labels only."""
    y = np.asarray(train_labels)
    pos = int((y == 1).sum())
    if pos == 0:
        raise ValueError("no seizure windows in the training set")
    return (len(y) - pos) / pos
