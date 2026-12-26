import numpy as np
import torch
from torch.utils.data import Dataset
from balancing.eeg_augmentation import augment
from preprocessing.segmentation import to_time_steps


class EEGWindows(Dataset):
    """Returns ([T, C, L], label). Augmentation (training only) touches seizure windows only."""

    def __init__(self, store, indices, normalizer, time_steps, augment_prob: float = 0.0):
        self.store, self.indices = store, np.asarray(indices)
        self.norm, self.t, self.p = normalizer, time_steps, augment_prob

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        x = torch.from_numpy(self.norm.transform(self.store.window(j)).astype(np.float32))
        y = float(self.store.labels[j])
        if y == 1 and self.p > 0 and torch.rand(()) < self.p:
            x = augment(x)
        return to_time_steps(x, self.t).contiguous(), torch.tensor(y)
