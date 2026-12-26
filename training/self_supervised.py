"""Self-supervised contrastive training for the existing DAFF-SNN.

No seizure labels are used. The embedding is the mean over time of the
existing DAFF-SNN dense.lif2 output (100 dimensions with the supplied model).
"""
from __future__ import annotations

import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models.daff_snn import DAFFSNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class WindowDataset(Dataset):
    def __init__(self, windows: np.ndarray):
        # [N, C, samples]
        self.windows = torch.from_numpy(windows.astype(np.float32))

    def __len__(self):
        return len(self.windows)

    @staticmethod
    def augment(x: torch.Tensor) -> torch.Tensor:
        # x: [C, N]. Conservative signal-level augmentation.
        scale = torch.empty((x.shape[0], 1), dtype=x.dtype).uniform_(0.9, 1.1)
        noise = torch.randn_like(x) * (0.02 * x.std().clamp_min(1e-6))
        y = x * scale + noise
        # Randomly mask a short temporal segment; no labels are introduced.
        if x.shape[-1] >= 20 and torch.rand(()) < 0.5:
            width = max(1, int(0.05 * x.shape[-1]))
            start = int(torch.randint(0, x.shape[-1] - width + 1, (1,)))
            y[:, start:start + width] = 0
        return y

    def __getitem__(self, idx):
        x = self.windows[idx]
        return self.augment(x), self.augment(x)


def to_model_input(x: torch.Tensor, time_steps: int) -> torch.Tensor:
    # [B,C,N] -> [B,T,C,L], preserving temporal order.
    b, c, n = x.shape
    if n % time_steps:
        raise ValueError(f"{n} samples cannot be evenly divided into {time_steps} time steps")
    length = n // time_steps
    return x.reshape(b, c, time_steps, length).permute(0, 2, 1, 3).contiguous()


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    if z1.shape[0] < 2:
        raise ValueError("Contrastive training needs batch size >= 2.")
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    logits = (z @ z.T) / temperature
    n = z1.shape[0]
    logits.fill_diagonal_(-1e9)
    targets = torch.cat([torch.arange(n, 2*n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(logits, targets)


def make_model(model_cfg: dict, channels: int, step_len: int) -> DAFFSNN:
    return DAFFSNN(model_cfg, channels=channels, step_len=step_len)




def embedding_from_forward(model, x):
    captured_fc2 = []

    # Capture continuous FC2 output before LIF2
    handle = model.dense.fc2.register_forward_hook(
        lambda module, inputs, output:
            captured_fc2.append(output)
    )

    try:
        _ = model(x)
    finally:
        handle.remove()

    if not captured_fc2:
        raise RuntimeError("FC2 output was not captured.")

    # FC2 output: [B*T, 100]
    batch_size = x.shape[0]
    time_steps = x.shape[1]

    # Restore dimensions: [B, T, 100]
    fc2_output = captured_fc2[-1].reshape(
        batch_size,
        time_steps,
        -1
    )

    # Temporal average: [B, 100]
    features = fc2_output.mean(dim=1)

    if features.ndim != 2:
        raise RuntimeError(
            f"Expected 2D embeddings, got {features.shape}"
        )

    if not torch.isfinite(features).all():
        raise RuntimeError("Non-finite FC2 features detected.")

    return features




def train_self_supervised(model, windows, cfg, device, checkpoint_path):
    train_cfg = cfg["training"]
    dataset = WindowDataset(windows)
    batch_size = max(2, int(train_cfg["batch_size"]))
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=int(train_cfg.get("num_workers", 0))
    )
    if len(loader) == 0:
        raise ValueError("Not enough windows for one contrastive batch. Reduce batch_size.")

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"])
    )
    history = []

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        losses = []
        for view1, view2 in loader:
            view1 = to_model_input(view1.to(device), cfg["data"]["time_steps"])
            view2 = to_model_input(view2.to(device), cfg["data"]["time_steps"])
            optimizer.zero_grad(set_to_none=True)
            z1 = embedding_from_forward(model, view1)
            z2 = embedding_from_forward(model, view2)
            loss = nt_xent(z1, z2, float(train_cfg["temperature"]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        mean_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "contrastive_loss": mean_loss})
        print(f"Epoch {epoch:03d}/{train_cfg['epochs']} | contrastive_loss={mean_loss:.6f}")

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "history": history,
        "model_config": cfg["model"],
        "channels": int(cfg["data"]["channels"]),
        "time_steps": int(cfg["data"]["time_steps"]),
        "samples_per_step": int(cfg["data"]["samples_per_step"]),
        "embedding": "mean over time of model.dense.lif2 output"
    }, checkpoint_path)
    return history
