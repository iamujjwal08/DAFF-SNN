"""Training-only EEG window augmentation. Input shape: [T, C, L]."""
import torch


def augment_window(x: torch.Tensor, noise_std: float = 0.015,
                   scale_min: float = 0.95, scale_max: float = 1.05) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected [T,C,L], got {tuple(x.shape)}")
    y = x.clone()
    if torch.rand(()) < 0.5:
        y = y + torch.randn_like(y) * noise_std
    if torch.rand(()) < 0.5:
        y = y * (scale_min + (scale_max-scale_min)*torch.rand((), device=y.device))
    if torch.rand(()) < 0.35:
        channel_scale = scale_min + (scale_max-scale_min)*torch.rand(
            1, y.shape[1], 1, device=y.device)
        y = y * channel_scale
    # Small non-wrapping temporal displacement is avoided because it can alter labels.
    return y
