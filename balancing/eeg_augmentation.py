"""Conservative augmentation on normalised training windows (C x N)."""
import torch


def augment(x: torch.Tensor) -> torch.Tensor:
    x = x.clone()
    if torch.rand(()) < 0.5:                                   # noise, sd 0.01-0.05
        x += torch.randn_like(x) * (0.01 + 0.04 * torch.rand(()))
    if torch.rand(()) < 0.5:                                   # global scale +-10 %
        x *= 0.9 + 0.2 * torch.rand(())
    if torch.rand(()) < 0.5:                                   # per-channel scale +-5 %
        x *= 0.95 + 0.1 * torch.rand(x.shape[0], 1)
    if torch.rand(()) < 0.3:                                   # shift <= 0.25 s (wraps around)
        x = torch.roll(x, int(torch.randint(-64, 65, ())), dims=-1)
    if torch.rand(()) < 0.3:                                   # mask <= 0.5 s
        n = int(torch.randint(1, 129, ()))
        s = int(torch.randint(0, max(1, x.shape[-1] - n), ()))
        x[..., s:s + n] = 0
    return x
