import os
from pathlib import Path
import torch


def save(path, state: dict) -> None:
    """Atomic write: an interrupted save never corrupts the previous checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load(path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)   # only load your own files
