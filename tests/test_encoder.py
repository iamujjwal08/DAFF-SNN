import torch
from models.ds_encoder import build_encoder


def test_shapes_and_paper_parameter_counts():
    x = torch.randn(2, 32, 22, 80)
    count = {}
    for kind in ("ds", "conv", "poisson"):
        e = build_encoder(kind, 22, {})
        s = e(x)
        assert s.shape == x.shape and set(s.unique().tolist()) <= {0.0, 1.0}
        count[kind] = sum(p.numel() for p in e.parameters())
    assert count == {"ds": 594, "conv": 1496, "poisson": 0}
