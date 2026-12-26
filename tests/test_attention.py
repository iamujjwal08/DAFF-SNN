import torch
from models.channel_attention import ChannelAttention
from models.temporal_attention import TemporalAttention


def test_branches_keep_shape():
    x = (torch.rand(2, 32, 22, 80) < 0.2).float()
    for m in (ChannelAttention(22, 3, {}), TemporalAttention(22, 7, 4, 0.2, {})):
        y = m(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
