import pytest
import torch
from models.daff_snn import build_model
from utils.common import load_config


@pytest.mark.parametrize("sets", [[], ["model.attention=none"], ["model.attention=channel"],
                                  ["model.attention=temporal"], ["model.fusion=cat"],
                                  ["model.fusion=cross"], ["model.encoder=poisson"],
                                  ["model.time_steps=16"], ["model.time_steps=24"],
                                  ["model.time_steps=48"], ["model.time_steps=64"]])
def test_variants_forward_backward(sets):
    torch.manual_seed(0)
    m = build_model(load_config(sets=sets))
    z = m(torch.randn(4, *m.shape))
    assert z.shape == (4,)
    z.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert 0 <= m.spike_probability() <= 1


def test_gradient_reaches_encoder_and_both_branches():
    torch.manual_seed(0)
    m = build_model(load_config())
    torch.nn.functional.binary_cross_entropy_with_logits(
        m(torch.randn(4, *m.shape)), torch.tensor([0., 1., 0., 1.])).backward()
    for part in (m.encoder, m.ca, m.ta, m.fusion):
        assert sum(p.grad.abs().sum() for p in part.parameters() if p.grad is not None) > 0
