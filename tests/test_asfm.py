import torch
from models.asfm import ASFM


def test_complementary_selection():
    m = ASFM(22, 80, {}).eval()
    fc, ft = torch.full((2, 8, 22, 80), 2.0), torch.full((2, 8, 22, 80), 3.0)
    out = m(fc, ft)
    assert out.shape == fc.shape and set(out.unique().tolist()) <= {2.0, 3.0}
