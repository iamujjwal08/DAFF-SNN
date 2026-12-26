import numpy as np
import torch
from balancing.balanced_sampler import BalancedBatchSampler
from balancing.class_weights import positive_weight
from balancing.eeg_augmentation import augment
from balancing.focal_loss import BinaryFocalLoss
from balancing.imbalance_experiments import STRATEGIES, build_plan
from balancing.undersampling import undersample
from utils.common import load_config

y = np.r_[np.ones(10), np.zeros(675)].astype(int)


def test_weight_and_undersampling():
    assert positive_weight(y) == 67.5
    idx = undersample(np.arange(len(y)), y, 3, 0, extra_negatives=[20, 21])
    assert y[idx].sum() == 10 and len(idx) == 40 and {20, 21} <= set(idx.tolist())


def test_batches_contain_both_classes():
    for batch in BalancedBatchSampler(y, 4, 0.25):
        assert 0 < y[batch].sum() < 4


def test_focal_reduces_to_half_bce():
    z, t = torch.randn(20), torch.randint(0, 2, (20,)).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z, t)
    assert torch.isclose(BinaryFocalLoss(0.5, 0.0)(z, t), 0.5 * bce)


def test_every_strategy_uses_train_indices_only():
    cfg = load_config()
    train = np.arange(5, 600)
    for s in STRATEGIES:
        cfg["imbalance"]["strategy"] = s
        assert set(build_plan(cfg, y, train).indices.tolist()) <= set(train.tolist())


def test_augment_shape_and_no_inplace():
    x = torch.randn(22, 2560)
    before = x.clone()
    assert augment(x).shape == x.shape and torch.equal(x, before)
