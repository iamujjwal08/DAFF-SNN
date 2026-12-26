import numpy as np
from preprocessing.filtering import bandpass
from preprocessing.normalization import ChannelNormalizer
from preprocessing.segmentation import label_windows, to_time_steps, window_starts
from preprocessing.splits import assert_disjoint, lopo_split, patient_specific_split, subjects


def test_filter_response():
    """Mid-signal only: the 0.1 Hz high-pass leaves transients near recording edges."""
    t = np.arange(256 * 600) / 256
    for hz, lo, hi in ((10, 0.99, 1.01), (80, 0.0, 0.005)):
        y = bandpass(np.sin(2 * np.pi * hz * t)[None], 256, 0.1, 50)
        assert lo <= np.abs(y[0, 256 * 250:256 * 350]).max() <= hi


def test_labels_and_time_order():
    s = window_starts(256 * 40, 2560, 2560)
    assert label_windows(s, 2560, 256, [(15, 30)], 0.5).tolist() == [0, 1, 1, 0]
    x = np.arange(2 * 2560).reshape(2, 2560)
    y = to_time_steps(x, 32)
    assert y.shape == (32, 2, 80) and y[1, 0, 0] == 80


def test_normalizer_uses_only_given_windows(store):
    n = ChannelNormalizer().fit(store, [0])
    w = store.window(0)
    assert np.allclose(n.mean, w.mean(1), atol=1e-4)


def test_splits_do_not_leak(store):
    for s in subjects(store):
        tr, va, te = lopo_split(store, s, 1, 42)
        assert_disjoint(store, tr, va, te, "lopo")
    tr, va, te = patient_specific_split(store, "chb01", 42)
    assert_disjoint(store, tr, va, te, "patient_specific")
    assert min(store.labels[i].sum() for i in (tr, va, te)) > 0
