import numpy as np
from preprocessing.tvd import noise_sigma, tv_denoise, tvd_eeg
from preprocessing.pipeline import apply_preprocessing


def _ref(y, lam, it=60000):
    p = np.zeros(len(y) - 1)
    for _ in range(it):
        x = y.copy(); x[:-1] += p; x[1:] -= p
        p = np.clip(p + 0.25 * np.diff(x), -lam, lam)
    x = y.copy(); x[:-1] += p; x[1:] -= p
    return x


def test_matches_reference_solver():
    rng = np.random.default_rng(0)
    y = np.repeat(rng.normal(0, 3, 6), 25) + rng.normal(0, 1, 150)
    for lam in (0.3, 3.0, 15.0):
        assert np.abs(tv_denoise(y, lam) - _ref(y, lam)).max() < 1e-6


def test_properties():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 500)
    assert np.allclose(tv_denoise(y, 0), y)
    assert np.allclose(tv_denoise(y, 1e7), y.mean())
    a, b = tv_denoise(y, 0.5), tv_denoise(y, 2.0)
    assert np.abs(np.diff(b)).sum() < np.abs(np.diff(a)).sum() < np.abs(np.diff(y)).sum()


def test_eeg_wrapper_and_modes():
    rng = np.random.default_rng(2)
    x = (rng.normal(0, 5, (3, 2000)) + 50 * (np.arange(2000) > 1000)).astype(np.float32)
    d = tvd_eeg(x, 1.0, "direct"); r = tvd_eeg(x, 1.0, "baseline")
    assert d.shape == x.shape and np.allclose(d + r, x, atol=1e-3)
    assert abs(noise_sigma(rng.normal(0, 5, 100000)) - 5) < 0.2


def test_pipeline_switch():
    x = np.random.default_rng(3).normal(0, 5, (2, 6000)).astype(np.float32)
    base = dict(bandpass=[0.1, 50.0], filter_order=4, tvd=dict(lambda_scale=1.0, mode="direct"))
    assert np.array_equal(apply_preprocessing(x, 256, dict(base, preprocessing="contaminated")), x)
    assert not np.allclose(apply_preprocessing(x, 256, dict(base, preprocessing="tvd")), x)
    assert not np.allclose(apply_preprocessing(x, 256, dict(base, preprocessing="bandpass")), x)
