import numpy as np
import pytest
import scipy.io as sio
from evaluation.denoising_metrics import channel_metrics, crest_factor, evaluate, reference_metrics, rms


def test_known_values():
    x = np.array([3.0, -4.0, 3.0, -4.0])
    assert np.isclose(rms(x), np.sqrt(12.5)) and np.isclose(crest_factor(x), 4 / np.sqrt(12.5))
    m = channel_metrics(x, x)
    assert m["mse_difference"] == 0 and np.isclose(m["cc"], 1.0)
    m = channel_metrics(x, 0.5 * x)
    assert np.isclose(m["rmse_difference"], 0.5 * rms(x)) and np.isclose(m["cc"], 1.0)


def test_no_reference_metrics_without_clean():
    c = {"s": np.random.default_rng(0).normal(size=(2, 100))}
    rows = evaluate(c, {"s": c["s"] * 0.9})
    assert not {"rrmse", "true_input_snr_db"} & set(rows[0])


def test_reference_metrics_exact():
    clean = np.sin(np.linspace(0, 20, 2000))
    noise = np.random.default_rng(1).normal(0, 0.3, 2000)
    r = reference_metrics(clean, clean + noise, clean + 0.5 * noise)
    assert np.isclose(r["snr_improvement_db"], 20 * np.log10(2), atol=1e-6)
    assert np.isclose(r["rrmse"], np.linalg.norm(0.5 * noise) / np.linalg.norm(clean))
    with pytest.raises(ValueError):
        reference_metrics(clean[:10], clean, clean)


def test_denoise_mat_roundtrip(tmp_path):
    from experiments import denoise_mat
    rng = np.random.default_rng(2)
    src = {f"sim{i}_con": rng.normal(0, 5, (19, 900 + 200 * i)) for i in range(1, 4)}
    sio.savemat(tmp_path / "in.mat", src)
    denoise_mat.run(tmp_path / "in.mat", tmp_path / "res", 1.0, "direct")
    out = sio.loadmat(tmp_path / "res/denoised_mat/Denoised_Data_TVD.mat")
    for i in (1, 2, 3):
        assert out[f"sim{i}_denoised"].shape == src[f"sim{i}_con"].shape
    assert (tmp_path / "res/denoising_metrics/channel_wise_metrics.csv").exists()
    assert (tmp_path / "res/denoising_metrics/plots/psd_comparison.png").exists()
