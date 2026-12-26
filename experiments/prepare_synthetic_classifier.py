from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _event_waveform(kind, duration, rng):
    """Return a tapered event waveform. Frequencies are cycles/sample, not Hz."""
    t = np.arange(duration, dtype=np.float64)
    f0 = rng.uniform(0.018, 0.060)
    f1 = f0 * rng.uniform(0.70, 1.30)
    phase = rng.uniform(0, 2*np.pi)
    inst_f = np.linspace(f0, f1, duration)
    phase_curve = phase + 2*np.pi*np.cumsum(inst_f)
    if kind == "rhythmic":
        wave = np.sin(phase_curve) + 0.25*np.sin(2*phase_curve + 0.3)
    elif kind == "amplitude_modulated":
        mod_f = rng.uniform(0.001, 0.006)
        mod = 0.45 + 0.55*(0.5 + 0.5*np.sin(2*np.pi*mod_f*t + phase))
        wave = mod * (np.sin(phase_curve) + 0.2*np.sin(2*phase_curve))
    elif kind == "spike_wave_like":
        carrier = np.sin(phase_curve)
        sharp = np.sign(carrier) * np.abs(carrier)**0.35
        wave = 0.65*sharp + 0.35*np.sin(2*phase_curve)
    elif kind == "evolving":
        wave = np.sin(phase_curve) * np.linspace(0.55, 1.35, duration)
        wave += 0.20*np.sin(2.2*phase_curve + 0.5)
    else:
        raise ValueError(f"Unknown event family: {kind}")
    ramp = max(30, int(0.12 * duration))
    env = smoothstep(t / ramp) * smoothstep((duration - 1 - t) / ramp)
    return wave * env


def inject_event(clean, rng, window_start, window_samples):
    """Inject one controlled synthetic seizure-like pattern into clean EEG."""
    channels, n = clean.shape
    duration = int(rng.integers(700, min(1450, window_samples - 100) + 1))
    margin = 80
    local_start = int(rng.integers(margin, window_samples - duration - margin + 1))
    start, stop = window_start + local_start, window_start + local_start + duration
    kinds = ("rhythmic", "amplitude_modulated", "spike_wave_like", "evolving")
    kind = str(rng.choice(kinds))
    wave = _event_waveform(kind, duration, rng)
    out = clean.astype(np.float64, copy=True)

    min_active = max(4, channels // 4)
    max_active = min(channels, 15)
    active_count = int(rng.integers(min_active, max_active + 1))
    active = rng.choice(channels, size=active_count, replace=False)
    # Random channel gains and phase offsets prevent a single fixed spatial template.
    for c in active:
        scale = float(np.std(clean[c]))
        if not np.isfinite(scale) or scale < 1e-8:
            scale = float(np.std(clean)) + 1e-6
        amp = rng.uniform(0.45, 1.15) * scale
        delay = int(rng.integers(-12, 13))
        shifted = np.roll(wave, delay)
        out[c, start:stop] += amp * shifted
    return out.astype(np.float32), (int(start), int(stop)), active.tolist(), kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/synthetic_classifier.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    d, p = cfg["data"], cfg["paths"]
    rng = np.random.default_rng(int(cfg["training"]["seed"]))
    clean_path, noisy_path = ROOT/d["clean_mat"], ROOT/d["contaminated_mat"]
    tvd_path = ROOT/p["tvd_module"]
    if not clean_path.exists() or not noisy_path.exists():
        raise FileNotFoundError(f"Missing MAT input: {clean_path} or {noisy_path}")
    if not tvd_path.exists():
        raise FileNotFoundError(f"Missing TVD module: {tvd_path}")
    from preprocessing.tvd import tvd_eeg
    clean_mat, noisy_mat = loadmat(clean_path), loadmat(noisy_path)
    windows, labels, sim_ids, starts, intervals = [], [], [], [], []
    win, stride = int(d["window_samples"]), int(d["stride_samples"])
    for sid in range(1, int(d["simulations"]) + 1):
        ck = f'{d["variable_prefix"]}{sid}{d["clean_suffix"]}'
        nk = f'{d["variable_prefix"]}{sid}{d["contaminated_suffix"]}'
        if ck not in clean_mat or nk not in noisy_mat:
            raise KeyError(f"Missing variables {ck} / {nk}")
        clean = np.asarray(clean_mat[ck], dtype=np.float32)
        noisy = np.asarray(noisy_mat[nk], dtype=np.float32)
        if clean.ndim != 2 or clean.shape != noisy.shape or clean.shape[0] != int(d["channels"]):
            raise ValueError(f"Simulation {sid}: incompatible shapes {clean.shape}, {noisy.shape}")
        if clean.shape[1] < win or not np.isfinite(clean).all() or not np.isfinite(noisy).all():
            raise ValueError(f"Simulation {sid}: invalid/short signal")
        residual = noisy - clean
        max_start = clean.shape[1] - win
        event_window = int(rng.integers(0, max_start // stride + 1))
        event_start_window = event_window * stride
        event_clean, interval, active, kind = inject_event(clean, rng, event_start_window, win)
        event_contaminated = event_clean.astype(np.float64) + residual.astype(np.float64)
        event_tvd = tvd_eeg(event_contaminated, lambda_scale=float(cfg["tvd"]["lambda_scale"]), mode="direct")
        for st in range(0, event_tvd.shape[1] - win + 1, stride):
            en = st + win
            overlap = max(0, min(en, interval[1]) - max(st, interval[0]))
            label = int(overlap / win >= float(d["positive_overlap_fraction"]))
            windows.append(event_tvd[:, st:en].astype(np.float32))
            labels.append(label); sim_ids.append(sid); starts.append(st)
        intervals.append({
            "simulation": sid, "pattern": kind,
            "event_start_sample": interval[0], "event_stop_sample_exclusive": interval[1],
            "event_window_index": event_window, "active_channels_zero_based": active,
            "event_duration_samples": interval[1]-interval[0]
        })

    X = np.stack(windows).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    sim_ids = np.asarray(sim_ids, dtype=np.int16)
    starts = np.asarray(starts, dtype=np.int32)

    ids = np.arange(1, int(d["simulations"])+1)
    rng.shuffle(ids)
    n_train, n_val = int(cfg["split"]["train_simulations"]), int(cfg["split"]["validation_simulations"])
    if n_train + n_val >= len(ids):
        raise ValueError("Train + validation simulation counts must leave at least one test simulation.")
    train_ids, val_ids, test_ids = ids[:n_train], ids[n_train:n_train+n_val], ids[n_train+n_val:]
    split = np.full(len(y), "test", dtype="<U5")
    split[np.isin(sim_ids, train_ids)] = "train"
    split[np.isin(sim_ids, val_ids)] = "val"
    counts = {}
    for name in ("train", "val", "test"):
        yy = y[split == name]
        counts[name] = {"windows": int(len(yy)), "positive": int((yy==1).sum()), "negative": int((yy==0).sum())}
        if len(yy) == 0 or len(np.unique(yy)) < 2:
            raise ValueError(f"{name} split lacks one class: {counts[name]}. Adjust event generation/split.")
    out = ROOT/p["prepared_npz"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, simulation=sim_ids, start_sample=starts, split=split)
    meta = {
        "task": "synthetic seizure-like event detection; not clinical seizure detection",
        "seed": int(cfg["training"]["seed"]), "window_samples": win, "stride_samples": stride,
        "positive_overlap_fraction": float(d["positive_overlap_fraction"]),
        "sampling_rate_hz": None, "event_intervals": intervals,
        "train_simulations": train_ids.tolist(), "validation_simulations": val_ids.tolist(),
        "test_simulations": test_ids.tolist(), "split_counts": counts,
        "warning": "Overlapping windows are correlated; simulation-wise split prevents cross-simulation leakage.",
        "input_pipeline": "clean + (contaminated-clean) residual + injected event -> channel-wise TVD"
    }
    meta_path = out.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out} | X={X.shape} | class_counts={np.bincount(y).tolist()}")
    print(json.dumps(counts, indent=2))
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
