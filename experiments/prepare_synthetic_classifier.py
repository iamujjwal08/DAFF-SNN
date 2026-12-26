from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
sys.path.insert(0, str(PROJECT))


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def inject_event(clean: np.ndarray, rng: np.random.Generator, window_start: int, window_samples: int):
    """Inject a reproducible synthetic seizure-like rhythmic event into one window.
    Durations/frequencies are in samples/cycles-per-sample; no sampling rate is assumed.
    """
    channels, n = clean.shape
    duration = int(rng.integers(850, 1151))
    margin = 120
    local_start = int(rng.integers(margin, window_samples - duration - margin + 1))
    start = window_start + local_start
    stop = start + duration
    t = np.arange(duration, dtype=np.float64)
    phase = rng.uniform(0, 2*np.pi)
    f0 = rng.uniform(0.025, 0.055)  # cycles/sample, not Hz
    f1 = f0 * rng.uniform(0.75, 1.25)
    inst_f = np.linspace(f0, f1, duration)
    phase_curve = phase + 2*np.pi*np.cumsum(inst_f)
    ramp = max(40, int(0.12 * duration))
    env = smoothstep(t / ramp) * smoothstep((duration - 1 - t) / ramp)
    out = clean.astype(np.float64, copy=True)
    active_count = int(rng.integers(max(5, channels // 3), min(channels, 13) + 1))
    active = rng.choice(channels, size=active_count, replace=False)
    base = np.sin(phase_curve) + 0.28*np.sin(2.0*phase_curve + 0.4)
    for c in active:
        scale = float(np.std(clean[c]))
        if not np.isfinite(scale) or scale < 1e-8:
            scale = float(np.std(clean)) + 1e-6
        amp = rng.uniform(1.0, 1.6) * scale
        channel_phase = rng.uniform(-0.35, 0.35)
        waveform = np.sin(phase_curve + channel_phase) + 0.28*np.sin(2*(phase_curve + channel_phase) + 0.4)
        out[c, start:stop] += amp * env * waveform
    return out.astype(np.float32), (int(start), int(stop)), active.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config/synthetic_classifier.yaml')
    args = ap.parse_args()
    cfg_path = (PROJECT / args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    d = cfg['data']; p = cfg['paths']; seed = int(cfg['training']['seed'])
    rng = np.random.default_rng(seed)
    clean_path = PROJECT / d['clean_mat']
    noisy_path = PROJECT / d['contaminated_mat']
    tvd_path = PROJECT / p['tvd_module']
    if not clean_path.exists() or not noisy_path.exists():
        raise FileNotFoundError(f'MAT input missing. Expected {clean_path} and {noisy_path}')
    if not tvd_path.exists():
        raise FileNotFoundError(f'TVD implementation missing: {tvd_path}')
    from preprocessing.tvd import tvd_eeg
    clean_mat, noisy_mat = loadmat(clean_path), loadmat(noisy_path)
    windows, labels, sim_ids, starts, intervals, active_channels = [], [], [], [], [], []
    win, stride = int(d['window_samples']), int(d['stride_samples'])
    for sid in range(1, int(d['simulations']) + 1):
        ck, nk = f"{d['variable_prefix']}{sid}{d['clean_suffix']}", f"{d['variable_prefix']}{sid}{d['contaminated_suffix']}"
        if ck not in clean_mat or nk not in noisy_mat:
            raise KeyError(f'Missing MATLAB variables: {ck} or {nk}')
        clean = np.asarray(clean_mat[ck], dtype=np.float32)
        noisy = np.asarray(noisy_mat[nk], dtype=np.float32)
        if clean.shape != noisy.shape or clean.ndim != 2 or clean.shape[0] != int(d['channels']):
            raise ValueError(f'Simulation {sid}: incompatible shape clean={clean.shape}, noisy={noisy.shape}')
        if not np.isfinite(clean).all() or not np.isfinite(noisy).all():
            raise ValueError(f'Simulation {sid} contains NaN/Inf')
        # Preserve the measured contamination residual, inject the event into clean EEG,
        # then TV-denoise the resulting contaminated signal (not the old no-event TVD file).
        residual = noisy - clean
        event_window = int(rng.integers(0, max(1, (clean.shape[1] - win) // stride + 1)))
        event_clean, interval, active = inject_event(clean, rng, event_window * stride, win)
        event_contaminated = event_clean.astype(np.float64) + residual.astype(np.float64)
        event_tvd = tvd_eeg(event_contaminated, lambda_scale=float(cfg['tvd']['lambda_scale']), mode='direct')
        count = 0
        for st in range(0, event_tvd.shape[1] - win + 1, stride):
            en = st + win
            overlap = max(0, min(en, interval[1]) - max(st, interval[0]))
            label = int(overlap / win >= float(d['positive_overlap_fraction']))
            windows.append(event_tvd[:, st:en].astype(np.float32))
            labels.append(label); sim_ids.append(sid); starts.append(st); count += 1
        intervals.append({'simulation': sid, 'event_start_sample': interval[0], 'event_stop_sample_exclusive': interval[1],
                          'event_window_index': event_window, 'active_channels_zero_based': active,
                          'event_duration_samples': interval[1]-interval[0]})
        if count < 2:
            raise ValueError(f'Simulation {sid} produced fewer than two windows; cannot form positive/negative pair.')
    X = np.stack(windows).astype(np.float32); y = np.asarray(labels, np.int64)
    sim_ids = np.asarray(sim_ids, np.int16); starts = np.asarray(starts, np.int32)
    # Group split: no simulation can occur in more than one split.
    ids = np.arange(1, int(d['simulations']) + 1); rng.shuffle(ids)
    n_train, n_val = int(cfg['split']['train_simulations']), int(cfg['split']['validation_simulations'])
    train_ids, val_ids, test_ids = ids[:n_train], ids[n_train:n_train+n_val], ids[n_train+n_val:]
    if len(test_ids) == 0: raise ValueError('Test split is empty')
    split = np.full(len(y), 'test', dtype='<U5')
    split[np.isin(sim_ids, train_ids)] = 'train'; split[np.isin(sim_ids, val_ids)] = 'val'
    for name in ('train', 'val', 'test'):
        yy = y[split == name]
        if len(yy) == 0 or len(np.unique(yy)) < 2:
            raise ValueError(f'{name} split does not contain both classes; adjust split or event generation.')
    out = PROJECT / p['prepared_npz']; out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, simulation=sim_ids, start_sample=starts, split=split)
    meta = {'task':'synthetic seizure-like event detection (not clinical seizure detection)',
            'seed':seed, 'window_samples':win, 'stride_samples':stride,
            'positive_overlap_fraction':float(d['positive_overlap_fraction']),
            'sampling_rate_hz':None, 'event_intervals':intervals,
            'train_simulations':train_ids.tolist(), 'validation_simulations':val_ids.tolist(), 'test_simulations':test_ids.tolist(),
            'split_counts':{k:{'windows':int(np.sum(split==k)),'positive':int(np.sum(y[split==k]==1)),'negative':int(np.sum(y[split==k]==0))} for k in ('train','val','test')},
            'input_pipeline':'clean + (contaminated-clean) residual + injected event -> channel-wise TVD'}
    meta_path = out.with_suffix('.metadata.json'); meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Saved {out} | X={X.shape} | labels={np.bincount(y).tolist()}')
    print(json.dumps(meta['split_counts'], indent=2)); print(f'Metadata: {meta_path}')

if __name__ == '__main__': main()
