"""EDF -> filtered float16 cache (one .npy per recording) + window index + reports.

Windows are NOT materialised: all of CHB-MIT at its natural distribution would not fit in
8 GB RAM. processed_dataset.npz holds (record id, start sample, label) per window."""
import json
import numpy as np
from preprocessing import class_distribution
from preprocessing.annotations import parse_summary
from preprocessing.load_edf import MissingChannels, load_edf
from preprocessing.pipeline import apply_preprocessing
from preprocessing.segmentation import label_windows, window_starts
from preprocessing.signal_metrics import recording_metrics
from utils.common import get_logger, path_of, write_csv, write_json


def prepare(cfg: dict) -> None:
    d = cfg["data"]
    raw_dir = path_of(cfg, "raw_dir")
    out = path_of(cfg, "processed_dir")
    res = path_of(cfg, "results_dir")
    log = get_logger(path_of(cfg, "log_dir") / "prepare.log")
    fs, win = d["sfreq"], int(d["window_sec"] * d["sfreq"])
    stride = int(d["stride_sec"] * fs)
    if stride < 1 or win < 1:
        raise ValueError("window and stride must be positive")
    patients = d["patients"] or sorted(p.name for p in raw_dir.glob("chb*") if p.is_dir())
    if not patients:
        raise FileNotFoundError(f"No chbXX folders in {raw_dir}")
    records, starts_all, labels_all, ids_all, metrics, skipped, montage = [], [], [], [], [], [], {}
    for pid in patients:
        summary = raw_dir / pid / f"{pid}-summary.txt"
        if not summary.exists():
            raise FileNotFoundError(summary)
        events_by_file = parse_summary(summary)
        subject = d["subject_map"].get(pid, pid)
        for edf in sorted((raw_dir / pid).glob("*.edf")):
            if edf.name not in events_by_file:      # unknown annotation must never mean "no seizure"
                skipped.append(dict(recording=edf.name, reason="not listed in summary"))
                continue
            cache = out / "signals" / f"{edf.stem}.npy"
            try:
                raw, names = load_edf(edf, d["channels"], fs)
            except (MissingChannels, ValueError, OSError) as exc:
                log.warning("skip %s: %s", edf.name, exc)
                skipped.append(dict(recording=edf.name, reason=str(exc),
                                    annotated_seizures=len(events_by_file[edf.name])))
                continue
            filt = apply_preprocessing(raw, fs, d)
            events = events_by_file[edf.name]
            mask = np.zeros(raw.shape[1], bool)
            for a, b in events:
                mask[int(a * fs):int(b * fs)] = True
            metrics += recording_metrics(raw, filt, mask, d["channels"], subject, edf.name)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, filt.astype(np.float16))
            s = window_starts(filt.shape[1], win, stride)
            y = label_windows(s, win, fs, events, d["min_seizure_overlap"])
            ids_all.append(np.full(len(s), len(records), np.int32))
            starts_all.append(s)
            labels_all.append(y)
            records.append(dict(name=edf.name, patient=subject, folder=pid, events=events,
                                n_samples=int(filt.shape[1]), cache=f"signals/{edf.stem}.npy"))
            montage[edf.name] = names
            log.info("%s windows=%d seizure=%d", edf.name, len(s), int(y.sum()))
    if not records:
        raise RuntimeError("No usable recording")
    starts, labels, ids = map(np.concatenate, (starts_all, labels_all, ids_all))
    np.savez(out / "processed_dataset.npz", starts=starts, labels=labels, record_ids=ids, window=win)
    write_json(out / "records.json", records)
    write_json(out / "channel_information.json",
               dict(selected=d["channels"], per_recording_original=montage))
    total = class_distribution.report(records, labels, ids, res / "csv", res / "figures")
    write_json(out / "preprocessing_summary.json",
               dict(recordings=len(records), skipped=skipped, config=d, **total))
    _write_metrics(metrics, res)
    log.info("Done: %s", json.dumps(total))


def _write_metrics(rows: list, res) -> None:
    import pandas as pd
    from evaluation.plots import signal_quality
    df = pd.DataFrame(rows)
    keys = ["patient", "recording", "channel", "segment", "n_samples"]
    for fname, cols in (("rms_results.csv", ["rms_raw_uv", "rms_filtered_uv"]),
                        ("snr_results.csv", ["residual_snr_db"]),
                        ("mse_results.csv", ["mse_raw_vs_filtered"]),
                        ("rmse_results.csv", ["rmse_raw_vs_filtered"])):
        df[keys + cols].to_csv(res / "csv" / fname, index=False)
    values = [c for c in df.columns if c not in keys]
    summary = []
    for level in (["segment"], ["segment", "patient"], ["segment", "recording"], ["segment", "channel"]):
        g = df.groupby(level)[values].mean().reset_index()
        g.insert(0, "level", level[-1] if len(level) > 1 else "overall")
        summary += g.to_dict("records")
    write_csv(res / "csv/signal_quality_summary.csv", summary)
    (res / "reports").mkdir(parents=True, exist_ok=True)
    (res / "reports/rmsc_note.txt").write_text(
        "RMSC is not defined in the DAFF-SNN paper (nor are SNR, RMS or MSE reported there). "
        "No formula was invented, so rmsc_results.csv is intentionally absent.\n")
    signal_quality(df, res / "figures")
