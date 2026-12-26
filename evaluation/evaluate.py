"""Evaluate the validation-selected checkpoint once on the held-out test set."""
from sklearn.metrics import classification_report
from evaluation import plots
from evaluation.event_metrics import event_metrics
from evaluation.metrics import compute_metrics
from models.daff_snn import build_model
from preprocessing.normalization import ChannelNormalizer
from training import checkpoint
from training.dataset import EEGWindows
from training.validate import predict
from utils.common import write_csv, write_json


def evaluate_fold(cfg, store, test_idx, run_dir, ckpt_dir) -> dict:
    ck = checkpoint.load(ckpt_dir / "best_model.pth")
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    norm = ChannelNormalizer.from_state(ck["normalizer"])
    ds = EEGWindows(store, test_idx, norm, cfg["model"]["time_steps"])
    y, p, _, spike = predict(model, ds, cfg["train"]["eval_batch_size"])
    thr = ck["threshold"]
    m = compute_metrics(y, p, thr)
    m["average_spike_probability"] = spike
    m["at_0.5"] = compute_metrics(y, p, 0.5)
    pred = (p >= thr).astype(int)
    rows, ev = event_metrics(store.records, store.record_ids[test_idx], store.starts[test_idx],
                             pred, store.win, cfg["data"]["sfreq"])
    m["event_level"] = ev
    write_json(run_dir / "test_metrics.json", m)
    write_csv(run_dir / "predictions.csv",
              [dict(recording=store.records[store.record_ids[i]]["name"], patient=store.patients[i],
                    start_s=store.starts[i] / cfg["data"]["sfreq"], label=int(a),
                    probability=float(b), prediction=int(c))
               for i, a, b, c in zip(test_idx, y, p, pred)])
    write_csv(run_dir / "confusion_matrix.csv",
              [dict(actual="non_seizure", pred_non_seizure=m["tn"], pred_seizure=m["fp"]),
               dict(actual="seizure", pred_non_seizure=m["fn"], pred_seizure=m["tp"])])
    write_csv(run_dir / "event_wise_metrics.csv",
              rows or [dict(recording="", event="", detected="")])
    (run_dir / "classification_report.txt").write_text(classification_report(
        y, pred, labels=[0, 1], target_names=["non_seizure", "seizure"], digits=4, zero_division=0))
    plots.test_figures(y, p, thr, run_dir)
    return m
