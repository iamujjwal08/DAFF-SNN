"""Run folds (LOPO or patient-specific); finished folds are skipped, so it can be restarted."""
import json
import numpy as np
from evaluation import plots
from evaluation.evaluate import evaluate_fold
from evaluation.metrics import compute_metrics
from preprocessing.splits import assert_disjoint, lopo_split, patient_specific_split, subjects
from preprocessing.store import WindowStore
from training.train import train_fold
from utils.common import path_of, write_csv, write_json

KEYS = ["accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy", "mcc",
        "fpr", "fnr", "roc_auc", "pr_auc", "average_spike_probability", "tp", "tn", "fp", "fn"]


def run(cfg, name: str, folds=None) -> dict:
    """folds: list of held-out subjects (LOPO only); None = all."""
    store = WindowStore(path_of(cfg, "processed_dir"))
    mode = cfg["split"]["mode"]
    if mode == "patient_specific":
        names = [cfg["split"]["patient"]]
    else:
        names = folds or subjects(store)
    base = path_of(cfg, "results_dir") / "runs" / name
    rows, val_scores = [], []
    for subject in names:
        if mode == "lopo":
            tr, va, te = lopo_split(store, subject, cfg["split"]["val_subjects"], cfg["split"]["seed"])
        else:
            tr, va, te = patient_specific_split(store, subject, cfg["split"]["seed"])
        assert_disjoint(store, tr, va, te, mode)
        run_dir = base / f"{mode}_{subject}"
        ckpt = path_of(cfg, "checkpoint_dir") / name / f"{mode}_{subject}"
        run_dir.mkdir(parents=True, exist_ok=True)
        done = run_dir / "test_metrics.json"
        if not done.exists():
            write_json(run_dir / "split.json",
                       {k: dict(windows=len(i), seizure=int(store.labels[i].sum()),
                                subjects=sorted(set(store.patients[i].tolist())))
                        for k, i in (("train", tr), ("validation", va), ("test", te))})
            train_fold(cfg, store, tr, va, run_dir, ckpt)
            evaluate_fold(cfg, store, te, run_dir, ckpt)
        m = json.loads(done.read_text())
        t = json.loads((run_dir / "training_metrics.json").read_text())
        val_scores.append(t["validation"]["pr_auc"])
        rows.append(dict(fold=subject, mode=mode, threshold=m["threshold"], best_epoch=t["best_epoch"],
                         **{k: m[k] for k in KEYS},
                         **{f"event_{k}": v for k, v in m["event_level"].items()}))
    write_csv(base / "patient_wise_metrics.csv", rows)
    summary = dict(folds=len(rows), val_pr_auc=float(np.mean(val_scores)))
    for k in KEYS[:12] + ["event_event_sensitivity", "event_false_alarms_per_hour"]:
        v = np.array([r[k] for r in rows], float)
        v = v[~np.isnan(v)]
        summary[f"{k}_mean"] = float(v.mean()) if len(v) else float("nan")
        summary[f"{k}_std"] = float(v.std()) if len(v) else float("nan")
    tp, tn, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "tn", "fp", "fn"))
    y = np.r_[np.ones(tp + fn), np.zeros(tn + fp)]
    p = np.r_[np.ones(tp), np.zeros(fn), np.zeros(tn), np.ones(fp)]
    pooled = compute_metrics(y, p)
    summary.update({f"pooled_{k}": pooled[k] for k in
                    ("accuracy", "precision", "recall", "f1", "specificity", "mcc")})
    write_json(base / "summary.json", summary)
    plots.patient_comparison(rows, base / "patient_comparison.png")
    return summary
