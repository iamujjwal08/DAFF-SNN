import json
import numpy as np
from evaluation import patient_evaluation
from evaluation.event_metrics import event_metrics
from evaluation.metrics import choose_threshold, compute_metrics
from utils.common import deep_merge, path_of


def test_metric_edge_cases():
    m = compute_metrics(np.zeros(5), np.zeros(5))
    assert m["accuracy"] == 1 and m["recall"] == 0 and m["mcc"] == 0 and np.isnan(m["roc_auc"])
    assert choose_threshold(np.array([0, 0, 1]), np.array([.01, .02, .2])) == 0.2


def test_event_metrics():
    recs = [dict(name="r", events=[(10, 30)])]
    starts = np.arange(6) * 2560
    _, s = event_metrics(recs, np.zeros(6, int), starts, np.array([0, 0, 1, 0, 1, 1]), 2560, 256)
    assert s["detected_events"] == 1 and s["false_alarms"] == 1 and s["mean_delay_s"] == 20


def test_end_to_end_and_resume(cfg, store):
    patient_evaluation.run(cfg, "t", ["chb01"])
    d = path_of(cfg, "results_dir") / "runs/t/lopo_chb01"
    for f in ("test_metrics.json", "predictions.csv", "history.csv", "confusion_matrix.csv",
              "classification_report.txt", "event_wise_metrics.csv"):
        assert (d / f).exists()
    (d / "test_metrics.json").unlink()
    patient_evaluation.run(deep_merge(cfg, {"train": {"epochs": 3}}), "t", ["chb01"])
    assert len((d / "history.csv").read_text().strip().splitlines()) == 4   # header + 3
    assert json.loads((d / "test_metrics.json").read_text())["tp"] >= 0
