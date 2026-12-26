"""Class distribution tables and figure, computed from the actual window index."""
import numpy as np
from utils.common import write_csv


def _row(labels) -> dict:
    n, p = len(labels), int(labels.sum())
    return dict(total_windows=n, seizure_windows=p, non_seizure_windows=n - p,
                seizure_pct=100 * p / n if n else 0, non_seizure_pct=100 * (n - p) / n if n else 0,
                neg_pos_ratio=(n - p) / p if p else "undefined")


def report(records: list, labels: np.ndarray, rec_ids: np.ndarray, csv_dir, fig_dir) -> dict:
    by_rec = [dict(patient=r["patient"], recording=r["name"], **_row(labels[rec_ids == i]),
                   seizure_events=len(r["events"]),
                   seizure_seconds=sum(b - a for a, b in r["events"]))
              for i, r in enumerate(records)]
    pats = sorted({r["patient"] for r in records})
    by_pat = []
    for p in pats:
        ids = [i for i, r in enumerate(records) if r["patient"] == p]
        by_pat.append(dict(patient=p, **_row(labels[np.isin(rec_ids, ids)]),
                           seizure_events=sum(by_rec[i]["seizure_events"] for i in ids),
                           seizure_seconds=sum(by_rec[i]["seizure_seconds"] for i in ids),
                           recorded_hours=sum(records[i]["n_samples"] for i in ids) / 256 / 3600))
    total = _row(labels)
    write_csv(csv_dir / "class_distribution.csv", [total])
    write_csv(csv_dir / "patient_class_distribution.csv", by_pat)
    write_csv(csv_dir / "recording_class_distribution.csv", by_rec)
    from evaluation.plots import class_distribution
    class_distribution(by_pat, total, fig_dir / "class_distribution.png")
    return total
