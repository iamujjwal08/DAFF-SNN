"""Window-level metrics. Undefined ratios (zero denominator) are reported as 0; AUCs as NaN
when only one class is present."""
import math
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def _div(a, b) -> float:
    return float(a / b) if b else 0.0


def confusion(y, p, thr: float = 0.5):
    y, pred = np.asarray(y).astype(int), (np.asarray(p) >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return tp, tn, fp, fn


def compute_metrics(y, p, thr: float = 0.5) -> dict:
    tp, tn, fp, fn = confusion(y, p, thr)
    prec, rec, spec = _div(tp, tp + fp), _div(tp, tp + fn), _div(tn, tn + fp)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    both = len(np.unique(y)) == 2
    return dict(threshold=float(thr), accuracy=_div(tp + tn, tp + tn + fp + fn), precision=prec,
                recall=rec, f1=_div(2 * prec * rec, prec + rec), specificity=spec,
                balanced_accuracy=(rec + spec) / 2, mcc=_div(tp * tn - fp * fn, den),
                fpr=_div(fp, fp + tn), fnr=_div(fn, fn + tp),
                roc_auc=float(roc_auc_score(y, p)) if both else float("nan"),
                pr_auc=float(average_precision_score(y, p)) if both else float("nan"),
                tp=tp, tn=tn, fp=fp, fn=fn)


def choose_threshold(y, p, rule: str = "max_f1", target: float = 0.9) -> float:
    """Call with VALIDATION data only."""
    if rule == "fixed" or len(np.unique(y)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    if rule == "max_f1":
        return float(thr[np.argmax(2 * prec * rec / (prec + rec + 1e-12))])
    if rule == "target_sensitivity":
        ok = np.flatnonzero(rec >= target)
        return float(thr[ok[-1]]) if len(ok) else float(thr[0])
    raise ValueError(f"unknown threshold rule {rule}")
