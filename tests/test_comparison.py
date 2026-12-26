import json
import numpy as np
from evaluation import comparison


def _fake_run(root, key, folds):
    """Hand-made json files (unit test only; never used for reporting)."""
    for name, (val, test) in folds.items():
        d = root / f"exp_{key}" / "runs" / key / f"lopo_{name}"
        d.mkdir(parents=True)
        mk = lambda c: dict(zip(("tp", "tn", "fp", "fn"), c), threshold=0.5,
                            accuracy=(c[0] + c[1]) / sum(c))
        (d / "training_metrics.json").write_text(json.dumps(dict(validation=mk(val))))
        (d / "test_metrics.json").write_text(json.dumps(mk(test)))


def test_formulas_and_edge_cases():
    m = comparison.metrics_from_counts(8, 80, 2, 10)
    assert np.isclose(m["Accuracy (%)"], 88.0) and np.isclose(m["Recall"], 8 / 18)
    assert np.isclose(m["Precision"], 0.8) and np.isclose(m["F1 Score"], 2 * .8 * (8 / 18) / (.8 + 8 / 18))
    z = comparison.metrics_from_counts(0, 10, 0, 5)
    assert z["Precision"] == 0 and "precision undefined" in z["Note"]


def test_pooling_and_not_run(tmp_path):
    _fake_run(tmp_path, "tvd", {"a": ((1, 5, 0, 1), (2, 6, 1, 1)), "b": ((2, 4, 1, 0), (1, 8, 0, 2))})
    out = comparison.run(tmp_path)
    rows = {(r["Split"], r["Experiment"]): r for r in out["rows"]}
    t = rows[("Test", "TVD + DAFF-SNN")]
    assert (t["TP"], t["TN"], t["FP"], t["FN"], t["Folds"]) == (3, 14, 1, 3, 2)
    assert t["Confusion Matrix"] == "[[TN=14, FP=1], [FN=3, TP=3]]"
    assert "Confusion matrices, test" in (tmp_path / "comparison" / "classification_comparison_table.md").read_text()
    assert rows[("Test", "Contaminated + DAFF-SNN")]["Accuracy (%)"] == "NOT RUN"
    for f in ("classification_comparison.csv", "classification_comparison.xlsx",
              "classification_comparison_table.md", "classification_comparison_per_fold.csv"):
        assert (tmp_path / "comparison" / f).exists()
