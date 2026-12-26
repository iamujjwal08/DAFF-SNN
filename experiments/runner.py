"""Shared ablation runner: same folds and seed for every variant. The recommended variant is the
one with the best VALIDATION PR-AUC; test columns are for reporting only."""
from evaluation import patient_evaluation, plots
from utils.common import deep_merge, path_of, write_csv, write_json


def compare(cfg, title: str, csv_name: str, section: str, key: str, values, folds=None):
    rows = []
    for v in values:
        variant = deep_merge(cfg, {section: {key: v}})
        s = patient_evaluation.run(variant, f"{title}/{v}", folds)
        rows.append(dict(variant=v, **s))
        res = path_of(cfg, "results_dir")
        write_csv(res / "csv" / csv_name, rows)          # saved after every variant
    best = max(rows, key=lambda r: r["val_pr_auc"])["variant"]
    write_json(res / "csv" / csv_name.replace(".csv", "_selected.json"),
               dict(selected_by="validation PR-AUC", variant=best))
    plots.comparison(rows, res / "figures" / csv_name.replace(".csv", ".png"), title)
    return rows
