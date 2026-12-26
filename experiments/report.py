"""Build results/reports/research_report.md: fixed methodology text + whatever has been computed."""
import json
import pandas as pd
from utils.common import ROOT, path_of


def _table(path, cols=None, limit=40):
    if not path.exists():
        return "*Not run yet, so no result is reported.*"
    df = pd.read_csv(path)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    df = df.head(limit).round(4)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "".join("\n| " + " | ".join(map(str, r)) + " |" for r in df.values)


def run(cfg):
    res = path_of(cfg, "results_dir")
    text = (ROOT / "experiments/report_template.md").read_text(encoding="utf-8")
    cmp_cols = ["variant", "folds", "val_pr_auc", "recall_mean", "precision_mean", "f1_mean",
                "specificity_mean", "pr_auc_mean"]
    fills = {name: _table(res / "csv" / f"{name}.csv", cmp_cols) for name in
             ("imbalance_comparison", "encoder_comparison", "attention_ablation",
              "fusion_comparison", "timestep_comparison")}
    fills["class_distribution"] = _table(res / "csv/class_distribution.csv")
    fills["patient_distribution"] = _table(res / "csv/patient_class_distribution.csv")
    fills["signal"] = _table(res / "csv/signal_quality_summary.csv",
                             ["level", "segment", "rms_raw_uv", "rms_filtered_uv",
                              "mse_raw_vs_filtered", "residual_snr_db"], 3)
    runs = []
    for f in sorted((res / "runs").rglob("summary.json")):
        s = json.loads(f.read_text())
        d = f.parent
        body = _table(d / "patient_wise_metrics.csv",
                      ["fold", "accuracy", "recall", "precision", "f1", "specificity", "pr_auc",
                       "event_event_sensitivity", "event_false_alarms_per_hour", "event_mean_delay_s"])
        figs = [p.relative_to(res).as_posix() for p in sorted(d.rglob("*.png"))]
        runs.append(f"### {d.relative_to(res / 'runs').as_posix()} ({s['folds']} fold(s))\n\n{body}\n\n"
                    + "\n".join(f"![{p}](../{p})" for p in figs))
    fills["runs"] = "\n\n".join(runs) or "*No training run has been completed.*"
    for k, v in fills.items():
        text = text.replace("{{" + k + "}}", v)
    out = res / "reports/research_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(out)
