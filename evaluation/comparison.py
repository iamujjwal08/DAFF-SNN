"""Three-way comparison: Contaminated / TVD / Existing preprocessing, all with DAFF-SNN.

Reads ONLY files written by real runs (training_metrics.json = validation, test_metrics.json = test).
An experiment that has not been run is reported as NOT RUN; nothing is estimated or filled in.
Seizure is the positive class. Counts are pooled over the finished folds, then
  Accuracy(%) = (TP+TN)/(TP+TN+FP+FN)*100, Recall = TP/(TP+FN), Precision = TP/(TP+FP),
  F1 = 2*P*R/(P+R)      (a 0/0 is reported as 0 and flagged in the Note column).
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = [("Contaminated + DAFF-SNN", "contaminated"),
               ("TVD + DAFF-SNN", "tvd"),
               ("Existing preprocessing + DAFF-SNN", "existing")]
COLS = ["Accuracy (%)", "Recall", "Precision", "F1 Score"]
NOT_RUN = "NOT RUN"


def metrics_from_counts(tp, tn, fp, fn) -> dict:
    n = tp + tn + fp + fn
    note = []
    acc = (tp + tn) / n * 100 if n else 0.0
    if tp + fn == 0:
        note.append("no seizure windows (recall undefined, shown 0)")
    if tp + fp == 0:
        note.append("no seizure predicted (precision undefined, shown 0)")
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"Accuracy (%)": acc, "Recall": rec, "Precision": prec, "F1 Score": f1,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Confusion Matrix": f"[[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]", "Note": "; ".join(note)}


def _fold_dirs(results_root: Path, key: str, mode: str):
    base = results_root / f"exp_{key}" / "runs" / key
    return sorted(d for d in base.glob(f"{mode}_*") if d.is_dir()) if base.exists() else []


def collect(results_root: Path, mode: str = "lopo"):
    """-> (summary rows, per-fold rows). Only finished folds (both json files present)."""
    summary, per_fold = [], []
    for label, key in EXPERIMENTS:
        folds = []
        for d in _fold_dirs(results_root, key, mode):
            tv, te = d / "training_metrics.json", d / "test_metrics.json"
            if not (tv.exists() and te.exists()):
                continue
            val, test = json.loads(tv.read_text())["validation"], json.loads(te.read_text())
            folds.append((d.name.split("_", 1)[1] if "_" in d.name else d.name, val, test))
        for split_name, idx in (("Validation", 1), ("Test", 2)):
            if not folds:
                summary.append(dict(Split=split_name, Experiment=label, Folds=0,
                                    **{c: NOT_RUN for c in COLS},
                                    TP="", TN="", FP="", FN="", **{"Confusion Matrix": NOT_RUN}, Note="experiment not run yet"))
                continue
            tot = {k: sum(int(f[idx][k]) for f in folds) for k in ("tp", "tn", "fp", "fn")}
            m = metrics_from_counts(tot["tp"], tot["tn"], tot["fp"], tot["fn"])
            summary.append(dict(Split=split_name, Experiment=label, Folds=len(folds), **m))
            for name, val, test in folds:
                src = (val, test)[idx - 1]
                fm = metrics_from_counts(*(int(src[k]) for k in ("tp", "tn", "fp", "fn")))
                stored = float(src["accuracy"]) * 100
                if abs(stored - fm["Accuracy (%)"]) > 1e-6:      # cross-check against the training code
                    fm["Note"] += f"; stored accuracy {stored:.4f} differs"
                per_fold.append(dict(Split=split_name, Experiment=label, Fold=name,
                                     Threshold=src["threshold"], **fm))
    return summary, per_fold


def _fmt(v, col):
    if isinstance(v, str):
        return v
    return f"{v:.2f}" if col == "Accuracy (%)" else f"{v:.4f}"


def _write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _markdown(summary) -> str:
    out = []
    titles = {"Test": "Test set (held-out patients) - headline result",
              "Validation": "Validation set (used to pick the epoch and the threshold, so optimistic)"}
    for split in ("Test", "Validation"):
        out += [f"**{titles[split]}**", "",
                "| Experiment | Accuracy (%) | Recall | Precision | F1 Score |", "|---|---:|---:|---:|---:|"]
        for r in (r for r in summary if r["Split"] == split):
            out.append(f"| {r['Experiment']} | " + " | ".join(_fmt(r[c], c) for c in COLS) + " |")
        out.append("")
        out += [f"Confusion matrices, {split.lower()} (rows = actual, columns = predicted):", "",
                "| Experiment | Actual non-seizure: pred non-seizure (TN) | pred seizure (FP) | Actual seizure: pred non-seizure (FN) | pred seizure (TP) |",
                "|---|---:|---:|---:|---:|"]
        for r in (r for r in summary if r["Split"] == split):
            out.append(f"| {r['Experiment']} | {r['TN']} | {r['FP']} | {r['FN']} | {r['TP']} |")
        out.append("")
    out += ["Seizure = positive class. Counts pooled over all held-out folds; threshold chosen on validation only."]
    return "\n".join(out) + "\n"


def _excel(path: Path, summary, per_fold):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    wb = Workbook()
    head = PatternFill("solid", fgColor="1F3864")
    thin = Side(style="thin", color="BBBBBB")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)

    def sheet(ws, title, rows, cols, widths, note=None):
        ws.title = title
        r0 = 1
        if note:
            ws.cell(1, 1, note).font = Font(italic=True, color="555555")
            ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(cols))
            r0 = 3
        for j, c in enumerate(cols, 1):
            x = ws.cell(r0, j, c)
            x.font, x.fill, x.border = Font(bold=True, color="FFFFFF"), head, box
            x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        best = {}
        for c in COLS:
            vals = [r[c] for r in rows if isinstance(r.get(c), (int, float))]
            best[c] = max(vals) if len(vals) > 1 else None
        for i, r in enumerate(rows, r0 + 1):
            for j, c in enumerate(cols, 1):
                v = r.get(c, "")
                x = ws.cell(i, j, v)
                x.border = box
                if c == "Accuracy (%)" and isinstance(v, (int, float)):
                    x.number_format = "0.00"
                elif c in COLS and isinstance(v, (int, float)):
                    x.number_format = "0.0000"
                if c in COLS:
                    x.alignment = Alignment(horizontal="right" if not isinstance(v, str) else "center")
                    if best[c] is not None and v == best[c]:
                        x.font = Font(bold=True)
                        x.fill = PatternFill("solid", fgColor="E2EFDA")
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[ws.cell(r0, j).column_letter].width = w
        ws.freeze_panes = ws.cell(r0 + 1, 2)

    base = ["Experiment"] + COLS
    ws = wb.active
    sheet(ws, "Test (report table)", [r for r in summary if r["Split"] == "Test"],
          base + ["TP", "TN", "FP", "FN", "Confusion Matrix", "Folds"], [38, 14, 11, 11, 11, 8, 8, 8, 8, 36, 8],
          "TEST set, held-out patients. Seizure = positive class. Bold green = best value in column.")
    sheet(wb.create_sheet(), "Validation", [r for r in summary if r["Split"] == "Validation"],
          base + ["TP", "TN", "FP", "FN", "Confusion Matrix", "Folds"], [38, 14, 11, 11, 11, 8, 8, 8, 8, 36, 8],
          "VALIDATION set. The epoch and threshold were chosen on it, so these numbers are optimistic. Not a test result.")
    sheet(wb.create_sheet(), "Per-fold", per_fold,
          ["Split", "Experiment", "Fold"] + COLS + ["TP", "TN", "FP", "FN", "Threshold", "Note"],
          [12, 36, 10, 14, 11, 11, 11, 7, 7, 7, 7, 11, 40])
    ws = wb.create_sheet("Confusion matrices")
    row = 1
    for split in ("Test", "Validation"):
        for r in (r for r in summary if r["Split"] == split):
            ws.cell(row, 1, f"{split}: {r['Experiment']}").font = Font(bold=True)
            for j, h in enumerate(("", "Pred non-seizure", "Pred seizure"), 1):
                c = ws.cell(row + 1, j, h); c.font, c.fill = Font(bold=True, color="FFFFFF"), head
            ws.cell(row + 2, 1, "Actual non-seizure"); ws.cell(row + 3, 1, "Actual seizure")
            for (i, j), k in (((2, 2), "TN"), ((2, 3), "FP"), ((3, 2), "FN"), ((3, 3), "TP")):
                c = ws.cell(row + i, j, r[k]); c.border = box; c.alignment = Alignment(horizontal="center")
            row += 5
    for col, w in (("A", 40), ("B", 18), ("C", 16)):
        ws.column_dimensions[col].width = w
    ws = wb.create_sheet("Notes")
    for i, t in enumerate([
        "Accuracy = (TP+TN)/(TP+TN+FP+FN) x 100; Recall = TP/(TP+FN); Precision = TP/(TP+FP); F1 = 2PR/(P+R).",
        "Seizure is the positive class. Counts are summed over all finished held-out folds (pooled).",
        "Test values come from test_metrics.json, validation values from training_metrics.json of each fold.",
        "Threshold is chosen on validation only; the test set is used once, after selection.",
        "NOT RUN means that experiment has no finished fold yet. No value is estimated.",
        "With very few seizure windows, accuracy can look high while recall is low: read all four columns."], 1):
        ws.cell(i, 1, t)
    ws.column_dimensions["A"].width = 120
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def run(results_root=None, mode: str = "lopo") -> dict:
    root = Path(results_root) if results_root else ROOT / "results"
    out = root / "comparison"
    summary, per_fold = collect(root, mode)
    fields = ["Split", "Experiment", "Accuracy (%)", "Recall", "Precision", "F1 Score",
              "TP", "TN", "FP", "FN", "Confusion Matrix", "Folds", "Note"]
    _write_csv(out / "classification_comparison.csv", summary, fields)
    for split in ("Test", "Validation"):
        _write_csv(out / f"classification_comparison_{split.lower()}.csv",
                   [r for r in summary if r["Split"] == split], fields[1:])
    _write_csv(out / "classification_comparison_per_fold.csv", per_fold,
               ["Split", "Experiment", "Fold", *COLS, "TP", "TN", "FP", "FN", "Threshold", "Note"])
    (out / "classification_comparison_table.md").write_text(_markdown(summary), encoding="utf-8")
    _excel(out / "classification_comparison.xlsx", summary, per_fold)
    print(_markdown(summary))
    return dict(rows=summary, folds=per_fold)
