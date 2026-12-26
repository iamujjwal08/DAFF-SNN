"""What each strategy would feed the model for one fold (no training needed)."""
from balancing.imbalance_experiments import STRATEGIES, build_plan
from preprocessing.splits import lopo_split, subjects
from preprocessing.store import WindowStore
from utils.common import deep_merge, path_of, write_csv


def run(cfg, folds=None):
    store = WindowStore(path_of(cfg, "processed_dir"))
    rows, weights = [], []
    for sub in folds or subjects(store):
        tr, _, _ = lopo_split(store, sub, cfg["split"]["val_subjects"], cfg["split"]["seed"])
        for name in STRATEGIES:
            p = build_plan(deep_merge(cfg, {"imbalance": {"strategy": name}}), store.labels, tr)
            y = store.labels[p.indices]
            rows.append(dict(fold=sub, strategy=name, windows=len(y), seizure=int(y.sum()),
                             non_seizure=int(len(y) - y.sum()), balanced_batches=p.balanced,
                             augmentation=p.augment, loss=p.loss))
        n, pos = len(tr), int(store.labels[tr].sum())
        weights.append(dict(fold=sub, train_windows=n, seizure=pos, pos_weight=(n - pos) / pos))
    res = path_of(cfg, "results_dir") / "csv"
    write_csv(res / "sampling_summary.csv", rows)
    write_csv(res / "class_weight_summary.csv", weights)
