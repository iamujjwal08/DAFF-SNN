from experiments.runner import compare


def run(cfg, folds=None):
    return compare(cfg, "attention_ablation", "attention_ablation.csv", "model", "attention", ['none','channel','temporal','dual'], folds)
