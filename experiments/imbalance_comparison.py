from experiments.runner import compare


def run(cfg, folds=None):
    return compare(cfg, "imbalance_comparison", "imbalance_comparison.csv", "imbalance", "strategy", ['none','weighted_bce','focal','balanced_sampler','undersample','augment','combined'], folds)
