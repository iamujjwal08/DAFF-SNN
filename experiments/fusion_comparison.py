from experiments.runner import compare


def run(cfg, folds=None):
    return compare(cfg, "fusion_comparison", "fusion_comparison.csv", "model", "fusion", ['cat','cross','asfm'], folds)
