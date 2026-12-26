from experiments.runner import compare


def run(cfg, folds=None):
    return compare(cfg, "encoder_comparison", "encoder_comparison.csv", "model", "encoder", ['poisson','conv','ds'], folds)
