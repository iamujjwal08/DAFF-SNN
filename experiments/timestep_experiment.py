from experiments.runner import compare


def run(cfg, folds=None):
    return compare(cfg, "timestep_experiment", "timestep_comparison.csv", "model", "time_steps", [16,24,32,48,64], folds)
