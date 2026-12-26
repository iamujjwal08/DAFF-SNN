"""Command line entry point. Run 'python main.py -h'."""
import argparse
import importlib
from utils.common import load_config, path_of

EXPERIMENTS = {"imbalance": "imbalance_comparison", "encoder": "encoder_comparison",
               "attention": "attention_ablation", "fusion": "fusion_comparison",
               "timesteps": "timestep_experiment"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "summary", "train", "experiment", "benchmark",
                                        "report", "figure", "compare"])
    ap.add_argument("what", nargs="?", help="experiment name, or EDF path for 'figure'")
    ap.add_argument("--config", nargs="+", help="override file(s), e.g. config/cpu_config.yaml config/exp_tvd.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="key=value, e.g. train.epochs=30")
    ap.add_argument("--folds", nargs="*", help="held-out subjects, e.g. chb01 chb03 (default: all)")
    ap.add_argument("--name", default="daff_snn", help="run name (separate checkpoints/results)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.command == "prepare":
        from preprocessing.prepare_dataset import prepare
        prepare(cfg)
    elif a.command == "summary":
        from experiments import sampling_summary
        sampling_summary.run(cfg, a.folds)
    elif a.command == "train":
        from evaluation import patient_evaluation
        print(patient_evaluation.run(cfg, a.name, a.folds))
    elif a.command == "experiment":
        if a.what not in EXPERIMENTS:
            ap.error(f"experiment must be one of {list(EXPERIMENTS)}")
        importlib.import_module(f"experiments.{EXPERIMENTS[a.what]}").run(cfg, a.folds)
    elif a.command == "benchmark":
        benchmark(cfg)
    elif a.command == "figure":
        from evaluation.plots import raw_vs_filtered
        from preprocessing.filtering import bandpass
        from preprocessing.load_edf import load_edf
        d = cfg["data"]
        raw, _ = load_edf(a.what, d["channels"], d["sfreq"])
        filt = bandpass(raw, d["sfreq"], *d["bandpass"], order=d["filter_order"])
        n = 10 * d["sfreq"]
        raw_vs_filtered(raw[0, :n], filt[0, :n], d["sfreq"], d["channels"][0],
                        path_of(cfg, "results_dir") / "figures/raw_vs_filtered.png")
    elif a.command == "compare":
        from evaluation import comparison
        comparison.run(mode=a.what or "lopo")
    else:
        from experiments import report
        report.run(cfg)


def benchmark(cfg):
    """Measure one training step on this machine to plan run times."""
    import time
    import torch
    from models.daff_snn import build_model
    model = build_model(cfg)
    bs = cfg["train"]["batch_size"]
    x, y = torch.randn(bs, *model.shape), torch.randint(0, 2, (bs,)).float()
    opt = torch.optim.Adam(model.parameters())
    for i in range(6):
        if i == 1:
            tic = time.time()
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
        opt.step()
    sec = (time.time() - tic) / 5
    print(f"parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"batch {bs}: {sec:.3f} s/step -> {sec / bs * 1000:.1f} s per 1000 training windows")
    n = cfg["train"]["eval_batch_size"]
    model.eval()
    with torch.no_grad():
        z = torch.randn(n, *model.shape)
        tic = time.time()
        model(z)
    print(f"inference: {(time.time() - tic) / n * 1000:.1f} s per 1000 windows (EDF reading excluded)")


if __name__ == "__main__":
    main()
