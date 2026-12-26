"""Train one fold, resumable. Model selection and threshold use VALIDATION data only."""
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from balancing.balanced_sampler import BalancedBatchSampler, weighted_sampler
from balancing.imbalance_experiments import build_plan
from evaluation.metrics import choose_threshold, compute_metrics
from models.daff_snn import build_model
from preprocessing.normalization import ChannelNormalizer
from training import checkpoint
from training.dataset import EEGWindows
from training.early_stopping import EarlyStopping
from training.loss import build_loss
from training.validate import predict
from utils.common import get_logger, set_seed, write_csv, write_json


def _loader(cfg, store, plan, norm, epoch):
    t, bs, seed = cfg["train"], cfg["train"]["batch_size"], cfg["train"]["seed"]
    ds = EEGWindows(store, plan.indices, norm, cfg["model"]["time_steps"],
                    cfg["imbalance"]["augment_prob"] if plan.augment else 0.0)
    y = store.labels[plan.indices]
    if plan.balanced and cfg["imbalance"]["sampler"] == "weighted":
        return DataLoader(ds, bs, sampler=weighted_sampler(y, seed + epoch),
                          num_workers=t["num_workers"], drop_last=len(ds) % bs == 1)
    if plan.balanced:
        s = BalancedBatchSampler(y, bs, cfg["imbalance"]["batch_pos_fraction"], seed)
        s.set_epoch(epoch)
        return DataLoader(ds, batch_sampler=s, num_workers=t["num_workers"])
    g = torch.Generator().manual_seed(seed + epoch)
    return DataLoader(ds, bs, shuffle=True, generator=g, num_workers=t["num_workers"],
                      drop_last=len(ds) % bs == 1)          # BatchNorm-friendly


def _mine(cfg, model, store, norm, train_idx, epoch) -> np.ndarray:
    c = cfg["imbalance"]
    neg = train_idx[store.labels[train_idx] == 0]
    rng = np.random.default_rng(cfg["train"]["seed"] + 1000 + epoch)
    cand = rng.choice(neg, min(len(neg), c["hard_negative_candidates"]), replace=False)
    ds = EEGWindows(store, cand, norm, cfg["model"]["time_steps"])
    _, p, _, _ = predict(model, ds, cfg["train"]["eval_batch_size"])
    return cand[np.argsort(-p)[: c["hard_negative_pool"]]]


def train_fold(cfg, store, train_idx, val_idx, run_dir, ckpt_dir) -> None:
    t = cfg["train"]
    log = get_logger(run_dir / "training_log.txt")
    if t["threads"]:
        torch.set_num_threads(t["threads"])
    set_seed(t["seed"])
    if not store.labels[val_idx].any():
        raise ValueError("validation set has no seizure window; change split.seed/val_subjects")
    norm = ChannelNormalizer().fit(store, train_idx, seed=t["seed"])
    model = build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    stopper = EarlyStopping(t["patience"])
    val_ds = EEGWindows(store, val_idx, norm, cfg["model"]["time_steps"])
    history, start, hard = [], 1, np.zeros(0, np.int64)
    fingerprint = repr((cfg["model"], cfg["imbalance"], cfg["data"], t["lr"], t["batch_size"], t["seed"]))
    last, best = ckpt_dir / "last_checkpoint.pth", ckpt_dir / "best_model.pth"
    if last.exists():
        ck = checkpoint.load(last)
        if ck["fingerprint"] != fingerprint:
            raise RuntimeError(f"{last} was made with another configuration; use a new --name")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        stopper.load(ck["stopper"])
        torch.set_rng_state(ck["rng"])
        history, start, hard = ck["history"], ck["epoch"] + 1, ck["hard"]
        log.info("resuming from epoch %d", start)
    for epoch in range(start, t["epochs"] + 1):
        if stopper.stop:
            break
        tic = time.time()
        every = cfg["imbalance"]["hard_negative_every"]
        if every and epoch > 1 and (epoch - 1) % every == 0:
            hard = _mine(cfg, model, store, norm, train_idx, epoch)
        plan = build_plan(cfg, store.labels, train_idx, hard, epoch)
        loss_fn = build_loss(plan, cfg["imbalance"]["focal_gamma"])
        model.train()
        total, seen, ys, ps = 0.0, 0, [], []
        for x, y in _loader(cfg, store, plan, norm, epoch):
            opt.zero_grad(set_to_none=True)
            z = model(x)
            loss = loss_fn(z, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            total += float(loss) * len(y)
            seen += len(y)
            ys.append(y.numpy())
            ps.append(torch.sigmoid(z).detach().numpy())
        tr = compute_metrics(np.concatenate(ys), np.concatenate(ps))
        yv, pv, vloss, spike = predict(model, val_ds, t["eval_batch_size"])
        vm = compute_metrics(yv, pv)
        score = vm[t["select_metric"]]
        is_best = stopper.step(score)
        history.append(dict(epoch=epoch, train_loss=total / seen, val_loss=vloss,
                            train_accuracy=tr["accuracy"], val_accuracy=vm["accuracy"],
                            val_precision=vm["precision"], val_recall=vm["recall"], val_f1=vm["f1"],
                            val_pr_auc=vm["pr_auc"], seconds=time.time() - tic))
        state = dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                     stopper=stopper.state(), history=history, hard=hard,
                     rng=torch.get_rng_state(), fingerprint=fingerprint, normalizer=norm.state())
        if is_best:
            checkpoint.save(best, state)
        checkpoint.save(last, state)
        write_csv(run_dir / "history.csv", history)
        log.info("epoch %d loss %.4f val_loss %.4f val_pr_auc %.4f val_recall %.3f (%.0f s)%s",
                 epoch, total / seen, vloss, vm["pr_auc"], vm["recall"],
                 history[-1]["seconds"], " *best" if is_best else "")
    ck = checkpoint.load(best)
    model.load_state_dict(ck["model"])
    yv, pv, _, _ = predict(model, val_ds, t["eval_batch_size"])
    thr = choose_threshold(yv, pv, t["threshold_rule"], t["target_sensitivity"])
    ck["threshold"] = thr
    checkpoint.save(best, ck)
    write_json(run_dir / "training_metrics.json",
               dict(best_epoch=ck["epoch"], epochs_run=len(history), threshold=thr,
                    validation=compute_metrics(yv, pv, thr),
                    training_windows_per_epoch=len(build_plan(cfg, store.labels, train_idx).indices)))
    from evaluation.plots import training_curves
    training_curves(history, run_dir)
