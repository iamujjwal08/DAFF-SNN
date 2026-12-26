from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def binary_metrics(y, prob, threshold):
    pred = (prob >= threshold).astype(np.int64)
    tp = int(((y==1)&(pred==1)).sum()); tn = int(((y==0)&(pred==0)).sum())
    fp = int(((y==0)&(pred==1)).sum()); fn = int(((y==1)&(pred==0)).sum())
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"accuracy": (tp+tn)/max(1,tp+tn+fp+fn), "precision": precision,
            "recall": recall, "f1": f1, "specificity": tn/(tn+fp) if tn+fp else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/synthetic_classifier.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT/args.config).read_text(encoding="utf-8"))
    tr, d, p = cfg["training"], cfg["data"], cfg["paths"]
    seed = int(tr["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(int(tr.get("torch_threads", 2)))
    z = np.load(ROOT/p["prepared_npz"], allow_pickle=False)
    X = z["X"].astype(np.float32); y = z["y"].astype(np.float32); split = z["split"]
    ix = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    if any(len(ix[s]) == 0 for s in ix):
        raise ValueError(f"Empty split: {{k:len(v) for k,v in ix.items()}}")
    # Train-only normalization.
    train_x = X[ix["train"]]
    mean = train_x.mean(axis=(0,2), keepdims=True).astype(np.float32)
    std = np.maximum(train_x.std(axis=(0,2), keepdims=True), 1e-5).astype(np.float32)
    X = (X-mean)/std
    X = torch.from_numpy(X.reshape(len(X), int(d["channels"]), int(d["time_steps"]),
                                   int(d["samples_per_step"])).transpose(0,2,1,3).copy())
    Y = torch.from_numpy(y)
    from balancing.eeg_augmentation import augment_window
    class TrainDataset(torch.utils.data.Dataset):
        def __len__(self): return len(ix["train"])
        def __getitem__(self, j):
            x, label = X[ix["train"][j]], Y[ix["train"][j]]
            if bool(tr.get("augmentation", True)):
                x = augment_window(x, float(tr.get("augmentation_noise_std", .015)),
                                   float(tr.get("augmentation_scale_min", .95)),
                                   float(tr.get("augmentation_scale_max", 1.05)))
            return x, label
    train_loader = DataLoader(TrainDataset(), batch_size=int(tr["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(TensorDataset(X[ix["val"]], Y[ix["val"]]), batch_size=int(tr["batch_size"]), shuffle=False)
    from models.daff_snn import DAFFSNN
    model = DAFFSNN(cfg["model"], channels=int(d["channels"]),
                    step_len=int(d["samples_per_step"])).cpu()
    with torch.no_grad():
        dummy = model(torch.zeros(2, int(d["time_steps"]), int(d["channels"]), int(d["samples_per_step"])))
    if tuple(dummy.shape) != (2,):
        raise RuntimeError(f"Expected model output [B], got {tuple(dummy.shape)}")
    pos = float(y[ix["train"]].sum()); neg = float(len(ix["train"])-pos)
    pos_weight = torch.tensor([neg/max(pos,1.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr["learning_rate"]),
                            weight_decay=float(tr["weight_decay"]))
    outdir = ROOT/p["output_dir"]; outdir.mkdir(parents=True, exist_ok=True)
    best, best_threshold, stale, history = -1.0, .5, 0, []
    for epoch in range(1, int(tr["epochs"])+1):
        model.train(); losses=[]; correct=0; total=0
        for xb, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(xb); loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(tr.get("grad_clip",1.0)))
            opt.step()
            losses.append(float(loss.detach()))
            correct += int(((torch.sigmoid(logits)>=.5)==(yb>=.5)).sum()); total += len(yb)
        model.eval(); vp=[]; vy=[]; vloss=[]
        with torch.no_grad():
            for xb,yb in val_loader:
                logits=model(xb); vloss.append(float(criterion(logits,yb)))
                vp.extend(torch.sigmoid(logits).numpy().tolist()); vy.extend(yb.numpy().tolist())
        vy=np.asarray(vy,dtype=np.int64); vp=np.asarray(vp)
        candidates=np.linspace(.1,.9,81)
        scored=[(binary_metrics(vy,vp,float(t))["f1"], float(t)) for t in candidates]
        val_f1, threshold=max(scored, key=lambda q:(q[0],-abs(q[1]-.5)))
        row={"epoch":epoch,"train_loss":float(np.mean(losses)),
             "train_accuracy":correct/max(1,total),"val_loss":float(np.mean(vloss)),
             "val_f1":float(val_f1),"val_threshold":float(threshold)}
        history.append(row); print(json.dumps(row))
        if val_f1 > best:
            best, best_threshold, stale = val_f1, threshold, 0
            torch.save({"model_state_dict":model.state_dict(),"mean":mean,"std":std,
                        "threshold":best_threshold,"config":cfg,"best_val_f1":best,"epoch":epoch},
                       outdir/"best_model.pt")
        else:
            stale += 1
        if stale >= int(tr["patience"]):
            print(f"Early stopping at epoch {epoch}")
            break
    (outdir/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    print(f"Best validation F1={best:.4f}; threshold={best_threshold:.3f}")
    print(f"Saved checkpoint and history in {outdir}")


if __name__ == "__main__":
    main()
