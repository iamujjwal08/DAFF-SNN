from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
sys.path.insert(0, str(PROJECT))


def metrics(y, prob, threshold):
    pred = (prob >= threshold).astype(np.int64)
    tp = int(((y==1)&(pred==1)).sum()); tn = int(((y==0)&(pred==0)).sum())
    fp = int(((y==0)&(pred==1)).sum()); fn = int(((y==1)&(pred==0)).sum())
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {'accuracy':(tp+tn)/max(1,tp+tn+fp+fn),'precision':precision,'recall':recall,'f1':f1,
            'specificity':tn/(tn+fp) if tn+fp else 0.0,'tp':tp,'tn':tn,'fp':fp,'fn':fn}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='config/synthetic_classifier.yaml'); args=ap.parse_args()
    cfg=yaml.safe_load((PROJECT/args.config).read_text(encoding='utf-8'))
    tr=cfg['training']; d=cfg['data']; p=cfg['paths']; seed=int(tr['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(int(tr.get('torch_threads',2)))
    device=torch.device('cpu')
    z=np.load(PROJECT/p['prepared_npz'], allow_pickle=False)
    X=z['X'].astype(np.float32); y=z['y'].astype(np.float32); split=z['split']
    ix={s:np.where(split==s)[0] for s in ('train','val','test')}
    # Fit channel normalizer on training windows only (no validation/test leakage).
    train=X[ix['train']]
    mean=train.mean(axis=(0,2),keepdims=True).astype(np.float32)
    std=train.std(axis=(0,2),keepdims=True).astype(np.float32)
    std=np.maximum(std,1e-5)
    X=(X-mean)/std
    # [N,C,2560] -> [N,32,C,80], matching the supplied DAFF-SNN model API.
    X=torch.from_numpy(X.reshape(len(X), int(d['channels']), int(d['time_steps']), int(d['samples_per_step'])).transpose(0,2,1,3).copy())
    Y=torch.from_numpy(y)
    loaders={s:DataLoader(TensorDataset(X[ix[s]],Y[ix[s]]),batch_size=int(tr['batch_size']),shuffle=(s=='train'),num_workers=0) for s in ix}
    from models.daff_snn import DAFFSNN
    model=DAFFSNN(cfg['model'], channels=int(d['channels']), step_len=int(d['samples_per_step'])).to(device)
    with torch.no_grad():
        testout=model(torch.zeros(2,int(d['time_steps']),int(d['channels']),int(d['samples_per_step'])))
    if tuple(testout.shape)!=(2,): raise RuntimeError(f'Unexpected model output shape {testout.shape}')
    pos=float(y[ix['train']].sum()); neg=float(len(ix['train'])-pos)
    pos_weight=torch.tensor([neg/max(pos,1.0)],dtype=torch.float32)
    criterion=nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt=torch.optim.AdamW(model.parameters(),lr=float(tr['learning_rate']),weight_decay=float(tr['weight_decay']))
    outdir=PROJECT/p['output_dir']; outdir.mkdir(parents=True,exist_ok=True)
    best=-1.0; best_threshold=0.5; patience=int(tr['patience']); stale=0; history=[]
    for epoch in range(1,int(tr['epochs'])+1):
        model.train(); losses=[]; correct=0; total=0
        for xb,yb in loaders['train']:
            opt.zero_grad(set_to_none=True); logits=model(xb); loss=criterion(logits,yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),float(tr['grad_clip'])); opt.step()
            losses.append(float(loss.detach())); correct += int(((torch.sigmoid(logits)>=0.5)==(yb>=0.5)).sum()); total += len(yb)
        model.eval(); vp=[]; vy=[]; vloss=[]
        with torch.no_grad():
            for xb,yb in loaders['val']:
                logits=model(xb); vloss.append(float(criterion(logits,yb))); vp.extend(torch.sigmoid(logits).cpu().numpy().tolist()); vy.extend(yb.cpu().numpy().tolist())
        vy=np.asarray(vy,dtype=np.int64); vp=np.asarray(vp)
        # Select threshold on validation only; test is never used for model selection.
        candidates=np.linspace(0.1,0.9,81); scored=[(metrics(vy,vp,float(t))['f1'],float(t)) for t in candidates]
        val_f1,best_t=max(scored,key=lambda q:(q[0],-abs(q[1]-0.5)))
        row={'epoch':epoch,'train_loss':float(np.mean(losses)),'train_accuracy':correct/max(1,total),
             'val_loss':float(np.mean(vloss)),'val_f1':val_f1,'val_threshold':best_t}
        history.append(row); print(json.dumps(row))
        if val_f1>best:
            best=val_f1; best_threshold=best_t; stale=0
            torch.save({'model_state_dict':model.state_dict(),'mean':mean,'std':std,'threshold':best_threshold,
                        'config':cfg,'best_val_f1':best,'epoch':epoch},outdir/'best_model.pt')
        else: stale+=1
        if stale>=patience: print(f'Early stopping at epoch {epoch}'); break
    (outdir/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    print(f'Best validation F1={best:.4f}; selected threshold={best_threshold:.3f}')

if __name__=='__main__': main()
