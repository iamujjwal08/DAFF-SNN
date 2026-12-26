from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score, classification_report)
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT
sys.path.insert(0,str(PROJECT))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='config/synthetic_classifier.yaml'); args=ap.parse_args()
    cfg=yaml.safe_load((PROJECT/args.config).read_text(encoding='utf-8'))
    p=cfg['paths']; d=cfg['data']
    z=np.load(PROJECT/p['prepared_npz'],allow_pickle=False)
    X=z['X'].astype(np.float32); y=z['y'].astype(np.int64); split=z['split']
    idx=np.where(split=='test')[0]
    ckpt=torch.load(PROJECT/p['output_dir']/'best_model.pt',map_location='cpu',weights_only=False)
    X=(X-ckpt['mean'])/np.maximum(ckpt['std'],1e-5)
    X=torch.from_numpy(X.reshape(len(X),int(d['channels']),int(d['time_steps']),int(d['samples_per_step'])).transpose(0,2,1,3).copy())
    from models.daff_snn import DAFFSNN
    model=DAFFSNN(cfg['model'],channels=int(d['channels']),step_len=int(d['samples_per_step']))
    model.load_state_dict(ckpt['model_state_dict']); model.eval()
    probs=[]
    with torch.no_grad():
        for batch in torch.split(X[idx],int(cfg['training']['batch_size'])):
            probs.extend(torch.sigmoid(model(batch)).numpy().tolist())
    probs=np.asarray(probs); yt=y[idx]; threshold=float(ckpt['threshold']); pred=(probs>=threshold).astype(np.int64)
    tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
    result={'task':'synthetic seizure-like event detection; not clinical seizure detection',
      'test_windows':int(len(idx)),'threshold_selected_on_validation':threshold,
      'accuracy':float(accuracy_score(yt,pred)),
      'precision':float(precision_score(yt,pred,zero_division=0)),
      'recall':float(recall_score(yt,pred,zero_division=0)),
      'f1':float(f1_score(yt,pred,zero_division=0)),
      'specificity':float(tn/(tn+fp)) if tn+fp else 0.0,
      'roc_auc':float(roc_auc_score(yt,probs)) if len(np.unique(yt))==2 else None,
      'pr_auc_average_precision':float(average_precision_score(yt,probs)) if len(np.unique(yt))==2 else None,
      'confusion_matrix':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)},
      'classification_report':classification_report(yt,pred,labels=[0,1],target_names=['non-event','synthetic-event'],zero_division=0,output_dict=True)}
    out=PROJECT/p['output_dir']; (out/'test_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    hist=json.loads((out/'history.json').read_text(encoding='utf-8'))
    epochs=[r['epoch'] for r in hist]
    plt.figure(figsize=(8,4)); plt.plot(epochs,[r['train_loss'] for r in hist],label='Train loss'); plt.plot(epochs,[r['val_loss'] for r in hist],label='Validation loss'); plt.xlabel('Epoch'); plt.ylabel('BCE loss'); plt.legend(); plt.tight_layout(); plt.savefig(out/'loss_curve.png',dpi=160); plt.close()
    plt.figure(figsize=(8,4)); plt.plot(epochs,[r['val_f1'] for r in hist],label='Validation F1'); plt.xlabel('Epoch'); plt.ylabel('F1'); plt.ylim(0,1.05); plt.legend(); plt.tight_layout(); plt.savefig(out/'validation_f1_curve.png',dpi=160); plt.close()
    with (out/'test_predictions.csv').open('w',encoding='utf-8') as f:
        f.write('simulation,start_sample,true_label,predicted_label,event_probability\n')
        for i,pr,pred_i in zip(idx,probs,pred): f.write(f"{int(z['simulation'][i])},{int(z['start_sample'][i])},{int(y[i])},{int(pred_i)},{float(pr):.8f}\n")
    print(json.dumps(result,indent=2)); print(f'Outputs saved to {out}')

if __name__=='__main__': main()
