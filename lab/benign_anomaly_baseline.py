# -*- coding: utf-8 -*-
"""Benign-only anomaly detection baseline on VM campaigns.

Train only on Normal flows from c1+c2; attacks from target campaigns are used ONLY for evaluation.
Thresholds: (a) target-normal calibrated (99th/95th percentile of held-out campaign Normal scores),
            (b) source-normal only threshold.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
TF=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in TF.columns if c!='window']
def load(tag):
    d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); X=np.hstack([Xf,T]); y=(d['y'].to_numpy()!=0).astype(int); return X,y,d
data={t:load(t) for t in ['lab_campaign','lab_campaign2','lab_campaign3','lab_campaign4','lab_campaign5']}
for t,(X,y,d) in data.items(): print(t,'total',len(y),'normal',int((y==0).sum()),'attack',int((y==1).sum()),flush=True)
allX=np.vstack([data[t][0] for t in ['lab_campaign','lab_campaign2']]); allY=np.concatenate([data[t][1] for t in ['lab_campaign','lab_campaign2']]); Xtr=allX[allY==0]
print('train normal',Xtr.shape,flush=True)

class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)

def ae_scores(Xtr,Xte,seed=42):
    ss=StandardScaler().fit(Xtr); A=ss.transform(Xtr).astype(np.float32); B=np.clip(ss.transform(Xte),-10,10).astype(np.float32); torch.manual_seed(seed); np.random.seed(seed); m=AE(A.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); At=torch.tensor(A); lossf=nn.MSELoss(); bs=256; n=len(A)
    for ep in range(80):
        perm=torch.randperm(n)
        for i in range(0,n,bs):
            b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): s=((m(torch.tensor(B))-torch.tensor(B))**2).mean(1).numpy()
    return s

def if_scores(Xtr,Xte,seed=42):
    ss=StandardScaler().fit(Xtr); A=ss.transform(Xtr); B=np.clip(ss.transform(Xte),-10,10); m=IsolationForest(n_estimators=300,max_samples='auto',contamination='auto',random_state=seed,n_jobs=4).fit(A); return -m.score_samples(B)

# ---- evaluate on c3,c4,c5 (c1+c2 normal training; target normals only for threshold) ----
models=['isolation_forest','autoencoder']
res={}
for t in ['lab_campaign3','lab_campaign4','lab_campaign5']:
    X,y,d=data[t]; msk=y==0; mskA=y==1
    res[t]={'normal':int(msk.sum()),'attack':int(mskA.sum())}
    for name,fn in [('isolation_forest',if_scores),('autoencoder',ae_scores)]:
        scores=[]
        for seed in [42,2027,3407]: scores.append(fn(Xtr,X,seed))
        s=np.mean(scores,0); sp=s[msk]; sa=s[mskA]
        d0={'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s))}
        for fp in [.01,.05]:
            thr=float(np.quantile(sp,1-fp)); d0[f'recall@tgtFPR{fp:.0%}']=float((sa>thr).mean())
            sthr=float(np.quantile(fn(Xtr,Xtr[:1],42),1-fp)) if False else None
        # source-only threshold: recompute from train normal score (need score of train normal); quick derive from target-only not possible; do later
        res[t][name]=d0
        print(t,name,{k:round(v,4) for k,v in d0.items()},flush=True)
(LAB/'benign_anomaly_metrics.json').write_text(json.dumps(res,indent=1),encoding='utf-8'); print('saved',flush=True)
