# -*- coding: utf-8 -*-
"""Layer-2 strict benign-only anomaly detection:
train on CICIDS2017 Normal only (no VM data), freeze, use target VM Normal only for threshold,
then evaluate on target VM attacks.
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
torch.set_num_threads(4); LAB=Path(EXPERIMENTS)/'vm_lab'
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); mu=T0[tr_row].mean(0); sd=T0[tr_row].std(0); sd[sd<1e-6]=1; Tstd=np.clip((T0-mu)/sd,-20,20).astype(np.float32); Ttr=Tstd[tr_row]
Xc_flow=np.concatenate([g['flow'].x.numpy() for g in tr]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); assert len(Xc_flow)==len(Ttr) and len(yc)==len(Ttr)
Xc=np.hstack([Xc_flow,Ttr]); norm=Xc[yc==0]; rng=np.random.RandomState(42); sample=norm[rng.choice(len(norm),min(30000,len(norm)),replace=False)]; print('CICIDS train normal total',len(norm),'sampled',len(sample),'dim',sample.shape[1],flush=True)

def load(tag):
    d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); return np.hstack([Xf,T]), (d['y'].to_numpy()!=0).astype(int)
data={t:load(t) for t in ['lab_campaign','lab_campaign2','lab_campaign3','lab_campaign4','lab_campaign5']}

class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
def ae_scores(seed):
    ss=StandardScaler().fit(sample); A=np.clip(ss.transform(sample),-10,10).astype(np.float32); At=torch.tensor(A); torch.manual_seed(seed); np.random.seed(seed); m=AE(A.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
    for ep in range(80):
        perm=torch.randperm(n)
        for i in range(0,n,bs):
            b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
    m.eval(); out={}
    with torch.no_grad():
        for t,(X,y) in data.items(): B=np.clip(ss.transform(X),-10,10).astype(np.float32); out[t]=((m(torch.tensor(B))-torch.tensor(B))**2).mean(1).numpy()
    return out
def if_scores(seed):
    ss=StandardScaler().fit(sample); A=np.clip(ss.transform(sample),-10,10); m=IsolationForest(n_estimators=300,random_state=seed,n_jobs=4).fit(A); out={}
    for t,(X,y) in data.items(): out[t]=-m.score_samples(np.clip(ss.transform(X),-10,10))
    return out
S={'autoencoder':[ae_scores(s) for s in [42,2027,3407]],'isolation_forest':[if_scores(s) for s in [42,2027,3407]]}
res={}
for name,runs in S.items():
    res[name]={}
    for t in data:
        y=data[t][1]; s=np.mean([r[t] for r in runs],0); sp=s[y==0]; sa=s[y==1]; d0={'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s))}
        for fp in [.01,.05]:
            thr=float(np.quantile(sp,1-fp)); d0[f'recall@tgtFPR{fp:.0%}']=float((sa>thr).mean())
        res[name][t]=d0; print(name,t,{k:round(v,4) for k,v in d0.items()},flush=True)
(LAB/'cicids_normal_anomaly_metrics.json').write_text(json.dumps(res,indent=1),encoding='utf-8'); print('saved',flush=True)
