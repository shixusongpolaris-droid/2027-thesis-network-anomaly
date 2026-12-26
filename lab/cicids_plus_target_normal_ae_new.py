# -*- coding: utf-8 -*-
"""External Normal + target Normal training (no attack labels), target Normal calibration split.

For each target campaign: split its Normal flows 70/30 into train/calibration;
train AE on CICIDS2017 Normal (30k sample) + target-normal-train;
threshold from target-normal-calibration 99% quantile; attacks only evaluation.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
torch.set_num_threads(4); LAB=Path(EXPERIMENTS)/'vm_lab'
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); mu=T0[tr_row].mean(0); sd=T0[tr_row].std(0); sd[sd<1e-6]=1; Tstd=np.clip((T0-mu)/sd,-20,20).astype(np.float32); Ttr=Tstd[tr_row]; Xc_flow=np.concatenate([g['flow'].x.numpy() for g in tr]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); Xc=np.hstack([Xc_flow,Ttr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); cidx=rng.choice(len(cn),min(30000,len(cn)),replace=False); cs=cn[cidx]; print('CICIDS normal sample',len(cs),flush=True)
def load(tag):
    d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); return np.hstack([Xf,T]), (d['y'].to_numpy()!=0).astype(int)
import os
data={t:load(t) for t in os.environ.get('TAGS','lab_campaign6').split(',')}
class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
def train_scores(Xtrain,Xtarget,seed):
    ss=StandardScaler().fit(Xtrain); A=np.clip(ss.transform(Xtrain),-10,10).astype(np.float32); B=np.clip(ss.transform(Xtarget),-10,10).astype(np.float32); torch.manual_seed(seed); np.random.seed(seed); m=AE(A.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A); At=torch.tensor(A)
    for ep in range(80):
        perm=torch.randperm(n)
        for i in range(0,n,bs):
            b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): s=((m(torch.tensor(B))-torch.tensor(B))**2).mean(1).numpy()
    return s
res={}; score_store={}
for t,(X,y) in data.items():
    ni=np.flatnonzero(y==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]; Xtr=np.vstack([cs,X[itr]]); print('\n',t,'target normal train/cal',len(itr),len(ical),'attack',int((y==1).sum()),'train total',len(Xtr),flush=True)
    scores=[train_scores(Xtr,X,seed) for seed in [42,2027,3407]]; s=np.mean(scores,0); sp=s[ical]; sa=s[y==1]; thr1=float(np.quantile(sp,.99)); thr5=float(np.quantile(sp,.95)); d={'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s)),'recall@tgtFPR1%':float((sa>thr1).mean()),'recall@tgtFPR5%':float((sa>thr5).mean()),'cal_normal':len(ical),'attack':int((y==1).sum())}
    res[t]=d; score_store[t]=s; print(t,{k:round(v,4) if isinstance(v,float) else v for k,v in d.items()},flush=True)
np.savez_compressed(LAB/(os.environ.get('OUT','cicids_plus_target_normal_ae_new_metrics')+'_scores.npz'),**score_store); (LAB/(os.environ.get('OUT','cicids_plus_target_normal_ae_new_metrics')+'.json')).write_text(json.dumps(res,indent=1),encoding='utf-8'); print('saved',flush=True)
