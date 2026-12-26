# -*- coding: utf-8 -*-
"""Train and save the benign-only AE used by the live monitor (CICIDS normal + c8 normal)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); mu=T0[tr_row].mean(0); sd=T0[tr_row].std(0); sd[sd<1e-6]=1; Tstd=np.clip((T0-mu)/sd,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); cs=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
d=pd.read_csv(LAB/'lab_campaign8_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); X=np.hstack([Xf,T]); y=(d['y'].to_numpy()!=0).astype(int)
ni=np.flatnonzero(y==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]; Xtr=np.vstack([cs,X[itr]]); print('train',Xtr.shape,'cal',len(ical),flush=True)
class AE(nn.Module):
    def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); B=np.clip(ss.transform(X),-10,10).astype(np.float32); At=torch.tensor(A); Bt=torch.tensor(B); states=[]; scores=[]
for seed in [42,2027,3407]:
    torch.manual_seed(seed); np.random.seed(seed); m=AE(A.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A); At=torch.tensor(A)
    for ep in range(80):
        perm=torch.randperm(n)
        for i in range(0,n,bs):
            b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): s=((m(Bt)-Bt)**2).mean(1).numpy()
    scores.append(s); states.append({k:v.detach().cpu() for k,v in m.state_dict().items()}); print('seed',seed,'done',flush=True)
s=np.mean(scores,0); thr=float(np.quantile(s[ical],.99)); print('threshold',thr,'c8 mean',float(s.mean()),flush=True)
state={'state_dicts':states,'scaler_mean':ss.mean_.astype(np.float32),'scaler_scale':ss.scale_.astype(np.float32),'threshold':thr,'meta':{'source':'CICIDS2017 Normal 30k + campaign8 Normal 70%, 3 seeds; calibration 30%','window_score':'mean flow AE score'}}
torch.save(state, LAB/'live_ae_state.pt'); print('saved',LAB/'live_ae_state.pt',flush=True)
