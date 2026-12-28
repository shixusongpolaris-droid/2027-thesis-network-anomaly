# -*- coding: utf-8 -*-
"""Train/save victim4 full AE state for live candidate rule."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); Tmu=T0[tr_row].mean(0); Tsd=T0[tr_row].std(0); Tsd[Tsd<1e-6]=1; Tstd=np.clip((T0-Tmu)/Tsd,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); cs=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
d=pd.read_csv(LAB/'new_machine4_normal_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); X=np.hstack([Xf,T]); y=(d['y'].to_numpy()!=0).astype(int); wn=d['window_1min'].astype(str).str[11:16].to_numpy(); ws=sorted(pd.unique(wn)); tw=set(ws[:7]); mtr=np.isin(wn,list(tw)); mcal=~mtr; Xtr=np.vstack([cs,X[mtr]]); maxn=int(pd.Series(wn[mtr]).value_counts().max()); print('train',Xtr.shape,'maxn',maxn,flush=True)
class AE(nn.Module):
    def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); Bt=torch.tensor(np.clip(ss.transform(X),-10,10).astype(np.float32)); states=[]; scores=[]
for seed in [42,2027,3407]:
    torch.manual_seed(seed); np.random.seed(seed); m=AE(99); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
    for ep in range(80):
        perm=torch.randperm(n)
        for i in range(0,n,bs):
            b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
    m.eval(); states.append({k:v.detach().cpu() for k,v in m.state_dict().items()})
    with torch.no_grad(): scores.append(((m(Bt)-Bt)**2).mean(1).numpy())
s=np.mean(scores,0); thr=float(np.quantile(s[mcal],.99)); print('threshold',thr,'cal FPR',float((s[mcal]>thr).mean()),flush=True)
torch.save({'state_dicts':states,'scaler_mean':ss.mean_.astype(np.float32),'scaler_scale':ss.scale_.astype(np.float32),'threshold':thr,'max_normal_window_flows':maxn,'meta':{'source':'CICIDS2017 Normal 30k + victim4 Normal 7 windows train; 4 windows calibration','window_score':'mean; alert full_frac/n rule'}},LAB/'live_ae_v4_state.pt'); print('saved',flush=True)
