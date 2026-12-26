# -*- coding: utf-8 -*-
"""Feature-group ablation for benign-only AE on new-background campaigns c6/c7/c8.
Train: CICIDS2017 Normal 30k + target Normal 70%; threshold target Normal 30%; no attack labels.
Compare full / no-volume / timing+structure / temporal-only.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); Tmu=T0[tr_row].mean(0); Tsd=T0[tr_row].std(0); Tsd[Tsd<1e-6]=1; Tstd=np.clip((T0-Tmu)/Tsd,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); cs=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
def load(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); return np.hstack([Xf,T]),(d['y'].to_numpy()!=0).astype(int),d['y'].to_numpy()
data={t:load(t) for t in ['lab_campaign6','lab_campaign7','lab_campaign8']}
FULL=list(range(99)); VOL=[1,2,3,4,13,14,33,34,35,36,51,52,53,54,55,56,57,58,59,60,61,62,63,66,76,78,83,85,89,91,93]
NO_VOL=[i for i in range(99) if i not in VOL]
TIMING=sorted(set([0]+list(range(15,29))+list(range(29,33))+list(range(42,47))+[64,65,67]+list(range(68,76))+[77,79,80,81,82,84,86,87,88,90,92,94,95,96,97,98]))
TEMP=list(range(76,99))
SUBS={'full':FULL,'no_volume':NO_VOL,'timing_structure':TIMING,'temporal_only':TEMP}
print({k:len(v) for k,v in SUBS.items()},flush=True)
class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
res={}
for sname,idx in SUBS.items():
    idx=np.array(idx); res[sname]={}
    for tag,(X,y,y4) in data.items():
        ni=np.flatnonzero(y==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]; Xtr=np.vstack([cs[:,idx],X[itr][:,idx]]); Xt=X[:,idx]
        ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); B=np.clip(ss.transform(Xt),-10,10).astype(np.float32); At=torch.tensor(A); Bt=torch.tensor(B); scores=[]
        for seed in [42,2027,3407]:
            torch.manual_seed(seed); np.random.seed(seed); m=AE(len(idx)); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
            for ep in range(80):
                perm=torch.randperm(n)
                for i in range(0,n,bs):
                    b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad(): scores.append(((m(Bt)-Bt)**2).mean(1).numpy())
        s=np.mean(scores,0); spc=s[ical]; sa=s[y==1]; thr=float(np.quantile(spc,.99)); d={'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s)),'recall@tgtFPR1%':float((sa>thr).mean())}
        for cls,name in [(1,'Scan'),(2,'DoS'),(3,'Brute')]:
            m=y4==cls; d[f'recall_{name}']=float((s[m]>thr).mean()) if m.sum() else None
        res[sname][tag]=d; print(sname,tag,{k:round(v,4) if isinstance(v,float) else v for k,v in d.items()},flush=True)
(LAB/'anomaly_feature_ablation.json').write_text(json.dumps(res,indent=1),encoding='utf-8'); print('saved',flush=True)
