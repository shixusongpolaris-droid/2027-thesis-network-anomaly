# -*- coding: utf-8 -*-
"""Window-level fusion of full 99d AE and temporal-only AE on c6/c7/c8 (no attack labels in training)."""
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
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); return np.hstack([Xf,T]),(d['y'].to_numpy()!=0).astype(int),d['y'].to_numpy(),d['window_1min'].astype(str).str[11:16].to_numpy()
data={t:load(t) for t in ['lab_campaign6','lab_campaign7','lab_campaign8']}
class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
res={}
for tag,(X,y,y4,win) in data.items():
    ni=np.flatnonzero(y==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]; out={}
    for mode,idx in [('full',np.arange(99)),('temporal',np.arange(76,99))]:
        Xtr=np.vstack([cs[:,idx],X[itr][:,idx]]); Xt=X[:,idx]; ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); B=np.clip(ss.transform(Xt),-10,10).astype(np.float32); At=torch.tensor(A); Bt=torch.tensor(B); scores=[]
        for seed in [42,2027,3407]:
            torch.manual_seed(seed); np.random.seed(seed); m=AE(len(idx)); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
            for ep in range(80):
                perm=torch.randperm(n)
                for i in range(0,n,bs):
                    b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad(): scores.append(((m(Bt)-Bt)**2).mean(1).numpy())
        s=np.mean(scores,0); thr=float(np.quantile(s[ical],.99)); out[mode]={'scores':s,'thr':thr}
    # window means
    ws=sorted(pd.unique(win)); wrows=[]
    for w in ws:
        mask=win==w; attack=bool((y[mask]==1).any()); a=out['full']['scores'][mask].mean(); b=out['temporal']['scores'][mask].mean(); wrows.append({'time':w,'n':int(mask.sum()),'attack':attack,'full_mean':round(float(a),6),'temp_mean':round(float(b),6),'full_alert':bool(a>out['full']['thr']),'temp_alert':bool(b>out['temporal']['thr'])})
    out['windows']=wrows; res[tag]={'thresholds':{'full':out['full']['thr'],'temporal':out['temporal']['thr']},'windows':wrows}
    print('\n',tag,'thresholds',res[tag]['thresholds'],flush=True)
    for w in wrows: print(w,flush=True)
    # window-level metrics
    ya=np.array([w['attack'] for w in wrows]); fa=np.array([w['full_alert'] for w in wrows]); ta=np.array([w['temp_alert'] for w in wrows]); norm=np.array([w['full_mean']/out['full']['thr'] for w in wrows]); tnorm=np.array([w['temp_mean']/out['temporal']['thr'] for w in wrows]);
    for name,al in [('full',fa),('temporal',ta),('OR',fa|ta),('mean_norm',((norm+tnorm)/2)>1)]:
        tp=int((al&ya).sum()); fp=int((al&~ya).sum()); fn=int((~al&ya).sum()); tn=int((~al&~ya).sum()); print(' window',name,'tp',tp,'fp',fp,'fn',fn,'tn',tn,flush=True)
(LAB/'anomaly_branch_fusion.json').write_text(json.dumps(res,indent=1),encoding='utf-8'); print('saved',flush=True)
