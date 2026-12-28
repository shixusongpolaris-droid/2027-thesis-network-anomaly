# -*- coding: utf-8 -*-
"""Matched AE v2.1 on 30-min ext normal (20 train/10 cal) + multi-campaign attacks."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']
# CICIDS normal 30k, same as candidate eval
T0=tf[TCOLS].to_numpy(np.float32,copy=True); LOG=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,LOG]=np.log1p(np.maximum(T0[:,LOG],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); TMU=T0[tr_row].mean(0); TSD=T0[tr_row].std(0); TSD[TSD<1e-6]=1; Tstd=np.clip((T0-TMU)/TSD,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); CS=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
class AE(nn.Module):
 def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
 def forward(self,x): return self.net(x)
def load(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); return d,np.hstack([Xf,T]),(d['y'].to_numpy()!=0).astype(int),d['window_1min'].astype(str).str[11:16].to_numpy()
def train(Xtr,seed):
 ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); torch.manual_seed(seed); np.random.seed(seed); m=AE(99); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
 for ep in range(80):
  perm=torch.randperm(n)
  for i in range(0,n,bs):
   b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
 m.eval(); return m,ss
def score(m,ss,X):
 Bt=torch.tensor(np.clip(ss.transform(X),-10,10).astype(np.float32))
 with torch.no_grad(): return ((m(Bt)-Bt)**2).mean(1).numpy()
CFG={'victim4':('new_machine4_normal_ext',['new_machine4_attack','new_machine4_attack_ab']),'victim7':('new_machine7_normal_ext',['new_machine7_attack','new_machine7_attack_ab']),'victim8':('new_machine8_normal_ext',['new_machine8_attack'])}
out={}
for name,(ntag,atags) in CFG.items():
 nd,Xn,yn,wn=load(ntag); nw=sorted(pd.unique(wn))
 # drop partial victim4 14:48 (1 flow) by taking last 30 windows
 if len(nw)>30: nw=nw[-30:]
 trw=nw[:20]; calw=nw[20:]
 itr=np.flatnonzero(np.isin(wn,trw)); ical=np.flatnonzero(np.isin(wn,calw)); maxn=int(pd.Series(wn[itr]).value_counts().max())
 Xtr=np.vstack([CS,Xn[itr]]); mods=[]; sss=[]
 for s in [42,2027,3407]: m,ss=train(Xtr,s); mods.append(m); sss.append(ss)
 def ens(X): return np.mean([score(m,ss,X) for m,ss in zip(mods,sss)],0)
 sn=ens(Xn); thr=float(np.quantile(sn[ical],.99)); rows=[]
 for atag in atags:
  ad,Xa,ya,wa=load(atag); sa=ens(Xa); aw=sorted(pd.unique(wa))
  for i,w in enumerate(aw):
   if i==0: continue
   m=wa==w; n=int(m.sum()); frac=float((sa[m]>thr).mean()); high=int(round(frac*n)); atk=bool(ya[m].any()); alert=(n>=40 and frac>=0.05 and high>=6) or (n>2*maxn); rows.append({'campaign':atag,'time':w,'n':n,'attack':atk,'full_frac':round(frac,4),'high_count':high,'alert':bool(alert)})
 y=np.array([r['attack'] for r in rows]); a=np.array([r['alert'] for r in rows]); out[name]={'thr':thr,'maxn':maxn,'rows':rows,'tp':int((a&y).sum()),'fp':int((a&~y).sum()),'fn':int((~a&y).sum()),'tn':int((~a&~y).sum())}
 print(name,'thr',round(thr,6),'maxn',maxn,'TP/FP/FN/TN',out[name]['tp'],out[name]['fp'],out[name]['fn'],out[name]['tn'],[(r['campaign'].replace('new_machine'+name[-1]+'_',''),r['time'],r['n'],r['attack'],r['full_frac'],r['high_count'],r['alert']) for r in rows],flush=True)
(LAB/'ae_v21_ext_eval.json').write_text(json.dumps(out,indent=1),encoding='utf-8'); print('saved',flush=True)
