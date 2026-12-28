# -*- coding: utf-8 -*-
"""v4 offline replay: carry target normal baseline history into attack capture.
No extra skipped windows: compare skip=1 (same as v2) and skip=0; history is continuous
normal baseline -> attack capture. Trains full AE on CICIDS normal + target normal train only.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts')); sys.path.insert(0,str(REPO/'lab'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
from _v3_temporal import load_temporal_scaler, rebuild_T
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
TCOLS,LOG_COLS,TMU,TSD=load_temporal_scaler()
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); T0=tf[TCOLS].to_numpy(np.float32,copy=True); T0[:,LOG_COLS]=np.log1p(np.maximum(T0[:,LOG_COLS],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); Tstd=np.clip((T0-TMU)/TSD,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); CS=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
DS={'new_machine2':('new_machine_normal','new_machine_attack'),'new_machine3':('new_machine3_normal','new_machine3_attack'),'new_machine4':('new_machine4_normal','new_machine4_attack'),'new_machine5':('new_machine5_normal','new_machine5_attack'),'new_machine6':('new_machine6_normal','new_machine6_attack')}
class AE(nn.Module):
 def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
 def forward(self,x): return self.net(x)
def rawX(d):
 Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; return np.clip((Xr-F_MU)/F_SD,-20,20).astype(np.float32)
def load(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); return d,rawX(d),d[TCOLS].to_numpy(np.float32),(d['y'].to_numpy()!=0).astype(int),d['y'].to_numpy(),d['window_1min'].astype(str).str[11:16].to_numpy()
def train(Xtr,seed):
 ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); torch.manual_seed(seed); np.random.seed(seed); m=AE(99); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
 for ep in range(80):
  perm=torch.randperm(n)
  for i in range(0,n,bs):
   b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
 m.eval(); return m,ss
def score(m,ss,X):
 B=np.clip(ss.transform(X),-10,10).astype(np.float32); Bt=torch.tensor(B)
 with torch.no_grad(): return ((m(Bt)-Bt)**2).mean(1).numpy()
def run(name,ntag,atag):
 print('\n====',name,flush=True); nd,Xnf,Tn,yn,y4n,wn=load(ntag); ad,Xaf,Ta,ya,y4a,wa=load(atag)
 nw=sorted(pd.unique(wn)); aw=sorted(pd.unique(wa)); trw=set(nw[:7]); itr=np.flatnonzero(np.isin(wn,list(trw))); ical=np.flatnonzero(~np.isin(wn,list(trw)))
 Xtr=np.vstack([CS,np.hstack([Xnf[itr],Tn[itr]])]); mods=[]; sss=[]
 for s in [42,2027,3407]:
  m,ss=train(Xtr,s); mods.append(m); sss.append(ss)
 def ens(X,T):
  XX=np.hstack([X,T]); out=[]
  for m,ss in zip(mods,sss): out.append(score(m,ss,XX))
  return np.mean(out,0)
 sn=ens(Xnf,Tn); thr=float(np.quantile(sn[ical],.99)); maxn=int(pd.Series(wn[itr]).value_counts().max())
 # baseline: attack capture only (v2)
 sa0=ens(Xaf,Ta)
 # v4: concat baseline + attack; recompute T on combined timeline; use attack slice
 all_df=pd.concat([nd,ad],ignore_index=True); Tc=rebuild_T(all_df,TCOLS,LOG_COLS,TMU,TSD)
 Tbase=Tc[:len(nd)]; Tatt=Tc[len(nd):]
 print('base rebuild maxdiff',float(np.abs(Tbase-Tn).max()),flush=True)
 sa=ens(Xaf,Tatt)
 rows=[]
 for i,w in enumerate(aw):
  m=wa==w; n=int(m.sum()); atk=bool((ya[m]==1).any())
  r={'time':w,'n':n,'attack':atk}
  for tag,scs in [('v2',sa0),('v4',sa)]:
   frac=float((scs[m]>thr).mean()); high=int(round(frac*n)); alert=(n>=40 and frac>=0.05 and high>=4) or (n>2*maxn); r[tag]={'frac':round(frac,4),'high':high,'alert':bool(alert)}
  rows.append(r)
 def stats(key,skip):
  ev=rows[skip:]; y=np.array([r['attack'] for r in ev]); a=np.array([r[key]['alert'] for r in ev]); return int((a&y).sum()),int((a&~y).sum()),int((~a&y).sum()),int((~a&~y).sum()),[r['time'] for r in ev if r[key]['alert']]
 print('thr',round(thr,5),'maxn',maxn,'train/cal',len(itr),len(ical),flush=True)
 for key in ['v2','v4']:
  for sk in [1,0]: print(key,'skip',sk,'stats',stats(key,sk),flush=True)
 print('rows',[(r['time'],r['n'],r['attack'],r['v2'],r['v4']) for r in rows],flush=True)
 return {'name':name,'thr':thr,'maxn':maxn,'rows':rows,'stats':{k:{str(sk):stats(k,sk) for sk in [1,0]} for k in ['v2','v4']}}
if __name__=='__main__':
 out={}
 for k,(nt,at) in DS.items(): out[k]=run(k,nt,at)
 (LAB/'v4_baseline_history_eval.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)); print('saved',flush=True)
