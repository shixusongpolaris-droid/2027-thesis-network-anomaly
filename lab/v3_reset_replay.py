# -*- coding: utf-8 -*-
"""v3 causal replay: v2 alert rule + alarm-triggered timeline truncation (history reset).
Evaluates baseline v2 (no reset) vs v3a (reset after every alert; no extra warm-up) vs v3b
(reset after alert, next window treated as warm-up no-alert) on existing datasets.
Recomputes the 23 temporal features from flow rows within each epoch. No oracle labels.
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
# CICIDS normal 30k
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); T0=tf[TCOLS].to_numpy(np.float32,copy=True); T0[:,LOG_COLS]=np.log1p(np.maximum(T0[:,LOG_COLS],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); Tstd=np.clip((T0-TMU)/TSD,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); CS=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
DS={
 'c6':('lab_campaign6','lab_campaign6',None),
 'c7':('lab_campaign7','lab_campaign7',None),
 'c8':('lab_campaign8','lab_campaign8',None),
 'new_machine2':('new_machine_normal','new_machine_attack',None),
 'new_machine3':('new_machine3_normal','new_machine3_attack',None),
 'new_machine4':('new_machine4_normal','new_machine4_attack',None),
 'new_machine5':('new_machine5_normal','new_machine5_attack',None),
}
class AE(nn.Module):
    def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
def load(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20).astype(np.float32); T=d[TCOLS].to_numpy(np.float32); y=(d['y'].to_numpy()!=0).astype(int); y4=d['y'].to_numpy(); w=d['window_1min'].astype(str).str[11:16].to_numpy(); return d,Xf,T,y,y4,w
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
def run_dataset(name,ntag,atag):
 print('\n==========',name,flush=True); nd,Xnf,Tn,yn,y4n,wn=load(ntag); ad,Xaf,Ta,ya,y4a,wa=load(atag)
 nw=sorted(pd.unique(wn)); aw=sorted(pd.unique(wa))
 if ntag==atag:
  ni=np.flatnonzero(yn==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]
 else:
  trw=set(nw[:7]); mtr=np.isin(wn,list(trw)); itr=np.flatnonzero(mtr); ical=np.flatnonzero(~mtr)
 Xtr=np.vstack([CS,np.hstack([Xnf[itr],Tn[itr]])]); mods=[]; sss=[]
 # train 3 seeds; score attack data + normal cal
 for s in [42,2027,3407]:
  m,ss=train(Xtr,s); mods.append(m); sss.append(ss)
 def ens_scores(X,T):
  XX=np.hstack([X,T]); return np.mean([score(m,ss,XX) for m,ss in zip(mods,sss)],0)
 # threshold from normal cal (original T)
 sn=ens_scores(Xnf,Tn); thr=float(np.quantile(sn[ical],.99)); maxn=int(pd.Series(wn[itr]).value_counts().max())
 # baseline: original Ta
 sa_base=ens_scores(Xaf,Ta)
 rows=[]; 
 for w in aw:
  m=wa==w; n=int(m.sum()); frac=float((sa_base[m]>thr).mean()); high=int(round(frac*n)); atk=bool((ya[m]==1).any()); alert=(n>=40 and frac>=0.05 and high>=4) or (n>2*maxn); rows.append({'time':w,'n':n,'attack':atk,'full_frac':round(frac,4),'high_count':high,'alert':bool(alert)})
 def stats(rr,skip_first=True):
  ev=rr[1:] if skip_first else rr; y=np.array([x['attack'] for x in ev]); a=np.array([x['alert'] for x in ev]); return int((a&y).sum()),int((a&~y).sum()),int((~a&y).sum()),int((~a&~y).sum()),[x['time'] for x in ev if x['alert']]
 print('thr',round(thr,6),'maxn',maxn,'normal train/cal',len(itr),len(ical),flush=True)
 print('v2 baseline',rows,'stats',stats(rows),flush=True)
 # rebuild initial T from raw flows (sanity exact)
 Tr=rebuild_T(ad,TCOLS,LOG_COLS,TMU,TSD); print('rebuild maxdiff',float(np.abs(Tr-Ta).max()),flush=True)
 def eval_v3(name, suppress_post_reset=False, reset_on_alert=True):
  Treset=Tr.copy(); rr=[]; resets=[]; epoch_start=0; just_reset=False
  for i,w in enumerate(aw):
   # ensure current T corresponds to current epoch start; if reset happened last iteration, it was recomputed then
   XX=np.hstack([Xaf[m:],Treset[m]]) if False else None
   m=wa==w; Xw=np.hstack([Xaf[m],Treset[m]]); sc=score_ens_prebuilt(Xw)
   n=int(m.sum()); frac=float((sc>thr).mean()); high=int(round(frac*n)); atk=bool((ya[m]==1).any())
   alert=(n>=40 and frac>=0.05 and high>=4) or (n>2*maxn)
   warm = (i==0) or (suppress_post_reset and just_reset)
   if warm: alert=False
   rr.append({'time':w,'n':n,'attack':atk,'full_frac':round(frac,4),'high_count':high,'alert':bool(alert),'epoch_start':epoch_start,'warm':bool(warm)})
   just_reset=False
   if reset_on_alert and alert:
    resets.append(i); epoch_start=i+1; just_reset=True
    if i+1 < len(aw):
     mask=wa>=aw[i+1]; idx=np.flatnonzero(mask); sub=ad.iloc[idx].copy()
     newT=rebuild_T(sub,TCOLS,LOG_COLS,TMU,TSD); Treset[idx]=newT
  return rr,stats(rr),resets
 # prebuilt score helper (3 models) - avoid rebuild each time
 def score_ens_prebuilt(XX):
  out=[]
  for m,ss in zip(mods,sss):
   B=np.clip(ss.transform(XX),-10,10).astype(np.float32); Bt=torch.tensor(B)
   with torch.no_grad(): out.append(((m(Bt)-Bt)**2).mean(1).numpy())
  return np.mean(out,0)
 r3a,st3a,resets_a=eval_v3('v3a',False); print('v3a reset',resets_a,[(x['time'],x['n'],x['full_frac'],x['high_count'],x['attack'],x['alert']) for x in r3a],'stats',st3a,flush=True)
 r3b,st3b,resets_b=eval_v3('v3b',True); print('v3b reset',resets_b,[(x['time'],x['n'],x['full_frac'],x['high_count'],x['attack'],x['alert']) for x in r3b],'stats',st3b,flush=True)
 return {'name':name,'thr':thr,'maxn':maxn,'normal_train':len(itr),'normal_cal':len(ical),'v2':{'rows':rows,'stats':stats(rows)},'v3a':{'rows':r3a,'stats':st3a,'resets':resets_a},'v3b':{'rows':r3b,'stats':st3b,'resets':resets_b}}
if __name__=='__main__':
 out={}
 for name,(nt,at,_) in DS.items(): out[name]=run_dataset(name,nt,at)
 (LAB/'v3_reset_replay.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)); print('saved',flush=True)
