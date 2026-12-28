# -*- coding: utf-8 -*-
"""Ablation: target-Normal-only AE (no CICIDS Normal) vs frozen v2.1 full models."""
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
DS={
 'c6':('lab_campaign6','lab_campaign6'),'c7':('lab_campaign7','lab_campaign7'),'c8':('lab_campaign8','lab_campaign8'),
 'new_machine2':('new_machine_normal','new_machine_attack'),'new_machine3':('new_machine3_normal','new_machine3_attack'),
 'new_machine4':('new_machine4_normal','new_machine4_attack'),'new_machine5':('new_machine5_normal','new_machine5_attack'),
 'new_machine6':('new_machine6_normal','new_machine6_attack'),'new_machine7':('new_machine7_normal','new_machine7_attack')}
MAXN={'c6':41,'c7':39,'c8':208,'new_machine2':60,'new_machine3':210,'new_machine4':57,'new_machine5':35,'new_machine6':66,'new_machine7':76}
# v2.1 frozen results from results/anomaly_v21_freeze.json
FREEZE=json.loads((REPO/'results'/'anomaly_v21_freeze.json').read_text())

class AE(nn.Module):
 def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
 def forward(self,x): return self.net(x)
def load(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); return d,np.hstack([Xf,T]),(d['y'].to_numpy()!=0).astype(int),d['y'].to_numpy(),d['window_1min'].astype(str).str[11:16].to_numpy()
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
out={}
for name,(nt,at) in DS.items():
 print('\n==',name,flush=True); nd,Xn,yn,y4n,wn=load(nt); ad,Xa,ya,y4a,wa=load(at)
 nw=sorted(pd.unique(wn)); aw=sorted(pd.unique(wa))
 if nt==at:
  ni=np.flatnonzero(yn==0); rng=np.random.RandomState(12345); rng.shuffle(ni); itr=ni[:int(len(ni)*.7)]; ical=ni[int(len(ni)*.7):]
 else:
  trw=set(nw[:7]); itr=np.flatnonzero(np.isin(wn,list(trw))); ical=np.flatnonzero(~np.isin(wn,list(trw)))
 Xtr=Xn[itr]; mods=[]; sss=[]
 for s in [42,2027,3407]:
  m,ss=train(Xtr,s); mods.append(m); sss.append(ss)
 def ens(X):
  return np.mean([score(m,ss,X) for m,ss in zip(mods,sss)],0)
 sn=ens(Xn); sa=ens(Xa); thr=float(np.quantile(sn[ical],.99)); maxn=MAXN[name]
 rows=[]
 for i,w in enumerate(aw):
  m=wa==w; n=int(m.sum()); frac=float((sa[m]>thr).mean()); high=int(round(frac*n)); atk=bool((ya[m]==1).any()); alert=(n>=40 and frac>=0.05 and high>=6) or (n>2*maxn); rows.append({'time':w,'n':n,'attack':atk,'full_frac':round(frac,4),'high_count':high,'alert':bool(alert),'warmup':i==0})
 ev=rows[1:]; y=np.array([r['attack'] for r in ev]); a=np.array([r['alert'] for r in ev]); tp=int((a&y).sum()); fp=int((a&~y).sum()); fn=int((~a&y).sum()); tn=int((~a&~y).sum())
 out[name]={'thr':thr,'maxn':maxn,'tp':tp,'fp':fp,'fn':fn,'tn':tn,'rows':rows}
 print('target-only stats',tp,fp,fn,tn,'alerts',[r['time'] for r in ev if r['alert']],flush=True)
 print('full v2.1',FREEZE['datasets'][name],flush=True)
 print([(r['time'],r['n'],r['attack'],r['full_frac'],r['high_count'],r['alert']) for r in rows],flush=True)
(LAB/'ablation_cicids_normal_v21.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
print('\nSUMMARY')
for k,v in out.items(): print(k,'target-only',v['tp'],v['fp'],v['fn'],v['tn'],'full',FREEZE['datasets'][k])
