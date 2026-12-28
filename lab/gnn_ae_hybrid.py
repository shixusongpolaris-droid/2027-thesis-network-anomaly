# -*- coding: utf-8 -*-
"""Hybrid test: pretrained temporal GAT embedding (32d) + 99 flow/temporal features -> normal-baseline AE."""
import json, sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
spec=importlib.util.spec_from_file_location('gp','lab/gnn_anomaly_pilot.py'); gp=importlib.util.module_from_spec(spec); spec.loader.exec_module(gp)
spec2=importlib.util.spec_from_file_location('ge','lab/gnn_embedding_anomaly.py'); ge=importlib.util.module_from_spec(spec2); spec2.loader.exec_module(ge)
class AE(nn.Module):
 def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
 def forward(self,x): return self.net(x)
def train_ae(Xtr,seed):
 ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); torch.manual_seed(seed); np.random.seed(seed); m=AE(Xtr.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
 for ep in range(80):
  perm=torch.randperm(n)
  for i in range(0,n,bs):
   b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
 m.eval(); return m,ss
def run(name):
 ntag,atag=gp.DS[name]; ng=gp.build_graphs(ntag); ag=gp.build_graphs(atag); nw=sorted(ng); aw=sorted(ag); trn=set(nw[:7]); trw=[w for w in nw if w in trn]; calw=[w for w in nw if w not in trn]; maxn=gp.MAXN[name]
 en=ge.extract(ng); ea=ge.extract(ag)
 Xn=np.concatenate([np.hstack([ng[w]['flow'].x.numpy(),en['emb'][w]]) for w in nw]); Xa=np.concatenate([np.hstack([ag[w]['flow'].x.numpy(),ea['emb'][w]]) for w in aw])
 # reorder per window to match; build window row counts
 starts=[]; c=0
 for w in nw: starts.append((w,c,c+ng[w]['flow'].num_nodes)); c+=ng[w]['flow'].num_nodes
 nat={w:(a,b) for w,a,b in starts}
 arows=[]; c=0
 for w in aw: arows.append((w,c,c+ag[w]['flow'].num_nodes)); c+=ag[w]['flow'].num_nodes
 # target normal only training (for hybrid); embeddings from pretrained GAT
 itr=np.concatenate([np.arange(nat[w][0],nat[w][1]) for w in trw]); ical=np.concatenate([np.arange(nat[w][0],nat[w][1]) for w in calw])
 Xtr=Xn[itr]; mods=[]; sss=[]
 for s in [42,2027,3407]:
  m,ss=train_ae(Xtr,s); mods.append(m); sss.append(ss)
 def ens(X):
  out=[]
  for m,ss in zip(mods,sss):
   Bt=torch.tensor(np.clip(ss.transform(X),-10,10).astype(np.float32));
   with torch.no_grad(): out.append(((m(Bt)-Bt)**2).mean(1).numpy())
  return np.mean(out,0)
 sn=ens(Xn); sa=ens(Xa); thr=float(np.quantile(sn[ical],.99)); rows=[]
 for i,w in enumerate(aw):
  a,b=dict((w,(a,b)) for w,a,b in arows)[w]; s=sa[a:b]; n=len(s); frac=float((s>thr).mean()); high=int(round(frac*n)); atk=bool(ag[w]['flow'].y.any()); alert=(n>=40 and frac>=0.05 and high>=6) or (n>2*maxn); rows.append({'time':w,'n':n,'attack':atk,'full_frac':round(frac,4),'high_count':high,'alert':bool(alert),'warmup':i==0})
 ev=rows[1:]; y=np.array([r['attack'] for r in ev]); a=np.array([r['alert'] for r in ev]); res={'name':name,'rows':rows,'tp':int((a&y).sum()),'fp':int((a&~y).sum()),'fn':int((~a&y).sum()),'tn':int((~a&~y).sum())}; print(name,res['tp'],res['fp'],res['fn'],res['tn'],[(r['time'],r['n'],r['full_frac'],r['high_count'],r['alert']) for r in rows],flush=True); return res
if __name__=='__main__':
 out={}
 for k in ['victim4','victim7']: out[k]=run(k)
 (LAB/'gnn_ae_hybrid.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)); print('saved',flush=True)
