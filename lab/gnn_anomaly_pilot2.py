# -*- coding: utf-8 -*-
"""Route-1 pilot 2: GAE pretraining on CICIDS Normal graphs + target-normal graphs (normal-only loss)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from torch_geometric.nn import HeteroConv, GATConv
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
# reuse builders/scalers from pilot
import importlib.util
spec=importlib.util.spec_from_file_location('gnn_pilot','lab/gnn_anomaly_pilot.py'); gp=importlib.util.module_from_spec(spec); spec.loader.exec_module(gp)
TCOLS=gp.TCOLS; LOG=gp.LOG; TMU=gp.TMU; TSD=gp.TSD; MAXN=gp.MAXN; DS=gp.DS
# CICIDS graphs: append standardized temporal to flow.x; normal mask y==0
cg=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False)
sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); T0=tf[TCOLS].to_numpy(np.float32,copy=True); T0[:,LOG]=np.log1p(np.maximum(T0[:,LOG],0)); T0=np.clip((T0-TMU)/TSD,-20,20).astype(np.float32)
off=0; ctrain=[]; normal_counts=0
for g in cg:
 n=int(g['flow'].num_nodes); T=T0[off:off+n]; off+=n
 if sm[str(g.window)]!='train': continue
 if int((g['flow'].y==0).sum())==0: continue
 g2=g.clone(); g2['flow'].x=torch.cat([g['flow'].x,torch.tensor(T)],1); ctrain.append(g2); normal_counts+=int((g['flow'].y==0).sum())
print('CICIDS train graphs with normal',len(ctrain),'normal flows',normal_counts,'temporal rows',off,flush=True)
class GAE(gp.GAE): pass
def train_gae(normal_graphs,seed,epochs=60,mask=0.25):
 torch.manual_seed(seed); np.random.seed(seed); et=next(iter(normal_graphs.values())).edge_types; m=GAE(edge_types=et); opt=torch.optim.Adam(m.parameters(),lr=2e-3,weight_decay=1e-4)
 rng=np.random.RandomState(seed)
 for ep in range(epochs):
  m.train(); tot=0
  # target normal graphs every epoch
  for g in normal_graphs.values():
   x=g['flow'].x; xin=x.clone(); mm=torch.rand_like(xin)<mask; xin[mm]=0; pred=m({'host':g['host'].x,'service':g['service'].x},g.edge_index_dict,xin); loss=F.mse_loss(pred,x); opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)
  # sample 16 CICIDS graphs, loss only normal nodes
  for gi in rng.choice(len(ctrain),size=16,replace=False):
   g=ctrain[gi]; x=g['flow'].x; xin=x.clone(); mm=torch.rand_like(xin)<mask; xin[mm]=0; pred=m({'host':g['host'].x,'service':g['service'].x},g.edge_index_dict,xin); msk=g['flow'].y==0; loss=F.mse_loss(pred[msk],x[msk]); opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)
 return m
# copy scoring/eval from pilot
def evaluate(name):
 print('\n====',name,flush=True); ntag,atag=DS[name]; ng=gp.build_graphs(ntag); ag=gp.build_graphs(atag); nw=sorted(ng); aw=sorted(ag); trn=set(nw[:7]); train_g={w:ng[w] for w in nw if w in trn}; cal_g={w:ng[w] for w in nw if w not in trn}; maxn=MAXN[name]; rows_by_seed=[]
 for seed in [42,2027,3407]:
  m=train_gae(train_g,seed); sn=gp.score_gae(m,ng); sa=gp.score_gae(m,ag); cal_s=np.concatenate([sn[w] for w in cal_g]); thr=float(np.quantile(cal_s,.99)); rows=[]
  for i,w in enumerate(aw):
   s=sa[w]; n=len(s); frac=float((s>thr).mean()); high=int(round(frac*n)); atk=bool(ag[w]['flow'].y.any()); alert=(n>=40 and frac>=0.05 and high>=6) or (n>2*maxn); rows.append({'time':w,'n':n,'attack':atk,'full_frac':round(frac,4),'high_count':high,'alert':bool(alert),'mean':round(float(s.mean()),6),'thr':thr,'warmup':i==0})
  rows_by_seed.append(rows); print('seed',seed,'thr',round(thr,6),[(r['time'],r['n'],r['full_frac'],r['high_count'],r['alert']) for r in rows],flush=True)
 return {'name':name,'seeds':rows_by_seed}
if __name__=='__main__':
 out={}
 for k in DS: out[k]=evaluate(k)
 (LAB/'gnn_anomaly_pilot2.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)); print('saved',flush=True)
