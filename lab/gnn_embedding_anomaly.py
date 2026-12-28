# -*- coding: utf-8 -*-
"""GNN-based anomaly: CICIDS-trained temporal hetero GAT embeddings + target-normal one-class scores."""
import json, sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv
from sklearn.covariance import LedoitWolf
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
spec=importlib.util.spec_from_file_location('gnn_pilot','lab/gnn_anomaly_pilot.py'); gp=importlib.util.module_from_spec(spec); spec.loader.exec_module(gp)
# load GAT model class matching scripts/_train_6class_temporal_gat.py
class HeteroGAT(torch.nn.Module):
 def __init__(self,hidden=32,heads=4,dropout=0.3,out=6,edge_types=None):
  super().__init__(); self.conv1=HeteroConv({et:GATConv((-1,-1),hidden,heads=heads,add_self_loops=False,dropout=0.2) for et in edge_types},aggr='sum'); self.conv2=HeteroConv({et:GATConv((-1,-1),hidden,heads=1,add_self_loops=False,dropout=0.2) for et in edge_types},aggr='sum'); self.lin=nn.Linear(hidden,out); self.dropout=dropout
 def embed(self,xd,ei):
  x=self.conv1(xd,ei); x={k:F.elu(v) for k,v in x.items()}; x={k:F.dropout(v,self.dropout,training=self.training) for k,v in x.items()}; x=self.conv2(x,ei); return {k:F.elu(v) for k,v in x.items()}
 def forward(self,xd,ei):
  h=self.embed(xd,ei); return self.lin(h['flow'])
MODELS=[]
for seed in [42,2027,3407]:
 p=Path(EXPERIMENTS)/'six_class_temporal_only_gat'/f'gat_seed{seed}.pt'; m=HeteroGAT(edge_types=gp.build_graphs('new_machine4_attack')[sorted(gp.build_graphs('new_machine4_attack'))[0]].edge_types); m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)); m.eval(); MODELS.append(m)
def extract(gs):
 out={k:[] for k in ['emb','logit']}
 with torch.no_grad():
  for w,g in gs.items():
   es=[]
   for m in MODELS:
    h=m.embed({'flow':g['flow'].x,'host':g['host'].x,'service':g['service'].x},g.edge_index_dict)['flow']; es.append(h.numpy()); logits=F.softmax(m.lin(h),1).numpy()
   out['emb'].append(np.mean(es,0)); out['logit'].append(np.mean([F.softmax(m.lin(torch.tensor(e)) if False else torch.zeros(1)) for m in []],0) if False else None)
  # derive logits separately (mean softmax across models)
  for w,g in gs.items():
   ls=[]
   for m in MODELS:
    with torch.no_grad(): h=m.embed({'flow':g['flow'].x,'host':g['host'].x,'service':g['service'].x},g.edge_index_dict)['flow']; ls.append(F.softmax(m.lin(h),1).numpy())
   out['logit'][list(gs.keys()).index(w)]=np.mean(ls,0)
 return {k:dict(zip(gs.keys(),v)) for k,v in out.items()}
def eval_scores(name,scorer):
 ntag,atag=DS[name]; ng=gp.build_graphs(ntag); ag=gp.build_graphs(atag); nw=sorted(ng); aw=sorted(ag); trn=set(nw[:7]); cal=set(nw[7:]); maxn=gp.MAXN[name]
 en=extract(ng); ea=extract(ag); Etr=np.concatenate([en['emb'][w] for w in nw if w in trn]); mu=Etr.mean(0); sd=Etr.std(0); sd[sd<1e-6]=1
 def S(e):
  z=(e-mu)/sd
  if scorer=='euclid': return np.sqrt(((z)**2).sum(1))
  if scorer=='mahal':
   cov=LedoitWolf().fit(z).covariance_; inv=np.linalg.pinv(cov); return np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',z,inv,z)))
  if scorer=='logit': return 1.0-e['logit'][:,0]
 def score_dict(ed):
  if scorer=='logit': return {w:(1.0-ed['logit'][w][:,0]) for w in ed['logit']}
  return {w:S(ed['emb'][w]) for w in ed['emb']}
 sn=score_dict(en); sa=score_dict(ea); cal_s=np.concatenate([sn[w] for w in cal]); thr=float(np.quantile(cal_s,.99)); rows=[]
 for i,w in enumerate(aw):
  s=sa[w]; n=len(s); frac=float((s>thr).mean()); high=int(round(frac*n)); atk=bool(ag[w]['flow'].y.any()); alert=(n>=40 and frac>=0.05 and high>=6) or (n>2*maxn); rows.append({'time':w,'n':n,'attack':atk,'full_frac':round(frac,4),'high_count':high,'alert':bool(alert),'mean':round(float(s.mean()),6),'thr':thr,'warmup':i==0})
 print(name,scorer,[(r['time'],r['n'],r['full_frac'],r['high_count'],r['alert']) for r in rows],flush=True)
 ev=rows[1:]; y=np.array([r['attack'] for r in ev]); a=np.array([r['alert'] for r in ev]); return {'name':name,'scorer':scorer,'rows':rows,'tp':int((a&y).sum()),'fp':int((a&~y).sum()),'fn':int((~a&y).sum()),'tn':int((~a&~y).sum())}
DS=gp.DS
if __name__=='__main__':
 out={}
 for k in DS:
  out[k]={}
  for sc in ['euclid','mahal','logit']: out[k][sc]=eval_scores(k,sc)
 (LAB/'gnn_embedding_anomaly.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)); print('saved',flush=True)
