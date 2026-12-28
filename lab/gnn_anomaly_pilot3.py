# -*- coding: utf-8 -*-
"""Route-1 pilot: normal-only temporal heterogeneous GAT graph autoencoder for VM anomaly detection.
Builds per-minute hetero graphs from existing prediction CSVs (76 flow + 23 temporal, host/service nodes),
trains a HeteroGAT encoder + linear reconstruction decoder on target-normal graphs only (masked feature denoising),
then scores attack graphs and aggregates with the frozen v2.1 window rule.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from torch_geometric.nn import HeteroConv, GATConv
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; H_MU,H_SD=sc['host_mu'],sc['host_sd']; S_MU,S_SD=sc['svc_mu'],sc['svc_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']
# temporal scaling (same as analyze_campaign / candidate eval)
T0=tf[TCOLS].to_numpy(np.float32,copy=True); LOG=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,LOG]=np.log1p(np.maximum(T0[:,LOG],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); TMU=T0[tr_row].mean(0); TSD=T0[tr_row].std(0); TSD[TSD<1e-6]=1
MAXN={'victim4':57,'victim7':76}; DS={'victim4':('new_machine4_normal','new_machine4_attack'),'victim7':('new_machine7_normal','new_machine7_attack')}
def build_graphs(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); d['window_1min']=pd.to_datetime(d['window_1min']); out={}
 for win,sub in d.groupby('window_1min',sort=True):
  sub=sub.reset_index(drop=True); N=len(sub); Xr=sub[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20)
  T=sub[TCOLS].to_numpy(np.float32); T[:,LOG]=np.log1p(np.maximum(T[:,LOG],0)); T=np.clip((T-TMU)/TSD,-20,20); X=np.hstack([Xf,T]).astype(np.float32)
  src=sub['src_ip'].astype(str).to_numpy(); dst=sub['dst_ip'].astype(str).to_numpy(); hosts=pd.unique(np.concatenate([src,dst])); hm={h:i for i,h in enumerate(hosts)}; H=len(hosts); si=np.array([hm[x] for x in src]); di=np.array([hm[x] for x in dst])
  svc=(sub['dst_port'].astype('int64').astype(str)+'|'+sub['protocol'].astype(str)).to_numpy(); services=pd.unique(svc); svm={s:i for i,s in enumerate(services)}; S=len(services); svi=np.array([svm[x] for x in svc])
  hdeg=(np.bincount(si,minlength=H)+np.bincount(di,minlength=H)).astype(np.float32); hf=np.stack([np.log1p(hdeg),hdeg],1).astype(np.float32); hf=(hf-H_MU)/H_SD
  ports=sub['dst_port'].to_numpy(np.float32); protos=sub['protocol'].to_numpy(np.float32); sdeg=np.bincount(svi,minlength=S).astype(np.float32); p0=np.zeros(S,np.float32); pr0=np.zeros(S,np.float32)
  for i in range(S): m=svi==i; p0[i]=ports[m][0]; pr0[i]=protos[m][0]
  sf=np.stack([np.log1p(np.maximum(p0,0)),pr0,np.log1p(sdeg)],1).astype(np.float32); sf=(sf-S_MU)/S_SD
  g=HeteroData(); g['flow'].x=torch.tensor(X); g['host'].x=torch.tensor(hf); g['service'].x=torch.tensor(sf); g['flow'].y=torch.tensor((sub['y'].to_numpy()!=0).astype(np.int64))
  fid=torch.arange(N); g['flow','to','host'].edge_index=torch.stack([torch.cat([fid,fid]),torch.cat([torch.tensor(si),torch.tensor(di)])],0); g['flow','to','service'].edge_index=torch.stack([fid,torch.tensor(svi)],0); g=ToUndirected()(g); g.window=win.strftime('%H:%M'); out[g.window]=g
 return out
class GAE(nn.Module):
 def __init__(self,d=99,hidden=64,heads=4,dropout=0.2,edge_types=None):
  super().__init__(); self.c1=HeteroConv({et:GATConv((-1,-1),hidden,heads=heads,add_self_loops=False,dropout=0.2) for et in edge_types},aggr='sum'); self.c2=HeteroConv({et:GATConv((-1,-1),hidden,heads=1,add_self_loops=False,dropout=0.2) for et in edge_types},aggr='sum'); self.dec=nn.Linear(hidden,d); self.dropout=dropout
 def encode(self,xd,ei):
  h=self.c1(xd,ei); h={k:F.elu(v) for k,v in h.items()}; h={k:F.dropout(v,self.dropout,training=self.training) for k,v in h.items()}; h=self.c2(h,ei); return {k:F.elu(v) for k,v in h.items()}
 def forward(self,xd,ei,flow_x):
  h=self.encode({**xd,'flow':flow_x},ei); return self.dec(h['flow'])
def train_gae(normal_graphs,seed,epochs=120,mask=1.0):
 torch.manual_seed(seed); np.random.seed(seed); et=next(iter(normal_graphs.values())).edge_types; m=GAE(edge_types=et); opt=torch.optim.Adam(m.parameters(),lr=3e-3,weight_decay=1e-4)
 for ep in range(epochs):
  m.train(); tot=0
  for g in normal_graphs.values():
   x=g['flow'].x; xin=x.clone(); mm=torch.rand_like(xin)<mask; xin[mm]=0
   pred=m({'host':g['host'].x,'service':g['service'].x},g.edge_index_dict,xin); loss=F.mse_loss(pred,x); opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)
 return m
def score_gae(m,gs):
 m.eval(); out={}
 with torch.no_grad():
  for w,g in gs.items():
   xin=torch.zeros_like(g['flow'].x); pred=m({'host':g['host'].x,'service':g['service'].x},g.edge_index_dict,xin); out[w]=((pred-g['flow'].x)**2).mean(1).numpy()
 return out
def evaluate(name,ntag,atag):
 print('\n====',name,flush=True); ng=build_graphs(ntag); ag=build_graphs(atag); nw=sorted(ng); aw=sorted(ag); trn=set(nw[:7]); train_g={w:ng[w] for w in nw if w in trn}; cal_g={w:ng[w] for w in nw if w not in trn}; maxn=MAXN[name]; rows_by_seed=[]
 for seed in [42,2027,3407]:
  m=train_gae(train_g,seed); sn=score_gae(m,ng); sa=score_gae(m,ag); cal_s=np.concatenate([sn[w] for w in cal_g]); thr=float(np.quantile(cal_s,.99)); rows=[]
  for i,w in enumerate(aw):
   s=sa[w]; n=len(s); frac=float((s>thr).mean()); high=int(round(frac*n)); atk=bool(ag[w]['flow'].y.any()); alert=(n>=40 and frac>=0.05 and high>=6) or (n>2*maxn); rows.append({'time':w,'n':n,'attack':atk,'full_frac':round(frac,4),'high_count':high,'alert':bool(alert),'mean':round(float(s.mean()),6),'thr':thr,'warmup':i==0})
  rows_by_seed.append(rows); print('seed',seed,'thr',round(thr,6),[(r['time'],r['n'],r['full_frac'],r['high_count'],r['alert']) for r in rows],flush=True)
 # aggregate seed scores? we only stored rows; report each seed stats and average alert votes for summary
 print('MAXN',maxn,flush=True)
 return {'name':name,'seeds':rows_by_seed}
if __name__=='__main__':
 out={}
 for k,(nt,at) in DS.items(): out[k]=evaluate(k,nt,at)
 (LAB/'gnn_anomaly_pilot3.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)); print('saved',flush=True)
