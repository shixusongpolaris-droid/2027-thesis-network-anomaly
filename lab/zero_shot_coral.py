# -*- coding: utf-8 -*-
"""Unsupervised CORAL-style covariance alignment of target VM features to CICIDS2017 training features.
Evaluate CICIDS-trained temporal GAT zero-shot on target campaign (no VM labels used)."""
import sys, os, json
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from torch_geometric.nn import HeteroConv, GATConv
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
torch.set_num_threads(4); LAB=Path(EXPERIMENTS)/'vm_lab'; CLASSES=['Normal','Scan','DoS/DDoS','BruteForce','WebAttack','Botnet']
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; H_MU,H_SD=sc['host_mu'],sc['host_sd']; S_MU,S_SD=sc['svc_mu'],sc['svc_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]
T0=tf[TCOLS].to_numpy(np.float32,copy=True); T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}
train_rows=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); mu_s=T0[train_rows].mean(0); sd_s=T0[train_rows].std(0); sd_s[sd_s<1e-6]=1; Tstd=np.clip((T0-mu_s)/sd_s,-20,20).astype(np.float32)
Xs_flow=np.concatenate([g['flow'].x.numpy() for g in orig if sm[str(g.window)]=='train']); Xs=np.hstack([Xs_flow,Tstd[train_rows]])
mu=Xs.mean(0); cov=np.cov(Xs,rowvar=False)+np.eye(Xs.shape[1])*1e-3
# source sqrt covariance
w_s, V_s = np.linalg.eigh(cov); w_s=np.maximum(w_s,1e-6); sqrt_s=(V_s*w_s**0.5)@V_s.T
print('source',Xs.shape,'target alignment',flush=True)
def align(Xt):
    mt=Xt.mean(0); ct=np.cov(Xt,rowvar=False)+np.eye(Xt.shape[1])*1e-3; w,V=np.linalg.eigh(ct); w=np.maximum(w,1e-6); invsqrt=(V*(1/np.sqrt(w)))@V.T
    return ((Xt-mt)@invsqrt@sqrt_s + mu).astype(np.float32)
def build_graphs(df):
    df=df.copy(); df['window_1min']=pd.to_datetime(df['window_1min']); out=[]
    Xraw=df[MODEL_FEATURES].to_numpy(np.float32).copy(); Xraw[:,CONST]=0; Xf=np.clip((Xraw-F_MU)/F_SD,-20,20); Tt=df[TCOLS].to_numpy(np.float32); Xal=align(np.hstack([Xf,Tt])); df=df.reset_index(drop=True)
    pos=0
    for win, sub in df.groupby('window_1min',sort=True):
        sub=sub.reset_index(drop=True); N=len(sub); X=Xal[pos:pos+N]; pos+=N
        src=sub['src_ip'].astype(str).to_numpy(); dst=sub['dst_ip'].astype(str).to_numpy(); hosts=pd.unique(np.concatenate([src,dst])); hmap={h:i for i,h in enumerate(hosts)}; H=len(hosts); si=np.array([hmap[x] for x in src],np.int64); di=np.array([hmap[x] for x in dst],np.int64)
        svc=(sub['dst_port'].astype('int64').astype(str)+'|'+sub['protocol'].astype(str)).to_numpy(); services=pd.unique(svc); smap={s:i for i,s in enumerate(services)}; S=len(services); svi=np.array([smap[x] for x in svc],np.int64)
        hdeg=(np.bincount(si,minlength=H)+np.bincount(di,minlength=H)).astype(np.float32); hf=(np.stack([np.log1p(hdeg),hdeg],1)-H_MU)/H_SD; ports=sub['dst_port'].to_numpy(np.float32); protos=sub['protocol'].to_numpy(np.float32); sdeg=np.bincount(svi,minlength=S).astype(np.float32); p0=np.zeros(S,np.float32); pr0=np.zeros(S,np.float32)
        for i in range(S): m=svi==i; p0[i]=ports[m][0]; pr0[i]=protos[m][0]
        sf=(np.stack([np.log1p(np.maximum(p0,0)),pr0,np.log1p(sdeg)],1)-S_MU)/S_SD
        f=torch.arange(N); d=HeteroData(); d['flow'].x=torch.tensor(X,dtype=torch.float32); d['flow'].y=torch.tensor(sub['y'].to_numpy(np.int64)); d['host'].x=torch.tensor(hf,dtype=torch.float32); d['service'].x=torch.tensor(sf,dtype=torch.float32); d['flow','to','host'].edge_index=torch.stack([torch.cat([f,f]),torch.cat([torch.tensor(si),torch.tensor(di)])],0); d['flow','to','service'].edge_index=torch.stack([f,torch.tensor(svi)],0); d=ToUndirected()(d); d.window=str(win); out.append(d)
    return out
def eval_tag(tag):
    df=pd.read_csv(LAB/f'{tag}_predictions.csv'); gs=build_graphs(df); et=gs[0].edge_types
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.conv1=HeteroConv({e:GATConv((-1,-1),32,heads=4,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.conv2=HeteroConv({e:GATConv((-1,-1),32,heads=1,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.lin=torch.nn.Linear(32,6); self.dropout=.3
        def forward(self,xd,ed):
            x=self.conv1(xd,ed); x={k:F.elu(v) for k,v in x.items()}; x={k:F.dropout(v,p=self.dropout,training=self.training) for k,v in x.items()}; x=self.conv2(x,ed); x={k:F.elu(v) for k,v in x.items()}; return self.lin(x['flow'])
    ps=[]; ys=[]
    for seed in [42,2027,3407,2024,2025]:
        m=Net(); m.load_state_dict(torch.load(Path(EXPERIMENTS)/'six_class_temporal_only_gat'/f'gat_seed{seed}.pt',map_location='cpu',weights_only=True)); m.eval()
        with torch.no_grad():
            for g in gs: ps.append(F.softmax(m(g.x_dict,g.edge_index_dict),1).numpy()); ys.append(g['flow'].y.numpy())
        # collect all seeds: currently appends per seed; do proper below
    # redo accumulation correctly
    probs=np.zeros((sum(int(g['flow'].num_nodes) for g in gs),6)); y=np.concatenate([g['flow'].y.numpy() for g in gs]); cnt=0
    for seed in [42,2027,3407,2024,2025]:
        m=Net(); m.load_state_dict(torch.load(Path(EXPERIMENTS)/'six_class_temporal_only_gat'/f'gat_seed{seed}.pt',map_location='cpu',weights_only=True)); m.eval(); ps=[]; o=0
        with torch.no_grad():
            for g in gs: ps.append(F.softmax(m(g.x_dict,g.edge_index_dict),1).numpy())
        probs+=np.concatenate(ps,0)
    probs/=5; pred=probs.argmax(1); pr,rc,f1,sup=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],zero_division=0)
    print(tag,'CORAL temporal acc',round(accuracy_score(y,pred),3),'macro',round(f1_score(y,pred,labels=[0,1,2,3],average='macro'),3),'pred',np.bincount(pred,minlength=6).tolist(),flush=True); print({c:round(f1[i],3) for i,c in enumerate(CLASSES[:4])},flush=True)
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=[0,1,2,3],average='macro')),'per_class':{c:float(f1[i]) for i,c in enumerate(CLASSES[:4])},'pred_counts':np.bincount(pred,minlength=6).tolist()}
res={}
for tag in ['lab_campaign2','lab_campaign5']:
    res[tag]=eval_tag(tag)
(LAB/'zero_shot_coral_metrics.json').write_text(json.dumps(res,indent=1)); print('saved',flush=True)
