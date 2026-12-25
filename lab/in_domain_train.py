# -*- coding: utf-8 -*-
"""In-domain VM transfer test: train a 4-class GAT on campaign1, evaluate on campaign2."""
import sys, json, copy, os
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
torch.set_num_threads(4)
LAB=Path(EXPERIMENTS)/'vm_lab'; CLASSES=['Normal','Scan','DoS/DDoS','BruteForce']
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; H_MU,H_SD=sc['host_mu'],sc['host_sd']; S_MU,S_SD=sc['svc_mu'],sc['svc_sd']
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']
CONST=np.abs(F_MU[0])<1e-12

def build_graphs(df):
    df=df.copy(); df['window_1min']=pd.to_datetime(df['window_1min']); out=[]
    for win, sub in df.groupby('window_1min',sort=True):
        sub=sub.reset_index(drop=True); N=len(sub)
        Xraw=sub[MODEL_FEATURES].to_numpy(np.float32).copy(); Xraw[:,CONST]=0; X=np.clip((Xraw-F_MU)/F_SD,-20,20)
        T=sub[TCOLS].to_numpy(np.float32); Xall=np.hstack([X,T])
        src=sub['src_ip'].astype(str).to_numpy(); dst=sub['dst_ip'].astype(str).to_numpy(); hosts=pd.unique(np.concatenate([src,dst])); hmap={h:i for i,h in enumerate(hosts)}; H=len(hosts)
        si=np.array([hmap[x] for x in src],np.int64); di=np.array([hmap[x] for x in dst],np.int64)
        svc=(sub['dst_port'].astype('int64').astype(str)+'|'+sub['protocol'].astype(str)).to_numpy(); services=pd.unique(svc); smap={s:i for i,s in enumerate(services)}; S=len(services); svi=np.array([smap[x] for x in svc],np.int64)
        hdeg=(np.bincount(si,minlength=H)+np.bincount(di,minlength=H)).astype(np.float32); hf=(np.stack([np.log1p(hdeg),hdeg],1)-H_MU)/H_SD
        ports=sub['dst_port'].to_numpy(np.float32); protos=sub['protocol'].to_numpy(np.float32); sdeg=np.bincount(svi,minlength=S).astype(np.float32)
        p0=np.zeros(S,np.float32); pr0=np.zeros(S,np.float32)
        for i in range(S):
            m=svi==i; p0[i]=ports[m][0]; pr0[i]=protos[m][0]
        sf=(np.stack([np.log1p(np.maximum(p0,0)),pr0,np.log1p(sdeg)],1)-S_MU)/S_SD
        f=torch.arange(N); d=HeteroData(); d['flow'].x=torch.tensor(Xall,dtype=torch.float32); d['flow'].y=torch.tensor(sub['y'].to_numpy(np.int64)); d['host'].x=torch.tensor(hf,dtype=torch.float32); d['service'].x=torch.tensor(sf,dtype=torch.float32)
        d['flow','to','host'].edge_index=torch.stack([torch.cat([f,f]),torch.cat([torch.tensor(si),torch.tensor(di)])],0); d['flow','to','service'].edge_index=torch.stack([f,torch.tensor(svi)],0)
        d=ToUndirected()(d); d.window=str(win); out.append(d)
    return out

SEED=int(os.environ.get('SEED','42')); TRAIN_TAGS=os.environ.get('TRAIN_TAGS','lab_campaign').split(','); TEST_TAG=os.environ.get('TEST_TAG','lab_campaign2'); SUFFIX=os.environ.get('SUFFIX','')
d1=pd.concat([pd.read_csv(LAB/f'{t}_predictions.csv') for t in TRAIN_TAGS],ignore_index=True); d2=pd.read_csv(LAB/f'{TEST_TAG}_predictions.csv')
for d in (d1,d2):
    assert set(d['y'].unique()).issubset({0,1,2,3}), d['y'].unique()
tr=build_graphs(d1); te=build_graphs(d2); et=tr[0].edge_types
print('train tags',TRAIN_TAGS,'test tag',TEST_TAG,'train graphs',len(tr),'flows',sum(g['flow'].num_nodes for g in tr),'test graphs',len(te),'flows',sum(g['flow'].num_nodes for g in te),flush=True)

class Net(torch.nn.Module):
    def __init__(self, in_dim=99):
        super().__init__(); self.in_dim=in_dim
        self.conv1=HeteroConv({e:GATConv((-1,-1),32,heads=4,add_self_loops=False,dropout=.2) for e in et},aggr='sum')
        self.conv2=HeteroConv({e:GATConv((-1,-1),32,heads=1,add_self_loops=False,dropout=.2) for e in et},aggr='sum')
        self.lin=torch.nn.Linear(32,4); self.dropout=.3
    def forward(self,xd,ed):
        x=self.conv1(xd,ed); x={k:F.elu(v) for k,v in x.items()}; x={k:F.dropout(v,p=self.dropout,training=self.training) for k,v in x.items()}; x=self.conv2(x,ed); x={k:F.elu(v) for k,v in x.items()}; return self.lin(x['flow'])

def prep(g,use_temporal):
    xd={k:v for k,v in g.x_dict.items()}
    if not use_temporal: xd['flow']=xd['flow'][:,:76]
    return xd,g.edge_index_dict
def collect(m,gs,use_temporal):
    m.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for g in gs:
            xd,ed=prep(g,use_temporal); p=F.softmax(m(xd,ed),1).numpy(); ps.append(p); ys.append(g['flow'].y.numpy())
    return np.concatenate(ys),np.concatenate(ps)
def met(y,p):
    pred=p.argmax(1); labels=[0,1,2,3]; pr,rc,f1,sup=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),'per_class':{CLASSES[i]:{'precision':float(pr[i]),'recall':float(rc[i]),'f1':float(f1[i]),'support':int(sup[i])} for i in range(4)},'confusion':confusion_matrix(y,pred,labels=labels).tolist()}

def train(use_temporal, init=None, epochs=40, lr=0.003):
    torch.manual_seed(SEED); np.random.seed(SEED); m=Net(); 
    if init:
        sd=torch.load(init,map_location='cpu',weights_only=True)
        sd={k:v for k,v in sd.items() if not k.startswith('lin.')}
        m.load_state_dict(sd,strict=False)
    ytr=np.concatenate([g['flow'].y.numpy() for g in tr]); cnt=np.bincount(ytr,minlength=4).astype(float); w=1/np.sqrt(np.maximum(cnt,1)); w=w/w.mean(); cw=torch.tensor(w,dtype=torch.float32)
    opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=1e-4); lossf=torch.nn.CrossEntropyLoss(weight=cw)
    hist=[]
    for ep in range(1,epochs+1):
        m.train()
        for g in tr:
            opt.zero_grad(); xd,ed=prep(g,use_temporal); logits=m(xd,ed); loss=lossf(logits,g['flow'].y); loss.backward(); opt.step()
        if ep in (5,10,15,20,25,30,35,40):
            yv,pv=collect(m,tr,use_temporal); yt,pt=collect(m,te,use_temporal); hist.append({'epoch':ep,'train_f1':float(f1_score(yv,pv.argmax(1),average='macro')),'test_f1':float(f1_score(yt,pt.argmax(1),labels=[0,1,2,3],average='macro')),'test_acc':float(accuracy_score(yt,pt.argmax(1)))}); print('ep',ep,hist[-1],flush=True)
    return m,met(*collect(m,te,use_temporal)),hist

res={}
for name,use_temporal,init in [('static_scratch',False,None),('temporal_scratch',True,None),('temporal_pretrained_ft',True,str(Path(EXPERIMENTS)/'six_class_temporal_only_gat'/'gat_seed42.pt'))]:
    m,mt,h=train(use_temporal,init=init); res[name]={'metrics':mt,'history':h}; print('RESULT',name,'acc',round(mt['accuracy'],3),'macro_f1',round(mt['macro_f1'],3),flush=True); print({k:round(v['f1'],3) for k,v in mt['per_class'].items()},flush=True)
    torch.save(m.state_dict(),LAB/f'indomain_{name}{SUFFIX}.pt')
(LAB/f'indomain_metrics{SUFFIX}.json').write_text(json.dumps(res,ensure_ascii=False,indent=1),encoding='utf-8')
print('saved',LAB/f'indomain_metrics{SUFFIX}.json',flush=True)
