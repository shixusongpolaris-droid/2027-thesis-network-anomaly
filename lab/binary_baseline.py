# -*- coding: utf-8 -*-
"""VM binary (Normal vs Attack) baseline on existing campaigns c1-c5.

Train: c1 only -> test c2,c3,c4,c5;  c1+c2 -> test c3,c4,c5.
Modes: all 99d / temporal-only 23d / flow-only 76d. 3 seeds, 40 epochs, no test tuning.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from torch_geometric.nn import HeteroConv, GATConv
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, confusion_matrix
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
torch.set_num_threads(4); LAB=Path(EXPERIMENTS)/'vm_lab'
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; H_MU,H_SD=sc['host_mu'],sc['host_sd']; S_MU,S_SD=sc['svc_mu'],sc['svc_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']
def build_graphs(df):
    df=df.copy(); df['window_1min']=pd.to_datetime(df['window_1min']); out=[]; pos=0
    for win, sub in df.groupby('window_1min',sort=True):
        sub=sub.reset_index(drop=True); N=len(sub); Xraw=sub[MODEL_FEATURES].to_numpy(np.float32).copy(); Xraw[:,CONST]=0; X=np.clip((Xraw-F_MU)/F_SD,-20,20); T=sub[TCOLS].to_numpy(np.float32); Xall=np.hstack([X,T])
        src=sub['src_ip'].astype(str).to_numpy(); dst=sub['dst_ip'].astype(str).to_numpy(); hosts=pd.unique(np.concatenate([src,dst])); hmap={h:i for i,h in enumerate(hosts)}; H=len(hosts); si=np.array([hmap[x] for x in src],np.int64); di=np.array([hmap[x] for x in dst],np.int64)
        svc=(sub['dst_port'].astype('int64').astype(str)+'|'+sub['protocol'].astype(str)).to_numpy(); services=pd.unique(svc); smap={s:i for i,s in enumerate(services)}; S=len(services); svi=np.array([smap[x] for x in svc],np.int64)
        hdeg=(np.bincount(si,minlength=H)+np.bincount(di,minlength=H)).astype(np.float32); hf=(np.stack([np.log1p(hdeg),hdeg],1)-H_MU)/H_SD; ports=sub['dst_port'].to_numpy(np.float32); protos=sub['protocol'].to_numpy(np.float32); sdeg=np.bincount(svi,minlength=S).astype(np.float32); p0=np.zeros(S,np.float32); pr0=np.zeros(S,np.float32)
        for i in range(S): m=svi==i; p0[i]=ports[m][0]; pr0[i]=protos[m][0]
        sf=(np.stack([np.log1p(np.maximum(p0,0)),pr0,np.log1p(sdeg)],1)-S_MU)/S_SD
        f=torch.arange(N); d=HeteroData(); d['flow'].x=torch.tensor(Xall,dtype=torch.float32); d['flow'].y=torch.tensor((sub['y'].to_numpy()!=0).astype(np.int64)); d['host'].x=torch.tensor(hf,dtype=torch.float32); d['service'].x=torch.tensor(sf,dtype=torch.float32); d['flow','to','host'].edge_index=torch.stack([torch.cat([f,f]),torch.cat([torch.tensor(si),torch.tensor(di)])],0); d['flow','to','service'].edge_index=torch.stack([f,torch.tensor(svi)],0); d=ToUndirected()(d); d.window=str(win); out.append(d)
    return out
data={tag:build_graphs(pd.read_csv(LAB/f'{tag}_predictions.csv')) for tag in ['lab_campaign','lab_campaign2','lab_campaign3','lab_campaign4','lab_campaign5']}
tagname={'lab_campaign':'c1','lab_campaign2':'c2','lab_campaign3':'c3','lab_campaign4':'c4','lab_campaign5':'c5'}
for k,gs in data.items(): print(k,tagname[k],'graphs',len(gs),'flows',sum(g['flow'].num_nodes for g in gs),'attack',int(sum(g['flow'].y.sum().item() for g in gs)),flush=True)
et=data['lab_campaign'][0].edge_types
class Net(torch.nn.Module):
    def __init__(self,in_dim):
        super().__init__(); self.conv1=HeteroConv({e:GATConv((-1,-1),32,heads=4,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.conv2=HeteroConv({e:GATConv((-1,-1),32,heads=1,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.lin=torch.nn.Linear(32,2); self.dropout=.3
    def forward(self,xd,ed):
        x=self.conv1(xd,ed); x={k:F.elu(v) for k,v in x.items()}; x={k:F.dropout(v,p=self.dropout,training=self.training) for k,v in x.items()}; x=self.conv2(x,ed); x={k:F.elu(v) for k,v in x.items()}; return self.lin(x['flow'])
def sx(g,mode):
    xd={k:v for k,v in g.x_dict.items()}
    if mode=='temporal_only': xd['flow']=xd['flow'][:,76:99]
    elif mode=='flow_only': xd['flow']=xd['flow'][:,:76]
    return xd,g.edge_index_dict
def coll(m,gs,mode):
    m.eval(); ps=[]; ys=[]
    with torch.no_grad():
        for g in gs:
            xd,ed=sx(g,mode); ps.append(F.softmax(m(xd,ed),1).numpy()); ys.append(g['flow'].y.numpy())
    return np.concatenate(ys),np.concatenate(ps)
def metrics(y,p):
    pr=p.argmax(1); tn,fp,fn,tp=confusion_matrix(y,pr,labels=[0,1]).ravel(); rec=tp/max(tp+fn,1); fpr=fp/max(fp+tn,1); return {'auroc':float(roc_auc_score(y,p[:,1])),'ap':float(average_precision_score(y,p[:,1])),'recall@0.5':float(rec),'fpr@0.5':float(fpr),'tp':int(tp),'fn':int(fn),'fp':int(fp),'tn':int(tn)}
results={}; probs={}
for train_keys, train_name in [(['lab_campaign'],'c1'),(['lab_campaign','lab_campaign2'],'c1+c2')]:
    tr=[g for k in train_keys for g in data[k]]; ytr=np.concatenate([g['flow'].y.numpy() for g in tr]); cnt=np.bincount(ytr,minlength=2).astype(float); w=cnt.sum()/(2*np.maximum(cnt,1)); cw=torch.tensor(w,dtype=torch.float32); print('\nTRAIN',train_name,'counts',cnt.tolist(),'weights',w.tolist(),flush=True)
    for mode in ['all','temporal_only','flow_only']:
        in_dim={'all':99,'temporal_only':23,'flow_only':76}[mode]; ps_by_test={k:[] for k in data if k not in train_keys}; runs_by_test={k:[] for k in ps_by_test}
        for seed in [42,2027,3407]:
            torch.manual_seed(seed); np.random.seed(seed); m=Net(in_dim); opt=torch.optim.Adam(m.parameters(),lr=0.003,weight_decay=1e-4); lossf=torch.nn.CrossEntropyLoss(weight=cw)
            for ep in range(40):
                m.train()
                for g in tr:
                    opt.zero_grad(); xd,ed=sx(g,mode); loss=lossf(m(xd,ed),g['flow'].y); loss.backward(); opt.step()
            for k in ps_by_test:
                y,p=coll(m,data[k],mode); ps_by_test[k].append(p); runs_by_test[k].append({'seed':seed,**metrics(y,p)})
        for k in ps_by_test:
            probs[f'{train_name}_{mode}_{tagname[k]}']=np.mean(ps_by_test[k],0)
            t='+'.join([tagname[x] for x in train_keys])+'->'+tagname[k]; results.setdefault(t,{})[mode]={'mae':None,'mean':{mname:float(np.mean([r[mname] for r in runs_by_test[k]])) for mname in ['auroc','ap','recall@0.5','fpr@0.5']},'runs':runs_by_test[k]}
            print(t,mode,{mname:round(results[t][mode]['mean'][mname],4) for mname in ['auroc','ap','recall@0.5','fpr@0.5']},flush=True)
np.savez_compressed(LAB/'binary_baseline_probs.npz',**probs); (LAB/'binary_baseline_metrics.json').write_text(json.dumps(results,indent=1),encoding='utf-8'); print('saved',flush=True)
