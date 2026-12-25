# -*- coding: utf-8 -*-
"""Label budget for the cascade: train both branches on a labeled subset of campaign1
(all campaign1 flows stay in the graph; only labeled subset contributes loss), test on campaign2/3."""
import sys, json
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
torch.set_num_threads(4); LAB=Path(EXPERIMENTS)/'vm_lab'; CLASSES=['Normal','Scan','DoS/DDoS','BruteForce']
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; H_MU,H_SD=sc['host_mu'],sc['host_sd']; S_MU,S_SD=sc['svc_mu'],sc['svc_sd']
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; CONST=np.abs(F_MU[0])<1e-12
def build_graphs(df):
    df=df.copy(); df['window_1min']=pd.to_datetime(df['window_1min']); out=[]
    for win, sub in df.groupby('window_1min',sort=True):
        sub=sub.reset_index(drop=True); N=len(sub); Xraw=sub[MODEL_FEATURES].to_numpy(np.float32).copy(); Xraw[:,CONST]=0; X=np.clip((Xraw-F_MU)/F_SD,-20,20); T=sub[TCOLS].to_numpy(np.float32); Xall=np.hstack([X,T])
        src=sub['src_ip'].astype(str).to_numpy(); dst=sub['dst_ip'].astype(str).to_numpy(); hosts=pd.unique(np.concatenate([src,dst])); hmap={h:i for i,h in enumerate(hosts)}; H=len(hosts); si=np.array([hmap[x] for x in src],np.int64); di=np.array([hmap[x] for x in dst],np.int64)
        svc=(sub['dst_port'].astype('int64').astype(str)+'|'+sub['protocol'].astype(str)).to_numpy(); services=pd.unique(svc); smap={s:i for i,s in enumerate(services)}; S=len(services); svi=np.array([smap[x] for x in svc],np.int64)
        hdeg=(np.bincount(si,minlength=H)+np.bincount(di,minlength=H)).astype(np.float32); hf=(np.stack([np.log1p(hdeg),hdeg],1)-H_MU)/H_SD
        ports=sub['dst_port'].to_numpy(np.float32); protos=sub['protocol'].to_numpy(np.float32); sdeg=np.bincount(svi,minlength=S).astype(np.float32); p0=np.zeros(S,np.float32); pr0=np.zeros(S,np.float32)
        for i in range(S): m=svi==i; p0[i]=ports[m][0]; pr0[i]=protos[m][0]
        sf=(np.stack([np.log1p(np.maximum(p0,0)),pr0,np.log1p(sdeg)],1)-S_MU)/S_SD
        f=torch.arange(N); d=HeteroData(); d['flow'].x=torch.tensor(Xall,dtype=torch.float32); d['flow'].y=torch.tensor(sub['y'].to_numpy(np.int64)); d['host'].x=torch.tensor(hf,dtype=torch.float32); d['service'].x=torch.tensor(sf,dtype=torch.float32); d['flow','to','host'].edge_index=torch.stack([torch.cat([f,f]),torch.cat([torch.tensor(si),torch.tensor(di)])],0); d['flow','to','service'].edge_index=torch.stack([f,torch.tensor(svi)],0); d=ToUndirected()(d); d.window=str(win); out.append(d)
    return out
d1=pd.read_csv(LAB/'lab_campaign_predictions.csv'); d2=pd.read_csv(LAB/'lab_campaign2_predictions.csv'); d3=pd.read_csv(LAB/'lab_campaign3_predictions.csv'); d4=pd.read_csv(LAB/'lab_campaign4_predictions.csv'); d5=pd.read_csv(LAB/'lab_campaign5_predictions.csv'); tr=build_graphs(d1); te2=build_graphs(d2); te3=build_graphs(d3); te4=build_graphs(d4); te5=build_graphs(d5); et=tr[0].edge_types
ytrain=np.concatenate([g['flow'].y.numpy() for g in tr]); print('train',len(ytrain),'test',sum(g['flow'].num_nodes for g in te2),sum(g['flow'].num_nodes for g in te3),flush=True)
class Net(torch.nn.Module):
    def __init__(self,in_dim):
        super().__init__(); self.conv1=HeteroConv({e:GATConv((-1,-1),32,heads=4,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.conv2=HeteroConv({e:GATConv((-1,-1),32,heads=1,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.lin=torch.nn.Linear(32,4); self.dropout=.3
    def forward(self,xd,ed):
        x=self.conv1(xd,ed); x={k:F.elu(v) for k,v in x.items()}; x={k:F.dropout(v,p=self.dropout,training=self.training) for k,v in x.items()}; x=self.conv2(x,ed); x={k:F.elu(v) for k,v in x.items()}; return self.lin(x['flow'])
def sx(g,mode):
    xd={k:v for k,v in g.x_dict.items()}
    if mode=='temporal_only': xd['flow']=xd['flow'][:,76:99]
    return xd,g.edge_index_dict
def coll(m,gs,mode):
    m.eval(); ps=[]; ys=[]
    with torch.no_grad():
        for g in gs:
            xd,ed=sx(g,mode); ps.append(F.softmax(m(xd,ed),1).numpy()); ys.append(g['flow'].y.numpy())
    return np.concatenate(ys),np.concatenate(ps)
def met(y,p):
    pred=p if p.ndim==1 else p.argmax(1); pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],zero_division=0); return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=[0,1,2,3],average='macro',zero_division=0)),'per_class':{CLASSES[i]:{'precision':float(pr[i]),'recall':float(rc[i]),'f1':float(f1[i])} for i in range(4)},'confusion':confusion_matrix(y,pred,labels=[0,1,2,3]).tolist()}
def mask_for(frac,seed=12345):
    if frac>=1.0: return np.ones(len(ytrain),bool)
    rng=np.random.RandomState(seed+int(frac*10000)); mask=np.zeros(len(ytrain),bool)
    for c in range(4):
        idx=np.flatnonzero(ytrain==c); n=max(4,int(round(frac*len(idx)))); mask[rng.choice(idx,size=min(n,len(idx)),replace=False)]=True
    return mask
rows=[]; out={}
for frac in [0.01,0.05,0.10,0.25,0.50,1.0]:
    mask=mask_for(frac); nm=int(mask.sum()); print('\nFRAC',frac,'labeled',nm,'perclass',np.bincount(ytrain[mask],minlength=4).tolist(),flush=True)
    # per-graph masks
    off=0; gm=[]
    for g in tr:
        n=int(g['flow'].num_nodes); gm.append(torch.tensor(mask[off:off+n])); off+=n
    for mode in ['all','temporal_only']:
        cols=list(range(99)) if mode=='all' else list(range(76,99)); ps2=[]; ps3=[]; ps4=[]; ps5=[]
        for seed in [42,2027,3407]:
            torch.manual_seed(seed); np.random.seed(seed); m=Net(len(cols)); cnt=np.bincount(ytrain[mask],minlength=4).astype(float); w=1/np.sqrt(np.maximum(cnt,1)); w=w/w.mean(); cw=torch.tensor(w,dtype=torch.float32); opt=torch.optim.Adam(m.parameters(),lr=0.003,weight_decay=1e-4); lossf=torch.nn.CrossEntropyLoss(weight=cw)
            for ep in range(40):
                m.train()
                for g,mm in zip(tr,gm):
                    if not bool(mm.any()): continue
                    opt.zero_grad(); logits=m(sx(g,mode)[0],sx(g,mode)[1]); loss=lossf(logits[mm],g['flow'].y[mm]); loss.backward(); opt.step()
            _,p2=coll(m,te2,mode); _,p3=coll(m,te3,mode); _,p4=coll(m,te4,mode); _,p5=coll(m,te5,mode); ps2.append(p2); ps3.append(p3); ps4.append(p4); ps5.append(p5)
        out[f'{frac}_{mode}']={'p2':np.mean(ps2,0),'p3':np.mean(ps3,0),'p4':np.mean(ps4,0),'p5':np.mean(ps5,0)}
        print(mode,'c2 allmean',round(f1_score(np.concatenate([g['flow'].y.numpy() for g in te2]),out[f'{frac}_{mode}']['p2'].argmax(1),labels=[0,1,2,3],average='macro'),3),flush=True)
    # cascade at this label budget
    row={'frac':frac,'n_labeled':nm}
    for tag,kk,tg in [('c2','p2',te2),('c3','p3',te3),('c4','p4',te4),('c5','p5',te5)]:
        Pa=out[f'{frac}_all'][kk]; Pt=out[f'{frac}_temporal_only'][kk]; yv=np.concatenate([g['flow'].y.numpy() for g in tg]); pred=np.where(Pt.argmax(1)==2,2,Pa.argmax(1)); mm=met(yv,pred); row[tag]={'accuracy':mm['accuracy'],'macro_f1':mm['macro_f1'],'per_class':{c:mm['per_class'][c]['f1'] for c in CLASSES}}
    rows.append(row); print('CASCADE',json.dumps(row,ensure_ascii=False),flush=True)
(LAB/'cascade_label_budget_c45_metrics.json').write_text(json.dumps({'classes':CLASSES,'rows':rows},ensure_ascii=False,indent=1),encoding='utf-8'); pd.DataFrame([{'frac':r['frac'],'n_labeled':r['n_labeled'],'c2_acc':r['c2']['accuracy'],'c2_macro':r['c2']['macro_f1'],'c3_acc':r['c3']['accuracy'],'c3_macro':r['c3']['macro_f1'],'c4_acc':r['c4']['accuracy'],'c4_macro':r['c4']['macro_f1'],'c5_acc':r['c5']['accuracy'],'c5_macro':r['c5']['macro_f1']} for r in rows]).to_csv(LAB/'cascade_label_budget_summary.csv',index=False)
print('saved',flush=True)
