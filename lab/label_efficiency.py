# -*- coding: utf-8 -*-
"""Label-efficiency of CICIDS-pretrained vs scratch temporal GAT on VM data.

Train on campaign1+campaign2 flows with only a labeled subset; all flows remain
in the training graphs (transductive), loss is computed only on labeled flows.
Test on fully held-out campaign3. Fixed 40 epochs, 3 seeds, no test-based selection.
"""
import sys, json, os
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

d1=pd.read_csv(LAB/'lab_campaign_predictions.csv'); d2=pd.read_csv(LAB/'lab_campaign2_predictions.csv'); d3=pd.read_csv(LAB/'lab_campaign3_predictions.csv')
tr=build_graphs(pd.concat([d1,d2],ignore_index=True)); te=build_graphs(d3); et=tr[0].edge_types
print('train graphs',len(tr),'flows',sum(g['flow'].num_nodes for g in tr),'test graphs',len(te),'flows',sum(g['flow'].num_nodes for g in te),flush=True)
# global per-flow labels for train
ytrain=np.concatenate([g['flow'].y.numpy() for g in tr]); ytest=np.concatenate([g['flow'].y.numpy() for g in te])
counts_all=np.bincount(ytrain,minlength=4); print('train class counts',counts_all.tolist(),flush=True)

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.conv1=HeteroConv({e:GATConv((-1,-1),32,heads=4,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.conv2=HeteroConv({e:GATConv((-1,-1),32,heads=1,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.lin=torch.nn.Linear(32,4); self.dropout=.3
    def forward(self,xd,ed):
        x=self.conv1(xd,ed); x={k:F.elu(v) for k,v in x.items()}; x={k:F.dropout(v,p=self.dropout,training=self.training) for k,v in x.items()}; x=self.conv2(x,ed); x={k:F.elu(v) for k,v in x.items()}; return self.lin(x['flow'])
def collect(m):
    m.eval(); ps=[]; ys=[]
    with torch.no_grad():
        for g in te:
            p=F.softmax(m(g.x_dict,g.edge_index_dict),1).numpy(); ps.append(p); ys.append(g['flow'].y.numpy())
    return np.concatenate(ys), np.concatenate(ps)
def met(y,p):
    pred=p.argmax(1); pr,rc,f1,sup=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],zero_division=0)
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=[0,1,2,3],average='macro',zero_division=0)),'per_class':{CLASSES[i]:{'precision':float(pr[i]),'recall':float(rc[i]),'f1':float(f1[i]),'support':int(sup[i])} for i in range(4)},'confusion':confusion_matrix(y,pred,labels=[0,1,2,3]).tolist()}

def make_label_mask(frac, seed=12345):
    if frac>=1.0: return np.ones(len(ytrain),bool)
    rng=np.random.RandomState(seed+int(frac*10000)); mask=np.zeros(len(ytrain),bool)
    for c in range(4):
        idx=np.flatnonzero(ytrain==c); n=max(4,int(round(frac*len(idx)))); pick=rng.choice(idx,size=min(n,len(idx)),replace=False); mask[pick]=True
    return mask

def train_finetune(mask, seed, pretrained):
    torch.manual_seed(seed); np.random.seed(seed); m=Net()
    if pretrained:
        sd=torch.load(Path(EXPERIMENTS)/'six_class_temporal_only_gat'/'gat_seed42.pt',map_location='cpu',weights_only=True); sd={k:v for k,v in sd.items() if not k.startswith('lin.')}; m.load_state_dict(sd,strict=False)
    # per-graph masks
    off=0; gm=[]
    for g in tr:
        n=int(g['flow'].num_nodes); gm.append(torch.tensor(mask[off:off+n])); off+=n
    # class weights from labeled subset only
    cnt=np.bincount(ytrain[mask],minlength=4).astype(float); w=1/np.sqrt(np.maximum(cnt,1)); w=w/w.mean(); cw=torch.tensor(w,dtype=torch.float32)
    opt=torch.optim.Adam(m.parameters(),lr=0.003,weight_decay=1e-4); lossf=torch.nn.CrossEntropyLoss(weight=cw)
    for ep in range(1,41):
        m.train()
        for g,mm in zip(tr,gm):
            if not bool(mm.any()): continue
            opt.zero_grad(); logits=m(g.x_dict,g.edge_index_dict); y=g['flow'].y; loss=lossf(logits[mm],y[mm]); loss.backward(); opt.step()
    y,p=collect(m); return met(y,p)

fracs=[float(x) for x in os.environ.get('FRACS','0.01,0.05,0.10,0.25,0.50,1.0').split(',')]; seeds=[42,2027,3407]; modes=['pretrained_ft','scratch']; PERMUTE=os.environ.get('PERMUTE','0')=='1'; OUT_SUFFIX=os.environ.get('OUT_SUFFIX',''); tr_y_orig=[g['flow'].y.clone() for g in tr]
rows=[]; allres={}
for frac in fracs:
    for g,orig in zip(tr,tr_y_orig): g['flow'].y=orig.clone()
    mask=make_label_mask(frac); nm=int(mask.sum()); print('\nFRAC',frac,'labeled',nm,'perclass',np.bincount(ytrain[mask],minlength=4).tolist(),'PERMUTE',PERMUTE,flush=True)
    if PERMUTE:
        rng=np.random.RandomState(777); ylab=ytrain.copy(); ylab[mask]=rng.permutation(ytrain[mask]); off=0
        for g in tr:
            n=int(g['flow'].num_nodes); ynew=g['flow'].y.clone(); gm=torch.tensor(mask[off:off+n]); ynew[gm]=torch.tensor(ylab[off:off+n][mask[off:off+n]]); g['flow'].y=ynew; off+=n
    for mode in modes:
        runs=[]
        for s in seeds:
            m=met(*collect_dummy) if False else train_finetune(mask,s,mode=='pretrained_ft'); runs.append({'seed':s,**m}); print(' ',mode,s,'acc',round(m['accuracy'],4),'macro',round(m['macro_f1'],4),'f1',{c:round(m['per_class'][c]['f1'],3) for c in CLASSES},flush=True)
        accs=[r['accuracy'] for r in runs]; f1s=[r['macro_f1'] for r in runs]
        row={'frac':frac,'n_labeled':nm,'mode':mode,'n_seeds':len(seeds),'acc_mean':float(np.mean(accs)),'acc_std':float(np.std(accs,ddof=1)),'macro_f1_mean':float(np.mean(f1s)),'macro_f1_std':float(np.std(f1s,ddof=1))}
        rows.append(row); allres[f'{frac}_{mode}']={'summary':row,'runs':runs}
        print('SUMMARY',row,flush=True)
(LAB/f'label_efficiency_metrics{OUT_SUFFIX}.json').write_text(json.dumps({'classes':CLASSES,'train_counts':counts_all.tolist(),'results':allres},ensure_ascii=False,indent=1),encoding='utf-8')
pd.DataFrame(rows).to_csv(LAB/f'label_efficiency_summary{OUT_SUFFIX}.csv',index=False)
print('saved',LAB/f'label_efficiency_summary{OUT_SUFFIX}.csv',flush=True)
