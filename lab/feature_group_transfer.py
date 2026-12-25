# -*- coding: utf-8 -*-
"""Cross-attack transfer with small feature groups added to the 23 temporal features.
Train campaign1 (hping SYN DoS), test campaign2 (ab HTTP DoS); 3 seeds."""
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
d1=pd.read_csv(LAB/'lab_campaign_predictions.csv'); d2=pd.read_csv(LAB/'lab_campaign2_predictions.csv'); tr=build_graphs(d1); te=build_graphs(d2); et=tr[0].edge_types
T=list(range(76,99)); FI={c:MODEL_FEATURES.index(c) for c in MODEL_FEATURES}
flags=[FI[c] for c in ['Fwd PSH Flags','Bwd PSH Flags','Fwd URG Flags','Bwd URG Flags','FIN Flag Count','SYN Flag Count','RST Flag Count','PSH Flag Count','ACK Flag Count','URG Flag Count','CWE Flag Count','ECE Flag Count']]
pkt=[FI[c] for c in ['Flow Duration','Total Fwd Packets','Total Backward Packets','Total Length of Fwd Packets','Total Length of Bwd Packets','Min Packet Length','Max Packet Length','Packet Length Mean','Packet Length Std','Average Packet Size','Init_Win_bytes_forward','Init_Win_bytes_backward','Fwd Header Length','Bwd Header Length','Fwd Packets/s','Bwd Packets/s','Flow Packets/s','Flow Bytes/s']]
small=[FI[c] for c in ['SYN Flag Count','RST Flag Count','ACK Flag Count','Total Fwd Packets','Total Backward Packets','Flow Duration','Flow Packets/s','Min Packet Length','Max Packet Length','Init_Win_bytes_forward','Init_Win_bytes_backward','Down/Up Ratio']]
GROUPS={'temporal_only':T,'temporal_flags':T+flags,'temporal_pkt':T+pkt,'temporal_small':T+small,'all':list(range(99))}
print('group dims',{k:len(v) for k,v in GROUPS.items()},flush=True)
class Net(torch.nn.Module):
    def __init__(self,in_dim):
        super().__init__(); self.conv1=HeteroConv({e:GATConv((-1,-1),32,heads=4,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.conv2=HeteroConv({e:GATConv((-1,-1),32,heads=1,add_self_loops=False,dropout=.2) for e in et},aggr='sum'); self.lin=torch.nn.Linear(32,4); self.dropout=.3
    def forward(self,xd,ed):
        x=self.conv1(xd,ed); x={k:F.elu(v) for k,v in x.items()}; x={k:F.dropout(v,p=self.dropout,training=self.training) for k,v in x.items()}; x=self.conv2(x,ed); x={k:F.elu(v) for k,v in x.items()}; return self.lin(x['flow'])
def slice_x(g,cols):
    xd={k:v for k,v in g.x_dict.items()}; xd['flow']=xd['flow'][:,cols]; return xd,g.edge_index_dict
def collect(m,cols):
    m.eval(); ps=[]; ys=[]
    with torch.no_grad():
        for g in te:
            xd,ed=slice_x(g,cols); p=F.softmax(m(xd,ed),1).numpy(); ps.append(p); ys.append(g['flow'].y.numpy())
    return np.concatenate(ys),np.concatenate(ps)
def met(y,p):
    pred=p.argmax(1); pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],zero_division=0); return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=[0,1,2,3],average='macro',zero_division=0)),'per_class':{CLASSES[i]:{'precision':float(pr[i]),'recall':float(rc[i]),'f1':float(f1[i])} for i in range(4)}}
ytrain=np.concatenate([g['flow'].y.numpy() for g in tr]); cnt=np.bincount(ytrain,minlength=4).astype(float); w=1/np.sqrt(np.maximum(cnt,1)); w=w/w.mean(); cw=torch.tensor(w,dtype=torch.float32)
res={}; probs={}
for mode,cols in GROUPS.items():
    runs=[]
    for seed in [42,2027,3407]:
        torch.manual_seed(seed); np.random.seed(seed); m=Net(len(cols)); opt=torch.optim.Adam(m.parameters(),lr=0.003,weight_decay=1e-4); lossf=torch.nn.CrossEntropyLoss(weight=cw)
        for ep in range(40):
            m.train()
            for g in tr:
                opt.zero_grad(); xd,ed=slice_x(g,cols); loss=lossf(m(xd,ed),g['flow'].y); loss.backward(); opt.step()
        yv,pv=collect(m,cols); probs[f'{mode}_{seed}']=pv; mm=met(yv,pv); runs.append({'seed':seed,**mm}); print(mode,seed,'acc',round(mm['accuracy'],3),'macro',round(mm['macro_f1'],3),'f1',{c:round(mm['per_class'][c]['f1'],3) for c in CLASSES},flush=True)
    res[mode]={'runs':runs,'mean_accuracy':float(np.mean([r['accuracy'] for r in runs])),'mean_macro_f1':float(np.mean([r['macro_f1'] for r in runs]))}
    print('SUMMARY',mode,round(res[mode]['mean_accuracy'],3),round(res[mode]['mean_macro_f1'],3),flush=True)
np.savez_compressed(LAB/'feature_group_probs.npz',**probs)
(LAB/'feature_group_transfer.json').write_text(json.dumps({'classes':CLASSES,'result':res},ensure_ascii=False,indent=1),encoding='utf-8')
print('saved',flush=True)
