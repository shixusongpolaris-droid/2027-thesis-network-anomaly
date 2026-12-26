# -*- coding: utf-8 -*-
"""Option 3: add a small fraction of target attack labels to c6 normal-only training.
Flow-level binary classifier; test on held-out attack flows; normal calibration 30%.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']
d=pd.read_csv(LAB/'lab_campaign6_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); X=np.hstack([Xf,T]); y=(d['y'].to_numpy()!=0).astype(int); y4=d['y'].to_numpy()
ni=np.flatnonzero(y==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]; ai=np.flatnonzero(y==1); rng2=np.random.RandomState(7); rng2.shuffle(ai)
class MLP(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x): return self.net(x).squeeze(1)
res={}
for frac in [0.01,0.05,0.10,0.25]:
    nlab=int(round(len(ai)*frac)); lab=ai[:nlab]; test=ai[nlab:]; print('\nfrac',frac,'labeled',len(lab),'test',len(test),flush=True)
    # stratified display
    tr_idx=np.r_[itr,lab]; ytr=np.r_[np.zeros(len(itr),int),np.ones(len(lab),int)]; Xtr=X[tr_idx]; w=torch.tensor([len(ytr)/(2*max((ytr==0).sum(),1)),len(ytr)/(2*max((ytr==1).sum(),1))],dtype=torch.float32)
    runs=[]
    for seed in [42,2027,3407]:
        ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); B=np.clip(ss.transform(X),-10,10).astype(np.float32); torch.manual_seed(seed); np.random.seed(seed); m=MLP(99); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.BCEWithLogitsLoss(pos_weight=w[1]/w[0]); At=torch.tensor(A); yt=torch.tensor(ytr,dtype=torch.float32); bs=128; n=len(A)
        for ep in range(80):
            perm=torch.randperm(n)
            for i in range(0,n,bs):
                b=perm[i:i+bs]; opt.zero_grad(); loss=lossf(m(At[b]),yt[b]); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): p=torch.sigmoid(m(torch.tensor(B))).numpy()
        thr=float(np.quantile(p[ical],.99)); pred=p>thr
        yev=np.r_[np.ones(len(test),int),np.zeros(len(ical),int)]; pev=np.r_[p[test],p[ical]]
        runs.append({'auroc':float(roc_auc_score(yev,pev)),'ap':float(average_precision_score(yev,pev)),'recall':float(pred[test].mean()),'fpr':float(pred[ical].mean()),'recall_Scan':float(pred[test][y4[test]==1].mean()) if (y4[test]==1).any() else None,'recall_DoS':float(pred[test][y4[test]==2].mean()) if (y4[test]==2).any() else None,'recall_Brute':float(pred[test][y4[test]==3].mean()) if (y4[test]==3).any() else None,'p':p})
    agg={k:float(np.mean([r[k] for r in runs])) for k in ['auroc','ap','recall','fpr','recall_Scan','recall_DoS','recall_Brute'] if runs[0].get(k) is not None}
    res[str(frac)]={'labeled':nlab,'test_attack':int(len(test)),**agg}; print(frac,{k:round(v,4) for k,v in agg.items()},flush=True)
(LAB/'anomaly_fewshot_semisup.json').write_text(json.dumps(res,indent=1),encoding='utf-8'); print('saved',flush=True)
