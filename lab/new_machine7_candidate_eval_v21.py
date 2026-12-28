# -*- coding: utf-8 -*-
"""Pre-registered candidate rule validation on victim4 (blind):
full AE (CICIDS normal + target normal 70/30); alert=(n>=40 & full_frac>=.05) or (n>2*max_normal_window_flows);
skip first window (warm-up). No tuning on victim4.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); Tmu=T0[tr_row].mean(0); Tsd=T0[tr_row].std(0); Tsd[Tsd<1e-6]=1; Tstd=np.clip((T0-Tmu)/Tsd,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); cs=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
def load(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); X=np.hstack([Xf,T]); y=(d['y'].to_numpy()!=0).astype(int); y4=d['y'].to_numpy(); w=d['window_1min'].astype(str).str[11:16].to_numpy(); return X,y,y4,w
Xn,yn,y4n,wn=load('new_machine7_normal'); Xa,ya,y4a,wa=load('new_machine7_attack')
nw=sorted(pd.unique(wn)); aw=sorted(pd.unique(wa)); tw=set(nw[:7]); mtr=np.isin(wn,list(tw)); mcal=~mtr; print('normal windows',nw,'attack windows',aw,'train',int(mtr.sum()),'cal',int(mcal.sum()),flush=True)
Xtr=np.vstack([cs,Xn[mtr]]); ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); states=[]; Bt=torch.tensor(np.clip(ss.transform(Xa),-10,10).astype(np.float32)); Bn=torch.tensor(np.clip(ss.transform(Xn),-10,10).astype(np.float32)); sa_list=[]; sn_list=[]
class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
for seed in [42,2027,3407]:
    torch.manual_seed(seed); np.random.seed(seed); m=AE(99); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
    for ep in range(80):
        perm=torch.randperm(n)
        for i in range(0,n,bs):
            b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): sa_list.append(((m(Bt)-Bt)**2).mean(1).numpy()); sn_list.append(((m(Bn)-Bn)**2).mean(1).numpy())
sa=np.mean(sa_list,0); sn=np.mean(sn_list,0); thr=float(np.quantile(sn[mcal],.99)); maxn=int(pd.Series(wn[mtr]).value_counts().max()); print('threshold',thr,'max normal window flows',maxn,'cal FPR',round(float((sn[mcal]>thr).mean()),4),flush=True)
rows=[]
for i,w in enumerate(aw):
    m=wa==w; n=int(m.sum()); atk=bool((ya[m]==1).any()); frac=float((sa[m]>thr).mean()); high=int(round(frac*n)); meanf=float(sa[m].mean()); alert=(n>=40 and frac>=0.05 and high>=6) or (n>2*maxn); rows.append({'i':i,'time':w,'n':n,'attack':atk,'mean':round(meanf,6),'full_frac':round(frac,4),'high_count':high,'alert':bool(alert),'warmup':i==0})
    print(rows[-1],flush=True)
evalrows=rows[1:]; yy=np.array([r['attack'] for r in evalrows]); aa=np.array([r['alert'] for r in evalrows]); tp=int((aa&yy).sum()); fp=int((aa&~yy).sum()); fn=int((~aa&yy).sum()); tn=int((~aa&~yy).sum())
res={'threshold':thr,'max_normal_window_flows':maxn,'rule':'(n>=40 and full_frac>=0.05 and high_count>=6) or (n>2*max_normal_window_flows); skip first window','warmup_skipped':rows[0],'windows':rows,'tp':tp,'fp':fp,'fn':fn,'tn':tn,'flow_recall_at_thr':float((sa[ya==1]>thr).mean())}
for cls,nm in [(1,'Scan'),(2,'DoS'),(3,'Brute')]:
    m=y4a==cls; res['recall_'+nm]=float((sa[m]>thr).mean()) if m.sum() else None
print('RESULT',json.dumps(res,indent=1),flush=True); (LAB/'new_machine7_validation.json').write_text(json.dumps(res,indent=1),encoding='utf-8'); print('saved',flush=True)
