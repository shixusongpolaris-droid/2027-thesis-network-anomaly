# -*- coding: utf-8 -*-
"""New-machine validation: train full+temporal AE on CICIDS normal + new-machine normal (7 windows),
calibrate on 3 held-out normal windows, then evaluate on frozen new-machine attack campaign.
Also computes CICIDS-only baseline.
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
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); Tmu=T0[tr_row].mean(0); Tsd=T0[tr_row].std(0); Tsd[Tsd<1e-6]=1; Tstd=np.clip((T0-Tmu)/Tsd,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); cs=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
def load(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); return np.hstack([Xf,T]),(d['y'].to_numpy()!=0).astype(int),d['y'].to_numpy(),d['window_1min'].astype(str).str[11:16].to_numpy()
Xn,yn,y4n,wn=load('new_machine3_normal'); Xa,ya,y4a,wa=load('new_machine3_attack')
nw=sorted(pd.unique(wn)); print('normal windows',nw,'flows',len(Xn),flush=True); print('attack windows',sorted(pd.unique(wa)),'flows',len(Xa),flush=True)
assert len(nw)>=10
trainw=set(nw[:7]); calw=set(nw[7:]); mtr=np.isin(wn,list(trainw)); mcal=np.isin(wn,list(calw)); print('train windows',sorted(trainw),'cal windows',sorted(calw),'train flows',int(mtr.sum()),'cal flows',int(mcal.sum()),flush=True)
class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
def train_branch(idx, mode, source_only=False):
    if mode=='full': cols=np.arange(99)
    else: cols=np.arange(76,99)
    Xtr=cs[:,cols] if source_only else np.vstack([cs[:,cols],Xn[mtr][:,cols]])
    if source_only: # calibrate threshold on target normal cal, still source-only models
        pass
    ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); scores=[]; states=[]
    for seed in [42,2027,3407]:
        torch.manual_seed(seed); np.random.seed(seed); m=AE(len(cols)); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
        for ep in range(80):
            perm=torch.randperm(n)
            for i in range(0,n,bs):
                b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
        m.eval(); states.append({k:v.detach().cpu() for k,v in m.state_dict().items()})
    # score all normal+attack
    Xall=np.vstack([Xn,Xa]); B=np.clip(ss.transform(Xall[:,cols]),-10,10).astype(np.float32); Bt=torch.tensor(B)
    for sd in states:
        m=AE(len(cols)); m.load_state_dict(sd); m.eval()
        with torch.no_grad(): scores.append(((m(Bt)-Bt)**2).mean(1).numpy())
    s=np.mean(scores,0); sn=s[:len(Xn)]; sa=s[len(Xn):]; thr=float(np.quantile(sn[mcal],.99))
    return {'thr':thr,'sn':sn,'sa':sa,'state':{'state_dicts':states,'mean':ss.mean_.astype(np.float32),'scale':ss.scale_.astype(np.float32),'thr':thr}}
res={}
for label,source_only in [('target_normal_adapt',False),('cicids_only_baseline',True)]:
    print('\n===',label,flush=True); R={}; wins=[]
    for mode in ['full','temporal']:
        R[mode]=train_branch(None,mode,source_only=source_only); print(mode,'threshold',R[mode]['thr'],'cal FPR',round(float((R[mode]['sn'][mcal]>R[mode]['thr']).mean()),4),flush=True)
    aw=sorted(pd.unique(wa)); rows=[]
    for w in aw:
        mask=wa==w; atk=bool((ya[mask]==1).any()); f=R['full']['sa'][mask].mean(); t=R['temporal']['sa'][mask].mean(); fa=bool(f>R['full']['thr']); ta=bool(t>R['temporal']['thr']); rows.append({'time':w,'n':int(mask.sum()),'attack':atk,'full_mean':round(float(f),6),'temp_mean':round(float(t),6),'full_alert':fa,'temp_alert':ta,'or_alert':fa or ta}); print(rows[-1],flush=True)
    ya_w=np.array([r['attack'] for r in rows]); fa=np.array([r['full_alert'] for r in rows]); ta=np.array([r['temp_alert'] for r in rows]); oa=np.array([r['or_alert'] for r in rows])
    def cnt(a): return {'tp':int((a&ya_w).sum()),'fp':int((a&~ya_w).sum()),'fn':int((~a&ya_w).sum()),'tn':int((~a&~ya_w).sum())}
    flow_or=(R['full']['sa']>R['full']['thr'])|(R['temporal']['sa']>R['temporal']['thr'])
    node_or=(R['full']['sn']>R['full']['thr'])|(R['temporal']['sn']>R['temporal']['thr'])
    flow_or_attack=flow_or
    per={}
    for cls,name in [(1,'Scan'),(2,'DoS'),(3,'Brute')]:
        m=y4a==cls; per[name]={'n':int(m.sum()),'flow_recall_or':round(float(flow_or_attack[m].mean()),4) if m.sum() else None}
    res[label]={'windows':rows,'window_counts':{'full':cnt(fa),'temporal':cnt(ta),'OR':cnt(oa)},'flow_or_recall':round(float(flow_or_attack[ya==1].mean()),4),'flow_or_fpr_cal':round(float(node_or[mcal].mean()),4),'per_class':per,'thresholds':{'full':R['full']['thr'],'temporal':R['temporal']['thr']}}
    print(label,'window counts',res[label]['window_counts'],'flow OR recall',res[label]['flow_or_recall'],'flow OR FPR cal',res[label]['flow_or_fpr_cal'],flush=True); print('per class',per,flush=True)
(LAB/'new_machine3_validation.json').write_text(json.dumps(res,indent=1),encoding='utf-8'); print('saved',flush=True)
