# -*- coding: utf-8 -*-
"""Evaluate current-window branch + full branch top-k/fraction aggregation (no temporal history branch)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0,str(Path(__file__).resolve().parent))
from current_window_branch import build, AE
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; tr=[g for g in orig if sm[str(g.window)]=='train']; tr_row=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); Tmu=T0[tr_row].mean(0); Tsd=T0[tr_row].std(0); Tsd[Tsd<1e-6]=1; Tstd=np.clip((T0-Tmu)/Tsd,-20,20).astype(np.float32); Xc=np.hstack([np.concatenate([g['flow'].x.numpy() for g in tr]),Tstd[tr_row]]); yc=np.concatenate([g['flow'].y.numpy() for g in tr]); cn=Xc[yc==0]; rng=np.random.RandomState(42); cs=cn[rng.choice(len(cn),min(30000,len(cn)),replace=False)]
BASE=['lwin_flows','lwin_bytes','lwin_packets','usrc','udst','usvc','max_svc_share','max_src_share','ln_ss','ln_ds','ln_sd','ln_sh']
def load_full(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); Xr=d[MODEL_FEATURES].to_numpy(np.float32).copy(); Xr[:,CONST]=0; Xf=np.clip((Xr-F_MU)/F_SD,-20,20); T=d[TCOLS].to_numpy(np.float32); return np.hstack([Xf,T]),(d['y'].to_numpy()!=0).astype(int),d['y'].to_numpy(),d['window_1min'].astype(str).str[11:16].to_numpy()
def load_cur(tag):
 d=pd.read_csv(LAB/f'{tag}_predictions.csv'); X,d2=build(d); return X[BASE],(d2['y'].to_numpy()!=0).astype(int),d2['y'].to_numpy(),d2['window_1min'].astype(str).str[11:16].to_numpy()
def train_scores(Xtr,Xte,seed):
    ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); B=np.clip(ss.transform(Xte),-10,10).astype(np.float32); Bt=torch.tensor(B); torch.manual_seed(seed); np.random.seed(seed); m=AE(Xtr.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
    for ep in range(80):
        perm=torch.randperm(n)
        for i in range(0,n,bs):
            b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): return ((m(Bt)-Bt)**2).mean(1).numpy()
def score_full(Xtr,Xte):
 return np.mean([train_scores(Xtr,Xte,s) for s in [42,2027,3407]],0)
def score_cur(Xtr,Xte):
 return np.mean([train_scores(Xtr,Xte,s) for s in [42,2027,3407]],0)
def run_one(name, ntag, atag):
 Xn,yn,y4n,wn=load_full(ntag); Xa,ya,y4a,wa=load_full(atag); Cn,_,_,_=load_cur(ntag); Ca,_,_,_=load_cur(atag)
 if name.startswith('new_machine'):
  ws=sorted(pd.unique(wn)); trw=set(ws[:7]); mtr=np.isin(wn,list(trw)); mcal=~mtr; itr=np.flatnonzero(mtr); ical=np.flatnonzero(mcal)
 else:
  ni=np.flatnonzero(yn==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]
 # full branch train with CICIDS + target normal train
 Xfull_tr=np.vstack([cs,Xn[itr]]); sfa=score_full(Xfull_tr,Xa); sfn=score_full(Xfull_tr,Xn); fcal=sfn[ical]; thrf=float(np.quantile(fcal,.99))
 # current branch target normal only
 ctr=Cn.iloc[itr].to_numpy(np.float32); cte=np.vstack([Cn.to_numpy(np.float32),Ca.to_numpy(np.float32)]); sc_all=score_cur(ctr,cte); scn=sc_all[:len(Cn)]; sca=sc_all[len(Cn):]; thr_c=float(np.quantile(scn[ical],.99))
 rows=[]
 for w in sorted(pd.unique(wa)):
  m=wa==w; atk=bool((ya[m]==1).any()); s=sfa[m]; cf=sca[m]; meanf=float(s.mean()); frac=float((s>thrf).mean()); top5=float(np.sort(s)[-min(5,len(s)):].mean()); maxf=float(s.max()); mc=float(cf.mean());
  rows.append({'time':w,'n':int(m.sum()),'attack':atk,'full_mean':round(meanf,6),'full_frac':round(frac,3),'full_top5':round(top5,6),'full_max':round(maxf,6),'cur_mean':round(mc,6),'full_alert':bool(meanf>thrf),'cur_alert':bool(mc>thr_c),'frac_alert':bool(frac>=0.05)})
 print('\n==',name,'thr_full',round(thrf,6),'thr_cur',round(thr_c,6),flush=True)
 for r in rows: print(r,flush=True)
 for key in ['full_alert','cur_alert','frac_alert']:
  a=np.array([r[key] for r in rows]); yy=np.array([r['attack'] for r in rows]); print(key,'TP',int((a&yy).sum()),'FP',int((a&~yy).sum()),'FN',int((~a&yy).sum()),'TN',int((~a&~yy).sum()),flush=True)
 return {'rows':rows,'thr_full':thrf,'thr_cur':thr_c}
if __name__=='__main__':
 res={}
 for name,nt,at in [('c6','lab_campaign6','lab_campaign6'),('c7','lab_campaign7','lab_campaign7'),('c8','lab_campaign8','lab_campaign8'),('new_machine2','new_machine_normal','new_machine_attack'),('new_machine3','new_machine3_normal','new_machine3_attack')]:
  res[name]=run_one(name,nt,at)
 (LAB/'current_plus_full_topk.json').write_text(json.dumps(res,indent=1)); print('saved',flush=True)
