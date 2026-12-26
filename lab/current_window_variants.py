# -*- coding: utf-8 -*-
"""Variants of current-window branch: current-only / burst / positive-burst."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0,str(Path(__file__).resolve().parent))
from current_window_branch import build, load, AE
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)
BASE=['lwin_flows','lwin_bytes','lwin_packets','usrc','udst','usvc','max_svc_share','max_src_share','ln_ss','ln_ds','ln_sd','ln_sh']
BURST=['burst_ss','burst_ds','burst_sd','burst_sh','burst_tot','p15_ss_windows']
SETS={'current_only':BASE,'current_burst':BASE+BURST,'current_burst_pos':BASE+BURST}
def load_all():
    ds={}
    for t in ['lab_campaign6','lab_campaign7','lab_campaign8']:
        X,y,y4,win=load(t); ds[t]=(X,y,y4,win,None)
    for name,nt,at in [('new_machine2','new_machine_normal','new_machine_attack'),('new_machine3','new_machine3_normal','new_machine3_attack')]:
        Xn,yn,y4n,wn=load(nt); Xa,ya,y4a,wa=load(at); ds[name]=(Xn,yn,y4n,wn,(Xa,ya,y4a,wa))
    return ds
def train_eval(Xtr,Xte,yte,y4te,win,thr_from,pos=False):
    if pos:
        for c in BURST:
            if c in Xtr.columns: Xtr[c]=Xtr[c].clip(lower=0); Xte[c]=Xte[c].clip(lower=0)
    ss=StandardScaler().fit(Xtr.to_numpy(np.float32)); A=np.clip(ss.transform(Xtr.to_numpy(np.float32)),-10,10).astype(np.float32); At=torch.tensor(A); states=[]; scores=[]
    for seed in [42,2027,3407]:
        torch.manual_seed(seed); np.random.seed(seed); m=AE(Xtr.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
        for ep in range(80):
            perm=torch.randperm(n)
            for i in range(0,n,bs):
                b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
        m.eval(); states.append({k:v.detach().cpu() for k,v in m.state_dict().items()})
    Bt=torch.tensor(np.clip(ss.transform(Xte.to_numpy(np.float32)),-10,10).astype(np.float32))
    for sd in states:
        m=AE(Xtr.shape[1]); m.load_state_dict(sd); m.eval()
        with torch.no_grad(): scores.append(((m(Bt)-Bt)**2).mean(1).numpy())
    return np.mean(scores,0),thr_from
def run_set(ds,cols,pos=False):
    out={}
    for name,(Xn,yn,y4n,wn,pair) in ds.items():
        if pair is None:
            ni=np.flatnonzero(yn==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]
            Xtr=Xn.iloc[itr][cols]; Xcal=Xn.iloc[ical][cols]
            # train on train; score attack flows all (including normal? eval windows)
            # use all flows; threshold from cal; need scores on all flows -> train function returns scores on Xte
            s, thr = train_eval(Xtr, Xn[cols], yn, y4n, wn, 123.0, pos=pos)
            thr=float(np.quantile(s[ical],.99)); ya=yn; y4a=y4n; wa=wn; sa=s
        else:
            Xa,ya,y4a,wa=pair; ws=sorted(pd.unique(wn)); trw=set(ws[:7]); mtr=np.isin(wn,list(trw)); mcal=~mtr; itr=np.flatnonzero(mtr); ical=np.flatnonzero(mcal)
            Xtr=Xn.iloc[itr][cols]; Xcal=Xn.iloc[ical][cols]
            Xall=pd.concat([Xn[cols],Xa[cols]],ignore_index=True)
            s, _ = train_eval(Xtr, Xall, np.r_[yn,ya], np.r_[y4n,y4a], np.r_[wn,wa], 123.0, pos=pos)
            sn=s[:len(Xn)]; sa=s[len(Xn):]; thr=float(np.quantile(sn[ical],.99))
        ws=sorted(pd.unique(wa)); rows=[]
        for w in ws:
            m=wa==w; atk=bool((ya[m]==1).any()); sc=float(sa[m].mean()); rows.append({'time':w,'n':int(m.sum()),'attack':atk,'score':round(sc,6),'alert':bool(sc>thr)})
        ya_w=np.array([r['attack'] for r in rows]); al=np.array([r['alert'] for r in rows]); tp=int((al&ya_w).sum()); fp=int((al&~ya_w).sum()); fn=int((~al&ya_w).sum()); tn=int((~al&~ya_w).sum())
        res={'threshold':round(thr,6),'tp':tp,'fp':fp,'fn':fn,'tn':tn,'recall_flow':float((sa[ya==1]>thr).mean()),'windows':rows}
        for cls,nm in [(1,'Scan'),(2,'DoS'),(3,'Brute')]:
            mm=y4a==cls; res['recall_'+nm]=float((sa[mm]>thr).mean()) if mm.sum() else None
        out[name]=res; print(name,cols[:1],{k:round(v,3) for k,v in res.items() if k in ['threshold','recall_flow','recall_Scan','recall_DoS','recall_Brute']},'TP/FP/FN/TN',tp,fp,fn,tn,'alerts',[(w['time'],w['score'],w['attack'],w['alert']) for w in rows],flush=True)
    return out
if __name__=='__main__':
    ds=load_all(); allres={}
    for sname,cols in SETS.items():
        print('\n########',sname,flush=True); allres[sname]=run_set(ds,cols,pos=(sname=='current_burst_pos'))
    (LAB/'current_window_variants.json').write_text(json.dumps(allres,indent=1)); print('saved',flush=True)
