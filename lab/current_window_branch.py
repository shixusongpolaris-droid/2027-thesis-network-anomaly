# -*- coding: utf-8 -*-
"""Current-window branch experiment: burst/ratio features (current window + history ratios)
trained on target normal only, evaluated on c6/c7/c8/victim2/victim3.
"""
import json, sys, math
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; torch.set_num_threads(4)

def hist_for(g, keys):
    g=g.groupby(['w']+keys).size().reset_index(name='c').sort_values(keys+['w'])
    out=[]
    for _,sub in g.groupby(keys,sort=False):
        ws=sub['w'].to_numpy(); cs=sub['c'].to_numpy()
        for i,w in enumerate(ws):
            m=(ws<w)&(ws>=w-15); m60=(ws<w)&(ws>=w-60)
            d={k:sub.iloc[i][k] for k in keys}; d['w']=w; d['now']=int(cs[i]); d['p15']=int(cs[m].sum()); d['p60']=int(cs[m60].sum()); out.append(d)
    return pd.DataFrame(out)

def build(df):
    df=df.copy(); df['w']=pd.to_datetime(df['window_1min']).astype('datetime64[ns]').astype('int64')//60_000_000_000
    df['service']=df['dst_port'].astype('int64').astype(str)+'|'+df['protocol'].astype(str)
    ss=hist_for(df,['src_ip','service']).rename(columns={'now':'n_ss','p15':'p15_ss','p60':'p60_ss'})
    ds=hist_for(df,['dst_ip','service']).rename(columns={'now':'n_ds','p15':'p15_ds','p60':'p60_ds'})
    sd=hist_for(df,['src_ip','dst_ip']).rename(columns={'now':'n_sd','p15':'p15_sd','p60':'p60_sd'})
    sh=hist_for(df,['src_ip']).rename(columns={'now':'n_sh','p15':'p15_sh','p60':'p60_sh'})
    for x in [ss,ds,sd,sh]:
        x['w']=x['w'].astype('int64')
    df['w']=df['w'].astype('int64')
    df=df.merge(ss,on=['w','src_ip','service'],how='left').merge(ds,on=['w','dst_ip','service'],how='left').merge(sd,on=['w','src_ip','dst_ip'],how='left').merge(sh,on=['w','src_ip'],how='left')
    # current window aggregates
    wg=df.groupby('w').agg(win_flows=('y','size'),win_bytes=('Total Length of Fwd Packets','sum'),win_bytes_b=('Total Length of Bwd Packets','sum'),win_packets=('Total Fwd Packets','sum'),win_packets_b=('Total Backward Packets','sum'),usrc=('src_ip','nunique'),udst=('dst_ip','nunique'),usvc=('service','nunique'))
    wg['win_bytes']=wg['win_bytes']+wg['win_bytes_b']; wg['win_packets']=wg['win_packets']+wg['win_packets_b']
    wg['max_svc_share']=df.groupby(['w','service']).size().groupby('w').max()/wg['win_flows']; wg['max_src_share']=df.groupby(['w','src_ip']).size().groupby('w').max()/wg['win_flows']
    # total flow counts in previous 15 windows (campaign-level)
    tot=df.groupby('w').size().sort_index(); prev15=[]; prev60=[]; ws=tot.index.to_numpy(); cs=tot.to_numpy()
    for w in ws:
        prev15.append(int(cs[(ws<w)&(ws>=w-15)].sum())); prev60.append(int(cs[(ws<w)&(ws>=w-60)].sum()))
    wg['prev15_tot']=prev15; wg['prev60_tot']=prev60
    df=df.merge(wg,on='w',how='left')
    eps=1.0
    feats={
      'lwin_flows':np.log1p(df['win_flows']),'lwin_bytes':np.log1p(df['win_bytes']),'lwin_packets':np.log1p(df['win_packets']),
      'usrc':df['usrc'],'udst':df['udst'],'usvc':df['usvc'],'max_svc_share':df['max_svc_share'],'max_src_share':df['max_src_share'],
      'ln_ss':np.log1p(df['n_ss']),'ln_ds':np.log1p(df['n_ds']),'ln_sd':np.log1p(df['n_sd']),'ln_sh':np.log1p(df['n_sh']),
      'burst_ss':np.log1p(df['n_ss'])-np.log1p(df['p15_ss']/15+1),'burst_ds':np.log1p(df['n_ds'])-np.log1p(df['p15_ds']/15+1),
      'burst_sd':np.log1p(df['n_sd'])-np.log1p(df['p15_sd']/15+1),'burst_sh':np.log1p(df['n_sh'])-np.log1p(df['p15_sh']/15+1),
      'burst_tot':np.log1p(df['win_flows'])-np.log1p(df['prev15_tot']/15+1),
      'p15_ss_windows':np.log1p(df['p15_ss']/np.maximum(df['win_flows'],1)),
    }
    return pd.DataFrame(feats).astype(np.float32), df

def load(tag):
    d=pd.read_csv(LAB/f'{tag}_predictions.csv'); X,d2=build(d); yb=(d2['y'].to_numpy()!=0).astype(int); return X,yb,d2['y'].to_numpy(),d2['window_1min'].astype(str).str[11:16].to_numpy()

class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)

def run(tag, split='random'):
    X,y,y4,win=load(tag); ni=np.flatnonzero(y==0); rng=np.random.RandomState(12345); rng.shuffle(ni)
    if tag in ['new_machine2_normal','new_machine3_normal']:
        ws=sorted(pd.unique(win)); trainw=set(ws[:7]); mtr=np.isin(win,list(trainw)); mcal=~mtr; itr=np.flatnonzero(mtr); ical=np.flatnonzero(mcal)
    else:
        ntr=int(len(ni)*.7); itr=ni[:ntr]; ical=ni[ntr:]
    print('\n',tag,'features',X.shape,'train',len(itr),'cal',len(ical),flush=True)
    Xtr=X.iloc[itr].to_numpy(np.float32); ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); states=[]; scores=[]
    for seed in [42,2027,3407]:
        torch.manual_seed(seed); np.random.seed(seed); m=AE(X.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
        for ep in range(80):
            perm=torch.randperm(n)
            for i in range(0,n,bs):
                b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
        m.eval(); states.append({k:v.detach().cpu() for k,v in m.state_dict().items()})
    B=np.clip(ss.transform(X.to_numpy(np.float32)),-10,10).astype(np.float32); Bt=torch.tensor(B)
    for sd in states:
        m=AE(X.shape[1]); m.load_state_dict(sd); m.eval()
        with torch.no_grad(): scores.append(((m(Bt)-Bt)**2).mean(1).numpy())
    s=np.mean(scores,0); thr=float(np.quantile(s[ical],.99)); rows=[]
    for w in sorted(pd.unique(win)):
        m=win==w; atk=bool((y[m]==1).any()); sc=float(s[m].mean()); rows.append({'time':w,'n':int(m.sum()),'attack':atk,'score':round(sc,6),'alert':bool(sc>thr)})
    ya=np.array([r['attack'] for r in rows]); al=np.array([r['alert'] for r in rows]); tp=int((al&ya).sum()); fp=int((al&~ya).sum()); fn=int((~al&ya).sum()); tn=int((~al&~ya).sum())
    res={'tag':tag,'threshold':round(thr,6),'auroc_flow':float(roc_auc_score(y,s)),'ap_flow':float(average_precision_score(y,s)),'recall_flow':float((s[y==1]>thr).mean()),'window_tp':tp,'window_fp':fp,'window_fn':fn,'window_tn':tn,'windows':rows}
    for cls,nm in [(1,'Scan'),(2,'DoS'),(3,'Brute')]:
        m=y4==cls; res['recall_'+nm]=float((s[m]>thr).mean()) if m.sum() else None
    print(json.dumps(res,indent=1),flush=True); return res,states,ss,thr
def run_pair(name, ntag, atag):
    Xn,yn,y4n,wn=load(ntag); Xa,ya,y4a,wa=load(atag); ws=sorted(pd.unique(wn)); trw=set(ws[:7]); mtr=np.isin(wn,list(trw)); mcal=~mtr; itr=np.flatnonzero(mtr); ical=np.flatnonzero(mcal)
    Xtr=Xn.iloc[itr].to_numpy(np.float32); ss=StandardScaler().fit(Xtr); A=np.clip(ss.transform(Xtr),-10,10).astype(np.float32); At=torch.tensor(A); states=[]; scores=[]
    for seed in [42,2027,3407]:
        torch.manual_seed(seed); np.random.seed(seed); m=AE(Xn.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256; n=len(A)
        for ep in range(80):
            perm=torch.randperm(n)
            for i in range(0,n,bs):
                b=At[perm[i:i+bs]]; opt.zero_grad(); loss=lossf(m(b),b); loss.backward(); opt.step()
        m.eval(); states.append({k:v.detach().cpu() for k,v in m.state_dict().items()})
    Xall=np.vstack([Xn.to_numpy(np.float32),Xa.to_numpy(np.float32)]); B=np.clip(ss.transform(Xall),-10,10).astype(np.float32); Bt=torch.tensor(B)
    for sd in states:
        m=AE(Xn.shape[1]); m.load_state_dict(sd); m.eval()
        with torch.no_grad(): scores.append(((m(Bt)-Bt)**2).mean(1).numpy())
    s=np.mean(scores,0); sn=s[:len(Xn)]; sa=s[len(Xn):]; thr=float(np.quantile(sn[ical],.99)); rows=[]
    for w in sorted(pd.unique(wa)):
        m=wa==w; atk=bool((ya[m]==1).any()); sc=float(sa[m].mean()); rows.append({'time':w,'n':int(m.sum()),'attack':atk,'score':round(sc,6),'alert':bool(sc>thr)})
    ya_w=np.array([r['attack'] for r in rows]); al=np.array([r['alert'] for r in rows]); tp=int((al&ya_w).sum()); fp=int((al&~ya_w).sum()); fn=int((~al&ya_w).sum()); tn=int((~al&~ya_w).sum())
    ya_all=np.r_[np.zeros(len(Xn),int),ya]; s_all=np.r_[sn,sa]; y4_all=np.r_[y4n,y4a]
    res={'tag':name,'threshold':round(thr,6),'auroc_flow':float(roc_auc_score(ya_all,s_all)),'ap_flow':float(average_precision_score(ya_all,s_all)),'recall_flow':float((sa[ya==1]>thr).mean()),'window_tp':tp,'window_fp':fp,'window_fn':fn,'window_tn':tn,'windows':rows}
    for cls,nm in [(1,'Scan'),(2,'DoS'),(3,'Brute')]:
        m=y4a==cls; res['recall_'+nm]=float((sa[m]>thr).mean()) if m.sum() else None
    print(name,json.dumps(res,indent=1),flush=True); return res,states,ss,thr

if __name__=='__main__':
    allres={}
    for tag in ['lab_campaign6','lab_campaign7','lab_campaign8']:
        r,_,_,_=run(tag); allres[tag]=r
    for name,nt,at in [('new_machine2','new_machine_normal','new_machine_attack'),('new_machine3','new_machine3_normal','new_machine3_attack')]:
        r,_,_,_=run_pair(name,nt,at); allres[name]=r
    (LAB/'current_window_branch.json').write_text(json.dumps(allres,indent=1)); print('saved',flush=True)
