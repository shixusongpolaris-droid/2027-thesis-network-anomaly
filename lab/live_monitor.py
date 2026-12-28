# -*- coding: utf-8 -*-
"""Real-time monitor for campaign9 (host side):
poll rotating pcap files from victim VM, compute same 99 features causally, score with saved AE,
push window state to the VM Tk live dashboard.
"""
import argparse, json, math, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from _lab_flow_columns import MODEL_FEATURES, MAP
from _paths import EXPERIMENTS
LAB=Path(EXPERIMENTS)/'vm_lab'; VICTIM,ATTACKER,NORMAL=os.environ.get('VICTIM_IP','192.168.64.2'),'192.168.64.3',os.environ.get('NORMAL_IP','192.168.64.4')
SSH=['ssh','-o','StrictHostKeyChecking=no','-o','UserKnownHostsFile=/dev/null','-o','ConnectTimeout=10']
torch.set_num_threads(4)
sc=np.load(Path(EXPERIMENTS)/'window_graphs_6class'/'scaler_6class.npz'); F_MU,F_SD=sc['flow_mu'],sc['flow_sd']; CONST=np.abs(F_MU[0])<1e-12
tf=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'temporal_features.pkl'); TCOLS=[c for c in tf.columns if c!='window']; T0=tf[TCOLS].to_numpy(np.float32,copy=True); log_cols=[i for i,c in enumerate(TCOLS) if any(x in c for x in ['count','windows','extra_sum','streak'])]; T0[:,log_cols]=np.log1p(np.maximum(T0[:,log_cols],0))
orig=torch.load(Path(EXPERIMENTS)/'window_graphs_6class'/'six_window_graphs.pt',weights_only=False); sp=pd.read_csv(Path(EXPERIMENTS)/'window_graphs_6class'/'window_split_6class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min); sm={str(r.window_1min):r.split for r in sp.itertuples()}; train_mask=np.concatenate([np.full(int(g['flow'].num_nodes),sm[str(g.window)]=='train') for g in orig]); TMU=T0[train_mask].mean(0); TSD=T0[train_mask].std(0); TSD[TSD<1e-6]=1

def group_ids(df, keys):
    changed=df[keys].ne(df[keys].shift()).any(axis=1).to_numpy(); return np.flatnonzero(changed), np.r_[np.flatnonzero(changed)[1:],len(df)]

def history_features(df, keys, prefix, extra_sum_col=None, with_cv=False):
    df=df.sort_values(keys+['window_1min']).reset_index(drop=True); n=len(df); t=(df['window_1min'].astype('datetime64[ns]').astype('int64')//60_000_000_000).to_numpy(); cnt=df['n'].to_numpy(dtype=np.float32); extra=df[extra_sum_col].to_numpy(dtype=np.float32) if extra_sum_col else None
    starts,ends=group_ids(df,keys); out={f'{prefix}_prev15_count':np.zeros(n,np.float32),f'{prefix}_prev15_windows':np.zeros(n,np.float32),f'{prefix}_prev60_count':np.zeros(n,np.float32),f'{prefix}_prev60_windows':np.zeros(n,np.float32),f'{prefix}_last_gap':np.full(n,61.0,np.float32),f'{prefix}_streak':np.zeros(n,np.float32)}
    if extra is not None: out[f'{prefix}_prev15_extra_sum']=np.zeros(n,np.float32)
    if with_cv: out[f'{prefix}_gap_cv']=np.zeros(n,np.float32)
    for a,b in zip(starts,ends):
        tt=t[a:b]; cc=cnt[a:b]; pref=np.r_[0.0,np.cumsum(cc,dtype=np.float64)]; ex_pref=np.r_[0.0,np.cumsum(extra[a:b],dtype=np.float64)] if extra is not None else None; l15=l60=0; streak_run=0
        for i in range(b-a):
            ti=tt[i]
            while l15<i and ti-tt[l15]>15: l15+=1
            while l60<i and ti-tt[l60]>60: l60+=1
            gi=a+i; out[f'{prefix}_prev15_count'][gi]=pref[i]-pref[l15]; out[f'{prefix}_prev15_windows'][gi]=i-l15; out[f'{prefix}_prev60_count'][gi]=pref[i]-pref[l60]; out[f'{prefix}_prev60_windows'][gi]=i-l60
            if ex_pref is not None: out[f'{prefix}_prev15_extra_sum'][gi]=ex_pref[i]-ex_pref[l15]
            if i>0:
                gap=int(tt[i]-tt[i-1]); out[f'{prefix}_last_gap'][gi]=min(gap,61); streak_run=streak_run+1 if gap==1 else 0
            out[f'{prefix}_streak'][gi]=streak_run
            if with_cv and i>=2:
                gaps=np.diff(tt[max(0,i-5):i+1]).astype(np.float32); mean=float(gaps.mean())
                if mean>0: out[f'{prefix}_gap_cv'][gi]=float(gaps.std()/mean)
    df=df.copy()
    for k,v in out.items(): df[k]=v
    return df[['window_1min']+keys+list(out)]

class AE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,d))
    def forward(self,x): return self.net(x)
def load_model(path):
    st=torch.load(path,map_location='cpu',weights_only=False); models=[]
    for sd in st['state_dicts']:
        m=AE(99); m.load_state_dict(sd); m.eval(); models.append(m)
    return models,st['scaler_mean'],st['scaler_scale'],float(st['threshold']),int(st.get('max_normal_window_flows',0))

def score_flows(X,models,mean,scale):
    if len(X)==0: return np.zeros(0,np.float32)
    A=np.clip((X.astype(np.float32)-mean)/scale,-10,10).astype(np.float32); At=torch.tensor(A); ss=[]
    with torch.no_grad():
        for m in models: ss.append(((m(At)-At)**2).mean(1).numpy())
    return np.mean(ss,0).astype(np.float32)

def process_window(pcap, win_ts, hist, models, mean, scale, thr, maxn, out_csv):
    """Return (hist_new, window_result). win_ts is pandas Timestamp (minute floor)."""
    rawpath=Path(str(out_csv)); rawpath.parent.mkdir(parents=True,exist_ok=True)
    cmd=[str(REPO/'.venv-lab/bin/cicflowmeter'),'-f',str(pcap),'-c',str(rawpath)]
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=300)
    if r.returncode!=0 or not rawpath.exists() or rawpath.stat().st_size==0: print('cicflowmeter failed/empty',r.returncode,r.stdout[-500:],r.stderr[-500:],flush=True); raw=pd.DataFrame()
    else:
        try: raw=pd.read_csv(rawpath)
        except Exception: raw=pd.DataFrame()
    if len(raw)==0:
        return hist, {'flows':0,'score':0.0,'max_score':0.0,'frac_above_flow_threshold':0.0,'alert':False}
    flow=raw[list(MAP.keys())].rename(columns=MAP)[MODEL_FEATURES].copy(); meta=raw[['src_ip','dst_ip','src_port','dst_port','protocol','timestamp']].copy(); meta['window_1min']=win_ts
    df=pd.concat([meta,flow],axis=1); df=df[df.src_ip.isin([VICTIM,ATTACKER,NORMAL]) & df.dst_ip.isin([VICTIM,ATTACKER,NORMAL]) & ((df.src_ip==VICTIM)|(df.dst_ip==VICTIM))].copy()
    X=df[MODEL_FEATURES].to_numpy(np.float32,copy=True); X[~np.isfinite(X)]=0; df[MODEL_FEATURES]=X
    if len(df)==0: return hist, {'flows':0,'score':0.0,'max_score':0.0,'frac_above_flow_threshold':0.0,'alert':False}
    # causal temporal features over previous + current windows
    allf=pd.concat([hist,df],ignore_index=True) if len(hist) else df.copy()
    f=allf.copy(); f['Source IP']=f['src_ip']; f['Destination IP']=f['dst_ip']; f['service']=f['dst_port'].astype('int64').astype(str)+'|'+f['protocol'].astype(str)
    ss=f.groupby(['window_1min','Source IP','service'],observed=True).size().rename('n').reset_index()
    ds=f.groupby(['window_1min','Destination IP','service'],observed=True).agg(n=('Source IP','size'),src_unique=('Source IP','nunique')).reset_index()
    sdg=f.groupby(['window_1min','Source IP','Destination IP'],observed=True).size().rename('n').reset_index()
    sh=f.groupby(['window_1min','Source IP'],observed=True).size().rename('n').reset_index()
    ssf=history_features(ss,['Source IP','service'],'ss',with_cv=True); dsf=history_features(ds,['Destination IP','service'],'ds',extra_sum_col='src_unique',with_cv=True); sdf=history_features(sdg,['Source IP','Destination IP'],'sd'); shf=history_features(sh,['Source IP'],'sh')[['Source IP','window_1min','sh_prev15_windows','sh_prev60_windows']]
    fl=f.merge(ssf,on=['window_1min','Source IP','service'],how='left').merge(dsf,on=['window_1min','Destination IP','service'],how='left').merge(sdf,on=['window_1min','Source IP','Destination IP'],how='left').merge(shf,on=['window_1min','Source IP'],how='left')
    T=fl[TCOLS].to_numpy(np.float32,copy=True); T[:,log_cols]=np.log1p(np.maximum(T[:,log_cols],0)); T=np.clip((T-TMU)/TSD,-20,20).astype(np.float32)
    cur=fl['window_1min'].eq(win_ts).to_numpy(); Xf=np.clip((df[MODEL_FEATURES].to_numpy(np.float32)-F_MU)/F_SD,-20,20) if False else None
    # df row order equals allf tail rows; compute standardized flow part in same order as fl current rows
    Xraw=fl.loc[cur, MODEL_FEATURES].to_numpy(np.float32).copy(); Xraw[:,CONST]=0; Xf=np.clip((Xraw-F_MU)/F_SD,-20,20); Tc=T[cur]; X99=np.hstack([Xf,Tc])
    s=score_flows(X99,models,mean,scale); mean_s=float(s.mean()); n=len(s); frac=float((s>thr).mean()); high=int(round(frac*n)); alert=bool((n>=40 and frac>=0.05 and high>=4) or (n>2*maxn))
    return allf, {'flows':int(n),'score':round(mean_s,6),'max_score':round(float(s.max()),6),'full_frac':round(frac,4),'high_count':high,'frac_above_flow_threshold':round(frac,4),'alert':alert,'flow_scores':s}

def ssh(remote, timeout=30, input_bytes=None):
    return subprocess.run(SSH+['debian@'+VICTIM,remote],capture_output=True,text=True,timeout=timeout,input=input_bytes.decode() if input_bytes is not None else None)

def push_state(path, payload):
    txt=json.dumps(payload,ensure_ascii=False); r=ssh('cat > '+path,timeout=30,input_bytes=txt.encode()); return r

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--schedule',default=str(LAB/'live_campaign9_schedule.json')); ap.add_argument('--tag',default='live_campaign9'); ap.add_argument('--model',default=str(LAB/'live_ae_state.pt')); args=ap.parse_args()
    sch=json.loads(Path(args.schedule).read_text()); t0=sch['t0']; total=int(sch.get('windows',5)); segs=sch['segments']
    models,mean,scale,thr,maxn=load_model(args.model); hist=pd.DataFrame(); results=[]; capdir=Path(LAB/args.tag); capdir.mkdir(parents=True,exist_ok=True); warmup=int(sch.get('warmup',1)); display_total=total-warmup
    state={'mode':'live','campaign':args.tag,'title':'VM 实验床 · 实时异常监测','model':'Autoencoder 99维（76 flow + 23 temporal）','training':'CICIDS2017 Normal 30,000 + target Normal 7 windows','calibration':'target Normal 4 windows；flow 阈值=99% 分位','target_attack_used':False,'flow_threshold':round(thr,6),'max_normal_window_flows':maxn,'window_score':'mean(flow anomaly score)','window_alert_rule':'(n>=40 and full_frac>=0.05 and high_count>=4) or (n>2*max_normal_window_flows); skip warm-up','total_windows':display_total,'warmup_windows':warmup,'live':True,'t0':datetime.fromtimestamp(t0).isoformat(),'windows':[]}
    push_state('/home/debian/vm_dashboard/live_state.json',state)
    for i in range(total):
        ws=t0+i*60; wtime=datetime.fromtimestamp(ws); target=ws+60+3; d=target-time.time()
        if d>0: time.sleep(d)
        # wait for file i to appear
        files=[]
        for attempt in range(15):
            r=ssh('ls -1 /tmp/live_cap/*.pcap 2>/dev/null | sort | sed -n "%dp"'%(i+1),timeout=15); files=[x.strip() for x in r.stdout.splitlines() if x.strip()]
            if files: break
            time.sleep(2)
        if not files:
            print('missing pcap for window',i,flush=True); results.append({'i':i,'error':'missing pcap'}); continue
        local=capdir/f'win_{i}.pcap'; r=subprocess.run(['scp','-q','-o','StrictHostKeyChecking=no','-o','UserKnownHostsFile=/dev/null','debian@'+VICTIM+':'+files[0],str(local)],capture_output=True,text=True,timeout=120)
        if r.returncode!=0: print('scp fail',r.stderr[-300:],flush=True); results.append({'i':i,'error':'scp'}); continue
        win_ts=pd.Timestamp(wtime).floor('min'); hist,res=process_window(local,win_ts,hist,models,mean,scale,thr,maxn,capdir/f'win_{i}_flows.csv')
        # optional plan/audit label (not used by detector)
        plan='Normal'
        for s in segs:
            if s['start']<=ws<s['end'] and s.get('kind'): plan=s['label']
        row={'time':wtime.strftime('%H:%M'),'flows':res['flows'],'score':res['score'],'max_score':res.get('max_score',0),'frac_above_flow_threshold':res.get('frac_above_flow_threshold',0),'full_frac':res.get('full_frac',0),'high_count':res.get('high_count',0),'alert':res['alert'],'plan_label':plan,'i':i-warmup,'warmup':bool(i<warmup)}
        results.append(row)
        if i < warmup:
            print('WARMUP',i,wtime.strftime('%H:%M'),row,flush=True); continue
        state['windows'].append(row); state['updated_at']=datetime.now().isoformat(); push_state('/home/debian/vm_dashboard/live_state.json',state)
        print('WINDOW',i,wtime.strftime('%H:%M'),{k:v for k,v in row.items() if k!='flow_scores'},flush=True)
    (LAB/(args.tag+'_result.json')).write_text(json.dumps({'t0':t0,'windows':results,'threshold':thr},indent=1),encoding='utf-8'); print('DONE',LAB/(args.tag+'_result.json'),flush=True)

if __name__=='__main__': main()
