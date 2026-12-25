# -*- coding: utf-8 -*-
"""Causal 23-feature temporal persistence set for CTU-13 pilot (within scenario)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from _paths import EXPERIMENTS
W=Path(EXPERIMENTS)/"CTU13_pilot"
df=pd.read_parquet(W/"selected_flows.parquet",columns=["StartTime","minute","scenario","SrcAddr","DstAddr","Dport","Proto"])
df["minute"]=df.minute.astype(str); df["scenario"]=df.scenario.astype(str)
df=df.sort_values(["scenario","StartTime"],kind="mergesort").reset_index(drop=True)
df["Dport"]=pd.to_numeric(df["Dport"],errors="coerce").fillna(-1).astype("int64")
df["service"]=df["Dport"].astype(str)+"|"+df["Proto"].astype(str).str.strip()
keys=df[["scenario","minute","SrcAddr","DstAddr","service"]].copy(); keys.columns=["scenario","window_1min","Source IP","Destination IP","service"]; keys["row_id"]=np.arange(len(keys))
print("flows",len(keys), "windows",keys.window_1min.nunique(),flush=True)
MIN=60_000_000_000

def group_ends(d,key_cols):
    changed=d[key_cols].ne(d[key_cols].shift()).any(axis=1).to_numpy(); starts=np.flatnonzero(changed); ends=np.r_[starts[1:],len(d)]; return starts,ends

def hist(d,key_cols,prefix,extra_sum_col=None,with_cv=False):
    d=d.sort_values(key_cols+["window_1min"]).reset_index(drop=True); n=len(d)
    t=(pd.to_datetime(d["window_1min"],format="%Y/%m/%d %H:%M").astype("datetime64[ns]").astype("int64")//MIN).to_numpy()
    cnt=d["n"].to_numpy(np.float32); extra=d[extra_sum_col].to_numpy(np.float32) if extra_sum_col else None
    starts,ends=group_ends(d,key_cols)
    out={f"{prefix}_prev15_count":np.zeros(n,np.float32),f"{prefix}_prev15_windows":np.zeros(n,np.float32),f"{prefix}_prev60_count":np.zeros(n,np.float32),f"{prefix}_prev60_windows":np.zeros(n,np.float32),f"{prefix}_last_gap":np.full(n,61.0,np.float32),f"{prefix}_streak":np.zeros(n,np.float32)}
    if extra is not None: out[f"{prefix}_prev15_extra_sum"]=np.zeros(n,np.float32)
    if with_cv: out[f"{prefix}_gap_cv"]=np.zeros(n,np.float32)
    for a,b in zip(starts,ends):
        tt=t[a:b]; cc=cnt[a:b]; pref=np.r_[0.0,np.cumsum(cc,dtype=np.float64)]; exp=np.r_[0.0,np.cumsum(extra[a:b],dtype=np.float64)] if extra is not None else None
        l15=l60=0; streak_run=0
        for i in range(b-a):
            ti=tt[i]
            while l15<i and ti-tt[l15]>15: l15+=1
            while l60<i and ti-tt[l60]>60: l60+=1
            gi=a+i
            out[f"{prefix}_prev15_count"][gi]=pref[i]-pref[l15]; out[f"{prefix}_prev15_windows"][gi]=i-l15
            out[f"{prefix}_prev60_count"][gi]=pref[i]-pref[l60]; out[f"{prefix}_prev60_windows"][gi]=i-l60
            if exp is not None: out[f"{prefix}_prev15_extra_sum"][gi]=exp[i]-exp[l15]
            if i>0:
                gap=int(tt[i]-tt[i-1]); out[f"{prefix}_last_gap"][gi]=min(gap,61); streak_run=streak_run+1 if gap==1 else 0
            out[f"{prefix}_streak"][gi]=streak_run
            if with_cv and i>=2:
                gaps=np.diff(tt[max(0,i-5):i+1]).astype(np.float32); mean=float(gaps.mean())
                if mean>0: out[f"{prefix}_gap_cv"][gi]=float(gaps.std()/mean)
    for k,v in out.items(): d[k]=v
    return d[["scenario","window_1min"]+[c for c in key_cols if c not in ["scenario","window_1min"]]+list(out)]

ss=keys.groupby(["scenario","window_1min","Source IP","service"],observed=True).size().rename("n").reset_index()
ds=keys.groupby(["scenario","window_1min","Destination IP","service"],observed=True).agg(n=("Source IP","size"),src_unique=("Source IP","nunique")).reset_index()
sd=keys.groupby(["scenario","window_1min","Source IP","Destination IP"],observed=True).size().rename("n").reset_index()
sh=keys.groupby(["scenario","window_1min","Source IP"],observed=True).size().rename("n").reset_index()
print("groups",len(ss),len(ds),len(sd),len(sh),flush=True)
ssf=hist(ss,["scenario","Source IP","service"],"ss",with_cv=True)
dsf=hist(ds,["scenario","Destination IP","service"],"ds",extra_sum_col="src_unique",with_cv=True)
sdf=hist(sd,["scenario","Source IP","Destination IP"],"sd")
shf=hist(sh,["scenario","Source IP"],"sh")[["scenario","window_1min","Source IP","sh_prev15_windows","sh_prev60_windows"]]
feat=keys.copy()
for h,ks in [(ssf,["scenario","window_1min","Source IP","service"]),(dsf,["scenario","window_1min","Destination IP","service"]),(sdf,["scenario","window_1min","Source IP","Destination IP"]),(shf,["scenario","window_1min","Source IP"])]:
    feat=feat.merge(h,on=ks,how="left")
fcols=[c for c in feat.columns if c not in ["row_id","scenario","window_1min","Source IP","Destination IP","service"]]
assert not feat[fcols].isna().any().any(), feat[fcols].isna().sum().sort_values(ascending=False).head()
feat=feat.sort_values("row_id").reset_index(drop=True)
out=feat[fcols].copy(); out["window"]=keys.window_1min.astype(str); out["scenario"]=keys.scenario.astype(str)
# verify order against graph tensors? graph flow nodes are built from same selected flow order; window only needed
graphs=torch.load(W/"window_graphs.pt",weights_only=False)
wseq=np.concatenate([[g.window]*int(g["flow"].num_nodes) for g in graphs]); sseq=np.concatenate([[g.scenario]*int(g["flow"].num_nodes) for g in graphs])
assert (out["window"].to_numpy()==wseq).all() and (out["scenario"].to_numpy()==sseq).all()
out.to_pickle(W/"temporal_features.pkl")
with open(W/"temporal_summary.json","w") as f: json.dump({"rows":len(out),"features":fcols,"note":"history within scenario only"},f,indent=1)
print("saved",len(fcols),flush=True)
