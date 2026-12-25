# -*- coding: utf-8 -*-
"""Build CTU-13 cross-family pilot features and flow-host-service graphs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from _paths import EXPERIMENTS

W = Path(EXPERIMENTS) / "CTU13_pilot"; OUT = W / "graphs"; OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(W / "selected_flows.parquet")
w = pd.read_csv(W / "window_split.csv", usecols=["scenario","minute","split","family"]); w["minute"]=w.minute.astype(str); w["scenario"]=w.scenario.astype(str)
df["minute"]=df.minute.astype(str); df["scenario"]=df.scenario.astype(str)
# attach split/family by (scenario, minute)
key2 = {(r.scenario, r.minute): (r.split, r.family) for r in w.itertuples()}
df["split"] = [key2[(s,m)][0] for s,m in zip(df.scenario,df.minute)]
df["family"] = [key2[(s,m)][1] for s,m in zip(df.scenario,df.minute)]
df = df.sort_values(["scenario","StartTime"], kind="mergesort").reset_index(drop=True)
print("rows",len(df), df.split.value_counts().to_dict(), flush=True)

# ---- feature engineering ----
Dur = df["Dur"].to_numpy(np.float64); pk = df["TotPkts"].to_numpy(np.float64); by = df["TotBytes"].to_numpy(np.float64); sb = df["SrcBytes"].to_numpy(np.float64)
bwd = np.maximum(by - sb, 0.0); durp = np.maximum(Dur, 0.0) + 1e-6
num = pd.DataFrame({
    "dur": np.log1p(durp), "totpkts": np.log1p(np.maximum(pk,0)), "totbytes": np.log1p(np.maximum(by,0)),
    "srcbytes": np.log1p(np.maximum(sb,0)), "bwdbytes": np.log1p(bwd),
    "pps": np.log1p(np.maximum(pk,0)/durp), "bps": np.log1p(np.maximum(by,0)/durp),
    "src_bps": np.log1p(np.maximum(sb,0)/durp), "bwd_bps": np.log1p(bwd/durp),
    "avg_pkt_bytes": np.log1p(np.maximum(by,0)/(np.maximum(pk,0)+1e-6)),
    "src_byte_ratio": sb/(by+1e-6), "stos": df.sTos.astype(float).to_numpy(), "dtos": df.dTos.astype(float).to_numpy(),
})
num = num.replace([np.inf,-np.inf], np.nan).fillna(0.0)
# category vocab from train only
trmask = df.split.eq("train").to_numpy()
def topcats(s, k):
    vals = s[trmask].astype(str).str.strip().value_counts().head(k).index.tolist()
    return vals
proto_vals = topcats(df["Proto"], 12); dir_vals = topcats(df["Dir"], 7); state_vals = topcats(df["State"], 24)
cat_frames = []
for name, vals in [("proto", proto_vals), ("dir", dir_vals), ("state", state_vals)]:
    s = df["Proto" if name=="proto" else ("Dir" if name=="dir" else "State")].astype(str).str.strip()
    arr = np.zeros((len(df), len(vals)+1), dtype=np.float32)
    for j,v in enumerate(vals):
        arr[:,j] = (s.to_numpy()==v)
    arr[:,-1] = ~arr[:,:-1].any(axis=1)
    for j,v in enumerate(vals):
        cat_frames.append(pd.Series(arr[:,j], name=f"{name}={v}"))
    cat_frames.append(pd.Series(arr[:,-1], name=f"{name}=other"))
catdf = pd.concat(cat_frames, axis=1)
Xraw = pd.concat([num, catdf], axis=1)
FCOLS = Xraw.columns.tolist()
print("feature matrix", Xraw.shape, "numeric", num.shape[1], "categorical", catdf.shape[1], flush=True)
X = Xraw.to_numpy(dtype=np.float32)
mu = np.nanmean(X[trmask], axis=0); sd = np.nanstd(X[trmask], axis=0); sd[sd < 1e-8] = 1.0
X = np.clip(np.nan_to_num((X-mu)/sd, nan=0.0, posinf=0.0, neginf=0.0), -20, 20).astype(np.float32)

# ---- window structures ----
wind = []
grp = df.groupby(["scenario","minute"], sort=True).indices
for row in w.sort_values(["scenario","minute"]).itertuples():
    idx = grp.get((row.scenario, row.minute))
    if idx is None: raise SystemExit(f"missing window {row.scenario} {row.minute}")
    idx = np.asarray(idx)
    sub = df.iloc[idx]
    src = sub.SrcAddr.astype(str).to_numpy(); dst = sub.DstAddr.astype(str).to_numpy()
    hosts = pd.unique(np.concatenate([src,dst])); hm={h:j for j,h in enumerate(hosts)}
    si = np.array([hm[x] for x in src], dtype=np.int64); di = np.array([hm[x] for x in dst], dtype=np.int64)
    ports = pd.to_numeric(sub.Dport, errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    proto = sub.Proto.astype(str).str.strip().to_numpy()
    services = [f"{p}|{q}" for p,q in zip(ports,proto)]; uniq_s = pd.unique(np.array(services)); sm={x:j for j,x in enumerate(uniq_s)}
    svi = np.array([sm[x] for x in services], dtype=np.int64)
    deg = (np.bincount(si, minlength=len(hosts))+np.bincount(di, minlength=len(hosts))).astype(np.float64)
    hraw = np.stack([np.log1p(deg), deg], 1)
    sdeg = np.bincount(svi, minlength=len(uniq_s)).astype(np.float64)
    sport = np.zeros(len(uniq_s), dtype=np.float64)
    for j,key in enumerate(uniq_s):
        sport[j] = int(key.split("|",1)[0])
    s_tcp = np.array([1.0 if x.endswith("|tcp") else 0.0 for x in uniq_s], dtype=np.float64)
    s_udp = np.array([1.0 if x.endswith("|udp") else 0.0 for x in uniq_s], dtype=np.float64)
    sraw = np.stack([np.log1p(np.maximum(sport,0)), np.log1p(sdeg), s_tcp, s_udp], 1)
    wind.append({"scenario":row.scenario,"minute":row.minute,"split":row.split,"family":row.family,"idx":idx,
                 "si":si,"di":di,"svi":svi,"hraw":hraw,"sraw":sraw})
print("windows",len(wind), "hosts",sum(len(x["hraw"]) for x in wind), "services",sum(len(x["sraw"]) for x in wind), flush=True)

trw=[x for x in wind if x["split"]=="train"]
Hcat=np.concatenate([x["hraw"] for x in trw]); Scat=np.concatenate([x["sraw"] for x in trw])
hmu=np.nanmean(Hcat,0); hsd=np.nanstd(Hcat,0); hsd[hsd<1e-8]=1.0
smu=np.nanmean(Scat,0); ssd=np.nanstd(Scat,0); ssd[ssd<1e-8]=1.0
np.savez(W/"scaler.npz", flow_mu=mu, flow_sd=sd, host_mu=hmu, host_sd=hsd, svc_mu=smu, svc_sd=ssd)

def z(a,mu,sd):
    return np.clip(np.nan_to_num((a-mu)/sd, nan=0.0, posinf=0.0, neginf=0.0), -20, 20).astype(np.float32)

graphs=[]
for wi,x in enumerate(wind):
    N=len(x["idx"]); H=len(x["hraw"]); S=len(x["sraw"])
    g=HeteroData()
    g["flow"].x=torch.tensor(X[x["idx"]]); g["flow"].y=torch.tensor(df.y.to_numpy()[x["idx"]],dtype=torch.long)
    g["host"].x=torch.tensor(z(x["hraw"],hmu,hsd)); g["service"].x=torch.tensor(z(x["sraw"],smu,ssd))
    fid=torch.arange(N)
    g["flow","to","host"].edge_index=torch.stack([torch.cat([fid,fid]),torch.cat([torch.tensor(x["si"]),torch.tensor(x["di"])])],0)
    g["flow","to","service"].edge_index=torch.stack([fid,torch.tensor(x["svi"])],0)
    g=ToUndirected()(g)
    g.window=x["minute"]; g.scenario=x["scenario"]; g.split=x["split"]; g.family=x["family"]
    graphs.append(g)
    if len(graphs)%100==0: print("built",len(graphs),flush=True)
torch.save(graphs,W/"window_graphs.pt")
np.save(W/"flow_features.npy", X); 
with open(W/"feature_names.json","w") as f: json.dump(FCOLS,f,ensure_ascii=False,indent=1)
# meta for XGB/audit, keeping original row order
meta=df[["StartTime","scenario","minute","family","split","SrcAddr","DstAddr","Dport","Proto","Label","label_type","y"]].copy()
meta.to_parquet(W/"flow_meta.parquet",index=False)
summary={"flows":int(len(df)),"windows":len(wind),"features":FCOLS,
 "windows_by_split":w.split.value_counts().to_dict(),"flows_by_split":df.split.value_counts().to_dict(),
 "botnet_by_split":df.groupby("split").y.sum().to_dict(),"families_by_split":{s:sorted(df.loc[df.split.eq(s),"family"].unique().tolist()) for s in ["train","val","test"]}}
with open(W/"graph_summary.json","w",encoding="utf-8") as f: json.dump(summary,f,ensure_ascii=False,indent=1)
print("saved",W, flush=True)
