# -*- coding: utf-8 -*-
"""16 within-window graph-structure features for CTU-13 pilot (same recipe as CICIDS2017 probe)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from _paths import EXPERIMENTS
W=Path(EXPERIMENTS)/"CTU13_pilot"
gs=torch.load(W/"window_graphs.pt",weights_only=False); meta=pd.read_parquet(W/"flow_meta.parquet")
rows=[]; yseq=[]
for gi,g in enumerate(gs):
    N=int(g["flow"].num_nodes); H=int(g["host"].num_nodes); S=int(g["service"].num_nodes)
    he=g["flow","to","host"].edge_index.numpy(); se=g["flow","to","service"].edge_index.numpy()
    assert he.shape[1]==2*N and se.shape[1]==N
    si=he[1,:N]; di=he[1,N:]; svi=se[1,:N]
    sf=np.bincount(si,minlength=H); df=np.bincount(di,minlength=H); svf=np.bincount(svi,minlength=S)
    htot=np.bincount(np.concatenate([si,di]),minlength=H)
    tmp=pd.DataFrame({"si":si,"di":di,"svi":svi})
    gsrc=tmp.groupby("si").agg(src_unique_dst=("di","nunique"),src_unique_svc=("svi","nunique"))
    gdst=tmp.groupby("di").agg(dst_unique_src=("si","nunique"),dst_unique_svc=("svi","nunique"))
    gsvc=tmp.groupby("svi").agg(svc_unique_src=("si","nunique"),svc_unique_dst=("di","nunique"))
    X=np.column_stack([
      np.log1p(sf[si]),np.log1p(df[di]),np.log1p(svf[svi]),np.log1p(htot[si]),np.log1p(htot[di]),
      gsrc.loc[si,"src_unique_dst"].to_numpy(),gsrc.loc[si,"src_unique_svc"].to_numpy(),
      gdst.loc[di,"dst_unique_src"].to_numpy(),gdst.loc[di,"dst_unique_svc"].to_numpy(),
      gsvc.loc[svi,"svc_unique_src"].to_numpy(),gsvc.loc[svi,"svc_unique_dst"].to_numpy(),
      np.full(N,np.log1p(N)),np.full(N,np.log1p(H)),np.full(N,np.log1p(S)),
      (df[di]/np.maximum(sf[si],1)),(sf[si]/np.maximum(df[di],1)),
    ]).astype(np.float32)
    rows.append(X); yseq.append(g["flow"].y.numpy())
S=np.concatenate(rows); y=np.concatenate(yseq)
assert len(S)==len(meta) and (y==meta.y.to_numpy()).all()
names=["log_src_flow_deg","log_dst_flow_deg","log_service_flow_deg","log_src_host_deg","log_dst_host_deg",
       "src_unique_dst","src_unique_svc","dst_unique_src","dst_unique_svc","svc_unique_src","svc_unique_dst",
       "log_window_flows","log_window_hosts","log_window_services","dst_over_src_deg","src_over_dst_deg"]
np.save(W/"graph_structure_features.npy",S)
with open(W/"graph_structure_feature_names.json","w") as f: json.dump(names,f,indent=1)
print("saved",S.shape, "y",y.sum(), flush=True)
