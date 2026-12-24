# -*- coding: utf-8 -*-
"""Build 1-minute flow/host/service graphs for the CIC-DDoS2019 subset.

Normalization reuses the scaler fitted on CICIDS2017 training windows, so the
graphs can be passed directly to the already-trained seven-class models.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from _paths import EXPERIMENTS, CICIDS2017_CLEAN

WORK = Path(EXPERIMENTS) / "cicddos2019"
OUT = WORK / "window_graphs"
OUT.mkdir(parents=True, exist_ok=True)

with open(CICIDS2017_CLEAN / "clean_summary.json", encoding="utf-8") as f:
    meta = json.load(f)
FEATURES = [c for c in meta["features"] if c != "hour"]
split = pd.read_csv(WORK / "window_split.csv", parse_dates=["minute"])
df = pd.read_csv(WORK / "selected_flows.csv.gz", parse_dates=["Timestamp", "minute"])
scaler = np.load(Path(EXPERIMENTS) / "window_graphs_7class" / "scaler_7class.npz")
flow_mu, flow_sd = scaler["flow_mu"], scaler["flow_sd"]
host_mu, host_sd = scaler["host_mu"], scaler["host_sd"]
svc_mu, svc_sd = scaler["svc_mu"], scaler["svc_sd"]

bad = df[FEATURES].apply(pd.to_numeric, errors="coerce")
bad_frac = float((~np.isfinite(bad.to_numpy(dtype=np.float64))).mean())
print("selected rows", len(df), "non-finite feature fraction", round(bad_frac, 8), flush=True)

graphs = []
for _, row in split.iterrows():
    win = row["minute"]
    sub = df[df["minute"] == win].reset_index(drop=True)
    if len(sub) == 0:
        raise ValueError(f"empty window {win}")
    N = len(sub)

    X = sub[FEATURES].to_numpy(dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    X = (X - flow_mu) / flow_sd
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    src = sub["Source IP"].astype(str).to_numpy()
    dst = sub["Destination IP"].astype(str).to_numpy()
    hosts = pd.unique(np.concatenate([src, dst]))
    hmap = {h: i for i, h in enumerate(hosts)}
    H = len(hosts)
    si = np.array([hmap[x] for x in src], dtype=np.int64)
    di = np.array([hmap[x] for x in dst], dtype=np.int64)

    ports = pd.to_numeric(sub["Destination Port"], errors="coerce").fillna(-1)
    protos = pd.to_numeric(sub["Protocol"], errors="coerce").fillna(-1)
    svc = ports.astype("int64").astype(str) + "|" + protos.astype("int64").astype(str)
    services = pd.unique(svc.to_numpy())
    smap = {s: i for i, s in enumerate(services)}
    S = len(services)
    svi = np.array([smap[x] for x in svc], dtype=np.int64)

    hdeg = (np.bincount(si, minlength=H) + np.bincount(di, minlength=H)).astype(np.float32)
    hf = np.stack([np.log1p(hdeg), hdeg], axis=1).astype(np.float32)
    hf = ((hf - host_mu) / host_sd).astype(np.float32)

    sdeg = np.bincount(svi, minlength=S).astype(np.float32)
    port_first = np.zeros(S, dtype=np.float32)
    proto_first = np.zeros(S, dtype=np.float32)
    for i in range(S):
        mask = svi == i
        port_first[i] = ports[mask].iloc[0] if mask.any() else 0
        proto_first[i] = protos[mask].iloc[0] if mask.any() else 0
    sf = np.stack(
        [np.log1p(np.maximum(port_first, 0)), proto_first, np.log1p(sdeg)], axis=1
    ).astype(np.float32)
    sf = ((sf - svc_mu) / svc_sd).astype(np.float32)

    flow_id = torch.arange(N, dtype=torch.long)
    data = HeteroData()
    data["flow"].x = torch.tensor(X)
    data["host"].x = torch.tensor(hf)
    data["service"].x = torch.tensor(sf)
    ybin = sub["label_binary"].to_numpy(dtype=np.int64)
    data["flow"].y_binary = torch.tensor(ybin)
    data["flow"].y = torch.tensor(np.where(ybin == 1, 3, 0), dtype=torch.long)
    data["flow"].subtype = sub["label_raw"].astype(str).tolist()
    data["flow", "to", "host"].edge_index = torch.stack(
        [torch.cat([flow_id, flow_id]), torch.cat([torch.tensor(si), torch.tensor(di)])],
        dim=0,
    )
    data["flow", "to", "service"].edge_index = torch.stack(
        [flow_id, torch.tensor(svi)], dim=0
    )
    data = ToUndirected()(data)
    data.window = str(win)
    data.host_ips = [str(x) for x in hosts]
    data.service_keys = [str(x) for x in services]
    graphs.append(data)
    if len(graphs) % 25 == 0:
        print("built", len(graphs), "graphs", flush=True)

torch.save(graphs, OUT / "cicddos_window_graphs.pt")

summary = {
    "source": str(WORK / "selected_flows.csv.gz"),
    "scaler": str(Path(EXPERIMENTS) / "window_graphs_7class" / "scaler_7class.npz"),
    "graphs": len(graphs),
    "flows": int(sum(g["flow"].num_nodes for g in graphs)),
    "windows_by_split": split.groupby("split").size().to_dict(),
    "flows_by_split": {},
    "label_counts_by_split": {},
    "subtype_counts_by_split": {},
    "non_finite_feature_fraction_before_imputation": bad_frac,
}
for s in ["train", "val", "test"]:
    gs = [g for g, (_, r) in zip(graphs, split.iterrows()) if r["split"] == s]
    y = np.concatenate([g["flow"].y_binary.numpy() for g in gs])
    st = pd.Series(np.concatenate([g["flow"].subtype for g in gs]))
    summary["flows_by_split"][s] = int(len(y))
    summary["label_counts_by_split"][s] = {
        "Normal": int((y == 0).sum()),
        "DDoS": int((y == 1).sum()),
    }
    summary["subtype_counts_by_split"][s] = st.value_counts().to_dict()
with open(OUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
