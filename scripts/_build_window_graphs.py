# -*- coding: utf-8 -*-
import os, sys, json
sys.path.insert(0, r"D:\工作区\_pylibs")
sys.path.insert(1, r"D:\工作区\_pylibs_pyg")

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

BASE = r"D:\工作区\datasets\experiments"
OUT = os.path.join(BASE, "window_graphs")
os.makedirs(OUT, exist_ok=True)

meta = json.load(open(r"D:\工作区\datasets\CICIDS2017_clean\clean_summary.json", encoding="utf-8"))
base_features = [c for c in meta["features"] if c != "hour"]

# select windows: mixed, at least 20 attack and 20 normal, max 15k flows
w = pd.read_csv(os.path.join(BASE, "friday_windows_1min.csv"), parse_dates=["window_1min"])
w["flows"] = w["flows"].astype(int)
w["attack_flows"] = w["attack_flows"].astype(int)
w["normal_flows"] = w["normal_flows"].astype(int)
sel = w[(w.attack_flows >= 20) & (w.normal_flows >= 20) & (w.flows <= 15000)].copy()
sel = sel.sort_values("window_1min").reset_index(drop=True)
print("selected windows", len(sel), "flows", int(sel.flows.sum()), flush=True)
print(sel[["window_1min", "flows", "attack_flows", "normal_flows"]].head().to_string(index=False), flush=True)

# chronological 70/15/15 window split
n = len(sel)
n_train = int(n * 0.70)
n_val = int(n * 0.15)
train_w = sel.iloc[:n_train].copy()
val_w = sel.iloc[n_train:n_train + n_val].copy()
test_w = sel.iloc[n_train + n_val:].copy()
for part, name in [(train_w, "train"), (val_w, "val"), (test_w, "test")]:
    part["split"] = name
split = pd.concat([train_w, val_w, test_w], ignore_index=True)
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_by_window = {str(r.window_1min): r.split for r in split.itertuples()}
split.to_csv(os.path.join(OUT, "window_split.csv"), index=False)
print(split.groupby("split").agg(windows=("window_1min", "size"), flows=("flows", "sum"),
                                  attack=("attack_flows", "sum"), normal=("normal_flows", "sum")).to_string(), flush=True)

df = pd.read_csv(os.path.join(BASE, "friday_features.csv.gz"), low_memory=False)
df["window_1min"] = pd.to_datetime(df["window_1min"])
df = df[df["window_1min"].isin(sel["window_1min"])].copy()
print("rows", len(df), flush=True)

raw_graphs = []
host_feats_all = []
svc_feats_all = []
for _, row in sel.iterrows():
    win = row["window_1min"]
    sub = df[df["window_1min"] == win].reset_index(drop=True)
    N = len(sub)
    X = sub[base_features].to_numpy(dtype=np.float32, copy=True)
    src = sub["Source IP"].astype(str).to_numpy()
    dst = sub["Destination IP"].astype(str).to_numpy()
    hosts = pd.unique(np.concatenate([src, dst]))
    hmap = {h: i for i, h in enumerate(hosts)}
    H = len(hosts)
    si = np.array([hmap[x] for x in src], dtype=np.int64)
    di = np.array([hmap[x] for x in dst], dtype=np.int64)
    svc = sub["service_key"].astype(str).to_numpy()
    services = pd.unique(svc)
    smap = {s: i for i, s in enumerate(services)}
    S = len(services)
    svi = np.array([smap[x] for x in svc], dtype=np.int64)

    hdeg = (np.bincount(si, minlength=H) + np.bincount(di, minlength=H)).astype(np.float32)
    hf = np.stack([np.log1p(hdeg), hdeg], axis=1).astype(np.float32)

    ports = sub["Destination Port"].to_numpy(dtype=np.float32)
    protos = sub["Protocol"].to_numpy(dtype=np.float32)
    sdeg = np.bincount(svi, minlength=S).astype(np.float32)
    # first port/protocol per service
    port_first = np.zeros(S, dtype=np.float32)
    proto_first = np.zeros(S, dtype=np.float32)
    for i in range(S):
        mask = svi == i
        port_first[i] = ports[mask][0] if mask.any() else 0
        proto_first[i] = protos[mask][0] if mask.any() else 0
    sf = np.stack([np.log1p(np.maximum(port_first, 0)), proto_first, np.log1p(sdeg)], axis=1).astype(np.float32)

    y = sub["is_attack"].to_numpy(dtype=np.int64)

    flow_id = torch.arange(N, dtype=torch.long)
    host_edge = torch.stack([
        torch.cat([flow_id, flow_id]),
        torch.cat([torch.tensor(si), torch.tensor(di)]),
    ], dim=0)
    data = HeteroData()
    data["flow"].x = torch.tensor(X)
    data["host"].x = torch.tensor(hf)
    data["service"].x = torch.tensor(sf)
    data["flow"].y = torch.tensor(y)
    data["flow", "to", "host"].edge_index = host_edge
    data["flow", "to", "service"].edge_index = torch.stack([flow_id, torch.tensor(svi)], dim=0)
    data = ToUndirected()(data)
    data.window = str(win)
    raw_graphs.append(data)
    sp = split_by_window[str(win)]

    if sp == "train":
        host_feats_all.append(hf)
        svc_feats_all.append(sf)

# standardize flow features with train stats
train_flow = torch.cat([g["flow"].x for g in raw_graphs if split_by_window[g.window] == "train"], dim=0).numpy()
mu = train_flow.mean(axis=0, keepdims=True)
sd = train_flow.std(axis=0, keepdims=True)
sd[sd < 1e-6] = 1.0
for g in raw_graphs:
    g["flow"].x = torch.tensor((g["flow"].x.numpy() - mu) / sd, dtype=torch.float32)

# standardize host/service with train stats
if host_feats_all:
    hf_all = np.concatenate(host_feats_all, axis=0)
    hmu, hsd = hf_all.mean(0, keepdims=True), hf_all.std(0, keepdims=True)
    hsd[hsd < 1e-6] = 1.0
    for g in raw_graphs:
        g["host"].x = torch.tensor((g["host"].x.numpy() - hmu) / hsd, dtype=torch.float32)
if svc_feats_all:
    sf_all = np.concatenate(svc_feats_all, axis=0)
    smu, ssd = sf_all.mean(0, keepdims=True), sf_all.std(0, keepdims=True)
    ssd[ssd < 1e-6] = 1.0
    for g in raw_graphs:
        g["service"].x = torch.tensor((g["service"].x.numpy() - smu) / ssd, dtype=torch.float32)

torch.save(raw_graphs, os.path.join(OUT, "friday_window_graphs.pt"))
np.savez(os.path.join(OUT, "scaler.npz"), flow_mu=mu, flow_sd=sd,
         host_mu=hmu, host_sd=hsd, svc_mu=smu, svc_sd=ssd)

with open(os.path.join(OUT, "window_graphs_summary.json"), "w", encoding="utf-8") as f:
    json.dump({
        "selected_windows": int(len(sel)),
        "graphs": int(len(raw_graphs)),
        "split": {k: int((split["split"] == k).sum()) for k in ["train", "val", "test"]},
        "flows": int(len(df)),
        "features": base_features,
        "graph_stats": [
            {"window": str(g.window), "split": split_by_window[g.window], "N": int(g["flow"].num_nodes),
             "H": int(g["host"].num_nodes), "S": int(g["service"].num_nodes),
             "edges": int(g["flow", "to", "host"].edge_index.shape[1] + g["flow", "to", "service"].edge_index.shape[1])}
            for g in raw_graphs
        ],
    }, f, ensure_ascii=False, indent=1)

print("saved", OUT, "graphs", len(raw_graphs), flush=True)
print("split", {k: int((split["split"] == k).sum()) for k in ["train", "val", "test"]}, flush=True)
