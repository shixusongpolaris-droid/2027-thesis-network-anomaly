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
CLEAN = r"D:\工作区\datasets\CICIDS2017_clean"
OUT = os.path.join(BASE, "window_graphs_7class")
os.makedirs(OUT, exist_ok=True)

CLASSES = ["Normal", "Scan", "DoS", "DDoS", "BruteForce", "WebAttack", "Botnet"]
C2I = {c: i for i, c in enumerate(CLASSES)}
ATTACKS = CLASSES[1:]

meta = json.load(open(os.path.join(CLEAN, "clean_summary.json"), encoding="utf-8"))
base_features = [c for c in meta["features"] if c != "hour"]
usecols = ["window_1min", "Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol", "label7"] + base_features
print("loading cleaned data ...", flush=True)
parts = []
for p in sorted(__import__("glob").glob(os.path.join(CLEAN, "*.csv.gz"))):
    parts.append(pd.read_csv(p, usecols=lambda c: c in usecols, low_memory=False))
df = pd.concat(parts, ignore_index=True)
df["window_1min"] = pd.to_datetime(df["window_1min"])
print("all rows", len(df), flush=True)

# window class counts
g = df.groupby(["window_1min", "label7"], observed=True).size().unstack(fill_value=0)
for c in CLASSES:
    if c not in g.columns:
        g[c] = 0
g["flows"] = g[CLASSES].sum(axis=1)

sel_windows = set()
for c in ATTACKS:
    s = g[(g["Normal"] >= 20) & (g[c] >= 20) & (g["flows"] <= 15000)]
    sel_windows |= set(s.index)
sel = g.loc[sorted(sel_windows)].copy()
sel["dominant"] = sel[ATTACKS].idxmax(axis=1)
print("selected windows", len(sel), "flows", int(sel["flows"].sum()), flush=True)
print(sel["dominant"].value_counts().to_string(), flush=True)

df = df[df["window_1min"].isin(sel.index)].copy()
df["y"] = df["label7"].map(C2I)
if df["y"].isna().any():
    raise ValueError("unmapped label")

# per-dominant-class chronological 70/15/15
split_rows = []
for cls in ATTACKS:
    wins = sorted(sel.index[sel["dominant"] == cls])
    n = len(wins)
    n_tr = max(1, int(n * 0.70))
    n_va = max(1, int(n * 0.15))
    if n_tr + n_va >= n:
        n_va = max(1, n - n_tr - 1)
    n_te = n - n_tr - n_va
    if n_te < 1:
        n_tr = max(1, n - n_va - 1)
        n_te = n - n_tr - n_va
    for i, win in enumerate(wins):
        sp = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
        split_rows.append({"window_1min": win, "split": sp, "dominant": cls})
split = pd.DataFrame(split_rows).sort_values("window_1min").reset_index(drop=True)
split.to_csv(os.path.join(OUT, "window_split_7class.csv"), index=False)
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
print(split.groupby(["split", "dominant"]).size().to_string(), flush=True)

raw_graphs = []
host_feats_all = []
svc_feats_all = []
for _, row in sel.iterrows():
    win = row.name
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
    svc = (sub["Destination Port"].astype("int64").astype(str) + "|" + sub["Protocol"].astype(str)).to_numpy()
    services = pd.unique(svc)
    smap = {s: i for i, s in enumerate(services)}
    S = len(services)
    svi = np.array([smap[x] for x in svc], dtype=np.int64)

    hdeg = (np.bincount(si, minlength=H) + np.bincount(di, minlength=H)).astype(np.float32)
    hf = np.stack([np.log1p(hdeg), hdeg], axis=1).astype(np.float32)

    ports = sub["Destination Port"].to_numpy(dtype=np.float32)
    protos = sub["Protocol"].to_numpy(dtype=np.float32)
    sdeg = np.bincount(svi, minlength=S).astype(np.float32)
    port_first = np.zeros(S, dtype=np.float32)
    proto_first = np.zeros(S, dtype=np.float32)
    for i in range(S):
        mask = svi == i
        port_first[i] = ports[mask][0] if mask.any() else 0
        proto_first[i] = protos[mask][0] if mask.any() else 0
    sf = np.stack([np.log1p(np.maximum(port_first, 0)), proto_first, np.log1p(sdeg)], axis=1).astype(np.float32)

    y7 = sub["y"].to_numpy(dtype=np.int64)
    flow_id = torch.arange(N, dtype=torch.long)
    host_edge = torch.stack([
        torch.cat([flow_id, flow_id]),
        torch.cat([torch.tensor(si), torch.tensor(di)]),
    ], dim=0)
    data = HeteroData()
    data["flow"].x = torch.tensor(X)
    data["host"].x = torch.tensor(hf)
    data["service"].x = torch.tensor(sf)
    data["flow"].y = torch.tensor(y7)
    data["flow", "to", "host"].edge_index = host_edge
    data["flow", "to", "service"].edge_index = torch.stack([flow_id, torch.tensor(svi)], dim=0)
    data = ToUndirected()(data)
    data.window = str(win)
    data.host_ips = [str(x) for x in hosts]
    data.service_keys = [str(x) for x in services]
    raw_graphs.append(data)
    if split_map[str(win)] == "train":
        host_feats_all.append(hf)
        svc_feats_all.append(sf)

train_flow = torch.cat([g["flow"].x for g in raw_graphs if split_map[g.window] == "train"], dim=0).numpy()
mu = train_flow.mean(0, keepdims=True); sd = train_flow.std(0, keepdims=True); sd[sd < 1e-6] = 1.0
for g in raw_graphs:
    g["flow"].x = torch.tensor((g["flow"].x.numpy() - mu) / sd, dtype=torch.float32)

hf_all = np.concatenate(host_feats_all, axis=0); hmu, hsd = hf_all.mean(0, keepdims=True), hf_all.std(0, keepdims=True); hsd[hsd < 1e-6] = 1.0
for g in raw_graphs:
    g["host"].x = torch.tensor((g["host"].x.numpy() - hmu) / hsd, dtype=torch.float32)
sf_all = np.concatenate(svc_feats_all, axis=0); smu, ssd = sf_all.mean(0, keepdims=True), sf_all.std(0, keepdims=True); ssd[ssd < 1e-6] = 1.0
for g in raw_graphs:
    g["service"].x = torch.tensor((g["service"].x.numpy() - smu) / ssd, dtype=torch.float32)

torch.save(raw_graphs, os.path.join(OUT, "seven_window_graphs.pt"))
np.savez(os.path.join(OUT, "scaler_7class.npz"), flow_mu=mu, flow_sd=sd, host_mu=hmu, host_sd=hsd, svc_mu=smu, svc_sd=ssd)

for sp in ["train", "val", "test"]:
    gs = [g for g in raw_graphs if split_map[g.window] == sp]
    y = np.concatenate([g["flow"].y.numpy() for g in gs])
    print(sp, "graphs", len(gs), "flows", len(y), "counts", {CLASSES[i]: int((y == i).sum()) for i in range(7)}, flush=True)

with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
    json.dump({
        "classes": CLASSES,
        "windows": len(sel),
        "flows": int(len(df)),
        "split": {k: int((split["split"] == k).sum()) for k in ["train", "val", "test"]},
        "dominant": {k: int((split["dominant"] == k).sum()) for k in ATTACKS},
        "graph_stats": [
            {"window": g.window, "split": split_map[g.window], "N": int(g["flow"].num_nodes),
             "H": int(g["host"].num_nodes), "S": int(g["service"].num_nodes)}
            for g in raw_graphs
        ],
    }, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
