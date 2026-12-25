# -*- coding: utf-8 -*-
"""Build flow-host-service graphs for the 317 improved CICIDS2018 Botnet+Normal windows.

Chronological 70/15/15 split by minute. Feature scaling is fitted on train only.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

from _paths import EXPERIMENTS

WORK = Path(EXPERIMENTS) / "cicids2018_improved_botnet"
OUT = WORK / "window_graphs"
OUT.mkdir(parents=True, exist_ok=True)
F17 = pd.read_csv("results/cicids2018_improved_feature_mapping.csv")["cicids2017_feature"].tolist()

df = pd.read_parquet(WORK / "selected_flows.parquet")
df["minute"] = pd.to_datetime(df["minute"])
minute_counts = df.groupby("minute").agg(flows=("y", "size"), botnet=("y", "sum")).sort_index()
minutes = minute_counts.index.tolist()
n = len(minutes); n_tr = int(n * .7); n_val_end = int(n * .85)
assert n == 317 and n_tr == 221 and n_val_end == 269
split = {}
for i, m in enumerate(minutes):
    split[m] = "train" if i < n_tr else ("val" if i < n_val_end else "test")
ws = minute_counts.reset_index(); ws["split"] = ws["minute"].map(split); ws["benign"] = ws.flows - ws.botnet
ws["botnet_rate"] = ws.botnet / ws.flows
ws.to_csv(WORK / "window_split.csv", index=False)
print(ws.groupby("split").agg(windows=("flows", "size"), flows=("flows", "sum"), botnet=("botnet", "sum")).to_string(), flush=True)
print(ws.groupby("split").botnet_rate.mean().round(4).to_dict(), flush=True)

# Keep rows in timestamp order within each minute.
df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
raw_windows = []
for minute in minutes:
    sub = df[df["minute"] == minute]
    N = len(sub)
    X = sub[F17].to_numpy(dtype=np.float64, copy=True)
    X[~np.isfinite(X)] = np.nan
    src = sub["src_ip"].astype(str).to_numpy(); dst = sub["dst_ip"].astype(str).to_numpy()
    hosts = pd.unique(np.concatenate([src, dst])); hmap = {h: j for j, h in enumerate(hosts)}
    si = np.array([hmap[x] for x in src], dtype=np.int64); di = np.array([hmap[x] for x in dst], dtype=np.int64)
    ports = pd.to_numeric(sub["dst_port"], errors="coerce").fillna(-1).astype("int64")
    protos = pd.to_numeric(sub["protocol"], errors="coerce").fillna(-1).astype("int64")
    svc = ports.astype(str) + "|" + protos.astype(str)
    services = pd.unique(svc.to_numpy()); smap = {s: j for j, s in enumerate(services)}
    svi = np.array([smap[x] for x in svc], dtype=np.int64)
    hdeg = (np.bincount(si, minlength=len(hosts)) + np.bincount(di, minlength=len(hosts))).astype(np.float64)
    hraw = np.stack([np.log1p(hdeg), hdeg], axis=1)
    sdeg = np.bincount(svi, minlength=len(services)).astype(np.float64)
    sfirst = np.zeros((len(services), 2), dtype=np.float64)
    for j in range(len(services)):
        mask = svi == j
        sfirst[j, 0] = ports[mask].iloc[0] if mask.any() else 0
        sfirst[j, 1] = protos[mask].iloc[0] if mask.any() else 0
    sraw = np.stack([np.log1p(np.maximum(sfirst[:, 0], 0)), sfirst[:, 1], np.log1p(sdeg)], axis=1)
    raw_windows.append({"minute": minute, "N": N, "Xraw": X, "hraw": hraw, "sraw": sraw,
                        "src": src, "dst": dst, "si": si, "di": di, "svi": svi,
                        "hosts": hosts, "services": services, "y": sub["y"].to_numpy(dtype=np.int64)})
    if len(raw_windows) % 50 == 0:
        print("raw windows", len(raw_windows), flush=True)

train_w = [w for w in raw_windows if split[w["minute"]] == "train"]
Xcat = np.concatenate([w["Xraw"] for w in train_w], axis=0)
Hcat = np.concatenate([w["hraw"] for w in train_w], axis=0)
Scat = np.concatenate([w["sraw"] for w in train_w], axis=0)
flow_mu = np.nanmean(Xcat, axis=0); flow_sd = np.nanstd(Xcat, axis=0)
host_mu = np.nanmean(Hcat, axis=0); host_sd = np.nanstd(Hcat, axis=0)
svc_mu = np.nanmean(Scat, axis=0); svc_sd = np.nanstd(Scat, axis=0)
for a in [flow_sd, host_sd, svc_sd]: a[a < 1e-8] = 1.0
np.savez(WORK / "scaler.npz", flow_mu=flow_mu, flow_sd=flow_sd, host_mu=host_mu, host_sd=host_sd, svc_mu=svc_mu, svc_sd=svc_sd)
print("scaler fitted", flush=True)

def z(X, mu, sd, clip=20.0):
    X = (X - mu) / sd
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(X, -clip, clip).astype(np.float32)

graphs = []
for w in raw_windows:
    N = w["N"]; H = len(w["hosts"]); S = len(w["services"])
    data = HeteroData()
    data["flow"].x = torch.tensor(z(w["Xraw"], flow_mu, flow_sd))
    data["host"].x = torch.tensor(z(w["hraw"], host_mu, host_sd))
    data["service"].x = torch.tensor(z(w["sraw"], svc_mu, svc_sd))
    data["flow"].y = torch.tensor(w["y"])
    flow_id = torch.arange(N, dtype=torch.long)
    data["flow", "to", "host"].edge_index = torch.stack([torch.cat([flow_id, flow_id]), torch.cat([torch.tensor(w["si"]), torch.tensor(w["di"])])], 0)
    data["flow", "to", "service"].edge_index = torch.stack([flow_id, torch.tensor(w["svi"])], 0)
    data = ToUndirected()(data)
    data.window = str(w["minute"]); data.split = split[w["minute"]]
    data.host_ips = [str(x) for x in w["hosts"]]; data.service_keys = [str(x) for x in w["services"]]
    graphs.append(data)
    if len(graphs) % 50 == 0:
        print("built", len(graphs), flush=True)

torch.save(graphs, WORK / "window_graphs.pt")
summary = {"graphs": len(graphs), "flows": int(sum(len(w["y"]) for w in raw_windows)),
           "windows_by_split": {k: int((ws.split == k).sum()) for k in ["train", "val", "test"]},
           "flows_by_split": {k: int(ws.loc[ws.split == k, "flows"].sum()) for k in ["train", "val", "test"]},
           "botnet_by_split": {k: int(ws.loc[ws.split == k, "botnet"].sum()) for k in ["train", "val", "test"]},
           "features": F17}
with open(WORK / "graph_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
print("saved", OUT, flush=True)
