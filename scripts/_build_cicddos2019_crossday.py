# -*- coding: utf-8 -*-
"""Build CIC-DDoS2019 cross-day graphs: source=03-11, target=01-12.

Scaling is fitted on the source (03-11) training windows only and reused for
the target day (01-12). This makes the target day a genuine unseen-day test.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

from _paths import EXPERIMENTS, CICIDS2017_CLEAN

SRC = Path(EXPERIMENTS) / "cicddos2019"
TGT = Path(EXPERIMENTS) / "cicddos2019_0112"
OUT = Path(EXPERIMENTS) / "cicddos2019_crossday"
OUT.mkdir(parents=True, exist_ok=True)

with open(CICIDS2017_CLEAN / "clean_summary.json", encoding="utf-8") as f:
    meta = json.load(f)
FEATURES = [c for c in meta["features"] if c != "hour"]

sp_src = pd.read_csv(SRC / "window_split.csv", parse_dates=["minute"])
sp_src["day"] = "0311"
sp_tgt = pd.read_csv(TGT / "window_split.csv", parse_dates=["minute"])
sp_tgt["day"] = "0112"
sp_tgt["split"] = "target"
for c in ["flows", "attack", "benign"]:
    sp_tgt[c] = sp_tgt[c].astype(int)
sp = pd.concat([sp_src[["day", "minute", "flows", "attack", "benign", "split"]],
                sp_tgt[["day", "minute", "flows", "attack", "benign", "split"]]], ignore_index=True)

df_src = pd.read_csv(SRC / "selected_flows.csv.gz", parse_dates=["Timestamp", "minute"])
df_tgt = pd.read_csv(TGT / "selected_flows.csv.gz", parse_dates=["Timestamp", "minute"])
df_src["day"] = "0311"; df_tgt["day"] = "0112"
df = pd.concat([df_src, df_tgt], ignore_index=True)
print("rows", len(df), "windows", len(sp), flush=True)
for day in ["0311", "0112"]:
    missing = [c for c in FEATURES if c not in df.columns]
    assert not missing, (day, missing[:5])

# Build raw arrays for every window first, then fit scaler on source train only.
raw_windows = []
for i, r in sp.iterrows():
    sub = df[(df["day"] == r["day"]) & (df["minute"] == r["minute"])].reset_index(drop=True)
    if len(sub) != int(r["flows"]):
        raise ValueError((r["minute"], len(sub), r["flows"]))
    N = len(sub)
    X = sub[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    src = sub["Source IP"].astype(str).to_numpy(); dst = sub["Destination IP"].astype(str).to_numpy()
    hosts = pd.unique(np.concatenate([src, dst])); hmap = {h: j for j, h in enumerate(hosts)}
    si = np.array([hmap[x] for x in src], dtype=np.int64); di = np.array([hmap[x] for x in dst], dtype=np.int64)
    ports = pd.to_numeric(sub["Destination Port"], errors="coerce").fillna(-1)
    protos = pd.to_numeric(sub["Protocol"], errors="coerce").fillna(-1)
    svc = ports.astype("int64").astype(str) + "|" + protos.astype("int64").astype(str)
    services = pd.unique(svc.to_numpy()); smap = {s: j for j, s in enumerate(services)}
    svi = np.array([smap[x] for x in svc], dtype=np.int64)
    hdeg = (np.bincount(si, minlength=len(hosts)) + np.bincount(di, minlength=len(hosts))).astype(np.float64)
    hf = np.stack([np.log1p(hdeg), hdeg], axis=1)
    sdeg = np.bincount(svi, minlength=len(services)).astype(np.float64)
    sfirst = np.zeros((len(services), 2), dtype=np.float64)
    for j in range(len(services)):
        m = svi == j
        sfirst[j, 0] = ports[m].iloc[0] if m.any() else 0
        sfirst[j, 1] = protos[m].iloc[0] if m.any() else 0
    sf = np.stack([np.log1p(np.maximum(sfirst[:, 0], 0)), sfirst[:, 1], np.log1p(sdeg)], axis=1)
    raw_windows.append(dict(r=r, Xraw=X, hraw=hf, sraw=sf, src=src, dst=dst, si=si, di=di, svi=svi,
                            hosts=hosts, services=services, N=N))

train_rows = [w for w in raw_windows if w["r"]["split"] == "train"]
Xcat = np.concatenate([w["Xraw"] for w in train_rows], axis=0)
Hcat = np.concatenate([w["hraw"] for w in train_rows], axis=0)
Scat = np.concatenate([w["sraw"] for w in train_rows], axis=0)
flow_mu = np.nanmean(Xcat, axis=0); flow_sd = np.nanstd(Xcat, axis=0)
host_mu = np.nanmean(Hcat, axis=0); host_sd = np.nanstd(Hcat, axis=0)
svc_mu = np.nanmean(Scat, axis=0); svc_sd = np.nanstd(Scat, axis=0)
for a in [flow_sd, host_sd, svc_sd]: a[a < 1e-8] = 1.0
np.savez(OUT / "crossday_scaler.npz", flow_mu=flow_mu, flow_sd=flow_sd, host_mu=host_mu, host_sd=host_sd, svc_mu=svc_mu, svc_sd=svc_sd)

def z(X, mu, sd, clip=20.0):
    X = (X - mu) / sd
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(X, -clip, clip).astype(np.float32)

graphs = []
bad_frac = []
for w in raw_windows:
    r = w["r"]; N = w["N"]
    Xz = z(w["Xraw"], flow_mu, flow_sd)
    hz = z(w["hraw"], host_mu, host_sd)
    sz = z(w["sraw"], svc_mu, svc_sd)
    flow_id = torch.arange(N, dtype=torch.long); si = torch.tensor(w["si"]); di = torch.tensor(w["di"]); svi = torch.tensor(w["svi"])
    data = HeteroData()
    data["flow"].x = torch.tensor(Xz)
    data["host"].x = torch.tensor(hz)
    data["service"].x = torch.tensor(sz)
    sub = df[(df["day"] == r["day"]) & (df["minute"] == r["minute"])].reset_index(drop=True)
    data["flow"].y_binary = torch.tensor(sub["label_binary"].to_numpy(dtype=np.int64))
    data["flow"].subtype = sub["label_raw"].astype(str).tolist()
    data["flow", "to", "host"].edge_index = torch.stack([torch.cat([flow_id, flow_id]), torch.cat([si, di])], 0)
    data["flow", "to", "service"].edge_index = torch.stack([flow_id, svi], 0)
    data = ToUndirected()(data)
    data.window = str(r["minute"]); data.day = str(r["day"])
    data.host_ips = [str(x) for x in w["hosts"]]; data.service_keys = [str(x) for x in w["services"]]
    graphs.append(data)

torch.save(graphs, OUT / "crossday_window_graphs.pt")
sp.to_csv(OUT / "window_split.csv", index=False)
summary = {
    "graphs": len(graphs), "flows": int(sum(g["flow"].num_nodes for g in graphs)),
    "windows_by_day": sp.groupby("day").size().to_dict(),
    "windows_by_day_split": {"_".join(map(str, k)): int(v) for k, v in sp.groupby(["day", "split"]).size().items()},
    "flows_by_day_split": {"_".join(map(str, k)): v for k, v in sp.groupby(["day", "split"])["flows"].sum().items()},
    "note": "scaler fitted on 03-11 train only; target 01-12 all target; z-scores clipped [-20,20]",
}
with open(OUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
print("saved", OUT, flush=True)
