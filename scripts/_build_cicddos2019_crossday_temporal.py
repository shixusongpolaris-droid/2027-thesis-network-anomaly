# -*- coding: utf-8 -*-
"""Causal temporal features for the cross-day CIC-DDoS2019 graph set.

History is computed over the *selected* mixed windows of 03-11 and 01-12 (not
all raw minutes). All features at minute t use only flows from selected
windows strictly before t; no labels are used.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from _paths import EXPERIMENTS

WORK = Path(EXPERIMENTS) / "cicddos2019_crossday"
graphs = torch.load(WORK / "crossday_window_graphs.pt", weights_only=False)
print("graphs", len(graphs), flush=True)

rows = []
for g in graphs:
    N = int(g["flow"].num_nodes)
    he = g["flow", "to", "host"].edge_index.numpy(); se = g["flow", "to", "service"].edge_index.numpy()
    si, di = he[1, :N], he[1, N:2 * N]; svi = se[1, :N]
    hosts = np.asarray(g.host_ips, dtype=object); svcs = np.asarray(g.service_keys, dtype=object)
    rows.append(pd.DataFrame({"window": g.window, "Source IP": hosts[si], "Destination IP": hosts[di], "service": svcs[svi]}))
keys = pd.concat(rows, ignore_index=True)
keys["window_1min"] = pd.to_datetime(keys["window"])
print("flow keys", len(keys), "windows", keys.window.nunique(), flush=True)

MIN = 60_000_000_000

def group_ends(df, keys_cols):
    changed = df[keys_cols].ne(df[keys_cols].shift()).any(axis=1).to_numpy()
    starts = np.flatnonzero(changed)
    ends = np.r_[starts[1:], len(df)]
    return starts, ends

def history_features(df, key_cols, prefix, extra_sum_col=None, with_cv=False):
    df = df.sort_values(key_cols + ["window_1min"]).reset_index(drop=True)
    n = len(df)
    t = (df["window_1min"].astype("datetime64[ns]").astype("int64") // MIN).to_numpy()
    cnt = df["n"].to_numpy(dtype=np.float32)
    extra = df[extra_sum_col].to_numpy(dtype=np.float32) if extra_sum_col else None
    starts, ends = group_ends(df, key_cols)
    out = {f"{prefix}_prev15_count": np.zeros(n, np.float32),
           f"{prefix}_prev15_windows": np.zeros(n, np.float32),
           f"{prefix}_prev60_count": np.zeros(n, np.float32),
           f"{prefix}_prev60_windows": np.zeros(n, np.float32),
           f"{prefix}_last_gap": np.full(n, 61.0, np.float32),
           f"{prefix}_streak": np.zeros(n, np.float32)}
    if extra is not None: out[f"{prefix}_prev15_extra_sum"] = np.zeros(n, np.float32)
    if with_cv: out[f"{prefix}_gap_cv"] = np.zeros(n, np.float32)
    for a, b in zip(starts, ends):
        tt = t[a:b]; cc = cnt[a:b]; pref = np.r_[0.0, np.cumsum(cc, dtype=np.float64)]
        ex_pref = np.r_[0.0, np.cumsum(extra[a:b], dtype=np.float64)] if extra is not None else None
        l15 = l60 = 0; streak_run = 0
        for i in range(b - a):
            ti = tt[i]
            while l15 < i and ti - tt[l15] > 15: l15 += 1
            while l60 < i and ti - tt[l60] > 60: l60 += 1
            gi = a + i
            out[f"{prefix}_prev15_count"][gi] = pref[i] - pref[l15]
            out[f"{prefix}_prev15_windows"][gi] = i - l15
            out[f"{prefix}_prev60_count"][gi] = pref[i] - pref[l60]
            out[f"{prefix}_prev60_windows"][gi] = i - l60
            if ex_pref is not None: out[f"{prefix}_prev15_extra_sum"][gi] = ex_pref[i] - ex_pref[l15]
            if i > 0:
                gap = int(tt[i] - tt[i - 1]); out[f"{prefix}_last_gap"][gi] = min(gap, 61)
                streak_run = streak_run + 1 if gap == 1 else 0
            out[f"{prefix}_streak"][gi] = streak_run
            if with_cv and i >= 2:
                gaps = np.diff(tt[max(0, i - 5):i + 1]).astype(np.float32); mean = float(gaps.mean())
                if mean > 0: out[f"{prefix}_gap_cv"][gi] = float(gaps.std() / mean)
    df = df.copy()
    for k, v in out.items(): df[k] = v
    return df[["window_1min"] + key_cols + list(out)]

ss = keys.groupby(["window_1min", "Source IP", "service"], observed=True).size().rename("n").reset_index()
ds = keys.groupby(["window_1min", "Destination IP", "service"], observed=True).agg(n=("Source IP", "size"), src_unique=("Source IP", "nunique")).reset_index()
sd = keys.groupby(["window_1min", "Source IP", "Destination IP"], observed=True).size().rename("n").reset_index()
sh = keys.groupby(["window_1min", "Source IP"], observed=True).size().rename("n").reset_index()
print("groups", len(ss), len(ds), len(sd), len(sh), flush=True)
ssf = history_features(ss, ["Source IP", "service"], "ss", with_cv=True)
dsf = history_features(ds, ["Destination IP", "service"], "ds", extra_sum_col="src_unique", with_cv=True)
sdf = history_features(sd, ["Source IP", "Destination IP"], "sd")
shf = history_features(sh, ["Source IP"], "sh")[["window_1min", "Source IP", "sh_prev15_windows", "sh_prev60_windows"]]

feat = keys.copy(); feat["window_1min"] = pd.to_datetime(feat["window"])
for h, ks in [(ssf, ["window_1min", "Source IP", "service"]), (dsf, ["window_1min", "Destination IP", "service"]),
              (sdf, ["window_1min", "Source IP", "Destination IP"]), (shf, ["window_1min", "Source IP"])]:
    feat = feat.merge(h, on=ks, how="left")
fcols = [c for c in feat.columns if c not in ["window", "Source IP", "Destination IP", "service", "window_1min"]]
assert not feat[fcols].isna().any().any(), feat[fcols].isna().sum().sort_values(ascending=False).head()
assert len(feat) == sum(int(g["flow"].num_nodes) for g in graphs)
out = feat[fcols].copy(); out["window"] = feat["window"].astype(str); out["day"] = [str(g.day) for g in graphs for _ in range(int(g["flow"].num_nodes))]
out.to_pickle(WORK / "temporal_features.pkl")
with open(WORK / "temporal_features_summary.json", "w", encoding="utf-8") as f:
    json.dump({"rows": int(len(out)), "features": fcols, "history_source": "selected mixed windows only"}, f, ensure_ascii=False, indent=1)
print("saved", WORK / "temporal_features.pkl", "features", len(fcols), flush=True)
