# -*- coding: utf-8 -*-
"""Build causal cross-window persistence features for selected graph windows.

All history features for a window at minute t use only activity from windows
strictly before t.  They are computed from the full cleaned CICIDS2017
timeline, then joined back to flows in the selected window graphs.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _paths import EXPERIMENTS, CICIDS2017_CLEAN

OUT = Path(EXPERIMENTS) / "window_graphs_7class"
MIN = 60_000_000_000  # ns per minute


def _group_ids(df, keys):
    changed = df[keys].ne(df[keys].shift()).any(axis=1).to_numpy()
    return np.flatnonzero(changed), np.r_[np.flatnonzero(changed)[1:], len(df)]


def history_features(df, keys, prefix, extra_sum_col=None, with_cv=False):
    """Return per-row causal history features for one group-by key family."""
    df = df.sort_values(keys + ["window_1min"]).reset_index(drop=True)
    n = len(df)
    t = (df["window_1min"].astype("datetime64[ns]").astype("int64") // MIN).to_numpy()
    cnt = df["n"].to_numpy(dtype=np.float32)
    extra = df[extra_sum_col].to_numpy(dtype=np.float32) if extra_sum_col else None
    starts, ends = _group_ids(df, keys)

    out = {f"{prefix}_prev15_count": np.zeros(n, np.float32),
           f"{prefix}_prev15_windows": np.zeros(n, np.float32),
           f"{prefix}_prev60_count": np.zeros(n, np.float32),
           f"{prefix}_prev60_windows": np.zeros(n, np.float32),
           f"{prefix}_last_gap": np.full(n, 61.0, np.float32),
           f"{prefix}_streak": np.zeros(n, np.float32)}
    if extra is not None:
        out[f"{prefix}_prev15_extra_sum"] = np.zeros(n, np.float32)
    if with_cv:
        out[f"{prefix}_gap_cv"] = np.zeros(n, np.float32)

    for a, b in zip(starts, ends):
        tt = t[a:b]
        cc = cnt[a:b]
        pref = np.r_[0.0, np.cumsum(cc, dtype=np.float64)]
        ex_pref = np.r_[0.0, np.cumsum(extra[a:b], dtype=np.float64)] if extra is not None else None
        l15 = l60 = 0
        streak_run = 0
        # previous active minutes for interval CV
        for i in range(b - a):
            ti = tt[i]
            while l15 < i and ti - tt[l15] > 15:
                l15 += 1
            while l60 < i and ti - tt[l60] > 60:
                l60 += 1
            gi = a + i
            out[f"{prefix}_prev15_count"][gi] = pref[i] - pref[l15]
            out[f"{prefix}_prev15_windows"][gi] = i - l15
            out[f"{prefix}_prev60_count"][gi] = pref[i] - pref[l60]
            out[f"{prefix}_prev60_windows"][gi] = i - l60
            if ex_pref is not None:
                out[f"{prefix}_prev15_extra_sum"][gi] = ex_pref[i] - ex_pref[l15]
            if i > 0:
                gap = int(tt[i] - tt[i - 1])
                out[f"{prefix}_last_gap"][gi] = min(gap, 61)
                if gap == 1:
                    streak_run += 1
                else:
                    streak_run = 0
            out[f"{prefix}_streak"][gi] = streak_run
            if with_cv and i >= 2:
                gaps = np.diff(tt[max(0, i - 5):i + 1]).astype(np.float32)
                mean = float(gaps.mean())
                if mean > 0:
                    out[f"{prefix}_gap_cv"][gi] = float(gaps.std() / mean)
    df = df.copy()
    for k, v in out.items():
        df[k] = v
    return df[["window_1min"] + keys + list(out)]


print("reading cleaned flow metadata ...", flush=True)
parts = []
for p in sorted(glob.glob(str(CICIDS2017_CLEAN / "*.csv.gz"))):
    d = pd.read_csv(p, usecols=["window_1min", "Source IP", "Destination IP", "Destination Port", "Protocol"])
    parts.append(d)
flows = pd.concat(parts, ignore_index=True)
flows["window_1min"] = pd.to_datetime(flows["window_1min"])
flows["service"] = flows["Destination Port"].astype("int64").astype(str) + "|" + flows["Protocol"].astype(str)
print("flows", len(flows), "windows", flows["window_1min"].nunique(), flush=True)

# 1) source host -> service
ss = flows.groupby(["window_1min", "Source IP", "service"], observed=True).size().rename("n").reset_index()
print("src-service groups rows", len(ss), flush=True)
ssf = history_features(ss, ["Source IP", "service"], "ss", with_cv=True)

# 2) destination host -> service, with number of unique sources per window
ds = (flows.groupby(["window_1min", "Destination IP", "service"], observed=True)
      .agg(n=("Source IP", "size"), src_unique=("Source IP", "nunique")).reset_index())
print("dst-service groups rows", len(ds), flush=True)
dsf = history_features(ds, ["Destination IP", "service"], "ds",
                       extra_sum_col="src_unique", with_cv=True)

# 3) source host -> destination host
sd = flows.groupby(["window_1min", "Source IP", "Destination IP"], observed=True).size().rename("n").reset_index()
print("src-dst groups rows", len(sd), flush=True)
sdf = history_features(sd, ["Source IP", "Destination IP"], "sd")

# 4) source host activity
sh = flows.groupby(["window_1min", "Source IP"], observed=True).size().rename("n").reset_index()
shf = history_features(sh, ["Source IP"], "sh")
shf = shf[["Source IP", "window_1min", "sh_prev15_windows", "sh_prev60_windows"]]

print("joining to selected graph flows ...", flush=True)
graphs = torch.load(OUT / "seven_window_graphs.pt", weights_only=False)
flow_rows = []
for gi, g in enumerate(graphs):
    n = int(g["flow"].num_nodes)
    he = g["flow", "to", "host"].edge_index.numpy()
    se = g["flow", "to", "service"].edge_index.numpy()
    si, di = he[1, :n], he[1, n:2 * n]
    svi = se[1, :n]
    hosts = np.asarray(g.host_ips, dtype=object)
    svcs = np.asarray(g.service_keys, dtype=object)
    w = pd.Timestamp(g.window)
    flow_rows.append(pd.DataFrame({
        "window_1min": w,
        "Source IP": hosts[si],
        "Destination IP": hosts[di],
        "service": svcs[svi],
        "flow_order": np.arange(n),
    }))

flows_sel = pd.concat(flow_rows, ignore_index=True)
for h, keys in [(ssf, ["window_1min", "Source IP", "service"]),
                (dsf, ["window_1min", "Destination IP", "service"]),
                (sdf, ["window_1min", "Source IP", "Destination IP"]),
                (shf, ["window_1min", "Source IP"])]:
    flows_sel = flows_sel.merge(h, on=keys, how="left")

feature_cols = [c for c in flows_sel.columns if c not in
                ["window_1min", "Source IP", "Destination IP", "service", "flow_order"]]
assert not flows_sel[feature_cols].isna().any().any(), flows_sel[feature_cols].isna().sum().sort_values(ascending=False).head()
assert len(flows_sel) == sum(int(g["flow"].num_nodes) for g in graphs)
out = flows_sel[feature_cols].copy()
out["window"] = flows_sel["window_1min"].astype(str)
out.to_pickle(OUT / "temporal_features.pkl")
summary = {"rows": int(len(out)), "features": feature_cols}
with open(OUT / "temporal_features_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print("saved", OUT / "temporal_features.pkl", "features", len(feature_cols), flush=True)
