# -*- coding: utf-8 -*-
"""Explicit temporal edges: current window flow graph + previous-window host/service copies.

For each current window t, add a copy of previous-window host/service nodes that also
exist in t, with directed temporal edges host_prev -> host_cur and service_prev -> service_cur.
No previous-window flow nodes are included (lighter than time-expanded flow merging).
"""
import copy, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from _paths import EXPERIMENTS

SRC = Path(EXPERIMENTS) / "window_graphs_6class"
OUT = Path(EXPERIMENTS) / "temporal_edges_6class"; OUT.mkdir(parents=True, exist_ok=True)
gs = torch.load(SRC / "six_window_graphs.pt", weights_only=False)
sp = pd.read_csv(SRC / "window_split_6class.csv"); sp["window_1min"] = pd.to_datetime(sp.window_1min)
split_map = {str(r.window_1min): r.split for r in sp.itertuples()}
t = pd.to_datetime([str(g.window) for g in gs]); order = np.argsort(t.values)
print("graphs", len(gs), flush=True)

def build(cur, prev=None):
    Hc, Sc = len(cur.host_ips), len(cur.service_keys)
    hx = [cur["host"].x]; sx = [cur["service"].x]
    h_prev_edges = []; s_prev_edges = []
    if prev is not None:
        cur_h = {str(x): i for i, x in enumerate(cur.host_ips)}
        cur_s = {str(x): i for i, x in enumerate(cur.service_keys)}
        add_h = []
        for i, key in enumerate(prev.host_ips):
            k = str(key)
            if k in cur_h:
                add_h.append(i); h_prev_edges.append((Hc - 0, cur_h[k]))  # placeholder below
        # recompute with actual copy indices
        h_prev_edges = []
        base = Hc
        for j, i in enumerate(add_h):
            h_prev_edges.append((base + j, cur_h[str(prev.host_ips[i])]))
        if add_h:
            hx.append(prev["host"].x[torch.tensor(add_h, dtype=torch.long)])
        add_s = []
        for i, key in enumerate(prev.service_keys):
            k = str(key)
            if k in cur_s:
                add_s.append(i)
        s_prev_edges = []
        sbase = Sc
        for j, i in enumerate(add_s):
            s_prev_edges.append((sbase + j, cur_s[str(prev.service_keys[i])]))
        if add_s:
            sx.append(prev["service"].x[torch.tensor(add_s, dtype=torch.long)])
    d = HeteroData()
    d["flow"].x = cur["flow"].x.clone(); d["flow"].y = cur["flow"].y.long()
    d["host"].x = torch.cat(hx, 0); d["service"].x = torch.cat(sx, 0)
    d["flow", "to", "host"].edge_index = cur["flow", "to", "host"].edge_index.clone()
    d["flow", "to", "service"].edge_index = cur["flow", "to", "service"].edge_index.clone()
    d = ToUndirected()(d)
    # directed temporal edges, previous copy -> current node (only forward)
    if h_prev_edges:
        d["host", "prev", "host"].edge_index = torch.tensor(h_prev_edges, dtype=torch.long).t().contiguous()
    else:
        d["host", "prev", "host"].edge_index = torch.empty((2, 0), dtype=torch.long)
    if s_prev_edges:
        d["service", "prev", "service"].edge_index = torch.tensor(s_prev_edges, dtype=torch.long).t().contiguous()
    else:
        d["service", "prev", "service"].edge_index = torch.empty((2, 0), dtype=torch.long)
    d.window = str(cur.window); d.split = split_map[str(cur.window)]
    d.prev_used = prev is not None; d.prev_window = str(prev.window) if prev is not None else ""
    d.n_cur_host = Hc; d.n_cur_service = Sc; d.n_prev_host = len(h_prev_edges); d.n_prev_service = len(s_prev_edges)
    return d

out = []
for pos, idx in enumerate(order):
    cur = gs[idx]; prev = None
    if pos > 0:
        gap = (t[idx] - t[order[pos - 1]]).total_seconds() / 60
        if gap <= 5.0:
            prev = gs[order[pos - 1]]
    out.append(build(cur, prev))
# validate: same edge types; current flow y all present; temporal edges causal; print summary
etypes = out[0].edge_types
for d in out:
    assert d.edge_types == etypes, (d.edge_types, etypes)
    assert int(d["flow"].num_nodes) == int(d["flow"].y.numel())
    for et in [("host", "prev", "host"), ("service", "prev", "service")]:
        ei = d[et].edge_index
        if ei.numel():
            assert ei[0].min() >= 0 and ei[1].max() < (d.n_cur_host if et[0] == "host" else d.n_cur_service)
torch.save(out, OUT / "temporal_edges_window_graphs.pt")
summary = {"n": len(out), "with_prev": int(sum(int(d.prev_used) for d in out)),
           "split_counts": {s: int(sum(1 for d in out if d.split == s)) for s in ["train", "val", "test"]},
           "edge_types": [list(x) for x in etypes],
           "temporal_host_edges": int(sum(int(d["host", "prev", "host"].edge_index.shape[1]) for d in out)),
           "temporal_service_edges": int(sum(int(d["service", "prev", "service"].edge_index.shape[1]) for d in out)),
           "flows_by_split": {s: int(sum(int(d["flow"].num_nodes) for d in out if d.split == s)) for s in ["train", "val", "test"]}}
with open(OUT / "summary.json", "w") as f: json.dump(summary, f, indent=1)
print(summary, flush=True)
