# -*- coding: utf-8 -*-
"""Build causal time-expanded six-class graphs: current window + previous window (gap<=5 min).

Persistent host/service entities are shared between the two windows, so earlier flows
reach current flows through shared hosts/services (message passing). Current-window
labels are the only labels; earlier-window flow labels are set to -1.
"""
import copy, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from _paths import EXPERIMENTS

SRC = Path(EXPERIMENTS) / "window_graphs_6class"
OUT = Path(EXPERIMENTS) / "timeexpanded_6class"; OUT.mkdir(parents=True, exist_ok=True)
gs = torch.load(SRC / "six_window_graphs.pt", weights_only=False)
sp = pd.read_csv(SRC / "window_split_6class.csv"); sp["window_1min"] = pd.to_datetime(sp.window_1min)
split_map = {str(r.window_1min): r.split for r in sp.itertuples()}
t = pd.to_datetime([str(g.window) for g in gs]); order = np.argsort(t.values)
print("graphs", len(gs), "sorted", [str(gs[i].window) for i in order[:2]], [str(gs[i].window) for i in order[-2:]], flush=True)

def union_map(a, b):
    uniq = list(dict.fromkeys(list(a) + list(b)))
    return uniq, {x: i for i, x in enumerate(uniq)}

def merge_prev_cur(prev, cur):
    Np = int(prev["flow"].num_nodes); Nc = int(cur["flow"].num_nodes)
    H = max(len(prev.host_ips), len(cur.host_ips), 1)
    hosts, hmap = union_map(prev.host_ips, cur.host_ips)
    svcs, smap = union_map(prev.service_keys, cur.service_keys)
    Hn, Sn = len(hosts), len(svcs)
    # mean of the two per-window standardized host/service feature vectors for shared entities
    hsum = torch.zeros((Hn, prev["host"].x.shape[1]), dtype=torch.float32); hcnt = torch.zeros(Hn)
    for g, off in [(prev, 0), (cur, 0)]:
        idx = torch.tensor([hmap[str(x)] for x in g.host_ips], dtype=torch.long)
        hsum.index_add_(0, idx, g["host"].x.float()); hcnt.index_add_(0, idx, torch.ones(len(idx)))
    hx = hsum / hcnt.clamp_min(1).unsqueeze(1)
    ssum = torch.zeros((Sn, prev["service"].x.shape[1]), dtype=torch.float32); scnt = torch.zeros(Sn)
    for g in [prev, cur]:
        idx = torch.tensor([smap[str(x)] for x in g.service_keys], dtype=torch.long)
        ssum.index_add_(0, idx, g["service"].x.float()); scnt.index_add_(0, idx, torch.ones(len(idx)))
    sx = ssum / scnt.clamp_min(1).unsqueeze(1)
    # edge remapping
    hmap_prev = torch.tensor([hmap[str(x)] for x in prev.host_ips], dtype=torch.long)
    hmap_cur = torch.tensor([hmap[str(x)] for x in cur.host_ips], dtype=torch.long)
    smap_prev = torch.tensor([smap[str(x)] for x in prev.service_keys], dtype=torch.long)
    smap_cur = torch.tensor([smap[str(x)] for x in cur.service_keys], dtype=torch.long)
    he_p = prev["flow", "to", "host"].edge_index; he_c = cur["flow", "to", "host"].edge_index
    he = torch.cat([torch.stack([he_p[0], hmap_prev[he_p[1]]]), torch.stack([he_c[0] + Np, hmap_cur[he_c[1]]])], 1)
    se_p = prev["flow", "to", "service"].edge_index; se_c = cur["flow", "to", "service"].edge_index
    se = torch.cat([torch.stack([se_p[0], smap_prev[se_p[1]]]), torch.stack([se_c[0] + Np, smap_cur[se_c[1]]])], 1)
    flow_x = torch.cat([prev["flow"].x, cur["flow"].x], 0)
    y = torch.cat([torch.full((Np,), -1, dtype=torch.long), cur["flow"].y.long()])
    d = HeteroData()
    d["flow"].x = flow_x; d["flow"].y = y
    d["host"].x = hx; d["service"].x = sx
    d["flow", "to", "host"].edge_index = he
    d["flow", "to", "service"].edge_index = se
    d = ToUndirected()(d)
    d.window = str(cur.window); d.split = split_map[str(cur.window)]; d.prev_window = str(prev.window)
    d.prev_used = True; d.prev_flows = Np; d.cur_flows = Nc; d.gap = float((pd.to_datetime(str(cur.window)) - pd.to_datetime(str(prev.window))).total_seconds() / 60)
    d.dominant = "unknown"
    return d

out = []
for pos, idx in enumerate(order):
    cur = gs[idx]
    gap = np.inf
    if pos > 0:
        gap = (t[idx] - t[order[pos-1]]).total_seconds() / 60
    if pos > 0 and gap <= 5.0:
        d = merge_prev_cur(gs[order[pos-1]], cur)
    else:
        d = copy.deepcopy(cur); d.prev_used = False; d.prev_window = ""; d.prev_flows = 0; d.cur_flows = int(cur["flow"].num_nodes); d.gap = float(gap) if np.isfinite(gap) else -1.0
        d.window = str(cur.window); d.split = split_map[str(cur.window)]
    # keep dominant for reference
    row = sp[sp.window_1min.astype(str) == str(cur.window)]
    if len(row): d.dominant = str(row.iloc[0]["dominant_6"])
    out.append(d)

# validate labels only on current part: every non-negative label corresponds to current window rows
for d in out:
    y = d["flow"].y.numpy(); assert (y >= 0).sum() == d.cur_flows and (y >= 0).sum() > 0
    if d.prev_used: assert (y[:d.prev_flows] == -1).all() and (y[d.prev_flows:] >= 0).all()
torch.save(out, OUT / "timeexpanded_window_graphs.pt")
summary = {"n": len(out), "with_prev": int(sum(int(d.prev_used) for d in out)),
 "split_counts": {s: int(sum(1 for d in out if d.split == s)) for s in ["train", "val", "test"]},
 "with_prev_by_split": {s: int(sum(1 for d in out if d.split == s and d.prev_used)) for s in ["train", "val", "test"]},
 "flow_nodes_by_split": {s: int(sum(int(d["flow"].num_nodes) for d in out if d.split == s)) for s in ["train", "val", "test"]},
 "current_flow_nodes_by_split": {s: int(sum(int(d.cur_flows) for d in out if d.split == s)) for s in ["train", "val", "test"]}}
with open(OUT / "summary.json", "w") as f: json.dump(summary, f, indent=1)
print(summary, flush=True)
print("saved", OUT, flush=True)
