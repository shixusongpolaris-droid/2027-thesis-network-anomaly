# -*- coding: utf-8 -*-
"""Build 3-snapshot (current + up to 2 preceding contiguous) time-expanded six-class graphs."""
import copy, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from _paths import EXPERIMENTS

SRC = Path(EXPERIMENTS) / "window_graphs_6class"
K = int(__import__("os").environ.get("K_PREV", "2"))
OUT = Path(EXPERIMENTS) / f"timeexpanded{K}_6class"; OUT.mkdir(parents=True, exist_ok=True)
gs = torch.load(SRC / "six_window_graphs.pt", weights_only=False)
sp = pd.read_csv(SRC / "window_split_6class.csv"); sp["window_1min"] = pd.to_datetime(sp.window_1min)
split_map = {str(r.window_1min): r.split for r in sp.itertuples()}
t = pd.to_datetime([str(g.window) for g in gs]); order = np.argsort(t.values)
print("graphs", len(gs), "K", K, flush=True)

def merge_windows(ctx, cur):
    # contexts in chronological order, current last
    wins = ctx + [cur]
    Ns = [int(g["flow"].num_nodes) for g in wins]
    hosts = list(dict.fromkeys([str(x) for g in wins for x in g.host_ips]))
    svcs = list(dict.fromkeys([str(x) for g in wins for x in g.service_keys]))
    hmap = {x:i for i,x in enumerate(hosts)}; smap = {x:i for i,x in enumerate(svcs)}
    hdim = cur["host"].x.shape[1]; sdim = cur["service"].x.shape[1]
    hsum = torch.zeros((len(hosts), hdim), dtype=torch.float32); hcnt = torch.zeros(len(hosts))
    ssum = torch.zeros((len(svcs), sdim), dtype=torch.float32); scnt = torch.zeros(len(svcs))
    for g in wins:
        hi = torch.tensor([hmap[str(x)] for x in g.host_ips], dtype=torch.long); si = torch.tensor([smap[str(x)] for x in g.service_keys], dtype=torch.long)
        hsum.index_add_(0, hi, g["host"].x.float()); hcnt.index_add_(0, hi, torch.ones(len(hi)))
        ssum.index_add_(0, si, g["service"].x.float()); scnt.index_add_(0, si, torch.ones(len(si)))
    hx = hsum / hcnt.clamp_min(1).unsqueeze(1); sx = ssum / scnt.clamp_min(1).unsqueeze(1)
    he_list=[]; se_list=[]; off=0; ys=[]
    for wi,g in enumerate(wins):
        n=int(g["flow"].num_nodes); hi=torch.tensor([hmap[str(x)] for x in g.host_ips], dtype=torch.long); si=torch.tensor([smap[str(x)] for x in g.service_keys], dtype=torch.long)
        he=g["flow","to","host"].edge_index; se=g["flow","to","service"].edge_index
        he_list.append(torch.stack([he[0]+off, hi[he[1]]])); se_list.append(torch.stack([se[0]+off, si[se[1]]]))
        off += n
        ys.append(g["flow"].y.long() if wi == len(wins)-1 else torch.full((n,), -1, dtype=torch.long))
    d=HeteroData(); d["flow"].x=torch.cat([g["flow"].x for g in wins],0); d["flow"].y=torch.cat(ys,0); d["host"].x=hx; d["service"].x=sx
    d["flow","to","host"].edge_index=torch.cat(he_list,1); d["flow","to","service"].edge_index=torch.cat(se_list,1); d=ToUndirected()(d)
    d.window=str(cur.window); d.split=split_map[str(cur.window)]; d.prev_windows=[str(g.window) for g in ctx]; d.prev_used=bool(ctx); d.prev_flows=int(sum(Ns[:-1])); d.cur_flows=int(Ns[-1]); d.gap=float((pd.to_datetime(str(cur.window))-pd.to_datetime(str(wins[-2].window))).total_seconds()/60) if ctx else -1.0
    return d

out=[]
for pos, idx in enumerate(order):
    cur=gs[idx]; ctx=[]
    # walk backwards as long as each consecutive gap <= 5 min, at most K windows
    for k in range(1, K+1):
        j=pos-k
        if j < 0: break
        gap=(t[order[j+1]]-t[order[j]]).total_seconds()/60
        if gap > 5.0 or gap <= 0: break
        ctx.append(gs[order[j]])
    ctx=ctx[::-1]  # chronological
    if ctx:
        d=merge_windows(ctx,cur)
    else:
        d=copy.deepcopy(cur); d.prev_used=False; d.prev_windows=[]; d.prev_flows=0; d.cur_flows=int(cur["flow"].num_nodes); d.gap=-1.0; d.window=str(cur.window); d.split=split_map[str(cur.window)]
    out.append(d)

for d in out:
    y=d["flow"].y.numpy(); assert (y>=0).sum()==d.cur_flows and (y>=0).sum()>0
    if d.prev_used: assert (y[:d.prev_flows]==-1).all() and (y[d.prev_flows:]>=0).all()
torch.save(out, OUT / f"timeexpanded{K}_window_graphs.pt")
summary={"n":len(out),"K":K,"with_prev":int(sum(int(d.prev_used) for d in out)),"prev_count_dist":{str(k):int(sum(1 for d in out if len(d.prev_windows)==k)) for k in range(K+1)},
 "split_counts":{s:int(sum(1 for d in out if d.split==s)) for s in ["train","val","test"]},
 "flow_nodes_by_split":{s:int(sum(int(d["flow"].num_nodes) for d in out if d.split==s)) for s in ["train","val","test"]},
 "current_flow_nodes_by_split":{s:int(sum(int(d.cur_flows) for d in out if d.split==s)) for s in ["train","val","test"]}}
with open(OUT/"summary.json","w") as f: json.dump(summary,f,indent=1); print(summary,flush=True)
