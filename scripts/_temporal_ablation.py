# -*- coding: utf-8 -*-
import os, sys, json, time, copy
sys.path.insert(0, r"D:\工作区\_pylibs")
sys.path.insert(1, r"D:\工作区\_pylibs_pyg")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from torch_geometric.nn import HeteroConv, GATConv

BASE = r"D:\工作区\datasets\experiments"
WD = os.path.join(BASE, "window_graphs_4class")
OUT = os.path.join(BASE, "temporal_ablation")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)

CLASSES = ["Normal", "Scan", "DDoS", "Botnet"]
graphs = torch.load(os.path.join(WD, "friday_window_graphs_4class.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split_4class.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
for g in graphs:
    g.ts = pd.Timestamp(g.window)

def group_runs(gs):
    gs = sorted(gs, key=lambda x: x.ts)
    runs, cur = [], []
    for g in gs:
        if not cur or (g.ts - cur[-1].ts) == pd.Timedelta(minutes=1):
            cur.append(g)
        else:
            runs.append(cur); cur = [g]
    if cur:
        runs.append(cur)
    return runs

train_runs = group_runs([g for g in graphs if split_map[g.window] == "train"])
val_runs = group_runs([g for g in graphs if split_map[g.window] == "val"])
test_runs = group_runs([g for g in graphs if split_map[g.window] == "test"])
print("runs", len(train_runs), len(val_runs), len(test_runs), flush=True)
for name, runs in [("train", train_runs), ("val", val_runs), ("test", test_runs)]:
    print(name, "lengths", [len(x) for x in runs], "flows", sum(int(g["flow"].num_nodes) for x in runs for g in x), flush=True)


def combine(gs, temporal=False):
    Ns = [g["flow"].num_nodes for g in gs]
    Hs = [g["host"].num_nodes for g in gs]
    Ss = [g["service"].num_nodes for g in gs]
    N = sum(Ns); H = sum(Hs); S = sum(Ss)
    noff = np.cumsum([0] + Ns)
    hoff = np.cumsum([0] + Hs)
    soff = np.cumsum([0] + Ss)

    out = HeteroData()
    out["flow"].x = torch.cat([g["flow"].x for g in gs], dim=0)
    out["flow"].y = torch.cat([g["flow"].y for g in gs], dim=0)
    out["host"].x = torch.cat([g["host"].x for g in gs], dim=0)
    out["service"].x = torch.cat([g["service"].x for g in gs], dim=0)

    fh, fs = [], []
    for i, g in enumerate(gs):
        e = g["flow", "to", "host"].edge_index
        fh.append(torch.stack([e[0] + int(noff[i]), e[1] + int(hoff[i])]))
        e = g["flow", "to", "service"].edge_index
        fs.append(torch.stack([e[0] + int(noff[i]), e[1] + int(soff[i])]))
    out["flow", "to", "host"].edge_index = torch.cat(fh, dim=1)
    out["flow", "to", "service"].edge_index = torch.cat(fs, dim=1)

    if temporal and len(gs) > 1:
        hh, ss = [], []
        for i in range(len(gs) - 1):
            a, b = gs[i], gs[i + 1]
            amap = {ip: j for j, ip in enumerate(a.host_ips)}
            bmap = {ip: j for j, ip in enumerate(b.host_ips)}
            common = sorted(set(amap) & set(bmap))
            if common:
                ai = torch.tensor([amap[x] for x in common]) + int(hoff[i])
                bi = torch.tensor([bmap[x] for x in common]) + int(hoff[i + 1])
                hh.append(torch.stack([ai, bi]))
            amap = {k: j for j, k in enumerate(a.service_keys)}
            bmap = {k: j for j, k in enumerate(b.service_keys)}
            common = sorted(set(amap) & set(bmap))
            if common:
                ai = torch.tensor([amap[x] for x in common]) + int(soff[i])
                bi = torch.tensor([bmap[x] for x in common]) + int(soff[i + 1])
                ss.append(torch.stack([ai, bi]))
        if hh:
            out["host", "temporal", "host"].edge_index = torch.cat(hh, dim=1)
        if ss:
            out["service", "temporal", "service"].edge_index = torch.cat(ss, dim=1)

    out = ToUndirected()(out)
    out.window_start = gs[0].window
    out.window_end = gs[-1].window
    out.n_windows = len(gs)
    return out


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=32, heads=4, dropout=0.3, out=4):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout
    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


def collect(model, seqs):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for g in seqs:
            p = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            ys.append(g["flow"].y.cpu().numpy()); ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)


def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(4)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(4)},
            "confusion": confusion_matrix(y, pred, labels=list(range(4))).tolist()}


def train_variant(temporal):
    torch.manual_seed(42); np.random.seed(42)
    tr = [combine(r, temporal=temporal) for r in train_runs]
    va = [combine(r, temporal=temporal) for r in val_runs]
    te = [combine(r, temporal=temporal) for r in test_runs]
    print("variant", temporal, "seqs", len(tr), len(va), len(te), "edges", tr[0].edge_types, flush=True)
    model = HeteroGAT(tr[0].edge_types)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_state, best_val, best_ep, bad = None, -1, -1, 0
    for ep in range(1, 61):
        model.train(); total=0.0; n=0
        for g in tr:
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            loss = loss_fn(logits, g["flow"].y)
            loss.backward(); opt.step()
            total += float(loss) * g["flow"].num_nodes; n += g["flow"].num_nodes
        yv, pv = collect(model, va)
        vf1 = f1_score(yv, pv.argmax(1), average="macro", zero_division=0)
        if vf1 > best_val + 1e-5:
            best_val, best_ep, bad = vf1, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            print("temporal" if temporal else "static", "ep", ep, "loss", round(total/n,4), "val_f1", round(float(vf1),4), "best", round(float(best_val),4), flush=True)
        if bad >= 8:
            print("early stop", ep, flush=True); break
    model.load_state_dict(best_state)
    yt, pt = collect(model, te)
    m = met(yt, pt)
    m["best_epoch"] = best_ep
    m["best_val_macro_f1"] = float(best_val)
    return m, model, te

results = {"classes": CLASSES,
           "runs": {"train": len(train_runs), "val": len(val_runs), "test": len(test_runs)},
           "run_lengths": {"train": [len(x) for x in train_runs], "val": [len(x) for x in val_runs], "test": [len(x) for x in test_runs]}}
for temporal, name in [(False, "static"), (True, "temporal")]:
    m, model, te = train_variant(temporal)
    results[name] = m
    torch.save(model.state_dict(), os.path.join(OUT, f"hetero_gat_{name}.pt"))

json.dump(results, open(os.path.join(OUT, "temporal_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
rows=[]
for k in ["static","temporal"]:
    v=results[k]
    rows.append({"variant":k,"accuracy":v["accuracy"],"macro_f1":v["macro_f1"],
                 "normal_f1":v["per_class"]["Normal"]["f1"],"scan_f1":v["per_class"]["Scan"]["f1"],
                 "ddos_f1":v["per_class"]["DDoS"]["f1"],"botnet_precision":v["per_class"]["Botnet"]["precision"],
                 "botnet_recall":v["per_class"]["Botnet"]["recall"],"botnet_f1":v["per_class"]["Botnet"]["f1"]})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "temporal_comparison.csv"), index=False)
print(json.dumps(results, ensure_ascii=False, indent=1))
print("saved", OUT)
