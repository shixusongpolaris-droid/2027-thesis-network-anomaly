# -*- coding: utf-8 -*-
"""Time-expanded six-class GAT + existing 23 causal temporal features appended to current flows.

Previous-window flow nodes get zero temporal feature padding; current-window flows get
the same temporal features as the temporal-feature baseline (standardized on train).
"""
import copy, json, os
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.nn import HeteroConv, GATConv
from _paths import EXPERIMENTS

torch.set_num_threads(4)
WD = Path(EXPERIMENTS) / "timeexpanded_6class"
ORIG = Path(EXPERIMENTS) / "window_graphs_6class"
FEAT = Path(EXPERIMENTS) / "window_graphs_7class"
OUT = Path(EXPERIMENTS) / "six_class_timeexpanded_temporal_gat"; OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
SEEDS = [int(x) for x in os.environ.get("THESIS_SEEDS", "42,2027,3407").split(",") if x.strip()]
graphs = torch.load(WD / "timeexpanded_window_graphs.pt", weights_only=False)
orig_graphs = torch.load(ORIG / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(ORIG / "window_split_6class.csv"); split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
# temporal feature scaling exactly as in _train_6class_temporal_gat.py
tf = pd.read_pickle(FEAT / "temporal_features.pkl"); TCOLS = [c for c in tf.columns if c != "window"]
T = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if any(x in c for x in ["count", "windows", "extra_sum", "streak"])]
T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0))
train_row_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in orig_graphs])
mu = T[train_row_mask].mean(0); sd = T[train_row_mask].std(0); sd[sd < 1e-6] = 1.0
T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
assert len(T) == sum(int(g.cur_flows) for g in graphs), (len(T), sum(int(g.cur_flows) for g in graphs))
# offsets of each original window in T (original graphs are sorted chronologically)
row_off = {}; o = 0
for g in orig_graphs:
    row_off[str(g.window)] = o; o += int(g["flow"].num_nodes)
assert o == len(T)
# append T to both previous-window and current-window flow nodes
off = 0
for g in graphs:
    n = int(g["flow"].num_nodes); nc = int(g.cur_flows); npv = n - nc
    tcur = torch.tensor(T[off:off + nc])
    if npv > 0:
        po = row_off[str(g.prev_window)]; tprev = torch.tensor(T[po:po + npv])
        tcat = torch.cat([tprev, tcur], 0)
    else:
        tcat = tcur
    g["flow"].x = torch.cat([g["flow"].x, tcat], 1)
    off += nc
assert off == len(T)
train_g = [g for g in graphs if g.split == "train"]; val_g = [g for g in graphs if g.split == "val"]; test_g = [g for g in graphs if g.split == "test"]
edge_types = graphs[0].edge_types
print("graphs", len(graphs), "train/val/test", len(train_g), len(val_g), len(test_g), "flow_dim", graphs[0]["flow"].x.shape[1], flush=True)

class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, xd, ed):
        x = self.conv1(xd, ed); x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed); x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])

def collect(model, gs):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for g in gs:
            p = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            y = g["flow"].y.cpu().numpy(); m = y >= 0
            ys.append(y[m]); ps.append(p[m])
    return np.concatenate(ys), np.concatenate(ps)

def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(6)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(6)},
            "confusion": confusion_matrix(y, pred, labels=list(range(6))).tolist()}

all_res = {"tag": "timeexpanded_temporal", "feature_dim": int(graphs[0]["flow"].x.shape[1]), "seeds": SEEDS, "classes": CLASSES, "runs": []}
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    model = HeteroGAT(); opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4); loss_fn = torch.nn.CrossEntropyLoss()
    best_state, best_val, best_ep, bad = None, -1.0, -1, 0
    for ep in range(1, 61):
        model.train(); total=0.0; n=0
        for g in train_g:
            opt.zero_grad(); logits = model(g.x_dict, g.edge_index_dict); y = g["flow"].y; mask = y >= 0
            loss = loss_fn(logits[mask], y[mask]); loss.backward(); opt.step()
            total += float(loss.detach()) * int(mask.sum()); n += int(mask.sum())
        yv, pv = collect(model, val_g); vf1 = float(f1_score(yv, pv.argmax(1), average="macro", zero_division=0))
        if vf1 > best_val + 1e-5:
            best_val, best_ep, bad = vf1, ep, 0; best_state = copy.deepcopy(model.state_dict())
        else: bad += 1
        if ep == 1 or ep % 5 == 0:
            print("te_temporal seed", seed, "ep", ep, "loss", round(total / n, 4), "val_f1", round(vf1, 4), "best", round(best_val, 4), flush=True)
        if bad >= 6:
            print("early stop", seed, ep, flush=True); break
    model.load_state_dict(best_state); yt, pt = collect(model, test_g); m = met(yt, pt)
    m["seed"] = seed; m["best_epoch"] = best_ep; m["best_val_macro_f1"] = float(best_val)
    all_res["runs"].append(m); torch.save(model.state_dict(), OUT / f"gat_seed{seed}.pt")
    print("RESULT", seed, round(m["accuracy"], 4), round(m["macro_f1"], 4), flush=True)
with open(OUT / "metrics.json", "w", encoding="utf-8") as f: json.dump(all_res, f, ensure_ascii=False, indent=1)
rows = [{"model": "timeexpanded_temporal", "seed": r["seed"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], **{f"{c}_f1": r["per_class"][c]["f1"] for c in CLASSES}} for r in all_res["runs"]]
pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
print(pd.DataFrame(rows)[["seed","accuracy","macro_f1"]].round(4).to_string(index=False), flush=True)
print("saved", OUT, flush=True)
