# -*- coding: utf-8 -*-
"""Six-class GAT with the 16 graph-structure descriptors.

Uses the same split as the six-class main experiment and the same 3 seeds.
The structure descriptors are computed from graph edges by
scripts/_graph_structure_probe.py; they do not use label information.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

torch.set_num_threads(4)
WD = Path(EXPERIMENTS) / "window_graphs_6class"
PROBE_DIR = Path(EXPERIMENTS) / "window_graphs_7class"
OUT = Path(EXPERIMENTS) / "six_class_struct_gat"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
SEEDS = [42, 2027, 3407]

probe = pd.read_pickle(PROBE_DIR / "graph_structure_features.pkl")
STRUCT_COLS = list(range(16))
assert len(probe) == 731174
graphs = torch.load(WD / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(WD / "window_split_6class.csv")
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
train_mask = probe["split"].eq("train").to_numpy()
Xstruct = probe[STRUCT_COLS].to_numpy(dtype=np.float32)
mu = Xstruct[train_mask].mean(0)
sd = Xstruct[train_mask].std(0); sd[sd < 1e-6] = 1.0
Xstruct = np.clip((Xstruct - mu) / sd, -20, 20).astype(np.float32)

offset = 0
for g in graphs:
    n = int(g["flow"].num_nodes)
    part = probe.iloc[offset:offset + n]
    assert (part["window"].astype(str).to_numpy() == np.repeat(str(g.window), n)).all()
    assert (part["y"].to_numpy() == g["flow"].y7.numpy()).all()
    g["flow"].x = torch.cat([g["flow"].x, torch.tensor(Xstruct[offset:offset + n])], dim=1)
    offset += n
assert offset == len(probe)

train_g = [g for g in graphs if split_map[str(g.window)] == "train"]
val_g = [g for g in graphs if split_map[str(g.window)] == "val"]
test_g = [g for g in graphs if split_map[str(g.window)] == "test"]
edge_types = graphs[0].edge_types
print("graphs", len(train_g), len(val_g), len(test_g),
      "flow_feat_dim", graphs[0]["flow"].x.shape[1], flush=True)


class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=6):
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


def collect(model, gs):
    model.eval(); ys = []; ps = []
    with torch.no_grad():
        for g in gs:
            p = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            ys.append(g["flow"].y.cpu().numpy()); ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)


def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(6)), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(6)},
        "confusion": confusion_matrix(y, pred, labels=list(range(6))).tolist(),
    }


all_res = {"seeds": SEEDS, "classes": CLASSES, "feature_dim": int(graphs[0]["flow"].x.shape[1]), "runs": []}
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    model = HeteroGAT()
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_state, best_val, best_ep, bad = None, -1.0, -1, 0
    for ep in range(1, 61):
        model.train(); total = 0.0; n = 0
        for g in train_g:
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            loss = loss_fn(logits, g["flow"].y)
            loss.backward(); opt.step()
            total += float(loss.detach()) * g["flow"].num_nodes; n += g["flow"].num_nodes
        yv, pv = collect(model, val_g)
        vf1 = float(f1_score(yv, pv.argmax(1), average="macro", zero_division=0))
        if vf1 > best_val + 1e-5:
            best_val, best_ep, bad = vf1, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            print("seed", seed, "ep", ep, "loss", round(total / n, 4),
                  "val_f1", round(vf1, 4), "best", round(best_val, 4), flush=True)
        if bad >= 6:
            print("early stop", seed, ep, flush=True)
            break
    model.load_state_dict(best_state)
    yt, pt = collect(model, test_g)
    m = met(yt, pt)
    m["seed"] = seed; m["best_epoch"] = best_ep; m["best_val_macro_f1"] = float(best_val)
    all_res["runs"].append(m)
    torch.save(model.state_dict(), OUT / f"struct_gat_seed{seed}.pt")
    print("STRUCT6 GAT", seed, "acc", round(m["accuracy"], 4), "macro", round(m["macro_f1"], 4), flush=True)

with open(OUT / "six_class_struct_gat_metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=1)

rows = []
for r in all_res["runs"]:
    rows.append({
        "model": "gat_plain_structure",
        "seed": r["seed"],
        "accuracy": r["accuracy"],
        "macro_f1": r["macro_f1"],
        **{f"{c}_f1": r["per_class"][c]["f1"] for c in CLASSES},
    })
pd.DataFrame(rows).to_csv(OUT / "six_class_struct_gat_runs.csv", index=False)
summary = pd.DataFrame(rows).drop(columns=["seed"]).groupby("model").agg(["mean", "std"])
summary.columns = ["_".join([a, b]) for a, b in summary.columns]
summary.reset_index().to_csv(OUT / "six_class_struct_gat_summary.csv", index=False)
print(summary.round(4).to_string(), flush=True)
print("saved", OUT, flush=True)
