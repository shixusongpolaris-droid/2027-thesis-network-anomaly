# -*- coding: utf-8 -*-
import os, sys, json, copy, time
sys.path.insert(0, r"D:\工作区\_pylibs")
sys.path.insert(1, r"D:\工作区\_pylibs_pyg")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from torch_geometric.nn import HeteroConv, GATConv

BASE = r"D:\工作区\datasets\experiments"
WD = os.path.join(BASE, "window_graphs_7class")
OUT = os.path.join(BASE, "seven_class_seeds")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)

CLASSES = ["Normal", "Scan", "DoS", "DDoS", "BruteForce", "WebAttack", "Botnet"]
SEEDS = [42, 2027, 3407]

graphs = torch.load(os.path.join(WD, "seven_window_graphs.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split_7class.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
train_g = [g for g in graphs if split_map[g.window] == "train"]
val_g = [g for g in graphs if split_map[g.window] == "val"]
test_g = [g for g in graphs if split_map[g.window] == "test"]
edge_types = graphs[0].edge_types
print("graphs", len(train_g), len(val_g), len(test_g), flush=True)


class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=7):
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
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for g in gs:
            p = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            ys.append(g["flow"].y.cpu().numpy()); ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)


def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(7)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(7)},
            "confusion": confusion_matrix(y, pred, labels=list(range(7))).tolist()}


def train_gnn(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = HeteroGAT()
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_state, best_val, best_ep, bad = None, -1, -1, 0
    t0 = time.time()
    for ep in range(1, 61):
        model.train(); total=0.0; n=0
        for g in train_g:
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            loss = loss_fn(logits, g["flow"].y)
            loss.backward(); opt.step()
            total += float(loss) * g["flow"].num_nodes; n += g["flow"].num_nodes
        yv, pv = collect(model, val_g)
        vf1 = f1_score(yv, pv.argmax(1), average="macro", zero_division=0)
        if vf1 > best_val + 1e-5:
            best_val, best_ep, bad = vf1, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= 6:
            break
    model.load_state_dict(best_state)
    yt, pt = collect(model, test_g)
    m = met(yt, pt)
    m["best_epoch"] = best_ep; m["best_val_macro_f1"] = float(best_val)
    m["seed"] = seed; m["seconds"] = round(time.time()-t0, 1)
    return m, model


Xtr = torch.cat([g["flow"].x for g in train_g], dim=0).numpy().astype(np.float32)
ytr = np.concatenate([g["flow"].y.numpy() for g in train_g])
Xte = torch.cat([g["flow"].x for g in test_g], dim=0).numpy().astype(np.float32)
yte = np.concatenate([g["flow"].y.numpy() for g in test_g])
cnt = np.bincount(ytr, minlength=7).astype(float)
w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()


def run_xgb(seed, weighted):
    wt = w[ytr] if weighted else None
    dtr = xgb.DMatrix(Xtr, label=ytr, weight=wt, nthread=4)
    dte = xgb.DMatrix(Xte, label=yte, nthread=4)
    params = {"objective": "multi:softprob", "num_class": 7, "eval_metric": "mlogloss",
              "max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": seed}
    b = xgb.train(params, dtr, num_boost_round=200)
    p = b.predict(dte)
    m = met(yte, p)
    m["seed"] = seed; m["class_weight"] = bool(weighted)
    return m, b

all_res = {"seeds": SEEDS, "classes": CLASSES, "runs": {}}
for seed in SEEDS:
    print("SEED", seed, flush=True)
    m, model = train_gnn(seed)
    all_res["runs"].setdefault("gat_plain", []).append(m)
    torch.save(model.state_dict(), os.path.join(OUT, f"gat_plain_seed{seed}.pt"))
    print("gat", seed, round(m["macro_f1"],4), flush=True)

    m, b = run_xgb(seed, False)
    all_res["runs"].setdefault("xgb_plain", []).append(m)
    b.save_model(os.path.join(OUT, f"xgb_plain_seed{seed}.json"))
    print("xgb_plain", seed, round(m["macro_f1"],4), flush=True)

    m, b = run_xgb(seed, True)
    all_res["runs"].setdefault("xgb_weighted", []).append(m)
    b.save_model(os.path.join(OUT, f"xgb_weighted_seed{seed}.json"))
    print("xgb_weighted", seed, round(m["macro_f1"],4), flush=True)

json.dump(all_res, open(os.path.join(OUT, "seven_class_seeds_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# aggregate
rows = []
for model, runs in all_res["runs"].items():
    row = {"model": model}
    for metric in ["accuracy", "macro_f1"]:
        vals = np.array([r[metric] for r in runs], dtype=float)
        row[metric + "_mean"] = float(vals.mean()); row[metric + "_std"] = float(vals.std(ddof=1))
    for cls in CLASSES:
        vals = np.array([r["per_class"][cls]["f1"] for r in runs], dtype=float)
        row[cls + "_f1_mean"] = float(vals.mean()); row[cls + "_f1_std"] = float(vals.std(ddof=1))
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(OUT, "seven_class_seed_summary.csv"), index=False)
print(summary.to_string(index=False))
print("saved", OUT)
