# -*- coding: utf-8 -*-
import os, sys, json, time, copy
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
OUT = os.path.join(BASE, "seven_class")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)

CLASSES = ["Normal", "Scan", "DoS", "DDoS", "BruteForce", "WebAttack", "Botnet"]
C2I = {c: i for i, c in enumerate(CLASSES)}

graphs = torch.load(os.path.join(WD, "seven_window_graphs.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split_7class.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
train_g = [g for g in graphs if split_map[g.window] == "train"]
val_g = [g for g in graphs if split_map[g.window] == "val"]
test_g = [g for g in graphs if split_map[g.window] == "test"]
edge_types = graphs[0].edge_types
print("graphs", len(train_g), len(val_g), len(test_g), flush=True)

def counts(gs):
    y = np.concatenate([g["flow"].y.numpy() for g in gs])
    return {CLASSES[i]: int((y == i).sum()) for i in range(7)}

for sp, gs in [("train", train_g), ("val", val_g), ("test", test_g)]:
    print(sp, "flows", int(sum(g["flow"].num_nodes for g in gs)), "counts", counts(gs), flush=True)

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


def train_gnn(use_class_weight, epochs=50, patience=6):
    torch.manual_seed(42); np.random.seed(42)
    model = HeteroGAT()
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    ytr = np.concatenate([g["flow"].y.numpy() for g in train_g])
    cnt = np.bincount(ytr, minlength=7).astype(float)
    cw = None
    if use_class_weight:
        w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()
        cw = torch.tensor(w, dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=cw)
    best_state, best_val, best_ep, bad = None, -1, -1, 0
    for ep in range(1, epochs + 1):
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
        if ep == 1 or ep % 10 == 0:
            print("GAT", "weighted" if use_class_weight else "plain", "ep", ep, "loss", round(total/n,4), "val_f1", round(float(vf1),4), "best", round(float(best_val),4), flush=True)
        if bad >= patience:
            print("early stop", ep, flush=True); break
    model.load_state_dict(best_state)
    yt, pt = collect(model, test_g)
    m = met(yt, pt)
    m["best_epoch"] = best_ep
    m["best_val_macro_f1"] = float(best_val)
    m["class_weight"] = bool(use_class_weight)
    return m, model, yt, pt

results = {"classes": CLASSES, "graphs": {"train": len(train_g), "val": len(val_g), "test": len(test_g)},
           "counts": {"train": counts(train_g), "val": counts(val_g), "test": counts(test_g)}}
preds = []
for weighted in [False, True]:
    m, model, yt, pt = train_gnn(weighted)
    key = "gat_weighted" if weighted else "gat_plain"
    results[key] = m
    torch.save(model.state_dict(), os.path.join(OUT, f"{key}.pt"))
    preds.append(pd.DataFrame({"y": yt, f"p_{key}": pt.argmax(1), f"prob_{key}": pt.max(1)}))

# XGBoost on the same graphs (standardized flow features from graph)
Xtr = torch.cat([g["flow"].x for g in train_g], dim=0).numpy().astype(np.float32)
ytr = np.concatenate([g["flow"].y.numpy() for g in train_g])
Xte = torch.cat([g["flow"].x for g in test_g], dim=0).numpy().astype(np.float32)
yte = np.concatenate([g["flow"].y.numpy() for g in test_g])
cnt = np.bincount(ytr, minlength=7).astype(float)
w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()

def run_xgb(weighted):
    wt = w[ytr] if weighted else None
    dtr = xgb.DMatrix(Xtr, label=ytr, weight=wt, nthread=4)
    dte = xgb.DMatrix(Xte, label=yte, nthread=4)
    params = {"objective": "multi:softprob", "num_class": 7, "eval_metric": "mlogloss",
              "max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": 42}
    b = xgb.train(params, dtr, num_boost_round=200)
    p = b.predict(dte)
    m = met(yte, p)
    m["class_weight"] = bool(weighted)
    return m, b, p

for weighted in [False, True]:
    m, b, p = run_xgb(weighted)
    key = "xgb_weighted" if weighted else "xgb_plain"
    results[key] = m
    b.save_model(os.path.join(OUT, f"{key}.json"))
    preds.append(pd.DataFrame({"y": yte, f"p_{key}": p.argmax(1), f"prob_{key}": p.max(1)}))

json.dump(results, open(os.path.join(OUT, "seven_class_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
rows=[]
for k in ["gat_plain","gat_weighted","xgb_plain","xgb_weighted"]:
    v=results[k]
    rows.append({"model":k,"accuracy":v["accuracy"],"macro_f1":v["macro_f1"],
                 "normal_f1":v["per_class"]["Normal"]["f1"],"scan_f1":v["per_class"]["Scan"]["f1"],
                 "dos_f1":v["per_class"]["DoS"]["f1"],"ddos_f1":v["per_class"]["DDoS"]["f1"],
                 "bruteforce_f1":v["per_class"]["BruteForce"]["f1"],"webattack_f1":v["per_class"]["WebAttack"]["f1"],
                 "botnet_f1":v["per_class"]["Botnet"]["f1"]})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "seven_class_comparison.csv"), index=False)
print(json.dumps(results, ensure_ascii=False, indent=1))
print("saved", OUT)
