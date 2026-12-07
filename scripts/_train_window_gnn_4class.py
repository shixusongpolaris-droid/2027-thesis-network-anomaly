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
from torch_geometric.nn import HeteroConv, SAGEConv, GATConv

BASE = r"D:\工作区\datasets\experiments"
WD = os.path.join(BASE, "window_graphs_4class")
OUT = os.path.join(BASE, "window_gnn_4class")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)

CLASSES = ["Normal", "Scan", "DDoS", "Botnet"]
C2I = {c: i for i, c in enumerate(CLASSES)}

graphs = torch.load(os.path.join(WD, "friday_window_graphs_4class.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split_4class.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
train_g = [g for g in graphs if split_map[g.window] == "train"]
val_g = [g for g in graphs if split_map[g.window] == "val"]
test_g = [g for g in graphs if split_map[g.window] == "test"]
edge_types = graphs[0].edge_types
print("graphs", len(train_g), len(val_g), len(test_g), flush=True)

def counts(gs):
    y = np.concatenate([g["flow"].y.numpy() for g in gs])
    return {CLASSES[i]: int((y == i).sum()) for i in range(4)}

for name, gs in [("train", train_g), ("val", val_g), ("test", test_g)]:
    print(name, "flows", int(sum(g["flow"].num_nodes for g in gs)), "counts", counts(gs), flush=True)

class HeteroSAGE(torch.nn.Module):
    def __init__(self, hidden=64, dropout=0.3, out=4):
        super().__init__()
        self.conv1 = HeteroConv({et: SAGEConv((-1, -1), hidden) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: SAGEConv((-1, -1), hidden) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout
    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.relu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.relu(v) for k, v in x.items()}
        return self.lin(x["flow"])


class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=4):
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
            logits = model(g.x_dict, g.edge_index_dict)
            p = F.softmax(logits, dim=1).cpu().numpy()
            ys.append(g["flow"].y.cpu().numpy()); ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)


def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(4)), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(4)},
        "confusion": confusion_matrix(y, pred, labels=list(range(4))).tolist(),
    }


def train_model(model, name, epochs=80, patience=10, lr=0.005, weight_decay=1e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    ytr = np.concatenate([g["flow"].y.numpy() for g in train_g])
    cnt = np.bincount(ytr, minlength=4).astype(float)
    cw = 1.0 / np.sqrt(np.maximum(cnt, 1))
    cw = cw / cw.mean()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
    best_state, best_val, best_ep, bad = None, -1, -1, 0
    for ep in range(1, epochs + 1):
        model.train(); total = 0.0
        for g in train_g:
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            loss = loss_fn(logits, g["flow"].y)
            loss.backward(); opt.step()
            total += float(loss) * g["flow"].num_nodes
        yv, pv = collect(model, val_g)
        vf1 = f1_score(yv, pv.argmax(1), average="macro", zero_division=0)
        if vf1 > best_val + 1e-5:
            best_val, best_ep, bad = vf1, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            print(name, "ep", ep, "loss", round(total / len(ytr), 4), "val_macro_f1", round(float(vf1), 4),
                  "best", round(float(best_val), 4), flush=True)
        if bad >= patience:
            print(name, "early stop", ep, flush=True); break
    model.load_state_dict(best_state)
    yt, pt = collect(model, test_g)
    m = met(yt, pt)
    m["best_epoch"] = best_ep
    m["best_val_macro_f1"] = float(best_val)
    m["class_weight"] = {CLASSES[i]: float(cw[i]) for i in range(4)}
    return m, yt, pt

results = {"classes": CLASSES,
           "graphs": {"train": len(train_g), "val": len(val_g), "test": len(test_g)},
           "counts": {"train": counts(train_g), "val": counts(val_g), "test": counts(test_g)}}
all_pred = []

for name, cls in [("sage", HeteroSAGE), ("gat", HeteroGAT)]:
    model = cls()
    t0 = time.time()
    m, yt, pt = train_model(model, name.upper())
    m["seconds"] = round(time.time() - t0, 1)
    results[name] = m
    torch.save(model.state_dict(), os.path.join(OUT, f"hetero_{name}_4class.pt"))
    all_pred.append(pd.DataFrame({"y": yt, f"p_{name}": pt.argmax(1), f"prob_{name}": pt.max(1)}))

# XGBoost 4-class with same window split
meta = json.load(open(r"D:\工作区\datasets\CICIDS2017_clean\clean_summary.json", encoding="utf-8"))
feats = [c for c in meta["features"] if c != "hour"]
df = pd.read_csv(os.path.join(BASE, "friday_features.csv.gz"), low_memory=False)
df["window_1min"] = pd.to_datetime(df["window_1min"])
df["window"] = df["window_1min"].astype(str)
df = df[df["window"].isin(split_map.keys())].copy()
df["y"] = df["label7"].map(C2I)
train_rows = df[df["window"].map(split_map).eq("train")]
test_rows = df[df["window"].map(split_map).eq("test")]
print("xgb rows", len(train_rows), len(test_rows), flush=True)
ytr = train_rows["y"].to_numpy(np.int64)
cnt = np.bincount(ytr, minlength=4).astype(float)
cw = 1.0 / np.sqrt(np.maximum(cnt, 1)); cw = cw / cw.mean()
wtr = cw[ytr]
dtr = xgb.DMatrix(train_rows[feats].to_numpy(np.float32), label=ytr, weight=wtr, nthread=4)
dte = xgb.DMatrix(test_rows[feats].to_numpy(np.float32), label=test_rows["y"].to_numpy(np.int64), nthread=4)
params = {"objective": "multi:softprob", "num_class": 4, "eval_metric": "mlogloss",
          "max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
          "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist", "nthread": 4, "seed": 42}
t0 = time.time()
bst = xgb.train(params, dtr, num_boost_round=200)
pt = bst.predict(dte)
m = met(test_rows["y"].to_numpy(np.int64), pt)
m["seconds"] = round(time.time() - t0, 1)
results["xgb"] = m
bst.save_model(os.path.join(OUT, "xgb_4class.json"))

# write predictions
pred = all_pred[0]
pred["p_gat"] = all_pred[1]["p_gat"].to_numpy()
pred["prob_gat"] = all_pred[1]["prob_gat"].to_numpy()
pred.to_csv(os.path.join(OUT, "gnn_predictions_4class.csv"), index=False)
pd.DataFrame({"window": test_rows["window"].to_numpy(), "y": test_rows["y"].to_numpy(),
              "p_xgb": pt.argmax(1), "prob_xgb": pt.max(1)}).to_csv(os.path.join(OUT, "xgb_predictions_4class.csv"), index=False)

json.dump(results, open(os.path.join(OUT, "window_gnn_4class_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(results, ensure_ascii=False, indent=1))
print("saved", OUT)
