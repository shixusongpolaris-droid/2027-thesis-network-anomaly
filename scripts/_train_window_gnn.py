# -*- coding: utf-8 -*-
import os, sys, json, time, copy
sys.path.insert(0, r"D:\工作区\_pylibs")
sys.path.insert(1, r"D:\工作区\_pylibs_pyg")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support, confusion_matrix

from torch_geometric.nn import HeteroConv, SAGEConv, GATConv

BASE = r"D:\工作区\datasets\experiments"
WD = os.path.join(BASE, "window_graphs")
OUT = os.path.join(BASE, "window_gnn")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)

graphs = torch.load(os.path.join(WD, "friday_window_graphs.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
train_g = [g for g in graphs if split_map[g.window] == "train"]
val_g = [g for g in graphs if split_map[g.window] == "val"]
test_g = [g for g in graphs if split_map[g.window] == "test"]
print("graphs", len(train_g), len(val_g), len(test_g), flush=True)
for name, gs in [("train", train_g), ("val", val_g), ("test", test_g)]:
    pos = int(sum(int((g["flow"].y == 1).sum()) for g in gs))
    neg = int(sum(int((g["flow"].y == 0).sum()) for g in gs))
    print(name, "flows", pos + neg, "pos", pos, "neg", neg, flush=True)

edge_types = graphs[0].edge_types
print("edge types", edge_types, flush=True)

class HeteroSAGE(torch.nn.Module):
    def __init__(self, hidden=64, dropout=0.3):
        super().__init__()
        self.conv1 = HeteroConv({et: SAGEConv((-1, -1), hidden) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: SAGEConv((-1, -1), hidden) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.relu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.relu(v) for k, v in x.items()}
        return self.lin(x["flow"]).view(-1)


class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3):
        super().__init__()
        self.conv1 = HeteroConv({
            et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2)
            for et in edge_types
        }, aggr="sum")
        self.conv2 = HeteroConv({
            et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2)
            for et in edge_types
        }, aggr="sum")
        self.lin = torch.nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"]).view(-1)


def collect(model, gs):
    model.eval()
    ys, ps, ws = [], [], []
    with torch.no_grad():
        for g in gs:
            logits = model(g.x_dict, g.edge_index_dict)
            p = torch.sigmoid(logits).cpu().numpy()
            y = g["flow"].y.cpu().numpy()
            ys.append(y); ps.append(p); ws.append(np.full(len(y), g.window, dtype=object))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ws)


def metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {
        "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(pr), "recall": float(rc), "f1": float(f1),
        "confusion": confusion_matrix(y, pred).tolist(),
    }


def train_model(model, name, epochs=80, patience=10, lr=0.005, weight_decay=1e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos = sum(int((g["flow"].y == 1).sum()) for g in train_g)
    neg = sum(int((g["flow"].y == 0).sum()) for g in train_g)
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_state, best_val, best_ep, bad = None, -1, -1, 0
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for g in train_g:
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            loss = loss_fn(logits, g["flow"].y.float())
            loss.backward()
            opt.step()
            total += float(loss) * g["flow"].num_nodes
        yv, pv, _ = collect(model, val_g)
        vauc = roc_auc_score(yv, pv)
        if vauc > best_val + 1e-5:
            best_val, best_ep, bad = vauc, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            print(name, "ep", ep, "loss", round(total / sum(g["flow"].num_nodes for g in train_g), 4),
                  "val_auc", round(float(vauc), 4), "best", round(float(best_val), 4), flush=True)
        if bad >= patience:
            print(name, "early stop", ep, flush=True)
            break
    model.load_state_dict(best_state)
    yt, pt, wt = collect(model, test_g)
    m = metrics(yt, pt)
    m["best_epoch"] = best_ep
    m["best_val_auc"] = float(best_val)
    m["pos_weight"] = float(pos_weight)
    return m, yt, pt, wt


results = {
    "graphs": {"train": len(train_g), "val": len(val_g), "test": len(test_g)},
    "flows": {"train": int(sum(g["flow"].num_nodes for g in train_g)),
              "val": int(sum(g["flow"].num_nodes for g in val_g)),
              "test": int(sum(g["flow"].num_nodes for g in test_g))},
}
all_pred = []

for name, cls in [("sage", HeteroSAGE), ("gat", HeteroGAT)]:
    model = cls()
    t0 = time.time()
    m, yt, pt, wt = train_model(model, name.upper())
    m["seconds"] = round(time.time() - t0, 1)
    results[name] = m
    torch.save(model.state_dict(), os.path.join(OUT, f"hetero_{name}_window.pt"))
    all_pred.append(pd.DataFrame({"window": wt, "y": yt, f"p_{name}": pt}))

# XGBoost same window split
import xgboost as xgb
meta = json.load(open(r"D:\工作区\datasets\CICIDS2017_clean\clean_summary.json", encoding="utf-8"))
feats = [c for c in meta["features"] if c != "hour"]
df = pd.read_csv(os.path.join(BASE, "friday_features.csv.gz"), low_memory=False)
df["window_1min"] = pd.to_datetime(df["window_1min"])
df["window"] = df["window_1min"].astype(str)
train_rows = df[df["window"].isin(split_map.keys()) & df["window"].map(split_map).eq("train")]
test_rows = df[df["window"].isin(split_map.keys()) & df["window"].map(split_map).eq("test")]
print("xgb rows", len(train_rows), len(test_rows), flush=True)
dtr = xgb.DMatrix(train_rows[feats].to_numpy(np.float32), label=train_rows["is_attack"].to_numpy(np.int64), nthread=4)
dte = xgb.DMatrix(test_rows[feats].to_numpy(np.float32), label=test_rows["is_attack"].to_numpy(np.int64), nthread=4)
params = {"objective": "binary:logistic", "eval_metric": "auc", "max_depth": 6,
          "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
          "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
          "nthread": 4, "seed": 42}
t0 = time.time()
bst = xgb.train(params, dtr, num_boost_round=160)
p_xgb = bst.predict(dte)
m = metrics(test_rows["is_attack"].to_numpy(np.int64), p_xgb)
m["seconds"] = round(time.time() - t0, 1)
results["xgb"] = m
bst.save_model(os.path.join(OUT, "xgb_window.json"))
all_pred.append(pd.DataFrame({"window": test_rows["window"].to_numpy(), "y": test_rows["is_attack"].to_numpy(), "p_xgb": p_xgb}))

with open(os.path.join(OUT, "window_gnn_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)

# Merge GNN predictions: same test graphs, same row order.
pred = pd.DataFrame({
    "window": all_pred[0]["window"].to_numpy(),
    "y": all_pred[0]["y"].to_numpy(),
    "p_sage": all_pred[0]["p_sage"].to_numpy(),
    "p_gat": all_pred[1]["p_gat"].to_numpy(),
})
pred.to_csv(os.path.join(OUT, "window_predictions.csv"), index=False)
pd.DataFrame({
    "window": test_rows["window"].to_numpy(),
    "y": test_rows["is_attack"].to_numpy(),
    "p_xgb": p_xgb,
}).to_csv(os.path.join(OUT, "xgb_window_predictions.csv"), index=False)

print(json.dumps(results, ensure_ascii=False, indent=1))
print("saved", OUT)
