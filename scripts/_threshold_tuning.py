# -*- coding: utf-8 -*-
import os, sys, json
sys.path.insert(0, r"D:\工作区\_pylibs")
sys.path.insert(1, r"D:\工作区\_pylibs_pyg")

import numpy as np, pandas as pd, torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from torch_geometric.nn import HeteroConv, SAGEConv, GATConv

BASE = r"D:\工作区\datasets\experiments"
WD = os.path.join(BASE, "window_graphs")
OUT = os.path.join(BASE, "window_gnn")
torch.set_num_threads(4)

graphs = torch.load(os.path.join(WD, "friday_window_graphs.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
val_g = [g for g in graphs if split_map[g.window] == "val"]
test_g = [g for g in graphs if split_map[g.window] == "test"]
edge_types = graphs[0].edge_types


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
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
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
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for g in gs:
            p = torch.sigmoid(model(g.x_dict, g.edge_index_dict)).cpu().numpy()
            ys.append(g["flow"].y.cpu().numpy()); ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)


def best_threshold(y, p):
    best = (0.5, -1)
    for t in np.linspace(0.05, 0.95, 91):
        pred = (p >= t).astype(int)
        f1 = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)[2]
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


def met(y, p, t):
    pred = (p >= t).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"threshold": float(t), "auc": float(roc_auc_score(y, p)),
            "accuracy": float(accuracy_score(y, pred)), "precision": float(pr),
            "recall": float(rc), "f1": float(f1), "confusion": confusion_matrix(y, pred).tolist()}


res = {}
for name, cls, path in [
    ("sage", HeteroSAGE, os.path.join(OUT, "hetero_sage_window.pt")),
    ("gat", HeteroGAT, os.path.join(OUT, "hetero_gat_window.pt")),
]:
    model = cls(); model.load_state_dict(torch.load(path, weights_only=True)); model.eval()
    yv, pv = collect(model, val_g)
    yt, pt = collect(model, test_g)
    t, _ = best_threshold(yv, pv)
    res[name] = {"at_0.5": met(yt, pt, 0.5), "tuned": met(yt, pt, t), "val_threshold": t,
                 "val_auc": float(roc_auc_score(yv, pv))}

# XGBoost threshold tuning
meta = json.load(open(r"D:\工作区\datasets\CICIDS2017_clean\clean_summary.json", encoding="utf-8"))
feats = [c for c in meta["features"] if c != "hour"]
df = pd.read_csv(os.path.join(BASE, "friday_features.csv.gz"), low_memory=False)
df["window_1min"] = pd.to_datetime(df["window_1min"])
df["window"] = df["window_1min"].astype(str)
val_rows = df[df["window"].map(split_map).eq("val")]
test_rows = df[df["window"].map(split_map).eq("test")]
bst = xgb.Booster(); bst.load_model(os.path.join(OUT, "xgb_window.json"))
pv = bst.predict(xgb.DMatrix(val_rows[feats].to_numpy(np.float32)))
pt = bst.predict(xgb.DMatrix(test_rows[feats].to_numpy(np.float32)))
yv = val_rows["is_attack"].to_numpy(np.int64)
yt = test_rows["is_attack"].to_numpy(np.int64)
t, _ = best_threshold(yv, pv)
res["xgb"] = {"at_0.5": met(yt, pt, 0.5), "tuned": met(yt, pt, t), "val_threshold": t,
              "val_auc": float(roc_auc_score(yv, pv))}

json.dump(res, open(os.path.join(OUT, "window_threshold_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
rows = []
for k, v in res.items():
    for mode in ["at_0.5", "tuned"]:
        rows.append({"model": k, "mode": mode, **{kk: vv for kk, vv in v[mode].items() if kk != "confusion"}})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "window_threshold_comparison.csv"), index=False)
print(json.dumps(res, ensure_ascii=False, indent=1))
