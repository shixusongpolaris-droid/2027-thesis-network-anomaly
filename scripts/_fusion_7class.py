# -*- coding: utf-8 -*-
import os, sys, json, time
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
MODEL_DIR = os.path.join(BASE, "seven_class_seeds")
OUT = os.path.join(BASE, "seven_class_fusion")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)

CLASSES = ["Normal", "Scan", "DoS", "DDoS", "BruteForce", "WebAttack", "Botnet"]
SEEDS = [42, 2027, 3407]

graphs = torch.load(os.path.join(WD, "seven_window_graphs.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split_7class.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
train_g = [g for g in graphs if split_map[g.window] == "train"]
test_g = [g for g in graphs if split_map[g.window] == "test"]
edge_types = graphs[0].edge_types

class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=7):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout
    def encode(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        return x["flow"]
    def forward(self, x_dict, edge_index_dict):
        return self.lin(self.encode(x_dict, edge_index_dict))


def collect_emb(model, gs):
    model.eval(); es=[]; ys=[]
    with torch.no_grad():
        for g in gs:
            es.append(model.encode(g.x_dict, g.edge_index_dict).cpu().numpy())
            ys.append(g["flow"].y.cpu().numpy())
    return np.concatenate(es, axis=0).astype(np.float32), np.concatenate(ys)


def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(7)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(7)},
            "confusion": confusion_matrix(y, pred, labels=list(range(7))).tolist()}


Xflow_tr = torch.cat([g["flow"].x for g in train_g], dim=0).numpy().astype(np.float32)
ytr = np.concatenate([g["flow"].y.numpy() for g in train_g])
Xflow_te = torch.cat([g["flow"].x for g in test_g], dim=0).numpy().astype(np.float32)
yte = np.concatenate([g["flow"].y.numpy() for g in test_g])
cnt = np.bincount(ytr, minlength=7).astype(float)
w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()
wtr = w[ytr]


def run_xgb(Xtr, Xte, seed):
    dtr = xgb.DMatrix(Xtr, label=ytr, weight=wtr, nthread=4)
    dte = xgb.DMatrix(Xte, label=yte, nthread=4)
    params = {"objective": "multi:softprob", "num_class": 7, "eval_metric": "mlogloss",
              "max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": seed}
    b = xgb.train(params, dtr, num_boost_round=200)
    p = b.predict(dte)
    m = met(yte, p)
    m["seed"] = seed
    return m, b


res = {"classes": CLASSES, "seeds": SEEDS, "runs": {}}
for seed in SEEDS:
    print("SEED", seed, flush=True)
    model = HeteroGAT()
    state = torch.load(os.path.join(MODEL_DIR, f"gat_plain_seed{seed}.pt"), weights_only=True)
    model.load_state_dict(state)
    Emb_tr, ytr2 = collect_emb(model, train_g)
    Emb_te, yte2 = collect_emb(model, test_g)
    assert np.array_equal(ytr, ytr2) and np.array_equal(yte, yte2)
    print("emb", Emb_tr.shape, Emb_te.shape, flush=True)

    for tag, Xtr, Xte in [
        ("flow", Xflow_tr, Xflow_te),
        ("embedding", Emb_tr, Emb_te),
        ("fusion", np.concatenate([Xflow_tr, Emb_tr], axis=1), np.concatenate([Xflow_te, Emb_te], axis=1)),
    ]:
        m, b = run_xgb(Xtr, Xte, seed)
        res["runs"].setdefault(f"xgb_{tag}", []).append(m)
        b.save_model(os.path.join(OUT, f"xgb_{tag}_seed{seed}.json"))
        print(tag, seed, "macro_f1", round(m["macro_f1"], 4), "dos_f1", round(m["per_class"]["DoS"]["f1"], 4), flush=True)

json.dump(res, open(os.path.join(OUT, "fusion_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
rows=[]
for model_name, runs in res["runs"].items():
    row={"model":model_name}
    for metric in ["accuracy","macro_f1"]:
        vals=np.array([r[metric] for r in runs],dtype=float)
        row[metric+"_mean"]=float(vals.mean()); row[metric+"_std"]=float(vals.std(ddof=1))
    for cls in ["DoS","WebAttack","Botnet"]:
        vals=np.array([r["per_class"][cls]["f1"] for r in runs],dtype=float)
        row[cls+"_f1_mean"]=float(vals.mean()); row[cls+"_f1_std"]=float(vals.std(ddof=1))
    rows.append(row)
summary=pd.DataFrame(rows)
summary.to_csv(os.path.join(OUT,"fusion_summary.csv"),index=False)
print(summary.to_string(index=False))
print("saved",OUT)
