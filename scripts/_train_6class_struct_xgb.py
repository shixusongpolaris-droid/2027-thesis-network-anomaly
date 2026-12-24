# -*- coding: utf-8 -*-
"""XGBoost comparison on six classes using flow + graph-structure features."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score

from _paths import EXPERIMENTS

WD = Path(EXPERIMENTS) / "window_graphs_6class"
PROBE_DIR = Path(EXPERIMENTS) / "window_graphs_7class"
OUT = Path(EXPERIMENTS) / "six_class_struct_xgb"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 2027, 3407]

graphs = torch.load(WD / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(WD / "window_split_6class.csv")
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
probe = pd.read_pickle(PROBE_DIR / "graph_structure_features.pkl")
struct = probe[list(range(16))].to_numpy(dtype=np.float32)
train_mask = probe["split"].eq("train").to_numpy()
mu = struct[train_mask].mean(0); sd = struct[train_mask].std(0); sd[sd < 1e-6] = 1
struct = np.clip((struct - mu) / sd, -20, 20).astype(np.float32)
offset = 0
for g in graphs:
    n = int(g["flow"].num_nodes)
    g["flow"].x = torch.cat([g["flow"].x, torch.tensor(struct[offset:offset + n])], dim=1)
    offset += n

train_g = [g for g in graphs if split_map[str(g.window)] == "train"]
test_g = [g for g in graphs if split_map[str(g.window)] == "test"]
Xtr = torch.cat([g["flow"].x for g in train_g]).numpy().astype(np.float32)
Xte = torch.cat([g["flow"].x for g in test_g]).numpy().astype(np.float32)
ytr = np.concatenate([g["flow"].y.numpy() for g in train_g])
yte = np.concatenate([g["flow"].y.numpy() for g in test_g])

runs = []
for seed in SEEDS:
    params = {"objective": "multi:softprob", "num_class": 6, "eval_metric": "mlogloss",
              "max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": seed}
    b = xgb.train(params, xgb.DMatrix(Xtr, label=ytr, nthread=4), num_boost_round=200)
    pred = b.predict(xgb.DMatrix(Xte, nthread=4)).argmax(1)
    r = {"seed": seed, "accuracy": float(accuracy_score(yte, pred)),
         "macro_f1": float(f1_score(yte, pred, average="macro"))}
    runs.append(r)
    print(r, flush=True)
out = {"seeds": SEEDS, "features": "76 flow + 16 structure", "runs": runs}
with open(OUT / "six_class_struct_xgb.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved", OUT)
