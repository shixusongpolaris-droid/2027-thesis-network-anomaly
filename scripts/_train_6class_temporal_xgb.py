# -*- coding: utf-8 -*-
"""Matched XGBoost check for the temporal six-class feature set."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score

from _paths import EXPERIMENTS

WD = Path(EXPERIMENTS) / "window_graphs_6class"
FEAT_DIR = Path(EXPERIMENTS) / "window_graphs_7class"
WITH_STRUCT = "--with-struct" in sys.argv[1:]
TAG = "temporal_struct" if WITH_STRUCT else "temporal_only"
OUT = Path(EXPERIMENTS) / f"six_class_{TAG}_xgb"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 2027, 3407]

graphs = torch.load(WD / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(WD / "window_split_6class.csv")
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
tf = pd.read_pickle(FEAT_DIR / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c != "window"]
T = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0))
train_row_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])
mu = T[train_row_mask].mean(0); sd = T[train_row_mask].std(0); sd[sd < 1e-6] = 1.0
T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)

if WITH_STRUCT:
    sf = pd.read_pickle(FEAT_DIR / "graph_structure_features.pkl")
    S = sf[list(range(16))].to_numpy(dtype=np.float32)
    S = np.clip((S - S[train_row_mask].mean(0)) / np.maximum(S[train_row_mask].std(0), 1e-6), -20, 20).astype(np.float32)
    T = np.hstack([S, T])

offset = 0
for g in graphs:
    n = int(g["flow"].num_nodes)
    g["flow"].x = torch.cat([g["flow"].x, torch.tensor(T[offset:offset + n])], dim=1)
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
              "max_depth": 6, "eta": .1, "subsample": .8, "colsample_bytree": .8,
              "min_child_weight": 1, "lambda": 1., "tree_method": "hist",
              "nthread": 4, "seed": seed}
    b = xgb.train(params, xgb.DMatrix(Xtr, label=ytr, nthread=4), num_boost_round=200)
    pred = b.predict(xgb.DMatrix(Xte, nthread=4)).argmax(1)
    r = {"seed": seed, "accuracy": float(accuracy_score(yte, pred)),
         "macro_f1": float(f1_score(yte, pred, average="macro"))}
    runs.append(r); print(r, flush=True)
with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
    json.dump({"tag": TAG, "seeds": SEEDS, "runs": runs}, f, ensure_ascii=False, indent=1)
print("saved", OUT)
