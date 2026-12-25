# -*- coding: utf-8 -*-
"""Diagnostic: can target-day (01-12) DDoS families be learned in-domain?

Random window-level train/val/test split inside 01-12, XGBoost on 76 flow
features. Not a proposed model; only checks whether the family labels are
learnable when no cross-day shift is present.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support

from _paths import EXPERIMENTS

WORK = Path(EXPERIMENTS) / "cicddos2019_crossday"
OUT = WORK / "family_results"
OUT.mkdir(parents=True, exist_ok=True)

target = [g for g in torch.load(WORK / "crossday_window_graphs.pt", weights_only=False) if g.day == "0112"]
classes = ["Normal", "TFTP", "DrDoS_DNS", "DrDoS_SSDP", "DrDoS_NTP", "UDP-lag", "DrDoS_UDP", "DrDoS_SNMP", "WebDDoS", "DrDoS_NetBIOS", "DrDoS_MSSQL"]
c2i = {c: i for i, c in enumerate(classes)}
c2i["BENIGN"] = 0
windows = sorted(str(g.window) for g in target)
rng = np.random.RandomState(42); rng.shuffle(windows)
n = len(windows); n_tr = int(.7 * n); n_va = int(.15 * n)
wsplit = {w: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, w in enumerate(windows)}
print(pd.Series(list(wsplit.values())).value_counts().to_dict(), flush=True)

def dataset(split):
    Xs, ys = [], []
    for g in target:
        if wsplit[str(g.window)] != split: continue
        Xs.append(g["flow"].x.numpy()); ys.append(np.array([c2i[s] for s in g["flow"].subtype], dtype=int))
    return np.concatenate(Xs), np.concatenate(ys)
Xtr, ytr = dataset("train"); Xva, yva = dataset("val"); Xte, yte = dataset("test")
print("rows", len(ytr), len(yva), len(yte), flush=True)
dtr = xgb.DMatrix(Xtr, label=ytr, nthread=4); dva = xgb.DMatrix(Xva, label=yva, nthread=4); dte = xgb.DMatrix(Xte, label=yte, nthread=4)
params = {"objective": "multi:softprob", "num_class": len(classes), "max_depth": 6, "eta": .05,
          "subsample": .8, "colsample_bytree": .8, "min_child_weight": 1, "lambda": 1.,
          "tree_method": "hist", "nthread": 4, "seed": 42}
bst = xgb.train(params, dtr, num_boost_round=300, evals=[(dva, "val")], early_stopping_rounds=25, verbose_eval=False)
p = bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)); pred = p.argmax(1)
labels = [i for i in range(len(classes)) if (yte == i).sum() > 0]
pr, rc, f1, sup = precision_recall_fscore_support(yte, pred, labels=labels, zero_division=0)
res = {"classes": classes, "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
       "best_iteration": int(bst.best_iteration), "accuracy": float(accuracy_score(yte, pred)),
       "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
       "macro_f1_present": float(f1_score(yte, pred, labels=labels, average="macro", zero_division=0)),
       "per_class": {classes[labels[i]]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])} for i in range(len(labels))},
       "confusion": confusion_matrix(yte, pred, labels=labels).tolist()}
print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
with open(OUT / "target_indomain_xgb_diagnostic.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
