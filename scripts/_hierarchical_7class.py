# -*- coding: utf-8 -*-
import os, sys, json, time
sys.path.insert(0, r"D:\工作区\_pylibs")
sys.path.insert(1, r"D:\工作区\_pylibs_pyg")

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

BASE = r"D:\工作区\datasets\experiments"
WD = os.path.join(BASE, "window_graphs_7class")
OUT = os.path.join(BASE, "hierarchical")
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 2027, 3407]
CLASSES = ["Normal", "Scan", "DoS", "DDoS", "BruteForce", "WebAttack", "Botnet"]

meta = json.load(open(r"D:\工作区\datasets\CICIDS2017_clean\clean_summary.json", encoding="utf-8"))
feat_names = [c for c in meta["features"] if c != "hour"]
graphs = torch.load(os.path.join(WD, "seven_window_graphs.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split_7class.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
train_g = [g for g in graphs if split_map[g.window] == "train"]
val_g = [g for g in graphs if split_map[g.window] == "val"]
test_g = [g for g in graphs if split_map[g.window] == "test"]

# window-level aggregate features from selected flow features
AGG = ["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std",
       "Fwd Packet Length Mean", "Bwd Packet Length Mean", "Packet Length Mean",
       "SYN Flag Count", "ACK Flag Count"]
agg_idx = [feat_names.index(c) for c in AGG if c in feat_names]

def build(gs):
    Xs, ys = [], []
    for g in gs:
        X = g["flow"].x.numpy()
        y = g["flow"].y.numpy()
        if agg_idx:
            A = X[:, agg_idx]
            mean = A.mean(axis=0, keepdims=True)
            std = A.std(axis=0, keepdims=True)
            X = np.concatenate([X, np.tile(mean, (len(X), 1)), np.tile(std, (len(X), 1))], axis=1)
        Xs.append(X.astype(np.float32)); ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)

Xtr, ytr = build(train_g)
Xva, yva = build(val_g)
Xte, yte = build(test_g)
print("data", Xtr.shape, Xva.shape, Xte.shape, flush=True)

def met_binary(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"auc": float(roc_auc_score(y, p)), "accuracy": float(accuracy_score(y, pred)),
            "precision": float(pr), "recall": float(rc), "f1": float(f1),
            "confusion": confusion_matrix(y, pred).tolist()}

def met_multi(y, p, labels):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {str(lab): {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i, lab in enumerate(labels)},
            "confusion": confusion_matrix(y, pred, labels=labels).tolist()}

def fit_binary(Xtr_, ytr_, Xte_, seed, weighted=True):
    cnt = np.bincount(ytr_, minlength=2).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()
    wt = w[ytr_] if weighted else None
    dtr = xgb.DMatrix(Xtr_, label=ytr_, weight=wt, nthread=4)
    dte = xgb.DMatrix(Xte_, nthread=4)
    params = {"objective": "binary:logistic", "eval_metric": "auc", "max_depth": 6,
              "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": seed}
    b = xgb.train(params, dtr, num_boost_round=200)
    return b, b.predict(dte)

def fit_multi(Xtr_, ytr_, Xte_, seed, num_class, weighted=True):
    cnt = np.bincount(ytr_, minlength=num_class).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()
    wt = w[ytr_] if weighted else None
    dtr = xgb.DMatrix(Xtr_, label=ytr_, weight=wt, nthread=4)
    dte = xgb.DMatrix(Xte_, nthread=4)
    params = {"objective": "multi:softprob", "num_class": num_class, "eval_metric": "mlogloss",
              "max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": seed}
    b = xgb.train(params, dtr, num_boost_round=200)
    return b, b.predict(dte)

res = {"classes": CLASSES, "seeds": SEEDS, "runs": {}}

for seed in SEEDS:
    print("SEED", seed, flush=True)
    run = {}

    # flat 7-class baseline, flow only and flow+window
    for tag, Xtr_, Xte_ in [("flat_flow", Xtr[:, :76], Xte[:, :76]),
                            ("flat_window", Xtr, Xte)]:
        b, p = fit_multi(Xtr_, ytr, Xte_, seed, 7)
        m = met_multi(yte, p, list(range(7)))
        run[tag] = m
        b.save_model(os.path.join(OUT, f"{tag}_seed{seed}.json"))
        print(tag, round(m["macro_f1"],4), flush=True)

    # stage 1: Normal vs Attack
    yb_tr = (ytr > 0).astype(int); yb_te = (yte > 0).astype(int)
    b1, p1 = fit_binary(Xtr, yb_tr, Xte, seed)
    run["stage1"] = met_binary(yb_te, p1)
    b1.save_model(os.path.join(OUT, f"stage1_seed{seed}.json"))
    print("stage1 auc", round(run["stage1"]["auc"],4), "f1", round(run["stage1"]["f1"],4), flush=True)

    # stage 2: 6 attack classes
    atr = ytr > 0; ate = yte > 0
    y2tr = ytr[atr] - 1; y2te = yte[ate] - 1
    b2, p2 = fit_multi(Xtr[atr][:, :76], y2tr, Xte[ate][:, :76], seed, 6)
    run["stage2"] = met_multi(y2te, p2, list(range(6)))
    b2.save_model(os.path.join(OUT, f"stage2_seed{seed}.json"))
    print("stage2 macro_f1", round(run["stage2"]["macro_f1"],4), flush=True)

    # stage 3: DoS vs DDoS
    dtr = np.isin(ytr, [2, 3]); dte = np.isin(yte, [2, 3])
    y3tr = (ytr[dtr] == 3).astype(int); y3te = (yte[dte] == 3).astype(int)
    b3, p3 = fit_binary(Xtr[dtr], y3tr, Xte[dte], seed)
    run["stage3"] = met_binary(y3te, p3)
    b3.save_model(os.path.join(OUT, f"stage3_seed{seed}.json"))
    print("stage3 auc", round(run["stage3"]["auc"],4), "f1", round(run["stage3"]["f1"],4), flush=True)

    # hierarchical final
    pred = np.zeros(len(yte), dtype=int)
    is_attack = p1 >= 0.5
    pred[~is_attack] = 0
    if is_attack.any():
        p2_all = np.zeros((len(yte), 6), dtype=float)
        p2_all[ate] = p2
        cls6 = p2_all.argmax(1) + 1
        pred[is_attack] = cls6[is_attack]
        # refine DoS/DDoS
        idx = np.where(is_attack & np.isin(pred, [2, 3]))[0]
        if len(idx):
            p3_all = np.zeros(len(yte), dtype=float)
            # stage3 predictions for all test DoS/DDoS flows, map by position
            pos = np.where(dte)[0]
            p3_all[pos] = p3
            pred[idx] = np.where(p3_all[idx] >= 0.5, 3, 2)
    run["hierarchical"] = met_multi(yte, np.eye(7)[pred], list(range(7)))
    # oracle stage1
    pred_o = np.zeros(len(yte), dtype=int)
    pred_o[~ate] = 0
    p2_all = np.zeros((len(yte), 6), dtype=float); p2_all[ate] = p2
    cls6 = p2_all.argmax(1) + 1
    pred_o[ate] = cls6[ate]
    idx = np.where(ate & np.isin(pred_o, [2, 3]))[0]
    if len(idx):
        p3_all = np.zeros(len(yte), dtype=float); pos = np.where(dte)[0]; p3_all[pos] = p3
        pred_o[idx] = np.where(p3_all[idx] >= 0.5, 3, 2)
    run["hierarchical_oracle_stage1"] = met_multi(yte, np.eye(7)[pred_o], list(range(7)))
    print("hierarchical", round(run["hierarchical"]["macro_f1"],4), "oracle", round(run["hierarchical_oracle_stage1"]["macro_f1"],4), flush=True)

    res["runs"][str(seed)] = run

json.dump(res, open(os.path.join(OUT, "hierarchical_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
rows=[]
for seed, run in res["runs"].items():
    for k, v in run.items():
        if "macro_f1" in v:
            rows.append({"seed":seed,"model":k,"accuracy":v["accuracy"],"macro_f1":v["macro_f1"]})
        else:
            rows.append({"seed":seed,"model":k,"accuracy":v.get("accuracy"),"macro_f1":v.get("f1")})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "hierarchical_runs.csv"), index=False)
print("saved", OUT)
