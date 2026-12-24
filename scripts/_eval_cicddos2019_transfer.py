# -*- coding: utf-8 -*-
"""Evaluate CICIDS2017-trained models on CIC-DDoS2019 with a binary target.

Labels are collapsed to Normal vs Attack(DDoS): all non-BENIGN families are
one positive class.  This is deliberate: CIC-DDoS2019 has no Scan/WebAttack
labels equivalent to the thesis taxonomy, so a seven-class comparison would
be misleading.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

torch.set_num_threads(4)
WORK = Path(EXPERIMENTS) / "cicddos2019"
SRC = Path(EXPERIMENTS) / "window_graphs_7class"
MODEL_DIR = Path(EXPERIMENTS) / "seven_class"


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=32, heads=4, dropout=0.3, out=7):
        super().__init__()
        self.conv1 = HeteroConv(
            {et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types},
            aggr="sum",
        )
        self.conv2 = HeteroConv(
            {et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types},
            aggr="sum",
        )
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout

    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


def p_attack_from_logits(model, graphs):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for g in graphs:
            prob = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            yb = g["flow"].get("y_binary", None)
            if yb is None:
                yb = (g["flow"].y != 0).long()
            ys.append(yb.cpu().numpy())
            ps.append(1.0 - prob[:, 0])
    return np.concatenate(ys), np.concatenate(ps)


def p_attack_from_xgb(booster, graphs):
    X = torch.cat([g["flow"].x for g in graphs], dim=0).cpu().numpy().astype(np.float32)
    prob = booster.predict(xgb.DMatrix(X))
    if prob.ndim == 1:
        return prob
    return 1.0 - prob[:, 0]


def best_f1_threshold(y_val, p_val):
    precision, recall, thresholds = precision_recall_curve(y_val, p_val)
    denom = np.maximum(precision[:-1] + recall[:-1], 1e-12)
    f1 = 2.0 * precision[:-1] * recall[:-1] / denom
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def metrics(y, p, threshold=0.5):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    _, _, f1_per_class, _ = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0
    )
    precision_attack = tp / (tp + fp) if (tp + fp) else 0.0
    recall_attack = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "n": int(len(y)),
        "attack_rate": float(y.mean()),
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "attack_precision": float(precision_attack),
        "attack_recall": float(recall_attack),
        "attack_f1": float(f1_per_class[1]),
        "normal_recall": float(specificity),
        "false_positive_rate": float(1.0 - specificity),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


print("loading source and target graphs ...", flush=True)
source_graphs = torch.load(SRC / "seven_window_graphs.pt", weights_only=False)
source_split = pd.read_csv(SRC / "window_split_7class.csv")
source_split["window_1min"] = pd.to_datetime(source_split["window_1min"])
src_map = {str(r.window_1min): r.split for r in source_split.itertuples()}
source_val = [g for g in source_graphs if src_map[str(g.window)] == "val"]
source_test = [g for g in source_graphs if src_map[str(g.window)] == "test"]
edge_types = source_graphs[0].edge_types

target_graphs = torch.load(WORK / "window_graphs" / "cicddos_window_graphs.pt", weights_only=False)
target_split = pd.read_csv(WORK / "window_split.csv")
target_split["minute"] = pd.to_datetime(target_split["minute"])
tgt_map = {str(r.minute): r.split for r in target_split.itertuples()}
target_train = [g for g in target_graphs if tgt_map[str(g.window)] == "train"]
target_val = [g for g in target_graphs if tgt_map[str(g.window)] == "val"]
target_test = [g for g in target_graphs if tgt_map[str(g.window)] == "test"]
print("source", len(source_val), len(source_test), "target", len(target_train), len(target_val), len(target_test), flush=True)

res = {
    "protocol": {
        "target_positive": "Any non-BENIGN CIC-DDoS2019 flow (all mapped to DDoS)",
        "source_positive": "Any non-Normal CICIDS2017 flow",
        "split": "chronological 70/15/15 windows; no target labels used for source-model training",
        "threshold": "0.5 reported plus threshold selected on target validation set",
    },
    "source_binary": {},
    "target_transfer": {},
    "target_all_windows": {},
    "target_in_domain_xgb": {},
    "subtype_recall_at_0_5": {},
    "subtype_recall_all_windows_at_0_5": {},
}
rows = []

gat_checkpoints = {
    "gat_plain": MODEL_DIR / "gat_plain.pt",
    "gat_weighted": MODEL_DIR / "gat_weighted.pt",
}
xgb_checkpoints = {
    "xgb_plain": MODEL_DIR / "xgb_plain.json",
    "xgb_weighted": MODEL_DIR / "xgb_weighted.json",
}

gat_pred = {}
gat_all_pred = {}
for name, path in gat_checkpoints.items():
    m = HeteroGAT(edge_types)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    yv, pv = p_attack_from_logits(m, source_val)
    yt, pt = p_attack_from_logits(m, source_test)
    th, _ = best_f1_threshold(yv, pv)
    res["source_binary"][name] = {
        "default_0.5": metrics(yt, pt, 0.5),
        "val_best_f1": metrics(yt, pt, th),
    }
    yvv, pvv = p_attack_from_logits(m, target_val)
    ytt, ptt = p_attack_from_logits(m, target_test)
    th_t, _ = best_f1_threshold(yvv, pvv)
    res["target_transfer"][name] = {
        "default_0.5": metrics(ytt, ptt, 0.5),
        "target_val_best_f1": metrics(ytt, ptt, th_t),
    }
    gat_pred[name] = ptt
    yall, pall = p_attack_from_logits(m, target_graphs)
    gat_all_pred[name] = pall
    res["target_all_windows"][name] = metrics(yall, pall, 0.5)
    rows.append({"test": "CIC-DDoS2019(all windows)", "model": name, "mode": "default_0.5", **res["target_all_windows"][name]})
    res["target_all_windows"][f"{name}_target_val_best_f1"] = metrics(yall, pall, th_t)
    rows.append({"test": "CIC-DDoS2019(all windows)", "model": name, "mode": "target_val_best_f1", **res["target_all_windows"][f"{name}_target_val_best_f1"]})
    rows.append({"test": "CICIDS2017", "model": name, "mode": "val_best_f1", **res["source_binary"][name]["val_best_f1"]})
    rows.append({"test": "CIC-DDoS2019", "model": name, "mode": "default_0.5", **res["target_transfer"][name]["default_0.5"]})
    rows.append({"test": "CIC-DDoS2019", "model": name, "mode": "target_val_best_f1", **res["target_transfer"][name]["target_val_best_f1"]})

xgb_pred = {}
xgb_all_pred = {}
for name, path in xgb_checkpoints.items():
    b = xgb.Booster(model_file=str(path))
    pv = p_attack_from_xgb(b, source_val)
    yv = np.concatenate([g["flow"].y_binary.numpy() if hasattr(g["flow"], "y_binary") else (g["flow"].y.numpy() != 0).astype(int) for g in source_val])
    pt = p_attack_from_xgb(b, source_test)
    yt = np.concatenate([(g["flow"].y.numpy() != 0).astype(int) for g in source_test])
    th, _ = best_f1_threshold(yv, pv)
    res["source_binary"][name] = {
        "default_0.5": metrics(yt, pt, 0.5),
        "val_best_f1": metrics(yt, pt, th),
    }
    pvt = p_attack_from_xgb(b, target_val)
    yvt = np.concatenate([g["flow"].y_binary.numpy() for g in target_val])
    ptt = p_attack_from_xgb(b, target_test)
    ytt = np.concatenate([g["flow"].y_binary.numpy() for g in target_test])
    th_t, _ = best_f1_threshold(yvt, pvt)
    res["target_transfer"][name] = {
        "default_0.5": metrics(ytt, ptt, 0.5),
        "target_val_best_f1": metrics(ytt, ptt, th_t),
    }
    xgb_pred[name] = ptt
    pall = p_attack_from_xgb(b, target_graphs)
    xgb_all_pred[name] = pall
    yall = np.concatenate([g["flow"].y_binary.numpy() for g in target_graphs])
    res["target_all_windows"][name] = metrics(yall, pall, 0.5)
    rows.append({"test": "CIC-DDoS2019(all windows)", "model": name, "mode": "default_0.5", **res["target_all_windows"][name]})
    res["target_all_windows"][f"{name}_target_val_best_f1"] = metrics(yall, pall, th_t)
    rows.append({"test": "CIC-DDoS2019(all windows)", "model": name, "mode": "target_val_best_f1", **res["target_all_windows"][f"{name}_target_val_best_f1"]})
    rows.append({"test": "CICIDS2017", "model": name, "mode": "val_best_f1", **res["source_binary"][name]["val_best_f1"]})
    rows.append({"test": "CIC-DDoS2019", "model": name, "mode": "default_0.5", **res["target_transfer"][name]["default_0.5"]})
    rows.append({"test": "CIC-DDoS2019", "model": name, "mode": "target_val_best_f1", **res["target_transfer"][name]["target_val_best_f1"]})

print("training target-domain XGBoost baseline ...", flush=True)
train_X = torch.cat([g["flow"].x for g in target_train], dim=0).numpy().astype(np.float32)
train_y = np.concatenate([g["flow"].y_binary.numpy() for g in target_train])
val_X = torch.cat([g["flow"].x for g in target_val], dim=0).numpy().astype(np.float32)
val_y = np.concatenate([g["flow"].y_binary.numpy() for g in target_val])
test_X = torch.cat([g["flow"].x for g in target_test], dim=0).numpy().astype(np.float32)
test_y = np.concatenate([g["flow"].y_binary.numpy() for g in target_test])
dtr = xgb.DMatrix(train_X, label=train_y, nthread=4)
dva = xgb.DMatrix(val_X, label=val_y, nthread=4)
dte = xgb.DMatrix(test_X, label=test_y, nthread=4)
params = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "max_depth": 6,
    "eta": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "lambda": 1.0,
    "tree_method": "hist",
    "nthread": 4,
    "seed": 42,
}
bst = xgb.train(params, dtr, num_boost_round=200, evals=[(dva, "val")], verbose_eval=False)
p_val = bst.predict(dva)
p_test = bst.predict(dte)
th_dom, _ = best_f1_threshold(val_y, p_val)
res["target_in_domain_xgb"] = {
    "note": "XGBoost binary classifier trained only on the target train windows; features scaled with source scaler (irrelevant for tree splits)",
    "default_0.5": metrics(test_y, p_test, 0.5),
    "target_val_best_f1": metrics(test_y, p_test, th_dom),
}
rows.append({"test": "CIC-DDoS2019", "model": "target_in_domain_xgb", "mode": "default_0.5", **res["target_in_domain_xgb"]["default_0.5"]})
rows.append({"test": "CIC-DDoS2019", "model": "target_in_domain_xgb", "mode": "target_val_best_f1", **res["target_in_domain_xgb"]["target_val_best_f1"]})

subtypes = np.concatenate([g["flow"].subtype for g in target_test])
for name, p in [*gat_pred.items(), *xgb_pred.items(), ("target_in_domain_xgb", p_test)]:
    table = {}
    for st in sorted(set(subtypes)):
        msk = subtypes == st
        table[st] = {
            "n": int(msk.sum()),
            "recall_at_0.5": float((p[msk] >= 0.5).mean()),
        }
    res["subtype_recall_at_0_5"][name] = table

all_subtypes = np.concatenate([g["flow"].subtype for g in target_graphs])
for name, p in [*gat_all_pred.items(), *xgb_all_pred.items()]:
    table = {}
    for st in sorted(set(all_subtypes)):
        msk = all_subtypes == st
        table[st] = {"n": int(msk.sum()), "recall_at_0_5": float((p[msk] >= 0.5).mean())}
    res["subtype_recall_all_windows_at_0_5"][name] = table

pd.DataFrame(rows).to_csv(WORK / "cicddos2019_transfer_metrics.csv", index=False)

pred_df = pd.DataFrame(
    {
        "window": np.concatenate([[g.window] * len(g["flow"].subtype) for g in target_test]),
        "subtype": subtypes,
        "y_true": test_y,
    }
)
for name, p in [*gat_pred.items(), *xgb_pred.items()]:
    pred_df[f"p_attack_{name}"] = p
pred_df["p_attack_target_in_domain_xgb"] = p_test
pred_df.to_csv(WORK / "target_test_predictions.csv.gz", index=False, compression="gzip")

with open(WORK / "cicddos2019_transfer_metrics.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)

print("RESULTS")
for r in rows:
    print(
        r["test"],
        r["model"],
        r["mode"],
        "AUROC",
        round(r["auroc"], 4),
        "AP",
        round(r["average_precision"], 4),
        "Acc",
        round(r["accuracy"], 4),
        "F1(attack)",
        round(r["attack_f1"], 4),
        "Recall",
        round(r["attack_recall"], 4),
        "FPR",
        round(r["false_positive_rate"], 4),
        "threshold",
        round(r["threshold"], 4),
        flush=True,
    )
print("saved", WORK, flush=True)
