# -*- coding: utf-8 -*-
"""XGBoost baseline for cross-day DDoS family classification / open-set test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from _paths import EXPERIMENTS

WORK = Path(EXPERIMENTS) / "cicddos2019_crossday"
OUT = WORK / "family_results_xgb"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 2027, 3407]
FAMILIES = ["Normal", "UDP", "MSSQL", "Syn", "UDPLag", "Portmap", "LDAP", "NetBIOS"]
SRC_MAP = {"BENIGN": 0, "UDP": 1, "MSSQL": 2, "Syn": 3, "UDPLag": 4, "Portmap": 5, "LDAP": 6, "NetBIOS": 7}
TGT_MAP = {"BENIGN": 0, "DrDoS_UDP": 1, "DrDoS_MSSQL": 2, "UDP-lag": 4, "DrDoS_NetBIOS": 7}
KNOWN_LABELS = [0, 1, 2, 4, 7]
KNOWN_NAMES = ["Normal", "UDP", "MSSQL", "UDPLag", "NetBIOS"]

graphs = torch.load(WORK / "crossday_window_graphs.pt", weights_only=False)
wdf = pd.read_csv(WORK / "family_results" / "family_source_windows.csv")
win_split = dict(zip(wdf.window.astype(str), wdf.split))
tf = pd.read_pickle(WORK / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c not in ("window", "day")]
raw = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
raw[:, log_cols] = np.log1p(np.maximum(raw[:, log_cols], 0))
train_rows = np.concatenate([np.full(int(g["flow"].num_nodes), g.day == "0311" and win_split.get(str(g.window)) == "train") for g in graphs])
mu = raw[train_rows].mean(0); sd = raw[train_rows].std(0); sd[sd < 1e-6] = 1.0
Tall = np.clip((raw - mu) / sd, -20, 20).astype(np.float32)

src_train = [g for g in graphs if g.day == "0311" and win_split[str(g.window)] == "train"]
src_val = [g for g in graphs if g.day == "0311" and win_split[str(g.window)] == "val"]
tgt = [g for g in graphs if g.day == "0112"]

def stack_X(gs, use_temporal):
    parts = []
    for g in gs:
        x = g["flow"].x
        if use_temporal:
            # find row offset via accumulated global index (maps built below)
            pass
        parts.append(x)
    return torch.cat(parts).numpy().astype(np.float32)

# map graph -> temporal slice
off = 0; g2t = {}
for g in graphs:
    n = int(g["flow"].num_nodes); g2t[id(g)] = Tall[off:off + n]; off += n
assert off == len(Tall)

def get_X(gs, use_temporal):
    xs = []
    for g in gs:
        base = g["flow"].x
        xs.append(torch.cat([base, torch.tensor(g2t[id(g)])], 1) if use_temporal else base)
    return torch.cat(xs).numpy().astype(np.float32)

def get_y(gs):
    return np.concatenate([np.array([SRC_MAP[s] for s in g["flow"].subtype], dtype=np.int64) for g in gs])

ytr = get_y(src_train); yval = get_y(src_val)
cnt = np.bincount(ytr, minlength=8).astype(np.float64)
w = 1.0 / np.sqrt(np.maximum(cnt, 1.0)); w = w / w.mean()
sw = w[ytr]

tgt_sub = np.concatenate([np.asarray(g["flow"].subtype) for g in tgt])
tgt_known = np.array([TGT_MAP.get(s, -1) for s in tgt_sub], dtype=np.int64)
known_mask = tgt_known >= 0
known_attack_mask = known_mask & (tgt_known > 0)
unknown_mask = ~known_mask
yval_all = yval
print("XGB data train/val/tgt", len(ytr), len(yval), len(tgt_known), "known", int(known_mask.sum()), "unknown", int(unknown_mask.sum()), flush=True)


def macro_f1_eval(predt, dmat):
    y = dmat.get_label().astype(int)
    p = predt.reshape(len(y), 8) if predt.ndim == 1 else predt
    pred = p.argmax(1)
    return "macro_f1", float(f1_score(y, pred, labels=list(range(8)), average="macro", zero_division=0))


def metrics_known(y, p, labels, names):
    pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "per_class": {names[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])} for i in range(len(labels))},
            "confusion": confusion_matrix(y, pred, labels=labels).tolist()}


def open_metrics(y_unknown, score):
    auc = float(roc_auc_score(y_unknown, score)); ap = float(average_precision_score(y_unknown, score))
    fpr, tpr, _ = roc_curve(y_unknown, score); ok = np.flatnonzero(fpr <= 0.05)
    return {"auroc": auc, "average_precision": ap, "unknown_recall_at_known_fpr5": float(tpr[ok[-1]]) if len(ok) else None}


all_res = {"classes": FAMILIES, "target_known_map": TGT_MAP, "seeds": SEEDS,
           "protocol": "same source window split as GAT family; sample-weighted sqrt-balanced XGBoost; early stopping on val macro-F1; target unseen",
           "variants": {}}
for variant in ["static", "temporal"]:
    use_temporal = variant == "temporal"
    Xtr = get_X(src_train, use_temporal); Xva = get_X(src_val, use_temporal); Xtg = get_X(tgt, use_temporal)
    dtr = xgb.DMatrix(Xtr, label=ytr, weight=sw, nthread=4)
    dva = xgb.DMatrix(Xva, label=yval, nthread=4)
    dtg = xgb.DMatrix(Xtg, nthread=4)
    print("VARIANT", variant, "dims", Xtr.shape[1], flush=True)
    runs, probs_tgt, margins_tgt = [], [], []
    for seed in SEEDS:
        params = {"objective": "multi:softprob", "num_class": 8, "max_depth": 6, "eta": .05,
                  "subsample": .8, "colsample_bytree": .8, "min_child_weight": 1, "lambda": 1.,
                  "tree_method": "hist", "nthread": 4, "seed": seed}
        evals_result = {}
        bst = xgb.train(params, dtr, num_boost_round=300, evals=[(dva, "val")],
                        custom_metric=macro_f1_eval, maximize=True, early_stopping_rounds=25,
                        evals_result=evals_result, verbose_eval=False)
        best_iter = int(bst.best_iteration)
        # get val probabilities for best iteration, then target
        pv = bst.predict(dva, iteration_range=(0, best_iter + 1)); pt = bst.predict(dtg, iteration_range=(0, best_iter + 1))
        mt = bst.predict(dtg, iteration_range=(0, best_iter + 1), output_margin=True)
        best_val = float(evals_result["val"]["macro_f1"][best_iter]) if "macro_f1" in evals_result["val"] else None
        known_m = metrics_known(tgt_known[known_mask], pt[known_mask], KNOWN_LABELS, KNOWN_NAMES)
        known_attack_m = metrics_known(tgt_known[known_attack_mask], pt[known_attack_mask], [1, 2, 4, 7], ["UDP", "MSSQL", "UDPLag", "NetBIOS"])
        maxp = pt.max(1); score = 1 - maxp
        open_all = open_metrics(unknown_mask, score)
        keep = known_attack_mask | unknown_mask
        open_attack = open_metrics(unknown_mask[keep], score[keep])
        unk_scores = {}
        for lab in sorted(set(tgt_sub[unknown_mask])):
            mm = unknown_mask & (tgt_sub == lab)
            unk_scores[lab] = {"flows": int(mm.sum()), "mean_unknown_score": float(score[mm].mean()), "mean_max_prob": float(maxp[mm].mean())}
        run = {"seed": seed, "best_iteration": best_iter, "best_val_macro_f1": best_val,
               "target_known": known_m, "target_known_attack_only": known_attack_m,
               "target_open_all": open_all, "target_open_attack_only": open_attack,
               "target_unknown_by_family": unk_scores}
        runs.append(run); probs_tgt.append(pt); margins_tgt.append(mt)
        print("RESULT", variant, seed, "iter", best_iter, "val_f1", round(best_val, 4) if best_val else None,
              "known_acc", round(known_m["accuracy"], 4), "known_macroF1", round(known_m["macro_f1"], 4),
              "known_attack_macroF1", round(known_attack_m["macro_f1"], 4),
              "openAUC", round(open_all["auroc"], 4), "openAupr", round(open_all["average_precision"], 4), flush=True)
        np.savez_compressed(OUT / f"preds_{variant}_seed{seed}.npz", logits_tgt=mt, probs_tgt=pt, tgt_known=tgt_known,
                            y_val=yval, probs_val=pv)
    pt_mean = np.mean(probs_tgt, axis=0)
    ens_known = metrics_known(tgt_known[known_mask], pt_mean[known_mask], KNOWN_LABELS, KNOWN_NAMES)
    ens_known_attack = metrics_known(tgt_known[known_attack_mask], pt_mean[known_attack_mask], [1, 2, 4, 7], ["UDP", "MSSQL", "UDPLag", "NetBIOS"])
    ens_open_all = open_metrics(unknown_mask, 1 - pt_mean.max(1))
    keep = known_attack_mask | unknown_mask
    ens_open_attack = open_metrics(unknown_mask[keep], (1 - pt_mean.max(1))[keep])
    all_res["variants"][variant] = {"runs": runs, "ensemble": {"target_known": ens_known, "target_known_attack_only": ens_known_attack,
                                                                    "target_open_all": ens_open_all, "target_open_attack_only": ens_open_attack}}

with open(OUT / "family_xgb_metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
