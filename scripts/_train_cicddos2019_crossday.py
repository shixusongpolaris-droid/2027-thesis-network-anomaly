# -*- coding: utf-8 -*-
"""Cross-day zero-shot test on CIC-DDoS2019: train 03-11, test unseen 01-12."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve, roc_auc_score)
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

torch.set_num_threads(4)
WORK = Path(EXPERIMENTS) / "cicddos2019_crossday"
OUT = WORK / "gat_results"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 2027, 3407]

graphs = torch.load(WORK / "crossday_window_graphs.pt", weights_only=False)
sp = pd.read_csv(WORK / "window_split.csv", parse_dates=["minute"], dtype={"day": str})
smap = {(r.day, str(r.minute)): r.split for r in sp.itertuples()}
print("graphs", len(graphs), "splits", sp.groupby(["day", "split"]).size().to_dict(), flush=True)

tf = pd.read_pickle(WORK / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c not in ("window", "day")]
raw = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
raw[:, log_cols] = np.log1p(np.maximum(raw[:, log_cols], 0))
train_rows = np.concatenate([np.full(int(g["flow"].num_nodes), smap[(g.day, str(g.window))] == "train" and g.day == "0311") for g in graphs])
mu = raw[train_rows].mean(0); sd = raw[train_rows].std(0); sd[sd < 1e-6] = 1.0
Tall = np.clip((raw - mu) / sd, -20, 20).astype(np.float32)
print("temporal rows", Tall.shape, "train rows", int(train_rows.sum()), flush=True)


def collect(model, gs):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for g in gs:
            prob = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            ys.append(g["flow"].y_binary.cpu().numpy()); ps.append(prob[:, 1])
    return np.concatenate(ys), np.concatenate(ps)


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    denom = np.maximum(precision[:-1] + recall[:-1], 1e-12)
    f1 = 2 * precision[:-1] * recall[:-1] / denom
    return float(thresholds[int(np.argmax(f1))])


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            "average_precision": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
            "accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "attack_precision": float(tp / max(tp + fp, 1)), "attack_recall": float(tp / max(tp + fn, 1)),
            "attack_f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "false_positive_rate": float(fp / max(fp + tn, 1)),
            "threshold": float(threshold), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=32, heads=4, dropout=0.3, out=2):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, xd, ed):
        x = self.conv1(xd, ed); x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed); x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


all_res = {"seeds": SEEDS, "protocol": "train 03-11; val for early stop/threshold; test 03-11 in-domain and 01-12 unseen day", "variants": {}}
for variant in ["static", "temporal"]:
    gs = torch.load(WORK / "crossday_window_graphs.pt", weights_only=False)
    if variant == "temporal":
        off = 0
        for g in gs:
            n = int(g["flow"].num_nodes); g["flow"].x = torch.cat([g["flow"].x, torch.tensor(Tall[off:off + n])], 1); off += n
        assert off == len(Tall)
    train_g = [g for g in gs if g.day == "0311" and smap[(g.day, str(g.window))] == "train"]
    val_g = [g for g in gs if g.day == "0311" and smap[(g.day, str(g.window))] == "val"]
    src_test_g = [g for g in gs if g.day == "0311" and smap[(g.day, str(g.window))] == "test"]
    tgt_g = [g for g in gs if g.day == "0112"]
    et = gs[0].edge_types
    print("VARIANT", variant, "dims", gs[0]["flow"].x.shape[1], "train/val/src_test/tgt", len(train_g), len(val_g), len(src_test_g), len(tgt_g), flush=True)
    runs = []; probs_tgt = []; probs_src = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = HeteroGAT(et)
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()
        best_state, best_val, best_ep, bad = None, -1.0, -1, 0
        for ep in range(1, 61):
            model.train(); total = 0.0; nn = 0
            for g in train_g:
                opt.zero_grad(); logits = model(g.x_dict, g.edge_index_dict)
                y = g["flow"].y_binary
                loss = loss_fn(logits, y); loss.backward(); opt.step()
                total += float(loss.detach()) * y.numel(); nn += y.numel()
            yv, pv = collect(model, val_g)
            vauc = float(roc_auc_score(yv, pv))
            if vauc > best_val + 1e-5:
                best_val, best_ep, bad = vauc, ep, 0; best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if ep == 1 or ep % 10 == 0:
                print(variant, seed, "ep", ep, "loss", round(total / nn, 4), "val_auc", round(vauc, 4), "best", round(best_val, 4), flush=True)
            if bad >= 6:
                break
        model.load_state_dict(best_state)
        yv, pv = collect(model, val_g); th = best_f1_threshold(yv, pv)
        ys, psr = collect(model, src_test_g); yt, pt = collect(model, tgt_g)
        probs_src.append(psr); probs_tgt.append(pt)
        run = {"seed": seed, "best_epoch": best_ep, "best_val_auroc": best_val,
               "val_best_f1_threshold": th,
               "source_test_default": metrics(ys, psr, 0.5),
               "source_test_val_thr": metrics(ys, psr, th),
               "target_default_0.5": metrics(yt, pt, 0.5),
               "target_val_thr": metrics(yt, pt, th)}
        runs.append(run)
        print("RESULT", variant, seed, "source_auc", round(run["source_test_default"]["auroc"], 4),
              "target_auc", round(run["target_default_0.5"]["auroc"], 4),
              "target_apr", round(run["target_default_0.5"]["average_precision"], 4), flush=True)
        np.savez_compressed(OUT / f"preds_{variant}_seed{seed}.npz", y_src=ys, p_src=psr, y_tgt=yt, p_tgt=pt)
        torch.save(model.state_dict(), OUT / f"gat_{variant}_seed{seed}.pt")
    # simple 3-seed probability ensemble
    p_src_mean = np.mean(probs_src, 0); p_tgt_mean = np.mean(probs_tgt, 0)
    # average thresholds is approximate; use source-val threshold from first seed for reporting
    th0 = runs[0]["val_best_f1_threshold"]
    ens = {"n_seeds": len(SEEDS), "source_test_default": metrics(ys, p_src_mean, 0.5),
           "target_default_0.5": metrics(yt, p_tgt_mean, 0.5),
           "target_val_thr_seed42": metrics(yt, p_tgt_mean, th0)}
    all_res["variants"][variant] = {"runs": runs, "ensemble": ens}
    print("ENSEMBLE", variant, "source_auc", round(ens["source_test_default"]["auroc"], 4),
          "target_auc", round(ens["target_default_0.5"]["auroc"], 4),
          "target_ap", round(ens["target_default_0.5"]["average_precision"], 4), flush=True)

with open(OUT / "crossday_metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
