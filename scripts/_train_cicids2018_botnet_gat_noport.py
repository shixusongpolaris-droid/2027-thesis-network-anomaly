# -*- coding: utf-8 -*-
"""Port-hidden test: flow-host only graph, no service/port features.

Chronological 70/15/15 split by window; 3 seeds; plain CE; early stop on val AUROC.
Usage: python scripts/_train_cicids2018_botnet_gat.py [static|temporal]
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve, roc_auc_score)
from torch_geometric.nn import HeteroConv, GATConv
from torch_geometric.data import HeteroData

from _paths import EXPERIMENTS

torch.set_num_threads(4)
WORK = Path(EXPERIMENTS) / "cicids2018_improved_botnet"
OUT = WORK / "gat_noport_results"; OUT.mkdir(parents=True, exist_ok=True)
VARIANTS = sys.argv[1:] or ["temporal", "static"]
SEEDS = [int(x) for x in os.environ.get("THESIS_SEEDS", "42,2027,3407").split(",") if x.strip()]

graphs = torch.load(WORK / "window_graphs.pt", weights_only=False)
sp = pd.read_csv(WORK / "window_split.csv"); sp["minute"] = pd.to_datetime(sp.minute)
split_map = {str(r.minute): r.split for r in sp.itertuples()}
tf = pd.read_pickle(WORK / "temporal_features.pkl")
# Port-hidden temporal subset: only src-dst pair and source-host activity; no service/port keys.
TCOLS = [c for c in tf.columns if c.startswith(("sd_", "sh_"))]
tf = tf[TCOLS + ["window"]]
print("port-free temporal cols", TCOLS, flush=True)
T = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if any(x in c for x in ["count", "windows", "extra_sum", "streak"])]
T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0))
train_rows = np.concatenate([np.full(int(g["flow"].num_nodes), g.split == "train") for g in graphs])
mu = T[train_rows].mean(0); sd = T[train_rows].std(0); sd[sd < 1e-6] = 1.0
T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
assert len(T) == sum(int(g["flow"].num_nodes) for g in graphs)
print("graphs", len(graphs), "T", T.shape, "train_rows", int(train_rows.sum()), flush=True)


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


def collect(model, gs):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for g in gs:
            prob = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            ys.append(g["flow"].y.cpu().numpy()); ps.append(prob[:, 1])
    return np.concatenate(ys), np.concatenate(ps)


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    den = np.maximum(pr[:-1] + rc[:-1], 1e-12)
    f1 = 2 * pr[:-1] * rc[:-1] / den
    return float(th[int(np.argmax(f1))])


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "auroc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p)),
            "accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "attack_precision": float(tp / max(tp + fp, 1)), "attack_recall": float(tp / max(tp + fn, 1)),
            "attack_f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "false_positive_rate": float(fp / max(fp + tn, 1)),
            "threshold": float(threshold), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


all_res = {"seeds": SEEDS, "variants": {}}
def strip_service(g):
    out = HeteroData()
    out["flow"].x = g["flow"].x.clone(); out["flow"].y = g["flow"].y.clone()
    out["host"].x = g["host"].x.clone()
    for et in g.edge_types:
        if "service" not in (et[0], et[2]):
            out[et].edge_index = g[et].edge_index.clone()
    out.window = g.window; out.split = g.split
    return out


for variant in VARIANTS:
    gs = [strip_service(g) for g in torch.load(WORK / "window_graphs.pt", weights_only=False)]
    if variant == "temporal":
        off = 0
        for g in gs:
            n = int(g["flow"].num_nodes); g["flow"].x = torch.cat([g["flow"].x, torch.tensor(T[off:off + n])], 1); off += n
        assert off == len(T)
    train_g = [g for g in gs if g.split == "train"]
    val_g = [g for g in gs if g.split == "val"]
    test_g = [g for g in gs if g.split == "test"]
    et = gs[0].edge_types
    print("VARIANT", variant, "dim", gs[0]["flow"].x.shape[1], "n", len(train_g), len(val_g), len(test_g), flush=True)
    runs = []; probs_tgt = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = HeteroGAT(et); opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4); loss_fn = torch.nn.CrossEntropyLoss()
        best_state, best_val, best_ep, bad = None, -1.0, -1, 0
        for ep in range(1, 41):
            model.train(); total = 0.0; nn = 0
            import time
            t0 = time.time()
            for g in train_g:
                opt.zero_grad(); logits = model(g.x_dict, g.edge_index_dict); y = g["flow"].y
                loss = loss_fn(logits, y); loss.backward(); opt.step(); total += float(loss.detach()) * y.numel(); nn += y.numel()
            yv, pv = collect(model, val_g); vauc = float(roc_auc_score(yv, pv))
            if vauc > best_val + 1e-5:
                best_val, best_ep, bad = vauc, ep, 0; best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            print(variant, seed, "ep", ep, "loss", round(total / nn, 4), "val_auc", round(vauc, 4), "best", round(best_val, 4), "sec", round(time.time() - t0, 1), flush=True)
            if bad >= 6: break
        model.load_state_dict(best_state)
        yv, pv = collect(model, val_g); th = best_f1_threshold(yv, pv)
        yt, pt = collect(model, test_g); probs_tgt.append(pt)
        run = {"seed": seed, "best_epoch": best_ep, "best_val_auroc": best_val, "val_best_f1_threshold": th,
               "test_default_0.5": metrics(yt, pt, 0.5), "test_val_thr": metrics(yt, pt, th)}
        runs.append(run)
        print("RESULT", variant, seed, "best_ep", best_ep, "test_auc", round(run["test_default_0.5"]["auroc"], 4),
              "test_ap", round(run["test_default_0.5"]["average_precision"], 4),
              "rec@val", round(run["test_val_thr"]["attack_recall"], 4), "fpr@val", round(run["test_val_thr"]["false_positive_rate"], 4),
              "f1@val", round(run["test_val_thr"]["attack_f1"], 4), flush=True)
        np.savez_compressed(OUT / f"preds_{variant}_seed{seed}.npz", y_val=yv, p_val=pv, y_test=yt, p_test=pt)
        torch.save(model.state_dict(), OUT / f"gat_{variant}_seed{seed}.pt")
    # 3-seed ensemble; threshold from mean val probs
    pv_mean = np.mean([np.load(OUT / f"preds_{variant}_seed{s}.npz")["p_val"] for s in SEEDS], 0)
    pt_mean = np.mean(probs_tgt, 0)
    yv = np.concatenate([g["flow"].y.numpy() for g in val_g]); yt = np.concatenate([g["flow"].y.numpy() for g in test_g])
    th_mean = best_f1_threshold(yv, pv_mean)
    ens = {"n_seeds": len(SEEDS), "val_threshold": th_mean,
           "test_default_0.5": metrics(yt, pt_mean, 0.5), "test_val_thr": metrics(yt, pt_mean, th_mean)}
    all_res["variants"][variant] = {"runs": runs, "ensemble": ens}
    print("ENSEMBLE", variant, {k: round(ens["test_default_0.5"][k], 4) for k in ["auroc", "average_precision", "attack_recall", "false_positive_rate"]},
          "val_thr", {k: round(ens["test_val_thr"][k], 4) for k in ["attack_recall", "false_positive_rate", "attack_f1"]}, flush=True)

with open(OUT / "botnet_gat_noport_metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
