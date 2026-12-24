# -*- coding: utf-8 -*-
"""Target-domain sanity check: can the heterogeneous GAT learn CIC-DDoS2019?

This is not a cross-dataset transfer experiment.  It trains on the target train
split and evaluates on the chronological target test split, mirroring the
in-domain XGBoost baseline used in the external validation report.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

torch.set_num_threads(4)
WORK = Path(EXPERIMENTS) / "cicddos2019"
GRAPH_DIR = WORK / "window_graphs"
OUT = WORK / "gnn_in_domain"
OUT.mkdir(parents=True, exist_ok=True)


def load_graphs():
    graphs = torch.load(GRAPH_DIR / "cicddos_window_graphs.pt", weights_only=False)
    split = pd.read_csv(WORK / "window_split.csv")
    split["minute"] = pd.to_datetime(split["minute"])
    smap = {str(m): s for m, s in zip(split["minute"], split["split"])}
    return (
        [g for g in graphs if smap[str(g.window)] == "train"],
        [g for g in graphs if smap[str(g.window)] == "val"],
        [g for g in graphs if smap[str(g.window)] == "test"],
    )


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=32, heads=4, dropout=0.3, out=2):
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


def collect(model, graphs):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for g in graphs:
            prob = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            ys.append(g["flow"].y_binary.cpu().numpy())
            ps.append(prob)
    return np.concatenate(ys), np.concatenate(ps)


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    denom = np.maximum(precision[:-1] + recall[:-1], 1e-12)
    f1 = 2 * precision[:-1] * recall[:-1] / denom
    i = int(np.argmax(f1))
    return float(thresholds[i])


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "auroc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "attack_precision": float(tp / max(tp + fp, 1)),
        "attack_recall": float(tp / max(tp + fn, 1)),
        "attack_f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


train_g, val_g, test_g = load_graphs()
edge_types = train_g[0].edge_types
print("graphs", len(train_g), len(val_g), len(test_g), "edge_types", edge_types, flush=True)

results = {"note": "in-domain binary HeteroGAT on CIC-DDoS2019 train/val/test; no CICIDS weights", "seeds": [42]}
runs = []
models = []
for seed in [42]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HeteroGAT(edge_types, out=2)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_state, best_val, best_ep, bad = None, -1.0, -1, 0
    for ep in range(1, 61):
        model.train()
        total = n_flows = 0.0
        for g in train_g:
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            y = g["flow"].y_binary
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total += float(loss) * y.numel()
            n_flows += y.numel()
        yv, pv = collect(model, val_g)
        v_auc = float(roc_auc_score(yv, pv[:, 1]))
        if v_auc > best_val + 1e-5:
            best_val, best_ep, bad = v_auc, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            print("ep", ep, "loss", round(total / n_flows, 4), "val_auroc", round(v_auc, 4),
                  "best", round(best_val, 4), flush=True)
        if bad >= 6:
            print("early stop", ep, flush=True)
            break
    model.load_state_dict(best_state)
    yt, pt = collect(model, test_g)
    th = best_f1_threshold(yv, pv[:, 1])
    run = {
        "seed": seed,
        "best_epoch_by_val_auroc": best_ep,
        "best_val_auroc": best_val,
        "test_default_0.5": metrics(yt, pt[:, 1], 0.5),
        "test_target_val_best_f1": metrics(yt, pt[:, 1], th),
    }
    results["run"] = run
    models.append(model)
    torch.save(model.state_dict(), OUT / f"gat_binary_seed{seed}.pt")
    pred = pd.DataFrame({
        "y_true": yt,
        "p_attack": pt[:, 1],
        "window": np.concatenate([[g.window] * len(g["flow"].subtype) for g in test_g]),
        "subtype": np.concatenate([g["flow"].subtype for g in test_g]),
    })
    pred.to_csv(OUT / f"test_predictions_seed{seed}.csv", index=False)
    print(json.dumps(run, ensure_ascii=False, indent=1), flush=True)

with open(OUT / "gnn_in_domain_metrics.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
