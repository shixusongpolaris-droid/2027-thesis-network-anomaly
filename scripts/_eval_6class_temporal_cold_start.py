# -*- coding: utf-8 -*-
"""Cold-start proxy for the temporal six-class GAT.

We evaluate the trained five-seed temporal GAT on the test windows twice:
1. real causal temporal features (reference);
2. all temporal-history features replaced by their no-history raw state
   (counts=0, last_gap=61, streak=0, gap_cv=0), standardized with train stats.

This measures reliance on prior-window history.  It is a proxy: the test split
follows the training/validation activity in time, so the real temporal features
contain warm-start context.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

WD = Path(EXPERIMENTS) / "window_graphs_6class"
FD = Path(EXPERIMENTS) / "window_graphs_7class"
MODEL_DIR = Path(EXPERIMENTS) / "six_class_temporal_only_gat"
OUT = Path(EXPERIMENTS) / "six_class_temporal_coldstart"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 2027, 3407, 2024, 2025]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]

graphs = torch.load(WD / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(WD / "window_split_6class.csv")
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
test_positions, offset = [], 0
for i, g in enumerate(graphs):
    if split_map[str(g.window)] == "test":
        test_positions.append((i, offset, int(g["flow"].num_nodes)))
    offset += int(g["flow"].num_nodes)
test_g = [graphs[i] for i, _, _ in test_positions]
train_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])

tf = pd.read_pickle(FD / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c != "window"]
raw = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
T_full = raw.copy(); T_full[:, log_cols] = np.log1p(np.maximum(T_full[:, log_cols], 0))
mu = T_full[train_mask].mean(0); sd = T_full[train_mask].std(0); sd[sd < 1e-6] = 1.0
T_full = np.clip((T_full - mu) / sd, -20, 20).astype(np.float32)

# no-history raw state: counts/windows/streaks/cv=0, last gap=61
nohist = np.zeros_like(raw)
for i, c in enumerate(TCOLS):
    if c.endswith("last_gap"):
        nohist[:, i] = 61.0
T_nohist = nohist.copy(); T_nohist[:, log_cols] = np.log1p(np.maximum(T_nohist[:, log_cols], 0))
T_nohist = np.clip((T_nohist - mu) / sd, -20, 20).astype(np.float32)

edge_types = graphs[0].edge_types
class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, xd, ed):
        x = self.conv1(xd, ed); x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed); x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])

def probs_for(T):
    out = []
    with torch.no_grad():
        for seed in SEEDS:
            m = HeteroGAT()
            m.load_state_dict(torch.load(MODEL_DIR / f"gat_seed{seed}.pt", weights_only=True))
            m.eval(); ps = []
            for i, off, n in test_positions:
                g = graphs[i]
                x = torch.cat([g["flow"].x, torch.tensor(T[off:off + n])], dim=1)
                xd = dict(g.x_dict); xd["flow"] = x
                ps.append(F.softmax(m(xd, g.edge_index_dict), dim=1).numpy())
            out.append(np.concatenate(ps))
    return np.mean(out, axis=0)

y = np.concatenate([g["flow"].y.numpy() for g in test_g])
rows = []
for name, T in [("real_temporal", T_full), ("no_history", T_nohist)]:
    p = probs_for(T); pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(6)), zero_division=0)
    r = {"mode": name, "accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
         "per_class_f1": {CLASSES[i]: float(f1[i]) for i in range(6)},
         "confusion": confusion_matrix(y, pred, labels=list(range(6))).tolist()}
    rows.append(r); print(name, "accuracy", round(r["accuracy"], 4), "macro", round(r["macro_f1"], 4), flush=True)
with open(OUT / "coldstart_metrics.json", "w", encoding="utf-8") as f:
    json.dump({"seeds": SEEDS, "n_test_flows": int(len(y)), "results": rows}, f, ensure_ascii=False, indent=1)
pd.DataFrame([{**{"mode": r["mode"]}, **{k: r[k] for k in ["accuracy", "macro_f1"]}, **{f"{c}_f1": r["per_class_f1"][c] for c in CLASSES}} for r in rows]).to_csv(OUT / "coldstart_metrics.csv", index=False)
print("saved", OUT, flush=True)
