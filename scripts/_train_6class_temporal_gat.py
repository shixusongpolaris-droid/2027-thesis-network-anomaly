# -*- coding: utf-8 -*-
"""Six-class GAT with causal cross-window persistence features.

Usage: python scripts/_train_6class_temporal_gat.py [--with-struct] [--with-host-struct]

Default: 76 flow + 23 temporal features.
--with-struct: additionally append the 16 within-window graph descriptors.
--with-host-struct: add within-window degree/uniqueness descriptors to host and
service nodes instead of appending them to flow nodes.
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

torch.set_num_threads(4)
WD = Path(EXPERIMENTS) / "window_graphs_6class"
FEAT_DIR = Path(EXPERIMENTS) / "window_graphs_7class"
WITH_STRUCT = "--with-struct" in sys.argv[1:]
WITH_HOST_STRUCT = "--with-host-struct" in sys.argv[1:]
FOCAL = "--focal" in sys.argv[1:]
if WITH_HOST_STRUCT:
    TAG = "temporal_hoststruct"
elif WITH_STRUCT:
    TAG = "temporal_struct"
elif FOCAL:
    TAG = "temporal_focal"
else:
    TAG = "temporal_only"
OUT = Path(EXPERIMENTS) / f"six_class_{TAG}_gat"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
SEEDS = [int(x) for x in os.environ.get("THESIS_SEEDS", "42,2027,3407").split(",") if x.strip()]

graphs = torch.load(WD / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(WD / "window_split_6class.csv")
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
train_g = [g for g in graphs if split_map[str(g.window)] == "train"]
val_g = [g for g in graphs if split_map[str(g.window)] == "val"]
test_g = [g for g in graphs if split_map[str(g.window)] == "test"]
edge_types = graphs[0].edge_types

# Causal temporal persistence descriptors.
tf = pd.read_pickle(FEAT_DIR / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c != "window"]
T = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0))
train_row_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])
mu = T[train_row_mask].mean(0); sd = T[train_row_mask].std(0); sd[sd < 1e-6] = 1.0
T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
assert len(T) == sum(int(g["flow"].num_nodes) for g in graphs)

# Optional within-window graph descriptors.
if WITH_STRUCT:
    sf = pd.read_pickle(FEAT_DIR / "graph_structure_features.pkl")
    S = sf[list(range(16))].to_numpy(dtype=np.float32)
    smu = S[train_row_mask].mean(0); ssd = S[train_row_mask].std(0); ssd[ssd < 1e-6] = 1.0
    S = np.clip((S - smu) / ssd, -20, 20).astype(np.float32)
else:
    S = None

if WITH_HOST_STRUCT:
    host_extras = []
    service_extras = []
    for g in graphs:
        n = int(g["flow"].num_nodes); h = int(g["host"].num_nodes); s = int(g["service"].num_nodes)
        he = g["flow", "to", "host"].edge_index.numpy()
        se = g["flow", "to", "service"].edge_index.numpy()
        si, di = he[1, :n], he[1, n:2 * n]
        svi = se[1, :n]
        out_flows = np.bincount(si, minlength=h).astype(np.float32)
        in_flows = np.bincount(di, minlength=h).astype(np.float32)
        frames = pd.DataFrame({"si": si, "di": di, "svi": svi})
        src_stats = frames.groupby("si").agg(dst_u=("di", "nunique"), svc_u=("svi", "nunique")).reindex(range(h), fill_value=0)
        dst_stats = frames.groupby("di").agg(src_u=("si", "nunique"), svc_u=("svi", "nunique")).reindex(range(h), fill_value=0)
        svc_stats = frames.groupby("svi").agg(src_u=("si", "nunique"), dst_u=("di", "nunique")).reindex(range(s), fill_value=0)
        host_extras.append(np.column_stack([
            np.log1p(out_flows), np.log1p(in_flows),
            src_stats["dst_u"].to_numpy(), src_stats["svc_u"].to_numpy(),
            dst_stats["src_u"].to_numpy(), dst_stats["svc_u"].to_numpy(),
        ]).astype(np.float32))
        service_extras.append(np.column_stack([
            svc_stats["src_u"].to_numpy(), svc_stats["dst_u"].to_numpy(),
        ]).astype(np.float32))
    # Standardize with training-node statistics only.
    h_train = np.concatenate([x for x, g in zip(host_extras, graphs) if split_map[str(g.window)] == "train"], axis=0)
    s_train = np.concatenate([x for x, g in zip(service_extras, graphs) if split_map[str(g.window)] == "train"], axis=0)
    hmu, hsd = h_train.mean(0), h_train.std(0); hsd[hsd < 1e-6] = 1.0
    smu, ssd = s_train.mean(0), s_train.std(0); ssd[ssd < 1e-6] = 1.0
    for g, hx, sx in zip(graphs, host_extras, service_extras):
        hx = np.clip((hx - hmu) / hsd, -20, 20)
        sx = np.clip((sx - smu) / ssd, -20, 20)
        g["host"].x = torch.cat([g["host"].x, torch.tensor(hx, dtype=torch.float32)], dim=1)
        g["service"].x = torch.cat([g["service"].x, torch.tensor(sx, dtype=torch.float32)], dim=1)
    print("host_feat_dim", graphs[0]["host"].x.shape[1],
          "service_feat_dim", graphs[0]["service"].x.shape[1], flush=True)

offset = 0
for g in graphs:
    n = int(g["flow"].num_nodes)
    extra = [torch.tensor(T[offset:offset + n])]
    if S is not None:
        extra.insert(0, torch.tensor(S[offset:offset + n]))
    g["flow"].x = torch.cat([g["flow"].x] + extra, dim=1)
    offset += n
assert offset == len(T)
train_g = [g for g in graphs if split_map[str(g.window)] == "train"]
val_g = [g for g in graphs if split_map[str(g.window)] == "val"]
test_g = [g for g in graphs if split_map[str(g.window)] == "test"]
print("TAG", TAG, "flow_feat_dim", graphs[0]["flow"].x.shape[1], flush=True)


class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout

    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


def collect(model, gs):
    model.eval(); ys = []; ps = []
    with torch.no_grad():
        for g in gs:
            p = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            ys.append(g["flow"].y.cpu().numpy()); ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)


def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(6)), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(6)},
        "confusion": confusion_matrix(y, pred, labels=list(range(6))).tolist(),
    }


all_res = {"tag": TAG, "feature_dim": int(graphs[0]["flow"].x.shape[1]), "seeds": SEEDS, "classes": CLASSES, "runs": []}
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    model = HeteroGAT()
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_state, best_val, best_ep, bad = None, -1.0, -1, 0
    for ep in range(1, 61):
        model.train(); total = 0.0; n = 0
        for g in train_g:
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            y = g["flow"].y
            if FOCAL:
                logp = F.log_softmax(logits, dim=1)
                logpt = logp.gather(1, y.view(-1, 1)).squeeze(1)
                loss = ((1.0 - torch.exp(logpt)) ** 2.0 * (-logpt)).mean()
            else:
                loss = loss_fn(logits, y)
            loss.backward(); opt.step()
            total += float(loss.detach()) * g["flow"].num_nodes; n += g["flow"].num_nodes
        yv, pv = collect(model, val_g)
        vf1 = float(f1_score(yv, pv.argmax(1), average="macro", zero_division=0))
        if vf1 > best_val + 1e-5:
            best_val, best_ep, bad = vf1, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            print("TAG", TAG, "seed", seed, "ep", ep, "loss", round(total / n, 4),
                  "val_f1", round(vf1, 4), "best", round(best_val, 4), flush=True)
        if bad >= 6:
            print("early stop", TAG, seed, ep, flush=True); break
    model.load_state_dict(best_state)
    yt, pt = collect(model, test_g)
    m = met(yt, pt)
    m["seed"] = seed; m["best_epoch"] = best_ep; m["best_val_macro_f1"] = float(best_val)
    all_res["runs"].append(m)
    torch.save(model.state_dict(), OUT / f"gat_seed{seed}.pt")
    print("RESULT", TAG, seed, round(m["accuracy"], 4), round(m["macro_f1"], 4), flush=True)

with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=1)
rows = []
for r in all_res["runs"]:
    rows.append({"model": TAG, "seed": r["seed"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                 **{f"{c}_f1": r["per_class"][c]["f1"] for c in CLASSES}})
runs_df = pd.DataFrame(rows)
runs_df.to_csv(OUT / "runs.csv", index=False)
summary = runs_df.drop(columns=["seed"]).groupby("model").agg(["mean", "std"])
summary.columns = ["_".join([a, b]) for a, b in summary.columns]
summary.reset_index().to_csv(OUT / "summary.csv", index=False)
print(summary.round(4).to_string(), flush=True)
print("saved", OUT, flush=True)
