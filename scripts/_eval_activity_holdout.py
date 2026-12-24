# -*- coding: utf-8 -*-
"""Strict activity holdout: test on later, gap-separated attack episodes.

Classes with only one episode (Botnet) are excluded; the remaining 5 classes
(Normal, Scan, DoS/DDoS, BruteForce, WebAttack) are trained/evaluated without
any window of the test episode appearing in train or val.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

torch.set_num_threads(4)
OUT = Path(EXPERIMENTS) / "activity_holdout"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEEDS = [42, 2027, 3407]

base_split = pd.read_csv(Path(EXPERIMENTS) / "window_graphs_6class" / "window_split_6class.csv")
base_split["window_1min"] = pd.to_datetime(base_split["window_1min"])
base_split = base_split.sort_values("window_1min").reset_index(drop=True)
new_split = pd.Series(index=base_split.index, dtype=object)
for cls, g in base_split.groupby("dominant_6"):
    if cls == "Botnet":
        continue
    g = g.sort_values("window_1min")
    gap = g["window_1min"].diff().dt.total_seconds() / 60.0
    episode = (gap > 5).cumsum()
    groups = [q.sort_values("window_1min")["window_1min"].tolist() for _, q in g.groupby(episode)]
    if len(groups) == 2:
        n = len(groups[0])
        cut = max(1, int(0.85 * n))
        tr, va, te = groups[0][:cut], groups[0][cut:], groups[1]
    elif len(groups) > 2:
        tr, va, te = sum(groups[:-2], []), groups[-2], groups[-1]
    else:
        raise ValueError(f"no separate episode for {cls}")
    for ws, lab in [(tr, "train"), (va, "val"), (te, "test")]:
        new_split.loc[base_split["window_1min"].isin(ws)] = lab

act = base_split[["window_1min", "dominant_6"]].copy()
act["split"] = new_split
act = act[act["dominant_6"] != "Botnet"].copy()
if act["split"].isna().any():
    raise ValueError("unassigned windows")
act.to_csv(OUT / "window_split_activity_holdout.csv", index=False)
print(act.groupby("split").size().to_dict(), flush=True)
print(pd.crosstab(act["dominant_6"], act["split"]).to_string(), flush=True)

all_graphs = torch.load(Path(EXPERIMENTS) / "window_graphs_6class" / "six_window_graphs.pt", weights_only=False)
keep_windows = set(act["window_1min"].astype(str))
split_map = {str(r.window_1min): r.split for r in act.itertuples()}
kept_graphs = [g for g in all_graphs if str(g.window) in keep_windows]
kept_row_mask = np.concatenate([np.full(int(g["flow"].num_nodes), str(g.window) in keep_windows) for g in all_graphs])
print("kept graphs", len(kept_graphs), "flows", int(kept_row_mask.sum()), flush=True)
assert all(not (g["flow"].y == 5).any() for g in kept_graphs)

tf = pd.read_pickle(Path(EXPERIMENTS) / "window_graphs_7class" / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c != "window"]
raw = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
raw[:, log_cols] = np.log1p(np.maximum(raw[:, log_cols], 0))
train_windows = set(act.loc[act["split"] == "train", "window_1min"].astype(str))
train_rows = tf["window"].astype(str).isin(train_windows).to_numpy()
mu = raw[train_rows].mean(0); sd = raw[train_rows].std(0); sd[sd < 1e-6] = 1.0
T_all = np.clip((raw - mu) / sd, -20, 20).astype(np.float32)
T_kept = T_all[kept_row_mask]


def read_metric(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(5)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(5)},
            "confusion": confusion_matrix(y, pred, labels=list(range(5))).tolist()}


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=32, heads=4, dropout=0.3, out=5):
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
    model.eval(); ys = []; ps = []
    with torch.no_grad():
        for g in gs:
            lt = model(g.x_dict, g.edge_index_dict)
            if lt.shape[1] != 5:
                raise ValueError(lt.shape)
            ps.append(F.softmax(lt, dim=1).cpu().numpy()); ys.append(g["flow"].y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


all_res = {"classes": CLASSES, "seeds": SEEDS, "variants": {}}
for variant in ["static", "temporal"]:
    graphs = torch.load(Path(EXPERIMENTS) / "window_graphs_6class" / "six_window_graphs.pt", weights_only=False)
    graphs = [g for g in graphs if str(g.window) in keep_windows]
    if variant == "temporal":
        off = 0
        for g in graphs:
            n = int(g["flow"].num_nodes)
            g["flow"].x = torch.cat([g["flow"].x, torch.tensor(T_kept[off:off + n])], dim=1)
            off += n
        assert off == len(T_kept)
    train_g = [g for g in graphs if split_map[str(g.window)] == "train"]
    val_g = [g for g in graphs if split_map[str(g.window)] == "val"]
    test_g = [g for g in graphs if split_map[str(g.window)] == "test"]
    edge_types = graphs[0].edge_types
    print("VARIANT", variant, "dims", graphs[0]["flow"].x.shape[1], "n", len(train_g), len(val_g), len(test_g), flush=True)
    runs = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = HeteroGAT(edge_types)
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()
        best_state, best_val, best_ep, bad = None, -1.0, -1, 0
        for ep in range(1, 61):
            model.train(); total = 0.0; n = 0
            for g in train_g:
                opt.zero_grad(); logits = model(g.x_dict, g.edge_index_dict); loss = loss_fn(logits, g["flow"].y)
                loss.backward(); opt.step(); total += float(loss.detach()) * g["flow"].num_nodes; n += g["flow"].num_nodes
            yv, pv = collect(model, val_g)
            vf1 = float(f1_score(yv, pv.argmax(1), average="macro", zero_division=0))
            if vf1 > best_val + 1e-5:
                best_val, best_ep, bad = vf1, ep, 0; best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if ep == 1 or ep % 10 == 0:
                print(variant, seed, "ep", ep, "loss", round(total / n, 4), "val", round(vf1, 4), "best", round(best_val, 4), flush=True)
            if bad >= 6:
                break
        model.load_state_dict(best_state)
        yt, pt = collect(model, test_g)
        m = read_metric(yt, pt); m["seed"] = seed; m["best_epoch"] = best_ep; m["best_val_macro_f1"] = best_val
        runs.append(m)
        print("RESULT", variant, seed, round(m["accuracy"], 4), round(m["macro_f1"], 4), flush=True)
    all_res["variants"][variant] = runs

with open(OUT / "activity_holdout_metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=1)
rows = []
for variant, runs in all_res["variants"].items():
    for r in runs:
        rows.append({"variant": variant, "seed": r["seed"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     **{f"{c}_f1": r["per_class"][c]["f1"] for c in CLASSES}})
df = pd.DataFrame(rows); df.to_csv(OUT / "activity_holdout_runs.csv", index=False)
print(df.groupby("variant")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4).to_string(), flush=True)
print("saved", OUT, flush=True)
