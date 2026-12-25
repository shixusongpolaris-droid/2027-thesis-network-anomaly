# -*- coding: utf-8 -*-
"""Final six-class temporal GAT heterogeneous-graph ablation (3 seeds).

Variants:
  full_hetero    : flow->host + flow->service, per-relation GAT parameters (main)
  homogeneous    : all nodes/edges collapsed into one homogeneous GAT
  no_host        : only flow<->service edges
  no_service     : only flow<->host edges
  shared_params  : hetero node/edge types, but one GAT parameter set shared over all relations
  mlp_flow_only  : no message passing, MLP on 99-d flow input

All variants use the same six-class split, 76 flow features + 23 causal temporal
features and plain CE (matching the main temporal GAT). Val Macro-F1 early stop.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.data import HeteroData, Data
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

torch.set_num_threads(4)
WD = Path(EXPERIMENTS) / "window_graphs_6class"
FEAT_DIR = Path(EXPERIMENTS) / "window_graphs_7class"
OUT = Path(EXPERIMENTS) / "six_class_hetero_ablation"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
SEEDS = [42, 2027, 3407]

# ---- load graphs and final temporal features ----
graphs = torch.load(WD / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(WD / "window_split_6class.csv")
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
tf = pd.read_pickle(FEAT_DIR / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c != "window"]
T = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0))
train_row_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])
mu = T[train_row_mask].mean(0); sd = T[train_row_mask].std(0); sd[sd < 1e-6] = 1.0
T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
assert len(T) == sum(int(g["flow"].num_nodes) for g in graphs)
assert (tf["window"].astype(str).to_numpy() == np.concatenate([[str(g.window)] * int(g["flow"].num_nodes) for g in graphs])).all()

# append temporal features to every flow node
off = 0
for g in graphs:
    n = int(g["flow"].num_nodes)
    g["flow"].x = torch.cat([g["flow"].x, torch.tensor(T[off:off + n])], dim=1)
    assert g["flow"].x.shape[1] == 99
    off += n

train_g = [g for g in graphs if split_map[str(g.window)] == "train"]
val_g = [g for g in graphs if split_map[str(g.window)] == "val"]
test_g = [g for g in graphs if split_map[str(g.window)] == "test"]
print("graphs", len(train_g), len(val_g), len(test_g), "dim", graphs[0]["flow"].x.shape[1], flush=True)
edge_types = graphs[0].edge_types


def subset_graph(g, keep_nodes):
    out = HeteroData()
    for ntype in ["flow", "host", "service"]:
        if ntype in keep_nodes:
            out[ntype].x = g[ntype].x.clone()
    out["flow"].y = g["flow"].y.clone()
    for et in g.edge_types:
        if et[0] in keep_nodes and et[2] in keep_nodes:
            out[et].edge_index = g[et].edge_index.clone()
    out.window = g.window
    return out


def to_homo(g):
    N = int(g["flow"].num_nodes); H = int(g["host"].num_nodes); S = int(g["service"].num_nodes)
    D = g["flow"].x.shape[1]
    def pad(x):
        if x.shape[1] < D:
            return torch.cat([x, torch.zeros(x.size(0), D - x.shape[1])], dim=1)
        return x
    x = torch.cat([g["flow"].x, pad(g["host"].x), pad(g["service"].x)], dim=0)
    edge_index = torch.cat([g[et].edge_index for et in g.edge_types], dim=1)
    y = torch.cat([g["flow"].y, torch.full((H + S,), -1, dtype=torch.long)])
    d = Data(x=x, edge_index=edge_index, y=y)
    d.flow_n = N; d.window = g.window
    return d


def to_shared_padded(g):
    """Hetero graph with all node features padded to 99 so one GATConv can be shared."""
    out = HeteroData()
    D = g["flow"].x.shape[1]
    for ntype in ["flow", "host", "service"]:
        x = g[ntype].x
        if x.shape[1] < D:
            x = torch.cat([x, torch.zeros(x.size(0), D - x.shape[1])], dim=1)
        out[ntype].x = x.clone()
    out["flow"].y = g["flow"].y.clone()
    for et in g.edge_types:
        out[et].edge_index = g[et].edge_index.clone()
    out.window = g.window
    return out


full_et = edge_types
no_host_et = [et for et in full_et if "host" not in (et[0], et[2])]
no_service_et = [et for et in full_et if "service" not in (et[0], et[2])]
print("edge types", full_et, "no_host", no_host_et, "no_service", no_service_et, flush=True)


class HeteroGAT(torch.nn.Module):
    def __init__(self, ets, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in ets}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in ets}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, xd, ed):
        x = self.conv1(xd, ed); x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed); x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


class HeteroGATShared(torch.nn.Module):
    """Same hetero topology/node types, but one parameter set shared by all relations."""
    def __init__(self, ets, in_dim=99, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__()
        c1 = GATConv(in_dim, hidden, heads=heads, add_self_loops=False, dropout=0.2)
        self.conv1 = HeteroConv({et: c1 for et in ets}, aggr="sum")
        c2 = GATConv(hidden * heads, hidden, heads=1, add_self_loops=False, dropout=0.2)
        self.conv2 = HeteroConv({et: c2 for et in ets}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, xd, ed):
        x = self.conv1(xd, ed); x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed); x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


class HomoGAT(torch.nn.Module):
    def __init__(self, in_dim=99, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden, heads=heads, add_self_loops=False, dropout=0.2)
        self.conv2 = GATConv(hidden * heads, hidden, heads=1, add_self_loops=False, dropout=0.2)
        self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index)); x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        return self.lin(x)


class MLP(torch.nn.Module):
    def __init__(self, in_dim=99, hidden=64, dropout=0.3, out=6):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
                                       torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
                                       torch.nn.Linear(hidden, out))
    def forward(self, x):
        return self.net(x)


def collect(kind, model, gs):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for g in gs:
            if kind == "hetero":
                logits = model(g.x_dict, g.edge_index_dict); y = g["flow"].y
            elif kind == "homo":
                logits = model(g.x, g.edge_index)[:g.flow_n]; y = g.y[:g.flow_n]
            elif kind == "mlp":
                logits = model(g["flow"].x); y = g["flow"].y
            else:
                raise ValueError(kind)
            ps.append(F.softmax(logits, dim=1).cpu().numpy()); ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(6)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(6)},
            "confusion": confusion_matrix(y, pred, labels=list(range(6))).tolist()}


def train_variant(kind, name, train_data, val_data, test_data, ctor, val_ets=None):
    print("TRAIN", name, flush=True)
    all_runs = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        if kind == "hetero" or kind == "hetero_shared":
            model = ctor(val_ets)
        else:
            model = ctor()
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()
        best_state, best_val, best_ep, bad = None, -1.0, -1, 0
        for ep in range(1, 61):
            model.train(); total = 0.0; nn = 0
            for i, g in enumerate(train_data):
                opt.zero_grad()
                if kind == "hetero" or kind == "hetero_shared":
                    logits = model(g.x_dict, g.edge_index_dict); y = g["flow"].y
                elif kind == "homo":
                    logits = model(g.x, g.edge_index)[:g.flow_n]; y = g.y[:g.flow_n]
                else:
                    logits = model(g["flow"].x); y = g["flow"].y
                loss = loss_fn(logits, y); loss.backward(); opt.step()
                total += float(loss.detach()) * y.numel(); nn += y.numel()
            yv, pv = collect("homo" if kind == "homo" else ("mlp" if kind == "mlp" else "hetero"), model, val_data)
            vf1 = float(f1_score(yv, pv.argmax(1), average="macro", zero_division=0))
            if vf1 > best_val + 1e-5:
                best_val, best_ep, bad = vf1, ep, 0; best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if ep == 1 or ep % 10 == 0:
                print(name, seed, "ep", ep, "loss", round(total / nn, 4), "val", round(vf1, 4), "best", round(best_val, 4), flush=True)
            if bad >= 6:
                break
        model.load_state_dict(best_state)
        yt, pt = collect("homo" if kind == "homo" else ("mlp" if kind == "mlp" else "hetero"), model, test_data)
        m = met(yt, pt); m["seed"] = seed; m["best_epoch"] = best_ep; m["best_val_macro_f1"] = best_val
        all_runs.append(m)
        print("RESULT", name, seed, round(m["accuracy"], 4), round(m["macro_f1"], 4), "ep", best_ep, flush=True)
    return all_runs


# Prepare variant data.
full_train, full_val, full_test = train_g, val_g, test_g
homo = ([to_homo(g) for g in train_g], [to_homo(g) for g in val_g], [to_homo(g) for g in test_g])
nh = ([subset_graph(g, {"flow", "service"}) for g in train_g],
      [subset_graph(g, {"flow", "service"}) for g in val_g],
      [subset_graph(g, {"flow", "service"}) for g in test_g])
ns = ([subset_graph(g, {"flow", "host"}) for g in train_g],
      [subset_graph(g, {"flow", "host"}) for g in val_g],
      [subset_graph(g, {"flow", "host"}) for g in test_g])
shared = ([to_shared_padded(g) for g in train_g], [to_shared_padded(g) for g in val_g], [to_shared_padded(g) for g in test_g])
ml = (train_g, val_g, test_g)

res = {"classes": CLASSES, "seeds": SEEDS, "feature_dim": 99,
       "protocol": "6-class CICIDS2017 split 212/43/52; 76 flow+23 temporal; plain CE; val Macro-F1 early stop; same seeds for every variant",
       "variants": {}}
res["variants"]["full_hetero"] = train_variant("hetero", "full_hetero", full_train, full_val, full_test, lambda ets: HeteroGAT(ets), val_ets=full_et)
res["variants"]["homogeneous"] = train_variant("homo", "homogeneous", homo[0], homo[1], homo[2], lambda: HomoGAT())
res["variants"]["no_host"] = train_variant("hetero", "no_host", nh[0], nh[1], nh[2], lambda ets: HeteroGAT(ets), val_ets=no_host_et)
res["variants"]["no_service"] = train_variant("hetero", "no_service", ns[0], ns[1], ns[2], lambda ets: HeteroGAT(ets), val_ets=no_service_et)
res["variants"]["shared_params"] = train_variant("hetero_shared", "shared_params", shared[0], shared[1], shared[2], lambda ets: HeteroGATShared(ets), val_ets=full_et)
res["variants"]["mlp_flow_only"] = train_variant("mlp", "mlp_flow_only", ml[0], ml[1], ml[2], lambda: MLP())

with open(OUT / "hetero_ablation_metrics.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)

rows = []
for name, runs in res["variants"].items():
    for r in runs:
        rows.append({"variant": name, "seed": r["seed"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     **{f"{c}_f1": r["per_class"][c]["f1"] for c in CLASSES}})
rdf = pd.DataFrame(rows); rdf.to_csv(OUT / "hetero_ablation_runs.csv", index=False)
summary = rdf.drop(columns=["seed"]).groupby("variant").agg(["mean", "std"])
summary.columns = ["_".join(c) for c in summary.columns]; summary.reset_index().to_csv(OUT / "hetero_ablation_summary.csv", index=False)
print(summary.reset_index()[["variant", "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std"]].round(4).to_string(index=False), flush=True)
print("saved", OUT, flush=True)
