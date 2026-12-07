# -*- coding: utf-8 -*-
import os, sys, json, time, copy
sys.path.insert(0, r"D:\工作区\_pylibs")
sys.path.insert(1, r"D:\工作区\_pylibs_pyg")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from torch_geometric.data import HeteroData, Data
from torch_geometric.transforms import ToUndirected
from torch_geometric.nn import HeteroConv, GATConv

BASE = r"D:\工作区\datasets\experiments"
WD = os.path.join(BASE, "window_graphs_4class")
OUT = os.path.join(BASE, "ablation")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)

CLASSES = ["Normal", "Scan", "DDoS", "Botnet"]
C2I = {c: i for i, c in enumerate(CLASSES)}
DEVICE = torch.device("cpu")

graphs = torch.load(os.path.join(WD, "friday_window_graphs_4class.pt"), weights_only=False)
split_df = pd.read_csv(os.path.join(WD, "window_split_4class.csv"))
split_df["window_1min"] = pd.to_datetime(split_df["window_1min"])
split_map = {str(r.window_1min): r.split for r in split_df.itertuples()}
train_g = [g for g in graphs if split_map[g.window] == "train"]
val_g = [g for g in graphs if split_map[g.window] == "val"]
test_g = [g for g in graphs if split_map[g.window] == "test"]
print("graphs", len(train_g), len(val_g), len(test_g))

# ---------- subset / homogeneous conversion ----------
def subset_graph(g, keep_host=True, keep_service=True):
    out = HeteroData()
    out["flow"].x = g["flow"].x
    out["flow"].y = g["flow"].y
    out.window = g.window
    if keep_host:
        out["host"].x = g["host"].x
        out["flow", "to", "host"].edge_index = g["flow", "to", "host"].edge_index
    if keep_service:
        out["service"].x = g["service"].x
        out["flow", "to", "service"].edge_index = g["flow", "to", "service"].edge_index
    return ToUndirected()(out)


def to_homo(g):
    N = g["flow"].num_nodes
    H = g["host"].num_nodes
    S = g["service"].num_nodes
    pad = lambda x: torch.cat([x, torch.zeros(x.size(0), 76 - x.size(1))], dim=1) if x.size(1) < 76 else x
    x = torch.cat([g["flow"].x, pad(g["host"].x), pad(g["service"].x)], dim=0)
    eis = [g[et].edge_index for et in g.edge_types]
    edge_index = torch.cat(eis, dim=1)
    y = torch.cat([g["flow"].y, torch.full((H + S,), -1, dtype=torch.long)])
    d = Data(x=x, edge_index=edge_index, y=y)
    d.flow_n = N
    d.window = g.window
    return d


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=32, heads=4, dropout=0.3, out=4):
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


class HomoGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=4):
        super().__init__()
        self.conv1 = GATConv(76, hidden, heads=heads, add_self_loops=False, dropout=0.2)
        self.conv2 = GATConv(hidden * heads, hidden, heads=1, add_self_loops=False, dropout=0.2)
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout
    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        return self.lin(x)


class MLP(torch.nn.Module):
    def __init__(self, hidden=64, dropout=0.3, out=4):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(76, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, out),
        )
    def forward(self, x, edge_index=None):
        return self.net(x)


def forward_logits(kind, model, g):
    if kind == "hetero":
        return model(g.x_dict, g.edge_index_dict), g["flow"].y
    if kind == "homo":
        return model(g.x, g.edge_index), g.y
    if kind == "mlp":
        return model(g["flow"].x), g["flow"].y


def collect(kind, model, gs):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for g in gs:
            logits, y = forward_logits(kind, model, g)
            if kind == "homo":
                logits = logits[:g.flow_n]
                y = y[:g.flow_n]
            ps.append(F.softmax(logits, dim=1).cpu().numpy())
            ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def met(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(4)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(4)},
            "confusion": confusion_matrix(y, pred, labels=list(range(4))).tolist()}


def train_variant(kind, model, name, use_class_weight=True, epochs=70, patience=8):
    print("train", name, flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    if kind == "homo":
        ytr = np.concatenate([g.y[g.y >= 0].numpy() for g in train_g])
    else:
        ytr = np.concatenate([g["flow"].y.numpy() for g in train_g])
    cnt = np.bincount(ytr, minlength=4).astype(float)
    cw = None
    if use_class_weight:
        w = 1.0 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()
        cw = torch.tensor(w, dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=cw)
    best_state, best_val, best_ep, bad = None, -1, -1, 0
    best_metrics = None
    for ep in range(1, epochs + 1):
        model.train(); total = 0.0; n = 0
        for g in train_g:
            opt.zero_grad()
            logits, y = forward_logits(kind, model, g)
            if kind == "homo":
                logits = logits[:g.flow_n]; y = y[:g.flow_n]
            loss = loss_fn(logits, y)
            loss.backward(); opt.step()
            total += float(loss) * len(y); n += len(y)
        yv, pv = collect(kind, model, val_g)
        vf1 = f1_score(yv, pv.argmax(1), average="macro", zero_division=0)
        if vf1 > best_val + 1e-5:
            best_val, best_ep, bad = vf1, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            print(name, "ep", ep, "loss", round(total / n, 4), "val_f1", round(float(vf1), 4), "best", round(float(best_val), 4), flush=True)
        if bad >= patience:
            print(name, "early stop", ep, flush=True); break
    model.load_state_dict(best_state)
    yt, pt = collect(kind, model, test_g)
    m = met(yt, pt)
    m["best_epoch"] = best_ep
    m["best_val_macro_f1"] = float(best_val)
    m["class_weight"] = bool(use_class_weight)
    return m


full_et = graphs[0].edge_types
results = {"classes": CLASSES,
           "split": {"train": len(train_g), "val": len(val_g), "test": len(test_g)},
           "counts": {sp: {CLASSES[i]: int(sum(int((g["flow"].y == i).sum()) for g in gs)) for i in range(4)}
                      for sp, gs in [("train", train_g), ("val", val_g), ("test", test_g)]}}

# 1) full hetero GAT
model = HeteroGAT(full_et)
results["full_hetero_gat"] = train_variant("hetero", model, "full_hetero_gat")
torch.save(model.state_dict(), os.path.join(OUT, "full_hetero_gat.pt"))

# 2) homogeneous GAT (all nodes, one edge type)
homo_train = [to_homo(g) for g in train_g]
homo_val = [to_homo(g) for g in val_g]
homo_test = [to_homo(g) for g in test_g]
# temporarily swap globals for collect/train functions
orig = (train_g, val_g, test_g)
train_g, val_g, test_g = homo_train, homo_val, homo_test
model = HomoGAT()
results["homogeneous_gat"] = train_variant("homo", model, "homogeneous_gat")
torch.save(model.state_dict(), os.path.join(OUT, "homogeneous_gat.pt"))
train_g, val_g, test_g = orig

# 3) no host
no_host = [subset_graph(g, keep_host=False, keep_service=True) for g in graphs]
train_g = [g for g in no_host if split_map[g.window] == "train"]
val_g = [g for g in no_host if split_map[g.window] == "val"]
test_g = [g for g in no_host if split_map[g.window] == "test"]
model = HeteroGAT(no_host[0].edge_types)
results["no_host"] = train_variant("hetero", model, "no_host")
torch.save(model.state_dict(), os.path.join(OUT, "no_host.pt"))

# 4) no service
no_service = [subset_graph(g, keep_host=True, keep_service=False) for g in graphs]
train_g = [g for g in no_service if split_map[g.window] == "train"]
val_g = [g for g in no_service if split_map[g.window] == "val"]
test_g = [g for g in no_service if split_map[g.window] == "test"]
model = HeteroGAT(no_service[0].edge_types)
results["no_service"] = train_variant("hetero", model, "no_service")
torch.save(model.state_dict(), os.path.join(OUT, "no_service.pt"))

# 5) flow-only MLP (no message passing)
train_g, val_g, test_g = orig
model = MLP()
results["flow_only_mlp"] = train_variant("mlp", model, "flow_only_mlp")
torch.save(model.state_dict(), os.path.join(OUT, "flow_only_mlp.pt"))

# 6) full hetero GAT without class weights
model = HeteroGAT(full_et)
results["full_gat_no_class_weight"] = train_variant("hetero", model, "full_gat_no_class_weight", use_class_weight=False)
torch.save(model.state_dict(), os.path.join(OUT, "full_gat_no_class_weight.pt"))

json.dump(results, open(os.path.join(OUT, "ablation_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

rows = []
for k, v in results.items():
    if k in ("classes", "split", "counts"):
        continue
    rows.append({"variant": k, "accuracy": v["accuracy"], "macro_f1": v["macro_f1"],
                 "normal_f1": v["per_class"]["Normal"]["f1"], "scan_f1": v["per_class"]["Scan"]["f1"],
                 "ddos_f1": v["per_class"]["DDoS"]["f1"],
                 "botnet_precision": v["per_class"]["Botnet"]["precision"],
                 "botnet_recall": v["per_class"]["Botnet"]["recall"],
                 "botnet_f1": v["per_class"]["Botnet"]["f1"]})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "ablation_comparison.csv"), index=False)
print(json.dumps(results, ensure_ascii=False, indent=1))
print("saved", OUT)
