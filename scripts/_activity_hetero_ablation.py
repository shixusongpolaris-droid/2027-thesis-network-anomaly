# -*- coding: utf-8 -*-
"""Corrected-activity 5-class heterogeneous-graph ablation.

Mirrors scripts/_ablate_6class_hetero.py's variants on the frozen P0-2 corrected
activity split (results/activity_clock/activity), with 99 flow+temporal dims
and 5 classes. Import-safe; does not touch the old baseline or online services.

Usage:
  .venv/bin/python -B scripts/_activity_hetero_ablation.py --run <run_dir> --variant full_hetero
  .venv/bin/python -B scripts/_activity_hetero_ablation.py --run <run_dir> --aggregate
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, HeteroData
from torch_geometric.nn import GATConv, HeteroConv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _activity_repair_lib as lib

VARIANTS = ["full_hetero", "shared_params", "homogeneous", "no_host", "no_service", "mlp_flow_only"]
SEEDS = [42, 2027, 3407]
CLASSES = lib.CLASSES


class HeteroGAT(torch.nn.Module):
    def __init__(self, ets, hidden=32, heads=4, dropout=0.3, out=5):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in ets}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in ets}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout

    def forward(self, xd, ed):
        x = self.conv1(xd, ed)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


class HeteroGATShared(torch.nn.Module):
    """Hetero node/edge types, but one GATConv parameter set shared over all relations."""

    def __init__(self, ets, in_dim=99, hidden=32, heads=4, dropout=0.3, out=5):
        super().__init__()
        c1 = GATConv(in_dim, hidden, heads=heads, add_self_loops=False, dropout=0.2)
        self.conv1 = HeteroConv({et: c1 for et in ets}, aggr="sum")
        c2 = GATConv(hidden * heads, hidden, heads=1, add_self_loops=False, dropout=0.2)
        self.conv2 = HeteroConv({et: c2 for et in ets}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout

    def forward(self, xd, ed):
        x = self.conv1(xd, ed)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


class HomoGAT(torch.nn.Module):
    def __init__(self, in_dim=99, hidden=32, heads=4, dropout=0.3, out=5):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden, heads=heads, add_self_loops=False, dropout=0.2)
        self.conv2 = GATConv(hidden * heads, hidden, heads=1, add_self_loops=False, dropout=0.2)
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        return self.lin(x)


class MLP(torch.nn.Module):
    def __init__(self, in_dim=99, hidden=64, dropout=0.3, out=5):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, out),
        )

    def forward(self, x):
        return self.net(x)


def subset_graph(g, keep):
    out = HeteroData()
    for nt in ("flow", "host", "service"):
        if nt in keep:
            out[nt].x = g[nt].x.clone()
    out["flow"].y = g["flow"].y.clone()
    for et in g.edge_types:
        if et[0] in keep and et[2] in keep:
            out[et].edge_index = g[et].edge_index.clone()
    out.window = g.window
    return out


def to_homo(g):
    n, h, s = int(g["flow"].num_nodes), int(g["host"].num_nodes), int(g["service"].num_nodes)
    d = g["flow"].x.shape[1]

    def pad(x):
        if x.shape[1] < d:
            return torch.cat([x, torch.zeros(x.size(0), d - x.shape[1])], dim=1)
        return x

    x = torch.cat([g["flow"].x, pad(g["host"].x), pad(g["service"].x)], dim=0)
    ei = torch.cat([g[et].edge_index for et in g.edge_types], dim=1)
    y = torch.cat([g["flow"].y, torch.full((h + s,), -1, dtype=torch.long)])
    data = Data(x=x, edge_index=ei, y=y)
    data.flow_n = n
    data.window = g.window
    return data


def to_shared_padded(g):
    out = HeteroData()
    d = g["flow"].x.shape[1]
    for nt in ("flow", "host", "service"):
        x = g[nt].x
        if x.shape[1] < d:
            x = torch.cat([x, torch.zeros(x.size(0), d - x.shape[1])], dim=1)
        out[nt].x = x.clone()
    out["flow"].y = g["flow"].y.clone()
    for et in g.edge_types:
        out[et].edge_index = g[et].edge_index.clone()
    out.window = g.window
    return out


def prepare(variant, raw):
    if variant == "full_hetero":
        return raw, "hetero"
    if variant == "shared_params":
        return [to_shared_padded(g) for g in raw], "hetero"
    if variant == "homogeneous":
        return [to_homo(g) for g in raw], "homo"
    if variant == "no_host":
        return [subset_graph(g, {"flow", "service"}) for g in raw], "hetero"
    if variant == "no_service":
        return [subset_graph(g, {"flow", "host"}) for g in raw], "hetero"
    if variant == "mlp_flow_only":
        return raw, "mlp"
    raise ValueError(variant)


def collect(kind, model, gs):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for g in gs:
            if kind == "hetero":
                logits = model(g.x_dict, g.edge_index_dict)
                y = g["flow"].y
            elif kind == "homo":
                logits = model(g.x, g.edge_index)[:g.flow_n]
                y = g.y[:g.flow_n]
            elif kind == "mlp":
                logits = model(g["flow"].x)
                y = g["flow"].y
            else:
                raise ValueError(kind)
            ps.append(F.softmax(logits, dim=1).cpu().numpy())
            ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train_variant(variant, data, kind):
    proto = json.loads((RUN / "protocol.json").read_text())
    torch.set_num_threads(4)
    result = {"variant": variant, "kind": kind, "seeds": {}}
    weights = []
    logs = []
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        ets = list(data[0].edge_types) if kind == "hetero" else None
        if variant == "full_hetero":
            model = HeteroGAT(ets)
        elif variant == "shared_params":
            model = HeteroGATShared(ets, in_dim=99)
        elif variant == "homogeneous":
            model = HomoGAT(in_dim=99)
        elif variant in ("no_host", "no_service"):
            model = HeteroGAT(ets)
        else:
            model = MLP(in_dim=99)
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()
        train_data = [g for g in data if g.window in TRAIN_W]
        val_data = [g for g in data if g.window in VAL_W]
        test_data = [g for g in data if g.window in TEST_W]
        best_state, best_val, best_ep, bad = None, -1.0, -1, 0
        for ep in range(1, 62):
            model.train()
            total, nn = 0.0, 0
            for g in train_data:
                opt.zero_grad()
                if kind == "hetero":
                    logits = model(g.x_dict, g.edge_index_dict)
                    y = g["flow"].y
                elif kind == "homo":
                    logits = model(g.x, g.edge_index)[:g.flow_n]
                    y = g.y[:g.flow_n]
                else:
                    logits = model(g["flow"].x)
                    y = g["flow"].y
                loss = loss_fn(logits, y)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * y.numel()
                nn += y.numel()
            yv, pv = collect(kind, model, val_data)
            vm = lib.read_metric(yv, pv)
            vf1 = float(vm["macro_f1_fixed5"])
            improved = vf1 > best_val + 1e-5
            if improved:
                best_val, best_ep, bad = vf1, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            logs.append({"variant": variant, "seed": seed, "epoch": ep, "train_loss": round(total / max(nn, 1), 6),
                         "val_macro_f1_fixed5": vm["macro_f1_fixed5"], "val_accuracy": vm["accuracy"],
                         "val_DoS_recall": vm["per_class"]["DoS/DDoS"]["recall"],
                         "val_BF_recall": vm["per_class"]["BruteForce"]["recall"],
                         "best": bool(improved), "bad": bad})
            if bad >= 6:
                break
        model.load_state_dict(best_state)
        ytr, ptr = collect(kind, model, test_data)
        wpath = OUT / "weights" / f"{variant}_{seed}.pt"
        torch.save(best_state, wpath)
        weights.append({"variant": variant, "seed": seed, "best_epoch": best_ep, "weight": str(wpath), "weight_sha256": lib.sha(wpath)})
        result["seeds"][str(seed)] = {
            "best_epoch": best_ep, "best_val_macro_f1": best_val, "epochs_run": len([l for l in logs if l["seed"] == seed]),
            "seconds": round(time.time() - t0, 2),
            "val": lib.read_metric(*collect(kind, model, val_data)),
            "test": lib.read_metric(ytr, ptr),
            "weight": str(wpath), "weight_sha256": lib.sha(wpath),
        }
        print(f"{variant} seed={seed} best_ep={best_ep} val_fixed={best_val:.4f} test_acc={result['seeds'][str(seed)]['test']['accuracy']:.4f} test_macro={result['seeds'][str(seed)]['test']['macro_f1_fixed5']:.4f} elapsed={time.time()-t0:.1f}s", flush=True)
    pd.DataFrame(logs).to_csv(OUT / "epoch_logs.csv", index=False)
    pd.DataFrame(weights).to_csv(OUT / "candidate_weights.csv", index=False)
    # aggregate
    agg = {}
    for split in ("val", "test"):
        for key in ("accuracy", "macro_f1_fixed5", "macro_f1_present", "worst_class_recall"):
            vals = [result["seeds"][str(s)][split][key] for s in SEEDS if result["seeds"][str(s)][split].get(key) is not None]
            agg[f"{split}_{key}_mean"] = float(np.mean(vals)) if vals else None
            agg[f"{split}_{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            agg[f"{split}_{key}_worst"] = float(np.min(vals)) if vals else None
        for c in CLASSES:
            vals = [result["seeds"][str(s)][split]["per_class"][c]["recall"] for s in SEEDS if result["seeds"][str(s)][split]["per_class"][c]["recall"] is not None]
            agg[f"{split}_{c}_recall_mean"] = float(np.mean(vals)) if vals else None
            agg[f"{split}_{c}_recall_worst"] = float(np.min(vals)) if vals else None
            agg[f"{split}_{c}_support"] = result["seeds"]["42"][split]["support"][c]
    result["aggregate"] = agg
    lib.save_json(OUT / "metrics.json", result)
    rows = []
    for s in SEEDS:
        for split in ("val", "test"):
            m = result["seeds"][str(s)][split]
            for c in CLASSES:
                pc = m["per_class"][c]
                rows.append({"variant": variant, "seed": s, "split": split, "class": c, "support": pc["support"],
                             "precision": pc["precision"], "recall": pc["recall"], "f1": pc["f1"],
                             "macro_f1_fixed5": m["macro_f1_fixed5"], "macro_f1_present": m["macro_f1_present"],
                             "accuracy": m["accuracy"], "legacy_macro_union": m["legacy_macro_union"]})
    pd.DataFrame(rows).to_csv(OUT / "per_class_metrics.csv", index=False)
    return result


def aggregate_all():
    variants = {}
    for v in VARIANTS:
        p = RUN / v / "metrics.json"
        if p.exists():
            variants[v] = json.loads(p.read_text())
    if set(variants) != set(VARIANTS):
        print("missing variants", set(VARIANTS) - set(variants), flush=True)
    lib.save_json(RUN / "hetero_ablation_metrics.json", {
        "classes": CLASSES, "seeds": SEEDS, "protocol": "corrected activity holdout 135/43/106; 76+23=99 dims; plain CE; val macro_f1_fixed5 early stop; same budget",
        "variants": variants,
    })
    rows = []
    for v, r in variants.items():
        for c in CLASSES:
            rows.append({"variant": v, **{k: r["aggregate"][k] for k in r["aggregate"] if k.endswith(f"_{c}_recall_mean") or k.endswith(f"_{c}_recall_worst")}})
    # combined aggregate table
    agg = []
    for v, r in variants.items():
        agg.append({"variant": v, **r["aggregate"]})
    pd.DataFrame(agg).to_csv(RUN / "aggregate_comparison.csv", index=False)
    per_seed = []
    for v, r in variants.items():
        for s in SEEDS:
            m = r["seeds"][str(s)]
            row = {"variant": v, "seed": s, "best_epoch": m["best_epoch"], "val_macro_f1_fixed5": m["val"]["macro_f1_fixed5"],
                   "test_accuracy": m["test"]["accuracy"], "test_macro_f1_fixed5": m["test"]["macro_f1_fixed5"]}
            for c in CLASSES:
                row[f"val_{c}_recall"] = m["val"]["per_class"][c]["recall"]
                row[f"test_{c}_recall"] = m["test"]["per_class"][c]["recall"]
            per_seed.append(row)
    pd.DataFrame(per_seed).to_csv(RUN / "per_seed_comparison.csv", index=False)
    ws = []
    for v, r in variants.items():
        for s in SEEDS:
            m = r["seeds"][str(s)]
            ws.append({"variant": v, "seed": s, "best_epoch": m["best_epoch"], "weight": m["weight"], "weight_sha256": m["weight_sha256"]})
    pd.DataFrame(ws).to_csv(RUN / "candidate_weights.csv", index=False)
    print("aggregated", RUN, "variants", list(variants), flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--variant", choices=VARIANTS)
ap.add_argument("--aggregate", action="store_true")
args = ap.parse_args()
RUN = Path(args.run)
assert (RUN / "protocol.json").is_file(), "protocol.json missing"
if args.aggregate:
    aggregate_all()
    raise SystemExit(0)
assert args.variant, "need --variant"
OUT = RUN / args.variant
if OUT.exists():
    raise SystemExit(f"refusing to overwrite {OUT}")
OUT.mkdir(parents=True)
(OUT / "weights").mkdir()
# baseline integrity and graph hash
base_items = json.loads((lib.BASELINE / "baseline_sha256.json").read_text())
bad = [n for n, e in base_items.items() if not Path(n).is_file() or lib.sha(Path(n)) != e]
if bad or lib.sha(lib.BASELINE / "baseline_sha256.json") != "74597791a11c7d60dd9c63352974b09a44967b3d69f73079c14a06298daf9e8e":
    raise SystemExit("baseline manifest mismatch")
raw = lib.load_graphs(variant="temporal", service_mode="baseline")  # flow.x = 99 dims
plan = pd.read_csv(lib.DATA / "split_manifest.csv")
TRAIN_W = set(plan.loc[plan.split == "train", "window_1min"].astype(str))
VAL_W = set(plan.loc[plan.split == "val", "window_1min"].astype(str))
TEST_W = set(plan.loc[plan.split == "test", "window_1min"].astype(str))
DATA, KIND = prepare(args.variant, raw)
res = train_variant(args.variant, DATA, KIND)
# verify baseline graphs unchanged
print("graph_sha", lib.sha(lib.DATA / "graphs.pt"), flush=True)
