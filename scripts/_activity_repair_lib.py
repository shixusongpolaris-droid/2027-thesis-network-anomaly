# -*- coding: utf-8 -*-
"""Shared, import-safe helpers for the P0-2 activity-repair experiments.

Does not import _eval_activity_holdout (that module executes training on import).
Reads only the frozen corrected activity split in results/activity_clock/activity.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.nn import GATConv, HeteroConv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/activity_clock/activity"
BASELINE = ROOT / "results/activity_clock"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEEDS = [42, 2027, 3407]
HIDDEN = 32
HEADS = 4
DROPOUT = 0.3
LR = 0.005
WD = 1e-4
EPOCHS = 61
PATIENCE = 6


def sha(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_metric(y, probs) -> dict:
    """Canonical five-class metrics with explicit NA for absent true classes.

    macro_f1_fixed5: unweighted mean over fixed five classes, absent classes contribute 0.
    macro_f1_present: unweighted mean over classes with support>0 only.
    per_class[*].recall is None when support==0; precision/f1 are reported as 0.
    legacy_macro_union is the old sklearn labels=None macro-F1 (depends on prediction union),
    kept only for compatibility and never used for selection.
    """
    y = np.asarray(y).astype(int)
    pred = np.asarray(probs).argmax(1).astype(int)
    labels = list(range(len(CLASSES)))
    pr, rc, f1, supp = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    present = [i for i in range(len(CLASSES)) if int(supp[i]) > 0]
    per_class = {}
    for i, c in enumerate(CLASSES):
        per_class[c] = {
            "precision": float(pr[i]),
            "recall": None if int(supp[i]) == 0 else float(rc[i]),
            "f1": float(f1[i]),
            "support": int(supp[i]),
        }
    recalls_present = [float(rc[i]) for i in present]
    probs = np.asarray(probs)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)) if len(y) else None,
        "macro_f1_fixed5": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1_present": float(np.mean([f1[i] for i in present])) if present else None,
        "macro_present_classes": [CLASSES[i] for i in present],
        "missing_true_classes": [CLASSES[i] for i in labels if int(supp[i]) == 0],
        "macro_recall_present": float(np.mean(recalls_present)) if recalls_present else None,
        "worst_class_recall": float(min(recalls_present)) if recalls_present else None,
        "legacy_macro_union": float(f1_score(y, pred, average="macro", zero_division=0)) if len(y) else None,
        "per_class": per_class,
        "support": {c: int(supp[i]) for i, c in enumerate(CLASSES)},
        "pred_counts": {c: int((pred == i).sum()) for i, c in enumerate(CLASSES)},
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
        "mean_max_prob": float(probs.max(1).mean()) if len(y) else None,
    }


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=HIDDEN, heads=HEADS, dropout=DROPOUT, out=5):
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

    def forward(self, xd, ed):
        x = self.conv1(xd, ed)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


class FlowMLP(torch.nn.Module):
    """Flow-only baseline; no host/service graph."""

    def __init__(self, in_dim=99, hidden=128, dropout=0.2, out=5):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden // 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden // 2, out),
        )

    def forward(self, x):
        return self.net(x)


def collect(model, graphs) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for g in graphs:
            logits = model(g.x_dict, g.edge_index_dict) if not hasattr(model, "net") else model(
                torch.cat([g["flow"].x, g["flow"].temporal], dim=1)
            )
            if logits.shape[1] != len(CLASSES):
                raise ValueError(logits.shape)
            ps.append(F.softmax(logits, dim=1).cpu().numpy())
            ys.append(g["flow"].y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def collect_mlp(model, graphs, in_dim=99) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for g in graphs:
            x = mlp_input(g, in_dim)
            ps.append(F.softmax(model(x), dim=1).cpu().numpy())
            ys.append(g["flow"].y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def mlp_input(g, in_dim=99):
    """Return exactly in_dim flow features; load_graphs may already have concatenated 99 dims."""
    x = g["flow"].x
    if in_dim == 99 and x.shape[1] == 76:
        x = torch.cat([x, g["flow"].temporal], dim=1)
    elif in_dim == 76 and x.shape[1] > 76:
        x = x[:, :76]
    if x.shape[1] != in_dim:
        raise ValueError(f"MLP input dim {x.shape[1]} != {in_dim}")
    return x


def load_graphs(variant="temporal", service_mode="baseline", in_dim=None):
    """Load fresh graphs and apply only the requested input-view change.

    service_mode: baseline | service_zero | no_service_edge | flow_only
    No files are modified; graph structure/labels/order remain the baseline ones.
    """
    graphs = torch.load(DATA / "graphs.pt", map_location="cpu", weights_only=False)
    graphs = [g for g in graphs]
    for g in graphs:
        if service_mode == "service_zero":
            g["service"].x = torch.zeros_like(g["service"].x)
        if variant == "temporal":
            g["flow"].x = torch.cat([g["flow"].x, g["flow"].temporal], dim=1)
    if in_dim == 76 and variant == "temporal":
        # flow-only MLP with base 76 features (diagnostic)
        for g in graphs:
            g["flow"].x = g["flow"].x[:, :76]
    return graphs


def edge_types_for(graphs, service_mode="baseline"):
    ets = list(graphs[0].edge_types)
    if service_mode == "no_service_edge":
        return [et for et in ets if "service" not in et]
    return ets


def _val_from_logs(logs, selector="macro_f1_fixed5"):
    """Return best epoch index according to a pre-registered validation selector."""
    if selector == "macro_f1_fixed5":
        key = "val_macro_f1_fixed5"
    elif selector == "worst_class_recall":
        key = "val_worst_class_recall"
    else:
        raise ValueError(selector)
    return max(range(len(logs)), key=lambda i: (logs[i][key], -logs[i]["epoch"]))


def train_one(
    graphs,
    seed,
    variant="temporal",
    service_mode="baseline",
    training_order="fixed",
    class_weights=None,
    selector="macro_f1_fixed5",
    epochs=EPOCHS,
    patience=PATIENCE,
    flow_mlp=False,
    mlp_in_dim=99,
) -> dict:
    """Train one model; returns best state + epoch logs + predictions/metrics.

    No test data is touched until after the best validation checkpoint is fixed.
    training_order: fixed (baseline chronological graph order) | shuffle (seed+epoch deterministic).
    """
    train_g = [g for g in graphs if g.split == "train"]
    val_g = [g for g in graphs if g.split == "val"]
    test_g = [g for g in graphs if g.split == "test"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    edge_types = edge_types_for(graphs, service_mode)
    if flow_mlp:
        model = FlowMLP(in_dim=mlp_in_dim)
    else:
        model = HeteroGAT(edge_types)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    if class_weights is None:
        loss_fn = torch.nn.CrossEntropyLoss()
    else:
        w = torch.tensor(class_weights, dtype=torch.float32)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    rng = np.random.RandomState(seed * 100000 + 17)
    logs = []
    best_state = None
    best_val = -1.0
    best_ep = -1
    bad = 0
    stop_reason = "max_epochs"
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = np.arange(len(train_g))
        if training_order == "shuffle":
            order = np.random.RandomState(seed * 100000 + ep).permutation(len(train_g))
        total_loss = 0.0
        total_n = 0
        for idx in order:
            g = train_g[int(idx)]
            opt.zero_grad()
            if flow_mlp:
                x = mlp_input(g, mlp_in_dim)
                logits = model(x)
            else:
                logits = model(g.x_dict, g.edge_index_dict)
            loss = loss_fn(logits, g["flow"].y)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * g["flow"].num_nodes
            total_n += g["flow"].num_nodes
        model.eval()
        yv, pv = collect_mlp(model, val_g, mlp_in_dim) if flow_mlp else collect(model, val_g)
        vm = read_metric(yv, pv)
        vf1 = float(vm["macro_f1_fixed5"]) if selector == "macro_f1_fixed5" else float(vm["worst_class_recall"])
        improved = vf1 > best_val + 1e-5
        if improved:
            best_val, best_ep, bad = vf1, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        logs.append(
            {
                "epoch": ep,
                "train_loss": round(total_loss / max(total_n, 1), 6),
                "val_accuracy": vm["accuracy"],
                "val_macro_f1_fixed5": vm["macro_f1_fixed5"],
                "val_macro_f1_present": vm["macro_f1_present"],
                "val_macro_recall_present": vm["macro_recall_present"],
                "val_worst_class_recall": vm["worst_class_recall"],
                "val_per_class_recall": {c: vm["per_class"][c]["recall"] for c in CLASSES},
                "val_support": vm["support"],
                "best": bool(improved),
                "bad_epochs": bad,
                "elapsed_s": round(time.time() - t0, 3),
            }
        )
        if bad >= patience:
            stop_reason = "early_stop"
            break
    if best_state is None:
        raise RuntimeError("no best state")
    model.load_state_dict(best_state)
    # Validation selection fixed the checkpoint; only now score test.
    yt, pt = collect_mlp(model, test_g, mlp_in_dim) if flow_mlp else collect(model, test_g)
    metrics = {
        "val": read_metric(*collect_mlp(model, val_g, mlp_in_dim) if flow_mlp else collect(model, val_g)),
        "test": read_metric(yt, pt),
    }
    return {
        "model": model,
        "best_state": best_state,
        "logs": logs,
        "best_epoch": int(best_ep),
        "best_val": float(best_val),
        "epochs_run": int(logs[-1]["epoch"]),
        "stop_reason": stop_reason,
        "metrics": metrics,
        "predictions": {"y_test": yt.tolist(), "probs_test": pt.tolist()},
    }


def window_snapshot(model, graphs, split, flow_mlp=False, mlp_in_dim=99):
    """Per-window counts and error counts for a trained model."""
    rows = []
    model.eval()
    with torch.no_grad():
        for g in graphs:
            if g.split != split:
                continue
            if flow_mlp:
                x = mlp_input(g, mlp_in_dim)
                p = F.softmax(model(x), dim=1).cpu().numpy()
            else:
                p = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            y = g["flow"].y.cpu().numpy()
            pred = p.argmax(1)
            rows.append(
                {
                    "window": g.window,
                    "split": split,
                    "n": int(len(y)),
                    "true": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
                    "pred": {c: int((pred == i).sum()) for i, c in enumerate(CLASSES)},
                    "errors": int((y != pred).sum()),
                    "correct": int((y == pred).sum()),
                    "mean_true_probs": {c: float(p[y == i].mean(0)[i]) if (y == i).any() else None for i, c in enumerate(CLASSES)},
                }
            )
    return rows
