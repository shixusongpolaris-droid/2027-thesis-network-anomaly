#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Edge-level E-GraphSAGE baseline on CICIDS2017 six-class windows.

Builds host-node / flow-edge graphs from the existing six-class window graphs:
  * host nodes are the host IPs of each window (disjoint copies per window);
  * each flow becomes one directed flow edge src_host -> dst_host; edges are
    mirrored for message passing;
  * node features are all-ones (E-GraphSAGE / Anomal-E convention);
  * edge features are the 76 standardised flow features, optionally + the 23
    causal temporal features (99 dims) used by the current temporal GAT;
  * only the 307 CICIDS windows in `window_split_6class.csv` are used:
    train 212 / val 43 / test 52, no cross-window edges.

This is the same-data edge-level baseline we need before adding service-aware
relations, DGI pretraining or few-shot labels.

Usage:
  .venv/bin/python lab/repro_egraphsage_cicids_edge.py --use-temporal --seeds 42 2027 3407
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
from repro_egraphsage_nf_unsw import EGraphSAGE  # noqa: E402

GRAPH_DIR = REPO / "datasets/experiments/window_graphs_6class"
FEAT_DIR = REPO / "datasets/experiments/window_graphs_7class"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]


def _log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_temporal(train_flows: int, total_flows: int, train_mask: np.ndarray):
    tf = pd.read_pickle(FEAT_DIR / "temporal_features.pkl")
    tcols = [c for c in tf.columns if c != "window"]
    T = tf[tcols].to_numpy(dtype=np.float32, copy=True)
    log_cols = [i for i, c in enumerate(tcols) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
    T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0))
    mu = T[train_mask].mean(0)
    sd = T[train_mask].std(0)
    sd[sd < 1e-6] = 1.0
    T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
    return T, tcols


def _build_split(graphs: List, split_map: Dict[str, str], split: str, use_temporal: bool, temporal: np.ndarray | None):
    """Return one disjoint union graph for all windows in a split."""
    edge_index = []
    edge_attr = []
    edge_y = []
    node_offset = 0
    flow_cursor = 0
    global_cursor = 0
    n_windows = 0
    for g in graphs:
        n = int(g["flow"].x.shape[0])
        s = split_map[str(g.window)]
        if s != split:
            global_cursor += n
            continue
        h = int(g["host"].num_nodes)
        he = g["flow", "to", "host"].edge_index
        assert he.shape[1] == 2 * n, (he.shape, n)
        src = he[1, :n].long()
        dst = he[1, n:2*n].long()
        feat = g["flow"].x.float()
        if use_temporal:
            tf = torch.from_numpy(temporal[global_cursor: global_cursor + n])
            feat = torch.cat([feat, tf], dim=-1)
        edge_index.append(torch.stack([src, dst], dim=0) + node_offset)
        edge_attr.append(feat)
        edge_y.append(g["flow"].y.long())
        node_offset += h
        flow_cursor += n
        global_cursor += n
        n_windows += 1
    # Mirror all flow edges (undirected message passing).
    ei = torch.cat(edge_index, dim=1)
    ea = torch.cat(edge_attr, dim=0)
    ey = torch.cat(edge_y, dim=0)
    ei = torch.cat([ei, ei.flip(0)], dim=1)
    ea = torch.cat([ea, ea], dim=0)
    ey = torch.cat([ey, ey], dim=0)
    return {
        "edge_index": ei,
        "edge_attr": ea,
        "edge_y": ey,
        "num_nodes": node_offset,
        "n_windows": n_windows,
        "n_original_edges": flow_cursor,
    }


def _eval(model, graph, x):
    model.eval()
    with torch.no_grad():
        logits = model(x, graph["edge_index"], graph["edge_attr"])
        pred = logits.argmax(1).numpy()
    y = graph["edge_y"].numpy()
    acc = float(accuracy_score(y, pred))
    macro = float(f1_score(y, pred, average="macro", zero_division=0))
    weighted = float(f1_score(y, pred, average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(len(CLASSES))), zero_division=0)
    per = {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])} for i, c in enumerate(CLASSES)}
    return {"accuracy": acc, "macro_f1": macro, "weighted_f1": weighted, "per_class": per}, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-temporal", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 2027, 3407])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=str(REPO / "results/repro_egraphsage_cicids_edge.json"))
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(max(1, min(15, torch.get_num_threads())))
    graphs = torch.load(GRAPH_DIR / "six_window_graphs.pt", weights_only=False)
    split = pd.read_csv(GRAPH_DIR / "window_split_6class.csv")
    split["window_1min"] = pd.to_datetime(split["window_1min"])
    split_map = {str(r.window_1min): r.split for r in split.itertuples()}
    _log(f"graphs={len(graphs)} splits={split['split'].value_counts().to_dict()}")

    # Row alignment for temporal features: graphs are concatenated in order.
    train_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])
    total_flows = int(train_mask.size)
    temporal = None
    if args.use_temporal:
        temporal, tcols = _load_temporal(int(train_mask.sum()), total_flows, train_mask)
        _log(f"temporal features {len(tcols)} dims; train rows={int(train_mask.sum())}")
    else:
        tcols = []

    tr = _build_split(graphs, split_map, "train", args.use_temporal, temporal)
    va = _build_split(graphs, split_map, "val", args.use_temporal, temporal)
    te = _build_split(graphs, split_map, "test", args.use_temporal, temporal)
    _log(f"train: windows={tr['n_windows']} nodes={tr['num_nodes']} edges={tr['edge_index'].shape[1]} flows={tr['n_original_edges']}")
    _log(f"val:   windows={va['n_windows']} nodes={va['num_nodes']} edges={va['edge_index'].shape[1]} flows={va['n_original_edges']}")
    _log(f"test:  windows={te['n_windows']} nodes={te['num_nodes']} edges={te['edge_index'].shape[1]} flows={te['n_original_edges']}")

    feat_dim = int(tr["edge_attr"].shape[1])
    out = {
        "config": vars(args),
        "data": {
            "dataset": "CICIDS2017 six-class windows",
            "split": "window_split_6class.csv 212/43/52",
            "feature_dim": feat_dim,
            "temporal_cols": tcols,
            "train": {"windows": tr["n_windows"], "nodes": tr["num_nodes"], "original_flows": tr["n_original_edges"]},
            "val": {"windows": va["n_windows"], "nodes": va["num_nodes"], "original_flows": va["n_original_edges"]},
            "test": {"windows": te["n_windows"], "nodes": te["num_nodes"], "original_flows": te["n_original_edges"]},
        },
        "runs": [],
        "summary": {},
        "runtime_seconds": None,
    }

    x_tr = torch.ones(tr["num_nodes"], feat_dim)
    x_va = torch.ones(va["num_nodes"], feat_dim)
    x_te = torch.ones(te["num_nodes"], feat_dim)

    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = EGraphSAGE(feat_dim, args.hidden, len(CLASSES), args.dropout)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()
        best = {"val_macro": -1.0, "epoch": 0, "state": None, "val_metrics": None}
        curve = []
        bad = 0
        for ep in range(1, args.epochs + 1):
            model.train()
            opt.zero_grad()
            logits = model(x_tr, tr["edge_index"], tr["edge_attr"])
            loss = criterion(logits, tr["edge_y"])
            loss.backward()
            opt.step()
            if ep == 1 or ep % 5 == 0 or ep == args.epochs:
                vm, _ = _eval(model, va, x_va)
                curve.append({"epoch": ep, "loss": float(loss.detach()), "val_macro_f1": vm["macro_f1"], "val_acc": vm["accuracy"]})
                if vm["macro_f1"] > best["val_macro"]:
                    best = {"val_macro": vm["macro_f1"], "epoch": ep, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "val_metrics": vm}
                    bad = 0
                else:
                    bad += 1
                _log(f"seed {seed} ep {ep:3d} loss {float(loss.detach()):.4f} val_macro {vm['macro_f1']:.4f} val_acc {vm['accuracy']:.4f} (best {best['val_macro']:.4f}@{best['epoch']})")
                if bad * 5 >= args.patience and ep < args.epochs:
                    _log(f"early stop seed {seed} at epoch {ep}")
                    break
        model.load_state_dict(best["state"])
        test_m, _ = _eval(model, te, x_te)
        train_m, _ = _eval(model, tr, x_tr)
        run = {
            "seed": seed,
            "best_epoch": best["epoch"],
            "val": best["val_metrics"],
            "test": test_m,
            "train": {"macro_f1": train_m["macro_f1"], "accuracy": train_m["accuracy"]},
            "curve": curve,
        }
        out["runs"].append(run)
        _log(f"seed {seed} TEST macroF1={test_m['macro_f1']:.4f} acc={test_m['accuracy']:.4f} weightedF1={test_m['weighted_f1']:.4f}")

    for key in ["macro_f1", "accuracy", "weighted_f1"]:
        vals = [r["test"][key] for r in out["runs"]]
        out["summary"][key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    for c in CLASSES:
        vals = [r["test"]["per_class"][c]["recall"] for r in out["runs"]]
        out["summary"][f"recall_{c}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    out["runtime_seconds"] = float(time.time() - t0)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"saved {args.out} ({out['runtime_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
