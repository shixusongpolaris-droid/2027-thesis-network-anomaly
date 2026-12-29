#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E-GraphSAGE on CICIDS2017 with IP:port nodes (paper-faithful granularity).

The previous host-IP edge graph (``repro_egraphsage_cicids_edge.py``) loses
individual flow identity when a host has many incident flows. E-GraphSAGE's
published construction uses (IP, port) endpoints as nodes, so this script uses
that granularity:

  * source node = (Source IP, Source Port); destination node = (Dest IP, Dest Port)
  * flow edge features = 76 standardised flow features + optional 23 temporal
  * node features = all-ones
  * edges mirrored; windows remain disjoint (no temporal edges)
  * 307 windows, 212/43/52 split, flow labels 0..5.

Port/IP metadata comes from the clean CICIDS CSVs; flow features and labels come
from the existing six-class window graphs, after verifying row alignment.

Usage:
  .venv/bin/python lab/repro_egraphsage_cicids_hostport.py --use-temporal --seeds 42 2027 3407
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
from repro_egraphsage_nf_unsw import EGraphSAGE, EGSLayer  # noqa: E402
from repro_egraphsage_cicids_edge import _load_temporal, CLASSES  # noqa: E402

GRAPH_DIR = REPO / "datasets/experiments/window_graphs_6class"
FEAT_DIR = REPO / "datasets/experiments/window_graphs_7class"
META_CACHE = REPO / "datasets/experiments/cicids2017_window_hostport.parquet"
CLEAN_DIR = REPO / "datasets/CICIDS2017_clean"
LABEL_MAP = {"Normal": 0, "Scan": 1, "DoS": 2, "DDoS": 2, "Other": 2, "BruteForce": 3, "WebAttack": 4, "Botnet": 5}


def _log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_meta(windows, graphs):
    if META_CACHE.exists():
        meta = pd.read_parquet(META_CACHE)
    else:
        parts = []
        want = set(str(w) for w in windows)
        for p in sorted(CLEAN_DIR.glob("*.csv.gz")):
            d = pd.read_csv(p, usecols=["window_1min", "Source IP", "Source Port", "Destination IP", "Destination Port", "label7"])
            d["window_1min"] = pd.to_datetime(d["window_1min"]).astype(str)
            d = d[d["window_1min"].isin(want)]
            if len(d):
                parts.append(d)
        meta = pd.concat(parts, ignore_index=True)
        meta.to_parquet(META_CACHE, index=False)
    meta["window_1min"] = meta["window_1min"].astype(str)
    # Verify per-window row count and label alignment with existing graphs.
    gmap = {str(g.window): g for g in graphs}
    for w, g in gmap.items():
        sub = meta[meta["window_1min"] == w]
        n = int(g["flow"].x.shape[0])
        if len(sub) != n:
            raise RuntimeError(f"row mismatch at window {w}: raw {len(sub)} graph {n}")
        raw_y = sub["label7"].astype(str).map(LABEL_MAP).to_numpy()
        gy = g["flow"].y.numpy()
        if not np.array_equal(raw_y, gy):
            # Lazy: report first mismatch details; this would invalidate alignment.
            bad = np.flatnonzero(raw_y != gy)[:5]
            raise RuntimeError(f"label mismatch at window {w}, indices {bad}, raw {raw_y[bad]}, graph {gy[bad]}")
    return meta


def _service_relation(ports: pd.Series) -> np.ndarray:
    """Coarse service/port relation: 0 ssh, 1 web, 2 dns, 3 rdp, 4 high-port, 5 other."""
    p = pd.to_numeric(ports, errors="coerce").fillna(-1).astype(int).to_numpy()
    out = np.full(len(p), 5, dtype=np.int64)
    out[p == 22] = 0
    out[np.isin(p, [80, 443, 8080, 8443])] = 1
    out[p == 53] = 2
    out[p == 3389] = 3
    out[(p > 1024) & (out == 5)] = 4
    return out


def _build_split(graphs, split_map, split, meta, use_temporal, temporal, service_rel=False):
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
        sub = meta[meta["window_1min"] == str(g.window)].reset_index(drop=True)
        src = (sub["Source IP"].astype(str) + ":" + sub["Source Port"].astype(str)).to_numpy()
        dst = (sub["Destination IP"].astype(str) + ":" + sub["Destination Port"].astype(str)).to_numpy()
        nodes = pd.unique(np.concatenate([src, dst]))
        nmap = {x: i for i, x in enumerate(nodes)}
        si = np.array([nmap[x] for x in src], dtype=np.int64)
        di = np.array([nmap[x] for x in dst], dtype=np.int64)
        feat = g["flow"].x.float()
        if use_temporal:
            tf = torch.from_numpy(temporal[global_cursor: global_cursor + n])
            feat = torch.cat([feat, tf], dim=-1)
        if service_rel:
            rel = torch.from_numpy(_service_relation(sub["Destination Port"]))
            feat = torch.cat([feat, torch.nn.functional.one_hot(rel, num_classes=6).float()], dim=-1)
        edge_index.append(torch.from_numpy(np.stack([si, di], axis=0) + node_offset))
        edge_attr.append(feat)
        edge_y.append(g["flow"].y.long())
        node_offset += len(nodes)
        flow_cursor += n
        global_cursor += n
        n_windows += 1
    ei = torch.cat(edge_index, dim=1)
    ea = torch.cat(edge_attr, dim=0)
    ey = torch.cat(edge_y, dim=0)
    ei = torch.cat([ei, ei.flip(0)], dim=1)
    ea = torch.cat([ea, ea], dim=0)
    ey = torch.cat([ey, ey], dim=0)
    return {"edge_index": ei, "edge_attr": ea, "edge_y": ey, "num_nodes": node_offset,
            "n_windows": n_windows, "n_original_edges": flow_cursor}


def _eval(model, graph, x):
    model.eval()
    with torch.no_grad():
        pred = model(x, graph["edge_index"], graph["edge_attr"]).argmax(1).numpy()
    y = graph["edge_y"].numpy()
    acc = float(accuracy_score(y, pred))
    macro = float(f1_score(y, pred, average="macro", zero_division=0))
    weighted = float(f1_score(y, pred, average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(len(CLASSES))), zero_division=0)
    per = {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])} for i, c in enumerate(CLASSES)}
    return {"accuracy": acc, "macro_f1": macro, "weighted_f1": weighted, "per_class": per}


@torch.no_grad()
def _probs(model, graph, x):
    model.eval()
    logits = model(x, graph["edge_index"], graph["edge_attr"])
    return torch.softmax(logits, dim=1).numpy()


class EGraphSAGEWithResidual(nn.Module):
    """E-GraphSAGE plus a residual connection from the edge's own features.

    In the original E-GraphSAGE the edge embedding is only concat(z_u, z_v);
    the flow's own features reach the classifier only through 2-hop messages.
    For rare flow types (WebAttack/Botnet) this can be diluted by high-degree
    hosts. Adding the raw edge vector to the classifier input is a small,
    explicitly ablated extension.
    """

    def __init__(self, feat_dim: int, hidden: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.layer1 = EGSLayer(feat_dim, feat_dim, hidden)
        self.dropout = nn.Dropout(dropout)
        self.layer2 = EGSLayer(hidden, feat_dim, hidden)
        self.pred = nn.Linear(hidden * 2 + feat_dim, num_classes)

    def forward(self, x, edge_index, edge_attr):
        h = self.layer1(x, edge_index, edge_attr)
        h = self.dropout(h)
        h = self.layer2(h, edge_index, edge_attr)
        src, dst = edge_index
        emb = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        return self.pred(emb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-temporal", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 2027, 3407])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--edge-residual", action="store_true")
    ap.add_argument("--class-weight", default="none", choices=["none", "balanced"])
    ap.add_argument("--service-rel", action="store_true")
    ap.add_argument("--save-probs", default="", help="optional .npz path for val/test probabilities (original flow edges only)")
    ap.add_argument("--skip-test", action="store_true", help="screening mode: train/select on validation only; do not evaluate test")
    ap.add_argument("--out", default=str(REPO / "results/repro_egraphsage_cicids_hostport.json"))
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(max(1, min(15, torch.get_num_threads())))
    graphs = torch.load(GRAPH_DIR / "six_window_graphs.pt", weights_only=False)
    split = pd.read_csv(GRAPH_DIR / "window_split_6class.csv")
    split["window_1min"] = pd.to_datetime(split["window_1min"])
    split_map = {str(r.window_1min): r.split for r in split.itertuples()}
    meta = _load_meta([g.window for g in graphs], graphs)
    _log(f"meta rows={len(meta)}; windows={meta['window_1min'].nunique()}; row/label alignment OK")

    train_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])
    temporal = None
    tcols = []
    if args.use_temporal:
        temporal, tcols = _load_temporal(int(train_mask.sum()), int(train_mask.size), train_mask)
        _log(f"temporal dims={len(tcols)}")

    tr = _build_split(graphs, split_map, "train", meta, args.use_temporal, temporal, args.service_rel)
    va = _build_split(graphs, split_map, "val", meta, args.use_temporal, temporal, args.service_rel)
    te = _build_split(graphs, split_map, "test", meta, args.use_temporal, temporal, args.service_rel)
    for name, d in [("train", tr), ("val", va), ("test", te)]:
        _log(f"{name}: windows={d['n_windows']} nodes={d['num_nodes']} edges={d['edge_index'].shape[1]} flows={d['n_original_edges']}")

    feat_dim = int(tr["edge_attr"].shape[1])
    out = {
        "config": vars(args),
        "data": {
            "dataset": "CICIDS2017 six-class windows; host:port nodes",
            "feature_dim": feat_dim,
            "temporal_cols": tcols,
            "train": {"windows": tr["n_windows"], "nodes": tr["num_nodes"], "original_flows": tr["n_original_edges"]},
            "val": {"windows": va["n_windows"], "nodes": va["num_nodes"], "original_flows": va["n_original_edges"]},
            "test": {"windows": te["n_windows"], "nodes": te["num_nodes"], "original_flows": te["n_original_edges"]},
        },
        "runs": [],
        "summary": {},
        "val_summary": {},
        "runtime_seconds": None,
    }
    x_tr = torch.ones(tr["num_nodes"], feat_dim)
    x_va = torch.ones(va["num_nodes"], feat_dim)
    x_te = torch.ones(te["num_nodes"], feat_dim)
    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if args.edge_residual:
            model = EGraphSAGEWithResidual(feat_dim, args.hidden, len(CLASSES), args.dropout)
        else:
            model = EGraphSAGE(feat_dim, args.hidden, len(CLASSES), args.dropout)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        if args.class_weight == "balanced":
            from sklearn.utils.class_weight import compute_class_weight
            cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=tr["edge_y"].numpy())
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
        else:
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
                vm = _eval(model, va, x_va)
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
        val_m = _eval(model, va, x_va)
        test_m = None if args.skip_test else _eval(model, te, x_te)
        if args.save_probs:
            nva = int(va["n_original_edges"])
            nte = int(te["n_original_edges"])
            np.savez(
                args.save_probs,
                val_probs=_probs(model, va, x_va)[:nva],
                val_y=va["edge_y"].numpy()[:nva],
                test_probs=_probs(model, te, x_te)[:nte],
                test_y=te["edge_y"].numpy()[:nte],
                best_epoch=best["epoch"],
                seed=seed,
            )
            _log(f"saved probabilities to {args.save_probs} (val={nva}, test={nte})")
        run = {"seed": seed, "best_epoch": best["epoch"], "val": val_m, "test": test_m, "curve": curve}
        out["runs"].append(run)
        if test_m is not None:
            _log(f"seed {seed} TEST macroF1={test_m['macro_f1']:.4f} acc={test_m['accuracy']:.4f} weightedF1={test_m['weighted_f1']:.4f}")
        else:
            _log(f"seed {seed} VAL-only macroF1={val_m['macro_f1']:.4f} acc={val_m['accuracy']:.4f} weightedF1={val_m['weighted_f1']:.4f}")
    for key in ["macro_f1", "accuracy", "weighted_f1"]:
        vals = [r["val"][key] for r in out["runs"]]
        out["val_summary"][key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    for c in CLASSES:
        vals = [r["val"]["per_class"][c]["recall"] for r in out["runs"]]
        out["val_summary"][f"recall_{c}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    if not args.skip_test:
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
