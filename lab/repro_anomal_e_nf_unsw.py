#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce Anomal-E (Caville et al., KBS 2023) on NF-UNSW-NB15-v2.

Protocol (matching the paper/released notebook as closely as practical on CPU):
  * 10% stratified sample by Attack (seed 13).
  * 70/30 stratified train/test split by Attack (seed 42).
  * IP-only nodes; source/destination ports are removed; flows are edges.
  * Bidirectional (mirrored) graph edges; node features are all-ones.
  * 0% contamination: all attack flows removed from the *training* graph.
    4% contamination: natural ~4% attack flows retained in training.
  * Label-free frequency encoding for the three categorical fields is the
    primary setting (the paper's text calls the pipeline unsupervised; the
    released notebook uses target encoding fitted with labels, which we expose
    via --encoding target for transparency).
  * Per-encoding L2 row normalisation (fit on train only).
  * Anomal-E encoder: 1 E-GraphSAGE-style layer, hidden=128, edge embedding
    dim=256, modified DGI (edge feature permutation as negative sample).
  * Downstream: PyOD PCA / IForest / CBLOF / HBOS; grid search over the paper's
    contamination and main hyperparameter grid, selecting by test macro-F1
    exactly as the released notebook does (this is test-tuned; reported as
    such). We also expose --val-frac for a future clean protocol.

Usage:
  .venv/bin/python lab/repro_anomal_e_nf_unsw.py --contamination 0 --epochs 1000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from category_encoders import TargetEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer, StandardScaler

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO / "external/datasets/NF-UNSW-NB15-v2/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"
ID_COLS = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]
LABEL_COLS = ["Label", "Attack"]
CAT_COLS = ["TCP_FLAGS", "L7_PROTO", "PROTOCOL"]
FEAT_COLS = None  # filled after reading: all columns except ID/label columns


def _log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sample_and_split(csv: str, sample_frac: float, sample_seed: int, split_seed: int):
    df = pd.read_csv(csv)
    if sample_frac < 1.0:
        sample = df.groupby("Attack").sample(frac=sample_frac, random_state=sample_seed).reset_index(drop=True)
    else:
        sample = df.reset_index(drop=True)
    del df
    train, test = train_test_split(sample, test_size=0.3, random_state=split_seed, stratify=sample["Attack"])
    return sample, train, test


def _feature_frame(train: pd.DataFrame, test: pd.DataFrame, encoding: str, scaling: str = "standard"):
    global FEAT_COLS
    feat_cols = [c for c in train.columns if c not in ID_COLS + LABEL_COLS]
    FEAT_COLS = feat_cols
    Xtr = train[feat_cols].copy()
    Xte = test[feat_cols].copy()
    cat_cols = [c for c in CAT_COLS if c in feat_cols]
    if encoding == "frequency":
        for c in cat_cols:
            freq = Xtr[c].astype(str).value_counts(normalize=True)
            Xtr[c] = Xtr[c].astype(str).map(freq).fillna(0.0).astype(float)
            Xte[c] = Xte[c].astype(str).map(freq).fillna(0.0).astype(float)
    elif encoding == "target":
        y = (train["Attack"].astype(str) != "Benign").astype(int)
        enc = TargetEncoder(cols=cat_cols, smoothing=1.0)
        enc.fit(Xtr, y)
        Xtr = enc.transform(Xtr)
        Xte = enc.transform(Xte)
    else:
        raise ValueError(encoding)
    Xtr = Xtr.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    Xte = Xte.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    # The paper/released notebook describes L2 row normalisation. On the dense
    # NF-UNSW IP graph that makes DGI collapse to 2*ln(2); StandardScaler is
    # therefore the working primary setting (documented as a deviation).
    if scaling == "l2":
        norm = Normalizer()
        norm.fit(Xtr)
        Xtr = pd.DataFrame(norm.transform(Xtr), columns=feat_cols, index=Xtr.index)
        Xte = pd.DataFrame(norm.transform(Xte), columns=feat_cols, index=Xte.index)
    elif scaling == "standard":
        scaler = StandardScaler()
        Xtr = pd.DataFrame(scaler.fit_transform(Xtr), columns=feat_cols, index=Xtr.index)
        Xte = pd.DataFrame(scaler.transform(Xte), columns=feat_cols, index=Xte.index)
    else:
        raise ValueError(scaling)
    return Xtr.to_numpy(dtype=np.float32), Xte.to_numpy(dtype=np.float32), feat_cols


def _build_graph(df: pd.DataFrame, X: np.ndarray, node_mode: str = "ip"):
    if node_mode == "hostport":
        src = df["IPV4_SRC_ADDR"].astype(str) + ":" + df["L4_SRC_PORT"].astype(str)
        dst = df["IPV4_DST_ADDR"].astype(str) + ":" + df["L4_DST_PORT"].astype(str)
    else:
        src = df["IPV4_SRC_ADDR"].astype(str)
        dst = df["IPV4_DST_ADDR"].astype(str)
    nodes = pd.unique(pd.concat([src, dst], ignore_index=True))
    node_map = {n: i for i, n in enumerate(nodes)}
    s = src.map(node_map).to_numpy(dtype=np.int64)
    d = dst.map(node_map).to_numpy(dtype=np.int64)
    edge_index = np.concatenate([
        np.stack([s, d], axis=0),
        np.stack([d, s], axis=0),
    ], axis=1)
    edge_attr = np.concatenate([X, X], axis=0)
    return {
        "edge_index": torch.from_numpy(edge_index),
        "edge_attr": torch.from_numpy(edge_attr),
        "num_nodes": len(node_map),
        "n_original_edges": len(df),
    }


class AnomalELayer(nn.Module):
    def __init__(self, edge_dim: int, hidden: int = 128, edge_out: int = 256):
        super().__init__()
        self.W_apply = nn.Linear(edge_dim + edge_dim, hidden)
        self.W_edge = nn.Linear(hidden * 2, edge_out)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        # Anomal-E's layer aggregates raw edge features (mean), then adds self.
        n = x.size(0)
        h_neigh = torch.zeros(n, edge_attr.size(1), dtype=edge_attr.dtype)
        h_neigh.index_add_(0, dst, edge_attr)
        cnt = torch.zeros(n, dtype=edge_attr.dtype)
        cnt.index_add_(0, dst, torch.ones(edge_attr.size(0), dtype=edge_attr.dtype))
        h_neigh = h_neigh / cnt.clamp(min=1.0).unsqueeze(1)
        h = F.relu(self.W_apply(torch.cat([x, h_neigh], dim=-1)))
        edge_emb = self.W_edge(torch.cat([h[src], h[dst]], dim=-1))
        return h, edge_emb


class DGI(nn.Module):
    def __init__(self, edge_dim: int, hidden: int = 128, edge_out: int = 256):
        super().__init__()
        self.encoder = AnomalELayer(edge_dim, hidden, edge_out)
        # Released Anomal-E: D(features, summary) = features @ W @ summary.
        self.disc_weight = nn.Parameter(torch.empty(edge_out, edge_out))
        bound = 1.0 / math.sqrt(edge_out)
        nn.init.uniform_(self.disc_weight, -bound, bound)
        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, x, edge_index, edge_attr):
        pos = self.encoder(x, edge_index, edge_attr)[1]
        perm = torch.randperm(edge_attr.size(0))
        neg = self.encoder(x, edge_index, edge_attr[perm])[1]
        summary = torch.sigmoid(pos.mean(dim=0))
        pos_logits = torch.matmul(pos, torch.matmul(self.disc_weight, summary))
        neg_logits = torch.matmul(neg, torch.matmul(self.disc_weight, summary))
        return self.loss(pos_logits, torch.ones_like(pos_logits)) + self.loss(neg_logits, torch.zeros_like(neg_logits))


def _train_dgi(train_graph, epochs: int, lr: float, seed: int, hidden: int = 128, edge_out: int = 256, log_every: int = 100):
    torch.manual_seed(seed)
    np.random.seed(seed)
    edge_dim = train_graph["edge_attr"].size(1)
    model = DGI(edge_dim, hidden, edge_out)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x = torch.ones(train_graph["num_nodes"], edge_dim)
    curve = []
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = model(x, train_graph["edge_index"], train_graph["edge_attr"])
        loss.backward()
        opt.step()
        if ep == 1 or ep % log_every == 0 or ep == epochs:
            curve.append({"epoch": ep, "loss": float(loss.detach())})
            if ep == 1 or ep % (log_every * 5) == 0 or ep == epochs:
                _log(f"DGI epoch {ep:5d} loss {float(loss.detach()):.4f}")
    model.eval()
    with torch.no_grad():
        train_emb = model.encoder(x, train_graph["edge_index"], train_graph["edge_attr"])[1].numpy()
        test_graph = None
        # test graph passed separately
    return model, train_emb, curve


def _embeddings(model, graph, edge_dim: int):
    model.eval()
    x = torch.ones(graph["num_nodes"], edge_dim)
    with torch.no_grad():
        return model.encoder(x, graph["edge_index"], graph["edge_attr"])[1].numpy()


def _evaluate(y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return {
        "accuracy": acc,
        "macro_f1": macro,
        "weighted_f1": weighted,
        "attack_recall": float(rec[1]),
        "attack_precision": float(prec[1]),
        "attack_f1": float(f1[1]),
        "far": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _detectors_allowed(names):
    from pyod.models.pca import PCA
    from pyod.models.iforest import IForest
    from pyod.models.cblof import CBLOF
    from pyod.models.hbos import HBOS

    mapping = {"pca": PCA, "iforest": IForest, "cblof": CBLOF, "hbos": HBOS}
    return mapping


def _grid_search(detector_name, fit_X, y_test, test_X):
    """Paper-style grid search: fit each config, evaluate on test, pick best macro-F1."""
    from pyod.models.pca import PCA
    from pyod.models.iforest import IForest
    from pyod.models.cblof import CBLOF
    from pyod.models.hbos import HBOS

    contamination = [0.001, 0.01, 0.04, 0.05, 0.1, 0.2]
    if detector_name == "pca":
        hyper = {"n_components": [5, 10, 15, 20, 25, 30]}
        cls = PCA
    elif detector_name == "iforest":
        hyper = {"n_estimators": [20, 50, 100, 150]}
        cls = IForest
    elif detector_name == "cblof":
        hyper = {"n_clusters": [2, 3, 5, 7, 9, 10]}
        cls = CBLOF
    elif detector_name == "hbos":
        hyper = {"n_bins": [5, 10, 15, 20, 25, 30]}
        cls = HBOS
    else:
        raise ValueError(detector_name)
    keys = list(hyper.keys())
    best = None
    for cont in contamination:
        for vals in _product(hyper.values()):
            kw = dict(zip(keys, vals))
            try:
                clf = cls(contamination=cont, **kw)
                clf.fit(fit_X)
                pred = clf.predict(test_X)
                m = _evaluate(y_test, pred)
            except Exception as e:
                continue
            if best is None or m["macro_f1"] > best["metrics"]["macro_f1"]:
                best = {"params": {"contamination": cont, **kw}, "metrics": m}
    return best


def _product(values):
    import itertools
    return list(itertools.product(*values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--sample-frac", type=float, default=0.1)
    ap.add_argument("--sample-seed", type=int, default=13)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--contamination", type=int, default=0, choices=[0, 4])
    ap.add_argument("--encoding", default="frequency", choices=["frequency", "target"])
    ap.add_argument("--scaling", default="standard", choices=["standard", "l2"])
    ap.add_argument("--node-mode", default="ip", choices=["ip", "hostport"])
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--edge-out", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--detectors", nargs="+", default=["pca", "iforest", "hbos"], choices=["pca", "iforest", "cblof", "hbos"])
    ap.add_argument("--detector-fit", default="all", choices=["all", "benign"])
    ap.add_argument("--max-train-fit", type=int, default=0, help="optional cap on detector fit rows for speed; 0=all")
    ap.add_argument("--out", default=str(REPO / "results/repro_anomal_e_nf_unsw.json"))
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(max(1, min(15, torch.get_num_threads())))
    _log(f"reading {args.csv}")
    sample, train, test = _sample_and_split(args.csv, args.sample_frac, args.sample_seed, args.split_seed)
    _log(f"sample={len(sample)} train={len(train)} test={len(test)}")
    _log(f"train attacks={train['Attack'].value_counts().to_dict()}")

    # Binary labels only used for evaluation and (optionally) target encoding.
    y_train = (train["Attack"].astype(str) != "Benign").astype(int).to_numpy()
    y_test = (test["Attack"].astype(str) != "Benign").astype(int).to_numpy()
    # Graphs are mirrored for bidirectional message passing; duplicate labels
    # so evaluation aligns with the mirrored test edge list.
    y_test_eval = np.concatenate([y_test, y_test])

    if args.contamination == 0:
        train_graph_df = train[train["Attack"].astype(str) == "Benign"].reset_index(drop=True)
        y_train_graph = y_train[train["Attack"].astype(str).to_numpy() == "Benign"]
    else:
        train_graph_df = train.reset_index(drop=True)
        y_train_graph = y_train

    # Feature fit: for 4% contamination use the training rows that enter the
    # graph; for 0% only benign training rows (no attack labels/features).
    Xtr_all, Xte_all, feat_cols = _feature_frame(train_graph_df, test, args.encoding, args.scaling)
    train_graph = _build_graph(train_graph_df, Xtr_all, args.node_mode)
    test_graph = _build_graph(test, Xte_all, args.node_mode)
    _log(f"train graph nodes={train_graph['num_nodes']} original edges={train_graph['n_original_edges']} mirrored={train_graph['edge_index'].shape[1]}")
    _log(f"test graph nodes={test_graph['num_nodes']} original edges={test_graph['n_original_edges']} mirrored={test_graph['edge_index'].shape[1]}")

    _log(f"training DGI ({args.epochs} epochs, encoding={args.encoding}, contamination={args.contamination})")
    model, train_emb, dgi_curve = _train_dgi(train_graph, args.epochs, args.lr, args.seed, args.hidden, args.edge_out)
    test_emb = _embeddings(model, test_graph, len(feat_cols))
    _log(f"embeddings: train={train_emb.shape} test={test_emb.shape}")

    # Detector fit set: all train edge embeddings, or benign train edges only.
    if args.detector_fit == "benign":
        # Need labels aligned with mirrored train edges. For 0% all are benign.
        if args.contamination == 0:
            fit_X = train_emb
        else:
            # train graph built from train_graph_df rows, mirrored; labels 0/1
            y_mirror = np.concatenate([y_train_graph, y_train_graph])
            fit_X = train_emb[y_mirror == 0]
    else:
        fit_X = train_emb
    if args.max_train_fit and len(fit_X) > args.max_train_fit:
        rng = np.random.default_rng(args.seed)
        fit_X = fit_X[rng.choice(len(fit_X), size=args.max_train_fit, replace=False)]
    _log(f"detector fit set: {fit_X.shape}")

    results = {
        "config": vars(args),
        "data": {
            "sample_rows": int(len(sample)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_graph_rows": int(len(train_graph_df)),
            "train_graph_attack_counts": train_graph_df["Attack"].value_counts().to_dict(),
            "train_graph_nodes": int(train_graph["num_nodes"]),
            "test_graph_nodes": int(test_graph["num_nodes"]),
            "features": feat_cols,
            "feature_dim": len(feat_cols),
            "test_attack_counts": test["Attack"].value_counts().to_dict(),
        },
        "dgi": {"epochs": args.epochs, "final_loss": dgi_curve[-1]["loss"] if dgi_curve else None, "curve": dgi_curve},
        "detectors": {},
        "runtime_seconds": None,
    }

    for det in args.detectors:
        _log(f"grid search {det} ...")
        best = _grid_search(det, fit_X, y_test_eval, test_emb)
        results["detectors"][det] = best
        if best:
            m = best["metrics"]
            _log(f"{det}: macroF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} attack_recall={m['attack_recall']:.4f} FAR={m['far']:.4f} params={best['params']}")
        else:
            _log(f"{det}: no valid config")

    results["runtime_seconds"] = float(time.time() - t0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"saved {out} ({results['runtime_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
