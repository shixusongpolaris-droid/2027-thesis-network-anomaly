#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce E-GraphSAGE (Lo et al., NOMS 2022) on NF-UNSW-NB15-v2.

Protocol (closest to the released implementation, adapted for CPU/PyG):
  * 10% stratified sample by Attack (seed 13), matching Anomal-E's released
    protocol on the same dataset.
  * 70/30 stratified train/test split by Attack (seed 42).
  * Flow-as-edge graph: source node = (src IP, src port), destination node =
    (dst IP, dst port); source IPs are mapped one-to-one to random private IPs
    (as described in the E-GraphSAGE paper) to avoid IP shortcuts.
  * Edge features: 39 NetFlow features; TCP_FLAGS / L7_PROTO / PROTOCOL target
    encoded, all features standardised (fit on train only).
  * Node features are all-ones, as in E-GraphSAGE.
  * Two E-GraphSAGE layers: hidden=128, mean aggregation, ReLU, dropout=0.2,
    Adam lr=1e-3, cross-entropy. Edges are mirrored (undirected message passing)
    as in the released notebook's `to_directed()`.

This is a faithful PyG reimplementation of the paper's equations, not the
official DGL notebook. We report both binary and multiclass (Benign + 9 attack
types); metrics follow the paper: Accuracy, weighted F1 (paper's multiclass
headline), plus macro F1, attack recall and FAR for honesty.

Usage:
  .venv/bin/python lab/repro_egraphsage_nf_unsw.py --epochs 200
"""
from __future__ import annotations

import argparse
import json
import random
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from category_encoders import TargetEncoder

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO / "external/datasets/NF-UNSW-NB15-v2/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"

ID_COLS = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]
LABEL_COLS = ["Label", "Attack"]
CAT_COLS = ["TCP_FLAGS", "L7_PROTO", "PROTOCOL"]


def _log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _randomize_source_ips(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """One-to-one source-IP randomisation, matching the paper description."""
    rng = random.Random(seed)
    src_ips = sorted(df["IPV4_SRC_ADDR"].astype(str).unique())
    used = set()
    mapping = {}
    for ip in src_ips:
        while True:
            val = rng.randint(0xAC100001, 0xAC1F0001)  # 172.16.0.1 .. 172.31.0.1
            s = socket.inet_ntoa(struct.pack(">I", val))
            if s not in used:
                used.add(s)
                mapping[ip] = s
                break
    out = df.copy()
    out["IPV4_SRC_ADDR"] = out["IPV4_SRC_ADDR"].astype(str).map(mapping)
    return out


def _make_node_ids(df: pd.DataFrame, ip_only: bool = False) -> Tuple[pd.Series, pd.Series]:
    src = df["IPV4_SRC_ADDR"].astype(str)
    dst = df["IPV4_DST_ADDR"].astype(str)
    if ip_only:
        return src, dst
    src = src + ":" + df["L4_SRC_PORT"].astype(str)
    dst = dst + ":" + df["L4_DST_PORT"].astype(str)
    return src, dst


def _prepare_features(train_raw: pd.DataFrame, test_raw: pd.DataFrame, task: str):
    """Target-encode categoricals and standardise; fit on train only."""
    train = train_raw.copy()
    test = test_raw.copy()
    if task == "binary":
        y_train = (train["Attack"].astype(str) != "Benign").astype(int)
        y_test = (test["Attack"].astype(str) != "Benign").astype(int)
        classes = ["Benign", "Attack"]
        y_train_enc = y_train
    elif task == "multiclass":
        # Benign=0, attacks sorted 1..9, deterministic and shared across splits.
        attack_names = sorted([a for a in train["Attack"].astype(str).unique() if a != "Benign"])
        all_names = sorted(set(train["Attack"].astype(str)) | set(test["Attack"].astype(str)))
        attack_names = sorted([a for a in all_names if a != "Benign"])
        mapping = {"Benign": 0}
        mapping.update({a: i + 1 for i, a in enumerate(attack_names)})
        classes = ["Benign"] + attack_names
        y_train_enc = train["Attack"].astype(str).map(mapping).astype(int)
        y_test_enc = test["Attack"].astype(str).map(mapping).astype(int)
        y_test = y_test_enc
    else:
        raise ValueError(task)

    feat_cols = [c for c in train.columns if c not in ID_COLS + LABEL_COLS]
    X_train = train[feat_cols].copy()
    X_test = test[feat_cols].copy()

    # The released notebooks target-encode these three categorical fields.
    enc = TargetEncoder(cols=[c for c in CAT_COLS if c in feat_cols], smoothing=1.0)
    enc.fit(X_train, y_train if task == "binary" else y_train_enc)
    X_train = enc.transform(X_train)
    X_test = enc.transform(X_test)

    # Numeric / encoded features -> standard scale, fit on train only.
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=feat_cols, index=X_train.index)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=feat_cols, index=X_test.index)
    X_train = X_train.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    X_test = X_test.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    if task == "binary":
        y_train_enc = y_train.values
        y_test_enc = y_test.values

    return X_train, X_test, y_train_enc, y_test_enc, classes


def _build_graph(df: pd.DataFrame, X: pd.DataFrame, y, src_node: pd.Series, dst_node: pd.Series,
                 node_map: Dict[str, int] | None = None):
    """Build directed-edge tensors; mirror every flow for undirected message passing."""
    if node_map is None:
        nodes = pd.unique(pd.concat([src_node, dst_node], ignore_index=True))
        node_map = {n: i for i, n in enumerate(nodes)}
    src = src_node.map(node_map).to_numpy(dtype=np.int64)
    dst = dst_node.map(node_map).to_numpy(dtype=np.int64)
    feat = X.to_numpy(dtype=np.float32)
    Y = np.asarray(y, dtype=np.int64)
    edge_index = np.concatenate([
        np.stack([src, dst], axis=0),
        np.stack([dst, src], axis=0),
    ], axis=1)
    edge_attr = np.concatenate([feat, feat], axis=0)
    edge_y = np.concatenate([Y, Y], axis=0)
    return {
        "edge_index": torch.from_numpy(edge_index),
        "edge_attr": torch.from_numpy(edge_attr),
        "edge_y": torch.from_numpy(edge_y),
        "num_nodes": len(node_map),
        "node_map": node_map,
        "n_original_edges": len(src),
    }


class EGSLayer(nn.Module):
    """E-GraphSAGE layer (mean aggregation of edge-aware messages)."""

    def __init__(self, in_dim: int, edge_dim: int, out_dim: int):
        super().__init__()
        self.W_msg = nn.Linear(in_dim + edge_dim, out_dim)
        self.W_apply = nn.Linear(in_dim + out_dim, out_dim)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        m = self.W_msg(torch.cat([x[src], edge_attr], dim=-1))
        n = x.size(0)
        h_neigh = torch.zeros(n, m.size(1), dtype=m.dtype)
        h_neigh.index_add_(0, dst, m)
        cnt = torch.zeros(n, dtype=m.dtype)
        cnt.index_add_(0, dst, torch.ones(m.size(0), dtype=m.dtype))
        h_neigh = h_neigh / cnt.clamp(min=1.0).unsqueeze(1)
        h = F.relu(self.W_apply(torch.cat([x, h_neigh], dim=-1)))
        return h


class EGraphSAGE(nn.Module):
    def __init__(self, feat_dim: int, hidden: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.layer1 = EGSLayer(feat_dim, feat_dim, hidden)
        self.dropout = nn.Dropout(dropout)
        self.layer2 = EGSLayer(hidden, feat_dim, hidden)
        self.pred = nn.Linear(hidden * 2, num_classes)

    def forward(self, x, edge_index, edge_attr):
        h = self.layer1(x, edge_index, edge_attr)
        h = self.dropout(h)
        h = self.layer2(h, edge_index, edge_attr)
        src, dst = edge_index
        emb = torch.cat([h[src], h[dst]], dim=-1)
        return self.pred(emb)


def _metrics(y_true, y_pred, num_classes: int, task: str) -> Dict:
    labels = list(range(num_classes))
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))
    weighted = float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    out = {
        "accuracy": acc,
        "macro_f1": macro,
        "weighted_f1": weighted,
        "per_class": {
            str(i): {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])}
            for i in range(num_classes)
        },
        "confusion_matrix": cm,
    }
    if task == "binary":
        # label 1 = attack
        out["attack_recall"] = float(rec[1])
        out["attack_precision"] = float(prec[1])
        out["attack_f1"] = float(f1[1])
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["far"] = float(fp / (fp + tn)) if (fp + tn) else 0.0
        out["tp"] = int(tp)
        out["fp"] = int(fp)
        out["fn"] = int(fn)
        out["tn"] = int(tn)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--sample-frac", type=float, default=0.1)
    ap.add_argument("--sample-seed", type=int, default=13)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tasks", nargs="+", default=["binary", "multiclass"], choices=["binary", "multiclass"])
    ap.add_argument("--class-weight", default="balanced", choices=["balanced", "none"])
    ap.add_argument("--source-ip-map", default="unique", choices=["unique", "none"])
    ap.add_argument("--out", default=str(REPO / "results/repro_egraphsage_nf_unsw.json"))
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(max(1, min(15, torch.get_num_threads())))
    _log(f"reading {args.csv}")
    df = pd.read_csv(args.csv)
    if args.sample_frac < 1.0:
        sample = df.groupby("Attack").sample(frac=args.sample_frac, random_state=args.sample_seed).reset_index(drop=True)
    else:
        sample = df.reset_index(drop=True)
    del df
    _log(f"sample={len(sample)} flows; attacks={sample['Attack'].value_counts().to_dict()}")

    if args.source_ip_map == "unique":
        sample = _randomize_source_ips(sample, seed=args.sample_seed)
        _log("source IPs mapped one-to-one to random private IPs")

    train_raw, test_raw = train_test_split(
        sample, test_size=0.3, random_state=args.split_seed, stratify=sample["Attack"]
    )
    _log(f"train={len(train_raw)} test={len(test_raw)}")
    _log(f"train attacks={train_raw['Attack'].value_counts().to_dict()}")
    _log(f"test attacks={test_raw['Attack'].value_counts().to_dict()}")

    src_tr, dst_tr = _make_node_ids(train_raw)
    src_te, dst_te = _make_node_ids(test_raw)
    train_nodes = pd.unique(pd.concat([src_tr, dst_tr], ignore_index=True))
    node_map = {n: i for i, n in enumerate(train_nodes)}
    _log(f"train graph nodes={len(node_map)} original edges={len(train_raw)} (mirrored={len(train_raw)*2})")

    results = {
        "config": vars(args),
        "data": {
            "dataset": "NF-UNSW-NB15-v2",
            "full_rows": 2390275,
            "sample_rows": int(len(sample)),
            "train_rows": int(len(train_raw)),
            "test_rows": int(len(test_raw)),
            "train_attack_counts": train_raw["Attack"].value_counts().to_dict(),
            "test_attack_counts": test_raw["Attack"].value_counts().to_dict(),
            "train_nodes": int(len(node_map)),
            "source_ip_map": args.source_ip_map,
        },
        "tasks": {},
        "runtime_seconds": None,
    }

    for task in args.tasks:
        _log(f"===== task {task} =====")
        X_tr, X_te, y_tr, y_te, classes = _prepare_features(train_raw, test_raw, task)
        feat_dim = X_tr.shape[1]
        _log(f"features={feat_dim} classes={classes}")
        g_tr = _build_graph(train_raw, X_tr, y_tr, src_tr, dst_tr, node_map=node_map)
        g_te = _build_graph(test_raw, X_te, y_te, src_te, dst_te, node_map=None)
        _log(f"train graph: nodes={g_tr['num_nodes']} edges={g_tr['edge_index'].shape[1]} | test nodes={g_te['num_nodes']} edges={g_te['edge_index'].shape[1]}")

        model = EGraphSAGE(feat_dim, args.hidden, len(classes), args.dropout)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        if args.class_weight == "balanced":
            cw = compute_class_weight("balanced", classes=np.arange(len(classes)), y=y_tr)
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
            _log(f"class weights={np.round(cw, 3).tolist()}")
        else:
            criterion = nn.CrossEntropyLoss()

        x_tr = torch.ones(g_tr["num_nodes"], feat_dim)
        x_te = torch.ones(g_te["num_nodes"], feat_dim)
        best = None
        curve = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            opt.zero_grad()
            logits = model(x_tr, g_tr["edge_index"], g_tr["edge_attr"])
            loss = criterion(logits, g_tr["edge_y"])
            loss.backward()
            opt.step()
            if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    tr_pred = model(x_tr, g_tr["edge_index"], g_tr["edge_attr"]).argmax(1).numpy()
                    te_logits = model(x_te, g_te["edge_index"], g_te["edge_attr"])
                    te_pred = te_logits.argmax(1).numpy()
                tr_acc = float((tr_pred == g_tr["edge_y"].numpy()).mean())
                te_acc = float((te_pred == g_te["edge_y"].numpy()).mean())
                curve.append({"epoch": epoch, "loss": float(loss), "train_acc": tr_acc, "test_acc": te_acc})
                _log(f"epoch {epoch:4d} loss {float(loss):.4f} train_acc {tr_acc:.4f} test_acc {te_acc:.4f}")
                best = (float(loss), epoch, te_logits.detach().clone())
        # Final evaluation at the last epoch (do not select by test; curve is diagnostic only).
        model.eval()
        with torch.no_grad():
            tr_logits = model(x_tr, g_tr["edge_index"], g_tr["edge_attr"])
            te_logits = model(x_te, g_te["edge_index"], g_te["edge_attr"])
        tr_pred = tr_logits.argmax(1).numpy()
        te_pred = te_logits.argmax(1).numpy()
        test_metrics = _metrics(g_te["edge_y"].numpy(), te_pred, len(classes), task)
        train_metrics = _metrics(g_tr["edge_y"].numpy(), tr_pred, len(classes), task)
        results["tasks"][task] = {
            "classes": classes,
            "feature_dim": int(feat_dim),
            "final_epoch": args.epochs,
            "train": train_metrics,
            "test": test_metrics,
            "curve": curve,
            "train_loss": float(loss),
        }
        _log(f"{task} test: acc={test_metrics['accuracy']:.4f} macroF1={test_metrics['macro_f1']:.4f} weightedF1={test_metrics['weighted_f1']:.4f}")
        if task == "binary":
            _log(f"{task} test: attack_recall={test_metrics['attack_recall']:.4f} FAR={test_metrics['far']:.4f} TP={test_metrics['tp']} FP={test_metrics['fp']}")

    results["runtime_seconds"] = float(time.time() - t0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"saved {out} ({results['runtime_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
