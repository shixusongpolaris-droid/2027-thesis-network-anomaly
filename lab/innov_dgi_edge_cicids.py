#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Anomal-E-style DGI pretraining + service-aware edge classifier on CICIDS.

This tests whether the self-supervised edge encoder from Anomal-E helps the
service-aware E-GraphSAGE model on CICIDS2017 six-class:

  * pretrain a 2-layer edge encoder with DGI on the training graph only
    (edge-feature permutation as negative sample, no labels);
  * transfer the encoder layers to ``EGraphSAGEWithResidual``;
  * fine-tune with class-balanced CE, host:port nodes, service-aware edge
    features, and the 23 temporal features.

The pretraining uses no labels and no val/test windows. This is a first
single-seed test; the scratch result to beat is results/innov_service_edge_cicids_full_3seed.json
(seed 42). Run with --seeds 42 2027 3407 once the single-seed signal is known.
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
from sklearn.utils.class_weight import compute_class_weight

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
import repro_egraphsage_cicids_hostport as H  # noqa: E402
from repro_egraphsage_cicids_edge import _load_temporal, CLASSES  # noqa: E402

GRAPH_DIR = REPO / "datasets/experiments/window_graphs_6class"


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class EdgeDGI(nn.Module):
    def __init__(self, feat_dim: int, hidden: int = 128, edge_out: int = 256):
        super().__init__()
        self.layer1 = H.EGSLayer(feat_dim, feat_dim, hidden)
        self.layer2 = H.EGSLayer(hidden, feat_dim, hidden)
        self.W_edge = nn.Linear(hidden * 2, edge_out)
        self.disc_weight = nn.Parameter(torch.empty(edge_out, edge_out))
        bound = 1.0 / (edge_out ** 0.5)
        nn.init.uniform_(self.disc_weight, -bound, bound)
        self.loss = nn.BCEWithLogitsLoss()

    def encode(self, x, edge_index, edge_attr):
        # Use the layer modules directly (they already include ReLU).
        h = self.layer1(x, edge_index, edge_attr)
        h = self.layer2(h, edge_index, edge_attr)
        src, dst = edge_index
        emb = self.W_edge(torch.cat([h[src], h[dst]], dim=-1))
        return h, emb

    def forward(self, x, edge_index, edge_attr):
        _, pos = self.encode(x, edge_index, edge_attr)
        perm = torch.randperm(edge_attr.size(0))
        _, neg = self.encode(x, edge_index, edge_attr[perm])
        summary = torch.sigmoid(pos.mean(0))
        pos_logits = torch.matmul(pos, torch.matmul(self.disc_weight, summary))
        neg_logits = torch.matmul(neg, torch.matmul(self.disc_weight, summary))
        return (self.loss(pos_logits, torch.ones_like(pos_logits))
                + self.loss(neg_logits, torch.zeros_like(neg_logits)))


def _metrics(y, pred):
    labels = list(range(len(CLASSES)))
    acc = float(accuracy_score(y, pred))
    macro = float(f1_score(y, pred, average="macro", zero_division=0))
    weighted = float(f1_score(y, pred, average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    per = {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])} for i, c in enumerate(CLASSES)}
    return {"accuracy": acc, "macro_f1": macro, "weighted_f1": weighted, "per_class": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--pretrain-epochs", type=int, default=100)
    ap.add_argument("--finetune-epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--pretrain-lr", type=float, default=1e-3)
    ap.add_argument("--finetune-lr", type=float, default=1e-3)
    ap.add_argument("--out", default=str(REPO / "results/innov_dgi_edge_cicids_s42.json"))
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(max(1, min(15, torch.get_num_threads())))
    graphs = torch.load(GRAPH_DIR / "six_window_graphs.pt", weights_only=False)
    split = pd.read_csv(GRAPH_DIR / "window_split_6class.csv")
    split["window_1min"] = pd.to_datetime(split["window_1min"])
    split_map = {str(r.window_1min): r.split for r in split.itertuples()}
    meta = H._load_meta([g.window for g in graphs], graphs)
    train_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])
    temporal, tcols = _load_temporal(int(train_mask.sum()), int(train_mask.size), train_mask)
    tr = H._build_split(graphs, split_map, "train", meta, True, temporal, True)
    va = H._build_split(graphs, split_map, "val", meta, True, temporal, True)
    te = H._build_split(graphs, split_map, "test", meta, True, temporal, True)
    feat_dim = int(tr["edge_attr"].shape[1])
    _log(f"feat_dim={feat_dim}; train nodes={tr['num_nodes']} edges={tr['edge_index'].shape[1]}")
    x_tr = torch.ones(tr["num_nodes"], feat_dim)
    x_va = torch.ones(va["num_nodes"], feat_dim)
    x_te = torch.ones(te["num_nodes"], feat_dim)
    out = {"config": vars(args), "data": {"feat_dim": feat_dim, "train_edges": int(tr["edge_index"].shape[1]),
                                          "train_nodes": int(tr["num_nodes"])}, "runs": [], "summary": {}, "runtime_seconds": None}
    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        _log(f"seed {seed}: DGI pretrain {args.pretrain_epochs} epochs")
        dgi = EdgeDGI(feat_dim, args.hidden, 256)
        opt = torch.optim.Adam(dgi.parameters(), lr=args.pretrain_lr)
        dgi_curve = []
        for ep in range(1, args.pretrain_epochs + 1):
            dgi.train()
            opt.zero_grad()
            loss = dgi(x_tr, tr["edge_index"], tr["edge_attr"])
            loss.backward()
            opt.step()
            if ep == 1 or ep % 20 == 0 or ep == args.pretrain_epochs:
                dgi_curve.append({"epoch": ep, "loss": float(loss.detach())})
                if ep == 1 or ep % 20 == 0 or ep == args.pretrain_epochs:
                    _log(f"  DGI ep {ep:3d} loss {float(loss.detach()):.4f}")
        # Fine-tune from pretrained encoder layers.
        model = H.EGraphSAGEWithResidual(feat_dim, args.hidden, len(CLASSES), 0.2)
        model.layer1.load_state_dict(dgi.layer1.state_dict())
        model.layer2.load_state_dict(dgi.layer2.state_dict())
        opt2 = torch.optim.Adam(model.parameters(), lr=args.finetune_lr)
        cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=tr["edge_y"].numpy())
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
        best = {"val_macro": -1.0, "epoch": 0, "state": None, "val": None}
        curve = []
        bad = 0
        for ep in range(1, args.finetune_epochs + 1):
            model.train()
            opt2.zero_grad()
            logits = model(x_tr, tr["edge_index"], tr["edge_attr"])
            loss = criterion(logits, tr["edge_y"])
            loss.backward()
            opt2.step()
            if ep == 1 or ep % 5 == 0 or ep == args.finetune_epochs:
                vm = H._eval(model, va, x_va)
                curve.append({"epoch": ep, "loss": float(loss.detach()), "val_macro_f1": vm["macro_f1"], "val_acc": vm["accuracy"]})
                if vm["macro_f1"] > best["val_macro"]:
                    best = {"val_macro": vm["macro_f1"], "epoch": ep, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "val": vm}
                    bad = 0
                else:
                    bad += 1
                if ep == 1 or ep % 20 == 0 or ep == args.finetune_epochs:
                    _log(f"  FT ep {ep:3d} loss {float(loss.detach()):.4f} val_macro {vm['macro_f1']:.4f} val_acc {vm['accuracy']:.4f}")
                if bad * 5 >= args.patience and ep < args.finetune_epochs:
                    _log(f"  early stop at epoch {ep}")
                    break
        model.load_state_dict(best["state"])
        tm = H._eval(model, te, x_te)
        out["runs"].append({"seed": seed, "best_epoch": best["epoch"], "val": best["val"], "test": tm, "dgi_curve": dgi_curve, "curve": curve})
        _log(f"seed {seed} TEST macroF1={tm['macro_f1']:.4f} acc={tm['accuracy']:.4f} weightedF1={tm['weighted_f1']:.4f}")
    for key in ["macro_f1", "accuracy", "weighted_f1"]:
        vals = [r["test"][key] for r in out["runs"]]
        out["summary"][key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    out["runtime_seconds"] = float(time.time() - t0)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"saved {args.out} ({out['runtime_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
