#!/usr/bin/env python
"""Evaluate the official AutoGraphAD checkpoint on the official RefinedDatasetsL2 graphs.

This script reproduces the *inference* side of AutoGraphAD with the authors'
code and released assets:
  - Official checkpoint: epoch=14-step=2580.ckpt (0% contamination, 20% masking,
    1-layer VGAERegulariser-GraphSAGE) from FigShare article 30643508.
  - Official processed graphs: RefinedDatasetsL2 unsw-nb15-heterogenous-no-anomalous-graphs
    sage-0.2-masking (val: file 59656250, test: file 59656235).
  - Official scoring hyper-parameters from the upstream README:
    alpha=0.1, beta=0.5, gamma=0.1, mse=True, percentile=95.
  - Official scoring functions: graph_autoencoders.get_vgae_elbo and
    find_elbo_anomalies (threshold = 95th percentile of val node ELBO).

Usage:
  .venv/bin/python lab/repro_autographad_official.py \
      --ckpt external/assets/autographad/epoch=14-step=2580.ckpt \
      --data-dir /tmp/autographad_data/no_contamination_02mask \
      --out results/repro_autographad_official_0pct.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from torch_geometric.loader import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(REPO, "external", "upstream", "AutoGraphAD", "VGAE_AnomalyScore")
if UPSTREAM not in sys.path:
    sys.path.insert(0, UPSTREAM)

from graph_autoencoders import create_vgae_for_loading, get_vgae_elbo  # noqa: E402


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_official_model(ckpt_path: str, version: str = "regulariser"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = dict(ckpt["hyper_parameters"])
    # Mirrors load_vgae_model() in optimised_grid_search.py, plus the CPU map_location.
    hp["project"] = True
    hp["decoder_concat"] = False
    model = create_vgae_for_loading(hp, ckpt["state_dict"], version=version)
    return model, ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(REPO, "results", "autographad_assets", "epoch=14-step=2580.ckpt"))
    ap.add_argument("--data-dir", default="/tmp/autographad_data/no_contamination_02mask")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--percentile", type=float, default=95.0)
    ap.add_argument("--mse", action="store_true", default=True)
    ap.add_argument("--no-mse", dest="mse", action="store_false")
    ap.add_argument("--version", default="regulariser", choices=["regulariser", "multi-draws"])
    ap.add_argument("--out", default=os.path.join(REPO, "results", "repro_autographad_official_0pct.json"))
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cpu")
    val_path = os.path.join(args.data_dir, "UNSW-NB15val.pt")
    test_path = os.path.join(args.data_dir, "UNSW-NB15test.pt")
    print(f"[load] ckpt={args.ckpt}")
    print(f"[load] val={val_path}")
    print(f"[load] test={test_path}")

    val_graphs = torch.load(val_path, weights_only=False)
    test_graphs = torch.load(test_path, weights_only=False)
    print(f"[load] val graphs={len(val_graphs)} test graphs={len(test_graphs)}")

    model, ckpt = load_official_model(args.ckpt, args.version)
    model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {type(model).__name__} params={n_params} epoch={ckpt.get('epoch')} step={ckpt.get('global_step')}")

    val_loader = DataLoader(val_graphs, batch_size=1, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_graphs, batch_size=1, shuffle=False, num_workers=0)

    val_elbo, val_labels, _, _ = get_vgae_elbo(
        model, val_loader, device="cpu", alpha=args.alpha, beta=args.beta,
        gamma=args.gamma, mse=args.mse, numpy=True, timing=True)
    print(f"[val] scores={tuple(val_elbo.shape)} labels={tuple(val_labels.shape)} elapsed={time.time()-t0:.1f}s")

    test_elbo, test_labels, _, _ = get_vgae_elbo(
        model, test_loader, device="cpu", alpha=args.alpha, beta=args.beta,
        gamma=args.gamma, mse=args.mse, numpy=True, timing=True)
    print(f"[test] scores={tuple(test_elbo.shape)} labels={tuple(test_labels.shape)} elapsed={time.time()-t0:.1f}s")

    threshold = float(torch.quantile(val_elbo, args.percentile / 100.0))
    test_scores = test_elbo.numpy()
    y_true = test_labels.numpy().astype(int)
    y_pred = (test_scores > threshold).astype(int)
    val_scores = val_elbo.numpy()
    y_val = val_labels.numpy().astype(int)
    val_pred = (val_scores > threshold).astype(int)

    def metrics(y_t, y_p, s):
        tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
        return {
            "n_nodes": int(len(y_t)),
            "anomaly_nodes": int(y_t.sum()),
            "anomaly_rate": float(y_t.mean()),
            "threshold": threshold,
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "ap": float(average_precision_score(y_t, s)),
            "roc_auc": float(roc_auc_score(y_t, s)),
            "f1_macro@predict": float(f1_score(y_t, y_p, zero_division=0, average="macro")),
            "accuracy@predict": float(accuracy_score(y_t, y_p)),
            "precision@predict": float(precision_score(y_t, y_p, zero_division=0, average="macro")),
            "recall@predict": float(recall_score(y_t, y_p, zero_division=0, average="macro")),
            "fbeta_macro@predict": float(fbeta_score(y_t, y_p, zero_division=0, beta=2, average="macro")),
            "anomaly_precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "anomaly_recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        }

    test_metrics = metrics(y_true, y_pred, test_scores)
    val_metrics = metrics(y_val, val_pred, val_scores)

    # Auxiliary graph-level view (NOT the official node-level protocol): use mean/max node ELBO.
    graph_labels = np.array([int(g.y) for g in test_graphs])
    graph_mean = []
    graph_max = []
    offsets = np.cumsum([0] + [gg["con"].x.shape[0] for gg in test_graphs])
    for i in range(len(test_graphs)):
        seg = test_scores[offsets[i]:offsets[i + 1]]
        graph_mean.append(float(seg.mean()))
        graph_max.append(float(seg.max()))
    graph_mean = np.array(graph_mean)
    graph_max = np.array(graph_max)

    def graph_metrics(scores):
        return {
            "roc_auc": float(roc_auc_score(graph_labels, scores)),
            "ap": float(average_precision_score(graph_labels, scores)),
            "threshold": threshold,
            "recall_at_threshold": float(((scores > threshold) & (graph_labels == 1)).sum() / max(1, (graph_labels == 1).sum())),
            "false_positive_graphs": int(((scores > threshold) & (graph_labels == 0)).sum()),
            "n_normal_graphs": int((graph_labels == 0).sum()),
        }

    result = {
        "method": "AutoGraphAD official checkpoint + official processed graphs (CPU inference)",
        "protocol": {
            "dataset": "RefinedDatasetsL2 unsw-nb15-heterogenous-no-anomalous-graphs-sage-0.2-masking (0% contamination, 20% masking)",
            "val_file_id": 59656250,
            "test_file_id": 59656235,
            "checkpoint_file_id": 59647037,
            "checkpoint_name": "epoch=14-step=2580.ckpt",
            "model": type(model).__name__,
            "version": args.version,
            "checkpoint_epoch": ckpt.get("epoch"),
            "checkpoint_global_step": ckpt.get("global_step"),
            "n_params": int(n_params),
            "score": "alpha * robust_z(structural NLL) + beta * robust_z(feature MSE) + gamma * robust_z(KL)",
            "alpha": args.alpha,
            "beta": args.beta,
            "gamma": args.gamma,
            "mse": bool(args.mse),
            "percentile": args.percentile,
            "threshold": threshold,
            "threshold_source": "val node-level ELBO 95th percentile",
            "evaluation_level": "connection (con) node-level, as in run_test_elbo()",
            "training_performed": False,
            "note": "Uses the authors' released 0%-contamination checkpoint; no retraining, no hyperparameter search (params from upstream README).",
            "data_md5": {"val": md5(val_path), "test": md5(test_path)},
            "ckpt_md5": md5(args.ckpt),
        },
        "val_node_level": val_metrics,
        "test_node_level_official": test_metrics,
        "test_graph_level_auxiliary": {
            "n_graphs": int(len(graph_labels)),
            "n_anomalous_graphs": int(graph_labels.sum()),
            "mean_score": graph_metrics(graph_mean),
            "max_score": graph_metrics(graph_max),
            "note": "Auxiliary: aggregates node ELBO to graph label; official paper metric is node-level in run_test_elbo().",
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ["val_node_level", "test_node_level_official", "test_graph_level_auxiliary"]},
                     ensure_ascii=False, indent=2))
    print(f"[done] wrote {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
