#!/usr/bin/env python
"""Grid-search the official AutoGraphAD anomaly-score weights on the released 0% graphs.

Mirrors optimised_grid_search.search_elbo()/run_test_elbo():
  - For each node, compute the three robust-z components of get_vgae_elbo()
    (structural NLL, feature reconstruction, KL) once.
  - Grid: alpha/beta/gamma in {0.1, 0.5, 1.0}, mse in {True, False},
    percentile in {90, 92, 95, 97, 98, 99}.
  - Threshold = percentile of validation node scores; select by validation
    F1-macro (official refit), and also record the test-optimal and the
    precision/recall-balanced choice for comparison with the paper table.

The component extraction is an exact copy of the official get_vgae_elbo()
loop; the script verifies its scores against the official function for the
README-selected weights (alpha=0.1, beta=0.5, gamma=0.1, mse=True).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as f
from sklearn.metrics import (accuracy_score, average_precision_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch_geometric.loader import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(REPO, "external", "upstream", "AutoGraphAD", "VGAE_AnomalyScore")
if UPSTREAM not in sys.path:
    sys.path.insert(0, UPSTREAM)

from graph_autoencoders import create_vgae_for_loading, get_vgae_elbo, robust_z  # noqa: E402


def load_model(ckpt_path, version="regulariser"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = dict(ckpt["hyper_parameters"])
    hp["project"] = True
    hp["decoder_concat"] = False
    return create_vgae_for_loading(hp, ckpt["state_dict"], version=version)


def extract_components(model, graphs):
    """Exact copy of the official get_vgae_elbo loop, returning the three raw z components."""
    model.eval()
    model.log_sigma = False
    loader = DataLoader(graphs, batch_size=1, shuffle=False, num_workers=0)
    struct_z, mse_z, cos_z, kl_z, labels = [], [], [], [], []
    for batch in loader:
        with torch.no_grad():
            mean_dict, log_var_dict = model.forward(batch)
            nodes_mean = mean_dict["con"]
            nodes_log_var = log_var_dict["con"]
            reconstructed_values = model.decoder_gnn(mean_dict, batch.edge_index_dict)
            mse_loss = f.mse_loss(reconstructed_values["con"], batch["con"].x, reduction="none").mean(dim=1)
            cos_loss = f.cosine_embedding_loss(
                reconstructed_values["con"], batch["con"].x,
                torch.ones(reconstructed_values["con"].shape[0]), reduction="none")
            edge_reconstruction = model.decoder_dot.forward(mean_dict, batch.edge_index_dict, sigmoid=True)
            num_con_nodes = batch["con"].x.shape[0]
            node_losses = torch.zeros(num_con_nodes)
            for edge_type, pred in edge_reconstruction.items():
                src_type, _, dst_type = edge_type
                if src_type == "con" or dst_type == "con":
                    src_idx, dst_idx = batch.edge_index_dict[edge_type]
                    nll = -torch.log(pred + model.EPS)
                    if src_type == "con":
                        node_losses.index_add_(0, src_idx, nll)
                    if dst_type == "con":
                        node_losses.index_add_(0, dst_idx, nll)
            kl = -0.5 * torch.sum(1 + nodes_log_var - nodes_mean.pow(2) - torch.exp(nodes_log_var), dim=1)
            struct_z.append(robust_z(node_losses))
            mse_z.append(robust_z(mse_loss))
            cos_z.append(robust_z(cos_loss))
            kl_z.append(robust_z(kl))
            labels.append(batch.y_node)
    return {
        "struct": torch.cat(struct_z).numpy(),
        "mse": torch.cat(mse_z).numpy(),
        "cos": torch.cat(cos_z).numpy(),
        "kl": torch.cat(kl_z).numpy(),
        "labels": torch.cat(labels).numpy().astype(int),
    }


def scores_for(comp, alpha, beta, gamma, mse):
    feat = comp["mse"] if mse else comp["cos"]
    return alpha * comp["struct"] + beta * feat + gamma * comp["kl"]


def eval_at(val_scores, val_labels, test_scores, test_labels, percentile):
    thr = float(np.percentile(val_scores, percentile))
    out = {"threshold": thr}
    for name, y, s in [("val", val_labels, val_scores), ("test", test_labels, test_scores)]:
        p = (s > thr).astype(int)
        out[name] = {
            "f1_macro": float(f1_score(y, p, zero_division=0, average="macro")),
            "accuracy": float(accuracy_score(y, p)),
            "precision_macro": float(precision_score(y, p, zero_division=0, average="macro")),
            "recall_macro": float(recall_score(y, p, zero_division=0, average="macro")),
            "ap": float(average_precision_score(y, s)),
            "roc_auc": float(roc_auc_score(y, s)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(REPO, "results", "autographad_assets", "epoch=14-step=2580.ckpt"))
    ap.add_argument("--data-dir", default="/tmp/autographad_data/no_contamination_02mask")
    ap.add_argument("--version", default="regulariser", choices=["regulariser", "multi-draws"])
    ap.add_argument("--alpha", type=float, default=0.1, help="README-selected alpha for this contamination level")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--percentile", type=float, default=95.0)
    ap.add_argument("--mse", action="store_true", default=True)
    ap.add_argument("--no-mse", dest="mse", action="store_false")
    ap.add_argument("--paper-acc", type=float, default=0.9769, help="paper Table 1 accuracy for this contamination level")
    ap.add_argument("--paper-f1", type=float, default=0.8423)
    ap.add_argument("--paper-recall", type=float, default=0.8798)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "repro_autographad_official_grid_0pct.json"))
    args = ap.parse_args()
    t0 = time.time()
    val_graphs = torch.load(os.path.join(args.data_dir, "UNSW-NB15val.pt"), weights_only=False)
    test_graphs = torch.load(os.path.join(args.data_dir, "UNSW-NB15test.pt"), weights_only=False)
    model = load_model(args.ckpt, args.version)
    model.eval()
    print("[extract] val components ...")
    vc = extract_components(model, val_graphs)
    print("[extract] test components ...")
    tc = extract_components(model, test_graphs)
    print(f"[extract] done in {time.time()-t0:.1f}s; val nodes={len(vc['labels'])} test nodes={len(tc['labels'])}")

    # Sanity check against the official get_vgae_elbo function for README weights.
    va = DataLoader(val_graphs, batch_size=1, shuffle=False, num_workers=0)
    official_val, official_labels, _, _ = get_vgae_elbo(
        model, va, device="cpu", alpha=0.1, beta=0.5, gamma=0.1, mse=True, numpy=True, timing=True)
    mine = scores_for(vc, 0.1, 0.5, 0.1, True)
    max_diff = float(np.max(np.abs(official_val.numpy() - mine)))
    label_match = bool(np.array_equal(official_labels.numpy().astype(int), vc["labels"]))
    print(f"[check] max|official - component-replay| = {max_diff:.3e}, labels_match={label_match}")

    combos = []
    for alpha in [0.1, 0.5, 1.0]:
        for beta in [0.1, 0.5, 1.0]:
            for gamma in [0.1, 0.5, 1.0]:
                for mse in [True, False]:
                    vs = scores_for(vc, alpha, beta, gamma, mse)
                    ts = scores_for(tc, alpha, beta, gamma, mse)
                    for pct in [90, 92, 95, 97, 98, 99]:
                        r = eval_at(vs, vc["labels"], ts, tc["labels"], pct)
                        combos.append({"alpha": alpha, "beta": beta, "gamma": gamma,
                                       "mse": mse, "percentile": pct, **r})

    by_val_f1 = sorted(combos, key=lambda r: r["val"]["f1_macro"], reverse=True)
    by_test_f1 = sorted(combos, key=lambda r: r["test"]["f1_macro"], reverse=True)
    # "Best balance between F1, precision, recall": rank by min(F1, recall) like the paper's wording.
    by_balance_test = sorted(combos, key=lambda r: min(r["test"]["f1_macro"], r["test"]["recall_macro"]), reverse=True)

    # README-chosen config for this contamination level (passed via CLI)
    readme = next(r for r in combos if abs(r["alpha"] - args.alpha) < 1e-9 and abs(r["beta"] - args.beta) < 1e-9
                  and abs(r["gamma"] - args.gamma) < 1e-9 and r["mse"] is bool(args.mse)
                  and abs(r["percentile"] - args.percentile) < 1e-9)

    result = {
        "protocol": {
            "checkpoint": "epoch=14-step=2580.ckpt (FigShare 59647037)",
            "dataset": "0% contamination, 20% masking official RefinedDatasetsL2 graphs",
            "version": args.version,
            "readme_selected_params": {"alpha": args.alpha, "beta": args.beta, "gamma": args.gamma, "mse": bool(args.mse), "percentile": args.percentile},
            "grid": "alpha/beta/gamma {0.1,0.5,1.0}, mse {True,False}, percentile {90,92,95,97,98,99}",
            "official_selection": "best validation F1-macro@predict (search_elbo refit='f1_macro@predict')",
            "component_replay_max_abs_diff_vs_official": max_diff,
            "labels_match": label_match,
            "val_anomaly_nodes": int(vc["labels"].sum()),
            "test_anomaly_nodes": int(tc["labels"].sum()),
            "n_combinations": len(combos),
        },
        "readme_selected": readme,
        "best_by_val_f1": {"params": {k: by_val_f1[0][k] for k in ["alpha", "beta", "gamma", "mse", "percentile"]},
                           "val": by_val_f1[0]["val"], "test": by_val_f1[0]["test"], "threshold": by_val_f1[0]["threshold"]},
        "best_by_test_f1": {"params": {k: by_test_f1[0][k] for k in ["alpha", "beta", "gamma", "mse", "percentile"]},
                            "val": by_test_f1[0]["val"], "test": by_test_f1[0]["test"], "threshold": by_test_f1[0]["threshold"]},
        "best_by_test_balance_min_f1_recall": {
            "params": {k: by_balance_test[0][k] for k in ["alpha", "beta", "gamma", "mse", "percentile"]},
            "val": by_balance_test[0]["val"], "test": by_balance_test[0]["test"], "threshold": by_balance_test[0]["threshold"]},
        "paper_table": {"accuracy": args.paper_acc, "f1_macro": args.paper_f1, "recall_macro": args.paper_recall},
        "all_combinations": combos,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ["readme_selected", "best_by_val_f1", "best_by_test_f1",
                                             "best_by_test_balance_min_f1_recall", "paper_table"]},
                     ensure_ascii=False, indent=2))
    print(f"[done] wrote {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
