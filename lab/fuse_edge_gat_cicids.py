#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Late fusion of the service-aware edge model with the existing CICIDS GAT.

Uses the saved GAT / XGBoost test+val probabilities from
datasets/experiments/six_class_gat_xgb_fusion/fusion_probs.npz and the edge
probabilities saved by ``repro_egraphsage_cicids_hostport.py --save-probs``.

Alpha selection is done on the validation split only; test is reported once for
the selected alpha (plus fixed 0.5 reference). This tests whether the edge
branch is complementary to the flow-node temporal hetero GAT.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
GAT_NPZ = REPO / "datasets/experiments/six_class_gat_xgb_fusion/fusion_probs.npz"


def metrics(y, probs):
    pred = probs.argmax(1)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(6)), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(6))).tolist(),
    }


def best_alpha(val_y, val_gat, val_edge, alphas):
    best = None
    for a in alphas:
        p = a * val_gat + (1 - a) * val_edge
        m = metrics(val_y, p)
        if best is None or m["macro_f1"] > best["macro"]:
            best = {"alpha": float(a), "macro": m["macro_f1"]}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge-probs", required=True)
    ap.add_argument("--out", default=str(REPO / "results/fuse_edge_gat_cicids.json"))
    args = ap.parse_args()
    z = np.load(GAT_NPZ)
    e = np.load(args.edge_probs)
    y_val, y_test = z["y_val"], z["y_test"]
    assert len(y_val) == len(e["val_y"]) and np.array_equal(y_val, e["val_y"]), "val alignment mismatch"
    assert len(y_test) == len(e["test_y"]) and np.array_equal(y_test, e["test_y"]), "test alignment mismatch"
    gv, gt = z["gat_val"], z["gat_test"]
    xv, xt = z["xgb_val"], z["xgb_test"]
    ev, et = e["val_probs"], e["test_probs"]
    alphas = [round(i * 0.05, 2) for i in range(21)]
    out = {"alignment": {"n_val": int(len(y_val)), "n_test": int(len(y_test))}, "alphas": alphas, "gat": {}, "edge": {}, "fusion": {}, "gat_xgb_edge": {}}

    out["gat"] = {"val": metrics(y_val, gv), "test": metrics(y_test, gt)}
    out["edge"] = {"val": metrics(y_val, ev), "test": metrics(y_test, et)}
    ba = best_alpha(y_val, gv, ev, alphas)
    out["fusion"]["best_alpha"] = ba
    pt = ba["alpha"] * gt + (1 - ba["alpha"]) * et
    out["fusion"]["test_at_best_alpha"] = metrics(y_test, pt)
    out["fusion"]["test_alpha_0.5"] = metrics(y_test, 0.5 * gt + 0.5 * et)

    # Three-way grid: GAT + XGB + edge; choose weights on val macro-F1.
    best3 = None
    for wg in [round(i * 0.05, 2) for i in range(21)]:
        for wx in [round(i * 0.05, 2) for i in range(21 - int(round(wg * 20)) + 1)]:
            we = round(1.0 - wg - wx, 2)
            if we < -1e-9 or we > 0.40:  # keep at most 40% edge weight
                continue
            p = wg * gv + wx * xv + we * ev
            m = metrics(y_val, p)
            if best3 is None or m["macro_f1"] > best3["macro"]:
                best3 = {"w_gat": wg, "w_xgb": wx, "w_edge": we, "macro": m["macro_f1"]}
    out["gat_xgb_edge"]["best_weights"] = best3
    p3 = best3["w_gat"] * gt + best3["w_xgb"] * xt + best3["w_edge"] * et
    out["gat_xgb_edge"]["test"] = metrics(y_test, p3)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "gat_test_macro": out["gat"]["test"]["macro_f1"],
        "edge_test_macro": out["edge"]["test"]["macro_f1"],
        "fusion_alpha": ba,
        "fusion_test_macro": out["fusion"]["test_at_best_alpha"]["macro_f1"],
        "fusion_0.5_macro": out["fusion"]["test_alpha_0.5"]["macro_f1"],
        "three_way": best3,
        "three_way_test_macro": out["gat_xgb_edge"]["test"]["macro_f1"],
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
