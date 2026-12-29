#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VM binary (Normal vs Attack) detection with a supervised few-shot temporal heterogeneous GAT.

Task (docs/75): a *supervised/few-shot binary* line, separate from the frozen
normal-only anomaly-detection line (AE v2.1 / VGAE), from the CICIDS six-class
temporal hetero GAT, and from the VM four-class attack-type GAT in
``lab/vm_multiclass_gnn.py``:

    y_binary = 0 (Normal) if y == 0 else 1 (Attack)

Training data (identical capture list to the multiclass experiment):
    c6, c7, c8 + victim2 .. victim7 (normal, attack, and extended/ab captures).
Test data (victim8 held out; labels ONLY for evaluation):
    victim8 normal_ext (30 windows / 1,493 flows) + victim8 attack
    (6 windows / 4,332 flows, including background normal + Scan/Brute/DoS).
    Victim8 never enters training, class weights, scaler fitting, or threshold
    calibration.

Model: the SAME family and primitives as the multiclass experiment, imported
from ``lab/vm_multiclass_gnn.py`` so the graph/scaler/GAT definitions cannot
drift:

  * 2-layer HeteroConv(GATConv) over per-minute flow/host/service graphs
    (flow->src_host, flow->dst_host, flow->service, host->host talks_to);
  * flow features: 99 dims = 76 CICFlowMeter features + 23 causal history cols;
    host features: 8 structural dims (no IP value); service: 2 dims;
  * target-normal z-score scaler fit on training normal flows / all-normal
    training windows (victim8 excluded), clip +-8;
  * binary output head (2 logits).

Baselines only (never the final main model): MLP-99, MLP-76 flow-only, XGBoost-99
(binary:logistic, 200 rounds, same hyper-parameters as
scripts/_train_6class_temporal_xgb.py) and LogReg-99 (lbfgs, C=1.0, max_iter=2000).
All four use the same 99-dim target-normal-scaled X, binary attack-label masks,
seeds, sqrt-inverse class weights, in-sample training-Normal thresholds and
evaluate_scores() as the GAT.  No victim8 tuning.

Label budgets: all training Normal flows are labeled; for Attack flows, a
uniform random subset of 5% / 1% (of all training attack flows, no per-type
floor) is labeled; the remaining attack flows stay in the graphs but do not
contribute to the loss (transductive semi-supervised evaluation).

Class imbalance: sqrt-inverse-frequency class weights from the *labeled*
training flows, normalized to mean 1, used in weighted cross-entropy.

Threshold for ~1% flow-level FPR: chosen ONLY on training data -- the k-th
largest attack probability among training Normal flows (k = floor(0.01 * n)),
no victim8 data.  Because this is in-sample, we also report the threshold-free
AUROC/AP and the test-oracle "Recall@FPR1%" (threshold selected on victim8
Normal flows; diagnostic only, NOT deployable, never used to tune the model).

Window-level: truth = window contains any true attack flow (attack-priority /
any-attack).  Three rules are reported on all 36 victim8 windows AND on the
5-window subset used by the normal-only AE/VGAE protocol (attack capture
15:32-15:36, skipping the 15:31 warm-up):
  - window_max_train_calibrated: window score = max flow p_attack, threshold =
    99th percentile of the same score over training all-normal windows;
  - any_flow_above_flow_threshold: alert if any flow >= flow-level train
    threshold (OR / any-attack aggregation);
  - window_mean_train_calibrated: window score = mean flow p_attack, threshold
    calibrated the same way on training all-normal windows.

Usage:
    .venv/bin/python lab/vm_binary_gnn.py --epochs 2 --seeds 42 \
        --budgets full --no-mlp --out /tmp/vm_binary_smoke.json
    .venv/bin/python lab/vm_binary_gnn.py --epochs 30 \
        --out results/vm_binary_gnn.json

On macOS xgboost 3.1.1 needs the bundled libomp on DYLD_LIBRARY_PATH, e.g.:
    DYLD_LIBRARY_PATH="$PWD/.tools/libomp/23.1.8/lib" \
        .venv/bin/python lab/vm_binary_gnn.py --epochs 30 \
        --seeds 42 2027 3407 --budgets full 5% 1% \
        --out results/vm_binary_gnn.json
If xgboost import fails, the script self-heals by re-executing itself with
DYLD_LIBRARY_PATH="$PWD/.tools/libomp/23.1.8/lib".
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "lab"))
from _lab_flow_columns import MODEL_FEATURES  # noqa: E402
from vm_multiclass_gnn import (  # noqa: E402
    BUDGET_ORDER,
    BUDGETS,
    FEAT_DIM,
    SEEDS_DEFAULT,
    TEST_FILES,
    TRAIN_FILES,
    FlowMLP,
    TargetNormalScaler,
    TemporalHeteroGAT,
    build_graphs,
    dataset_summary,
    load_capture,
    masks_per_graph,
)

FLOW_ONLY_DIM = len(MODEL_FEATURES)  # 76
assert FLOW_ONLY_DIM == 76 and FEAT_DIM == 99

BINARY_CLASSES = ["Normal", "Attack"]
ATTACK_TYPES = [(1, "Scan"), (2, "DoS/DDoS"), (3, "BruteForce")]
TARGET_FPR_GRID = [0.005, 0.01, 0.02, 0.05]
WARMUP_WINDOW = "2026-12-28 15:31"

# Same hyper-parameters as the project's existing temporal XGBoost baseline
# (scripts/_train_6class_temporal_xgb.py), except the binary objective.
XGB_ROUNDS = 200
XGB_NTHREAD = 4
XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 6,
    "eta": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "nthread": XGB_NTHREAD,
}
LOGREG_PARAMS = {
    "solver": "lbfgs",
    "C": 1.0,
    "max_iter": 2000,
}


# ---------------------------------------------------------------------------
# Binary labels, masks, class weights
# ---------------------------------------------------------------------------
def binary_y(y4: np.ndarray) -> np.ndarray:
    return (np.asarray(y4) > 0).astype(np.int64)


def make_binary_mask(y4: np.ndarray, frac: float, rng_seed: int = 12345) -> np.ndarray:
    """All Normal flows labeled; Attack flows sampled uniformly (no per-type floor)."""
    y4 = np.asarray(y4)
    attack_idx = np.flatnonzero(y4 > 0)
    if frac >= 1.0:
        return np.ones(len(y4), dtype=bool)
    rng = np.random.RandomState(rng_seed + int(round(frac * 1000)))
    n = min(len(attack_idx), max(1, int(round(frac * len(attack_idx)))))
    mask = y4 == 0
    mask[rng.choice(attack_idx, size=n, replace=False)] = True
    return mask


def binary_class_weights(y_bin_labeled: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
    cnt = np.bincount(np.asarray(y_bin_labeled), minlength=2).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32), cnt


# ---------------------------------------------------------------------------
# Training / prediction (same loops and hyper-parameters as multiclass)
# ---------------------------------------------------------------------------
def train_gat_binary(
    graphs,
    label_mask: np.ndarray,
    seed: int,
    cfg: dict,
) -> Tuple[TemporalHeteroGAT, float, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    gmasks = masks_per_graph(graphs, label_mask)
    y_train = np.concatenate([g["flow"].y.numpy() for g in graphs])
    cw, cnt = binary_class_weights(binary_y(y_train)[label_mask])
    criterion = nn.CrossEntropyLoss(weight=cw)
    edge_types = graphs[0].edge_types
    model = TemporalHeteroGAT(
        edge_types, hidden=cfg["hidden"], heads=cfg["heads"], dropout=cfg["dropout"], out=2
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    t0 = time.time()
    n = len(graphs)
    for _epoch in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(n)
        for i in order:
            g = graphs[i]
            m = gmasks[i]
            if not bool(m.any()):
                continue
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            yb = (g["flow"].y[m] > 0).long()
            loss = criterion(logits[m], yb)
            loss.backward()
            opt.step()
    return model, time.time() - t0, cw.numpy().copy(), cnt


def train_mlp_binary(
    X: np.ndarray,
    y4: np.ndarray,
    label_mask: np.ndarray,
    seed: int,
    cfg: dict,
) -> Tuple[FlowMLP, float, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.from_numpy(X).float()
    yt = torch.from_numpy(binary_y(y4)).long()
    mt = torch.from_numpy(label_mask)
    cw, cnt = binary_class_weights(yt.numpy()[label_mask])
    criterion = nn.CrossEntropyLoss(weight=cw)
    model = FlowMLP(X.shape[1], hidden=cfg["mlp_hidden"], dropout=cfg["mlp_dropout"], out=2)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["mlp_lr"], weight_decay=cfg["wd"])
    t0 = time.time()
    for _epoch in range(cfg["mlp_epochs"]):
        model.train()
        opt.zero_grad()
        loss = criterion(model(Xt[mt]), yt[mt])
        loss.backward()
        opt.step()
    return model, time.time() - t0, cw.numpy().copy(), cnt


@torch.no_grad()
def predict_gat_attack(model: TemporalHeteroGAT, graphs) -> np.ndarray:
    model.eval()
    probs = []
    for g in graphs:
        logits = model(g.x_dict, g.edge_index_dict)
        probs.append(F.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def predict_mlp_attack(model: FlowMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    return F.softmax(model(torch.from_numpy(X).float()), dim=1)[:, 1].cpu().numpy()


def _import_xgboost():
    """Import xgboost, self-healing the bundled libomp path on macOS if needed."""
    try:
        import xgboost as xgb

        return xgb
    except Exception as exc:  # ImportError or OSError loading libomp.dylib
        lib = REPO / ".tools" / "libomp" / "23.1.8" / "lib"
        if os.environ.get("VM_BINARY_XGB_REEXEC") != "1" and lib.is_dir():
            env = os.environ.copy()
            old = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = str(lib) + (":" + old if old else "")
            env["VM_BINARY_XGB_REEXEC"] = "1"
            print(
                f"[self-heal] xgboost import failed ({exc}); re-exec with "
                f"DYLD_LIBRARY_PATH={lib}",
                flush=True,
            )
            os.execve(sys.executable, [sys.executable] + sys.argv, env)
        raise


def train_xgb_binary(
    X: np.ndarray,
    y4: np.ndarray,
    label_mask: np.ndarray,
    seed: int,
    cfg: dict,
    xgb_mod,
) -> Tuple[object, float, np.ndarray, np.ndarray]:
    """XGBoost binary:logistic on labeled flows, weighted by the shared class weights."""
    t0 = time.time()
    y = binary_y(y4)[label_mask]
    Xl = np.ascontiguousarray(X[label_mask], dtype=np.float32)
    cw, cnt = binary_class_weights(y)
    w = cw.numpy()[y].astype(np.float32)
    params = dict(XGB_PARAMS)
    params["seed"] = int(seed)
    params["verbosity"] = 0
    dtrain = xgb_mod.DMatrix(Xl, label=y, weight=w, nthread=XGB_NTHREAD)
    booster = xgb_mod.train(params, dtrain, num_boost_round=XGB_ROUNDS)
    return booster, time.time() - t0, cw.numpy().copy(), cnt


def predict_xgb_attack(booster, X: np.ndarray, xgb_mod) -> np.ndarray:
    dmat = xgb_mod.DMatrix(np.ascontiguousarray(X, dtype=np.float32), nthread=XGB_NTHREAD)
    return np.asarray(booster.predict(dmat), dtype=np.float64)


def train_logreg_binary(
    X: np.ndarray,
    y4: np.ndarray,
    label_mask: np.ndarray,
    seed: int,
    cfg: dict,
) -> Tuple[LogisticRegression, float, np.ndarray, np.ndarray, int]:
    """L2 logistic regression on labeled flows with sample_weight = shared class weights."""
    t0 = time.time()
    y = binary_y(y4)[label_mask]
    Xl = np.ascontiguousarray(X[label_mask], dtype=np.float64)
    cw, cnt = binary_class_weights(y)
    w = cw.numpy()[y].astype(np.float64)
    clf = LogisticRegression(
        solver=LOGREG_PARAMS["solver"],
        C=LOGREG_PARAMS["C"],
        max_iter=LOGREG_PARAMS["max_iter"],
        random_state=int(seed),
    )
    clf.fit(Xl, y, sample_weight=w)
    n_iter = int(np.ravel(clf.n_iter_)[0]) if hasattr(clf, "n_iter_") else -1
    return clf, time.time() - t0, cw.numpy().copy(), cnt, n_iter


def predict_logreg_attack(clf: LogisticRegression, X: np.ndarray) -> np.ndarray:
    Xf = np.ascontiguousarray(X, dtype=np.float64)
    return np.asarray(clf.predict_proba(Xf)[:, 1], dtype=np.float64)


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
def quantile_threshold_for_fpr(
    normal_scores: np.ndarray, target_fpr: float = 0.01
) -> Tuple[float, float]:
    """Largest-recall threshold t with empirical FPR(score >= t) <= target.

    k = max(1, floor(target * n)); t starts at the k-th largest score and is
    raised to the next distinct value if ties would push the FPR above target.
    This uses only the supplied normal scores (never victim8 for the primary
    threshold).
    """
    s = np.sort(np.asarray(normal_scores, dtype=np.float64))[::-1]
    n = int(s.size)
    if n == 0:
        raise ValueError("no normal scores for threshold calibration")
    k = max(1, int(np.floor(target_fpr * n)))
    t = float(s[k - 1])
    fpr = float(np.mean(s >= t))
    if fpr > target_fpr:
        above = s[s > t]
        if above.size > 0:
            t = float(above.min())
            fpr = float(np.mean(s >= t))
        else:
            t = float(np.nextafter(t, np.inf))
            fpr = 0.0
    return t, fpr


def normal_window_scores(graphs, p: np.ndarray) -> List[dict]:
    """Per all-normal training window: max / mean attack probability."""
    rows: List[dict] = []
    off = 0
    for g in graphs:
        n = int(g["flow"].num_nodes)
        y4 = g["flow"].y.numpy()
        pg = np.asarray(p[off:off + n])
        off += n
        if int((y4 > 0).sum()) == 0:
            rows.append(
                {
                    "capture": str(g.capture),
                    "window": str(g.window),
                    "n_flows": int(n),
                    "score_max": float(pg.max()),
                    "score_mean": float(pg.mean()),
                }
            )
    assert off == len(p), (off, len(p))
    return rows


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _type_metrics(y4: np.ndarray, p: np.ndarray, t: float) -> dict:
    out = {}
    for c, name in ATTACK_TYPES:
        m = y4 == c
        out[name] = {
            "support": int(m.sum()),
            "recall": float((p[m] >= t).mean()) if bool(m.any()) else None,
            "mean_prob": float(p[m].mean()) if bool(m.any()) else None,
            "min_prob": float(p[m].min()) if bool(m.any()) else None,
            "max_prob": float(p[m].max()) if bool(m.any()) else None,
        }
    return out


def decision_metrics(y4: np.ndarray, cap: np.ndarray, p: np.ndarray, t: float) -> dict:
    y = binary_y(y4)
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    normal_ext = cap == "victim8_normal_ext"
    attack_cap = cap == "victim8_attack"
    bg_normal = attack_cap & (y4 == 0)
    att = y4 > 0
    att_in_cap = attack_cap & att

    def fpr(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        pred_attack = int(((p >= t) & mask).sum())
        return {"n": n, "n_pred_attack": pred_attack, "fpr": float(pred_attack / n) if n else None}

    return {
        "threshold": float(t),
        "n": int(len(y)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "balanced_accuracy": float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "fpr": float(fp / max(fp + tn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "predicted_attack_flows": int((p >= t).sum()),
        "victim8_normal_ext": fpr(normal_ext),
        "victim8_attack_background_normal": fpr(bg_normal),
        "attack_flows": {
            "n": int(att.sum()),
            "recall": float((p[att] >= t).mean()) if bool(att.any()) else None,
            "per_type": _type_metrics(y4, p, t),
        },
        "attack_flows_in_attack_capture": {
            "n": int(att_in_cap.sum()),
            "recall": float((p[att_in_cap] >= t).mean()) if bool(att_in_cap.any()) else None,
        },
    }


def ranking_metrics(y4: np.ndarray, p: np.ndarray) -> dict:
    y = binary_y(y4)
    return {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "auroc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
    }


WINDOW_SUBSETS = {
    "all_victim8_36": lambda r: True,
    "normal_ext_30": lambda r: r["capture"] == "victim8_normal_ext",
    "attack_capture_6": lambda r: r["capture"] == "victim8_attack",
    "ae_vgae_shared_5": lambda r: r["capture"] == "victim8_attack" and r["window"] != WARMUP_WINDOW,
}
WINDOW_RULES = [
    "window_max_train_calibrated",
    "any_flow_above_flow_threshold",
    "window_mean_train_calibrated",
]
WINDOW_RULE_DESC = {
    "window_max_train_calibrated": (
        "window score = max flow p_attack; alert iff >= 99th pct of the max score "
        "over training all-normal windows (window-level ~1% FPR target)"
    ),
    "any_flow_above_flow_threshold": (
        "any-attack OR aggregation: alert iff any flow p_attack >= the flow-level "
        "1%-FPR training-normal threshold"
    ),
    "window_mean_train_calibrated": (
        "window score = mean flow p_attack; alert iff >= 99th pct of the mean score "
        "over training all-normal windows (window-level ~1% FPR target)"
    ),
}
WINDOW_PRIMARY_RULE = "window_max_train_calibrated"


def window_rows(
    y4: np.ndarray,
    cap: np.ndarray,
    win: np.ndarray,
    p: np.ndarray,
    t_flow: float,
    t_win_max: float,
    t_win_mean: float,
) -> List[dict]:
    df = pd.DataFrame({"y4": y4, "p": p, "capture": cap, "window": win})
    rows: List[dict] = []
    for (c, w), sub in df.groupby(["capture", "window"], sort=True):
        y4w = sub["y4"].to_numpy()
        pw = sub["p"].to_numpy()
        att = y4w > 0
        types = [name for cc, name in ATTACK_TYPES if bool((y4w == cc).any())]
        normal = y4w == 0
        pred_att = pw >= t_flow
        rows.append(
            {
                "capture": str(c),
                "window": str(w),
                "n_flows": int(len(sub)),
                "n_normal_flows": int(normal.sum()),
                "n_attack_flows": int(att.sum()),
                "attack_type_counts": {
                    name: int((y4w == cc).sum()) for cc, name in ATTACK_TYPES
                },
                "true_attack": bool(att.any()),
                "attack_types": types,
                "score_max": float(pw.max()),
                "score_mean": float(pw.mean()),
                "n_pred_attack_flows": int(pred_att.sum()),
                "n_pred_attack_normal_flows": int((pred_att & normal).sum()),
                "alert_window_max_train_calibrated": bool(pw.max() >= t_win_max),
                "alert_any_flow_above_flow_threshold": bool(pw.max() >= t_flow),
                "alert_window_mean_train_calibrated": bool(pw.mean() >= t_win_mean),
            }
        )
    return rows


def window_counts(rows: List[dict], subset_name: str, rule: str) -> dict:
    sel = [r for r in rows if WINDOW_SUBSETS[subset_name](r)]
    key = "alert_" + rule
    tp = sum(1 for r in sel if r["true_attack"] and r[key])
    fp = sum(1 for r in sel if (not r["true_attack"]) and r[key])
    fn = sum(1 for r in sel if r["true_attack"] and not r[key])
    tn = sum(1 for r in sel if (not r["true_attack"]) and not r[key])
    n_att = sum(1 for r in sel if r["true_attack"])
    n_norm = sum(1 for r in sel if not r["true_attack"])

    def brief(r: dict) -> dict:
        return {
            "capture": r["capture"],
            "window": r["window"],
            "n_flows": r["n_flows"],
            "n_attack_flows": r["n_attack_flows"],
            "score_max": r["score_max"],
            "score_mean": r["score_mean"],
        }

    per_type = {}
    for _cc, name in ATTACK_TYPES:
        tw = [r for r in sel if name in r["attack_types"]]
        alerts = sum(1 for r in tw if r[key])
        per_type[name] = {
            "windows": len(tw),
            "alerts": int(alerts),
            "recall": float(alerts / len(tw)) if tw else None,
        }
    return {
        "n_windows": len(sel),
        "n_attack_windows": int(n_att),
        "n_normal_windows": int(n_norm),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "window_recall": float(tp / max(tp + fn, 1)),
        "window_fpr": float(fp / max(fp + tn, 1)),
        "per_type_window_recall": per_type,
        "fp_windows": [brief(r) for r in sel if (not r["true_attack"]) and r[key]],
        "fn_windows": [brief(r) for r in sel if r["true_attack"] and not r[key]],
    }


def window_report(
    y4: np.ndarray,
    cap: np.ndarray,
    win: np.ndarray,
    p: np.ndarray,
    t_flow: float,
    t_win_max: float,
    t_win_mean: float,
) -> dict:
    rows = window_rows(y4, cap, win, p, t_flow, t_win_max, t_win_mean)
    subsets = {}
    for subset_name in WINDOW_SUBSETS:
        subsets[subset_name] = {
            rule: window_counts(rows, subset_name, rule) for rule in WINDOW_RULES
        }
    return {
        "truth_rule": "window is Attack iff it contains at least one true attack flow (attack-priority / any-attack)",
        "primary_rule": WINDOW_PRIMARY_RULE,
        "rules": WINDOW_RULE_DESC,
        "subsets": subsets,
        "rows": rows,
    }


def _basic_stats(v: np.ndarray) -> dict:
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "p50": float(np.quantile(v, 0.50)),
        "p99": float(np.quantile(v, 0.99)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def _score_stats(p: np.ndarray, y4: np.ndarray) -> dict:
    y = binary_y(y4)
    return {
        "normal": _basic_stats(p[y == 0]),
        "attack": _basic_stats(p[y == 1]),
        "per_type": {
            name: _basic_stats(p[y4 == cc]) for cc, name in ATTACK_TYPES
        },
    }


def evaluate_scores(
    p_test: np.ndarray,
    p_train: np.ndarray,
    y_train4: np.ndarray,
    mask: np.ndarray,
    y_test4: np.ndarray,
    cap_test: np.ndarray,
    win_test: np.ndarray,
    train_graphs,
    target_fpr: float,
) -> dict:
    """Full flow/window evaluation of one score vector (a seed or an ensemble)."""
    train_normal = p_train[y_train4 == 0]
    t_flow, train_fpr = quantile_threshold_for_fpr(train_normal, target_fpr)
    win_train = normal_window_scores(train_graphs, p_train)
    t_win_max, train_win_max_fpr = quantile_threshold_for_fpr(
        np.array([r["score_max"] for r in win_train]), target_fpr
    )
    t_win_mean, train_win_mean_fpr = quantile_threshold_for_fpr(
        np.array([r["score_mean"] for r in win_train]), target_fpr
    )
    # Diagnostic only: threshold chosen on victim8 Normal flows. Never used for
    # model selection or the deployable operating point.
    t_oracle, oracle_fpr = quantile_threshold_for_fpr(p_test[y_test4 == 0], target_fpr)

    thresholds = {
        "flow_train_normal_fpr1": {
            "threshold": float(t_flow),
            "train_normal_empirical_fpr": float(train_fpr),
            "target_fpr": float(target_fpr),
            "policy": "k-th largest p_attack over training Normal flows, k=max(1,floor(target*n)); no victim8 used",
        },
        "window_max_train_normal_fpr1": {
            "threshold": float(t_win_max),
            "train_normal_window_empirical_fpr": float(train_win_max_fpr),
            "target_fpr": float(target_fpr),
            "n_train_normal_windows": int(len(win_train)),
            "policy": "window score max flow p_attack; k-th largest over training all-normal windows",
        },
        "window_mean_train_normal_fpr1": {
            "threshold": float(t_win_mean),
            "train_normal_window_empirical_fpr": float(train_win_mean_fpr),
            "target_fpr": float(target_fpr),
            "n_train_normal_windows": int(len(win_train)),
            "policy": "window score mean flow p_attack; k-th largest over training all-normal windows",
        },
        "victim8_oracle_flow_fpr1": {
            "threshold": float(t_oracle),
            "victim8_normal_empirical_fpr": float(oracle_fpr),
            "target_fpr": float(target_fpr),
            "policy": "DIAGNOSTIC ONLY: threshold chosen on victim8 Normal flows to hit ~1% FPR; not deployable and not used for tuning",
        },
    }

    sensitivity = []
    for tf in TARGET_FPR_GRID:
        tt, _ = quantile_threshold_for_fpr(train_normal, tf)
        dm = decision_metrics(y_test4, cap_test, p_test, tt)
        sensitivity.append(
            {
                "target_train_fpr": float(tf),
                "threshold": float(tt),
                "victim8_fpr": dm["fpr"],
                "victim8_recall": dm["recall"],
                "per_type_recall": {
                    name: dm["attack_flows"]["per_type"][name]["recall"]
                    for _cc, name in ATTACK_TYPES
                },
            }
        )

    stats = _score_stats(p_test, y_test4)
    stats["train_normal"] = _basic_stats(p_train[y_train4 == 0])
    stats["train_attack_labeled"] = _basic_stats(p_train[(y_train4 > 0) & mask])

    return {
        "thresholds": thresholds,
        "flow_level": {
            "ranking": ranking_metrics(y_test4, p_test),
            "operating_point_train_calibrated": decision_metrics(y_test4, cap_test, p_test, t_flow),
            "operating_point_victim8_oracle_fpr1": decision_metrics(
                y_test4, cap_test, p_test, t_oracle
            ),
            "operating_point_0.5": decision_metrics(y_test4, cap_test, p_test, 0.5),
        },
        "window_level": window_report(
            y_test4, cap_test, win_test, p_test, t_flow, t_win_max, t_win_mean
        ),
        "threshold_sensitivity_flow": sensitivity,
        "score_stats": stats,
    }


def summarize_seeds(seed_results: List[dict]) -> dict:
    def agg(getter) -> dict:
        vals = [float(getter(r)) for r in seed_results]
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "values": vals,
        }

    out = {
        "auroc": agg(lambda r: r["evaluation"]["flow_level"]["ranking"]["auroc"]),
        "average_precision": agg(
            lambda r: r["evaluation"]["flow_level"]["ranking"]["average_precision"]
        ),
        "recall_at_train_calibrated_fpr1": agg(
            lambda r: r["evaluation"]["flow_level"]["operating_point_train_calibrated"]["recall"]
        ),
        "victim8_fpr_at_train_calibrated_fpr1": agg(
            lambda r: r["evaluation"]["flow_level"]["operating_point_train_calibrated"]["fpr"]
        ),
        "recall_at_victim8_oracle_fpr1": agg(
            lambda r: r["evaluation"]["flow_level"]["operating_point_victim8_oracle_fpr1"]["recall"]
        ),
    }
    for _cc, name in ATTACK_TYPES:
        out[f"recall_{name}_at_train_calibrated"] = agg(
            lambda r, n=name: r["evaluation"]["flow_level"]["operating_point_train_calibrated"][
                "attack_flows"
            ]["per_type"][n]["recall"]
        )
    for subset in ("all_victim8_36", "ae_vgae_shared_5"):
        out[f"window_tp_primary_{subset}"] = agg(
            lambda r, s=subset: r["evaluation"]["window_level"]["subsets"][s][WINDOW_PRIMARY_RULE]["tp"]
        )
        out[f"window_fp_primary_{subset}"] = agg(
            lambda r, s=subset: r["evaluation"]["window_level"]["subsets"][s][WINDOW_PRIMARY_RULE]["fp"]
        )
        out[f"window_fn_primary_{subset}"] = agg(
            lambda r, s=subset: r["evaluation"]["window_level"]["subsets"][s][WINDOW_PRIMARY_RULE]["fn"]
        )
        out[f"window_tn_primary_{subset}"] = agg(
            lambda r, s=subset: r["evaluation"]["window_level"]["subsets"][s][WINDOW_PRIMARY_RULE]["tn"]
        )
    return out


def headline_from_ensemble(ens: dict) -> dict:
    fl = ens["flow_level"]
    train_op = fl["operating_point_train_calibrated"]
    oracle_op = fl["operating_point_victim8_oracle_fpr1"]
    wl = ens["window_level"]["subsets"]
    primary = WINDOW_PRIMARY_RULE
    any_rule = "any_flow_above_flow_threshold"
    return {
        "auroc": fl["ranking"]["auroc"],
        "average_precision": fl["ranking"]["average_precision"],
        "recall_at_victim8_oracle_fpr1": oracle_op["recall"],
        "victim8_fpr_at_victim8_oracle_fpr1": oracle_op["fpr"],
        "recall_at_train_calibrated_fpr1": train_op["recall"],
        "victim8_fpr_at_train_calibrated_threshold": train_op["fpr"],
        "per_type_recall_at_train_calibrated": {
            name: train_op["attack_flows"]["per_type"][name]["recall"]
            for _cc, name in ATTACK_TYPES
        },
        "thresholds": {
            "flow_train": ens["thresholds"]["flow_train_normal_fpr1"]["threshold"],
            "window_max_train": ens["thresholds"]["window_max_train_normal_fpr1"]["threshold"],
            "window_mean_train": ens["thresholds"]["window_mean_train_normal_fpr1"]["threshold"],
            "flow_victim8_oracle": ens["thresholds"]["victim8_oracle_flow_fpr1"]["threshold"],
        },
        "window_primary_rule": primary,
        "window_primary_all_victim8_36": {
            k: wl["all_victim8_36"][primary][k] for k in ("tp", "fp", "fn", "tn")
        },
        "window_primary_ae_vgae_shared_5": {
            k: wl["ae_vgae_shared_5"][primary][k] for k in ("tp", "fp", "fn", "tn")
        },
        "window_any_flow_rule_all_victim8_36": {
            k: wl["all_victim8_36"][any_rule][k] for k in ("tp", "fp", "fn", "tn")
        },
        "window_any_flow_rule_ae_vgae_shared_5": {
            k: wl["ae_vgae_shared_5"][any_rule][k] for k in ("tp", "fp", "fn", "tn")
        },
        "window_primary_fp_windows_all_36": wl["all_victim8_36"][primary]["fp_windows"],
        "window_primary_fp_windows_shared_5": wl["ae_vgae_shared_5"][primary]["fp_windows"],
        "window_primary_fn_windows_all_36": wl["all_victim8_36"][primary]["fn_windows"],
    }


# ---------------------------------------------------------------------------
# Normal-only AE / VGAE reference (read-only, frozen results)
# ---------------------------------------------------------------------------
def anomaly_line_reference() -> dict:
    ref: dict = {
        "note": (
            "Read-only reference to the frozen normal-only anomaly-detection line. Those models use "
            "ONLY normal training data and no target attack labels, and evaluate the victim8 attack "
            "capture windows 15:32-15:36 (the first window 15:31 is skipped as warm-up); the 30 "
            "normal_ext windows are used for training/calibration, not reported as TN. This binary "
            "GAT is a separate SUPERVISED/FEW-SHOT classifier that uses target attack labels."
        )
    }
    ae_path = REPO / "results" / "ae_v21_ext_eval.json"
    if ae_path.exists():
        ae = json.loads(ae_path.read_text(encoding="utf-8"))["victim8"]
        ref["ae_v21_ext"] = {
            "source": "results/ae_v21_ext_eval.json",
            "tp": int(ae["tp"]),
            "fp": int(ae["fp"]),
            "fn": int(ae["fn"]),
            "tn": int(ae["tn"]),
            "threshold": float(ae["thr"]),
            "evaluated_windows": [str(r["time"]) for r in ae["rows"]],
            "lead_time": "first attack window (15:31) skipped as warm-up; normal_ext windows not in the evaluated rows",
        }
    vg_path = REPO / "results" / "vgae_anomaly_ext.json"
    if vg_path.exists():
        vg = json.loads(vg_path.read_text(encoding="utf-8"))["victim8"]
        prim = vg["primary"]
        warm = prim.get("majority_warmup", [])
        ref["vgae_primary_struct"] = {
            "source": "results/vgae_anomaly_ext.json (victim8.primary)",
            "pooled_counts": prim["majority_counts_by_campaign"]["pooled"],
            "per_seed_counts": prim["per_seed_counts_by_campaign"],
            "majority_auc": prim.get("majority_auc"),
            "warmup_15_31": {
                "alert_struct_majority": bool(warm[0]["alert_struct_majority"]) if warm else None,
                "alert_struct_seeds": [bool(w["alert_struct"]) for w in warm[0]["per_seed"]]
                if warm and "per_seed" in warm[0]
                else None,
                "note": "15:31 is skipped by the VGAE protocol; if counted it would be a false positive",
            },
            "ablations_majority_counts": vg["ablations"]["majority_counts_by_campaign"],
            "primary_disclosure": "struct score was selected post hoc on victim4/victim7 dev data and frozen for victim8; not tuned on victim8",
        }
    ref["shared_eval_subset"] = {
        "name": "ae_vgae_shared_5",
        "definition": "victim8 attack capture windows 15:32-15:36 (3 attack + 2 normal); 15:31 warm-up skipped",
        "reason": "matches the windows reported by AE v2.1 / VGAE; our binary GAT additionally evaluates all 30 normal_ext windows and the 15:31 warm-up window",
    }
    return ref


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="VM binary temporal heterogeneous GAT")
    ap.add_argument("--budgets", nargs="+", default=BUDGET_ORDER)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--epochs", type=int, default=30, help="GAT epochs")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--mlp-epochs", type=int, default=100)
    ap.add_argument("--mlp-hidden", type=int, default=128)
    ap.add_argument("--mlp-lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dropout", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--clip", type=float, default=8.0)
    ap.add_argument("--mask-seed", type=int, default=12345)
    ap.add_argument("--target-fpr", type=float, default=0.01)
    ap.add_argument("--no-mlp", action="store_true")
    ap.add_argument(
        "--save-seed-probs",
        default="",
        help="optional path prefix to save per-seed train/test probabilities for stability analysis",
    )
    ap.add_argument(
        "--no-extra",
        action="store_true",
        help="skip XGBoost-99 and LogReg-99 supervised baseline comparison",
    )
    ap.add_argument("--out", default=str(REPO / "results" / "vm_binary_gnn.json"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    for b in args.budgets:
        if b not in BUDGETS:
            raise SystemExit(f"unknown budget {b!r}; choose from {list(BUDGETS)}")
    xgb_mod = None
    if not args.no_extra:
        xgb_mod = _import_xgboost()
        print(
            f"xgboost {xgb_mod.__version__} / scikit-learn {sklearn.__version__} "
            f"(XGB rounds={XGB_ROUNDS}, nthread={XGB_NTHREAD})",
            flush=True,
        )

    t_start = time.time()
    print("loading VM lab predictions ...", flush=True)
    train_dfs: Dict[str, pd.DataFrame] = {}
    for cap, fname in TRAIN_FILES:
        train_dfs[cap] = load_capture(fname, cap)
        print(f"  train {cap:22s} {len(train_dfs[cap]):5d} flows", flush=True)
    test_dfs: Dict[str, pd.DataFrame] = {}
    for cap, fname in TEST_FILES:
        test_dfs[cap] = load_capture(fname, cap)
        print(f"  test  {cap:22s} {len(test_dfs[cap]):5d} flows", flush=True)

    train_raw: List[dict] = []
    for cap, df in train_dfs.items():
        train_raw.extend(build_graphs(df, cap))
    test_raw: List[dict] = []
    for cap, df in test_dfs.items():
        test_raw.extend(build_graphs(df, cap))
    print(f"raw graphs: train {len(train_raw)}, test {len(test_raw)}", flush=True)
    assert all(not str(g["capture"]).startswith("victim8") for g in train_raw)

    scaler = TargetNormalScaler(train_raw, clip=args.clip)
    print("scaler:", json.dumps(scaler.info, ensure_ascii=False), flush=True)

    train_graphs = [scaler.graph(g) for g in train_raw]
    test_graphs = [scaler.graph(g) for g in test_raw]
    assert train_graphs[0].edge_types == test_graphs[0].edge_types
    edge_types = train_graphs[0].edge_types

    y_train4 = np.concatenate([g["flow"].y.numpy() for g in train_graphs])
    y_test4 = np.concatenate([g["flow"].y.numpy() for g in test_graphs])
    cap_test = np.concatenate(
        [np.full(int(g["flow"].num_nodes), str(g.capture)) for g in test_graphs]
    )
    win_test = np.concatenate(
        [np.full(int(g["flow"].num_nodes), str(g.window)) for g in test_graphs]
    )
    X_train = np.concatenate([scaler.flow_matrix(g) for g in train_raw], axis=0)
    X_test = np.concatenate([scaler.flow_matrix(g) for g in test_raw], axis=0)
    assert len(X_train) == len(y_train4) and len(X_test) == len(y_test4)
    assert int((cap_test == "victim8_normal_ext").sum()) == 1493
    assert int((cap_test == "victim8_attack").sum()) == 4332
    assert int(((y_test4 > 0) & (cap_test == "victim8_normal_ext")).sum()) == 0

    cfg = {
        "epochs": args.epochs,
        "hidden": args.hidden,
        "heads": args.heads,
        "lr": args.lr,
        "weight_decay": args.wd,
        "wd": args.wd,
        "dropout": args.dropout,
        "class_weight": "binary sqrt-inverse frequency from labeled training flows, normalized mean 1",
        "optimizer": "Adam",
        "mlp_epochs": args.mlp_epochs,
        "mlp_hidden": args.mlp_hidden,
        "mlp_lr": args.mlp_lr,
        "mlp_dropout": args.mlp_dropout,
        "gat_threads": args.threads,
        "clip": args.clip,
        "mask_seed": args.mask_seed,
        "target_flow_fpr": args.target_fpr,
        "label_mask_policy": (
            "Normal: all labeled. Attack: uniform random subset over ALL training attack flows "
            "(no per-type floor); unlabeled attack flows remain in the graphs with no loss (transductive)."
        ),
        "threshold_policy": (
            "Flow threshold = k-th largest p_attack on training Normal flows, k=max(1,floor(0.01*n)), "
            "target ~1% in-sample FPR; no victim8 data. Window thresholds calibrated on training "
            "all-normal windows. Victim8-fitted thresholds are diagnostic only (Recall@FPR1%)."
        ),
        "primary_metrics": (
            "victim8 flow AUROC / AP / Recall@FPR1% and per-attack-type recall; window any-attack "
            "TP/FP/FN/TN at 1% training-calibrated flow and window thresholds"
        ),
        "seeds": [int(s) for s in args.seeds],
    }

    results = {
        "experiment": "VM binary Normal vs Attack detection with supervised few-shot temporal heterogeneous GAT",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task_framing": {
            "type": "supervised/few-shot binary classification (Normal vs Attack)",
            "is_normal_only_anomaly_detection": False,
            "attack_labels_used": True,
            "target_attack_labels_used": True,
            "target_domain": "victim8 held-out; labels only for evaluation",
            "normal_labels": "all training Normal flows labeled",
            "attack_labels": "full / uniform random 5% / 1% of training attack flows",
            "test_labels": "victim8 labels only for evaluation; never training/calibration/weights/scaler",
            "main_model_family": "temporal heterogeneous GAT (HeteroConv/GATConv, 2 layers, flow/host/service)",
            "baselines_only": [
                "MLP-99",
                "MLP-76 flow-only",
                "XGBoost-99",
                "LogReg-99",
            ],
            "normal_only_anomaly_line": "frozen AE v2.1 / VGAE remain the normal-only anomaly-detection line; this script does not modify or replace them",
            "relation_to_multiclass": "separate binary task; same training captures, graph conventions, scaler, architecture family and seeds as lab/vm_multiclass_gnn.py",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": __import__("torch_geometric").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xgboost": getattr(xgb_mod, "__version__", None),
            "scikit_learn": sklearn.__version__,
            "xgboost_libomp": (
                "macOS: xgboost 3.1.1 needs .tools/libomp/23.1.8/lib on DYLD_LIBRARY_PATH; "
                "script self-heals by re-exec if xgboost import fails"
            ),
            "device": "cpu",
            "platform": platform.platform(),
        },
        "config": cfg,
        "data": {
            "train": dataset_summary(train_dfs),
            "test": dataset_summary(test_dfs),
            "binary_counts": {
                "train": {
                    "Normal": int((y_train4 == 0).sum()),
                    "Attack": int((y_train4 > 0).sum()),
                },
                "test": {
                    "Normal": int((y_test4 == 0).sum()),
                    "Attack": int((y_test4 > 0).sum()),
                },
            },
            "scaler": scaler.info,
            "graphs": {
                "n_train_graphs": len(train_graphs),
                "n_test_graphs": len(test_graphs),
                "n_train_all_normal_windows": int(
                    sum(1 for g in train_graphs if int(g["flow"].y.sum()) == 0)
                ),
                "edge_types": [list(et) for et in edge_types],
                "in_dims": {nt: int(train_graphs[0][nt].x.shape[1]) for nt in ("flow", "host", "service")},
            },
            "notes": (
                "victim8 labels are used only for evaluation; victim8 is excluded from training, "
                "class weights, scaler fitting and threshold calibration"
            ),
        },
        "normal_only_anomaly_reference": anomaly_line_reference(),
        "models": {},
        "victim8_headline": {},
        "runtime_seconds": None,
    }

    for budget in args.budgets:
        frac = BUDGETS[budget]
        mask = make_binary_mask(y_train4, frac, rng_seed=args.mask_seed)
        y_bin_train = binary_y(y_train4)
        labeled_counts = {
            "Normal": int(((y_bin_train == 0) & mask).sum()),
            "Attack": int(((y_bin_train == 1) & mask).sum()),
        }
        labeled_by_type = {
            name: int(((y_train4 == cc) & mask).sum()) for cc, name in ATTACK_TYPES
        }
        attack_total = int((y_bin_train == 1).sum())
        attack_labeled = int(((y_bin_train == 1) & mask).sum())
        budget_entry = {
            "frac": frac,
            "mask_seed": args.mask_seed,
            "labeled_counts": labeled_counts,
            "labeled_by_attack_type": labeled_by_type,
            "n_labeled": int(mask.sum()),
            "n_train": int(len(y_train4)),
            "attack_flows_labeled": attack_labeled,
            "attack_flows_total": attack_total,
            "unlabeled_attack_flows_in_graph": int(attack_total - attack_labeled),
            "attack_flow_labeled_fraction": float(attack_labeled / max(attack_total, 1)),
            "models": {},
        }
        print(
            f"\n=== budget {budget} (frac={frac}) labeled {int(mask.sum())}/{len(y_train4)} "
            f"attack {attack_labeled}/{attack_total} labeled_by_type={labeled_by_type} ===",
            flush=True,
        )

        # ---- GAT ----
        gat_seed_results = []
        gat_probs_test = []
        gat_probs_train = []
        gat_times = []
        for seed in args.seeds:
            model, secs, cw, cnt = train_gat_binary(train_graphs, mask, seed, cfg)
            p_test = predict_gat_attack(model, test_graphs)
            p_train = predict_gat_attack(model, train_graphs)
            gat_probs_test.append(p_test)
            gat_probs_train.append(p_train)
            gat_times.append(secs)
            ev = evaluate_scores(
                p_test, p_train, y_train4, mask, y_test4, cap_test, win_test,
                train_graphs, args.target_fpr,
            )
            seed_res = {
                "seed": int(seed),
                "train_seconds": float(secs),
                "labeled_class_counts": {
                    "Normal": int(cnt[0]),
                    "Attack": int(cnt[1]),
                },
                "class_weights": {
                    "Normal": float(cw[0]),
                    "Attack": float(cw[1]),
                },
                "evaluation": ev,
            }
            gat_seed_results.append(seed_res)
            r = ev["flow_level"]["ranking"]
            op = ev["flow_level"]["operating_point_train_calibrated"]
            orc = ev["flow_level"]["operating_point_victim8_oracle_fpr1"]
            wl = ev["window_level"]["subsets"]
            print(
                f"  GAT seed {seed}: AUROC={r['auroc']:.4f} AP={r['average_precision']:.4f} "
                f"recall@{args.target_fpr:.0%}train={op['recall']:.4f} (v8FPR={op['fpr']:.4f}) "
                f"recall@oracle={orc['recall']:.4f} "
                f"win36={wl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tp']}/"
                f"{wl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fp']}/"
                f"{wl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fn']}/"
                f"{wl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tn']} "
                f"win5={wl['ae_vgae_shared_5'][WINDOW_PRIMARY_RULE]['tp']}/"
                f"{wl['ae_vgae_shared_5'][WINDOW_PRIMARY_RULE]['fp']}/"
                f"{wl['ae_vgae_shared_5'][WINDOW_PRIMARY_RULE]['fn']}/"
                f"{wl['ae_vgae_shared_5'][WINDOW_PRIMARY_RULE]['tn']} ({secs:.1f}s)",
                flush=True,
            )

        ens_p_test = np.mean(gat_probs_test, axis=0)
        ens_p_train = np.mean(gat_probs_train, axis=0)
        ens_ev = evaluate_scores(
            ens_p_test, ens_p_train, y_train4, mask, y_test4, cap_test, win_test,
            train_graphs, args.target_fpr,
        )
        if args.save_seed_probs:
            win_train = np.concatenate(
                [np.full(int(g["flow"].num_nodes), str(g.window)) for g in train_graphs]
            )
            cap_train = np.concatenate(
                [np.full(int(g["flow"].num_nodes), str(g.capture)) for g in train_graphs]
            )
            np.savez_compressed(
                f"{args.save_seed_probs}_{budget.replace('%', 'pct')}.npz",
                seeds=np.array(args.seeds),
                test_probs=np.stack(gat_probs_test),
                train_probs=np.stack(gat_probs_train),
                y_test=y_test4,
                y_train=y_train4,
                cap_test=cap_test,
                win_test=win_test,
                cap_train=cap_train,
                win_train=win_train,
                mask=mask,
            )
            print(f"  saved per-seed probabilities to {args.save_seed_probs}_{budget.replace('%', 'pct')}.npz", flush=True)

        budget_entry["models"]["gat_temporal_hetero"] = {
            "description": (
                "2-layer HeteroConv/GATConv over flow/host/service graphs; binary 2-logit head; "
                "99-dim flow features (76 flow + 23 temporal); same primitives as vm_multiclass_gnn.py"
            ),
            "seeds": gat_seed_results,
            "seed_summary": summarize_seeds(gat_seed_results),
            "ensemble": ens_ev,
            "train_seconds_per_seed": gat_times,
            "config": {
                "epochs": args.epochs,
                "hidden": args.hidden,
                "heads": args.heads,
                "lr": args.lr,
                "weight_decay": args.wd,
                "dropout": args.dropout,
                "edge_types": [list(et) for et in edge_types],
                "in_dims": {nt: int(train_graphs[0][nt].x.shape[1]) for nt in ("flow", "host", "service")},
                "out_classes": 2,
                "n_gat_params": int(sum(p.numel() for p in model.parameters())),
            },
        }
        c = ens_ev["flow_level"]
        wl = ens_ev["window_level"]["subsets"]
        print(
            f"  GAT ensemble: AUROC={c['ranking']['auroc']:.4f} AP={c['ranking']['average_precision']:.4f} "
            f"recall(train@{args.target_fpr:.0%})={c['operating_point_train_calibrated']['recall']:.4f} "
            f"v8FPR={c['operating_point_train_calibrated']['fpr']:.4f} "
            f"recall(oracle@1%)={c['operating_point_victim8_oracle_fpr1']['recall']:.4f} "
            f"per-type={ {k: round(v['recall'], 3) for k, v in c['operating_point_train_calibrated']['attack_flows']['per_type'].items()} }",
            flush=True,
        )
        print(
            f"    windows primary(all 36)={wl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tp']}/"
            f"{wl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fp']}/"
            f"{wl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fn']}/"
            f"{wl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tn']} "
            f"primary(shared 5)={wl['ae_vgae_shared_5'][WINDOW_PRIMARY_RULE]['tp']}/"
            f"{wl['ae_vgae_shared_5'][WINDOW_PRIMARY_RULE]['fp']}/"
            f"{wl['ae_vgae_shared_5'][WINDOW_PRIMARY_RULE]['fn']}/"
            f"{wl['ae_vgae_shared_5'][WINDOW_PRIMARY_RULE]['tn']} "
            f"anyflow(all 36)={wl['all_victim8_36']['any_flow_above_flow_threshold']['tp']}/"
            f"{wl['all_victim8_36']['any_flow_above_flow_threshold']['fp']}/"
            f"{wl['all_victim8_36']['any_flow_above_flow_threshold']['fn']}/"
            f"{wl['all_victim8_36']['any_flow_above_flow_threshold']['tn']} "
            f"anyflow(shared 5)={wl['ae_vgae_shared_5']['any_flow_above_flow_threshold']['tp']}/"
            f"{wl['ae_vgae_shared_5']['any_flow_above_flow_threshold']['fp']}/"
            f"{wl['ae_vgae_shared_5']['any_flow_above_flow_threshold']['fn']}/"
            f"{wl['ae_vgae_shared_5']['any_flow_above_flow_threshold']['tn']}",
            flush=True,
        )

        # ---- MLP baselines ----
        if not args.no_mlp:
            for name, dims in (("mlp_99", FEAT_DIM), ("mlp_76_flow_only", FLOW_ONLY_DIM)):
                seed_results = []
                mv_test = []
                mv_train = []
                times = []
                for seed in args.seeds:
                    model, secs, cw, cnt = train_mlp_binary(
                        X_train[:, :dims], y_train4, mask, seed, cfg
                    )
                    p_test = predict_mlp_attack(model, X_test[:, :dims])
                    p_train = predict_mlp_attack(model, X_train[:, :dims])
                    mv_test.append(p_test)
                    mv_train.append(p_train)
                    times.append(secs)
                    ev = evaluate_scores(
                        p_test, p_train, y_train4, mask, y_test4, cap_test, win_test,
                        train_graphs, args.target_fpr,
                    )
                    seed_results.append(
                        {
                            "seed": int(seed),
                            "train_seconds": float(secs),
                            "labeled_class_counts": {
                                "Normal": int(cnt[0]),
                                "Attack": int(cnt[1]),
                            },
                            "class_weights": {
                                "Normal": float(cw[0]),
                                "Attack": float(cw[1]),
                            },
                            "evaluation": ev,
                        }
                    )
                    r = ev["flow_level"]["ranking"]
                    op = ev["flow_level"]["operating_point_train_calibrated"]
                    print(
                        f"  {name} seed {seed}: AUROC={r['auroc']:.4f} AP={r['average_precision']:.4f} "
                        f"recall(train@1%)={op['recall']:.4f} v8FPR={op['fpr']:.4f}",
                        flush=True,
                    )
                ens_m = evaluate_scores(
                    np.mean(mv_test, axis=0), np.mean(mv_train, axis=0), y_train4, mask,
                    y_test4, cap_test, win_test, train_graphs, args.target_fpr,
                )
                budget_entry["models"][name] = {
                    "description": (
                        "BASELINE ONLY: MLP on 99-dim flow features (76 flow + 23 temporal), no graph"
                        if dims == FEAT_DIM
                        else "BASELINE ONLY: MLP on 76 flow features only (no temporal, no graph)"
                    ),
                    "seeds": seed_results,
                    "seed_summary": summarize_seeds(seed_results),
                    "ensemble": ens_m,
                    "train_seconds_per_seed": times,
                    "config": {
                        "epochs": args.mlp_epochs,
                        "hidden": args.mlp_hidden,
                        "lr": args.mlp_lr,
                        "weight_decay": args.wd,
                        "dropout": args.mlp_dropout,
                        "in_dim": dims,
                        "out_classes": 2,
                    },
                }
                mc = ens_m["flow_level"]
                mwl = ens_m["window_level"]["subsets"]
                print(
                    f"  {name} ensemble: AUROC={mc['ranking']['auroc']:.4f} "
                    f"AP={mc['ranking']['average_precision']:.4f} "
                    f"recall(train@1%)={mc['operating_point_train_calibrated']['recall']:.4f} "
                    f"v8FPR={mc['operating_point_train_calibrated']['fpr']:.4f} "
                    f"win36(primary)={mwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tp']}/"
                    f"{mwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fp']}/"
                    f"{mwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fn']}/"
                    f"{mwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tn']}",
                    flush=True,
                )

        # ---- XGBoost / LogisticRegression supervised baselines ----
        if not args.no_extra:
            # XGBoost-99: same 99-dim X / mask / seeds / thresholds as GAT and MLP.
            seed_results = []
            xv_test = []
            xv_train = []
            xv_times = []
            for seed in args.seeds:
                booster, secs, cw, cnt = train_xgb_binary(
                    X_train, y_train4, mask, seed, cfg, xgb_mod
                )
                p_test = predict_xgb_attack(booster, X_test, xgb_mod)
                p_train = predict_xgb_attack(booster, X_train, xgb_mod)
                xv_test.append(p_test)
                xv_train.append(p_train)
                xv_times.append(secs)
                ev = evaluate_scores(
                    p_test, p_train, y_train4, mask, y_test4, cap_test, win_test,
                    train_graphs, args.target_fpr,
                )
                seed_results.append(
                    {
                        "seed": int(seed),
                        "train_seconds": float(secs),
                        "labeled_class_counts": {
                            "Normal": int(cnt[0]),
                            "Attack": int(cnt[1]),
                        },
                        "class_weights": {
                            "Normal": float(cw[0]),
                            "Attack": float(cw[1]),
                        },
                        "evaluation": ev,
                    }
                )
                r = ev["flow_level"]["ranking"]
                op = ev["flow_level"]["operating_point_train_calibrated"]
                print(
                    f"  xgb_99 seed {seed}: AUROC={r['auroc']:.4f} "
                    f"AP={r['average_precision']:.4f} "
                    f"recall(train@1%)={op['recall']:.4f} v8FPR={op['fpr']:.4f} "
                    f"({secs:.1f}s)",
                    flush=True,
                )
            ens_x = evaluate_scores(
                np.mean(xv_test, axis=0), np.mean(xv_train, axis=0), y_train4, mask,
                y_test4, cap_test, win_test, train_graphs, args.target_fpr,
            )
            budget_entry["models"]["xgb_99"] = {
                "description": (
                    "BASELINE ONLY: XGBoost binary:logistic on 99-dim flow features (76 flow + "
                    "23 temporal), no graph; 200 rounds, max_depth 6, eta 0.1, subsample 0.8, "
                    "colsample_bytree 0.8, min_child_weight 1, reg_lambda 1.0, tree_method hist, "
                    "nthread 4; sample_weight = sqrt-inverse binary class weights"
                ),
                "seeds": seed_results,
                "seed_summary": summarize_seeds(seed_results),
                "ensemble": ens_x,
                "train_seconds_per_seed": xv_times,
                "config": {
                    "num_boost_round": XGB_ROUNDS,
                    "params": {
                        **{k: v for k, v in XGB_PARAMS.items()},
                        "seed": "per-run seed (42 / 2027 / 3407)",
                        "verbosity": 0,
                    },
                    "sample_weight": "sqrt-inverse binary class weights from labeled training flows",
                    "in_dim": FEAT_DIM,
                    "out_classes": 2,
                    "xgboost_version": xgb_mod.__version__,
                },
            }
            xc = ens_x["flow_level"]
            xwl = ens_x["window_level"]["subsets"]
            print(
                f"  xgb_99 ensemble: AUROC={xc['ranking']['auroc']:.4f} "
                f"AP={xc['ranking']['average_precision']:.4f} "
                f"recall(train@1%)={xc['operating_point_train_calibrated']['recall']:.4f} "
                f"v8FPR={xc['operating_point_train_calibrated']['fpr']:.4f} "
                f"win36(primary)={xwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tp']}/"
                f"{xwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fp']}/"
                f"{xwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fn']}/"
                f"{xwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tn']}",
                flush=True,
            )

            # LogReg-99: same 99-dim X / mask / seeds / thresholds as GAT and MLP.
            seed_results = []
            lv_test = []
            lv_train = []
            lv_times = []
            for seed in args.seeds:
                clf, secs, cw, cnt, n_iter = train_logreg_binary(
                    X_train, y_train4, mask, seed, cfg
                )
                p_test = predict_logreg_attack(clf, X_test)
                p_train = predict_logreg_attack(clf, X_train)
                lv_test.append(p_test)
                lv_train.append(p_train)
                lv_times.append(secs)
                ev = evaluate_scores(
                    p_test, p_train, y_train4, mask, y_test4, cap_test, win_test,
                    train_graphs, args.target_fpr,
                )
                seed_results.append(
                    {
                        "seed": int(seed),
                        "train_seconds": float(secs),
                        "labeled_class_counts": {
                            "Normal": int(cnt[0]),
                            "Attack": int(cnt[1]),
                        },
                        "class_weights": {
                            "Normal": float(cw[0]),
                            "Attack": float(cw[1]),
                        },
                        "n_iter": int(n_iter),
                        "evaluation": ev,
                    }
                )
                r = ev["flow_level"]["ranking"]
                op = ev["flow_level"]["operating_point_train_calibrated"]
                print(
                    f"  logreg_99 seed {seed}: AUROC={r['auroc']:.4f} "
                    f"AP={r['average_precision']:.4f} "
                    f"recall(train@1%)={op['recall']:.4f} v8FPR={op['fpr']:.4f} "
                    f"n_iter={n_iter} ({secs:.1f}s)",
                    flush=True,
                )
            ens_l = evaluate_scores(
                np.mean(lv_test, axis=0), np.mean(lv_train, axis=0), y_train4, mask,
                y_test4, cap_test, win_test, train_graphs, args.target_fpr,
            )
            budget_entry["models"]["logreg_99"] = {
                "description": (
                    "BASELINE ONLY: L2 logistic regression on 99-dim flow features (76 flow + "
                    "23 temporal), no graph; solver lbfgs, C 1.0, max_iter 2000; "
                    "sample_weight = sqrt-inverse binary class weights"
                ),
                "seeds": seed_results,
                "seed_summary": summarize_seeds(seed_results),
                "ensemble": ens_l,
                "train_seconds_per_seed": lv_times,
                "config": {
                    **{k: v for k, v in LOGREG_PARAMS.items()},
                    "random_state": "per-run seed (42 / 2027 / 3407)",
                    "penalty": "l2 (default)",
                    "sample_weight": "sqrt-inverse binary class weights from labeled training flows",
                    "in_dim": FEAT_DIM,
                    "out_classes": 2,
                    "scikit_learn_version": sklearn.__version__,
                },
            }
            lc = ens_l["flow_level"]
            lwl = ens_l["window_level"]["subsets"]
            print(
                f"  logreg_99 ensemble: AUROC={lc['ranking']['auroc']:.4f} "
                f"AP={lc['ranking']['average_precision']:.4f} "
                f"recall(train@1%)={lc['operating_point_train_calibrated']['recall']:.4f} "
                f"v8FPR={lc['operating_point_train_calibrated']['fpr']:.4f} "
                f"win36(primary)={lwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tp']}/"
                f"{lwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fp']}/"
                f"{lwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['fn']}/"
                f"{lwl['all_victim8_36'][WINDOW_PRIMARY_RULE]['tn']}",
                flush=True,
            )

        results["models"][budget] = budget_entry
        head = {
            "frac": frac,
            "labeled_counts": labeled_counts,
            "labeled_by_attack_type": labeled_by_type,
            "attack_flow_labeled_fraction": budget_entry["attack_flow_labeled_fraction"],
        }
        for mname in (
            "gat_temporal_hetero",
            "mlp_99",
            "mlp_76_flow_only",
            "xgb_99",
            "logreg_99",
        ):
            if mname in budget_entry["models"]:
                m = budget_entry["models"][mname]
                h = headline_from_ensemble(m["ensemble"])
                ss = m["seed_summary"]
                h["auroc_seed_mean"] = ss["auroc"]["mean"]
                h["auroc_seed_std"] = ss["auroc"]["std"]
                h["ap_seed_mean"] = ss["average_precision"]["mean"]
                h["ap_seed_std"] = ss["average_precision"]["std"]
                h["recall_at_train_calibrated_seed_mean"] = ss[
                    "recall_at_train_calibrated_fpr1"
                ]["mean"]
                h["recall_at_victim8_oracle_seed_mean"] = ss[
                    "recall_at_victim8_oracle_fpr1"
                ]["mean"]
                head[mname] = h
        results["victim8_headline"][budget] = head

    results["runtime_seconds"] = float(time.time() - t_start)
    results["summary_notes"] = [
        "This is supervised/few-shot binary classification using target attack labels, NOT normal-only anomaly detection.",
        "Frozen AE v2.1 / VGAE remain the normal-only anomaly-detection line; MLP-99, MLP-76, XGBoost-99 and LogReg-99 are baselines only.",
        "XGBoost-99 and LogReg-99 use the same 99-dim target-normal-scaled X, attack-label masks, seeds, sqrt-inverse sample weights and evaluate_scores thresholds as GAT/MLP; no victim8 tuning.",
        "Primary deployable threshold is calibrated on training Normal flows/windows; victim8 oracle Recall@FPR1% is diagnostic only.",
        "victim8 has 36 windows (33 normal, 3 attack: Scan/Brute/DoS) and 5,825 flows (1,785 normal, 4,040 attack).",
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved {out_path} ({results['runtime_seconds']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
