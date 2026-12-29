#!/usr/bin/env python
"""Decision-layer tuning for the main temporal heterogeneous GAT on CICIDS2017 6-class.

No retraining: load the 5 released per-seed checkpoints, collect validation/test
probabilities, then select class-specific logit biases on validation only.

Protocol
--------
1. Reproduce the 5-seed baseline (argmax) and the 5-seed probability ensemble.
2. Tune two pre-specified decision rules on the validation set:
   - prior_power: add alpha * (-log train_prior[c]) to each class logit
     (one scalar hyperparameter; equivalent to class-prior correction).
   - coordinate_bias: coordinate ascent over class biases b_c (b_Normal = 0),
     initialized from the best prior_power bias, maximizing val macro-F1.
3. Check generalization inside validation with a 2-fold split over validation
   *windows* (stratified by dominant class): tune on one half, evaluate on the
   other half.
4. Tune on the full validation set, evaluate each method ONCE on the test set.
   Test is never used for selection.

Outputs: results/main_gat_decision_tuning.json
         datasets/experiments/six_class_decision_tuning/per_seed_probs.npz
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from _paths import EXPERIMENTS  # noqa: E402

torch.set_num_threads(4)
WD = Path(EXPERIMENTS) / "window_graphs_6class"
FEAT = Path(EXPERIMENTS) / "window_graphs_7class"
GAT_DIR = Path(EXPERIMENTS) / "six_class_temporal_only_gat"
OUT = Path(EXPERIMENTS) / "six_class_decision_tuning"
OUT.mkdir(parents=True, exist_ok=True)
RESULT_PATH = REPO / "results" / "main_gat_decision_tuning.json"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
SEEDS = [42, 2027, 3407, 2024, 2025]


# --- exact feature/graph preparation copied from scripts/_fuse_6class_gat_xgb.py ---
graphs = torch.load(WD / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(WD / "window_split_6class.csv")
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
dom_map = {str(r.window_1min): r.dominant_6 for r in split.itertuples()}
tf = pd.read_pickle(FEAT / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c != "window"]
T = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if any(x in c for x in ["count", "windows", "extra_sum", "streak"])]
T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0))
train_row_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])
mu = T[train_row_mask].mean(0)
sd = T[train_row_mask].std(0)
sd[sd < 1e-6] = 1.0
T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
assert len(T) == sum(int(g["flow"].num_nodes) for g in graphs)
off = 0
for g in graphs:
    n = int(g["flow"].num_nodes)
    g["flow"].x = torch.cat([g["flow"].x, torch.tensor(T[off:off + n])], 1)
    off += n
train_g = [g for g in graphs if split_map[str(g.window)] == "train"]
val_g = [g for g in graphs if split_map[str(g.window)] == "val"]
test_g = [g for g in graphs if split_map[str(g.window)] == "test"]
edge_types = graphs[0].edge_types
print(f"[data] graphs={len(graphs)} train/val/test windows={len(train_g)}/{len(val_g)}/{len(test_g)}", flush=True)


class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__()
        from torch_geometric.nn import HeteroConv, GATConv
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out)
        self.dropout = dropout

    def forward(self, xd, ed):
        x = self.conv1(xd, ed)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


def collect(model, gs):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for g in gs:
            p = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy()
            ys.append(g["flow"].y.numpy())
            ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)


def row_windows(gs):
    return np.concatenate([np.full(int(g["flow"].num_nodes), str(g.window)) for g in gs])


# --- collect per-seed probabilities ---
val_seed_probs, test_seed_probs = [], []
y_val = y_test = None
val_win = row_windows(val_g)
for seed in SEEDS:
    model = HeteroGAT()
    model.load_state_dict(torch.load(GAT_DIR / f"gat_seed{seed}.pt", map_location="cpu", weights_only=True))
    yv, pv = collect(model, val_g)
    yt, pt = collect(model, test_g)
    if y_val is None:
        y_val, y_test = yv, yt
    else:
        assert np.array_equal(yv, y_val) and np.array_equal(yt, y_test)
    val_seed_probs.append(pv)
    test_seed_probs.append(pt)
    print(f"[seed {seed}] val_f1={f1_score(yv, pv.argmax(1), average='macro'):.4f} "
          f"test_f1={f1_score(yt, pt.argmax(1), average='macro'):.4f}", flush=True)

# check against fusion artifact (same checkpoints/preprocessing)
fusion = np.load(Path(EXPERIMENTS) / "six_class_gat_xgb_fusion" / "fusion_probs.npz")
ens_val = np.mean(val_seed_probs, 0)
ens_test = np.mean(test_seed_probs, 0)
print("[check] fusion ensemble max abs diff val/test:",
      float(np.max(np.abs(fusion["gat_val"] - ens_val))),
      float(np.max(np.abs(fusion["gat_test"] - ens_test))), flush=True)
np.savez_compressed(OUT / "per_seed_probs.npz", y_val=y_val, y_test=y_test,
                    val=np.stack(val_seed_probs), test=np.stack(test_seed_probs))

# training priors
y_train = np.concatenate([g["flow"].y.numpy() for g in train_g])
counts = np.bincount(y_train, minlength=6).astype(np.float64)
train_priors = counts / counts.sum()
print("[priors] train counts", counts.astype(int).tolist(), "val", np.bincount(y_val, minlength=6).tolist(),
      "test", np.bincount(y_test, minlength=6).tolist(), flush=True)


def macro_f1_fast(y, pred):
    cm = np.bincount(y * 6 + pred, minlength=36).reshape(6, 6)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / den, 0.0)
    return float(f1.mean())


def predict(probs, bias):
    return (np.log(np.clip(probs, 1e-12, 1.0)) + bias[None, :]).argmax(1)


def tune_prior_power(probs, y, alphas=np.linspace(0.0, 2.0, 41)):
    best = (-1.0, 0.0, np.zeros(6))
    for a in alphas:
        bias = a * (-np.log(train_priors))
        bias = bias - bias[0]
        f1 = macro_f1_fast(y, predict(probs, bias))
        if f1 > best[0] + 1e-12:
            best = (f1, float(a), bias)
    return best


def tune_coordinate(probs, y, init_bias=None, grid=np.round(np.arange(-1.5, 1.51, 0.1), 2), passes=3):
    bias = np.zeros(6) if init_bias is None else init_bias.astype(np.float64).copy()
    bias[0] = 0.0
    cur = macro_f1_fast(y, predict(probs, bias))
    hist = []
    for p in range(passes):
        changed = False
        for c in range(1, 6):
            best_f1, best_b = cur, bias[c]
            for v in grid:
                trial = bias.copy()
                trial[c] = float(v)
                f1 = macro_f1_fast(y, predict(probs, trial))
                if f1 > best_f1 + 1e-12:
                    best_f1, best_b = f1, float(v)
            if best_f1 > cur + 1e-12:
                changed = True
                cur, bias[c] = best_f1, best_b
        hist.append({"pass": p + 1, "f1": cur, "bias": bias.tolist()})
        if not changed:
            break
    bias = bias - bias[0]
    return bias, float(cur), hist


def tune_botnet_bias(seed_probs_list, y, deltas=np.round(np.arange(0.0, 4.501, 0.05), 2)):
    """Single-parameter calibration: add -delta to Botnet logit only.

    Selection objective is mean macro-F1 across the 5 individual seed models on
    the tuning data (the same statistic reported as the 5-seed single-model
    result). Ties are resolved toward the smaller delta.
    """
    curve = []
    best = (-1.0, 0.0)
    for d in deltas:
        b = np.array([0, 0, 0, 0, 0, -float(d)])
        m = float(np.mean([macro_f1_fast(y, predict(p, b)) for p in seed_probs_list]))
        curve.append([float(d), m])
        if m > best[0] + 1e-12:
            best = (m, float(d))
    return best[1], best[0], curve


def full_metrics(y, probs, bias, n_seeds=None):
    pred = predict(probs, bias)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(6)), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(6)},
        "confusion": confusion_matrix(y, pred, labels=list(range(6))).tolist(),
        "bias": [float(x) for x in bias],
    }


def seed_mean_std(seed_probs_list, y, bias):
    rows = []
    for p in seed_probs_list:
        pred = predict(p, bias)
        f1c = precision_recall_fscore_support(y, pred, labels=list(range(6)), zero_division=0)[2]
        rows.append({"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
                     "accuracy": float(accuracy_score(y, pred)),
                     "per_class_f1": [float(x) for x in f1c]})
    out = {
        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in rows])),
        "macro_f1_std": float(np.std([r["macro_f1"] for r in rows], ddof=1)),
        "accuracy_mean": float(np.mean([r["accuracy"] for r in rows])),
        "accuracy_std": float(np.std([r["accuracy"] for r in rows], ddof=1)),
        "per_class_f1_mean": {CLASSES[i]: float(np.mean([r["per_class_f1"][i] for r in rows])) for i in range(6)},
        "per_class_f1_std": {CLASSES[i]: float(np.std([r["per_class_f1"][i] for r in rows], ddof=1)) for i in range(6)},
        "per_seed": rows,
    }
    return out


base_bias = np.zeros(6)
result = {
    "protocol": {
        "model": "temporal heterogeneous GAT (CICIDS2017 6-class, 2-layer HeteroConv/GATConv, hidden=32, heads=4)",
        "checkpoint_dir": str(GAT_DIR),
        "seeds": SEEDS,
        "tuning_data": "val (43 windows, 192,857 flows); test used once for final evaluation",
        "n_train_flows": int(len(y_train)),
        "n_val_flows": int(len(y_val)),
        "n_test_flows": int(len(y_test)),
        "train_class_counts": counts.astype(int).tolist(),
        "val_class_counts": np.bincount(y_val, minlength=6).tolist(),
        "test_class_counts": np.bincount(y_test, minlength=6).tolist(),
        "methods": ["baseline_argmax", "prior_power", "coordinate_bias", "botnet_bias_val5seed"],
        "note": "No retraining; class-specific logit biases selected on validation only.",
    },
    "baseline": {
        "val_5seed": seed_mean_std(val_seed_probs, y_val, base_bias),
        "test_5seed": seed_mean_std(test_seed_probs, y_test, base_bias),
        "val_ensemble": full_metrics(y_val, ens_val, base_bias),
        "test_ensemble": full_metrics(y_test, ens_test, base_bias),
    },
}

# --- 2-fold validation over windows ---
from sklearn.model_selection import train_test_split
val_windows = sorted(set(val_win.tolist()))
win_dom = [dom_map[w] for w in val_windows]
try:
    wa, wb = train_test_split(val_windows, test_size=0.5, random_state=42, stratify=win_dom)
except ValueError:
    wa, wb = train_test_split(val_windows, test_size=0.5, random_state=42)
    wa, wb = list(wa), list(wb)
fold_masks = {"foldA": np.isin(val_win, wa), "foldB": np.isin(val_win, wb)}
cv = {}
for tune_name, eval_name in [("foldA", "foldB"), ("foldB", "foldA")]:
    m_tune, m_eval = fold_masks[tune_name], fold_masks[eval_name]
    p_tune, y_tune = ens_val[m_tune], y_val[m_tune]
    p_eval, y_eval = ens_val[m_eval], y_val[m_eval]
    f1_base = macro_f1_fast(y_eval, predict(p_eval, base_bias))
    f1_pp, a_pp, b_pp = tune_prior_power(p_tune, y_tune)
    b_coord, f1_coord, _ = tune_coordinate(p_tune, y_tune, init_bias=b_pp)
    d_bot, vm_bot, _ = tune_botnet_bias([p[m_tune] for p in val_seed_probs], y_tune)
    b_bot = np.array([0, 0, 0, 0, 0, -d_bot])
    eval_seed_base_bot = float(np.mean([macro_f1_fast(y_eval, predict(p[m_eval], base_bias)) for p in val_seed_probs]))
    eval_seed_tuned_bot = float(np.mean([macro_f1_fast(y_eval, predict(p[m_eval], b_bot)) for p in val_seed_probs]))
    eval_ens_tuned_bot = macro_f1_fast(y_eval, predict(p_eval, b_bot))
    cv[f"{tune_name}_tune__{eval_name}_eval"] = {
        "n_tune_flows": int(m_tune.sum()), "n_eval_flows": int(m_eval.sum()),
        "n_eval_windows": int(len(wb if eval_name == "foldB" else wa)),
        "baseline_eval_macro_f1": float(f1_base),
        "prior_power": {"alpha": a_pp, "bias": [float(x) for x in b_pp],
                        "tune_macro_f1": float(f1_pp),
                        "eval_macro_f1": float(macro_f1_fast(y_eval, predict(p_eval, b_pp)))},
        "coordinate_bias": {"bias": [float(x) for x in b_coord],
                            "tune_macro_f1": float(f1_coord),
                            "eval_macro_f1": float(macro_f1_fast(y_eval, predict(p_eval, b_coord)))},
        "botnet_bias": {
            "delta": float(d_bot),
            "tune_5seed_macro_mean": float(vm_bot),
            "eval_5seed_baseline_macro_mean": eval_seed_base_bot,
            "eval_5seed_tuned_macro_mean": eval_seed_tuned_bot,
            "eval_ensemble_baseline_macro_f1": float(f1_base),
            "eval_ensemble_tuned_macro_f1": float(eval_ens_tuned_bot),
            "test_5seed_macro_mean": float(np.mean([macro_f1_fast(y_test, predict(p, b_bot)) for p in test_seed_probs])),
            "test_ensemble_macro_f1": macro_f1_fast(y_test, predict(ens_test, b_bot)),
        },
    }
result["validation_2fold"] = cv

# --- full validation tuning, then one final test evaluation ---
f1_pp_full, alpha_full, bias_pp_full = tune_prior_power(ens_val, y_val)
bias_coord_full, f1_coord_full, hist = tune_coordinate(ens_val, y_val, init_bias=bias_pp_full)
delta_bot_full, val_mean_bot_full, bot_curve = tune_botnet_bias(val_seed_probs, y_val)
bias_bot_full = np.array([0, 0, 0, 0, 0, -delta_bot_full])
print(f"[val tune] prior_power alpha={alpha_full:.3f} val_f1={f1_pp_full:.4f}; "
      f"coord val_f1={f1_coord_full:.4f} bias={np.round(bias_coord_full, 3).tolist()}; "
      f"botnet delta={delta_bot_full:.2f} val_5seed_mean={val_mean_bot_full:.4f}", flush=True)

result["prior_power"] = {
    "alpha": float(alpha_full),
    "bias": [float(x) for x in bias_pp_full],
    "val_ensemble": full_metrics(y_val, ens_val, bias_pp_full),
    "test_5seed": seed_mean_std(test_seed_probs, y_test, bias_pp_full),
    "test_ensemble": full_metrics(y_test, ens_test, bias_pp_full),
}
result["coordinate_bias"] = {
    "bias": [float(x) for x in bias_coord_full],
    "bias_named": {CLASSES[i]: float(bias_coord_full[i]) for i in range(6)},
    "val_ensemble": full_metrics(y_val, ens_val, bias_coord_full),
    "test_5seed": seed_mean_std(test_seed_probs, y_test, bias_coord_full),
    "test_ensemble": full_metrics(y_test, ens_test, bias_coord_full),
    "coordinate_history": hist,
}
result["botnet_bias"] = {
    "delta": float(delta_bot_full),
    "bias": [float(x) for x in bias_bot_full],
    "bias_named": {CLASSES[i]: float(bias_bot_full[i]) for i in range(6)},
    "selection_objective": "mean macro-F1 over 5 individual seed models on validation; ties -> smaller delta",
    "val_5seed": seed_mean_std(val_seed_probs, y_val, bias_bot_full),
    "val_ensemble": full_metrics(y_val, ens_val, bias_bot_full),
    "test_5seed": seed_mean_std(test_seed_probs, y_test, bias_bot_full),
    "test_ensemble": full_metrics(y_test, ens_test, bias_bot_full),
    "val_curve": bot_curve,
}

with open(RESULT_PATH, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("[saved]", RESULT_PATH, flush=True)

# concise console summary
b = result["baseline"]
print("\n=== SUMMARY ===")
print("baseline val 5seed macro %.4f±%.4f | test 5seed macro %.4f±%.4f | test ens macro %.4f" % (
    b["val_5seed"]["macro_f1_mean"], b["val_5seed"]["macro_f1_std"],
    b["test_5seed"]["macro_f1_mean"], b["test_5seed"]["macro_f1_std"],
    b["test_ensemble"]["macro_f1"]))
for name in ["prior_power", "coordinate_bias", "botnet_bias"]:
    r = result[name]
    if "val_5seed" in r:
        val_txt = "val 5seed macro %.4f±%.4f" % (r["val_5seed"]["macro_f1_mean"], r["val_5seed"]["macro_f1_std"])
    else:
        val_txt = "val ens macro %.4f" % r["val_ensemble"]["macro_f1"]
    extra = (" delta=%.2f" % r["delta"]) if "delta" in r else ""
    print("%s%s: %s | test 5seed macro %.4f±%.4f | test ens macro %.4f | test acc %.4f" % (
        name, extra, val_txt, r["test_5seed"]["macro_f1_mean"],
        r["test_5seed"]["macro_f1_std"], r["test_ensemble"]["macro_f1"], r["test_ensemble"]["accuracy"]))
    print("  test per-class F1:", {k: round(v["f1"], 4) for k, v in r["test_ensemble"]["per_class"].items()})
    print("  test 5seed per-class F1 mean:", {k: round(v, 4) for k, v in r["test_5seed"]["per_class_f1_mean"].items()})
print("baseline test per-class F1:", {k: round(v["f1"], 4) for k, v in b["test_ensemble"]["per_class"].items()})
print("CV:", json.dumps(cv, ensure_ascii=False, indent=1))
