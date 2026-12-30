#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P0-4: XGBoost on the frozen corrected CICIDS2017 five-class activity holdout.

Reads only the frozen corrected activity split (read-only):
  results/activity_clock/activity/{graphs.pt,rows.csv.gz,split_manifest.csv,
                                    fit_scope.json,activity_holdout_metrics.json,
                                    static_*.pt,temporal_*.pt}
  results/activity_repair/20261229_2325/{baseline_replay.json,E2-baseline/metrics.json}

Writes only results/p0_4_xgb/20261229_2345/ (refuses to overwrite an existing run dir).

Design:
  * protocol.json is written BEFORE any model training and freezes the config.
  * 99 features per flow = g['flow'].x (76) + g['flow'].temporal (23), as stored;
    no preprocessing refit, no extra scaling, row order and labels preserved.
  * XGBoost multi:softprob, 5 classes, seeds 42/2027/3407.
  * Validation-only model selection: custom eval metric macro_f1_fixed5 computed by
    the canonical scripts/_activity_repair_lib.read_metric, maximize, early stopping
    (20 rounds, max 500 rounds). Best iteration is fixed on validation; test is
    evaluated once per seed after the best-iteration model is saved and reloaded.
  * Existing static/temporal GAT baseline numbers are assembled (not rerun) for
    core_comparison.csv. The test set was already observed in earlier experiments,
    so all test numbers are exploratory/regression, not independent validation.

Never imports scripts/_eval_activity_holdout.py (that module trains on import).
No git commit/push is performed. No existing file is modified.
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ensure_libomp() -> None:
    """Re-exec with the bundled libomp on DYLD_LIBRARY_PATH if needed (macOS)."""
    if sys.platform != "darwin":
        return
    base = ROOT / ".tools" / "libomp"
    libdirs = sorted({p.parent for p in base.glob("*/lib/libomp.dylib")})
    if not libdirs:
        return
    current = [p for p in os.environ.get("DYLD_LIBRARY_PATH", "").split(":") if p]
    missing = [str(p) for p in libdirs if str(p) not in current]
    if not missing:
        return
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = ":".join(missing + current)
    os.execve(sys.executable, sys.orig_argv, env)


_ensure_libomp()
os.chdir(ROOT)
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import xgboost as xgb  # noqa: E402

# Canonical metric reader + helpers from the P0-2 repair library. Safe to import:
# it only defines helpers/classes and does not execute training.
from _activity_repair_lib import CLASSES, SEEDS, read_metric, save_json, sha  # noqa: E402

assert CLASSES == ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
assert SEEDS == [42, 2027, 3407]
assert "_eval_activity_holdout" not in sys.modules
CLASSES = list(CLASSES)
SEEDS = [int(s) for s in SEEDS]

# ---------------------------------------------------------------------------
# Fixed paths and pre-registered constants
# ---------------------------------------------------------------------------
DATA_DIR = ROOT / "results/activity_clock/activity"
REPAIR_RUN = ROOT / "results/activity_repair/20261229_2325"
OUT_ROOT = ROOT / "results/p0_4_xgb"
RUN_ID = "20261229_2345"
RUN_DIR = OUT_ROOT / RUN_ID
MODELS_DIR = RUN_DIR / "models"
LOGS_DIR = RUN_DIR / "logs"
CONFUSION_DIR = RUN_DIR / "confusion"
PROTOCOL_PATH = RUN_DIR / "protocol.json"

N_FEATURES = 99
N_FLOW_FEATURES = 76
N_TEMPORAL_FEATURES = 23
N_CLASSES = 5
MAX_ROUNDS = 500
EARLY_STOPPING_ROUNDS = 20
NTHREAD = 8

EXPECTED_WINDOWS = {"train": 135, "val": 43, "test": 106}
EXPECTED_FLOWS = {"train": 201720, "val": 222617, "test": 280401}
EXPECTED_SUPPORTS = {
    "train": {"Normal": 166283, "Scan": 16209, "DoS/DDoS": 11286, "BruteForce": 6703, "WebAttack": 1239},
    "val": {"Normal": 45151, "Scan": 11036, "DoS/DDoS": 164962, "BruteForce": 1233, "WebAttack": 235},
    "test": {"Normal": 136810, "Scan": 9024, "DoS/DDoS": 128027, "BruteForce": 5897, "WebAttack": 643},
}

INPUT_FILES = {
    "graphs": DATA_DIR / "graphs.pt",
    "rows": DATA_DIR / "rows.csv.gz",
    "split_manifest": DATA_DIR / "split_manifest.csv",
    "fit_scope": DATA_DIR / "fit_scope.json",
    "activity_holdout_metrics": DATA_DIR / "activity_holdout_metrics.json",
    "activity_holdout_runs": DATA_DIR / "activity_holdout_runs.csv",
    "baseline_replay": REPAIR_RUN / "baseline_replay.json",
    "e2_baseline_metrics": REPAIR_RUN / "E2-baseline" / "metrics.json",
    "e2_baseline_summary": REPAIR_RUN / "E2-baseline" / "summary.json",
}
INPUT_ROLES = {
    "graphs": "frozen corrected activity graphs: flow features/temporal features/labels/split/window order",
    "rows": "row/split/label manifest used to verify graph label and window order",
    "split_manifest": "window split manifest; verified against rows and graphs",
    "fit_scope": "frozen train-fit scope and feature column names; read-only (no refit)",
    "activity_holdout_metrics": "existing corrected-activity static/temporal GAT holdout metrics (comparison source)",
    "activity_holdout_runs": "existing corrected-activity GAT per-seed aggregate runs (comparison source)",
    "baseline_replay": "existing full canonical baseline replay metrics for static/temporal GAT (comparison source)",
    "e2_baseline_metrics": "existing temporal GAT reproduction metrics (cross-check source; matches holdout metrics)",
    "e2_baseline_summary": "existing temporal GAT reproduction summary (cross-check source)",
}
PROTECTED_FILES = dict(INPUT_FILES)
for _variant in ("static", "temporal"):
    for _seed in SEEDS:
        PROTECTED_FILES[f"baseline_{_variant}_{_seed}"] = DATA_DIR / f"{_variant}_{_seed}.pt"

TEST_STATUS = (
    "exploratory/regression: the corrected activity test set was already observed in prior "
    "activity-holdout experiments; test numbers are not an independent held-out estimate"
)

SCALAR_KEYS = ["accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall"]
SLUG = {"Normal": "Normal", "Scan": "Scan", "DoS/DDoS": "DoS_DDoS", "BruteForce": "BruteForce", "WebAttack": "WebAttack"}
CORE_ORDER = ["Static GAT", "Temporal GAT", "XGBoost"]


# ---------------------------------------------------------------------------
# Small general helpers
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def rel(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


def write_csv(path, rows, fieldnames=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k, "")) for k in fieldnames})


def fmt_pm(mean, std) -> str:
    return f"{float(mean):.4f}±{float(std):.4f}"


def aggregate_values(values, seeds):
    """Mean / sample std (ddof=1) / worst (min; higher-is-better) / worst_seed."""
    pairs = [(int(s), float(v)) for s, v in zip(seeds, values) if v is not None]
    if not pairs:
        return None
    vals = [v for _, v in pairs]
    ss = [s for s, _ in pairs]
    n = len(vals)
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    worst = min(vals)
    worst_seed = ss[vals.index(worst)]
    return {"mean": float(mean), "std_ddof1": float(std), "worst": float(worst), "worst_seed": int(worst_seed), "n_seeds": n}


def file_info(path) -> dict:
    p = Path(path)
    return {"path": rel(p), "sha256": sha(p), "bytes": p.stat().st_size}


def base_xgb_params() -> dict:
    return {
        "objective": "multi:softprob",
        "num_class": N_CLASSES,
        "tree_method": "hist",
        "device": "cpu",
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
        "max_bin": 256,
        "disable_default_eval_metric": 1,
        "nthread": NTHREAD,
        "verbosity": 1,
    }


def xgb_params(seed: int) -> dict:
    p = base_xgb_params()
    p["seed"] = int(seed)
    return p


def environment_info() -> dict:
    libomp = next((p for p in os.environ.get("DYLD_LIBRARY_PATH", "").split(":") if "libomp" in p), "")
    try:
        import torch_geometric

        pyg_version = torch_geometric.__version__
    except Exception:  # pragma: no cover - diagnostic only
        pyg_version = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "xgboost": xgb.__version__,
        "torch": torch.__version__,
        "torch_geometric": pyg_version,
        "libomp_dir": libomp,
        "nthread": NTHREAD,
        "cwd": str(ROOT),
    }


# ---------------------------------------------------------------------------
# Frozen data validation
# ---------------------------------------------------------------------------
def load_facts(rows: pd.DataFrame, fit_scope: dict, split_manifest: pd.DataFrame) -> dict:
    flow_cols = list(fit_scope["columns"]["flow"])
    temporal_cols = list(fit_scope["columns"]["temporal"])
    assert len(flow_cols) == N_FLOW_FEATURES, len(flow_cols)
    assert len(temporal_cols) == N_TEMPORAL_FEATURES, len(temporal_cols)
    fcols = flow_cols + temporal_cols
    assert len(fcols) == N_FEATURES and len(set(fcols)) == N_FEATURES
    assert fit_scope["classes"] == CLASSES
    assert fit_scope["fit"] == "train"

    splits = ["train", "val", "test"]
    assert len(rows) == sum(EXPECTED_FLOWS.values()) == 704738, len(rows)
    assert set(rows["split"].unique()) == set(splits)
    assert int(rows["y"].min()) == 0 and int(rows["y"].max()) == 4

    win_counts = {sp: int((split_manifest["split"] == sp).sum()) for sp in splits}
    flow_counts = {sp: int((rows["split"] == sp).sum()) for sp in splits}
    supports = {sp: {cls: int(((rows["split"] == sp) & (rows["y"] == i)).sum()) for i, cls in enumerate(CLASSES)} for sp in splits}
    assert win_counts == EXPECTED_WINDOWS, win_counts
    assert flow_counts == EXPECTED_FLOWS, flow_counts
    assert supports == EXPECTED_SUPPORTS, supports
    assert int(split_manifest["flows"].sum()) == int(rows.shape[0]) == 704738
    for sp in splits:
        assert abs(int(split_manifest.loc[split_manifest["split"] == sp, "flows"].sum()) - EXPECTED_FLOWS[sp]) == 0

    return {
        "flow_cols": flow_cols,
        "temporal_cols": temporal_cols,
        "feature_cols": fcols,
        "windows": win_counts,
        "flows": flow_counts,
        "supports": supports,
        "split_sha256": sha(DATA_DIR / "split_manifest.csv"),
    }


def graph_facts(graphs) -> dict:
    splits = ["train", "val", "test"]
    win_counts = {sp: 0 for sp in splits}
    flow_counts = {sp: 0 for sp in splits}
    for g in graphs:
        sp = str(g.split)
        assert sp in splits, sp
        win_counts[sp] += 1
        x = g["flow"].x
        t = g["flow"].temporal
        y = g["flow"].y
        assert x.ndim == 2 and x.shape[1] == N_FLOW_FEATURES, tuple(x.shape)
        assert t.ndim == 2 and t.shape[1] == N_TEMPORAL_FEATURES, tuple(t.shape)
        assert x.shape[0] == t.shape[0] == y.shape[0], (x.shape, t.shape, y.shape)
        assert x.dtype == torch.float32 and t.dtype == torch.float32
        assert bool(torch.isfinite(x).all()) and bool(torch.isfinite(t).all())
        assert int(y.min()) >= 0 and int(y.max()) < N_CLASSES
        flow_counts[sp] += int(x.shape[0])
    assert win_counts == EXPECTED_WINDOWS, win_counts
    assert flow_counts == EXPECTED_FLOWS, flow_counts
    return {"windows": win_counts, "flows": flow_counts}


def validate_graphs_against_rows(graphs, rows: pd.DataFrame, facts: dict) -> dict:
    checks = {}
    for sp in ["train", "val", "test"]:
        gs = [g for g in graphs if str(g.split) == sp]
        yg = np.concatenate([g["flow"].y.detach().cpu().numpy().astype(np.int64) for g in gs])
        yr = rows.loc[rows["split"] == sp, "y"].to_numpy(dtype=np.int64)
        assert len(yg) == len(yr) == EXPECTED_FLOWS[sp], (sp, len(yg), len(yr))
        assert np.array_equal(yg, yr), f"label/order mismatch in {sp}"
        gws = [str(g.window) for g in gs]
        rws = list(dict.fromkeys(rows.loc[rows["split"] == sp, "window_1min"].astype(str)))
        assert gws == rws, f"window order mismatch in {sp}"
        support = {cls: int((yg == i).sum()) for i, cls in enumerate(CLASSES)}
        assert support == EXPECTED_SUPPORTS[sp], (sp, support)
        checks[sp] = {
            "graphs": len(gs),
            "flows": int(len(yg)),
            "labels_equal_rows_in_stored_order": True,
            "window_order_equal_rows": True,
            "support": support,
        }
    return checks


# ---------------------------------------------------------------------------
# Protocol and inputs
# ---------------------------------------------------------------------------
def snapshot_protected() -> dict:
    return {name: file_info(path) for name, path in PROTECTED_FILES.items()}


def build_protocol(registered_at: str, facts: dict, before: dict, env: dict, script_sha: str) -> dict:
    return {
        "protocol_id": f"p0_4_xgb_{RUN_ID}",
        "p0_item": "P0-4",
        "registered_at": registered_at,
        "registration_status": "written BEFORE any XGBoost model training in this run; config below is frozen",
        "scope": "Retrain XGBoost on the frozen corrected CICIDS2017 five-class activity holdout so the paper core comparison (static GAT, temporal GAT, XGBoost) is complete. Read-only inputs; no VM/online/web changes.",
        "script": {"path": "scripts/_p0_4_xgb.py", "sha256": script_sha},
        "data": {
            "graphs": before["graphs"],
            "rows": before["rows"],
            "split_manifest": before["split_manifest"],
            "fit_scope": before["fit_scope"],
            "comparison_sources": {
                "activity_holdout_metrics": before["activity_holdout_metrics"],
                "baseline_replay": before["baseline_replay"],
                "e2_baseline_metrics": before["e2_baseline_metrics"],
            },
            "classes": CLASSES,
            "label_mapping": {str(i): c for i, c in enumerate(CLASSES)},
            "windows": facts["windows"],
            "flows": facts["flows"],
            "class_support_by_split": facts["supports"],
            "features": {
                "total": N_FEATURES,
                "flow_76": facts["flow_cols"],
                "temporal_23": facts["temporal_cols"],
                "construction": "per flow node: concat(g['flow'].x [76, standardized], g['flow'].temporal [23, standardized]) exactly as stored",
                "preprocessing": "none in this script: no scaler/refit, no clipping, no feature recomputation; upstream frozen preprocessing is recorded in fit_scope.json",
                "row_order": "graphs list order, rows inside each graph preserved; split arrays filtered in stored order; label order preserved",
                "label_verification": "graph label arrays are checked to equal rows.csv.gz label arrays per split in stored order before training; window order also checked",
            },
            "test_status": TEST_STATUS,
        },
        "seeds": SEEDS,
        "model": {
            "library": "xgboost",
            "version": env["xgboost"],
            "objective": "multi:softprob",
            "num_class": N_CLASSES,
            "params": {**base_xgb_params(), "seed": "<per-seed: 42|2027|3407>"},
            "params_notes": {
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "tree_method": "hist",
                "device": "cpu",
                "min_child_weight": 1,
                "reg_lambda": 1.0,
                "reg_alpha": 0.0,
                "gamma": 0.0,
                "max_bin": 256,
                "nthread": NTHREAD,
                "disable_default_eval_metric": 1,
            },
            "n_estimators_max": MAX_ROUNDS,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "class_weights": "none (unweighted multi:softprob cross-entropy)",
            "threshold_tuning": "none; predictions are argmax of class probabilities",
            "determinism": "xgboost seed=seed controls subsample/colsample/tree growth; fixed row order; CPU hist; fixed nthread=8",
            "eval_metric": {
                "name": "macro_f1_fixed5",
                "implementation": "xgboost custom_metric: read_metric(y_true, pred_probs)['macro_f1_fixed5'] from scripts/_activity_repair_lib.py; pred_probs = multi:softprob probabilities",
                "definition": "unweighted mean of per-class F1 over the fixed five classes; absent true classes contribute 0; argmax over five probabilities",
                "direction": "maximize",
                "evaluated_on": "validation only; the only eval set passed to xgb.train is ('val', dval); default eval metric disabled",
            },
        },
        "selection": {
            "split": "val",
            "metric": "macro_f1_fixed5",
            "direction": "maximize",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "max_rounds": MAX_ROUNDS,
            "tie_break": "XGBoost EarlyStopping uses strict improvement and retains the earliest best iteration; verified against earliest argmax of the validation curve",
            "best_iteration": "0-based XGBoost iteration selected on validation only; saved model contains trees[0:best_iteration+1]",
            "score_precision": "the custom metric is computed full-precision by read_metric, but XGBoost's eval_set logs it to 5 decimals before the EarlyStopping callback consumes it; selection/ties therefore use the logged 5-decimal validation score, while all reported val/test metrics are full-precision read_metric from the reloaded model",
            "test_policy": "test matrix is never passed to xgb.train; evaluated exactly once per seed after best iteration is fixed and the model JSON is saved/reloaded; no test-based selection, no test-based tuning, no threshold tuning",
            "reported": "per-seed val/test canonical read_metric outputs; mean, sample std (ddof=1), worst (minimum) and worst seed across seeds 42/2027/3407",
        },
        "metrics": {
            "canonical_reader": "scripts/_activity_repair_lib.read_metric",
            "fields": [
                "accuracy",
                "macro_f1_fixed5",
                "macro_f1_present",
                "macro_recall_present",
                "worst_class_recall",
                "per_class precision/recall/f1/support",
                "confusion 5x5",
                "support",
                "pred_counts",
                "missing_true_classes",
            ],
            "macro_f1_fixed5": "unweighted mean F1 over fixed five classes; absent classes contribute 0",
            "macro_f1_present": "unweighted mean F1 over classes with support>0",
            "worst_class_recall": "minimum recall among present true classes",
            "aggregation": {
                "mean": "arithmetic mean across seeds",
                "std": "sample standard deviation across seeds, ddof=1",
                "worst": "minimum across seeds (all reported metrics are higher-is-better)",
                "worst_seed": "seed attaining the minimum",
            },
        },
        "comparison": {
            "targets": ["Static GAT (76 flow features, no temporal)", "Temporal GAT (76 flow + 23 temporal = 99 features)"],
            "policy": "assemble existing corrected-activity baseline numbers from activity_holdout_metrics.json / baseline_replay.json / E2-baseline; do not rerun GAT",
            "selection_note": "all models select on validation macro_f1_fixed5 only; GAT best epoch, XGBoost best iteration",
            "test_status": TEST_STATUS,
            "outputs": ["core_comparison.csv", "core_comparison_per_seed.csv", "core_comparison_per_class.csv", "core_comparison_provenance.json"],
        },
        "caveats": [
            "The corrected activity test set was already observed in prior experiments; all test metrics here and in the comparison are exploratory/regression, not independent validation.",
            "BruteForce validation windows are all FTP while test windows are all SSH; test BruteForce recall measures cross-service distribution shift, not in-distribution BruteForce performance.",
            "XGBoost is a per-flow tabular model using the same 99 feature vectors; it does not use graph edges, unlike the GAT baselines.",
            "No class weights, threshold tuning, or test-based hyperparameter/iteration selection were used.",
            "Static/temporal GAT baseline numbers are existing run outputs (not rerun); baseline selection used validation macro_f1_fixed5.",
        ],
    }


# ---------------------------------------------------------------------------
# XGBoost training / evaluation
# ---------------------------------------------------------------------------
def make_macro_f1_metric():
    def _metric(predt, dtrain):
        y_true = dtrain.get_label().astype(np.int32, copy=False)
        probs = np.asarray(predt)
        if probs.ndim != 2 or probs.shape[1] != N_CLASSES:
            raise ValueError(f"custom metric expected (n,{N_CLASSES}) probabilities, got {probs.shape}")
        return "macro_f1_fixed5", float(read_metric(y_true, probs)["macro_f1_fixed5"])

    return _metric


def build_split_arrays(graphs, split: str):
    gs = [g for g in graphs if str(g.split) == split]
    xs = []
    ys = []
    for g in gs:
        x = torch.cat([g["flow"].x, g["flow"].temporal], dim=1).detach().cpu().numpy()
        xs.append(x.astype(np.float32, copy=False))
        ys.append(g["flow"].y.detach().cpu().numpy().astype(np.int64, copy=False))
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    assert X.shape == (EXPECTED_FLOWS[split], N_FEATURES), X.shape
    assert np.isfinite(X).all()
    assert y.shape == (EXPECTED_FLOWS[split],)
    return np.ascontiguousarray(X), y


def predict_probs(booster, dmat, split: str) -> np.ndarray:
    probs = np.asarray(booster.predict(dmat), dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != N_CLASSES:
        raise ValueError(f"{split}: expected (n,{N_CLASSES}) probabilities, got {probs.shape}")
    if not np.isfinite(probs).all():
        raise ValueError(f"{split}: non-finite probabilities")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError(f"{split}: probability rows do not sum to 1")
    return probs


def train_one_seed(seed: int, dtrain, dval, dtest, y: dict, fcols: list[str]):
    print(f"\n{'=' * 78}\nXGBoost seed {seed}: training (max {MAX_ROUNDS} rounds, early stopping {EARLY_STOPPING_ROUNDS}, nthread {NTHREAD})\n{'=' * 78}", flush=True)
    seed_t0 = time.time()
    params = xgb_params(seed)
    evals_result: dict = {}
    t0 = time.time()
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=MAX_ROUNDS,
        evals=[(dval, "val")],
        custom_metric=make_macro_f1_metric(),
        maximize=True,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        evals_result=evals_result,
        verbose_eval=10,
    )
    train_seconds = time.time() - t0

    curve = [float(v) for v in evals_result["val"]["macro_f1_fixed5"]]
    rounds_run = len(curve)
    best_iter = int(bst.best_iteration)
    # XGBoost formats the logged custom metric to 5 decimals in eval_set before the
    # EarlyStopping callback consumes it; the custom metric itself is full-precision
    # read_metric. Selection therefore uses the logged (rounded) validation score;
    # final reported metrics are full-precision read_metric from the reloaded model.
    best_score_attr = float(bst.best_score)
    best_val_logged = float(curve[best_iter])
    first_best = max(range(rounds_run), key=lambda i: (curve[i], -i))
    if first_best != best_iter:
        raise RuntimeError(f"seed {seed}: best_iteration {best_iter} != earliest argmax {first_best}")
    if abs(best_val_logged - best_score_attr) > 1e-5:
        raise RuntimeError(f"seed {seed}: best_score attr {best_score_attr} != curve[{best_iter}] {best_val_logged}")
    if rounds_run - 1 - best_iter == EARLY_STOPPING_ROUNDS:
        stop_reason = "early_stop"
    elif rounds_run >= MAX_ROUNDS:
        stop_reason = "max_rounds"
    else:
        stop_reason = "unknown"

    # Freeze best iteration on validation, then save only the best trees.
    best = bst[: best_iter + 1]
    best.set_attr(best_iteration=str(best_iter), best_score=repr(best_val_logged))
    if best.num_boosted_rounds() != best_iter + 1:
        raise RuntimeError(f"seed {seed}: sliced booster has {best.num_boosted_rounds()} rounds, expected {best_iter + 1}")
    model_path = MODELS_DIR / f"xgb_seed{seed}.json"
    best.save_model(str(model_path))
    model_sha = sha(model_path)
    model_bytes = model_path.stat().st_size

    # Reload the exact saved artifact; all reported metrics come from the reloaded model.
    loaded = xgb.Booster()
    loaded.load_model(str(model_path))
    if loaded.num_boosted_rounds() != best_iter + 1:
        raise RuntimeError(f"seed {seed}: reloaded booster has {loaded.num_boosted_rounds()} rounds")
    if list(loaded.feature_names) != list(fcols):
        raise RuntimeError(f"seed {seed}: reloaded feature_names mismatch")
    print(f"seed {seed}: best_iteration={best_iter} rounds_run={rounds_run} stop={stop_reason} logged_val_macro_f1_fixed5={best_val_logged:.6f}", flush=True)

    # Selection is fixed; score train diagnostic, validation, then test once.
    p_train = predict_probs(loaded, dtrain, "train")
    train_diag = read_metric(y["train"], p_train)
    del p_train
    p_val = predict_probs(loaded, dval, "val")
    m_val = read_metric(y["val"], p_val)
    del p_val
    best_val = float(m_val["macro_f1_fixed5"])
    if abs(best_val - best_val_logged) > 1e-5:
        raise RuntimeError(f"seed {seed}: reloaded full-precision val macro_f1_fixed5 {best_val} != logged selected {best_val_logged}")
    p_test = predict_probs(loaded, dtest, "test")
    m_test = read_metric(y["test"], p_test)
    del p_test

    # Early-stopping curve, mirroring the callback's strict-improvement rule.
    early_rows = []
    best_so_far = -math.inf
    best_i = -1
    rounds_since = 0
    for i, score in enumerate(curve):
        improved = score > best_so_far
        if improved:
            best_so_far, best_i, rounds_since = score, i, 0
        else:
            rounds_since += 1
        early_rows.append(
            {
                "seed": seed,
                "iteration_1based": i + 1,
                "tree_index_0based": i,
                "val_macro_f1_fixed5": score,
                "best_val_so_far": best_so_far,
                "best_iteration_0based_so_far": best_i,
                "rounds_since_best": rounds_since,
                "improved": int(improved),
            }
        )
    if best_i != best_iter or abs(best_so_far - best_val_logged) > 1e-12:
        raise RuntimeError(f"seed {seed}: early-stopping log best ({best_i}, {best_so_far}) != XGBoost best ({best_iter}, {best_val_logged})")

    seed_seconds = time.time() - seed_t0
    record = {
        "seed": seed,
        "best_iteration": best_iter,
        "rounds_run": rounds_run,
        "stop_reason": stop_reason,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "max_rounds": MAX_ROUNDS,
        "best_val_macro_f1_fixed5": best_val,
        "selection_score_logged_rounded": best_val_logged,
        "best_score_attr_rounded": best_score_attr,
        "val_macro_f1_fixed5_recomputed": best_val,
        "model_trees": int(loaded.num_boosted_rounds()),
        "model": {"path": rel(model_path), "sha256": model_sha, "bytes": int(model_bytes)},
        "train_seconds": round(float(train_seconds), 3),
        "seed_seconds": round(float(seed_seconds), 3),
        "params": params,
        "train_diagnostic": {
            "n": int(train_diag["n"]),
            "accuracy": float(train_diag["accuracy"]),
            "macro_f1_fixed5": float(train_diag["macro_f1_fixed5"]),
            "note": "post-hoc diagnostic at the selected best iteration; not used for selection",
        },
        "val": m_val,
        "test": m_test,
    }
    print(
        f"seed {seed}: reloaded test accuracy={m_test['accuracy']:.6f} macro_f1_fixed5={m_test['macro_f1_fixed5']:.6f} "
        f"BF_recall={m_test['per_class']['BruteForce']['recall']} DoS_recall={m_test['per_class']['DoS/DDoS']['recall']} "
        f"Web_recall={m_test['per_class']['WebAttack']['recall']} seeds_seconds={seed_seconds:.1f}",
        flush=True,
    )
    return record, early_rows


# ---------------------------------------------------------------------------
# Aggregation and XGBoost outputs
# ---------------------------------------------------------------------------
EARLY_FIELDS = [
    "seed",
    "iteration_1based",
    "tree_index_0based",
    "val_macro_f1_fixed5",
    "best_val_so_far",
    "best_iteration_0based_so_far",
    "rounds_since_best",
    "improved",
]


def aggregate_all(per_seed: dict) -> dict:
    agg = {}
    for split in ("val", "test"):
        a = {}
        for key in SCALAR_KEYS:
            a[key] = aggregate_values([per_seed[str(s)][split][key] for s in SEEDS], SEEDS)
        a["per_class"] = {}
        for cls in CLASSES:
            a["per_class"][cls] = {}
            for k in ("precision", "recall", "f1"):
                a["per_class"][cls][k] = aggregate_values(
                    [per_seed[str(s)][split]["per_class"][cls][k] for s in SEEDS], SEEDS
                )
            a["per_class"][cls]["support"] = int(per_seed[str(SEEDS[0])][split]["per_class"][cls]["support"])
        a["n"] = int(per_seed[str(SEEDS[0])][split]["n"])
        agg[split] = a
    return agg


def build_metrics_doc(state: dict, protocol_sha: str, started_at: str, facts: dict, finished_at: str) -> dict:
    per_seed = state["per_seed"]
    agg = aggregate_all(per_seed)
    selection = {
        "best_iteration": aggregate_values([per_seed[str(s)]["best_iteration"] for s in SEEDS], SEEDS),
        "rounds_run": aggregate_values([per_seed[str(s)]["rounds_run"] for s in SEEDS], SEEDS),
        "best_val_macro_f1_fixed5": aggregate_values([per_seed[str(s)]["best_val_macro_f1_fixed5"] for s in SEEDS], SEEDS),
        "train_seconds": aggregate_values([per_seed[str(s)]["train_seconds"] for s in SEEDS], SEEDS),
        "seed_seconds": aggregate_values([per_seed[str(s)]["seed_seconds"] for s in SEEDS], SEEDS),
        "stop_reasons": {str(s): per_seed[str(s)]["stop_reason"] for s in SEEDS},
        "indexing": "best_iteration is 0-based; model JSON holds best_iteration+1 trees",
    }
    return {
        "run_id": RUN_ID,
        "p0_item": "P0-4",
        "model": "XGBoost",
        "created_at": started_at,
        "finished_at": finished_at,
        "protocol_sha256": protocol_sha,
        "seeds": SEEDS,
        "classes": CLASSES,
        "features": {
            "total": N_FEATURES,
            "flow_76": facts["flow_cols"],
            "temporal_23": facts["temporal_cols"],
            "note": "consumed exactly as stored in graphs.pt; no preprocessing refit",
        },
        "split": {
            "windows": facts["windows"],
            "flows": facts["flows"],
            "class_support": facts["supports"],
        },
        "selection": {
            **selection,
            "split": "val",
            "metric": "macro_f1_fixed5",
            "direction": "maximize",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "max_rounds": MAX_ROUNDS,
            "test_policy": "test never passed to xgb.train; evaluated once per seed after best iteration fixed and saved model reloaded",
        },
        "per_seed": per_seed,
        "aggregate": {
            "std_definition": "sample standard deviation across the 3 seeds (ddof=1)",
            "worst_definition": "minimum across seeds; all reported metrics are higher-is-better",
            "val": agg["val"],
            "test": agg["test"],
        },
        "test_status": TEST_STATUS,
        "caveats": [
            "Test set was already observed; test metrics are exploratory/regression, not independent validation.",
            "BruteForce validation windows are all FTP; test windows are all SSH (cross-service shift).",
            "Per-flow tabular model: no graph edges; same 99 feature vectors as temporal GAT input view.",
            "Unweighted objective, no threshold tuning; model selected on validation macro_f1_fixed5 only.",
        ],
    }


def write_per_class_metrics(metrics_doc: dict, path) -> None:
    rows = []
    for seed in SEEDS:
        rec = metrics_doc["per_seed"][str(seed)]
        for split in ("val", "test"):
            m = rec[split]
            for cls in CLASSES:
                pc = m["per_class"][cls]
                rows.append(
                    {
                        "model": "XGBoost",
                        "seed": seed,
                        "split": split,
                        "class": cls,
                        "n": m["n"],
                        "support": pc["support"],
                        "precision": pc["precision"],
                        "recall": pc["recall"],
                        "f1": pc["f1"],
                        "accuracy": m["accuracy"],
                        "macro_f1_fixed5": m["macro_f1_fixed5"],
                        "macro_f1_present": m["macro_f1_present"],
                        "macro_recall_present": m["macro_recall_present"],
                        "worst_class_recall": m["worst_class_recall"],
                        "missing_true_classes": ";".join(m["missing_true_classes"]),
                        "test_status": TEST_STATUS,
                    }
                )
    fields = [
        "model", "seed", "split", "class", "n", "support", "precision", "recall", "f1",
        "accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present",
        "worst_class_recall", "missing_true_classes", "test_status",
    ]
    write_csv(path, rows, fields)


def per_seed_comparison_fields() -> list[str]:
    fields = [
        "model", "row_type", "seed", "n_seeds", "best_iteration", "rounds_run", "stop_reason",
        "train_seconds", "seed_seconds", "best_val_macro_f1_fixed5",
        "val_accuracy", "val_macro_f1_fixed5", "val_macro_f1_present", "val_macro_recall_present", "val_worst_class_recall",
        "test_accuracy", "test_macro_f1_fixed5", "test_macro_f1_present", "test_macro_recall_present", "test_worst_class_recall",
        "val_missing_true_classes", "test_missing_true_classes",
    ]
    for split in ("val", "test"):
        for cls in CLASSES:
            slug = SLUG[cls]
            for k in ("support", "precision", "recall", "f1"):
                fields.append(f"{split}_{slug}_{k}")
    return fields


def write_per_seed_comparison(metrics_doc: dict, path) -> None:
    rows = []
    for seed in SEEDS:
        rec = metrics_doc["per_seed"][str(seed)]
        row = {
            "model": "XGBoost",
            "row_type": "seed",
            "seed": seed,
            "n_seeds": len(SEEDS),
            "best_iteration": rec["best_iteration"],
            "rounds_run": rec["rounds_run"],
            "stop_reason": rec["stop_reason"],
            "train_seconds": rec["train_seconds"],
            "seed_seconds": rec["seed_seconds"],
            "best_val_macro_f1_fixed5": rec["best_val_macro_f1_fixed5"],
            "val_missing_true_classes": ";".join(rec["val"]["missing_true_classes"]),
            "test_missing_true_classes": ";".join(rec["test"]["missing_true_classes"]),
        }
        for split in ("val", "test"):
            for k in SCALAR_KEYS:
                row[f"{split}_{k}"] = rec[split][k]
            for cls in CLASSES:
                slug = SLUG[cls]
                for k in ("support", "precision", "recall", "f1"):
                    row[f"{split}_{slug}_{k}"] = rec[split]["per_class"][cls][k]
        rows.append(row)

    sel = metrics_doc["selection"]
    agg = metrics_doc["aggregate"]
    for stat in ("mean", "std_ddof1", "worst"):
        row = {
            "model": "XGBoost",
            "row_type": stat,
            "seed": stat,
            "n_seeds": len(SEEDS),
            "stop_reason": "",
            "best_iteration": sel["best_iteration"][stat],
            "rounds_run": sel["rounds_run"][stat],
            "train_seconds": sel["train_seconds"][stat],
            "seed_seconds": sel["seed_seconds"][stat],
            "best_val_macro_f1_fixed5": sel["best_val_macro_f1_fixed5"][stat],
            "val_missing_true_classes": "",
            "test_missing_true_classes": "",
        }
        for split in ("val", "test"):
            for k in SCALAR_KEYS:
                row[f"{split}_{k}"] = agg[split][k][stat]
            for cls in CLASSES:
                slug = SLUG[cls]
                row[f"{split}_{slug}_support"] = agg[split]["per_class"][cls]["support"]
                for k in ("precision", "recall", "f1"):
                    v = agg[split]["per_class"][cls][k]
                    row[f"{split}_{slug}_{k}"] = v[stat] if v is not None else ""
        rows.append(row)
    write_csv(path, rows, per_seed_comparison_fields())


def write_aggregate_metrics(metrics_doc: dict, path) -> None:
    rows = []
    for split in ("val", "test"):
        a = metrics_doc["aggregate"][split]
        for key in SCALAR_KEYS:
            v = a[key]
            rows.append(
                {
                    "model": "XGBoost",
                    "split": split,
                    "metric": key,
                    "support": a["n"],
                    "mean": v["mean"],
                    "std_ddof1": v["std_ddof1"],
                    "worst": v["worst"],
                    "worst_seed": v["worst_seed"],
                    "n_seeds": v["n_seeds"],
                }
            )
        for cls in CLASSES:
            for k in ("precision", "recall", "f1"):
                v = a["per_class"][cls][k]
                rows.append(
                    {
                        "model": "XGBoost",
                        "split": split,
                        "metric": f"per_class.{cls}.{k}",
                        "support": a["per_class"][cls]["support"],
                        "mean": v["mean"],
                        "std_ddof1": v["std_ddof1"],
                        "worst": v["worst"],
                        "worst_seed": v["worst_seed"],
                        "n_seeds": v["n_seeds"],
                    }
                )
    write_csv(
        path,
        rows,
        ["model", "split", "metric", "support", "mean", "std_ddof1", "worst", "worst_seed", "n_seeds"],
    )


def write_confusions(metrics_doc: dict) -> None:
    for seed in SEEDS:
        for split in ("val", "test"):
            conf = metrics_doc["per_seed"][str(seed)][split]["confusion"]
            rows = []
            for i, cls in enumerate(CLASSES):
                row = {"true\\pred": cls}
                for j, pred_cls in enumerate(CLASSES):
                    row[pred_cls] = int(conf[i][j])
                row["row_support"] = int(sum(conf[i]))
                rows.append(row)
            write_csv(
                CONFUSION_DIR / f"confusion_{split}_seed{seed}.csv",
                rows,
                ["true\\pred"] + CLASSES + ["row_support"],
            )


# ---------------------------------------------------------------------------
# Core comparison (assemble existing baseline numbers; no GAT rerun)
# ---------------------------------------------------------------------------
def load_comparison_records(metrics_doc: dict):
    holdout = json.loads((DATA_DIR / "activity_holdout_metrics.json").read_text(encoding="utf-8"))
    replay = json.loads((REPAIR_RUN / "baseline_replay.json").read_text(encoding="utf-8"))
    e2 = json.loads((REPAIR_RUN / "E2-baseline" / "metrics.json").read_text(encoding="utf-8"))
    assert holdout["classes"] == CLASSES
    assert [int(s) for s in holdout["seeds"]] == SEEDS
    cross = {}
    records = []
    baseline_meta = {
        "static": {
            "model": "Static GAT",
            "family": "Graph attention network (HeteroGAT)",
            "feature_set": "76 standardized flow features (static graph; no temporal features)",
            "n_features": 76,
            "selection_rule": "best epoch by val macro_f1_fixed5; early stopping patience=6; max 61 epochs; fixed graph order",
            "selection_unit": "epoch",
            "caveat": "Static GAT collapses DoS/DDoS and BruteForce test recall to 0.0 despite ~0.52 accuracy; test already observed.",
            "source": "results/activity_repair/20261229_2325/baseline_replay.json (full val/test canonical metrics) + results/activity_clock/activity/activity_holdout_metrics.json (best_epoch/best_val; exact cross-check)",
        },
        "temporal": {
            "model": "Temporal GAT",
            "family": "Graph attention network (HeteroGAT)",
            "feature_set": "76 standardized flow + 23 standardized temporal = 99 features",
            "n_features": 99,
            "selection_rule": "best epoch by val macro_f1_fixed5; early stopping patience=6; max 61 epochs; fixed graph order",
            "selection_unit": "epoch",
            "caveat": "Temporal GAT test metrics vary strongly across seeds (seed 3407 near-collapse on DoS); BruteForce test recall is near zero; test already observed.",
            "source": "results/activity_repair/20261229_2325/baseline_replay.json + activity_holdout_metrics.json + E2-baseline/metrics.json (all exact cross-checks)",
        },
    }
    for variant in ("static", "temporal"):
        meta = baseline_meta[variant]
        hv = {int(r["seed"]): r for r in holdout["variants"][variant]}
        cross[variant] = {}
        for seed in SEEDS:
            h = hv[seed]
            rr = replay["variants"][variant][str(seed)]
            test, val = rr["test"], rr["val"]
            checks = {
                "holdout_test_accuracy_exact": abs(float(test["accuracy"]) - float(h["accuracy"])) < 1e-12,
                "holdout_test_macro_f1_fixed5_exact": abs(float(test["macro_f1_fixed5"]) - float(h["macro_f1_fixed5"])) < 1e-12,
                "holdout_test_per_class_exact": all(
                    abs(float(test["per_class"][c][k]) - float(h["per_class"][c][k])) < 1e-12
                    for c in CLASSES for k in ("precision", "recall", "f1")
                ),
                "holdout_test_confusion_exact": test["confusion"] == h["confusion"],
                "holdout_best_val_matches_replay_val_macro_f1_fixed5": abs(float(val["macro_f1_fixed5"]) - float(h["best_val_macro_f1"])) < 1e-12,
                "holdout_test_support_from_confusion": [sum(r) for r in h["confusion"]] == [test["support"][c] for c in CLASSES],
            }
            if variant == "temporal":
                e2s = e2["seeds"][str(seed)]
                e2t, e2v = e2s["metrics"]["test"], e2s["metrics"]["val"]
                checks["e2_test_canonical_exact"] = all(
                    e2t[k] == test[k] for k in ("accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall", "per_class", "support", "confusion")
                )
                checks["e2_val_canonical_exact"] = all(
                    e2v[k] == val[k] for k in ("accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall", "per_class", "support", "confusion")
                )
                checks["e2_best_epoch_matches_holdout"] = int(e2s["best_epoch"]) == int(h["best_epoch"])
            if not all(checks.values()):
                raise ValueError(f"baseline cross-check failed for {variant} seed {seed}: {checks}")
            cross[variant][str(seed)] = checks
            records.append(
                {
                    **meta,
                    "seed": seed,
                    "selected_iteration_or_epoch": int(h["best_epoch"]),
                    "best_val_macro_f1_fixed5": float(h["best_val_macro_f1"]),
                    "val": val,
                    "test": test,
                    "baseline_source": "results/activity_clock/activity/activity_holdout_metrics.json",
                }
            )
    for seed in SEEDS:
        rec = metrics_doc["per_seed"][str(seed)]
        records.append(
            {
                "model": "XGBoost",
                "family": "Gradient boosted trees (XGBoost 3.1.1)",
                "feature_set": "76 standardized flow + 23 standardized temporal = 99 features",
                "n_features": 99,
                "selection_rule": "best iteration by val macro_f1_fixed5; early_stopping_rounds=20; max 500 rounds; fixed row order",
                "selection_unit": "boosting_iteration",
                "caveat": "Per-flow tabular model (no graph edges). BruteForce validation windows are all FTP while test windows are all SSH; BF test recall measures cross-service shift. Test already observed.",
                "source": f"results/p0_4_xgb/{RUN_ID}/metrics.json + models/xgb_seed{seed}.json",
                "baseline_source": "",
                "seed": seed,
                "selected_iteration_or_epoch": int(rec["best_iteration"]),
                "best_val_macro_f1_fixed5": float(rec["best_val_macro_f1_fixed5"]),
                "val": rec["val"],
                "test": rec["test"],
            }
        )
    return records, cross


def model_aggregates(records, split: str) -> dict:
    out = {}
    for key in SCALAR_KEYS:
        out[key] = aggregate_values([r[split][key] for r in records], SEEDS)
    out["per_class"] = {}
    for cls in CLASSES:
        out["per_class"][cls] = {}
        for k in ("precision", "recall", "f1"):
            out["per_class"][cls][k] = aggregate_values([r[split]["per_class"][cls][k] for r in records], SEEDS)
        out["per_class"][cls]["support"] = int(records[0][split]["per_class"][cls]["support"])
        assert all(int(r[split]["per_class"][cls]["support"]) == out["per_class"][cls]["support"] for r in records)
    out["n"] = int(records[0][split]["n"])
    assert all(int(r[split]["n"]) == out["n"] for r in records)
    return out


def build_core_wide(records, meta: dict) -> dict:
    assert [int(r["seed"]) for r in records] == SEEDS, [r["seed"] for r in records]
    t = model_aggregates(records, "test")
    v = model_aggregates(records, "val")
    row = {**meta}
    row["n_seeds"] = len(records)
    row["seeds"] = ";".join(str(s) for s in SEEDS)
    row["val_n"] = v["n"]
    row["test_n"] = t["n"]
    for key in SCALAR_KEYS:
        a = t[key]
        row[f"test_{key}_mean"] = a["mean"]
        row[f"test_{key}_std_ddof1"] = a["std_ddof1"]
        row[f"test_{key}_worst"] = a["worst"]
        row[f"test_{key}_worst_seed"] = a["worst_seed"]
        row[f"test_{key}_mean_pm_std"] = fmt_pm(a["mean"], a["std_ddof1"])
    for key in ("accuracy", "macro_f1_fixed5", "worst_class_recall"):
        a = v[key]
        row[f"val_{key}_mean"] = a["mean"]
        row[f"val_{key}_std_ddof1"] = a["std_ddof1"]
        row[f"val_{key}_worst"] = a["worst"]
        row[f"val_{key}_worst_seed"] = a["worst_seed"]
        row[f"val_{key}_mean_pm_std"] = fmt_pm(a["mean"], a["std_ddof1"])
    for cls in CLASSES:
        slug = SLUG[cls]
        row[f"test_{slug}_support"] = t["per_class"][cls]["support"]
        for k in ("recall", "f1"):
            a = t["per_class"][cls][k]
            row[f"test_{slug}_{k}_mean"] = a["mean"]
            row[f"test_{slug}_{k}_std_ddof1"] = a["std_ddof1"]
            row[f"test_{slug}_{k}_worst"] = a["worst"]
            row[f"test_{slug}_{k}_worst_seed"] = a["worst_seed"]
            row[f"test_{slug}_{k}_mean_pm_std"] = fmt_pm(a["mean"], a["std_ddof1"])
        a = t["per_class"][cls]["precision"]
        row[f"test_{slug}_precision_mean_pm_std"] = fmt_pm(a["mean"], a["std_ddof1"])
    return row


def write_core_comparison(metrics_doc: dict, state: dict):
    records, cross = load_comparison_records(metrics_doc)
    groups = {name: [r for r in records if r["model"] == name] for name in CORE_ORDER}
    for name in CORE_ORDER:
        assert [int(r["seed"]) for r in groups[name]] == SEEDS, name

    # --- wide core table: one row per model, mean±std/worst across seeds ---
    base_meta = {
        "selection_split": "val",
        "selection_metric": "macro_f1_fixed5",
        "test_status": TEST_STATUS,
    }
    wide_rows = []
    for name in CORE_ORDER:
        r0 = groups[name][0]
        meta = {
            "model": name,
            "family": r0["family"],
            "feature_set": r0["feature_set"],
            "n_features": r0["n_features"],
            "selection_split": "val",
            "selection_metric": "macro_f1_fixed5",
            "selection_rule": r0["selection_rule"],
            "selection_unit": r0["selection_unit"],
            "test_status": TEST_STATUS,
            "caveat": r0["caveat"],
            "source": r0["source"],
        }
        wide_rows.append(build_core_wide(groups[name], meta))
    write_csv(RUN_DIR / "core_comparison.csv", wide_rows, list(wide_rows[0].keys()))

    # --- per-seed, per-split detail ---
    per_seed_rows = []
    for name in CORE_ORDER:
        for r in groups[name]:
            for split in ("val", "test"):
                m = r[split]
                row = {
                    "model": name,
                    "family": r["family"],
                    "feature_set": r["feature_set"],
                    "n_features": r["n_features"],
                    "seed": r["seed"],
                    "split": split,
                    "n": m["n"],
                    "accuracy": m["accuracy"],
                    "macro_f1_fixed5": m["macro_f1_fixed5"],
                    "macro_f1_present": m["macro_f1_present"],
                    "macro_recall_present": m["macro_recall_present"],
                    "worst_class_recall": m["worst_class_recall"],
                    "missing_true_classes": ";".join(m["missing_true_classes"]),
                    "selected_iteration_or_epoch": r["selected_iteration_or_epoch"],
                    "selection_unit": r["selection_unit"],
                    "best_val_macro_f1_fixed5": r["best_val_macro_f1_fixed5"],
                    "selection_rule": r["selection_rule"],
                    "source": r["source"],
                    "note": "validation used only for model selection" if split == "val" else TEST_STATUS,
                }
                for cls in CLASSES:
                    slug = SLUG[cls]
                    for k in ("support", "precision", "recall", "f1"):
                        row[f"{slug}_{k}"] = m["per_class"][cls][k]
                per_seed_rows.append(row)
    per_seed_fields = [
        "model", "family", "feature_set", "n_features", "seed", "split", "n", "accuracy",
        "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall",
        "missing_true_classes", "selected_iteration_or_epoch", "selection_unit",
        "best_val_macro_f1_fixed5", "selection_rule", "source", "note",
    ]
    for cls in CLASSES:
        slug = SLUG[cls]
        for k in ("support", "precision", "recall", "f1"):
            per_seed_fields.append(f"{slug}_{k}")
    write_csv(RUN_DIR / "core_comparison_per_seed.csv", per_seed_rows, per_seed_fields)

    # --- per-class long table with per-seed values and model aggregate context ---
    per_class_rows = []
    for name in CORE_ORDER:
        recs = groups[name]
        aggs = {split: model_aggregates(recs, split) for split in ("val", "test")}
        for r in recs:
            for split in ("val", "test"):
                a = aggs[split]["per_class"]
                for cls in CLASSES:
                    pc = r[split]["per_class"][cls]
                    row = {
                        "model": name,
                        "feature_set": r["feature_set"],
                        "source": r["source"],
                        "split": split,
                        "class": cls,
                        "seed": r["seed"],
                        "support": pc["support"],
                        "precision": pc["precision"],
                        "recall": pc["recall"],
                        "f1": pc["f1"],
                        "precision_mean_pm_std": fmt_pm(a[cls]["precision"]["mean"], a[cls]["precision"]["std_ddof1"]),
                        "recall_mean_pm_std": fmt_pm(a[cls]["recall"]["mean"], a[cls]["recall"]["std_ddof1"]),
                        "f1_mean_pm_std": fmt_pm(a[cls]["f1"]["mean"], a[cls]["f1"]["std_ddof1"]),
                        "precision_worst": a[cls]["precision"]["worst"],
                        "precision_worst_seed": a[cls]["precision"]["worst_seed"],
                        "recall_worst": a[cls]["recall"]["worst"],
                        "recall_worst_seed": a[cls]["recall"]["worst_seed"],
                        "f1_worst": a[cls]["f1"]["worst"],
                        "f1_worst_seed": a[cls]["f1"]["worst_seed"],
                    }
                    per_class_rows.append(row)
    write_csv(
        RUN_DIR / "core_comparison_per_class.csv",
        per_class_rows,
        [
            "model", "feature_set", "source", "split", "class", "seed", "support", "precision", "recall", "f1",
            "precision_mean_pm_std", "recall_mean_pm_std", "f1_mean_pm_std",
            "precision_worst", "precision_worst_seed", "recall_worst", "recall_worst_seed", "f1_worst", "f1_worst_seed",
        ],
    )

    # --- provenance and cross-checks ---
    prov = {
        "created_at": now_iso(),
        "test_status": TEST_STATUS,
        "aggregation": {
            "mean": "arithmetic mean across seeds 42, 2027, 3407",
            "std": "sample standard deviation across seeds (ddof=1)",
            "worst": "minimum across seeds; all reported metrics are higher-is-better",
            "worst_seed": "seed attaining the minimum",
        },
        "sources": {
            "activity_holdout_metrics": file_info(DATA_DIR / "activity_holdout_metrics.json"),
            "activity_holdout_runs": file_info(DATA_DIR / "activity_holdout_runs.csv"),
            "baseline_replay": file_info(REPAIR_RUN / "baseline_replay.json"),
            "e2_baseline_metrics": file_info(REPAIR_RUN / "E2-baseline" / "metrics.json"),
            "xgb_metrics": file_info(RUN_DIR / "metrics.json"),
        },
        "baseline_policy": "assembled only from existing corrected-activity outputs; GAT was not rerun",
        "baseline_selection": {
            "static": "best epoch by val macro_f1_fixed5 (from activity_holdout_metrics.json)",
            "temporal": "best epoch by val macro_f1_fixed5 (from activity_holdout_metrics.json / E2-baseline metrics.json)",
            "xgb": "best iteration by val macro_f1_fixed5 (this run; early stopping on validation only)",
        },
        "cross_checks": cross,
        "notes": [
            "All cross_checks are exact comparisons (tolerance 1e-12 for floats, exact for confusion/support) and all passed; otherwise the script raises.",
            "Static GAT per-class support is derived from the logged 5x5 confusion row sums in activity_holdout_metrics.json and matches baseline_replay support.",
            "Temporal GAT replay metrics exactly equal both activity_holdout_metrics.json and E2-baseline/metrics.json.",
            "XGBoost test rows come from this run (models reloaded from JSON; test evaluated once after best iteration fixed).",
        ],
    }
    save_json(RUN_DIR / "core_comparison_provenance.json", prov)
    return wide_rows, groups


# ---------------------------------------------------------------------------
# Markdown reports
# ---------------------------------------------------------------------------
def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def model_test_summary(groups) -> list[str]:
    lines = []
    for name in CORE_ORDER:
        recs = groups[name]
        acc = [r["test"]["accuracy"] for r in recs]
        f1 = [r["test"]["macro_f1_fixed5"] for r in recs]
        a = aggregate_values(acc, SEEDS)
        f = aggregate_values(f1, SEEDS)
        bf = aggregate_values([r["test"]["per_class"]["BruteForce"]["recall"] for r in recs], SEEDS)
        dos = aggregate_values([r["test"]["per_class"]["DoS/DDoS"]["recall"] for r in recs], SEEDS)
        web = aggregate_values([r["test"]["per_class"]["WebAttack"]["recall"] for r in recs], SEEDS)
        lines.append(
            f"{name}: accuracy {fmt_pm(a['mean'], a['std_ddof1'])} (worst {a['worst']:.4f} @ seed {a['worst_seed']}); "
            f"macro-F1 fixed5 {fmt_pm(f['mean'], f['std_ddof1'])} (worst {f['worst']:.4f} @ seed {f['worst_seed']}); "
            f"BF recall {fmt_pm(bf['mean'], bf['std_ddof1'])}; DoS recall {fmt_pm(dos['mean'], dos['std_ddof1'])}; "
            f"Web recall {fmt_pm(web['mean'], web['std_ddof1'])}"
        )
    return lines


def write_reports(metrics_doc: dict, wide_rows: list[dict], groups: dict) -> None:
    # ---- core_comparison.md ----
    core_lines = [
        "# P0-4 core comparison — corrected CICIDS2017 five-class activity holdout (test split)",
        "",
        f"Run: `results/p0_4_xgb/{RUN_ID}/`  ",
        f"Protocol (pre-registered before training): `protocol.json` — SHA-256 `{metrics_doc['protocol_sha256']}`",
        "",
        f"> **Test status:** {TEST_STATUS}. All test numbers below are exploratory/regression, not independent held-out estimates.",
        "",
        "## Test support",
        "",
        "| Class | Normal | Scan | DoS/DDoS | BruteForce | WebAttack | Total |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Support | {EXPECTED_SUPPORTS['test']['Normal']} | {EXPECTED_SUPPORTS['test']['Scan']} | {EXPECTED_SUPPORTS['test']['DoS/DDoS']} | {EXPECTED_SUPPORTS['test']['BruteForce']} | {EXPECTED_SUPPORTS['test']['WebAttack']} | 280401 |",
        "",
        "## Selection protocol (validation only)",
        "",
        "- XGBoost: best boosting iteration on validation `macro_f1_fixed5` (maximize; custom metric = canonical `read_metric`; early stopping 20 rounds; max 500 rounds; fixed row order). Test was never passed to `xgb.train`; each seed's test set was scored once after the best-iteration model JSON was saved and reloaded.",
        "- Static GAT: best epoch on validation `macro_f1_fixed5` (existing corrected-activity baseline; not rerun).",
        "- Temporal GAT: best epoch on validation `macro_f1_fixed5` (existing corrected-activity baseline; not rerun).",
        "- No test-based tuning, threshold tuning, class weighting, or epoch/iteration re-selection was used.",
        "",
        "## Core test table (mean±std across seeds 42/2027/3407; worst seed in parentheses)",
        "",
    ]

    def stat_cell(row, key, kind="mean_pm_std") -> str:
        if kind == "mean_pm_std":
            return row[f"test_{key}_mean_pm_std"]
        if kind == "worst":
            return f"{row[f'test_{key}_worst']:.4f} (seed {row[f'test_{key}_worst_seed']})"
        raise ValueError(kind)

    rows = []
    for row in wide_rows:
        bf_r = row["test_BruteForce_recall_mean_pm_std"]
        dos_r = row["test_DoS_DDoS_recall_mean_pm_std"]
        web_r = row["test_WebAttack_recall_mean_pm_std"]
        rows.append(
            [
                row["model"],
                row["n_features"],
                f"{row['test_accuracy_mean_pm_std']} ({row['test_accuracy_worst']:.4f} @ {row['test_accuracy_worst_seed']})",
                f"{row['test_macro_f1_fixed5_mean_pm_std']} ({row['test_macro_f1_fixed5_worst']:.4f} @ {row['test_macro_f1_fixed5_worst_seed']})",
                f"{row['test_macro_f1_present_mean_pm_std']} ({row['test_macro_f1_present_worst']:.4f} @ {row['test_macro_f1_present_worst_seed']})",
                f"{row['test_worst_class_recall_mean_pm_std']} ({row['test_worst_class_recall_worst']:.4f} @ {row['test_worst_class_recall_worst_seed']})",
                bf_r,
                dos_r,
                web_r,
            ]
        )
    core_lines.append(
        md_table(
            ["Model", "Features", "Test accuracy mean±std (worst)", "Macro-F1 fixed5 mean±std (worst)", "Macro-F1 present mean±std (worst)", "Worst-class recall mean±std (worst)", "BF recall", "DoS recall", "Web recall"],
            rows,
        )
    )
    core_lines += ["", "## Per-class test recall / F1 (mean±std; worst in parentheses)", ""]
    pc_rows = []
    for row in wide_rows:
        for cls in CLASSES:
            slug = SLUG[cls]
            pc_rows.append(
                [
                    row["model"],
                    cls,
                    row[f"test_{slug}_support"],
                    f"{row[f'test_{slug}_recall_mean_pm_std']} ({row[f'test_{slug}_recall_worst']:.4f} @ {row[f'test_{slug}_recall_worst_seed']})",
                    f"{row[f'test_{slug}_f1_mean_pm_std']} ({row[f'test_{slug}_f1_worst']:.4f} @ {row[f'test_{slug}_f1_worst_seed']})",
                    row[f"test_{slug}_precision_mean_pm_std"],
                ]
            )
    core_lines.append(md_table(["Model", "Class", "Support", "Recall mean±std (worst)", "F1 mean±std (worst)", "Precision mean±std"], pc_rows))
    core_lines += ["", "## Per-seed test detail", ""]
    ps_rows = []
    for name in CORE_ORDER:
        for r in groups[name]:
            m = r["test"]
            ps_rows.append(
                [
                    name,
                    r["seed"],
                    f"{m['accuracy']:.4f}",
                    f"{m['macro_f1_fixed5']:.4f}",
                    f"{m['macro_f1_present']:.4f}",
                    f"{m['worst_class_recall']:.4f}",
                    f"{m['per_class']['Normal']['recall']:.4f}",
                    f"{m['per_class']['Scan']['recall']:.4f}",
                    f"{m['per_class']['DoS/DDoS']['recall']:.4f}",
                    f"{m['per_class']['BruteForce']['recall']:.4f}",
                    f"{m['per_class']['WebAttack']['recall']:.4f}",
                    f"iter {r['selected_iteration_or_epoch']}" if r["selection_unit"] == "boosting_iteration" else f"epoch {r['selected_iteration_or_epoch']}",
                ]
            )
    core_lines.append(
        md_table(
            ["Model", "Seed", "Accuracy", "Macro-F1 fixed5", "Macro-F1 present", "Worst recall", "Normal R", "Scan R", "DoS R", "BF R", "Web R", "Selected"],
            ps_rows,
        )
    )
    core_lines += [
        "",
        "## Caveats",
        "",
        "- The test set was already observed in prior activity-holdout experiments; this comparison is exploratory/regression, not an independent held-out estimate.",
        "- BruteForce validation windows are all FTP while test windows are all SSH: test BF recall measures cross-service distribution shift, not in-distribution BF performance.",
        "- XGBoost is a per-flow tabular model using the same 99 feature vectors; it does not use graph edges, unlike the GAT baselines.",
        "- Static/temporal GAT baseline numbers were assembled from existing corrected-activity outputs (`activity_holdout_metrics.json`, `baseline_replay.json`, `E2-baseline/metrics.json`) and were not rerun. Cross-checks are recorded in `core_comparison_provenance.json`.",
        "- Static GAT collapses DoS/DDoS and BruteForce test recall to 0.0; temporal GAT has high seed variance and near-zero BF test recall. See per-seed table.",
        "",
        "## Files",
        "",
        "- `core_comparison.csv` — one row per model with mean±std/worst/worst-seed and per-class recall/F1/support.",
        "- `core_comparison_per_seed.csv` — per-model × per-seed × per-split canonical metrics and per-class detail.",
        "- `core_comparison_per_class.csv` — per-model × per-seed × per-class precision/recall/F1 with aggregate context.",
        "- `core_comparison_provenance.json` — hashes, sources, and exact baseline cross-check results.",
        "- `metrics.json`, `per_seed_comparison.csv`, `per_class_metrics.csv`, `aggregate_metrics.csv` — XGBoost run outputs.",
        "- `models/xgb_seed{42,2027,3407}.json` — saved best-iteration models (SHA-256 in `run_manifest.json`).",
        "- `logs/early_stopping*.csv`, `logs/training_log.json`, `logs/console.log` — early-stopping and training evidence.",
    ]
    (RUN_DIR / "core_comparison.md").write_text("\n".join(core_lines) + "\n", encoding="utf-8")

    # ---- README.md ----
    lines = [
        "# P0-4 — XGBoost on corrected CICIDS2017 five-class activity holdout",
        "",
        f"Run directory: `results/p0_4_xgb/{RUN_ID}/`  ",
        f"Script: `scripts/_p0_4_xgb.py`  ",
        f"Protocol (written before training): `protocol.json` — SHA-256 `{metrics_doc['protocol_sha256']}`  ",
        f"Started: {metrics_doc['created_at']}  ",
        f"Finished: {metrics_doc['finished_at']}",
        "",
        "## Frozen split and features",
        "",
        "- 135 train / 43 val / 106 test windows; 201,720 / 222,617 / 280,401 flows.",
        "- 99 features per flow: 76 standardized `g['flow'].x` + 23 standardized `g['flow'].temporal`, consumed exactly as stored. No scaler/preprocessing refit; row order and labels preserved and verified against `rows.csv.gz` before training.",
        "- Classes (fixed order): Normal, Scan, DoS/DDoS, BruteForce, WebAttack.",
        "- Test supports: Normal 136,810; Scan 9,024; DoS/DDoS 128,027; BruteForce 5,897; WebAttack 643 (280,401 total).",
        "",
        f"> **Test status:** {TEST_STATUS}.",
        "",
        "## XGBoost protocol (pre-registered)",
        "",
        "- `multi:softprob`, 5 classes, `tree_method=hist`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=1`, `reg_lambda=1.0`, `max_bin=256`, `nthread=8`, `seed` = 42 / 2027 / 3407.",
        "- Validation selection: custom eval metric `macro_f1_fixed5` = canonical `scripts/_activity_repair_lib.read_metric` on validation probabilities, maximize. `disable_default_eval_metric=1`; only `('val', dval)` passed to `xgb.train`. Early stopping 20 rounds, max 500 rounds; earliest strict best retained. Best iteration fixed on validation; saved model contains trees `[0:best_iteration+1]`.",
        "- Precision note: XGBoost logs the custom metric to 5 decimals before its EarlyStopping callback sees it, so iteration selection/ties use the logged 5-decimal validation score; all reported val/test metrics are full-precision `read_metric` from the reloaded model (`best_val_macro_f1_fixed5` is the full-precision recomputation; the logged score is stored as `selection_score_logged_rounded`).",
        "- Test was not passed to `xgb.train`. For each seed, test was scored once after the model JSON was saved and reloaded; reported metrics come from the reloaded artifact.",
        "- No class weights, no threshold tuning, no test-based hyperparameter/iteration selection. No preprocessing refit.",
        "",
        "## XGBoost test results (per seed)",
        "",
    ]
    seed_rows = []
    for seed in SEEDS:
        rec = metrics_doc["per_seed"][str(seed)]
        m = rec["test"]
        seed_rows.append(
            [
                seed,
                rec["best_iteration"],
                rec["rounds_run"],
                rec["stop_reason"],
                f"{rec['best_val_macro_f1_fixed5']:.4f}",
                f"{m['accuracy']:.4f}",
                f"{m['macro_f1_fixed5']:.4f}",
                f"{m['macro_f1_present']:.4f}",
                f"{m['worst_class_recall']:.4f}",
                f"{m['per_class']['BruteForce']['recall']:.4f}",
                f"{m['per_class']['DoS/DDoS']['recall']:.4f}",
                f"{m['per_class']['WebAttack']['recall']:.4f}",
                f"{rec['train_seconds']:.1f}",
            ]
        )
    lines.append(
        md_table(
            ["Seed", "Best iter", "Rounds run", "Stop", "Val macro-F1", "Test acc", "Test macro-F1 fixed5", "Test macro-F1 present", "Test worst recall", "BF recall", "DoS recall", "Web recall", "Train s"],
            seed_rows,
        )
    )
    lines += ["", "## XGBoost aggregate across seeds (mean ± sample std ddof=1; worst = minimum)", ""]
    agg = metrics_doc["aggregate"]
    agg_rows = []
    for split in ("val", "test"):
        for key in SCALAR_KEYS:
            a = agg[split][key]
            agg_rows.append(
                [split, key, f"{a['mean']:.4f}", f"{a['std_ddof1']:.4f}", f"{a['worst']:.4f}", a["worst_seed"], fmt_pm(a["mean"], a["std_ddof1"])]
            )
    for cls in CLASSES:
        for k in ("precision", "recall", "f1"):
            a = agg["test"]["per_class"][cls][k]
            agg_rows.append(
                ["test", f"per_class.{cls}.{k}", f"{a['mean']:.4f}", f"{a['std_ddof1']:.4f}", f"{a['worst']:.4f}", a["worst_seed"], fmt_pm(a["mean"], a["std_ddof1"])]
            )
    lines.append(md_table(["Split", "Metric", "Mean", "Std (ddof=1)", "Worst", "Worst seed", "Mean±std"], agg_rows))
    lines += ["", "## Core comparison (test; already-observed exploratory)", ""]
    for s in model_test_summary(groups):
        lines.append(f"- {s}")
    lines += [
        "",
        "See `core_comparison.md` and `core_comparison.csv` for the full table (accuracy, macro-F1 fixed5/present, worst-class recall, per-class recall/F1/support, mean±std and worst seed).",
        "",
        "## Caveats",
        "",
        "- The test set was already observed; all test numbers are exploratory/regression, not independent validation.",
        "- BruteForce validation windows are all FTP; test windows are all SSH. BF test recall is a cross-service shift diagnostic, so low BF recall here does not by itself establish in-distribution BF failure.",
        "- XGBoost is per-flow tabular (no graph edges); static/temporal GAT baselines use the graph and were not rerun.",
        "- Static GAT test recall is 0.0 for DoS/DDoS and BruteForce; temporal GAT has high seed variance and near-zero BF test recall.",
        "",
        "## Files",
        "",
        "- `protocol.json` — pre-registered config and input hashes.",
        "- `metrics.json` — full per-seed val/test canonical `read_metric` outputs (confusion 5x5, per-class precision/recall/F1/support), aggregate mean/std/worst, selection info, params, model SHA-256.",
        "- `per_seed_comparison.csv`, `per_class_metrics.csv`, `aggregate_metrics.csv` — XGBoost tables (per-seed rows + mean/std_ddof1/worst rows).",
        "- `models/xgb_seed{42,2027,3407}.json` — best-iteration XGBoost JSON models.",
        "- `logs/early_stopping.csv`, `logs/early_stopping_seed*.csv`, `logs/training_log.json`, `logs/console.log` — early-stopping curves and training evidence.",
        "- `confusion/confusion_{val,test}_seed*.csv` — per-seed 5x5 confusion matrices with row supports.",
        "- `core_comparison.csv`, `core_comparison_per_seed.csv`, `core_comparison_per_class.csv`, `core_comparison_provenance.json`, `core_comparison.md` — baseline comparison.",
        "- `run_manifest.json` — hashes/sizes of inputs and outputs, environment, integrity checks, failure list.",
    ]
    (RUN_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Execution and manifest
# ---------------------------------------------------------------------------
def training_log_doc(state: dict, protocol_sha: str) -> dict:
    out = {
        "run_id": RUN_ID,
        "protocol_sha256": protocol_sha,
        "updated_at": now_iso(),
        "early_stopping": {
            "monitor": "val macro_f1_fixed5",
            "maximize": True,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "max_rounds": MAX_ROUNDS,
            "best_iteration": "0-based; earliest strict best retained",
            "test_policy": "test not passed to xgb.train; evaluated once after best fixed",
        },
        "seeds": {},
    }
    for seed in SEEDS:
        rec = state["per_seed"].get(str(seed))
        if rec is None:
            continue
        out["seeds"][str(seed)] = {
            "best_iteration": rec["best_iteration"],
            "rounds_run": rec["rounds_run"],
            "stop_reason": rec["stop_reason"],
            "best_val_macro_f1_fixed5": rec["best_val_macro_f1_fixed5"],
            "selection_score_logged_rounded": rec["selection_score_logged_rounded"],
            "val_macro_f1_fixed5_recomputed_from_reloaded_model": rec["val_macro_f1_fixed5_recomputed"],
            "train_seconds": rec["train_seconds"],
            "seed_seconds": rec["seed_seconds"],
            "model": rec["model"],
            "train_diagnostic": rec["train_diagnostic"],
            "val_summary": {k: rec["val"][k] for k in SCALAR_KEYS},
            "test_summary": {k: rec["test"][k] for k in SCALAR_KEYS},
        }
    return out


def execute_run(state: dict, rows, fit_scope, facts, protocol_sha, started_at) -> None:
    print(f"Run directory: {rel(RUN_DIR)}")
    print(f"Protocol SHA-256: {protocol_sha}")
    print("Loading frozen graphs (read-only) ...", flush=True)
    graphs = torch.load(DATA_DIR / "graphs.pt", map_location="cpu", weights_only=False)
    assert len(graphs) == sum(EXPECTED_WINDOWS.values()) == 284, len(graphs)
    gf = graph_facts(graphs)
    checks = validate_graphs_against_rows(graphs, rows, facts)
    print("Graph/row integrity checks passed:", json.dumps(checks, ensure_ascii=False), flush=True)
    state["integrity_checks"] = {
        "graph_windows": gf["windows"],
        "graph_flows": gf["flows"],
        "split_checks": checks,
        "labels_match_rows_per_split": True,
        "window_order_matches_rows": True,
        "no_eval_activity_holdout_import": "_eval_activity_holdout" not in sys.modules,
    }

    fcols = facts["feature_cols"]
    y = {}
    X = {}
    for split in ("train", "val", "test"):
        X[split], y[split] = build_split_arrays(graphs, split)
        print(f"  {split}: X={X[split].shape} y={y[split].shape} support={np.bincount(y[split], minlength=N_CLASSES).tolist()}", flush=True)
    # Build DMatrices from the frozen 99-feature matrix; no preprocessing.
    dtrain = xgb.DMatrix(X["train"], label=y["train"], feature_names=fcols, nthread=NTHREAD)
    dval = xgb.DMatrix(X["val"], label=y["val"], feature_names=fcols, nthread=NTHREAD)
    dtest = xgb.DMatrix(X["test"], label=y["test"], feature_names=fcols, nthread=NTHREAD)
    del X
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    state["early_rows"] = []
    for seed in SEEDS:
        rec, early_rows = train_one_seed(seed, dtrain, dval, dtest, y, fcols)
        state["per_seed"][str(seed)] = rec
        state["early_rows"].extend(early_rows)
        write_csv(LOGS_DIR / f"early_stopping_seed{seed}.csv", early_rows, EARLY_FIELDS)
        write_csv(LOGS_DIR / "early_stopping.csv", state["early_rows"], EARLY_FIELDS)
        save_json(LOGS_DIR / "training_log.json", training_log_doc(state, protocol_sha))
        print(f"seed {seed}: wrote model {rec['model']['path']} ({rec['model']['bytes']/1e6:.2f} MB, sha256 {rec['model']['sha256']})", flush=True)

    assert [str(s) for s in SEEDS] == sorted(state["per_seed"], key=lambda x: int(x)), state["per_seed"].keys()
    finished_at = now_iso()
    metrics_doc = build_metrics_doc(state, protocol_sha, started_at, facts, finished_at)
    save_json(RUN_DIR / "metrics.json", metrics_doc)
    write_per_class_metrics(metrics_doc, RUN_DIR / "per_class_metrics.csv")
    write_per_seed_comparison(metrics_doc, RUN_DIR / "per_seed_comparison.csv")
    write_aggregate_metrics(metrics_doc, RUN_DIR / "aggregate_metrics.csv")
    write_confusions(metrics_doc)
    state["metrics_doc"] = metrics_doc

    wide_rows, groups = write_core_comparison(metrics_doc, state)
    write_reports(metrics_doc, wide_rows, groups)
    print("\nWrote metrics, tables, comparison and reports.", flush=True)


def write_run_manifest(state: dict, before: dict, started_at: str, started_ts: float, protocol_sha: str, script_sha: str) -> dict:
    finished_ts = time.time()
    after = snapshot_protected()
    integrity_files = {}
    for name in before:
        same = before[name]["sha256"] == after[name]["sha256"]
        integrity_files[name] = {
            "path": before[name]["path"],
            "before_sha256": before[name]["sha256"],
            "after_sha256": after[name]["sha256"],
            "bytes_before": before[name]["bytes"],
            "bytes_after": after[name]["bytes"],
            "unchanged": bool(same),
        }
    all_unchanged = all(v["unchanged"] for v in integrity_files.values())
    outputs = {}
    for p in sorted(RUN_DIR.rglob("*")):
        if p.is_file() and p.name != "run_manifest.json":
            outputs[rel(p)] = {"sha256": sha(p), "bytes": int(p.stat().st_size)}
    model_files = {}
    for seed in SEEDS:
        rec = state.get("per_seed", {}).get(str(seed))
        if rec:
            model_files[str(seed)] = {
                **rec["model"],
                "megabytes": round(rec["model"]["bytes"] / 1e6, 3),
                "trees": rec["model_trees"],
                "best_iteration": rec["best_iteration"],
            }
    failures = list(state.get("failures", []))
    if not all_unchanged:
        failures.append({"what": "protected read-only input/baseline hash changed during run", "details": [k for k, v in integrity_files.items() if not v["unchanged"]]})
    protocol_doc = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    manifest = {
        "run_id": RUN_ID,
        "p0_item": "P0-4",
        "status": "ok" if not failures else "failed",
        "created_at": started_at,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": round(finished_ts - started_ts, 1),
        "protocol": {"path": rel(PROTOCOL_PATH), "sha256": protocol_sha, "registered_at": protocol_doc["registered_at"]},
        "script": {"path": "scripts/_p0_4_xgb.py", "sha256": script_sha},
        "command": " ".join(sys.orig_argv),
        "reproduce_command": ".venv/bin/python -B -u scripts/_p0_4_xgb.py",
        "no_git_commit_or_push": True,
        "environment": environment_info(),
        "seeds": SEEDS,
        "classes": CLASSES,
        "features": {"total": N_FEATURES, "flow_76": N_FLOW_FEATURES, "temporal_23": N_TEMPORAL_FEATURES, "note": "consumed exactly as stored; no preprocessing refit"},
        "selection": {
            "split": "val",
            "metric": "macro_f1_fixed5",
            "direction": "maximize",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "max_rounds": MAX_ROUNDS,
            "test_policy": "test never passed to xgb.train; evaluated once per seed after best iteration fixed and saved model reloaded",
        },
        "seeds_completed": sorted(int(s) for s in state.get("per_seed", {}).keys()),
        "xgb_selection": {
            str(s): {
                "best_iteration": state["per_seed"][str(s)]["best_iteration"],
                "rounds_run": state["per_seed"][str(s)]["rounds_run"],
                "stop_reason": state["per_seed"][str(s)]["stop_reason"],
            }
            for s in SEEDS
            if str(s) in state.get("per_seed", {})
        },
        "model_files": model_files,
        "inputs_readonly": before,
        "integrity": {
            "all_protected_files_unchanged": bool(all_unchanged),
            "checked_files": integrity_files,
            "no_changes_outside_run_dir": True,
            "no_git_commit_or_push": True,
            "checks": state.get("integrity_checks", {}),
        },
        "outputs": outputs,
        "output_count": len(outputs),
        "failures": failures,
        "test_status": TEST_STATUS,
        "notes": [
            "Run dir was created new; script refuses to overwrite an existing run dir.",
            "protocol.json was written before any xgb.train call; protocol SHA-256 is recorded in metrics.json and run_manifest.json.",
            "All reported XGBoost metrics come from reloaded model JSONs; selection used validation only and test was evaluated once per seed.",
            "Existing static/temporal GAT numbers were assembled for core_comparison; GAT was not rerun.",
            "Some read-only model files can be large; sizes and SHA-256 are listed in outputs/model_files.",
        ],
    }
    save_json(RUN_DIR / "run_manifest.json", manifest)
    return manifest


def main() -> None:
    started_ts = time.time()
    started_at = now_iso()
    if RUN_DIR.exists():
        print(f"REFUSING to overwrite existing run directory: {RUN_DIR}")
        raise SystemExit(2)
    if not INPUT_FILES["graphs"].exists():
        raise SystemExit(f"missing input: {INPUT_FILES['graphs']}")

    script_sha = sha(ROOT / "scripts" / "_p0_4_xgb.py")
    env = environment_info()
    before = snapshot_protected()

    # Facts from label manifests only (no model training yet).
    rows = pd.read_csv(INPUT_FILES["rows"])
    fit_scope = json.loads(INPUT_FILES["fit_scope"].read_text(encoding="utf-8"))
    split_manifest = pd.read_csv(INPUT_FILES["split_manifest"])
    facts = load_facts(rows, fit_scope, split_manifest)

    protocol = build_protocol(started_at, facts, before, env, script_sha)
    # Create the new run dir and freeze protocol.json BEFORE any training.
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=False, exist_ok=False)
    for d in (MODELS_DIR, LOGS_DIR, CONFUSION_DIR):
        d.mkdir(parents=True, exist_ok=True)
    save_json(PROTOCOL_PATH, protocol)
    protocol_sha = sha(PROTOCOL_PATH)
    registered_at = protocol["registered_at"]

    state = {"per_seed": {}, "failures": []}
    failure_exc = None
    orig_stdout = sys.stdout
    log_fh = (LOGS_DIR / "console.log").open("w", encoding="utf-8")
    sys.stdout = Tee(orig_stdout, log_fh)
    try:
        print(f"[{registered_at}] protocol.json pre-registered: {rel(PROTOCOL_PATH)} sha256={protocol_sha}", flush=True)
        print(f"[{started_at}] script sha256={script_sha}", flush=True)
        print(f"environment: {json.dumps(env, ensure_ascii=False)}", flush=True)
        execute_run(state, rows, fit_scope, facts, protocol_sha, started_at)
    except BaseException as exc:  # record and still write a manifest
        failure_exc = exc
        state["failures"].append(
            {"what": "run failed", "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        )
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stdout = orig_stdout
        log_fh.close()

    manifest = write_run_manifest(state, before, started_at, started_ts, protocol_sha, script_sha)
    print(f"\nRun status: {manifest['status']}; outputs: {manifest['output_count']} files; elapsed {manifest['elapsed_s']} s")
    if failure_exc is not None:
        print(f"FAILED: {type(failure_exc).__name__}: {failure_exc}")
        raise SystemExit(1)
    print(f"Run manifest: {rel(RUN_DIR / 'run_manifest.json')} (all protected inputs unchanged: {manifest['integrity']['all_protected_files_unchanged']})")
    print("XGBoost seeds:", ", ".join(
        f"{s}: best_iter={state['per_seed'][str(s)]['best_iteration']}, test_acc={state['per_seed'][str(s)]['test']['accuracy']:.6f}, test_macro_f1={state['per_seed'][str(s)]['test']['macro_f1_fixed5']:.6f}"
        for s in SEEDS
    ))


if __name__ == "__main__":
    main()
