#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VM 4-class XGBoost-99 baseline, matching the GAT/MLP protocol.

Two tasks, both using the same target-normal 99-dim features, label masks,
class weights, seeds and attack-priority window evaluation as
``lab/vm_multiclass_gnn.py`` and ``lab/vm_multiclass_lovo.py``:

  * victim8: train c6/c7/c8 + victim2..victim7, test victim8 (full/5%/1% labels)
  * lovo:    leave-one-victim-out victim4/5/6/7 with victim8 always excluded
             (full/1% labels)

XGBoost hyper-parameters follow the project's existing temporal XGBoost
baseline: 200 rounds, multi:softprob, max_depth=6, eta=0.1, subsample=0.8,
colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0, tree_method=hist.

Usage:
    DYLD_LIBRARY_PATH="$PWD/.tools/libomp/23.1.8/lib" \
      .venv/bin/python lab/vm_multiclass_xgb.py \
      --tasks victim8 lovo --out results/vm_multiclass_xgb.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
sys.path.insert(0, str(REPO / "scripts"))


def _import_xgboost():
    """Import xgboost, self-healing the bundled libomp path on macOS if needed."""
    try:
        import xgboost as xgb

        return xgb
    except Exception as exc:  # ImportError / OSError loading libomp.dylib
        lib = REPO / ".tools" / "libomp" / "23.1.8" / "lib"
        if os.environ.get("VM_XGB_REEXEC") != "1" and lib.is_dir():
            env = os.environ.copy()
            old = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = str(lib) + (":" + old if old else "")
            env["VM_XGB_REEXEC"] = "1"
            print(f"[self-heal] xgboost import failed ({exc}); re-exec with DYLD_LIBRARY_PATH={lib}", flush=True)
            os.execve(sys.executable, [sys.executable] + sys.argv, env)
        raise


xgb = _import_xgboost()
import vm_multiclass_gnn as vm  # noqa: E402


CLASSES = vm.CLASSES
N_CLASSES = vm.N_CLASSES
ALL_CAPTURES = [cap for cap, _ in vm.TRAIN_FILES]
assert all(not cap.startswith("victim8") for cap in ALL_CAPTURES)

XGB_PARAMS = {
    "objective": "multi:softprob",
    "num_class": N_CLASSES,
    "eval_metric": "mlogloss",
    "max_depth": 6,
    "eta": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "nthread": 4,
    "verbosity": 0,
}
XGB_ROUNDS = 200


def flatten_raw(dfs: Dict[str, pd.DataFrame]) -> List[dict]:
    out: List[dict] = []
    for cap, df in dfs.items():
        out.extend(vm.build_graphs(df, cap))
    return out


def evaluate_generic(y_true: np.ndarray, probs: np.ndarray, capture: np.ndarray, window: np.ndarray) -> dict:
    y_pred = probs.argmax(axis=1)
    wm = vm.window_metrics(y_true, y_pred, capture, window)
    return {
        "flow_level_combined": vm.classification_metrics(y_true, y_pred, [0, 1, 2, 3]),
        "window_level_attack_priority": wm["attack_priority"],
        "window_level_majority": wm["majority_all_flows"],
        "window_rows": wm["rows"],
    }


def train_xgb(X: np.ndarray, y: np.ndarray, label_mask: np.ndarray, seed: int) -> tuple:
    y_lab = np.asarray(y)[label_mask]
    Xl = np.ascontiguousarray(X[label_mask], dtype=np.float32)
    cw, cnt = vm.class_weights(y_lab)
    w = cw.numpy()[y_lab].astype(np.float32)
    params = dict(XGB_PARAMS)
    params["seed"] = int(seed)
    dtrain = xgb.DMatrix(Xl, label=y_lab, weight=w, nthread=4)
    booster = xgb.train(params, dtrain, num_boost_round=XGB_ROUNDS)
    return booster, cw.numpy().copy(), cnt


def predict_xgb(booster, X: np.ndarray) -> np.ndarray:
    dmat = xgb.DMatrix(np.ascontiguousarray(X, dtype=np.float32), nthread=4)
    return np.asarray(booster.predict(dmat), dtype=np.float64)


def run_budgets(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cap_test: np.ndarray,
    win_test: np.ndarray,
    budgets: List[str],
    seeds: List[int],
    mask_seed: int,
) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for budget in budgets:
        frac = vm.BUDGETS[budget]
        mask = vm.make_label_mask(y_train, frac, rng_seed=mask_seed)
        labeled_counts = {CLASSES[c]: int(v) for c, v in enumerate(np.bincount(y_train[mask], minlength=N_CLASSES))}
        attack_total = int((y_train > 0).sum())
        attack_labeled = int(((y_train > 0) & mask).sum())
        entry = {
            "frac": frac,
            "labeled_counts": labeled_counts,
            "n_labeled": int(mask.sum()),
            "n_train": int(len(y_train)),
            "attack_flows_labeled": attack_labeled,
            "attack_flows_total": attack_total,
            "attack_flow_labeled_fraction": float(attack_labeled / max(attack_total, 1)),
            "seeds": [],
            "probs_ensemble": None,
        }
        probs_list = []
        times = []
        for seed in seeds:
            t0 = time.time()
            booster, cw, cnt = train_xgb(X_train, y_train, mask, seed)
            secs = time.time() - t0
            probs = predict_xgb(booster, X_test)
            probs_list.append(probs)
            times.append(secs)
            ev = evaluate_generic(y_test, probs, cap_test, win_test)
            seed_res = {
                "seed": int(seed),
                "train_seconds": float(secs),
                "labeled_class_counts": {CLASSES[c]: int(v) for c, v in enumerate(cnt)},
                "class_weights": {CLASSES[c]: float(v) for c, v in enumerate(cw)},
                "flow_level_combined": ev["flow_level_combined"],
                "window_level_attack_priority": ev["window_level_attack_priority"]["overall"],
                "window_level_majority": ev["window_level_majority"]["overall"],
            }
            entry["seeds"].append(seed_res)
            m = ev["flow_level_combined"]
            print(
                f"    XGB seed {seed}: macro_f1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
                f"brute_recall={m['per_class']['BruteForce']['recall']:.4f} ({secs:.1f}s)",
                flush=True,
            )
        ens_probs = np.mean(probs_list, axis=0)
        ens = evaluate_generic(y_test, ens_probs, cap_test, win_test)
        entry["seed_summary"] = vm.summarize_seed_metrics(entry["seeds"])
        entry["ensemble"] = ens
        entry["train_seconds_per_seed"] = times
        m = ens["flow_level_combined"]
        w = ens["window_level_attack_priority"]
        entry["headline"] = {
            "macro_f1": m["macro_f1"],
            "accuracy": m["accuracy"],
            "per_class_recall": {c: m["per_class"][c]["recall"] for c in CLASSES},
            "per_class_f1": {c: m["per_class"][c]["f1"] for c in CLASSES},
            "window_accuracy_attack_priority": w["overall"]["accuracy"],
            "window_macro_f1_attack_priority": w["overall"]["macro_f1"],
            "n_attack_windows": len(w["attack_windows"]),
            "n_normal_windows": w["n_normal_windows"],
            "n_normal_windows_false_alarm": w["n_normal_windows_false_alarm"],
            "macro_f1_seed_mean": entry["seed_summary"]["macro_f1"]["mean"],
            "macro_f1_seed_std": entry["seed_summary"]["macro_f1"]["std"],
        }
        print(
            f"    XGB ensemble: macro_f1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
            + ", ".join(f"{c}_recall={m['per_class'][c]['recall']:.4f}" for c in CLASSES),
            flush=True,
        )
        out[budget] = entry
    return out


def run_victim8(args) -> dict:
    t0 = time.time()
    print("\n########## victim8 task ##########", flush=True)
    train_dfs = {cap: vm.load_capture(fname, cap) for cap, fname in vm.TRAIN_FILES}
    test_dfs = {cap: vm.load_capture(fname, cap) for cap, fname in vm.TEST_FILES}
    train_raw = flatten_raw(train_dfs)
    test_raw = flatten_raw(test_dfs)
    scaler = vm.TargetNormalScaler(train_raw, clip=args.clip)
    assert all(not str(g["capture"]).startswith("victim8") for g in train_raw)
    train_graphs = [scaler.graph(g) for g in train_raw]
    test_graphs = [scaler.graph(g) for g in test_raw]
    y_train = np.concatenate([g["flow"].y.numpy() for g in train_graphs])
    y_test = np.concatenate([g["flow"].y.numpy() for g in test_graphs])
    cap_test = np.concatenate([np.full(int(g["flow"].num_nodes), str(g.capture)) for g in test_graphs])
    win_test = np.concatenate([np.full(int(g["flow"].num_nodes), str(g.window)) for g in test_graphs])
    X_train = np.concatenate([scaler.flow_matrix(g) for g in train_raw], axis=0)
    X_test = np.concatenate([scaler.flow_matrix(g) for g in test_raw], axis=0)
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    models = run_budgets(
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        cap_test=cap_test, win_test=win_test,
        budgets=args.victim8_budgets, seeds=args.seeds, mask_seed=args.mask_seed,
    )
    res = {
        "task": "victim8 held-out (c6/c7/c8 + victim2-victim7 train; victim8 test)",
        "train": vm.dataset_summary(train_dfs),
        "test": vm.dataset_summary(test_dfs),
        "scaler": scaler.info,
        "models": models,
        "elapsed_seconds": float(time.time() - t0),
    }
    print(f"victim8 task done in {time.time()-t0:.1f}s", flush=True)
    return res


def run_lovo(args) -> dict:
    t0 = time.time()
    print("\n########## LOVO task ##########", flush=True)
    all_dfs = {cap: vm.load_capture(fname, cap) for cap, fname in vm.TRAIN_FILES}
    folds: Dict[str, dict] = {}
    for target in args.folds:
        fold_name = f"victim{target}"
        test_caps = [cap for cap in ALL_CAPTURES if cap.startswith(f"{fold_name}_")]
        train_caps = [cap for cap in ALL_CAPTURES if cap not in test_caps]
        assert test_caps and train_caps
        assert all(not cap.startswith(f"{fold_name}_") for cap in train_caps)
        assert all(not cap.startswith("victim8") for cap in train_caps)
        train_dfs = {cap: all_dfs[cap] for cap in train_caps}
        test_dfs = {cap: all_dfs[cap] for cap in test_caps}
        train_raw = flatten_raw(train_dfs)
        test_raw = flatten_raw(test_dfs)
        scaler = vm.TargetNormalScaler(train_raw, clip=args.clip)
        train_graphs = [scaler.graph(g) for g in train_raw]
        test_graphs = [scaler.graph(g) for g in test_raw]
        y_train = np.concatenate([g["flow"].y.numpy() for g in train_graphs])
        y_test = np.concatenate([g["flow"].y.numpy() for g in test_graphs])
        cap_test = np.concatenate([np.full(int(g["flow"].num_nodes), str(g.capture)) for g in test_graphs])
        win_test = np.concatenate([np.full(int(g["flow"].num_nodes), str(g.window)) for g in test_graphs])
        X_train = np.concatenate([scaler.flow_matrix(g) for g in train_raw], axis=0)
        X_test = np.concatenate([scaler.flow_matrix(g) for g in test_raw], axis=0)
        print(f"\n===== FOLD {fold_name}: train {len(train_graphs)} windows / {len(y_train)} flows; test {len(test_graphs)} / {len(y_test)} =====", flush=True)
        models = run_budgets(
            X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
            cap_test=cap_test, win_test=win_test,
            budgets=args.lovo_budgets, seeds=args.seeds, mask_seed=args.mask_seed,
        )
        folds[fold_name] = {
            "train": vm.dataset_summary(train_dfs),
            "test": vm.dataset_summary(test_dfs),
            "test_class_counts": {CLASSES[c]: int(v) for c, v in enumerate(np.bincount(y_test, minlength=N_CLASSES))},
            "scaler": scaler.info,
            "models": models,
        }
    aggregate = {}
    for budget in args.lovo_budgets:
        aggregate[budget] = {}
        for model in ("xgb_99",):
            vals = []
            for target in args.folds:
                fn = f"victim{target}"
                h = folds.get(fn, {}).get("models", {}).get(budget, {}).get("headline")
                if h:
                    vals.append(h["macro_f1"])
            if vals:
                aggregate[budget][model] = {
                    "n_folds": len(vals),
                    "macro_f1_mean": float(np.mean(vals)),
                    "macro_f1_std": float(np.std(vals)),
                    "values": [float(v) for v in vals],
                }
    print(f"LOVO task done in {time.time()-t0:.1f}s", flush=True)
    return {"folds": folds, "aggregate": aggregate, "elapsed_seconds": float(time.time() - t0)}


def load_references() -> dict:
    ref: dict = {}
    p8 = REPO / "results" / "vm_multiclass_gnn.json"
    if p8.exists():
        j = json.loads(p8.read_text(encoding="utf-8"))
        ref["victim8"] = {}
        for b in ("full", "5%", "1%"):
            h = j.get("victim8_headline", {}).get(b, {})
            ref["victim8"][b] = {
                "gat_macro_f1": h.get("gat", {}).get("macro_f1"),
                "mlp99_macro_f1": h.get("mlp_99", {}).get("macro_f1"),
                "mlp76_macro_f1": h.get("mlp_76_flow_only", {}).get("macro_f1"),
                "gat_brute_recall": h.get("gat", {}).get("per_class_recall", {}).get("BruteForce"),
                "mlp99_brute_recall": h.get("mlp_99", {}).get("per_class_recall", {}).get("BruteForce"),
                "mlp76_brute_recall": h.get("mlp_76_flow_only", {}).get("per_class_recall", {}).get("BruteForce"),
            }
    p77 = REPO / "results" / "vm_multiclass_lovo.json"
    if p77.exists():
        j = json.loads(p77.read_text(encoding="utf-8"))
        ref["lovo"] = j.get("aggregate", {})
    return ref


def main() -> None:
    ap = argparse.ArgumentParser(description="VM 4-class XGBoost-99 baseline")
    ap.add_argument("--tasks", nargs="+", choices=["victim8", "lovo"], default=["victim8", "lovo"])
    ap.add_argument("--folds", nargs="+", type=int, default=[4, 5, 6, 7])
    ap.add_argument("--victim8-budgets", nargs="+", default=["full", "5%", "1%"])
    ap.add_argument("--lovo-budgets", nargs="+", default=["full", "1%"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(vm.SEEDS_DEFAULT))
    ap.add_argument("--clip", type=float, default=8.0)
    ap.add_argument("--mask-seed", type=int, default=12345)
    ap.add_argument("--out", default=str(REPO / "results" / "vm_multiclass_xgb.json"))
    args = ap.parse_args()
    for b in list(args.victim8_budgets) + list(args.lovo_budgets):
        if b not in vm.BUDGETS:
            raise SystemExit(f"unknown budget {b!r}; choose from {list(vm.BUDGETS)}")

    t_start = time.time()
    results = {
        "experiment": "VM 4-class attack type recognition with XGBoost-99 baseline",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "classes": CLASSES,
        "environment": {
            "python": platform.python_version(),
            "xgboost": xgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "platform": platform.platform(),
        },
        "config": {
            "xgb_params": XGB_PARAMS,
            "num_boost_round": XGB_ROUNDS,
            "sample_weight": "sqrt-inverse class weights from labeled training flows (same as MLP/GAT)",
            "feature_policy": "same target-normal 99-dim features as GAT/MLP-99; no graph input",
            "label_mask_policy": "same as vm_multiclass_gnn.py: Normal all labeled; attack per-class 5%/1% with floor 4",
            "seeds": [int(s) for s in args.seeds],
        },
        "tasks": {},
        "references": load_references(),
        "runtime_seconds": None,
    }
    if "victim8" in args.tasks:
        results["tasks"]["victim8"] = run_victim8(args)
    if "lovo" in args.tasks:
        results["tasks"]["lovo"] = run_lovo(args)
    results["runtime_seconds"] = float(time.time() - t_start)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved {out} ({results['runtime_seconds']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
