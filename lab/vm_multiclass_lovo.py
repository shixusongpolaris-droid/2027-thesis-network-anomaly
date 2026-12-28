#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leave-one-victim-out robustness check for VM 4-class temporal hetero GAT.

Question: the main result only holds out victim8. Does the 4-class GAT (and the
rare-Brute behaviour at 1% attack labels) replicate on other held-out targets?

Protocol:
  * victim8 is NEVER used for training, scaler fitting, class weights or masks
    (it stays the original external held-out target).
  * For each fold target in victim4/5/6/7, all captures of that target are
    removed from training; c6/c7/c8 + the other victims (victim2..victim7,
    excluding the fold target and excluding victim8) are used for training.
  * The held-out target's normal/attack/attack_ext/attack_ab captures are the
    test set.
  * Target-normal scaler, 3 seeds, full/1% label budgets and the two MLP
    baselines follow the exact main protocol in lab/vm_multiclass_gnn.py.

Usage:
    .venv/bin/python lab/vm_multiclass_lovo.py \
        --folds 4 5 6 7 --budgets full 1% \
        --out results/vm_multiclass_lovo.json
"""
from __future__ import annotations

import argparse
import json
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

import vm_multiclass_gnn as vm  # noqa: E402

CLASSES = vm.CLASSES
N_CLASSES = vm.N_CLASSES
ALL_CAPTURES = [cap for cap, _ in vm.TRAIN_FILES]
assert all(not cap.startswith("victim8") for cap in ALL_CAPTURES)


def flatten_raw(dfs: Dict[str, pd.DataFrame]) -> List[dict]:
    out: List[dict] = []
    for cap, df in dfs.items():
        out.extend(vm.build_graphs(df, cap))
    return out


def evaluate_generic(y_true: np.ndarray, probs: np.ndarray, capture: np.ndarray, window: np.ndarray) -> dict:
    """Evaluation for arbitrary held-out target (not hard-coded to victim8)."""
    y_pred = probs.argmax(axis=1)
    wm = vm.window_metrics(y_true, y_pred, capture, window)
    return {
        "flow_level_combined": vm.classification_metrics(y_true, y_pred, [0, 1, 2, 3]),
        "window_level_attack_priority": wm["attack_priority"],
        "window_level_majority": wm["majority_all_flows"],
        "window_rows": wm["rows"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Leave-one-victim-out robustness for VM 4-class temporal hetero GAT")
    ap.add_argument("--folds", nargs="+", type=int, default=[4, 5, 6, 7])
    ap.add_argument("--budgets", nargs="+", default=["full", "1%"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(vm.SEEDS_DEFAULT))
    ap.add_argument("--epochs", type=int, default=30)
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
    ap.add_argument("--no-mlp", action="store_true")
    ap.add_argument("--out", default=str(REPO / "results" / "vm_multiclass_lovo.json"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    for b in args.budgets:
        if b not in vm.BUDGETS:
            raise SystemExit(f"unknown budget {b!r}; choose from {list(vm.BUDGETS)}")
    for t in args.folds:
        if not any(cap.startswith(f"victim{t}_") for cap in ALL_CAPTURES):
            raise SystemExit(f"no captures for fold victim{t}")

    t_start = time.time()
    print("loading VM lab prediction CSVs ...", flush=True)
    all_dfs: Dict[str, pd.DataFrame] = {}
    for cap, fname in vm.TRAIN_FILES:
        all_dfs[cap] = vm.load_capture(fname, cap)
        print(f"  {cap:24s} {len(all_dfs[cap]):5d} flows / {all_dfs[cap]['window_1min'].nunique():2d} windows", flush=True)

    cfg = {
        "epochs": args.epochs,
        "hidden": args.hidden,
        "heads": args.heads,
        "lr": args.lr,
        "weight_decay": args.wd,
        "wd": args.wd,
        "dropout": args.dropout,
        "class_weight": "sqrt-inverse frequency from labeled training flows, normalized mean 1",
        "optimizer": "Adam",
        "mlp_epochs": args.mlp_epochs,
        "mlp_hidden": args.mlp_hidden,
        "mlp_lr": args.mlp_lr,
        "mlp_dropout": args.mlp_dropout,
        "gat_threads": args.threads,
        "clip": args.clip,
        "mask_seed": args.mask_seed,
        "label_mask_policy": "normal all labeled; attack uniformly sampled per class; floor 4 per attack class; unlabeled attack flows remain in graphs",
    }

    results = {
        "experiment": "VM 4-class temporal hetero GAT leave-one-victim-out robustness (victim8 always held out)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "classes": CLASSES,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": __import__("torch_geometric").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": "cpu",
            "platform": platform.platform(),
        },
        "config": cfg,
        "protocol": {
            "folds": [int(x) for x in args.folds],
            "victim8": "always excluded from training/scaler/class weights/masks; original external holdout",
            "train_policy": "c6/c7/c8 + victim2..victim7 except fold target; all captures of fold target held out",
            "test_policy": "all captures of the fold target (normal/attack/attack_ext/attack_ab as available)",
            "primary_metric": "flow-level Macro-F1 (4 classes, all test flows), 3-seed probability ensemble",
            "caveat": "same lab/day/apparatus; leaves victim2/3 out of the fold list only because they are smaller captures; not open-world",
        },
        "folds": {},
        "aggregate": {},
        "runtime_seconds": None,
    }

    for target in args.folds:
        fold_name = f"victim{target}"
        test_caps = [cap for cap in ALL_CAPTURES if cap.startswith(f"{fold_name}_")]
        train_caps = [cap for cap in ALL_CAPTURES if cap not in test_caps]
        assert test_caps and train_caps
        assert all(not cap.startswith(f"{fold_name}_") for cap in train_caps)
        assert all(not cap.startswith("victim8") for cap in train_caps)

        train_dfs = {cap: all_dfs[cap] for cap in train_caps}
        test_dfs = {cap: all_dfs[cap] for cap in test_caps}
        print(f"\n===== FOLD {fold_name}: train {train_caps} | test {test_caps} =====", flush=True)

        train_raw = flatten_raw(train_dfs)
        test_raw = flatten_raw(test_dfs)
        scaler = vm.TargetNormalScaler(train_raw, clip=args.clip)
        assert all(not str(g["capture"]).startswith(f"{fold_name}_") for g in train_raw)
        assert all(not str(g["capture"]).startswith("victim8") for g in train_raw)
        train_graphs = [scaler.graph(g) for g in train_raw]
        test_graphs = [scaler.graph(g) for g in test_raw]
        assert train_graphs[0].edge_types == test_graphs[0].edge_types

        y_train = np.concatenate([g["flow"].y.numpy() for g in train_graphs])
        y_test = np.concatenate([g["flow"].y.numpy() for g in test_graphs])
        cap_test = np.concatenate([np.full(int(g["flow"].num_nodes), str(g.capture)) for g in test_graphs])
        win_test = np.concatenate([np.full(int(g["flow"].num_nodes), str(g.window)) for g in test_graphs])
        X_train = np.concatenate([scaler.flow_matrix(g) for g in train_raw], axis=0)
        X_test = np.concatenate([scaler.flow_matrix(g) for g in test_raw], axis=0)
        assert len(X_train) == len(y_train) and len(X_test) == len(y_test)

        fold_entry = {
            "target": fold_name,
            "train": vm.dataset_summary(train_dfs),
            "test": vm.dataset_summary(test_dfs),
            "y_test_counts": {CLASSES[c]: int(v) for c, v in enumerate(np.bincount(y_test, minlength=N_CLASSES))},
            "scaler": scaler.info,
            "models": {},
        }
        print(
            f"  train: {len(train_graphs)} windows / {len(y_train)} flows | "
            f"test: {len(test_graphs)} windows / {len(y_test)} flows | "
            f"test classes {fold_entry['y_test_counts']}",
            flush=True,
        )

        for budget in args.budgets:
            frac = vm.BUDGETS[budget]
            mask = vm.make_label_mask(y_train, frac, rng_seed=args.mask_seed)
            labeled_counts = {CLASSES[c]: int(v) for c, v in enumerate(np.bincount(y_train[mask], minlength=N_CLASSES))}
            attack_total = int((y_train > 0).sum())
            attack_labeled = int(((y_train > 0) & mask).sum())
            budget_entry = {
                "frac": frac,
                "labeled_counts": labeled_counts,
                "n_labeled": int(mask.sum()),
                "n_train": int(len(y_train)),
                "attack_flows_labeled": attack_labeled,
                "attack_flows_total": attack_total,
                "attack_flow_labeled_fraction": float(attack_labeled / max(attack_total, 1)),
                "models": {},
            }
            print(
                f"\n  --- {fold_name} budget {budget}: attack labeled {attack_labeled}/{attack_total} "
                f"by-class {labeled_counts} ---",
                flush=True,
            )

            # GAT
            gat_seeds = []
            gat_probs = []
            gat_times = []
            for seed in args.seeds:
                model, secs = vm.train_gat(train_graphs, mask, seed, cfg)
                probs = vm.predict_gat(model, test_graphs)
                gat_probs.append(probs)
                gat_times.append(secs)
                ev = evaluate_generic(y_test, probs, cap_test, win_test)
                gat_seeds.append(
                    {
                        "seed": int(seed),
                        "train_seconds": float(secs),
                        "flow_level_combined": ev["flow_level_combined"],
                        "window_level_attack_priority": ev["window_level_attack_priority"]["overall"],
                        "window_level_majority": ev["window_level_majority"]["overall"],
                    }
                )
                m = ev["flow_level_combined"]
                print(
                    f"    GAT seed {seed}: macro_f1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
                    f"brute_recall={m['per_class']['BruteForce']['recall']:.4f} ({secs:.1f}s)",
                    flush=True,
                )
            ens_gat = evaluate_generic(y_test, np.mean(gat_probs, axis=0), cap_test, win_test)
            budget_entry["models"]["gat_temporal_hetero"] = {
                "description": "2-layer HeteroConv/GATConv over flow/host/service graphs; 99-dim flow features (76 flow + 23 temporal)",
                "seeds": gat_seeds,
                "seed_summary": vm.summarize_seed_metrics(gat_seeds),
                "ensemble": ens_gat,
                "train_seconds_per_seed": gat_times,
            }
            mg = ens_gat["flow_level_combined"]
            print(
                f"    GAT ensemble: macro_f1={mg['macro_f1']:.4f} acc={mg['accuracy']:.4f} "
                + ", ".join(f"{c}_recall={mg['per_class'][c]['recall']:.4f}" for c in CLASSES),
                flush=True,
            )

            # MLP baselines
            if not args.no_mlp:
                for name, dims in (("mlp_99", 99), ("mlp_76_flow_only", 76)):
                    seed_metrics = []
                    probs_list = []
                    times = []
                    for seed in args.seeds:
                        model, secs = vm.train_mlp(X_train[:, :dims], y_train, mask, seed, cfg)
                        probs = vm.predict_mlp(model, X_test[:, :dims])
                        probs_list.append(probs)
                        times.append(secs)
                        ev = evaluate_generic(y_test, probs, cap_test, win_test)
                        seed_metrics.append(
                            {
                                "seed": int(seed),
                                "train_seconds": float(secs),
                                "flow_level_combined": ev["flow_level_combined"],
                                "window_level_attack_priority": ev["window_level_attack_priority"]["overall"],
                                "window_level_majority": ev["window_level_majority"]["overall"],
                            }
                        )
                    ens_mlp = evaluate_generic(y_test, np.mean(probs_list, axis=0), cap_test, win_test)
                    budget_entry["models"][name] = {
                        "description": (
                            "MLP on 99-dim flow features (76 flow + 23 temporal), no graph"
                            if dims == 99
                            else "MLP on 76 flow features only (no temporal, no graph)"
                        ),
                        "seeds": seed_metrics,
                        "seed_summary": vm.summarize_seed_metrics(seed_metrics),
                        "ensemble": ens_mlp,
                        "train_seconds_per_seed": times,
                    }
                    mm = ens_mlp["flow_level_combined"]
                    print(
                        f"    {name} ensemble: macro_f1={mm['macro_f1']:.4f} acc={mm['accuracy']:.4f} "
                        f"brute_recall={mm['per_class']['BruteForce']['recall']:.4f}",
                        flush=True,
                    )

            fold_entry["models"][budget] = budget_entry

        # Compact per-fold headline for quick reading / paper tables.
        headline = {}
        for budget in args.budgets:
            be = fold_entry["models"][budget]
            h = {
                "labeled_counts": be["labeled_counts"],
                "attack_flows_labeled": be["attack_flows_labeled"],
                "attack_flows_total": be["attack_flows_total"],
            }
            for mname in ("gat_temporal_hetero", "mlp_99", "mlp_76_flow_only"):
                if mname not in be["models"]:
                    continue
                m = be["models"][mname]["ensemble"]
                f = m["flow_level_combined"]
                w = m["window_level_attack_priority"]
                h[mname] = {
                    "macro_f1": f["macro_f1"],
                    "accuracy": f["accuracy"],
                    "per_class_recall": {c: f["per_class"][c]["recall"] for c in CLASSES},
                    "per_class_f1": {c: f["per_class"][c]["f1"] for c in CLASSES},
                    "window_accuracy_attack_priority": w["overall"]["accuracy"],
                    "window_macro_f1_attack_priority": w["overall"]["macro_f1"],
                    "n_attack_windows": len(w["attack_windows"]),
                    "n_normal_windows": w["n_normal_windows"],
                    "n_normal_windows_false_alarm": w["n_normal_windows_false_alarm"],
                    "macro_f1_seed_mean": be["models"][mname]["seed_summary"]["macro_f1"]["mean"],
                    "macro_f1_seed_std": be["models"][mname]["seed_summary"]["macro_f1"]["std"],
                }
            headline[budget] = h
        fold_entry["headline"] = headline
        results["folds"][fold_name] = fold_entry

    # Simple mean across folds (not weighted by test size) for quick comparison.
    agg = {}
    for budget in args.budgets:
        agg[budget] = {}
        for mname in ("gat_temporal_hetero", "mlp_99", "mlp_76_flow_only"):
            vals = []
            for target in args.folds:
                fn = f"victim{target}"
                h = results["folds"].get(fn, {}).get("headline", {}).get(budget, {})
                if mname in h:
                    vals.append(h[mname]["macro_f1"])
            if vals:
                agg[budget][mname] = {
                    "n_folds": len(vals),
                    "macro_f1_mean": float(np.mean(vals)),
                    "macro_f1_std": float(np.std(vals)),
                    "values": [float(v) for v in vals],
                }
    results["aggregate"] = agg

    results["runtime_seconds"] = float(time.time() - t_start)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved {out_path} ({results['runtime_seconds']:.1f}s total)", flush=True)
    print("AGGREGATE:", json.dumps(agg, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
