#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leave-one-victim-out robustness for the VM service-aware edge model.

Protocol mirrors lab/vm_multiclass_lovo.py:
  * victim8 is NEVER used in training, scaler, class weights or masks;
  * each fold holds out all captures of victim4/5/6/7, trains on c6/c7/c8 +
    the other victims (excluding victim8 and the fold target);
  * target-normal scaler per fold; full and 1% attack-label budgets;
  * 3 seeds; same edge architecture as lab/innov_service_edge_vm.py
    (host:port, edge residual, 6-way service one-hot, 99-dim flow+temporal,
    sqrt-inverse class weights).

Usage:
  .venv/bin/python lab/innov_service_edge_vm_lovo.py --folds 4 5 6 7 --budgets full 1% --seeds 42 2027 3407
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
import vm_multiclass_gnn as V  # noqa: E402
import vm_multiclass_lovo as L  # noqa: E402
import innov_service_edge_vm as E  # noqa: E402

ALL_CAPTURES = [cap for cap, _ in V.TRAIN_FILES]
assert all(not cap.startswith("victim8") for cap in ALL_CAPTURES)


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=[4, 5, 6, 7])
    ap.add_argument("--budgets", nargs="+", default=["full", "1%"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 2027, 3407])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--mask-seed", type=int, default=12345)
    ap.add_argument("--out", default=str(REPO / "results/innov_service_edge_vm_lovo.json"))
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(max(1, min(15, torch.get_num_threads())))

    all_dfs = {cap: E.load_capture(fname, cap) for cap, fname in V.TRAIN_FILES}
    out = {"config": vars(args), "folds": {}, "aggregate": {}, "runtime_seconds": None}

    for fold in args.folds:
        test_caps = [cap for cap in ALL_CAPTURES if cap.startswith(f"victim{fold}_")]
        train_caps = [cap for cap in ALL_CAPTURES if cap not in test_caps]
        if not test_caps:
            raise RuntimeError(f"no captures for victim{fold}")
        _log(f"===== fold victim{fold}: train {len(train_caps)} captures, test {test_caps} =====")
        raw_graphs = []
        for cap in train_caps:
            df = all_dfs[cap]
            for win, sub in df.groupby("window_1min", sort=True):
                raw_graphs.append(V.build_raw_graph(sub, win.strftime("%Y-%m-%d %H:%M"), cap))
        scaler = V.TargetNormalScaler(raw_graphs)
        train_graphs = []
        for cap in train_caps:
            df = all_dfs[cap]
            for win, sub in df.groupby("window_1min", sort=True):
                train_graphs.append(E.build_window_graph(sub, cap, win.strftime("%Y-%m-%d %H:%M"), scaler, True))
        test_graphs = []
        for cap in test_caps:
            df = all_dfs[cap]
            for win, sub in df.groupby("window_1min", sort=True):
                test_graphs.append(E.build_window_graph(sub, cap, win.strftime("%Y-%m-%d %H:%M"), scaler, True))
        y_all = np.concatenate([g["y"].numpy()[::2] for g in train_graphs])
        _log(f"train windows={len(train_graphs)} flows={len(y_all)} test windows={len(test_graphs)}")
        fold_out = {"train_captures": train_caps, "test_captures": test_caps,
                    "train_windows": len(train_graphs), "train_flows": int(len(y_all)),
                    "train_class_counts": np.bincount(y_all, minlength=V.N_CLASSES).tolist(),
                    "test_windows": len(test_graphs), "budgets": {}}
        for b in args.budgets:
            frac = 1.0 if b == "full" else float(b.rstrip("%")) / 100.0
            mask_all = V.make_label_mask(y_all, frac, args.mask_seed)
            fold_out["budgets"][b] = {"seeds": [], "summary": {}}
            for seed in args.seeds:
                masks = []
                off = 0
                for g in train_graphs:
                    n = g["n_flows"]
                    masks.append(mask_all[off:off + n])
                    off += n
                feat_dim = int(train_graphs[0]["edge_attr"].shape[1])
                model = E.EGraphSAGEWithResidual(feat_dim, args.hidden, V.N_CLASSES, args.dropout)
                E._train(model, train_graphs, masks, args.epochs, args.lr, args.wd, seed, feat_dim)
                probs, ys, caps, wins = E.predict(model, test_graphs, feat_dim)
                metrics = L.evaluate_generic(ys, probs, caps, wins)
                fl = metrics["flow_level_combined"]
                fold_out["budgets"][b]["seeds"].append({"seed": seed, "flow_level_combined": fl,
                                                       "window_accuracy_attack_priority": metrics["window_level_attack_priority"]["overall"]["accuracy"]})
                _log(f"victim{fold} {b} seed {seed}: macroF1={fl['macro_f1']:.4f} acc={fl['accuracy']:.4f} "
                     f"BruteRecall={fl['per_class']['BruteForce']['recall']:.4f} windowAcc={metrics['window_level_attack_priority']['overall']['accuracy']:.4f}")
            # summary: macro/accuracy/recalls across seeds
            seeds = fold_out["budgets"][b]["seeds"]
            summ = {}
            for key in ["macro_f1", "accuracy"]:
                vals = [s["flow_level_combined"][key] for s in seeds]
                summ[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
            for c in V.CLASSES:
                vals = [s["flow_level_combined"]["per_class"][c]["recall"] for s in seeds]
                summ[f"recall_{c}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
            wvals = [s["window_accuracy_attack_priority"] for s in seeds]
            summ["window_accuracy_attack_priority"] = {"mean": float(np.mean(wvals)), "std": float(np.std(wvals)), "values": wvals}
            fold_out["budgets"][b]["summary"] = summ
        out["folds"][f"victim{fold}"] = fold_out

    # aggregate across folds per budget
    for b in args.budgets:
        agg = {}
        for key in ["macro_f1", "accuracy"]:
            vals = [out["folds"][f"victim{f}"]["budgets"][b]["summary"][key]["mean"] for f in args.folds]
            agg[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
        for c in V.CLASSES:
            vals = [out["folds"][f"victim{f}"]["budgets"][b]["summary"][f"recall_{c}"]["mean"] for f in args.folds]
            agg[f"recall_{c}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
        wvals = [out["folds"][f"victim{f}"]["budgets"][b]["summary"]["window_accuracy_attack_priority"]["mean"] for f in args.folds]
        agg["window_accuracy_attack_priority"] = {"mean": float(np.mean(wvals)), "std": float(np.std(wvals)), "values": wvals}
        out["aggregate"][b] = agg

    out["runtime_seconds"] = float(time.time() - t0)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"saved {args.out} ({out['runtime_seconds']:.1f}s)")
    for b in args.budgets:
        a = out["aggregate"][b]
        _log(f"AGG {b}: macroF1={a['macro_f1']['mean']:.4f}+/-{a['macro_f1']['std']:.4f} acc={a['accuracy']['mean']:.4f} "
             f"BruteRecall={a['recall_BruteForce']['mean']:.4f} windowAcc={a['window_accuracy_attack_priority']['mean']:.4f}")


if __name__ == "__main__":
    main()
