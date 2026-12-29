#!/usr/bin/env python
"""Analyze VM binary GAT seed stability and ensemble robustness (full budget).

Reads the per-seed probabilities saved by:
  .venv/bin/python lab/vm_binary_gnn.py --budgets full \
      --seeds 42 2027 3407 2024 2025 1 7 123 999 31337 \
      --no-mlp --no-extra --save-seed-probs results/vm_binary_stability/probs \
      --out results/vm_binary_stability/stability_full_10seed.json

Writes results/vm_binary_stability/stability_analysis.json with:
  - per-seed metrics and failure count (AUROC<0.9 => "single-seed collapse")
  - 3/5/10-seed mean and median ensembles
  - all C(10,3)=120 triples and C(10,4)=210 quartets: count of bad ensembles
No victim8 data is used to train or select anything; this is evaluation only.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
import vm_binary_gnn as V  # noqa: E402

NPZ = REPO / "results/vm_binary_stability/probs_full.npz"
JSON = REPO / "results/vm_binary_stability/stability_full_10seed.json"
OUT = REPO / "results/vm_binary_stability/stability_analysis.json"


def flow_metrics(p_test, p_train, y_test4, y_train4, target_fpr=0.01):
    t_flow, _ = V.quantile_threshold_for_fpr(p_train[y_train4 == 0], target_fpr)
    yt = (y_test4 > 0).astype(int)
    pred = p_test >= t_flow
    return {
        "auroc": float(roc_auc_score(yt, p_test)),
        "average_precision": float(average_precision_score(yt, p_test)),
        "recall_at_train_calibrated_1pct": float(pred[yt == 1].mean()),
        "victim8_fpr": float(pred[yt == 0].mean()),
        "threshold": float(t_flow),
    }


def window_metrics(p_test, p_train, y_test4, y_train4, cap_test, win_test, win_train, target_fpr=0.01):
    t_flow, _ = V.quantile_threshold_for_fpr(p_train[y_train4 == 0], target_fpr)
    # training all-normal windows -> max/mean score thresholds
    max_scores, mean_scores = [], []
    for w in np.unique(win_train):
        m = win_train == w
        if not (y_train4[m] > 0).any():
            max_scores.append(float(p_train[m].max()))
            mean_scores.append(float(p_train[m].mean()))
    t_win_max, _ = V.quantile_threshold_for_fpr(np.array(max_scores), target_fpr)
    t_win_mean, _ = V.quantile_threshold_for_fpr(np.array(mean_scores), target_fpr)
    rows = V.window_rows(y_test4, cap_test, win_test, p_test, t_flow, t_win_max, t_win_mean)
    out = {}
    for subset in V.WINDOW_SUBSETS:
        c = V.window_counts(rows, subset, V.WINDOW_PRIMARY_RULE)
        out[subset] = {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"], "tn": c["tn"],
                       "window_recall": c["window_recall"], "window_fpr": c["window_fpr"]}
    return out


def main():
    z = np.load(NPZ, allow_pickle=True)
    seeds = [int(x) for x in z["seeds"]]
    Pt, Ptr = z["test_probs"], z["train_probs"]
    yt4, ytr4 = z["y_test"], z["y_train"]
    cap_test, win_test = z["cap_test"], z["win_test"]
    win_train = z["win_train"]
    raw = json.load(open(JSON))
    per_seed_json = raw["models"]["full"]["models"]["gat_temporal_hetero"]["seeds"]
    per_seed = []
    failed = []
    for s in per_seed_json:
        e = s["evaluation"]
        fl = e["flow_level"]
        r = fl["ranking"]
        op = fl["operating_point_train_calibrated"]
        wl = e["window_level"]["subsets"]["all_victim8_36"][V.WINDOW_PRIMARY_RULE]
        row = {
            "seed": int(s["seed"]),
            "auroc": float(r["auroc"]),
            "average_precision": float(r["average_precision"]),
            "recall_at_train_calibrated_1pct": float(op["recall"]),
            "victim8_fpr": float(op["fpr"]),
            "window_tp_fp_fn_tn": [int(wl["tp"]), int(wl["fp"]), int(wl["fn"]), int(wl["tn"])],
            "train_seconds": float(s["train_seconds"]),
            "is_failed_seed": bool(r["auroc"] < 0.9),
        }
        per_seed.append(row)
        if row["is_failed_seed"]:
            failed.append(row["seed"])

    def ensemble_eval(indices, agg):
        ps = Pt[indices]
        p_train = np.mean(Ptr[indices], 0) if agg == "mean" else np.median(Ptr[indices], 0)
        p_test = np.mean(ps, 0) if agg == "mean" else np.median(ps, 0)
        fm = flow_metrics(p_test, p_train, yt4, ytr4)
        wm = window_metrics(p_test, p_train, yt4, ytr4, cap_test, win_test, win_train)
        return {"flow": fm, "window_primary": wm}

    idx = {s: i for i, s in enumerate(seeds)}
    named = {
        "original_3seed_42_2027_3407": [idx[42], idx[2027], idx[3407]],
        "first_5seed_add_2024_2025": [idx[42], idx[2027], idx[3407], idx[2024], idx[2025]],
        "leave_failed_seed_out": [i for i, s in enumerate(seeds) if s not in failed],
        "all_10seed": list(range(len(seeds))),
    }
    ensembles = {}
    for name, ids in named.items():
        for agg in ["mean", "median"]:
            ensembles[f"{name}__{agg}"] = ensemble_eval(ids, agg)

    # all triples / quartets: count ensembles that are bad at flow or window level.
    def bad(ev):
        w = ev["window_primary"]["all_victim8_36"]
        return (ev["flow"]["auroc"] < 0.95 or ev["flow"]["recall_at_train_calibrated_1pct"] < 0.8
                or w["window_recall"] < 1.0 or w["fp"] > 0)

    trip_stats = {"n": 0, "n_bad": 0, "min_auroc": 1.0, "min_window_recall": 1.0, "max_window_fp": 0, "bad_examples": []}
    for comb in combinations(range(len(seeds)), 3):
        ev = ensemble_eval(list(comb), "mean")
        trip_stats["n"] += 1
        trip_stats["min_auroc"] = min(trip_stats["min_auroc"], ev["flow"]["auroc"])
        w = ev["window_primary"]["all_victim8_36"]
        trip_stats["min_window_recall"] = min(trip_stats["min_window_recall"], w["window_recall"])
        trip_stats["max_window_fp"] = max(trip_stats["max_window_fp"], w["fp"])
        if bad(ev):
            trip_stats["n_bad"] += 1
            if len(trip_stats["bad_examples"]) < 5:
                trip_stats["bad_examples"].append({"seeds": [seeds[i] for i in comb], "auroc": ev["flow"]["auroc"], "window": w})
    quart_stats = {"n": 0, "n_bad": 0, "min_auroc": 1.0, "min_window_recall": 1.0, "max_window_fp": 0, "bad_examples": []}
    for comb in combinations(range(len(seeds)), 4):
        ev = ensemble_eval(list(comb), "mean")
        quart_stats["n"] += 1
        quart_stats["min_auroc"] = min(quart_stats["min_auroc"], ev["flow"]["auroc"])
        w = ev["window_primary"]["all_victim8_36"]
        quart_stats["min_window_recall"] = min(quart_stats["min_window_recall"], w["window_recall"])
        quart_stats["max_window_fp"] = max(quart_stats["max_window_fp"], w["fp"])
        if bad(ev):
            quart_stats["n_bad"] += 1
            if len(quart_stats["bad_examples"]) < 5:
                quart_stats["bad_examples"].append({"seeds": [seeds[i] for i in comb], "auroc": ev["flow"]["auroc"], "window": w})

    out = {
        "protocol": {
            "budget": "full",
            "seeds": seeds,
            "n_seeds": len(seeds),
            "note": "victim8 used for evaluation only; stability stress test of the existing protocol, no victim8 tuning.",
            "failure_definition": "AUROC < 0.9 on victim8 flow-level binary ranking",
        },
        "per_seed": per_seed,
        "n_failed_seeds": len(failed),
        "failed_seeds": failed,
        "failure_rate": float(len(failed) / len(seeds)),
        "ensembles": ensembles,
        "all_triples_mean": trip_stats,
        "all_quartets_mean": quart_stats,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[per-seed]")
    for r in per_seed:
        print(f"  seed {r['seed']:5d} AUROC={r['auroc']:.4f} AP={r['average_precision']:.4f} "
              f"recall@train1%={r['recall_at_train_calibrated_1pct']:.4f} "
              f"window={r['window_tp_fp_fn_tn']} failed={r['is_failed_seed']}")
    print(f"[failed] {failed} / {len(seeds)}")
    print("[ensembles]")
    for name, ev in ensembles.items():
        f, w = ev["flow"], ev["window_primary"]["all_victim8_36"]
        print(f"  {name:42s} AUROC={f['auroc']:.4f} recall={f['recall_at_train_calibrated_1pct']:.4f} "
              f"FPR={f['victim8_fpr']:.4f} window={w['tp']}/{w['fp']}/{w['fn']}/{w['tn']}")
    print("[triples]", {k: v for k, v in trip_stats.items() if k != "bad_examples"})
    print("[quartets]", {k: v for k, v in quart_stats.items() if k != "bad_examples"})
    print("[saved]", OUT)


if __name__ == "__main__":
    main()
