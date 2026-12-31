#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only evidence for 122B conclusions and the G3 preregistration draft."""
from __future__ import annotations
import hashlib, json
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/Users/polaris/项目/2027-thesis-network-anomaly")
REV = ROOT / "results/p2/m4b_no_service_122b_20261231_1500"
OUT = Path(__file__).resolve().parent
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEEDS = [42, 2027, 3407]
ARMS = ["G1", "G1_no_service", "G1_no_graph"]


def main():
    f = pd.read_csv(REV / "m4b_no_service_five_class_metrics.csv")
    q = f[f.scope == "per_seed_oof"].groupby(["arm", "class"])[["precision", "recall", "f1"]].mean().reset_index()
    q.to_csv(OUT / "five_class_means.csv", index=False)
    f1 = {a: {c: float(q[(q.arm == a) & (q["class"] == c)].iloc[0].f1) for c in CLASSES} for a in ARMS}
    f1_delta = {c: f1["G1"][c] - f1["G1_no_graph"][c] for c in CLASSES}
    decomp = {"macro_f1_means": {a: float(np.mean(list(f1[a].values()))) for a in ARMS},
              "delta_g1_minus_no_graph_per_class_f1": f1_delta,
              "delta_over_5_pp": {c: 100.0 * f1_delta[c] / 5.0 for c in CLASSES},
              "sum_delta_over_5": float(sum(f1_delta.values()) / 5.0),
              "note": "per-seed OOF mean F1; Macro-F1 mean = mean of 5 class F1s; delta decomposition is exact"}
    # key subgroups
    def mean_col(arm, col, scope="per_seed_oof"):
        m = pd.read_csv(REV / "m4b_no_service_main_table.csv")
        return float(m[(m.arm == arm) & (m.scope == scope) & (m.seed.astype(str) == "mean")].iloc[0][col])
    key = {"accuracy_mean": {a: mean_col(a, "accuracy") for a in ARMS},
           "macro_f1_mean": {a: mean_col(a, "macro_f1") for a in ARMS},
           "normal_fp_rate_mean": {a: mean_col(a, "normal_fp_rate") for a in ARMS},
           "anomaly_recall_mean": {a: mean_col(a, "anomaly_recall") for a in ARMS},
           "type_confusion_rate_mean": {a: mean_col(a, "type_confusion_rate") for a in ARMS},
           "webattack_precision": {a: float(q[(q.arm == a) & (q["class"] == "WebAttack")].iloc[0].precision) for a in ARMS},
           "bruteforce_recall": {a: float(q[(q.arm == a) & (q["class"] == "BruteForce")].iloc[0].recall) for a in ARMS},
           "fold_a_DOS_recall_mean": {a: mean_col(a, "DoS/DDoS_recall", "fold_a") for a in ARMS},
           "fold_b_SSH_recall_mean": {a: mean_col(a, "SSH_Patator_recall", "fold_b") for a in ARMS}}
    fe = pd.read_csv(REV / "m4b_no_service_fold_equal.csv")
    ge = pd.read_csv(REV / "m4b_no_service_group_equal.csv")
    key["fold_equal_macro_f1_mean"] = {a: float(fe[(fe.arm == a) & (fe.metric == "macro_f1")]["fold_equal_mean"].mean()) for a in ARMS}
    key["group_equal_macro_f1_mean"] = {a: float(ge[(ge.arm == a) & (ge.seed.astype(str) == "mean")].iloc[0].macro_f1) for a in ARMS}
    # bidirectional counts
    man = pd.read_csv(ROOT / "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz")
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int)
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    y = man["y"].to_numpy(dtype=int); folds = man["fold"].astype(str).to_numpy()
    def load(arm, seed):
        p = (REV / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet") if arm == "G1" \
            else (REV / "arch/predictions" / f"{arm}_seed_{seed}_oof.parquet")
        d = pd.read_parquet(p); d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
        return d.set_index(["session", "record"]).reindex(idx)["pred"].to_numpy(dtype=int)
    bid = {}
    for A, B in [("G1", "G1_no_graph"), ("G1", "G1_no_service")]:
        rows = []
        for c in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
            a_only = b_only = both = 0
            for seed in SEEDS:
                pa = load(A, seed); pb = load(B, seed)
                for fold in ("fold_a", "fold_b"):
                    mask = folds == fold
                    cm = mask if c == "ALL_CLASSES" else (mask & (y != 0) if c == "ALL_ATTACK" else mask & (y == CLASSES.index(c)))
                    oa = int(((pa == y) & (pb != y) & cm).sum()); ob = int(((pb == y) & (pa != y) & cm).sum())
                    a_only += int(oa > 0); b_only += int(ob > 0); both += int(oa > 0 and ob > 0)
            rows.append({"class": c, "cells_A_only": a_only, "cells_B_only": b_only,
                         "both_directions": both, "n_cells": 6})
        bid[f"{A}_vs_{B}"] = rows
    pd.DataFrame([{"pair": k, **r} for k, rows in bid.items() for r in rows]).to_csv(OUT / "bidirectional_cells.csv", index=False)
    # one-sided example
    pa = load("G1", 2027); pb = load("G1_no_graph", 2027); cm = (folds == "fold_a") & (y == 3)
    ex = {"cell": "2027/fold_a/BruteForce", "only_G1_correct": int(((pa == y) & (pb != y) & cm).sum()),
          "only_G1_no_graph_correct": int(((pb == y) & (pa != y) & cm).sum())}
    # four-way G1 vs no_service means for the 122A §6.1 correction
    ed = pd.read_csv(REV / "m4b_no_service_error_decomposition.csv")
    q2 = ed[(ed.scope == "per_seed_oof") & ed.true_class.isin(["ALL_ATTACK"])].mean(numeric_only=True)
    four = {"both_wrong_both_normal": float(q2["both_miss"]),
            "only_g1_miss_no_service_wrong_type": float(q2["only_g1_miss"]),
            "only_no_service_miss_g1_wrong_type": float(q2["only_g1_no_service_miss"]),
            "both_wrong_type": float(q2["both_wrong_type"]),
            "both_wrong_attack_sum": float(q2["both_wrong"]),
            "note": "G1 vs G1_no_service per-seed OOF ALL_ATTACK means across 3 seeds; both_wrong_both_normal is the largest category"}
    summary = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
               "source": "frozen 121 predictions/tables (copied unchanged into revision dir; no retraining)",
               "five_class_means": f1, "f1_decomposition": decomp, "key_subgroups": key,
               "bidirectional": bid, "one_sided_example": ex, "four_way_correction": four}
    (OUT / "evidence_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decomp_pp": {c: round(100*f1_delta[c]/5, 4) for c in CLASSES},
                      "sum_delta_over_5": round(decomp["sum_delta_over_5"], 6),
                      "bidirectional_G1_vs_NG": {r["class"]: r["both_directions"] for r in bid["G1_vs_G1_no_graph"]},
                      "example": ex, "four_way": four}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
