#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-A report tables: main 704,192, group-equal 148,278, extended 1,820,455,
per-fold per-class recall/normal-FP, and 2x2 interaction analysis (C0/C1/C4/M4A).

Reads frozen M3 saved OOF predictions for C0-GAT/C1-shuffle/C4-zero-service-attrs,
M4-A OOF predictions, preflight group assignment, M4-A extended coverage output
and 114B extended outputs. Writes only under the M4-A run directory.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M3 = ROOT / "results/p2/m3_20261230_1400"
RUN = ROOT / "results/p2/m4a_20261230_1640"
PRE = ROOT / "results/p2/m4_preflight_20261230_1608"
B114 = ROOT.parent / "毕设独立复核-114B"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
CONFIGS = ["C0-GAT", "C1-shuffle", "C4-zero-service-attrs", "M4A-zero-service-attrs-shuffle"]
SEEDS = [42, 2027, 3407]
CID = CONFIGS[-1]


def compute(y, p):
    n = len(y)
    cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5).astype(np.int64)
    row = cm.sum(1); col = cm.sum(0); diag = cm.diagonal()
    rec = np.divide(diag, row, out=np.zeros(5), where=row > 0)
    prec = np.divide(diag, col, out=np.zeros(5), where=col > 0)
    f1 = np.divide(2 * diag, row + col, out=np.zeros(5), where=(row + col) > 0)
    nfp = int(cm[0, 1:].sum())
    return {"n": int(n), "support": {CLASSES[i]: int(row[i]) for i in range(5)},
            "accuracy": float(diag.sum() / n), "macro_f1": float(f1.mean()),
            "worst_class_recall": float(rec.min()),
            "recall": {CLASSES[i]: float(rec[i]) for i in range(5)},
            "precision": {CLASSES[i]: float(prec[i]) for i in range(5)},
            "f1": {CLASSES[i]: float(f1[i]) for i in range(5)},
            "TP": {CLASSES[i]: int(diag[i]) for i in range(5)},
            "pred_count": {CLASSES[i]: int(col[i]) for i in range(5)},
            "zero_recall": {CLASSES[i]: bool(rec[i] == 0.0) for i in range(5)},
            "normal_fp_count": nfp,
            "normal_misclassification_rate": float(nfp / row[0]) if row[0] > 0 else float("nan")}


def main():
    man = pd.read_csv(M3 / "prepared/oof_manifest.csv.gz")
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int)
    man["fold"] = man.fold.astype(str); man["y"] = man.y.astype(int)
    man = man.sort_values("oof_order").reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    y = man.y.to_numpy()
    fold = man.fold.to_numpy()
    activity = man.activity.astype(str).to_numpy()
    masks = {"fold_a": fold == "fold_a", "fold_b": fold == "fold_b", "OOF": np.ones(len(man), bool)}
    ftp_mask = (fold == "fold_a") & (activity == "FTP-Patator")
    ssh_mask = (fold == "fold_b") & (activity == "SSH-Patator")

    preds = {}
    for cfg in CONFIGS:
        for seed in SEEDS:
            p = (RUN if cfg == CID else M3) / "predictions" / f"{cfg}_seed_{seed}_oof.parquet"
            d = pd.read_parquet(p, columns=["session", "record", "fold", "y", "pred"])
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
            d = d.set_index(["session", "record"]).reindex(idx)
            assert d.pred.notna().all() and (d.fold.astype(str).to_numpy() == fold).all() and (d.y.astype(int).to_numpy() == y).all(), (cfg, seed)
            preds[cfg, seed] = d.pred.to_numpy(dtype=np.int64)

    # ---------------- main 704,192 table
    rows, detail = [], {}
    for cfg in CONFIGS:
        for seed in SEEDS:
            p = preds[cfg, seed]
            for scope, mask in masks.items():
                mt = compute(y[mask], p[mask]); detail[f"{cfg}|{seed}|{scope}"] = mt
                ftp = ssh = None
                if scope == "fold_a":
                    ftp = mt["recall"]["BruteForce"]
                elif scope == "fold_b":
                    ssh = mt["recall"]["BruteForce"]
                else:
                    ftp = compute(y[ftp_mask], p[ftp_mask])["recall"]["BruteForce"]
                    ssh = compute(y[ssh_mask], p[ssh_mask])["recall"]["BruteForce"]
                zeros = [c for c in CLASSES if mt["zero_recall"][c]]
                rows.append(dict(candidate=cfg, aggregation="per_seed", seed=seed, scope=scope, n=mt["n"],
                                 accuracy=mt["accuracy"], macro_f1=mt["macro_f1"], worst_class_recall=mt["worst_class_recall"],
                                 **{f"support_{c.replace('/','_')}": mt["support"][c] for c in CLASSES},
                                 **{f"recall_{c.replace('/','_')}": mt["recall"][c] for c in CLASSES},
                                 **{f"precision_{c.replace('/','_')}": mt["precision"][c] for c in CLASSES},
                                 **{f"f1_{c.replace('/','_')}": mt["f1"][c] for c in CLASSES},
                                 FTP_Patator_recall=ftp, SSH_Patator_recall=ssh,
                                 DoS_DDoS_zero_recall=mt["zero_recall"]["DoS/DDoS"], BruteForce_zero_recall=mt["zero_recall"]["BruteForce"],
                                 Scan_zero_recall=mt["zero_recall"]["Scan"], WebAttack_zero_recall=mt["zero_recall"]["WebAttack"],
                                 Normal_zero_recall=mt["zero_recall"]["Normal"], zero_recall_classes=";".join(zeros) if zeros else "none",
                                 normal_fp_count=mt["normal_fp_count"], normal_misclassification_rate=mt["normal_misclassification_rate"]))
        for scope in ["fold_a", "fold_b", "OOF"]:
            sub = [r for r in rows if r["candidate"] == cfg and r["scope"] == scope and r["aggregation"] == "per_seed"]
            def mavg(col):
                vals = [r[col] for r in sub if r[col] is not None and r[col] != ""]
                return float(np.mean(vals)) if vals else None
            mt = detail[f"{cfg}|{SEEDS[0]}|{scope}"]
            rows.append(dict(candidate=cfg, aggregation="mean_of_3_seeds", seed="mean", scope=scope, n=mt["n"],
                             accuracy=mavg("accuracy"), macro_f1=mavg("macro_f1"), worst_class_recall=mavg("worst_class_recall"),
                             **{f"support_{c.replace('/','_')}": mt["support"][c] for c in CLASSES},
                             **{f"recall_{c.replace('/','_')}": mavg(f"recall_{c.replace('/','_')}") for c in CLASSES},
                             **{f"precision_{c.replace('/','_')}": mavg(f"precision_{c.replace('/','_')}") for c in CLASSES},
                             **{f"f1_{c.replace('/','_')}": mavg(f"f1_{c.replace('/','_')}") for c in CLASSES},
                             FTP_Patator_recall=mavg("FTP_Patator_recall"), SSH_Patator_recall=mavg("SSH_Patator_recall"),
                             DoS_DDoS_zero_recall="", BruteForce_zero_recall="", Scan_zero_recall="", WebAttack_zero_recall="", Normal_zero_recall="",
                             zero_recall_classes="", normal_fp_count=mavg("normal_fp_count"),
                             normal_misclassification_rate=mavg("normal_misclassification_rate"),
                             n_seeds_zero_recall_DoS_DDoS=int(sum(bool(r["DoS_DDoS_zero_recall"]) for r in sub)),
                             n_seeds_zero_recall_BruteForce=int(sum(bool(r["BruteForce_zero_recall"]) for r in sub))))
    main = pd.DataFrame(rows)
    main.to_csv(RUN / "m4a_main_table.csv", index=False)

    # per-fold per-class recall + normal FP CSV
    pc_rows = []
    for cfg in CONFIGS:
        for seed in SEEDS:
            for f in ["fold_a", "fold_b"]:
                mt = detail[f"{cfg}|{seed}|{f}"]
                for c in CLASSES:
                    pc_rows.append(dict(candidate=cfg, seed=seed, fold=f, **{"class": c}, support=mt["support"][c],
                                        precision=mt["precision"][c], recall=mt["recall"][c], f1=mt["f1"][c],
                                        zero_recall=mt["zero_recall"][c], normal_fp_count=mt["normal_fp_count"],
                                        normal_misclassification_rate=mt["normal_misclassification_rate"],
                                        accuracy=mt["accuracy"], macro_f1=mt["macro_f1"]))
    pd.DataFrame(pc_rows).to_csv(RUN / "m4a_per_fold_class_recall.csv", index=False)

    # ---------------- group-equal 148,278
    g = pd.read_parquet(PRE / "scoring/group_assign.parquet")
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)
    ga = man[["session", "record", "fold", "y"]].merge(g, on=["session", "record"], how="left", validate="1:1")
    assert len(ga) == len(man) and ga.group_id.notna().all() and (ga.fold == ga.fold_raw).all() and (ga.y == ga.y_raw).all()
    gid = ga.group_id.to_numpy().astype(np.int64); w = 1.0 / ga.group_size.to_numpy().astype(float); G = int(gid.max() + 1)
    assert len(np.unique(gid)) == 148278 and G == 148278

    def group_metrics(mask, p):
        yy, pp, ww, gg = y[mask], p[mask], w[mask], gid[mask]
        m = np.bincount(yy * 5 + pp, weights=ww, minlength=25).reshape(5, 5)
        row_sum = m.sum(1); col_sum = m.sum(0); diag = m.diagonal()
        rec = diag / np.maximum(row_sum, 1e-300)
        f1 = 2 * diag / np.maximum(row_sum + col_sum, 1e-300)
        pair = gg.astype(np.int64) * 5 + pp.astype(np.int64)
        uniq_pair = np.unique(pair)
        _, cnt = np.unique(uniq_pair // 5, return_counts=True)
        return {"n_flows": int(mask.sum()), "n_groups": int(len(np.unique(gg))), "macro_f1": float(f1.mean()),
                "accuracy": float(diag.sum() / ww.sum()), "recall": {CLASSES[i]: float(rec[i]) for i in range(5)},
                "zero_recall": {CLASSES[i]: bool(rec[i] == 0.0) for i in range(5)},
                "n_groups_multiple_predictions": int((cnt > 1).sum())}

    grows = []
    for cfg in CONFIGS:
        for seed in SEEDS:
            p = preds[cfg, seed]
            for scope, mask in masks.items():
                mt = group_metrics(mask, p)
                grows.append(dict(candidate=cfg, aggregation="per_seed", seed=seed, scope=scope, n_flows=mt["n_flows"], n_groups=mt["n_groups"],
                                  group_weighted_macro_f1=mt["macro_f1"], group_weighted_accuracy=mt["accuracy"],
                                  **{f"group_weighted_recall_{c.replace('/','_')}": mt["recall"][c] for c in CLASSES},
                                  DoS_DDoS_zero_recall=mt["zero_recall"]["DoS/DDoS"], BruteForce_zero_recall=mt["zero_recall"]["BruteForce"],
                                  n_groups_multiple_predictions=mt["n_groups_multiple_predictions"]))
        for scope in ["fold_a", "fold_b", "OOF"]:
            sub = [r for r in grows if r["candidate"] == cfg and r["scope"] == scope and r["aggregation"] == "per_seed"]
            def gavg(col):
                return float(np.mean([r[col] for r in sub]))
            mt = group_metrics(masks[scope], preds[cfg, SEEDS[0]])
            grows.append(dict(candidate=cfg, aggregation="mean_of_3_seeds", seed="mean", scope=scope, n_flows=mt["n_flows"], n_groups=mt["n_groups"],
                              group_weighted_macro_f1=gavg("group_weighted_macro_f1"), group_weighted_accuracy=gavg("group_weighted_accuracy"),
                              **{f"group_weighted_recall_{c.replace('/','_')}": gavg(f"group_weighted_recall_{c.replace('/','_')}") for c in CLASSES},
                              DoS_DDoS_zero_recall="", BruteForce_zero_recall="", n_groups_multiple_predictions=gavg("n_groups_multiple_predictions")))
    group = pd.DataFrame(grows)
    group.to_csv(RUN / "m4a_group_equal.csv", index=False)

    # ---------------- extended coverage four configs (C0/C1/C4 from 114B, M4A new)
    rows_ext = []
    comp = pd.read_csv(B114 / "comparisons.csv")  # C0, C1, C2, C0-MLP99 (not C4)
    cov = pd.read_csv(B114 / "coverage.csv")      # C4
    for cfg in ["C0-GAT", "C1-shuffle"]:
        for _, r in comp[comp.candidate == cfg].iterrows():
            rows_ext.append({"candidate": cfg, "aggregation": "per_seed", "seed": int(r["seed"]), "scope": r["scope"],
                             "n": int(r["n"]), "macro_f1": float(r["macro"]), "accuracy": float(r["acc"]),
                             "normal_fp_count": int(r["normal_fp"]), "normal_misclassification_rate": float(r["fpr"]),
                             "scan_recall": float(r["scan"]), "dos_recall": float(r["dos"]), "bruteforce_recall": float(r["bf"]), "webattack_recall": float(r["web"])})
    for _, r in cov.iterrows():
        rows_ext.append({"candidate": "C4-zero-service-attrs", "aggregation": "per_seed", "seed": int(r["seed"]), "scope": r["scope"],
                         "n": int(r["n"]), "macro_f1": float(r["macro"]), "accuracy": float(r["acc"]),
                         "normal_fp_count": int(r["normal_fp"]), "normal_misclassification_rate": float(r["fpr"]),
                         "scan_recall": float(r["scan"]), "dos_recall": float(r["dos"]), "bruteforce_recall": float(r["bf"]), "webattack_recall": float(r["web"])})
    ec = json.load(open(RUN / "extended_coverage.json"))
    for r in ec["rows"]:
        rows_ext.append({"candidate": CID, "aggregation": "per_seed", "seed": int(r["seed"]), "scope": r["scope"], "n": int(r["n"]),
                         "macro_f1": float(r["macro"]), "accuracy": float(r["acc"]), "normal_fp_count": int(r["normal_fp"]),
                         "normal_misclassification_rate": float(r["fpr"]), "scan_recall": float(r["scan"]), "dos_recall": float(r["dos"]),
                         "bruteforce_recall": float(r["bf"]), "webattack_recall": float(r["web"])})
    ext = pd.DataFrame(rows_ext)
    mean_rows = []
    for cfg in CONFIGS:
        for scope in ["original", "all_valid", "additional"]:
            sub = ext[(ext.candidate == cfg) & (ext.scope == scope) & (ext.aggregation == "per_seed")]
            assert len(sub) == 3, (cfg, scope, len(sub))
            mr = {"candidate": cfg, "aggregation": "mean_of_3_seeds", "seed": "mean", "scope": scope,
                  "n": int(sub.n.iloc[0])}
            for col in ["macro_f1", "accuracy", "normal_fp_count", "normal_misclassification_rate", "scan_recall", "dos_recall", "bruteforce_recall", "webattack_recall"]:
                mr[col] = float(sub[col].mean())
            mean_rows.append(mr)
    ext_all = pd.concat([ext, pd.DataFrame(mean_rows)], ignore_index=True)
    ext_all = ext_all.sort_values(["candidate", "scope", "aggregation", "seed"]).reset_index(drop=True)
    ext_all.to_csv(RUN / "m4a_extended_table.csv", index=False)

    # ---------------- 2x2 interaction analysis (same seed x fold)
    metric_map = {"macro_f1": "macro_f1", "accuracy": "accuracy", "DoS_recall": "DoS/DDoS",
                  "BF_recall": "BruteForce", "normal_FP_rate": "normal_misclassification_rate",
                  "normal_FP_count": "normal_fp_count"}

    def metric_val(mt, key):
        if key in ("macro_f1", "accuracy", "normal_fp_count", "normal_misclassification_rate"):
            return float(mt[key])
        return float(mt["recall"][key])
    cells = []
    for seed in SEEDS:
        for f in ["fold_a", "fold_b"]:
            vals = {cfg: detail[f"{cfg}|{seed}|{f}"] for cfg in CONFIGS}
            for mname, key in metric_map.items():
                v = {cfg: metric_val(vals[cfg], key) for cfg in CONFIGS}
                cells.append({"seed": seed, "fold": f, "metric": mname,
                              "C0": v["C0-GAT"], "C1": v["C1-shuffle"], "C4": v["C4-zero-service-attrs"], "M4A": v[CID],
                              "interaction": v[CID] - v["C4-zero-service-attrs"] - v["C1-shuffle"] + v["C0-GAT"],
                              "shuffle_effect_baseline": v["C1-shuffle"] - v["C0-GAT"],
                              "shuffle_effect_zero": v[CID] - v["C4-zero-service-attrs"],
                              "zero_effect_fixed": v["C4-zero-service-attrs"] - v["C0-GAT"],
                              "zero_effect_shuffle": v[CID] - v["C1-shuffle"],
                              "main_effect_shuffle": ((v["C1-shuffle"] - v["C0-GAT"]) + (v[CID] - v["C4-zero-service-attrs"])) / 2,
                              "main_effect_zero_attrs": ((v["C4-zero-service-attrs"] - v["C0-GAT"]) + (v[CID] - v["C1-shuffle"])) / 2})
            # FTP (fold_a) / SSH (fold_b) explicitly
            key = "FTP_Patator_recall" if f == "fold_a" else "SSH_Patator_recall"
            mname = "FTP_recall" if f == "fold_a" else "SSH_recall"
            v = {}
            for cfg in CONFIGS:
                rr = main[(main.candidate == cfg) & (main.aggregation == "per_seed") & (main.seed == seed) & (main.scope == f)].iloc[0]
                v[cfg] = float(rr[key])
            cells.append({"seed": seed, "fold": f, "metric": mname, "C0": v["C0-GAT"], "C1": v["C1-shuffle"], "C4": v["C4-zero-service-attrs"], "M4A": v[CID],
                          "interaction": v[CID] - v["C4-zero-service-attrs"] - v["C1-shuffle"] + v["C0-GAT"],
                          "shuffle_effect_baseline": v["C1-shuffle"] - v["C0-GAT"], "shuffle_effect_zero": v[CID] - v["C4-zero-service-attrs"],
                          "zero_effect_fixed": v["C4-zero-service-attrs"] - v["C0-GAT"], "zero_effect_shuffle": v[CID] - v["C1-shuffle"],
                          "main_effect_shuffle": ((v["C1-shuffle"] - v["C0-GAT"]) + (v[CID] - v["C4-zero-service-attrs"])) / 2,
                          "main_effect_zero_attrs": ((v["C4-zero-service-attrs"] - v["C0-GAT"]) + (v[CID] - v["C1-shuffle"])) / 2})
    cells_df = pd.DataFrame(cells)
    cells_df.to_csv(RUN / "m4a_interaction_cells.csv", index=False)
    # summaries: all 6 cells, fold_a, fold_b
    summaries = []
    for scope, sub in [("all_6_cells", cells_df), ("fold_a", cells_df[cells_df.fold == "fold_a"]), ("fold_b", cells_df[cells_df.fold == "fold_b"])]:
        for mname, sm in sub.groupby("metric", sort=False):
            summaries.append({"scope": scope, "metric": mname, "n_cells": len(sm),
                              **{c: float(sm[c].mean()) for c in ["C0", "C1", "C4", "M4A", "interaction", "shuffle_effect_baseline", "shuffle_effect_zero", "zero_effect_fixed", "zero_effect_shuffle", "main_effect_shuffle", "main_effect_zero_attrs"]}})
    inter = pd.DataFrame(summaries)
    inter.to_csv(RUN / "m4a_interaction_summary.csv", index=False)

    # ---------------- summary JSON
    tech = json.load(open(RUN / "technical_verification.json"))
    rm = json.load(open(RUN / "run_manifest.json"))
    ext_check = ec["checks"]
    summary = {
        "candidate": CID, "run_dir": str(RUN), "seeds": SEEDS, "configs": CONFIGS,
        "training": {"tasks": len(rm["tasks"]), "all_six_complete": rm.get("all_six_complete"),
                     "run_status": rm.get("status"), "sum_task_elapsed_wall_s": float(sum(t["elapsed_wall_s"] for t in rm["tasks"])),
                     "best_epochs": {f"{t['fold']}|{t['seed']}": t["best_epoch"] for t in rm["tasks"]},
                     "epochs_run": {f"{t['fold']}|{t['seed']}": t["epochs_run"] for t in rm["tasks"]},
                     "frozen_unchanged_after_training": rm.get("frozen_unchanged_after_training")},
        "technical_verification": {"all_passed": tech["all_passed"], "tasks": [{"fold": t["fold"], "seed": t["seed"], "passed": t["passed"], "max_abs_prob_diff": t["summary"]["max_abs_prob_diff"], "class_flips": t["summary"]["class_flips"]} for t in tech["tasks"]]},
        "main_704192": {cfg: {s: detail[f"{cfg}|{s}|OOF"] for s in SEEDS} for cfg in CONFIGS},
        "group_148278": {cfg: group[(group.candidate == cfg) & (group.aggregation == "mean_of_3_seeds") & (group.scope == "OOF")].iloc[0].to_dict() for cfg in CONFIGS},
        "extended_1820455": {cfg: ext_all[(ext_all.candidate == cfg) & (ext_all.aggregation == "mean_of_3_seeds") & (ext_all.scope == "all_valid")].iloc[0].to_dict() for cfg in CONFIGS},
        "extended_original_check": {"original_matched": ec["original_matched"], "flips": ec["original_flips_vs_saved"], "checks": ext_check},
        "interaction": inter.to_dict("records"),
        "evidence_boundary": "M3 ranking unchanged; M4-A is one new 2x2 cell (6 runs, all seeds reported); development 2-fold CV; early stopping used fold validation; extended/group tables same-source diagnostics, not independent validation or ranking.",
    }
    (RUN / "m4a_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", RUN / "m4a_main_table.csv", RUN / "m4a_group_equal.csv", RUN / "m4a_extended_table.csv", RUN / "m4a_interaction_cells.csv", RUN / "m4a_interaction_summary.csv", RUN / "m4a_summary.json")
    # compact console output for report
    print("\n=== MAIN MEAN OOF")
    print(main[(main.aggregation == "mean_of_3_seeds") & (main.scope == "OOF")][["candidate", "macro_f1", "accuracy", "recall_DoS_DDoS", "FTP_Patator_recall", "SSH_Patator_recall", "normal_fp_count", "normal_misclassification_rate", "n_seeds_zero_recall_DoS_DDoS", "n_seeds_zero_recall_BruteForce"]].to_string(index=False))
    print("\n=== PER-SEED MAIN FOLD")
    print(main[(main.aggregation == "per_seed") & (main.scope.isin(["fold_a", "fold_b"]))][["candidate", "seed", "scope", "macro_f1", "accuracy", "recall_DoS_DDoS", "recall_BruteForce", "normal_fp_count", "normal_misclassification_rate", "zero_recall_classes"]].to_string(index=False))
    print("\n=== GROUP MEAN OOF")
    print(group[(group.aggregation == "mean_of_3_seeds") & (group.scope == "OOF")][["candidate", "group_weighted_macro_f1", "group_weighted_accuracy"]].to_string(index=False))
    print("\n=== EXT MEAN")
    print(ext_all[(ext_all.aggregation == "mean_of_3_seeds")][["candidate", "scope", "macro_f1", "accuracy", "normal_misclassification_rate", "scan_recall", "dos_recall", "bruteforce_recall", "webattack_recall"]].to_string(index=False))
    print("\n=== INTERACTION all_6")
    print(inter[inter.scope == "all_6_cells"][["metric", "C0", "C1", "C4", "M4A", "interaction", "main_effect_shuffle", "main_effect_zero_attrs"]].to_string(index=False))
    print("\n=== INTERACTION fold_a/fold_b")
    print(inter[inter.scope.isin(["fold_a", "fold_b"])][["scope", "metric", "interaction", "main_effect_shuffle", "main_effect_zero_attrs"]].to_string(index=False))


if __name__ == "__main__":
    main()
