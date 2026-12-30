"""Build the three comparability tables and cross-check M3 / 114B evidence.

Main table (comparability_main.csv):
  all 15 M3 candidates x 3 seeds x {fold_a, fold_b, OOF}, computed from the
  frozen saved OOF predictions (no inference) joined to raw-derived row
  metadata: fold, label, activity, normal-FP counts, DoS/BF zero-recall flags.
  DoS recall, FTP-Patator (fold_a) / SSH-Patator (fold_b) recall, normal
  misclassification count/rate, per-class zero recall.

Extended table (comparability_extended.csv):
  114B's five configs on the independently verified 1,820,455 available
  five-class flows, copied from 114B coverage.csv/comparisons.csv (30
  inferences reused, NOT re-inferred), checked against the rebuilt denominator
  and against cross-scope arithmetic identities. Same-source development
  sensitivity diagnostic only.

Group table is written by verify_groups.py -> comparability_group.csv.

Outputs:
  comparability_main.csv
  comparability_extended.csv
  tables_verification.json
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
D114 = PROJECT.parent / "毕设独立复核-114B"
M3 = PROJECT / "results/p2/m3_20261230_1400"
PRED = M3 / "predictions"
AN = M3 / "analysis"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEEDS = [42, 2027, 3407]
FIVE = ["C0-GAT", "C1-shuffle", "C2-activity-equal", "C4-zero-service-attrs", "C0-MLP99"]
ALL15 = sorted(p.name for p in (PRED / "per_run").iterdir() if p.is_dir())
EXT = json.load(open(OUT / "extended_verification.json"))

raw = pd.read_parquet(OUT / "raw_old_rows.parquet")
assert len(raw) == 704192
raw = raw.sort_values(["session", "record"]).reset_index(drop=True)
fold = raw.fold_raw.to_numpy()
y = raw.y_raw.to_numpy()
activity = raw.activity.to_numpy()
idx = pd.MultiIndex.from_frame(raw[["session", "record"]])
MASKS = {
    "fold_a": fold == "fold_a",
    "fold_b": fold == "fold_b",
    "OOF": np.ones(len(raw), bool),
}
assert int((MASKS["fold_a"] & (activity == "FTP-Patator")).sum()) == 7936
assert int((MASKS["fold_b"] & (activity == "SSH-Patator")).sum()) == 5897
FTP_MASK = MASKS["fold_a"] & (activity == "FTP-Patator")
SSH_MASK = MASKS["fold_b"] & (activity == "SSH-Patator")


def compute(y_sub, p_sub):
    n = len(y_sub)
    cm = np.bincount(y_sub * 5 + p_sub, minlength=25).reshape(5, 5).astype(np.int64)
    row = cm.sum(1)
    col = cm.sum(0)
    diag = cm.diagonal()
    rec = np.divide(diag, row, out=np.zeros(5), where=row > 0)
    prec = np.divide(diag, col, out=np.zeros(5), where=col > 0)
    f1 = np.divide(2 * diag, row + col, out=np.zeros(5), where=(row + col) > 0)
    normal_fp = int(cm[0, 1:].sum())
    return {
        "n": int(n),
        "support": {CLASSES[i]: int(row[i]) for i in range(5)},
        "accuracy": float(diag.sum() / n),
        "macro_f1": float(f1.mean()),
        "worst_class_recall": float(rec.min()),
        "recall": {CLASSES[i]: float(rec[i]) for i in range(5)},
        "precision": {CLASSES[i]: float(prec[i]) for i in range(5)},
        "f1": {CLASSES[i]: float(f1[i]) for i in range(5)},
        "pred_count": {CLASSES[i]: int(col[i]) for i in range(5)},
        "TP": {CLASSES[i]: int(diag[i]) for i in range(5)},
        "zero_recall": {CLASSES[i]: bool(rec[i] == 0.0) for i in range(5)},
        "missing_support": {CLASSES[i]: bool(row[i] == 0) for i in range(5)},
        "normal_fp_count": normal_fp,
        "normal_misclassification_rate": float(normal_fp / row[0]) if row[0] > 0 else float("nan"),
    }


preds = {}
for cand in ALL15:
    for seed in SEEDS:
        o = pd.read_parquet(PRED / f"{cand}_seed_{seed}_oof.parquet", columns=["session", "record", "pred", "fold", "y"])
        o = o.set_index(["session", "record"]).reindex(idx)
        assert o.pred.notna().all() and (o.fold.to_numpy() == fold).all() and (o.y.to_numpy() == y).all()
        preds[cand, seed] = o.pred.to_numpy().astype(np.int64)

# ------------------------------------------------------------------ main table
main_rows = []
class_detail = {}
for cand in ALL15:
    for seed in SEEDS:
        pred = preds[cand, seed]
        for scope, mask in MASKS.items():
            mt = compute(y[mask], pred[mask])
            class_detail[f"{cand}|{seed}|{scope}"] = mt
            ftp_rec = ssh_rec = ""
            if scope == "fold_a":
                ftp_rec = mt["recall"]["BruteForce"]
            elif scope == "fold_b":
                ssh_rec = mt["recall"]["BruteForce"]
            else:
                mf = compute(y[FTP_MASK], pred[FTP_MASK])
                ms = compute(y[SSH_MASK], pred[SSH_MASK])
                ftp_rec = mf["recall"]["BruteForce"]
                ssh_rec = ms["recall"]["BruteForce"]
            zeros = [c for c in CLASSES if mt["zero_recall"][c]]
            main_rows.append(dict(
                candidate=cand, aggregation="per_seed", seed=seed, scope=scope,
                n=mt["n"],
                support_Normal=mt["support"]["Normal"], support_Scan=mt["support"]["Scan"],
                support_DoS_DDoS=mt["support"]["DoS/DDoS"], support_BruteForce=mt["support"]["BruteForce"],
                support_WebAttack=mt["support"]["WebAttack"],
                accuracy=mt["accuracy"], macro_f1=mt["macro_f1"],
                worst_class_recall=mt["worst_class_recall"],
                recall_Normal=mt["recall"]["Normal"], recall_Scan=mt["recall"]["Scan"],
                recall_DoS_DDoS=mt["recall"]["DoS/DDoS"], recall_BruteForce=mt["recall"]["BruteForce"],
                recall_WebAttack=mt["recall"]["WebAttack"],
                precision_DoS_DDoS=mt["precision"]["DoS/DDoS"],
                precision_BruteForce=mt["precision"]["BruteForce"],
                TP_DoS_DDoS=mt["TP"]["DoS/DDoS"], TP_BruteForce=mt["TP"]["BruteForce"],
                pred_count_DoS_DDoS=mt["pred_count"]["DoS/DDoS"],
                pred_count_BruteForce=mt["pred_count"]["BruteForce"],
                FTP_Patator_recall=ftp_rec, SSH_Patator_recall=ssh_rec,
                DoS_DDoS_zero_recall=mt["zero_recall"]["DoS/DDoS"],
                BruteForce_zero_recall=mt["zero_recall"]["BruteForce"],
                Scan_zero_recall=mt["zero_recall"]["Scan"],
                WebAttack_zero_recall=mt["zero_recall"]["WebAttack"],
                Normal_zero_recall=mt["zero_recall"]["Normal"],
                zero_recall_classes=";".join(zeros) if zeros else "none",
                normal_fp_count=mt["normal_fp_count"],
                normal_misclassification_rate=mt["normal_misclassification_rate"],
                n_seeds_zero_recall_DoS_DDoS="", n_seeds_zero_recall_BruteForce="",
            ))
    # mean rows for this candidate
    for scope in ["fold_a", "fold_b", "OOF"]:
        ms = [class_detail[f"{cand}|{s}|{scope}"] for s in SEEDS]
        # ftp/ssh means from per-seed rows
        sub = [r for r in main_rows if r["candidate"] == cand and r["scope"] == scope and r["aggregation"] == "per_seed"]
        def mean_col(col):
            vals = [r[col] for r in sub if r[col] != ""]
            return float(np.mean(vals)) if vals else ""
        main_rows.append(dict(
            candidate=cand, aggregation="mean_of_3_seeds", seed="mean", scope=scope,
            n=ms[0]["n"],
            support_Normal=ms[0]["support"]["Normal"], support_Scan=ms[0]["support"]["Scan"],
            support_DoS_DDoS=ms[0]["support"]["DoS/DDoS"], support_BruteForce=ms[0]["support"]["BruteForce"],
            support_WebAttack=ms[0]["support"]["WebAttack"],
            accuracy=float(np.mean([m["accuracy"] for m in ms])),
            macro_f1=float(np.mean([m["macro_f1"] for m in ms])),
            worst_class_recall=float(np.mean([m["worst_class_recall"] for m in ms])),
            recall_Normal=float(np.mean([m["recall"]["Normal"] for m in ms])),
            recall_Scan=float(np.mean([m["recall"]["Scan"] for m in ms])),
            recall_DoS_DDoS=float(np.mean([m["recall"]["DoS/DDoS"] for m in ms])),
            recall_BruteForce=float(np.mean([m["recall"]["BruteForce"] for m in ms])),
            recall_WebAttack=float(np.mean([m["recall"]["WebAttack"] for m in ms])),
            precision_DoS_DDoS=float(np.mean([m["precision"]["DoS/DDoS"] for m in ms])),
            precision_BruteForce=float(np.mean([m["precision"]["BruteForce"] for m in ms])),
            TP_DoS_DDoS=float(np.mean([m["TP"]["DoS/DDoS"] for m in ms])),
            TP_BruteForce=float(np.mean([m["TP"]["BruteForce"] for m in ms])),
            pred_count_DoS_DDoS=float(np.mean([m["pred_count"]["DoS/DDoS"] for m in ms])),
            pred_count_BruteForce=float(np.mean([m["pred_count"]["BruteForce"] for m in ms])),
            FTP_Patator_recall=mean_col("FTP_Patator_recall"),
            SSH_Patator_recall=mean_col("SSH_Patator_recall"),
            DoS_DDoS_zero_recall="", BruteForce_zero_recall="",
            Scan_zero_recall="", WebAttack_zero_recall="", Normal_zero_recall="",
            zero_recall_classes="",
            normal_fp_count=float(np.mean([m["normal_fp_count"] for m in ms])),
            normal_misclassification_rate=float(np.mean([m["normal_misclassification_rate"] for m in ms])),
            n_seeds_zero_recall_DoS_DDoS=int(sum(m["zero_recall"]["DoS/DDoS"] for m in ms)),
            n_seeds_zero_recall_BruteForce=int(sum(m["zero_recall"]["BruteForce"] for m in ms)),
        ))
    print("main computed", cand, flush=True)

main = pd.DataFrame(main_rows)
main.to_csv(OUT / "comparability_main.csv", index=False)

# ------------------------------------------------------- cross-check M3 analysis
m3_checks = {}
main_seed = main[main.aggregation == "per_seed"].copy()
num_tol = 1e-9
mismatch_log = []


def compare_frames(left, right, key, cols, label, tol=num_tol):
    m = left.merge(right, on=key, how="outer", suffixes=("_ours", "_m3"), indicator=True, validate="1:1")
    bad = []
    maxdiff = {}
    for c in cols:
        a = m[f"{c}_ours"]
        b = m[f"{c}_m3"]
        if a.dtype == bool or b.dtype == bool or a.dtype == object or b.dtype == object:
            neq = ~(a.astype(str) == b.astype(str))
            if neq.any():
                for _, r in m[neq].iterrows():
                    bad.append({"candidate": r.candidate, "seed": r.seed, "scope": r.get("scope", r.get("fold")),
                                "field": c, "ours": r[f"{c}_ours"], "m3": r[f"{c}_m3"]})
        else:
            diff = (a - b).abs()
            maxdiff[c] = float(diff.max()) if diff.notna().any() else 0.0
            if (diff > tol).any():
                for _, r in m[diff > tol].iterrows():
                    bad.append({"candidate": r.candidate, "seed": r.seed, "scope": r.get("scope", r.get("fold")),
                                "field": c, "ours": r[f"{c}_ours"], "m3": r[f"{c}_m3"]})
    merge_bad = int((m._merge != "both").sum())
    return {"rows_ours": len(left), "rows_m3": len(right), "rows_merged": int((m._merge == "both").sum()),
            "merge_mismatches": merge_bad, "max_abs_diff": maxdiff,
            "n_mismatch_fields": len(bad), "mismatches": bad[:50], "match": len(bad) == 0 and merge_bad == 0}


# 1) per_seed_fold_summary (folds only)
pfs = pd.read_csv(AN / "per_seed_fold_summary.csv")
ours = main_seed[main_seed.scope.isin(["fold_a", "fold_b"])][
    ["candidate", "seed", "scope", "n", "accuracy", "macro_f1", "worst_class_recall"]].copy()
m3 = pfs.rename(columns={"fold": "scope"})[
    ["candidate", "seed", "scope", "n", "accuracy", "macro_f1_fixed5", "worst_class_recall"]].rename(columns={"macro_f1_fixed5": "macro_f1"})
m3_checks["per_seed_fold_summary"] = compare_frames(ours, m3, ["candidate", "seed", "scope"],
                                                    ["n", "accuracy", "macro_f1", "worst_class_recall"], "per_seed_fold_summary")

# 2) per_seed_fold_class_metrics (folds only)
ours_rows = []
for cand in ALL15:
    for seed in SEEDS:
        for scope in ["fold_a", "fold_b"]:
            mt = class_detail[f"{cand}|{seed}|{scope}"]
            for c in CLASSES:
                ours_rows.append({
                    "candidate": cand, "seed": seed, "scope": scope, "class": c,
                    "support": mt["support"][c], "precision": mt["precision"][c],
                    "recall": mt["recall"][c], "f1": mt["f1"][c],
                    "pred_count": mt["pred_count"][c],
                    "pred_share": mt["pred_count"][c] / mt["n"],
                    "whole_class_miss": mt["zero_recall"][c],
                    "missing_support": mt["missing_support"][c],
                })
ocm = pd.DataFrame(ours_rows)
mcm = pd.read_csv(AN / "per_seed_fold_class_metrics.csv").rename(columns={"fold": "scope"})
m3_checks["per_seed_fold_class_metrics"] = compare_frames(
    ocm, mcm, ["candidate", "seed", "scope", "class"],
    ["support", "precision", "recall", "f1", "pred_count", "pred_share", "whole_class_miss", "missing_support"],
    "per_seed_fold_class_metrics")

# 3) class_miss_flags (fold_a, fold_b, OOF)
ours_rows = []
for cand in ALL15:
    for seed in SEEDS:
        for scope in ["fold_a", "fold_b", "OOF"]:
            mt = class_detail[f"{cand}|{seed}|{scope}"]
            for c in CLASSES:
                ours_rows.append({
                    "candidate": cand, "seed": seed, "scope": scope, "class": c,
                    "support": mt["support"][c], "recall": mt["recall"][c],
                    "pred_count": mt["pred_count"][c],
                    "whole_class_miss": mt["zero_recall"][c],
                    "missing_support": mt["missing_support"][c],
                })
ocf = pd.DataFrame(ours_rows)
mcf = pd.read_csv(AN / "class_miss_flags.csv")
m3_checks["class_miss_flags"] = compare_frames(
    ocf, mcf, ["candidate", "seed", "scope", "class"],
    ["support", "recall", "pred_count", "whole_class_miss", "missing_support"], "class_miss_flags")
zero_with_preds = ocf[(ocf.recall == 0) & (ocf.pred_count > 0)][
    ["candidate", "seed", "scope", "class", "pred_count"]].to_dict(orient="records")
m3_checks["zero_recall_rows"] = int((ocf.recall == 0).sum())
m3_checks["whole_class_miss_true_rows"] = int(ocf.whole_class_miss.sum())
m3_checks["zero_recall_with_nonzero_pred_count"] = zero_with_preds
m3_checks["whole_class_miss_equals_zero_recall"] = bool(
    (ocf.whole_class_miss == (ocf.recall == 0)).all())

# 3b) normal-FP count/rate identity from M3 Normal support+recall (all scopes)
normal_ours = []
for cand in ALL15:
    for seed in SEEDS:
        for scope in ["fold_a", "fold_b", "OOF"]:
            mt = class_detail[f"{cand}|{seed}|{scope}"]
            normal_ours.append({"candidate": cand, "seed": seed, "scope": scope,
                                "normal_support": mt["support"]["Normal"],
                                "normal_fp_count": mt["normal_fp_count"],
                                "normal_rate": mt["normal_misclassification_rate"]})
no_ = pd.DataFrame(normal_ours)
nm_ = mcf[mcf["class"] == "Normal"][["candidate", "seed", "scope", "support", "recall"]].copy()
nm_["expected_fp"] = nm_.support - nm_.recall * nm_.support
nm_["expected_rate"] = 1.0 - nm_.recall
nmg = no_.merge(nm_, on=["candidate", "seed", "scope"], how="outer", validate="1:1", suffixes=("_ours", "_m3"))
nfp_bad = []
for _, r in nmg.iterrows():
    if abs(r.normal_fp_count - r.expected_fp) > 1e-6 or abs(r.normal_rate - r.expected_rate) > 1e-9:
        nfp_bad.append({"candidate": r.candidate, "seed": r.seed, "scope": r.scope,
                        "ours_fp": r.normal_fp_count, "expected_fp": r.expected_fp,
                        "ours_rate": r.normal_rate, "expected_rate": r.expected_rate})
m3_checks["normal_fp_from_m3_support_recall"] = {
    "rows_compared": int(len(nmg)), "n_mismatches": len(nfp_bad), "mismatches": nfp_bad[:50],
    "match": len(nfp_bad) == 0,
}

# 4) dos_bf_analysis
dba = pd.read_csv(AN / "dos_bf_analysis.csv")
dba_rows = dba.set_index(["candidate", "seed", "class"])
bad = []
maxdiff = {}
for cand in ALL15:
    for seed in SEEDS:
        for c in ["DoS/DDoS", "BruteForce"]:
            mt_a = class_detail[f"{cand}|{seed}|fold_a"]
            mt_b = class_detail[f"{cand}|{seed}|fold_b"]
            mt_o = class_detail[f"{cand}|{seed}|OOF"]
            exp = {
                "fold_a_support": mt_a["support"][c], "fold_a_recall": mt_a["recall"][c],
                "fold_a_precision": mt_a["precision"][c], "fold_a_f1": mt_a["f1"][c],
                "fold_b_support": mt_b["support"][c], "fold_b_recall": mt_b["recall"][c],
                "fold_b_precision": mt_b["precision"][c], "fold_b_f1": mt_b["f1"][c],
                "oof_support": mt_o["support"][c], "oof_recall": mt_o["recall"][c],
                "oof_precision": mt_o["precision"][c], "oof_f1": mt_o["f1"][c],
                "fold_a_whole_class_miss": mt_a["zero_recall"][c],
                "fold_b_whole_class_miss": mt_b["zero_recall"][c],
                "oof_whole_class_miss": mt_o["zero_recall"][c],
            }
            row = dba_rows.loc[(cand, seed, c)]
            for k, v in exp.items():
                rv = row[k]
                if isinstance(v, bool) or isinstance(rv, (bool, np.bool_)):
                    if bool(v) != bool(rv):
                        bad.append({"candidate": cand, "seed": seed, "class": c, "field": k, "ours": v, "m3": rv})
                else:
                    d = abs(float(v) - float(rv))
                    maxdiff[k] = max(maxdiff.get(k, 0.0), d)
                    if d > num_tol:
                        bad.append({"candidate": cand, "seed": seed, "class": c, "field": k, "ours": v, "m3": rv})
m3_checks["dos_bf_analysis"] = {"rows_m3": len(dba), "rows_compared": 90, "max_abs_diff": maxdiff,
                                "n_mismatch_fields": len(bad), "mismatches": bad[:50], "match": len(bad) == 0}

# 5) selection.json means / zero-recall seeds (OOF)
sel = json.load(open(M3 / "selection.json"))
sel_entries = {e["candidate"]: e for e in sel["eligible"] + sel["ineligible"]}
sel_bad = []
sel_maxdiff = {}
for cand in ALL15:
    sub = main_seed[(main_seed.candidate == cand) & (main_seed.scope == "OOF")].set_index("seed")
    mean_macro = float(sub.macro_f1.mean())
    worst_macro = float(sub.macro_f1.min())
    mean_dos = float(sub.recall_DoS_DDoS.mean())
    mean_bf = float(sub.recall_BruteForce.mean())
    zero_dos = sorted(int(s) for s in sub.index[sub.recall_DoS_DDoS == 0])
    zero_bf = sorted(int(s) for s in sub.index[sub.recall_BruteForce == 0])
    e = sel_entries[cand]
    expected = {
        "mean_macro_f1_fixed5": mean_macro, "worst_seed_macro_f1_fixed5": worst_macro,
        "mean_recall_DoS_DDoS": mean_dos, "mean_recall_BruteForce": mean_bf,
    }
    for k, v in expected.items():
        d = abs(v - float(e[k]))
        sel_maxdiff[k] = max(sel_maxdiff.get(k, 0.0), d)
        if d > num_tol:
            sel_bad.append({"candidate": cand, "field": k, "ours": v, "selection": e[k]})
    for k, ours_l in [("zero_recall_seeds_DoS_DDoS", zero_dos), ("zero_recall_seeds_BruteForce", zero_bf)]:
        rep = sorted(int(s) for s in e[k])
        if rep != ours_l:
            sel_bad.append({"candidate": cand, "field": k, "ours": ours_l, "selection": rep})
m3_checks["selection_means_and_zero_seeds"] = {
    "candidates_compared": 15, "max_abs_diff": sel_maxdiff, "n_mismatches": len(sel_bad),
    "mismatches": sel_bad, "match": len(sel_bad) == 0,
    "selection_winner": sel.get("winner"), "selection_baseline": sel.get("baseline_id"),
}

# 6) summary.json aggregate scalars
summ = json.load(open(M3 / "summary.json"))
sum_bad = []
sum_maxdiff = {}
for cand in ALL15:
    sub = main_seed[(main_seed.candidate == cand) & (main_seed.scope == "OOF")]
    sc = summ["candidates"][cand]["aggregate"]["scalars"]
    checks = {
        "accuracy": (float(sub.accuracy.mean()), float(sc["accuracy"]["mean"]), float(sub.accuracy.min()), float(sc["accuracy"]["worst"])),
        "macro_f1_fixed5": (float(sub.macro_f1.mean()), float(sc["macro_f1_fixed5"]["mean"]), float(sub.macro_f1.min()), float(sc["macro_f1_fixed5"]["worst"])),
    }
    for k, (mm, sm, mw, sw) in checks.items():
        for tag, a, b in [("mean", mm, sm), ("worst", mw, sw)]:
            d = abs(a - b)
            sum_maxdiff[f"{k}.{tag}"] = max(sum_maxdiff.get(f"{k}.{tag}", 0.0), d)
            if d > num_tol:
                sum_bad.append({"candidate": cand, "field": f"{k}.{tag}", "ours": a, "summary": b})
m3_checks["summary_aggregate"] = {"candidates_compared": 15, "max_abs_diff": sum_maxdiff,
                                  "n_mismatches": len(sum_bad), "mismatches": sum_bad, "match": len(sum_bad) == 0}

# ---------------------------------------------------------- 114B evidence audit
hashes_1148 = {}
for line in (D114 / "checksums.txt").read_text().splitlines():
    h, f = line.split(None, 1)
    hashes_1148[f.strip()] = h
hash_checks = {}
for f in ["coverage.csv", "comparisons.csv", "diagnose.txt", "full.txt", "full.py", "compare.py",
          "diagnose.py", "epochs.csv", "114B-全项目独立审查与决策修订.md"]:
    h = hashlib.sha256((D114 / f).read_bytes()).hexdigest()
    hash_checks[f] = {"sha256": h, "matches_checksums": hashes_1148.get(f) == h}
hash_checks_ok = all(v["matches_checksums"] for v in hash_checks.values())

cov = pd.read_csv(D114 / "coverage.csv")
cmp_ = pd.read_csv(D114 / "comparisons.csv")
cov["candidate"] = "C4-zero-service-attrs"
ext = pd.concat([cov, cmp_], ignore_index=True)
ext["candidate"] = ext["candidate"].astype(str)
ext_cols = ["candidate", "scope", "seed", "n", "acc", "macro", "normal", "normal_fp", "fpr", "scan", "dos", "bf", "web"]
assert set(ext.columns) == set(ext_cols), list(ext.columns)
assert len(ext) == 45 and set(ext.candidate) == set(FIVE)
assert set(ext.scope) == {"original", "all_valid", "additional"}

# original rows of 114B vs our recomputation from saved predictions
main_oof_cmp = main_seed[(main_seed.scope == "OOF") & (main_seed.candidate.isin(FIVE))].copy()
main_oof_cmp["seed"] = main_oof_cmp["seed"].astype(int)
orig_cmp = ext[ext.scope == "original"].merge(
    main_oof_cmp[["candidate", "seed", "n", "accuracy", "macro_f1", "recall_Scan",
                  "recall_DoS_DDoS", "recall_BruteForce", "recall_WebAttack",
                  "normal_fp_count", "normal_misclassification_rate"]],
    on=["candidate", "seed"], how="outer", validate="1:1", suffixes=("_114b", "_ours"), indicator=True)
orig_pairs = [("acc", "accuracy"), ("macro", "macro_f1"), ("normal", None), ("normal_fp", "normal_fp_count"),
              ("fpr", "normal_misclassification_rate"), ("scan", "recall_Scan"), ("dos", "recall_DoS_DDoS"),
              ("bf", "recall_BruteForce"), ("web", "recall_WebAttack"), ("n", "n")]
orig_maxdiff = {}
orig_bad = []
for a, b in orig_pairs:
    if b is None:
        continue
    if a == "n":
        left, right = orig_cmp["n_114b"], orig_cmp["n_ours"]
    else:
        left, right = orig_cmp[a], orig_cmp[b]
    d = (left - right).abs()
    orig_maxdiff[f"{a}_vs_{b}"] = float(d.max())
    if (d > num_tol).any():
        orig_bad.append({"field": a, "max_diff": float(d.max())})
# normal support equals support_Normal; check via raw
orig_cmp["normal_support_ours"] = orig_cmp.candidate.map(
    {"C4-zero-service-attrs": 347698, "C1-shuffle": 347698, "C2-activity-equal": 347698,
     "C0-MLP99": 347698, "C0-GAT": 347698})
orig_normal_ok = bool((orig_cmp["normal"] == 347698).all())
orig_check = {"rows_compared": int(len(orig_cmp)), "merge_ok": bool((orig_cmp._merge == "both").all()),
              "max_abs_diff": orig_maxdiff, "n_mismatches": len(orig_bad), "mismatches": orig_bad,
              "normal_support_rows_347698": orig_normal_ok,
              "match": len(orig_bad) == 0 and bool((orig_cmp._merge == "both").all()) and orig_normal_ok}

# extended internal identities
SUP_O = np.array([EXT["classes"]["original"][c] for c in CLASSES], dtype=float)
SUP_A = np.array([EXT["classes"]["additional"][c] for c in CLASSES], dtype=float)
SUP_ALL = SUP_O + SUP_A
assert list(SUP_O.astype(int)) == [347698, 36269, 304275, 13833, 2117]
assert list(SUP_A.astype(int)) == [917125, 122661, 76412, 2, 63]
assert list(SUP_ALL.astype(int)) == [1264823, 158930, 380687, 13835, 2180]
N_O, N_A = 704192, 1116263
N_ALL = 1820455
ident_maxdiff = {}
ident_bad = []
for cand in FIVE:
    for seed in SEEDS:
        eo = ext[(ext.candidate == cand) & (ext.seed == seed)].set_index("scope")
        o, a, al = eo.loc["original"], eo.loc["additional"], eo.loc["all_valid"]
        checks = {"n_identity": abs(((o.n + a.n) - al.n)), "n_all_expected": abs(al.n - N_ALL),
                  "n_orig_expected": abs(o.n - N_O), "n_add_expected": abs(a.n - N_A),
                  "normal_identity": abs((o.normal + a.normal) - al.normal),
                  "normal_fp_identity": abs((o.normal_fp + a.normal_fp) - al.normal_fp),
                  "acc_identity": abs(((o.acc * o.n + a.acc * a.n) / al.n) - al.acc),
                  "fpr_identity": abs((al.normal_fp / al.normal) - al.fpr)}
        rec_cols = {"Normal": "fpr", "Scan": "scan", "DoS/DDoS": "dos", "BruteForce": "bf", "WebAttack": "web"}
        for i, c in enumerate(CLASSES):
            if c == "Normal":
                r_all = 1.0 - al["fpr"]
                r_o = 1.0 - o["fpr"]
                r_a = 1.0 - a["fpr"]
            else:
                r_all, r_o, r_a = al[rec_cols[c]], o[rec_cols[c]], a[rec_cols[c]]
            checks[f"recall_identity_{c}"] = abs(((r_o * SUP_O[i] + r_a * SUP_A[i]) / SUP_ALL[i]) - r_all)
        for k, v in checks.items():
            ident_maxdiff[k] = max(ident_maxdiff.get(k, 0.0), float(v))
            if v > 1e-9 and k not in ("n_all_expected", "n_orig_expected", "n_add_expected"):
                ident_bad.append({"candidate": cand, "seed": seed, "field": k, "abs_diff": float(v)})
            elif k in ("n_all_expected", "n_orig_expected", "n_add_expected") and v > 0:
                ident_bad.append({"candidate": cand, "seed": seed, "field": k, "abs_diff": float(v)})
ident_check = {"max_abs_diff": ident_maxdiff, "n_mismatches": len(ident_bad), "mismatches": ident_bad[:50],
               "match": len(ident_bad) == 0}

# report table parsing
report_text = (D114 / "114B-全项目独立审查与决策修订.md").read_text()
label_map = {"C4 服务属性置零": "C4-zero-service-attrs", "C1 打乱训练图": "C1-shuffle",
             "C2 活动等权": "C2-activity-equal", "C0 MLP99": "C0-MLP99", "C0 GAT": "C0-GAT"}
report_table = {}
for line in report_text.splitlines():
    m = re.match(r"^\| (C4 服务属性置零|C1 打乱训练图|C2 活动等权|C0 MLP99|C0 GAT) \| (.+) \|$", line)
    if m:
        vals = [v.strip() for v in m.group(2).split("|")]
        report_table[label_map[m.group(1)]] = {
            "original_macro": float(vals[0]), "extended_macro": float(vals[1]),
            "accuracy_pct": float(vals[2].rstrip("%")), "fpr_pct": float(vals[3].rstrip("%")),
            "scan_pct": float(vals[4].rstrip("%")), "dos_pct": float(vals[5].rstrip("%")),
        }

ext_means = {}
for cand in FIVE:
    al = ext[(ext.candidate == cand) & (ext.scope == "all_valid")]
    o = ext[(ext.candidate == cand) & (ext.scope == "original")]
    ad = ext[(ext.candidate == cand) & (ext.scope == "additional")]
    ours_orig = main_seed[(main_seed.candidate == cand) & (main_seed.scope == "OOF")]
    ext_means[cand] = {
        "original_macro": float(ours_orig.macro_f1.mean()),
        "extended_macro": float(al.macro.mean()),
        "additional_macro": float(ad.macro.mean()),
        "original_accuracy": float(ours_orig.accuracy.mean()),
        "extended_accuracy": float(al.acc.mean()),
        "additional_accuracy": float(ad.acc.mean()),
        "original_fpr": float(ours_orig.normal_misclassification_rate.mean()),
        "extended_fpr": float(al.fpr.mean()),
        "additional_fpr": float(ad.fpr.mean()),
        "extended_scan": float(al.scan.mean()),
        "additional_scan": float(ad.scan.mean()),
        "extended_dos": float(al.dos.mean()),
        "additional_dos": float(ad.dos.mean()),
        "extended_bf": float(al.bf.mean()),
        "extended_web": float(al.web.mean()),
        "per_seed_extended_macro": {int(r.seed): float(r.macro) for r in al.itertuples()},
        "per_seed_original_macro": {int(r.seed): float(r.macro_f1) for r in ours_orig.itertuples()},
    }

report_checks = {}
report_mismatches = []
for cand, rt in report_table.items():
    em = ext_means[cand]
    comp = {
        "original_macro": (rt["original_macro"], em["original_macro"], 4),
        "extended_macro": (rt["extended_macro"], em["extended_macro"], 4),
        "accuracy_pct": (rt["accuracy_pct"], em["extended_accuracy"] * 100, 2),
        "fpr_pct": (rt["fpr_pct"], em["extended_fpr"] * 100, 2),
        "scan_pct": (rt["scan_pct"], em["extended_scan"] * 100, 2),
        "dos_pct": (rt["dos_pct"], em["extended_dos"] * 100, 2),
    }
    for field, (rep, ours, nd) in comp.items():
        tol = 0.5 * 10 ** (-nd) + 1e-9
        if abs(rep - round(ours, nd)) > tol:
            report_mismatches.append({"candidate": cand, "field": field, "reported": rep,
                                      "computed_all_valid": ours, "rounded": round(ours, nd),
                                      "additional_only_reference": {
                                          "scan_pct": round(em["additional_scan"] * 100, 2),
                                          "dos_pct": round(em["additional_dos"] * 100, 2),
                                          "accuracy_pct": round(em["additional_accuracy"] * 100, 2),
                                          "fpr_pct": round(em["additional_fpr"] * 100, 2),
                                          "macro": round(em["additional_macro"], 4),
                                      }.get(field)})
    report_checks[cand] = {"reported": rt, "computed": {k: round(v, 6) for k, v in em.items() if isinstance(v, float)}}

# claims check
claims = {
    "original_coverage_ratio_38_68pct": {"computed": 704192 / 1820455, "reported_pct": 38.68,
                                          "match": abs(round(704192 / 1820455 * 100, 2) - 38.68) < 1e-9},
    "C4_macro_drop_0_0989": {"computed": ext_means["C4-zero-service-attrs"]["original_macro"] - ext_means["C4-zero-service-attrs"]["extended_macro"],
                              "match": abs(round(ext_means["C4-zero-service-attrs"]["original_macro"] - ext_means["C4-zero-service-attrs"]["extended_macro"], 4) - 0.0989) < 1e-9},
    "C4_accuracy_orig_89_17_ext_91_13": {
        "computed": [round(ext_means["C4-zero-service-attrs"]["original_accuracy"] * 100, 2),
                     round(ext_means["C4-zero-service-attrs"]["extended_accuracy"] * 100, 2)],
        "match": round(ext_means["C4-zero-service-attrs"]["original_accuracy"] * 100, 2) == 89.17 and round(ext_means["C4-zero-service-attrs"]["extended_accuracy"] * 100, 2) == 91.13},
    "C4_fpr_orig_0_853_ext_1_766": {
        "computed": [round(ext_means["C4-zero-service-attrs"]["original_fpr"] * 100, 3),
                     round(ext_means["C4-zero-service-attrs"]["extended_fpr"] * 100, 3)],
        "match": round(ext_means["C4-zero-service-attrs"]["original_fpr"] * 100, 3) == 0.853 and round(ext_means["C4-zero-service-attrs"]["extended_fpr"] * 100, 3) == 1.766},
    "C4_C1_gap_0_0530_to_0_0060": {
        "computed": [ext_means["C4-zero-service-attrs"]["original_macro"] - ext_means["C1-shuffle"]["original_macro"],
                     ext_means["C4-zero-service-attrs"]["extended_macro"] - ext_means["C1-shuffle"]["extended_macro"]],
        "match": abs(round(ext_means["C4-zero-service-attrs"]["original_macro"] - ext_means["C1-shuffle"]["original_macro"], 4) - 0.0530) < 1e-9 and abs(round(ext_means["C4-zero-service-attrs"]["extended_macro"] - ext_means["C1-shuffle"]["extended_macro"], 4) - 0.0060) < 1e-9},
    "C4_C1_per_seed_extended": {
        "C4": ext_means["C4-zero-service-attrs"]["per_seed_extended_macro"],
        "C1": ext_means["C1-shuffle"]["per_seed_extended_macro"],
        "match": all(abs(round(ext_means["C4-zero-service-attrs"]["per_seed_extended_macro"][s], 4) - v) < 1e-9
                     for s, v in zip([42, 2027, 3407], [0.5526, 0.8833, 0.7996]))
                 and all(abs(round(ext_means["C1-shuffle"]["per_seed_extended_macro"][s], 4) - v) < 1e-9
                         for s, v in zip([42, 2027, 3407], [0.6977, 0.6760, 0.8438])),
    },
    "C4_only_one_seed_beats_C1_extended": {
        "per_seed_C4_gt_C1": {s: bool(ext_means["C4-zero-service-attrs"]["per_seed_extended_macro"][s] > ext_means["C1-shuffle"]["per_seed_extended_macro"][s]) for s in SEEDS},
        "n_seeds_C4_gt_C1": int(sum(ext_means["C4-zero-service-attrs"]["per_seed_extended_macro"][s] > ext_means["C1-shuffle"]["per_seed_extended_macro"][s] for s in SEEDS)),
    },
    "additional_bruteforce_two": {k: EXT["classes"]["additional"][k] for k in ["BruteForce"]},
    "additional_bf_fold_split": EXT["fold_x_class"]["additional"]["fold_a"]["BruteForce"] + EXT["fold_x_class"]["additional"]["fold_b"]["BruteForce"],
}

# diagnose.txt expanded-by-seed pivot
diag = (D114 / "diagnose.txt").read_text()
piv = {}
for m in re.finditer(r"^(C0-GAT|C0-MLP99|C1-shuffle|C2-activity-equal|C4-zero-service-attrs)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", diag, re.M):
    piv[m.group(1)] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
piv_bad = []
for cand, vals in piv.items():
    for s, v in zip(SEEDS, vals):
        ours = ext_means[cand]["per_seed_extended_macro"][s]
        if abs(ours - v) > 1e-5:
            piv_bad.append({"candidate": cand, "seed": s, "diagnose": v, "ours": ours})
diag_ext_check = {"reported": piv, "mismatches": piv_bad, "match": len(piv_bad) == 0 and len(piv) == 5}

# full.txt per-session counts
full_lines = {}
for line in (D114 / "full.txt").read_text().splitlines():
    m = re.match(r"^(FriDDoS|FriPortScan|ThuAM|Tue|Wed) (\d+) (\d+)$", line)
    if m:
        full_lines[m.group(1)] = [int(m.group(2)), int(m.group(3))]
sess_bad = []
for row in EXT["per_session"]:
    exp = [row["available_five_class_flows"], row["original_oof"]]
    if full_lines.get(row["session"]) != exp:
        sess_bad.append({"session": row["session"], "full_txt": full_lines.get(row["session"]), "ours": exp})
full_txt_check = {"reported": full_lines, "mismatches": sess_bad, "match": len(sess_bad) == 0 and len(full_lines) == 5}

# ------------------------------------------------------- extended table (five)
ext_rows = []
for cand in FIVE:
    for seed in SEEDS:
        eo = ext[(ext.candidate == cand) & (ext.seed == seed)].set_index("scope")
        o, a, al = eo.loc["original"], eo.loc["additional"], eo.loc["all_valid"]
        ours_o = main_seed[(main_seed.candidate == cand) & (main_seed.seed == seed) & (main_seed.scope == "OOF")].iloc[0]
        ext_rows.append({
            "candidate": cand, "aggregation": "per_seed", "seed": seed,
            "scope": "extended_all_valid_1820455",
            "n_flows": int(al.n), "n_original": int(o.n), "n_additional": int(a.n),
            "macro_f1": float(al.macro), "accuracy": float(al.acc),
            "normal_support": int(al.normal), "normal_fp_count": int(al.normal_fp),
            "normal_misclassification_rate": float(al.fpr),
            "scan_recall": float(al.scan), "dos_recall": float(al.dos),
            "bruteforce_recall": float(al.bf), "webattack_recall": float(al.web),
            "DoS_DDoS_zero_recall": bool(al.dos == 0.0),
            "BruteForce_zero_recall": bool(al.bf == 0.0),
            "original_macro_f1": float(ours_o.macro_f1),
            "delta_macro_f1_vs_original": float(al.macro - ours_o.macro_f1),
            "original_accuracy": float(ours_o.accuracy),
            "original_normal_misclassification_rate": float(ours_o.normal_misclassification_rate),
            "additional_only_macro_f1": float(a.macro),
            "additional_only_accuracy": float(a.acc),
            "additional_only_normal_misclassification_rate": float(a.fpr),
            "additional_only_scan_recall": float(a.scan),
            "additional_only_dos_recall": float(a.dos),
            "evidence_class": "same-source development sensitivity diagnostic; NOT the M3 pre-registered main table; no independent validation; not for model ranking",
            "source": "114B coverage.csv/comparisons.csv; 30 frozen-model inferences reused, not re-inferred; denominator and identities independently verified",
        })
    # mean row
    per = [r for r in ext_rows if r["candidate"] == cand and r["aggregation"] == "per_seed"]
    mean_row = {"candidate": cand, "aggregation": "mean_of_3_seeds", "seed": "mean",
                "scope": "extended_all_valid_1820455"}
    for k in ["n_flows", "n_original", "n_additional", "normal_support"]:
        mean_row[k] = per[0][k]
    for k in ["macro_f1", "accuracy", "normal_fp_count", "normal_misclassification_rate", "scan_recall",
              "dos_recall", "bruteforce_recall", "webattack_recall", "original_macro_f1",
              "delta_macro_f1_vs_original", "original_accuracy", "original_normal_misclassification_rate",
              "additional_only_macro_f1", "additional_only_accuracy",
              "additional_only_normal_misclassification_rate", "additional_only_scan_recall",
              "additional_only_dos_recall"]:
        mean_row[k] = float(np.mean([r[k] for r in per]))
    mean_row["DoS_DDoS_zero_recall"] = int(sum(r["DoS_DDoS_zero_recall"] for r in per))
    mean_row["BruteForce_zero_recall"] = int(sum(r["BruteForce_zero_recall"] for r in per))
    mean_row["evidence_class"] = per[0]["evidence_class"]
    mean_row["source"] = per[0]["source"]
    ext_rows.append(mean_row)

ext_table = pd.DataFrame(ext_rows)
ext_table.to_csv(OUT / "comparability_extended.csv", index=False)

# ---------------------------------------------------------------- assemble JSON
result = {
    "main_table": {
        "file": "comparability_main.csv",
        "rows": int(len(main)),
        "candidates": len(ALL15),
        "seeds": SEEDS,
        "scopes": ["fold_a", "fold_b", "OOF"],
        "aggregations": ["per_seed", "mean_of_3_seeds"],
        "definition": "704,192 OOF rows; fold/class/y/activity from raw-derived metadata; predictions from frozen saved OOF parquet; no inference; DoS recall, BF recall split into fold_a=FTP-Patator / fold_b=SSH-Patator, normal-FP count/rate, zero-recall flags",
        "fold_supports": {"fold_a": {"Normal": 181904, "Scan": 25099, "DoS/DDoS": 11286, "BruteForce": 7936, "WebAttack": 1474},
                          "fold_b": {"Normal": 165794, "Scan": 11170, "DoS/DDoS": 292989, "BruteForce": 5897, "WebAttack": 643}},
        "BF_activity_check": {"fold_a_FTP_Patator": 7936, "fold_b_SSH_Patator": 5897},
        "m3_cross_checks": m3_checks,
    },
    "group_table": {
        "file": "comparability_group.csv",
        "script": "verify_groups.py",
        "source": "groups_verification.json",
        "n_groups": 148278,
        "five_config_OOF_means": json.load(open(OUT / "groups_verification.json"))["group_equal"]["five_config_means_OOF"],
        "note": "group-equal: each of the 148,278 directed groups has total weight 1; same 704,192 rows; not for replacing the flow-level main table",
    },
    "extended_table": {
        "file": "comparability_extended.csv",
        "rows": int(len(ext_table)),
        "candidates": FIVE,
        "n_flows": 1820455,
        "n_original": 704192,
        "n_additional": 1116263,
        "class_supports": {"original": EXT["classes"]["original"], "additional": EXT["classes"]["additional"], "available": EXT["classes"]["available"]},
        "evidence_boundary": "Same-source development sensitivity only. Rows were used as context and their sessions influenced early stopping; it is not an independent validation, not a new environment, and cannot replace the M3 pre-registered 704,192 main table or change model ranking.",
        "reuse": "114B coverage.csv/comparisons.csv values for the five configs; 30 frozen-model inferences were NOT repeated. Original rows were reproduced exactly from saved predictions; denominator, class/fold counts and cross-scope identities were independently verified. Additional-only predictions are not saved anywhere in the workspace.",
        "original_rows_vs_saved_predictions": orig_check,
        "extended_internal_identities": ident_check,
        "report_table_parsed": report_table,
        "report_table_vs_all_valid": report_checks,
        "report_table_mismatches": report_mismatches,
        "claims": claims,
        "diagnose_expanded_by_seed_vs_all_valid": diag_ext_check,
        "full_txt_per_session": full_txt_check,
        "114B_artifact_hashes": hash_checks,
        "114B_artifact_hashes_all_ok": hash_checks_ok,
        "five_config_means": ext_means,
    },
}
# include M3 checks summary flags
m3_all_ok = all(v.get("match", False) for k, v in m3_checks.items() if isinstance(v, dict) and "match" in v)
result["main_table"]["m3_all_ok"] = m3_all_ok
result["extended_table"]["all_consistent"] = bool(
    orig_check["match"] and ident_check["match"] and diag_ext_check["match"] and full_txt_check["match"]
    and hash_checks_ok)
result["all_passed"] = bool(m3_all_ok and orig_check["match"] and ident_check["match"]
                            and diag_ext_check["match"] and full_txt_check["match"] and hash_checks_ok)
with open(OUT / "tables_verification.json", "w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False, default=str)

print("main rows", len(main), "ext rows", len(ext_table))
print("M3 checks:", {k: (v.get("match") if isinstance(v, dict) else v) for k, v in m3_checks.items()})
print("orig rows match 114B:", orig_check["match"], "maxdiff", orig_check["max_abs_diff"])
print("extended identities:", ident_check["match"], "maxdiff", ident_check["max_abs_diff"])
print("report mismatches:", report_mismatches)
print("diagnose pivot:", diag_ext_check["match"], "full.txt:", full_txt_check["match"])
print("hashes 114B:", hash_checks_ok)
print("claims:", {k: (v.get("match", v) if isinstance(v, dict) else v) for k, v in claims.items()})
