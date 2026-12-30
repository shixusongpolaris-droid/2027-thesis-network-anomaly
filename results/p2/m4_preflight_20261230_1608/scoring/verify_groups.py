"""Independent communication-group audit + saved-prediction verification.

Group definition (directed): same target window (window_key / avail_window),
same source host, same destination host, same service key (dst_port*256+proto).
All keys are taken from the raw-derived OOF metadata saved by
verify_raw_scoring.py; no prepared graph pickle and no 114B script is used.

Also:
  * verifies every saved per-run prediction parquet against the saved OOF
    parquet for all 15 candidates x 3 seeds (classes and probabilities);
  * verifies OOF parquet SHA256 against the frozen M3 checksums.txt;
  * computes group-equal (each group total weight 1) metrics for the five
    114B configs, per fold, per seed and pooled; and group consistency stats;
  * compares with 114B diagnose.txt/report values.

Outputs:
  group_assign.parquet           session, record, group_id, group_size
  groups_verification.json
  comparability_group.csv        five configs, fold/seed/mean rows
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
PRED = PROJECT / "results/p2/m3_20261230_1400/predictions"
M3_DIR = PROJECT / "results/p2/m3_20261230_1400"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEEDS = [42, 2027, 3407]
FIVE = ["C0-GAT", "C1-shuffle", "C2-activity-equal", "C4-zero-service-attrs", "C0-MLP99"]
ALL15 = sorted(p.name for p in (PRED / "per_run").iterdir() if p.is_dir())

raw = pd.read_parquet(OUT / "raw_old_rows.parquet")
raw["svc"] = raw["port"].astype("int64") * 256 + raw["proto"].astype("int64")
assert len(raw) == 704192 and raw[["session", "record"]].duplicated().sum() == 0
assert raw["src"].notna().all() and raw["dst"].notna().all() and raw["svc"].notna().all()

# --- group keys -----------------------------------------------------------------
raw["group_key"] = list(zip(raw.window_key, raw.src, raw.dst, raw.svc))
gkey = raw.groupby("group_key", sort=False).ngroup()
raw["group_id"] = gkey.to_numpy()
gsize = raw.groupby("group_id").size()
raw["group_size"] = raw.group_id.map(gsize).to_numpy()
ngroups = int(raw.group_id.nunique())
fold_group = raw.groupby("group_id").fold_raw.nunique().max()
sess_group = raw.groupby("group_id").session.nunique().max()
mixed_truth = int((raw.groupby("group_id").y_raw.nunique() > 1).sum())

# alternate keys to tie the definition to manifest target_order / avail_window
by_window_key = raw.groupby(["window_key", "src", "dst", "svc"]).ngroups
by_avail = raw.groupby(["avail_window", "src", "dst", "svc"]).ngroups
by_target_order = raw.groupby(["target_order", "src", "dst", "svc"]).ngroups if "target_order" in raw else None
# manifest target_order per window_key for the 114B key variant
man = pd.read_csv(
    PROJECT / "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz",
    usecols=["session", "record", "target_order"],
)
raw2 = raw.merge(man, on=["session", "record"], how="left", validate="1:1")
by_target_order = raw2.groupby(["target_order", "src", "dst", "svc"]).ngroups

g = (
    raw.groupby("group_id")
    .agg(n=("record", "size"), y=("y_raw", "first"), fold=("fold_raw", "first"),
         window_key=("window_key", "first"), src=("src", "first"),
         dst=("dst", "first"), svc=("svc", "first"))
    .reset_index()
)
fold_counts = g.groupby("fold").size().to_dict()
largest_row = g.sort_values("n", ascending=False).iloc[0]
largest_by_fold = g.groupby("fold").n.max().to_dict()
class_groups = {CLASSES[i]: int((g.y == i).sum()) for i in range(5)}
class_flows = {CLASSES[i]: int(g.loc[g.y == i, "n"].sum()) for i in range(5)}
sizes = g.n.to_numpy()
size_hist = {
    "1": int((sizes == 1).sum()),
    "2-5": int(((sizes >= 2) & (sizes <= 5)).sum()),
    "6-20": int(((sizes >= 6) & (sizes <= 20)).sum()),
    "21-100": int(((sizes >= 21) & (sizes <= 100)).sum()),
    "101-1000": int(((sizes >= 101) & (sizes <= 1000)).sum()),
    ">1000": int((sizes > 1000).sum()),
}
group_stats = {
    "n_groups": ngroups,
    "n_flows": int(len(raw)),
    "fold_group_counts": {k: int(v) for k, v in fold_counts.items()},
    "largest_group_size": int(largest_row.n),
    "largest_group": {
        "window_key": str(largest_row.window_key), "src": str(largest_row.src),
        "dst": str(largest_row.dst), "svc": int(largest_row.svc),
        "class": CLASSES[int(largest_row.y)], "fold": str(largest_row.fold),
    },
    "largest_by_fold": {k: int(v) for k, v in largest_by_fold.items()},
    "mixed_truth_groups": mixed_truth,
    "max_folds_per_group": int(fold_group),
    "max_sessions_per_group": int(sess_group),
    "group_counts_by_class": class_groups,
    "flow_counts_by_class": class_flows,
    "group_size": {
        "min": int(sizes.min()), "p25": float(np.percentile(sizes, 25)),
        "median": float(np.median(sizes)), "p75": float(np.percentile(sizes, 75)),
        "p90": float(np.percentile(sizes, 90)), "p95": float(np.percentile(sizes, 95)),
        "p99": float(np.percentile(sizes, 99)), "max": int(sizes.max()),
        "mean": float(sizes.mean()), "sum": int(sizes.sum()),
    },
    "size_histogram": size_hist,
    "top_groups": [
        {"rank": i + 1, "window_key": str(r.window_key), "src": str(r.src),
         "dst": str(r.dst), "svc": int(r.svc), "class": CLASSES[int(r.y)],
         "fold": str(r.fold), "n_flows": int(r.n)}
        for i, r in enumerate(g.sort_values(["n", "group_id"], ascending=[False, True]).head(10).itertuples())
    ],
    "alternate_key_counts": {
        "window_key_src_dst_svc": int(by_window_key),
        "avail_window_src_dst_svc": int(by_avail),
        "target_order_src_dst_svc": int(by_target_order),
    },
}

# --- checksum verification of frozen saved predictions --------------------------
chk = {}
for line in (M3_DIR / "checksums.txt").read_text().splitlines():
    h, f = line.split(None, 1)
    chk[f.strip()] = h
oof_hash = {}
hash_bad = []
for cand in ALL15:
    for seed in SEEDS:
        rel = f"predictions/{cand}_seed_{seed}_oof.parquet"
        p = M3_DIR / rel
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        oof_hash[f"{cand}|{seed}"] = h
        if rel not in chk or chk[rel] != h:
            hash_bad.append(rel)
ckpt_hash_bad = []
ckpt_count = 0
for cand in FIVE:
    for fold in ["fold_a", "fold_b"]:
        for seed in SEEDS:
            rel = f"checkpoints/{cand}/{fold}_seed_{seed}.pt"
            p = M3_DIR / rel
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            ckpt_count += 1
            if rel not in chk or chk[rel] != h:
                ckpt_hash_bad.append(rel)

# --- per-run vs OOF prediction verification (all 15 candidates) ----------------
pred_cols = ["session", "record", "fold", "y", "pred",
             "p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]
raw_key = raw[["session", "record", "fold_raw", "y_raw", "activity"]].copy()
pred_checks = {}
all_pred_equal = True
max_prob_diff = 0.0
join_mismatch = 0
for cand in ALL15:
    for seed in SEEDS:
        oof = pd.read_parquet(PRED / f"{cand}_seed_{seed}_oof.parquet", columns=pred_cols)
        per = pd.concat(
            [pd.read_parquet(PRED / "per_run" / cand / f"{fold}_seed_{seed}.parquet", columns=pred_cols)
             for fold in ["fold_a", "fold_b"]],
            ignore_index=True,
        )
        a = oof.sort_values(["session", "record"]).reset_index(drop=True)
        b = per.sort_values(["session", "record"]).reset_index(drop=True)
        same_keys = len(a) == len(b) == 704192 and (a.session.to_numpy() == b.session.to_numpy()).all() and (a.record.to_numpy() == b.record.to_numpy()).all()
        same_pred = same_keys and (a.pred.to_numpy() == b.pred.to_numpy()).all()
        same_fold_y = same_keys and (a.fold.to_numpy() == b.fold.to_numpy()).all() and (a.y.to_numpy() == b.y.to_numpy()).all()
        pdiff = float(np.abs(a[["p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]].to_numpy()
                             - b[["p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]].to_numpy()).max()) if same_keys else float("nan")
        max_prob_diff = max(max_prob_diff, pdiff)
        # join to raw-derived metadata, using raw fold/y/activity
        m = raw_key.merge(a[["session", "record", "fold", "y", "pred"]], on=["session", "record"], how="left", validate="1:1")
        mm = int((m.fold != m.fold_raw).sum() + (m.y != m.y_raw).sum() + m.pred.isna().sum())
        join_mismatch += mm
        ok = same_keys and same_pred and same_fold_y and mm == 0
        all_pred_equal &= ok
        pred_checks[f"{cand}|{seed}"] = {
            "same_keys": bool(same_keys), "same_pred": bool(same_pred),
            "same_fold_y": bool(same_fold_y), "max_abs_prob_diff": pdiff,
            "raw_join_mismatches": int(mm), "oof_sha256_matches": f"predictions/{cand}_seed_{seed}_oof.parquet" in chk and chk[f"predictions/{cand}_seed_{seed}_oof.parquet"] == oof_hash[f"{cand}|{seed}"],
        }
    print("pred verified", cand, flush=True)

# --- group-equal metrics ---------------------------------------------------------
# map group ids to 0..G-1 (already) and precompute per-row group weight
raw["w"] = 1.0 / raw["group_size"].to_numpy()
G = ngroups
gid = raw.group_id.to_numpy()
ys = raw.y_raw.to_numpy()


def group_metrics(sub_mask: np.ndarray, pred: np.ndarray, scope: str, seed: int | None,
                  cand: str) -> dict:
    y = ys[sub_mask]
    p = pred[sub_mask]
    w = raw.w.to_numpy()[sub_mask]
    gg = gid[sub_mask]
    m = np.bincount(y * 5 + p, weights=w, minlength=25).reshape(5, 5)
    row_sum = m.sum(1)
    col_sum = m.sum(0)
    diag = m.diagonal()
    rec = diag / np.maximum(row_sum, 1e-300)
    f1 = 2 * diag / np.maximum(row_sum + col_sum, 1e-300)
    used = np.unique(gg)
    size = raw.group_size.to_numpy()[sub_mask]
    corr = (y == p).astype(float)
    per_group_corr = np.bincount(gg, weights=corr, minlength=G)
    per_group_n = np.bincount(gg, minlength=G)
    all_correct = (per_group_corr[used] == per_group_n[used]).mean()
    # groups with >1 distinct predicted class (vectorized: distinct (group,pred) pairs)
    pair = gg.astype(np.int64) * 5 + p.astype(np.int64)
    uniq_pair = np.unique(pair)
    uniq_groups, pair_per_group = np.unique(uniq_pair // 5, return_counts=True)
    multi = int((pair_per_group > 1).sum())
    return {
        "n_flows": int(len(y)),
        "n_groups": int(len(used)),
        "largest_group_size": int(size.max()),
        "macro_f1": float(f1.mean()),
        "accuracy": float(diag.sum() / w.sum()),
        "recall": {CLASSES[i]: float(rec[i]) for i in range(5)},
        "zero_recall": {CLASSES[i]: bool(rec[i] == 0.0) for i in range(5)},
        "group_all_correct_rate": float(all_correct),
        "n_groups_multiple_predictions": int(multi),
    }


# pre-verify raw y/fold identity with all prediction files and collect predictions
preds = {}
pred_verify_ok = True
for cand in ALL15:
    for seed in SEEDS:
        o = pd.read_parquet(PRED / f"{cand}_seed_{seed}_oof.parquet", columns=["session", "record", "fold", "y", "pred"])
        o = o.sort_values(["session", "record"]).reset_index(drop=True)
        # raw already in arbitrary order; align by merge
        m = raw[["session", "record", "fold_raw", "y_raw"]].merge(o, on=["session", "record"], how="left", validate="1:1")
        ok = (len(m) == 704192 and m.pred.notna().all()
              and (m.fold == m.fold_raw).all() and (m.y == m.y_raw).all())
        if not ok:
            pred_verify_ok = False
            pred_checks[f"{cand}|{seed}"]["raw_join_mismatches"] = -1
        # raw order: prediction aligned to raw row order
        raw_idx = pd.MultiIndex.from_frame(raw[["session", "record"]])
        o_idx = o.set_index(["session", "record"]).reindex(raw_idx)
        assert o_idx.pred.notna().all()
        preds[cand, seed] = o_idx.pred.to_numpy().astype(np.int64)

# group-equal rows for the five configs
rows = []
fold_masks = {f: (raw.fold_raw == f).to_numpy() for f in ["fold_a", "fold_b"]}
all_mask = np.ones(len(raw), bool)
scopes = {"fold_a": fold_masks["fold_a"], "fold_b": fold_masks["fold_b"], "OOF": all_mask}
per_seed_metrics = {}
for cand in FIVE:
    for scope, mask in scopes.items():
        for seed in SEEDS:
            mt = group_metrics(mask, preds[cand, seed], scope, seed, cand)
            per_seed_metrics[f"{cand}|{scope}|{seed}"] = mt
            rows.append(dict(
                candidate=cand, aggregation="per_seed", seed=seed, scope=scope,
                n_flows=mt["n_flows"], n_groups=mt["n_groups"],
                largest_group_size=mt["largest_group_size"],
                group_weighted_macro_f1=mt["macro_f1"],
                group_weighted_accuracy=mt["accuracy"],
                group_weighted_recall_Normal=mt["recall"]["Normal"],
                group_weighted_recall_Scan=mt["recall"]["Scan"],
                group_weighted_recall_DoS_DDoS=mt["recall"]["DoS/DDoS"],
                group_weighted_recall_BruteForce=mt["recall"]["BruteForce"],
                group_weighted_recall_WebAttack=mt["recall"]["WebAttack"],
                DoS_DDoS_zero_recall=mt["zero_recall"]["DoS/DDoS"],
                BruteForce_zero_recall=mt["zero_recall"]["BruteForce"],
                group_all_correct_rate=mt["group_all_correct_rate"],
                n_groups_multiple_predictions=mt["n_groups_multiple_predictions"],
                n_seeds_zero_recall_DoS_DDoS="",
                n_seeds_zero_recall_BruteForce="",
            ))
        # mean row across seeds
        ms = [per_seed_metrics[f"{cand}|{scope}|{s}"] for s in SEEDS]
        rows.append(dict(
            candidate=cand, aggregation="mean_of_3_seeds", seed="mean", scope=scope,
            n_flows=ms[0]["n_flows"], n_groups=ms[0]["n_groups"],
            largest_group_size=ms[0]["largest_group_size"],
            group_weighted_macro_f1=float(np.mean([x["macro_f1"] for x in ms])),
            group_weighted_accuracy=float(np.mean([x["accuracy"] for x in ms])),
            group_weighted_recall_Normal=float(np.mean([x["recall"]["Normal"] for x in ms])),
            group_weighted_recall_Scan=float(np.mean([x["recall"]["Scan"] for x in ms])),
            group_weighted_recall_DoS_DDoS=float(np.mean([x["recall"]["DoS/DDoS"] for x in ms])),
            group_weighted_recall_BruteForce=float(np.mean([x["recall"]["BruteForce"] for x in ms])),
            group_weighted_recall_WebAttack=float(np.mean([x["recall"]["WebAttack"] for x in ms])),
            DoS_DDoS_zero_recall="",
            BruteForce_zero_recall="",
            group_all_correct_rate=float(np.mean([x["group_all_correct_rate"] for x in ms])),
            n_groups_multiple_predictions=float(np.mean([x["n_groups_multiple_predictions"] for x in ms])),
            n_seeds_zero_recall_DoS_DDoS=int(sum(x["zero_recall"]["DoS/DDoS"] for x in ms)),
            n_seeds_zero_recall_BruteForce=int(sum(x["zero_recall"]["BruteForce"] for x in ms)),
        ))
grp = pd.DataFrame(rows)
grp.to_csv(OUT / "comparability_group.csv", index=False)

# all-15 group-equal means for audit only (not the requested five-config CSV)
all15_group_means = {}
for cand in ALL15:
    vals = []
    for seed in SEEDS:
        vals.append(group_metrics(all_mask, preds[cand, seed], "OOF", seed, cand)["macro_f1"])
    all15_group_means[cand] = {"per_seed": vals, "mean": float(np.mean(vals))}

# --- compare with 114B diagnose.txt ---------------------------------------------
diag = (D114 / "diagnose.txt").read_text()
diag_checks = {}
# group stats lines
mfa = re.search(r"fold_a nodes (\d+) groups (\d+) largest (\d+) mixed groups (\d+)", diag)
mfb = re.search(r"fold_b nodes (\d+) groups (\d+) largest (\d+) mixed groups (\d+)", diag)
diag_checks["fold_a_stats"] = {"reported": list(map(int, mfa.groups())) if mfa else None,
                               "ours": [227699, fold_counts["fold_a"], largest_by_fold["fold_a"], mixed_truth]}
diag_checks["fold_b_stats"] = {"reported": list(map(int, mfb.groups())) if mfb else None,
                               "ours": [476493, fold_counts["fold_b"], largest_by_fold["fold_b"], mixed_truth]}
diag_checks["fold_a_stats"]["match"] = diag_checks["fold_a_stats"]["reported"] == diag_checks["fold_a_stats"]["ours"]
diag_checks["fold_b_stats"]["match"] = diag_checks["fold_b_stats"]["reported"] == diag_checks["fold_b_stats"]["ours"]
# groups per class lines
gpc = re.findall(r"groups per class (\{[^}]*\})", diag)
diag_checks["groups_per_class_reported"] = gpc
diag_checks["groups_per_class_ours"] = class_groups
# parse per config/seed group consistency lines, with current fold state
consistency = {}
cur_fold = None
for line in diag.splitlines():
    m = re.match(r"(fold_[ab]) nodes", line)
    if m:
        cur_fold = m.group(1)
    m = re.match(r"^(C0-GAT|C0-MLP99|C1-shuffle|C2-activity-equal|C4-zero-service-attrs) (\d+) multiple predictions groups (\d+) same group all correct rate ([\d.]+)$", line)
    if m:
        consistency[(m.group(1), cur_fold, int(m.group(2)))] = (int(m.group(3)), float(m.group(4)))
consistency_mismatch = []
for (cand, fold, seed), (multi_rep, rate_rep) in consistency.items():
    mt = per_seed_metrics[f"{cand}|{fold}|{seed}"]
    if mt["n_groups_multiple_predictions"] != multi_rep or abs(mt["group_all_correct_rate"] - rate_rep) > 5e-5:
        consistency_mismatch.append({"candidate": cand, "fold": fold, "seed": seed,
                                     "reported": [multi_rep, rate_rep],
                                     "ours": [mt["n_groups_multiple_predictions"], mt["group_all_correct_rate"]]})
diag_checks["consistency_lines_parsed"] = len(consistency)
diag_checks["consistency_mismatches"] = consistency_mismatch
# parse group-equal pooled F1 block
geq = {}
for m in re.finditer(r"^(C0-GAT|C0-MLP99|C1-shuffle|C2-activity-equal|C4-zero-service-attrs) \[([^\]]+)\] ([\d.]+)$", diag, re.M):
    cand = m.group(1)
    vals = [float(x) for x in m.group(2).split()]
    geq[cand] = {"per_seed_reported": vals, "mean_reported": float(m.group(3))}
geq_mismatch = []
for cand, rep in geq.items():
    ours_vals = [per_seed_metrics[f"{cand}|OOF|{s}"]["macro_f1"] for s in SEEDS]
    ours_mean = float(np.mean(ours_vals))
    if np.max(np.abs(np.array(ours_vals) - np.array(rep["per_seed_reported"]))) > 1e-5 or abs(ours_mean - rep["mean_reported"]) > 5e-5:
        geq_mismatch.append({"candidate": cand, "reported": rep, "ours": {"per_seed": ours_vals, "mean": ours_mean}})
diag_checks["group_equal_reported"] = geq
diag_checks["group_equal_ours"] = {
    c: {"per_seed": [per_seed_metrics[f"{c}|OOF|{s}"]["macro_f1"] for s in SEEDS],
        "mean": float(np.mean([per_seed_metrics[f"{c}|OOF|{s}"]["macro_f1"] for s in SEEDS]))}
    for c in FIVE
}
diag_checks["group_equal_mismatches"] = geq_mismatch
diag_checks["report_five_means"] = {
    "C4-zero-service-attrs": 0.6888, "C1-shuffle": 0.7082, "C0-GAT": 0.6663,
    "C2-activity-equal": 0.5640, "C0-MLP99": 0.5299,
}
diag_checks["report_means_match"] = {
    c: abs(diag_checks["group_equal_ours"][c]["mean"] - v) < 5e-5
    for c, v in diag_checks["report_five_means"].items()
}
diag_checks["diagnose_txt_sha256"] = hashlib.sha256(diag.encode()).hexdigest()

# save group assignment for audit
raw[["session", "record", "fold_raw", "y_raw", "group_id", "group_size"]].to_parquet(
    OUT / "group_assign.parquet", index=False)

result = {
    "group_definition": "directed (target window, source host, destination host, service key=dst_port*256+protocol), supervised OOF rows only; each group total weight 1 for group-equal metrics",
    "group_stats": group_stats,
    "alternate_key_counts": group_stats["alternate_key_counts"],
    "predictions": {
        "candidates": len(ALL15), "seeds": SEEDS, "per_run_vs_oof_all_equal": bool(all_pred_equal),
        "max_abs_prob_diff": max_prob_diff, "raw_join_mismatch_total": int(join_mismatch),
        "oof_parquet_hashes_checked": len(oof_hash), "oof_hash_mismatches": hash_bad,
        "checkpoint_hashes_checked": ckpt_count, "checkpoint_hash_mismatches": ckpt_hash_bad,
        "all_candidates": ALL15,
        "per_candidate_seed": pred_checks,
    },
    "group_equal": {
        "per_seed_scope": per_seed_metrics,
        "five_config_means_OOF": {c: {"per_seed": [per_seed_metrics[f"{c}|OOF|{s}"]["macro_f1"] for s in SEEDS],
                                     "mean": float(np.mean([per_seed_metrics[f"{c}|OOF|{s}"]["macro_f1"] for s in SEEDS]))}
                                 for c in FIVE},
        "all15_OOF_means_audit_only": all15_group_means,
    },
    "diagnose_txt_comparison": diag_checks,
    "all_passed": bool(all_pred_equal and join_mismatch == 0 and not hash_bad and not ckpt_hash_bad
                       and not consistency_mismatch and not geq_mismatch
                       and diag_checks["fold_a_stats"]["match"] and diag_checks["fold_b_stats"]["match"]
                       and all(diag_checks["report_means_match"].values())),
}
with open(OUT / "groups_verification.json", "w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False, default=str)
print("groups", ngroups, "folds", fold_counts, "largest", int(largest_row.n), "mixed", mixed_truth)
print("class groups", class_groups, "class flows", class_flows)
print("all15 group means:", {k: round(v["mean"], 5) for k, v in all15_group_means.items()})
print("diag consistency mismatches", len(consistency_mismatch), "geq mismatches", len(geq_mismatch))
print("all_pred_equal", all_pred_equal, "max_prob_diff", max_prob_diff, "join_mismatch", join_mismatch,
      "hash_bad", len(hash_bad), "ckpt_bad", len(ckpt_hash_bad))
print("all_passed", result["all_passed"])
