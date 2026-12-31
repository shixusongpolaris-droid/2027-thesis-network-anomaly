#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G3 Phase 1 — independent-model error/complementarity analysis of 120B G1 vs G1_no_graph.

Reads the frozen 120B predictions (G1 replay OOF + independently trained
G1_no_graph OOF) for seeds 42/2027/3407, all 2,112,576 OOF rows, and answers
task 121 §5:

  "结合 120B 与本轮同键错误，判断流路径和图路径在不同折、种子及类别上是否
   反复出现互补信号。区分独立训练模型与同一模型屏蔽分支的结果。"

This script contains ONLY independent-model comparison.  Same-model branch
masking lives in run_branch_mask_g1.py and is never mixed into these counts.

It:
  * independently recomputes the 120B four-way same-key error decomposition and
    checks every cell against m4b_nograph_error_decomposition.csv / same_key_2x2.csv;
  * recomputes per-seed/fold metrics for both arms and checks the 120B main
    table and paired deltas (accuracy, Macro-F1, anomaly recall, normal FP rate,
    type-confusion rate);
  * quantifies where complementarity is (only G1 correct vs only no_graph
    correct), whether the direction repeats across seeds/folds/classes, net
    class changes, and the per-window concentration;
  * extracts the 120A fixed-FPR diagnostic (audit_120/roc.csv) for citation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402

SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SCOPES = ["fold_a", "fold_b", "OOF"]
PROB_COLS = ["p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]
OUT_REL = "results/p2/m4b_no_service_20261231_1250/g3/independent_120b"
N_RUN = {"fold_a": 227699, "fold_b": 476493, "OOF": 704192}
N_TOTAL = 2112576
NOGRAPH_RUN_REL = "results/p2/m4b_nograph_120b_20261231_1045"
G1_REPLAY_OOF_REL = NOGRAPH_RUN_REL + "/arch/replay/g1_predictions"
NOGRAPH_OOF_REL = NOGRAPH_RUN_REL + "/arch/predictions"
M4B_G1_OOF_REL = "results/p2/m4b_20261230_1930/arch/predictions"
PREPARED_MANIFEST_REL = "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz"
ROC_120A_REL = "results/audit_120/roc.csv"
MAIN_TABLE_REL = NOGRAPH_RUN_REL + "/m4b_nograph_main_table.csv"
PAIRED_DELTAS_REL = NOGRAPH_RUN_REL + "/m4b_nograph_paired_deltas.csv"
ERROR_DECOMP_REL = NOGRAPH_RUN_REL + "/m4b_nograph_error_decomposition.csv"
SAME_KEY_2X2_REL = NOGRAPH_RUN_REL + "/m4b_nograph_same_key_2x2.csv"
GROUP_EQUAL_REL = NOGRAPH_RUN_REL + "/m4b_nograph_group_equal.csv"
FOLD_EQUAL_REL = NOGRAPH_RUN_REL + "/m4b_nograph_fold_equal.csv"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def git_info() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, cmd in [("git_head", ["git", "rev-parse", "HEAD"]),
                     ("git_status_short", ["git", "status", "--porcelain"])]:
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            out[key] = r.stdout.strip() if r.returncode == 0 else None
        except Exception as exc:  # pragma: no cover
            out[key] = f"error: {exc}"
    return out


def breakdown(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, class_filter: str) -> Dict[str, Any]:
    """Two-arm same-key correctness breakdown (A=G1, B=G1_no_graph).

    120B-compatible four-way exclusive both-wrong attack categories.  The
    only_A_correct / only_B_correct splits by the other arm's predicted label
    are also given (5 columns each).
    """
    y = np.asarray(y, dtype=np.int64)
    a = np.asarray(pa, dtype=np.int64)
    b = np.asarray(pb, dtype=np.int64)
    if class_filter == "ALL_CLASSES":
        sel = np.ones(len(y), dtype=bool)
    elif class_filter == "ALL_ATTACK":
        sel = y != 0
    else:
        sel = y == CLASSES.index(class_filter)
    yy, aa, bb = y[sel], a[sel], b[sel]
    n = int(len(yy))
    a_ok = aa == yy
    b_ok = bb == yy
    both_ok = a_ok & b_ok
    only_a = a_ok & ~b_ok
    only_b = ~a_ok & b_ok
    bw = ~a_ok & ~b_ok
    is_atk = yy != 0
    bn = bw & (aa == 0) & (bb == 0)
    a_norm_b_type = bw & is_atk & (aa == 0) & (bb != 0)
    b_norm_a_type = bw & is_atk & (bb == 0) & (aa != 0)
    both_type = bw & is_atk & (aa != 0) & (bb != 0) & (aa != yy) & (bb != yy)
    row: Dict[str, Any] = {
        "n_support": n,
        "both_correct": int(both_ok.sum()),
        "only_G1_correct": int(only_a.sum()),
        "only_G1_no_graph_correct": int(only_b.sum()),
        "both_wrong": int(bw.sum()),
        "both_wrong_both_normal": int(bn.sum()),
        "both_wrong_G1_normal_no_graph_wrong_type": int(a_norm_b_type.sum()),
        "both_wrong_no_graph_normal_G1_wrong_type": int(b_norm_a_type.sum()),
        "both_wrong_both_wrong_attack_type": int(both_type.sum()),
        "both_wrong_attack_categories_sum": int((bn | a_norm_b_type | b_norm_a_type | both_type).sum()),
        "both_wrong_normal_truth": int((bw & ~is_atk).sum()),
        "net_correct_G1_minus_no_graph": int(only_a.sum() - only_b.sum()),
    }
    for ci, cname in enumerate(CLASSES):
        row[f"only_G1_correct_no_graph_pred_{cname}"] = int((only_a & (bb == ci)).sum())
        row[f"only_no_graph_correct_G1_pred_{cname}"] = int((only_b & (aa == ci)).sum())
    # rescue-from-miss vs rescue-from-type (attack rows); matches 120B same_key_2x2
    # only_*_other_anomaly_miss == other arm predicted Normal; other_type_confusion
    # == other arm predicted a wrong attack class.  NaN/None on Normal truth.
    if class_filter in ("ALL_ATTACK",) or class_filter in CLASSES[1:]:
        row["only_G1_correct_other_anomaly_miss"] = int((only_a & (bb == 0)).sum())
        row["only_G1_correct_other_type_confusion"] = int((only_a & (bb != 0)).sum())
        row["only_no_graph_correct_other_anomaly_miss"] = int((only_b & (aa == 0)).sum())
        row["only_no_graph_correct_other_type_confusion"] = int((only_b & (aa != 0)).sum())
    else:
        row["only_G1_correct_other_anomaly_miss"] = None
        row["only_G1_correct_other_type_confusion"] = None
        row["only_no_graph_correct_other_anomaly_miss"] = None
        row["only_no_graph_correct_other_type_confusion"] = None
    row["conservation_ok"] = bool(row["both_correct"] + row["only_G1_correct"]
                                  + row["only_G1_no_graph_correct"] + row["both_wrong"] == n)
    atk_bw = row["both_wrong"] - row["both_wrong_normal_truth"]
    row["attack_both_wrong_conservation_ok"] = bool(atk_bw == row["both_wrong_attack_categories_sum"])
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / OUT_REL))
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("[g3-indep] loading manifest and frozen OOF predictions ...", flush=True)
    man = pd.read_csv(ROOT / PREPARED_MANIFEST_REL)
    man["session"] = man["session"].astype(str)
    man["record"] = man["record"].astype(int)
    man = man.sort_values("oof_order").reset_index(drop=True)
    if len(man) != N_TOTAL // 3:
        raise RuntimeError(f"manifest rows {len(man)}")
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    man_y = man["y"].to_numpy(dtype=np.int64)
    man_fold = man["fold"].astype(str).to_numpy()

    arms: Dict[str, Dict[int, pd.DataFrame]] = {"G1": {}, "G1_no_graph": {}}
    input_hashes: Dict[str, str] = {}
    for seed in SEEDS:
        p_g1 = ROOT / G1_REPLAY_OOF_REL / f"G1_seed_{seed}_oof.parquet"
        p_ng = ROOT / NOGRAPH_OOF_REL / f"G1_no_graph_seed_{seed}_oof.parquet"
        d_g1 = pd.read_parquet(p_g1)
        d_ng = pd.read_parquet(p_ng)
        input_hashes[str(p_g1.relative_to(ROOT))] = sha256_file(p_g1)
        input_hashes[str(p_ng.relative_to(ROOT))] = sha256_file(p_ng)
        for name, d in (("G1", d_g1), ("G1_no_graph", d_ng)):
            d["session"] = d.session.astype(str)
            d["record"] = d.record.astype(int)
            d = d.set_index(["session", "record"]).reindex(idx)
            if d["y"].isna().any():
                raise RuntimeError(f"{name} seed {seed}: missing manifest keys")
            if not np.array_equal(d["y"].to_numpy(dtype=np.int64), man_y):
                raise RuntimeError(f"{name} seed {seed}: y mismatch")
            if not np.array_equal(d["window_key"].astype(str).to_numpy(), man["window_key"].astype(str).to_numpy()):
                raise RuntimeError(f"{name} seed {seed}: window_key mismatch")
            arms[name][seed] = d
        # G1 replay vs original M4B OOF values
        p_orig = ROOT / M4B_G1_OOF_REL / f"G1_seed_{seed}_oof.parquet"
        d_orig = pd.read_parquet(p_orig)
        input_hashes[str(p_orig.relative_to(ROOT))] = sha256_file(p_orig)
        d_orig["session"] = d_orig.session.astype(str)
        d_orig["record"] = d_orig.record.astype(int)
        d_orig = d_orig.set_index(["session", "record"]).reindex(idx)
        diff = float(np.max(np.abs(arms["G1"][seed][PROB_COLS].to_numpy(dtype=np.float64)
                                   - d_orig[PROB_COLS].to_numpy(dtype=np.float64))))
        flips = int((arms["G1"][seed]["pred"].to_numpy(dtype=np.int64)
                     != d_orig["pred"].to_numpy(dtype=np.int64)).sum())
        if flips != 0 or diff > 1e-5:
            raise RuntimeError(f"G1 seed {seed}: replay OOF differs from original M4B OOF (flips={flips}, diff={diff})")

    # ---------- metrics per seed/fold/arm and paired deltas ----------
    print("[g3-indep] recomputing metrics and paired deltas ...", flush=True)
    metric_rows = []
    for arm in ("G1", "G1_no_graph"):
        for seed in SEEDS:
            for scope in SCOPES:
                sel = np.ones(len(man), dtype=bool) if scope == "OOF" else (man_fold == scope)
                y = man_y[sel]
                pred = arms[arm][seed]["pred"].to_numpy(dtype=np.int64)[sel]
                st = nc.stats(y, pred)
                an = nc.anomaly_stats(y, pred)
                metric_rows.append({
                    "arm": arm, "seed": int(seed), "scope": scope, "n": int(st["n"]),
                    "accuracy": st["accuracy"], "macro_f1_fixed5": st["macro_f1"],
                    "anomaly_recall": an["anomaly_recall"],
                    "normal_fp_count": an["normal_fp_count"], "normal_fp_rate": an["normal_fp_rate"],
                    "type_confusion_count": an["type_confusion_count"],
                    "type_confusion_rate": an["type_confusion_rate"],
                    "attack_to_normal_rate": an["attack_to_normal_rate"],
                })
                for ci, cname in enumerate(CLASSES):
                    metric_rows[-1][f"recall_{cname}"] = st["recall"][ci]
                    metric_rows[-1][f"f1_{cname}"] = st["f1"][ci]
                    metric_rows[-1][f"support_{cname}"] = int(st["support"][ci])
    mdf = pd.DataFrame(metric_rows)
    mdf.to_csv(out / "metrics_by_seed_fold_arm.csv", index=False)

    delta_rows = []
    for scope in SCOPES:
        for seed in SEEDS:
            for metric in ["accuracy", "macro_f1_fixed5", "anomaly_recall", "normal_fp_rate",
                           "type_confusion_rate", "attack_to_normal_rate"]:
                a = float(mdf[(mdf["arm"] == "G1") & (mdf["seed"] == seed) & (mdf["scope"] == scope)][metric].iloc[0])
                b = float(mdf[(mdf["arm"] == "G1_no_graph") & (mdf["seed"] == seed) & (mdf["scope"] == scope)][metric].iloc[0])
                delta_rows.append({"scope": scope, "seed": int(seed), "metric": metric,
                                   "A_G1": a, "B_no_graph": b, "delta_A_minus_B": a - b})
    ddf = pd.DataFrame(delta_rows)
    ddf.to_csv(out / "paired_deltas_recomputed.csv", index=False)

    # check main table
    mt = pd.read_csv(ROOT / MAIN_TABLE_REL)
    colmap = {"accuracy": "accuracy", "macro_f1": "macro_f1_fixed5", "anomaly_recall": "anomaly_recall",
              "normal_misclassification_rate": "normal_fp_rate", "type_confusion_rate": "type_confusion_rate"}
    mt_arch = {"G1": "G1", "G1_no_graph": "G1_no_graph"}
    main_checks = []
    for arm_name, arch in mt_arch.items():
        sub = mt[(mt["architecture"] == arch) & (mt["aggregation"] == "per_seed")]
        for _, r in sub.iterrows():
            seed = int(r["seed"]); scope = str(r["scope"])
            ours = mdf[(mdf["arm"] == arm_name) & (mdf["seed"] == seed) & (mdf["scope"] == scope)].iloc[0]
            for mc_col, our_col in colmap.items():
                diff = abs(float(r[mc_col]) - float(ours[our_col]))
                main_checks.append({"arm": arm_name, "seed": seed, "scope": scope, "metric": mc_col,
                                    "main_table": float(r[mc_col]), "recomputed": float(ours[our_col]),
                                    "abs_diff": diff, "passed": bool(diff <= 2e-6)})
    # mean over seeds for OOF
    for arm_name in ("G1", "G1_no_graph"):
        for scope in SCOPES:
            sub = mdf[(mdf["arm"] == arm_name) & (mdf["scope"] == scope)]
            for mc_col, our_col in colmap.items():
                mtrow = mt[(mt["architecture"] == arm_name) & (mt["aggregation"] == "mean_over_seeds") & (mt["scope"] == scope)]
                if len(mtrow):
                    diff = abs(float(mtrow.iloc[0][mc_col]) - float(sub[our_col].mean()))
                    main_checks.append({"arm": arm_name, "seed": "mean", "scope": scope, "metric": mc_col,
                                        "main_table": float(mtrow.iloc[0][mc_col]),
                                        "recomputed": float(sub[our_col].mean()), "abs_diff": diff,
                                        "passed": bool(diff <= 2e-6)})
    # paired delta checks
    pd120 = pd.read_csv(ROOT / PAIRED_DELTAS_REL)
    pd120 = pd120[(pd120["comparison"] == "G1-G1_no_graph") & (pd120["aggregation"] == "per_seed")]
    metric_map = {"macro_f1": "macro_f1_fixed5", "accuracy": "accuracy", "anomaly_recall": "anomaly_recall",
                  "normal_fp_rate": "normal_fp_rate", "type_confusion_rate": "type_confusion_rate",
                  "attack_to_normal_rate": "attack_to_normal_rate"}
    pd_all = pd.read_csv(ROOT / PAIRED_DELTAS_REL)
    pd_all = pd_all[pd_all["comparison"] == "G1-G1_no_graph"]
    delta_checks = []
    for _, r in pd_all.iterrows():
        if str(r["metric"]) not in metric_map:
            continue
        if str(r["aggregation"]) == "per_seed":
            try:
                seed = int(r["seed"])
            except (TypeError, ValueError):
                continue
            scope = str(r["scope"])
            if scope not in SCOPES:
                continue
            ours = ddf[(ddf["seed"] == seed) & (ddf["scope"] == scope) & (ddf["metric"] == metric_map[str(r["metric"])])]
            if len(ours) == 0:
                continue
            ref = float(r["delta"])
            got = float(ours.iloc[0]["delta_A_minus_B"])
            tag = f"seed{seed}/{scope}"
        elif str(r["aggregation"]) == "mean_of_cells":
            scope = "OOF" if str(r["scope"]) == "oof_mean_of_seeds" else str(r["scope"])
            if scope not in SCOPES:
                continue
            ours = ddf[(ddf["seed"].isin(SEEDS)) & (ddf["scope"] == scope) & (ddf["metric"] == metric_map[str(r["metric"])])]
            if len(ours) == 0:
                continue
            ref = float(r["mean_delta"]); got = float(ours["delta_A_minus_B"].mean())
            tag = f"mean/{scope}"
        else:
            continue
        diff = abs(ref - got)
        delta_checks.append({"tag": tag, "metric": str(r["metric"]), "paired_deltas_csv": ref,
                             "recomputed": got, "abs_diff": diff, "passed": bool(diff <= 2e-6)})
    # group-equal and fold-equal macro-F1 from 120B
    ge = pd.read_csv(ROOT / GROUP_EQUAL_REL)
    fe = pd.read_csv(ROOT / FOLD_EQUAL_REL)
    ge["seed"] = ge["seed"].astype(str)
    fe["seed"] = fe["seed"].astype(str)
    weight_checks: Dict[str, Any] = {}
    ge_oof = ge[(ge["scope"] == "OOF") & (ge["seed"].isin([str(s) for s in SEEDS]))]
    g1_ge = ge_oof[ge_oof["architecture"] == "G1"].sort_values("seed")["group_weighted_macro_f1"].to_numpy()
    ng_ge = ge_oof[ge_oof["architecture"] == "G1_no_graph"].sort_values("seed")["group_weighted_macro_f1"].to_numpy()
    weight_checks["group_equal_macro_f1"] = {
        "G1_by_seed": g1_ge.tolist(), "G1_no_graph_by_seed": ng_ge.tolist(),
        "delta_by_seed": (g1_ge - ng_ge).tolist(),
        "mean_delta": float(np.mean(g1_ge - ng_ge)),
        "n_positive": int(((g1_ge - ng_ge) > 0).sum()),
        "source": GROUP_EQUAL_REL,
    }
    fe_use = fe[fe["seed"].isin([str(s) for s in SEEDS])]
    fe_g1 = fe_use[fe_use["architecture"] == "G1"].sort_values("seed")["macro_f1"].to_numpy()
    fe_ng = fe_use[fe_use["architecture"] == "G1_no_graph"].sort_values("seed")["macro_f1"].to_numpy()
    weight_checks["fold_equal_macro_f1"] = {
        "G1_by_seed": fe_g1.tolist(), "G1_no_graph_by_seed": fe_ng.tolist(),
        "delta_by_seed": (fe_g1 - fe_ng).tolist(), "mean_delta": float(np.mean(fe_g1 - fe_ng)),
        "n_positive": int(((fe_g1 - fe_ng) > 0).sum()), "source": FOLD_EQUAL_REL,
    }

    # ---------- error decomposition recompute + verify ----------
    print("[g3-indep] recomputing 120B four-way error decomposition ...", flush=True)
    ed_rows: List[Dict[str, Any]] = []
    for seed in SEEDS:
        pa_all = arms["G1"][seed]["pred"].to_numpy(dtype=np.int64)
        pb_all = arms["G1_no_graph"][seed]["pred"].to_numpy(dtype=np.int64)
        for scope in SCOPES:
            sel = np.ones(len(man), dtype=bool) if scope == "OOF" else (man_fold == scope)
            for cname in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
                row = {"pair": "G1-G1_no_graph", "scope": scope, "seed": int(seed), "true_class": cname}
                row.update(breakdown(man_y[sel], pa_all[sel], pb_all[sel], cname))
                ed_rows.append(row)
    ed = pd.DataFrame(ed_rows)
    # add mean rows
    num_cols = [c for c in ed.columns if c not in ("pair", "scope", "seed", "true_class")
                and ed[c].dtype != object and c not in ("conservation_ok", "attack_both_wrong_conservation_ok")]
    mean_rows = []
    for scope in SCOPES:
        for cname in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
            sub = ed[(ed["scope"] == scope) & (ed["true_class"] == cname)]
            r = {"pair": "G1-G1_no_graph", "scope": scope, "seed": "mean", "true_class": cname}
            for c in num_cols:
                r[c] = float(sub[c].mean())
            mean_rows.append(r)
    ed_full = pd.concat([ed, pd.DataFrame(mean_rows)], ignore_index=True)
    ed_full.to_csv(out / "error_decomposition_recomputed.csv", index=False)

    want = pd.read_csv(ROOT / ERROR_DECOMP_REL)
    want["seed"] = want["seed"].astype(str)
    ed_cmp = ed_full.copy()
    ed_cmp["seed"] = ed_cmp["seed"].astype(str)
    key = ["pair", "scope", "seed", "true_class"]
    j = want.merge(ed_cmp, on=key, suffixes=("_120b", "_ours"), how="outer", indicator=True)
    compare_cols = ["n_support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct",
                    "both_wrong", "both_wrong_both_normal", "both_wrong_G1_normal_no_graph_wrong_type",
                    "both_wrong_no_graph_normal_G1_wrong_type", "both_wrong_both_wrong_attack_type",
                    "both_wrong_attack_categories_sum", "both_wrong_normal_truth"]
    mismatches = []
    n_cells = 0
    for _, r in j.iterrows():
        for c in compare_cols:
            if pd.isna(r.get(c + "_120b")) and pd.isna(r.get(c + "_ours")):
                continue
            n_cells += 1
            a = float(r[c + "_120b"]); b = float(r[c + "_ours"])
            if abs(a - b) > 1e-9:
                mismatches.append({"key": {k: r[k] for k in key}, "column": c, "120b": a, "ours": b})
    # verify only_*_other_anomaly_miss / type_confusion against same_key_2x2.csv
    sk = pd.read_csv(ROOT / SAME_KEY_2X2_REL)
    sk["seed"] = sk["seed"].astype(str)
    comp_sk = ed_full.copy(); comp_sk["seed"] = comp_sk["seed"].astype(str)
    j2 = sk.merge(comp_sk, on=["pair", "scope", "seed", "true_class"], suffixes=("_120b", "_ours"), how="inner")
    sk_checks = 0
    sk_mismatch = []
    for _, r in j2.iterrows():
        pairs = [("support", "n_support")]
        pairs += [(c, c) for c in ["both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong",
                                    "both_wrong_both_normal", "both_wrong_G1_normal_no_graph_wrong_type",
                                    "both_wrong_no_graph_normal_G1_wrong_type", "both_wrong_both_wrong_attack_type",
                                    "only_G1_correct_other_anomaly_miss", "only_G1_correct_other_type_confusion",
                                    "only_G1_no_graph_correct_other_anomaly_miss",
                                    "only_G1_no_graph_correct_other_type_confusion"]]
        for c_120b, c_ours in pairs:
            a = r.get(c_120b); b = r.get(c_ours)
            if pd.isna(a):
                continue
            sk_checks += 1
            if abs(float(a) - float(b)) > 1e-9:
                sk_mismatch.append({"key": [r[k] for k in ("scope", "seed", "true_class")], "column": c_120b,
                                    "120b": float(a), "ours": float(b)})
    ed_check = {
        "rows_120b": int(len(want)), "rows_ours": int(len(ed_full)),
        "key_match": bool((j["_merge"] == "both").all()), "n_cells_compared": n_cells,
        "n_mismatches": len(mismatches), "mismatches": mismatches[:20],
        "same_key_2x2_cells_compared": sk_checks, "same_key_2x2_mismatches": len(sk_mismatch),
        "same_key_2x2_mismatch_detail": sk_mismatch[:20],
        "all_passed": bool(len(mismatches) == 0 and len(sk_mismatch) == 0 and (j["_merge"] == "both").all()),
    }
    write_json(out / "error_decomposition_check.json", ed_check)

    # ---------- complementarity tables per seed/fold/class + net class changes ----------
    print("[g3-indep] complementarity and net class changes ...", flush=True)
    comp_rows = []
    net_rows = []
    for seed in SEEDS:
        pa_all = arms["G1"][seed]["pred"].to_numpy(dtype=np.int64)
        pb_all = arms["G1_no_graph"][seed]["pred"].to_numpy(dtype=np.int64)
        for scope in SCOPES:
            sel = np.ones(len(man), dtype=bool) if scope == "OOF" else (man_fold == scope)
            for cname in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
                r = {"seed": int(seed), "scope": scope, "true_class": cname, "n": int(sel.sum())}
                r.update(breakdown(man_y[sel], pa_all[sel], pb_all[sel], cname))
                comp_rows.append(r)
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out / "complementarity_by_seed_fold_class.csv", index=False)

    # net class changes per seed/scope, and conservation with accuracy delta
    net_cons = []
    for seed in SEEDS:
        for scope in SCOPES:
            sub = comp[(comp["seed"] == seed) & (comp["scope"] == scope) & (comp["true_class"].isin(CLASSES))]
            net = sub["net_correct_G1_minus_no_graph"].to_numpy(dtype=np.int64)
            n = int(sub["n_support"].sum())
            acc_g1 = float(mdf[(mdf["arm"] == "G1") & (mdf["seed"] == seed) & (mdf["scope"] == scope)]["accuracy"].iloc[0])
            acc_ng = float(mdf[(mdf["arm"] == "G1_no_graph") & (mdf["seed"] == seed) & (mdf["scope"] == scope)]["accuracy"].iloc[0])
            delta_correct = int(net.sum())
            delta_acc_count = round((acc_g1 - acc_ng) * n)
            for i, cname in enumerate(CLASSES):
                net_rows.append({"seed": int(seed), "scope": scope, "true_class": cname,
                                 "support": int(sub["n_support"].iloc[i]),
                                 "only_G1_correct": int(sub["only_G1_correct"].iloc[i]),
                                 "only_no_graph_correct": int(sub["only_G1_no_graph_correct"].iloc[i]),
                                 "net_correct_G1_minus_no_graph": int(net[i]),
                                 "net_rate_per_support": float(net[i] / max(int(sub["n_support"].iloc[i]), 1)),
                                 "recall_G1": float(mdf[(mdf["arm"] == "G1") & (mdf["seed"] == seed) & (mdf["scope"] == scope)][f"recall_{cname}"].iloc[0]),
                                 "recall_G1_no_graph": float(mdf[(mdf["arm"] == "G1_no_graph") & (mdf["seed"] == seed) & (mdf["scope"] == scope)][f"recall_{cname}"].iloc[0])})
            net_cons.append({"seed": int(seed), "scope": scope, "n": n,
                             "sum_net_class_changes": delta_correct,
                             "accuracy_delta_times_n": int(delta_acc_count),
                             "diff": int(delta_correct - delta_acc_count),
                             "conservation_ok": bool(delta_correct == delta_acc_count)})
    netdf = pd.DataFrame(net_rows)
    netdf.to_csv(out / "net_class_changes.csv", index=False)
    pd.DataFrame(net_cons).to_csv(out / "net_class_conservation.csv", index=False)

    # sign-repeat matrix across seed x fold cells for each class
    sign_rows = []
    for cname in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
        for scope in ["fold_a", "fold_b", "OOF"]:
            sub = comp[(comp["scope"] == scope) & (comp["true_class"] == cname)].sort_values("seed")
            net = sub["net_correct_G1_minus_no_graph"].to_numpy(dtype=np.int64)
            sign_rows.append({
                "true_class": cname, "scope": scope,
                "net_G1_minus_no_graph_by_seed": {str(int(s)): int(v) for s, v in zip(sub["seed"], net)},
                "n_seeds": int(len(net)),
                "n_G1_favored": int((net > 0).sum()), "n_no_graph_favored": int((net < 0).sum()),
                "n_tie": int((net == 0).sum()),
                "min_net": int(net.min()), "max_net": int(net.max()),
                "both_directions_present_seeds": int(((sub["only_G1_correct"] > 0) & (sub["only_G1_no_graph_correct"] > 0)).sum()),
                "all_seeds_have_both_directions": bool(((sub["only_G1_correct"] > 0) & (sub["only_G1_no_graph_correct"] > 0)).all()),
            })
    sign = pd.DataFrame(sign_rows)
    sign.to_csv(out / "sign_repeat_matrix.csv", index=False)

    # cell-level attack direction: 6 seed x fold cells
    cell_rows = []
    for seed in SEEDS:
        for fold in FOLDS:
            sub = comp[(comp["seed"] == seed) & (comp["scope"] == fold) & (comp["true_class"] == "ALL_ATTACK")].iloc[0]
            cell_rows.append({"seed": int(seed), "fold": fold,
                              "only_G1_correct_attack": int(sub["only_G1_correct"]),
                              "only_no_graph_correct_attack": int(sub["only_G1_no_graph_correct"]),
                              "net_attack_G1_minus_no_graph": int(sub["net_correct_G1_minus_no_graph"]),
                              "attack_favored_arm": "G1" if sub["net_correct_G1_minus_no_graph"] > 0 else "G1_no_graph"})
    cell_df = pd.DataFrame(cell_rows)
    cell_df.to_csv(out / "attack_direction_by_seed_fold.csv", index=False)

    # ---------- window analysis ----------
    print("[g3-indep] window concentration ...", flush=True)
    win_rows = []
    for seed in SEEDS:
        pa = arms["G1"][seed]["pred"].to_numpy(dtype=np.int64)
        pb = arms["G1_no_graph"][seed]["pred"].to_numpy(dtype=np.int64)
        dfw = pd.DataFrame({"fold": man_fold, "window_key": man["window_key"].astype(str).to_numpy(),
                            "avail_window": man["avail_window"].astype(str).to_numpy(),
                            "y": man_y, "a": pa, "b": pb})
        for (fold, wk, aw), g in dfw.groupby(["fold", "window_key", "avail_window"], sort=True):
            c = breakdown(g["y"].to_numpy(), g["a"].to_numpy(), g["b"].to_numpy(), "ALL_CLASSES")
            ca = breakdown(g["y"].to_numpy(), g["a"].to_numpy(), g["b"].to_numpy(), "ALL_ATTACK")
            cn = breakdown(g["y"].to_numpy(), g["a"].to_numpy(), g["b"].to_numpy(), "Normal")
            row = {"seed": int(seed), "fold": fold, "window_key": wk, "avail_window": aw,
                   "n": c["n_support"], "n_attack": ca["n_support"], "n_normal": cn["n_support"],
                   "only_G1_correct": c["only_G1_correct"],
                   "only_no_graph_correct": c["only_G1_no_graph_correct"],
                   "both_correct": c["both_correct"], "both_wrong": c["both_wrong"],
                   "net_correct_G1_minus_no_graph": c["net_correct_G1_minus_no_graph"],
                   "only_G1_correct_attack": ca["only_G1_correct"],
                   "only_no_graph_correct_attack": ca["only_G1_no_graph_correct"],
                   "net_attack": ca["net_correct_G1_minus_no_graph"],
                   "only_G1_correct_normal": cn["only_G1_correct"],
                   "only_no_graph_correct_normal": cn["only_G1_no_graph_correct"],
                   "net_normal": cn["net_correct_G1_minus_no_graph"]}
            for cname in CLASSES:
                row[f"n_{cname}"] = int((g["y"] == CLASSES.index(cname)).sum())
            win_rows.append(row)
    win = pd.DataFrame(win_rows)
    win.to_csv(out / "window_contribution.csv", index=False)

    conc: Dict[str, Any] = {"by_seed": [], "by_seed_fold": []}
    for seed in SEEDS:
        w = win[win["seed"] == seed]
        absnet = w["net_correct_G1_minus_no_graph"].abs().sort_values(ascending=False)
        tot = float(absnet.sum())
        absatk = w["net_attack"].abs().sort_values(ascending=False)
        totatk = float(absatk.sum())
        conc["by_seed"].append({
            "seed": int(seed), "n_windows": int(len(w)),
            "n_windows_net_G1_favored": int((w["net_correct_G1_minus_no_graph"] > 0).sum()),
            "n_windows_net_no_graph_favored": int((w["net_correct_G1_minus_no_graph"] < 0).sum()),
            "n_windows_net_zero": int((w["net_correct_G1_minus_no_graph"] == 0).sum()),
            "sum_abs_net": tot,
            "top1_share_abs_net": float(absnet.iloc[0] / tot) if tot else None,
            "top3_share_abs_net": float(absnet.iloc[:3].sum() / tot) if tot else None,
            "top10_share_abs_net": float(absnet.iloc[:10].sum() / tot) if tot else None,
            "sum_abs_net_attack": totatk,
            "attack_top1_share_abs_net": float(absatk.iloc[0] / totatk) if totatk else None,
            "attack_top3_share_abs_net": float(absatk.iloc[:3].sum() / totatk) if totatk else None,
            "only_no_graph_correct_attack": int(w["only_no_graph_correct_attack"].sum()),
            "only_G1_correct_attack": int(w["only_G1_correct_attack"].sum()),
            "normal_net": int(w["net_normal"].sum()),
            "normal_only_G1": int(w["only_G1_correct_normal"].sum()),
            "normal_only_no_graph": int(w["only_no_graph_correct_normal"].sum()),
            "n_windows_normal_net_G1_favored": int((w["net_normal"] > 0).sum()),
            "n_windows_normal_net_no_graph_favored": int((w["net_normal"] < 0).sum()),
            "n_windows_normal_net_zero": int((w["net_normal"] == 0).sum()),
        })
    # top windows per seed and per (seed, fold)
    top_rows = []
    for seed in SEEDS:
        for fold in FOLDS:
            w = win[(win["seed"] == seed) & (win["fold"] == fold)].copy()
            w["abs_net"] = w["net_correct_G1_minus_no_graph"].abs()
            for _, r in w.sort_values("abs_net", ascending=False).head(5).iterrows():
                top_rows.append({**{k: r[k] for k in ["seed", "fold", "window_key", "n", "n_attack", "n_normal",
                                                       "only_G1_correct", "only_no_graph_correct",
                                                       "net_correct_G1_minus_no_graph", "net_attack", "net_normal",
                                                       "only_G1_correct_attack", "only_no_graph_correct_attack"]},
                                 "share_of_fold_abs_net": float(r["abs_net"] / max(w["abs_net"].sum(), 1))})
    pd.DataFrame(top_rows).to_csv(out / "top_windows_by_seed_fold.csv", index=False)

    # same-window sign agreement across seeds
    piv = win.pivot_table(index=["fold", "window_key"], columns="seed",
                          values="net_correct_G1_minus_no_graph", aggfunc="sum")
    piv = piv.dropna()
    sign_agree = []
    for (fold, wk), r in piv.iterrows():
        vals = np.array([r[42], r[2027], r[3407]], dtype=float)
        nz = vals[vals != 0]
        sign_agree.append({"fold": fold, "window_key": wk,
                           "net_seed_42": int(r[42]), "net_seed_2027": int(r[2027]), "net_seed_3407": int(r[3407]),
                           "all_same_sign_nonzero": bool(len(nz) == 3 and (np.all(nz > 0) or np.all(nz < 0))),
                           "all_G1_favored": bool(np.all(vals > 0)),
                           "all_no_graph_favored": bool(np.all(vals < 0)),
                           "sum_abs_net": float(np.abs(vals).sum())})
    sa = pd.DataFrame(sign_agree)
    sa.to_csv(out / "window_sign_agreement.csv", index=False)
    tot_abs = float(sa["sum_abs_net"].sum())
    conc["same_window_sign_agreement"] = {
        "n_windows": int(len(sa)),
        "n_all_three_same_sign_nonzero": int(sa["all_same_sign_nonzero"].sum()),
        "share_abs_net_all_three_same_sign": float(sa.loc[sa["all_same_sign_nonzero"], "sum_abs_net"].sum() / tot_abs) if tot_abs else None,
        "n_all_G1_favored": int(sa["all_G1_favored"].sum()),
        "n_all_no_graph_favored": int(sa["all_no_graph_favored"].sum()),
        "share_abs_net_all_no_graph_favored": float(sa.loc[sa["all_no_graph_favored"], "sum_abs_net"].sum() / tot_abs) if tot_abs else None,
        "share_abs_net_all_G1_favored": float(sa.loc[sa["all_G1_favored"], "sum_abs_net"].sum() / tot_abs) if tot_abs else None,
    }
    write_json(out / "window_concentration.json", conc)

    # ---------- 120A fixed-FPR diagnostic (existing audit evidence) ----------
    roc = pd.read_csv(ROOT / ROC_120A_REL)
    fpr_rows = []
    for (fold, cap, model), g in roc.groupby(["fold", "cap", "model"]):
        fpr_rows.append({"fold": fold, "cap": float(cap), "model": model, "n_seeds": int(len(g)),
                         "mean_attack_recall": float(g["attack_recall"].mean()),
                         "min_attack_recall": float(g["attack_recall"].min()),
                         "max_attack_recall": float(g["attack_recall"].max()),
                         "mean_actual_fpr": float(g["actual_fpr"].mean())})
    fpr = pd.DataFrame(fpr_rows)
    # per-seed differences at each cap/fold
    diff_rows = []
    for fold in FOLDS:
        for cap in sorted(roc["cap"].unique()):
            for metric in ["attack_recall"]:
                g1 = roc[(roc["fold"] == fold) & (roc["cap"] == cap) & (roc["model"] == "G1")].sort_values("seed")
                ng = roc[(roc["fold"] == fold) & (roc["cap"] == cap) & (roc["model"] == "G1_no_graph")].sort_values("seed")
                d = g1[metric].to_numpy() - ng[metric].to_numpy()
                diff_rows.append({"fold": fold, "cap": float(cap),
                                  "G1_by_seed": {str(int(s)): float(v) for s, v in zip(g1["seed"], g1[metric])},
                                  "no_graph_by_seed": {str(int(s)): float(v) for s, v in zip(ng["seed"], ng[metric])},
                                  "delta_G1_minus_no_graph_by_seed": {str(int(s)): float(v) for s, v in zip(g1["seed"], d)},
                                  "G1_led_seeds": int((d > 0).sum()), "no_graph_led_seeds": int((d < 0).sum())})
    fpr.to_csv(out / "fixed_fpr_120a_summary.csv", index=False)
    write_json(out / "fixed_fpr_120a_detail.json", {"source": ROC_120A_REL,
                                                    "per_fold_cap_seed": diff_rows,
                                                    "note": "120A development-set empirical ROC diagnostic; uses validation labels; not a deployment threshold."})
    # cross-check 120A table values (rounded to 2dp percent)
    expected_120a = {
        ("fold_a", 0.001, "G1"): 0.7361, ("fold_a", 0.001, "G1_no_graph"): 0.7642,
        ("fold_a", 0.005, "G1"): 0.7623, ("fold_a", 0.005, "G1_no_graph"): 0.7858,
        ("fold_a", 0.01, "G1"): 0.7807, ("fold_a", 0.01, "G1_no_graph"): 0.8010,
        ("fold_b", 0.001, "G1"): 0.9708, ("fold_b", 0.001, "G1_no_graph"): 0.9350,
        ("fold_b", 0.005, "G1"): 0.9807, ("fold_b", 0.005, "G1_no_graph"): 0.9928,
        ("fold_b", 0.01, "G1"): 0.9823, ("fold_b", 0.01, "G1_no_graph"): 0.9945,
    }
    fpr_checks = []
    for k, exp in expected_120a.items():
        got = float(fpr[(fpr["fold"] == k[0]) & (np.isclose(fpr["cap"], k[1])) & (fpr["model"] == k[2])]["mean_attack_recall"].iloc[0])
        fpr_checks.append({"fold": k[0], "cap": k[1], "model": k[2], "expected_120a": exp,
                           "recomputed_rounded": round(got, 4), "abs_diff": abs(exp - round(got, 4)),
                           "passed": bool(abs(exp - round(got, 4)) <= 1e-6)})
    fpr_check = {"all_passed": bool(all(c["passed"] for c in fpr_checks)), "checks": fpr_checks}
    write_json(out / "fixed_fpr_120a_check.json", fpr_check)

    # ---------- aggregate summaries ----------
    ed_check_ok = ed_check["all_passed"]
    main_ok = bool(all(c["passed"] for c in main_checks))
    delta_ok = bool(all(c["passed"] for c in delta_checks))

    # key aggregate: per class across 3 seeds x 2 folds + OOF
    agg_class = []
    for cname in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
        sub = comp[(comp["true_class"] == cname) & (comp["scope"].isin(FOLDS))]
        agg_class.append({
            "true_class": cname,
            "only_G1_correct_6cells": int(sub["only_G1_correct"].sum()),
            "only_no_graph_correct_6cells": int(sub["only_G1_no_graph_correct"].sum()),
            "both_wrong_6cells": int(sub["both_wrong"].sum()),
            "net_G1_minus_no_graph_6cells": int(sub["net_correct_G1_minus_no_graph"].sum()),
            "cells_G1_favored": int((sub["net_correct_G1_minus_no_graph"] > 0).sum()),
            "cells_no_graph_favored": int((sub["net_correct_G1_minus_no_graph"] < 0).sum()),
            "cells_both_directions_present": int(((sub["only_G1_correct"] > 0) & (sub["only_G1_no_graph_correct"] > 0)).sum()),
            "only_G1_correct_other_miss": int(sub["only_G1_correct_no_graph_pred_Normal"].sum()),
            "only_G1_correct_other_type": int(sub[[f"only_G1_correct_no_graph_pred_{c}" for c in CLASSES[1:]]].to_numpy().sum()),
            "only_no_graph_correct_other_miss": int(sub["only_no_graph_correct_G1_pred_Normal"].sum()),
            "only_no_graph_correct_other_type": int(sub[[f"only_no_graph_correct_G1_pred_{c}" for c in CLASSES[1:]]].to_numpy().sum()),
        })
    agg_df = pd.DataFrame(agg_class)
    agg_df.to_csv(out / "class_complementarity_6cells.csv", index=False)

    summary = {
        "generated_at": now_iso(),
        "role": "G3 Phase 1 independent-model analysis of 120B G1 vs G1_no_graph; no training; no same-model branch masking mixed in",
        "rows_per_seed": {str(s): int(len(man)) for s in SEEDS},
        "total_rows": int(3 * len(man)),
        "checks": {
            "error_decomposition": ed_check,
            "main_table": {"n_checks": len(main_checks), "n_failed": int(sum(1 for c in main_checks if not c["passed"])), "all_passed": main_ok},
            "paired_deltas": {"n_checks": len(delta_checks), "n_failed": int(sum(1 for c in delta_checks if not c["passed"])), "all_passed": delta_ok},
            "fixed_fpr_120a": fpr_check,
            "net_class_conservation": {"all_passed": bool(all(r["conservation_ok"] for r in net_cons)), "rows": net_cons},
            "g1_replay_vs_original_m4b": "0 flips, max|Δp|<=1e-5 for all 3 seeds",
        },
        "weighting_checks": weight_checks,
        "class_complementarity_6cells": agg_df.to_dict(orient="records"),
        "attack_direction_by_seed_fold": cell_df.to_dict(orient="records"),
        "sign_repeat_by_class_scope": sign.to_dict(orient="records"),
        "window_concentration": conc,
        "net_class_changes": netdf.to_dict(orient="records"),
        "caveats": [
            "Two-fold development set; folds share sessions/hosts/services; validation labels participated in early stopping; no independent sealed test.",
            "Per-row only-G1-correct / only-no_graph-correct are post-hoc oracle counts, not achievable gains from a gate or selector.",
            "120A fixed-FPR diagnostic uses validation labels and describes ranking only; not a deployment threshold.",
            "G1 and G1_no_graph are independently trained models (different graph branches; same seeds/initialisation scheme); the comparison is not a same-weight branch ablation.",
        ],
    }
    write_json(out / "summary.json", summary)

    # ---------- findings.md ----------
    md = []
    md.append("# G3 Phase 1 — independent-model evidence from 120B (G1 vs G1_no_graph)\n")
    md.append(f"Generated {now_iso()} by `{Path(__file__).name}`. Source: frozen 120B predictions, 2,112,576 OOF rows (704,192 unique flows per seed, 3 seeds). "
              "**Independent trained models**, not same-weight branch masking.\n")
    md.append("## Verification\n")
    md.append(f"- 120B four-way error decomposition reproduced: {ed_check['n_cells_compared']} cells compared, {ed_check['n_mismatches']} mismatches; "
              f"same_key_2x2: {ed_check['same_key_2x2_cells_compared']} cells, {ed_check['same_key_2x2_mismatches']} mismatches → **{ed_check_ok}**.")
    md.append(f"- 120B main table: {len(main_checks)} checks, all passed **{main_ok}**; paired deltas: {len(delta_checks)} checks, all passed **{delta_ok}**.")
    md.append(f"- 120A fixed-FPR table reproduced: **{fpr_check['all_passed']}**; net class-change conservation: **{summary['checks']['net_class_conservation']['all_passed']}**.\n")
    md.append("## Headline numbers (120B, independently recomputed)\n")
    oof_delta = {}
    for metric in ["accuracy", "macro_f1_fixed5", "anomaly_recall", "normal_fp_rate", "type_confusion_rate"]:
        vals = [r["delta_A_minus_B"] for r in delta_rows if r["scope"] == "OOF" and r["metric"] == metric]
        oof_delta[metric] = float(np.mean(vals))
    md.append("| seed | accuracy Δ | Macro-F1 Δ | anomaly recall Δ | normal FP rate Δ | type-confusion Δ |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for seed in SEEDS:
        r = {x["metric"]: x["delta_A_minus_B"] for x in delta_rows if x["scope"] == "OOF" and x["seed"] == seed}
        md.append(f"| {seed} | {r['accuracy']:+.6f} | {r['macro_f1_fixed5']:+.6f} | {r['anomaly_recall']:+.6f} | {r['normal_fp_rate']:+.6f} | {r['type_confusion_rate']:+.6f} |")
    md.append(f"| mean | {oof_delta.get('accuracy', float('nan')):+.6f} | {oof_delta.get('macro_f1_fixed5', float('nan')):+.6f} | {oof_delta.get('anomaly_recall', float('nan')):+.6f} | {oof_delta.get('normal_fp_rate', float('nan')):+.6f} | {oof_delta.get('type_confusion_rate', float('nan')):+.6f} |")
    md.append("\n(Δ = G1 − G1_no_graph.)\n")
    md.append("Weighting checks: group-equal Macro-F1 mean Δ = "
              f"{weight_checks['group_equal_macro_f1']['mean_delta']:+.6f} ({weight_checks['group_equal_macro_f1']['n_positive']}/3 seeds positive); "
              f"fold-equal Macro-F1 mean Δ = {weight_checks['fold_equal_macro_f1']['mean_delta']:+.6f} "
              f"({weight_checks['fold_equal_macro_f1']['n_positive']}/3 seeds positive).\n")
    md.append("## Where complementarity lives (6 seed×fold cells; pooled counts)\n")
    md.append("| true class | only G1 correct | only no_graph correct | net (G1−no_graph) | cells G1-favored | cells no_graph-favored | cells with both directions |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in agg_df.to_dict(orient="records"):
        md.append(f"| {r['true_class']} | {r['only_G1_correct_6cells']} | {r['only_no_graph_correct_6cells']} | "
                  f"{r['net_G1_minus_no_graph_6cells']:+d} | {r['cells_G1_favored']}/6 | {r['cells_no_graph_favored']}/6 | {r['cells_both_directions_present']}/6 |")
    md.append("\nPer-class detail (rescues split by the other arm's prediction):\n")
    md.append("| true class | only G1: no_graph→Normal | only G1: no_graph→wrong type | only no_graph: G1→Normal | only no_graph: G1→wrong type |")
    md.append("|---|---:|---:|---:|---:|")
    for r in agg_df.to_dict(orient="records"):
        md.append(f"| {r['true_class']} | {r['only_G1_correct_other_miss']} | {r['only_G1_correct_other_type']} | "
                  f"{r['only_no_graph_correct_other_miss']} | {r['only_no_graph_correct_other_type']} |")
    md.append("\n## Attack direction by seed × fold (ALL_ATTACK)\n")
    md.append("| seed | fold | only G1 correct | only no_graph correct | net | favored |")
    md.append("|---|---|---:|---:|---:|---|")
    for r in cell_df.to_dict(orient="records"):
        md.append(f"| {r['seed']} | {r['fold']} | {r['only_G1_correct_attack']} | {r['only_no_graph_correct_attack']} | "
                  f"{r['net_attack_G1_minus_no_graph']:+d} | {r['attack_favored_arm']} |")
    md.append("\n## Net class changes per seed (OOF)\n")
    md.append("| seed | class | only G1 | only no_graph | net | Δrecall |")
    md.append("|---|---|---:|---:|---:|---:|")
    for seed in SEEDS:
        sub = netdf[(netdf["seed"] == seed) & (netdf["scope"] == "OOF")]
        for _, r in sub.iterrows():
            if r["true_class"] == "Normal":
                continue
            md.append(f"| {seed} | {r['true_class']} | {r['only_G1_correct']} | {r['only_no_graph_correct']} | "
                      f"{r['net_correct_G1_minus_no_graph']:+d} | {r['recall_G1'] - r['recall_G1_no_graph']:+.6f} |")
        nr = netdf[(netdf["seed"] == seed) & (netdf["scope"] == "OOF") & (netdf["true_class"] == "Normal")].iloc[0]
        md.append(f"| {seed} | Normal | {nr['only_G1_correct']} | {nr['only_no_graph_correct']} | {nr['net_correct_G1_minus_no_graph']:+d} | {nr['recall_G1'] - nr['recall_G1_no_graph']:+.6f} |")
    md.append("\nConservation: sum of per-class net changes equals accuracy Δ × n for every seed/scope: "
              f"{summary['checks']['net_class_conservation']['all_passed']}.\n")
    md.append("## Window concentration\n")
    md.append("| seed | windows | G1-favored windows | no_graph-favored windows | top1 share of Σ|net| | top3 | top10 | attack top1 share | normal net | normal only G1 / only no_graph |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in conc["by_seed"]:
        md.append(f"| {r['seed']} | {r['n_windows']} | {r['n_windows_net_G1_favored']} | {r['n_windows_net_no_graph_favored']} | "
                  f"{r['top1_share_abs_net']:.3f} | {r['top3_share_abs_net']:.3f} | {r['top10_share_abs_net']:.3f} | "
                  f"{r['attack_top1_share_abs_net']:.3f} | {r['normal_net']:+d} | {r['normal_only_G1']} / {r['normal_only_no_graph']} |")
    md.append("\nSame-window sign agreement across all three seeds: "
              f"{conc['same_window_sign_agreement']['n_all_three_same_sign_nonzero']}/{conc['same_window_sign_agreement']['n_windows']} windows; "
              f"share of Σ|net|: {conc['same_window_sign_agreement']['share_abs_net_all_three_same_sign']:.3f}; "
              f"all-three-G1-favored: {conc['same_window_sign_agreement']['n_all_G1_favored']} windows "
              f"(share {conc['same_window_sign_agreement']['share_abs_net_all_G1_favored']:.3f}); "
              f"all-three-no_graph-favored: {conc['same_window_sign_agreement']['n_all_no_graph_favored']} windows "
              f"(share {conc['same_window_sign_agreement']['share_abs_net_all_no_graph_favored']:.3f}).\n")
    top = pd.read_csv(out / "top_windows_by_seed_fold.csv")
    md.append("Top |net| windows per seed×fold (top 3 shown):\n")
    md.append("| seed | fold | window | n | n_attack | only G1 | only no_graph | net | net attack | net normal |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for seed in SEEDS:
        for fold in FOLDS:
            sub = top[(top["seed"] == seed) & (top["fold"] == fold)].head(3)
            for _, r in sub.iterrows():
                md.append(f"| {seed} | {fold} | {r['window_key']} | {r['n']} | {r['n_attack']} | {r['only_G1_correct']} | "
                          f"{r['only_no_graph_correct']} | {r['net_correct_G1_minus_no_graph']:+d} | {r['net_attack']:+d} | {r['net_normal']:+d} |")
    md.append("\n## 120A fixed-FPR diagnostic (existing evidence, no new thresholds)\n")
    md.append("| fold | cap | G1 mean attack recall | no_graph mean attack recall | G1-led seeds |")
    md.append("|---|---:|---:|---:|---|")
    for d in diff_rows:
        gg = fpr[(fpr["fold"] == d["fold"]) & (np.isclose(fpr["cap"], d["cap"])) & (fpr["model"] == "G1")]["mean_attack_recall"].iloc[0]
        ng = fpr[(fpr["fold"] == d["fold"]) & (np.isclose(fpr["cap"], d["cap"])) & (fpr["model"] == "G1_no_graph")]["mean_attack_recall"].iloc[0]
        md.append(f"| {d['fold']} | {d['cap'] * 100:.1f}% | {gg * 100:.2f}% | {ng * 100:.2f}% | {d['G1_led_seeds']}/3 |")
    md.append("\nThis is a development-set empirical ROC using validation labels; it describes ranking only and does not provide a deployment threshold.\n")
    md.append("## Files\n")
    md.append("- `error_decomposition_recomputed.csv`, `error_decomposition_check.json`")
    md.append("- `metrics_by_seed_fold_arm.csv`, `paired_deltas_recomputed.csv`")
    md.append("- `complementarity_by_seed_fold_class.csv`, `class_complementarity_6cells.csv`, `net_class_changes.csv`, `net_class_conservation.csv`")
    md.append("- `sign_repeat_matrix.csv`, `attack_direction_by_seed_fold.csv`")
    md.append("- `window_contribution.csv`, `window_concentration.json`, `top_windows_by_seed_fold.csv`, `window_sign_agreement.csv`")
    md.append("- `fixed_fpr_120a_summary.csv`, `fixed_fpr_120a_detail.json`, `fixed_fpr_120a_check.json`")
    md.append("- `summary.json`, `manifest.json`, `checksums.txt`")
    (out / "findings.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # manifest
    manifest = {
        "generated_at": now_iso(),
        "task": "docs/121 §5 G3 evidence analysis — independent-model part (120B G1 vs G1_no_graph)",
        "command": sys.argv,
        "script": {"path": str(Path(__file__).resolve().relative_to(ROOT)),
                   "sha256": sha256_file(Path(__file__).resolve())},
        "env": {"platform": platform.platform(), "python": sys.version.split()[0],
                "torch": __import__("torch").__version__ if "torch" in sys.modules else None,
                "numpy": np.__version__, "pandas": pd.__version__, **git_info()},
        "inputs": {
            "prepared_manifest": {"path": PREPARED_MANIFEST_REL, "sha256": sha256_file(ROOT / PREPARED_MANIFEST_REL)},
            "oof_predictions": input_hashes,
            "main_table_120b": {"path": MAIN_TABLE_REL, "sha256": sha256_file(ROOT / MAIN_TABLE_REL)},
            "paired_deltas_120b": {"path": PAIRED_DELTAS_REL, "sha256": sha256_file(ROOT / PAIRED_DELTAS_REL)},
            "error_decomposition_120b": {"path": ERROR_DECOMP_REL, "sha256": sha256_file(ROOT / ERROR_DECOMP_REL)},
            "same_key_2x2_120b": {"path": SAME_KEY_2X2_REL, "sha256": sha256_file(ROOT / SAME_KEY_2X2_REL)},
            "group_equal_120b": {"path": GROUP_EQUAL_REL, "sha256": sha256_file(ROOT / GROUP_EQUAL_REL)},
            "fold_equal_120b": {"path": FOLD_EQUAL_REL, "sha256": sha256_file(ROOT / FOLD_EQUAL_REL)},
            "roc_120a": {"path": ROC_120A_REL, "sha256": sha256_file(ROOT / ROC_120A_REL)},
        },
        "outputs": {},
        "elapsed_s": round(time.time() - t0, 2),
    }
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name not in ("manifest.json", "checksums.txt"):
            manifest["outputs"][p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    write_json(out / "manifest.json", manifest)
    lines = [f"{m['sha256']}  {rel}" for rel, m in manifest["outputs"].items()]
    lines.append(f"{sha256_file(out / 'manifest.json')}  manifest.json")
    (out / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[g3-indep] done in {time.time() - t0:.1f}s; ed_check={ed_check_ok}, main={main_ok}, deltas={delta_ok}, fpr={fpr_check['all_passed']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
