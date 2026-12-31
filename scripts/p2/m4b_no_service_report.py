#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Report tables for the 121 G1_no_service run.

Three arms in one table: G1 (frozen M4-B replay), G1_no_service (new), and
G1_no_graph (120B predictions reused unchanged).  Primary contrast is
G1 - G1_no_service.  All numbers are recomputable from per-row OOF predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m4b_no_service_arch as ns  # noqa: E402
from scripts.p2 import m4b_no_service_common as nsc  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402

ARCH = ns.ARCH
FOLDS = nsc.FOLDS
SEEDS = nsc.SEEDS
ARMS = ["G1", ARCH, "G1_no_graph"]
ROLES = {"G1": "primary_comparison_baseline_replay (frozen M4-B, no retrain)",
         ARCH: "new_training (task 121, 6 runs)",
         "G1_no_graph": "auxiliary_120B_reused (no retrain)"}
CLASSES = ns.CLASSES
HIGHER_BETTER = ("macro_f1", "accuracy", "anomaly_recall", "attack_correct_rate", "DoS_recall",
                 "BruteForce_recall", "FTP_recall", "SSH_recall")
LOWER_BETTER = ("normal_fp_rate", "attack_to_normal_rate", "type_confusion_rate", "normal_fp_count",
                "attack_to_normal_count", "type_confusion_count")


def _ms(y, p):
    st = nsc.stats(y, p); an = nsc.anomaly_stats(y, p)
    row = {"n": st["n"], "accuracy": st["accuracy"], "macro_f1": st["macro_f1"],
           "anomaly_recall": an["anomaly_recall"], "normal_fp_rate": an["normal_fp_rate"],
           "normal_fp_count": an["normal_fp_count"], "attack_to_normal_rate": an["attack_to_normal_rate"],
           "attack_to_normal_count": an["attack_to_normal_count"],
           "type_confusion_rate": an["type_confusion_rate"], "type_confusion_count": an["type_confusion_count"],
           "attack_correct_rate": an["attack_correct_rate"], "attack_total": an["attack_total"],
           "normal_total": an["normal_total"]}
    for i, c in enumerate(CLASSES):
        row[f"{c}_recall"] = st["recall"][i]
    row["DoS_recall"] = st["recall"][2]; row["BruteForce_recall"] = st["recall"][3]
    return row, st, an


def load_preds(run_dir: Path, man: pd.DataFrame) -> Dict[Any, np.ndarray]:
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    out: Dict[Any, np.ndarray] = {}
    for seed in SEEDS:
        for arm in ARMS:
            if arm == "G1":
                p = run_dir / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet"
            else:
                p = run_dir / "arch/predictions" / f"{arm}_seed_{seed}_oof.parquet"
            d = pd.read_parquet(p)
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
            d = d.set_index(["session", "record"]).reindex(idx)
            if d["pred"].isna().any() or (d["y"].astype(int).to_numpy() != man["y"].to_numpy()).any():
                raise RuntimeError(f"{arm} seed {seed}: OOF alignment failure")
            out[(arm, seed)] = d["pred"].to_numpy(dtype=np.int64)
    return out


def group_weights(man: pd.DataFrame) -> Tuple[np.ndarray, int, pd.DataFrame]:
    g = pd.read_parquet(ROOT / "results/p2/m4_preflight_20261230_1608/scoring/group_assign.parquet")
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)
    base = man[["session", "record", "y"]].copy()
    base["session"] = base.session.astype(str); base["record"] = base.record.astype(int)
    ga = base.merge(g[["session", "record", "group_id", "group_size"]], on=["session", "record"], how="left", validate="1:1")
    if ga["group_id"].isna().any():
        raise RuntimeError("group_assign missing keys")
    return 1.0 / ga["group_size"].to_numpy(dtype=float), int(ga["group_id"].nunique()), ga


def group_stats(y, p, mask, w):
    yy = y[mask]; pp = p[mask]; ww = w[mask]
    m = np.bincount(yy * 5 + pp, weights=ww, minlength=25).reshape(5, 5)
    rs = m.sum(1); cs = m.sum(0); dg = m.diagonal()
    f1 = np.divide(2 * dg, np.maximum(rs + cs, 1e-300), out=np.zeros(5), where=(rs + cs) > 0)
    atk_w = float(rs[1:].sum()); atk_miss = float(m[1:, 0].sum()); nor_w = float(rs[0]); n_fp = float(m[0, 1:].sum())
    return {"n": int(mask.sum()), "group_weight_sum": float(ww.sum()),
            "accuracy": float(dg.sum() / ww.sum()), "macro_f1": float(f1.mean()),
            "anomaly_recall": float((atk_w - atk_miss) / atk_w) if atk_w > 0 else None,
            "normal_fp_rate": float(n_fp / nor_w) if nor_w > 0 else None,
            "attack_to_normal_rate": float(atk_miss / atk_w) if atk_w > 0 else None,
            "type_confusion_rate": float((atk_w - atk_miss - float(dg[1:].sum())) / atk_w) if atk_w > 0 else None,
            "DoS_recall": float(dg[2] / rs[2]) if rs[2] > 0 else None,
            "BruteForce_recall": float(dg[3] / rs[3]) if rs[3] > 0 else None}


def _mean(vals: Sequence[Any]) -> Any:
    a = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return float(np.mean(a)) if len(a) == len(vals) and a else None


def _std(vals: Sequence[Any]) -> Any:
    a = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return float(np.std(a, ddof=1)) if len(a) == len(vals) and len(a) > 1 else None


def worst_delta(cells: Sequence[Tuple[int, float]], metric: str) -> Dict[str, Any]:
    """Direction-aware worst: higher-better -> minimum, lower-better -> maximum; signs preserved."""
    valid = [(int(s), float(d)) for s, d in cells]
    if not valid:
        return {"worst_seed": None, "worst_delta": None}
    if metric in LOWER_BETTER:
        s, d = max(valid, key=lambda kv: kv[1])
    else:
        s, d = min(valid, key=lambda kv: kv[1])
    return {"worst_seed": int(s), "worst_delta": float(d)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(nsc.RUN_DIR))
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    cfg, _ = nsc.load_run_config(run_dir)
    data, man = nsc.load_manifest_and_data(cfg)
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    y = man["y"].to_numpy(dtype=np.int64)
    act = man["activity"].astype(str).to_numpy()
    fold = man["fold"].astype(str).to_numpy()
    masks = {"per_seed_oof": np.ones(len(y), dtype=bool), "fold_a": fold == "fold_a", "fold_b": fold == "fold_b"}
    ftp_mask = (fold == "fold_a") & (act == "FTP-Patator")
    ssh_mask = (fold == "fold_b") & (act == "SSH-Patator")
    preds = load_preds(run_dir, man)
    w, n_groups, _ga = group_weights(man)
    T: Dict[str, pd.DataFrame] = {}

    # ---------------- main table (per seed, per fold, OOF, fold-equal, group-equal, aggregates)
    rows = []
    for arm in ARMS:
        per = {}
        for seed in SEEDS:
            for scope, mask in masks.items():
                p = preds[(arm, seed)]
                row, st, an = _ms(y[mask], p[mask])
                row.update({"arm": arm, "role": ROLES[arm], "seed": int(seed), "scope": scope,
                            "fold": scope if scope.startswith("fold_") else "both"})
                # highlights inside the fold/OOF rows
                row["FTP_Patator_support"] = int(sum(1 for i in np.flatnonzero(ftp_mask) if mask[i]))
                row["FTP_Patator_recall"] = (float((p[ftp_mask] == y[ftp_mask]).sum() / masks["fold_a"].sum() * 0 + 0)
                                             if False else (float((p[ftp_mask & mask] == 3).mean()) if (ftp_mask & mask).any() else None))
                row["SSH_Patator_support"] = int((ssh_mask & mask).sum())
                row["SSH_Patator_recall"] = float((p[ssh_mask & mask] == 3).mean()) if (ssh_mask & mask).any() else None
                rows.append(row); per[(seed, scope)] = row
            # fold-equal per seed
            fe = {}
            for k in ("macro_f1", "accuracy", "anomaly_recall", "normal_fp_rate", "attack_to_normal_rate",
                      "type_confusion_rate", "DoS_recall", "BruteForce_recall"):
                fe[k] = float(np.mean([per[(seed, "fold_a")][k], per[(seed, "fold_b")][k]]))
            row = {"arm": arm, "role": ROLES[arm], "seed": int(seed), "scope": "fold_equal", "fold": "equal",
                   "n": int(len(y)), **fe}
            rows.append(row); per[(seed, "fold_equal")] = row
            # group-equal per seed (OOF)
            gs = group_stats(y, preds[(arm, seed)], masks["per_seed_oof"], w)
            row = {"arm": arm, "role": ROLES[arm], "seed": int(seed), "scope": "group_equal", "fold": "equal",
                   "n_groups": n_groups, **gs}
            rows.append(row); per[(seed, "group_equal")] = row
        for scope in ("per_seed_oof", "fold_a", "fold_b", "fold_equal", "group_equal"):
            metric_keys = [k for k in per[(SEEDS[0], scope)] if k not in ("arm", "role", "seed", "scope", "fold", "n", "n_groups")
                           and isinstance(per[(SEEDS[0], scope)][k], (int, float, type(None)))]
            for agg, fn in (("mean", _mean), ("std", _std)):
                row = {"arm": arm, "role": ROLES[arm], "seed": agg, "scope": scope,
                       "fold": scope if scope.startswith("fold_") else "both"}
                for k in metric_keys:
                    row[k] = fn([per[(s, scope)].get(k) for s in SEEDS])
                if scope == "group_equal":
                    row["n_groups"] = n_groups
                rows.append(row)
            # worst seed by each key is reported in paired table; here record per-metric worst seed
            row = {"arm": arm, "role": ROLES[arm], "seed": "worst", "scope": scope,
                   "fold": scope if scope.startswith("fold_") else "both"}
            for k in metric_keys:
                wd = worst_delta([(s, per[(s, scope)].get(k)) for s in SEEDS], k) if per[(SEEDS[0], scope)].get(k) is not None else {"worst_delta": None, "worst_seed": None}
                row[k] = wd["worst_delta"]; row[f"{k}_worst_seed"] = wd["worst_seed"]
            rows.append(row)
    main = pd.DataFrame(rows)
    main.to_csv(run_dir / "m4b_no_service_main_table.csv", index=False); T["main"] = main
    # ---------------- paired deltas
    contrasts = [("G1_minus_G1_no_service", "G1", ARCH), ("G1_no_service_minus_G1_no_graph", ARCH, "G1_no_graph"),
                 ("G1_minus_G1_no_graph", "G1", "G1_no_graph")]
    metric_list = ["macro_f1", "accuracy", "anomaly_recall", "normal_fp_rate", "normal_fp_count",
                   "attack_to_normal_rate", "attack_to_normal_count", "type_confusion_rate", "type_confusion_count",
                   "DoS_recall", "BruteForce_recall", "FTP_Patator_recall", "SSH_Patator_recall"]
    prow = []
    for cname, a, b in contrasts:
        for metric in metric_list:
            for scope in ("per_seed_oof", "fold_a", "fold_b", "fold_equal", "group_equal"):
                cells = []
                for seed in SEEDS:
                    av = float(main[(main.arm == a) & (main.scope == scope) & (main.seed.astype(str) == str(seed))][metric].iloc[0])
                    bv = float(main[(main.arm == b) & (main.scope == scope) & (main.seed.astype(str) == str(seed))][metric].iloc[0])
                    delta = av - bv
                    cells.append((seed, delta))
                    prow.append({"contrast": cname, "metric": metric, "scope": scope, "seed": int(seed),
                                 "A_arm": a, "B_arm": b, "A_value": av, "B_value": bv, "delta": delta,
                                 "direction": "lower_better" if metric in LOWER_BETTER else "higher_better",
                                 "sign": ("+" if delta > 0 else ("-" if delta < 0 else "0"))})
                deltas = [d for _, d in cells]
                wd = worst_delta(cells, metric)
                prow.append({"contrast": cname, "metric": metric, "scope": scope, "seed": "mean",
                             "A_arm": a, "B_arm": b, "A_value": None, "B_value": None,
                             "delta": float(np.mean(deltas)), "direction": "lower_better" if metric in LOWER_BETTER else "higher_better",
                             "sign": None, "mean": float(np.mean(deltas)), "std": float(np.std(deltas, ddof=1)),
                             "pos_count": int(sum(1 for d in deltas if d > 0)), "neg_count": int(sum(1 for d in deltas if d < 0)),
                             "zero_count": int(sum(1 for d in deltas if d == 0))})
                prow.append({"contrast": cname, "metric": metric, "scope": scope, "seed": "worst",
                             "A_arm": a, "B_arm": b, "A_value": None, "B_value": None,
                             "delta": wd["worst_delta"], "worst_seed": wd["worst_seed"],
                             "direction": "lower_better" if metric in LOWER_BETTER else "higher_better", "sign": None})
    paired = pd.DataFrame(prow)
    paired.to_csv(run_dir / "m4b_no_service_paired_deltas.csv", index=False); T["paired"] = paired
    # ---------------- fold_equal / group_equal separate tables
    fe_rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for k in ("macro_f1", "accuracy", "anomaly_recall", "normal_fp_rate", "attack_to_normal_rate",
                      "type_confusion_rate", "DoS_recall", "BruteForce_recall"):
                av = float(main[(main.arm == arm) & (main.scope == "fold_a") & (main.seed.astype(str) == str(seed))][k].iloc[0])
                bv = float(main[(main.arm == arm) & (main.scope == "fold_b") & (main.seed.astype(str) == str(seed))][k].iloc[0])
                fe_rows.append({"arm": arm, "seed": int(seed), "metric": k, "fold_a": av, "fold_b": bv,
                                "fold_equal_mean": float(np.mean([av, bv])), "fold_abs_diff": abs(av - bv)})
    T["fold_equal"] = pd.DataFrame(fe_rows); T["fold_equal"].to_csv(run_dir / "m4b_no_service_fold_equal.csv", index=False)
    T["group_equal"] = main[main.scope == "group_equal"].copy()
    T["group_equal"].to_csv(run_dir / "m4b_no_service_group_equal.csv", index=False)
    # ---------------- confusion / five-class / anomaly
    conf_rows, five_rows, anom_rows = [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            for scope, mask in masks.items():
                p = preds[(arm, seed)][mask]; yy = y[mask]
                st = nsc.stats(yy, p); an = nsc.anomaly_stats(yy, p)
                for i, c in enumerate(CLASSES):
                    for j, c2 in enumerate(CLASSES):
                        conf_rows.append({"arm": arm, "seed": int(seed), "scope": scope, "true_class": c,
                                          "pred_class": c2, "count": int(st["cm"][i, j]),
                                          "row_support": int(st["support"][i])})
                    five_rows.append({"arm": arm, "seed": int(seed), "scope": scope, "class": c,
                                      "support": int(st["support"][i]), "predicted": int(st["pred"][i]),
                                      "correct": int(st["diag"][i]), "precision": st["precision"][i],
                                      "recall": st["recall"][i], "f1": st["f1"][i]})
                anom_rows.append({"arm": arm, "seed": int(seed), "scope": scope, **an})
    T["confusion"] = pd.DataFrame(conf_rows); T["confusion"].to_csv(run_dir / "m4b_no_service_confusion_matrices.csv", index=False)
    T["five_class"] = pd.DataFrame(five_rows); T["five_class"].to_csv(run_dir / "m4b_no_service_five_class_metrics.csv", index=False)
    T["anomaly"] = pd.DataFrame(anom_rows); T["anomaly"].to_csv(run_dir / "m4b_no_service_anomaly_detection.csv", index=False)
    # ---------------- highlights
    hl_rows = []
    specs = [("fold_a_DoS", masks["fold_a"] & (y == 2), "fold_a"), ("fold_a_FTP", ftp_mask, "fold_a"),
             ("fold_b_DoS", masks["fold_b"] & (y == 2), "fold_b"), ("fold_b_SSH", ssh_mask, "fold_b")]
    for hname, hmask, hfold in specs:
        for arm in ARMS:
            for seed in SEEDS:
                p = preds[(arm, seed)]
                yy = y[hmask]; pp = p[hmask]
                hl_rows.append({"highlight": hname, "arm": arm, "role": ROLES[arm], "seed": int(seed), "fold": hfold,
                                "support": int(len(yy)), "correct_count": int((pp == yy).sum()),
                                "recall": float((pp == yy).mean()) if len(yy) else None,
                                "to_normal_count": int((pp == 0).sum()), "to_scan_count": int((pp == 1).sum()),
                                "pred_scan_count": int((pp == 1).sum()),
                                "to_DOS_count": int((pp == 2).sum()), "to_bruteforce_count": int((pp == 3).sum())})
        # per-fold minimum recall across supported classes x seeds
    T["highlights"] = pd.DataFrame(hl_rows); T["highlights"].to_csv(run_dir / "m4b_no_service_highlights.csv", index=False)
    # ---------------- same-key 2x2 and four-way error decomposition (G1 vs G1_no_service)
    # 7 labels x 3 scopes x 3 seeds = 63 unique rows (122A P1).  Four both-wrong
    # categories are defined over ATTACK-truth rows; Normal-truth both-wrong is
    # tracked separately and added for ALL_CLASSES.  For ALL_CLASSES:
    # both_wrong = attack four-category sum + normal-truth both-wrong.
    P1, P2 = "G1", ARCH
    ED_LABELS = list(CLASSES) + ["ALL_ATTACK", "ALL_CLASSES"]
    sk_rows, dec_rows = [], []
    for seed in SEEDS:
        p1 = preds[(P1, seed)]; p2 = preds[(P2, seed)]
        for scope, mask in masks.items():
            for label in ED_LABELS:
                if label == "ALL_CLASSES":
                    cmask = mask
                elif label == "ALL_ATTACK":
                    cmask = mask & (y != 0)
                else:
                    ci = CLASSES.index(label)
                    cmask = mask & (y == ci)
                yy = y[cmask]; p1c = p1[cmask]; p2c = p2[cmask]
                c1 = p1c == yy; c2 = p2c == yy
                both = int((c1 & c2).sum()); only1 = int((c1 & ~c2).sum()); only2 = int((~c1 & c2).sum())
                bothw = int((~c1 & ~c2).sum()); n = int(cmask.sum())
                atk = yy != 0
                m_both = int((atk & (p1c == 0) & (p2c == 0)).sum())
                # both-wrong attack split: G1 misses (Normal) while the other arm
                # predicts a WRONG non-Normal type; and the reverse direction.
                m_g1 = int((atk & (p1c == 0) & (p2c != 0) & (p2c != yy)).sum())
                m_ns = int((atk & (p1c != 0) & (p1c != yy) & (p2c == 0)).sum())
                m_ty = int((atk & (p1c != 0) & (p2c != 0) & (p1c != yy) & (p2c != yy)).sum())
                atk_sum = m_both + m_g1 + m_ns + m_ty
                # Normal-truth rows where both arms predict an attack type.
                normal_bw = int(((yy == 0) & (p1c != yy) & (p2c != yy)).sum())
                total_components = atk_sum + normal_bw
                base_row = {
                    "scope": scope, "seed": int(seed), "true_class": label, "n_support": n,
                    "both_correct": both, "only_g1_correct": only1,
                    "only_g1_no_service_correct": only2, "both_wrong": bothw,
                    "both_miss": m_both, "only_g1_miss": m_g1,
                    "only_g1_no_service_miss": m_ns, "both_wrong_type": m_ty,
                    "both_wrong_attack_categories_sum": atk_sum,
                    "both_wrong_normal_truth": normal_bw,
                    "both_wrong_total_components_sum": total_components,
                    "both_wrong_split_conserved": bool(total_components == bothw),
                    "counts_conserve_n_support": bool(both + only1 + only2 + bothw == n),
                }
                sk_row = dict(base_row)
                sk_row["sum_conserved"] = bool(both + only1 + only2 + bothw == n)
                sk_rows.append(sk_row)
                dec = dict(base_row)
                dec["both_wrong_split_sum"] = atk_sum
                dec_rows.append(dec)
    T["same_key_2x2"] = pd.DataFrame(sk_rows); T["same_key_2x2"].to_csv(run_dir / "m4b_no_service_same_key_2x2.csv", index=False)
    T["error_decomposition"] = pd.DataFrame(dec_rows)
    T["error_decomposition"].to_csv(run_dir / "m4b_no_service_error_decomposition.csv", index=False)
    # ---------------- per-true-class net correct change (ns - g1) on OOF
    net_rows = []
    for seed in SEEDS:
        p1 = preds[(P1, seed)]; p2 = preds[(P2, seed)]
        total = 0
        for ci, c in enumerate(CLASSES):
            m = y == ci
            g1c = int((p1[m] == y[m]).sum()); nsc_c = int((p2[m] == y[m]).sum())
            net = nsc_c - g1c; total += net
            net_rows.append({"seed": int(seed), "true_class": c, "n_support": int(m.sum()),
                             "g1_correct": g1c, "g1_no_service_correct": nsc_c, "net_correct_change": net})
        # BruteForce split by activity
        for aname, amask in (("BruteForce_FTP-Patator", ftp_mask & (y == 3)), ("BruteForce_SSH-Patator", ssh_mask & (y == 3))):
            g1c = int((p1[amask] == 3).sum()); nsc_c = int((p2[amask] == 3).sum())
            net_rows.append({"seed": int(seed), "true_class": aname, "n_support": int(amask.sum()),
                             "g1_correct": g1c, "g1_no_service_correct": nsc_c, "net_correct_change": nsc_c - g1c})
        acc1 = float(main[(main.arm == P1) & (main.scope == "per_seed_oof") & (main.seed.astype(str) == str(seed))]["accuracy"].iloc[0])
        acc2 = float(main[(main.arm == P2) & (main.scope == "per_seed_oof") & (main.seed.astype(str) == str(seed))]["accuracy"].iloc[0])
        net_rows.append({"seed": int(seed), "true_class": "SUM_CHECK", "n_support": int(len(y)),
                         "g1_correct": None, "g1_no_service_correct": None,
                         "net_correct_change": total,
                         "sum_over_N": float(total / len(y)),
                         "neg_accuracy_delta_g1_minus_ns": float(-(acc1 - acc2)),
                         "conservation_ok": bool(abs(total / len(y) - (-(acc1 - acc2))) <= 1e-12)})
    T["per_true_class_change"] = pd.DataFrame(net_rows)
    T["per_true_class_change"].to_csv(run_dir / "m4b_no_service_per_true_class_change.csv", index=False)
    # ---------------- window concentration of gains (ns - g1 correct counts per window)
    win_rows = []
    for seed in SEEDS:
        p1 = preds[(P1, seed)]; p2 = preds[(P2, seed)]
        d = pd.DataFrame({"window_key": man["window_key"].astype(str).to_numpy(),
                          "g1": (p1 == y).astype(int), "ns": (p2 == y).astype(int), "y": y})
        g = d.groupby("window_key").agg(n=("y", "size"), g1_correct=("g1", "sum"), ns_correct=("ns", "sum")).reset_index()
        g["net_change"] = g["ns_correct"] - g["g1_correct"]
        pos = g[g["net_change"] > 0].sort_values("net_change", ascending=False)
        neg = g[g["net_change"] < 0].sort_values("net_change")
        pos_total = int(pos["net_change"].sum())
        for k in (1, 5, 10, 20):
            win_rows.append({"seed": int(seed), "summary": f"top{k}_share_of_positive_gain",
                             "value": float(pos["net_change"].head(k).sum() / pos_total) if pos_total else None})
        win_rows.append({"seed": int(seed), "summary": "n_windows", "value": int(len(g))})
        win_rows.append({"seed": int(seed), "summary": "n_windows_positive_gain", "value": int(len(pos))})
        win_rows.append({"seed": int(seed), "summary": "n_windows_negative_gain", "value": int(len(neg))})
        win_rows.append({"seed": int(seed), "summary": "total_net_change", "value": int(g["net_change"].sum())})
        win_rows.append({"seed": int(seed), "summary": "positive_gain_total", "value": pos_total})
        win_rows.append({"seed": int(seed), "summary": "negative_loss_total", "value": int(neg["net_change"].sum())})
        for _, r in g.sort_values("net_change", ascending=False).head(10).iterrows():
            win_rows.append({"seed": int(seed), "summary": "top_window", "window_key": r["window_key"],
                             "value": int(r["net_change"]), "n": int(r["n"]),
                             "g1_correct": int(r["g1_correct"]), "ns_correct": int(r["ns_correct"])})
    T["window_concentration"] = pd.DataFrame(win_rows)
    T["window_concentration"].to_csv(run_dir / "m4b_no_service_window_concentration.csv", index=False)
    # ---------------- stability: zero-recall flags for DoS/BruteForce supported fold x seed
    stab_rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for fold in FOLDS:
                mask = masks[fold]; p = preds[(arm, seed)][mask]; yy = y[mask]
                st = nsc.stats(yy, p)
                for ci, cname in ((2, "DoS/DDoS"), (3, "BruteForce")):
                    sup = int(st["support"][ci]); rec = st["recall"][ci]
                    stab_rows.append({"arm": arm, "seed": int(seed), "fold": fold, "class": cname,
                                      "support": sup, "recall": rec,
                                      "zero_recall_flag": bool(sup > 0 and rec == 0.0),
                                      "na": bool(sup == 0)})
    T["stability"] = pd.DataFrame(stab_rows)
    T["stability"].to_csv(run_dir / "m4b_no_service_stability.csv", index=False)
    # ---------------- optional ROC diagnostics at fixed normal-FPR caps (in-fold, dev only)
    roc_rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for f in FOLDS:
                mask = masks[f]; yy = y[mask]; pred = preds[(arm, seed)][mask]
                pp = None
                _p = (run_dir / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet") if arm == "G1" \
                    else (run_dir / "arch/predictions" / f"{arm}_seed_{seed}_oof.parquet")
                d = pd.read_parquet(_p)
                d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
                d = d.set_index(["session", "record"]).reindex(pd.MultiIndex.from_frame(man[["session", "record"]]))
                pn = d["p_Normal"].to_numpy(dtype=np.float64)[mask]
                score = 1.0 - pn
                nor = yy == 0; atk = ~nor
                for cap in (0.001, 0.005, 0.01):
                    thr = float(np.quantile(score[nor], 1.0 - cap)) if nor.any() else None
                    rec = float((score[atk] > thr).mean()) if (thr is not None and atk.any()) else None
                    roc_rows.append({"arm": arm, "seed": int(seed), "fold": f, "normal_fpr_cap": cap,
                                     "threshold_score": thr, "attack_recall": rec,
                                     "source": "in-fold empirical ROC on OOF rows; dev diagnostic only; not for production threshold selection"})
    T["roc"] = pd.DataFrame(roc_rows); T["roc"].to_csv(run_dir / "m4b_no_service_roc_diagnostics.csv", index=False)
    # ---------------- summary
    def arm_mean(arm, metric, scope="per_seed_oof"):
        return float(main[(main.arm == arm) & (main.scope == scope) & (main.seed.astype(str) == "mean")][metric].iloc[0])
    def arm_std(arm, metric, scope="per_seed_oof"):
        return float(main[(main.arm == arm) & (main.scope == scope) & (main.seed.astype(str) == "std")][metric].iloc[0])
    primary = {}
    for metric in ("macro_f1", "accuracy", "anomaly_recall", "normal_fp_rate", "attack_to_normal_rate", "type_confusion_rate"):
        sub = paired[(paired.contrast == "G1_minus_G1_no_service") & (paired.metric == metric) & (paired.scope == "per_seed_oof")]
        mean_row = sub[sub.seed.astype(str) == "mean"].iloc[0]
        worst_row = sub[sub.seed.astype(str) == "worst"].iloc[0]
        per_seed = {str(int(r.seed)): float(r.delta) for _, r in sub[sub.seed.astype(str).isin([str(s) for s in SEEDS])].iterrows()}
        primary[metric] = {"mean_delta": float(mean_row["delta"]), "std_delta": float(mean_row["std"]),
                           "worst_delta": float(worst_row["delta"]), "worst_seed": int(worst_row["worst_seed"]),
                           "per_seed": per_seed, "pos": int(mean_row["pos_count"]), "neg": int(mean_row["neg_count"]),
                           "direction": str(mean_row["direction"])}
    summary = {
        "generated_at": nsc.now_iso(), "run_id": str(cfg["output"]["run_id"]),
        "protocol_sha256": nsc.sha(run_dir / "config_snapshot.yaml"),
        "arms": {arm: {"role": ROLES[arm],
                       "macro_f1_mean": arm_mean(arm, "macro_f1"), "macro_f1_std": arm_std(arm, "macro_f1"),
                       "accuracy_mean": arm_mean(arm, "accuracy"), "accuracy_std": arm_std(arm, "accuracy"),
                       "anomaly_recall_mean": arm_mean(arm, "anomaly_recall"),
                       "normal_fp_rate_mean": arm_mean(arm, "normal_fp_rate"),
                       "attack_to_normal_rate_mean": arm_mean(arm, "attack_to_normal_rate"),
                       "type_confusion_rate_mean": arm_mean(arm, "type_confusion_rate")} for arm in ARMS},
        "primary_contrast": "G1 minus G1_no_service", "primary_deltas": primary,
        "auxiliary_contrasts": ["G1_no_service minus G1_no_graph", "G1 minus G1_no_graph"],
        "n_groups_group_equal": n_groups, "n_oof_rows_per_seed": int(len(y)),
        "g1_baseline_replay_mean_macro_f1": cfg["expected"]["baseline_g1_mean_f1"],
        "stability_zero_recall_flags": int(T["stability"]["zero_recall_flag"].sum()),
        "tables": sorted(k for k in T if k in ("main", "paired", "fold_equal", "group_equal", "confusion", "five_class",
                                               "anomaly", "highlights", "same_key_2x2", "error_decomposition",
                                               "per_true_class_change", "window_concentration", "stability", "roc")),
        "notes": ["accuracy is the focus metric of task 121; Macro-F1 primary across seeds",
                  "G1 = frozen M4-B replay on full G1 view; G1_no_graph = 120B predictions reused unchanged; only G1_no_service is newly trained",
                  "all deltas preserve sign; for lower-better metrics the worst paired delta is the maximum",
                  "ROC rows are dev-set diagnostics only, not production thresholds"],
        "schema_version": "121-report-v1",
    }
    nsc.write_json(run_dir / "m4b_no_service_summary.json", summary)
    print(f"[report] arms mean macro_f1: " + ", ".join(f"{a}={summary['arms'][a]['macro_f1_mean']:.6f}" for a in ARMS))
    print(f"[report] primary G1-G1_no_service mean deltas: "
          + ", ".join(f"{k}={v['mean_delta']:+.6f}" for k, v in primary.items()))
    print(f"[report] tables={summary['tables']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
