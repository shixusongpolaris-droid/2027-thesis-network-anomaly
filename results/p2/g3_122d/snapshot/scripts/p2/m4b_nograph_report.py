#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1_no_graph acceptance tables (docs/119 §5), built from saved weights +
per-row predictions (never from summary JSON only).

Arms: G1 (6 frozen M4-B checkpoints reloaded = baseline replay), G1_no_graph
(6 new runs), G0/C4 (frozen M3 predictions, background only, not reranked).
G1 inference-time graph-off (audit_118) is written as context only.

Reads only frozen M3/M4-B/audit_118 artifacts and this run's per-run predictions;
writes tables under the 119 run directory. Does not touch docs/ or temporal/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402

ARCH = na.ARCH
CLASSES = na.CLASSES
PROB_COLS = na.PROB_COLS
SEEDS = nc.SEEDS
FOLDS = nc.FOLDS
ARMS = ["G1", "G1_no_graph", "G0"]
ROLES = {"G1": "main_comparison_baseline_replay", "G1_no_graph": "trained_control", "G0": "background_frozen_m3"}
PAIR = "G1-G1_no_graph"
METRICS = ["macro_f1", "accuracy", "anomaly_recall", "attack_to_normal_rate", "normal_fp_rate",
           "type_confusion_rate", "DoS_recall", "BruteForce_recall", "FTP_recall", "SSH_recall"]
LOWER_BETTER = {"attack_to_normal_rate", "normal_fp_rate", "type_confusion_rate"}
WORST_SCOPES = ("oof_mean_of_seeds", "fold_a", "fold_b", "all_6_cells")
FOUR_BOTH_WRONG_CATEGORIES = (
    "both_wrong_both_normal",
    "both_wrong_G1_normal_no_graph_wrong_type",
    "both_wrong_no_graph_normal_G1_wrong_type",
    "both_wrong_both_wrong_attack_type",
)
SAME_KEY_FIELDS = (
    "support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong",
    *FOUR_BOTH_WRONG_CATEGORIES,
    "both_wrong_anomaly_miss",
    "only_G1_correct_other_anomaly_miss", "only_G1_correct_other_type_confusion",
    "only_G1_no_graph_correct_other_anomaly_miss", "only_G1_no_graph_correct_other_type_confusion",
)
TABLE_FILES = {
    "main": "m4b_nograph_main_table.csv",
    "paired": "m4b_nograph_paired_deltas.csv",
    "per_fold": "m4b_nograph_per_fold_diagnostics.csv",
    "confusion": "m4b_nograph_confusion_matrices.csv",
    "five_class": "m4b_nograph_five_class_metrics.csv",
    "anomaly": "m4b_nograph_anomaly_detection.csv",
    "highlights": "m4b_nograph_highlights.csv",
    "same_key": "m4b_nograph_same_key_2x2.csv",
    "error_decomposition": "m4b_nograph_error_decomposition.csv",
    "error_decomposition_json": "m4b_nograph_error_decomposition.json",
    "fold_equal": "m4b_nograph_fold_equal.csv",
    "group_equal": "m4b_nograph_group_equal.csv",
    "stability": "m4b_nograph_stability.csv",
    "task_status": "m4b_nograph_task_status.csv",
    "cost": "m4b_nograph_cost_table.csv",
    "g1_replay": "m4b_nograph_g1_replay.csv",
    "context": "m4b_nograph_context_g1_inference_only.csv",
    "oof": "m4b_nograph_oof_verification.json",
    "summary": "m4b_nograph_summary.json",
}


def _role(arm: str) -> str:
    return ROLES[arm]


def _da(x: Any) -> Any:
    return "NA" if x is None else x


def _mean_na(vals: Sequence[Any]) -> Optional[float]:
    """Mean over available (non-NA) values; NA if none are defined."""
    v = [float(x) for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def _masks(man: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    y = man["y"].to_numpy(dtype=np.int64)
    fold = man["fold"].astype(str).to_numpy()
    act = man["activity"].astype(str).to_numpy()
    masks = {"fold_a": fold == "fold_a", "fold_b": fold == "fold_b", "OOF": np.ones(len(man), dtype=bool)}
    ftp = (fold == "fold_a") & (act == "FTP-Patator")
    ssh = (fold == "fold_b") & (act == "SSH-Patator")
    return y, fold, masks, act, ftp, ssh


def worst_cell(cells, metric: str):
    """Select the worst paired cell of G1 - G1_no_graph for a metric direction.

    Lower-is-better metrics (attack_to_normal_rate, normal_fp_rate,
    type_confusion_rate) have their worst outcome at the MAXIMUM delta; all
    higher-is-better metrics at the MINIMUM delta.  The sign is preserved.
    Ties keep the first cell in canonical order (seed 42/2027/3407 x
    fold_a/fold_b).  This is the direction-aware selector used for worst_*.
    """
    if not cells:
        raise ValueError("worst_cell requires at least one cell")
    if metric in LOWER_BETTER:
        chosen = cells[0]
        for c in cells[1:]:
            if c[4] > chosen[4]:
                chosen = c
        return chosen
    chosen = cells[0]
    for c in cells[1:]:
        if c[4] < chosen[4]:
            chosen = c
    return chosen


def numeric_min_cell(cells):
    """Numeric minimum delta regardless of metric direction (old reported value).

    Kept only as clearly named min_delta/min_seed/min_fold audit fields; it is
    NOT the worst outcome for lower-is-better metrics.
    """
    if not cells:
        raise ValueError("numeric_min_cell requires at least one cell")
    chosen = cells[0]
    for c in cells[1:]:
        if c[4] < chosen[4]:
            chosen = c
    return chosen


def same_key_counts(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, ci: int, mask: np.ndarray) -> Dict[str, Any]:
    """Four-cell correctness plus mutually exclusive both-wrong attack categories.

    p1 = G1, p2 = G1_no_graph.  For attack truth (ci != 0), rows where neither
    model predicts the true attack class are partitioned into exactly four
    disjoint cases:
      * both predicted Normal (both miss);
      * G1 predicted Normal, G1_no_graph predicted a wrong attack type;
      * G1_no_graph predicted Normal, G1 predicted a wrong attack type;
      * both predicted a wrong attack type (neither correct, neither Normal).
    The old flawed subtraction both_wrong - both_wrong_anomaly_miss (which
    mixed the two single-Normal cases into "type confusion") is not used.
    """
    m = mask & (y == ci)
    n = int(m.sum())
    both = int((m & (p1 == ci) & (p2 == ci)).sum())
    onlyg = int((m & (p1 == ci) & (p2 != ci)).sum())
    onlyn = int((m & (p1 != ci) & (p2 == ci)).sum())
    bothw = int((m & (p1 != ci) & (p2 != ci)).sum())
    out: Dict[str, Any] = {"support": n, "both_correct": both, "only_G1_correct": onlyg,
                           "only_G1_no_graph_correct": onlyn, "both_wrong": bothw}
    if ci != 0:
        both_normal = int((m & (p1 == 0) & (p2 == 0)).sum())
        g1_normal = int((m & (p1 == 0) & (p2 != 0) & (p2 != ci)).sum())
        nograph_normal = int((m & (p2 == 0) & (p1 != 0) & (p1 != ci)).sum())
        both_type = int((m & (p1 != 0) & (p2 != 0) & (p1 != ci) & (p2 != ci)).sum())
        if both_normal + g1_normal + nograph_normal + both_type != bothw:
            raise RuntimeError(f"both-wrong categories do not sum to both_wrong for class {ci}: "
                               f"{both_normal}+{g1_normal}+{nograph_normal}+{both_type} != {bothw}")
        out.update({
            "both_wrong_both_normal": both_normal,
            "both_wrong_G1_normal_no_graph_wrong_type": g1_normal,
            "both_wrong_no_graph_normal_G1_wrong_type": nograph_normal,
            "both_wrong_both_wrong_attack_type": both_type,
            "both_wrong_anomaly_miss": both_normal,  # alias only; no subtraction
            "only_G1_correct_other_anomaly_miss": int((m & (p1 == ci) & (p2 != ci) & (p2 == 0)).sum()),
            "only_G1_correct_other_type_confusion": int((m & (p1 == ci) & (p2 != ci) & (p2 != 0)).sum()),
            "only_G1_no_graph_correct_other_anomaly_miss": int((m & (p1 != ci) & (p2 == ci) & (p1 == 0)).sum()),
            "only_G1_no_graph_correct_other_type_confusion": int((m & (p1 != ci) & (p2 == ci) & (p1 != 0)).sum()),
        })
        if (out["only_G1_correct_other_anomaly_miss"] + out["only_G1_correct_other_type_confusion"] != onlyg
                or out["only_G1_no_graph_correct_other_anomaly_miss"]
                + out["only_G1_no_graph_correct_other_type_confusion"] != onlyn):
            raise RuntimeError(f"only-one-correct split does not sum for class {ci}")
    else:
        for k in FOUR_BOTH_WRONG_CATEGORIES + (
                "both_wrong_anomaly_miss", "only_G1_correct_other_anomaly_miss",
                "only_G1_correct_other_type_confusion", "only_G1_no_graph_correct_other_anomaly_miss",
                "only_G1_no_graph_correct_other_type_confusion"):
            out[k] = None
    return out


def build_oof(run_dir: Path, man: pd.DataFrame) -> Dict[str, Any]:
    """Build canonical 704,192-row OOF tables for the 3 new G1_no_graph seeds."""
    arch_dir = run_dir / "arch"
    oof_dir = arch_dir / "predictions"
    oof_dir.mkdir(parents=True, exist_ok=True)
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    meta = man[["oof_order", "session", "record", "fold", "y", "activity", "capture_batch", "avail_window", "window_key"]].copy()
    meta["session"] = meta.session.astype(str); meta["record"] = meta.record.astype(int); meta["fold"] = meta.fold.astype(str)
    out = {}
    for seed in SEEDS:
        parts = []
        for fold in FOLDS:
            parts.append(pd.read_parquet(arch_dir / "predictions/per_run" / ARCH / f"{fold}_seed_{seed}.parquet"))
        d = pd.concat(parts, ignore_index=True)
        d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
        if list(d.columns) != na.TASK_REQUIRED_FIELDS:
            raise RuntimeError(f"per-run schema mismatch for seed {seed}: {list(d.columns)}")
        d = d.set_index(["session", "record"]).reindex(idx).reset_index()
        if d["pred"].isna().any():
            raise RuntimeError(f"{ARCH} seed {seed}: OOF keys missing after per-run merge")
        m = d.merge(meta, on=["session", "record"], how="left", suffixes=("", "_man"), validate="one_to_one")
        for fld in ("oof_order", "avail_window", "window_key", "y", "activity", "capture_batch", "fold"):
            if fld == "oof_order":
                if m[fld].isna().any():
                    raise RuntimeError(f"{ARCH} seed {seed}: oof_order missing")
                continue
            a = m[fld].astype(str).to_numpy() if fld != "y" else m[fld].astype(int).to_numpy()
            b = m[f"{fld}_man"].astype(str).to_numpy() if fld != "y" else m[f"{fld}_man"].astype(int).to_numpy()
            if not (a == b).all():
                raise RuntimeError(f"{ARCH} seed {seed}: {fld} mismatch vs manifest")
        d = m.copy()
        d["oof_order"] = d["oof_order"].astype(np.int64)
        d["candidate"] = ARCH
        d["seed"] = int(seed)
        d = d.sort_values("oof_order", kind="stable").reset_index(drop=True)
        cols = ["oof_order", "session", "record", "fold", "seed", "candidate", "avail_window", "window_key",
                "y", "activity", "capture_batch"] + PROB_COLS + ["pred"]
        d = d[cols]
        p = oof_dir / f"{ARCH}_seed_{seed}_oof.parquet"
        d.to_parquet(p, index=False)
        probs = d[PROB_COLS].to_numpy(dtype=np.float64)
        ver = {"n": int(len(d)), "by_fold": {f: int((d["fold"].astype(str) == f).sum()) for f in FOLDS},
               "unique_keys": int(len(set(zip(d["session"], d["record"])))),
               "supports": {str(int(k)): int(v) for k, v in d["y"].value_counts().sort_index().items()},
               "probs_finite": bool(np.isfinite(probs).all()),
               "max_prob_sum_dev": float(np.max(np.abs(probs.sum(axis=1) - 1.0))),
               "pred_matches_argmax": bool((probs.argmax(axis=1).astype(int) == d["pred"].to_numpy(dtype=int)).all()),
               "sha256": nc.sha(p), "path": str(p.relative_to(run_dir))}
        ver["passed"] = bool(ver["n"] == 704192 and ver["by_fold"] == {"fold_a": 227699, "fold_b": 476493}
                             and ver["unique_keys"] == 704192 and ver["probs_finite"]
                             and ver["max_prob_sum_dev"] <= 1e-5 and ver["pred_matches_argmax"])
        if not ver["passed"]:
            raise RuntimeError(f"OOF verification failed for seed {seed}: {ver}")
        out[f"{ARCH}|{seed}"] = ver
    # G1 baseline replay OOF verification (reloaded weights)
    for seed in SEEDS:
        p = run_dir / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet"
        d = pd.read_parquet(p)
        probs = d[PROB_COLS].to_numpy(dtype=np.float64)
        ver = {"n": int(len(d)), "by_fold": {f: int((d["fold"].astype(str) == f).sum()) for f in FOLDS},
               "unique_keys": int(len(set(zip(d["session"], d["record"])))),
               "supports": {str(int(k)): int(v) for k, v in d["y"].value_counts().sort_index().items()},
               "probs_finite": bool(np.isfinite(probs).all()),
               "max_prob_sum_dev": float(np.max(np.abs(probs.sum(axis=1) - 1.0))),
               "pred_matches_argmax": bool((probs.argmax(axis=1).astype(int) == d["pred"].to_numpy(dtype=int)).all()),
               "sha256": nc.sha(p), "path": str(p.relative_to(run_dir)), "reused_baseline_replay": True}
        ver["passed"] = bool(ver["n"] == 704192 and ver["by_fold"] == {"fold_a": 227699, "fold_b": 476493}
                             and ver["unique_keys"] == 704192 and ver["probs_finite"]
                             and ver["max_prob_sum_dev"] <= 1e-5 and ver["pred_matches_argmax"])
        if not ver["passed"]:
            raise RuntimeError(f"G1 replay OOF verification failed for seed {seed}: {ver}")
        out[f"G1|{seed}"] = ver
    res = {"generated_at": nc.now_iso(), "run_id": nc.RUN_ID, "seeds": SEEDS,
           "files": out, "all_passed": bool(all(v["passed"] for v in out.values()))}
    nc.write_json(run_dir / TABLE_FILES["oof"], res)
    return res


def _pstats(preds, y, masks, arm, seed):
    out = {}
    for scope, mask in masks.items():
        out[(arm, seed, scope)] = nc.stats(y[mask], preds[(arm, seed)][mask])
    return out


def _highlight_values(y, pred, masks, ftp, ssh, seed, fold, scope):
    st = nc.stats(y[masks[scope]], pred[masks[scope]])
    ftp_st = nc.stats(y[ftp], pred[ftp]) if scope in ("fold_a", "OOF") else None
    ssh_st = nc.stats(y[ssh], pred[ssh]) if scope in ("fold_b", "OOF") else None
    return st, ftp_st, ssh_st


def build_main(run_dir, y, fold, masks, act, ftp, ssh, preds):
    rows = []
    for arm in ARMS:
        per = {}
        for seed in SEEDS:
            for scope in ("fold_a", "fold_b", "OOF"):
                m = masks[scope]
                st = nc.stats(y[m], preds[(arm, seed)][m])
                an = nc.anomaly_stats(y[m], preds[(arm, seed)][m])
                row = {"architecture": arm, "role": _role(arm), "aggregation": "per_seed", "seed": seed,
                       "scope": scope, "n": st["n"], "accuracy": st["accuracy"], "macro_f1": st["macro_f1"],
                       "worst_class_recall": float(min(v for v in st["recall"] if v is not None)),
                       "normal_fp_count": st["normal_fp"], "normal_misclassification_rate": st["normal_fp_rate"],
                       "attack_total": an["attack_total"], "anomaly_recall": an["anomaly_recall"],
                       "attack_to_normal_rate": an["attack_to_normal_rate"],
                       "type_confusion_rate": an["type_confusion_rate"], "macro_f1_sample_std": None,
                       "macro_f1_worst": None, "n_seeds_zero_recall_DoS_DDoS": None,
                       "n_seeds_zero_recall_BruteForce": None, "n_fold_seed_zero_recall_DoS_DDoS": None,
                       "n_fold_seed_zero_recall_BruteForce": None, "stability_pass": None}
                for i, c in enumerate(CLASSES):
                    key = c.replace("/", "_")
                    row[f"support_{key}"] = int(st["support"][i])
                    row[f"recall_{key}"] = st["recall"][i]
                    row[f"precision_{key}"] = st["precision"][i]
                    row[f"f1_{key}"] = st["f1"][i]
                if scope in ("fold_a", "OOF"):
                    fs = nc.stats(y[ftp], preds[(arm, seed)][ftp])
                    row["FTP_Patator_support"] = int(fs["support"][3]); row["FTP_Patator_recall"] = fs["recall"][3]
                else:
                    row["FTP_Patator_support"] = 0; row["FTP_Patator_recall"] = None
                if scope in ("fold_b", "OOF"):
                    ss = nc.stats(y[ssh], preds[(arm, seed)][ssh])
                    row["SSH_Patator_support"] = int(ss["support"][3]); row["SSH_Patator_recall"] = ss["recall"][3]
                else:
                    row["SSH_Patator_support"] = 0; row["SSH_Patator_recall"] = None
                rows.append(row)
                per[(seed, scope)] = (st, an, row)
        # per-seed zero recall counts (OOF) and fold x seed stability
        zero_dos_seed = sum(1 for s in SEEDS if per[(s, "OOF")][0]["support"][2] > 0 and per[(s, "OOF")][0]["recall"][2] == 0)
        zero_bf_seed = sum(1 for s in SEEDS if per[(s, "OOF")][0]["support"][3] > 0 and per[(s, "OOF")][0]["recall"][3] == 0)
        cells = [(s, f) for s in SEEDS for f in FOLDS]
        zero_dos_cells = sum(1 for s, f in cells if per[(s, f)][0]["support"][2] > 0 and per[(s, f)][0]["recall"][2] == 0)
        zero_bf_cells = sum(1 for s, f in cells if per[(s, f)][0]["support"][3] > 0 and per[(s, f)][0]["recall"][3] == 0)
        for scope in ("fold_a", "fold_b", "OOF"):
            row = {"architecture": arm, "role": _role(arm), "aggregation": "mean_over_seeds", "seed": "mean",
                   "scope": scope, "n": int(sum(per[(s, scope)][0]["n"] for s in SEEDS)),
                   "accuracy": float(np.mean([per[(s, scope)][0]["accuracy"] for s in SEEDS])),
                   "macro_f1": float(np.mean([per[(s, scope)][0]["macro_f1"] for s in SEEDS])),
                   "macro_f1_sample_std": float(np.std([per[(s, scope)][0]["macro_f1"] for s in SEEDS], ddof=1)),
                   "macro_f1_worst": float(min(per[(s, scope)][0]["macro_f1"] for s in SEEDS)),
                   "worst_class_recall": float(np.mean([min(v for v in per[(s, scope)][0]["recall"] if v is not None) for s in SEEDS])),
                   "normal_fp_count": int(sum(per[(s, scope)][0]["normal_fp"] for s in SEEDS)),
                   "normal_misclassification_rate": float(np.mean([per[(s, scope)][0]["normal_fp_rate"] for s in SEEDS])),
                   "attack_total": int(sum(per[(s, scope)][1]["attack_total"] for s in SEEDS)),
                   "anomaly_recall": float(np.mean([per[(s, scope)][1]["anomaly_recall"] for s in SEEDS])),
                   "attack_to_normal_rate": float(np.mean([per[(s, scope)][1]["attack_to_normal_rate"] for s in SEEDS])),
                   "type_confusion_rate": float(np.mean([per[(s, scope)][1]["type_confusion_rate"] for s in SEEDS])),
                   "n_seeds_zero_recall_DoS_DDoS": zero_dos_seed if scope == "OOF" else None,
                   "n_seeds_zero_recall_BruteForce": zero_bf_seed if scope == "OOF" else None,
                   "n_fold_seed_zero_recall_DoS_DDoS": zero_dos_cells if scope == "OOF" else None,
                   "n_fold_seed_zero_recall_BruteForce": zero_bf_cells if scope == "OOF" else None,
                   "stability_pass": bool(zero_dos_cells == 0 and zero_bf_cells == 0) if scope == "OOF" else None}
            for i, c in enumerate(CLASSES):
                key = c.replace("/", "_")
                row[f"support_{key}"] = int(sum(per[(s, scope)][0]["support"][i] for s in SEEDS))
                row[f"recall_{key}"] = _mean_na([per[(s, scope)][0]["recall"][i] for s in SEEDS])
                row[f"precision_{key}"] = _mean_na([per[(s, scope)][0]["precision"][i] for s in SEEDS])
                row[f"f1_{key}"] = _mean_na([per[(s, scope)][0]["f1"][i] for s in SEEDS])
            if scope in ("fold_a", "OOF"):
                row["FTP_Patator_support"] = int(sum(int(nc.stats(y[ftp], preds[(arm, s)][ftp])["support"][3]) for s in SEEDS))
                row["FTP_Patator_recall"] = float(np.mean([nc.stats(y[ftp], preds[(arm, s)][ftp])["recall"][3] for s in SEEDS]))
            else:
                row["FTP_Patator_support"] = 0; row["FTP_Patator_recall"] = None
            if scope in ("fold_b", "OOF"):
                row["SSH_Patator_support"] = int(sum(int(nc.stats(y[ssh], preds[(arm, s)][ssh])["support"][3]) for s in SEEDS))
                row["SSH_Patator_recall"] = float(np.mean([nc.stats(y[ssh], preds[(arm, s)][ssh])["recall"][3] for s in SEEDS]))
            else:
                row["SSH_Patator_support"] = 0; row["SSH_Patator_recall"] = None
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / TABLE_FILES["main"], index=False)
    return df


def build_paired(run_dir, y, fold, masks, act, ftp, ssh, preds):
    st = {(a, s, sc): nc.stats(y[m], preds[(a, s)][m]) for a in ("G1", ARCH) for s in SEEDS for sc, m in masks.items()}

    def val(arm, seed, scope, name):
        if name == "FTP_recall":
            return nc.stats(y[ftp], preds[(arm, seed)][ftp])["recall"][3]
        if name == "SSH_recall":
            return nc.stats(y[ssh], preds[(arm, seed)][ssh])["recall"][3]
        if name == "anomaly_recall":
            return nc.anomaly_stats(y[masks[scope]], preds[(arm, seed)][masks[scope]])["anomaly_recall"]
        if name == "attack_to_normal_rate":
            return nc.anomaly_stats(y[masks[scope]], preds[(arm, seed)][masks[scope]])["attack_to_normal_rate"]
        if name == "type_confusion_rate":
            return nc.anomaly_stats(y[masks[scope]], preds[(arm, seed)][masks[scope]])["type_confusion_rate"]
        if name == "normal_fp_rate":
            return st[(arm, seed, scope)]["normal_fp_rate"]
        if name == "DoS_recall":
            return st[(arm, seed, scope)]["recall"][2]
        if name == "BruteForce_recall":
            return st[(arm, seed, scope)]["recall"][3]
        if name == "macro_f1":
            return st[(arm, seed, scope)]["macro_f1"]
        if name == "accuracy":
            return st[(arm, seed, scope)]["accuracy"]
        raise KeyError(name)

    gpath = ROOT / "results/p2/m4_preflight_20261230_1608/scoring/group_assign.parquet"
    g = pd.read_parquet(gpath)
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)

    def group_stats(mask, arm, seed):
        d = pd.DataFrame({"session": man_sessions, "record": man_records, "y": y, "p": preds[(arm, seed)]})
        d = d.merge(g[["session", "record", "group_id", "group_size"]], on=["session", "record"], how="left", validate="1:1")
        gg = d["group_id"].to_numpy(); w = 1.0 / d["group_size"].to_numpy(dtype=float)
        yy = y[mask]; pp = preds[(arm, seed)][mask]; ww = w[mask]; gid = gg[mask]
        m = np.bincount(yy * 5 + pp, weights=ww, minlength=25).reshape(5, 5)
        rs = m.sum(1); cs = m.sum(0); dg = m.diagonal()
        f1 = np.divide(2 * dg, np.maximum(rs + cs, 1e-300), out=np.zeros(5), where=(rs + cs) > 0)
        atk = yy != 0
        an_rec = float((m[1:, :].sum() - m[1:, 0].sum()) / m[1:, :].sum()) if m[1:, :].sum() > 0 else None
        return {"group_weighted_macro_f1": float(f1.mean()), "group_weighted_accuracy": float(dg.sum() / ww.sum()),
                "group_weighted_anomaly_recall": an_rec,
                "group_weighted_DoS_recall": float(dg[2] / rs[2]) if rs[2] > 0 else None,
                "group_weighted_BruteForce_recall": float(dg[3] / rs[3]) if rs[3] > 0 else None,
                "n_groups": int(len(set(gid))), "n_rows": int(len(yy))}

    rows = []

    def add(metric, scope, seed, A, B, *, aggregation="per_seed", mean_delta=None, sample_std=None,
            worst_seed=None, worst_fold=None, worst_delta=None, n_pos=None, n_neg=None, n_zero=None,
            direction_consistent=None, n_cells=None, min_seed=None, min_fold=None, min_delta=None):
        rows.append({"comparison": PAIR, "metric": metric, "direction": "lower_better" if metric in LOWER_BETTER else "higher_better",
                     "scope": scope, "seed": seed, "aggregation": aggregation, "A_value": A, "B_value": B,
                     "delta": None if A is None or B is None else float(A - B), "mean_delta": mean_delta,
                     "sample_std": sample_std, "worst_seed": worst_seed, "worst_fold": worst_fold,
                     "worst_delta": worst_delta, "min_seed": min_seed, "min_fold": min_fold, "min_delta": min_delta,
                     "n_positive": n_pos, "n_negative": n_neg, "n_zero": n_zero,
                     "direction_consistent": direction_consistent, "n_cells": n_cells})

    def summarize(cells, metric, scope, n_cells):
        # cells: list of (seed, fold_or_None, A, B, delta)
        ds = [c[4] for c in cells]
        w = worst_cell(cells, metric)
        mn = numeric_min_cell(cells)
        add(metric, scope, "mean", float(np.mean([c[2] for c in cells])), float(np.mean([c[3] for c in cells])),
            aggregation="mean_of_cells", mean_delta=float(np.mean(ds)), sample_std=float(np.std(ds, ddof=1)),
            worst_seed=w[0], worst_fold=w[1], worst_delta=float(w[4]),
            min_seed=mn[0], min_fold=mn[1], min_delta=float(mn[4]),
            n_pos=int(sum(d > 0 for d in ds)), n_neg=int(sum(d < 0 for d in ds)), n_zero=int(sum(d == 0 for d in ds)),
            direction_consistent=bool(all(d > 0 for d in ds) or all(d < 0 for d in ds)), n_cells=n_cells)

    for metric in METRICS:
        # per-seed OOF
        for seed in SEEDS:
            a = val("G1", seed, "OOF", metric); b = val(ARCH, seed, "OOF", metric)
            add(metric, "per_seed_oof", seed, a, b)
        # oof mean over seeds
        cells = [(s, None, val("G1", s, "OOF", metric), val(ARCH, s, "OOF", metric),
                  (val("G1", s, "OOF", metric) - val(ARCH, s, "OOF", metric))) for s in SEEDS]
        summarize(cells, metric, "oof_mean_of_seeds", 3)
        if metric not in ("FTP_recall", "SSH_recall"):
            # fold_a / fold_b per seed + mean
            for fold_name in FOLDS:
                fcells = []
                for seed in SEEDS:
                    a = val("G1", seed, fold_name, metric); b = val(ARCH, seed, fold_name, metric)
                    add(metric, fold_name, seed, a, b)
                    fcells.append((seed, fold_name, a, b, a - b))
                summarize(fcells, metric, fold_name, 3)
            # all six fold x seed cells
            cells6 = [(s, f, val("G1", s, f, metric), val(ARCH, s, f, metric),
                       val("G1", s, f, metric) - val(ARCH, s, f, metric)) for s in SEEDS for f in FOLDS]
            summarize(cells6, metric, "all_6_cells", 6)
        else:
            f = "fold_a" if metric == "FTP_recall" else "fold_b"
            cells3 = [(s, f, val("G1", s, f, metric), val(ARCH, s, f, metric),
                       val("G1", s, f, metric) - val(ARCH, s, f, metric)) for s in SEEDS]
            summarize(cells3, metric, "all_3_cells", 3)
    # fold-equal and directed-group-equal macro F1
    for metric, scope, fn in [("macro_f1", "fold_equal", lambda arm, s: (st[(arm, s, "fold_a")]["macro_f1"] + st[(arm, s, "fold_b")]["macro_f1"]) / 2.0)]:
        for seed in SEEDS:
            a = fn("G1", seed); b = fn(ARCH, seed); add(metric, scope, seed, a, b)
        cells = [(s, None, fn("G1", s), fn(ARCH, s), fn("G1", s) - fn(ARCH, s)) for s in SEEDS]
        summarize(cells, metric, scope + "_mean_of_seeds", 3)
    for seed in SEEDS:
        a = group_stats(masks["OOF"], "G1", seed)["group_weighted_macro_f1"]
        b = group_stats(masks["OOF"], ARCH, seed)["group_weighted_macro_f1"]
        add("macro_f1", "group_equal", seed, a, b)
    gcells = []
    for s in SEEDS:
        a = group_stats(masks["OOF"], "G1", s)["group_weighted_macro_f1"]
        b = group_stats(masks["OOF"], ARCH, s)["group_weighted_macro_f1"]
        gcells.append((s, None, a, b, a - b))
    summarize(gcells, "macro_f1", "group_equal_mean_of_seeds", 3)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / TABLE_FILES["paired"], index=False)
    return df


def build_per_fold(run_dir, y, fold, masks, ftp, ssh, preds):
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for f in FOLDS:
                mask = masks[f]
                st = nc.stats(y[mask], preds[(arm, seed)][mask])
                an = nc.anomaly_stats(y[mask], preds[(arm, seed)][mask])
                row = {"architecture": arm, "role": _role(arm), "seed": seed, "fold": f, "n": st["n"],
                       "accuracy": st["accuracy"], "macro_f1": st["macro_f1"],
                       "min_recall": float(min(v for v in st["recall"] if v is not None)),
                       "normal_fp_count": st["normal_fp"], "normal_misclassification_rate": st["normal_fp_rate"],
                       "anomaly_recall": an["anomaly_recall"], "attack_to_normal_rate": an["attack_to_normal_rate"],
                       "type_confusion_rate": an["type_confusion_rate"]}
                for i, c in enumerate(CLASSES):
                    key = c.replace("/", "_")
                    row[f"support_{key}"] = int(st["support"][i]); row[f"recall_{key}"] = st["recall"][i]
                    row[f"precision_{key}"] = st["precision"][i]; row[f"f1_{key}"] = st["f1"][i]
                    row[f"zero_recall_{key}"] = bool(st["support"][i] > 0 and st["recall"][i] == 0.0)
                for i in range(5):
                    for j in range(5):
                        ci = CLASSES[i].replace("/", "_"); cj = CLASSES[j].replace("/", "_")
                        row[f"cm_true{i}_{ci}_pred{j}_{cj}"] = int(st["cm"][i, j])
                fs = nc.stats(y[ftp], preds[(arm, seed)][ftp])
                ss = nc.stats(y[ssh], preds[(arm, seed)][ssh])
                row["FTP_Patator_support"] = int(fs["support"][3]); row["FTP_Patator_recall"] = fs["recall"][3] if f == "fold_a" else None
                row["SSH_Patator_support"] = int(ss["support"][3]); row["SSH_Patator_recall"] = ss["recall"][3] if f == "fold_b" else None
                row["A_DoS_recall"] = st["recall"][2] if f == "fold_a" else None
                row["A_DoS_support"] = int(st["support"][2]) if f == "fold_a" else None
                row["A_FTP_recall"] = fs["recall"][3] if f == "fold_a" else None
                row["A_FTP_support"] = int(fs["support"][3]) if f == "fold_a" else None
                row["B_DoS_recall"] = st["recall"][2] if f == "fold_b" else None
                row["B_DoS_support"] = int(st["support"][2]) if f == "fold_b" else None
                row["B_SSH_recall"] = ss["recall"][3] if f == "fold_b" else None
                row["B_SSH_support"] = int(ss["support"][3]) if f == "fold_b" else None
                row["DoS_to_Scan_count"] = int(st["cm"][2, 1])
                row["DoS_to_Normal_count"] = int(st["cm"][2, 0])
                row["FTP_to_Normal_count"] = int(fs["cm"][3, 0])
                row["SSH_to_Normal_count"] = int(ss["cm"][3, 0])
                row["explicit_2027A_FTP_recall"] = fs["recall"][3] if (seed == 2027 and f == "fold_a") else None
                row["explicit_3407B_DoS_to_Scan_count"] = int(st["cm"][2, 1]) if (seed == 3407 and f == "fold_b") else None
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / TABLE_FILES["per_fold"], index=False)
    return df


def build_confusion_and_five_class(run_dir, y, masks, preds):
    rows = []
    frows = []
    for arm in ARMS:
        for seed in SEEDS:
            for scope in ("fold_a", "fold_b", "OOF"):
                st = nc.stats(y[masks[scope]], preds[(arm, seed)][masks[scope]])
                for i, c in enumerate(CLASSES):
                    row = {"architecture": arm, "role": _role(arm), "seed": seed, "scope": scope, "true_class": c,
                           "support": int(st["support"][i]), "diag": int(st["diag"][i])}
                    for j, cj in enumerate(CLASSES):
                        row[f"pred_{cj}"] = int(st["cm"][i, j])
                    row.update({"recall": st["recall"][i], "precision": st["precision"][i], "f1": st["f1"][i]})
                    rows.append(row)
                    frows.append({"architecture": arm, "role": _role(arm), "seed": seed, "scope": scope, "class": c,
                                  "support": int(st["support"][i]), "pred_count": int(st["pred"][i]),
                                  "TP": int(st["diag"][i]), "precision": st["precision"][i],
                                  "recall": st["recall"][i], "f1": st["f1"][i], "unsupported": bool(st["support"][i] == 0)})
        for scope in ("fold_a", "fold_b", "OOF"):
            cms = np.zeros((5, 5), dtype=np.int64)
            for s in SEEDS:
                cms += nc.stats(y[masks[scope]], preds[(arm, s)][masks[scope]])["cm"]
            row_c = cms.sum(1); col_c = cms.sum(0); diag = cms.diagonal()
            rec = [float(diag[i] / row_c[i]) if row_c[i] > 0 else None for i in range(5)]
            prec = [float(diag[i] / col_c[i]) if col_c[i] > 0 else None for i in range(5)]
            f1 = [float(2 * diag[i] / (row_c[i] + col_c[i])) if (row_c[i] + col_c[i]) > 0 else None for i in range(5)]
            for i, c in enumerate(CLASSES):
                row = {"architecture": arm, "role": _role(arm), "seed": "mean", "scope": scope, "true_class": c,
                       "support": int(row_c[i]), "diag": int(diag[i])}
                for j, cj in enumerate(CLASSES):
                    row[f"pred_{cj}"] = int(cms[i, j])
                row.update({"recall": rec[i], "precision": prec[i], "f1": f1[i]})
                rows.append(row)
                frows.append({"architecture": arm, "role": _role(arm), "seed": "mean", "scope": scope, "class": c,
                              "support": int(row_c[i]), "pred_count": int(col_c[i]), "TP": int(diag[i]),
                              "precision": prec[i], "recall": rec[i], "f1": f1[i], "unsupported": bool(row_c[i] == 0)})
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["confusion"], index=False)
    pd.DataFrame(frows).to_csv(run_dir / TABLE_FILES["five_class"], index=False)


def build_anomaly(run_dir, y, masks, preds):
    rows = []
    for arm in ARMS:
        per = {}
        for seed in SEEDS:
            for scope in ("fold_a", "fold_b", "OOF"):
                an = nc.anomaly_stats(y[masks[scope]], preds[(arm, seed)][masks[scope]])
                row = {"architecture": arm, "role": _role(arm), "aggregation": "per_seed", "seed": seed,
                       "scope": scope, **an}
                rows.append(row); per[(seed, scope)] = an
        for scope in ("fold_a", "fold_b", "OOF"):
            keys = [k for k in per[(SEEDS[0], scope)] if k not in ("attack_total", "normal_total")]
            row = {"architecture": arm, "role": _role(arm), "aggregation": "mean_over_seeds", "seed": "mean",
                   "scope": scope, "attack_total": int(sum(per[(s, scope)]["attack_total"] for s in SEEDS)),
                   "normal_total": int(sum(per[(s, scope)]["normal_total"] for s in SEEDS))}
            for k in keys:
                row[k] = float(np.mean([per[(s, scope)][k] for s in SEEDS]))
            rows.append(row)
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["anomaly"], index=False)


def build_highlights(run_dir, y, fold, act, masks, ftp, ssh, preds):
    rows = []

    def add(highlight, arm, seed, f, mask, class_idx, to_normal_label=None, to_scan=False):
        st = nc.stats(y[mask], preds[(arm, seed)][mask])
        row = {"highlight": highlight, "architecture": arm, "role": _role(arm), "seed": seed, "fold": f,
               "support": int(st["support"][class_idx]), "correct_count": int(st["diag"][class_idx]),
               "recall": st["recall"][class_idx],
               "to_normal_count": int(st["cm"][class_idx, 0]),
               "to_scan_count": int(st["cm"][class_idx, 1]) if class_idx != 1 else None,
               "pred_scan_count": int(st["pred"][1])}
        rows.append(row)

    for arm in ARMS:
        for seed in SEEDS:
            add("fold_a_DoS", arm, seed, "fold_a", masks["fold_a"] & (y == 2), 2)
            add("fold_a_FTP", arm, seed, "fold_a", ftp, 3)
            add("fold_b_DoS", arm, seed, "fold_b", masks["fold_b"] & (y == 2), 2)
            add("fold_b_SSH", arm, seed, "fold_b", ssh, 3)
        add("2027_fold_a_FTP", arm, 2027, "fold_a", ftp, 3)
        add("3407_fold_b_DoS_to_Scan", arm, 3407, "fold_b", masks["fold_b"] & (y == 2), 2)
        add("3407_fold_b_DoS", arm, 3407, "fold_b", masks["fold_b"] & (y == 2), 2)
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["highlights"], index=False)


def build_same_key(run_dir, y, masks, preds):
    rows = []
    for scope in ("fold_a", "fold_b", "OOF"):
        for seed in SEEDS:
            p1 = preds[("G1", seed)]; p2 = preds[(ARCH, seed)]
            for ci, c in enumerate(CLASSES):
                counts = same_key_counts(y, p1, p2, ci, masks[scope])
                row = {"pair": PAIR, "scope": scope, "seed": seed, "true_class": c}
                for k in SAME_KEY_FIELDS:
                    row[k] = counts[k]
                rows.append(row)
        # mean rows over seeds
        for ci, c in enumerate(CLASSES):
            sub = [r for r in rows if r["scope"] == scope and r["true_class"] == c and r["seed"] != "mean"]
            row = {"pair": PAIR, "scope": scope, "seed": "mean", "true_class": c,
                   "support": int(np.mean([r["support"] for r in sub]))}
            for k in SAME_KEY_FIELDS:
                if k == "support":
                    continue
                vals = [r[k] for r in sub if r[k] is not None]
                row[k] = float(np.mean(vals)) if vals else None
            rows.append(row)
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["same_key"], index=False)


def _decomp_row(scope, seed, true_class, n_support, both_correct, onlyg, onlyn, bothw,
                cats: Mapping[str, int], normal_truth: int) -> Dict[str, Any]:
    cats = {k: int(cats.get(k, 0)) for k in FOUR_BOTH_WRONG_CATEGORIES}
    catsum = int(sum(cats.values()))
    return {"pair": PAIR, "scope": scope, "seed": seed, "true_class": true_class,
            "n_support": int(n_support), "both_correct": int(both_correct),
            "only_G1_correct": int(onlyg), "only_G1_no_graph_correct": int(onlyn),
            "both_wrong": int(bothw),
            "both_wrong_both_normal": cats["both_wrong_both_normal"],
            "both_wrong_G1_normal_no_graph_wrong_type": cats["both_wrong_G1_normal_no_graph_wrong_type"],
            "both_wrong_no_graph_normal_G1_wrong_type": cats["both_wrong_no_graph_normal_G1_wrong_type"],
            "both_wrong_both_wrong_attack_type": cats["both_wrong_both_wrong_attack_type"],
            "both_wrong_attack_categories_sum": catsum,
            "both_wrong_normal_truth": int(normal_truth),
            "category_sum_plus_normal_truth_equals_both_wrong": bool(catsum + int(normal_truth) == int(bothw))}


def build_error_decomposition(run_dir, y, masks, preds):
    """Per seed/fold/class export of the four mutually exclusive both-wrong cases.

    Rows cover each attack class, ALL_ATTACK (attack classes only), and
    ALL_CLASSES (including Normal) for fold_a, fold_b and OOF, per seed and as
    three-seed means.  For attack truth, the four categories sum to both_wrong.
    For ALL_CLASSES, attack categories + both_wrong_normal_truth == both_wrong.
    """
    attack_idx = list(range(1, 5))
    rows: List[Dict[str, Any]] = []

    def counts_for(scope, seed, ci):
        return same_key_counts(y, preds[("G1", seed)], preds[(ARCH, seed)], ci, masks[scope])

    def add_class_row(scope, seed, ci, cc):
        cats = {k: cc[k] for k in FOUR_BOTH_WRONG_CATEGORIES} if ci != 0 else {}
        normal_truth = cc["both_wrong"] if ci == 0 else 0
        rows.append(_decomp_row(scope, seed, CLASSES[ci], cc["support"], cc["both_correct"],
                                cc["only_G1_correct"], cc["only_G1_no_graph_correct"],
                                cc["both_wrong"], cats, normal_truth))

    def add_aggregate_row(scope, seed, label, ccs, attack_only):
        support = sum(c["support"] for _, c in ccs)
        both = sum(c["both_correct"] for _, c in ccs)
        onlyg = sum(c["only_G1_correct"] for _, c in ccs)
        onlyn = sum(c["only_G1_no_graph_correct"] for _, c in ccs)
        bothw = sum(c["both_wrong"] for _, c in ccs)
        # ccs is list of (ci, counts)
        cats = {k: sum(c[k] for ci, c in ccs if ci != 0) for k in FOUR_BOTH_WRONG_CATEGORIES}
        normal_truth = sum(c["both_wrong"] for ci, c in ccs if ci == 0)
        rows.append(_decomp_row(scope, seed, label, support, both, onlyg, onlyn, bothw, cats, normal_truth))

    for scope in ("fold_a", "fold_b", "OOF"):
        for seed in SEEDS:
            per_ci = {ci: counts_for(scope, seed, ci) for ci in range(5)}
            for ci in range(5):
                add_class_row(scope, seed, ci, per_ci[ci])
            add_aggregate_row(scope, seed, "ALL_ATTACK", [(ci, per_ci[ci]) for ci in attack_idx], True)
            add_aggregate_row(scope, seed, "ALL_CLASSES", [(ci, per_ci[ci]) for ci in range(5)], False)
        for label in [CLASSES[ci] for ci in range(5)] + ["ALL_ATTACK", "ALL_CLASSES"]:
            sub = [r for r in rows if r["scope"] == scope and r["true_class"] == label and r["seed"] != "mean"]
            row: Dict[str, Any] = {"pair": PAIR, "scope": scope, "seed": "mean", "true_class": label}
            for k in ("n_support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong",
                      "both_wrong_both_normal", "both_wrong_G1_normal_no_graph_wrong_type",
                      "both_wrong_no_graph_normal_G1_wrong_type", "both_wrong_both_wrong_attack_type",
                      "both_wrong_attack_categories_sum", "both_wrong_normal_truth"):
                vals = [float(r[k]) for r in sub]
                row[k] = float(np.mean(vals)) if vals else None
            row["category_sum_plus_normal_truth_equals_both_wrong"] = bool(
                all(r["category_sum_plus_normal_truth_equals_both_wrong"] for r in sub))
            rows.append(row)

    cols = ["pair", "scope", "seed", "true_class", "n_support", "both_correct", "only_G1_correct",
            "only_G1_no_graph_correct", "both_wrong", *FOUR_BOTH_WRONG_CATEGORIES,
            "both_wrong_attack_categories_sum", "both_wrong_normal_truth",
            "category_sum_plus_normal_truth_equals_both_wrong"]
    df = pd.DataFrame(rows)[cols]
    df.to_csv(run_dir / TABLE_FILES["error_decomposition"], index=False)

    def rget(scope, seed, true_class):
        return next(r for r in rows if r["scope"] == scope and str(r["seed"]) == str(seed)
                    and r["true_class"] == true_class)

    mean_all = rget("OOF", "mean", "ALL_CLASSES")
    mean_attack = rget("OOF", "mean", "ALL_ATTACK")
    per_seed = {}
    for seed in SEEDS:
        allc = rget("OOF", seed, "ALL_CLASSES")
        atk = rget("OOF", seed, "ALL_ATTACK")
        per_seed[str(seed)] = {
            "both_correct": allc["both_correct"],
            "both_wrong_incl_normal": allc["both_wrong"],
            "both_wrong_attack_only": atk["both_wrong"],
            "both_wrong_normal_truth": allc["both_wrong_normal_truth"],
            **{k: atk[k] for k in FOUR_BOTH_WRONG_CATEGORIES},
        }
    mean = {
        "both_correct": mean_all["both_correct"],
        "both_wrong_incl_normal": mean_all["both_wrong"],
        "both_wrong_attack_only": mean_attack["both_wrong"],
        "both_wrong_normal_truth": mean_all["both_wrong_normal_truth"],
        "both_wrong_attack_categories_sum": mean_attack["both_wrong_attack_categories_sum"],
        **{k: mean_attack[k] for k in FOUR_BOTH_WRONG_CATEGORIES},
    }
    expected_120a = {
        "both_wrong_both_normal": 6748.33,
        "both_wrong_G1_normal_no_graph_wrong_type": 4892.33,
        "both_wrong_no_graph_normal_G1_wrong_type": 272.67,
        "both_wrong_both_wrong_attack_type": 1591.00,
        "both_wrong_attack_only": 13504.33,
        "both_wrong_incl_normal": 13840.67,
        "both_correct": 650745.33,
    }
    expected_check = {k: {"expected_120a": v, "actual": float(mean[k]), "match": bool(abs(float(mean[k]) - v) <= 0.01)}
                      for k, v in expected_120a.items()}
    doc = {
        "generated_at": nc.now_iso(), "pair": PAIR, "run_dir": run_dir.name,
        "definition": {
            "both_wrong": "neither G1 nor G1_no_graph predicted the true class",
            "both_wrong_both_normal": "both predicted Normal (both anomaly miss)",
            "both_wrong_G1_normal_no_graph_wrong_type": "G1 predicted Normal; G1_no_graph predicted a wrong attack type",
            "both_wrong_no_graph_normal_G1_wrong_type": "G1_no_graph predicted Normal; G1 predicted a wrong attack type",
            "both_wrong_both_wrong_attack_type": "both predicted a wrong attack type (neither correct nor Normal)",
            "both_wrong_normal_truth": "both_wrong rows whose true class is Normal (false positives, not an attack miss)",
            "note": "the four categories are mutually exclusive and exhaustive for attack truth; category_sum equals both_wrong for attack classes and ALL_ATTACK; for ALL_CLASSES add both_wrong_normal_truth",
        },
        "scope": "OOF three-seed mean unless stated; means computed from unrounded counts",
        "per_seed_oof": per_seed,
        "mean_over_seeds_oof": mean,
        "expected_120a": expected_120a,
        "expected_120a_check": expected_check,
        "all_expected_120a_match": bool(all(v["match"] for v in expected_check.values())),
    }
    nc.write_json(run_dir / TABLE_FILES["error_decomposition_json"], doc)
    return df


def build_fold_equal(run_dir, y, masks, preds):
    rows = []
    for arm in ARMS:
        per = {}
        for seed in SEEDS:
            a = nc.stats(y[masks["fold_a"]], preds[(arm, seed)][masks["fold_a"]])
            b = nc.stats(y[masks["fold_b"]], preds[(arm, seed)][masks["fold_b"]])
            ana = nc.anomaly_stats(y[masks["fold_a"]], preds[(arm, seed)][masks["fold_a"]])
            anb = nc.anomaly_stats(y[masks["fold_b"]], preds[(arm, seed)][masks["fold_b"]])
            row = {"architecture": arm, "role": _role(arm), "seed": seed,
                   "accuracy": (a["accuracy"] + b["accuracy"]) / 2.0,
                   "macro_f1": (a["macro_f1"] + b["macro_f1"]) / 2.0,
                   "DoS_DDoS_recall": (a["recall"][2] + b["recall"][2]) / 2.0,
                   "BruteForce_recall": (a["recall"][3] + b["recall"][3]) / 2.0,
                   "normal_fp_rate": (a["normal_fp_rate"] + b["normal_fp_rate"]) / 2.0,
                   "anomaly_recall": (ana["anomaly_recall"] + anb["anomaly_recall"]) / 2.0,
                   "fold_a_macro_f1": a["macro_f1"], "fold_b_macro_f1": b["macro_f1"],
                   "fold_a_DoS_recall": a["recall"][2], "fold_b_DoS_recall": b["recall"][2],
                   "fold_a_BruteForce_recall": a["recall"][3], "fold_b_BruteForce_recall": b["recall"][3]}
            rows.append(row); per[seed] = row
        row = {"architecture": arm, "role": _role(arm), "seed": "mean"}
        for k in ("accuracy", "macro_f1", "DoS_DDoS_recall", "BruteForce_recall", "normal_fp_rate", "anomaly_recall",
                  "fold_a_macro_f1", "fold_b_macro_f1", "fold_a_DoS_recall", "fold_b_DoS_recall",
                  "fold_a_BruteForce_recall", "fold_b_BruteForce_recall"):
            row[k] = float(np.mean([per[s][k] for s in SEEDS]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["fold_equal"], index=False)


def build_group_equal(run_dir, man, y, masks, preds):
    gpath = ROOT / "results/p2/m4_preflight_20261230_1608/scoring/group_assign.parquet"
    g = pd.read_parquet(gpath)
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)
    base = man[["session", "record", "y"]].copy()
    base["session"] = base.session.astype(str); base["record"] = base.record.astype(int)
    ga = base.merge(g[["session", "record", "group_id", "group_size"]], on=["session", "record"], how="left", validate="1:1")
    if ga["group_id"].isna().any():
        raise RuntimeError("group_assign missing keys")
    gid = ga["group_id"].to_numpy(); w = 1.0 / ga["group_size"].to_numpy(dtype=float)
    n_groups_total = int(ga["group_id"].nunique())
    rows = []
    for arm in ARMS:
        per = {}
        for seed in SEEDS:
            for scope in ("fold_a", "fold_b", "OOF"):
                mask = masks[scope]; yy = y[mask]; pp = preds[(arm, seed)][mask]; ww = w[mask]
                m = np.bincount(yy * 5 + pp, weights=ww, minlength=25).reshape(5, 5)
                rs = m.sum(1); cs = m.sum(0); dg = m.diagonal()
                f1 = np.divide(2 * dg, np.maximum(rs + cs, 1e-300), out=np.zeros(5), where=(rs + cs) > 0)
                atk_w = float(rs[1:].sum()); atk_miss = float(m[1:, 0].sum())
                row = {"architecture": arm, "role": _role(arm), "seed": seed, "scope": scope,
                       "group_weighted_macro_f1": float(f1.mean()),
                       "group_weighted_accuracy": float(dg.sum() / ww.sum()),
                       "group_weighted_anomaly_recall": float((atk_w - atk_miss) / atk_w) if atk_w > 0 else None,
                       "group_weighted_DoS_recall": float(dg[2] / rs[2]) if rs[2] > 0 else None,
                       "group_weighted_BruteForce_recall": float(dg[3] / rs[3]) if rs[3] > 0 else None,
                       "n_groups": int(len(set(gid[mask]))), "n_rows": int(mask.sum())}
                rows.append(row); per[(seed, scope)] = row
        for scope in ("fold_a", "fold_b", "OOF"):
            row = {"architecture": arm, "role": _role(arm), "seed": "mean", "scope": scope, "n_groups": n_groups_total}
            for k in ("group_weighted_macro_f1", "group_weighted_accuracy", "group_weighted_anomaly_recall",
                      "group_weighted_DoS_recall", "group_weighted_BruteForce_recall"):
                row[k] = float(np.mean([per[(s, scope)][k] for s in SEEDS]))
            row["n_rows"] = int(sum(per[(s, scope)]["n_rows"] for s in SEEDS))
            rows.append(row)
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["group_equal"], index=False)
    return n_groups_total


def build_stability(run_dir, y, masks, preds):
    rows = []
    for arm in ARMS:
        per = {}
        for seed in SEEDS:
            for f in FOLDS:
                st = nc.stats(y[masks[f]], preds[(arm, seed)][masks[f]])
                for ci, c in ((2, "DoS/DDoS"), (3, "BruteForce")):
                    sup = int(st["support"][ci]); rec = st["recall"][ci]
                    rows.append({"architecture": arm, "role": _role(arm), "seed": seed, "fold": f, "class": c,
                                 "row_type": "cell", "support": sup, "recall": rec,
                                 "zero_recall": bool(sup > 0 and rec == 0.0) if sup > 0 else None,
                                 "supported": bool(sup > 0), "n_supported_cells": None,
                                 "n_zero_recall_cells": None, "min_nonzero_recall": None,
                                 "max_recall": None, "fold_variation_mean": None,
                                 "stability_pass": None})
                    per[(seed, f, c)] = (sup, rec)
        for c in ("DoS/DDoS", "BruteForce"):
            supported = [(s, f) for s in SEEDS for f in FOLDS if per[(s, f, c)][0] > 0]
            zeros = [(s, f) for s, f in supported if per[(s, f, c)][1] == 0.0]
            nz = [per[(s, f, c)][1] for s, f in supported if per[(s, f, c)][1] > 0]
            gaps = []
            for s in SEEDS:
                a = per[(s, "fold_a", c)][1]; b = per[(s, "fold_b", c)][1]
                if per[(s, "fold_a", c)][0] > 0 and per[(s, "fold_b", c)][0] > 0 and a is not None and b is not None:
                    gaps.append(abs(a - b))
            rows.append({"architecture": arm, "role": _role(arm), "seed": "summary", "fold": "all", "class": c,
                         "row_type": "summary", "support": None, "recall": None, "zero_recall": None, "supported": None,
                         "n_supported_cells": len(supported), "n_zero_recall_cells": len(zeros),
                         "min_nonzero_recall": float(min(nz)) if nz else None,
                         "max_recall": float(max((per[(s, f, c)][1] for s, f in supported), default=None)) if supported else None,
                         "fold_variation_mean": float(np.mean(gaps)) if gaps else None,
                         "stability_pass": bool(len(zeros) == 0)})
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["stability"], index=False)


def build_task_status(run_dir, cfg, man):
    rows = []
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    base = json.loads((run_dir / "m4b_nograph_g1_replay.json").read_text(encoding="utf-8"))
    mtasks = {(t["fold"], int(t["seed"])): t for t in manifest.get("tasks", []) if t.get("status") == "ok"}
    for seed in SEEDS:
        for f in FOLDS:
            t = mtasks.get((f, seed))
            ck = run_dir / "arch/checkpoints" / ARCH / f"{f}_seed_{seed}.pt"
            rows.append({"architecture": ARCH, "role": "new_training", "seed": seed, "fold": f,
                         "task": "new_training", "status": "ok" if t else "missing",
                         "passed": bool(t is not None),
                         "best_epoch": t.get("best_epoch") if t else None, "epochs_run": t.get("epochs_run") if t else None,
                         "checkpoint": nc.rel_to_root(ck) if ck.exists() else None,
                         "checkpoint_sha256": nc.sha(ck) if ck.exists() else None,
                         "result_sha256": t.get("result_sha256") if t else None,
                         "flips": t.get("replay_class_flips") if t else None,
                         "max_abs_prob_diff": t.get("replay_max_abs_prob_diff") if t else None})
    btasks = {(x["fold"], int(x["seed"])): x for x in base.get("tasks", [])}
    for seed in SEEDS:
        for f in FOLDS:
            t = btasks.get((f, seed), {})
            rows.append({"architecture": "G1", "role": "baseline_reused", "seed": seed, "fold": f,
                         "task": "baseline_replay", "status": "ok" if t.get("passed") else "missing",
                         "passed": bool(t.get("passed")),
                         "best_epoch": None, "epochs_run": None,
                         "checkpoint": t.get("checkpoint"), "checkpoint_sha256": t.get("checkpoint_sha256"),
                         "result_sha256": None, "flips": t.get("flips"), "max_abs_prob_diff": t.get("max_abs_prob_diff")})
    for seed in SEEDS:
        rows.append({"architecture": "G0", "role": "background_frozen_m3", "seed": seed, "fold": "OOF",
                     "task": "background_predictions", "status": "frozen", "passed": None,
                     "best_epoch": None, "epochs_run": None,
                     "checkpoint": None, "checkpoint_sha256": None, "result_sha256": None,
                     "flips": None, "max_abs_prob_diff": None})
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["task_status"], index=False)


def build_cost(run_dir, cfg):
    rows = []
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    mtasks = {(t["fold"], int(t["seed"])): t for t in manifest.get("tasks", []) if t.get("status") == "ok"}
    for seed in SEEDS:
        for f in FOLDS:
            r = json.loads((run_dir / "arch/results" / ARCH / f"{f}_seed_{seed}.json").read_text(encoding="utf-8"))
            rows.append({"architecture": ARCH, "role": "new_training", "seed": seed, "fold": f,
                         "n_params_registered": r.get("n_params"), "n_params_participating": na.PARTICIPATING_PARAMS,
                         "n_params_graph_unused": na.GRAPH_PARAMS,
                         "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                         "train_seconds": r.get("train_seconds"), "total_seconds": r.get("total_seconds"),
                         "elapsed_wall_s": mtasks.get((f, seed), {}).get("elapsed_wall_s"),
                         "peak_rss_mb": r.get("peak_rss_mb"),
                         "inference_seconds_per_1000_flows": r.get("inference_seconds_per_1000_flows"),
                         "n_val": r.get("val_n"), "n_train_graphs": len(r.get("logs", [])) and None or None})
    for seed in SEEDS:
        sub = [r for r in rows if r["architecture"] == ARCH and r["fold"] != "mean" and r["seed"] == seed]
        pass
    row = {"architecture": ARCH, "role": "new_training", "seed": "mean", "fold": "mean"}
    for k in ("n_params_registered", "n_params_participating", "n_params_graph_unused", "epochs_run", "train_seconds",
              "total_seconds", "elapsed_wall_s", "peak_rss_mb", "inference_seconds_per_1000_flows", "n_val"):
        vals = [r[k] for r in rows if r["architecture"] == ARCH and r["seed"] != "mean" and k in r and r[k] is not None]
        row[k] = float(np.mean(vals)) if vals else None
    row["best_epoch"] = None
    rows.append(row)
    # baseline G1 frozen M4-B results (reused; read-only)
    m4b = ROOT / "results/p2/m4b_20261230_1930"
    for seed in SEEDS:
        for f in FOLDS:
            r = json.loads((m4b / "arch/results/G1" / f"{f}_seed_{seed}.json").read_text(encoding="utf-8"))
            rows.append({"architecture": "G1", "role": "baseline_reused", "seed": seed, "fold": f,
                         "n_params_registered": r.get("n_params"), "n_params_participating": None,
                         "n_params_graph_unused": None,
                         "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                         "train_seconds": r.get("train_seconds"), "total_seconds": r.get("total_seconds"),
                         "elapsed_wall_s": r.get("elapsed_wall_s"), "peak_rss_mb": r.get("peak_rss_mb"),
                         "inference_seconds_per_1000_flows": r.get("inference_seconds_per_1000_flows"),
                         "n_val": r.get("val_n"), "n_train_graphs": None})
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["cost"], index=False)


def build_g1_replay_csv(run_dir, y, preds):
    base = json.loads((run_dir / "m4b_nograph_g1_replay.json").read_text(encoding="utf-8"))
    rows = []
    for t in base["tasks"]:
        rows.append({"row_type": "per_checkpoint", "fold": t["fold"], "seed": int(t["seed"]),
                     "n": t["n_replay"], "flips": t["flips"], "max_abs_prob_diff": t["max_abs_prob_diff"],
                     "y_mismatch": t["y_mismatch"], "passed": t["passed"],
                     "checkpoint": t["checkpoint"], "checkpoint_sha256": t["checkpoint_sha256"],
                     "replay_macro_f1": None, "expected_macro_f1": None, "f1_abs_diff": None,
                     "flips_vs_saved_oof": None, "max_abs_prob_diff_vs_saved_oof": None})
    for o in base["oof"]:
        seed = int(o["seed"])
        f1 = nc.stats(y, preds[("G1", seed)])["macro_f1"]
        rows.append({"row_type": "oof_macro_f1", "fold": "OOF", "seed": seed, "n": o["n"], "flips": None,
                     "max_abs_prob_diff": None, "y_mismatch": None, "passed": o["passed"],
                     "checkpoint": None, "checkpoint_sha256": None,
                     "replay_macro_f1": f1, "expected_macro_f1": o["expected_macro_f1"],
                     "f1_abs_diff": abs(f1 - o["expected_macro_f1"]),
                     "flips_vs_saved_oof": o["flips_vs_saved_oof"],
                     "max_abs_prob_diff_vs_saved_oof": o["max_abs_prob_diff_vs_saved_oof"]})
    pd.DataFrame(rows).to_csv(run_dir / TABLE_FILES["g1_replay"], index=False)


def build_context(run_dir, cfg):
    src = ROOT / cfg["frozen_inputs"]["audit_118"]["inference_only_csv"]
    d = pd.read_csv(src)
    d["source"] = "results/audit_118/inference_only.csv"
    d["role"] = "context_only_not_in_training_ranking"
    d["row_type"] = "per_seed_fold_label"
    total_rows = int(d[d["label"] == "all"]["rows"].sum())
    changed = int(d[d["label"] == "all"]["changed"].sum())
    only_full = int(d[d["label"] == "all"]["only_full_correct"].sum())
    only_muted = int(d[d["label"] == "all"]["only_muted_correct"].sum())
    summary = pd.DataFrame([
        {"source": "results/audit_118/inference_only.csv", "role": "context_only_not_in_training_ranking",
         "row_type": "summary", "seed": "all", "fold": "all", "label": "all", "rows": total_rows,
         "changed": changed, "only_full_correct": only_full, "only_muted_correct": only_muted},
    ])
    summary["changed_rate"] = summary["changed"] / summary["rows"]
    out = pd.concat([d, summary], ignore_index=True, sort=False)
    out.to_csv(run_dir / TABLE_FILES["context"], index=False)


def build_summary(run_dir, cfg, table_dfs: Dict[str, pd.DataFrame], n_groups: int):
    main = table_dfs["main"]; paired = table_dfs["paired"]
    out: Dict[str, Any] = {"generated_at": nc.now_iso(), "run_id": nc.RUN_ID, "protocol_sha256": nc.sha(run_dir / "config_snapshot.yaml"),
                           "primary_contrast": "G1 - G1_no_graph", "arms": {"G1": ROLES["G1"], "G1_no_graph": ROLES["G1_no_graph"], "G0": ROLES["G0"]},
                           "read_from": "per-row predictions from saved/reloaded weights; G0 background from frozen M3 predictions",
                           "direction_note": "lower_better: attack_to_normal_rate, normal_fp_rate, type_confusion_rate; all others higher_better",
                           "worst_direction_rule": "For G1 - G1_no_graph, lower-is-better metrics select the MAXIMUM delta as worst; higher-is-better metrics select the MINIMUM delta as worst; the delta sign is preserved. Ties keep the first cell in seed order [42, 2027, 3407] x fold order [fold_a, fold_b]. Numeric minima independent of direction are retained as min_delta/min_seed/min_fold only.",
                           "revision": {"id": "120b", "run_dir": run_dir.name,
                                        "note": "errata revision per 120A; derived tables regenerated from unchanged weights/predictions; no formal training"}}
    # key values
    def row_of(df, **kw):
        m = np.ones(len(df), dtype=bool)
        for k, v in kw.items():
            m &= (df[k].astype(str) == str(v)).to_numpy()
        return df[m].iloc[0].to_dict() if m.any() else None
    key = {}
    for arm in ARMS:
        for seed in SEEDS:
            r = row_of(main, architecture=arm, seed=seed, scope="OOF", aggregation="per_seed")
            if r:
                key[f"{arm}|seed_{seed}|OOF"] = {k: r.get(k) for k in ("n", "accuracy", "macro_f1", "anomaly_recall",
                                                                        "attack_to_normal_rate", "normal_fp_rate", "type_confusion_rate")}
        r = row_of(main, architecture=arm, seed="mean", scope="OOF", aggregation="mean_over_seeds")
        if r:
            key[f"{arm}|mean_OOF"] = {k: r.get(k) for k in ("accuracy", "macro_f1", "macro_f1_sample_std", "macro_f1_worst",
                                                             "anomaly_recall", "attack_to_normal_rate", "normal_fp_rate",
                                                             "type_confusion_rate", "stability_pass",
                                                             "n_fold_seed_zero_recall_DoS_DDoS", "n_fold_seed_zero_recall_BruteForce")}
    out["key_metrics"] = key
    out["primary_paired_deltas"] = {}
    for metric in METRICS + ["macro_f1"]:
        for scope in ("oof_mean_of_seeds", "fold_a", "fold_b", "all_6_cells", "all_3_cells",
                      "fold_equal_mean_of_seeds", "group_equal_mean_of_seeds"):
            r = row_of(paired, metric=metric, scope=scope, seed="mean")
            if r:
                out["primary_paired_deltas"][f"{metric}|{scope}"] = {k: r.get(k) for k in (
                    "A_value", "B_value", "mean_delta", "sample_std", "worst_seed", "worst_fold", "worst_delta",
                    "min_seed", "min_fold", "min_delta",
                    "n_positive", "n_negative", "n_zero", "direction_consistent", "n_cells", "direction")}
    out["highlights"] = {"fold_a_DoS": "see m4b_nograph_highlights.csv", "fold_a_FTP": "see m4b_nograph_highlights.csv",
                         "fold_b_DoS": "see m4b_nograph_highlights.csv", "fold_b_SSH": "see m4b_nograph_highlights.csv",
                         "2027_fold_a_FTP": "see m4b_nograph_highlights.csv", "3407_fold_b_DoS_to_Scan": "see m4b_nograph_highlights.csv"}
    out["group_equal"] = {"directed_groups": n_groups, "expected": 148278, "matches_expected": bool(n_groups == 148278),
                          "note": "directed-group-equal rebuild from m4_preflight scoring/group_assign.parquet; reported separately, not mixed into primary"}
    out["baseline_g1_replay"] = {"n_checkpoints": 6, "rows": 2112576, "role": "G1 main comparison arm; frozen M4-B checkpoints reloaded (not retrained)",
                                 "record": "m4b_nograph_g1_replay.csv / m4b_nograph_g1_replay.json"}
    out["context_only"] = {"source": "results/audit_118/inference_only.csv", "changed_rate": cfg["expected"]["context_inference_only_changed_rate"],
                           "in_ranking": False, "note": "G1 inference-time graph-off sensitivity from 118A; same weights with branch switched off at inference, NOT the trained G1_no_graph arm"}
    out["stability"] = {"note": "any supported fold x seed DoS/DDoS or BruteForce zero recall fails the stability check; see m4b_nograph_stability.csv"}
    ed_path = run_dir / TABLE_FILES["error_decomposition_json"]
    if ed_path.exists():
        ed = json.loads(ed_path.read_text(encoding="utf-8"))
        out["error_decomposition"] = {
            "source": TABLE_FILES["error_decomposition_json"],
            "csv": TABLE_FILES["error_decomposition"],
            "scope": ed.get("scope"),
            "definition": ed.get("definition"),
            "mean_over_seeds_oof": ed.get("mean_over_seeds_oof"),
            "expected_120a": ed.get("expected_120a"),
            "expected_120a_check": ed.get("expected_120a_check"),
            "all_expected_120a_match": ed.get("all_expected_120a_match"),
            "note": "four mutually exclusive both-wrong categories replace the old both_wrong - both_wrong_anomaly_miss subtraction",
        }
    out["interpretation_limits"] = [
        "Three seeds same direction is descriptive only; no significance test and no independent-generalization claim.",
        "Both folds share sessions/hosts/services and validation labels participate in early stopping; conclusions limited to the two-fold development set.",
        "G0/C4 is background only and unchanged; do not rerank.",
        "Registered parameter counts are equal (91,109) but actual participating capacity is 3,429 vs full G1; effective capacity is not equal.",
        "G1 inference-time graph-off is context only, not a trained no-graph arm.",
    ]
    out["files"] = {k: {"path": v, "sha256": nc.sha(run_dir / v)} for k, v in TABLE_FILES.items()
                    if k != "summary" and (run_dir / v).exists()}
    nc.write_json(run_dir / TABLE_FILES["summary"], out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(nc.RUN_DIR))
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    cfg, protocol_sha = nc.load_run_config(run_dir)
    run_id = str(cfg["output"]["run_id"])
    if protocol_sha != nc.sha(nc.DEFAULT_CONFIG):
        # test/temp copies may use their own snapshot; report only binds the snapshot it reads
        pass
    # report-code snapshots at final report time: create once; later calls compare and refuse if changed
    snap = nc.ensure_snapshots(run_dir, "report", nc.REPORT_SNAPSHOT_FILES, protocol_sha, run_id, create=True)
    data, man = nc.load_manifest_and_data(cfg)
    # G1 baseline replay predictions are required for the main comparison arm; run the
    # frozen-checkpoint reload if the preflight/pilot record is not present in this run dir.
    need_base = not (run_dir / "m4b_nograph_g1_replay.json").exists() or not all(
        (run_dir / "arch/replay/g1_predictions" / f"G1_seed_{s}_oof.parquet").exists() for s in SEEDS)
    if need_base:
        nc.replay_g1_baseline(data, cfg, nc.views_for_folds(data), run_dir)
    oof = build_oof(run_dir, man)
    preds = nc.load_arm_predictions(run_dir, man)
    y, fold, masks, act, ftp, ssh = _masks(man)
    global man_sessions, man_records
    man_sessions = man["session"].to_numpy(); man_records = man["record"].to_numpy()
    dfs: Dict[str, pd.DataFrame] = {}
    dfs["main"] = build_main(run_dir, y, fold, masks, act, ftp, ssh, preds)
    # group helper needs man sessions; build_paired uses them
    dfs["paired"] = build_paired(run_dir, y, fold, masks, act, ftp, ssh, preds)
    dfs["per_fold"] = build_per_fold(run_dir, y, fold, masks, ftp, ssh, preds)
    build_confusion_and_five_class(run_dir, y, masks, preds)
    build_anomaly(run_dir, y, masks, preds)
    build_highlights(run_dir, y, fold, act, masks, ftp, ssh, preds)
    build_same_key(run_dir, y, masks, preds)
    build_error_decomposition(run_dir, y, masks, preds)
    build_fold_equal(run_dir, y, masks, preds)
    n_groups = build_group_equal(run_dir, man, y, masks, preds)
    build_stability(run_dir, y, masks, preds)
    build_task_status(run_dir, cfg, man)
    build_cost(run_dir, cfg)
    build_g1_replay_csv(run_dir, y, preds)
    build_context(run_dir, cfg)
    build_summary(run_dir, cfg, dfs, n_groups)
    print(json.dumps({"mode": "report", "run_id": run_id, "protocol_sha256": protocol_sha,
                      "report_snapshot": snap, "oof_all_passed": oof["all_passed"],
                      "group_count": n_groups, "tables": sorted([v for k, v in TABLE_FILES.items() if k != "summary"])},
                     ensure_ascii=False, indent=2), flush=True)
    return 0


man_sessions = None
man_records = None


if __name__ == "__main__":
    raise SystemExit(main())
