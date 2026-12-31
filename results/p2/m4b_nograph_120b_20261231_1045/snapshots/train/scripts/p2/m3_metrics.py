#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M3 canonical metrics, per-fold/per-activity/per-batch aggregation, key/support
verification and pre-registered selection rule.

All metrics are computed from counts so they are exact, fast and independent of
sklearn quirks; tests/p2/test_m3_metrics.py cross-checks them against the old
canonical scripts/_activity_repair_lib.read_metric (read-only).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.p2.m3_common import CLASSES, CLASS_TO_ID, SEEDS

N_CLASSES = len(CLASSES)


def confusion_matrix_np(y: np.ndarray, pred: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    if len(y) != len(pred):
        raise ValueError("y/pred length mismatch")
    if len(y) and (y.min() < 0 or y.max() >= n_classes or pred.min() < 0 or pred.max() >= n_classes):
        raise ValueError("labels outside class range")
    return np.bincount(y * n_classes + pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def metrics_from_confusion(cm: np.ndarray, classes: Sequence[str] = CLASSES) -> Dict[str, Any]:
    cm = np.asarray(cm, dtype=np.int64)
    k = len(classes)
    if cm.shape != (k, k):
        raise ValueError(f"confusion shape {cm.shape} != ({k},{k})")
    n = int(cm.sum())
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.int64)
    pred_counts = cm.sum(axis=0).astype(np.int64)
    fp = pred_counts - tp
    fn = support - tp
    precision = np.divide(tp, tp + fp, out=np.zeros(k, dtype=np.float64), where=(tp + fp) > 0)
    recall_raw = np.divide(tp, support, out=np.zeros(k, dtype=np.float64), where=support > 0)
    f1 = np.divide(2 * precision * recall_raw, precision + recall_raw, out=np.zeros(k, dtype=np.float64),
                   where=(precision + recall_raw) > 0)
    present = [i for i in range(k) if int(support[i]) > 0]
    per_class = {}
    for i, c in enumerate(classes):
        per_class[c] = {
            "precision": float(precision[i]),
            "recall": None if int(support[i]) == 0 else float(recall_raw[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
    macro_fixed = float(np.mean(f1))
    macro_present = float(np.mean([f1[i] for i in present])) if present else None
    macro_recall_present = float(np.mean([recall_raw[i] for i in present])) if present else None
    worst_recall = float(np.min([recall_raw[i] for i in present])) if present else None
    # legacy union macro-F1 (old sklearn labels=None): classes in y or pred only
    union = [i for i in range(k) if support[i] > 0 or pred_counts[i] > 0]
    legacy = float(np.mean([f1[i] for i in union])) if union else None
    return {
        "n": n,
        "accuracy": float(tp.sum() / n) if n else None,
        "macro_f1_fixed5": macro_fixed,
        "macro_f1_present": macro_present,
        "macro_present_classes": [classes[i] for i in present],
        "missing_true_classes": [classes[i] for i in range(k) if int(support[i]) == 0],
        "macro_recall_present": macro_recall_present,
        "worst_class_recall": worst_recall,
        "legacy_macro_union": legacy,
        "per_class": per_class,
        "support": {c: int(support[i]) for i, c in enumerate(classes)},
        "pred_counts": {c: int(pred_counts[i]) for i, c in enumerate(classes)},
        "pred_share": {c: (float(pred_counts[i] / n) if n else None) for i, c in enumerate(classes)},
        "confusion": cm.tolist(),
    }


def metrics_from_probs(y: Any, probs: Any, classes: Sequence[str] = CLASSES) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(classes):
        raise ValueError(f"probs shape {probs.shape} != [N,{len(classes)}]")
    pred = probs.argmax(axis=1).astype(np.int64)
    return metrics_from_confusion(confusion_matrix_np(y, pred, len(classes)), classes)


def metrics_from_pred(y: Any, pred: Any, classes: Sequence[str] = CLASSES) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    return metrics_from_confusion(confusion_matrix_np(y, pred, len(classes)), classes)


def grouped_metrics(y: Any, pred: Any, group_codes: Any, group_names: Sequence[str],
                    expected_groups: Optional[Sequence[str]] = None,
                    classes: Sequence[str] = CLASSES) -> Dict[str, Any]:
    """Per-group metrics + pre-registered grouped mean (fixed5) over present groups.

    Missing groups (no rows) are reported as NA and excluded from the mean; the
    canonical data check separately requires every pre-registered validation
    capture batch to be present.
    """
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    codes = np.asarray(group_codes, dtype=np.int64)
    per_group: Dict[str, Any] = {}
    missing = []
    fixed5_vals = []
    present_vals = []
    for gi, name in enumerate(group_names):
        m = codes == gi
        if not m.any():
            per_group[str(name)] = None
            if expected_groups is None or str(name) in set(map(str, expected_groups)):
                missing.append(str(name))
            continue
        met = metrics_from_pred(y[m], pred[m], classes)
        per_group[str(name)] = met
        fixed5_vals.append(met["macro_f1_fixed5"])
        if met["macro_f1_present"] is not None:
            present_vals.append(met["macro_f1_present"])
    out = {
        "per_group": per_group,
        "n_groups_present": int(len(fixed5_vals)),
        "n_groups_expected": int(len(group_names) if expected_groups is None else len(expected_groups)),
        "missing_groups": sorted(missing),
        "grouped_macro_f1_fixed5_mean": float(np.mean(fixed5_vals)) if fixed5_vals else None,
        "grouped_macro_f1_present_mean": float(np.mean(present_vals)) if present_vals else None,
        "per_group_macro_f1_fixed5": {str(n): (None if per_group[str(n)] is None else per_group[str(n)]["macro_f1_fixed5"])
                                      for n in group_names},
    }
    return out


def per_activity_metrics(y: Any, pred: Any, activity_codes: Any, activity_names: Sequence[str],
                         classes: Sequence[str] = CLASSES) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    codes = np.asarray(activity_codes, dtype=np.int64)
    per_activity: Dict[str, Any] = {}
    present_recalls = []
    present_f1s = []
    supports_total = {}
    for gi, name in enumerate(activity_names):
        m = codes == gi
        if not m.any():
            continue
        met = metrics_from_pred(y[m], pred[m], classes)
        per_activity[str(name)] = {
            "n": met["n"], "accuracy": met["accuracy"],
            "macro_f1_fixed5": met["macro_f1_fixed5"],
            "macro_f1_present": met["macro_f1_present"],
            "macro_recall_present": met["macro_recall_present"],
            "per_class_recall": {c: met["per_class"][c]["recall"] for c in classes},
            "per_class_support": met["support"],
            "support": met["support"],
            "pred_counts": met["pred_counts"],
        }
        if met["macro_recall_present"] is not None:
            present_recalls.append(met["macro_recall_present"])
        if met["macro_f1_present"] is not None:
            present_f1s.append(met["macro_f1_present"])
        for c, s in met["support"].items():
            supports_total[c] = supports_total.get(c, 0) + int(s)
    return {
        "per_activity": per_activity,
        "n_activities_present": int(len(per_activity)),
        "activity_equal_macro_recall": float(np.mean(present_recalls)) if present_recalls else None,
        "activity_equal_macro_f1_present": float(np.mean(present_f1s)) if present_f1s else None,
        "support_total": supports_total,
    }


def _stats(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "worst": None, "best": None}
    a = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else None,
        "worst": float(a.min()),
        "best": float(a.max()),
    }


AGG_KEYS = ["accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall"]


def aggregate_seed_metrics(seed_metrics: Mapping[Any, Mapping[str, Any]],
                           classes: Sequence[str] = CLASSES) -> Dict[str, Any]:
    """Mean/std(ddof=1)/worst/best over seeds; per-class recall/precision/f1 stats."""
    seeds = list(seed_metrics.keys())
    if not seeds:
        raise ValueError("no seed metrics")
    out: Dict[str, Any] = {"seeds": [str(s) for s in seeds], "n_seeds": len(seeds), "scalars": {}, "per_class": {}}
    for key in AGG_KEYS:
        vals = [seed_metrics[s].get(key) for s in seeds]
        out["scalars"][key] = _stats(vals)
    supports = None
    for s in seeds:
        sup = seed_metrics[s]["support"]
        if supports is None:
            supports = sup
        elif sup != supports:
            raise ValueError(f"support mismatch across seeds: {supports} != {sup}")
    out["support"] = dict(supports)
    for c in classes:
        rec = [seed_metrics[s]["per_class"][c]["recall"] for s in seeds]
        prec = [seed_metrics[s]["per_class"][c]["precision"] for s in seeds]
        f1 = [seed_metrics[s]["per_class"][c]["f1"] for s in seeds]
        rec_clean = [float(v) for v in rec if v is not None]
        out["per_class"][c] = {
            "support": int(supports[c]),
            "recall": _stats(rec),
            "precision": _stats(prec),
            "f1": _stats(f1),
            "zero_recall_seeds": [str(s) for s in seeds if seed_metrics[s]["per_class"][c]["recall"] == 0],
            "missing_recall_seeds": [str(s) for s in seeds if seed_metrics[s]["per_class"][c]["recall"] is None],
            "mean_recall_present_seeds": float(np.mean(rec_clean)) if rec_clean else None,
        }
    return out


def support_consistency(metrics_by_model_seed: Mapping[str, Mapping[Any, Mapping[str, Any]]],
                        classes: Sequence[str] = CLASSES) -> Dict[str, Any]:
    """Verify every model/seed has identical per-class support; returns problems."""
    problems: List[str] = []
    base = None
    base_key = None
    for model, by_seed in metrics_by_model_seed.items():
        for seed, met in by_seed.items():
            sup = {c: int(met["support"][c]) for c in classes}
            if base is None:
                base, base_key = sup, f"{model}/{seed}"
            elif sup != base:
                problems.append(f"support mismatch {model}/{seed} {sup} != {base_key} {base}")
    return {"ok": not problems, "problems": problems, "support": base}


def selection_rank(candidates: Mapping[str, Mapping[str, Any]],
                   baseline_id: str = "C0-GAT",
                   classes: Sequence[str] = CLASSES,
                   zero_recall_strict: bool = True) -> Dict[str, Any]:
    """Pre-registered eligibility + ranking.

    candidates[cid] needs:
      aggregate: output of aggregate_seed_metrics
      seed_metrics: {seed: canonical OOF metrics}
      inference_seconds_per_1000_flows: float (optional; inf if missing)
      n_params: int (optional; large if missing)
    Eligibility: support DoS/DDoS>0 and BruteForce>0; no seed zero recall for
    either class (strict) ; mean recall each class >= C0-GAT mean recall.
    Rank: mean Macro-F1 desc, worst-seed Macro-F1 desc, inference cost asc,
    n_params asc, candidate id asc.
    """
    if baseline_id not in candidates:
        raise ValueError(f"baseline {baseline_id} missing from candidates")
    base_agg = candidates[baseline_id]["aggregate"]
    guard_classes = ["DoS/DDoS", "BruteForce"]
    rows = []
    for cid, entry in candidates.items():
        agg = entry["aggregate"]
        sm = entry.get("seed_metrics", {})
        reasons: List[str] = []
        lenient_reasons: List[str] = []
        for c in guard_classes:
            sup = int(agg["per_class"][c]["support"])
            if sup <= 0:
                reasons.append(f"{c}: zero OOF support")
                lenient_reasons.append(f"{c}: zero OOF support")
            rec_vals = [sm[s]["per_class"][c]["recall"] for s in sm] if sm else [agg["per_class"][c]["recall"]["worst"]]
            mean_rec = agg["per_class"][c]["recall"]["mean"]
            if zero_recall_strict:
                if any((v is None) or (abs(float(v)) <= 0.0) for v in rec_vals):
                    reasons.append(f"{c}: zero recall in at least one seed")
            if mean_rec is None or mean_rec <= 0.0:
                lenient_reasons.append(f"{c}: mean recall zero")
            cand_mean = agg["per_class"][c]["recall"]["mean"]
            base_mean = base_agg["per_class"][c]["recall"]["mean"]
            if cand_mean is None or base_mean is None or cand_mean + 1e-12 < base_mean:
                reasons.append(f"{c}: mean recall {cand_mean} below C0-GAT {base_mean}")
                lenient_reasons.append(f"{c}: mean recall {cand_mean} below C0-GAT {base_mean}")
        mean_f1 = agg["scalars"]["macro_f1_fixed5"]["mean"]
        worst_f1 = agg["scalars"]["macro_f1_fixed5"]["worst"]
        cost = entry.get("inference_seconds_per_1000_flows")
        cost = float(cost) if cost is not None else float("inf")
        npar = entry.get("n_params")
        npar = int(npar) if npar is not None else (1 << 62)
        rows.append({
            "candidate": cid,
            "eligible": not reasons,
            "reasons": reasons,
            "lenient_eligible": not lenient_reasons,
            "lenient_reasons": lenient_reasons,
            "mean_macro_f1_fixed5": mean_f1,
            "worst_seed_macro_f1_fixed5": worst_f1,
            "inference_seconds_per_1000_flows": None if cost == float("inf") else cost,
            "n_params": None if npar == (1 << 62) else npar,
            "mean_recall_DoS_DDoS": agg["per_class"]["DoS/DDoS"]["recall"]["mean"],
            "mean_recall_BruteForce": agg["per_class"]["BruteForce"]["recall"]["mean"],
            "zero_recall_seeds_DoS_DDoS": agg["per_class"]["DoS/DDoS"]["zero_recall_seeds"],
            "zero_recall_seeds_BruteForce": agg["per_class"]["BruteForce"]["zero_recall_seeds"],
            "_key": (-(mean_f1 if mean_f1 is not None else -1e9),
                     -(worst_f1 if worst_f1 is not None else -1e9), cost, npar, cid),
        })
    eligible = sorted([r for r in rows if r["eligible"]], key=lambda r: r["_key"])
    ineligible = sorted([r for r in rows if not r["eligible"]], key=lambda r: r["_key"])
    lenient = sorted([r for r in rows if r["lenient_eligible"]], key=lambda r: r["_key"])
    for i, r in enumerate(eligible, 1):
        r["rank"] = i
    for r in ineligible:
        r["rank"] = None
    for r in rows:
        r.pop("_key", None)
    for i, r in enumerate(lenient, 1):
        r["lenient_rank"] = i
    for r in rows:
        r.setdefault("lenient_rank", None)
    return {
        "baseline_id": baseline_id,
        "zero_recall_strict": bool(zero_recall_strict),
        "eligible": eligible,
        "ineligible": ineligible,
        "lenient_eligible": lenient,
        "lenient_winner": lenient[0]["candidate"] if lenient else None,
        "winner": eligible[0]["candidate"] if eligible else None,
        "no_eligible_action": "keep C0-GAT as baseline and deliver failure report" if not eligible else None,
        "ranking_rule": "mean OOF fixed5 Macro-F1 desc; worst-seed fixed5 Macro-F1 desc; inference seconds/1000 OOF flows asc; trainable params asc; candidate id asc",
    }


def verify_oof_predictions(pred_df: Any, manifest_df: Any,
                           classes: Sequence[str] = CLASSES,
                           prob_tol: float = 1e-5) -> Dict[str, Any]:
    """Verify prediction rows against the canonical OOF manifest.

    pred_df columns: session, record, fold, y, p_<class>..., pred (optional).
    manifest_df columns: session, record, fold, y.
    """
    import pandas as pd

    p = pred_df.copy()
    m = manifest_df.copy()
    p["session"] = p["session"].astype(str)
    m["session"] = m["session"].astype(str)
    p["record"] = p["record"].astype(np.int64)
    m["record"] = m["record"].astype(np.int64)
    pkeys = list(zip(p["session"], p["record"]))
    mkeys = list(zip(m["session"], m["record"]))
    pset, mset = set(pkeys), set(mkeys)
    missing = mset - pset
    extra = pset - mset
    dup_pred = int(len(pkeys) - len(pset))
    dup_man = int(len(mkeys) - len(mset))
    # align by key
    mi = m.drop_duplicates(["session", "record"], keep="first").set_index(["session", "record"])
    pi = p.drop_duplicates(["session", "record"], keep="first").set_index(["session", "record"])
    common = sorted(pset & mset)
    out: Dict[str, Any] = {
        "n_manifest": int(len(m)), "n_predictions": int(len(p)),
        "missing": int(len(missing)), "extra": int(len(extra)),
        "duplicate_predictions": dup_pred, "duplicate_manifest": dup_man,
        "y_mismatch": None, "fold_mismatch": None,
        "probs_finite": None, "probs_sum_max_abs_dev": None,
        "pred_matches_argmax": None, "support_mismatch": None,
        "missing_examples": [f"{s}|{r}" for s, r in sorted(missing)[:5]],
        "extra_examples": [f"{s}|{r}" for s, r in sorted(extra)[:5]],
    }
    if len(common):
        idx = pd.MultiIndex.from_tuples(common)
        pm = pi.loc[idx]
        mm = mi.loc[idx]
        out["y_mismatch"] = int((pm["y"].astype(np.int64).to_numpy() != mm["y"].astype(np.int64).to_numpy()).sum())
        if "fold" in pm.columns and "fold" in mm.columns:
            out["fold_mismatch"] = int((pm["fold"].astype(str).to_numpy() != mm["fold"].astype(str).to_numpy()).sum())
        cols = ["p_" + c for c in classes]
        probs = pm[cols].to_numpy(dtype=np.float64)
        out["probs_finite"] = bool(np.isfinite(probs).all())
        if out["probs_finite"]:
            out["probs_sum_max_abs_dev"] = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
        else:
            out["probs_sum_max_abs_dev"] = None
        arg = probs.argmax(axis=1) if out["probs_finite"] else None
        if "pred" in pm.columns and arg is not None:
            out["pred_matches_argmax"] = bool((pm["pred"].astype(np.int64).to_numpy() == arg).all())
        # supports computed from aligned y
        y_pred = pm["y"].astype(np.int64).to_numpy()
        y_man = mm["y"].astype(np.int64).to_numpy()
        sup_pred = {c: int((y_pred == i).sum()) for i, c in enumerate(classes)}
        sup_man = {c: int((m["y"].astype(np.int64).to_numpy() == i).sum()) for i, c in enumerate(classes)}
        out["support_mismatch"] = bool(sup_pred != sup_man)
        out["supports"] = sup_man
    out["passed"] = bool(
        out["missing"] == 0 and out["extra"] == 0 and out["duplicate_predictions"] == 0
        and out["duplicate_manifest"] == 0 and out["y_mismatch"] == 0 and out["fold_mismatch"] == 0
        and out["probs_finite"] is True and out["probs_sum_max_abs_dev"] is not None
        and out["probs_sum_max_abs_dev"] <= prob_tol and out["pred_matches_argmax"] is True
        and out["support_mismatch"] is False
    )
    return out


__all__ = [
    "N_CLASSES", "confusion_matrix_np", "metrics_from_confusion", "metrics_from_probs",
    "metrics_from_pred", "grouped_metrics", "per_activity_metrics", "aggregate_seed_metrics",
    "support_consistency", "selection_rank", "verify_oof_predictions", "AGG_KEYS",
]
