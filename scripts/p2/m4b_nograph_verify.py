#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1_no_graph verification / independent review entry (task 119, no retraining).

Modes:
  --mode pilot     verify seed42 fold_a/fold_b: artifacts, identity, early stop,
                   actual training order, prediction keys/mask, checkpoint reload
                   replay, branch forward hooks + gradients + graph-param update,
                   baseline G1 replay; write pilot_verification.json + pilot_report.json.
  --mode baseline  reload the 6 frozen M4-B G1 checkpoints on the same inputs;
                   write m4b_nograph_g1_replay.json + replay OOF predictions.
  --mode review    full independent review: reload 6 new G1_no_graph checkpoints
                   + 6 reused G1 baseline checkpoints, replay predictions, rebuild
                   key tables from per-row predictions and compare against the saved
                   report; write technical_verification.json + independent_review.json.
                   Exit code 0 only if everything passes.

Run from project root:
  .venv/bin/python -B scripts/p2/m4b_nograph_verify.py --mode pilot --run-dir results/p2/m4b_nograph_20261231_0930
  .venv/bin/python -B scripts/p2/m4b_nograph_verify.py --mode review --run-dir results/p2/m4b_nograph_20261231_0930
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402

ARCH = na.ARCH
CLASSES = na.CLASSES
PROB_COLS = na.PROB_COLS
SEEDS = nc.SEEDS
FOLDS = nc.FOLDS
PROB_TOL = 1e-5
LOWER_BETTER = {"attack_to_normal_rate", "normal_fp_rate", "type_confusion_rate"}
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


def _select_worst_cell(cells, metric: str):
    """Independent expected worst cell for G1 - G1_no_graph.

    Written separately from the report helper: for lower-is-better metrics the
    expected worst outcome is the maximum delta; for higher-is-better metrics
    it is the minimum delta.  Sign is preserved and ties keep the first cell in
    canonical order.  The audit_120/worst.csv cross-check below pins these
    expected values independently of both report and review code paths.
    """
    if metric in LOWER_BETTER:
        best = cells[0]
        for c in cells[1:]:
            if c[4] > best[4]:
                best = c
        return best
    best = cells[0]
    for c in cells[1:]:
        if c[4] < best[4]:
            best = c
    return best


def _select_numeric_min_cell(cells):
    """Numeric-minimum delta regardless of direction (retained audit fields)."""
    best = cells[0]
    for c in cells[1:]:
        if c[4] < best[4]:
            best = c
    return best


def _same_key_expected(p1: np.ndarray, p2: np.ndarray, mask: np.ndarray, ci: int) -> Dict[str, Any]:
    """Expected counts for same-key 2x2 and the four both-wrong categories."""
    m = mask
    exp: Dict[str, Any] = {
        "support": int(m.sum()),
        "both_correct": int((m & (p1 == ci) & (p2 == ci)).sum()),
        "only_G1_correct": int((m & (p1 == ci) & (p2 != ci)).sum()),
        "only_G1_no_graph_correct": int((m & (p1 != ci) & (p2 == ci)).sum()),
        "both_wrong": int((m & (p1 != ci) & (p2 != ci)).sum()),
    }
    if ci != 0:
        both_normal = int((m & (p1 == 0) & (p2 == 0)).sum())
        g1_normal = int((m & (p1 == 0) & (p2 != 0) & (p2 != ci)).sum())
        nograph_normal = int((m & (p2 == 0) & (p1 != 0) & (p1 != ci)).sum())
        both_type = int((m & (p1 != 0) & (p2 != 0) & (p1 != ci) & (p2 != ci)).sum())
        exp.update({
            "both_wrong_both_normal": both_normal,
            "both_wrong_G1_normal_no_graph_wrong_type": g1_normal,
            "both_wrong_no_graph_normal_G1_wrong_type": nograph_normal,
            "both_wrong_both_wrong_attack_type": both_type,
            "both_wrong_anomaly_miss": both_normal,
            "only_G1_correct_other_anomaly_miss": int((m & (p1 == ci) & (p2 != ci) & (p2 == 0)).sum()),
            "only_G1_correct_other_type_confusion": int((m & (p1 == ci) & (p2 != ci) & (p2 != 0)).sum()),
            "only_G1_no_graph_correct_other_anomaly_miss": int((m & (p1 != ci) & (p2 == ci) & (p1 == 0)).sum()),
            "only_G1_no_graph_correct_other_type_confusion": int((m & (p1 != ci) & (p2 == ci) & (p1 != 0)).sum()),
        })
    else:
        for k in FOUR_BOTH_WRONG_CATEGORIES + (
                "both_wrong_anomaly_miss", "only_G1_correct_other_anomaly_miss",
                "only_G1_correct_other_type_confusion", "only_G1_no_graph_correct_other_anomaly_miss",
                "only_G1_no_graph_correct_other_type_confusion"):
            exp[k] = None
    return exp


def _decomp_row_expected(scope: str, seed, true_class: str, n_support, both, onlyg, onlyn, bothw,
                         cats: Mapping[str, int], normal_truth: int) -> Dict[str, Any]:
    cats = {k: int(cats.get(k, 0)) for k in FOUR_BOTH_WRONG_CATEGORIES}
    catsum = int(sum(cats.values()))
    return {"pair": "G1-G1_no_graph", "scope": scope, "seed": seed, "true_class": true_class,
            "n_support": n_support, "both_correct": int(both), "only_G1_correct": int(onlyg),
            "only_G1_no_graph_correct": int(onlyn), "both_wrong": int(bothw),
            "both_wrong_both_normal": cats["both_wrong_both_normal"],
            "both_wrong_G1_normal_no_graph_wrong_type": cats["both_wrong_G1_normal_no_graph_wrong_type"],
            "both_wrong_no_graph_normal_G1_wrong_type": cats["both_wrong_no_graph_normal_G1_wrong_type"],
            "both_wrong_both_wrong_attack_type": cats["both_wrong_both_wrong_attack_type"],
            "both_wrong_attack_categories_sum": catsum,
            "both_wrong_normal_truth": int(normal_truth),
            "category_sum_plus_normal_truth_equals_both_wrong": bool(catsum + int(normal_truth) == int(bothw))}


def _expected_decomposition_rows(y: np.ndarray, masks, preds) -> List[Dict[str, Any]]:
    """Recompute the error-decomposition CSV from per-row predictions."""
    attack_idx = list(range(1, 5))
    rows: List[Dict[str, Any]] = []
    for scope in ("fold_a", "fold_b", "OOF"):
        for seed in SEEDS:
            p1 = preds[("G1", seed)]; p2 = preds[(ARCH, seed)]
            per_ci = {ci: _same_key_expected(p1, p2, masks[scope] & (y == ci), ci) for ci in range(5)}
            for ci in range(5):
                cc = per_ci[ci]
                cats = {k: cc[k] for k in FOUR_BOTH_WRONG_CATEGORIES} if ci != 0 else {}
                nt = cc["both_wrong"] if ci == 0 else 0
                rows.append(_decomp_row_expected(scope, seed, CLASSES[ci], cc["support"], cc["both_correct"],
                                                 cc["only_G1_correct"], cc["only_G1_no_graph_correct"],
                                                 cc["both_wrong"], cats, nt))
            for label, idxs in (("ALL_ATTACK", attack_idx), ("ALL_CLASSES", list(range(5)))):
                ccs = [per_ci[ci] for ci in idxs]
                cats = {k: sum(per_ci[ci][k] for ci in attack_idx) for k in FOUR_BOTH_WRONG_CATEGORIES}
                normal_truth = 0 if label == "ALL_ATTACK" else per_ci[0]["both_wrong"]
                rows.append(_decomp_row_expected(
                    scope, seed, label, sum(c["support"] for c in ccs),
                    sum(c["both_correct"] for c in ccs), sum(c["only_G1_correct"] for c in ccs),
                    sum(c["only_G1_no_graph_correct"] for c in ccs), sum(c["both_wrong"] for c in ccs),
                    cats, normal_truth))
        for label in [CLASSES[ci] for ci in range(5)] + ["ALL_ATTACK", "ALL_CLASSES"]:
            sub = [r for r in rows if r["scope"] == scope and r["true_class"] == label and r["seed"] != "mean"]
            row: Dict[str, Any] = {"pair": "G1-G1_no_graph", "scope": scope, "seed": "mean", "true_class": label}
            for k in ("n_support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong",
                      "both_wrong_both_normal", "both_wrong_G1_normal_no_graph_wrong_type",
                      "both_wrong_no_graph_normal_G1_wrong_type", "both_wrong_both_wrong_attack_type",
                      "both_wrong_attack_categories_sum", "both_wrong_normal_truth"):
                vals = [float(r[k]) for r in sub]
                row[k] = float(np.mean(vals)) if vals else None
            row["category_sum_plus_normal_truth_equals_both_wrong"] = bool(
                all(r["category_sum_plus_normal_truth_equals_both_wrong"] for r in sub))
            rows.append(row)
    return rows


def _isna(x) -> bool:
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    try:
        r = pd.isna(x)
        return bool(r) if isinstance(r, (bool, np.bool_)) else False
    except Exception:
        return False


def _mean_na(vals) -> Any:
    v = [float(x) for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def close(a, b, tol: float = 1e-9) -> bool:
    if _isna(a) or _isna(b):
        return _isna(a) and _isna(b)
    if isinstance(a, bool) or isinstance(b, bool):
        try:
            return bool(a) == bool(b)
        except Exception:
            return False
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb)
    return abs(fa - fb) <= tol


def _finite_walk(o, path="") -> List[str]:
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            out += _finite_walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            out += _finite_walk(v, f"{path}[{i}]")
    elif isinstance(o, float) and not math.isfinite(o):
        out.append(path)
    return out


def task_paths(run_dir: Path, fold: str, seed: int) -> Dict[str, Path]:
    arch = run_dir / "arch"
    return {
        "result": arch / "results" / ARCH / f"{fold}_seed_{seed}.json",
        "log": arch / "logs" / ARCH / f"{fold}_seed_{seed}.jsonl",
        "pred": arch / "predictions" / "per_run" / ARCH / f"{fold}_seed_{seed}.parquet",
        "ckpt": arch / "checkpoints" / ARCH / f"{fold}_seed_{seed}.pt",
        "order": arch / "order_traces" / ARCH / f"{fold}_seed_{seed}.json",
        "identity": arch / "identity" / ARCH / f"{fold}_seed_{seed}.json",
        "audit": arch / "audits" / ARCH / f"{fold}_seed_{seed}.json",
    }


def _reload_model(ckpt: Path, seed: int) -> torch.nn.Module:
    model = na.build_model(seed=int(seed))
    na.verify_model_identity(model)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if list(state.keys()) != na.expected_state_keys():
        raise na.IdentityMismatch(f"{ckpt.name}: state keys mismatch")
    model.load_state_dict(state, strict=True)
    na.verify_model_identity(model)
    return model


def verify_task(fold: str, seed: int, run_dir: Path, views_fit, views_val, cfg: Mapping[str, Any],
                man: pd.DataFrame, protocol_sha: str, run_id: str,
                require_official: bool = False) -> Dict[str, Any]:
    """Full per-task verification incl. checkpoint reload, replay, branch/update."""
    out: Dict[str, Any] = {"architecture": ARCH, "fold": fold, "seed": int(seed), "checks": {}}

    def rec(name: str, ok: bool, **detail) -> None:
        out["checks"][name] = {"passed": bool(ok), **detail}
        if not ok:
            out.setdefault("failed", []).append(name)

    paths = task_paths(run_dir, fold, seed)
    for k, p in paths.items():
        rec(f"exists_{k}", p.exists(), path=str(p.relative_to(run_dir)) if p.exists() else str(p))
    if out.get("failed"):
        out["passed"] = False
        out["first_diff"] = out["failed"][0]
        return out
    r = json.loads(paths["result"].read_text(encoding="utf-8"))
    tr = json.loads(paths["order"].read_text(encoding="utf-8"))
    ident = json.loads(paths["identity"].read_text(encoding="utf-8"))
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    input_digest = na.input_digest(views_fit, views_val)
    cfgd = r.get("config", {})
    # ---- model / task identity
    rec("result_identity", r.get("candidate") == ARCH and cfgd.get("architecture") == ARCH
        and r.get("architecture") == ARCH and r.get("graph_branch") is False
        and r.get("architecture_class") == na.ARCH_CLASS and r.get("fold") == fold
        and int(r.get("seed", -1)) == int(seed) and r.get("training_order") == "fixed"
        and r.get("loss") == "ce" and r.get("selector") == "pooled" and int(r.get("flow_dim", -1)) == 99,
        candidate=r.get("candidate"), config_architecture=cfgd.get("architecture"), architecture=r.get("architecture"),
        graph_branch=r.get("graph_branch"), best_epoch=r.get("best_epoch"))
    rec("task_identity", (r.get("task_identity") or {}).get("dataset") == "public_5class"
        and list((r.get("task_identity") or {}).get("class_names", [])) == CLASSES
        and int((r.get("task_identity") or {}).get("flow_dim", -1)) == 99)
    rec("param_counts", int(r.get("n_params", -1)) == na.REGISTERED_PARAMS
        and (r.get("parameters") or {}).get("participating") == na.PARTICIPATING_PARAMS
        and (r.get("parameters") or {}).get("unused_graph_branch") == na.GRAPH_PARAMS,
        registered=r.get("n_params"), expected_registered=na.REGISTERED_PARAMS,
        participating=(r.get("parameters") or {}).get("participating"),
        graph_unused=(r.get("parameters") or {}).get("unused_graph_branch"))
    tkey = na.task_key(fold, int(seed), protocol_sha, run_id)
    rec("task_key", r.get("task_key") == tkey and r.get("protocol_sha256") == protocol_sha
        and r.get("run_id") == run_id, task_key=r.get("task_key"), expected=tkey,
        protocol_sha256=r.get("protocol_sha256"), run_id=r.get("run_id"))
    rec("input_digest", r.get("input_digest") == input_digest, expected=input_digest, actual=r.get("input_digest"))
    # ---- hashes / identity binding
    rec("pred_hash_matches_result", r.get("predictions_sha256") == nc.sha(paths["pred"]))
    rec("log_hash_matches_result", r.get("log_sha256") == nc.sha(paths["log"]))
    rec("ckpt_hash_matches_result", (r.get("checkpoint") or {}).get("sha256") == nc.sha(paths["ckpt"]))
    rec("identity_hash_matches_result", (r.get("identity") or {}).get("sha256") == nc.sha(paths["identity"]))
    rec("audit_hash_matches_result", (r.get("audit") or {}).get("sha256") == nc.sha(paths["audit"]))
    try:
        na.verify_identity(ident, fold=fold, seed=int(seed), protocol_sha256=protocol_sha,
                           weight_sha256=nc.sha(paths["ckpt"]), run_id=run_id, input_digest_value=input_digest)
        identity_ok = True
        identity_err = None
    except na.IdentityMismatch as exc:
        identity_ok = False
        identity_err = str(exc)
    rec("identity_binding", identity_ok, error=identity_err,
        note="architecture/switch/fold/seed/protocol/input/weight hash/task key bound; G1 weights/file refused")
    rec("identity_graph_branch_false", ident.get("graph_branch") is False and ident.get("architecture") == ARCH)
    rec("audit_identity", audit.get("architecture") == ARCH and audit.get("graph_branch") is False
        and audit.get("task_key") == tkey and audit.get("protocol_sha256") == protocol_sha
        and audit.get("input_digest") == input_digest and (audit.get("identity") or {}).get("architecture") == ARCH
        and (audit.get("identity") or {}).get("graph_branch") is False)
    # ---- logs / early stopping / epoch schema
    logs = [json.loads(x) for x in paths["log"].read_text(encoding="utf-8").splitlines() if x.strip()]
    nonfinite = _finite_walk(logs)
    rec("log_finite", len(nonfinite) == 0, nonfinite_examples=nonfinite[:5], n_entries=len(logs))
    rec("log_entries", len(logs) == int(r.get("epochs_run", -1)), n_logs=len(logs), epochs_run=r.get("epochs_run"))
    max_epochs = int(r.get("max_epochs", -1)); patience = int(r.get("patience", -1))
    if require_official:
        rec("official_budget", max_epochs == 61 and patience == 6, max_epochs=max_epochs, patience=patience)
    best = -float("inf"); best_epoch = 0; bad = 0; sim_epochs = 0; sim_stop = "max_epochs"
    for rec_i in logs:
        sel = float(rec_i["selector_value"]); e = int(rec_i["epoch"])
        if sel > best + 1e-5:
            best, best_epoch, bad = sel, e, 0
        else:
            bad += 1
        sim_epochs = e
        if bad >= patience:
            sim_stop = "early_stop"
            break
    rec("best_epoch_recomputable", best_epoch == int(r.get("best_epoch", -1))
        and abs(best - float(r.get("best_selector_value", -1e9))) <= 1e-12,
        recomputed_best_epoch=best_epoch, result_best_epoch=r.get("best_epoch"),
        recomputed_best_value=best, result_best_value=r.get("best_selector_value"))
    rec("early_stop_recomputable", sim_epochs == int(r.get("epochs_run", -1)) and sim_stop == r.get("stop_reason"),
        recomputed_epochs=sim_epochs, result_epochs=r.get("epochs_run"), recomputed_stop=sim_stop,
        result_stop=r.get("stop_reason"), improvement="strictly > 1e-5", patience=patience, max_epochs=max_epochs,
        earliest_best=True)
    exp_support = {str(k): int(v) for k, v in cfg["expected"]["fold_supports"][fold].items()}
    bad_epochs = []
    for rec_i in logs:
        v = rec_i.get("val", {}).get("pooled", {})
        ok = all(k in v for k in ("support", "pred_counts", "per_class_recall", "macro_f1_fixed5", "pred_share"))
        if ok and {str(k): int(x) for k, x in v["support"].items()} != exp_support:
            ok = False
        if ok:
            pc = v.get("pred_counts", {})
            if int(sum(pc.values())) != int(sum(v.get("support", {}).values())):
                ok = False
            if abs(sum(v.get("pred_share", {}).values()) - 1.0) > 1e-9:
                ok = False
        for key in ("selector_value", "train_loss_sup_weighted", "best_so_far"):
            if key not in rec_i or not math.isfinite(float(rec_i[key])):
                ok = False
        if not ok:
            bad_epochs.append(int(rec_i.get("epoch", -1)))
    rec("epoch_log_schema_support_distribution", len(bad_epochs) == 0, bad_epochs=bad_epochs[:5],
        supports=exp_support, epochs=len(logs))
    # ---- actual training order
    sorted_views = sorted(list(views_fit), key=lambda v: int(v.get("target_order", 0)))
    expected_orders = [int(v.get("target_order", 0)) for v in sorted_views]
    n = len(sorted_views)
    order_ok = int(tr.get("epochs_run", -1)) == len(logs) and int(tr.get("n_train", -1)) == n \
        and tr.get("training_order") == "fixed" and tr.get("task_key") == tkey and tr.get("input_digest") == input_digest
    order_detail = []
    for e in range(1, len(logs) + 1):
        ep = tr["epochs"][e - 1] if e - 1 < len(tr.get("epochs", [])) else None
        if ep is None:
            order_ok = False; order_detail.append({"epoch": e, "missing": True}); continue
        same = (ep.get("actual_target_order") == expected_orders
                and int(ep.get("actual_unique_keys", -1)) == n
                and bool(ep.get("actual_set_equals_canonical")) and bool(ep.get("order_matches_plan"))
                and ep.get("plan_digest") == ep.get("actual_digest"))
        order_ok = order_ok and same
        if not same:
            order_detail.append({"epoch": e, "matches": False, "actual_first3": ep.get("actual_first5", [])[:3]})
    rec("training_order_fixed_plan", bool(order_ok and tr.get("all_epochs_match")), n_train=n, epochs=len(logs),
        first_epoch_target_orders=expected_orders[:5],
        actual_first_epoch=(tr["epochs"][0]["actual_target_order"][:5] if tr.get("epochs") else None),
        failures=order_detail[:3], formula="np.arange(n_train) over target_order-sorted views")
    # ---- predictions: required fields + per-key window/label/activity/batch/mask
    pred = pd.read_parquet(paths["pred"])
    rec("pred_columns_explicit", list(pred.columns) == na.TASK_REQUIRED_FIELDS, columns=list(pred.columns))
    actual_val = ma.export_actual_batches(views_val, fold, "val")
    pv = na.verify_prediction_table(paths["pred"], man, fold, int(seed))
    rec("pred_keys_window_label_activity_batch", pv["passed"], detail={k: pv[k] for k in pv if k != "columns"})
    n_val_total = int(sum(int(v["x_dict"]["flow"].shape[0]) for v in views_val))
    n_val_sup = int(sum(int(v["supervised"].sum()) for v in views_val))
    ps = r.get("prediction_schema", {})
    rec("pred_mask_supervised_only", len(pred) == n_val_sup and len(pred) == int(ps.get("actual_supervised_n", -1))
        and int(ps.get("actual_supervised_missing", -1)) == 0 and int(ps.get("actual_supervised_extra", -1)) == 0
        and int(ps.get("n_context_flows_excluded_from_loss", -1)) == n_val_total - n_val_sup
        and bool(ps.get("mask_supervised_all_rows")),
        n_pred=len(pred), n_supervised=n_val_sup, n_context=n_val_total - n_val_sup,
        n_window_flows=n_val_total, note="context flow nodes forwarded with legal graph input but excluded from loss and predictions")
    probs = pred[PROB_COLS].to_numpy(dtype=np.float64)
    sum_dev = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    rec("probs_finite_sum", bool(np.isfinite(probs).all()) and sum_dev <= PROB_TOL,
        max_abs_sum_dev=sum_dev, finite=bool(np.isfinite(probs).all()))
    rec("pred_argmax", bool((probs.argmax(axis=1).astype(int) == pred["pred"].to_numpy(dtype=int)).all()))
    sup = {CLASSES[int(k)]: int(v) for k, v in pred["y"].value_counts().sort_index().items()}
    rec("support_exact", sup == exp_support, supports=sup)
    # ---- reload exact architecture checkpoint + independent validation replay
    rep, info = na.load_and_replay(paths["ckpt"], paths["identity"], views_val, fold=fold, seed=int(seed),
                                   protocol_sha256=protocol_sha, run_id=run_id, input_digest_value=input_digest,
                                   require_identity=True)
    keys = [tuple(k) for k in rep["keys"]]
    rp = pd.DataFrame({"session": [str(k[0]) for k in keys], "record": [int(k[1]) for k in keys], "y_r": rep["y"]})
    rp_cols = [c + "_r" for c in PROB_COLS]
    for i, c in enumerate(PROB_COLS):
        rp[c + "_r"] = rep["probs"][:, i]
    rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
    j = pred.merge(rp, on=["session", "record"], validate="one_to_one")
    max_diff = float(np.max(np.abs(j[PROB_COLS].to_numpy(dtype=np.float64)
                                  - j[rp_cols].to_numpy(dtype=np.float64)))) if len(j) == len(pred) else float("nan")
    flips = int((j["pred"].to_numpy() != j["pred_r"].to_numpy()).sum()) if len(j) == len(pred) else -1
    replay_sum_dev = float(np.max(np.abs(rep["probs"].sum(axis=1) - 1.0)))
    rec("weight_reload_replay", len(j) == len(pred) and max_diff <= PROB_TOL and flips == 0
        and bool(np.isfinite(rep["probs"]).all()) and replay_sum_dev <= PROB_TOL,
        n_replayed=len(j), max_abs_prob_diff=max_diff, class_flips=flips, tolerance=PROB_TOL,
        replay_probs_finite=bool(np.isfinite(rep["probs"]).all()), replay_max_prob_sum_dev=replay_sum_dev,
        model_class=info["model"]["class"], n_params=info["model"]["n_params_registered"],
        n_state_tensors=info["model"]["n_state_tensors"], architecture=info["model"]["architecture"],
        graph_branch=info["model"]["graph_branch"],
        note="fresh G1Model built with architecture G1_no_graph + identity-bound weights; full validation replay")
    rec("replay_y", bool((j["y"].to_numpy() == j["y_r"].to_numpy()).all()) if len(j) == len(pred) else False)
    # ---- training-time branch/update hooks audit
    n_fit_items = int(sum(1 for v in views_fit if int(v["supervised"].sum()) > 0))
    n_val_items = int(sum(1 for v in views_val if int(v["supervised"].sum()) > 0))
    epochs = int(r["epochs_run"])
    expected_counts = {"model_forward": {"train": epochs * n_fit_items, "val": (epochs + 1) * n_val_items},
                       "flow_encoder": {"train": epochs * n_fit_items, "val": (epochs + 1) * n_val_items},
                       "norm": {"train": epochs * n_fit_items, "val": (epochs + 1) * n_val_items},
                       "classifier": {"train": epochs * n_fit_items, "val": (epochs + 1) * n_val_items},
                       "GATConv": {"train": 0, "val": 0}, "graph_encoder_conv": {"train": 0, "val": 0},
                       "graph_proj": {"train": 0, "val": 0}}
    rec("forward_hooks_graph_zero_train_val", audit.get("hook_counts_actual") == expected_counts
        and audit.get("hook_counts_match") is True and audit.get("graph_calls_zero") is True,
        actual=audit.get("hook_counts_actual"), expected=expected_counts,
        note="forward hooks on the actual trained model; 8 GATConv + 2 graph conv wrappers + graph_proj == 0 calls in train and val")
    fs = audit.get("first_real_training_batch_update") or {}
    rec("first_real_batch_grad_update", audit.get("first_real_training_batch_ok") is True
        and fs.get("flow_grads_all_present_nonzero_finite") is True
        and fs.get("graph_grads_all_none_or_zero") is True
        and fs.get("n_params_with_nonzero_grad") == na.PARTICIPATING_PARAMS
        and fs.get("registered_params") == na.REGISTERED_PARAMS
        and fs.get("graph_params_unchanged_after_adam_incl_weight_decay") is True
        and fs.get("flow_params_any_changed") is True
        and fs.get("lr") == 0.005 and fs.get("weight_decay") == 1e-4,
        registered_params=fs.get("registered_params"), participating_params=fs.get("n_params_with_nonzero_grad"),
        graph_unused_params=na.GRAPH_PARAMS, graph_params_bitwise_unchanged=fs.get("graph_params_unchanged_after_adam_incl_weight_decay"),
        lr=fs.get("lr"), weight_decay=fs.get("weight_decay"),
        note="graph-branch params constructed (87,680) but unused; Adam update incl. weight decay left them bitwise unchanged")
    # ---- independent reload: forward hooks in train+eval, manual pure-flow logits, graph-input invariance, backward
    model = _reload_model(paths["ckpt"], int(seed))
    fwd = na.forward_checks(model, views_val[0])
    rec("independent_forward_checks", fwd["passed"] and fwd["graph_branch_calls_zero"],
        hook_counts=fwd["hook_counts"], max_abs_diff_vs_manual_pure_flow_logits=fwd["max_abs_diff_vs_manual_pure_flow_logits"],
        debug_graph_proj_max_abs=fwd["debug_graph_proj_max_abs"], debug_h_graph_max_abs=fwd["debug_h_graph_max_abs"],
        changed_legal_graph_output_max_abs_diff=fwd["changed_legal_graph_output_max_abs_diff"],
        changed_legal_graph_valid=fwd["changed_legal_graph_valid"], changed_graph_info=fwd["changed_graph_info"],
        note="eval forward; manual logits = classifier(LayerNorm(ELU(Linear(x_flow)))); host features +1.25 and flow[0] host edges legally removed; outputs unchanged (0.0)")
    model.train()
    counter = na.ForwardCallCounter(model)
    with torch.no_grad():
        _ = model(views_val[0]["x_dict"], views_val[0]["edge_index_dict"])
    tcounts = na.graph_call_counts(counter)
    counter.detach()
    train_probe_ok = bool(tcounts["GATConv"]["train"] == 0 and tcounts["graph_encoder_conv"]["train"] == 0
                          and tcounts["graph_proj"]["train"] == 0 and tcounts["flow_encoder"]["train"] == 1
                          and tcounts["model_forward"]["train"] == 1
                          and tcounts["GATConv"]["val"] == 0 and tcounts["graph_proj"]["val"] == 0)
    rec("independent_train_mode_forward_probe", train_probe_ok, hook_counts=tcounts,
        note="train-mode forward on reloaded weights: flow path called once, 8 GATConv + graph_proj called 0 times")
    first_fit = mmodel._prepare_items(views_fit, "gat")[0]
    bwd = na.backward_probe(model, first_fit, step=True)
    rec("independent_backward_graph_untouched", bwd["passed"]
        and bwd["gradient"]["n_params_with_nonzero_grad"] == na.PARTICIPATING_PARAMS
        and bwd["update"]["graph_params_bitwise_unchanged"] is True
        and bwd["update"]["flow_params_any_changed"] is True,
        loss=bwd["loss"], n_params_registered=bwd["gradient"]["n_params_registered"],
        n_params_with_nonzero_grad=bwd["gradient"]["n_params_with_nonzero_grad"],
        flow_grads=bwd["gradient"]["flow_branch_grads"],
        graph_grads_all_none_or_zero=bwd["gradient"]["graph_grads_all_none_or_zero"],
        graph_params_unchanged=bwd["update"]["graph_params_bitwise_unchanged"],
        flow_params_any_changed=bwd["update"]["flow_params_any_changed"],
        note="reloaded checkpoint, first actual fit batch, one Adam step (lr 0.005, wd 1e-4) on a fresh optimizer")
    out["passed"] = not out.get("failed")
    out["first_diff"] = (out.get("failed") or [None])[0]
    out["summary"] = {"architecture": ARCH, "fold": fold, "seed": int(seed),
                      "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                      "stop_reason": r.get("stop_reason"), "n": int(len(pred)),
                      "max_abs_prob_diff": max_diff, "class_flips": flips,
                      "max_prob_sum_dev": sum_dev, "n_params_registered": r.get("n_params"),
                      "n_params_participating": na.PARTICIPATING_PARAMS,
                      "n_params_graph_unused": na.GRAPH_PARAMS,
                      "elapsed_wall_s": r.get("elapsed_wall_s"), "train_seconds": r.get("train_seconds"),
                      "total_seconds": r.get("total_seconds"), "peak_rss_mb": r.get("peak_rss_mb"),
                      "inference_seconds_per_1000_flows": r.get("inference_seconds_per_1000_flows"),
                      "checkpoint": nc.rel_to_root(paths["ckpt"]),
                      "checkpoint_sha256": nc.sha(paths["ckpt"]),
                      "n_val_supervised": int(len(pred)), "n_context_flows_excluded": n_val_total - n_val_sup,
                      "graph_hook_calls_train": 0, "graph_hook_calls_val": 0,
                      "first_real_batch_graph_params_unchanged": True}
    out["identity"] = ident
    out["audit_summary"] = {"hook_counts_actual": audit.get("hook_counts_actual"),
                            "first_real_training_batch_update": fs}
    return out


def _summary_row(t: Mapping[str, Any]) -> Dict[str, Any]:
    s = t.get("summary", {})
    return {"architecture": t["architecture"], "fold": t["fold"], "seed": t["seed"], "passed": t.get("passed"),
            "failed": t.get("failed"), "best_epoch": s.get("best_epoch"), "epochs_run": s.get("epochs_run"),
            "n": s.get("n"), "max_abs_prob_diff": s.get("max_abs_prob_diff"), "class_flips": s.get("class_flips"),
            "train_seconds": s.get("train_seconds"), "elapsed_wall_s": s.get("elapsed_wall_s")}


def verify_pilot(data, cfg, views, run_dir: Path, protocol_sha: str, run_id: str, test_mode: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    tasks = []
    for fold in FOLDS:
        try:
            tasks.append(verify_task(fold, 42, run_dir, views[fold][0], views[fold][1], cfg, man,
                                     protocol_sha, run_id, require_official=(not test_mode)))
        except Exception as exc:  # noqa: BLE001
            import traceback
            tasks.append({"architecture": ARCH, "fold": fold, "seed": 42, "passed": False,
                          "failed": ["verify_exception"], "error": f"{type(exc).__name__}: {exc}",
                          "traceback_tail": traceback.format_exc().splitlines()[-8:]})
    base_path = run_dir / "m4b_nograph_g1_replay.json"
    if not test_mode:
        base = nc.replay_g1_baseline(data, cfg, views, run_dir)
    elif base_path.exists():
        base = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        base = {"all_passed": None, "n_checkpoints": 0, "total_rows": 0, "total_flips": 0, "max_abs_prob_diff": None,
                "tasks": [], "oof": [], "per_seed_f1": {}, "note": "test mode: baseline replay not run"}
    base_ok = bool(base.get("all_passed")) if not test_mode else (base.get("all_passed") is not False)
    all_ok = all(t.get("passed") for t in tasks) and base_ok
    # report with weight/dependency/protocol hashes (gate reads this)
    weight_hashes = {}
    task_recs = []
    for t in tasks:
        fold = t["fold"]
        p = task_paths(run_dir, fold, 42)
        ck = p["ckpt"]
        weight_hashes[f"{fold}|42"] = nc.sha(ck) if ck.exists() else None
        task_recs.append({**_summary_row(t),
                          "result_sha256": nc.sha(p["result"]) if p["result"].exists() else None,
                          "log_sha256": nc.sha(p["log"]) if p["log"].exists() else None,
                          "predictions_sha256": nc.sha(p["pred"]) if p["pred"].exists() else None,
                          "checkpoint_sha256": nc.sha(ck) if ck.exists() else None,
                          "identity_sha256": nc.sha(p["identity"]) if p["identity"].exists() else None,
                          "audit_sha256": nc.sha(p["audit"]) if p["audit"].exists() else None})
    deps = nc.dependency_hashes(cfg)
    pilot_report = {
        "generated_at": nc.now_iso(), "run_id": run_id, "protocol_sha256": protocol_sha,
        "config_snapshot_sha256": nc.sha(run_dir / "config_snapshot.yaml"),
        "test_mode": bool(test_mode), "scope": "first batch seed 42 x fold_a/fold_b (2 new runs)",
        "tasks": task_recs, "weight_hashes": weight_hashes, "dependencies": deps,
        "input_digests": {f: na.input_digest(views[f][0], views[f][1]) for f in FOLDS},
        "train_snapshot_manifest_sha256": nc.sha(run_dir / "snapshot_manifest_train.json") if (run_dir / "snapshot_manifest_train.json").exists() else None,
        "g1_replay": {"all_passed": base.get("all_passed"), "n_checkpoints": base.get("n_checkpoints"),
                      "total_rows": base.get("total_rows"), "total_flips": base.get("total_flips"),
                      "max_abs_prob_diff": base.get("max_abs_prob_diff"), "per_seed_f1": base.get("per_seed_f1"),
                      "tasks": [{"fold": x["fold"], "seed": x["seed"], "checkpoint": x["checkpoint"],
                                 "checkpoint_sha256": x["checkpoint_sha256"], "passed": x["passed"],
                                 "flips": x["flips"], "max_abs_prob_diff": x["max_abs_prob_diff"]}
                                for x in base.get("tasks", [])]},
        "pilot_timing": {"sum_task_elapsed_wall_s": float(sum((t.get("summary", {}).get("elapsed_wall_s") or 0.0) for t in tasks)),
                         "sum_train_seconds": float(sum((t.get("summary", {}).get("train_seconds") or 0.0) for t in tasks)),
                         "task_elapsed_wall_s": {f"{t['fold']}|{t['seed']}": t.get("summary", {}).get("elapsed_wall_s") for t in tasks},
                         "remaining_4_estimate": {"method": "4 remaining tasks (2027/3407 x fold_a/fold_b) scaled from 2 pilot tasks; training and whole-task wall time recorded separately",
                                                  "using_pilot_task_wall_mean_s": float(2 * np.mean([t.get("summary", {}).get("elapsed_wall_s") or 0.0 for t in tasks])) if tasks else None,
                                                  "using_pilot_task_wall_range_s": [float(2 * min([t.get("summary", {}).get("elapsed_wall_s") or 0.0 for t in tasks], default=0.0)),
                                                                                    float(2 * max([t.get("summary", {}).get("elapsed_wall_s") or 0.0 for t in tasks], default=0.0))],
                                                  "using_pilot_train_seconds_mean_s": float(2 * np.mean([t.get("summary", {}).get("train_seconds") or 0.0 for t in tasks])) if tasks else None}},
        "replay_counts": {"new_pilot_verified_unique_checkpoints": int(len({(r["checkpoint_sha256"]) for r in task_recs if r.get("passed") and r.get("checkpoint_sha256")})),
                          "baseline_reused_unique_checkpoints": int(len({(x.get("checkpoint"), x.get("checkpoint_sha256")) for x in base.get("tasks", []) if x.get("passed")})),
                          "derivation": "unique verified checkpoints from passed task records; not hardcoded"},
    }
    nc.write_json(run_dir / "pilot_report.json", pilot_report)
    elapsed = [t.get("summary", {}).get("elapsed_wall_s") or 0.0 for t in tasks]
    train_s = [t.get("summary", {}).get("train_seconds") or 0.0 for t in tasks]
    env_path = run_dir / "env.json"
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
    ver = {
        "generated_at": nc.now_iso(), "run_id": run_id, "protocol_sha256": protocol_sha,
        "config_snapshot_sha256": pilot_report["config_snapshot_sha256"],
        "run_dir": str(run_dir), "scope": "pilot 2: G1_no_graph x seed 42 x fold_a/fold_b", "test_mode": bool(test_mode),
        "exit_code": 0 if all_ok else 1, "all_passed": bool(all_ok),
        "tasks": tasks, "task_summaries": [_summary_row(t) for t in tasks],
        "checks": {
            "finite_values_in_logs": all(not t.get("failed") or "log_finite" not in t.get("failed", []) for t in tasks),
            "prob_sums_within_tolerance": all(t.get("passed") for t in tasks),
            "best_epoch_recomputable_from_log": all(t.get("passed") for t in tasks),
            "early_stop_recomputable_from_log": all(t.get("passed") for t in tasks),
            "reload_predictions_per_key_within_tolerance": all(t.get("passed") for t in tasks),
            "actual_fixed_order_matches_plan": all(t.get("passed") for t in tasks),
            "architecture_class_params_keys_verified": all(t.get("passed") for t in tasks),
            "prediction_fields_explicit_and_key_checked": all(t.get("passed") for t in tasks),
            "graph_branch_calls_zero_train_val": all(t.get("passed") for t in tasks),
            "first_real_batch_graph_params_unchanged": all(t.get("passed") for t in tasks),
            "g1_baseline_replay_passed": base_ok,
        },
        "baseline_replay": {k: base.get(k) for k in ("all_passed", "n_checkpoints", "total_rows", "total_flips",
                                                    "max_abs_prob_diff", "per_seed_f1", "rows_match_expected")},
        "timing": {"pilot_n_tasks": len(tasks), "task_elapsed_wall_s": {f"{t['fold']}|{t['seed']}": t.get("summary", {}).get("elapsed_wall_s") for t in tasks},
                   "sum_task_elapsed_wall_s": float(sum(elapsed)), "mean_task_elapsed_wall_s": float(np.mean(elapsed)) if elapsed else None,
                   "min_task_elapsed_wall_s": float(min(elapsed)) if elapsed else None,
                   "max_task_elapsed_wall_s": float(max(elapsed)) if elapsed else None,
                   "train_seconds": train_s, "peak_rss_mb_max": float(max([t.get("summary", {}).get("peak_rss_mb") or 0.0 for t in tasks], default=0.0)),
                   "remaining_4_estimate": pilot_report["pilot_timing"]["remaining_4_estimate"]},
        "hardware": {"platform": env.get("platform"), "cpu_model": env.get("cpu_model"), "cpu_count": env.get("cpu_count"),
                     "torch_threads": 4, "device": "cpu", "torch_version": env.get("torch_version"), "python": env.get("python")},
        "failures": [{"fold": t["fold"], "seed": t["seed"], "failed": t.get("failed"), "first_diff": t.get("first_diff")} for t in tasks if not t.get("passed")],
        "note": "Pilot technical gate only; scores are not used to decide whether to run remaining 4.",
    }
    nc.write_json(run_dir / "pilot_verification.json", ver)
    md = ["# G1_no_graph pilot verification (seed 42, 2 tasks)", "",
          f"- generated: {ver['generated_at']}", f"- exit_code: {ver['exit_code']}", f"- all_passed: {ver['all_passed']}", "",
          "| fold | best epoch | epochs | max prob diff | flips | hooks graph=0 | first-step graph unchanged | passed |",
          "|---|---:|---:|---:|---:|---|---|---|"]
    for t in tasks:
        s = t.get("summary", {})
        md.append(f"| {t['fold']} | {s.get('best_epoch')} | {s.get('epochs_run')} | {s.get('max_abs_prob_diff')} | {s.get('class_flips')} | {t.get('checks', {}).get('forward_hooks_graph_zero_train_val', {}).get('passed')} | {t.get('checks', {}).get('first_real_batch_grad_update', {}).get('passed')} | {t.get('passed')} |")
    md += ["", f"- baseline G1 replay: n={base.get('n_checkpoints')} rows={base.get('total_rows')} flips={base.get('total_flips')} max_diff={base.get('max_abs_prob_diff')} passed={base.get('all_passed')}", ""]
    if ver["failures"]:
        md += ["## Failures (first)", "", "```json", json.dumps(ver["failures"][0], ensure_ascii=False, indent=2)[:3000], "```", ""]
    (run_dir / "pilot_verification.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return ver


# ---------------------------------------------------------------------------
# Independent review: reload all 12 checkpoints + recompute tables
# ---------------------------------------------------------------------------
class Compare:
    def __init__(self, name: str):
        self.name = name
        self.compared = 0
        self.mismatches: List[Dict[str, Any]] = []
        self.max_abs_error = 0.0

    def check(self, key: Dict[str, Any], field: str, saved: Any, exp: Any, tol: float = 1e-9) -> None:
        self.compared += 1
        ok = close(saved, exp, tol)
        if not ok:
            if len(self.mismatches) < 20:
                self.mismatches.append({"key": key, "field": field, "saved": None if _isna(saved) else saved,
                                        "recomputed": None if _isna(exp) else exp})
        try:
            if not _isna(saved) and not _isna(exp) and not isinstance(saved, (bool, str)) and not isinstance(exp, (bool, str)):
                self.max_abs_error = max(self.max_abs_error, abs(float(saved) - float(exp)))
        except (TypeError, ValueError):
            pass

    def result(self) -> Dict[str, Any]:
        return {"compared": self.compared, "mismatches": self.mismatches, "n_mismatches": len(self.mismatches),
                "max_abs_error": self.max_abs_error, "all_match": len(self.mismatches) == 0}


def _manifest_state(man: pd.DataFrame):
    y = man["y"].to_numpy(dtype=np.int64)
    fold = man["fold"].astype(str).to_numpy()
    act = man["activity"].astype(str).to_numpy()
    masks = {"fold_a": fold == "fold_a", "fold_b": fold == "fold_b", "OOF": np.ones(len(man), dtype=bool)}
    ftp = (fold == "fold_a") & (act == "FTP-Patator")
    ssh = (fold == "fold_b") & (act == "SSH-Patator")
    return y, fold, act, masks, ftp, ssh


def _group_vec(man: pd.DataFrame):
    g = pd.read_parquet(ROOT / "results/p2/m4_preflight_20261230_1608/scoring/group_assign.parquet")
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)
    b = man[["session", "record"]].copy()
    b["session"] = b.session.astype(str); b["record"] = b.record.astype(int)
    ga = b.merge(g[["session", "record", "group_id", "group_size"]], on=["session", "record"], how="left", validate="1:1")
    if ga["group_id"].isna().any():
        raise RuntimeError("group_assign missing keys in review")
    return ga["group_id"].to_numpy(), 1.0 / ga["group_size"].to_numpy(dtype=float), int(ga["group_id"].nunique())


def _gstats(y, p, mask, gid, w):
    yy = y[mask]; pp = p[mask]; ww = w[mask]
    m = np.bincount(yy * 5 + pp, weights=ww, minlength=25).reshape(5, 5)
    rs = m.sum(1); cs = m.sum(0); dg = m.diagonal()
    f1 = np.divide(2 * dg, np.maximum(rs + cs, 1e-300), out=np.zeros(5), where=(rs + cs) > 0)
    atk_w = float(rs[1:].sum()); atk_miss = float(m[1:, 0].sum())
    return {"macro": float(f1.mean()), "acc": float(dg.sum() / ww.sum()),
            "anomaly": float((atk_w - atk_miss) / atk_w) if atk_w > 0 else None,
            "dos": float(dg[2] / rs[2]) if rs[2] > 0 else None,
            "bf": float(dg[3] / rs[3]) if rs[3] > 0 else None,
            "n_groups": int(len(set(gid[mask]))), "n_rows": int(mask.sum())}


def _an(y, p):
    return nc.anomaly_stats(y, p)


def review_tables(run_dir: Path, man: pd.DataFrame, preds: Dict[Tuple[str, int], np.ndarray]) -> Dict[str, Any]:
    y, fold, act, masks, ftp, ssh = _manifest_state(man)
    gid, w, n_groups_total = _group_vec(man)
    st = {(a, s, sc): nc.stats(y[m], preds[(a, s)][m]) for a in ("G1", ARCH, "G0") for s in SEEDS for sc, m in masks.items()}
    an = {(a, s, sc): nc.anomaly_stats(y[m], preds[(a, s)][m]) for a in ("G1", ARCH, "G0") for s in SEEDS for sc, m in masks.items()}
    gst = {(a, s, sc): _gstats(y, preds[(a, s)], m, gid, w) for a in ("G1", ARCH, "G0") for s in SEEDS for sc, m in masks.items()}
    C = {k: Compare(k) for k in ("main", "paired", "per_fold", "confusion", "five_class", "anomaly", "highlights",
                                 "same_key", "error_decomposition", "fold_equal", "group_equal", "stability",
                                 "g1_replay", "context", "cost", "task_status", "audit_120")}

    def fstats(arm, seed, mask):
        return nc.stats(y[mask], preds[(arm, seed)][mask])

    def mval(arm, seed, scope, metric):
        if metric == "FTP_recall":
            return nc.stats(y[ftp], preds[(arm, seed)][ftp])["recall"][3]
        if metric == "SSH_recall":
            return nc.stats(y[ssh], preds[(arm, seed)][ssh])["recall"][3]
        if metric == "anomaly_recall":
            return an[(arm, seed, scope)]["anomaly_recall"]
        if metric == "attack_to_normal_rate":
            return an[(arm, seed, scope)]["attack_to_normal_rate"]
        if metric == "type_confusion_rate":
            return an[(arm, seed, scope)]["type_confusion_rate"]
        if metric == "normal_fp_rate":
            return st[(arm, seed, scope)]["normal_fp_rate"]
        if metric == "DoS_recall":
            return st[(arm, seed, scope)]["recall"][2]
        if metric == "BruteForce_recall":
            return st[(arm, seed, scope)]["recall"][3]
        if metric == "macro_f1":
            return st[(arm, seed, scope)]["macro_f1"]
        if metric == "accuracy":
            return st[(arm, seed, scope)]["accuracy"]
        raise KeyError(metric)

    # ---- main
    main_df = pd.read_csv(run_dir / "m4b_nograph_main_table.csv")
    for _, row in main_df.iterrows():
        arm = row["architecture"]; seed = row["seed"]; scope = row["scope"]; agg = row["aggregation"]
        key = {"table": "main", "architecture": arm, "seed": seed, "scope": scope, "aggregation": agg}
        if agg == "per_seed":
            seed_i = int(seed); s = st[(arm, seed_i, scope)]; a = an[(arm, seed_i, scope)]
            C["main"].check(key, "n", row["n"], s["n"]); C["main"].check(key, "accuracy", row["accuracy"], s["accuracy"])
            C["main"].check(key, "macro_f1", row["macro_f1"], s["macro_f1"])
            C["main"].check(key, "worst_class_recall", row["worst_class_recall"], min(v for v in s["recall"] if v is not None))
            C["main"].check(key, "normal_fp_count", row["normal_fp_count"], s["normal_fp"])
            C["main"].check(key, "normal_misclassification_rate", row["normal_misclassification_rate"], s["normal_fp_rate"])
            C["main"].check(key, "attack_total", row["attack_total"], a["attack_total"])
            C["main"].check(key, "anomaly_recall", row["anomaly_recall"], a["anomaly_recall"])
            C["main"].check(key, "attack_to_normal_rate", row["attack_to_normal_rate"], a["attack_to_normal_rate"])
            C["main"].check(key, "type_confusion_rate", row["type_confusion_rate"], a["type_confusion_rate"])
            for i, c in enumerate(CLASSES):
                k = c.replace("/", "_")
                C["main"].check(key, f"support_{k}", row[f"support_{k}"], int(s["support"][i]))
                C["main"].check(key, f"recall_{k}", row[f"recall_{k}"], s["recall"][i])
                C["main"].check(key, f"precision_{k}", row[f"precision_{k}"], s["precision"][i])
                C["main"].check(key, f"f1_{k}", row[f"f1_{k}"], s["f1"][i])
            if scope in ("fold_a", "OOF"):
                fs = fstats(arm, seed_i, ftp)
                C["main"].check(key, "FTP_Patator_support", row["FTP_Patator_support"], int(fs["support"][3]))
                C["main"].check(key, "FTP_Patator_recall", row["FTP_Patator_recall"], fs["recall"][3])
            if scope in ("fold_b", "OOF"):
                ss = fstats(arm, seed_i, ssh)
                C["main"].check(key, "SSH_Patator_support", row["SSH_Patator_support"], int(ss["support"][3]))
                C["main"].check(key, "SSH_Patator_recall", row["SSH_Patator_recall"], ss["recall"][3])
        else:
            subs = [st[(arm, s, scope)] for s in SEEDS]; ans = [an[(arm, s, scope)] for s in SEEDS]
            C["main"].check(key, "accuracy", row["accuracy"], float(np.mean([s["accuracy"] for s in subs])))
            C["main"].check(key, "macro_f1", row["macro_f1"], float(np.mean([s["macro_f1"] for s in subs])))
            C["main"].check(key, "macro_f1_sample_std", row["macro_f1_sample_std"], float(np.std([s["macro_f1"] for s in subs], ddof=1)))
            C["main"].check(key, "macro_f1_worst", row["macro_f1_worst"], float(min(s["macro_f1"] for s in subs)))
            C["main"].check(key, "worst_class_recall", row["worst_class_recall"],
                            float(np.mean([min(v for v in s["recall"] if v is not None) for s in subs])))
            C["main"].check(key, "normal_fp_count", row["normal_fp_count"], int(sum(s["normal_fp"] for s in subs)))
            C["main"].check(key, "normal_misclassification_rate", row["normal_misclassification_rate"],
                            float(np.mean([s["normal_fp_rate"] for s in subs])))
            C["main"].check(key, "attack_total", row["attack_total"], int(sum(a["attack_total"] for a in ans)))
            C["main"].check(key, "anomaly_recall", row["anomaly_recall"], float(np.mean([a["anomaly_recall"] for a in ans])))
            C["main"].check(key, "attack_to_normal_rate", row["attack_to_normal_rate"], float(np.mean([a["attack_to_normal_rate"] for a in ans])))
            C["main"].check(key, "type_confusion_rate", row["type_confusion_rate"], float(np.mean([a["type_confusion_rate"] for a in ans])))
            for i, c in enumerate(CLASSES):
                k = c.replace("/", "_")
                C["main"].check(key, f"support_{k}", row[f"support_{k}"], int(sum(s["support"][i] for s in subs)))
                C["main"].check(key, f"recall_{k}", row[f"recall_{k}"], _mean_na([s["recall"][i] for s in subs]))
                C["main"].check(key, f"precision_{k}", row[f"precision_{k}"], _mean_na([s["precision"][i] for s in subs]))
                C["main"].check(key, f"f1_{k}", row[f"f1_{k}"], _mean_na([s["f1"][i] for s in subs]))
            if scope in ("fold_a", "OOF"):
                fs = [fstats(arm, s, ftp) for s in SEEDS]
                C["main"].check(key, "FTP_Patator_support", row["FTP_Patator_support"], int(sum(int(x["support"][3]) for x in fs)))
                C["main"].check(key, "FTP_Patator_recall", row["FTP_Patator_recall"], float(np.mean([x["recall"][3] for x in fs])))
            if scope in ("fold_b", "OOF"):
                ss = [fstats(arm, s, ssh) for s in SEEDS]
                C["main"].check(key, "SSH_Patator_support", row["SSH_Patator_support"], int(sum(int(x["support"][3]) for x in ss)))
                C["main"].check(key, "SSH_Patator_recall", row["SSH_Patator_recall"], float(np.mean([x["recall"][3] for x in ss])))
            if scope == "OOF":
                cells = [(s, f) for s in SEEDS for f in FOLDS]
                zd = sum(1 for s, f in cells if st[(arm, s, f)]["support"][2] > 0 and st[(arm, s, f)]["recall"][2] == 0)
                zb = sum(1 for s, f in cells if st[(arm, s, f)]["support"][3] > 0 and st[(arm, s, f)]["recall"][3] == 0)
                C["main"].check(key, "n_fold_seed_zero_recall_DoS_DDoS", row["n_fold_seed_zero_recall_DoS_DDoS"], zd)
                C["main"].check(key, "n_fold_seed_zero_recall_BruteForce", row["n_fold_seed_zero_recall_BruteForce"], zb)
                C["main"].check(key, "stability_pass", row["stability_pass"], bool(zd == 0 and zb == 0))
                C["main"].check(key, "n_seeds_zero_recall_DoS_DDoS", row["n_seeds_zero_recall_DoS_DDoS"],
                                sum(1 for s in SEEDS if st[(arm, s, "OOF")]["support"][2] > 0 and st[(arm, s, "OOF")]["recall"][2] == 0))
                C["main"].check(key, "n_seeds_zero_recall_BruteForce", row["n_seeds_zero_recall_BruteForce"],
                                sum(1 for s in SEEDS if st[(arm, s, "OOF")]["support"][3] > 0 and st[(arm, s, "OOF")]["recall"][3] == 0))

    # ---- paired
    pdf = pd.read_csv(run_dir / "m4b_nograph_paired_deltas.csv")
    for _, row in pdf.iterrows():
        metric = row["metric"]; scope = row["scope"]; seed = row["seed"]
        key = {"table": "paired", "metric": metric, "scope": scope, "seed": seed}
        if scope == "per_seed_oof":
            si = int(seed); a = mval("G1", si, "OOF", metric); b = mval(ARCH, si, "OOF", metric)
            C["paired"].check(key, "A_value", row["A_value"], a); C["paired"].check(key, "B_value", row["B_value"], b)
            C["paired"].check(key, "delta", row["delta"], a - b)
        elif scope in ("fold_a", "fold_b"):
            if seed != "mean":
                si = int(seed); a = mval("G1", si, scope, metric); b = mval(ARCH, si, scope, metric)
                C["paired"].check(key, "A_value", row["A_value"], a); C["paired"].check(key, "B_value", row["B_value"], b)
                C["paired"].check(key, "delta", row["delta"], a - b)
            else:
                cells = [(s, scope, mval("G1", s, scope, metric), mval(ARCH, s, scope, metric),
                          mval("G1", s, scope, metric) - mval(ARCH, s, scope, metric)) for s in SEEDS]
                _cmp_summary(C["paired"], key, row, cells)
        elif scope == "oof_mean_of_seeds":
            cells = [(s, None, mval("G1", s, "OOF", metric), mval(ARCH, s, "OOF", metric),
                      mval("G1", s, "OOF", metric) - mval(ARCH, s, "OOF", metric)) for s in SEEDS]
            _cmp_summary(C["paired"], key, row, cells)
        elif scope == "all_6_cells":
            cells = [(s, f, mval("G1", s, f, metric), mval(ARCH, s, f, metric),
                      mval("G1", s, f, metric) - mval(ARCH, s, f, metric)) for s in SEEDS for f in FOLDS]
            _cmp_summary(C["paired"], key, row, cells)
        elif scope == "all_3_cells":
            f = "fold_a" if metric == "FTP_recall" else "fold_b"
            cells = [(s, f, mval("G1", s, f, metric), mval(ARCH, s, f, metric),
                      mval("G1", s, f, metric) - mval(ARCH, s, f, metric)) for s in SEEDS]
            _cmp_summary(C["paired"], key, row, cells)
        elif scope in ("fold_equal", "fold_equal_mean_of_seeds"):
            fn = lambda arm, s: (st[(arm, s, "fold_a")]["macro_f1"] + st[(arm, s, "fold_b")]["macro_f1"]) / 2.0
            if seed != "mean":
                si = int(seed); a = fn("G1", si); b = fn(ARCH, si)
                C["paired"].check(key, "A_value", row["A_value"], a); C["paired"].check(key, "B_value", row["B_value"], b)
                C["paired"].check(key, "delta", row["delta"], a - b)
            else:
                cells = [(s, None, fn("G1", s), fn(ARCH, s), fn("G1", s) - fn(ARCH, s)) for s in SEEDS]
                _cmp_summary(C["paired"], key, row, cells)
        elif scope in ("group_equal", "group_equal_mean_of_seeds"):
            if seed != "mean":
                si = int(seed); a = gst[("G1", si, "OOF")]["macro"]; b = gst[(ARCH, si, "OOF")]["macro"]
                C["paired"].check(key, "A_value", row["A_value"], a); C["paired"].check(key, "B_value", row["B_value"], b)
                C["paired"].check(key, "delta", row["delta"], a - b)
            else:
                cells = [(s, None, gst[("G1", s, "OOF")]["macro"], gst[(ARCH, s, "OOF")]["macro"],
                          gst[("G1", s, "OOF")]["macro"] - gst[(ARCH, s, "OOF")]["macro"]) for s in SEEDS]
                _cmp_summary(C["paired"], key, row, cells)

    # ---- per-fold
    pf = pd.read_csv(run_dir / "m4b_nograph_per_fold_diagnostics.csv")
    for _, row in pf.iterrows():
        arm = row["architecture"]; si = int(row["seed"]); f = row["fold"]
        s = st[(arm, si, f)]; a = an[(arm, si, f)]
        key = {"table": "per_fold", "architecture": arm, "seed": si, "fold": f}
        for fld, exp in (("n", s["n"]), ("accuracy", s["accuracy"]), ("macro_f1", s["macro_f1"]),
                         ("min_recall", min(v for v in s["recall"] if v is not None)),
                         ("normal_fp_count", s["normal_fp"]), ("normal_misclassification_rate", s["normal_fp_rate"]),
                         ("anomaly_recall", a["anomaly_recall"]), ("attack_to_normal_rate", a["attack_to_normal_rate"]),
                         ("type_confusion_rate", a["type_confusion_rate"])):
            C["per_fold"].check(key, fld, row[fld], exp)
        for i, c in enumerate(CLASSES):
            k = c.replace("/", "_")
            C["per_fold"].check(key, f"support_{k}", row[f"support_{k}"], int(s["support"][i]))
            C["per_fold"].check(key, f"recall_{k}", row[f"recall_{k}"], s["recall"][i])
            C["per_fold"].check(key, f"precision_{k}", row[f"precision_{k}"], s["precision"][i])
            C["per_fold"].check(key, f"f1_{k}", row[f"f1_{k}"], s["f1"][i])
            C["per_fold"].check(key, f"zero_recall_{k}", row[f"zero_recall_{k}"], bool(s["support"][i] > 0 and s["recall"][i] == 0.0))
        for i in range(5):
            for j in range(5):
                ci = CLASSES[i].replace("/", "_"); cj = CLASSES[j].replace("/", "_")
                C["per_fold"].check(key, f"cm_true{i}_{ci}_pred{j}_{cj}", row[f"cm_true{i}_{ci}_pred{j}_{cj}"], int(s["cm"][i, j]))
        fs = fstats(arm, si, ftp); ss = fstats(arm, si, ssh)
        C["per_fold"].check(key, "FTP_Patator_support", row["FTP_Patator_support"], int(fs["support"][3]))
        C["per_fold"].check(key, "FTP_Patator_recall", row["FTP_Patator_recall"], fs["recall"][3] if f == "fold_a" else None)
        C["per_fold"].check(key, "SSH_Patator_support", row["SSH_Patator_support"], int(ss["support"][3]))
        C["per_fold"].check(key, "SSH_Patator_recall", row["SSH_Patator_recall"], ss["recall"][3] if f == "fold_b" else None)
        for fld, exp in (("A_DoS_recall", s["recall"][2] if f == "fold_a" else None),
                         ("A_DoS_support", int(s["support"][2]) if f == "fold_a" else None),
                         ("A_FTP_recall", fs["recall"][3] if f == "fold_a" else None),
                         ("A_FTP_support", int(fs["support"][3]) if f == "fold_a" else None),
                         ("B_DoS_recall", s["recall"][2] if f == "fold_b" else None),
                         ("B_DoS_support", int(s["support"][2]) if f == "fold_b" else None),
                         ("B_SSH_recall", ss["recall"][3] if f == "fold_b" else None),
                         ("B_SSH_support", int(ss["support"][3]) if f == "fold_b" else None),
                         ("DoS_to_Scan_count", int(s["cm"][2, 1])), ("DoS_to_Normal_count", int(s["cm"][2, 0])),
                         ("FTP_to_Normal_count", int(fs["cm"][3, 0])), ("SSH_to_Normal_count", int(ss["cm"][3, 0])),
                         ("explicit_2027A_FTP_recall", fs["recall"][3] if (si == 2027 and f == "fold_a") else None),
                         ("explicit_3407B_DoS_to_Scan_count", int(s["cm"][2, 1]) if (si == 3407 and f == "fold_b") else None)):
            C["per_fold"].check(key, fld, row[fld], exp)

    # ---- confusion & five-class (per-seed + pooled mean rows)
    cdf = pd.read_csv(run_dir / "m4b_nograph_confusion_matrices.csv")
    for _, row in cdf.iterrows():
        arm = row["architecture"]; seed = row["seed"]; scope = row["scope"]; ci = CLASSES.index(row["true_class"])
        key = {"table": "confusion", "architecture": arm, "seed": seed, "scope": scope, "true_class": row["true_class"]}
        if seed == "mean":
            cms = np.zeros((5, 5), dtype=np.int64)
            for s in SEEDS:
                cms += st[(arm, s, scope)]["cm"]
            rr = cms.sum(1); cc = cms.sum(0); dg = cms.diagonal()
            rec_v = float(dg[ci] / rr[ci]) if rr[ci] > 0 else None
            prec_v = float(dg[ci] / cc[ci]) if cc[ci] > 0 else None
            f1_v = float(2 * dg[ci] / (rr[ci] + cc[ci])) if (rr[ci] + cc[ci]) > 0 else None
            C["confusion"].check(key, "support", row["support"], int(rr[ci]))
            C["confusion"].check(key, "diag", row["diag"], int(dg[ci]))
            for j, cj in enumerate(CLASSES):
                C["confusion"].check(key, f"pred_{cj}", row[f"pred_{cj}"], int(cms[ci, j]))
            C["confusion"].check(key, "recall", row["recall"], rec_v)
            C["confusion"].check(key, "precision", row["precision"], prec_v)
            C["confusion"].check(key, "f1", row["f1"], f1_v)
        else:
            s = st[(arm, int(seed), scope)]
            C["confusion"].check(key, "support", row["support"], int(s["support"][ci]))
            C["confusion"].check(key, "diag", row["diag"], int(s["diag"][ci]))
            for j, cj in enumerate(CLASSES):
                C["confusion"].check(key, f"pred_{cj}", row[f"pred_{cj}"], int(s["cm"][ci, j]))
            C["confusion"].check(key, "recall", row["recall"], s["recall"][ci])
            C["confusion"].check(key, "precision", row["precision"], s["precision"][ci])
            C["confusion"].check(key, "f1", row["f1"], s["f1"][ci])
    f5 = pd.read_csv(run_dir / "m4b_nograph_five_class_metrics.csv")
    for _, row in f5.iterrows():
        arm = row["architecture"]; seed = row["seed"]; scope = row["scope"]; ci = CLASSES.index(row["class"])
        key = {"table": "five_class", "architecture": arm, "seed": seed, "scope": scope, "class": row["class"]}
        if seed == "mean":
            cms = sum(st[(arm, s, scope)]["cm"] for s in SEEDS)
            rr = cms.sum(1); cc = cms.sum(0); dg = cms.diagonal()
            vals = {"support": int(rr[ci]), "pred_count": int(cc[ci]), "TP": int(dg[ci]),
                    "precision": float(dg[ci] / cc[ci]) if cc[ci] > 0 else None,
                    "recall": float(dg[ci] / rr[ci]) if rr[ci] > 0 else None,
                    "f1": float(2 * dg[ci] / (rr[ci] + cc[ci])) if (rr[ci] + cc[ci]) > 0 else None}
        else:
            s = st[(arm, int(seed), scope)]
            vals = {"support": int(s["support"][ci]), "pred_count": int(s["pred"][ci]), "TP": int(s["diag"][ci]),
                    "precision": s["precision"][ci], "recall": s["recall"][ci], "f1": s["f1"][ci]}
        for fld, exp in vals.items():
            C["five_class"].check(key, fld, row[fld], exp)

    # ---- anomaly
    adf = pd.read_csv(run_dir / "m4b_nograph_anomaly_detection.csv")
    for _, row in adf.iterrows():
        arm = row["architecture"]; seed = row["seed"]; scope = row["scope"]; agg = row["aggregation"]
        key = {"table": "anomaly", "architecture": arm, "seed": seed, "scope": scope, "aggregation": agg}
        if seed != "mean":
            a = an[(arm, int(seed), scope)]
            for fld in ("attack_total", "normal_total", "attack_to_normal_count", "attack_to_normal_rate",
                        "anomaly_recall", "anomaly_miss_count", "anomaly_miss_rate", "normal_fp_count",
                        "normal_fp_rate", "type_confusion_count", "type_confusion_rate", "attack_correct_count",
                        "attack_correct_rate", "normal_to_attack_count", "denominator_attack", "denominator_normal"):
                C["anomaly"].check(key, fld, row[fld], a[fld])
        else:
            aa = [an[(arm, s, scope)] for s in SEEDS]
            C["anomaly"].check(key, "attack_total", row["attack_total"], int(sum(a["attack_total"] for a in aa)))
            C["anomaly"].check(key, "normal_total", row["normal_total"], int(sum(a["normal_total"] for a in aa)))
            for fld in ("attack_to_normal_count", "attack_to_normal_rate", "anomaly_recall", "anomaly_miss_count",
                        "anomaly_miss_rate", "normal_fp_count", "normal_fp_rate", "type_confusion_count",
                        "type_confusion_rate", "attack_correct_count", "attack_correct_rate",
                        "normal_to_attack_count", "denominator_attack", "denominator_normal"):
                C["anomaly"].check(key, fld, row[fld], float(np.mean([a[fld] for a in aa])))

    # ---- highlights
    hdf = pd.read_csv(run_dir / "m4b_nograph_highlights.csv")
    for _, row in hdf.iterrows():
        arm = row["architecture"]; seed = int(row["seed"]); h = row["highlight"]
        key = {"table": "highlights", "highlight": h, "architecture": arm, "seed": seed}
        if h == "fold_a_DoS":
            mask = masks["fold_a"] & (y == 2); ci = 2; f = "fold_a"
        elif h == "fold_a_FTP":
            mask = ftp; ci = 3; f = "fold_a"
        elif h == "fold_b_DoS":
            mask = masks["fold_b"] & (y == 2); ci = 2; f = "fold_b"
        elif h == "fold_b_SSH":
            mask = ssh; ci = 3; f = "fold_b"
        elif h == "2027_fold_a_FTP":
            mask = ftp; ci = 3; f = "fold_a"
        elif h == "3407_fold_b_DoS_to_Scan":
            mask = masks["fold_b"] & (y == 2); ci = 2; f = "fold_b"
        elif h == "3407_fold_b_DoS":
            mask = masks["fold_b"] & (y == 2); ci = 2; f = "fold_b"
        else:
            continue
        s = nc.stats(y[mask], preds[(arm, seed)][mask])
        for fld, exp in (("support", int(s["support"][ci])), ("correct_count", int(s["diag"][ci])),
                         ("recall", s["recall"][ci]), ("to_normal_count", int(s["cm"][ci, 0])),
                         ("to_scan_count", int(s["cm"][ci, 1]) if ci != 1 else None),
                         ("pred_scan_count", int(s["pred"][1]))):
            C["highlights"].check(key, fld, row[fld], exp)

    # ---- same-key 2x2
    sdf = pd.read_csv(run_dir / "m4b_nograph_same_key_2x2.csv")
    for _, row in sdf.iterrows():
        scope = row["scope"]; seed = row["seed"]; c = row["true_class"]; ci = CLASSES.index(c)
        key = {"table": "same_key", "scope": scope, "seed": seed, "true_class": c}
        if seed != "mean":
            si = int(seed)
            exp = _same_key_expected(preds[("G1", si)], preds[(ARCH, si)], masks[scope] & (y == ci), ci)
            for fld in SAME_KEY_FIELDS:
                v = exp[fld]
                C["same_key"].check(key, fld, row[fld], v)
        else:
            subs = [r for _, r in sdf[(sdf["scope"] == scope) & (sdf["true_class"] == c) & (sdf["seed"] != "mean")].iterrows()]
            for fld in SAME_KEY_FIELDS:
                vals = [r[fld] for r in subs if not _isna(r[fld])]
                C["same_key"].check(key, fld, row[fld], float(np.mean(vals)) if vals else None)

    # ---- error decomposition: four mutually exclusive both-wrong categories
    ed_rows = _expected_decomposition_rows(y, masks, preds)
    ed_df = pd.read_csv(run_dir / "m4b_nograph_error_decomposition.csv")
    C["error_decomposition"].check({"table": "error_decomposition"}, "n_rows", len(ed_df), len(ed_rows))
    saved_keys = {(str(r["scope"]), str(r["seed"]), str(r["true_class"])): r for _, r in ed_df.iterrows()}
    exp_keys = {(str(r["scope"]), str(r["seed"]), str(r["true_class"])): r for r in ed_rows}
    for kt, exp in exp_keys.items():
        key = {"table": "error_decomposition", "scope": kt[0], "seed": kt[1], "true_class": kt[2]}
        if kt not in saved_keys:
            C["error_decomposition"].check(key, "row_present", False, True)
            continue
        saved = saved_keys[kt]
        for fld, v in exp.items():
            C["error_decomposition"].check(key, fld, saved[fld], v)
    for kt in saved_keys:
        if kt not in exp_keys:
            C["error_decomposition"].check({"table": "error_decomposition", "scope": kt[0], "seed": kt[1],
                                            "true_class": kt[2]}, "row_present", True, False)
    edj = json.loads((run_dir / "m4b_nograph_error_decomposition.json").read_text(encoding="utf-8"))
    mean_exp = {r["true_class"]: r for r in ed_rows if r["scope"] == "OOF" and str(r["seed"]) == "mean"}
    mean_saved = edj.get("mean_over_seeds_oof", {})
    json_map = {
        "both_correct": ("ALL_CLASSES", "both_correct"),
        "both_wrong_incl_normal": ("ALL_CLASSES", "both_wrong"),
        "both_wrong_attack_only": ("ALL_ATTACK", "both_wrong"),
        "both_wrong_normal_truth": ("ALL_CLASSES", "both_wrong_normal_truth"),
        "both_wrong_attack_categories_sum": ("ALL_ATTACK", "both_wrong_attack_categories_sum"),
        **{c: ("ALL_ATTACK", c) for c in FOUR_BOTH_WRONG_CATEGORIES},
    }
    jkey = {"table": "error_decomposition", "json": "mean_over_seeds_oof"}
    for jk, (lbl, fld) in json_map.items():
        C["error_decomposition"].check(jkey, jk, mean_saved.get(jk), mean_exp[lbl][fld])
    for seed in SEEDS:
        allc = next(r for r in ed_rows if r["scope"] == "OOF" and str(r["seed"]) == str(seed)
                    and r["true_class"] == "ALL_CLASSES")
        atk = next(r for r in ed_rows if r["scope"] == "OOF" and str(r["seed"]) == str(seed)
                   and r["true_class"] == "ALL_ATTACK")
        pj = edj.get("per_seed_oof", {}).get(str(seed), {})
        skey = {"table": "error_decomposition", "json": "per_seed_oof", "seed": seed}
        C["error_decomposition"].check(skey, "both_correct", pj.get("both_correct"), allc["both_correct"])
        C["error_decomposition"].check(skey, "both_wrong_incl_normal", pj.get("both_wrong_incl_normal"), allc["both_wrong"])
        C["error_decomposition"].check(skey, "both_wrong_attack_only", pj.get("both_wrong_attack_only"), atk["both_wrong"])
        C["error_decomposition"].check(skey, "both_wrong_normal_truth", pj.get("both_wrong_normal_truth"),
                                       allc["both_wrong_normal_truth"])
        for c in FOUR_BOTH_WRONG_CATEGORIES:
            C["error_decomposition"].check(skey, c, pj.get(c), atk[c])
    exp_actual_map = {
        "both_wrong_both_normal": ("ALL_ATTACK", "both_wrong_both_normal"),
        "both_wrong_G1_normal_no_graph_wrong_type": ("ALL_ATTACK", "both_wrong_G1_normal_no_graph_wrong_type"),
        "both_wrong_no_graph_normal_G1_wrong_type": ("ALL_ATTACK", "both_wrong_no_graph_normal_G1_wrong_type"),
        "both_wrong_both_wrong_attack_type": ("ALL_ATTACK", "both_wrong_both_wrong_attack_type"),
        "both_wrong_attack_only": ("ALL_ATTACK", "both_wrong"),
        "both_wrong_incl_normal": ("ALL_CLASSES", "both_wrong"),
        "both_correct": ("ALL_CLASSES", "both_correct"),
    }
    for k, rec in (edj.get("expected_120a_check") or {}).items():
        ekey = {"table": "error_decomposition", "json": "expected_120a_check", "field": k}
        lbl, fld = exp_actual_map[k]
        C["error_decomposition"].check(ekey, "actual", rec.get("actual"), mean_exp[lbl][fld])
        C["error_decomposition"].check(ekey, "match", rec.get("match"), True)

    # ---- audit_120 fixed expectations (independent of report/verify formulas)
    aw = pd.read_csv(ROOT / "results/audit_120/worst.csv")
    for _, arow in aw.iterrows():
        metric = arow["metric"]; scope = arow["scope"]
        match = pdf[(pdf["metric"] == metric) & (pdf["scope"] == scope) & (pdf["seed"].astype(str) == "mean")]
        akey = {"table": "audit_120_worst", "scope": scope, "metric": metric}
        if len(match) != 1:
            C["audit_120"].check(akey, "row_present", len(match), 1)
            continue
        prow = match.iloc[0]
        C["audit_120"].check(akey, "worst_seed", prow["worst_seed"], arow["worst_seed"])
        C["audit_120"].check(akey, "worst_delta", prow["worst_delta"], arow["worst_delta"], tol=1e-12)
        saved_fold = "OOF" if _isna(prow["worst_fold"]) else str(prow["worst_fold"])
        C["audit_120"].check(akey, "worst_fold", saved_fold, arow["worst_fold"])
        C["audit_120"].check(akey, "min_seed_is_old_numeric_min", prow.get("min_seed"), arow["reported_seed"])
        C["audit_120"].check(akey, "min_delta_is_old_numeric_min", prow.get("min_delta"), arow["reported_delta"], tol=1e-12)
    ec = pd.read_csv(ROOT / "results/audit_120/error_cells.csv")
    ec_map = {"both_miss": "both_wrong_both_normal",
              "only_G1_miss": "both_wrong_G1_normal_no_graph_wrong_type",
              "only_no_graph_miss": "both_wrong_no_graph_normal_G1_wrong_type",
              "both_wrong_attack_type": "both_wrong_both_wrong_attack_type"}
    for _, erow in ec.iterrows():
        seed = int(erow["seed"]); fold = str(erow["fold"]); ci = int(erow["label"])
        exp = _same_key_expected(preds[("G1", seed)], preds[(ARCH, seed)], masks[fold] & (y == ci), ci)
        ekey = {"table": "audit_120_error_cells", "seed": seed, "fold": fold, "label": ci}
        for ec_col, our_fld in ec_map.items():
            C["audit_120"].check(ekey, ec_col, int(erow[ec_col]), exp[our_fld])

    # ---- fold-equal
    fed = pd.read_csv(run_dir / "m4b_nograph_fold_equal.csv")
    for _, row in fed.iterrows():
        arm = row["architecture"]; seed = row["seed"]
        key = {"table": "fold_equal", "architecture": arm, "seed": seed}
        if seed == "mean":
            cells = [st[(arm, s, f)] for s in SEEDS for f in FOLDS]
            ans = [an[(arm, s, f)] for s in SEEDS for f in FOLDS]
            exp = {"accuracy": float(np.mean([x["accuracy"] for x in cells])),
                   "macro_f1": float(np.mean([x["macro_f1"] for x in cells])),
                   "DoS_DDoS_recall": float(np.mean([x["recall"][2] for x in cells])),
                   "BruteForce_recall": float(np.mean([x["recall"][3] for x in cells])),
                   "normal_fp_rate": float(np.mean([x["normal_fp_rate"] for x in cells])),
                   "anomaly_recall": float(np.mean([x["anomaly_recall"] for x in ans]))}
            for fld, v in exp.items():
                C["fold_equal"].check(key, fld, row[fld], v)
        else:
            si = int(seed); a = st[(arm, si, "fold_a")]; b = st[(arm, si, "fold_b")]
            ana = an[(arm, si, "fold_a")]; anb = an[(arm, si, "fold_b")]
            exp = {"accuracy": (a["accuracy"] + b["accuracy"]) / 2, "macro_f1": (a["macro_f1"] + b["macro_f1"]) / 2,
                   "DoS_DDoS_recall": (a["recall"][2] + b["recall"][2]) / 2,
                   "BruteForce_recall": (a["recall"][3] + b["recall"][3]) / 2,
                   "normal_fp_rate": (a["normal_fp_rate"] + b["normal_fp_rate"]) / 2,
                   "anomaly_recall": (ana["anomaly_recall"] + anb["anomaly_recall"]) / 2,
                   "fold_a_macro_f1": a["macro_f1"], "fold_b_macro_f1": b["macro_f1"],
                   "fold_a_DoS_recall": a["recall"][2], "fold_b_DoS_recall": b["recall"][2],
                   "fold_a_BruteForce_recall": a["recall"][3], "fold_b_BruteForce_recall": b["recall"][3]}
            for fld, v in exp.items():
                C["fold_equal"].check(key, fld, row[fld], v)

    # ---- group-equal
    ged = pd.read_csv(run_dir / "m4b_nograph_group_equal.csv")
    for _, row in ged.iterrows():
        arm = row["architecture"]; seed = row["seed"]; scope = row["scope"]
        key = {"table": "group_equal", "architecture": arm, "seed": seed, "scope": scope}
        if seed == "mean":
            C["group_equal"].check(key, "group_weighted_macro_f1", row["group_weighted_macro_f1"],
                                   float(np.mean([gst[(arm, s, scope)]["macro"] for s in SEEDS])))
            C["group_equal"].check(key, "group_weighted_accuracy", row["group_weighted_accuracy"],
                                   float(np.mean([gst[(arm, s, scope)]["acc"] for s in SEEDS])))
            C["group_equal"].check(key, "group_weighted_anomaly_recall", row["group_weighted_anomaly_recall"],
                                   float(np.mean([gst[(arm, s, scope)]["anomaly"] for s in SEEDS])))
            C["group_equal"].check(key, "group_weighted_DoS_recall", row["group_weighted_DoS_recall"],
                                   float(np.mean([gst[(arm, s, scope)]["dos"] for s in SEEDS])))
            C["group_equal"].check(key, "group_weighted_BruteForce_recall", row["group_weighted_BruteForce_recall"],
                                   float(np.mean([gst[(arm, s, scope)]["bf"] for s in SEEDS])))
        else:
            g = gst[(arm, int(seed), scope)]
            C["group_equal"].check(key, "group_weighted_macro_f1", row["group_weighted_macro_f1"], g["macro"])
            C["group_equal"].check(key, "group_weighted_accuracy", row["group_weighted_accuracy"], g["acc"])
            C["group_equal"].check(key, "group_weighted_anomaly_recall", row["group_weighted_anomaly_recall"], g["anomaly"])
            C["group_equal"].check(key, "group_weighted_DoS_recall", row["group_weighted_DoS_recall"], g["dos"])
            C["group_equal"].check(key, "group_weighted_BruteForce_recall", row["group_weighted_BruteForce_recall"], g["bf"])
            C["group_equal"].check(key, "n_groups", row["n_groups"], g["n_groups"])
            C["group_equal"].check(key, "n_rows", row["n_rows"], g["n_rows"])

    # ---- stability
    sdf2 = pd.read_csv(run_dir / "m4b_nograph_stability.csv")
    for _, row in sdf2.iterrows():
        arm = row["architecture"]; seed = row["seed"]; f = row["fold"]; c = row["class"]; rt = row["row_type"]
        key = {"table": "stability", "architecture": arm, "seed": seed, "fold": f, "class": c, "row_type": rt}
        ci = 2 if c == "DoS/DDoS" else 3
        if rt == "cell":
            s = st[(arm, int(seed), f)]
            C["stability"].check(key, "support", row["support"], int(s["support"][ci]))
            C["stability"].check(key, "recall", row["recall"], s["recall"][ci])
            C["stability"].check(key, "zero_recall", row["zero_recall"], bool(s["support"][ci] > 0 and s["recall"][ci] == 0.0) if s["support"][ci] > 0 else None)
            C["stability"].check(key, "supported", row["supported"], bool(s["support"][ci] > 0))
        else:
            supported = [(s, ff) for s in SEEDS for ff in FOLDS if st[(arm, s, ff)]["support"][ci] > 0]
            zeros = [(s, ff) for s, ff in supported if st[(arm, s, ff)]["recall"][ci] == 0.0]
            nz = [st[(arm, s, ff)]["recall"][ci] for s, ff in supported if st[(arm, s, ff)]["recall"][ci] > 0]
            gaps = [abs(st[(arm, s, "fold_a")]["recall"][ci] - st[(arm, s, "fold_b")]["recall"][ci]) for s in SEEDS
                    if st[(arm, s, "fold_a")]["support"][ci] > 0 and st[(arm, s, "fold_b")]["support"][ci] > 0]
            C["stability"].check(key, "n_supported_cells", row["n_supported_cells"], len(supported))
            C["stability"].check(key, "n_zero_recall_cells", row["n_zero_recall_cells"], len(zeros))
            C["stability"].check(key, "min_nonzero_recall", row["min_nonzero_recall"], float(min(nz)) if nz else None)
            C["stability"].check(key, "fold_variation_mean", row["fold_variation_mean"], float(np.mean(gaps)) if gaps else None)
            C["stability"].check(key, "stability_pass", row["stability_pass"], bool(len(zeros) == 0))

    # ---- g1 replay
    grd = pd.read_csv(run_dir / "m4b_nograph_g1_replay.csv")
    gr = json.loads((run_dir / "m4b_nograph_g1_replay.json").read_text(encoding="utf-8"))
    for _, row in grd.iterrows():
        if row["row_type"] == "per_checkpoint":
            key = {"table": "g1_replay", "row_type": "per_checkpoint", "fold": row["fold"], "seed": int(row["seed"])}
            t = next((x for x in gr["tasks"] if x["fold"] == row["fold"] and int(x["seed"]) == int(row["seed"])), None)
            C["g1_replay"].check(key, "n", row["n"], t["n_replay"] if t else None)
            C["g1_replay"].check(key, "flips", row["flips"], t["flips"] if t else None)
            C["g1_replay"].check(key, "max_abs_prob_diff", row["max_abs_prob_diff"], t["max_abs_prob_diff"] if t else None)
            C["g1_replay"].check(key, "checkpoint_sha256", row["checkpoint_sha256"], t["checkpoint_sha256"] if t else None)
            C["g1_replay"].check(key, "passed", row["passed"], t["passed"] if t else None)
        else:
            si = int(row["seed"]); key = {"table": "g1_replay", "row_type": "oof_macro_f1", "seed": si}
            f1 = st[("G1", si, "OOF")]["macro_f1"]
            o = next((x for x in gr["oof"] if int(x["seed"]) == si), None)
            C["g1_replay"].check(key, "replay_macro_f1", row["replay_macro_f1"], f1)
            C["g1_replay"].check(key, "expected_macro_f1", row["expected_macro_f1"], o["expected_macro_f1"] if o else None)
            C["g1_replay"].check(key, "f1_abs_diff", row["f1_abs_diff"], abs(f1 - o["expected_macro_f1"]) if o else None)
            C["g1_replay"].check(key, "passed", row["passed"], o["passed"] if o else None)

    # ---- context inference-only (recompute from audit_118 csv)
    ctx = pd.read_csv(run_dir / "m4b_nograph_context_g1_inference_only.csv")
    src = pd.read_csv(ROOT / "results/audit_118/inference_only.csv")
    for _, row in ctx.iterrows():
        if row["row_type"] == "per_seed_fold_label":
            match = src[(src["seed"].astype(int) == int(row["seed"])) & (src["fold"] == row["fold"]) & (src["label"] == row["label"])]
            key = {"table": "context", "seed": int(row["seed"]), "fold": row["fold"], "label": row["label"]}
            if len(match) != 1:
                C["context"].mismatches.append({"key": key, "field": "row", "saved": "present", "recomputed": "missing"})
                C["context"].compared += 1
                continue
            m = match.iloc[0]
            for fld in ("rows", "changed", "only_full_correct", "only_muted_correct"):
                C["context"].check(key, fld, row[fld], int(m[fld]))
        else:
            key = {"table": "context", "row_type": "summary"}
            tot_rows = int(src[src["label"] == "all"]["rows"].sum())
            changed = int(src[src["label"] == "all"]["changed"].sum())
            C["context"].check(key, "rows", row["rows"], tot_rows)
            C["context"].check(key, "changed", row["changed"], changed)
            C["context"].check(key, "changed_rate", row["changed_rate"], changed / tot_rows)

    # ---- cost (new from result JSON; baseline G1 from frozen M4B result JSON)
    cst = pd.read_csv(run_dir / "m4b_nograph_cost_table.csv")
    m4b = ROOT / "results/p2/m4b_20261230_1930"
    for _, row in cst.iterrows():
        arm = row["architecture"]; seed = row["seed"]; f = row["fold"]
        key = {"table": "cost", "architecture": arm, "seed": seed, "fold": f}
        if arm == "G1":
            r = json.loads((m4b / "arch/results/G1" / f"{f}_seed_{int(seed)}.json").read_text(encoding="utf-8"))
            for fld in ("n_params", "best_epoch", "epochs_run", "train_seconds", "total_seconds", "elapsed_wall_s",
                        "peak_rss_mb", "inference_seconds_per_1000_flows", "val_n"):
                out_fld = {"n_params": "n_params_registered", "val_n": "n_val"}.get(fld, fld)
                C["cost"].check(key, out_fld, row[out_fld], r.get(fld))
        elif seed == "mean":
            subs = [json.loads((run_dir / "arch/results" / ARCH / f"{ff}_seed_{s}.json").read_text(encoding="utf-8"))
                    for s in SEEDS for ff in FOLDS]
            for fld in ("n_params", "epochs_run", "train_seconds", "total_seconds", "peak_rss_mb",
                        "inference_seconds_per_1000_flows", "val_n"):
                out_fld = {"n_params": "n_params_registered", "val_n": "n_val"}.get(fld, fld)
                C["cost"].check(key, out_fld, row[out_fld], float(np.mean([r.get(fld) for r in subs])))
            C["cost"].check(key, "n_params_participating", row["n_params_participating"], float(na.PARTICIPATING_PARAMS))
            C["cost"].check(key, "n_params_graph_unused", row["n_params_graph_unused"], float(na.GRAPH_PARAMS))
        else:
            r = json.loads((run_dir / "arch/results" / ARCH / f"{f}_seed_{int(seed)}.json").read_text(encoding="utf-8"))
            for fld in ("n_params", "best_epoch", "epochs_run", "train_seconds", "total_seconds", "peak_rss_mb",
                        "inference_seconds_per_1000_flows", "val_n"):
                out_fld = {"n_params": "n_params_registered", "val_n": "n_val"}.get(fld, fld)
                C["cost"].check(key, out_fld, row[out_fld], r.get(fld))
            C["cost"].check(key, "n_params_participating", row["n_params_participating"], na.PARTICIPATING_PARAMS)
            C["cost"].check(key, "n_params_graph_unused", row["n_params_graph_unused"], na.GRAPH_PARAMS)
    # ---- task status (6 new + 6 baseline reused; G0 background separate)
    tsd = pd.read_csv(run_dir / "m4b_nograph_task_status.csv")
    new_rows = tsd[tsd["role"] == "new_training"]; base_rows = tsd[tsd["role"] == "baseline_reused"]
    C["task_status"].check({"table": "task_status"}, "n_new_checkpoints", int(len(new_rows)), 6)
    C["task_status"].check({"table": "task_status"}, "n_baseline_reused_checkpoints", int(len(base_rows)), 6)
    for _, row in new_rows.iterrows():
        key = {"table": "task_status", "architecture": row["architecture"], "fold": row["fold"], "seed": int(row["seed"])}
        ck = run_dir / "arch/checkpoints" / ARCH / f"{row['fold']}_seed_{int(row['seed'])}.pt"
        C["task_status"].check(key, "checkpoint_sha256", row["checkpoint_sha256"], nc.sha(ck))
        C["task_status"].check(key, "passed", row["passed"], True)
    for _, row in base_rows.iterrows():
        key = {"table": "task_status", "architecture": "G1", "fold": row["fold"], "seed": int(row["seed"])}
        ck = ROOT / row["checkpoint"]
        C["task_status"].check(key, "checkpoint_sha256", row["checkpoint_sha256"], nc.sha(ck))
        C["task_status"].check(key, "passed", row["passed"], True)

    out = {k: v.result() for k, v in C.items()}
    out["_n_groups"] = n_groups_total
    out["_n_groups_expected"] = 148278
    out["_combined_support"] = {str(int(k)): int(v) for k, v in
                                pd.Series(y).value_counts().sort_index().items()}
    return out


def _cmp_summary(C: Compare, key: Dict[str, Any], row, cells: List[Tuple[Any, Any, float, float, float]]) -> None:
    A = float(np.mean([c[2] for c in cells])); B = float(np.mean([c[3] for c in cells]))
    ds = [c[4] for c in cells]
    metric = str(row["metric"])
    w = _select_worst_cell(cells, metric)
    mn = _select_numeric_min_cell(cells)
    C.check(key, "A_value", row["A_value"], A)
    C.check(key, "B_value", row["B_value"], B)
    C.check(key, "mean_delta", row["mean_delta"], float(np.mean(ds)))
    C.check(key, "sample_std", row["sample_std"], float(np.std(ds, ddof=1)))
    C.check(key, "worst_seed", row["worst_seed"], w[0])
    C.check(key, "worst_fold", row["worst_fold"], w[1])
    C.check(key, "worst_delta", row["worst_delta"], float(w[4]))
    C.check(key, "min_seed", row["min_seed"], mn[0])
    C.check(key, "min_fold", row["min_fold"], mn[1])
    C.check(key, "min_delta", row["min_delta"], float(mn[4]))
    C.check(key, "n_positive", row["n_positive"], int(sum(d > 0 for d in ds)))
    C.check(key, "n_negative", row["n_negative"], int(sum(d < 0 for d in ds)))
    C.check(key, "n_zero", row["n_zero"], int(sum(d == 0 for d in ds)))
    C.check(key, "direction_consistent", row["direction_consistent"], bool(all(d > 0 for d in ds) or all(d < 0 for d in ds)))
    C.check(key, "n_cells", row["n_cells"], len(cells))


def verify_review(data, cfg, views, run_dir: Path, protocol_sha: str, run_id: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    failures: List[Dict[str, Any]] = []
    # report-code snapshot must be present and unchanged
    report_snap = {}
    try:
        report_snap = nc.ensure_snapshots(run_dir, "report", nc.REPORT_SNAPSHOT_FILES, protocol_sha, run_id, create=False)
    except nc.SnapshotMismatch as exc:
        failures.append({"scope": "report_code_snapshot", "error": str(exc), "first_diff": str(exc)})
        report_snap = {"error": str(exc)}
    # 1) verify 6 new tasks (reload weights, replay, branch/update checks)
    tasks = []
    for fold in FOLDS:
        for seed in SEEDS:
            try:
                tasks.append(verify_task(fold, seed, run_dir, views[fold][0], views[fold][1], cfg, man,
                                         protocol_sha, run_id, require_official=True))
            except Exception as exc:  # noqa: BLE001
                import traceback
                tasks.append({"architecture": ARCH, "fold": fold, "seed": seed, "passed": False,
                              "failed": ["verify_exception"], "error": f"{type(exc).__name__}: {exc}",
                              "traceback_tail": traceback.format_exc().splitlines()[-8:]})
    for t in tasks:
        if not t.get("passed"):
            failures.append({"scope": "task", "architecture": t["architecture"], "fold": t["fold"], "seed": t["seed"],
                             "failed_checks": t.get("failed"), "first_diff": t.get("first_diff")})
    # 2) baseline G1 replay (6 reused checkpoints)
    try:
        base = nc.replay_g1_baseline(data, cfg, views, run_dir)
    except Exception as exc:  # noqa: BLE001
        base = {"all_passed": False, "tasks": [], "error": f"{type(exc).__name__}: {exc}"}
        failures.append({"scope": "baseline_replay", "error": base["error"], "first_diff": base["error"]})
    if not base.get("all_passed"):
        failures.append({"scope": "baseline_replay", "detail": {k: base.get(k) for k in ("n_checkpoints", "total_rows", "total_flips", "max_abs_prob_diff")},
                         "first_failed": [t for t in base.get("tasks", []) if not t.get("passed")][:2]})
    # 3) OOF verification (new 3 + G1 replay 3)
    oof_res = {}
    for arm in (ARCH, "G1"):
        for seed in SEEDS:
            if arm == ARCH:
                p = run_dir / "arch/predictions" / f"{ARCH}_seed_{seed}_oof.parquet"
                per_run = run_dir / "arch/predictions/per_run" / ARCH
                fold_paths = {f: per_run / f"{f}_seed_{seed}.parquet" for f in FOLDS}
            else:
                p = run_dir / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet"
                fold_paths = None
            d = pd.read_parquet(p)
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
            sub = man[man["fold"].astype(str) == "fold_a"]  # placeholder
            keys_ok = set(zip(d["session"], d["record"])) == set(zip(man["session"], man["record"]))
            probs = d[PROB_COLS].to_numpy(dtype=np.float64)
            ver = {"n": int(len(d)), "n_unique": int(len(set(zip(d["session"], d["record"])))),
                   "keys_exact": bool(keys_ok and len(d) == 704192),
                   "by_fold": {f: int((d["fold"].astype(str) == f).sum()) for f in FOLDS},
                   "supports": {str(int(k)): int(v) for k, v in d["y"].value_counts().sort_index().items()},
                   "probs_finite": bool(np.isfinite(probs).all()),
                   "max_prob_sum_dev": float(np.max(np.abs(probs.sum(axis=1) - 1.0))),
                   "pred_argmax": bool((probs.argmax(axis=1).astype(int) == d["pred"].to_numpy(dtype=int)).all())}
            if fold_paths is not None:
                parts = []
                for f in FOLDS:
                    pr = pd.read_parquet(fold_paths[f]); pr["session"] = pr.session.astype(str); pr["record"] = pr.record.astype(int)
                    parts.append(pr)
                cat = pd.concat(parts, ignore_index=True).set_index(["session", "record"]).reindex(pd.MultiIndex.from_frame(man[["session", "record"]]))
                dd = d.set_index(["session", "record"]).reindex(pd.MultiIndex.from_frame(man[["session", "record"]]))
                ok_cat = bool(cat["pred"].notna().all() and dd["pred"].notna().all()
                              and (cat["pred"].to_numpy() == dd["pred"].to_numpy()).all()
                              and abs(float(np.max(np.abs(cat[PROB_COLS].to_numpy(dtype=np.float64)
                                                           - dd[PROB_COLS].to_numpy(dtype=np.float64))))) == 0.0)
                ver["equals_per_run_concat"] = ok_cat
            else:
                ver["equals_per_run_concat"] = True
            ver["passed"] = bool(ver["keys_exact"] and ver["n_unique"] == 704192
                                 and ver["by_fold"] == {"fold_a": 227699, "fold_b": 476493}
                                 and ver["probs_finite"] and ver["max_prob_sum_dev"] <= PROB_TOL
                                 and ver["pred_argmax"] and ver["equals_per_run_concat"])
            oof_res[f"{arm}|{seed}"] = ver
            if not ver["passed"]:
                failures.append({"scope": "oof", "key": f"{arm}|{seed}", "detail": ver})
    # 4) rebuild tables from per-row predictions and compare against saved report
    preds = nc.load_arm_predictions(run_dir, man)
    tables = review_tables(run_dir, man, preds)
    for name, tr in tables.items():
        if name.startswith("_"):
            continue
        if not tr.get("all_match"):
            failures.append({"scope": "table", "table": name, "n_mismatches": tr["n_mismatches"],
                             "first_mismatches": tr["mismatches"][:3],
                             "max_abs_error": tr["max_abs_error"]})
    if tables.get("_n_groups") != 148278:
        failures.append({"scope": "group_count", "recomputed": tables.get("_n_groups"), "expected": 148278})
    # 5) summary JSON consistency with recomputed key metrics + files
    summary = {}
    sp = run_dir / "m4b_nograph_summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
        y = man["y"].to_numpy(); fold_arr = man["fold"].astype(str).to_numpy()
        masks = {"fold_a": fold_arr == "fold_a", "fold_b": fold_arr == "fold_b", "OOF": np.ones(len(man), bool)}
        for arm in ("G1", ARCH, "G0"):
            for seed in SEEDS:
                k = f"{arm}|seed_{seed}|OOF"
                exp_macro = nc.stats(y[masks["OOF"]], preds[(arm, seed)][masks["OOF"]])["macro_f1"]
                sv = (summary.get("key_metrics", {}).get(k) or {}).get("macro_f1")
                if not close(sv, exp_macro):
                    failures.append({"scope": "summary", "key": k, "field": "macro_f1", "saved": sv, "recomputed": exp_macro})
        # summary must carry the corrected worst values and the new error decomposition
        aw = pd.read_csv(ROOT / "results/audit_120/worst.csv")
        for _, arow in aw.iterrows():
            sk = f"{arow['metric']}|{arow['scope']}"
            sd = (summary.get("primary_paired_deltas") or {}).get(sk, {})
            for fld, exp in (("worst_delta", arow["worst_delta"]), ("worst_seed", arow["worst_seed"])):
                if not close(sd.get(fld), exp, 1e-12):
                    failures.append({"scope": "summary", "key": sk, "field": fld,
                                     "saved": sd.get(fld), "expected_audit_120": exp})
        ed_rows = _expected_decomposition_rows(y, masks, preds)
        mean_rows = {r["true_class"]: r for r in ed_rows if r["scope"] == "OOF" and str(r["seed"]) == "mean"}
        ed_saved = ((summary.get("error_decomposition") or {}).get("mean_over_seeds_oof") or {})
        ed_exp = {
            "both_correct": mean_rows["ALL_CLASSES"]["both_correct"],
            "both_wrong_incl_normal": mean_rows["ALL_CLASSES"]["both_wrong"],
            "both_wrong_attack_only": mean_rows["ALL_ATTACK"]["both_wrong"],
            **{c: mean_rows["ALL_ATTACK"][c] for c in FOUR_BOTH_WRONG_CATEGORIES},
        }
        for fld, exp in ed_exp.items():
            if not close(ed_saved.get(fld), exp):
                failures.append({"scope": "summary", "key": "error_decomposition", "field": fld,
                                 "saved": ed_saved.get(fld), "recomputed": exp})
        for fld, rec in (summary.get("error_decomposition") or {}).get("expected_120a_check", {}).items():
            if rec.get("match") is not True:
                failures.append({"scope": "summary", "key": "expected_120a_check", "field": fld, "saved": rec})
        for fk, fv in (summary.get("files") or {}).items():
            fp = run_dir / fv.get("path", "")
            cur = nc.sha(fp) if fp.exists() else None
            if cur != fv.get("sha256"):
                failures.append({"scope": "summary", "key": "files", "field": fk,
                                 "saved": fv.get("sha256"), "current": cur})
        for k, v in (tables.get("_phase_summary") or {}).items():
            pass
    else:
        failures.append({"scope": "summary", "error": "m4b_nograph_summary.json missing"})
    # 6) dynamic replay counts
    new_verified = {(t["summary"]["checkpoint"], t["summary"]["checkpoint_sha256"]) for t in tasks if t.get("passed")}
    base_verified = {(x.get("checkpoint"), x.get("checkpoint_sha256")) for x in base.get("tasks", []) if x.get("passed")}
    all_verified = new_verified | base_verified
    replay_counts = {"new_verified_unique_checkpoints": len(new_verified),
                     "baseline_reused_unique_checkpoints": len(base_verified),
                     "unique_verified_checkpoints": len(all_verified),
                     "derivation": "unique (checkpoint path, sha256) over passed task records + passed baseline replay checkpoints; computed, not hardcoded"}
    all_passed = len(failures) == 0
    review = {
        "generated_at": nc.now_iso(), "run_dir": str(run_dir),
        "reviewer": "scripts/p2/m4b_nograph_verify.py --mode review",
        "scope": "6 new G1_no_graph checkpoints + 6 reused frozen G1 baseline-replay checkpoints; per-row predictions; tables recomputed from per-row predictions",
        "all_passed": bool(all_passed), "exit_code": 0 if all_passed else 1, "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_counts": {"new": 6, "reused_baseline": 6, "total": 12, "note": "6 new + 6 reused, distinguished"},
        "replay_counts": replay_counts,
        "report_code_snapshot": report_snap,
        "tasks_new": tasks, "baseline_replay": base,
        "oof": oof_res,
        "tables": tables,
        "failures": failures, "first_difference": failures[0] if failures else None,
        "minimal_rerun_set": sorted({f"{f['architecture']}|{f['fold']}|{f['seed']}" for f in failures if f.get("scope") == "task"}),
        "reproduction": {"command": f".venv/bin/python -B scripts/p2/m4b_nograph_verify.py --mode review --run-dir {nc.rel_to_root(run_dir)}",
                         "note": "No retraining. Reloads 6 new + 6 reused checkpoints, replays validation, recomputes tables from per-row predictions; G0 is frozen background only."},
    }
    nc.write_json(run_dir / "independent_review.json", review)
    tech = {
        "generated_at": review["generated_at"], "run_dir": str(run_dir), "all_passed": bool(all_passed),
        "exit_code": 0 if all_passed else 1,
        "n_tasks_new": len(tasks), "n_replay_checkpoints": len(base.get("tasks", [])),
        "checkpoint_counts": review["checkpoint_counts"], "replay_counts": replay_counts,
        "tasks": [{"architecture": t["architecture"], "fold": t["fold"], "seed": t["seed"], "passed": t.get("passed"),
                   "failed": t.get("failed"), "first_diff": t.get("first_diff"),
                   "checkpoint": {"path": t.get("summary", {}).get("checkpoint"), "sha256": t.get("summary", {}).get("checkpoint_sha256")},
                   "summary": t.get("summary")} for t in tasks],
        "baseline_replay": {k: base.get(k) for k in ("all_passed", "n_checkpoints", "total_rows", "total_flips",
                                                     "max_abs_prob_diff", "rows_match_expected", "per_seed_f1", "tasks")},
        "g1_replay_passed": base.get("all_passed"),
        "oof_all_passed": all(v["passed"] for v in oof_res.values()),
        "oof": oof_res,
        "tables_all_match": all(t.get("all_match") for k, t in tables.items() if not k.startswith("_")),
        "table_summary": {k: {"compared": t["compared"], "mismatches": t["n_mismatches"], "max_abs_error": t["max_abs_error"]}
                          for k, t in tables.items() if not k.startswith("_")},
        "failures": failures, "first_difference": failures[0] if failures else None,
        "minimal_rerun_set": review["minimal_rerun_set"],
        "note": "Reload 6 new + 6 reused checkpoints; per-key replay tolerance 1e-5; recompute main/paired/per-fold/confusion/five-class/anomaly/highlights/same-key/error-decomposition/fold-equal/group-equal/stability/g1-replay/context/cost/task-status from per-row predictions; audit_120 worst/error_cells used as independent fixed expectations.",
    }
    nc.write_json(run_dir / "technical_verification.json", tech)
    md = ["# G1_no_graph independent review", "",
          f"- generated: {review['generated_at']}", f"- **all_passed: {all_passed}** (exit_code {tech['exit_code']})",
          f"- checkpoints: {review['checkpoint_counts']['new']} new + {review['checkpoint_counts']['reused_baseline']} reused = {review['replay_counts']['unique_verified_checkpoints']} unique verified",
          f"- baseline G1 replay: {base.get('n_checkpoints')} checkpoints, {base.get('total_rows')} rows, flips {base.get('total_flips')}, max diff {base.get('max_abs_prob_diff')}",
          f"- tables: " + ", ".join(f"{k}={v['compared']}cmp/{v['n_mismatches']}mm" for k, v in tables.items() if not k.startswith("_")),
          "", "| fold | seed | best epoch | epochs | max prob diff | flips | passed |", "|---|---:|---:|---:|---:|---:|---|"]
    for t in tasks:
        s = t.get("summary", {})
        md.append(f"| {t['fold']} | {t['seed']} | {s.get('best_epoch')} | {s.get('epochs_run')} | {s.get('max_abs_prob_diff')} | {s.get('class_flips')} | {t.get('passed')} |")
    md += ["", f"- OOF: " + "; ".join(f"{k}: n={v['n']} passed={v['passed']}" for k, v in oof_res.items()), ""]
    if failures:
        md += ["## Failures (first)", "", "```json", json.dumps(failures[0], ensure_ascii=False, indent=2)[:4000], "```", ""]
    (run_dir / "independent_review.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return review


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["pilot", "baseline", "review"], default="review")
    ap.add_argument("--run-dir", default=str(nc.RUN_DIR))
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    cfg_path = Path(args.config) if args.config else (run_dir / "config_snapshot.yaml")
    cfg, protocol_sha = nc.load_run_config(run_dir)
    run_id = str(cfg["output"]["run_id"])
    data, man = nc.load_manifest_and_data(cfg)
    views = nc.views_for_folds(data)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")) if (run_dir / "run_manifest.json").exists() else {}
    test_mode = bool(manifest.get("test_mode")) or args.mode == "pilot" and bool(manifest.get("test_mode"))
    if (run_dir / "config_snapshot.yaml").exists() and cfg_path != run_dir / "config_snapshot.yaml":
        if nc.sha(cfg_path) != protocol_sha:
            raise SystemExit("REFUSE: --config differs from run config snapshot")
    if args.mode == "pilot":
        out = verify_pilot(data, cfg, views, run_dir, protocol_sha, run_id, test_mode=test_mode)
        print(json.dumps({"mode": "pilot", "exit_code": out["exit_code"], "all_passed": out["all_passed"],
                          "tasks": [{"fold": t["fold"], "passed": t.get("passed"), "failed": t.get("failed"),
                                     "best_epoch": t.get("summary", {}).get("best_epoch"),
                                     "max_diff": t.get("summary", {}).get("max_abs_prob_diff"),
                                     "flips": t.get("summary", {}).get("class_flips")} for t in out["tasks"]],
                          "baseline_replay": out["baseline_replay"],
                          "remaining_4_estimate_s": out["timing"]["remaining_4_estimate"]}, ensure_ascii=False, indent=2), flush=True)
        return int(out["exit_code"])
    if args.mode == "baseline":
        out = nc.replay_g1_baseline(data, cfg, views, run_dir)
        print(json.dumps({"mode": "baseline", "all_passed": out["all_passed"], "n_checkpoints": out["n_checkpoints"],
                          "total_rows": out["total_rows"], "total_flips": out["total_flips"],
                          "max_abs_prob_diff": out["max_abs_prob_diff"], "per_seed_f1": out["per_seed_f1"]},
                         ensure_ascii=False, indent=2), flush=True)
        return 0 if out["all_passed"] else 1
    out = verify_review(data, cfg, views, run_dir, protocol_sha, run_id)
    print(json.dumps({"mode": "review", "exit_code": out["exit_code"], "all_passed": out["all_passed"],
                      "elapsed_s": out["elapsed_s"],
                      "tasks_passed": int(sum(1 for t in out["tasks_new"] if t.get("passed"))),
                      "replay_checkpoints": out["baseline_replay"].get("n_checkpoints"),
                      "baseline_passed": out["baseline_replay"].get("all_passed"),
                      "replay_counts": out["replay_counts"],
                      "oof_passed": int(sum(1 for v in out["oof"].values() if v["passed"])),
                      "tables": {k: {"compared": v["compared"], "mismatches": v["n_mismatches"]} for k, v in out["tables"].items() if not k.startswith("_")},
                      "failures": len(out["failures"]), "first_difference": out["first_difference"]}, ensure_ascii=False, indent=2), flush=True)
    return int(out["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
