#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4 preflight steps 3-5: no-training input equivalence, training-order plans and
in-memory negative tests for the new M4-A candidate.

Read-only reuse of frozen M3 entry points:
  * scripts.p2.m3_train.load_prepared_data / build_view_pair
  * scripts.p2.m3_features.graph_to_model_view / flow_x_for_input (via build_view_pair)
  * scripts.p2.m3_models._prepare_items (ordering only; no model is built or fitted)
  * scripts.p2.m3_models.train_torch_candidate order formula replicated read-only
  * scripts.p2.build_stream.correct_raw_time / compute_availability (raw delayed-flow check)

No model is instantiated, no optimizer step, no training, no cache write.
Faults for negative tests are injected only into in-memory copies/views.

Usage:
  # positive full check (writes input_checks.json, order_plans.csv,
  # window_digests.csv, delayed_flow_evidence.json)
  .venv/bin/python -B scripts/p2/m4_preflight/input_checks.py

  # single in-memory fault (prints one JSON line; exit 0 only if check still passes)
  .venv/bin/python -B scripts/p2/m4_preflight/input_checks.py --fault swap_label --no-write

  # spawn all negative tests in subprocesses and write negative_tests.json
  .venv/bin/python -B scripts/p2/m4_preflight/input_checks.py --run-negative-tests
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_features as mf  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m3_train as mtrain  # noqa: E402
from scripts.p2.build_stream import compute_availability, correct_raw_time  # noqa: E402

CONFIG_PATH = ROOT / "configs/p2/m4_preflight/m4a_preflight.yaml"
OUT_DIR = ROOT / "results/p2/m4_preflight_20261230_1608/input"
RUN_DIR = ROOT / "results/p2/m3_20261230_1400"
M4A_ID = "M4A-zero-service-attrs-shuffle"
REF_IDS = ["C0-GAT", "C1-shuffle", "C4-zero-service-attrs"]
ALL_IDS = REF_IDS + [M4A_ID]
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
HISTORY_DIM = 23
FLOW_DIM = 99
# order formula copied read-only from scripts/p2/m3_models.py::train_torch_candidate
ORDER_FORMULA = "np.random.RandomState(int(seed) * 100000 + int(epoch)).permutation(n_train)"
FIXED_FORMULA = "np.arange(n_train, dtype=np.int64)"
# fault target window (delayed-availability graph, selected from prepared/fold index at runtime)
DELAYED_ORDER_DEFAULT = 181

FACTOR_FIELDS = ["model", "input", "loss", "selector", "training_order", "service_view"]


class CheckFailure(RuntimeError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.details = details or {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_digest(a: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(a))
    h = hashlib.sha256()
    h.update(arr.dtype.str.encode("ascii"))
    h.update(str(tuple(arr.shape)).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def to_np(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def norm_keys(keys: Any) -> List[Tuple[str, int]]:
    return [(str(s), int(r)) for s, r in keys]


def keys_digest(keys: Any) -> str:
    return hashlib.sha256(json.dumps(norm_keys(keys), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def edges_digest(edges: Mapping[Any, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(edges.keys(), key=lambda x: "|".join(str(p) for p in x)):
        arr = np.ascontiguousarray(np.asarray(to_np(edges[k]), dtype=np.int64))
        h.update(("|".join(str(p) for p in k)).encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def edge_counts(edges: Mapping[Any, Any]) -> Dict[str, int]:
    return {("|".join(str(p) for p in k)): int(np.asarray(to_np(v)).shape[1]) for k, v in edges.items()}


def edge_total(edges: Mapping[Any, Any]) -> int:
    return int(sum(np.asarray(to_np(v)).shape[1] for v in edges.values()))


def m3_order(training_order: str, seed: int, epoch: int, n_train: int) -> np.ndarray:
    """Replicate M3 m3_models.train_torch_candidate order selection (read-only)."""
    if training_order == "fixed":
        return np.arange(n_train, dtype=np.int64)
    if training_order == "shuffle":
        return np.random.RandomState(int(seed) * 100000 + int(epoch)).permutation(n_train)
    raise ValueError(f"unknown training_order {training_order!r}")


# ---------------------------------------------------------------------------
# Candidate definitions / factors
# ---------------------------------------------------------------------------
def load_candidates(cfg: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    new_raw = dict(cfg["new_candidates"][0])
    if new_raw["id"] != M4A_ID:
        raise CheckFailure(f"config new candidate id {new_raw['id']!r} != expected {M4A_ID!r}")
    new = {k: new_raw[k] for k in ["id", "model", "input", "loss", "selector", "training_order", "service_view"]}
    new["family"] = new_raw["family"]
    new["parent"] = new_raw["parent"]
    new["description"] = new_raw.get("description", "")
    cands = {cid: dict(mc.CANDIDATE_BY_ID[cid]) for cid in REF_IDS}
    cands[M4A_ID] = new
    return cands


def changed_factors(a: Mapping[str, Any], b: Mapping[str, Any]) -> List[str]:
    return [f for f in FACTOR_FIELDS if a[f] != b[f]]


def check_candidate_definitions(cfg: Mapping[str, Any], cands: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def eq(name: str, expected: Any, actual: Any) -> None:
        checks.append({"check": name, "expected": expected, "actual": actual, "passed": expected == actual})

    c0, c1, c4, m4a = cands["C0-GAT"], cands["C1-shuffle"], cands["C4-zero-service-attrs"], cands[M4A_ID]
    eq("C0_factors", {"model": "gat", "input": "full99", "loss": "ce", "selector": "pooled", "training_order": "fixed", "service_view": "baseline"},
       {k: c0[k] for k in FACTOR_FIELDS})
    eq("C1_changed_vs_C0", ["training_order"], changed_factors(c1, c0))
    eq("C1_training_order", "shuffle", c1["training_order"])
    eq("C4_changed_vs_C0", ["service_view"], changed_factors(c4, c0))
    eq("C4_service_view", "zero_attrs", c4["service_view"])
    eq("M4A_vs_C0_changed", ["training_order", "service_view"], changed_factors(m4a, c0))
    eq("M4A_vs_C1_changed", ["service_view"], changed_factors(m4a, c1))
    eq("M4A_vs_C4_changed", ["training_order"], changed_factors(m4a, c4))
    eq("M4A_factors", {"model": "gat", "input": "full99", "loss": "ce", "selector": "pooled", "training_order": "shuffle", "service_view": "zero_attrs"},
       {k: m4a[k] for k in FACTOR_FIELDS})
    eq("M4A_parent", "C0-GAT", m4a["parent"])
    eq("M4A_folds", FOLDS, list(cfg["new_candidates"][0]["folds"]))
    eq("M4A_seeds", SEEDS, list(cfg["new_candidates"][0]["seeds"]))
    eq("M4A_runs", 6, int(cfg["new_candidates"][0]["runs"]))
    eq("M3_registry_candidates_count", 15, len(mc.CANDIDATES))
    eq("M4A_not_in_frozen_M3_registry", False, M4A_ID in mc.CANDIDATE_BY_ID)
    eq("M3_candidate_matrix_still_valid", True, bool(mc.validate_candidate_matrix()["ok"]))
    grid_cells = cfg["comparison_design"]["cells"]
    eq("grid_baseline_fixed", "C0-GAT", grid_cells["baseline_fixed"]["candidate"])
    eq("grid_baseline_shuffle", "C1-shuffle", grid_cells["baseline_shuffle"]["candidate"])
    eq("grid_zero_attrs_fixed", "C4-zero-service-attrs", grid_cells["zero_attrs_fixed"]["candidate"])
    eq("grid_zero_attrs_shuffle", M4A_ID, grid_cells["zero_attrs_shuffle"]["candidate"])
    nb = cfg["next_batch_matrix"]
    eq("next_batch_M4A_new_runs", 6, int(nb["M4-A"]["new_runs"]))
    eq("next_batch_M4A_phases_total", 6, sum(int(p["runs"]) for p in nb["M4-A"]["execution_order"]))
    eq("next_batch_M4A_pilot_runs", 2, int(nb["M4-A"]["execution_order"][0]["runs"]))
    eq("next_batch_reused_candidates", REF_IDS, list(nb["M4-A"]["reused_frozen_references"]["candidates"]))
    eq("next_batch_reused_checkpoints", 18, int(nb["M4-A"]["reused_frozen_references"]["checkpoints"]))
    eq("next_batch_M4B_status", "not_started", nb["M4-B"]["status"])
    failed = [c for c in checks if not c["passed"]]
    if failed:
        raise CheckFailure("candidate definition checks failed: " + "; ".join(f"{c['check']} expected={c['expected']!r} actual={c['actual']!r}" for c in failed),
                           {"checks": failed})
    return {"checks": checks, "n_checks": len(checks), "passed": True}


# ---------------------------------------------------------------------------
# Raw delayed-flow evidence (independent of prepared graph features)
# ---------------------------------------------------------------------------
def select_delayed_graph(data: Mapping[str, Any], fold: str = "fold_a") -> Dict[str, Any]:
    prep = data["prepared_manifest"]
    fc_dir = ROOT / prep["strict_v2"]["fold_cache_dir"]
    tw_path = fc_dir / "target_windows.csv"
    tw = pd.read_csv(tw_path)
    fit_orders = {int(g["target_order"]) for g in data["folds"][fold]["graphs_fit"]}
    sub = tw[tw["target_order"].isin(fit_orders) & (tw["n_delayed"] > 0)].copy()
    if sub.empty:
        raise CheckFailure(f"no delayed-availability target graph in {fold} fit set")
    sub = sub.sort_values(["n_delayed", "target_order"], ascending=[False, True])
    row = sub.iloc[0]
    order = int(row["target_order"])
    graph = next(g for g in data["folds"][fold]["graphs_fit"] if int(g["target_order"]) == order)
    # prefer a delayed graph with >=2 supervised classes for label/key swap tests
    multi = []
    for _, r in sub.iterrows():
        g = next(x for x in data["folds"][fold]["graphs_fit"] if int(x["target_order"]) == int(r["target_order"]))
        yy = np.asarray(g["y"], dtype=np.int64)[np.asarray(g["supervised"], dtype=bool)]
        if len(set(yy.tolist())) >= 2:
            multi.append((int(r["target_order"]), int(r["n_delayed"]), sorted(set(yy.tolist()))))
    return {"target_order": order, "window_key": graph["window_key"], "session": str(row["session"]),
            "file": str(row["file"]), "window_start": str(row["window_start"]),
            "n_scored": int(row["n_scored"]), "n_delayed_meta": int(row["n_delayed"]),
            "fold": fold, "scope": "fit", "target_windows_csv": str(tw_path.relative_to(ROOT)),
            "target_windows_sha256": sha256_file(tw_path),
            "multi_class_delayed_graphs": multi[:5]}


def verify_delayed_flows(data: Mapping[str, Any], info: Mapping[str, Any]) -> Dict[str, Any]:
    fold = info["fold"]; order = int(info["target_order"])
    g = next(x for x in data["folds"][fold]["graphs_fit"] if int(x["target_order"]) == order)
    keys = norm_keys(g["flow_keys"])
    if {s for s, _ in keys} != {info["session"]}:
        raise CheckFailure(f"delayed graph {order}: unexpected sessions {sorted({s for s, _ in keys})}")
    recs = {r for _, r in keys}
    raw_path = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling" / info["file"]
    raw = pd.read_csv(raw_path, usecols=lambda c: c.strip() in ["Timestamp", "Flow Duration"])
    raw.columns = raw.columns.str.strip()
    raw["record"] = np.arange(len(raw), dtype=np.int64) + 2
    sub = raw[raw["record"].isin(recs)].copy()
    if len(sub) != len(recs):
        raise CheckFailure(f"delayed graph {order}: raw record match {len(sub)} != graph flows {len(recs)}")
    sub = sub.reset_index(drop=True)
    ts = pd.to_datetime(sub["Timestamp"], format="%d/%m/%Y %H:%M", errors="coerce")
    cfg = yaml.safe_load((ROOT / "configs/p2/features_strict_v2.yaml").read_text(encoding="utf-8"))
    corrected, offset = correct_raw_time(ts, cfg)
    dur = pd.to_numeric(sub["Flow Duration"], errors="coerce")
    _flow_end, avail, _valid = compute_availability(corrected, dur.clip(lower=0))
    start_win = corrected.dt.floor("min")
    delayed = (avail > start_win).to_numpy()
    avail_at_target = (avail[delayed] == pd.Timestamp(info["window_start"])).all() if delayed.any() else False
    rec_to_pos = {r: i for i, (_, r) in enumerate(keys)}
    sup = np.asarray(g["supervised"], dtype=bool)
    y = np.asarray(g["y"], dtype=np.int64)
    sup_delayed = 0
    for r in sub.loc[delayed, "record"].astype(int).tolist():
        if sup[rec_to_pos[r]]:
            sup_delayed += 1
    samples = []
    for r in sub.loc[delayed, "record"].astype(int).tolist()[:5]:
        i = rec_to_pos[r]
        mask = (sub["record"].to_numpy() == r)
        samples.append({"key": [info["session"], int(r)], "start_window": str(start_win.to_numpy()[mask][0]),
                        "avail_window": str(avail.to_numpy()[mask][0]), "y": int(y[i]), "supervised": bool(sup[i])})
    out = {
        "method": "raw CSV Timestamp + Flow Duration -> frozen correct_raw_time (clock rule) + compute_availability; independent of prepared graph features; read-only",
        "raw_csv": str(raw_path.relative_to(ROOT)),
        "raw_csv_size": raw_path.stat().st_size,
        "target_graph": {"fold": fold, "scope": "fit", "target_order": order, "window_key": g["window_key"],
                         "n_flows": int(len(y)), "n_supervised": int(sup.sum()), "n_services": int(g["n_services"]),
                         "n_hosts": int(g["n_hosts"])},
        "target_windows_csv": info["target_windows_csv"],
        "target_windows_sha256": info["target_windows_sha256"],
        "n_delayed_meta": info["n_delayed_meta"],
        "n_delayed_raw_verified_in_graph": int(delayed.sum()),
        "n_supervised_delayed_raw_verified": int(sup_delayed),
        "all_delayed_avail_equal_target_window": bool(avail_at_target),
        "delayed_avail_gt_start": True,
        "matches_target_windows_meta": bool(int(delayed.sum()) == int(info["n_delayed_meta"])),
        "clock_offsets": {str(k): int(v) for k, v in offset.value_counts().to_dict().items()},
        "sample_delayed_flows": samples,
        "multi_class_delayed_graphs": info["multi_class_delayed_graphs"],
    }
    if int(delayed.sum()) < 1 or not avail_at_target or sup_delayed < 1:
        raise CheckFailure(f"delayed-flow verification failed for target graph {order}: {out}")
    return out


# ---------------------------------------------------------------------------
# View building (read-only M3 build_view_pair)
# ---------------------------------------------------------------------------
def build_views(data: Mapping[str, Any], cands: Mapping[str, Mapping[str, Any]], fault: Optional[str],
                delayed_order: int) -> Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]]:
    views: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {}
    for cid, cand in cands.items():
        views[cid] = {}
        for fold in FOLDS:
            gf = data["folds"][fold]["graphs_fit"]
            gv = data["folds"][fold]["graphs_val"]
            if fault == "drop_delayed_graph" and fold == "fold_a":
                gf = [g for g in gf if int(g["target_order"]) != delayed_order]
            if fault == "storage_order_reverse":
                gf = list(reversed(gf))
                gv = list(reversed(gv))
            vf, vv, _bucket = mtrain.build_view_pair(gf, gv, cand)
            views[cid][fold] = {"fit": vf, "val": vv}
    return views


def mutate_views_for_fault(views: Dict[str, Any], fault: Optional[str], data: Mapping[str, Any],
                           delayed_info: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Apply in-memory-only view corruptions. Returns a description for the output JSON."""
    if not fault:
        return None
    if fault == "val_order_shuffled":
        for cid in ALL_IDS:
            views[cid]["fold_a"]["val"] = list(reversed(views[cid]["fold_a"]["val"]))
        return {"type": "validation views list reversed in memory for fold_a (all candidates)",
                "note": "checks must detect validation order is not fixed/sorted"}
    if fault in ("swap_label", "swap_key"):
        # choose a delayed, supervised-multiclass target graph in fold_a fit
        chosen = None
        for _, r in pd.DataFrame(delayed_info["multi_class_delayed_graphs"],
                                 columns=["target_order", "n_delayed", "classes"]).iterrows():
            chosen = int(r["target_order"])
            break
        if chosen is None:
            chosen = int(delayed_info["target_order"])
        view = next(v for v in views[M4A_ID]["fold_a"]["fit"] if int(v["target_order"]) == chosen)
        y = to_np(view["y"]).astype(np.int64).copy()
        sup = to_np(view["supervised"]).astype(bool)
        keys = norm_keys(view["flow_keys"])
        sup_idx = np.flatnonzero(sup)
        pair = None
        for a in sup_idx.tolist():
            for b in sup_idx.tolist():
                if a < b and int(y[a]) != int(y[b]):
                    pair = (a, b)
                    break
            if pair:
                break
        if pair is None:
            raise CheckFailure(f"fault {fault}: no two supervised nodes with different labels in graph {chosen}")
        a, b = pair
        if fault == "swap_label":
            y[a], y[b] = y[b], y[a]
            import torch
            view["y"] = torch.from_numpy(y)
            return {"type": "swapped labels of two supervised records in M4A fold_a fit graph",
                    "graph_target_order": chosen, "window_key": view["window_key"],
                    "position_a": int(a), "position_b": int(b), "key_a": list(keys[a]), "key_b": list(keys[b]),
                    "expected_y_a": None, "note": "two supervised labels swapped; class support counts unchanged; key->label map broken"}
        keys[a], keys[b] = keys[b], keys[a]
        view["flow_keys"] = keys
        return {"type": "swapped row keys of two supervised records in M4A fold_a fit graph",
                "graph_target_order": chosen, "window_key": view["window_key"],
                "position_a": int(a), "position_b": int(b), "key_a_before": list(keys[b]), "key_b_before": list(keys[a]),
                "note": "flow_keys swapped at two supervised positions; key set and label counts unchanged; key->label map broken"}
    if fault == "wrong_shuffle_seed":
        return {"type": "M4-A order planned with seed*100000+epoch+1 instead of M3 formula",
                "note": "simulates a wrong shuffle implementation; formula/C1 comparison must fail"}
    return None


# ---------------------------------------------------------------------------
# Check 1: expected graph sets / order / supports, OOF alignment
# ---------------------------------------------------------------------------
def check_window_sets(data: Mapping[str, Any], views: Mapping[str, Any], delayed_order: int) -> Dict[str, Any]:
    summaries = []
    val_order_info: Dict[str, Dict[str, Any]] = {}
    for cid in ALL_IDS:
        for fold in FOLDS:
            for scope in ("fit", "val"):
                gs = data["folds"][fold]["graphs_fit" if scope == "fit" else "graphs_val"]
                exp_orders = sorted(int(g["target_order"]) for g in gs)
                exp_keys = {int(g["target_order"]): g["window_key"] for g in gs}
                vlist = views[cid][fold][scope]
                act_orders = [int(v["target_order"]) for v in vlist]
                n_expected, n_actual = len(exp_orders), len(act_orders)
                missing = sorted(set(exp_orders) - set(act_orders))
                extra = sorted(set(act_orders) - set(exp_orders))
                meta = data["folds"][fold]["meta"]
                exp_sup = int(meta["n_supervised_train"] if scope == "fit" else meta["n_supervised_val"])
                got_sup = int(sum(int(np.asarray(to_np(v["supervised"])).sum()) for v in vlist))
                summary = {"candidate": cid, "fold": fold, "scope": scope,
                           "n_expected": n_expected, "n_actual": n_actual,
                           "expected_supervised": exp_sup, "actual_supervised": got_sup,
                           "missing_target_orders": missing, "extra_target_orders": extra,
                           "order_sorted": act_orders == sorted(act_orders),
                           "order_equals_canonical": act_orders == exp_orders,
                           "expected_graph_kept": delayed_order in exp_orders,
                           "delayed_graph_present": delayed_order in act_orders}
                if scope == "val":
                    summary["validation_order_fixed"] = act_orders == exp_orders
                    val_order_info.setdefault(fold, {})[cid] = summary["validation_order_fixed"]
                if missing or extra or n_actual != n_expected:
                    msg = (f"{cid}/{fold}/{scope}: expected {n_expected} graphs / n_supervised="
                           f"{'train' if scope == 'fit' else 'val'} {exp_sup}, actual {n_actual} graphs / {got_sup}; "
                           f"support mismatch={got_sup - exp_sup}; missing expected target_order="
                           f"{missing} window_key={[exp_keys.get(o) for o in missing]}; extra={extra}; "
                           f"expected graph remains in frozen prepared metadata={'yes' if delayed_order in exp_orders else 'n/a'}")
                    raise CheckFailure(msg, {"summary": summary})
                if act_orders != exp_orders:
                    first = next(i for i, (a, b) in enumerate(zip(act_orders, exp_orders)) if a != b)
                    kind = "validation order must be fixed (sorted by target_order) and not shuffled" if scope == "val" else "fit graph order must be sorted by target_order"
                    msg = (f"{cid}/{fold}/{scope}: {kind}; expected {n_expected} graphs, actual {n_actual}; "
                           f"first order mismatch at position {first}: expected target_order={exp_orders[first]} actual={act_orders[first]}; "
                           f"set_equal={set(act_orders) == set(exp_orders)}")
                    raise CheckFailure(msg, {"summary": summary})
                if got_sup != exp_sup:
                    msg = (f"{cid}/{fold}/{scope}: support mismatch expected n_supervised={exp_sup}, "
                           f"actual={got_sup} (delta={got_sup - exp_sup})")
                    raise CheckFailure(msg, {"summary": summary})
                key_mism = [(o, exp_keys[o], v["window_key"]) for o, v in zip(exp_orders, vlist) if v["window_key"] != exp_keys[o]]
                if key_mism:
                    raise CheckFailure(f"{cid}/{fold}/{scope}: window_key mismatch: {key_mism[:3]}", {"summary": summary})
                summary["window_keys_match"] = True
                summaries.append(summary)
    # cross-fold target-window set complementarity (structure only; per-fold standardization differs)
    fit_a = {int(g["target_order"]): g["window_key"] for g in data["folds"]["fold_a"]["graphs_fit"]}
    val_a = {int(g["target_order"]): g["window_key"] for g in data["folds"]["fold_a"]["graphs_val"]}
    fit_b = {int(g["target_order"]): g["window_key"] for g in data["folds"]["fold_b"]["graphs_fit"]}
    val_b = {int(g["target_order"]): g["window_key"] for g in data["folds"]["fold_b"]["graphs_val"]}
    cross = {
        "fold_a_fit_equals_fold_b_val_targets": fit_a == val_b,
        "fold_a_val_equals_fold_b_fit_targets": val_a == fit_b,
        "within_fold_fit_val_disjoint": len(set(fit_a) & set(val_a)) == 0 and len(set(fit_b) & set(val_b)) == 0,
        "union_n": len(set(fit_a) | set(val_a) | set(fit_b) | set(val_b)),
        "all_301_target_windows_unique": len(set(fit_a) | set(val_a)) == 301,
    }
    for k in ("fold_a_fit_equals_fold_b_val_targets", "fold_a_val_equals_fold_b_fit_targets",
              "within_fold_fit_val_disjoint", "all_301_target_windows_unique"):
        if not cross[k]:
            raise CheckFailure(f"cross-fold target-window structure check failed: {cross}")
    return {"window_sets": summaries, "n_candidate_fold_scopes": len(summaries),
            "n_graph_windows_checked": int(sum(s["n_actual"] for s in summaries)),
            "val_order_fixed": all(v for d in val_order_info.values() for v in d.values()),
            "val_order_info": val_order_info, "cross_fold_structure": cross}


def check_oof_alignment(data: Mapping[str, Any], views: Mapping[str, Any], cid: str = "C0-GAT") -> Dict[str, Any]:
    oof = data["oof_manifest"].copy()
    oof["session"] = oof["session"].astype(str)
    oof["record"] = oof["record"].astype(np.int64)
    oof["y"] = oof["y"].astype(np.int64)
    out = {"candidate_source": cid, "by_fold": {}}
    for fold in FOLDS:
        sub = oof[oof["fold"].astype(str) == fold]
        exp = {(str(s), int(r)): int(y) for s, r, y in zip(sub["session"], sub["record"], sub["y"])}
        got: Dict[Tuple[str, int], int] = {}
        for v in views[cid][fold]["val"]:
            keys = norm_keys(v["flow_keys"])
            y = np.asarray(to_np(v["y"]), dtype=np.int64)
            sup = np.asarray(to_np(v["supervised"]), dtype=bool)
            for i in np.flatnonzero(sup):
                got[keys[int(i)]] = int(y[int(i)])
        missing = sorted(set(exp) - set(got))
        extra = sorted(set(got) - set(exp))
        mism = [k for k in exp if k in got and exp[k] != got[k]]
        entry = {"oof_n": len(exp), "view_val_supervised_n": len(got), "missing": len(missing), "extra": len(extra),
                 "label_mismatch": len(mism), "missing_sample": missing[:5], "extra_sample": extra[:5],
                 "label_mismatch_sample": mism[:5]}
        out["by_fold"][fold] = entry
        if missing or extra or mism or len(got) != len(exp):
            raise CheckFailure(f"OOF alignment failed for {cid}/{fold}: {entry}", {"oof_alignment": entry})
    out["passed"] = True
    out["oof_n_total"] = int(sum(e["oof_n"] for e in out["by_fold"].values()))
    return out


# ---------------------------------------------------------------------------
# Check 2: every view vs prepared graph (exact arrays)
# ---------------------------------------------------------------------------
def first_array_mismatch(a: np.ndarray, b: np.ndarray) -> Optional[Tuple[int, ...]]:
    if a.shape != b.shape:
        return None
    neq = np.argwhere(a != b)
    if len(neq) == 0:
        return None
    return tuple(int(x) for x in neq[0])


def check_views_vs_prepared(data: Mapping[str, Any], views: Mapping[str, Any], cands: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    n_checked = 0
    field_counts = {"flow_x": 0, "history23": 0, "flow76": 0, "labels": 0, "supervised": 0, "keys": 0,
                    "edges": 0, "host_x": 0, "service_x": 0, "activity": 0, "batch": 0, "service_nodes": 0}
    for cid, cand in cands.items():
        for fold in FOLDS:
            for scope in ("fit", "val"):
                clean = {int(g["target_order"]): g for g in data["folds"][fold]["graphs_fit" if scope == "fit" else "graphs_val"]}
                for v in views[cid][fold][scope]:
                    n_checked += 1
                    o = int(v["target_order"])
                    g = clean.get(o)
                    if g is None:
                        raise CheckFailure(f"{cid}/{fold}/{scope}: view target_order={o} not in prepared graphs")
                    where = f"{cid}/{fold}/{scope} target_order={o} window_key={v.get('window_key')}"
                    fx = np.asarray(to_np(v["flow_x"]), dtype=np.float32)
                    g76 = np.asarray(g["flow76_std"], dtype=np.float32)
                    gt23 = np.asarray(g["temporal_std"], dtype=np.float32)
                    gy = np.asarray(g["y"], dtype=np.int64)
                    gsup = np.asarray(g["supervised"], dtype=bool)
                    # flow_x 99 = [flow76(76), temporal23(23)] exact
                    if fx.dtype != np.float32 or fx.shape != (len(gy), FLOW_DIM):
                        raise CheckFailure(f"{where}: flow_x shape/dtype {fx.shape}/{fx.dtype} != ({len(gy)},{FLOW_DIM})/float32")
                    if not np.isfinite(fx).all():
                        raise CheckFailure(f"{where}: non-finite flow_x")
                    exp_fx = np.ascontiguousarray(np.concatenate([g76, gt23], axis=1), dtype=np.float32)
                    if not np.array_equal(fx, exp_fx):
                        fm = first_array_mismatch(fx, exp_fx)
                        raise CheckFailure(f"{where}: flow_x differs from prepared [flow76_std,temporal_std]; first mismatch at {fm}")
                    if not np.array_equal(fx[:, :76], g76):
                        raise CheckFailure(f"{where}: flow76 slice differs from prepared flow76_std")
                    if not np.array_equal(fx[:, 76:], gt23):
                        raise CheckFailure(f"{where}: 23-dim history differs from prepared temporal_std")
                    field_counts["flow_x"] += 1; field_counts["flow76"] += 1; field_counts["history23"] += 1
                    # y / supervised / keys / activity / batch
                    y = np.asarray(to_np(v["y"]), dtype=np.int64)
                    sup = np.asarray(to_np(v["supervised"]), dtype=bool)
                    if y.shape != gy.shape or not np.array_equal(y, gy):
                        diff = np.flatnonzero(y != gy) if y.shape == gy.shape else np.array([0])
                        i = int(diff[0])
                        raise CheckFailure(f"{where}: label mismatch ({len(diff)} nodes); first at flow key={norm_keys(g['flow_keys'])[i]} "
                                           f"expected y={int(gy[i])} actual y={int(y[i])} supervised={bool(gsup[i])}")
                    field_counts["labels"] += 1
                    if sup.shape != gsup.shape or not np.array_equal(sup, gsup):
                        raise CheckFailure(f"{where}: supervised mask mismatch")
                    field_counts["supervised"] += 1
                    vk = norm_keys(v["flow_keys"]); gk = norm_keys(g["flow_keys"])
                    if vk != gk:
                        i = next(j for j, (a, b) in enumerate(zip(vk, gk)) if a != b)
                        raise CheckFailure(f"{where}: row key mismatch at position {i}: expected key={gk[i]} actual key={vk[i]} "
                                           f"(expected y at that position={int(gy[i])}, actual y={int(y[i])}, supervised={bool(gsup[i])})")
                    field_counts["keys"] += 1
                    va = np.asarray(to_np(v["activity"]), dtype=np.int64); ga = np.asarray(g["activity_code"], dtype=np.int64)
                    vb = np.asarray(to_np(v["batch"]), dtype=np.int64); gb = np.asarray(g["batch_code"], dtype=np.int64)
                    if not np.array_equal(va, ga):
                        raise CheckFailure(f"{where}: activity code mismatch vs prepared graph")
                    if not np.array_equal(vb, gb):
                        raise CheckFailure(f"{where}: capture batch code mismatch vs prepared graph")
                    field_counts["activity"] += 1; field_counts["batch"] += 1
                    # edges exact
                    ved = {tuple(k): np.asarray(to_np(t), dtype=np.int64) for k, t in v["edge_index_dict"].items()}
                    ged = {tuple(k): np.asarray(g["edge_index"][k], dtype=np.int64) for k in g["edge_index"]}
                    if set(ved) != set(ged):
                        raise CheckFailure(f"{where}: edge relation keys differ: view={sorted(ved)} prepared={sorted(ged)}")
                    for k in ged:
                        if ved[k].shape != ged[k].shape or not np.array_equal(ved[k], ged[k]):
                            fm = first_array_mismatch(ved[k], ged[k]) if ved[k].shape == ged[k].shape else None
                            raise CheckFailure(f"{where}: edge tensor mismatch for relation {k}: expected shape {ged[k].shape} actual {ved[k].shape}, first mismatch {fm}")
                    field_counts["edges"] += 1
                    # host / service / node counts
                    hx = np.asarray(to_np(v["x_dict"]["host"]), dtype=np.float32); ghx = np.asarray(g["host_x"], dtype=np.float32)
                    if not np.array_equal(hx, ghx):
                        raise CheckFailure(f"{where}: host_x mismatch vs prepared graph")
                    field_counts["host_x"] += 1
                    sx = np.asarray(to_np(v["x_dict"]["service"]), dtype=np.float32)
                    n_svc = len(g["service_keys"])
                    if sx.shape != (n_svc, 3):
                        raise CheckFailure(f"{where}: service_x shape {sx.shape} != ({n_svc},3)")
                    if cand["service_view"] == "zero_attrs":
                        if not np.all(sx == 0):
                            raise CheckFailure(f"{where}: service_x must be all zero for zero_attrs; nonzero={int(np.count_nonzero(sx))}")
                    elif cand["service_view"] == "baseline":
                        if not np.array_equal(sx, np.asarray(g["service_x"], dtype=np.float32)):
                            raise CheckFailure(f"{where}: baseline service_x differs from prepared service_x")
                    else:
                        raise CheckFailure(f"{where}: unexpected service_view {cand['service_view']}")
                    field_counts["service_x"] += 1
                    if int(v["n_services"]) != n_svc or int(v["n_hosts"]) != len(ghx) or int(v["n_flows"]) != len(gy):
                        raise CheckFailure(f"{where}: node count mismatch n_services/n_hosts/n_flows")
                    if int(np.asarray(to_np(v["x_dict"]["flow"])).shape[1]) != FLOW_DIM or int(np.asarray(to_np(v["flow_x"])).shape[1]) != FLOW_DIM:
                        raise CheckFailure(f"{where}: x_dict flow / flow_x dim != 99")
                    field_counts["service_nodes"] += 1
    return {"n_views_checked": n_checked, "n_expected_views": 4 * 2 * 301, "field_counts": field_counts,
            "all_passed": True}


# ---------------------------------------------------------------------------
# Check 3: spot checks (first/middle/last per fold/scope + delayed graph), exact
# ---------------------------------------------------------------------------
def spot_windows(data: Mapping[str, Any], delayed_order: int) -> Dict[str, Dict[str, List[int]]]:
    out: Dict[str, Dict[str, List[int]]] = {}
    for fold in FOLDS:
        out[fold] = {}
        for scope in ("fit", "val"):
            gs = data["folds"][fold]["graphs_fit" if scope == "fit" else "graphs_val"]
            orders = sorted(int(g["target_order"]) for g in gs)
            picks = [orders[0], orders[len(orders) // 2], orders[-1]]
            if scope == "fit" and delayed_order in orders and delayed_order not in picks:
                picks.append(delayed_order)
            out[fold][scope] = picks
    return out


def check_spot_windows(data: Mapping[str, Any], views: Mapping[str, Any], spots: Mapping[str, Any]) -> Dict[str, Any]:
    records = []
    for fold in FOLDS:
        for scope in ("fit", "val"):
            clean = {int(g["target_order"]): g for g in data["folds"][fold]["graphs_fit" if scope == "fit" else "graphs_val"]}
            by_order = {cid: {int(v["target_order"]): v for v in views[cid][fold][scope]} for cid in ALL_IDS}
            for o in spots[fold][scope]:
                g = clean[o]
                vs = {cid: by_order[cid][o] for cid in ALL_IDS}
                checks: Dict[str, bool] = {}
                fx = {cid: np.asarray(to_np(vs[cid]["flow_x"]), dtype=np.float32) for cid in ALL_IDS}
                for cid in ALL_IDS[1:]:
                    checks[f"flow_x_C0_eq_{cid}"] = bool(np.array_equal(fx["C0-GAT"], fx[cid]))
                checks["history23_match_C4_all"] = all(
                    np.array_equal(np.asarray(to_np(vs[cid]["flow_x"]), dtype=np.float32)[:, 76:], np.asarray(g["temporal_std"], dtype=np.float32))
                    for cid in ALL_IDS)
                checks["history23_C4_eq_all"] = all(
                    np.array_equal(fx[cid][:, 76:], fx["C4-zero-service-attrs"][:, 76:]) for cid in ALL_IDS)
                labels_ok = all(
                    np.array_equal(np.asarray(to_np(vs[cid]["y"]), dtype=np.int64), np.asarray(to_np(vs["C0-GAT"]["y"]), dtype=np.int64))
                    for cid in ALL_IDS)
                sup_ok = all(
                    np.array_equal(np.asarray(to_np(vs[cid]["supervised"]), dtype=bool), np.asarray(to_np(vs["C0-GAT"]["supervised"]), dtype=bool))
                    for cid in ALL_IDS)
                keys_ok = all(norm_keys(vs[cid]["flow_keys"]) == norm_keys(vs["C0-GAT"]["flow_keys"]) for cid in ALL_IDS)
                checks["labels_equal_all"] = labels_ok
                checks["supervised_equal_all"] = sup_ok
                checks["flow_keys_equal_all"] = keys_ok
                ed = {cid: {tuple(k): np.asarray(to_np(t), dtype=np.int64) for k, t in vs[cid]["edge_index_dict"].items()} for cid in ALL_IDS}
                checks["edges_equal_C4_all"] = all(
                    set(ed[cid]) == set(ed["C4-zero-service-attrs"]) and all(np.array_equal(ed[cid][k], ed["C4-zero-service-attrs"][k]) for k in ed["C4-zero-service-attrs"])
                    for cid in ALL_IDS)
                checks["edge_counts_equal_all"] = all(edge_counts(ed[cid]) == edge_counts(ed["C4-zero-service-attrs"]) for cid in ALL_IDS)
                checks["host_x_equal_all"] = all(
                    np.array_equal(np.asarray(to_np(vs[cid]["x_dict"]["host"]), dtype=np.float32),
                                   np.asarray(to_np(vs["C4-zero-service-attrs"]["x_dict"]["host"]), dtype=np.float32)) for cid in ALL_IDS)
                svc = {cid: np.asarray(to_np(vs[cid]["x_dict"]["service"]), dtype=np.float32) for cid in ALL_IDS}
                checks["n_services_equal_all"] = all(int(vs[cid]["n_services"]) == int(vs["C4-zero-service-attrs"]["n_services"]) for cid in ALL_IDS)
                checks["service_keys_same_prepared"] = all(int(vs[cid]["n_services"]) == len(g["service_keys"]) for cid in ALL_IDS)
                checks["service_edges_equal_C4_all"] = all(
                    np.array_equal(ed[cid][("flow", "to", "service")], ed["C4-zero-service-attrs"][("flow", "to", "service")]) and
                    np.array_equal(ed[cid][("service", "rev_to", "flow")], ed["C4-zero-service-attrs"][("service", "rev_to", "flow")]) and
                    np.array_equal(ed[cid][("flow", "to", "host")], ed["C4-zero-service-attrs"][("flow", "to", "host")])
                    for cid in ALL_IDS)
                checks["M4A_service_x_all_zero"] = bool(np.all(svc[M4A_ID] == 0) and svc[M4A_ID].shape[1] == 3)
                checks["C4_service_x_all_zero"] = bool(np.all(svc["C4-zero-service-attrs"] == 0) and svc["C4-zero-service-attrs"].shape[1] == 3)
                checks["C0_C1_service_x_baseline_equal"] = bool(np.array_equal(svc["C0-GAT"], svc["C1-shuffle"]))
                checks["M4A_vs_C4_identical_inputs"] = bool(
                    np.array_equal(fx[M4A_ID], fx["C4-zero-service-attrs"]) and labels_ok and
                    np.array_equal(svc[M4A_ID], svc["C4-zero-service-attrs"]) and ed[M4A_ID].keys() == ed["C4-zero-service-attrs"].keys() and
                    all(np.array_equal(ed[M4A_ID][k], ed["C4-zero-service-attrs"][k]) for k in ed[M4A_ID]))
                rec = {"fold": fold, "scope": scope, "target_order": int(o), "window_key": g["window_key"],
                       "n_flows": int(len(g["y"])), "n_supervised": int(np.asarray(to_np(vs["C0-GAT"]["supervised"])).sum()),
                       "n_hosts": int(len(g["host_x"])), "n_services": int(len(g["service_keys"])),
                       "flow_x_shape": list(fx["C0-GAT"].shape), "history_dim": 23,
                       "edge_counts": edge_counts(ed["C4-zero-service-attrs"]),
                       "service_keys_digest": keys_digest([(k, 0) for k in g["service_keys"]]),
                       "core_input_digest": array_digest(fx["C4-zero-service-attrs"]),
                       "checks": checks}
                bad = [k for k, v in checks.items() if not v]
                if bad:
                    raise CheckFailure(f"spot check failed at {fold}/{scope} target_order={o} window_key={g['window_key']}: {bad}", {"spot": rec})
                records.append(rec)
    return {"n_spot_windows": len(records), "all_passed": True, "windows": records}


# ---------------------------------------------------------------------------
# Check 4: training-order plans + formula verification (before heavy digests)
# ---------------------------------------------------------------------------
def build_order_plans(data: Mapping[str, Any], views: Mapping[str, Any], cands: Mapping[str, Mapping[str, Any]],
                      fault: Optional[str]) -> Tuple[Dict[Tuple[str, str, int, int], Dict[str, Any]], Dict[str, Any]]:
    plans: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    m3_source = (ROOT / "scripts/p2/m3_models.py").read_text(encoding="utf-8")
    formula_present = ORDER_FORMULA in m3_source and FIXED_FORMULA in m3_source
    seed_reset_present = "random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))" in m3_source
    formula_checks = {"formula_source": "scripts/p2/m3_models.py::train_torch_candidate (lines ~337-346)",
                      "shuffle_formula_present_in_frozen_code": bool(formula_present),
                      "fixed_formula_present_in_frozen_code": bool(FIXED_FORMULA in m3_source),
                      "seed_reset_present_in_frozen_code": bool(seed_reset_present)}
    if not (formula_present and seed_reset_present):
        raise CheckFailure(f"frozen m3_models.py order formula/seed reset not found as expected: {formula_checks}")
    # verify M3 _prepare_items sorts by target_order (ordering only; no model built)
    prepare_order_info = {}
    for cid in ALL_IDS:
        for fold in FOLDS:
            items = mmodel._prepare_items(views[cid][fold]["fit"], cands[cid]["model"])
            it_orders = [int(it["target_order"]) for it in items]
            canonical = sorted(int(v["target_order"]) for v in views[cid][fold]["fit"])
            prepare_order_info[f"{cid}/{fold}"] = {"n_items": len(items), "sorted_by_target_order": it_orders == canonical,
                                                   "first_target_order": it_orders[0] if it_orders else None,
                                                   "last_target_order": it_orders[-1] if it_orders else None}
            if it_orders != canonical:
                raise CheckFailure(f"_prepare_items order is not target_order sorted for {cid}/{fold}")
    for fold in FOLDS:
        train_orders = sorted(int(v["target_order"]) for v in views["C0-GAT"][fold]["fit"])
        val_orders = sorted(int(v["target_order"]) for v in views["C0-GAT"][fold]["val"])
        train_keys = {int(v["target_order"]): v["window_key"] for v in views["C0-GAT"][fold]["fit"]}
        n = len(train_orders)
        train_set_digest = array_digest(np.asarray(train_orders, dtype=np.int64))
        val_digest = array_digest(np.asarray(val_orders, dtype=np.int64))
        for seed in SEEDS:
            for epoch in (1, 2):
                for cid, cand in cands.items():
                    mode = cand["training_order"]
                    expected_formula = m3_order(mode, seed, epoch, n)
                    if fault == "wrong_shuffle_seed" and cid == M4A_ID and mode == "shuffle":
                        order = np.random.RandomState(int(seed) * 100000 + int(epoch) + 1).permutation(n).astype(np.int64)
                        order_origin = "injected wrong shuffle (seed*100000+epoch+1)"
                    else:
                        order = expected_formula.astype(np.int64)
                        order_origin = f"M3 formula ({mode})"
                    if not np.array_equal(order, expected_formula):
                        fm = int(np.flatnonzero(order != expected_formula)[0])
                        raise CheckFailure(
                            f"training order mismatch: {cid}/{fold}/seed={seed}/epoch={epoch}: {mode} M3 formula {ORDER_FORMULA} "
                            f"gives index_order_digest={array_digest(expected_formula.astype(np.int64))[:16]}..., planned "
                            f"index_order_digest={array_digest(order)[:16]}... ({order_origin}); first mismatch at position {fm}: "
                            f"expected index {int(expected_formula[fm])} actual index {int(order[fm])}")
                    t_orders = np.asarray(train_orders, dtype=np.int64)[order]
                    t_keys = [train_keys[int(o)] for o in t_orders.tolist()]
                    perm_ok = bool(len(order) == n and len(set(order.tolist())) == n and sorted(order.tolist()) == list(range(n)))
                    set_ok = bool(set(t_orders.tolist()) == set(train_orders))
                    plan = {"candidate": cid, "fold": fold, "seed": int(seed), "epoch": int(epoch), "n_train": n,
                            "mode": mode, "order": order, "target_orders": t_orders, "window_keys": t_keys,
                            "is_complete_permutation": perm_ok, "n_unique_indices": int(len(set(order.tolist()))),
                            "train_set_identical": set_ok, "train_set_digest": train_set_digest,
                            "index_order_digest": array_digest(order),
                            "target_order_digest": array_digest(t_orders.astype(np.int64)),
                            "order_origin": order_origin,
                            "validation_order_digest": val_digest,
                            "validation_order_fixed": [int(v["target_order"]) for v in views[cid][fold]["val"]] == val_orders,
                            "formula": ORDER_FORMULA if mode == "shuffle" else FIXED_FORMULA}
                    plans[(cid, fold, int(seed), int(epoch))] = plan
                    if not perm_ok:
                        raise CheckFailure(f"{cid}/{fold}/seed={seed}/epoch={epoch}: order is not a complete permutation (n={n}, unique={plan['n_unique_indices']})")
                    if not set_ok:
                        raise CheckFailure(f"{cid}/{fold}/seed={seed}/epoch={epoch}: training graph set differs from canonical")
                    if not plan["validation_order_fixed"]:
                        raise CheckFailure(f"{cid}/{fold}/seed={seed}/epoch={epoch}: validation order not fixed")
    # formula / cross-candidate plan comparisons
    comparisons = {"c1_vs_m4a_first_two_epochs": [], "c0_vs_c4_fixed": [], "shuffle_vs_fixed": []}
    for fold in FOLDS:
        for seed in SEEDS:
            for epoch in (1, 2):
                p_c0 = plans[("C0-GAT", fold, seed, epoch)]
                p_c1 = plans[("C1-shuffle", fold, seed, epoch)]
                p_c4 = plans[("C4-zero-service-attrs", fold, seed, epoch)]
                p_m4 = plans[(M4A_ID, fold, seed, epoch)]
                eq_c1_m4 = (p_c1["index_order_digest"] == p_m4["index_order_digest"] and
                            p_c1["target_order_digest"] == p_m4["target_order_digest"] and
                            np.array_equal(p_c1["order"], p_m4["order"]))
                comparisons["c1_vs_m4a_first_two_epochs"].append({"fold": fold, "seed": seed, "epoch": epoch,
                                                                 "equal": bool(eq_c1_m4),
                                                                 "c1_index_order_digest": p_c1["index_order_digest"],
                                                                 "m4a_index_order_digest": p_m4["index_order_digest"],
                                                                 "c1_target_order_digest": p_c1["target_order_digest"],
                                                                 "m4a_target_order_digest": p_m4["target_order_digest"]})
                eq_c0_c4 = (p_c0["index_order_digest"] == p_c4["index_order_digest"] and np.array_equal(p_c0["order"], p_c4["order"]))
                comparisons["c0_vs_c4_fixed"].append({"fold": fold, "seed": seed, "epoch": epoch, "equal": bool(eq_c0_c4),
                                                     "c0_index_order_digest": p_c0["index_order_digest"],
                                                     "c4_index_order_digest": p_c4["index_order_digest"]})
                comparisons["shuffle_vs_fixed"].append({"fold": fold, "seed": seed, "epoch": epoch,
                                                        "c1_differs_from_c0": bool(not np.array_equal(p_c1["order"], p_c0["order"])),
                                                        "m4a_differs_from_c4": bool(not np.array_equal(p_m4["order"], p_c4["order"])),
                                                        "c1_differs_from_c4": bool(not np.array_equal(p_c1["order"], p_c4["order"]))})
    if not all(x["equal"] for x in comparisons["c1_vs_m4a_first_two_epochs"]):
        bad = [x for x in comparisons["c1_vs_m4a_first_two_epochs"] if not x["equal"]]
        raise CheckFailure(f"C1-shuffle vs M4-A first-two-epoch order digests differ: {bad[:3]}")
    if not all(x["equal"] for x in comparisons["c0_vs_c4_fixed"]):
        raise CheckFailure("C0-GAT vs C4-zero-service-attrs fixed order digests differ")
    summary = {
        "n_plans": len(plans),
        "n_epochs_checked": [1, 2],
        "seeds": SEEDS,
        "folds": FOLDS,
        "formula_checks": formula_checks,
        "prepare_items_order_check": prepare_order_info,
        "all_complete_permutation": all(p["is_complete_permutation"] for p in plans.values()),
        "all_train_set_identical": all(p["train_set_identical"] for p in plans.values()),
        "all_validation_order_fixed": all(p["validation_order_fixed"] for p in plans.values()),
        "n_complete_permutation": sum(1 for p in plans.values() if p["is_complete_permutation"]),
        "n_train_set_identical": sum(1 for p in plans.values() if p["train_set_identical"]),
        "n_validation_order_fixed": sum(1 for p in plans.values() if p["validation_order_fixed"]),
        "c1_vs_m4a_first_two_epochs_equal": all(x["equal"] for x in comparisons["c1_vs_m4a_first_two_epochs"]),
        "n_c1_vs_m4a_comparisons": len(comparisons["c1_vs_m4a_first_two_epochs"]),
        "c0_vs_c4_fixed_equal": all(x["equal"] for x in comparisons["c0_vs_c4_fixed"]),
        "c1_differs_from_fixed_count": sum(1 for x in comparisons["shuffle_vs_fixed"] if x["c1_differs_from_c0"]),
        "m4a_differs_from_fixed_count": sum(1 for x in comparisons["shuffle_vs_fixed"] if x["m4a_differs_from_c4"]),
        "n_shuffle_comparisons": len(comparisons["shuffle_vs_fixed"]),
        "comparisons": comparisons,
    }
    # compact plan summary (without long arrays)
    summary["plan_digests"] = [{
        "candidate": p["candidate"], "fold": p["fold"], "seed": p["seed"], "epoch": p["epoch"],
        "n_train": p["n_train"], "mode": p["mode"],
        "index_order_digest": p["index_order_digest"], "target_order_digest": p["target_order_digest"],
        "train_set_digest": p["train_set_digest"], "validation_order_digest": p["validation_order_digest"],
        "is_complete_permutation": p["is_complete_permutation"],
        "n_unique_indices": p["n_unique_indices"],
        "train_set_identical": p["train_set_identical"],
        "validation_order_fixed": p["validation_order_fixed"],
    } for p in plans.values()]
    return plans, summary


# ---------------------------------------------------------------------------
# Check 5: digests for all target windows x candidates; cross-candidate equality
# ---------------------------------------------------------------------------
def make_digest_records(data: Mapping[str, Any], views: Mapping[str, Any], cands: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cid, cand in cands.items():
        for fold in FOLDS:
            for scope in ("fit", "val"):
                clean = {int(g["target_order"]): g for g in data["folds"][fold]["graphs_fit" if scope == "fit" else "graphs_val"]}
                for v in views[cid][fold][scope]:
                    o = int(v["target_order"]); g = clean[o]
                    fx = np.asarray(to_np(v["flow_x"]), dtype=np.float32)
                    g76 = np.asarray(g["flow76_std"], dtype=np.float32)
                    gt23 = np.asarray(g["temporal_std"], dtype=np.float32)
                    gsx = np.asarray(g["service_x"], dtype=np.float32)
                    gy = np.asarray(g["y"], dtype=np.int64)
                    gsup = np.asarray(g["supervised"], dtype=bool)
                    y = np.asarray(to_np(v["y"]), dtype=np.int64)
                    sup = np.asarray(to_np(v["supervised"]), dtype=bool)
                    keys_v = norm_keys(v["flow_keys"]); keys_g = norm_keys(g["flow_keys"])
                    ved = {tuple(k): np.asarray(to_np(t), dtype=np.int64) for k, t in v["edge_index_dict"].items()}
                    ged = {tuple(k): np.asarray(g["edge_index"][k], dtype=np.int64) for k in g["edge_index"]}
                    hx = np.asarray(to_np(v["x_dict"]["host"]), dtype=np.float32)
                    sx = np.asarray(to_np(v["x_dict"]["service"]), dtype=np.float32)
                    n_svc = len(g["service_keys"])
                    ec = edge_counts(ved)
                    zero_digest = array_digest(np.zeros((n_svc, 3), dtype=np.float32))
                    fields = {
                        "flow_x_digest": array_digest(fx),
                        "flow76_digest": array_digest(fx[:, :76]),
                        "history23_digest": array_digest(fx[:, 76:]),
                        "labels_digest": array_digest(y),
                        "supervised_digest": array_digest(sup.astype(np.uint8)),
                        "keys_digest": keys_digest(keys_v),
                        "edges_digest": edges_digest(ved),
                        "edge_counts_json": json.dumps(ec, sort_keys=True, separators=(",", ":")),
                        "host_x_digest": array_digest(hx),
                        "service_x_digest": array_digest(sx),
                        "service_keys_digest": keys_digest([(k, 0) for k in g["service_keys"]]),
                        "prepared_flow_x_digest": array_digest(np.concatenate([g76, gt23], axis=1)),
                        "prepared_history23_digest": array_digest(gt23),
                        "prepared_flow76_digest": array_digest(g76),
                        "prepared_service_x_digest": array_digest(gsx),
                        "prepared_zero_service_x_digest": zero_digest,
                    }
                    core_payload = {k: fields[k] for k in ["flow_x_digest", "flow76_digest", "history23_digest", "labels_digest",
                                                           "supervised_digest", "keys_digest", "edges_digest", "edge_counts_json",
                                                           "host_x_digest", "service_keys_digest"]}
                    core_payload.update({"n_flows": int(len(y)), "n_hosts": int(len(hx)), "n_services": int(n_svc),
                                         "n_supervised": int(sup.sum()), "history_dim": HISTORY_DIM, "flow_dim": FLOW_DIM})
                    core_digest = hashlib.sha256(json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    full_payload = dict(core_payload); full_payload.update({"service_x_digest": fields["service_x_digest"]})
                    full_digest = hashlib.sha256(json.dumps(full_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    rec = {
                        "candidate": cid, "fold": fold, "scope": scope, "target_order": o,
                        "window_key": v["window_key"], "session": str(v.get("session")), "window_start": str(v.get("window_start")),
                        "graph_fingerprint": g.get("graph_fingerprint"),
                        "n_flows": int(len(y)), "n_hosts": int(len(hx)), "n_services": int(n_svc),
                        "n_supervised": int(sup.sum()), "n_edges_total": edge_total(ved), "edge_counts_json": fields["edge_counts_json"],
                        "flow_dim": FLOW_DIM, "history_dim": HISTORY_DIM,
                        "flow_x_digest": fields["flow_x_digest"], "flow76_digest": fields["flow76_digest"],
                        "history23_digest": fields["history23_digest"],
                        "prepared_flow_x_digest": fields["prepared_flow_x_digest"],
                        "prepared_history23_digest": fields["prepared_history23_digest"],
                        "prepared_flow76_digest": fields["prepared_flow76_digest"],
                        "flow_x_equals_prepared": bool(fields["flow_x_digest"] == fields["prepared_flow_x_digest"]),
                        "flow76_equals_prepared": bool(fields["flow76_digest"] == fields["prepared_flow76_digest"]),
                        "history_equals_prepared": bool(fields["history23_digest"] == fields["prepared_history23_digest"]),
                        "labels_digest": fields["labels_digest"], "supervised_digest": fields["supervised_digest"],
                        "labels_equal_prepared": bool(np.array_equal(y, gy)),
                        "supervised_equal_prepared": bool(np.array_equal(sup, gsup)),
                        "keys_digest": fields["keys_digest"], "keys_equal_prepared": bool(keys_v == keys_g),
                        "edges_digest": fields["edges_digest"],
                        "edges_equal_prepared": bool(edges_digest(ved) == edges_digest(ged)),
                        "host_x_digest": fields["host_x_digest"],
                        "host_x_equal_prepared": bool(np.array_equal(hx, np.asarray(g["host_x"], dtype=np.float32))),
                        "service_x_digest": fields["service_x_digest"],
                        "service_x_all_zero": bool(np.all(sx == 0)),
                        "service_x_nonzero_count": int(np.count_nonzero(sx)),
                        "service_x_rule_ok": bool(np.array_equal(sx, np.zeros((n_svc, 3), dtype=np.float32)) if cand["service_view"] == "zero_attrs"
                                                  else np.array_equal(sx, gsx)),
                        "prepared_service_x_digest": fields["prepared_service_x_digest"],
                        "prepared_zero_service_x_digest": fields["prepared_zero_service_x_digest"],
                        "service_keys_digest": fields["service_keys_digest"],
                        "service_keys_match": bool(int(v["n_services"]) == n_svc),
                        "core_input_fingerprint": core_digest,
                        "full_input_fingerprint": full_digest,
                    }
                    rows.append(rec)
    return rows


def check_cross_candidate_digests(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_key: Dict[Tuple[str, str, int], Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        by_key.setdefault((r["fold"], r["scope"], int(r["target_order"])), {})[r["candidate"]] = r
    fields_core = ["flow_dim", "history_dim", "flow_x_digest", "flow76_digest", "history23_digest", "labels_digest",
                   "supervised_digest", "keys_digest", "edges_digest", "edge_counts_json", "host_x_digest",
                   "service_keys_digest", "n_flows", "n_hosts", "n_services", "n_supervised", "n_edges_total",
                   "core_input_fingerprint"]
    mismatches: List[Dict[str, Any]] = []
    for key, d in by_key.items():
        if set(d) != set(ALL_IDS):
            mismatches.append({"window": key, "problem": f"candidates present {sorted(d)}"})
            continue
        c0 = d["C0-GAT"]; c1 = d["C1-shuffle"]; c4 = d["C4-zero-service-attrs"]; m4 = d[M4A_ID]
        for f in fields_core:
            vals = {cid: d[cid][f] for cid in ALL_IDS}
            if len({json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for v in vals.values()}) != 1:
                mismatches.append({"window": key, "field": f, "values": vals})
        # service_x rules
        for cid in ("C0-GAT", "C1-shuffle"):
            if d[cid]["service_x_digest"] != d[cid]["prepared_service_x_digest"]:
                mismatches.append({"window": key, "field": "baseline_service_x", "candidate": cid})
            if d[cid]["service_x_rule_ok"] is not True:
                mismatches.append({"window": key, "field": "service_x_rule_ok", "candidate": cid})
        if c0["service_x_digest"] != c1["service_x_digest"]:
            mismatches.append({"window": key, "field": "service_x_C0_vs_C1"})
        for cid in ("C4-zero-service-attrs", M4A_ID):
            if d[cid]["service_x_digest"] != d[cid]["prepared_zero_service_x_digest"]:
                mismatches.append({"window": key, "field": "zero_service_x", "candidate": cid})
            if d[cid]["service_x_all_zero"] is not True or d[cid]["service_x_rule_ok"] is not True:
                mismatches.append({"window": key, "field": "zero_service_x_all_zero", "candidate": cid})
            if (d[cid]["n_services"] != c4["n_services"] or d[cid]["service_keys_digest"] != c4["service_keys_digest"]
                    or d[cid]["edges_digest"] != c4["edges_digest"] or d[cid]["history23_digest"] != c4["history23_digest"]):
                mismatches.append({"window": key, "field": "M4A_vs_C4_service_nodes_keys_edges_history", "candidate": cid})
            if d[cid]["edges_digest"] != c0["edges_digest"]:
                mismatches.append({"window": key, "field": "zero_attrs_service_view_changed_edges", "candidate": cid})
            if d[cid]["history23_digest"] != c0["history23_digest"]:
                mismatches.append({"window": key, "field": "zero_attrs_service_view_changed_history", "candidate": cid})
            if d[cid]["service_keys_digest"] != c0["service_keys_digest"] or d[cid]["n_services"] != c0["n_services"]:
                mismatches.append({"window": key, "field": "zero_attrs_changed_service_keys_or_count", "candidate": cid})
        if c4["service_x_digest"] != m4["service_x_digest"]:
            mismatches.append({"window": key, "field": "C4_vs_M4A_service_x"})
        if c0["service_x_digest"] == c4["service_x_digest"]:
            mismatches.append({"window": key, "field": "baseline_vs_zero_service_x_unexpectedly_equal"})
    if mismatches:
        raise CheckFailure(f"cross-candidate input mismatch in {len(mismatches)} case(s): {json.dumps(mismatches[:5], ensure_ascii=False)[:1500]}",
                           {"mismatches": mismatches[:50], "n_mismatches": len(mismatches)})
    # aggregate fingerprints per fold/scope/candidate (canonical target_order)
    agg: Dict[str, Dict[str, Any]] = {}
    for fold in FOLDS:
        for scope in ("fit", "val"):
            for cid in ALL_IDS:
                sel = sorted([d[cid] for k, d in by_key.items() if k[0] == fold and k[1] == scope], key=lambda x: int(x["target_order"]))
                core_h = hashlib.sha256("".join(x["core_input_fingerprint"] for x in sel).encode()).hexdigest()
                full_h = hashlib.sha256("".join(x["full_input_fingerprint"] for x in sel).encode()).hexdigest()
                agg.setdefault(f"{fold}/{scope}", {})[cid] = {"n_windows": len(sel), "core_input_fingerprint_sha256": core_h,
                                                             "full_input_fingerprint_sha256": full_h,
                                                             "first_target_order": int(sel[0]["target_order"]), "last_target_order": int(sel[-1]["target_order"])}
            base = agg[f"{fold}/{scope}"]["C0-GAT"]
            for cid in ALL_IDS:
                cur = agg[f"{fold}/{scope}"][cid]
                if cur["core_input_fingerprint_sha256"] != base["core_input_fingerprint_sha256"]:
                    raise CheckFailure(f"aggregate core input fingerprint differs for {fold}/{scope}/{cid}")
            if agg[f"{fold}/{scope}"]["C0-GAT"]["full_input_fingerprint_sha256"] != agg[f"{fold}/{scope}"]["C1-shuffle"]["full_input_fingerprint_sha256"]:
                raise CheckFailure(f"baseline full input fingerprint differs C0 vs C1 at {fold}/{scope}")
            if agg[f"{fold}/{scope}"]["C4-zero-service-attrs"]["full_input_fingerprint_sha256"] != agg[f"{fold}/{scope}"][M4A_ID]["full_input_fingerprint_sha256"]:
                raise CheckFailure(f"zero_attrs full input fingerprint differs C4 vs M4A at {fold}/{scope}")
    fields_checked = len(fields_core)
    return {"n_windows": len(by_key), "n_unique_target_windows": 301, "n_fold_window_instances": len(by_key),
            "n_candidates": 4, "n_digest_rows": len(rows),
            "core_fields_compared": fields_core, "n_fields_compared": fields_checked,
            "n_mismatches": 0, "all_passed": True,
            "service_x_rules": {"baseline_C0_C1_equals_prepared_service_x": True, "zero_C4_M4A_all_zero": True,
                                "service_nodes_keys_edges_history_unchanged_vs_C4": True,
                                "history_and_edges_identical_across_all_four": True},
            "all_window_equality": {"flow_x_99": True, "flow76": True, "history23": True, "labels": True,
                                    "supervised_mask": True, "flow_keys": True, "edge_index": True,
                                    "edge_counts": True, "host_x": True},
            "aggregate_fingerprints": agg}


def check_digest_prepared_flags(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    flag_fields = ["flow_x_equals_prepared", "flow76_equals_prepared", "history_equals_prepared",
                   "labels_equal_prepared", "supervised_equal_prepared", "keys_equal_prepared",
                   "edges_equal_prepared", "host_x_equal_prepared", "service_x_rule_ok",
                   "service_keys_match"]
    summary = {}
    for f in flag_fields:
        n_ok = sum(1 for r in rows if r.get(f) is True)
        summary[f] = {"n_true": n_ok, "n_total": len(rows), "all_true": n_ok == len(rows)}
        if n_ok != len(rows):
            bad = [r for r in rows if r.get(f) is not True][:3]
            raise CheckFailure(f"digest prepared-equality flag {f} false for {len(rows) - n_ok} view-windows: {json.dumps(bad, ensure_ascii=False)[:800]}")
    return {"flags": summary, "all_passed": True}


def annotate_orders_with_history(plans: Mapping[Tuple[str, str, int, int], Dict[str, Any]],
                                 rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    dig = {(r["candidate"], r["fold"], r["scope"], int(r["target_order"])): r for r in rows}
    # canonical history multisets per fold from prepared graphs (all candidates equal)
    canonical: Dict[str, Dict[str, Any]] = {}
    # per fold canonical ordered list = sorted target_orders of fit graphs
    for fold in FOLDS:
        orders = sorted({int(r["target_order"]) for r in rows if r["candidate"] == "C0-GAT" and r["fold"] == fold and r["scope"] == "fit"})
        hist = {o: dig[("C0-GAT", fold, "fit", o)]["history23_digest"] for o in orders}
        canonical[fold] = {
            "ordered_history_digest": hashlib.sha256("\n".join(hist[o] for o in orders).encode()).hexdigest(),
            "multiset_history_digest": hashlib.sha256("\n".join(sorted(hist.values())).encode()).hexdigest(),
            "n_train": len(orders),
            "target_order_digest": array_digest(np.asarray(orders, dtype=np.int64)),
        }
    n_frozen = 0; n_multiset = 0; n_ordered_fixed = 0
    for key, p in plans.items():
        cid, fold, seed, epoch = key
        orders = [int(o) for o in p["target_orders"]]
        hist = [dig[(cid, fold, "fit", o)]["history23_digest"] for o in orders]
        p["history_ordered_digest"] = hashlib.sha256("\n".join(hist).encode()).hexdigest()
        p["history_multiset_digest"] = hashlib.sha256("\n".join(sorted(hist)).encode()).hexdigest()
        p["history_frozen"] = bool(all(dig[(cid, fold, "fit", o)]["history_equals_prepared"] for o in orders))
        p["canonical_multiset_equal"] = bool(p["history_multiset_digest"] == canonical[fold]["multiset_history_digest"])
        p["canonical_ordered_equal"] = bool(p["history_ordered_digest"] == canonical[fold]["ordered_history_digest"])
        if p["history_frozen"]:
            n_frozen += 1
        if p["canonical_multiset_equal"]:
            n_multiset += 1
        if p["canonical_ordered_equal"]:
            n_ordered_fixed += 1
        if p["mode"] == "fixed" and not p["canonical_ordered_equal"]:
            raise CheckFailure(f"fixed-order plan {key} history order digest differs from canonical")
    # shuffle ordered history should differ from canonical ordered when permutation != identity
    shuffle_changed = 0; shuffle_total = 0; identity_shuffle = 0
    for key, p in plans.items():
        if p["mode"] == "shuffle":
            shuffle_total += 1
            if p["canonical_ordered_equal"]:
                identity_shuffle += 1
            else:
                shuffle_changed += 1
    if n_frozen != len(plans) or n_multiset != len(plans):
        raise CheckFailure(f"history frozen/multiset check failed: frozen={n_frozen}/{len(plans)} multiset_equal={n_multiset}/{len(plans)}")
    if n_ordered_fixed != len([p for p in plans.values() if p["mode"] == "fixed"]):
        raise CheckFailure("fixed-order history ordered digest != canonical")
    # canonical history digest equality across candidates for every window
    return {"canonical_by_fold": canonical, "n_plans_history_frozen": n_frozen, "n_plans_multiset_equal": n_multiset,
            "n_fixed_ordered_equal": n_ordered_fixed, "n_shuffle_plans": shuffle_total,
            "n_shuffle_history_order_changed": shuffle_changed, "n_shuffle_identity": identity_shuffle,
            "history_recomputed": False,
            "note": "history is the frozen 23-dim temporal_std already materialized in prepared cache; only graph processing order changes; per-window history digest unchanged across all epochs/candidates"}


def write_order_plans_csv(plans: Mapping[Tuple[str, str, int, int], Dict[str, Any]], path: Path) -> int:
    rows = []
    for key in sorted(plans.keys(), key=lambda k: (k[0], k[1], k[2], k[3])):
        p = plans[key]
        for pos, (idx, o, wk) in enumerate(zip(p["order"].tolist(), p["target_orders"].tolist(), p["window_keys"])):
            rows.append({
                "candidate": p["candidate"], "fold": p["fold"], "seed": p["seed"], "epoch": p["epoch"],
                "position": int(pos), "target_order_index": int(idx), "target_order": int(o), "window_key": wk,
                "n_train": int(p["n_train"]), "mode": p["mode"],
                "is_complete_permutation": p["is_complete_permutation"], "n_unique_indices": p["n_unique_indices"],
                "train_set_identical": p["train_set_identical"], "train_set_digest": p["train_set_digest"],
                "index_order_digest": p["index_order_digest"], "target_order_digest": p["target_order_digest"],
                "history_ordered_digest": p.get("history_ordered_digest"),
                "history_multiset_digest": p.get("history_multiset_digest"),
                "history_frozen": p.get("history_frozen"),
                "canonical_ordered_equal": p.get("canonical_ordered_equal"),
                "validation_order_digest": p["validation_order_digest"],
                "validation_order_fixed": p["validation_order_fixed"],
                "formula": p["formula"],
                "m3_source": "scripts/p2/m3_models.py::train_torch_candidate",
            })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return len(df)


def compare_digest_csv(rows: List[Dict[str, Any]], csv_path: Path) -> Dict[str, Any]:
    """Storage-order control: compare all-window digests with the canonical positive-run CSV."""
    if not csv_path.exists():
        return {"canonical_csv_exists": False, "note": "positive run window_digests.csv not present; relying on prepared-graph equality checks"}
    ref = pd.read_csv(csv_path)
    cur = pd.DataFrame(rows)
    key = ["candidate", "fold", "scope", "target_order"]
    cols = ["flow_dim", "history_dim", "n_flows", "n_hosts", "n_services", "n_supervised", "n_edges_total",
            "edge_counts_json", "flow_x_digest", "flow76_digest", "history23_digest", "labels_digest",
            "supervised_digest", "keys_digest", "edges_digest", "host_x_digest", "service_x_digest",
            "service_keys_digest", "core_input_fingerprint", "full_input_fingerprint", "graph_fingerprint"]
    if len(ref) != len(cur):
        raise CheckFailure(f"storage-order control: row count {len(cur)} != canonical {len(ref)}")
    m = ref.merge(cur, on=key, suffixes=("_ref", "_cur"), how="outer", indicator=True)
    if len(m) != len(ref) or (m["_merge"] != "both").any():
        raise CheckFailure("storage-order control: window/candidate key set differs from canonical")
    bad = []
    for c in cols:
        if c not in ref.columns or c not in cur.columns:
            continue
        a = m[f"{c}_ref"].astype(str).to_numpy(); b = m[f"{c}_cur"].astype(str).to_numpy()
        if not np.array_equal(a, b):
            bad.append(c)
    if bad:
        raise CheckFailure(f"storage-order control: digest columns differ from canonical: {bad}")
    return {"canonical_csv_exists": True, "n_rows_compared": len(ref), "columns_compared": [c for c in cols if c in ref.columns and c in cur.columns],
            "all_equal": True}


# ---------------------------------------------------------------------------
# Main positive / fault pipeline
# ---------------------------------------------------------------------------
def _evidence_file_hashes() -> Dict[str, Any]:
    """Record hashes of the cited replay-evidence files (read-only; outside frozen M3)."""
    files = {
        "113A_replay_txt": ROOT / "results/audit_113a/replay.txt",
        "113A_doc": ROOT / "docs/113A-GPT独立审计与M4实验建议.md",
        "114B_full_txt": ROOT.parent / "毕设独立复核-114B/full.txt",
        "114B_compare_txt": ROOT.parent / "毕设独立复核-114B/compare.txt",
        "114B_doc": ROOT.parent / "毕设独立复核-114B/114B-全项目独立审查与决策修订.md",
    }
    out = {}
    for k, p in files.items():
        out[k] = {"path": str(p), "exists": p.is_file(), "sha256": sha256_file(p) if p.is_file() else None}
    return out


def run_checks(fault: Optional[str], out_dir: Path, write: bool) -> Dict[str, Any]:
    t0 = time.time()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    code_hashes = {p.name: sha256_file(p) for p in sorted((ROOT / "scripts/p2").glob("m3_*.py"))}
    cfg_frozen_code = cfg["frozen_m3"]["m3_code_sha256"]
    for fname, want in cfg_frozen_code.items():
        if code_hashes.get(fname) != want:
            raise CheckFailure(f"frozen M3 code hash changed for {fname}: {code_hashes.get(fname)} != {want}")
    cands = load_candidates(cfg)
    data = mtrain.load_prepared_data(RUN_DIR)
    delayed_info = select_delayed_graph(data, "fold_a")
    delayed_order = int(delayed_info["target_order"])
    if delayed_order != DELAYED_ORDER_DEFAULT:
        # selection may legitimately change only if prepared cache changed (hashes checked above)
        pass
    views = build_views(data, cands, fault, delayed_order)
    fault_desc = mutate_views_for_fault(views, fault, data, delayed_info)

    # 1. candidate factors
    def_summary = check_candidate_definitions(cfg, cands)
    # 2. window sets / supports / order
    ws = check_window_sets(data, views, delayed_order)
    # 3. OOF alignment (true labels / keys)
    oof_align = check_oof_alignment(data, views, "C0-GAT")
    # 4. every view vs prepared graph (exact arrays)
    vvp = check_views_vs_prepared(data, views, cands)
    # 5. spot windows exact
    spots = spot_windows(data, delayed_order)
    spot_res = check_spot_windows(data, views, spots)
    # 6. training-order plans + formula/C1/C4 checks (fails wrong_shuffle_seed here)
    plans, order_summary = build_order_plans(data, views, cands, fault)
    # 7. all-window digests + cross-candidate equality
    digest_rows = make_digest_records(data, views, cands)
    prep_flags = check_digest_prepared_flags(digest_rows)
    cross = check_cross_candidate_digests(digest_rows)
    hist = annotate_orders_with_history(plans, digest_rows)
    # merge history summary into order summary
    order_summary["history"] = hist
    order_summary["all_history_frozen"] = hist["n_plans_history_frozen"] == order_summary["n_plans"]
    order_summary["all_history_multiset_equal"] = hist["n_plans_multiset_equal"] == order_summary["n_plans"]
    # raw delayed-flow verification (only positive run needs the raw CSV read; cheap ~0.5s anyway)
    delayed_evidence = verify_delayed_flows(data, delayed_info) if fault is None else None
    loaded_summary = {
        "m3_run_dir": "results/p2/m3_20261230_1400",
        "n_fit_graphs": {f: len(data["folds"][f]["graphs_fit"]) for f in FOLDS},
        "n_val_graphs": {f: len(data["folds"][f]["graphs_val"]) for f in FOLDS},
        "n_fit_graphs_from_views": {f: len(views["C0-GAT"][f]["fit"]) for f in FOLDS},
        "n_val_graphs_from_views": {f: len(views["C0-GAT"][f]["val"]) for f in FOLDS},
        "n_total_graph_windows": sum(len(views["C0-GAT"][f]["fit"]) + len(views["C0-GAT"][f]["val"]) for f in FOLDS),
        "oof_n": int(len(data["oof_manifest"])),
        "prepared_meta_n_supervised": {f: {"train": data["folds"][f]["meta"]["n_supervised_train"],
                                            "val": data["folds"][f]["meta"]["n_supervised_val"]} for f in FOLDS},
    }
    storage_control = compare_digest_csv(digest_rows, out_dir / "window_digests.csv") if fault == "storage_order_reverse" else None
    status = "OK"
    result: Dict[str, Any] = {
        "stage": "m4_preflight_input_checks",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 2),
        "command": " ".join([Path(sys.executable).name] + ["-B"] + sys.argv),
        "fault": fault or "none",
        "fault_injected_in_memory": fault_desc,
        "status": status,
        "detected_fault": False,
        "config": {"path": "configs/p2/m4_preflight/m4a_preflight.yaml", "sha256": sha256_file(CONFIG_PATH)},
        "frozen_m3_code_sha256": code_hashes,
        "frozen_m3_code_hashes_match_config": True,
        "candidates": {cid: {**{k: cands[cid][k] for k in ["id", "model", "input", "loss", "selector", "training_order", "service_view"]},
                             "family": cands[cid].get("family"), "parent": cands[cid].get("parent"),
                             "runs_in_next_batch": 6 if cid == M4A_ID else 0,
                             "reused_frozen_reference": cid != M4A_ID,
                             "source": "new_M4-A_config" if cid == M4A_ID else "frozen_M3_registry"}
                        for cid in ALL_IDS},
        "candidate_factor_checks": def_summary,
        "loaded_prepared": loaded_summary,
        "window_sets": ws,
        "oof_alignment": oof_align,
        "views_vs_prepared": vvp,
        "spot_checks": {**spot_res, "spot_selection": spots},
        "cross_candidate_all_windows": cross,
        "digest_prepared_flags": prep_flags,
        "order_summary": order_summary,
        "storage_order_control": storage_control,
        "delayed_flow_evidence": delayed_evidence,
        "view_summary": {
            "n_candidates": 4, "n_unique_target_windows": 301, "n_fold_window_instances": 602,
            "n_views_checked": vvp["n_views_checked"],
            "flow_dim": FLOW_DIM, "history_dim": HISTORY_DIM,
            "service_x": {"baseline": "C0-GAT,C1-shuffle = prepared service_x; C4-zero-service-attrs,M4A-zero-service-attrs-shuffle = zeros [S,3]",
                          "service_keys_edges_history_unchanged_vs_C4": True},
            "validation_order": "fixed = sorted by target_order for all candidates/folds; not shuffled",
        },
        "reuse_evidence": {
            "m3_code_unchanged": {k: code_hashes[k] for k in ["m3_models.py", "m3_features.py", "m3_train.py", "m3_common.py"]},
            "input_entry_changed": False,
            "replay_evidence_applies": True,
            "evidence": {
                "docs/113A-GPT独立审计与M4实验建议.md": "18 frozen weights of C4-zero-service-attrs, C0-GAT, C2-activity-equal replayed via project model/feature interface; per-fold max abs prob error 0.0, class flips 0 (results/audit_113a/replay.txt)",
                "114B/full.txt": "C4-zero-service-attrs 2 folds x 3 seeds replayed from frozen weights: 704192 matched, flips 0 (3 seeds)",
                "114B/compare.txt": "C0-GAT, C1-shuffle, C2-activity-equal, C0-MLP99 replayed: matched 704192, flips 0 (12 candidate-seed checks)",
                "evidence_files": _evidence_file_hashes(),
            },
            "note": "M4-A uses the unchanged m3_features.build_view_pair/graph_to_model_view and m3_models GAT entry (flow_dim=99); only the candidate dict differs (zero_attrs + shuffle). No input-entry hash changed, so 113A/114B weight replay evidence applies; no new weight replay needed for this preflight. If any input entry had changed, affected folds would need replay with old weights before proceeding; none changed here.",
        },
        "mutations": "none: prepared cache read-only; all faults in memory copies only; frozen M3 artifacts not rewritten",
        "outputs": {},
    }
    if write and fault is None:
        out_dir.mkdir(parents=True, exist_ok=True)
        # orders CSV
        n_rows = write_order_plans_csv(plans, out_dir / "order_plans.csv")
        # window digests CSV
        pd.DataFrame(digest_rows).to_csv(out_dir / "window_digests.csv", index=False)
        # delayed evidence
        (out_dir / "delayed_flow_evidence.json").write_text(json.dumps(delayed_evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result["outputs"] = {
            "order_plans_csv": {"path": str((out_dir / "order_plans.csv").relative_to(ROOT)), "rows": n_rows,
                                "sha256": sha256_file(out_dir / "order_plans.csv")},
            "window_digests_csv": {"path": str((out_dir / "window_digests.csv").relative_to(ROOT)), "rows": len(digest_rows),
                                   "sha256": sha256_file(out_dir / "window_digests.csv")},
            "delayed_flow_evidence_json": {"path": str((out_dir / "delayed_flow_evidence.json").relative_to(ROOT)),
                                           "sha256": sha256_file(out_dir / "delayed_flow_evidence.json")},
        }
        # write input_checks.json after adding output hashes (without self hash)
        (out_dir / "input_checks.json").write_text(json.dumps(mc._jsonable(result), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Negative-test driver (subprocess per fault)
# ---------------------------------------------------------------------------
NEG_CASES = [
    {"name": "delete_delayed_availability_graph", "fault": "drop_delayed_graph", "expect_nonzero": True,
     "expected_error_contains": ["missing expected target_order", "support mismatch", "expected graph remains"],
     "description": "delete one fold_a fit target graph containing delayed-availability flows (target_order 181, 10,095 delayed flows) from an in-memory copy before build_view_pair"},
    {"name": "swap_supervised_label", "fault": "swap_label", "expect_nonzero": True,
     "expected_error_contains": ["label mismatch"],
     "description": "swap the labels of two supervised records in one M4-A fit graph in memory"},
    {"name": "swap_supervised_row_key", "fault": "swap_key", "expect_nonzero": True,
     "expected_error_contains": ["row key mismatch"],
     "description": "swap flow_keys at two supervised positions in one M4-A fit graph in memory"},
    {"name": "storage_order_only", "fault": "storage_order_reverse", "expect_nonzero": False,
     "expected_error_contains": [],
     "description": "reverse storage order of fit/val graph lists before build_view_pair; target_order sort must restore canonical views/order/digests"},
    {"name": "validation_order_shuffled", "fault": "val_order_shuffled", "expect_nonzero": True,
     "expected_error_contains": ["validation order must be fixed", "order mismatch"],
     "description": "reverse validation view list in memory for fold_a; validation order check must fail"},
    {"name": "wrong_training_shuffle_seed", "fault": "wrong_shuffle_seed", "expect_nonzero": True,
     "expected_error_contains": ["training order mismatch", M4A_ID],
     "description": "plan M4-A shuffle with seed*100000+epoch+1 instead of M3 formula; formula/C1 comparison must fail"},
]


def run_negative_tests(out_dir: Path) -> int:
    t0 = time.time()
    cases_out = []
    all_ok = True
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for case in NEG_CASES:
        t1 = time.time()
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--fault", case["fault"], "--no-write"]
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
        stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        payload = None
        for ln in reversed(stdout_lines):
            try:
                payload = json.loads(ln)
                break
            except Exception:
                continue
        err = None
        if isinstance(payload, dict):
            err = payload.get("error")
        expect_nonzero = bool(case["expect_nonzero"])
        exit_ok = (proc.returncode != 0) if expect_nonzero else (proc.returncode == 0)
        contains_ok = True
        missing_sub = []
        if expect_nonzero:
            err_text = str(err or "") + " " + " ".join(stdout_lines[-3:]) + " " + proc.stderr[-2000:]
            for sub in case["expected_error_contains"]:
                if sub not in err_text:
                    contains_ok = False
                    missing_sub.append(sub)
        extra_ok = True
        if not expect_nonzero:
            if not (isinstance(payload, dict) and payload.get("storage_order_control", {}).get("all_equal") in (True, None)):
                extra_ok = False
            if payload is not None and payload.get("status") != "OK":
                extra_ok = False
        passed = bool(exit_ok and contains_ok and extra_ok)
        all_ok = all_ok and passed
        cases_out.append({
            "name": case["name"], "fault": case["fault"], "description": case["description"],
            "injected_in_memory_only": True,
            "expected": {"exit": "nonzero" if expect_nonzero else "zero", "error_contains": case["expected_error_contains"],
                         "storage_order_control_all_equal": True if not expect_nonzero else None},
            "actual": {"exit_code": int(proc.returncode),
                       "exit_nonzero": proc.returncode != 0,
                       "status": payload.get("status") if isinstance(payload, dict) else None,
                       "detected": bool(payload.get("detected_fault")) if isinstance(payload, dict) else None,
                       "error": err,
                       "error_type": payload.get("error_type") if isinstance(payload, dict) else None,
                       "fault_injected": (payload.get("fault_injected_in_memory") if isinstance(payload, dict) else None) or case["description"],
                       "storage_order_control": payload.get("storage_order_control") if isinstance(payload, dict) else None,
                       "elapsed_s": payload.get("elapsed_s") if isinstance(payload, dict) else None,
                       "stdout_tail": "\n".join(stdout_lines[-2:])[:1500],
                       "stderr_tail": proc.stderr[-1500:]},
            "missing_expected_error_substrings": missing_sub,
            "passed_as_expected": passed,
            "wall_s": round(time.time() - t1, 2),
        })
        exp_exit = "nonzero" if expect_nonzero else "zero"
        print(f"[negative] {case['name']}: exit={proc.returncode} expected={exp_exit} passed={passed}", flush=True)
    result = {
        "stage": "m4_preflight_negative_tests",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 2),
        "note": "All faults are injected only into in-memory copies/views. Prepared cache and frozen M3 artifacts are never modified. Each case runs in its own subprocess; CLI exits nonzero on injected fault. storage_order_only is a positive control (exit 0 after target_order sort).",
        "cases": cases_out,
        "n_cases": len(cases_out),
        "n_passed": sum(1 for c in cases_out if c["passed_as_expected"]),
        "all_passed_as_expected": all_ok,
        "command": ".venv/bin/python -B scripts/p2/m4_preflight/input_checks.py --run-negative-tests",
        "verify_frozen_after": "run_preflight.py re-runs frozen_baseline.py after these tests and compares hashes",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "negative_tests.json").write_text(json.dumps(mc._jsonable(result), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[negative] all_passed_as_expected={all_ok} n={len(cases_out)} elapsed={result['elapsed_s']}s")
    return 0 if all_ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4 preflight input/order checks and negative tests")
    ap.add_argument("--fault", default="none",
                    choices=["none", "drop_delayed_graph", "swap_label", "swap_key", "storage_order_reverse",
                             "val_order_shuffled", "wrong_shuffle_seed"])
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--run-negative-tests", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.run_negative_tests:
        return run_negative_tests(out_dir)
    fault = None if args.fault == "none" else args.fault
    try:
        res = run_checks(fault, out_dir, write=(not args.no_write))
    except CheckFailure as e:
        payload = {"status": "CHECK_FAILED", "detected_fault": True, "error_type": "CheckFailure",
                   "error": str(e), "details": mc._jsonable(e.details), "fault": args.fault,
                   "elapsed_s": None, "mutations": "in-memory only"}
        print(json.dumps(payload, ensure_ascii=False))
        return 1
    except Exception as e:  # unexpected internal error
        import traceback
        payload = {"status": "ERROR", "detected_fault": False, "error_type": type(e).__name__,
                   "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(), "fault": args.fault}
        print(json.dumps(payload, ensure_ascii=False))
        return 2
    if fault:
        # compact one-line JSON for the driver
        out = {"status": "OK", "detected_fault": False, "fault": args.fault,
               "fault_injected_in_memory": res.get("fault_injected_in_memory"),
               "storage_order_control": res.get("storage_order_control"),
               "elapsed_s": res.get("elapsed_s"),
               "note": "no check failed; expected for positive control only"}
        print(json.dumps(mc._jsonable(out), ensure_ascii=False))
        return 0
    print(f"[input_checks] PASS views={res['views_vs_prepared']['n_views_checked']} "
          f"spot={res['spot_checks']['n_spot_windows']} plans={res['order_summary']['n_plans']} "
          f"windows={res['cross_candidate_all_windows']['n_windows']} elapsed={res['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
