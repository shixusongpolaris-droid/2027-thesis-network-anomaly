#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 time-precision sensitivity v2 (docs/111 strict target-window fix).

Same three within-minute start assumptions as v1 (minute_start 0s,
minute_mid +30s, minute_end 59.999999s), rerun through the *strict v2*
target-window generator so that every supervised availability window is
covered by a graph built from all strictly visible flows in that window.

Preserves v1 run 1134, v1 strict run 1127 and v1 code/config/tests untouched.
New canonical output goes to a fresh ``results/p2/time_precision_v2_<run_id>/``.

What this script checks and reports
-----------------------------------
* Raw timestamp precision: all valid observation timestamps are minute-only;
  exact seconds cannot be recovered; rounding rule unknown (same facts as v1).
* Availability sensitivity counts: recomputed independently; expected
  unchanged from v1 (same raw layer, offsets and availability rule).
* Strict v2 coverage: target windows by split for each variant
  (minute_start 144/49/110; minute_mid 150/53/114; minute_end 150/52/113),
  target-window graph rows, missing_flow_count=0 (v1 minute_start gap 19,348),
  supervision missing/extra/duplicate/cross_partition=0, supervised node count
  equals strict scored count, prediction key manifest row count.
* v1 vs v2 fit: temporal 23 and flow76 are expected bit-identical to v1
  (same 201,051 etc. train rows/features); host/service are refit on v2 target
  training graphs (144 train windows at minute_start) and reported with old/new
  node counts and mean/scale changes.
* v2 history: payload expected identical to v1; cross-variant history changes
  reported and compared with v1.
* No M3/M4 training; no model weights/metrics; no git commit.

Run from repo root, e.g.::

    .venv/bin/python -B scripts/p2/time_precision_v2.py --run-id 20261230_1330 \
        --config configs/p2/time_precision_v2.yaml
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Read-only reuse of the v1 time-precision helpers (never edited by v2).
from scripts.p2 import time_precision as tp  # noqa: E402
from scripts.p2 import build_stream as bs  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/time_precision_v2.yaml"
EXPECTED_FEATURE_VERSION = "p2_history_fullgrid_strict_v2"

# Pre-registered v2 targets (docs/111 §3.5): derived from final scored keys'
# unique (session, avail_window, split), never from old start-window lists.
EXPECTED_TARGET_WINDOWS = OrderedDict([
    ("minute_start", {"train": 144, "val": 49, "test": 110}),
    ("minute_mid", {"train": 150, "val": 53, "test": 114}),
    ("minute_end", {"train": 150, "val": 52, "test": 113}),
])
EXPECTED_SCORED_STRICT = OrderedDict([
    ("minute_start", {"train": 201051, "val": 222284, "test": 280401}),
    ("minute_mid", {"train": 200815, "val": 222088, "test": 280401}),
    ("minute_end", {"train": 193808, "val": 216627, "test": 280401}),
])
# docs/111 §2 + results/audit_110/verified.txt: v1 used old start-window graphs
# (135/43/106), leaving supervised flows without a graph.
V1_EXISTING_GRAPHS = {"train": 135, "val": 43, "test": 106}
V1_MISSING_FLOWS_MINUTE_START = 19348
V1_MISSING_FLOWS_BY_SPLIT_MINUTE_START = {"train": 517, "val": 18399, "test": 432}
# audit_110 verified.txt: flows outside legacy window list for mid/end if v1
# graph list (135/43/106) were used; reference only, v1 only built minute_start.
V1_MISSING_FLOWS_BY_VARIANT = {
    "minute_start": {"train": 517, "val": 18399, "test": 432, "total": 19348},
    "minute_mid": {"train": 990, "val": 19203, "test": 780, "total": 20973},
    "minute_end": {"train": 23515, "val": 32433, "test": 10054, "total": 66002},
}


# ---------------------------------------------------------------------------
# config validation
# ---------------------------------------------------------------------------
def validate_v2_config(cfg: dict) -> None:
    """Validate pre-registered v2 expectations (in addition to v1 rules)."""
    tp.validate_config(cfg)
    sc = cfg.get("strict_comparison", {})
    exp = sc.get("expected", {})
    tw = exp.get("target_windows_by_split", {})
    for name in tp.EXPECTED_VARIANTS:
        got = {k: int(v) for k, v in (tw.get(name) or {}).items()}
        if got != EXPECTED_TARGET_WINDOWS[name]:
            raise ValueError(
                f"pre-registered target windows for {name} are {got}, expected {EXPECTED_TARGET_WINDOWS[name]}")
    ss = exp.get("scored_strict_by_split", {})
    for name in tp.EXPECTED_VARIANTS:
        got = {k: int(v) for k, v in (ss.get(name) or {}).items()}
        if got != EXPECTED_SCORED_STRICT[name]:
            raise ValueError(
                f"pre-registered scored strict counts for {name} are {got}, expected {EXPECTED_SCORED_STRICT[name]}")
    if int(exp.get("v1_missing_flow_count_minute_start", -1)) != V1_MISSING_FLOWS_MINUTE_START:
        raise ValueError("strict_comparison.expected.v1_missing_flow_count_minute_start must be 19348")
    for name in tp.EXPECTED_VARIANTS:
        if int((exp.get("missing_flow_count") or {}).get(name, -1)) != 0:
            raise ValueError(f"expected v2 missing_flow_count for {name} must be 0")
    if sc.get("feature_version") != EXPECTED_FEATURE_VERSION:
        raise ValueError(f"strict_comparison.feature_version must be {EXPECTED_FEATURE_VERSION}")
    if list((cfg.get("v1_gap_reference") or {}).get("existing_graphs_by_split", {}).items()):
        got = {k: int(v) for k, v in cfg["v1_gap_reference"]["existing_graphs_by_split"].items()}
        if got != V1_EXISTING_GRAPHS:
            raise ValueError(f"v1_gap_reference.existing_graphs_by_split is {got}, expected {V1_EXISTING_GRAPHS}")
    if int((cfg.get("v1_gap_reference") or {}).get("missing_flow_count", -1)) != V1_MISSING_FLOWS_MINUTE_START:
        raise ValueError("v1_gap_reference.missing_flow_count must be 19348")
    note = str((cfg.get("v1_gap_reference") or {}).get("note", ""))
    if "19,348" not in note:
        raise ValueError("v1_gap_reference.note must document the 19,348 missing flows")
    # v2 inputs must exist by run time.
    for key in ("strict_module", "strict_config", "raw_observations_module",
                "v1_reference_run", "audit_110_dir"):
        if key not in cfg.get("inputs", {}):
            raise ValueError(f"v2 config inputs missing {key}")


# ---------------------------------------------------------------------------
# v1 preservation + reference loading
# ---------------------------------------------------------------------------
def verify_checksums_dir(dir_path: Path) -> Dict[str, Any]:
    """Verify a checksums.txt file against its directory (read-only)."""
    chk = dir_path / "checksums.txt"
    if not chk.exists():
        return {"ok": False, "reason": "missing checksums.txt", "n_ok": 0, "n_fail": 0, "failed": []}
    ok = 0
    failed: List[str] = []
    for line in chk.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        p = dir_path / rel
        if not p.exists() or tp.sha256_file(p) != h:
            failed.append(rel)
        else:
            ok += 1
    return {"ok": len(failed) == 0, "n_ok": ok, "n_fail": len(failed), "failed": failed}


def _fit_arrays(analysis: Dict[str, Any], npz_path: Path) -> Dict[str, Any]:
    d = np.load(npz_path, allow_pickle=False)
    fit = analysis["fit"]
    return {
        "temporal": {
            "mean": np.asarray(d["temporal_mean"], dtype=np.float64),
            "scale": np.asarray(d["temporal_scale"], dtype=np.float64),
            "median_log1p": np.asarray(fit["temporal"]["median_log1p"], dtype=np.float64),
            "n": int(fit["temporal"]["n"]),
        },
        "flow76": {
            "median": np.asarray(d["flow_median"], dtype=np.float64),
            "mean": np.asarray(d["flow_mean"], dtype=np.float64),
            "scale": np.asarray(d["flow_scale"], dtype=np.float64),
            "fallback": np.asarray(d["flow_fallback"], dtype=bool),
            "missing": np.asarray(fit["flow76"]["missing"], dtype=np.int64),
            "n": int(fit["flow76"]["n"]),
            "missing_total": int(fit["flow76"]["missing_total"]),
        },
        "host": {
            "mean": np.asarray(d["host_mean"], dtype=np.float64),
            "scale": np.asarray(d["host_scale"], dtype=np.float64),
            "median": np.asarray(fit["host"]["median"], dtype=np.float64),
            "n": int(fit["host"]["n"]),
        },
        "service": {
            "mean": np.asarray(d["service_mean"], dtype=np.float64),
            "scale": np.asarray(d["service_scale"], dtype=np.float64),
            "median": np.asarray(fit["service"]["median"], dtype=np.float64),
            "n": int(fit["service"]["n"]),
        },
    }


def _array_diff(a: Any, b: Any) -> Dict[str, Any]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        return {"shape_equal": False, "equal": False, "max_abs_diff": None,
                "max_rel_diff": None, "shape_a": list(aa.shape), "shape_b": list(bb.shape)}
    d = np.abs(aa - bb)
    d = np.where(np.isnan(d), 0.0, d)
    rel = d / np.maximum(np.abs(aa), 1e-9)
    equal = bool(np.array_equal(aa, bb, equal_nan=True))
    return {
        "shape_equal": True, "equal": equal,
        "max_abs_diff": float(d.max()) if d.size else 0.0,
        "max_rel_diff": float(rel.max()) if rel.size else 0.0,
    }


def _bool_array_diff(a: Any, b: Any) -> Dict[str, Any]:
    aa = np.asarray(a, dtype=bool)
    bb = np.asarray(b, dtype=bool)
    if aa.shape != bb.shape:
        return {"shape_equal": False, "equal": False, "n_diff": None}
    return {"shape_equal": True, "equal": bool(np.array_equal(aa, bb)),
            "n_diff": int((aa != bb).sum())}


def compare_fit_arrays(a: Dict[str, Any], b: Dict[str, Any],
                       components: Sequence[str] = ("temporal", "flow76", "host", "service")) -> Dict[str, Any]:
    """Compare fit arrays field-by-field; return per-component equality + max diffs."""
    out: Dict[str, Any] = {}
    for comp in components:
        fields: Dict[str, Any] = {}
        for field in sorted(set(a[comp]) & set(b[comp])):
            av, bv = a[comp][field], b[comp][field]
            if isinstance(av, (int, np.integer)) and isinstance(bv, (int, np.integer)):
                fields[field] = {"equal": int(av) == int(bv), "a": int(av), "b": int(bv), "diff": int(bv) - int(av)}
            elif field == "fallback":
                fields[field] = _bool_array_diff(av, bv)
            else:
                fields[field] = _array_diff(av, bv)
        out[comp] = {
            "fields": fields,
            "equal": bool(all(f.get("equal") for f in fields.values())),
        }
    return out


def compare_payloads(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two p2-strict 23-column feature payloads (row keys/keep/features)."""
    out: Dict[str, Any] = {}
    for key in ("row_id", "session", "record"):
        if key in a and key in b:
            out[f"{key}_equal"] = bool(np.array_equal(np.asarray(a[key]), np.asarray(b[key])))
    out["strict_keep_equal"] = bool(np.array_equal(np.asarray(a["strict_keep"], bool),
                                                   np.asarray(b["strict_keep"], bool)))
    out["strict_keep_mismatch"] = int((np.asarray(a["strict_keep"], bool)
                                       != np.asarray(b["strict_keep"], bool)).sum())
    fa = np.asarray(a["features"], dtype=np.float32)
    fb = np.asarray(b["features"], dtype=np.float32)
    out["features_shape_equal"] = bool(fa.shape == fb.shape)
    if fa.shape != fb.shape:
        out["features_equal"] = False
        out["features_max_abs_diff"] = None
        out["features_nan_mismatch"] = None
        return out
    na = np.isnan(fa)
    nb = np.isnan(fb)
    nan_mismatch = int((na != nb).sum())
    finite = ~(na | nb)
    diff = np.abs(fa[finite].astype(np.float64) - fb[finite].astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    out["features_nan_mismatch"] = nan_mismatch
    out["features_max_abs_diff"] = max_abs
    out["features_equal"] = bool(nan_mismatch == 0 and max_abs == 0.0
                                 and np.array_equal(fa[finite], fb[finite]))
    out["n_base_kept"] = int(np.asarray(a["strict_keep"], bool).sum())
    out["n_variant_kept"] = int(np.asarray(b["strict_keep"], bool).sum())
    return out


def load_v1_reference(cfg: dict) -> Dict[str, Any]:
    """Load v1 run 1134 outputs read-only (fit arrays, payloads, comparison)."""
    v1_root = ROOT / cfg["inputs"]["v1_reference_run"]
    if not v1_root.exists():
        raise FileNotFoundError(f"v1 reference run missing: {v1_root}")
    ref: Dict[str, Any] = {
        "run": cfg["inputs"]["v1_reference_run"],
        "checksums": verify_checksums_dir(v1_root),
        "variants": {},
    }
    for name in tp.EXPECTED_VARIANTS:
        d = v1_root / f"strict_{name}"
        analysis = json.loads((d / "strict_analysis.json").read_text(encoding="utf-8"))
        payload = tp._strict_npz_payload(d / "strict_features.npz")
        arrays = _fit_arrays(analysis, d / "strict_fit_stats.npz")
        ref["variants"][name] = {
            "dir": str(d.relative_to(ROOT)),
            "analysis": analysis,
            "arrays": arrays,
            "payload": payload,
        }
    ref["availability"] = json.loads((v1_root / "availability_sensitivity.json").read_text(encoding="utf-8"))
    ref["comparison"] = json.loads((v1_root / "strict_variant_comparison.json").read_text(encoding="utf-8"))
    ref["manifest"] = json.loads((v1_root / "manifest.json").read_text(encoding="utf-8"))
    return ref


# ---------------------------------------------------------------------------
# v2 target-window coverage / supervision helpers
# ---------------------------------------------------------------------------
def _split_col(df: pd.DataFrame) -> str:
    for c in ("epoch", "split", "split_epoch"):
        if c in df.columns:
            return c
    raise ValueError(f"no split/epoch column in {list(df.columns)}")


def _counts_by_split(df: pd.DataFrame, split_col: Optional[str] = None) -> Dict[str, int]:
    if df.empty:
        return {"train": 0, "val": 0, "test": 0}
    col = split_col or _split_col(df)
    vc = df[col].astype(str).value_counts()
    return {sp: int(vc.get(sp, 0)) for sp in ("train", "val", "test")}


def _gzip_data_rows(path: Path) -> int:
    """Count data rows (excluding header) in a .csv.gz without loading it."""
    n = 0
    with gzip.open(path, "rb") as f:
        first = True
        for _ in f:
            if first:
                first = False
                continue
            n += 1
    return n


def _coverage_target_counts(cov: Dict[str, Any]) -> Optional[Dict[str, int]]:
    marker = cov.get("v2_target_window_marker")
    if isinstance(marker, dict):
        for key in ("by_epoch", "by_frozen_split", "target_windows_by_split"):
            val = marker.get(key)
            if isinstance(val, dict) and all(sp in val for sp in ("train", "val", "test")):
                return {sp: int(val[sp]) for sp in ("train", "val", "test")}
    for key in ("target_windows_by_split", "target_window_counts_by_split",
                "target_windows", "target_windows_by_epoch"):
        val = cov.get(key)
        if isinstance(val, dict) and all(sp in val for sp in ("train", "val", "test")):
            return {sp: int(val[sp]) for sp in ("train", "val", "test")}
    return None


def _coverage_missing_flows(cov: Dict[str, Any]) -> Optional[int]:
    gap2 = cov.get("coverage_gap_v2")
    if isinstance(gap2, dict):
        for key in ("scored_flows_without_target_graph", "missing_flow_count", "scored_flows_without_graph"):
            if key in gap2 and isinstance(gap2[key], (int, np.integer)):
                return int(gap2[key])
    for key in ("missing_flow_count", "missing_flows", "n_missing_flows", "missing_flow_total"):
        if key in cov and isinstance(cov[key], (int, np.integer)):
            return int(cov[key])
    return None


def _v1_gap_actual(cov: Dict[str, Any]) -> Dict[str, Any]:
    gap1 = cov.get("coverage_gap_v1")
    if not isinstance(gap1, dict):
        return {}
    return {
        "total": gap1.get("scored_flows_without_start_window_graph"),
        "by_split": gap1.get("by_split"),
        "missing_windows": gap1.get("missing_windows"),
        "missing_windows_by_split": gap1.get("missing_windows_by_split"),
        "by_split_class": gap1.get("by_split_class"),
    }


def _v1_graphs_actual(cov: Dict[str, Any]) -> Dict[str, int]:
    marker = cov.get("v1_start_window_marker")
    if isinstance(marker, dict):
        by = marker.get("by_frozen_split")
        if isinstance(by, dict) and all(sp in by for sp in ("train", "val", "test")):
            return {sp: int(by[sp]) for sp in ("train", "val", "test")}
    return {}


def _supervision_diffs(sup: Dict[str, Any]) -> Dict[str, Any]:
    """Extract (and normalize) the four supervision diff counts."""
    out: Dict[str, Any] = {"fields_found": []}
    for name, aliases in (
        ("missing", ("missing", "missing_nodes", "missing_count")),
        ("extra", ("extra_supervised", "extra", "extra_nodes", "extra_count")),
        ("extra_candidates", ("extra_candidates",)),
        ("duplicate", ("duplicate", "duplicate_nodes", "dup", "duplicate_count")),
        ("cross_partition", ("cross_partition", "cross_partition_nodes", "cross_partition_count")),
        ("avail_window_mismatch", ("avail_window_mismatch",)),
        ("split_mismatch", ("split_mismatch",)),
        ("y_mismatch", ("y_mismatch",)),
        ("n_supervised_nodes_from_graphs", ("n_supervised_nodes_from_graphs", "n_supervised")),
        ("n_scored_keys", ("n_scored_keys",)),
        ("n_supervision_eligible_graph_nodes", ("n_supervision_eligible_graph_nodes",)),
        ("n_supported_nodes", ("n_supported_nodes", "supported_nodes", "n_prediction_keys")),
        ("n_nodes", ("n_nodes",)),
        ("matched", ("matched", "strict_scored_total")),
    ):
        found = None
        for k in aliases:
            if k in sup and isinstance(sup[k], (int, np.integer)):
                found = int(sup[k])
                out["fields_found"].append(k)
                break
        out[name] = found
    for bkey in ("supports_identical", "by_split_identical"):
        if bkey in sup:
            out[bkey] = bool(sup[bkey])
    for k in ("n_supported_nodes", "supported_nodes", "n_supervised", "n_prediction_keys",
              "n_nodes", "n_scored", "matched", "strict_scored_total"):
        if k in sup and isinstance(sup[k], (int, np.integer)):
            out[k] = int(sup[k])
    return out


def coverage_summary(analysis: Dict[str, Any], strict_dir: Path, cfg: dict, name: str) -> Dict[str, Any]:
    """Summarize v2 target-window graph coverage + supervision alignment."""
    target_csv = strict_dir / "target_windows.csv"
    graphs_csv = strict_dir / "target_window_graphs.csv"
    target_df = pd.read_csv(target_csv) if target_csv.exists() else pd.DataFrame()
    graph_df = pd.read_csv(graphs_csv) if graphs_csv.exists() else pd.DataFrame()
    expected = EXPECTED_TARGET_WINDOWS[name]
    cov = analysis.get("coverage") or {}
    sup = analysis.get("supervision") or {}
    target_counts_from_analysis = _coverage_target_counts(cov)
    target_counts_csv = _counts_by_split(target_df)
    graph_counts_csv = _counts_by_split(graph_df)
    missing_flow_count = _coverage_missing_flows(cov)
    sup_diffs = _supervision_diffs(sup)
    v1_gap_actual = _v1_gap_actual(cov)
    v1_graphs_actual = _v1_graphs_actual(cov)
    n_supervised = int(graph_df["n_supervised"].sum()) if "n_supervised" in graph_df.columns else None
    n_context = int(graph_df["n_context"].sum()) if "n_context" in graph_df.columns else None
    n_flows = int(graph_df["n_flows"].sum()) if "n_flows" in graph_df.columns else None
    target_keys = set(zip(target_df["session"].astype(str), target_df["window_start"].astype(str))) \
        if {"session", "window_start"} <= set(target_df.columns) else set()
    graph_keys = set(zip(graph_df["session"].astype(str), graph_df["window_start"].astype(str))) \
        if {"session", "window_start"} <= set(graph_df.columns) else set()
    old_start_counts = None
    if "old_start_scored" in target_df.columns:
        old_start_counts = _counts_by_split(target_df[target_df["old_start_scored"].astype(bool)])
    v2_marker = cov.get("v2_target_window_marker") or {}
    old_start_dropped = v2_marker.get("dropped_vs_v1")
    old_start_not_target = v2_marker.get("old_start_windows_not_target") or []
    scored_total = int(analysis["sample_counts"]["scored_strict"]["total"])
    v1_ref = V1_MISSING_FLOWS_BY_VARIANT[name]
    v1_existing = dict(v1_graphs_actual) if v1_graphs_actual else dict(V1_EXISTING_GRAPHS)
    # File-level evidence for the supervised-node / prediction-key manifests.
    files = {}
    for fn in ("supervised_nodes.csv.gz", "prediction_key_manifest.csv.gz"):
        p = strict_dir / fn
        files[fn] = {"exists": p.exists(), "size": p.stat().st_size if p.exists() else 0,
                     "data_rows": _gzip_data_rows(p) if p.exists() else None}
    align_path = strict_dir / "scoring_graph_alignment.json"
    align = json.loads(align_path.read_text(encoding="utf-8")) if align_path.exists() else None
    # Sanity: every target window has a graph; graph counts equal target counts.
    target_match = target_counts_from_analysis == expected
    target_csv_match = target_counts_csv == expected
    graph_match = graph_counts_csv == expected
    graphs_cover_targets = bool(target_keys) and target_keys == graph_keys
    sup_n = sup_diffs.get("n_supervised_nodes_from_graphs")
    sup_keys = sup_diffs.get("n_scored_keys")
    supervised_total_ok = (n_supervised == scored_total
                           and (sup_n == scored_total if sup_n is not None else True)
                           and (sup_keys == scored_total if sup_keys is not None else True)) \
        if n_supervised is not None else None
    sup_zero = None
    zero_fields = ("missing", "extra", "extra_candidates", "duplicate", "cross_partition",
                   "avail_window_mismatch", "split_mismatch", "y_mismatch")
    present_zero_fields = [k for k in zero_fields if isinstance(sup_diffs.get(k), int)]
    bool_fields = [k for k in ("supports_identical", "by_split_identical") if k in sup_diffs]
    if present_zero_fields:
        sup_zero = bool(all(int(sup_diffs[k]) == 0 for k in present_zero_fields)
                        and all(bool(sup_diffs[k]) for k in bool_fields))
    missing_zero = (missing_flow_count == 0) if missing_flow_count is not None else None
    # Old-start windows absent from the target set are allowed (minute_end has 2
    # old scored windows with no scored flow completing there). Target graph
    # counts + dropped old-start windows must reconcile with v1's 284 windows.
    old_start_consistency = None
    old_start_dropped_by_split = None
    if old_start_counts is not None:
        old_start_dropped_by_split = {sp: int(v1_existing[sp] - old_start_counts[sp])
                                      for sp in ("train", "val", "test")}
        dropped_total = int(sum(old_start_dropped_by_split.values()))
        old_start_consistency = bool(
            dropped_total >= 0
            and (old_start_dropped is None or int(old_start_dropped) == dropped_total)
            and sum(old_start_counts.values()) + dropped_total == sum(v1_existing.values())
            and (not old_start_not_target or len(old_start_not_target) == dropped_total))
    if old_start_counts is not None:
        new_by_split = {sp: int(expected[sp] - old_start_counts[sp]) for sp in ("train", "val", "test")}
    else:
        new_by_split = {sp: int(expected[sp] - v1_existing[sp]) for sp in ("train", "val", "test")}
    resolved = bool(target_match and graph_match and graphs_cover_targets and missing_zero
                    and (supervised_total_ok is not False) and (sup_zero is not False)
                    and (old_start_consistency is not False)
                    and (sup_diffs.get("supports_identical") in (None, True))
                    and (sup_diffs.get("by_split_identical") in (None, True)))
    return {
        "variant": name,
        "expected_target_windows_by_split": expected,
        "expected_total_target_windows": int(sum(expected.values())),
        "coverage_target_windows_by_split": target_counts_from_analysis,
        "target_windows_csv_by_split": target_counts_csv,
        "target_window_graphs_by_split": graph_counts_csv,
        "target_windows_csv_rows": int(len(target_df)),
        "target_window_graphs_rows": int(len(graph_df)),
        "target_window_counts_match_expected": bool(target_match),
        "target_windows_csv_matches_expected": bool(target_csv_match),
        "graphs_counts_match_expected": bool(graph_match),
        "graphs_cover_all_target_windows": graphs_cover_targets,
        "target_graph_keys_missing": sorted(target_keys - graph_keys)[:10],
        "target_graph_keys_extra": sorted(graph_keys - target_keys)[:10],
        "missing_flow_count_v2": missing_flow_count,
        "missing_flow_count_v1_reference": int(v1_gap_actual.get("total") if v1_gap_actual.get("total") is not None else v1_ref["total"]),
        "missing_flows_v1_by_split": {
            k: int((v1_gap_actual.get("by_split") or {}).get(k, v1_ref[k]))
            for k in ("train", "val", "test")
        },
        "v1_gap_actual": v1_gap_actual,
        "v1_existing_graphs_by_split": dict(v1_existing),
        "v1_existing_graphs_actual": v1_graphs_actual,
        "v1_gap_matches_config": bool(
            (v1_gap_actual.get("total") in (None, int(v1_ref["total"])))
            and (not v1_graphs_actual or v1_graphs_actual == dict(V1_EXISTING_GRAPHS))) if v1_gap_actual or v1_graphs_actual else True,
        "new_target_graphs_by_split": new_by_split,
        "old_start_scored_windows_by_split": old_start_counts,
        "old_start_scored_matches_v1": (old_start_counts == v1_existing) if old_start_counts is not None else None,
        "old_start_dropped_vs_v1": old_start_dropped,
        "old_start_dropped_by_split": old_start_dropped_by_split,
        "old_start_windows_not_target": old_start_not_target,
        "old_start_consistency": old_start_consistency,
        "missing_flows_resolved": bool(missing_zero) if missing_zero is not None else None,
        "n_supervised_sum": n_supervised,
        "n_context_sum": n_context,
        "n_flows_sum": n_flows,
        "scored_strict_total": scored_total,
        "n_supervised_equals_scored_total": supervised_total_ok,
        "supervision_summary": {k: v for k, v in sup.items()
                                if isinstance(v, (int, float, str, bool)) or v is None},
        "supervision_diffs": sup_diffs,
        "supervision_alignment_zero": sup_zero,
        "supervision_zero_fields_checked": present_zero_fields,
        "supervision_boolean_fields_checked": bool_fields,
        "prediction_manifest": files["prediction_key_manifest.csv.gz"],
        "supervised_nodes": files["supervised_nodes.csv.gz"],
        "scoring_graph_alignment": align,
        "coverage_raw": cov,
        "resolved": resolved,
    }


# ---------------------------------------------------------------------------
# strict v2 run
# ---------------------------------------------------------------------------
def _strict_code_hashes(cfg: dict) -> Dict[str, str]:
    paths = {
        "strict_v2_module": ROOT / cfg["inputs"]["strict_module"],
        "raw_observations_module": ROOT / cfg["inputs"]["raw_observations_module"],
        "strict_v2_config": ROOT / cfg["inputs"]["strict_config"],
        "build_stream": ROOT / "scripts/p2/build_stream.py",
        "graph": ROOT / "scripts/p2/graph.py",
        "features_config": ROOT / cfg["inputs"]["features_config"],
        "v1_strict_module": ROOT / "scripts/p2/strict_isolation.py",
    }
    # NOTE: build_strict_v2.py and strict_v2_fold_cache.py are NOT imported by the
    # strict_v2 CLI path used here; they may receive non-CLI fixes and are therefore
    # recorded in protocol/manifest code_sha256_at_start but not abort-guarded.
    out = {}
    for k, p in paths.items():
        if not p.exists():
            if k in ("strict_v2_module", "raw_observations_module", "strict_v2_config"):
                raise FileNotFoundError(f"required v2 input missing: {p}")
            continue
        out[k] = tp.sha256_file(p)
    return out


def _load_payload(path: Path) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=False)
    return {
        "row_id": d["row_id"].astype(np.int64),
        "session": d["session"].astype(str),
        "record": d["record"].astype(np.int64),
        "split_start": d["split_start"].astype(str),
        "split_avail": d["split_avail"].astype(str),
        "strict_keep": d["strict_keep"].astype(bool),
        "features": d["features"].astype(np.float32),
    }


def run_strict_v2_variants(cfg: dict, out: Path, variants: Sequence[str],
                           command_log: List[Dict[str, Any]],
                           avail_report: Optional[dict],
                           ref: Dict[str, Any]) -> Dict[str, Any]:
    """Run strict v2 CLI for all three time assumptions (read-only import)."""
    strict_module = ROOT / cfg["inputs"]["strict_module"]
    strict_cfg_path = ROOT / cfg["inputs"]["strict_config"]
    raw_obs_module = ROOT / cfg["inputs"]["raw_observations_module"]
    if not strict_module.exists():
        raise RuntimeError(f"p2-strict v2 module not found: {strict_module.relative_to(ROOT)}")
    if not strict_cfg_path.exists():
        raise RuntimeError(f"p2-strict v2 config not found: {strict_cfg_path.relative_to(ROOT)}")
    sv2 = importlib.import_module("scripts.p2.strict_v2")
    strict_cfg = bs.load_config(strict_cfg_path)
    code_at_start = _strict_code_hashes(cfg)
    fit_names = tp._fit_feature_names(cfg)

    # history change helper: prefer v2 module export; fallback to v1 generic helper.
    hist_fn = getattr(sv2, "history_change_summary", None)
    if hist_fn is None:
        from scripts.p2 import strict_isolation as si  # generic payload diff helper only
        hist_fn = si.history_change_summary

    analyses: Dict[str, Dict[str, Any]] = {}
    arrays: Dict[str, Dict[str, Any]] = {}
    payloads: Dict[str, Dict[str, Any]] = {}
    coverage: Dict[str, Dict[str, Any]] = {}
    code_hashes_per_variant: Dict[str, Dict[str, str]] = {}
    # Launch all three variants in parallel; they are independent out-dirs and
    # all use the same frozen code/config (hash-guarded before and after).
    launched: Dict[str, Dict[str, Any]] = OrderedDict()
    for name in variants:
        vdir = out / f"strict_{name}"
        try:
            rel_vdir = str(vdir.relative_to(ROOT))
        except ValueError:
            rel_vdir = str(vdir)
        strict_script = cfg["inputs"]["strict_module"]
        cmd = [str(ROOT / ".venv/bin/python"), "-B", strict_script,
               "--config", cfg["inputs"]["strict_config"],
               "--time-assumption", name,
               "--out-dir", rel_vdir, "--write-features"]
        cmd_str = " ".join([".venv/bin/python", "-B", strict_script,
                            "--config", cfg["inputs"]["strict_config"],
                            "--time-assumption", name,
                            "--out-dir", rel_vdir, "--write-features"])
        t_v = time.time()
        started = tp.now_iso()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        launched[name] = {"proc": proc, "vdir": vdir, "cmd": cmd, "cmd_str": cmd_str,
                          "started_at": started, "t0": t_v}
    for name in variants:
        item = launched[name]
        stdout, stderr = item["proc"].communicate()
        rc = int(item["proc"].returncode)
        elapsed = round(time.time() - item["t0"], 1)
        entry = {"step": f"strict_v2_{name}", "command": item["cmd_str"],
                 "started_at": item["started_at"], "ended_at": tp.now_iso(),
                 "exit_code": rc, "elapsed_s": elapsed}
        command_log.append(entry)
        vdir = item["vdir"]
        if vdir.exists():
            (vdir / "cli_stdout.txt").write_text(stdout, encoding="utf-8")
            if stderr:
                (vdir / "cli_stderr.txt").write_text(stderr, encoding="utf-8")
        else:
            (out / f"strict_v2_{name}_stdout.txt").write_text(
                stdout + "\n[stderr]\n" + stderr, encoding="utf-8")
        item["stdout"] = stdout
        item["stderr"] = stderr
        item["rc"] = rc
        item["elapsed"] = elapsed
    failures = [(name, item["rc"], item["stdout"], item["stderr"])
                for name, item in launched.items() if item["rc"] != 0]
    if failures:
        raise RuntimeError("p2-strict v2 CLI failed: " + "; ".join(
            f"{name} exit={rc}\nstdout tail:\n{so[-2000:]}\nstderr tail:\n{se[-2000:]}"
            for name, rc, so, se in failures))
    code_now = _strict_code_hashes(cfg)
    if code_now != code_at_start:
        raise RuntimeError(
            f"p2-strict v2 code/config changed while running variants: {code_at_start} -> {code_now}; "
            "rerun after v2 is frozen so all variants use identical code")
    for name in variants:
        item = launched[name]
        vdir = item["vdir"]
        analysis = json.loads((vdir / "strict_analysis.json").read_text(encoding="utf-8"))
        if analysis.get("feature_version") != EXPECTED_FEATURE_VERSION:
            raise ValueError(f"v2 feature_version mismatch: {analysis.get('feature_version')}")
        if int(analysis["time_offset_us"]) != tp.offset_microseconds(cfg, name):
            raise ValueError(f"v2 time_offset_us {analysis['time_offset_us']} != pre-registered "
                             f"{tp.offset_microseconds(cfg, name)} for {name}")
        if analysis.get("time_assumption") != name:
            raise ValueError(f"v2 time_assumption mismatch: {analysis.get('time_assumption')} != {name}")
        code_hashes_per_variant[name] = code_at_start
        analyses[name] = analysis
        arrays[name] = _fit_arrays(analysis, vdir / "strict_fit_stats.npz")
        payloads[name] = _load_payload(vdir / "strict_features.npz")
        coverage[name] = coverage_summary(analysis, vdir, cfg, name)
        print(f"[strict_v2] {name} exit=0 fit_rows={analysis['fit']['fit_rows']} "
              f"scored={analysis['sample_counts']['scored_strict']['by_split']} "
              f"targets={coverage[name]['target_windows_csv_by_split']} "
              f"missing={coverage[name]['missing_flow_count_v2']} elapsed={item['elapsed']}s", flush=True)

    base = variants[0]
    base_analysis = analyses[base]
    base_payload = payloads[base]
    base_fit = base_analysis["fit"]
    base_fit_json = tp._fit_to_json(base_fit)
    # all variants must have identical row keys/order for payload comparisons
    for name in variants:
        p = payloads[name]
        if len(p["record"]) != len(base_payload["record"]):
            raise ValueError(f"payload row count differs for {name}")
        if not np.array_equal(p["record"], base_payload["record"]) or \
                not np.array_equal(p["session"], base_payload["session"]):
            raise ValueError(f"payload row keys/order differ for {name}")

    # Cross-variant history changes (v2) and v1 reference comparison.
    v1_cmp = ref["comparison"]
    variants_out: Dict[str, Any] = OrderedDict()
    csv_rows: List[Dict[str, Any]] = []
    v1v2_rows: List[Dict[str, Any]] = []
    target_rows: List[Dict[str, Any]] = []
    cross_checks: Dict[str, Any] = OrderedDict()
    for name in variants:
        analysis = analyses[name]
        fit = analysis["fit"]
        v2_arrays = arrays[name]
        v1_arrays = ref["variants"][name]["arrays"]
        v1_analysis = ref["variants"][name]["analysis"]
        # v2 sensitivity vs v2 minute_start
        if name == base:
            fit_diffs = tp._fit_diffs(base_fit, base_fit)
            hist_all = hist_fn(base_payload, base_payload)
            fp_changes: Dict[str, Any] = {}
        else:
            fit_diffs = tp._fit_diffs(base_fit, fit)
            p = payloads[name]
            hp = payloads[base]
            hist_all = hist_fn(hp, p)
            base_fp = base_fit.get("fingerprints", {})
            var_fp = fit.get("fingerprints", {})
            fp_changes = {k: {"base": base_fp.get(k), "variant": var_fp.get(k)}
                          for k in sorted(set(base_fp) | set(var_fp))
                          if str(base_fp.get(k)) != str(var_fp.get(k))}
        # v1 vs v2 fit comparison
        fit_cmp = compare_fit_arrays(v1_arrays, v2_arrays)
        temporal_eq = fit_cmp["temporal"]["equal"]
        flow_eq = fit_cmp["flow76"]["equal"]
        host_diff = fit_cmp["host"]
        svc_diff = fit_cmp["service"]
        host_v1_n = int(v1_arrays["host"]["n"])
        host_v2_n = int(v2_arrays["host"]["n"])
        svc_v1_n = int(v1_arrays["service"]["n"])
        svc_v2_n = int(v2_arrays["service"]["n"])
        host_mean_diff = host_diff["fields"].get("mean", {}).get("max_abs_diff")
        host_scale_diff = host_diff["fields"].get("scale", {}).get("max_abs_diff")
        svc_mean_diff = svc_diff["fields"].get("mean", {}).get("max_abs_diff")
        svc_scale_diff = svc_diff["fields"].get("scale", {}).get("max_abs_diff")
        hist_v1v2 = compare_payloads(ref["variants"][name]["payload"], payloads[name])
        v1v2 = {
            "variant": name,
            "temporal_equal_to_v1": temporal_eq,
            "temporal": fit_cmp["temporal"],
            "flow76_equal_to_v1": flow_eq,
            "flow76": fit_cmp["flow76"],
            "history_payload_equal_to_v1": hist_v1v2.get("features_equal"),
            "history_payload": hist_v1v2,
            "host": {
                "equal_to_v1": host_diff["equal"],
                "n_v1": host_v1_n, "n_v2": host_v2_n, "n_diff": host_v2_n - host_v1_n,
                "mean_v1": v1_arrays["host"]["mean"].tolist(),
                "mean_v2": v2_arrays["host"]["mean"].tolist(),
                "scale_v1": v1_arrays["host"]["scale"].tolist(),
                "scale_v2": v2_arrays["host"]["scale"].tolist(),
                "max_abs_mean_diff": host_mean_diff,
                "max_abs_scale_diff": host_scale_diff,
                "max_rel_mean_diff": host_diff["fields"].get("mean", {}).get("max_rel_diff"),
                "max_rel_scale_diff": host_diff["fields"].get("scale", {}).get("max_rel_diff"),
                "median_equal": host_diff["fields"].get("median", {}).get("equal"),
            },
            "service": {
                "equal_to_v1": svc_diff["equal"],
                "n_v1": svc_v1_n, "n_v2": svc_v2_n, "n_diff": svc_v2_n - svc_v1_n,
                "mean_v1": v1_arrays["service"]["mean"].tolist(),
                "mean_v2": v2_arrays["service"]["mean"].tolist(),
                "scale_v1": v1_arrays["service"]["scale"].tolist(),
                "scale_v2": v2_arrays["service"]["scale"].tolist(),
                "max_abs_mean_diff": svc_mean_diff,
                "max_abs_scale_diff": svc_scale_diff,
                "max_rel_mean_diff": svc_diff["fields"].get("mean", {}).get("max_rel_diff"),
                "max_rel_scale_diff": svc_diff["fields"].get("scale", {}).get("max_rel_diff"),
                "median_equal": svc_diff["fields"].get("median", {}).get("equal"),
            },
            "sample_counts_equal_to_v1": bool(
                analysis["sample_counts"]["scored_strict"]["by_split"]
                == v1_analysis["sample_counts"]["scored_strict"]["by_split"]
                and int(analysis["sample_counts"]["scored_strict"]["total"])
                == int(v1_analysis["sample_counts"]["scored_strict"]["total"])
                and analysis["sample_counts"]["scored_excluded"]["by_reason"]
                == v1_analysis["sample_counts"]["scored_excluded"]["by_reason"]
                and int(analysis["sample_counts"]["context_kept"]["total"])
                == int(v1_analysis["sample_counts"]["context_kept"]["total"])
                and int(analysis["sample_counts"]["context_kept"]["canonical"])
                == int(v1_analysis["sample_counts"]["context_kept"]["canonical"])),
        }
        # v2 history changes: recompute scored-common exactly like v1 (frozen old scoring keys).
        old_rows_rel = strict_cfg.get("inputs", {}).get("old_rows") or "results/activity_clock/activity/rows.csv.gz"
        frozen_rows = pd.read_csv(ROOT / old_rows_rel, usecols=["file", "record"])
        smap = {str(k): str(v) for k, v in bs.SESSION_SHORT.items()}
        scored_keys = set(zip(frozen_rows["file"].map(smap).astype(str), frozen_rows["record"].astype(np.int64)))
        frozen_mask = tp._frozen_scored_mask(base_payload, scored_keys)
        if name == base:
            scored_keep = base_payload["strict_keep"] & frozen_mask
            hist_scored = hist_fn(tp._payload_with_keep(base_payload, scored_keep),
                                  tp._payload_with_keep(base_payload, scored_keep))
            hist_by_split = {}
            for sp in ("train", "val", "test"):
                m = scored_keep & (base_payload["split_start"] == sp)
                hist_by_split[sp] = hist_fn(tp._payload_with_keep(base_payload, m),
                                            tp._payload_with_keep(base_payload, m))
        else:
            hist_scored = hist_fn(
                tp._payload_with_keep(base_payload, base_payload["strict_keep"] & frozen_mask),
                tp._payload_with_keep(payloads[name], payloads[name]["strict_keep"] & frozen_mask))
            hist_by_split = {}
            for sp in ("train", "val", "test"):
                mb = base_payload["strict_keep"] & frozen_mask & (base_payload["split_start"] == sp)
                mv = payloads[name]["strict_keep"] & frozen_mask & (payloads[name]["split_start"] == sp)
                hist_by_split[sp] = hist_fn(tp._payload_with_keep(base_payload, mb),
                                            tp._payload_with_keep(payloads[name], mv))
        hist_bundle = {
            "all_common_kept": dict(hist_all, top_changed_columns=tp._top_history_columns(hist_all)),
            "scored_common_kept": dict(hist_scored, top_changed_columns=tp._top_history_columns(hist_scored)),
            "scored_by_split": {
                sp: dict(hist_by_split[sp], top_changed_columns=tp._top_history_columns(hist_by_split[sp]))
                for sp in ("train", "val", "test")
            },
        }
        # Compare v2 history rates with v1 reference numbers.
        v1_hist = v1_cmp["variants"][name]["history_changes_vs_minute_start"]
        hist_equal_v1 = bool(
            abs(float(hist_bundle["all_common_kept"]["row_any_change_rate"])
                - float(v1_hist["all_common_kept"]["row_any_change_rate"])) <= 1e-12
            and abs(float(hist_bundle["scored_common_kept"]["row_any_change_rate"])
                    - float(v1_hist["scored_common_kept"]["row_any_change_rate"])) <= 1e-12
            and int(hist_bundle["all_common_kept"]["n_common_kept"]) == int(v1_hist["all_common_kept"]["n_common_kept"])
            and int(hist_bundle["scored_common_kept"]["n_common_kept"]) == int(v1_hist["scored_common_kept"]["n_common_kept"])
        )
        large = tp._large_effects(cfg, base_analysis, analysis, fit_diffs, hist_bundle)
        sc = analysis["sample_counts"]
        ex = analysis["exclusions"]
        cov = coverage[name]
        v1_ref = V1_MISSING_FLOWS_BY_VARIANT[name]
        entry = {
            "variant": name,
            "time_assumption": analysis["time_assumption"],
            "offset_seconds": cfg["time_assumptions"][name]["offset_seconds"],
            "time_offset_us": int(analysis["time_offset_us"]),
            "fit": tp._fit_to_json(fit),
            "fit_diffs_vs_minute_start": fit_diffs,
            "top_fit_changes_vs_minute_start": tp._top_fit_changes(base_fit, fit, fit_diffs, fit_names),
            "sample_counts": sc,
            "exclusions": {
                "total_observations": ex.get("total_observations"),
                "total_excluded": ex.get("total_excluded"),
                "total_kept": ex.get("total_kept"),
                "by_reason_all": ex.get("by_reason_all"),
                "by_reason_canonical": ex.get("by_reason_canonical"),
                "by_reason_scored_keys": ex.get("by_reason_scored_keys"),
                "excluded_by_start_split_all": ex.get("excluded_by_start_split_all"),
                "excluded_by_start_split_scored_keys": ex.get("excluded_by_start_split_scored_keys"),
            },
            "history_changes_vs_minute_start": hist_bundle,
            "history_changes_equal_to_v1": hist_equal_v1,
            "v1_vs_v2": v1v2,
            "target_coverage": cov,
            "fingerprint_changes_vs_minute_start": fp_changes,
            "large_effects": large,
            "fit_ranges": {
                "scoring_fit_rows": fit.get("fit_ranges", {}).get("scoring_fit_rows"),
                "node_graph_totals": fit.get("fit_ranges", {}).get("node_graph_totals"),
                "aux_graph_totals": fit.get("fit_ranges", {}).get("aux_graph_totals"),
                "node_graph_windows": fit.get("fit_ranges", {}).get("node_graph_windows"),
                "target_window_counts": fit.get("target_window_counts"),
            },
            "alignment": analysis.get("alignment"),
            "stream_input_columns": analysis.get("stream_input_columns"),
            "masks_ok": bool(sc.get("masks_ok")),
        }
        variants_out[name] = entry

        # ---- independent cross-checks against availability sensitivity ----
        if avail_report is not None:
            av = avail_report["variants"][name]
            exp_scored = {sp: int(av["universes"]["scored_old"]["groups"][sp]["strict_eligible"])
                          for sp in ("train", "val", "test")}
            exp_cross_scored = int(av["universes"]["scored_old"]["groups"]["all"]["cross_split_online"])
            exp_pending_scored = int(av["universes"]["scored_old"]["groups"]["all"]["pending_online"])
            exp_context_all = int(av["universes"]["all_nonblank_records"]["groups"]["all"]["strict_eligible"])
            exp_context_canon = int(av["universes"]["canonical_observations"]["groups"]["all"]["strict_eligible"])
            got_scored = {sp: int(sc["scored_strict"]["by_split"][sp]) for sp in ("train", "val", "test")}
            got_cross = int(sc["scored_excluded"]["by_reason"].get("cross_split_online", 0))
            got_pending = int(sc["scored_excluded"]["by_reason"].get("pending_online", 0))
            checks = {
                "scored_strict_by_split_matches_availability": got_scored == exp_scored,
                "scored_strict_by_split_expected": exp_scored,
                "scored_strict_by_split_observed": got_scored,
                "scored_strict_by_split_matches_v1_expected": got_scored == EXPECTED_SCORED_STRICT[name],
                "scored_excluded_cross_matches_availability": got_cross == exp_cross_scored,
                "scored_excluded_cross_expected": exp_cross_scored,
                "scored_excluded_cross_observed": got_cross,
                "scored_excluded_pending_matches_availability": got_pending == exp_pending_scored,
                "scored_excluded_pending_expected": exp_pending_scored,
                "scored_excluded_pending_observed": got_pending,
                "context_kept_total_matches_all_nonblank_availability":
                    int(sc["context_kept"]["total"]) == exp_context_all,
                "context_kept_total_expected": exp_context_all,
                "context_kept_total_observed": int(sc["context_kept"]["total"]),
                "context_kept_canonical_matches_availability":
                    int(sc["context_kept"]["canonical"]) == exp_context_canon,
                "context_kept_canonical_expected": exp_context_canon,
                "context_kept_canonical_observed": int(sc["context_kept"]["canonical"]),
                "target_windows_match_expected": cov["target_window_counts_match_expected"],
                "target_window_graphs_cover_targets": cov["graphs_cover_all_target_windows"],
                "missing_flow_count_zero": cov["missing_flow_count_v2"] == 0,
                "supervision_alignment_zero": cov["supervision_alignment_zero"],
                "n_supervised_equals_scored_total": cov["n_supervised_equals_scored_total"],
            }
            cross_checks[name] = checks

        # ---- CSV rows ----
        csv_rows.append({
            "variant": name,
            "offset_seconds": cfg["time_assumptions"][name]["offset_seconds"],
            "offset_us": int(analysis["time_offset_us"]),
            "target_windows_train": cov["target_window_graphs_by_split"]["train"],
            "target_windows_val": cov["target_window_graphs_by_split"]["val"],
            "target_windows_test": cov["target_window_graphs_by_split"]["test"],
            "target_windows_total": cov["target_window_graphs_rows"],
            "v1_graphs_train": V1_EXISTING_GRAPHS["train"],
            "v1_graphs_val": V1_EXISTING_GRAPHS["val"],
            "v1_graphs_test": V1_EXISTING_GRAPHS["test"],
            "missing_flow_count_v2": cov["missing_flow_count_v2"],
            "missing_flow_count_v1_reference": cov["missing_flow_count_v1_reference"],
            "v1_missing_flows_train": v1_ref["train"],
            "v1_missing_flows_val": v1_ref["val"],
            "v1_missing_flows_test": v1_ref["test"],
            "supervision_missing": cov["supervision_diffs"].get("missing"),
            "supervision_extra": cov["supervision_diffs"].get("extra"),
            "supervision_duplicate": cov["supervision_diffs"].get("duplicate"),
            "supervision_cross_partition": cov["supervision_diffs"].get("cross_partition"),
            "n_supervised_sum": cov["n_supervised_sum"],
            "n_supervised_equals_scored_total": cov["n_supervised_equals_scored_total"],
            "scored_strict_train": int(sc["scored_strict"]["by_split"]["train"]),
            "scored_strict_val": int(sc["scored_strict"]["by_split"]["val"]),
            "scored_strict_test": int(sc["scored_strict"]["by_split"]["test"]),
            "scored_strict_total": int(sc["scored_strict"]["total"]),
            "scored_excluded_total": int(sc["scored_excluded"]["total"]),
            "context_kept_total": int(sc["context_kept"]["total"]),
            "fit_rows": int(fit["fit_rows"]),
            "host_n_v2": int(fit["host"]["n"]),
            "service_n_v2": int(fit["service"]["n"]),
            "host_n_v1": int(v1_analysis["fit"]["host"]["n"]),
            "service_n_v1": int(v1_analysis["fit"]["service"]["n"]),
            "temporal_equal_to_v1": temporal_eq,
            "flow76_equal_to_v1": flow_eq,
            "history_payload_equal_to_v1": v1v2["history_payload_equal_to_v1"],
            "history_changes_equal_to_v1": hist_equal_v1,
            "host_max_abs_mean_diff_vs_v1": host_mean_diff,
            "host_max_abs_scale_diff_vs_v1": host_scale_diff,
            "service_max_abs_mean_diff_vs_v1": svc_mean_diff,
            "service_max_abs_scale_diff_vs_v1": svc_scale_diff,
            "temporal_max_abs_mean_diff_vs_v2_start": fit_diffs["temporal"].get("max_abs_mean_diff"),
            "temporal_max_abs_scale_diff_vs_v2_start": fit_diffs["temporal"].get("max_abs_scale_diff"),
            "flow76_max_abs_mean_diff_vs_v2_start": fit_diffs["flow76"].get("max_abs_mean_diff"),
            "flow76_max_abs_scale_diff_vs_v2_start": fit_diffs["flow76"].get("max_abs_scale_diff"),
            "host_max_abs_mean_diff_vs_v2_start": fit_diffs["host"].get("max_abs_mean_diff"),
            "host_max_abs_scale_diff_vs_v2_start": fit_diffs["host"].get("max_abs_scale_diff"),
            "service_max_abs_mean_diff_vs_v2_start": fit_diffs["service"].get("max_abs_mean_diff"),
            "service_max_abs_scale_diff_vs_v2_start": fit_diffs["service"].get("max_abs_scale_diff"),
            "history_any_change_rate_all": float(hist_all["row_any_change_rate"]),
            "history_any_change_rate_scored": float(hist_scored["row_any_change_rate"]),
            "history_max_column_change_rate_all": float(hist_all["per_column_max_change_rate"]),
            "history_max_column_change_rate_scored": float(hist_scored["per_column_max_change_rate"]),
            "large_effect_any": bool(large["any_large"]),
            "large_effect_components": ";".join(
                sorted({f"{f['component']}:{f['metric']}" for f in large["flags"]})),
        })
        v1v2_rows.append({
            "variant": name,
            "temporal_equal_to_v1": temporal_eq,
            "temporal_max_abs_mean_diff": fit_cmp["temporal"]["fields"].get("mean", {}).get("max_abs_diff"),
            "temporal_max_abs_scale_diff": fit_cmp["temporal"]["fields"].get("scale", {}).get("max_abs_diff"),
            "flow76_equal_to_v1": flow_eq,
            "flow76_max_abs_median_diff": fit_cmp["flow76"]["fields"].get("median", {}).get("max_abs_diff"),
            "flow76_max_abs_mean_diff": fit_cmp["flow76"]["fields"].get("mean", {}).get("max_abs_diff"),
            "flow76_max_abs_scale_diff": fit_cmp["flow76"]["fields"].get("scale", {}).get("max_abs_diff"),
            "flow76_missing_equal": fit_cmp["flow76"]["fields"].get("missing", {}).get("equal"),
            "host_n_v1": host_v1_n, "host_n_v2": host_v2_n, "host_n_diff": host_v2_n - host_v1_n,
            "host_max_abs_mean_diff": host_mean_diff,
            "host_max_abs_scale_diff": host_scale_diff,
            "host_max_rel_mean_diff": host_diff["fields"].get("mean", {}).get("max_rel_diff"),
            "host_max_rel_scale_diff": host_diff["fields"].get("scale", {}).get("max_rel_diff"),
            "service_n_v1": svc_v1_n, "service_n_v2": svc_v2_n, "service_n_diff": svc_v2_n - svc_v1_n,
            "service_max_abs_mean_diff": svc_mean_diff,
            "service_max_abs_scale_diff": svc_scale_diff,
            "service_max_rel_mean_diff": svc_diff["fields"].get("mean", {}).get("max_rel_diff"),
            "service_max_rel_scale_diff": svc_diff["fields"].get("scale", {}).get("max_rel_diff"),
            "history_payload_equal_to_v1": v1v2["history_payload_equal_to_v1"],
            "history_features_max_abs_diff": hist_v1v2.get("features_max_abs_diff"),
            "history_strict_keep_mismatch": hist_v1v2.get("strict_keep_mismatch"),
            "history_changes_equal_to_v1": hist_equal_v1,
            "sample_counts_equal_to_v1": v1v2["sample_counts_equal_to_v1"],
        })
        for sp in ("train", "val", "test"):
            target_rows.append({
                "variant": name,
                "split": sp,
                "expected_target_windows": EXPECTED_TARGET_WINDOWS[name][sp],
                "v2_target_window_graphs": cov["target_window_graphs_by_split"][sp],
                "v2_target_windows_csv": cov["target_windows_csv_by_split"][sp],
                "v1_existing_graphs": V1_EXISTING_GRAPHS[sp],
                "new_target_graphs": cov["new_target_graphs_by_split"][sp],
                "v1_missing_flows_reference": v1_ref[sp],
                "v2_missing_flow_count": cov["missing_flow_count_v2"],
                "graphs_cover_all_targets": cov["graphs_cover_all_target_windows"],
                "supervision_alignment_zero": cov["supervision_alignment_zero"],
                "old_start_scored_windows": (cov["old_start_scored_windows_by_split"] or {}).get(sp),
                "n_supervised_sum": cov["n_supervised_sum"],
                "scored_strict_split": int(sc["scored_strict"]["by_split"][sp]),
            })
        target_rows.append({
            "variant": name,
            "split": "total",
            "expected_target_windows": int(sum(EXPECTED_TARGET_WINDOWS[name].values())),
            "v2_target_window_graphs": cov["target_window_graphs_rows"],
            "v2_target_windows_csv": cov["target_windows_csv_rows"],
            "v1_existing_graphs": int(sum(V1_EXISTING_GRAPHS.values())),
            "new_target_graphs": int(sum(cov["new_target_graphs_by_split"].values())),
            "v1_missing_flows_reference": int(v1_ref["total"]),
            "v2_missing_flow_count": cov["missing_flow_count_v2"],
            "graphs_cover_all_targets": cov["graphs_cover_all_target_windows"],
            "supervision_alignment_zero": cov["supervision_alignment_zero"],
            "old_start_scored_windows": int(sum((cov["old_start_scored_windows_by_split"] or {}).values())) if cov["old_start_scored_windows_by_split"] else None,
            "n_supervised_sum": cov["n_supervised_sum"],
            "scored_strict_split": int(sc["scored_strict"]["total"]),
        })

    # ---- require all expected v2 coverage/supervision/equality conditions ----
    failures: List[str] = []
    for name in variants:
        c = cross_checks.get(name, {})
        for k, v in c.items():
            if k.endswith("expected") or k.endswith("observed") or k == "scored_strict_by_split_observed":
                continue
            if isinstance(v, bool) and not v:
                failures.append(f"{name}:{k}")
        cov = coverage[name]
        if not cov["target_window_counts_match_expected"]:
            failures.append(f"{name}:coverage_target_windows_mismatch")
        if not cov["graphs_counts_match_expected"]:
            failures.append(f"{name}:graph_counts_mismatch")
        if not cov["graphs_cover_all_target_windows"]:
            failures.append(f"{name}:graphs_do_not_cover_target_windows")
        if cov["missing_flow_count_v2"] != 0:
            failures.append(f"{name}:missing_flow_count={cov['missing_flow_count_v2']}")
        if cov["supervision_alignment_zero"] is not True:
            failures.append(f"{name}:supervision_alignment_not_zero:{cov['supervision_diffs']}")
        if cov["n_supervised_equals_scored_total"] is not True:
            failures.append(f"{name}:n_supervised!=scored_total")
        v1v2 = variants_out[name]["v1_vs_v2"]
        if v1v2["temporal_equal_to_v1"] is not True:
            failures.append(f"{name}:temporal_not_equal_to_v1")
        if v1v2["flow76_equal_to_v1"] is not True:
            failures.append(f"{name}:flow76_not_equal_to_v1")
        if v1v2["history_payload_equal_to_v1"] is not True:
            failures.append(f"{name}:history_payload_not_equal_to_v1")
        if variants_out[name]["history_changes_equal_to_v1"] is not True:
            failures.append(f"{name}:history_changes_not_equal_to_v1")
        if not variants_out[name]["masks_ok"]:
            failures.append(f"{name}:masks_ok_false")
    if failures:
        raise RuntimeError(f"strict v2 checks failed: {failures}")

    report = {
        "status": "ok",
        "engine": "p2-strict v2 scripts/p2/strict_v2.py CLI (analyze_strict_v2, --write-features); "
                  f"{cfg['inputs']['strict_config']}",
        "strict_v2_code_hashes": code_at_start,
        "strict_v2_code_hashes_per_variant": code_hashes_per_variant,
        "v1_reference": {
            "run": ref["run"],
            "preserved_checksums": ref["checksums"],
            "v1_missing_flow_count_minute_start": V1_MISSING_FLOWS_MINUTE_START,
            "v1_missing_flows_by_split_minute_start": V1_MISSING_FLOWS_BY_SPLIT_MINUTE_START,
            "v1_existing_graphs_by_split": dict(V1_EXISTING_GRAPHS),
            "v1_missing_flows_by_variant_reference": {k: dict(v) for k, v in V1_MISSING_FLOWS_BY_VARIANT.items()},
        },
        "expected": {
            "target_windows_by_split": {k: dict(v) for k, v in EXPECTED_TARGET_WINDOWS.items()},
            "scored_strict_by_split": {k: dict(v) for k, v in EXPECTED_SCORED_STRICT.items()},
            "missing_flow_count": {k: 0 for k in tp.EXPECTED_VARIANTS},
            "v1_missing_flow_count_minute_start": V1_MISSING_FLOWS_MINUTE_START,
        },
        "reference": "minute_start",
        "thresholds": cfg["strict_comparison"]["thresholds"],
        "large_effect_definition": cfg["strict_comparison"]["large_effect_definition"],
        "feature_names": fit_names,
        "variants": variants_out,
        "cross_checks_with_availability": cross_checks,
        "cross_checks_all_passed": bool(all(
            all(v for k, v in c.items()
                if isinstance(v, bool) and ("matches" in k or "cover" in k or "zero" in k or "equals" in k))
            for c in cross_checks.values())) if cross_checks else None,
        "v1_vs_v2_summary": {
            name: {
                "temporal_equal_to_v1": variants_out[name]["v1_vs_v2"]["temporal_equal_to_v1"],
                "flow76_equal_to_v1": variants_out[name]["v1_vs_v2"]["flow76_equal_to_v1"],
                "history_payload_equal_to_v1": variants_out[name]["v1_vs_v2"]["history_payload_equal_to_v1"],
                "history_changes_equal_to_v1": variants_out[name]["history_changes_equal_to_v1"],
                "sample_counts_equal_to_v1": variants_out[name]["v1_vs_v2"]["sample_counts_equal_to_v1"],
                "host_n_v1": variants_out[name]["v1_vs_v2"]["host"]["n_v1"],
                "host_n_v2": variants_out[name]["v1_vs_v2"]["host"]["n_v2"],
                "host_max_abs_mean_diff": variants_out[name]["v1_vs_v2"]["host"]["max_abs_mean_diff"],
                "host_max_abs_scale_diff": variants_out[name]["v1_vs_v2"]["host"]["max_abs_scale_diff"],
                "service_n_v1": variants_out[name]["v1_vs_v2"]["service"]["n_v1"],
                "service_n_v2": variants_out[name]["v1_vs_v2"]["service"]["n_v2"],
                "service_max_abs_mean_diff": variants_out[name]["v1_vs_v2"]["service"]["max_abs_mean_diff"],
                "service_max_abs_scale_diff": variants_out[name]["v1_vs_v2"]["service"]["max_abs_scale_diff"],
            } for name in variants
        },
        "history_method": ("v2 history_change_summary over raw (pre-standardization) 23 history columns; "
                           "common strictly kept flows keyed by (session, record); scored_* restricts to "
                           "frozen old scoring keys; per split uses start split."),
        "limitations": [
            "Strict v2 results are conditional on p2-strict v2 target-window definition and the label-free raw observation layer.",
            "minute_start is a simulation/earliest-start assumption; minute_end is a conditional upper bound under floor/left-truncation only.",
            "Public data cannot establish real second-level availability; these are not M3 training results.",
        ],
    }
    tp.write_json(out / "strict_variant_comparison.json", report)
    tp.write_csv(out / "strict_variant_comparison.csv", csv_rows, _STRICT_V2_CSV_COLUMNS)
    tp.write_csv(out / "v1_v2_fit_comparison.csv", v1v2_rows, _V1_V2_CSV_COLUMNS)
    tp.write_csv(out / "v2_target_coverage.csv", target_rows, _TARGET_CSV_COLUMNS)
    return report


_STRICT_V2_CSV_COLUMNS = [
    "variant", "offset_seconds", "offset_us",
    "target_windows_train", "target_windows_val", "target_windows_test", "target_windows_total",
    "v1_graphs_train", "v1_graphs_val", "v1_graphs_test",
    "missing_flow_count_v2", "missing_flow_count_v1_reference",
    "v1_missing_flows_train", "v1_missing_flows_val", "v1_missing_flows_test",
    "supervision_missing", "supervision_extra", "supervision_duplicate", "supervision_cross_partition",
    "n_supervised_sum", "n_supervised_equals_scored_total",
    "scored_strict_train", "scored_strict_val", "scored_strict_test", "scored_strict_total",
    "scored_excluded_total", "context_kept_total", "fit_rows",
    "host_n_v2", "service_n_v2", "host_n_v1", "service_n_v1",
    "temporal_equal_to_v1", "flow76_equal_to_v1", "history_payload_equal_to_v1", "history_changes_equal_to_v1",
    "host_max_abs_mean_diff_vs_v1", "host_max_abs_scale_diff_vs_v1",
    "service_max_abs_mean_diff_vs_v1", "service_max_abs_scale_diff_vs_v1",
    "temporal_max_abs_mean_diff_vs_v2_start", "temporal_max_abs_scale_diff_vs_v2_start",
    "flow76_max_abs_mean_diff_vs_v2_start", "flow76_max_abs_scale_diff_vs_v2_start",
    "host_max_abs_mean_diff_vs_v2_start", "host_max_abs_scale_diff_vs_v2_start",
    "service_max_abs_mean_diff_vs_v2_start", "service_max_abs_scale_diff_vs_v2_start",
    "history_any_change_rate_all", "history_any_change_rate_scored",
    "history_max_column_change_rate_all", "history_max_column_change_rate_scored",
    "large_effect_any", "large_effect_components",
]
_V1_V2_CSV_COLUMNS = [
    "variant",
    "temporal_equal_to_v1", "temporal_max_abs_mean_diff", "temporal_max_abs_scale_diff",
    "flow76_equal_to_v1", "flow76_max_abs_median_diff", "flow76_max_abs_mean_diff",
    "flow76_max_abs_scale_diff", "flow76_missing_equal",
    "host_n_v1", "host_n_v2", "host_n_diff", "host_max_abs_mean_diff", "host_max_abs_scale_diff",
    "host_max_rel_mean_diff", "host_max_rel_scale_diff",
    "service_n_v1", "service_n_v2", "service_n_diff", "service_max_abs_mean_diff",
    "service_max_abs_scale_diff", "service_max_rel_mean_diff", "service_max_rel_scale_diff",
    "history_payload_equal_to_v1", "history_features_max_abs_diff", "history_strict_keep_mismatch",
    "history_changes_equal_to_v1", "sample_counts_equal_to_v1",
]
_TARGET_CSV_COLUMNS = [
    "variant", "split", "expected_target_windows", "v2_target_window_graphs", "v2_target_windows_csv",
    "v1_existing_graphs", "new_target_graphs", "v1_missing_flows_reference", "v2_missing_flow_count",
    "graphs_cover_all_targets", "supervision_alignment_zero", "old_start_scored_windows",
    "n_supervised_sum", "scored_strict_split",
]


# ---------------------------------------------------------------------------
# main run
# ---------------------------------------------------------------------------
def run_time_precision_v2(args) -> int:
    t0_wall = tp.now_iso()
    t0 = time.time()
    cfg_path = Path(args.config).resolve()
    if not cfg_path.exists():
        print(f"REFUSE: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = tp.load_config(cfg_path)
    validate_v2_config(cfg)
    run_id = str(args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")).replace("/", "_")
    out = ROOT / "results/p2" / f"time_precision_v2_{run_id}"
    if out.exists():
        print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    command_log: List[Dict[str, Any]] = []
    main_cmd = {
        "step": "main",
        "command": " ".join([".venv/bin/python", "-B", "scripts/p2/time_precision_v2.py"] + list(sys.argv[1:])),
        "argv": [sys.executable] + list(sys.argv),
        "cwd": str(Path.cwd()),
        "started_at": tp.now_iso(),
        "exit_code": None,
    }
    command_log.append(main_cmd)

    # ---- v1 preservation check + hashes/protocol BEFORE any computation ----
    v1_root = ROOT / cfg["inputs"]["v1_reference_run"]
    v1_checksums_at_start = verify_checksums_dir(v1_root)
    if not v1_checksums_at_start["ok"]:
        raise RuntimeError(f"v1 run 1134 checksums failed before v2 run: {v1_checksums_at_start}")
    code_rel = [
        "scripts/p2/time_precision_v2.py",
        "configs/p2/time_precision_v2.yaml",
        "scripts/p2/time_precision.py",
        "configs/p2/time_precision.yaml",
        "tests/p2/test_time_precision.py",
        "tests/p2/test_time_precision_v2.py",
        "docs/111-P2严格隔离复核与评分图覆盖审计.md",
    ]
    for extra in (cfg["inputs"].get("raw_observations_module"),
                  cfg["inputs"].get("strict_module"),
                  cfg["inputs"].get("strict_config"),
                  cfg["inputs"].get("strict_builder"),
                  "scripts/p2/strict_v2_fold_cache.py"):
        if extra and extra not in code_rel:
            code_rel.append(extra)
    code_hashes = {rel: tp.sha256_file(ROOT / rel) for rel in code_rel if (ROOT / rel).exists()}
    input_rels = [
        cfg["inputs"]["split_manifest"], cfg["inputs"]["m2_split_epochs"],
        cfg["inputs"]["clean_summary"],
    ] + [f"{cfg['inputs']['raw_dir']}/{s}" for s in cfg["inputs"]["sessions"]]
    input_hashes = {rel: tp.sha256_file(ROOT / rel) for rel in input_rels if (ROOT / rel).exists()}
    v1_manifest_sha = tp.sha256_file(v1_root / "manifest.json")
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    git_status = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True,
                                text=True).stdout
    protocol = {
        "run_id": run_id,
        "stage": "P2 time precision sensitivity v2 (docs/111 target-window fix)",
        "started_at": t0_wall,
        "status": "running",
        "guide": {"path": cfg["guide"]["path"], "sha256": code_hashes.get(cfg["guide"]["path"])},
        "config": str(cfg_path.relative_to(ROOT)), "config_sha256": tp.sha256_file(cfg_path),
        "v1_reference_run": cfg["inputs"]["v1_reference_run"],
        "v1_manifest_sha256": v1_manifest_sha,
        "v1_checksums_at_start": v1_checksums_at_start,
        "time_assumptions": {k: {kk: v[kk] for kk in ("offset_seconds", "offset_us", "role", "is_observation", "simulation", "conditional") if kk in v}
                             for k, v in cfg["time_assumptions"].items() if k in tp.EXPECTED_VARIANTS},
        "raw_timestamp_expectations": cfg["raw_timestamp"],
        "availability_rule": cfg["availability_rule"],
        "strict_v2_expectations": cfg["strict_comparison"],
        "v1_gap_reference": cfg["v1_gap_reference"],
        "assumption_statement": tp.assumption_statement(cfg),
        "code_sha256_at_start": code_hashes,
        "inputs_sha256": input_hashes,
        "scope": "read-only audit + v2 strict rerun; new files only under results/p2/time_precision_v2_<run_id>; v1 1134/1127 and v1 code/config untouched; no M3/M4 training",
        "planned_artifacts": cfg["outputs"]["artifacts"],
        "commands": [
            ".venv/bin/python -B scripts/p2/time_precision_v2.py --run-id " + run_id,
            ".venv/bin/python -B -m unittest tests.p2.test_time_precision tests.p2.test_time_precision_v2 -v",
            "p2-strict v2 CLI for minute_start/minute_mid/minute_end (exact command in command_log.json)",
        ],
        "notes": [
            "protocol written before any computation; output directory creation refuses overwrite",
            "v1 run 1134 checksums verified at start and end; v1 code/config/tests are hashed but not edited",
            "the v2 strict generator is scripts/p2/strict_v2.py + configs/p2/features_strict_v2.yaml for all three variants",
            "availability sensitivity is recomputed and expected unchanged from v1",
        ],
    }
    tp.write_json(out / "protocol.json", protocol)
    print(f"[run] {run_id} -> {out.relative_to(ROOT)}", flush=True)

    # ---- raw timestamp scan ----
    t_raw = time.time()
    raw_scan = tp.scan_raw_timestamp_precision(cfg)
    raw_scan["elapsed_s"] = round(time.time() - t_raw, 2)
    tp.write_json(out / "raw_timestamp_precision.json", raw_scan)
    print("[raw-scan] nonblank=%d blank=%d minute_fmt=%d seconds_fmt=%d all_ok=%s" % (
        raw_scan["aggregate"]["nonblank_rows"], raw_scan["aggregate"]["blank_rows"],
        raw_scan["aggregate"]["minute_format_rows"], raw_scan["aggregate"]["seconds_format_rows"],
        raw_scan["checks"]["all_ok"]), flush=True)

    # ---- observation layer + availability sensitivity (expected unchanged) ----
    raw_obs = tp.load_observations(cfg)
    if "time_precision_audit" in raw_obs:
        audit = raw_obs["time_precision_audit"]
        raw_scan["raw_observations_time_precision_audit"] = audit
        raw_scan["raw_layer_cross_check"] = {
            "observations_reported": audit.get("observations"),
            "valid_observations_reported": audit.get("valid_observations"),
            "seconds_nonzero": audit.get("seconds_nonzero"),
            "valid_seconds_nonzero": audit.get("valid_seconds_nonzero"),
            "microseconds_nonzero_valid": audit.get("microseconds_nonzero_valid"),
            "nanoseconds_nonzero_valid": audit.get("nanoseconds_nonzero_valid"),
            "all_zero_subminute_valid": audit.get("all_zero_subminute_valid"),
            "matches_raw_scan_nonblank": (
                int(audit.get("observations", -1)) == int(raw_scan["aggregate"]["nonblank_rows"])),
            "raw_layer_seconds_zero": bool(
                int(audit.get("valid_seconds_nonzero", 1)) == 0
                and bool(audit.get("all_zero_subminute_valid", False))),
        }
        tp.write_json(out / "raw_timestamp_precision.json", raw_scan)
        if int(audit.get("valid_seconds_nonzero", 1)) != 0 or not bool(
                audit.get("all_zero_subminute_valid", False)):
            raise RuntimeError("raw_observations time_precision_audit reports nonzero sub-minute fields")
    obs = raw_obs["observations"]
    if len(obs) != tp.EXPECTED_RAW_SCAN["nonblank_rows"]:
        raise ValueError(f"observation layer rows {len(obs)} != raw nonblank rows "
                         f"{tp.EXPECTED_RAW_SCAN['nonblank_rows']}")
    base_all = tp.prepare_observation_frame(obs)
    if int(base_all.attrs.get("flow_start_window_mismatch_with_source", 0)) != 0:
        raise ValueError("flow_start_window mismatch between source and floor(flow_start)")
    base = base_all[base_all["obs_valid"]].reset_index(drop=True)
    epoch_info = tp.load_epochs(cfg)
    avail_report, frames, csv_rows = tp.compute_availability_sensitivity(base, epoch_info, cfg)
    avail_report["run_id"] = run_id
    avail_report["generated_at"] = tp.now_iso()
    ms = avail_report["variants"]["minute_start"]["audit_baseline_comparison"]
    if not ms["table_matches_baseline"]:
        raise RuntimeError("minute_start scored crosstab does NOT match audit 108 baseline")
    if int(avail_report["variants"]["minute_start"]["universes"]["scored_old"]["groups"]["all"]["n_flows"]) != tp.EXPECTED_SCORED_OLD:
        raise RuntimeError("scored_old universe is not 704,738")
    # Compare availability sensitivity with v1 reference (must be unchanged).
    ref = load_v1_reference(cfg)
    avail_v1 = ref["availability"]
    avail_unchanged = {}
    for name in tp.EXPECTED_VARIANTS:
        v2g = avail_report["variants"][name]["universes"]
        v1g = avail_v1["variants"][name]["universes"]
        ok = True
        for universe in ("all_nonblank_records", "canonical_observations", "scored_old"):
            for group in ("all", "train", "val", "test", "Tue", "Wed", "ThuAM", "FriPortScan", "FriDDoS"):
                if json.dumps(v2g[universe]["groups"][group], sort_keys=True, default=str) != \
                        json.dumps(v1g[universe]["groups"][group], sort_keys=True, default=str):
                    ok = False
        avail_unchanged[name] = {
            "unchanged_vs_v1": ok,
            "scored_old": {k: v2g["scored_old"]["groups"]["all"][k]
                           for k in ("n_flows", "n_shifted", "pct_shifted", "cross_split_online",
                                     "pending_online", "strict_eligible")},
        }
    avail_report["v1_reference_comparison"] = {
        "v1_run": cfg["inputs"]["v1_reference_run"],
        "counts_unchanged": avail_unchanged,
        "all_unchanged": bool(all(x["unchanged_vs_v1"] for x in avail_unchanged.values())),
    }
    if not avail_report["v1_reference_comparison"]["all_unchanged"]:
        raise RuntimeError("v2 availability sensitivity differs from v1; expected unchanged")
    tp.write_json(out / "availability_sensitivity.json", avail_report)
    tp.write_csv(out / "availability_sensitivity.csv", csv_rows, tp.availability_csv_columns())
    print("[availability] minute_start baseline matches audit 108; all v2 counts unchanged vs v1", flush=True)
    # Free the large raw/availability frames before launching the three strict v2
    # processes (each loads its own raw layer and builds target graphs).
    del raw_obs, obs, base_all, base, frames, csv_rows, epoch_info

    # ---- strict v2 variants ----
    strict_report = run_strict_v2_variants(cfg, out, tp.EXPECTED_VARIANTS, command_log,
                                           avail_report, ref)

    # ---- tests (v1 + v2; v2 output tests read TIME_PRECISION_V2_OUT) ----
    tests_cmd = [".venv/bin/python", "-B", "-m", "unittest",
                 "tests.p2.test_time_precision", "tests.p2.test_time_precision_v2", "-v"]
    env = dict(os.environ)
    env["TIME_PRECISION_V2_OUT"] = str(out)
    tests_proc = subprocess.run([str(ROOT / tests_cmd[0])] + tests_cmd[1:], cwd=ROOT,
                                capture_output=True, text=True, env=env)
    (out / "test_output.txt").write_text(
        "$ " + " ".join(tests_cmd) + "\n[exit_code] " + str(tests_proc.returncode) + "\n\n"
        + tests_proc.stdout + ("\n[stderr]\n" + tests_proc.stderr if tests_proc.stderr else ""),
        encoding="utf-8")
    command_log.append({"step": "tests", "command": " ".join(tests_cmd),
                        "started_at": tp.now_iso(), "exit_code": int(tests_proc.returncode)})
    print(f"[tests] exit={tests_proc.returncode}", flush=True)

    # ---- v1 preservation re-check ----
    v1_checksums_at_end = verify_checksums_dir(v1_root)
    if not v1_checksums_at_end["ok"]:
        raise RuntimeError(f"v1 run 1134 checksums changed during v2 run: {v1_checksums_at_end}")

    # ---- report / command log / manifest / checksums ----
    main_cmd["exit_code"] = 0 if tests_proc.returncode == 0 else 1
    main_cmd["ended_at"] = tp.now_iso()
    write_report_v2(out, cfg, run_id, t0_wall, t0, raw_scan, avail_report, strict_report,
                    command_log, tests_proc.returncode, tests_cmd,
                    v1_checksums_at_start, v1_checksums_at_end)
    tp.write_json(out / "command_log.json", {
        "commands": command_log,
        "tests_exit_code": int(tests_proc.returncode),
        "strict_engine": strict_report.get("engine"),
        "v1_preserved": {"at_start": v1_checksums_at_start, "at_end": v1_checksums_at_end},
    })
    notes = cfg.get("process_notes", [])
    if notes:
        (out / "process_notes.md").write_text(
            "# Process notes\n\n" + "\n".join(f"- {n}" for n in notes) + "\n", encoding="utf-8")
    write_manifest_v2(out, cfg, run_id, t0_wall, t0, code_hashes, input_hashes, v1_manifest_sha,
                      git_head, git_status, command_log, tests_proc.returncode, raw_scan,
                      avail_report, strict_report, v1_checksums_at_start, v1_checksums_at_end)
    content = f"""#!/usr/bin/env bash
# Reproduce P2 time precision v2 run from the repository root.
# Usage: bash {out.relative_to(ROOT)}/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${{1:-$(date +%Y%m%d_%H%M%S)}}"
OUT="results/p2/time_precision_v2_${{NEW_ID}}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B scripts/p2/time_precision_v2.py --run-id "$NEW_ID" --config configs/p2/time_precision_v2.yaml
echo "new run: $OUT"
"""
    (out / "reproduce.sh").write_text(content, encoding="utf-8")
    (out / "reproduce.sh").chmod(0o755)
    write_manifest_v2(out, cfg, run_id, t0_wall, t0, code_hashes, input_hashes, v1_manifest_sha,
                      git_head, git_status, command_log, tests_proc.returncode, raw_scan,
                      avail_report, strict_report, v1_checksums_at_start, v1_checksums_at_end)
    tp.write_checksums(out)
    print(f"[done] {out.relative_to(ROOT)} elapsed={round(time.time() - t0, 1)}s tests_exit={tests_proc.returncode}",
          flush=True)
    return 0 if tests_proc.returncode == 0 else 1


def write_report_v2(out: Path, cfg: dict, run_id: str, t0_wall: str, t0: float,
                    raw_scan: dict, avail: dict, strict: dict, command_log: list,
                    tests_exit: int, tests_cmd: list, v1_start: dict, v1_end: dict) -> None:
    a_lines: List[str] = []
    a = a_lines.append
    def _g(x: Any) -> str:
        return "None" if x is None else f"{float(x):.6g}"
    v = strict["variants"]
    names = list(v)
    agg = raw_scan["aggregate"]
    a(f"# P2 时间精度与分钟内起点敏感性 v2 报告（run {run_id}）")
    a("")
    a("- 协议：[configs/p2/time_precision_v2.yaml](../../../configs/p2/time_precision_v2.yaml)；脚本：[scripts/p2/time_precision_v2.py](../../../scripts/p2/time_precision_v2.py)")
    a("- 依据：[docs/111](../../../docs/111-P2严格隔离复核与评分图覆盖审计.md)（严格 v2 评分图目标窗修复）；保留 [v1 run 1134](../time_precision_20261230_1134/report.md)、[v1 strict 1127](../m2_strict_20261230_1127/report.md) 与 v1 代码/配置/测试不变。")
    a("- 范围：**只读审计 + strict v2 三起点敏感性；未运行 M3/M4 训练；未改 datasets/P0/P1/M2/v1 旧产物；未 git commit。**")
    a("")
    a("## 1. 结论摘要")
    a("")
    a(f"1. **原始时间只有分钟精度（与 v1 相同）。** 五个公开 CSV 的 {agg['nonblank_rows']:,} 条非空观测记录全部为 `M/D/YYYY H:MM`；解析后 seconds=0、microseconds=0；{agg['blank_rows']:,} 条全空行（仅 ThuAM）Timestamp 为空（NaT）；唯一分钟 {agg['unique_timestamps']:,} 个。原始记录没有秒/亚秒字段，无法恢复精确秒数；也无法确认真实起点秒数是被向下取整、四舍五入还是丢弃。")
    a(f"2. **strict v2 目标窗修复已生效。** 评分目标按其可用窗 `(session, avail_window)` 建立目标图；minute_start 目标窗 **144 / 49 / 110**（v1 旧开始窗图 135 / 43 / 106），minute_mid **150 / 53 / 114**，minute_end **150 / 52 / 113**。v2 三变体 `missing_flow_count=0`；v1 minute_start 的 **19,348** 条无图评分流（train 517 / val 18,399 / test 432；Normal 513+1,284+432、Scan 4、DoS/DDoS 17,115）已全部覆盖；v1 旧图清单下 mid/end 参考缺口 20,973 / 66,002 亦归零。supervision 与严格评分键双向差集 missing/extra_supervised/extra_candidates/duplicate/cross_partition 均为 0，avail/split/y 错配 0，supports/by_split 一致；目标图 `n_supervised` 合计等于 strict 评分总数。")
    a("3. **可用性敏感性计数与 v1 完全一致。** 同一 raw 层、同一 offset 与同一可用性规则；v2 只改变严格建图的目标窗集合。scored_old 严格可用仍为 minute_start 201,051/222,284/280,401；minute_mid 200,815/222,088/280,401；minute_end 193,808/216,627/280,401；移动/跨切分/pending 计数逐项等于 v1。")
    a("4. **temporal 23 与 flow76 拟合与 v1 逐位相同；host/service 因目标图集扩大而重拟合。** 三种假设下 temporal/flow76 的 mean/scale/median/missing 与 v1 最大绝对差均为 0（训练评分键/特征未变）；host/service 使用 v2 目标训练图（minute_start 144 个 train 图 vs v1 135 个）重拟合，报告新旧节点数、均值与尺度差。历史 23 维 payload 与 v1 相同，跨变体历史变化率与 v1 相同。")
    a("5. **v2 三变体相对 minute_start 的敏感性仍然显著**：mid/end 均触发拟合统计（含 v2 目标图下更大的 host/service 变化）与历史大效应；end 另触发 >1% 严格样本变化；详见第 4 节。**公开集分钟级时间不能当作真实秒级在线表现**；`minute_start` 是模拟/最早起点假设，`minute_end` 仅在向下取整/左截断假设下是条件上界。")
    a("")
    a("## 2. strict v2 目标窗覆盖与监督对齐")
    a("")
    a("目标窗由最终可评分键的 `(session, avail_window, split)` 去重派生（非旧开始窗清单、非硬编码）；每个可用窗使用当窗全部严格可见流建图，仅监督掩码内流计损失/指标，无标签/上下文/重复行不计分母。逐变体输出见 `strict_<variant>/` 的 `target_windows.csv`、`target_window_graphs.csv`、`supervised_nodes.csv.gz`、`prediction_key_manifest.csv.gz`、`scoring_graph_alignment.json`。")
    a("")
    a("| 变体 | 目标窗 train/val/test | v2 目标图 train/val/test | v1 旧图 | 新增图 | v1 缺失流参考 | v2 missing_flow_count | supervision missing/extra/dup/cross | n_supervised 合计 | strict scored 合计 |")
    a("|---|---|---|---:|---:|---:|---:|---|---:|---:|")
    for name in names:
        c = v[name]["target_coverage"]
        gc = c["target_window_graphs_by_split"]
        exp = c["expected_target_windows_by_split"]
        sup = c["supervision_diffs"]
        a(f"| {name} | {exp['train']}/{exp['val']}/{exp['test']} | {gc['train']}/{gc['val']}/{gc['test']} | "
          f"{V1_EXISTING_GRAPHS['train']}/{V1_EXISTING_GRAPHS['val']}/{V1_EXISTING_GRAPHS['test']} | "
          f"{c['new_target_graphs_by_split']['train']}/{c['new_target_graphs_by_split']['val']}/{c['new_target_graphs_by_split']['test']} | "
          f"{c['missing_flow_count_v1_reference']:,} | {c['missing_flow_count_v2']} | "
          f"{sup.get('missing')}/{sup.get('extra')}/{sup.get('duplicate')}/{sup.get('cross_partition')} | "
          f"{c['n_supervised_sum']:,} | {c['scored_strict_total']:,} |")
    a("")
    for name in names:
        c = v[name]["target_coverage"]
        a(f"- {name}: target_window_graphs={c['target_window_graphs_rows']} 行；target_windows.csv={c['target_windows_csv_rows']} 行；"
          f"old_start_scored 窗={c['old_start_scored_windows_by_split']}（相对 v1 旧图减少 {c.get('old_start_dropped_vs_v1')}）；"
          f"supervised_nodes.csv.gz={c['supervised_nodes'].get('data_rows')} 行；"
          f"prediction_key_manifest.csv.gz={c['prediction_manifest'].get('data_rows')} 行；missing_flow_count={c['missing_flow_count_v2']}（v1 {c['missing_flow_count_v1_reference']:,}）；"
          f"graphs_cover_all_targets={c['graphs_cover_all_target_windows']}；resolved={c['resolved']}。")
        align = c.get("scoring_graph_alignment")
        if isinstance(align, dict):
            scalar = {k: x for k, x in align.items() if isinstance(x, (int, float, str, bool))}
            a(f"  - scoring_graph_alignment 标量摘要：{json.dumps(scalar, ensure_ascii=False)}")
    a("")
    a(f"- v1 参考缺口：minute_start 19,348 条（train 517 / val 18,399 / test 432）；v1 每变体若沿用旧图清单的参考缺失流为 {json.dumps({k: int(x['total']) for k, x in V1_MISSING_FLOWS_BY_VARIANT.items()}, ensure_ascii=False)}（仅参考；v1 只构建了 minute_start）。v2 三变体 missing_flow_count 均为 0，且目标图数与目标窗数一致。")
    a("- v2 supervision 与 `target_window_graphs.csv` 的 `n_supervised` 合计、strict 评分总数三者一致；目标图包含当窗严格可见流（`n_flows` 含 context-only/无标签/非监督流），未把延后完成流移回开始窗，也未为对齐旧图删除流。")
    a("")
    a("## 3. v1 ↔ v2 拟合/历史/样本对比")
    a("")
    a("| 变体 | temporal 23 = v1（maxΔmean/scale） | flow76 = v1（maxΔmedian/mean/scale） | history payload = v1（maxΔ） | sample counts = v1 | host n v1→v2（Δ），maxΔmean/scale | service n v1→v2（Δ），maxΔmean/scale |")
    a("|---|---|---|---|---|---|---|")
    for name in names:
        x = v[name]["v1_vs_v2"]
        t = x["temporal"]
        f = x["flow76"]
        h = x["history_payload"]
        ho = x["host"]
        se = x["service"]
        a(f"| {name} | {x['temporal_equal_to_v1']} ({t['fields'].get('mean',{}).get('max_abs_diff')} / {t['fields'].get('scale',{}).get('max_abs_diff')}) | "
          f"{x['flow76_equal_to_v1']} ({f['fields'].get('median',{}).get('max_abs_diff')} / {f['fields'].get('mean',{}).get('max_abs_diff')} / {f['fields'].get('scale',{}).get('max_abs_diff')}) | "
          f"{x['history_payload_equal_to_v1']} ({h.get('features_max_abs_diff')}) | {x['sample_counts_equal_to_v1']} | "
          f"{ho['n_v1']:,}→{ho['n_v2']:,} ({ho['n_diff']:+,})，{_g(ho.get('max_abs_mean_diff'))} / {_g(ho.get('max_abs_scale_diff'))} | "
          f"{se['n_v1']:,}→{se['n_v2']:,} ({se['n_diff']:+,})，{_g(se.get('max_abs_mean_diff'))} / {_g(se.get('max_abs_scale_diff'))} |")
    a("")
    a("- **temporal 23 与 flow76 逐位相同**：三种假设下 mean/scale/median/missing/fallback 数组与 v1 完全相等（最大绝对差 0），训练行数与类别支持不变。")
    a("- **host/service 是 v2 唯一变化的拟合部分**：训练目标图分钟起点从 135 个旧开始窗增至 144 个目标窗；旧/新节点数与均值/尺度差见上表与 [v1_v2_fit_comparison.csv](v1_v2_fit_comparison.csv)。若 v1 与 v2 的流/历史训练键和特征不变，则 temporal/flow76 必须一致，本 run 已逐位核验。")
    a("- **历史 payload 与 v1 逐位相同**（相同 23 列原始历史特征、相同 strict_keep、相同行键）；v2 跨变体历史变化率与 v1 相同（see §4.3）。")
    a("")
    a("## 4. v2 三变体敏感性")
    a("")
    a("### 4.1 样本数与排除")
    a("")
    a("| 变体 | 偏移 | v2 strict scored train / val / test | strict total | scored 排除 (cross / pending) | context kept | 拟合 n |")
    a("|---|---:|---|---:|---|---:|---:|")
    for name in names:
        e = v[name]
        sc = e["sample_counts"]
        ex = sc["scored_excluded"]
        ctx = sc["context_kept"]
        a(f"| {name} | +{e['offset_seconds']:.9g}s | {sc['scored_strict']['by_split']['train']:,} / {sc['scored_strict']['by_split']['val']:,} / {sc['scored_strict']['by_split']['test']:,} | "
          f"{sc['scored_strict']['total']:,} | {ex['total']:,} ({ex['by_reason'].get('cross_split_online',0):,} / {ex['by_reason'].get('pending_online',0):,}) | "
          f"{ctx['total']:,} | {e['fit']['fit_rows']:,} |")
    a("")
    a("### 4.2 v2 拟合统计相对 v2 minute_start 的差异")
    a("")
    a("| 变体 | temporal n | temporal maxΔmean / maxΔscale | flow76 n | flow76 maxΔmedian / mean / scale | host n | host maxΔmean / maxΔscale | service n | service maxΔmean / maxΔscale |")
    a("|---|---:|---|---:|---|---:|---|---:|---|")
    for name in names:
        e = v[name]
        fit = e["fit"]
        d = e["fit_diffs_vs_minute_start"]
        a(f"| {name} | {fit['temporal']['n']:,} | {d['temporal'].get('max_abs_mean_diff',0):.6g} / {d['temporal'].get('max_abs_scale_diff',0):.6g} | "
          f"{fit['flow76']['n']:,} | {d['flow76'].get('max_abs_median_diff',0):.6g} / {d['flow76'].get('max_abs_mean_diff',0):.6g} / {d['flow76'].get('max_abs_scale_diff',0):.6g} | "
          f"{fit['host']['n']:,} | {d['host'].get('max_abs_mean_diff',0):.6g} / {d['host'].get('max_abs_scale_diff',0):.6g} | "
          f"{fit['service']['n']:,} | {d['service'].get('max_abs_mean_diff',0):.6g} / {d['service'].get('max_abs_scale_diff',0):.6g} |")
    a("")
    a(f"- 数值容差：atol={strict['thresholds']['numerical_atol']}；大效应阈值：样本变化 >{strict['thresholds']['sample_count_relative_large_effect']*100:.1f}%、拟合统计绝对差 >{strict['thresholds']['fit_stat_abs_large_effect']}、历史任列变化率 >{strict['thresholds']['history_change_fraction_large_effect']*100:.1f}%。")
    for name in names[1:]:
        top = v[name]["top_fit_changes_vs_minute_start"]
        parts = []
        for key in ("temporal", "flow76", "host", "service"):
            for field in ("mean", "scale"):
                if field in top[key]:
                    t = top[key][field]
                    parts.append(f"{key} {field} {t['max_abs_diff']:.6g}（rel {t['max_rel_diff']*100:.2f}%，`{t['feature']}`）")
        a(f"- {name} 相对 v2 minute_start 的最大拟合变化：" + "；".join(parts) + "。")
    a("")
    a("### 4.3 历史特征变化（相对 v2 minute_start，与 v1 相同）")
    a("")
    a("| 变体 | all common kept n | 任列变化率 | 最大单列变化率 | scored common n | scored 任列变化率 | scored 最大单列变化率 | = v1 |")
    a("|---|---:|---:|---:|---:|---:|---:|---|")
    for name in names:
        h = v[name]["history_changes_vs_minute_start"]
        ha = h["all_common_kept"]
        hs = h["scored_common_kept"]
        a(f"| {name} | {ha['n_common_kept']:,} | {ha['row_any_change_rate']*100:.4f}% | {ha['per_column_max_change_rate']*100:.4f}% | "
          f"{hs['n_common_kept']:,} | {hs['row_any_change_rate']*100:.4f}% | {hs['per_column_max_change_rate']*100:.4f}% | {v[name]['history_changes_equal_to_v1']} |")
    a("")
    for name in names[1:]:
        h = v[name]["history_changes_vs_minute_start"]
        top_all = h["all_common_kept"]["top_changed_columns"][:3]
        top_sc = h["scored_common_kept"]["top_changed_columns"][:3]
        a(f"- {name} 最大变化列：all common kept = " + ", ".join(f"`{c['column']}` {c['change_rate']*100:.2f}%" for c in top_all) +
          "；scored common = " + ", ".join(f"`{c['column']}` {c['change_rate']*100:.2f}%" for c in top_sc) + "。")
        sp = h["scored_by_split"]
        a(f"  - scored 按 start split 任列变化率：train {sp['train']['row_any_change_rate']*100:.4f}%（n={sp['train']['n_common_kept']:,}）、"
          f"val {sp['val']['row_any_change_rate']*100:.4f}%（n={sp['val']['n_common_kept']:,}）、test {sp['test']['row_any_change_rate']*100:.4f}%（n={sp['test']['n_common_kept']:,}）。")
    a("")
    a("### 4.4 大效应与条件检查")
    a("")
    a("| 变体 | 大效应 | 触发项 |")
    a("|---|---|---|")
    for name in names:
        le = v[name]["large_effects"]
        comps = "; ".join(sorted({f"{f['component']}:{f['metric']}" for f in le["flags"]})) or "—"
        a(f"| {name} | {'是' if le['any_large'] else '否'} | {comps} |")
    a("")
    a(f"- 与可用性敏感性独立交叉核对：全部通过 = **{strict.get('cross_checks_all_passed')}**；目标窗与目标图数、missing_flow_count=0、supervision 四类差集=0、n_supervised=strict scored、temporal/flow/history 与 v1 相等均通过。")
    a("- 逐变体完整 v2 输出：`strict_<variant>/strict_analysis.json`、`strict_fit_stats.npz`、`strict_features.npz`、`target_windows.csv`、`target_window_graphs.csv`、`supervised_nodes.csv.gz`、`prediction_key_manifest.csv.gz`、`scoring_graph_alignment.json`、`cli_stdout.txt`。")
    a("")
    a("### 4.5 可用性敏感性（与 v1 完全一致）")
    a("")
    a("| 变体 | 偏移 | scored 移动流数 | 占比 | scored cross | scored pending | 严格可用 train/val/test | canonical strict total |")
    a("|---|---:|---:|---:|---:|---:|---|---:|")
    for name in names:
        g = avail["variants"][name]["universes"]["scored_old"]["groups"]
        u = avail["variants"][name]["universes"]["canonical_observations"]["groups"]["all"]
        e = avail["variants"][name]["audit_baseline_comparison"]["observed_strict_eligible"]
        a(f"| {name} | +{cfg['time_assumptions'][name]['offset_seconds']:.9g}s | {g['all']['n_shifted']:,} | {g['all']['pct_shifted']:.4f}% | "
          f"{g['all']['cross_split_online']:,} | {g['all']['pending_online']:,} | {e['train']:,} / {e['val']:,} / {e['test']:,} | {u['strict_eligible']:,} |")
    a("")
    a(f"- minute_start 旧评分表与 audit 108 逐格一致 = {avail['variants']['minute_start']['audit_baseline_comparison']['table_matches_baseline']}；三变体计数与 v1 逐项相同 = {avail.get('v1_reference_comparison', {}).get('all_unchanged')}。")
    a("- 可用性规则/offset/原始层未变；只有 strict 建图目标窗从旧开始窗改为评分目标可用窗。移动/跨切分/pending/严格可用数与 v1 报告 [availability_sensitivity.csv](../time_precision_20261230_1134/availability_sensitivity.csv) 一致，本 run 的 [availability_sensitivity.csv](availability_sensitivity.csv) 为独立重算结果。")
    a("")
    a("## 5. 原始时间精度与假设约束")
    a("")
    a("| 文件 | 数据行 | 非空行 | 全空行 | 分钟格式行 | 秒格式行 | 唯一时间戳 |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for fn, st in raw_scan["files"].items():
        short = fn.replace("Friday-WorkingHours-Afternoon-", "Fri-").replace(".pcap_ISCX.csv", "")
        a(f"| {short} | {st['total_data_rows']:,} | {st['nonblank_rows']:,} | {st['blank_rows']:,} | {st['minute_format_rows']:,} | {st['seconds_format_rows']:,} | {st['unique_timestamps']:,} |")
    a("")
    a(f"- 全空行 Timestamp 均为空（{agg['blank_rows_with_timestamp']} 条带时间戳）；空串解析 NaT={agg['blank_timestamp_parses_to_nat']}；解析秒/微秒≠0={agg['parsed_seconds_nonzero']}/{agg['parsed_microseconds_nonzero']}；与 v1 相同的分钟精度事实。")
    a("- 时钟修正仍为 schedule-supported、非 packet-verified；`minute_start` 是模拟/最早起点；`minute_mid` 中心敏感性；`minute_end` 仅在向下取整/左截断假设下为条件上界。")
    a("- **公开集不能建立真实秒级可用性**；真实 15 秒延迟引用 VM/P1 精确时间戳链路：P1-2 30 分钟 15 秒窗发布间隔 P95 15.114s、窗末到写盘 P95 1,517.91ms；M0 v2 20 分钟 15 秒窗发布间隔 P95 15.122s、窗末到写盘 P95 1,490.76ms；P1-4 15s/60s 首个正确告警窗末 15s/60s（docs/104、docs/108）。")
    a("")
    a("## 6. 测试、命令与证据")
    a("")
    a(f"- 命令：`{' '.join(tests_cmd)}`；退出码 **{tests_exit}**；完整输出见 [test_output.txt](test_output.txt)。测试覆盖 v1 边界/原始时间/敏感性/标签无关 + v2 目标窗覆盖/监督对齐/v1↔v2 相等性。")
    a(f"- v1 run 1134 校验和：运行前 {v1_start['n_ok']}/{v1_start['n_ok']+v1_start['n_fail']} OK；运行后 {v1_end['n_ok']}/{v1_end['n_ok']+v1_end['n_fail']} OK（保持原位）。")
    a("")
    a("| 步骤 | 命令 | 退出码 |")
    a("|---|---|---:|")
    for c in command_log:
        code = c.get("exit_code")
        if code is None and c.get("step") == "main":
            code = 0
        a(f"| {c['step']} | `{c['command']}` | {code} |")
    a("")
    a("## 7. 限制与不可声称")
    a("")
    for lim in tp.assumption_statement(cfg)["limitations"]:
        a(f"- {lim}")
    a("- 本报告未运行 M3/M4、未训练任何模型、不产生任何新模型指标；v2 是严格隔离/评分图覆盖修复后的时间敏感性，不是 M3 准入或性能证明。")
    a("- v2 目标窗覆盖只说明图清单与监督评分键对齐；共享批次、弱标签、独立终评不足仍按 110 号限制处理。")
    a("")
    a("## 8. 文件与过程记录")
    a("")
    a("- 本 run：[report.md](report.md)、[manifest.json](manifest.json)、[checksums.txt](checksums.txt)、[protocol.json](protocol.json)、[strict_variant_comparison.json](strict_variant_comparison.json)、[strict_variant_comparison.csv](strict_variant_comparison.csv)、[v2_target_coverage.csv](v2_target_coverage.csv)、[v1_v2_fit_comparison.csv](v1_v2_fit_comparison.csv)、[availability_sensitivity.json](availability_sensitivity.json)、[availability_sensitivity.csv](availability_sensitivity.csv)、[test_output.txt](test_output.txt)、[command_log.json](command_log.json)、[process_notes.md](process_notes.md)、[reproduce.sh](reproduce.sh)。")
    a("- 保留的 v1 参考：[time_precision_20261230_1134/report.md](../time_precision_20261230_1134/report.md)、[m2_strict_20261230_1127/report.md](../m2_strict_20261230_1127/report.md)；v1 代码/配置/测试未改。")
    a("- 过程记录：")
    for n in cfg.get("process_notes", []):
        a(f"  - {n}")
    a("")
    (out / "report.md").write_text("\n".join(a_lines) + "\n", encoding="utf-8")


def write_manifest_v2(out: Path, cfg: dict, run_id: str, t0_wall: str, t0: float,
                      code_hashes: dict, input_hashes: dict, v1_manifest_sha: str,
                      git_head: str, git_status: str, command_log: list, tests_exit: int,
                      raw_scan: dict, avail: dict, strict: dict,
                      v1_start: dict, v1_end: dict) -> None:
    files = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("manifest.json", "checksums.txt"):
            files.append({"path": str(p.relative_to(out)), "size": p.stat().st_size,
                          "sha256": tp.sha256_file(p)})
    v = strict["variants"]
    summary = {}
    for name in tp.EXPECTED_VARIANTS:
        c = v[name]["target_coverage"]
        v1v2 = v[name]["v1_vs_v2"]
        summary[name] = {
            "offset_us": v[name]["time_offset_us"],
            "target_windows_by_split": c["target_window_graphs_by_split"],
            "expected_target_windows_by_split": c["expected_target_windows_by_split"],
            "target_window_graphs_rows": c["target_window_graphs_rows"],
            "old_start_scored_windows_by_split": c["old_start_scored_windows_by_split"],
            "old_start_dropped_vs_v1": c.get("old_start_dropped_vs_v1"),
            "missing_flow_count_v2": c["missing_flow_count_v2"],
            "missing_flow_count_v1_reference": c["missing_flow_count_v1_reference"],
            "supervision_diffs": c["supervision_diffs"],
            "n_supervised_sum": c["n_supervised_sum"],
            "scored_strict_total": c["scored_strict_total"],
            "resolved": c["resolved"],
            "temporal_equal_to_v1": v1v2["temporal_equal_to_v1"],
            "flow76_equal_to_v1": v1v2["flow76_equal_to_v1"],
            "history_payload_equal_to_v1": v1v2["history_payload_equal_to_v1"],
            "history_changes_equal_to_v1": v[name]["history_changes_equal_to_v1"],
            "host_n_v1": v1v2["host"]["n_v1"], "host_n_v2": v1v2["host"]["n_v2"],
            "host_max_abs_mean_diff_vs_v1": v1v2["host"]["max_abs_mean_diff"],
            "host_max_abs_scale_diff_vs_v1": v1v2["host"]["max_abs_scale_diff"],
            "service_n_v1": v1v2["service"]["n_v1"], "service_n_v2": v1v2["service"]["n_v2"],
            "service_max_abs_mean_diff_vs_v1": v1v2["service"]["max_abs_mean_diff"],
            "service_max_abs_scale_diff_vs_v1": v1v2["service"]["max_abs_scale_diff"],
            "scored_strict": v[name]["sample_counts"]["scored_strict"]["by_split"],
            "fit_rows": v[name]["fit"]["fit_rows"],
            "history_any_change_rate_all": v[name]["history_changes_vs_minute_start"]["all_common_kept"]["row_any_change_rate"],
            "history_any_change_rate_scored": v[name]["history_changes_vs_minute_start"]["scored_common_kept"]["row_any_change_rate"],
            "large_effect_any": v[name]["large_effects"]["any_large"],
            "large_effect_components": sorted({f"{f['component']}:{f['metric']}" for f in v[name]["large_effects"]["flags"]}),
        }
    manifest = {
        "run_id": run_id,
        "stage": "P2 time precision sensitivity v2 (docs/111 target-window fix)",
        "status": "ok" if tests_exit == 0 else "tests_failed",
        "started_at": t0_wall,
        "ended_at": tp.now_iso(),
        "elapsed_s": round(time.time() - t0, 1),
        "guide": {"path": cfg["guide"]["path"], "sha256": code_hashes.get(cfg["guide"]["path"])},
        "git_head": git_head,
        "git_status_short_sha256": hashlib.sha256(git_status.encode()).hexdigest(),
        "host": {"platform": platform.platform(), "python": platform.python_version(),
                 "machine": platform.machine(), "cpu_count": os.cpu_count()},
        "environment": {"python": platform.python_version(), "pandas": pd.__version__,
                        "numpy": np.__version__, "pyyaml": yaml.__version__},
        "model_training": "not_run",
        "training_runs": 0,
        "code_sha256": code_hashes,
        "inputs_sha256": input_hashes,
        "v1_reference": {
            "run": cfg["inputs"]["v1_reference_run"],
            "manifest_sha256": v1_manifest_sha,
            "checksums_at_start": v1_start,
            "checksums_at_end": v1_end,
            "preserved": bool(v1_start["ok"] and v1_end["ok"] and v1_start["n_ok"] == v1_end["n_ok"]),
            "v1_code_config_tests": "unchanged; v1 run 1134 and v1 strict run 1127 read-only",
        },
        "time_assumptions": {k: {"offset_seconds": x["offset_seconds"], "offset_us": int(x["offset_us"]),
                                 "conditional": x["conditional"], "is_observation": x["is_observation"]}
                             for k, x in cfg["time_assumptions"].items() if k in tp.EXPECTED_VARIANTS},
        "assumption_statement": tp.assumption_statement(cfg),
        "raw_scan_aggregate": raw_scan["aggregate"],
        "raw_scan_checks": raw_scan["checks"],
        "availability": {
            "scored_old": {name: avail["variants"][name]["universes"]["scored_old"]["groups"]["all"]
                           for name in tp.EXPECTED_VARIANTS},
            "canonical_observations": {name: avail["variants"][name]["universes"]["canonical_observations"]["groups"]["all"]
                                       for name in tp.EXPECTED_VARIANTS},
            "minute_start_baseline_matches_audit": avail["variants"]["minute_start"]["audit_baseline_comparison"]["table_matches_baseline"],
            "unchanged_vs_v1": avail.get("v1_reference_comparison", {}).get("all_unchanged"),
        },
        "strict_v2": {
            "engine": strict.get("engine"),
            "status": strict.get("status"),
            "strict_v2_code_hashes": strict.get("strict_v2_code_hashes"),
            "cross_checks_all_passed": strict.get("cross_checks_all_passed"),
            "v1_preserved": strict.get("v1_reference", {}).get("preserved_checksums"),
            "expected": strict.get("expected"),
            "v1_gap_reference": {
                "minute_start_missing_flows": V1_MISSING_FLOWS_MINUTE_START,
                "minute_start_missing_by_split": V1_MISSING_FLOWS_BY_SPLIT_MINUTE_START,
                "v1_existing_graphs_by_split": dict(V1_EXISTING_GRAPHS),
                "v1_missing_flows_by_variant_reference": {k: dict(x) for k, x in V1_MISSING_FLOWS_BY_VARIANT.items()},
            },
            "summary": summary,
        },
        "v1_vs_v2_summary": strict.get("v1_vs_v2_summary"),
        "commands": command_log,
        "tests_exit_code": int(tests_exit),
        "artifacts": files,
        "process_notes": cfg.get("process_notes", []),
        "preserved_failed_attempts": "new v2 run dirs only; v1 time_precision_20261230_1134, v1 strict 1127 and old M2 untouched",
    }
    tp.write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P2 time precision sensitivity v2 (strict target-window fix)")
    parser.add_argument("--run-id", default=None, help="unique run id; output results/p2/time_precision_v2_<run_id>")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    sys.exit(run_time_precision_v2(args))
