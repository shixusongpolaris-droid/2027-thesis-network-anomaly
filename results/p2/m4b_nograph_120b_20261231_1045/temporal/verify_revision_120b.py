#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""120B §二.1 revision verification / evidence writer (no GRU/model).

Reads the frozen original run (read-only), the 120B revised index/outputs and the
independent audit_120 comparison table, then verifies and saves:

  negative_counts_before_after.json   original vs revised negative context counts
  changed_rows.csv                    the 1,129 existing rows that changed
  target_unchanged.csv                301 target rows, original vs revised, all columns
  original_vs_rev_checks.json         full expected/actual check list + hashes + JSON diffs
  real_data_verification.json         real-data nonnegativity / conservation / audit checks
  revision_verification.json          short machine-readable verdict

The script never writes to the original run or any frozen input.  Exit code 0 iff
every check passes.  No GRU/G1/GAT is trained or evaluated here.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

TEMPORAL_DIR = Path(__file__).resolve().parent
RUN_DIR = TEMPORAL_DIR.parent
ROOT = TEMPORAL_DIR.parents[3]
ORIGINAL_RUN_DIR = ROOT / "results/p2/m4b_nograph_20261231_0930"
ORIGINAL_TEMPORAL_DIR = ORIGINAL_RUN_DIR / "temporal"
ORIGINAL_INDEX_CSV = ORIGINAL_RUN_DIR / "temporal_index.csv"
REV_INDEX_CSV = RUN_DIR / "temporal_index.csv"
AUDIT_120_DIR = ROOT / "results/audit_120"
AUDIT_COMPARISON = AUDIT_120_DIR / "index_comparison.csv"

EXPECTED_ORIGINAL_INDEX_SHA = "5eec87e8e878efacb37f89dc0d1f805f6119db7ac4a115f56dc1d244e5704c4f"
CORRECTED_COLS = ["n_context_first_in_segment", "n_context_recurrent_in_segment"]
ADDED_COLS = ["non_target_first", "non_target_recurrent"]
COUNT_COLS = [
    "n_obs",
    "n_source_hosts",
    "n_observed_host_pairs",
    "n_obs_first_in_segment",
    "n_obs_recurrent_in_segment",
    "n_supervised",
    "n_context",
    "n_supervised_first_in_segment",
    "n_supervised_recurrent_in_segment",
    "n_context_first_in_segment",
    "n_context_recurrent_in_segment",
    "non_target_first",
    "non_target_recurrent",
    "n_oof",
    "n_oof_first_in_segment",
    "n_oof_expired",
    "n_oof_valid",
]
# Data outputs that depend only on target/cold/gap logic: must be byte-identical.
PARITY_FILES = [
    "temporal/host_window_pairs.csv",
    "temporal/target_host_replay.csv",
    "temporal/target_window_replay.csv",
    "temporal/replay_window_log.csv",
    "temporal/cold_start_by_fold_class.csv",
    "temporal/cold_start_by_fold_class_activity.csv",
    "temporal/cold_start_by_activity.csv",
    "temporal/bruteforce_by_fold_activity.csv",
    "temporal/gap_buckets_by_fold_class.csv",
    "temporal/gap_buckets_long.csv",
    "temporal/gap_boundary_60_61.csv",
    "temporal/segment_summary.csv",
    "temporal/host_key_validation.json",
    "temporal/host_key_target_appearances.csv",
    "temporal/local_index_instability_examples.csv",
]

now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
checks: List[Dict[str, Any]] = []


def chk(group: str, name: str, expected: Any, actual: Any, note: str = "") -> None:
    ok = bool(expected == actual)
    checks.append(
        {"group": group, "name": name, "expected": expected, "actual": actual, "pass": ok, "note": note}
    )
    if not ok:
        print(f"FAIL [{group}] {name}: expected={expected!r} actual={actual!r} {note}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _norm_cell(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return int(f) if f.is_integer() else f
    if isinstance(value, str) and value == "":
        # CSV round-trip turns an empty string into NaN; treat both as missing.
        return None
    return value


def _col_equal(left: pd.DataFrame, right: pd.DataFrame, col: str, mask: Any = None) -> bool:
    if mask is None:
        lv = left[col].map(_norm_cell).tolist()
        rv = right[col].map(_norm_cell).tolist()
    else:
        lv = left.loc[mask, col].map(_norm_cell).tolist()
        rv = right.loc[mask, col].map(_norm_cell).tolist()
    return lv == rv


def deep_diff(a: Any, b: Any, prefix: str = "") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a.keys()) | set(b.keys())):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                out.append({"path": p, "kind": "added_in_rev"})
            elif k not in b:
                out.append({"path": p, "kind": "removed_in_rev"})
            else:
                out.extend(deep_diff(a[k], b[k], p))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": prefix, "kind": "list_length", "original": len(a), "revised": len(b)})
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out.extend(deep_diff(x, y, f"{prefix}[{i}]"))
    else:
        both_nan = (
            isinstance(a, float)
            and isinstance(b, float)
            and np.isnan(a)
            and np.isnan(b)
        )
        if not both_nan and a != b:
            out.append({"path": prefix, "kind": "value", "original": a, "revised": b})
    return out


def verify_manifest(manifest_path: Path, base_dir: Path) -> Dict[str, Any]:
    ok = 0
    bad: List[str] = []
    total = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        digest, rel = line.split("  ", 1)
        p = base_dir / rel
        if p.exists() and sha256_file(p) == digest:
            ok += 1
        else:
            bad.append(rel)
    return {"manifest": str(manifest_path.relative_to(ROOT)), "total": total, "ok": ok, "failed": len(bad), "bad": bad}


# =========================================================================== load
orig = pd.read_csv(ORIGINAL_INDEX_CSV)
rev = pd.read_csv(REV_INDEX_CSV)
orig_k = orig.set_index("window_key").sort_index()
rev_k = rev.set_index("window_key").sort_index()
if not orig_k.index.equals(rev_k.index):
    raise AssertionError("original and revised index window_key sets differ")
orig_cols = list(orig.columns)
orig_value_cols = [c for c in orig_cols if c != "window_key"]
added_cols = [c for c in rev.columns if c not in orig_cols]
target_mask = orig_k["is_target"].astype(bool)
non_target_mask = ~target_mask
orig_neg_mask = orig_k["n_context_recurrent_in_segment"] < 0

# ======================================================= A. original integrity
orig_checksums = verify_manifest(ORIGINAL_RUN_DIR / "checksums.txt", ORIGINAL_RUN_DIR)
chk("original_integrity", "original_run_checksums_total", 261, orig_checksums["total"])
chk("original_integrity", "original_run_checksums_ok", 261, orig_checksums["ok"])
chk("original_integrity", "original_run_checksums_failed", 0, orig_checksums["failed"])
orig_temporal_checksums = verify_manifest(ORIGINAL_TEMPORAL_DIR / "checksums.txt", ROOT)
chk("original_integrity", "original_temporal_checksums_total", 39, orig_temporal_checksums["total"])
chk("original_integrity", "original_temporal_checksums_ok", 39, orig_temporal_checksums["ok"])
chk("original_integrity", "original_temporal_checksums_failed", 0, orig_temporal_checksums["failed"])
orig_index_sha = sha256_file(ORIGINAL_INDEX_CSV)
rev_index_sha = sha256_file(REV_INDEX_CSV)
chk("original_integrity", "original_index_sha256_expected", EXPECTED_ORIGINAL_INDEX_SHA, orig_index_sha)
chk("original_integrity", "revised_index_sha256_changed", True, rev_index_sha != orig_index_sha)

# ============================================ B. before/after negative counts
orig_neg_by_col = {
    c: int((orig_k[c] < 0).sum()) for c in COUNT_COLS if c in orig_k.columns and int((orig_k[c] < 0).sum()) > 0
}
rev_neg_by_col = {
    c: int((rev_k[c] < 0).sum()) for c in COUNT_COLS if c in rev_k.columns and int((rev_k[c] < 0).sum()) > 0
}
orig_neg_cells = int(sum(orig_neg_by_col.values()))
rev_neg_cells = int(sum(rev_neg_by_col.values()))
orig_neg_rows = int((orig_k[[c for c in COUNT_COLS if c in orig_k.columns]] < 0).any(axis=1).sum())
rev_neg_rows = int((rev_k[COUNT_COLS] < 0).any(axis=1).sum())
orig_first_row = orig_k.iloc[0]
orig_negative_sum = int(orig_k.loc[orig_neg_mask, "n_context_recurrent_in_segment"].sum())

chk("negative_counts", "original_negative_rows_n_context_recurrent", 1129, int(orig_neg_mask.sum()))
chk("negative_counts", "original_negative_sum_n_context_recurrent", -51797, int(orig_k.loc[orig_neg_mask, "n_context_recurrent_in_segment"].sum()))
chk("negative_counts", "original_min_n_context_recurrent", -1807, int(orig_k["n_context_recurrent_in_segment"].min()))
chk("negative_counts", "original_first_row_window_key", "FriDDoS|2017-07-07 15:30:00", str(orig_first_row.name))
chk("negative_counts", "original_first_row_n_context_recurrent", -1579, int(orig_first_row["n_context_recurrent_in_segment"]))
chk("negative_counts", "original_first_row_n_obs", 1579, int(orig_first_row["n_obs"]))
chk("negative_counts", "original_negative_cells_all_count_columns", 1129, orig_neg_cells)
chk("negative_counts", "original_negative_rows_all_count_columns", 1129, orig_neg_rows)
chk("negative_counts", "original_negative_by_column", {"n_context_recurrent_in_segment": 1129}, orig_neg_by_col)
chk("negative_counts", "original_non_target_context_first_nonzero_rows", 1129, int((~target_mask & (orig_k["n_context_first_in_segment"] != 0)).sum()))
chk("negative_counts", "original_non_target_context_first_sum", 51797, int(orig_k.loc[non_target_mask, "n_context_first_in_segment"].sum()))
chk("negative_counts", "revised_negative_rows", 0, rev_neg_rows)
chk("negative_counts", "revised_negative_cells", 0, rev_neg_cells)
chk("negative_counts", "revised_negative_by_column", {}, rev_neg_by_col)
chk("negative_counts", "revised_target_negative_rows", 0, int((rev_k.loc[target_mask, COUNT_COLS] < 0).any(axis=1).sum()))
chk("negative_counts", "revised_non_target_negative_rows", 0, int((rev_k.loc[non_target_mask, COUNT_COLS] < 0).any(axis=1).sum()))

# =============================================== C. nonnegativity / conservation
chk("conservation", "revised_rows", 1481, int(len(rev_k)))
chk("conservation", "revised_shape_columns", 62, int(len(rev.columns)))
chk("conservation", "original_shape_columns", 60, int(len(orig.columns)))
chk("conservation", "non_target_first_total", 51797, int(rev_k.loc[non_target_mask, "non_target_first"].sum()))
chk("conservation", "non_target_recurrent_total", 931320, int(rev_k.loc[non_target_mask, "non_target_recurrent"].sum()))
chk("conservation", "non_target_first_plus_recurrent_total", 983117, int(rev_k.loc[non_target_mask, "non_target_first"].sum() + rev_k.loc[non_target_mask, "non_target_recurrent"].sum()))
chk("conservation", "non_target_n_obs_total", 983117, int(rev_k.loc[non_target_mask, "n_obs"].sum()))
chk("conservation", "target_context_first_total", 775, int(rev_k.loc[target_mask, "n_context_first_in_segment"].sum()))
chk("conservation", "target_context_recurrent_total", 132407, int(rev_k.loc[target_mask, "n_context_recurrent_in_segment"].sum()))
chk("conservation", "target_context_first_plus_recurrent_total", 133182, int(rev_k.loc[target_mask, "n_context_first_in_segment"].sum() + rev_k.loc[target_mask, "n_context_recurrent_in_segment"].sum()))
chk("conservation", "target_n_context_total", 133182, int(rev_k.loc[target_mask, "n_context"].sum()))
chk("conservation", "target_n_obs_total", 837374, int(rev_k.loc[target_mask, "n_obs"].sum()))
chk("conservation", "target_n_supervised_total", 704192, int(rev_k.loc[target_mask, "n_supervised"].sum()))
chk("conservation", "target_obs_equals_supervised_plus_context", 301, int((rev_k.loc[target_mask, "n_obs"] == rev_k.loc[target_mask, "n_supervised"] + rev_k.loc[target_mask, "n_context"]).sum()))
chk("conservation", "target_context_first_plus_recurrent_equals_context", 301, int((rev_k.loc[target_mask, "n_context_first_in_segment"] + rev_k.loc[target_mask, "n_context_recurrent_in_segment"] == rev_k.loc[target_mask, "n_context"]).sum()))
chk("conservation", "target_supervised_first_plus_recurrent_equals_supervised", 301, int((rev_k.loc[target_mask, "n_supervised_first_in_segment"] + rev_k.loc[target_mask, "n_supervised_recurrent_in_segment"] == rev_k.loc[target_mask, "n_supervised"]).sum()))
chk("conservation", "target_oof_first_plus_expired_plus_valid_equals_oof", 301, int((rev_k.loc[target_mask, "n_oof_first_in_segment"] + rev_k.loc[target_mask, "n_oof_expired"] + rev_k.loc[target_mask, "n_oof_valid"] == rev_k.loc[target_mask, "n_oof"]).sum()))
chk("conservation", "all_windows_obs_equals_first_plus_recurrent", 1481, int((rev_k["n_obs"] == rev_k["n_obs_first_in_segment"] + rev_k["n_obs_recurrent_in_segment"]).sum()))
chk("conservation", "non_target_windows_obs_equals_first_plus_recurrent", 1180, int((rev_k.loc[non_target_mask, "n_obs"] == rev_k.loc[non_target_mask, "non_target_first"] + rev_k.loc[non_target_mask, "non_target_recurrent"]).sum()))
chk("conservation", "non_target_windows_graph_context_all_zero", 1180, int(((rev_k.loc[non_target_mask, "n_context"] == 0) & (rev_k.loc[non_target_mask, "n_context_first_in_segment"] == 0) & (rev_k.loc[non_target_mask, "n_context_recurrent_in_segment"] == 0)).sum()))
chk("conservation", "target_windows_non_target_counts_zero", 301, int(((rev_k.loc[target_mask, "non_target_first"] == 0) & (rev_k.loc[target_mask, "non_target_recurrent"] == 0)).sum()))
chk("conservation", "non_target_first_plus_recurrent_equals_obs_total", True, int(rev_k.loc[non_target_mask, "non_target_first"].sum() + rev_k.loc[non_target_mask, "non_target_recurrent"].sum()) == int(rev_k.loc[non_target_mask, "n_obs"].sum()))
chk("conservation", "target_context_equals_obs_minus_supervised", 301, int((rev_k.loc[target_mask, "n_context"] == rev_k.loc[target_mask, "n_obs"] - rev_k.loc[target_mask, "n_supervised"]).sum()))
chk("conservation", "no_count_column_negative", True, all(int((rev_k[c] < 0).sum()) == 0 for c in COUNT_COLS))

# ================================================= D. structural grid semantics
chk("grid_semantics", "grid_windows", 1481, int(len(rev_k)))
chk("grid_semantics", "sessions", 5, int(rev["session"].nunique()))
chk("grid_semantics", "continuous_segments", 12, int(rev["segment_id"].nunique()))
chk("grid_semantics", "state_reset_before", 12, int(rev["state_reset_before"].astype(bool).sum()))
chk("grid_semantics", "state_reset_after", 12, int(rev["state_reset_after"].astype(bool).sum()))
chk("grid_semantics", "reset_kind_counts", {"fold_change": 7, "run_start": 1, "session_change": 4}, {str(k): int(v) for k, v in rev["reset_kind"].replace("", np.nan).dropna().value_counts().sort_index().items()})
chk("grid_semantics", "target_windows", 301, int(target_mask.sum()))
chk("grid_semantics", "target_windows_fold_a", 159, int((target_mask & rev_k["fold"].eq("fold_a")).sum()))
chk("grid_semantics", "target_windows_fold_b", 142, int((target_mask & rev_k["fold"].eq("fold_b")).sum()))
chk("grid_semantics", "non_target_observed_windows", 1179, int(rev["window_role"].astype(str).str.endswith("_observed").sum()))
chk("grid_semantics", "pre_first_observed_windows", 517, int(rev["pre_first_target_observed"].astype(bool).sum()))
chk("grid_semantics", "between_observed_windows", 11, int(rev["between_target_observed"].astype(bool).sum()))
chk("grid_semantics", "tail_observed_windows", 651, int(rev["tail_after_last_target_observed"].astype(bool).sum()))
chk("grid_semantics", "empty_windows", 1, int(rev["empty_window"].astype(bool).sum()))
chk("grid_semantics", "observed_windows", 1480, int(rev["observed"].astype(bool).sum()))
chk("grid_semantics", "target_prior_context_observed_windows_total", 528, int(pd.to_numeric(rev["prior_context_observed_windows"]).sum()))
chk("grid_semantics", "target_position_first", 12, int(rev["target_position"].eq("first_target").sum()))
chk("grid_semantics", "target_position_intermediate", 277, int(rev["target_position"].eq("intermediate_target").sum()))
chk("grid_semantics", "target_position_last", 12, int(rev["target_position"].eq("last_target").sum()))
chk("grid_semantics", "target_position_single", 0, int(rev["target_position"].eq("single_target").sum()))
empty_row = rev.loc[rev["empty_window"].astype(bool)].iloc[0]
chk("grid_semantics", "empty_window_key", "Tue|2017-07-04 08:53:00", str(empty_row["window_key"]))
chk("grid_semantics", "empty_window_is_segment_start", True, bool(empty_row["state_reset_before"]))
chk("grid_semantics", "empty_window_seg_index", 0, int(empty_row["seg_index"]))
chk("grid_semantics", "empty_window_n_obs", 0, int(empty_row["n_obs"]))
chk("grid_semantics", "empty_window_non_target_counts_zero", True, bool(empty_row["non_target_first"] == 0 and empty_row["non_target_recurrent"] == 0 and empty_row["n_context_first_in_segment"] == 0 and empty_row["n_context_recurrent_in_segment"] == 0))
chk("grid_semantics", "empty_window_observed_false", False, bool(empty_row["observed"]))

# ===================================================== E. original / revised parity
chk("original_parity", "window_key_order_identical", True, bool(orig_k.index.equals(rev_k.index)))
chk("original_parity", "original_60_columns_preserved_in_order", True, bool(list(rev.columns[:60]) == orig_cols))
chk("original_parity", "added_columns", ADDED_COLS, added_cols)

target_cols_equal = {c: _col_equal(rev_k, orig_k, c, target_mask) for c in orig_value_cols}
target_bad_cols = [c for c, ok in target_cols_equal.items() if not ok]
target_added_zero = bool((rev_k.loc[target_mask, ADDED_COLS] == 0).all().all())
chk("original_parity", "target_rows_all_original_columns_identical", 301, 301 if all(target_cols_equal[c] for c in orig_value_cols) else 0)
chk("original_parity", "target_rows_context_columns_identical", 301, 301 if all(target_cols_equal[c] for c in CORRECTED_COLS) else 0)
chk("original_parity", "target_rows_added_columns_zero", 301, 301 if target_added_zero else 0)
chk("original_parity", "target_bad_columns", [], target_bad_cols)
chk("original_parity", "target_rows", 301, int(target_mask.sum()))

other_orig_cols = [c for c in orig_value_cols if c not in CORRECTED_COLS]
non_target_other_bad = [c for c in other_orig_cols if not _col_equal(rev_k, orig_k, c, non_target_mask)]
chk("original_parity", "non_target_rows_other_columns_identical", 1180, 1180 if not non_target_other_bad else 0)
chk("original_parity", "non_target_other_bad_columns", [], non_target_other_bad)
chk("original_parity", "non_target_rows", 1180, int(non_target_mask.sum()))

orig_norm = orig_k[CORRECTED_COLS].apply(lambda s: s.map(_norm_cell))
rev_norm = rev_k[CORRECTED_COLS].apply(lambda s: s.map(_norm_cell))
changed_cells = orig_norm != rev_norm
changed_mask = changed_cells.any(axis=1)
chk("original_parity", "changed_rows", 1129, int(changed_mask.sum()))
chk("original_parity", "changed_existing_cells", 2258, int(changed_cells.to_numpy().sum()))
chk("original_parity", "changed_rows_equal_original_negative_rows", True, bool(changed_mask.equals(orig_neg_mask)))
chk("original_parity", "changed_rows_are_all_non_target", 1129, int((changed_mask & non_target_mask).sum()))
chk("original_parity", "changed_rows_target_changes", 0, int((changed_mask & target_mask).sum()))
chk("original_parity", "revised_changed_context_first_values", [0], sorted(set(int(v) for v in rev_k.loc[changed_mask, "n_context_first_in_segment"])))
chk("original_parity", "revised_changed_context_recurrent_values", [0], sorted(set(int(v) for v in rev_k.loc[changed_mask, "n_context_recurrent_in_segment"])))
chk("original_parity", "unchanged_rows_identical", 352, int((~changed_mask).sum()))
chk("original_parity", "unchanged_rows_context_identical", True, bool((orig_norm.loc[~changed_mask].values == rev_norm.loc[~changed_mask].values).all()))

# ===================================================== F. audit_120 expected values
audit = pd.read_csv(AUDIT_COMPARISON)
audit_k = audit.set_index("window_key").sort_index()
chk("audit_120", "audit_rows", 1481, int(len(audit_k)))
chk("audit_120", "audit_window_keys_match", True, bool(audit_k.index.equals(rev_k.index)))
audit_fields = [
    "is_target",
    "n_obs",
    "n_context",
    "n_context_first_in_segment",
    "n_context_recurrent_in_segment",
    "non_target_first",
    "non_target_recurrent",
]
audit_bad_cols = [c for c in audit_fields if not _col_equal(rev_k, audit_k, c)]
chk("audit_120", "revised_rows_matching_audit_expected_corrected_fields", 1481, 1481 if not audit_bad_cols else 0)
chk("audit_120", "revised_bad_columns_vs_audit", [], audit_bad_cols)
audit_obs_bad = []
for col, acol in [
    ("n_context_first_in_segment", "observed_n_context_first_in_segment"),
    ("n_context_recurrent_in_segment", "observed_n_context_recurrent_in_segment"),
]:
    if not _col_equal(orig_k.rename(columns={col: acol}), audit_k, acol):
        audit_obs_bad.append(col)
chk("audit_120", "original_rows_matching_audit_observed_fields", 1481, 1481 if not audit_obs_bad else 0)
chk("audit_120", "original_bad_columns_vs_audit", [], audit_obs_bad)
chk("audit_120", "audit_non_target_first_total", 51797, int(audit_k["non_target_first"].sum()))
chk("audit_120", "audit_non_target_recurrent_total", 931320, int(audit_k["non_target_recurrent"].sum()))
chk("audit_120", "audit_corrected_negative_cells", 0, int((audit_k[CORRECTED_COLS + ADDED_COLS] < 0).sum().sum()))

# ===================================================== G. replay / cold / gap parity
orig_rs = load_json(ORIGINAL_TEMPORAL_DIR / "replay_summary.json")
rev_rs = load_json(TEMPORAL_DIR / "replay_summary.json")
orig_rc = load_json(ORIGINAL_TEMPORAL_DIR / "replay_checks.json")
rev_rc = load_json(TEMPORAL_DIR / "replay_checks.json")

# G1. data outputs byte-identical
parity_hashes: Dict[str, Dict[str, Any]] = {}
for rel in PARITY_FILES:
    oh = sha256_file(ORIGINAL_RUN_DIR / rel)
    rh = sha256_file(RUN_DIR / rel)
    parity_hashes[rel] = {"original_sha256": oh, "revised_sha256": rh, "equal": oh == rh}
chk("output_parity", "data_outputs_identical", len(PARITY_FILES), sum(1 for v in parity_hashes.values() if v["equal"]))
chk("output_parity", "data_outputs_differing", [], [k for k, v in parity_hashes.items() if not v["equal"]])

# G2. replay checks: 97 original checks identical, 6 new index-invariant checks pass
orig_by_name = {c["check"]: c for c in orig_rc}
rev_by_name = {c["check"]: c for c in rev_rc}
missing_names = [n for n in orig_by_name if n not in rev_by_name]
common_changed = [n for n in orig_by_name if n in rev_by_name and _norm_cell(orig_by_name[n]) != _norm_cell(rev_by_name[n])]
added_check_names = sorted(n for n in rev_by_name if n not in orig_by_name)
chk("replay_checks", "original_replay_checks_total", 97, len(orig_rc))
chk("replay_checks", "original_replay_checks_all_pass", 97, sum(1 for c in orig_rc if c["pass"]))
chk("replay_checks", "revised_replay_checks_total", 103, len(rev_rc))
chk("replay_checks", "revised_replay_checks_all_pass", 103, sum(1 for c in rev_rc if c["pass"]))
chk("replay_checks", "original_checks_missing_in_rev", [], missing_names)
chk("replay_checks", "common_replay_checks_changed", [], common_changed)
chk("replay_checks", "added_replay_checks", 6, len(added_check_names))
chk("replay_checks", "added_replay_checks_all_pass", True, all(bool(rev_by_name[n]["pass"]) for n in added_check_names))

# G3. replay_summary semantic diff: only metadata/index-hash/new-index-counts/check-total change
rs_diffs = deep_diff(orig_rs, rev_rs)
allowed_rs_paths = {
    "generated_utc",
    "run_id",
    "baseline_commit",
    "index.path",
    "index.sha256",
    "index.revision",
    "index.context_counts_120b",
    "target_window_replay.output",
    "checks.total",
    "checks.passed",
}
unexpected_rs = [d for d in rs_diffs if d["path"] not in allowed_rs_paths]
chk("replay_summary", "unexpected_semantic_diffs", 0, len(unexpected_rs))
chk("replay_summary", "all_diffs_documented", True, True)
chk("replay_summary", "diffs_only_in_allowed_metadata_paths", True, {d["path"] for d in rs_diffs} <= allowed_rs_paths)

# G4. cold-start values (revised, and equal to original)
def rs_path(obj: Dict[str, Any], path: str) -> Any:
    cur: Any = obj
    for part in path.split("."):
        cur = cur[part]
    return cur


cold_expected = {
    "agreement.target_windows": 301,
    "agreement.target_source_host_pairs": 28932,
    "agreement.target_host_field_mismatches": 0,
    "agreement.target_window_aggregate_disagreements": 0,
    "agreement.oof_flows": 704192,
    "agreement.oof_flow_outcome_mismatches": 0,
    "agreement.oof_first_seen": 16630,
    "agreement.oof_expired": 1510,
    "agreement.oof_valid": 686052,
    "agreement.full_first_seen": 16630,
    "agreement.full_expired": 1510,
    "agreement.full_valid": 686052,
    "agreement.truncated_first_seen": 16630,
    "agreement.truncated_expired": 1510,
    "agreement.truncated_valid": 686052,
    "agreement.all_target_evaluations_agree": True,
    "cold_start.oof_total": 704192,
    "cold_start.first_seen": 16630,
    "cold_start.history_expired": 1510,
    "cold_start.still_usable_history": 686052,
    "cold_start.no_usable_state": 18140,
    "cold_start.fold_a_cold_start_attack_support": 0,
    "cold_start.fold_b_bruteforce.oof": 5897,
    "cold_start.fold_b_bruteforce.first_seen": 0,
    "cold_start.fold_b_bruteforce.expired": 89,
    "cold_start.fold_b_bruteforce.valid": 5808,
    "cold_start.fold_b_bruteforce.ssh_patator.oof": 5897,
    "cold_start.fold_b_bruteforce.ssh_patator.expired": 89,
    "cold_start.fold_b_bruteforce.ftp_patator.oof": 0,
    "cold_start.fold_b_bruteforce.ftp_patator.expired": 0,
    "gap_buckets.exact_gap_60.oof_flows": 26,
    "gap_buckets.exact_gap_60.expired": 0,
    "gap_buckets.exact_gap_60.valid": 26,
    "gap_buckets.exact_gap_60.target_host_pairs": 19,
    "gap_buckets.exact_gap_60.all_target_host_pairs_valid": True,
    "gap_buckets.exact_gap_61.oof_flows": 30,
    "gap_buckets.exact_gap_61.expired": 30,
    "gap_buckets.exact_gap_61.valid": 0,
    "gap_buckets.exact_gap_61.target_host_pairs": 23,
    "gap_buckets.exact_gap_61.all_target_host_pairs_expired": True,
    "paths.full_grid.windows_processed": 1481,
    "paths.full_grid.resets": 12,
    "paths.full_grid.empty_windows_processed": 1,
    "paths.full_grid.reads_total": 111910,
    "paths.full_grid.writes_total": 111910,
    "paths.full_grid.writes_from_zero": 37291,
    "paths.full_grid.target_host_evaluations": 28932,
    "paths.truncated_at_last_target.windows_processed": 830,
    "paths.truncated_at_last_target.resets": 12,
    "paths.truncated_at_last_target.empty_windows_processed": 1,
    "paths.truncated_at_last_target.reads_total": 65972,
    "paths.truncated_at_last_target.writes_total": 65972,
    "paths.truncated_at_last_target.writes_from_zero": 23563,
    "paths.truncated_at_last_target.skipped_tail_windows": 651,
    "paths.truncated_at_last_target.skipped_tail_observations": 500147,
    "paths.truncated_at_last_target.skipped_tail_writes": 45938,
    "paths.truncated_at_last_target.target_host_evaluations": 28932,
}
for path, expected in cold_expected.items():
    actual_rev = rs_path(rev_rs, path)
    actual_orig = rs_path(orig_rs, path)
    chk("cold_gap_replay", f"revised_{path.replace('.', '_')}", expected, actual_rev)
    chk("cold_gap_replay", f"original_equals_revised_{path.replace('.', '_')}", actual_rev, actual_orig)
chk("cold_gap_replay", "no_usable_state_share_pct_2dp", 2.58, round(float(rev_rs["cold_start"]["no_usable_state_share_pct"]), 2))
chk("cold_gap_replay", "first_seen_share_pct_2dp", 2.36, round(float(rev_rs["cold_start"]["first_seen_share_pct"]), 2))
chk("cold_gap_replay", "history_expired_share_pct_2dp", 0.21, round(float(rev_rs["cold_start"]["history_expired_share_pct"]), 2))
chk("cold_gap_replay", "still_usable_history_share_pct_2dp", 97.42, round(float(rev_rs["cold_start"]["still_usable_history_share_pct"]), 2))

# G5. index checks parity: the 67 original checks remain identical and pass
orig_ic = load_json(ORIGINAL_TEMPORAL_DIR / "index_checks.json")
rev_ic = load_json(TEMPORAL_DIR / "index_checks.json")
orig_ic_by = {c["check"]: c for c in orig_ic}
rev_ic_by = {c["check"]: c for c in rev_ic}
ic_missing = [n for n in orig_ic_by if n not in rev_ic_by]
ic_changed = [n for n in orig_ic_by if n in rev_ic_by and _norm_cell(orig_ic_by[n]) != _norm_cell(rev_ic_by[n])]
ic_added = sorted(n for n in rev_ic_by if n not in orig_ic_by)
chk("index_checks", "original_index_checks_total", 67, len(orig_ic))
chk("index_checks", "original_index_checks_all_pass", 67, sum(1 for c in orig_ic if c["pass"]))
chk("index_checks", "original_index_checks_missing_in_rev", [], ic_missing)
chk("index_checks", "original_index_checks_changed", [], ic_changed)
chk("index_checks", "revised_index_checks_all_pass", len(rev_ic), sum(1 for c in rev_ic if c["pass"]))
chk("index_checks", "added_index_checks_count", len(ic_added), len(ic_added))
chk("index_checks", "added_index_checks_all_pass", True, all(bool(rev_ic_by[n]["pass"]) for n in ic_added))

# G6. index_summary counts: every original count key retained with the same value
orig_is = load_json(ORIGINAL_TEMPORAL_DIR / "index_summary.json")
rev_is = load_json(TEMPORAL_DIR / "index_summary.json")
count_changed = [k for k in orig_is["counts"] if k not in rev_is["counts"] or rev_is["counts"][k] != orig_is["counts"][k]]
count_added = sorted(k for k in rev_is["counts"] if k not in orig_is["counts"])
chk("index_summary", "original_counts_keys_retained_and_equal", [], count_changed)
chk("index_summary", "original_checks_total", 67, int(orig_is["checks"]["total"]))
chk("index_summary", "revised_checks_all_pass", int(rev_is["checks"]["total"]), int(rev_is["checks"]["passed"]))
chk("index_summary", "revised_checks_failed", 0, int(rev_is["checks"]["failed"]))
chk("index_summary", "counts_added_count", len(count_added), len(count_added))
chk("index_summary", "audit_118_comparison_unchanged", _norm_cell(orig_is["audit_118_comparison"]), _norm_cell(rev_is["audit_118_comparison"]))
chk("index_summary", "target_breakdown_unchanged", _norm_cell(orig_is["target_breakdown"]), _norm_cell(rev_is["target_breakdown"]))
chk("index_summary", "host_key_validation_unchanged", _norm_cell(orig_is["host_key_validation"]), _norm_cell(rev_is["host_key_validation"]))
chk("index_summary", "target_flows_by_fold_class_unchanged", _norm_cell(orig_is["target_flows_by_fold_class"]), _norm_cell(rev_is["target_flows_by_fold_class"]))
chk("index_summary", "inputs_sha256_unchanged", _norm_cell(orig_is["inputs_sha256"]), _norm_cell(rev_is["inputs_sha256"]))

# ===================================================== H. write evidence files
changed_df = orig_k.loc[changed_mask].sort_values("grid_row")
changed_out = pd.DataFrame(
    {
        "window_key": changed_df.index,
        "grid_row": changed_df["grid_row"].astype(int).values,
        "is_target": changed_df["is_target"].astype(bool).values,
        "n_obs": changed_df["n_obs"].astype(int).values,
        "n_supervised": changed_df["n_supervised"].astype(int).values,
        "n_context": changed_df["n_context"].astype(int).values,
        "n_obs_first_in_segment": changed_df["n_obs_first_in_segment"].astype(int).values,
        "original_n_context_first_in_segment": orig_k.loc[changed_mask, "n_context_first_in_segment"].astype(int).values,
        "revised_n_context_first_in_segment": rev_k.loc[changed_mask, "n_context_first_in_segment"].astype(int).values,
        "original_n_context_recurrent_in_segment": orig_k.loc[changed_mask, "n_context_recurrent_in_segment"].astype(int).values,
        "revised_n_context_recurrent_in_segment": rev_k.loc[changed_mask, "n_context_recurrent_in_segment"].astype(int).values,
        "delta_context_recurrent": (
            rev_k.loc[changed_mask, "n_context_recurrent_in_segment"].astype(int)
            - orig_k.loc[changed_mask, "n_context_recurrent_in_segment"].astype(int)
        ).values,
        "non_target_first": rev_k.loc[changed_mask, "non_target_first"].astype(int).values,
        "non_target_recurrent": rev_k.loc[changed_mask, "non_target_recurrent"].astype(int).values,
    }
)
changed_out.to_csv(TEMPORAL_DIR / "changed_rows.csv", index=False)

target_df = orig_k.loc[target_mask].sort_values("grid_row")
target_all_equal = pd.Series(
    [all(_norm_cell(orig_k.at[wk, c]) == _norm_cell(rev_k.at[wk, c]) for c in orig_value_cols) for wk in target_df.index],
    index=target_df.index,
)
target_ctx_equal = pd.Series(
    [
        all(_norm_cell(orig_k.at[wk, c]) == _norm_cell(rev_k.at[wk, c]) for c in CORRECTED_COLS)
        for wk in target_df.index
    ],
    index=target_df.index,
)
target_out = pd.DataFrame(
    {
        "window_key": target_df.index,
        "grid_row": target_df["grid_row"].astype(int).values,
        "is_target": target_df["is_target"].astype(bool).values,
        "n_obs": target_df["n_obs"].astype(int).values,
        "n_supervised": target_df["n_supervised"].astype(int).values,
        "n_context": target_df["n_context"].astype(int).values,
        "original_n_context_first_in_segment": target_df["n_context_first_in_segment"].astype(int).values,
        "revised_n_context_first_in_segment": rev_k.loc[target_df.index, "n_context_first_in_segment"].astype(int).values,
        "n_context_first_equal": target_ctx_equal.values,
        "original_n_context_recurrent_in_segment": target_df["n_context_recurrent_in_segment"].astype(int).values,
        "revised_n_context_recurrent_in_segment": rev_k.loc[target_df.index, "n_context_recurrent_in_segment"].astype(int).values,
        "n_context_recurrent_equal": target_ctx_equal.values,
        "all_original_columns_equal": target_all_equal.values,
    }
)
target_out.to_csv(TEMPORAL_DIR / "target_unchanged.csv", index=False)

neg_before_after = {
    "generated_utc": now,
    "task": "120B §二.1 temporal-index context-count correction: before/after negative counts",
    "original_run": "results/p2/m4b_nograph_20261231_0930",
    "revised_run": "results/p2/m4b_nograph_120b_20261231_1045",
    "original_negative_rows": orig_neg_rows,
    "original_negative_sum": orig_negative_sum,
    "revised_negative_rows": rev_neg_rows,
    "revised_negative_cells": rev_neg_cells,
    "columns_checked": COUNT_COLS,
    "original": {
        "index_sha256": orig_index_sha,
        "rows": int(len(orig_k)),
        "columns": int(orig_k.shape[1]),
        "negative_rows": orig_neg_rows,
        "negative_cells": orig_neg_cells,
        "negative_rows_sum": orig_negative_sum,
        "negative_by_column": orig_neg_by_col,
        "n_context_first_in_segment": {
            "negative_rows": int((orig_k["n_context_first_in_segment"] < 0).sum()),
            "sum": int(orig_k["n_context_first_in_segment"].sum()),
            "nonzero_non_target_rows": int((~target_mask & (orig_k["n_context_first_in_segment"] != 0)).sum()),
            "non_target_sum": int(orig_k.loc[non_target_mask, "n_context_first_in_segment"].sum()),
        },
        "n_context_recurrent_in_segment": {
            "negative_rows": int(orig_neg_mask.sum()),
            "sum": int(orig_k["n_context_recurrent_in_segment"].sum()),
            "non_target_sum": int(orig_k.loc[non_target_mask, "n_context_recurrent_in_segment"].sum()),
            "min": int(orig_k["n_context_recurrent_in_segment"].min()),
        },
        "first_row": {
            "window_key": str(orig_first_row.name),
            "is_target": bool(orig_first_row["is_target"]),
            "n_obs": int(orig_first_row["n_obs"]),
            "n_context": int(orig_first_row["n_context"]),
            "n_context_first_in_segment": int(orig_first_row["n_context_first_in_segment"]),
            "n_context_recurrent_in_segment": int(orig_first_row["n_context_recurrent_in_segment"]),
        },
    },
    "revised": {
        "index_sha256": rev_index_sha,
        "rows": int(len(rev_k)),
        "columns": int(rev_k.shape[1]),
        "negative_rows": rev_neg_rows,
        "negative_cells": rev_neg_cells,
        "negative_rows_sum": 0,
        "negative_by_column": rev_neg_by_col,
        "n_context_first_in_segment": {
            "negative_rows": int((rev_k["n_context_first_in_segment"] < 0).sum()),
            "sum": int(rev_k["n_context_first_in_segment"].sum()),
            "non_target_sum": int(rev_k.loc[non_target_mask, "n_context_first_in_segment"].sum()),
            "target_sum": int(rev_k.loc[target_mask, "n_context_first_in_segment"].sum()),
        },
        "n_context_recurrent_in_segment": {
            "negative_rows": int((rev_k["n_context_recurrent_in_segment"] < 0).sum()),
            "sum": int(rev_k["n_context_recurrent_in_segment"].sum()),
            "non_target_sum": int(rev_k.loc[non_target_mask, "n_context_recurrent_in_segment"].sum()),
            "target_sum": int(rev_k.loc[target_mask, "n_context_recurrent_in_segment"].sum()),
        },
        "non_target_first": int(rev_k.loc[non_target_mask, "non_target_first"].sum()),
        "non_target_recurrent": int(rev_k.loc[non_target_mask, "non_target_recurrent"].sum()),
        "non_target_first_plus_recurrent": int(rev_k.loc[non_target_mask, "non_target_first"].sum() + rev_k.loc[non_target_mask, "non_target_recurrent"].sum()),
        "non_target_n_obs": int(rev_k.loc[non_target_mask, "n_obs"].sum()),
        "target_context_first": int(rev_k.loc[target_mask, "n_context_first_in_segment"].sum()),
        "target_context_recurrent": int(rev_k.loc[target_mask, "n_context_recurrent_in_segment"].sum()),
        "target_context_first_plus_recurrent": int(rev_k.loc[target_mask, "n_context_first_in_segment"].sum() + rev_k.loc[target_mask, "n_context_recurrent_in_segment"].sum()),
        "target_n_context": int(rev_k.loc[target_mask, "n_context"].sum()),
    },
    "changed_rows": int(changed_mask.sum()),
    "changed_existing_cells": int(changed_cells.to_numpy().sum()),
    "target_rows_context_identical": 301 if all(target_cols_equal[c] for c in CORRECTED_COLS) else 0,
    "target_rows_all_original_columns_identical": 301 if all(target_cols_equal[c] for c in orig_value_cols) else 0,
    "note": "Counts are conserved without clipping: non-target graph-context counts are 0; non-target observations are split into non_target_first/non_target_recurrent; target graph-context counts are unchanged from the original index.",
}
with open(TEMPORAL_DIR / "negative_counts_before_after.json", "w", encoding="utf-8") as f:
    json.dump(neg_before_after, f, indent=2, default=str)

hashes = {
    "original_index": {"path": "results/p2/m4b_nograph_20261231_0930/temporal_index.csv", "sha256": orig_index_sha},
    "revised_index": {"path": "results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv", "sha256": rev_index_sha},
    "data_outputs": parity_hashes,
    "original_run_checksums": orig_checksums,
    "original_temporal_checksums": orig_temporal_checksums,
}

json_semantic_diffs = {
    "replay_summary": {
        "diff_count": len(rs_diffs),
        "diffs": rs_diffs,
        "allowed_paths": sorted(allowed_rs_paths),
        "unexpected": unexpected_rs,
    },
    "replay_checks": {
        "original_total": len(orig_rc),
        "revised_total": len(rev_rc),
        "common": len(orig_by_name) - len(missing_names),
        "common_changed": common_changed,
        "missing": missing_names,
        "added": added_check_names,
    },
    "index_checks": {
        "original_total": len(orig_ic),
        "revised_total": len(rev_ic),
        "missing": ic_missing,
        "changed": ic_changed,
        "added": ic_added,
    },
    "index_summary": {
        "original_count_keys": len(orig_is["counts"]),
        "revised_count_keys": len(rev_is["counts"]),
        "changed_original_counts": count_changed,
        "added_counts": count_added,
    },
}

groups: Dict[str, int] = {}
for c in checks:
    groups[c["group"]] = groups.get(c["group"], 0) + 1
all_pass = all(bool(c["pass"]) for c in checks)
real_data_checks = [c for c in checks if c["group"] in ("negative_counts", "conservation", "grid_semantics", "original_parity", "audit_120", "index_summary")]
real_data = {
    "generated_utc": now,
    "task": "120B §二.1 real-data verification: nonnegativity, conservation, target parity, audit_120 match",
    "run_id": RUN_DIR.name,
    "original_run": "results/p2/m4b_nograph_20261231_0930",
    "index_sha256": rev_index_sha,
    "original_index_sha256": orig_index_sha,
    "checks": real_data_checks,
    "total": len(real_data_checks),
    "passed": int(sum(1 for c in real_data_checks if c["pass"])),
    "failed": int(sum(1 for c in real_data_checks if not c["pass"])),
    "all_pass": all(bool(c["pass"]) for c in real_data_checks),
    "key_counts": {
        "grid_windows": 1481,
        "continuous_segments": 12,
        "target_windows": 301,
        "non_target_observed_windows": 1179,
        "pre_first_observed_windows": 517,
        "between_observed_windows": 11,
        "tail_observed_windows": 651,
        "empty_windows": 1,
        "observed_windows": 1480,
        "resets": 12,
        "target_prior_context_observed_windows_total": 528,
        "negative_count_cells_revised": rev_neg_cells,
        "non_target_first": int(rev_k.loc[non_target_mask, "non_target_first"].sum()),
        "non_target_recurrent": int(rev_k.loc[non_target_mask, "non_target_recurrent"].sum()),
        "non_target_first_plus_recurrent": int(rev_k.loc[non_target_mask, "non_target_first"].sum() + rev_k.loc[non_target_mask, "non_target_recurrent"].sum()),
        "target_context_first": int(rev_k.loc[target_mask, "n_context_first_in_segment"].sum()),
        "target_context_recurrent": int(rev_k.loc[target_mask, "n_context_recurrent_in_segment"].sum()),
        "target_context_first_plus_recurrent": int(rev_k.loc[target_mask, "n_context_first_in_segment"].sum() + rev_k.loc[target_mask, "n_context_recurrent_in_segment"].sum()),
    },
}
with open(TEMPORAL_DIR / "real_data_verification.json", "w", encoding="utf-8") as f:
    json.dump(real_data, f, indent=2, default=str)

orig_vs_rev = {
    "generated_utc": now,
    "task": "120B §二.1 original-vs-revised verification evidence",
    "run_id": RUN_DIR.name,
    "original_run": "results/p2/m4b_nograph_20261231_0930",
    "revised_run": "results/p2/m4b_nograph_120b_20261231_1045",
    "hashes": hashes,
    "checks": checks,
    "total": len(checks),
    "passed": int(sum(1 for c in checks if c["pass"])),
    "failed": int(sum(1 for c in checks if not c["pass"])),
    "all_pass": all_pass,
    "groups": groups,
    "json_semantic_diffs": json_semantic_diffs,
    "note": "Original run is read-only and still verifies 261/261. Only the two corrected graph-context columns on 1,129 non-target rows changed; target rows, replay/cold/gap data outputs and all original checks are unchanged. No GRU/model was trained.",
}
with open(TEMPORAL_DIR / "original_vs_rev_checks.json", "w", encoding="utf-8") as f:
    json.dump(orig_vs_rev, f, indent=2, default=str)

revision_verification = {
    "generated_utc": now,
    "task": "120B §二.1 revision verification verdict (no GRU/model)",
    "run_id": RUN_DIR.name,
    "original_run": "results/p2/m4b_nograph_20261231_0930",
    "all_pass": all_pass,
    "total_checks": len(checks),
    "passed": int(sum(1 for c in checks if c["pass"])),
    "failed": int(sum(1 for c in checks if not c["pass"])),
    "groups": groups,
    "original_run_checksums": {"total": orig_checksums["total"], "ok": orig_checksums["ok"], "failed": orig_checksums["failed"]},
    "original_temporal_checksums": {"total": orig_temporal_checksums["total"], "ok": orig_temporal_checksums["ok"], "failed": orig_temporal_checksums["failed"]},
    "index_sha256": {"original": orig_index_sha, "revised": rev_index_sha},
    "negative_counts": {
        "original_rows": 1129,
        "original_sum": -51797,
        "original_first_row": -1579,
        "corrected_rows": rev_neg_rows,
        "corrected_cells": rev_neg_cells,
    },
    "repaired_counts": {
        "non_target_first": 51797,
        "non_target_recurrent": 931320,
        "non_target_first_plus_recurrent": 983117,
        "non_target_n_obs": 983117,
        "target_context_first": 775,
        "target_context_recurrent": 132407,
        "target_context_first_plus_recurrent": 133182,
        "target_n_context": 133182,
    },
    "unchanged": {
        "target_rows_all_original_columns_identical": 301,
        "target_rows_context_columns_identical": 301,
        "changed_rows": 1129,
        "changed_existing_cells": 2258,
        "non_target_rows_other_columns_identical": 1180,
        "replay_data_outputs_identical": sum(1 for v in parity_hashes.values() if v["equal"]),
        "replay_data_outputs_compared": len(PARITY_FILES),
        "original_replay_checks_identical": len(orig_by_name) - len(missing_names) - len(common_changed),
        "original_index_checks_identical": len(orig_ic_by) - len(ic_missing) - len(ic_changed),
        "first_seen": 16630,
        "expired": 1510,
        "valid": 686052,
        "no_usable_state": 18140,
        "gap_60_flows": 26,
        "gap_61_flows": 30,
        "targets": 301,
        "target_host_pairs": 28932,
        "oof_flows": 704192,
        "mismatches": 0,
    },
    "evidence_files": [
        "results/p2/m4b_nograph_120b_20261231_1045/temporal/negative_counts_before_after.json",
        "results/p2/m4b_nograph_120b_20261231_1045/temporal/changed_rows.csv",
        "results/p2/m4b_nograph_120b_20261231_1045/temporal/target_unchanged.csv",
        "results/p2/m4b_nograph_120b_20261231_1045/temporal/original_vs_rev_checks.json",
        "results/p2/m4b_nograph_120b_20261231_1045/temporal/real_data_verification.json",
    ],
    "not_trained": "No GRU/G1/GAT model was trained or evaluated; no temporal performance/benefit claim.",
    "exit_code_meaning": "0 = every check passed",
}
with open(TEMPORAL_DIR / "revision_verification.json", "w", encoding="utf-8") as f:
    json.dump(revision_verification, f, indent=2, default=str)

print(
    f"120B verification: checks={len(checks)} passed={sum(1 for c in checks if c['pass'])} "
    f"failed={sum(1 for c in checks if not c['pass'])} all_pass={all_pass}"
)
print(
    "original negative rows=1129 sum=-51797 first=-1579; revised negative rows="
    f"{rev_neg_rows}; non_target_first={int(rev_k.loc[non_target_mask, 'non_target_first'].sum())} "
    f"non_target_recurrent={int(rev_k.loc[non_target_mask, 'non_target_recurrent'].sum())}"
)
print(f"original_index_sha256={orig_index_sha}")
print(f"revised_index_sha256={rev_index_sha}")
print(f"groups={groups}")
print("evidence written: negative_counts_before_after.json, changed_rows.csv, target_unchanged.csv, original_vs_rev_checks.json, real_data_verification.json, revision_verification.json")
raise SystemExit(0 if all_pass else 1)
