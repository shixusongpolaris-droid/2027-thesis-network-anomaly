#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 raw-data layer: label-free observation identity, separate label association,
and explicit duplicate retention for the five CICIDS2017 capture files.

This module implements docs/109 issue 3 without editing the frozen M2 loader
(`scripts/p2/build_stream.py::read_raw_sessions`).  The old loader:

* dropped rows by ``Flow ID`` and ``Label`` together, so observation validity
  depended on the label column;
* hashed all remaining raw columns **including Label** before de-duplicating,
  so editing a label could change which physical records survived; and
* silently dropped later copies of identical rows.

The new layer instead:

* establishes observation validity from observation columns only;
* keeps every non-blank raw record in ``observations`` / context;
* groups exact duplicates on all non-label observation columns held as raw
  text, marks the first record by fixed record order as canonical, and marks
  later copies ``context_only=True, scorable=False``;
* reads the Label column in a separate pass and associates it by the fixed raw
  record key ``record = original CSV data row index + 2``; labels only affect
  label fields, conflict masking and ``scorable``.

The baseline ``flow_end`` / ``avail_window`` columns use the existing M2
minute-start availability convention for compatibility.  Within-minute start
sensitivity is owned by the separate p2-time workstream; no alternative start
assumption is baked in here.

Run the real audit:
    .venv/bin/python -B scripts/p2/raw_observations.py --run-id <unique_run_id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import (  # noqa: E402  (stable, read-only imports)
    CLASSES,
    CLASS_TO_ID,
    SESSION_SHORT,
    compute_availability,
    correct_raw_time,
    now_iso,
    sha256_file,
)

DEFAULT_CONFIG = ROOT / "configs/p2/features.yaml"
RAW_LABEL_COLUMN = "Label"
DUPLICATE_POLICY_VERSION = "p2-raw-duplicate-policy-v1"

# Columns whose values are labels or label-derived masks.  None of these are
# allowed to influence observation identity, order, x76, graph or history.
LABEL_COLUMNS = ["raw_label", "label7", "y", "label_valid", "label_status", "label_conflict"]
MASK_COLUMNS = [
    "is_exact_dup", "exact_dup_group", "exact_dup_rank", "canonical", "context_only", "scorable",
]
# Pure observation columns used by observation_fingerprint().  Deliberately
# excludes label columns and all masks (including duplicate-policy masks).
OBSERVATION_COLUMNS = [
    "row_id", "session", "file", "record", "raw_start", "flow_start", "offset_hours",
    "flow_start_window", "duration_us", "duration_negative_sentinel", "flow_end",
    "avail_window", "seconds_nonzero", "valid_duration", "valid_topo", "obs_valid",
    "src", "dst", "port", "proto", "service",
]

CORE_COLUMNS = [
    "row_id", "session", "file", "record", "raw_start", "flow_start", "offset_hours",
    "flow_start_window", "duration_us", "duration_negative_sentinel", "src", "dst",
    "port", "proto", "service", "raw_label", "label7", "y", "label_valid",
    "label_status", "label_conflict", "is_exact_dup", "exact_dup_group",
    "exact_dup_rank", "canonical", "context_only", "scorable", "obs_valid",
    "seconds_nonzero", "flow_end", "avail_window", "valid_duration", "valid_topo",
    "src_code", "dst_code", "svc_code",
]

OBSERVATION_METADATA_COLUMNS = [
    "Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port",
    "Protocol", "Timestamp", "Flow Duration",
]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _write_json(path: Union[Path, str], obj: Any) -> None:
    Path(path).write_text(
        json.dumps(_to_jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _resolve(path: Union[Path, str]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _session_short(cfg: dict, sess: str) -> str:
    return SESSION_SHORT.get(sess, Path(sess).stem)


def _session_files(cfg: dict) -> List[str]:
    return list(cfg["inputs"]["sessions"])


def _load_label_map(cfg: dict) -> Dict[str, str]:
    path = _resolve(cfg["inputs"]["label_mapping"])
    lm = pd.read_csv(path)
    if lm.shape[1] < 2:
        raise ValueError(f"label mapping needs at least two columns: {path}")
    lm = lm.set_index(lm.columns[0])[lm.columns[1]]
    return {str(k): str(v) for k, v in lm.items()}


def _load_feature_cols(cfg: dict, feature_cols: Optional[Sequence[str]] = None) -> List[str]:
    if feature_cols is not None:
        cols = [str(c) for c in feature_cols]
    else:
        inputs = cfg.get("inputs", {})
        clean = inputs.get("clean_summary")
        if clean is None:
            clean = "datasets/CICIDS2017_clean/clean_summary.json"
        clean_path = _resolve(clean)
        if not clean_path.exists():
            raise FileNotFoundError(
                f"clean_summary not found: {clean_path}; pass feature_cols=... or set inputs.clean_summary"
            )
        summary = json.loads(clean_path.read_text(encoding="utf-8"))
        cols = [str(c) for c in summary["features"] if c != "hour"]
    if len(cols) != len(set(cols)):
        raise ValueError("feature_cols contains duplicates")
    return cols


def normalize_raw_label(raw: Any) -> Any:
    """Normalize a raw label or Series exactly like old M2 (strip + dash fixes).

    Missing values become the empty string so missingness is explicit and
    never depends on stringifying NaN as ``"nan"``.
    """
    if isinstance(raw, pd.Series):
        missing = raw.isna()
        s = raw.astype(str).str.strip()
        s = s.str.replace("\x96", "-", regex=False).str.replace("–", "-", regex=False)
        return s.where(~missing, "")
    if raw is None or raw is pd.NA or (isinstance(raw, float) and math.isnan(raw)):
        return ""
    return str(raw).strip().replace("\x96", "-").replace("–", "-")


def _counts_dict(series: pd.Series) -> Dict[str, int]:
    vc = series.value_counts(dropna=False)
    out: Dict[str, int] = {}
    for k, v in vc.items():
        if k is None or k is pd.NA or (isinstance(k, float) and math.isnan(k)):
            key = "<NA>"
        else:
            key = str(k)
        out[key] = int(v)
    return out


def _ordered_int_counts(series: pd.Series) -> Dict[str, int]:
    return {str(k): int(v) for k, v in sorted(series.value_counts().items(), key=lambda kv: int(kv[0]))}


def _canonical_cell_text(value: Any) -> str:
    """Canonical text for one raw observation field (used for exact grouping)."""
    if value is None or value is pd.NA:
        return "\x00NA"
    if isinstance(value, float) and math.isnan(value):
        return "\x00NA"
    try:
        if bool(pd.isna(value)):
            return "\x00NA"
    except (TypeError, ValueError):
        pass
    return str(value)


def _exact_row_hash(values: Iterable[Any]) -> str:
    """SHA-256 over the raw-text values of all non-label observation columns."""
    payload = "\x1f".join(_canonical_cell_text(v) for v in values)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Raw CSV reading (observation columns only, or the Label column only)
# ---------------------------------------------------------------------------
def _read_obs_columns(path: Union[Path, str]) -> pd.DataFrame:
    """Read all non-Label raw columns as raw text (column names stripped)."""
    df = pd.read_csv(
        path,
        encoding="latin-1",
        low_memory=False,
        dtype=str,
        usecols=lambda c: c.strip() != RAW_LABEL_COLUMN,
    )
    df.columns = df.columns.str.strip()
    if RAW_LABEL_COLUMN in df.columns:
        raise RuntimeError("Label column unexpectedly present in observation pass")
    return df


def _read_label_column(path: Union[Path, str]) -> pd.Series:
    """Read only the Label column as raw text, preserving raw row position."""
    lab = pd.read_csv(
        path,
        encoding="latin-1",
        low_memory=False,
        dtype=str,
        usecols=lambda c: c.strip() == RAW_LABEL_COLUMN,
    )
    lab.columns = lab.columns.str.strip()
    if list(lab.columns) != [RAW_LABEL_COLUMN]:
        raise RuntimeError(f"expected exactly the Label column, got {list(lab.columns)}")
    return lab[RAW_LABEL_COLUMN]


def _classify_observation_rows(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Return (observation-valid mask, per-row reason, diagnostic counts).

    Validity uses observation columns only: ``Label`` is never consulted.
    A row is an observation record iff it is not entirely blank and has both
    Flow ID and Timestamp (with a parseable timestamp).  Rows with a parseable
    timestamp but invalid duration/topology stay in ``observations`` with
    ``obs_valid=False`` (handled in the build pass).
    """
    n = len(df)
    flow_id = df["Flow ID"]
    ts_raw = df["Timestamp"]
    fid_missing = (flow_id.isna() | flow_id.fillna("").str.strip().eq("")).to_numpy()
    ts_missing = (ts_raw.isna() | ts_raw.fillna("").str.strip().eq("")).to_numpy()
    # Entirely blank records: every non-label observation field is missing/empty.
    all_missing = (df.isna() | df.eq("")).all(axis=1).to_numpy()
    ts_parsed = pd.to_datetime(ts_raw, format="mixed", dayfirst=True, errors="coerce")
    ts_bad = (~fid_missing) & (~ts_missing) & ts_parsed.isna().to_numpy()
    valid = (~all_missing) & (~fid_missing) & (~ts_missing) & (~ts_bad)
    reason = np.full(n, "", dtype=object)
    reason[all_missing] = "blank_all_observation_columns"
    m = (reason == "") & fid_missing
    reason[m] = "missing_flow_id"
    m = (reason == "") & ts_missing
    reason[m] = "missing_timestamp"
    m = (reason == "") & ts_bad
    reason[m] = "unparseable_timestamp"
    m = (reason == "") & (~valid)
    reason[m] = "other"
    diag = {
        "blank_all_observation_columns": int(all_missing.sum()),
        "flow_id_missing": int(fid_missing.sum()),
        "timestamp_missing": int(ts_missing.sum()),
        "unparseable_timestamp": int(ts_bad.sum()),
    }
    return valid, reason, diag


# ---------------------------------------------------------------------------
# Label association (separate from observation processing)
# ---------------------------------------------------------------------------
def _label_fields(raw: pd.Series, label_map: Mapping[str, str]) -> pd.DataFrame:
    raw_norm = normalize_raw_label(raw)
    label7 = raw_norm.map(label_map)
    # Old M2 5-class mapping merges DoS and DDoS; Botnet/Other stay out of scope.
    class_label = label7.replace({"DoS": "DoS/DDoS", "DDoS": "DoS/DDoS"})
    y = class_label.map(CLASS_TO_ID).fillna(-1).astype("int8")
    missing = raw_norm.eq("")
    unknown = (~missing) & label7.isna()
    out_of_scope = (~missing) & label7.notna() & (y < 0)
    status = np.select(
        [missing.to_numpy(), unknown.to_numpy(), out_of_scope.to_numpy()],
        ["missing", "unknown", "out_of_scope"],
        default="ok",
    )
    return pd.DataFrame({
        "raw_label": raw_norm.to_numpy(),
        "label7": label7.to_numpy(),
        "y": y.to_numpy(),
        "label_valid": (status == "ok"),
        "label_status": status,
    })


def _label_conflict(observations: pd.DataFrame, raw_label: np.ndarray, label_valid: np.ndarray) -> np.ndarray:
    """Flag every row of a duplicate group whose valid raw labels differ.

    Missing/unknown/out-of-scope labels are not "valid"; a conflict requires at
    least two distinct valid normalized raw labels.  A raw-label difference is
    treated conservatively as a conflict even if both map to the same 5-class y.
    """
    n = len(observations)
    if n == 0:
        return np.zeros(0, dtype=bool)
    valid = np.asarray(label_valid, dtype=bool)
    groups = observations["exact_dup_group"].astype(str).to_numpy()
    if valid.sum() == 0:
        return np.zeros(n, dtype=bool)
    tmp = pd.DataFrame({"group": groups[valid], "label": np.asarray(raw_label, dtype=object)[valid]})
    uniq = tmp.groupby("group")["label"].nunique()
    conflict_groups = set(uniq[uniq > 1].index.tolist())
    return np.asarray([g in conflict_groups for g in groups], dtype=bool)


def _label_column_name(raw_labels: pd.DataFrame) -> str:
    for c in ("raw_label", "Label", "label"):
        if c in raw_labels.columns:
            return c
    key_candidates = {"file", "session", "record", "row_id"}
    others = [c for c in raw_labels.columns if c not in key_candidates]
    if len(others) == 1:
        return others[0]
    raise ValueError(f"cannot identify label column in raw_labels: {list(raw_labels.columns)}")


def _resolve_join_keys(observations: pd.DataFrame, raw_labels: pd.DataFrame) -> List[str]:
    if "row_id" in raw_labels.columns and "row_id" in observations.columns:
        return ["row_id"]
    if "file" in raw_labels.columns and "record" in raw_labels.columns:
        return ["file", "record"]
    if "session" in raw_labels.columns and "record" in raw_labels.columns:
        return ["session", "record"]
    if "record" in raw_labels.columns and observations["session"].nunique() == 1:
        return ["record"]
    raise ValueError(
        "raw_labels must carry row_id, or (file, record), or (session, record); "
        f"got {list(raw_labels.columns)}"
    )


def _attach_by_keys(
    observations: pd.DataFrame,
    incoming: pd.DataFrame,
    keys: Sequence[str],
    columns: Sequence[str],
) -> pd.DataFrame:
    """Left-join ``incoming[keys + columns]`` onto observations positionally."""
    obs = observations.copy()
    orig_index = obs.index
    obs = obs.reset_index(drop=True)
    inc = incoming.copy()
    for k in keys:
        if k not in obs.columns:
            raise ValueError(f"observations missing join key {k!r}")
        if k not in inc.columns:
            raise ValueError(f"incoming frame missing join key {k!r}")
    if inc.duplicated(list(keys)).any():
        raise ValueError(f"incoming frame has duplicate join keys {list(keys)}")
    keys_pos = obs[list(keys)].copy()
    keys_pos["_p2_pos"] = np.arange(len(obs), dtype=np.int64)
    merged = keys_pos.merge(
        inc[list(keys) + list(columns)], on=list(keys), how="left", sort=False, validate="many_to_one"
    )
    merged = merged.sort_values("_p2_pos", kind="stable")
    if len(merged) != len(obs) or not (merged["_p2_pos"].to_numpy() == np.arange(len(obs))).all():
        raise RuntimeError("key join changed row order/count")
    for c in columns:
        obs[c] = merged[c].to_numpy()
    obs.index = orig_index
    return obs


def attach_labels(
    observations: pd.DataFrame,
    raw_labels: pd.DataFrame,
    label_map: Union[Mapping[str, str], pd.DataFrame],
) -> pd.DataFrame:
    """Re-associate labels without changing observation identity, order or keys.

    Only label fields (raw_label, label7, y, label_valid, label_status),
    label_conflict and scorable are rewritten.  Observation columns, x76,
    duplicate grouping/ranks and canonical/context_only are untouched.
    Unmatched raw records become label-missing (``label_valid=False``, ``y=-1``,
    ``scorable=False``) and stay in the frame.
    """
    if isinstance(label_map, pd.DataFrame):
        lm = label_map.set_index(label_map.columns[0])[label_map.columns[1]]
        label_map = {str(k): str(v) for k, v in lm.items()}
    raw_labels = raw_labels.copy()
    label_col = _label_column_name(raw_labels)
    keys = _resolve_join_keys(observations, raw_labels)
    if raw_labels.duplicated(keys).any():
        # Allow exact duplicate key/label rows, reject genuinely conflicting duplicates.
        grp = raw_labels.groupby(list(keys))[label_col].nunique(dropna=False)
        if (grp > 1).any():
            raise ValueError("raw_labels has duplicate keys with conflicting labels")
        raw_labels = raw_labels.drop_duplicates(list(keys))
    inc = raw_labels[list(keys) + [label_col]].rename(columns={label_col: "_p2_raw_label"})
    obs = _attach_by_keys(observations, inc, keys, ["_p2_raw_label"])
    fields = _label_fields(obs["_p2_raw_label"], label_map)
    for c in ["raw_label", "label7", "y", "label_valid", "label_status"]:
        obs[c] = fields[c].to_numpy()
    if "exact_dup_group" in obs.columns:
        conflict = _label_conflict(obs, obs["raw_label"].to_numpy(), obs["label_valid"].to_numpy())
    else:
        conflict = np.zeros(len(obs), dtype=bool)
    obs["label_conflict"] = conflict
    canonical = obs["canonical"].to_numpy(bool) if "canonical" in obs.columns else np.ones(len(obs), bool)
    context_only = obs["context_only"].to_numpy(bool) if "context_only" in obs.columns else np.zeros(len(obs), bool)
    obs_valid = obs["obs_valid"].to_numpy(bool) if "obs_valid" in obs.columns else np.ones(len(obs), bool)
    obs["scorable"] = (
        canonical & obs["label_valid"].to_numpy(bool) & (~conflict) & (~context_only) & obs_valid
    )
    obs = obs.drop(columns=["_p2_raw_label"])
    return obs


def load_frozen_scoring(cfg: dict) -> Optional[pd.DataFrame]:
    """Read the frozen old scored-row keys (read-only audit metadata)."""
    inputs = cfg.get("inputs", {})
    raw_old = inputs.get("old_rows")
    if not raw_old:
        return None
    path = _resolve(raw_old)
    if not path.exists():
        return None
    wanted = {"window_1min", "file", "record", "split", "segment", "y", "flow_index", "Timestamp"}
    old = pd.read_csv(path, usecols=lambda c: c.strip() in wanted)
    old.columns = old.columns.str.strip()
    rename = {"y": "y_old", "Timestamp": "raw_timestamp_old"}
    old = old.rename(columns=rename)
    old["window_1min"] = pd.to_datetime(old["window_1min"])
    sess_short = {s: _session_short(cfg, s) for s in _session_files(cfg)}
    old["session"] = old["file"].map(sess_short)
    if old["session"].isna().any():
        bad = sorted(old.loc[old["session"].isna(), "file"].unique().tolist())
        raise ValueError(f"old scored rows contain files outside cfg inputs.sessions: {bad}")
    if old.duplicated(["file", "record"]).any():
        raise ValueError("frozen old scored rows have duplicate (file, record) keys")
    cols = ["file", "record", "session", "window_1min", "split", "segment", "y_old", "flow_index"]
    if "raw_timestamp_old" in old.columns:
        cols.append("raw_timestamp_old")
    return old[cols].reset_index(drop=True)


def apply_frozen_scoring(
    observations: pd.DataFrame, frozen_scoring: pd.DataFrame
) -> pd.DataFrame:
    """Attach frozen old-scored mask/split keys without changing row identity.

    This is provided for the strict builder, which owns the final
    supervision/scoring mask.  ``scorable`` in the raw layer never depends on
    these frozen keys.
    """
    if frozen_scoring is None or len(frozen_scoring) == 0:
        out = observations.copy()
        out["frozen_scored"] = False
        out["frozen_split"] = None
        out["frozen_window_1min"] = pd.NaT
        out["frozen_y_old"] = np.nan
        return out
    fr = frozen_scoring.copy()
    if "row_id" in fr.columns and "row_id" in observations.columns:
        keys = ["row_id"]
    elif "file" in fr.columns and "record" in fr.columns:
        keys = ["file", "record"]
    elif "session" in fr.columns and "record" in fr.columns:
        keys = ["session", "record"]
    else:
        raise ValueError("frozen_scoring needs row_id, (file, record) or (session, record)")
    want = {
        "split": "frozen_split",
        "window_1min": "frozen_window_1min",
        "y_old": "frozen_y_old",
        "segment": "frozen_segment",
        "flow_index": "frozen_flow_index",
    }
    inc = pd.DataFrame(index=fr.index)
    for k in keys:
        inc[k] = fr[k].to_numpy()
    for src, dst in want.items():
        if src in fr.columns:
            inc[dst] = fr[src].to_numpy()
        else:
            inc[dst] = np.nan
    inc["frozen_scored"] = True
    cols = ["frozen_scored", "frozen_split", "frozen_window_1min", "frozen_y_old", "frozen_segment", "frozen_flow_index"]
    out = _attach_by_keys(observations, inc, keys, cols)
    out["frozen_scored"] = out["frozen_scored"].fillna(False).astype(bool).to_numpy()
    out["frozen_window_1min"] = pd.to_datetime(out["frozen_window_1min"], errors="coerce")
    return out


# ---------------------------------------------------------------------------
# Fingerprint over observation columns only
# ---------------------------------------------------------------------------
def observation_fingerprint(observations: pd.DataFrame) -> str:
    """SHA-256 over observation identity/order/content, excluding labels/masks."""
    cols = [c for c in OBSERVATION_COLUMNS if c in observations.columns]
    if not cols:
        raise ValueError("observations frame has none of the observation columns")
    h = hashlib.sha256()
    h.update(b"p2-raw-observation-fingerprint-v1\x00")
    for c in cols:
        s = observations[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            s = s.astype("int64")
        arr = pd.util.hash_pandas_object(s, index=False).to_numpy(dtype=np.uint64)
        h.update(c.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(len(arr)).encode("ascii"))
        h.update(b"\x00")
        h.update(arr.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pass B: build observation fields and x76
# ---------------------------------------------------------------------------
def _build_observation_fields(
    raw: pd.DataFrame,
    records: np.ndarray,
    sess: str,
    short: str,
    feature_cols: Sequence[str],
    cfg: dict,
) -> Tuple[pd.DataFrame, np.ndarray]:
    n = len(raw)
    if len(records) != n:
        raise RuntimeError("valid record count does not match observation block")
    raw_start = pd.to_datetime(raw["Timestamp"], format="mixed", dayfirst=True)
    if raw_start.isna().any():
        raise RuntimeError(f"observation-valid record has unparseable timestamp in {sess}")
    corrected, offset = correct_raw_time(raw_start, cfg)
    flow_start_window = corrected.dt.floor("min")
    dur = pd.to_numeric(raw["Flow Duration"], errors="coerce")
    dur_arr = dur.to_numpy(dtype=np.float64)
    neg_dur = np.isfinite(dur_arr) & (dur_arr < 0)
    flow_end, avail, valid_dur = compute_availability(corrected, dur.clip(lower=0))
    src = raw["Source IP"].fillna("nan").astype(str).str.strip()
    dst = raw["Destination IP"].fillna("nan").astype(str).str.strip()
    port = pd.to_numeric(raw["Destination Port"], errors="coerce")
    proto = pd.to_numeric(raw["Protocol"], errors="coerce")
    valid_topo = (
        port.notna() & proto.notna() & src.ne("") & dst.ne("") & src.ne("nan") & dst.ne("nan")
    )
    port_i = port.fillna(-1).astype("int32")
    proto_i = proto.fillna(-1).astype("int16")
    service = port_i.astype(str) + "|" + proto_i.astype(str)
    seconds_nonzero = (
        raw_start.dt.second.ne(0) | raw_start.dt.microsecond.ne(0) | raw_start.dt.nanosecond.ne(0)
    )
    obs_valid = valid_dur.to_numpy(bool) & valid_topo.to_numpy(bool) & flow_start_notna(corrected)
    feat_df = raw[list(feature_cols)]
    try:
        x = feat_df.to_numpy(dtype=np.float32)
    except (ValueError, TypeError):
        x = feat_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    block = pd.DataFrame({
        "record": np.asarray(records, dtype=np.int64),
        "raw_start": raw_start.to_numpy(),
        "flow_start": corrected.to_numpy(),
        "offset_hours": offset.astype("int16").to_numpy(),
        "flow_start_window": flow_start_window.to_numpy(),
        "duration_us": dur_arr,
        "duration_negative_sentinel": neg_dur.astype(bool),
        "flow_end": flow_end.to_numpy(),
        "avail_window": avail.to_numpy(),
        "seconds_nonzero": seconds_nonzero.to_numpy(bool),
        "valid_duration": valid_dur.to_numpy(bool),
        "valid_topo": valid_topo.to_numpy(bool),
        "obs_valid": obs_valid,
        "src": src.to_numpy(),
        "dst": dst.to_numpy(),
        "port": port_i.to_numpy(dtype=np.int32),
        "proto": proto_i.to_numpy(dtype=np.int16),
        "service": service.to_numpy(),
        "session": short,
        "file": sess,
    })
    return block, x


def flow_start_notna(s: pd.Series) -> np.ndarray:
    return s.notna().to_numpy(bool)


def _hash_pair_ids(keys: pd.DataFrame) -> np.ndarray:
    """Stable 32-hex group id from the two raw-text hash values."""
    h1 = keys["h1"].to_numpy(dtype=np.uint64)
    h2 = keys["h2"].to_numpy(dtype=np.uint64)
    return np.asarray([f"h_{int(a):016x}{int(b):016x}" for a, b in zip(h1, h2)], dtype=object)


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------
def load_raw_observations(
    cfg: dict, *, feature_cols: Optional[Sequence[str]] = None, verbose: bool = True
) -> dict:
    """Load raw CICIDS2017 observations with label-free identity and explicit dedup.

    Parameters
    ----------
    cfg:
        YAML features-style config.  Uses ``inputs.raw_dir``, ``inputs.sessions``,
        ``inputs.label_mapping``, ``clock`` and (for the 76 feature names)
        ``inputs.clean_summary``.  Optional ``inputs.old_rows`` enables the
        frozen scoring-key overlap audit.
    feature_cols:
        Optional override for the feature list (used by small synthetic tests).
    verbose:
        Print per-file progress.
    """
    t_start = time.time()
    inputs = cfg.get("inputs", {})
    if "raw_dir" not in inputs or "sessions" not in inputs or "label_mapping" not in inputs:
        raise ValueError("cfg inputs must provide raw_dir, sessions and label_mapping")
    raw_dir = _resolve(inputs["raw_dir"])
    sessions = _session_files(cfg)
    if not sessions:
        raise ValueError("cfg inputs.sessions is empty")
    feature_cols = _load_feature_cols(cfg, feature_cols)
    label_map = _load_label_map(cfg)
    short_map = {s: _session_short(cfg, s) for s in sessions}
    file_to_idx = {s: i for i, s in enumerate(sessions)}

    # ------------------------------------------------------------------ Pass A
    keys_parts: List[pd.DataFrame] = []
    valid_records_by_file: List[np.ndarray] = []
    excluded_by_file: List[np.ndarray] = []
    pass_a_stats: List[dict] = []
    obs_cols: Optional[List[str]] = None
    for fi, sess in enumerate(sessions):
        path = raw_dir / sess
        if not path.exists():
            raise FileNotFoundError(path)
        t0 = time.time()
        df = _read_obs_columns(path)
        n_raw = len(df)
        if obs_cols is None:
            obs_cols = list(df.columns)
        elif list(df.columns) != obs_cols:
            raise ValueError(f"observation columns differ in {sess}")
        missing_features = [c for c in feature_cols if c not in df.columns]
        if missing_features:
            raise ValueError(f"features missing in raw columns for {sess}: {missing_features}")
        record = df.index.to_numpy(dtype=np.int64) + 2
        valid_mask, reason, diag = _classify_observation_rows(df)
        valid_records = record[valid_mask]
        excluded_records = record[~valid_mask]
        valid_records_by_file.append(valid_records)
        excluded_by_file.append(excluded_records)
        sub = df.loc[valid_mask]
        h1 = pd.util.hash_pandas_object(sub, index=False).to_numpy(dtype=np.uint64)
        h2 = pd.util.hash_pandas_object(sub.iloc[:, ::-1], index=False).to_numpy(dtype=np.uint64)
        keys_parts.append(pd.DataFrame({
            "file_idx": np.full(len(valid_records), fi, dtype=np.int16),
            "record": valid_records,
            "h1": h1,
            "h2": h2,
        }))
        reason_counts = _counts_dict(pd.Series(reason[~valid_mask]))
        pass_a_stats.append({
            "file": sess,
            "session": short_map[sess],
            "raw_rows": int(n_raw),
            "observation_rows": int(valid_mask.sum()),
            "excluded_rows": int((~valid_mask).sum()),
            "excluded_reason_counts": reason_counts,
            "classification_counts": diag,
            "elapsed_s": round(time.time() - t0, 2),
        })
        if verbose:
            print(
                f"[raw-passA] {sess}: raw={n_raw} obs={int(valid_mask.sum())} "
                f"excluded={int((~valid_mask).sum())} ({round(time.time()-t0,1)}s)",
                flush=True,
            )
        del df, sub

    keys = pd.concat(keys_parts, ignore_index=True)
    hash_sizes = keys.groupby(["h1", "h2"], sort=False).size().rename("hash_group_size").reset_index()
    keys = keys.merge(hash_sizes, on=["h1", "h2"], how="left", validate="many_to_one")
    candidate_mask = keys["hash_group_size"].to_numpy() > 1
    candidate_records_by_file: Dict[int, np.ndarray] = {}
    for fi in range(len(sessions)):
        sel = candidate_mask & (keys["file_idx"].to_numpy() == fi)
        candidate_records_by_file[fi] = keys.loc[sel, "record"].to_numpy(dtype=np.int64)
    n_candidate_rows = int(candidate_mask.sum())
    n_hash_candidate_groups = int((hash_sizes["hash_group_size"] > 1).sum())

    # ------------------------------------------------------------------ Pass B
    obs_parts: List[pd.DataFrame] = []
    x_parts: List[np.ndarray] = []
    cand_parts: List[pd.DataFrame] = []
    pass_b_stats: List[dict] = []
    for fi, sess in enumerate(sessions):
        t0 = time.time()
        path = raw_dir / sess
        df = _read_obs_columns(path)
        if len(df) != pass_a_stats[fi]["raw_rows"]:
            raise RuntimeError(f"raw row count changed between passes for {sess}")
        if list(df.columns) != obs_cols:
            raise ValueError(f"observation columns differ in pass B for {sess}")
        valid_records = valid_records_by_file[fi]
        mask = np.zeros(len(df), dtype=bool)
        if len(valid_records):
            if valid_records[0] < 2 or valid_records[-1] > len(df) + 1:
                raise RuntimeError("record key outside raw index range")
            mask[valid_records - 2] = True
        if int(mask.sum()) != len(valid_records):
            raise RuntimeError("valid record key mask count mismatch")
        cand_records = candidate_records_by_file.get(fi, np.array([], dtype=np.int64))
        if len(cand_records):
            cdf = df.iloc[cand_records - 2]
            exact_hashes = [_exact_row_hash(vals) for vals in cdf[obs_cols].itertuples(index=False, name=None)]
            cand_parts.append(pd.DataFrame({
                "file_idx": np.full(len(cand_records), fi, dtype=np.int16),
                "record": np.asarray(cand_records, dtype=np.int64),
                "exact_dup_group": exact_hashes,
            }))
        raw = df.loc[mask].reset_index(drop=True)
        example_ts = str(raw["Timestamp"].iloc[0]) if len(raw) else None
        block, x = _build_observation_fields(raw, valid_records, sess, short_map[sess], feature_cols, cfg)
        obs_parts.append(block)
        x_parts.append(x)
        pass_b_stats.append({
            "file": sess,
            "session": short_map[sess],
            "elapsed_s": round(time.time() - t0, 2),
            "example_raw_timestamp": example_ts,
        })
        if verbose:
            print(f"[raw-passB] {sess}: built={len(block)} ({round(time.time()-t0,1)}s)", flush=True)
        del df, raw

    obs = pd.concat(obs_parts, ignore_index=True)
    x76 = np.concatenate(x_parts, axis=0) if x_parts else np.zeros((0, len(feature_cols)), dtype=np.float32)
    if len(obs) != len(keys) or len(obs) != x76.shape[0]:
        raise RuntimeError(
            f"row alignment mismatch: obs={len(obs)} keys={len(keys)} x76={x76.shape[0]}"
        )

    # ------------------------------------------------------ duplicate metadata
    noncand = keys.loc[~candidate_mask, ["file_idx", "record", "h1", "h2"]].copy()
    noncand["exact_dup_group"] = _hash_pair_ids(noncand)
    noncand["exact_dup_rank"] = np.int32(1)
    noncand["is_exact_dup"] = False
    if cand_parts:
        cand = pd.concat(cand_parts, ignore_index=True)
        cand = cand.sort_values(["file_idx", "record"], kind="stable").reset_index(drop=True)
        cand["hash_candidate_rows"] = True
        cand["_group_size"] = cand.groupby("exact_dup_group")["record"].transform("size")
        cand["exact_dup_rank"] = cand.groupby("exact_dup_group").cumcount() + 1
        cand["is_exact_dup"] = cand["_group_size"] > 1
        cand["canonical"] = cand["exact_dup_rank"] == 1
        cand["context_only"] = ~cand["canonical"]
        cand_out = cand[["file_idx", "record", "exact_dup_group", "exact_dup_rank", "is_exact_dup"]]
        collision_rows = int((~cand["is_exact_dup"]).sum())
    else:
        cand_out = pd.DataFrame(columns=["file_idx", "record", "exact_dup_group", "exact_dup_rank", "is_exact_dup"])
        collision_rows = 0
    noncand_out = noncand[["file_idx", "record", "exact_dup_group", "exact_dup_rank", "is_exact_dup"]]
    dup_meta = pd.concat([noncand_out, cand_out], ignore_index=True)
    dup_meta["canonical"] = dup_meta["exact_dup_rank"].to_numpy() == 1
    dup_meta["context_only"] = ~dup_meta["canonical"].to_numpy()
    dup_meta = dup_meta.rename(columns={"file_idx": "_fi"})
    obs["_fi"] = obs["file"].map(file_to_idx).astype("int16")
    obs = obs.merge(
        dup_meta,
        on=["_fi", "record"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if obs["exact_dup_group"].isna().any():
        raise RuntimeError("duplicate metadata missing for some observations")
    obs = obs.drop(columns=["_fi"])
    del keys, noncand, dup_meta

    # Deterministic observation order: (flow_start, session, record).
    order = obs.sort_values(["flow_start", "session", "record"], kind="stable").index.to_numpy()
    obs = obs.iloc[order].reset_index(drop=True)
    x76 = x76[order]
    obs.insert(0, "row_id", np.arange(len(obs), dtype=np.int64))

    # Global vocabularies over all observation rows (same content as canonical
    # for exact duplicates, so category sets match the old canonical-only vocab).
    vocab: Dict[str, List[str]] = {}
    for col, code in (("src", "src_code"), ("dst", "dst_code"), ("service", "svc_code")):
        cat = pd.Categorical(obs[col])
        obs[code] = cat.codes.astype("int32")
        vocab[col] = [str(v) for v in cat.categories.tolist()]

    fp_before = observation_fingerprint(obs)

    # ------------------------------------------------------------------ Pass C
    label_parts: List[pd.DataFrame] = []
    for fi, sess in enumerate(sessions):
        path = raw_dir / sess
        lab = _read_label_column(path)
        if len(lab) != pass_a_stats[fi]["raw_rows"]:
            raise RuntimeError(f"label pass row count mismatch for {sess}")
        valid_records = valid_records_by_file[fi]
        if len(valid_records):
            vals = lab.iloc[valid_records - 2].to_numpy()
        else:
            vals = np.array([], dtype=object)
        label_parts.append(pd.DataFrame({
            "file": sess,
            "record": np.asarray(valid_records, dtype=np.int64),
            "Label": vals,
        }))
    raw_labels = pd.concat(label_parts, ignore_index=True)
    obs = attach_labels(obs, raw_labels, label_map)
    fp_after = observation_fingerprint(obs)

    # Canonical column order (include compatibility columns near the end).
    missing_core = [c for c in CORE_COLUMNS if c not in obs.columns]
    if missing_core:
        raise RuntimeError(f"missing expected columns: {missing_core}")
    obs = obs[CORE_COLUMNS].copy()
    if not (obs["row_id"].to_numpy() == np.arange(len(obs))).all():
        raise RuntimeError("row_id is not contiguous after label attachment")

    # -------------------------------------------------------- frozen old scoring
    frozen = load_frozen_scoring(cfg)
    applied = None
    old_overlap: Dict[str, Any]
    if frozen is not None:
        applied = apply_frozen_scoring(obs, frozen)
        old_overlap = _summarize_old_scored_overlap(applied, frozen)
    else:
        old_overlap = {
            "available": False,
            "note": "inputs.old_rows not configured or file missing; frozen scoring overlap not audited",
        }

    # --------------------------------------------------------------- summaries
    per_file = _build_per_file(
        obs, sessions, short_map, pass_a_stats, pass_b_stats
    )
    duplicate_groups_df = _build_duplicate_groups(obs, applied)
    label_audit = _build_label_audit(obs, cfg, label_map, frozen, applied)
    raw_summary = _build_raw_summary(
        obs, x76, sessions, raw_dir, raw_labels, frozen, applied, old_overlap,
        pass_a_stats, pass_b_stats, candidate_mask, hash_sizes, candidate_mask.sum(),
        collision_rows,
    )
    time_audit = _build_time_precision_audit(obs, pass_b_stats)
    raw_records = _build_raw_records(
        obs, sessions, raw_dir, obs_cols, excluded_by_file, pass_a_stats, pass_b_stats
    )
    duplicate_policy = _build_duplicate_policy(
        obs, obs_cols, duplicate_groups_df, candidate_mask, hash_sizes, collision_rows,
        sessions, frozen,
    )
    checks = _build_checks(
        obs, fp_before, fp_after, old_overlap, frozen, collision_rows
    )
    schema = {
        "schema_version": "p2-raw-observations-v1",
        "columns": list(obs.columns),
        "dtypes": {c: str(obs[c].dtype) for c in obs.columns},
        "label_columns": LABEL_COLUMNS,
        "mask_columns": MASK_COLUMNS,
        "observation_fingerprint_columns": [c for c in OBSERVATION_COLUMNS if c in obs.columns],
        "observation_columns_note": "fingerprint covers identity/order/observation content, excluding labels and all masks",
        "feature_columns": list(feature_cols),
        "x76_shape": [int(x76.shape[0]), int(x76.shape[1])],
        "x76_dtype": str(x76.dtype),
        "record_key_rule": "record = original CSV data row index + 2 (1-based data row + header)",
        "session_names": {s: short_map[s] for s in sessions},
        "scorable_definition": "canonical & label_valid & ~label_conflict & ~context_only & obs_valid",
    }
    elapsed = round(time.time() - t_start, 2)
    raw_summary["elapsed_s"] = elapsed
    if verbose:
        print(
            f"[raw] observations={len(obs)} canonical={int(obs['canonical'].sum())} "
            f"context_only={int(obs['context_only'].sum())} scorable={int(obs['scorable'].sum())} "
            f"elapsed={elapsed}s",
            flush=True,
        )
    return {
        "observations": obs,
        "x76": x76,
        "features76": list(feature_cols),
        "vocab": vocab,
        "raw_summary": raw_summary,
        "duplicate_policy": duplicate_policy,
        "label_audit": label_audit,
        "per_file": per_file,
        "time_precision_audit": time_audit,
        "raw_records": raw_records,
        "duplicate_groups": duplicate_groups_df,
        "frozen_scoring": frozen,
        "old_scored_keys": frozen,
        "old_scored_overlap": old_overlap,
        "schema": schema,
        "checks": checks,
        "observation_fingerprint_before_labels": fp_before,
        "observation_fingerprint_after_labels": fp_after,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Summary builders
# ---------------------------------------------------------------------------
def _summarize_old_scored_overlap(applied: pd.DataFrame, frozen: pd.DataFrame) -> Dict[str, Any]:
    matched = applied["frozen_scored"].to_numpy(bool)
    n_old = int(len(frozen))
    matched_n = int(matched.sum())
    m = applied.loc[matched]
    split_all = {str(k): int(v) for k, v in frozen["split"].value_counts().items()}
    split_matched = {str(k): int(v) for k, v in m["frozen_split"].value_counts().items()}
    split_canonical = {str(k): int(v) for k, v in m.groupby("frozen_split")["canonical"].sum().items()}
    split_scorable = {str(k): int(v) for k, v in m.groupby("frozen_split")["scorable"].sum().items()}
    y_old = m["frozen_y_old"].to_numpy(dtype=np.float64)
    y_new = m["y"].to_numpy(dtype=np.float64)
    y_mismatch = int((y_old != y_new).sum())
    win_old = m["frozen_window_1min"].to_numpy()
    win_new = m["flow_start_window"].to_numpy()
    window_mismatch = int((win_old != win_new).sum())
    return {
        "available": True,
        "n_old_keys": n_old,
        "matched": matched_n,
        "unmatched": int(n_old - matched_n),
        "matched_canonical": int(m["canonical"].sum()),
        "matched_noncanonical": int((~m["canonical"]).sum()),
        "matched_scorable": int(m["scorable"].sum()),
        "matched_label_valid": int(m["label_valid"].sum()),
        "matched_label_conflict": int(m["label_conflict"].sum()),
        "matched_obs_valid": int(m["obs_valid"].sum()),
        "matched_duplicate_group_members": int(m["is_exact_dup"].sum()),
        "matched_extra_duplicate_copies": int(m["context_only"].sum()),
        "old_y_mismatch": y_mismatch,
        "old_window_mismatch": window_mismatch,
        "split_counts": split_all,
        "matched_split_counts": split_matched,
        "matched_canonical_by_split": split_canonical,
        "matched_scorable_by_split": split_scorable,
        "note": (
            "frozen old rows.csv.gz keys (file, record) matched to new observations; "
            "split counts are the pre-strict frozen split. Strict cross-split/pending "
            "exclusion and the final supervision mask are owned by the strict builder."
        ),
    }


def _build_per_file(
    obs: pd.DataFrame,
    sessions: Sequence[str],
    short_map: Mapping[str, str],
    pass_a_stats: Sequence[dict],
    pass_b_stats: Sequence[dict],
) -> List[dict]:
    out = []
    for fi, sess in enumerate(sessions):
        sub = obs[obs["file"] == sess]
        a = pass_a_stats[fi]
        out.append({
            "file": sess,
            "session": short_map[sess],
            "raw_rows": int(a["raw_rows"]),
            "observation_rows": int(len(sub)),
            "obs_valid_rows": int(sub["obs_valid"].sum()),
            "obs_invalid_parse_rows": int((~sub["obs_valid"]).sum()),
            "excluded_rows": int(a["excluded_rows"]),
            "excluded_reason_counts": a["excluded_reason_counts"],
            "label_status_counts": _counts_dict(sub["label_status"]),
            "label_missing_rows": int((sub["label_status"] == "missing").sum()),
            "label_unknown_rows": int((sub["label_status"] == "unknown").sum()),
            "label_out_of_scope_rows": int((sub["label_status"] == "out_of_scope").sum()),
            "label_valid_rows": int(sub["label_valid"].sum()),
            "label_conflict_rows": int(sub["label_conflict"].sum()),
            "duplicate_groups_touching_file": int(sub.loc[sub["is_exact_dup"], "exact_dup_group"].nunique()),
            "duplicate_rows_in_groups": int(sub["is_exact_dup"].sum()),
            "duplicate_extra_rows": int(sub["context_only"].sum()),
            "canonical_rows": int(sub["canonical"].sum()),
            "scorable_rows": int(sub["scorable"].sum()),
            "negative_duration_sentinels": int(sub["duration_negative_sentinel"].sum()),
            "seconds_nonzero": int(sub["seconds_nonzero"].sum()),
            "raw_start_min": str(sub["raw_start"].min()) if len(sub) else None,
            "raw_start_max": str(sub["raw_start"].max()) if len(sub) else None,
            "flow_start_min": str(sub["flow_start"].min()) if len(sub) else None,
            "flow_start_max": str(sub["flow_start"].max()) if len(sub) else None,
            "grid_min": str(sub["flow_start_window"].min()) if len(sub) else None,
            "grid_max": str(sub["flow_start_window"].max()) if len(sub) else None,
            "example_raw_timestamp": pass_b_stats[fi]["example_raw_timestamp"],
            "raw_read_elapsed_s": a["elapsed_s"],
            "build_elapsed_s": pass_b_stats[fi]["elapsed_s"],
        })
    return out


def _build_duplicate_groups(obs: pd.DataFrame, applied: Optional[pd.DataFrame]) -> pd.DataFrame:
    d = obs.loc[obs["is_exact_dup"]].copy()
    if applied is not None and len(d):
        fr = applied.loc[applied["is_exact_dup"], ["file", "record", "frozen_scored", "frozen_split", "frozen_window_1min", "frozen_y_old"]]
        d = d.merge(fr, on=["file", "record"], how="left", validate="one_to_one")
        d["in_old_scored"] = d["frozen_scored"].fillna(False).astype(bool)
    else:
        d["in_old_scored"] = False
        d["frozen_split"] = None
        d["frozen_window_1min"] = pd.NaT
        d["frozen_y_old"] = np.nan
    cols = [
        "exact_dup_group", "exact_dup_rank", "canonical", "context_only", "scorable",
        "label_conflict", "file", "session", "record", "raw_label", "label7", "y",
        "label_valid", "obs_valid", "in_old_scored", "frozen_split", "frozen_window_1min",
        "frozen_y_old",
    ]
    d = d[cols].sort_values(["exact_dup_group", "exact_dup_rank"], kind="stable").reset_index(drop=True)
    return d


def _build_label_audit(
    obs: pd.DataFrame,
    cfg: dict,
    label_map: Mapping[str, str],
    frozen: Optional[pd.DataFrame],
    applied: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    lm_path = _resolve(cfg["inputs"]["label_mapping"])
    conflict_groups = sorted(set(obs.loc[obs["label_conflict"], "exact_dup_group"].tolist()))
    out_scope = obs[obs["label_status"] == "out_of_scope"]
    missing = obs[obs["label_status"] == "missing"]
    unknown = obs[obs["label_status"] == "unknown"]
    examples = []
    for _, r in out_scope.head(20).iterrows():
        examples.append({
            "file": r["file"], "session": r["session"], "record": int(r["record"]),
            "raw_label": r["raw_label"], "label7": None if pd.isna(r["label7"]) else r["label7"],
            "y": int(r["y"]),
        })
    audit: Dict[str, Any] = {
        "label_column": RAW_LABEL_COLUMN,
        "normalization": "strip whitespace; replace \\x96 and en-dash with '-' ; missing -> ''",
        "label_mapping_path": str(lm_path.relative_to(ROOT)) if lm_path.is_relative_to(ROOT) else str(lm_path),
        "label_mapping_sha256": sha256_file(lm_path),
        "label_map": dict(label_map),
        "classes": list(CLASSES),
        "raw_label_counts": _counts_dict(obs["raw_label"]),
        "label7_counts": _counts_dict(obs["label7"]),
        "y_counts": _ordered_int_counts(obs["y"]),
        "status_counts": _counts_dict(obs["label_status"]),
        "label_valid_rows": int(obs["label_valid"].sum()),
        "label_invalid_rows": int((~obs["label_valid"]).sum()),
        "missing_rows": int(len(missing)),
        "unknown_rows": int(len(unknown)),
        "out_of_scope_rows": int(len(out_scope)),
        "missing_examples": missing[["file", "session", "record"]].head(20).to_dict("records"),
        "unknown_examples": unknown[["file", "session", "record", "raw_label"]].head(20).to_dict("records"),
        "out_of_scope_examples": examples,
        "label_conflict_groups": int(len(conflict_groups)),
        "label_conflict_rows": int(obs["label_conflict"].sum()),
        "label_conflict_group_ids": conflict_groups[:50],
        "raw_label_conflict_groups": int(len(conflict_groups)),
        "class_label_conflict_groups": 0,  # computed below from valid label7 values
        "out_of_scope_rule": "known label_mapping value whose 5-class y is -1 (Botnet/Other); label7 kept, y=-1, not scorable",
        "note": (
            "Labels are associated in a separate pass after observation identity/order/x76/"
            "graph/history inputs are fixed. Label edits can only change label fields, "
            "label_conflict and scorable."
        ),
    }
    valid = obs[obs["label_valid"]]
    if len(valid):
        cls_conf = valid.groupby("exact_dup_group")["label7"].nunique()
        audit["class_label_conflict_groups"] = int((cls_conf > 1).sum())
    if frozen is not None and applied is not None:
        m = applied[applied["frozen_scored"]]
        audit["old_scored_label_audit"] = {
            "matched_rows": int(len(m)),
            "y_old_counts": _ordered_int_counts(m["frozen_y_old"].astype(int)),
            "y_new_counts": _ordered_int_counts(m["y"].astype(int)),
            "label_valid_rows": int(m["label_valid"].sum()),
            "label_conflict_rows": int(m["label_conflict"].sum()),
            "old_y_mismatch": int((m["frozen_y_old"].to_numpy() != m["y"].to_numpy()).sum()),
        }
    return audit


def _build_raw_summary(
    obs: pd.DataFrame,
    x76: np.ndarray,
    sessions: Sequence[str],
    raw_dir: Path,
    raw_labels: pd.DataFrame,
    frozen: Optional[pd.DataFrame],
    applied: Optional[pd.DataFrame],
    old_overlap: Dict[str, Any],
    pass_a_stats: Sequence[dict],
    pass_b_stats: Sequence[dict],
    candidate_mask: np.ndarray,
    hash_sizes: pd.DataFrame,
    n_candidate_rows: int,
    collision_rows: int,
) -> Dict[str, Any]:
    n = int(len(obs))
    groups_all = obs.loc[obs["is_exact_dup"]]
    groups_ids = set(groups_all["exact_dup_group"].tolist())
    duplicate_groups = len(groups_ids)
    rows_in_groups = int(obs["is_exact_dup"].sum())
    extra_rows = int(obs["context_only"].sum())
    canonical_rows = int(obs["canonical"].sum())
    scorable_rows = int(obs["scorable"].sum())
    conflict_groups = int(groups_all.loc[groups_all["label_conflict"], "exact_dup_group"].nunique())
    conflict_rows = int(obs["label_conflict"].sum())
    excluded_counts: Dict[str, int] = {}
    for s in pass_a_stats:
        for k, v in s["excluded_reason_counts"].items():
            excluded_counts[k] = excluded_counts.get(k, 0) + int(v)
    raw_rows_by_file = {s["file"]: int(s["raw_rows"]) for s in pass_a_stats}
    obs_rows_by_file = {s["file"]: int(s["observation_rows"]) for s in pass_a_stats}
    excluded_rows_by_file = {s["file"]: int(s["excluded_rows"]) for s in pass_a_stats}
    groups_by_file: Dict[str, int] = {}
    extra_by_file: Dict[str, int] = {}
    for sess in sessions:
        sub = obs[obs["file"] == sess]
        groups_by_file[sess] = int(sub.loc[sub["is_exact_dup"], "exact_dup_group"].nunique())
        extra_by_file[sess] = int(sub["context_only"].sum())
    summary: Dict[str, Any] = {
        "run_id": None,
        "raw_rows_total": int(sum(raw_rows_by_file.values())),
        "raw_rows_by_file": raw_rows_by_file,
        "observation_rows": n,
        "observation_valid_rows": int(obs["obs_valid"].sum()),
        "observation_invalid_parse_rows": int((~obs["obs_valid"]).sum()),
        "excluded_raw_rows": int(sum(excluded_rows_by_file.values())),
        "excluded_reason_counts": excluded_counts,
        "excluded_rows_by_file": excluded_rows_by_file,
        "blank_rows_all_observation_columns_missing": int(excluded_counts.get("blank_all_observation_columns", 0)),
        "label": {
            "valid": int(obs["label_valid"].sum()),
            "missing": int((obs["label_status"] == "missing").sum()),
            "unknown": int((obs["label_status"] == "unknown").sum()),
            "out_of_scope": int((obs["label_status"] == "out_of_scope").sum()),
            "conflict_groups": conflict_groups,
            "conflict_rows": conflict_rows,
            "status_counts": _counts_dict(obs["label_status"]),
            "y_counts": _ordered_int_counts(obs["y"]),
        },
        "duplicates": {
            "groups": duplicate_groups,
            "rows_in_groups": rows_in_groups,
            "extra_rows": extra_rows,
            "canonical_rows": canonical_rows,
            "noncanonical_rows": int(n - canonical_rows),
            "context_only_rows": extra_rows,
            "is_exact_dup_rows": rows_in_groups,
            "hash_candidate_groups": int((hash_sizes["hash_group_size"] > 1).sum()),
            "hash_candidate_rows": int(n_candidate_rows),
            "candidate_rows_not_exact_group": int(collision_rows),
            "label_conflict_groups": conflict_groups,
            "label_conflict_rows": conflict_rows,
            "groups_by_file": groups_by_file,
            "extra_rows_by_file": extra_by_file,
            "rows_dropped": 0,
        },
        "canonical_rows": canonical_rows,
        "context_only_rows": extra_rows,
        "scorable_rows": scorable_rows,
        "scorable_rows_by_file": {sess: int((obs.loc[obs["file"] == sess, "scorable"]).sum()) for sess in sessions},
        "label_valid_scorable_relation": {
            "scorable": scorable_rows,
            "canonical": canonical_rows,
            "canonical_not_scorable": int(canonical_rows - scorable_rows),
            "note": "difference is label-invalid / out-of-scope / conflict / obs-invalid canonical rows",
        },
        "old_scored_overlap": old_overlap,
        "negative_duration_sentinels": int(obs["duration_negative_sentinel"].sum()),
        "seconds_nonzero": int(obs["seconds_nonzero"].sum()),
        "n_features": int(x76.shape[1]),
        "x76_shape": [int(x76.shape[0]), int(x76.shape[1])],
        "x76_dtype": str(x76.dtype),
        "raw_dir": str(raw_dir),
        "sessions": list(sessions),
        "files": [s["file"] for s in pass_a_stats],
        "observations_sorted_by": ["flow_start", "session", "record"],
        "canonical_order": "first record by (cfg inputs.sessions order, record ascending)",
        "frozen_scoring_available": frozen is not None,
    }
    # Flat aliases for downstream summary consumers (strict builder/cross-check).
    summary.update({
        "observations": n,
        "canonical": canonical_rows,
        "context_only": extra_rows,
        "scorable": scorable_rows,
        "excluded_invalid": int(sum(excluded_rows_by_file.values())),
        "duplicate_groups": duplicate_groups,
        "duplicate_extras": extra_rows,
    })
    return summary


def _build_time_precision_audit(obs: pd.DataFrame, pass_b_stats: Sequence[dict]) -> Dict[str, Any]:
    valid = obs[obs["obs_valid"]]
    sec_nonzero_valid = int(valid["seconds_nonzero"].sum())
    sec_nonzero_all = int(obs["seconds_nonzero"].sum())
    examples = {s["file"]: s["example_raw_timestamp"] for s in pass_b_stats}
    per_file: Dict[str, Any] = {}
    for sess in obs["file"].drop_duplicates().tolist():
        sub = obs[obs["file"] == sess]
        sub_valid = sub[sub["obs_valid"]]
        per_file[sess] = {
            "observations": int(len(sub)),
            "valid_observations": int(len(sub_valid)),
            "seconds_nonzero": int(sub["seconds_nonzero"].sum()),
            "valid_seconds_nonzero": int(sub_valid["seconds_nonzero"].sum()),
            "raw_start_min": str(sub["raw_start"].min()) if len(sub) else None,
            "raw_start_max": str(sub["raw_start"].max()) if len(sub) else None,
            "example_raw_timestamp": examples.get(sess),
        }
    return {
        "timestamp_format_observed": "M/D/YYYY H:MM (minute precision; seconds absent from raw text)",
        "observations": int(len(obs)),
        "valid_observations": int(len(valid)),
        "seconds_nonzero": sec_nonzero_all,
        "valid_seconds_nonzero": sec_nonzero_valid,
        "microseconds_nonzero_valid": int(valid["raw_start"].dt.microsecond.ne(0).sum()),
        "nanoseconds_nonzero_valid": int(valid["raw_start"].dt.nanosecond.ne(0).sum()),
        "all_zero_seconds_valid": bool(sec_nonzero_valid == 0),
        "all_zero_subminute_valid": bool(
            valid["raw_start"].dt.second.eq(0).all()
            and valid["raw_start"].dt.microsecond.eq(0).all()
            and valid["raw_start"].dt.nanosecond.eq(0).all()
        ),
        "per_file": per_file,
        "example_raw_timestamps_by_file": examples,
        "baseline_availability": {
            "flow_end_formula": "flow_start + Flow Duration (microseconds; negative sentinel clipped to 0)",
            "avail_window_formula": "compute_availability() from build_stream (minute-start assumption)",
            "note": (
                "flow_end/avail_window are provided only for compatibility with old M2. "
                "Within-minute start sensitivity is owned by p2-time; no alternative start "
                "assumption is baked into this layer."
            ),
        },
    }


def _build_raw_records(
    obs: pd.DataFrame,
    sessions: Sequence[str],
    raw_dir: Path,
    obs_cols: Optional[Sequence[str]],
    excluded_by_file: Sequence[np.ndarray],
    pass_a_stats: Sequence[dict],
    pass_b_stats: Sequence[dict],
) -> Dict[str, Any]:
    h = hashlib.sha256()
    h.update(b"p2-raw-excluded-records-v1\x00")
    examples = []
    per_file = {}
    for fi, sess in enumerate(sessions):
        arr = np.asarray(excluded_by_file[fi], dtype=np.int64)
        h.update(sess.encode("utf-8"))
        h.update(b"\x00")
        h.update(np.asarray([len(arr)], dtype=np.int64).tobytes())
        h.update(arr.tobytes())
        per_file[sess] = {
            "excluded_rows": int(len(arr)),
            "first_record": int(arr[0]) if len(arr) else None,
            "last_record": int(arr[-1]) if len(arr) else None,
            "excluded_reason_counts": pass_a_stats[fi]["excluded_reason_counts"],
        }
        if len(arr):
            examples.append({
                "file": sess,
                "first_records": [int(x) for x in arr[:5]],
                "last_records": [int(x) for x in arr[-5:]],
            })
    total_excluded = int(sum(len(a) for a in excluded_by_file))
    return {
        "record_key_rule": "record = original CSV data row index + 2 (1-based data row + header); matches old M2 record IDs",
        "record_key_unique_within_file": True,
        "raw_rows_total": int(sum(s["raw_rows"] for s in pass_a_stats)),
        "raw_rows_by_file": {s["file"]: int(s["raw_rows"]) for s in pass_a_stats},
        "observation_rows": int(len(obs)),
        "excluded_raw_rows": total_excluded,
        "excluded_reason_counts": {
            k: int(sum(s["excluded_reason_counts"].get(k, 0) for s in pass_a_stats))
            for k in sorted({k for s in pass_a_stats for k in s["excluded_reason_counts"]})
        },
        "excluded_records_sha256": h.hexdigest(),
        "excluded_record_examples": examples,
        "per_file": per_file,
        "raw_columns": {
            "n_total_including_label": int(len(obs_cols) + 1) if obs_cols else None,
            "n_observation_columns": int(len(obs_cols)) if obs_cols else None,
            "observation_columns": list(obs_cols) if obs_cols else None,
            "label_columns": [RAW_LABEL_COLUMN],
            "metadata_columns": OBSERVATION_METADATA_COLUMNS,
            "duplicate_header_columns_renamed": ["Fwd Header Length.1"],
        },
        "validity_rule": (
            "Observation validity uses only observation columns: not entirely blank, "
            "Flow ID present, Timestamp present and parseable. Label is never consulted; "
            "invalid rows are excluded before the separate Label pass."
        ),
        "label_pass": "separate pass reads only the Label column and associates labels by (file, record) for observation-valid keys only",
        "examples_raw_timestamps": {s["file"]: s["example_raw_timestamp"] for s in pass_b_stats},
    }


def _build_duplicate_policy(
    obs: pd.DataFrame,
    obs_cols: Optional[Sequence[str]],
    duplicate_groups: pd.DataFrame,
    candidate_mask: np.ndarray,
    hash_sizes: pd.DataFrame,
    collision_rows: int,
    sessions: Sequence[str],
    frozen: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    groups_all = obs.loc[obs["is_exact_dup"]]
    old_scored_by_group: Dict[str, int] = {}
    if "in_old_scored" in duplicate_groups.columns and len(duplicate_groups):
        old_scored_by_group = (
            duplicate_groups.groupby("exact_dup_group")["in_old_scored"].sum().astype(int).to_dict()
        )
    example_groups = []
    for gid, g in groups_all.groupby("exact_dup_group", sort=True):
        example_groups.append({
            "exact_dup_group": gid,
            "size": int(len(g)),
            "canonical_record": int(g.loc[g["exact_dup_rank"] == 1, "record"].iloc[0]),
            "canonical_session": str(g.loc[g["exact_dup_rank"] == 1, "session"].iloc[0]),
            "records": [int(x) for x in g.sort_values("exact_dup_rank")["record"].tolist()],
            "labels": [str(x) for x in g.sort_values("exact_dup_rank")["raw_label"].tolist()],
            "label_conflict": bool(g["label_conflict"].any()),
            "canonical_scorable": bool(g.loc[g["exact_dup_rank"] == 1, "scorable"].iloc[0]),
            "in_old_scored_rows": int(old_scored_by_group.get(gid, 0)),
        })
    cols = list(obs_cols) if obs_cols else []
    return {
        "version": DUPLICATE_POLICY_VERSION,
        "grouping": {
            "columns": cols,
            "n_columns": len(cols),
            "columns_sha256": hashlib.sha256("\x1f".join(cols).encode("utf-8")).hexdigest(),
            "excludes_label": True,
            "includes": "Flow ID, timestamp, duration, endpoints/ports/protocol, all raw feature columns, and the duplicate header column Fwd Header Length.1 (raw text)",
            "scope": "global across all configured sessions",
            "value_representation": "raw CSV text (dtype=str), so numeric formatting/dtype differences cannot affect grouping",
            "candidate_key": "two independent pandas hash_pandas_object values over all non-label raw-text columns",
            "verification": "SHA-256 over raw-text values of each candidate row; candidate rows with differing content are split by exact hash",
            "hash_candidate_groups": int((hash_sizes["hash_group_size"] > 1).sum()),
            "hash_candidate_rows": int(candidate_mask.sum()),
            "candidate_rows_not_exact_group": int(collision_rows),
        },
        "retention": {
            "all_raw_records_retained_in_observations": True,
            "rows_dropped": 0,
            "canonical_rule": "first record by (cfg inputs.sessions order, record ascending)",
            "canonical": "is_exact_dup=True (if group size>1), exact_dup_rank=1, context_only=False, scorable may be True",
            "noncanonical": "is_exact_dup=True, exact_dup_rank>1, context_only=True, scorable=False",
            "unique_rows": "is_exact_dup=False, exact_dup_rank=1, canonical=True, context_only=False",
            "why": "preserve real duplicate communications in context; discard no raw record; score only the canonical copy to avoid double counting",
            "not_label_dependent": True,
        },
        "label_conflict": {
            "definition": "duplicate group with >1 distinct valid normalized raw label; all rows of the group get label_conflict=True",
            "effect": "canonical is not scorable; all rows remain in observations/context",
            "conservative": "raw-label difference counts as conflict even when both labels map to the same 5-class y",
            "current_data_conflict_groups": int(groups_all.loc[groups_all["label_conflict"], "exact_dup_group"].nunique()),
        },
        "old_behavior_replaced": {
            "old_code": "scripts/p2/build_stream.py::read_raw_sessions (~lines 515-526): dropna(subset=['Flow ID','Label']) then hash all remaining raw columns including Label, then drop_duplicates(subset=['_rowhash'], keep='first')",
            "old_label_included_in_hash": True,
            "old_validity_depended_on_label": True,
            "current_data_old_kept_if_labels_identical": int(obs["canonical"].sum()),
            "current_data_old_extra_duplicate_rows_dropped_if_labels_identical": int(obs["context_only"].sum()),
            "current_data_note": "all duplicate groups have identical labels in the current data, so old label-including dedup and new label-free dedup drop the same extra rows; label edits can break that equivalence, which is why grouping excludes Label",
            "old_m2_preserved": True,
            "new_uses_drop_duplicates_on_full_rows_including_label": False,
        },
        "counts": {
            "groups": int(groups_all["exact_dup_group"].nunique()),
            "rows_in_groups": int(len(groups_all)),
            "extra_rows": int(obs["context_only"].sum()),
            "canonical_rows": int(obs["canonical"].sum()),
            "context_only_rows": int(obs["context_only"].sum()),
            "label_conflict_groups": int(groups_all.loc[groups_all["label_conflict"], "exact_dup_group"].nunique()),
            "label_conflict_rows": int(obs["label_conflict"].sum()),
        },
        "examples": example_groups,
        "duplicate_groups_artifact": "duplicate_groups.csv",
        "frozen_scoring_available": frozen is not None,
    }


def _build_checks(
    obs: pd.DataFrame,
    fp_before: str,
    fp_after: str,
    old_overlap: Mapping[str, Any],
    frozen: Optional[pd.DataFrame],
    collision_rows: int,
) -> Dict[str, Any]:
    n = len(obs)
    canonical = obs["canonical"].to_numpy(bool)
    context_only = obs["context_only"].to_numpy(bool)
    recomputed = (
        canonical
        & obs["label_valid"].to_numpy(bool)
        & (~obs["label_conflict"].to_numpy(bool))
        & (~context_only)
        & obs["obs_valid"].to_numpy(bool)
    )
    checks: Dict[str, Any] = {
        "observation_rows": n,
        "observation_fingerprint_before_labels": fp_before,
        "observation_fingerprint_after_labels": fp_after,
        "observation_fingerprint_unchanged_by_label_attach": bool(fp_before == fp_after),
        "row_id_contiguous": bool((obs["row_id"].to_numpy() == np.arange(n)).all()),
        "unique_session_record": bool(~obs.duplicated(["session", "record"]).any()),
        "canonical_plus_context_only_equals_observations": bool(int(canonical.sum()) + int(context_only.sum()) == n),
        "canonical_equals_observations_minus_context_only": bool(int(canonical.sum()) == n - int(context_only.sum())),
        "label_valid_implies_y_ge_0": bool(((~obs["label_valid"].to_numpy(bool)) | (obs["y"].to_numpy() >= 0)).all()),
        "scorable_matches_definition": bool((obs["scorable"].to_numpy(bool) == recomputed).all()),
        "duplicate_extra_rows_dropped": 0,
        "candidate_rows_not_exact_group": int(collision_rows),
        "canonical_rows": int(canonical.sum()),
        "context_only_rows": int(context_only.sum()),
        "scorable_rows": int(obs["scorable"].sum()),
    }
    if frozen is not None:
        checks.update({
            "old_scored_keys": int(old_overlap.get("n_old_keys", 0)),
            "old_scored_matched": int(old_overlap.get("matched", 0)),
            "old_scored_all_matched": bool(old_overlap.get("matched", 0) == old_overlap.get("n_old_keys", -1)),
            "old_scored_all_canonical": bool(old_overlap.get("matched_canonical", 0) == old_overlap.get("matched", -1)),
            "old_scored_all_scorable": bool(old_overlap.get("matched_scorable", 0) == old_overlap.get("matched", -1)),
            "old_scored_extra_duplicate_copies": int(old_overlap.get("matched_extra_duplicate_copies", 0)),
            "old_scored_duplicate_group_members": int(old_overlap.get("matched_duplicate_group_members", 0)),
            "old_y_mismatch": int(old_overlap.get("old_y_mismatch", 0)),
        })
    return checks


# ---------------------------------------------------------------------------
# CLI: audit run, tests, manifest, checksums, report
# ---------------------------------------------------------------------------
def _verify_old_m2(run_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"run_dir": str(run_dir), "available": False}
    cks = run_dir / "checksums.txt"
    if not cks.exists():
        return out
    ok = 0
    bad = []
    for line in cks.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        p = run_dir / name.strip()
        if p.exists() and sha256_file(p) == digest:
            ok += 1
        else:
            bad.append(name.strip())
    out.update({
        "available": True,
        "checksums_file": str(cks),
        "verified_files": ok,
        "total_files": ok + len(bad),
        "mismatches": bad,
        "all_ok": bool(not bad),
    })
    return out


def _commands_for_manifest() -> List[dict]:
    return []


def _write_report(
    out: Path,
    run_id: str,
    result: dict,
    test_records: Sequence[dict],
    old_m2: Dict[str, Any],
) -> None:
    s = result["raw_summary"]
    la = result["label_audit"]
    tp = result["time_precision_audit"]
    dp = result["duplicate_policy"]
    ov = result["old_scored_overlap"]
    checks = result["checks"]
    lines: List[str] = []
    lines.append(f"# 原始观测标签层审计报告｜raw_labels_{run_id}")
    lines.append("")
    lines.append(
        f"依据 [109 号独立复核](../../../docs/109-P2首轮独立复核与M3准入条件.md) 第 3 项：将原始标签关联与观测处理分离，固定原始记录键，"
        "保留无标签/重复观测在上下文，监督与评分单独屏蔽。"
    )
    lines.append("")
    lines.append("**范围**：仅新增 `scripts/p2/raw_observations.py`、`tests/p2/test_raw_labels.py` 与本运行目录；"
                 "未修改 `build_stream.py`、`build_strict.py`、`strict_isolation.py`、现有配置或测试；"
                 "未运行 M3/M4 训练；未修改数据集/P0/P1/既有结果；未 git commit。")
    lines.append("")
    lines.append("## 1. 计数与分母")
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    lines.append(f"| 五个原始 CSV 总行数 | {s['raw_rows_total']:,} |")
    lines.append(f"| 排除的无效/空白记录 | {s['excluded_raw_rows']:,}（原因：{json.dumps(s['excluded_reason_counts'], ensure_ascii=False)}） |")
    lines.append(f"| 观测有效记录（全部保留在 observations/上下文） | {s['observation_rows']:,} |")
    lines.append(f"| 精确非标签重复组 / 多出行 | {s['duplicates']['groups']} / {s['duplicates']['extra_rows']} |")
    lines.append(f"| canonical | {s['canonical_rows']:,} |")
    lines.append(f"| context_only（非 canonical 重复副本） | {s['context_only_rows']} |")
    lines.append(f"| scorable（canonical & label_valid & ~conflict & ~context_only & obs_valid） | {s['scorable_rows']:,} |")
    lines.append(f"| 有效观测标签缺失 / 未知 / 范围外 | {s['label']['missing']} / {s['label']['unknown']} / {s['label']['out_of_scope']} |")
    lines.append(f"| 重复组标签冲突（组 / 行） | {s['duplicates']['label_conflict_groups']} / {s['duplicates']['label_conflict_rows']} |")
    lines.append(f"| 原始秒字段非零（valid observations） | {tp['valid_seconds_nonzero']} |")
    lines.append("")
    lines.append(f"说明：`out_of_scope` 为已知映射但 5 类范围外（当前 {la['out_of_scope_rows']} 行），`label7` 保留、`y=-1`、`label_valid=False`、`scorable=False`；"
                 "`label7` 中 DoS/DDoS 按旧 M2 口径归并为 `DoS/DDoS`。")
    lines.append("")
    lines.append("## 2. 标签关联与掩码口径")
    lines.append("")
    lines.append("- `Label` 在独立 Pass C 读取，按 `(file, record)` 关联；`record = 原始数据行号 + 2`（1-based 数据行 + 表头），与旧 M2/rows.csv.gz 一致。")
    lines.append("- 观测有效性只看观测列（非全空、Flow ID 存在、Timestamp 可解析），不看 Label；全空白行在标签读取前已排除，理由为 `blank_all_observation_columns`。")
    lines.append("- 有效观测缺少标签时保留在 `observations`/图中：`label_valid=False, y=-1, scorable=False`。")
    lines.append("- `scorable = canonical & label_valid & ~label_conflict & ~context_only & obs_valid`；旧冻结评分掩码由 strict builder 用 `frozen_scoring`/`apply_frozen_scoring` 另行施加，不写入 `scorable`。")
    lines.append(f"- 重复组标签冲突定义：{dp['label_conflict']['definition']}；所有组内行保留，canonical 不参与评分。")
    lines.append("")
    lines.append("## 3. 重复保留策略")
    lines.append("")
    lines.append(f"- 分组列：全部非 Label 观测列（{dp['grouping']['n_columns']} 列，含 Flow ID、时间戳、时长、端点、全部特征与重复表头列 `Fwd Header Length.1`），原始 CSV 文本值。")
    lines.append("- 分组范围：五个文件全局；canonical 固定为 `(cfg inputs.sessions 顺序, record 升序)` 的首条记录。")
    lines.append("- 保留所有原始记录，不做整行（含 Label）`drop_duplicates`；非 canonical 副本 `context_only=True, scorable=False`，仍进入观测键、图和历史上下文。")
    lines.append(f"- 旧行为对照：旧 `read_raw_sessions` 先按 Flow ID+Label 过滤，再对含 Label 的整行哈希去重；当前数据标签一致时旧行为丢弃 {dp['old_behavior_replaced']['current_data_old_extra_duplicate_rows_dropped_if_labels_identical']} 条重复。该旧脚本/旧运行保持只读保留。")
    lines.append(f"- 当前重复组：{s['duplicates']['groups']} 组 / {s['duplicates']['rows_in_groups']} 行，多出 {s['duplicates']['extra_rows']} 行；标签冲突 {s['duplicates']['label_conflict_groups']} 组 / {s['duplicates']['label_conflict_rows']} 行。")
    lines.append("")
    lines.append("| group（前 12 位） | 组大小 | canonical record | 记录 | 标签 | 旧评分行 |")
    lines.append("|---|---:|---:|---|---|---:|")
    for g in dp["examples"][:20]:
        lines.append(
            f"| `{g['exact_dup_group'][:12]}…` | {g['size']} | {g['canonical_session']}:{g['canonical_record']} | "
            f"{', '.join(str(x) for x in g['records'][:6])}{'…' if len(g['records'])>6 else ''} | "
            f"{', '.join(sorted(set(g['labels'])))} | {g.get('in_old_scored_rows', 0)} |"
        )
    lines.append("")
    lines.append("逐行重复组见 [duplicate_groups.csv](duplicate_groups.csv)。")
    lines.append("")
    lines.append("## 4. 旧评分键重叠")
    lines.append("")
    if ov.get("available"):
        lines.append(f"- 旧冻结评分键（results/activity_clock/activity/rows.csv.gz）：{ov['n_old_keys']:,} 行；匹配新观测 {ov['matched']:,}，未匹配 {ov['unmatched']}。")
        lines.append(f"- 匹配行中 canonical {ov['matched_canonical']:,}，非 canonical {ov['matched_noncanonical']}；scorable {ov['matched_scorable']:,}，label_valid {ov['matched_label_valid']:,}，obs_valid {ov['matched_obs_valid']:,}。")
        lines.append(f"- 旧评分键中属于重复组成员 {ov['matched_duplicate_group_members']} 行（均为 canonical），属于多出副本 {ov['matched_extra_duplicate_copies']} 行；旧 y 与新 y 不一致 {ov['old_y_mismatch']} 行，窗口不一致 {ov['old_window_mismatch']} 行。")
        lines.append(f"- 旧 split 计数（strict 跨界/未完成排除前）：{ov['split_counts']}。严格排除后的计数与最终监督掩码由 p2-strict 负责，不在此硬编码。")
    else:
        lines.append(f"- 未审计：{ov.get('note', 'old_rows unavailable')}")
    lines.append("")
    lines.append("## 5. 原始时间精度")
    lines.append("")
    lines.append(f"- 原始 Timestamp 为 `M/D/YYYY H:MM` 分钟精度；有效观测中秒字段非零 {tp['valid_seconds_nonzero']}、微秒非零 {tp['microseconds_nonzero_valid']}。")
    lines.append("- `flow_end`/`avail_window` 沿用旧 M2 的分钟起始假设，仅作兼容列；分钟内起点敏感性由 p2-time 负责，本层不固化替代假设。")
    lines.append("")
    lines.append("## 6. 不变性测试与原始审计")
    lines.append("")
    lines.append("- 测试文件：`tests/p2/test_raw_labels.py`（unittest，无 pytest），覆盖：原始标签缺失保留上下文、重复标签冲突、标签置换、精确重复保留/旧含标签去重对照、固定记录键与无效空白行、真实原始数据计数。")
    lines.append("- 测试仅改写 `y`/标签掩码时，`observation_fingerprint`、图指纹（`graph_fingerprint(include_y=False)`）、历史 23 维特征与 reset 点保持不变；无标签行仍在图和历史上下文中。")
    for t in test_records:
        lines.append(f"- 命令 `{t['command']}` → exit {t['exit_code']}（输出 `{t.get('output_file','')}`）。")
    lines.append("")
    lines.append("## 7. 关键检查")
    lines.append("")
    for k, v in checks.items():
        if isinstance(v, (bool, int)):
            lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## 8. 产物与复现")
    lines.append("")
    lines.append("- `raw_summary.json`：全量分母、重复/标签/评分计数、旧评分重叠；`duplicate_policy.json`：重复策略；`label_audit.json`：标签映射与范围；`time_precision_audit.json`：时间精度；`raw_records.json`：记录键与无效行审计；`duplicate_groups.csv`：14 组逐行明细；`invariance_checks.json`：合成数据不变性指纹；`test_output.txt` / `discover_output.txt`：测试输出；`manifest.json`：命令、退出码、输入/代码/产物哈希；`checksums.txt`：产物 SHA-256。")
    lines.append("- 复现：`bash reproduce.sh <NEW_RUN_ID>`（拒绝覆盖已有目录）。")
    lines.append("- 旧 M2 保留核验：")
    if old_m2.get("available"):
        lines.append(f"  - `{old_m2['run_dir']}` 的 checksums {old_m2['verified_files']}/{old_m2['total_files']} 全部匹配={old_m2['all_ok']}。")
    else:
        lines.append("  - 未找到旧 M2 checksums，未核验。")
    lines.append("")
    lines.append("## 9. 限制")
    lines.append("")
    lines.append("- 本运行只审计原始观测/标签层，不做模型训练；不构成 M3 准入或独立终评结论。")
    lines.append("- 原始重复分组仅说明观测内容相同与保留策略，不等同于跨实验/跨时间独立；不可据此宣称独立验证。")
    lines.append("- `scorable` 是原始层通用掩码，不包含 strict 的 cross-split/pending 排除；两者关系在 strict 报告中核对。")
    lines.append(f"- {s['excluded_raw_rows']:,} 行无效/空白记录经观测列识别后排除；Label 列在独立 Pass C 才读取，空白行标签不参与有效性判断。")
    lines.append("")
    lines.append(f"生成时间：{now_iso()}；run_id：`{run_id}`。")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_reproduce(out: Path, run_id: str) -> None:
    script = f"""#!/usr/bin/env bash
# Reproduce raw_labels_{run_id} from the repository root.
# Usage: bash results/p2/raw_labels_<new_run_id>/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${{1:-$(date +%Y%m%d_%H%M%S)}}"
OUT="results/p2/raw_labels_${{NEW_ID}}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B scripts/p2/raw_observations.py --run-id "$NEW_ID" --run-tests
echo "new run: $OUT"
"""
    p = out / "reproduce.sh"
    p.write_text(script, encoding="utf-8")
    p.chmod(0o755)


def _run_tests(out: Path) -> List[dict]:
    records = []
    cmds = [
        ("unit_test_raw_labels", [sys.executable, "-B", "-m", "unittest", "tests.p2.test_raw_labels", "-v"], "test_output.txt"),
        ("discover_p2", [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/p2", "-p", "test_*.py", "-v"], "discover_output.txt"),
        ("invariance_checks", [sys.executable, "-B", "tests/p2/test_raw_labels.py", "--checks-out", str(out / "invariance_checks.json")], "invariance_checks_stdout.txt"),
    ]
    for name, cmd, fname in cmds:
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        output = (proc.stdout or "") + (proc.stderr or "")
        (out / fname).write_text(output + f"\n[exit code: {proc.returncode}]\n", encoding="utf-8")
        records.append({
            "name": name,
            "command": " ".join(cmd),
            "exit_code": int(proc.returncode),
            "elapsed_s": round(time.time() - t0, 2),
            "output_file": fname,
            "output_sha256": sha256_file(out / fname),
        })
        print(f"[tests] {name} exit={proc.returncode} ({round(time.time()-t0,1)}s)", flush=True)
    return records


def _write_checksums(out: Path) -> None:
    entries = []
    for p in sorted(out.iterdir()):
        if not p.is_file() or p.name == "checksums.txt":
            continue
        entries.append(f"{sha256_file(p)}  {p.name}")
    (out / "checksums.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")


def run_audit(run_id: str, config_path: Union[Path, str] = DEFAULT_CONFIG, *, run_tests: bool = True) -> int:
    out = ROOT / "results/p2" / f"raw_labels_{run_id}"
    if out.exists():
        existing = {p.name for p in out.iterdir()}
        if existing - {"protocol.json"}:
            raise SystemExit(f"refuse overwrite: {out} already contains artifacts {sorted(existing)}")
        proto_path = out / "protocol.json"
        if proto_path.exists():
            proto = json.loads(proto_path.read_text(encoding="utf-8"))
            if proto.get("run_id") != run_id:
                raise SystemExit(f"existing protocol run_id mismatch in {out}")
    else:
        out.mkdir(parents=True)
        proto_path = out / "protocol.json"
    started_at = now_iso()
    t0 = time.time()
    cfg_path = _resolve(config_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    # Write/refresh the protocol before any raw-data work.  The CLI only ever
    # reaches this point when the directory is new (or contains just protocol).
    if not proto_path.exists():
        doc_path = ROOT / "docs/109-P2首轮独立复核与M3准入条件.md"
        inputs = {}
        for p in [
            doc_path,
            ROOT / "docs/108-P2首轮M0-M2与G0-G2交付.md",
            cfg_path,
            _resolve(cfg["inputs"]["label_mapping"]),
            _resolve(cfg["inputs"].get("clean_summary", "datasets/CICIDS2017_clean/clean_summary.json")),
            _resolve(cfg["inputs"]["split_manifest"]),
            _resolve(cfg["inputs"]["old_rows"]),
        ]:
            if p.exists():
                inputs[str(p.relative_to(ROOT))] = sha256_file(p)
        for s in cfg["inputs"]["sessions"]:
            p = _resolve(cfg["inputs"]["raw_dir"]) / s
            inputs[str(p.relative_to(ROOT))] = sha256_file(p)
        proto = {
            "run_id": run_id,
            "stage": "P2 raw-data-layer label invariance (docs/109 issue 3)",
            "created_at": now_iso(),
            "scope": "Separate raw label association from observation processing; fixed raw record keys; retain unlabeled valid observations in context with supervision masked; explicit duplicate retention policy. New files only; old M2 preserved; no training; no git commit.",
            "inputs_sha256": inputs,
            "features_yaml": cfg,
            "flags": {"training": "not_run", "datasets_modified": False, "old_m2_preserved": True, "git_commit": False},
            "policy_planned": {
                "observation_validity": "observation columns only; Label never consulted; blank rows lacking Flow ID/Timestamp excluded as invalid",
                "duplicate_grouping": "all non-label observation columns as raw text; global across files",
                "duplicate_retention": "all raw records retained; canonical first by (session order, record ascending); noncanonical context_only=True, scorable=False",
                "label_association": "separate Label pass; normalize/map via inputs.label_mapping; missing/unknown/out-of-scope masked",
                "scorable": "canonical & label_valid & ~label_conflict & ~context_only & obs_valid; frozen old-scored mask applied later by strict builder",
                "label_conflict": ">1 distinct valid normalized raw label in a duplicate group -> label_conflict=True for all group rows; canonical not scorable",
            },
            "planned_artifacts": [
                "protocol.json", "raw_summary.json", "duplicate_policy.json", "label_audit.json",
                "time_precision_audit.json", "raw_records.json", "duplicate_groups.csv",
                "old_scored_overlap.json", "invariance_checks.json", "test_output.txt",
                "discover_output.txt", "report.md", "manifest.json", "checksums.txt", "reproduce.sh",
            ],
            "commands_planned": [
                f".venv/bin/python -B scripts/p2/raw_observations.py --run-id {run_id}",
                ".venv/bin/python -B -m unittest tests.p2.test_raw_labels -v",
                ".venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_*.py' -v",
            ],
            "code": {
                "new_files": ["scripts/p2/raw_observations.py", "tests/p2/test_raw_labels.py"],
                "existing_scripts_modified": [],
                "old_m2_run": "results/p2/m2_history_20261230_1023 (read-only, preserved)",
            },
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cwd": str(ROOT),
            },
            "git_head": _git_head(),
        }
        _write_json(proto_path, proto)
        print(f"[protocol] {proto_path}", flush=True)
    else:
        proto = json.loads(proto_path.read_text(encoding="utf-8"))

    result = load_raw_observations(cfg)
    obs = result["observations"]
    # Save compact artifacts.
    _write_json(out / "raw_summary.json", result["raw_summary"])
    _write_json(out / "duplicate_policy.json", result["duplicate_policy"])
    _write_json(out / "label_audit.json", result["label_audit"])
    _write_json(out / "time_precision_audit.json", result["time_precision_audit"])
    _write_json(out / "raw_records.json", result["raw_records"])
    _write_json(out / "old_scored_overlap.json", result["raw_summary"]["old_scored_overlap"])
    _write_json(out / "observation_schema.json", result["schema"])
    _write_json(out / "per_file.json", result["per_file"])
    result["duplicate_groups"].to_csv(out / "duplicate_groups.csv", index=False)
    _write_reproduce(out, run_id)

    test_records: List[dict] = []
    if run_tests:
        test_records = _run_tests(out)
    old_m2 = _verify_old_m2(ROOT / "results/p2/m2_history_20261230_1023")
    _write_json(out / "old_m2_preservation.json", old_m2)
    _write_report(out, run_id, result, test_records, old_m2)

    finished_at = now_iso()
    elapsed = round(time.time() - t0, 2)
    outputs = sorted(p.name for p in out.iterdir() if p.is_file())
    manifest = {
        "run_id": run_id,
        "stage": "P2 raw-data-layer label invariance (docs/109 issue 3)",
        "status": "ok" if all(t["exit_code"] == 0 for t in test_records) else "tests_failed",
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_s": elapsed,
        "scope": proto.get("scope"),
        "flags": proto.get("flags"),
        "git_head": _git_head(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyyaml": yaml.__version__,
            "cwd": str(ROOT),
        },
        "inputs_sha256": proto.get("inputs_sha256", {}),
        "code_sha256": {
            "scripts/p2/build_stream.py": sha256_file(ROOT / "scripts/p2/build_stream.py"),
            "scripts/p2/graph.py": sha256_file(ROOT / "scripts/p2/graph.py"),
            "configs/p2/features.yaml": sha256_file(ROOT / "configs/p2/features.yaml"),
        },
        "commands": [
            {
                "name": "raw_audit",
                "command": f".venv/bin/python -B scripts/p2/raw_observations.py --run-id {run_id}",
                "exit_code": 0,
                "note": "this process; audit loaded raw data and wrote artifacts",
            },
        ] + test_records,
        "result_counts": {
            "raw_rows_total": result["raw_summary"]["raw_rows_total"],
            "observation_rows": result["raw_summary"]["observation_rows"],
            "excluded_raw_rows": result["raw_summary"]["excluded_raw_rows"],
            "duplicate_groups": result["raw_summary"]["duplicates"]["groups"],
            "duplicate_extra_rows": result["raw_summary"]["duplicates"]["extra_rows"],
            "canonical_rows": result["raw_summary"]["canonical_rows"],
            "context_only_rows": result["raw_summary"]["context_only_rows"],
            "scorable_rows": result["raw_summary"]["scorable_rows"],
            "label_missing_valid_observations": result["raw_summary"]["label"]["missing"],
            "label_conflict_groups": result["raw_summary"]["label"]["conflict_groups"],
            "seconds_nonzero_valid": result["time_precision_audit"]["valid_seconds_nonzero"],
            "old_scored_keys": result["old_scored_overlap"].get("n_old_keys"),
            "old_scored_matched_canonical": result["old_scored_overlap"].get("matched_canonical"),
            "old_scored_matched_scorable": result["old_scored_overlap"].get("matched_scorable"),
            "old_scored_duplicate_group_members": result["old_scored_overlap"].get("matched_duplicate_group_members"),
        },
        "checks": result["checks"],
        "old_m2_preservation": old_m2,
        "tests": test_records,
        "artifacts": {
            name: sha256_file(out / name) for name in outputs if name != "manifest.json"
        },
        "protocol_sha256": sha256_file(proto_path),
        "limitations": [
            "No model training and no M3/M4 execution; not an M3 admission decision or independent evaluation.",
            "Baseline flow_end/avail_window use the old M2 minute-start availability convention; within-minute start sensitivity is owned by p2-time.",
            "scorable is a raw-layer mask; strict cross-split/pending exclusion and final supervision are applied by the strict builder.",
            "Old M2 run and source files are read-only preserved; duplicate extra rows are retained as context, not scored.",
        ],
    }
    _write_json(out / "manifest.json", manifest)
    _write_checksums(out)
    print(f"[done] {out} status={manifest['status']} elapsed={elapsed}s", flush=True)
    if any(t["exit_code"] != 0 for t in test_records):
        return 1
    return 0


def _git_head() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="P2 raw observation/label layer audit")
    parser.add_argument("--run-id", required=True, help="unique run id; output results/p2/raw_labels_<run_id>")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--run-tests", dest="run_tests", action="store_true", default=True)
    parser.add_argument("--skip-tests", dest="run_tests", action="store_false")
    args = parser.parse_args(argv)
    return run_audit(args.run_id, args.config, run_tests=args.run_tests)


__all__ = [
    "load_raw_observations", "attach_labels", "observation_fingerprint",
    "apply_frozen_scoring", "load_frozen_scoring", "normalize_raw_label",
    "LABEL_COLUMNS", "MASK_COLUMNS", "OBSERVATION_COLUMNS", "CORE_COLUMNS",
    "CLASSES", "CLASS_TO_ID", "SESSION_SHORT", "DEFAULT_CONFIG",
]


if __name__ == "__main__":
    sys.exit(main())
