#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 strict online isolation + refit (docs/109 issue 1).

This module is the reusable strict layer on top of raw_observations.py and the
single shared FeatureStream in build_stream.py.  It never trains a model.

Core rules
----------
* Full-grid session clocks and frozen split epochs from split_manifest.csv.
* Every observation gets an availability window from compute_availability
  semantics (minute_start baseline; optional minute_mid / minute_end offsets
  shift only flow_end / avail_window, never the recorded flow_start_window).
* Before any history update, graph/degree construction, imputation,
  standardization, training or scoring, every *cross-split-online* and
  *pending-online/unavailable* observation is excluded (strict_keep=False).
  The exclusion applies to context-only rows too.
* The label-free FeatureStream (build_stream.run_stream, mode="online") runs
  only on strictly kept observations; labels are never passed to it.
* Scoring = frozen old scoring keys AND canonical AND label_valid AND
  NOT label_conflict AND NOT context_only AND obs_valid AND strict_keep.
* All training statistics (temporal 23, flow76, host, service) are refit on
  strict training rows only; old fit_stats/preprocess_stats are read only as
  before-reference for diff reporting.
* Per-fold refit: a session/window->fold table is treated as isolated epochs;
  cross-fold and pending flows are excluded before stream/graph/fit and each
  held-out fold's statistics are recomputed from its train partition only.

Public API for p2-time / tests (read-only import):
  apply_time_assumption(obs, time_assumption) -> obs with flow_end/avail_window
  analyze_strict(cfg, time_assumption=..., raw=..., ...) -> result dict
  extract_feature_payload(result) / history_change_summary(base, var, ...)
  run_fold_refit(cfg, fold_table, ...) -> per-fold fit stats/ranges/supports
CLI:
  .venv/bin/python -B scripts/p2/strict_isolation.py \
      --config configs/p2/features_strict.yaml \
      --time-assumption minute_start \
      --out-dir results/p2/<your_dir> [--write-features] [--fold-spec grouped_2fold]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import (  # noqa: E402
    CLASSES,
    CLASS_TO_ID,
    LOG1P_INDICES,
    TCOLS,
    SESSION_SHORT,
    compute_availability,
    fit_temporal_stats,
    load_config as _load_build_stream_config,
    replay_windows,
    run_stream,
    series_to_minute,
    sha256_file,
)
from scripts.p2.graph import build_window_graph, graph_fingerprint  # noqa: E402

FEATURE_VERSION = "p2_history_fullgrid_strict_v1"
TIME_ASSUMPTIONS_US = {
    "minute_start": 0,
    "minute_mid": 30_000_000,
    "minute_end": 59_999_999,
}
EXCLUSION_REASONS = [
    "invalid_observation",
    "pending_online",
    "unavailable_no_availability_split",
    "cross_split_online",
]
SPLITS = ("train", "val", "test")
DEFAULT_CONFIG = ROOT / "configs/p2/features_strict.yaml"
# Representative raw labels used by the label-permutation test.  They map back
# through datasets/CICIDS2017_clean/label_mapping.csv to the 5 target classes.
_RAW_LABEL_FOR_CLASS = {
    "Normal": "BENIGN",
    "Scan": "PortScan",
    "DoS/DDoS": "DDoS",
    "BruteForce": "FTP-Patator",
    "WebAttack": "Web Attack - XSS",
}
_LABEL7_FOR_CLASS = {
    "Normal": "Normal",
    "Scan": "Scan",
    "DoS/DDoS": "DDoS",
    "BruteForce": "BruteForce",
    "WebAttack": "WebAttack",
}
M1_FOLD_FILE_TO_SHORT = {
    "Tuesday": "Tue",
    "Wednesday": "Wed",
    "Thursday-Morning-WebAttacks": "ThuAM",
    "Friday-Afternoon-PortScan": "FriPortScan",
    "Friday-Afternoon-DDos": "FriDDoS",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj: Any) -> None:
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        if isinstance(o, (set,)):
            return sorted(o)
        raise TypeError(f"not JSON serializable: {type(o)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default) + "\n")


def session_short_map(cfg: dict) -> Dict[str, str]:
    return dict(cfg.get("inputs", {}).get("session_short") or SESSION_SHORT)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str((a.shape, a.dtype)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def sha256_keys(keys: Iterable[Tuple[Any, Any]]) -> str:
    """Order-independent hash of (session, record) keys."""
    rows = sorted((str(s), int(r)) for s, r in keys)
    return sha256_text("\n".join(f"{s}|{r}" for s, r in rows))


def _rel_diff(old: np.ndarray, new: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    old = np.asarray(old, dtype=np.float64)
    new = np.asarray(new, dtype=np.float64)
    absd = np.abs(new - old)
    safe = np.abs(old) > eps
    rel = np.full(old.shape, np.nan, dtype=np.float64)
    rel[safe] = absd[safe] / np.abs(old[safe])
    return absd, rel


def _max_abs_rel(old, new, eps: float = 1e-6) -> dict:
    old = np.asarray(old, dtype=np.float64).ravel()
    new = np.asarray(new, dtype=np.float64).ravel()
    absd, rel = _rel_diff(old, new, eps=eps)
    safe = np.isfinite(rel)
    return {
        "max_abs": float(np.nanmax(absd)) if absd.size else 0.0,
        "mean_abs": float(np.nanmean(absd)) if absd.size else 0.0,
        "max_rel_safe": float(np.nanmax(rel[safe])) if safe.any() else None,
        "rel_safe_eps": eps,
        "n_columns": int(old.size),
        "n_rel_safe": int(safe.sum()),
    }


def _as_timestamp(w: Any) -> pd.Timestamp:
    return pd.Timestamp(w)


def _parse_list(value: Any) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    try:
        parsed = ast.literal_eval(str(value))
        return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    except Exception:
        return [s.strip() for s in str(value).strip("[]").split(",") if s.strip()]


# ---------------------------------------------------------------------------
# Time assumption + availability
# ---------------------------------------------------------------------------
def apply_time_assumption(obs: pd.DataFrame, time_assumption: str = "minute_start",
                          *, time_offset_us: Optional[int] = None) -> pd.DataFrame:
    """Return a copy with flow_end / avail_window computed under a start assumption.

    offset is added to the recorded flow_start *before* adding the duration.
    flow_start_window always stays the recorded minute (docs/109 issue 2).
    """
    if time_offset_us is None:
        if time_assumption not in TIME_ASSUMPTIONS_US:
            raise ValueError(f"unknown time_assumption {time_assumption!r}")
        time_offset_us = TIME_ASSUMPTIONS_US[time_assumption]
    flow_start = pd.to_datetime(obs["flow_start"]).astype("datetime64[ns]")
    if int(time_offset_us) != 0:
        eff = flow_start + pd.Timedelta(microseconds=int(time_offset_us))
    else:
        eff = flow_start
    dur = pd.to_numeric(obs["duration_us"], errors="coerce")
    flow_end, avail, valid_dur = compute_availability(eff, dur.clip(lower=0))
    out = obs.copy()
    out["flow_start_effective"] = eff
    out["flow_end"] = flow_end.to_numpy()
    out["avail_window"] = avail.to_numpy()
    # recorded start minute must not move (offset < 60s)
    if "flow_start_window" in out.columns:
        floor_eff = eff.dt.floor("min")
        mismatch = int((floor_eff.to_numpy() != pd.to_datetime(out["flow_start_window"]).to_numpy()).sum())
        if mismatch:
            raise ValueError(f"time assumption moved flow_start_window for {mismatch} rows")
    return out


def baseline_availability_check(obs: pd.DataFrame) -> dict:
    """Recompute minute_start availability from raw observations and compare to
    the columns provided by raw_observations (flow_end / avail_window)."""
    rec = apply_time_assumption(obs, "minute_start")
    out = {"checked": False}
    if "avail_window" in obs.columns:
        a = pd.to_datetime(obs["avail_window"])
        b = pd.to_datetime(rec["avail_window"])
        out["avail_mismatch"] = int((a.to_numpy() != b.to_numpy()).sum())
        out["checked"] = True
    if "flow_end" in obs.columns:
        a = pd.to_datetime(obs["flow_end"])
        b = pd.to_datetime(rec["flow_end"])
        out["flow_end_mismatch"] = int((a.to_numpy() != b.to_numpy()).sum())
        out["checked"] = True
    out["passed"] = bool(out.get("avail_mismatch", 0) == 0 and out.get("flow_end_mismatch", 0) == 0)
    return out


# ---------------------------------------------------------------------------
# Grid / frozen scoring / epoch assignment
# ---------------------------------------------------------------------------
def build_strict_grid(obs: pd.DataFrame, manifest: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Full 1-minute grid per capture session + frozen split epochs.

    Unscored windows take the split of the next scored window (pre-roll), or the
    last scored split if none follows -- identical to M2 build_grid_and_epochs.
    Labels are not used.
    """
    smap = session_short_map(cfg)
    manifest = manifest.copy()
    manifest["window_1min"] = pd.to_datetime(manifest["window_1min"])
    frames = []
    for sess in cfg["inputs"]["sessions"]:
        short = smap[sess]
        f = obs[obs["session"] == short]
        if f.empty:
            raise ValueError(f"no observations for session {sess}")
        gmin = pd.Timestamp(f["flow_start_window"].min())
        gmax = pd.Timestamp(f["flow_start_window"].max())
        grid = pd.date_range(gmin, gmax, freq="1min")
        scored = manifest[manifest["file"] == sess].sort_values("window_1min").reset_index(drop=True)
        if scored.empty:
            raise ValueError(f"no scored windows for session {sess}")
        if not set(scored["window_1min"]).issubset(set(grid)):
            raise ValueError(f"scored windows outside grid for {sess}")
        gdf = pd.DataFrame({"window_start": grid})
        gdf["session"] = short
        gdf["file"] = sess
        sc = scored[["window_1min", "split"]].rename(columns={"window_1min": "window_start"})
        gdf = pd.merge_asof(gdf, sc, on="window_start", direction="forward")
        last_split = str(scored["split"].iloc[-1])
        gdf["split"] = gdf["split"].fillna(last_split).astype(str)
        gdf["scored"] = gdf["window_start"].isin(set(scored["window_1min"]))
        val = gdf[gdf["scored"]].merge(
            sc.rename(columns={"split": "split_exp"}), on="window_start", how="left")
        if not (val["split"] == val["split_exp"]).all():
            raise ValueError(f"split epoch mismatch for scored windows in {sess}")
        frames.append(gdf)
    grid_df = pd.concat(frames, ignore_index=True)
    grid_df["epoch"] = grid_df["split"].astype(str)
    return grid_df


def grid_with_epochs(grid_df: pd.DataFrame, fold_table: pd.DataFrame) -> pd.DataFrame:
    """Replace grid epochs with a fold assignment (session, window_start -> fold)."""
    ft = fold_table[["session", "window_start", "fold"]].copy()
    ft["window_start"] = pd.to_datetime(ft["window_start"])
    if ft.duplicated(["session", "window_start"]).any():
        raise ValueError("duplicate (session, window_start) in fold table")
    g = grid_df.drop(columns=[c for c in ("fold",) if c in grid_df.columns]).merge(
        ft.rename(columns={"fold": "fold"}), on=["session", "window_start"], how="left", validate="one_to_one")
    if g["fold"].isna().any():
        missing = g.loc[g["fold"].isna(), ["session", "window_start"]].head(3).to_dict("records")
        raise ValueError(f"fold table does not cover all grid windows: {missing}")
    g["epoch"] = g["fold"].astype(str)
    return g


def load_frozen_scoring(cfg: dict) -> pd.DataFrame:
    """Frozen old scored keys (704,738 rows) from rows.csv.gz, matched by (file, record)."""
    rows = pd.read_csv(ROOT / cfg["inputs"]["old_rows"],
                       usecols=["file", "record", "window_1min", "split", "y"])
    smap = session_short_map(cfg)
    rows["session"] = rows["file"].map(smap)
    rows["record"] = rows["record"].astype(np.int64)
    rows["window_1min"] = pd.to_datetime(rows["window_1min"])
    if rows.duplicated(["file", "record"]).any():
        raise ValueError("duplicate (file, record) in frozen old rows")
    return rows


def mark_scored(obs_flags: pd.DataFrame, frozen: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Attach frozen scoring keys and compute scored = frozen & masks & strict_keep."""
    obs = obs_flags.reset_index(drop=True).drop(
        columns=["frozen_scored", "frozen_window_1min", "frozen_split", "frozen_y_old"], errors="ignore")
    f = frozen[["file", "record", "window_1min", "split", "y"]].rename(columns={
        "window_1min": "frozen_window_1min", "split": "frozen_split", "y": "frozen_y_old"})
    f["frozen_scored"] = True
    m = obs[["file", "record"]].merge(f, on=["file", "record"], how="left", validate="one_to_one")
    if len(m) != len(obs):
        raise ValueError("frozen scoring merge changed row count")
    for c in m.columns:
        if c not in ("file", "record"):
            obs[c] = m[c].to_numpy()
    obs["frozen_scored"] = obs["frozen_scored"].fillna(False).astype(bool)
    matched = obs["frozen_scored"].to_numpy()
    report: Dict[str, Any] = {
        "frozen_rows": int(len(frozen)),
        "matched_rows": int(matched.sum()),
        "unmatched_frozen": int(len(frozen) - matched.sum()),
        "extra_matched": int(matched.sum() - len(frozen)),
    }
    if matched.any():
        sub = obs.loc[matched]
        report["window_mismatch"] = int((sub["frozen_window_1min"].to_numpy() != sub["flow_start_window"].to_numpy()).sum())
        report["split_mismatch"] = int((sub["frozen_split"].astype(str).to_numpy() != sub["split_start"].astype(str).to_numpy()).sum())
        report["y_mismatch"] = int((sub["frozen_y_old"].to_numpy() != sub["y"].to_numpy()).sum())
    else:
        report.update({"window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0})
    masks = {
        "canonical": obs["canonical"].astype(bool).to_numpy(),
        "label_valid": obs["label_valid"].astype(bool).to_numpy(),
        "no_conflict": (~obs["label_conflict"].astype(bool)).to_numpy(),
        "context_only": obs["context_only"].astype(bool).to_numpy(),
        "obs_valid": obs["obs_valid"].astype(bool).to_numpy(),
        "strict_keep": obs["strict_keep"].astype(bool).to_numpy(),
    }
    report["frozen_by_mask"] = {k: int((matched & v).sum()) for k, v in masks.items()}
    report["frozen_not_scorable_mask"] = int((matched & ~(
        masks["canonical"] & masks["label_valid"] & masks["no_conflict"]
        & ~masks["context_only"] & masks["obs_valid"])).sum())
    scored = (matched & masks["canonical"] & masks["label_valid"] & masks["no_conflict"]
              & ~masks["context_only"] & masks["obs_valid"] & masks["strict_keep"])
    obs["scored"] = scored
    report["scored_rows"] = int(scored.sum())
    report["scored_before_keep"] = int((matched & masks["canonical"] & masks["label_valid"]
                                        & masks["no_conflict"] & ~masks["context_only"]
                                        & masks["obs_valid"]).sum())
    report["scored_excluded"] = int(report["scored_before_keep"] - report["scored_rows"])
    return obs, report


def assign_epochs(obs: pd.DataFrame, grid_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attach epoch start/availability, pending/cross flags, exclusion reason and strict_keep.

    Epoch = grid_df['epoch'] (frozen split or fold assignment).  The exclusion
    decision depends only on timing/metadata, never on labels or feature values.
    """
    obs = obs.reset_index(drop=True)
    n = len(obs)
    epoch_start = np.full(n, None, dtype=object)
    epoch_avail = np.full(n, None, dtype=object)
    pending = np.zeros(n, dtype=bool)
    avail_in_grid = np.zeros(n, dtype=bool)
    obs_sess = obs["session"].astype(str).to_numpy()
    for sess in grid_df["session"].unique():
        m = np.where(obs_sess == str(sess))[0]
        if len(m) == 0:
            continue
        g = grid_df[grid_df["session"] == sess].sort_values("window_start")
        gmin = pd.Timestamp(g["window_start"].iloc[0])
        gmax = pd.Timestamp(g["window_start"].iloc[-1])
        minute_to_epoch = dict(zip(
            series_to_minute(g["window_start"]).tolist(), g["epoch"].astype(str).tolist()))
        start_ts = pd.to_datetime(obs["flow_start_window"].iloc[m])
        avail_ts = pd.to_datetime(obs["avail_window"].iloc[m])
        start_nat = start_ts.isna().to_numpy()
        avail_nat = avail_ts.isna().to_numpy()
        s_min = series_to_minute(start_ts.fillna(gmin))
        a_min = series_to_minute(avail_ts.fillna(gmin))
        s_ep = pd.Series(s_min).map(minute_to_epoch).to_numpy(dtype=object)
        a_ep = pd.Series(a_min).map(minute_to_epoch).to_numpy(dtype=object)
        s_ep[start_nat] = None
        a_ep[avail_nat] = None
        epoch_start[m] = s_ep
        epoch_avail[m] = a_ep
        avail_in_grid[m] = pd.notna(a_ep)
        pending[m] = (~avail_nat) & (a_min > series_to_minute(pd.Series([gmax]))[0])
    obs_valid = obs["obs_valid"].astype(bool).to_numpy()
    start_ok = pd.notna(epoch_start)
    avail_ok = pd.notna(epoch_avail)
    cross = avail_ok & start_ok & (epoch_start != epoch_avail)
    reason = np.full(n, "kept", dtype=object)
    reason[~obs_valid | ~start_ok] = "invalid_observation"
    valid_mask = (reason == "kept")
    reason[valid_mask & pending] = "pending_online"
    reason[(reason == "kept") & ~avail_in_grid] = "unavailable_no_availability_split"
    reason[(reason == "kept") & cross] = "cross_split_online"
    out = obs.copy()
    out["split_start"] = epoch_start
    out["split_avail"] = epoch_avail
    out["pending_online"] = pending
    out["avail_in_grid"] = avail_in_grid
    out["cross_split_online"] = cross
    out["exclusion_reason"] = reason
    out["strict_keep"] = reason == "kept"
    return out


# ---------------------------------------------------------------------------
# Strict stream
# ---------------------------------------------------------------------------
def _stream_codes(obs: pd.DataFrame) -> Dict[str, np.ndarray]:
    return {
        "src": pd.Categorical(obs["src"]).codes.astype(np.int32),
        "dst": pd.Categorical(obs["dst"]).codes.astype(np.int32),
        "service": pd.Categorical(obs["service"]).codes.astype(np.int32),
    }


def stream_strict(obs_flags: pd.DataFrame, grid_df: pd.DataFrame, cfg: dict,
                  *, align_session: Optional[str] = None) -> dict:
    """Run the label-free FeatureStream (online mode) only on strictly kept rows."""
    obs = obs_flags.reset_index(drop=True)
    kept = obs[obs["strict_keep"]].copy()
    codes = _stream_codes(obs)
    kept_row_ids = kept["row_id"].to_numpy(dtype=np.int64)
    features = np.full((len(obs), len(TCOLS)), np.nan, dtype=np.float32)
    metas = []
    input_cols = None
    timeout = int(cfg["reset"]["on_gap_gt_min"])
    smap = session_short_map(cfg)
    for sess in cfg["inputs"]["sessions"]:
        short = smap[sess]
        g = grid_df[grid_df["session"] == short].sort_values("window_start")
        grid = g["window_start"].tolist()
        split_map = dict(zip(g["window_start"], g["epoch"].astype(str)))
        sub = kept[kept["session"] == short]
        flows_stream = pd.DataFrame({
            "row_id": sub["row_id"].to_numpy(dtype=np.int64),
            "flow_start_window": sub["flow_start_window"].to_numpy(),
            "avail_window": sub["avail_window"].to_numpy(),
            "src": codes["src"][sub["row_id"].to_numpy(dtype=np.int64)],
            "dst": codes["dst"][sub["row_id"].to_numpy(dtype=np.int64)],
            "service": codes["service"][sub["row_id"].to_numpy(dtype=np.int64)],
        })
        if input_cols is None:
            input_cols = list(flows_stream.columns)
        fv, meta = run_stream(flows_stream, grid, session=short, mode="online",
                              split_by_window=split_map, dominant_by_window=None,
                              timeout_min=timeout, row_id_col="row_id")
        if len(sub):
            features[sub["row_id"].to_numpy(dtype=np.int64)] = fv
        meta["session"] = short
        metas.append(meta)
    meta_df = pd.concat(metas, ignore_index=True)
    if len(kept_row_ids) and not np.isfinite(features[kept_row_ids]).all():
        bad = kept_row_ids[~np.isfinite(features[kept_row_ids]).all(axis=1)]
        raise RuntimeError(f"strict kept rows with non-finite history features: {bad[:5]}")
    alignment = None
    if align_session is not None:
        alignment = _alignment_check(obs, grid_df, cfg, codes, align_session)
    return {
        "features": features,
        "meta": meta_df,
        "kept_row_ids": kept_row_ids,
        "n_kept": int(len(kept_row_ids)),
        "input_columns": input_cols,
        "input_has_label_column": bool(any(c in (input_cols or []) for c in ("y", "label7", "raw_label", "dominant"))),
        "alignment": alignment,
    }


def _alignment_check(obs: pd.DataFrame, grid_df: pd.DataFrame, cfg: dict, codes: dict,
                     short: str) -> dict:
    """Batch run_stream vs streaming replay_windows on the strict kept rows of one session."""
    kept = obs[obs["strict_keep"] & (obs["session"] == short)]
    g = grid_df[grid_df["session"] == short].sort_values("window_start")
    grid = g["window_start"].tolist()
    split_map = dict(zip(g["window_start"], g["epoch"].astype(str)))
    rows = kept["row_id"].to_numpy(dtype=np.int64)
    flows_stream = pd.DataFrame({
        "row_id": rows, "flow_start_window": kept["flow_start_window"].to_numpy(),
        "avail_window": kept["avail_window"].to_numpy(),
        "src": codes["src"][rows], "dst": codes["dst"][rows], "service": codes["service"][rows],
    })
    f_batch, _ = run_stream(flows_stream, grid, session=short, mode="online",
                            split_by_window=split_map, timeout_min=int(cfg["reset"]["on_gap_gt_min"]))
    f_replay, _ = replay_windows(flows_stream, grid, session=short, mode="online",
                                 split_by_window=split_map, timeout_min=int(cfg["reset"]["on_gap_gt_min"]))
    a = np.asarray(f_batch, dtype=np.float64)
    b = np.asarray(f_replay, dtype=np.float64)
    int_idx = [i for i, c in enumerate(TCOLS) if not c.endswith("gap_cv")]
    int_mismatch = int((np.nan_to_num(a[:, int_idx], nan=-1e30) != np.nan_to_num(b[:, int_idx], nan=-1e30)).sum())
    nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
    fin = np.isfinite(a) & np.isfinite(b)
    max_abs = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
    return {
        "session": short, "n_rows": int(len(rows)), "n_windows": int(len(grid)),
        "integer_mismatch": int_mismatch, "nan_pattern_mismatch": int(nan_mismatch),
        "max_abs_diff_float": max_abs, "atol": 1e-6,
        "passed": bool(int_mismatch == 0 and nan_mismatch == 0 and max_abs <= 1e-6),
    }


# ---------------------------------------------------------------------------
# Graphs, node statistics, fingerprints
# ---------------------------------------------------------------------------
def _window_graphs(obs_flags: pd.DataFrame, grid_df: pd.DataFrame,
                   window_keys: Sequence[Tuple[str, pd.Timestamp]],
                   epoch_lookup: Dict[Tuple[str, pd.Timestamp], str],
                   *, with_y: bool = False) -> List[dict]:
    """Build window graphs from strictly kept observations visible at each window.

    Flows are ordered by row_id within a window.  Labels (y) are attached only
    after structure is built and are excluded from fingerprints.
    """
    kept = obs_flags[obs_flags["strict_keep"]].reset_index(drop=True)
    groups = kept.groupby(["session", "avail_window"], sort=False).indices
    out = []
    for sess, w in window_keys:
        w = pd.Timestamp(w)
        key = (str(sess), w)
        idx = groups.get(key)
        if idx is None:
            sub = kept.iloc[0:0]
        else:
            sub = kept.iloc[np.sort(np.asarray(idx, dtype=np.int64))]
        y = sub["y"].to_numpy(dtype=np.int64) if (with_y and len(sub)) else None
        keys = list(zip(sub["session"].astype(str).tolist(), sub["record"].astype(np.int64).tolist()))
        g = build_window_graph(
            sub, window_start=w, session=str(sess), split=epoch_lookup.get(key),
            flow_x=None, temporal=None, y=y, flow_keys=keys)
        out.append({"session": str(sess), "window_start": w, "epoch": epoch_lookup.get(key),
                    "graph": g, "flow_keys": keys})
    return out


def _edge_degree_hashes(g) -> dict:
    h_e = hashlib.sha256()
    for mode in ("legacy", "roles"):
        ed = g.edge_index_dict(mode)
        for k in sorted(ed.keys()):
            v = np.ascontiguousarray(ed[k])
            h_e.update(str((mode, k, v.shape)).encode())
            h_e.update(v.tobytes())
    h_d = hashlib.sha256()
    host_keys = [str(x) for x in g.hosts.tolist()]
    svc_keys = [str(x) for x in g.services.tolist()]
    host_deg = np.rint(g.host_x[:, 1].astype(np.float64)).astype(np.int64) if g.n_hosts else np.zeros(0, np.int64)
    svc_deg = (np.rint(np.expm1(g.service_x[:, 2].astype(np.float64))).astype(np.int64)
               if g.n_services else np.zeros(0, np.int64))
    for name, keys_, deg in (("host", host_keys, host_deg), ("service", svc_keys, svc_deg)):
        h_d.update(name.encode())
        h_d.update("\n".join(keys_).encode())
        h_d.update(np.ascontiguousarray(deg).tobytes())
    return {"edges_sha256": h_e.hexdigest(), "degree_sha256": h_d.hexdigest()}


def _graph_records(obs_flags, grid_df, window_keys, epoch_lookup, *, with_y=False) -> List[dict]:
    recs = _window_graphs(obs_flags, grid_df, window_keys, epoch_lookup, with_y=with_y)
    out = []
    for r in recs:
        g = r["graph"]
        keys = r["flow_keys"]
        hk = _edge_degree_hashes(g)
        out.append({
            "session": r["session"], "window_start": pd.Timestamp(r["window_start"]),
            "epoch": r["epoch"], "n_flows": int(g.n_flows), "n_hosts": int(g.n_hosts),
            "n_services": int(g.n_services),
            "graph_fingerprint": graph_fingerprint(g),
            "flow_keys_sha256": sha256_keys(keys),
            "edges_sha256": hk["edges_sha256"], "degree_sha256": hk["degree_sha256"],
            "host_x_sha256": sha256_array(g.host_x), "service_x_sha256": sha256_array(g.service_x),
            "graph": g, "flow_keys": keys,
        })
    return out


def _aggregate_graphs(recs: List[dict]) -> dict:
    """Aggregate hashes over a set of window graph records (deterministic order)."""
    ordered = sorted(recs, key=lambda r: (str(r["session"]), pd.Timestamp(r["window_start"])))
    all_keys = []
    host_keys, svc_keys = [], []
    for r in ordered:
        all_keys.extend(r["flow_keys"])
        g = r["graph"]
        host_keys.extend(str(x) for x in g.hosts.tolist())
        svc_keys.extend(str(x) for x in g.services.tolist())
    h_fp = hashlib.sha256("\n".join(r["graph_fingerprint"] for r in ordered).encode()).hexdigest()
    h_e = hashlib.sha256("\n".join(r["edges_sha256"] for r in ordered).encode()).hexdigest()
    h_d = hashlib.sha256("\n".join(r["degree_sha256"] for r in ordered).encode()).hexdigest()
    return {
        "n_windows": int(len(ordered)),
        "n_flows": int(sum(r["n_flows"] for r in ordered)),
        "n_hosts": int(sum(r["n_hosts"] for r in ordered)),
        "n_services": int(sum(r["n_services"] for r in ordered)),
        "n_unique_host_keys": int(len(set(host_keys))),
        "n_unique_service_keys": int(len(set(svc_keys))),
        "context_keys_sha256": sha256_keys(all_keys),
        "graph_fingerprints_sha256": h_fp,
        "edges_sha256": h_e,
        "degree_sha256": h_d,
        "node_keys_sha256": sha256_text("\n".join(
            ["host|" + x for x in sorted(host_keys)] + ["service|" + x for x in sorted(svc_keys)])),
        "windows_sha256": sha256_text("\n".join(
            f"{r['session']}|{pd.Timestamp(r['window_start'])}|{r['epoch']}" for r in ordered)),
    }


def _fit_node(raw: np.ndarray) -> dict:
    raw = np.asarray(raw, dtype=np.float64)
    if raw.size == 0:
        raise ValueError("empty node fit set")
    mean = raw.mean(axis=0, dtype=np.float64)
    scale = raw.std(axis=0, dtype=np.float64)  # ddof=0
    scale[scale < 1e-6] = 1.0
    return {"mean": mean, "scale": scale, "n": int(raw.shape[0]), "median": np.median(raw, axis=0)}


def _fit_flow76(x76: np.ndarray, train_mask: np.ndarray) -> dict:
    x = np.asarray(x76, dtype=np.float64)[train_mask].copy()
    x[~np.isfinite(x)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=0)
    fallback = ~np.isfinite(med)
    med = np.asarray(med, dtype=np.float64)
    med[fallback] = 0.0
    missing = np.isnan(x).sum(axis=0).astype(np.int64)
    xi = np.where(np.isnan(x), med[None, :], x)
    mean = xi.mean(axis=0, dtype=np.float64)
    scale = xi.std(axis=0, dtype=np.float64)  # ddof=0
    scale[~np.isfinite(scale)] = 0.0
    scale[scale < 1e-6] = 1.0
    return {"median": med, "fallback": fallback.astype(bool), "mean": mean, "scale": scale,
            "n": int(x.shape[0]), "missing": missing, "missing_total": int(missing.sum())}


def transform_flow76(x76: np.ndarray, med: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = np.asarray(x76, dtype=np.float64).copy()
    x[~np.isfinite(x)] = np.nan
    xi = np.where(np.isnan(x), med[None, :], x)
    return ((xi - mean[None, :]) / scale[None, :]).astype(np.float32)


def _log1p_temporal(raw: np.ndarray) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64).copy()
    x[:, LOG1P_INDICES] = np.log1p(np.maximum(x[:, LOG1P_INDICES], 0.0))
    return x


def transform_temporal(raw: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = _log1p_temporal(raw)
    out = ((x - mean[None, :]) / scale[None, :]).astype(np.float32)
    np.clip(out, -20.0, 20.0, out=out)
    return out


def fit_temporal_strict(raw: np.ndarray, train_mask: np.ndarray) -> dict:
    """log1p(LOG cols) + mean/std (ddof=0) on fit rows only; scale < 1e-6 -> 1.

    Equivalent to build_stream.fit_temporal_stats but only requires fit rows to be
    finite (excluded rows carry NaN in the strict feature matrix).
    """
    fit = np.asarray(raw, dtype=np.float64)[np.asarray(train_mask, dtype=bool)]
    if fit.shape[0] == 0:
        raise ValueError("empty temporal fit set")
    if not np.isfinite(fit).all():
        raise ValueError("non-finite history features in temporal fit rows")
    x = _log1p_temporal(fit)
    mean = x.mean(axis=0, dtype=np.float64)
    scale = x.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1.0
    return {"mean": mean, "scale": scale, "n": int(x.shape[0]), "median_log1p": np.median(x, axis=0)}


# ---------------------------------------------------------------------------
# Strict fit (temporal / flow76 / host / service) + fingerprints
# ---------------------------------------------------------------------------
def strict_fit(obs_flags: pd.DataFrame, features: np.ndarray, x76: np.ndarray,
               grid_df: pd.DataFrame, scored: np.ndarray, cfg: dict, *,
               fit_epochs: Sequence[str] = ("train",),
               feature_names: Optional[Sequence[str]] = None,
               aux_windows: Optional[Sequence[Tuple[str, pd.Timestamp]]] = None,
               with_y: bool = False) -> dict:
    """Refit all statistics on strict training rows/windows only and hash training artifacts."""
    fit_epochs = [str(e) for e in fit_epochs]
    obs = obs_flags.reset_index(drop=True)
    scored = np.asarray(scored, dtype=bool)
    strict_keep = obs["strict_keep"].to_numpy(dtype=bool)
    split_start = obs["split_start"].astype(str).to_numpy()
    fit_rows = scored & strict_keep & np.isin(split_start, fit_epochs)
    fit_idx = np.flatnonzero(fit_rows)
    if len(fit_idx) == 0:
        raise ValueError(f"empty strict fit set for epochs {fit_epochs}")
    if "train" in fit_epochs and not np.isin(split_start[scored & strict_keep], fit_epochs).all():
        pass
    # ---- temporal
    temporal = fit_temporal_strict(features, fit_rows)
    temporal_std = transform_temporal(features[fit_idx], temporal["mean"], temporal["scale"])
    if not np.isfinite(temporal_std).all():
        raise RuntimeError("non-finite standardized temporal features")
    # ---- flow76
    flow = _fit_flow76(x76, fit_rows)
    flow_std = transform_flow76(x76[fit_idx], flow["median"], flow["mean"], flow["scale"])
    if not np.isfinite(flow_std).all():
        raise RuntimeError("non-finite standardized flow76 features")
    # ---- fit windows / graphs
    fit_w = grid_df[grid_df["scored"].astype(bool) & grid_df["epoch"].astype(str).isin(fit_epochs)].sort_values(
        ["session", "window_start"])
    fit_window_keys = [(str(r.session), pd.Timestamp(r.window_start)) for r in fit_w.itertuples()]
    if not fit_window_keys:
        raise ValueError(f"no scored windows in fit epochs {fit_epochs}")
    epoch_lookup = {(str(s), pd.Timestamp(w)): str(e) for s, w, e in
                    zip(grid_df["session"], grid_df["window_start"], grid_df["epoch"])}
    fit_recs = _graph_records(obs, grid_df, fit_window_keys, epoch_lookup, with_y=with_y)
    fit_graphs = [r for r in fit_recs if r["n_flows"] > 0]
    host_raw = np.concatenate([r["graph"].host_x.astype(np.float64) for r in fit_graphs], axis=0)
    service_raw = np.concatenate([r["graph"].service_x.astype(np.float64) for r in fit_graphs], axis=0)
    host = _fit_node(host_raw)
    service = _fit_node(service_raw)
    # ---- aux windows (val/test or held-out fold): fingerprints + key sets only
    aux_recs: List[dict] = []
    if aux_windows is not None:
        aux_recs = _graph_records(obs, grid_df, list(aux_windows), epoch_lookup, with_y=False)
    # ---- fingerprint aggregates
    agg_fit = _aggregate_graphs(fit_recs)
    agg_aux = _aggregate_graphs(aux_recs) if aux_recs else None
    obs_fit = obs.iloc[fit_idx]
    fit_keys = list(zip(obs_fit["session"].astype(str).tolist(), obs_fit["record"].astype(np.int64).tolist()))
    fingerprints = {
        "fit_sample_keys_sha256": sha256_keys(fit_keys),
        "fit_rows_n": int(fit_idx.size),
        "temporal_raw_sha256": sha256_array(features[fit_idx]),
        "temporal_std_sha256": sha256_array(temporal_std),
        "flow_raw_sha256": sha256_array(np.asarray(x76, dtype=np.float32)[fit_idx]),
        "flow_std_sha256": sha256_array(flow_std),
        "host_raw_sha256": sha256_array(host_raw),
        "service_raw_sha256": sha256_array(service_raw),
        "y_fit_sha256": sha256_array(obs_fit["y"].to_numpy(dtype=np.int64)),
        "train_graph_fingerprints_sha256": agg_fit["graph_fingerprints_sha256"],
        "train_context_keys_sha256": agg_fit["context_keys_sha256"],
        "train_edges_sha256": agg_fit["edges_sha256"],
        "train_degree_sha256": agg_fit["degree_sha256"],
        "train_node_keys_sha256": agg_fit["node_keys_sha256"],
        "train_windows_sha256": agg_fit["windows_sha256"],
        "aux_graph_fingerprints_sha256": agg_aux["graph_fingerprints_sha256"] if agg_aux else None,
        "aux_context_keys_sha256": agg_aux["context_keys_sha256"] if agg_aux else None,
        "aux_edges_sha256": agg_aux["edges_sha256"] if agg_aux else None,
        "aux_degree_sha256": agg_aux["degree_sha256"] if agg_aux else None,
        "aux_node_keys_sha256": agg_aux["node_keys_sha256"] if agg_aux else None,
        "aux_windows_sha256": agg_aux["windows_sha256"] if agg_aux else None,
    }
    # ---- fit ranges
    def _range(df: pd.DataFrame) -> dict:
        if df.empty:
            return {}
        w = pd.to_datetime(df["flow_start_window"])
        return {
            "n_rows": int(len(df)),
            "windows_min": str(w.min()), "windows_max": str(w.max()),
            "n_unique_windows": int(w.nunique()),
            "sessions": {str(k): int(v) for k, v in df["session"].value_counts().sort_index().items()},
            "class_supports": {CLASSES[i]: int((df["y"].to_numpy() == i).sum()) for i in range(len(CLASSES))},
        }

    fit_windows_by_session = {}
    for r in fit_recs:
        d = fit_windows_by_session.setdefault(r["session"], {"n_windows": 0, "min": str(r["window_start"]),
                                                              "max": str(r["window_start"]), "n_flows": 0})
        d["n_windows"] += 1
        d["n_flows"] += r["n_flows"]
        d["min"] = min(d["min"], str(r["window_start"]))
        d["max"] = max(d["max"], str(r["window_start"]))
    fit_ranges = {
        "fit_epochs": fit_epochs,
        "scoring_fit_rows": _range(obs_fit),
        "node_graph_windows": fit_windows_by_session,
        "node_graph_totals": agg_fit,
        "aux_graph_totals": agg_aux,
    }
    graph_key_sets = {
        "fit_sessions": sorted({r["session"] for r in fit_recs}),
        "fit_hosts": sorted({str(x) for r in fit_recs for x in r["graph"].hosts.tolist()}),
        "fit_services": sorted({str(x) for r in fit_recs for x in r["graph"].services.tolist()}),
        "fit_windows": [(r["session"], str(r["window_start"])) for r in fit_recs],
        "aux_sessions": sorted({r["session"] for r in aux_recs}),
        "aux_hosts": sorted({str(x) for r in aux_recs for x in r["graph"].hosts.tolist()}),
        "aux_services": sorted({str(x) for r in aux_recs for x in r["graph"].services.tolist()}),
        "aux_windows": [(r["session"], str(r["window_start"])) for r in aux_recs],
    }
    return {
        "fit_epochs": fit_epochs,
        "fit_rows": int(fit_idx.size),
        "temporal": temporal,
        "flow76": flow,
        "host": host,
        "service": service,
        "fingerprints": fingerprints,
        "fit_ranges": fit_ranges,
        "graph_key_sets": graph_key_sets,
        "graph_rows_fit": _graph_rows_public(fit_recs),
        "graph_rows_aux": _graph_rows_public(aux_recs),
        "with_y": bool(with_y),
    }


def _graph_rows_public(recs: List[dict]) -> List[dict]:
    out = []
    for r in sorted(recs, key=lambda x: (str(x["session"]), pd.Timestamp(x["window_start"]))):
        out.append({k: r[k] for k in ("session", "window_start", "epoch", "n_flows", "n_hosts",
                                      "n_services", "graph_fingerprint", "flow_keys_sha256",
                                      "edges_sha256", "degree_sha256", "host_x_sha256",
                                      "service_x_sha256")})
    return out


# ---------------------------------------------------------------------------
# Exclusions and sample counts
# ---------------------------------------------------------------------------
def _crosstab(obs: pd.DataFrame, mask: np.ndarray) -> dict:
    sub = obs.loc[mask].copy()
    if sub.empty:
        return {}
    s = sub["split_start"].astype(str).replace({"None": "missing", "nan": "missing"})
    a = sub["split_avail"].astype(str).replace({"None": "pending", "nan": "pending"})
    fallback = np.where(sub["pending_online"].astype(bool).to_numpy(), "pending", "unavailable")
    a = a.where(sub["avail_in_grid"].astype(bool).to_numpy(), fallback)
    ct = pd.crosstab(s, a)
    return {str(i): {str(c): int(ct.loc[i, c]) for c in ct.columns} for i in ct.index}


def exclusion_summary(obs_scored: pd.DataFrame) -> dict:
    obs = obs_scored
    excluded = obs[~obs["strict_keep"].astype(bool)]
    table_cols = ["row_id", "session", "file", "record", "flow_start_window", "avail_window",
                  "split_start", "split_avail", "exclusion_reason", "frozen_scored", "scored",
                  "canonical", "context_only", "is_exact_dup", "y", "pending_online",
                  "avail_in_grid", "cross_split_online"]
    table = excluded[[c for c in table_cols if c in excluded.columns]].copy()
    table = table.sort_values(["exclusion_reason", "session", "record"]).reset_index(drop=True)
    can = obs["canonical"].astype(bool).to_numpy()
    sc = obs["frozen_scored"].astype(bool).to_numpy()
    keep = obs["strict_keep"].astype(bool).to_numpy()
    reason = obs["exclusion_reason"].astype(str).to_numpy()
    ex = ~keep
    summary = {
        "policy": "strict_keep = obs_valid AND avail_window in session grid AND start epoch == availability epoch; excludes cross_split_online, pending_online, unavailable_no_availability_split, invalid_observation; applies to context rows too",
        "total_observations": int(len(obs)),
        "total_excluded": int(ex.sum()),
        "total_kept": int(keep.sum()),
        "by_reason_all": {r: int((reason == r).sum()) for r in EXCLUSION_REASONS},
        "by_reason_canonical": {r: int(((reason == r) & can).sum()) for r in EXCLUSION_REASONS},
        "by_reason_scored_keys": {r: int(((reason == r) & sc).sum()) for r in EXCLUSION_REASONS},
        "by_reason_scored_sample": {r: int(((reason == r) & obs["scored"].astype(bool).to_numpy()).sum()) for r in EXCLUSION_REASONS},
        "excluded_by_start_split_all": {s: int(((reason != "kept") & (obs["split_start"].astype(str).to_numpy() == s)).sum()) for s in SPLITS},
        "excluded_by_start_split_scored_keys": {s: int(((reason != "kept") & sc & (obs["split_start"].astype(str).to_numpy() == s)).sum()) for s in SPLITS},
        "crosstab_start_avail_all": _crosstab(obs, np.ones(len(obs), dtype=bool)),
        "crosstab_start_avail_canonical": _crosstab(obs, can),
        "crosstab_start_avail_scored_keys": _crosstab(obs, sc),
        "excluded_scored_window_counts": {
            str(k): int(v) for k, v in excluded[excluded["scored"].astype(bool)].groupby("flow_start_window").size().items()
        },
        "note": "scored_keys = frozen old scored keys (704,738); scored_sample = scored keys passing canonical/label_valid/no_conflict/obs_valid and strict_keep.",
    }
    return {"table": table, "summary": summary}


def sample_counts(obs_scored: pd.DataFrame, frozen: pd.DataFrame, grid_df: pd.DataFrame,
                  scoring_report: dict) -> dict:
    obs = obs_scored
    can = obs["canonical"].astype(bool).to_numpy()
    keep = obs["strict_keep"].astype(bool).to_numpy()
    scored = obs["scored"].astype(bool).to_numpy()
    fs = obs["frozen_scored"].astype(bool).to_numpy()
    sp = obs["split_start"].astype(str).to_numpy()
    dup_extra = int((~can & obs["is_exact_dup"].astype(bool).to_numpy()).sum())
    old_by_split = {s: int((fs & (obs["frozen_split"].astype(str).to_numpy() == s)).sum()) for s in SPLITS}
    old_windows = {s: int(grid_df[grid_df["scored"] & (grid_df["split"] == s)].shape[0]) for s in SPLITS}
    strict_by_split = {s: int((scored & (sp == s)).sum()) for s in SPLITS}
    strict_windows = {}
    for s in SPLITS:
        ws = set(obs.loc[scored & (sp == s), "flow_start_window"].unique())
        strict_windows[s] = int(len(ws))
    context_by_split = {s: int((keep & (sp == s)).sum()) for s in SPLITS}
    context_canonical = int((keep & can).sum())
    context_dup = int((keep & ~can).sum())
    context_scored = int((keep & scored).sum())
    context_unscored_canonical = int((keep & can & ~fs).sum())
    context_frozen_masked = int((keep & fs & ~scored).sum())
    scored_excluded = int((fs & ~keep).sum())
    out = {
        "observations_total": int(len(obs)),
        "canonical_total": int(can.sum()),
        "exact_duplicate_context_extras": dup_extra,
        "context_only_total": int(obs["context_only"].astype(bool).sum()),
        "old_scored": {
            "definition": "frozen old scoring keys (rows.csv.gz) matched by (file, record)",
            "total": int(len(frozen)),
            "by_split": old_by_split,
            "windows": old_windows,
        },
        "scored_strict": {
            "definition": "frozen_scored AND canonical AND label_valid AND NOT label_conflict AND NOT context_only AND obs_valid AND strict_keep",
            "total": int(scored.sum()),
            "by_split": strict_by_split,
            "windows": strict_windows,
            "key_sha256": sha256_keys(zip(obs.loc[scored, "session"], obs.loc[scored, "record"])),
        },
        "context_kept": {
            "definition": "all observations with strict_keep=True (scored + unscored canonical context + exact-duplicate context-only rows + out-of-scope labels)",
            "total": int(keep.sum()),
            "by_start_split": context_by_split,
            "canonical": context_canonical,
            "context_only_duplicates": context_dup,
            "of_which_scored": context_scored,
            "of_which_unscored_canonical": context_unscored_canonical,
            "of_which_frozen_scored_but_masked": context_frozen_masked,
            "unscored_context_total": int(keep.sum() - context_scored),
        },
        "scored_excluded": {
            "total": scored_excluded,
            "by_start_split": {s: int((fs & ~keep & (sp == s)).sum()) for s in SPLITS},
            "by_reason": {r: int((fs & ~keep & (obs["exclusion_reason"].astype(str).to_numpy() == r)).sum()) for r in EXCLUSION_REASONS},
        },
        "difference_explained": {
            "context_kept_minus_scored": int(keep.sum() - scored.sum()),
            "unscored_canonical_context": context_unscored_canonical,
            "context_only_duplicates": context_dup,
            "note": "context_kept - scored = unscored canonical context rows + context-only exact duplicates + (frozen-scored rows failing label masks, currently 0).",
        },
        "scoring_report": scoring_report,
    }
    out["difference_explained"]["recomputed_delta"] = int(
        out["difference_explained"]["unscored_canonical_context"] + out["difference_explained"]["context_only_duplicates"]
        + context_frozen_masked)
    out["masks_ok"] = bool(
        scoring_report.get("frozen_not_scorable_mask", 0) == 0
        and scoring_report.get("window_mismatch", 0) == 0
        and scoring_report.get("split_mismatch", 0) == 0
        and scoring_report.get("y_mismatch", 0) == 0
        and scoring_report.get("unmatched_frozen", 0) == 0)
    return out


# ---------------------------------------------------------------------------
# Observed feature payload / history change helper (for p2-time)
# ---------------------------------------------------------------------------
def extract_feature_payload(obs_scored: pd.DataFrame, features: np.ndarray) -> dict:
    return {
        "row_id": obs_scored["row_id"].to_numpy(dtype=np.int64),
        "session": obs_scored["session"].astype(str).to_numpy(),
        "record": obs_scored["record"].to_numpy(dtype=np.int64),
        "split_start": obs_scored["split_start"].astype(str).to_numpy(),
        "split_avail": pd.Series(obs_scored["split_avail"]).astype(str).to_numpy(),
        "strict_keep": obs_scored["strict_keep"].to_numpy(dtype=bool),
        "features": np.asarray(features, dtype=np.float32),
    }


def history_change_summary(base: dict, var: dict, *, tol: float = 0.0) -> dict:
    """Compare two feature payloads keyed by (session, record).

    Reports kept-key set changes and per-column change rates / max abs diffs on
    the common strictly kept keys.  Used for within-minute sensitivity (p2-time).
    """
    b = pd.DataFrame(base["features"], columns=TCOLS)
    b.insert(0, "session", base["session"])
    b.insert(1, "record", base["record"])
    b.insert(2, "split_start", base["split_start"])
    b["base_keep"] = np.asarray(base["strict_keep"], dtype=bool)
    v = pd.DataFrame(var["features"], columns=TCOLS)
    v.insert(0, "session", var["session"])
    v.insert(1, "record", var["record"])
    v.insert(2, "split_start", var["split_start"])
    v["var_keep"] = np.asarray(var["strict_keep"], dtype=bool)
    m = b.merge(v, on=["session", "record"], how="outer", suffixes=("_base", "_var"))
    keep_b = m["base_keep"].fillna(False).to_numpy(dtype=bool)
    keep_v = m["var_keep"].fillna(False).to_numpy(dtype=bool)
    common = keep_b & keep_v
    res: Dict[str, Any] = {
        "n_base_kept": int(keep_b.sum()), "n_var_kept": int(keep_v.sum()),
        "n_common_kept": int(common.sum()),
        "n_base_only_kept": int((keep_b & ~keep_v).sum()),
        "n_var_only_kept": int((~keep_b & keep_v).sum()),
        "common_kept_sha256": sha256_keys(zip(m.loc[common, "session"], m.loc[common, "record"])),
    }
    cols = []
    rows_any = np.zeros(int(common.sum()), dtype=bool)
    for c in TCOLS:
        a = m.loc[common, f"{c}_base"].to_numpy(dtype=np.float64)
        bb = m.loc[common, f"{c}_var"].to_numpy(dtype=np.float64)
        both_nan = np.isnan(a) & np.isnan(bb)
        diff = np.where(both_nan, 0.0, np.abs(a - bb))
        changed = ~both_nan & (diff > tol)
        rows_any |= changed
        denom = max(int(common.sum()), 1)
        cols.append({
            "column": c,
            "n_changed": int(changed.sum()),
            "change_rate": float(changed.sum() / denom),
            "mean_abs_diff": float(np.nanmean(diff)) if diff.size else 0.0,
            "max_abs_diff": float(np.nanmax(diff)) if diff.size else 0.0,
        })
    res["rows_any_column_changed"] = int(rows_any.sum())
    res["row_any_change_rate"] = float(rows_any.sum() / max(int(common.sum()), 1))
    res["columns"] = cols
    res["max_abs_diff_overall"] = float(max((c["max_abs_diff"] for c in cols), default=0.0))
    res["per_column_max_change_rate"] = float(max((c["change_rate"] for c in cols), default=0.0))
    return res


# ---------------------------------------------------------------------------
# analyze_strict
# ---------------------------------------------------------------------------
def _load_manifest(cfg: dict) -> pd.DataFrame:
    manifest = pd.read_csv(ROOT / cfg["inputs"]["split_manifest"], parse_dates=["window_1min"])
    if manifest["window_1min"].duplicated().any():
        raise ValueError("duplicate scored windows in manifest")
    return manifest


def _feature_names(cfg: dict, raw: Optional[dict]) -> List[str]:
    if raw is not None and raw.get("features76"):
        return list(raw["features76"])
    clean = json.loads((ROOT / cfg["inputs"]["clean_summary"]).read_text())
    feats = [c for c in clean["features"] if c != "hour"]
    if len(feats) != 76:
        raise ValueError("expected 76 flow features")
    return feats


def analyze_strict(cfg: dict, *, raw: Optional[dict] = None, time_assumption: str = "minute_start",
                   time_offset_us: Optional[int] = None,
                   obs_override: Optional[pd.DataFrame] = None,
                   x76_override: Optional[np.ndarray] = None,
                   grid_df: Optional[pd.DataFrame] = None,
                   frozen: Optional[pd.DataFrame] = None,
                   manifest: Optional[pd.DataFrame] = None,
                   fit_epochs: Sequence[str] = ("train",),
                   aux_windows: Optional[Sequence[Tuple[str, pd.Timestamp]]] = "auto",
                   feature_names: Optional[Sequence[str]] = None,
                   collect_features: bool = False,
                   return_obs: bool = False,
                   align_session: Optional[str] = None,
                   with_y: bool = False,
                   raw_summary: Optional[dict] = None) -> dict:
    """Full strict analysis: isolation -> label-free stream -> scored mask -> strict fit.

    Parameters
    ----------
    cfg : dict
        Loaded configs/p2/features_strict.yaml.
    raw : dict, optional
        Output of scripts.p2.raw_observations.load_raw_observations(cfg).  Loaded
        lazily when neither raw nor obs_override is given.
    time_assumption : {"minute_start","minute_mid","minute_end"}
        Availability start assumption; only flow_end/avail_window move.
    fit_epochs : sequence of str
        Grid epochs used for fitting (default ("train",) for the frozen 3-split).
    aux_windows : "auto" | None | sequence of (session, window_start)
        Windows fingerprinted in addition to fit windows (default: scored
        windows not in fit_epochs, i.e. val/test for the fixed 3-split).
    collect_features : bool
        Include the full (N,23) feature payload in the result (for p2-time).
    return_obs : bool
        Include the observation frame with strict flags/scored columns.
    """
    t0 = time.time()
    if raw is None and obs_override is None:
        from scripts.p2.raw_observations import load_raw_observations
        raw = load_raw_observations(cfg)
    if obs_override is not None:
        obs = obs_override.reset_index(drop=True)
        x76 = np.asarray(x76_override if x76_override is not None else raw["x76"])
    else:
        obs = raw["observations"].reset_index(drop=True)
        x76 = np.asarray(x76_override if x76_override is not None else raw["x76"])
    if raw_summary is None and raw is not None:
        raw_summary = raw.get("raw_summary")
    feature_names = list(feature_names) if feature_names is not None else _feature_names(cfg, raw)
    if x76.shape[0] != len(obs) or x76.shape[1] != len(feature_names):
        raise ValueError(f"x76 shape {x76.shape} != obs {len(obs)} x features {len(feature_names)}")
    if manifest is None:
        manifest = _load_manifest(cfg)
    if grid_df is None:
        grid_df = build_strict_grid(obs, manifest, cfg)
    if frozen is None:
        frozen = load_frozen_scoring(cfg)
    # 1) availability under the time assumption + strict isolation
    obs_prepared = apply_time_assumption(obs, time_assumption, time_offset_us=time_offset_us)
    obs_flags = assign_epochs(obs_prepared, grid_df, cfg)
    # 2) label-free stream on strictly kept observations only
    stream = stream_strict(obs_flags, grid_df, cfg, align_session=align_session)
    features = stream["features"]
    # 3) scoring sample: frozen keys + masks + strict_keep
    obs_scored, scoring_report = mark_scored(obs_flags, frozen)
    scored = obs_scored["scored"].to_numpy(dtype=bool)
    # 4) auxiliary windows for graph fingerprints
    if aux_windows == "auto":
        fit_set = set(str(e) for e in fit_epochs)
        aw = grid_df[grid_df["scored"].astype(bool) & ~grid_df["epoch"].astype(str).isin(fit_set)]
        aux = [(str(r.session), pd.Timestamp(r.window_start)) for r in aw.itertuples()]
    elif aux_windows is None:
        aux = None
    else:
        aux = list(aux_windows)
    # 5) strict refit
    fit = strict_fit(obs_scored, features, x76, grid_df, scored, cfg, fit_epochs=fit_epochs,
                     feature_names=feature_names, aux_windows=aux, with_y=with_y)
    # 6) summaries
    ex = exclusion_summary(obs_scored)
    counts = sample_counts(obs_scored, frozen, grid_df, scoring_report)
    payload = extract_feature_payload(obs_scored, features) if collect_features else None
    result = {
        "feature_version": FEATURE_VERSION,
        "time_assumption": time_assumption,
        "time_offset_us": int(time_offset_us if time_offset_us is not None else TIME_ASSUMPTIONS_US[time_assumption]),
        "fit_epochs": [str(e) for e in fit_epochs],
        "feature_names": feature_names,
        "grid_df": grid_df,
        "obs": obs_scored if return_obs else None,
        "scored": scored,
        "features": features if collect_features else None,
        "feature_payload": payload,
        "stream": {"kept_row_ids": stream["kept_row_ids"], "meta": stream["meta"],
                   "input_columns": stream["input_columns"],
                   "input_has_label_column": stream["input_has_label_column"],
                   "n_kept": stream["n_kept"], "alignment": stream["alignment"]},
        "fit": fit,
        "scoring_report": scoring_report,
        "sample_counts": counts,
        "exclusions": ex,
        "raw_summary": raw_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return result


# ---------------------------------------------------------------------------
# Reference "before" statistics (non-strict old protocol, recomputed read-only)
# ---------------------------------------------------------------------------
def reference_before_stats(cfg: dict, obs_scored: pd.DataFrame, x76: np.ndarray,
                           grid_df: pd.DataFrame, feature_names: Sequence[str],
                           raw_summary: Optional[dict] = None) -> dict:
    """Recompute M2/old fit statistics for before-reference (never used to fit strict).

    * temporal: M2 non-strict online_full_nolabel stream on canonical rows, fit on
      the 201,720 old train scoring rows; verified against stored fit_stats.
    * flow76: old train median/mean/scale on the 201,720 old train scoring rows;
      verified against old preprocess_stats.
    * host/service: old train window graphs (offline start-window assignment, old
      scored rows only); verified against old preprocess_stats (27,097 / 31,733 rows).
    """
    obs = obs_scored.reset_index(drop=True)
    can = obs["canonical"].astype(bool).to_numpy()
    fs = obs["frozen_scored"].astype(bool).to_numpy()
    fsplit = obs["frozen_split"].astype(str).to_numpy()
    fy = obs["frozen_y_old"].to_numpy()
    codes = _stream_codes(obs)
    timeout = int(cfg["reset"]["on_gap_gt_min"])
    smap = session_short_map(cfg)
    old_features = np.full((len(obs), len(TCOLS)), np.nan, dtype=np.float32)
    for sess in cfg["inputs"]["sessions"]:
        short = smap[sess]
        g = grid_df[grid_df["session"] == short].sort_values("window_start")
        grid = g["window_start"].tolist()
        split_map = dict(zip(g["window_start"], g["split"].astype(str)))
        sub = obs[can & (obs["session"] == short)]
        rows = sub["row_id"].to_numpy(dtype=np.int64)
        flows = pd.DataFrame({
            "row_id": rows, "flow_start_window": sub["flow_start_window"].to_numpy(),
            "avail_window": sub["avail_window"].to_numpy(),
            "src": codes["src"][rows], "dst": codes["dst"][rows], "service": codes["service"][rows],
        })
        fv, _meta = run_stream(flows, grid, session=short, mode="online",
                               split_by_window=split_map, timeout_min=timeout)
        old_features[rows] = fv
    # temporal: old online fit rows = old train scored rows with finite online features
    old_train = fs & (fsplit == "train") & can
    finite_old = np.isfinite(old_features).all(axis=1)
    old_train_finite = old_train & finite_old
    temporal_old = fit_temporal_strict(old_features, old_train_finite)
    # flow76: old train scored rows
    flow_old = _fit_flow76(x76, old_train)
    # host/service: old train window graphs, offline start-window assignment, old scored rows only
    old_scored = fs & can
    train_windows = (pd.DataFrame({"window": obs["frozen_window_1min"].to_numpy()[old_scored],
                                   "split": fsplit[old_scored]})
                     .drop_duplicates("window"))
    train_windows = train_windows[train_windows["split"] == "train"].sort_values("window")
    host_parts, svc_parts = [], []
    win_keys = {pd.Timestamp(w) for w in train_windows["window"]}
    old_scored_df = obs.loc[old_scored]
    for w, sub in old_scored_df.groupby("frozen_window_1min", sort=True):
        if pd.Timestamp(w) not in win_keys:
            continue
        g = build_window_graph(sub, window_start=pd.Timestamp(w), session=str(sub["session"].iloc[0]),
                               split="train", flow_x=None, temporal=None, y=None,
                               flow_keys=list(zip(sub["session"].astype(str), sub["record"].astype(np.int64))))
        if g.n_flows:
            host_parts.append(g.host_x.astype(np.float64))
            svc_parts.append(g.service_x.astype(np.float64))
    host_old = _fit_node(np.concatenate(host_parts, axis=0))
    service_old = _fit_node(np.concatenate(svc_parts, axis=0))
    # stored reference artifacts
    stored_m2 = np.load(ROOT / cfg["inputs"]["m2_fit_stats"])
    old_stats = np.load(ROOT / cfg["inputs"]["old_preprocess_stats"])
    old_scope = json.loads((ROOT / cfg["inputs"]["old_fit_scope"]).read_text())
    old_meta = json.loads((ROOT / cfg["inputs"]["m2_fit_scope"]).read_text())
    # verification against stored artifacts
    ver = {
        "temporal_vs_m2_online": _max_abs_rel(
            np.concatenate([stored_m2["online_mean"], stored_m2["online_scale"]]),
            np.concatenate([temporal_old["mean"], temporal_old["scale"]])),
        "flow_median_vs_old": _max_abs_rel(old_stats["median"], flow_old["median"]),
        "flow_mean_scale_vs_old": _max_abs_rel(
            np.concatenate([old_stats["flow_mean"], old_stats["flow_scale"]]),
            np.concatenate([flow_old["mean"], flow_old["scale"]])),
        "flow_fallback_equal": bool(np.array_equal(old_stats["fallback"].astype(bool), flow_old["fallback"])),
        "host_mean_scale_vs_old": _max_abs_rel(
            np.concatenate([old_stats["host_mean"], old_stats["host_scale"]]),
            np.concatenate([host_old["mean"], host_old["scale"]])),
        "service_mean_scale_vs_old": _max_abs_rel(
            np.concatenate([old_stats["service_mean"], old_stats["service_scale"]]),
            np.concatenate([service_old["mean"], service_old["scale"]])),
    }
    n_check = {
        "temporal_online_n_recomputed": int(temporal_old["n"]),
        "temporal_online_n_stored": int(old_meta["per_variant_temporal_fit"]["online_full_nolabel"]["n_flows"]),
        "flow_n_recomputed": int(flow_old["n"]),
        "flow_n_stored": int(old_stats["flow_n"]),
        "host_n_recomputed": int(host_old["n"]),
        "host_n_stored": int(old_stats["host_n"]),
        "service_n_recomputed": int(service_old["n"]),
        "service_n_stored": int(old_stats["service_n"]),
        "old_scored_rows": int(old_scored.sum()),
    }
    return {
        "temporal_online": temporal_old,
        "flow76": flow_old,
        "flow76_stored": {
            "median": old_stats["median"], "mean": old_stats["flow_mean"], "scale": old_stats["flow_scale"],
            "fallback": old_stats["fallback"].astype(bool), "n": int(old_stats["flow_n"]),
            "missing_total": int(sum(int(v) for v in old_scope["missing"]["train"].values())),
            "source": "results/activity_clock/activity/preprocess_stats.npz (authoritative old fit on float64 raw values; recomputation from raw-layer float32 x76 agrees within float32 rounding, max rel <= ~4e-8)",
        },
        "host": host_old,
        "service": service_old,
        "verification": ver,
        "n_check": n_check,
        "old_preprocess_temporal": {
            "mean": old_stats["temporal_mean"], "scale": old_stats["temporal_scale"],
            "n": int(old_stats["temporal_n"]),
            "source": "results/activity_clock/activity/preprocess_stats.npz (old selected-only history; historical reference only)",
        },
        "stored_old": {
            "flow_mean": old_stats["flow_mean"], "flow_scale": old_stats["flow_scale"],
            "flow_median": old_stats["median"], "flow_fallback": old_stats["fallback"].astype(bool),
            "host_mean": old_stats["host_mean"], "host_scale": old_stats["host_scale"],
            "service_mean": old_stats["service_mean"], "service_scale": old_stats["service_scale"],
            "temporal_mean": old_stats["temporal_mean"], "temporal_scale": old_stats["temporal_scale"],
        },
        "old_features_for_change": old_features,
        "old_train_mask": old_train_finite,
        "old_train": old_train,
    }


# ---------------------------------------------------------------------------
# Fold tables and per-fold refit
# ---------------------------------------------------------------------------
def _forward_fill_folds(grid_session: pd.DataFrame, fold_labels: np.ndarray,
                        scored_idx: np.ndarray) -> np.ndarray:
    """Unscored windows take the next scored window's fold; trailing take last."""
    labels = fold_labels.copy()
    next_scored = np.searchsorted(scored_idx, np.arange(len(grid_session)), side="left")
    for i in range(len(grid_session)):
        if labels[i] is not None:
            continue
        ns = int(next_scored[i])
        if ns < len(scored_idx):
            labels[i] = labels[int(scored_idx[ns])]
        else:
            labels[i] = labels[int(scored_idx[-1])]
    return labels


def grouped_2fold_table(grid_df: pd.DataFrame) -> pd.DataFrame:
    """Synthetic grouped/time 2-fold demo: per session, scored windows split at midpoint."""
    out = []
    for sess in grid_df["session"].drop_duplicates().tolist():
        g = grid_df[grid_df["session"] == sess].sort_values("window_start").reset_index(drop=True)
        scored_idx = np.flatnonzero(g["scored"].to_numpy(dtype=bool))
        if len(scored_idx) < 2:
            raise ValueError(f"session {sess} has <2 scored windows")
        mid = len(scored_idx) // 2
        labels = np.full(len(g), None, dtype=object)
        for j, idx in enumerate(scored_idx):
            labels[int(idx)] = "fold_a" if j < mid else "fold_b"
        labels = _forward_fill_folds(g, labels, scored_idx)
        out.append(pd.DataFrame({"session": sess, "window_start": g["window_start"].to_numpy(),
                                 "fold": labels.astype(str)}))
    table = pd.concat(out, ignore_index=True)
    return table


def m1_cv_fold_table(cfg: dict, grid_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Build session/window->fold table from M1 cv_folds_batch.csv (12 folds, no training)."""
    folds = pd.read_csv(ROOT / cfg["inputs"]["cv_folds_batch"])
    meta = {}
    assigned_scored = {}
    assigned_by_session: Dict[str, list] = {}
    for _, row in folds.iterrows():
        fold = str(row["fold"])
        short = M1_FOLD_FILE_TO_SHORT[str(row["file"])]
        a = pd.Timestamp(row["raw_start"])
        b = pd.Timestamp(row["raw_end"])
        # clock rule: raw hour < cutoff -> +shift hours
        if a.hour < int(cfg["clock"]["shift_cutoff_hour"]):
            a = a + pd.Timedelta(hours=int(cfg["clock"]["shift_hours"]))
        if b.hour < int(cfg["clock"]["shift_cutoff_hour"]):
            b = b + pd.Timedelta(hours=int(cfg["clock"]["shift_hours"]))
        g = grid_df[grid_df["session"] == short].sort_values("window_start").reset_index(drop=True)
        in_range = (g["window_start"] >= a) & (g["window_start"] <= b)
        scored_in = in_range & g["scored"]
        got_windows = int(scored_in.sum())
        if got_windows != int(row["windows"]):
            raise ValueError(f"{fold}: scored windows in range {got_windows} != table {row['windows']}")
        for w in g.loc[scored_in, "window_start"]:
            if pd.Timestamp(w) in assigned_scored:
                raise ValueError(f"fold window overlap at {w}")
            assigned_scored[pd.Timestamp(w)] = fold
            assigned_by_session.setdefault(short, []).append((pd.Timestamp(w), fold))
        meta[fold] = {
            "heldout_batch": str(row["heldout_batch"]),
            "heldout_dominant_class": str(row["heldout_dominant_class"]),
            "file_label": str(row["file"]), "session": short,
            "corrected_start": str(a), "corrected_end": str(b),
            "windows": int(row["windows"]), "val_flows_expected": int(row["val_flows"]),
            "val_present_classes_table": _parse_list(row.get("val_present_classes")),
            "val_missing_classes_table": _parse_list(row.get("val_missing_classes")),
        }
    # One window->fold row per grid window: combine all folds of a session first, then
    # forward-fill unscored windows to the next scored window's fold (trailing -> last).
    frames = []
    for short in grid_df["session"].drop_duplicates().tolist():
        g = grid_df[grid_df["session"] == short].sort_values("window_start").reset_index(drop=True)
        labels = np.full(len(g), None, dtype=object)
        wmap = {pd.Timestamp(w): f for w, f in assigned_by_session.get(short, [])}
        for i, w in enumerate(g["window_start"]):
            if pd.Timestamp(w) in wmap:
                labels[i] = wmap[pd.Timestamp(w)]
        scored_idx = np.flatnonzero(g["scored"].to_numpy(dtype=bool))
        if short in assigned_by_session:
            labels = _forward_fill_folds(g, labels, scored_idx)
        else:
            # session with no heldout scored windows (should not occur for M1): assign a constant
            labels = np.array(["none"] * len(g), dtype=object)
        frames.append(pd.DataFrame({"session": short, "window_start": g["window_start"].to_numpy(),
                                    "fold": labels.astype(str)}))
    table = pd.concat(frames, ignore_index=True)
    # verify all scored windows assigned exactly once
    scored_windows = set(grid_df.loc[grid_df["scored"], "window_start"])
    if set(assigned_scored.keys()) != scored_windows:
        missing = scored_windows - set(assigned_scored.keys())
        raise ValueError(f"unassigned scored windows: {len(missing)} e.g. {sorted(missing)[:3]}")
    meta["_summary"] = {
        "n_folds": int(len(folds)), "scored_windows_assigned": int(len(assigned_scored)),
        "val_flows_total_expected": int(folds["val_flows"].sum()),
        "fold_order": folds["fold"].astype(str).tolist(),
    }
    return table, meta


def run_fold_refit(cfg: dict, obs: pd.DataFrame, x76: np.ndarray, grid_df: pd.DataFrame,
                   frozen: pd.DataFrame, fold_table: pd.DataFrame, *, scheme: str,
                   feature_names: Sequence[str], heldout_folds: Optional[Sequence[str]] = None,
                   time_assumption: str = "minute_start", fold_meta: Optional[dict] = None,
                   include_graph_rows: bool = True,
                   manifest: Optional[pd.DataFrame] = None) -> dict:
    """Per-fold strict refit: isolate cross-fold/pending flows before stream/graph/fit,
    then recompute all statistics from each held-out fold's train partition only.

    The fold assignment defines isolated epochs, so the strict stream/exclusions are
    computed once for the fold table; each held-out fold then gets its own fit.
    No model is trained and no M3 CV is executed.
    """
    t0 = time.time()
    grid_fold = grid_with_epochs(grid_df, fold_table)
    obs_prepared = apply_time_assumption(obs, time_assumption)
    obs_flags = assign_epochs(obs_prepared, grid_fold, cfg)
    stream = stream_strict(obs_flags, grid_fold, cfg)
    features = stream["features"]
    obs_scored, scoring_report = mark_scored(obs_flags, frozen)
    scored = obs_scored["scored"].to_numpy(dtype=bool)
    folds = sorted(pd.unique(fold_table["fold"].astype(str)).tolist())
    if heldout_folds is None:
        heldout_folds = folds
    heldout_folds = [str(f) for f in heldout_folds]
    ex = exclusion_summary(obs_scored)
    sp = obs_scored["split_start"].astype(str).to_numpy()
    keep = obs_scored["strict_keep"].to_numpy(dtype=bool)
    man = manifest if manifest is not None else _load_manifest(cfg)
    dwin = dict(zip(pd.to_datetime(man["window_1min"]), man["dominant_6"].astype(str)))
    result_folds: Dict[str, Any] = {}
    for h in heldout_folds:
        train_folds = [f for f in folds if f != h]
        aux = [(str(r.session), pd.Timestamp(r.window_start)) for r in
               grid_fold[(grid_fold["scored"].astype(bool)) & (grid_fold["epoch"].astype(str) == h)].itertuples()]
        fit = strict_fit(obs_scored, features, x76, grid_fold, scored, cfg,
                         fit_epochs=train_folds, feature_names=feature_names,
                         aux_windows=aux, with_y=False)
        val_mask = scored & keep & (sp == h)
        val_rows = obs_scored.loc[val_mask]
        val_supports = {CLASSES[i]: int((val_rows["y"].to_numpy() == i).sum()) for i in range(len(CLASSES))}
        train_supports = {CLASSES[i]: int((obs_scored.loc[scored & keep & np.isin(sp, train_folds), "y"].to_numpy() == i).sum())
                          for i in range(len(CLASSES))}
        gks = fit["graph_key_sets"]
        fit_hosts, fit_svcs = set(gks["fit_hosts"]), set(gks["fit_services"])
        aux_hosts, aux_svcs = set(gks["aux_hosts"]), set(gks["aux_services"])
        val_windows = [(s, w) for s, w in gks["aux_windows"]]
        train_windows = [(s, w) for s, w in gks["fit_windows"]]
        val_dom = sorted({dwin.get(pd.Timestamp(w), "?") for s, w in val_windows})
        train_dom = sorted({dwin.get(pd.Timestamp(w), "?") for s, w in train_windows})
        train_rows = obs_scored.loc[scored & keep & np.isin(sp, train_folds)]
        train_keys = set(zip(train_rows["session"].astype(str), train_rows["record"].astype(np.int64)))
        val_keys = set(zip(val_rows["session"].astype(str), val_rows["record"].astype(np.int64)))
        val_excl = obs_scored.loc[keep & (sp == h) & (obs_scored["frozen_scored"].astype(bool)) & ~scored]
        fm = (fold_meta or {}).get(h, {}) if isinstance(fold_meta, dict) else {}
        fold_entry = {
            "heldout_fold": h, "train_folds": train_folds,
            "fit_rows": fit["fit_rows"],
            "fit_stats": {
                "temporal": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["temporal"].items()},
                "flow76": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["flow76"].items()},
                "host": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["host"].items()},
                "service": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["service"].items()},
            },
            "fit_ranges": fit["fit_ranges"],
            "fit_fingerprints": {k: v for k, v in fit["fingerprints"].items() if k.startswith(("fit_", "temporal_", "flow_", "host_", "service_"))},
            "val": {
                "fold": h, "n_scored_rows": int(val_mask.sum()),
                "n_windows": int(len(val_windows)),
                "windows_expected_table": fm.get("windows"),
                "val_flows_expected_table": fm.get("val_flows_expected"),
                "heldout_batch": fm.get("heldout_batch"),
                "heldout_dominant_class": fm.get("heldout_dominant_class"),
                "windows": [f"{s}|{w}" for s, w in val_windows],
                "class_supports": val_supports,
                "missing_classes": [c for c in CLASSES if val_supports[c] == 0],
                "frozen_scored_excluded_cross_or_pending": int(len(val_excl)),
            },
            "train_partition": {
                "n_scored_rows": int(len(train_rows)),
                "class_supports": train_supports,
                "n_windows": int(len(train_windows)),
                "sessions": sorted({s for s, w in train_windows}),
                "dominant_classes": train_dom,
            },
            "intersection": {
                "val_windows": [f"{s}|{w}" for s, w in val_windows],
                "val_sessions": sorted({s for s, w in val_windows}),
                "train_sessions": sorted({s for s, w in train_windows}),
                "sessions_shared": sorted({s for s, w in val_windows} & {s for s, w in train_windows}),
                "n_hosts_train": len(fit_hosts), "n_hosts_val": len(aux_hosts),
                "n_hosts_shared": len(fit_hosts & aux_hosts),
                "n_services_train": len(fit_svcs), "n_services_val": len(aux_svcs),
                "n_services_shared": len(fit_svcs & aux_svcs),
                "val_dominant_classes": val_dom, "train_dominant_classes": train_dom,
                "dominant_shared": sorted(set(val_dom) & set(train_dom)),
                "n_scored_flow_keys_shared": int(len(train_keys & val_keys)),
                "n_scored_windows_shared": int(len(set(train_windows) & set(val_windows))),
                "note": "Leave-one-capture-batch-out folds are time blocks within sessions; sessions/hosts/services overlap by design. Scored flow keys and windows are disjoint (0 shared). Per-fold missing classes are NA, not 0/1.",
            },
            "exclusions_for_heldout": {
                "by_reason_scored_keys": {r: int((ex["table"]["frozen_scored"].astype(bool) & (ex["table"]["exclusion_reason"] == r) & (ex["table"]["split_start"].astype(str) == h)).sum()) for r in EXCLUSION_REASONS},
            },
        }
        if include_graph_rows:
            fold_entry["graph_rows_fit"] = fit["graph_rows_fit"]
            fold_entry["graph_rows_aux"] = fit["graph_rows_aux"]
        result_folds[h] = fold_entry
    # global stream/exclusion summary for this fold assignment
    res = {
        "scheme": scheme,
        "description": (fold_meta or {}).get("description", ""),
        "n_folds": int(len(folds)),
        "folds": folds,
        "heldout_folds_run": heldout_folds,
        "strict_stream": {
            "n_kept": int(stream["n_kept"]),
            "n_excluded": int((~obs_scored["strict_keep"].astype(bool)).sum()),
            "by_reason_all": ex["summary"]["by_reason_all"],
            "by_reason_scored_keys": ex["summary"]["by_reason_scored_keys"],
            "by_reason_canonical": ex["summary"]["by_reason_canonical"],
            "crosstab_start_avail_all": ex["summary"]["crosstab_start_avail_all"],
            "crosstab_start_avail_canonical": ex["summary"]["crosstab_start_avail_canonical"],
            "crosstab_start_avail_scored_keys": ex["summary"]["crosstab_start_avail_scored_keys"],
        },
        "scored_rows_after_isolation": int(scored.sum()),
        "fold_results": result_folds,
        "fold_meta": {k: v for k, v in (fold_meta or {}).items() if k != "_summary"},
        "fold_meta_summary": (fold_meta or {}).get("_summary"),
        "elapsed_s": round(time.time() - t0, 2),
        "note": "Per-fold refit only; no model training, no M3 CV execution. Each fold is an isolated epoch: cross-fold and pending flows are excluded before stream/graph/fit; history resets at fold boundaries.",
    }
    return res


# ---------------------------------------------------------------------------
# Perturbation + label permutation helpers
# ---------------------------------------------------------------------------
def permute_labels_cycle5(obs: pd.DataFrame, mask: Optional[np.ndarray] = None,
                          shift: int = 1) -> Tuple[pd.DataFrame, dict]:
    """Deterministic class rotation of scoring labels at the raw-observation layer.

    Bijective on the 5 target classes; out-of-scope / invalid rows unchanged.
    label_valid / label_status / label_conflict masks are preserved by construction
    (duplicate groups receive the same rotation).
    """
    out = obs.copy()
    y = out["y"].to_numpy(dtype=np.int64)
    valid = out["label_valid"].astype(bool).to_numpy() & np.isin(y, np.arange(len(CLASSES)))
    sel = valid if mask is None else (valid & np.asarray(mask, dtype=bool))
    y_new = y.copy()
    y_new[sel] = (y_new[sel] + int(shift)) % len(CLASSES)
    out["y"] = y_new.astype(np.int8)
    raw_new = out["raw_label"].astype(object).to_numpy().copy()
    l7_new = out["label7"].astype(object).to_numpy().copy()
    for i in np.flatnonzero(sel):
        c = CLASSES[int(y_new[i])]
        raw_new[i] = _RAW_LABEL_FOR_CLASS[c]
        l7_new[i] = _LABEL7_FOR_CLASS[c]
    out["raw_label"] = raw_new
    out["label7"] = l7_new
    rep = {
        "rows_changed": int(sel.sum()),
        "y_before_sha256": sha256_array(y),
        "y_after_sha256": sha256_array(y_new),
        "label_valid_changed": int((out["label_valid"].astype(bool).to_numpy() != obs["label_valid"].astype(bool).to_numpy()).sum()),
        "label_conflict_changed": int((out["label_conflict"].astype(bool).to_numpy() != obs["label_conflict"].astype(bool).to_numpy()).sum()),
        "label_status_changed": int((out["label_status"].astype(str).to_numpy() != obs["label_status"].astype(str).to_numpy()).sum()),
        "scored_mask_unchanged": bool(np.array_equal(
            (obs["scorable"].astype(bool) & obs["canonical"].astype(bool)).to_numpy(),
            (out["scorable"].astype(bool) & out["canonical"].astype(bool)).to_numpy())),
        "y_distribution_after": {CLASSES[i]: int((y_new == i).sum()) for i in range(len(CLASSES))} if False else None,
    }
    rep["y_distribution_after"] = {CLASSES[i]: int((y_new == i).sum()) for i in range(len(CLASSES))}
    rep["y_distribution_before"] = {CLASSES[i]: int((y == i).sum()) for i in range(len(CLASSES))}
    return out, rep


def perturb_non_train(obs: pd.DataFrame, x76: np.ndarray, scored: np.ndarray,
                      split_start: np.ndarray, strict_keep: np.ndarray,
                      feature_names: Sequence[str], *, time_assumption: str = "minute_start",
                      seed: int = 109) -> Tuple[pd.DataFrame, np.ndarray, dict]:
    """Deterministic perturbation of validation / test / excluded rows.

    Rows in the strict training context (strict_keep AND start epoch == train) are
    never touched.  Everything else (val/test kept rows, all excluded rows, and
    val/test context-only rows) gets:
      * non-timing flow76 numeric features x -> x*1.5 + 7.25 (finite values only; NaN kept)
      * endpoints src/dst/port/proto/service changed deterministically
      * labels rotated by one class (valid rows only) -- optional component, included
    Timing fields (timestamps, duration_us, flow_start_window, avail_window, split_*)
    are NOT changed, so availability/split/exclusion decisions remain the base ones.
    "Flow Duration" is a timing field and is kept fixed; all other 75 numeric
    features are perturbed.  This is the pre-registered interpretation: timing is
    protocol metadata, numeric features/endpoints/labels are the perturbed payload.
    """
    obs = obs.reset_index(drop=True)
    x = np.asarray(x76, dtype=np.float64).copy()
    train_context = np.asarray(strict_keep, dtype=bool) & (np.asarray(split_start).astype(str) == "train")
    mask = ~train_context
    dur_idx = [i for i, c in enumerate(feature_names) if c == "Flow Duration"]
    assert dur_idx == [0], f"unexpected Flow Duration index {dur_idx}"
    feat_idx = [i for i in range(len(feature_names)) if i != 0]
    sub = x[np.ix_(mask, feat_idx)]
    fin = np.isfinite(sub)
    x[np.ix_(mask, feat_idx)] = np.where(fin, sub * 1.5 + 7.25, sub)
    out = obs.copy()
    src = out["src"].astype(str).to_numpy().copy()
    dst = out["dst"].astype(str).to_numpy().copy()
    port = out["port"].to_numpy(dtype=np.int64).copy()
    proto = out["proto"].to_numpy(dtype=np.int64).copy()
    # swap source/destination roles and prefix, so window graph edge indices also change
    src_old, dst_old = src.copy(), dst.copy()
    src[mask] = "q_" + dst_old[mask]
    dst[mask] = "p_" + src_old[mask]
    port[mask] = np.where(port[mask] >= 0, port[mask] + 1000, port[mask])
    proto[mask] = np.where(proto[mask] != 17, 17, 6)
    out["src"] = src
    out["dst"] = dst
    out["port"] = port
    out["proto"] = proto
    out["service"] = [f"{int(p)}|{int(q)}" for p, q in zip(port, proto)]
    lab_mask = mask & out["label_valid"].astype(bool).to_numpy()
    out, lab_rep = permute_labels_cycle5(out, mask=lab_mask)
    rep = {
        "n_rows_perturbed": int(mask.sum()),
        "n_rows_untouched": int((~mask).sum()),
        "train_context_rows_untouched": int(train_context.sum()),
        "feature_columns_perturbed": int(len(feat_idx)),
        "duration_column_fixed": feature_names[0],
        "n_finite_feature_values_changed": int(fin.sum()),
        "n_endpoints_changed": int(mask.sum()),
        "n_labels_changed": int(lab_rep["rows_changed"]),
        "labels": lab_rep,
        "transform": "x -> 1.5*x + 7.25 for finite non-timing flow76 values; src/dst roles swapped with p_/q_ prefix; port+1000 if >=0; proto 17<->6; labels rotate +1 class (valid rows only)",
        "timing_unchanged": True,
        "mask_scope": "all rows not in (strict_keep AND start epoch == train): val/test kept rows, all excluded rows, val/test context rows",
    }
    return out, x.astype(np.float32), rep


# ---------------------------------------------------------------------------
# CLI (for p2-time and ad-hoc strict runs)
# ---------------------------------------------------------------------------
def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P2 strict online isolation analysis (no training)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--time-assumption", default="minute_start", choices=sorted(TIME_ASSUMPTIONS_US))
    ap.add_argument("--out-dir", default=None, help="write outputs here (refuses overwrite); default: no writes")
    ap.add_argument("--fold-spec", default=None, choices=["grouped_2fold", "m1_cv_batch"],
                    help="if given, also run per-fold refit for this fold table (no training)")
    ap.add_argument("--write-features", action="store_true", help="save raw history features for all observations")
    ap.add_argument("--align-session", default=None, help="run batch-vs-streaming replay check on this session short name")
    args = ap.parse_args(argv)
    cfg = _load_build_stream_config(args.config)
    if args.out_dir:
        out = Path(args.out_dir).resolve()
        if out.exists():
            print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
            return 2
        out.mkdir(parents=True)
    else:
        out = None
    t0 = time.time()
    raw = None
    try:
        from scripts.p2.raw_observations import load_raw_observations
        raw = load_raw_observations(cfg)
    except Exception as exc:  # pragma: no cover - dev fallback
        if out is not None:
            write_json(out / "raw_layer_error.json", {"error": repr(exc), "time": now_iso()})
        raise
    res = analyze_strict(cfg, raw=raw, time_assumption=args.time_assumption,
                         collect_features=bool(args.write_features or args.fold_spec),
                         return_obs=False, align_session=args.align_session)
    fit = res["fit"]
    fit_json = {
        "feature_version": res["feature_version"],
        "time_assumption": res["time_assumption"],
        "time_offset_us": res["time_offset_us"],
        "fit_epochs": res["fit_epochs"],
        "fit_rows": fit["fit_rows"],
        "temporal": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["temporal"].items()},
        "flow76": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["flow76"].items()},
        "host": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["host"].items()},
        "service": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["service"].items()},
        "fit_ranges": fit["fit_ranges"],
        "fingerprints": fit["fingerprints"],
    }
    summary = {
        "feature_version": res["feature_version"],
        "time_assumption": res["time_assumption"],
        "time_offset_us": res["time_offset_us"],
        "elapsed_s": round(time.time() - t0, 1),
        "sample_counts": res["sample_counts"],
        "exclusions": res["exclusions"]["summary"],
        "fit": fit_json,
        "alignment": res["stream"]["alignment"],
        "stream_input_columns": res["stream"]["input_columns"],
        "raw_summary": res.get("raw_summary"),
    }
    if out is not None:
        write_json(out / "strict_analysis.json", summary)
        np.savez(out / "strict_fit_stats.npz",
                 temporal_mean=fit["temporal"]["mean"], temporal_scale=fit["temporal"]["scale"],
                 flow_median=fit["flow76"]["median"], flow_mean=fit["flow76"]["mean"],
                 flow_scale=fit["flow76"]["scale"], flow_fallback=fit["flow76"]["fallback"],
                 host_mean=fit["host"]["mean"], host_scale=fit["host"]["scale"],
                 service_mean=fit["service"]["mean"], service_scale=fit["service"]["scale"])
        if args.write_features:
            payload = res["feature_payload"]
            np.savez_compressed(out / "strict_features.npz",
                                row_id=payload["row_id"], session=payload["session"].astype("U16"),
                                record=payload["record"], split_start=payload["split_start"].astype("U16"),
                                split_avail=payload["split_avail"].astype("U16"),
                                strict_keep=payload["strict_keep"], features=payload["features"])
        if args.fold_spec:
            grid = res["grid_df"]
            obs = raw["observations"].reset_index(drop=True)
            frozen = load_frozen_scoring(cfg)
            if args.fold_spec == "grouped_2fold":
                ftab = grouped_2fold_table(grid)
                fmeta = {"description": cfg["fold_specs"]["grouped_2fold"]["description"]}
            else:
                ftab, fmeta = m1_cv_fold_table(cfg, grid)
            fg = run_fold_refit(cfg, obs, raw["x76"], grid, frozen, ftab, scheme=args.fold_spec,
                                feature_names=raw["features76"], fold_meta=fmeta,
                                time_assumption=args.time_assumption)
            write_json(out / "fold_isolation.json", fg)
        print(json.dumps({"out": str(out), "elapsed_s": summary["elapsed_s"],
                          "scored_strict": res["sample_counts"]["scored_strict"]["by_split"]}, ensure_ascii=False))
    else:
        print(json.dumps({"scored_strict": res["sample_counts"]["scored_strict"]["by_split"],
                          "fit_rows": fit["fit_rows"], "elapsed_s": summary["elapsed_s"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
