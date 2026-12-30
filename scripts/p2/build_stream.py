#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M2: label-free causal full-grid history features (CICIDS2017).

Core implementation shared by offline rebuild, training-cache generation and
streaming replay.  See configs/p2/features.yaml and docs/P2-... (187-line guide,
sha256 a4926a5b...).

Highlights
----------
* Full 1-minute grid per capture session, including normal/empty/pending/error
  states.  Labels never enter window construction, history reset, or features.
* History features are read from previous visible windows, then the current
  window updates the state (read -> predict -> update).
* Two availability modes:
    - offline_full_flow: legacy-compatible, flow assigned to its start window
      (uses end-of-flow totals at start; flagged backfilled when unavailable at
      the window cutoff).  Used for same-scored-sample old-vs-new diffs.
    - online_complete_only: causal; a flow becomes visible in the first window
      whose cutoff >= flow_end.  In-flight flows are counted but not represented
      with prefix statistics (CICIDS2017 has no partial-flow snapshots).
* Fit scope: log1p/z-score statistics fitted on the 135 train scored windows only;
  full-train-epoch alternative recorded separately.  No val/test rows enter fit.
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
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_CONFIG = ROOT / "configs/p2/features.yaml"

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
ATTACK_CLASSES = ["Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]

TCOLS = [
    "ss_prev15_count", "ss_prev15_windows", "ss_prev60_count", "ss_prev60_windows",
    "ss_last_gap", "ss_streak", "ss_gap_cv",
    "ds_prev15_count", "ds_prev15_windows", "ds_prev60_count", "ds_prev60_windows",
    "ds_last_gap", "ds_streak", "ds_prev15_extra_sum", "ds_gap_cv",
    "sd_prev15_count", "sd_prev15_windows", "sd_prev60_count", "sd_prev60_windows",
    "sd_last_gap", "sd_streak", "sh_prev15_windows", "sh_prev60_windows",
]
TCOLS_INT = [c for c in TCOLS if not c.endswith("gap_cv")]
TCOLS_FLOAT = [c for c in TCOLS if c.endswith("gap_cv")]
LOG_COLS = [
    c for c in TCOLS
    if any(k in c for k in ("count", "windows", "extra_sum", "streak"))
]
PREFIX_COLS = OrderedDict([
    ("ss", ["ss_prev15_count", "ss_prev15_windows", "ss_prev60_count", "ss_prev60_windows",
            "ss_last_gap", "ss_streak", "ss_gap_cv"]),
    ("ds", ["ds_prev15_count", "ds_prev15_windows", "ds_prev60_count", "ds_prev60_windows",
            "ds_last_gap", "ds_streak", "ds_prev15_extra_sum", "ds_gap_cv"]),
    ("sd", ["sd_prev15_count", "sd_prev15_windows", "sd_prev60_count", "sd_prev60_windows",
            "sd_last_gap", "sd_streak"]),
    ("sh", ["sh_prev15_windows", "sh_prev60_windows"]),
])
PREFIX_KEYS = {
    "ss": ["src", "service"],
    "ds": ["dst", "service"],
    "sd": ["src", "dst"],
    "sh": ["src"],
}
PREFIX_EXTRA = {"ss": None, "ds": "extra", "sd": None, "sh": None}
PREFIX_CV = {"ss": True, "ds": True, "sd": False, "sh": False}
LOG1P_INDICES = np.array([TCOLS.index(c) for c in LOG_COLS], dtype=np.int64)

SESSION_SHORT = {
    "Tuesday-WorkingHours.pcap_ISCX.csv": "Tue",
    "Wednesday-workingHours.pcap_ISCX.csv": "Wed",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "ThuAM",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "FriPortScan",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "FriDDoS",
}


def sha256_file(path: Union[Path, str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_config(path: Union[Path, str] = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ts_to_minute(ts: Any) -> int:
    """Minute index since epoch (naive timestamps interpreted as UTC-naive wall time)."""
    if isinstance(ts, (int, np.integer)):
        return int(ts)
    return int(pd.Timestamp(ts).value // 60_000_000_000)


def series_to_minute(s: pd.Series) -> np.ndarray:
    return (pd.to_datetime(s).astype("datetime64[ns]").astype("int64") // 60_000_000_000).astype("int64").to_numpy()


# ---------------------------------------------------------------------------
# Label-free causal history stream (shared by offline batch and replay)
# ---------------------------------------------------------------------------
class FeatureStream:
    """Single shared implementation of the 23 causal history features.

    Caller feeds every grid window in time order (including empty windows) with
    the flows visible at that window's cutoff.  Features for a window are computed
    from the state *before* that window updates it.
    """

    def __init__(self, timeout_min: int = 5):
        self.timeout_min = int(timeout_min)
        self.state: Optional[Dict[str, Dict[tuple, list]]] = None
        self.last_t: Optional[int] = None
        self.last_session: Optional[Any] = None
        self.last_split: Optional[Any] = None
        self.last_reset_group: Optional[Any] = None
        self.segment_id = 0
        self.segment_start_t: Optional[int] = None
        self.n_windows_seen = 0
        self.last_reset_reason: Optional[str] = None

    def _new_state(self) -> None:
        self.state = {p: {} for p in PREFIX_COLS}
        self.segment_id += 1
        self.segment_start_t = None
        self.n_windows_seen = 0

    def reset(self, reason: str = "manual", session=None, split=None, reset_group=None) -> None:
        self._new_state()
        self.last_session = session
        self.last_split = split
        self.last_reset_group = reset_group
        self.last_reset_reason = reason

    def _history_values(self, prefix: str, key: tuple, t: int, n: float, extra: float,
                        with_extra: bool, with_cv: bool) -> List[float]:
        st = self.state[prefix].get(key)
        if st is None:
            times, counts, extras, last6, last_streak = [], [], [], [], 0
            # defaults, matching history_features for the first observed row of a key
            p15 = w15 = p60 = w60 = 0.0
            last_gap = 61.0
            streak = 0.0
            extra_sum = 0.0
            cv = 0.0
        else:
            times, counts, extras, last6, last_streak = st
            # keep prior rows within the long lookback (60 minutes)
            cutoff60 = t - 60
            drop = 0
            while drop < len(times) and times[drop] < cutoff60:
                drop += 1
            if drop:
                del times[:drop]
                del counts[:drop]
                if extras:
                    del extras[:drop]
            p15 = w15 = p60 = w60 = 0.0
            extra_sum = 0.0
            cutoff15 = t - 15
            for idx, tt in enumerate(times):
                c = counts[idx]
                if tt >= cutoff15:
                    p15 += c
                    w15 += 1.0
                    if with_extra:
                        extra_sum += extras[idx]
                p60 += c
                w60 += 1.0
            last_gap = 61.0
            streak = 0.0
            if last6:
                gap = t - last6[-1]
                last_gap = float(min(gap, 61))
                if gap == 1:
                    streak = float(last_streak + 1)
            cv = 0.0
            if with_cv and len(last6) >= 2:
                recent = np.asarray(last6[-5:] + [t], dtype=np.int64)
                gaps = np.diff(recent).astype(np.float32)
                mean = float(gaps.mean())
                if mean > 0:
                    cv = float(gaps.std() / mean)
        vals = [p15, w15, p60, w60, last_gap, streak]
        if with_extra:
            vals.append(extra_sum)
        if with_cv:
            vals.append(cv)
        # update state after computing this row's features
        if st is None:
            st = [[], [], [], [], 0]
            self.state[prefix][key] = st
        times, counts, extras, last6, _ = st
        times.append(t)
        counts.append(float(n))
        extras.append(float(extra) if with_extra else 0.0)
        last6.append(t)
        if len(last6) > 6:
            del last6[:-6]
        st[4] = int(streak)
        return vals

    def process_window(self, window_start: Any, flows: pd.DataFrame, *, session=None, split=None,
                       reset_group=None, force_reset: Optional[str] = None) -> Tuple[pd.DataFrame, dict]:
        t = ts_to_minute(window_start)
        reason = None
        if self.state is None:
            self._new_state()
            self.last_session, self.last_split, self.last_reset_group = session, split, reset_group
            reason = "init"
        elif force_reset:
            self._new_state()
            self.last_session, self.last_split, self.last_reset_group = session, split, reset_group
            reason = str(force_reset)
        else:
            if session is not None and self.last_session is not None and session != self.last_session:
                reason = "session"
            elif split is not None and self.last_split is not None and split != self.last_split:
                reason = "split"
            elif (reset_group is not None and self.last_reset_group is not None
                  and reset_group != self.last_reset_group):
                reason = "dominant"
            elif self.last_t is not None and (t - self.last_t) > self.timeout_min:
                reason = "timeout"
            if reason:
                self._new_state()
                self.last_session, self.last_split, self.last_reset_group = session, split, reset_group
            else:
                if session is not None:
                    self.last_session = session
                if split is not None:
                    self.last_split = split
                if reset_group is not None:
                    self.last_reset_group = reset_group
        if reason:
            self.segment_start_t = t
        n = len(flows)
        out = np.zeros((n, len(TCOLS)), dtype=np.float64)
        if n:
            f = flows[["src", "dst", "service"]].reset_index(drop=True)
            keys = f["src"], f["dst"], f["service"]
            tabs = {
                "ss": f.groupby(["src", "service"], sort=False).size().rename("n").reset_index(),
                "ds": f.groupby(["dst", "service"], sort=False)
                      .agg(n=("src", "size"), extra=("src", "nunique")).reset_index(),
                "sd": f.groupby(["src", "dst"], sort=False).size().rename("n").reset_index(),
                "sh": f.groupby(["src"], sort=False).size().rename("n").reset_index(),
            }
            for prefix in PREFIX_COLS:
                tab = tabs[prefix]
                key_cols = PREFIX_KEYS[prefix]
                cols = PREFIX_COLS[prefix]
                with_extra = PREFIX_EXTRA[prefix] is not None
                with_cv = PREFIX_CV[prefix]
                ktuples = list(tab[key_cols].itertuples(index=False, name=None))
                nvals = tab["n"].to_numpy(dtype=np.float64)
                extras = tab["extra"].to_numpy(dtype=np.float64) if with_extra else None
                fv = np.zeros((len(tab), len(cols)), dtype=np.float64)
                for i, key in enumerate(ktuples):
                    vals = self._history_values(
                        prefix, tuple(key), t, nvals[i],
                        extras[i] if with_extra else 0.0, with_extra, with_cv,
                    )
                    if prefix == "sh":
                        vals = [vals[1], vals[3]]  # only prev15_windows, prev60_windows
                    fv[i, :] = vals
                feat = pd.DataFrame(fv, columns=cols)
                for j, kc in enumerate(key_cols):
                    feat[kc] = [k[j] for k in ktuples]
                merged = f.merge(feat, on=key_cols, how="left", validate="many_to_one", sort=False)
                if len(merged) != n:
                    raise RuntimeError("history merge changed row count")
                idxs = [TCOLS.index(c) for c in cols]
                out[:, idxs] = merged[cols].to_numpy(dtype=np.float64)
        self.last_t = t
        self.n_windows_seen += 1
        hist_steps = self.n_windows_seen - 1
        hist_span = 0 if self.segment_start_t is None else t - self.segment_start_t
        meta = {
            "window_start": pd.Timestamp(window_start),
            "session": session,
            "split": split,
            "reset": bool(reason),
            "reset_reason": reason or "none",
            "segment_id": int(self.segment_id),
            "history_available_steps": int(hist_steps),
            "history_span_min": int(hist_span),
            "n_visible": int(n),
        }
        return pd.DataFrame(out.astype(np.float32), columns=TCOLS), meta


def _stream_grid_map(grid: Sequence[pd.Timestamp]) -> Dict[pd.Timestamp, int]:
    return {pd.Timestamp(w): i for i, w in enumerate(grid)}


def run_stream(
    flows: pd.DataFrame,
    grid: Sequence[pd.Timestamp],
    *,
    session: str,
    mode: str = "offline",
    split_by_window: Optional[Dict[pd.Timestamp, Any]] = None,
    dominant_by_window: Optional[Dict[pd.Timestamp, Any]] = None,
    timeout_min: int = 5,
    row_id_col: str = "row_id",
    visibility_col: Optional[str] = None,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Run the shared FeatureStream over a full grid for one session.

    `flows` must contain row_id, flow_start_window, avail_window, src, dst, service.
    Returns features (n_flows x 23 float32; NaN when a flow is not visible in the
    grid, e.g. online pending beyond session end) and per-window metadata.
    """
    grid = [pd.Timestamp(w) for w in grid]
    if len(grid) and any(grid[i] >= grid[i + 1] for i in range(len(grid) - 1)):
        raise ValueError("grid must be strictly increasing")
    if mode not in ("offline", "online"):
        raise ValueError("mode must be offline or online")
    vis_col = visibility_col or ("flow_start_window" if mode == "offline" else "avail_window")
    g_vals = np.array([ts_to_minute(w) for w in grid], dtype=np.int64)
    g_pos = pd.Series(np.arange(len(grid), dtype=np.int64), index=g_vals)
    flows = flows.reset_index(drop=True)
    vis_vals = series_to_minute(flows[vis_col])
    pos = g_pos.reindex(vis_vals).to_numpy()
    pos_int = np.full(len(flows), -1, dtype=np.int64)
    valid = ~pd.isna(pos)
    pos_int[valid] = pos[valid].astype(np.int64)
    order = np.argsort(pos_int, kind="stable")
    sorted_pos = pos_int[order]
    starts = np.searchsorted(sorted_pos, np.arange(len(grid), dtype=np.int64), side="left")
    ends = np.searchsorted(sorted_pos, np.arange(len(grid), dtype=np.int64), side="right")
    feats = np.full((len(flows), len(TCOLS)), np.nan, dtype=np.float32)
    stream = FeatureStream(timeout_min=timeout_min)
    metas = []
    for k, w in enumerate(grid):
        idx = order[starts[k]:ends[k]]
        sub = flows.iloc[idx][["src", "dst", "service"]]
        split = None if split_by_window is None else split_by_window.get(w)
        reset_group = None if dominant_by_window is None else dominant_by_window.get(w)
        out, meta = stream.process_window(w, sub, session=session, split=split,
                                          reset_group=reset_group)
        if len(idx):
            # output rows stay aligned to the input frame's row positions
            feats[idx] = out.to_numpy(dtype=np.float32)
        metas.append(meta)
    meta_df = pd.DataFrame(metas)
    return feats, meta_df


def replay_windows(
    flows: pd.DataFrame,
    grid: Sequence[pd.Timestamp],
    *,
    session: str,
    mode: str = "offline",
    split_by_window: Optional[Dict[pd.Timestamp, Any]] = None,
    dominant_by_window: Optional[Dict[pd.Timestamp, Any]] = None,
    timeout_min: int = 5,
    row_id_col: str = "row_id",
    visibility_col: Optional[str] = None,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Streaming replay path: consume flows in chronological visibility order with a
    moving cursor, then feed the same FeatureStream.  Independent of the batch
    group-by lookup in run_stream, so alignment by key is a real check."""
    grid = [pd.Timestamp(w) for w in grid]
    vis_col = visibility_col or ("flow_start_window" if mode == "offline" else "avail_window")
    flows = flows.reset_index(drop=True)
    vis_vals = series_to_minute(flows[vis_col])
    order = np.argsort(vis_vals, kind="stable")
    sorted_vals = vis_vals[order]
    feats = np.full((len(flows), len(TCOLS)), np.nan, dtype=np.float32)
    stream = FeatureStream(timeout_min=timeout_min)
    metas = []
    ptr = 0
    total = len(order)
    for w in grid:
        t = ts_to_minute(w)
        # consume every flow with visibility minute <= current window minute
        start_ptr = ptr
        while ptr < total and sorted_vals[ptr] <= t:
            ptr += 1
        idx = order[start_ptr:ptr] if ptr > start_ptr else np.array([], dtype=np.int64)
        sub = flows.iloc[idx][["src", "dst", "service"]]
        split = None if split_by_window is None else split_by_window.get(w)
        reset_group = None if dominant_by_window is None else dominant_by_window.get(w)
        out, meta = stream.process_window(w, sub, session=session, split=split,
                                          reset_group=reset_group)
        if len(idx):
            feats[idx] = out.to_numpy(dtype=np.float32)
        metas.append(meta)
    return feats, pd.DataFrame(metas)


# ---------------------------------------------------------------------------
# Preprocessing helpers (shared)
# ---------------------------------------------------------------------------
def standardize_temporal(raw: np.ndarray, train_mask: np.ndarray, mean: Optional[np.ndarray] = None,
                         scale: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """log1p(LOG columns) + z-score fitted on train_mask rows only; clip +-20."""
    x = np.asarray(raw, dtype=np.float64).copy()
    if not np.isfinite(x).all():
        raise ValueError("history raw features contain non-finite values")
    x[:, LOG1P_INDICES] = np.log1p(np.maximum(x[:, LOG1P_INDICES], 0.0))
    fit = x[train_mask]
    if len(fit) == 0:
        raise ValueError("empty train fit set")
    if mean is None:
        mean = fit.mean(axis=0, dtype=np.float64)
    if scale is None:
        scale = fit.std(axis=0, dtype=np.float64)
        scale[scale < 1e-6] = 1.0
    out = ((x - mean) / scale).astype(np.float32)
    np.clip(out, -20.0, 20.0, out=out)
    return out, mean, scale, int(len(fit))


def fit_temporal_stats(raw: np.ndarray, train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    x = np.asarray(raw, dtype=np.float64).copy()
    x[:, LOG1P_INDICES] = np.log1p(np.maximum(x[:, LOG1P_INDICES], 0.0))
    fit = x[train_mask]
    if len(fit) == 0:
        raise ValueError("empty train fit set")
    mean = fit.mean(axis=0, dtype=np.float64)
    scale = fit.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1.0
    return mean, scale, int(len(fit))


def correct_raw_time(raw_ts: pd.Series, cfg: dict) -> Tuple[pd.Series, pd.Series]:
    cutoff = int(cfg["clock"]["shift_cutoff_hour"])
    hours = int(cfg["clock"]["shift_hours"])
    offset = pd.Series(np.where(raw_ts.dt.hour < cutoff, hours, 0), index=raw_ts.index).astype("int64")
    corrected = raw_ts + pd.to_timedelta(offset, unit="h")
    return corrected, offset


def compute_availability(flow_start: pd.Series, duration_us: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return (flow_end, avail_window, valid_duration)."""
    dur = pd.to_numeric(duration_us, errors="coerce")
    valid = np.isfinite(dur.to_numpy()) & (dur.to_numpy() >= 0)
    flow_start = pd.to_datetime(flow_start).astype("datetime64[ns]")
    flow_end = flow_start + pd.to_timedelta(dur.fillna(0.0), unit="us")
    start_win = flow_start.dt.floor("min")
    end_floor = flow_end.dt.floor("min")
    avail = end_floor.where(flow_end > end_floor, end_floor - pd.Timedelta(minutes=1))
    avail = avail.where(avail >= start_win, start_win)
    return flow_end, avail, pd.Series(valid, index=flow_start.index)


def read_raw_sessions(cfg: dict, manifest: pd.DataFrame, *, feature_cols: Sequence[str]) -> dict:
    """Read all five capture sessions from raw extracted CSVs with old-compatible dedup.

    Returns flows (metadata + feature matrix), vocab, per-file stats and errors.
    Labels are kept only as audit/scoring columns; they are never passed into the
    online stream.
    """
    raw_dir = ROOT / cfg["inputs"]["raw_dir"]
    sessions = list(cfg["inputs"]["sessions"])
    label_map = pd.read_csv(ROOT / cfg["inputs"]["label_mapping"])
    label_map = label_map.set_index(label_map.columns[0])[label_map.columns[1]].to_dict()
    frames = []
    x_parts = []
    per_file = []
    for sess in sessions:
        path = raw_dir / sess
        if not path.exists():
            raise FileNotFoundError(path)
        t0 = time.time()
        chunk_frames = []
        meta_cols = ["Flow ID", "Source IP", "Destination IP", "Destination Port", "Protocol",
                     "Timestamp", "Flow Duration", "Label"]
        needed = list(dict.fromkeys(meta_cols + list(feature_cols)))
        expected_start = 0
        n_raw_rows = 0
        for chunk in pd.read_csv(path, encoding="latin-1", chunksize=100000, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            n_chunk = len(chunk)
            n_raw_rows += n_chunk
            if n_chunk == 0:
                continue
            if int(chunk.index[0]) != expected_start:
                chunk.index = np.arange(expected_start, expected_start + n_chunk, dtype=np.int64)
            expected_start += n_chunk
            # Drop rows missing Flow ID/Label (old behavior) and duplicate header col.
            chunk = chunk.dropna(subset=["Flow ID", "Label"]).drop(columns=["Fwd Header Length.1"], errors="ignore")
            if chunk.empty:
                continue
            # Old drop_duplicates() acted on all remaining raw columns, before column selection.
            hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
            keep = chunk[needed].copy()
            keep["record"] = chunk.index.astype("int64") + 2
            keep["_rowhash"] = hashes
            chunk_frames.append(keep)
        df = pd.concat(chunk_frames, ignore_index=True)
        n_before_dedup = len(df)
        df = df.drop_duplicates(subset=["_rowhash"], keep="first").reset_index(drop=True)
        n_dropped_dup = n_before_dedup - len(df)
        # Parse timestamps and timing.
        raw_ts = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True)
        corrected, offset = correct_raw_time(raw_ts, cfg)
        df["raw_start"] = raw_ts
        df["flow_start"] = corrected
        df["offset_hours"] = offset.astype("int16")
        df["flow_start_window"] = corrected.dt.floor("min")
        dur = pd.to_numeric(df["Flow Duration"], errors="coerce")
        # CICFlowMeter emits -1 us as a sentinel in a few rows; treat it as a
        # zero-duration flow at its start (availability at start window) and flag it.
        neg_dur = np.isfinite(dur.to_numpy()) & (dur.to_numpy() < 0)
        flow_end, avail, valid_dur = compute_availability(corrected, dur.clip(lower=0))
        df["duration_us"] = dur.astype("float64")
        df["duration_negative_sentinel"] = neg_dur
        df["flow_end"] = flow_end
        df["avail_window"] = avail
        df["valid_duration"] = valid_dur.to_numpy()
        # Labels: normalize raw label and map to label7 (mapping is audit/scoring only).
        raw_label = (df["Label"].astype(str).str.strip()
                     .str.replace("\x96", "-", regex=False).str.replace("–", "-", regex=False))
        df["raw_label"] = raw_label
        df["label7"] = raw_label.map(label_map)
        # old 5-class mapping merges DoS and DDoS into DoS/DDoS; Botnet/Other are out of scope (-1)
        y_label = df["label7"].replace({"DoS": "DoS/DDoS", "DDoS": "DoS/DDoS"})
        df["y"] = y_label.map(CLASS_TO_ID).fillna(-1).astype("int8")
        # Endpoint / service columns.
        src = df["Source IP"].astype(str).str.strip()
        dst = df["Destination IP"].astype(str).str.strip()
        port = pd.to_numeric(df["Destination Port"], errors="coerce")
        proto = pd.to_numeric(df["Protocol"], errors="coerce")
        valid_topo = (port.notna() & proto.notna() & src.ne("") & dst.ne("")
                      & src.ne("nan") & dst.ne("nan"))
        df["port"] = port.fillna(-1).astype("int32")
        df["proto"] = proto.fillna(-1).astype("int16")
        df["src"] = src
        df["dst"] = dst
        df["service"] = df["port"].astype(str) + "|" + df["proto"].astype(str)
        df["valid_topo"] = valid_topo.to_numpy()
        # Feature matrix (raw float32; non-finite preserved for missingness audit).
        feat_df = df[list(feature_cols)]
        try:
            x = feat_df.to_numpy(dtype=np.float32)
        except (ValueError, TypeError):
            x = feat_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        df["session"] = SESSION_SHORT[sess]
        df["file"] = sess
        df["valid"] = (df["valid_duration"].to_numpy() & df["valid_topo"].to_numpy()
                       & df["flow_start"].notna().to_numpy())
        n_invalid = int((~df["valid"]).sum())
        kept = df[["record", "raw_start", "flow_start", "flow_end", "offset_hours", "duration_us",
                   "duration_negative_sentinel", "flow_start_window", "avail_window",
                   "valid_duration", "valid_topo", "valid",
                   "src", "dst", "port", "proto", "service", "raw_label", "label7", "y",
                   "session", "file"]].copy()
        frames.append(kept)
        x_parts.append(x)
        per_file.append({
            "file": sess, "session": SESSION_SHORT[sess], "raw_rows": n_raw_rows,
            "rows_after_filter": n_before_dedup, "duplicates_dropped": n_dropped_dup,
            "rows_kept": len(df), "invalid_rows": n_invalid,
            "negative_duration_sentinels": int(neg_dur.sum()),
            "raw_min": str(raw_ts.min()), "raw_max": str(raw_ts.max()),
            "corrected_min": str(corrected.min()), "corrected_max": str(corrected.max()),
            "grid_min": str(df["flow_start_window"].min()), "grid_max": str(df["flow_start_window"].max()),
            "elapsed_s": round(time.time() - t0, 2),
        })
        print(f"[read] {sess}: kept={len(df)} invalid={n_invalid} "
              f"span={df.flow_start_window.min()}..{df.flow_start_window.max()} "
              f"({round(time.time()-t0,1)}s)", flush=True)

    flows = pd.concat(frames, ignore_index=True)
    x76 = np.concatenate(x_parts, axis=0) if x_parts else np.zeros((0, len(feature_cols)), dtype=np.float32)
    assert len(flows) == x76.shape[0]
    # Global vocabularies (deterministic sorted categories) for fast stream keys.
    for col, code in (("src", "src_code"), ("dst", "dst_code"), ("service", "svc_code")):
        cat = pd.Categorical(flows[col])
        flows[code] = cat.codes.astype("int32")
    vocab = {
        "src": pd.Categorical(flows["src"]).categories.tolist(),
        "dst": pd.Categorical(flows["dst"]).categories.tolist(),
        "service": pd.Categorical(flows["service"]).categories.tolist(),
    }
    order = flows.sort_values(["flow_start", "session", "record"], kind="stable").index.to_numpy()
    flows = flows.iloc[order].reset_index(drop=True)
    x76 = x76[order]
    flows.insert(0, "row_id", np.arange(len(flows), dtype=np.int64))
    return {"flows": flows, "x76": x76, "vocab": vocab, "per_file": per_file,
            "features76": list(feature_cols)}


# ---------------------------------------------------------------------------
# Grid, split epochs, label audit, availability bookkeeping
# ---------------------------------------------------------------------------
def classify_window_state(n_visible: int, n_inflight: int, n_invalid: int = 0) -> str:
    """Classify a grid window: error > nonempty > pending_only > empty."""
    if n_invalid > 0:
        return "error"
    if n_visible > 0:
        return "nonempty"
    if n_inflight > 0:
        return "pending_only"
    return "empty"


def _dominant_from_labels(flows: pd.DataFrame, grid: Sequence[pd.Timestamp]) -> Dict[pd.Timestamp, str]:
    valid = flows[flows["valid"]]
    lab = valid[["flow_start_window", "label7"]].copy()
    lab["label_attack"] = lab["label7"].replace({"DoS": "DoS/DDoS", "DDoS": "DoS/DDoS"})
    atk = lab[lab["label_attack"].isin(ATTACK_CLASSES)]
    dom = {}
    if len(atk):
        cnt = atk.groupby(["flow_start_window", "label_attack"], observed=True).size().unstack(fill_value=0)
        for c in ATTACK_CLASSES:
            if c not in cnt.columns:
                cnt[c] = 0
        dom = cnt[ATTACK_CLASSES].idxmax(axis=1).to_dict()
    out = {}
    for w in grid:
        out[pd.Timestamp(w)] = str(dom.get(pd.Timestamp(w), "Normal"))
    return out


def build_grid_and_epochs(flows: pd.DataFrame, manifest: pd.DataFrame, cfg: dict) -> Tuple[pd.DataFrame, dict]:
    """Build full per-session 1-min grids, split epochs, dominant attack labels and state counts."""
    manifest = manifest.copy()
    manifest["window_1min"] = pd.to_datetime(manifest["window_1min"])
    grid_frames = []
    sessions_meta = {}
    for sess in cfg["inputs"]["sessions"]:
        short = SESSION_SHORT[sess]
        f = flows[flows["session"] == short]
        if f.empty:
            raise ValueError(f"no flows for {sess}")
        gmin, gmax = f["flow_start_window"].min(), f["flow_start_window"].max()
        grid = pd.date_range(gmin, gmax, freq="1min")
        scored = manifest[manifest["file"] == sess].sort_values("window_1min").reset_index(drop=True)
        if scored.empty:
            raise ValueError(f"no scored windows for {sess}")
        if not set(scored["window_1min"]).issubset(set(grid)):
            raise ValueError(f"scored windows outside grid for {sess}")
        gdf = pd.DataFrame({"window_start": grid})
        gdf["session"] = short
        gdf["file"] = sess
        sc = scored[["window_1min", "split", "dominant_6", "raw_window"]].rename(
            columns={"window_1min": "window_start", "raw_window": "raw_window_scored"})
        # forward: unscored windows take the split of the next scored window (pre-roll);
        # trailing windows after the last scored window take the last scored split.
        gdf = pd.merge_asof(gdf, sc, on="window_start", direction="forward")
        last_split = str(scored["split"].iloc[-1])
        gdf["split"] = gdf["split"].fillna(last_split)
        gdf["scored"] = gdf["window_start"].isin(set(scored["window_1min"]))
        # validate frozen split for scored windows
        val = gdf[gdf["scored"]].merge(
            scored[["window_1min", "split"]].rename(columns={"window_1min": "window_start", "split": "split_exp"}),
            on="window_start", how="left")
        if not (val["split"] == val["split_exp"]).all():
            raise ValueError(f"split epoch mismatch for scored windows in {sess}")
        dom = _dominant_from_labels(f, grid)
        gdf["dominant"] = gdf["window_start"].map(dom)

        valid = f[f["valid"]]
        starts_ns = valid["flow_start"].astype("datetime64[ns]").astype("int64").to_numpy()
        ends_ns = valid["flow_end"].astype("datetime64[ns]").astype("int64").to_numpy()
        cutoffs = (grid + pd.Timedelta(minutes=1)).astype("datetime64[ns]").astype("int64").to_numpy()
        starts_sorted = np.sort(starts_ns)
        ends_sorted = np.sort(ends_ns)
        inflight = (np.searchsorted(starts_sorted, cutoffs, side="left")
                    - np.searchsorted(ends_sorted, cutoffs, side="right"))
        # Zero-duration flows starting exactly at a cutoff end at that cutoff:
        # they are in ended_by but not in started_before, so add them back.
        cutoff_ts = grid + pd.Timedelta(minutes=1)
        zero_dur = valid["duration_us"].clip(lower=0).eq(0)
        z = valid.loc[zero_dur, "flow_start"].value_counts().reindex(cutoff_ts).fillna(0).to_numpy()
        inflight = inflight + z
        if (inflight < 0).any():
            raise ValueError("negative inflight count")
        sw = valid["flow_start_window"]
        starts_count = sw.value_counts()
        ends_count = valid["avail_window"].value_counts()
        # pending online: availability window after the session grid max
        pending_mask = valid["avail_window"] > gmax
        pending_count = int(pending_mask.sum())
        # offline backfilled: flow_end after its start window cutoff
        backfill = valid["flow_end"] > (sw + pd.Timedelta(minutes=1))
        backfill_count = sw[backfill].value_counts()
        # invalid rows by start window (if timestamp is valid enough to assign)
        inv = f[~f["valid"]]
        inv_count = inv["flow_start_window"].value_counts()
        gdf["n_started"] = gdf["window_start"].map(starts_count).fillna(0).astype(int)
        gdf["n_offline_visible"] = gdf["n_started"]
        gdf["n_online_visible"] = gdf["window_start"].map(ends_count).fillna(0).astype(int)
        gdf["n_backfilled"] = gdf["window_start"].map(backfill_count).fillna(0).astype(int)
        gdf["n_inflight_at_cutoff"] = inflight.astype(int)
        gdf["n_invalid"] = gdf["window_start"].map(inv_count).fillna(0).astype(int)
        gdf["n_pending_session_end"] = pending_count
        # states
        gdf["state_offline"] = [
            classify_window_state(int(v), 0, int(i))
            for v, i in zip(gdf["n_offline_visible"], gdf["n_invalid"])
        ]
        gdf["state_online"] = [
            classify_window_state(int(v), int(f), int(i))
            for v, f, i in zip(gdf["n_online_visible"], gdf["n_inflight_at_cutoff"], gdf["n_invalid"])
        ]
        # audit counts from labels (never used by online features)
        labels = valid[["flow_start_window", "label7"]].copy()
        labels["attack"] = labels["label7"].replace({"DoS": "DoS/DDoS", "DDoS": "DoS/DDoS"}).isin(ATTACK_CLASSES)
        labels["normal"] = labels["label7"].eq("Normal")
        agg = labels.groupby("flow_start_window").agg(n_normal=("normal", "sum"), n_attack=("attack", "sum"))
        gdf = gdf.merge(agg, left_on="window_start", right_index=True, how="left")
        gdf[["n_normal", "n_attack"]] = gdf[["n_normal", "n_attack"]].fillna(0).astype(int)
        gdf["flows_total"] = gdf["n_started"]
        gdf["old_7class_rule_selected_audit"] = (
            (gdf["n_normal"] >= 20) & (gdf["n_attack"] >= 20) & (gdf["flows_total"] <= 15000)
        )
        gdf["scored_manifest"] = gdf["scored"]
        grid_frames.append(gdf)
        sessions_meta[short] = {
            "file": sess, "grid_min": str(grid.min()), "grid_max": str(grid.max()),
            "grid_windows": int(len(grid)), "scored_windows": int(gdf["scored"].sum()),
            "unscored_windows": int((~gdf["scored"]).sum()),
            "flow_starts": int(gdf["n_started"].sum()),
            "online_visible_flows": int(gdf["n_online_visible"].sum()),
            "pending_session_end": pending_count,
            "invalid_rows": int(gdf["n_invalid"].sum()),
            "offline_state_counts": gdf["state_offline"].value_counts().to_dict(),
            "online_state_counts": gdf["state_online"].value_counts().to_dict(),
            "empty_offline_windows": int((gdf["state_offline"] == "empty").sum()),
            "empty_online_windows": int((gdf["state_online"] == "empty").sum()),
            "pending_only_windows": int((gdf["state_online"] == "pending_only").sum()),
            "error_windows": int((gdf["state_offline"] == "error").sum()),
            "backfilled_flows_offline": int(gdf["n_backfilled"].sum()),
            "dominant_counts": gdf["dominant"].value_counts().to_dict(),
        }
        print(f"[grid] {short}: windows={len(grid)} scored={int(gdf['scored'].sum())} "
              f"online_visible={int(gdf['n_online_visible'].sum())} pending={pending_count} "
              f"backfilled_offline={int(gdf['n_backfilled'].sum())} "
              f"online_states={sessions_meta[short]['online_state_counts']}", flush=True)
    grid_df = pd.concat(grid_frames, ignore_index=True)
    grid_df["grid_key"] = grid_df["session"] + "|" + grid_df["window_start"].astype(str)
    return grid_df, sessions_meta


def attach_flow_epochs(flows: pd.DataFrame, grid_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attach split-epoch and cross-boundary/pending flags to every flow."""
    flows = flows.copy()
    out_parts = []
    for sess in cfg["inputs"]["sessions"]:
        short = SESSION_SHORT[sess]
        g = grid_df[grid_df["session"] == short]
        wsplit = dict(zip(g["window_start"], g["split"]))
        gmin, gmax = g["window_start"].min(), g["window_start"].max()
        f = flows[flows["session"] == short].copy()
        f["split_start"] = f["flow_start_window"].map(wsplit)
        end_win = f["flow_end"].dt.floor("min")
        f["end_window"] = end_win
        f["split_end"] = end_win.map(wsplit)
        f["split_avail"] = f["avail_window"].where(f["avail_window"] <= gmax).map(wsplit)
        f["pending_online"] = f["avail_window"] > gmax
        f["avail_in_grid"] = f["avail_window"].between(gmin, gmax)
        f["cross_split_offline"] = (f["split_start"] != f["split_end"]) & f["split_end"].notna()
        f["end_beyond_session"] = end_win > gmax
        f["cross_split_online"] = (f["split_start"] != f["split_avail"]) & f["split_avail"].notna()
        f["cross_window_offline"] = f["flow_end"] > (f["flow_start_window"] + pd.Timedelta(minutes=1))
        out_parts.append(f)
    out = pd.concat(out_parts, ignore_index=True)
    return out


# ---------------------------------------------------------------------------
# Old artifacts (frozen activity_clock/activity) and reconstruction
# ---------------------------------------------------------------------------
def load_old_artifacts(cfg: dict, manifest: pd.DataFrame) -> dict:
    import torch
    old_dir = ROOT / "results/activity_clock/activity"
    rows = pd.read_csv(old_dir / "rows.csv.gz", parse_dates=["window_1min"])
    rows = rows.reset_index(drop=True)
    stats = np.load(old_dir / "preprocess_stats.npz")
    fit_scope = json.loads((old_dir / "fit_scope.json").read_text())
    graphs = torch.load(old_dir / "graphs.pt", weights_only=False)
    src_all, dst_all, svc_all, temp_all, y_all, split_all, win_all = [], [], [], [], [], [], []
    idx = 0
    for gi, g in enumerate(graphs):
        n = int(g["flow"].x.shape[0])
        w = pd.Timestamp(g.window)
        if n == 0:
            continue
        sub = rows.iloc[idx:idx + n]
        if not (sub["window_1min"] == w).all():
            raise ValueError(f"old rows/graph window mismatch at graph {gi}")
        if not (sub["split"] == g.split).all():
            raise ValueError(f"old rows/graph split mismatch at graph {gi}")
        host_ips = np.asarray(g.host_ips, dtype=object)
        svc_keys = np.asarray(g.service_keys, dtype=object)
        ei = g["flow", "to", "host"].edge_index.numpy()
        se = g["flow", "to", "service"].edge_index.numpy()
        if ei.shape != (2, 2 * n) or ei[0, :n].tolist() != list(range(n)) or ei[0, n:].tolist() != list(range(n)):
            raise ValueError(f"unexpected old host edge order at graph {gi}")
        if se.shape != (2, n) or se[0].tolist() != list(range(n)):
            raise ValueError(f"unexpected old service edge order at graph {gi}")
        src_all.append(host_ips[ei[1, :n]])
        dst_all.append(host_ips[ei[1, n:]])
        svc_all.append(svc_keys[se[1]])
        temp_all.append(g["flow"].temporal.numpy().astype(np.float32))
        y_all.append(g["flow"].y.numpy().astype(np.int64))
        split_all.extend([g.split] * n)
        win_all.extend([w] * n)
        idx += n
    if idx != len(rows):
        raise ValueError(f"old graphs rows {idx} != rows.csv.gz {len(rows)}")
    old_meta = rows[["window_1min", "file", "record", "split", "y", "flow_index", "segment"]].copy()
    old_meta["session"] = old_meta["file"].map(SESSION_SHORT)
    old_meta["window"] = pd.to_datetime(win_all)
    old_meta["graph_split"] = split_all
    old_meta["src"] = np.concatenate(src_all)
    old_meta["dst"] = np.concatenate(dst_all)
    old_meta["service_key"] = np.concatenate(svc_all)
    old_meta["graph_y"] = np.concatenate(y_all)
    old_temporal = np.concatenate(temp_all, axis=0)
    if not (old_meta["y"].to_numpy() == old_meta["graph_y"].to_numpy()).all():
        raise ValueError("old rows y != graph y")
    if not (old_meta["split"].to_numpy() == old_meta["graph_split"].to_numpy()).all():
        raise ValueError("old rows split != graph split")
    # dominant_6 from frozen manifest
    man = manifest.copy()
    man["window_1min"] = pd.to_datetime(man["window_1min"])
    dom_map = dict(zip(man["window_1min"], man["dominant_6"]))
    old_meta["dominant"] = old_meta["window_1min"].map(dom_map)
    if old_meta["dominant"].isna().any():
        raise ValueError("missing dominant_6 for old rows")
    old_meta["row_id"] = np.arange(len(old_meta), dtype=np.int64)
    old_meta["flow_start_window"] = old_meta["window_1min"]
    old_meta["avail_window"] = old_meta["window_1min"]
    return {
        "rows": rows, "old_meta": old_meta, "old_temporal_std": old_temporal,
        "stats": stats, "fit_scope": fit_scope,
        "temporal_mean": stats["temporal_mean"], "temporal_scale": stats["temporal_scale"],
        "temporal_n": int(stats["temporal_n"]), "flow_mean": stats["flow_mean"],
        "flow_scale": stats["flow_scale"], "flow_median": stats["median"],
        "flow_fallback": stats["fallback"],
    }


def run_variant_by_session(flows: pd.DataFrame, grid_df: pd.DataFrame, *, mode: str,
                           reset_on_dominant: bool, timeout_min: int,
                           sessions: Sequence[str]) -> Tuple[np.ndarray, pd.DataFrame]:
    feats = np.full((len(flows), len(TCOLS)), np.nan, dtype=np.float32)
    metas = []
    for sess in sessions:
        f = flows[flows["session"] == sess]
        g = grid_df[grid_df["session"] == sess].sort_values("window_start")
        grid = g["window_start"].tolist()
        split_map = dict(zip(g["window_start"], g["split"]))
        dom_map = dict(zip(g["window_start"], g["dominant"])) if reset_on_dominant else None
        fv, meta = run_stream(f, grid, session=sess, mode=mode,
                              split_by_window=split_map, dominant_by_window=dom_map,
                              timeout_min=timeout_min)
        if len(f):
            feats[f["row_id"].to_numpy()] = fv
        meta["session"] = sess
        metas.append(meta)
    return feats, pd.concat(metas, ignore_index=True)


# ---------------------------------------------------------------------------
# Feature schema / units / missingness audit
# ---------------------------------------------------------------------------
FLOW_UNITS = {
    "Flow Duration": "microseconds",
    "Total Fwd Packets": "packets", "Total Backward Packets": "packets",
    "Total Length of Fwd Packets": "bytes", "Total Length of Bwd Packets": "bytes",
    "Fwd Packet Length Max": "bytes", "Fwd Packet Length Min": "bytes",
    "Fwd Packet Length Mean": "bytes", "Fwd Packet Length Std": "bytes",
    "Bwd Packet Length Max": "bytes", "Bwd Packet Length Min": "bytes",
    "Bwd Packet Length Mean": "bytes", "Bwd Packet Length Std": "bytes",
    "Flow Bytes/s": "bytes/second", "Flow Packets/s": "packets/second",
    "Flow IAT Mean": "microseconds", "Flow IAT Std": "microseconds",
    "Flow IAT Max": "microseconds", "Flow IAT Min": "microseconds",
    "Fwd IAT Total": "microseconds", "Fwd IAT Mean": "microseconds",
    "Fwd IAT Std": "microseconds", "Fwd IAT Max": "microseconds", "Fwd IAT Min": "microseconds",
    "Bwd IAT Total": "microseconds", "Bwd IAT Mean": "microseconds",
    "Bwd IAT Std": "microseconds", "Bwd IAT Max": "microseconds", "Bwd IAT Min": "microseconds",
    "Fwd PSH Flags": "flag count (0/1 per flow)", "Bwd PSH Flags": "flag count (0/1 per flow)",
    "Fwd URG Flags": "flag count (0/1 per flow)", "Bwd URG Flags": "flag count (0/1 per flow)",
    "Fwd Header Length": "bytes", "Bwd Header Length": "bytes",
    "Fwd Packets/s": "packets/second", "Bwd Packets/s": "packets/second",
    "Min Packet Length": "bytes", "Max Packet Length": "bytes",
    "Packet Length Mean": "bytes", "Packet Length Std": "bytes", "Packet Length Variance": "bytes^2",
    "FIN Flag Count": "count", "SYN Flag Count": "count", "RST Flag Count": "count",
    "PSH Flag Count": "count", "ACK Flag Count": "count", "URG Flag Count": "count",
    "CWE Flag Count": "count", "ECE Flag Count": "count",
    "Down/Up Ratio": "ratio", "Average Packet Size": "bytes",
    "Avg Fwd Segment Size": "bytes", "Avg Bwd Segment Size": "bytes",
    "Fwd Avg Bytes/Bulk": "bytes", "Fwd Avg Packets/Bulk": "packets", "Fwd Avg Bulk Rate": "bytes/second",
    "Bwd Avg Bytes/Bulk": "bytes", "Bwd Avg Packets/Bulk": "packets", "Bwd Avg Bulk Rate": "bytes/second",
    "Subflow Fwd Packets": "packets", "Subflow Fwd Bytes": "bytes",
    "Subflow Bwd Packets": "packets", "Subflow Bwd Bytes": "bytes",
    "Init_Win_bytes_forward": "bytes (TCP window)", "Init_Win_bytes_backward": "bytes (TCP window)",
    "act_data_pkt_fwd": "packets", "min_seg_size_forward": "bytes",
    "Active Mean": "microseconds", "Active Std": "microseconds",
    "Active Max": "microseconds", "Active Min": "microseconds",
    "Idle Mean": "microseconds", "Idle Std": "microseconds",
    "Idle Max": "microseconds", "Idle Min": "microseconds",
}
FLOW_FAMILY = {}
for _c in FLOW_UNITS:
    if _c in ("Flow Duration",) or "IAT" in _c or _c.startswith(("Active", "Idle")):
        FLOW_FAMILY[_c] = "timing"
    elif "Flag" in _c or "Flags" in _c:
        FLOW_FAMILY[_c] = "flags"
    elif any(k in _c for k in ("Bytes/s", "Packets/s", "Bulk Rate", "Down/Up")):
        FLOW_FAMILY[_c] = "rate"
    elif "Bulk" in _c:
        FLOW_FAMILY[_c] = "bulk"
    elif "Header" in _c or "Win" in _c or "Segment" in _c or "seg_size" in _c or _c == "act_data_pkt_fwd":
        FLOW_FAMILY[_c] = "header/window"
    elif "Length" in _c or "Packet" in _c or "Subflow" in _c:
        FLOW_FAMILY[_c] = "volume/length"
    elif "Packets" in _c:
        FLOW_FAMILY[_c] = "volume/length"
    else:
        FLOW_FAMILY[_c] = "other"

TCOLS_META = {
    "ss": {"keys": ["src", "service"], "unit_prefix": "flows", "extra": None, "cv": True},
    "ds": {"keys": ["dst", "service"], "unit_prefix": "flows", "extra": "src_unique", "cv": True},
    "sd": {"keys": ["src", "dst"], "unit_prefix": "flows", "extra": None, "cv": False},
    "sh": {"keys": ["src"], "unit_prefix": "flows", "extra": None, "cv": False},
}


def _temporal_unit(col: str) -> str:
    if col.endswith("_last_gap"):
        return "minutes"
    if col.endswith("_gap_cv"):
        return "ratio (std/mean of gaps, population std)"
    if col.endswith("_streak"):
        return "consecutive minutes"
    if col.endswith("_prev15_extra_sum"):
        return "unique source hosts"
    if col.endswith("_windows"):
        return "windows (count)"
    if col.endswith("_count"):
        return "flows (count)"
    return "count"


def build_feature_schema(cfg: dict, features76: Sequence[str], flows: pd.DataFrame, x76: np.ndarray,
                         old: dict, scored_mask: np.ndarray) -> Tuple[dict, pd.DataFrame]:
    """Audit all 76 flow + 23 temporal columns (source/key/unit/missing/availability)."""
    splits = flows["split_start"].to_numpy()
    # missingness on scored sample (same rows as old)
    if int(scored_mask.sum()) != len(x76):
        # x76 is aligned with all flows; scored rows selected by mask
        pass
    xs = x76[scored_mask]
    sp = splits[scored_mask]
    finite = np.isfinite(xs)
    miss_train = (~finite[sp == "train"]).sum(axis=0)
    miss_val = (~finite[sp == "val"]).sum(axis=0)
    miss_test = (~finite[sp == "test"]).sum(axis=0)
    miss_all = (~finite).sum(axis=0)
    train_rows = xs[sp == "train"].astype(np.float64).copy()
    train_rows[~np.isfinite(train_rows)] = np.nan
    med = np.nanmedian(train_rows, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = train_rows.copy()
    inds = np.where(np.isnan(imp))
    imp[inds] = np.take(med, inds[1])
    std = imp.std(axis=0)
    const = std < 1e-9
    flow_entries = []
    for i, c in enumerate(features76):
        flow_entries.append({
            "index": i,
            "name": c,
            "group": "flow",
            "source": f"raw CICIDS2017 CSV column '{c}' (after old-compatible dedup/filter)",
            "key": None,
            "unit": FLOW_UNITS.get(c, "raw CICIDS2017/CICFlowMeter unit (unverified)"),
            "family": FLOW_FAMILY.get(c, "other"),
            "availability": "flow_end (complete-flow record; no partial prefix snapshot in CICIDS2017)",
            "available_before_flow_end": False,
            "could_be_known_from_first_packets_if_packet_capture_existed": c in (
                "Init_Win_bytes_forward", "Init_Win_bytes_backward", "min_seg_size_forward"),
            "missing": {
                "all_scored": int(miss_all[i]),
                "train": int(miss_train[i]), "val": int(miss_val[i]), "test": int(miss_test[i]),
                "fraction_scored": float(miss_all[i] / max(len(xs), 1)),
            },
            "missing_policy": "train median imputation; if all train missing -> 0; then train z-score",
            "train_median_raw": float(old["flow_median"][i]),
            "train_mean_raw": float(old["flow_mean"][i]),
            "train_scale_raw": float(old["flow_scale"][i]),
            "constant_on_train": bool(const[i]),
            "old_fit_fallback_zero": bool(old["flow_fallback"][i]),
        })
    temporal_entries = []
    for i, c in enumerate(TCOLS):
        prefix = c.split("_")[0]
        meta = TCOLS_META[prefix]
        stat = c[len(prefix) + 1:]
        lookback = 15 if "prev15" in c else (60 if "prev60" in c else None)
        entry = {
            "index": i,
            "name": c,
            "group": "temporal",
            "source": f"derived: previous visible windows of key {meta['keys']} in the same session/split segment",
            "key": meta["keys"],
            "prefix": prefix,
            "stat": stat,
            "lookback_min": lookback,
            "unit": _temporal_unit(c),
            "availability": "window_cutoff (only prior visible windows; current window excluded; read before update)",
            "available_before_window_cutoff": False,
            "missing": {"all_scored": 0, "train": 0, "val": 0, "test": 0, "fraction_scored": 0.0},
            "missing_policy": "zero/default history for unseen key; counts 0, windows 0, last_gap 61, streak 0, extra 0, gap_cv 0; no imputation",
            "log1p": bool(c in LOG_COLS),
            "default_without_history": 61.0 if c.endswith("_last_gap") else 0.0,
            "label_free": True,
            "reset": "session change / gap>5min / frozen split epoch change",
        }
        temporal_entries.append(entry)
    graph_entries = [
        {"node": "host", "index": 0, "name": "log1p_degree", "unit": "log1p(flow endpoint incidences)", "source": "topology at window cutoff (fallback none: no host edge)", "availability": "window_cutoff", "key": "host IP", "missing": 0},
        {"node": "host", "index": 1, "name": "degree", "unit": "flow endpoint incidences (src+dst; A->A twice)", "source": "topology at window cutoff", "availability": "window_cutoff", "key": "host IP", "missing": 0},
        {"node": "service", "index": 0, "name": "log1p_port", "unit": "log1p(port)", "source": "service key port|protocol", "availability": "window_cutoff", "key": "service", "missing": 0},
        {"node": "service", "index": 1, "name": "protocol", "unit": "IANA protocol number", "source": "raw Protocol", "availability": "window_cutoff", "key": "service", "missing": 0},
        {"node": "service", "index": 2, "name": "log1p_degree", "unit": "log1p(flows using service)", "source": "topology at window cutoff", "availability": "window_cutoff", "key": "service", "missing": 0},
    ]
    schema = {
        "schema_version": "p2-feature-schema-v1",
        "feature_version": cfg["feature_version"],
        "guide": cfg.get("guide", {}),
        "classes": CLASSES,
        "counts": {
            "flow_features": len(flow_entries),
            "temporal_features": len(temporal_entries),
            "combined": len(flow_entries) + len(temporal_entries),
            "graph_node_features": {"host": 2, "service": 3},
        },
        "availability_definitions": {
            "flow_start": "corrected wall time of the flow record start (old clock map)",
            "flow_end": "flow_start + Flow Duration microseconds",
            "available_at": "flow_end (complete-flow record; no partial snapshot in CICIDS2017)",
            "window_cutoff": "window_start + 1min",
            "offline_full_flow": "flow assigned to flow_start window; if flow_end > window_cutoff the record is backfilled and flagged",
            "online_complete_only": "flow visible in first window with cutoff >= flow_end (clamped >= flow_start window); pending if after session end",
            "history": "window_cutoff using only previous visible windows in the same session/split segment",
        },
        "fit_scope": cfg["fit_scope"],
        "flow_features": flow_entries,
        "temporal_features": temporal_entries,
        "graph_node_features": graph_entries,
        "old_vs_new_notes": {
            "old": "selected only (attack-dominant windows), reset on file/dominant_6/split/gap>5min; frozen activity_clock/activity graphs",
            "selected_nolabel_reset": "same selected windows/flows, reset on file/split/gap>5min only",
            "full_label_reset": "full grid, legacy-style dominant_6 reset (diagnostic, label-dependent)",
            "full_nolabel": "full grid, label-free reset (session/timeout/split only); primary continuous history",
            "online_full_nolabel": "full grid, online availability window; recommended causal protocol",
        },
    }
    flat = []
    for e in flow_entries + temporal_entries:
        row = {"group": e["group"], "index": e["index"], "name": e["name"], "unit": e["unit"],
               "key": json.dumps(e["key"]), "source": e["source"], "availability": e["availability"],
               "missing_all_scored": e["missing"]["all_scored"],
               "missing_train": e["missing"]["train"], "missing_val": e["missing"]["val"],
               "missing_test": e["missing"]["test"],
               "missing_policy": e["missing_policy"]}
        if e["group"] == "flow":
            row.update({"family": e["family"], "train_median_raw": e["train_median_raw"],
                        "constant_on_train": e["constant_on_train"],
                        "old_fit_fallback_zero": e["old_fit_fallback_zero"]})
        else:
            row.update({"prefix": e["prefix"], "lookback_min": e["lookback_min"],
                        "log1p": e["log1p"], "label_free": e["label_free"]})
        flat.append(row)
    return schema, pd.DataFrame(flat)


# ---------------------------------------------------------------------------
# Diff summaries
# ---------------------------------------------------------------------------
def summarize_pair(old: np.ndarray, new: np.ndarray, splits: np.ndarray, *,
                   comparison: str, value_space: str, scope: str,
                   window_ids: Optional[pd.Series] = None,
                   std_atol: float = 1e-6) -> Tuple[List[dict], dict, List[dict]]:
    old = np.asarray(old, dtype=np.float64)
    new = np.asarray(new, dtype=np.float64)
    if old.shape != new.shape:
        raise ValueError("shape mismatch")
    if not (np.isfinite(old).all() and np.isfinite(new).all()):
        raise ValueError("diff inputs must be finite for same-sample comparisons")
    rows = []
    win_rows = []
    row_summary = {}
    for split_name in ["all", "train", "val", "test"]:
        m = np.ones(len(old), dtype=bool) if split_name == "all" else (splits == split_name)
        n = int(m.sum())
        if n == 0:
            continue
        changed_any = np.zeros(n, dtype=bool)
        per_col_changed = {}
        for ci, c in enumerate(TCOLS):
            o = old[m, ci]
            nw = new[m, ci]
            diff = np.abs(nw - o)
            if value_space == "std":
                tol = float(std_atol)
            else:
                tol = 1e-6 if c in TCOLS_FLOAT else 1e-9
            ch = diff > tol
            changed_any |= ch
            per_col_changed[c] = int(ch.sum())
            rows.append({
                "comparison": comparison, "value_space": value_space, "scope": scope,
                "split": split_name, "column": c, "column_group": c.split("_")[0],
                "n_compared": n, "n_changed": int(ch.sum()),
                "fraction_changed": float(ch.mean()),
                "mean_abs_diff": float(diff.mean()), "max_abs_diff": float(diff.max()),
                "mean_signed_diff_new_minus_old": float((nw - o).mean()),
                "old_mean": float(o.mean()), "new_mean": float(nw.mean()),
                "old_std": float(o.std()), "new_std": float(nw.std()),
                "old_min": float(o.min()), "old_max": float(o.max()),
                "new_min": float(nw.min()), "new_max": float(nw.max()),
                "change_tolerance": tol,
            })
        row_summary[split_name] = {
            "n_flows": n, "n_rows_changed_any": int(changed_any.sum()),
            "fraction_rows_changed_any": float(changed_any.mean()),
            "n_columns_changed": int(sum(1 for v in per_col_changed.values() if v > 0)),
            "max_changed_rows_in_column": int(max(per_col_changed.values())) if per_col_changed else 0,
        }
        if window_ids is not None:
            w = pd.Series(window_ids).reset_index(drop=True)[m]
            d = pd.DataFrame({"w": w.to_numpy(), "changed": changed_any,
                              "absdiff": np.max(np.abs(new[m] - old[m]), axis=1)})
            agg = d.groupby("w", sort=False).agg(n_flows=("changed", "size"),
                                                 n_changed_rows=("changed", "sum"),
                                                 max_abs_diff=("absdiff", "max")).reset_index()
            for r in agg.itertuples(index=False):
                win_rows.append({
                    "comparison": comparison, "value_space": value_space, "scope": scope,
                    "split": split_name, "window_1min": r.w,
                    "n_flows": int(r.n_flows), "n_changed_rows": int(r.n_changed_rows),
                    "fraction_changed_rows": float(r.n_changed_rows / r.n_flows),
                    "max_abs_diff": float(r.max_abs_diff),
                })
    summary = {
        "comparison": comparison, "value_space": value_space, "scope": scope,
        "n_compared": int(len(old)), "by_split": row_summary,
        "changed_rows_total": int(row_summary.get("all", {}).get("n_rows_changed_any", 0)),
    }
    return rows, summary, win_rows


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not serializable: {type(o)}")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Full M2 pipeline
# ---------------------------------------------------------------------------
def _hash_feature_array(a: np.ndarray) -> str:
    b = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    nanmask = np.isnan(b)
    b2 = b.copy()
    b2[nanmask] = np.float32(-999.0)
    h = hashlib.sha256()
    h.update(str((b.shape, str(b.dtype))).encode())
    h.update(b2.tobytes())
    h.update(nanmask.tobytes())
    return h.hexdigest()


def _compare_arrays(a: np.ndarray, b: np.ndarray, atol: float) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    nan_mismatch = int((nan_a != nan_b).sum())
    finite = ~(nan_a | nan_b)
    int_mismatch = 0
    float_max = 0.0
    for ci, c in enumerate(TCOLS):
        if not finite[:, ci].any():
            continue
        av = a[finite[:, ci], ci]
        bv = b[finite[:, ci], ci]
        if c in TCOLS_INT:
            int_mismatch += int((av.astype(np.int64) != bv.astype(np.int64)).sum())
        else:
            d = np.abs(av - bv)
            float_max = max(float_max, float(d.max()) if d.size else 0.0)
    return {"nan_mismatch": nan_mismatch, "int_mismatch": int_mismatch,
            "float_max_abs_diff": float_max, "float_atol": atol,
            "passed": bool(nan_mismatch == 0 and int_mismatch == 0 and float_max <= atol)}


def _write_csv(path: Path, df: pd.DataFrame, **kwargs) -> None:
    df.to_csv(path, index=False, **kwargs)


def _pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def run_build(args) -> int:
    t_start_wall = now_iso()
    t_start = time.time()
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = str(run_id).replace("/", "_")
    out = ROOT / "results/p2" / f"m2_history_{run_id}"
    if out.exists():
        print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    sessions = list(cfg["inputs"]["sessions"])
    session_shorts = [SESSION_SHORT[s] for s in sessions]
    test_files = [ROOT / t for t in cfg["tests"]["files"]]
    code_paths = [ROOT / "scripts/p2/build_stream.py", ROOT / "scripts/p2/graph.py",
                  cfg_path, ROOT / cfg["guide"]["path"]] + test_files
    manifest_path = ROOT / cfg["inputs"]["split_manifest"]
    manifest = pd.read_csv(manifest_path, parse_dates=["window_1min"])
    if manifest["window_1min"].duplicated().any():
        raise ValueError("duplicate scored windows in manifest")
    wcounts = manifest["split"].value_counts().to_dict()
    if wcounts != {"train": 135, "val": 43, "test": 106}:
        raise ValueError(f"unexpected split window counts: {wcounts}")
    fcounts = manifest.groupby("split")["flows"].sum().to_dict()
    if int(fcounts.get("test", 0)) != 280401:
        raise ValueError(f"unexpected test flows: {fcounts}")
    clean_path = ROOT / cfg["inputs"]["clean_summary"]
    clean_summary = json.loads(clean_path.read_text())
    features76 = [c for c in clean_summary["features"] if c != "hour"]
    if len(features76) != 76 or len(set(features76)) != 76:
        raise ValueError("expected 76 unique flow features")
    label_map_path = ROOT / cfg["inputs"]["label_mapping"]
    old_files = {
        "old_graphs": ROOT / cfg["inputs"]["old_graphs"],
        "old_rows": ROOT / cfg["inputs"]["old_rows"],
        "old_preprocess": ROOT / cfg["inputs"]["old_preprocess_stats"],
        "old_fit_scope": ROOT / cfg["inputs"]["old_fit_scope"],
        "old_time_map": ROOT / cfg["inputs"]["old_time_map"],
    }
    input_hashes = {}
    for p in [manifest_path, clean_path, label_map_path, old_files["old_graphs"],
              old_files["old_rows"], old_files["old_preprocess"], old_files["old_fit_scope"],
              old_files["old_time_map"]] + [ROOT / cfg["inputs"]["raw_dir"] / s for s in sessions]:
        input_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
    code_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in code_paths if p.exists()}
    protocol = {
        "run_id": run_id, "stage": "M2", "started_at": t_start_wall,
        "guide": {"path": cfg["guide"]["path"], "sha256": cfg["guide"]["sha256"],
                  "lines": cfg["guide"]["lines"]},
        "config": str(cfg_path.relative_to(ROOT)), "config_sha256": sha256_file(cfg_path),
        "feature_version": cfg["feature_version"], "code_sha256_at_start": code_hashes,
        "inputs_sha256": input_hashes,
        "scope": "M2 label-free causal full-grid history features, tests, diffs; no model training; no old/live files modified",
        "planned_artifacts": [
            "manifest.json", "feature_schema.json", "checksums.txt", "old_vs_new_diff.csv/json",
            "full_timeline_diff.csv", "coverage_state.csv", "availability_summary.json",
            "fit_scope.json", "asof_tests.json", "test_output.txt", "report.md", "reproduce.sh",
        ],
        "commands": [f".venv/bin/python -B scripts/p2/build_stream.py --run-id {run_id} --config configs/p2/features.yaml"],
        "variants": ["old", "selected_nolabel_reset", "full_label_reset", "full_nolabel", "online_full_nolabel"],
        "notes": [
            "split manifest and old graphs/rows are frozen P0/P1 artifacts and are read only",
            "labels are used only for audit/scoring and for the diagnostic legacy label-reset variant",
            "same-scored old-vs-new diff uses offline full-flow assignment; online availability is reported separately",
        ],
    }
    write_json(out / "protocol.json", protocol)
    print(f"[run] {run_id} -> {out.relative_to(ROOT)}", flush=True)

    # ------------------------------------------------------------------ raw load
    raw = read_raw_sessions(cfg, manifest, feature_cols=features76)
    flows = raw["flows"]
    x76 = raw["x76"]
    vocab = raw["vocab"]
    per_file = raw["per_file"]
    print(f"[raw] rows={len(flows)} elapsed={round(time.time()-t_start,1)}s", flush=True)
    if len(flows) == 0:
        raise ValueError("no raw rows read")
    if not (flows["row_id"].to_numpy() == np.arange(len(flows))).all():
        raise ValueError("row_id is not contiguous")
    old = load_old_artifacts(cfg, manifest)
    old_meta = old["old_meta"]

    grid_df, sessions_meta = build_grid_and_epochs(flows, manifest, cfg)
    flows = attach_flow_epochs(flows, grid_df, cfg)
    if not (flows["row_id"].to_numpy() == np.arange(len(flows))).all():
        raise ValueError("flows order changed after attach")
    scored_windows = set(manifest["window_1min"])
    flows["scored"] = flows["flow_start_window"].isin(scored_windows)
    scored_mask = flows["scored"].to_numpy()
    scored_rows = np.where(scored_mask)[0]
    n_scored = int(scored_mask.sum())
    print(f"[grid] full_windows={len(grid_df)} full_flows={len(flows)} scored_windows={int(manifest.shape[0])} "
          f"scored_flows={n_scored} elapsed={round(time.time()-t_start,1)}s", flush=True)
    # denominator assertions
    if n_scored != 704738:
        raise ValueError(f"scored flow denominator {n_scored} != 704738")
    got_win_flows = flows.loc[scored_mask].groupby("flow_start_window").size()
    exp_win_flows = manifest.set_index("window_1min")["flows"]
    if not got_win_flows.sort_index().equals(exp_win_flows.sort_index()):
        raise ValueError("scored window flow counts differ from frozen manifest")
    got_split_flows = flows.loc[scored_mask].groupby("split_start").size().to_dict()
    for sp in ("train", "val", "test"):
        if int(got_split_flows.get(sp, 0)) != int(fcounts[sp]):
            raise ValueError(f"scored {sp} flow count {got_split_flows.get(sp)} != {fcounts[sp]}")

    # ------------------------------------------------------------------ old alignment
    full_keys = list(zip(flows.loc[scored_mask, "session"].astype(str),
                         flows.loc[scored_mask, "record"].astype(np.int64)))
    old_keys = list(zip(old_meta["session"].astype(str), old_meta["record"].astype(np.int64)))
    key_to_full = {k: int(r) for k, r in zip(full_keys, scored_rows)}
    if len(key_to_full) != len(full_keys):
        raise ValueError("duplicate (session, record) keys in scored flows")
    missing_old = [k for k in old_keys if k not in key_to_full]
    if missing_old:
        raise ValueError(f"old keys missing in full scored flows: {missing_old[:3]}")
    old_to_full = np.array([key_to_full[k] for k in old_keys], dtype=np.int64)
    full_sub = flows.iloc[old_to_full]
    old_align = {
        "n_old_flows": int(len(old_meta)), "n_full_scored_flows": n_scored,
        "key_set_equal": bool(len(old_keys) == len(full_keys) and set(old_keys) == set(full_keys)),
        "src_mismatch": int((old_meta["src"].to_numpy() != full_sub["src"].to_numpy()).sum()),
        "dst_mismatch": int((old_meta["dst"].to_numpy() != full_sub["dst"].to_numpy()).sum()),
        "service_mismatch": int((old_meta["service_key"].to_numpy() != full_sub["service"].to_numpy()).sum()),
        "y_mismatch": int((old_meta["y"].to_numpy() != full_sub["y"].to_numpy()).sum()),
        "split_mismatch": int((old_meta["split"].to_numpy() != full_sub["split_start"].to_numpy()).sum()),
        "window_mismatch": int((old_meta["window_1min"].to_numpy() != full_sub["flow_start_window"].to_numpy()).sum()),
    }
    old_align["passed"] = bool(old_align["key_set_equal"] and all(
        old_align[k] == 0 for k in ("src_mismatch", "dst_mismatch", "service_mismatch",
                                    "y_mismatch", "split_mismatch", "window_mismatch")))
    write_json(out / "old_alignment.json", old_align)
    if not old_align["passed"]:
        print("[warn] old alignment mismatches", old_align, flush=True)

    # ------------------------------------------------------------------ variants
    train_mask_old = (old_meta["split"] == "train").to_numpy()
    val_mask_old = (old_meta["split"] == "val").to_numpy()
    test_mask_old = (old_meta["split"] == "test").to_numpy()
    old_grid = manifest[["window_1min", "file", "split", "dominant_6"]].copy()
    old_grid["session"] = old_grid["file"].map(SESSION_SHORT)
    old_grid = old_grid.rename(columns={"window_1min": "window_start", "dominant_6": "dominant"})
    old_grid = old_grid[["session", "window_start", "split", "dominant"]].sort_values(
        ["session", "window_start"]).reset_index(drop=True)
    old_flows = old_meta[["row_id", "session", "window_1min", "src", "dst", "service_key"]].rename(
        columns={"window_1min": "flow_start_window", "service_key": "service"}).copy()
    old_flows["avail_window"] = old_flows["flow_start_window"]
    old_flows["row_id"] = old_flows["row_id"].astype(np.int64)
    t0 = time.time()
    old_feats, meta_old = run_variant_by_session(
        old_flows, old_grid, mode="offline", reset_on_dominant=True,
        timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=session_shorts)
    print(f"[variant] old_recon done ({round(time.time()-t0,1)}s)", flush=True)
    t0 = time.time()
    sel_nolabel_feats, meta_sel = run_variant_by_session(
        old_flows, old_grid, mode="offline", reset_on_dominant=False,
        timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=session_shorts)
    print(f"[variant] selected_nolabel_reset done ({round(time.time()-t0,1)}s)", flush=True)

    flows_stream = flows[["row_id", "session", "flow_start_window", "avail_window"]].copy()
    flows_stream["src"] = flows["src_code"].to_numpy()
    flows_stream["dst"] = flows["dst_code"].to_numpy()
    flows_stream["service"] = flows["svc_code"].to_numpy()
    t0 = time.time()
    full_nolabel_raw, meta_full = run_variant_by_session(
        flows_stream, grid_df, mode="offline", reset_on_dominant=False,
        timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=session_shorts)
    print(f"[variant] full_nolabel done ({round(time.time()-t0,1)}s)", flush=True)
    t0 = time.time()
    full_label_raw, meta_label = run_variant_by_session(
        flows_stream, grid_df, mode="offline", reset_on_dominant=True,
        timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=session_shorts)
    print(f"[variant] full_label_reset done ({round(time.time()-t0,1)}s)", flush=True)
    t0 = time.time()
    online_raw, meta_online = run_variant_by_session(
        flows_stream, grid_df, mode="online", reset_on_dominant=False,
        timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=session_shorts)
    print(f"[variant] online_full_nolabel done ({round(time.time()-t0,1)}s)", flush=True)

    # ------------------------------------------------------------------ old reproduction
    old_recon_std, _, _, n_old_fit = standardize_temporal(
        old_feats, train_mask_old, mean=old["temporal_mean"], scale=old["temporal_scale"])
    dd = np.abs(old_recon_std - old["old_temporal_std"])
    old_rep = {
        "n_flows": int(len(old_feats)), "n_train_fit": int(n_old_fit),
        "temporal_n_frozen": int(old["temporal_n"]),
        "max_abs_diff": float(dd.max()), "mean_abs_diff": float(dd.mean()),
        "n_gt_1e-5": int((dd > 1e-5).sum()), "n_gt_1e-4": int((dd > 1e-4).sum()),
        "hash_old_recon_std": _hash_feature_array(old_recon_std),
        "hash_frozen_old_std": _hash_feature_array(old["old_temporal_std"]),
        "passed_atol_1e-5": bool(float(dd.max()) <= 1e-5 and n_old_fit == int(old["temporal_n"])),
    }
    write_json(out / "old_reproduction_check.json", old_rep)
    if not old_rep["passed_atol_1e-5"]:
        print("[warn] old reproduction diff too large:", old_rep, flush=True)

    # ------------------------------------------------------------------ assemble scored arrays (old order)
    old_scored = old_feats  # old order
    sel_scored = sel_nolabel_feats
    full_scored = full_nolabel_raw[old_to_full]
    label_scored = full_label_raw[old_to_full]
    online_scored = online_raw[old_to_full]
    # sanity: builder full_nolabel on old scored rows equals old_to_full mapping
    # ------------------------------------------------------------------ fit stats
    mean_full, scale_full, fit_n_full = fit_temporal_stats(full_scored, train_mask_old)
    mean_sel, scale_sel, fit_n_sel = fit_temporal_stats(sel_scored, train_mask_old)
    mean_lab, scale_lab, fit_n_lab = fit_temporal_stats(label_scored, train_mask_old)
    old_std = old["old_temporal_std"]
    sel_std, _, _, _ = standardize_temporal(sel_scored, train_mask_old, mean_sel, scale_sel)
    full_std, _, _, _ = standardize_temporal(full_scored, train_mask_old, mean_full, scale_full)
    label_std, _, _, _ = standardize_temporal(label_scored, train_mask_old, mean_lab, scale_lab)
    # full-train-epoch alternative fit for full_nolabel (never uses val/test)
    full_train_mask = (flows["split_start"] == "train").to_numpy()
    mean_fulltrain, scale_fulltrain, fit_n_fulltrain = fit_temporal_stats(
        full_nolabel_raw[full_train_mask], np.ones(int(full_train_mask.sum()), dtype=bool))
    # online fit (finite train scored rows only)
    online_finite_scored = np.isfinite(online_scored).all(axis=1)
    online_train_mask = train_mask_old & online_finite_scored
    mean_online, scale_online, fit_n_online = fit_temporal_stats(
        online_scored[online_train_mask], np.ones(int(online_train_mask.sum()), dtype=bool))
    np.savez(out / "fit_stats.npz", old_temporal_mean=old["temporal_mean"],
             old_temporal_scale=old["temporal_scale"],
             full_nolabel_mean=mean_full, full_nolabel_scale=scale_full,
             selected_nolabel_mean=mean_sel, selected_nolabel_scale=scale_sel,
             full_label_reset_mean=mean_lab, full_label_reset_scale=scale_lab,
             full_train_epoch_mean=mean_fulltrain, full_train_epoch_scale=scale_fulltrain,
             online_mean=mean_online, online_scale=scale_online,
             flow_mean=old["flow_mean"], flow_scale=old["flow_scale"], flow_median=old["flow_median"])
    split_train_counts = flows.loc[full_train_mask, "split_start"].value_counts().to_dict()
    fit_scope = {
        "feature_version": cfg["feature_version"],
        "primary_temporal_fit": {
            "rows": "135 train scored windows (201,720 flows), same rows as old fit",
            "n_flows": int(fit_n_full), "splits_included": ["train"],
            "mean": [float(x) for x in mean_full], "scale": [float(x) for x in scale_full],
            "note": "log1p(LOG columns) then z-score ddof=0, clip +-20; no val/test rows",
        },
        "old_temporal_fit": {
            "n_flows": int(old["temporal_n"]), "mean": [float(x) for x in old["temporal_mean"]],
            "scale": [float(x) for x in old["temporal_scale"]],
            "source": "results/activity_clock/activity/preprocess_stats.npz (reused for old reproduction only)",
        },
        "per_variant_temporal_fit": {
            "selected_nolabel_reset": {"n_flows": int(fit_n_sel), "train_only": True},
            "full_nolabel": {"n_flows": int(fit_n_full), "train_only": True},
            "full_label_reset": {"n_flows": int(fit_n_lab), "train_only": True},
            "online_full_nolabel": {"n_flows": int(fit_n_online),
                                    "rows": "train scored flows with finite online features",
                                    "train_only": True},
        },
        "full_train_epoch_alt_fit": {
            "purpose": "for M3 if training uses full-grid windows (includes normal train-epoch pre-roll)",
            "n_flows": int(fit_n_fulltrain), "split_counts": {k: int(v) for k, v in split_train_counts.items()},
            "n_windows": int(grid_df.loc[grid_df["split"] == "train", "window_start"].nunique()),
            "mean": [float(x) for x in mean_fulltrain], "scale": [float(x) for x in scale_fulltrain],
            "note": "train split epoch only; no val/test rows",
        },
        "flow76_fit": {
            "n_flows": int(old["fit_scope"].get("fit_counts", {}).get("flow_n", 0)),
            "source": "old preprocess_stats.npz (same 201,720 train scored flows; flow features unchanged in M2)",
            "missing_counts_recomputed": "see feature_schema_flat.csv",
        },
        "forbidden_for_fit": ["val", "test", "all_unscored_normal", "online_pending"],
        "note": "M3 must refit on its exact training fold; if it expands to full-grid training, use full_train_epoch_alt_fit (or refit) and re-register.",
    }
    write_json(out / "fit_scope.json", fit_scope)

    # ------------------------------------------------------------------ schema
    schema, schema_flat = build_feature_schema(cfg, features76, flows, x76, old, scored_mask)
    write_json(out / "feature_schema.json", schema)
    _write_csv(out / "feature_schema_flat.csv", schema_flat)

    # ------------------------------------------------------------------ diffs
    diff_rows, diff_window_rows, diff_summaries = [], [], []
    splits_scored = old_meta["split"].to_numpy()
    window_ids_scored = old_meta["window_1min"].reset_index(drop=True)
    comparisons = [
        ("old_vs_selected_nolabel_reset", old_scored, sel_scored, "raw"),
        ("old_vs_full_nolabel", old_scored, full_scored, "raw"),
        ("selected_nolabel_reset_vs_full_nolabel", sel_scored, full_scored, "raw"),
        ("full_label_reset_vs_full_nolabel", label_scored, full_scored, "raw"),
        ("old_std_vs_selected_nolabel_std", old_std, sel_std, "std"),
        ("old_std_vs_full_nolabel_std", old_std, full_std, "std"),
        ("full_label_reset_std_vs_full_nolabel_std", label_std, full_std, "std"),
    ]
    for name, a, b, space in comparisons:
        rows, summary, wrows = summarize_pair(
            a, b, splits_scored, comparison=name, value_space=space,
            scope="same_scored_offline_full_flow", window_ids=window_ids_scored,
            std_atol=float(cfg["alignment"]["standardized_atol"]))
        diff_rows += rows
        diff_window_rows += wrows
        diff_summaries.append(summary)
    # full timeline: label reset vs label-free on all full-grid windows (offline)
    splits_full = flows["split_start"].to_numpy()
    rows, summary, wrows = summarize_pair(
        full_label_raw, full_nolabel_raw, splits_full,
        comparison="full_label_reset_vs_full_nolabel", value_space="raw",
        scope="full_timeline_offline_full_flow", window_ids=flows["flow_start_window"].reset_index(drop=True),
        std_atol=float(cfg["alignment"]["standardized_atol"]))
    diff_rows += rows
    diff_window_rows += wrows
    diff_summaries.append(summary)
    # full timeline: online vs offline on the online-visible overlap
    online_vis = np.isfinite(online_raw).all(axis=1)
    rows, summary, wrows = summarize_pair(
        full_nolabel_raw[online_vis], online_raw[online_vis],
        flows.loc[online_vis, "split_avail"].to_numpy(),
        comparison="online_full_nolabel_vs_offline_full_nolabel_overlap", value_space="raw",
        scope="full_timeline_online_visible_overlap", window_ids=flows.loc[online_vis, "avail_window"].reset_index(drop=True),
        std_atol=float(cfg["alignment"]["standardized_atol"]))
    diff_rows += rows
    diff_window_rows += wrows
    diff_summaries.append(summary)
    # online same-scored overlap (for reference; sample composition differs from old)
    online_scored_vis = np.isfinite(online_scored).all(axis=1)
    if online_scored_vis.any():
        rows, summary, wrows = summarize_pair(
            full_scored[online_scored_vis], online_scored[online_scored_vis],
            splits_scored[online_scored_vis],
            comparison="online_full_nolabel_vs_offline_full_nolabel_scored_overlap", value_space="raw",
            scope="scored_online_overlap", window_ids=window_ids_scored[online_scored_vis],
            std_atol=float(cfg["alignment"]["standardized_atol"]))
        diff_rows += rows
        diff_window_rows += wrows
        diff_summaries.append(summary)
    diff_df = pd.DataFrame(diff_rows)
    _write_csv(out / "old_vs_new_diff.csv", diff_df)
    _write_csv(out / "full_timeline_diff.csv",
               diff_df[diff_df["scope"].str.startswith("full_timeline")].reset_index(drop=True))
    _write_csv(out / "old_vs_new_window_diff.csv", pd.DataFrame(diff_window_rows))
    # compact per-column summary for report
    def _compact(comp: str, scope: Optional[str] = None) -> dict:
        s = diff_df[(diff_df["comparison"] == comp) & (diff_df["split"] == "all")]
        if scope is not None:
            s = s[s["scope"] == scope]
        if s.empty:
            return {}
        top = s.sort_values("fraction_changed", ascending=False).head(5)
        return {
            "n_flows": int(s["n_compared"].iloc[0]),
            "columns_changed": int((s["n_changed"] > 0).sum()),
            "max_fraction_changed": float(s["fraction_changed"].max()),
            "mean_fraction_changed": float(s["fraction_changed"].mean()),
            "top_columns": [{"column": r.column, "fraction_changed": float(r.fraction_changed),
                             "mean_abs_diff": float(r.mean_abs_diff), "max_abs_diff": float(r.max_abs_diff)}
                            for r in top.itertuples(index=False)],
        }
    diff_summary_doc = {
        "run_id": run_id, "feature_version": cfg["feature_version"],
        "denominators": {"scored_flows": n_scored, "scored_windows": int(manifest.shape[0]),
                         "full_flows": int(len(flows)), "full_windows": int(len(grid_df))},
        "notes": [
            "same_scored comparisons use the identical 704,738 flows assigned to start windows (offline full-flow)",
            "raw diffs are pre-log1p/pre-standardization history counts; std diffs use each variant's train-only fit",
            f"full_timeline comparisons use all {len(grid_df)} windows; old selected only 284 windows and is absent on {len(grid_df)-int(manifest.shape[0])}",
            "online overlap comparisons exclude online-pending flows and have different window visibility; not a same-sample model gain",
            "labels were not used to build/serve any label-free variant",
        ],
        "comparisons": {s["comparison"] + "|" + s["value_space"] + "|" + s["scope"]: s for s in diff_summaries},
        "compact": {
            "old_vs_selected_nolabel_reset": _compact("old_vs_selected_nolabel_reset", "same_scored_offline_full_flow"),
            "old_vs_full_nolabel": _compact("old_vs_full_nolabel", "same_scored_offline_full_flow"),
            "selected_nolabel_reset_vs_full_nolabel": _compact("selected_nolabel_reset_vs_full_nolabel", "same_scored_offline_full_flow"),
            "full_label_reset_vs_full_nolabel_same_scored": _compact("full_label_reset_vs_full_nolabel", "same_scored_offline_full_flow"),
            "old_std_vs_selected_nolabel_std": _compact("old_std_vs_selected_nolabel_std", "same_scored_offline_full_flow"),
            "old_std_vs_full_nolabel_std": _compact("old_std_vs_full_nolabel_std", "same_scored_offline_full_flow"),
            "full_label_reset_std_vs_full_nolabel_std": _compact("full_label_reset_std_vs_full_nolabel_std", "same_scored_offline_full_flow"),
            "full_label_reset_vs_full_nolabel_full_timeline": _compact("full_label_reset_vs_full_nolabel", "full_timeline_offline_full_flow"),
            "online_full_nolabel_vs_offline_full_nolabel_overlap": _compact("online_full_nolabel_vs_offline_full_nolabel_overlap", "full_timeline_online_visible_overlap"),
        },
    }
    write_json(out / "old_vs_new_diff.json", diff_summary_doc)

    # ------------------------------------------------------------------ coverage/state/availability
    cov = grid_df.copy()
    cov["window_cutoff"] = cov["window_start"] + pd.Timedelta(minutes=1)
    cov = cov.merge(meta_full[["session", "window_start", "reset", "reset_reason", "segment_id",
                               "history_available_steps", "history_span_min"]],
                    on=["session", "window_start"], how="left", validate="one_to_one")
    cov = cov.merge(meta_online[["session", "window_start", "reset", "reset_reason", "segment_id",
                                 "history_available_steps"]].rename(columns={
                                     "reset": "reset_online", "reset_reason": "reset_reason_online",
                                     "segment_id": "segment_id_online",
                                     "history_available_steps": "history_available_steps_online"}),
                    on=["session", "window_start"], how="left", validate="one_to_one")
    cov = cov.rename(columns={"reset": "reset_offline", "reset_reason": "reset_reason_offline",
                              "segment_id": "segment_id_offline",
                              "history_available_steps": "history_available_steps_offline"})
    cov["split_epoch"] = cov["split"]
    cov["dominant_attack_audit_only"] = cov["dominant"]
    cov["old_scored_manifest"] = cov["scored"]
    cov = cov.drop(columns=["split", "dominant"])
    _write_csv(out / "coverage_state.csv", cov)
    state_off = cov["state_offline"].value_counts().to_dict()
    state_on = cov["state_online"].value_counts().to_dict()
    coverage_summary = {
        "run_id": run_id,
        "sessions": sessions_meta,
        "totals": {
            "sessions": len(sessions),
            "full_windows": int(len(cov)), "full_flows": int(len(flows)),
            "scored_windows": int(manifest.shape[0]), "scored_flows": n_scored,
            "unscored_windows": int(len(cov) - manifest.shape[0]),
            "unscored_flows": int(len(flows) - n_scored),
            "offline_state_counts": {k: int(v) for k, v in state_off.items()},
            "online_state_counts": {k: int(v) for k, v in state_on.items()},
            "empty_windows_offline": int((cov["state_offline"] == "empty").sum()),
            "empty_windows_online": int((cov["state_online"] == "empty").sum()),
            "pending_only_windows_online": int((cov["state_online"] == "pending_only").sum()),
            "error_windows": int((cov["state_offline"] == "error").sum()),
            "invalid_rows": int((~flows["valid"]).sum()),
            "old_7class_rule_selected_audit": int(cov["old_7class_rule_selected_audit"].sum()),
            "old_rule_and_manifest": int((cov["old_7class_rule_selected_audit"] & cov["scored"]).sum()),
            "old_rule_not_manifest": int((cov["old_7class_rule_selected_audit"] & ~cov["scored"]).sum()),
            "manifest_not_old_rule": int((~cov["old_7class_rule_selected_audit"] & cov["scored"]).sum()),
        },
        "by_split_epoch_windows": {k: int(v) for k, v in cov["split_epoch"].value_counts().items()},
        "by_split_epoch_flows": {k: int(v) for k, v in flows["split_start"].value_counts().items()},
        "dominant_attack_full_audit": {k: int(v) for k, v in cov["dominant_attack_audit_only"].value_counts().items()},
        "dominant_attack_scored_audit": {k: int(v) for k, v in cov.loc[cov["scored"], "dominant_attack_audit_only"].value_counts().items()},
        "old_coverage": {
            "old_windows": int(manifest.shape[0]), "full_windows": int(len(cov)),
            "window_coverage_fraction": float(manifest.shape[0] / len(cov)),
            "old_flows": n_scored, "full_flows": int(len(flows)), "flow_coverage_fraction": float(n_scored / len(flows)),
            "unscored_normal_windows_missing_from_old": int((~cov["scored"]).sum()),
            "note": "old selected-only sample composition differs; do not attribute metric changes to model without full-timeline report",
        },
        "state_definitions": {
            "offline": "nonempty=flow starts in window; empty=no valid flow starts; error>=1 invalid row",
            "online": "nonempty>=1 completed flow visible at cutoff; pending_only=0 visible but in-flight>0; empty=neither; error>=1 invalid row",
            "capture_missing": "minutes outside a session span are not materialized; gaps between files/days are not windows",
            "empty_caveat": "no per-minute capture health log; empty is observed-zero-flow, not packet-verified capture uptime",
        },
    }
    write_json(out / "coverage_summary.json", coverage_summary)

    valid = flows[flows["valid"]]
    durs = valid["duration_us"].to_numpy(dtype=np.float64)
    avail = {
        "run_id": run_id,
        "n_valid_flows": int(len(valid)), "n_invalid_flows": int((~flows["valid"]).sum()),
        "n_negative_duration_sentinels": int(flows["duration_negative_sentinel"].sum()),
        "duration_us": {
            "min": float(durs.min()), "p50": float(np.percentile(durs, 50)),
            "p95": float(np.percentile(durs, 95)), "p99": float(np.percentile(durs, 99)),
            "max": float(durs.max()), "mean": float(durs.mean()),
            "n_zero": int((durs == 0).sum()), "n_negative_or_nan": int((~np.isfinite(durs) | (durs < 0)).sum()),
        },
        "offline_full_flow": {
            "assignment": "flow_start_window",
            "n_assigned": int(len(valid) - int(valid["pending_online"].sum())) if False else int(len(valid)),
            "n_backfilled_unavailable_at_start_cutoff": int(valid["cross_window_offline"].sum()),
            "fraction_backfilled": float(valid["cross_window_offline"].mean()),
            "n_cross_split_offline": int(valid["cross_split_offline"].sum()),
            "n_end_beyond_session": int(valid["end_beyond_session"].sum()),
            "interpretation": "offline full-flow uses end-of-flow totals at the start window; flagged, non-causal",
        },
        "online_complete_only": {
            "assignment": "availability_window (first cutoff >= flow_end, clamped >= flow_start_window)",
            "n_visible_by_session_end": int((~valid["pending_online"]).sum()),
            "n_pending_at_session_end": int(valid["pending_online"].sum()),
            "fraction_pending": float(valid["pending_online"].mean()),
            "n_cross_split_online": int(valid["cross_split_online"].sum()),
            "partial_flow_snapshots": "unavailable in CICIDS2017; pending flows are counted, not backfilled",
            "n_visible_scored_flows": int(online_finite_scored.sum()),
            "n_pending_scored_flows": int((~online_finite_scored).sum()),
        },
        "by_session": {
            short: {
                "n_flows": int((valid["session"] == short).sum()),
                "n_backfilled": int(valid.loc[valid["session"] == short, "cross_window_offline"].sum()),
                "n_pending": int(valid.loc[valid["session"] == short, "pending_online"].sum()),
                "n_cross_split_offline": int(valid.loc[valid["session"] == short, "cross_split_offline"].sum()),
                "n_cross_split_online": int(valid.loc[valid["session"] == short, "cross_split_online"].sum()),
            } for short in session_shorts
        },
        "cutoff_inclusive": True,
        "used_in_primary_same_sample_diff": "offline_full_flow (keeps identical 704,738 scored flows/windows as old)",
        "recommended_for_M3": "online_complete_only (causal); retrain and report separately; strict scoring should exclude cross-split flows (flag provided)",
    }
    write_json(out / "availability_summary.json", avail)
    # availability sample: boundary / backfill / cross-split / pending examples
    cand = valid[(valid["cross_window_offline"]) | (valid["pending_online"]) | (valid["cross_split_online"]) | (valid["cross_split_offline"])].head(200)
    if cand.empty:
        cand = valid.head(20)
    avail_sample = cand[["session", "record", "flow_start", "flow_end", "flow_start_window", "avail_window",
                         "cross_window_offline", "pending_online", "cross_split_offline", "cross_split_online",
                         "end_beyond_session", "split_start", "split_end", "split_avail", "y"]].copy()
    avail_sample["available_at"] = avail_sample["flow_end"]
    avail_sample["window_cutoff_offline"] = avail_sample["flow_start_window"] + pd.Timedelta(minutes=1)
    avail_sample["window_cutoff_online"] = avail_sample["avail_window"] + pd.Timedelta(minutes=1)
    _write_csv(out / "availability_fields_sample.csv", avail_sample)
    _write_csv(out / "split_epochs.csv", cov[["session", "window_start", "window_cutoff", "split_epoch",
                                               "scored", "dominant_attack_audit_only", "n_started",
                                               "n_offline_visible", "n_online_visible", "n_backfilled",
                                               "n_inflight_at_cutoff", "n_pending_session_end",
                                               "state_offline", "state_online", "old_7class_rule_selected_audit"]])

    # ------------------------------------------------------------------ graph alignment (old topology vs new graph.py)
    graph_align = _graph_alignment(old, old_meta, flows, old_to_full, full_nolabel_raw, old_grid)
    write_json(out / "graph_alignment.json", graph_align)

    # ------------------------------------------------------------------ real as-of + replay checks
    asof_real = _asof_real(cfg, flows, flows_stream, full_nolabel_raw, online_raw, grid_df, session="Tue",
                           cutoff_ts=pd.Timestamp("2017-07-04 10:10:00"))
    write_json(out / "asof_real.json", asof_real)
    replay_align = _replay_alignment(cfg, flows_stream, full_nolabel_raw, online_raw, grid_df, session="Tue")
    write_json(out / "replay_alignment.json", replay_align)

    # ------------------------------------------------------------------ label invariance
    label_inv = _label_invariance(cfg, flows, flows_stream, grid_df, full_nolabel_raw, online_raw,
                                  full_label_raw, old_meta, old_to_full, session_shorts)
    write_json(out / "label_invariance.json", label_inv)

    # ------------------------------------------------------------------ sample feature frames
    _write_sample_frames(out, cfg, flows, old_meta, old_to_full, old_scored, sel_scored, full_scored, online_scored,
                         full_nolabel_raw, old, vocab, window_ids_scored, session_shorts)

    # ------------------------------------------------------------------ tests
    tests_cmd = [sys.executable, "-B", "-m", "unittest"] + [
        "tests.p2." + Path(t).stem for t in cfg["tests"]["files"]
    ] + ["-v"]
    t_test = time.time()
    proc = subprocess.run(tests_cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    test_output = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (out / "test_output.txt").write_text(test_output, encoding="utf-8")
    import re
    m = re.search(r"Ran (\d+) tests?", test_output)
    n_tests = int(m.group(1)) if m else None
    suite_ok = proc.returncode == 0 and "OK" in test_output and "FAILED" not in test_output
    m2_cmd_str = ".venv/bin/python -B -m unittest " + " ".join(
        "tests.p2." + Path(t).stem for t in cfg["tests"]["files"]) + " -v"
    tests_summary = {
        "command": m2_cmd_str,
        "argv": tests_cmd, "cwd": str(ROOT), "exit_code": proc.returncode,
        "tests_run": n_tests, "passed": bool(suite_ok),
        "output_file": "test_output.txt", "elapsed_s": round(time.time() - t_test, 2),
        "test_files": [str(t) for t in cfg["tests"]["files"]],
    }
    asof_tests = {
        "run_id": run_id, "unittest": tests_summary,
        "real_data_asof_tuesday": asof_real,
        "replay_alignment_tuesday": replay_align,
        "label_invariance": label_inv,
        "old_reproduction": old_rep,
        "graph_alignment": graph_align,
        "overall_pass": bool(suite_ok and asof_real.get("passed") and replay_align.get("passed")
                             and label_inv.get("passed") and old_rep.get("passed_atol_1e-5")
                             and graph_align.get("passed")),
    }
    write_json(out / "asof_tests.json", asof_tests)

    # ------------------------------------------------------------------ report / reproduce / manifest / checksums
    _write_report(out, cfg, run_id, t_start_wall, protocol, sessions_meta, coverage_summary,
                  availability_summary=avail, fit_scope=fit_scope, diff_summary=diff_summary_doc,
                  old_rep=old_rep, old_align=old_align, graph_align=graph_align, label_inv=label_inv,
                  asof_real=asof_real, replay_align=replay_align, tests_summary=tests_summary,
                  per_file=per_file, schema=schema, n_scored=n_scored, n_full=len(flows))
    _write_reproduce(out, run_id)
    # artifacts + manifest
    artifact_files = sorted([p for p in out.rglob("*") if p.is_file() and p.name not in ("manifest.json", "checksums.txt")])
    artifacts = {}
    for p in artifact_files:
        rel = str(p.relative_to(out))
        artifacts[rel] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
    end_wall = now_iso()
    manifest_doc = {
        "run_id": run_id, "stage": "M2", "status": "ok" if asof_tests["overall_pass"] else "completed_with_failures",
        "started_at": t_start_wall, "ended_at": end_wall, "elapsed_s": round(time.time() - t_start, 1),
        "guide": protocol["guide"], "feature_version": cfg["feature_version"],
        "git_head": _git_head(), "git_status_short_sha256": _git_status_hash(),
        "host": {"platform": platform.platform(), "python": sys.version.split()[0],
                 "machine": platform.machine(), "cpu_count": os.cpu_count()},
        "environment": {"python": sys.version.split()[0], "pandas": pd.__version__,
                        "numpy": np.__version__, "pyyaml": yaml.__version__},
        "device": "cpu", "seeds": [], "model_training": "not_run_in_M2",
        "code_sha256": code_hashes, "config_sha256": sha256_file(cfg_path),
        "inputs_sha256": input_hashes,
        "data": {
            "raw_files": per_file,
            "scored_windows": 284, "scored_flows": n_scored,
            "full_windows": int(len(grid_df)), "full_flows": int(len(flows)),
            "split_windows": {k: int(v) for k, v in manifest["split"].value_counts().items()},
            "split_flows": {k: int(v) for k, v in manifest.groupby("split")["flows"].sum().items()},
            "sessions": session_shorts,
        },
        "history": {"protocol": cfg["history"], "reset": cfg["reset"], "availability": cfg["availability"],
                    "split_epochs": cfg["split_epochs"]},
        "fit_scope": fit_scope,
        "denominators": {"scored_flows_compared": n_scored, "scored_windows": 284,
                         "full_flows": int(len(flows)), "full_windows": int(len(grid_df)),
                         "old_recon_flows": int(len(old_feats)), "old_fit_temporal_n": int(old["temporal_n"])},
        "checks": {"old_reproduction": old_rep, "old_alignment": old_align,
                   "graph_alignment": graph_align, "label_invariance": label_inv,
                   "asof_real": asof_real, "replay_alignment": replay_align,
                   "unittest": tests_summary},
        "commands": {
            "build": {"argv": [".venv/bin/python", "-B", "scripts/p2/build_stream.py", "--run-id", run_id,
                               "--config", "configs/p2/features.yaml"],
                      "exit_code": 0, "cwd": str(ROOT)},
            "tests": tests_summary,
            "reproduce": "bash results/p2/m2_history_<new_run_id>/reproduce.sh <new_run_id>",
        },
        "artifacts": artifacts,
        "limitations": [
            "No model retraining in M2; no metric gains claimed.",
            "CICIDS2017 lacks partial-flow snapshots: online mode uses completed flows only; in-flight flows are counted, not backfilled.",
            "Clock correction is schedule-supported and not packet-verified; validated against frozen P0-2 manifest.",
            "Empty windows cannot be distinguished from brief capture gaps without a per-minute capture log; zero empty windows occur in these five sessions.",
            f"Old selected-only window selection is label-derived; full-grid results include {len(grid_df)-int(manifest.shape[0])} previously unselected normal/other windows and are not directly comparable to old model metrics.",
            "Cross-split flows are flagged; strict M3 scoring should exclude them; offline full-flow includes them at start windows (same as old).",
            "Fit-scope primary uses train scored windows for apples-to-apples; if M3 trains on full-grid windows it must refit on the train split epoch.",
            "Old test set has been observed repeatedly; only development/regression use.",
        ],
    }
    write_json(out / "manifest.json", manifest_doc)
    # checksums after manifest
    check_files = sorted([p for p in out.rglob("*") if p.is_file() and p.name != "checksums.txt"])
    lines = [f"{sha256_file(p)}  {str(p.relative_to(out))}" for p in check_files]
    (out / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] elapsed={round(time.time()-t_start,1)}s status={manifest_doc['status']} "
          f"tests={tests_summary['tests_run']} passed={asof_tests['overall_pass']}", flush=True)
    return 0 if manifest_doc["status"] == "ok" else 1


# ---------------------------------------------------------------------------
# Auxiliary checks
# ---------------------------------------------------------------------------
def _git_head() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _git_status_hash() -> Optional[str]:
    try:
        s = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
        return hashlib.sha256(s.encode()).hexdigest()
    except Exception:
        return None


def _graph_alignment(old: dict, old_meta: pd.DataFrame, flows: pd.DataFrame,
                     old_to_full: np.ndarray, full_nolabel_raw: np.ndarray,
                     old_grid: pd.DataFrame) -> dict:
    """Rebuild graphs with graph.py from old endpoint order and compare with frozen old graphs."""
    import torch
    from scripts.p2.graph import build_window_graph, legacy_edge_counts, role_edge_counts
    old_dir = ROOT / "results/activity_clock/activity"
    graphs = torch.load(old_dir / "graphs.pt", weights_only=False)
    stats = old["stats"]
    h_mean, h_scale = stats["host_mean"], stats["host_scale"]
    s_mean, s_scale = stats["service_mean"], stats["service_scale"]
    idx = 0
    n_win = 0
    mism = {"hosts": 0, "services": 0, "flows": 0, "legacy_host_edges": 0,
            "legacy_service_edges": 0, "role_counts": 0}
    max_h = max_s = max_t = 0.0
    for g in graphs:
        n = int(g["flow"].x.shape[0])
        w = pd.Timestamp(g.window)
        old_rows = np.arange(idx, idx + n)
        idx += n
        if n == 0:
            continue
        full_rows = old_to_full[old_rows]
        sub = flows.iloc[full_rows]
        our = build_window_graph(
            sub, window_start=w, session=str(g.split), split=str(g.split),
            flow_x=None, temporal=full_nolabel_raw[full_rows],
            y=sub["y"].to_numpy(),
        )
        old_hosts = [str(x) for x in g.host_ips]
        old_services = [str(x) for x in g.service_keys]
        if our.hosts.tolist() != old_hosts:
            mism["hosts"] += 1
        if our.services.tolist() != old_services:
            mism["services"] += 1
        if our.n_flows != n:
            mism["flows"] += 1
        old_host_ei = g["flow", "to", "host"].edge_index.numpy().astype(np.int64)
        old_svc_ei = g["flow", "to", "service"].edge_index.numpy().astype(np.int64)
        our_legacy = our.edge_index_dict("legacy")
        if not np.array_equal(our_legacy[("flow", "to", "host")], old_host_ei):
            mism["legacy_host_edges"] += 1
        if not np.array_equal(our_legacy[("flow", "to", "service")], old_svc_ei):
            mism["legacy_service_edges"] += 1
        rc = role_edge_counts(our)
        if (rc.get("flow|to_src_host|host") != n or rc.get("flow|to_dst_host|host") != n
                or rc.get("flow|to_service|service") != n):
            mism["role_counts"] += 1
        # host/service raw features -> old train-fit standardization
        our_h_std = ((our.host_x.astype(np.float64) - h_mean) / h_scale).astype(np.float32)
        our_s_std = ((our.service_x.astype(np.float64) - s_mean) / s_scale).astype(np.float32)
        max_h = max(max_h, float(np.abs(our_h_std - g["host"].x.numpy()).max()))
        max_s = max(max_s, float(np.abs(our_s_std - g["service"].x.numpy()).max()))
        # temporal: standardize with old train fit and compare to old graph temporal
        x_t = full_nolabel_raw[full_rows].astype(np.float64).copy()
        x_t[:, LOG1P_INDICES] = np.log1p(np.maximum(x_t[:, LOG1P_INDICES], 0))
        t_std = np.clip((x_t - old["temporal_mean"]) / old["temporal_scale"], -20, 20).astype(np.float32)
        max_t = max(max_t, float(np.abs(t_std - g["flow"].temporal.numpy()).max()))
        n_win += 1
    return {
        "n_windows_checked": n_win, "mismatches": {k: int(v) for k, v in mism.items()},
        "max_abs_host_std_diff": float(max_h), "max_abs_service_std_diff": float(max_s),
        "max_abs_temporal_std_diff": float(max_t),
        "max_abs_temporal_oldfit_diff_informational": float(max_t),
        "passed": bool(all(v == 0 for v in mism.values()) and max_h <= 1e-5 and max_s <= 1e-5),
        "note": "graph.py rebuilds legacy G0 shared edges from original endpoint roles; host/service standardized with old train fit for topology/node-feature validation only. Temporal difference is expected (history changed) and is not part of the graph pass.",
    }


def _asof_real(cfg: dict, flows: pd.DataFrame, flows_stream: pd.DataFrame,
               full_nolabel_raw: np.ndarray, online_raw: np.ndarray, grid_df: pd.DataFrame,
               session: str, cutoff_ts: pd.Timestamp) -> dict:
    """Real-data as-of check on one session: append future does not change past outputs."""
    f = flows_stream[flows_stream["session"] == session].reset_index(drop=True)
    g = grid_df[grid_df["session"] == session].sort_values("window_start")
    grid = g["window_start"].tolist()
    split_map = dict(zip(g["window_start"], g["split"]))
    dom_map = dict(zip(g["window_start"], g["dominant"]))
    before = [w for w in grid if w <= cutoff_ts]
    if not before:
        return {"session": session, "passed": False, "reason": "cutoff before session"}
    full_off = run_stream(f, grid, session=session, mode="offline", split_by_window=split_map,
                          dominant_by_window=None, timeout_min=int(cfg["reset"]["on_gap_gt_min"]))[0]
    trunc_off = run_stream(f, before, session=session, mode="offline", split_by_window=split_map,
                           dominant_by_window=None, timeout_min=int(cfg["reset"]["on_gap_gt_min"]))[0]
    mask_off = (f["flow_start_window"] <= cutoff_ts).to_numpy()
    cmp_off = _compare_arrays(full_off[mask_off], trunc_off[mask_off], float(cfg["alignment"]["float_atol"]))
    # compare to the stored full variant as well
    stored_off = full_nolabel_raw[f["row_id"].to_numpy()]
    cmp_stored = _compare_arrays(stored_off[mask_off], trunc_off[mask_off], float(cfg["alignment"]["float_atol"]))
    full_on = run_stream(f, grid, session=session, mode="online", split_by_window=split_map,
                         dominant_by_window=None, timeout_min=int(cfg["reset"]["on_gap_gt_min"]))[0]
    trunc_on = run_stream(f, before, session=session, mode="online", split_by_window=split_map,
                          dominant_by_window=None, timeout_min=int(cfg["reset"]["on_gap_gt_min"]))[0]
    mask_on = (f["avail_window"] <= cutoff_ts).to_numpy()
    cmp_on = _compare_arrays(full_on[mask_on], trunc_on[mask_on], float(cfg["alignment"]["float_atol"]))
    stored_on = online_raw[f["row_id"].to_numpy()]
    cmp_on_stored = _compare_arrays(stored_on[mask_on], trunc_on[mask_on], float(cfg["alignment"]["float_atol"]))
    # cross-boundary flows: start <= cutoff < avail
    cross = ((f["flow_start_window"] <= cutoff_ts) & (f["avail_window"] > cutoff_ts)).to_numpy()
    cross_in_trunc = int(np.isfinite(trunc_on[cross]).all(axis=1).sum()) if cross.any() else 0
    cross_in_full = int(np.isfinite(full_on[cross]).all(axis=1).sum()) if cross.any() else 0
    return {
        "session": session, "cutoff_window": str(cutoff_ts),
        "windows_full": int(len(grid)), "windows_truncated": int(len(before)),
        "flows_session": int(len(f)),
        "offline_compare_truncated_vs_full_earlier_flows": {
            "n_flows_compared": int(mask_off.sum()), **cmp_off},
        "offline_truncated_vs_stored_full_variant": {
            "n_flows_compared": int(mask_off.sum()), **cmp_stored},
        "online_compare_truncated_vs_full_earlier_flows": {
            "n_flows_compared": int(mask_on.sum()), **cmp_on},
        "online_truncated_vs_stored_full_variant": {
            "n_flows_compared": int(mask_on.sum()), **cmp_on_stored},
        "cross_boundary_flows_start_le_cutoff_lt_avail": int(cross.sum()),
        "cross_boundary_visible_in_truncated_online": cross_in_trunc,
        "cross_boundary_visible_in_full_online": cross_in_full,
        "passed": bool(cmp_off["passed"] and cmp_stored["passed"] and cmp_on["passed"]
                       and cmp_on_stored["passed"] and cross_in_trunc == 0 and cross_in_full == int(cross.sum())),
        "note": "Tuesday session only (488 windows, 445,905 flows); unit tests cover synthetic all-mode cases",
    }


def _replay_alignment(cfg: dict, flows_stream: pd.DataFrame, full_nolabel_raw: np.ndarray,
                      online_raw: np.ndarray, grid_df: pd.DataFrame, session: str) -> dict:
    f = flows_stream[flows_stream["session"] == session].reset_index(drop=True)
    g = grid_df[grid_df["session"] == session].sort_values("window_start")
    grid = g["window_start"].tolist()
    split_map = dict(zip(g["window_start"], g["split"]))
    tol = float(cfg["alignment"]["float_atol"])
    out = {"session": session, "n_flows": int(len(f)), "n_windows": int(len(grid)), "atol": tol}
    for mode, stored in (("offline", full_nolabel_raw), ("online", online_raw)):
        batch, mb = run_stream(f, grid, session=session, mode=mode, split_by_window=split_map,
                               timeout_min=int(cfg["reset"]["on_gap_gt_min"]))
        stream, ms = replay_windows(f, grid, session=session, mode=mode, split_by_window=split_map,
                                    timeout_min=int(cfg["reset"]["on_gap_gt_min"]))
        cmp_bs = _compare_arrays(batch, stream, tol)
        stored_f = stored[f["row_id"].to_numpy()]
        cmp_stored = _compare_arrays(batch, stored_f, tol)
        out[mode] = {"batch_vs_replay": cmp_bs, "batch_vs_stored_variant": cmp_stored,
                     "meta_equal": bool(mb.equals(ms))}
    out["passed"] = bool(all(out[m][k]["passed"] for m in ("offline", "online")
                             for k in ("batch_vs_replay", "batch_vs_stored_variant"))
                         and out["offline"]["meta_equal"] and out["online"]["meta_equal"])
    return out


def _label_invariance(cfg: dict, flows: pd.DataFrame, flows_stream: pd.DataFrame,
                      grid_df: pd.DataFrame, full_nolabel_raw: np.ndarray,
                      online_raw: np.ndarray, full_label_raw: np.ndarray,
                      old_meta: pd.DataFrame, old_to_full: np.ndarray,
                      session_shorts: Sequence[str]) -> dict:
    """Perturb y after freezing split; label-free features/graphs must be unchanged."""
    from scripts.p2.graph import build_window_graph, graph_fingerprint
    perm = flows.copy()
    perm["y"] = np.where(perm["y"].to_numpy() >= 0, (perm["y"].to_numpy() + 1) % 5, perm["y"].to_numpy())
    perm["label7"] = np.where(perm["y"].to_numpy() >= 0,
                              np.array(CLASSES)[np.maximum(perm["y"].to_numpy(), 0)], perm["label7"].to_numpy())
    # stream inputs are label-free; rerun to prove it at the feature-hash level
    ps = perm[["row_id", "session", "flow_start_window", "avail_window"]].copy()
    ps["src"] = perm["src_code"].to_numpy()
    ps["dst"] = perm["dst_code"].to_numpy()
    ps["service"] = perm["svc_code"].to_numpy()
    nl_perm, _ = run_variant_by_session(ps, grid_df, mode="offline", reset_on_dominant=False,
                                        timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=session_shorts)
    on_perm, _ = run_variant_by_session(ps, grid_df, mode="online", reset_on_dominant=False,
                                        timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=session_shorts)
    hashes = {
        "full_nolabel_orig": _hash_feature_array(full_nolabel_raw),
        "full_nolabel_permuted_y": _hash_feature_array(nl_perm),
        "online_full_nolabel_orig": _hash_feature_array(online_raw),
        "online_full_nolabel_permuted_y": _hash_feature_array(on_perm),
        "y_orig": hashlib.sha256(flows["y"].to_numpy().tobytes()).hexdigest(),
        "y_permuted": hashlib.sha256(perm["y"].to_numpy().tobytes()).hexdigest(),
    }
    features_same = bool(hashes["full_nolabel_orig"] == hashes["full_nolabel_permuted_y"]
                         and hashes["online_full_nolabel_orig"] == hashes["online_full_nolabel_permuted_y"])
    # graph fingerprints for all scored windows with y vs permuted y
    scored_windows = sorted(old_meta["window_1min"].unique())
    old_idx_by_window = {w: np.where(old_meta["window_1min"].to_numpy() == w)[0] for w in scored_windows}
    graph_hash_orig = hashlib.sha256()
    graph_hash_perm = hashlib.sha256()
    for w in scored_windows:
        rows = old_to_full[old_idx_by_window[w]]
        a = build_window_graph(flows.iloc[rows], window_start=w,
                               temporal=full_nolabel_raw[rows], y=flows.iloc[rows]["y"].to_numpy())
        b = build_window_graph(flows.iloc[rows], window_start=w,
                               temporal=full_nolabel_raw[rows], y=perm.iloc[rows]["y"].to_numpy())
        graph_hash_orig.update(graph_fingerprint(a).encode())
        graph_hash_perm.update(graph_fingerprint(b).encode())
    graph_same = bool(graph_hash_orig.hexdigest() == graph_hash_perm.hexdigest())
    # legacy label-reset diagnostic: labels changed -> dominant changes -> features change
    diag_session = "Tue"
    g_sub = grid_df[grid_df["session"] == diag_session].sort_values("window_start").copy()
    # A uniform bijection would preserve the change-point pattern (and thus the
    # reset pattern).  Collapse every window's label-derived dominant to "Normal"
    # (a valid label edit) so dominant-change reset boundaries disappear.
    g_perm = g_sub.copy()
    g_perm["dominant"] = "Normal"
    f_sub = flows_stream[flows_stream["session"] == diag_session]
    lab_orig, _ = run_variant_by_session(f_sub, g_sub, mode="offline", reset_on_dominant=True,
                                         timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=[diag_session])
    lab_perm, _ = run_variant_by_session(f_sub, g_perm, mode="offline", reset_on_dominant=True,
                                         timeout_min=int(cfg["reset"]["on_gap_gt_min"]), sessions=[diag_session])
    diag = {
        "session": diag_session,
        "n_flows": int(len(f_sub)),
        "hash_legacy_label_reset_orig": _hash_feature_array(lab_orig),
        "hash_legacy_label_reset_collapsed_dominant": _hash_feature_array(lab_perm),
        "changed_under_label_edit": bool(_hash_feature_array(lab_orig) != _hash_feature_array(lab_perm)),
        "note": "diagnostic only; full_label_reset is not a candidate",
    }
    return {
        "perturbation": "y -> (y+1)%5 for y>=0; split manifest, windows, topology, timings unchanged",
        "feature_hashes": hashes,
        "label_free_features_unchanged": features_same,
        "graph_fingerprints_scored_windows": {
            "n_windows": len(scored_windows),
            "orig_sha256": graph_hash_orig.hexdigest(), "permuted_y_sha256": graph_hash_perm.hexdigest(),
            "label_free_graphs_unchanged": graph_same,
        },
        "legacy_label_reset_diagnostic": diag,
        "passed": bool(features_same and graph_same and diag["changed_under_label_edit"]),
    }


def _anonymize_ip(x: str) -> str:
    return "h_" + hashlib.sha256(str(x).encode()).hexdigest()[:10]


def _write_sample_frames(out: Path, cfg: dict, flows: pd.DataFrame, old_meta: pd.DataFrame,
                         old_to_full: np.ndarray, old_scored: np.ndarray, sel_scored: np.ndarray,
                         full_scored: np.ndarray, online_scored: np.ndarray,
                         full_nolabel_raw: np.ndarray, old: dict,
                         vocab: dict, window_ids_scored: pd.Series, session_shorts: Sequence[str]) -> None:
    """Small feature frames + deterministic sampled flow feature table (local anonymized keys)."""
    frame_dir = out / "sample_feature_frames"
    frame_dir.mkdir(exist_ok=True)
    # window-level diff to pick max-changed windows
    d = np.max(np.abs(full_scored.astype(np.float64) - old_scored.astype(np.float64)), axis=1)
    wdf = pd.DataFrame({"window": window_ids_scored.to_numpy(), "d": d}).groupby("window")["d"].max()
    max_windows = wdf.sort_values(ascending=False).head(3).index.tolist()
    sample_windows = []
    for w in [pd.Timestamp("2017-07-04 08:53:00"), pd.Timestamp("2017-07-04 09:19:00"),
              pd.Timestamp("2017-07-04 14:09:00"), pd.Timestamp("2017-07-07 15:56:00")] + max_windows:
        if w not in sample_windows:
            sample_windows.append(w)
    # map scored full rows to old order via key
    old_pos = {k: i for i, k in enumerate(zip(old_meta["session"].astype(str), old_meta["record"]))}
    for w in sample_windows:
        w = pd.Timestamp(w)
        sub = flows[flows["flow_start_window"] == w]
        if sub.empty:
            continue
        rows = sub["row_id"].to_numpy()
        if len(rows) > 2500:
            rows = rows[:: max(1, len(rows) // 2500)][:2500]
        s = flows.iloc[rows].copy()
        out_df = pd.DataFrame({
            "session": s["session"].to_numpy(), "record": s["record"].to_numpy(),
            "window_1min": s["flow_start_window"].astype(str).to_numpy(),
            "split_epoch": s["split_start"].to_numpy(),
            "dominant_attack_audit_only": s["flow_start_window"].map(
                dict(zip(old_meta["window_1min"], old_meta["dominant"]))).to_numpy(),
            "y": s["y"].to_numpy(),
            "flow_start": s["flow_start"].astype(str).to_numpy(),
            "flow_end": s["flow_end"].astype(str).to_numpy(),
            "available_at": s["flow_end"].astype(str).to_numpy(),
            "window_cutoff_offline": (s["flow_start_window"] + pd.Timedelta(minutes=1)).astype(str).to_numpy(),
            "avail_window_online": s["avail_window"].astype(str).to_numpy(),
            "window_cutoff_online": (s["avail_window"] + pd.Timedelta(minutes=1)).astype(str).to_numpy(),
            "src_hash": [_anonymize_ip(x) for x in s["src"].to_numpy()],
            "dst_hash": [_anonymize_ip(x) for x in s["dst"].to_numpy()],
            "port": s["port"].to_numpy(), "proto": s["proto"].to_numpy(),
            "backfilled_offline": s["cross_window_offline"].to_numpy(),
            "pending_or_after_cutoff_online": (~s["avail_in_grid"]).to_numpy(),
            "cross_split_online": s["cross_split_online"].to_numpy(),
            "valid": s["valid"].to_numpy(),
        })
        # old and new features: map via key where available
        keys = list(zip(s["session"].astype(str), s["record"].astype(np.int64)))
        for ci, c in enumerate(TCOLS):
            out_df[f"full_nolabel_raw__{c}"] = full_nolabel_raw[rows, ci]
        # old/new raw where scored; fill old raw from old_scored via key
        old_idx = np.array([old_pos.get(k, -1) for k in keys])
        for ci, c in enumerate(TCOLS):
            vals = np.full(len(rows), np.nan, dtype=np.float32)
            m = old_idx >= 0
            vals[m] = old_scored[old_idx[m], ci]
            out_df[f"old_raw__{c}"] = vals
            vals2 = np.full(len(rows), np.nan, dtype=np.float32)
            vals2[m] = full_scored[old_idx[m], ci]
            out_df[f"full_nolabel_raw_scored__{c}"] = vals2
            vals3 = np.full(len(rows), np.nan, dtype=np.float32)
            vals3[m] = online_scored[old_idx[m], ci]
            out_df[f"online_full_nolabel_raw_scored__{c}"] = vals3
        out_df.to_csv(frame_dir / f"{w.strftime('%Y%m%d_%H%M')}.csv", index=False)
    # deterministic sampled flow feature table: every k-th scored flow
    step = max(1, len(old_meta) // 5000)
    idx = np.arange(0, len(old_meta), step)
    sdf = pd.DataFrame({
        "session": old_meta["session"].to_numpy()[idx],
        "record": old_meta["record"].to_numpy()[idx],
        "window_1min": old_meta["window_1min"].astype(str).to_numpy()[idx],
        "split": old_meta["split"].to_numpy()[idx],
        "y": old_meta["y"].to_numpy()[idx],
    })
    for ci, c in enumerate(TCOLS):
        sdf[f"old_{c}"] = old_scored[idx, ci]
        sdf[f"selected_nolabel_reset_{c}"] = sel_scored[idx, ci]
        sdf[f"full_nolabel_{c}"] = full_scored[idx, ci]
        sdf[f"online_full_nolabel_{c}"] = online_scored[idx, ci]
    sdf.to_csv(out / "sample_flow_features.csv.gz", index=False, compression="gzip")
    # window table with key history/reset info
    wmeta = old_meta.groupby("window_1min").agg(
        session=("session", "first"), split=("split", "first"), dominant=("dominant", "first"),
        n_flows=("y", "size")).reset_index()
    wmeta["old_history_reset_policy"] = "file/dominant/split/gap>5"
    wmeta.to_csv(out / "scored_windows.csv", index=False)


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(str(h) for h in headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join("" if x is None else str(x) for x in r) + " |")
    return "\n".join(lines)


def _write_report(out: Path, cfg: dict, run_id: str, started_at: str, protocol: dict,
                  sessions_meta: dict, coverage: dict, *, availability_summary: dict,
                  fit_scope: dict, diff_summary: dict, old_rep: dict, old_align: dict,
                  graph_align: dict, label_inv: dict, asof_real: dict, replay_align: dict,
                  tests_summary: dict, per_file: list, schema: dict, n_scored: int, n_full: int) -> None:
    cov = coverage["totals"]
    comp = diff_summary["compact"]
    lines: List[str] = []
    lines.append(f"# M2 历史特征重建报告｜p2_history_{run_id}")
    lines.append("")
    lines.append(f"生成时间：{now_iso()}（Asia/Shanghai）  ")
    lines.append(f"指南：[{cfg['guide']['path']}](../{cfg['guide']['path']})，187 行版本，SHA-256 `{cfg['guide']['sha256']}`  ")
    lines.append(f"协议：`results/p2/m2_history_{run_id}/protocol.json`（工作前写入）；配置：`configs/p2/features.yaml`（`{cfg['feature_version']}`）  ")
    lines.append("范围：只做 P2-M2 历史特征重建、建图接口、自动化测试与差异量化；**无模型训练、无权重/阈值修改、无旧结果覆盖、无 live 服务改动、无 git commit/push**。")
    lines.append("")
    lines.append("## 0. 结论摘要")
    lines.append("")
    lines.append(f"- 在 5 个 CICIDS2017 采集会话上建立完整 1 分钟网格：**{cov['full_windows']:,} 窗 / {cov['full_flows']:,} 流**；旧 selected-only 只覆盖 **{cov['scored_windows']} 窗 / {cov['scored_flows']:,} 流**（窗 {_pct(cov['scored_windows']/cov['full_windows'])}，流 {_pct(cov['scored_flows']/cov['full_flows'])}）。未选中的 {cov['unscored_windows']:,} 窗主要是正常交通。")
    lines.append(f"- 状态：offline `{cov['offline_state_counts']}`，online `{cov['online_state_counts']}`；空窗 offline {cov['empty_windows_offline']} / online {cov['empty_windows_online']}，pending_only {cov['pending_only_windows_online']}，error {cov['error_windows']}，非法行 {cov['invalid_rows']}。")
    lines.append(f"- 可用时刻：离线完整流模式有 **{availability_summary['offline_full_flow']['n_backfilled_unavailable_at_start_cutoff']:,}** 条流（{_pct(availability_summary['offline_full_flow']['fraction_backfilled'])}）在开始窗截止时并未结束，其完整统计被回填到开始窗（已标记，非因果）；在线完整流模式有 **{availability_summary['online_complete_only']['n_pending_at_session_end']:,}** 条流在会话结束时仍未完成（pending，不回填），跨切分流 online {availability_summary['online_complete_only']['n_cross_split_online']:,} / offline {availability_summary['offline_full_flow']['n_cross_split_offline']:,}。")
    lines.append(f"- 同评分样本（704,738 流、284 窗、offline 全流）旧历史 vs 连续无标签历史：任何一列变化的流占比 **{_pct(comp.get('old_vs_full_nolabel', {}).get('mean_fraction_changed', 0) if False else diff_summary['comparisons'].get('old_vs_full_nolabel|raw|same_scored_offline_full_flow', {}).get('by_split', {}).get('all', {}).get('fraction_rows_changed_any', 0.0))}**；逐列最大变化比例 {_pct(comp.get('old_vs_full_nolabel', {}).get('max_fraction_changed', 0.0))}。完整逐列结果见 `old_vs_new_diff.csv/json`。")
    lines.append(f"- 旧历史 vs 取消标签重置（仍 selected-only）：{'完全相同（0 变化）' if comp.get('old_vs_selected_nolabel_reset', {}).get('columns_changed', 1) == 0 else str(comp.get('old_vs_selected_nolabel_reset'))}；这给出反例：在本冻结切分中每个 file×split 内 `dominant_6` 恒定，**仅移除 dominant_6 重置不改变特征**；标签的真正影响来自 selected-only 选窗和标签派生切分边界，以及全时段中 normal/attack 主导类切换。")
    lines.append(f"- 全时段（{cov['full_windows']:,} 窗）`full_label_reset` vs `full_nolabel`：逐列最大变化比例 {_pct(comp.get('full_label_reset_vs_full_nolabel_full_timeline', {}).get('max_fraction_changed', 0.0))}，说明若在全网格上保留标签主导类重置会显著改变历史。")
    lines.append(f"- 标签不变性：固定切分后置换 y，无标签特征哈希一致={label_inv['label_free_features_unchanged']}，284 个评分窗图指纹一致={label_inv['graph_fingerprints_scored_windows']['label_free_graphs_unchanged']}；旧式标签重置在 Tue 上确实改变={label_inv['legacy_label_reset_diagnostic']['changed_under_label_edit']}（仅作反例/诊断）。")
    lines.append(f"- 测试：M2 四个文件 `unittest` 共 **{tests_summary['tests_run']}** 项，pass={tests_summary['passed']}（退出码 {tests_summary['exit_code']}）；真实数据 as-of（Tue 截断 vs 追加未来）pass={asof_real['passed']}；离线/流式逐键对齐 pass={replay_align['passed']}（整数完全相等，浮点 atol={replay_align['atol']:.0e}）；旧历史复算最大绝对差 {old_rep['max_abs_diff']:.2e}；图接口复算旧结构不匹配数 `{graph_align['mismatches']}`。")
    lines.append("")
    lines.append("## 1. 实现与共享路径")
    lines.append("")
    lines.append("- `scripts/p2/build_stream.py`：唯一历史实现 `FeatureStream`（读历史→计算特征→更新状态）。离线批量 `run_stream` 与流式 `replay_windows` 均调用同一 `FeatureStream`；训练缓存/回放/在线应复用同一实现。")
    lines.append("- 23 维历史列与旧 `TCOLS` 同名同序；旧代码 `history_features` 语义已逐列对齐（合成测试与旧图复算均验证）。")
    lines.append("- 归一化/填补/词表：历史列 log1p + z-score 仅在 **135 个 train 评分窗（201,720 流）** 上拟合；flow 76 沿用旧 train 拟合；全程不使用 val/test。另存 full train-epoch 拟合统计供 M3 若扩展到全网格训练时使用。")
    lines.append("- `scripts/p2/graph.py`：从原始端点按源/目的角色建边，不猜测缓存边顺序；G0 共享 host 边为 [src;dst]，G2 使用独立 `to_src_host` / `to_dst_host` / `to_service` 关系；A→A 保留两种角色；空窗/孤立流/单流/自环有测试。")
    lines.append("- 时钟：`raw clock hour < 6 -> +12h`（schedule-supported，非包级验证）；对 284 个评分窗精确复现 frozen `window_1min` 与 `offset_hours`，并复现旧图拓扑。")
    lines.append("")
    lines.append("## 2. 全时间网格、阶段与覆盖率")
    lines.append("")
    rows = []
    for sess, m in sessions_meta.items():
        rows.append([sess, m["grid_min"][:16], m["grid_max"][:16], f"{m['grid_windows']:,}", f"{m['scored_windows']:,}",
                     f"{m['flow_starts']:,}", f"{m['pending_session_end']:,}", f"{m['backfilled_flows_offline']:,}",
                     m["online_state_counts"]])
    lines.append(_md_table(["会话", "网格起", "网格止", "网格窗", "评分窗", "流(start)", "在线pending", "离线回填", "online状态"], rows))
    lines.append("")
    lines.append(f"全时段流量与窗口：{cov['full_flows']:,} 流 / {cov['full_windows']:,} 窗；评分窗 {cov['scored_windows']} / {cov['scored_flows']:,} 流；未评分 {cov['unscored_windows']:,} 窗 / {cov['unscored_flows']:,} 流。")
    lines.append(f"旧 7-class 选窗规则（Normal≥20、attack≥20、total≤15000）在全网格上命中 {cov['old_7class_rule_selected_audit']} 窗；与 frozen manifest 交集 {cov['old_rule_and_manifest']}，规则命中但 manifest 未选 {cov['old_rule_not_manifest']}，manifest 选但规则未命中 {cov['manifest_not_old_rule']}。旧选择标准是标签驱动的，不能用其样本构成评估模型收益。")
    lines.append(f"空窗语义：`empty` 表示观测会话内该分钟可见流为 0；CICIDS2017 无逐分钟采集健康日志，因此不能严格区分真实无流与短暂采集缺口。本次 5 个会话网格内空窗为 {cov['empty_windows_offline']}，该歧义未实际发生。会话外分钟（夜间/文件间）不物化，单独作为 capture_missing。")
    lines.append("")
    lines.append("## 3. 可用时刻：离线全流 vs 在线部分流")
    lines.append("")
    lines.append(f"- 定义：`flow_start`=纠正后起点；`flow_end = flow_start + Flow Duration(µs)`；`available_at = flow_end`；`window_cutoff = window_start + 1min`。")
    lines.append(f"- 在线模式：`flow_end <= cutoff`（含等号）才可见；可见窗为第一个 cutoff ≥ flow_end 的窗并夹到 ≥ 开始窗。CICIDS2017 发布记录没有部分流快照，因此在线模式**只用完成流**，in-flight 流只计数/标 pending，不虚构前缀特征。")
    lines.append(f"- 离线模式（同评分样本比较用）：按 `flow_start` 归窗，完整流统计在 `flow_end` 前用于开始窗；不满足 `flow_end <= cutoff` 的流被标记 `cross_window_offline/backfilled`，共 {availability_summary['offline_full_flow']['n_backfilled_unavailable_at_start_cutoff']:,} 条（{_pct(availability_summary['offline_full_flow']['fraction_backfilled'])}）。")
    lines.append(f"- 在线 pending：会话结束仍未完成的流 {availability_summary['online_complete_only']['n_pending_at_session_end']:,} 条（{_pct(availability_summary['online_complete_only']['fraction_pending'])}）；在评分流中 online 可见 {availability_summary['online_complete_only']['n_visible_scored_flows']:,} / pending {availability_summary['online_complete_only']['n_pending_scored_flows']:,}。")
    lines.append(f"- 跨切分：online {availability_summary['online_complete_only']['n_cross_split_online']:,} 流，offline {availability_summary['offline_full_flow']['n_cross_split_offline']:,} 流；M3 严格评分建议排除 `cross_split_*`（字段已提供，未静默删除）。")
    lines.append(f"- 先读历史→预测→更新：当前窗不出现在自身历史中（首窗/重置窗全计数为 0、last_gap=61；测试覆盖）。")
    lines.append("")
    lines.append("## 4. 76+23 列审计")
    lines.append("")
    lines.append(f"- `feature_schema.json` 与 `feature_schema_flat.csv` 覆盖 {schema['counts']['flow_features']} 个 flow 特征、{schema['counts']['temporal_features']} 个历史特征、host 2 维、service 3 维；逐列记录来源、键、单位、缺失（train/val/test/全部）、缺失策略、可用时刻。")
    lines.append("- flow 76：来源 raw CICIDS2017 CSV；可用时刻为 flow_end（完整流记录；无部分流快照）；单位按 CICFlowMeter 约定（µs/bytes/packets/count/ratio 等，未逐包复核）；缺失按 train 中位数填补，缺失数已重算并与旧 fit_scope 对照。")
    lines.append("- history 23：来源为同段内过去可见窗的同键聚合；键为 ss=(src,service)、ds=(dst,service)、sd=(src,dst)、sh=(src)；可用时刻 window_cutoff；无缺失，未见键默认 0（last_gap=61）；不使用标签。")
    lines.append("- 详细缺失/常数/fallback 列见 `feature_schema_flat.csv`；flow 缺失总数：" + str({k: sum(e["missing"][k] for e in schema["flow_features"]) for k in ("all_scored", "train", "val", "test")}) + "。")
    lines.append("")
    lines.append("## 5. 旧历史 vs 取消标签重置 vs 连续历史（同评分样本与全时段）")
    lines.append("")
    lines.append("同评分样本：704,738 流 / 284 窗，offline 全流归窗，与旧图完全同一流集合。`old` 为旧 selected-only + file/dominant_6/split/gap>5 重置；`selected_nolabel_reset` 仅移除 dominant_6 重置；`full_nolabel` 为全网格连续无标签历史。")
    lines.append("")
    rows = []
    for name in ["old_vs_selected_nolabel_reset", "old_vs_full_nolabel",
                 "selected_nolabel_reset_vs_full_nolabel", "full_label_reset_vs_full_nolabel_same_scored"]:
        c = comp.get(name, {})
        top = c.get("top_columns", [])
        rows.append([name, c.get("n_flows"), c.get("columns_changed"),
                     _pct(c.get("mean_fraction_changed", 0.0)), _pct(c.get("max_fraction_changed", 0.0)),
                     "; ".join(f"{t['column']}={_pct(t['fraction_changed'])}" for t in top[:3])])
    lines.append(_md_table(["raw 对比", "n流", "变化列数", "平均列变化率", "最大列变化率", "Top列（变化流占比）"], rows))
    lines.append("")
    rows = []
    for name in ["old_std_vs_selected_nolabel_std", "old_std_vs_full_nolabel_std",
                 "full_label_reset_std_vs_full_nolabel_std"]:
        c = comp.get(name, {})
        rows.append([name, c.get("n_flows"), c.get("columns_changed"),
                     _pct(c.get("mean_fraction_changed", 0.0)), _pct(c.get("max_fraction_changed", 0.0))])
    lines.append(_md_table(["标准化对比（各自 train fit）", "n流", "变化列数", "平均列变化率", "最大列变化率"], rows))
    lines.append("")
    ft = comp.get("full_label_reset_vs_full_nolabel_full_timeline", {})
    lines.append(f"全时段（{cov['full_windows']:,} 窗 / {n_full:,} 流）：`full_label_reset` vs `full_nolabel` 逐列最大变化率 {_pct(ft.get('max_fraction_changed', 0.0))}，平均列变化率 {_pct(ft.get('mean_fraction_changed', 0.0))}；top: " + "; ".join(f"{t['column']}={_pct(t['fraction_changed'])}" for t in ft.get("top_columns", [])[:3]) + "。")
    ol = comp.get("online_full_nolabel_vs_offline_full_nolabel_overlap", {})
    lines.append(f"在线可见重叠流（排除 pending）：offline vs online 逐列最大变化率 {_pct(ol.get('max_fraction_changed', 0.0))}（n={ol.get('n_flows')}）；由于在线可见窗/样本不同，这是可用性口径差，不是模型增益。")
    lines.append("")
    lines.append(f"**样本构成警告**：旧 284 窗只含 attack-dominant 窗；连续历史的全网格含 {cov['unscored_windows']:,} 个未选窗（以 Normal 为主，且有非 5 类/低流量窗），并且 online 可见集合与 offline 不同。因此 M3 只能在**同一新协议重新训练**后比较，禁止把 `old_vs_new` 特征差异或样本变化当作模型提升；旧 0.6322 只作历史参照。")
    lines.append("")
    lines.append("## 6. 标签无关验证")
    lines.append("")
    lines.append(f"- 固定切分后置换 y（split manifest 不变）：无标签特征 full/online 哈希一致={label_inv['label_free_features_unchanged']}；284 个评分窗图指纹一致={label_inv['graph_fingerprints_scored_windows']['label_free_graphs_unchanged']}；y 哈希原={label_inv['feature_hashes']['y_orig'][:16]}… / 置换={label_inv['feature_hashes']['y_permuted'][:16]}…（确实改变）。")
    lines.append(f"- 反例/诊断：旧式 `full_label_reset` 在 Tue 上随标签主导类变化而改变={label_inv['legacy_label_reset_diagnostic']['changed_under_label_edit']}（说明标签重置本身不稳定；已从候选特征中剔除）。")
    lines.append("- 在线建图、窗筛选、历史重置、特征计算均不接收 y；阈值不在 M2 范围且未改动。split 是冻结实验元数据，重置按冻结 split epoch 执行；标签变化不重算 split。")
    lines.append("")
    lines.append("## 7. 测试与因果性证据")
    lines.append("")
    lines.append(f"- 单元测试命令：`{tests_summary['command']}`，{tests_summary['tests_run']} 项，exit={tests_summary['exit_code']}，passed={tests_summary['passed']}；输出见 `test_output.txt`，汇总见 `asof_tests.json`。")
    lines.append("- 覆盖：首窗/空窗/pending_only、读历史再更新、追加未来不改过去、跨界流无提前信息、固定切分改标签不变、split 重置、旧标签重置反例、细分段恢复=连续、离线/流式逐键对齐（整数精确/浮点 atol=1e-6 预算）、微图角色边数（A→B,B→A,A→A）、空窗/孤立流/自环、G0/G2 边关系。")
    lines.append(f"- 真实数据 as-of（Tue 488 窗 / 445,905 流）：截断 vs 追加未来，offline 比较 {asof_real['offline_compare_truncated_vs_full_earlier_flows']['n_flows_compared']:,} 流，int_mismatch={asof_real['offline_compare_truncated_vs_full_earlier_flows']['int_mismatch']}，float_max={asof_real['offline_compare_truncated_vs_full_earlier_flows']['float_max_abs_diff']:.2e}；online 比较 {asof_real['online_compare_truncated_vs_full_earlier_flows']['n_flows_compared']:,} 流，int_mismatch={asof_real['online_compare_truncated_vs_full_earlier_flows']['int_mismatch']}，float_max={asof_real['online_compare_truncated_vs_full_earlier_flows']['float_max_abs_diff']:.2e}；跨越截断的流 {asof_real['cross_boundary_flows_start_le_cutoff_lt_avail']:,} 条在截断在线输出中可见 {asof_real['cross_boundary_visible_in_truncated_online']}、完整输出中可见 {asof_real['cross_boundary_visible_in_full_online']:,}；passed={asof_real['passed']}。")
    lines.append(f"- 离线 vs 流式逐键对齐（Tue）：offline int_mismatch={replay_align['offline']['batch_vs_replay']['int_mismatch']}，float_max={replay_align['offline']['batch_vs_replay']['float_max_abs_diff']:.2e}；online int_mismatch={replay_align['online']['batch_vs_replay']['int_mismatch']}，float_max={replay_align['online']['batch_vs_replay']['float_max_abs_diff']:.2e}；passed={replay_align['passed']}。")
    lines.append(f"- 旧历史复算：与 frozen activity_clock/activity 图 temporal 最大绝对差 {old_rep['max_abs_diff']:.2e}（n={old_rep['n_flows']:,}，train fit n={old_rep['n_train_fit']}，frozen n={old_rep['temporal_n_frozen']}）；旧拓扑/标签/切分对齐不匹配 `{old_align}`。")
    lines.append(f"- 图接口复算旧图：{graph_align['n_windows_checked']} 评分窗，hosts/services/flows/legacy边/role计数不匹配 `{graph_align['mismatches']}`，host/service 标准化最大差 {graph_align['max_abs_host_std_diff']:.2e}/{graph_align['max_abs_service_std_diff']:.2e}，passed={graph_align['passed']}。")
    lines.append("")
    lines.append("## 8. 拟合范围与分母")
    lines.append("")
    lines.append(f"- 主 temporal fit：{fit_scope['primary_temporal_fit']['n_flows']:,} 流（135 train 评分窗）；old fit n={fit_scope['old_temporal_fit']['n_flows']:,}；full train-epoch 备选 fit n={fit_scope['full_train_epoch_alt_fit']['n_flows']:,}（窗数 {fit_scope['full_train_epoch_alt_fit']['n_windows']}，仅 train epoch）。")
    lines.append(f"- 分母：评分流 {n_scored:,} / 评分窗 284；全网格流 {n_full:,} / 窗 {cov['full_windows']:,}；旧图流 {old_rep['n_flows']:,}；旧 fit temporal_n {old_rep['temporal_n_frozen']:,}。")
    lines.append("- 未把 val/test 放入任何填补、标准化或词表；`fit_stats.npz` 保存各变体统计，`fit_scope.json` 记录范围与禁止项。")
    lines.append("")
    lines.append("## 9. 反例、限制与未完成项")
    lines.append("")
    lines.append("- **反例**：仅取消 `dominant_6` 重置在 selected-only 上可能零变化（本运行见上表）；标签影响主要来自选窗与全时段 normal/attack 切换；不能只改重置而忽略选窗。")
    lines.append("- **无部分流快照**：CICIDS2017 不能提供在线前缀统计，online 模式把未完成流计入 pending 而非构造部分流；若上线提流器能输出部分流，需另建 mode 并重测。")
    lines.append("- **时钟**：P0-2 clock 为 schedule-supported，未包级验证；本运行对 frozen 评分窗/旧图复算一致，但物理时区仍标未知。")
    lines.append("- **空窗/采集缺口**：无逐分钟采集健康日志；本次 5 会话无空窗，但框架中的 `empty` 仅表示观测零流，不能证明真实无流。")
    lines.append("- **跨切分流**：已标记，未静默删除；M3 需预注册 strict 规则（建议排除 `cross_split_online`），否则可能出现跨切分信息。")
    lines.append("- **未训练模型**：没有重训、调参或测试模型；旧测试集已被反复查看，仅可作开发回归。无独立终评数据。")
    lines.append("- **未完成**：M0/M1（由 lead/其他任务负责）、M3/M4 训练与配对、VM 移植均未执行；G3/G4 未启用。")
    lines.append("")
    lines.append("## 10. M3 应消费的接口与约束")
    lines.append("")
    lines.append("- 推荐主协议：`online_full_nolabel`（全网格、label-free、在线完成流可见、session/timeout/split 重置）；严格评分先排除 `cross_split_online` 与 `pending_online`；同一新协议重训所有基线，不直接沿用旧 0.6322 结论。")
    lines.append("- 若 M3 采用 full-grid 训练（含未选 normal 窗），必须用 `full_train_epoch_alt_fit` 重拟合或按 M3 冻结训练折重拟；不能把 train scored-only 统计套到全网格。")
    lines.append("- 若先做同评分样本的受控历史消融，使用 `full_nolabel`（offline 全流）与 `old` 对比；报告 full-timeline 结果，避免样本构成变化被当作模型收益。")
    lines.append("- 图接口：`build_window_graph` 的 `legacy`/`roles` 关系名、角色数组与节点特征见 `graph_alignment.json` 与 `scripts/p2/graph.py`；G0 直接用 legacy，G2 用 roles（源/目的独立），禁止猜缓存边顺序。")
    lines.append("")
    lines.append("## 11. 复现与哈希")
    lines.append("")
    lines.append("```bash")
    lines.append("# 复现到新的 run_id（拒绝覆盖已有目录）")
    lines.append(f"bash results/p2/m2_history_{run_id}/reproduce.sh <new_run_id>")
    lines.append("# 等价直接命令")
    lines.append(f".venv/bin/python -B scripts/p2/build_stream.py --run-id <new_run_id> --config configs/p2/features.yaml")
    lines.append(".venv/bin/python -B -m unittest tests.p2.test_asof tests.p2.test_split tests.p2.test_graph tests.p2.test_replay -v")
    lines.append("```")
    lines.append("")
    lines.append("- `manifest.json`：代码/配置/输入 SHA-256、环境、分母、命令、退出码、检查结果、限制；`checksums.txt`：所有产物 SHA-256（含 manifest）。")
    lines.append(f"- 指南哈希：`{cfg['guide']['sha256']}`；运行开始：{started_at}；run_id：`{run_id}`。")
    lines.append("- 代码与数据原始路径和哈希见 manifest；本报告数字均可由 `old_vs_new_diff.csv`、`coverage_state.csv`、`asof_tests.json` 与原始缓存重算。")
    lines.append("")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_reproduce(out: Path, run_id: str) -> None:
    script = f"""#!/usr/bin/env bash
# Reproduce M2 run m2_history_{run_id} from the repository root.
# Usage: bash results/p2/m2_history_<new_run_id>/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${{1:-$(date +%Y%m%d_%H%M%S)}}"
OUT="results/p2/m2_history_${{NEW_ID}}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B scripts/p2/build_stream.py --run-id "$NEW_ID" --config configs/p2/features.yaml
.venv/bin/python -B -m unittest tests.p2.test_asof tests.p2.test_split tests.p2.test_graph tests.p2.test_replay -v
echo "new run: $OUT"
"""
    p = out / "reproduce.sh"
    p.write_text(script, encoding="utf-8")
    p.chmod(0o755)


__all__ = [
    "FeatureStream", "run_stream", "replay_windows", "standardize_temporal", "fit_temporal_stats",
    "correct_raw_time", "compute_availability", "TCOLS", "TCOLS_INT", "TCOLS_FLOAT", "LOG_COLS",
    "CLASSES", "SESSION_SHORT", "read_raw_sessions", "build_grid_and_epochs",
    "attach_flow_epochs", "load_old_artifacts", "run_variant_by_session",
    "build_feature_schema", "summarize_pair", "write_json", "sha256_file", "run_build",
    "classify_window_state",
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="P2 M2 label-free causal full-grid history builder")
    parser.add_argument("--run-id", default=None, help="unique run id; output results/p2/m2_history_<run_id>")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args(argv)
    return run_build(args)


if __name__ == "__main__":
    sys.exit(main())

