#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-B §6.2 temporal feasibility coverage.

Read-only with respect to every frozen M3/M4-A input and run directory.  This
script re-derives the full 1,481-minute grid, the 12 continuous fold segments,
and the label-free available-observation universe from the five raw
CICIDS2017 TrafficLabelling CSVs + the frozen M3 fold table, then joins the
strict-v2 target windows / OOF manifest only to identify *scored* windows and
split OOF flows into cold-start vs history-present.

Outputs (all under results/p2/m4b_20261230_1930/):
  temporal_coverage.csv              one machine-readable table (segment/fold/
                                     session/fold_session/total rows)
  temporal/coverage_summary.json     definitions, totals, limitations, hashes
  temporal/coverage_checks.json      expected-vs-actual checks
  temporal/oof_cold_start_by_class.csv
  temporal/target_window_history.csv per-target-window causal-history table

Run:
  .venv/bin/python -B results/p2/m4b_20261230_1930/temporal/temporal_coverage.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "results/p2/m4b_20261230_1930"
OUT = RUN / "temporal"
FOLD_CSV = ROOT / "configs/p2/m3_folds.csv"
PREPARED_DIR = ROOT / "results/p2/m3_20261230_1400/prepared"
M3_DIR = ROOT / "results/p2/m3_20261230_1400"
OOF_MANIFEST = PREPARED_DIR / "oof_manifest.csv.gz"
RAW_LABEL_DIR = ROOT / "results/p2/raw_labels_20261230_1058"
FOLD_CACHE_DIR = ROOT / "results/p2/m2_strict_v2_foldcache_20261230_1326"
RAW_DIR = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SESSION_FILES = {
    "Tue": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
    "ThuAM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "FriPortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "FriDDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}
GAP_BUCKETS = [(1, 1), (2, 5), (6, 15), (16, 60), (61, None)]
EXPIRY_WINDOWS = 60


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pct(q: float, arr: np.ndarray) -> float:
    if len(arr) == 0:
        return float("nan")
    return float(np.percentile(arr, q))


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if obj is pd.NA or obj is pd.NaT:
        return None
    return str(obj)


def build_segments(fold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Maximal runs of consecutive grid minutes sharing session AND fold.

    A fold change inside one capture session is a hard state-reset boundary,
    exactly like a session change.  The frozen grid has no internal minute
    gaps; the check is still explicit so the definition is robust.
    """
    segs: List[Dict[str, Any]] = []
    prev = None
    for r in fold.sort_values(["session", "window_start"]).itertuples(index=False):
        if (
            prev is None
            or r.session != prev.session
            or r.fold != prev.fold
            or (r.window_start - prev.window_start).total_seconds() != 60
        ):
            segs.append(
                {
                    "segment_id": len(segs),
                    "session": r.session,
                    "fold": r.fold,
                    "segment_start": r.window_start,
                    "segment_end": r.window_start,
                    "n": 0,
                }
            )
        segs[-1]["segment_end"] = r.window_start
        segs[-1]["n"] += 1
        prev = r
    seg = pd.DataFrame(segs)
    wins: List[Dict[str, Any]] = []
    for s in segs:
        for k in range(s["n"]):
            wins.append(
                {
                    "segment_id": s["segment_id"],
                    "session": s["session"],
                    "fold": s["fold"],
                    "window_start": s["segment_start"] + pd.Timedelta(minutes=k),
                    "seg_index": k,
                }
            )
    win = pd.DataFrame(wins)
    win["window_key"] = win["session"] + "|" + win["window_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return seg, win


def load_raw_observations(win: pd.DataFrame, fold: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Read raw CSVs label-free; return in-grid, same-segment available rows.

    Availability is the frozen minute-start convention used by M4 preflight
    scoring verification and by build_stream.compute_availability:
      avail = start_minute + max(0, floor((max(0, duration_us) - 1) / 60e6)) min
    Corrected clock: raw hour < 6 -> +12 h (schedule-supported, not
    packet-verified).  Only label-free columns are read here.
    """
    fm = {
        (r.session, r.window_start.strftime("%Y-%m-%d %H:%M:%S")): r.fold
        for r in fold.itertuples(index=False)
    }
    wm: Dict[tuple, tuple] = {}
    for r in win.itertuples(index=False):
        wm[(r.session, r.window_start.strftime("%Y-%m-%d %H:%M:%S"))] = (
            int(r.segment_id),
            int(r.seg_index),
            r.fold,
        )
    parts = []
    raw_stats: Dict[str, Any] = {}
    n_raw_total = 0
    for sess, fn in SESSION_FILES.items():
        path = RAW_DIR / fn
        df = pd.read_csv(
            path,
            encoding="latin-1",
            usecols=[" Source IP", " Timestamp", " Flow Duration"],
            low_memory=False,
        )
        df.columns = [c.strip() for c in df.columns]
        nraw = len(df)
        n_raw_total += nraw
        rec = np.arange(nraw) + 2  # record = original CSV data row index + 2
        ts = pd.to_datetime(df["Timestamp"].str.strip(), format="%d/%m/%Y %H:%M", errors="coerce")
        dur = pd.to_numeric(df["Flow Duration"], errors="coerce")
        mask = ts.notna().to_numpy()
        off = np.where(ts.dt.hour < 6, 12, 0)
        start = (ts + pd.to_timedelta(off, unit="h")).dt.floor("min")
        d = np.maximum(dur.fillna(0.0).to_numpy(), 0.0)
        add = np.maximum(0.0, np.floor((d - 1.0) / 60_000_000.0))
        avail = start + pd.to_timedelta(add, unit="min")
        sub = pd.DataFrame(
            {
                "session": sess,
                "record": rec,
                "start": start.dt.strftime("%Y-%m-%d %H:%M:%S"),
                "avail": avail.dt.strftime("%Y-%m-%d %H:%M:%S"),
                "src": df["Source IP"].astype(str).str.strip(),
                "negdur": (dur < 0).to_numpy(),
            }
        )
        sub = sub[mask].copy()
        raw_stats[sess] = {
            "file": fn,
            "raw_rows": nraw,
            "nonblank_timestamp_rows": int(mask.sum()),
        }
        parts.append(sub)
    obs = pd.concat(parts, ignore_index=True)
    start_in = np.fromiter(
        ((s, t) in wm for s, t in zip(obs["session"], obs["start"])), dtype=bool, count=len(obs)
    )
    avail_in = np.fromiter(
        ((s, t) in wm for s, t in zip(obs["session"], obs["avail"])), dtype=bool, count=len(obs)
    )
    obs["start_seg"] = [wm.get((s, t), (None, None, None))[0] for s, t in zip(obs["session"], obs["start"])]
    obs["avail_seg"] = [wm.get((s, t), (None, None, None))[0] for s, t in zip(obs["session"], obs["avail"])]
    both = start_in & avail_in
    same = both & (obs["start_seg"].to_numpy() == obs["avail_seg"].to_numpy())
    avail = obs[same].copy()
    avail["segment_id"] = avail["avail_seg"].astype(int)
    avail["window_key"] = avail["session"] + "|" + avail["avail"]
    # attach fold and seg_index from window table
    wmeta = win[["window_key", "segment_id", "seg_index", "fold"]]
    avail = avail.merge(wmeta, on=["window_key", "segment_id"], how="left", suffixes=("", "_w"))
    if "seg_index" not in avail.columns or avail["seg_index"].isna().any():
        raise AssertionError("failed to attach segment metadata to available observations")
    stats = {
        "raw_rows_total": int(n_raw_total),
        "observation_rows_nonblank_timestamp": int(len(obs)),
        "start_in_grid": int(start_in.sum()),
        "avail_in_grid": int(avail_in.sum()),
        "start_and_avail_in_grid": int(both.sum()),
        "start_and_avail_same_segment": int(same.sum()),
        "avail_outside_grid": int((start_in & ~avail_in).sum()),
        "cross_segment_start_to_avail": int((both & ~same).sum()),
        "negative_duration_rows_in_available": int(avail["negdur"].sum()),
        "per_session": raw_stats,
    }
    return avail, stats


def load_targets(win: pd.DataFrame) -> tuple[pd.DataFrame, set]:
    idx_files = sorted(glob.glob(str(FOLD_CACHE_DIR / "fold_fold_*_graph_index_*.csv")))
    if not idx_files:
        raise FileNotFoundError("fold cache graph index files not found")
    idx = pd.concat([pd.read_csv(f) for f in idx_files], ignore_index=True)
    targets = (
        idx.drop_duplicates(["session", "window_start"])
        .loc[:, ["session", "window_start", "epoch", "target_order", "n_flows", "n_supervised", "n_context"]]
        .copy()
    )
    targets["window_start"] = pd.to_datetime(targets["window_start"])
    targets["window_key"] = targets["session"] + "|" + targets["window_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    if len(targets) != 301:
        raise AssertionError(f"expected 301 target windows, got {len(targets)}")
    if not set(targets["window_key"]).issubset(set(win["window_key"])):
        raise AssertionError("target windows not subset of grid")
    out = win.merge(
        targets[["window_key", "epoch", "target_order", "n_flows", "n_supervised", "n_context"]],
        on="window_key",
        how="left",
    )
    out["is_target"] = out["window_key"].isin(set(targets["window_key"]))
    if out.loc[out["is_target"], "epoch"].isna().any():
        raise AssertionError("target epoch missing")
    if (out.loc[out["is_target"], "epoch"] != out.loc[out["is_target"], "fold"]).any():
        raise AssertionError("target epoch/fold mismatch")
    out["target_order"] = out["target_order"].fillna(-1).astype(int)
    out["n_supervised"] = out["n_supervised"].fillna(0).astype(int)
    out["n_flows_target"] = out["n_flows"].fillna(0).astype(int)
    out["n_context_target"] = out["n_context"].fillna(0).astype(int)
    out = out.drop(columns=["n_flows", "n_context", "epoch"])
    return out, set(targets["window_key"])


def validate_host_identity(
    avail_target: pd.DataFrame, win: pd.DataFrame
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Load prepared graphs read-only; compare raw source IPs with host_keys and
    measure per-window local-index instability across target windows."""
    pkl = PREPARED_DIR / "fold_fold_a_prepared.pkl"
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    graphs = list(d["graphs_fit"]) + list(d["graphs_val"])
    if len(graphs) != 301:
        raise AssertionError(f"expected 301 prepared graphs, got {len(graphs)}")
    seg_map = (
        win.set_index("window_key")[["segment_id", "fold", "session", "window_start", "seg_index"]].to_dict("index")
    )
    rows: List[Dict[str, Any]] = []
    prep_host_sets: Dict[str, set] = {}
    prep_src_sets: Dict[str, set] = {}
    multiple_within_window = 0
    for g in graphs:
        hk = np.asarray(g["host_keys"], dtype=object)
        src_idx = np.asarray(g["src_idx"])
        flow_hosts = hk[src_idx]
        wk = g["window_key"]
        prep_host_sets[wk] = set(hk.tolist())
        prep_src_sets[wk] = set(flow_hosts.tolist())
        for h in set(flow_hosts.tolist()):
            idxs = set(src_idx[flow_hosts == h].tolist())
            if len(idxs) != 1:
                multiple_within_window += 1
            m = seg_map[wk]
            rows.append(
                {
                    "window_key": wk,
                    "segment_id": int(m["segment_id"]),
                    "fold": m["fold"],
                    "session": m["session"],
                    "window_start": m["window_start"],
                    "seg_index": int(m["seg_index"]),
                    "host": h,
                    "local_host_index": sorted(idxs)[0] if len(idxs) == 1 else -1,
                    "n_local_indices_within_window": len(idxs),
                    "n_flows": int((flow_hosts == h).sum()),
                }
            )
    hidx = pd.DataFrame(rows)
    # raw target-window source host sets
    raw_sets = (
        avail_target.groupby("window_key")["src"]
        .apply(lambda s: frozenset(s.unique().tolist()))
        .to_dict()
    )
    key_match = sum(1 for wk in raw_sets if raw_sets[wk] == frozenset(prep_src_sets.get(wk, set())))
    # local index stability across target windows within the same segment
    hidx = hidx.sort_values(["segment_id", "seg_index", "host"]).reset_index(drop=True)
    hidx["prev_seg_index"] = hidx.groupby(["segment_id", "host"])["seg_index"].shift(1)
    hidx["prev_local"] = hidx.groupby(["segment_id", "host"])["local_host_index"].shift(1)
    rep = hidx[hidx["prev_seg_index"].notna()].copy()
    rep["same_local"] = rep["local_host_index"] == rep["prev_local"]
    stats = {
        "prepared_graphs_loaded": len(graphs),
        "prepared_host_key_windows": len(prep_host_sets),
        "raw_source_host_set_equals_prepared_source_host_keys": int(key_match),
        "raw_source_host_windows": len(raw_sets),
        "hosts_with_multiple_local_indices_within_window": int(multiple_within_window),
        "target_window_host_rows": int(len(hidx)),
        "unique_source_hosts_in_target_graphs": int(hidx["host"].nunique()),
        "repeat_host_window_appearances_within_segment": int(len(rep)),
        "repeat_appearances_same_local_index": int(rep["same_local"].sum()),
        "repeat_appearances_changed_local_index": int((~rep["same_local"]).sum()),
        "repeat_appearances_changed_local_index_share": _safe_div(float((~rep["same_local"]).sum()), float(len(rep))),
    }
    return hidx, stats


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    fold = pd.read_csv(FOLD_CSV, parse_dates=["window_start"])
    if len(fold) != 1481:
        raise AssertionError(f"expected 1,481 grid minutes, got {len(fold)}")
    seg, win = build_segments(fold)
    if len(seg) != 12:
        raise AssertionError(f"expected 12 continuous segments, got {len(seg)}")
    if win["window_key"].nunique() != len(win):
        raise AssertionError("duplicate grid windows")

    avail, raw_stats = load_raw_observations(win, fold)
    win, target_keys = load_targets(win)

    # ---- per-window aggregates -------------------------------------------------
    obs_by_win = (
        avail.groupby("window_key")
        .agg(n_obs=("record", "size"), n_src=("src", "nunique"))
        .reset_index()
    )
    win = win.merge(obs_by_win, on="window_key", how="left")
    win["n_obs"] = win["n_obs"].fillna(0).astype(int)
    win["n_src"] = win["n_src"].fillna(0).astype(int)

    # host-window pairs inside each continuous segment (reset-aware)
    hw = (
        avail.groupby(["segment_id", "window_key", "seg_index", "session", "fold", "src"], as_index=False)
        .agg(n_obs=("record", "size"))
        .sort_values(["segment_id", "seg_index", "src"])
        .reset_index(drop=True)
    )
    hw["prev_seg_index"] = hw.groupby(["segment_id", "src"])["seg_index"].shift(1)
    hw["recurrent"] = hw["prev_seg_index"].notna()
    hw["gap"] = np.where(hw["recurrent"], hw["seg_index"] - hw["prev_seg_index"], np.nan)

    rec_flows = hw.loc[hw["recurrent"]].groupby("window_key")["n_obs"].sum()
    cold_flows = hw.loc[~hw["recurrent"]].groupby("window_key")["n_obs"].sum()
    pair_agg = (
        hw.groupby("window_key")
        .agg(n_pairs=("src", "size"), n_rec_pairs=("recurrent", "sum"))
        .reset_index()
    )
    win = win.merge(pair_agg, on="window_key", how="left")
    win["n_pairs"] = win["n_pairs"].fillna(0).astype(int)
    win["n_rec_pairs"] = win["n_rec_pairs"].fillna(0).astype(int)
    win["n_obs_rec"] = win["window_key"].map(rec_flows).fillna(0).astype(int)
    win["n_obs_cold"] = win["window_key"].map(cold_flows).fillna(0).astype(int)
    if not (win["n_obs_rec"] + win["n_obs_cold"] == win["n_obs"]).all():
        raise AssertionError("recurrent/cold flow partition mismatch")

    # prior observed windows per window, inside its segment
    win = win.sort_values(["segment_id", "seg_index"]).reset_index(drop=True)
    win["prior_observed_windows"] = (
        win.groupby("segment_id")["n_obs"].transform(lambda s: (s > 0).cumsum().shift(1, fill_value=0)).astype(int)
    )
    win["prior_target_windows"] = (
        win.groupby("segment_id")["is_target"].transform(lambda s: s.cumsum().shift(1, fill_value=0)).astype(int)
    )
    win["prior_observed_target_windows"] = (
        win.groupby("segment_id")["n_supervised"]
        .transform(lambda s: (s > 0).cumsum().shift(1, fill_value=0))
        .astype(int)
    )
    # prior available observations and prior target observations
    win["prior_observed_flows"] = win.groupby("segment_id")["n_obs"].transform(lambda s: s.cumsum().shift(1, fill_value=0))
    target_flow_series = win["n_obs"].where(win["is_target"], 0)
    win["prior_target_flows"] = target_flow_series.groupby(win["segment_id"]).transform(
        lambda s: s.cumsum().shift(1, fill_value=0)
    )
    win["prior_nontarget_flows"] = win["prior_observed_flows"] - win["prior_target_flows"]

    # ---- OOF flows: cold-start vs history-present ------------------------------
    oof = pd.read_csv(OOF_MANIFEST)
    if len(oof) != 704192:
        raise AssertionError(f"expected 704,192 OOF rows, got {len(oof)}")
    m = oof.merge(
        avail[["session", "record", "src", "window_key", "segment_id", "seg_index", "fold"]],
        on=["session", "record"],
        how="left",
        suffixes=("_oof", ""),
    )
    n_unmatched = int(m["src"].isna().sum())
    n_fold_mismatch = int((m["fold_oof"] != m["fold"]).sum())
    n_non_target = int((~m["window_key"].isin(target_keys)).sum())
    if n_unmatched or n_fold_mismatch or n_non_target:
        raise AssertionError(
            f"OOF join problem: unmatched={n_unmatched} fold_mismatch={n_fold_mismatch} non_target={n_non_target}"
        )
    m = m.merge(
        hw[["window_key", "src", "recurrent", "gap"]],
        on=["window_key", "src"],
        how="left",
        suffixes=("", "_hw"),
    )
    if m["recurrent"].isna().any():
        raise AssertionError("OOF flow missing host-window recurrence row")
    m["recurrent"] = m["recurrent"].astype(bool)
    m["class"] = m["y"].map(dict(enumerate(CLASSES)))

    # per-target-window OOF split
    oof_win = (
        m.groupby("window_key")
        .agg(
            n_oof=("record", "size"),
            n_oof_history=("recurrent", "sum"),
            oof_gap_median=("gap", lambda x: float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan),
            oof_gap_p90=("gap", lambda x: float(np.nanpercentile(x, 90)) if np.isfinite(x).any() else np.nan),
        )
        .reset_index()
    )
    oof_win["n_oof_cold"] = oof_win["n_oof"] - oof_win["n_oof_history"]
    win = win.merge(oof_win, on="window_key", how="left")
    for c in ["n_oof", "n_oof_history", "n_oof_cold"]:
        win[c] = win[c].fillna(0).astype(int)

    # ---- per-target-window history table ---------------------------------------
    tw = win[win["is_target"]].copy()
    tw["prior_empty_windows"] = tw["seg_index"] - tw["prior_observed_windows"]
    tw["prior_nontarget_observed_windows"] = tw["prior_observed_windows"] - tw["prior_target_windows"]
    tw["n_source_hosts_with_history"] = tw["n_rec_pairs"]
    tw["n_source_hosts_cold"] = tw["n_src"] - tw["n_rec_pairs"]
    tw["oof_cold_start_fraction"] = tw["n_oof_cold"] / tw["n_oof"].replace(0, np.nan)
    tw["has_prior_observed_history"] = tw["prior_observed_windows"] > 0
    tw["has_history_present_oof_flow"] = tw["n_oof_history"] > 0
    tw["prior_grid_windows"] = tw["seg_index"]
    tw_out = tw[
        [
            "fold",
            "target_order",
            "session",
            "window_start",
            "window_key",
            "segment_id",
            "seg_index",
            "n_supervised",
            "prior_grid_windows",
            "prior_observed_windows",
            "prior_empty_windows",
            "prior_target_windows",
            "prior_observed_target_windows",
            "prior_nontarget_observed_windows",
            "prior_observed_flows",
            "prior_target_flows",
            "prior_nontarget_flows",
            "n_src",
            "n_source_hosts_with_history",
            "n_source_hosts_cold",
            "n_oof",
            "n_oof_history",
            "n_oof_cold",
            "oof_cold_start_fraction",
            "oof_gap_median",
            "oof_gap_p90",
            "has_prior_observed_history",
            "has_history_present_oof_flow",
        ]
    ].copy()
    tw_out = tw_out.rename(columns={"n_src": "n_source_hosts"})
    tw_out = tw_out.sort_values(["fold", "target_order"]).reset_index(drop=True)
    tw_out.to_csv(OUT / "target_window_history.csv", index=False)

    # ---- context-window position table ----------------------------------------
    ctx_rows = []
    for sid, g in win.groupby("segment_id"):
        g = g.sort_values("seg_index")
        tgt = g[g["is_target"]]
        if len(tgt) == 0:
            continue
        first, last = int(tgt["seg_index"].min()), int(tgt["seg_index"].max())
        pre = g[g["seg_index"] < first]
        mid = g[(g["seg_index"] > first) & (g["seg_index"] < last) & (~g["is_target"])]
        post = g[g["seg_index"] > last]
        nt = g[~g["is_target"]]
        ctx_rows.append(
            {
                "segment_id": int(sid),
                "session": g["session"].iloc[0],
                "fold": g["fold"].iloc[0],
                "target_windows": int(len(tgt)),
                "first_target_index": first,
                "last_target_index": last,
                "context_windows_before_first_target": int((pre["n_obs"] > 0).sum()),
                "context_windows_between_targets": int((mid["n_obs"] > 0).sum()),
                "context_windows_after_last_target": int((post["n_obs"] > 0).sum()),
                "context_flows_before_first_target": int(pre["n_obs"].sum()),
                "context_flows_between_targets": int(mid["n_obs"].sum()),
                "context_flows_after_last_target": int(post["n_obs"].sum()),
                "non_target_observed_windows": int((nt["n_obs"] > 0).sum()),
                "non_target_empty_windows": int((nt["n_obs"] == 0).sum()),
            }
        )
    ctx = pd.DataFrame(ctx_rows).sort_values("segment_id").reset_index(drop=True)
    ctx.to_csv(OUT / "segment_context_windows.csv", index=False)

    # ---- OOF cold by class -----------------------------------------------------
    by_class = (
        m.groupby(["fold_oof", "class"], as_index=False)
        .agg(n_oof=("record", "size"), n_history_present=("recurrent", "sum"))
        .rename(columns={"fold_oof": "fold"})
    )
    by_class["n_cold_start"] = by_class["n_oof"] - by_class["n_history_present"]
    allclass = (
        m.groupby("class", as_index=False)
        .agg(n_oof=("record", "size"), n_history_present=("recurrent", "sum"))
    )
    allclass["fold"] = "ALL"
    allclass["n_cold_start"] = allclass["n_oof"] - allclass["n_history_present"]
    by_class = pd.concat([by_class, allclass], ignore_index=True)
    overall = pd.DataFrame(
        [
            {
                "fold": "ALL",
                "class": "ALL",
                "n_oof": int(len(m)),
                "n_history_present": int(m["recurrent"].sum()),
                "n_cold_start": int((~m["recurrent"]).sum()),
            }
        ]
    )
    by_class = pd.concat([by_class, overall], ignore_index=True)
    by_class["history_present_fraction"] = by_class["n_history_present"] / by_class["n_oof"]
    by_class["cold_start_fraction"] = by_class["n_cold_start"] / by_class["n_oof"]
    by_class = by_class[["fold", "class", "n_oof", "n_history_present", "n_cold_start", "history_present_fraction", "cold_start_fraction"]]
    by_class.to_csv(OUT / "oof_cold_start_by_class.csv", index=False)

    # ---- aggregate coverage rows ----------------------------------------------
    avail_target = avail[avail["window_key"].isin(target_keys)].copy()
    hidx, host_stats = validate_host_identity(avail_target, win)

    # host-segment pairs for host-level recurrence
    hs = (
        hw.groupby(["segment_id", "fold", "session", "src"], as_index=False)
        .agg(n_windows=("window_key", "size"))
        .reset_index(drop=True)
    )
    hs["repeats"] = hs["n_windows"] >= 2

    # validation of canonical five-class denominator and excluded rows
    label_audit = json.loads((RAW_LABEL_DIR / "label_audit.json").read_text(encoding="utf-8"))
    dup = pd.read_csv(RAW_LABEL_DIR / "duplicate_groups.csv")
    oos_keys = [(e["session"], int(e["record"])) for e in label_audit["out_of_scope_examples"]]
    noncanon = [(r.session, int(r.record)) for r in dup[~dup["canonical"]].itertuples(index=False)]
    excl_keys = oos_keys + noncanon
    avail_idx = avail.set_index(["session", "record"])
    excl_in_avail = avail_idx.loc[[k for k in excl_keys if k in avail_idx.index]].reset_index()
    excl_in_target = excl_in_avail[excl_in_avail["window_key"].isin(target_keys)]
    n_oos = int(label_audit["out_of_scope_rows"])
    n_noncanon = int((~dup["canonical"]).sum())

    def group_metrics(name: str, gid: str, wsub: pd.DataFrame, hsub: pd.DataFrame, osub: pd.DataFrame) -> Dict[str, Any]:
        """Compute one coverage row from filtered window/host-window/OOF frames."""
        hw_sub = hw[hw["window_key"].isin(set(wsub["window_key"]))]
        oof_sub = m[m["window_key"].isin(set(wsub["window_key"]))]
        gw = wsub
        n_grid = int(len(gw))
        obs_w = int((gw["n_obs"] > 0).sum())
        empty_w = int((gw["n_obs"] == 0).sum())
        tg = gw[gw["is_target"]]
        nt = gw[~gw["is_target"]]
        n_obs = int(gw["n_obs"].sum())
        obs_t = int(tg["n_obs"].sum())
        obs_nt = int(nt["n_obs"].sum())
        pairs = int(hw_sub.shape[0])
        rec_pairs = int(hw_sub["recurrent"].sum())
        cold_pairs = pairs - rec_pairs
        flows_rec = int(hw_sub.loc[hw_sub["recurrent"], "n_obs"].sum())
        flows_cold = int(hw_sub.loc[~hw_sub["recurrent"], "n_obs"].sum())
        gaps = hw_sub.loc[hw_sub["recurrent"], "gap"].to_numpy(dtype=float)
        ogaps = oof_sub.loc[oof_sub["recurrent"], "gap"].to_numpy(dtype=float)
        obs_w_hist = int(((gw["n_obs"] > 0) & (gw["n_rec_pairs"] > 0)).sum())
        fully_cold = obs_w - obs_w_hist
        # host-segment repeats in group
        hs_sub = hs[hs["segment_id"].isin(set(gw["segment_id"]))]
        host_seg_pairs = int(len(hs_sub))
        rep_host_seg = int(hs_sub["repeats"].sum())
        # context positions from per-segment table
        csub = ctx[ctx["segment_id"].isin(set(gw["segment_id"]))]
        row: Dict[str, Any] = {
            "granularity": name,
            "group_id": gid,
            "fold": gw["fold"].iloc[0] if gw["fold"].nunique() == 1 else "ALL",
            "session": gw["session"].iloc[0] if gw["session"].nunique() == 1 else "ALL",
            "segment_id": int(gw["segment_id"].iloc[0]) if gw["segment_id"].nunique() == 1 else "",
            "segment_start": gw["window_start"].min().strftime("%Y-%m-%d %H:%M:%S") if name == "segment" else "",
            "segment_end": gw["window_start"].max().strftime("%Y-%m-%d %H:%M:%S") if name == "segment" else "",
            "n_segments": int(gw["segment_id"].nunique()),
            "grid_minutes": n_grid,
            "observed_windows": obs_w,
            "empty_windows": empty_w,
            "empty_window_fraction": _safe_div(empty_w, n_grid),
            "target_windows": int(len(tg)),
            "supervised_target_windows": int((tg["n_supervised"] > 0).sum()),
            "non_target_windows": int(len(nt)),
            "unsupervised_context_windows": int((nt["n_obs"] > 0).sum()),
            "unsupervised_context_windows_before_first_target": int(csub["context_windows_before_first_target"].sum()),
            "unsupervised_context_windows_between_targets": int(csub["context_windows_between_targets"].sum()),
            "unsupervised_context_windows_after_last_target": int(csub["context_windows_after_last_target"].sum()),
            "empty_non_target_windows": int((nt["n_obs"] == 0).sum()),
            "n_available_observations": n_obs,
            "n_target_window_observations": obs_t,
            "n_context_window_observations": obs_nt,
            "n_prepared_target_nodes": int(tg["n_flows_target"].sum()),
            "n_oof_supervised_flows": int(len(oof_sub)),
            "n_oof_history_present_flows": int(oof_sub["recurrent"].sum()),
            "n_oof_cold_start_flows": int((~oof_sub["recurrent"]).sum()),
            "oof_history_present_fraction": _safe_div(float(oof_sub["recurrent"].sum()), float(len(oof_sub))),
            "oof_cold_start_fraction": _safe_div(float((~oof_sub["recurrent"]).sum()), float(len(oof_sub))),
            "distinct_source_hosts": int(avail[avail["window_key"].isin(set(gw["window_key"]))]["src"].nunique()),
            "source_host_segment_pairs": host_seg_pairs,
            "repeating_source_host_segment_pairs": rep_host_seg,
            "stable_source_host_rate": _safe_div(rep_host_seg, host_seg_pairs),
            "host_window_pairs": pairs,
            "recurrent_host_window_pairs": rec_pairs,
            "cold_host_window_pairs": cold_pairs,
            "host_window_recurrence_rate": _safe_div(rec_pairs, pairs),
            "host_window_cold_start_fraction": _safe_div(cold_pairs, pairs),
            "n_flows_on_recurrent_hosts": flows_rec,
            "n_flows_on_cold_hosts": flows_cold,
            "flow_weighted_recurrence_rate": _safe_div(flows_rec, n_obs),
            "flow_weighted_cold_start_fraction": _safe_div(flows_cold, n_obs),
            "observed_windows_with_history": obs_w_hist,
            "fully_cold_observed_windows": fully_cold,
            "fully_cold_observed_window_fraction": _safe_div(fully_cold, obs_w),
            "gap_pairs": int(len(gaps)),
            "gap_mean_windows": float(np.mean(gaps)) if len(gaps) else float("nan"),
            "gap_p25_windows": _pct(25, gaps),
            "gap_median_windows": _pct(50, gaps),
            "gap_p75_windows": _pct(75, gaps),
            "gap_p90_windows": _pct(90, gaps),
            "gap_p95_windows": _pct(95, gaps),
            "gap_max_windows": float(np.max(gaps)) if len(gaps) else float("nan"),
            "gap_eq1_share": _safe_div(float(np.sum(gaps == 1)), float(len(gaps))),
            "gap_2_5_share": _safe_div(float(np.sum((gaps >= 2) & (gaps <= 5))), float(len(gaps))),
            "gap_6_15_share": _safe_div(float(np.sum((gaps >= 6) & (gaps <= 15))), float(len(gaps))),
            "gap_16_60_share": _safe_div(float(np.sum((gaps >= 16) & (gaps <= 60))), float(len(gaps))),
            "gap_gt60_share": _safe_div(float(np.sum(gaps > 60)), float(len(gaps))),
            "oof_history_gap_median_windows": _pct(50, ogaps),
            "oof_history_gap_p90_windows": _pct(90, ogaps),
            "oof_history_gap_le60_share": _safe_div(float(np.sum(ogaps <= 60)), float(len(ogaps))),
            "target_windows_with_prior_observed_history": int((tg["prior_observed_windows"] > 0).sum()),
            "target_windows_fully_cold_by_oof_host": int((tg["n_oof_history"] == 0).sum()),
            "target_prior_observed_windows_mean": float(tg["prior_observed_windows"].mean()) if len(tg) else float("nan"),
            "target_prior_observed_windows_min": int(tg["prior_observed_windows"].min()) if len(tg) else float("nan"),
            "target_prior_observed_windows_max": int(tg["prior_observed_windows"].max()) if len(tg) else float("nan"),
        }
        return row

    rows: List[Dict[str, Any]] = []
    for sid, g in win.groupby("segment_id"):
        rows.append(
            group_metrics(
                "segment",
                f"seg_{int(sid):02d}",
                g,
                hw[hw["segment_id"] == sid],
                m[m["window_key"].isin(set(g["window_key"]))],
            )
        )
    for f, g in win.groupby("fold"):
        rows.append(group_metrics("fold", f, g, hw[hw["fold"] == f], m[m["fold_oof"] == f]))
    for s, g in win.groupby("session"):
        rows.append(group_metrics("session", s, g, hw[hw["session"] == s], m[m["session"] == s]))
    for (f, s), g in win.groupby(["fold", "session"]):
        rows.append(group_metrics("fold_session", f"{f}::{s}", g, hw[(hw["fold"] == f) & (hw["session"] == s)], m[(m["fold_oof"] == f) & (m["session"] == s)]))
    rows.append(group_metrics("total", "total", win, hw, m))
    coverage = pd.DataFrame(rows)
    coverage.to_csv(RUN / "temporal_coverage.csv", index=False)

    # ---- checks ----------------------------------------------------------------
    total = coverage[coverage["granularity"] == "total"].iloc[0]
    fold_rows = coverage[coverage["granularity"] == "fold"].set_index("fold")
    checks: List[Dict[str, Any]] = []

    def chk(name: str, expected: Any, actual: Any, note: str = "") -> None:
        ok = expected == actual
        if isinstance(expected, float) and isinstance(actual, float):
            ok = (math.isnan(expected) and math.isnan(actual)) or abs(expected - actual) <= 1e-12
        checks.append({"check": name, "expected": expected, "actual": actual, "pass": bool(ok), "note": note})

    chk("grid_minutes", 1481, int(total["grid_minutes"]), "configs/p2/m3_folds.csv")
    chk("sessions", 5, int(fold["session"].nunique()), "")
    chk("continuous_segments", 12, int(total["n_segments"]), "6 per fold")
    chk("target_windows", 301, int(total["target_windows"]), "all target windows with >=1 supervised flow")
    chk("target_windows_fold_a", 159, int(fold_rows.loc["fold_a", "target_windows"]), "")
    chk("target_windows_fold_b", 142, int(fold_rows.loc["fold_b", "target_windows"]), "")
    chk("raw_rows_total", 2109792, raw_stats["raw_rows_total"], "five TrafficLabelling CSVs")
    chk("raw_nonblank_timestamp_rows", 1821190, raw_stats["observation_rows_nonblank_timestamp"], "matches raw_labels audit")
    chk("available_same_segment_observations", 1820491, int(total["n_available_observations"]), "start and avail in same continuous segment")
    chk("avail_outside_grid_rows", 153, raw_stats["avail_outside_grid"], "flow ends after session grid end")
    chk("cross_segment_rows", 546, raw_stats["cross_segment_start_to_avail"], "start and end in different fold segments")
    chk("available_five_class_canonical", 1820455, 1820491 - n_oos - n_noncanon, "1,820,491 - 11 out-of-scope - 25 noncanonical duplicates")
    chk("out_of_scope_rows", 11, n_oos, "Heartbleed; label audit")
    chk("noncanonical_duplicate_rows", 25, n_noncanon, "duplicate_groups.csv")
    chk("excluded_rows_in_target_windows", 6, int(len(excl_in_target)), "elapsed before target graphs; included as target-window nodes")
    chk("excluded_rows_in_non_target_windows", 30, int(len(excl_in_avail) - len(excl_in_target)), "")
    chk("target_window_nodes_raw", 837374, int(total["n_target_window_observations"]), "")
    chk("prepared_target_nodes", 837374, int(total["n_prepared_target_nodes"]), "all raw target-window observations are in prepared graphs")
    chk("oof_supervised_flows", 704192, int(total["n_oof_supervised_flows"]), "prepared OOF manifest")
    chk("oof_fold_a", 227699, int(fold_rows.loc["fold_a", "n_oof_supervised_flows"]), "")
    chk("oof_fold_b", 476493, int(fold_rows.loc["fold_b", "n_oof_supervised_flows"]), "")
    chk("target_window_context_nodes_raw", 133182, 837374 - 704192, "context nodes in target graphs")
    chk("observed_windows", 1480, int(total["observed_windows"]), "one empty grid minute")
    chk("empty_windows", 1, int(total["empty_windows"]), "Tue 2017-07-04 08:53, fold_a, first minute of segment 8")
    chk("non_target_observed_windows", 1179, int(total["unsupervised_context_windows"]), "unsupervised context windows with observations")
    chk("context_windows_before_first_target", 517, int(total["unsupervised_context_windows_before_first_target"]), "sum over 12 segments")
    chk("context_windows_between_targets", 11, int(total["unsupervised_context_windows_between_targets"]), "")
    chk("context_windows_after_last_target", 651, int(total["unsupervised_context_windows_after_last_target"]), "")
    chk("context_before_plus_between", 528, int(total["unsupervised_context_windows_before_first_target"] + total["unsupervised_context_windows_between_targets"]), "usable causal context windows for targets")
    chk("target_windows_with_prior_observed_history", 301, int(total["target_windows_with_prior_observed_history"]), "")
    chk("target_prior_windows_min", 8, int(total["target_prior_observed_windows_min"]), "Wed fold_b first target")
    chk("target_prior_windows_max", 291, int(total["target_prior_observed_windows_max"]), "Tue fold_b last target")
    chk("host_window_pairs", 111910, int(total["host_window_pairs"]), "distinct (segment,window,source host)")
    chk("recurrent_host_window_pairs", 80728, int(total["recurrent_host_window_pairs"]), "host appeared in an earlier observed window of same segment")
    chk("cold_host_window_pairs", 31182, int(total["cold_host_window_pairs"]), "")
    chk("flows_on_recurrent_hosts", 1751289, int(total["n_flows_on_recurrent_hosts"]), "")
    chk("flows_on_cold_hosts", 69202, int(total["n_flows_on_cold_hosts"]), "")
    chk("oof_history_present_flows", 687562, int(total["n_oof_history_present_flows"]), "")
    chk("oof_cold_start_flows", 16630, int(total["n_oof_cold_start_flows"]), "")
    chk("oof_fold_a_cold_start", 8366, int(fold_rows.loc["fold_a", "n_oof_cold_start_flows"]), "")
    chk("oof_fold_b_cold_start", 8264, int(fold_rows.loc["fold_b", "n_oof_cold_start_flows"]), "")
    chk("raw_source_host_sets_equal_prepared", 301, host_stats["raw_source_host_set_equals_prepared_source_host_keys"], "raw Source IP vs prepared source host_keys, 301 target windows")
    chk("hosts_with_multiple_local_indices_within_window", 0, host_stats["hosts_with_multiple_local_indices_within_window"], "")
    chk("repeat_host_windows_changed_local_index", 16495, host_stats["repeat_appearances_changed_local_index"], "same-segment repeated target windows")
    chk("repeat_host_windows_total", 16896, host_stats["repeat_host_window_appearances_within_segment"], "unique target windows, same segment")
    chk("gap_gt60_pairs", 6109, int(round(total["gap_gt60_share"] * total["gap_pairs"])), "host-window pairs")
    chk("oof_history_flows_gap_le60", 687562 - 1510, int(round(total["oof_history_gap_le60_share"] * total["n_oof_history_present_flows"])), "")
    chk("oof_targets_with_zero_history", 0, int(total["target_windows_fully_cold_by_oof_host"]), "")

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    checks_path = OUT / "coverage_checks.json"
    checks_path.write_text(json.dumps(checks, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")

    # ---- summary json ----------------------------------------------------------
    hashes = {
        "configs/p2/m3_folds.csv": sha256_file(FOLD_CSV),
        "results/p2/m3_20261230_1400/prepared/prepared_manifest.json": sha256_file(PREPARED_DIR / "prepared_manifest.json"),
        "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz": sha256_file(OOF_MANIFEST),
        "results/p2/raw_labels_20261230_1058/raw_summary.json": sha256_file(RAW_LABEL_DIR / "raw_summary.json"),
        "results/p2/raw_labels_20261230_1058/duplicate_groups.csv": sha256_file(RAW_LABEL_DIR / "duplicate_groups.csv"),
        "results/p2/raw_labels_20261230_1058/label_audit.json": sha256_file(RAW_LABEL_DIR / "label_audit.json"),
        "results/p2/m4b_20261230_1930/temporal/temporal_coverage.py": sha256_file(Path(__file__)),
    }
    for sess, fn in SESSION_FILES.items():
        hashes[f"raw:{fn}"] = sha256_file(RAW_DIR / fn)

    def clean(d: Mapping[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, (np.integer,)):
                out[k] = int(v)
            elif isinstance(v, (np.floating, float)):
                out[k] = None if (isinstance(v, float) and math.isnan(v)) else float(v)
            elif isinstance(v, (np.bool_, bool)):
                out[k] = bool(v)
            else:
                out[k] = v
        return out

    total_row = clean(total.to_dict())
    summary = {
        "generated_at": generated_at,
        "script": "results/p2/m4b_20261230_1930/temporal/temporal_coverage.py",
        "status": "completed_coverage_and_synthetic_tests; proposed_design_not_trained",
        "scope": "M4-B §6.2 temporal feasibility coverage only; no model training; no skill/benefit claim",
        "sources": {
            "grid_and_fold": "configs/p2/m3_folds.csv (frozen M3 fold table)",
            "raw_observations": "five raw TrafficLabelling CSVs, label-free columns Source IP, Timestamp, Flow Duration; clock rule raw hour<6 -> +12h",
            "target_windows": "prepared fold cache graph indexes (strict v2), 301 unique target windows",
            "scored_flows_and_labels": "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz (used only to split OOF flows cold/history and class/session counts)",
            "host_key_validation": "results/p2/m3_20261230_1400/prepared/fold_fold_a_prepared.pkl host_keys/src_idx (read-only)",
            "denominator_cross_check": "results/p2/raw_labels_20261230_1058/{raw_summary,label_audit,duplicate_groups} and docs/115 extended denominator 1,820,455",
        },
        "time_assumption": {
            "basis": "schedule-supported, minute-start simulated, not packet-verified; no CICIDS2017 PCAP in repository",
            "clock_rule": "raw hour < 6 -> +12h; otherwise unchanged",
            "availability_rule": "start_minute + max(0, floor((max(0, Flow Duration) - 1)/60,000,000)) minutes",
            "note": "Every flow is assigned to its first fully-covered grid minute; no sub-minute latency or partial-flow snapshots. This matches the M4 preflight scoring construction and strict v2 avail_window.",
        },
        "definitions": {
            "grid": "1,481 unique 1-minute windows from the frozen M3 fold table (5 capture sessions).",
            "continuous_segment": "maximal run of consecutive grid minutes with the same session AND same fold; 12 segments (6 per fold). State resets at every segment boundary, including fold changes inside one session.",
            "available_observation": "label-free raw observation with nonblank Timestamp whose start and avail_window fall in the same continuous segment (1,820,491). Includes 11 out-of-scope and 25 noncanonical duplicate records; canonical five-class subset is 1,820,455.",
            "target_window": "one of 301 (session, avail_window) windows present in strict v2 prepared target graphs / OOF manifest; 837,374 nodes = 704,192 supervised OOF flows + 133,182 context nodes.",
            "source_host_key": "raw Source IP string from the observation layer (real source host identity); verified equal to prepared host_keys on 301/301 target windows; never a per-window local node index.",
            "recurrent_host_window": "a (window, source host) pair where the same source host appeared in at least one earlier observed window of the same continuous segment (read-before-update, no future, no cross-segment).",
            "cold_start_flow": "an OOF supervised flow whose source host has no appearance in any earlier observed window of the same continuous segment; history-present otherwise. State resets (session/fold/segment/epoch/train->val) imply cold start.",
            "gap": "current seg_index minus last seg_index of the same source host within the segment, counted in full grid minutes (including empty windows).",
            "unsupervised_context_windows": "non-target grid windows with at least one available observation (1,179); 517 before the first target and 11 between targets are causally usable for targets (528); 651 after the last target are not usable for that fold's targets.",
            "empty_window": "grid minute with zero available same-segment observations.",
            "state_expiry_proposed": "60 grid windows (1 hour); gap > 60 makes the read return zero and the update restart from zero. Not a fitted result; see temporal_plan.md.",
        },
        "totals": total_row,
        "by_fold": {k: clean(v.to_dict()) for k, v in fold_rows.iterrows()},
        "oof_cold_by_class": by_class.to_dict("records"),
        "host_identity_validation": host_stats,
        "raw_observation_counts": raw_stats,
        "gap_bucket_definitions": {"eq1": "gap==1", "2_5": "2<=gap<=5", "6_15": "6<=gap<=15", "16_60": "16<=gap<=60", "gt60": "gap>60"},
        "input_sha256": hashes,
        "limitations": [
            "Coverage is descriptive feasibility only; it does not show that learned memory improves any metric.",
            "Minute-start availability is a simulated clock assumption; there is no CICIDS2017 PCAP and no sub-minute availability evidence.",
            "Prepared cache contains only 301 target graphs; the 1,179 observed non-target windows (983,117 observations) must be built upstream from raw data before replay.",
            "Raw labels are flow-level weak labels; context windows use unlabeled observations only.",
            "Two folds share sessions/hosts/services; this is a development-set feasibility summary, not independent validation.",
            "Cold-start/history-present split uses source-host appearance only; destination hosts/services are not tracked by this memory design.",
        ],
        "not_done": ["No formal GRU training", "No G1 temporal model training", "No performance metric for memory variants", "No docs/118 written by this task"],
    }
    (OUT / "coverage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    # save helper pair table and host index for reproducibility? Keep only compact summaries.
    print(f"coverage rows={len(coverage)} segments={len(seg)} target_windows={int(total['target_windows'])}")
    print(f"available_obs={int(total['n_available_observations'])} target_nodes={int(total['n_target_window_observations'])} OOF={int(total['n_oof_supervised_flows'])}")
    print(f"host_window_pairs={int(total['host_window_pairs'])} recurrent={int(total['recurrent_host_window_pairs'])} cold={int(total['cold_host_window_pairs'])}")
    print(f"oof_history={int(total['n_oof_history_present_flows'])} oof_cold={int(total['n_oof_cold_start_flows'])}")
    print(f"empty_windows={int(total['empty_windows'])} context_windows={int(total['unsupervised_context_windows'])}")
    print(f"checks_pass={sum(1 for c in checks if c['pass'])}/{len(checks)}")
    print(f"elapsed_s={time.time()-t0:.1f}")
    failed = [c for c in checks if not c["pass"]]
    if failed:
        print("FAILED CHECKS:")
        for c in failed:
            print(" -", c["check"], "expected", c["expected"], "actual", c["actual"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
