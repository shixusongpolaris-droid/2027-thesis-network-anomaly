#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""119 §6.1 + 120B §二.1: build the full 1,481-window temporal index for M4-B / G1 no-graph.

Read-only with respect to all frozen inputs (M3 prepared cache, M3 fold table,
strict-v2 target index, audit_118, raw CICIDS2017 TrafficLabelling CSVs).
Writes only inside this task's exclusive scope:

  results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv   (top-level, 1,481 rows)
  results/p2/m4b_nograph_120b_20261231_1045/temporal/
      index_summary.json
      index_checks.json
      segment_summary.csv
      host_key_validation.json
      host_key_target_appearances.csv
      local_index_instability_examples.csv

No GRU/model is trained.  Coverage here means causal history availability only;
it does not establish any GRU performance benefit.  Time is schedule-supported,
minute-start simulated, not packet-verified.

120B revision (docs/120A §二.1): the original builder zeroed ``n_context`` for
non-target windows but derived ``n_context_first_in_segment`` from all
observations, producing negative ``n_context_recurrent_in_segment`` values in
1,129 non-target windows (sum -51,797).  The 120B builder keeps the target-graph
meaning of ``n_context``: only target windows compute graph-context
first/recurrent counts; for non-target windows all three graph-context counts
are 0.  Non-target observations get separate, conserving columns
``non_target_first`` and ``non_target_recurrent`` (= 51,797 / 931,320, sum
983,117).  Negative values are never clipped.  Target windows are unchanged.

Definitions are identical to results/p2/m4b_20261230_1930/temporal_plan.md and
results/audit_118/coverage.py:
  * grid: 1,481 frozen one-minute windows from configs/p2/m3_folds.csv;
  * continuous segment: maximal run of consecutive grid minutes with the same
    session and the same fold (12 total); state resets at every segment start;
  * available observation: label-free raw row with nonblank Timestamp whose
    start and avail_window are in the same continuous segment and in-grid;
  * target window: one of the 301 strict-v2 prepared target windows;
  * source host key: raw `Source IP` string (real source identity), validated
    against prepared source host_keys; never a per-window local node index.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TEMPORAL_DIR = Path(__file__).resolve().parent
RUN_DIR = TEMPORAL_DIR.parent
ROOT = TEMPORAL_DIR.parents[3]

FOLD_CSV = ROOT / "configs/p2/m3_folds.csv"
PREPARED_DIR = ROOT / "results/p2/m3_20261230_1400/prepared"
OOF_MANIFEST = PREPARED_DIR / "oof_manifest.csv.gz"
PREPARED_PKL = PREPARED_DIR / "fold_fold_a_prepared.pkl"
FOLD_CACHE_DIR = ROOT / "results/p2/m2_strict_v2_foldcache_20261230_1326"
AUDIT_DIR = ROOT / "results/audit_118"
RAW_DIR = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"
INDEX_CSV = RUN_DIR / "temporal_index.csv"
# Frozen original run (read-only) and the independent 120 audit comparison file.
ORIGINAL_RUN_DIR = ROOT / "results/p2/m4b_nograph_20261231_0930"
ORIGINAL_INDEX_CSV = ORIGINAL_RUN_DIR / "temporal_index.csv"
AUDIT_120_COMPARISON = ROOT / "results/audit_120/index_comparison.csv"

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SESSION_FILES = {
    "Tue": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
    "ThuAM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "FriPortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "FriDDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}
EXPIRY_WINDOWS = 60
# All per-window quantity fields that must be nonnegative and conserve their
# respective totals (120A §二.1).  Graph-context columns are target-graph only;
# non_target_* columns cover the non-target observation first/recurrent split.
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
TIME_ASSUMPTION = (
    "schedule-supported, minute-start simulated, not packet-verified: raw "
    "Timestamp is floored to the minute (raw hour<6 -> +12h); availability = "
    "start_minute + max(0, floor((max(0, Flow Duration) - 1) / 60,000,000)) "
    "minutes; there is no CICIDS2017 PCAP in the repository."
)


# --------------------------------------------------------------------------- utils
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_host_set(hosts: Sequence[str]) -> str:
    """Stable fingerprint of a sorted unique source-host key set."""
    payload = "\n".join(sorted(set(str(h) for h in hosts))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if obj is pd.NA or obj is pd.NaT:
        return None
    return str(obj)


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def _norm_cell(value: Any) -> Any:
    """Normalize a scalar for cross-file value comparison (NA/bool/int/float)."""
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


def git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def chk(checks: List[Dict[str, Any]], name: str, expected: Any, actual: Any, note: str = "") -> None:
    ok = bool(expected == actual)
    checks.append({"check": name, "expected": expected, "actual": actual, "pass": ok, "note": note})
    if not ok:
        raise AssertionError(f"check failed: {name}: expected={expected!r} actual={actual!r} ({note})")


def chk_close(
    checks: List[Dict[str, Any]], name: str, expected: float, actual: float, note: str = "", tol: float = 1e-12
) -> None:
    ok = bool(abs(float(expected) - float(actual)) <= tol)
    checks.append(
        {
            "check": name,
            "expected": expected,
            "actual": actual,
            "pass": ok,
            "note": note or f"tolerance={tol}",
        }
    )
    if not ok:
        raise AssertionError(f"check failed: {name}: expected={expected!r} actual={actual!r} ({note})")


# --------------------------------------------------------------------------- grid
def load_fold_grid() -> pd.DataFrame:
    fold = pd.read_csv(FOLD_CSV, parse_dates=["window_start"])
    if len(fold) != 1481:
        raise AssertionError(f"expected 1,481 grid minutes, got {len(fold)}")
    return fold


def build_segments(fold: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Maximal runs of consecutive grid minutes sharing session AND fold."""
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
                    "grid": 0,
                }
            )
        segs[-1]["segment_end"] = r.window_start
        segs[-1]["grid"] += 1
        prev = r
    seg = pd.DataFrame(segs)
    wins: List[Dict[str, Any]] = []
    for s in segs:
        for k in range(int(s["grid"])):
            wins.append(
                {
                    "segment_id": int(s["segment_id"]),
                    "seg_index": k,
                    "session": s["session"],
                    "fold": s["fold"],
                    "window_start": s["segment_start"] + pd.Timedelta(minutes=k),
                    "seg_len": int(s["grid"]),
                    "segment_start": s["segment_start"],
                    "segment_end": s["segment_end"],
                }
            )
    win = pd.DataFrame(wins)
    win["window_key"] = win["session"] + "|" + win["window_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return seg, win


# ------------------------------------------------------------------ raw observations
def load_raw_observations(win: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Label-free available-observation universe (same rule as audit_118).

    Returns rows with nonblank Timestamp whose start and avail_window are both
    in the frozen grid and in the same continuous segment.  Only Source IP,
    Timestamp and Flow Duration are read; no label column is touched.
    """
    wm: Dict[Tuple[str, str], Tuple[int, int, str]] = {
        (r.session, r.window_start.strftime("%Y-%m-%d %H:%M:%S")): (int(r.segment_id), int(r.seg_index), r.fold)
        for r in win.itertuples(index=False)
    }
    parts: List[pd.DataFrame] = []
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
            }
        )
        sub = sub[mask].copy()
        raw_stats[sess] = {"file": fn, "raw_rows": int(nraw), "nonblank_timestamp_rows": int(mask.sum())}
        parts.append(sub)
    obs = pd.concat(parts, ignore_index=True)
    start_in = np.fromiter(((s, t) in wm for s, t in zip(obs["session"], obs["start"])), dtype=bool, count=len(obs))
    avail_in = np.fromiter(((s, t) in wm for s, t in zip(obs["session"], obs["avail"])), dtype=bool, count=len(obs))
    obs["start_seg"] = [wm.get((s, t), (None, None, None))[0] for s, t in zip(obs["session"], obs["start"])]
    obs["avail_seg"] = [wm.get((s, t), (None, None, None))[0] for s, t in zip(obs["session"], obs["avail"])]
    both = start_in & avail_in
    same = both & (obs["start_seg"].to_numpy() == obs["avail_seg"].to_numpy())
    avail = obs[same].copy()
    avail["segment_id"] = avail["avail_seg"].astype(int)
    avail["window_key"] = avail["session"] + "|" + avail["avail"]
    wmeta = win[["window_key", "segment_id", "seg_index", "fold"]]
    avail = avail.merge(wmeta, on=["window_key", "segment_id"], how="left", suffixes=("", "_w"))
    if avail["seg_index"].isna().any() or avail["fold"].isna().any():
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
        "per_session": raw_stats,
    }
    return avail, stats


# ----------------------------------------------------------------------- targets / OOF
def load_targets(win: pd.DataFrame) -> pd.DataFrame:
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
        validate="one_to_one",
    )
    out["is_target"] = out["window_key"].isin(set(targets["window_key"]))
    if out.loc[out["is_target"], "epoch"].isna().any():
        raise AssertionError("target epoch missing")
    if (out.loc[out["is_target"], "epoch"] != out.loc[out["is_target"], "fold"]).any():
        raise AssertionError("target epoch/fold mismatch")
    out["target_order"] = out["target_order"].fillna(-1).astype(int)
    out["n_supervised"] = out["n_supervised"].fillna(0).astype(int)
    out["n_flows_target"] = out["n_flows"].fillna(0).astype(int)
    out["n_context"] = out["n_context"].fillna(0).astype(int)
    out = out.drop(columns=["n_flows", "epoch"])
    return out


def load_oof() -> pd.DataFrame:
    oof = pd.read_csv(OOF_MANIFEST)
    if len(oof) != 704192:
        raise AssertionError(f"expected 704,192 OOF rows, got {len(oof)}")
    return oof


# --------------------------------------------------------------- prepared host keys
def validate_prepared_hosts(
    win: pd.DataFrame, targets: pd.DataFrame, avail: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate raw Source IP against prepared host_keys and measure local-index drift.

    The stable identity is raw `Source IP` (and prepared source host key
    ``host_keys[src_idx]``).  ``local_host_index`` is only the per-window
    position inside prepared ``host_keys``; it is recorded here solely to show
    that it is unstable and must never be used as the memory key.
    """
    with open(PREPARED_PKL, "rb") as f:
        d = pickle.load(f)
    graphs = list(d["graphs_fit"]) + list(d["graphs_val"])
    if len(graphs) != 301:
        raise AssertionError(f"expected 301 prepared graphs, got {len(graphs)}")
    meta = targets.set_index("window_key")[["segment_id", "seg_index", "session", "fold", "target_order"]].to_dict("index")
    target_keys = set(targets["window_key"])
    graph_keys = {g["window_key"] for g in graphs}
    if graph_keys != target_keys:
        raise AssertionError("prepared graph window set does not equal target window set")

    raw_sets = {wk: frozenset(s.unique().tolist()) for wk, s in avail.loc[avail["window_key"].isin(target_keys)].groupby("window_key")["src"]}
    raw_counts = {wk: int(v) for wk, v in avail.loc[avail["window_key"].isin(target_keys)].groupby("window_key").size().items()}

    host_rows: List[Dict[str, Any]] = []
    flow_chunks: List[pd.DataFrame] = []
    set_match = 0
    count_match = 0
    per_graph_n_flows_match = 0
    for g in graphs:
        wk = g["window_key"]
        hk = np.asarray(g["host_keys"], dtype=object)
        src_idx = np.asarray(g["src_idx"])
        prepared_src = hk[src_idx]
        prepared_set = frozenset(prepared_src.tolist())
        if raw_sets.get(wk) == prepared_set:
            set_match += 1
        if raw_counts.get(wk) == len(prepared_src):
            count_match += 1
        if len(prepared_src) == int(g["n_flows"]):
            per_graph_n_flows_match += 1
        # per-flow: raw Source IP vs prepared host_keys[src_idx]
        fk = g["flow_keys"]
        flow_chunks.append(
            pd.DataFrame(
                {
                    "session": [x[0] for x in fk],
                    "record": np.asarray([x[1] for x in fk], dtype=np.int64),
                    "graph_window_key": wk,
                    "prepared_src": prepared_src,
                }
            )
        )
        # per-source-host local index = position in prepared host_keys
        for h in sorted(set(prepared_src.tolist())):
            idxs = np.unique(src_idx[prepared_src == h])
            host_rows.append(
                {
                    "window_key": wk,
                    "session": meta[wk]["session"],
                    "fold": meta[wk]["fold"],
                    "segment_id": int(meta[wk]["segment_id"]),
                    "seg_index": int(meta[wk]["seg_index"]),
                    "target_order": int(meta[wk]["target_order"]),
                    "host": h,
                    "local_host_index": int(idxs[0]) if len(idxs) == 1 else -1,
                    "n_local_indices_within_window": int(len(idxs)),
                    "n_flows": int((prepared_src == h).sum()),
                    "n_host_keys_in_window": int(len(hk)),
                }
            )
    hosts = pd.DataFrame(host_rows)
    hosts = hosts.sort_values(["segment_id", "seg_index", "host"]).reset_index(drop=True)
    hosts["prev_seg_index"] = hosts.groupby(["segment_id", "host"])["seg_index"].shift(1)
    hosts["prev_local_host_index"] = hosts.groupby(["segment_id", "host"])["local_host_index"].shift(1)
    hosts["same_segment_repeat"] = hosts["prev_seg_index"].notna()
    hosts["local_index_changed"] = hosts["same_segment_repeat"] & (
        hosts["local_host_index"] != hosts["prev_local_host_index"]
    )

    flows = pd.concat(flow_chunks, ignore_index=True)
    flows = flows.merge(
        avail[["session", "record", "window_key", "src"]],
        on=["session", "record"],
        how="left",
        validate="many_to_one",
    )
    n_unmatched = int(flows["src"].isna().sum())
    n_win_mismatch = int((flows["window_key"] != flows["graph_window_key"]).sum())
    n_host_mismatch = int((flows["src"] != flows["prepared_src"]).sum())
    if n_unmatched or n_win_mismatch or n_host_mismatch:
        raise AssertionError(
            f"per-flow source identity problem: unmatched={n_unmatched} "
            f"window_mismatch={n_win_mismatch} host_mismatch={n_host_mismatch}"
        )

    rep = hosts[hosts["same_segment_repeat"]]
    n_rep = int(len(rep))
    n_changed = int(rep["local_index_changed"].sum())
    n_same = n_rep - n_changed
    stats = {
        "prepared_graphs_loaded": int(len(graphs)),
        "prepared_target_windows": int(len(graph_keys)),
        "raw_source_host_set_matches_prepared_source_host_keys": int(set_match),
        "raw_source_host_count_matches_prepared": int(count_match),
        "prepared_n_flows_equals_raw_target_window_observations": int(per_graph_n_flows_match),
        "per_flow_source_host_identity_checked": int(len(flows)),
        "per_flow_source_host_identity_mismatches": int(n_host_mismatch + n_unmatched),
        "per_flow_window_key_mismatches": int(n_win_mismatch),
        "target_window_host_rows": int(len(hosts)),
        "unique_source_hosts_in_target_windows": int(hosts["host"].nunique()),
        "hosts_with_multiple_local_indices_within_window": int(
            (hosts["n_local_indices_within_window"] != 1).sum()
        ),
        "repeat_host_window_appearances_within_segment": n_rep,
        "repeat_appearances_same_local_index": n_same,
        "repeat_appearances_changed_local_index": n_changed,
        "repeat_appearances_changed_local_index_share": _safe_div(float(n_changed), float(n_rep)),
        "source_host_key_definition": (
            "raw Source IP string stripped, validated per flow against prepared host_keys[src_idx]; "
            "never a per-window local node index"
        ),
        "local_host_index_definition": (
            "position of the source host inside the prepared graph's host_keys array in that window; "
            "unstable across windows and recorded only as a negative control"
        ),
    }
    return hosts, stats


# ------------------------------------------------------- 120B context-count fix
def derive_context_counts(win: pd.DataFrame) -> pd.DataFrame:
    """Derive graph-context counts and the non-target observation split (120B).

    Target windows (``is_target=True``) are prepared graph windows, so the
    graph-context counts are the residual of all available observations after
    supervised OOF flows:

      * ``n_context_first_in_segment = n_obs_first_in_segment - n_supervised_first_in_segment``
      * ``n_context_recurrent_in_segment = n_context - n_context_first_in_segment``

    Non-target windows (``is_target=False``) are NOT prepared graph windows and
    have no graph context: ``n_context``, ``n_context_first_in_segment`` and
    ``n_context_recurrent_in_segment`` are all 0.  Their observations are split
    into separate columns:

      * ``non_target_first = n_obs_first_in_segment``
      * ``non_target_recurrent = n_obs - n_obs_first_in_segment``

    No value is clipped: counts either conserve or the caller's checks/tests
    fail.  The original builder applied the target-window subtraction to every
    row, which made ``n_context_recurrent_in_segment`` negative in 1,129
    non-target windows (sum -51,797).
    """
    required = [
        "is_target",
        "n_obs",
        "n_obs_first_in_segment",
        "n_supervised_first_in_segment",
        "n_context",
    ]
    missing = [c for c in required if c not in win.columns]
    if missing:
        raise KeyError(f"derive_context_counts missing columns: {missing}")
    out = win.copy()
    is_target = out["is_target"].astype(bool)
    n_obs = out["n_obs"].astype("int64")
    n_obs_first = out["n_obs_first_in_segment"].astype("int64")
    n_sup_first = out["n_supervised_first_in_segment"].astype("int64")
    n_context = out["n_context"].astype("int64")
    out["n_context_first_in_segment"] = (n_obs_first - n_sup_first).where(is_target, 0).astype("int64")
    out["n_context_recurrent_in_segment"] = (
        n_context - out["n_context_first_in_segment"]
    ).where(is_target, 0).astype("int64")
    out["non_target_first"] = n_obs_first.where(~is_target, 0).astype("int64")
    out["non_target_recurrent"] = (n_obs - n_obs_first).where(~is_target, 0).astype("int64")
    return out


# ---------------------------------------------------------------------------- main
def main() -> int:
    t0 = time.time()
    TEMPORAL_DIR.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []
    fold = load_fold_grid()
    seg, win = build_segments(fold)
    if len(seg) != 12:
        raise AssertionError(f"expected 12 continuous segments, got {len(seg)}")
    if win["window_key"].nunique() != len(win):
        raise AssertionError("duplicate grid windows")
    win = win.sort_values(["segment_id", "seg_index"]).reset_index(drop=True)
    win["grid_row"] = np.arange(len(win), dtype=int)

    # state-reset boundaries: first window of each continuous segment
    session_first = win.groupby("session")["seg_index"].transform("min").eq(win["seg_index"]) & (
        win["seg_index"] == 0
    )
    win["is_segment_start"] = win["seg_index"].eq(0)
    win["is_segment_end"] = win["seg_index"].eq(win["seg_len"] - 1)
    reset_kind: List[str] = []
    prev_session: Optional[str] = None
    prev_fold: Optional[str] = None
    for r in win.itertuples(index=False):
        if r.seg_index != 0:
            reset_kind.append("")
            continue
        if prev_session is None:
            reset_kind.append("run_start")
        elif r.session != prev_session:
            reset_kind.append("session_change")
        elif r.fold != prev_fold:
            reset_kind.append("fold_change")
        else:
            reset_kind.append("segment_gap")
        prev_session, prev_fold = r.session, r.fold
    win["reset_kind"] = reset_kind
    win["state_reset_before"] = win["is_segment_start"]
    win["state_reset_after"] = win["is_segment_end"]
    win["is_session_start"] = win["is_segment_start"] & win["session"].ne(win["session"].shift(1))
    win["is_session_end"] = win["is_segment_end"] & win["session"].ne(win["session"].shift(-1))

    avail, raw_stats = load_raw_observations(win)
    win = load_targets(win)
    oof = load_oof()
    target_keys = set(win.loc[win["is_target"], "window_key"])

    # ---- per-window observation aggregates ------------------------------------
    by_win = avail.groupby("window_key").agg(n_obs=("record", "size"), n_source_hosts=("src", "nunique"))
    hosts_join = avail.groupby("window_key")["src"].agg(lambda s: ";".join(sorted(set(s.tolist()))))
    by_win["source_hosts"] = hosts_join
    by_win = by_win.reset_index()
    win = win.merge(by_win, on="window_key", how="left")
    win["n_obs"] = win["n_obs"].fillna(0).astype(int)
    win["n_source_hosts"] = win["n_source_hosts"].fillna(0).astype(int)
    win["source_hosts"] = win["source_hosts"].fillna("")
    win["observed"] = win["n_obs"] > 0
    win["empty_window"] = ~win["observed"]
    # prior grid-window counts inside the same continuous segment (reset-aware)
    win["prior_observed_windows"] = (
        win.groupby("segment_id")["observed"].transform(lambda s: s.astype(int).cumsum().shift(1, fill_value=0)).astype(int)
    )
    win["prior_target_windows"] = (
        win.groupby("segment_id")["is_target"].transform(lambda s: s.astype(int).cumsum().shift(1, fill_value=0)).astype(int)
    )
    win["prior_empty_windows"] = win["seg_index"] - win["prior_observed_windows"]
    win["n_observed_host_pairs"] = win["n_source_hosts"]
    win["source_host_count"] = win["n_source_hosts"]
    win["source_hosts_sha256"] = [
        sha256_host_set(h.split(";")) if h else sha256_host_set([]) for h in win["source_hosts"]
    ]

    # ---- reset-aware host-window recurrence (history existence, no expiry) -----
    hw = (
        avail.groupby(["segment_id", "seg_index", "window_key", "src"], as_index=False)
        .agg(n_obs=("record", "size"))
        .sort_values(["segment_id", "seg_index", "src"])
        .reset_index(drop=True)
    )
    hw["last_seen_seg_index"] = hw.groupby(["segment_id", "src"])["seg_index"].shift(1)
    hw["same_segment_repeat"] = hw["last_seen_seg_index"].notna()
    hw["gap"] = np.where(hw["same_segment_repeat"], hw["seg_index"] - hw["last_seen_seg_index"], np.nan)
    hw["expired"] = hw["gap"] > EXPIRY_WINDOWS
    hw["valid"] = hw["same_segment_repeat"] & ~hw["expired"]
    hw["first_in_segment"] = ~hw["same_segment_repeat"]

    # attach per-observation first-in-segment flag (host identity is stable raw Source IP)
    obs2 = avail.merge(
        hw[["window_key", "src", "same_segment_repeat", "gap", "expired", "valid"]],
        on=["window_key", "src"],
        how="left",
        validate="many_to_one",
    )
    if obs2["same_segment_repeat"].isna().any():
        raise AssertionError("available observation missing host-window recurrence row")
    obs2["first_in_segment"] = ~obs2["same_segment_repeat"].astype(bool)
    first_by_win = obs2.groupby("window_key")["first_in_segment"].sum()
    win["n_obs_first_in_segment"] = win["window_key"].map(first_by_win).fillna(0).astype(int)
    win["n_obs_recurrent_in_segment"] = win["n_obs"] - win["n_obs_first_in_segment"]

    # ---- OOF flows: history existence / expiry (same host-window status) -------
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
        hw[["window_key", "src", "same_segment_repeat", "last_seen_seg_index", "gap", "expired", "valid"]],
        on=["window_key", "src"],
        how="left",
        suffixes=("", "_hw"),
    )
    if m["same_segment_repeat"].isna().any():
        raise AssertionError("OOF flow missing host-window recurrence row")
    m["same_segment_repeat"] = m["same_segment_repeat"].astype(bool)
    m["expired"] = m["expired"].fillna(False).astype(bool)
    m["valid"] = m["valid"].fillna(False).astype(bool)
    m["first_seen"] = ~m["same_segment_repeat"]
    m["class"] = m["y"].map(dict(enumerate(CLASSES)))

    oof_by_win = m.groupby("window_key").agg(
        n_oof=("record", "size"),
        n_oof_first_in_segment=("first_seen", "sum"),
        n_oof_expired=("expired", "sum"),
        n_oof_valid=("valid", "sum"),
    )
    oof_by_win["n_oof_recurrent_in_segment"] = oof_by_win["n_oof"] - oof_by_win["n_oof_first_in_segment"]
    win = win.merge(oof_by_win, on="window_key", how="left")
    for c in ["n_oof", "n_oof_first_in_segment", "n_oof_recurrent_in_segment", "n_oof_expired", "n_oof_valid"]:
        win[c] = win[c].fillna(0).astype(int)
    win["n_supervised_first_in_segment"] = win["n_oof_first_in_segment"]
    win["n_supervised_recurrent_in_segment"] = win["n_oof_recurrent_in_segment"]
    # 120B §二.1: target windows only compute graph-context counts; non-target
    # windows get three zero graph-context counts plus separate non-target
    # observation first/recurrent counts.  Never clip negatives.
    win = derive_context_counts(win)

    # ---- target positions, context regions, target breakdown -------------------
    first_last: Dict[int, Tuple[int, int, int]] = {}
    for sid, g in win.groupby("segment_id"):
        ti = g.loc[g["is_target"], "seg_index"]
        first_last[int(sid)] = (int(ti.min()), int(ti.max()), int(len(ti)))
    win["seg_target_count"] = win["segment_id"].map(lambda s: first_last[int(s)][2])
    win["seg_first_target_index"] = win["segment_id"].map(lambda s: first_last[int(s)][0])
    win["seg_last_target_index"] = win["segment_id"].map(lambda s: first_last[int(s)][1])
    win["target_ordinal_in_segment"] = 0
    win.loc[win["is_target"], "target_ordinal_in_segment"] = (
        win.loc[win["is_target"]].groupby("segment_id").cumcount() + 1
    ).astype(int)

    def _target_position(r: Any) -> str:
        if not r.is_target:
            return "none"
        n = int(r.seg_target_count)
        if n == 1:
            return "single_target"
        if int(r.target_ordinal_in_segment) == 1:
            return "first_target"
        if int(r.target_ordinal_in_segment) == n:
            return "last_target"
        return "intermediate_target"

    win["target_position"] = win.apply(_target_position, axis=1)

    first_idx = win["seg_first_target_index"]
    last_idx = win["seg_last_target_index"]
    not_target = ~win["is_target"]
    win["before_first_target"] = not_target & (win["seg_index"] < first_idx)
    win["between_targets"] = not_target & (win["seg_index"] > first_idx) & (win["seg_index"] < last_idx)
    win["after_last_target"] = not_target & (win["seg_index"] > last_idx)

    role = np.full(len(win), "", dtype=object)
    for i, r in enumerate(win.itertuples(index=False)):
        if r.is_target:
            role[i] = "target"
            continue
        if r.seg_index < first_idx.iloc[i]:
            reg = "pre_first"
        elif r.seg_index < last_idx.iloc[i]:
            reg = "between"
        else:
            reg = "tail"
        role[i] = ("empty_" if r.empty_window else "") + reg + ("" if r.empty_window else "_observed")
    win["window_role"] = role
    win["pre_first_target_observed"] = win["window_role"].eq("pre_first_observed")
    win["between_target_observed"] = win["window_role"].eq("between_observed")
    win["tail_after_last_target_observed"] = win["window_role"].eq("tail_observed")

    # preceding non-target observed windows for each target (pre-first or between)
    prior_ctx: List[Any] = [None] * len(win)
    prior_region: List[str] = [""] * len(win)
    for sid, g in win.groupby("segment_id"):
        g = g.sort_values("seg_index")
        nt_cum = np.cumsum((~g["is_target"].to_numpy()) & (g["n_obs"].to_numpy() > 0))
        target_positions = np.flatnonzero(g["is_target"].to_numpy())
        prev_pos = -1
        for pos in target_positions:
            ctx_before_now = int(nt_cum[pos - 1]) if pos > 0 else 0
            ctx_before_prev = int(nt_cum[prev_pos - 1]) if prev_pos > 0 else 0
            cnt = ctx_before_now - ctx_before_prev
            row_idx = g.index[pos]
            prior_ctx[row_idx] = cnt
            prior_region[row_idx] = "pre_first" if prev_pos == -1 else ("between" if cnt > 0 else "none")
            prev_pos = pos
    win["prior_context_observed_windows"] = prior_ctx
    win["prior_context_region"] = prior_region

    # ---- host key validation ----------------------------------------------------
    host_appearances, host_stats = validate_prepared_hosts(win, win.loc[win["is_target"]], avail)
    # prepared source host info on target windows only
    prep_set = (
        host_appearances.groupby("window_key")["host"].apply(lambda s: set(s.tolist())).to_dict()
    )
    prep_hash = {wk: sha256_host_set(v) for wk, v in prep_set.items()}
    prep_count = {wk: len(v) for wk, v in prep_set.items()}
    win["prepared_source_host_count"] = win["window_key"].map(prep_count)
    win["prepared_source_hosts_sha256"] = win["window_key"].map(prep_hash)
    win["source_host_set_matches_prepared"] = pd.Series(
        [bool(wk in prep_set and set(h.split(";")) == prep_set[wk]) for wk, h in zip(win["window_key"], win["source_hosts"])],
        index=win.index,
    )
    non_target_mask = ~win["is_target"]
    win["source_host_set_matches_prepared"] = win["source_host_set_matches_prepared"].astype(object)
    win["prepared_source_host_count"] = win["prepared_source_host_count"].astype(object)
    win["prepared_source_hosts_sha256"] = win["prepared_source_hosts_sha256"].astype(object)
    for col in ["prepared_source_host_count", "prepared_source_hosts_sha256", "source_host_set_matches_prepared"]:
        win.loc[non_target_mask, col] = None
    win["prepared_source_host_count"] = win["prepared_source_host_count"].astype("Int64")

    # ---- segment summary (must match results/audit_118/windows.csv) ------------
    seg_rows: List[Dict[str, Any]] = []
    for sid, g in win.groupby("segment_id"):
        g = g.sort_values("seg_index")
        first, last, _ = first_last[int(sid)]
        nt_obs = g[(~g["is_target"]) & g["observed"]]
        seg_rows.append(
            {
                "segment_id": int(sid),
                "session": g["session"].iloc[0],
                "fold": g["fold"].iloc[0],
                "session_segment": 0,  # filled below by within-session segment ordinal
                "segment_start": g["window_start"].min().strftime("%Y-%m-%d %H:%M:%S"),
                "segment_end": g["window_start"].max().strftime("%Y-%m-%d %H:%M:%S"),
                "grid": int(len(g)),
                "empty": int(g["empty_window"].sum()),
                "targets": int(g["is_target"].sum()),
                "before_first": int((nt_obs["seg_index"] < first).sum()),
                "through_last": int((nt_obs["seg_index"] < last).sum()),
                "after_last": int((nt_obs["seg_index"] > last).sum()),
                "rows_through_last": int(nt_obs.loc[nt_obs["seg_index"] < last, "n_obs"].sum()),
                "rows_after_last": int(nt_obs.loc[nt_obs["seg_index"] > last, "n_obs"].sum()),
                "available": int(g["n_obs"].sum()),
                "target_first_index": first,
                "target_last_index": last,
                "target_flows": int(g["n_supervised"].sum()),
                "target_context_flows": int(g["n_context"].sum()),
                "target_window_observations": int(g.loc[g["is_target"], "n_obs"].sum()),
                "non_target_observations": int(g.loc[~g["is_target"], "n_obs"].sum()),
                "reset_kind": g.loc[g["is_segment_start"], "reset_kind"].iloc[0],
            }
        )
    seg_summary = pd.DataFrame(seg_rows)
    seg_summary["session_segment"] = seg_summary.groupby("session").cumcount() + 1
    seg_summary.to_csv(TEMPORAL_DIR / "segment_summary.csv", index=False)

    audit_windows = pd.read_csv(AUDIT_DIR / "windows.csv")
    merged_audit = seg_summary.merge(
        audit_windows, left_on=["session", "session_segment"], right_on=["session", "segment"], how="outer", suffixes=("", "_audit")
    )
    audit_cols = [
        "grid",
        "empty",
        "targets",
        "before_first",
        "through_last",
        "after_last",
        "rows_through_last",
        "rows_after_last",
        "available",
    ]
    audit_cell_mismatch = 0
    for c in audit_cols:
        audit_cell_mismatch += int((merged_audit[c] != merged_audit[c + "_audit"]).sum())
    # count rows where all cells equal
    audit_rows_equal = 0
    for _, r in merged_audit.iterrows():
        if all(int(r[c]) == int(r[c + "_audit"]) for c in audit_cols):
            audit_rows_equal += 1

    # also compare cold by fold/class against audit_118/cold.csv
    cold = (
        m.groupby(["fold", "y"])
        .agg(
            oof=("record", "size"),
            first_seen=("first_seen", "sum"),
            expired=("expired", "sum"),
            valid_memory=("valid", "sum"),
        )
        .reset_index()
    )
    cold["class"] = cold["y"].map(dict(enumerate(CLASSES)))
    audit_cold = pd.read_csv(AUDIT_DIR / "cold.csv")
    cold_cmp = cold.rename(columns={"y": "label"}).merge(
        audit_cold, on=["fold", "label"], how="outer", suffixes=("", "_audit")
    )
    cold_cell_mismatch = 0
    for c in ["oof", "first_seen", "expired", "valid_memory"]:
        cold_cell_mismatch += int((cold_cmp[c] != cold_cmp[c + "_audit"]).sum())

    # ---- index columns ---------------------------------------------------------
    index = win.copy()
    index["grid_minute"] = index["window_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    index["window_start_str"] = index["window_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    index["segment_start_str"] = index["segment_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    index["segment_end_str"] = index["segment_end"].dt.strftime("%Y-%m-%d %H:%M:%S")
    index["target_position"] = index["target_position"].astype(str)
    index["prior_context_observed_windows"] = pd.array(index["prior_context_observed_windows"], dtype="Int64")
    index["prior_context_region"] = index["prior_context_region"].astype(str)
    index["target_order"] = index["target_order"].astype(int)
    index["is_target"] = index["is_target"].astype(bool)
    for col in ["prepared_source_host_count"]:
        index[col] = index[col].astype("Int64")

    index_cols = [
        "grid_row",
        "window_key",
        "session",
        "fold",
        "grid_minute",
        "window_start_str",
        "segment_id",
        "seg_index",
        "seg_len",
        "segment_start_str",
        "segment_end_str",
        "is_segment_start",
        "state_reset_before",
        "reset_kind",
        "is_segment_end",
        "state_reset_after",
        "is_session_start",
        "is_session_end",
        "is_target",
        "target_order",
        "target_ordinal_in_segment",
        "target_position",
        "window_role",
        "before_first_target",
        "between_targets",
        "after_last_target",
        "empty_window",
        "observed",
        "pre_first_target_observed",
        "between_target_observed",
        "tail_after_last_target_observed",
        "seg_target_count",
        "seg_first_target_index",
        "seg_last_target_index",
        "prior_observed_windows",
        "prior_target_windows",
        "prior_empty_windows",
        "prior_context_observed_windows",
        "prior_context_region",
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
        "n_oof",
        "n_oof_first_in_segment",
        "n_oof_expired",
        "n_oof_valid",
        "source_hosts",
        "source_host_count",
        "source_hosts_sha256",
        "prepared_source_host_count",
        "prepared_source_hosts_sha256",
        "source_host_set_matches_prepared",
        # 120B §二.1 additions (appended; the original 60 columns keep their
        # order and values, and target rows are unchanged).
        "non_target_first",
        "non_target_recurrent",
    ]
    index_out = index[index_cols].copy()
    index_out = index_out.rename(columns={"window_start_str": "window_start"})
    # keep original window_start as the grid minute string; grid_minute is the same value
    index_out = index_out.rename(columns={"segment_start_str": "segment_start", "segment_end_str": "segment_end"})
    index_out.to_csv(INDEX_CSV, index=False)
    index_hash = sha256_file(INDEX_CSV)

    # ---- 120B: compare with the frozen original index and audit_120 table ------
    original_index = pd.read_csv(ORIGINAL_INDEX_CSV)
    orig_keyed = original_index.set_index("window_key").sort_index()
    rev_keyed = index_out.set_index("window_key").sort_index()
    if not orig_keyed.index.equals(rev_keyed.index):
        raise AssertionError("REV index window_key set differs from the frozen original index")
    if not rev_keyed.index.is_unique:
        raise AssertionError("REV index window_key is not unique")
    target_mask = orig_keyed["is_target"].astype(bool)
    non_target_mask = ~target_mask
    if not target_mask.equals(rev_keyed["is_target"].astype(bool)):
        raise AssertionError("REV index is_target differs from the frozen original index")
    orig_cols = list(original_index.columns)
    missing_orig_cols = [c for c in orig_cols if c not in list(index_out.columns)]
    if missing_orig_cols:
        raise AssertionError(f"REV index dropped original columns: {missing_orig_cols}")
    orig_value_cols = [c for c in orig_cols if c != "window_key"]
    corrected_cols = ["n_context_first_in_segment", "n_context_recurrent_in_segment"]
    other_orig_cols = [c for c in orig_value_cols if c not in corrected_cols]

    def _diff_columns(left: pd.DataFrame, right: pd.DataFrame, cols: List[str], mask: Optional[pd.Series]) -> List[str]:
        bad: List[str] = []
        for c in cols:
            if mask is None:
                lv = left[c].map(_norm_cell).tolist()
                rv = right[c].map(_norm_cell).tolist()
            else:
                lv = left.loc[mask, c].map(_norm_cell).tolist()
                rv = right.loc[mask, c].map(_norm_cell).tolist()
            if lv != rv:
                bad.append(c)
        return bad

    target_all_bad_cols = _diff_columns(rev_keyed, orig_keyed, orig_value_cols, target_mask)
    target_ctx_bad_cols = _diff_columns(rev_keyed, orig_keyed, corrected_cols, target_mask)
    non_target_other_bad_cols = _diff_columns(rev_keyed, orig_keyed, other_orig_cols, non_target_mask)
    changed_cells_mask = (
        rev_keyed[corrected_cols].apply(lambda s: s.map(_norm_cell))
        != orig_keyed[corrected_cols].apply(lambda s: s.map(_norm_cell))
    )
    changed_mask = changed_cells_mask.any(axis=1)
    orig_negative_mask = orig_keyed["n_context_recurrent_in_segment"] < 0
    changed_rows = int(changed_mask.sum())
    changed_existing_cells = int(changed_cells_mask.to_numpy().sum())
    orig_negative_rows = int(orig_negative_mask.sum())
    orig_negative_sum = int(orig_keyed.loc[orig_negative_mask, "n_context_recurrent_in_segment"].sum())
    orig_min_context_recurrent = int(orig_keyed["n_context_recurrent_in_segment"].min())
    orig_first_row = orig_keyed.iloc[0]
    orig_first_row_negative = int(orig_first_row["n_context_recurrent_in_segment"])
    changed_equals_original_negative = bool(changed_mask.equals(orig_negative_mask))
    target_ctx_identical_rows = int(len(orig_keyed.loc[target_mask, corrected_cols].index)) if target_ctx_bad_cols == [] else 0
    target_all_identical_rows = int(target_mask.sum()) if target_all_bad_cols == [] else 0
    non_target_other_identical_rows = int(non_target_mask.sum()) if non_target_other_bad_cols == [] else 0

    # independent audit_120 expected corrected values
    audit_cmp = pd.read_csv(AUDIT_120_COMPARISON)
    audit_keyed = audit_cmp.set_index("window_key").sort_index()
    if not audit_keyed.index.equals(rev_keyed.index):
        raise AssertionError("audit_120 index_comparison window_key set differs from REV index")
    audit_fields = [
        "is_target",
        "n_obs",
        "n_context",
        "n_context_first_in_segment",
        "n_context_recurrent_in_segment",
        "non_target_first",
        "non_target_recurrent",
    ]
    audit_bad_cols = _diff_columns(rev_keyed, audit_keyed, audit_fields, None)
    audit_observed_bad_cols: List[str] = []
    for col, acol in [
        ("n_context_first_in_segment", "observed_n_context_first_in_segment"),
        ("n_context_recurrent_in_segment", "observed_n_context_recurrent_in_segment"),
    ]:
        if orig_keyed[col].map(_norm_cell).tolist() != audit_keyed[acol].map(_norm_cell).tolist():
            audit_observed_bad_cols.append(col)
    audit_rows_matching = int(len(rev_keyed)) if not audit_bad_cols else 0
    audit_observed_matching = int(len(orig_keyed)) if not audit_observed_bad_cols else 0
    audit_120_comparison = {
        "path": str(AUDIT_120_COMPARISON.relative_to(ROOT)),
        "rows": int(len(audit_keyed)),
        "expected_corrected_fields": audit_fields,
        "rows_matching_all_corrected_fields": audit_rows_matching,
        "mismatched_corrected_fields": audit_bad_cols,
        "original_observed_fields": [
            "observed_n_context_first_in_segment",
            "observed_n_context_recurrent_in_segment",
        ],
        "original_rows_matching_observed_fields": audit_observed_matching,
        "mismatched_observed_fields": audit_observed_bad_cols,
    }

    # ---- host key outputs ------------------------------------------------------
    host_appearances.to_csv(TEMPORAL_DIR / "host_key_target_appearances.csv", index=False)
    ex = host_appearances.loc[host_appearances["local_index_changed"]].head(20).copy()
    ex.to_csv(TEMPORAL_DIR / "local_index_instability_examples.csv", index=False)
    with open(TEMPORAL_DIR / "host_key_validation.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **host_stats,
                "raw_source_host_set_matches_prepared_share": _safe_div(
                    float(host_stats["raw_source_host_set_matches_prepared_source_host_keys"]), 301.0
                ),
                "note": (
                    "raw Source IP and prepared source host key host_keys[src_idx] agree per flow on all "
                    "837,374 target-window observations; the per-window local host index changed in "
                    "16,495/16,896 (97.63%) same-segment repeat appearances, so it is rejected as a memory key."
                ),
            },
            f,
            indent=2,
            default=_json_default,
        )

    # ---- checks ----------------------------------------------------------------
    counts = {
        "grid_minutes": int(len(win)),
        "sessions": int(win["session"].nunique()),
        "continuous_segments": int(win["segment_id"].nunique()),
        "reset_boundaries": int(win["state_reset_before"].sum()),
        "segment_end_boundaries": int(win["state_reset_after"].sum()),
        "target_windows": int(win["is_target"].sum()),
        "target_windows_fold_a": int((win["is_target"] & win["fold"].eq("fold_a")).sum()),
        "target_windows_fold_b": int((win["is_target"] & win["fold"].eq("fold_b")).sum()),
        "target_sessions": int(win.loc[win["is_target"], "session"].nunique()),
        "non_target_observed_windows": int(win["window_role"].str.endswith("_observed").sum()),
        "pre_first_target_observed_windows": int(win["pre_first_target_observed"].sum()),
        "between_target_observed_windows": int(win["between_target_observed"].sum()),
        "tail_after_last_target_observed_windows": int(win["tail_after_last_target_observed"].sum()),
        "empty_windows": int(win["empty_window"].sum()),
        "empty_pre_first_windows": int(win["window_role"].eq("empty_pre_first").sum()),
        "empty_between_windows": int(win["window_role"].eq("empty_between").sum()),
        "empty_tail_windows": int(win["window_role"].eq("empty_tail").sum()),
        "observed_windows": int(win["observed"].sum()),
        "target_first_target_windows": int(win["target_position"].eq("first_target").sum()),
        "target_intermediate_target_windows": int(win["target_position"].eq("intermediate_target").sum()),
        "target_last_target_windows": int(win["target_position"].eq("last_target").sum()),
        "target_single_target_windows": int(win["target_position"].eq("single_target").sum()),
        "targets_with_pre_first_observed_context": int(
            (win["is_target"] & win["prior_context_region"].eq("pre_first") & (win["prior_context_observed_windows"] > 0)).sum()
        ),
        "targets_with_between_observed_context": int(
            (win["is_target"] & win["prior_context_region"].eq("between") & (win["prior_context_observed_windows"] > 0)).sum()
        ),
        "targets_without_preceding_non_target_observed_context": int(
            (win["is_target"] & win["prior_context_region"].eq("none")).sum()
        ),
        "target_prior_context_observed_windows_total": int(
            pd.array(win.loc[win["is_target"], "prior_context_observed_windows"], dtype="Int64").sum()
        ),
        "target_windows_with_prior_observed_windows": int(
            (win.loc[win["is_target"], "prior_observed_windows"] > 0).sum()
        ),
        "target_min_prior_observed_windows": int(win.loc[win["is_target"], "prior_observed_windows"].min()),
        "target_min_prior_context_observed_windows": int(
            pd.array(win.loc[win["is_target"], "prior_context_observed_windows"], dtype="Int64").min()
        ),
        "target_windows_with_prior_target_windows": int(
            (win.loc[win["is_target"], "prior_target_windows"] > 0).sum()
        ),
        "target_window_observations": int(win.loc[win["is_target"], "n_obs"].sum()),
        "target_supervised_flows": int(win.loc[win["is_target"], "n_supervised"].sum()),
        "target_context_flows": int(win.loc[win["is_target"], "n_context"].sum()),
        "non_target_observations": int(win.loc[~win["is_target"], "n_obs"].sum()),
        "available_observations": int(len(avail)),
        "raw_rows_total": int(raw_stats["raw_rows_total"]),
        "raw_nonblank_timestamp_rows": int(raw_stats["observation_rows_nonblank_timestamp"]),
        "avail_outside_grid_rows": int(raw_stats["avail_outside_grid"]),
        "cross_segment_rows": int(raw_stats["cross_segment_start_to_avail"]),
        "oof_rows": int(len(oof)),
        "oof_target_windows": int(oof["window_key"].nunique()),
        "oof_unmatched_rows": n_unmatched,
        "oof_fold_mismatch_rows": n_fold_mismatch,
        "oof_non_target_rows": n_non_target,
        "target_first_in_segment_flows": int(win.loc[win["is_target"], "n_oof_first_in_segment"].sum()),
        "target_recurrent_flows": int(win.loc[win["is_target"], "n_oof_recurrent_in_segment"].sum()),
        "target_first_seen_flows": int(win.loc[win["is_target"], "n_oof_first_in_segment"].sum()),
        "target_expired_flows": int(win.loc[win["is_target"], "n_oof_expired"].sum()),
        "target_valid_flows": int(win.loc[win["is_target"], "n_oof_valid"].sum()),
        "target_obs_equals_supervised_plus_context_windows": int(
            (win.loc[win["is_target"], "n_obs"] == win.loc[win["is_target"], "n_supervised"] + win.loc[win["is_target"], "n_context"]).sum()
        ),
        "prepared_n_flows_equals_raw_target_obs_windows": int(
            host_stats["prepared_n_flows_equals_raw_target_window_observations"]
        ),
        "targets_with_prior_target_windows": int(
            (win["is_target"] & (win["target_ordinal_in_segment"] > 1)).sum()
        ),
        "host_window_pairs_all": int(len(hw)),
        "host_window_pairs_target": int(win["n_source_hosts"].loc[win["is_target"]].sum()),
        "host_window_pairs_first_in_segment_all": int(hw["first_in_segment"].sum()),
        "host_window_pairs_repeat_all": int(hw["same_segment_repeat"].sum()),
        "host_window_pairs_expired_all": int(hw["expired"].sum()),
        "host_window_pairs_valid_all": int(hw["valid"].sum()),
        # ---- 120B §二.1 corrected context / non-target observation counts ------
        "target_context_first_in_segment_flows": int(
            win.loc[win["is_target"], "n_context_first_in_segment"].sum()
        ),
        "target_context_recurrent_in_segment_flows": int(
            win.loc[win["is_target"], "n_context_recurrent_in_segment"].sum()
        ),
        "target_context_first_plus_recurrent_total": int(
            win.loc[win["is_target"], "n_context_first_in_segment"].sum()
            + win.loc[win["is_target"], "n_context_recurrent_in_segment"].sum()
        ),
        "non_target_first_in_segment_obs": int(win.loc[~win["is_target"], "non_target_first"].sum()),
        "non_target_recurrent_in_segment_obs": int(win.loc[~win["is_target"], "non_target_recurrent"].sum()),
        "non_target_first_plus_recurrent_total": int(
            win.loc[~win["is_target"], "non_target_first"].sum()
            + win.loc[~win["is_target"], "non_target_recurrent"].sum()
        ),
        "negative_count_cells": int((index_out[COUNT_COLS] < 0).sum().sum()),
        "windows_with_any_negative_count": int((index_out[COUNT_COLS] < 0).any(axis=1).sum()),
        "target_windows_context_first_plus_recurrent_equals_context": int(
            (
                win.loc[win["is_target"], "n_context_first_in_segment"]
                + win.loc[win["is_target"], "n_context_recurrent_in_segment"]
                == win.loc[win["is_target"], "n_context"]
            ).sum()
        ),
        "target_windows_context_equals_obs_minus_supervised": int(
            (win.loc[win["is_target"], "n_context"] == win.loc[win["is_target"], "n_obs"] - win.loc[win["is_target"], "n_supervised"]).sum()
        ),
        "non_target_windows_obs_equals_first_plus_recurrent": int(
            (
                win.loc[~win["is_target"], "n_obs"]
                == win.loc[~win["is_target"], "non_target_first"] + win.loc[~win["is_target"], "non_target_recurrent"]
            ).sum()
        ),
        "non_target_windows_graph_context_all_zero": int(
            (
                (win.loc[~win["is_target"], "n_context"] == 0)
                & (win.loc[~win["is_target"], "n_context_first_in_segment"] == 0)
                & (win.loc[~win["is_target"], "n_context_recurrent_in_segment"] == 0)
            ).sum()
        ),
        "target_windows_non_target_counts_zero": int(
            (
                (win.loc[win["is_target"], "non_target_first"] == 0)
                & (win.loc[win["is_target"], "non_target_recurrent"] == 0)
            ).sum()
        ),
        "original_index_negative_rows": orig_negative_rows,
        "original_index_negative_sum": orig_negative_sum,
        "original_index_min_context_recurrent": orig_min_context_recurrent,
        "original_index_first_row_context_recurrent": orig_first_row_negative,
        "changed_rows_vs_original": changed_rows,
        "changed_existing_cells_vs_original": changed_existing_cells,
        "target_rows_context_identical_to_original": target_ctx_identical_rows,
        "target_rows_all_original_columns_identical_to_original": target_all_identical_rows,
        "non_target_rows_other_columns_identical_to_original": non_target_other_identical_rows,
        "audit_120_rows_matching_corrected_fields": audit_rows_matching,
        "audit_120_original_observed_rows_matching": audit_observed_matching,
    }

    chk(checks, "grid_minutes", 1481, counts["grid_minutes"], "frozen configs/p2/m3_folds.csv")
    chk(checks, "sessions", 5, counts["sessions"])
    chk(checks, "continuous_segments", 12, counts["continuous_segments"], "6 per fold")
    chk(checks, "reset_boundaries", 12, counts["reset_boundaries"], "one state reset at each segment start")
    chk(checks, "segment_end_boundaries", 12, counts["segment_end_boundaries"], "one state reset after each segment end")
    chk(checks, "target_windows", 301, counts["target_windows"])
    chk(checks, "target_windows_fold_a", 159, counts["target_windows_fold_a"])
    chk(checks, "target_windows_fold_b", 142, counts["target_windows_fold_b"])
    chk(checks, "target_sessions", 5, counts["target_sessions"])
    chk(checks, "pre_first_target_observed_windows", 517, counts["pre_first_target_observed_windows"])
    chk(checks, "between_target_observed_windows", 11, counts["between_target_observed_windows"])
    chk(checks, "tail_after_last_target_observed_windows", 651, counts["tail_after_last_target_observed_windows"])
    chk(checks, "non_target_observed_windows", 1179, counts["non_target_observed_windows"])
    chk(checks, "empty_windows", 1, counts["empty_windows"], "Tue 2017-07-04 08:53, segment 8 index 0")
    chk(checks, "observed_windows", 1480, counts["observed_windows"])
    chk(
        checks,
        "grid_partition_target_plus_context_plus_empty",
        1481,
        counts["target_windows"]
        + counts["pre_first_target_observed_windows"]
        + counts["between_target_observed_windows"]
        + counts["tail_after_last_target_observed_windows"]
        + counts["empty_windows"],
        "301 target + 517 pre-first + 11 between + 651 tail + 1 empty",
    )
    chk(checks, "target_position_first_target", 12, counts["target_first_target_windows"])
    chk(checks, "target_position_intermediate_target", 277, counts["target_intermediate_target_windows"])
    chk(checks, "target_position_last_target", 12, counts["target_last_target_windows"])
    chk(checks, "target_position_single_target", 0, counts["target_single_target_windows"])
    chk(checks, "targets_with_pre_first_observed_context", 12, counts["targets_with_pre_first_observed_context"])
    chk(checks, "targets_with_between_observed_context", 7, counts["targets_with_between_observed_context"])
    chk(
        checks,
        "targets_without_preceding_non_target_observed_context",
        282,
        counts["targets_without_preceding_non_target_observed_context"],
    )
    chk(
        checks,
        "target_prior_context_observed_windows_total",
        528,
        counts["target_prior_context_observed_windows_total"],
        "517 pre-first + 11 between",
    )
    chk(checks, "target_windows_with_prior_observed_windows", 301, counts["target_windows_with_prior_observed_windows"])
    chk(checks, "target_min_prior_observed_windows", 8, counts["target_min_prior_observed_windows"])
    chk(
        checks,
        "target_min_prior_context_observed_windows",
        0,
        counts["target_min_prior_context_observed_windows"],
        "some consecutive targets have no non-target observed window between them",
    )
    chk(checks, "targets_with_prior_target_windows", 289, counts["targets_with_prior_target_windows"])
    chk(checks, "target_supervised_flows", 704192, counts["target_supervised_flows"])
    chk(checks, "target_context_flows", 133182, counts["target_context_flows"])
    chk(checks, "target_window_observations", 837374, counts["target_window_observations"])
    chk(
        checks,
        "target_obs_equals_supervised_plus_context_windows",
        301,
        counts["target_obs_equals_supervised_plus_context_windows"],
    )
    chk(
        checks,
        "prepared_n_flows_equals_raw_target_obs_windows",
        301,
        counts["prepared_n_flows_equals_raw_target_obs_windows"],
    )
    chk(checks, "non_target_observations", 983117, counts["non_target_observations"])
    chk(checks, "available_observations", 1820491, counts["available_observations"])
    chk(checks, "raw_rows_total", 2109792, counts["raw_rows_total"])
    chk(checks, "raw_nonblank_timestamp_rows", 1821190, counts["raw_nonblank_timestamp_rows"])
    chk(checks, "avail_outside_grid_rows", 153, counts["avail_outside_grid_rows"])
    chk(checks, "cross_segment_rows", 546, counts["cross_segment_rows"])
    chk(checks, "oof_rows", 704192, counts["oof_rows"])
    chk(checks, "oof_target_windows", 301, counts["oof_target_windows"])
    chk(checks, "oof_unmatched_rows", 0, counts["oof_unmatched_rows"])
    chk(checks, "oof_fold_mismatch_rows", 0, counts["oof_fold_mismatch_rows"])
    chk(checks, "oof_non_target_rows", 0, counts["oof_non_target_rows"])
    chk(checks, "prepared_graphs_loaded", 301, host_stats["prepared_graphs_loaded"])
    chk(checks, "prepared_target_windows", 301, host_stats["prepared_target_windows"])
    chk(
        checks,
        "raw_source_host_set_matches_prepared_source_host_keys",
        301,
        host_stats["raw_source_host_set_matches_prepared_source_host_keys"],
        "301 target windows",
    )
    chk(
        checks,
        "raw_source_host_count_matches_prepared",
        301,
        host_stats["raw_source_host_count_matches_prepared"],
    )
    chk(
        checks,
        "per_flow_source_host_identity_checked",
        837374,
        host_stats["per_flow_source_host_identity_checked"],
        "all target-window observations",
    )
    chk(
        checks,
        "per_flow_source_host_identity_mismatches",
        0,
        host_stats["per_flow_source_host_identity_mismatches"],
        "raw Source IP == prepared host_keys[src_idx]",
    )
    chk(checks, "per_flow_window_key_mismatches", 0, host_stats["per_flow_window_key_mismatches"])
    chk(checks, "target_window_host_rows", 28932, host_stats["target_window_host_rows"])
    chk(checks, "unique_source_hosts_in_target_windows", 6622, host_stats["unique_source_hosts_in_target_windows"])
    chk(
        checks,
        "hosts_with_multiple_local_indices_within_window",
        0,
        host_stats["hosts_with_multiple_local_indices_within_window"],
    )
    chk(
        checks,
        "repeat_host_window_appearances_within_segment",
        16896,
        host_stats["repeat_host_window_appearances_within_segment"],
    )
    chk(
        checks,
        "repeat_appearances_same_local_index",
        401,
        host_stats["repeat_appearances_same_local_index"],
    )
    chk(
        checks,
        "repeat_appearances_changed_local_index",
        16495,
        host_stats["repeat_appearances_changed_local_index"],
    )
    chk_close(
        checks,
        "repeat_appearances_changed_local_index_share",
        16495 / 16896,
        host_stats["repeat_appearances_changed_local_index_share"],
        "local index rejected as a state key",
    )
    chk(checks, "target_first_seen_flows", 16630, counts["target_first_seen_flows"])
    chk(checks, "target_recurrent_flows", 704192 - 16630, counts["target_recurrent_flows"])
    chk(checks, "target_expired_flows", 1510, counts["target_expired_flows"])
    chk(checks, "target_valid_flows", 686052, counts["target_valid_flows"])
    chk(
        checks,
        "target_first_seen_plus_expired_plus_valid",
        704192,
        counts["target_first_seen_flows"] + counts["target_expired_flows"] + counts["target_valid_flows"],
    )
    chk(checks, "audit_118_windows_rows_matching_all_cells", 12, audit_rows_equal, "12 segment rows x 9 numeric cols")
    chk(checks, "audit_118_windows_cell_mismatches", 0, audit_cell_mismatch)
    chk(checks, "audit_118_cold_rows_compared", 10, int(len(cold_cmp)))
    chk(checks, "audit_118_cold_cell_mismatches", 0, cold_cell_mismatch)

    # ---- 120B §二.1 corrected context counts / conservation / original parity --
    chk(
        checks,
        "count_columns_nonnegative_cells",
        0,
        counts["negative_count_cells"],
        "all per-window quantity columns nonnegative; negatives are never clipped",
    )
    chk(checks, "windows_with_any_negative_count", 0, counts["windows_with_any_negative_count"])
    chk(checks, "target_context_first_in_segment_flows", 775, counts["target_context_first_in_segment_flows"])
    chk(
        checks,
        "target_context_recurrent_in_segment_flows",
        132407,
        counts["target_context_recurrent_in_segment_flows"],
    )
    chk(
        checks,
        "target_context_first_plus_recurrent_total",
        133182,
        counts["target_context_first_plus_recurrent_total"],
        "equals target n_context",
    )
    chk(
        checks,
        "target_windows_context_first_plus_recurrent_equals_context",
        301,
        counts["target_windows_context_first_plus_recurrent_equals_context"],
    )
    chk(
        checks,
        "target_windows_context_equals_obs_minus_supervised",
        301,
        counts["target_windows_context_equals_obs_minus_supervised"],
    )
    chk(checks, "non_target_first_in_segment_obs", 51797, counts["non_target_first_in_segment_obs"])
    chk(
        checks,
        "non_target_recurrent_in_segment_obs",
        931320,
        counts["non_target_recurrent_in_segment_obs"],
    )
    chk(
        checks,
        "non_target_first_plus_recurrent_total",
        983117,
        counts["non_target_first_plus_recurrent_total"],
        "equals non-target n_obs",
    )
    chk(
        checks,
        "non_target_windows_obs_equals_first_plus_recurrent",
        1180,
        counts["non_target_windows_obs_equals_first_plus_recurrent"],
        "1,179 observed + 1 empty non-target window",
    )
    chk(
        checks,
        "non_target_windows_graph_context_all_zero",
        1180,
        counts["non_target_windows_graph_context_all_zero"],
        "n_context, n_context_first and n_context_recurrent are 0 on non-target windows",
    )
    chk(checks, "target_windows_non_target_counts_zero", 301, counts["target_windows_non_target_counts_zero"])
    chk(checks, "original_index_negative_rows", 1129, counts["original_index_negative_rows"])
    chk(checks, "original_index_negative_sum", -51797, counts["original_index_negative_sum"])
    chk(checks, "original_index_min_context_recurrent", -1807, counts["original_index_min_context_recurrent"])
    chk(
        checks,
        "original_index_first_row_context_recurrent",
        -1579,
        counts["original_index_first_row_context_recurrent"],
        "first grid row FriDDoS|2017-07-07 15:30:00",
    )
    chk(checks, "changed_rows_vs_original", 1129, counts["changed_rows_vs_original"])
    chk(
        checks,
        "changed_existing_cells_vs_original",
        2258,
        counts["changed_existing_cells_vs_original"],
        "2 corrected context columns x 1,129 non-target rows",
    )
    chk(
        checks,
        "changed_rows_equal_original_negative_rows",
        True,
        changed_equals_original_negative,
        "exactly the original negative rows changed; no extra rows",
    )
    chk(
        checks,
        "target_rows_context_identical_to_original",
        301,
        counts["target_rows_context_identical_to_original"],
    )
    chk(
        checks,
        "target_rows_all_original_columns_identical_to_original",
        301,
        counts["target_rows_all_original_columns_identical_to_original"],
        "all 60 original columns identical on 301 target rows",
    )
    chk(
        checks,
        "non_target_rows_other_columns_identical_to_original",
        1180,
        counts["non_target_rows_other_columns_identical_to_original"],
        "all 57 non-corrected value columns identical on 1,180 non-target rows (window_key index identical)",
    )
    chk(
        checks,
        "audit_120_rows_matching_corrected_fields",
        1481,
        counts["audit_120_rows_matching_corrected_fields"],
        "matches results/audit_120/index_comparison.csv expected corrected values",
    )
    chk(
        checks,
        "audit_120_original_observed_rows_matching",
        1481,
        counts["audit_120_original_observed_rows_matching"],
        "audit observed_* columns reproduce the original index",
    )
    chk(
        checks,
        "index_column_count",
        62,
        int(len(index_out.columns)),
        "original 60 columns preserved in order + non_target_first/non_target_recurrent",
    )
    chk(checks, "index_original_column_order_preserved", True, bool(list(index_out.columns[:60]) == orig_cols))
    chk(
        checks,
        "index_added_columns",
        ["non_target_first", "non_target_recurrent"],
        list(index_out.columns[60:]),
    )

    pass_count = int(sum(c["pass"] for c in checks))
    n_checks = len(checks)

    # ---- inputs / summary -------------------------------------------------------
    fold_cache_files = sorted(glob.glob(str(FOLD_CACHE_DIR / "fold_fold_*_graph_index_*.csv")))
    inputs = {
        "configs/p2/m3_folds.csv": sha256_file(FOLD_CSV),
        "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz": sha256_file(OOF_MANIFEST),
        "results/p2/m3_20261230_1400/prepared/fold_fold_a_prepared.pkl": sha256_file(PREPARED_PKL),
        "results/audit_118/windows.csv": sha256_file(AUDIT_DIR / "windows.csv"),
        "results/audit_118/cold.csv": sha256_file(AUDIT_DIR / "cold.csv"),
    }
    for f in fold_cache_files:
        inputs[str(Path(f).relative_to(ROOT))] = sha256_file(Path(f))
    for sess, fn in SESSION_FILES.items():
        inputs[f"datasets/raw/CICIDS2017/extracted/TrafficLabelling/{fn}"] = sha256_file(RAW_DIR / fn)

    summary = {
        "task": "119 §6.1 + 120B §二.1 full 1,481-window temporal index (G1_no_graph run; 120B revision; no GRU trained)",
        "run_id": RUN_DIR.name,
        "status": "120B-revised index complete; nonnegative context counts; no GRU/model trained; no model performance claim",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_commit": git_commit(),
        "time_assumption": TIME_ASSUMPTION,
        "expiry_windows": EXPIRY_WINDOWS,
        "expiry_rule": "history-expired iff gap > 60 grid windows; gap == 60 is valid/readable; gap == 61 is expired",
        "definitions": {
            "grid": "1,481 frozen one-minute windows from configs/p2/m3_folds.csv",
            "continuous_segment": "maximal run of consecutive grid minutes with the same session and fold; 12 segments; state resets at every segment start",
            "reset_boundaries": "12 segment starts (run_start=1, session_change=4, fold_change=7); reset clears host state, last-seen, gap metadata",
            "available_observation": "label-free raw row with nonblank Timestamp whose start and avail_window are in-grid and in the same continuous segment",
            "target_window": "one of 301 strict-v2 prepared target windows; target flows = 704,192 supervised OOF flows + 133,182 context nodes",
            "source_host_key": "raw Source IP string stripped; validated per flow against prepared host_keys[src_idx]; never a per-window local node index",
            "gap": "current seg_index minus last seg_index of the same source host within the segment, counted in full grid minutes including empty windows",
            "window_role": "target | pre_first_observed | between_observed | tail_observed | empty_pre_first | empty_between | empty_tail",
            "preceding_target_context": "for each target window, observed non-target windows since the previous target (pre_first for first targets; between for later targets)",
            "n_context": "target-graph context nodes only: n_obs - n_supervised on target windows; 0 on non-target windows (non-target windows are not prepared graphs)",
            "n_context_first_in_segment": "graph-context nodes whose source host appears for the first time in the segment; target windows only; 0 on non-target windows",
            "n_context_recurrent_in_segment": "graph-context nodes whose source host already appeared earlier in the same segment; target windows only; 0 on non-target windows",
            "non_target_first": "120B addition: non-target observations whose source host appears for the first time in the segment; 0 on target windows",
            "non_target_recurrent": "120B addition: non-target observations whose source host already appeared earlier in the same segment; 0 on target windows",
            "context_count_conservation": "target: n_obs = n_supervised + n_context and n_context = n_context_first + n_context_recurrent; non-target: n_obs = non_target_first + non_target_recurrent, with all three graph-context counts 0; no value is clipped",
        },
        "index": {
            "path": "results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv",
            "rows": int(len(index_out)),
            "columns": index_cols,
            "sha256": index_hash,
        },
        "counts": counts,
        "target_breakdown": {
            "by_position": {
                "first_target_windows": counts["target_first_target_windows"],
                "intermediate_target_windows": counts["target_intermediate_target_windows"],
                "last_target_windows": counts["target_last_target_windows"],
                "single_target_windows": counts["target_single_target_windows"],
            },
            "by_preceding_non_target_observed_context": {
                "pre_first": counts["targets_with_pre_first_observed_context"],
                "between": counts["targets_with_between_observed_context"],
                "none": counts["targets_without_preceding_non_target_observed_context"],
                "context_windows_total": counts["target_prior_context_observed_windows_total"],
                "pre_first_observed_windows": counts["pre_first_target_observed_windows"],
                "between_observed_windows": counts["between_target_observed_windows"],
            },
            "tail": {
                "last_target_windows_with_tail_after": counts["target_last_target_windows"],
                "tail_after_last_target_observed_windows": counts["tail_after_last_target_observed_windows"],
            },
            "note": (
                "All 301 targets have strictly earlier observed windows in their segment. "
                "The 517 pre-first + 11 between observed non-target windows all precede some target; "
                "the 651 tail observed windows follow the last target of their segment."
            ),
        },
        "target_flows_by_fold_class": {
            "oof_total": int(len(m)),
            "first_seen": int(m["first_seen"].sum()),
            "expired": int(m["expired"].sum()),
            "valid": int(m["valid"].sum()),
        },
        "host_key_validation": host_stats,
        "audit_118_comparison": {
            "windows_rows_matching_all_numeric_cells": audit_rows_equal,
            "windows_cell_mismatches": audit_cell_mismatch,
            "cold_rows_compared": int(len(cold_cmp)),
            "cold_cell_mismatches": cold_cell_mismatch,
        },
        "revision_120b": {
            "issue": (
                "120A §二.1: the original builder set n_context=0 on non-target windows but "
                "computed n_context_first_in_segment from all observations, so "
                "n_context_recurrent_in_segment = 0 - n_context_first was negative in 1,129 "
                "non-target windows (sum -51,797; first row -1,579)."
            ),
            "fix": (
                "Target graph semantics are kept: only target windows compute graph-context "
                "first/recurrent counts. All three graph-context counts are 0 on non-target "
                "windows. Separate non_target_first/non_target_recurrent columns conserve the "
                "non-target observations (51,797 + 931,320 = 983,117). Negative values are not "
                "clipped; all per-window quantity columns are nonnegative and conserve."
            ),
            "corrected_columns": corrected_cols,
            "columns_added": ["non_target_first", "non_target_recurrent"],
            "original_negative_rows": orig_negative_rows,
            "original_negative_sum": orig_negative_sum,
            "original_min_context_recurrent": orig_min_context_recurrent,
            "original_first_row": {
                "window_key": str(orig_first_row.name),
                "n_context_recurrent_in_segment": orig_first_row_negative,
            },
            "corrected_negative_cells": counts["negative_count_cells"],
            "corrected_negative_rows": counts["windows_with_any_negative_count"],
            "non_target_first_total": counts["non_target_first_in_segment_obs"],
            "non_target_recurrent_total": counts["non_target_recurrent_in_segment_obs"],
            "non_target_first_plus_recurrent_total": counts["non_target_first_plus_recurrent_total"],
            "target_context_first_total": counts["target_context_first_in_segment_flows"],
            "target_context_recurrent_total": counts["target_context_recurrent_in_segment_flows"],
            "target_context_first_plus_recurrent_total": counts["target_context_first_plus_recurrent_total"],
            "changed_rows_vs_original": changed_rows,
            "changed_existing_cells_vs_original": changed_existing_cells,
            "changed_rows_equal_original_negative_rows": changed_equals_original_negative,
            "target_rows_context_identical_to_original": target_ctx_identical_rows,
            "target_rows_all_original_columns_identical_to_original": target_all_identical_rows,
            "non_target_rows_other_columns_identical_to_original": non_target_other_identical_rows,
            "target_columns_identical_detail": {
                "rows": int(target_mask.sum()),
                "bad_columns": target_ctx_bad_cols,
            },
            "target_all_columns_detail": {
                "rows": int(target_mask.sum()),
                "columns_compared": int(len(orig_cols)),
                "note": "window_key + 59 value columns = all 60 original columns",
                "bad_columns": target_all_bad_cols,
            },
            "non_target_other_columns_detail": {
                "rows": int(non_target_mask.sum()),
                "columns_compared": int(len(other_orig_cols)),
                "bad_columns": non_target_other_bad_cols,
            },
            "original_index": {
                "path": "results/p2/m4b_nograph_20261231_0930/temporal_index.csv",
                "sha256": sha256_file(ORIGINAL_INDEX_CSV),
                "rows": int(len(original_index)),
                "columns": int(len(original_index.columns)),
            },
            "audit_120_comparison": audit_120_comparison,
        },
        "checks": {"total": n_checks, "passed": pass_count, "failed": n_checks - pass_count},
        "limitations": [
            "No GRU/model was trained; this index and its counts are history-availability evidence only, not GRU benefit.",
            "Time is schedule-supported, minute-start simulated, not packet-verified; no PCAP exists in the repository.",
            "Two folds share sessions, hosts and services; this is a two-fold development set only.",
            "First-seen (2.36%) and history-expired (0.21%) are reported separately; no-usable-state is their sum (~2.58%).",
            "fold_a has zero cold-start attack support; no cold-start attack recall can be inferred from fold_a.",
            "Target windows are the 301 strict-v2 prepared windows; non-target windows are not prepared graphs.",
            "120B: non-target windows carry no graph context; their observations are counted only in non_target_first/non_target_recurrent. Target graph-context counts are unchanged from the original index.",
        ],
        "inputs_sha256": inputs,
    }
    with open(TEMPORAL_DIR / "index_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    with open(TEMPORAL_DIR / "index_checks.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2, default=_json_default)

    elapsed = time.time() - t0
    print(
        f"index rows={len(index_out)} segments={counts['continuous_segments']} "
        f"targets={counts['target_windows']} pre_first={counts['pre_first_target_observed_windows']} "
        f"between={counts['between_target_observed_windows']} tail={counts['tail_after_last_target_observed_windows']} "
        f"empty={counts['empty_windows']} observed={counts['observed_windows']} "
        f"neg_cells={counts['negative_count_cells']} "
        f"non_target_first={counts['non_target_first_in_segment_obs']} "
        f"non_target_recurrent={counts['non_target_recurrent_in_segment_obs']} "
        f"target_ctx_first={counts['target_context_first_in_segment_flows']} "
        f"target_ctx_recurrent={counts['target_context_recurrent_in_segment_flows']} "
        f"changed_rows={changed_rows} "
        f"checks_pass={pass_count}/{n_checks} elapsed_s={elapsed:.1f}"
    )
    print(f"index_sha256={index_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
