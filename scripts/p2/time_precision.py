#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 time-precision audit and within-minute start sensitivity (docs/109 issue 2).

This script answers a narrow, read-only question:

* The five public CICIDS2017 CSVs record timestamps only to the minute
  (``M/D/YYYY H:MM``).  Valid observation timestamps therefore all have
  seconds=0; blank rows have NaT.  No exact seconds can be recovered, and the
  public data cannot tell us whether true start seconds were floored, rounded,
  or dropped.
* The current M2 online availability rule treats the recorded minute as
  ``:00`` and adds Flow Duration.  That is a simulation / earliest-start
  assumption.  We pre-register three within-minute offsets (0s, 30s,
  59.999999s) and measure availability, split-crossing, pending and strict-fit
  sensitivity without changing ``flow_start_window`` (the recorded minute).
* ``minute_end`` is a conditional upper bound only *if* timestamps are
  left-truncated/floored.  It is not a fact and not real second-level
  availability.  Real 15-second latency evidence comes from the VM/P1
  exact-timestamp chain, not from public CICIDS2017.

Outputs go to a fresh ``results/p2/time_precision_<run_id>/``; an existing
directory is refused.  Old M2 diagnostics, datasets and P0/P1 artifacts are
read-only.  No M3/M4 training is performed.

Run from the repository root, e.g.::

    .venv/bin/python -B scripts/p2/time_precision.py --run-id 20261230_1200 \
        --config configs/p2/time_precision.yaml
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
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

# Read-only import of the existing M2 availability helper.  We do NOT edit it.
from scripts.p2 import build_stream as bs  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/time_precision.yaml"

# Pre-registered offsets (microseconds).  Must match configs/p2/time_precision.yaml.
EXPECTED_OFFSETS_US = OrderedDict([
    ("minute_start", 0),
    ("minute_mid", 30_000_000),
    ("minute_end", 59_999_999),
])
EXPECTED_VARIANTS = list(EXPECTED_OFFSETS_US)

# Audit 108 / results/audit_108/verify.py baseline (old scoring rows, minute_start).
AUDIT_BASELINE_TABLE = OrderedDict([
    ("start_train", {"avail_train": 201051, "avail_val": 669, "avail_test": 0, "avail_pending": 0}),
    ("start_val", {"avail_train": 0, "avail_val": 222284, "avail_test": 333, "avail_pending": 0}),
    ("start_test", {"avail_train": 0, "avail_val": 0, "avail_test": 280401, "avail_pending": 0}),
])
AUDIT_BASELINE_ELIGIBLE = OrderedDict([
    ("train", 201051), ("val", 222284), ("test", 280401),
])
AUDIT_BASELINE_TOTAL_SCORED = 704738
AUDIT_BASELINE_WINDOWS = {"train": 135, "val": 43, "test": 106}

# Pre-registered raw scan expectations for the five configured CSVs.
EXPECTED_RAW_SCAN = {
    "nonblank_rows": 1821190,
    "blank_rows": 288602,
    "seconds_format_rows": 0,
    "other_format_rows": 0,
    "nonblank_rows_empty_timestamp": 0,
    "blank_rows_with_timestamp": 0,
    "unique_timestamps": 1481,
}
EXPECTED_CANONICAL_OBSERVATIONS = 1821165
EXPECTED_SCORED_OLD = 704738

ASSUMPTION_STATEMENT = OrderedDict([
    ("raw_timestamp_precision",
     "All valid observation timestamps in the five public CSVs are minute-only "
     "(format M/D/YYYY H:MM); parsed seconds=0 and microseconds=0. Blank rows have NaT."),
    ("seconds_recoverable", False),
    ("rounding_rule",
     "Unknown. The public CSVs cannot confirm whether true start seconds were "
     "floored, rounded, or dropped. No exact seconds can be recovered."),
    ("clock_correction",
     "Existing 12h schedule clock correction (raw hour < 6 -> +12h) is "
     "schedule-supported (results/activity_clock/time_map.csv + split_manifest.csv), "
     "not packet-verified."),
    ("minute_start",
     "Simulation / earliest-start assumption: recorded minute treated as :00, then "
     "Flow Duration added (current M2 compute_availability). Not an observation."),
    ("minute_mid", "Central sensitivity only (offset +30s); not a point estimate."),
    ("minute_end",
     "Conditional upper bound only if raw timestamps are left-truncated/floored "
     "(offset 60s - 1us); not a fact. Would not be a bound under rounding or "
     "arbitrary second-dropping."),
    ("public_data_claim",
     "Public data cannot establish real second-level availability and must not be "
     "used to claim it. This sensitivity is a simulation, not a measurement of "
     "true flow completion seconds."),
    ("true_latency_evidence",
     "Real 15-second latency must come from the VM/P1 exact-timestamp chain: "
     "P1-2 30m run 15s publish interval P95 15.114s, window-end->write P95 "
     "1,517.91ms (docs/104); M0 v2 20m 15s publish interval P95 15.122s, "
     "window-end->write P95 1,490.76ms, 80/80 windows (docs/108, "
     "results/p2/m0_p1_v2_20m_20261230_0950/report.md); P1-4 VM paired 15s/60s "
     "experiment first correct alert window-end 15s after event start for 15s "
     "windows vs 60s for 60s windows (docs/104 §4). These are exact-timestamp "
     "VM/P1 measurements, not derived from public CICIDS2017."),
])


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n",
                    encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# config / assumption validation (pre-registered)
# ---------------------------------------------------------------------------
def offset_microseconds(cfg: dict, variant: str) -> int:
    """Return the pre-registered integer-microsecond offset for a variant."""
    ta = cfg.get("time_assumptions", {})
    if variant not in ta:
        raise KeyError(f"unknown time assumption: {variant}")
    if "offset_us" not in ta[variant]:
        raise ValueError(f"time assumption {variant} missing offset_us")
    return int(ta[variant]["offset_us"])


def validate_config(cfg: dict) -> None:
    """Validate that the config pre-registers exactly the expected offsets/rules."""
    ta = cfg.get("time_assumptions", {})
    for name, expected_us in EXPECTED_OFFSETS_US.items():
        if name not in ta:
            raise ValueError(f"missing pre-registered time assumption: {name}")
        got = int(ta[name].get("offset_us", -1))
        if got != expected_us:
            raise ValueError(f"pre-registered offset for {name} is {got} us, expected {expected_us} us")
        if not (0 <= got < 60_000_000):
            raise ValueError(f"offset for {name} must be in [0, 60s): {got} us")
        if ta[name].get("is_observation") is not False:
            raise ValueError(f"{name} must be marked is_observation=false")
        if ta[name].get("simulation") is not True:
            raise ValueError(f"{name} must be marked simulation=true")
    if int(ta["minute_start"]["offset_seconds"]) != 0:
        raise ValueError("minute_start must be offset 0s")
    if float(ta["minute_mid"]["offset_seconds"]) != 30.0:
        raise ValueError("minute_mid must be offset 30s")
    if float(ta["minute_end"]["offset_seconds"]) != 59.999999:
        raise ValueError("minute_end must be 59.999999s (60s - 1us)")
    if ta["minute_mid"].get("conditional") is not False:
        raise ValueError("minute_mid must be marked conditional=false")
    if ta["minute_end"].get("conditional") is not True:
        raise ValueError("minute_end must be marked conditional=true")
    if ta["minute_start"].get("conditional") is not False:
        raise ValueError("minute_start must be marked conditional=false")
    rule = cfg.get("availability_rule", {})
    if "flow_start_window stays the recorded minute" not in str(rule.get("start_window", "")):
        raise ValueError("availability_rule.start_window must state that start window stays recorded minute")
    if "inclusive" not in str(rule.get("cutoff", "")):
        raise ValueError("availability_rule.cutoff must state inclusive cutoff")
    if cfg.get("raw_timestamp", {}).get("can_recover_exact_seconds") is not False:
        raise ValueError("raw_timestamp.can_recover_exact_seconds must be false")
    if cfg.get("raw_timestamp", {}).get("expected_seconds_nonzero") != 0:
        raise ValueError("raw_timestamp.expected_seconds_nonzero must be 0")
    if cfg.get("strict_comparison", {}).get("reference") != "minute_start":
        raise ValueError("strict_comparison.reference must be minute_start")
    if list(cfg.get("strict_comparison", {}).get("compare", [])) != ["minute_mid", "minute_end"]:
        raise ValueError("strict_comparison.compare must be [minute_mid, minute_end]")


def assumption_statement(cfg: Optional[dict] = None) -> Dict[str, Any]:
    """Return the explicit assumption/limitation statement recorded in outputs."""
    out = dict(ASSUMPTION_STATEMENT)
    out["variants"] = {}
    if cfg is not None:
        for name in EXPECTED_VARIANTS:
            ta = cfg["time_assumptions"][name]
            out["variants"][name] = {
                "offset_seconds": ta["offset_seconds"],
                "offset_us": int(ta["offset_us"]),
                "role": ta.get("role"),
                "is_observation": bool(ta.get("is_observation")),
                "simulation": bool(ta.get("simulation")),
                "conditional": bool(ta.get("conditional")),
                "claim_limit": ta.get("claim_limit"),
            }
    out["limitations"] = [
        "Public CICIDS2017 CSVs record minute-only timestamps; exact seconds cannot be recovered. "
        "We cannot confirm whether seconds were floored, rounded, or dropped.",
        "minute_start (offset 0) is the current simulation/earliest-start assumption, not a measured start.",
        "minute_end is a conditional upper bound only under a floor/left-truncation model; it is not a fact.",
        "Public data cannot establish real second-level availability and must not be used to claim it.",
        "The 12h clock correction is schedule-supported, not packet-verified.",
        "Real 15-second online latency evidence must come from the VM/P1 exact-timestamp chain "
        "(docs/104, docs/108, M0/P1 results), not from public CICIDS2017.",
    ]
    return out


# ---------------------------------------------------------------------------
# raw timestamp precision scan
# ---------------------------------------------------------------------------
_MINUTE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}$")
_SECONDS_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}:\d{2}(\.\d+)?$")


def scan_raw_timestamp_precision(cfg: dict) -> Dict[str, Any]:
    """Stream the five raw CSVs and audit the Timestamp column precision.

    The public CSVs have a fixed 85-column layout without embedded commas; we
    still locate the Timestamp column from the header rather than hard-coding
    an index.  Every non-blank data row is an observation row (the raw scanner
    counts 1,821,190; the label-free layer keeps all of them and flags 25 exact
    duplicates as context-only).

    Returns per-file counts, raw unique timestamp strings, parsed seconds/
    microseconds checks and the corrected minute span.  Blank rows (all-blank
    comma lines) have an empty Timestamp field, i.e. NaT after parsing.
    """
    raw_dir = ROOT / cfg["inputs"]["raw_dir"]
    sessions = list(cfg["inputs"]["sessions"])
    clock_cfg = bs.load_config(ROOT / cfg["inputs"]["features_config"])
    files: Dict[str, Any] = {}
    all_unique: set[str] = set()
    agg = {
        "files_scanned": 0, "total_data_rows": 0, "blank_rows": 0,
        "blank_rows_with_timestamp": 0, "nonblank_rows": 0,
        "nonblank_rows_empty_timestamp": 0, "minute_format_rows": 0,
        "seconds_format_rows": 0, "other_format_rows": 0,
    }
    for fn in sessions:
        path = raw_dir / fn
        if not path.exists():
            raise FileNotFoundError(path)
        stats = {
            "file": fn, "total_data_rows": 0, "blank_rows": 0,
            "blank_rows_with_timestamp": 0, "nonblank_rows": 0,
            "nonblank_rows_empty_timestamp": 0, "minute_format_rows": 0,
            "seconds_format_rows": 0, "other_format_rows": 0,
            "unique_timestamps": 0, "examples": [],
        }
        uniq: set[str] = set()
        with open(path, "rb") as f:
            header = f.readline()
            cols = [c.strip().decode("latin-1") for c in header.split(b",")]
            if "Timestamp" not in cols:
                raise ValueError(f"Timestamp column not found in {fn}: {cols[:10]}")
            ts_idx = cols.index("Timestamp")
            for line in f:
                stats["total_data_rows"] += 1
                stripped = line.strip(b",\r\n \t")
                if stripped == b"":
                    stats["blank_rows"] += 1
                    parts = line.split(b",")
                    if len(parts) > ts_idx and parts[ts_idx].strip() != b"":
                        stats["blank_rows_with_timestamp"] += 1
                    continue
                stats["nonblank_rows"] += 1
                parts = line.split(b",")
                ts = parts[ts_idx].strip().decode("latin-1") if len(parts) > ts_idx else ""
                if ts == "":
                    stats["nonblank_rows_empty_timestamp"] += 1
                    continue
                if _MINUTE_RE.match(ts):
                    stats["minute_format_rows"] += 1
                    uniq.add(ts)
                elif _SECONDS_RE.match(ts):
                    stats["seconds_format_rows"] += 1
                    uniq.add(ts)
                    if len(stats["examples"]) < 5:
                        stats["examples"].append(ts)
                else:
                    stats["other_format_rows"] += 1
                    uniq.add(ts)
                    if len(stats["examples"]) < 5:
                        stats["examples"].append(ts)
        stats["unique_timestamps"] = len(uniq)
        # Parse only the unique timestamp strings (cheap, complete coverage).
        raw_unique = pd.Series(sorted(uniq))
        parsed = pd.to_datetime(raw_unique, format="mixed", dayfirst=True)
        stats["parsed_seconds_nonzero"] = int((parsed.dt.second != 0).sum())
        stats["parsed_microseconds_nonzero"] = int((parsed.dt.microsecond != 0).sum())
        stats["parsed_nan"] = int(parsed.isna().sum())
        stats["unique_min"] = str(parsed.min()) if len(parsed) else None
        stats["unique_max"] = str(parsed.max()) if len(parsed) else None
        # Corrected span (schedule clock), using the canonical helper read-only.
        corrected, offset_h = bs.correct_raw_time(parsed, clock_cfg)
        stats["corrected_min"] = str(corrected.min()) if len(corrected) else None
        stats["corrected_max"] = str(corrected.max()) if len(corrected) else None
        stats["corrected_seconds_nonzero"] = int((corrected.dt.second != 0).sum())
        stats["corrected_microseconds_nonzero"] = int((corrected.dt.microsecond != 0).sum())
        stats["corrected_minute_aligned"] = bool(
            (corrected.dt.floor("min") == corrected).all()) if len(corrected) else True
        stats["offset_hours_values"] = sorted({int(x) for x in offset_h.tolist()})
        if len(stats["examples"]) == 0 and len(parsed):
            stats["examples"] = [str(raw_unique.iloc[0])]
        files[fn] = stats
        all_unique |= uniq
        agg["files_scanned"] += 1
        for k in ("total_data_rows", "blank_rows", "blank_rows_with_timestamp", "nonblank_rows",
                  "nonblank_rows_empty_timestamp", "minute_format_rows",
                  "seconds_format_rows", "other_format_rows"):
            agg[k] += stats[k]

    # Blank row parsing: empty timestamp -> NaT.
    blank_nat = bool(pd.isna(pd.to_datetime(pd.Series([""]), format="mixed")).all())
    # Dense normalized corrected minute grid coverage from raw unique timestamps.
    all_parsed = pd.to_datetime(pd.Series(sorted(all_unique)), format="mixed", dayfirst=True)
    agg.update({
        "unique_timestamps": len(all_unique),
        "parsed_seconds_nonzero": int((all_parsed.dt.second != 0).sum()),
        "parsed_microseconds_nonzero": int((all_parsed.dt.microsecond != 0).sum()),
        "unique_min": str(all_parsed.min()) if len(all_parsed) else None,
        "unique_max": str(all_parsed.max()) if len(all_parsed) else None,
        "all_unique_timestamps_match_minute_pattern": bool(
            all(_MINUTE_RE.match(s) for s in all_unique)),
        "blank_timestamp_parses_to_nat": blank_nat,
        "exact_seconds_recoverable": False,
        "rounding_rule": "unknown (public CSVs cannot confirm floored, rounded, or dropped seconds)",
    })
    agg["any_seconds_or_subsecond_field_in_raw"] = bool(
        any(not _MINUTE_RE.match(s) for s in all_unique))
    checks = {}
    for k, exp in EXPECTED_RAW_SCAN.items():
        checks[k] = {"expected": exp, "observed": int(agg[k]), "ok": int(agg[k]) == int(exp)}
    checks["parsed_seconds_nonzero_zero"] = {
        "expected": 0, "observed": agg["parsed_seconds_nonzero"],
        "ok": agg["parsed_seconds_nonzero"] == 0,
    }
    checks["parsed_microseconds_nonzero_zero"] = {
        "expected": 0, "observed": agg["parsed_microseconds_nonzero"],
        "ok": agg["parsed_microseconds_nonzero"] == 0,
    }
    checks["blank_timestamp_parses_to_nat"] = {
        "expected": True, "observed": blank_nat, "ok": blank_nat is True,
    }
    checks["all_unique_match_minute_pattern"] = {
        "expected": True, "observed": agg["all_unique_timestamps_match_minute_pattern"],
        "ok": agg["all_unique_timestamps_match_minute_pattern"] is True,
    }
    checks["all_ok"] = bool(all(v["ok"] for v in checks.values() if isinstance(v, dict)))
    return {
        "scope": "five configured raw CICIDS2017 CSV files; all non-blank physical data rows",
        "raw_dir": str(Path(cfg["inputs"]["raw_dir"])),
        "files": files,
        "aggregate": agg,
        "pre_registered_expectations": EXPECTED_RAW_SCAN,
        "checks": checks,
        "conclusion": (
            "Every non-blank observation timestamp in the five CSVs is minute-only "
            "(M/D/YYYY H:MM); parsed seconds=0 and microseconds=0 for all 1,821,190 rows. "
            "288,602 all-blank rows occur only in ThuAM and have empty Timestamp (NaT). "
            "No seconds/sub-seconds field exists, so exact seconds cannot be recovered; "
            "we cannot confirm whether true start seconds were floored, rounded, or dropped."
        ),
        "interpretation": (
            "seconds=0 is a formatting/precision limitation, not evidence that flows "
            "actually started at second 00. Public data cannot establish real second-level availability."
        ),
    }


# ---------------------------------------------------------------------------
# observation loading and availability sensitivity
# ---------------------------------------------------------------------------
def load_observations(cfg: dict) -> Dict[str, Any]:
    """Load the label-free raw observation layer (scripts/p2/raw_observations.py)."""
    module_path = ROOT / cfg["inputs"].get("raw_observations_module", "scripts/p2/raw_observations.py")
    if not module_path.exists():
        raise RuntimeError(
            f"raw observation layer not found: {module_path.relative_to(ROOT)}; "
            "wait for p2-raw-labels to land scripts/p2/raw_observations.py"
        )
    from scripts.p2.raw_observations import load_raw_observations  # read-only import
    features_cfg = bs.load_config(ROOT / cfg["inputs"]["features_config"])
    raw = load_raw_observations(features_cfg)
    if "observations" not in raw:
        raise ValueError("raw_observations.load_raw_observations did not return 'observations'")
    return raw


def prepare_observation_frame(obs: pd.DataFrame) -> pd.DataFrame:
    """Select only timing/metadata columns needed for label-free sensitivity.

    Deliberately does NOT read any label column: labels cannot affect
    availability, and this helper is label-free by construction.
    """
    required = ["session", "record", "flow_start", "duration_us", "canonical"]
    missing = [c for c in required if c not in obs.columns]
    if missing:
        raise ValueError(f"observations missing columns: {missing}")
    df = pd.DataFrame({
        "row_id": (obs["row_id"].astype("int64").to_numpy()
                   if "row_id" in obs.columns else np.arange(len(obs), dtype=np.int64)),
        "session": obs["session"].astype(str).to_numpy(),
        "record": obs["record"].astype("int64").to_numpy(),
        "flow_start": pd.to_datetime(obs["flow_start"]).astype("datetime64[ns]").to_numpy(),
        "duration_us": pd.to_numeric(obs["duration_us"], errors="coerce").to_numpy(dtype="float64"),
        "canonical": obs["canonical"].astype(bool).to_numpy(),
    })
    if "obs_valid" in obs.columns:
        df["obs_valid"] = obs["obs_valid"].astype(bool).to_numpy()
    else:
        df["obs_valid"] = True
    if "context_only" in obs.columns:
        df["context_only"] = obs["context_only"].astype(bool).to_numpy()
    else:
        df["context_only"] = ~df["canonical"]
    if "scorable" in obs.columns:
        df["scorable"] = obs["scorable"].astype(bool).to_numpy()
    df["flow_start_window"] = pd.to_datetime(df["flow_start"]).dt.floor("min")
    if "flow_start_window" in obs.columns:
        given = pd.to_datetime(obs["flow_start_window"]).astype("datetime64[ns]").to_numpy()
        mismatch = int((given != df["flow_start_window"].to_numpy()).sum())
        df.attrs["flow_start_window_mismatch_with_source"] = mismatch
    else:
        df.attrs["flow_start_window_mismatch_with_source"] = 0
    return df


def build_epoch_info(epochs: pd.DataFrame) -> Dict[str, Any]:
    """Build grid/split lookup metadata from a (session, window_start, split_epoch, scored) table."""
    epochs = epochs.copy()
    epochs["window_start"] = pd.to_datetime(epochs["window_start"])
    need = ["session", "window_start", "split_epoch", "scored"]
    missing = [c for c in need if c not in epochs.columns]
    if missing:
        raise ValueError(f"split epochs missing columns: {missing}")
    epochs["session"] = epochs["session"].astype(str)
    epochs["split_epoch"] = epochs["split_epoch"].astype(str)
    epochs["scored"] = epochs["scored"].astype(bool)
    if epochs.duplicated(["session", "window_start"]).any():
        raise ValueError("duplicate (session, window_start) in split epochs")
    session_max = epochs.groupby("session")["window_start"].max().to_dict()
    split_counts = epochs["split_epoch"].value_counts().to_dict()
    scored_windows = set(zip(epochs.loc[epochs["scored"], "session"],
                             epochs.loc[epochs["scored"], "window_start"]))
    return {
        "epochs": epochs[["session", "window_start", "split_epoch", "scored"]].reset_index(drop=True),
        "session_max": {str(k): pd.Timestamp(v) for k, v in session_max.items()},
        "scored_windows": scored_windows,
        "n_windows": int(len(epochs)),
        "n_scored_windows": int(epochs["scored"].sum()),
        "split_counts": {str(k): int(v) for k, v in split_counts.items()},
        "session_max_str": {str(k): str(v) for k, v in session_max.items()},
    }


def load_epochs(cfg: dict) -> Dict[str, Any]:
    """Load the frozen M2 split epochs (1,481 windows) as the grid/split reference."""
    path = ROOT / cfg["inputs"]["m2_split_epochs"]
    epochs = pd.read_csv(path, parse_dates=["window_start"])
    info = build_epoch_info(epochs)
    if info["n_windows"] != 1481 or info["n_scored_windows"] != 284:
        raise ValueError(f"unexpected grid: windows={info['n_windows']} scored={info['n_scored_windows']}")
    return info


def _lookup_epoch(epoch_info: Dict[str, Any], session: np.ndarray,
                  window: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map (session, window_start) -> (split_epoch, scored, matched) in input order."""
    left = pd.DataFrame({
        "_idx": np.arange(len(session), dtype=np.int64),
        "session": np.asarray(session, dtype=object),
        "window_start": pd.to_datetime(pd.Series(window)).astype("datetime64[ns]").to_numpy(),
    })
    right = epoch_info["epochs"]
    merged = left.merge(right, on=["session", "window_start"], how="left", sort=False)
    if len(merged) != len(left):
        raise ValueError(f"epoch lookup expanded rows: {len(left)} -> {len(merged)}")
    merged = merged.sort_values("_idx", kind="stable")
    split = merged["split_epoch"].to_numpy(dtype=object)
    matched = pd.notna(merged["split_epoch"]).to_numpy()
    scored = merged["scored"].fillna(False).to_numpy(dtype=bool)
    split = np.where(matched, split, "").astype(object)
    return split, scored, matched


def compute_availability_with_offset(flow_start: pd.Series, duration_us: pd.Series,
                                     offset_us: int = 0) -> pd.DataFrame:
    """Compute flow_end/availability for a within-minute start offset.

    Uses the exact cutoff logic of build_stream.compute_availability by adding
    the pre-registered offset to the corrected recorded start before adding
    max(Flow Duration, 0).  The returned ``flow_start_window`` is always the
    recorded minute (offset never moves the start window/split).
    """
    offset_us = int(offset_us)
    if not (0 <= offset_us < 60_000_000):
        raise ValueError(f"offset_us must be in [0, 60s): {offset_us}")
    start = pd.to_datetime(pd.Series(flow_start) if not isinstance(flow_start, pd.Series)
                           else flow_start).astype("datetime64[ns]")
    dur = pd.to_numeric(pd.Series(duration_us, index=start.index) if not isinstance(duration_us, pd.Series)
                        else duration_us, errors="coerce").reindex(start.index)
    dur_clipped = dur.clip(lower=0).fillna(0.0).astype("float64")
    recorded_start_window = start.dt.floor("min")
    shifted_start = start + pd.Timedelta(microseconds=offset_us)
    shifted_start_window = shifted_start.dt.floor("min")
    if not (shifted_start_window == recorded_start_window).all():
        raise ValueError("offset moved the recorded start window; offsets must be < 60s")
    flow_end, avail, valid = bs.compute_availability(shifted_start, dur_clipped)
    out = pd.DataFrame({
        "flow_start_window": recorded_start_window.to_numpy(),
        "flow_end": flow_end.to_numpy(),
        "avail_window": avail.to_numpy(),
        "valid_duration": valid.to_numpy(),
    }, index=start.index)
    if (out["avail_window"] < out["flow_start_window"]).any():
        raise ValueError("availability window before recorded start window")
    return out


def cutoff_inclusive(flow_end: Any, window_start: Any) -> bool:
    """True iff a flow ending at flow_end is visible at the window's cutoff."""
    return pd.Timestamp(flow_end) <= pd.Timestamp(window_start) + pd.Timedelta(minutes=1)


def compute_variant_frame(base: pd.DataFrame, epoch_info: Dict[str, Any],
                          offset_us: int) -> pd.DataFrame:
    """Attach availability, split-crossing, pending and strict-eligibility flags."""
    av = compute_availability_with_offset(base["flow_start"], base["duration_us"], offset_us)
    out = base.copy()
    out["flow_start_window"] = av["flow_start_window"].to_numpy()
    out["flow_end"] = av["flow_end"].to_numpy()
    out["avail_window"] = av["avail_window"].to_numpy()
    out["valid_duration"] = av["valid_duration"].to_numpy()
    start_split, start_scored, start_matched = _lookup_epoch(
        epoch_info, out["session"].to_numpy(), out["flow_start_window"].to_numpy())
    avail_split, _, avail_matched = _lookup_epoch(
        epoch_info, out["session"].to_numpy(), out["avail_window"].to_numpy())
    session_max = pd.Series(out["session"]).map(epoch_info["session_max"]).to_numpy()
    pending = out["avail_window"].to_numpy() > session_max
    if ((~pending) & ~avail_matched).any():
        raise ValueError("availability window inside session max but not in grid")
    out["start_split"] = start_split
    out["avail_split"] = np.where(avail_matched, avail_split, "")
    out["avail_in_grid"] = avail_matched
    out["pending_online"] = pending
    out["cross_split_online"] = (
        avail_matched & start_matched & (start_split != avail_split))
    out["strict_eligible"] = (
        start_matched & avail_matched & (~pending) & (start_split == avail_split))
    out["scored_old"] = start_scored
    return out


def _group_counts(sub: pd.DataFrame) -> Dict[str, Any]:
    n = int(len(sub))
    if n == 0:
        return {
            "n_flows": 0, "n_shifted": 0, "pct_shifted": 0.0,
            "shift_0": 0, "shift_1": 0, "shift_2plus": 0, "shift_negative": 0,
            "pending_online": 0, "cross_split_online": 0,
            "strict_eligible": 0, "strict_eligible_pct": 0.0,
            "avail_train": 0, "avail_val": 0, "avail_test": 0,
            "avail_pending": 0, "avail_unmapped": 0,
        }
    shift = sub["shift_minutes"].to_numpy(dtype=np.int64)
    n_shifted = int((shift > 0).sum())
    avail = sub["avail_split"].to_numpy(dtype=object)
    pending = sub["pending_online"].to_numpy(dtype=bool)
    cross = sub["cross_split_online"].to_numpy(dtype=bool)
    eligible = sub["strict_eligible"].to_numpy(dtype=bool)
    a_train = int((avail == "train").sum())
    a_val = int((avail == "val").sum())
    a_test = int((avail == "test").sum())
    a_pending = int(pending.sum())
    unmapped = n - (a_train + a_val + a_test + a_pending)
    return {
        "n_flows": n,
        "n_shifted": n_shifted,
        "pct_shifted": round(100.0 * n_shifted / n, 6),
        "shift_0": int((shift == 0).sum()),
        "shift_1": int((shift == 1).sum()),
        "shift_2plus": int((shift >= 2).sum()),
        "shift_negative": int((shift < 0).sum()),
        "pending_online": int(pending.sum()),
        "cross_split_online": int(cross.sum()),
        "strict_eligible": int(eligible.sum()),
        "strict_eligible_pct": round(100.0 * int(eligible.sum()) / n, 6),
        "avail_train": a_train,
        "avail_val": a_val,
        "avail_test": a_test,
        "avail_pending": a_pending,
        "avail_unmapped": int(unmapped),
    }


def _crosstab(frame: pd.DataFrame, universe_mask: np.ndarray) -> Dict[str, Dict[str, int]]:
    sub = frame[universe_mask]
    out: Dict[str, Dict[str, int]] = OrderedDict()
    for sp in ("train", "val", "test"):
        g = sub[sub["start_split"] == sp]
        out[f"start_{sp}"] = {
            "avail_train": int((g["avail_split"] == "train").sum()),
            "avail_val": int((g["avail_split"] == "val").sum()),
            "avail_test": int((g["avail_split"] == "test").sum()),
            "avail_pending": int(g["pending_online"].sum()),
            "total": int(len(g)),
        }
    total = {
        "avail_train": int((sub["avail_split"] == "train").sum()),
        "avail_val": int((sub["avail_split"] == "val").sum()),
        "avail_test": int((sub["avail_split"] == "test").sum()),
        "avail_pending": int(sub["pending_online"].sum()),
        "total": int(len(sub)),
    }
    out["total"] = total
    return out


def _duration_brackets(frame: pd.DataFrame, universe_mask: np.ndarray,
                       bounds: Sequence[Sequence[Optional[float]]]) -> List[Dict[str, Any]]:
    sub = frame[universe_mask]
    dur = pd.to_numeric(sub["duration_us"], errors="coerce").clip(lower=0).fillna(0.0).to_numpy() / 1e6
    shift = sub["shift_minutes"].to_numpy(dtype=np.int64)
    rows = []
    for lo, hi in bounds:
        lo = 0.0 if lo is None else float(lo)
        if hi is None:
            m = dur >= lo
            label = f">={lo:g}s"
        else:
            m = (dur >= lo) & (dur < float(hi))
            label = f"[{lo:g},{float(hi):g})s"
        n = int(m.sum())
        ns = int((m & (shift > 0)).sum())
        rows.append({"bracket": label, "n_flows": n, "n_shifted": ns,
                     "pct_shifted": round(100.0 * ns / n, 6) if n else 0.0})
    return rows


def _summarize_frame(frame: pd.DataFrame, universe_masks: Dict[str, np.ndarray],
                     session_order: Sequence[str], duration_bounds: Sequence[Sequence[Optional[float]]],
                     extra_mask_name: Optional[str] = None) -> Dict[str, Any]:
    """Summaries by group for each universe."""
    result: Dict[str, Any] = {}
    for universe, mask in universe_masks.items():
        groups: Dict[str, Any] = OrderedDict()
        groups["all"] = _group_counts(frame[mask])
        for sp in ("train", "val", "test"):
            groups[sp] = _group_counts(frame[mask & (frame["start_split"].to_numpy() == sp)])
        for sess in session_order:
            groups[sess] = _group_counts(frame[mask & (frame["session"].to_numpy() == sess)])
        result[universe] = {
            "groups": groups,
            "crosstab_start_to_avail": _crosstab(frame, mask),
            "duration_brackets": _duration_brackets(frame, mask, duration_bounds),
        }
    return result


def compute_availability_sensitivity(base: pd.DataFrame, epoch_info: Dict[str, Any],
                                     cfg: dict) -> Tuple[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]]:
    """Compute all pre-registered availability variants and their statistics.

    ``base`` is the valid prepared observation frame (canonical + context-only
    nonblank records).  Returns (report_without_strict, frames_by_variant,
    csv_rows).  Labels are never read.
    """
    offsets = {name: int(cfg["time_assumptions"][name]["offset_us"]) for name in EXPECTED_VARIANTS}
    frames: Dict[str, pd.DataFrame] = {}
    for name in EXPECTED_VARIANTS:
        frames[name] = compute_variant_frame(base, epoch_info, offsets[name])

    # Shift relative to minute_start; align by row order (same base frame).
    baseline_avail = frames["minute_start"]["avail_window"].to_numpy()
    baseline_ns = pd.to_datetime(pd.Series(baseline_avail)).astype("datetime64[ns]").astype("int64").to_numpy()
    for name in EXPECTED_VARIANTS:
        avail_ns = pd.to_datetime(frames[name]["avail_window"]).astype("datetime64[ns]").astype("int64").to_numpy()
        delta = avail_ns - baseline_ns
        if (delta % 60_000_000_000 != 0).any():
            raise ValueError("availability windows are not minute-aligned")
        frames[name]["shift_minutes"] = (delta // 60_000_000_000).astype("int64")
        if (frames[name]["shift_minutes"] < 0).any():
            raise ValueError("offset sensitivity moved availability earlier than minute_start")

    canonical = frames["minute_start"]["canonical"].to_numpy(dtype=bool)
    valid = frames["minute_start"]["obs_valid"].to_numpy(dtype=bool)
    scored_old_canonical = canonical & valid & frames["minute_start"]["scored_old"].to_numpy(dtype=bool)
    mask_all_nonblank = valid
    mask_canonical = canonical & valid
    mask_scored = scored_old_canonical
    universe_masks = OrderedDict([
        ("all_nonblank_records", mask_all_nonblank),
        ("canonical_observations", mask_canonical),
        ("scored_old", mask_scored),
    ])
    session_order = ["Tue", "Wed", "ThuAM", "FriPortScan", "FriDDoS"]
    duration_bounds = cfg.get("sensitivity_reporting", {}).get("duration_brackets_seconds", [
        [0, 0.000001], [0.000001, 30], [30, 60], [60, 90], [90, 120.000001], [120.000001, None]])
    variants_out: Dict[str, Any] = OrderedDict()
    csv_rows: List[Dict[str, Any]] = []
    for name in EXPECTED_VARIANTS:
        frame = frames[name]
        summary = _summarize_frame(frame, universe_masks, session_order, duration_bounds)
        ta = cfg["time_assumptions"][name]
        entry: Dict[str, Any] = {
            "variant": name,
            "offset_seconds": ta["offset_seconds"],
            "offset_us": offsets[name],
            "role": ta.get("role"),
            "is_observation": bool(ta.get("is_observation")),
            "simulation": bool(ta.get("simulation")),
            "conditional": bool(ta.get("conditional")),
            "rationale": ta.get("rationale"),
            "claim_limit": ta.get("claim_limit"),
            "universes": summary,
        }
        # Audit baseline comparison (scored_old, start split -> availability split).
        scored_ct = summary["scored_old"]["crosstab_start_to_avail"]
        observed_table = OrderedDict()
        for sp in ("train", "val", "test"):
            observed_table[f"start_{sp}"] = {
                k: int(scored_ct[f"start_{sp}"][k])
                for k in ("avail_train", "avail_val", "avail_test", "avail_pending")
            }
        matched = all(
            int(observed_table[k][a]) == int(v[a])
            for k, v in AUDIT_BASELINE_TABLE.items()
            for a in ("avail_train", "avail_val", "avail_test", "avail_pending")
        )
        eligible = {sp: int(summary["scored_old"]["groups"][sp]["strict_eligible"])
                    for sp in ("train", "val", "test")}
        eligible_delta = {sp: eligible[sp] - AUDIT_BASELINE_ELIGIBLE[sp] for sp in ("train", "val", "test")}
        entry["audit_baseline_comparison"] = {
            "baseline_table_minute_start_scored_old": AUDIT_BASELINE_TABLE,
            "observed_start_to_avail_scored_old": observed_table,
            "table_matches_baseline": bool(matched),
            "baseline_strict_eligible": AUDIT_BASELINE_ELIGIBLE,
            "observed_strict_eligible": eligible,
            "strict_eligible_delta": eligible_delta,
            "baseline_total_scored": AUDIT_BASELINE_TOTAL_SCORED,
            "observed_total_scored": int(summary["scored_old"]["groups"]["all"]["n_flows"]),
            "note": ("The audit baseline is defined for minute_start old scoring; other variants "
                     "are compared cell-by-cell and by strict-eligible counts."),
        }
        # Session rows for CSV.
        variants_out[name] = entry
        for universe, mask in universe_masks.items():
            for group in ["all", "train", "val", "test"] + session_order:
                g = summary[universe]["groups"][group]
                row = {
                    "variant": name,
                    "offset_seconds": ta["offset_seconds"],
                    "offset_us": offsets[name],
                    "universe": universe,
                    "group": group,
                }
                row.update(g)
                csv_rows.append(row)

    report = {
        "assumptions": assumption_statement(cfg),
        "availability_rule": cfg["availability_rule"],
        "universes": {
            "all_nonblank_records": {
                "definition": "all non-blank raw observation rows (valid timing); includes 25 context-only exact duplicates",
                "n": int(mask_all_nonblank.sum()),
                "raw_nonblank_rows": int(len(base)),
                "invalid_timing_rows_excluded": int((~valid).sum()),
            },
            "canonical_observations": {
                "definition": "label-free canonical observations (exact duplicates flagged context_only/scorable=False)",
                "n": int(mask_canonical.sum()),
                "context_only_rows": int((~canonical & valid).sum()),
            },
            "scored_old": {
                "definition": "canonical observations starting in the 284 frozen scored windows (matches old M2 scoring rows)",
                "n": int(mask_scored.sum()),
                "scored_windows": int(epoch_info["n_scored_windows"]),
                "note": "baseline comparison universe for audit 108",
            },
            "strict_eligible": "not pending_at_session_end and not cross_split_online; for scored_old flows the old-scoring strict view",
        },
        "grid": {
            "n_windows": int(epoch_info["n_windows"]),
            "n_scored_windows": int(epoch_info["n_scored_windows"]),
            "split_window_counts": epoch_info["split_counts"],
            "session_max": epoch_info["session_max_str"],
            "source": cfg["inputs"]["m2_split_epochs"],
        },
        "variants": variants_out,
        "shift_definition": "availability_window(variant) - availability_window(minute_start), in whole minutes",
        "same_flow_keys": "all variants use the same canonical/prepared observation rows and order",
        "labels_used": [],
        "note": ("Availability sensitivity is a public-data simulation. minute_start is the "
                 "current/earliest-start assumption; minute_end is conditional on a floor/"
                 "left-truncation model only; none is real second-level availability."),
    }
    return report, frames, csv_rows


def availability_csv_columns() -> List[str]:
    return [
        "variant", "offset_seconds", "offset_us", "universe", "group",
        "n_flows", "n_shifted", "pct_shifted", "shift_0", "shift_1", "shift_2plus",
        "shift_negative", "pending_online", "cross_split_online",
        "strict_eligible", "strict_eligible_pct",
        "avail_train", "avail_val", "avail_test", "avail_pending", "avail_unmapped",
    ]


# ---------------------------------------------------------------------------
# full strict pipeline variants via p2-strict (read-only import / CLI)
# ---------------------------------------------------------------------------
def _max_abs_array(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        raise ValueError(f"fit stat shape mismatch: {aa.shape} vs {bb.shape}")
    d = np.abs(aa - bb)
    d = np.where(np.isnan(d), 0.0, d)
    return float(d.max()) if d.size else 0.0


def _fit_to_json(fit: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"fit_rows": int(fit["fit_rows"])}
    for key in ("temporal", "flow76", "host", "service"):
        src = fit[key]
        d: Dict[str, Any] = {}
        for k, v in src.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
            elif isinstance(v, (np.integer,)):
                d[k] = int(v)
            elif isinstance(v, (np.floating,)):
                d[k] = float(v)
            else:
                d[k] = v
        out[key] = d
    return out


def _fit_diffs(base_fit: Dict[str, Any], var_fit: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("temporal", "flow76", "host", "service"):
        b, v = base_fit[key], var_fit[key]
        d: Dict[str, Any] = {"n_base": int(b["n"]), "n_var": int(v["n"]),
                             "n_diff": int(v["n"]) - int(b["n"])}
        for field in ("mean", "scale", "median", "median_log1p"):
            if field in b and field in v:
                aa = np.asarray(b[field], dtype=np.float64)
                bb = np.asarray(v[field], dtype=np.float64)
                absd = np.abs(aa - bb)
                reld = absd / np.maximum(np.abs(aa), 1e-9)
                d[f"max_abs_{field}_diff"] = float(absd.max()) if absd.size else 0.0
                d[f"max_rel_{field}_diff"] = float(reld.max()) if reld.size else 0.0
                d[f"argmax_abs_{field}"] = int(absd.argmax()) if absd.size else -1
                d[f"argmax_rel_{field}"] = int(reld.argmax()) if reld.size else -1
                d[f"{field}_abs_diff"] = absd.tolist()
                d[f"{field}_rel_diff"] = reld.tolist()
        if key == "flow76":
            d["missing_total_base"] = int(b["missing_total"])
            d["missing_total_var"] = int(v["missing_total"])
            d["missing_total_diff"] = int(v["missing_total"]) - int(b["missing_total"])
            d["missing_count_changed_columns"] = int(
                (np.asarray(v["missing"]) != np.asarray(b["missing"])).sum())
            d["fallback_changed_columns"] = int(
                (np.asarray(v["fallback"], dtype=bool) != np.asarray(b["fallback"], dtype=bool)).sum())
        out[key] = d
    return out


def _fit_feature_names(cfg: dict) -> Dict[str, List[str]]:
    clean = json.loads((ROOT / cfg["inputs"]["clean_summary"]).read_text(encoding="utf-8"))
    flow_names = [c for c in clean["features"] if c != "hour"]
    return {
        "temporal": list(bs.TCOLS),
        "flow76": flow_names,
        "host": ["log1p(degree)", "degree"],
        "service": ["log1p(port)", "protocol", "log1p(degree)"],
    }


def _top_fit_changes(base_fit: Dict[str, Any], var_fit: Dict[str, Any],
                     fit_diffs: Dict[str, Any], names: Dict[str, List[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("temporal", "flow76", "host", "service"):
        d = fit_diffs[key]
        b, v = base_fit[key], var_fit[key]
        out[key] = {}
        for field in ("mean", "scale", "median", "median_log1p"):
            idx_key = f"argmax_abs_{field}"
            if idx_key not in d:
                continue
            idx = int(d[idx_key])
            out[key][field] = {
                "feature": names[key][idx] if 0 <= idx < len(names[key]) else str(idx),
                "max_abs_diff": d.get(f"max_abs_{field}_diff"),
                "max_rel_diff": d.get(f"max_rel_{field}_diff"),
                "base_value": float(np.asarray(b[field], dtype=np.float64)[idx]),
                "variant_value": float(np.asarray(v[field], dtype=np.float64)[idx]),
            }
    return out


def _strict_npz_payload(path: Path) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=False)
    payload = {
        "row_id": d["row_id"].astype(np.int64),
        "session": d["session"].astype(str),
        "record": d["record"].astype(np.int64),
        "split_start": d["split_start"].astype(str),
        "split_avail": d["split_avail"].astype(str),
        "strict_keep": d["strict_keep"].astype(bool),
        "features": d["features"].astype(np.float32),
    }
    return payload


def _frozen_scored_mask(payload: Dict[str, Any], scored_keys: set) -> np.ndarray:
    sessions = payload["session"]
    records = payload["record"]
    out = np.fromiter(
        ((str(s), int(r)) in scored_keys for s, r in zip(sessions, records)),
        dtype=bool, count=len(records))
    return out


def _payload_with_keep(payload: Dict[str, Any], keep: np.ndarray) -> Dict[str, Any]:
    p = dict(payload)
    p["strict_keep"] = np.asarray(keep, dtype=bool)
    return p


def _top_history_columns(summary: Dict[str, Any], k: int = 5) -> List[Dict[str, Any]]:
    cols = sorted(summary["columns"], key=lambda c: (-c["change_rate"], c["column"]))
    return cols[:k]


def _large_effects(cfg: dict, base_analysis: Dict[str, Any], var_analysis: Dict[str, Any],
                   fit_diffs: Dict[str, Any], hist: Dict[str, Any]) -> Dict[str, Any]:
    th = cfg["strict_comparison"]["thresholds"]
    sample_th = float(th["sample_count_relative_large_effect"])
    fit_th = float(th["fit_stat_abs_large_effect"])
    hist_th = float(th["history_change_fraction_large_effect"])
    flags: List[Dict[str, Any]] = []
    base_sc = base_analysis["sample_counts"]["scored_strict"]
    var_sc = var_analysis["sample_counts"]["scored_strict"]
    for sp in ("train", "val", "test"):
        b = int(base_sc["by_split"][sp])
        v = int(var_sc["by_split"][sp])
        rel = (v - b) / b if b else 0.0
        if abs(rel) > sample_th:
            flags.append({"component": "sample_count", "metric": f"scored_strict_{sp}",
                          "base": b, "variant": v, "relative_change": rel,
                          "threshold": sample_th, "large": True})
    for key in ("temporal", "flow76", "host", "service"):
        for metric in ("mean", "scale"):
            fk = f"max_abs_{metric}_diff"
            if fk in fit_diffs[key]:
                val = float(fit_diffs[key][fk])
                if val > fit_th:
                    flags.append({"component": "fit_stat", "metric": f"{key}_{metric}",
                                  "max_abs_diff": val, "threshold": fit_th, "large": True})
    for label, summary in (("all_common_kept", hist["all_common_kept"]),
                           ("scored_common_kept", hist["scored_common_kept"])):
        rate = float(summary["row_any_change_rate"])
        if rate > hist_th:
            flags.append({"component": "history_change", "metric": label,
                          "row_any_change_rate": rate, "threshold": hist_th, "large": True})
    return {
        "thresholds": {"sample_count_relative": sample_th,
                       "fit_stat_abs": fit_th,
                       "history_change_fraction": hist_th},
        "flags": flags,
        "any_large": bool(flags),
    }


_STRICT_CSV_COLUMNS = [
    "variant", "offset_seconds", "offset_us",
    "old_scored_total", "scored_strict_train", "scored_strict_val", "scored_strict_test",
    "scored_strict_total", "scored_excluded_total", "scored_excluded_cross_split",
    "scored_excluded_pending", "context_kept_total", "context_kept_canonical",
    "context_kept_duplicates", "fit_rows",
    "temporal_n", "flow76_n", "host_n", "service_n",
    "temporal_max_abs_mean_diff", "temporal_max_abs_scale_diff",
    "temporal_max_rel_mean_diff", "temporal_max_rel_scale_diff",
    "flow76_max_abs_median_diff", "flow76_max_abs_mean_diff", "flow76_max_abs_scale_diff",
    "flow76_max_rel_mean_diff", "flow76_max_rel_scale_diff",
    "flow76_missing_total_diff",
    "host_max_abs_mean_diff", "host_max_abs_scale_diff",
    "host_max_rel_mean_diff", "host_max_rel_scale_diff",
    "service_max_abs_mean_diff", "service_max_abs_scale_diff",
    "service_max_rel_mean_diff", "service_max_rel_scale_diff",
    "history_common_kept_n", "history_any_change_rate", "history_max_column_change_rate",
    "history_scored_common_n", "history_scored_any_change_rate",
    "history_scored_max_column_change_rate",
    "large_effect_any", "large_effect_components",
]


def run_strict_variants(cfg: dict, out: Path, variants: Sequence[str],
                        command_log: List[Dict[str, Any]],
                        avail_report: Optional[dict] = None) -> Dict[str, Any]:
    """Run the full p2-strict pipeline for each time assumption (read-only CLI)."""
    strict_module = ROOT / cfg["inputs"]["strict_module"]
    strict_cfg_path = ROOT / cfg["inputs"]["strict_config"]
    if not strict_module.exists():
        raise RuntimeError(f"p2-strict module not found: {strict_module.relative_to(ROOT)}")
    if not strict_cfg_path.exists():
        raise RuntimeError(f"p2-strict config not found: {strict_cfg_path.relative_to(ROOT)}")
    import importlib
    si = importlib.import_module("scripts.p2.strict_isolation")
    strict_cfg = bs.load_config(strict_cfg_path)
    raw_obs_module = ROOT / cfg["inputs"]["raw_observations_module"]

    def _strict_code_hashes() -> Dict[str, str]:
        return {
            "strict_module": sha256_file(strict_module),
            "raw_observations_module": sha256_file(raw_obs_module),
            "strict_config": sha256_file(strict_cfg_path),
        }

    code_at_start = _strict_code_hashes()
    # Frozen old scoring keys (704,738) for history comparison on the strict scoring sample.
    frozen_rows = pd.read_csv(ROOT / strict_cfg["inputs"]["old_rows"], usecols=["file", "record"])
    session_map = {str(k): str(v) for k, v in bs.SESSION_SHORT.items()}
    scored_keys = set(zip(frozen_rows["file"].map(session_map).astype(str),
                          frozen_rows["record"].astype(np.int64)))
    if len(scored_keys) != 704738:
        raise ValueError(f"frozen scored key set is {len(scored_keys)}, expected 704738")

    analyses: Dict[str, Dict[str, Any]] = {}
    payloads: Dict[str, Dict[str, Any]] = {}
    asm_entries: List[Dict[str, Any]] = []
    fit_names = _fit_feature_names(cfg)
    for name in variants:
        vdir = out / f"strict_{name}"
        try:
            rel_vdir = str(vdir.relative_to(ROOT))
        except ValueError:
            rel_vdir = str(vdir)
        cmd = [str(ROOT / ".venv/bin/python"), "-B", "scripts/p2/strict_isolation.py",
               "--config", cfg["inputs"]["strict_config"],
               "--time-assumption", name,
               "--out-dir", rel_vdir,
               "--write-features"]
        cmd_str = " ".join([".venv/bin/python", "-B", "scripts/p2/strict_isolation.py",
                            "--config", cfg["inputs"]["strict_config"],
                            "--time-assumption", name,
                            "--out-dir", rel_vdir, "--write-features"])
        started = now_iso()
        t_v = time.time()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        elapsed = round(time.time() - t_v, 1)
        entry = {"step": f"strict_{name}", "command": cmd_str, "started_at": started,
                 "ended_at": now_iso(), "exit_code": int(proc.returncode), "elapsed_s": elapsed}
        command_log.append(entry)
        asm_entries.append(entry)
        if vdir.exists():
            (vdir / "cli_stdout.txt").write_text(proc.stdout, encoding="utf-8")
            if proc.stderr:
                (vdir / "cli_stderr.txt").write_text(proc.stderr, encoding="utf-8")
        else:
            (out / f"strict_{name}_stdout.txt").write_text(
                proc.stdout + "\n[stderr]\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"p2-strict CLI failed for {name}: exit={proc.returncode}\n"
                               f"stdout tail:\n{proc.stdout[-2000:]}\nstderr tail:\n{proc.stderr[-2000:]}")
        analysis = json.loads((vdir / "strict_analysis.json").read_text(encoding="utf-8"))
        if int(analysis["time_offset_us"]) != offset_microseconds(cfg, name):
            raise ValueError(f"p2-strict time_offset_us {analysis['time_offset_us']} != pre-registered "
                             f"{offset_microseconds(cfg, name)} for {name}")
        if analysis["time_assumption"] != name:
            raise ValueError(f"p2-strict time_assumption mismatch: {analysis['time_assumption']} != {name}")
        analyses[name] = analysis
        payloads[name] = _strict_npz_payload(vdir / "strict_features.npz")
        code_now = _strict_code_hashes()
        if code_now != code_at_start:
            raise RuntimeError(
                f"p2-strict code/config changed while running variants: {code_at_start} -> {code_now}; "
                "rerun after p2-strict is frozen so all variants use identical code")
        print(f"[strict] {name} exit=0 fit_rows={analysis['fit']['fit_rows']} "
              f"scored={analysis['sample_counts']['scored_strict']['by_split']} elapsed={elapsed}s",
              flush=True)

    base = variants[0]
    base_analysis = analyses[base]
    base_payload = payloads[base]
    base_keep = base_payload["strict_keep"]
    frozen_mask = _frozen_scored_mask(base_payload, scored_keys)
    if int(frozen_mask.sum()) != 704738:
        raise ValueError(f"frozen scored mask on payload is {int(frozen_mask.sum())}, expected 704738")
    for name in variants:
        p = payloads[name]
        if len(p["record"]) != len(base_payload["record"]):
            raise ValueError(f"payload row count differs for {name}")
        if not np.array_equal(p["record"], base_payload["record"]) or \
                not np.array_equal(p["session"], base_payload["session"]):
            raise ValueError(f"payload row keys/order differ for {name}")

    variants_out: Dict[str, Any] = OrderedDict()
    csv_rows: List[Dict[str, Any]] = []
    cross_checks: Dict[str, Any] = OrderedDict()
    base_fit = base_analysis["fit"]
    for name in variants:
        analysis = analyses[name]
        fit = analysis["fit"]
        if name == base:
            fit_diffs = _fit_diffs(base_fit, base_fit)
            hist_all = si.history_change_summary(base_payload, base_payload)
            scored_base_payload = _payload_with_keep(base_payload, base_keep & frozen_mask)
            hist_scored = si.history_change_summary(scored_base_payload, scored_base_payload)
            hist_by_split = {}
            for sp in ("train", "val", "test"):
                m = base_keep & frozen_mask & (base_payload["split_start"] == sp)
                pp = _payload_with_keep(base_payload, m)
                hist_by_split[sp] = si.history_change_summary(pp, pp)
            fp_changes: Dict[str, Any] = {}
        else:
            fit_diffs = _fit_diffs(base_fit, fit)
            p = payloads[name]
            hist_all = si.history_change_summary(base_payload, p)
            hist_scored = si.history_change_summary(
                _payload_with_keep(base_payload, base_keep & frozen_mask),
                _payload_with_keep(p, p["strict_keep"] & frozen_mask))
            hist_by_split = {}
            for sp in ("train", "val", "test"):
                mb = base_keep & frozen_mask & (base_payload["split_start"] == sp)
                mv = p["strict_keep"] & frozen_mask & (p["split_start"] == sp)
                hist_by_split[sp] = si.history_change_summary(
                    _payload_with_keep(base_payload, mb),
                    _payload_with_keep(p, mv))
            base_fp = base_fit["fingerprints"]
            var_fp = fit["fingerprints"]
            fp_changes = {
                k: {"base": base_fp.get(k), "variant": var_fp.get(k)}
                for k in sorted(set(base_fp) | set(var_fp))
                if str(base_fp.get(k)) != str(var_fp.get(k))
            }
        hist_bundle = {
            "all_common_kept": dict(hist_all, top_changed_columns=_top_history_columns(hist_all)),
            "scored_common_kept": dict(hist_scored, top_changed_columns=_top_history_columns(hist_scored)),
            "scored_by_split": {
                sp: dict(hist_by_split[sp],
                         top_changed_columns=_top_history_columns(hist_by_split[sp]))
                for sp in ("train", "val", "test")
            },
        }
        large = _large_effects(cfg, base_analysis, analysis, fit_diffs, hist_bundle)
        sc = analysis["sample_counts"]
        ex = analysis["exclusions"]
        entry = {
            "variant": name,
            "time_assumption": analysis["time_assumption"],
            "offset_seconds": cfg["time_assumptions"][name]["offset_seconds"],
            "time_offset_us": int(analysis["time_offset_us"]),
            "fit": _fit_to_json(fit),
            "fit_diffs_vs_minute_start": fit_diffs,
            "top_fit_changes_vs_minute_start": _top_fit_changes(base_fit, fit, fit_diffs, fit_names),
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
                "crosstab_start_avail_all": ex.get("crosstab_start_avail_all"),
                "crosstab_start_avail_canonical": ex.get("crosstab_start_avail_canonical"),
                "crosstab_start_avail_scored_keys": ex.get("crosstab_start_avail_scored_keys"),
                "policy": ex.get("policy"),
            },
            "history_changes_vs_minute_start": hist_bundle,
            "fingerprint_changes_vs_minute_start": fp_changes,
            "large_effects": large,
            "fit_ranges": {
                "scoring_fit_rows": fit.get("fit_ranges", {}).get("scoring_fit_rows"),
                "node_graph_totals": fit.get("fit_ranges", {}).get("node_graph_totals"),
                "aux_graph_totals": fit.get("fit_ranges", {}).get("aux_graph_totals"),
                "node_graph_windows": fit.get("fit_ranges", {}).get("node_graph_windows"),
            },
            "alignment": analysis.get("alignment"),
            "stream_input_columns": analysis.get("stream_input_columns"),
            "masks_ok": bool(sc.get("masks_ok")),
        }
        variants_out[name] = entry
        # ---- independent cross-checks against our availability sensitivity ----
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
            }
            cross_checks[name] = checks

        # ---- CSV summary row ----
        def _fitdiff(key: str, field: str) -> Any:
            return fit_diffs.get(key, {}).get(field, 0.0)
        csv_rows.append({
            "variant": name,
            "offset_seconds": cfg["time_assumptions"][name]["offset_seconds"],
            "offset_us": int(analysis["time_offset_us"]),
            "old_scored_total": int(sc["old_scored"]["total"]),
            "scored_strict_train": int(sc["scored_strict"]["by_split"]["train"]),
            "scored_strict_val": int(sc["scored_strict"]["by_split"]["val"]),
            "scored_strict_test": int(sc["scored_strict"]["by_split"]["test"]),
            "scored_strict_total": int(sc["scored_strict"]["total"]),
            "scored_excluded_total": int(sc["scored_excluded"]["total"]),
            "scored_excluded_cross_split": int(sc["scored_excluded"]["by_reason"].get("cross_split_online", 0)),
            "scored_excluded_pending": int(sc["scored_excluded"]["by_reason"].get("pending_online", 0)),
            "context_kept_total": int(sc["context_kept"]["total"]),
            "context_kept_canonical": int(sc["context_kept"]["canonical"]),
            "context_kept_duplicates": int(sc["context_kept"]["context_only_duplicates"]),
            "fit_rows": int(fit["fit_rows"]),
            "temporal_n": int(fit["temporal"]["n"]),
            "flow76_n": int(fit["flow76"]["n"]),
            "host_n": int(fit["host"]["n"]),
            "service_n": int(fit["service"]["n"]),
            "temporal_max_abs_mean_diff": _fitdiff("temporal", "max_abs_mean_diff"),
            "temporal_max_abs_scale_diff": _fitdiff("temporal", "max_abs_scale_diff"),
            "temporal_max_rel_mean_diff": _fitdiff("temporal", "max_rel_mean_diff"),
            "temporal_max_rel_scale_diff": _fitdiff("temporal", "max_rel_scale_diff"),
            "flow76_max_abs_median_diff": _fitdiff("flow76", "max_abs_median_diff"),
            "flow76_max_abs_mean_diff": _fitdiff("flow76", "max_abs_mean_diff"),
            "flow76_max_abs_scale_diff": _fitdiff("flow76", "max_abs_scale_diff"),
            "flow76_max_rel_mean_diff": _fitdiff("flow76", "max_rel_mean_diff"),
            "flow76_max_rel_scale_diff": _fitdiff("flow76", "max_rel_scale_diff"),
            "flow76_missing_total_diff": int(fit_diffs.get("flow76", {}).get("missing_total_diff", 0)),
            "host_max_abs_mean_diff": _fitdiff("host", "max_abs_mean_diff"),
            "host_max_abs_scale_diff": _fitdiff("host", "max_abs_scale_diff"),
            "host_max_rel_mean_diff": _fitdiff("host", "max_rel_mean_diff"),
            "host_max_rel_scale_diff": _fitdiff("host", "max_rel_scale_diff"),
            "service_max_abs_mean_diff": _fitdiff("service", "max_abs_mean_diff"),
            "service_max_abs_scale_diff": _fitdiff("service", "max_abs_scale_diff"),
            "service_max_rel_mean_diff": _fitdiff("service", "max_rel_mean_diff"),
            "service_max_rel_scale_diff": _fitdiff("service", "max_rel_scale_diff"),
            "history_common_kept_n": int(hist_all["n_common_kept"]),
            "history_any_change_rate": float(hist_all["row_any_change_rate"]),
            "history_max_column_change_rate": float(hist_all["per_column_max_change_rate"]),
            "history_scored_common_n": int(hist_scored["n_common_kept"]),
            "history_scored_any_change_rate": float(hist_scored["row_any_change_rate"]),
            "history_scored_max_column_change_rate": float(hist_scored["per_column_max_change_rate"]),
            "large_effect_any": bool(large["any_large"]),
            "large_effect_components": ";".join(
                sorted({f"{f['component']}:{f['metric']}" for f in large["flags"]})),
        })

    all_checks_ok = bool(all(all(v for k, v in c.items() if k.endswith("_matches_availability")
                                 or k.endswith("_matches_all_nonblank_availability")) for c in cross_checks.values())) \
        if cross_checks else None
    if all_checks_ok is False:
        raise RuntimeError(f"strict cross-checks against availability failed: {json.dumps(cross_checks, default=str)}")
    report = {
        "status": "ok",
        "engine": "p2-strict scripts/p2/strict_isolation.py CLI (analyze_strict, --write-features); "
                  "configs/p2/features_strict.yaml",
        "strict_module_sha256": sha256_file(strict_module),
        "strict_code_hashes": code_at_start,
        "strict_config": cfg["inputs"]["strict_config"],
        "strict_config_sha256": sha256_file(strict_cfg_path),
        "reference": "minute_start",
        "thresholds": cfg["strict_comparison"]["thresholds"],
        "large_effect_definition": cfg["strict_comparison"]["large_effect_definition"],
        "feature_names": fit_names,
        "variants": variants_out,
        "cross_checks_with_availability": cross_checks,
        "cross_checks_all_passed": all_checks_ok,
        "history_method": ("p2-strict history_change_summary over raw (pre-standardization) 23 history "
                           "columns; common strictly kept flows keyed by (session, record); scored_* "
                           "restricts to frozen old scoring keys; per split uses start split."),
        "summary": {
            name: {
                "time_offset_us": variants_out[name]["time_offset_us"],
                "scored_strict": variants_out[name]["sample_counts"]["scored_strict"],
                "scored_excluded": variants_out[name]["sample_counts"]["scored_excluded"],
                "fit_rows": variants_out[name]["fit"]["fit_rows"],
                "fit_diffs": variants_out[name]["fit_diffs_vs_minute_start"],
                "history_any_change_rate_all": variants_out[name]["history_changes_vs_minute_start"]["all_common_kept"]["row_any_change_rate"],
                "history_any_change_rate_scored": variants_out[name]["history_changes_vs_minute_start"]["scored_common_kept"]["row_any_change_rate"],
                "large_effect_any": variants_out[name]["large_effects"]["any_large"],
            } for name in variants
        },
        "limitations": [
            "Strict results are conditional on p2-strict's isolation definition and the label-free raw observation layer.",
            "minute_start is a simulation/earliest-start assumption; minute_end is a conditional upper bound under floor/left-truncation only.",
            "Public data cannot establish real second-level availability; these are not M3 training results.",
        ],
    }
    write_json(out / "strict_variant_comparison.json", report)
    write_csv(out / "strict_variant_comparison.csv", csv_rows, _STRICT_CSV_COLUMNS)
    return report


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def run_time_precision(args) -> int:
    t0_wall = now_iso()
    t0 = time.time()
    cfg_path = Path(args.config).resolve()
    if not cfg_path.exists():
        print(f"REFUSE: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = load_config(cfg_path)
    validate_config(cfg)
    run_id = str(args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")).replace("/", "_")
    out = ROOT / "results/p2" / f"time_precision_{run_id}"
    if out.exists():
        print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)

    command_log: List[Dict[str, Any]] = []
    main_cmd = {
        "step": "main",
        "command": " ".join([".venv/bin/python", "-B", "scripts/p2/time_precision.py"] + list(sys.argv[1:])),
        "argv": [sys.executable] + list(sys.argv),
        "cwd": str(Path.cwd()),
        "started_at": now_iso(),
        "exit_code": None,
    }
    command_log.append(main_cmd)

    # ---- hashes / protocol before any computation -------------------------
    code_rel = [
        "scripts/p2/time_precision.py",
        "configs/p2/time_precision.yaml",
        "scripts/p2/build_stream.py",
        "configs/p2/features.yaml",
        "tests/p2/test_time_precision.py",
        "docs/109-P2首轮独立复核与M3准入条件.md",
        "docs/108-P2首轮M0-M2与G0-G2交付.md",
    ]
    for extra in (cfg["inputs"].get("raw_observations_module"),
                  cfg["inputs"].get("strict_module"),
                  cfg["inputs"].get("strict_config")):
        if extra and extra not in code_rel:
            code_rel.append(extra)
    code_hashes = {rel: sha256_file(ROOT / rel) for rel in code_rel if (ROOT / rel).exists()}
    input_rels = [
        cfg["inputs"]["split_manifest"], cfg["inputs"]["m2_split_epochs"],
        cfg["inputs"]["m2_availability_summary"], cfg["inputs"]["clean_summary"],
    ] + [f"{cfg['inputs']['raw_dir']}/{s}" for s in cfg["inputs"]["sessions"]]
    input_hashes = {rel: sha256_file(ROOT / rel) for rel in input_rels if (ROOT / rel).exists()}
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    git_status = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True,
                                text=True).stdout
    protocol = {
        "run_id": run_id,
        "stage": "P2 time precision sensitivity (docs/109 issue 2)",
        "started_at": t0_wall,
        "status": "running",
        "guide": {"path": cfg["guide"]["path"], "sha256": code_hashes.get(cfg["guide"]["path"])},
        "config": str(cfg_path.relative_to(ROOT)), "config_sha256": sha256_file(cfg_path),
        "time_assumptions": {k: {kk: v[kk] for kk in ("offset_seconds", "offset_us", "role", "is_observation", "simulation", "conditional", "claim_limit") if kk in v}
                             for k, v in cfg["time_assumptions"].items() if k in EXPECTED_VARIANTS},
        "raw_timestamp_expectations": cfg["raw_timestamp"],
        "availability_rule": cfg["availability_rule"],
        "universe_definitions": cfg["universes"],
        "strict_comparison": cfg["strict_comparison"],
        "assumption_statement": assumption_statement(cfg),
        "code_sha256_at_start": code_hashes,
        "inputs_sha256": input_hashes,
        "scope": "read-only audit; new files only under results/p2/time_precision_<run_id>; no M3/M4 training; no dataset/P0/P1/M2 overwrite",
        "planned_artifacts": cfg["outputs"]["artifacts"],
        "commands": [
            ".venv/bin/python -B scripts/p2/time_precision.py --run-id " + run_id,
            ".venv/bin/python -B -m unittest tests.p2.test_time_precision -v",
            "p2-strict CLI for minute_start/minute_mid/minute_end (exact command recorded in command_log.json)",
        ],
        "notes": [
            "protocol written before any computation; output directory creation refuses overwrite",
            "the five raw CSVs are scanned as-is; public timestamps are minute-only",
            "labels do not enter availability or sensitivity; p2-strict handles label-free isolation separately",
            "minute_start is a simulation/earliest-start assumption; minute_end is conditional on floor/left-truncation",
        ],
    }
    write_json(out / "protocol.json", protocol)
    print(f"[run] {run_id} -> {out.relative_to(ROOT)}", flush=True)

    # ---- raw timestamp scan ----------------------------------------------
    t_raw = time.time()
    raw_scan = scan_raw_timestamp_precision(cfg)
    raw_scan["elapsed_s"] = round(time.time() - t_raw, 2)
    write_json(out / "raw_timestamp_precision.json", raw_scan)
    print("[raw-scan] nonblank=%d blank=%d minute_fmt=%d seconds_fmt=%d all_ok=%s" % (
        raw_scan["aggregate"]["nonblank_rows"], raw_scan["aggregate"]["blank_rows"],
        raw_scan["aggregate"]["minute_format_rows"], raw_scan["aggregate"]["seconds_format_rows"],
        raw_scan["checks"]["all_ok"]), flush=True)

    # ---- observation layer + availability sensitivity ---------------------
    raw_obs = load_observations(cfg)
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
        write_json(out / "raw_timestamp_precision.json", raw_scan)
        if int(audit.get("valid_seconds_nonzero", 1)) != 0 or not bool(
                audit.get("all_zero_subminute_valid", False)):
            raise RuntimeError("raw_observations time_precision_audit reports nonzero sub-minute fields")
    obs = raw_obs["observations"]
    if len(obs) != EXPECTED_RAW_SCAN["nonblank_rows"]:
        raise ValueError(f"observation layer rows {len(obs)} != raw nonblank rows "
                         f"{EXPECTED_RAW_SCAN['nonblank_rows']}")
    base_all = prepare_observation_frame(obs)
    if int(base_all.attrs.get("flow_start_window_mismatch_with_source", 0)) != 0:
        raise ValueError("flow_start_window mismatch between source and floor(flow_start)")
    base = base_all[base_all["obs_valid"]].reset_index(drop=True)
    epoch_info = load_epochs(cfg)
    avail_report, frames, csv_rows = compute_availability_sensitivity(base, epoch_info, cfg)
    # Raw observation layer's own time audit (for cross-check/evidence).
    if "time_precision_audit" in raw_obs:
        avail_report["raw_observations_time_precision_audit"] = raw_obs["time_precision_audit"]
    avail_report["run_id"] = run_id
    avail_report["generated_at"] = now_iso()
    # Hard checks against the audit baseline for minute_start old scoring.
    ms = avail_report["variants"]["minute_start"]["audit_baseline_comparison"]
    if not ms["table_matches_baseline"]:
        raise RuntimeError("minute_start scored crosstab does NOT match audit 108 baseline: "
                           f"{ms['observed_start_to_avail_scored_old']}")
    if int(avail_report["variants"]["minute_start"]["universes"]["scored_old"]["groups"]["all"]["n_flows"]) != EXPECTED_SCORED_OLD:
        raise RuntimeError("scored_old universe is not 704,738")
    write_json(out / "availability_sensitivity.json", avail_report)
    write_csv(out / "availability_sensitivity.csv", csv_rows, availability_csv_columns())
    print("[availability] minute_start scored crosstab matches audit baseline; rows=%d" % len(csv_rows), flush=True)

    # ---- full strict pipeline variants (p2-strict) ------------------------
    strict_report = run_strict_variants(cfg, out, EXPECTED_VARIANTS, command_log,
                                        avail_report=avail_report)

    # ---- tests ------------------------------------------------------------
    tests_cmd = [".venv/bin/python", "-B", "-m", "unittest", "tests.p2.test_time_precision", "-v"]
    tests_proc = subprocess.run([str(ROOT / tests_cmd[0])] + tests_cmd[1:], cwd=ROOT,
                                capture_output=True, text=True)
    (out / "test_output.txt").write_text(
        "$ " + " ".join(tests_cmd) + "\n[exit_code] " + str(tests_proc.returncode) + "\n\n"
        + tests_proc.stdout + ("\n[stderr]\n" + tests_proc.stderr if tests_proc.stderr else ""),
        encoding="utf-8")
    command_log.append({
        "step": "tests", "command": " ".join(tests_cmd),
        "started_at": now_iso(), "exit_code": int(tests_proc.returncode),
    })
    print(f"[tests] exit={tests_proc.returncode}", flush=True)

    # ---- report / manifest / checksums -----------------------------------
    main_cmd["exit_code"] = 0 if tests_proc.returncode == 0 else 1
    main_cmd["ended_at"] = now_iso()
    write_report(out, cfg, run_id, t0_wall, t0, raw_scan, avail_report, strict_report,
                 command_log, tests_proc.returncode, tests_cmd)
    write_json(out / "command_log.json", {
        "commands": command_log,
        "tests_exit_code": int(tests_proc.returncode),
        "strict_engine": strict_report.get("engine") if isinstance(strict_report, dict) else None,
    })
    notes = cfg.get("process_notes", [])
    if notes:
        (out / "process_notes.md").write_text(
            "# Process notes\n\n" + "\n".join(f"- {n}" for n in notes) + "\n", encoding="utf-8")
    write_manifest(out, cfg, run_id, t0_wall, t0, code_hashes, input_hashes, git_head,
                   git_status, command_log, tests_proc.returncode, raw_scan, avail_report,
                   strict_report)
    write_reproduce(out, cfg)
    # Second manifest pass covers reproduce.sh and command_log.json; checksums
    # are written last so every artifact (including manifest.json) is covered.
    write_manifest(out, cfg, run_id, t0_wall, t0, code_hashes, input_hashes, git_head,
                   git_status, command_log, tests_proc.returncode, raw_scan, avail_report,
                   strict_report)
    write_checksums(out)
    print(f"[done] {out.relative_to(ROOT)} elapsed={round(time.time() - t0, 1)}s tests_exit={tests_proc.returncode}",
          flush=True)
    return 0 if tests_proc.returncode == 0 else 1


# ---------------------------------------------------------------------------
# report / manifest / checksums / reproduce (initial availability section)
# ---------------------------------------------------------------------------
def _fmt(n: Any) -> str:
    if isinstance(n, (int, np.integer)):
        return f"{int(n):,}"
    if isinstance(n, (float, np.floating)):
        return f"{float(n):,.6f}"
    return str(n)


def write_report(out: Path, cfg: dict, run_id: str, t0_wall: str, t0: float,
                 raw_scan: dict, avail: dict, strict: dict, command_log: list,
                 tests_exit: int, tests_cmd: list) -> None:
    lines: List[str] = []
    a = lines.append
    a(f"# P2 时间精度与分钟内起点敏感性报告（run {run_id}）")
    a("")
    a(f"- 协议：[configs/p2/time_precision.yaml](../../../configs/p2/time_precision.yaml)；脚本：[scripts/p2/time_precision.py](../../../scripts/p2/time_precision.py)")
    a(f"- 依据：[docs/109](../109-P2首轮独立复核与M3准入条件.md) 优先修复 2；保留 [docs/108](108-P2首轮M0-M2与G0-G2交付.md) 与 M2 旧诊断。")
    a("- 范围：**只读审计与敏感性模拟；未运行 M3/M4 训练；未改 datasets/P0/P1/M2 旧产物；未 git commit。**")
    a("")
    a("## 1. 结论摘要")
    a("")
    agg = raw_scan["aggregate"]
    a(f"1. **原始时间只有分钟精度。** 五个公开 CSV 的 {_fmt(agg['nonblank_rows'])} 条非空观测记录全部为 `M/D/YYYY H:MM` 格式；解析后 seconds=0、microseconds=0；{_fmt(agg['blank_rows'])} 条全空行（仅 ThuAM）Timestamp 为空（NaT）。原始记录**没有秒或亚秒字段**，无法恢复精确秒数；也无法确认真实起点秒数是被向下取整、四舍五入还是丢弃。")
    a(f"2. **现有 {_fmt(agg['nonblank_rows'])} 条非空原始记录中 25 条为旧去重口径丢弃的精确重复行**；标签无关层保留全部记录，canonical 观测 {_fmt(EXPECTED_CANONICAL_OBSERVATIONS)} 条，与旧 M2 valid flows 一致；旧评分口径 scored flows {_fmt(EXPECTED_SCORED_OLD)} 条（284 窗）。")
    a("3. **当前 `compute_availability` 的分钟 :00 起点是模拟/最早起点假设，不是观测事实。** 在该假设下复算旧评分表：train 201,051 / val 222,284 / test 280,401 条严格可用（与 audit 108 逐格一致；跨切分 1,002 = train→val 669 + val→test 333；旧评分行无 pending）。")
    ms = avail["variants"]["minute_start"]["universes"]["scored_old"]["groups"]["all"]
    mm = avail["variants"]["minute_mid"]["universes"]["scored_old"]["groups"]["all"]
    me = avail["variants"]["minute_end"]["universes"]["scored_old"]["groups"]["all"]
    msa = avail["variants"]["minute_start"]["universes"]["all_nonblank_records"]["groups"]["all"]
    mma = avail["variants"]["minute_mid"]["universes"]["all_nonblank_records"]["groups"]["all"]
    mea = avail["variants"]["minute_end"]["universes"]["all_nonblank_records"]["groups"]["all"]
    a(f"4. **分钟内起点敏感性（scored_old，共 {_fmt(ms['n_flows'])} 条）：**")
    a("")
    a("| 变体 | 偏移 | 可用窗移动流数 | 占比 | 跨切分 online | pending | 严格可用 train/val/test | 相对基线严格可用 Δ |")
    a("|---|---:|---:|---:|---:|---:|---|---|")
    for name, g, c in (("minute_start", ms, "0s"), ("minute_mid", mm, "+30s"), ("minute_end", me, "+59.999999s")):
        e = avail["variants"][name]["audit_baseline_comparison"]["observed_strict_eligible"]
        d = avail["variants"][name]["audit_baseline_comparison"]["strict_eligible_delta"]
        a(f"| {name} | {c} | {_fmt(g['n_shifted'])} | {g['pct_shifted']:.4f}% | {_fmt(g['cross_split_online'])} | {_fmt(g['pending_online'])} | {e['train']:,} / {e['val']:,} / {e['test']:,} | train {d['train']:+,} / val {d['val']:+,} / test {d['test']:+,} |")
    a("")
    a(f"   - 全部 {_fmt(msa['n_flows'])} 条原始非空记录（含 25 条 context-only 重复）：minute_mid 移动 {_fmt(mma['n_shifted'])} 条（{mma['pct_shifted']:.4f}%），minute_end 移动 {_fmt(mea['n_shifted'])} 条（{mea['pct_shifted']:.4f}%）；均只出现 0/+1 分钟移动。")
    a("   - **minute_end 只是条件上界**：仅当原始时间确为向下取整/左截断时才成立；公开数据无法确认取整规则，故不能当事实。**公开集不得用于声称真实秒级可用性。**")
    a("5. **真实 15 秒延迟必须引用 VM/P1 精确时间戳链路**（docs/104、docs/108）：P1-2 30 分钟 15 秒窗发布间隔 P95 15.114s、窗末到写盘 P95 1,517.91ms；M0 v2 20 分钟 15 秒窗发布间隔 P95 15.122s、窗末到写盘 P95 1,490.76ms（80/80 窗）；P1-4 VM 配对实验 15 秒窗首个正确告警窗末在事件起点后 15 秒、60 秒窗为 60 秒。公开 CICIDS2017 不能支撑秒级延迟结论。")
    a("")
    a("## 2. 原始时间戳精度核验")
    a("")
    a("扫描范围：协议登记的五份原始 CSV（Tuesday、Wednesday、Thursday Morning-WebAttacks、Friday Afternoon-PortScan、Friday Afternoon-DDos），逐个物理数据行（不做旧去重/筛选）。逐文件结果见 [raw_timestamp_precision.json](raw_timestamp_precision.json)。")
    a("")
    a("| 文件 | 数据行 | 非空行 | 全空行 | 分钟格式行 | 秒格式行 | 其他格式 | 唯一时间戳 | 解析秒≠0 | 解析微秒≠0 |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fn, st in raw_scan["files"].items():
        short = fn.replace("Friday-WorkingHours-Afternoon-", "Fri-").replace(".pcap_ISCX.csv", "")
        a(f"| {short} | {st['total_data_rows']:,} | {st['nonblank_rows']:,} | {st['blank_rows']:,} | {st['minute_format_rows']:,} | {st['seconds_format_rows']:,} | {st['other_format_rows']:,} | {st['unique_timestamps']:,} | {st['parsed_seconds_nonzero']:,} | {st['parsed_microseconds_nonzero']:,} |")
    a(f"| **合计** | {agg['total_data_rows']:,} | {agg['nonblank_rows']:,} | {agg['blank_rows']:,} | {agg['minute_format_rows']:,} | {agg['seconds_format_rows']:,} | {agg['other_format_rows']:,} | {agg['unique_timestamps']:,} | {agg['parsed_seconds_nonzero']:,} | {agg['parsed_microseconds_nonzero']:,} |")
    a("")
    a(f"- 全空行 Timestamp 均为空（{agg['blank_rows_with_timestamp']} 条带时间戳）；非空行 Timestamp 均非空（{agg['nonblank_rows_empty_timestamp']} 条为空）；空串解析为 NaT 校验={agg['blank_timestamp_parses_to_nat']}。")
    a(f"- 唯一时间戳合计 {agg['unique_timestamps']:,} 个（Tue 488 / Wed 509 / ThuAM 241 / FriPortScan 150 / FriDDoS 93），与 M2 全网格 1,481 个 1 分钟窗一一对应；**没有任何秒/亚秒格式出现**，因此不存在可恢复的精确秒数。")
    a(f"- 原始扫描自检：{json.dumps(raw_scan['checks'], ensure_ascii=False)}")
    rlc = raw_scan.get("raw_layer_cross_check")
    if rlc:
        a(f"- 与标签无关 raw_observations 层 `time_precision_audit` 交叉核对：observations={rlc.get('observations_reported'):,}、valid={rlc.get('valid_observations_reported'):,}、valid_seconds_nonzero={rlc.get('valid_seconds_nonzero')}、microseconds_nonzero_valid={rlc.get('microseconds_nonzero_valid')}、all_zero_subminute_valid={rlc.get('all_zero_subminute_valid')}、与原始扫描行数一致={rlc.get('matches_raw_scan_nonblank')}。")
    a("- 分母说明：`observations` 1,821,190 条（含 25 条精确重复的 context-only 副本）与 canonical 1,821,165 条（旧 M2 口径）；canonical 中 11 条为 out-of-scope 标签行（scorable=False），但可用性只依赖时间列，标签不影响本报告任何敏感性结果。")
    a("- **取整规则未知**：秒字段缺失不等于真实起点在 :00，也无法区分 floored / rounded / dropped。")
    a("")
    a("## 3. 时钟与起点假设")
    a("")
    a("- 时钟修正：沿用 features.yaml / M2 的 12 小时规则（raw hour < 6 → +12h），依据采集日程与时间映射，**schedule-supported，不是 packet-verified**。本报告不重新验证时钟。")
    a("- 起点假设（预注册于 config）：")
    a("  - `minute_start`：偏移 0s，把记录分钟当 :00，当前 `compute_availability` 口径；是**模拟/最早起点假设**，用于复现旧 M2 诊断。")
    a("  - `minute_mid`：偏移 30s，中心敏感性，不是点估计。")
    a("  - `minute_end`：偏移 59.999999s（60s−1µs），在“左截断/向下取整”模型下是最晚起点，**条件上界**；不是事实，若实际为四舍五入或任意丢秒则不是上界。")
    a("- 可用性规则：`flow_end = corrected recorded start + offset + max(Flow Duration, 0)`；`flow_start_window = floor(corrected recorded start)` 始终不变；窗口可见条件 `flow_end <= window_cutoff`（含等号）；可用窗为第一个 cutoff ≥ flow_end 的窗并夹到不早于开始窗。实现直接调用 `build_stream.compute_availability`，未改旧文件。")
    a("- 负时长 sentinel（−1µs）按 max(duration,0)=0 处理并在加载层标记。")
    a("")
    a("## 4. 可用性敏感性")
    a("")
    a("口径与阈值均预注册于 configs/p2/time_precision.yaml。CSV 明细见 [availability_sensitivity.csv](availability_sensitivity.csv)，JSON 见 [availability_sensitivity.json](availability_sensitivity.json)。")
    a("")
    a("### 4.1 旧评分口径（scored_old，704,738 条）start split → availability split")
    a("")
    a("| 变体 | start | avail train | avail val | avail test | pending | 合计 | 严格可用 |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for name in EXPECTED_VARIANTS:
        ct = avail["variants"][name]["universes"]["scored_old"]["crosstab_start_to_avail"]
        for sp in ("train", "val", "test"):
            r = ct[f"start_{sp}"]
            e = avail["variants"][name]["universes"]["scored_old"]["groups"][sp]["strict_eligible"]
            a(f"| {name} | {sp} | {r['avail_train']:,} | {r['avail_val']:,} | {r['avail_test']:,} | {r['avail_pending']:,} | {r['total']:,} | {e:,} |")
    a("")
    a("### 4.2 偏移移动分布与时长区间")
    a("")
    a("| 变体 | 口径 | 移动 0 分钟 | 移动 +1 分钟 | 移动 +2 分钟及以上 | 负向移动 |")
    a("|---|---|---:|---:|---:|---:|")
    for name in EXPECTED_VARIANTS:
        g = avail["variants"][name]["universes"]["canonical_observations"]["groups"]["all"]
        a(f"| {name} | canonical 全量 | {g['shift_0']:,} | {g['shift_1']:,} | {g['shift_2plus']:,} | {g['shift_negative']:,} |")
    a("")
    for name in ("minute_mid", "minute_end"):
        db = avail["variants"][name]["universes"]["canonical_observations"]["duration_brackets"]
        a(f"- {name} canonical 时长区间移动：" + "；".join(
            f"{r['bracket']} {r['n_shifted']:,}/{r['n_flows']:,} ({r['pct_shifted']:.2f}%)" for r in db))
    a("")
    a("### 4.3 全部非空原始记录（含 25 条 context-only 重复）")
    a("")
    a("| 变体 | 记录数 | 移动流数 | 占比 | 跨切分 online | pending | 严格可用 |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for name in EXPECTED_VARIANTS:
        g = avail["variants"][name]["universes"]["all_nonblank_records"]["groups"]["all"]
        a(f"| {name} | {g['n_flows']:,} | {g['n_shifted']:,} | {g['pct_shifted']:.4f}% | {g['cross_split_online']:,} | {g['pending_online']:,} | {g['strict_eligible']:,} |")
    a("")
    a("canonical 观测（1,821,165 条）按 start split 的 strict-eligible：")
    a("")
    a("| 变体 | train | val | test | strict total | cross | pending |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for name in EXPECTED_VARIANTS:
        u = avail["variants"][name]["universes"]["canonical_observations"]
        gs = u["groups"]
        a(f"| {name} | {gs['train']['strict_eligible']:,} | {gs['val']['strict_eligible']:,} | "
          f"{gs['test']['strict_eligible']:,} | {gs['all']['strict_eligible']:,} | "
          f"{gs['all']['cross_split_online']:,} | {gs['all']['pending_online']:,} |")
    a("")
    a("逐会话、逐 start split 的 moved / cross / pending / strict-eligible 见 CSV；其中 `group` 为 `train/val/test` 的行即按 start split 统计，`avail_*` 列给出该 start split 的可用切分分布。")
    a("")
    a("## 5. 严格隔离流水线影响（p2-strict）")
    a("")
    if isinstance(strict, dict) and strict.get("status") == "ok":
        a(f"- 引擎：`{strict.get('engine')}`；参考变体 minute_start，对比 minute_mid/minute_end；逐变体输出见 `strict_<variant>/` 与 [strict_variant_comparison.json](strict_variant_comparison.json) / [strict_variant_comparison.csv](strict_variant_comparison.csv)。")
        a("- 训练统计、样本数、排除项、历史变化与大效应见下节表格（由 p2-strict 返回结构与特征矩阵计算，未重复实现严格隔离逻辑）。")
        a("")
        _append_strict_report_lines(a, strict)
    else:
        a("- 严格流水线结果未生成（见 manifest/command_log）。")
    a("")
    a("## 6. 测试")
    a("")
    a(f"- 命令：`{' '.join(tests_cmd)}`；退出码 **{tests_exit}**；完整输出见 [test_output.txt](test_output.txt)。")
    a("- 覆盖：0/1µs/60s/60s+1µs × 0/30/59.999999s 精确边界、cutoff 含等号、开始窗不变；五份原始 CSV 全部有效时间戳秒=0 与空行 NaT；敏感性移动与计数一致性；预注册偏移/配置；标签无关性。")
    a("")
    a("## 7. 限制与不可声称")
    a("")
    for lim in assumption_statement(cfg)["limitations"]:
        a(f"- {lim}")
    a("- 本报告未运行 M3/M4，未训练任何模型，不产生任何新模型指标。")
    a("- 严格流水线结果依赖 p2-strict 的隔离定义与标签无关观测层；其样本数与旧 704,738 口径需按其定义分别报告。")
    a("")
    a("## 8. 命令与退出码")
    a("")
    a("| 步骤 | 命令 | 退出码 |")
    a("|---|---|---:|")
    for c in command_log:
        if c.get("exit_code") is None and c.get("step") == "main":
            code = 0
        else:
            code = c.get("exit_code")
        a(f"| {c['step']} | `{c['command']}` | {code} |")
    a("")
    a("## 9. 文件")
    a("")
    a("- [protocol.json](protocol.json)、[raw_timestamp_precision.json](raw_timestamp_precision.json)、[availability_sensitivity.json](availability_sensitivity.json)、[availability_sensitivity.csv](availability_sensitivity.csv)、[strict_variant_comparison.json](strict_variant_comparison.json)、[strict_variant_comparison.csv](strict_variant_comparison.csv)、[test_output.txt](test_output.txt)、[command_log.json](command_log.json)、[manifest.json](manifest.json)、[checksums.txt](checksums.txt)、[reproduce.sh](reproduce.sh)")
    a("- 逐变体 strict 输出：`strict_minute_start/`、`strict_minute_mid/`、`strict_minute_end/`（各含 strict_analysis.json、strict_fit_stats.npz、strict_features.npz、cli_stdout.txt）。")
    if cfg.get("process_notes"):
        a("")
        a("## 10. 过程记录与失败尝试")
        a("")
        for n in cfg["process_notes"]:
            a(f"- {n}")
    a("")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _append_strict_report_lines(a, strict: dict) -> None:
    v = strict["variants"]
    names = list(v)
    a("### 5.1 样本数与排除")
    a("")
    a("| 变体 | 偏移 | old scored | strict scored train / val / test | strict total | scored 排除 (cross / pending) | context kept (canonical / dup) | 拟合 n |")
    a("|---|---:|---:|---|---:|---|---:|---:|")
    for name in names:
        e = v[name]
        sc = e["sample_counts"]
        ex = sc["scored_excluded"]
        ctx = sc["context_kept"]
        a(f"| {name} | +{e['offset_seconds']:.9g}s | {sc['old_scored']['total']:,} | "
          f"{sc['scored_strict']['by_split']['train']:,} / {sc['scored_strict']['by_split']['val']:,} / "
          f"{sc['scored_strict']['by_split']['test']:,} | {sc['scored_strict']['total']:,} | "
          f"{ex['total']:,} ({ex['by_reason'].get('cross_split_online', 0):,} / "
          f"{ex['by_reason'].get('pending_online', 0):,}) | "
          f"{ctx['total']:,} ({ctx['canonical']:,} / {ctx['context_only_duplicates']:,}) | "
          f"{e['fit']['fit_rows']:,} |")
    a("")
    a("排除原因（scored old keys / 全部观测 / canonical）：")
    a("")
    a("| 变体 | scored cross | scored pending | all cross | all pending | canonical cross | canonical pending |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for name in names:
        ex = v[name]["exclusions"]
        sk = ex["by_reason_scored_keys"]
        al = ex["by_reason_all"]
        ca = ex["by_reason_canonical"]
        a(f"| {name} | {sk.get('cross_split_online', 0):,} | {sk.get('pending_online', 0):,} | "
          f"{al.get('cross_split_online', 0):,} | {al.get('pending_online', 0):,} | "
          f"{ca.get('cross_split_online', 0):,} | {ca.get('pending_online', 0):,} |")
    a("")
    a("### 5.2 训练统计差异（相对 minute_start；全部在 strict 训练样本上重拟合）")
    a("")
    a("| 变体 | temporal n | temporal maxΔmean / maxΔscale | flow76 n | flow76 maxΔmedian / maxΔmean / maxΔscale | host n | host maxΔmean / maxΔscale | service n | service maxΔmean / maxΔscale |")
    a("|---|---:|---|---:|---|---:|---|---:|---|")
    for name in names:
        e = v[name]
        f = e["fit"]
        d = e["fit_diffs_vs_minute_start"]
        a(f"| {name} | {f['temporal']['n']:,} | "
          f"{d['temporal'].get('max_abs_mean_diff', 0):.6g} / {d['temporal'].get('max_abs_scale_diff', 0):.6g} | "
          f"{f['flow76']['n']:,} | "
          f"{d['flow76'].get('max_abs_median_diff', 0):.6g} / {d['flow76'].get('max_abs_mean_diff', 0):.6g} / "
          f"{d['flow76'].get('max_abs_scale_diff', 0):.6g} | "
          f"{f['host']['n']:,} | {d['host'].get('max_abs_mean_diff', 0):.6g} / "
          f"{d['host'].get('max_abs_scale_diff', 0):.6g} | "
          f"{f['service']['n']:,} | {d['service'].get('max_abs_mean_diff', 0):.6g} / "
          f"{d['service'].get('max_abs_scale_diff', 0):.6g} |")
    a("")
    a(f"- 数值容差（预注册）：atol={strict['thresholds']['numerical_atol']}；大效应阈值：样本变化 >{strict['thresholds']['sample_count_relative_large_effect']*100:.1f}%、拟合统计绝对差 >{strict['thresholds']['fit_stat_abs_large_effect']}、历史任列变化率 >{strict['thresholds']['history_change_fraction_large_effect']*100:.1f}%。")
    for name in names[1:]:
        top = v[name]["top_fit_changes_vs_minute_start"]
        parts = []
        for key in ("temporal", "flow76", "host", "service"):
            for field in ("mean", "scale"):
                if field in top[key]:
                    t = top[key][field]
                    parts.append(f"{key} {field} {t['max_abs_diff']:.6g}（rel {t['max_rel_diff']*100:.2f}%，`{t['feature']}`）")
        if "median" in top.get("flow76", {}):
            t = top["flow76"]["median"]
            parts.append(f"flow76 median {t['max_abs_diff']:.6g}（rel {t['max_rel_diff']*100:.2f}%，`{t['feature']}`）")
        a(f"- {name} 最大拟合变化：" + "；".join(parts) + "。")
    a("")
    a("- strict 训练拟合样本类别支持：")
    for name in names:
        cs = (v[name]["fit_ranges"].get("scoring_fit_rows") or {}).get("class_supports")
        if cs:
            a(f"  - {name}：n={v[name]['fit']['fit_rows']:,}，"
              + "、".join(f"{k} {int(x):,}" for k, x in cs.items()) + "。")
    a("")
    a("### 5.3 历史特征变化（相对 minute_start）")
    a("")
    a("注：历史变化率在两种变体共同 strict-kept 的键 (session, record) 上计算；minute_end 排除了更多流动，共同键集合与 minute_mid 不同，因此变化率不一定随偏移单调增大。")
    a("")
    a("| 变体 | all common kept n | 任列变化率 | 最大单列变化率 | scored common n | scored 任列变化率 | scored 最大单列变化率 |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for name in names:
        h = v[name]["history_changes_vs_minute_start"]
        ha = h["all_common_kept"]
        hs = h["scored_common_kept"]
        a(f"| {name} | {ha['n_common_kept']:,} | {ha['row_any_change_rate']*100:.4f}% | "
          f"{ha['per_column_max_change_rate']*100:.4f}% | {hs['n_common_kept']:,} | "
          f"{hs['row_any_change_rate']*100:.4f}% | {hs['per_column_max_change_rate']*100:.4f}% |")
    a("")
    for name in names:
        h = v[name]["history_changes_vs_minute_start"]
        if name == names[0]:
            continue
        top_all = h["all_common_kept"]["top_changed_columns"][:3]
        top_sc = h["scored_common_kept"]["top_changed_columns"][:3]
        a(f"- {name} 变化最大的历史列：all common kept = " + ", ".join(
            f"`{c['column']}` {c['change_rate']*100:.2f}%" for c in top_all) +
          "；scored common = " + ", ".join(
            f"`{c['column']}` {c['change_rate']*100:.2f}%" for c in top_sc) + "。")
        split_rates = h["scored_by_split"]
        a(f"  - scored 按 start split 任列变化率：train {split_rates['train']['row_any_change_rate']*100:.4f}%"
          f"（n={split_rates['train']['n_common_kept']:,}）、val {split_rates['val']['row_any_change_rate']*100:.4f}%"
          f"（n={split_rates['val']['n_common_kept']:,}）、test {split_rates['test']['row_any_change_rate']*100:.4f}%"
          f"（n={split_rates['test']['n_common_kept']:,}）。")
    a("")
    a("### 5.4 大效应与条件检查")
    a("")
    a("| 变体 | 大效应 | 触发项 |")
    a("|---|---|---|")
    for name in names:
        le = v[name]["large_effects"]
        comps = "; ".join(sorted({f"{f['component']}:{f['metric']}" for f in le["flags"]})) or "—"
        a(f"| {name} | {'是' if le['any_large'] else '否'} | {comps} |")
    a("")
    cc = strict.get("cross_checks_with_availability", {})
    a(f"- 与可用性敏感性独立交叉核对：全部通过 = **{strict.get('cross_checks_all_passed')}**（逐变体 strict scored by split、scored cross/pending、context kept total/canonical 与第 4 节独立计算一致）。")
    if cc:
        a("  - " + "；".join(
            f"{name}: scored {c['scored_strict_by_split_observed']} / cross {c['scored_excluded_cross_observed']} / "
            f"pending {c['scored_excluded_pending_observed']} / context {c['context_kept_total_observed']:,}"
            for name, c in cc.items()))
    a("- 逐变体完整输出：`strict_<variant>/strict_analysis.json`（拟合统计、样本数、排除摘要、fingerprints）、`strict_fit_stats.npz`、`strict_features.npz`（23 列原始历史特征 payload）、`cli_stdout.txt`。")
    a(f"- 每折/全量 strict 阈值与图谱指纹变化：见 [strict_variant_comparison.json](strict_variant_comparison.json) 的 `variants.*.fingerprint_changes_vs_minute_start`（训练样本/边/度/节点键 fingerprint 变化）。")


def write_manifest(out: Path, cfg: dict, run_id: str, t0_wall: str, t0: float,
                   code_hashes: dict, input_hashes: dict, git_head: str, git_status: str,
                   command_log: list, tests_exit: int, raw_scan: dict, avail: dict,
                   strict: dict) -> None:
    files = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("manifest.json", "checksums.txt"):
            files.append({"path": str(p.relative_to(out)), "size": p.stat().st_size,
                          "sha256": sha256_file(p)})
    manifest = {
        "run_id": run_id,
        "stage": "P2 time precision sensitivity (docs/109 issue 2)",
        "status": "ok" if tests_exit == 0 else "tests_failed",
        "started_at": t0_wall,
        "ended_at": now_iso(),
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
        "time_assumptions": {k: {"offset_seconds": v["offset_seconds"], "offset_us": int(v["offset_us"]),
                                 "conditional": v["conditional"], "is_observation": v["is_observation"]}
                             for k, v in cfg["time_assumptions"].items() if k in EXPECTED_VARIANTS},
        "assumption_statement": assumption_statement(cfg),
        "raw_scan_aggregate": raw_scan["aggregate"],
        "raw_scan_checks": raw_scan["checks"],
        "availability": {
            "scored_old": {name: avail["variants"][name]["universes"]["scored_old"]["groups"]["all"]
                           for name in EXPECTED_VARIANTS},
            "canonical_observations": {name: avail["variants"][name]["universes"]["canonical_observations"]["groups"]["all"]
                                       for name in EXPECTED_VARIANTS},
            "minute_start_baseline_matches_audit": avail["variants"]["minute_start"]["audit_baseline_comparison"]["table_matches_baseline"],
        },
        "strict": {"engine": strict.get("engine") if isinstance(strict, dict) else None,
                   "status": strict.get("status") if isinstance(strict, dict) else None,
                   "strict_code_hashes": strict.get("strict_code_hashes") if isinstance(strict, dict) else None,
                   "cross_checks_all_passed": strict.get("cross_checks_all_passed") if isinstance(strict, dict) else None,
                   "summary": strict.get("summary") if isinstance(strict, dict) else None},
        "commands": command_log,
        "tests_exit_code": int(tests_exit),
        "artifacts": files,
        "preserved_failed_attempts": "new run dirs only; no overwrite of old M2 or prior time_precision runs",
    }
    write_json(out / "manifest.json", manifest)


def write_checksums(out: Path) -> None:
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "checksums.txt":
            lines.append(f"{sha256_file(p)}  {p.relative_to(out)}")
    (out / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Verify all files are covered.
    covered = {ln.split("  ", 1)[1] for ln in lines}
    actual = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.name != "checksums.txt"}
    if covered != actual:
        raise RuntimeError(f"checksums coverage mismatch: missing={actual - covered}, extra={covered - actual}")


def write_reproduce(out: Path, cfg: dict) -> None:
    content = f"""#!/usr/bin/env bash
# Reproduce P2 time precision run from the repository root.
# Usage: bash {out.relative_to(ROOT)}/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${{1:-$(date +%Y%m%d_%H%M%S)}}"
OUT="results/p2/time_precision_${{NEW_ID}}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B scripts/p2/time_precision.py --run-id "$NEW_ID" --config configs/p2/time_precision.yaml
echo "new run: $OUT"
"""
    p = out / "reproduce.sh"
    p.write_text(content, encoding="utf-8")
    p.chmod(0o755)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="P2 time precision audit / within-minute start sensitivity")
    parser.add_argument("--run-id", default=None, help="unique run id; output results/p2/time_precision_<run_id>")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args(argv)
    return run_time_precision(args)


if __name__ == "__main__":
    sys.exit(main())
