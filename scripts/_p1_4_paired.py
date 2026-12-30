#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-4 controlled paired 15s vs 60s window comparison (offline cache replay).

This script is import-safe and writes only to:
  - a new results/p1/p1_4_paired_<run_id>/ directory (refuses overwrite), and
  - the run's own files. It never modifies caches, weights, services or lab code.

Training modes:
  (default)         pre-register rules, verify sources, train temporal models for
                    (15s,60 steps), (60s,15 steps), (60s,60 steps) and static
                    references for 15s/60s (3 seeds each), evaluate once, then
                    derive all tables by reading back the raw predictions.
  --self-test       read-only boundary/verification tests, no writes.
  --check           read-only audit of an existing run: hash verification and
                    recomputation of every derived table from raw predictions.
  --recompute       write recomputed derived tables to a new --out directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT / "lab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_vm_short_windows as ev  # noqa: E402
import live_monitor_multiclass as lm  # noqa: E402
import vm_multiclass_gnn as vm  # noqa: E402

import torch  # noqa: E402
from sklearn.metrics import f1_score, precision_recall_fscore_support  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

CACHE = vm.LAB / "short_window_v1"
RESULTS_ROOT = ROOT / "results" / "p1"
REF_ATTACK = vm.LAB / "new_machine8_attack_predictions.csv"
REF_NORMAL_EXT = vm.LAB / "new_machine8_normal_ext_predictions.csv"
EXTRACT_SCRIPT = ROOT / "lab" / "extract_vm_short_windows.py"

SEEDS = (42, 2027, 3407)
SEED_KEYS = ("42", "2027", "3407", "ensemble")
RULES = ("fixed_seconds_900", "fixed_steps_60")
RULE_STEPS = {"fixed_seconds_900": {15: 60, 60: 15}, "fixed_steps_60": {15: 60, 60: 60}}
ALIGNMENTS = (("natural", 0), ("phase7", 7))
CONFIGS = [
    ("temporal", 15, 60),
    ("temporal", 60, 15),
    ("temporal", 60, 60),
    ("static", 15, 0),
    ("static", 60, 0),
]
CLASS_NAMES = list(vm.CLASSES)
SLUGS = {0: "normal", 1: "scan", 2: "dos", 3: "brute"}
CFG = dict(ev.CFG)
BATCH_SIZE = 6
HISTORY_PROTOCOL = lm.HISTORY_PROTOCOL
MIN_START = "2026-12-30T07:17:00+08:00"

# Aggregation directions: higher = larger is better, lower = smaller is better.
METRIC_DIRECTIONS = {
    "flow_macro_f1": "higher",
    "flow_accuracy": "higher",
    "flow_recall_normal": "higher",
    "flow_recall_scan": "higher",
    "flow_recall_dos": "higher",
    "flow_recall_brute": "higher",
    "event_hits": "higher",
    "event_recall": "higher",
    "false_alarm_windows_normal_ext": "lower",
    "false_alarm_window_rate": "lower",
    "false_alarm_episodes_normal_ext": "lower",
    "false_alarm_episodes_per_hour": "lower",
    "normal_ext_flow_false_alarm_rate": "lower",
    "false_alarm_windows_attack_capture_normal": "lower",
    "event_latency_mean_s": "lower",
    "event_legacy_latency_mean_s": "lower",
    "val_flow_macro_f1": "higher",
    "val_flow_accuracy": "higher",
    "common_hits": "higher",
    "short_only": "higher",
    "long_only": "lower",
    "both_miss": "lower",
    "short_event_hits": "higher",
    "long_event_hits": "higher",
    "short_full_recall": "higher",
    "long_full_recall": "higher",
    "paired_latency_diff_mean_s": "lower",
    "short_common_latency_mean_s": "lower",
    "long_common_latency_mean_s": "lower",
}

AGG_METRICS = [
    "flow_macro_f1", "flow_accuracy", "flow_recall_normal", "flow_recall_scan",
    "flow_recall_dos", "flow_recall_brute", "event_hits", "event_recall",
    "false_alarm_windows_normal_ext", "false_alarm_window_rate",
    "false_alarm_episodes_normal_ext", "false_alarm_episodes_per_hour",
    "normal_ext_flow_false_alarm_rate", "false_alarm_windows_attack_capture_normal",
    "event_latency_mean_s", "event_legacy_latency_mean_s",
    "val_flow_macro_f1", "val_flow_accuracy",
]
PAIRED_AGG_METRICS = [
    "common_hits", "short_only", "long_only", "both_miss",
    "short_event_hits", "long_event_hits", "short_full_recall", "long_full_recall",
    "paired_latency_diff_mean_s", "short_common_latency_mean_s", "long_common_latency_mean_s",
]


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def fmt_ts(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S")


def fmt_ts_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%dT%H:%M:%S")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def state_dict_sha256(model) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        arr = sd[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False, default=_json_default)
        f.write("\n")


def _json_default(o):
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def config_id(variant: str, width: int, history_steps: int) -> str:
    if variant == "static":
        return f"static_w{width}"
    return f"temporal_w{width}_h{history_steps}"


def rule_history_steps(variant: str, width: int, rule: str) -> int:
    if variant == "static":
        return 0
    return RULE_STEPS[rule][width]


def overlap_seconds(a_start, a_end, b_start, b_end) -> float:
    return max(0.0, (min(a_end, b_end) - max(a_start, b_start)).total_seconds())


def setup_logging(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("p1_4_paired")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# event truth and matching (pure functions; also used by --check / --self-test)
# ---------------------------------------------------------------------------
def build_event_truth(ref_path: Path = REF_ATTACK):
    """Derive events from reference labelled minutes with the same mapping as capture().

    Rule: rows with y>0 in the reference predictions CSV; minute = floor(timestamp,
    1min); a minute has a unique class (asserted); consecutive labelled minutes
    (difference exactly 1 minute) with the same y merge into one event; a gap or a
    different class starts a new event. No grace merging.
    """
    ref = pd.read_csv(ref_path)
    labelled = ref[ref["y"] > 0].copy()
    labelled["minute"] = pd.to_datetime(labelled["timestamp"]).dt.floor("min")
    if labelled.empty:
        raise ValueError("reference has no y>0 rows")
    nunique = labelled.groupby("minute")["y"].nunique()
    if not (nunique <= 1).all():
        raise ValueError("a reference minute has more than one labelled class")
    per_minute = (
        labelled.sort_values("timestamp")
        .groupby("minute", sort=True)
        .agg(class_id=("y", "first"), label=("label", "first"), n_flows=("y", "size"))
    )
    events = []
    for minute, row in per_minute.iterrows():
        cls = int(row["class_id"])
        if (
            events
            and events[-1]["class_id"] == cls
            and minute == events[-1]["end"]
        ):
            events[-1]["end"] = minute + pd.Timedelta(minutes=1)
            events[-1]["end_minute"] = minute
            events[-1]["labeled_minutes"].append(minute)
            events[-1]["n_flows"] += int(row["n_flows"])
        else:
            events.append(
                {
                    "class_id": cls,
                    "class_name": CLASS_NAMES[cls],
                    "label": str(row["label"]),
                    "start": minute,
                    "end": minute + pd.Timedelta(minutes=1),
                    "start_minute": minute,
                    "end_minute": minute,
                    "labeled_minutes": [minute],
                    "n_flows": int(row["n_flows"]),
                }
            )
    out = []
    for idx, e in enumerate(events, start=1):
        start = pd.Timestamp(e["start"])
        end = pd.Timestamp(e["end"])
        first_ts = labelled[labelled["y"] == e["class_id"]]["timestamp"].min()
        out.append(
            {
                "event_index": idx,
                "event_id": f"EVT{idx:02d}_{SLUGS[e['class_id']]}_{start.strftime('%Y%m%dT%H%M%S')}",
                "class_id": e["class_id"],
                "class_name": e["class_name"],
                "label": e["label"],
                "start": start,
                "end": end,
                "duration_s": int((end - start).total_seconds()),
                "n_reference_flows": e["n_flows"],
                "first_reference_flow_ts": first_ts,
                "labeled_minutes": [fmt_ts(m) for m in e["labeled_minutes"]],
            }
        )
    return out


def event_truth_frame(events, ref_path: Path = REF_ATTACK) -> pd.DataFrame:
    rows = []
    for e in events:
        rows.append(
            {
                "event_id": e["event_id"],
                "event_index": e["event_index"],
                "class_id": e["class_id"],
                "class_name": e["class_name"],
                "label": e["label"],
                "start": fmt_ts(e["start"]),
                "end": fmt_ts(e["end"]),
                "duration_s": e["duration_s"],
                "n_reference_flows": e["n_reference_flows"],
                "labeled_minutes": ";".join(e["labeled_minutes"]),
                "first_reference_flow_ts": fmt_ts(e["first_reference_flow_ts"]),
                "source_reference": rel(ref_path),
                "merge_rule": "consecutive labelled minutes with same y; different class or gap = new event",
            }
        )
    return pd.DataFrame(rows)


def event_list_from_frame(df: pd.DataFrame):
    out = []
    for r in df.itertuples(index=False):
        out.append(
            {
                "event_id": str(r.event_id),
                "event_index": int(r.event_index),
                "class_id": int(r.class_id),
                "class_name": str(r.class_name),
                "start": pd.Timestamp(r.start),
                "end": pd.Timestamp(r.end),
                "duration_s": int(r.duration_s),
            }
        )
    return out


def match_events(events, alerts, grace_s: float = 0.0):
    """Exact one-to-one event/alert matching.

    Alert unit = (window, class). Eligible pair = same class and overlap > grace_s.
    Objective (lexicographic): maximize matched count; among equal counts prefer
    earlier events hit (chronological hit vector); then minimize sum of
    (alert window_end - event start); then prefer lexicographically smaller alert
    indices (alerts sorted by window_end, window_start, class). Each alert and
    each event is used at most once. Grace = 0 by default.
    """
    evs = sorted(events, key=lambda e: (e["start"], e["event_id"]))
    als = sorted(
        alerts,
        key=lambda a: (a["window_end"], a["window_start"], int(a["class_id"]), str(a.get("capture", ""))),
    )
    for i, a in enumerate(als):
        a["alert_index"] = i
    cands = []
    for e in evs:
        c = []
        for a in als:
            if int(a["class_id"]) != int(e["class_id"]):
                continue
            ov = overlap_seconds(e["start"], e["end"], a["window_start"], a["window_end"])
            if ov > grace_s:
                c.append((a, ov))
        cands.append(c)
    product = 1
    for c in cands:
        product *= len(c) + 1
    if product > 2_000_000:
        raise ValueError(f"event matching instance too large for exact search: {product}")

    best = {"key": None, "chosen": None}
    used = set()
    chosen = [None] * len(evs)

    def key_of(ch):
        hits = [1 if x is not None else 0 for x in ch]
        cnt = sum(hits)
        lat = sum(
            (ch[k]["window_end"] - evs[k]["start"]).total_seconds()
            for k in range(len(evs))
            if ch[k] is not None
        )
        lex = tuple(
            ch[k]["alert_index"] if ch[k] is not None else 10**9 for k in range(len(evs))
        )
        return (-cnt, tuple(-h for h in hits), lat, lex)

    def rec(i):
        if i == len(evs):
            k = key_of(chosen)
            if best["key"] is None or k < best["key"]:
                best["key"] = k
                best["chosen"] = list(chosen)
            return
        rec(i + 1)
        for a, _ov in cands[i]:
            if a["alert_index"] in used:
                continue
            used.add(a["alert_index"])
            chosen[i] = a
            rec(i + 1)
            chosen[i] = None
            used.remove(a["alert_index"])

    rec(0)
    by_event = {}
    alert_to_event = {}
    for k, e in enumerate(evs):
        a = best["chosen"][k]
        if a is None:
            by_event[e["event_id"]] = {
                "event_id": e["event_id"],
                "hit": False,
                "alert": None,
                "overlap_s": float("nan"),
                "latency_s": float("nan"),
            }
        else:
            ov = overlap_seconds(e["start"], e["end"], a["window_start"], a["window_end"])
            by_event[e["event_id"]] = {
                "event_id": e["event_id"],
                "hit": True,
                "alert": a,
                "overlap_s": float(ov),
                "latency_s": float((a["window_end"] - e["start"]).total_seconds()),
            }
            alert_to_event[a["alert_index"]] = e["event_id"]
    return {"by_event": by_event, "alert_to_event": alert_to_event, "alerts": als}


def make_alerts(window_df: pd.DataFrame):
    """Class-specific alert: window has >=1 true flow of class c and >=1 pred c."""
    alerts = []
    for row in window_df.itertuples(index=False):
        for c in (1, 2, 3):
            slug = SLUGS[c]
            if int(getattr(row, f"true_{slug}")) > 0 and int(getattr(row, f"pred_{slug}")) > 0:
                alerts.append(
                    {
                        "class_id": c,
                        "capture": str(row.capture),
                        "window_start": pd.Timestamp(row.window_start),
                        "window_end": pd.Timestamp(row.window_end),
                    }
                )
    return alerts


# ---------------------------------------------------------------------------
# event matching boundary tests (synthetic, in-memory)
# ---------------------------------------------------------------------------
def run_matching_boundary_tests():
    base = pd.Timestamp("2026-01-01 00:00:00")
    def E(eid, cls, a, b):
        return {
            "event_id": eid, "event_index": 1, "class_id": cls, "class_name": CLASS_NAMES[cls],
            "start": base + pd.Timedelta(seconds=a), "end": base + pd.Timedelta(seconds=b),
        }
    def A(cls, a, b):
        return {
            "class_id": cls, "capture": "synthetic",
            "window_start": base + pd.Timedelta(seconds=a),
            "window_end": base + pd.Timedelta(seconds=b),
        }
    results = []

    def add(name, passed, detail):
        results.append({"test": name, "passed": bool(passed), "detail": detail})

    # 1) one alert cannot match two same-class adjacent events
    events = [E("E1", 1, 0, 60), E("E2", 1, 60, 120)]
    alerts = [A(1, 50, 110)]
    m = match_events(events, alerts, 0.0)
    hit_ids = [eid for eid, r in m["by_event"].items() if r["hit"]]
    add(
        "one_alert_cannot_match_two_events",
        len(hit_ids) == 1 and hit_ids == ["E1"],
        {
            "matched": hit_ids,
            "assignment": {
                k: (fmt_ts(v["alert"]["window_start"]) if v["hit"] else None)
                for k, v in m["by_event"].items()
            },
        },
    )

    # 2) one-to-one matching keeps later event's own alert
    events = [E("E1", 1, 0, 60), E("E2", 1, 60, 120)]
    alerts = [A(1, 50, 110), A(1, 110, 170)]
    m = match_events(events, alerts, 0.0)
    e1 = m["by_event"]["E1"]; e2 = m["by_event"]["E2"]
    add(
        "boundary_alert_not_stolen",
        e1["hit"] and e2["hit"] and e1["alert"]["window_end"] == base + pd.Timedelta(seconds=110)
        and e2["alert"]["window_end"] == base + pd.Timedelta(seconds=170),
        {"E1": str(e1["latency_s"]), "E2": str(e2["latency_s"])},
    )

    # 3) wrong class alert cannot match
    m = match_events([E("E1", 1, 0, 60)], [A(2, 0, 60)], 0.0)
    add("class_must_match", not m["by_event"]["E1"]["hit"], {"hit": m["by_event"]["E1"]["hit"]})

    # 4) zero-overlap does not match with grace=0; 1s overlap does
    m0 = match_events([E("E1", 1, 0, 60)], [A(1, 60, 120)], 0.0)
    m1 = match_events([E("E1", 1, 0, 60)], [A(1, 59, 119)], 0.0)
    add(
        "grace_zero_overlap_boundary",
        (not m0["by_event"]["E1"]["hit"]) and m1["by_event"]["E1"]["hit"],
        {"overlap0_hit": m0["by_event"]["E1"]["hit"], "overlap1_hit": m1["by_event"]["E1"]["hit"]},
    )

    # 5) a window can emit two class-specific alerts matching two distinct-class events
    events = [E("E1", 1, 0, 60), E("E2", 2, 60, 120)]
    alerts = [A(1, 50, 70), A(2, 50, 70)]
    m = match_events(events, alerts, 0.0)
    add(
        "two_class_alerts_in_one_window_match_two_events",
        m["by_event"]["E1"]["hit"] and m["by_event"]["E2"]["hit"],
        {k: v["hit"] for k, v in m["by_event"].items()},
    )

    # 6) deterministic
    events = [E("E1", 1, 0, 60), E("E2", 1, 60, 120)]
    alerts = [A(1, 50, 110), A(1, 40, 70)]
    m1 = match_events(events, alerts, 0.0)
    m2 = match_events(events, [dict(a) for a in alerts], 0.0)
    sig = lambda m: {k: (v["hit"], v["latency_s"]) for k, v in m["by_event"].items()}
    add("matching_deterministic", sig(m1) == sig(m2), sig(m1))

    passed = all(r["passed"] for r in results)
    return {"passed": passed, "tests": results, "rules": {"grace_s": 0.0, "one_to_one": True}}


# ---------------------------------------------------------------------------
# source/cache verification
# ---------------------------------------------------------------------------
def capture_names():
    natural = [f"new_machine{i}_{k}" for i in range(4, 8) for k in ("attack", "normal")]
    natural += ["new_machine8_attack", "new_machine8_normal_ext"]
    return natural


def verify_sources(logger=None):
    """Read-only verification that 15s and 60s caches come from the same PCAPs.

    Checks: (a) extraction source contains one PcapReader pass feeding independent
    per-width CICFlowMeter sessions; (b) every cached flow timestamp lies in its
    width slot (natural or phase7); (c) for each capture/offset, the sum of
    tot_fwd_pkts+tot_bwd_pkts over the four 15s slots equals the 60s packet total
    for every 60s slot (exact packet conservation across widths).
    """
    src_text = EXTRACT_SCRIPT.read_text(encoding="utf-8")
    code_checks = {
        "single_pcap_reader": src_text.count("PcapReader(") == 1,
        "widths_15_30_60": "for width in (15, 30, 60):" in src_text,
        "independent_session_per_width": "generate_session_class" in src_text,
        "timestamp_slot_formula": "slot = (int(packet.time) - offset) // width" in src_text,
        "phase7_suffix": "_phase{offset}" in src_text,
    }
    pcap_rows = []
    detail = []
    seen_pcaps = set()
    for name in capture_names():
        offsets = (0, 7) if name.startswith("new_machine8_") else (0,)
        for offset in offsets:
            suf = f"_phase{offset}" if offset else ""
            pcap = vm.LAB / f"{name}.pcap"
            rec = {
                "capture": name,
                "offset": offset,
                "pcap": rel(pcap),
                "pcap_sha256": sha256_file(pcap) if pcap.exists() else None,
                "pcap_bytes": pcap.stat().st_size if pcap.exists() else None,
                "widths": {},
            }
            if pcap.exists() and str(pcap) not in seen_pcaps:
                seen_pcaps.add(str(pcap))
                pcap_rows.append({"pcap": rel(pcap), "sha256": rec["pcap_sha256"], "bytes": rec["pcap_bytes"]})
            dfs = {}
            for width in (15, 60):
                path = CACHE / f"{name}_{width}{suf}.csv"
                df = pd.read_csv(path)
                ts = pd.to_datetime(df["timestamp"])
                slot = (ts - pd.Timedelta(seconds=offset)).dt.floor(f"{width}s") + pd.Timedelta(seconds=offset)
                in_slot = bool(((ts >= slot) & (ts < slot + pd.Timedelta(seconds=width))).all())
                df = df.assign(_slot=slot, _pkts=df["tot_fwd_pkts"] + df["tot_bwd_pkts"])
                dfs[width] = df
                counts = df.groupby("_slot").size()
                rec["widths"][width] = {
                    "cache": rel(path),
                    "sha256": sha256_file(path),
                    "rows": int(len(df)),
                    "non_empty_slots": int(len(counts)),
                    "slot_min": fmt_ts(df["_slot"].min()),
                    "slot_max": fmt_ts(df["_slot"].max()),
                    "timestamp_min": fmt_ts(ts.min()),
                    "timestamp_max": fmt_ts(ts.max()),
                    "all_timestamps_in_slot": in_slot,
                    "packet_total": int(df["_pkts"].sum()),
                    "nonempty_window_flow_counts": {fmt_ts(k): int(v) for k, v in counts.items()},
                }
            g60 = dfs[60].groupby("_slot")["_pkts"].sum()
            d15 = dfs[15].assign(
                _slot60=lambda x: (x["_slot"] - pd.Timedelta(seconds=offset)).dt.floor("60s")
                + pd.Timedelta(seconds=offset)
            )
            g15 = d15.groupby("_slot60")["_pkts"].sum()
            joined = pd.concat([g60.rename("p60"), g15.rename("p15")], axis=1)
            missing = int(joined.isna().any(axis=1).sum())
            maxdiff = float((joined["p60"] - joined["p15"]).abs().max()) if len(joined) else float("nan")
            total_match = int(dfs[15]["_pkts"].sum()) == int(dfs[60]["_pkts"].sum())
            rec["packet_conservation"] = {
                "paired_slots": int(len(joined)),
                "slots_with_missing_width": missing,
                "max_abs_packet_diff": maxdiff,
                "total_packets_15": int(dfs[15]["_pkts"].sum()),
                "total_packets_60": int(dfs[60]["_pkts"].sum()),
                "total_packets_match": bool(total_match),
                "passed": bool(missing == 0 and maxdiff == 0),
            }
            rec["timestamp_range_equal"] = (
                rec["widths"][15]["timestamp_min"] == rec["widths"][60]["timestamp_min"]
                and rec["widths"][15]["timestamp_max"] == rec["widths"][60]["timestamp_max"]
            )
            rec["slot_bounds_valid"] = all(
                rec["widths"][w]["all_timestamps_in_slot"] for w in (15, 60)
            )
            detail.append(rec)
    passed = (
        all(code_checks.values())
        and all(r["slot_bounds_valid"] for r in detail)
        and all(r["packet_conservation"]["passed"] for r in detail)
    )
    return {
        "passed": bool(passed),
        "extraction_script": {
            "path": rel(EXTRACT_SCRIPT),
            "sha256": sha256_file(EXTRACT_SCRIPT),
            "code_checks": code_checks,
            "evidence": [
                "extract_vm_short_windows.extract reads each source PCAP once via PcapReader",
                "each IP/TCP/UDP packet is passed simultaneously to independent CICFlowMeter sessions for widths (15,30,60)",
                "each width uses slot=(int(packet.time)-offset)//width and its own output CSV; no minute summary is inverted",
                "phase7 caches use offset=7 (same PCAP, shifted boundaries)",
            ],
        },
        "cache_pairs": detail,
        "summary": {
            "captures_checked": len(detail),
            "all_slot_bounds_valid": all(r["slot_bounds_valid"] for r in detail),
            "all_packet_conservation_passed": all(r["packet_conservation"]["passed"] for r in detail),
            "timestamp_range_unequal_pairs": [
                {"capture": r["capture"], "offset": r["offset"]}
                for r in detail
                if not r["timestamp_range_equal"]
            ],
            "pcaps": pcap_rows,
            "comparability_note": (
                "15s/60s caches are independently extracted from the same source PCAPs. "
                "Packet totals per 60s slot match exactly; flow counts differ because flows "
                "crossing a slot boundary are truncated into separate flows. A flow-start "
                "timestamp range can differ (e.g. victim7 normal) due to this boundary split. "
                "30s caches exist but are excluded from P1-4 core comparisons."
            ),
            "not_done": "No independent raw-PCAP packet recount or re-extraction was performed in this run; evidence is source inspection + CSV slot timestamps + exact cross-width packet conservation.",
        },
    }


# ---------------------------------------------------------------------------
# history horizon boundary tests
# ---------------------------------------------------------------------------
def _capture_temporal_features(width: int, history_steps: int, kind: str = "normal"):
    out = {}
    t0 = time.perf_counter()
    for graph, meta in ev.capture(8, kind, width, offset=0, history_steps=history_steps):
        age = int(meta["age"].iloc[0])
        out[age] = {
            "window_start": fmt_ts(meta["start"].iloc[0]),
            "temporal": graph["x_raw"]["flow"][:, 76:].astype(np.float64).copy(),
            "n_flows": int(len(meta)),
        }
    return out, time.perf_counter() - t0


def run_history_boundary_tests(logger=None):
    if logger:
        logger.info("history boundary tests: computing victim8 normal_ext features for h15/h60/full")
    tests = []

    def add(name, passed, detail):
        tests.append({"test": name, "passed": bool(passed), "detail": detail})

    # (a) trim_history unit boundary (pure, synthetic)
    ts = pd.Timestamp("2000-01-01")
    hist = pd.DataFrame({"window_1min": [ts + pd.Timedelta(minutes=i) for i in range(70)], "v": range(70)})
    trims = {}
    for current_age, max_steps in ((15, 15), (16, 15), (60, 60), (61, 60), (70, 15), (70, 60)):
        kept = lm.trim_history(hist, ts + pd.Timedelta(minutes=current_age), max_steps=max_steps)
        ages = (kept["window_1min"] - ts).dt.total_seconds().div(60).astype(int).tolist()
        trims[f"current{current_age}_max{max_steps}"] = {"n": len(ages), "first": ages[0] if ages else None, "last": ages[-1] if ages else None}
    add(
        "trim_history_boundaries",
        trims["current15_max15"] == {"n": 15, "first": 0, "last": 14}
        and trims["current16_max15"] == {"n": 15, "first": 1, "last": 15}
        and trims["current60_max60"] == {"n": 60, "first": 0, "last": 59}
        and trims["current61_max60"] == {"n": 60, "first": 1, "last": 60}
        and trims["current70_max15"] == {"n": 15, "first": 55, "last": 69}
        and trims["current70_max60"] == {"n": 60, "first": 10, "last": 69},
        trims,
    )

    # (b) feature equality/difference boundaries on victim8 normal_ext natural
    cache = {}
    for width in (60, 15):
        cache[width] = {}
        for hs in (15, 60, 100000):
            feat, secs = _capture_temporal_features(width, hs)
            cache[width][hs] = feat
            if logger:
                logger.info(f"  width={width} h={hs}: {len(feat)} windows in {secs:.1f}s")

    def compare(width, h_a, h_b):
        a, b = cache[width][h_a], cache[width][h_b]
        ages = sorted(set(a) & set(b))
        eq, neq = [], []
        for age in ages:
            d = float(np.abs(a[age]["temporal"] - b[age]["temporal"]).max()) if a[age]["temporal"].size else 0.0
            (eq if d == 0.0 else neq).append((age, d))
        return {
            "width": width, "a": h_a, "b": h_b, "n_windows": len(ages),
            "equal_ages": [x[0] for x in eq],
            "differing_ages": [x[0] for x in neq],
            "max_abs_diff": max([x[1] for x in neq], default=0.0),
        }

    c60_15_60 = compare(60, 15, 60)
    c60_60_full = compare(60, 60, 100000)
    c15_60_full = compare(15, 60, 100000)
    c15_15_60 = compare(15, 15, 60)
    add(
        "width60_h15_vs_h60_first16_equal_then_differ",
        c60_15_60["equal_ages"] == list(range(0, 16))
        and c60_15_60["differing_ages"] == list(range(16, 30))
        and c60_15_60["max_abs_diff"] > 0,
        c60_15_60,
    )
    add(
        "width60_h60_equals_unlimited_for_30_windows",
        len(c60_60_full["equal_ages"]) == 30 and len(c60_60_full["differing_ages"]) == 0,
        c60_60_full,
    )
    add(
        "width15_h60_vs_unlimited_first61_equal_then_59_differ",
        c15_60_full["equal_ages"] == list(range(0, 61))
        and c15_60_full["differing_ages"] == list(range(61, 120)),
        c15_60_full,
    )
    add(
        "width15_h15_vs_h60_first16_equal_then_differ",
        c15_15_60["equal_ages"] == list(range(0, 16))
        and len(c15_15_60["differing_ages"]) == 104,
        c15_15_60,
    )

    # (c) victim8 attack capture is shorter than 16 windows in both widths:
    #     feature rows for 60s h15 vs h60 must be identical for natural and phase7.
    atk = {}
    for offset in (0, 7):
        fa = {}
        for hs in (15, 60):
            tmp = {}
            for graph, meta in ev.capture(8, "attack", 60, offset=offset, history_steps=hs):
                tmp[int(meta["age"].iloc[0])] = graph["x_raw"]["flow"][:, 76:].astype(np.float64).copy()
            fa[hs] = tmp
        ages = sorted(fa[15])
        maxd = max(float(np.abs(fa[15][a] - fa[60][a]).max()) for a in ages)
        atk[f"offset{offset}"] = {"n_windows": len(ages), "max_abs_diff_h15_vs_h60": maxd, "ages": ages}
    add(
        "victim8_attack_60s_h15_vs_h60_identical",
        all(v["max_abs_diff_h15_vs_h60"] == 0.0 for v in atk.values()),
        atk,
    )

    # (c2) training captures (victim4-6) are all shorter than 15 steps at 60s
    #      and shorter than 60 steps at 15s: h15/h60/full features must match.
    def _train_features(width, hs):
        out = {}
        for host in (4, 5, 6):
            for kind in ("attack", "normal"):
                for graph, meta in ev.capture(host, kind, width, offset=0, history_steps=hs):
                    out[(host, kind, int(meta["age"].iloc[0]))] = graph["x_raw"]["flow"][:, 76:].astype(np.float64).copy()
        return out

    t60 = {hs: _train_features(60, hs) for hs in (15, 60, 100000)}
    t15 = {hs: _train_features(15, hs) for hs in (60, 100000)}

    def _cmp_train(a, b):
        ages = sorted(set(a) & set(b))
        diffs = [float(np.abs(a[k] - b[k]).max()) for k in ages]
        return {
            "n_windows": len(ages),
            "n_differing_windows": int(sum(1 for d in diffs if d > 0)),
            "max_abs_diff": float(max(diffs)) if diffs else 0.0,
        }

    train_inv = {
        "width60_h15_vs_h60": _cmp_train(t60[15], t60[60]),
        "width60_h60_vs_full": _cmp_train(t60[60], t60[100000]),
        "width60_h15_vs_full": _cmp_train(t60[15], t60[100000]),
        "width15_h60_vs_full": _cmp_train(t15[60], t15[100000]),
        "note": "victim4-6 training captures have at most 11 non-empty windows at 60s and 40 at 15s; all history rules produce identical training features.",
    }
    add(
        "training_60s_h15_h60_full_identical",
        train_inv["width60_h15_vs_h60"]["max_abs_diff"] == 0.0
        and train_inv["width60_h60_vs_full"]["max_abs_diff"] == 0.0
        and train_inv["width60_h15_vs_full"]["max_abs_diff"] == 0.0,
        train_inv,
    )
    add(
        "training_15s_h60_equals_full",
        train_inv["width15_h60_vs_full"]["max_abs_diff"] == 0.0,
        train_inv["width15_h60_vs_full"],
    )

    # (d) theoretical/effective internal spans (documented; units are steps/minutes)
    spans = {
        "15s_h60": {
            "outer_history_cap_steps": 60, "outer_history_cap_seconds": 900,
            "prev15_lookback_steps": 15, "prev15_lookback_seconds": 225,
            "prev60_lookback_steps": 60, "prev60_lookback_seconds": 900,
            "streak_unit_seconds": 15, "last_gap_unit": "step (15s slots)",
        },
        "60s_h15": {
            "outer_history_cap_steps": 15, "outer_history_cap_seconds": 900,
            "prev15_lookback_steps": 15, "prev15_lookback_seconds": 900,
            "prev60_lookback_effective_steps": 15, "prev60_lookback_effective_seconds": 900,
            "note": "prev60 code allows 60 steps but retained history caps it at 15",
            "streak_unit_seconds": 60, "last_gap_unit": "minute (60s slots)",
        },
        "60s_h60": {
            "outer_history_cap_steps": 60, "outer_history_cap_seconds": 3600,
            "prev15_lookback_steps": 15, "prev15_lookback_seconds": 900,
            "prev60_lookback_steps": 60, "prev60_lookback_seconds": 3600,
            "streak_unit_seconds": 60, "last_gap_unit": "minute (60s slots)",
        },
    }
    return {
        "passed": all(t["passed"] for t in tests),
        "tests": tests,
        "effective_internal_spans": spans,
        "training_invariance": train_inv,
        "note": (
            "Outer history truncation does not unify internal feature timescales. "
            "history_features uses synthetic-minute differences: prev15/prev60 look back "
            "15/60 steps and streak/last_gap are in step units. For 15s, one step=15s; "
            "for 60s, one step=60s. See protocol.json caveats."
        ),
    }


# ---------------------------------------------------------------------------
# protocol / rules builders
# ---------------------------------------------------------------------------
def build_matching_rules() -> dict:
    return {
        "schema": "p1_4_paired_rules_v1",
        "classes": CLASS_NAMES,
        "event_truth": {
            "source": rel(REF_ATTACK),
            "definition": "Event truth derives from the reference labelled minutes in new_machine8_attack_predictions.csv using the same mapping as eval_vm_short_windows.capture(): rows with y>0, minute=floor(timestamp,1min).",
            "merge_rule": "Labeled minutes are sorted; consecutive minutes (difference exactly 1 minute) with the same y merge into one event. A different class or a gap of >=1 unlabelled minute starts a new event. Adjacent different-class minutes remain separate events. No grace-based merging.",
            "event_id_rule": "EVT{ordinal:02d}_{class_slug}_{start:%Y%m%dT%H%M%S} in start-time order",
            "event_duration": "end is exclusive; event = [first labelled minute start, last labelled minute end)",
            "timezone": "Asia/Shanghai local naive timestamps as stored in the CSVs",
            "grace_seconds": 0,
        },
        "alerts": {
            "unit": "(window_start, window_end, class_id); one window may emit at most one alert per class",
            "definition": "A window is a class-c alert iff it contains at least one flow whose true y==c AND at least one flow whose predicted class==c. Alerts are class-specific; a window can be an alert for multiple classes if it contains true and predicted flows of each class (pre-registered to match P1-3 multi-class semantics).",
            "alarm_for_false_alarms": "A window on victim8_normal_ext (all flows true Normal) is a false-alarm window iff at least one flow is predicted non-Normal.",
        },
        "matching": {
            "eligible_pair": "same class_id and overlap_seconds(window, event) > grace_seconds, where overlap_seconds=max(0,min(window_end,event_end)-max(window_start,event_start)) in seconds",
            "grace_seconds": 0,
            "one_to_one": True,
            "one_alert_rule": "Each (window,class) alert can match at most one event and each event at most one alert.",
            "algorithm": "Exact enumeration over the 3 events: lexicographic objective (1) maximize matched event count, (2) prefer earlier events hit (chronological hit vector), (3) minimize sum of (alert window_end - event start), (4) lexicographically smallest alert index tuple (alerts sorted by window_end, window_start, class).",
            "latency": "event_latency_s = matched alert window_end - event start (offline window-end relative latency; not browser/end-to-end). legacy_latency_s = matched alert window_end - earliest true-class flow timestamp in the test flows (docs/89 wait_s analogue).",
            "paired_latency_difference": "For a paired event: diff = short_latency - long_latency, computed ONLY when both widths hit the event (common_hit). Negative means 15s has smaller offline window-end latency.",
            "paired_status": ["common_hit", "short_only", "long_only", "both_miss"],
        },
        "false_alarms": {
            "primary_capture": "new_machine8_normal_ext (all windows true Normal)",
            "window_definition": "A non-empty window is a false-alarm window iff any flow pred != 0.",
            "episode_merge": "Within one config/seed/capture, sorted alarm windows merge into one false-alarm episode iff next.window_start == previous.window_end (contiguous non-empty windows). Any non-alarm window or time gap starts a new episode.",
            "rate_per_hour": "false_alarm_episodes / exposure_hours, exposure_hours = sum(width of all non-empty normal_ext windows)/3600",
            "secondary": "victim8_attack windows with all true flows Normal are reported separately (not in primary false-alarm denominator).",
        },
        "history_rules": {
            "fixed_seconds_900": {"15": 60, "60": 15, "seconds": {"15": 900, "60": 900}, "note": "60 history steps for 15s; 15 history steps for 60s"},
            "fixed_steps_60": {"15": 60, "60": 60, "note": "60 history steps for both widths"},
            "same_for_15s": True,
            "step_horizon_note": "history_steps counts non-empty retained time steps; the offline cache only contains non-empty windows.",
        },
        "seeds": list(SEEDS),
        "ensemble": "per-seed softmax probabilities are averaged (float32) and argmaxed; ensemble rows are reported separately and excluded from seed mean/std/worst",
        "stats": {
            "n_seeds": 3,
            "std": "sample standard deviation ddof=1",
            "worst": "minimum for higher-is-better metrics; maximum for lower-is-better metrics",
            "worst_seed_tie_break": "first seed in order 42,2027,3407 attaining the worst value",
            "ensemble_excluded_from_seed_stats": True,
        },
        "model_selection": "Fixed pre-registered budget CFG (15 epochs, batch 6, final epoch); no early stopping and no checkpoint selection. Validation is evaluated but never selects weights; test is evaluated once after training.",
        "decision_rule": {
            "scope": "Descriptive comparison only; not a significance test.",
            "per_stratum": "For each (history_rule, alignment) temporal comparison: label 15s_advantage only if mean event recall short>=long, mean FA episodes/hour and FA windows short<=long, mean normal_ext flow FA rate short<=long, mean paired latency difference <=0, common hits exist, and at least one of recall/FA/latency is strictly better. Label 60s_advantage symmetrically. Otherwise mixed_or_no_clear_advantage. If no common hits, insufficient_common_hits.",
            "overall": "15s_advantage if all strata are 15s_advantage; 60s_advantage if all are 60s_advantage; otherwise mixed_or_no_clear_advantage.",
        },
    }


def build_protocol(run_id, event_events, input_hashes, git_info, env_info, rules_sha, event_truth_sha, source_summary, history_summary):
    return {
        "schema": "p1_4_paired_protocol_v1",
        "run_id": run_id,
        "created_at": now_iso(),
        "timezone": "Asia/Shanghai",
        "objective": "Controlled fair comparison of 15s vs 60s windows using existing authorized VM caches, same host split, architecture, optimization budget and seeds, under fixed_seconds_900 and fixed_steps_60 history rules, natural and phase7 alignment.",
        "scope": "Offline cache replay only. No live services, VM, weights, datasets or existing results are modified. No browser/end-to-end latency is measured or claimed.",
        "data": {
            "cache_dir": rel(CACHE),
            "extraction_script": rel(EXTRACT_SCRIPT),
            "captures_train": ["new_machine4_attack", "new_machine4_normal", "new_machine5_attack", "new_machine5_normal", "new_machine6_attack", "new_machine6_normal"],
            "captures_val": ["new_machine7_attack", "new_machine7_normal"],
            "captures_test": ["new_machine8_attack", "new_machine8_normal_ext"],
            "phase7": "victim8 attack and normal_ext caches with offset 7 seconds (_phase7); training/validation remain natural alignment",
            "excluded": "30s caches are not used in any core comparison",
            "source_verification": source_summary,
            "same_source_policy": "If same-source verification failed, comparability limitations would be reported in decision.md; verification passed/blocked is recorded in source_verification.json.",
        },
        "split": {
            "train_hosts": [4, 5, 6],
            "val_hosts": [7],
            "test_hosts": [8],
            "event_truth_capture": "victim8_attack",
            "false_alarm_capture": "victim8_normal_ext",
            "scaler": "TargetNormalScaler fit independently per width/history/variant on training normal flows of victim4-6 only; victim7/victim8 excluded",
            "test_use": "test evaluated once after training; never used for fitting, early stopping, thresholds or model selection",
        },
        "model": {
            "architecture": "TemporalHeteroGAT: hidden=32, heads=4, dropout=0.3, 2 HeteroConv/GATConv layers; static reference uses first 76 flow dims with same architecture",
            "cfg": CFG,
            "batch_size": BATCH_SIZE,
            "epochs": CFG["epochs"],
            "optimizer": "Adam(lr=0.003, weight_decay=0.0001)",
            "class_weights": "sqrt-inverse frequency from labeled training flows (vm.train_gat)",
            "early_stopping": "none; final epoch weights used for all seeds",
            "validation_selection": "none; validation metrics reported only",
            "seeds": list(SEEDS),
            "configs": [
                {"config_id": config_id(*c), "variant": c[0], "width": c[1], "history_steps": c[2],
                 "note": "static reference: 76-dim, history-independent; built from width-matched temporal features then temporal dims removed" if c[0] == "static" else ""}
                for c in CONFIGS
            ],
            "history_rule_mapping": {r: {"15": RULE_STEPS[r][15], "60": RULE_STEPS[r][60]} for r in RULES},
            "note_15s_identical": "15s uses history_steps=60 under both rules; the same 15s model pair is reused for both rules and results are identical by construction.",
            "note_60s": "60s trains separate models for history_steps=15 (fixed_seconds_900) and history_steps=60 (fixed_steps_60).",
            "optimization_budget_note": "Optimization budget follows CFG (15 epochs, batch 6). Because 15s has more graphs, it receives more optimizer updates per epoch; this is recorded as a resource/cost confound and is inherent to the original CFG protocol.",
        },
        "event_truth": {
            "source": rel(REF_ATTACK),
            "definition": "rows with y>0; minute=floor(timestamp,1min); consecutive same-class minutes merge; different class/gap starts new event; end exclusive; grace=0",
            "events": [
                {"event_id": e["event_id"], "class_id": e["class_id"], "class_name": e["class_name"], "start": fmt_ts(e["start"]), "end": fmt_ts(e["end"]), "duration_s": e["duration_s"]}
                for e in event_events
            ],
            "event_truth_sha256": event_truth_sha,
        },
        "matching_rules": {
            "file": "matching_rules.json",
            "sha256": rules_sha,
            "summary": "class-specific (window,class) alerts requiring >=1 true c flow and >=1 pred c flow in window; same class and overlap>0; exact one-to-one matching; latency=matched window_end-event_start; paired latency diff only for common hits; false alarms on normal_ext with contiguous-window episode merge.",
        },
        "history_horizon": {
            "verification": history_summary,
            "note": "Outer truncation does not unify internal prev15/prev60/streak/last_gap timescales; see history_horizon.effective_internal_spans.",
        },
        "analysis": {
            "primary_metrics": ["event full recall (matched events/3)", "paired latency difference on common hits (window_end - event_start; short - long)", "false-alarm windows and episodes on victim8_normal_ext", "flow-level macro-F1"],
            "secondary_metrics": ["flow accuracy", "per-class flow recall", "false-alarm episodes per exposure hour", "attack-capture normal-window false alarms", "validation flow macro-F1", "resource cost"],
            "statistics": "3 seeds all retained; mean, sample std (ddof=1), worst seed; ensemble reported separately; no seed dropped; no significance tests",
            "history_steps_coverage": "victim8 attack capture has 6 natural / 6 phase7 non-empty 60s windows and 24/25 15s windows (<15 steps), so 60s h15 vs h60 test attack features are identical. Victim8 normal_ext has 30/31 60s windows and 120/121 15s windows; 60s h15 vs h60 features differ from age 16. Since training features are also identical across 60s h15/h60 (max 11 windows), paired 60s event/hit results are expected identical under both history rules; only normal_ext tail false alarms can differ.",
            "training_capture_horizon": "P1-4 training captures (victim4-6) have at most 40 non-empty 15s windows and at most 11 non-empty 60s windows. Therefore h15/h60/full training features are identical (verified in boundary_tests.json); the two 60s history-rule models are trained on identical graphs/scaler with the same seeds and should have identical weights (weight hashes recorded in training_manifest.json). History-rule differences for 60s can only arise at test/inference time on longer victim8 normal_ext sequences (ages 16+).",
            "raw_intermediates": "raw/val_flow_predictions.csv and raw/test_flow_predictions.csv contain per-flow y, timestamp, window metadata, per-seed probabilities/predictions and ensemble probabilities; all derived tables are recomputed from these files by --check/--recompute.",
        },
        "decision_rule": "see matching_rules.json decision_rule; descriptive only, no significance claim",
        "caveats": [
            "victim8 test capture was already observed in docs/89; test metrics are exploratory/regression, not independent generalization.",
            "Only 3 event truth events (one per class), 3 seeds; no statistical significance and event-level results are single-capture.",
            "15s receives ceil(190/6)*15=480 optimizer updates vs 60s ceil(51/6)*15=135 under fixed-epoch CFG; updates are reported as resource cost.",
            "Internal temporal feature spans remain width-dependent: 15s prev15/prev60 = 225s/900s; 60s h15 effective prev15/prev60 = 900s/900s; 60s h60 = 900s/3600s; streak/last_gap use step units.",
            "P1-4 training captures are all shorter than 15 steps at 60s (max 11 windows) and shorter than 60 steps at 15s (max 40 windows), so h15, h60 and full-history training features are identical; the 60s h15 vs h60 model pair is expected to have identical weights. The 60s history-rule difference is exercised only at inference on victim8 normal_ext windows after age 15; victim8 attack (<15 windows) features are identical under both 60s rules, so event-level 60s results are expected identical across the two history rules.",
            "Phase7 is a fixed +7s boundary shift on victim8 test only; windows may overlap two events and one window may emit class-specific alerts for multiple classes; matching is one-to-one per (window,class) alert.",
            "Offline non-empty windows only; empty slots absent; no raw PCAP re-extraction; no browser/page-visible or end-to-end latency; no receipts.",
            "Static reference is history-independent and reused under both history rules; not part of the core temporal pairing.",
        ],
        "inputs_sha256": input_hashes,
        "git": git_info,
        "environment": env_info,
    }


# ---------------------------------------------------------------------------
# environment / hashes
# ---------------------------------------------------------------------------
def collect_input_hashes():
    files = []
    files.append(Path(__file__).resolve())
    for p in (
        ROOT / "lab" / "eval_vm_short_windows.py",
        ROOT / "lab" / "extract_vm_short_windows.py",
        ROOT / "lab" / "live_monitor_multiclass.py",
        ROOT / "lab" / "vm_multiclass_gnn.py",
        ROOT / "scripts" / "_lab_flow_columns.py",
        ROOT / "scripts" / "_paths.py",
        ROOT / "docs" / "89-冷启动适配与短窗口实验.md",
        ROOT / "docs" / "100-P0-3历史特征统一与P0-4核心对照表.md",
        ROOT / "docs" / "101-DeepSeek交付审计与下一步实验方案.md",
        ROOT / "docs" / "102-P0收尾与回归验收.md",
        ROOT / "docs" / "103-DeepSeek执行任务书-P1连续评估与在线验收.md",
    ):
        if p.exists():
            files.append(p)
    for name in capture_names():
        files.append(vm.LAB / f"{name}_predictions.csv")
        offsets = (0, 7) if name.startswith("new_machine8_") else (0,)
        for offset in offsets:
            suf = f"_phase{offset}" if offset else ""
            for width in (15, 60):
                files.append(CACHE / f"{name}_{width}{suf}.csv")
        files.append(vm.LAB / f"{name}.pcap")
    out = {}
    for p in files:
        if p.exists():
            out[rel(p)] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    return out


def git_info():
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        diff = subprocess.run(["git", "-C", str(ROOT), "diff"], capture_output=True, text=True, check=False).stdout
        return {
            "head": head,
            "dirty": bool(status.strip()),
            "status_lines": len([x for x in status.splitlines() if x.strip()]),
            "status_sha256": sha256_text(status),
            "diff_sha256": sha256_text(diff),
            "note": "Pre-existing uncommitted work is preserved; this run adds only scripts/_p1_4_paired.py and its new results directory. No commit/push.",
        }
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def environment_info(threads: int):
    import sklearn
    import torch_geometric

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "sklearn": sklearn.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_threads_requested": int(threads),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "cwd": os.getcwd(),
        "argv": sys.argv,
    }


# ---------------------------------------------------------------------------
# data building and training
# ---------------------------------------------------------------------------
def build_dataset(width: int, history_steps: int, logger=None):
    """Build all natural/phase7 raw graphs for a (width, history_steps) via capture()."""
    t0 = time.perf_counter()
    entries = []
    for i in range(4, 9):
        offsets = (0, 7) if i == 8 else (0,)
        for offset in offsets:
            for kind in ("attack", "normal"):
                for raw_graph, meta in ev.capture(i, kind, width, offset=offset, history_steps=history_steps):
                    m = meta.copy().reset_index(drop=True)
                    m["window_start"] = pd.to_datetime(m["start"])
                    m["window_end"] = m["window_start"] + pd.Timedelta(seconds=width)
                    m["capture"] = m["name"].astype(str)
                    m["alignment"] = "phase7" if offset else "natural"
                    m["offset"] = int(offset)
                    entries.append(
                        {
                            "raw": raw_graph,
                            "meta": m,
                            "host": i,
                            "phase": offset,
                            "name": str(m["name"].iloc[0]),
                            "kind": kind,
                        }
                    )
    ids = {
        "train": [j for j, e in enumerate(entries) if e["host"] in (4, 5, 6) and e["phase"] == 0],
        "val": [j for j, e in enumerate(entries) if e["host"] == 7 and e["phase"] == 0],
        "test": [j for j, e in enumerate(entries) if e["host"] == 8 and e["phase"] == 0],
        "phase7": [j for j, e in enumerate(entries) if e["host"] == 8 and e["phase"] == 7],
    }
    assert ids["train"] == list(range(len(ids["train"]))), "train graphs must be the leading contiguous block"
    counts = {}
    for split, sl in ids.items():
        counts[split] = {
            "windows": len(sl),
            "flows": int(sum(len(entries[j]["meta"]) for j in sl)),
        }
    build_s = time.perf_counter() - t0
    if logger:
        logger.info(
            f"dataset width={width} h={history_steps}: graphs={len(entries)} "
            f"train={counts['train']['windows']}/{counts['train']['flows']} "
            f"val={counts['val']['windows']}/{counts['val']['flows']} "
            f"test={counts['test']['windows']}/{counts['test']['flows']} "
            f"phase7={counts['phase7']['windows']}/{counts['phase7']['flows']} "
            f"build={build_s:.2f}s"
        )
    return {
        "width": width,
        "history_steps": history_steps,
        "entries": entries,
        "ids": ids,
        "counts": counts,
        "build_seconds": build_s,
    }


def _raw_frame_from_meta(meta: pd.DataFrame, probs_by_seed: dict, variant: str, width: int, history_steps: int, split: str):
    m = meta.copy().reset_index(drop=True)
    m["flow_idx"] = m.groupby(["capture", "window_start"], sort=False).cumcount().astype(int)
    m["variant"] = variant
    m["width"] = int(width)
    m["history_steps"] = int(history_steps)
    m["split"] = split
    for seed in SEEDS:
        p = probs_by_seed[seed]
        if len(p) != len(m):
            raise RuntimeError(f"prob/meta length mismatch for seed {seed}: {len(p)} != {len(m)}")
        for c in range(4):
            m[f"seed{seed}_p{c}"] = p[:, c].astype(np.float32)
        m[f"seed{seed}_pred"] = p.argmax(axis=1).astype(np.int64)
    ens = np.mean(
        np.stack([probs_by_seed[s] for s in SEEDS], axis=0).astype(np.float32), axis=0
    ).astype(np.float32)
    for c in range(4):
        m[f"ens_p{c}"] = ens[:, c]
    m["ens_pred"] = ens.argmax(axis=1).astype(np.int64)
    m["timestamp"] = fmt_ts_series(m["timestamp"])
    m["window_start"] = fmt_ts_series(m["window_start"])
    m["window_end"] = fmt_ts_series(m["window_end"])
    cols = [
        "variant", "width", "history_steps", "split", "alignment", "offset", "capture",
        "host", "window_start", "window_end", "age", "flow_idx", "timestamp", "y",
    ]
    for seed in SEEDS:
        cols += [f"seed{seed}_p{c}" for c in range(4)] + [f"seed{seed}_pred"]
    cols += [f"ens_p{c}" for c in range(4)] + ["ens_pred"]
    return m[cols]


def run_training(run_dir: Path, logger, threads: int):
    """Train all configs/seeds, evaluate val/test/phase7 once, write raw intermediates."""
    torch.set_num_threads(int(threads))
    datasets = {}
    dataset_manifest = []

    def get_dataset(width, history_steps):
        key = (int(width), int(history_steps))
        if key not in datasets:
            datasets[key] = build_dataset(width, history_steps, logger=logger)
            ds = datasets[key]
            dataset_manifest.append(
                {
                    "width": ds["width"],
                    "history_steps": ds["history_steps"],
                    "build_seconds": round(ds["build_seconds"], 4),
                    "n_graphs": len(ds["entries"]),
                    "counts": ds["counts"],
                }
            )
        return datasets[key]

    (run_dir / "raw" / "models").mkdir(parents=True, exist_ok=True)
    (run_dir / "raw" / "scalers").mkdir(parents=True, exist_ok=True)

    val_frames = []
    test_frames = []
    training_configs = []
    evaluations = []
    total_train_s = 0.0
    total_infer_s = 0.0
    train_started = now_iso()

    for spec in CONFIGS:
        variant, width, history_steps = spec
        cid = config_id(variant, width, history_steps)
        feature_h = 60 if variant == "static" else history_steps
        ds = get_dataset(width, feature_h)
        entries = ds["entries"]
        ids = ds["ids"]
        cfg_t0 = time.perf_counter()
        logger.info(f"=== config {cid}: fit scaler on train hosts 4-6, variant={variant} width={width} history_steps={history_steps} source_h={feature_h} ===")

        raw_graphs = [e["raw"] for e in entries]
        train_raw = [raw_graphs[j] for j in ids["train"]]
        scaler = vm.TargetNormalScaler(train_raw)
        scaler_path = run_dir / "raw" / "scalers" / f"{cid}.json"
        scaler_obj = {
            "config_id": cid,
            "variant": variant,
            "width": width,
            "history_steps": history_steps,
            "feature_history_steps": feature_h,
            "fit_scope": "training hosts 4,5,6 only (attack+normal, natural alignment); victim7/victim8 excluded",
            "fit_rule": "flows: mean/std over training normal flows (y==0); host/service: all-normal training windows; clip +-8",
            "clip": scaler.clip,
            "n_const_dims": dict(scaler.n_const),
            "flow_dim": int(scaler.stats["flow"][0].shape[0]),
            "host_dim": int(scaler.stats["host"][0].shape[0]),
            "service_dim": int(scaler.stats["service"][0].shape[0]),
            "stats": {
                nt: {"mu": [float(x) for x in scaler.stats[nt][0]], "sd": [float(x) for x in scaler.stats[nt][1]]}
                for nt in ("flow", "host", "service")
            },
        }
        write_json(scaler_path, scaler_obj)
        scaler_sha = sha256_file(scaler_path)

        scaled_all = [scaler.graph(g) for g in raw_graphs]
        if variant == "static":
            group = []
            for g in scaled_all:
                gc = g.clone()
                gc["flow"].x = gc["flow"].x[:, :76]
                group.append(gc)
            input_dim = 76
        else:
            group = scaled_all
            input_dim = 99

        train_graphs = [group[j] for j in ids["train"]]
        order = np.random.RandomState(42).permutation(len(train_graphs))
        batches = [
            Batch.from_data_list([train_graphs[k] for k in order[b : b + BATCH_SIZE]])
            for b in range(0, len(train_graphs), BATCH_SIZE)
        ]
        mask = np.ones(sum(len(g["flow"].y) for g in batches), dtype=bool)
        n_batches = len(batches)
        optimizer_steps = CFG["epochs"] * n_batches
        logger.info(
            f"  {cid}: train_windows={len(train_graphs)} batches/epoch={n_batches} "
            f"optimizer_steps={optimizer_steps} input_dim={input_dim}"
        )

        preds_by_seed = {}
        runs_meta = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model, train_s = vm.train_gat(batches, mask, seed, CFG)
            param_count = int(sum(p.numel() for p in model.parameters()))
            model_path = run_dir / "raw" / "models" / f"{cid}_seed{seed}.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config_id": cid,
                    "variant": variant,
                    "width": width,
                    "history_steps": history_steps,
                    "feature_history_steps": feature_h,
                    "seed": seed,
                    "cfg": CFG,
                    "input_dim": input_dim,
                    "fit_scope": "train hosts 4,5,6 only; victim7/8 excluded",
                },
                model_path,
            )
            model_sha = sha256_file(model_path)

            preds = {}
            split_infer = {}
            for split in ("val", "test", "phase7"):
                graphs = [group[j] for j in ids[split]]
                t0 = time.perf_counter()
                probs = vm.predict_gat(model, graphs)
                inf_s = time.perf_counter() - t0
                probs = np.asarray(probs, dtype=np.float32)
                preds[split] = probs
                split_infer[split] = {
                    "inference_s": round(float(inf_s), 6),
                    "n_flows": int(len(probs)),
                    "n_windows": int(len(graphs)),
                }
                total_infer_s += float(inf_s)
                logger.info(
                    f"  {cid} seed={seed} {split}: flows={split_infer[split]['n_flows']} "
                    f"windows={split_infer[split]['n_windows']} infer={inf_s:.3f}s"
                )
            preds_by_seed[seed] = preds
            total_train_s += float(train_s)
            runs_meta.append(
                {
                    "seed": seed,
                    "train_seconds": round(float(train_s), 4),
                    "optimizer_steps": optimizer_steps,
                    "param_count": param_count,
                    "weights_sha256": state_dict_sha256(model),
                    "model_path": rel(model_path),
                    "model_sha256": model_sha,
                    "trained_at": now_iso(),
                    "note": "final-epoch weights; no early stopping; validation not used for selection",
                }
            )
            evaluations.append(
                {
                    "config_id": cid,
                    "variant": variant,
                    "width": width,
                    "history_steps": history_steps,
                    "seed": seed,
                    "evaluated_at": now_iso(),
                    "val": split_infer["val"],
                    "test_natural": split_infer["test"],
                    "test_phase7": split_infer["phase7"],
                    "test_evaluated_once": True,
                }
            )
            logger.info(f"  {cid} seed={seed}: trained in {train_s:.2f}s, params={param_count}")

        # assemble val raw frame and test raw frame for this config
        val_meta = pd.concat([entries[j]["meta"] for j in ids["val"]], ignore_index=True)
        val_frame = _raw_frame_from_meta(
            val_meta, {s: preds_by_seed[s]["val"] for s in SEEDS}, variant, width, history_steps, "val"
        )
        val_frame = val_frame.sort_values(["variant", "width", "history_steps", "capture", "window_start", "flow_idx"]).reset_index(drop=True)
        val_frames.append(val_frame)

        test_nat_meta = pd.concat([entries[j]["meta"] for j in ids["test"]], ignore_index=True)
        test_nat = _raw_frame_from_meta(
            test_nat_meta, {s: preds_by_seed[s]["test"] for s in SEEDS}, variant, width, history_steps, "test"
        )
        test_ph7_meta = pd.concat([entries[j]["meta"] for j in ids["phase7"]], ignore_index=True)
        test_ph7 = _raw_frame_from_meta(
            test_ph7_meta, {s: preds_by_seed[s]["phase7"] for s in SEEDS}, variant, width, history_steps, "test"
        )
        test_frame = pd.concat([test_nat, test_ph7], ignore_index=True)
        test_frame = test_frame.sort_values(
            ["variant", "width", "history_steps", "alignment", "capture", "window_start", "flow_idx"]
        ).reset_index(drop=True)
        test_frames.append(test_frame)

        training_configs.append(
            {
                "config_id": cid,
                "variant": variant,
                "width": width,
                "history_steps": history_steps,
                "feature_history_steps": feature_h,
                "feature_dataset": {"width": width, "history_steps": feature_h},
                "input_dim": input_dim,
                "train": ds["counts"]["train"],
                "val": ds["counts"]["val"],
                "test_natural": ds["counts"]["test"],
                "test_phase7": ds["counts"]["phase7"],
                "n_batches_per_epoch": n_batches,
                "batch_size": BATCH_SIZE,
                "epochs": CFG["epochs"],
                "optimizer_steps": optimizer_steps,
                "scaler_path": rel(scaler_path),
                "scaler_sha256": scaler_sha,
                "param_count": runs_meta[0]["param_count"],
                "runs": runs_meta,
                "config_wall_seconds": round(time.perf_counter() - cfg_t0, 4),
            }
        )
        logger.info(f"=== finished config {cid} in {time.perf_counter() - cfg_t0:.1f}s ===")

    val_raw = pd.concat(val_frames, ignore_index=True)
    test_raw = pd.concat(test_frames, ignore_index=True)
    val_path = run_dir / "raw" / "val_flow_predictions.csv"
    test_path = run_dir / "raw" / "test_flow_predictions.csv"
    write_csv(val_path, val_raw)
    write_csv(test_path, test_raw)
    logger.info(f"raw val rows={len(val_raw)} -> {rel(val_path)}; raw test rows={len(test_raw)} -> {rel(test_path)}")

    train_finished = now_iso()
    training_manifest = {
        "schema": "p1_4_training_manifest_v1",
        "created_at": now_iso(),
        "cfg": CFG,
        "batch_size": BATCH_SIZE,
        "epochs": CFG["epochs"],
        "seeds": list(SEEDS),
        "train_hosts": [4, 5, 6],
        "val_hosts": [7],
        "test_hosts": [8],
        "selection": "fixed final-epoch weights; no early stopping, no checkpoint selection, no test-based tuning; all 3 seeds retained",
        "loss_note": "vm.train_gat does not return epoch losses; fixed pre-registered budget is used",
        "datasets": dataset_manifest,
        "configs": training_configs,
        "total_train_seconds": round(total_train_s, 4),
        "total_optimizer_steps": int(sum(c["optimizer_steps"] * len(c["runs"]) for c in training_configs)),
        "train_started_at": train_started,
        "train_finished_at": train_finished,
        "weight_equality_checks": {
            "60s_h15_vs_h60_equal_weights": bool(
                all(
                    r1["weights_sha256"] == r2["weights_sha256"]
                    for r1, r2 in zip(
                        next(c for c in training_configs if c["config_id"] == "temporal_w60_h15")["runs"],
                        next(c for c in training_configs if c["config_id"] == "temporal_w60_h60")["runs"],
                    )
                )
            ),
            "note": "Training captures have <=11 non-empty 60s windows and <=40 15s windows; h15/h60/full features are identical on training data, so 60s h15 and h60 weights are expected identical. Test-time attack features are also identical (<15 windows); only victim8 normal_ext windows after step 15 differ in history-rule features.",
        },
        "notes": [
            "Each config fits an independent TargetNormalScaler on training hosts 4-6 only.",
            "Static reference configs reuse width-matched temporal features (history=60 dataset) and drop the 23 temporal dims to 76 inputs.",
            "60s fixed_seconds_900 (h15) and fixed_steps_60 (h60) are separately trained; 15s uses h60 for both rules.",
            "15s has 190 train graphs => 32 batches/epoch => 480 optimizer steps; 60s has 51 train graphs => 9 batches/epoch => 135 optimizer steps under fixed-epoch CFG.",
        ],
    }
    write_json(run_dir / "training_manifest.json", training_manifest)

    test_manifest = {
        "schema": "p1_4_test_manifest_v1",
        "created_at": now_iso(),
        "test_evaluated_once": True,
        "evaluation_order": "immediately after each seed's training: val (victim7 natural), test natural (victim8 attack+normal_ext), test phase7 (victim8 attack+normal_ext offset 7); each split evaluated once per seed",
        "tests_never_used_for_selection": True,
        "raw": {
            "val_flow_predictions.csv": {
                "path": rel(val_path),
                "sha256": sha256_file(val_path),
                "bytes": val_path.stat().st_size,
                "rows": int(len(val_raw)),
                "flows_note": "per-flow rows across all configs and seeds; val hosts victim7 only",
            },
            "test_flow_predictions.csv": {
                "path": rel(test_path),
                "sha256": sha256_file(test_path),
                "bytes": test_path.stat().st_size,
                "rows": int(len(test_raw)),
                "flows_note": "per-flow rows across all configs and seeds; victim8 attack + normal_ext; natural and phase7",
            },
        },
        "split_definitions": {
            "val": "host victim7 natural alignment (attack + normal)",
            "test_natural": "host victim8 natural alignment (attack + normal_ext)",
            "test_phase7": "host victim8 +7s phase offset (attack + normal_ext)",
            "event_truth": "victim8_attack reference labelled minutes",
            "false_alarms_primary": "victim8_normal_ext all windows",
        },
        "evaluations": evaluations,
        "total_inference_seconds_all_splits": round(float(total_infer_s), 6),
        "test_inference_note": "inference time is model forward (vm.predict_gat) inside this offline script; it excludes feature extraction, file I/O and any browser/display latency",
        "test_use": "test metrics computed after training; no test-set tuning, threshold selection, or seed dropping",
    }
    write_json(run_dir / "test_manifest.json", test_manifest)
    return training_manifest, test_manifest


# ---------------------------------------------------------------------------
# analysis from raw predictions (shared by run, --check and --recompute)
# ---------------------------------------------------------------------------
def load_raw_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("window_start", "window_end", "timestamp"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def probs_for(raw: pd.DataFrame, seed_key: str) -> np.ndarray:
    if seed_key == "ensemble":
        arr = np.stack(
            [
                raw[[f"seed{s}_p{c}" for c in range(4)]].to_numpy(dtype=np.float32)
                for s in SEEDS
            ],
            axis=0,
        )
        return np.mean(arr, axis=0).astype(np.float32)
    return raw[[f"seed{seed_key}_p{c}" for c in range(4)]].to_numpy(dtype=np.float32)


def flow_metrics(flows: pd.DataFrame) -> dict:
    y = flows["y"].to_numpy(dtype=int)
    pred = flows["pred"].to_numpy(dtype=int)
    labels = [0, 1, 2, 3]
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out = {
        "flow_macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "flow_accuracy": float((y == pred).mean()) if len(y) else float("nan"),
    }
    for c in range(4):
        slug = SLUGS[c]
        out[f"flow_recall_{slug}"] = float(rc[c])
        out[f"flow_precision_{slug}"] = float(pr[c])
        out[f"flow_f1_{slug}"] = float(f1[c])
        out[f"flow_support_{slug}"] = int(sup[c])
    return out


def make_window_df(flows: pd.DataFrame, events) -> pd.DataFrame:
    rows = []
    for (capture, wstart), sub in flows.groupby(["capture", "window_start"], sort=True):
        y = sub["y"].to_numpy(dtype=int)
        pred = sub["pred"].to_numpy(dtype=int)
        tc = np.bincount(y, minlength=4)
        pc = np.bincount(pred, minlength=4)
        wend = pd.Timestamp(sub["window_end"].iloc[0])
        ws = pd.Timestamp(wstart)
        alarm_classes = [CLASS_NAMES[c] for c in (1, 2, 3) if pc[c] > 0]
        true_attack_classes = [CLASS_NAMES[c] for c in (1, 2, 3) if tc[c] > 0]
        overlap_ids = [
            e["event_id"]
            for e in events
            if overlap_seconds(ws, wend, e["start"], e["end"]) > 0
        ]
        row = {
            "capture": str(capture),
            "window_start": ws,
            "window_end": wend,
            "n_flows": int(len(sub)),
            "true_alarm": bool(tc[1:].sum() > 0),
            "pred_alarm": bool(pc[1:].sum() > 0),
            "true_attack_classes": ";".join(true_attack_classes),
            "alarm_classes": ";".join(alarm_classes),
            "overlap_event_ids": ";".join(overlap_ids),
            "flow_accuracy": float((y == pred).mean()),
        }
        for c in range(4):
            row[f"true_{SLUGS[c]}"] = int(tc[c])
            row[f"pred_{SLUGS[c]}"] = int(pc[c])
        rows.append(row)
    cols = [
        "capture", "window_start", "window_end", "n_flows",
        "true_normal", "true_scan", "true_dos", "true_brute",
        "pred_normal", "pred_scan", "pred_dos", "pred_brute",
        "true_alarm", "pred_alarm", "true_attack_classes", "alarm_classes",
        "overlap_event_ids", "flow_accuracy",
    ]
    return pd.DataFrame(rows, columns=cols)


def annotate_windows(win: pd.DataFrame, match: dict):
    add = {}
    for alert_index, event_id in match["alert_to_event"].items():
        a = match["alerts"][alert_index]
        key = (str(a["capture"]), pd.Timestamp(a["window_start"]))
        add.setdefault(key, []).append(event_id)
    matched = []
    for r in win.itertuples(index=False):
        key = (str(r.capture), pd.Timestamp(r.window_start))
        matched.append(";".join(sorted(add.get(key, []))))
    return matched


def compute_fa_episodes(norm_win: pd.DataFrame):
    """Contiguous alarm windows (next.start == prev.end) merge into one episode."""
    w = norm_win.sort_values("window_start").reset_index(drop=True)
    episodes = []
    cur = []
    for r in w.itertuples(index=False):
        ws = pd.Timestamp(r.window_start)
        we = pd.Timestamp(r.window_end)
        if bool(r.pred_alarm):
            if cur and ws == cur[-1]["end"]:
                cur.append(
                    {
                        "start": cur[0]["start"], "end": we, "n_alarm_windows": cur[-1]["n_alarm_windows"] + 1,
                        "n_flows_in_alarm_windows": cur[-1]["n_flows_in_alarm_windows"] + int(r.n_flows),
                        "alarm_classes": sorted(set(cur[-1]["alarm_classes"] + str(r.alarm_classes).split(";")) - {""}),
                    }
                )
            else:
                if cur:
                    episodes.append(cur[-1])
                cur = [
                    {
                        "start": ws, "end": we, "n_alarm_windows": 1,
                        "n_flows_in_alarm_windows": int(r.n_flows),
                        "alarm_classes": [x for x in str(r.alarm_classes).split(";") if x],
                    }
                ]
        else:
            if cur:
                episodes.append(cur[-1])
                cur = []
    if cur:
        episodes.append(cur[-1])
    return episodes


def evaluate_cell(raw_test, raw_val, events, rules, variant, width, history_steps, history_rule, alignment, seed_key):
    """All metrics/windows/event hits for one (config, alignment, seed_key)."""
    flows = raw_test[
        (raw_test["variant"] == variant)
        & (raw_test["width"] == width)
        & (raw_test["history_steps"] == history_steps)
        & (raw_test["alignment"] == alignment)
    ].copy()
    if flows.empty:
        raise ValueError(f"no test rows for {variant} w{width} h{history_steps} {alignment} {seed_key}")
    flows = flows.sort_values(["capture", "window_start", "flow_idx"]).reset_index(drop=True)
    probs = probs_for(flows, seed_key)
    flows["pred"] = probs.argmax(axis=1).astype(int)
    grace = float(rules["matching"]["grace_seconds"])
    win = make_window_df(flows, events)
    alerts = make_alerts(win)
    match = match_events(events, alerts, grace)
    win["matched_event_ids"] = annotate_windows(win, match)

    # event-level rows
    event_rows = []
    for e in events:
        cls = int(e["class_id"])
        slug = SLUGS[cls]
        r = match["by_event"][e["event_id"]]
        part = flows[(flows["y"] == cls) & (flows["capture"] == "new_machine8_attack")]
        n_true = int(len(part))
        tp = int((part["pred"] == cls).sum()) if n_true else 0
        first_ts = pd.Timestamp(part["timestamp"].min()) if n_true else pd.NaT
        relevant = win[(win["capture"] == "new_machine8_attack") & (win[f"true_{slug}"] > 0)]
        hit_windows = relevant[relevant[f"pred_{slug}"] > 0]
        if r["hit"]:
            a = r["alert"]
            latency = float(r["latency_s"])
            legacy = (
                float((pd.Timestamp(a["window_end"]) - first_ts).total_seconds())
                if not pd.isna(first_ts)
                else float("nan")
            )
            mws, mwe, ov = fmt_ts(a["window_start"]), fmt_ts(a["window_end"]), float(r["overlap_s"])
        else:
            latency = legacy = float("nan")
            mws = mwe = ""
            ov = float("nan")
        event_rows.append(
            {
                "variant": variant,
                "width": int(width),
                "history_steps": int(history_steps),
                "history_rule": history_rule,
                "alignment": alignment,
                "seed": seed_key,
                "event_id": e["event_id"],
                "class_id": cls,
                "class_name": e["class_name"],
                "event_start": fmt_ts(e["start"]),
                "event_end": fmt_ts(e["end"]),
                "event_duration_s": int(e["duration_s"]),
                "hit": bool(r["hit"]),
                "matched_window_start": mws,
                "matched_window_end": mwe,
                "overlap_s": ov,
                "latency_s": latency,
                "legacy_latency_s": legacy,
                "first_labeled_flow_ts": fmt_ts(first_ts) if not pd.isna(first_ts) else "",
                "n_true_flows": n_true,
                "n_true_flows_pred_class": tp,
                "flow_recall": (float(tp / n_true) if n_true else float("nan")),
                "relevant_windows": int(len(relevant)),
                "hit_windows": int(len(hit_windows)),
            }
        )

    # per-seed metrics
    fm = flow_metrics(flows)
    val_flows = raw_val[
        (raw_val["variant"] == variant)
        & (raw_val["width"] == width)
        & (raw_val["history_steps"] == history_steps)
    ].copy()
    val_flows = val_flows.sort_values(["capture", "window_start", "flow_idx"]).reset_index(drop=True)
    val_flows["pred"] = probs_for(val_flows, seed_key).argmax(axis=1).astype(int)
    vmets = flow_metrics(val_flows)
    val_windows = int(val_flows.groupby(["capture", "window_start"]).ngroups)

    atk_win = win[win["capture"] == "new_machine8_attack"]
    norm_win = win[win["capture"] == "new_machine8_normal_ext"]
    norm_flows = flows[flows["capture"] == "new_machine8_normal_ext"]
    episodes = compute_fa_episodes(norm_win)
    exposure_h = len(norm_win) * width / 3600.0
    fa_windows = int(norm_win["pred_alarm"].sum())
    fa_eps = len(episodes)
    atk_normal = atk_win[~atk_win["true_alarm"]]
    event_hits = int(sum(1 for r in event_rows if r["hit"]))
    hit_lats = [r["latency_s"] for r in event_rows if r["hit"]]
    hit_legacy = [r["legacy_latency_s"] for r in event_rows if r["hit"] and not pd.isna(r["legacy_latency_s"])]
    row = {
        "variant": variant,
        "width": int(width),
        "history_steps": int(history_steps),
        "history_rule": history_rule,
        "alignment": alignment,
        "seed": seed_key,
        "n_flows": int(len(flows)),
        "n_windows": int(len(win)),
        "attack_windows": int((atk_win["true_alarm"]).sum()),
        "normal_ext_windows": int(len(norm_win)),
        "attack_capture_normal_windows": int(len(atk_normal)),
        "event_total": int(len(events)),
        "event_hits": event_hits,
        "event_recall": float(event_hits / len(events)),
        "matched_event_ids": ";".join(r["event_id"] for r in event_rows if r["hit"]),
        "event_latency_mean_s": float(np.mean(hit_lats)) if hit_lats else float("nan"),
        "event_legacy_latency_mean_s": float(np.mean(hit_legacy)) if hit_legacy else float("nan"),
        "false_alarm_windows_normal_ext": fa_windows,
        "false_alarm_window_rate": float(fa_windows / len(norm_win)) if len(norm_win) else float("nan"),
        "false_alarm_episodes_normal_ext": int(fa_eps),
        "normal_ext_exposure_hours": float(exposure_h),
        "false_alarm_episodes_per_hour": (float(fa_eps / exposure_h) if exposure_h > 0 else float("nan")),
        "normal_ext_flow_false_alarm_rate": float((norm_flows["pred"] != 0).mean()) if len(norm_flows) else float("nan"),
        "normal_ext_predicted_attack_flows": int((norm_flows["pred"] != 0).sum()),
        "normal_ext_pred_scan_flows": int((norm_flows["pred"] == 1).sum()),
        "normal_ext_pred_dos_flows": int((norm_flows["pred"] == 2).sum()),
        "normal_ext_pred_brute_flows": int((norm_flows["pred"] == 3).sum()),
        "false_alarm_windows_attack_capture_normal": int(atk_normal["pred_alarm"].sum()),
        "attack_capture_normal_window_rate": (
            float(atk_normal["pred_alarm"].mean()) if len(atk_normal) else float("nan")
        ),
        "val_flows": int(len(val_flows)),
        "val_windows": val_windows,
        "val_flow_macro_f1": vmets["flow_macro_f1"],
        "val_flow_accuracy": vmets["flow_accuracy"],
    }
    row.update(fm)
    win_out = win.copy()
    for c in ("window_start", "window_end"):
        win_out[c] = fmt_ts_series(win_out[c])
    win_out.insert(0, "history_steps", int(history_steps))
    win_out.insert(0, "width", int(width))
    win_out.insert(0, "variant", variant)
    win_out.insert(0, "history_rule", history_rule)
    win_out.insert(1, "alignment", alignment)
    win_out.insert(2, "seed", seed_key)
    return {"per_seed": row, "windows": win_out, "event_rows": event_rows, "episodes": episodes}


def _stat(values: dict, direction: str):
    finite = {}
    for k, v in values.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isnan(f):
            finite[k] = f
    ens = values.get("ensemble", float("nan"))
    try:
        ens = float(ens)
    except (TypeError, ValueError):
        ens = float("nan")
    if not finite:
        return {
            "mean": float("nan"), "std": float("nan"), "worst": float("nan"),
            "worst_seed": "", "ensemble": ens,
            "seed_values": ";".join(f"{s}={values.get(str(s), float('nan')):.6g}" for s in SEEDS),
        }
    vals = [finite[str(s)] for s in SEEDS if str(s) in finite]
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) >= 2 else float("nan")
    if direction == "higher":
        worst = float(min(vals))
    elif direction == "lower":
        worst = float(max(vals))
    else:
        worst = float("nan")
    worst_seed = ""
    if not math.isnan(worst):
        for s in SEEDS:
            if str(s) in finite and finite[str(s)] == worst:
                worst_seed = str(s)
                break
    return {
        "mean": mean,
        "std": std,
        "worst": worst,
        "worst_seed": worst_seed,
        "ensemble": ens,
        "seed_values": ";".join(
            f"{s}={finite[str(s)]:.6g}" if str(s) in finite else f"{s}=nan" for s in SEEDS
        ),
    }


def aggregate_per_seed(per_seed: pd.DataFrame, keys, metrics, directions):
    rows = []
    for key, sub in per_seed.groupby(keys, sort=True):
        key_d = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for metric in metrics:
            vals = {str(r.seed): getattr(r, metric) for r in sub.itertuples(index=False)}
            st = _stat(vals, directions.get(metric, "higher"))
            rows.append({**key_d, "metric": metric, "direction": directions.get(metric, "higher"), **st, "n_seeds": len(SEEDS)})
    return pd.DataFrame(rows)


def build_paired_tables(per_seed_rows, event_rows_by_cell, cells, rules):
    """Pair 15s and 60s per event/seed/rule/alignment; latencies only for common hits."""
    paired_rows = []
    summary_rows = []
    ev_meta = {}
    for cell in cells.values():
        for er in cell["event_rows"]:
            ev_meta[er["event_id"]] = (er["class_id"], er["class_name"], er["event_start"], er["event_end"])

    for rule in RULES:
        for alignment in ("natural", "phase7"):
            for variant in ("temporal", "static"):
                short_hs = rule_history_steps(variant, 15, rule)
                long_hs = rule_history_steps(variant, 60, rule)
                for seed_key in SEED_KEYS:
                    sc = cells[(variant, 15, short_hs, alignment, seed_key)]
                    lc = cells[(variant, 60, long_hs, alignment, seed_key)]
                    s_ev = {r["event_id"]: r for r in sc["event_rows"]}
                    l_ev = {r["event_id"]: r for r in lc["event_rows"]}
                    statuses = []
                    diffs = []
                    short_common, long_common = [], []
                    common_ids = []
                    for event_id in sorted(s_ev, key=lambda x: ev_meta[x][2]):
                        s = s_ev[event_id]
                        l = l_ev[event_id]
                        sh = bool(s["hit"])
                        lh = bool(l["hit"])
                        if sh and lh:
                            status = "common_hit"
                            diff = float(s["latency_s"] - l["latency_s"])
                            diffs.append(diff)
                            short_common.append(float(s["latency_s"]))
                            long_common.append(float(l["latency_s"]))
                            common_ids.append(event_id)
                            legacy_diff = (
                                float(s["legacy_latency_s"] - l["legacy_latency_s"])
                                if not pd.isna(s["legacy_latency_s"]) and not pd.isna(l["legacy_latency_s"])
                                else float("nan")
                            )
                        elif sh:
                            status = "short_only"
                            diff = float("nan")
                            legacy_diff = float("nan")
                        elif lh:
                            status = "long_only"
                            diff = float("nan")
                            legacy_diff = float("nan")
                        else:
                            status = "both_miss"
                            diff = float("nan")
                            legacy_diff = float("nan")
                        statuses.append(status)
                        cls, cname, estart, eend = ev_meta[event_id]
                        paired_rows.append(
                            {
                                "history_rule": rule,
                                "alignment": alignment,
                                "variant": variant,
                                "seed": seed_key,
                                "event_id": event_id,
                                "class_id": cls,
                                "class_name": cname,
                                "event_start": estart,
                                "event_end": eend,
                                "short_width": 15,
                                "long_width": 60,
                                "short_hit": sh,
                                "long_hit": lh,
                                "pairing": status,
                                "short_latency_s": float(s["latency_s"]) if sh else float("nan"),
                                "long_latency_s": float(l["latency_s"]) if lh else float("nan"),
                                "latency_diff_s": diff,
                                "short_legacy_latency_s": float(s["legacy_latency_s"]) if sh else float("nan"),
                                "long_legacy_latency_s": float(l["legacy_latency_s"]) if lh else float("nan"),
                                "legacy_latency_diff_s": legacy_diff,
                                "short_flow_recall": float(s["flow_recall"]),
                                "long_flow_recall": float(l["flow_recall"]),
                                "short_matched_window_start": s["matched_window_start"],
                                "short_matched_window_end": s["matched_window_end"],
                                "long_matched_window_start": l["matched_window_start"],
                                "long_matched_window_end": l["matched_window_end"],
                                "note": "" if status == "common_hit" else "latency diff only for common hits",
                            }
                        )
                    counts = {k: sum(1 for x in statuses if x == k) for k in ("common_hit", "short_only", "long_only", "both_miss")}
                    diff_arr = np.asarray(diffs, dtype=float)
                    summary_rows.append(
                        {
                            "history_rule": rule,
                            "alignment": alignment,
                            "variant": variant,
                            "seed": seed_key,
                            "n_events": len(statuses),
                            "common_hits": counts["common_hit"],
                            "short_only": counts["short_only"],
                            "long_only": counts["long_only"],
                            "both_miss": counts["both_miss"],
                            "short_event_hits": int(sum(1 for r in sc["event_rows"] if r["hit"])),
                            "long_event_hits": int(sum(1 for r in lc["event_rows"] if r["hit"])),
                            "short_full_recall": float(sum(1 for r in sc["event_rows"] if r["hit"]) / len(sc["event_rows"])),
                            "long_full_recall": float(sum(1 for r in lc["event_rows"] if r["hit"]) / len(lc["event_rows"])),
                            "common_event_ids": ";".join(common_ids),
                            "short_hit_event_ids": ";".join(r["event_id"] for r in sc["event_rows"] if r["hit"]),
                            "long_hit_event_ids": ";".join(r["event_id"] for r in lc["event_rows"] if r["hit"]),
                            "paired_latency_diff_mean_s": float(diff_arr.mean()) if len(diff_arr) else float("nan"),
                            "paired_latency_diff_std_s": float(diff_arr.std(ddof=1)) if len(diff_arr) >= 2 else float("nan"),
                            "paired_latency_diff_min_s": float(diff_arr.min()) if len(diff_arr) else float("nan"),
                            "paired_latency_diff_max_s": float(diff_arr.max()) if len(diff_arr) else float("nan"),
                            "short_common_latency_mean_s": float(np.mean(short_common)) if short_common else float("nan"),
                            "long_common_latency_mean_s": float(np.mean(long_common)) if long_common else float("nan"),
                        }
                    )
    return pd.DataFrame(paired_rows), pd.DataFrame(summary_rows)


def build_false_alarm_tables(window_df: pd.DataFrame):
    """Primary false alarms on normal_ext; secondary attack-capture all-normal windows."""
    fa_rows = []
    ep_rows = []
    keys = ["variant", "width", "history_steps", "history_rule", "alignment", "seed"]
    fa_windows = window_df[(~window_df["true_alarm"]) & (window_df["pred_alarm"])].copy()
    for r in fa_windows.sort_values(keys + ["capture", "window_start"]).itertuples(index=False):
        fa_rows.append(
            {
                "variant": r.variant,
                "width": int(r.width),
                "history_steps": int(r.history_steps),
                "history_rule": r.history_rule,
                "alignment": r.alignment,
                "seed": r.seed,
                "capture": r.capture,
                "scope": "primary_normal_ext" if r.capture == "new_machine8_normal_ext" else "secondary_attack_capture_normal",
                "window_start": r.window_start,
                "window_end": r.window_end,
                "n_flows": int(r.n_flows),
                "pred_scan": int(r.pred_scan),
                "pred_dos": int(r.pred_dos),
                "pred_brute": int(r.pred_brute),
                "alarm_classes": r.alarm_classes,
            }
        )
    fa_cols = [
        "variant", "width", "history_steps", "history_rule", "alignment", "seed",
        "capture", "scope", "window_start", "window_end", "n_flows",
        "pred_scan", "pred_dos", "pred_brute", "alarm_classes",
    ]
    fa_df = pd.DataFrame(fa_rows, columns=fa_cols)
    norm = window_df[window_df["capture"] == "new_machine8_normal_ext"].copy()
    norm["window_start_ts"] = pd.to_datetime(norm["window_start"])
    norm["window_end_ts"] = pd.to_datetime(norm["window_end"])
    for key, sub in norm.groupby(keys, sort=True):
        key_d = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        w = sub.sort_values("window_start_ts").reset_index(drop=True)
        w = w.drop(columns=["window_start", "window_end"]).rename(
            columns={"window_start_ts": "window_start", "window_end_ts": "window_end"}
        )
        eps = compute_fa_episodes(w)
        for idx, ep in enumerate(eps, start=1):
            ep_rows.append(
                {
                    **key_d,
                    "episode_index": idx,
                    "capture": "new_machine8_normal_ext",
                    "start": fmt_ts(ep["start"]),
                    "end": fmt_ts(ep["end"]),
                    "n_alarm_windows": int(ep["n_alarm_windows"]),
                    "n_flows_in_alarm_windows": int(ep["n_flows_in_alarm_windows"]),
                    "alarm_classes": ";".join(sorted(ep["alarm_classes"])),
                }
            )
    ep_cols = [
        "variant", "width", "history_steps", "history_rule", "alignment", "seed",
        "episode_index", "capture", "start", "end", "n_alarm_windows",
        "n_flows_in_alarm_windows", "alarm_classes",
    ]
    return fa_df, pd.DataFrame(ep_rows, columns=ep_cols)


SHORT_LONG_METRICS = [
    "event_recall", "flow_macro_f1", "false_alarm_episodes_per_hour",
    "false_alarm_episodes_normal_ext", "false_alarm_windows_normal_ext",
    "normal_ext_flow_false_alarm_rate", "val_flow_macro_f1", "event_latency_mean_s",
]


def _seed_sort(df: pd.DataFrame, cols):
    d = df.copy()
    rank = {"42": 0, "2027": 1, "3407": 2, "ensemble": 3}
    if "seed" in d.columns:
        d["_seed_order"] = d["seed"].astype(str).map(rank).fillna(99)
    sort_cols = []
    for c in cols:
        if c == "seed":
            sort_cols += ["_seed_order", "seed"]
        else:
            sort_cols.append(c)
    d = d.sort_values(sort_cols).reset_index(drop=True)
    if "_seed_order" in d.columns:
        d = d.drop(columns=["_seed_order"])
    return d


def build_comparison(aggregate_df: pd.DataFrame, paired_aggregate_df: pd.DataFrame):
    agg_lookup = {
        (r.variant, int(r.width), int(r.history_steps), r.history_rule, r.alignment, r.metric): r
        for r in aggregate_df.itertuples(index=False)
    }
    paired_lookup = {
        (r.history_rule, r.alignment, r.variant, r.metric): r
        for r in paired_aggregate_df.itertuples(index=False)
    }

    def entry(r):
        return {
            "mean": float(r.mean), "std": float(r.std), "worst": float(r.worst),
            "worst_seed": str(r.worst_seed), "ensemble": float(r.ensemble),
        }

    comparison = []
    for rule in RULES:
        for alignment in ("natural", "phase7"):
            for variant in ("temporal", "static"):
                c = {"history_rule": rule, "alignment": alignment, "variant": variant, "n_events": 3}
                for side, width in (("short", 15), ("long", 60)):
                    hs = rule_history_steps(variant, width, rule)
                    c[side] = {"width": width, "history_steps": hs}
                    for metric in SHORT_LONG_METRICS:
                        c[side][metric] = entry(agg_lookup[(variant, width, hs, rule, alignment, metric)])
                c["paired"] = {}
                for metric in PAIRED_AGG_METRICS:
                    c["paired"][metric] = entry(paired_lookup[(rule, alignment, variant, metric)])
                comparison.append(c)
    return comparison


def decision_for(comparison, rules):
    strata = []
    for c in comparison:
        if c["variant"] != "temporal":
            continue
        s, l, p = c["short"], c["long"], c["paired"]
        srec = s["event_recall"]["mean"]
        lrec = l["event_recall"]["mean"]
        sfae = s["false_alarm_episodes_per_hour"]["mean"]
        lfae = l["false_alarm_episodes_per_hour"]["mean"]
        sfaw = s["false_alarm_windows_normal_ext"]["mean"]
        lfaw = l["false_alarm_windows_normal_ext"]["mean"]
        sfar = s["normal_ext_flow_false_alarm_rate"]["mean"]
        lfar = l["normal_ext_flow_false_alarm_rate"]["mean"]
        diff = p["paired_latency_diff_mean_s"]["mean"]
        common = p["common_hits"]["mean"]
        vals = [srec, lrec, sfae, lfae, sfaw, lfaw, sfar, lfar, diff, common]
        if any(pd.isna(v) for v in vals):
            label = "mixed_or_no_clear_advantage"
        elif common <= 0:
            label = "insufficient_common_hits"
        else:
            short_ok = (srec >= lrec) and (sfae <= lfae) and (sfaw <= lfaw) and (sfar <= lfar) and (diff <= 0)
            short_strict = (srec > lrec) or (sfae < lfae) or (sfaw < lfaw) or (sfar < lfar) or (diff < 0)
            long_ok = (lrec >= srec) and (lfae <= sfae) and (lfaw <= sfaw) and (lfar <= sfar) and (diff >= 0)
            long_strict = (lrec > srec) or (lfae < sfae) or (lfaw < sfaw) or (lfar < sfar) or (diff > 0)
            if short_ok and short_strict:
                label = "15s_advantage"
            elif long_ok and long_strict:
                label = "60s_advantage"
            else:
                label = "mixed_or_no_clear_advantage"
        strata.append(
            {
                "history_rule": c["history_rule"],
                "alignment": c["alignment"],
                "label": label,
                "short_event_recall_mean": float(srec),
                "long_event_recall_mean": float(lrec),
                "short_false_alarm_episodes_per_hour_mean": float(sfae),
                "long_false_alarm_episodes_per_hour_mean": float(lfae),
                "short_false_alarm_windows_mean": float(sfaw),
                "long_false_alarm_windows_mean": float(lfaw),
                "short_normal_ext_flow_false_alarm_rate_mean": float(sfar),
                "long_normal_ext_flow_false_alarm_rate_mean": float(lfar),
                "paired_latency_diff_mean_s": float(diff),
                "common_hits_mean": float(common),
            }
        )
    labels = [x["label"] for x in strata]
    if labels and all(x == "15s_advantage" for x in labels):
        overall = "15s_advantage"
    elif labels and all(x == "60s_advantage" for x in labels):
        overall = "60s_advantage"
    elif labels and all(x == "insufficient_common_hits" for x in labels):
        overall = "insufficient_common_hits"
    else:
        overall = "mixed_or_no_clear_advantage"
    return {
        "overall": overall,
        "by_stratum": strata,
        "descriptive_only": True,
        "rule": rules["decision_rule"],
        "note": "Labels are descriptive summaries of 3 seeds and 3 single-capture events, not significance tests.",
    }


def resource_tables(training_manifest, test_manifest):
    ev = {(e["config_id"], int(e["seed"])): e for e in test_manifest["evaluations"]}
    rows = []
    for c in training_manifest["configs"]:
        for run in c["runs"]:
            e = ev[(c["config_id"], int(run["seed"]))]
            rows.append(
                {
                    "config_id": c["config_id"],
                    "variant": c["variant"],
                    "width": int(c["width"]),
                    "history_steps": int(c["history_steps"]),
                    "seed": int(run["seed"]),
                    "train_seconds": float(run["train_seconds"]),
                    "optimizer_steps": int(run["optimizer_steps"]),
                    "param_count": int(run["param_count"]),
                    "n_train_windows": int(c["train"]["windows"]),
                    "n_train_flows": int(c["train"]["flows"]),
                    "n_val_windows": int(c["val"]["windows"]),
                    "n_val_flows": int(c["val"]["flows"]),
                    "n_test_natural_windows": int(c["test_natural"]["windows"]),
                    "n_test_natural_flows": int(c["test_natural"]["flows"]),
                    "n_test_phase7_windows": int(c["test_phase7"]["windows"]),
                    "n_test_phase7_flows": int(c["test_phase7"]["flows"]),
                    "val_inference_s": float(e["val"]["inference_s"]),
                    "test_natural_inference_s": float(e["test_natural"]["inference_s"]),
                    "test_phase7_inference_s": float(e["test_phase7"]["inference_s"]),
                    "model_sha256": run["model_sha256"],
                }
            )
    df = pd.DataFrame(rows)
    per_config = []
    for c in training_manifest["configs"]:
        sub = df[df["config_id"] == c["config_id"]]
        per_config.append(
            {
                "config_id": c["config_id"],
                "variant": c["variant"],
                "width": int(c["width"]),
                "history_steps": int(c["history_steps"]),
                "train_windows": int(c["train"]["windows"]),
                "train_flows": int(c["train"]["flows"]),
                "val_windows": int(c["val"]["windows"]),
                "val_flows": int(c["val"]["flows"]),
                "test_natural_windows": int(c["test_natural"]["windows"]),
                "test_natural_flows": int(c["test_natural"]["flows"]),
                "test_phase7_windows": int(c["test_phase7"]["windows"]),
                "test_phase7_flows": int(c["test_phase7"]["flows"]),
                "batches_per_epoch": int(c["n_batches_per_epoch"]),
                "epochs": int(c["epochs"]),
                "optimizer_steps": int(c["optimizer_steps"]),
                "param_count": int(c["param_count"]),
                "train_seconds_mean": round(float(sub["train_seconds"].mean()), 4),
                "train_seconds_total": round(float(sub["train_seconds"].sum()), 4),
                "val_inference_s_mean": round(float(sub["val_inference_s"].mean()), 6),
                "test_natural_inference_s_mean": round(float(sub["test_natural_inference_s"].mean()), 6),
                "test_phase7_inference_s_mean": round(float(sub["test_phase7_inference_s"].mean()), 6),
                "test_natural_ms_per_flow_mean": round(float((sub["test_natural_inference_s"] / sub["n_test_natural_flows"] * 1000).mean()), 6),
                "test_phase7_ms_per_flow_mean": round(float((sub["test_phase7_inference_s"] / sub["n_test_phase7_flows"] * 1000).mean()), 6),
            }
        )
    summary = {
        "total_train_seconds": round(float(df["train_seconds"].sum()), 4),
        "total_train_minutes": round(float(df["train_seconds"].sum()) / 60.0, 3),
        "total_optimizer_steps": int(df["optimizer_steps"].sum()),
        "total_inference_seconds_all_splits": round(
            float(df[["val_inference_s", "test_natural_inference_s", "test_phase7_inference_s"]].sum().sum()), 6
        ),
        "per_config": per_config,
        "note": "Training time is vm.train_gat wall time (CPU, torch threads fixed); inference time is model forward only (vm.predict_gat) and is not browser/end-to-end latency. 15s is trained on more graphs and therefore receives 480 vs 135 optimizer updates under the fixed-epoch CFG budget.",
    }
    return df, summary


def _events_summary(events_df: pd.DataFrame):
    return [
        {
            "event_id": str(r.event_id), "event_index": int(r.event_index),
            "class_id": int(r.class_id), "class_name": str(r.class_name),
            "start": str(r.start), "end": str(r.end), "duration_s": int(r.duration_s),
            "n_reference_flows": int(r.n_reference_flows),
        }
        for r in events_df.itertuples(index=False)
    ]


def build_summary(protocol, rules, events_df, comparison, decision, resource_summary,
                  protocol_sha, rules_sha, event_truth_sha):
    return {
        "schema": "p1_4_summary_v1",
        "run_id": protocol["run_id"],
        "protocol_sha256": protocol_sha,
        "matching_rules_sha256": rules_sha,
        "event_truth_sha256": event_truth_sha,
        "scope": "Offline cache replay; paired 15s vs 60s under two history rules; no browser/end-to-end latency.",
        "events": _events_summary(events_df),
        "decision": decision,
        "comparison": comparison,
        "resource": resource_summary,
        "caveats": protocol["caveats"],
    }


def render_decision_md(summary, run_dir: Path) -> str:
    comp = summary["comparison"]
    temporal = [c for c in comp if c["variant"] == "temporal"]
    static = [c for c in comp if c["variant"] == "static"]
    lines = []
    lines.append("# P1-4 paired 15s vs 60s — summary and decision")
    lines.append("")
    lines.append(f"- run_id: `{summary['run_id']}`")
    lines.append(f"- scope: {summary['scope']}")
    lines.append("- this file is generated deterministically from raw predictions + matching rules; see AUDIT.md for commands")
    lines.append("")
    lines.append("## Event truth (victim8 attack reference labelled minutes)")
    lines.append("")
    lines.append("| event_id | class | start | end | duration_s | ref flows |")
    lines.append("|---|---|---|---|---:|---:|")
    for e in summary["events"]:
        lines.append(f"| {e['event_id']} | {e['class_name']} | {e['start']} | {e['end']} | {e['duration_s']} | {e['n_reference_flows']} |")
    lines.append("")
    lines.append("Merge rule: consecutive labelled minutes with same y merge; adjacent different-class minutes and gaps stay separate; grace=0. Each (window,class) alert matches at most one event; one event matches at most one alert.")
    lines.append("")
    lines.append("## Pre-registered temporal comparison (mean over seeds 42/2027/3407; sample std; worst seed)")
    lines.append("")
    lines.append("| history_rule | alignment | short 15s recall (mean±std, worst) | long 60s recall (mean±std, worst) | short flow macro-F1 (mean±std) | long flow macro-F1 (mean±std) | FA windows short/long (mean) | FA episodes/h short/long (mean) | paired common/short-only/long-only/both-miss (mean) | paired latency diff s mean (short−long) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in temporal:
        s, l, p = c["short"], c["long"], c["paired"]
        rec_s = f"{s['event_recall']['mean']:.3f}±{s['event_recall']['std']:.3f} ({s['event_recall']['worst']:.3f})"
        rec_l = f"{l['event_recall']['mean']:.3f}±{l['event_recall']['std']:.3f} ({l['event_recall']['worst']:.3f})"
        f1_s = f"{s['flow_macro_f1']['mean']:.4f}±{s['flow_macro_f1']['std']:.4f}"
        f1_l = f"{l['flow_macro_f1']['mean']:.4f}±{l['flow_macro_f1']['std']:.4f}"
        fa_win = f"{s['false_alarm_windows_normal_ext']['mean']:.2f}/{l['false_alarm_windows_normal_ext']['mean']:.2f}"
        fa_hr = f"{s['false_alarm_episodes_per_hour']['mean']:.2f}/{l['false_alarm_episodes_per_hour']['mean']:.2f}"
        paired_counts = "/".join(f"{p[k]['mean']:.2f}" for k in ("common_hits", "short_only", "long_only", "both_miss"))
        diffm = f"{p['paired_latency_diff_mean_s']['mean']:.1f}" if not pd.isna(p['paired_latency_diff_mean_s']['mean']) else "NA"
        lines.append(f"| {c['history_rule']} | {c['alignment']} | {rec_s} | {rec_l} | {f1_s} | {f1_l} | {fa_win} | {fa_hr} | {paired_counts} | {diffm} |")
    lines.append("")
    lines.append("Event recall is event-level full recall (matched events / 3). Flow macro-F1 is over combined victim8 attack+normal_ext flows. FA = false-alarm windows/episodes on victim8_normal_ext (primary); episodes/h uses non-empty normal_ext exposure hours. Paired latency difference is defined ONLY for common hits and is offline `matched_window_end - event_start`, short minus long (negative = 15s earlier window end).")
    lines.append("")
    lines.append("Per-event paired details are in `paired_events.csv` (common_hit / short_only / long_only / both_miss; latency columns only meaningful for the stated cases); per-seed metrics in `per_seed.csv`; aggregates in `aggregate.csv` and `paired_aggregate.csv`; per-window predictions in `window_comparison.csv`; per-width event hits in `event_hits.csv`.")
    lines.append("")
    if static:
        lines.append("### Static (history-independent) reference")
        lines.append("")
        lines.append("| history_rule | alignment | short flow macro-F1 (mean) | long flow macro-F1 (mean) | short recall (mean) | long recall (mean) | FA windows short/long (mean) |")
        lines.append("|---|---|---:|---:|---:|---:|---|")
        for c in static:
            s, l = c["short"], c["long"]
            lines.append(
                f"| {c['history_rule']} | {c['alignment']} | {s['flow_macro_f1']['mean']:.4f} | {l['flow_macro_f1']['mean']:.4f} | "
                f"{s['event_recall']['mean']:.3f} | {l['event_recall']['mean']:.3f} | "
                f"{s['false_alarm_windows_normal_ext']['mean']:.2f}/{l['false_alarm_windows_normal_ext']['mean']:.2f} |"
            )
        lines.append("")
        lines.append("Static rows are a reference only; the static model is history-independent and is reused under both history rules.")
        lines.append("")
    lines.append("## Decision (pre-registered descriptive rule)")
    lines.append("")
    lines.append(f"**Overall label: `{summary['decision']['overall']}`**")
    lines.append("")
    lines.append("| history_rule | alignment | label | short recall mean | long recall mean | FA eps/h short | FA eps/h long | common hits mean | latency diff mean s |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for x in summary["decision"]["by_stratum"]:
        lines.append(
            f"| {x['history_rule']} | {x['alignment']} | `{x['label']}` | {x['short_event_recall_mean']:.3f} | {x['long_event_recall_mean']:.3f} | "
            f"{x['short_false_alarm_episodes_per_hour_mean']:.2f} | {x['long_false_alarm_episodes_per_hour_mean']:.2f} | "
            f"{x['common_hits_mean']:.2f} | {x['paired_latency_diff_mean_s']:.1f} |"
        )
    lines.append("")
    lines.append(summary["decision"]["note"])
    lines.append("")
    lines.append("Decision rule: 15s_advantage requires (per stratum) short event recall >= long, short FA episodes/hour, FA windows and normal_ext flow FA rate <= long, mean paired latency difference <= 0, at least one common hit, and at least one strict improvement; 60s_advantage is symmetric; otherwise mixed. Overall requires the same label in all temporal strata. This is descriptive, not a significance test.")
    lines.append("")
    lines.append("## Resource cost")
    lines.append("")
    res = summary["resource"]
    lines.append(f"- Total training time (15 model-seed runs): **{res['total_train_seconds']:.1f} s** ({res['total_train_minutes']:.2f} min), CPU torch threads fixed.")
    lines.append(f"- Total optimizer steps across runs: **{res['total_optimizer_steps']}**")
    lines.append(f"- Total model-forward inference time (val+test natural+phase7, all seeds): **{res['total_inference_seconds_all_splits']:.3f} s** (offline; not browser latency)")
    lines.append("")
    lines.append("| config | width | history_steps | train win/flows | test nat win/flows | test ph7 win/flows | batches/epoch | optimizer steps | train s mean | test nat ms/flow |")
    lines.append("|---|---:|---:|---|---|---|---:|---:|---:|---:|")
    for c in res["per_config"]:
        lines.append(
            f"| {c['config_id']} | {c['width']} | {c['history_steps']} | {c['train_windows']}/{c['train_flows']} | "
            f"{c['test_natural_windows']}/{c['test_natural_flows']} | {c['test_phase7_windows']}/{c['test_phase7_flows']} | "
            f"{c['batches_per_epoch']} | {c['optimizer_steps']} | {c['train_seconds_mean']:.1f} | {c['test_natural_ms_per_flow_mean']:.4f} |"
        )
    lines.append("")
    lines.append("15s trains on 190 graphs (32 batches/epoch, 480 updates) vs 60s on 51 graphs (9 batches/epoch, 135 updates) under the fixed-epoch CFG budget; this update-step difference is a resource/optimization confound inherent to the original protocol.")
    lines.append("")
    lines.append("## Caveats / scope limits")
    lines.append("")
    for i, c in enumerate(summary["caveats"], start=1):
        lines.append(f"{i}. {c}")
    lines.append("")
    lines.append("## Audit")
    lines.append("")
    lines.append(f"- raw per-flow predictions: `{rel(run_dir)}/raw/test_flow_predictions.csv` and `{rel(run_dir)}/raw/val_flow_predictions.csv`")
    lines.append(f"- read-only recomputation: `.venv/bin/python -B scripts/_p1_4_paired.py --check --run-dir {rel(run_dir)}`")
    lines.append("- all derived tables are regenerated from raw predictions + event_truth.csv + matching_rules.json; see AUDIT.md.")
    lines.append("")
    return "\n".join(lines)


def analyze_run(run_dir: Path, protocol, rules, events_df, training_manifest, test_manifest,
                raw_test=None, raw_val=None):
    events = event_list_from_frame(events_df)
    if raw_test is None:
        raw_test = load_raw_predictions(run_dir / "raw" / "test_flow_predictions.csv")
    if raw_val is None:
        raw_val = load_raw_predictions(run_dir / "raw" / "val_flow_predictions.csv")
    cells = {}

    def get_cell(variant, width, hs, alignment, seed_key):
        key = (variant, int(width), int(hs), alignment, seed_key)
        if key not in cells:
            cells[key] = evaluate_cell(
                raw_test, raw_val, events, rules, variant, int(width), int(hs), "", alignment, seed_key
            )
        return cells[key]

    per_seed_rows = []
    window_frames = []
    event_frames = []
    for rule in RULES:
        for alignment in ("natural", "phase7"):
            for variant in ("temporal", "static"):
                for width in (15, 60):
                    hs = rule_history_steps(variant, width, rule)
                    for seed_key in SEED_KEYS:
                        cell = get_cell(variant, width, hs, alignment, seed_key)
                        row = dict(cell["per_seed"])
                        row["history_rule"] = rule
                        row["history_steps"] = int(hs)
                        per_seed_rows.append(row)
                        w = cell["windows"].copy()
                        w["history_rule"] = rule
                        w["history_steps"] = int(hs)
                        window_frames.append(w)
                        for er in cell["event_rows"]:
                            e = dict(er)
                            e["history_rule"] = rule
                            e["history_steps"] = int(hs)
                            event_frames.append(e)
    per_seed_df = _seed_sort(
        pd.DataFrame(per_seed_rows),
        ["variant", "width", "history_steps", "history_rule", "alignment", "seed"],
    )
    window_cmp = _seed_sort(
        pd.concat(window_frames, ignore_index=True),
        ["variant", "width", "history_steps", "history_rule", "alignment", "seed", "capture", "window_start"],
    )
    event_hits = _seed_sort(
        pd.DataFrame(event_frames),
        ["variant", "width", "history_steps", "history_rule", "alignment", "seed", "event_start"],
    )

    paired_events, paired_summary = build_paired_tables(per_seed_rows, event_frames, cells, rules)
    paired_events = _seed_sort(paired_events, ["history_rule", "alignment", "variant", "seed", "event_start"])
    paired_summary = _seed_sort(paired_summary, ["history_rule", "alignment", "variant", "seed"])

    aggregate_df = aggregate_per_seed(
        per_seed_df,
        ["variant", "width", "history_steps", "history_rule", "alignment"],
        AGG_METRICS,
        METRIC_DIRECTIONS,
    )
    paired_aggregate_df = aggregate_per_seed(
        paired_summary,
        ["history_rule", "alignment", "variant"],
        PAIRED_AGG_METRICS,
        METRIC_DIRECTIONS,
    )
    false_alarms_df, episodes_df = build_false_alarm_tables(window_cmp)
    comparison = build_comparison(aggregate_df, paired_aggregate_df)
    decision = decision_for(comparison, rules)

    flat_rows = []
    for c in comparison:
        row = {"history_rule": c["history_rule"], "alignment": c["alignment"], "variant": c["variant"], "n_events": c["n_events"]}
        for side in ("short", "long"):
            row[f"{side}_width"] = c[side]["width"]
            row[f"{side}_history_steps"] = c[side]["history_steps"]
            for metric in SHORT_LONG_METRICS:
                for field in ("mean", "std", "worst", "ensemble"):
                    row[f"{side}_{metric}_{field}"] = c[side][metric][field]
        for metric in PAIRED_AGG_METRICS:
            for field in ("mean", "std", "worst", "ensemble"):
                row[f"paired_{metric}_{field}"] = c["paired"][metric][field]
        flat_rows.append(row)
    comparison_summary = pd.DataFrame(flat_rows)

    resource_df, resource_summary = resource_tables(training_manifest, test_manifest)
    protocol_sha = sha256_file(run_dir / "protocol.json")
    rules_sha = sha256_file(run_dir / "matching_rules.json")
    event_truth_sha = sha256_file(run_dir / "event_truth.csv")
    summary = build_summary(
        protocol, rules, events_df, comparison, decision, resource_summary,
        protocol_sha, rules_sha, event_truth_sha,
    )
    decision_md = render_decision_md(summary, run_dir)

    tables = {
        "per_seed.csv": per_seed_df,
        "aggregate.csv": aggregate_df,
        "window_comparison.csv": window_cmp,
        "event_hits.csv": event_hits,
        "paired_events.csv": paired_events,
        "paired_summary.csv": paired_summary,
        "paired_aggregate.csv": paired_aggregate_df,
        "false_alarms.csv": false_alarms_df,
        "false_alarm_episodes.csv": episodes_df,
        "comparison_summary.csv": comparison_summary,
        "resource_cost.csv": resource_df,
    }
    return {"tables": tables, "summary": summary, "decision_md": decision_md, "resource_summary": resource_summary}


DERIVED_CSV = [
    "per_seed.csv", "aggregate.csv", "window_comparison.csv", "event_hits.csv",
    "paired_events.csv", "paired_summary.csv", "paired_aggregate.csv",
    "false_alarms.csv", "false_alarm_episodes.csv", "comparison_summary.csv",
    "resource_cost.csv",
]


KEY_COLS = {
    "per_seed.csv": ["variant", "width", "history_steps", "history_rule", "alignment", "seed"],
    "aggregate.csv": ["variant", "width", "history_steps", "history_rule", "alignment", "metric"],
    "window_comparison.csv": ["variant", "width", "history_steps", "history_rule", "alignment", "seed", "capture", "window_start"],
    "event_hits.csv": ["variant", "width", "history_steps", "history_rule", "alignment", "seed", "event_id"],
    "paired_events.csv": ["history_rule", "alignment", "variant", "seed", "event_id"],
    "paired_summary.csv": ["history_rule", "alignment", "variant", "seed"],
    "paired_aggregate.csv": ["history_rule", "alignment", "variant", "metric"],
    "false_alarms.csv": ["variant", "width", "history_steps", "history_rule", "alignment", "seed", "capture", "window_start"],
    "false_alarm_episodes.csv": ["variant", "width", "history_steps", "history_rule", "alignment", "seed", "episode_index"],
    "comparison_summary.csv": ["history_rule", "alignment", "variant"],
    "resource_cost.csv": ["config_id", "seed"],
}


def compare_frames(name: str, actual: pd.DataFrame, expected: pd.DataFrame, key_cols):
    errs = []
    if list(actual.columns) != list(expected.columns):
        if set(actual.columns) != set(expected.columns):
            return [{"table": name, "error": "column set mismatch", "actual": list(actual.columns), "expected": list(expected.columns)}]
        expected = expected[list(actual.columns)]
    a = actual.copy()
    b = expected.copy()
    if len(a) != len(b):
        return [{"table": name, "error": "row count mismatch", "actual": int(len(a)), "expected": int(len(b))}]
    for k in key_cols:
        if k not in a.columns or k not in b.columns:
            return [{"table": name, "error": f"missing key column {k}"}]
        a[k] = a[k].astype(str)
        b[k] = b[k].astype(str)
    a = a.sort_values(key_cols).reset_index(drop=True)
    b = b.sort_values(key_cols).reset_index(drop=True)
    if len(a) == 0:
        return errs
    for col in b.columns:
        if col in key_cols:
            aa, bb = a[col].fillna("").astype(str), b[col].fillna("").astype(str)
            mism = aa.to_numpy() != bb.to_numpy()
        elif pd.api.types.is_bool_dtype(b[col]):
            aa, bb = a[col].astype(bool), b[col].astype(bool)
            mism = aa.to_numpy() != bb.to_numpy()
        elif pd.api.types.is_numeric_dtype(b[col]):
            aa = pd.to_numeric(a[col], errors="coerce").astype(float).to_numpy()
            bb = pd.to_numeric(b[col], errors="coerce").astype(float).to_numpy()
            mism = ~np.isclose(aa, bb, rtol=1e-9, atol=1e-12, equal_nan=True)
        else:
            aa, bb = a[col].fillna("").astype(str), b[col].fillna("").astype(str)
            mism = aa.to_numpy() != bb.to_numpy()
        if mism.any():
            idx = np.flatnonzero(mism)[:5]
            errs.append(
                {
                    "table": name, "column": col, "n_mismatch": int(mism.sum()),
                    "examples": [
                        {"key": {k: str(b.loc[i, k]) for k in key_cols},
                         "actual": (None if pd.isna(a.loc[i, col]) else str(a.loc[i, col])),
                         "expected": (None if pd.isna(b.loc[i, col]) else str(b.loc[i, col]))}
                        for i in idx
                    ],
                }
            )
    return errs


def compare_json(a, b, path="root"):
    errs = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [{"path": path, "error": "keys mismatch", "only_actual": sorted(set(a) - set(b)), "only_expected": sorted(set(b) - set(a))}]
        for k in a:
            errs += compare_json(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [{"path": path, "error": "list length mismatch", "actual": len(a), "expected": len(b)}]
        for i, (x, y) in enumerate(zip(a, b)):
            errs += compare_json(x, y, f"{path}[{i}]")
    elif isinstance(a, bool) or isinstance(b, bool):
        if bool(a) != bool(b):
            errs.append({"path": path, "actual": a, "expected": b})
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isnan(float(a)) and math.isnan(float(b))) and not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12):
            errs.append({"path": path, "actual": a, "expected": b})
    elif a != b:
        errs.append({"path": path, "actual": a, "expected": b})
    return errs


def verify_run_hashes(run_dir: Path, manifest: dict, protocol: dict, training_manifest: dict, test_manifest: dict):
    errs = []
    for fname, info in manifest.get("files", {}).items():
        p = run_dir / fname
        if not p.exists():
            errs.append(f"manifest file missing: {fname}")
        elif sha256_file(p) != info["sha256"]:
            errs.append(f"manifest file hash mismatch: {fname}")
    for key, fname in (
        ("protocol_sha256", "protocol.json"),
        ("matching_rules_sha256", "matching_rules.json"),
        ("event_truth_sha256", "event_truth.csv"),
    ):
        p = run_dir / fname
        if p.exists() and sha256_file(p) != manifest.get(key):
            errs.append(f"{key} mismatch vs manifest")
    inputs = protocol.get("inputs_sha256", {})
    mism = []
    for relpath, info in inputs.items():
        p = ROOT / relpath
        if not p.exists():
            mism.append(relpath)
        elif sha256_file(p) != info["sha256"]:
            mism.append(relpath)
    if mism:
        errs.append(f"input hashes changed/missing: {mism[:10]}")
    # model/scaler hashes recorded in training manifest
    for c in training_manifest.get("configs", []):
        sp = ROOT / c["scaler_path"]
        if not sp.exists() or sha256_file(sp) != c["scaler_sha256"]:
            errs.append(f"scaler hash mismatch: {c['scaler_path']}")
        for run in c["runs"]:
            mp = ROOT / run["model_path"]
            if not mp.exists() or sha256_file(mp) != run["model_sha256"]:
                errs.append(f"model hash mismatch: {run['model_path']}")
    for fname, info in test_manifest.get("raw", {}).items():
        p = run_dir / "raw" / fname
        if not p.exists() or sha256_file(p) != info["sha256"]:
            errs.append(f"raw hash mismatch: raw/{fname}")
    return errs


def render_audit_md(run_dir: Path, protocol: dict, rules: dict, training_manifest: dict, test_manifest: dict) -> str:
    rd = rel(run_dir)
    lines = []
    lines.append("# P1-4 paired run — audit guide")
    lines.append("")
    lines.append(f"Run directory: `{rd}`")
    lines.append("")
    lines.append("## One-command read-only check")
    lines.append("")
    lines.append("```bash")
    lines.append(f".venv/bin/python -B scripts/_p1_4_paired.py --check --run-dir {rd}")
    lines.append("```")
    lines.append("")
    lines.append("The check reads only the run directory and project inputs; it writes nothing. It verifies manifest hashes, protocol/rules/event-truth/input hashes, model and scaler hashes, re-derives event truth from the reference CSV, recomputes every derived table from `raw/test_flow_predictions.csv` + `raw/val_flow_predictions.csv` + `event_truth.csv` + `matching_rules.json`, and compares them to the stored CSV/JSON/MD files. Resource tables are recomputed from `training_manifest.json` and `test_manifest.json`.")
    lines.append("")
    lines.append("Recompute to a new independent directory (refuses overwrite):")
    lines.append("")
    lines.append("```bash")
    lines.append(f".venv/bin/python -B scripts/_p1_4_paired.py --recompute --run-dir {rd} --out {rd}_recompute")
    lines.append("```")
    lines.append("")
    lines.append("Read-only self-tests (source verification + history/matching boundary tests, no writes):")
    lines.append("")
    lines.append("```bash")
    lines.append(".venv/bin/python -B scripts/_p1_4_paired.py --self-test")
    lines.append("```")
    lines.append("")
    lines.append("## Raw intermediates (atomic truth for recomputation)")
    lines.append("")
    lines.append("- `raw/test_flow_predictions.csv`: one row per (config, flow) for victim8 test, natural and phase7. Columns: variant, width, history_steps, split, alignment, offset, capture, host, window_start, window_end, age, flow_idx, timestamp, y, per-seed softmax probabilities (`seed42_p0..p3`, `seed2027_p0..p3`, `seed3407_p0..p3`), per-seed argmax (`seed*_pred`), ensemble probabilities (`ens_p0..p3`), ensemble argmax (`ens_pred`).")
    lines.append("- `raw/val_flow_predictions.csv`: same schema for victim7 validation (natural only).")
    lines.append("- `raw/models/*.pt`: trained model state_dicts with config/seed metadata (15 files); hashes in `training_manifest.json`.")
    lines.append("- `raw/scalers/*.json`: per-config training-normal scaler statistics fit on victim4-6 only; hashes in `training_manifest.json`.")
    lines.append("- `event_truth.csv` + `event_truth_manifest.json`: event truth from `new_machine8_attack_predictions.csv` labelled minutes, merge rule and reference hash.")
    lines.append("- `matching_rules.json`: pre-registered alert definition, one-to-one matching objective, grace=0, latency definitions, false-alarm/episode definitions, history-rule mapping, decision rule.")
    lines.append("- `protocol.json`: pre-registered protocol written before any training (hashes, splits, configs, rules, event truth, caveats).")
    lines.append("- `source_verification.json`: extraction-script evidence, slot timestamps, cross-width packet conservation for all 15s/60s cache pairs.")
    lines.append("- `boundary_tests.json`: synthetic matching boundary tests (one alert cannot match two events, grace/overlap, multi-class alerts, determinism) + history-window boundary tests (15 vs 60 steps on victim8 normal_ext and attack).")
    lines.append("")
    lines.append("## Derived tables (all recomputed by --check)")
    lines.append("")
    lines.append("- `window_comparison.csv`: per config/rule/alignment/seed/window (victim8 attack + normal_ext) truth/pred counts, alarm flags, overlap/matched event IDs, flow accuracy.")
    lines.append("- `event_hits.csv`: per width/config/rule/alignment/seed/event hit, matched window, overlap, latency (`latency_s` = window_end − event_start; `legacy_latency_s` = window_end − earliest true-class flow timestamp), flow recall, hit/relevant windows.")
    lines.append("- `paired_events.csv`: per history rule/alignment/variant/seed/event pairing status (`common_hit`, `short_only`, `long_only`, `both_miss`), both widths' hits/latencies, paired latency difference only for common hits.")
    lines.append("- `paired_summary.csv`, `paired_aggregate.csv`: per-seed and 3-seed mean/sample-std/worst/ensemble pairing counts and latency differences.")
    lines.append("- `per_seed.csv`: per width/history/alignment/seed (42/2027/3407/ensemble) flow metrics, event full recall, false-alarm windows/episodes/rates, validation metrics, counts.")
    lines.append("- `aggregate.csv`: mean, sample std, worst seed, worst seed ID, ensemble, seed values per metric and config.")
    lines.append("- `false_alarms.csv`, `false_alarm_episodes.csv`: victim8 normal_ext false-alarm windows (primary) and attack-capture all-normal windows (secondary), plus contiguous-window episodes on normal_ext.")
    lines.append("- `comparison_summary.csv`, `summary.json`, `decision.md`: pre-registered key comparison, fixed decision label, resource summary, caveats.")
    lines.append("- `resource_cost.csv`: per config/seed training seconds, optimizer steps, param count, train/val/test windows/flows, inference timings.")
    lines.append("- `training_manifest.json`, `test_manifest.json`, `manifest.json`: training runs, test-evaluated-once manifest, final command/exit code/hashes/failures.")
    lines.append("")
    lines.append("## Definitions used by recomputation")
    lines.append("")
    lines.append("- Window aggregation: group raw test flows by (capture, window_start, window_end); counts per class are sums of y and argmax(pred). Ensemble = argmax of float32 mean of the three per-seed probability vectors.")
    lines.append("- Alert: window is a class-c alert iff true_c >= 1 and pred_c >= 1. One window may emit at most one alert per class.")
    lines.append("- Event matching: same class and overlap(window,event) > 0; exact one-to-one matching maximizing hits, preferring earlier events, then minimizing sum(window_end − event_start), then lexicographic alert index. Grace = 0.")
    lines.append("- Latency: event_latency_s = matched alert window_end − event start; legacy_latency_s = matched alert window_end − earliest true-class flow timestamp. Paired differencing only for common hits; short minus long.")
    lines.append("- False-alarm episode: contiguous true-normal alarm windows on normal_ext where next.window_start == previous.window_end; exposure hours = sum(widths of non-empty normal_ext windows)/3600.")
    lines.append("- History rules: fixed_seconds_900 -> (15s: 60 steps, 60s: 15 steps); fixed_steps_60 -> (15s: 60, 60s: 60). 15s is identical under both rules; static reference is history-independent and reused.")
    lines.append("- Seeds: 42/2027/3407 all retained; mean/sample std(ddof=1)/worst seed; ensemble reported separately and excluded from seed stats. No test-set tuning; fixed final epoch.")
    lines.append("")
    lines.append("## Scope limits")
    lines.append("")
    lines.append("- Offline non-empty cache replay; no raw PCAP re-extraction; no browser/page-visible or end-to-end latency; no receipts.")
    lines.append("- victim8 test capture was observed in docs/89; results are exploratory/regression, not independent generalization.")
    lines.append("- Only 3 event truth events and 3 seeds; descriptive only, no significance claim.")
    lines.append("- 15s gets 480 optimizer updates vs 60s 135 under fixed-epoch CFG (more graphs per epoch); reported as resource cost.")
    lines.append("- Internal temporal feature spans remain width-dependent (prev15/prev60/streak/last_gap); see `boundary_tests.json` and protocol caveats.")
    lines.append("")
    return "\n".join(lines)


def check_run(run_dir: Path, logger=None):
    out = []
    def note(msg):
        out.append(msg)
        if logger:
            logger.info(msg)
        else:
            print(msg)
    errs = []
    required = [
        "manifest.json", "protocol.json", "matching_rules.json", "event_truth.csv",
        "event_truth_manifest.json", "source_verification.json", "boundary_tests.json",
        "training_manifest.json", "test_manifest.json", "summary.json", "decision.md",
        "AUDIT.md",
    ]
    for f in required:
        if not (run_dir / f).exists():
            errs.append(f"missing {f}")
    if errs:
        note("CHECK FAILED: " + "; ".join(errs))
        return False, out, errs
    manifest = read_json(run_dir / "manifest.json")
    protocol = read_json(run_dir / "protocol.json")
    rules = read_json(run_dir / "matching_rules.json")
    training_manifest = read_json(run_dir / "training_manifest.json")
    test_manifest = read_json(run_dir / "test_manifest.json")
    if manifest.get("status") != "ok" or manifest.get("exit_code") != 0:
        errs.append(f"manifest status is not ok: {manifest.get('status')} exit={manifest.get('exit_code')}")
    errs += verify_run_hashes(run_dir, manifest, protocol, training_manifest, test_manifest)

    src = read_json(run_dir / "source_verification.json")
    bnd = read_json(run_dir / "boundary_tests.json")
    if not src.get("passed"):
        errs.append("source_verification.json passed=false")
    if not bnd.get("passed"):
        errs.append("boundary_tests.json passed=false")

    events_df = pd.read_csv(run_dir / "event_truth.csv")
    events_re = build_event_truth(REF_ATTACK)
    events_re_df = event_truth_frame(events_re)
    errs += compare_frames("event_truth.csv(recomputed)", events_df, events_re_df, ["event_id"])

    res = analyze_run(run_dir, protocol, rules, events_df, training_manifest, test_manifest)
    for name in DERIVED_CSV:
        actual = pd.read_csv(run_dir / name)
        errs += compare_frames(name, actual, res["tables"][name], KEY_COLS[name])
    stored_summary = read_json(run_dir / "summary.json")
    errs += compare_json(stored_summary, res["summary"], "summary")
    stored_md = (run_dir / "decision.md").read_text(encoding="utf-8")
    if stored_md != res["decision_md"]:
        errs.append("decision.md does not match deterministic recomputation")
    audit_md = render_audit_md(run_dir, protocol, rules, training_manifest, test_manifest)
    if (run_dir / "AUDIT.md").read_text(encoding="utf-8") != audit_md:
        errs.append("AUDIT.md does not match deterministic recomputation")
    # raw row-count checks
    raw_test = pd.read_csv(run_dir / "raw" / "test_flow_predictions.csv", nrows=0)
    raw_val = pd.read_csv(run_dir / "raw" / "val_flow_predictions.csv", nrows=0)
    required_raw_cols = {
        "variant", "width", "history_steps", "split", "alignment", "offset", "capture",
        "window_start", "window_end", "flow_idx", "timestamp", "y",
        "seed42_p0", "seed2027_p0", "seed3407_p0", "ens_p0",
    }
    for rn, df in (("test", raw_test), ("val", raw_val)):
        miss = required_raw_cols - set(df.columns)
        if miss:
            errs.append(f"raw {rn} missing columns: {sorted(miss)}")

    if errs:
        note(f"CHECK FAILED ({len(errs)} issues)")
        for e in errs[:30]:
            note("  - " + (json.dumps(e, ensure_ascii=False) if isinstance(e, dict) else str(e)))
        return False, out, errs
    s = stored_summary
    note(f"CHECK PASSED: {run_dir}")
    note(f"  decision overall: {s['decision']['overall']}")
    for x in s["decision"]["by_stratum"]:
        note(f"  {x['history_rule']} / {x['alignment']}: {x['label']} (short recall {x['short_event_recall_mean']:.3f}, long {x['long_event_recall_mean']:.3f}, paired diff {x['paired_latency_diff_mean_s']:.1f}s)")
    note(f"  derived tables recomputed and matched: {len(DERIVED_CSV)}; manifest/input/model hashes verified")
    return True, out, errs


def recompute_run(run_dir: Path, out_dir: Path, logger=None):
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing recompute directory: {out_dir}")
    manifest = read_json(run_dir / "manifest.json")
    protocol = read_json(run_dir / "protocol.json")
    rules = read_json(run_dir / "matching_rules.json")
    training_manifest = read_json(run_dir / "training_manifest.json")
    test_manifest = read_json(run_dir / "test_manifest.json")
    events_df = pd.read_csv(run_dir / "event_truth.csv")
    out_dir.mkdir(parents=True, exist_ok=False)
    res = analyze_run(run_dir, protocol, rules, events_df, training_manifest, test_manifest)
    written = {}
    for name, df in res["tables"].items():
        p = out_dir / name
        write_csv(p, df)
        written[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    write_json(out_dir / "summary.json", res["summary"])
    (out_dir / "decision.md").write_text(res["decision_md"], encoding="utf-8")
    written["summary.json"] = {"sha256": sha256_file(out_dir / "summary.json"), "bytes": (out_dir / "summary.json").stat().st_size}
    written["decision.md"] = {"sha256": sha256_file(out_dir / "decision.md"), "bytes": (out_dir / "decision.md").stat().st_size}
    rec_manifest = {
        "schema": "p1_4_recompute_manifest_v1",
        "created_at": now_iso(),
        "source_run_dir": rel(run_dir),
        "source_protocol_sha256": sha256_file(run_dir / "protocol.json"),
        "source_rules_sha256": sha256_file(run_dir / "matching_rules.json"),
        "source_event_truth_sha256": sha256_file(run_dir / "event_truth.csv"),
        "source_raw_test_sha256": sha256_file(run_dir / "raw" / "test_flow_predictions.csv"),
        "source_raw_val_sha256": sha256_file(run_dir / "raw" / "val_flow_predictions.csv"),
        "command": " ".join([sys.executable] + sys.argv),
        "outputs": written,
        "note": "Recomputed derived tables only; raw predictions/models are shared read-only from source run directory.",
    }
    write_json(out_dir / "recompute_manifest.json", rec_manifest)
    if logger:
        logger.info(f"recomputed {len(written)} files -> {out_dir}")
    else:
        print(f"recomputed {len(written)} files -> {out_dir}")
    return True


# ---------------------------------------------------------------------------
# self-test / training run / CLI
# ---------------------------------------------------------------------------
def run_self_test(logger=None):
    print("self-test: matching boundary tests")
    matching = run_matching_boundary_tests()
    for t in matching["tests"]:
        print(f"  [{'PASS' if t['passed'] else 'FAIL'}] {t['test']}")
    print("self-test: source/cache verification")
    src = verify_sources(logger)
    print(f"  source verification passed={src['passed']} captures={src['summary']['captures_checked']} packet_conservation={src['summary']['all_packet_conservation_passed']}")
    print("self-test: history horizon boundary tests")
    hist = run_history_boundary_tests(logger)
    for t in hist["tests"]:
        print(f"  [{'PASS' if t['passed'] else 'FAIL'}] {t['test']}")
    ok = bool(matching["passed"] and src["passed"] and hist["passed"])
    print(f"self-test overall passed={ok}")
    return ok


def run_training_mode(args):
    nb = args.not_before
    if nb:
        nb_dt = datetime.fromisoformat(nb)
        if nb_dt.tzinfo is None:
            raise SystemExit("--not-before must include a timezone offset, e.g. 2026-12-30T07:17:00+08:00")
        now = datetime.now().astimezone()
        if now < nb_dt:
            print(f"REFUSING to start training before {nb}: current {now.isoformat(timespec='seconds')}")
            return 3
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise SystemExit(f"invalid --run-id: {run_id!r}")
    run_dir = RESULTS_ROOT / f"p1_4_paired_{run_id}"
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite existing run dir: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(run_dir)
    started_at = now_iso()
    t0 = time.perf_counter()
    torch.set_num_threads(int(args.threads))
    logger.info(f"P1-4 paired run {run_id} starting at {started_at}; dir={run_dir}; torch_threads={args.threads}")
    try:
        # 1) event truth + fixed matching rules, before any training
        events = build_event_truth(REF_ATTACK)
        events_df = event_truth_frame(events)
        write_csv(run_dir / "event_truth.csv", events_df)
        rules = build_matching_rules()
        write_json(run_dir / "matching_rules.json", rules)
        rules_sha = sha256_file(run_dir / "matching_rules.json")
        event_truth_sha = sha256_file(run_dir / "event_truth.csv")
        logger.info(f"event truth: {len(events)} events -> {[e['event_id'] for e in events]}")
        logger.info(f"matching rules sha256={rules_sha}")

        # 2) read-only verification/boundary tests (no training yet)
        logger.info("verifying cache same-source and running boundary tests")
        src = verify_sources(logger)
        write_json(run_dir / "source_verification.json", src)
        hist = run_history_boundary_tests(logger)
        match = run_matching_boundary_tests()
        bnd = {
            "schema": "p1_4_boundary_tests_v1",
            "created_at": now_iso(),
            "passed": bool(hist["passed"] and match["passed"]),
            "matching": match,
            "history": hist,
            "event_truth_events": [
                {"event_id": e["event_id"], "class_name": e["class_name"], "start": fmt_ts(e["start"]), "end": fmt_ts(e["end"])}
                for e in events
            ],
        }
        write_json(run_dir / "boundary_tests.json", bnd)
        event_manifest = {
            "schema": "p1_4_event_truth_manifest_v1",
            "created_at": now_iso(),
            "source_reference": rel(REF_ATTACK),
            "reference_sha256": sha256_file(REF_ATTACK),
            "event_truth_csv_sha256": event_truth_sha,
            "matching_rules_sha256": rules_sha,
            "timezone": "Asia/Shanghai local naive timestamps as stored in CSV",
            "merge_rule": rules["event_truth"]["merge_rule"],
            "grace_seconds": 0,
            "events": [
                {
                    "event_id": e["event_id"], "event_index": e["event_index"],
                    "class_id": e["class_id"], "class_name": e["class_name"],
                    "start": fmt_ts(e["start"]), "end": fmt_ts(e["end"]),
                    "duration_s": e["duration_s"], "n_reference_flows": e["n_reference_flows"],
                    "labeled_minutes": e["labeled_minutes"],
                    "first_reference_flow_ts": fmt_ts(e["first_reference_flow_ts"]),
                }
                for e in events
            ],
            "capture_mapping": "eval_vm_short_windows.capture(): ref=attack predictions; events=floor(timestamp,1min); labels=ref.groupby(events).y; involved source/victim flows mapped by flow timestamp minute, others Normal; d.y = map(labels.first()).where(involved,0)",
        }
        write_json(run_dir / "event_truth_manifest.json", event_manifest)
        logger.info(f"source verification passed={src['passed']}; history boundary passed={hist['passed']}; matching boundary passed={match['passed']}")
        if not src["passed"]:
            logger.warning("source verification did not pass; comparability limits will be documented in decision.md")

        # 3) pre-register protocol BEFORE any training
        input_hashes = collect_input_hashes()
        git = git_info()
        env = environment_info(args.threads)
        source_summary = {
            "passed": src["passed"],
            "captures_checked": src["summary"]["captures_checked"],
            "all_slot_bounds_valid": src["summary"]["all_slot_bounds_valid"],
            "all_packet_conservation_passed": src["summary"]["all_packet_conservation_passed"],
            "timestamp_range_unequal_pairs": src["summary"]["timestamp_range_unequal_pairs"],
            "comparability_note": src["summary"]["comparability_note"],
            "evidence_file": "source_verification.json",
        }
        history_summary = {
            "passed": hist["passed"],
            "tests": [{"test": t["test"], "passed": t["passed"]} for t in hist["tests"]],
            "effective_internal_spans": hist["effective_internal_spans"],
            "training_invariance": hist.get("training_invariance"),
            "note": hist["note"],
            "evidence_file": "boundary_tests.json",
        }
        protocol = build_protocol(
            run_id, events, input_hashes, git, env, rules_sha, event_truth_sha,
            source_summary, history_summary,
        )
        write_json(run_dir / "protocol.json", protocol)
        protocol_sha = sha256_file(run_dir / "protocol.json")
        logger.info(f"protocol.json written BEFORE training: sha256={protocol_sha}")

        # 4) training + one-time evaluation, raw intermediates
        logger.info("starting training/evaluation")
        training_manifest, test_manifest = run_training(run_dir, logger, args.threads)
        logger.info("training/evaluation finished; analyzing raw predictions")

        # 5) analysis from raw files
        res = analyze_run(run_dir, protocol, rules, events_df, training_manifest, test_manifest)
        for name, df in res["tables"].items():
            write_csv(run_dir / name, df)
        write_json(run_dir / "summary.json", res["summary"])
        (run_dir / "decision.md").write_text(res["decision_md"], encoding="utf-8")
        (run_dir / "AUDIT.md").write_text(
            render_audit_md(run_dir, protocol, rules, training_manifest, test_manifest), encoding="utf-8"
        )

        # 6) manifest with command/exit/hashes/failures
        elapsed = round(time.perf_counter() - t0, 3)
        logger.info(
            f"RUN COMPLETE status=ok elapsed={elapsed:.1f}s decision={res['summary']['decision']['overall']}"
        )
        logger.info(f"read-only audit: .venv/bin/python -B scripts/_p1_4_paired.py --check --run-dir {rel(run_dir)}")
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                h.flush()
                h.close()
        after_hashes = collect_input_hashes()
        changed = [
            k for k, v in input_hashes.items()
            if after_hashes.get(k, {}).get("sha256") != v["sha256"]
        ]
        files = {}
        for p in sorted(run_dir.rglob("*")):
            if p.is_file() and p.name != "manifest.json":
                rp = str(p.relative_to(run_dir))
                files[rp] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        finished_at = now_iso()
        manifest = {
            "schema": "p1_4_manifest_v1",
            "run_id": run_id,
            "status": "ok",
            "exit_code": 0,
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": elapsed,
            "command": " ".join([sys.executable] + sys.argv),
            "argv": sys.argv,
            "threads_requested": int(args.threads),
            "torch_num_threads": int(torch.get_num_threads()),
            "protocol_sha256": protocol_sha,
            "matching_rules_sha256": rules_sha,
            "event_truth_sha256": event_truth_sha,
            "training_manifest_sha256": sha256_file(run_dir / "training_manifest.json"),
            "test_manifest_sha256": sha256_file(run_dir / "test_manifest.json"),
            "source_verification_sha256": sha256_file(run_dir / "source_verification.json"),
            "boundary_tests_sha256": sha256_file(run_dir / "boundary_tests.json"),
            "raw_test_sha256": sha256_file(run_dir / "raw" / "test_flow_predictions.csv"),
            "raw_val_sha256": sha256_file(run_dir / "raw" / "val_flow_predictions.csv"),
            "inputs_unchanged": len(changed) == 0,
            "inputs_changed": changed,
            "git": git,
            "environment": env,
            "files": files,
            "failures": [],
            "retries": [],
            "notes": [
                "All writes confined to new scripts/_p1_4_paired.py and this new results directory; existing files/datasets/weights/services untouched.",
                "No git commit/push.",
                "Offline cache replay only; no browser/end-to-end latency measured.",
                "Protocol written before any training; test evaluated once per seed; all 3 seeds retained.",
            ],
        }
        write_json(run_dir / "manifest.json", manifest)
        print(
            f"RUN COMPLETE status=ok elapsed={manifest['elapsed_seconds']:.1f}s "
            f"decision={res['summary']['decision']['overall']} files={len(files)} dir={run_dir}"
        )
        return 0
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        logger.error(f"RUN FAILED: {e}\n{tb}")
        try:
            files = {}
            for p in sorted(run_dir.rglob("*")):
                if p.is_file() and p.name != "manifest.json":
                    rp = str(p.relative_to(run_dir))
                    files[rp] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            manifest = {
                "schema": "p1_4_manifest_v1",
                "run_id": run_id,
                "status": "failed",
                "exit_code": 1,
                "started_at": started_at,
                "finished_at": now_iso(),
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "command": " ".join([sys.executable] + sys.argv),
                "argv": sys.argv,
                "error": str(e),
                "traceback": tb,
                "files": files,
                "failures": [{"stage": "run", "error": str(e)}],
                "retries": [],
                "notes": ["Run failed; raw/partial files kept for diagnosis. Re-run with a new run_id; never overwrite this directory."],
            }
            write_json(run_dir / "manifest.json", manifest)
        except Exception:  # noqa: BLE001
            logger.error("could not write failure manifest")
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="P1-4 paired 15s vs 60s controlled comparison")
    parser.add_argument("--run-id", default=None, help="run id; results dir = results/p1/p1_4_paired_<run_id>")
    parser.add_argument("--run-dir", default=None, help="existing run dir for --check/--recompute")
    parser.add_argument("--self-test", action="store_true", help="read-only source/history/matching boundary tests")
    parser.add_argument("--check", action="store_true", help="read-only hash verification + recomputation of derived tables")
    parser.add_argument("--recompute", action="store_true", help="write recomputed derived tables to --out (new dir)")
    parser.add_argument("--out", default=None, help="output dir for --recompute (must not exist)")
    parser.add_argument("--not-before", default=None, help="ISO timestamp with offset; refuse training before it")
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads (2-4 recommended)")
    args = parser.parse_args(argv)

    if args.self_test:
        torch.set_num_threads(min(int(args.threads), 2))
        ok = run_self_test()
        return 0 if ok else 1

    def resolve_run_dir():
        if args.run_dir:
            p = Path(args.run_dir)
            return p if p.is_absolute() else (ROOT / p)
        if args.run_id:
            return RESULTS_ROOT / f"p1_4_paired_{args.run_id}"
        raise SystemExit("--check/--recompute requires --run-dir or --run-id")

    if args.check:
        torch.set_num_threads(min(int(args.threads), 2))
        ok, _, _ = check_run(resolve_run_dir())
        return 0 if ok else 1
    if args.recompute:
        if not args.out:
            raise SystemExit("--recompute requires --out")
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
        torch.set_num_threads(min(int(args.threads), 2))
        try:
            recompute_run(resolve_run_dir(), out_dir)
            return 0
        except FileExistsError as e:
            print(f"ERROR: {e}")
            return 2
    return run_training_mode(args)


if __name__ == "__main__":
    sys.exit(main())
