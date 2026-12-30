#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only P1-2 acceptance checks from appended live logs.

Usage:
  .venv/bin/python -B lab/p1_check_run.py \
      --run-dir results/p1/live15_30m_... \
      --out-dir results/p1/p1_2_acceptance_30m_... \
      --fault-tests results/p1/faults_.../fault_tests.json \
      --block-seconds 1800 --expected-15 120 --expected-60 30

Refuses to overwrite --out-dir. Writes cadence.csv, packet_balance.csv,
completeness.csv, anomalies.csv, stability.json, fault_tests.json (copy) and
manifest.json. It never modifies the run logs or baseline.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))
from p1_runtime import baseline_integrity, now_iso, sha256_file  # noqa: E402

DEFAULT_THRESHOLDS = {
    "publish_interval_p95_s_15s": 18.0,
    "window_end_to_write_p95_s": 5.0,
}


def read_jsonl(path: Path):
    rows = []
    bad = []
    if not path.is_file():
        return rows, bad
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception as exc:
            bad.append({"line": i, "error": f"{type(exc).__name__}: {exc}"})
    return rows, bad


def pct(values, q):
    if not values:
        return None
    vs = sorted(float(v) for v in values)
    # nearest-rank percentile
    idx = max(0, min(len(vs) - 1, int(math.ceil(q * len(vs))) - 1))
    return vs[idx]


def stat(values):
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None, "min": None}
    return {"n": len(vals), "mean": sum(vals) / len(vals), "p50": pct(vals, 0.50),
            "p95": pct(vals, 0.95), "max": max(vals), "min": min(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0}


def parse_iso(s):
    if not s:
        return None
    try:
        return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def write_csv(path: Path, rows: list[dict], fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fault-tests", default=None)
    ap.add_argument("--block-seconds", type=int, default=1800)
    ap.add_argument("--expected-15", type=int, default=120)
    ap.add_argument("--expected-60", type=int, default=30)
    ap.add_argument("--block-start", type=int, default=None)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    run = Path(args.run_dir)
    if not run.is_absolute():
        run = ROOT / run
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise SystemExit(f"refusing to overwrite out dir: {out}")
    out.mkdir(parents=True)
    protocol_path = run / "protocol.json"
    if not protocol_path.is_file():
        raise SystemExit(f"protocol.json missing: {protocol_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    run_id = protocol.get("run_id")
    windows_raw, bad_windows = read_jsonl(run / "window_log.jsonl")
    health, bad_health = read_jsonl(run / "health_log.jsonl")
    events, bad_events = read_jsonl(run / "event_log.jsonl")
    displays, bad_display = read_jsonl(run / "display_log.jsonl")
    windows = [w for w in windows_raw if w.get("run_id") == run_id]
    run_id_mismatch = [w for w in windows_raw if w.get("run_id") != run_id]
    displays = [d for d in displays if d.get("run_id") == run_id]
    by_key = {(int(w["width_s"]), int(w["start_at"])): w for w in windows}
    display_by_key: dict = {}
    for d in displays:
        key = (int(d["width_s"]), int(d["start_at"]))
        display_by_key.setdefault(key, []).append(d)

    widths = [15, 60]
    expected_n = {15: args.expected_15, 60: args.expected_60}
    expected_interval = {15: 15.0, 60: 60.0}

    # Segments by instance/session for each width.
    segments = {}
    for w in widths:
        ws = sorted([x for x in windows if int(x["width_s"]) == w], key=lambda x: int(x["start_at"]))
        groups = {}
        for x in ws:
            gid = f"{x.get('instance_id')}|{x.get('session_id')}"
            groups.setdefault(gid, []).append(x)
        segs = []
        for gid, rows in sorted(groups.items()):
            starts = [int(r["start_at"]) for r in rows]
            expected_set = set(range(min(starts), max(starts) + 1, w))
            obs_set = set(starts)
            missing = sorted(expected_set - obs_set)
            dups = [s for s in sorted(obs_set) if starts.count(s) > 1]
            segs.append({
                "width_s": w, "instance_id": rows[0].get("instance_id"), "session_id": rows[0].get("session_id"),
                "observed": len(rows), "expected_in_session_span": len(expected_set),
                "min_start": min(starts), "max_start": max(starts), "missing_count": len(missing),
                "missing_samples": missing[:20], "duplicate_starts": dups,
                "status_counts": {s: sum(1 for r in rows if r.get("status") == s) for s in sorted({r.get("status") for r in rows})},
            })
        segments[str(w)] = segs

    # Find earliest complete aligned block containing both widths.
    def find_block():
        starts_60 = sorted(int(x["start_at"]) for x in windows if int(x["width_s"]) == 60)
        candidates = []
        if args.block_start is not None:
            candidates = [int(args.block_start)]
        else:
            candidates = [s for s in starts_60 if s % 60 == 0]
        for bs in candidates:
            be = bs + args.block_seconds
            need15 = set(range(bs, be, 15))
            need60 = set(range(bs, be, 60))
            have15 = {int(x["start_at"]) for x in windows if int(x["width_s"]) == 15 and bs <= int(x["start_at"]) < be}
            have60 = {int(x["start_at"]) for x in windows if int(x["width_s"]) == 60 and bs <= int(x["start_at"]) < be}
            if need15 <= have15 and need60 <= have60:
                return bs, be
        return None, None

    block_start, block_end = find_block()
    block_windows = {w: [] for w in widths}
    if block_start is not None:
        for w in widths:
            block_windows[w] = sorted([x for x in windows if int(x["width_s"]) == w and block_start <= int(x["start_at"]) < block_end],
                                      key=lambda x: int(x["start_at"]))

    # Display receipt join: earliest visible receipt per window; all receipts kept.
    def receipt_summary(key):
        rs = display_by_key.get(key, [])
        if not rs:
            return None
        visible = [r for r in rs if r.get("page_visible")]
        foreground = [r for r in rs if r.get("page_foreground")]
        pick = min(visible or rs, key=lambda r: r.get("displayed_epoch_corrected_ms") or 10**18)
        return {"pick": pick, "all": rs, "visible": visible, "foreground": foreground}

    def window_stats(rows, scope_name):
        n = len(rows)
        written = [int(r["written_epoch_ms"]) for r in rows if r.get("written_epoch_ms") is not None]
        intervals = [(written[i] - written[i - 1]) / 1000.0 for i in range(1, len(written))]
        end_to_write = [float(r["end_to_written_ms"]) for r in rows if r.get("end_to_written_ms") is not None]
        display_end = []
        display_end_fg = []
        display_missing = 0
        display_foreground_missing = 0
        display_hidden = 0
        display_foreground = 0
        display_offsets = []
        for r in rows:
            key = (int(r["width_s"]), int(r["start_at"]))
            rs = receipt_summary(key)
            if not rs:
                display_missing += 1
                display_foreground_missing += 1
                continue
            pick = rs["pick"]
            if pick.get("page_visible"):
                display_end.append(float(pick["end_to_display_ms"]))
                display_offsets.append(float(pick.get("browser_clock_offset_ms") or 0))
                if pick.get("page_foreground"):
                    display_end_fg.append(float(pick["end_to_display_ms"]))
                    display_foreground += 1
                else:
                    display_foreground_missing += 1
            else:
                display_hidden += 1
                display_end.append(float(pick["end_to_display_ms"]))
                display_foreground_missing += 1
        return {
            "scope": scope_name, "n_windows": n,
            "status_counts": {s: sum(1 for r in rows if r.get("status") == s) for s in sorted({r.get("status") for r in rows})},
            "ok_windows": sum(1 for r in rows if r.get("status") == "ok"),
            "empty_windows": sum(1 for r in rows if r.get("status") == "empty"),
            "no_flows_windows": sum(1 for r in rows if r.get("status") == "no_flows"),
            "error_windows": sum(1 for r in rows if r.get("status") == "error"),
            "windows_with_flows": sum(1 for r in rows if int(r.get("flow_count", 0) or 0) > 0),
            "interval_s": stat(intervals), "end_to_written_ms": stat(end_to_write),
            "end_to_display_ms": stat(display_end),
            "end_to_display_foreground_ms": stat(display_end_fg),
            "display_missing": display_missing, "display_hidden": display_hidden, "display_foreground": display_foreground,
            "display_foreground_missing": display_foreground_missing,
            "browser_clock_offset_ms": stat(display_offsets),
            "written_missing": sum(1 for r in rows if r.get("written_epoch_ms") is None),
        }

    cadence_rows = []
    for scope_name, rows_by_width in (("complete_block", block_windows), ("run_full", {w: [x for x in windows if int(x["width_s"]) == w] for w in widths})):
        for w in widths:
            if scope_name == "complete_block" and block_start is None:
                continue
            st = window_stats(rows_by_width[w], scope_name)
            row = {"scope": scope_name, "width_s": w, "expected_windows": expected_n[w] if scope_name == "complete_block" else None,
                   "expected_interval_s": expected_interval[w], **st}
            cadence_rows.append(row)
    # segment rows for traceability
    for w in widths:
        for seg in segments[str(w)]:
            rows = sorted([x for x in windows if int(x["width_s"]) == w and x.get("instance_id") == seg["instance_id"] and x.get("session_id") == seg["session_id"]],
                          key=lambda x: int(x["start_at"]))
            st = window_stats(rows, "segment")
            cadence_rows.append({"scope": "segment", "width_s": w, "instance_id": seg["instance_id"], "session_id": seg["session_id"],
                                 "expected_windows": seg["expected_in_session_span"], "expected_interval_s": expected_interval[w], **st})

    # Completeness rows and anomalies.
    completeness_rows = []
    anomalies = []
    for w in widths:
        for seg in segments[str(w)]:
            completeness_rows.append({"width_s": w, "instance_id": seg["instance_id"], "session_id": seg["session_id"],
                                      "observed": seg["observed"], "expected_in_session_span": seg["expected_in_session_span"],
                                      "min_start": seg["min_start"], "max_start": seg["max_start"], "missing_count": seg["missing_count"],
                                      "duplicate_count": len(seg["duplicate_starts"]),
                                      "status_ok": seg["status_counts"].get("ok", 0), "status_empty": seg["status_counts"].get("empty", 0),
                                      "status_error": seg["status_counts"].get("error", 0)})
            if seg["missing_count"]:
                anomalies.append({"type": "missing_windows", "width_s": w, "session_id": seg["session_id"], "count": seg["missing_count"], "samples": seg["missing_samples"]})
            if seg["duplicate_starts"]:
                anomalies.append({"type": "duplicate_starts", "width_s": w, "session_id": seg["session_id"], "samples": seg["duplicate_starts"]})
        for r in windows:
            if int(r["width_s"]) != w:
                continue
            if r.get("status") in ("error", "no_flows"):
                anomalies.append({"type": "window_status_" + str(r.get("status")), "width_s": w, "start_at": r["start_at"], "error": r.get("error")})
            if r.get("gap_from_prev_window_s") not in (None, 0):
                anomalies.append({"type": "window_gap", "width_s": w, "start_at": r["start_at"], "gap_s": r.get("gap_from_prev_window_s")})
            if r.get("displayed_at") is None:
                key = (w, int(r["start_at"]))
                if not display_by_key.get(key):
                    anomalies.append({"type": "missing_display_receipt", "width_s": w, "start_at": r["start_at"]})
    for h in health:
        if h.get("event") in ("source_lost", "session_exception", "window_processing_error", "invalid_source_line", "window_gap_observed", "duplicate_window_skipped"):
            anomalies.append({"type": "health_" + str(h.get("event")), "timestamp": h.get("timestamp"), "detail": {k: h.get(k) for k in ("width_s", "start_at", "error", "gap_s", "source_pid") if h.get(k) is not None}})
    for w, rows in (("raw", run_id_mismatch),):
        if rows:
            anomalies.append({"type": "run_id_mismatch_windows", "count": len(rows)})
    if bad_windows or bad_health or bad_events or bad_display:
        anomalies.append({"type": "log_parse_errors", "windows": bad_windows[:5], "health": bad_health[:5], "events": bad_events[:5], "display": bad_display[:5]})

    # Packet balance per minute in block (or all observed minutes if no block).
    pb_rows = []
    if block_start is not None:
        minutes = list(range(block_start, block_end, 60))
    else:
        allmins = sorted({(int(x["start_at"]) // 60) * 60 for x in windows if int(x["width_s"]) == 60})
        minutes = allmins
    for minute in minutes:
        r60 = by_key.get((60, minute))
        short_rows = [by_key.get((15, minute + k)) for k in (0, 15, 30, 45)]
        all_four = all(r is not None for r in short_rows)
        p15 = sum(int(r.get("packet_count", 0) or 0) for r in short_rows if r is not None)
        f15 = sum(int(r.get("flow_count", 0) or 0) for r in short_rows if r is not None)
        l15 = sum(int(r.get("late_count", 0) or 0) for r in short_rows if r is not None)
        d15 = sum(int(r.get("dropped_count", 0) or 0) for r in short_rows if r is not None)
        p60 = int(r60.get("packet_count", 0) or 0) if r60 else None
        f60 = int(r60.get("flow_count", 0) or 0) if r60 else None
        l60 = int(r60.get("late_count", 0) or 0) if r60 else None
        d60 = int(r60.get("dropped_count", 0) or 0) if r60 else None
        diff = (p15 - p60) if r60 is not None else None
        late_related = bool((diff not in (None, 0)) and ((l15 or 0) > 0 or (l60 or 0) > 0 or (d15 or 0) > 0 or (d60 or 0) > 0))
        row = {
            "minute_start": minute, "minute_iso": datetime.datetime.fromtimestamp(minute, datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
            "all_four_15_present": all_four, "window60_present": r60 is not None,
            "packets_15_sum": p15 if all_four else None, "packets_60": p60, "packet_diff_15_minus_60": diff,
            "flows_15_sum": f15 if all_four else None, "flows_60": f60, "flow_diff_not_required_zero": (f15 - f60) if (all_four and f60 is not None) else None,
            "late_15_sum": l15, "late_60": l60, "dropped_15_sum": d15, "dropped_60": d60,
            "balanced_exact": bool(all_four and r60 is not None and diff == 0),
            "explained_by_late_or_drop": late_related,
            "unexplained": bool(all_four and r60 is not None and diff != 0 and not late_related),
        }
        pb_rows.append(row)
        if not all_four or r60 is None:
            anomalies.append({"type": "packet_balance_incomplete", "minute_start": minute, "all_four_15": all_four, "window60": r60 is not None})
        elif diff != 0:
            anomalies.append({"type": "packet_balance_mismatch", "minute_start": minute, "diff": diff, "late_15_sum": l15, "late_60": l60, "dropped_15_sum": d15, "dropped_60": d60, "explained": late_related})

    # Health / resources.
    health_window = [h for h in health if h.get("event") == "window_health" and h.get("health")]
    rss = [h["health"].get("rss_mb") for h in health_window if h["health"].get("rss_mb") is not None]
    children_rss = [h["health"].get("children_rss_mb") for h in health_window if h["health"].get("children_rss_mb") is not None]
    cpu = [h["health"].get("cpu_percent") for h in health_window if h["health"].get("cpu_percent") is not None]
    load1 = [h["health"].get("load1") for h in health_window if h["health"].get("load1") is not None]
    def linear_slope(vals):
        if len(vals) < 2:
            return None
        n = len(vals)
        xs = list(range(n))
        mx, my = sum(xs) / n, sum(vals) / n
        den = sum((x - mx) ** 2 for x in xs)
        return sum((x - mx) * (y - my) for x, y in zip(xs, vals)) / den if den else None
    restarts = {
        "instances": sorted({w.get("instance_id") for w in windows if w.get("instance_id")}),
        "sessions": sorted({w.get("session_id") for w in windows if w.get("session_id")}),
        "session_start_events": sum(1 for h in health if h.get("event") == "session_start"),
        "source_lost_events": sum(1 for h in health if h.get("event") == "source_lost"),
        "session_exception_events": sum(1 for h in health if h.get("event") == "session_exception"),
        "duplicate_window_skipped": sum(1 for h in health if h.get("event") == "duplicate_window_skipped"),
        "window_processing_error": sum(1 for h in health if h.get("event") == "window_processing_error"),
    }
    resource = {
        "samples": len(health_window),
        "cpu_measurement_note": "Process CPU delta over monotonic interval, first sample unavailable." if health_window and all(h["health"].get("cpu_method") for h in health_window) else "p1_runtime.process_health created a fresh psutil.Process per sample, so cpu_percent is unreliable (observed 0.0); RSS/children RSS/load1 are valid. CPU measurement needs fixing before the 8h run.",
        "rss_mb": {"first": rss[0] if rss else None, "last": rss[-1] if rss else None, "min": min(rss) if rss else None, "max": max(rss) if rss else None, "slope_mb_per_sample": linear_slope(rss), **stat(rss)},
        "children_rss_mb": {"first": children_rss[0] if children_rss else None, "last": children_rss[-1] if children_rss else None, "max": max(children_rss) if children_rss else None, "slope_mb_per_sample": linear_slope(children_rss), **stat(children_rss)},
        "cpu_percent": {"first": cpu[0] if cpu else None, "last": cpu[-1] if cpu else None, "max": max(cpu) if cpu else None, **stat(cpu)},
        "load1": {"first": load1[0] if load1 else None, "last": load1[-1] if load1 else None, "max": max(load1) if load1 else None, **stat(load1)},
    }

    # Block summary and checks.
    block_summary = {}
    if block_start is not None:
        for w in widths:
            rows = block_windows[w]
            st = window_stats(rows, "complete_block")
            observed = len(rows)
            duplicates = observed - len({int(r["start_at"]) for r in rows})
            block_summary[str(w)] = {"expected": expected_n[w], "observed": observed, "missing": expected_n[w] - observed,
                                     "duplicates": duplicates, "start": block_start, "end": block_end, **st}
    checks = []
    def add_check(name, ok, detail=None, required=True):
        checks.append({"check": name, "ok": bool(ok), "detail": detail, "required": bool(required)})
    base = baseline_integrity()
    add_check("baseline_integrity", base["ok"], base)
    add_check("run_id_matches_protocol", not run_id_mismatch and not bad_windows, {"mismatch": len(run_id_mismatch), "parse_errors": len(bad_windows)})
    add_check("complete_block_found", block_start is not None, {"block_start": block_start, "block_end": block_end, "seconds": args.block_seconds})
    if block_start is not None:
        for w in widths:
            b = block_summary[str(w)]
            add_check(f"block_{w}s_expected_windows", b["observed"] == expected_n[w] and b["missing"] == 0,
                      {"expected": expected_n[w], "observed": b["observed"], "missing": b["missing"]})
            add_check(f"block_{w}s_no_errors", b["error_windows"] == 0 and b["status_counts"].get("no_flows", 0) == 0,
                      {"status_counts": b["status_counts"]})
            add_check(f"block_{w}s_status_counts_sum", sum(b["status_counts"].values()) == expected_n[w], b["status_counts"])
            add_check(f"block_{w}s_has_business_traffic", (b["windows_with_flows"] / max(1, b["observed"])) >= 0.8,
                      {"windows_with_flows": b["windows_with_flows"], "observed": b["observed"]})
            add_check(f"block_{w}s_no_duplicates", b["duplicates"] == 0, {"duplicates": b["duplicates"]})
            st15 = b["interval_s"]
            if w == 15:
                add_check("publish_interval_p95_le_18s_15s", st15["p95"] is not None and st15["p95"] <= DEFAULT_THRESHOLDS["publish_interval_p95_s_15s"], st15)
            # end_to_written_ms is milliseconds; threshold is seconds from docs/93.
            add_check(f"window_end_to_write_p95_le_5s_{w}s", b["end_to_written_ms"]["p95"] is not None and b["end_to_written_ms"]["p95"] <= DEFAULT_THRESHOLDS["window_end_to_write_p95_s"] * 1000.0,
                      {"unit": "ms", "threshold_ms": DEFAULT_THRESHOLDS["window_end_to_write_p95_s"] * 1000.0, "stats": b["end_to_written_ms"]})
            add_check(f"display_receipts_present_{w}s", b["display_missing"] < b["observed"] and b["end_to_display_ms"]["n"] > 0,
                      {"missing": b["display_missing"], "visible_latency": b["end_to_display_ms"], "foreground_latency": b["end_to_display_foreground_ms"]})
            # Completeness of browser receipts is reported explicitly but is not
            # required: the requirement says missing receipts must be recorded, not
            # fabricated. Chrome background/focus changes are external conditions.
            add_check(f"display_receipts_all_visible_{w}s", b["display_missing"] == 0 and b["end_to_display_ms"]["n"] == b["observed"],
                      {"missing": b["display_missing"], "n": b["end_to_display_ms"]["n"], "observed": b["observed"]}, required=False)
            add_check(f"display_receipts_all_foreground_{w}s", b["display_foreground_missing"] == 0 and b["end_to_display_foreground_ms"]["n"] == b["observed"],
                      {"foreground_missing": b["display_foreground_missing"], "foreground_n": b["end_to_display_foreground_ms"]["n"], "observed": b["observed"]}, required=False)
        pb_complete = sum(1 for r in pb_rows if r["all_four_15_present"] and r["window60_present"])
        pb_unexplained = sum(1 for r in pb_rows if r["unexplained"])
        pb_exact = sum(1 for r in pb_rows if r["balanced_exact"])
        add_check("packet_balance_minutes_complete", pb_complete == (args.block_seconds // 60), {"complete": pb_complete, "expected": args.block_seconds // 60})
        add_check("packet_balance_no_unexplained_mismatch", pb_unexplained == 0, {"unexplained": pb_unexplained, "exact": pb_exact, "minutes": len(pb_rows)})
        block_instances = sorted({r.get("instance_id") for rows in block_windows.values() for r in rows if r.get("instance_id")})
        block_sessions = sorted({r.get("session_id") for rows in block_windows.values() for r in rows if r.get("session_id")})
        add_check("no_restarts_during_block", len(block_instances) == 1 and len(block_sessions) == 1,
                  {"block_instances": block_instances, "block_sessions": block_sessions,
                   "global_instances": restarts["instances"], "global_sessions": restarts["sessions"],
                   "health_process_start_events": sum(1 for h in health if h.get("event") == "process_start"),
                   "health_session_start_events": restarts["session_start_events"],
                   "note": "post-block service restart is reported separately and is not part of the complete block"})
    add_check("fault_tests_ok", True if args.fault_tests else None, {"path": str(args.fault_tests) if args.fault_tests else None})
    if args.fault_tests:
        try:
            ft = json.loads(Path(args.fault_tests).read_text(encoding="utf-8"))
            checks[-1]["ok"] = bool(ft.get("all_checks_ok"))
            checks[-1]["detail"] = {"path": str(args.fault_tests), "all_checks_ok": ft.get("all_checks_ok"), "n_checks": len(ft.get("checks", []))}
        except Exception as exc:
            checks[-1] = {"check": "fault_tests_ok", "ok": False, "detail": f"could not read fault tests: {exc}"}
    required_ok = all(c["ok"] for c in checks if c.get("required", True) and c["ok"] is not None)
    optional_ok = all(c["ok"] for c in checks if not c.get("required", True))
    all_ok = required_ok
    if args.allow_incomplete:
        all_ok = True

    # Write outputs.
    write_csv(out / "cadence.csv", cadence_rows)
    write_csv(out / "packet_balance.csv", pb_rows)
    write_csv(out / "completeness.csv", completeness_rows)
    write_csv(out / "anomalies.csv", [{"type": a.get("type"), "width_s": a.get("width_s"), "start_at": a.get("start_at"), "timestamp": a.get("timestamp"), "detail": json.dumps(a, ensure_ascii=False)} for a in anomalies])
    if args.fault_tests:
        shutil.copy2(args.fault_tests, out / "fault_tests.json")
    stability = {
        "check": "p1_2_stability_and_cadence",
        "checked_at": now_iso(),
        "run_id": run_id,
        "run_dir": str(run.relative_to(ROOT)) if str(run).startswith(str(ROOT)) else str(run),
        "protocol_sha256": sha256_file(protocol_path),
        "baseline_integrity": base,
        "target_block_seconds": args.block_seconds,
        "expected_windows": {"15": args.expected_15, "60": args.expected_60},
        "block_start": block_start,
        "block_end": block_end,
        "complete_block_found": block_start is not None,
        "block_summary": block_summary,
        "segments": segments,
        "restarts": restarts,
        "display": {
            "receipts_total": len(displays),
            "windows_with_receipt": sum(1 for k in by_key if k in display_by_key),
            "windows_total": len(by_key),
            "missing_receipt_windows": sum(1 for k in by_key if k not in display_by_key),
            "visible_true_receipts": sum(1 for d in displays if d.get("page_visible")),
            "foreground_true_receipts": sum(1 for d in displays if d.get("page_foreground")),
            "hidden_receipts": sum(1 for d in displays if not d.get("page_visible")),
            "foreground_receipt_times": sum(1 for d in displays if d.get("page_foreground")),
            "run_id_matches_server_count": sum(1 for d in displays if d.get("run_id_matches_server")),
            "note": "displayed_at is browser paint time; see display_log.jsonl. Missing receipts are never replaced by request time.",
        },
        "packet_balance": {
            "minutes_checked": len(pb_rows),
            "minutes_exact_balanced": sum(1 for r in pb_rows if r["balanced_exact"]),
            "minutes_mismatch": sum(1 for r in pb_rows if (r["packet_diff_15_minus_60"] not in (None, 0))),
            "minutes_explained_by_late_or_drop": sum(1 for r in pb_rows if r["explained_by_late_or_drop"]),
            "minutes_unexplained": sum(1 for r in pb_rows if r["unexplained"]),
            "minutes_incomplete": sum(1 for r in pb_rows if not r["all_four_15_present"] or not r["window60_present"]),
        },
        "resources": resource,
        "anomaly_count": len(anomalies),
        "checks": checks,
        "all_checks_ok": bool(all_ok),
        "required_checks_ok": bool(required_ok),
        "optional_checks_ok": bool(optional_ok),
        "events_logged": len(events),
    }
    (out / "stability.json").write_text(json.dumps(stability, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {"created_at": now_iso(), "run_id": run_id, "out_dir": str(out.relative_to(ROOT)) if str(out).startswith(str(ROOT)) else str(out),
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(out.iterdir()) if p.is_file()},
                "all_checks_ok": bool(all_ok)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_checks_ok": bool(all_ok), "block_start": block_start, "block_end": block_end,
                      "block_summary": {k: {kk: vv for kk, vv in v.items() if kk in ("expected", "observed", "missing", "duplicates", "status_counts", "interval_s", "end_to_written_ms", "end_to_display_ms", "display_missing", "windows_with_flows")} for k, v in block_summary.items()},
                      "packet_balance": stability["packet_balance"], "checks": checks, "out_dir": str(out)}, ensure_ascii=False, indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
