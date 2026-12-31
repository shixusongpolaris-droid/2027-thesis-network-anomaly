#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M0 read-only archive/audit for the new-version P1 20-minute short test.

Checks the pre-registered block from the appended run logs:
  * complete aligned grid, uniqueness by run/instance/session/width/start
  * model and frozen rule hashes, alert policy
  * actual history counts (cold start vs full 60-step history)
  * empty/late/error/reconnect/alert/event counters
  * window-end-to-publish/write latencies and browser receipt coverage
  * optional stopped-early long-run archive

Missing browser receipts are reported as missing and are NEVER filled with zero
or request time. This script only reads input logs; it writes a new output dir
and refuses to overwrite.

Usage:
  .venv/bin/python -B scripts/p2/m0_short_test.py \
      --run-dir results/p1/p1_v2_20m_20261230_0950 \
      --out-dir results/p2/m0_p1_v2_20m_20261230_0950 \
      --stopped-run-dir results/p1/p1_v2_20m8h_20261230_0936 \
      --block-start 1798595400 --block-seconds 1200
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab"))
from p1_check_run import read_jsonl, stat  # noqa: E402

TZ = datetime.timezone(datetime.timedelta(hours=8))
SHORT_RUN_RULES = ROOT / "lab/fixtures/p1_thresholds_15s.json"
ALERT_POLICY = "frozen_victim7_15s"


def now_iso() -> str:
    return datetime.datetime.now(TZ).isoformat(timespec="seconds")


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_iso(s):
    if not s:
        return None
    try:
        return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def iso_epoch_ms(s):
    d = parse_iso(s)
    return None if d is None else int(round(d.timestamp() * 1000))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stopped-run-dir", default=None)
    ap.add_argument("--block-start", type=int, default=None)
    ap.add_argument("--block-seconds", type=int, default=1200)
    ap.add_argument("--expected-15", type=int, default=80)
    ap.add_argument("--expected-60", type=int, default=20)
    args = ap.parse_args()

    run = Path(args.run_dir)
    if not run.is_absolute():
        run = ROOT / run
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise SystemExit(f"refusing to overwrite out dir: {out}")
    protocol_path = run / "protocol.json"
    if not protocol_path.is_file():
        raise SystemExit(f"protocol.json missing: {protocol_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    run_id = protocol["run_id"]
    block_start = args.block_start if args.block_start is not None else protocol.get("target", {}).get("planned_start_at")
    if block_start is None:
        raise SystemExit("block start not in protocol and not passed")
    block_start = int(block_start)
    block_end = block_start + int(args.block_seconds)
    expected_n = {15: args.expected_15, 60: args.expected_60}

    windows_raw, bad_windows = read_jsonl(run / "window_log.jsonl")
    health, bad_health = read_jsonl(run / "health_log.jsonl")
    events, bad_events = read_jsonl(run / "event_log.jsonl")
    displays_raw, bad_display = read_jsonl(run / "display_log.jsonl")
    windows = [w for w in windows_raw if w.get("run_id") == run_id]
    wrong_run_windows = [w for w in windows_raw if w.get("run_id") != run_id]
    displays = [d for d in displays_raw if d.get("run_id") == run_id]
    other_run_displays = [d for d in displays_raw if d.get("run_id") != run_id]
    events = [e for e in events if e.get("run_id") == run_id] if events else []

    frozen_rules_sha = sha256_path(SHORT_RUN_RULES)
    checks: list[dict] = []

    def add(name: str, ok: bool, detail=None, required: bool = True):
        checks.append({"check": name, "ok": bool(ok), "required": required, "detail": detail})

    add("protocol_exists", protocol_path.is_file(), {"path": str(protocol_path), "sha256": sha256_path(protocol_path)})
    add("block_matches_protocol_target", block_start == int(protocol.get("target", {}).get("planned_start_at", -1))
        and int(args.block_seconds) == int(protocol.get("target", {}).get("target_seconds", -1)),
        {"block_start": block_start, "block_start_iso": datetime.datetime.fromtimestamp(block_start, TZ).isoformat(),
         "block_end": block_end, "block_end_iso": datetime.datetime.fromtimestamp(block_end, TZ).isoformat(),
         "protocol_target": protocol.get("target")})

    process_starts = [h for h in health if h.get("event") == "process_start"]
    session_starts = [h for h in health if h.get("event") == "session_start"]
    health_errors = [h for h in health if h.get("event") == "error" or h.get("error")]
    alert_policies = sorted({str(h.get("alert_policy")) for h in process_starts if h.get("alert_policy") is not None})
    add("alert_policy_is_frozen_victim7_15s", alert_policies == [ALERT_POLICY], {"policies": alert_policies})
    add("frozen_rules_file_matches_expected_policy",
        frozen_rules_sha == "29069366172038331a3f7e67270897c2a358284c9421152b3977f9e14cbfdb35",
        {"file": str(SHORT_RUN_RULES.relative_to(ROOT)), "sha256": frozen_rules_sha})

    log_rows = {"window": len(windows_raw), "health": len(health), "event": len(events), "display": len(displays_raw)}
    add("jsonl_parse_errors_zero", not (bad_windows or bad_health or bad_events or bad_display),
        {"window": bad_windows, "health": bad_health, "event": bad_events, "display": bad_display,
         "row_counts": log_rows})
    add("window_run_id_matches_protocol", not wrong_run_windows, {"wrong_run_windows": len(wrong_run_windows)})

    # Model files: protocol hash == current file hash == every in-block row hash.
    models = protocol.get("models", {})
    model_checks = {}
    for w in (15, 60):
        key = f"{w}s"
        entry = models.get(key, {})
        path_rel = entry.get("path")
        path = ROOT / path_rel if path_rel else None
        actual = sha256_path(path) if path and path.is_file() else None
        model_checks[key] = {
            "path": path_rel, "protocol_sha256": entry.get("sha256"),
            "actual_file_sha256": actual,
            "file_exists": bool(path and path.is_file()),
            "file_matches_protocol": bool(actual and actual == entry.get("sha256")),
        }
    add("model_files_match_protocol", all(v["file_matches_protocol"] for v in model_checks.values()), model_checks)

    width_results = {}
    for w in (15, 60):
        expected_starts = list(range(block_start, block_end, w))
        all_w = sorted([x for x in windows if int(x["width_s"]) == w], key=lambda x: int(x["start_at"]))
        in_block = [x for x in all_w if block_start <= int(x["start_at"]) < block_end]
        starts = [int(x["start_at"]) for x in in_block]
        dup_starts = sorted({s for s in starts if starts.count(s) > 1})
        observed_set = set(starts)
        missing = [s for s in expected_starts if s not in observed_set]
        unexpected = sorted(observed_set - set(expected_starts))
        key_instances = sorted({str(x.get("instance_id")) for x in in_block})
        key_sessions = sorted({str(x.get("session_id")) for x in in_block})
        status_counts = {}
        for x in in_block:
            st = str(x.get("status"))
            status_counts[st] = status_counts.get(st, 0) + 1
        errors = [x for x in in_block if x.get("status") == "error"]
        empty = [x for x in in_block if x.get("status") == "empty"]
        no_flows = [x for x in in_block if x.get("status") == "no_flows"]
        model_vals = sorted({str(x.get("model_sha256")) for x in in_block})
        rule_vals = sorted({str(x.get("rules_sha256")) for x in in_block})
        legacy_alert_vals = sorted({str(x.get("legacy_alert")) for x in in_block})
        feature_vals = sorted({str(x.get("feature_version")) for x in in_block})
        alert_rows = [x for x in in_block if bool(x.get("alert"))]
        trigger_updates = sum(1 for x in in_block if x.get("trigger_classes"))
        new_events = sum(1 for x in in_block if x.get("new_events"))
        recovered_events = sum(1 for x in in_block if x.get("recovered_events"))
        interrupted_events = sum(1 for x in in_block if x.get("interrupted_events"))
        late_count = sum(int(x.get("late_count") or 0) for x in in_block)
        dropped_count = sum(int(x.get("dropped_count") or 0) for x in in_block)
        publish_latency = []
        for x in in_block:
            d = parse_iso(x.get("published_at"))
            if d is not None:
                publish_latency.append((d.timestamp() - (int(x["start_at"]) + w)) * 1000.0)
        end_to_written = [float(x["end_to_written_ms"]) for x in in_block if x.get("end_to_written_ms") is not None]
        history_available = [int(x.get("history_available_steps") or 0) for x in in_block]
        history_steps = [int(x.get("history_steps") or 0) for x in in_block]
        history_span = [int(x.get("history_span_s") or 0) for x in in_block]
        history_nonempty = [int(x.get("history_nonempty_steps") or 0) for x in in_block]
        history_missing = [int(x.get("history_missing_steps") or 0) for x in in_block]
        history_gap_true = sum(1 for x in in_block if x.get("history_gap") is True)
        warmup_true = [x for x in in_block if x.get("warmup") is True]
        full_starts = [int(x["start_at"]) for x in in_block if int(x.get("history_available_steps") or 0) >= int(x.get("history_steps") or 0) > 0]
        first_full = full_starts[0] if full_starts else None
        first_full_iso = datetime.datetime.fromtimestamp(first_full, TZ).isoformat() if first_full is not None else None
        # display join (all receipts for this run; visible/foreground pick earliest corrected)
        display_by_key = {}
        for d in displays:
            display_by_key.setdefault((int(d["width_s"]), int(d["start_at"])), []).append(d)
        missing_receipts = 0
        visible_receipts = 0
        foreground_receipts = 0
        hidden_only = 0
        end_to_display = []
        end_to_display_fg = []
        for x in in_block:
            key = (w, int(x["start_at"]))
            rs = display_by_key.get(key, [])
            if not rs:
                missing_receipts += 1
                continue
            visible = [r for r in rs if r.get("page_visible")]
            foreground = [r for r in rs if r.get("page_foreground")]
            pick = min(visible or rs, key=lambda r: r.get("displayed_epoch_corrected_ms") or 10**18)
            if pick.get("page_visible"):
                visible_receipts += 1
                end_to_display.append(float(pick["end_to_display_ms"]))
                if pick.get("page_foreground"):
                    foreground_receipts += 1
                    end_to_display_fg.append(float(pick["end_to_display_ms"]))
            else:
                hidden_only += 1
        # extra display receipts in block that have no matching width/start
        unmatched_display = [d for d in displays if int(d.get("width_s", -1)) == w and block_start <= int(d.get("start_at", -1)) < block_end
                             and (int(d.get("width_s", -1)), int(d.get("start_at", -1))) not in {(w, s) for s in expected_starts}]
        rec = {
            "width_s": w,
            "expected_windows": len(expected_starts),
            "observed_windows": len(in_block),
            "missing_windows": missing,
            "unexpected_starts": unexpected,
            "duplicate_starts": dup_starts,
            "status_counts": status_counts,
            "error_windows": len(errors),
            "empty_windows": len(empty),
            "no_flows_windows": len(no_flows),
            "alert_windows": len(alert_rows),
            "trigger_updates": trigger_updates,
            "new_events_rows": new_events,
            "recovered_events_rows": recovered_events,
            "interrupted_events_rows": interrupted_events,
            "late_count": late_count,
            "dropped_count": dropped_count,
            "instances": key_instances,
            "sessions": key_sessions,
            "model_hashes": model_vals,
            "rules_hashes": rule_vals,
            "legacy_alert_values": legacy_alert_vals,
            "feature_versions": feature_vals,
            "history": {
                "configured_steps": sorted(set(history_steps)),
                "min_available": min(history_available) if history_available else None,
                "max_available": max(history_available) if history_available else None,
                "min_span_s": min(history_span) if history_span else None,
                "max_span_s": max(history_span) if history_span else None,
                "min_nonempty_steps": min(history_nonempty) if history_nonempty else None,
                "max_nonempty_steps": max(history_nonempty) if history_nonempty else None,
                "max_missing_steps": max(history_missing) if history_missing else None,
                "history_gap_true_count": history_gap_true,
                "warmup_true_count": len(warmup_true),
                "warmup_false_count": len(in_block) - len(warmup_true),
                "full_history_windows_in_block": len(full_starts),
                "first_full_history_start": first_full,
                "first_full_history_iso": first_full_iso,
                "session_first_window": None,
            },
            "publish_interval_ms": stat(([(int(in_block[i]["start_at"]) - int(in_block[i-1]["start_at"])) * 1000.0 for i in range(1, len(in_block))])),
            "end_to_published_ms": stat(publish_latency),
            "end_to_written_ms": stat(end_to_written),
            "display": {
                "expected": len(expected_starts),
                "missing_receipts": missing_receipts,
                "visible_receipts": visible_receipts,
                "foreground_receipts": foreground_receipts,
                "hidden_only_receipts": hidden_only,
                "visible_coverage": (visible_receipts / len(expected_starts)) if expected_starts else None,
                "foreground_coverage": (foreground_receipts / len(expected_starts)) if expected_starts else None,
                "end_to_display_ms": stat(end_to_display),
                "end_to_display_foreground_ms": stat(end_to_display_fg),
                "unmatched_receipts_in_block": len(unmatched_display),
                "fill_policy": "missing remains missing/unknown; no zero filling; request time is never displayed_at",
            },
        }
        # cold start from the very first window of this width in the whole run/session
        if all_w:
            first = all_w[0]
            rec["history"]["session_first_window"] = {
                "start_at": int(first["start_at"]),
                "start_iso": datetime.datetime.fromtimestamp(int(first["start_at"]), TZ).isoformat(),
                "history_available_steps": int(first.get("history_available_steps") or 0),
                "warmup": first.get("warmup"),
                "in_block": block_start <= int(first["start_at"]) < block_end,
            }
        width_results[str(w)] = rec

        add(f"{w}s_complete_block_grid", len(in_block) == len(expected_starts) and not missing and not unexpected,
            {"expected": len(expected_starts), "observed": len(in_block), "missing_count": len(missing),
             "missing_samples": missing[:10], "unexpected": unexpected[:10]})
        add(f"{w}s_no_duplicates", not dup_starts, {"duplicate_starts": dup_starts})
        add(f"{w}s_all_status_ok", len(in_block) == len(expected_starts) and not errors and not empty and not no_flows,
            {"status_counts": status_counts, "errors": len(errors), "empty": len(empty), "no_flows": len(no_flows)})
        add(f"{w}s_single_instance_session", len(key_instances) == 1 and len(key_sessions) == 1,
            {"instances": key_instances, "sessions": key_sessions})
        add(f"{w}s_model_hash_matches_protocol",
            model_vals == [models.get(f"{w}s", {}).get("sha256")] and model_checks[f"{w}s"]["file_matches_protocol"],
            {"row_hashes": model_vals, "protocol": models.get(f"{w}s", {}).get("sha256"),
             "actual_file": model_checks[f"{w}s"]["actual_file_sha256"]})
        if w == 15:
            add("15s_rule_hash_matches_frozen", rule_vals == [frozen_rules_sha],
                {"row_hashes": rule_vals, "frozen_file": frozen_rules_sha, "policy": alert_policies})
        else:
            # The 60s branch is the legacy single-window reference (docs/106): it has no
            # frozen_victim7_15s event-rule snapshot, so rules_sha256 is intentionally null.
            # Its model hash is still checked above; alert policy cannot be attributed to 15s rules.
            add("60s_branch_is_legacy_reference_without_15s_rule_snapshot",
                rule_vals in ([], ["None"]) and legacy_alert_vals in (["None"], ["False"]),
                {"row_rules_hashes": rule_vals, "legacy_alert_values": legacy_alert_vals,
                 "note": "60s reference retains legacy single-window alert path (docs/106); do not attribute 15s vs 60s alert differences to window width."})
        add(f"{w}s_feature_version_recorded", feature_vals == [protocol.get("history", {}).get("protocol")],
            {"row_values": feature_vals, "protocol": protocol.get("history", {}).get("protocol")})
        # history consistency: counts monotonic and bounded by configured steps
        bounded = all(0 <= a <= (history_steps[i] if history_steps[i] else 10**9) for i, a in enumerate(history_available))
        add(f"{w}s_history_counts_monotonic_bounded",
            bounded and all(history_available[i] >= history_available[i-1] for i in range(1, len(history_available))),
            {"first": history_available[:3], "last": history_available[-3:], "max": max(history_available) if history_available else None,
             "configured_steps": sorted(set(history_steps))})
        add(f"{w}s_history_span_matches_available_steps_no_gaps",
            all(span == avail * w for span, avail in zip(history_span, history_available))
            and all(m == 0 for m in history_missing) and history_gap_true == 0,
            {"span_first": history_span[:3], "span_last": history_span[-3:],
             "available_first": history_available[:3], "available_last": history_available[-3:],
             "max_span_s": max(history_span) if history_span else None,
             "max_missing_steps": max(history_missing) if history_missing else None,
             "history_gap_true_count": history_gap_true})
        if w == 15:
            add("15s_reaches_full_60_step_history_inside_block", len(full_starts) > 0,
                {"full_windows": len(full_starts), "first_full": first_full_iso,
                 "cold_start": rec["history"]["session_first_window"]})
        else:
            add("60s_cannot_reach_full_60_step_history_in_20m", not full_starts,
                {"max_available": rec["history"]["max_available"], "warmup_true_count": rec["history"]["warmup_true_count"],
                 "full_windows": len(full_starts),
                 "note": "60 steps x 60 s = 60 min; 20-min block cannot fill cold-start history"})

    event_summary = {
        "event_log_rows_this_run": len(events),
        "event_count": len(events),
        "by_class": {},
        "recovered_in_event_log": sum(1 for e in events if e.get("recovered_at")),
    }
    for e in events:
        k = str(e.get("type") or e.get("attack") or e.get("class") or "unknown")
        event_summary["by_class"][k] = event_summary["by_class"].get(k, 0) + 1

    alert_windows_total = sum(v["alert_windows"] for v in width_results.values())
    zero_alarm_T_hours = args.block_seconds / 3600.0
    poisson_upper_95_per_hour = -math.log(0.05) / zero_alarm_T_hours if zero_alarm_T_hours > 0 else None
    zero_alert_summary = {
        "alert_windows_total_15s_plus_60s": alert_windows_total,
        "shared_normal_background_seconds": args.block_seconds,
        "effective_normal_monitoring_hours_T": zero_alarm_T_hours,
        "branch_hours_note": "15s and 60s share the same traffic; do NOT add their hours together.",
        "poisson_one_sided_95_upper_rate_per_hour_if_zero_events": poisson_upper_95_per_hour,
        "assumptions": "pre-fixed observation duration; events approximately independent; constant rate; -ln(0.05)/T. Scripted/repeated background traffic may violate independence; this is not an attack-recall or first-detection metric.",
        "attack_recall": None,
        "attack_accuracy": None,
        "first_detection_latency": None,
        "reason": "normal-only background has no attack ground truth; do not evaluate attack recall/accuracy/first detection on it.",
    }

    # Health / session summary for the whole run.
    health_summary = {
        "process_starts": len(process_starts),
        "session_starts": len(session_starts),
        "health_error_events": len(health_errors),
        "unique_instances": sorted({str(h.get("instance_id")) for h in health if h.get("instance_id")}),
        "unique_sessions": sorted({str(h.get("session_id")) for h in session_starts if h.get("session_id")}),
        "source_pids": sorted({str(h.get("source_pid")) for h in health if h.get("source_pid") is not None}),
        "sessions_total_max": max([int(h.get("sessions_total") or 0) for h in health] or [0]),
        "health_errors_max": max([int(h.get("health_errors") or 0) for h in health] or [0]),
        "error_count_max": max([int(h.get("error_count") or 0) for h in health] or [0]),
    }
    add("single_process_and_session_overall", health_summary["process_starts"] == 1 and health_summary["session_starts"] == 1,
        health_summary)
    add("no_health_or_window_errors", health_summary["health_error_events"] == 0 and
        sum(v["error_windows"] for v in width_results.values()) == 0, health_summary)

    # Long-run stop archive.
    long_archive = None
    if args.stopped_run_dir:
        lr = Path(args.stopped_run_dir)
        if not lr.is_absolute():
            lr = ROOT / lr
        lp = lr / "protocol.json"
        if lp.is_file():
            lproto = json.loads(lp.read_text(encoding="utf-8"))
            lw, lbad = read_jsonl(lr / "window_log.jsonl")
            lh, _ = read_jsonl(lr / "health_log.jsonl")
            ld, _ = read_jsonl(lr / "display_log.jsonl")
            le, _ = read_jsonl(lr / "event_log.jsonl")
            stop_path = lr / "stop_manifest.json"
            stop = json.loads(stop_path.read_text(encoding="utf-8")) if stop_path.is_file() else None
            lw = [x for x in lw if x.get("run_id") == lproto.get("run_id")]
            lw_sorted = sorted(lw, key=lambda x: (int(x["width_s"]), int(x["start_at"])))
            l_hashes = {}
            for name in ["protocol.json", "launch_plan.json", "launch_manifest.json", "background_manifest.json",
                         "window_log.jsonl", "health_log.jsonl", "event_log.jsonl", "display_log.jsonl"]:
                p = lr / name
                l_hashes[name] = {"exists": p.is_file(), "sha256": sha256_path(p) if p.is_file() else None,
                                  "bytes": p.stat().st_size if p.is_file() else None}
            first_start = min((int(x["start_at"]) for x in lw), default=None)
            last_start = max((int(x["start_at"]) for x in lw), default=None)
            last_end = max((int(x["start_at"]) + int(x["width_s"]) for x in lw), default=None)
            long_archive = {
                "run_dir": str(lr),
                "run_id": lproto.get("run_id"),
                "planned_start_iso": lproto.get("target", {}).get("planned_start_iso"),
                "planned_long_run": lproto.get("long_run"),
                "stopped": stop is not None,
                "stop_manifest": stop,
                "actual_observed": {
                    "first_start": first_start,
                    "first_start_iso": datetime.datetime.fromtimestamp(first_start, TZ).isoformat() if first_start else None,
                    "last_start": last_start,
                    "last_start_iso": datetime.datetime.fromtimestamp(last_start, TZ).isoformat() if last_start else None,
                    "last_window_end": last_end,
                    "last_window_end_iso": datetime.datetime.fromtimestamp(last_end, TZ).isoformat() if last_end else None,
                    "window_records": len(lw),
                    "width_counts": {str(w): sum(1 for x in lw if int(x["width_s"]) == w) for w in (15, 60)},
                    "status_counts": {s: sum(1 for x in lw if x.get("status") == s) for s in sorted({str(x.get("status")) for x in lw})},
                    "display_receipts_this_run": len([d for d in ld if d.get("run_id") == lproto.get("run_id")]),
                    "event_log_rows": len(le),
                    "health_events": {e: sum(1 for h in lh if h.get("event") == e) for e in sorted({str(h.get("event")) for h in lh})},
                },
                "status": "stopped_early_not_evaluable_as_20m_or_8h",
                "note": "Stop was a user-requested stop of the shared 8h run at 09:47:58, before the 20-minute block completed. Raw logs are preserved; do not merge with the fresh 09:50-10:10 run or report as a completed 8h run.",
                "log_hashes": l_hashes,
            }
        else:
            long_archive = {"run_dir": str(lr), "error": "protocol.json missing"}
    add("long_run_archive_recorded", long_archive is not None, {"present": long_archive is not None})
    add("long_run_marked_not_completed", bool(long_archive and long_archive.get("status") == "stopped_early_not_evaluable_as_20m_or_8h"),
        {"status": long_archive.get("status") if long_archive else None})

    # Log hashes and file inventory for the short run.
    log_hashes = {}
    for name in ["protocol.json", "launch_plan.json", "launch_manifest.json", "background_manifest.json",
                 "window_log.jsonl", "health_log.jsonl", "event_log.jsonl", "display_log.jsonl"]:
        p = run / name
        log_hashes[name] = {"exists": p.is_file(), "sha256": sha256_path(p) if p.is_file() else None,
                            "bytes": p.stat().st_size if p.is_file() else None}

    required_ok = all(c["ok"] for c in checks if c["required"])
    display_complete = all(
        width_results[str(w)]["display"]["visible_receipts"] == width_results[str(w)]["expected_windows"]
        and width_results[str(w)]["display"]["foreground_receipts"] == width_results[str(w)]["expected_windows"]
        for w in (15, 60)
    )
    m0_conclusion = (
        "server_side_pass_and_display_verified" if required_ok and display_complete
        else "server_side_pass_display_unverified" if required_ok
        else "server_side_or_archive_check_failed"
    )
    summary = {
        "run_id": run_id,
        "run_dir": str(run),
        "audit_at": now_iso(),
        "guide": "docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md",
        "guide_sha256": sha256_path(ROOT / "docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md"),
        "block": {"start_at": block_start, "start_iso": datetime.datetime.fromtimestamp(block_start, TZ).isoformat(),
                  "end_at": block_end, "end_iso": datetime.datetime.fromtimestamp(block_end, TZ).isoformat(),
                  "seconds": args.block_seconds, "expected": {"15": args.expected_15, "60": args.expected_60}},
        "protocol_target": protocol.get("target"),
        "alert_policy": alert_policies,
        "frozen_rules": {"path": str(SHORT_RUN_RULES.relative_to(ROOT)), "sha256": frozen_rules_sha},
        "log_row_counts": log_rows,
        "other_run_display_receipts_ignored": len(other_run_displays),
        "widths": width_results,
        "events": event_summary,
        "zero_alert_summary": zero_alert_summary,
        "health": health_summary,
        "long_run_archive": long_archive,
        "log_hashes": log_hashes,
        "checks": checks,
        "all_required_checks_ok": required_ok,
        "required_failed": [c["check"] for c in checks if c["required"] and not c["ok"]],
        "display_verification": {
            "complete_visible_and_foreground": display_complete,
            "status": "complete" if display_complete else "missing_or_incomplete_unknown",
            "missing_receipts": {str(w): width_results[str(w)]["display"]["missing_receipts"] for w in (15, 60)},
        },
        "m0_conclusion": m0_conclusion,
        "display_note": "This run's display receipts are joined strictly by run_id + width_s + start_at. Older-run receipts in the shared display log are ignored and counted separately, never re-used.",
        "status": m0_conclusion,
    }
    out.mkdir(parents=True)
    write_json(out / "summary.json", summary)
    write_json(out / "checks.json", checks)
    write_json(out / "log_hashes.json", log_hashes)
    if long_archive is not None:
        write_json(out / "long_run_archive.json", long_archive)
    write_json(out / "manifest.json", {
        "run_id": run_id,
        "audit_at": now_iso(),
        "script": "scripts/p2/m0_short_test.py",
        "script_sha256": sha256_path(Path(__file__)),
        "input_run": str(run),
        "output_dir": str(out),
        "outputs": {p.name: sha256_path(p) for p in sorted(out.iterdir()) if p.is_file()},
        "baseline_manifest_sha256": sha256_path(ROOT / "results/activity_clock/baseline_sha256.json"),
    })
    print(json.dumps({
        "all_required_checks_ok": required_ok,
        "required_failed": summary["required_failed"],
        "block": summary["block"],
        "widths": {k: {"expected": v["expected_windows"], "observed": v["observed_windows"],
                       "status_counts": v["status_counts"], "alerts": v["alert_windows"],
                       "history_max": v["history"]["max_available"],
                       "full_windows": v["history"]["full_history_windows_in_block"],
                       "display_missing": v["display"]["missing_receipts"],
                       "display_visible": v["display"]["visible_receipts"]} for k, v in width_results.items()},
        "long_run_status": long_archive.get("status") if long_archive else None,
        "out_dir": str(out),
    }, ensure_ascii=False, indent=1))
    return 0 if required_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
