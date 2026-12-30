#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-1 continuous-time background false alarms and coverage.

VM four-class: uses a complete aligned block from a newly captured normal-only
live run (the 30-minute P1-2 acceptance run) as an independent continuous normal
background segment. Public five-class: reports a blocked audit because no
independent continuous normal/event segment has been frozen; the existing 284
mixed windows and 1,934 pure-normal minutes are explicitly NOT used as an
independent continuous test.

Outputs (per split):
  coverage.csv, window_predictions.csv, false_alarms.csv, continuous_metrics.json
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))
from p1_runtime import baseline_integrity, now_iso, sha256_file  # noqa: E402

TZ = datetime.timezone(datetime.timedelta(hours=8))
OVERSIZED_FLOWS = 15000


def read_jsonl(path: Path):
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def iso(ts):
    return datetime.datetime.fromtimestamp(ts, TZ).isoformat()


def find_block(windows, widths, target):
    starts60 = sorted(int(x["start_at"]) for x in windows if int(x["width_s"]) == 60 and int(x["start_at"]) % 60 == 0)
    for bs in starts60:
        be = bs + target
        ok = True
        for w in widths:
            need = set(range(bs, be, w))
            have = {int(x["start_at"]) for x in windows if int(x["width_s"]) == w and bs <= int(x["start_at"]) < be}
            if not need <= have:
                ok = False
                break
        if ok:
            return bs, be
    return None, None


def merge_false_alarm_events(alarm_windows, width):
    """Merge same-class alarm windows into events: same class, gap <= one window."""
    events = []
    for cls in sorted({c for w in alarm_windows for c in w["alarm_classes"]}):
        rows = sorted([w for w in alarm_windows if cls in w["alarm_classes"]], key=lambda x: x["start_at"])
        cur = None
        for w in rows:
            if cur is None or w["start_at"] - cur["last_end"] > width:
                if cur:
                    events.append(cur)
                cur = {"classes": [cls], "start_at": w["start_at"], "end_at": w["end_at"], "windows": [w["start_at"]], "last_end": w["end_at"]}
            else:
                cur["end_at"] = max(cur["end_at"], w["end_at"])
                cur["windows"].append(w["start_at"])
                cur["last_end"] = w["end_at"]
        if cur:
            events.append(cur)
    # coalesce duplicate event rows if multiple classes overlap identically
    return events


def analyze_vm(run_dir: Path, out_dir: Path, block_seconds: int):
    protocol = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
    run_id = protocol.get("run_id")
    windows = [w for w in read_jsonl(run_dir / "window_log.jsonl") if w.get("run_id") == run_id]
    by_key = {(int(w["width_s"]), int(w["start_at"])): w for w in windows}
    widths = [15, 60]
    bs, be = find_block(windows, widths, block_seconds)
    if bs is None:
        raise SystemExit(f"no complete {block_seconds}s aligned block in {run_dir}")
    vm_dir = out_dir / "vm_four_class"
    vm_dir.mkdir(parents=True, exist_ok=True)
    metrics_by_width = {}
    all_events = []
    for w in widths:
        rows = []
        expected = list(range(bs, be, w))
        for start in expected:
            end = start + w
            obs = by_key.get((w, start))
            base = {"width_s": w, "start_at": start, "end_at": end, "window_iso": iso(start),
                    "run_id": run_id, "truth": "Normal", "truth_source": "campaign_normal_only_design"}
            if obs is None:
                rows.append({**base, "observed": False, "state": "capture_interruption", "normal_denominator": False,
                             "wallclock_with_empty_denominator": False, "status": "missing", "packets": None, "flow_count": None,
                             "pred_type": None, "alert": None, "false_alarm": None, "alarm_classes": [], "reason": "no window record in complete aligned block"})
                continue
            status = obs.get("status")
            flows = int(obs.get("flow_count", 0) or 0)
            packets = int(obs.get("packet_count", 0) or 0)
            pred = obs.get("pred_type")
            alert = bool(obs.get("alert"))
            attack_types = [c for c in (obs.get("alert_types") or obs.get("types") or []) if c != "Normal"]
            false_alarm = bool(flows > 0 and status == "ok" and (alert or (pred and pred not in ("Normal", "无流量", "处理失败"))))
            if flows > OVERSIZED_FLOWS:
                state = "oversized_excluded"; nd = False; wd = False; reason = f"flow_count>{OVERSIZED_FLOWS}"
            elif status == "error":
                state = "feature_failure"; nd = False; wd = False; reason = obs.get("error")
            elif status == "empty" and packets == 0 and flows == 0:
                state = "confirmed_empty"; nd = False; wd = True; reason = "capture heartbeat present, packets=0"
            elif status in ("empty", "no_flows") and (flows == 0):
                state = "partial_or_no_complete_flows"; nd = False; wd = False; reason = f"packets={packets}, flow_count=0; not confirmed empty"
            elif status == "ok" and flows > 0:
                state = "flow_normal"; nd = True; wd = True; reason = None
            else:
                state = "unknown"; nd = False; wd = False; reason = f"unclassified status={status}"
            rows.append({**base, "observed": True, "state": state, "normal_denominator": nd,
                         "wallclock_with_empty_denominator": wd, "status": status, "packets": packets, "flow_count": flows,
                         "pred_type": pred, "alert": alert, "false_alarm": false_alarm, "alarm_classes": attack_types,
                         "reason": reason, "session_id": obs.get("session_id"), "instance_id": obs.get("instance_id"),
                         "window": obs.get("window"), "pred_counts": obs.get("pred_counts"), "mean_probs": obs.get("mean_probs")})
        expected_n = len(expected)
        states = {}
        for r in rows:
            states[r["state"]] = states.get(r["state"], 0) + 1
        if sum(states.values()) != expected_n:
            raise RuntimeError("state count mismatch")
        denom_rows = [r for r in rows if r["normal_denominator"]]
        wall_rows = [r for r in rows if r["wallclock_with_empty_denominator"]]
        fa_windows = [r for r in denom_rows if r["false_alarm"]]
        events = merge_false_alarm_events(fa_windows, w)
        for i, ev in enumerate(events, 1):
            all_events.append({"width_s": w, "event_id": f"{run_id}:{w}:FA:{i}", "classes": ev["classes"], "start_at": ev["start_at"],
                               "end_at": ev["end_at"], "window_count": len(ev["windows"]), "truth": "Normal", "first_alarm_at": min(ev["windows"])})
        effective_hours = sum(w for _ in denom_rows) / 3600.0
        wall_hours = sum(w for _ in wall_rows) / 3600.0
        metrics_by_width[str(w)] = {
            "expected_windows": expected_n, "observed_windows": sum(1 for r in rows if r["observed"]),
            "observed_coverage_rate": (sum(1 for r in rows if r["observed"]) / expected_n) if expected_n else None,
            "state_counts": states, "state_count_sum": sum(states.values()),
            "normal_denominator_windows": len(denom_rows),
            "effective_normal_coverage_rate": (len(denom_rows) / expected_n) if expected_n else None,
            "wallclock_with_empty_denominator_windows": len(wall_rows),
            "wallclock_with_empty_hours": wall_hours,
            "effective_normal_hours": effective_hours,
            "false_alarm_windows": len(fa_windows),
            "false_alarm_window_rate": (len(fa_windows) / len(denom_rows)) if denom_rows else None,
            "dedup_false_alarm_events": len(events),
            "false_alarms_per_effective_normal_hour": (len(events) / effective_hours) if effective_hours > 0 else None,
            "false_alarms_per_wallclock_with_empty_hour": (len(events) / wall_hours) if wall_hours > 0 else None,
            "event_recall_by_intensity": {"blocked": "normal-only run; no independent attack events; only false alarms reported", "total_events": 0, "hits": 0, "recall": None},
            "oversized_threshold_flows": OVERSIZED_FLOWS,
            "oversized_windows": states.get("oversized_excluded", 0),
            "restarts_instances": sorted({r.get("instance_id") for r in rows if r.get("instance_id")}),
            "restarts_sessions": sorted({r.get("session_id") for r in rows if r.get("session_id")}),
        }
        # coverage.csv
        cov_fields = ["width_s", "start_at", "end_at", "window_iso", "run_id", "observed", "state", "normal_denominator",
                      "wallclock_with_empty_denominator", "status", "packets", "flow_count", "pred_type", "alert", "false_alarm", "reason", "truth", "truth_source"]
        write_csv(vm_dir / f"coverage_{w}s.csv", [{k: r.get(k) for k in cov_fields} for r in rows], cov_fields)
        # window_predictions.csv
        pred_fields = ["width_s", "start_at", "end_at", "window_iso", "run_id", "instance_id", "session_id", "observed", "status",
                       "packets", "flow_count", "pred_type", "alert", "false_alarm", "state", "truth", "truth_source",
                       "pred_counts", "mean_probs", "reason"]
        write_csv(vm_dir / f"window_predictions_{w}s.csv", [{k: r.get(k) for k in pred_fields} for r in rows], pred_fields)
    fa_fields = ["width_s", "event_id", "classes", "start_at", "end_at", "window_count", "truth", "first_alarm_at"]
    write_csv(vm_dir / "false_alarms.csv", all_events, fa_fields)
    # combined coverage & predictions for convenience (both widths; event dedup explained below)
    combined_cov = []
    for w in widths:
        combined_cov.extend(list(csv.DictReader(open(vm_dir / f"coverage_{w}s.csv", encoding="utf-8"))))
    write_csv(vm_dir / "coverage.csv", combined_cov, list(combined_cov[0].keys()) if combined_cov else [])
    combined_pred = []
    for w in widths:
        combined_pred.extend(list(csv.DictReader(open(vm_dir / f"window_predictions_{w}s.csv", encoding="utf-8"))))
    write_csv(vm_dir / "window_predictions.csv", combined_pred, list(combined_pred[0].keys()) if combined_pred else [])
    # remove per-width duplicates? keep them as detailed tables; combined is primary.
    metrics = {
        "check": "p1_1_continuous_vm_four_class",
        "generated_at": now_iso(),
        "run_id": run_id,
        "source_run_dir": str(run_dir.relative_to(ROOT)) if str(run_dir).startswith(str(ROOT)) else str(run_dir),
        "source_truth": "normal-only background; no attack VM started; all windows are normal by campaign design",
        "independence_note": "new live capture on 2026-12-30 after model freeze; training used victim4-7 only; victim8 is the monitoring target and was not used for fitting",
        "block_start": bs, "block_end": be, "block_seconds": block_seconds,
        "grid": {"width_s": widths, "expected_windows_15": block_seconds // 15, "expected_windows_60": block_seconds // 60},
        "false_alarm_definition": "predicted attack class or alert on a normal-truth window with flows; per-class windows merged if gap <= one window",
        "event_rule": "same class, contiguous or gap <= one window; dedup per width; one event counted once",
        "window_denominator_rule": "observed, status=ok, flow_count>0, not oversized, normal truth; confirmed empty/fault/unknown excluded",
        "wallclock_rule": "normal denominator plus confirmed_empty windows; faults/unknown/oversized excluded",
        "oversized_threshold_flows": OVERSIZED_FLOWS,
        "widths": metrics_by_width,
        "all_state_totals_match_grid": all(m["state_count_sum"] == m["expected_windows"] for m in metrics_by_width.values()),
        "limitations": [
            "Only 30 minutes of normal background; no low-intensity attack events; event recall is not estimable/blocked.",
            "Normal-only live run cannot validate attack detection or label mapping; it only measures normal false alarms and capture/reporting coverage.",
            "Public five-class continuous evaluation is blocked (see public_five_class/blocked.json).",
            "Browser visible latency is reported in P1-2, not P1-1.",
        ],
        "files": {"coverage.csv": "sha256:" + sha256_file(vm_dir / "coverage.csv"), "window_predictions.csv": "sha256:" + sha256_file(vm_dir / "window_predictions.csv"), "false_alarms.csv": "sha256:" + sha256_file(vm_dir / "false_alarms.csv")},
    }
    (vm_dir / "continuous_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


def public_blocked(out_dir: Path):
    pub = out_dir / "public_five_class"
    pub.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "results/activity_clock/activity/split_manifest.csv"
    split_map = {}
    rows = []
    if manifest.is_file():
        with open(manifest, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                # windows_1min.csv uses the raw CSV clock; for offset-corrected
                # activity windows the manifest's raw_window is the raw-clock key.
                split_map[r.get("raw_window") or r.get("window_1min")] = r
                if r.get("split") != "test":
                    continue
                rows.append({
                    "window_1min": r.get("window_1min"), "file": r.get("file"), "segment": r.get("segment"),
                    "dominant_6": r.get("dominant_6"), "flows": r.get("flows"), "split": "test",
                    "state": "frozen_test_window_event", "truth_source": "split_manifest_frozen",
                    "normal_denominator": False, "prediction_status": "not_run_blocked",
                    "continuous_capture_grid": "not_available",
                    "note": "frozen activity test split; no pure-normal continuous background; not an independent continuous evaluation",
                })
    cov_fields = ["window_1min", "file", "segment", "dominant_6", "flows", "split", "state", "truth_source", "normal_denominator", "prediction_status", "continuous_capture_grid", "note"]
    write_csv(pub / "coverage.csv", rows, cov_fields)
    pred_fields = ["window_1min", "file", "segment", "prediction_status", "pred_type", "alert", "false_alarm", "note"]
    write_csv(pub / "window_predictions.csv", [{"window_1min": r["window_1min"], "file": r["file"], "segment": r["segment"],
                                                "prediction_status": "not_run_blocked", "pred_type": None, "alert": None, "false_alarm": None,
                                                "note": "no eligible independent continuous background segment frozen; predictions intentionally not fabricated"} for r in rows], pred_fields)
    write_csv(pub / "false_alarms.csv", [], ["width_s", "event_id", "start_at", "end_at", "reason", "note"])
    # Eligibility audit of the recorded clean-minute grid (not an evaluation/inference table).
    audit_rows = []
    w1 = ROOT / "datasets/CICIDS2017_clean/windows_1min.csv"
    if w1.is_file():
        with open(w1, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = r.get("window_1min")
                m = split_map.get(key)
                attack = int(float(r.get("attack_flows") or 0))
                if m and m.get("split") == "test":
                    state = "frozen_test_event"; eligible = False; note = "frozen activity test window; all test windows contain attacks"
                elif m and m.get("split") in ("train", "val"):
                    state = "frozen_" + m.get("split") + "_window"; eligible = False; note = "used in fit/validation; not test"
                elif attack == 0:
                    state = "existing_pure_normal_not_independent"; eligible = False; note = "existing 1,934 pure-normal minutes; not eligible as independent continuous test per docs/103"
                else:
                    state = "attack_minute_outside_frozen_split"; eligible = False; note = "attack minute not in frozen activity split"
                audit_rows.append({"window_1min": key, "flows": r.get("flows"), "attack_flows": r.get("attack_flows"),
                                   "benign_flows": r.get("benign_flows"), "state": state, "eligible_as_independent_continuous_normal": eligible,
                                   "frozen_split": (m or {}).get("split"), "note": note})
    write_csv(pub / "data_eligibility_audit.csv", audit_rows, ["window_1min", "flows", "attack_flows", "benign_flows", "state", "eligible_as_independent_continuous_normal", "frozen_split", "note"])
    audit_counts = {}
    for r in audit_rows:
        audit_counts[r["state"]] = audit_counts.get(r["state"], 0) + 1
    counts = {}
    for r in rows:
        counts[r["dominant_6"]] = counts.get(r["dominant_6"], 0) + 1
    blocked = {
        "check": "p1_1_continuous_public_five_class",
        "generated_at": now_iso(),
        "status": "blocked",
        "blocked_conclusions": ["continuous normal false-alarm rate per hour", "low-intensity event recall", "effective normal-hour coverage"],
        "reason": "No independent continuous normal/event capture segment is frozen for public five-class. Existing 284 mixed windows (all contain attacks) and 1,934 pure-normal minutes are explicitly not eligible as an independent continuous test per docs/103.",
        "audit": {
            "frozen_test_windows_in_split_manifest": len(rows),
            "test_dominant_counts": counts,
            "pure_normal_test_windows": 0,
            "existing_pure_normal_minutes": 1934,
            "existing_mixed_windows": 284,
            "why_not_eligible": [
                "The 284 mixed windows were selected by attack/normal thresholds and all test windows contain attacks; they are not a continuous background grid.",
                "The 1,934 pure-normal minutes were already analyzed/built for earlier studies and are not a fresh held-out continuous capture; using them directly would be retrospective, not independent.",
                "No independent continuous capture start/end with independent labels/event truth is available for public five-class in this worktree.",
            ],
            "what_is_needed": "Freeze a new capture segment with documented start/end, full time grid, independent labels/event truth, no overlap with training/validation/scaler/history fitting; then run the same coverage/false-alarm script.",
            "recorded_minute_grid_audit": {"rows": len(audit_rows), "state_counts": audit_counts, "file": "data_eligibility_audit.csv"},
        },
        "normal_denominator_windows": 0,
        "effective_normal_hours": 0,
        "false_alarm_window_rate": None,
        "false_alarms_per_effective_normal_hour": None,
        "metrics_are_na": True,
        "files": {"coverage.csv": "sha256:" + sha256_file(pub / "coverage.csv"), "window_predictions.csv": "sha256:" + sha256_file(pub / "window_predictions.csv"),
                  "false_alarms.csv": "sha256:" + sha256_file(pub / "false_alarms.csv"), "data_eligibility_audit.csv": "sha256:" + sha256_file(pub / "data_eligibility_audit.csv")},
    }
    (pub / "blocked.json").write_text(json.dumps(blocked, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics = {
        "check": "p1_1_continuous_public_five_class",
        "status": "blocked",
        "blocked_file": "blocked.json",
        "frozen_test_windows": len(rows),
        "test_dominant_counts": counts,
        "pure_normal_test_windows": 0,
        "normal_denominator_windows": 0,
        "effective_normal_hours": 0,
        "observed_coverage_rate_vs_frozen_test": 1.0 if rows else None,
        "continuous_background_coverage_rate": None,
        "false_alarm_window_rate": None,
        "false_alarms_per_effective_normal_hour": None,
        "event_recall": None,
        "recorded_minute_grid_audit": {"rows": len(audit_rows), "state_counts": audit_counts},
        "note": "Only the frozen activity test split coverage is enumerated; no independent continuous capture grid exists, so normal false alarms and event recall are NA/blocked.",
    }
    (pub / "continuous_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-run", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--block-seconds", type=int, default=1800)
    args = ap.parse_args()
    run_dir = Path(args.live_run)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    base = baseline_integrity()
    protocol_out = {
        "protocol_id": f"p1_1_continuous_{out.name}",
        "created_at": now_iso(),
        "source_live_run": str(run_dir.relative_to(ROOT)) if str(run_dir).startswith(str(ROOT)) else str(run_dir),
        "source_live_protocol_sha256": sha256_file(run_dir / "protocol.json"),
        "block_seconds": args.block_seconds,
        "oversized_threshold_flows": OVERSIZED_FLOWS,
        "denominator_rules": {
            "normal": "observed, status=ok, flow_count>0, not oversized, truth normal",
            "wallclock_with_empty": "normal + confirmed_empty; faults/unknown/oversized excluded",
            "zero_denominator": "NA",
        },
        "false_alarm_rule": "normal-truth window with predicted attack class or alert; per-class dedup gap <= one window",
        "public_five_class": "blocked; see public_five_class/blocked.json; existing 284 mixed/1934 pure normal minutes not eligible as independent",
        "baseline_integrity": base,
    }
    (out / "protocol.json").write_text(json.dumps(protocol_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    vm = analyze_vm(run_dir, out, args.block_seconds)
    pub = public_blocked(out)
    summary = {"created_at": now_iso(), "status": {"vm_four_class": "partially_verified_normal_only", "public_five_class": "blocked"},
               "vm_block": {"start": vm["block_start"], "end": vm["block_end"], "widths": {k: {kk: vv for kk, vv in v.items() if kk in ("expected_windows", "observed_windows", "observed_coverage_rate", "normal_denominator_windows", "effective_normal_coverage_rate", "false_alarm_windows", "dedup_false_alarm_events", "false_alarms_per_effective_normal_hour", "effective_normal_hours", "wallclock_with_empty_hours", "state_counts")} for k, v in vm["widths"].items()}},
               "public_blocked": {k: pub[k] for k in ("status", "frozen_test_windows", "test_dominant_counts", "normal_denominator_windows", "effective_normal_hours", "false_alarm_window_rate", "false_alarms_per_effective_normal_hour", "event_recall")},
               "baseline_integrity": base}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "manifest.json").write_text(json.dumps({"created_at": now_iso(), "files": files, "summary": summary}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
