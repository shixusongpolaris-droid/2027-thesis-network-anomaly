#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isolated P1-2 fault tests against a deterministic fake source.

Covers: valid window with insufficient history, confirmed empty window, feature
failure, invalid flow metadata, recovery after failure, attack window alert,
source loss and reconnect, duplicate window suppression, process restart with
same run directory, and no duplicate alert counting.

Usage:
  .venv/bin/python -B lab/p1_fault_tests.py --root results/p1/faults_<run_id>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V, S, N = "192.168.64.17", "192.168.64.3", "192.168.64.18"
NORMAL_CACHE = ROOT / "datasets/experiments/vm_lab/short_window_v1/new_machine8_normal_ext_15.csv"
ATTACK_CACHE = ROOT / "datasets/experiments/vm_lab/short_window_v1/new_machine8_attack_15.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    if not root.is_absolute():
        root = ROOT / root
    if root.exists():
        raise SystemExit(f"refusing to overwrite {root}")
    root.mkdir(parents=True)
    fixtures = root / "fixtures"
    fixtures.mkdir()
    run_dir = root / "run"
    ui_state = ROOT / "web/data/live15.json"
    ui_before = sha(ui_state) if ui_state.is_file() else None

    # Build deterministic fixture rows from authorized caches.
    import pandas as pd

    def filtered(path):
        d = pd.read_csv(path)
        d = d[d["src_ip"].isin([V, S, N]) & d["dst_ip"].isin([V, S, N]) & ((d["src_ip"] == V) | (d["dst_ip"] == V))].copy()
        ts = pd.to_datetime(d["timestamp"])
        ep = ((ts.dt.tz_localize("Asia/Shanghai") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).astype("int64")
        d["_slot"] = (ep // 15) * 15
        return d

    norm = filtered(NORMAL_CACHE).head(20).reset_index(drop=True)
    norm.drop(columns=["_slot"]).to_csv(fixtures / "normal_rows.csv", index=False)
    att = filtered(ATTACK_CACHE)
    slot_counts = att.groupby("_slot").size().sort_values(ascending=False)
    if slot_counts.empty:
        raise SystemExit("no attack slot")
    attack_slot = 1798443180 if 1798443180 in slot_counts.index else int(slot_counts.index[0])
    attack_rows = att[att["_slot"] == attack_slot].drop(columns=["_slot"])
    attack_rows.to_csv(fixtures / "attack_rows.csv", index=False)

    bad_row = norm.drop(columns=["_slot"]).iloc[0].to_dict()
    bad_row = {k: ("" if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in bad_row.items()}
    bad_row["src_ip"] = "198.51.100.10"
    bad_row["dst_ip"] = "198.51.100.11"

    T0 = attack_slot - 75
    plan = {
        "state_file": str(root / "fake_source_state.json"),
        "sessions": {
            "1": [
                {"width": 15, "start": T0, "flows_file": str(fixtures / "normal_rows.csv"), "row_start": 0, "row_limit": 5},
                {"width": 15, "start": T0 + 15, "packets": 0, "flows": []},
                {"width": 15, "start": T0 + 30, "packets": 2, "flows": []},
                {"width": 15, "start": T0 + 45, "packets": 1, "flows": [bad_row]},
                {"width": 15, "start": T0 + 60, "flows_file": str(fixtures / "normal_rows.csv"), "row_start": 5, "row_limit": 5},
                {"width": 15, "start": attack_slot, "flows_file": str(fixtures / "attack_rows.csv")},
                {"width": 60, "start": T0, "flows_file": str(fixtures / "normal_rows.csv"), "row_start": 10, "row_limit": 5},
            ],
            "2": [
                {"width": 15, "start": T0, "flows_file": str(fixtures / "normal_rows.csv"), "row_start": 0, "row_limit": 5},
                {"width": 15, "start": attack_slot, "flows_file": str(fixtures / "attack_rows.csv")},
                {"width": 15, "start": T0 + 90, "flows_file": str(fixtures / "normal_rows.csv"), "row_start": 10, "row_limit": 5},
            ],
            "3": [
                {"width": 15, "start": T0 + 90, "flows_file": str(fixtures / "normal_rows.csv"), "row_start": 10, "row_limit": 5},
                {"width": 15, "start": T0 + 105, "flows_file": str(fixtures / "normal_rows.csv"), "row_start": 15, "row_limit": 5},
            ],
        },
    }
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    prep_cmd = [str(ROOT / ".venv/bin/python"), "-B", str(ROOT / "lab/p1_prepare_run.py"),
                "--run-dir", str(run_dir), "--kind", "isolated_fault_test_fake_source",
                "--target-seconds", "0", "--expected-15", "0", "--expected-60", "0",
                "--notes", "isolated fault tests; fake source; state file isolated from web/data"]
    prep = subprocess.run(prep_cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    if prep.returncode != 0:
        raise SystemExit(f"prepare failed: {prep.stderr[-1000:]}")

    state_file = root / "state.json"
    env = os.environ.copy()
    env["P1_FAKE_PLAN"] = str(plan_path)
    commands = []

    def invoke(max_sessions, tag):
        cmd = [str(ROOT / ".venv/bin/python"), "-B", str(ROOT / "lab/live15_service.py"),
               "--run-dir", str(run_dir), "--source-script", str(ROOT / "lab/p1_fake_source.py"),
               "--state-file", str(state_file), "--max-sessions", str(max_sessions), "--reconnect-delay", "0.5"]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
        commands.append({"tag": tag, "cmd": cmd, "returncode": p.returncode, "elapsed_s": round(time.time() - t0, 2),
                         "stdout_tail": p.stdout[-1000:], "stderr_tail": p.stderr[-1000:]})
        print(tag, "rc", p.returncode, "elapsed", round(time.time() - t0, 2), flush=True)
        return p

    # Process 1: two source sessions (source loss + reconnect/recovery).
    invoke(2, "process1_two_sessions")
    # Process 2: restart with same run dir, one more session (restart/dedup).
    invoke(1, "process2_restart_same_run_dir")

    def read_jsonl(name):
        rows = []
        p = run_dir / name
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
        return rows

    windows = read_jsonl("window_log.jsonl")
    events = read_jsonl("event_log.jsonl")
    health = read_jsonl("health_log.jsonl")
    ui_after = sha(ui_state) if ui_state.is_file() else None

    def find(width, start):
        return [w for w in windows if w["width_s"] == width and w["start_at"] == start]

    def check(name, ok, detail):
        return {"check": name, "ok": bool(ok), "detail": detail}

    checks = []
    empty = find(15, T0 + 15)
    checks.append(check("empty_window_not_normal", bool(empty) and empty[0]["status"] == "empty" and empty[0]["pred_type"] != "Normal" and not empty[0]["alert"],
                        {"rows": [(w["status"], w["pred_type"], w["alert"]) for w in empty]}))
    ff = find(15, T0 + 30)
    checks.append(check("feature_failure_not_normal", bool(ff) and ff[0]["status"] == "error" and ff[0]["pred_type"] == "处理失败" and not ff[0]["alert"] and "packets without features" in (ff[0].get("error") or ""),
                        {"rows": [(w["status"], w["pred_type"], w.get("error")) for w in ff]}))
    bad = find(15, T0 + 45)
    checks.append(check("invalid_metadata_not_normal", bool(bad) and bad[0]["status"] == "error" and bad[0]["pred_type"] == "处理失败" and not bad[0]["alert"] and "invalid flow metadata" in (bad[0].get("error") or ""),
                        {"rows": [(w["status"], w["pred_type"], w.get("error")) for w in bad]}))
    rec = find(15, T0 + 60)
    checks.append(check("recovery_after_errors", bool(rec) and rec[0]["status"] == "ok" and rec[0]["flow_count"] > 0,
                        {"rows": [(w["status"], w["flow_count"], w["pred_type"]) for w in rec]}))
    first = find(15, T0)
    checks.append(check("insufficient_history_first_window_ok", bool(first) and first[0]["status"] == "ok" and first[0]["history_steps"] == 60
                        and first[0]["history_available_steps"] == 0 and first[0]["warmup"]
                        and rec[0]["history_nonempty_steps"] == 1 and rec[0]["history_available_steps"] == 2
                        and rec[0]["history_missing_steps"] == 2 and rec[0]["history_gap"]
                        and find(15,T0+105)[0]["history_available_steps"] == 0,
                        {"rows": [(w["status"], w["history_steps"], w["flow_count"]) for w in first]}))
    atk = find(15, attack_slot)
    atk_alert = bool(atk) and bool(atk[0]["alert"]) and bool(atk[0]["alert_types"])
    checks.append(check("attack_window_alert", atk_alert, {"rows": [(w["status"], w["pred_type"], w["alert_types"]) for w in atk]}))
    keys = [(w["width_s"], w["start_at"]) for w in windows]
    dup_events = [h for h in health if h.get("event") == "duplicate_window_skipped"]
    checks.append(check("duplicate_window_not_reappended", len(keys) == len(set(keys)) and len(dup_events) >= 3,
                        {"window_keys": len(keys), "unique": len(set(keys)), "duplicate_skipped_events": len(dup_events)}))
    event_atk = [e for e in events if e["width_s"] == 15 and e["start_at"] == attack_slot]
    checks.append(check("no_duplicate_alert_counting", len(event_atk) == 1,
                        {"event_records_for_attack_window": len(event_atk), "event_ids": [e.get("event_id") for e in event_atk]}))
    instances = sorted({w["instance_id"] for w in windows if w.get("instance_id")})
    source_lost = [h for h in health if h.get("event") == "source_lost"]
    session_starts = [h for h in health if h.get("event") == "session_start"]
    checks.append(check("source_loss_reconnect_recovery", len(source_lost) >= 3 and len(session_starts) >= 3 and any(x["status"] == "ok" and x["start_at"] == T0 + 105 for x in windows),
                        {"source_lost": len(source_lost), "session_starts": len(session_starts), "instances": len(instances)}))
    checks.append(check("process_restart_new_instance_persisted", len(instances) >= 2 and any(x["start_at"] == T0 + 105 and x["status"] == "ok" for x in windows),
                        {"instances": instances}))
    checks.append(check("isolated_state_file_not_web_state", ui_before == ui_after,
                        {"web_live15_sha_before": ui_before, "web_live15_sha_after": ui_after, "isolated_state_file": str(state_file)}))
    checks.append(check("no_runtime_exceptions_in_commands", all(c["returncode"] == 0 for c in commands),
                        [{"tag": c["tag"], "returncode": c["returncode"]} for c in commands]))

    report = {
        "check": "p1_2_isolated_fault_tests",
        "generated_at": now(),
        "root": str(root.relative_to(ROOT)),
        "run_dir": str(run_dir.relative_to(ROOT)),
        "fixture": {"normal_rows": 20, "attack_cache_slot": attack_slot, "attack_rows": int(len(attack_rows)),
                    "normal_cache_sha256": sha(NORMAL_CACHE), "attack_cache_sha256": sha(ATTACK_CACHE),
                    "attack_rows_sha256": sha(fixtures / "attack_rows.csv")},
        "commands": commands,
        "all_checks_ok": all(c["ok"] for c in checks),
        "checks": checks,
        "observed": {
            "window_records": len(windows), "event_records": len(events), "health_records": len(health),
            "instances": instances,
            "statuses": {s: sum(1 for w in windows if w["status"] == s) for s in sorted({w["status"] for w in windows})},
            "window_keys_unique": len(keys) == len(set(keys)),
            "health_event_counts": {e: sum(1 for h in health if h.get("event") == e) for e in sorted({h.get("event") for h in health if h.get("event")})},
        },
        "files": {},
    }
    for p in sorted(root.rglob("*")):
        if p.is_file():
            report["files"][str(p.relative_to(root))] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    (root / "fault_tests.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_checks_ok": report["all_checks_ok"], "checks": checks, "observed": report["observed"]}, ensure_ascii=False, indent=1))
    return 0 if report["all_checks_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
