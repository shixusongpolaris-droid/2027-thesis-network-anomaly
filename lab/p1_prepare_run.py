#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create a fresh P1 live-run directory and freeze its protocol before capture.

Usage:
  .venv/bin/python -B lab/p1_prepare_run.py \
      --run-dir results/p1/live15_30m_20261230_0700 \
      --kind real_online_normal_background \
      --target-seconds 1800 --expected-15 120 --expected-60 30 \
      --duration-seconds 1980
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))
from p1_runtime import baseline_integrity, environment, git_snapshot, now_iso, sha256_file  # noqa: E402

CODE_FILES = [
    "lab/live15_service.py",
    "lab/live15_source.py",
    "lab/live_monitor_multiclass.py",
    "lab/shadow15.py",
    "lab/victim8_realtime_service.py",
    "lab/serve_dashboard.py",
    "lab/p1_runtime.py",
    "lab/p1_online.py",
    "lab/fixtures/p1_thresholds_15s.json",
    "lab/p1_prepare_run.py",
    "web/live-source.js",
    "web/multiclass.js",
    "web/shadow15.js",
    "web/topology.html",
]
MODEL_FILES = {
    "15s": "datasets/experiments/vm_lab/shadow15_v1.pt",
    "60s": "lab/live_multiclass_state.pt",
}
LOG_FILES = ["window_log.jsonl", "event_log.jsonl", "health_log.jsonl", "display_log.jsonl"]


def write_json(path: Path, obj) -> None:
    tmp = path.with_name("." + path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--kind", default="real_online_normal_background")
    ap.add_argument("--target-seconds", type=int, default=1800, help="planned complete block seconds")
    ap.add_argument("--expected-15", type=int, default=120)
    ap.add_argument("--expected-60", type=int, default=30)
    ap.add_argument("--duration-seconds", type=int, default=0, help="service auto-stop after process start; 0 = manual")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    run = Path(args.run_dir)
    if not run.is_absolute():
        run = ROOT / run
    if run.exists():
        raise SystemExit(f"refusing to overwrite existing run dir: {run}")
    run.mkdir(parents=True, exist_ok=False)
    for name in LOG_FILES:
        (run / name).touch()
    run_id = run.name
    code = {f: sha256_file(ROOT / f) for f in CODE_FILES if (ROOT / f).is_file()}
    missing_code = [f for f in CODE_FILES if not (ROOT / f).is_file()]
    models = {}
    for width, rel in MODEL_FILES.items():
        p = ROOT / rel
        models[width] = {"path": rel, "sha256": sha256_file(p) if p.is_file() else None, "bytes": p.stat().st_size if p.is_file() else None}
    baseline = baseline_integrity()
    try:
        import live_monitor_multiclass as lm

        history_protocol = lm.HISTORY_PROTOCOL
        history_steps = lm.HISTORY_STEPS
    except Exception:
        history_protocol = "causal_history_steps60_v2"
        history_steps = 60
    protocol = {
        "protocol_id": f"p1_live15_{run_id}",
        "created_at": now_iso(),
        "run_id": run_id,
        "kind": args.kind,
        "source_mode": "real_online_tcpdump_ssh_stdout",
        "capture": {
            "source": "lab/live15_source.py via SSH tcpdump on lab-victim8 enp0s1",
            "role": "victim8",
            "peers_roles": ["normal8", "attacker(no attack initiated)"],
            "packet_filter": "TCP/UDP involving victim8 and normal8/attacker; no packet files persisted on Mac",
            "late_grace_s": 1.25,
            "window_widths_s": [15, 60],
            "start_policy": "first complete aligned windows after source start",
            "alignment": "left-closed right-open by packet timestamp; source starts at next 15s/60s boundary",
        },
        "background": {
            "type": "normal_only_http_8080_iperf3_ssh",
            "script": "lab/normal15_loop.sh on lab-normal8",
            "attacks": "none; no attack VM started by P1",
            "started_by": "p1_run_launcher (recorded in background_manifest.json)",
        },
        "target": {
            "target_seconds": args.target_seconds,
            "expected_windows": {"15": args.expected_15, "60": args.expected_60},
            "duration_seconds": args.duration_seconds,
            "acceptance_note": "30-minute block is the first 120/30 complete aligned windows; 8h run held separately",
        },
        "history": {"protocol": history_protocol, "steps": history_steps, "per_width_steps": {"15": history_steps, "60": history_steps}},
        "models": models,
        "code_hashes": code,
        "missing_code_files": missing_code,
        "baseline_integrity": baseline,
        "git": git_snapshot(),
        "environment": environment(),
        "logging": {
            "files": LOG_FILES,
            "window_key": "run_id + width_s + start_at",
            "session_identity": "instance_id (process) and session_id (source connection attempt)",
            "timezone": "Asia/Shanghai ISO-8601 with +08:00; durations use monotonic clock",
            "display_receipts": "browser POST /api/display_receipt on local dashboard; displayed_at is browser paint time; missing receipt is recorded as missing",
        },
        "pre_registered_rules": {
            "coverage": "complete time grid from first to last complete window per width; no label-based selection",
            "normal_false_alarm_denominator": "evaluable windows with flows and normal truth, excluding errors/missing/unknown",
            "dedup_event_rule": "same class/entity within P1-3 event merge gap counts once",
            "late_policy": "late packets counted and dropped from the closed window; never backfilled",
            "restart_policy": "process/source restart starts a new instance/session; segments are not merged into one continuous block",
        },
        "notes": args.notes,
    }
    if args.kind == "isolated_fault_test_fake_source":
        protocol["source_mode"] = "isolated_fake_source"
        protocol["capture"] = {"source": "lab/p1_fake_source.py", "window_widths_s": [15,60]}
        protocol["background"] = {"type":"cached_and_synthetic_fixtures"}
    write_json(run / "protocol.json", protocol)
    print(json.dumps({"run_dir": str(run), "protocol": str(run / "protocol.json"), "run_id": run_id,
                      "baseline_ok": baseline["ok"], "missing_code": missing_code, "models": models}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
