#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Start/stop the authorized normal-only lab background for P1 live runs.

Only normal HTTP (remote victim8 :80/:8080), iperf3 (:5201) and benign SSH/curl
loops on lab-normal8 are started. No attack VM or attack tool is used.
Host IPs are internal constants; saved manifests use roles only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VICTIM_IP = "192.168.64.17"
NORMAL_IP = "192.168.64.18"
SSH_BASE = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=8"]


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sh(host, cmd, timeout=30):
    return subprocess.run(SSH_BASE + [f"debian@{host}", cmd], capture_output=True, text=True, timeout=timeout)


def start(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    script = ROOT / "lab/normal15_loop.sh"
    # victim8 auxiliary normal services (start only if absent; record what P1 started).
    cmd = (
        "if ! ss -ltn | grep -q ':8080 '; then "
        "nohup python3 -m http.server 8080 --bind 0.0.0.0 --directory /var/www/html >/tmp/p1_http8080.log 2>&1 & echo $! >/tmp/p1_http8080.pid; sleep 1; fi; "
        "if ! ss -ltn | grep -q ':5201 '; then nohup iperf3 -s -p 5201 >/tmp/p1_iperf3s.log 2>&1 & echo $! >/tmp/p1_iperf3s.pid; sleep 1; fi; "
        "ss -ltn | grep -E ':80 |:8080 |:5201 ' || true"
    )
    r1 = sh(VICTIM_IP, cmd, 30)
    # copy normal loop script to normal8 and start it (kill any previous P1 loop first).
    rcopy = subprocess.run(["scp", "-q", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=8",
                            str(script), f"debian@{NORMAL_IP}:/tmp/normal15_loop.sh"], capture_output=True, text=True, timeout=30)
    # Kill only the recorded PID; pkill -f on this remote command would match the
    # command string itself (it contains '/tmp/normal15_loop.sh') and kill SSH.
    cmd2 = ("if [ -f /tmp/normal15_loop.pid ]; then kill $(cat /tmp/normal15_loop.pid) 2>/dev/null || true; sleep 0.3; fi; "
            "nohup bash /tmp/normal15_loop.sh >/tmp/normal15_loop.log 2>&1 & echo $! >/tmp/normal15_loop.pid; sleep 1; cat /tmp/normal15_loop.pid")
    r2 = sh(NORMAL_IP, cmd2, 30)
    # one-shot connectivity checks from normal8.
    check_cmd = (
        "curl -s -m 3 -o /dev/null -w 'http80=%{http_code} ' http://192.168.64.17/ ; "
        "curl -s -m 3 -o /dev/null -w 'http8080=%{http_code} ' http://192.168.64.17:8080/ ; "
        "timeout 5 iperf3 -c 192.168.64.17 -p 5201 -t 1 -P 1 2>/dev/null | tail -1 || true"
    )
    r3 = sh(NORMAL_IP, check_cmd, 20)
    status_cmd = "pgrep -af 'normal15_loop|curl|iperf3' | head -12; echo '---'; cat /tmp/normal15_loop.log 2>/dev/null | tail -5"
    r4 = sh(NORMAL_IP, status_cmd, 20)
    manifest = {
        "started_at": now_iso(),
        "kind": "normal_only_background",
        "attacks": "none; lab-attacker not started",
        "roles": {"victim": "victim8", "normal": "normal8"},
        "victim_commands": {"http8080": "python3 -m http.server 8080 --directory /var/www/html", "iperf3": "iperf3 -s -p 5201"},
        "normal_loop": "normal15_loop.sh on normal8 (/tmp/normal15_loop.sh, PID in /tmp/normal15_loop.pid)",
        "normal_loop_sha256": __import__("hashlib").sha256(script.read_bytes()).hexdigest(),
        "victim_services": r1.stdout.strip().splitlines(),
        "normal_loop_pid": r2.stdout.strip().splitlines()[-1] if r2.stdout.strip() else None,
        "connectivity_check": r3.stdout.strip(),
        "normal_processes": r4.stdout.strip().splitlines()[:20],
        "returncodes": {"victim": r1.returncode, "scp": rcopy.returncode, "normal": r2.returncode, "check": r3.returncode},
    }
    tmp = run_dir / ".background_manifest.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, run_dir / "background_manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def stop(run_dir: Path):
    r1 = sh(NORMAL_IP, "if [ -f /tmp/normal15_loop.pid ]; then kill $(cat /tmp/normal15_loop.pid) 2>/dev/null || true; rm -f /tmp/normal15_loop.pid; fi; pkill -x curl 2>/dev/null || true; echo normal_loop_stopped", 20)
    r2 = sh(VICTIM_IP, "if [ -f /tmp/p1_http8080.pid ]; then kill $(cat /tmp/p1_http8080.pid) 2>/dev/null || true; rm -f /tmp/p1_http8080.pid; fi; if [ -f /tmp/p1_iperf3s.pid ]; then kill $(cat /tmp/p1_iperf3s.pid) 2>/dev/null || true; rm -f /tmp/p1_iperf3s.pid; fi; ss -ltn | grep -E ':8080 |:5201 ' || true", 20)
    rec = {"stopped_at": now_iso(), "normal": r1.stdout.strip(), "victim": r2.stdout.strip(), "returncodes": [r1.returncode, r2.returncode]}
    p = run_dir / "background_stop.json"
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["start", "stop"])
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    if args.action == "start":
        start(run_dir)
    else:
        stop(run_dir)


if __name__ == "__main__":
    main()
