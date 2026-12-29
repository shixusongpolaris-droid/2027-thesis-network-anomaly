#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Orchestrate the ~4-minute live VM 4-class demo (Normal -> Scan -> Brute -> DoS).

READY BUT NOT RUN.  This script starts HTTP/iperf services on victim8 (only the
ones not already listening; it never restarts existing services), starts the
normal background loop on normal8, starts a rotating 60s tcpdump capture on
victim8, launches ``lab/live_monitor_multiclass.py`` in live mode, and runs the
attacks from lab-attacker at the scheduled minutes.

It does NOT stop/restart VMs.  It stops only the tcpdump it started (by pid
file) and the normal loop it started at the end.

Use --dry-run first to print the schedule and exact commands without touching
the VMs.  The live demo should be run only after the web UI + monitor are ready:

    .venv/bin/python lab/run_live_multiclass_campaign.py --dry-run
    .venv/bin/python lab/run_live_multiclass_campaign.py

Schedule (default 4 windows of 60s):
    0-60s   Normal
    60-120s Scan       (nmap -sT -p 1-1024)
    120-180s BruteForce (hydra ssh wrong passwords, 40s)
    180-240s DoS/DDoS  (hping3 SYN, 45s)
Use --tail-normal for a 5th Normal window (240-300s).

State is published by the monitor to web/data/multiclass_live_state.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
SSH = [
    "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
]
SCP = [
    "scp", "-q", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
]
CAP_FILTER = "ip and not (host 192.168.64.1 and port 22) and not port 5353"
REMOTE_CAP_DIR = "/tmp/live_multiclass_cap"


def run(cmd, timeout=120, quiet=False):
    if not quiet:
        print("+", " ".join(str(c) for c in cmd[:5]), "...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 and not quiet:
        print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    return r


def ssh(ip, remote, timeout=120):
    return run(SSH + ["debian@" + ip, remote], timeout=timeout)


def wait_until(ts):
    d = ts - time.time()
    if d > 0:
        time.sleep(d)


def build_segments(tail_normal: bool, only: str | None = None):
    """Build contiguous 60s windows.

    Default: Normal -> Scan -> BruteForce -> DoS/DDoS (+ optional tail Normal).
    ``only``: single-attack demo = one leading Normal window + the selected
    attack window (2 windows, ~2 minutes), with capture + monitor running.
    """
    if only:
        label = {"scan": "Scan", "bruteforce": "BruteForce", "dos": "DoS/DDoS"}[only]
        # Single-attack demo starts immediately (t0 = now + 3s, not aligned to a
        # minute boundary).  Honest warm-up requirements, verified offline with
        # the live model (no canned/fake attack history):
        #   Scan: no history needed -> 1 window.
        #   DoS/DDoS: one real Normal window is enough -> 2 windows.
        #   BruteForce: needs a real preceding Scan (attacker history) -> 2 windows.
        if only == "scan":
            return [(0, 60, "Scan", "scan")]
        if only == "dos":
            return [(0, 60, "Normal", None), (60, 120, "DoS/DDoS", "dos")]
        if only == "bruteforce":
            return [(0, 60, "Scan", "scan"), (60, 120, "BruteForce", "bruteforce")]
        raise ValueError(only)
    segs = [
        (0, 60, "Normal", None),
        (60, 120, "Scan", "scan"),
        (120, 180, "BruteForce", "bruteforce"),
        (180, 240, "DoS/DDoS", "dos"),
    ]
    if tail_normal:
        segs.append((240, 300, "Normal", None))
    return segs


def attack_cmd(attacker: str, kind: str, victim: str) -> str:
    if kind == "scan":
        return (
            f"sudo -n nmap -sT -Pn -n -p 1-1024 --max-retries 1 --scan-delay 8ms "
            f"--host-timeout 55s {victim} 2>&1 | tail -8"
        )
    if kind == "bruteforce":
        return (
            "printf 'wrongpass%d\\n' $(seq 1 50) > /tmp/pwlist_lab.txt; "
            f"timeout -k 5 40 sudo -n hydra -l demo -P /tmp/pwlist_lab.txt -t 8 -I -q ssh://{victim} 2>&1 | tail -4"
        )
    if kind == "dos":
        return (
            f"timeout 45 sudo -n /usr/sbin/hping3 -S -p 80 -i u5000 -c 3000 {victim} 2>&1 | tail -3"
        )
    raise ValueError(kind)


def ensure_services(victim: str) -> None:
    """Start only missing HTTP(80/8080)/iperf3(5201) services; never restart."""
    r = ssh(victim, "ss -ltn 2>/dev/null | grep -E ':80 |:8080 |:5201 ' || true", timeout=20)
    listening = r.stdout
    cmds = []
    if ":80 " not in listening:
        cmds.append(
            "sudo -n nohup python3 -m http.server 80 --bind 0.0.0.0 --directory /var/www/html "
            ">/tmp/http80_multiclass.log 2>&1 & echo $! > /tmp/http80_multiclass.pid"
        )
    if ":8080 " not in listening:
        cmds.append(
            "nohup python3 -m http.server 8080 --bind 0.0.0.0 --directory /var/www/html "
            ">/tmp/http8080_multiclass.log 2>&1 & echo $! > /tmp/http8080_multiclass.pid"
        )
    if ":5201 " not in listening:
        cmds.append(
            "nohup iperf3 -s -p 5201 >/tmp/iperf3s_multiclass.log 2>&1 & echo $! > /tmp/iperf3s_multiclass.pid"
        )
    if cmds:
        print("starting missing victim services ...", flush=True)
        ssh(victim, "; ".join(cmds) + "; sleep 1; ss -ltn | grep -E ':80 |:8080 |:5201 ' || true", timeout=20)
    else:
        print("victim services 80/8080/5201 already listening (not restarted)", flush=True)
    r = ssh(victim, "ss -ltn 2>/dev/null | grep -E ':80 |:8080 |:5201 ' || true", timeout=20)
    print(r.stdout.strip() or "WARN: no victim services listening", flush=True)
    if ":80 " not in r.stdout:
        print("WARN: port 80 not listening; normal15_loop.sh curls port 80; do not proceed blindly", flush=True)


def start_normal_loop(normal: str, loop_path: pathlib.Path) -> None:
    if not loop_path.exists():
        raise FileNotFoundError(loop_path)
    content = loop_path.read_text(encoding="utf-8")
    # upload the loop script through stdin (ssh() does not take stdin)
    r = subprocess.run(
        SSH + [f"debian@{normal}", "cat > /tmp/normal15_loop_multiclass.sh"],
        input=content, capture_output=True, text=True, timeout=30,
    )
    if r.returncode != 0:
        print("WARN: uploading normal loop failed:", r.stderr[-300:], flush=True)
    ssh(
        normal,
        "if [ -f /tmp/normal_multiclass_live.pid ]; then kill $(cat /tmp/normal_multiclass_live.pid) 2>/dev/null || true; fi; "
        "nohup bash /tmp/normal15_loop_multiclass.sh >/tmp/normal_multiclass_live.log 2>&1 & "
        "echo $! > /tmp/normal_multiclass_live.pid; sleep 1; echo -n 'normal_loop_pid='; cat /tmp/normal_multiclass_live.pid",
        timeout=20,
    )


def stop_normal_loop(normal: str) -> None:
    ssh(
        normal,
        "if [ -f /tmp/normal_multiclass_live.pid ]; then kill $(cat /tmp/normal_multiclass_live.pid) 2>/dev/null || true; fi; "
        "sleep 0.3; pkill -x curl 2>/dev/null || true; echo stopped_normal",
        timeout=20,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the live VM 4-class demo (Normal -> Scan -> Brute -> DoS)")
    ap.add_argument("--dry-run", action="store_true", help="print plan/commands only; do not touch VMs")
    ap.add_argument("--manual", action="store_true",
                    help="start capture + monitor + normal loop, but do NOT launch attacks; print manual attack schedule/commands")
    ap.add_argument("--victim", default="192.168.64.17")
    ap.add_argument("--attacker", default="192.168.64.3")
    ap.add_argument("--normal", default="192.168.64.18")
    ap.add_argument("--victim-iface", default="enp0s1")
    ap.add_argument("--tail-normal", action="store_true", help="append a 5th Normal window (5 min total)")
    ap.add_argument("--only", choices=["scan", "bruteforce", "dos"], default=None,
                    help="single-attack demo (immediate start): scan=1 window; dos=Normal+DoS (2); bruteforce=Scan+Brute (2, real preceding scan history)")
    ap.add_argument("--attack-delay", type=float, default=2.0,
                    help="seconds after each minute boundary before starting an attack; avoids tcpdump rotation bleed into the previous window")
    ap.add_argument("--tag", default=None, help="campaign name (default live_multiclass_YYYYMMDD_HHMM)")
    ap.add_argument("--state", default=str(REPO / "web" / "data" / "multiclass_live_state.json"))
    ap.add_argument("--push-state-remote",
                    default="debian@192.168.64.17:/home/debian/vm_dashboard/web/data/multiclass_live_state.json",
                    help="scp target for the VM-hosted dashboard state; pass empty string to disable")
    ap.add_argument("--model", default=str(REPO / "lab" / "live_multiclass_state.pt"))
    ap.add_argument("--schedule-out", default=str(REPO / "lab" / "live_multiclass_schedule.json"))
    ap.add_argument("--normal-loop", default=str(REPO / "lab" / "normal15_loop.sh"))
    ap.add_argument("--remote-dir", default=REMOTE_CAP_DIR)
    ap.add_argument("--monitor-timeout", type=int, default=180)
    args = ap.parse_args()

    if args.tail_normal and args.only:
        raise SystemExit("--tail-normal cannot be combined with --only")
    segs = build_segments(args.tail_normal, args.only)
    n_windows = len(segs)
    now = time.time()
    t0_planned = now + 3.0 if args.only else (int(now // 60) + 1) * 60 + 2
    if args.tag:
        campaign = args.tag
    elif args.only:
        campaign = "live_multiclass_single_" + args.only + "_" + datetime.datetime.fromtimestamp(t0_planned).strftime("%Y%m%d_%H%M")
    else:
        campaign = "live_multiclass_" + datetime.datetime.fromtimestamp(t0_planned).strftime("%Y%m%d_%H%M")
    schedule = {
        "t0": t0_planned,
        "t0_iso": datetime.datetime.fromtimestamp(t0_planned).isoformat(),
        "campaign": campaign,
        "windows": n_windows,
        "window_seconds": 60,
        "segments": [
            {"start": t0_planned + a, "end": t0_planned + b, "label": label, "kind": kind}
            for a, b, label, kind in segs
        ],
    }
    schedule_path = pathlib.Path(args.schedule_out)
    monitor_cmd = [
        sys.executable, str(REPO / "lab" / "live_monitor_multiclass.py"),
        "--mode", "live",
        "--schedule", str(schedule_path),
        "--state", args.state,
        "--model", args.model,
        "--campaign", campaign,
        "--remote-dir", args.remote_dir,
        "--victim", args.victim, "--attacker", args.attacker, "--normal", args.normal,
    ]
    if args.push_state_remote:
        monitor_cmd += ["--push-state-remote", args.push_state_remote]
    tcpdump_remote = (
        "sudo -n sh -c 'rm -rf " + args.remote_dir + "; mkdir -p " + args.remote_dir + "; chmod 777 " + args.remote_dir + "; "
        "nohup tcpdump -i " + args.victim_iface + " -G 60 -W 60 -w " + args.remote_dir + "/live_%Y%m%d_%H%M%S.pcap "
        "\"" + CAP_FILTER + "\" >/tmp/live_multiclass_tcpdump.log 2>&1 & "
        "echo $! > /tmp/live_multiclass_tcpdump.pid; sleep 1; cat /tmp/live_multiclass_tcpdump.pid; "
        "tail -2 /tmp/live_multiclass_tcpdump.log'"
    )
    stop_tcpdump_remote = (
        "if [ -f /tmp/live_multiclass_tcpdump.pid ]; then sudo -n kill -INT $(cat /tmp/live_multiclass_tcpdump.pid) 2>/dev/null || true; fi; "
        "sleep 1; sudo -n ls -lh " + args.remote_dir + " 2>/dev/null | tail -6; sudo -n rm -f /tmp/live_multiclass_tcpdump.pid"
    )

    print("=" * 78, flush=True)
    print(f"campaign: {campaign}; windows: {n_windows}; state: {args.state}", flush=True)
    print("schedule:", json.dumps(schedule, ensure_ascii=False), flush=True)
    print("monitor command:", " ".join(monitor_cmd), flush=True)
    print("tcpdump remote:", tcpdump_remote, flush=True)
    for a, b, label, kind in segs:
        if kind:
            print(f"  attack {label} at t0+{a}s+{args.attack_delay:g}s: ssh debian@{args.attacker} {attack_cmd(args.attacker, kind, args.victim)}", flush=True)
    if args.manual:
        print("MANUAL MODE: this script will NOT launch attacks; run these from lab-attacker at the listed times.", flush=True)
        print(f"  open an attacker shell first: ssh debian@{args.attacker}", flush=True)
        for a, b, label, kind in segs:
            if kind:
                start = t0_planned + a + args.attack_delay
                print(f"  {label:10s} start {datetime.datetime.fromtimestamp(start).strftime('%H:%M:%S')}  (window ends {datetime.datetime.fromtimestamp(t0_planned + b).strftime('%H:%M:%S')})", flush=True)
                print(f"             {attack_cmd(args.attacker, kind, args.victim)}", flush=True)
    print("=" * 78, flush=True)
    if args.dry_run:
        print("DRY RUN: no VM commands executed, no attacks started, no files written.", flush=True)
        return

    # Write schedule so the monitor and audit can read it.
    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    if not pathlib.Path(args.model).exists():
        raise SystemExit(f"model checkpoint not found: {args.model}; run lab/train_live_multiclass.py first")
    schedule_path.write_text(json.dumps(schedule, ensure_ascii=False, indent=1), encoding="utf-8")

    # Pre-flight SSH checks (read-only).
    for name, ip in [("victim", args.victim), ("attacker", args.attacker), ("normal", args.normal)]:
        r = ssh(ip, "hostname", timeout=20)
        if r.returncode != 0:
            raise RuntimeError(f"SSH to {name} ({ip}) failed: {r.stderr[-300:]}")
        print(f"SSH {name}: {r.stdout.strip()}", flush=True)

    monitor_proc = None
    monitor_log = None
    try:
        ensure_services(args.victim)
        start_normal_loop(args.normal, pathlib.Path(args.normal_loop))

        # Recompute t0 from current time.  Multi-window demos align to the next
        # minute boundary; single-attack demos start immediately (t0 = now + 3s).
        now = time.time()
        t0 = now + 3.0 if args.only else (int(now // 60) + 1) * 60 + 2
        schedule = {
            "t0": t0,
            "t0_iso": datetime.datetime.fromtimestamp(t0).isoformat(),
            "campaign": campaign,
            "windows": n_windows,
            "window_seconds": 60,
            "segments": [
                {"start": t0 + a, "end": t0 + b, "label": label, "kind": kind}
                for a, b, label, kind in segs
            ],
        }
        schedule_path.write_text(json.dumps(schedule, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"t0={schedule['t0_iso']} (in {t0 - time.time():.1f}s)", flush=True)

        # Start the monitor first so it publishes the initial running state and waits for t0.
        monitor_log = open("/tmp/live_multiclass_monitor.log", "w", encoding="utf-8")
        monitor_proc = subprocess.Popen(monitor_cmd, stdout=monitor_log, stderr=subprocess.STDOUT, cwd=str(REPO))
        print(f"monitor pid={monitor_proc.pid}; log=/tmp/live_multiclass_monitor.log", flush=True)

        # Start rotating tcpdump just before t0.
        wait_until(t0 - 0.7)
        r = ssh(args.victim, tcpdump_remote, timeout=30)
        if r.returncode != 0 or "tcpdump" not in (r.stdout + r.stderr).lower():
            print("WARN: tcpdump start output:", r.stdout[-500:], r.stderr[-500:], flush=True)
        print(f"capture started {datetime.datetime.now().isoformat(timespec='seconds')}; waiting for t0 ...", flush=True)

        if args.manual:
            print("MANUAL MODE active: waiting for the scheduled windows. Run attacks from a second terminal now.", flush=True)
            for a, b, label, kind in segs:
                if kind:
                    print(
                        f"  scheduled {label:10s} at "
                        f"{datetime.datetime.fromtimestamp(t0 + a + args.attack_delay).strftime('%H:%M:%S')}",
                        flush=True,
                    )
        else:
            for a, b, label, kind in segs:
                wait_until(t0 + a + (args.attack_delay if kind else 0.0))
                if kind:
                    print("START", label, datetime.datetime.now().isoformat(timespec="seconds"), flush=True)
                    r = ssh(args.attacker, attack_cmd(args.attacker, kind, args.victim), timeout=90)
                    print("END  ", label, datetime.datetime.now().isoformat(timespec="seconds"), "rc", r.returncode, flush=True)

        # The monitor processes the last window at t0 + N*60 + wait_offset and publishes completed.
        remaining = max(0.0, t0 + n_windows * 60 + 8 - time.time())
        if remaining:
            time.sleep(remaining)
        if monitor_proc is not None:
            try:
                rc = monitor_proc.wait(timeout=args.monitor_timeout)
                print(f"monitor exited rc={rc}", flush=True)
            except subprocess.TimeoutExpired:
                print("WARN: monitor still running; terminating", flush=True)
                monitor_proc.terminate()
    finally:
        # Cleanup only what this script started.
        try:
            ssh(args.victim, stop_tcpdump_remote, timeout=30)
        except Exception as e:  # noqa: BLE001
            print("WARN: stop tcpdump failed:", e, flush=True)
        try:
            stop_normal_loop(args.normal)
        except Exception as e:  # noqa: BLE001
            print("WARN: stop normal loop failed:", e, flush=True)
        if monitor_proc is not None and monitor_proc.poll() is None:
            monitor_proc.terminate()
        if monitor_log is not None:
            monitor_log.close()

    # Print final state summary.
    try:
        st = json.loads(pathlib.Path(args.state).read_text(encoding="utf-8"))
        print("FINAL STATE:", st.get("status"), "windows:", len(st.get("windows", [])), flush=True)
        for w in st.get("windows", []):
            print(f"  {w.get('window')} n={w.get('n_flows')} pred={w.get('pred_type')} plan={w.get('plan_label')} alert={w.get('alert')}", flush=True)
        print("state:", args.state, flush=True)
    except Exception as e:  # noqa: BLE001
        print("WARN: could not read final state:", e, flush=True)


if __name__ == "__main__":
    main()
