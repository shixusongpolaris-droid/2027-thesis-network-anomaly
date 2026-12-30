#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Always-on victim8 realtime monitoring service.

What it does
------------
1. Starts a continuously rotating 60s tcpdump on lab-victim8 (aligned to the
   next minute boundary), writes to /tmp/victim8_realtime/cap/cap_*.pcap.
2. Processes every completed 60s pcap with the SAME verified pipeline as the
   demo (cicflowmeter -> 99-dim flow features -> flow/host/service hetero GAT,
   3-seed ensemble).  Window classification remains 60s; no schedule/plan label
   is used for detection.
3. Writes web/data/realtime_state.json: rolling windows + automatic alert
   events + per-window peer/IP topology (model predictions aggregated by IP).
4. Runs a lightweight live tcpdump text stream (separate from model capture) to
   aggregate CURRENT-minute peer traffic and writes web/data/topology_live.json.
   This live layer is for topology visualization only; attack labels/colours
   are only added after a 60s window has been classified by the model.
5. Optionally starts the lab normal background loop on normal8 so the topology
   has real background traffic (for demos).  Uses real live history only; no
   canned/pre-recorded attack history.

Usage:
    .venv/bin/python lab/victim8_realtime_service.py
    .venv/bin/python lab/victim8_realtime_service.py --no-normal-loop
Stop:
    pkill -f 'lab/victim8_realtime_service.py'
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LAB = REPO / "lab"
sys.path.insert(0, str(LAB))
import live_monitor_multiclass as LM  # noqa: E402
from run_live_multiclass_campaign import (  # noqa: E402
    SSH,
    ensure_services,
    start_normal_loop,
    stop_normal_loop,
)

VICTIM = "192.168.64.17"
ATTACKER = "192.168.64.3"
NORMAL = "192.168.64.18"
VICTIM_IFACE = "enp0s1"
REMOTE_DIR = "/tmp/victim8_realtime"
REMOTE_CAP_DIR = REMOTE_DIR + "/cap"
REMOTE_PATTERN = "cap_%Y%m%d_%H%M%S.pcap"
CAPTURE_FILTER = "ip and not (host 192.168.64.1 and port 22) and not port 5353"
LIVE_FILTER = f"ip and host {VICTIM} and not host 192.168.64.1 and not port 5353"
MODEL_PATH = LAB / "live_multiclass_state.pt"
STATE_PATH = REPO / "web" / "data" / "realtime_state.json"
LIVE_PATH = REPO / "web" / "data" / "topology_live.json"
PID_PATH = Path("/tmp/victim8_realtime_service.pid")
WORK_DIR = Path("/tmp/victim8_realtime/work")
KEEP_WINDOWS = 48
KEEP_REMOTE_FILES = 20

STOP_EVENT = threading.Event()


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def ssh(remote_cmd: str, timeout: int = 25) -> subprocess.CompletedProcess:
    return subprocess.run(SSH + [f"debian@{VICTIM}", remote_cmd], capture_output=True, text=True, timeout=timeout)


def wait_until(ts: float) -> None:
    while not STOP_EVENT.is_set():
        d = ts - time.time()
        if d <= 0:
            return
        time.sleep(min(d, 0.5))


# ---------------------------------------------------------------------------
# Remote capture
# ---------------------------------------------------------------------------
def start_capture() -> None:
    remote = (
        f"sudo -n sh -c 'rm -rf {REMOTE_CAP_DIR}; mkdir -p {REMOTE_CAP_DIR}; chmod 777 {REMOTE_CAP_DIR}; "
        f"nohup tcpdump -i {VICTIM_IFACE} -G 60 -U -w {REMOTE_CAP_DIR}/{REMOTE_PATTERN} "
        f"\"{CAPTURE_FILTER}\" >{REMOTE_DIR}/tcpdump.log 2>&1 & "
        f"echo $! > {REMOTE_DIR}/tcpdump.pid; sleep 1; cat {REMOTE_DIR}/tcpdump.pid; tail -2 {REMOTE_DIR}/tcpdump.log'"
    )
    r = ssh(remote, timeout=30)
    if r.returncode != 0 or "tcpdump" not in (r.stdout + r.stderr).lower():
        log(f"WARN capture start: rc={r.returncode} out={r.stdout[-300:]} err={r.stderr[-300:]}")
    else:
        log(f"capture started: {r.stdout.strip().splitlines()[:2]}")


def stop_capture() -> None:
    remote = (
        f"if [ -f {REMOTE_DIR}/tcpdump.pid ]; then sudo -n kill -INT $(cat {REMOTE_DIR}/tcpdump.pid) 2>/dev/null || true; fi; "
        f"sleep 1; sudo -n pkill -f 'tcpdump -i {VICTIM_IFACE}.*{REMOTE_DIR}' 2>/dev/null || true; true"
    )
    try:
        ssh(remote, timeout=20)
    except Exception as exc:
        log(f"WARN stop capture: {exc}")


def list_remote_pcaps() -> list[str]:
    r = ssh(f"ls -1 {REMOTE_CAP_DIR}/*.pcap 2>/dev/null | sort", timeout=20)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


def cleanup_remote_files(files: list[str]) -> None:
    # Keep the newest KEEP_REMOTE_FILES-2 files; never delete a file still being written.
    if len(files) <= KEEP_REMOTE_FILES - 2:
        return
    to_delete = files[:-KEEP_REMOTE_FILES]
    for f in to_delete:
        try:
            ssh(f"rm -f {f}", timeout=10)
        except Exception:
            pass


def window_ts_from_name(name: str) -> pd.Timestamp:
    m = re.search(r"cap_(\d{8})_(\d{6})\.pcap$", name)
    if m:
        try:
            return pd.Timestamp(datetime.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")).floor("min")
        except ValueError:
            pass
    return pd.Timestamp(datetime.datetime.now()).floor("min")


# ---------------------------------------------------------------------------
# Model window processing
# ---------------------------------------------------------------------------
def build_topology(cur: pd.DataFrame, pred: np.ndarray, probs: np.ndarray) -> dict:
    """Aggregate model flow predictions by remote IP for this window."""
    peers: dict[str, dict] = {}
    for j, r in cur.reset_index(drop=True).iterrows():
        src, dst = str(r["src_ip"]), str(r["dst_ip"])
        if src == VICTIM:
            peer, direction = dst, "out"
        elif dst == VICTIM:
            peer, direction = src, "in"
        else:
            continue
        if peer == VICTIM:
            continue
        cls = int(pred[j])
        label = LM.CLASSES[cls]
        p = peers.setdefault(peer, {
            "ip": peer, "flows": 0, "attack_flows": 0, "normal_flows": 0,
            "in_flows": 0, "out_flows": 0, "pred_counts": {c: 0 for c in LM.CLASSES},
            "services": {},
        })
        p["flows"] += 1
        p["in_flows" if direction == "in" else "out_flows"] += 1
        p["pred_counts"][label] += 1
        if cls != 0:
            p["attack_flows"] += 1
        else:
            p["normal_flows"] += 1
        port = str(r["dst_port"] if dst == VICTIM else r["src_port"])
        proto = str(r.get("protocol", ""))
        key = f"{port}/{proto}"
        svc = p["services"].setdefault(key, {"service": key, "flows": 0, "attack_flows": 0})
        svc["flows"] += 1
        if cls != 0:
            svc["attack_flows"] += 1
    out = []
    for p in peers.values():
        attacks = {k: v for k, v in p["pred_counts"].items() if k != "Normal" and v > 0}
        p["pred_type"] = max(attacks, key=attacks.get) if attacks else "Normal"
        p["attack_share"] = round(p["attack_flows"] / max(p["flows"], 1), 4)
        p["alert"] = bool(p["attack_flows"] > 0)
        p["services"] = sorted(p["services"].values(), key=lambda x: (-x["attack_flows"], -x["flows"]))[:6]
        out.append(p)
    out.sort(key=lambda p: (-p["attack_flows"], -p["flows"], p["ip"]))
    return {"center": VICTIM, "peers": out}


def process_window(raw_pcap: Path, win_ts: pd.Timestamp, idx: int, hist: pd.DataFrame, bundle: dict):
    raw_csv = WORK_DIR / f"win_{idx:04d}_flows_raw.csv"
    raw, err = LM.run_cicflowmeter(raw_pcap, raw_csv)
    if err:
        log(f"WARN cicflowmeter window {idx}: {err}")
    if raw is None:
        raw = pd.DataFrame()
    cur = LM.prepare_flows(raw, VICTIM, ATTACKER, NORMAL, window_ts=win_ts) if len(raw) else pd.DataFrame()
    if len(cur) == 0:
        probs = np.zeros((0, len(LM.CLASSES)), dtype=np.float32)
        pred = np.zeros(0, dtype=np.int64)
        row = LM.summarize_window(probs, pred, idx, win_ts, None)
        row["topology"] = {"center": VICTIM, "peers": []}
    else:
        hist, cur_feat = LM.add_temporal_features_bounded(hist, cur, bundle["cicids"])
        probs, pred = LM.predict_window(cur_feat, win_ts.strftime("%Y-%m-%d %H:%M"), bundle)
        row = LM.summarize_window(probs, pred, idx, win_ts, None)
        row["topology"] = build_topology(cur, pred, probs)
    row["pcap"] = raw_pcap.name
    return row, hist


# ---------------------------------------------------------------------------
# Live traffic stats (text tcpdump stream)
# ---------------------------------------------------------------------------
LIVE_RE = re.compile(r"^\d+\.\d+\s+IP\s+(\d+\.\d+\.\d+\.\d+)(?:\.(\d+))?\s+>\s+(\d+\.\d+\.\d+\.\d+)(?:\.(\d+))?:\s*(.*)$")


class LiveStats:
    def __init__(self):
        self.lock = threading.Lock()
        self.minute = int(time.time() // 60)
        self.peers: dict[str, dict] = {}
        self.proc: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None

    def _reset_if_new_minute(self, minute: int):
        if minute != self.minute:
            self.minute = minute
            self.peers = {}

    def add_packet(self, src: str, dst: str, rest: str):
        if src != VICTIM and dst != VICTIM:
            return
        if src == VICTIM:
            peer, direction = dst, "out"
        else:
            peer, direction = src, "in"
        if peer == VICTIM:
            return
        # payload length (not full frame size); mostly for tooltip/volume cue
        m = re.search(r"(?:tcp\s+|UDP, length\s+|length\s+)(\d+)", rest)
        payload = int(m.group(1)) if m else 0
        now = time.time()
        minute = int(now // 60)
        with self.lock:
            self._reset_if_new_minute(minute)
            p = self.peers.setdefault(peer, {
                "ip": peer, "packets": 0, "payload_bytes": 0,
                "in_packets": 0, "in_bytes": 0, "out_packets": 0, "out_bytes": 0,
                "first_seen": now, "last_seen": now,
            })
            p["packets"] += 1
            p["payload_bytes"] += payload
            if direction == "in":
                p["in_packets"] += 1
                p["in_bytes"] += payload
            else:
                p["out_packets"] += 1
                p["out_bytes"] += payload
            p["last_seen"] = now

    def snapshot(self) -> dict:
        with self.lock:
            peers = []
            for p in self.peers.values():
                peers.append({
                    "ip": p["ip"], "packets": p["packets"], "payload_bytes": p["payload_bytes"],
                    "in_packets": p["in_packets"], "in_bytes": p["in_bytes"],
                    "out_packets": p["out_packets"], "out_bytes": p["out_bytes"],
                    "last_seen": datetime.datetime.fromtimestamp(p["last_seen"]).astimezone().isoformat(timespec="seconds"),
                })
            peers.sort(key=lambda x: (-x["packets"], x["ip"]))
            return {
                "updated_at": now_iso(),
                "minute": datetime.datetime.fromtimestamp(self.minute * 60).astimezone().isoformat(timespec="seconds"),
                "center": VICTIM,
                "window_seconds": 60,
                "peers": peers,
                "note": "当前分钟实时包统计（仅用于流量拓扑展示；攻击判定以 60 秒窗口模型为准）",
            }

    def _reader(self):
        cmd = SSH + [f"debian@{VICTIM}", f'sudo -n tcpdump -i {VICTIM_IFACE} -nn -tt -l -q "{LIVE_FILTER}"']
        while not STOP_EVENT.is_set():
            try:
                self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
                assert self.proc.stdout is not None
                while not STOP_EVENT.is_set():
                    r, _, _ = select.select([self.proc.stdout], [], [], 1.0)
                    if r:
                        line = self.proc.stdout.readline()
                        if not line:
                            break
                        m = LIVE_RE.match(line.strip())
                        if m:
                            self.add_packet(m.group(1), m.group(3), m.group(5))
                    # flush heartbeat at least every second
                    atomic_write(LIVE_PATH, self.snapshot())
            except Exception as exc:
                log(f"WARN live stats: {exc}")
            finally:
                try:
                    if self.proc is not None and self.proc.poll() is None:
                        self.proc.terminate()
                except Exception:
                    pass
                try:
                    atomic_write(LIVE_PATH, self.snapshot())
                except Exception:
                    pass
            if not STOP_EVENT.is_set():
                time.sleep(2)

    def start(self):
        self.thread = threading.Thread(target=self._reader, daemon=True, name="live-stats")
        self.thread.start()


# ---------------------------------------------------------------------------
# Main service
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Always-on victim8 realtime monitoring service (60s windows + live topology stats)")
    ap.add_argument("--no-normal-loop", action="store_true", help="do not start normal8 background loop")
    ap.add_argument("--no-capture", action="store_true", help="do not start remote tcpdump (for testing only)")
    ap.add_argument("--model", default=str(MODEL_PATH))
    args = ap.parse_args()

    if PID_PATH.exists():
        try:
            old = int(PID_PATH.read_text().strip())
            os.kill(old, 0)
            print(f"ERROR: service already running pid={old}", file=sys.stderr)
            return 2
        except Exception:
            pass
    PID_PATH.write_text(str(os.getpid()))
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    REPO.joinpath("web", "data").mkdir(parents=True, exist_ok=True)

    def _stop(signum, frame):
        log(f"signal {signum}: stopping")
        STOP_EVENT.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    log("loading model bundle ...")
    bundle = LM.load_bundle(args.model)
    started_at = now_iso()
    state = {
        "mode": "realtime",
        "title": "victim8 实时监听",
        "subtitle": "常驻采集 · 60 秒窗口时序异构图 GAT · 四分类",
        "live": True,
        "service": "victim8_realtime",
        "campaign": "realtime_continuous",
        "model": "temporal heterogeneous GAT (flow/host/service, 76+23 dims, 3-seed ensemble)",
        "window_seconds": 60,
        "feature_protocol": LM.HISTORY_PROTOCOL,
        "history_steps": LM.HISTORY_STEPS,
        "started_at": started_at,
        "updated_at": started_at,
        "status": "running",
        "center": VICTIM,
        "windows": [],
        "alerts": [],
        "note": "常驻采集 + 60 秒窗口检测；plan_label 不使用；攻击告警只来自模型预测。live 拓扑层的实时流量不参与判定。",
    }
    atomic_write(STATE_PATH, state)
    atomic_write(LIVE_PATH, {"updated_at": started_at, "center": VICTIM, "peers": [], "note": "等待实时流量…"})

    normal_started = False
    live = LiveStats()
    try:
        if not args.no_capture:
            log("checking/starting victim8 services + normal8 background ...")
            ensure_services(VICTIM)
            if not args.no_normal_loop:
                start_normal_loop(NORMAL, LAB / "normal15_loop.sh")
                normal_started = True

        live.start()

        if not args.no_capture:
            # Align capture start to the next minute boundary so 60s files align with wall-clock minutes.
            align = (int(time.time() // 60) + 1) * 60 + 0.6
            log(f"waiting {align - time.time():.1f}s to align capture to next minute ...")
            wait_until(align)
            if STOP_EVENT.is_set():
                return 0
            start_capture()

        hist = pd.DataFrame()
        processed: set[str] = set()
        processed_order: list[str] = []
        next_idx = 0
        log("continuous monitor loop started")
        while not STOP_EVENT.is_set():
            try:
                files = list_remote_pcaps()
            except Exception as exc:
                log(f"WARN list pcaps: {exc}")
                time.sleep(3)
                continue
            # all files except the newest (still being written) are complete
            complete = files[:-1] if len(files) > 1 else []
            for remote in complete:
                name = Path(remote).name
                if name in processed:
                    continue
                win_ts = window_ts_from_name(name)
                local = WORK_DIR / f"cap_{next_idx:04d}.pcap"
                try:
                    r = subprocess.run(
                        ["scp", "-q", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                         "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=10",
                         f"debian@{VICTIM}:{remote}", str(local)],
                        capture_output=True, text=True, timeout=60,
                    )
                    if r.returncode != 0 or not local.exists():
                        log(f"WARN scp {name}: {r.stderr[-200:]}")
                        processed.add(name)
                        continue
                    row, hist = process_window(local, win_ts, next_idx, hist, bundle)
                    state["windows"].append(row)
                    state["windows"] = state["windows"][-KEEP_WINDOWS:]
                    if row.get("alert"):
                        event = {
                            "i": row["i"], "window": row["window"], "time": row["time"],
                            "pred_type": row["pred_type"], "n_flows": row["n_flows"],
                            "attack_flows": sum(v for k, v in row["pred_counts"].items() if k != "Normal"),
                            "attack_flow_share": row["attack_flow_share"],
                            "peers": [p["ip"] for p in row.get("topology", {}).get("peers", []) if p.get("alert")],
                        }
                        state["alerts"].append(event)
                        state["alerts"] = state["alerts"][-100:]
                    state["updated_at"] = now_iso()
                    atomic_write(STATE_PATH, state)
                    log(f"[win {row['i']}] {row['window']} n={row['n_flows']} pred={row['pred_type']} "
                        f"alert={row['alert']} share={row['attack_flow_share']} peers={[(p['ip'], p['attack_flows']) for p in row.get('topology',{}).get('peers',[])]}")
                    processed.add(name)
                    processed_order.append(name)
                    next_idx += 1
                    if len(processed_order) % 5 == 0:
                        cleanup_remote_files(files)
                except Exception as exc:
                    log(f"WARN process {name}: {type(exc).__name__}: {exc}")
                    processed.add(name)
                time.sleep(0.2)
            cleanup_remote_files(files)
            time.sleep(1.5)
    finally:
        log("cleanup ...")
        STOP_EVENT.set()
        if not args.no_capture:
            try:
                stop_capture()
            except Exception as exc:
                log(f"WARN cleanup capture: {exc}")
        if normal_started:
            try:
                stop_normal_loop(NORMAL)
            except Exception as exc:
                log(f"WARN cleanup normal loop: {exc}")
        state["status"] = "stopped"
        state["live"] = False
        state["updated_at"] = now_iso()
        try:
            atomic_write(STATE_PATH, state)
        except Exception:
            pass
        try:
            PID_PATH.unlink()
        except Exception:
            pass
        log("service stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
