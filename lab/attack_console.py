#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local web console to control victim8 attacks / demo.

Usage:
    .venv/bin/python lab/attack_console.py [port]     # default 8766

Serves a single-page control console at http://127.0.0.1:8766/.
It only binds to localhost. All actions are whitelisted: demo, attack_* and stop.
The detection dashboard (8765) remains a separate service and is linked from the page.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAB = REPO / "lab"
VENV_PY = REPO / ".venv" / "bin" / "python"
PY = str(VENV_PY if VENV_PY.exists() else Path(sys.executable))
AUTO_ATTACK = LAB / "auto_attack_victim8.py"
UI_HTML = LAB / "attack_console.html"
STATE_PATH = REPO / "web" / "data" / "multiclass_live_state.json"
JOB_LOG = Path("/tmp/attack_console_job.log")
REALTIME_PID = Path("/tmp/victim8_realtime_service.pid")
MONITOR_LOG = Path("/tmp/live_multiclass_monitor.log")
DASHBOARD_URL = "http://127.0.0.1:8765/"
VICTIM = "192.168.64.17"
ATTACKER = "192.168.64.3"
NORMAL = "192.168.64.18"

_LOCK = threading.RLock()
_JOB: dict = {"proc": None, "label": None, "action": None, "started_at": None, "log_file": None}
_VM_CACHE = {"t": 0.0, "data": {}}

PATTERNS = {
    "auto_attack": "lab/auto_attack_victim8.py",
    "campaign": "lab/run_live_multiclass_campaign.py",
    "monitor": "lab/live_monitor_multiclass.py",
}

SSH_BASE = [
    "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=2", "-o", "BatchMode=yes",
]


def pgrep(pattern: str) -> list[int]:
    try:
        r = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, timeout=3)
        return [int(x) for x in r.stdout.split()] if r.returncode == 0 else []
    except Exception:
        return []


def processes() -> dict:
    return {name: pgrep(pat) for name, pat in PATTERNS.items()}


def realtime_status() -> dict:
    pid = None
    try:
        pid = int(REALTIME_PID.read_text().strip())
        os.kill(pid, 0)
    except Exception:
        pid = None
    procs = pgrep("lab/victim8_realtime_service.py")
    running = pid is not None or bool(procs)
    return {"running": running, "pid": pid or (procs[0] if procs else None), "pids": procs}


def ssh_ok(ip: str) -> bool:
    try:
        r = subprocess.run(SSH_BASE + [f"debian@{ip}", "echo ok"], capture_output=True, text=True, timeout=4)
        return r.returncode == 0 and "ok" in r.stdout
    except Exception:
        return False


def vm_status(force: bool = False) -> dict:
    now = time.time()
    if force or now - _VM_CACHE["t"] > 8.0:
        _VM_CACHE["data"] = {
            "victim8": ssh_ok(VICTIM),
            "attacker": ssh_ok(ATTACKER),
            "normal8": ssh_ok(NORMAL),
        }
        _VM_CACHE["t"] = now
    return dict(_VM_CACHE["data"])


def dashboard_ok() -> bool:
    try:
        with urllib.request.urlopen(DASHBOARD_URL, timeout=1.5) as r:
            return 200 <= r.status < 400
    except Exception:
        return False


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def read_tail(path: Path, max_lines: int = 120) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-max_lines:])
    except Exception:
        return ""


def state_summary() -> dict:
    s = read_json(STATE_PATH)
    if not isinstance(s, dict):
        return {"available": False}
    windows = []
    for w in s.get("windows", []):
        windows.append({
            "time": w.get("time"),
            "pred_type": w.get("pred_type"),
            "n_flows": w.get("n_flows"),
            "plan_label": w.get("plan_label"),
            "alert": bool(w.get("alert")),
            "pred_counts": w.get("pred_counts"),
        })
    return {
        "available": True,
        "campaign": s.get("campaign"),
        "status": s.get("status"),
        "updated_at": s.get("updated_at"),
        "mode": s.get("mode"),
        "live": bool(s.get("live")),
        "window_seconds": s.get("window_seconds"),
        "total_windows": s.get("total_windows"),
        "windows": windows,
    }


def _job_running() -> bool:
    p = _JOB.get("proc")
    return p is not None and p.poll() is None


def status_json() -> dict:
    procs = processes()
    running = _job_running()
    # If the job started by this server is running, its children show up in pgrep too;
    # expose them separately so UI can distinguish "our job" from external tasks.
    job = {
        "running": running,
        "label": _JOB.get("label"),
        "action": _JOB.get("action"),
        "started_at": _JOB.get("started_at"),
        "pid": _JOB.get("proc").pid if _JOB.get("proc") is not None else None,
        "exit_code": None if running or _JOB.get("proc") is None else _JOB.get("proc").poll(),
    }
    external_any = any(procs.values())
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "job": job,
        "processes": procs,
        "realtime": realtime_status(),
        "external_running": external_any,
        "busy": running or external_any,
        "dashboard_ok": dashboard_ok(),
        "dashboard_url": DASHBOARD_URL,
        "vms": vm_status(),
        "state": state_summary(),
        "logs": {
            "job": read_tail(JOB_LOG),
            "monitor": read_tail(MONITOR_LOG),
        },
        "target": {"victim8": VICTIM, "attacker": ATTACKER, "normal8": NORMAL},
    }


def _ssh_cleanup() -> None:
    cmds = [
        (VICTIM, 'sudo -n pkill -f "tcpdump -i enp0s1" 2>/dev/null || true'),
        (NORMAL, "pkill -f normal15_loop 2>/dev/null || true"),
    ]
    for ip, cmd in cmds:
        try:
            subprocess.run(SSH_BASE + [f"debian@{ip}", cmd], capture_output=True, text=True, timeout=8)
        except Exception:
            pass


def stop_all() -> str:
    with _LOCK:
        rt = realtime_status()
        for pid in rt.get("pids", []):
            try:
                os.kill(pid, signal.SIGINT)
            except Exception:
                pass
        p = _JOB.get("proc")
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGINT)
            except Exception:
                try:
                    p.terminate()
                except Exception:
                    pass
            try:
                p.wait(timeout=6)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:
                    pass
        # Also stop externally started campaign/monitor/auto-attack processes.
        for pat in PATTERNS.values():
            for pid in pgrep(pat):
                try:
                    os.kill(pid, signal.SIGINT)
                except Exception:
                    pass
        time.sleep(0.6)
        for pat in PATTERNS.values():
            for pid in pgrep(pat):
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
        _ssh_cleanup()
        _VM_CACHE["t"] = 0.0
    return "已发送停止信号（本地任务/常驻监听 + victim8 抓包 + normal8 背景循环）。"


def start_action(action: str, tail_normal: bool = False, start_vms: bool = True) -> tuple[int, str]:
    valid = {"demo", "demo_scan", "demo_bruteforce", "demo_dos",
             "attack_all", "attack_scan", "attack_bruteforce", "attack_dos"}
    if action not in valid:
        return 400, f"未知动作 {action!r}"
    with _LOCK:
        procs = processes()
        if _job_running():
            return 409, "已有任务正在运行；请等待完成或先点“停止当前任务”。"
        if any(procs.values()):
            return 409, "检测到外部 campaign / monitor / auto_attack 进程正在运行，请等它结束或先停止。"
        rt = realtime_status()
        if rt["running"] and action in ("demo", "demo_scan", "demo_bruteforce", "demo_dos"):
            return 409, "常驻实时监听正在运行；请使用“只发送攻击”按钮测试（Scan/BruteForce/DoS/全部三种），或先停止常驻监听。"
        if action == "demo":
            cmd = [PY, str(AUTO_ATTACK), "--mode", "demo"]
            if tail_normal:
                cmd.append("--tail-normal")
            if start_vms:
                cmd.append("--start-vms")
            label = "完整演示 Normal→Scan→Brute→DoS" + ("（5窗）" if tail_normal else "")
        elif action in ("demo_scan", "demo_bruteforce", "demo_dos"):
            kind = action.replace("demo_", "")
            cmd = [PY, str(AUTO_ATTACK), "--mode", "demo", "--only", kind]
            if start_vms:
                cmd.append("--start-vms")
            if kind == "scan":
                label = "单个演示：Scan（约 1 分钟）"
            elif kind == "dos":
                label = "单个演示：Normal → DoS/DDoS（约 2 分钟）"
            else:
                label = "单个演示：Scan → BruteForce（约 2 分钟）"
        elif action in ("attack_all", "attack_scan", "attack_bruteforce", "attack_dos"):
            kind = action.replace("attack_", "")
            cmd = [PY, str(AUTO_ATTACK), "--mode", "attack-only", "--kind", kind]
            if start_vms:
                cmd.append("--start-vms")
            label = f"只攻击：{kind}"
        try:
            logf = open(JOB_LOG, "wb")
            proc = subprocess.Popen(
                cmd, cwd=str(REPO), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
            )
            _JOB.update({"proc": proc, "label": label, "action": action,
                         "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "log_file": logf})
            _VM_CACHE["t"] = 0.0
            msg = f"已启动：{label}（pid={proc.pid}，日志 /tmp/attack_console_job.log）"
            if action in ("attack_all", "attack_scan", "attack_bruteforce", "attack_dos"):
                mon = pgrep(PATTERNS["monitor"])
                if not mon and not realtime_status()["running"]:
                    msg += "；注意：当前没有检测 monitor，仅发送攻击不会出现在检测看板。"
            return 200, msg
        except Exception as exc:
            return 500, f"启动失败：{exc}"


class Handler(BaseHTTPRequestHandler):
    server_version = "Victim8AttackConsole/1.0"

    def _json(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                data = UI_HTML.read_bytes()
            except Exception as exc:
                self._json(500, {"error": f"UI missing: {exc}"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/status":
            self._json(200, status_json())
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/action":
            self._json(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:
            self._json(400, {"ok": False, "message": "invalid JSON"})
            return
        action = str(payload.get("action", ""))
        if action == "stop":
            msg = stop_all()
            self._json(200, {"ok": True, "message": msg})
            return
        code, msg = start_action(
            action,
            tail_normal=bool(payload.get("tail_normal", False)),
            start_vms=bool(payload.get("start_vms", True)),
        )
        self._json(code, {"ok": code == 200, "message": msg})

    def log_message(self, fmt, *args):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", type=int, default=8766)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    if not UI_HTML.exists():
        print(f"ERROR: missing UI {UI_HTML}", file=sys.stderr)
        return 1
    port = args.port
    ThreadingHTTPServer.allow_reuse_address = True
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as httpd:
        httpd.daemon_threads = True
        url = f"http://127.0.0.1:{port}/"
        print(f"victim8 attack console serving at {url}", flush=True)
        if not args.no_open:
            try:
                import webbrowser
                webbrowser.open(url)
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
