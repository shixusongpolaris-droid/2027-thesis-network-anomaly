#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 runtime helpers: protocol hashing, append-only JSONL and process health."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TZ_CN = datetime.timezone(datetime.timedelta(hours=8))


def now_iso(ts: float | None = None) -> str:
    dt = datetime.datetime.fromtimestamp(time.time() if ts is None else ts, TZ_CN)
    return dt.isoformat(timespec="milliseconds")


def epoch_ms(ts: float | None = None) -> int:
    return int(round((time.time() if ts is None else ts) * 1000))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_jsonl(path: str | Path, record: dict) -> float:
    """Append one compact JSON line and fsync. Returns monotonic completion time."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return time.monotonic()


def load_window_keys(path: str | Path) -> set[tuple[int, int]]:
    """Load (width_s, start_at) keys from an existing window_log for idempotent append."""
    keys: set[tuple[int, int]] = set()
    p = Path(path)
    if not p.is_file():
        return keys
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                keys.add((int(rec["width_s"]), int(rec["start_at"])))
            except Exception:
                continue
    return keys


def baseline_integrity() -> dict:
    m = ROOT / "results/activity_clock/baseline_sha256.json"
    if not m.is_file():
        return {"ok": False, "reason": "baseline manifest missing", "manifest": str(m)}
    items = json.loads(m.read_text(encoding="utf-8"))
    bad = [n for n, e in items.items() if not (ROOT / n).is_file() or sha256_file(ROOT / n) != e]
    return {
        "manifest": "results/activity_clock/baseline_sha256.json",
        "manifest_sha256": sha256_file(m),
        "files": len(items),
        "bad": bad,
        "ok": not bad,
    }


def git_snapshot() -> dict:
    import subprocess

    def run(cmd):
        try:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:
            return ""

    head = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--short"])
    return {
        "head": head,
        "dirty_files": len([x for x in status.splitlines() if x.strip()]),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
        "status_head": "\n".join(status.splitlines()[:40]),
    }


_cpu_sample = None

def process_health() -> dict:
    """Process/system health sample; never raises."""
    out: dict = {"sample_wall": now_iso(), "sample_monotonic": time.monotonic()}
    try:
        import psutil

        p = psutil.Process()
        try:
            global _cpu_sample
            cpu = p.cpu_times()
            now = time.monotonic()
            total = cpu.user + cpu.system
            prev, _cpu_sample = _cpu_sample, (p.pid, now, total)
            out["cpu_method"] = "process_seconds_per_wall_second_v1"
            out["cpu_percent"] = None
            if prev and prev[0] == p.pid and now > prev[1]:
                out["cpu_percent"] = round(100 * (total-prev[2]) / (now-prev[1]), 3)
                out["cpu_interval_s"] = now-prev[1]
        except Exception:
            out["cpu_percent"] = None
        try:
            mi = p.memory_info()
            out["rss_mb"] = round(mi.rss / (1024 * 1024), 2)
        except Exception:
            out["rss_mb"] = None
        try:
            kids = p.children(recursive=True)
            out["children"] = len(kids)
            out["children_rss_mb"] = round(sum((c.memory_info().rss for c in kids if c.is_running())) / (1024 * 1024), 2)
        except Exception:
            out["children"] = None
            out["children_rss_mb"] = None
        try:
            vm = psutil.virtual_memory()
            out["system_mem_available_mb"] = round(vm.available / (1024 * 1024), 2)
            out["system_mem_percent"] = float(vm.percent)
        except Exception:
            pass
        try:
            du = psutil.disk_usage(str(ROOT))
            out["disk_free_gb"] = round(du.free / (1024**3), 2)
        except Exception:
            pass
    except Exception as exc:  # noqa: BLE001
        out["psutil_error"] = f"{type(exc).__name__}: {exc}"
    try:
        out["load1"] = round(os.getloadavg()[0], 3)
    except Exception:
        pass
    try:
        out["pid"] = os.getpid()
    except Exception:
        pass
    return out


def environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname_role": "mac-local-dashboard",
        "hostname": socket.gethostname(),
        "tz": "Asia/Shanghai",
        "cwd": str(ROOT),
    }
