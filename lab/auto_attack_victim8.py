#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 VS Code 里直接运行的 victim8 自动攻击 / 自动演示脚本。

默认模式（不带参数）——一键完整 live 演示：
  1. 检查 lab-victim8 / lab-attacker / lab-normal8 的 SSH 是否可达；
  2. 如果 Mac 看板 127.0.0.1:8765 没在跑，自动启动它；
  3. 调用已校验的 lab/run_live_multiclass_campaign.py：
       启动 victim8 抓包/服务 + normal8 正常背景 + monitor，
       自动发起一次完整攻击序列：
           第 1 分钟 Normal
           第 2 分钟 Scan（nmap）
           第 3 分钟 BruteForce（hydra）
           第 4 分钟 DoS/DDoS（hping3）
  4. 跑完后读取 web/data/multiclass_live_state.json，打印 4 个窗口结果。

用法（VS Code：打开本文件，选择 .venv Python，点 Run；或在终端）：
    .venv/bin/python lab/auto_attack_victim8.py
    .venv/bin/python lab/auto_attack_victim8.py --dry-run          # 只看计划
    .venv/bin/python lab/auto_attack_victim8.py --tail-normal       # 5 窗（多 1 个 Normal）
    .venv/bin/python lab/auto_attack_victim8.py --start-vms        # VM 没开则自动启动

单个攻击演示（含抓包+monitor，立即开始；不再等整分边界）：
    .venv/bin/python lab/auto_attack_victim8.py --only scan        # 1 窗约 1 分钟（无需历史）
    .venv/bin/python lab/auto_attack_victim8.py --only bruteforce  # 真实 Scan→BruteForce，约 2 分钟
    .venv/bin/python lab/auto_attack_victim8.py --only dos         # 真实 Normal→DoS，约 2 分钟

只攻击、不启动抓包/monitor（给已经有 monitor 的场合用）：
    .venv/bin/python lab/auto_attack_victim8.py --mode attack-only
    .venv/bin/python lab/auto_attack_victim8.py --mode attack-only --kind scan
    .venv/bin/python lab/auto_attack_victim8.py --mode attack-only --kind bruteforce
    .venv/bin/python lab/auto_attack_victim8.py --mode attack-only --kind dos
    .venv/bin/python lab/auto_attack_victim8.py --mode attack-only --dry-run

必须注意：
  * 默认演示模式会启动 tcpdump/monitor 并自动打 v8，耗时约 4–5 分钟；
  * 运行期间不要同时运行另一个 campaign / monitor；
  * attack-only 模式不会启动抓包/monitor，只发攻击；
  * 实机演示时不要在整分边界打攻击，脚本已用 +2 秒边界保护；
  * victim8 的标签仅用于演示核对（plan_label），模型输入不含标签。
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAB = REPO / "lab"
VENV_PY = REPO / ".venv" / "bin" / "python"
PY = str(VENV_PY if VENV_PY.exists() else Path(sys.executable))
DASHBOARD_URL = "http://127.0.0.1:8765/"
STATE_PATH = REPO / "web" / "data" / "multiclass_live_state.json"
CAMPAIGN = LAB / "run_live_multiclass_campaign.py"
DASHBOARD = LAB / "serve_dashboard.py"
UTMCTL = Path("/Applications/UTM.app/Contents/MacOS/utmctl")
VM_NAMES = ["lab-victim8", "lab-attacker", "lab-normal8"]

# 复用已校验的 campaign 的攻击定义与 SSH 参数，避免两套时序/命令漂移。
sys.path.insert(0, str(LAB))
from run_live_multiclass_campaign import attack_cmd, ssh, wait_until  # noqa: E402


def ping_dashboard() -> bool:
    try:
        with urllib.request.urlopen(DASHBOARD_URL, timeout=2) as r:
            return 200 <= r.status < 400
    except Exception:
        return False


def ssh_ok(ip: str, timeout: int = 10) -> bool:
    try:
        r = subprocess.run(
            [
                "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", f"debian@{ip}", "echo ok",
            ],
            capture_output=True, text=True, timeout=timeout,
        )
        return r.returncode == 0 and "ok" in r.stdout
    except Exception:
        return False


def check_hosts(args: argparse.Namespace, timeout: float = 5.0) -> bool:
    hosts = [("v8", args.victim), ("attacker", args.attacker)]
    if args.mode == "demo":
        hosts.append(("normal8", args.normal))
    ok = True
    for name, ip in hosts:
        good = ssh_ok(ip, timeout=int(timeout))
        print(f"  SSH {name:8s} {ip}: {'OK' if good else 'FAIL'}", flush=True)
        ok = ok and good
    return ok


def start_vms_if_requested(args: argparse.Namespace) -> None:
    if not args.start_vms or not UTMCTL.exists():
        return
    for vm in VM_NAMES:
        try:
            subprocess.run([str(UTMCTL), "start", vm], capture_output=True, text=True, timeout=30)
            print(f"  requested start: {vm}", flush=True)
        except Exception as exc:
            print(f"  WARN start {vm}: {exc}", flush=True)
    deadline = time.time() + 120
    while time.time() < deadline:
        if check_hosts(args, timeout=4):
            return
        time.sleep(5)
    print("  WARN: VM 仍未全部 SSH 可达，继续前请检查 UTM。", flush=True)


def ensure_dashboard() -> bool:
    if ping_dashboard():
        print(f"  dashboard 已在运行: {DASHBOARD_URL}", flush=True)
        return True
    log_path = Path("/tmp/auto_attack_dashboard.log")
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        [PY, str(DASHBOARD), "8765", "--no-open"],
        cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    for _ in range(20):
        time.sleep(0.5)
        if ping_dashboard():
            print(f"  dashboard 已启动: {DASHBOARD_URL} (pid={proc.pid}, log={log_path})", flush=True)
            return True
    print(f"  ERROR: dashboard 启动失败，见 {log_path}", flush=True)
    return False


def existing_monitor_running() -> bool:
    try:
        r = subprocess.run(["pgrep", "-f", "lab/live_monitor_multiclass.py"], capture_output=True, text=True)
        if r.returncode == 0:
            return True
        r = subprocess.run(["pgrep", "-f", "lab/run_live_multiclass_campaign.py"], capture_output=True, text=True)
        return r.returncode == 0
    except Exception:
        return False


def print_state(expect_total: int | None = None) -> bool:
    if not STATE_PATH.exists():
        print(f"  WARN: 找不到状态文件 {STATE_PATH}", flush=True)
        return False
    with open(STATE_PATH, encoding="utf-8") as f:
        s = json.load(f)
    print("\n=== FINAL STATE ===", flush=True)
    print(f"campaign: {s.get('campaign')}", flush=True)
    print(f"status:   {s.get('status')}   updated: {s.get('updated_at')}", flush=True)
    windows = s.get("windows", [])
    all_ok = True
    for w in windows:
        pred = w.get("pred_type")
        plan = w.get("plan_label")
        ok = pred == plan
        all_ok = all_ok and ok
        print(
            f"  {w.get('time')}  flows={w.get('n_flows'):5d}  pred={pred:<10s} "
            f"plan={plan:<10s}  alert={w.get('alert')}  {'OK' if ok else 'MISMATCH'}",
            flush=True,
        )
    if expect_total is not None and len(windows) != expect_total:
        print(f"  WARN: window count {len(windows)} != expected {expect_total}", flush=True)
        all_ok = False
    print(f"  dashboard: {DASHBOARD_URL} (refresh page if needed)", flush=True)
    return all_ok


def run_demo(args: argparse.Namespace) -> int:
    if args.only and args.tail_normal:
        print("ERROR: --only 不能和 --tail-normal 一起用。", flush=True)
        return 2
    print("\n[1/3] 检查 VM SSH ...", flush=True)
    if not check_hosts(args):
        start_vms_if_requested(args)
        if not check_hosts(args):
            if args.dry_run:
                print("  dry-run: VM 未就绪，但仍打印计划。", flush=True)
            else:
                print("ERROR: VM SSH 未就绪。请先启动 UTM 和 lab-victim8/lab-attacker/lab-normal8，", flush=True)
                print("       或用 --start-vms 让脚本尝试启动。", flush=True)
                return 2
    if not args.dry_run and existing_monitor_running():
        print("ERROR: 已有 monitor/campaign 在运行，请等它结束，或先停止旧进程再运行。", flush=True)
        return 2

    print("\n[2/3] 检查/启动 Mac 看板 ...", flush=True)
    if not args.dry_run and not args.no_dashboard and not ensure_dashboard():
        return 3

    print("\n[3/3] 运行 live campaign（自动攻击 v8 一次）...", flush=True)
    cmd = [PY, str(CAMPAIGN)]
    if args.only:
        cmd += ["--only", args.only]
    if args.tail_normal:
        cmd.append("--tail-normal")
    if args.dry_run:
        cmd.append("--dry-run")
    print("  command:", " ".join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, cwd=str(REPO)).returncode
    except KeyboardInterrupt:
        print("\n已中断。", flush=True)
        return 130
    if rc != 0:
        print(f"ERROR: campaign exit code {rc}", flush=True)
        return rc
    if args.dry_run:
        print("\ndry-run 完成：没有启动抓包、没有发起攻击、没有写状态。", flush=True)
        return 0

    print("\n验证结果 ...", flush=True)
    if args.only:
        expect = 1 if args.only == "scan" else 2
    else:
        expect = 5 if args.tail_normal else 4
    ok = print_state(expect_total=expect)
    return 0 if ok else 4


def run_attack_only(args: argparse.Namespace) -> int:
    print("\n[attack-only] 不启动抓包/monitor，只向 victim8 发攻击。", flush=True)
    if not check_hosts(args):
        start_vms_if_requested(args)
        if not check_hosts(args):
            if not args.dry_run:
                print("ERROR: attacker 或 victim8 SSH 不可达。", flush=True)
                return 2
    kinds_map = {
        "all": ["scan", "bruteforce", "dos"],
        "scan": ["scan"],
        "bruteforce": ["bruteforce"],
        "dos": ["dos"],
    }
    kinds = kinds_map[args.kind]
    base = (int(time.time() // 60) + 1) * 60
    plan = [(kind, base + 2 + i * 60) for i, kind in enumerate(kinds)]
    print("计划（每个攻击在整分边界后 +2s 开始，避免跨窗污染）:", flush=True)
    for kind, ts in plan:
        print(f"  {datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')}  {kind}", flush=True)
        print(f"    ssh debian@{args.attacker} {attack_cmd(args.attacker, kind, args.victim)}", flush=True)
    if args.dry_run:
        print("dry-run：未发送任何攻击。", flush=True)
        return 0
    failed = False
    for kind, ts in plan:
        print(f"\n等待 {datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')} → {kind} ...", flush=True)
        wait_until(ts)
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] START {kind}", flush=True)
        r = ssh(args.attacker, attack_cmd(args.attacker, kind, args.victim), timeout=120)
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] END   {kind} rc={r.returncode}", flush=True)
        if r.stdout:
            print(r.stdout[-1200:], flush=True)
        if r.stderr:
            print(r.stderr[-500:], flush=True)
        failed = failed or (r.returncode != 0)
    print("\nattack-only 完成。", flush=True)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="在 VS Code 里运行的 victim8 自动攻击/自动演示脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "默认（无参数）: 完整 live 演示（抓包+monitor+Normal→Scan→Brute→DoS）。\n"
            "只攻击不抓包: --mode attack-only。\n"
            "示例: .venv/bin/python lab/auto_attack_victim8.py --dry-run"
        ),
    )
    ap.add_argument("--mode", choices=["demo", "attack-only"], default="demo",
                    help="demo=完整自动演示（默认）；attack-only=只发攻击，不启动抓包/monitor")
    ap.add_argument("--kind", choices=["all", "scan", "bruteforce", "dos"], default="all",
                    help="attack-only 模式下打哪种攻击（默认 all=依次打三种）")
    ap.add_argument("--victim", default="192.168.64.17")
    ap.add_argument("--attacker", default="192.168.64.3")
    ap.add_argument("--normal", default="192.168.64.18")
    ap.add_argument("--tail-normal", action="store_true", help="demo 模式：末尾再加一个 Normal 窗口（5 分钟）")
    ap.add_argument("--only", choices=["scan", "bruteforce", "dos"], default=None,
                    help="demo 模式：单个攻击演示（立即开始；Scan 1 窗约 1 分钟；DoS 为 Normal→DoS；BruteForce 为真实 Scan→BruteForce，2 窗约 2 分钟）")
    ap.add_argument("--no-dashboard", action="store_true", help="demo 模式：不检查/不启动看板")
    ap.add_argument("--start-vms", action="store_true", help="SSH 不通时尝试用 utmctl 启动 3 台 VM")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不启动抓包、不发攻击")
    args = ap.parse_args()

    print("=" * 78)
    print(f"victim8 auto attack | mode={args.mode} | python={PY}")
    print("=" * 78, flush=True)
    if args.mode == "attack-only" and args.only:
        print("ERROR: --only 仅用于 demo 模式；attack-only 请用 --kind。", flush=True)
        return 2
    if args.mode == "demo":
        return run_demo(args)
    return run_attack_only(args)


if __name__ == "__main__":
    sys.exit(main())
