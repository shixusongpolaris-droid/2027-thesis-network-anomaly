# -*- coding: utf-8 -*-
"""Orchestrate a ~5-minute VM-lab campaign: normal + scan + SSH brute force + SYN DoS.

Runs from the Mac host; controls lab-attacker/lab-normal/lab-victim over SSH.
Saves pcap + schedule JSON under datasets/experiments/vm_lab/.
"""
import json, subprocess, time, datetime, pathlib, sys, threading

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "datasets" / "experiments" / "vm_lab"; OUT.mkdir(parents=True, exist_ok=True)
VICTIM, ATTACKER, NORMAL = "192.168.64.9", "192.168.64.3", "192.168.64.10"
SSH = ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=10"]
# capture excludes host management SSH (.1->22) and mDNS to avoid non-lab noise; IP only
CAP_FILTER = "ip and not (host 192.168.64.1 and port 22) and not port 5353"

def run(cmd, timeout=120):
    print("+", " ".join(cmd[:4]), "...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    return r

def ssh(ip, remote, timeout=120):
    return run(SSH + ["debian@" + ip, remote], timeout=timeout)

def wait_until(ts):
    d = ts - time.time()
    if d > 0: time.sleep(d)

# 1) Start a richer, different normal background: HTTP 80 + HTTP 8080 + iperf3 5201.
# This campaign changes the normal-traffic pattern to test background shift.
ssh(VICTIM, "nohup python3 -m http.server 8080 --bind 0.0.0.0 --directory /var/www/html >/tmp/http8080.log 2>&1 & echo $! > /tmp/http8080.pid; nohup iperf3 -s -p 5201 >/tmp/iperf3s.log 2>&1 & echo $! > /tmp/iperf3s.pid; sleep 1; ss -ltn | grep -E ':8080|:5201' || true", timeout=20)
ssh(NORMAL, "pkill -x curl 2>/dev/null || true; "
             "if [ -f /tmp/normal_lab4.pid ]; then kill $(cat /tmp/normal_lab4.pid) 2>/dev/null || true; fi; "
             "nohup bash /tmp/normal11_loop.sh >/tmp/normal_lab4.log 2>&1 & echo $! > /tmp/normal_lab4.pid; sleep 1; cat /tmp/normal_lab4.pid", timeout=20)
# 2) align t0 to the next minute boundary; start rotating capture just before it
now = time.time(); t0 = (int(now // 60) + 1) * 60
(OUT / "live_campaign4_schedule.json").write_text(json.dumps({"t0": t0, "t0_iso": datetime.datetime.fromtimestamp(t0).isoformat(), "windows": 6, "warmup": 1, "segments": [
    {"start": t0+a, "end": t0+b, "label": label, "kind": kind} for a,b,label,kind in [(0,60,"Normal",None),(60,120,"Normal",None),(120,180,"Scan","scan"),(180,240,"BruteForce","bruteforce"),(240,300,"DoS/DDoS","dos"),(300,360,"Normal",None)]
]}, indent=1), encoding="utf-8")
ssh(VICTIM, "sudo -n pkill -INT -x tcpdump 2>/dev/null || true; sudo -n rm -rf /tmp/live_cap; sudo -n mkdir -p /tmp/live_cap; sudo -n chmod 777 /tmp/live_cap; echo capture_dir_ready", timeout=20)

def capture_loop():
    # per-window tcpdump: no -G rotation drift; w0..w5 each exactly ~59s
    for i in range(6):
        wait_until(t0 + i * 60 + 0.05)
        ssh(VICTIM, "sudo -n timeout 59 tcpdump -i enp0s1 -w /tmp/live_cap/w%d.pcap '%s' >/tmp/live_w%d.log 2>&1" % (i, CAP_FILTER, i), timeout=75)

threading.Thread(target=capture_loop, daemon=True).start()
wait_until(t0)
segments = [
    (0, 60, "Normal", None),
    (60, 120, "Normal", None),
    (120, 180, "Scan", "scan"),
    (180, 240, "BruteForce", "bruteforce"),
    (240, 300, "DoS/DDoS", "dos"),
    (300, 360, "Normal", None),
]
print("t0", datetime.datetime.fromtimestamp(t0).isoformat(), flush=True)

def attack_scan():
    return ssh(ATTACKER, "sudo -n nmap -sT -Pn -n -p 1-1024 --max-retries 1 --scan-delay 8ms --host-timeout 55s 192.168.64.9 2>&1 | tail -8", timeout=90)
def attack_brute():
    return ssh(ATTACKER, "printf 'wrongpass%d\\n' $(seq 1 50) > /tmp/pwlist_lab.txt; timeout -k 5 40 sudo -n hydra -l demo -P /tmp/pwlist_lab.txt -t 8 -I -q ssh://192.168.64.9 2>&1 | tail -4", timeout=70)
def attack_dos():
    return ssh(ATTACKER, "timeout 45 sudo -n /usr/sbin/hping3 -S -p 80 -i u5000 -c 3000 192.168.64.9 2>&1 | tail -3", timeout=70)

for a,b,label,kind in segments:
    wait_until(t0 + a)
    if kind:
        print("START", label, datetime.datetime.fromtimestamp(time.time()).isoformat(), flush=True)
        if kind == "scan": r = attack_scan()
        elif kind == "bruteforce": r = attack_brute()
        elif kind == "dos": r = attack_dos()
        print("END", label, datetime.datetime.fromtimestamp(time.time()).isoformat(), "rc", r.returncode, flush=True)

# 3) stop capture + normal loop; copy pcap and schedule
wait_until(t0 + 360)
ssh(VICTIM, "sudo -n pkill -INT -x tcpdump 2>/dev/null || true; sleep 1; sudo -n ls -lh /tmp/live_cap | tail -8; sudo -n tail -3 /tmp/live_tcpdump.log", timeout=30)
ssh(NORMAL, "if [ -f /tmp/normal_lab4.pid ]; then kill $(cat /tmp/normal_lab4.pid) 2>/dev/null || true; fi; pkill -x curl 2>/dev/null || true; echo stopped_normal", timeout=20)
print("DONE live capture in /tmp/live_cap", flush=True)
