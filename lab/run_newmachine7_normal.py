# -*- coding: utf-8 -*-
"""Collect 10 minutes of normal-only traffic on new lab-victim2 (.5) from new lab-normal2 (.6)."""
import json, subprocess, time, datetime, pathlib
REPO=pathlib.Path(__file__).resolve().parents[1]; OUT=REPO/'datasets'/'experiments'/'vm_lab'
VICTIM, NORMAL='192.168.64.15','192.168.64.16'
SSH=['ssh','-o','StrictHostKeyChecking=no','-o','UserKnownHostsFile=/dev/null','-o','ConnectTimeout=10']
CAP_FILTER="ip and not (host 192.168.64.1 and port 22) and not port 5353"
def ssh(ip,cmd,timeout=120):
 r=subprocess.run(SSH+['debian@'+ip,cmd],capture_output=True,text=True,timeout=timeout); return r
def run(cmd,timeout=120):
 return subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
# ensure services
ssh(VICTIM,'nohup python3 -m http.server 8080 --bind 0.0.0.0 --directory /var/www/html >/tmp/http8080.log 2>&1 & echo $! >/tmp/http8080.pid; nohup iperf3 -s -p 5201 >/tmp/iperf3s.log 2>&1 & echo $! >/tmp/iperf3s.pid; sleep 1; ss -ltn | grep -E ":80 |:8080 |:5201 "',timeout=20)
# normal loop
r=ssh(NORMAL,'if [ -f /tmp/normal_lab9.pid ]; then kill $(cat /tmp/normal_lab9.pid) 2>/dev/null || true; fi; pkill -x curl 2>/dev/null || true; nohup bash /tmp/normal14_loop.sh >/tmp/normal_lab9.log 2>&1 & echo $! > /tmp/normal_lab9.pid; sleep 1; cat /tmp/normal_lab9.pid',timeout=20); print('normal loop',r.stdout.strip(),flush=True)
# capture
ssh(VICTIM,'sudo -n pkill -INT -x tcpdump 2>/dev/null || true; sudo -n rm -f /tmp/new_machine7_normal.pcap; sudo -n nohup tcpdump -i enp0s1 -w /tmp/new_machine7_normal.pcap \''+CAP_FILTER+'\' >/tmp/new_machine7_normal_tcpdump.log 2>&1 & sleep 1; sudo -n pgrep -a tcpdump',timeout=20)
t0=time.time(); print('t0',datetime.datetime.fromtimestamp(t0).isoformat(),flush=True)
time.sleep(600)
# stop capture
r=ssh(VICTIM,'sudo -n pkill -INT -x tcpdump 2>/dev/null || true; sleep 2; sudo -n ls -lh /tmp/new_machine7_normal.pcap; sudo -n tail -2 /tmp/new_machine7_normal_tcpdump.log',timeout=30); print(r.stdout[-500:],flush=True)
r=ssh(NORMAL,'if [ -f /tmp/normal_lab9.pid ]; then kill $(cat /tmp/normal_lab9.pid) 2>/dev/null || true; fi; pkill -x curl 2>/dev/null || true; echo stopped_normal',timeout=20)
run(['scp','-q','-o','StrictHostKeyChecking=no','-o','UserKnownHostsFile=/dev/null','debian@'+VICTIM+':/tmp/new_machine7_normal.pcap',str(OUT/'new_machine7_normal.pcap')])
(OUT/'new_machine7_normal_schedule.json').write_text(json.dumps({'t0':t0,'t0_iso':datetime.datetime.fromtimestamp(t0).isoformat(),'segments':[]},indent=1),encoding='utf-8')
print('DONE',OUT/'new_machine7_normal.pcap',flush=True)
