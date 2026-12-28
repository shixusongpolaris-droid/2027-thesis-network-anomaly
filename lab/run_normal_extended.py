# -*- coding: utf-8 -*-
"""Collect longer pure-normal baseline on an existing victim/normal VM pair."""
import argparse, json, subprocess, time, datetime, pathlib
REPO=pathlib.Path(__file__).resolve().parents[1]; OUT=REPO/'datasets'/'experiments'/'vm_lab'
SSH=['ssh','-o','StrictHostKeyChecking=no','-o','UserKnownHostsFile=/dev/null','-o','ConnectTimeout=10']
CAP_FILTER="ip and not (host 192.168.64.1 and port 22) and not port 5353"
def sh(ip,cmd,timeout=120): return subprocess.run(SSH+['debian@'+ip,cmd],capture_output=True,text=True,timeout=timeout)
ap=argparse.ArgumentParser(); ap.add_argument('--victim',required=True); ap.add_argument('--normal',required=True); ap.add_argument('--loop',required=True); ap.add_argument('--tag',required=True); ap.add_argument('--minutes',type=int,default=30); ap.add_argument('--http8080',action='store_true'); ap.add_argument('--iperf3',action='store_true'); args=ap.parse_args()
V,N=args.victim,args.normal; tag=args.tag; dur=args.minutes*60
# ensure HTTP 8080 / iperf services if needed
if args.http8080 or args.iperf3:
 cmds=[]
 if args.http8080: cmds.append('nohup python3 -m http.server 8080 --bind 0.0.0.0 --directory /var/www/html >/tmp/http8080.log 2>&1 & echo $! >/tmp/http8080.pid')
 if args.iperf3: cmds.append('nohup iperf3 -s -p 5201 >/tmp/iperf3s.log 2>&1 & echo $! >/tmp/iperf3s.pid')
 sh(V,'; '.join(cmds)+'; sleep 1; ss -ltn | grep -E ":80 |:8080 |:5201 "',timeout=20)
# start normal loop
sh(N,'if [ -f /tmp/normal_ext.pid ]; then kill $(cat /tmp/normal_ext.pid) 2>/dev/null || true; fi; pkill -x curl 2>/dev/null || true; pkill -f "normal.*_loop.sh" 2>/dev/null || true; nohup bash /tmp/'+args.loop+' >/tmp/normal_ext.log 2>&1 & echo $! >/tmp/normal_ext.pid; sleep 1; cat /tmp/normal_ext.pid',timeout=20)
# capture
sh(V,'sudo -n pkill -INT -x tcpdump 2>/dev/null || true; sudo -n rm -f /tmp/'+tag+'.pcap; sudo -n nohup tcpdump -i enp0s1 -w /tmp/'+tag+'.pcap \''+CAP_FILTER+'\' >/tmp/'+tag+'_tcpdump.log 2>&1 & sleep 1; sudo -n pgrep -a tcpdump',timeout=20)
t0=time.time(); print('t0',datetime.datetime.fromtimestamp(t0).isoformat(),flush=True)
time.sleep(dur)
r=sh(V,'sudo -n pkill -INT -x tcpdump 2>/dev/null || true; sleep 2; sudo -n ls -lh /tmp/'+tag+'.pcap; sudo -n tail -2 /tmp/'+tag+'_tcpdump.log',timeout=30); print(r.stdout[-500:],flush=True)
r=sh(N,'if [ -f /tmp/normal_ext.pid ]; then kill $(cat /tmp/normal_ext.pid) 2>/dev/null || true; fi; pkill -x curl 2>/dev/null || true; echo stopped_normal',timeout=20)
subprocess.run(['scp','-q','-o','StrictHostKeyChecking=no','-o','UserKnownHostsFile=/dev/null','debian@'+V+':/tmp/'+tag+'.pcap',str(OUT/(tag+'.pcap'))])
(OUT/(tag+'_schedule.json')).write_text(json.dumps({'t0':t0,'t0_iso':datetime.datetime.fromtimestamp(t0).isoformat(),'segments':[]},indent=1),encoding='utf-8')
print('DONE',OUT/(tag+'.pcap'),flush=True)
