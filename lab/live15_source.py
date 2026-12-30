"""Stream local lab telemetry to the detector; no persistent packet files."""
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from scapy.all import PcapReader, IP, TCP, UDP
from cicflowmeter.flow_session import generate_session_class

# Restrict observation to the two configured lab peers.
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
       "-oConnectTimeout=6", "-oServerAliveInterval=5", "-oServerAliveCountMax=2",
       "debian@192.168.64.17",
       "exec sudo -n tcpdump -p -i enp0s1 -U -w - 'ip and host 192.168.64.17 "
       "and (host 192.168.64.18 or host 192.168.64.3) and (tcp or udp)'"]
GRACE = 1.25


class Writer:
    def __init__(self):
        self.cols = None
        self.rows = []

    def writerow(self, row):
        if self.cols is None:
            self.cols = list(row)
        else:
            self.rows.append(dict(zip(self.cols, map(str, row))))


def session():
    instance = generate_session_class("flow", os.devnull, None)()
    instance.csv_writer = Writer()
    return instance


def read(proc, messages, counters):
    try:
        with PcapReader(proc.stdout) as stream:
            messages.put("ready")
            for packet in stream:
                if IP in packet and (TCP in packet or UDP in packet):
                    try:
                        messages.put_nowait(packet)
                    except queue.Full:
                        counters["dropped"] = counters.get("dropped", 0) + 1
    finally:
        messages.put(None)


def main():
    messages = queue.Queue(8192)
    counters = {"dropped": 0}
    proc = subprocess.Popen(SSH,stdout=subprocess.PIPE,stdin=subprocess.DEVNULL)
    threading.Thread(target=read,args=(proc,messages,counters),daemon=True).start()
    try:
        if messages.get(timeout=15) != "ready":
            raise RuntimeError("capture unavailable")
        starts = {w:(int(time.time())//w+1)*w for w in (15,60)}
        bins = {}
        late = {15:0,60:0}
        while proc.poll() is None:
            for w in starts:
                t = starts[w]
                if time.time() < t+w+GRACE:
                    continue
                flow, count = bins.pop((w,t),(None,0))
                if flow:
                    flow.garbage_collect(None)
                payload = dict(start=t,width=w,packets=count,late=late[w],
                               flows=flow.csv_writer.rows if flow else [],
                               dropped_total=counters.get("dropped", 0),
                               source_queue=messages.qsize(), source_pid=os.getpid(),
                               source_mono=round(time.monotonic(), 3),
                               source_epoch=round(time.time(), 3))
                print(json.dumps(payload),file=sys.__stdout__,flush=True)
                starts[w] += w
                late[w] = 0
            try:
                packet = messages.get(timeout=.1)
            except queue.Empty:
                continue
            if packet is None:
                break
            ts = int(packet.time)
            if ts > time.time()+3:
                raise ValueError("guest clock ahead")
            for w in starts:
                slot = ts//w*w
                if slot < starts[w]:
                    if time.time() >= starts[w]+GRACE:
                        late[w] += 1
                    continue
                key = (w,slot)
                if key not in bins:
                    bins[key] = session(),0
                flow,n = bins[key]
                flow.on_packet_received(packet)
                bins[key] = flow,n+1
        raise RuntimeError("capture closed")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        main()
