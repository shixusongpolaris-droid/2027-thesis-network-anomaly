"""Offline only. Split packets before building flows, never reuse a longer flow."""
import csv
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scapy.all import PcapReader, IP, TCP, UDP
from cicflowmeter.flow_session import generate_session_class

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "datasets/experiments/vm_lab"
CACHE = LAB / "short_window_v1"
CAPTURES = [f"new_machine{i}_{kind}" for i in range(4, 9)
            for kind in ("attack", "normal_ext" if i == 8 else "normal")]


def suffix(offset):
    return f"_phase{offset}" if offset else ""


def extract(task):
    name, offset = task
    outputs = {}
    sessions = {}
    with PcapReader(str(LAB / (name + ".pcap"))) as reader:
        for packet in reader:
            if IP not in packet or (TCP not in packet and UDP not in packet):
                continue
            for width in (15, 30, 60):
                slot = (int(packet.time) - offset) // width
                if width not in outputs:
                    path = CACHE / f"{name}_{width}{suffix(offset)}.csv.tmp"
                    session = generate_session_class("flow", os.devnull, None)()
                    # Keep an explicit handle for deterministic flushing.
                    handle = path.open("w")
                    session.csv_writer = csv.writer(handle)
                    outputs[width] = handle
                    sessions[width] = (slot, session)
                last, session = sessions[width]
                if slot < last:
                    raise ValueError((name, width, last, slot))
                if slot != last:
                    session.garbage_collect(None)
                    sessions[width] = (slot, session)
                session.on_packet_received(packet)
    for width, handle in outputs.items():
        sessions[width][1].garbage_collect(None)
        handle.close()
        path = Path(handle.name)
        path.replace(path.with_suffix(""))
    return name, offset


if __name__ == "__main__":
    os.environ["TZ"] = "Asia/Shanghai"
    time.tzset()
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for done in pool.map(extract, [(n, offset) for n in CAPTURES
                for offset in ((0, 7) if n.startswith("new_machine8_") else (0,))
                if not all((CACHE / f"{n}_{w}{suffix(offset)}.csv").exists() for w in (15,30,60))]):
            print(done, flush=True)
