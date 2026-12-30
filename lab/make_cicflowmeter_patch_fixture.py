#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the fixed, synthetic, authorized TCP sample for cicflowmeter patch tests.

Run with the lab extraction environment:
    .venv-lab/bin/python -B lab/make_cicflowmeter_patch_fixture.py \
        --out-dir lab/fixtures/cicflowmeter_patch

The packet sequence is hand-crafted (no real/sensitive traffic):
  client 192.168.64.17:40123 -> server 192.168.64.18:80
  1. client SYN
  2. server SYN-ACK
  3. client ACK
  4. client PSH-ACK + HTTP-like payload
  5. server ACK
  6. client FIN-ACK
  7. server FIN-ACK

Expected per-direction TCP flags under the patched cicflowmeter 0.1.6:
  forward (client): SYN, ACK, PSH, FIN present; URG/RST/ECE/CWR absent
  backward (server): SYN, ACK, FIN present; PSH/URG/RST/ECE/CWR absent
The unpatched upstream implementation reads IP header flags (DF) and reports
FIN=1, SYN=0, ACK=0, PSH=0 for every direction, so this sample catches the bug.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from scapy.all import Ether, IP, Raw, TCP, wrpcap

CLIENT, SERVER = "192.168.64.17", "192.168.64.18"
CLIENT_PORT, SERVER_PORT = 40123, 80
CLIENT_MAC, SERVER_MAC = "02:00:00:00:00:01", "02:00:00:00:00:02"
T0 = 1700000000.0  # fixed epoch: 2023-11-15 06:13:20 Asia/Shanghai
PAYLOAD = b"GET / HTTP/1.0\r\nHost: example.invalid\r\n\r\n"


def build_packets():
    pkts = []

    def add(src, dst, sport, dport, flags, seq, ack, payload=b"", dt=0.0):
        eth_src, eth_dst = (CLIENT_MAC, SERVER_MAC) if src == CLIENT else (SERVER_MAC, CLIENT_MAC)
        p = (
            Ether(src=eth_src, dst=eth_dst)
            / IP(src=src, dst=dst)
            / TCP(sport=sport, dport=dport, flags=flags, seq=seq, ack=ack)
        )
        if payload:
            p = p / Raw(load=payload)
        p.time = T0 + dt
        pkts.append(p)

    cseq, sseq = 1000, 5000
    add(CLIENT, SERVER, CLIENT_PORT, SERVER_PORT, "S", cseq, 0, dt=0.0)
    add(SERVER, CLIENT, SERVER_PORT, CLIENT_PORT, "SA", sseq, cseq + 1, dt=0.1)
    add(CLIENT, SERVER, CLIENT_PORT, SERVER_PORT, "A", cseq + 1, sseq + 1, dt=0.2)
    add(CLIENT, SERVER, CLIENT_PORT, SERVER_PORT, "PA", cseq + 1, sseq + 1, PAYLOAD, dt=0.3)
    add(SERVER, CLIENT, SERVER_PORT, CLIENT_PORT, "A", sseq + 1, cseq + 1 + len(PAYLOAD), dt=0.4)
    add(CLIENT, SERVER, CLIENT_PORT, SERVER_PORT, "FA", cseq + 1 + len(PAYLOAD), sseq + 1, dt=0.5)
    add(SERVER, CLIENT, SERVER_PORT, CLIENT_PORT, "FA", sseq + 1, cseq + 2 + len(PAYLOAD), dt=0.6)
    return pkts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="lab/fixtures/cicflowmeter_patch")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pcap = out_dir / "sample.pcap"
    pkts = build_packets()
    wrpcap(str(pcap), pkts)
    print(f"wrote {pcap} packets={len(pkts)} bytes={pcap.stat().st_size} sha256={hashlib.sha256(pcap.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
