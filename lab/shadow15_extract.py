"""Read two completed local captures and emit only closed 15-second bins."""
import csv
import json
import os
import sys
from scapy.all import PcapReader, IP, TCP, UDP
from cicflowmeter.flow_session import generate_session_class


def extract(previous, current, dest):
    session = generate_session_class("flow", os.devnull, None)()
    first = last = slot = None
    with open(dest, "w") as out:
        session.csv_writer = csv.writer(out)
        for path in (previous, current):
            with PcapReader(path) as packets:
                for packet in packets:
                    ts = int(packet.time)
                    if first is None:
                        first = ts
                    if slot is not None and ts//15 < slot:
                        raise ValueError("out of order PCAP")
                    if slot != ts//15:
                        if slot is not None:
                            session.garbage_collect(None)
                        slot = ts//15
                    last = ts
                    if IP in packet and (TCP in packet or UDP in packet):
                        session.on_packet_received(packet)
            if path == previous:
                boundary = last
            else:
                assert last > boundary
    # Drop the incomplete leading and trailing bins. Next pair recovers the tail.
    print(json.dumps([max(first//15+1,boundary//15)*15, last//15*15]))


if __name__ == "__main__":
    extract(*sys.argv[1:])
