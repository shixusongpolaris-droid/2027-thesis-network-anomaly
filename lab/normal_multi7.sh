#!/bin/bash
i=0
while true; do
  curl -s -m 2 -o /dev/null "http://192.168.64.15/?p=$((i % 4))" &
  curl -s -m 2 -o /dev/null "http://192.168.64.15:8080/static$((i % 3)).html" &
  wait
  if [ $((i % 6)) -eq 0 ]; then iperf3 -c 192.168.64.15 -p 5201 -b 1.5M -t 1 -P 1 >/dev/null 2>&1; fi
  if [ $((i % 5)) -eq 0 ]; then ssh -i /home/debian/.ssh/id_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=3 debian@192.168.64.15 true >/dev/null 2>&1; fi
  i=$((i+1)); sleep 0.25
done
