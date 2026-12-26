#!/bin/bash
i=0
while true; do
  curl -s -m 2 -o /dev/null "http://192.168.64.5/?p=$((i % 4))" &
  curl -s -m 2 -o /dev/null "http://192.168.64.5:8080/static$((i % 3)).html" &
  wait
  if [ $((i % 5)) -eq 0 ]; then iperf3 -c 192.168.64.5 -p 5201 -b 1M -t 1 -P 1 >/dev/null 2>&1; fi
  i=$((i+1)); sleep 0.4
done
