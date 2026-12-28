#!/bin/bash
i=0
while true; do
  wget -q -O /dev/null "http://192.168.64.13/?p=$((i % 4))" &
  wget -q -O /dev/null "http://192.168.64.13:8080/static$((i % 3)).html" &
  wait
  if [ $((i % 3)) -eq 0 ]; then iperf3 -c 192.168.64.13 -p 5201 -b 1M -t 1 -P 1 >/dev/null 2>&1; fi
  i=$((i+1)); sleep 0.7
done
