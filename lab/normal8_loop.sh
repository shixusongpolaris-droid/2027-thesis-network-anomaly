#!/bin/bash
i=0
while true; do
  curl -s -m 2 -o /dev/null "http://192.168.64.2/?p=$((i % 4))" &
  curl -s -m 2 -o /dev/null "http://192.168.64.2:8080/static$((i % 3)).html" &
  wait
  i=$((i+1)); sleep 0.4
done
