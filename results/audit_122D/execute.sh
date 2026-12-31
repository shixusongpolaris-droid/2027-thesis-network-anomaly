#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
a=results/audit_122D
runner=(.venv/bin/python -u -m scripts.p2.g3_122d)
"${runner[@]}" freeze > "$a/freeze.log" 2>&1
for phase in pilot rest; do
  "${runner[@]}" A "$phase" > "$a/A_$phase.log" 2>&1 &
  first=$!
  "${runner[@]}" B "$phase" > "$a/B_$phase.log" 2>&1 &
  second=$!
  rc=0
  wait "$first" || rc=1
  wait "$second" || rc=1
  if [ "$rc" != 0 ]; then echo "$phase failed"; exit 1; fi
  echo "$phase verified"
done
