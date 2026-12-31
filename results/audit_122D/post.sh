#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
a=results/audit_122D
g=results/p2/g3_122d
py=.venv/bin/python
for seed in 42 2027 3407; do
  "$py" -u -m scripts.p2.g3_diagnostics "$seed" > "$a/diag_$seed.log" 2>&1
done
"$py" -u -m scripts.p2.g3_report > "$a/report.log" 2>&1
"$py" -u "$a/verify.py" > "$a/verify.log" 2>&1
