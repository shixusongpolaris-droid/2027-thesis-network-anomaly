#!/usr/bin/env bash
# Reproduce M2 run m2_history_20261230_1023 from the repository root.
# Usage: bash results/p2/m2_history_<new_run_id>/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
OUT="results/p2/m2_history_${NEW_ID}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B scripts/p2/build_stream.py --run-id "$NEW_ID" --config configs/p2/features.yaml
.venv/bin/python -B -m unittest tests.p2.test_asof tests.p2.test_split tests.p2.test_graph tests.p2.test_replay -v
echo "new run: $OUT"
