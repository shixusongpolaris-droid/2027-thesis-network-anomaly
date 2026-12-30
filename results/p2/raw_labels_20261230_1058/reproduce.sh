#!/usr/bin/env bash
# Reproduce raw_labels_20261230_1058 from the repository root.
# Usage: bash results/p2/raw_labels_<new_run_id>/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
OUT="results/p2/raw_labels_${NEW_ID}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B scripts/p2/raw_observations.py --run-id "$NEW_ID" --run-tests
echo "new run: $OUT"
