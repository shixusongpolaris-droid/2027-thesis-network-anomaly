#!/usr/bin/env bash
# Reproduce P2 time precision v2 run from the repository root.
# Usage: bash results/p2/time_precision_v2_20261230_1308/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
OUT="results/p2/time_precision_v2_${NEW_ID}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B scripts/p2/time_precision_v2.py --run-id "$NEW_ID" --config configs/p2/time_precision_v2.yaml
echo "new run: $OUT"
