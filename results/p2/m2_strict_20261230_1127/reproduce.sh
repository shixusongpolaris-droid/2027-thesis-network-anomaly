#!/usr/bin/env bash
# Reproduce strict run m2_strict_20261230_1127 from the repository root.
# Usage: bash results/p2/m2_strict_<run_id>/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
OUT="results/p2/m2_strict_${NEW_ID}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v
.venv/bin/python -B scripts/p2/build_strict.py --run-id "$NEW_ID" --config configs/p2/features_strict.yaml
echo "new run: $OUT"
