#!/usr/bin/env bash
# Reproduce strict v2 run m2_strict_v2_20261230_1337 from the repository root.
# Usage: bash results/p2/m2_strict_v2_<run_id>/reproduce.sh [new_run_id]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
OUT="results/p2/m2_strict_v2_${NEW_ID}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_strict_v2 -v
.venv/bin/python -B scripts/p2/build_strict_v2.py --run-id "$NEW_ID" --config configs/p2/features_strict_v2.yaml
echo "new run: $OUT"
