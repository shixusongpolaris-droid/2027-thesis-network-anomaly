#!/usr/bin/env bash
# Materialize strict v2 fold cache (m3_2fold) under a new run id.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
OUT="results/p2/m2_strict_v2_foldcache_${NEW_ID}"
if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi
.venv/bin/python -B scripts/p2/strict_v2_fold_cache.py --run-id "$NEW_ID"
echo "new fold cache: $OUT"
