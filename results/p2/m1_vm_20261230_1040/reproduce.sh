#!/usr/bin/env bash
# Re-run the P2 M1 VM audit into a NEW run directory (refuses overwrite).
# Original run: results/p2/m1_vm_20261230_1040/ ; guide sha256: a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9
# Heavy read-only audit: wait until the P1 short test is finished (after 10:10 Asia/Shanghai).
set -euo pipefail
cd "$(dirname "$0")/../../.."
RUN_ID="20261230_1040_recompute_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -B scripts/p2/audit_vm.py --run-id "$RUN_ID" "$@"
echo "wrote results/p2/m1_vm_$RUN_ID"
