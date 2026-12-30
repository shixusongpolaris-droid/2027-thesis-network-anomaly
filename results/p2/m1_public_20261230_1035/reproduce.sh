#!/usr/bin/env bash
# Reproduce the P2 M1 public CICIDS2017 data audit into a NEW run directory.
# This script never overwrites an existing results/p2/m1_public_* directory.
set -euo pipefail
cd "$(dirname "$0")/../../.."
RUN_ID="${1:-repro_$(date +%Y%m%d_%H%M%S)}"
export PYTHONDONTWRITEBYTECODE=1
export DYLD_LIBRARY_PATH="$(pwd)/.tools/libomp/23.1.8/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
ARGS=()
if [[ "${SKIP_WEIGHT_REPLAY:-0}" == "1" ]]; then ARGS+=(--skip-weight-replay); fi
echo "Running audit into results/p2/m1_public_${RUN_ID}"
.venv/bin/python -B scripts/p2/audit_data.py --run-id "${RUN_ID}" "${ARGS[@]}"

# Exact command used for the reported run (20261230_1035):
# /Users/polaris/项目/2027-thesis-network-anomaly/.venv/bin/python -B scripts/p2/audit_data.py --run-id 20261230_1035
