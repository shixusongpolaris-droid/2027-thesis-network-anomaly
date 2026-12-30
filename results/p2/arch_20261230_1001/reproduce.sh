#!/usr/bin/env bash
# Reproduce the P2 first-round G0/G1/G2 architecture checks into a NEW results dir.
#
# Usage (from anywhere):
#   results/p2/arch_20261230_1001/reproduce.sh results/p2/arch_<new_run_id>
#
# Refuses to overwrite an existing directory.  Copies the protocol/config
# snapshots and pre-registration, then runs the model unittests and the checks
# (including old-vs-new G0 on real activity graphs), and finally builds the
# manifest for the new run.  Heavy real-graph comparison is only run after the
# P1 10:10 short test / while no lab/live15_service.py process is running (the
# checks script enforces this unless --force-real is passed manually).
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 results/p2/arch_<new_run_id>" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${ROOT}"

NEW="$1"
if [ -e "${NEW}" ]; then
  echo "refusing to overwrite existing path: ${NEW}" >&2
  exit 1
fi

mkdir -p "${NEW}/snapshots"
cp "${SCRIPT_DIR}/snapshots/"* "${NEW}/snapshots/"
cp "${SCRIPT_DIR}/preregistration.json" "${NEW}/preregistration_source.json"
cp "${SCRIPT_DIR}/run_checks.py" "${NEW}/run_checks.py"
cp "${SCRIPT_DIR}/manifest.py" "${NEW}/manifest.py"
cp "${SCRIPT_DIR}/report.md" "${NEW}/report_source.md"
cp "${SCRIPT_DIR}/reproduce.sh" "${NEW}/reproduce.sh"
chmod +x "${NEW}/reproduce.sh"

echo "[reproduce] tests + checks -> ${NEW}"
.venv/bin/python -B "${NEW}/run_checks.py" --out "${NEW}" --real-graphs
echo "[reproduce] manifest -> ${NEW}"
.venv/bin/python -B "${NEW}/manifest.py" --run-dir "${NEW}" --source-run-dir "${SCRIPT_DIR}"
echo "[reproduce] done: ${NEW}"
echo "[reproduce] original run report: ${SCRIPT_DIR}/report.md"
