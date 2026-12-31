#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Write commands.json and checksums.txt for the 119 §6 / 120B temporal deliverables.

Only this task's exclusive scope is touched:
  results/p2/m4b_nograph_120b_20261231_1045/temporal/
  results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv
  tests/p2/test_m4b_nograph_temporal.py
  tests/p2/test_m4b_nograph_temporal_120b.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

TEMPORAL_DIR = Path(__file__).resolve().parent
RUN_DIR = TEMPORAL_DIR.parent
ROOT = TEMPORAL_DIR.parents[3]
INDEX_CSV = RUN_DIR / "temporal_index.csv"
TEST_FILE = ROOT / "tests/p2/test_m4b_nograph_temporal.py"
TEST_120B_FILE = ROOT / "tests/p2/test_m4b_nograph_temporal_120b.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_exit(name: str):
    p = TEMPORAL_DIR / name
    if not p.exists():
        return None
    try:
        return int(p.read_text().strip())
    except Exception:
        return None


def main() -> int:
    rel = lambda p: str(p.relative_to(ROOT))
    commands: List[Dict[str, Any]] = [
        {
            "step": "build_full_grid_temporal_index",
            "command": ".venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/build_temporal_index.py",
            "stdout": "results/p2/m4b_nograph_120b_20261231_1045/temporal/index_stdout.txt",
            "exit_code_file": "results/p2/m4b_nograph_120b_20261231_1045/temporal/index_exit_code.txt",
            "exit_code": read_exit("index_exit_code.txt"),
        },
        {
            "step": "replay_last_seen_full_vs_truncated_and_cold_start",
            "command": ".venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_last_seen.py",
            "stdout": "results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_stdout.txt",
            "exit_code_file": "results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_exit_code.txt",
            "exit_code": read_exit("replay_exit_code.txt"),
        },
        {
            "step": "synthetic_state_semantics_tests",
            "command": ".venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v",
            "stdout": "results/p2/m4b_nograph_120b_20261231_1045/temporal/test_output.txt",
            "exit_code_file": "results/p2/m4b_nograph_120b_20261231_1045/temporal/test_exit_code.txt",
            "exit_code": read_exit("test_exit_code.txt"),
        },
        {
            "step": "revision_120b_regression_tests",
            "command": ".venv/bin/python -B tests/p2/test_m4b_nograph_temporal_120b.py -v",
            "stdout": "results/p2/m4b_nograph_120b_20261231_1045/temporal/test_120b_output.txt",
            "exit_code_file": "results/p2/m4b_nograph_120b_20261231_1045/temporal/test_120b_exit_code.txt",
            "exit_code": read_exit("test_120b_exit_code.txt"),
        },
        {
            "step": "verify_revision_120b_original_vs_rev",
            "command": ".venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/verify_revision_120b.py",
            "stdout": "results/p2/m4b_nograph_120b_20261231_1045/temporal/verification_stdout.txt",
            "exit_code_file": "results/p2/m4b_nograph_120b_20261231_1045/temporal/verification_exit_code.txt",
            "exit_code": read_exit("verification_exit_code.txt"),
        },
        {
            "step": "consolidate_checks_and_summary",
            "command": ".venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/build_summary.py",
            "stdout": "results/p2/m4b_nograph_120b_20261231_1045/temporal/summary_stdout.txt",
            "exit_code_file": "results/p2/m4b_nograph_120b_20261231_1045/temporal/summary_exit_code.txt",
            "exit_code": read_exit("summary_exit_code.txt"),
        },
        {
            "step": "write_commands_and_checksums",
            "command": ".venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/finalize_manifest.py",
            "stdout": None,
            "exit_code_file": None,
            "exit_code": 0,
            "note": "manifest writer; this run exited 0 after writing commands.json and checksums.txt",
        },
    ]
    manifest = {
        "task": "119 §6 + 120B §二.1 temporal deliverables (G1_no_graph run; corrected context counts)",
        "run_id": RUN_DIR.name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project_root": str(ROOT),
        "python": ".venv/bin/python",
        "baseline_commit": __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "commands": commands,
        "checksums": "results/p2/m4b_nograph_120b_20261231_1045/temporal/checksums.txt",
        "scope": [
            "results/p2/m4b_nograph_120b_20261231_1045/temporal/",
            "results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv",
            "tests/p2/test_m4b_nograph_temporal.py",
            "tests/p2/test_m4b_nograph_temporal_120b.py",
        ],
        "revision_120b": {
            "fix": "non-target graph-context counts are 0; non_target_first/non_target_recurrent added; target context counts unchanged; negatives never clipped",
            "evidence": [
                "results/p2/m4b_nograph_120b_20261231_1045/temporal/negative_counts_before_after.json",
                "results/p2/m4b_nograph_120b_20261231_1045/temporal/changed_rows.csv",
                "results/p2/m4b_nograph_120b_20261231_1045/temporal/target_unchanged.csv",
                "results/p2/m4b_nograph_120b_20261231_1045/temporal/original_vs_rev_checks.json",
                "results/p2/m4b_nograph_120b_20261231_1045/temporal/real_data_verification.json",
                "results/p2/m4b_nograph_120b_20261231_1045/temporal/revision_verification.json",
            ],
        },
        "not_trained": "No GRU/G1/GAT model was trained; no temporal performance metric exists.",
    }
    with open(TEMPORAL_DIR / "commands.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # checksum every file in this task's scope except checksums.txt itself
    paths: List[Path] = []
    if INDEX_CSV.exists():
        paths.append(INDEX_CSV)
    for p in sorted(TEMPORAL_DIR.iterdir()):
        if p.is_file() and p.name != "checksums.txt":
            paths.append(p)
    if TEST_FILE.exists():
        paths.append(TEST_FILE)
    if TEST_120B_FILE.exists():
        paths.append(TEST_120B_FILE)
    lines = []
    for p in sorted(set(paths), key=lambda x: str(x.relative_to(ROOT))):
        lines.append(f"{sha256_file(p)}  {p.relative_to(ROOT)}")
    (TEMPORAL_DIR / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote commands.json and checksums.txt with {len(lines)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
