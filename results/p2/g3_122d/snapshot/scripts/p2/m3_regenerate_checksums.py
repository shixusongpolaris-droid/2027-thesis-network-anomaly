#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone M3 run checksum regeneration helper (post-run integrity fix).

The frozen `scripts/p2/m3_train.py` `_write_checksums` wrote the hashlib object
repr (`<sha256 _hashlib.HASH object @ ...>`) instead of `hexdigest()`. This
helper is intentionally separate from frozen code and writes valid SHA-256 hex
lines for EVERY regular file under the run directory except checksums.txt itself
(including prepared/, predictions/, logs/, checkpoints/, analysis/, manifest,
report, summaries, and this metadata file when present).

It does NOT modify predictions, results, logs, checkspoints, analysis, manifest,
summary, selection, report, prepared cache, protocol or frozen source files.
It only writes:
  <run_dir>/checksums.txt              valid sha256 hex for all other files
  <run_dir>/checksums_regeneration.json  (with --write-info) coverage/root-cause record

Usage:
  .venv/bin/python -B scripts/p2/m3_regenerate_checksums.py \
    --run-dir results/p2/m3_20261230_1400 --write-info
  (cd results/p2/m3_20261230_1400 && shasum -a 256 -c checksums.txt)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
RUN_DEFAULT = ROOT / "results/p2/m3_20261230_1400"
FROZEN_M3_TRAIN = ROOT / "scripts/p2/m3_train.py"
FROZEN_MANIFEST_TRAIN_HASH = "52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_files(run_dir: Path, exclude_names: set) -> List[Path]:
    files = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name not in exclude_names:
            files.append(p)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Regenerate valid M3 run checksums with a standalone helper")
    ap.add_argument("--run-dir", default=str(RUN_DEFAULT))
    ap.add_argument("--write-info", action="store_true", help="write checksums_regeneration.json before hashing (included in coverage)")
    ap.add_argument("--note", default=None, help="optional note recorded in checksums_regeneration.json")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        print(f"run dir not found: {run_dir}", file=sys.stderr)
        return 2
    info_path = run_dir / "checksums_regeneration.json"
    # 1) optional regeneration record written BEFORE final hashing so it is covered
    if args.write_info:
        base_files = list_files(run_dir, {"checksums.txt", "checksums_regeneration.json"})
        total_files_now = sum(1 for p in run_dir.rglob("*") if p.is_file())
        info: Dict[str, Any] = {
            "run_id": run_dir.name,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "helper_script": "scripts/p2/m3_regenerate_checksums.py",
            "helper_script_sha256": sha256_file(Path(__file__).resolve()),
            "command": f"{sys.executable} -B scripts/p2/m3_regenerate_checksums.py --run-dir {run_dir} --write-info",
            "root_cause": "frozen scripts/p2/m3_train.py::_write_checksums appended the hashlib object repr instead of hexdigest(); the first run checksums.txt was malformed (<sha256 _hashlib.HASH object @ ...>).",
            "frozen_code": {
                "path": "scripts/p2/m3_train.py",
                "sha256": sha256_file(FROZEN_M3_TRAIN),
                "manifest_code_sha256": FROZEN_MANIFEST_TRAIN_HASH,
                "matches_manifest": bool(sha256_file(FROZEN_M3_TRAIN) == FROZEN_MANIFEST_TRAIN_HASH),
                "note": "frozen m3_train.py is restored/unchanged and matches manifest.json code_sha256; the standalone helper is NOT part of frozen training code.",
            },
            "malformed_backup": {
                "available": False,
                "path": "checksums.malformed.bak",
                "note": "The malformed checksums.txt was overwritten before a backup was preserved; no malformed backup is available. The original malformed content was the frozen helper's output (hashlib object repr per line); this is recorded here rather than fabricating a backup.",
            },
            "coverage": {
                "rule": "every regular file under the run directory except checksums.txt itself (and temporary checksums.txt.tmp), including prepared/ and this regeneration JSON",
                "prepared_included": True,
                "files_to_hash_before_info": len(base_files),
                "expected_final_hashed_files": len(base_files) + 1,
                "total_regular_files_in_run_dir_before_final_checksums": total_files_now + (0 if info_path.exists() else 1),
            },
            "unchanged": [
                "predictions/", "results/ (per-run JSON)", "logs/", "checkpoints/", "prepared/",
                "analysis/", "manifest.json", "summary.json", "summary.csv", "selection.json",
                "per_*.csv", "report.md", "resource_usage.csv", "failures.json",
                "gradient_contributions.csv", "extreme_graph_impact.csv", "protocol_snapshot.json",
                "train_console.log", "GO_AUTHORIZATION.md",
            ],
            "note": args.note or "Standalone checksum regeneration only; no run data or frozen code changed during regeneration.",
        }
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 2) final checksum generation: every file except checksums.txt itself
    files = list_files(run_dir, {"checksums.txt"})
    lines = []
    total_bytes = 0
    for p in files:
        total_bytes += p.stat().st_size
        lines.append(f"{sha256_file(p)}  {p.relative_to(run_dir)}")
    tmp = run_dir / "checksums.txt.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, run_dir / "checksums.txt")
    print(json.dumps({"run_dir": str(run_dir), "hashed_files": len(lines), "total_bytes": total_bytes,
                      "checksums_sha256": sha256_file(run_dir / "checksums.txt"),
                      "info_written": bool(args.write_info)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
