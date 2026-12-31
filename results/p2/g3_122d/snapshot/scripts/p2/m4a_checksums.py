#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone valid SHA-256 checksum manifest for an M4-A run directory.

Writes valid 64-hex lines for every regular file under run_dir except
checksums.txt itself; optional info JSON is written before hashing and covered.
No existing run artifacts are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--write-info", action="store_true")
    args = ap.parse_args(argv)
    run = Path(args.run_dir).resolve()
    if not run.exists():
        print(f"run dir not found: {run}", file=sys.stderr)
        return 2
    info = run / "checksums_info.json"
    if args.write_info:
        files = [p for p in sorted(run.rglob("*")) if p.is_file() and p.name not in ("checksums.txt", "checksums_info.json")]
        info.write_text(json.dumps({
            "run_id": run.name, "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "helper_script": "scripts/p2/m4a_checksums.py", "helper_sha256": sha(Path(__file__).resolve()),
            "coverage": "every regular file under run_dir except checksums.txt itself, including checksums_info.json",
            "files_to_hash_before_info": len(files), "expected_final_hashed_files": len(files) + 1,
            "note": "post-run checksum manifest; no predictions/logs/checkpoints/results/configs modified",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = [p for p in sorted(run.rglob("*")) if p.is_file() and p.name != "checksums.txt"]
    lines = []
    for p in files:
        lines.append(f"{sha(p)}  {p.relative_to(run).as_posix()}")
    tmp = run / "checksums.txt.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(run / "checksums.txt")
    print(f"wrote {run / 'checksums.txt'} ({len(lines)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
