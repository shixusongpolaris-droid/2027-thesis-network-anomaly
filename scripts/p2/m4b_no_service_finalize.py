#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Finalization / post-step recovery for task 121.

The training entry writes per-run predictions; the OOF merge must run before
the report.  The first post-step attempt failed at `report` because the merged
OOF tables were not built (all 6 runs + technical verification had already
passed; no training artifact was affected).  This script performs the missing
OOF merge, re-runs technical verification, report and independent review, then
records the recovery transparently in finalization_121.json and updates the
run manifest status.  Nothing here retrains or modifies weights/predictions.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m4b_no_service_common as nsc  # noqa: E402
from scripts.p2 import m4b_no_service_arch as ns  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(nsc.RUN_DIR))
    ap.add_argument("--log-dir", default=None)
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    cfg, protocol_sha = nsc.load_run_config(run_dir)
    run_id = str(cfg["output"]["run_id"])
    t0 = time.perf_counter()
    steps = []
    # 122A P1: recovery is a thin wrapper around the SAME shared post-process
    # entry used at training end (OOF merge+alignment -> verify -> report ->
    # review -> supplement).  No training/weight/log changes.
    steps = nsc.run_post_steps(run_dir, cfg, log_name="post_steps_recovery.log",
                               review_log_dir=Path(args.log_dir) if args.log_dir else None)
    log_path = run_dir / "post_steps_recovery.log"
    all_ok = bool(len(steps) == 5 and all(s["returncode"] == 0 for s in steps))
    # 4) manifest status + transparent recovery record
    man_path = run_dir / "run_manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    prior_status = manifest.get("status")
    manifest["post_step_recovery"] = {
        "reason": "explicit post-processing recovery",
        "failed_steps": [s for s in steps if s["returncode"] != 0],
        "original_status": prior_status,
        "original_post_steps": manifest.get("post_steps"),
        "recovered_steps": steps,
        "log": str(log_path.relative_to(run_dir)),
        "run_manifest_prior_sha256": nsc.sha(man_path),
        "script": "scripts/p2/m4b_no_service_finalize.py",
        "all_recovery_steps_passed": all_ok,
    }
    manifest.setdefault("last_invocation", {})["finalized_at"] = nsc.now_iso()
    all_ok = nsc.record_post_result(run_dir, manifest, steps)
    # 5) update failures.json recovery note (keep original post-step failure record)
    fpath = run_dir / "failures.json"
    fj = json.loads(fpath.read_text(encoding="utf-8")) if fpath.exists() else {"failures": []}
    fj["post_step_recovery"] = {"original_status": prior_status, "all_recovery_steps_passed": all_ok,
                                "log": str(log_path.relative_to(run_dir))}
    fj["generated_at"] = nsc.now_iso()
    nsc.write_json(fpath, fj)
    fin = {"generated_at": nsc.now_iso(), "run_id": run_id, "protocol_sha256": protocol_sha,
           "status": manifest["status"], "steps": steps, "all_ok": all_ok,
           "elapsed_s": round(time.perf_counter() - t0, 2),
           "note": "finalization only: OOF merge + verify/report/review/supplement; no training, no weight/prediction changes"}
    nsc.write_json(run_dir / "finalization_121.json", fin)
    print(f"[finalize] all_ok={all_ok} status={manifest['status']} elapsed={fin['elapsed_s']}s")
    for s in steps:
        print(f"  {s['name']}: rc={s['returncode']}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
