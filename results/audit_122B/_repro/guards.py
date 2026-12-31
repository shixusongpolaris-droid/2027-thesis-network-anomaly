#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""122A P1: official run directory must refuse test-only options before any write."""
from __future__ import annotations
import hashlib, json, subprocess, sys
from datetime import datetime
from pathlib import Path

ROOT = Path("/Users/polaris/项目/2027-thesis-network-anomaly")
ORIG = ROOT / "results/p2/m4b_no_service_20261231_1250"
OUT = Path(__file__).resolve().parent
TRAIN = ROOT / "scripts/p2/m4b_no_service_train.py"
CFG = ROOT / "configs/p2/m4b_no_service_protocol.yaml"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def state(base: Path):
    files = sorted(p for p in base.rglob("*") if p.is_file())
    return {"n": len(files), "checksums_sha": sha(base / "checksums.txt"),
            "manifest_sha": sha(base / "run_manifest.json")}


def main():
    before = state(ORIG)
    cases = []
    for flag in ["--no-snapshots", "--skip-preflight-check", "--skip-post", "--test-budget"]:
        cmd = [sys.executable, "-B", str(TRAIN), "--config", str(CFG), flag]
        if flag == "--test-budget":
            cmd.append("1")
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        ok = (r.returncode != 0 and "REFUSE: test-only options are not allowed on the official run directory" in (r.stdout + r.stderr)
              and flag in (r.stdout + r.stderr))
        cases.append({"flag": flag, "command": cmd[2:], "returncode": r.returncode, "ok": bool(ok),
                      "stdout_tail": r.stdout.strip().splitlines()[-2:],
                      "stderr_tail": r.stderr.strip().splitlines()[-2:]})
    after = state(ORIG)
    out = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "official_run": str(ORIG.relative_to(ROOT)), "before": before, "after": after,
           "unchanged": before == after, "cases": cases,
           "all_ok": bool(before == after and all(c["ok"] for c in cases))}
    (OUT / "official_option_guards.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": out["all_ok"], "unchanged": out["unchanged"],
                      "cases": [(c["flag"], c["returncode"], c["ok"]) for c in cases]}, ensure_ascii=False))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
