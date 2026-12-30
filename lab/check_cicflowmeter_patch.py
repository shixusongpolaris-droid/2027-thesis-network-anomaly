#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fixed-sample regression test for the lab cicflowmeter TCP-flag patch.

Run with the main environment (standard library only):
    .venv/bin/python -B lab/check_cicflowmeter_patch.py \
        --out results/p0_3_extraction_env/<run_id>/report.json

It runs the separate extraction binary `.venv-lab/bin/cicflowmeter` on the
committed synthetic authorized sample, compares all 82 output columns against
the committed golden row, and verifies that the installed flag_count.py contains
the TCP-layer fix instead of the upstream `str(packet.flags)` code.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PCAP = ROOT / "lab/fixtures/cicflowmeter_patch/sample.pcap"
DEFAULT_EXPECTED = ROOT / "lab/fixtures/cicflowmeter_patch/expected.json"
DEFAULT_CICFLOW = ROOT / ".venv-lab/bin/cicflowmeter"
PATCH_FILE = ROOT / "patches/cicflowmeter-0.1.6-tcp-flags.patch"
REQ_FILE = ROOT / "requirements-lab.txt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def numeric(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", default=str(DEFAULT_PCAP))
    ap.add_argument("--expected", default=str(DEFAULT_EXPECTED))
    ap.add_argument("--cicflowmeter", default=str(DEFAULT_CICFLOW))
    ap.add_argument("--out", default=None, help="optional JSON report path")
    args = ap.parse_args()
    pcap = Path(args.pcap).resolve()
    expected_path = Path(args.expected).resolve()
    binary = Path(args.cicflowmeter).resolve()
    failures: list[str] = []
    report: dict = {
        "check": "cicflowmeter_0.1.6_tcp_flag_patch_and_fixed_authorized_fixture",
        "checked_at": now_iso(),
        "ok": False,
        "failures": failures,
        "files": {},
    }
    for path, label in ((pcap, "pcap"), (expected_path, "expected"), (binary, "cicflowmeter_binary"), (PATCH_FILE, "patch"), (REQ_FILE, "requirements_lab")):
        if not path.is_file():
            failures.append(f"missing {label}: {path}")
        else:
            report["files"][label] = {"path": str(path.relative_to(ROOT)) if str(path).startswith(str(ROOT)) else str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
    if failures:
        return finish(report, args.out)

    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    if sha256(pcap) != expected.get("pcap_sha256"):
        failures.append("pcap sha256 differs from expected.json")
    if "pcap_sha256" in expected:
        report["files"]["pcap"]["sha256"] = sha256(pcap)
    if expected.get("cicflowmeter_version") != "0.1.6":
        failures.append("unexpected cicflowmeter_version in expected.json")

    # Verify the installed extraction environment carries the TCP-layer fix.
    installed = sorted((ROOT / ".venv-lab/lib").glob("python*/site-packages/cicflowmeter/features/flag_count.py"))
    patch_info = {"candidates": [str(p) for p in installed], "tcp_fix_present": False, "old_ip_flag_pattern_absent": False}
    if len(installed) != 1:
        failures.append(f"expected one installed flag_count.py under .venv-lab, found {len(installed)}")
    else:
        src = installed[0].read_text(encoding="utf-8")
        patch_info["path"] = str(installed[0].relative_to(ROOT))
        patch_info["sha256"] = sha256(installed[0])
        patch_info["tcp_fix_present"] = 'packet["TCP"].flags' in src and '"TCP" not in packet' in src
        patch_info["old_ip_flag_pattern_absent"] = "if flag[0] in str(packet.flags):" not in src
        if not patch_info["tcp_fix_present"]:
            failures.append("installed flag_count.py does not read packet['TCP'].flags")
        if not patch_info["old_ip_flag_pattern_absent"]:
            failures.append("installed flag_count.py still contains upstream packet.flags line")
    report["installed_patch"] = patch_info

    # Extract the fixed sample; force the same TZ used to create expected.json.
    env = os.environ.copy()
    env["TZ"] = "Asia/Shanghai"
    with tempfile.TemporaryDirectory(prefix="cicflowmeter_patch_check_") as tmp:
        out_csv = Path(tmp) / "flows.csv"
        proc = subprocess.run(
            [str(binary), "-f", str(pcap), "-c", str(out_csv)],
            capture_output=True, text=True, timeout=180, cwd=str(ROOT), env=env,
        )
        report["extraction"] = {"returncode": proc.returncode, "stderr_tail": proc.stderr[-800:]}
        if proc.returncode != 0:
            failures.append(f"cicflowmeter exited {proc.returncode}")
        if not out_csv.is_file() or out_csv.stat().st_size == 0:
            failures.append("cicflowmeter produced no CSV output")
        else:
            with open(out_csv, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                columns = list(reader.fieldnames or [])
                rows = list(reader)
            report["extraction"].update({"rows": len(rows), "columns": len(columns)})
            if len(rows) != 1:
                failures.append(f"expected exactly 1 flow row, got {len(rows)}")
            if columns != expected.get("columns"):
                failures.append("output columns differ from expected.json")
            if rows:
                actual = rows[0]
                exp_row = expected["row"]
                mismatches = []
                max_num_diff = 0.0
                for col in expected.get("columns", []):
                    expv = exp_row[col]
                    act_raw = actual.get(col)
                    if act_raw is None:
                        mismatches.append({"column": col, "expected": expv, "actual": None})
                        continue
                    if numeric(expv):
                        try:
                            actv = float(act_raw)
                        except ValueError:
                            mismatches.append({"column": col, "expected": expv, "actual": act_raw})
                            continue
                        diff = abs(actv - float(expv))
                        max_num_diff = max(max_num_diff, diff)
                        if diff > max(1e-9, 1e-9 * abs(float(expv))):
                            mismatches.append({"column": col, "expected": expv, "actual": actv, "abs_diff": diff})
                    elif str(act_raw) != str(expv):
                        mismatches.append({"column": col, "expected": expv, "actual": act_raw})
                report["extraction"].update({
                    "all_fields_match": not mismatches,
                    "mismatches": mismatches[:20],
                    "n_mismatches": len(mismatches),
                    "max_numeric_abs_diff": max_num_diff,
                    "timestamp": actual.get("timestamp"),
                    "flag_fields": {k: actual.get(k) for k in (
                        "fwd_psh_flags", "bwd_psh_flags", "fwd_urg_flags", "bwd_urg_flags",
                        "fin_flag_cnt", "syn_flag_cnt", "rst_flag_cnt", "psh_flag_cnt",
                        "ack_flag_cnt", "urg_flag_cnt", "ece_flag_cnt", "cwe_flag_count",
                    )},
                    "count_fields": {k: actual.get(k) for k in (
                        "tot_fwd_pkts", "tot_bwd_pkts", "totlen_fwd_pkts", "totlen_bwd_pkts",
                    )},
                })
                if mismatches:
                    failures.append(f"{len(mismatches)} output fields differ from expected.json")
                # Explicit guard so a regression of the original bug is obvious in logs.
                expected_flags = {
                    "syn_flag_cnt": "1", "ack_flag_cnt": "1", "fwd_psh_flags": "1",
                    "bwd_psh_flags": "0", "fin_flag_cnt": "1",
                }
                for k, v in expected_flags.items():
                    if str(actual.get(k)) != v:
                        failures.append(f"TCP flag regression: {k}={actual.get(k)} expected {v}")
    report["ok"] = not failures
    return finish(report, args.out)


def finish(report: dict, out: str | None) -> int:
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
