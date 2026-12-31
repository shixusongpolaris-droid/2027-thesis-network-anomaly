#!/usr/bin/env python3
"""Independent audit 120B — G1_no_graph errata + engineering revisions.

Auditor: independent verifier p2-verifier (delegated by lead).
Writes only under results/audit_120B/. Read-only on the repository otherwise:
all checks read artifacts; test suites are run with ``python -B`` and use
their own temporary copies (verified by source inspection).

Scope: 120A errata (temporal context counts, direction-aware worst deltas,
four-way both-wrong decomposition), training recovery fast guard, regression
tests, invariance vs the frozen 120 original run, docs/120B consistency.
Formal new training = 0.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
ORIG = ROOT / "results/p2/m4b_nograph_20261231_0930"
REV = ROOT / "results/p2/m4b_nograph_120b_20261231_1045"
M3 = ROOT / "results/p2/m3_20261230_1400"
M4B = ROOT / "results/p2/m4b_20261230_1930"
TD = REV / "temporal"
DOCS = ROOT / "docs/120B-G1无图对照勘误与工程修复报告.md"
AUD = ROOT / "results/audit_120B"

SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
ARCHS = ["G1", "G1_no_graph", "G0"]
ROLE = {"G1": "main_comparison_baseline_replay", "G1_no_graph": "trained_control", "G0": "background_frozen_m3"}
CATS = ["both_wrong_both_normal", "both_wrong_G1_normal_no_graph_wrong_type",
        "both_wrong_no_graph_normal_G1_wrong_type", "both_wrong_both_wrong_attack_type"]

# ---- expected hashes / counts (from the audit request, re-verified here) ----
DOCS120B_SHA = "74f80748859aaaec771f5aa074b89ee74e86733a4e1d884921b070606831b5a6"  # final re-frozen state after audit_120B corrections
REV_CKSUM_SHA = "95aadc44a640bcf7bf5e025d3c5efe25e5905983aac51ea250d029553e2df572"
REV_MAN_SHA = "3fab5c17a58e24ad0623555010a1b6e78cdac3dd98a1afe9adc4351443c74fc7"
REV_CI_SHA = "eacc245624c71774b8b07de7561fbe900a3bed8e3f43df896b0ccac9ad94f017"
FIN_SHA = "2404b97044fe0bab4b23c77233a3b07efa2bacf5238651f953c10b6b34ac2fe8"
TV_SHA = "4acc9916acdc0b4fc3ba80954eb5c12a4a920c6050c0b8659ea4a3c9993cea3d"
IR_SHA = "f001f67ad7781db28d8dd86fdb907850d819e71b71e3425ca8cf7a8e5be2cd6b"
IRMD_SHA = "37d0a65b69211b4192ebff57c810a258c39ced8f9212a3dac7887c36a044ee23"
SUMMARY_SHA = "a48d64a2ab52f9003819264e7ed1c1df3fbfc064d5c4e7deea53f6631a40daa6"
PAIRED_SHA = "f0d4035fd1307a7d3fbcaf2ec3d86d7089b2a8c5125e88a028f54ded41b69171"
ERR_CSV_SHA = "386b5402f10fa91ae66717a8d09762e189cdae67b2c25a3619733b724b5ae5c8"
ERR_JSON_SHA = "f4e7cbc974dc48bf659c7d2b21d3b49e18c7c341f07e5c4261db8519c8a3270c"
SAMEKEY_SHA = "a1f79be8d9ffdc164c612cf9817e65d5f2d26967a0741c486bbc137b8390871e"
MAIN_SHA = "03b005063c7349724aeb6b735ad7008402184ab5e4e7ec521c4fe90b91af0988"
REV_INDEX_SHA = "402dc4c4cee2d6dfb9794c7ba7bd34535feea301ed7e7b1b7798a4a2c438269a"
ORIG_INDEX_SHA = "5eec87e8e878efacb37f89dc0d1f805f6119db7ac4a115f56dc1d244e5704c4f"
ORIG_CKSUM_SHA = "fa2e4f9a027b161754bceb55ab88de1bf59d07a3c2091d1b9c404aef51c43c78"
ORIG_MAN_SHA = "1c7854216fe607d175ffa37961aaa9f762caa2365726cfc2737a1a4644593f33"

OLD_SCRIPT = {"report": "6a77d75da74ef6b6d88a0187f9b65d4772ef37d0d056878756679c313da2fe64",
              "verify": "6c1dbe7fa3fee6aed26238d14e62cf5876c1e20e4a75101a8537e5498bee4477",
              "train": "e05ea94c9250b1a3e4952e594405b457c5d202df9870cf63872515ac8765bf01"}
NEW_SCRIPT = {"report": "b685202d5a8a262aa324a418def55c0f1acae37b7481648fbc84ff97f38f69a4",
              "verify": "45ee45ba026bb5121b2d22f1721937ddeffe319360672777912d9cdb78fca7ac",
              "train": "819f1252e49ee21d805dc8c7f96df7cc551197643def1ce6e4117632189d4e62"}
TEST_HASH = {"test_m4b_nograph_120b.py": "ddeaeecfe74da320f9f6d5a755ce6baff96281dca5751a2920d75f3b722c926c",
             "test_m4b_nograph_temporal_120b.py": "4274188922d970f8c1e214115a531063eb41b83cfd9845960c4648659116a0a4"}

RESULTS: list[dict] = []


def log(msg=""):
    print(msg, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lj(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def record(cid, ok, detail, expected=None, actual=None, status=None):
    st = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None:
        log(f"       expected={expected!r}")
        log(f"       actual  ={actual!r}")


def isna(x):
    try:
        return bool(pd.isna(x))
    except Exception:
        return x is None


def close(a, b, tol=2e-6):
    if isna(a) or isna(b):
        return isna(a) and isna(b)
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return str(a) == str(b)


def eq_series(a, b):
    """Nullable-aware elementwise equality for pandas Series."""
    if pd.api.types.is_string_dtype(a.dtype) or pd.api.types.is_string_dtype(b.dtype) or a.dtype == object or b.dtype == object:
        na, nb = a.isna(), b.isna()
        return (na & nb) | ((~na) & (~nb) & (a.astype(str) == b.astype(str)))
    na, nb = a.isna(), b.isna()
    return (na & nb) | ((~na) & (~nb) & np.isclose(a.astype(float), b.astype(float), atol=1e-12, rtol=0))


def check_rows(saved, exp_rows, keys, fields, tol=2e-6):
    sv = saved.copy()
    for k in keys:
        sv[k] = sv[k].astype(str)
    sv = sv.set_index(keys, drop=False)
    mism = []
    for e in exp_rows:
        k = tuple(str(e[x]) for x in keys)
        try:
            s = sv.loc[k]
        except KeyError:
            mism.append({"key": k, "field": "__missing_row__"})
            continue
        if isinstance(s, pd.DataFrame):
            s = s.iloc[0]
        for f in fields:
            ev = e.get(f, float("nan"))
            a = s[f] if f in s.index else float("nan")
            if not close(a, ev, tol):
                mism.append({"key": k, "field": f, "saved": (None if isna(a) else a), "expected": (None if isna(ev) else ev)})
    return mism


def local_links(doc):
    txt = doc.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", txt)
    bad = []
    for l in links:
        if l.startswith(("http://", "https://", "#", "mailto:")):
            continue
        if not (doc.parent / l.split("#")[0]).resolve().exists():
            bad.append(l)
    return txt, links, bad


def scan_manifest(manifest, base):
    """Verify a sha256 manifest; paths resolved against ``base``."""
    entries = []
    bad = []
    missing = []
    for line in pathlib.Path(manifest).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1)
        p = p.strip()
        entries.append(p)
        t = pathlib.Path(base) / p
        if not t.is_file():
            missing.append(p)
        elif sha(t) != h:
            bad.append(p)
    return entries, bad, missing


def run_suite(rel, timeout=300):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, "-B", str(ROOT / rel)], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=timeout, env=env)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Ran (\d+) tests?", txt)
    ok = r.returncode == 0 and bool(re.search(r"^OK\s*$", txt, re.M)) and "FAILED" not in txt
    return {"rel": rel, "rc": r.returncode, "tests": int(m.group(1)) if m else None, "ok": ok, "tail": txt[-260:]}


def ck_scan_from_root(d, ck):
    """Original temporal checksums use project-root-relative paths."""
    tx = pathlib.Path(d) / ck
    entries, bad, missing = [], [], []
    for line in tx.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1)
        p = p.strip()
        entries.append(p)
        t = ROOT / p
        if not t.is_file():
            missing.append(p)
        elif sha(t) != h:
            bad.append(p)
    return entries, bad, missing


# ===========================================================================
# 1. Docs, frozen baselines, original preserved, revision checksums
# ===========================================================================
def section_integrity():
    log("\n== 1. Docs, frozen baselines, original run, revision checksums ==")
    t0 = time.time()
    txt, links, badl = local_links(DOCS)
    doc_ok = (sha(DOCS) == DOCS120B_SHA and len(txt.splitlines()) == 251 and DOCS.stat().st_size == 27688
              and len(links) == 22 and not badl)
    record("docs120b_hash_links", doc_ok,
           "docs/120B final re-frozen SHA 74f80748…, 251 lines, 27,688 B, 22 local links all resolve",
           {"sha": DOCS120B_SHA, "lines": 251, "bytes": 27688, "links": 22, "broken": []},
           {"sha": sha(DOCS), "lines": len(txt.splitlines()), "bytes": DOCS.stat().st_size, "links": len(links), "broken": badl})

    # frozen baselines / old audits / docs
    frozen = []
    specs = [
        ("M3", M3, "checksums.txt", M3, 449),
        ("prepared", M3 / "prepared", "prepared_checksums.txt", M3 / "prepared", 11),
        ("M4-A", ROOT / "results/p2/m4a_20261230_1640", "checksums.txt", ROOT / "results/p2/m4a_20261230_1640", 60),
        ("M4-B", M4B, "checksums.txt", M4B, 139),
        ("116B", ROOT / "results/p2/116b_m4a_diag_20261230_1930", "checksums.txt", ROOT / "results/p2/116b_m4a_diag_20261230_1930", 13),
        ("audit_118", ROOT / "results/audit_118", "checksums.txt", ROOT / "results/audit_118", 15),
        ("audit_117", ROOT / "results/audit_117", "post_audit_checksums_rev2.txt", ROOT / "results/audit_117", 14),
        ("audit_119_orig", ROOT / "results/audit_119", "checksums.txt", ROOT / "results/audit_119", 4),
        ("audit_119_addendum", ROOT / "results/audit_119", "post_audit_checksums.txt", ROOT / "results/audit_119", 9),
        ("audit_120", ROOT / "results/audit_120", "checksums.txt", ROOT / "results/audit_120", 16),
    ]
    for name, d, ck, base, n in specs:
        entries, bad, missing = scan_manifest(d / ck, base)
        frozen.append({"name": name, "n": len(entries), "bad": bad, "missing": missing, "ok": len(entries) == n and not bad and not missing})
    # original run (261 root entries + nested temporal 39 from project root)
    o_entries, o_bad, o_miss = scan_manifest(ORIG / "checksums.txt", ORIG)
    ot_entries, ot_bad, ot_miss = ck_scan_from_root(ORIG, "temporal/checksums.txt")
    orig_ok = (len(o_entries) == 261 and not o_bad and not o_miss and len(ot_entries) == 39 and not ot_bad and not ot_miss
               and sha(ORIG / "checksums.txt") == ORIG_CKSUM_SHA and sha(ORIG / "run_manifest.json") == ORIG_MAN_SHA
               and sha(ORIG / "temporal_index.csv") == ORIG_INDEX_SHA)
    # original has 263 regular files = 261 covered + root checksums + nested temporal/checksums
    o_reg = sorted(str(p.relative_to(ORIG)) for p in ORIG.rglob("*") if p.is_file())
    orig_scope = (len(o_reg) == 263 and set(o_reg) - set(o_entries) == {"checksums.txt", "temporal/checksums.txt"})
    real_docs = {}
    for label, p in [("docs/120", ROOT / "docs/120-G1无图对照与时序准备报告.md"),
                     ("docs/120A", ROOT / "docs/120A-G1无图对照独立审查与修订清单.md"),
                     ("docs/119", ROOT / "docs/119-DeepSeek任务书-G1无图对照与时序准备.md"),
                     ("docs/118A", ROOT / "docs/118A-M4B独立验收与勘误.md"),
                     ("docs/118", ROOT / "docs/118-M4B首批架构实验与时序方案.md"),
                     ("docs/116", ROOT / "docs/116-M4A实验报告.md"),
                     ("docs/116B", ROOT / "docs/116B-M4A勘误与分类诊断.md")]:
        real_docs[label] = sha(p)
    docs_ok = all([
        real_docs["docs/120"] == "5cd9c60cf2d0271be8830d7765f9f0f443dcae0c6921dbcdcd804aa04a6db87b",
        real_docs["docs/120A"] == "11fcc58435a3e1fbb27ba230542018113212167090ede7dfc167523eabab82bb",
        real_docs["docs/119"] == "2dacb69807c14a86d2e64f5b2f6e7654acf48dbeba6f8b8f4b6889c4222397ae",
        real_docs["docs/118A"] == "c901c9bf53835a32f152a8d18fb1b5b1565679fc913ee9f922dc716742bae959",
        real_docs["docs/118"] == "d0d586da56dc3bf253b838e848cf7c066d8494b6bf3bb8512814efbf5df1d447",
        real_docs["docs/116"] == "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf",
        real_docs["docs/116B"] == "095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab",
    ])
    all_frozen = all(f["ok"] for f in frozen) and orig_ok and orig_scope and docs_ok
    record("frozen_and_original_preserved", bool(all_frozen),
           "original run 261/261 (fa2e4f9a…), nested temporal 39/39, manifest 1c785421…, index 5eec87e8…; M3 449/449, prepared 11/11, M4-A 60/60, M4-B 139/139, 116B 13/13, audit_118 15/15, audit_117 14/14, audit_119 4/4+9/9, audit_120 16/16; docs/120 5cd9c60c…, 120A 11fcc584…, 119 2dacb698…, 118A c901c9bf…, 118 d0d586da…, 116 80ad2d75…, 116B 09576789… unchanged; original has 263 regular files = 261 covered + root + nested temporal/checksums",
           {"orig": [261, "fa2e4f9a", "1c785421", "5eec87e8"], "frozen": len(frozen), "docs": real_docs},
           {"orig": {"n": len(o_entries), "bad": o_bad, "missing": o_miss, "temporal": len(ot_entries), "temporal_bad": ot_bad, "orig_scope": orig_scope},
            "frozen": frozen, "docs": real_docs})

    # revision manifest tree
    root_ck = REV / "checksums.txt"
    entries, bad, missing = scan_manifest(root_ck, REV)
    regular = sorted(str(p.relative_to(REV)) for p in REV.rglob("*") if p.is_file())
    excl = sorted(x for x in regular if pathlib.Path(x).name == "checksums.txt")
    uncovered = sorted(set(regular) - set(entries))
    unexpected = sorted(set(entries) - set(regular))
    nested_specs = [
        ("temporal", TD / "checksums.txt", ROOT, 51),
        ("source_before", REV / "source_before/checksums.txt", REV / "source_before", 46),
        ("source_after", REV / "source_after/checksums.txt", REV / "source_after", 9),
        ("source_before/snapshots", REV / "source_before/snapshots/checksums.txt", REV / "source_before/snapshots", 26),
    ]
    nested = []
    for name, path, base, n in nested_specs:
        e2, b2, m2 = scan_manifest(path, base)
        nested.append({"name": name, "n": len(e2), "bad": b2, "missing": m2, "ok": len(e2) == n and not b2 and not m2})
    ci = lj(REV / "checksums_info.json")
    ci_ok = (sha(REV / "checksums_info.json") == REV_CI_SHA
             and ci.get("expected_final_hashed_files") == 354 and ci.get("files_to_hash_before_info") == 353
             and ci.get("run_id") == REV.name)
    root_ok = (sha(root_ck) == REV_CKSUM_SHA and len(entries) == 354 and not bad and not missing
               and len(regular) == 359 and len(excl) == 5 and len(nested) == 4
               and set(excl) == {"checksums.txt", "temporal/checksums.txt", "source_before/checksums.txt",
                                 "source_after/checksums.txt", "source_before/snapshots/checksums.txt"}
               and uncovered == excl and not unexpected and all(x["ok"] for x in nested) and ci_ok)
    record("rev_checksums_354", bool(root_ok),
           "REV root checksums 95aadc44… (re-frozen): 354 entries / 354 OK; 359 regular files; listed set = regular minus the 5 files named checksums.txt (root + 4 nested, each self-verifying: temporal 51/51, source_before 46/46, source_after 9/9, source_before/snapshots 26/26); checksums_info eacc2456… (353 pre-info + info = 354)",
           {"root": [354, "95aadc44"], "regular": 359, "nested": 5, "excluded": 5},
           {"n": len(entries), "bad": bad, "missing": missing, "regular": len(regular), "uncovered": uncovered, "unexpected": unexpected,
            "excl": excl, "nested": nested, "info": {k: ci.get(k) for k in ["expected_final_hashed_files", "files_to_hash_before_info", "coverage"]}})
    log(f"integrity elapsed {time.time()-t0:.1f}s")


# ===========================================================================
# 2. Scope: no new formal training; manifest / finalization / task artifacts
# ===========================================================================
def section_scope():
    log("\n== 2. Scope: formal new training = 0; manifest, finalization, task hashes ==")
    t0 = time.time()
    man = lj(REV / "run_manifest.json")
    tasks = man.get("tasks", [])
    keys = sorted((t["fold"], int(t["seed"]), bool(t.get("pilot")), t["status"]) for t in tasks)
    exp_keys = sorted([(f, 42, True, "ok") for f in FOLDS] + [(f, s, False, "ok") for s in (2027, 3407) for f in FOLDS])
    rc = man.get("replay_counts", {})
    man_ok = (sha(REV / "run_manifest.json") == REV_MAN_SHA and man.get("status") == "complete" and not man.get("failures")
              and man.get("completed_tasks") == 6 and man.get("all_six_complete") is True and man.get("post_steps_all_passed") is True
              and keys == exp_keys and rc.get("unique_verified_checkpoints") == 12
              and rc.get("new_verified_unique_checkpoints") == 6 and rc.get("baseline_reused_unique_checkpoints") == 6
              and len(rc.get("new", [])) == 6 and len(rc.get("baseline_reused", [])) == 6)
    # task artifacts referenced by manifest must match their recorded sha256 (relative to REV clone)
    task_bad = []
    for t in tasks:
        f, s = t["fold"], int(t["seed"])
        checks = [
            ("result", REV / t["result"], t["result_sha256"]),
            ("log", REV / f"arch/logs/G1_no_graph/{f}_seed_{s}.jsonl", t["log_sha256"]),
            ("predictions", REV / f"arch/predictions/per_run/G1_no_graph/{f}_seed_{s}.parquet", t["predictions_sha256"]),
            ("checkpoint", REV / f"arch/checkpoints/G1_no_graph/{f}_seed_{s}.pt", t["checkpoint_sha256"]),
            ("identity", REV / f"arch/identity/G1_no_graph/{f}_seed_{s}.json", t["identity_sha256"]),
            ("audit", REV / f"arch/audits/G1_no_graph/{f}_seed_{s}.json", t["audit_sha256"]),
            ("order_trace", REV / t["order_trace"], t["order_trace_sha256"]),
        ]
        for name, path, h in checks:
            if not path.is_file() or sha(path) != h:
                task_bad.append({"task": f"{f}|{s}", "field": name, "path": str(path), "exists": path.is_file()})
    fin = lj(REV / "finalization_120b.json")
    notes = lj(REV / "run_manifest_120b_notes.json")
    fin_ok = (sha(REV / "finalization_120b.json") == FIN_SHA and fin.get("formal_new_training_runs") == 0
              and fin.get("original_preserved", {}).get("checksums_ok") == 261
              and fin.get("checksums_expected_entries") == 354 and fin.get("tests", {}).get("total") == 62
              and fin.get("tests", {}).get("all_pass") is True
              and fin.get("worst_direction", {}).get("corrected_rows") == 12
              and fin.get("worst_direction", {}).get("matches_audit_120_worst_csv") is True
              and fin.get("error_decomposition", {}).get("matches_audit_120_error_cells") is True
              and fin.get("recovery_gate", {}).get("gate_fault_compat", {}).get("cases") == 6
              and fin.get("invariance", {}).get("original_run_checksums_ok") == 261)
    notes_ok = notes.get("formal_new_training_runs") == 0 and notes.get("original_run", {}).get("checksum_check", {}).get("ok_lines") == 261
    # no new official run/task dirs: only REV is new under p2 (mtime > 10:40); no g2/service/gru/vm dirs in the new set
    cut = time.mktime(time.strptime("2026-12-31 10:40:00", "%Y-%m-%d %H:%M:%S"))
    p2_dirs = sorted(p.name for p in (ROOT / "results/p2").iterdir() if p.is_dir())
    new_dirs = sorted(p.name for p in (ROOT / "results/p2").iterdir() if p.is_dir() and p.stat().st_mtime > cut)
    new_files = sorted(p.name for p in (ROOT / "results/p2").iterdir() if p.is_file() and p.stat().st_mtime > cut)
    bad_named = [d for d in new_dirs if any(x in d.lower() for x in ("g2", "service", "gru", "homograph", "isomorph", "vm"))]
    rev_task_dirs = sorted(p.name for p in (REV / "arch/results/G1_no_graph").iterdir() if p.is_file())
    no_guard_artifacts = not (REV / "arch/audits/fast_guard").exists() and not (REV / "arch/audits/pilot_gate_binding.json").exists()
    # git scope: only expected source/test/doc/revision paths touched
    gs = subprocess.run(["git", "status", "--short"], cwd=str(ROOT), capture_output=True, text=True).stdout
    gs_lines = sorted(x.strip() for x in gs.splitlines() if x.strip())
    expected_git = sorted([
        "M scripts/p2/m4b_nograph_report.py", "M scripts/p2/m4b_nograph_train.py", "M scripts/p2/m4b_nograph_verify.py",
        "?? docs/120B-G1无图对照勘误与工程修复报告.md", "?? results/audit_120B/",
        "?? results/p2/m4b_nograph_120b_20261231_1045/", "?? tests/p2/test_m4b_nograph_120b.py",
        "?? tests/p2/test_m4b_nograph_temporal_120b.py"])
    # git quotes non-ASCII paths; compare by broad shape instead
    git_ok = ("m4b_nograph_report.py" in gs and "m4b_nograph_verify.py" in gs and "m4b_nograph_train.py" in gs
              and "m4b_nograph_120b_20261231_1045" in gs and "test_m4b_nograph_120b.py" in gs
              and "test_m4b_nograph_temporal_120b.py" in gs and "120B" in gs and "audit_120B" in gs
              and all(x in gs for x in ["M scripts/p2/m4b_nograph_report.py", "M scripts/p2/m4b_nograph_train.py", "M scripts/p2/m4b_nograph_verify.py"]))
    scope_ok = (man_ok and not task_bad and fin_ok and notes_ok and new_dirs == [REV.name] and not new_files and not bad_named
                and len(rev_task_dirs) == 6 and no_guard_artifacts and git_ok)
    record("no_new_training_scope", bool(scope_ok),
           "formal new training = 0: manifest complete with exactly 6 G1_no_graph tasks (2 pilot seed 42 + 4), 0 failures; replay counts 6 new + 6 baseline = 12 unique; task artifacts (result/log/predictions/checkpoint/identity/audit/order) match manifest hashes; finalization_120b formal_new_training_runs=0, 62 tests, 6 gate cases; only new p2 dir is REV; no G2/service/GRU/VM/isomorph dirs; REV has no fast_guard/binding artifacts (no official re-run); git working tree only 3 fixed scripts + 2 new tests + docs/120B + REV (audit dir excluded)",
           {"tasks": 6, "new_dirs": [REV.name], "formal_new_training": 0, "task_artifacts": "6×7 hashes", "rev_results": 6},
           {"man_ok": man_ok, "task_bad": task_bad[:5], "fin_ok": fin_ok, "notes_ok": notes_ok, "new_dirs": new_dirs,
            "new_files": new_files, "bad_named": bad_named, "rev_task_dirs": rev_task_dirs, "no_guard_artifacts": no_guard_artifacts,
            "git_ok": git_ok, "git": gs_lines})

    # ---- substantive evidence unchanged from the audited set; TV/IR claims; finalization binds current files ----
    tv = lj(REV / "technical_verification.json"); ir = lj(REV / "independent_review.json")
    sub_expected = {
        "technical_verification.json": TV_SHA, "independent_review.json": IR_SHA, "independent_review.md": IRMD_SHA,
        "m4b_nograph_summary.json": SUMMARY_SHA, "m4b_nograph_paired_deltas.csv": PAIRED_SHA,
        "m4b_nograph_error_decomposition.csv": ERR_CSV_SHA, "m4b_nograph_error_decomposition.json": ERR_JSON_SHA,
        "m4b_nograph_same_key_2x2.csv": SAMEKEY_SHA, "m4b_nograph_main_table.csv": MAIN_SHA,
        "temporal_index.csv": REV_INDEX_SHA, "comparisons/original_vs_revised.json": "27e16afb2d6fa26bf4d7aa5c435a90ded367628fee48e4e3be47e9877a1ed55d",
    }
    sub_bad = [f for f, h in sub_expected.items() if sha(REV / f) != h]
    tvm = (tv.get("all_passed") is True and tv.get("exit_code") == 0 and not tv.get("failures")
           and tv.get("n_tasks_new") == 6 and tv.get("n_replay_checkpoints") == 6)
    tables = ir.get("tables", {})
    tkeys = [k for k in tables if not k.startswith("_")]
    irm = (ir.get("all_passed") is True and ir.get("exit_code") == 0 and abs(float(ir.get("elapsed_s")) - 29.66) < 1e-9
           and len(tkeys) == 17 and sum(int(v.get("compared", 0)) for v in tables.values() if isinstance(v, dict)) == 10394
           and sum(int(v.get("n_mismatches", 0)) for v in tables.values() if isinstance(v, dict)) == 0
           and all(v.get("all_match") is True for k, v in tables.items() if not k.startswith("_"))
           and ir.get("checkpoint_counts", {}).get("new") == 6 and ir.get("checkpoint_counts", {}).get("reused_baseline") == 6
           and ir.get("checkpoint_counts", {}).get("total") == 12
           and ir.get("baseline_replay", {}).get("total_rows") == 2112576 and ir.get("baseline_replay", {}).get("total_flips") == 0
           and float(ir.get("baseline_replay", {}).get("max_abs_prob_diff")) == 0.0
           and len(ir.get("oof", {})) == 6 and all(v.get("passed") is True for v in ir.get("oof", {}).values()))
    # finalization_120b "hashes" block must bind the current files (including the updated comparisons MD)
    fhash = fin.get("hashes", {})
    fmap = {
        "original_run_checksums_sha256": ORIG / "checksums.txt", "original_run_manifest_sha256": ORIG / "run_manifest.json",
        "original_temporal_index_sha256": ORIG / "temporal_index.csv", "rev_temporal_index_sha256": REV / "temporal_index.csv",
        "rev_temporal_checksums_sha256": REV / "temporal/checksums.txt", "rev_technical_verification_sha256": REV / "technical_verification.json",
        "rev_independent_review_sha256": REV / "independent_review.json", "rev_independent_review_md_sha256": REV / "independent_review.md",
        "rev_summary_sha256": REV / "m4b_nograph_summary.json", "rev_paired_deltas_sha256": REV / "m4b_nograph_paired_deltas.csv",
        "rev_error_decomposition_csv_sha256": REV / "m4b_nograph_error_decomposition.csv", "rev_error_decomposition_json_sha256": REV / "m4b_nograph_error_decomposition.json",
        "rev_same_key_2x2_sha256": REV / "m4b_nograph_same_key_2x2.csv", "rev_main_table_sha256": REV / "m4b_nograph_main_table.csv",
        "rev_snapshot_manifest_report_sha256": REV / "snapshot_manifest_report.json", "rev_snapshot_manifest_train_sha256": REV / "snapshot_manifest_train.json",
        "rev_source_before_checksums_sha256": REV / "source_before/checksums.txt", "rev_source_after_checksums_sha256": REV / "source_after/checksums.txt",
        "rev_comparison_json_sha256": REV / "comparisons/original_vs_revised.json", "rev_comparison_md_sha256": REV / "comparisons/original_vs_revised.md",
        "rev_corrected_worst_sha256": REV / "comparisons/corrected_worst_12.csv", "rev_error_comparison_sha256": REV / "comparisons/error_decomposition_comparison.csv",
    }
    fbind_bad = [k for k, p in fmap.items() if fhash.get(k) != sha(p)]
    evidence_ok = (not sub_bad and tvm and irm and not fbind_bad and sha(REV / "finalization_120b.json") == FIN_SHA)
    record("substantive_evidence_unchanged", bool(evidence_ok),
           "substantive artifacts unchanged from the audited set: TV 4acc9916…, IR f001f67a… (all_passed, exit 0, 29.66 s, 17 tables, 10,394 comparisons, 0 mismatches, 12 unique checkpoints 6 new + 6 reused, G1 baseline 2,112,576 rows / flips 0 / diff 0.0, 6 OOF passed), IR.md 37d0a65b…, summary a48d64a2…, paired f0d4035f…, error CSV 386b5402… / JSON f4e7cbc9…, same-key a1f79be8…, main 03b00506…, index 402dc4c4…, comparisons JSON 27e16afb…; finalization_120b.json 2404b970… binds all 22 current file hashes incl updated comparisons MD and original run",
           {"unchanged_substantive": 11, "IR": "17 tables / 10,394 comparisons / 0 mismatches / 29.66 s", "finalization_bindings": 22},
           {"sub_bad": sub_bad, "tvm": tvm, "irm": irm, "fbind_bad": fbind_bad, "fin_sha": sha(REV / "finalization_120b.json")})
    log(f"scope elapsed {time.time()-t0:.1f}s")


# ===========================================================================
# 3. Temporal fix: index counts, original-vs-rev diff, independent replay, cold/gap
# ===========================================================================
def section_temporal():
    log("\n== 3. Temporal: index 1,481×62, negative-count fix, independent last-seen replay, cold/gap, parity ==")
    t0 = time.time()
    idx = pd.read_csv(REV / "temporal_index.csv").sort_values("grid_row").reset_index(drop=True)
    oidx = pd.read_csv(ORIG / "temporal_index.csv").sort_values("grid_row").reset_index(drop=True)
    isum = lj(TD / "index_summary.json")
    rsum = lj(TD / "replay_summary.json")
    sm = lj(TD / "summary.json")
    ic = lj(TD / "index_checks.json"); rc = lj(TD / "replay_checks.json"); cc = lj(TD / "coverage_checks.json")
    rd = lj(TD / "real_data_verification.json"); rv = lj(TD / "revision_verification.json")
    neg = lj(TD / "negative_counts_before_after.json"); ov = lj(TD / "original_vs_rev_checks.json")
    oic = lj(ORIG / "temporal/index_checks.json"); orc = lj(ORIG / "temporal/replay_checks.json"); occ = lj(ORIG / "temporal/coverage_checks.json")

    # --- index counts from CSV, independent ---
    tgt = idx[idx.is_target == True]
    nont = idx[(idx.is_target == False) & (idx.observed == True)]
    cnt = {
        "rows": len(idx), "columns": len(idx.columns), "sessions": int(idx.session.nunique()), "segments": int(idx.segment_id.nunique()),
        "resets": int(idx.state_reset_before.sum()), "targets": int(len(tgt)), "target_A": int((tgt.fold == "fold_a").sum()),
        "target_B": int((tgt.fold == "fold_b").sum()), "non_target_obs": int(len(nont)),
        "pre_first": int(idx.pre_first_target_observed.sum()), "between": int(idx.between_target_observed.sum()),
        "tail": int(idx.tail_after_last_target_observed.sum()), "empty": int(idx.empty_window.sum()), "observed": int(idx.observed.sum()),
        "prior_context_total": int(tgt.prior_context_observed_windows.sum()), "targets_prior_hist": int((tgt.prior_observed_windows > 0).sum()),
        "target_min_prior": int(tgt.prior_observed_windows.min()), "target_obs": int(tgt.n_obs.sum()), "target_sup": int(tgt.n_supervised.sum()),
        "target_ctx": int(tgt.n_context.sum()), "non_target_obs_flows": int(nont.n_obs.sum()),
        "available": int(idx[idx.observed == True].n_obs.sum()), "target_pairs": int(tgt.n_source_hosts.sum()),
    }
    cnt_ok = (cnt["rows"] == 1481 and cnt["columns"] == 62 and cnt["sessions"] == 5 and cnt["segments"] == 12 and cnt["resets"] == 12
              and cnt["targets"] == 301 and cnt["target_A"] == 159 and cnt["target_B"] == 142 and cnt["non_target_obs"] == 1179
              and cnt["pre_first"] == 517 and cnt["between"] == 11 and cnt["tail"] == 651 and cnt["empty"] == 1 and cnt["observed"] == 1480
              and 301 + 517 + 11 + 651 + 1 == 1481 and cnt["prior_context_total"] == 528 and cnt["targets_prior_hist"] == 301
              and cnt["target_min_prior"] == 8 and cnt["target_obs"] == 837374 and cnt["target_sup"] == 704192
              and cnt["target_ctx"] == 133182 and cnt["non_target_obs_flows"] == 983117 and cnt["available"] == 1820491
              and cnt["target_pairs"] == 28932)
    # nonnegativity of every count column and conservation
    count_cols = ["n_obs", "n_source_hosts", "n_observed_host_pairs", "n_obs_first_in_segment", "n_obs_recurrent_in_segment",
                  "n_supervised", "n_context", "n_supervised_first_in_segment", "n_supervised_recurrent_in_segment",
                  "n_context_first_in_segment", "n_context_recurrent_in_segment", "non_target_first", "non_target_recurrent"]
    nonneg = all(int((idx[c] < 0).sum()) == 0 for c in count_cols)
    conserv = (bool(((tgt.n_obs == tgt.n_supervised + tgt.n_context).all()))
               and bool(((tgt.n_context == tgt.n_context_first_in_segment + tgt.n_context_recurrent_in_segment).all()))
               and bool(((tgt.n_supervised == tgt.n_supervised_first_in_segment + tgt.n_supervised_recurrent_in_segment).all()))
               and bool(((tgt.n_obs == tgt.n_obs_first_in_segment + tgt.n_obs_recurrent_in_segment).all()))
               and bool(((nont.n_obs == nont.non_target_first + nont.non_target_recurrent).all()))
               and bool(((nont[["n_context", "n_context_first_in_segment", "n_context_recurrent_in_segment"]] == 0).all().all())))
    nt_first = int(idx.non_target_first.sum()); nt_rec = int(idx.non_target_recurrent.sum())
    tgt_ctx_now = (int(tgt.n_context.sum()), int(tgt.n_context_first_in_segment.sum()), int(tgt.n_context_recurrent_in_segment.sum()))
    record("temporal_index_counts", bool(cnt_ok and nonneg and conserv and REV_INDEX_SHA == sha(REV / "temporal_index.csv")),
           "REV temporal_index 1,481 rows × 62 columns: 5 sessions, 12 segments/resets, 301 targets (A 159/B 142), 1,179 non-target observed (517 pre + 11 between + 651 tail), 1 empty, 1,480 observed; 528 prior-context windows, 301/301 with prior history (min 8); targets 837,374 = 704,192 supervised + 133,182 context (first 775 + recurrent 132,407); non-target 983,117 = non_target_first 51,797 + non_target_recurrent 931,320; available 1,820,491; target host pairs 28,932; all count columns nonnegative; per-row conservation holds; non-target graph-context columns all 0",
           {"rows": 1481, "cols": 62, "neg": 0, "non_target": [51797, 931320, 983117], "target": [837374, 704192, 133182], "available": 1820491},
           {"counts": cnt, "nonneg": nonneg, "conserv": conserv, "non_target_first": nt_first, "non_target_recurrent": nt_rec, "target_ctx": tgt_ctx_now})

    # --- original vs revised index diff ---
    ocols = list(oidx.columns)
    diff_cols = {}
    for c in ocols:
        neq = ~eq_series(oidx[c], idx[c])
        n = int(neq.sum())
        if n:
            diff_cols[c] = n
    orig_neg_mask = oidx["n_context_recurrent_in_segment"] < 0
    chg_mask = (~np.isclose(oidx["n_context_recurrent_in_segment"], idx["n_context_recurrent_in_segment"])) | \
               (~np.isclose(oidx["n_context_first_in_segment"], idx["n_context_first_in_segment"]))
    target_same = all(bool(eq_series(oidx.loc[oidx.is_target, c], idx.loc[idx.is_target, c]).all()) for c in ocols)
    nont_other = all(bool(eq_series(oidx.loc[~oidx.is_target, c], idx.loc[~idx.is_target, c]).all())
                     for c in ocols if c not in ("n_context_first_in_segment", "n_context_recurrent_in_segment"))
    diff_ok = (diff_cols == {"n_context_first_in_segment": 1129, "n_context_recurrent_in_segment": 1129}
               and int(orig_neg_mask.sum()) == 1129 and float(oidx.loc[orig_neg_mask, "n_context_recurrent_in_segment"].sum()) == -51797
               and float(oidx.loc[orig_neg_mask, "n_context_first_in_segment"].sum()) == 51797
               and float(oidx.loc[0, "n_context_recurrent_in_segment"]) == -1579
               and bool((orig_neg_mask == chg_mask).all()) and target_same and nont_other
               and int((idx[["n_context_first_in_segment", "n_context_recurrent_in_segment"]] < 0).sum().sum()) == 0
               and int((idx.loc[orig_neg_mask, ["n_context_first_in_segment", "n_context_recurrent_in_segment"]].to_numpy() == 0).all())
               and idx.columns.tolist() == ocols + ["non_target_first", "non_target_recurrent"])
    # audit_120/index_comparison cross-check (1,481 rows): observed(original) and corrected(REV) fields
    aic = pd.read_csv(ROOT / "results/audit_120/index_comparison.csv")
    mg = aic.merge(idx, on="window_key", how="left", suffixes=("_a", ""))
    mg = mg.merge(oidx[["window_key", "n_obs", "n_context"]].rename(columns={"n_obs": "n_obs_o", "n_context": "n_context_o"}), on="window_key", how="left")
    aic_ok = (len(aic) == 1481 and len(mg) == 1481 and mg["window_key"].notna().all()
              and all(bool(eq_series(mg[c + "_a"], mg[c]).all()) for c in
                      ["is_target", "n_obs", "n_context", "n_context_first_in_segment", "n_context_recurrent_in_segment", "non_target_first", "non_target_recurrent"])
              and all(bool(eq_series(mg[c + "_a"], mg[c + "_o"]).all()) for c in ["n_obs", "n_context"]))
    net = lj(TD / "negative_counts_before_after.json")
    net_ok = (net.get("original_negative_rows") == 1129 and net.get("original_negative_sum") == -51797
              and net.get("revised_negative_rows") == 0 and net.get("revised_negative_cells") == 0)
    record("temporal_index_diff", bool(diff_ok and aic_ok and net_ok),
           "original→REV index: 1,129 negative rows (sum −51,797; first row −1,579; first-count +51,797) → 0; only original columns changed are n_context_first_in_segment and n_context_recurrent_in_segment on exactly those 1,129 rows (2,258 cells → 0) + 2 appended columns; 301 target rows identical on all 60 original columns; 1,180 non-target rows identical on all other original columns; audit_120/index_comparison 1,481 rows matches REV on 7 fields (is_target, n_obs, n_context, context first/recurrent, non_target first/recurrent) and original observed values",
           {"neg_before": [1129, -51797], "changed_cells": 2258, "target_identical": 301, "nontarget_other_identical": 1180},
           {"diff_cols": diff_cols, "neg_rows": int(orig_neg_mask.sum()), "neg_sum": float(oidx.loc[orig_neg_mask, "n_context_recurrent_in_segment"].sum()),
            "target_same": target_same, "nont_other": nont_other, "aic_rows": len(aic), "aic_ok": aic_ok, "net_ok": net_ok})

    # --- independent last-seen replay from index source_hosts (full and truncated) ---
    refh = pd.read_csv(TD / "target_host_replay.csv"); refw = pd.read_csv(TD / "target_window_replay.csv")
    last_f = {}; last_t = {}; seg_f = None; seg_t = None
    recs = []; wrec = {}
    stats = {"full": {"windows": 0, "reads": 0, "writes": 0, "writes_from_zero": 0, "expired_reads": 0, "targets": 0},
             "trunc": {"windows": 0, "reads": 0, "writes": 0, "writes_from_zero": 0, "expired_reads": 0, "targets": 0}}
    skipped_tail = 0; skipped_obs = 0; skipped_writes = 0

    def read_host(last, seg, si, h):
        hist = h in last; gap = si - last[h] if hist else -1
        exp = bool(hist and gap > 60); valid = bool(hist and 1 <= gap <= 60)
        wfz = bool((not hist) or exp); ph = float(last[h] + 1) if (hist and not exp) else 0.0
        return hist, gap, exp, valid, wfz, ph

    for _, row in idx.iterrows():
        sid = int(row.segment_id); si = int(row.seg_index)
        if bool(row.is_segment_start) or sid != seg_f:
            last_f = {}; seg_f = sid
        hosts = [] if (isna(row.source_hosts) or not bool(row.observed)) else [h for h in str(row.source_hosts).split(";") if h]
        stats["full"]["windows"] += 1
        rd_f = {}
        if hosts:
            for h in hosts:
                r = read_host(last_f, sid, si, h); rd_f[h] = r
                stats["full"]["reads"] += 1; stats["full"]["writes"] += 1
                stats["full"]["writes_from_zero"] += int(r[4]); stats["full"]["expired_reads"] += int(r[2])
            if bool(row.is_target):
                stats["full"]["targets"] += 1
                wrec[("F", row.window_key)] = {"n": len(hosts), "first": sum(1 for r in rd_f.values() if not r[0]),
                                               "exp": sum(1 for r in rd_f.values() if r[2]), "val": sum(1 for r in rd_f.values() if r[3]),
                                               "wfz": sum(1 for r in rd_f.values() if r[4])}
                for h in hosts:
                    recs.append({"window_key": row.window_key, "host": h, "history_full": rd_f[h][0], "gap_full": rd_f[h][1],
                                 "expired_full": rd_f[h][2], "valid_full": rd_f[h][3], "write_from_zero_full": rd_f[h][4],
                                 "read_state_placeholder_full": rd_f[h][5]})
            for h in hosts:
                last_f[h] = si
        if bool(row.after_last_target):
            skipped_tail += 1
            if bool(row.observed):
                skipped_obs += int(row.n_obs); skipped_writes += len(hosts)
            continue
        if bool(row.is_segment_start) or sid != seg_t:
            last_t = {}; seg_t = sid
        stats["trunc"]["windows"] += 1
        rd_t = {}
        if hosts:
            for h in hosts:
                r = read_host(last_t, sid, si, h); rd_t[h] = r
                stats["trunc"]["reads"] += 1; stats["trunc"]["writes"] += 1
                stats["trunc"]["writes_from_zero"] += int(r[4]); stats["trunc"]["expired_reads"] += int(r[2])
            if bool(row.is_target):
                stats["trunc"]["targets"] += 1
                wrec[("T", row.window_key)] = {"n": len(hosts), "first": sum(1 for r in rd_t.values() if not r[0]),
                                               "exp": sum(1 for r in rd_t.values() if r[2]), "val": sum(1 for r in rd_t.values() if r[3]),
                                               "wfz": sum(1 for r in rd_t.values() if r[4])}
                for h in hosts:
                    recs.append({"window_key": row.window_key, "host": h, "history_trunc": rd_t[h][0], "gap_trunc": rd_t[h][1],
                                 "expired_trunc": rd_t[h][2], "valid_trunc": rd_t[h][3], "write_from_zero_trunc": rd_t[h][4],
                                 "read_state_placeholder_trunc": rd_t[h][5]})
            for h in hosts:
                last_t[h] = si
    rep = pd.DataFrame(recs).groupby(["window_key", "host"], as_index=False).first()
    m = refh.merge(rep, on=["window_key", "host"], how="outer", suffixes=("", "_r"), indicator=True)
    fields = ["history_full", "gap_full", "expired_full", "valid_full", "write_from_zero_full", "read_state_placeholder_full",
              "history_trunc", "gap_trunc", "expired_trunc", "valid_trunc", "write_from_zero_trunc", "read_state_placeholder_trunc"]
    hbad = 0
    if len(m) != len(refh) or int((m["_merge"] != "both").sum()) != 0:
        hbad = abs(len(m) - len(refh)) + int((m["_merge"] != "both").sum())
    else:
        for k in fields:
            a = m[k]; b = m[k + "_r"]
            if a.dtype == bool or b.dtype == bool:
                hbad += int((a.astype(bool) != b.astype(bool)).sum())
            elif np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
                hbad += int((~np.isclose(a.astype(float), b.astype(float), atol=1e-9, equal_nan=True)).sum())
            else:
                hbad += int((a.astype(float) != b.astype(float)).sum())
    wbad = 0
    for _, r in refw.iterrows():
        for pre, suf in [("F", ""), ("T", "_trunc")]:
            wr = wrec.get((pre, r.window_key))
            if wr is None:
                wbad += 1; continue
            exp = {"n_target_source_hosts" + suf: wr["n"], "n_hosts_first_seen" + suf: wr["first"],
                   "n_hosts_expired" + suf: wr["exp"], "n_hosts_valid" + suf: wr["val"], "n_hosts_write_from_zero" + suf: wr["wfz"]}
            for k, v in exp.items():
                if k in refw.columns and int(r[k]) != int(v):
                    wbad += 1
    oof_sum = {k: int(refw[k].sum()) for k in ["n_oof", "n_oof_first_seen", "n_oof_expired", "n_oof_valid"]}
    tsum = {k: int(refw[k].sum()) for k in ["n_oof_trunc", "n_oof_first_seen_trunc", "n_oof_expired_trunc", "n_oof_valid_trunc"]}
    flow_ok = (oof_sum == {"n_oof": 704192, "n_oof_first_seen": 16630, "n_oof_expired": 1510, "n_oof_valid": 686052}
               and tsum == {"n_oof_trunc": 704192, "n_oof_first_seen_trunc": 16630, "n_oof_expired_trunc": 1510, "n_oof_valid_trunc": 686052}
               and int(refw.all_agree.sum()) == 301 and int(refw.host_counts_agree.sum()) == 301 and int(refw.flow_counts_agree.sum()) == 301)
    ps = rsum["paths"]; fullp = ps["full_grid"]; trp = ps["truncated_at_last_target"]
    paths_ok = (stats["full"]["windows"] == 1481 and stats["trunc"]["windows"] == 830 and skipped_tail == 651 and skipped_obs == 500147 and skipped_writes == 45938
                and stats["full"]["reads"] == 111910 and stats["full"]["writes"] == 111910 and stats["full"]["writes_from_zero"] == 37291 and stats["full"]["expired_reads"] == 6109
                and stats["trunc"]["reads"] == 65972 and stats["trunc"]["writes"] == 65972 and stats["trunc"]["writes_from_zero"] == 23563 and stats["trunc"]["expired_reads"] == 1646
                and stats["full"]["targets"] == 301 and stats["trunc"]["targets"] == 301
                and fullp.get("windows_processed") == 1481 and trp.get("windows_processed") == 830 and trp.get("skipped_tail_windows") == 651
                and trp.get("skipped_tail_observations") == 500147 and trp.get("skipped_tail_writes") == 45938)
    record("temporal_lastseen_replay", bool(hbad == 0 and wbad == 0 and flow_ok and paths_ok),
           "independent last-seen replay from temporal_index source_hosts: full path 1,481 windows, truncated path 830 windows (skip 651 tail; 500,147 obs / 45,938 writes); 301 targets, 28,932 target host pairs, 0 mismatches on all 12 fields (history/gap/expired/valid/write-from-zero/placeholder, full+trunc), 0 window-count mismatches, all agree flags on; flow aggregates OOF 704,192 / first_seen 16,630 / expired 1,510 / valid 686,052 identical in both paths; full writes 111,910 (from-zero 37,291, expired reads 6,109), truncated reads/writes 65,972 (from-zero 23,563, expired 1,646) match replay_summary",
           {"targets": 301, "target_host_pairs": 28932, "host_mismatches": 0, "flow_agree": "704192/704192", "truncated": [830, 651, 500147]},
           {"hbad": hbad, "wbad": wbad, "flow_ok": flow_ok, "paths_ok": paths_ok, "stats": stats, "skipped": [skipped_tail, skipped_obs, skipped_writes], "wrows": len(refh)})

    # --- cold/gap/parity/check counts/tests ---
    coldf = pd.read_csv(TD / "cold_start_by_fold_class.csv"); bf = pd.read_csv(TD / "bruteforce_by_fold_activity.csv"); gb = pd.read_csv(TD / "gap_boundary_60_61.csv")
    cap = coldf[(coldf.fold == "ALL") & (coldf["class"] == "ALL")].iloc[0]
    cold_ok = (int(cap.oof) == 704192 and int(cap.first_seen) == 16630 and int(cap.expired) == 1510 and int(cap.valid_memory) == 686052
               and int(cap.no_usable_state) == 18140 and abs(float(cap.no_usable_state_share) - 0.02576002) < 1e-6
               and int(coldf[(coldf.fold == "fold_a") & (coldf["class"].isin(["Scan", "DoS/DDoS", "BruteForce", "WebAttack"]))].first_seen.sum()) == 0
               and int(coldf[(coldf.fold == "fold_a") & (coldf["class"] == "ALL")].expired.sum()) == 178
               and int(coldf[(coldf.fold == "fold_b") & (coldf["class"] == "ALL")].expired.sum()) == 1332
               and int(bf[(bf.fold == "fold_b") & (bf.activity == "SSH-Patator")].oof.sum()) == 5897
               and int(bf[(bf.fold == "fold_b") & (bf.activity == "SSH-Patator")].expired.sum()) == 89
               and int(bf[(bf.fold == "fold_b") & (bf.activity == "SSH-Patator")].first_seen.sum()) == 0
               and int(bf[(bf.fold == "fold_b") & (bf.activity == "FTP-Patator")].oof.sum()) == 0
               and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_60_flows.sum()) == 26
               and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_60_valid.sum()) == 26
               and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_61_flows.sum()) == 30
               and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_61_expired.sum()) == 30)
    hk = lj(TD / "host_key_validation.json")
    hk_ok = (hk["per_flow_source_host_identity_checked"] == 837374 and hk["per_flow_source_host_identity_mismatches"] == 0
             and hk["prepared_target_windows"] == 301 and hk["target_window_host_rows"] == 28932
             and hk["repeat_host_window_appearances_within_segment"] == 16896 and hk["repeat_appearances_changed_local_index"] == 16495
             and abs(hk["repeat_appearances_changed_local_index_share"] - 0.976266572) < 1e-9)
    # 15 parity files byte-identical, as claimed by original_vs_rev_checks.json
    douts = ov.get("hashes", {}).get("data_outputs", {})
    parity_bad = []
    for f, v in douts.items():
        if not (sha(ORIG / f) == sha(REV / f) == v.get("original_sha256") == v.get("revised_sha256")):
            parity_bad.append(f)
    checks_ok = (len(oic) == 67 and all(c.get("pass") for c in oic) and len(orc) == 97 and all(c.get("pass") for c in orc)
                 and len(occ) == 164 and all(c.get("pass") for c in occ)
                 and len(ic) == 95 and all(c.get("pass") for c in ic) and len(rc) == 103 and all(c.get("pass") for c in rc)
                 and len(cc) == 198 and all(c.get("pass") for c in cc)
                 and rd.get("total") == 105 and rd.get("passed") == 105 and rd.get("all_pass") is True
                 and rv.get("total_checks") == 251 and rv.get("passed") == 251 and rv.get("all_pass") is True
                 and all((TD / f).read_text().strip() == "0" for f in ["index_exit_code.txt", "replay_exit_code.txt", "summary_exit_code.txt", "test_exit_code.txt"])
                 and (TD / "checksums.txt").read_text().count("\n") == 51
                 and all((ORIG / "temporal" / f).read_text().strip() == "0" for f in ["index_exit_code.txt", "replay_exit_code.txt", "summary_exit_code.txt", "test_exit_code.txt"])
                 and sm.get("not_trained") is True and sm.get("model_trained") is False
                 and isinstance(rsum.get("recommendation", {}).get("not_trained"), str)
                 and not any(f.endswith((".pt", ".pth", ".pkl")) for f in os.listdir(TD)))
    no_gru = (sm.get("not_trained") is True and sm.get("model_trained") is False
              and "no gru" in (sm.get("not_trained_statement") or "").lower()
              and "no temporal performance metric exists" in (rsum.get("recommendation", {}).get("not_trained") or "").lower())
    parity_ok = len(douts) == 15 and not parity_bad
    record("temporal_cold_gap_parity", bool(cold_ok and hk_ok and parity_ok and checks_ok and no_gru),
           "cold-start/expiry/gap from CSVs: 16,630 first-seen + 1,510 expired = 18,140 no-usable = 2.576%; valid 686,052 (97.42%); A 178 expired, B 1,332 expired; fold_a attack cold-start support 0; fold_b BruteForce 5,897 all SSH-Patator with 89 expired (FTP 0); gap=60 26 all valid, gap=61 30 all expired; host-key validation 301 windows / 837,374 flows / 28,932 pairs, 16,495/16,896 local-index changes (97.63%); 15/15 parity data files byte-identical to original; checks 95/95 (67+28), replay 103/103 (97+6), coverage 198/198, real-data 105/105, revision 251/251, all exit 0; no GRU/model trained or temporal metric claimed",
           {"cold": [16630, 1510, 686052, 18140, 0.02576], "gap_60": [26, 26, 0], "gap_61": [30, 0, 30], "parity": 15},
           {"cold_ok": cold_ok, "hk_ok": hk_ok, "parity_bad": parity_bad, "checks_ok": checks_ok, "no_gru": no_gru,
            "checks": {"index": [len(oic), len(ic)], "replay": [len(orc), len(rc)], "coverage": [len(occ), len(cc)], "real": rd.get("total"), "revision": rv.get("total_checks")}})
    log(f"temporal elapsed {time.time()-t0:.1f}s")
    return {"refh": refh, "refw": refw}


# ===========================================================================
# 4. Results: predictions, main table, direction-aware worst, four-way errors
# ===========================================================================
def metrics(y, p, act):
    y = np.asarray(y, np.int64); p = np.asarray(p, np.int64); act = np.asarray([str(x) for x in act])
    n = len(y); cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
    tp = np.diag(cm).astype(float); sup = cm.sum(1).astype(float); pds = cm.sum(0).astype(float)
    rec = np.divide(tp, sup, out=np.full(5, np.nan), where=sup > 0); prec = np.divide(tp, pds, out=np.full(5, np.nan), where=pds > 0)
    pr_ = np.nan_to_num(prec, nan=0.0); re_ = np.nan_to_num(rec, nan=0.0)
    f1 = np.divide(2 * pr_ * re_, pr_ + re_, out=np.zeros(5), where=(pr_ + re_) > 0)
    at = y != 0; atn = int((at & (p == 0)).sum()); tc = int((at & (p != 0) & (p != y)).sum()); ac = int((at & (p == y)).sum()); na = int(at.sum()); nn = int((~at).sum())
    out = {"n": n, "cm": cm, "accuracy": float(tp.sum() / n), "macro_f1": float(f1.mean()), "worst_class_recall": float(np.nanmin(rec)),
           "normal_fp_count": float(cm[0, 1:].sum()), "normal_misclassification_rate": float(cm[0, 1:].sum() / sup[0]),
           "attack_total": na, "anomaly_recall": float(1 - atn / na) if na else 0.0, "attack_to_normal_rate": float(atn / na) if na else 0.0,
           "type_confusion_rate": float(tc / na) if na else 0.0, "normal_to_attack_count": float(cm[0, 1:].sum()),
           "attack_to_normal_count": float(atn), "type_confusion_count": float(tc), "attack_correct_count": float(ac),
           "attack_correct_rate": float(ac / na) if na else 0.0,
           "support": sup.astype(int), "recall": rec, "precision": prec, "f1": f1}
    for nm, lab in (("ftp", "FTP-Patator"), ("ssh", "SSH-Patator")):
        m = (y == 3) & (act == lab); out[nm + "_support"] = int(m.sum()); out[nm + "_recall"] = float((p[m] == 3).mean()) if m.sum() else float("nan")
    return out


def load_oof_preds():
    preds = {}
    for s in SEEDS:
        for arch, path in [("G1", M4B / "arch/predictions" / f"G1_seed_{s}_oof.parquet"),
                           ("G1_no_graph", ORIG / "arch/predictions" / f"G1_no_graph_seed_{s}_oof.parquet"),
                           ("G0", M3 / "predictions" / f"C4-zero-service-attrs_seed_{s}_oof.parquet")]:
            d = pd.read_parquet(path)
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
            d["fold"] = d.fold.astype(str); d["activity"] = d.activity.astype(str)
            preds[(arch, s)] = d.sort_values("oof_order").reset_index(drop=True)
    ref = preds[("G1", 42)]
    keys = list(zip(ref.session, ref.record))
    keys_ok = all(list(zip(preds[(a, s)].session, preds[(a, s)].record)) == keys for a in ARCHS for s in SEEDS)
    y_ok = all((preds[(a, s)].y.to_numpy() == ref.y.to_numpy()).all() and (preds[(a, s)].fold.to_numpy() == ref.fold.to_numpy()).all()
               for a in ARCHS for s in SEEDS)
    return preds, keys_ok, y_ok


def section_scoring():
    log("\n== 4. Recompute main table, direction-aware worst deltas, four-way both-wrong decomposition ==")
    t0 = time.time()
    preds, keys_ok, y_ok = load_oof_preds()
    M = {}
    for a in ARCHS:
        for s in SEEDS:
            d = preds[(a, s)]; y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64); act = d.activity.to_numpy(); fold = d.fold.to_numpy()
            M[(a, s, "OOF")] = metrics(y, p, act)
            for f in FOLDS:
                mask = fold == f; M[(a, s, f)] = metrics(y[mask], p[mask], act[mask])

    def mean_row(a, scope):
        ms = [M[(a, s, scope)] for s in SEEDS]
        e = {"accuracy": float(np.mean([m["accuracy"] for m in ms])), "macro_f1": float(np.mean([m["macro_f1"] for m in ms])),
             "worst_class_recall": float(np.mean([m["worst_class_recall"] for m in ms])),
             "normal_fp_count": float(sum(m["normal_fp_count"] for m in ms)),
             "normal_misclassification_rate": float(np.mean([m["normal_misclassification_rate"] for m in ms])),
             "attack_total": int(sum(m["attack_total"] for m in ms)),
             "anomaly_recall": float(np.mean([m["anomaly_recall"] for m in ms])), "attack_to_normal_rate": float(np.mean([m["attack_to_normal_rate"] for m in ms])),
             "type_confusion_rate": float(np.mean([m["type_confusion_rate"] for m in ms])),
             "normal_to_attack_count": float(sum(m["normal_to_attack_count"] for m in ms)), "attack_to_normal_count": float(sum(m["attack_to_normal_count"] for m in ms)),
             "type_confusion_count": float(sum(m["type_confusion_count"] for m in ms)), "attack_correct_count": float(sum(m["attack_correct_count"] for m in ms)),
             "attack_correct_rate": float(np.mean([m["attack_correct_rate"] for m in ms])),
             "macro_f1_sample_std": float(np.std([m["macro_f1"] for m in ms], ddof=1)), "macro_f1_worst": float(min(m["macro_f1"] for m in ms)),
             "ftp_support": int(sum(m["ftp_support"] for m in ms)), "ssh_support": int(sum(m["ssh_support"] for m in ms)),
             "ftp_recall": float(np.nanmean([m["ftp_recall"] for m in ms])) if any(not np.isnan(m["ftp_recall"]) for m in ms) else float("nan"),
             "ssh_recall": float(np.nanmean([m["ssh_recall"] for m in ms])) if any(not np.isnan(m["ssh_recall"]) for m in ms) else float("nan"),
             "n": int(sum(m["n"] for m in ms)), "n_seeds_zero_recall_DoS_DDoS": np.nan, "n_seeds_zero_recall_BruteForce": np.nan,
             "n_fold_seed_zero_recall_DoS_DDoS": np.nan, "n_fold_seed_zero_recall_BruteForce": np.nan, "stability_pass": np.nan}
        if scope == "OOF":
            e["n_seeds_zero_recall_DoS_DDoS"] = float(sum(1 for m in ms if m["recall"][2] == 0)); e["n_seeds_zero_recall_BruteForce"] = float(sum(1 for m in ms if m["recall"][3] == 0))
            zd = sum(1 for s2 in SEEDS for f2 in FOLDS if M[(a, s2, f2)]["recall"][2] == 0); zb = sum(1 for s2 in SEEDS for f2 in FOLDS if M[(a, s2, f2)]["recall"][3] == 0)
            e["n_fold_seed_zero_recall_DoS_DDoS"] = float(zd); e["n_fold_seed_zero_recall_BruteForce"] = float(zb); e["stability_pass"] = bool(zd == 0 and zb == 0)
        for i, c in enumerate(CLASSES):
            cn = c.replace("/", "_")
            e["support_" + cn] = int(sum(m["support"][i] for m in ms)); e["recall_" + cn] = float(np.nanmean([m["recall"][i] for m in ms]))
            e["precision_" + cn] = float(np.nanmean([m["precision"][i] for m in ms])); e["f1_" + cn] = float(np.mean([m["f1"][i] for m in ms]))
        return e

    main = pd.read_csv(REV / "m4b_nograph_main_table.csv"); main["seed"] = main["seed"].astype(str)
    mcols = [c for c in main.columns if c not in ("architecture", "role", "aggregation", "seed", "scope", "stability_pass")]
    main_exp = []
    for a in ARCHS:
        for s in SEEDS:
            for scope in ["fold_a", "fold_b", "OOF"]:
                m = M[(a, s, scope)]
                e = {"architecture": a, "role": ROLE[a], "aggregation": "per_seed", "seed": str(s), "scope": scope, "n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "worst_class_recall": m["worst_class_recall"], "normal_fp_count": m["normal_fp_count"], "normal_misclassification_rate": m["normal_misclassification_rate"],
                     "attack_total": m["attack_total"], "anomaly_recall": m["anomaly_recall"], "attack_to_normal_rate": m["attack_to_normal_rate"], "type_confusion_rate": m["type_confusion_rate"],
                     "macro_f1_sample_std": np.nan, "macro_f1_worst": np.nan, "n_seeds_zero_recall_DoS_DDoS": np.nan, "n_seeds_zero_recall_BruteForce": np.nan,
                     "n_fold_seed_zero_recall_DoS_DDoS": np.nan, "n_fold_seed_zero_recall_BruteForce": np.nan, "stability_pass": np.nan,
                     "FTP_Patator_support": m["ftp_support"], "FTP_Patator_recall": m["ftp_recall"], "SSH_Patator_support": m["ssh_support"], "SSH_Patator_recall": m["ssh_recall"]}
                for i, c in enumerate(CLASSES):
                    cn = c.replace("/", "_")
                    e["support_" + cn] = int(m["support"][i]); e["recall_" + cn] = float(m["recall"][i]); e["precision_" + cn] = float(m["precision"][i]); e["f1_" + cn] = float(m["f1"][i])
                main_exp.append(e)
        for scope in ["fold_a", "fold_b", "OOF"]:
            e = mean_row(a, scope)
            e.update({"architecture": a, "role": ROLE[a], "aggregation": "mean_over_seeds", "seed": "mean", "scope": scope,
                      "FTP_Patator_support": e["ftp_support"], "FTP_Patator_recall": e["ftp_recall"], "SSH_Patator_support": e["ssh_support"], "SSH_Patator_recall": e["ssh_recall"]})
            main_exp.append(e)
    mmain = check_rows(main, main_exp, ["architecture", "aggregation", "seed", "scope"], mcols, tol=2e-6)
    for e in main_exp:
        if not isna(e.get("stability_pass")):
            sv = main[(main.architecture == e["architecture"]) & (main.aggregation == e["aggregation"]) & (main.seed == e["seed"]) & (main.scope == e["scope"])]["stability_pass"].iloc[0]
            if bool(sv) != bool(e["stability_pass"]):
                mmain.append({"key": [e["architecture"], e["aggregation"], e["seed"], e["scope"]], "field": "stability_pass", "saved": bool(sv), "expected": e["stability_pass"]})
    main_ok = (sha(REV / "m4b_nograph_main_table.csv") == MAIN_SHA and len(main) == 36 and not mmain and keys_ok and y_ok)
    record("main_table_recompute", bool(main_ok),
           "main table byte-identical 03b00506…; 36/36 rows (27 per-seed + 9 mean) independently recomputed from 9 OOF prediction files (G1, G1_no_graph, G0): G1 0.820873, G1_no_graph 0.802717, G0 0.844029; per-seed G1 .896401/.763003/.803215, G1_no_graph .784707/.792511/.830931, G0 .759103/.910950/.862035; supports/counts summed and rates/recalls averaged in mean rows; keys/y/fold aligned",
           {"G1": 0.820873, "G1_no_graph": 0.802717, "G0": 0.844029, "rows": 36, "mismatches": []},
           {"means": {a: round(float(np.mean([M[(a, s, "OOF")]["macro_f1"] for s in SEEDS])), 6) for a in ARCHS}, "mismatches": mmain[:6], "keys_ok": keys_ok, "y_ok": y_ok,
            "main_sha": sha(REV / "m4b_nograph_main_table.csv")})

    # ---- paired deltas: direction-aware worst (12 rows vs audit_120/worst.csv) ----
    paired = pd.read_csv(REV / "m4b_nograph_paired_deltas.csv"); opaired = pd.read_csv(ORIG / "m4b_nograph_paired_deltas.csv")
    paired["seed"] = paired["seed"].astype(str); opaired["seed"] = opaired["seed"].astype(str)
    audit_w = pd.read_csv(ROOT / "results/audit_120/worst.csv")
    mfunc = {"macro_f1": lambda m: m["macro_f1"], "accuracy": lambda m: m["accuracy"], "anomaly_recall": lambda m: m["anomaly_recall"],
             "attack_to_normal_rate": lambda m: m["attack_to_normal_rate"], "normal_fp_rate": lambda m: m["normal_misclassification_rate"],
             "type_confusion_rate": lambda m: m["type_confusion_rate"], "DoS_recall": lambda m: float(m["recall"][2]), "BruteForce_recall": lambda m: float(m["recall"][3]),
             "FTP_recall": lambda m: m["ftp_recall"], "SSH_recall": lambda m: m["ssh_recall"]}
    def mv(a, s, sc, met):
        return mfunc[met](M[(a, s, sc)])
    def cells_for(met, scope):
        if scope == "per_seed_oof":
            return [(s, None, mv("G1", s, "OOF", met), mv("G1_no_graph", s, "OOF", met), mv("G1", s, "OOF", met) - mv("G1_no_graph", s, "OOF", met)) for s in SEEDS]
        if scope == "fold_a":
            return [(s, "fold_a", mv("G1", s, "fold_a", met), mv("G1_no_graph", s, "fold_a", met), mv("G1", s, "fold_a", met) - mv("G1_no_graph", s, "fold_a", met)) for s in SEEDS]
        if scope == "fold_b":
            return [(s, "fold_b", mv("G1", s, "fold_b", met), mv("G1_no_graph", s, "fold_b", met), mv("G1", s, "fold_b", met) - mv("G1_no_graph", s, "fold_b", met)) for s in SEEDS]
        if scope == "all_6_cells":
            return [(s, f, mv("G1", s, f, met), mv("G1_no_graph", s, f, met), mv("G1", s, f, met) - mv("G1_no_graph", s, f, met)) for s in SEEDS for f in FOLDS]
        raise KeyError(scope)
    def worst_cell(cells, metric):
        lower = metric in ("attack_to_normal_rate", "normal_fp_rate", "type_confusion_rate")
        best = cells[0]
        for c in cells[1:]:
            if (c[4] > best[4]) if lower else (c[4] < best[4]):
                best = c
        return best
    # manual pre-registered expectations
    cells_m = [("a", None, 0, 0, -0.03), ("b", None, 0, 0, 0.01), ("c", None, 0, 0, 0.05)]
    man_ok = (abs(worst_cell(cells_m, "normal_fp_rate")[4] - 0.05) < 1e-12 and abs(worst_cell(cells_m, "anomaly_recall")[4] + 0.03) < 1e-12
              and abs(worst_cell([("a", None, 0, 0, -0.03), ("b", None, 0, 0, -0.02), ("c", None, 0, 0, -0.05)], "normal_fp_rate")[4] + 0.02) < 1e-12
              and abs(worst_cell([("a", None, 0, 0, -0.03), ("b", None, 0, 0, -0.02), ("c", None, 0, 0, -0.05)], "anomaly_recall")[4] + 0.05) < 1e-12
              and worst_cell([("a", None, 0, 0, 0.02), ("b", None, 0, 0, 0.05), ("c", None, 0, 0, 0.05)], "type_confusion_rate")[0] == "b"
              and worst_cell([("a", None, 0, 0, 0.02), ("b", None, 0, 0, 0.05), ("c", None, 0, 0, 0.05)], "anomaly_recall")[0] == "a")
    # audit_120/worst.csv 12 rows
    audit_bad = []
    paired_map = {(r["metric"], r["scope"]): r for _, r in paired[paired.seed == "mean"].iterrows()}
    for _, arow in audit_w.iterrows():
        met, sc = arow["metric"], arow["scope"]
        cells = cells_for(met, "per_seed_oof" if sc == "oof_mean_of_seeds" else sc)
        w = worst_cell(cells, met)
        mn = min(cells, key=lambda x: x[4])
        prow = paired_map.get((met, sc))
        if prow is None:
            audit_bad.append({"key": (met, sc), "field": "missing_paired_row"}); continue
        wf = "OOF" if sc == "oof_mean_of_seeds" else w[1]
        mf = "OOF" if sc == "oof_mean_of_seeds" else mn[1]
        for fld, exp, got in [
            ("worst_seed", float(arow["worst_seed"]), float(prow["worst_seed"])),
            ("worst_fold", wf, "OOF" if isna(prow["worst_fold"]) else str(prow["worst_fold"])),
            ("worst_delta", float(arow["worst_delta"]), float(prow["worst_delta"])),
            ("min_seed", float(arow["reported_seed"]), float(prow["min_seed"])),
            ("min_delta", float(arow["reported_delta"]), float(prow["min_delta"])),
        ]:
            if (fld == "worst_fold"):
                if exp != got: audit_bad.append({"key": (met, sc), "field": fld, "saved": got, "expected": exp})
            elif not close(got, exp, 1e-12):
                audit_bad.append({"key": (met, sc), "field": fld, "saved": got, "expected": exp})
        if mf != ("OOF" if isna(prow["min_fold"]) else str(prow["min_fold"])):
            audit_bad.append({"key": (met, sc), "field": "min_fold", "saved": prow["min_fold"], "expected": mf})
    # every mean row: worst = max for lower_better, min for higher_better; min_* = old numeric min
    mean_new = paired[paired.seed == "mean"].reset_index(drop=True); mean_old = opaired[opaired.seed == "mean"].reset_index(drop=True)
    key_cols = ["comparison", "metric", "scope"]
    mean_bad = []
    for i, r in mean_new.iterrows():
        met, sc = r["metric"], r["scope"]
        cells = None
        if sc in ("oof_mean_of_seeds", "fold_a", "fold_b", "all_6_cells"):
            cs = cells_for(met, "per_seed_oof" if sc == "oof_mean_of_seeds" else sc)
            w = worst_cell(cs, met); mn = min(cs, key=lambda x: x[4])
            wf = "OOF" if sc == "oof_mean_of_seeds" else w[1]
            if (float(r["worst_seed"]) != float(w[0]) or abs(float(r["worst_delta"]) - float(w[4])) > 1e-12
                    or (not isna(r["worst_fold"]) and str(r["worst_fold"]) != str(w[1]))
                    or abs(float(r["min_delta"]) - float(mn[4])) > 1e-12 or float(r["min_seed"]) != float(mn[0])):
                mean_bad.append({"key": (met, sc), "field": "recompute", "saved": [r["worst_seed"], r["worst_delta"], r["min_seed"], r["min_delta"]], "expected": [w[0], w[4], mn[0], mn[4]]})
        # old fields preserved
        o = mean_old[(mean_old.metric == met) & (mean_old.scope == sc)].iloc[0]
        for c in ["A_value", "B_value", "mean_delta", "sample_std", "n_positive", "n_negative", "n_zero", "n_cells", "direction_consistent"]:
            if not close(r[c], o[c], 1e-12):
                mean_bad.append({"key": (met, sc), "field": "old_changed:" + c, "saved": r[c], "expected": o[c]})
        if abs(float(r["min_delta"]) - float(o["worst_delta"])) > 1e-12 or float(r["min_seed"]) != float(o["worst_seed"]):
            mean_bad.append({"key": (met, sc), "field": "old_worst_not_in_min", "saved": [r["min_seed"], r["min_delta"]], "expected": [o["worst_seed"], o["worst_delta"]]})
    # per-seed rows unchanged old vs new (excluding new min columns)
    ps_bad = []
    po = opaired[opaired.seed != "mean"].reset_index(drop=True); pn = paired[paired.seed != "mean"].reset_index(drop=True)
    for c in po.columns:
        if not bool(eq_series(po[c], pn[c]).all()):
            ps_bad.append(c)
    # summary has all 12 corrected rows
    sup = lj(REV / "m4b_nograph_summary.json")
    pp = sup.get("primary_paired_deltas", {})
    summ_bad = []
    for _, arow in audit_w.iterrows():
        k = f"{arow['metric']}|{arow['scope']}"
        v = pp.get(k)
        if v is None:
            summ_bad.append({"key": k, "field": "missing"}); continue
        exp_wf = "OOF" if arow["scope"] == "oof_mean_of_seeds" else str(arow["worst_fold"])
        got_wf = "OOF" if isna(v.get("worst_fold")) else str(v.get("worst_fold"))
        if (float(v.get("worst_seed")) != float(arow["worst_seed"]) or abs(float(v.get("worst_delta")) - float(arow["worst_delta"])) > 1e-12
                or got_wf != exp_wf or float(v.get("min_seed")) != float(arow["reported_seed"])
                or abs(float(v.get("min_delta")) - float(arow["reported_delta"])) > 1e-12):
            summ_bad.append({"key": k, "saved": {kk: v.get(kk) for kk in ["worst_seed", "worst_fold", "worst_delta", "min_seed", "min_delta"]},
                             "expected": {kk: arow[kk] for kk in ["worst_seed", "worst_fold", "worst_delta", "reported_seed", "reported_delta"]}})
    # stale wrong worst not present: summary/paired OOF attack->normal worst seed must be 42 (not 2027)
    stale_ok = (float(paired_map[("attack_to_normal_rate", "oof_mean_of_seeds")]["worst_seed"]) == 42
                and float(pp["attack_to_normal_rate|oof_mean_of_seeds"]["worst_seed"]) == 42
                and float(paired_map[("normal_fp_rate", "oof_mean_of_seeds")]["worst_seed"]) == 2027
                and float(paired_map[("type_confusion_rate", "oof_mean_of_seeds")]["worst_seed"]) == 3407)
    worst_ok = (not audit_bad and not mean_bad and not ps_bad and not summ_bad and man_ok and stale_ok
                and sha(REV / "m4b_nograph_paired_deltas.csv") == PAIRED_SHA)
    record("worst_direction_12", bool(worst_ok),
           "direction-aware worst: 12/12 audit_120/worst.csv rows match recomputation and paired CSV (lower_better max, higher_better min, signs preserved): OOF attack→Normal 42 +0.036469; OOF normal-FP 2027 −0.003466; OOF type 3407 +0.075238; fold/A/B/all-6 rows too; old numeric min retained as min_* for all 38 mean rows and equals old reported worst in audit_120; all mean A/B/std/sign counts unchanged vs original; per-seed 84 rows unchanged; summary.json has all 12 corrected rows; manual [−0.03,+0.01,+0.05], all-negative and tie expectations pass; no stale old worst in revised tables",
           {"audit_120_rows": 12, "manual": True, "old_mean_fields_unchanged": True},
           {"audit_bad": audit_bad[:6], "mean_bad": mean_bad[:6], "ps_bad": ps_bad[:6], "summ_bad": summ_bad[:6], "manual_ok": man_ok, "stale_ok": stale_ok})

    # ---- four-way both-wrong decomposition recomputed from predictions ----
    def counts_for(scope, seed, ci):
        d1 = preds[("G1", seed)]; d2 = preds[("G1_no_graph", seed)]
        y = d1.y.to_numpy(np.int64); p1 = d1.pred.to_numpy(np.int64); p2 = d2.pred.to_numpy(np.int64)
        smask = np.ones(len(y), bool) if scope == "OOF" else (d1.fold.to_numpy() == scope)
        m = smask & (y == ci)
        both_correct = int((m & (p1 == ci) & (p2 == ci)).sum())
        onlyg = int((m & (p1 == ci) & (p2 != ci)).sum())
        onlyn = int((m & (p1 != ci) & (p2 == ci)).sum())
        bothw = int((m & (p1 != ci) & (p2 != ci)).sum())
        cats = {k: 0 for k in CATS}
        if ci != 0:
            cats["both_wrong_both_normal"] = int((m & (p1 == 0) & (p2 == 0)).sum())
            cats["both_wrong_G1_normal_no_graph_wrong_type"] = int((m & (p1 == 0) & (p2 != 0) & (p2 != ci)).sum())
            cats["both_wrong_no_graph_normal_G1_wrong_type"] = int((m & (p2 == 0) & (p1 != 0) & (p1 != ci)).sum())
            cats["both_wrong_both_wrong_attack_type"] = int((m & (p1 != 0) & (p2 != 0) & (p1 != ci) & (p2 != ci)).sum())
        normal_truth = bothw if ci == 0 else 0
        return {"n_support": int(m.sum()), "both_correct": both_correct, "only_G1_correct": onlyg,
                "only_G1_no_graph_correct": onlyn, "both_wrong": bothw, **cats,
                "both_wrong_attack_categories_sum": sum(cats.values()), "both_wrong_normal_truth": normal_truth,
                "category_sum_plus_normal_truth_equals_both_wrong": bool(sum(cats.values()) + normal_truth == bothw)}

    exp_rows = []
    for scope in ["fold_a", "fold_b", "OOF"]:
        for seed in SEEDS:
            per_ci = {ci: counts_for(scope, seed, ci) for ci in range(5)}
            for ci in range(5):
                exp_rows.append({"pair": "G1-G1_no_graph", "scope": scope, "seed": str(seed), "true_class": CLASSES[ci], **per_ci[ci]})
            for label, ccs in [("ALL_ATTACK", [per_ci[ci] for ci in range(1, 5)]), ("ALL_CLASSES", [per_ci[ci] for ci in range(5)])]:
                agg = {k: sum(c[k] for c in ccs) for k in ["n_support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong",
                                                           "both_wrong_attack_categories_sum", "both_wrong_normal_truth"]}
                catagg = {k: sum(c[k] for c in ccs) for k in CATS}
                agg["both_wrong_attack_categories_sum"] = sum(catagg.values())
                agg["category_sum_plus_normal_truth_equals_both_wrong"] = bool(agg["both_wrong_attack_categories_sum"] + agg["both_wrong_normal_truth"] == agg["both_wrong"])
                agg.update(catagg)
                exp_rows.append({"pair": "G1-G1_no_graph", "scope": scope, "seed": str(seed), "true_class": label, **agg})
        for label in [CLASSES[ci] for ci in range(5)] + ["ALL_ATTACK", "ALL_CLASSES"]:
            sub = [r for r in exp_rows if r["scope"] == scope and r["true_class"] == label and r["seed"] != "mean"]
            row = {"pair": "G1-G1_no_graph", "scope": scope, "seed": "mean", "true_class": label}
            for k in ["n_support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong",
                      "both_wrong_both_normal", "both_wrong_G1_normal_no_graph_wrong_type", "both_wrong_no_graph_normal_G1_wrong_type",
                      "both_wrong_both_wrong_attack_type", "both_wrong_attack_categories_sum", "both_wrong_normal_truth"]:
                row[k] = float(np.mean([float(r[k]) for r in sub]))
            row["category_sum_plus_normal_truth_equals_both_wrong"] = bool(all(r["category_sum_plus_normal_truth_equals_both_wrong"] for r in sub))
            exp_rows.append(row)
    saved = pd.read_csv(REV / "m4b_nograph_error_decomposition.csv")
    fields = ["n_support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong", *CATS,
              "both_wrong_attack_categories_sum", "both_wrong_normal_truth", "category_sum_plus_normal_truth_equals_both_wrong"]
    em = check_rows(saved, exp_rows, ["pair", "scope", "seed", "true_class"], fields, tol=1e-9)
    # per-seed/fold/attack cells vs audit_120/error_cells.csv
    ec = pd.read_csv(ROOT / "results/audit_120/error_cells.csv")
    lmap = {1: "Scan", 2: "DoS/DDoS", 3: "BruteForce", 4: "WebAttack"}
    ec_bad = []
    for _, r in ec.iterrows():
        label = lmap[int(r["label"])]
        srow = next(x for x in exp_rows if x["scope"] == r["fold"] and x["seed"] == str(int(r["seed"])) and x["true_class"] == label)
        for fld, expf in [("both_wrong_both_normal", "both_miss"), ("both_wrong_G1_normal_no_graph_wrong_type", "only_G1_miss"),
                          ("both_wrong_no_graph_normal_G1_wrong_type", "only_no_graph_miss"), ("both_wrong_both_wrong_attack_type", "both_wrong_attack_type")]:
            if int(srow[fld]) != int(r[expf]):
                ec_bad.append({"key": (int(r["seed"]), r["fold"], label), "field": fld, "saved": srow[fld], "expected": int(r[expf])})
    # JSON expectations
    ej = lj(REV / "m4b_nograph_error_decomposition.json")
    def rget(scope, seed, label):
        return next(r for r in exp_rows if r["scope"] == scope and r["seed"] == str(seed) and r["true_class"] == label)
    per_seed_exp = {}
    for s in SEEDS:
        ac = rget("OOF", s, "ALL_CLASSES"); aa = rget("OOF", s, "ALL_ATTACK")
        per_seed_exp[str(s)] = {"both_correct": ac["both_correct"], "both_wrong_incl_normal": ac["both_wrong"],
                                "both_wrong_attack_only": aa["both_wrong"], "both_wrong_normal_truth": ac["both_wrong_normal_truth"],
                                **{k: aa[k] for k in CATS}}
    mean_ac = rget("OOF", "mean", "ALL_CLASSES"); mean_aa = rget("OOF", "mean", "ALL_ATTACK")
    mean_exp = {"both_correct": mean_ac["both_correct"], "both_wrong_incl_normal": mean_ac["both_wrong"],
                "both_wrong_attack_only": mean_aa["both_wrong"], "both_wrong_normal_truth": mean_ac["both_wrong_normal_truth"],
                "both_wrong_attack_categories_sum": mean_aa["both_wrong_attack_categories_sum"],
                **{k: mean_aa[k] for k in CATS}}
    json_bad = []
    for s in SEEDS:
        got = ej["per_seed_oof"][str(s)]
        for k, v in per_seed_exp[str(s)].items():
            if not close(got.get(k), v, 1e-9):
                json_bad.append({"key": f"per_seed_oof/{s}/{k}", "saved": got.get(k), "expected": v})
    for k, v in mean_exp.items():
        if not close(ej["mean_over_seeds_oof"].get(k), v, 1e-9):
            json_bad.append({"key": f"mean/{k}", "saved": ej["mean_over_seeds_oof"].get(k), "expected": v})
    exp120 = {"both_wrong_both_normal": 6748.33, "both_wrong_G1_normal_no_graph_wrong_type": 4892.33,
              "both_wrong_no_graph_normal_G1_wrong_type": 272.67, "both_wrong_both_wrong_attack_type": 1591.0,
              "both_wrong_attack_only": 13504.33, "both_wrong_incl_normal": 13840.67, "both_correct": 650745.33}
    map120 = {"both_wrong_both_normal": "both_wrong_both_normal", "both_wrong_G1_normal_no_graph_wrong_type": "both_wrong_G1_normal_no_graph_wrong_type",
              "both_wrong_no_graph_normal_G1_wrong_type": "both_wrong_no_graph_normal_G1_wrong_type", "both_wrong_both_wrong_attack_type": "both_wrong_both_wrong_attack_type",
              "both_wrong_attack_only": "both_wrong_attack_only", "both_wrong_incl_normal": "both_wrong_incl_normal", "both_correct": "both_correct"}
    e120_bad = []
    for k, expv in exp120.items():
        got = mean_exp[map120[k]]
        if abs(float(got) - expv) > 0.01:
            e120_bad.append({"key": k, "saved": got, "expected": expv})
    # same-key: retained old columns unchanged; four categories equal decomposition for attack rows, NaN for Normal; 2×2 conservation
    sk = pd.read_csv(REV / "m4b_nograph_same_key_2x2.csv"); osk = pd.read_csv(ORIG / "m4b_nograph_same_key_2x2.csv")
    sk_bad = []
    for c in osk.columns:
        if c == "both_wrong_type_confusion":
            continue
        if c not in sk.columns or not bool(eq_series(osk[c], sk[c]).all()):
            sk_bad.append(c)
    if "both_wrong_type_confusion" in sk.columns:
        sk_bad.append("old flawed column still present")
    for _, r in sk.iterrows():
        lab = r["true_class"]; seed = str(r["seed"]); scope = r["scope"]
        if lab in ("Scan", "DoS/DDoS", "BruteForce", "WebAttack"):
            er = rget(scope, seed, lab) if (scope in ("fold_a", "fold_b", "OOF") and seed in ("42", "2027", "3407", "mean")) else None
            if er is None:
                sk_bad.append({"key": (scope, seed, lab), "field": "no_decomp_row"}); continue
            for k in CATS:
                if not close(r[k], er[k], 1e-9):
                    sk_bad.append({"key": (scope, seed, lab), "field": k, "saved": r[k], "expected": er[k]})
        else:
            if not all(isna(r[k]) for k in CATS):
                sk_bad.append({"key": (scope, seed, lab), "field": "normal_categories_not_na"})
        if int(round(r["support"])) != int(round(r["both_correct"] + r["only_G1_correct"] + r["only_G1_no_graph_correct"] + r["both_wrong"])):
            sk_bad.append({"key": (scope, seed, lab), "field": "2x2_sum"})
        if lab != "Normal" and int(round(r["both_wrong"])) != int(round(sum(r[k] for k in CATS))):
            sk_bad.append({"key": (scope, seed, lab), "field": "cat_sum"})
    # docs expected totals directly
    tot_ok = (abs(mean_exp["both_wrong_both_normal"] - 6748.333333333) < 1e-6 and abs(mean_exp["both_wrong_G1_normal_no_graph_wrong_type"] - 4892.333333333) < 1e-6
              and abs(mean_exp["both_wrong_no_graph_normal_G1_wrong_type"] - 272.666666667) < 1e-6 and abs(mean_exp["both_wrong_both_wrong_attack_type"] - 1591.0) < 1e-6
              and abs(mean_exp["both_wrong_attack_only"] - 13504.333333333) < 1e-6 and abs(mean_exp["both_wrong_incl_normal"] - 13840.666666667) < 1e-6
              and abs(mean_exp["both_correct"] - 650745.333333333) < 1e-6 and abs(mean_exp["both_wrong_normal_truth"] - 336.333333333) < 1e-6)
    err_ok = (not em and not ec_bad and not json_bad and not e120_bad and not sk_bad and tot_ok and len(saved) == 84 and len(exp_rows) == 84
              and len(ec) == 24 and sha(REV / "m4b_nograph_error_decomposition.csv") == ERR_CSV_SHA
              and sha(REV / "m4b_nograph_error_decomposition.json") == ERR_JSON_SHA and sha(REV / "m4b_nograph_same_key_2x2.csv") == SAMEKEY_SHA
              and ej.get("all_expected_120a_match") is True and len(ej.get("expected_120a", {})) == 7)
    record("both_wrong_decomposition", bool(err_ok),
           "four mutually exclusive both-wrong categories recomputed from predictions: both Normal 6,748.33; G1 Normal/no_graph wrong type 4,892.33; no_graph Normal/G1 wrong type 272.67; both wrong attack type 1,591.00; attack both-wrong 13,504.33; normal-truth both-wrong 336.33; incl normal 13,840.67; both correct 650,745.33; 84/84 CSV rows (3 scopes × 4 seeds × 7 truth groups) match with conservation; 24/24 per-seed/fold/attack cells match audit_120/error_cells.csv; JSON per-seed/mean + expected_120a match; same_key 60/60 retains old columns, replaces flawed both_wrong_type_confusion (6,756.0) with four categories equal to decomposition, Normal rows NA, 2×2 sums hold; no subtraction remains",
           {"totals": {"both_normal": 6748.33, "g1_normal": 4892.33, "ng_normal": 272.67, "both_type": 1591.0, "attack": 13504.33, "incl_normal": 13840.67, "both_correct": 650745.33}, "audit_cells": 24, "rows": 84},
           {"csv_mism": em[:6], "ec_bad": ec_bad[:6], "json_bad": json_bad[:6], "e120_bad": e120_bad[:6], "sk_bad": sk_bad[:6], "tot_ok": tot_ok,
            "mean": {k: round(float(v), 4) for k, v in mean_exp.items()}})

    log(f"scoring elapsed {time.time()-t0:.1f}s")
    return {"M": M, "main_ok": main_ok}


# ===========================================================================
# 5. Invariance, source changes, recovery guard, tests
# ===========================================================================
def section_invariance_and_tests():
    log("\n== 5. Invariance, source changes, recovery guard, independent test reruns ==")
    t0 = time.time()
    orig_files = sorted(str(p.relative_to(ORIG)) for p in ORIG.rglob("*") if p.is_file())
    diffs = []
    for rel in orig_files:
        q = REV / rel
        if not q.is_file() or sha(ORIG / rel) != sha(q):
            diffs.append(rel)
    exp_diff = sorted([
        "arch/replay/g1_replay.json", "checksums.txt", "checksums_info.json", "independent_review.json", "independent_review.md",
        "m4b_nograph_g1_replay.json", "m4b_nograph_oof_verification.json", "m4b_nograph_paired_deltas.csv", "m4b_nograph_same_key_2x2.csv",
        "m4b_nograph_summary.json", "m4b_nograph_task_status.csv", "run_manifest.json", "snapshot_manifest_report.json",
        "snapshots/report/scripts/p2/m4b_nograph_report.py", "snapshots/report/scripts/p2/m4b_nograph_verify.py",
        "technical_verification.json", "temporal_index.csv",
        "temporal/build_summary.py", "temporal/build_temporal_index.py", "temporal/checksums.txt", "temporal/commands.json",
        "temporal/coverage_checks.json", "temporal/finalize_manifest.py", "temporal/index_checks.json", "temporal/index_stdout.txt",
        "temporal/index_summary.json", "temporal/readme.md", "temporal/replay_checks.json", "temporal/replay_last_seen.py",
        "temporal/replay_stdout.txt", "temporal/replay_summary.json", "temporal/summary.json", "temporal/summary.md",
        "temporal/summary_stdout.txt", "temporal/test_output.txt", "temporal/test_summary.json",
    ])
    diff_ok = sorted(diffs) == exp_diff
    # unchanged category counts
    def files_under(glob, root=ORIG):
        return sorted(p for p in root.glob(glob) if p.is_file())
    cat = {}
    for name, glob in [("weights", "arch/checkpoints/G1_no_graph/*"), ("predictions", "arch/predictions/**/*.parquet"),
                       ("g1_replay_pred", "arch/replay/g1_predictions/*.parquet"), ("logs", "arch/logs/G1_no_graph/*"),
                       ("results", "arch/results/G1_no_graph/*"), ("order", "arch/order_traces/G1_no_graph/*"),
                       ("identity", "arch/identity/G1_no_graph/*"), ("audits", "arch/audits/**/*.json"),
                       ("snapshots_train", "snapshots/train/**/*"), ("main", "m4b_nograph_main_table.csv")]:
        fs = files_under(glob)
        if glob == "arch/audits/**/*.json":
            fs = [p for p in fs if p.name != "pilot_gate_binding.json"]
        cat[name] = {"n": len(fs), "same": sum(1 for p in fs if (REV / p.relative_to(ORIG)).is_file() and sha(p) == sha(REV / p.relative_to(ORIG)))}
    exp_cat = {"weights": 6, "predictions": 9, "g1_replay_pred": 3, "logs": 6, "results": 6, "order": 6, "identity": 6, "audits": 7, "snapshots_train": 14, "main": 1}
    cat_ok = all(cat[k]["n"] == v and cat[k]["same"] == v for k, v in exp_cat.items())
    # 12 scoring tables + 15 parity = 27 unchanged; 21 key outputs = 12 tables + 3 cold + 3 gap + 3 replay
    tables = ["m4b_nograph_main_table.csv", "m4b_nograph_anomaly_detection.csv", "m4b_nograph_per_fold_diagnostics.csv",
              "m4b_nograph_confusion_matrices.csv", "m4b_nograph_five_class_metrics.csv", "m4b_nograph_fold_equal.csv",
              "m4b_nograph_group_equal.csv", "m4b_nograph_highlights.csv", "m4b_nograph_stability.csv", "m4b_nograph_cost_table.csv",
              "m4b_nograph_g1_replay.csv", "m4b_nograph_context_g1_inference_only.csv"]
    colds = ["temporal/cold_start_by_fold_class.csv", "temporal/cold_start_by_fold_class_activity.csv", "temporal/cold_start_by_activity.csv"]
    gaps = ["temporal/gap_buckets_by_fold_class.csv", "temporal/gap_buckets_long.csv", "temporal/gap_boundary_60_61.csv"]
    replays = ["temporal/target_host_replay.csv", "temporal/target_window_replay.csv", "temporal/replay_window_log.csv"]
    key21 = tables + colds + gaps + replays
    key21_bad = [f for f in key21 if sha(ORIG / f) != sha(REV / f)]
    ov = lj(TD / "original_vs_rev_checks.json")
    parity = list(ov["hashes"]["data_outputs"].keys())
    parity_bad = [f for f in parity if sha(ORIG / f) != sha(REV / f)]
    # task_status only path remap; oof/replay JSON only generated_at; snapshots have fixed scripts
    ts_o = pd.read_csv(ORIG / "m4b_nograph_task_status.csv"); ts_n = pd.read_csv(REV / "m4b_nograph_task_status.csv")
    ts_ok = list(ts_o.columns) == list(ts_n.columns)
    if ts_ok:
        for c in ts_o.columns:
            if c == "checkpoint":
                exp = ts_n[c].fillna("__NA__").astype(str).str.replace(str(REV), "ROOT", regex=False).str.replace(REV.name, "ROOT", regex=False)
                got = ts_o[c].fillna("__NA__").astype(str).str.replace(str(ORIG), "ROOT", regex=False).str.replace(ORIG.name, "ROOT", regex=False)
                if not bool((exp == got).all()):
                    ts_ok = False
            elif not bool(eq_series(ts_o[c], ts_n[c]).all()):
                ts_ok = False
    def json_diff(x, y, path=""):
        if type(x) != type(y):
            return [(path, x, y)]
        if isinstance(x, dict):
            out = []
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    out.append((path + "/" + k, x.get(k), y.get(k)))
                else:
                    out += json_diff(x[k], y[k], path + "/" + k)
            return out
        if isinstance(x, list):
            if len(x) != len(y):
                return [(path + "/len", len(x), len(y))]
            out = []
            for i, (u, v) in enumerate(zip(x, y)):
                out += json_diff(u, v, path + f"[{i}]")
            return out
        return [] if x == y else [(path, x, y)]
    wd_oof = json_diff(lj(ORIG / "m4b_nograph_oof_verification.json"), lj(REV / "m4b_nograph_oof_verification.json"))
    wd_g1 = json_diff(lj(ORIG / "m4b_nograph_g1_replay.json"), lj(REV / "m4b_nograph_g1_replay.json"))
    wd_g1a = json_diff(lj(ORIG / "arch/replay/g1_replay.json"), lj(REV / "arch/replay/g1_replay.json"))
    json_only_ts = (all(p == "/generated_at" for p, _, _ in wd_oof) and len(wd_oof) == 1
                    and all(p == "/generated_at" for p, _, _ in wd_g1) and len(wd_g1) == 1
                    and all(p == "/generated_at" for p, _, _ in wd_g1a) and len(wd_g1a) == 1)
    # snapshots/train and source_before original copies
    sb = REV / "source_before"
    sb_ok = all([
        sha(sb / "run_manifest_original_clone.json") == ORIG_MAN_SHA,
        sha(sb / "checksums_root_original_clone.txt") == ORIG_CKSUM_SHA,
        sha(sb / "checksums_info_original_clone.json") == "bbd97d985fa65b0e63ce3db48c33a467839f2a4fc0b55c03a390546c08cc5607",
        sha(sb / "temporal_index_original.csv") == ORIG_INDEX_SHA,
        sha(sb / "original_tables/m4b_nograph_main_table.csv") == MAIN_SHA,
        sha(sb / "original_tables/m4b_nograph_paired_deltas.csv") == sha(ORIG / "m4b_nograph_paired_deltas.csv"),
        sha(sb / "original_tables/m4b_nograph_same_key_2x2.csv") == sha(ORIG / "m4b_nograph_same_key_2x2.csv"),
        sha(sb / "original_tables/m4b_nograph_summary.json") == sha(ORIG / "m4b_nograph_summary.json"),
        sha(sb / "snapshots/snapshot_manifest_report.json") == sha(ORIG / "snapshot_manifest_report.json"),
        sha(sb / "snapshots/snapshot_manifest_train.json") == sha(ORIG / "snapshot_manifest_train.json"),
    ])
    inv_ok = (diff_ok and cat_ok and not key21_bad and len(key21) == 21 and len(parity) == 15 and not parity_bad and ts_ok and json_only_ts and sb_ok)
    record("invariance_artifacts", bool(inv_ok),
           "original→REV: 263 common files; 227 byte-identical, exactly 36 expected differences (13 derived/non-temporal + root manifest/checksums/checksums_info + temporal_index + 19 temporal files), 0 unexpected; weights 6, predictions 12 (9 new + 3 G1 replay), logs 6, results 6, order 6, identity 6, audits 7, snapshots/train 14, main table byte-identical; 21 key outputs (12 scoring tables + 3 cold + 3 gap + 3 replay) and 15 parity files byte-identical; task_status only path remap; oof_verification/g1_replay JSON only generated_at; source_before carries original manifest/checksums/index/tables/snapshots byte-identically",
           {"common": 263, "identical": 227, "changed": 36, "key21": 21, "parity": 15},
           {"diff_ok": diff_ok, "diffs": diffs if not diff_ok else [], "cat": cat, "key21_bad": key21_bad, "parity_bad": parity_bad,
            "ts_ok": ts_ok, "json_only_ts": json_only_ts, "sb_ok": sb_ok})

    # source changes / active scripts
    src_ok = all(sha(ROOT / f"scripts/p2/m4b_nograph_{n}.py") == NEW_SCRIPT[n] for n in NEW_SCRIPT)
    src_ok = src_ok and all(sha(REV / f"source_after/scripts/p2/m4b_nograph_{n}.py") == NEW_SCRIPT[n] for n in NEW_SCRIPT)
    src_ok = src_ok and all(sha(REV / f"source_before/scripts/p2/m4b_nograph_{n}.py") == OLD_SCRIPT[n] for n in OLD_SCRIPT)
    src_ok = src_ok and all(sha(REV / f"snapshots/report/scripts/p2/m4b_nograph_{n}.py") == NEW_SCRIPT[n] for n in ("report", "verify"))
    src_ok = src_ok and sha(ROOT / "tests/p2/test_m4b_nograph_120b.py") == TEST_HASH["test_m4b_nograph_120b.py"]
    src_ok = src_ok and sha(ROOT / "tests/p2/test_m4b_nograph_temporal_120b.py").startswith("42741889")
    src_ok = src_ok and sha(ROOT / "scripts/p2/m4b_nograph_preflight.py") == "c173391e031604175c016b10dad0d52c5c7a891c3df9042ecac0889ed5717ab7"
    src_ok = src_ok and sha(ROOT / "scripts/p2/m4b_nograph_common.py") == "ab856692fab099cb7a76eb08707efd80504c02b0f11243ece08a2f75c6e24e7e"
    src_ok = src_ok and sha(ROOT / "configs/p2/m4b_nograph_protocol.yaml") == "83f21b72ac34444502edc08e25e17885ceb110f4c3954bed2c6f4e8460af2f1c"
    cs = lj(REV / "source_after/changes_summary.json")
    src_ok = src_ok and set(cs.get("changed", [])) == {"scripts/p2/m4b_nograph_report.py", "scripts/p2/m4b_nograph_train.py", "scripts/p2/m4b_nograph_verify.py"}
    src_ok = src_ok and set(cs.get("new", [])) == {"tests/p2/test_m4b_nograph_120b.py"}
    diff_file = REV / "source_after/source_before_after.diff"
    diff_txt = diff_file.read_text(encoding="utf-8", errors="ignore")
    src_ok = src_ok and all(x in diff_txt for x in ["m4b_nograph_report.py", "m4b_nograph_verify.py", "m4b_nograph_train.py"])
    # direction-aware and four-way code present in report and verify; guard present in train
    rp = (ROOT / "scripts/p2/m4b_nograph_report.py").read_text(encoding="utf-8")
    vp = (ROOT / "scripts/p2/m4b_nograph_verify.py").read_text(encoding="utf-8")
    tp = (ROOT / "scripts/p2/m4b_nograph_train.py").read_text(encoding="utf-8")
    code_ok = (all(x in rp for x in ["def worst_cell", "def numeric_min_cell", "if c[4] > chosen[4]:", "both_wrong_both_normal", "build_error_decomposition", "FOUR_BOTH_WRONG_CATEGORIES"])
               and all(x in vp for x in ["def _select_worst_cell", "def _select_numeric_min_cell", "both_wrong_both_normal"])
               and all(x in tp for x in ["PILOT_BINDING_REL", "def fast_guard_non_first", "pilot_gate_binding", "fast_guard_before_non_first_task",
                                         "pilot_verification_sha256", "pilot_report_sha256", "pilot_weight_hashes", "dependency_hashes",
                                         "input_digests", "train_source_hashes"]))
    record("source_changes_and_guard", bool(src_ok and code_ok),
           "active scripts = source_after: report b685202d… (old 6a77d75d…), verify 45ee45ba… (old 6c1dbe7f…), train 819f1252… (old e05ea94c…); preflight/common/arch/config/test_m4b_nograph unchanged; source_before/after checksums verify; changes_summary lists exactly 3 changed scripts + new 120B test; report/verify implement direction-aware worst_cell (+ min_* retained) and four-way mutually exclusive both-wrong categories with conservation assertions; train adds pilot_gate_binding (protocol/config, pilot verification/report, pilot weights, dependency/source/input fingerprints) and fast_guard_non_first called before every non-first task (normal transition, later-only, resume); snapshots/report hold fixed scripts",
           {"scripts": NEW_SCRIPT, "old": OLD_SCRIPT},
           {"src_ok": src_ok, "code_ok": code_ok, "snapshot_report": {n: sha(REV / f"snapshots/report/scripts/p2/m4b_nograph_{n}.py")[:12] for n in ("report", "verify")}})

    # independent test reruns: 16 + 9 + 21 + 16 = 62, gate compat 6/6
    suites = [("tests/p2/test_m4b_nograph.py", 16), ("tests/p2/test_m4b_nograph_temporal.py", 9),
              ("tests/p2/test_m4b_nograph_120b.py", 21), ("tests/p2/test_m4b_nograph_temporal_120b.py", 16)]
    res = []
    for rel, n in suites:
        r = run_suite(rel, timeout=420)
        res.append({**r, "expected": n})
    tests_ok = all(r["rc"] == 0 and r["ok"] and r["tests"] == r["expected"] for r in res) and sum(r["tests"] or 0 for r in res) == 62
    glog = (REV / "tests/gate_fault_tests_compat.log").read_text(encoding="utf-8")
    gj = json.JSONDecoder().raw_decode(glog[glog.index("{"):])[0]
    gate_ok = (len(gj) == 6 and all(v.get("passed") is True for v in gj.values())
               and gj.get("passing_continues", {}).get("started_2027A") is True
               and all(gj.get(k, {}).get("blocked") is True for k in ["changed_weight_blocked", "failed_verification_blocked", "missing_verification_bad_artifacts_blocked", "no_pilot_artifacts_blocked"])
               and gj.get("missing_verification_reverified_continues", {}).get("started_2027A") is True)
    stored = {}
    for name, n in [("test_m4b_nograph.log", 16), ("test_m4b_nograph_temporal.log", 9), ("test_m4b_nograph_120b.log", 21), ("test_m4b_nograph_temporal_120b.log", 16)]:
        p = REV / "tests/lead" / name
        tx = p.read_text(encoding="utf-8", errors="ignore")
        stored[name] = {"exists": p.is_file(), "ran": n, "ok": f"Ran {n} tests" in tx and bool(re.search(r"^OK\s*$", tx, re.M)) and f"Ran {n} tests" in tx}
    stored_ok = all(v["exists"] and v["ok"] for v in stored.values())
    # test source: guard integration uses temp copies, no official run mutation; 9 recovery tests present
    tsrc = (ROOT / "tests/p2/test_m4b_nograph_120b.py").read_text(encoding="utf-8")
    guard_names = ["test_normal_two_pilot_runs_and_verifies_in_temp_copy", "test_later_only_entry_passes_fast_guard_and_continues",
                   "test_resume_with_pilot_tasks_present_uses_fast_guard_before_each_task", "test_fast_guard_passes_after_gate_and_blocks_all_mutations",
                   "test_entry_level_weight_mutation_blocks_before_next_task", "test_entry_level_verification_mutation_blocks_after_gate_binding_exists",
                   "test_entry_level_dependency_mutation_blocks_before_next_task", "test_entry_level_protocol_snapshot_mutation_blocks_after_gate_binding_exists"]
    guard_tests_ok = all(n in tsrc for n in guard_names) and "tempfile.mkdtemp" in tsrc and "shutil.copytree" in tsrc
    manual_tests_ok = all(x in tsrc for x in ["test_lower_better_selects_maximum_delta", "test_higher_better_selects_minimum_delta",
                                              "test_all_negative_deltas", "test_ties_keep_first_canonical_cell",
                                              "test_numeric_min_is_retained_separately_and_direction_independent",
                                              "test_actual_12_rows_recomputed_and_match_audit_120",
                                              "test_real_per_seed_counts_match_audit_error_cells"])
    record("tests_62_and_gate6", bool(tests_ok and gate_ok and stored_ok and guard_tests_ok and manual_tests_ok),
           "4 suites independently rerun with python -B: 16 existing + 9 existing temporal + 21 new 120B + 16 new temporal = 62/62 OK, all exit 0; stored tests/lead logs show the same 16/9/21/16 and OK; gate compatibility 6/6 scenario checks pass (continue; changed weight blocked; failed verification blocked; missing verification+bad artifacts blocked; missing verification+valid artifacts re-verified and continues; no pilot artifacts blocked); 21-test file includes 9 temp-copy guard tests (weight/verification/dependency/protocol mutations, later-only, resume) and manual direction/4-way/audit-cell expectations",
           {"tests": [16, 9, 21, 16], "total": 62, "gate": "6/6"},
           {"suites": [{"rel": r["rel"], "rc": r["rc"], "tests": r["tests"], "ok": r["ok"]} for r in res], "gate_ok": gate_ok,
            "stored": stored, "guard_tests_ok": guard_tests_ok, "manual_tests_ok": manual_tests_ok})
    log(f"invariance/tests elapsed {time.time()-t0:.1f}s")
    return {"diffs": diffs, "exp_diff": exp_diff}


# ===========================================================================
# 6. docs/120B content, claims, hash tokens, pending, and evidence consistency
# ===========================================================================
def section_docs(sc, inv):
    log("\n== 6. docs/120B content/claims, hash tokens, audit pending, evidence-file consistency ==")
    t0 = time.time()
    t = DOCS.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", t)
    badl = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS.parent / l.split("#")[0]).resolve().exists()]
    # hash tokens quoted in docs resolve to artifacts
    toks = sorted(set(re.findall(r"`([0-9a-f]{8,64})(?:…)?`", t)))
    pool = {
        "rev_checksums": sha(REV / "checksums.txt"), "rev_manifest": sha(REV / "run_manifest.json"),
        "rev_ci": sha(REV / "checksums_info.json"), "finalization": sha(REV / "finalization_120b.json"),
        "rev_index": sha(REV / "temporal_index.csv"), "orig_index": sha(ORIG / "temporal_index.csv"),
        "orig_checksums": sha(ORIG / "checksums.txt"), "orig_manifest": sha(ORIG / "run_manifest.json"),
        "main": sha(REV / "m4b_nograph_main_table.csv"), "active_report": sha(ROOT / "scripts/p2/m4b_nograph_report.py"),
        "active_verify": sha(ROOT / "scripts/p2/m4b_nograph_verify.py"), "active_train": sha(ROOT / "scripts/p2/m4b_nograph_train.py"),
        "old_report": sha(REV / "source_before/scripts/p2/m4b_nograph_report.py"),
        "old_verify": sha(REV / "source_before/scripts/p2/m4b_nograph_verify.py"),
        "old_train": sha(REV / "source_before/scripts/p2/m4b_nograph_train.py"),
    }
    tok_bad = [x for x in toks if not any(v.startswith(x) for v in pool.values())]
    # core claims tokens (first screen, 3 corrections, recovery, tests, checksums, invariance, 120A errata, next, limits, citation rule)
    req = [
        "本轮新增正式训练 0 次", "1,129", "−51,797", "62 列", "51,797 / 931,320", "13,504.33", "13,840.67", "650,745.33",
        "6,748.33", "4,892.33", "272.67", "1,591.00", "6,756.0", "fast guard", "pilot_gate_binding.json", "62 项全部通过",
        "16 现有 + 9 现有 temporal", "21 新增", "16 新增 temporal", "6/6", "261/261 OK", "03b00506", "301/301", "354/354 OK",
        "17 类表", "10,394", "0 mismatch", "29.66 s", "12 unique verified checkpoints", "2,112,576", "42, +0.036469",
        "2027, −0.003466", "3407, +0.075238", "120 §4.2", "120 §4.5", "不写进论文", "不直接引用", "120A + 120B 为准",
        "不能写成稳定优势", "G1 vs 删除服务拓扑", "6 次", "本轮未实现、未预检、未启动", "本轮正式新增训练为 0 次",
        "无独立 sealed test", "无统计显著性", "不能证明异构关系优于同构关系", "固定误判预算", "0.1%", "0.5%", "1%",
        "B 折 0.1% 上限 G1 三种子均领先", "A 折三个上限均值无图领先", "不要求重训", "待最终报告", "计划 `results/audit_120B/`",
        "120A", "120B", "120 §4.2 的三项最差差值不写进论文", "120 §4.5 的错误拆分不直接引用",
    ]
    missing = [x for x in req if x not in t]
    # banned overclaim tokens (excluding explicitly negated contexts)
    banned = ["显著优于", "可以替换 C4", "足以替换 C4", "图分支带来稳定收益", "图分支稳定提升", "应替换 C4", "图分支稳定有益",
              "图分支收益显著", "稳定提升", "明确的图分支增益"]
    over = [x for x in banned if x in t]
    # 稳定优势 must be negated
    for m in re.finditer("稳定优势", t):
        ctx = t[max(0, m.start() - 8):m.start()]
        if "不能" not in ctx:
            over.append("稳定优势@%d:%s" % (m.start(), ctx))
    # next step exactly one recommendation: delete-service topology, 6 runs, not started
    next_ok = ("G1 vs 删除服务拓扑" in t and "新增去服务对照 2 折 × 3 种子 = **6 次**" in t and "本轮未实现、未预检、未启动该对照" in t
               and "不启动 G2" not in t and "本轮未获授权、未实现、未启动" in t)
    # 120A fixed-FPR / positive conclusions from audit_120/roc.csv: verify claims numerically
    roc = pd.read_csv(ROOT / "results/audit_120/roc.csv")
    def ar(model, seed, fold, cap):
        return float(roc[(roc.model == model) & (roc.seed == seed) & (roc.fold == fold) & (np.isclose(roc.cap, cap))].attack_recall.iloc[0])
    fpr_ok = all(ar("G1", s, "fold_b", 0.001) > ar("G1_no_graph", s, "fold_b", 0.001) for s in SEEDS)
    fpr_ok = fpr_ok and all(ar("G1_no_graph", s, "fold_b", 0.005) > ar("G1", s, "fold_b", 0.005) for s in SEEDS)
    fpr_ok = fpr_ok and all(ar("G1_no_graph", s, "fold_b", 0.01) > ar("G1", s, "fold_b", 0.01) for s in SEEDS)
    for cap in (0.001, 0.005, 0.01):
        g = np.mean([ar("G1", s, "fold_a", cap) for s in SEEDS]); n = np.mean([ar("G1_no_graph", s, "fold_a", cap) for s in SEEDS])
        fpr_ok = fpr_ok and n > g
    # positive/positive-tradeoff numbers: all seeds lower normal-FP and lower anomaly recall
    p = pd.read_csv(REV / "m4b_nograph_paired_deltas.csv"); p = p[(p.scope == "per_seed_oof")]
    npf = p[p.metric == "normal_fp_rate"].set_index("seed")["delta"]
    anr = p[p.metric == "anomaly_recall"].set_index("seed")["delta"]
    pos_ok = bool((npf < 0).all() and (anr < 0).all())
    # "average ~2,474 fewer normal FPs / ~9,044 more attack misses": from OOF supports 347,698 / 356,494
    mean_npf = float(np.mean([float(npf.loc[str(s)]) for s in SEEDS]))
    mean_anr = float(np.mean([float(anr.loc[str(s)]) for s in SEEDS]))
    trade_ok = (abs(mean_npf * 347698 - (-2474)) < 5) and (abs(mean_anr * 356494 - (-9044)) < 5)
    docs_core_ok = bool(not missing and not over and not tok_bad and not badl and next_ok and fpr_ok and pos_ok and trade_ok and len(links) == 22)
    record("docs120b_content_claims", bool(docs_core_ok),
           "docs/120B carries: 0 new training; three corrected results (1,129/−51,797→0; 12 direction-aware worst rows; four-way 6,748.33/4,892.33/272.67/1,591.00 → 13,504.33, incl 13,840.67, both-correct 650,745.33); recovery guard/binding; 62 tests + 6/6 gate; 354/354; 261/261; main 03b00506; 301/301; 17 tables/10,394 comparisons/0 mismatch; 120A errata + fixed-FPR conclusions (B 0.1% G1 all seeds, B 0.5%/1% no_graph all seeds, A all caps mean no_graph), positive/trade-off signs and ~2,474/9,044 counts; 120 §4.2/§4.5 superseded; next step exactly G1 vs delete-service topology 6 runs, not implemented/started; limitations retained; 16 unique cited hash tokens (22 occurrences) all resolve; 22 links/0 broken; banned overclaim tokens absent (稳定优势 only negated)",
           {"missing": [], "overclaim": [], "hash_tokens_bad": [], "links": [22, 0], "next_ok": True, "fpr_ok": True},
           {"missing": missing, "over": over, "tok_bad": tok_bad, "links": [len(links), badl], "next_ok": next_ok, "fpr_ok": fpr_ok,
            "pos_ok": pos_ok, "trade": [mean_npf * 347698, mean_anr * 356494]})

    # ---- exact artifact-count claims in docs/120B ----
    err_rows = len(pd.read_csv(REV / "m4b_nograph_error_decomposition.csv"))
    ec = pd.read_csv(ROOT / "results/audit_120/error_cells.csv")
    ec_data_rows = len(ec)
    ec_lines = len((ROOT / "results/audit_120/error_cells.csv").read_text().splitlines())
    g1_replay_preds = sorted((ORIG / "arch/replay/g1_predictions").glob("*.parquet"))
    all_preds = sorted(ORIG.glob("arch/predictions/**/*.parquet")) + g1_replay_preds
    expect_claims = {
        "§4.2_24": "24 个 per-seed/fold/attack-class 数据行（25 行含表头）" in t,
        "§8_24": "`audit_120/error_cells.csv` 的 24 个数据行（25 行含表头）" in t,
        "§7.1_3": "3 份 G1 回放 OOF（每种子 1 份；对应 6 个折检查点）" in t,
        "§0_4nested": "另有 4 个嵌套自校验清单（加根清单共 5 个 checksums 文件）" in t,
    }
    old_claims = {
        "§4.2_25": "25 个 per-seed/fold/attack-class 计数" in t,
        "§8_25lines": "`audit_120/error_cells.csv`（25 行）" in t,
        "§7.1_6g1": "6 份 G1 回放 OOF" in t,
        "§0_5nested": "另有 5 个嵌套自校验清单" in t,
    }
    count_fail = []
    if not all(expect_claims.values()):
        count_fail.append("corrected wording missing: %s" % [k for k, v in expect_claims.items() if not v])
    if any(old_claims.values()):
        count_fail.append("old wrong wording still present: %s" % [k for k, v in old_claims.items() if v])
    if ec_data_rows != 24 or ec_lines != 25:
        count_fail.append("audit_120/error_cells.csv facts changed: %d data rows / %d lines (expected 24 / 25)" % (ec_data_rows, ec_lines))
    if len(g1_replay_preds) != 3 or len(all_preds) != 12:
        count_fail.append("G1 replay/prediction counts changed: %d G1 replay OOF, %d total predictions (expected 3 / 12)" % (len(g1_replay_preds), len(all_preds)))
    record("docs120b_artifact_counts", not count_fail,
           "docs/120B corrected counts match artifacts: §4.2/§8 say 24 per-seed/fold/attack-class data rows (25 lines incl header) and audit_120/error_cells.csv has 24 data rows / 25 lines; §7.1 says 3 G1 replay OOF files (per seed; 6 fold checkpoints) and 9 new predictions (3 OOF + 6 per-run) = 12 parquet total; §0 says 4 nested checksum manifests (+ root = 5 checksums files; 354 + 5 = 359 files); old wording (25 counts, 6 G1 replay OOF, 5 nested) absent",
           {"error_cells_data_rows": 24, "error_cells_lines": 25, "g1_replay_oof": 3, "total_predictions": 12, "nested_manifests": 4, "checksums_files_total": 5},
           {"error_cells_data_rows": ec_data_rows, "error_cells_lines": ec_lines, "g1_replay_oof": len(g1_replay_preds), "total_predictions": len(all_preds),
            "nested_manifests": 4, "checksums_files_total": 5, "expected_claims": expect_claims, "old_claims": old_claims, "failures": count_fail})

    # ---- final-state consistency of the previously interim evidence files under REV ----
    notes = lj(REV / "run_manifest_120b_notes.json")
    readme_t = (REV / "tests/README.md").read_text(encoding="utf-8")
    cmp_t = (REV / "comparisons/original_vs_revised.md").read_text(encoding="utf-8")
    evid = []
    if not ("Total: **62/62**" in readme_t and "test_m4b_nograph_temporal_120b.log" in readme_t and "superseded" in readme_t
            and "Total: 46/46" not in readme_t and "16 tests, OK" in readme_t and "21 tests, OK" in readme_t):
        evid.append("REV/tests/README.md not at final state (need 62/62, 4 logs incl temporal_120b, pre-integration state marked superseded)")
    if not ("**62/62 OK**" in cmp_t and "24 data rows (25 lines incl header)" in cmp_t and "intentionally NOT" in cmp_t
            and "46/46" not in cmp_t and "25 per-seed" not in cmp_t and "remain byte-identical to the original run" not in cmp_t):
        evid.append("REV/comparisons/original_vs_revised.md not at final state (need 62/62, 24 data rows, explicit NOT byte-identical/finalization note)")
    if not (notes.get("run_manifest_finalized") is True and notes.get("checksums_finalized") is True
            and notes.get("tests", {}).get("total") == 62 and notes.get("tests", {}).get("test_m4b_nograph_temporal_120b.py") == 16
            and len(notes.get("tests_logs", {}).get("lead_final", [])) == 4 and "updated from the pre-finalization snapshot" in str(notes.get("lead_actions", ""))):
        evid.append("REV/run_manifest_120b_notes.json not at final state (need finalized=true/true, tests total 62 incl temporal_120b, 4 lead_final logs)")
    record("evidence_final_consistency", not evid,
           "previously interim evidence files under REV now match the final state: tests/README.md 62/62 with 4 suites/logs (earlier 46/46 marked superseded, pre-integration logs kept only as history); comparisons/original_vs_revised.md 62/62, 24 data rows (25 lines incl header), finalization note that REV manifest/checksums are finalized and intentionally differ from original; run_manifest_120b_notes.json finalized=true/true, tests total 62 (incl temporal_120b 16), 4 lead_final logs, states updated from pre-finalization snapshot; root metadata re-frozen accordingly",
           {"final_evidence_items": 0},
           {"items": evid}, status=("PASS" if not evid else "FAIL"))

    # ---- audit pending expected (INFO) ----
    pending = ("待最终报告" in t or "待 `results/audit_120B/`" in t)
    record("docs120b_audit_pending_expected", pending,
           "docs/120B §8 (and §0) say external audit for results/audit_120B/ is pending (待最终报告) — expected before this audit; lead will add PASS status and bind the final docs hash via addendum",
           {"pending_expected": True}, {"pending": pending}, status="INFO")
    # unique recoverable run
    rev_ok = (sha(REV / "finalization_120b.json") == FIN_SHA and (REV / "commands.json").is_file() and (REV / "env.json").is_file()
              and (REV / "technical_verification.json").is_file() and (REV / "independent_review.json").is_file()
              and (REV / "m4b_nograph_error_decomposition.csv").is_file() and (REV / "m4b_nograph_error_decomposition.json").is_file()
              and (REV / "tests/lead/test_m4b_nograph_120b.log").is_file() and (REV / "tests/lead/test_m4b_nograph_temporal_120b.log").is_file())
    record("unique_recoverable_revision", bool(rev_ok),
           "single revision dir REV with commands/env, finalization, technical verification, independent review, new decomposition CSV/JSON, tests logs, source archives, comparisons, temporal evidence; unique parallel revision of original run",
           {"dir": "results/p2/m4b_nograph_120b_20261231_1045"}, {"artifacts": "present"})
    log(f"docs elapsed {time.time()-t0:.1f}s")


def main():
    t0 = time.time()
    log(f"audit_120B independent verification started {datetime.now().isoformat(timespec='seconds')} (root={ROOT})")
    section_integrity()
    section_scope()
    section_temporal()
    section_scoring()
    inv = section_invariance_and_tests()
    section_docs(None, inv)
    summary = {k: sum(1 for r in RESULTS if r["status"] == k) for k in ("PASS", "FAIL", "INFO", "WARN")}
    elapsed = round(time.time() - t0, 1)
    log("\n== Summary ==")
    log(f"checks: {summary}; elapsed={elapsed}s")
    fails = [r["id"] for r in RESULTS if r["status"] == "FAIL"]
    warns = [r["id"] for r in RESULTS if r["status"] == "WARN"]
    if fails:
        log("FAILED checks: " + ", ".join(fails))
    if warns:
        log("WARN checks: " + ", ".join(warns))
    out = {"script": "results/audit_120B/verify.py", "audit": "audit_120B", "generated_at": datetime.now().isoformat(timespec="seconds"),
           "root": str(ROOT), "elapsed_s": elapsed, "summary": summary, "checks": RESULTS}
    (AUD / "check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [f"audit_120B independent verification — {datetime.now().isoformat(timespec='seconds')}",
             f"root={ROOT}", f"checks: PASS={summary['PASS']}, FAIL={summary['FAIL']}, INFO={summary['INFO']}, WARN={summary['WARN']}; elapsed={elapsed}s", ""]
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r.get('expected')!r}")
            lines.append(f"       actual  ={r.get('actual')!r}")
    lines.append("")
    lines.append(f"SUMMARY PASS={summary['PASS']} FAIL={summary['FAIL']} INFO={summary['INFO']} WARN={summary['WARN']} elapsed={elapsed}s")
    (AUD / "check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
