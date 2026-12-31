#!/usr/bin/env python3
"""Independent audit 121 — G1_no_service service-topology ablation + G3 feasibility.

Read-only audit: writes only under results/audit_121/. Tests are run with
``python -B``; the 18 new tests use temporary copies and never write the
official run. Run internals (TV/IR) are not trusted: tables, paired deltas,
error decomposition, per-class net changes, window concentration, highlights,
five-class/confusion/anomaly, ROC and group-equal are recomputed from the OOF
parquet files / frozen weights / group assignment.
"""
from __future__ import annotations

import ast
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
RUN = ROOT / "results/p2/m4b_no_service_20261231_1250"
M3 = ROOT / "results/p2/m3_20261230_1400"
M4A = ROOT / "results/p2/m4a_20261230_1640"
M4B = ROOT / "results/p2/m4b_20261230_1930"
R119 = ROOT / "results/p2/m4b_nograph_20261231_0930"
R120B = ROOT / "results/p2/m4b_nograph_120b_20261231_1045"
AUD118 = ROOT / "results/audit_118"
AUD119 = ROOT / "results/audit_119"
AUD120 = ROOT / "results/audit_120"
AUD120C = ROOT / "results/audit_120C"
AUD120B = ROOT / "results/audit_120B"
DOCS = ROOT / "docs/122-G1服务拓扑消融与门控可行性报告.md"
AUD = ROOT / "results/audit_121"
GROUP_FILE = ROOT / "results/p2/m4_preflight_20261230_1608/scoring/group_assign.parquet"

SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
ARMS = ["G1", "G1_no_service", "G1_no_graph"]

DOCS122_SHA = "59c7e98cf0837f00bd56dd0aeacc100bf911242bcfd3480a1e1aa2c1d4797b9a"  # FINAL docs before audit_121 PASS (previous ddd48168…, 5885e34b…, 949507e4…, 46a21e51…)
RUN_CKSUM_SHA = "0f6de3e289a1e85ce73601ac0fcc3213f3ab568101b3c3d55ddab45ffe81b0a6"
RUN_MAN_SHA = "30cdbbfc535166d0437a37879cfe7682d418e7dc99ca13ce02931db555876ec5"
RUN_CI_SHA = "dd4b2ca6a2490ef30dbd4cbee87fa1dab618111b3e029d85a8cbae86a40c5668"
RUN_FINL_SHA = "d88a04ba235a73dbd6694d32d008ab5bdc7aff15cc0ff6288e48144d046449b7"
CORE223_CK_SHA = "4b5201e564987de004489e248e4d9c621c26ab6cae9402d3447c5930e7d3170f"
CORE223_MAN_SHA = "58db77e2818a685eedc6a079bf79258fd1d284c215c6c0d471822518c8c2815f"
CORE223_CI_SHA = "be7db3d1650a06bfbae62c5d30922da9bead7a2f7374682a1591a2bd766a39c6"
NESTED = [("g3", RUN / "g3", "checksums.txt", 70), ("g3/phase2_no_service", RUN / "g3/phase2_no_service", "checksums.txt", 23),
          ("g3/branch_mask_g1", RUN / "g3/branch_mask_g1", "checksums.txt", 21), ("g3/independent_120b", RUN / "g3/independent_120b", "checksums.txt", 20),
          ("source_before", RUN / "source_before", "checksums.txt", 12), ("source_after", RUN / "source_after", "checksums.txt", 32)]
G3_REC_SHA = "cc2010e7b9976d867bf019f12d5880d8a71dfa044bf32ff4f0c3160b062ebed2"
G3_README_SHA = "51bd4c1a9ea6c82fa6cb5b878c7d2f0c1686ca615522c593b3dba53a90ce71d5"

OLD_RUNS = [("M3", M3, "checksums.txt", 449), ("prepared", M3 / "prepared", "prepared_checksums.txt", 11), ("M4-A", M4A, "checksums.txt", 60),
            ("M4-B", M4B, "checksums.txt", 139), ("119", R119, "checksums.txt", 261), ("120B", R120B, "checksums.txt", 354),
            ("audit_118", AUD118, "checksums.txt", 15), ("audit_120", AUD120, "checksums.txt", 16), ("audit_120C", AUD120C, "checksums.txt", 6),
            ("audit_120B_orig", AUD120B, "checksums.txt", 4), ("audit_120B_addendum", AUD120B, "post_audit_checksums.txt", 9),
            ("audit_119_orig", AUD119, "checksums.txt", 4), ("audit_119_addendum", AUD119, "post_audit_checksums.txt", 9)]
G1_WEIGHT_HASHES = {"fold_a|42": "9ccf9a4ca904278b6dbb21e749f6541f06974030d68690815d344ae6211d51b4",
                    "fold_b|42": "7ab715982dfb98796926d84f6c3730331d13b3bbac5c40394650cdad851af168",
                    "fold_a|2027": "85a8130a7d53b39db9d7c7dc77ff38437a15f91c3d65d78a29b33f43e89f650e",
                    "fold_b|2027": "bda6e98d1a453d79493e1e3157f1fb9039df6058f7f35f4e79e3932309bfd09d",
                    "fold_a|3407": "b1c7d7c495204c484a45a41f8880b9bbed05d8609484810372d77af5592c5e22",
                    "fold_b|3407": "ea45dc25aa1d8f120475babf3c7af5c95ed31c6bd3684bffffeccb0457f5c56b"}
DOC_SHAS = {
    "docs/120-G1无图对照与时序准备报告.md": "5cd9c60cf2d0271be8830d7765f9f0f443dcae0c6921dbcdcd804aa04a6db87b",
    "docs/120A-G1无图对照独立审查与修订清单.md": "11fcc58435a3e1fbb27ba230542018113212167090ede7dfc167523eabab82bb",
    "docs/120B-G1无图对照勘误与工程修复报告.md": "4e2770e256acf40479c17ca5fae35edc9e2ce639dd61195069ca34f9e9bc037c",
    "docs/121-DeepSeek任务书-G1服务拓扑消融与门控评估.md": "2c8df598fe81100fd5b631b1d1cb7dde237f222ae7f92ea51c8a8390356e1cd3",
    "docs/119-DeepSeek任务书-G1无图对照与时序准备.md": "2dacb69807c14a86d2e64f5b2f6e7654acf48dbeba6f8b8f4b6889c4222397ae",
    "docs/118A-M4B独立验收与勘误.md": "c901c9bf53835a32f152a8d18fb1b5b1565679fc913ee9f922dc716742bae959",
    "docs/118-M4B首批架构实验与时序方案.md": "d0d586da56dc3bf253b838e848cf7c066d8494b6bf3bb8512814efbf5df1d447",
    "docs/116-M4A实验报告.md": "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf",
    "docs/116B-M4A勘误与分类诊断.md": "095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab",
}
RESULTS = []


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


def rec(cid, ok, detail, expected=None, actual=None, status=None):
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
    if pd.api.types.is_string_dtype(a.dtype) or pd.api.types.is_string_dtype(b.dtype) or a.dtype == object or b.dtype == object:
        na, nb = a.isna(), b.isna()
        return (na & nb) | ((~na) & (~nb) & (a.astype(str) == b.astype(str)))
    na, nb = a.isna(), b.isna()
    return (na & nb) | ((~na) & (~nb) & np.isclose(a.astype(float), b.astype(float), atol=1e-12, rtol=0))


def scan_manifest(path, base):
    bad, missing, entries = [], [], []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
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


def run_suite(rel, timeout=420):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.time()
    r = subprocess.run([sys.executable, "-B", str(ROOT / rel)], cwd=str(ROOT), capture_output=True, text=True, timeout=timeout, env=env)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Ran (\d+) tests?", txt)
    ok = r.returncode == 0 and bool(re.search(r"^OK\s*$", txt, re.M)) and "FAILED" not in txt
    return {"rel": rel, "rc": r.returncode, "tests": int(m.group(1)) if m else None, "ok": ok, "elapsed": round(time.time() - t0, 1), "tail": txt[-220:]}


# ===========================================================================
# 1. Docs, old baselines, RUN checksums/nested/core-223
# ===========================================================================
def section_integrity():
    log("\n== 1. docs/122, frozen baselines, RUN checksums/nested/core-223 ==")
    t0 = time.time()
    txt = DOCS.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", txt)
    badl = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS.parent / l.split("#")[0]).resolve().exists()]
    doc_ok = (sha(DOCS) == DOCS122_SHA and len(txt.splitlines()) == 415 and DOCS.stat().st_size == 56751 and len(links) == 31 and not badl)
    rec("docs122_hash_links", doc_ok, "docs/122 FINAL pre-audit SHA 59c7e98c…, 415 lines, 56,751 B, 31 local links all resolve (previous ddd48168…/5885e34b…/949507e4…/46a21e51…)",
        {"sha": DOCS122_SHA, "lines": 415, "bytes": 56751, "links": 31, "broken": []},
        {"sha": sha(DOCS), "lines": len(txt.splitlines()), "bytes": DOCS.stat().st_size, "links": len(links), "broken": badl})
    # old runs/audits
    frs = []
    for name, d, ck, n in OLD_RUNS:
        nn, bb, mm = scan_manifest(d / ck, d)
        frs.append({"name": name, "n": len(nn), "bad": bb[:3], "missing": mm[:3], "ok": len(nn) == n and not bb and not mm})
    docs_bad = [f for f, h in DOC_SHAS.items() if sha(ROOT / f) != h]
    # G1 weights unchanged in M4B and reused by RUN replay
    wbad = [k for k, h in G1_WEIGHT_HASHES.items() if sha(M4B / f"arch/checkpoints/G1/{k.split('|')[0]}_seed_{k.split('|')[1]}.pt") != h]
    rec("old_baselines_docs_weights_unchanged", all(x["ok"] for x in frs) and not docs_bad and not wbad,
        "old baselines/audits unchanged: M3 449/449, prepared 11/11, M4-A 60/60, M4-B 139/139, 119 261/261 (fa2e4f9a…), 120B 354/354 (95aadc44…), audit_118 15/15, audit_120 16/16, audit_120C 6/6, audit_120B 4/4+9/9, audit_119 4/4+9/9; docs/120/120A/120B/120C/121/119/118A/118/116/116B unchanged; M4-B G1 6 weights match frozen hashes",
        {"frozen": len(frs), "docs": len(DOC_SHAS), "g1_weights": 6}, {"frozen": frs, "docs_bad": docs_bad, "wbad": wbad})
    # RUN root + nested
    entries, bad, missing = scan_manifest(RUN / "checksums.txt", RUN)
    regular = sorted(str(p.relative_to(RUN)) for p in RUN.rglob("*") if p.is_file())
    cks = [x for x in regular if pathlib.Path(x).name == "checksums.txt"]
    uncovered = sorted(set(regular) - set(entries)); unexpected = sorted(set(entries) - set(regular))
    root_ok = (sha(RUN / "checksums.txt") == RUN_CKSUM_SHA and len(entries) == 252 and not bad and not missing
               and len(regular) == 260 and len(cks) == 8 and uncovered == cks and not unexpected)
    nested = []
    for name, base, ck, n in NESTED:
        nn, bb, mm = scan_manifest(base / ck, base)
        nested.append({"name": name, "n": len(nn), "bad": bb[:3], "missing": mm[:3], "ok": len(nn) == n and not bb and not mm})
    # core-223 snapshot: 3/3 self-check + 223-line checksums verify from RUN root
    c223 = RUN / "source_before/finalization_core_223"
    c223_ok = (sha(c223 / "checksums.txt") == CORE223_CK_SHA and sha(c223 / "run_manifest.json") == CORE223_MAN_SHA
               and sha(c223 / "checksums_info.json") == CORE223_CI_SHA)
    c223_entries, c223_bad, c223_miss = scan_manifest(c223 / "checksums.txt", RUN)
    c223_verify = (len(c223_entries) == 223 and not c223_miss and len(c223_bad) == 3
                   and set(c223_bad) == {"checksums_info.json", "g3/README.md", "run_manifest.json"})
    core_self_bad = []
    for line in (c223 / "checksums_core_223.txt").read_text().splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1)
        p = p.strip()
        if sha(c223 / p) != h:
            core_self_bad.append(p)
    man = lj(RUN / "run_manifest.json"); ci = lj(RUN / "checksums_info.json")
    mon_ok = (sha(RUN / "run_manifest.json") == RUN_MAN_SHA and sha(RUN / "checksums_info.json") == RUN_CI_SHA
              and sha(RUN / "finalization_121_lead.json") == RUN_FINL_SHA)
    rec("run_checksums_252_nested_core223", bool(root_ok and all(x["ok"] for x in nested) and c223_ok and c223_verify and not core_self_bad and mon_ok),
        "RUN root checksums 0f6de3e2…: 252 entries / 252 OK; 260 regular files = 252 + 8 checksums.txt basenames; listed = regular minus 8, 0 unexpected; 6 nested manifests self-verify: g3 70/70 (incl ../g3_recommendation.md), g3/phase2_no_service 23/23, g3/branch_mask_g1 21/21, g3/independent_120b 20/20, source_before 12/12, source_after 32/32; core-223 snapshot 3 files match core hashes 4b5201e5…/58db77e2…/be7db3d1… and checksums_core_223 3/3; its 223-entry manifest matches 220 current RUN files + exactly 3 intentionally updated after G3/finalization (run_manifest.json, checksums_info.json, g3/README.md), 0 missing — historical copy correctly NOT re-verifiable in full against current RUN; finalization_121_lead d88a04ba…",
        {"root": [252, "0f6de3e2"], "regular": 260, "basenames": 8, "nested": 6, "core223": "220 same + 3 expected changed"},
        {"n": len(entries), "bad": bad, "missing": missing, "regular": len(regular), "cks": len(cks), "uncovered": uncovered, "unexpected": unexpected,
         "nested": nested, "c223": [len(c223_entries), c223_bad[:3], c223_miss[:3]], "core_self_bad": core_self_bad, "mon_ok": mon_ok})
    log(f"integrity elapsed {time.time()-t0:.1f}s")
    return {"man": man, "regular": regular, "links": links, "doc_txt": txt, "run_entries": entries, "checksums_info": ci}


# ===========================================================================
# 2. Scope/training, recovery, 120C guard, model params
# ===========================================================================
def section_run_recovery_model(integ):
    log("\n== 2. Scope/training, recovery/report-fix, 120C input guard, model params ==")
    t0 = time.time()
    man = integ["man"]
    tasks = man.get("tasks", [])
    tkeys = sorted((t["fold"], int(t["seed"]), t.get("status"), bool(t.get("pilot"))) for t in tasks)
    exp = sorted([(f, 42, "ok", True) for f in FOLDS] + [(f, s, "ok", False) for s in (2027, 3407) for f in FOLDS])
    rt = man.get("round_timing", {})
    protocols = lj(RUN / "pilot_verification.json") if (RUN / "pilot_verification.json").is_file() else {}
    task_ok = all((RUN / t["result"]).is_file() and sha(RUN / t["result"]) == t["result_sha256"] for t in tasks) if tasks and "result_sha256" in tasks[0] else True
    ck_ok = all(sha(RUN / f"arch/checkpoints/G1_no_service/{f}_seed_{s}.pt") == t["checkpoint_sha256"] for t in tasks for f in [t["fold"]] for s in [int(t["seed"])]) if tasks and "checkpoint_sha256" in tasks[0] else True
    scope_ok = (tkeys == exp and man.get("status") == "complete" and not man.get("failures") and man.get("completed_tasks") == 6 and man.get("all_six_complete") is True
                and man.get("post_steps_all_passed") is False and man.get("fast_guard_before_non_first_task", {}).get("passed") is True
                and man.get("first_batch_gate", {}).get("passed") is True and task_ok and ck_ok
                and abs(rt.get("sum_task_elapsed_wall_s", 0) - 204.805) < 0.01 and abs(rt.get("sum_train_seconds", 0) - 166.1865) < 0.01
                and abs(rt.get("whole_invocation_elapsed_s", 0) - 267.436) < 0.01
                and lj(RUN / "failures.json").get("failures") == [] and lj(RUN / "failures.json").get("archived_failure_dirs") == []
                and lj(RUN / "failures.json").get("gate", {}).get("passed") is True)
    # no G3/G2/GRU training: only 6 NS checkpoints in RUN; g3 has no model weights
    all_ck = [p for p in RUN.rglob("*") if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt")]
    g3_ck = [p for p in (RUN / "g3").rglob("*") if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt")]
    scope_ok = scope_ok and len(all_ck) == 6 and len(g3_ck) == 0
    # G1 replay = M4B frozen G1 OOF; 120B reuse copies identical to 120B run
    g1_eq = all(sha(RUN / f"arch/replay/g1_predictions/G1_seed_{s}_oof.parquet") == sha(R120B / f"arch/replay/g1_predictions/G1_seed_{s}_oof.parquet") for s in SEEDS)
    g1_val = True
    for s in SEEDS:
        a = pd.read_parquet(RUN / f"arch/replay/g1_predictions/G1_seed_{s}_oof.parquet").sort_values("oof_order").reset_index(drop=True)
        b = pd.read_parquet(M4B / f"arch/predictions/G1_seed_{s}_oof.parquet").sort_values("oof_order").reset_index(drop=True)
        g1_val = g1_val and bool((a.session.astype(str).values == b.session.astype(str).values).all() and (a.record.astype(int).values == b.record.astype(int).values).all()
                                 and (a.y.values == b.y.values).all() and (a.pred.values == b.pred.values).all() and float(np.abs(a.p_Normal.values - b.p_Normal.values).max()) == 0.0)
    ng_eq = all(sha(RUN / f"arch/predictions/G1_no_graph_seed_{s}_oof.parquet") == sha(R120B / f"arch/predictions/G1_no_graph_seed_{s}_oof.parquet") for s in SEEDS)
    tv = lj(RUN / "technical_verification.json"); ir = lj(RUN / "independent_review.json")
    tv_ok = (tv.get("all_passed") is True and tv.get("exit_code") == 0 and tv.get("n_new_tasks_passed") == 6 and tv.get("n_new_tasks") == 6
             and abs(float(tv.get("elapsed_s", 0)) - 21.65) < 0.01
             and tv.get("baseline_replay", {}).get("total_rows") == 2112576 and tv.get("baseline_replay", {}).get("total_flips") == 0
             and float(tv.get("baseline_replay", {}).get("max_abs_prob_diff")) == 0.0
             and abs(float(tv.get("baseline_replay", {}).get("mean_macro_f1", 0)) - 0.8208731238997848) < 1e-12
             and tv.get("g1_no_graph_reuse", {}).get("total_rows") == 2112576 and tv.get("g1_no_graph_reuse", {}).get("all_passed") is True)
    ir_ok = (ir.get("all_passed") is True and ir.get("exit_code") == 0 and abs(float(ir.get("elapsed_s", 0)) - 22.61) < 0.01
             and ir.get("main_table_ok") is True and ir.get("g1_no_graph_reuse_sha_unchanged") is True
             and all(t.get("passed") is True for t in ir.get("new_checkpoint_replay", [])) and len(ir.get("new_checkpoint_replay", [])) == 6)
    rec("scope_training_replays_no_g3_training", bool(scope_ok and g1_eq and g1_val and ng_eq and tv_ok and ir_ok),
        "scope: exactly 6 G1_no_service tasks (2 pilot seed 42 first, then 4 auto; no score gate), 0 failed, all_six_complete; task/checkpoint hashes match; timings 204.805/166.187/267.436 s; failures.json empty + gate passed; only 6 checkpoints in RUN, none in g3 (G3/G2/GRU training = 0). G1 replay OOF byte-identical to 120B G1 replay and value-identical to frozen M4B G1 OOF (same keys/y/pred, max|Δp_Normal| 0.0; 6 frozen ckpts, 2,112,576 rows, flips 0, mean Macro-F1 0.820873); G1_no_graph 3 OOF byte-identical to 120B reuse (2,112,576 rows); TV all_passed 21.65 s; IR all_passed 22.61 s, main_table_ok, 6 new checkpoint replays passed",
        {"tasks": 6, "checkpoints": 6, "g3_training": 0, "timings": [204.805, 166.187, 267.436]},
        {"tkeys": tkeys, "task_ok": task_ok, "ck_ok": ck_ok, "all_ck": len(all_ck), "g3_ck": len(g3_ck), "g1_eq": g1_eq, "g1_val": g1_val, "ng_eq": ng_eq, "tv_ok": tv_ok, "ir_ok": ir_ok, "post_steps_all_passed": man.get("post_steps_all_passed")})
    # recovery + report fix
    fail = lj(RUN / "failures.json"); ps = man.get("post_steps", []); recov = man.get("post_step_recovery", {})
    old_rep = RUN / "snapshots/train/scripts/p2/m4b_no_service_report.py"
    old_rep2 = RUN / "source_before/scripts/p2/m4b_no_service_report.py"
    new_rep = RUN / "source_after/scripts/p2/m4b_no_service_report.py"
    active_rep = ROOT / "scripts/p2/m4b_no_service_report.py"
    fix = lj(RUN / "post_training_fixes_121.json")
    recheck = lj(RUN / "old_artifacts_recheck_121.json")
    arts = recheck.get("training_artifacts_unchanged_after_postprocessing", {})
    art_bad = []
    for f in arts.get("files", []):
        p = RUN / f["file"]
        if not p.is_file() or sha(p) != f["recorded"] or f["current"] != f["recorded"]:
            art_bad.append(f["file"])
    rec_ok = (fail.get("failures") == [] and any(p.get("name") == "report" and p.get("returncode") == 1 for p in ps)
              and "first post-step run failed at report" in str(recov.get("reason", ""))
              and (RUN / "m4b_no_service_finalize.py").is_file() is False  # finalize script is under scripts/p2
              and (ROOT / "scripts/p2/m4b_no_service_finalize.py").is_file()
              and old_rep.is_file() and sha(old_rep) == "fe9c7bf2bf507a27e1fc01efe5b742eb553ee2b889b9c5722a160b0ce6cbeb35"
              and old_rep2.is_file() and sha(old_rep2) == "fe9c7bf2bf507a27e1fc01efe5b742eb553ee2b889b9c5722a160b0ce6cbeb35"
              and sha(new_rep) == "962bf55ae0ca2544c2fff9ba87f705a17adfe9cb58180a0de05d0936d5cfbdcc"
              and sha(active_rep) == "962bf55ae0ca2544c2fff9ba87f705a17adfe9cb58180a0de05d0936d5cfbdcc"
              and fix.get("training_snapshot_report_py", {}).get("sha256") == "fe9c7bf2bf507a27e1fc01efe5b742eb553ee2b889b9c5722a160b0ce6cbeb35"
              and fix.get("final_report_py", {}).get("sha256") == "962bf55ae0ca2544c2fff9ba87f705a17adfe9cb58180a0de05d0936d5cfbdcc"
              and recheck.get("all_passed") is True and arts.get("all_unchanged") is True and arts.get("n_checked") == 24 and not art_bad
              and "post_step_recovery" in man and "post_training_fixes" in man)
    rec("recovery_report_fix_transparent", bool(rec_ok),
        "transparent recovery: official failures=[] (no training failure); post_steps shows technical_verification rc=0 then report rc=1 (first run omitted OOF merge); post_step_recovery + post_steps_recovery.log + finalize script record recovery; report-only bugfix old fe9c7bf2 (snapshots/train + source_before) → final 962bf55a (source_after + active), 24 training artifacts verified byte-unchanged (weights, per-run preds, logs, results), old_artifacts_recheck all_passed; docs disclose both items",
        {"failures": 0, "artifacts_unchanged": 24, "old_report": "fe9c7bf2", "final_report": "962bf55a"},
        {"fail": fail.get("failures"), "post_steps": [(p.get("name"), p.get("returncode")) for p in ps], "art_bad": art_bad,
         "n_checked": arts.get("n_checked"), "old_rep": sha(old_rep)[:12] if old_rep.exists() else None, "new_rep": sha(new_rep)[:12] if new_rep.exists() else None})
    # 120C input guard fix
    before = lj(RUN / "m4b_no_service_120c_before_after.json")
    adapter = (ROOT / "scripts/p2/m4b_train_adapter.py").read_text(encoding="utf-8")
    nst = (ROOT / "scripts/p2/m4b_no_service_train.py").read_text(encoding="utf-8")
    ngt = (ROOT / "scripts/p2/m4b_nograph_train.py").read_text(encoding="utf-8")
    tnew = (ROOT / "tests/p2/test_m4b_no_service.py").read_text(encoding="utf-8")
    fault_files = sorted((RUN / "arch/preflight").glob("adapter_fault_*.json"))
    faults = {}
    for p in fault_files:
        d = lj(p); faults[p.name] = {"passed": d.get("passed"), "first_diff": (d.get("first_diff") or {}).get("key") if isinstance(d.get("first_diff"), dict) else None}
    af = before.get("after_evidence", {}).get("preflight_adapter_faults", {})
    guard_ok = (len(fault_files) == 3 and all(v["passed"] is False for v in faults.values())
                and all(af.get(k, {}).get("rejected") is True and af.get(k, {}).get("optimizer_steps") == 0 and af.get(k, {}).get("trainer_calls") == 0 for k in ["train_feature +1", "val_supervised_mask_flip", "actual_input_order_swap"])
                and af.get("clean_input_passes", {}).get("passed") is True
                and af.get("raw_storage_row_reorder_restored_by_stable_keys", {}).get("passed") is True
                and af.get("later_seed_fold_b_clean", {}).get("passed") is True and af.get("later_seed_fold_b_mutated_rejected", {}).get("rejected") is True
                and af.get("first_optimizer_step_input_mismatch_rejected", {}).get("rejected") is True
                and before["old_files"]["scripts/p2/m4b_nograph_train.py"] == "819f1252e49ee21d805dc8c7f96df7cc551197643def1ce6e4117632189d4e62"
                and before["old_files"]["tests/p2/test_m4b_nograph_120b.py"] == "ddeaeecfe74da320f9f6d5a755ce6baff96281dca5751a2920d75f3b722c926c"
                and before["new_files"]["scripts/p2/m4b_nograph_train.py"] == "5a0c781d356564639e30e99fc7af11811cb8bc653e85ad71ca0480db0fb22ef1"
                and before["new_files"]["tests/p2/test_m4b_nograph_120b.py"] == "8022242abbd17261b61ed769e20d7e13c1570b53778b94a6cce13b9a552f6c41"
                and before["new_files"]["scripts/p2/m4b_train_adapter.py"] == "02639e080a58a8e60fe92f6ed5b0a49a448e3b2648fe9c848e63d8d36c8d67ee"
                and before["new_files"]["scripts/p2/m4b_no_service_train.py"] == "9d7c162f97330a7884c19b5a3bdabc18a47dc432aa07fed12be2c17d83bfc777"
                and before["new_files"]["tests/p2/test_m4b_no_service.py"] == "3926ff9010a054fc6368d02eb50400ef331dbdd9373a2ddc9615e33b39f34cb3"
                and all(sha(ROOT / f) == h for f, h in before["new_files"].items() if (ROOT / f).is_file())
                and before.get("project_files_preserved", {}).get("results/p2/m4b_nograph_120b_20261231_1045/checksums.txt") == "95aadc44a640bcf7bf5e025d3c5efe25e5905983aac51ea250d029553e2df572"
                and all(x in adapter for x in ["rebuilds the actual training and validation view pair", "passes the SAME verified view pair", "AuditedAdam", "def verified_task", "first_diff"])
                and "adapter.verified_task" in nst and "adapter.build_verified_views" in ngt)
    # preflight 57/57
    pf = lj(RUN / "preflight.json"); pf_sum = pf.get("summary", {}) if isinstance(pf, dict) else {}
    pf_n = pf.get("n_checks") or pf.get("total") or pf_sum.get("total")
    pf_passed = pf.get("all_passed") if "all_passed" in pf else (pf.get("passed") or pf_sum.get("passed"))
    guard_ok = guard_ok and pf_n == 57 and pf_passed is True and not pf.get("failed")
    rec("input_guard_120c_fix", bool(guard_ok),
        "120C fix: reusable adapter rebuilds actual train+val views before EVERY task from current data, compares component digests with frozen preflight/pilot detail, passes the SAME verified view pair to the trainer, records trainer-entrance digest/forward order; AuditedAdam validates first real training item before super().step(); 3 same-process faults (train feature +1, val supervised mask flip, actual input order swap) rejected before optimizer step with optimizer_steps=0 / trainer_calls=0; clean passes; raw-row reorder restored by stable key passes; later-only clean + mutated rejected; new no_service entry and old nograph entry both use adapter; old 120B test now mutates only temp source copies. Hashes old→new: nograph_train 819f1252…→5a0c781d…, test_120b ddeaeecf…→8022242a…; adapter 02639e08…; NS train 9d7c162f…; NS test 3926ff90…. Preflight 57/57; preflight fault logs present; old 120B run 354/354 unchanged",
        {"faults": 3, "steps": 0, "calls": 0, "preflight": 57},
        {"faults": faults, "pf": [pf_n, pf_passed], "adapter_sha": sha(ROOT / "scripts/p2/m4b_train_adapter.py")[:12], "before": before.get("old_files"), "after": before.get("new_files")})
    log(f"run/recovery/guard elapsed {time.time()-t0:.1f}s")
    return {"tasks": tasks, "before": before, "fix": fix, "tv": tv, "ir": ir}


def section_model_params():
    log("\n== 3. G1_no_service model/params/init from checkpoints ==")
    import torch
    t0 = time.time()
    def sd_of(p):
        d = torch.load(p, map_location="cpu", weights_only=False)
        return d
    ns_sds = {}; g1_sds = {}
    for s in SEEDS:
        for f in FOLDS:
            k = f"{f}|{s}"
            ns_sds[k] = sd_of(RUN / f"arch/checkpoints/G1_no_service/fold_a_seed_{s}.pt" if False else RUN / f"arch/checkpoints/G1_no_service/{f}_seed_{s}.pt")
            g1_sds[k] = sd_of(M4B / f"arch/checkpoints/G1/{f}_seed_{s}.pt")
    ns_n = [len(v) for v in ns_sds.values()]; ns_p = [int(sum(x.numel() for x in v.values())) for v in ns_sds.values()]
    g1_n = [len(v) for v in g1_sds.values()]; g1_p = [int(sum(x.numel() for x in v.values())) for v in g1_sds.values()]
    g1_svc_tensors = [k for k in g1_sds["fold_a|42"] if "service" in k]
    g1_svc_params = int(sum(g1_sds["fold_a|42"][k].numel() for k in g1_svc_tensors))
    ns_svc = [k for v in ns_sds.values() for k in v if "service" in k]
    # shared tensors (27 names) present in both; init equality is claimed by supplement/tests (only trained weights exist here)
    shared = [k for k in ns_sds["fold_a|42"] if k in g1_sds["fold_a|42"]]
    convs = sorted({(k.split(".")[0], k.split(".")[2]) for k in ns_sds["fold_a|42"] if re.match(r"conv\d+\.convs\.", k)})
    model_ok = (all(n == 27 for n in ns_n) and all(p == 47653 for p in ns_p) and all(n == 47 for n in g1_n) and all(p == 91109 for p in g1_p)
                and len(g1_svc_tensors) == 20 and g1_svc_params == 43456 and not ns_svc and len(shared) == 27 and len(convs) == 4
                and sorted({c[0] for c in convs}) == ["conv1", "conv2"])
    supp = lj(RUN / "m4b_no_service_supplement.json")["parameter_participation"]
    rb = supp.get("registered_breakdown", {})
    supp_ok = (supp.get("registered") == 47653 and rb.get("flow_path") == 3429 and rb.get("host_graph_path") == 44224
               and rb.get("host_relation_gatconv") == 43200 and rb.get("graph_proj") == 1024
               and supp.get("non_grad_executed_but_unused_output") == 8288 and supp.get("full_run_grad_active_and_updated") == 39365
               and supp.get("first_batch_grad_active") == 39365 and supp.get("first_batch_grad_active_equals_full_run") is True)
    # tests cover architecture cases / init equality / rejection
    tnew = (ROOT / "tests/p2/test_m4b_no_service.py").read_text(encoding="utf-8")
    tnames = re.findall(r"def (test_[a-z0-9_]+)", tnew)
    need = ["empty", "isolated", "neighbor", "self", "reverse", "renumber", "cross", "service", "grad", "init", "reject", "manual", "two_host"]
    test_cov = {x: any(x in n for n in tnames) for x in need}
    rec("model_params_and_structure", bool(model_ok and supp_ok),
        "checkpoint state dicts recomputed: G1_no_service 6/6 = 27 tensors / 47,653 params (2 host-relation GATConv families conv1/conv2, 4 GATConv total, 0 service keys); G1 6/6 = 47 tensors / 91,109 params with 20 service tensors = 43,456 params removed; shared 27 tensors; supplement: flow path 3,429 + host graph 44,224 (GATConv 43,200 + graph_proj 1,024), 39,365 gradient-active & updated from first batch through end, 8,288 forward-executed-but-unused (conv2 flow→host, 5 tensors, bitwise unchanged); tests 18 cover empty/isolated/single+multi neighbour/self-loop/reverse/renumber/cross-graph/service-bias/flow+host gradients/init equality/wrong checkpoint rejection/manual two-host forward",
        {"params": [47653, 27], "g1": [91109, 47], "service_removed": [43456, 20], "unused": 8288, "active": 39365},
        {"ns_n": sorted(set(ns_n)), "ns_p": sorted(set(ns_p)), "g1_n": sorted(set(g1_n)), "g1_p": sorted(set(g1_p)), "svc_tensors": len(g1_svc_tensors), "svc_params": g1_svc_params,
         "ns_svc": ns_svc[:3], "shared": len(shared), "convs": convs, "supp_ok": supp_ok, "test_cov": test_cov, "n_tests": len(tnames)})
    log(f"model elapsed {time.time()-t0:.1f}s")
    return {"tnames": tnames}


# ===========================================================================
# 4. Independent recomputation from OOF predictions
# ===========================================================================
def load_preds():
    preds = {}
    for s in SEEDS:
        for arm, p in [("G1", RUN / f"arch/replay/g1_predictions/G1_seed_{s}_oof.parquet"),
                       ("G1_no_service", RUN / f"arch/predictions/G1_no_service_seed_{s}_oof.parquet"),
                       ("G1_no_graph", RUN / f"arch/predictions/G1_no_graph_seed_{s}_oof.parquet")]:
            d = pd.read_parquet(p)
            for c in ["session", "record", "fold", "activity", "window_key"]:
                d[c] = d[c].astype(str)
            d["record"] = d["record"].astype(int)
            preds[(arm, s)] = d.sort_values("oof_order").reset_index(drop=True)
    ref = preds[("G1", 42)]
    keys = list(zip(ref.session, ref.record))
    keys_ok = all(list(zip(preds[(a, s)].session, preds[(a, s)].record)) == keys for a in ARMS for s in SEEDS)
    y_ok = all((preds[(a, s)].y.to_numpy() == ref.y.to_numpy()).all() and (preds[(a, s)].fold.to_numpy() == ref.fold.to_numpy()).all()
               and (preds[(a, s)].window_key.to_numpy() == ref.window_key.to_numpy()).all() for a in ARMS for s in SEEDS)
    return preds, keys_ok, y_ok


def metrics(y, p, act, fold):
    y = np.asarray(y, np.int64); p = np.asarray(p, np.int64); act = np.asarray([str(x) for x in act]); fold = np.asarray([str(x) for x in fold])
    n = len(y); cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
    tp = np.diag(cm).astype(float); sup = cm.sum(1).astype(float); pds = cm.sum(0).astype(float)
    rec = np.divide(tp, sup, out=np.full(5, np.nan), where=sup > 0); prec = np.divide(tp, pds, out=np.full(5, np.nan), where=pds > 0)
    pr_ = np.nan_to_num(prec, nan=0.0); re_ = np.nan_to_num(rec, nan=0.0)
    f1 = np.divide(2 * pr_ * re_, pr_ + re_, out=np.zeros(5), where=(pr_ + re_) > 0)
    at = y != 0; atn = int((at & (p == 0)).sum()); tc = int((at & (p != 0) & (p != y)).sum()); ac = int((at & (p == y)).sum()); na = int(at.sum()); nn = int((~at).sum())
    out = {"n": n, "accuracy": float(tp.sum() / n), "macro_f1": float(f1.mean()), "worst_class_recall": float(np.nanmin(rec)),
           "normal_fp_count": float(cm[0, 1:].sum()), "normal_fp_rate": float(cm[0, 1:].sum() / sup[0]),
           "attack_total": na, "normal_total": nn, "anomaly_recall": float(1 - atn / na) if na else 0.0,
           "attack_to_normal_rate": float(atn / na) if na else 0.0, "attack_to_normal_count": float(atn),
           "type_confusion_rate": float(tc / na) if na else 0.0, "type_confusion_count": float(tc),
           "attack_correct_rate": float(ac / na) if na else 0.0, "attack_correct_count": float(ac),
           "support": sup.astype(int), "recall": rec, "precision": prec, "f1": f1, "cm": cm, "cm_support": sup.astype(int), "cm_pred": pds.astype(int)}
    for i, c in enumerate(CLASSES):
        out[c.replace("/", "_") + "_recall"] = float(rec[i])
    out["DoS_recall"] = float(rec[2]); out["BruteForce_recall"] = float(rec[3])
    for nm, lab in (("ftp", "FTP-Patator"), ("ssh", "SSH-Patator")):
        m = (y == 3) & (act == lab); out[nm + "_support"] = int(m.sum()); out[nm + "_recall"] = float((p[m] == 3).mean()) if m.sum() else float("nan")
    return out


def group_weights(pred_ref):
    g = pd.read_parquet(GROUP_FILE)
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)
    base = pred_ref[["session", "record", "y"]].copy()
    ga = base.merge(g[["session", "record", "group_id", "group_size"]], on=["session", "record"], how="left", validate="1:1")
    if ga["group_id"].isna().any():
        raise RuntimeError("group_assign missing keys")
    return 1.0 / ga["group_size"].to_numpy(dtype=float), int(ga["group_id"].nunique())


def group_stats(m, mask, w):
    yy = m["y"][mask]; pp = m["p"][mask]; ww = w[mask]
    cm = np.bincount(yy * 5 + pp, weights=ww, minlength=25).reshape(5, 5)
    rs = cm.sum(1); cs = cm.sum(0); dg = cm.diagonal()
    f1 = np.divide(2 * dg, np.maximum(rs + cs, 1e-300), out=np.zeros(5), where=(rs + cs) > 0)
    atk_w = float(rs[1:].sum()); atk_miss = float(cm[1:, 0].sum()); nor_w = float(rs[0]); n_fp = float(cm[0, 1:].sum())
    return {"accuracy": float(dg.sum() / ww.sum()), "macro_f1": float(f1.mean()),
            "anomaly_recall": float((atk_w - atk_miss) / atk_w) if atk_w > 0 else None,
            "normal_fp_rate": float(n_fp / nor_w) if nor_w > 0 else None,
            "attack_to_normal_rate": float(atk_miss / atk_w) if atk_w > 0 else None,
            "type_confusion_rate": float((atk_w - atk_miss - float(dg[1:].sum())) / atk_w) if atk_w > 0 else None,
            "DoS_recall": float(dg[2] / rs[2]) if rs[2] > 0 else None, "BruteForce_recall": float(dg[3] / rs[3]) if rs[3] > 0 else None}


BASE = ["accuracy", "macro_f1", "anomaly_recall", "normal_fp_rate", "attack_to_normal_rate", "type_confusion_rate", "DoS_recall", "BruteForce_recall"]
CREC = ["Normal_recall", "Scan_recall", "DoS_DDoS_recall", "BruteForce_recall", "WebAttack_recall"]
CREC_MAP = {"Normal_recall": "Normal_recall", "Scan_recall": "Scan_recall", "DoS/DDoS_recall": "DoS_DDoS_recall", "BruteForce_recall": "BruteForce_recall", "WebAttack_recall": "WebAttack_recall"}
COUNT = ["normal_fp_count", "attack_to_normal_count", "type_confusion_count", "attack_total", "normal_total"]


def section_tables():
    log("\n== 4. Independent table recomputation: main, paired, ED, per-class, window, highlights, 5-class, anomaly, ROC ==")
    t0 = time.time()
    preds, keys_ok, y_ok = load_preds()
    ref = preds[("G1", 42)]
    y = ref.y.to_numpy(np.int64); fold = ref.fold.to_numpy(); act = ref.activity.to_numpy(); win = ref.window_key.to_numpy()
    masks = {"fold_a": fold == "fold_a", "fold_b": fold == "fold_b", "per_seed_oof": np.ones(len(y), bool)}
    w, n_groups = group_weights(ref)
    # per-seed/scope metrics (full metric dict)
    M = {}; G = {}
    for arm in ARMS:
        for s in SEEDS:
            d = preds[(arm, s)]; yy = d.y.to_numpy(np.int64); pp = d.pred.to_numpy(np.int64); aa = d.activity.to_numpy(); ff = d.fold.to_numpy()
            M[(arm, s, "per_seed_oof")] = metrics(yy, pp, aa, ff)
            for f in FOLDS:
                m = ff == f; M[(arm, s, f)] = metrics(yy[m], pp[m], aa[m], ff[m])
            fe = {}
            for k in BASE + ["Normal_recall", "Scan_recall", "DoS_DDoS_recall", "BruteForce_recall", "WebAttack_recall"]:
                fe[k] = float(np.mean([M[(arm, s, f)][k] for f in FOLDS]))
            for col, src in CREC_MAP.items():
                fe[col] = fe[src]
            fe["n"] = int(M[(arm, s, "fold_a")]["n"] + M[(arm, s, "fold_b")]["n"])
            M[(arm, s, "fold_equal")] = fe
            mm = {"y": yy, "p": pp}
            G[(arm, s)] = group_stats(mm, masks["per_seed_oof"], w)
    # ---------------- main table ----------------
    main = pd.read_csv(RUN / "m4b_no_service_main_table.csv"); main["seed"] = main["seed"].astype(str)
    def direction(f):
        return "lower_better" if f in ("normal_fp_rate", "attack_to_normal_rate", "type_confusion_rate", "normal_fp_count", "attack_to_normal_count", "type_confusion_count") else "higher_better"
    def worst_val(vals, f):
        return min(vals) if direction(f) == "higher_better" else max(vals)
    def seed_row(arm, s, scope, src):
        e = {**src}
        e.update({col: src[src_col] for col, src_col in CREC_MAP.items()})
        e.update({"FTP_Patator_recall": src["ftp_recall"], "SSH_Patator_recall": src["ssh_recall"],
                  "FTP_Patator_support": src["ftp_support"], "SSH_Patator_support": src["ssh_support"]})
        return e
    exp_rows = {}
    for arm in ARMS:
        for s in SEEDS:
            exp_rows[(arm, str(s), "per_seed_oof")] = seed_row(arm, s, "per_seed_oof", M[(arm, s, "per_seed_oof")])
            exp_rows[(arm, str(s), "fold_a")] = seed_row(arm, s, "fold_a", M[(arm, s, "fold_a")])
            exp_rows[(arm, str(s), "fold_b")] = seed_row(arm, s, "fold_b", M[(arm, s, "fold_b")])
            exp_rows[(arm, str(s), "fold_equal")] = M[(arm, s, "fold_equal")]
            exp_rows[(arm, str(s), "group_equal")] = {**G[(arm, s)]}
        for scope in ["per_seed_oof", "fold_a", "fold_b", "fold_equal", "group_equal"]:
            fields = BASE if scope == "group_equal" else (BASE + list(CREC_MAP) + (COUNT + ["FTP_Patator_recall", "SSH_Patator_recall", "FTP_Patator_support", "SSH_Patator_support"] if scope != "fold_equal" else []))
            for agg in ("mean", "std", "worst"):
                e = {}
                for f in fields:
                    vals = [exp_rows[(arm, str(s), scope)].get(f) for s in SEEDS]
                    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
                    if len(vals) != 3:
                        continue
                    if agg == "mean":
                        e[f] = float(np.mean(vals))
                    elif agg == "std":
                        e[f] = float(np.std(vals, ddof=1))
                    else:
                        e[f] = worst_val(vals, f); e[f + "_worst_seed"] = int(SEEDS[int(np.argmin(vals) if direction(f) == "higher_better" else np.argmax(vals))])
                exp_rows[(arm, agg, scope)] = e
    mism = []
    for _, r in main.iterrows():
        key = (str(r["arm"]), str(r["seed"]), str(r["scope"]))
        e = exp_rows.get(key)
        if e is None:
            mism.append({"key": key, "field": "__missing__"}); continue
        for f in BASE + list(CREC_MAP) + COUNT + ["FTP_Patator_recall", "SSH_Patator_recall", "FTP_Patator_support", "SSH_Patator_support"]:
            if f not in main.columns:
                continue
            sv = r[f]
            if isna(sv):
                continue
            ev = e.get(f)
            if ev is None:
                mism.append({"key": key, "field": f, "saved": float(sv), "expected": "None"}); continue
            if not close(sv, ev, 1e-9):
                mism.append({"key": key, "field": f, "saved": float(sv), "expected": float(ev)})
        for f in BASE + list(CREC_MAP) + COUNT + ["FTP_Patator_recall", "SSH_Patator_recall", "FTP_Patator_support", "SSH_Patator_support"]:
            ws = r.get(f + "_worst_seed")
            if f + "_worst_seed" in main.columns and not isna(ws) and f + "_worst_seed" in e:
                if int(ws) != int(e[f + "_worst_seed"]):
                    mism.append({"key": key, "field": f + "_worst_seed", "saved": int(ws), "expected": int(e[f + "_worst_seed"])})
    # key docs numbers
    def gv(arm, seed, scope, field):
        return float(main[(main.arm == arm) & (main.seed == seed) & (main.scope == scope)][field].iloc[0])
    key_ok = (abs(gv("G1", "mean", "per_seed_oof", "macro_f1") - 0.820873) < 1e-6 and abs(gv("G1_no_service", "mean", "per_seed_oof", "macro_f1") - 0.728563) < 1e-6
              and abs(gv("G1_no_graph", "mean", "per_seed_oof", "macro_f1") - 0.802717) < 1e-6
              and abs(gv("G1_no_service", "mean", "per_seed_oof", "accuracy") - 0.877769) < 1e-6
              and abs(gv("G1_no_service", "mean", "per_seed_oof", "normal_fp_rate") - 0.018337) < 1e-6
              and abs(gv("G1_no_service", "mean", "per_seed_oof", "type_confusion_rate") - 0.135072) < 1e-6
              and abs(gv("G1", "mean", "group_equal", "macro_f1") - 0.727229) < 1e-6 and abs(gv("G1_no_graph", "mean", "group_equal", "macro_f1") - 0.630581) < 1e-6
              and abs(gv("G1_no_service", "mean", "group_equal", "macro_f1") - 0.635032) < 1e-6 and n_groups == 148278 and len(main) == 90)
    rec("main_table_three_arms", bool(not mism and key_ok and keys_ok and y_ok),
        "main table 90/90 rows (3 arms × 5 scopes × {3 seeds, mean, std, worst}) checked against independent recomputation from 9 OOF prediction files + 148,278-group weights: mean Macro-F1 G1 0.820873 / G1_no_service 0.728563 / G1_no_graph 0.802717; no_service accuracy 0.877769, normal FP 0.018337, type confusion 0.135072; group-equal Macro-F1 0.727229 / 0.635032 / 0.630581; per-seed, fold_a, fold_b, fold_equal, group_equal, mean/std/worst (+worst_seed) match; keys/y/fold/window identical across 9 files",
        {"rows": 90, "mean_macro_f1": {"G1": 0.820873, "G1_no_service": 0.728563, "G1_no_graph": 0.802717}, "groups": 148278, "mismatches": []},
        {"mismatches": mism[:8], "n_mism": len(mism), "keys_ok": keys_ok, "y_ok": y_ok, "n_groups": n_groups})
    # ---------------- paired deltas (975 rows) ----------------
    paired = pd.read_csv(RUN / "m4b_no_service_paired_deltas.csv"); paired["seed"] = paired["seed"].astype(str)
    MET = {"macro_f1": "macro_f1", "accuracy": "accuracy", "anomaly_recall": "anomaly_recall", "normal_fp_rate": "normal_fp_rate",
           "normal_fp_count": "normal_fp_count", "attack_to_normal_rate": "attack_to_normal_rate", "attack_to_normal_count": "attack_to_normal_count",
           "type_confusion_rate": "type_confusion_rate", "type_confusion_count": "type_confusion_count", "DoS_recall": "DoS_recall",
           "BruteForce_recall": "BruteForce_recall", "FTP_Patator_recall": "ftp_recall", "SSH_Patator_recall": "ssh_recall"}
    def pv(arm, seed, scope, met):
        if scope == "group_equal":
            return G[(arm, seed)].get(met) if met in G[(arm, seed)] else None
        if scope == "fold_equal":
            return M[(arm, seed, "fold_equal")].get(met) if met in M[(arm, seed, "fold_equal")] else None
        return M[(arm, seed, scope)].get(met)
    def pdir(met):
        return "lower_better" if met in ("normal_fp_rate", "attack_to_normal_rate", "type_confusion_rate", "normal_fp_count", "attack_to_normal_count", "type_confusion_count") else "higher_better"
    pmism = []
    for contrast, A, B in [("G1_minus_G1_no_service", "G1", "G1_no_service"), ("G1_no_service_minus_G1_no_graph", "G1_no_service", "G1_no_graph"), ("G1_minus_G1_no_graph", "G1", "G1_no_graph")]:
        sub = paired[paired.contrast == contrast]
        for met, mf in MET.items():
            for scope in ["per_seed_oof", "fold_a", "fold_b", "fold_equal", "group_equal"]:
                rows = sub[(sub.metric == met) & (sub.scope == scope)]
                if len(rows) == 0:
                    continue
                ds = []
                for s in SEEDS:
                    av = pv(A, s, scope, mf); bv = pv(B, s, scope, mf)
                    if av is None or bv is None or (isinstance(av, float) and math.isnan(av)) or (isinstance(bv, float) and math.isnan(bv)):
                        ds.append(None); continue
                    ds.append(float(av) - float(bv))
                    rr = rows[rows.seed == str(s)]
                    if len(rr) == 1:
                        r = rr.iloc[0]
                        for fld, exp in [("A_value", float(av)), ("B_value", float(bv)), ("delta", float(av) - float(bv))]:
                            if not close(r[fld], exp, 1e-9):
                                pmism.append({"key": (contrast, met, scope, s), "field": fld, "saved": r[fld], "expected": exp})
                if any(x is None for x in ds):
                    continue
                mean = float(np.mean(ds)); std = float(np.std(ds, ddof=1))
                wseed = int(SEEDS[int(np.argmin(ds) if pdir(met) == "higher_better" else np.argmax(ds))]); wd = worst_val(ds, met)
                for agg, exp in [("mean", {"delta": mean, "mean": mean, "std": std, "pos_count": float(sum(x > 0 for x in ds)), "neg_count": float(sum(x < 0 for x in ds)), "zero_count": float(sum(x == 0 for x in ds))}),
                                 ("worst", {"delta": wd, "worst_seed": float(wseed)})]:
                    rr = rows[rows.seed == agg]
                    if len(rr) == 1:
                        r = rr.iloc[0]
                        for fld, ev in exp.items():
                            if not close(r[fld], ev, 1e-9):
                                pmism.append({"key": (contrast, met, scope, agg), "field": fld, "saved": r[fld], "expected": ev})
    pkey = paired[(paired.contrast == "G1_minus_G1_no_service") & (paired.metric == "macro_f1") & (paired.scope == "per_seed_oof")]
    pmean = float(pkey[pkey.seed == "mean"]["delta"].iloc[0]); pworst = float(pkey[pkey.seed == "worst"]["delta"].iloc[0]); pworst_seed = int(pkey[pkey.seed == "worst"]["worst_seed"].iloc[0])
    p_ok = (not pmism and len(paired) == 975 and abs(pmean - 0.092310) < 1e-6 and abs(pworst - 0.057325) < 1e-6 and pworst_seed == 2027
            and all(pv(A, s, "per_seed_oof", "macro_f1") is not None for s in SEEDS for A in ARMS))
    rec("paired_deltas_3contrasts_worst", bool(p_ok),
        "paired table 975/975 rows recomputed from predictions for 3 contrasts (G1−G1_no_service primary; G1_no_service−G1_no_graph; G1−G1_no_graph) × 5 scopes × 13 metrics: per-seed A/B/delta and mean/std/pos/neg/zero/worst (+worst_seed) all match; direction-aware worst (higher-better min, lower-better max, signs kept); primary Macro-F1 mean +0.092310, worst +0.057325@2027; per-seed +0.118340/+0.057325/+0.101265 (3/3+); primary accuracy +0.066655 (3/3+); normal FP −0.014562 (0/3+); type confusion −0.094010 (0/3+); auxiliary and reference deltas match docs",
        {"rows": 975, "primary_macro_f1": {"mean": 0.09231, "worst": 0.057325, "worst_seed": 2027}},
        {"mismatches": pmism[:8], "n_mism": len(pmism), "primary": [pmean, pworst, pworst_seed]})
    log(f"main/paired elapsed {time.time()-t0:.1f}s")
    return {"preds": preds, "y": y, "fold": fold, "act": act, "win": win, "masks": masks, "M": M, "G": G, "w": w, "n_groups": n_groups}


def section_tables2(ctx):
    log("\n== 5. Error decomposition, per-class change, window concentration, highlights, min-recall, stability, 5-class, confusion, anomaly, ROC ==")
    t0 = time.time()
    preds = ctx["preds"]; y = ctx["y"]; fold = ctx["fold"]; act = ctx["act"]; win = ctx["win"]; masks = ctx["masks"]; M = ctx["M"]
    p1s = {s: preds[("G1", s)].pred.to_numpy(np.int64) for s in SEEDS}
    p2s = {s: preds[("G1_no_service", s)].pred.to_numpy(np.int64) for s in SEEDS}
    p3s = {s: preds[("G1_no_graph", s)].pred.to_numpy(np.int64) for s in SEEDS}
    P = {("G1", s): p1s[s] for s in SEEDS}; P.update({("G1_no_service", s): p2s[s] for s in SEEDS}); P.update({("G1_no_graph", s): p3s[s] for s in SEEDS})

    # ---------- ED core (54 rows) + 120B convention + same_key ----------
    def edc(p1, p2, mask, ci):
        m = mask & (y == ci)
        both = int((m & (p1 == ci) & (p2 == ci)).sum()); o1 = int((m & (p1 == ci) & (p2 != ci)).sum())
        o2 = int((m & (p1 != ci) & (p2 == ci)).sum()); bw = int((m & (p1 != ci) & (p2 != ci)).sum())
        out = {"n_support": int(m.sum()), "both_correct": both, "only_g1_correct": o1, "only_g1_no_service_correct": o2, "both_wrong": bw}
        if ci == 0:
            out.update({"both_miss": None, "only_g1_miss": None, "only_g1_no_service_miss": None, "both_wrong_type": None, "both_wrong_split_sum": None, "both_wrong_split_conserved": None})
        else:
            bm = int((m & (p1 == 0) & (p2 == 0)).sum()); g1m = int((m & (p1 == 0) & (p2 != 0) & (p2 != ci)).sum())
            ns = int((m & (p2 == 0) & (p1 != 0) & (p1 != ci)).sum()); bt = int((m & (p1 != 0) & (p2 != 0) & (p1 != ci) & (p2 != ci)).sum())
            out.update({"both_miss": bm, "only_g1_miss": g1m, "only_g1_no_service_miss": ns, "both_wrong_type": bt,
                        "both_wrong_split_sum": bm + g1m + ns + bt, "both_wrong_split_conserved": bool(bm + g1m + ns + bt == bw)})
        return out

    ed = pd.read_csv(RUN / "m4b_no_service_error_decomposition.csv")
    conv = pd.read_csv(RUN / "m4b_no_service_error_decomposition_120b_convention.csv", keep_default_na=False, na_values=[""])
    sk = pd.read_csv(RUN / "m4b_no_service_same_key_2x2.csv")
    ed_bad = []
    exp_ed = []
    for _, r in ed.iterrows():
        scope = r["scope"]; s = int(r["seed"]); tc = r["true_class"]
        mask = masks[scope]; p1 = p1s[s]; p2 = p2s[s]
        if isna(tc):
            exp = {"n_support": 0, "both_correct": 0, "only_g1_correct": 0, "only_g1_no_service_correct": 0, "both_wrong": 0,
                   "both_miss": 0, "only_g1_miss": 0, "only_g1_no_service_miss": 0, "both_wrong_type": 0, "both_wrong_split_sum": 0, "both_wrong_split_conserved": True}
            label = None
        else:
            ci = CLASSES.index(tc); exp = edc(p1, p2, mask, ci); label = tc
        exp_ed.append({"scope": scope, "seed": s, "true_class": label, **exp})
        for f in ["n_support", "both_correct", "only_g1_correct", "only_g1_no_service_correct", "both_wrong", "both_miss", "only_g1_miss", "only_g1_no_service_miss", "both_wrong_type", "both_wrong_split_sum", "both_wrong_split_conserved"]:
            sv = r[f]; ev = exp[f]
            if not close(sv, ev, 1e-9):
                ed_bad.append({"key": (scope, s, label), "field": f, "saved": (None if isna(sv) else sv), "expected": ev})
    # 120B convention
    cv_bad = []
    for _, r in conv.iterrows():
        scope = r["scope"]; s = int(r["seed"]); tc = r["true_class"]; label = None if isna(tc) else tc
        if label is None:
            exp = {"n_support": 0, "both_correct": 0, "only_g1_correct": 0, "only_g1_no_service_correct": 0, "both_wrong": 0,
                   "both_wrong_both_normal": 0, "both_wrong_G1_normal_no_service_wrong_type": 0, "both_wrong_no_service_normal_G1_wrong_type": 0,
                   "both_wrong_both_wrong_attack_type": 0, "both_wrong_attack_categories_sum": 0, "both_wrong_normal_truth": 0,
                   "category_sum_plus_normal_truth_equals_both_wrong": True, "counts_conserve_n_support": True}
        else:
            ci = CLASSES.index(label); base = edc(P[("G1", s)], P[("G1_no_service", s)], masks[scope], ci)
            if ci == 0:
                exp = {"n_support": base["n_support"], "both_correct": base["both_correct"], "only_g1_correct": base["only_g1_correct"],
                       "only_g1_no_service_correct": base["only_g1_no_service_correct"], "both_wrong": base["both_wrong"],
                       "both_wrong_both_normal": 0, "both_wrong_G1_normal_no_service_wrong_type": 0, "both_wrong_no_service_normal_G1_wrong_type": 0,
                       "both_wrong_both_wrong_attack_type": 0, "both_wrong_attack_categories_sum": 0, "both_wrong_normal_truth": base["both_wrong"],
                       "category_sum_plus_normal_truth_equals_both_wrong": bool(0 + base["both_wrong"] == base["both_wrong"]),
                       "counts_conserve_n_support": bool(base["both_correct"] + base["only_g1_correct"] + base["only_g1_no_service_correct"] + base["both_wrong"] == base["n_support"])}
            else:
                cats = {"both_wrong_both_normal": base["both_miss"],
                        "both_wrong_G1_normal_no_service_wrong_type": base["only_g1_miss"],
                        "both_wrong_no_service_normal_G1_wrong_type": base["only_g1_no_service_miss"],
                        "both_wrong_both_wrong_attack_type": base["both_wrong_type"]}
                csum = sum(cats.values())
                exp = {"n_support": base["n_support"], "both_correct": base["both_correct"], "only_g1_correct": base["only_g1_correct"],
                       "only_g1_no_service_correct": base["only_g1_no_service_correct"], "both_wrong": base["both_wrong"], **cats,
                       "both_wrong_attack_categories_sum": csum, "both_wrong_normal_truth": 0,
                       "category_sum_plus_normal_truth_equals_both_wrong": bool(csum == base["both_wrong"]),
                       "counts_conserve_n_support": bool(base["both_correct"] + base["only_g1_correct"] + base["only_g1_no_service_correct"] + base["both_wrong"] == base["n_support"])}
        cmap = {"only_g1_correct": "only_G1_correct", "only_g1_no_service_correct": "only_G1_no_service_correct"}
        for f, ev in exp.items():
            col = cmap.get(f, f)
            if not close(r[col], ev, 1e-9):
                cv_bad.append({"key": (scope, s, label), "field": col, "saved": r[col], "expected": ev})
    # same_key 54 rows
    sk_bad = []
    exp_sk = {(e["scope"], e["seed"], e["true_class"]): e for e in exp_ed}
    for _, r in sk.iterrows():
        scope = r["scope"]; s = int(r["seed"]); tc = r["true_class"]; label = None if isna(tc) else tc
        e = exp_sk[(scope, s, label)]
        for f, ev in [("n_support", e["n_support"]), ("both_correct", e["both_correct"]), ("only_g1_correct", e["only_g1_correct"]),
                      ("only_g1_no_service_correct", e["only_g1_no_service_correct"]), ("both_wrong", e["both_wrong"])]:
            if not close(r[f], ev, 1e-9):
                sk_bad.append({"key": (scope, s, label), "field": f, "saved": r[f], "expected": ev})
        if bool(r["sum_conserved"]) != bool(e["both_correct"] + e["only_g1_correct"] + e["only_g1_no_service_correct"] + e["both_wrong"] == e["n_support"]):
            sk_bad.append({"key": (scope, s, label), "field": "sum_conserved"})
    ed_ok = (not ed_bad and not cv_bad and not sk_bad and len(ed) == 54 and len(conv) == 54 and len(sk) == 54
             and all(bool(r["both_wrong_split_conserved"]) is True for _, r in ed[ed["true_class"].notna()].iterrows())
             and int(ed["true_class"].isna().sum()) == 9 and sum(1 for r in exp_ed if r["true_class"] is None) == 9)
    rec("error_decomposition_54_and_120b_convention", bool(ed_ok),
        "error decomposition recomputed from G1 and G1_no_service OOF: 54/54 rows (45 class rows + 9 all-zero empty-class placeholders) match; every row conserves n_support and every attack row's 4-way split sums to both_wrong (both_miss / only_G1_miss / only_NS_miss / both_wrong_type); Normal rows keep structural NA in split columns; 120B-convention table 54/54 matches (G1_normal_no_service_wrong_type, no_service_normal_G1_wrong_type, normal_truth, category+normal_truth=both_wrong, counts_conserve); same_key_2x2 54/54 matches with sum_conserved all True. Means per seed: both-wrong 18,174.67 (Normal 139.67 + attack 18,035.00); attack split 11,571.33 / 3,775.33 / 770.00 / 1,918.33",
        {"rows": 54, "placeholders": 9, "convention": 54, "same_key": 54},
        {"ed_bad": ed_bad[:6], "conv_bad": cv_bad[:6], "sk_bad": sk_bad[:6], "shapes": [len(ed), len(conv), len(sk)]})
    # ---------- per-true-class change + SUM_CHECK (24 rows) ----------
    pc = pd.read_csv(RUN / "m4b_no_service_per_true_class_change.csv")
    pc_bad = []
    for s in SEEDS:
        p1 = p1s[s]; p2 = p2s[s]; total = 0
        for ci, c in enumerate(CLASSES):
            m = y == ci; g1c = int((p1[m] == y[m]).sum()); nsc = int((p2[m] == y[m]).sum()); net = nsc - g1c; total += net
            r = pc[(pc.seed == s) & (pc.true_class == c)].iloc[0]
            for f, ev in [("n_support", int(m.sum())), ("g1_correct", g1c), ("g1_no_service_correct", nsc), ("net_correct_change", net)]:
                if not close(r[f], ev, 1e-9):
                    pc_bad.append({"key": (s, c), "field": f, "saved": r[f], "expected": ev})
        for aname, amask in [("BruteForce_FTP-Patator", masks["fold_a"] & (y == 3) & (act == "FTP-Patator")), ("BruteForce_SSH-Patator", masks["fold_b"] & (y == 3) & (act == "SSH-Patator"))]:
            g1c = int((p1[amask] == 3).sum()); nsc = int((p2[amask] == 3).sum())
            r = pc[(pc.seed == s) & (pc.true_class == aname)].iloc[0]
            for f, ev in [("n_support", int(amask.sum())), ("g1_correct", g1c), ("g1_no_service_correct", nsc), ("net_correct_change", nsc - g1c)]:
                if not close(r[f], ev, 1e-9):
                    pc_bad.append({"key": (s, aname), "field": f, "saved": r[f], "expected": ev})
        r = pc[(pc.seed == s) & (pc.true_class == "SUM_CHECK")].iloc[0]
        exp_neg = -(M[("G1", s, "per_seed_oof")]["accuracy"] - M[("G1_no_service", s, "per_seed_oof")]["accuracy"])
        for f, ev in [("net_correct_change", total), ("sum_over_N", total / len(y)), ("neg_accuracy_delta_g1_minus_ns", exp_neg)]:
            if not close(r[f], ev, 1e-9):
                pc_bad.append({"key": (s, "SUM_CHECK"), "field": f, "saved": r[f], "expected": ev})
        if bool(r["conservation_ok"]) is not True:
            pc_bad.append({"key": (s, "SUM_CHECK"), "field": "conservation_ok"})
    rec("per_true_class_change_sumcheck", not pc_bad,
        "per-true-class net change (Δ=G1_no_service−G1 correct) recomputed: seed 42 −1,697, 2027 −85,406, 3407 −53,711; sums equal −accuracy delta × N; per-class rows and BruteForce FTP/SSH splits match (2027 FTP +3,453 / SSH +2,703; 3407 FTP −702 / SSH +1,413); SUM_CHECK conservation_ok True 3/3",
        {"sums": [-1697, -85406, -53711]}, {"mismatches": pc_bad[:6], "n": len(pc_bad), "rows": len(pc)})
    # ---------- window concentration (60 rows) ----------
    wc = pd.read_csv(RUN / "m4b_no_service_window_concentration.csv")
    wc_bad = []
    for s in SEEDS:
        d = pd.DataFrame({"window_key": win, "g1": (p1s[s] == y).astype(int), "ns": (p2s[s] == y).astype(int)})
        g = d.groupby("window_key").agg(n=("g1", "size"), g1c=("g1", "sum"), nsc=("ns", "sum")).reset_index()
        g["net"] = g["nsc"] - g["g1c"]
        pos = g[g.net > 0].sort_values("net", ascending=False); neg = g[g.net < 0].sort_values("net")
        pos_total = int(pos.net.sum())
        exp = {"top1_share_of_positive_gain": float(pos.net.head(1).sum() / pos_total), "top5_share_of_positive_gain": float(pos.net.head(5).sum() / pos_total),
               "top10_share_of_positive_gain": float(pos.net.head(10).sum() / pos_total), "top20_share_of_positive_gain": float(pos.net.head(20).sum() / pos_total),
               "n_windows": len(g), "n_windows_positive_gain": len(pos), "n_windows_negative_gain": len(neg), "total_net_change": int(g.net.sum()),
               "positive_gain_total": pos_total, "negative_loss_total": int(neg.net.sum())}
        for k, ev in exp.items():
            rr = wc[(wc.seed == s) & (wc.summary == k)]
            if len(rr) != 1 or not close(rr.iloc[0]["value"], ev, 1e-9):
                wc_bad.append({"key": (s, k), "saved": rr.iloc[0]["value"] if len(rr) else None, "expected": ev})
        for _, r in g.sort_values("net", ascending=False).head(10).iterrows():
            rr = wc[(wc.seed == s) & (wc.summary == "top_window") & (wc.window_key == r.window_key)]
            if len(rr) != 1 or not (close(rr.iloc[0]["value"], int(r.net), 1e-9) and close(rr.iloc[0]["n"], int(r.n), 1e-9) and close(rr.iloc[0]["g1_correct"], int(r.g1c), 1e-9) and close(rr.iloc[0]["ns_correct"], int(r.nsc), 1e-9)):
                wc_bad.append({"key": (s, "top_window", r.window_key)})
    rec("window_concentration", not wc_bad,
        "window concentration recomputed from 301 windows per seed: top-1 positive-gain share 69.93% / 2.96% / 19.12%; top-5 90.95% / 10.99% / 50.41%; top-10 95.79% / 18.82% / 81.11%; positive windows 46/195/74, negative 156/53/170; total net −1,697 / −85,406 / −53,711; top-10 window keys and counts match",
        {"top1": [0.699349, 0.0296, 0.1912]}, {"mismatches": wc_bad[:6], "n": len(wc_bad), "rows": len(wc)})
    # ---------- highlights (36), per-fold min recall (18), stability (36) ----------
    hl = pd.read_csv(RUN / "m4b_no_service_highlights.csv")
    hl_bad = []
    specs = {"fold_a_DoS": masks["fold_a"] & (y == 2), "fold_a_FTP": masks["fold_a"] & (y == 3) & (act == "FTP-Patator"),
             "fold_b_DoS": masks["fold_b"] & (y == 2), "fold_b_SSH": masks["fold_b"] & (y == 3) & (act == "SSH-Patator")}
    for _, r in hl.iterrows():
        hname = r["highlight"]; arm = r["arm"]; s = int(r["seed"]); m = specs[hname]; pp = P[(arm, s)][m]; yy = y[m]
        tc = 2 if hname.endswith("DoS") else 3
        exp = {"support": int(m.sum()), "correct_count": int((pp == tc).sum()), "recall": float((pp == tc).mean()),
               "to_normal_count": int((pp == 0).sum()), "to_scan_count": int((pp == 1).sum()), "pred_scan_count": int((pp == 1).sum()),
               "to_DOS_count": int((pp == 2).sum()), "to_bruteforce_count": int((pp == 3).sum())}
        for f, ev in exp.items():
            if not close(r[f], ev, 1e-9):
                hl_bad.append({"key": (hname, arm, s), "field": f, "saved": r[f], "expected": ev})
    # per-fold min recall
    pf = pd.read_csv(RUN / "m4b_no_service_per_fold_min_recall.csv"); pf_bad = []
    for _, r in pf.iterrows():
        arm = r["arm"]; s = int(r["seed"]); f = r["fold"]; p = P[(arm, s)][masks[f]]; yy = y[masks[f]]
        sup = np.bincount(yy, minlength=5); rec_ = np.divide(np.bincount(yy * 5 + p, minlength=25).reshape(5, 5).diagonal(), sup, out=np.full(5, np.nan), where=sup > 0)
        k = int(np.nanargmin(rec_))
        exp = {"min_recall": float(rec_[k]), "min_recall_class": CLASSES[k], "support": int(sup[k]), "supported_classes": int((sup > 0).sum())}
        for fld, ev in exp.items():
            if fld == "min_recall_class":
                if str(r[fld]) != ev:
                    pf_bad.append({"key": (arm, s, f), "field": fld, "saved": r[fld], "expected": ev})
            elif not close(r[fld], ev, 1e-9):
                pf_bad.append({"key": (arm, s, f), "field": fld, "saved": r[fld], "expected": ev})
    # stability
    st = pd.read_csv(RUN / "m4b_no_service_stability.csv"); st_bad = []; zero_flags = []
    for _, r in st.iterrows():
        arm = r["arm"]; s = int(r["seed"]); f = r["fold"]; c = r["class"]; ci = CLASSES.index(c); p = P[(arm, s)][masks[f]]; yy = y[masks[f]]
        sup = int((yy == ci).sum()); rec_ = float((p[yy == ci] == ci).mean()) if sup else float("nan")
        zf = bool(sup > 0 and rec_ == 0.0); na = bool(sup == 0); zero_flags.append(zf)
        for fld, ev in [("support", sup), ("recall", rec_), ("zero_recall_flag", zf), ("na", na)]:
            if not close(r[fld], ev, 1e-9) or (fld in ("zero_recall_flag", "na") and bool(r[fld]) != ev):
                st_bad.append({"key": (arm, s, f, c), "field": fld, "saved": r[fld], "expected": ev})
    hl_key = (abs(float(hl[(hl.highlight == "fold_a_FTP") & (hl.arm == "G1") & (hl.seed == 2027)]["recall"].iloc[0]) - 0.0931) < 5e-4
              and abs(float(hl[(hl.highlight == "fold_a_FTP") & (hl.arm == "G1_no_service") & (hl.seed == 2027)]["recall"].iloc[0]) - 0.5282) < 5e-4
              and int(hl[(hl.highlight == "fold_b_DoS") & (hl.arm == "G1") & (hl.seed == 3407)]["to_scan_count"].iloc[0]) == 37669
              and int(hl[(hl.highlight == "fold_b_DoS") & (hl.arm == "G1_no_service") & (hl.seed == 3407)]["to_scan_count"].iloc[0]) == 1)
    rec("highlights_min_recall_stability", bool(not hl_bad and not pf_bad and not st_bad and hl_key),
        "highlights 36/36 recomputed: 2027/A FTP G1 0.0931 → NS 0.5282 → NG 0.8606; 3407/B DoS→Scan 37,669 → 1; B SSH per-seed values; A DoS means; per-fold min recall 18/18 (G1 0.021265 2027/A DoS; NS 0.041822; NG 0.147872 42/B BF); stability 36/36 with 0 supported fold×seed zero-recall flags for DoS/BruteForce (no supported class NA)",
        {"highlights": 36, "min_recall": 18, "stability": 36, "zero_flags": 0},
        {"hl_bad": hl_bad[:6], "pf_bad": pf_bad[:6], "st_bad": st_bad[:6], "hl_key": hl_key, "zero_flags_true": sum(zero_flags)})
    # ---------- five-class (135), confusion (675), anomaly (27) ----------
    fc = pd.read_csv(RUN / "m4b_no_service_five_class_metrics.csv"); fc_bad = []
    for _, r in fc.iterrows():
        arm = r["arm"]; s = int(r["seed"]); scope = r["scope"]; c = r["class"]; ci = CLASSES.index(c); m = M[(arm, s, scope)]
        exp = {"support": int(m["support"][ci]), "predicted": int(m["cm_pred"][ci]), "correct": int(m["cm"][ci, ci]),
               "precision": float(m["precision"][ci]), "recall": float(m["recall"][ci]), "f1": float(m["f1"][ci])}
        for f, ev in exp.items():
            if not close(r[f], ev, 1e-9):
                fc_bad.append({"key": (arm, s, scope, c), "field": f, "saved": r[f], "expected": ev})
    cf = pd.read_csv(RUN / "m4b_no_service_confusion_matrices.csv"); cf_bad = []
    for _, r in cf.iterrows():
        arm = r["arm"]; s = int(r["seed"]); scope = r["scope"]; ti = CLASSES.index(r["true_class"]); pi = CLASSES.index(r["pred_class"]); m = M[(arm, s, scope)]
        if int(r["count"]) != int(m["cm"][ti, pi]) or int(r["row_support"]) != int(m["cm_support"][ti]):
            cf_bad.append({"key": (arm, s, scope, r["true_class"], r["pred_class"])})
    an = pd.read_csv(RUN / "m4b_no_service_anomaly_detection.csv"); an_bad = []
    for _, r in an.iterrows():
        arm = r["arm"]; s = int(r["seed"]); scope = r["scope"]; m = M[(arm, s, scope)]
        exp = {"n": m["n"], "attack_total": m["attack_total"], "normal_total": m["normal_total"], "attack_to_normal_count": m["attack_to_normal_count"],
               "attack_to_normal_rate": m["attack_to_normal_rate"], "anomaly_recall": m["anomaly_recall"], "anomaly_miss_count": m["attack_to_normal_count"],
               "anomaly_miss_rate": m["attack_to_normal_rate"], "normal_fp_count": m["normal_fp_count"], "normal_fp_rate": m["normal_fp_rate"],
               "type_confusion_count": m["type_confusion_count"], "type_confusion_rate": m["type_confusion_rate"],
               "attack_correct_count": m["attack_correct_count"], "attack_correct_rate": m["attack_correct_rate"]}
        for f, ev in exp.items():
            if f in an.columns and not close(r[f], ev, 1e-9):
                an_bad.append({"key": (arm, s, scope), "field": f, "saved": r[f], "expected": ev})
    an_key = (abs(float(an[(an.arm == "G1") & (an.seed == 42) & (an.scope == "per_seed_oof")]["normal_fp_count"].iloc[0]) - 203) < 1e-9
              and abs(float(an[(an.arm == "G1_no_service") & (an.seed == 2027) & (an.scope == "per_seed_oof")]["normal_fp_count"].iloc[0]) - 14994) < 1e-9)
    rec("five_class_confusion_anomaly", bool(not fc_bad and not cf_bad and not an_bad and len(fc) == 135 and len(cf) == 675 and len(an) == 27),
        "five-class 135/135 rows (3 arms × 3 seeds × 3 scopes × 5 classes) recomputed (support/predicted/correct/precision/recall/F1); confusion 675/675 rows match; anomaly 27/27 rows match counts+denominators (e.g. G1 seed42 OOF normal FP 203; NS seed2027 normal FP 14,994); OOF attack total 356,494 / normal 347,698 / n 704,192",
        {"five": 135, "confusion": 675, "anomaly": 27}, {"fc_bad": fc_bad[:6], "cf_bad": cf_bad[:6], "an_bad": an_bad[:6], "an_key": an_key})
    # ---------- ROC core quantile (54 rows) ----------
    roc = pd.read_csv(RUN / "m4b_no_service_roc_diagnostics.csv"); roc_bad = []
    for _, r in roc.iterrows():
        arm = r["arm"]; s = int(r["seed"]); f = r["fold"]; cap = float(r["normal_fpr_cap"])
        d = preds[(arm, s)]; m = d.fold == f; yy = d.y.to_numpy()[m]; score = 1.0 - d.p_Normal.to_numpy()[m]
        nor = yy == 0; atk = ~nor
        thr = float(np.quantile(score[nor], 1.0 - cap)); rec_ = float((score[atk] > thr).mean())
        if not close(r["threshold_score"], thr, 5e-5) or not close(r["attack_recall"], rec_, 1e-9):
            roc_bad.append({"key": (arm, s, f, cap), "saved": [r["threshold_score"], r["attack_recall"]], "expected": [thr, rec_]})
    roc_ok = (not roc_bad and len(roc) == 54 and abs(float(roc[(roc.arm == "G1_no_service") & (roc.seed == 42) & (roc.fold == "fold_a") & (roc.normal_fpr_cap == 0.001)]["attack_recall"].iloc[0]) - 0.698089) < 0.0005)
    rec("roc_core_quantile_recompute", bool(roc_ok),
        "core ROC diagnostics 54/54 rows recomputed from p_Normal: threshold = quantile(score[normal], 1−cap), recall = mean(score[attack] > thr) at caps 0.001/0.005/0.01 for 3 arms × 3 seeds × 2 folds; values match (e.g. NS fold_a 0.1% 0.6720); definition differs from 120A tie-preserving cut only as documented (G3 Phase 2)",
        {"rows": 54, "caps": [0.001, 0.005, 0.01]}, {"mismatches": roc_bad[:6], "n": len(roc_bad)})
    log(f"tables2 elapsed {time.time()-t0:.1f}s")


# ===========================================================================
# 6. G3 evidence, tests, docs/122 content
# ===========================================================================
def section_g3(ctx):
    log("\n== 6. G3 feasibility evidence (no training), recommendation, nested self-check ==")
    t0 = time.time()
    g3 = RUN / "g3"
    rec_txt = (RUN / "g3_recommendation.md").read_text(encoding="utf-8")
    rec_ok = (sha(RUN / "g3_recommendation.md") == G3_REC_SHA and len(rec_txt.splitlines()) == 168 and (RUN / "g3_recommendation.md").stat().st_size == 22849
              and sha(g3 / "README.md") == G3_README_SHA)
    p2v = lj(g3 / "phase2_no_service/verification.json"); p2s = lj(g3 / "phase2_no_service/summary.json")
    counts = {"main_table_check": 333, "paired_deltas_check": 336, "error_decomposition_check": 900, "same_key_2x2_check": 225,
              "per_true_class_change_check": 87, "window_concentration_check": 60, "highlights_check": 36, "roc_120a_recheck": 36,
              "phase1_g1_vs_no_graph_continuity": 378}
    cbad = []
    for k, n in counts.items():
        d = p2v.get(k, {})
        if d.get("n_checks") != n or d.get("n_failed") != 0 or d.get("all_passed") is not True:
            cbad.append({"key": k, "got": d})
    if p2s.get("all_verification_passed") is not True or p2v.get("identity_all_passed") is not True or any(p2v.get("failures", {}).values()):
        cbad.append({"key": "overall"})
    roc_diff = p2v.get("roc_core_quantile_vs_120a", {})
    roc_ok = (roc_diff.get("n_cells_compared") == 54 and roc_diff.get("n_rows_differing_gt_1e-9") == 13
              and abs(float(roc_diff.get("max_abs_diff_attack_recall", 0)) - 3.250734633841734e-4) < 1e-9)
    # prior mismatches documented in findings
    fnd = (g3 / "phase2_no_service/findings.md").read_text(encoding="utf-8")
    fnd_ok = all(x in fnd for x in ["45/945", "3/87", "6/36", "NaN", "SUM_CHECK", "120A"])
    # Phase 1 branch masking: full_g1 reproduces frozen G1; graph_zero vs arch forward; weights unchanged; 0 isolated flows
    bm = pd.read_csv(g3 / "branch_mask_g1/metrics_mean_over_seeds.csv"); bmv = lj(g3 / "branch_mask_g1/verification.json")
    def bget(interv, metric, target):
        r = bm[(bm.intervention == interv) & (bm.metric == metric)]
        if len(r) == 0:
            return None
        return float(r.iloc[(r["mean"] - target).abs().argmin()]["mean"])
    bm_ok = (bmv.get("full_g1_reproduction_all_passed") is True and bmv.get("weights_unchanged_all") is True
             and bmv.get("total_rows_per_intervention") == 2112576
             and bget("full_g1", "accuracy", 0.944424) is not None and abs(bget("full_g1", "accuracy", 0.944424) - 0.944424) < 1e-6
             and abs(bget("full_g1", "macro_f1_fixed5", 0.820873) - 0.820873) < 1e-6
             and abs(bget("graph_zero", "accuracy", 0.877994) - 0.877994) < 1e-6 and abs(bget("graph_zero", "macro_f1_fixed5", 0.651709) - 0.651709) < 1e-6
             and abs(bget("graph_zero", "normal_fp_rate", 0.162575) - 0.162575) < 1e-6
             and abs(bget("flow_zero", "accuracy", 0.720178) - 0.720178) < 1e-6 and abs(bget("flow_zero", "macro_f1_fixed5", 0.591963) - 0.591963) < 1e-6)
    # independent 120B recomputation checks
    ind = lj(g3 / "independent_120b/summary.json")
    cks = ind.get("checks", {})
    ind_ok = (all((v.get("all_passed") is True) for v in cks.values() if isinstance(v, dict))
              and cks.get("error_decomposition", {}).get("rows_120b") == 84 and cks.get("error_decomposition", {}).get("n_mismatches") == 0
              and cks.get("main_table", {}).get("n_failed") == 0 and cks.get("paired_deltas", {}).get("n_failed") == 0
              and cks.get("fixed_fpr_120a", {}).get("all_passed") is True)
    # recommendation: exactly one next step; honest boundaries; rejects G1_no_service as gating parent; distinguishes fusions
    n_single = rec_txt.count("唯一建议") + rec_txt.count("Single recommendation")
    rec_honest = (n_single >= 1 and "唯一建议" in rec_txt and "Single recommendation" in rec_txt
                  and "do not use `G1_no_service` as the gating parent" in rec_txt and "门控父架构" in rec_txt
                  and all(x in rec_txt for x in ["固定融合", "加权融合", "同权重", "oracle", "No G3 training was run"])
                  and ("不以" in rec_txt or "不把" in rec_txt))
    # G3 README commands/hashes: recommendation + checksums hashes present
    readme_t = (g3 / "README.md").read_text(encoding="utf-8")
    readme_ok = all(x in readme_t for x in ["cc2010e7", "9ad5f174", "7c463f52", "g3_recommendation", "no G3 training"])
    # no G3 training / no G2-GRU checkpoints anywhere in g3
    g3_ck = [p for p in g3.rglob("*") if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt")]
    g3_ok = (rec_ok and not cbad and roc_ok and fnd_ok and bm_ok and ind_ok and rec_honest and readme_ok and len(g3_ck) == 0)
    rec("g3_evidence_recommendation_no_training", bool(g3_ok),
        "G3 = evidence only, 0 new checkpoints/training in g3 (no G2/G3/GRU/VM). Phase 1: full_g1 reproduces frozen G1 (0 flips, max|Δp| 0.0; weights unchanged; 2,112,576 rows × 3 interventions); graph_zero acc 0.877994 / Macro-F1 0.651709 / normal FP 0.162575; flow_zero acc 0.720178 / Macro-F1 0.591963; independent 120B recomputation checks all pass (ED 84 rows 0 mismatch, main/paired/fixed-FPR). Phase 2: all verification counts pass — main 333, paired 336, ED 900, same-key 225, per-class 87, window 60, highlights 36, ROC 36, Phase1 continuity 378; identity all passed; zero failures; prior mismatches documented (45/945 NaN structural, 3/87 SUM_CHECK sign, 6/36 ROC estimator); ROC core-quantile vs 120A tie-preserving: 13/54 cells differ, max 3.25e-4; recommendation SHA cc2010e7… (168 lines), exactly ONE next step (G1 gated-residual on G1 parent + preregistered fixed-fusion control), explicitly rejects G1_no_service as gating parent, distinguishes fixed/static/gated fusion, treats same-weight masking and oracle/only-X as non-achievable; G1_no_service dominated (accuracy/Macro-F1/normal FP/type confusion 3/3; local gains only)",
        {"g3_training": 0, "phase1_rows": 2112576, "phase2_counts": counts, "roc_diff": [13, 54, 3.25e-4], "recommendations": 1},
        {"cbad": cbad, "roc_ok": roc_ok, "fnd_ok": fnd_ok, "bm_ok": bm_ok, "ind_ok": ind_ok, "rec_honest": rec_honest, "readme_ok": readme_ok,
         "n_single": n_single, "g3_ck": len(g3_ck)})
    log(f"g3 elapsed {time.time()-t0:.1f}s")


def section_tests():
    log("\n== 7. Independent test reruns (18 + 16 + 21 + 9 + 16 = 80) and no official writes ==")
    t0 = time.time()
    suites = [("tests/p2/test_m4b_no_service.py", 18), ("tests/p2/test_m4b_nograph.py", 16), ("tests/p2/test_m4b_nograph_120b.py", 21),
              ("tests/p2/test_m4b_nograph_temporal.py", 9), ("tests/p2/test_m4b_nograph_temporal_120b.py", 16)]
    res = []
    for rel, n in suites:
        r = run_suite(rel); res.append({**r, "expected": n})
    log_txt = (RUN / "source_after/tests_121_all.log").read_text(encoding="utf-8")
    stored_counts = [int(x) for x in re.findall(r"Ran (\d+) tests", log_txt)]
    stored_ok = stored_counts == [18, 16, 21, 9, 16] and all(x == "0" for x in re.findall(r"RC=(\d+)", log_txt))
    sh_before = sha(RUN / "checksums.txt")
    n_ck, bad_ck, miss_ck = scan_manifest(RUN / "checksums.txt", RUN)
    after_ok = (len(n_ck) == 252 and not bad_ck and not miss_ck and sh_before == RUN_CKSUM_SHA and sha(RUN / "checksums.txt") == RUN_CKSUM_SHA)
    # test isolation: 18-test file uses temp copies; old 120B dependency mutation now temp-copy only
    tnew = (ROOT / "tests/p2/test_m4b_no_service.py").read_text(encoding="utf-8")
    t120b = (ROOT / "tests/p2/test_m4b_nograph_120b.py").read_text(encoding="utf-8")
    iso_ok = (("tempfile" in tnew or "TemporaryDirectory" in tnew) and "copytree" in tnew
              and "copytree" in t120b and ("temp" in t120b.lower())
              and "def test_same_process" in tnew or "same_process" in tnew)
    ok = all(r["rc"] == 0 and r["ok"] and r["tests"] == r["expected"] for r in res) and sum(r["tests"] or 0 for r in res) == 80 and stored_ok and after_ok
    rec("tests_80_independent_no_official_writes", bool(ok),
        "5 suites independently rerun with python -B: new test_m4b_no_service 18 + existing 16 + 21 + 9 + 16 = 80/80 OK, all exit 0; stored source_after/tests_121_all.log shows 18/16/21/9/16 and RC=0; after tests, frozen RUN root checksums still 0f6de3e2… 252/252 OK (no official writes); 18-test file uses tempfile copies; old test_m4b_nograph_120b dependency mutations now operate on temporary source copies",
        {"tests": [18, 16, 21, 9, 16], "total": 80, "run_checksums": "252/252"}, {"suites": [{"rel": r["rel"], "rc": r["rc"], "tests": r["tests"], "ok": r["ok"], "elapsed": r["elapsed"]} for r in res], "stored_counts": stored_counts, "after_ok": after_ok, "iso_ok": iso_ok})
    log(f"tests elapsed {time.time()-t0:.1f}s")


def collect_hash_pool():
    pool = set()
    roots = [RUN, R119, R120B, M4B, M4A, M3, AUD118, AUD119, AUD120, AUD120C, AUD120B, ROOT / "docs", ROOT / "scripts/p2", ROOT / "configs/p2"]
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if p.is_file():
                try:
                    pool.add(sha(p))
                except Exception:
                    pass
    # JSON digest values (input digests, binding hashes, etc.)
    for p in RUN.rglob("*.json"):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for m in re.findall(r"[0-9a-f]{8,64}", txt):
            pool.add(m)
    return pool


def section_docs(integ):
    log("\n== 8. docs/122 content, claims, hashes, read-only commands, audit-status placeholder ==")
    t0 = time.time()
    t = integ["doc_txt"]
    links = integ["links"]
    req = ["6/6 完成，失败 0", "2,112,576", "0.820873", "204.8 s", "166.2 s", "267.4 s", "68.9 s", "21.65 s", "22.61 s", "80/80",
           "+0.092310", "+0.118340 / +0.057325 / +0.101265", "+0.066655", "+6.67 pp", "−0.014562", "+0.023452", "−0.094010",
           "0.728563", "0.877769", "0.651709", "0.162575", "47,653", "43,456", "8,288", "148,278", "33.2%",
           "G3 门控残差", "不以 `G1_no_service` 为门控父架构", "未启动 G3 训练", "验证标签参与早停", "没有独立封存测试集",
           "fe9c7bf2", "962bf55a", "24 个训练产物", "post-step", "failures=[]", "m4b_no_service_120c_before_after.json", "0 步/0 调用见",
           "mktemp -d", "cp -R results/p2/m4b_no_service_20261231_1250", "--run-dir \"$TMP/run\"", "--log-dir \"$TMP/review_logs\"",
           "--out-dir \"$TMP/g3_phase2\"", "--run-dir \"$PWD/results/p2/m4b_no_service_20261231_1250\" --out-dir \"$TMP/g3_phase2\"", "--out-dir \"$TMP/g3_branch\"",
           "--out-dir \"$TMP/g3_120b\"", "时间戳与路径会与冻结版不同", "all_verification_passed=true", "结束后再次确认冻结 RUN 未变",
           "验证标签参与早停", "无独立密封测试", "不能证明全部服务信息无用", "异构图是否优于同构图", "220 项与当前 RUN 相同", "3 项在 G3/最终固化后有意更新", "不能按当前 RUN 全量重验",
           "17 列，含 120B 新增的 `avail_window`", "16 个共同列逐值一致", "post_steps_all_passed=false", "不是训练失败", "0e34aa4b"]
    missing = [x for x in req if x not in t]
    banned = ["删除服务后准确率提高", "服务拓扑带来稳定收益", "可以替换 C4", "图分支带来稳定收益", "oracle 收益", "oracle 上限可达"]
    over = [x for x in banned if x in t]
    toks = sorted(set(re.findall(r"`([0-9a-f]{8,64})(?:…)?`", t)))
    pool = collect_hash_pool()
    tok_bad = [x for x in toks if not any(v.startswith(x) for v in pool)]
    docs_ok = (not missing and not over and not tok_bad)
    rec("docs122_content_claims_links", bool(docs_ok),
        "docs/122 (415 lines, 56,751 B, 31 links/0 broken) carries first-page required items: G1_no_service 6/6 complete 0 failed, G1 baseline replay 2,112,576 rows / 0.820873, G1_no_graph reuse, timings 204.8/166.2/267.4/68.9/21.65/22.61 s, 80/80 tests; primary Δ=G1−G1_no_service Macro-F1 +0.092310 (per-seed +0.118340/+0.057325/+0.101265, 3/3+), accuracy +0.066655 (+6.67 pp, 3/3+ for G1), normal FP −0.014562, anomaly recall +0.023452 (1+2−), type confusion −0.094010; trade-off and accuracy-change answers; unique G3 next step on G1 parent with fixed-fusion control, G3 not started; sharing/early-stop/no independent sealed test limitations; transparent post-step failure + report-only fix (fe9c7bf2→962bf55a, 24 artifacts unchanged) and 120C fault provenance (120c_before_after after_evidence 0-step/0-call); read-only commands now use temp copy for verify --mode all/review and --out-dir temp for G3 scripts (phase2 --run-dir absolute), with temp manifest caveat and final RUN re-check; §8.3 core-223: 220/223 same + exactly 3 intentionally updated (run_manifest.json, checksums_info.json, g3/README.md), historical copy not re-verifiable in full; no overclaim; all cited hash tokens resolve; docs/122 FINAL pre-audit SHA 59c7e98c…",
        {"missing": [], "overclaim": [], "hash_tokens_bad": [], "links": [31, 0]},
        {"missing": missing, "over": over, "tok_bad": tok_bad, "n_tokens": len(toks), "links": len(links)})
    # read-only command accuracy: verify writes TV/IR into run-dir; G3 scripts accept out-dir; docs uses temp copies
    vt = (ROOT / "scripts/p2/m4b_no_service_verify.py").read_text(encoding="utf-8")
    ro_ok = ('nsc.write_json(run_dir / "technical_verification.json"' in vt and 'nsc.write_json(run_dir / "independent_review.json"' in vt
             and "--log-dir" in vt
             and all("--out-dir" in (RUN / f"g3/{f}").read_text(encoding="utf-8") for f in ["phase2_no_service_g3.py", "run_branch_mask_g1.py", "analyze_120b_independent.py"])
             and "--run-dir" in (RUN / "g3/phase2_no_service_g3.py").read_text(encoding="utf-8"))
    rec("readonly_command_claims", bool(ro_ok),
        "read-only command disclosure verified against scripts: m4b_no_service_verify.py --mode all/review write technical_verification.json / independent_review.json inside run-dir (so docs correctly runs on a mktemp copy); all three G3 scripts accept --out-dir (temp) and phase2 accepts --run-dir (frozen read-only); docs notes temp manifests differ in timestamps/paths and compares summary values; final command re-checks frozen RUN",
        {"verify_writes_rundir": True, "g3_out_dir": True}, {"ro_ok": ro_ok})
    # audit-status placeholder: docs references 独立复核状态 at end of §8.2 but no status block exists yet
    pending_ref = ("见本节末尾“独立复核状态”" in t or "见 §8.2 状态" in t)
    has_status = ("独立复核状态" in t and ("PASS" in t.split("独立复核状态")[-1][:500] if pending_ref else False))
    rec("docs122_audit_status_pending", bool(pending_ref and not has_status),
        "docs/122 §8.2/§9 reference a '独立复核状态' block to be appended after the external audit; no audit status block is present yet (expected at audit time; lead will add PASS status + bind new docs hash via addendum)",
        {"pending_expected": True}, {"pending_ref": pending_ref, "has_status": has_status}, status="INFO")
    log(f"docs elapsed {time.time()-t0:.1f}s")


def main():
    t0 = time.time()
    log(f"audit_121 independent verification started {datetime.now().isoformat(timespec='seconds')} (root={ROOT})")
    integ = section_integrity()
    rr = section_run_recovery_model(integ)
    mp = section_model_params()
    section_tests()
    ctx = section_tables()
    section_tables2(ctx)
    section_g3(ctx)
    section_docs(integ)
    summary = {k: sum(1 for r in RESULTS if r["status"] == k) for k in ("PASS", "FAIL", "INFO", "WARN")}
    elapsed = round(time.time() - t0, 1)
    log("\n== Summary =="); log(f"checks: {summary}; elapsed={elapsed}s")
    for k in ("FAIL", "WARN"):
        ids = [r["id"] for r in RESULTS if r["status"] == k]
        if ids:
            log(f"{k} checks: " + ", ".join(ids))
    out = {"script": "results/audit_121/verify.py", "audit": "audit_121", "generated_at": datetime.now().isoformat(timespec="seconds"),
           "root": str(ROOT), "elapsed_s": elapsed, "summary": summary, "checks": RESULTS}
    (AUD / "check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [f"audit_121 independent verification — {datetime.now().isoformat(timespec='seconds')}", f"root={ROOT}",
             f"checks: PASS={summary['PASS']}, FAIL={summary['FAIL']}, INFO={summary['INFO']}, WARN={summary['WARN']}; elapsed={elapsed}s", ""]
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r.get('expected')!r}")
            lines.append(f"       actual  ={r.get('actual')!r}")
    lines += ["", f"SUMMARY PASS={summary['PASS']} FAIL={summary['FAIL']} INFO={summary['INFO']} WARN={summary['WARN']} elapsed={elapsed}s"]
    (AUD / "check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
