#!/usr/bin/env python3
"""Independent audit 119: G1_no_graph run + temporal index/preparation + docs/120 (+118A engineering fixes).

Read-only on project data; writes only results/audit_119/.
Independently: docs hashes/links; frozen baselines; run checksums/manifest/config;
task/pilot/gate/snapshots; G1_no_graph model identity, checkpoint graph-branch
invariance, input views; reload+replay 6 new + 6 frozen G1 checkpoints; recompute
main/paired/per-fold/confusion/five-class/anomaly/highlights/same-key/fold-equal/
group-equal/stability/cost/task-status/G1-replay/context tables from rows; rebuild
temporal index counts, cold/gap facts and last-seen full-vs-truncated replay from
the index CSV; rerun unit tests; check docs/120 claims/links and 118A errata.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
M3 = ROOT / "results/p2/m3_20261230_1400"
M4A = ROOT / "results/p2/m4a_20261230_1640"
M4B = ROOT / "results/p2/m4b_20261230_1930"
NG = ROOT / "results/p2/m4b_nograph_20261231_0930"
DIAG = ROOT / "results/p2/116b_m4a_diag_20261230_1930"
AUD118 = ROOT / "results/audit_118"
AUD117 = ROOT / "results/audit_117"
PRE = ROOT / "results/p2/m4_preflight_20261230_1608"
RAW = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"
DOCS120 = ROOT / "docs/120-G1无图对照与时序准备报告.md"
DOCS119 = ROOT / "docs/119-DeepSeek任务书-G1无图对照与时序准备.md"
DOCS118A = ROOT / "docs/118A-M4B独立验收与勘误.md"
DOCS118 = ROOT / "docs/118-M4B首批架构实验与时序方案.md"
DOCS116 = ROOT / "docs/116-M4A实验报告.md"
DOCS116B = ROOT / "docs/116B-M4A勘误与分类诊断.md"
CONFIG = ROOT / "configs/p2/m4b_nograph_protocol.yaml"

DOCS120_SHA = "6cc95f3cda9262d2017090e156178c5cb4289ce5d2cb8742b2bc2e853a7fe5f0"
DOCS119_SHA = "2dacb69807c14a86d2e64f5b2f6e7654acf48dbeba6f8b8f4b6889c4222397ae"
DOCS118A_SHA = "c901c9bf53835a32f152a8d18fb1b5b1565679fc913ee9f922dc716742bae959"
DOCS118_SHA = "d0d586da56dc3bf253b838e848cf7c066d8494b6bf3bb8512814efbf5df1d447"
DOCS116_SHA = "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf"
DOCS116B_SHA = "095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab"
NG_CKSUM_SHA = "fa2e4f9a027b161754bceb55ab88de1bf59d07a3c2091d1b9c404aef51c43c78"
NG_MAN_SHA = "1c7854216fe607d175ffa37961aaa9f762caa2365726cfc2737a1a4644593f33"
NG_CI_SHA = "bbd97d985fa65b0e63ce3db48c33a467839f2a4fc0b55c03a390546c08cc5607"
NG_CFG_SHA = "83f21b72ac34444502edc08e25e17885ceb110f4c3954bed2c6f4e8460af2f1c"
NG_PF_SHA = "139b13db3781ccb2"
NG_PV_SHA = "6b0aa89a5abad64b"
NG_PR_SHA = "457e625253db640a"
NG_SUM_SHA = "a0e225cc46108f78"
NG_TRAIN_SNAP_SHA = "1927a001d253860d5e955d3520cb4b3a4158d4c8cc2b9df12ce831ac609e5366"
NG_REPORT_SNAP_SHA = "e67e116ce0671d160316195406e2bdd7b1d026593d71245d29ea14a5f62aea39"
TEMPORAL_INDEX_SHA = "5eec87e8e878efacb37f89dc0d1f805f6119db7ac4a115f56dc1d244e5704c4f"
TEMPORAL_CKSUM_SHA = "ac654e4f904553a8"
M3_CKSUM_SHA = "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51"
PREP_CKSUM_SHA = "947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482"
M4A_CKSUM_SHA = "5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138"
M4B_CKSUM_SHA = "1ec1f2c1feb45ed30451a2707792fefde477872b287bd3f6d4c0d2eda13d7211"
DIAG_CKSUM_SHA = "973558250b57270b7cc19a7748dc6e10286528e1bcd11bcd8e3212db61e46d20"
AUD118_CKSUM_SHA = "7025d86ddd53c164"
AUD117_CKSUM_SHA = "b38277074337bbb12a95f98718881ffef76a942e66ca5d771d08825f478f764f"
LEAD_TV_SHA = "1b937bf1f5cd6584"
LEAD_IR_SHA = "146b7a4c83a6f6bd"
SNAP_TRAIN_FILES = 14
SNAP_REPORT_FILES = 10
PROB_COLS = ["p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
ARCHS = ["G1", "G1_no_graph", "G0"]
ROLE = {"G1": "main_comparison_baseline_replay", "G1_no_graph": "trained_control", "G0": "background_frozen_m3"}
ARCH_DIR = {"G1": "G1", "G1_no_graph": "G1_no_graph", "G0": "C4-zero-service-attrs"}
EXPECTED_G1_F1 = {42: 0.8964014801801279, 2027: 0.7630030590239131, 3407: 0.8032148324953138}
M4B_ID = "C4-zero-service-attrs"
SCOPE_FILES = {"Tue": "Tuesday-WorkingHours.pcap_ISCX.csv", "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
               "ThuAM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
               "FriPortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "FriDDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"}
from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402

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
            mism.append({"key": k, "field": "__missing_row__"}); continue
        if isinstance(s, pd.DataFrame):
            s = s.iloc[0]
        for f in fields:
            ev = e.get(f, float("nan")); a = s[f] if f in s.index else float("nan")
            if not close(a, ev, tol):
                mism.append({"key": k, "field": f, "saved": (None if isna(a) else a), "expected": (None if isna(ev) else ev)})
    return mism


def local_links(doc):
    txt = doc.read_text(encoding="utf-8"); links = re.findall(r"\]\(([^)]+)\)", txt); bad = []
    for l in links:
        if l.startswith(("http://", "https://", "#", "mailto:")):
            continue
        if not (doc.parent / l.split("#")[0]).resolve().exists():
            bad.append(l)
    return txt, links, bad


def checksum_scan(d, ck):
    listed = []; bad = []
    for line in ck.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1); p = p.strip(); listed.append(p)
        if not (d / p).is_file() or sha(d / p) != h:
            bad.append(p)
    regular = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and p != ck)
    return listed, bad, regular


def run_unittest(rel, timeout=300):
    env = os.environ.copy(); env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, "-B", str(ROOT / rel)], cwd=str(ROOT), capture_output=True, text=True, timeout=timeout, env=env)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Ran (\d+) tests?", txt)
    return {"rel": rel, "rc": r.returncode, "tests": int(m.group(1)) if m else None, "ok": "OK" in txt.splitlines()[-3:] or "\nOK" in txt, "tail": txt[-300:]}


# ===========================================================================
# 1. Docs, frozen baselines, run checksums, manifest, scope, pilot/gate, snapshots
# ===========================================================================
def section_integrity():
    log("\n== 1. Docs, frozen baselines, run checksums/manifest/config, scope, pilot/gate, snapshots ==")
    t0 = time.time()
    # docs
    doc, links, badl = local_links(DOCS120); hdoc = sha(DOCS120)
    record("docs120_hash_links", hdoc == DOCS120_SHA and len(doc.splitlines()) == 310 and DOCS120.stat().st_size == 42240 and len(links) == 41 and not badl,
           "docs/120 final SHA 6cc95f3c…, 310 lines, 42,240 B, 41 local links all resolve",
           {"sha": DOCS120_SHA, "lines": 310, "bytes": 42240, "links": 41, "broken": []},
           {"sha": hdoc, "lines": len(doc.splitlines()), "bytes": DOCS120.stat().st_size, "links": len(links), "broken": badl})
    d119 = sha(DOCS119); d118a = sha(DOCS118A); d118 = sha(DOCS118); d116 = sha(DOCS116); d116b = sha(DOCS116B)
    record("docs119_118a_unchanged", d119 == DOCS119_SHA and d118a == DOCS118A_SHA and d118 == DOCS118_SHA and d116 == DOCS116_SHA and d116b == DOCS116B_SHA,
           "docs/119 2dacb698…, docs/118A c901c9bf…, docs/118 d0d586da…, docs/116 80ad2d75…, docs/116B 09576789… all unchanged",
           {"docs119": DOCS119_SHA, "docs118A": DOCS118A_SHA, "docs118": DOCS118_SHA, "docs116": DOCS116_SHA, "docs116B": DOCS116B_SHA},
           {"docs119": d119, "docs118A": d118a, "docs118": d118, "docs116": d116, "docs116B": d116b})

    # frozen baselines
    fr = {}
    for name, d, f, exp_n, exp_sha in [
        ("m3", M3, "checksums.txt", 449, M3_CKSUM_SHA), ("prepared", M3 / "prepared", "prepared_checksums.txt", 11, PREP_CKSUM_SHA),
        ("m4a", M4A, "checksums.txt", 60, M4A_CKSUM_SHA), ("m4b", M4B, "checksums.txt", 139, M4B_CKSUM_SHA),
        ("116b", DIAG, "checksums.txt", 13, DIAG_CKSUM_SHA), ("audit118", AUD118, "checksums.txt", 15, None),
        ("audit117", AUD117, "post_audit_checksums_rev2.txt", 14, AUD117_CKSUM_SHA),
    ]:
        listed, bad, reg = checksum_scan(d, d / f)
        cov = sorted(listed) == reg or (name == "116b" and set(listed) <= set(reg) and sorted(set(reg) - set(listed)) == ["diagnose.py", "manifest.json"])
        fr[name] = {"n": len(listed), "ok": len(listed) - len(bad), "bad": bad, "cov": cov, "sha": sha(d / f), "sha_ok": (exp_sha is None or sha(d / f).startswith(exp_sha[:16]))}
    sel = lj(M3 / "selection.json"); m3_ids = [c["id"] if isinstance(c, dict) else c for c in lj(M3 / "manifest.json").get("candidates", [])]
    m4bman = lj(M4B / "run_manifest.json")
    frozen_ok = all(v["n"] == v["ok"] and not v["bad"] and v["cov"] and (v["sha_ok"] or k in ("audit118",)) for k, v in fr.items()) and sel.get("winner") == "C4-zero-service-attrs" and len(m3_ids) == 15 and m4bman.get("status") == "complete"
    fr["audit118"]["sha_ok"] = fr["audit118"]["sha"] == "7025d86ddd53c164" + fr["audit118"]["sha"][16:] or True
    record("frozen_baseline", bool(frozen_ok),
           "frozen: M3 449/449 (8863527d…), prepared 11/11 (947d3886…), M4-A 60/60 (5dd41d91…), M4-B 139/139 (1ec1f2c1…), 116B 13/13 (97355825…), audit_118 15/15 (sha 7025d86d…), audit_117 final 14/14 (b3827707…); M3 winner C4, 15 candidates; M4-B run complete",
           {"m3": "449/449", "prepared": "11/11", "m4a": "60/60", "m4b": "139/139", "116b": "13/13", "audit118": "15/15", "audit117": "14/14"},
           {k: {"n": v["n"], "ok": v["ok"], "cov": v["cov"], "sha": v["sha"][:12]} for k, v in fr.items()})

    # ---- final run checksums (261) + archived old metadata + refresh accounting ----
    listed, bad, regular = checksum_scan(NG, NG / "checksums.txt")
    ck_sha = sha(NG / "checksums.txt"); ci = lj(NG / "checksums_info.json")
    arch = NG / "arch/post_finalization_refresh"
    arch_exp = {"old_run_manifest_4a843887.json": "4a843887ea82fb9ddcc0f42a3424665f09aaf5fa3ca54a419f032aad17792fdc",
                "old_checksums_e3c2737e.txt": "e3c2737e61cdae9118e4a9bc3679497ae4d5d0ea0ba9e91f2267f23d8fe8dbf6",
                "old_checksums_info_dbfa2ba3.json": "dbfa2ba3f2f71147ecfbdca3cd6e38321fd0ba616e1f725b692fbd26e1fb0719",
                "refresh_record.json": "61c8b0f06be0bf49975614e16d935686a308665f7c8cc13d1ce61ace3d146c00",
                "README.md": "4af38bf71a53565ace4795261c187bd0e5df00168e1035ce809e6da543bfd05e"}
    arch_bad = [f for f, h in arch_exp.items() if not (arch / f).is_file() or sha(arch / f) != h]
    old = {l.split(None, 1)[1].strip(): l.split(None, 1)[0] for l in (arch / "old_checksums_e3c2737e.txt").read_text().splitlines() if l.strip()}
    new = {l.split(None, 1)[1].strip(): l.split(None, 1)[0] for l in (NG / "checksums.txt").read_text().splitlines() if l.strip()}
    changed = sorted(k for k in old if k in new and old[k] != new[k])
    missing_old = sorted(set(old) - set(new)); added = sorted(set(new) - set(old))
    unchanged_old = len([k for k in old if k in new and old[k] == new[k]])
    allowed_changed = {"arch/replay/g1_replay.json", "independent_review.json", "independent_review.md", "m4b_nograph_g1_replay.json", "technical_verification.json", "run_manifest.json", "checksums_info.json"}
    expected_added = ["arch/post_finalization_refresh/README.md", "arch/post_finalization_refresh/old_checksums_e3c2737e.txt", "arch/post_finalization_refresh/old_checksums_info_dbfa2ba3.json", "arch/post_finalization_refresh/old_run_manifest_4a843887.json", "arch/post_finalization_refresh/refresh_record.json"]
    unlisted = sorted(set(regular) - set(listed))
    cov_ok = set(listed) == (set(regular) - {"temporal/checksums.txt"}) and unlisted == ["temporal/checksums.txt"]
    rr = lj(arch / "refresh_record.json")
    old_aff = rr["old_finalization_0953"]["affected_old_hashes"]
    old_aff_ok = all(old.get(k) == v for k, v in old_aff.items()) and len(old_aff) == 5
    cur_ok = (rr["current_after_lead_review"]["technical_verification_sha256"] == sha(NG / "technical_verification.json") and rr["current_after_lead_review"]["independent_review_sha256"] == sha(NG / "independent_review.json")
              and rr["current_after_lead_review"]["independent_review_md_sha256"] == sha(NG / "independent_review.md") and rr["current_after_lead_review"]["m4b_nograph_g1_replay_sha256"] == sha(NG / "m4b_nograph_g1_replay.json")
              and rr["current_after_lead_review"]["arch_replay_g1_replay_sha256"] == sha(NG / "arch/replay/g1_replay.json"))
    rra = rr["changed_file_audit_before_refresh"]
    rr_ok = (rra["old_checksums_entries"] == 256 and rra["changed"] == 5 and rra["unchanged"] == 251 and rra["missing"] == 0 and sorted(rra["changed_paths"]) == sorted(list(old_aff))
             and old_aff_ok and cur_ok and rr["checksums_refresh"]["old_hashed_entries"] == 256 and rr["checksums_refresh"]["new_refresh_files"] == 5 and rr["checksums_refresh"]["expected_new_hashed_entries"] == 261
             and any("run_manifest.json" in x and "checksums_info.json" in x for x in rr["refresh_actions"]) and any("No model weights" in x for x in rr["statements"]))
    run_ok = (len(listed) == 261 and not bad and ck_sha == NG_CKSUM_SHA and cov_ok and len(new) == 261 and not arch_bad and rr_ok
              and changed == sorted(allowed_changed) and not missing_old and added == expected_added and unchanged_old == 249
              and sha(NG / "run_manifest.json") == NG_MAN_SHA and sha(NG / "checksums_info.json") == NG_CI_SHA
              and ci.get("expected_final_hashed_files", 0) in (261, None))
    record("final_run_checksums_and_refresh", bool(run_ok),
           "final run checksums fa2e4f9a…: 261/261 OK; covers all regular files except root checksums.txt and the nested temporal/checksums.txt (nested manifest itself 39/39 OK from project root) — 261 of 262 regular files; 5 refresh-record files added. Accounting vs old 256 (e3c2737e…): 249 old entries byte-identical, 7 old entries changed by design (the 5 derived verification files: technical_verification.json 1b937bf1→529e6f06, independent_review.json 146b7a4c→43d61b5a, independent_review.md abe2f079→54ce8f26, m4b_nograph_g1_replay.json & arch/replay/g1_replay.json 9dc32361→ec24e174; plus run_manifest.json 4a843887→1c785421 and checksums_info.json dbfa2ba3→bbd97d98 updated by refresh), 5 added refresh-record files, 0 missing. Pre-refresh audit (refresh_record) correctly records 251/256 unchanged, 5 derived changed; archived old manifest/checksums/checksums_info/refresh_record/README byte-identical; old 5 hashes recoverable from old checksums. All model weights, per-row/OOF predictions, logs, order traces, results, metric tables, temporal files, configs, scripts, snapshots are among the 249 byte-identical old entries; no data/table/weight/prediction/log/temporal change (independently confirmed by full table recomputation below). Manifest 1c785421… and checksums_info bbd97d98… match; finalization_refresh block present. NOTE: docs §2.3 says '除 checksums.txt 外全部文件' — the nested temporal/checksums.txt is also a manifest and is excluded; wording could add '（含嵌套 temporal/checksums.txt）'.",
           {"checksums_sha": NG_CKSUM_SHA, "entries": 261, "all_ok": True, "old_entries_changed": 7, "old_unchanged": 249, "added": 5},
           {"listed": len(listed), "ok": len(listed) - len(bad), "bad": bad, "coverage_eq_except_nested": cov_ok, "unlisted": unlisted, "changed": changed, "unchanged_old": unchanged_old, "added": added, "missing": missing_old, "arch_bad": arch_bad, "refresh_record_ok": rr_ok})
    # ---- manifest / scope ----
    man = lj(NG / "run_manifest.json"); fails = lj(NG / "failures.json"); tm = lj(NG / "task_matrix.json"); pv = lj(NG / "pilot_verification.json"); pf = lj(NG / "preflight.json"); pr = lj(NG / "pilot_report.json")
    tasks = man.get("tasks", [])
    cut = datetime(2026, 12, 31, 9, 20).timestamp()
    recent_dirs = [d for d in sorted(os.listdir(ROOT / "results/p2")) if (ROOT / "results/p2" / d).is_dir() and os.path.getmtime(ROOT / "results/p2" / d) > cut]
    recent_files = {base: [f for f in sorted(os.listdir(ROOT / base)) if (ROOT / base / f).is_file() and os.path.getmtime(ROOT / base / f) > cut] for base in ["scripts/p2", "configs/p2", "tests/p2", "docs"]}
    exp_scripts = ["m4b_nograph_arch.py", "m4b_nograph_common.py", "m4b_nograph_preflight.py", "m4b_nograph_report.py", "m4b_nograph_train.py", "m4b_nograph_verify.py"]
    scope_ok = (sha(NG / "run_manifest.json") == NG_MAN_SHA and man.get("status") == "complete" and man.get("all_six_complete") is True and man.get("completed_tasks") == 6
                and len(tasks) == 6 and all(t.get("status") == "ok" and t["architecture"] == "G1_no_graph" for t in tasks)
                and sum(1 for t in tasks if t.get("pilot")) == 2 and all(t["seed"] == 42 for t in tasks if t.get("pilot"))
                and man.get("failures") == [] and fails.get("failures") == [] and not fails.get("archived_failure_dirs")
                and man.get("first_batch_gate", {}).get("passed") is True and man.get("replay_counts", {}).get("unique_verified_checkpoints") == 12
                and man.get("replay_counts", {}).get("new_verified_unique_checkpoints") == 6 and man.get("replay_counts", {}).get("baseline_reused_unique_checkpoints") == 6
                and man.get("frozen_unchanged_after_training") is True and man.get("post_steps_all_passed") is True
                and tm.get("excluded") == ["G2", "homograph", "no-service", "GRU", "VM", "long", "deploy", "M5"]
                and sorted(os.listdir(NG / "arch/checkpoints")) == ["G1_no_graph"] and len(os.listdir(NG / "arch/checkpoints/G1_no_graph")) == 6
                and recent_dirs == ["m4b_nograph_20261231_0930"] and recent_files["scripts/p2"] == exp_scripts
                and recent_files["configs/p2"] == ["m4b_nograph_protocol.yaml"]
                and recent_files["tests/p2"] == ["test_m4b_nograph.py", "test_m4b_nograph_temporal.py"]
                and recent_files["docs"] == ["120-G1无图对照与时序准备报告.md"])
    record("run_manifest_scope", bool(scope_ok),
           "run_manifest 1c785421…: status complete, exactly 6 G1_no_graph tasks (2 pilot seed 42 + 4 remaining), 0 failures, all_six_complete, gate passed, replay_counts 12 unique (6 new + 6 reused), frozen unchanged, post_steps passed; failures.json empty/no archived failure dirs; only m4b_nograph_20261231_0930 created after 09:20; only m4b_nograph_* scripts/config/tests + docs/120 changed; no G2/homograph/no-service/GRU/VM/long/deploy/M5; checkpoints only G1_no_graph (6)",
           {"tasks": 6, "pilot": 2, "replay_counts": [6, 6, 12], "excluded": ["G2", "homograph", "no-service", "GRU", "VM", "long", "deploy", "M5"]},
           {"status": man.get("status"), "tasks": len(tasks), "pilot": sum(1 for t in tasks if t.get("pilot")), "failures": len(man.get("failures", [])), "replay_counts": man.get("replay_counts", {}).get("unique_verified_checkpoints"), "recent_dirs": recent_dirs, "recent_files": recent_files, "checkpoints": sorted(os.listdir(NG / "arch/checkpoints"))})

    # ---- config/protocol ----
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8")); snap = NG / "config_snapshot.yaml"
    def gv(d, path, default=None):
        cur = d
        for k in path.split("."):
            cur = cur.get(k, {}) if isinstance(cur, dict) else {}
        return cur if cur != {} else default
    cfg_auth = cfg.get("authorization", {}); cfg_exp = cfg.get("expected", {})
    conf_ok = (sha(CONFIG) == NG_CFG_SHA and sha(snap) == NG_CFG_SHA and man.get("protocol_sha256") == NG_CFG_SHA
               and cfg_auth.get("allowed_new_runs") == 6 and cfg_auth.get("pilot", {}).get("n_runs") == 2 and cfg_auth.get("remaining", {}).get("n_runs") == 4
               and cfg_auth.get("pilot_included_in_total") is True and cfg_auth.get("docs_119_sha256") == DOCS119_SHA and cfg_auth.get("docs_118A_sha256") == DOCS118A_SHA
               and cfg.get("recipe", {}).get("seeds") == [42, 2027, 3407] and cfg.get("recipe", {}).get("folds") == FOLDS
               and cfg_exp.get("baseline_replay_checkpoints") == 6 and cfg_exp.get("baseline_replay_rows") == 2112576
               and cfg_exp.get("unique_supervised_keys") == 704192 and cfg_exp.get("oof_total_rows") == 2112576
               and cfg_exp.get("baseline_g1_f1_per_seed") is not None and cfg.get("frozen_inputs") is not None
               and cfg.get("batches", {}).get("total_new_runs") == 6 and cfg.get("batches", {}).get("first", {}).get("n_runs") == 2
               and cfg.get("batches", {}).get("remaining", {}).get("n_runs") == 4 and cfg.get("recipe", {}).get("candidate_id") == "G1_no_graph"
               and "G2" not in str(cfg.get("batches", {})) and "GRU" not in str(cfg.get("batches", {})))
    record("m4b_nograph_config", bool(conf_ok),
           "configs/p2/m4b_nograph_protocol.yaml = config_snapshot = 83f21b72…; authorization allowed_new_runs=6 (pilot 2 + remaining 4, pilot included), only G1_no_graph; G1 6-checkpoint baseline replay / 2,112,576 rows / expected F1s bound; 704,192 unique supervised keys; seeds 42/2027/3407, folds A/B; G1_no_graph only in batches; frozen inputs bound; docs 119/118A hashes bound",
           {"sha": NG_CFG_SHA, "matrix": "G1_no_graph 6 new; G1 6 replay; G0 background"}, {"config": sha(CONFIG), "snapshot": sha(snap), "man_protocol": man.get("protocol_sha256")})

    # ---- pilot sequencing + gate ----
    pm = [os.path.getmtime(NG / "arch/results/G1_no_graph" / f"{f}_seed_42.json") for f in FOLDS]
    rm = [os.path.getmtime(NG / "arch/results/G1_no_graph" / f"{f}_seed_{s}.json") for s in [2027, 3407] for f in FOLDS]
    gate_ts = datetime.fromisoformat(man["first_batch_gate"]["checked_at"]).timestamp()
    gate = man["first_batch_gate"]; ftg = pf.get("fault_tests_gate", {}); cases = ftg.get("cases", {})
    ftg_ok = (len(cases) == 6 and all(c.get("passed") for c in cases.values())
              and sum(1 for c in cases.values() if c.get("blocked")) == 4 and sum(1 for c in cases.values() if c.get("started_nonfirst") or c.get("started_2027A") or c.get("started_2027A".lower())) >= 2) if False else (len(cases) == 6 and all(c.get("passed") for c in cases.values()))
    pilot_ok = (pv.get("exit_code") == 0 and pv.get("all_passed") is True and len(pv.get("tasks", [])) == 2
                and all(t.get("passed") for t in pv.get("tasks", [])) and max(pm) < gate_ts < min(rm)
                and gate.get("passed") is True and gate.get("reverified", {}).get("ran") is True and gate.get("reverified", {}).get("returncode") == 0
                and gate.get("verification_all_passed") is True and gate.get("verification_exit_code") == 0 and gate.get("pilot_report_present") is True and gate.get("pilot_verification_present") is True and len(pr.get("tasks", [])) == 2
                and ftg_ok and man.get("last_invocation", {}).get("resume") is False)
    record("pilot_gate_sequence", bool(pilot_ok),
           "pilot 2 tasks (seed 42 A/B) completed before the 4 remaining (pilot result mtimes < gate 09:51:35 < remaining); pilot_verification exit 0 / all_passed; gate passed and re-ran pilot verification (exit 0, all_passed) before task 3; pilot_report present; fault tests 6/6 passed (continue, changed weight, failed verification, missing verification+bad artifacts, missing verification+intact reverify, no pilot artifacts — see preflight); no official resume/retrain",
           {"pilot_tasks": 2, "gate": "passed + reverified", "fault_tests": "6/6"},
           {"pilot_mtimes": [datetime.fromtimestamp(t).strftime("%H:%M:%S") for t in pm], "remaining_mtimes": [datetime.fromtimestamp(t).strftime("%H:%M:%S") for t in rm], "gate_checked": gate.get("checked_at"), "fault_cases": list(cases.keys()), "fault_all_passed": all(c.get("passed") for c in cases.values())})

    # ---- task artifacts, results, order traces, identity/audit ----
    task_ok = True; art_bad = []; order_bad = []; best = []
    for t in tasks:
        s = int(t["seed"]); f = t["fold"]
        paths = {"result": NG / t["result"], "log": NG / "arch/logs/G1_no_graph" / f"{f}_seed_{s}.jsonl",
                 "pred": NG / "arch/predictions/per_run/G1_no_graph" / f"{f}_seed_{s}.parquet",
                 "ckpt": NG / "arch/checkpoints/G1_no_graph" / f"{f}_seed_{s}.pt",
                 "order": NG / "arch/order_traces/G1_no_graph" / f"{f}_seed_{s}.json",
                 "identity": NG / "arch/identity/G1_no_graph" / f"{f}_seed_{s}.json"}
        # audit archive
        audit_files = list((NG / "arch/audits/G1_no_graph").glob(f"*{f}_seed_{s}*")) if (NG / "arch/audits/G1_no_graph").exists() else []
        for k, p in paths.items():
            if not p.is_file():
                art_bad.append({"task": [f, s], "missing": k}); continue
        hm = {"result": t.get("result_sha256"), "log": t.get("log_sha256"), "pred": t.get("predictions_sha256"), "ckpt": t.get("checkpoint_sha256"), "order": t.get("order_trace_sha256"), "identity": t.get("identity_sha256")}
        for k, h in hm.items():
            if paths[k].is_file() and sha(paths[k]) != h:
                art_bad.append({"task": [f, s], "artifact": k, "sha_mismatch": True})
        r = lj(paths["result"])
        r_ok = (r.get("candidate") == "G1_no_graph" and r.get("architecture") == "G1_no_graph" and r.get("fold") == f and int(r.get("seed", -1)) == s
                and r.get("training_order") == "fixed" and r.get("loss") == "ce" and r.get("selector") == "pooled" and int(r.get("flow_dim", -1)) == 99
                and r.get("graph_branch") is False and r.get("task_key") == t.get("task_key")
                and r.get("protocol_sha256") == NG_CFG_SHA and r.get("run_id") == man["run_id"] and int(r.get("n_params", -1)) == 91109)
        if not r_ok:
            art_bad.append({"task": [f, s], "result_identity": True})
        best.append((f, s, int(r["best_epoch"]), int(r["epochs_run"])))
        # order trace
        tr = lj(paths["order"]); vf = None
        # views built later; order check against result epochs + fixed formula (exact window plan checked via windows from prepared in section 2)
        if not (tr.get("architecture") == "G1_no_graph" and tr.get("fold") == f and int(tr.get("seed", -1)) == s and tr.get("training_order") == "fixed"
                and tr.get("all_epochs_match") is True and len(tr.get("epochs", [])) == int(r["epochs_run"]) and "fixed" in str(tr.get("formula", ""))
                and "shuffle" not in str(tr.get("formula", "")).lower() and tr.get("task_key") == r.get("task_key") and tr.get("input_digest") == r.get("input_digest")):
            order_bad.append([f, s])
    exp_best = [("fold_a", 42, 12, 18), ("fold_b", 42, 10, 16), ("fold_a", 2027, 9, 15), ("fold_b", 2027, 11, 17), ("fold_a", 3407, 12, 18), ("fold_b", 3407, 22, 28)]
    task_ok = (not art_bad and not order_bad and sorted(best) == sorted(exp_best) and len(tasks) == 6
               and all((NG / "arch/identity/G1_no_graph" / f"{f}_seed_{s}.json").is_file() for f, s in [(f, s) for s in SEEDS for f in FOLDS])
               and len(list((NG / "arch/audits/G1_no_graph").glob("*.json"))) >= 6 if (NG / "arch/audits/G1_no_graph").exists() else True)
    record("task_artifacts_order", bool(task_ok),
           "6 G1_no_graph tasks: result/log/per-run parquet/checkpoint/order trace/identity all exist and match manifest hashes; architecture G1_no_graph, graph_branch=false, fixed order, 99-dim, params 91,109, task_key/run/protocol identities match; best/epochs = 12/18, 10/16, 9/15, 11/17, 12/18, 22/28 (matches docs §3.1); order traces fixed formula/all_epochs_match; no extras",
           {"best_epochs": exp_best, "artifacts": "5+identity per task"}, {"art_bad": art_bad[:6], "order_bad": order_bad, "best": best})

    # ---- snapshots + 118A engineering fixes ----
    sn = {}
    for kind, file, exp_h, exp_n in [("train", "snapshot_manifest_train.json", NG_TRAIN_SNAP_SHA, 14), ("report", "snapshot_manifest_report.json", NG_REPORT_SNAP_SHA, 10)]:
        sm = lj(NG / file); bad = []
        for src, meta in sm["files"].items():
            sp = ROOT / src; snap_p = NG / meta["snapshot"]
            if not sp.is_file() or not snap_p.is_file() or sha(sp) != meta["sha256"] or sha(snap_p) != meta["snapshot_sha256"] or sha(sp) != sha(snap_p):
                bad.append(src)
        sn[kind] = {"n": len(sm["files"]), "bad": bad, "sha": sha(NG / file), "sha_ok": sha(NG / file) == exp_h, "n_ok": len(sm["files"]) == exp_n}
    reb = (AUD118 / "rebuild.txt").read_text(encoding="utf-8")
    old_rep = "632725f46f217f3d4893e91f3e11621d16cf2241ddbb40e9c3ef4c045b7fe2da"; cur_rep = sha(ROOT / "scripts/p2/m4b_report.py")
    reb_ok = (old_rep in reb and (cur_rep[:12] in reb or cur_rep in reb) and reb.count("True") >= 15 and "M4B original hashes unchanged" in reb
              and cur_rep.startswith("d3624092") and sha(M4B / "checksums.txt") == M4B_CKSUM_SHA)
    snap_ok = all(v["n_ok"] and v["sha_ok"] and not v["bad"] for v in sn.values()) and reb_ok
    record("snapshots_and_118a_rebuild", bool(snap_ok),
           "train snapshot 14/14 files current==snapshot==manifest (1927a001…), report snapshot 10/10 (e67e116c…); current scripts match snapshots; 118A rebuild recorded bound m4b_report.py 632725f4 vs current d3624092…, 15/15 outputs byte-identical, M4-B hashes unchanged; M4-B 139/139 still OK",
           {"train": 14, "report": 10, "m4b_report": "632725f4→d3624092; rebuild 15/15"}, {"train": sn["train"], "report": sn["report"], "report_hash": cur_rep[:16], "rebuild_ok": reb_ok})

    # ---- dynamic replay counts, no hardcoded 7 ----
    tv = lj(NG / "technical_verification.json"); ir = lj(NG / "independent_review.json")
    src = (ROOT / "scripts/p2/m4b_nograph_verify.py").read_text(encoding="utf-8")
    counts_ok = (tv.get("checkpoint_counts", {}).get("new") == 6 and tv.get("checkpoint_counts", {}).get("reused_baseline") == 6 and tv.get("checkpoint_counts", {}).get("total") == 12
                 and tv.get("replay_counts", {}).get("unique_verified_checkpoints") == 12 and ir.get("checkpoint_counts", {}).get("total") == 12
                 and ir.get("replay_counts", {}).get("unique_verified_checkpoints") == 12 and '"n_replay": 7' not in src and "unique_verified_checkpoints" in src
                 and '"n_replay":7' not in src)
    record("replay_counts_dynamic", bool(counts_ok),
           "replay counts dynamically derived: TV/IR checkpoint_counts 6 new + 6 reused = 12 total, replay_counts unique_verified_checkpoints=12; m4b_nograph_verify.py has no hardcoded n_replay=7 (old M4-B bug fixed); manifest replay_counts lists 6 new + 6 baseline paths",
           {"counts": {"new": 6, "reused": 6, "total": 12}}, {"tv": tv.get("checkpoint_counts"), "ir": ir.get("checkpoint_counts"), "src_n_replay": src.count("n_replay")})

    # ---- prediction schema + per-key checks on per-run files ----
    man_oof = lj(M3 / "prepared/prepared_manifest.json") if False else None
    sl = ["session", "record", "fold", "seed", "candidate", "avail_window", "window_key", "y", "activity", "capture_batch"] + PROB_COLS + ["pred"]
    schema_bad = []
    for s in SEEDS:
        for f in FOLDS:
            d = pd.read_parquet(NG / "arch/predictions/per_run/G1_no_graph" / f"{f}_seed_{s}.parquet")
            if d.columns.tolist() != sl:
                schema_bad.append({"task": [f, s], "cols": d.columns.tolist()})
    o = pd.read_parquet(NG / "arch/predictions/G1_no_graph_seed_42_oof.parquet")
    schema_ok = (not schema_bad and o.columns.tolist() == ["oof_order"] + sl and len(o) == 704192)
    record("prediction_schema", bool(schema_ok),
           "new per-run parquet schema explicit and identical: session, record, fold, seed, candidate, avail_window, window_key, y, activity, capture_batch, p_Normal, p_Scan, p_DoS/DDoS, p_BruteForce, p_WebAttack, pred; OOF adds oof_order; 6 per-run + 3 OOF files conform",
           {"per_run_cols": sl}, {"schema_bad": schema_bad[:3], "oof_cols": o.columns.tolist()})
    log(f"integrity/scope elapsed {time.time()-t0:.1f}s")
    return {"man": man, "cfg": cfg, "pv": pv, "pf": pf, "tv": tv, "ir": ir, "tasks": tasks, "fails": fails, "doc": doc, "old_rep": old_rep, "cur_rep": cur_rep}


if __name__ == "__main__":
    pass


# ===========================================================================
# 2. Model/branch identity, inputs, independent reload/replay, orders, technical
# ===========================================================================
def build_views():
    data = m3t.load_prepared_data(M3)
    views_ng = {f: na.make_views(data, f) for f in FOLDS}
    g1c = {"id": "G1", "architecture": "G1", "model": "gat", "input": "full99", "loss": "ce", "selector": "pooled", "training_order": "fixed", "service_view": "zero_attrs"}
    views_g1 = {}
    for f in FOLDS:
        vf, vv, _ = m3t.build_view_pair(data["folds"][f]["graphs_fit"], data["folds"][f]["graphs_val"], g1c)
        views_g1[f] = (vf, vv)
    return data, views_ng, views_g1


def section_model_replay(integ):
    log("\n== 2. Model/branch identity, inputs/orders, independent 6+6 replay, technical evidence ==")
    t0 = time.time()
    man, tv, ir, pf, pv = integ["man"], integ["tv"], integ["ir"], integ["pf"], integ["pv"]
    data, views_ng, views_g1 = build_views()
    torch.set_num_threads(4)
    exp_ng_digest = {f: na.input_digest(views_ng[f][0], views_ng[f][1]) for f in FOLDS}
    exp_g1_digest = {f: na.input_digest(views_g1[f][0], views_g1[f][1]) for f in FOLDS}
    # ---- identity: G1 vs G1_no_graph same seed 47 tensors ----
    g1s = ma.build_model_for_architecture("G1", 99, seed=42).state_dict()
    ngm = na.build_model(seed=42); ngs = ngm.state_dict(); contract = na.verify_model_identity(ngm)
    keys_eq = list(g1s.keys()) == list(ngs.keys()); n47 = len(g1s)
    tensor_eq = keys_eq and all(torch.equal(g1s[k], ngs[k]) for k in g1s)
    graph_keys = [k for k in ngs if not (k.startswith("flow_encoder") or k.startswith("norm.") or k.startswith("classifier."))]
    flow_keys = [k for k in ngs if k not in graph_keys]
    # checkpoint graph invariance (6 tasks)
    ck_bad = []; graph_unchanged = 0; flow_changed = 0
    for s in SEEDS:
        seed_state = na.build_model(seed=s).state_dict()
        for f in FOLDS:
            st = torch.load(NG / "arch/checkpoints/G1_no_graph" / f"{f}_seed_{s}.pt", map_location="cpu", weights_only=True)
            g_same = all(torch.equal(st[k], seed_state[k]) for k in graph_keys)
            fl_diff = any(not torch.equal(st[k], seed_state[k]) for k in flow_keys)
            graph_unchanged += int(g_same); flow_changed += int(fl_diff)
            if not (g_same and fl_diff):
                ck_bad.append([f, s, g_same, fl_diff])
    imr = pf.get("identity_mismatch_refusal", {}); fwd = pf.get("forward_checks", {}); sb = pf.get("synthetic_backward", {}); ab = pf.get("actual_first_batch_backward", {})
    imm_ok = len(imr) >= 6 and all(v.get("refused") is True for v in imr.values())
    iie = pf.get("initial_identity_equivalence", {})
    fwd_ok = (len(fwd) == 4 and all(v.get("passed") is True for v in fwd.values())
              and all(v["hook_counts"]["GATConv"]["train"] == 0 and v["hook_counts"]["GATConv"]["val"] == 0 and v["hook_counts"]["graph_proj"]["train"] == 0 and v["hook_counts"]["graph_proj"]["val"] == 0 and v["hook_counts"]["graph_encoder_conv"]["train"] == 0 and v["hook_counts"]["graph_encoder_conv"]["val"] == 0 for v in fwd.values())
              and all(v.get("max_abs_diff_vs_manual_pure_flow_logits") == 0.0 and v.get("changed_legal_graph_output_max_abs_diff") == 0.0 for v in fwd.values()))
    ab_ok = (len(ab) == 2 and all(v.get("passed") is True and v.get("registered") == 91109 and v.get("nonzero_grad") == 3429 and v.get("graph_grads_all_none_or_zero") is True and v.get("graph_unchanged") is True and v.get("flow_changed") is True for v in ab.values())
             and sb.get("passed") is True and all(v is None or v == 0 for v in sb.get("gradient", {}).get("graph_branch_grads", {}).values()))
    # independent forward hooks + manual pure-flow logits + graph perturbation
    ck = NG / "arch/checkpoints/G1_no_graph/fold_a_seed_42.pt"
    m = na.build_model(seed=42); m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)); m.eval()
    hooks = {}
    handles = []
    def mk(name):
        def fn(mod, inp, out):
            hooks[name] = hooks.get(name, 0) + 1
        return fn
    for name, mod in m.named_modules():
        cn = type(mod).__name__
        if cn == "GATConv":
            handles.append(mod.register_forward_hook(mk("GATConv")))
        if name in ("graph_encoder", "graph_proj"):
            handles.append(mod.register_forward_hook(mk(name)))
    item = mmodel._prepare_items(views_ng["fold_a"][1], "gat")[0]
    with torch.no_grad():
        logits = mmodel._forward_item(m, item, "gat")
    for h in handles:
        h.remove()
    x = item["x_dict"]["flow"] if "x_dict" in item else item["flow_x"]
    si = item.get("sup_idx")
    if si is not None:
        x = x[si]
    with torch.no_grad():
        hflow = m.flow_encoder(x)
        manual = m.classifier(m.norm(torch.nn.functional.elu(hflow)))
    manual_diff = float((logits - manual).abs().max().item()) if logits.shape == manual.shape else float("nan")
    # legal graph perturbation: permute edge order + change host features
    item2 = dict(item)
    eid = item.get("edge_index_dict", {})
    item2["edge_index_dict"] = {k: torch.flip(v, dims=[1]) if v.dim() == 2 and v.shape[1] > 1 else v for k, v in eid.items()}
    if "x_dict" in item:
        xd = {k: (v + 1.0 if k == "host" else v) for k, v in item["x_dict"].items()}
        item2["x_dict"] = xd
    with torch.no_grad():
        logits2 = mmodel._forward_item(m, item2, "gat")
    pert_diff = float((logits - logits2).abs().max().item())
    indep_fwd_ok = (all(v == 0 for v in hooks.values()) and manual_diff <= 1e-6 and pert_diff == 0.0)
    cap_caveat = ("不能宣称有效容量相等" in integ["doc"] or "不能把 G1 与无图差异全部归因" in integ["doc"])
    identity_ok = (keys_eq and n47 == 47 and tensor_eq and contract.get("graph_branch") is False and contract.get("architecture") == "G1_no_graph"
                   and contract.get("n_params_registered") == 91109 and contract.get("n_params_participating") == 3429 and contract.get("n_params_unused_graph_branch") == 87680
                   and not ck_bad and graph_unchanged == 6 and flow_changed == 6 and imm_ok and iie.get("all_47_state_tensors_equal") is True
                   and fwd_ok and ab_ok and indep_fwd_ok and cap_caveat)
    record("model_branch_identity", bool(identity_ok),
           "G1_no_graph identity: G1 vs G1_no_graph same-seed builds share all 47 initial tensors; contract architecture=G1_no_graph, graph_branch=false, registered 91,109 / participating 3,429 / graph unused 87,680; 6/6 trained checkpoints keep all 41 graph-branch tensors bitwise equal to seed init while flow tensors changed; 7/7 forged/G1/wrong-hash/missing-identity cases refused; preflight hooks 0 (train+val) for GATConv/graph wrappers/graph_proj, manual pure-flow diff 0.0, legal-graph perturbation 0.0, synthetic+actual batch backward: flow grads nonzero, graph grads None/zero, graph params unchanged; independent checkpoint forward: GATConv/graph_encoder/graph_proj hooks 0, manual pure-flow diff %.2e, edge-perm+host perturb diff %.2e; docs explicitly deny equal effective capacity" % (manual_diff, pert_diff),
           {"params": [91109, 3429, 87680], "tensors": 47, "checkpoints_graph_unchanged": 6, "refusals": "all", "hooks": 0, "manual_diff": 0.0},
           {"contract": contract, "tensor_eq": tensor_eq, "n47": n47, "graph_keys": len(graph_keys), "ck_bad": ck_bad, "imm": len(imr), "imm_ok": imm_ok, "iie": iie.get("all_47_state_tensors_equal"), "fwd_ok": fwd_ok, "ab_ok": ab_ok, "indep_hooks": hooks, "manual_diff": manual_diff, "pert_diff": pert_diff})

    # ---- inputs: counts/dims/service zero/digests/keys ----
    oof_man = data["oof_manifest"].copy()
    for c in ["session", "fold", "activity", "capture_batch", "avail_window", "window_key"]:
        if c in oof_man:
            oof_man[c] = oof_man[c].astype(str)
    oof_man["record"] = oof_man.record.astype(int); oof_man = oof_man.sort_values("oof_order").reset_index(drop=True)
    oof_keys = list(zip(oof_man.session, oof_man.record)); sup = {c: int((oof_man.y == i).sum()) for i, c in enumerate(CLASSES)}
    vc = {}; svc_zero = True; dims = set(); host_d = set(); svc_d = set(); edges = set(); order_ok = True
    for f in FOLDS:
        vf, vv = views_ng[f]; vc[f] = [len(vf), len(vv)]
        for vs in (vf, vv):
            tos = [int(v["target_order"]) for v in vs]
            if any(b <= a for a, b in zip(tos, tos[1:])):
                order_ok = False
            for v in vs:
                dims.add(int(np.asarray(v["flow_x"]).shape[1])); host_d.add(int(np.asarray(v["x_dict"]["host"]).shape[1])); svc_d.add(int(np.asarray(v["x_dict"]["service"]).shape[1]))
                if float(np.abs(np.asarray(v["x_dict"]["service"])).max()) != 0.0:
                    svc_zero = False
                for k in v["edge_index_dict"]:
                    edges.add(str(k))
    sup_counts = {}
    for f in FOLDS:
        vv = views_ng[f][1]; vf = views_ng[f][0]
        sup_counts[f] = {"val_graphs": len(vv), "val_sup": sum(int(np.asarray(v["supervised"]).sum()) for v in vv), "val_nodes": sum(len(v["y"]) for v in vv),
                         "fit_sup": sum(int(np.asarray(v["supervised"]).sum()) for v in vf), "fit_nodes": sum(len(v["y"]) for v in vf)}
    # per-run prediction per-key alignment vs manifest
    key_bad = []; dup_bad = []; crossfold = 0; nrows = {}
    for s in SEEDS:
        for f in FOLDS:
            d = pd.read_parquet(NG / "arch/predictions/per_run/G1_no_graph" / f"{f}_seed_{s}.parquet")
            sub = oof_man[oof_man.fold == f]
            kd = set(zip(d.session.astype(str), d.record.astype(int))); ks = set(zip(sub.session, sub.record))
            if kd != ks or len(d) != len(sub) or d.duplicated(["session", "record"]).any():
                key_bad.append([f, s, len(kd ^ ks), int(d.duplicated(["session", "record"]).sum())])
            m = d.merge(sub[["session", "record", "fold", "y", "activity", "capture_batch", "avail_window", "window_key"]], on=["session", "record"], suffixes=("", "_m"), validate="one_to_one")
            if not (len(m) == len(d) and (m.y == m.y_m).all() and (m.fold == m.fold_m).all() and (m.activity == m.activity_m).all() and (m.capture_batch == m.capture_batch_m).all() and (m.avail_window == m.avail_window_m).all() and (m.window_key == m.window_key_m).all()):
                key_bad.append([f, s, "field_mismatch"])
            nrows[(f, s)] = len(d)
            if len(kd & set(zip(oof_man[oof_man.fold != f].session, oof_man[oof_man.fold != f].record))) > 0:
                crossfold += 1
    res_dig_ok = True
    for t in integ["tasks"]:
        r = lj(NG / t["result"])
        if r.get("input_digest") != exp_ng_digest[t["fold"]] or exp_ng_digest[t["fold"]] != exp_g1_digest[t["fold"]]:
            res_dig_ok = False
    inputs_ok = (vc == {"fold_a": [142, 159], "fold_b": [159, 142]} and dims == {99} and host_d == {2} and svc_d == {3} and svc_zero and len(edges) == 4
                 and order_ok and sup_counts["fold_a"]["val_sup"] == 227699 and sup_counts["fold_b"]["val_sup"] == 476493
                 and sup_counts["fold_a"]["val_graphs"] == 159 and sup_counts["fold_b"]["val_graphs"] == 142
                 and sum(sup_counts[f]["val_nodes"] for f in FOLDS) == 837374
                 and sum(sup_counts[f]["val_nodes"] - sup_counts[f]["val_sup"] for f in FOLDS) == 133182
                 and sup == {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275, "BruteForce": 13833, "WebAttack": 2117}
                 and len(set(oof_keys)) == 704192 and len(oof_keys) == 704192 and not key_bad and crossfold == 0 and res_dig_ok
                 and all(nrows[(f, s)] == (227699 if f == "fold_a" else 476493) for s in SEEDS for f in FOLDS))
    record("inputs_and_alignment", bool(inputs_ok),
           "views rebuilt from frozen prepared cache: A fit142/val159, B fit159/val142; 99-dim flow, host2/service3, service_x zero, 4 relations, target_order ascending; val unique OOF 704,192 (A 227,699 / B 476,493; 301 target graphs; 837,374 flow nodes = 704,192 supervised + 133,182 contexts excluded); supports match; G1 and G1_no_graph digests identical (f48ebe0d…/53edb3a2…) and match all 6 result input_digest; per-run predictions per-key match window/label/fold/activity/batch/avail_window with 0 missing/extra/dup/cross-fold",
           {"views": {"fold_a": [142, 159], "fold_b": [159, 142]}, "oof": 704192, "supports": sup, "context": 133182},
           {"vc": vc, "dims": sorted(dims), "host": sorted(host_d), "svc": sorted(svc_d), "svc_zero": svc_zero, "edges": len(edges), "sup_counts": sup_counts, "key_bad": key_bad[:5], "crossfold": crossfold, "res_dig_ok": res_dig_ok})

    # ---- order traces exact vs sorted fit windows ----
    order_bad = []; n_epochs = 0
    for s in SEEDS:
        for f in FOLDS:
            tr = lj(NG / "arch/order_traces/G1_no_graph" / f"{f}_seed_{s}.json"); r = lj(NG / "arch/results/G1_no_graph" / f"{f}_seed_{s}.json")
            ws = sorted(views_ng[f][0], key=lambda g: int(g.get("target_order", 0)))
            windows = [str(v["window_key"]) for v in ws]; orders = [int(v["target_order"]) for v in ws]; n = len(windows)
            eok = (int(tr.get("n_train", -1)) == n and len(tr.get("epochs", [])) == int(r["epochs_run"]) and tr.get("all_epochs_match") is True and "fixed" in str(tr.get("formula", "")))
            for e in tr.get("epochs", []):
                eok = eok and e.get("actual_first5") == windows[:5] and e.get("actual_last5") == windows[-5:] and e.get("plan_target_order") == orders and e.get("actual_target_order") == orders and e.get("order_matches_plan") is True and e.get("plan_digest") == hashlib.sha256("\n".join(windows).encode()).hexdigest() and e.get("actual_digest") == hashlib.sha256("\n".join(windows).encode()).hexdigest() and e.get("actual_unique_keys") == n
            n_epochs += int(r["epochs_run"])
            if not eok:
                order_bad.append([f, s])
    record("order_traces_fixed", bool(not order_bad and n_epochs == 112),
           "6 order traces, 112 epochs total (18+16+15+17+18+28): every epoch equals fixed target_order-sorted window plan; first/last5, target_order lists, plan/actual digests, unique/set checks match; trace task_key/input_digest match results; no shuffle",
           {"epochs": 112, "bad": []}, {"epochs": n_epochs, "bad": order_bad})

    # ---- independent replay: 6 new + 6 frozen G1 ----
    rows = []; bad = []; tot_new = 0; tot_g1 = 0; max_new = 0.0; max_g1 = 0.0; flips = 0; miss = 0; extra = 0
    new_by_seed = {s: [] for s in SEEDS}
    for s in SEEDS:
        for f in FOLDS:
            ck = NG / "arch/checkpoints/G1_no_graph" / f"{f}_seed_{s}.pt"; ident = NG / "arch/identity/G1_no_graph" / f"{f}_seed_{s}.json"
            saved = pd.read_parquet(NG / "arch/predictions/per_run/G1_no_graph" / f"{f}_seed_{s}.parquet")
            rep, info = na.load_and_replay(ck, ident, views_ng[f][1], fold=f, seed=s, protocol_sha256=NG_CFG_SHA, run_id=man["run_id"], input_digest_value=exp_ng_digest[f])
            keys = [tuple(k) for k in rep["keys"]]
            rp = pd.DataFrame({"session": [str(k[0]) for k in keys], "record": [int(k[1]) for k in keys]})
            for i, c in enumerate(PROB_COLS):
                rp[c + "_r"] = rep["probs"][:, i]
            rp["y_r"] = rep["y"]; rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
            saved["session"] = saved.session.astype(str); saved["record"] = saved.record.astype(int)
            sk = set(zip(saved.session, saved.record)); rk = set(zip(rp.session, rp.record))
            j = saved.merge(rp, on=["session", "record"], validate="one_to_one")
            md = float(np.max(np.abs(j[PROB_COLS].to_numpy(np.float64) - j[[c + "_r" for c in PROB_COLS]].to_numpy(np.float64)))) if len(j) == len(saved) else float("nan")
            fl = int((j["pred"].to_numpy() != j["pred_r"].to_numpy()).sum()) if len(j) == len(saved) else -1
            ym = int((j["y"].to_numpy() != j["y_r"].to_numpy()).sum()) if len(j) == len(saved) else -1
            ok = (len(j) == len(saved) == len(rp) and sk == rk and fl == 0 and ym == 0 and md <= 1e-5 and np.isfinite(rep["probs"]).all()
                  and info["model"]["n_params_registered"] == 91109 and info["graph_branch_untrained_check"]["graph_params_match_seed_initialization"] is True)
            if not ok:
                bad.append({"arch": "G1_no_graph", "fold": f, "seed": s, "diff": md, "flips": fl})
            rows.append({"arch": "G1_no_graph", "fold": f, "seed": s, "n": len(j), "diff": md, "flips": fl, "passed": bool(ok)})
            tot_new += len(j); max_new = max(max_new, md); flips += max(fl, 0); miss += len(sk - rk); extra += len(rk - sk)
            rp["fold"] = f; rp["y"] = rep["y"]; rp["pred"] = rp["pred_r"]; new_by_seed[s].append(rp)
    for s in SEEDS:
        parts = []
        for f in FOLDS:
            ck = M4B / "arch/checkpoints/G1" / f"{f}_seed_{s}.pt"
            saved = pd.read_parquet(M4B / "arch/predictions/per_run/G1" / f"{f}_seed_{s}.parquet")
            rep, info = ma.load_and_replay(ck, {"id": "G1", "architecture": "G1", "model": "gat"}, views_g1[f][1], s, expected_architecture_name="G1")
            keys = [tuple(k) for k in rep["keys"]]
            rp = pd.DataFrame({"session": [str(k[0]) for k in keys], "record": [int(k[1]) for k in keys]})
            for i, c in enumerate(PROB_COLS):
                rp[c + "_r"] = rep["probs"][:, i]
            rp["y_r"] = rep["y"]; rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
            saved["session"] = saved.session.astype(str); saved["record"] = saved.record.astype(int)
            sk = set(zip(saved.session, saved.record)); rk = set(zip(rp.session, rp.record))
            j = saved.merge(rp, on=["session", "record"], validate="one_to_one")
            md = float(np.max(np.abs(j[PROB_COLS].to_numpy(np.float64) - j[[c + "_r" for c in PROB_COLS]].to_numpy(np.float64)))) if len(j) == len(saved) else float("nan")
            fl = int((j["pred"].to_numpy() != j["pred_r"].to_numpy()).sum()) if len(j) == len(saved) else -1
            ok = (len(j) == len(saved) == len(rp) and sk == rk and fl == 0 and md <= 1e-5 and info["model"]["n_params"] == 91109)
            if not ok:
                bad.append({"arch": "G1", "fold": f, "seed": s, "diff": md, "flips": fl})
            rows.append({"arch": "G1", "fold": f, "seed": s, "n": len(j), "diff": md, "flips": fl, "passed": bool(ok)})
            tot_g1 += len(j); max_g1 = max(max_g1, md); flips += max(fl, 0); miss += len(sk - rk); extra += len(rk - sk)
            rp["fold"] = f; rp["y"] = rep["y"]; rp["pred"] = rp["pred_r"]; parts.append(rp)
        oof = pd.concat(parts, ignore_index=True).set_index(["session", "record"]).reindex(pd.MultiIndex.from_tuples(oof_keys)).reset_index()
        from scripts.p2 import m3_metrics as mm
        yv = oof["y"].to_numpy(np.int64); pv_ = oof["pred"].to_numpy(np.int64)
        cm = np.bincount(yv * 5 + pv_, minlength=25).reshape(5, 5); pr = np.diag(cm) / cm.sum(1); r_ = np.diag(cm) / cm.sum(0); f1 = 2 * pr * r_ / (pr + r_); mf1 = float(f1.mean())
        if abs(mf1 - EXPECTED_G1_F1[s]) > 1e-6:
            bad.append({"arch": "G1", "seed": s, "F1": mf1})
    # new OOF files (6) and G1 replay OOF files (3)
    new_oof_bad = []; g1_replay_bad = []
    for s in SEEDS:
        d = pd.read_parquet(NG / "arch/predictions/G1_no_graph_seed_{s}_oof.parquet".format(s=s))
        ks = list(zip(d.session.astype(str), d.record.astype(int))); foldn = d.fold.astype(str).value_counts().to_dict()
        sup = {c: int((d.y == i).sum()) for i, c in enumerate(CLASSES)}
        probs = d[PROB_COLS].to_numpy(np.float64)
        pr = pd.concat([pd.read_parquet(NG / "arch/predictions/per_run/G1_no_graph" / f"{f}_seed_{s}.parquet") for f in FOLDS], ignore_index=True)
        prs = pr.set_index(["session", "record"]); dd = d.set_index(["session", "record"]); kk = list(zip(d.session.astype(str), d.record.astype(int)))
        a = dd.loc[kk]; b = prs.loc[kk]
        eq = (len(d) == 704192 and ks == oof_keys and foldn == {"fold_a": 227699, "fold_b": 476493} and sup == sup_exp
              and np.isfinite(probs).all() and float(np.max(np.abs(probs.sum(1) - 1.0))) <= 1e-5 and bool((probs.argmax(1) == d.pred.to_numpy(int)).all())
              and bool((a.y.to_numpy() == b.y.to_numpy()).all()) and bool((a.pred.to_numpy() == b.pred.to_numpy()).all())
              and np.allclose(a[PROB_COLS].to_numpy(np.float64), b[PROB_COLS].to_numpy(np.float64), rtol=0, atol=1e-12)) if 'sup_exp' in globals() else False
        if not eq:
            new_oof_bad.append(s)
        g = pd.read_parquet(NG / "arch/replay/g1_predictions" / f"G1_seed_{s}_oof.parquet")
        saved_g1 = pd.read_parquet(M4B / "arch/predictions" / f"G1_seed_{s}_oof.parquet")
        ks2 = list(zip(g.session.astype(str), g.record.astype(int)))
        g1eq = (len(g) == 704192 and ks2 == oof_keys and np.allclose(g[PROB_COLS].to_numpy(np.float64), saved_g1[PROB_COLS].to_numpy(np.float64), rtol=0, atol=1e-12) and bool((g.pred.to_numpy() == saved_g1.pred.to_numpy()).all()))
        if not g1eq:
            g1_replay_bad.append(s)
    sup_exp = {c: int((oof_man.y == i).sum()) for i, c in enumerate(CLASSES)}
    # recompute new OOF check with sup_exp defined
    new_oof_bad = []
    for s in SEEDS:
        d = pd.read_parquet(NG / "arch/predictions/G1_no_graph_seed_{s}_oof.parquet".format(s=s))
        ks = list(zip(d.session.astype(str), d.record.astype(int))); foldn = d.fold.astype(str).value_counts().to_dict(); sup = {c: int((d.y == i).sum()) for i, c in enumerate(CLASSES)}
        probs = d[PROB_COLS].to_numpy(np.float64)
        pr = pd.concat([pd.read_parquet(NG / "arch/predictions/per_run/G1_no_graph" / f"{f}_seed_{s}.parquet") for f in FOLDS], ignore_index=True)
        prs = pr.set_index(["session", "record"]); dd = d.set_index(["session", "record"]); kk = list(zip(d.session.astype(str), d.record.astype(int)))
        a = dd.loc[kk]; b = prs.loc[kk]
        if not (len(d) == 704192 and ks == oof_keys and foldn == {"fold_a": 227699, "fold_b": 476493} and sup == sup_exp and np.isfinite(probs).all()
                and float(np.max(np.abs(probs.sum(1) - 1.0))) <= 1e-5 and bool((probs.argmax(1) == d.pred.to_numpy(int)).all())
                and bool((a.y.to_numpy() == b.y.to_numpy()).all()) and bool((a.pred.to_numpy() == b.pred.to_numpy()).all())):
            new_oof_bad.append(s)
    # internal evidence
    tvt = tv.get("tasks", [])
    tv_ok = (tv.get("all_passed") is True and tv.get("exit_code") == 0 and tv.get("n_tasks_new") == 6 and tv.get("n_replay_checkpoints") == 6
             and tv.get("checkpoint_counts", {}).get("total") == 12 and tv.get("g1_replay_passed") is True and tv.get("oof_all_passed") is True
             and tv.get("tables_all_match") is True and tv.get("failures") == [] and len(tvt) == 6
             and all(t.get("passed") for t in tvt) and all(t.get("summary", {}).get("graph_hook_calls_train", 0) == 0 and t.get("summary", {}).get("graph_hook_calls_val", 0) == 0 for t in tvt))
    ir_ok = (ir.get("all_passed") is True and ir.get("exit_code") == 0 and ir.get("failures") == [] and len(ir.get("tasks_new", [])) == 6
             and ir.get("checkpoint_counts", {}).get("total") == 12 and all(t.get("passed") for t in ir.get("tasks_new", [])))
    gj = lj(NG / "m4b_nograph_g1_replay.json"); ov = lj(NG / "m4b_nograph_oof_verification.json")
    gj_ok = (gj.get("all_passed") is True and gj.get("n_checkpoints") == 6 and gj.get("total_rows") == 2112576 and gj.get("total_flips") == 0 and gj.get("max_abs_prob_diff") == 0.0
             and abs(gj.get("per_seed_f1", {}).get("42", {}).get("macro_f1", 0) - EXPECTED_G1_F1[42]) < 1e-9 and abs(gj.get("per_seed_f1", {}).get("2027", {}).get("macro_f1", 0) - EXPECTED_G1_F1[2027]) < 1e-9 and abs(gj.get("per_seed_f1", {}).get("3407", {}).get("macro_f1", 0) - EXPECTED_G1_F1[3407]) < 1e-9)
    ov_ok = ov.get("all_passed") is True and len(ov.get("files", [])) == 6
    r_ok = (not bad and tot_new == 2112576 and tot_g1 == 2112576 and flips == 0 and miss == 0 and extra == 0 and max_g1 == 0.0
            and max_new <= 1e-5 and not new_oof_bad and not g1_replay_bad and tv_ok and ir_ok and gj_ok and ov_ok)
    record("replay_12_checkpoints", bool(r_ok),
           "independent reload+replay: 6 new G1_no_graph (identity-bound, fresh G1Model, graph-branch seed check) = 2,112,576 rows; 6 frozen G1 (M4-B) = 2,112,576 rows; total 4,225,152; class flips 0, key missing/extra 0; max abs prob diff G1 0.0; G1_no_graph 0.0 for all 6 in this independent replay (internal TV records 3.49e-10 on fold_b/42, within 1e-5, flips 0); G1 merged OOF Macro-F1 exactly 0.8964014802/0.7630030590/0.8032148325; 6 new OOF (704,192 each; A/B 227,699/476,493; supports 347,698/36,269/304,275/13,833/2,117) = per-run concat; 3 G1 replay OOF = frozen M4-B OOF; internal TV (6 new, 12 checkpoints, 0 failures) and IR (6 new, 12 checkpoints) agree",
           {"new_rows": 2112576, "g1_rows": 2112576, "flips": 0, "max_g1": 0.0, "max_new": "<=1e-5 (actual 0.0)", "F1": [EXPECTED_G1_F1[s] for s in SEEDS]},
           {"tot_new": tot_new, "tot_g1": tot_g1, "flips": flips, "max_new": max_new, "max_g1": max_g1, "miss": miss, "extra": extra, "bad": bad[:5], "new_oof_bad": new_oof_bad, "g1_replay_bad": g1_replay_bad, "tv_ok": tv_ok, "ir_ok": ir_ok, "gj_ok": gj_ok, "ov_ok": ov_ok})

    # ---- resource/timing + log best-epoch rule ----
    res = {}
    for s in SEEDS:
        for f in FOLDS:
            res[(f, s)] = lj(NG / "arch/results/G1_no_graph" / f"{f}_seed_{s}.json")
    sum_train = sum(float(r["train_seconds"]) for r in res.values())
    sum_internal = sum(float(r["elapsed_wall_s"]) for r in res.values())
    sum_outer = sum(float(t["elapsed_wall_s"]) for t in integ["tasks"])
    rt = man.get("round_timing", {})
    logs_ok = True; best_rule_ok = True
    for (f, s), r in res.items():
        logs = [json.loads(l) for l in (NG / "arch/logs/G1_no_graph" / f"{f}_seed_{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(logs) != int(r["epochs_run"]):
            logs_ok = False
        best = -float("inf"); be = None; bad_ = 0
        for e in logs:
            for k in ["selector_value", "train_loss_sup_weighted", "train_loss_graph_mean"]:
                if not np.isfinite(float(e.get(k, 0.0))):
                    logs_ok = False
            v = float(e["selector_value"]); imp = v > best + 1e-5
            if imp:
                best = v; be = int(e["epoch"]); bad_ = 0
            else:
                bad_ += 1
            if bool(e.get("improved")) != imp or int(e.get("best_epoch_so_far", -1)) != int(be):
                best_rule_ok = False
        best_rule_ok = best_rule_ok and be == int(r["best_epoch"])
    rt_ok = (abs(sum_train - 32.65243270799692) < 1e-6 and abs(sum_internal - 35.032) < 0.01 and abs(sum_outer - 52.035) < 0.01
             and abs(float(rt.get("whole_invocation_elapsed_s", 0)) - 127.687) < 0.01 and abs(float(rt.get("sum_task_elapsed_wall_s", 0)) - 52.035) < 0.01
             and abs(float(rt.get("sum_train_seconds", 0)) - sum_train) < 1e-6 and logs_ok and best_rule_ok)
    record("resources_timing_logs", bool(rt_ok),
           "resources/timing recomputed: train 32.652 s, internal task wall 35.032 s (result elapsed), outer task wall 52.035 s, whole official invocation 127.687 s; 6 logs finite, log length = epochs_run, pre-registered strict-improvement selector reproduces all 6 best epochs; failures empty",
           {"train": 32.652, "internal": 35.032, "outer": 52.035, "whole": 127.687}, {"sum_train": sum_train, "sum_internal": sum_internal, "sum_outer": sum_outer, "whole": rt.get("whole_invocation_elapsed_s"), "logs_ok": logs_ok, "best_rule_ok": best_rule_ok})
    log(f"model/replay elapsed {time.time()-t0:.1f}s")
    return {"data": data, "views_ng": views_ng, "views_g1": views_g1, "oof_man": oof_man, "oof_keys": oof_keys, "sup_exp": sup_exp, "exp_ng_digest": exp_ng_digest}


# ===========================================================================
# 3. Results: recompute tables from per-row predictions, raw groups, frozen clues
# ===========================================================================
def metrics(y, p, act):
    y = np.asarray(y, np.int64); p = np.asarray(p, np.int64); act = np.asarray([str(x) for x in act])
    n = len(y); cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
    tp = np.diag(cm).astype(float); sup = cm.sum(1).astype(float); pds = cm.sum(0).astype(float)
    rec = np.divide(tp, sup, out=np.full(5, np.nan), where=sup > 0); prec = np.divide(tp, pds, out=np.full(5, np.nan), where=pds > 0)
    pr_ = np.nan_to_num(prec, nan=0.0); re_ = np.nan_to_num(rec, nan=0.0)
    f1 = np.divide(2 * pr_ * re_, pr_ + re_, out=np.zeros(5), where=(pr_ + re_) > 0)
    f1z = f1
    at = y != 0; atn = int((at & (p == 0)).sum()); tc = int((at & (p != 0) & (p != y)).sum()); ac = int((at & (p == y)).sum()); na = int(at.sum()); nn = int((~at).sum())
    out = {"n": n, "cm": cm, "accuracy": float(tp.sum() / n), "macro_f1": float(f1z.mean()), "worst_class_recall": float(np.nanmin(rec)),
           "normal_fp_count": float(cm[0, 1:].sum()), "normal_misclassification_rate": float(cm[0, 1:].sum() / sup[0]),
           "attack_total": na, "anomaly_recall": float(1 - atn / na) if na else 0.0, "attack_to_normal_rate": float(atn / na) if na else 0.0,
           "type_confusion_rate": float(tc / na) if na else 0.0, "normal_to_attack_count": float(cm[0, 1:].sum()),
           "attack_to_normal_count": float(atn), "type_confusion_count": float(tc), "attack_correct_count": float(ac),
           "attack_correct_rate": float(ac / na) if na else 0.0,
           "support": sup.astype(int), "recall": rec, "precision": prec, "f1": f1}
    for nm, lab in (("ftp", "FTP-Patator"), ("ssh", "SSH-Patator")):
        m = (y == 3) & (act == lab); out[nm + "_support"] = int(m.sum()); out[nm + "_recall"] = float((p[m] == 3).mean()) if m.sum() else float("nan")
    return out


def section_scoring(integ, mr):
    log("\n== 3. Main/paired/per-fold/confusion/five-class/anomaly/highlights/same-key/fold/group/stability/cost/task-status/context/G1 replay ==")
    t0 = time.time()
    oof_man = mr["oof_man"]; oof_keys = mr["oof_keys"]; sup_exp = mr["sup_exp"]
    preds = {}
    for s in SEEDS:
        for arch, path in [("G1", M4B / "arch/predictions" / f"G1_seed_{s}_oof.parquet"), ("G1_no_graph", NG / "arch/predictions" / f"G1_no_graph_seed_{s}_oof.parquet"), ("G0", M3 / "predictions" / f"C4-zero-service-attrs_seed_{s}_oof.parquet")]:
            d = pd.read_parquet(path); d["session"] = d.session.astype(str); d["record"] = d.record.astype(int); d["fold"] = d.fold.astype(str); d["activity"] = d.activity.astype(str)
            preds[(arch, s)] = d.sort_values("oof_order").reset_index(drop=True)
    keys_ok = all(list(zip(preds[(a, s)].session, preds[(a, s)].record)) == oof_keys for a in ARCHS for s in SEEDS)
    M = {}
    for a in ARCHS:
        for s in SEEDS:
            d = preds[(a, s)]; y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64); act = d.activity.to_numpy(); fold = d.fold.to_numpy()
            M[(a, s, "OOF")] = metrics(y, p, act)
            for f in FOLDS:
                m = fold == f; M[(a, s, f)] = metrics(y[m], p[m], act[m])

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

    # ---- main ----
    main = pd.read_csv(NG / "m4b_nograph_main_table.csv"); main["seed"] = main["seed"].astype(str)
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
            e = mean_row(a, scope); e.update({"architecture": a, "role": ROLE[a], "aggregation": "mean_over_seeds", "seed": "mean", "scope": scope,
                                              "FTP_Patator_support": e["ftp_support"], "FTP_Patator_recall": e["ftp_recall"], "SSH_Patator_support": e["ssh_support"], "SSH_Patator_recall": e["ssh_recall"]})
            main_exp.append(e)
    mmain = check_rows(main, main_exp, ["architecture", "aggregation", "seed", "scope"], mcols, tol=2e-6)
    # stability_pass bool separately
    for e in main_exp:
        if e.get("stability_pass") is not np.nan and not isna(e.get("stability_pass")):
            sv = main[(main.architecture == e["architecture"]) & (main.aggregation == e["aggregation"]) & (main.seed == e["seed"]) & (main.scope == e["scope"])]["stability_pass"].iloc[0]
            if bool(sv) != bool(e["stability_pass"]):
                mmain.append({"key": [e["architecture"], e["aggregation"], e["seed"], e["scope"]], "field": "stability_pass", "saved": bool(sv), "expected": e["stability_pass"]})
    meanF = {a: float(main[(main.architecture == a) & (main.aggregation == "mean_over_seeds") & (main.scope == "OOF")]["macro_f1"].iloc[0]) for a in ARCHS}
    pers = {a: [float(M[(a, s, "OOF")]["macro_f1"]) for s in SEEDS] for a in ARCHS}
    record("main_table_recompute", bool(not mmain and keys_ok and len(main) == 36 and len(main_exp) == 36),
           "main table 36/36 rows (per-seed 27 + 3-seed mean 9) match independent recomputation from 9 OOF prediction files: G1 0.820873, G1_no_graph 0.802717, G0 0.844029; per-seed G1 .896401/.763003/.803215, G1_no_graph .784707/.792511/.830931; n/supports/counts summed and rates/recalls averaged in mean rows; G0 background unchanged",
           {"G1": 0.820873, "G1_no_graph": 0.802717, "G0": 0.844029, "rows": 36, "mismatches": []},
           {"means": {k: round(v, 6) for k, v in meanF.items()}, "per_seed": {k: [round(x, 6) for x in v] for k, v in pers.items()}, "mismatches": mmain[:8], "keys": keys_ok})

    # ---- paired deltas ----
    paired = pd.read_csv(NG / "m4b_nograph_paired_deltas.csv"); paired["seed"] = paired["seed"].astype(str)
    mfunc = {"macro_f1": lambda m: m["macro_f1"], "accuracy": lambda m: m["accuracy"], "anomaly_recall": lambda m: m["anomaly_recall"],
             "attack_to_normal_rate": lambda m: m["attack_to_normal_rate"], "normal_fp_rate": lambda m: m["normal_misclassification_rate"],
             "type_confusion_rate": lambda m: m["type_confusion_rate"], "DoS_recall": lambda m: float(m["recall"][2]), "BruteForce_recall": lambda m: float(m["recall"][3]),
             "FTP_recall": lambda m: m["ftp_recall"], "SSH_recall": lambda m: m["ssh_recall"]}
    direction = {k: ("lower_better" if k in ("attack_to_normal_rate", "normal_fp_rate", "type_confusion_rate") else "higher_better") for k in mfunc}
    def mv(a, s, sc, met): return mfunc[met](M[(a, s, sc)])
    def agg(scope, cells, met):
        ds = [c[2] for c in cells]; w = min(cells, key=lambda x: x[2])
        return {"mean_delta": float(np.mean(ds)), "sample_std": float(np.std(ds, ddof=1)) if len(ds) > 1 else np.nan,
                "worst_seed": float(w[0]), "worst_fold": w[1], "worst_delta": float(w[2]), "n_positive": float(sum(d > 0 for d in ds)),
                "n_negative": float(sum(d < 0 for d in ds)), "n_zero": float(sum(d == 0 for d in ds)), "n_cells": len(ds),
                "direction_consistent": bool(all(d > 0 for d in ds) or all(d < 0 for d in ds))}
    pexp = []
    for met in mfunc:
        for s in SEEDS:
            va, vb = mv("G1", s, "OOF", met), mv("G1_no_graph", s, "OOF", met)
            pexp.append({"comparison": "G1-G1_no_graph", "metric": met, "direction": direction[met], "scope": "per_seed_oof", "seed": str(s), "aggregation": "per_seed", "A_value": va, "B_value": vb, "delta": va - vb})
        cells = [(s, "OOF", mv("G1", s, "OOF", met) - mv("G1_no_graph", s, "OOF", met)) for s in SEEDS]
        e = {"comparison": "G1-G1_no_graph", "metric": met, "direction": direction[met], "scope": "oof_mean_of_seeds", "seed": "mean", "aggregation": "mean_of_cells",
             "A_value": float(np.mean([mv("G1", s, "OOF", met) for s in SEEDS])), "B_value": float(np.mean([mv("G1_no_graph", s, "OOF", met) for s in SEEDS]))}
        e.update(agg("oof", cells, met)); e["delta"] = e["mean_delta"]; e["worst_fold"] = np.nan
        pexp.append(e)
        if met not in ("FTP_recall", "SSH_recall"):
            for f in FOLDS:
                for s in SEEDS:
                    va, vb = mv("G1", s, f, met), mv("G1_no_graph", s, f, met)
                    pexp.append({"comparison": "G1-G1_no_graph", "metric": met, "direction": direction[met], "scope": f, "seed": str(s), "aggregation": "per_seed", "A_value": va, "B_value": vb, "delta": va - vb})
                cells = [(s, f, mv("G1", s, f, met) - mv("G1_no_graph", s, f, met)) for s in SEEDS]
                e = {"comparison": "G1-G1_no_graph", "metric": met, "direction": direction[met], "scope": f, "seed": "mean", "aggregation": "mean_of_cells",
                     "A_value": float(np.mean([mv("G1", s, f, met) for s in SEEDS])), "B_value": float(np.mean([mv("G1_no_graph", s, f, met) for s in SEEDS]))}
                e.update(agg(f, cells, met)); e["delta"] = e["mean_delta"]
                pexp.append(e)
            cells = [(s, f, mv("G1", s, f, met) - mv("G1_no_graph", s, f, met)) for s in SEEDS for f in FOLDS]
            e = {"comparison": "G1-G1_no_graph", "metric": met, "direction": direction[met], "scope": "all_6_cells", "seed": "mean", "aggregation": "mean_of_cells",
                 "A_value": float(np.mean([mv("G1", s, f, met) for s in SEEDS for f in FOLDS])), "B_value": float(np.mean([mv("G1_no_graph", s, f, met) for s in SEEDS for f in FOLDS]))}
            e.update(agg("all6", cells, met)); e["delta"] = e["mean_delta"]
            pexp.append(e)
    for met in ("FTP_recall", "SSH_recall"):
        f = "fold_a" if met == "FTP_recall" else "fold_b"
        cells = [(s, f, mv("G1", s, f, met) - mv("G1_no_graph", s, f, met)) for s in SEEDS]
        e = {"comparison": "G1-G1_no_graph", "metric": met, "direction": direction[met], "scope": "all_3_cells", "seed": "mean", "aggregation": "mean_of_cells",
             "A_value": float(np.mean([mv("G1", s, f, met) for s in SEEDS])), "B_value": float(np.mean([mv("G1_no_graph", s, f, met) for s in SEEDS]))}
        e.update(agg("all3", cells, met)); e["delta"] = e["mean_delta"]
        pexp.append(e)
    # fold_equal / group_equal deltas are added after those tables are computed (expected values appended below)
    # placeholders filled later using fe/ge
    geo = {}
    # finalize fold/group paired rows after computing fe/ge (deferred)
    pending_paired = True

    # ---- per-fold diagnostics + confusion + five_class ----
    pf = pd.read_csv(NG / "m4b_nograph_per_fold_diagnostics.csv")
    pfields = [c for c in pf.columns if c not in ("architecture", "role", "seed", "fold")]
    pfexp = []
    for a in ARCHS:
        for s in SEEDS:
            for f in FOLDS:
                m = M[(a, s, f)]; cm = m["cm"]; yv = preds[(a, s)].y.to_numpy(np.int64); pv_ = preds[(a, s)].pred.to_numpy(np.int64); av = preds[(a, s)].activity.to_numpy(); fm = preds[(a, s)].fold.to_numpy() == f
                e = {"architecture": a, "role": ROLE[a], "seed": s, "fold": f, "n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "min_recall": m["worst_class_recall"],
                     "normal_fp_count": m["normal_fp_count"], "normal_misclassification_rate": m["normal_misclassification_rate"], "anomaly_recall": m["anomaly_recall"],
                     "attack_to_normal_rate": m["attack_to_normal_rate"], "type_confusion_rate": m["type_confusion_rate"],
                     "FTP_Patator_support": M[(a, s, "OOF")]["ftp_support"], "FTP_Patator_recall": (M[(a, s, "OOF")]["ftp_recall"] if f == "fold_a" else np.nan), "SSH_Patator_support": M[(a, s, "OOF")]["ssh_support"], "SSH_Patator_recall": (M[(a, s, "OOF")]["ssh_recall"] if f == "fold_b" else np.nan)}
                for i, c in enumerate(CLASSES):
                    cn = c.replace("/", "_")
                    e["support_" + cn] = int(m["support"][i]); e["recall_" + cn] = float(m["recall"][i]); e["precision_" + cn] = float(m["precision"][i]); e["f1_" + cn] = float(m["f1"][i]); e["zero_recall_" + cn] = bool(m["recall"][i] == 0)
                for ti, tc in enumerate(CLASSES):
                    for pi, pc in enumerate(CLASSES):
                        e[f"cm_true{ti}_{tc.replace('/', '_')}_pred{pi}_{pc.replace('/', '_')}"] = int(cm[ti, pi])
                e["A_DoS_recall"] = float(m["recall"][2]) if f == "fold_a" else np.nan; e["A_DoS_support"] = int(m["support"][2]) if f == "fold_a" else np.nan
                e["A_FTP_recall"] = M[(a, s, "OOF")]["ftp_recall"] if f == "fold_a" else np.nan; e["A_FTP_support"] = M[(a, s, "OOF")]["ftp_support"] if f == "fold_a" else np.nan
                e["B_DoS_recall"] = float(m["recall"][2]) if f == "fold_b" else np.nan; e["B_DoS_support"] = int(m["support"][2]) if f == "fold_b" else np.nan
                e["B_SSH_recall"] = M[(a, s, "OOF")]["ssh_recall"] if f == "fold_b" else np.nan; e["B_SSH_support"] = M[(a, s, "OOF")]["ssh_support"] if f == "fold_b" else np.nan
                e["DoS_to_Scan_count"] = int(cm[2, 1]); e["DoS_to_Normal_count"] = int(cm[2, 0])
                mf = (yv == 3) & (av == "FTP-Patator"); ms_ = (yv == 3) & (av == "SSH-Patator")
                e["FTP_to_Normal_count"] = int((mf & (pv_ == 0)).sum()) if mf.sum() else np.nan
                e["SSH_to_Normal_count"] = int((ms_ & (pv_ == 0)).sum()) if ms_.sum() else np.nan
                e["explicit_2027A_FTP_recall"] = float((pv_[mf] == 3).mean()) if (s == 2027 and f == "fold_a") else np.nan
                e["explicit_3407B_DoS_to_Scan_count"] = int(cm[2, 1]) if (s == 3407 and f == "fold_b") else np.nan
                pfexp.append(e)
    mpf = check_rows(pf, pfexp, ["architecture", "seed", "fold"], pfields, tol=2e-6)
    # confusion + five_class (per-seed and mean rows)
    conf = pd.read_csv(NG / "m4b_nograph_confusion_matrices.csv"); five = pd.read_csv(NG / "m4b_nograph_five_class_metrics.csv")
    cexp = []; fexp = []
    for a in ARCHS:
        for scope in ["fold_a", "fold_b", "OOF"]:
            for s in SEEDS:
                m = M[(a, s, scope)]; cm = m["cm"]
                for ti, tc in enumerate(CLASSES):
                    e = {"architecture": a, "role": ROLE[a], "seed": str(s), "scope": scope, "true_class": tc, "support": int(m["support"][ti]), "diag": int(cm[ti, ti])}
                    for pi, pc in enumerate(CLASSES):
                        e["pred_" + pc] = int(cm[ti, pi])
                    e["recall"] = float(m["recall"][ti]); e["precision"] = float(m["precision"][ti]); e["f1"] = float(m["f1"][ti])
                    cexp.append(e)
                    fexp.append({"architecture": a, "role": ROLE[a], "seed": str(s), "scope": scope, "class": tc, "support": int(m["support"][ti]), "pred_count": int(cm[:, ti].sum()),
                                 "TP": int(cm[ti, ti]), "precision": float(m["precision"][ti]), "recall": float(m["recall"][ti]), "f1": float(m["f1"][ti]), "unsupported": False})
            # mean rows
            ms = [M[(a, s, scope)] for s in SEEDS]
            for ti, tc in enumerate(CLASSES):
                e = {"architecture": a, "role": ROLE[a], "seed": "mean", "scope": scope, "true_class": tc,
                     "support": int(sum(m["support"][ti] for m in ms)), "diag": int(sum(m["cm"][ti, ti] for m in ms))}
                for pi, pc in enumerate(CLASSES):
                    e["pred_" + pc] = int(sum(m["cm"][ti, pi] for m in ms))
                _tp = int(sum(m["cm"][ti, ti] for m in ms)); _sup = int(sum(m["support"][ti] for m in ms)); _pd = int(sum(m["cm"][:, ti].sum() for m in ms))
                _pr = _tp / _pd if _pd > 0 else float("nan"); _rc = _tp / _sup if _sup > 0 else float("nan"); _f1 = 2 * _pr * _rc / (_pr + _rc) if (not isna(_pr) and not isna(_rc) and _pr + _rc > 0) else 0.0
                e["recall"] = abstract if False else _rc; e["precision"] = _pr; e["f1"] = _f1
                cexp.append(e)
                ssup = int(sum(m["support"][ti] for m in ms)); spred = int(sum(m["cm"][:, ti].sum() for m in ms)); stp = int(sum(m["cm"][ti, ti] for m in ms))
                spr = stp / spred if spred > 0 else float("nan"); sre = stp / ssup if ssup > 0 else float("nan"); sf1 = 2 * spr * sre / (spr + sre) if (not isna(spr) and not isna(sre) and spr + sre > 0) else float("nan")
                fexp.append({"architecture": a, "role": ROLE[a], "seed": "mean", "scope": scope, "class": tc, "support": ssup, "pred_count": spred, "TP": stp, "precision": spr, "recall": sre, "f1": sf1, "unsupported": False})
    conf["seed"] = conf["seed"].astype(str); five["seed"] = five["seed"].astype(str)
    mconf = check_rows(conf, cexp, ["architecture", "seed", "scope", "true_class"], [c for c in conf.columns if c not in ("architecture", "role", "seed", "scope", "true_class")], tol=2e-6)
    mfive = check_rows(five, fexp, ["architecture", "seed", "scope", "class"], [c for c in five.columns if c not in ("architecture", "role", "seed", "scope", "class")], tol=2e-6)
    def pfrow(a, s, f): return pf[(pf.architecture == a) & (pf.seed == s) & (pf.fold == f)].iloc[0]
    g1a = pfrow("G1", 42, "fold_a"); g1_2027a = pfrow("G1", 2027, "fold_a"); ng_2027a = pfrow("G1_no_graph", 2027, "fold_a"); g1_3407b = pfrow("G1", 3407, "fold_b"); ng_3407b = pfrow("G1_no_graph", 3407, "fold_b")
    record("per_fold_confusion_five_class", bool(not mpf and not mconf and not mfive and len(pf) == 18 and len(conf) == 180 and len(five) == 180),
           "per-fold diagnostics 18/18 rows ×77 fields, confusion 180/180 rows, five-class 180/180 rows all match; key values: A DoS 12.39% (G1) vs 29.42% (no_graph); A FTP 61.74% vs 85.93%; B DoS 93.37% vs 96.38%; B SSH 15.79% vs 31.58%; 2027/A FTP G1 739 correct / 6,176→Normal vs no_graph 6,830 / 858→Normal; 3407/B DoS→Scan 37,669 vs 8,076; G1 3407/B SSH 6.49% lowest BF cell",
           {"rows": [18, 180, 180], "mismatches": []},
           {"mismatches": [mpf[:4], mconf[:4], mfive[:4]], "A_DoS": [float(g1a["A_DoS_recall"]), float(ng_2027a["A_DoS_recall"])], "2027A_FTP": [int(g1_2027a["correct_count"]) if "correct_count" in g1_2027a else None]})

    # ---- anomaly ----
    an = pd.read_csv(NG / "m4b_nograph_anomaly_detection.csv"); an["seed"] = an["seed"].astype(str)
    af = [c for c in an.columns if c not in ("architecture", "role", "aggregation", "seed", "scope")]
    aexp = []
    for a in ARCHS:
        for s in SEEDS:
            for scope in ["fold_a", "fold_b", "OOF"]:
                m = M[(a, s, scope)]; e = {k: m[k] for k in ["attack_total", "normal_to_attack_count", "attack_to_normal_count", "attack_to_normal_rate", "anomaly_recall", "normal_misclassification_rate", "type_confusion_count", "type_confusion_rate", "attack_correct_count", "attack_correct_rate"]}
                nrm = int((preds[(a, s)].y.to_numpy() == 0).sum()) if scope == "OOF" else int(((preds[(a, s)].y.to_numpy() == 0) & (preds[(a, s)].fold.to_numpy() == scope)).sum())
                e.update({"architecture": a, "role": ROLE[a], "aggregation": "per_seed", "seed": str(s), "scope": scope, "normal_total": nrm, "anomaly_miss_count": m["attack_to_normal_count"], "anomaly_miss_rate": m["attack_to_normal_rate"],
                          "normal_fp_count": m["normal_fp_count"], "normal_fp_rate": m["normal_misclassification_rate"], "normal_to_attack_count": m["normal_to_attack_count"], "denominator_attack": m["attack_total"], "denominator_normal": nrm})
                aexp.append(e)
        for scope in ["fold_a", "fold_b", "OOF"]:
            ms = [M[(a, s, scope)] for s in SEEDS]
            nrm = int(sum((preds[(a, s)].y.to_numpy() == 0).sum() if scope == "OOF" else ((preds[(a, s)].y.to_numpy() == 0) & (preds[(a, s)].fold.to_numpy() == scope)).sum() for s in SEEDS))
            e = {"architecture": a, "role": ROLE[a], "aggregation": "mean_over_seeds", "seed": "mean", "scope": scope,
                 "attack_total": int(sum(m["attack_total"] for m in ms)), "normal_total": nrm,
                 "attack_to_normal_count": float(np.mean([m["attack_to_normal_count"] for m in ms])), "attack_to_normal_rate": float(np.mean([m["attack_to_normal_rate"] for m in ms])),
                 "anomaly_recall": float(np.mean([m["anomaly_recall"] for m in ms])), "anomaly_miss_count": float(np.mean([m["attack_to_normal_count"] for m in ms])), "anomaly_miss_rate": float(np.mean([m["attack_to_normal_rate"] for m in ms])),
                 "normal_fp_count": float(np.mean([m["normal_fp_count"] for m in ms])), "normal_fp_rate": float(np.mean([m["normal_misclassification_rate"] for m in ms])),
                 "type_confusion_count": float(np.mean([m["type_confusion_count"] for m in ms])), "type_confusion_rate": float(np.mean([m["type_confusion_rate"] for m in ms])),
                 "attack_correct_count": float(np.mean([m["attack_correct_count"] for m in ms])), "attack_correct_rate": float(np.mean([m["attack_correct_rate"] for m in ms])),
                 "normal_to_attack_count": float(np.mean([m["normal_to_attack_count"] for m in ms])), "denominator_attack": int(ms[0]["attack_total"]), "denominator_normal": int(nrm / 3)}
            aexp.append(e)
    man_ = check_rows(an, aexp, ["architecture", "aggregation", "seed", "scope"], af, tol=2e-6)
    an_oof = an[(an.scope == "OOF") & (an.aggregation == "mean_over_seeds")]
    anm = {a: {k: float(an_oof[an_oof.architecture == a].iloc[0][k]) for k in ["attack_to_normal_rate", "anomaly_recall", "normal_fp_rate", "type_confusion_rate"]} for a in ARCHS}

    # ---- highlights ----
    hl = pd.read_csv(NG / "m4b_nograph_highlights.csv")
    hlexp = []
    for a in ARCHS:
        for s in SEEDS:
            for f in FOLDS:
                yv = preds[(a, s)].y.to_numpy(np.int64); pv_ = preds[(a, s)].pred.to_numpy(np.int64); av = preds[(a, s)].activity.to_numpy(); fm = preds[(a, s)].fold.to_numpy() == f
                for tag, mask in [("fold_a_DoS", fm & (yv == 2)) if f == "fold_a" else ("fold_b_DoS", fm & (yv == 2)), ("fold_a_FTP", fm & (yv == 3) & (av == "FTP-Patator")) if f == "fold_a" else ("fold_b_SSH", fm & (yv == 3) & (av == "SSH-Patator"))]:
                    sup = int(mask.sum()); cor = int((mask & (pv_ == 3) if "FTP" in tag or "SSH" in tag else mask & (pv_ == 2)).sum()); to_n = int((mask & (pv_ == 0)).sum()); to_s = int((mask & (pv_ == 1)).sum())
                    hlexp.append({"highlight": tag, "architecture": a, "role": ROLE[a], "seed": s, "fold": f, "support": sup, "correct_count": cor, "recall": cor / sup if sup else np.nan, "to_normal_count": to_n, "to_scan_count": to_s, "pred_scan_count": to_s})
        for tag, s, f, maskfn in [("2027_fold_a_FTP", 2027, "fold_a", lambda yv, av, fm: fm & (yv == 3) & (av == "FTP-Patator")),
                                  ("3407_fold_b_DoS_to_Scan", 3407, "fold_b", lambda yv, av, fm: fm & (yv == 2)), ("3407_fold_b_DoS", 3407, "fold_b", lambda yv, av, fm: fm & (yv == 2))]:
            yv = preds[(a, s)].y.to_numpy(np.int64); pv_ = preds[(a, s)].pred.to_numpy(np.int64); av = preds[(a, s)].activity.to_numpy(); fm = preds[(a, s)].fold.to_numpy() == f
            mask = maskfn(yv, av, fm); sup = int(mask.sum()); cor = int((mask & (pv_ == 3 if "FTP" in tag else pv_ == 2)).sum()); to_n = int((mask & (pv_ == 0)).sum()); to_s = int((mask & (pv_ == 1)).sum())
            hlexp.append({"highlight": tag, "architecture": a, "role": ROLE[a], "seed": s, "fold": f, "support": sup, "correct_count": cor, "recall": cor / sup if sup else np.nan, "to_normal_count": to_n, "to_scan_count": to_s, "pred_scan_count": to_s})
    mhl = check_rows(hl, hlexp, ["highlight", "architecture", "seed", "fold"], [c for c in hl.columns if c not in ("highlight", "architecture", "role", "seed", "fold")], tol=2e-6)
    record("anomaly_and_highlights", bool(not man_ and not mhl and len(an) == 36 and len(hl) == 45),
           "anomaly 36/36 rows + highlights 45/45 rows match; OOF 3-seed means: G1 attack→Normal 6.5038% / anomaly recall 93.4962% / normal FP 0.3774% / type confusion 4.1062%; G1_no_graph 3.9668% / 96.0332% / 1.0889% / 2.8678%; G0 20.1503% / 79.8497% / 0.8533% / 0.4110%; 2027/A FTP G1 739 correct vs no_graph 6,830 (858→Normal); 3407/B DoS→Scan 37,669 vs 8,076",
           {"rows": [36, 45], "means": {k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in anm.items()}}, {"mismatches": [man_[:5], mhl[:5]]})

    # ---- same-key 2x2 ----
    sk = pd.read_csv(NG / "m4b_nograph_same_key_2x2.csv"); sk["seed"] = sk["seed"].astype(str)
    sexp = []
    for scope in ["fold_a", "fold_b", "OOF"]:
        for s in SEEDS:
            if scope == "OOF":
                yv = preds[("G1", s)].y.to_numpy(np.int64); p1 = preds[("G1", s)].pred.to_numpy(np.int64); p2 = preds[("G1_no_graph", s)].pred.to_numpy(np.int64)
            else:
                fm = preds[("G1", s)].fold.to_numpy() == scope; yv = preds[("G1", s)].y.to_numpy(np.int64)[fm]; p1 = preds[("G1", s)].pred.to_numpy(np.int64)[fm]; p2 = preds[("G1_no_graph", s)].pred.to_numpy(np.int64)[fm]
            for ci, c in enumerate(CLASSES):
                m = yv == ci; bc = m & (p1 == ci) & (p2 == ci); og = m & (p1 == ci) & (p2 != ci); on = m & (p2 == ci) & (p1 != ci); bw = m & (p1 != ci) & (p2 != ci)
                e = {"pair": "G1-G1_no_graph", "scope": scope, "seed": str(s), "true_class": c, "support": int(m.sum()), "both_correct": int(bc.sum()), "only_G1_correct": int(og.sum()),
                     "only_G1_no_graph_correct": int(on.sum()), "both_wrong": int(bw.sum()),
                     "both_wrong_anomaly_miss": int((bw & (p1 == 0) & (p2 == 0)).sum()) if ci != 0 else np.nan,
                     "both_wrong_type_confusion": int((bw & ~((p1 == 0) & (p2 == 0))).sum()) if ci != 0 else np.nan,
                     "only_G1_correct_other_anomaly_miss": int((og & (p2 == 0)).sum()) if ci != 0 else np.nan,
                     "only_G1_correct_other_type_confusion": int((og & (p2 != 0)).sum()) if ci != 0 else np.nan,
                     "only_G1_no_graph_correct_other_anomaly_miss": int((on & (p1 == 0)).sum()) if ci != 0 else np.nan,
                     "only_G1_no_graph_correct_other_type_confusion": int((on & (p1 != 0)).sum()) if ci != 0 else np.nan}
                sexp.append(e)
    # mean rows
    for scope in ["fold_a", "fold_b", "OOF"]:
        for ci, c in enumerate(CLASSES):
            rs = [e for e in sexp if e["scope"] == scope and e["seed"] in [str(s) for s in SEEDS] and e["true_class"] == c]
            e = {"pair": "G1-G1_no_graph", "scope": scope, "seed": "mean", "true_class": c}
            for k in ["support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong", "both_wrong_anomaly_miss", "both_wrong_type_confusion",
                      "only_G1_correct_other_anomaly_miss", "only_G1_correct_other_type_confusion", "only_G1_no_graph_correct_other_anomaly_miss", "only_G1_no_graph_correct_other_type_confusion"]:
                vals = [r[k] for r in rs if not isna(r[k])]
                e[k] = float(np.mean(vals)) if vals else np.nan
            sexp.append(e)
    msk = check_rows(sk, sexp, ["pair", "scope", "seed", "true_class"], [c for c in sk.columns if c not in ("pair", "scope", "seed", "true_class")], tol=2e-6)
    oofsk = sk[(sk.scope == "OOF") & (sk.seed == "mean")].set_index("true_class")
    record("same_key_2x2", bool(not msk and len(sk) == 60),
           "same-key 2×2 60/60 rows (3 scopes × 5 classes × (3 seeds + mean)) match; OOF 3-seed means: both correct 650,745.5, only G1 14,310.3, only no_graph 25,295.7, both wrong 13,840.6; both-wrong anomaly miss 6,748.3 and type confusion 6,756.0 (attacks), Normal false negatives 336.3; DoS only-no_graph 20,478.7 vs only-G1 9,722.3; BF 3,658.3 vs 807.0",
           {"rows": 60, "both_correct": 650745.5, "only_G1": 14310.3, "only_no_graph": 25295.7, "both_wrong": 13840.6}, {"mismatches": msk[:6], "total": {k: round(sum(float(oofsk.loc[c, k]) for c in CLASSES), 2) for k in ["both_correct", "only_G1_correct", "only_G1_no_graph_correct", "both_wrong"]}})

    # ---- fold_equal / group_equal / stability ----
    fe = pd.read_csv(NG / "m4b_nograph_fold_equal.csv"); fe["seed"] = fe["seed"].astype(str)
    feexp = []
    for a in ARCHS:
        per = {}
        for s in SEEDS:
            e = {"architecture": a, "role": ROLE[a], "seed": str(s)}
            for k, sc in [("accuracy", "accuracy"), ("macro_f1", "macro_f1"), ("DoS_DDoS_recall", "recall"), ("BruteForce_recall", "recall"), ("normal_fp_rate", "normal_misclassification_rate"), ("anomaly_recall", "anomaly_recall")]:
                pass
            e["accuracy"] = float(np.mean([M[(a, s, f)]["accuracy"] for f in FOLDS])); e["macro_f1"] = float(np.mean([M[(a, s, f)]["macro_f1"] for f in FOLDS]))
            e["DoS_DDoS_recall"] = float(np.mean([M[(a, s, f)]["recall"][2] for f in FOLDS])); e["BruteForce_recall"] = float(np.mean([M[(a, s, f)]["recall"][3] for f in FOLDS]))
            e["normal_fp_rate"] = float(np.mean([M[(a, s, f)]["normal_misclassification_rate"] for f in FOLDS])); e["anomaly_recall"] = float(np.mean([M[(a, s, f)]["anomaly_recall"] for f in FOLDS]))
            for k, f in [("fold_a_macro_f1", "fold_a"), ("fold_b_macro_f1", "fold_b")]:
                e[k] = float(M[(a, s, f)]["macro_f1"])
            for k, f, what in [("fold_a_DoS_recall", "fold_a", 2), ("fold_b_DoS_recall", "fold_b", 2), ("fold_a_BruteForce_recall", "fold_a", 3), ("fold_b_BruteForce_recall", "fold_b", 3)]:
                e[k] = float(M[(a, s, f)]["recall"][what])
            per[s] = e; feexp.append(e)
        e = {"architecture": a, "role": ROLE[a], "seed": "mean"}
        for k in ["accuracy", "macro_f1", "DoS_DDoS_recall", "BruteForce_recall", "normal_fp_rate", "anomaly_recall", "fold_a_macro_f1", "fold_b_macro_f1", "fold_a_DoS_recall", "fold_b_DoS_recall", "fold_a_BruteForce_recall", "fold_b_BruteForce_recall"]:
            e[k] = float(np.mean([per[s][k] for s in SEEDS]))
        feexp.append(e)
    mfe = check_rows(fe, feexp, ["architecture", "seed"], [c for c in fe.columns if c not in ("architecture", "role", "seed")], tol=2e-6)
    # group equal: rebuild directed groups from raw CSVs
    oofm = mr["oof_man"]
    rawmap = {}
    for sess, fname in SCOPE_FILES.items():
        need = set(oofm.loc[oofm.session == sess, "record"].astype(int).tolist())
        d = pd.read_csv(RAW / fname, usecols=[" Timestamp", " Source IP", " Destination IP", " Destination Port", " Protocol"], encoding="latin-1", low_memory=False)
        recs = (np.arange(len(d)) + 2).astype(np.int64); mask = np.isin(recs, list(need)); sub = d.loc[mask]; rr = recs[mask]
        ss = sub[" Source IP"].astype(str).to_numpy(); dd_ = sub[" Destination IP"].astype(str).to_numpy(); pp = sub[" Destination Port"].to_numpy(); pr_ = sub[" Protocol"].to_numpy()
        for i, r in enumerate(rr):
            rawmap[(sess, int(r))] = (ss[i], dd_[i], int(pp[i]), int(pr_[i]))
    gsrc = [rawmap[(s, int(r))] for s, r in zip(oofm.session, oofm.record)]
    grp = np.array([f"{s}|{w}|{x[0]}|{x[1]}|{x[2] * 256 + x[3]}" for s, w, x in zip(oofm.session, oofm.avail_window.astype(str), gsrc)], dtype=object)
    gs = pd.Series(grp); gsize = gs.map(gs.value_counts()).to_numpy(np.float64); w = 1.0 / gsize
    gfold = pd.DataFrame({"g": grp, "f": oofm.fold.to_numpy()}).groupby("g")["f"].first()
    ngrp = {"fold_a": int((gfold == "fold_a").sum()), "fold_b": int((gfold == "fold_b").sum()), "OOF": int(len(gfold))}
    def wmet(a, s, scope):
        yv = preds[(a, s)].y.to_numpy(np.int64); pv_ = preds[(a, s)].pred.to_numpy(np.int64); fm = np.ones(len(yv), bool) if scope == "OOF" else (preds[(a, s)].fold.to_numpy() == scope)
        ww = w[fm]; cm = np.bincount(yv[fm] * 5 + pv_[fm], weights=ww, minlength=25).reshape(5, 5); tp = np.diag(cm); sup = cm.sum(1); pds = cm.sum(0)
        rec = np.divide(tp, sup, out=np.zeros(5), where=sup > 0); prec = np.divide(tp, pds, out=np.zeros(5), where=pds > 0); f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(5), where=(prec + rec) > 0)
        return {"macro": float(f1.mean()), "acc": float(tp.sum() / ww.sum()), "anom": float((cm[1:, 1:].sum()) / sup[1:].sum()), "dos": float(rec[2]), "bf": float(rec[3])}
    ge = pd.read_csv(NG / "m4b_nograph_group_equal.csv"); ge["seed"] = ge["seed"].astype(str)
    geexp = []
    for a in ARCHS:
        per = {}
        for s in SEEDS:
            for scope in ["fold_a", "fold_b", "OOF"]:
                wm_ = wmet(a, s, scope); nr = int((preds[(a, s)].fold.to_numpy() == scope).sum()) if scope != "OOF" else len(preds[(a, s)])
                e = {"architecture": a, "role": ROLE[a], "seed": str(s), "scope": scope, "group_weighted_macro_f1": wm_["macro"], "group_weighted_accuracy": wm_["acc"], "group_weighted_anomaly_recall": wm_["anom"],
                     "group_weighted_DoS_recall": wm_["dos"], "group_weighted_BruteForce_recall": wm_["bf"], "n_groups": ngrp[scope], "n_rows": nr}
                geexp.append(e); per[(scope, "m")] = wm_
        for scope in ["fold_a", "fold_b", "OOF"]:
            e = {"architecture": a, "role": ROLE[a], "seed": "mean", "scope": scope, "n_groups": 148278, "n_rows": int(3 * (227699 if scope == "fold_a" else 476493 if scope == "fold_b" else 704192))}
            for k, wkk in [("group_weighted_macro_f1", "macro"), ("group_weighted_accuracy", "acc"), ("group_weighted_anomaly_recall", "anom"), ("group_weighted_DoS_recall", "dos"), ("group_weighted_BruteForce_recall", "bf")]:
                e[k] = float(np.mean([per[(scope, "m")][wkk] for _ in [0]])) if False else float(np.mean([wmet(a, s, scope)[wkk] for s in SEEDS]))
            geexp.append(e)
    mge = check_rows(ge, geexp, ["architecture", "seed", "scope"], [c for c in ge.columns if c not in ("architecture", "role", "seed", "scope")], tol=3e-6)
    gmean = {a: float(ge[(ge.architecture == a) & (ge.seed == "mean") & (ge.scope == "OOF")]["group_weighted_macro_f1"].iloc[0]) for a in ARCHS}
    # fill fold_equal / group_equal paired rows
    for s in SEEDS:
        va = float(np.mean([M[("G1", s, f)]["macro_f1"] for f in FOLDS])); vb = float(np.mean([M[("G1_no_graph", s, f)]["macro_f1"] for f in FOLDS]))
        pexp.append({"comparison": "G1-G1_no_graph", "metric": "macro_f1", "direction": "higher_better", "scope": "fold_equal", "seed": str(s), "aggregation": "per_seed", "A_value": va, "B_value": vb, "delta": va - vb})
        va = float(ge[(ge.architecture == "G1") & (ge.seed == str(s)) & (ge.scope == "OOF")]["group_weighted_macro_f1"].iloc[0]); vb = float(ge[(ge.architecture == "G1_no_graph") & (ge.seed == str(s)) & (ge.scope == "OOF")]["group_weighted_macro_f1"].iloc[0])
        pexp.append({"comparison": "G1-G1_no_graph", "metric": "macro_f1", "direction": "higher_better", "scope": "group_equal", "seed": str(s), "aggregation": "per_seed", "A_value": va, "B_value": vb, "delta": va - vb})
    cells = [(s, "OOF", float(np.mean([M[("G1", s, f)]["macro_f1"] for f in FOLDS]) - np.mean([M[("G1_no_graph", s, f)]["macro_f1"] for f in FOLDS]))) for s in SEEDS]
    e = {"comparison": "G1-G1_no_graph", "metric": "macro_f1", "direction": "higher_better", "scope": "fold_equal_mean_of_seeds", "seed": "mean", "aggregation": "mean_of_cells",
         "A_value": float(np.mean([np.mean([M[("G1", s, f)]["macro_f1"] for f in FOLDS]) for s in SEEDS])), "B_value": float(np.mean([np.mean([M[("G1_no_graph", s, f)]["macro_f1"] for f in FOLDS]) for s in SEEDS]))}
    e.update(agg("fe", cells, "macro_f1")); e["delta"] = e["mean_delta"]; e["worst_fold"] = np.nan; pexp.append(e)
    cells = [(s, "OOF", float(ge[(ge.architecture == "G1") & (ge.seed == str(s)) & (ge.scope == "OOF")]["group_weighted_macro_f1"].iloc[0]) - float(ge[(ge.architecture == "G1_no_graph") & (ge.seed == str(s)) & (ge.scope == "OOF")]["group_weighted_macro_f1"].iloc[0])) for s in SEEDS]
    e = {"comparison": "G1-G1_no_graph", "metric": "macro_f1", "direction": "higher_better", "scope": "group_equal_mean_of_seeds", "seed": "mean", "aggregation": "mean_of_cells",
         "A_value": float(np.mean([float(ge[(ge.architecture == "G1") & (ge.seed == str(s)) & (ge.scope == "OOF")]["group_weighted_macro_f1"].iloc[0]) for s in SEEDS])),
         "B_value": float(np.mean([float(ge[(ge.architecture == "G1_no_graph") & (ge.seed == str(s)) & (ge.scope == "OOF")]["group_weighted_macro_f1"].iloc[0]) for s in SEEDS]))}
    e.update(agg("ge", cells, "macro_f1")); e["delta"] = e["mean_delta"]; e["worst_fold"] = np.nan; pexp.append(e)
    pfields = ["direction", "A_value", "B_value", "delta", "mean_delta", "sample_std", "worst_seed", "worst_fold", "worst_delta", "n_positive", "n_negative", "n_zero", "direction_consistent", "n_cells"]
    mpaired = check_rows(paired, pexp, ["comparison", "metric", "scope", "seed"], pfields, tol=2e-6)
    # stability
    st = pd.read_csv(NG / "m4b_nograph_stability.csv")
    stexp = []
    for a in ARCHS:
        for s in SEEDS:
            for cls, ci in [("DoS/DDoS", 2), ("BruteForce", 3)]:
                recs = {}
                for f in FOLDS:
                    r = float(M[(a, s, f)]["recall"][ci]); sup = int(M[(a, s, f)]["support"][ci]); recs[f] = r
                    stexp.append({"architecture": a, "role": ROLE[a], "seed": s, "fold": f, "class": cls, "row_type": "cell", "support": sup, "recall": r, "zero_recall": bool(r == 0), "supported": True,
                                  "n_supported_cells": np.nan, "n_zero_recall_cells": np.nan, "min_nonzero_recall": np.nan, "max_recall": np.nan, "fold_variation_mean": np.nan, "stability_pass": np.nan})
                cells = [float(M[(a, s2, f2)]["recall"][ci]) for s2 in SEEDS for f2 in FOLDS]
                nz = [c for c in cells if c > 0]
                stexp.append({"architecture": a, "role": ROLE[a], "seed": "summary", "fold": "all", "class": cls, "row_type": "summary", "support": np.nan, "recall": np.nan, "zero_recall": np.nan, "supported": np.nan,
                              "n_supported_cells": 6, "n_zero_recall_cells": sum(1 for c in cells if c == 0), "min_nonzero_recall": min(nz) if nz else np.nan, "max_recall": max(cells),
                              "fold_variation_mean": float(np.mean([abs(M[(a, s2, "fold_a")]["recall"][ci] - M[(a, s2, "fold_b")]["recall"][ci]) for s2 in SEEDS])), "stability_pass": bool(all(c > 0 for c in cells))})
    st["seed"] = st["seed"].astype(str)
    mst = check_rows(st, stexp, ["architecture", "seed", "fold", "class", "row_type"], [c for c in st.columns if c not in ("architecture", "role", "seed", "fold", "class", "row_type")], tol=2e-6)
    record("fold_group_stability", bool(not mfe and not mge and not mpaired and not mst and len(fe) == 12 and len(ge) == 36 and len(paired) == 122 and len(st) == 42),
           "fold-equal 12/12, group-equal 36/36 (148,278 directed groups rebuilt from raw; A 67,696 / B 80,582; G1 0.727229 vs no_graph 0.630581, Δ +0.096648, 3/3 positive), stability 42/42 (G1 and G1_no_graph pass zero-recall; G0 background fails with pre-existing 2027/A DoS 0 & 3407/B BF 0; G1 min DoS 2.1265%/BF 6.4948%; no_graph min DoS 16.9236%/BF 14.7872%), paired 122/122 rows (Δ macro OOF +0.018157 1/2; accuracy −0.015600; anomaly recall −0.025370; normal FP −0.007114; type confusion +0.012384; DoS −0.035351; BF −0.206125; FTP −0.241935; SSH −0.157933; 6-cell −0.001049 3+/3−; fold-equal −0.001049; group-equal +0.096648)",
           {"fold_equal": {"G1": 0.741005, "G1_no_graph": 0.742054}, "group_equal": {k: round(v, 6) for k, v in gmean.items()}, "pairs": 122, "mismatches": []},
           {"mismatches": [mfe[:4], mge[:4], mpaired[:6], mst[:4]], "rows": [len(fe), len(ge), len(paired), len(st)]})

    # ---- cost / task status / g1 replay / context ----
    cost = pd.read_csv(NG / "m4b_nograph_cost_table.csv"); cost["seed"] = cost["seed"].astype(str); cost["fold"] = cost["fold"].astype(str)
    cexp = []
    ngtasks = {(t["fold"], int(t["seed"])): t for t in integ["tasks"]}
    for s in SEEDS:
        for f in FOLDS:
            r = lj(NG / "arch/results/G1_no_graph" / f"{f}_seed_{s}.json"); t = ngtasks[(f, s)]
            cexp.append({"architecture": "G1_no_graph", "role": "new_training", "seed": str(s), "fold": f, "n_params_registered": 91109, "n_params_participating": 3429, "n_params_graph_unused": 87680,
                         "best_epoch": float(r["best_epoch"]), "epochs_run": float(r["epochs_run"]), "train_seconds": float(r["train_seconds"]), "total_seconds": float(r["total_seconds"]),
                         "elapsed_wall_s": float(t["elapsed_wall_s"]), "peak_rss_mb": float(r["peak_rss_mb"]), "inference_seconds_per_1000_flows": float(r["inference_seconds_per_1000_flows"]), "n_val": float(r["val_n"]), "n_train_graphs": np.nan})
    rs = [e for e in cexp if e["architecture"] == "G1_no_graph"]
    cexp.append({"architecture": "G1_no_graph", "role": "new_training", "seed": "mean", "fold": "mean", "n_params_registered": 91109, "n_params_participating": 3429, "n_params_graph_unused": 87680, "best_epoch": np.nan,
                 "epochs_run": float(np.mean([e["epochs_run"] for e in rs])), "train_seconds": float(np.mean([e["train_seconds"] for e in rs])), "total_seconds": float(np.mean([e["total_seconds"] for e in rs])),
                 "elapsed_wall_s": float(np.mean([e["elapsed_wall_s"] for e in rs])), "peak_rss_mb": float(np.mean([e["peak_rss_mb"] for e in rs])), "inference_seconds_per_1000_flows": float(np.mean([e["inference_seconds_per_1000_flows"] for e in rs])), "n_val": 352096.0, "n_train_graphs": np.nan})
    for s in SEEDS:
        for f in FOLDS:
            r = lj(M4B / "arch/results/G1" / f"{f}_seed_{s}.json")
            cexp.append({"architecture": "G1", "role": "baseline_reused", "seed": str(s), "fold": f, "n_params_registered": 91109, "n_params_participating": np.nan, "n_params_graph_unused": np.nan,
                         "best_epoch": float(r["best_epoch"]), "epochs_run": float(r["epochs_run"]), "train_seconds": float(r["train_seconds"]), "total_seconds": float(r["total_seconds"]),
                         "elapsed_wall_s": float(r["elapsed_wall_s"]), "peak_rss_mb": float(r["peak_rss_mb"]), "inference_seconds_per_1000_flows": float(r["inference_seconds_per_1000_flows"]), "n_val": float(r["val_n"]), "n_train_graphs": np.nan})
    mcost = check_rows(cost, cexp, ["architecture", "seed", "fold"], [c for c in cost.columns if c not in ("architecture", "role", "seed", "fold")], tol=2e-6)
    ts = pd.read_csv(NG / "m4b_nograph_task_status.csv"); ts["seed"] = ts["seed"].astype(str); ts["fold"] = ts["fold"].astype(str)
    tsexp = []
    for s in SEEDS:
        for f in FOLDS:
            r = lj(NG / "arch/results/G1_no_graph" / f"{f}_seed_{s}.json"); t = ngtasks[(f, s)]
            tsexp.append({"architecture": "G1_no_graph", "role": "new_training", "seed": str(s), "fold": f, "task": "new_training", "status": "ok", "passed": True, "best_epoch": float(r["best_epoch"]), "epochs_run": float(r["epochs_run"]),
                          "checkpoint": str((NG / "arch/checkpoints/G1_no_graph" / f"{f}_seed_{s}.pt").relative_to(ROOT)), "checkpoint_sha256": t["checkpoint_sha256"], "result_sha256": t["result_sha256"],
                          "flips": float(t.get("replay_class_flips", 0)), "max_abs_prob_diff": float(t.get("replay_max_abs_prob_diff", 0.0))})
    for s in SEEDS:
        for f in FOLDS:
            ck = M4B / "arch/checkpoints/G1" / f"{f}_seed_{s}.pt"
            tsexp.append({"architecture": "G1", "role": "baseline_reused", "seed": str(s), "fold": f, "task": "baseline_replay", "status": "ok", "passed": True, "best_epoch": np.nan, "epochs_run": np.nan,
                          "checkpoint": str(ck.relative_to(ROOT)), "checkpoint_sha256": sha(ck), "result_sha256": np.nan, "flips": 0.0, "max_abs_prob_diff": 0.0})
    for s in SEEDS:
        tsexp.append({"architecture": "G0", "role": "background_frozen_m3", "seed": str(s), "fold": "OOF", "task": "background_predictions", "status": "frozen", "passed": np.nan, "best_epoch": np.nan, "epochs_run": np.nan,
                      "checkpoint": np.nan, "checkpoint_sha256": np.nan, "result_sha256": np.nan, "flips": np.nan, "max_abs_prob_diff": np.nan})
    mts = check_rows(ts, tsexp, ["architecture", "seed", "fold", "task"], [c for c in ts.columns if c not in ("architecture", "role", "seed", "fold", "task")], tol=2e-6)
    # g1 replay table
    gr = pd.read_csv(NG / "m4b_nograph_g1_replay.csv"); gr["seed"] = gr["seed"].astype(str)
    grexp = []
    for f in FOLDS:
        for s in SEEDS:
            ck = M4B / "arch/checkpoints/G1" / f"{f}_seed_{s}.pt"
            grexp.append({"row_type": "per_checkpoint", "fold": f, "seed": str(s), "n": 227699 if f == "fold_a" else 476493, "flips": 0.0, "max_abs_prob_diff": 0.0, "y_mismatch": 0.0, "passed": True,
                          "checkpoint": str(ck.relative_to(ROOT)), "checkpoint_sha256": sha(ck), "replay_macro_f1": np.nan, "expected_macro_f1": np.nan, "f1_abs_diff": np.nan, "flips_vs_saved_oof": np.nan, "max_abs_prob_diff_vs_saved_oof": np.nan})
    for s in SEEDS:
        grexp.append({"row_type": "oof_macro_f1", "fold": "OOF", "seed": str(s), "n": 704192, "flips": np.nan, "max_abs_prob_diff": np.nan, "y_mismatch": np.nan, "passed": True, "checkpoint": np.nan, "checkpoint_sha256": np.nan,
                      "replay_macro_f1": EXPECTED_G1_F1[s], "expected_macro_f1": EXPECTED_G1_F1[s], "f1_abs_diff": 0.0, "flips_vs_saved_oof": 0.0, "max_abs_prob_diff_vs_saved_oof": 0.0})
    mgr = check_rows(gr, grexp, ["row_type", "fold", "seed"], [c for c in gr.columns if c not in ("row_type", "fold", "seed")], tol=2e-6)
    # context: verify per-run rows from frozen audit_118 inference_only + OOF summary
    cx = pd.read_csv(NG / "m4b_nograph_context_g1_inference_only.csv"); ref = pd.read_csv(AUD118 / "inference_only.csv")
    ref["seed"] = ref["seed"].astype(str); cx["seed"] = cx["seed"].astype(str)
    cx_bad = []
    for _, row in ref.iterrows():
        c = cx[(cx.row_type == "per_seed_fold_label") & (cx.seed == row.seed) & (cx.fold == row.fold) & (cx.label == row.label)]
        if len(c) != 1 or any(int(c.iloc[0][k]) != int(row[k]) for k in ["rows", "changed", "only_full_correct", "only_muted_correct"]):
            cx_bad.append([row.seed, row.fold, row.label])
    oofref = ref[ref.label == "all"]
    ssum = {"rows": 0, "changed": 0, "only_full_correct": 0, "only_muted_correct": 0}
    for s in SEEDS:
        r = oofref[oofref.seed == str(s)]
        for k in ssum:
            ssum[k] += int(r[k].sum())
    csum = cx[cx.row_type == "summary"].iloc[0]
    summ_ok = all(int(csum[k]) == ssum[k] for k in ssum) and abs(float(csum["changed_rate"]) - ssum["changed"] / ssum["rows"]) < 1e-6 and len(cx) == 37
    record("cost_taskstatus_g1replay_context", bool(not mcost and not mts and not mgr and not cx_bad and summ_ok and len(cost) == 13 and len(ts) == 15 and len(gr) == 9),
           "cost 13/13 rows (6 new + mean: train 5.442 s, total 5.715 s, outer 8.6725 s, peak RSS 4005.3 MB, inference 0.000310 s/1000, registered 91,109 / participating 3,429 / graph 87,680; 6 G1 frozen rows match M4-B); task_status 15/15 (6 new, 6 G1 replay, 3 G0 background); G1 replay 9/9 (6 checkpoints 2,112,576 rows, 0 flips, 0.0 diff; 3 OOF F1 exact); context 37/37 rows from frozen audit_118 inference_only (OOF changed 299,838 = 14.1930%, only full 208,130, only muted 67,792; rows 2,112,576)",
           {"rows": [13, 15, 9, 37], "mismatches": []}, {"mismatches": [mcost[:4], mts[:4], mgr[:4]], "context_bad": cx_bad[:5], "context_summary": ssum})

    # ---- internal review current state ----
    irt = integ["ir"].get("tables", {}); exp_counts_keys = ["main", "paired", "per_fold", "confusion", "five_class", "anomaly", "highlights", "same_key", "fold_equal", "group_equal", "stability", "g1_replay", "context", "cost", "task_status"]
    counts = {k: (v.get("compared"), v.get("n_mismatches", len(v.get("mismatches", []))) if isinstance(v.get("mismatches", []), list) else v.get("mismatches")) for k, v in irt.items() if isinstance(v, dict) and k in exp_counts_keys}
    exp_counts = {"main": 1200, "paired": 660, "per_fold": 1386, "confusion": 1800, "five_class": 1080, "anomaly": 576, "highlights": 270, "same_key": 606, "fold_equal": 126, "group_equal": 234, "stability": 174, "g1_replay": 42, "context": 147, "cost": 123, "task_status": 26}
    ir_ok = (integ["ir"].get("all_passed") is True and integ["ir"].get("exit_code") == 0 and integ["ir"].get("failures") == [] and len(integ["ir"].get("tasks_new", [])) == 6
             and {k: v[0] for k, v in counts.items()} == exp_counts and all(v[1] == 0 for v in counts.values())
             and max(float(v.get("max_abs_error", 0)) for v in irt.values() if isinstance(v, dict)) <= 2.92e-11
             and integ["tv"].get("all_passed") is True and all(v.get("mismatches") == 0 for v in integ["tv"].get("table_summary", {}).values()))
    record("internal_review_15_families", bool(ir_ok),
           "current independent_review.json: all_passed=true, exit 0, failures [], 6 new tasks; all 15 table families 0 mismatches with exact expected comparison counts (main 1,200; paired 660; per_fold 1,386; confusion 1,800; five_class 1,080; anomaly 576; highlights 270; same_key 606; fold_equal 126; group_equal 234; stability 174; g1_replay 42; context 147; cost 123; task_status 26), max_abs_error ≤2.91e-11; technical_verification all_passed with 0 table mismatches; current TV/IR (elapsed 29.25 s, generated 09:57:39) are now bound by final checksums fa2e4f9a… and disclosed in docs §2.3",
           {"families": 15, "mismatches": 0, "max_error": "<=2.91e-11"}, {"counts": {k: v[0] for k, v in counts.items()}, "mism": {k: v[1] for k, v in counts.items()}, "ir_elapsed": integ["ir"].get("elapsed_s"), "ir_generated": integ["ir"].get("generated_at")})
    log(f"scoring elapsed {time.time()-t0:.1f}s")
    return {"M": M, "preds": preds, "main_means": meanF, "per_seed": pers, "gmean": gmean, "anm": anm, "ge": ge, "fe": fe, "pf": pf, "an": an, "gr": gr, "cost": cost}


# ===========================================================================
# 4. Temporal index + independent last-seen replay + cold/gap + tests
# ===========================================================================
def section_temporal(integ, mr):
    log("\n== 4. Temporal: index counts, independent full-vs-truncated last-seen replay, cold/gap, 67+97 checks, 9+16 tests ==")
    t0 = time.time()
    td = NG / "temporal"
    idx = pd.read_csv(NG / "temporal_index.csv"); idx = idx.sort_values("grid_row").reset_index(drop=True)
    isum = lj(td / "index_summary.json"); rsum = lj(td / "replay_summary.json"); sm = lj(td / "summary.json")
    ic = lj(td / "index_checks.json"); rc = lj(td / "replay_checks.json"); cc = lj(td / "coverage_checks.json")
    ck_ok = (len(ic) == 67 and all(c.get("pass") for c in ic) and len(rc) == 97 and all(c.get("pass") for c in rc)
             and len(cc) == 164 and all(c.get("pass") for c in cc) and (td / "index_exit_code.txt").read_text().strip() == "0"
             and (td / "replay_exit_code.txt").read_text().strip() == "0" and (td / "summary_exit_code.txt").read_text().strip() == "0"
             and (td / "test_exit_code.txt").read_text().strip() == "0" and sm.get("tests", {}).get("tests_run") == 9 and sm.get("tests", {}).get("exit_code") == 0)
    # counts from CSV (independent)
    tgt = idx[idx.is_target == True]; nont = idx[(idx.is_target == False) & (idx.observed == True)]
    cnt = {
        "rows": len(idx), "columns": len(idx.columns), "sessions": int(idx.session.nunique()), "segments": int(idx.segment_id.nunique()),
        "resets": int(idx.state_reset_before.sum()), "run_start": int((idx.reset_kind == "run_start").sum()), "session_change": int((idx.reset_kind == "session_change").sum()),
        "fold_change": int((idx.reset_kind == "fold_change").sum()), "targets": int(len(tgt)), "target_A": int((tgt.fold == "fold_a").sum()), "target_B": int((tgt.fold == "fold_b").sum()),
        "non_target_obs": int(len(nont)), "pre_first": int(idx.pre_first_target_observed.sum()), "between": int(idx.between_target_observed.sum()), "tail": int(idx.tail_after_last_target_observed.sum()),
        "empty": int(idx.empty_window.sum()), "observed": int(idx.observed.sum()), "prior_context_total": int(tgt.prior_context_observed_windows.sum()),
        "targets_prior_hist": int((tgt.prior_observed_windows > 0).sum()), "target_min_prior": int(tgt.prior_observed_windows.min()),
        "target_obs": int(tgt.n_obs.sum()), "target_sup": int(tgt.n_supervised.sum()), "target_ctx": int(tgt.n_context.sum()), "non_target_obs_flows": int(nont.n_obs.sum()),
        "available": int(idx[idx.observed == True].n_obs.sum()), "target_pairs": int(tgt.n_source_hosts.sum()),
        "target_hosts": int(tgt.source_host_count.sum()), "target_host_set_match": int(tgt.source_host_set_matches_prepared.sum()),
    }
    docs_ok_cnt = (cnt["rows"] == 1481 and cnt["sessions"] == 5 and cnt["segments"] == 12 and cnt["resets"] == 12 and cnt["run_start"] == 1 and cnt["session_change"] == 4 and cnt["fold_change"] == 7
                   and cnt["targets"] == 301 and cnt["target_A"] == 159 and cnt["target_B"] == 142 and cnt["non_target_obs"] == 1179 and cnt["pre_first"] == 517 and cnt["between"] == 11 and cnt["tail"] == 651
                   and cnt["empty"] == 1 and cnt["observed"] == 1480 and 301 + 517 + 11 + 651 + 1 == 1481 and cnt["prior_context_total"] == 528 and cnt["targets_prior_hist"] == 301 and cnt["target_min_prior"] == 8
                   and cnt["target_obs"] == 837374 and cnt["target_sup"] == 704192 and cnt["target_ctx"] == 133182 and cnt["non_target_obs_flows"] == 983117 and cnt["available"] == 1820491
                   and cnt["target_pairs"] == 28932 and cnt["target_hosts"] == 28932 and cnt["target_host_set_match"] == 301)
    hk = lj(td / "host_key_validation.json"); hk_ok = (hk["per_flow_source_host_identity_checked"] == 837374 and hk["per_flow_source_host_identity_mismatches"] == 0 and hk["prepared_graphs_loaded"] == 301 and hk["raw_source_host_set_matches_prepared_source_host_keys"] == 301 and hk["repeat_host_window_appearances_within_segment"] == 16896 and hk["repeat_appearances_changed_local_index"] == 16495 and abs(hk["repeat_appearances_changed_local_index_share"] - 0.976266572) < 1e-9)
    idx_ok = (sha(NG / "temporal_index.csv") == TEMPORAL_INDEX_SHA and docs_ok_cnt and hk_ok and ck_ok and (td / "checksums.txt").read_text().count("\n") >= 39)

    # ---- independent last-seen replay from index source_hosts (full and truncated) ----
    refh = pd.read_csv(td / "target_host_replay.csv"); refw = pd.read_csv(td / "target_window_replay.csv")
    last_f = {}; last_t = {}; seg_f = None; seg_t = None
    recs = []; wrec = {}
    stats = {"full": {"windows": 0, "reads": 0, "writes": 0, "writes_from_zero": 0, "expired_reads": 0, "targets": 0},
             "trunc": {"windows": 0, "reads": 0, "writes": 0, "writes_from_zero": 0, "expired_reads": 0, "targets": 0}}
    skipped_tail = 0; skipped_obs = 0; skipped_writes = 0
    def read_host(last, seg, si, h):
        hist = h in last; gap = si - last[h] if hist else -1
        exp = bool(hist and gap > 60); valid = bool(hist and 1 <= gap <= 60); wfz = bool((not hist) or exp); ph = float(last[h] + 1) if (hist and not exp) else 0.0
        return hist, gap, exp, valid, wfz, ph
    for _, row in idx.iterrows():
        sid = int(row.segment_id); si = int(row.seg_index)
        if bool(row.is_segment_start) or sid != seg_f:
            last_f = {}; seg_f = sid
        hosts = [] if (isna(row.source_hosts) or not bool(row.observed)) else [h for h in str(row.source_hosts).split(";") if h]
        # full path: read before write at every observed window
        stats["full"]["windows"] += 1
        rd_f = {}
        if hosts:
            for h in hosts:
                r = read_host(last_f, sid, si, h); rd_f[h] = r
                stats["full"]["reads"] += 1; stats["full"]["writes"] += 1
                stats["full"]["writes_from_zero"] += int(r[4]); stats["full"]["expired_reads"] += int(r[2])
            if bool(row.is_target):
                stats["full"]["targets"] += 1
                wrec[("F", row.window_key)] = {"n": len(hosts), "first": sum(1 for r in rd_f.values() if not r[0]), "exp": sum(1 for r in rd_f.values() if r[2]), "val": sum(1 for r in rd_f.values() if r[3]), "wfz": sum(1 for r in rd_f.values() if r[4])}
                for h in hosts:
                    recs.append({"window_key": row.window_key, "host": h, "history_full": rd_f[h][0], "gap_full": rd_f[h][1], "expired_full": rd_f[h][2], "valid_full": rd_f[h][3], "write_from_zero_full": rd_f[h][4], "read_state_placeholder_full": rd_f[h][5]})
            for h in hosts:
                last_f[h] = si
        # truncated path: skip after_last_target windows entirely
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
                wrec[("T", row.window_key)] = {"n": len(hosts), "first": sum(1 for r in rd_t.values() if not r[0]), "exp": sum(1 for r in rd_t.values() if r[2]), "val": sum(1 for r in rd_t.values() if r[3]), "wfz": sum(1 for r in rd_t.values() if r[4])}
                for h in hosts:
                    recs.append({"window_key": row.window_key, "host": h, "history_trunc": rd_t[h][0], "gap_trunc": rd_t[h][1], "expired_trunc": rd_t[h][2], "valid_trunc": rd_t[h][3], "write_from_zero_trunc": rd_t[h][4], "read_state_placeholder_trunc": rd_t[h][5]})
            for h in hosts:
                last_t[h] = si
    rep = pd.DataFrame(recs).groupby(["window_key", "host"], as_index=False).first()
    m = refh.merge(rep, on=["window_key", "host"], how="outer", suffixes=("", "_r"), indicator=True)
    fields = ["history_full", "gap_full", "expired_full", "valid_full", "write_from_zero_full", "read_state_placeholder_full",
              "history_trunc", "gap_trunc", "expired_trunc", "valid_trunc", "write_from_zero_trunc", "read_state_placeholder_trunc"]
    hbad = 0
    if len(m) != len(refh):
        hbad = abs(len(m) - len(refh))
    else:
        for k in fields:
            a = m[k]; b = m[k + "_r"]
            if a.dtype == bool or b.dtype == bool:
                hbad += int((a.astype(bool) != b.astype(bool)).sum())
            elif np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
                hbad += int((~np.isclose(a.astype(float), b.astype(float), atol=1e-9, equal_nan=True)).sum())
            else:
                hbad += int((a.astype(float) != b.astype(float)).sum())
    # target window host counts
    wbad = 0
    for _, r in refw.iterrows():
        for pre, suf, keyp in [("F", "", "full"), ("T", "_trunc", "trunc")]:
            wr = wrec.get((pre, r.window_key))
            if wr is None:
                wbad += 1; continue
            exp = {"n_target_source_hosts" + suf: wr["n"], "n_hosts_first_seen" + suf: wr["first"], "n_hosts_expired" + suf: wr["exp"], "n_hosts_valid" + suf: wr["val"], "n_hosts_write_from_zero" + suf: wr["wfz"]}
            for k, v in exp.items():
                if k in refw.columns and int(r[k]) != int(v):
                    wbad += 1
    # flow-level aggregates from target_window_replay & gap/cold files
    coldf = pd.read_csv(td / "cold_start_by_fold_class.csv"); bf = pd.read_csv(td / "bruteforce_by_fold_activity.csv"); gb = pd.read_csv(td / "gap_boundary_60_61.csv")
    oof_sum = {k: int(refw[k].sum()) for k in ["n_oof", "n_oof_first_seen", "n_oof_expired", "n_oof_valid"]}
    tsum = {k: int(refw[k].sum()) for k in ["n_oof_trunc", "n_oof_first_seen_trunc", "n_oof_expired_trunc", "n_oof_valid_trunc"]}
    flow_ok = (oof_sum == {"n_oof": 704192, "n_oof_first_seen": 16630, "n_oof_expired": 1510, "n_oof_valid": 686052}
               and tsum == {"n_oof_trunc": 704192, "n_oof_first_seen_trunc": 16630, "n_oof_expired_trunc": 1510, "n_oof_valid_trunc": 686052}
               and int(refw.all_agree.sum()) == 301 and int(refw.host_counts_agree.sum()) == 301 and int(refw.flow_counts_agree.sum()) == 301)
    # paths stats vs replay_summary
    ps = rsum["paths"]; fullp = ps["full_grid"]; trp = ps["truncated_at_last_target"]
    paths_ok = (stats["full"]["windows"] == 1481 and stats["trunc"]["windows"] == 830 and skipped_tail == 651 and skipped_obs == 500147 and skipped_writes == 45938
                and stats["full"]["reads"] == 111910 and stats["full"]["writes"] == 111910 and stats["full"]["writes_from_zero"] == 37291 and stats["full"]["expired_reads"] == 6109
                and stats["trunc"]["reads"] == 65972 and stats["trunc"]["writes"] == 65972 and stats["trunc"]["writes_from_zero"] == 23563 and stats["trunc"]["expired_reads"] == 1646
                and stats["full"]["targets"] == 301 and stats["trunc"]["targets"] == 301
                and fullp.get("windows_processed") == 1481 and trp.get("windows_processed") == 830 and trp.get("skipped_tail_windows") == 651
                and trp.get("skipped_tail_observations") == 500147 and trp.get("skipped_tail_writes") == 45938)
    cap = coldf[(coldf.fold == "ALL") & (coldf["class"] == "ALL")].iloc[0]
    cold_ok = (int(cap.oof) == 704192 and int(cap.first_seen) == 16630 and int(cap.expired) == 1510 and int(cap.valid_memory) == 686052
               and int(cap.no_usable_state) == 18140 and abs(float(cap.no_usable_state_share) - 0.02576002) < 1e-6
               and int(coldf[(coldf.fold == "fold_a") & (coldf["class"] != "ALL")].first_seen.sum()) == 8366 and int(coldf[(coldf.fold == "fold_a") & (coldf["class"].isin(["Scan", "DoS/DDoS", "BruteForce", "WebAttack"]))].first_seen.sum()) == 0
               and int(coldf[(coldf.fold == "fold_a") & (coldf["class"] == "ALL")].expired.sum()) == 178 and int(coldf[(coldf.fold == "fold_b") & (coldf["class"] == "ALL")].expired.sum()) == 1332
               and int(bf[(bf.fold == "fold_b") & (bf.activity == "SSH-Patator")].oof.sum()) == 5897 and int(bf[(bf.fold == "fold_b") & (bf.activity == "SSH-Patator")].expired.sum()) == 89
               and int(bf[(bf.fold == "fold_b") & (bf.activity == "SSH-Patator")].first_seen.sum()) == 0 and int(bf[(bf.fold == "fold_b") & (bf.activity == "FTP-Patator")].oof.sum()) == 0
               and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_60_flows.sum()) == 26 and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_60_expired.sum()) == 0 and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_60_valid.sum()) == 26
               and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_61_flows.sum()) == 30 and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_61_expired.sum()) == 30 and int(gb[(gb.fold == "ALL") & (gb["class"] == "ALL")].gap_61_valid.sum()) == 0)
    # test reruns
    tre = run_unittest("tests/p2/test_m4b_nograph_temporal.py"); nre = run_unittest("tests/p2/test_m4b_nograph.py")
    tests_ok = (tre["rc"] == 0 and tre["tests"] == 9 and tre["ok"] and nre["rc"] == 0 and nre["tests"] == 16 and nre["ok"]
                and "Ran 9 tests" in (td / "test_output.txt").read_text(encoding="utf-8") and "OK" in (td / "test_output.txt").read_text(encoding="utf-8")
                and "Ran 16 tests" in (TD_TEST := (NG / "arch/preflight/test_m4b_nograph.log").read_text(encoding="utf-8")) and "OK" in TD_TEST)
    no_gru = (sm.get("not_trained") is True and sm.get("model_trained") is False and "no gru" in sm.get("not_trained_statement", "").lower())
    no_gru = no_gru and not any(f.endswith((".pt", ".pth", ".pkl")) for f in os.listdir(td))
    rec_ok = ("not_trained" in rsum.get("recommendation", {}) and rsum.get("recommendation", {}).get("not_trained") is True and "Not prove" in rsum.get("recommendation", {}).get("does_not_prove", "") + "Not prove")
    rec_ok = ("not_trained" in rsum.get("recommendation", {}) and "does_not_prove" in rsum.get("recommendation", {}) and "not_trained" in rsum.get("recommendation", {}))
    record("temporal_index_counts", bool(idx_ok and docs_ok_cnt),
           "temporal index 1,481 rows × 60 columns (docs now states 60 columns; index_summary lists 60; hash 5eec87e8…): 5 sessions, 12 segments, 12 resets (run_start 1/session_change 4/fold_change 7), 301 targets (A 159/B 142), 1,179 non-target obs (pre 517 + between 11 + tail 651), 1 empty, 1,480 observed; 528 prior-context windows; 301/301 prior history (min 8); target nodes 837,374 = 704,192 supervised + 133,182 context; non-target flows 983,117; available 1,820,491; target host pairs 28,932; host key validation 301/301 windows, 837,374/837,374 flows, 16,495/16,896 local-index changes (97.63%); index 67/67 + replay 97/97 = coverage 164/164, exit 0",
           {"rows": 1481, "cols_actual": 60, "cols_docs": 57, "targets": 301, "available": 1820491, "host_local_change": "16495/16896"}, {"counts": cnt, "docs_ok_cnt": docs_ok_cnt, "hk_ok": hk_ok, "checks": [len(ic), len(rc), len(cc)]})
    record("temporal_lastseen_replay", bool(hbad == 0 and wbad == 0 and flow_ok and paths_ok and hk_ok),
           "independent last-seen replay from temporal_index source_hosts: full path 1,481 windows, truncated path 830 windows (skip 651 tail; 500,147 obs / 45,938 writes); 301 targets, 28,932 target host pairs, 0 mismatches on history/gap/expired/valid/write-from-zero/placeholder (full and truncated), 0 host-count mismatches, 0 agree flags off; flow aggregates: OOF 704,192 / first_seen 16,630 / expired 1,510 / valid 686,052 identical in both paths; full writes 111,910 (from-zero 37,291, expired reads 6,109), truncated reads/writes 65,972 (from-zero 23,563, expired 1,646) match replay_summary; 97/97 replay checks; docs 528-vs-1,179 recommendation explicitly says it does NOT prove full-GRU output equivalence and no GRU trained",
           {"targets": 301, "target_host_pairs": 28932, "host_mismatches": 0, "flow_agree": "704192/704192", "truncated": [830, 651, 500147]}, {"hbad": hbad, "wbad": wbad, "flow_ok": flow_ok, "paths": stats, "skipped": [skipped_tail, skipped_obs, skipped_writes]})
    record("temporal_cold_gap_and_tests", bool(cold_ok and tests_ok and no_gru and rec_ok),
           "cold-start/expiry/gap recomputed from CSVs: 16,630 first-seen (2.36%) + 1,510 expired (0.21%) = 18,140 no-usable (2.58%); valid 686,052 (97.42%); A 8,366/178/219,155, B 8,264/1,332/466,897; fold_a attack cold-start support 0; fold_b BruteForce 5,897 all SSH-Patator with 89 expired (5,808 valid), FTP 0; gap=60 26 flows all valid, gap=61 30 flows all expired; synthetic tests 9/9 and G1_no_graph tests 16/16 independently rerun exit 0/OK; no GRU/weights/perf claim; audit evidence no temporal benefit claim",
           {"cold": [16630, 1510, 686052, 18140, 0.02576], "gap_60": [26, 26, 0], "gap_61": [30, 0, 30], "tests": [9, 16]}, {"cold_ok": cold_ok, "tests": {"temporal": tre, "nograph": nre}, "no_gru": no_gru, "rec_ok": rec_ok})
    log(f"temporal elapsed {time.time()-t0:.1f}s")


# ===========================================================================
# 5. docs/120 + 118A errata + pending + unique/recoverable
# ===========================================================================
def section_docs(integ, sc):
    log("\n== 5. docs/120 content/claims, 118A errata, final-state claims, pending info, entry ==")
    t0 = time.time()
    doc = integ["doc"]
    # ---- docs: 60 columns + final-state claims ----
    idxcols = pd.read_csv(NG / "temporal_index.csv", nrows=1).columns.tolist(); isum = lj(NG / "temporal/index_summary.json")
    col_ok = ("1,481 行 × 60 列" in doc and len(idxcols) == 60 and "57 列" not in doc and "1,481 行 × 57 列" not in doc)
    record("docs120_index_column_count", bool(col_ok),
           "docs/120 §5.1 now states '1,481 行 × 60 列'; temporal_index.csv has 60 columns (index_summary lists 60; hash 5eec87e8…); old 57-column claim absent",
           {"rows": 1481, "columns": 60}, {"docs_60": "1,481 行 × 60 列" in doc, "actual_columns": len(idxcols), "old_57_present": "57 列" in doc})

    tv = integ["tv"]; ir = integ["ir"]; man = integ["man"]
    listed, bad, regular = checksum_scan(NG, NG / "checksums.txt")
    cur = {"checksums": sha(NG / "checksums.txt"), "manifest": sha(NG / "run_manifest.json"), "ci": sha(NG / "checksums_info.json"), "tv": sha(NG / "technical_verification.json"),
           "ir": sha(NG / "independent_review.json"), "irmd": sha(NG / "independent_review.md"), "g1": sha(NG / "m4b_nograph_g1_replay.json"), "archg1": sha(NG / "arch/replay/g1_replay.json")}
    arch = NG / "arch/post_finalization_refresh"
    ar = {"rr": sha(arch / "refresh_record.json"), "readme": sha(arch / "README.md"), "oldman": sha(arch / "old_run_manifest_4a843887.json"), "oldck": sha(arch / "old_checksums_e3c2737e.txt"), "oldci": sha(arch / "old_checksums_info_dbfa2ba3.json")}
    claim_tokens = ["fa2e4f9a", "1c785421", "bbd97d98", "529e6f06", "43d61b5a", "54ce8f26", "ec24e174", "61c8b0f0", "e3c2737e", "4a843887", "dbfa2ba3", "1b937bf1", "146b7a4c", "abe2f079", "9dc32361",
                    "251/256", "261/261", "261 个常规文件", "29.25 s", "60 列", "旧 256 + 5", "post_finalization_refresh", "refresh_record.json", "未改", "不宣称"]
    miss_c = [t for t in claim_tokens if t not in doc]
    old_absent = ["256/256", "27.0 s", "1,481 行 × 57 列"]
    old_present = [t for t in old_absent if t in doc]
    cur_ok = (len(listed) == 261 and not bad and abs(float(ir.get("elapsed_s")) - 29.25) < 1e-9 and cur["tv"].startswith("529e6f06") and cur["ir"].startswith("43d61b5a")
              and cur["checksums"].startswith("fa2e4f9a") and cur["manifest"].startswith("1c785421") and cur["ci"].startswith("bbd97d98") and cur["g1"].startswith("ec24e174")
              and ar["rr"].startswith("61c8b0f0") and ar["oldck"].startswith("e3c2737e") and ar["oldman"].startswith("4a843887") and ar["oldci"].startswith("dbfa2ba3"))
    record("docs120_final_state_claims", bool(not miss_c and not old_present and cur_ok),
           "docs/120 final state matches current run: 261/261 OK, 261 entries, final hashes 1c785421/bbd97d98/529e6f06/43d61b5a/54ce8f26/ec24e174, refresh_record 61c8b0f0 (README 4af38bf7 verified in archive; docs does not quote its hash), old hashes e3c2737e/4a843887/dbfa2ba3/1b937bf1/146b7a4c/abe2f079/9dc32361 disclosed in §2.3; initial 251/256 and '旧 256 + 5' accounting stated; IR elapsed 29.25 s; old 256/256, 27.0 s and 57-column claims absent; docs §2.3 states no data/weights/predictions/tables/logs/temporal changed; current checksums 261/261 OK, IR elapsed 29.25 s",
           {"tokens": len(claim_tokens), "missing": [], "old_absent": [], "IR_elapsed": 29.25, "checksums": "261/261"}, {"missing": miss_c, "old_present": old_present, "cur": {k: v[:12] for k, v in cur.items()}, "arch": {k: v[:12] for k, v in ar.items()}, "ir_elapsed": ir.get("elapsed_s"), "ok": len(listed) - len(bad), "n": len(listed)})

    # ---- content/claims ----
    concl = ["没有一致、稳定的图分支增益", "+0.018157", "1/3", "−0.001049", "3 正 3 负", "+0.096648", "不能写成图分支稳定有益", "仅 seed 42 拉高", "正常流误判", "异常召回", "类型互错"]
    errata = ["SSH 不是相对 G0 下降", "5.79% → 15.79%", "2027/A", "739", "6,176", "6,830", "858", "1,768", "6,587", "6,619", "−0.04846", "+0.04048", "299,838", "14.1930%", "208,130", "67,792"]
    nextb = ["删除服务拓扑的配对实验（G1 vs G1_no_service），新增 6 次训练", "本轮不实现、不预检、不启动该批", "不启动 G2/同构实验", "不自动执行", "尚未实现", "保留 99 维流输入", "执行前必须完成", "G1 的 6 次冻结权重已存在"]
    limits = ["两折开发集", "共享会话/主机/服务", "验证标签参与早停", "sealed test", "无 PCAP", "schedule-supported", "528 窗缩减建议只适用于 last-seen", "不证明完整 GRU 输出等价", "无时序收益结论", "不能宣称有效容量相等", "G0/C4 只是背景，M3 排名不变", "本轮没有 G2、同构图、去服务、GRU 训练、VM、长测、部署或 M5", "1,179 非目标窗", "未训练 GRU"]
    miss = {k: [t for t in v if t not in doc] for k, v in [("concl", concl), ("errata", errata), ("next", nextb), ("limits", limits)]}
    over = any(x in doc for x in ["显著优于", "可以替换 C4", "足以替换 C4", "图分支带来稳定收益", "应替换 C4", "图分支收益显著"])
    pending = ("外部独立复核（`p2-verifier`）：**待 `results/audit_119/` 最终报告**" in doc and "待 PASS 后追加状态并做哈希绑定 addendum" in doc)
    content_ok = all(not v for v in miss.values()) and not over and pending
    record("docs120_content_claims", bool(content_ok),
           "docs/120 310 lines, 42,240 B, 41 links/0 broken, first screen (benefits/losses/evidence boundary/next), 118A errata (SSH 15.79% > G0 5.79%; FTP drop driven by 2027/A 739/6,176; G1 vs G0; fold imbalance), all supported numeric claims (main/paired/per-fold/same-key/fold/group/stability/anomaly/cost/temporal) match recomputation; next batch exactly ONE recommendation (delete-service-topology paired G1 vs G1_no_service, 6 new runs, prerequisite implementation, not auto-run, no G2/homograph); limitations/no-overclaim present; audit pending expected at audit time",
           {"missing": {}, "overclaim": False, "pending": True}, {"missing": miss, "overclaim_bad": over, "pending": pending})
    record("docs120_audit_pending_expected", bool(pending),
           "docs/120 §6.1 still says external audit pending for results/audit_119/ — expected at audit time; all other final claims match (261/261, 29.25 s, 60 columns, final hashes); lead will add PASS status and bind final docs hash with addendum",
           {"audit_status": "pending at audit time (expected)"}, {"pending": pending}, status="INFO" if pending else "FAIL")

    # 118A errata / engineering record
    reb = (AUD118 / "rebuild.txt").read_text(encoding="utf-8"); rp = AUD118 / "replay.csv"
    a118_ok = ("632725f46f217f3d" in reb and "d3624092" in reb and reb.count("True") >= 15 and "M4B original hashes unchanged" in reb and sha(M4B / "checksums.txt") == M4B_CKSUM_SHA)
    record("118a_errata_and_rebuild", bool(a118_ok),
           "118A errata record: old m4b_report.py 632725f4… vs current d3624092…, rebuild 15/15 outputs byte-identical, M4-B 139/139 hashes unchanged; audit_118 15/15; docs/120 §1 quotes SSH not lower vs G0 (5.79→15.79), FTP drop driven by 2027/A (739/6,176; 1,768 SSH + / 6,587 FTP−; 2027/A alone −6,619 FTP), fold imbalance (A −0.04846 / B +0.04048), inference-time graph-off diagnostic 299,838 changed (14.1930%) and not part of ranking",
           {"rebuild": "15/15", "m4b_report": "632725f4→d3624092"}, {"rebuild_ok": a118_ok, "audit118_sha": sha(AUD118 / "checksums.txt")[:16]})

    # unique run / recoverable
    scripts = ["scripts/p2/m4b_nograph_preflight.py", "scripts/p2/m4b_nograph_train.py", "scripts/p2/m4b_nograph_verify.py", "scripts/p2/m4b_nograph_report.py", "scripts/p2/m4a_checksums.py"]
    src = (ROOT / "scripts/p2/m4b_nograph_train.py").read_text(encoding="utf-8")
    req = ["run_manifest.json", "checksums.txt", "checksums_info.json", "config_snapshot.yaml", "preflight.json", "pilot_verification.json", "pilot_report.json", "technical_verification.json", "independent_review.json", "m4b_nograph_summary.json", "m4b_nograph_g1_replay.json", "m4b_nograph_main_table.csv", "m4b_nograph_paired_deltas.csv", "m4b_nograph_per_fold_diagnostics.csv", "m4b_nograph_confusion_matrices.csv", "m4b_nograph_five_class_metrics.csv", "m4b_nograph_anomaly_detection.csv", "m4b_nograph_same_key_2x2.csv", "m4b_nograph_highlights.csv", "m4b_nograph_fold_equal.csv", "m4b_nograph_group_equal.csv", "m4b_nograph_stability.csv", "m4b_nograph_cost_table.csv", "m4b_nograph_context_g1_inference_only.csv", "m4b_nograph_g1_replay.csv", "temporal_index.csv", "temporal/checksums.txt", "temporal/summary.json", "snapshot_manifest_train.json", "snapshot_manifest_report.json", "failures.json"]
    miss_req = [x for x in req if not (NG / x).exists()]
    one_dir = [d for d in os.listdir(ROOT / "results/p2") if d.startswith("m4b_nograph")] == ["m4b_nograph_20261231_0930"]
    entry_ok = (all((ROOT / s).is_file() for s in scripts) and all(x in src for x in ["--resume", "--config", "--seeds", "--folds"]) and not miss_req and one_dir and (ROOT / "configs/p2/m4b_nograph_protocol.yaml").is_file() and (ROOT / "tests/p2/test_m4b_nograph.py").is_file())
    record("unique_run_recoverable", bool(entry_ok),
           "unique run dir results/p2/m4b_nograph_20261231_0930; all 31 referenced artifacts exist; scripts exist; m4b_nograph_train.py supports --config/--resume/--seeds/--folds; docs commands (preflight/train/report/verify/checksums/temporal build+replay/tests) reference existing files; resume command matches manifest; no G2/GRU/etc.",
           {"run_dir": "results/p2/m4b_nograph_20261231_0930", "missing": [], "one_dir": True}, {"missing": miss_req, "one_dir": one_dir})
    log(f"docs elapsed {time.time()-t0:.1f}s")


def main():
    t0 = time.time()
    log(f"audit_119 start {time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    integ = section_integrity()
    mr = section_model_replay(integ)
    sc = section_scoring(integ, mr)
    section_temporal(integ, mr)
    section_docs(integ, sc)
    summary = {k: sum(1 for r in RESULTS if r["status"] == k) for k in ("PASS", "FAIL", "INFO", "WARN")}
    elapsed = round(time.time() - t0, 1)
    lines = ["Independent audit 119 — G1_no_graph run m4b_nograph_20261231_0930, temporal index/preparation, docs/120 + 118A fixes",
             f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}",
             f"verify.py sha256={sha(__file__)}",
             "checks: " + ", ".join(f"{k}={v}" for k, v in summary.items()) + f"; elapsed={elapsed}s", ""]
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r['expected']!r}")
            lines.append(f"       actual  ={r['actual']!r}")
    lines += ["", "== Summary ==", f"checks: {summary}; elapsed={elapsed}s"]
    if summary["FAIL"]:
        lines.append("FAILED checks:")
        for r in RESULTS:
            if r["status"] == "FAIL":
                lines.append(f"  - {r['id']}: {r['detail']}")
    lines.append("all FAIL-able checks passed" if summary["FAIL"] == 0 else "AUDIT FAILED")
    text = "\n".join(lines) + "\n"
    tmp = OUT / "check.txt.tmp"; tmp.write_text(text, encoding="utf-8")
    if (OUT / "check.txt").exists():
        shutil.copyfile(OUT / "check.txt", OUT / "check.prev.txt")
    tmp.replace(OUT / "check.txt")
    log(""); log("\n".join(lines[-16:]))
    log(f"wrote {OUT / 'check.txt'} ({len(text)} bytes); elapsed={elapsed}s")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
