#!/usr/bin/env python3
"""Final-state addendum REV 2 for audit_115 (114C M4 preflight).

Rev 2: after the rev 1 final-state addendum (38/0/0, 20.8 s), lead made one last
editorial fix: docs/115 actual-timing wording changed from conservative "~40 min"
to "16:00 start, 16:25-16:30, about 25-30 min"; the preflight manifest reached
final status complete_independent_audit_pass and records the rev 1 addendum PASS
and hashes. Clock files, scoring, counts and the run dir are unchanged.
Original 5 PASS artifacts and all rev 1 addendum files are preserved byte-identical;
this script re-runs frozen verify.py read-only with updated docs/manifest hash
constants, replaces the three changed audit-state records and adds rev 2 checks.
Writes only post_audit_*_rev2.* files in results/audit_115/.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import re
import shutil
import sys
import time

AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
PRE = ROOT / "results/p2/m4_preflight_20261230_1608"
RUN = ROOT / "results/p2/m3_20261230_1400"
DOCS115 = ROOT / "docs/115-M4开跑核验.md"

NEW_DOCS = "5bdea8f0bd9307921a03cec39878c95b6174058c56b0d93fb234afcc88e47b0d"
NEW_MANIFEST = "eb7bd926d8ed4079eb953556896e6ed9a874c2db91004a2ca7f58b2483763c84"
REV1_DOCS = "6f472ee1275e9c7662cc6221ff016c2a9e3966a0a5b0244287b7c3e2a725c5a5"
PASS_DOCS = "c087de35d072f77d48928ce77bcbe6c6e08bc4504d71643cad000cf2fa655ee8"
REV1_MANIFEST = "bf73b0c10a8caab6d4a0c1653b29ebc5640fe53e6fa44e966bc8f365c192c11c"
PASS_MANIFEST = "c3fef29e1800faa6c01bb6878ec9b1f842dd2dfc6135190fe49b32d3d7457d19"
NEW_CLOCK_MD = "2ffe4f2b25e8bfa31750abc84f90c00b7356f7682583986953d860427b6c45b8"
NEW_CLOCK_JSON = "8455062dbe07ab426814696f8e1cba2c663584898b827110c847c93c187696ab"
NEW_VERIFY_CLOCK = "10a60224b8dd8301f918560df0d2227c19989327a1b679cf0ae7eb74f7e79dc8"
RUN_COMMANDS_SHA = "62e4e025460cab794d8814cb367f6780b0b621a96749a2c97c9a766d5530aafd"
M3_CKSUM_SHA = "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51"
M3_TRAIN_SHA = "52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5"
ORIGINAL_PASS = {
    "verify.py": "33788d06b16a163b9328b966d23d79b540b5b771c9073bdcd3afe4a15df1f143",
    "check.txt": "3c38b3f850ed5b4f92fd51085976f2debfd2cd21367be97e1185a14cfda57b7f",
    "report.md": "3e265b7d85b1cc769e68dfc0c60826449ee0708169326837e6cccdcdf4a66fd6",
    "manifest.json": "fa73f093323aa7bafd70a0cf6eafbe37b6e4d3d0eab7523eb53fb07651a05c62",
    "checksums.txt": "c98fd3199b30a0110adfd79ad3404246168036736d5bea64f1e81723bbe07ea2",
}
REV1_ADDENDUM = {
    "post_audit_addendum.md": "49ae84e9a7d6646b70e72da58d7347c426e32f17a9d2bd5cda1a70c51b761fa9",
    "post_audit_verification.json": "92bd4a7eaad3eb4a23c05aeb19b671181c7f5af159e4a059dca09554d75551ce",
    "post_audit_addendum.py": "4c026847ea46e7e056682cead7e6e6e108b981d0bf651105cbaa2b0ac0ee851d",
    "post_audit_targeted.log": "d0589f9342a5e0091bece6c10e3428e3951e001a8300b4ff555461011a5fe5d9",
    "post_audit_checksums.txt": "47159fd7a2080317d103f3e35f1935d8f90f6aa75d6c8dbdad4e1811b2e1bc31",
}
DROP_IDS = {"schedule_narrative_note", "preflight_manifest", "docs115_claims_boundary"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def main():
    t0 = time.time()
    tmp = AUD / ".addendum_tmp_rev2"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    spec = importlib.util.spec_from_file_location("audit115_frozen_verify", AUD / "verify.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    v.DOCS115_SHA = NEW_DOCS
    v.PRE_MANIFEST_SHA = NEW_MANIFEST
    v.OUT = tmp
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            freeze = v.section_frozen()
            clock = v.section_clock()
            inp = v.section_input(clock)
            scoring = v.section_scoring(clock, inp)
            docs = v.section_docs()
    except Exception as e:
        print("ERROR in frozen sections:", repr(e))
        raise
    raw_results = list(v.RESULTS)
    kept = [r for r in raw_results if r["id"] not in DROP_IDS]
    dropped = [r for r in raw_results if r["id"] in DROP_IDS]
    final = []

    def rec(cid, ok, detail, expected=None, actual=None, status=None):
        st = status or ("PASS" if ok else "FAIL")
        final.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})

    # 1) clock WARN resolved
    md = (PRE / "clock/clock_evidence.md").read_text(encoding="utf-8")
    js = load_json(PRE / "clock/clock_evidence.json")
    vc = (PRE / "clock/verify_clock.py").read_text(encoding="utf-8")
    sched = {r["label"]: r for r in js["official_schedule_crosscheck"]["checks"]}
    hk, ge = sched.get("DoS Hulk", {}), sched.get("DoS GoldenEye", {})
    md_hulk = "| Wed DoS Hulk | 231,073 | 10:43–11:07 | 10:43–11:07 | 10:43–11:00 | 0 / +7 | 小时带一致，边界分钟差 |" in md
    md_ge = "| Wed DoS GoldenEye | 10,293 | 11:10–11:19 | 11:10–11:19 | 11:10–11:23 | 0 / −4 | 小时带一致，边界分钟差 |" in md
    vc_ok = ('("Wed", "DoS Hulk", "10:43", "11:00")' in vc and '("Wed", "DoS GoldenEye", "11:10", "11:23")' in vc)
    ce_ok = (hk.get("schedule") == ["10:43", "11:00"] and hk.get("corrected_minus_schedule_minutes") == [0, 7]
             and ge.get("schedule") == ["11:10", "11:23"] and ge.get("corrected_minus_schedule_minutes") == [0, -4]
             and "hour-band" in str(hk.get("support_level", "")) and "hour-band" in str(ge.get("support_level", "")))
    src_note = ("Hulk 10:43–11:00、GoldenEye 11:10–11:23" in md and "lead" in md)
    counts_ck = (js["streak_gt60"]["rows_with_any_streak_gt_60"] == 71303
                 and js["streak_gt60"]["by_session"]["Tue"] == 48895 and js["streak_gt60"]["by_session"]["Wed"] == 22408
                 and any(r["session"] == "TOTAL" and r["extra_shifted_windows"] == 636 and r["target_graph_windows"] == 6
                         and r["context_only_windows"] == 630 and r["oof_rows_in_extra"] == 469
                         for r in js["shifted_636"]["by_session_fold_target_context"]))
    clock_ids = {"clock_shift_636", "extra_target_windows_6", "label_periods_schedule", "pcap_inventory", "streak_gt60"}
    clock_pass = all(r["status"] == "PASS" for r in kept if r["id"] in clock_ids)
    rec("clock_warn_resolved_unchanged",
        sha(PRE / "clock/clock_evidence.md") == NEW_CLOCK_MD and sha(PRE / "clock/clock_evidence.json") == NEW_CLOCK_JSON
        and sha(PRE / "clock/verify_clock.py") == NEW_VERIFY_CLOCK and md_hulk and md_ge and vc_ok and ce_ok and src_note and counts_ck and clock_pass,
        "clock WARN remains resolved and unchanged: clock_evidence.md SHA 2ffe4f2b…, clock_evidence.json 8455062d…, verify_clock.py 10a60224…; official schedule Hulk 10:43–11:00 / GoldenEye 11:10–11:23 with deviations +0/+7 and 0/−4 and verdict 小时带一致，边界分钟差; UNB source note says lead read the page; counts unchanged (735/636/6/469/304,508/71,303; Tue 48,895 / Wed 22,408) and raw recomputation still passes",
        {"clock_md": NEW_CLOCK_MD, "clock_json": NEW_CLOCK_JSON, "verify_clock": NEW_VERIFY_CLOCK},
        {"md_hulk": md_hulk, "md_ge": md_ge, "verify_clock_schedule": vc_ok, "json_schedule": ce_ok, "counts": counts_ck, "raw_clock_pass": clock_pass})

    # 2) preflight manifest rev 2 final
    pm = load_json(PRE / "manifest.json")
    arts = pm.get("artifact_files", [])
    abad = []
    for e in arts:
        p = ROOT / e["path"]
        if not p.exists() or sha(p) != e["sha256"] or p.stat().st_size != int(e["bytes"]):
            abad.append(e["path"])
    ia = pm.get("independent_audit", {})
    cs = pm.get("clock_summary", {})
    at = pm.get("actual_timing", {})
    orig_h = ia.get("original_artifacts_hashes", {})
    add_h = ia.get("addendum_artifacts_hashes", {})
    manifest_ok = (sha(PRE / "manifest.json") == NEW_MANIFEST and pm.get("status") == "complete_independent_audit_pass"
                   and pm.get("docs_115_sha256") == NEW_DOCS and int(pm.get("docs_115_bytes", -1)) == DOCS115.stat().st_size
                   and sha(PRE / "RUN_COMMANDS.md") == RUN_COMMANDS_SHA and pm.get("training_runs") == 0 and pm.get("m4a_runs") == 0 and pm.get("m4b_runs") == 0
                   and ia.get("dir") == "results/audit_115" and ia.get("verifier") == "p2-verifier"
                   and "PASS: 34 PASS / 0 FAIL / 0 INFO / 1 WARN" in str(ia.get("original_status", "")) and "20.0 s" in str(ia.get("original_status", ""))
                   and "PASS: 38 PASS / 0 FAIL / 0 WARN" in str(ia.get("final_state_addendum", "")) and "20.8 s" in str(ia.get("final_state_addendum", ""))
                   and "WARN fixed" in str(ia.get("final_state_addendum", "")) and "Hulk" in str(ia.get("final_state_addendum", ""))
                   and all(orig_h.get(k) == val for k, val in ORIGINAL_PASS.items())
                   and all(add_h.get(k) == val for k, val in REV1_ADDENDUM.items())
                   and "rev 2" in str(ia.get("note", ""))
                   and cs.get("timestamps") == 1821190 and cs.get("minutes") == 1481 and cs.get("shifted_windows") == 735
                   and cs.get("old_mapped_shifted") == 99 and cs.get("extra_shifted") == 636 and cs.get("old99_oof_rows") == 304508
                   and cs.get("extra_oof_rows") == 469 and cs.get("streak_gt60_rows") == 71303 and cs.get("cicids_pcap") == 0
                   and "10:43-11:00" in str(cs.get("official_schedule_correction", "")) and "+7" in str(cs.get("official_schedule_correction", ""))
                   and "11:10-11:23" in str(cs.get("official_schedule_correction", "")) and "-4" in str(cs.get("official_schedule_correction", ""))
                   and at.get("started") == "2026-12-30T16:00:00+08:00" and at.get("checkpoint") == "2026-12-30T16:25:00+08:00"
                   and at.get("approx_completion") == "2026-12-30T16:30:00+08:00" and int(at.get("approx_minutes", -1)) == 30
                   and abs(float(at.get("quickcheck_reference_s", 0)) - 26.26) < 0.01 and abs(float(at.get("existing_rerun_s", 0)) - 27.22) < 0.01
                   and abs(float(at.get("input_and_negative_s", 0)) - 52.03) < 0.01 and abs(float(at.get("clock_verify_s", 0)) - 4.5) < 0.1
                   and abs(float(at.get("scoring_wall_s", 0)) - 621.9) < 0.1 and abs(float(at.get("audit_115_s", 0)) - 20.0) < 0.01
                   and len(arts) == 36 and not abad
                   and not any("audit_115" in e["path"] or "post_audit" in e["path"] for e in arts)
                   and any("audit_115" in str(n) for n in pm.get("notes", [])))
    rec("preflight_manifest_final_rev2", manifest_ok,
        "preflight manifest SHA eb7bd926…: final status complete_independent_audit_pass; docs_115 5bdea8f0…/22,611 B; RUN_COMMANDS unchanged 62e4e025…; training 0; independent_audit records original PASS 34/0/0/1 20.0 s, final-state addendum PASS 38/0/0 20.8 s + clock WARN fix, original 5 and rev1 addendum hashes, rev 2 note; clock_summary counts unchanged (1,821,190/1,481/735/99/636/304,508/469/71,303/PCAP 0) + correction; actual_timing checkpoint 16:25 / completion 16:30 / ~30 min + 26.26/27.22/52.03/4.5/621.9/20.0; 36/36 artifact SHA-256+bytes match; no audit_115 artifacts pinned inside preflight manifest",
        {"manifest": NEW_MANIFEST, "status": "complete_independent_audit_pass", "artifacts": 36},
        {"status": pm.get("status"), "artifact_mismatches": abad[:5], "n_artifacts": len(arts), "orig_hashes_ok": all(orig_h.get(k) == v for k, v in ORIGINAL_PASS.items()), "rev1_hashes_ok": all(add_h.get(k) == v for k, v in REV1_ADDENDUM.items())})

    # 3) docs/115 rev 2 final state
    doc = DOCS115.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", doc)
    broken = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS115.parent / l.split("#")[0]).resolve().exists()]
    toks = ["34 PASS / 0 FAIL / 0 INFO / 1 WARN", "20.0 s", "checksums.txt` 4/4 OK", "Hulk 10:43–11:00", "GoldenEye 11:10–11:23",
            "+0/+7", "0/−4", "clock_evidence.md", "已更正", "计数与结论不变", "限范围推进", "M4-B 未启动", "训练次数 0",
            "65.64", "56.99", "D1", "71,303", "636", "469", "304,508", "1,820,455", "148,278", "2,408", "48", "12/12", "18", "30",
            "不是独立验证", "不用于排名", "M5", "未修改",
            "16:00 开始", "16:25–16:30", "实际约 25–30 分钟", "16:25 完成 115", "final addendum"]
    miss = [t for t in toks if t not in doc]
    pending = [l.strip() for l in doc.splitlines() if ("待其最终 PASS/FAIL" in l or "进行中" in l or "pending" in l.lower() or "待独立复核" in l)]
    old_timing_gone = ("约 40 分钟" not in doc and "16:40" not in doc)
    passed = ("限范围推进" in doc and "仅允许进入 M4-A 六次开发实验" in doc and "先 `seed=42 × {fold_a,fold_b}` 两次" in doc
              and "M4-B 未启动、预算待同协议异构对照后另定" in doc and "本轮**训练次数 0**" in doc and "不是独立验证" in doc
              and "不用于排名" in doc and "不能替代流级主表" in doc and "schedule-supported, minute-start simulated, not packet-verified" in doc
              and "0 个" in doc and "58 个 PCAP" in doc and "未启动 M4-B/VM/长测/全量重训/M5" in doc)
    fids = {r["id"]: r["status"] for r in kept}
    tables_ok = (fids.get("docs115_hash_links") == "PASS" and fids.get("docs115_content_numbers") == "PASS"
                 and fids.get("docs115_tables_spotcheck") == "PASS" and fids.get("existing_checks_replay") == "PASS")
    rec("docs115_final_state_rev2",
        sha(DOCS115) == NEW_DOCS and len(doc.splitlines()) == 125 and len(doc.encode()) == 22611 and len(links) == 12 and not broken
        and not miss and not pending and old_timing_gone and passed and tables_ok,
        "docs/115 SHA 5bdea8f0… (125 lines, 22,611 B, 12 links/0 broken): actual-timing wording updated to 16:00 start / 16:25–16:30 / about 25–30 min (old ~40 min / 16:40 removed, 16:25 completion + final addendum noted); audit PASS 34/0/0/1 20.0 s + WARN correction (Hulk/GoldenEye +0/+7 & 0/−4) unchanged; no pending text; conclusion, M4-A six-run matrix, M4-B not started, training 0, reuse/limits/D1/numbers/boundaries unchanged; docs hash/link/content/table-spotcheck/existing-replay records pass",
        {"sha": NEW_DOCS, "lines": 125, "bytes": 22611, "links": 12, "pending": 0},
        {"missing": miss, "pending": pending, "old_timing_gone": old_timing_gone, "table_records": tables_ok})

    # 4) counts/tables unchanged
    key_ids = ["clock_shift_636", "extra_target_windows_6", "label_periods_schedule", "pcap_inventory", "streak_gt60",
               "prepared_views_equivalence", "order_plans_48", "negative_tests_6", "extended_denominator",
               "communication_groups", "main_table_704192", "group_equal_table", "extended_table_recheck", "114B_report_D1"]
    kst = {r["id"]: r["status"] for r in kept if r["id"] in key_ids}
    rec("counts_tables_unchanged",
        all(kst.get(i) == "PASS" for i in key_ids) and len(kst) == len(key_ids),
        "all independent recomputations still pass unchanged: 735/636 (6 target/630 context, 469 OOF), 304,508 old99, 71,303 streak>60 (48,895/22,408), 0/58 PCAP; 301 windows/602 instances/2,408 views, 48 order plans, C1-M4A 12/12, negative exits 1,1,1,0,1,1; 1,820,455 denominator, 148,278 groups (67,696/80,582, largest 17,868, mixed 0), 180-row main table 0 mismatches, group-equal means, extended table, D1 single cell",
        {"all_pass": True}, {"failed": [i for i in key_ids if kst.get(i) != "PASS"], "n": len(kst)})

    # 5) original PASS + rev 1 addendum artifacts preserved
    op_ok = all(sha(AUD / f) == h for f, h in ORIGINAL_PASS.items())
    r1_ok = all(sha(AUD / f) == h for f, h in REV1_ADDENDUM.items())
    ck_bad = []
    for line in (AUD / "checksums.txt").read_text().splitlines():
        h, p = line.split(None, 1); p = p.strip()
        if sha(AUD / p) != h:
            ck_bad.append(p)
    r1_ck_bad = []
    for line in (AUD / "post_audit_checksums.txt").read_text().splitlines():
        h, p = line.split(None, 1); p = p.strip()
        if sha(AUD / p) != h:
            r1_ck_bad.append(p)
    rec("original_and_rev1_artifacts_preserved", op_ok and r1_ok and not ck_bad and not r1_ck_bad,
        "original PASS artifacts (verify.py 33788d06…, check.txt 3c38b3f8…, report.md 3e265b7d…, manifest.json fa73f093…, checksums.txt c98fd319…; 4/4 OK) and rev 1 addendum artifacts (post_audit_addendum.md 49ae84e9…, post_audit_verification.json 92bd4a7e…, post_audit_addendum.py 4c026847…, post_audit_targeted.log d0589f93…, post_audit_checksums.txt 47159fd7…; 9/9 OK) preserved byte-identical; rev 2 files are separate",
        {"original_5": True, "rev1_5": True, "original_ck": "4/4", "rev1_ck": "9/9"},
        {"original": op_ok, "rev1": r1_ok, "orig_ck_bad": ck_bad, "rev1_ck_bad": r1_ck_bad})

    # 6) run dir / no training unchanged
    run_ids = {"run_dir_checksums_subset": None, "no_training_started": None, "frozen_baseline_hashes": None, "frozen_baseline_before_after": None,
               "reuse_weights_45oof_hashes": None, "checkpoints_30_114B": None}
    fmap = {r["id"]: r["status"] for r in kept if r["id"] in run_ids}
    rec("run_dir_and_no_training",
        all(fmap.get(i) == "PASS" for i in run_ids)
        and sha(RUN / "checksums.txt") == M3_CKSUM_SHA and sha(ROOT / "scripts/p2/m3_train.py") == M3_TRAIN_SHA
        and len([p for p in (ROOT / "results/p2").glob("m4_*")]) == 1,
        "M3 run still untouched: 450 files / 449 checksums OK (8863527d…), m3_train 52af8e41…, 12 baseline hashes, 45 OOF, 18 weights, 30 checkpoints; training 0; only m4_preflight dir under results/p2",
        {"run_checksums": M3_CKSUM_SHA, "m3_train": M3_TRAIN_SHA}, {"run_checks": fmap})

    # final summary
    allres = kept + final
    summary = {k: 0 for k in ("PASS", "FAIL", "INFO", "WARN")}
    for r in allres:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    # write targeted log
    lines = []
    lines.append("Final-state addendum REV 2 targeted verification (audit_115; frozen PASS verify.py imported read-only; failed/pending audit-state records replaced)")
    lines.append(f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    lines.append(f"docs/115 sha256={sha(DOCS115)} (expected {NEW_DOCS})")
    lines.append(f"preflight manifest sha256={sha(PRE / 'manifest.json')} (expected {NEW_MANIFEST})")
    lines.append(f"clock_evidence.md={sha(PRE / 'clock/clock_evidence.md')} json={sha(PRE / 'clock/clock_evidence.json')} verify_clock.py={sha(PRE / 'clock/verify_clock.py')}")
    lines.append(f"original PASS bound docs={PASS_DOCS} manifest={PASS_MANIFEST}; rev1 bound docs={REV1_DOCS} manifest={REV1_MANIFEST}")
    lines.append(f"filtered audit-state records (intentionally replaced): {[ (r['id'], r['status']) for r in dropped ]}")
    lines.append("")
    for r in allres:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r['expected']!r}")
            lines.append(f"       actual  ={r['actual']!r}")
    lines.append("")
    lines.append("== Addendum summary ==")
    lines.append(f"checks: {summary}; elapsed={time.time()-t0:.1f}s")
    lines.append("all FAIL-able addendum checks passed" if summary["FAIL"] == 0 else "FAILED checks: " + ", ".join(r["id"] for r in allres if r["status"] == "FAIL"))
    lines.append("tests/scoring inherited from frozen PASS run (no code/test/raw/scoring change; independent recomputation rerun above passed)")
    logp = AUD / "post_audit_targeted_rev2.log"
    logp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    evidence = {
        "addendum_id": "audit_115_post_audit_addendum_rev2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reason": "Rev 2: after the rev 1 addendum (38/0/0, 20.8 s) corrected the clock WARN and bound docs 6f472ee1 / manifest bf73b0c1, lead made one last editorial fix: docs/115 actual-timing wording changed from conservative ~40 min to 16:00 start / 16:25-16:30 / about 25-30 min; the preflight manifest reached final status complete_independent_audit_pass and records the rev 1 addendum PASS (38/0/0) and hashes. Clock files, scoring, counts and the run dir are unchanged. Original 5 PASS artifacts and all rev 1 addendum files are preserved byte-identical; this rev 2 addendum re-verifies all non-test sections against the final docs/manifest hashes and confirms only timing wording/status changed.",
        "hash_bindings": {
            "docs_115": {"sha256": NEW_DOCS, "bytes": len(doc.encode()), "lines": len(doc.splitlines()), "rev1_addendum_sha256": REV1_DOCS, "original_pass_sha256": PASS_DOCS},
            "preflight_manifest": {"sha256": NEW_MANIFEST, "rev1_addendum_sha256": REV1_MANIFEST, "original_pass_sha256": PASS_MANIFEST, "status": pm.get("status")},
            "clock": {"clock_evidence_md": NEW_CLOCK_MD, "clock_evidence_json": NEW_CLOCK_JSON, "verify_clock_py": NEW_VERIFY_CLOCK},
            "run": {"checksums_sha256": sha(RUN / "checksums.txt"), "m3_train_sha256": sha(ROOT / "scripts/p2/m3_train.py")},
            "run_commands": sha(PRE / "RUN_COMMANDS.md"),
        },
        "original_pass_artifact_hashes": ORIGINAL_PASS,
        "original_pass_artifacts_preserved": op_ok,
        "rev1_addendum_artifact_hashes": REV1_ADDENDUM,
        "rev1_addendum_artifacts_preserved": r1_ok,
        "checks": {"summary": summary, "failed": [r["id"] for r in allres if r["status"] == "FAIL"], "warnings": [r["id"] for r in allres if r["status"] == "WARN"], "replaced_audit_state_records": [(r["id"], r["status"]) for r in dropped], "results": allres},
        "changes_bound": {
            "clock_warn": "resolved: clock_evidence.md official Hulk 10:43–11:00 / GoldenEye 11:10–11:23, deviations +0/+7 & 0/−4, verdict 小时带一致，边界分钟差; verify_clock.py rerun regenerated clock_evidence.json; counts unchanged",
            "docs_115": "rev 2: actual-timing wording changed to 16:00 start / 16:25-16:30 / about 25-30 min (old ~40 min / 16:40 removed); PASS 34/0/0/1, WARN correction, D1, numeric claims, limits and 12 links unchanged; no pending/待其最终 PASS/FAIL",
            "manifest": "status complete_independent_audit_pass; independent_audit records original PASS 34/0/0/1 20.0 s and rev1 addendum PASS 38/0/0 20.8 s, original/rev1 artifact hashes, rev 2 note; actual_timing ~30 min/16:25/16:30; clock_summary correction and counts; 36 artifact hashes; docs_115 hash; notes",
            "run": "unchanged: 450 files / 449 hashed / 449 OK; m3_train 52af8e41…; training 0; only preflight dir",
        },
        "counts_unchanged": {"shifted": 735, "old99": 99, "extra": 636, "extra_target": 6, "extra_context": 630, "extra_oof": 469, "old99_oof": 304508, "streak_gt60": 71303, "Tue": 48895, "Wed": 22408, "available_extended": 1820455, "groups": 148278, "groups_fold_a": 67696, "groups_fold_b": 80582, "largest_group": 17868, "main_rows": 180, "D1_cell": "C2 extended Scan 56.99 additional-only vs 65.64 all_valid"},
        "timing_s": round(time.time() - t0, 1),
        "log_file": "results/audit_115/post_audit_targeted_rev2.log",
        "log_sha256": sha(logp),
        "previous_addendum_note": "rev 1 addendum files (md 49ae84e9…, json 92bd4a7e…, script 4c026847…, log d0589f93…, checksums 47159fd7…) and original 5 PASS artifacts are preserved byte-identical; rev 2 files are separate",
        "addendum_artifacts": ["post_audit_addendum_rev2.py", "post_audit_targeted_rev2.log", "post_audit_verification_rev2.json", "post_audit_addendum_rev2.md", "post_audit_checksums_rev2.txt"],
        "caveat": "Rev 2 edit check rests on the numeric/table recomputation and docs checks passing, new timing tokens present and old ~40 min/16:40 absent, PASS/WARN tokens unchanged, pending absent, and manifest status/audit fields verified; a byte-level diff against the rev 1 docs/115 copy (6f472ee1...) is not available because the auditor preserved only hashes, not a copy.",
    }
    jp = AUD / "post_audit_verification_rev2.json"
    jp.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_out = f"""# Post-audit addendum (rev 2) — final rebind for docs/115 timing wording + manifest final status

Addendum rev 2 to the PASS audit in this directory (34 PASS / 0 FAIL / 0 INFO / 1 WARN, 20.0 s; exit 0) and to addendum rev 1 (38 PASS / 0 FAIL / 0 WARN, 20.8 s). Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}.

## Why rev 2

Rev 1 corrected the single clock WARN (clock_evidence.md official Hulk/GoldenEye boundaries) and bound docs/115 `6f472ee1…` + preflight manifest `bf73b0c1…`. Lead then made one last editorial fix: docs/115 actual-timing wording changed from conservative "~40 min" to "16:00 start, 16:25–16:30, about 25–30 min", and the preflight manifest reached final status `complete_independent_audit_pass`, recording the rev 1 addendum PASS (38/0/0) and hashes. Clock files, scoring, counts and the run dir are unchanged. The original 5 PASS artifacts and all rev 1 addendum files are preserved **byte-identical**; this rev 2 binds the final docs/115 and manifest.

## Hash chain

| item | SHA-256 |
|---|---|
| docs/115 final `docs/115-M4开跑核验.md` (125 lines, 22,611 bytes, 12 links / 0 broken) | `{NEW_DOCS}` |
| docs/115 rev 1 | `{REV1_DOCS}` |
| docs/115 at PASS audit | `{PASS_DOCS}` |
| preflight `manifest.json` final (`complete_independent_audit_pass`) | `{NEW_MANIFEST}` |
| preflight manifest rev 1 | `{REV1_MANIFEST}` |
| preflight manifest at PASS audit | `{PASS_MANIFEST}` |
| `clock/clock_evidence.md` (unchanged since rev 1) | `{NEW_CLOCK_MD}` |
| `clock/clock_evidence.json` | `{NEW_CLOCK_JSON}` |
| `clock/verify_clock.py` | `{NEW_VERIFY_CLOCK}` |
| `RUN_COMMANDS.md` (unchanged) | `{RUN_COMMANDS_SHA}` |
| M3 run `checksums.txt` (unchanged) | `{M3_CKSUM_SHA}` |
| frozen `scripts/p2/m3_train.py` | `{M3_TRAIN_SHA}` |

## Re-verification result

Frozen `verify.py` was imported read-only with only the docs/manifest hash constants overridden; all non-test sections ran again (raw clock, prepared views, order plans, negative-test evidence, scoring denominator/groups/tables, docs checks). The three audit-state records that intentionally changed (old WARN, old pending manifest, old pending docs claim) were replaced by rev 2 final-state checks.

- Rev 2 addendum checks: **{summary['PASS']} PASS, {summary['FAIL']} FAIL, {summary['WARN']} WARN** (elapsed {time.time()-t0:.1f} s).
- **docs/115 rev 2**: 125 lines, 22,611 bytes, 12 links / 0 broken; actual-timing row now "16:00 开始 … 16:25–16:30 … 实际约 25–30 分钟 … 16:25 完成 115，独立复核 20.0 s 与 final addendum 随后完成"; old "约 40 分钟" / "16:40" removed; audit PASS 34/0/0/1 20.0 s, audit checksums 4/4, WARN correction (Hulk 10:43–11:00 / GoldenEye 11:10–11:23, +0/+7, 0/−4), conclusion 限范围推进, M4-A six-run matrix, M4-B not started, training 0, D1 (65.64 vs 56.99 additional-only), numbers and boundaries unchanged; no pending text. `docs115_content_numbers`, `docs115_tables_spotcheck`, `docs115_hash_links`, `existing_checks_replay` all pass.
- **Clock WARN remains resolved**: hashes unchanged (`2ffe4f2b…`, `8455062d…`, `10a60224…`); independent raw recomputation still gives 735/636 (6 target / 630 context, 469 OOF), 304,508 old99, 71,303 streak>60 (Tue 48,895 / Wed 22,408), 0/58 PCAP.
- **Counts/tables unchanged**: independent recomputation rerun passes for 2,408 views / 301 windows / 48 order plans / C1-M4A 12/12, negative exits 1,1,1,0,1,1, 1,820,455 denominator, 148,278 groups (67,696/80,582; largest 17,868; mixed 0), 180-row main table (0 mismatches), group-equal means, extended table and D1 single cell.
- **Preflight manifest rev 2**: SHA `{NEW_MANIFEST}`, status `complete_independent_audit_pass`; docs_115 `{NEW_DOCS}` / 22,611 B; RUN_COMMANDS unchanged; training 0; independent_audit records original PASS 34/0/0/1 20.0 s, rev 1 addendum PASS 38/0/0 20.8 s + WARN fix, original 5 and rev 1 addendum hashes, rev 2 note; clock_summary counts unchanged + correction; actual_timing checkpoint 16:25 / completion 16:30 / ~30 min plus 26.26/27.22/52.03/4.5/621.9/20.0; **36/36 artifact SHA-256+bytes match**; notes point to audit_115.
- **Original PASS + rev 1 artifacts preserved**: original verify.py `33788d06…`, check.txt `3c38b3f8…`, report.md `3e265b7d…`, manifest.json `fa73f093…`, checksums.txt `c98fd319…` (4/4 OK); rev 1 post_audit_addendum.md `49ae84e9…`, post_audit_verification.json `92bd4a7e…`, post_audit_addendum.py `4c026847…`, post_audit_targeted.log `d0589f93…`, post_audit_checksums.txt `47159fd7…` (9/9 OK).
- **Run dir / no training**: M3 run untouched (450 files / 449 hashed / 449 OK; checksums 8863527d…; m3_train 52af8e41…); training 0; only `m4_preflight_20261230_1608` under `results/p2`.

## Caveat

A byte-level diff against the rev 1 docs/115 copy is not available (only hashes were retained); the rev 2 check rests on all numeric/table recomputation and docs checks passing, new timing tokens present and old "~40 min"/"16:40" absent, PASS/WARN tokens unchanged, pending text absent, and manifest status/audit fields verified. No data, clock, scoring-table or run-directory change occurred.

## Rev 2 addendum artifacts (rev 1 files remain in place)

- `post_audit_addendum_rev2.py` (this targeted verifier)
- `post_audit_targeted_rev2.log` — full targeted output
- `post_audit_verification_rev2.json` — machine-readable bindings and results
- `post_audit_addendum_rev2.md` — this file
- `post_audit_checksums_rev2.txt` — SHA-256 for original 5 + rev 1 5 + rev 2 4 artifacts (original `checksums.txt` 4/4 OK; rev 1 `post_audit_checksums.txt` 9/9 OK)

No edits outside `results/audit_115/`; run dir, docs/115, preflight manifest, clock files and old results were not modified by the auditor.
"""
    (AUD / "post_audit_addendum_rev2.md").write_text(md_out, encoding="utf-8")
    # checksums: original 5 + addendum 4 (excluding post_audit_checksums itself)
    files = ["verify.py", "check.txt", "report.md", "manifest.json", "checksums.txt",
             "post_audit_addendum.py", "post_audit_targeted.log", "post_audit_verification.json", "post_audit_addendum.md", "post_audit_checksums.txt",
             "post_audit_addendum_rev2.py", "post_audit_targeted_rev2.log", "post_audit_verification_rev2.json", "post_audit_addendum_rev2.md"]
    (AUD / "post_audit_checksums_rev2.txt").write_text("\n".join(f"{sha(AUD / f)}  {f}" for f in files) + "\n", encoding="utf-8")
    print("\n".join(lines[-12:]))
    print(f"wrote post_audit_targeted_rev2.log, post_audit_verification_rev2.json, post_audit_addendum_rev2.md, post_audit_checksums_rev2.txt; summary={summary}; elapsed={time.time()-t0:.1f}s")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
