#!/usr/bin/env python3
"""Final-state addendum for audit_115 (114C M4 preflight).

After the PASS audit (34/0/0/1, 20.0 s), lead corrected the single clock WARN
(clock_evidence.md official Hulk/GoldenEye boundaries; verify_clock.py rerun),
added audit PASS/timing to docs/115 and updated the preflight manifest.
The original 5 PASS audit artifacts are preserved byte-identical; this script
re-runs the frozen verifier read-only with updated docs/manifest hash constants,
filters the three audit-state records that intentionally changed, and adds
final-state checks. Writes only the addendum files in results/audit_115/.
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

NEW_DOCS = "6f472ee1275e9c7662cc6221ff016c2a9e3966a0a5b0244287b7c3e2a725c5a5"
NEW_MANIFEST = "bf73b0c10a8caab6d4a0c1653b29ebc5640fe53e6fa44e966bc8f365c192c11c"
OLD_DOCS = "c087de35d072f77d48928ce77bcbe6c6e08bc4504d71643cad000cf2fa655ee8"
OLD_MANIFEST = "c3fef29e1800faa6c01bb6878ec9b1f842dd2dfc6135190fe49b32d3d7457d19"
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
    tmp = AUD / ".addendum_tmp"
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
    rec("clock_warn_resolved",
        sha(PRE / "clock/clock_evidence.md") == NEW_CLOCK_MD and sha(PRE / "clock/clock_evidence.json") == NEW_CLOCK_JSON
        and sha(PRE / "clock/verify_clock.py") == NEW_VERIFY_CLOCK and md_hulk and md_ge and vc_ok and ce_ok and src_note and counts_ck and clock_pass,
        "clock WARN resolved and bound: clock_evidence.md SHA 2ffe4f2b…, clock_evidence.json 8455062d…, verify_clock.py 10a60224…; official schedule Hulk 10:43–11:00 / GoldenEye 11:10–11:23 with deviations +0/+7 and 0/−4 and verdict 小时带一致，边界分钟差; UNB source note says lead read the page; counts unchanged (735/636/6/469/304,508/71,303; Tue 48,895 / Wed 22,408) and raw recomputation still passes",
        {"clock_md": NEW_CLOCK_MD, "clock_json": NEW_CLOCK_JSON, "verify_clock": NEW_VERIFY_CLOCK},
        {"md_hulk": md_hulk, "md_ge": md_ge, "verify_clock_schedule": vc_ok, "json_schedule": ce_ok, "counts": counts_ck, "raw_clock_pass": clock_pass})

    # 2) preflight manifest final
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
    manifest_ok = (sha(PRE / "manifest.json") == NEW_MANIFEST and pm.get("status") == "complete_independent_audit_pass_addendum_pending"
                   and pm.get("docs_115_sha256") == NEW_DOCS and int(pm.get("docs_115_bytes", -1)) == DOCS115.stat().st_size
                   and sha(PRE / "RUN_COMMANDS.md") == RUN_COMMANDS_SHA and pm.get("training_runs") == 0 and pm.get("m4a_runs") == 0 and pm.get("m4b_runs") == 0
                   and ia.get("dir") == "results/audit_115" and ia.get("verifier") == "p2-verifier"
                   and "PASS: 34 PASS / 0 FAIL / 0 INFO / 1 WARN" in str(ia.get("original_status", "")) and "20.0 s" in str(ia.get("original_status", ""))
                   and "Hulk" in str(ia.get("warn", "")) and "GoldenEye" in str(ia.get("warn", ""))
                   and cs.get("timestamps") == 1821190 and cs.get("minutes") == 1481 and cs.get("shifted_windows") == 735
                   and cs.get("old_mapped_shifted") == 99 and cs.get("extra_shifted") == 636 and cs.get("old99_oof_rows") == 304508
                   and cs.get("extra_oof_rows") == 469 and cs.get("streak_gt60_rows") == 71303 and cs.get("cicids_pcap") == 0
                   and "10:43-11:00" in str(cs.get("official_schedule_correction", "")) and "+7" in str(cs.get("official_schedule_correction", ""))
                   and "11:10-11:23" in str(cs.get("official_schedule_correction", "")) and "-4" in str(cs.get("official_schedule_correction", ""))
                   and abs(float(at.get("quickcheck_reference_s", 0)) - 26.26) < 0.01 and abs(float(at.get("existing_rerun_s", 0)) - 27.22) < 0.01
                   and abs(float(at.get("input_and_negative_s", 0)) - 52.03) < 0.01 and abs(float(at.get("clock_verify_s", 0)) - 4.5) < 0.1
                   and abs(float(at.get("scoring_wall_s", 0)) - 621.9) < 0.1 and abs(float(at.get("audit_115_s", 0)) - 20.0) < 0.01
                   and len(arts) == 36 and not abad
                   and any("audit_115" in str(n) for n in pm.get("notes", [])))
    rec("preflight_manifest_final", manifest_ok,
        "preflight manifest SHA bf73b0c1…: status complete_independent_audit_pass_addendum_pending; docs_115 6f472ee1…/22,589 B; RUN_COMMANDS unchanged 62e4e025…; training 0; independent_audit records PASS 34/0/0/1 20.0 s + clock WARN correction; clock_summary counts unchanged (1,821,190/1,481/735/99/636/304,508/469/71,303/PCAP 0) and official_schedule_correction +0/+7 & 0/−4; actual timing 26.26/27.22/52.03/4.5/621.9/20.0; 36/36 artifact SHA-256+bytes match; notes point to audit_115",
        {"manifest": NEW_MANIFEST, "artifacts": 36}, {"status": pm.get("status"), "artifact_mismatches": abad[:5], "n_artifacts": len(arts)})

    # 3) docs/115 final state
    doc = DOCS115.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", doc)
    broken = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS115.parent / l.split("#")[0]).resolve().exists()]
    toks = ["34 PASS / 0 FAIL / 0 INFO / 1 WARN", "20.0 s", "checksums.txt` 4/4 OK", "Hulk 10:43–11:00", "GoldenEye 11:10–11:23",
            "+0/+7", "0/−4", "clock_evidence.md", "已更正", "计数与结论不变", "限范围推进", "M4-B 未启动", "训练次数 0",
            "65.64", "56.99", "D1", "71,303", "636", "469", "304,508", "1,820,455", "148,278", "2,408", "48", "12/12", "18", "30",
            "不是独立验证", "不用于排名", "M5", "未修改"]
    miss = [t for t in toks if t not in doc]
    pending = [l.strip() for l in doc.splitlines() if ("待其最终 PASS/FAIL" in l or "进行中" in l or "pending" in l.lower() or "待独立复核" in l)]
    passed = ("限范围推进" in doc and "仅允许进入 M4-A 六次开发实验" in doc and "先 `seed=42 × {fold_a,fold_b}` 两次" in doc
              and "M4-B 未启动、预算待同协议异构对照后另定" in doc and "本轮**训练次数 0**" in doc and "不是独立验证" in doc
              and "不用于排名" in doc and "不能替代流级主表" in doc and "schedule-supported, minute-start simulated, not packet-verified" in doc
              and "0 个" in doc and "58 个 PCAP" in doc and "未启动 M4-B/VM/长测/全量重训/M5" in doc)
    fids = {r["id"]: r["status"] for r in kept}
    tables_ok = (fids.get("docs115_hash_links") == "PASS" and fids.get("docs115_content_numbers") == "PASS"
                 and fids.get("docs115_tables_spotcheck") == "PASS" and fids.get("existing_checks_replay") == "PASS")
    rec("docs115_final_state",
        sha(DOCS115) == NEW_DOCS and len(doc.splitlines()) == 125 and len(doc.encode()) == 22589 and len(links) == 12 and not broken
        and not miss and not pending and passed and tables_ok,
        "docs/115 SHA 6f472ee1… (125 lines, 22,589 B, 12 links/0 broken): records audit PASS 34 PASS / 0 FAIL / 0 INFO / 1 WARN (20.0 s, audit checksums 4/4 OK), clock WARN correction (Hulk/GoldenEye official +0/+7 & 0/−4, counts/conclusion unchanged), actual timing; no pending/待其最终 PASS/FAIL text; conclusion, M4-A six-run matrix, M4-B not started, training 0, reuse/limits/D1/numbers/boundaries unchanged; docs hash/link/content/table-spotcheck/existing-replay records pass",
        {"sha": NEW_DOCS, "lines": 125, "links": 12, "pending": 0}, {"missing": miss, "pending": pending, "table_records": tables_ok})

    # 4) counts/tables unchanged
    key_ids = ["clock_shift_636", "extra_target_windows_6", "label_periods_schedule", "pcap_inventory", "streak_gt60",
               "prepared_views_equivalence", "order_plans_48", "negative_tests_6", "extended_denominator",
               "communication_groups", "main_table_704192", "group_equal_table", "extended_table_recheck", "114B_report_D1"]
    kst = {r["id"]: r["status"] for r in kept if r["id"] in key_ids}
    rec("counts_tables_unchanged",
        all(kst.get(i) == "PASS" for i in key_ids) and len(kst) == len(key_ids),
        "all independent recomputations still pass unchanged: 735/636 (6 target/630 context, 469 OOF), 304,508 old99, 71,303 streak>60 (48,895/22,408), 0/58 PCAP; 301 windows/602 instances/2,408 views, 48 order plans, C1-M4A 12/12, negative exits 1,1,1,0,1,1; 1,820,455 denominator, 148,278 groups (67,696/80,582, largest 17,868, mixed 0), 180-row main table 0 mismatches, group-equal means, extended table, D1 single cell",
        {"all_pass": True}, {"failed": [i for i in key_ids if kst.get(i) != "PASS"], "n": len(kst)})

    # 5) original PASS artifacts preserved
    op_ok = all(sha(AUD / f) == h for f, h in ORIGINAL_PASS.items())
    ck_bad = []
    for line in (AUD / "checksums.txt").read_text().splitlines():
        h, p = line.split(None, 1); p = p.strip()
        if sha(AUD / p) != h:
            ck_bad.append(p)
    rec("original_pass_artifacts_preserved", op_ok and not ck_bad,
        "original PASS audit artifacts preserved byte-identical (verify.py 33788d06…, check.txt 3c38b3f8…, report.md 3e265b7d…, manifest.json fa73f093…, checksums.txt c98fd319…); original audit checksums 4/4 OK; addendum files are separate",
        {"original_5_preserved": True, "checksums_4_4": True}, {"all_preserved": op_ok, "checksum_bad": ck_bad})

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
    lines.append("Final-state addendum targeted verification (audit_115; frozen PASS verify.py imported read-only; failed/pending audit-state records replaced)")
    lines.append(f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    lines.append(f"docs/115 sha256={sha(DOCS115)} (expected {NEW_DOCS})")
    lines.append(f"preflight manifest sha256={sha(PRE / 'manifest.json')} (expected {NEW_MANIFEST})")
    lines.append(f"clock_evidence.md={sha(PRE / 'clock/clock_evidence.md')} json={sha(PRE / 'clock/clock_evidence.json')} verify_clock.py={sha(PRE / 'clock/verify_clock.py')}")
    lines.append(f"original PASS bound docs={OLD_DOCS} manifest={OLD_MANIFEST}")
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
    logp = AUD / "post_audit_targeted.log"
    logp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    evidence = {
        "addendum_id": "audit_115_post_audit_addendum",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reason": "After audit_115 PASS (34/0/0/1, 20.0 s), lead corrected the single clock WARN (clock_evidence.md/.json/verify_clock.py official Hulk/GoldenEye boundaries), added audit PASS/timing to docs/115 and updated the preflight manifest with audit PASS, clock correction, actual timing and new artifact hashes. The original 5 PASS audit artifacts are preserved byte-identical; this addendum re-verifies all non-test sections against the final docs/manifest/clock hashes and confirms counts/tables are unchanged.",
        "hash_bindings": {
            "docs_115": {"sha256": NEW_DOCS, "bytes": len(doc.encode()), "lines": len(doc.splitlines()), "previous_pass_sha256": OLD_DOCS},
            "preflight_manifest": {"sha256": NEW_MANIFEST, "previous_pass_sha256": OLD_MANIFEST, "status": pm.get("status")},
            "clock": {"clock_evidence_md": NEW_CLOCK_MD, "clock_evidence_json": NEW_CLOCK_JSON, "verify_clock_py": NEW_VERIFY_CLOCK},
            "run": {"checksums_sha256": sha(RUN / "checksums.txt"), "m3_train_sha256": sha(ROOT / "scripts/p2/m3_train.py")},
            "run_commands": sha(PRE / "RUN_COMMANDS.md"),
        },
        "original_pass_artifact_hashes": ORIGINAL_PASS,
        "original_pass_artifacts_preserved": op_ok,
        "checks": {"summary": summary, "failed": [r["id"] for r in allres if r["status"] == "FAIL"], "warnings": [r["id"] for r in allres if r["status"] == "WARN"], "replaced_audit_state_records": [(r["id"], r["status"]) for r in dropped], "results": allres},
        "changes_bound": {
            "clock_warn": "resolved: clock_evidence.md official Hulk 10:43–11:00 / GoldenEye 11:10–11:23, deviations +0/+7 & 0/−4, verdict 小时带一致，边界分钟差; verify_clock.py rerun regenerated clock_evidence.json; counts unchanged",
            "docs_115": "records audit PASS 34/0/0/1 20.0 s, WARN correction, actual timing, audit checksums 4/4; no pending/待其最终 PASS/FAIL; numeric claims/D1/limits unchanged (verified by docs checks + independent recomputation)",
            "manifest": "status complete_independent_audit_pass_addendum_pending; independent_audit PASS/warn/note; clock_summary correction; actual_timing; 36 artifact hashes; docs_115 hash; notes",
            "run": "unchanged: 450 files / 449 hashed / 449 OK; m3_train 52af8e41…; training 0; only preflight dir",
        },
        "counts_unchanged": {"shifted": 735, "old99": 99, "extra": 636, "extra_target": 6, "extra_context": 630, "extra_oof": 469, "old99_oof": 304508, "streak_gt60": 71303, "Tue": 48895, "Wed": 22408, "available_extended": 1820455, "groups": 148278, "groups_fold_a": 67696, "groups_fold_b": 80582, "largest_group": 17868, "main_rows": 180, "D1_cell": "C2 extended Scan 56.99 additional-only vs 65.64 all_valid"},
        "timing_s": round(time.time() - t0, 1),
        "log_file": "results/audit_115/post_audit_targeted.log",
        "log_sha256": sha(logp),
        "previous_addendum_note": "audit_115 had no earlier addendum; original PASS artifacts remain in place",
        "addendum_artifacts": ["post_audit_addendum.py", "post_audit_targeted.log", "post_audit_verification.json", "post_audit_addendum.md", "post_audit_checksums.txt"],
        "caveat": "Changed-text check rests on every numeric/table recomputation and docs check passing, PASS/WARN tokens present, pending text absent, and direct inspection of updated regions; a byte-level diff against the pre-update docs/115 copy is not available (not retained).",
    }
    jp = AUD / "post_audit_verification.json"
    jp.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_out = f"""# Post-audit addendum — final-state binding (audit_115)

Addendum to the PASS audit in this directory (34 PASS / 0 FAIL / 0 INFO / 1 WARN, 20.0 s; exit 0), generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}.

## Why an addendum instead of rewriting the PASS artifacts

After the PASS audit, lead corrected the single WARN (clock_evidence.md official Hulk/GoldenEye boundaries), added audit PASS/timing to docs/115 and updated the preflight manifest with audit PASS, the clock correction, actual timing and new artifact hashes. The original 5 PASS audit artifacts (`verify.py`, `check.txt`, `report.md`, `manifest.json`, `checksums.txt`) are preserved **byte-identical** (hashes unchanged; PASS audit checksums 4/4 OK). This addendum binds the final docs/115, preflight manifest and corrected clock files.

## Final hash bindings

| item | SHA-256 |
|---|---|
| docs/115 `docs/115-M4开跑核验.md` (final, 125 lines, 22,589 bytes, 12 links / 0 broken) | `{NEW_DOCS}` |
| docs/115 at PASS audit | `{OLD_DOCS}` |
| preflight `manifest.json` (final, status `complete_independent_audit_pass_addendum_pending`) | `{NEW_MANIFEST}` |
| preflight manifest at PASS audit | `{OLD_MANIFEST}` |
| `clock/clock_evidence.md` | `{NEW_CLOCK_MD}` |
| `clock/clock_evidence.json` | `{NEW_CLOCK_JSON}` |
| `clock/verify_clock.py` | `{NEW_VERIFY_CLOCK}` |
| `RUN_COMMANDS.md` (unchanged) | `{RUN_COMMANDS_SHA}` |
| M3 run `checksums.txt` (unchanged) | `{M3_CKSUM_SHA}` |
| frozen `scripts/p2/m3_train.py` | `{M3_TRAIN_SHA}` |

## Re-verification result

Frozen `verify.py` was imported read-only with only the docs/manifest hash constants overridden; all non-test sections ran again (raw clock, prepared views, order plans, negative-test evidence, scoring denominator/groups/tables, docs checks). The three audit-state records that intentionally changed (`schedule_narrative_note` old WARN, old `preflight_manifest` pending state, old `docs115_claims_boundary` pending token) were replaced by final-state checks.

- Final addendum checks: **{summary['PASS']} PASS, {summary['FAIL']} FAIL, {summary['WARN']} WARN** (elapsed {time.time()-t0:.1f} s).
- **Clock WARN resolved**: `clock_evidence.md` table now shows official Hulk 10:43–11:00 / GoldenEye 11:10–11:23 with deviations 0/+7 and 0/−4 and verdict 小时带一致，边界分钟差; `verify_clock.py` schedule updated and rerun (JSON regenerated); UNB source note attributes page read to lead. Independent raw recomputation still gives 735/636 (6 target/630 context, 469 OOF), 304,508 old99, 71,303 streak>60 (Tue 48,895 / Wed 22,408), 0 CICIDS PCAP / 58 project PCAP — counts unchanged.
- **docs/115 final state**: SHA `{NEW_DOCS}`, 125 lines, 22,589 bytes, 12 links / 0 broken; records audit PASS 34 PASS / 0 FAIL / 0 INFO / 1 WARN (20.0 s, audit checksums 4/4 OK), the WARN correction and actual timing; no pending / 待其最终 PASS/FAIL text; conclusion 限范围推进, M4-A six-run matrix (seed 42 two folds first, then four), M4-B not started, training 0, reuse/limits/D1 correction, numbers and boundaries unchanged. `docs115_content_numbers`, `docs115_tables_spotcheck`, `docs115_hash_links` and `existing_checks_replay` all pass.
- **Counts/tables unchanged**: independent recomputation rerun passes for 735/636/469/304,508/71,303, 2,408 views / 301 windows / 48 order plans / C1-M4A 12/12, negative exits 1,1,1,0,1,1, 1,820,455 denominator, 148,278 groups (67,696/80,582; largest 17,868; mixed 0), 180-row main table (0 mismatches), group-equal means, extended table and the single D1 cell (C2 Scan 56.99 additional-only vs 65.64 all_valid).
- **Preflight manifest final**: SHA `{NEW_MANIFEST}`, status `complete_independent_audit_pass_addendum_pending`; docs hash/bytes; RUN_COMMANDS unchanged; training 0; independent_audit PASS + WARN correction; clock_summary unchanged counts + official_schedule_correction (+0/+7, 0/−4); actual_timing 26.26/27.22/52.03/4.5/621.9/20.0; **36/36 artifact SHA-256+bytes match**; notes point to audit_115.
- **Original PASS artifacts preserved**: verify.py `33788d06…`, check.txt `3c38b3f8…`, report.md `3e265b7d…`, manifest.json `fa73f093…`, checksums.txt `c98fd319…`; original audit checksums 4/4 OK.
- **Run dir / no training**: M3 run untouched (450 files / 449 hashed / 449 OK; checksums 8863527d…; m3_train 52af8e41…); training 0; only `m4_preflight_20261230_1608` under `results/p2`.

## Caveat

A byte-level diff against the pre-update docs/115 copy is not available (the auditor did not retain it); the check rests on all numeric/table recomputations and docs predicates passing, PASS/WARN tokens present, pending text absent, and direct inspection of the updated regions. No data, prediction, scoring-table or run-directory change occurred.

## Addendum artifacts

- `post_audit_addendum.py` (this targeted verifier)
- `post_audit_targeted.log` — full targeted output
- `post_audit_verification.json` — machine-readable bindings and results
- `post_audit_addendum.md` — this file
- `post_audit_checksums.txt` — SHA-256 for original + addendum artifacts (original `checksums.txt` remains 4/4 OK)

No edits outside `results/audit_115/`; run dir, docs/115, preflight manifest, clock files and old results were not modified by the auditor.
"""
    (AUD / "post_audit_addendum.md").write_text(md_out, encoding="utf-8")
    # checksums: original 5 + addendum 4 (excluding post_audit_checksums itself)
    files = ["verify.py", "check.txt", "report.md", "manifest.json", "checksums.txt",
             "post_audit_addendum.py", "post_audit_targeted.log", "post_audit_verification.json", "post_audit_addendum.md"]
    (AUD / "post_audit_checksums.txt").write_text("\n".join(f"{sha(AUD / f)}  {f}" for f in files) + "\n", encoding="utf-8")
    print("\n".join(lines[-12:]))
    print(f"wrote post_audit_targeted.log, post_audit_verification.json, post_audit_addendum.md, post_audit_checksums.txt; summary={summary}; elapsed={time.time()-t0:.1f}s")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
