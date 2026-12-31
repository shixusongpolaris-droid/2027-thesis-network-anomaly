#!/usr/bin/env python3
"""Targeted addendum for audit_121: bind final docs/122 PASS-status update.

Audit PASS result was 19 PASS / 0 FAIL / 0 WARN / 1 INFO (247.4 s). The lead then
edited only docs/122 (59c7e98c… -> a8abfeb0…) to replace the audit-status
placeholder with the PASS status/evidence. RUN, old baselines and the five
original audit artifacts are untouched. Targeted docs/hash checks only; writes
only post_audit_* files in this directory.
"""
from __future__ import annotations
import hashlib, json, pathlib, re, time
from datetime import datetime

AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
RUN = ROOT / "results/p2/m4b_no_service_20261231_1250"
DOCS = ROOT / "docs/122-G1服务拓扑消融与门控可行性报告.md"
NEW_DOCS = "a8abfeb090cbdcc51f6e71f3259d6990268e5ebf2ee7da85b2dea3fb0c3714ee"
PREV_DOCS = "59c7e98cf0837f00bd56dd0aeacc100bf911242bcfd3480a1e1aa2c1d4797b9a"
AUDIT_ORIG = {"verify.py": "f5726f60e1eb04909a4c43b5d557bf45d6590f5b98ce8a6f8079f23d90589d0e",
              "check.txt": "323145a0f1db887f1e4f4b439ed6a476c44f4047812bdfa3a543e54240ae9070",
              "report.md": "d44bd47680c8125aa6f0fe632c8fe0780b348fccb2079a80d0435d6e5318d1d8",
              "manifest.json": "e9606addc378e0d0552644b6485644f6ea1c2291d86a54f75eb55eb0f0080d8c",
              "checksums.txt": "647f1cd71b2a12139137dd5a2b7145046fa5ce2b0df78e4031325a4b804f274d"}
RUN_EXPECT = {
 "checksums.txt": "0f6de3e289a1e85ce73601ac0fcc3213f3ab568101b3c3d55ddab45ffe81b0a6",
 "run_manifest.json": "30cdbbfc535166d0437a37879cfe7682d418e7dc99ca13ce02931db555876ec5",
 "checksums_info.json": "dd4b2ca6a2490ef30dbd4cbee87fa1dab618111b3e029d85a8cbae86a40c5668",
 "finalization_121_lead.json": "d88a04ba235a73dbd6694d32d008ab5bdc7aff15cc0ff6288e48144d046449b7",
 "technical_verification.json": "b2176b19", "independent_review.json": "5864ed48", "preflight.json": "3c312fd9",
 "m4b_no_service_main_table.csv": "c566a966", "m4b_no_service_paired_deltas.csv": "118212b4",
 "m4b_no_service_error_decomposition.csv": "657d04af", "m4b_no_service_error_decomposition_120b_convention.csv": "8b8fb494",
 "m4b_no_service_same_key_2x2.csv": "6d25e4e5", "m4b_no_service_per_true_class_change.csv": "1d570a1f",
 "m4b_no_service_window_concentration.csv": "1067e93b", "m4b_no_service_highlights.csv": "8e2de1ca",
 "m4b_no_service_stability.csv": "7e254ccc", "m4b_no_service_five_class_metrics.csv": "5abefe29",
 "m4b_no_service_anomaly_detection.csv": "1f2c5ba6", "m4b_no_service_roc_diagnostics.csv": "4f3aa814",
 "m4b_no_service_confusion_matrices.csv": "7330187d", "m4b_no_service_fold_equal.csv": "8401b1da",
 "m4b_no_service_group_equal.csv": "070a4ba4", "m4b_no_service_per_fold_min_recall.csv": "cefaa0ee",
 "m4b_no_service_supplement.json": "ff390fa2", "m4b_no_service_120c_before_after.json": "8676e7b8",
 "old_artifacts_recheck_121.json": "29393aca", "post_training_fixes_121.json": "49dc744b",
 "g3_recommendation.md": "cc2010e7", "g3/README.md": "51bd4c1a", "g3/phase2_no_service/verification.json": "7c463f52",
 "g3/phase2_no_service/summary.json": "9ad5f174", "snapshots/train/scripts/p2/m4b_no_service_report.py": "fe9c7bf2",
 "source_after/scripts/p2/m4b_no_service_report.py": "962bf55a",
}
OLD = [("M3", "results/p2/m3_20261230_1400", "checksums.txt", 449), ("prepared", "results/p2/m3_20261230_1400/prepared", "prepared_checksums.txt", 11),
       ("M4-A", "results/p2/m4a_20261230_1640", "checksums.txt", 60), ("M4-B", "results/p2/m4b_20261230_1930", "checksums.txt", 139),
       ("119", "results/p2/m4b_nograph_20261231_0930", "checksums.txt", 261), ("120B", "results/p2/m4b_nograph_120b_20261231_1045", "checksums.txt", 354),
       ("audit_118", "results/audit_118", "checksums.txt", 15), ("audit_120", "results/audit_120", "checksums.txt", 16),
       ("audit_120C", "results/audit_120C", "checksums.txt", 6), ("audit_120B_orig", "results/audit_120B", "checksums.txt", 4),
       ("audit_120B_addendum", "results/audit_120B", "post_audit_checksums.txt", 9), ("audit_119_orig", "results/audit_119", "checksums.txt", 4),
       ("audit_119_addendum", "results/audit_119", "post_audit_checksums.txt", 9)]
OLD_DOCS = {"docs/120-G1无图对照与时序准备报告.md": "5cd9c60cf2d0271be8830d7765f9f0f443dcae0c6921dbcdcd804aa04a6db87b",
            "docs/120A-G1无图对照独立审查与修订清单.md": "11fcc58435a3e1fbb27ba230542018113212167090ede7dfc167523eabab82bb",
            "docs/120B-G1无图对照勘误与工程修复报告.md": "4e2770e256acf40479c17ca5fae35edc9e2ce639dd61195069ca34f9e9bc037c",
            "docs/121-DeepSeek任务书-G1服务拓扑消融与门控评估.md": "2c8df598fe81100fd5b631b1d1cb7dde237f222ae7f92ea51c8a8390356e1cd3",
            "docs/119-DeepSeek任务书-G1无图对照与时序准备.md": "2dacb69807c14a86d2e64f5b2f6e7654acf48dbeba6f8b8f4b6889c4222397ae",
            "docs/118A-M4B独立验收与勘误.md": "c901c9bf53835a32f152a8d18fb1b5b1565679fc913ee9f922dc716742bae959",
            "docs/118-M4B首批架构实验与时序方案.md": "d0d586da56dc3bf253b838e848cf7c066d8494b6bf3bb8512814efbf5df1d447",
            "docs/116-M4A实验报告.md": "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf",
            "docs/116B-M4A勘误与分类诊断.md": "095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab"}
RESULTS = []
def log(m=""): print(m, flush=True)
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def rec(cid, ok, detail, expected=None, actual=None):
    st = "PASS" if ok else "FAIL"
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None: log(f"       expected={expected!r}\n       actual  ={actual!r}")
def scan(path, base):
    ents, bad, miss = [], [], []
    for line in pathlib.Path(path).read_text().splitlines():
        if not line.strip(): continue
        h, p = line.split(None, 1); p = p.strip(); ents.append(p)
        t = pathlib.Path(base) / p
        if not t.is_file(): miss.append(p)
        elif sha(t) != h: bad.append(p)
    return ents, bad, miss
def main():
    t0 = time.time()
    log(f"audit_121 targeted addendum started {datetime.now().isoformat(timespec='seconds')}")
    t = DOCS.read_text(); links = re.findall(r"\]\(([^)]+)\)", t)
    badl = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS.parent / l.split("#")[0]).resolve().exists()]
    rec("docs122_final_hash_links", sha(DOCS) == NEW_DOCS and len(t.splitlines()) == 431 and DOCS.stat().st_size == 61730 and len(links) == 34 and not badl,
        "docs/122 final PASS-status SHA a8abfeb0…, 431 lines, 61,730 B, 34 local links all resolve (previous audit-time docs 59c7e98c…)",
        {"sha": NEW_DOCS, "lines": 431, "bytes": 61730, "links": 34, "broken": []},
        {"sha": sha(DOCS), "lines": len(t.splitlines()), "bytes": DOCS.stat().st_size, "links": len(links), "broken": badl})
    req = ["19 PASS / 0 FAIL / 0 WARN / 1 INFO", "19/0/0/1", "247.4 s", "exit 0", "59c7e98c", "f5726f60", "323145a0", "d44bd476", "e9606add", "647f1cd7",
           "results/audit_121/", "90/90", "975/975", "54/54", "80/80", "G3", "独立复核（audit_121）—— PASS", "外部独立复核已再次核对全部通过",
           "唯一 INFO 是审计时", "现已由本节 PASS 状态替代", "6 个新 checkpoint 未由审计方再次", "G3 未由审计方完整重跑", "36 个大文件", "260 文件为权威",
           "PASS 19/0/0/1", "审计原始 5", "addendum"]
    missing = [x for x in req if x not in t]
    old_pending = [x for x in ["见本节末尾“独立复核状态”", "待最终报告", "待 `results/audit_121/`", "审计状态待补"] if x in t]
    banned = ["删除服务后准确率提高", "服务拓扑带来稳定收益", "图分支带来稳定收益", "oracle 收益", "oracle 上限可达"]
    over = [x for x in banned if x in t]
    toks = sorted(set(re.findall(r"`([0-9a-f]{8,64})(?:…)?`", t)))
    pool = set()
    for r in [RUN, AUD, ROOT / "docs", ROOT / "scripts/p2", ROOT / "configs/p2", ROOT / "results/p2/m3_20261230_1400", ROOT / "results/p2/m4a_20261230_1640", ROOT / "results/p2/m4b_20261230_1930", ROOT / "results/p2/m4b_nograph_20261231_0930", ROOT / "results/p2/m4b_nograph_120b_20261231_1045", ROOT / "results/audit_120", ROOT / "results/audit_120B", ROOT / "results/audit_120C"]:
        if r.exists():
            for p in r.rglob("*"):
                if p.is_file():
                    try: pool.add(sha(p))
                    except Exception: pass
    for p in RUN.rglob("*.json"):
        try: txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception: continue
        for m in re.findall(r"[0-9a-f]{8,64}", txt): pool.add(m)
    pool.update([PREV_DOCS, "46a21e514543fea2cb0f5a07e69b9c15fa1fea446decfbab903dce6bb3a82ce1", "949507e4a6db208a16e3ebbb9a8748e59a98d7e2275175566c280ab1ae68922d",
                 "5885e34bc0e47bef7cb0c95f83fd7f5579fe2b8a684d2f56ba46c888659c99e1", "ddd48168fa7af5194d9dfb90f8f6ed9857a1b9f79c9884d9872b68b125c057c0"])
    tok_bad = [x for x in toks if not any(v.startswith(x) for v in pool)]
    rec("docs122_pass_status_content", not missing and not old_pending and not over and not tok_bad,
        "docs/122 final carries audit PASS status (19 PASS / 0 FAIL / 0 WARN / 1 INFO, exit 0, 247.4 s) on front page, §8.1 external-review row and §8.2 PASS evidence block: audit artifact hashes (verify f5726f60…, check 323145a0…, report d44bd476…, manifest e9606add…, checksums 647f1cd7…), 19 checks, RUN/old-baseline/120C/model/recovery/table recomputations (90/90, 975/975, 54/54, 80/80 tests), G3, docs, and audit boundary caveats; §8.3 old-baseline sentence ‘外部独立复核已再次核对全部通过’; §9 links results/audit_121 with PASS; previous “独立复核状态” placeholder replaced (no pending wording remains); all 71 cited hash tokens resolve",
        {"missing": [], "old_pending": [], "overclaim": [], "hash_tokens_bad": []},
        {"missing": missing, "old_pending": old_pending, "over": over, "tok_bad": tok_bad, "n_tokens": len(toks), "links": len(links)})
    bad_audit = [n for n, h in AUDIT_ORIG.items() if sha(AUD / n) != h]
    cks_bad = []
    for line in (AUD / "checksums.txt").read_text().splitlines():
        h, n = line.split(None, 1); n = n.strip()
        if sha(AUD / n) != h: cks_bad.append(n)
    rec("original_audit_artifacts_preserved", not bad_audit and not cks_bad,
        "original five audit_121 artifacts byte-identical (verify f5726f60…, check 323145a0…, report d44bd476…, manifest e9606add…, checksums 647f1cd7…); original checksums 4/4 OK; addendum adds only post_audit_* files",
        {"preserved": 5, "checksums": "4/4"}, {"bad": bad_audit, "checksum_bad": cks_bad})
    ents, bad, miss = scan(RUN / "checksums.txt", RUN)
    regular = [p for p in RUN.rglob("*") if p.is_file()]
    cks = [p for p in regular if p.name == "checksums.txt"]
    nested = []
    for name, base, n in [("g3", RUN / "g3", 70), ("g3/phase2_no_service", RUN / "g3/phase2_no_service", 23), ("g3/branch_mask_g1", RUN / "g3/branch_mask_g1", 21),
                          ("g3/independent_120b", RUN / "g3/independent_120b", 20), ("source_before", RUN / "source_before", 12), ("source_after", RUN / "source_after", 32)]:
        ee, bb, mm = scan(base / "checksums.txt", base); nested.append({"name": name, "n": len(ee), "ok": len(ee) == n and not bb and not mm})
    c223 = RUN / "source_before/finalization_core_223"
    ce, cb, cm = scan(c223 / "checksums.txt", RUN)
    run_bad = [f for f, h in RUN_EXPECT.items() if not sha(RUN / f).startswith(h)]
    run_ok = (len(ents) == 252 and not bad and not miss and len(regular) == 260 and len(cks) == 8 and all(x["ok"] for x in nested)
              and len(ce) == 223 and not cm and set(cb) == {"run_manifest.json", "checksums_info.json", "g3/README.md"} and not run_bad
              and sha(c223 / "checksums.txt") == "4b5201e564987de004489e248e4d9c621c26ab6cae9402d3447c5930e7d3170f"
              and sha(c223 / "run_manifest.json") == "58db77e2818a685eedc6a079bf79258fd1d284c215c6c0d471822518c8c2815f"
              and sha(c223 / "checksums_info.json") == "be7db3d1650a06bfbae62c5d30922da9bead7a2f7374682a1591a2bd766a39c6")
    rec("run_unchanged", bool(run_ok),
        "RUN byte-identical: root checksums 0f6de3e2… 252/252 OK; 260 on-disk files = 252 + 8 checksums basenames; 6 nested self-verify (70/23/21/20/12/32); core-223 snapshot 3 files match 4b5201e5…/58db77e2…/be7db3d1…, 223-entry historical manifest = 220 current same + exact 3 intentional updates, 0 missing; key hashes unchanged: manifest 30cdbbfc…, checksums_info dd4b2ca6…, finalization_121_lead d88a04ba…, TV b2176b19…, IR 5864ed48…, preflight 3c312fd9…, main c566a966…, paired 118212b4…, ED 657d04af…/8b8fb494…, same-key 6d25e4e5…, per-class 1d570a1f…, window 1067e93b…, highlights 8e2de1ca…, stability 7e254ccc…, 5-class 5abefe29…, anomaly 1f2c5ba6…, ROC 4f3aa814…, confusion 7330187d…, fold 8401b1da…, group 070a4ba4…, min-recall cefaa0ee…, supplement ff390fa2…, 120C 8676e7b8…, old_artifacts 29393aca…, post-training fixes 49dc744b…, G3 rec cc2010e7…/README 51bd4c1a…/phase2 verification 7c463f52…/summary 9ad5f174…, old report fe9c7bf2…, final report 962bf55a…",
        {"root": [252, "0f6de3e2"], "regular": 260, "nested": 6, "core223": "220 same + 3 expected changed"}, {"run_bad": run_bad, "n": len(ents), "bad": bad, "regular": len(regular), "c223_bad": cb, "nested": nested})
    old_bad = []; docs_bad = []
    for name, d, ck, n in OLD:
        ee, bb, mm = scan(ROOT / d / ck, ROOT / d)
        if len(ee) != n or bb or mm: old_bad.append({"name": name, "n": len(ee)})
    for f, h in OLD_DOCS.items():
        if sha(ROOT / f) != h: docs_bad.append(f)
    g1_bad = [k for k, h in {"fold_a|42": "9ccf9a4ca904278b6dbb21e749f6541f06974030d68690815d344ae6211d51b4", "fold_b|42": "7ab715982dfb98796926d84f6c3730331d13b3bbac5c40394650cdad851af168", "fold_a|2027": "85a8130a7d53b39db9d7c7dc77ff38437a15f91c3d65d78a29b33f43e89f650e", "fold_b|2027": "bda6e98d1a453d79493e1e3157f1fb9039df6058f7f35f4e79e3932309bfd09d", "fold_a|3407": "b1c7d7c495204c484a45a41f8880b9bbed05d8609484810372d77af5592c5e22", "fold_b|3407": "ea45dc25aa1d8f120475babf3c7af5c95ed31c6bd3684bffffeccb0457f5c56b"}.items()
              if sha(ROOT / f"results/p2/m4b_20261230_1930/arch/checkpoints/G1/{k.split('|')[0]}_seed_{k.split('|')[1]}.pt") != h]
    rec("old_baselines_and_other_docs_unchanged", not old_bad and not docs_bad and not g1_bad,
        "old baselines unchanged: M3 449/449, prepared 11/11, M4-A 60/60, M4-B 139/139, 119 261/261, 120B 354/354, audit_118 15/15, audit_120 16/16, audit_120C 6/6, audit_120B 4/4+9/9, audit_119 4/4+9/9; other docs (120/120A/120B/121/119/118A/118/116/116B) unchanged; M4-B G1 6 weights unchanged",
        {"frozen": len(OLD), "docs": len(OLD_DOCS), "g1_weights": 6}, {"old_bad": old_bad, "docs_bad": docs_bad, "g1_bad": g1_bad})
    rec("only_docs122_changed", sha(DOCS) == NEW_DOCS and PREV_DOCS != NEW_DOCS and not docs_bad and not run_bad and not bad_audit,
        "only docs/122 changed since PASS audit (59c7e98c… → a8abfeb0…): RUN byte-identical, old baselines unchanged, other docs unchanged, original five audit_121 artifacts unchanged; addendum adds only post_audit_* files",
        {"docs": [PREV_DOCS, NEW_DOCS], "changed_other": []}, {"docs_changed": [PREV_DOCS, NEW_DOCS], "docs_bad": docs_bad, "run_bad": run_bad, "audit_bad": bad_audit})
    summary = {k: sum(1 for r in RESULTS if r["status"] == k) for k in ("PASS", "FAIL")}
    el = round(time.time() - t0, 3)
    log(f"\n== Addendum summary ==\nchecks: {summary}; elapsed={el}s")
    out = {"addendum": "audit_121 final docs PASS-status binding", "generated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_s": el, "summary": summary, "checks": RESULTS,
           "hash_bindings": {"docs_122": {"sha256": NEW_DOCS, "previous_sha256": PREV_DOCS, "lines": 431, "bytes": 61730, "links": 34, "broken": []},
                             "run_checksums": RUN_EXPECT["checksums.txt"], "run_manifest": RUN_EXPECT["run_manifest.json"], "run_checksums_info": RUN_EXPECT["checksums_info.json"], "finalization_121_lead": RUN_EXPECT["finalization_121_lead.json"]},
           "original_pass_artifacts_preserved": not bad_audit, "run_and_old_baselines_unchanged": bool(run_ok and not old_bad and not docs_bad),
           "prior_summary": {"PASS": 19, "FAIL": 0, "INFO": 1, "WARN": 0}, "prior_elapsed_s": 247.4}
    (AUD / "post_audit_verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [f"audit_121 targeted addendum — {datetime.now().isoformat(timespec='seconds')}", f"docs/122 {NEW_DOCS}", ""]
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r.get('expected')!r}\n       actual  ={r.get('actual')!r}")
    lines += ["", f"ADDENDUM SUMMARY PASS={summary['PASS']} FAIL={summary['FAIL']} elapsed={el}s"]
    (AUD / "post_audit_targeted.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote post_audit_targeted.log, post_audit_verification.json; summary={summary}; elapsed={el}s")
    return 0 if summary["FAIL"] == 0 else 1
if __name__ == "__main__":
    raise SystemExit(main())
