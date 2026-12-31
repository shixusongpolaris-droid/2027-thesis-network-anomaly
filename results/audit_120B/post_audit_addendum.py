#!/usr/bin/env python3
"""Targeted addendum for audit_120B: final docs/120B PASS-status update.

Final audit result was PASS (19 PASS / 0 FAIL / 0 WARN / 1 INFO). The lead then
edited only docs/120B to replace the audit-pending wording with the PASS status
and evidence, and changed nothing in REV, the original run, frozen baselines or
the five original audit artifacts. This script does targeted docs/hash checks
(no full audit re-run): docs hash/lines/bytes/links, PASS-status/evidence tokens,
no remaining pending wording, all cited hash tokens, original audit artifacts
preserved byte-identically, REV/frozen/original artifacts byte-identical, and
the new audit checksum manifest. Writes only post_audit_* files in this dir.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import time
from datetime import datetime

AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
REV = ROOT / "results/p2/m4b_nograph_120b_20261231_1045"
ORIG = ROOT / "results/p2/m4b_nograph_20261231_0930"
M3 = ROOT / "results/p2/m3_20261230_1400"
M4A = ROOT / "results/p2/m4a_20261230_1640"
M4B = ROOT / "results/p2/m4b_20261230_1930"
DIAG = ROOT / "results/p2/116b_m4a_diag_20261230_1930"
DOCS = ROOT / "docs/120B-G1无图对照勘误与工程修复报告.md"

NEW_DOCS = "4e2770e256acf40479c17ca5fae35edc9e2ce639dd61195069ca34f9e9bc037c"
PREV_DOCS = "74f80748859aaaec771f5aa074b89ee74e86733a4e1d884921b070606831b5a6"
AUDIT_ORIG = {
    "verify.py": "569005bb6952156f5f81066d4ce048483004d19d1b98cd16148f0c953d13b0d7",
    "check.txt": "a5fc1762a1770853ea6cbb26ac345e8ac7af9d35ea3385865a3758974541ff9b",
    "report.md": "e911c9f6d44b55c9515fcf40d5f6fc475446596ff9065f2828c615a78fd4b2bf",
    "manifest.json": "38c61ff6d9bbbef7c1dcfd9d825308f9688548e610da8a2e0dec26fc6f7770e9",
    "checksums.txt": "214e7ef64708ec78ef53f70b1dfae5c49fc8ee63b5e30334afe9a28393ed5782",
}
REV_EXPECT = {
    "checksums.txt": "95aadc44a640bcf7bf5e025d3c5efe25e5905983aac51ea250d029553e2df572",
    "run_manifest.json": "3fab5c17a58e24ad0623555010a1b6e78cdac3dd98a1afe9adc4351443c74fc7",
    "checksums_info.json": "eacc245624c71774b8b07de7561fbe900a3bed8e3f43df896b0ccac9ad94f017",
    "finalization_120b.json": "2404b97044fe0bab4b23c77233a3b07efa2bacf5238651f953c10b6b34ac2fe8",
    "technical_verification.json": "4acc9916acdc0b4fc3ba80954eb5c12a4a920c6050c0b8659ea4a3c9993cea3d",
    "independent_review.json": "f001f67ad7781db28d8dd86fdb907850d819e71b71e3425ca8cf7a8e5be2cd6b",
    "independent_review.md": "37d0a65b69211b4192ebff57c810a258c39ced8f9212a3dac7887c36a044ee23",
    "m4b_nograph_summary.json": "a48d64a2ab52f9003819264e7ed1c1df3fbfc064d5c4e7deea53f6631a40daa6",
    "m4b_nograph_paired_deltas.csv": "f0d4035fd1307a7d3fbcaf2ec3d86d7089b2a8c5125e88a028f54ded41b69171",
    "m4b_nograph_error_decomposition.csv": "386b5402f10fa91ae66717a8d09762e189cdae67b2c25a3619733b724b5ae5c8",
    "m4b_nograph_error_decomposition.json": "f4e7cbc974dc48bf659c7d2b21d3b49e18c7c341f07e5c4261db8519c8a3270c",
    "m4b_nograph_same_key_2x2.csv": "a1f79be8d9ffdc164c612cf9817e65d5f2d26967a0741c486bbc137b8390871e",
    "m4b_nograph_main_table.csv": "03b005063c7349724aeb6b735ad7008402184ab5e4e7ec521c4fe90b91af0988",
    "temporal_index.csv": "402dc4c4cee2d6dfb9794c7ba7bd34535feea301ed7e7b1b7798a4a2c438269a",
    "tests/README.md": "44022f62115994be666906a305bc46f94ba2f9b431dda0b7c3a53bad30d99652",
    "comparisons/original_vs_revised.md": "9ab127f831e3e6fa288179cb552a90bff0f3d58554b10d16dd6fcb218c41619c",
    "comparisons/original_vs_revised.json": "27e16afb2d6fa26bf4d7aa5c435a90ded367628fee48e4e3be47e9877a1ed55d",
    "run_manifest_120b_notes.json": "3688ce6406fe6b1b9469dedcc2868862af3ca2d7be2a9d2133ac22bdeeaa4079",
}
ORIG_EXPECT = {"checksums.txt": "fa2e4f9a027b161754bceb55ab88de1bf59d07a3c2091d1b9c404aef51c43c78",
               "run_manifest.json": "1c7854216fe607d175ffa37961aaa9f762caa2365726cfc2737a1a4644593f33",
               "temporal_index.csv": "5eec87e8e878efacb37f89dc0d1f805f6119db7ac4a115f56dc1d244e5704c4f"}
DOCS_EXPECT = {
    "docs/120-G1无图对照与时序准备报告.md": "5cd9c60cf2d0271be8830d7765f9f0f443dcae0c6921dbcdcd804aa04a6db87b",
    "docs/120A-G1无图对照独立审查与修订清单.md": "11fcc58435a3e1fbb27ba230542018113212167090ede7dfc167523eabab82bb",
    "docs/119-DeepSeek任务书-G1无图对照与时序准备.md": "2dacb69807c14a86d2e64f5b2f6e7654acf48dbeba6f8b8f4b6889c4222397ae",
    "docs/118A-M4B独立验收与勘误.md": "c901c9bf53835a32f152a8d18fb1b5b1565679fc913ee9f922dc716742bae959",
    "docs/118-M4B首批架构实验与时序方案.md": "d0d586da56dc3bf253b838e848cf7c066d8494b6bf3bb8512814efbf5df1d447",
    "docs/116-M4A实验报告.md": "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf",
    "docs/116B-M4A勘误与分类诊断.md": "095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab",
}
FROZEN = [("M3", M3, "checksums.txt", 449), ("prepared", M3 / "prepared", "prepared_checksums.txt", 11),
          ("M4-A", M4A, "checksums.txt", 60), ("M4-B", M4B, "checksums.txt", 139), ("116B", DIAG, "checksums.txt", 13),
          ("audit_118", ROOT / "results/audit_118", "checksums.txt", 15), ("audit_117", ROOT / "results/audit_117", "post_audit_checksums_rev2.txt", 14),
          ("audit_119_orig", ROOT / "results/audit_119", "checksums.txt", 4), ("audit_119_addendum", ROOT / "results/audit_119", "post_audit_checksums.txt", 9),
          ("audit_120", ROOT / "results/audit_120", "checksums.txt", 16)]

RESULTS = []


def log(msg=""):
    print(msg, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rec(cid, ok, detail, expected=None, actual=None):
    st = "PASS" if ok else "FAIL"
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None:
        log(f"       expected={expected!r}")
        log(f"       actual  ={actual!r}")


def scan_manifest(path, base):
    bad, missing, n = [], [], 0
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1)
        p = p.strip()
        n += 1
        t = pathlib.Path(base) / p
        if not t.is_file():
            missing.append(p)
        elif sha(t) != h:
            bad.append(p)
    return n, bad, missing


def main():
    t0 = time.time()
    log(f"audit_120B targeted addendum started {datetime.now().isoformat(timespec='seconds')}")
    txt = DOCS.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", txt)
    bad_links = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS.parent / l.split("#")[0]).resolve().exists()]
    doc_ok = (sha(DOCS) == NEW_DOCS and len(txt.splitlines()) == 251 and DOCS.stat().st_size == 28845 and len(links) == 26 and not bad_links)
    rec("docs120b_final_hash_links", doc_ok,
        "docs/120B final SHA 4e2770e2…, 251 lines, 28,845 B, 26 local links all resolve (previous PASS-audit docs 74f80748…)",
        {"sha": NEW_DOCS, "lines": 251, "bytes": 28845, "links": 26, "broken": []},
        {"sha": sha(DOCS), "lines": len(txt.splitlines()), "bytes": DOCS.stat().st_size, "links": len(links), "broken": bad_links})

    # PASS status + evidence tokens; old pending wording absent; overclaim/limitations/next step preserved
    req = ["19 PASS / 0 FAIL / 0 WARN / 1 INFO", "19/0/0/1", "80.7 s", "exit 0", "report.md", "check.txt", "audit_120B",
           "1,481×62", "1,129→0", "51,797/931,320", "301/301", "12/12", "84/84 行 + 24/24 audit cells",
           "62 项测试独立重跑全部通过、门禁兼容 6/6", "28,932 对×12 字段 0 不一致", "主表 36/36 重算一致",
           "263 个共同原文件中 227 个不变、36 个按预期变化、0 意外变化", "21 项关键输出/15 项 parity", "261/261", "0 次新训练",
           "569005bb", "a5fc1762", "e911c9f6", "38c61ff6", "214e7ef6", "addendum", "PASS",
           "不能写成稳定优势", "120 §4.2", "120 §4.5", "G1 vs 删除服务拓扑", "本轮未实现、未预检、未启动该对照",
           "本轮正式新增训练为 0 次", "无独立 sealed test", "0 new training" if False else "本轮新增正式训练"]
    missing = [x for x in req if x not in txt]
    old_pending = [x for x in ["待最终报告", "待 `results/audit_120B/`", "计划 `results/audit_120B/`", "外部独立复核：**待", "见 §8 状态"] if x in txt]
    banned = ["显著优于", "可以替换 C4", "足以替换 C4", "图分支带来稳定收益", "图分支稳定提升", "应替换 C4", "图分支稳定有益", "图分支收益显著"]
    over = [x for x in banned if x in txt]
    for m in re.finditer("稳定优势", txt):
        if "不能" not in txt[max(0, m.start() - 8):m.start()]:
            over.append("稳定优势@%d" % m.start())
    # all cited hash tokens resolve to current artifacts
    toks = sorted(set(re.findall(r"`([0-9a-f]{8,64})(?:…)?`", txt)))
    pool = {
        "rev_checksums": sha(REV / "checksums.txt"), "rev_manifest": sha(REV / "run_manifest.json"), "rev_ci": sha(REV / "checksums_info.json"),
        "finalization": sha(REV / "finalization_120b.json"), "rev_index": sha(REV / "temporal_index.csv"), "orig_index": sha(ORIG / "temporal_index.csv"),
        "orig_checksums": sha(ORIG / "checksums.txt"), "orig_manifest": sha(ORIG / "run_manifest.json"), "main": sha(REV / "m4b_nograph_main_table.csv"),
        "active_report": sha(ROOT / "scripts/p2/m4b_nograph_report.py"), "active_verify": sha(ROOT / "scripts/p2/m4b_nograph_verify.py"),
        "active_train": sha(ROOT / "scripts/p2/m4b_nograph_train.py"), "old_report": sha(REV / "source_before/scripts/p2/m4b_nograph_report.py"),
        "old_verify": sha(REV / "source_before/scripts/p2/m4b_nograph_verify.py"), "old_train": sha(REV / "source_before/scripts/p2/m4b_nograph_train.py"),
        "audit_verify": sha(AUD / "verify.py"), "audit_check": sha(AUD / "check.txt"), "audit_report": sha(AUD / "report.md"),
        "audit_manifest": sha(AUD / "manifest.json"), "audit_checksums": sha(AUD / "checksums.txt"),
    }
    tok_bad = [x for x in toks if not any(v.startswith(x) for v in pool.values())]
    content_ok = (not missing and not old_pending and not over and not tok_bad)
    rec("docs120b_pass_status_content", content_ok,
        "docs/120B final carries audit PASS status (19 PASS / 0 FAIL / 0 WARN / 1 INFO, 19/0/0/1, exit 0, 80.7 s) and §8 PASS evidence (index 1,481×62, 1,129→0, 51,797/931,320, 301/301, 12/12 worst, 84/84 + 24/24, 62 tests + 6/6 gate, 28,932 pairs ×12 fields 0 mismatch, main 36/36, 263 common files 227 unchanged + 36 expected + 0 unexpected, 21 key outputs / 15 parity, original 261/261, 0 new training, audit artifact hashes, final binding in addendum); old pending wording absent; limitations/120 §4.2/§4.5 supersession/next-step/overclaim-guard preserved; all 21 unique cited hash tokens resolve",
        {"missing": [], "old_pending": [], "overclaim": [], "hash_tokens_bad": []},
        {"missing": missing, "old_pending": old_pending, "over": over, "tok_bad": tok_bad, "n_tokens": len(toks), "docs_links": len(links)})

    # original five audit artifacts preserved; original checksums 4/4
    bad_audit = [n for n, h in AUDIT_ORIG.items() if sha(AUD / n) != h]
    abad = []
    for line in (AUD / "checksums.txt").read_text().splitlines():
        h, n = line.split(None, 1)
        n = n.strip()
        if sha(AUD / n) != h:
            abad.append(n)
    rec("original_audit_artifacts_preserved", not bad_audit and not abad,
        "original five audit artifacts byte-identical (verify.py 569005bb…, check.txt a5fc1762…, report.md e911c9f6…, manifest.json 38c61ff6…, checksums.txt 214e7ef6…); original checksums 4/4 OK; addendum is separate files only",
        {"preserved": 5, "checksums": "4/4"}, {"bad": bad_audit, "checksum_bad": abad})

    # REV unchanged + checksums 354/354 + weights/predictions equal original
    rev_bad = [f for f, h in REV_EXPECT.items() if sha(REV / f) != h]
    n_rev, rev_ck_bad, rev_miss = scan_manifest(REV / "checksums.txt", REV)
    regular = [p for p in REV.rglob("*") if p.is_file()]
    cks = [p for p in regular if p.name == "checksums.txt"]
    weights = sorted(ORIG.glob("arch/checkpoints/G1_no_graph/*.pt"))
    preds = sorted(ORIG.glob("arch/predictions/**/*.parquet")) + sorted(ORIG.glob("arch/replay/g1_predictions/*.parquet"))
    w_bad = [p.name for p in weights if (REV / p.relative_to(ORIG)).is_file() is False or sha(p) != sha(REV / p.relative_to(ORIG))]
    p_bad = [p.name for p in preds if (REV / p.relative_to(ORIG)).is_file() is False or sha(p) != sha(REV / p.relative_to(ORIG))]
    rev_ok = (not rev_bad and n_rev == 354 and not rev_ck_bad and not rev_miss and len(regular) == 359 and len(cks) == 5
              and len(weights) == 6 and len(preds) == 12 and not w_bad and not p_bad)
    rec("rev_substantive_unchanged", rev_ok,
        "REV byte-identical to the final audited state: checksums 95aadc44… 354/354 OK (359 regular files = 354 + 5 checksums.txt manifests); manifest 3fab5c17…, checksums_info eacc2456…, finalization 2404b970…, TV 4acc9916…, IR f001f67a…, IR.md 37d0a65b…, summary a48d64a2…, paired f0d4035f…, error CSV 386b5402…/JSON f4e7cbc9…, same-key a1f79be8…, main 03b00506…, index 402dc4c4…, updated evidence (README 44022f62…, comparisons MD 9ab127f8…, comparisons JSON 27e16afb…, notes 3688ce64…); 6 weights + 12 prediction parquet still byte-identical to original",
        {"rev_files_checked": len(REV_EXPECT), "checksums": "354/354", "weights": 6, "predictions": 12},
        {"rev_bad": rev_bad, "n_checksums": n_rev, "bad": rev_ck_bad, "missing": rev_miss, "regular": len(regular), "cks": len(cks), "w_bad": w_bad, "p_bad": p_bad})

    # original run + nested temporal + frozen baselines + other docs
    n_o, o_bad, o_miss = scan_manifest(ORIG / "checksums.txt", ORIG)
    ot_entries, ot_bad, ot_miss = [], [], []
    for line in (ORIG / "temporal/checksums.txt").read_text().splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1)
        p = p.strip()
        ot_entries.append(p)
        t = ROOT / p
        if not t.is_file():
            ot_miss.append(p)
        elif sha(t) != h:
            ot_bad.append(p)
    orig_ok = (n_o == 261 and not o_bad and not o_miss and len(ot_entries) == 39 and not ot_bad and not ot_miss
               and all(sha(ORIG / f) == h for f, h in ORIG_EXPECT.items()))
    frs = []
    for name, d, ck, n in FROZEN:
        nn, bb, mm = scan_manifest(d / ck, d)
        frs.append({"name": name, "n": nn, "bad": bb[:3], "missing": mm[:3], "ok": nn == n and not bb and not mm})
    docs_bad = [f for f, h in DOCS_EXPECT.items() if sha(ROOT / f) != h]
    rec("original_frozen_docs_unchanged", orig_ok and all(x["ok"] for x in frs) and not docs_bad,
        "original run 261/261 + nested temporal 39/39; original manifest 1c785421…, index 5eec87e8…; frozen M3 449/449, prepared 11/11, M4-A 60/60, M4-B 139/139, 116B 13/13, audit_118 15/15, audit_117 14/14, audit_119 4/4+9/9, audit_120 16/16; docs/120 5cd9c60c…, 120A 11fcc584…, 119/118A/118/116/116B unchanged",
        {"orig": 261, "temporal": 39, "frozen": len(FROZEN), "docs": len(DOCS_EXPECT)},
        {"orig": [n_o, o_bad, o_miss], "temporal": [len(ot_entries), ot_bad, ot_miss], "frozen": frs, "docs_bad": docs_bad})

    # only docs/120B changed: previous docs hash superseded by new; other docs/REV/audit artifacts unchanged
    only_docs = (sha(DOCS) == NEW_DOCS and PREV_DOCS != NEW_DOCS and not docs_bad and not rev_bad and not bad_audit
                 and not orig_ok is False)
    rec("only_docs120b_changed", bool(only_docs and orig_ok and not docs_bad and not rev_bad and not bad_audit),
        "only docs/120B changed since the PASS audit (74f80748… → 4e2770e2…): REV root checksums/manifest/checksums_info/finalization and all substantive evidence hashes unchanged; original run/frozen baselines unchanged; other docs unchanged; original five audit artifacts unchanged; addendum adds only post_audit_* files",
        {"docs": [PREV_DOCS, NEW_DOCS], "changed_other": []},
        {"docs_changed": [PREV_DOCS, NEW_DOCS], "docs_bad": docs_bad, "rev_bad": rev_bad, "audit_bad": bad_audit, "orig_ok": orig_ok})

    summary = {k: sum(1 for r in RESULTS if r["status"] == k) for k in ("PASS", "FAIL")}
    elapsed = round(time.time() - t0, 3)
    log(f"\n== Addendum summary ==\nchecks: {summary}; elapsed={elapsed}s")
    out = {"addendum": "audit_120B final docs PASS-status binding", "generated_at": datetime.now().isoformat(timespec="seconds"),
           "elapsed_s": elapsed, "summary": summary, "checks": RESULTS,
           "hash_bindings": {"docs_120b": {"sha256": NEW_DOCS, "previous_sha256": PREV_DOCS, "lines": 251, "bytes": 28845, "links": 26, "broken": []},
                             "rev_checksums": REV_EXPECT["checksums.txt"], "rev_manifest": REV_EXPECT["run_manifest.json"],
                             "rev_checksums_info": REV_EXPECT["checksums_info.json"], "finalization_120b": REV_EXPECT["finalization_120b.json"],
                             "original_checksums": ORIG_EXPECT["checksums.txt"], "original_manifest": ORIG_EXPECT["run_manifest.json"]},
           "original_pass_artifacts_preserved": not bad_audit, "rev_and_frozen_unchanged": bool(rev_ok and orig_ok and not docs_bad),
           "prior_summary": {"PASS": 19, "FAIL": 0, "INFO": 1, "WARN": 0}, "prior_elapsed_s": 80.7}
    (AUD / "post_audit_verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [f"audit_120B targeted addendum — {datetime.now().isoformat(timespec='seconds')}", f"docs/120B {NEW_DOCS}", ""]
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r.get('expected')!r}")
            lines.append(f"       actual  ={r.get('actual')!r}")
    lines += ["", f"ADDENDUM SUMMARY PASS={summary['PASS']} FAIL={summary['FAIL']} elapsed={elapsed}s"]
    (AUD / "post_audit_targeted.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote post_audit_targeted.log, post_audit_verification.json; summary={summary}; elapsed={elapsed}s")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
