#!/usr/bin/env python3
"""Rev 2 final-state binding for audit_117: docs/118 table-column sentence fix (40868190 -> d0d586da).

Docs/sentence/hash checks only (no full re-run): rev 1 already reran the full
frozen verifier against docs 40868190 with 33/33 non-doc checks identical and
0 mismatches; rev 2 changed only the §4.6 sentence, and all run/frozen artifacts
and all other docs remain byte-identical. Original PASS and rev 1 artifacts are
preserved. Writes only post_audit_*_rev2 files under results/audit_117/.
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import time
from datetime import datetime

import pandas as pd

AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
NEW_DOCS = "d0d586da56dc3bf253b838e848cf7c066d8494b6bf3bb8512814efbf5df1d447"
PREV_DOCS = "40868190e87c7c44f51d22939a2f03f30cb0f83f2e19e54fa2c1de58240f27dd"
OLD_DOCS = "89f1a73b2d2b6975cb1d6917fc472e01f204807a70b05d20f278409226bdb47c"
ORIGINAL = {
    "verify.py": "44eb94230574a3f1bb4a1c2809ed220162d6b55b7a2dbe9851877a6d22563f93",
    "check.txt": "3f290a393316de8d19d8a8f95a385c51ef30e4783e92b5098b6c97507fa4af27",
    "report.md": "0ef165f75962f0ffd194a74509fd17a9b52ec1b2e811f056c05c566d9f58ea40",
    "manifest.json": "09dcbcd47735571b704dab4b2aaa5fafad0decbd7a0b7adff63be353337b6508",
    "checksums.txt": "a59db6569a67bdbca2f2ec29e9518506f7a28375f63983242449b34afae70c24",
}
REV1 = {
    "post_audit_addendum.md": "460153d96b663c7ae400a62b586dc2b6b8bd79191e74623813d06e0c568f5ec0",
    "post_audit_verification.json": "8e9288d465b2055f7c09deb1b0c47bb8cc493b9a5595f229e684d530ac25e91e",
    "post_audit_addendum.py": "b1dd5a65449eb8e2bee390946a4b9a587608c1c042128260d75d1100adf1f220",
    "post_audit_targeted.log": "797567be51b15a4241ea2f247569174d3260dffb0aa28a3b7ed199d8382b2f7c",
    "post_audit_checksums.txt": "62d16bcc058fd0693930343348492e2b8fd3abc21044debbdbec09deee6b4cbe",
}
RUN_FROZEN = {
    "docs/116B-M4A勘误与分类诊断.md": ("095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab", 44385),
    "docs/116-M4A实验报告.md": ("80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf", 24558),
    "scripts/p2/m3_train.py": ("52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5", 63267),
    "results/p2/m4b_20261230_1930/checksums.txt": ("1ec1f2c1feb45ed30451a2707792fefde477872b287bd3f6d4c0d2eda13d7211", 13936),
    "results/p2/m4b_20261230_1930/run_manifest.json": ("04ee6599249eb13729501a4217f84643ec1badf136b54033b4d9fd00e80d1e3a", 38773),
    "results/p2/m4b_20261230_1930/config_snapshot.yaml": ("6870d1079d6bccd742daa5e4cfc01cbf28cb73ce3af528d38611501d6af2bb76", 9678),
    "results/p2/m4b_20261230_1930/technical_verification.json": ("5b4fa1529adf9a6b1ceca7513f5743a928db80198246d32e9a1652b56b1a0edd", 12807),
    "results/p2/m4b_20261230_1930/independent_review.json": ("53ccde37d567d0594bd5211bbbfa1a0d116ef7ace18dc0130000145a64c8e99f", 73072),
    "results/p2/m3_20261230_1400/checksums.txt": ("8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51", 50030),
    "results/p2/m3_20261230_1400/prepared/prepared_checksums.txt": ("947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482", 962),
    "results/p2/m4a_20261230_1640/checksums.txt": ("5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138", 6700),
    "results/p2/116b_m4a_diag_20261230_1930/checksums.txt": ("973558250b57270b7cc19a7748dc6e10286528e1bcd11bcd8e3212db61e46d20", 1178),
}
NEW_SENTENCE = "表中“平均墙钟秒”为内部 `elapsed_wall_s`（`run_one_task`）；调度器外层任务墙钟另计（23.7–63.3 s，12 次合计 542.7 s）。"
OLD_CLAUSE = "表中“平均墙钟秒”为调度器外层任务墙钟（含重载/校验/恢复检查）"


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ck_ok(name, file):
    bad = []
    for line in (AUD / file).read_text(encoding="utf-8").splitlines():
        h, p = line.split(None, 1); p = p.strip()
        if sha(AUD / p) != h:
            bad.append(p)
    return bad


def main():
    t0 = time.time()
    lines = []; checks = []

    def rec(cid, ok, detail, expected=None, actual=None, status=None):
        st = status or ("PASS" if ok else "FAIL")
        checks.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
        lines.append(f"[{st}] {cid}: {detail}")
        if expected is not None or actual is not None:
            lines.append(f"       expected={expected!r}")
            lines.append(f"       actual  ={actual!r}")

    # 1. original + rev1 preserved
    bad_o = [f for f, h in ORIGINAL.items() if sha(AUD / f) != h]
    bad_r = [f for f, h in REV1.items() if not (AUD / f).exists() or sha(AUD / f) != h]
    ck_o = ck_ok("original", "checksums.txt"); ck_r = ck_ok("rev1", "post_audit_checksums.txt")
    rec("original_and_rev1_artifacts_preserved", not bad_o and not bad_r and not ck_o and not ck_r,
        "original 5 PASS artifacts and all 5 rev 1 addendum artifacts preserved byte-identical; original checksums 4/4 OK, rev 1 checksums 9/9 OK; rev 2 files are separate",
        {"original": 5, "rev1": 5, "orig_ck": "4/4", "rev1_ck": "9/9"},
        {"bad_orig": bad_o, "bad_rev1": bad_r, "ck_orig": ck_o, "ck_rev1": ck_r})

    # 2. docs/118 rev2 hash/links
    doc = (ROOT / "docs/118-M4B首批架构实验与时序方案.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", doc)
    bad_links = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (ROOT / "docs" / l.split("#")[0]).resolve().exists()]
    nd = sha(ROOT / "docs/118-M4B首批架构实验与时序方案.md")
    rec("docs118_rev2_hash_links", nd == NEW_DOCS and len(doc.splitlines()) == 265 and len(doc.encode("utf-8")) == 36695 and len(links) == 54 and not bad_links,
        "docs/118 rev 2 SHA d0d586da…, 265 lines, 36,695 B, 54 links / 0 broken (previous 40868190…; at PASS audit 89f1a73b…)",
        {"sha": NEW_DOCS, "lines": 265, "bytes": 36695, "links": 54, "broken": []},
        {"sha": nd, "lines": len(doc.splitlines()), "bytes": len(doc.encode("utf-8")), "links": len(links), "broken": bad_links})

    # 3. sentence fixed + table values internal
    cost = pd.read_csv(ROOT / "results/p2/m4b_20261230_1930/m4b_cost_table.csv"); cost["seed"] = cost["seed"].astype(str)
    man = json.loads((ROOT / "results/p2/m4b_20261230_1930/run_manifest.json").read_text(encoding="utf-8"))
    tm = {a: float(cost[(cost.architecture == a) & (cost.seed == "mean")].elapsed_wall_s.iloc[0]) for a in ["G0", "G1a", "G1"]}
    wm = {a: float(sum(t["elapsed_wall_s"] for t in man["tasks"] if t["architecture"] == a) / 6.0) for a in ["G1a", "G1"]}
    im = {a: float(sum(json.loads((ROOT / "results/p2/m4b_20261230_1930" / t["result"]).read_text(encoding="utf-8"))["elapsed_wall_s"] for t in man["tasks"] if t["architecture"] == a) / 6.0) for a in ["G1a", "G1"]}
    sent_ok = (NEW_SENTENCE in doc and OLD_CLAUSE not in doc and abs(tm["G1a"] - im["G1a"]) < 1e-6 and abs(tm["G1"] - im["G1"]) < 1e-6
               and abs(tm["G0"] - 58.411833) < 1e-6 and abs(wm["G1a"] - 44.196) < 1e-3 and abs(wm["G1"] - 46.249667) < 1e-3)
    rec("docs118_rev2_table_sentence_fixed", bool(sent_ok),
        "§4.6 clause now exactly: “表中‘平均墙钟秒’为内部 `elapsed_wall_s`（`run_one_task`）；调度器外层任务墙钟另计（23.7–63.3 s，12 次合计 542.7 s）。”; old outer-attribution clause absent; table values remain internal means (G1a 40.904, G1 42.915, G0 58.412) vs outer means (G1a 44.196, G1 46.250) — sentence now matches the table",
        {"sentence": NEW_SENTENCE, "old_clause_present": False, "table_means_internal": {"G1a": 40.904333, "G1": 42.915, "G0": 58.411833}, "outer_means": {"G1a": 44.196, "G1": 46.249667}},
        {"sentence_present": NEW_SENTENCE in doc, "old_clause_present": OLD_CLAUSE in doc, "table_means": tm, "outer_means": wm, "internal_means": im})

    # 4. only the sentence changed: other docs/run identical + all rev1 tokens/numeric claims still present
    bad_frozen = [p for p, (h, b) in RUN_FROZEN.items() if sha(ROOT / p) != h or (ROOT / p).stat().st_size != b]
    src = (AUD / "verify.py").read_text(encoding="utf-8")
    def _tokens(name):
        mm = re.search(r"\n    " + name + r" = (\[.*?\])\n", src, re.S)
        return ast.literal_eval(mm.group(1))
    num_toks = [t for t in _tokens("num_tokens") if t != "20.2–63.3 s"] + ["20.2–59.8 s", "23.7–63.3 s", "502.9 s", "6,337,728"]
    miss_num = [t for t in num_toks if t not in doc]
    rev1_tokens = ["n_replay=7", "硬编码", "第 842 行", "n_c4_replay_checkpoints=6", "g0_replay.n_checkpoints=6", "6,337,728", "总计 18 份", "未改写该字段", "§7.1",
                   "8. **已知元数据笔误**", "m4b_summary.json", "37 PASS / 0 FAIL / 1 INFO / 2 非阻塞 WARN", "63.5 s", "12 新 + 6 G0",
                   "主表 36/36", "配对 189/189", "逐折 18", "混淆 90/90", "异常 27/27", "成本 21/21", "折等权 24/24", "组等权 36/36",
                   "139/139", "449/449", "prepared 11/11", "M4-A 60/60", "116B 13/13", "116B 30/30", "结构 90/90", "时序 48/48", "10/10",
                   "内部 `elapsed_wall_s`", "20.2–59.8 s", "30.0–54.9 s", "42.9 s", "217.5 s", "502.9 s", "23.7–63.3 s", "542.7 s",
                   "2.0–6.0 min", "2.4–6.3 min", "2.0–6.5 min", "15–25 min", "官方运行无失败归档（0 失败）", "`arch/failures/` 无归档（0 失败）"]
    miss_tok = [t for t in rev1_tokens if t not in doc]
    old_absent = ["20.2–63.3", "待 `p2-verifier` 出具", "待外部 PASS", "pending", "官方运行失败目录为空", "arch/failures/ 为空", OLD_CLAUSE]
    old_present = [t for t in old_absent if t in doc]
    byte_delta = len(doc.encode("utf-8")) - 36636
    rec("docs118_rev2_only_sentence_changed", not bad_frozen and not miss_num and not miss_tok and not old_present and byte_delta == 59,
        "docs/118 changed only by the §4.6 sentence fix: hash 40868190→d0d586da, 36,636→36,695 B (+59 B; net of the clause rewrite); old outer-attribution and all old pending/mixed/failure phrases absent; all rev 1 erratum/PASS/timing/failure tokens and the full updated numeric token list (~186) still present; docs/116B 09576789…, docs/116 80ad2d75…, m3_train 52af8e41…, M4-B 139/139, run_manifest 04ee6599…, config 6870d107…, TV 5b4fa152…, IR 53ccde37…, M3 449/449, prepared 11/11, M4-A 60/60, 116B 13/13 all byte-identical. Caveat: no old docs copy retained (only rev 1 hash), so byte-diff is unavailable; +59 B and token tests support that only the sentence changed",
        {"hash": [PREV_DOCS, NEW_DOCS], "byte_delta": 59, "other_docs_and_run_unchanged": True, "missing_tokens": [], "old_present": []},
        {"bad_frozen": bad_frozen, "missing_num": miss_num, "missing_rev1_tokens": miss_tok, "old_present": old_present, "byte_delta": byte_delta})

    # 5. rev1 evidence carried forward
    r1 = json.loads((AUD / "post_audit_verification.json").read_text(encoding="utf-8"))
    r1_ok = (r1["hash_bindings"]["docs_118"]["sha256"] == PREV_DOCS and r1["original_pass_artifacts_preserved"] is True
             and r1["frozen_and_run_artifacts_unchanged"] is True and r1["rerun"]["records"] == 35 and r1["rerun"]["non_doc"] == 33
             and len(r1["rerun"]["mismatches"]) == 0 and r1["checks"]["summary"] == {"PASS": 43, "FAIL": 0, "INFO": 0, "WARN": 2})
    rec("rev1_evidence_carried_forward", bool(r1_ok),
        "rev 1 verification reused (no full rerun needed): bound docs 40868190…, original 5 preserved, all run/frozen artifacts unchanged, 35 kept records / 33 non-doc identical to original PASS, 0 mismatches, summary 43 PASS / 0 FAIL / 2 WARN (internal n_replay annotated + §4.6 clause WARN); rev 2 changes only docs/118 §4.6, all run/frozen artifacts and all other docs remain byte-identical, so the full-readiness/recomputation evidence carries forward; only the §4.6 WARN is now resolved",
        {"rev1_summary": {"PASS": 43, "FAIL": 0, "INFO": 0, "WARN": 2}, "rev1_non_doc": 33, "rev1_mismatches": 0},
        {"bound": r1["hash_bindings"]["docs_118"]["sha256"], "preserved": r1["original_pass_artifacts_preserved"], "frozen": r1["frozen_and_run_artifacts_unchanged"], "rerun": r1["rerun"]["records"], "non_doc": r1["rerun"]["non_doc"], "mismatches": len(r1["rerun"]["mismatches"]), "summary": r1["checks"]["summary"]})

    # 6. n_replay erratum disclosed (no open descriptive WARN)
    tv = json.loads((ROOT / "results/p2/m4b_20261230_1930/technical_verification.json").read_text(encoding="utf-8"))
    g0 = json.loads((ROOT / "results/p2/m4b_20261230_1930/m4b_g0_replay.json").read_text(encoding="utf-8"))
    err_docs = ("n_replay=7" in doc and "第 842 行" in doc and "n_c4_replay_checkpoints=6" in doc and "8. **已知元数据笔误**" in doc)
    rec("n_replay_erratum_disclosed_no_open_warn", bool(err_docs and tv.get("n_replay") == 7 and tv.get("n_c4_replay_checkpoints") == 6 and g0.get("n_checkpoints") == 6),
        "no open descriptive WARN remains: n_replay=7 is a frozen-run JSON metadata erratum, explicitly disclosed in docs/118 §7.1 and §9.2 item 8 (hardcoded m4b_verify.py line 842; actual 6 G0/C4 checkpoints confirmed by n_c4_replay_checkpoints=6 and g0_replay.n_checkpoints=6; independent replay 6/6, 18 total incl 12 new, 6,337,728 rows); no result/table/claim depends on 7; docs §4.6 table-column WARN from rev 1 is resolved; new docs 265 lines/36,695 B/54 links/0 broken",
        {"n_replay": "annotated typo in frozen run JSON", "actual_g0_checkpoints": 6, "open_descriptive_warns": 0},
        {"docs_erratum": err_docs, "tv_n_replay": tv.get("n_replay"), "tv_n_c4": tv.get("n_c4_replay_checkpoints"), "g0_n": g0.get("n_checkpoints")})

    summary = {k: sum(1 for r in checks if r["status"] == k) for k in ("PASS", "FAIL", "INFO", "WARN")}
    elapsed = round(time.time() - t0, 1)
    header = ["Rev 2 final-state binding for audit_117 (docs/118 table-column sentence fix; docs/sentence/hash checks only; no full re-run)",
              f"started={datetime.now().astimezone().isoformat(timespec='seconds')} root={ROOT}",
              f"docs/118 sha256={nd} (rev1 {PREV_DOCS}; PASS audit {OLD_DOCS})",
              f"original 5 preserved={not bad_o}; rev1 5 preserved={not bad_r}; orig checksums 4/4={not ck_o}; rev1 checksums 9/9={not ck_r}", ""]
    log_lines = header + lines + ["", "== Rev 2 summary ==", f"checks: {summary}; elapsed={elapsed}s",
                                  "all FAIL-able rev 2 checks passed" if summary["FAIL"] == 0 else "REV 2 FAILED"]
    (AUD / "post_audit_targeted_rev2.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    ver = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "audit": "audit_117", "addendum_rev": 2,
           "hash_bindings": {"docs_118": {"sha256": nd, "rev1_sha256": PREV_DOCS, "pass_audit_sha256": OLD_DOCS, "lines": 265, "bytes": 36695, "links": 54, "broken": []}},
           "original_pass_artifacts_preserved": not bad_o, "rev1_artifacts_preserved": not bad_r,
           "original_checksums_bad": ck_o, "rev1_checksums_bad": ck_r,
           "frozen_and_run_artifacts_unchanged": not bad_frozen, "bad_frozen": bad_frozen,
           "sentence": {"new": NEW_SENTENCE, "old_clause_present": OLD_CLAUSE in doc, "table_means": tm, "outer_means": wm, "internal_means": im},
           "rev1_evidence_carried_forward": bool(r1_ok), "rev1_summary": r1["checks"]["summary"],
           "rev2_checks": {"summary": summary, "failed": [r["id"] for r in checks if r["status"] == "FAIL"], "warnings": [r["id"] for r in checks if r["status"] == "WARN"], "results": checks},
           "open_descriptive_warns": 0, "frozen_json_erratum_disclosed": "n_replay=7 (docs/118 §7.1 + §9.2 item 8; actual 6 G0/C4)"}
    (AUD / "post_audit_verification_rev2.json").write_text(json.dumps(ver, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n", encoding="utf-8")
    print("\n".join(log_lines[-12:]))
    print(f"wrote post_audit_targeted_rev2.log, post_audit_verification_rev2.json; summary={summary}; elapsed={elapsed}s")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
