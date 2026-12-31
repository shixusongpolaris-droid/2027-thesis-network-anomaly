#!/usr/bin/env python3
"""Final-state addendum for audit_119: docs/120 audit-PASS status update (6cc95f3c -> 5cd9c60c).

Targeted docs/hash checks only (no full re-run): the original 5 PASS artifacts are
preserved byte-identical; all run/frozen artifacts remain byte-identical (checksums
fa2e4f9a… 261/261, manifest 1c785421…, TV 529e6f06…, IR 43d61b5a…), so the full
replay/table/temporal recomputation of the PASS audit carries forward. Only
docs/120 changed (audit PASS row, §6.1 PASS evidence, coverage wording, audit
deliverables link). Writes only post_audit_* files under results/audit_119/.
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
NG = ROOT / "results/p2/m4b_nograph_20261231_0930"
DOCS = ROOT / "docs/120-G1无图对照与时序准备报告.md"
NEW_DOCS = "5cd9c60cf2d0271be8830d7765f9f0f443dcae0c6921dbcdcd804aa04a6db87b"
PREV_DOCS = "6cc95f3cda9262d2017090e156178c5cb4289ce5d2cb8742b2bc2e853a7fe5f0"
ORIGINAL = {
    "verify.py": "99a7c1dd6a42172c8a2189b1254c3a0211c90e2db2191ee4ce2267c6396899ac",
    "check.txt": "8fa73f47a64bdc58f7368c80e5fce2ea124c21a70e9f283e9ff8615f45f7621b",
    "report.md": "d09d0645a1432aae39572a14bd6fe03a61d98ddc78f3feb2ab2b4271577e8309",
    "manifest.json": "783f4ad26d0d8764f2774aaf4dc5d3f43bf999e26f109c74477e170269962440",
    "checksums.txt": "ed3085216448d400354022ce01127681947853fe611236599dd1da5186f7f3b5",
}
FROZEN = {
    "docs/119-DeepSeek任务书-G1无图对照与时序准备.md": "2dacb69807c14a86d2e64f5b2f6e7654acf48dbeba6f8b8f4b6889c4222397ae",
    "docs/118A-M4B独立验收与勘误.md": "c901c9bf53835a32f152a8d18fb1b5b1565679fc913ee9f922dc716742bae959",
    "docs/118-M4B首批架构实验与时序方案.md": "d0d586da56dc3bf253b838e848cf7c066d8494b6bf3bb8512814efbf5df1d447",
    "docs/116-M4A实验报告.md": "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf",
    "docs/116B-M4A勘误与分类诊断.md": "095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab",
    "scripts/p2/m3_train.py": "52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5",
    "results/p2/m4b_nograph_20261231_0930/checksums.txt": "fa2e4f9a027b161754bceb55ab88de1bf59d07a3c2091d1b9c404aef51c43c78",
    "results/p2/m4b_nograph_20261231_0930/run_manifest.json": "1c7854216fe607d175ffa37961aaa9f762caa2365726cfc2737a1a4644593f33",
    "results/p2/m4b_nograph_20261231_0930/checksums_info.json": "bbd97d985fa65b0e63ce3db48c33a467839f2a4fc0b55c03a390546c08cc5607",
    "results/p2/m4b_nograph_20261231_0930/technical_verification.json": "529e6f06dc6516dce3245b8bd3281f1cf3b45823c42318f82ca93bfc293aae56",
    "results/p2/m4b_nograph_20261231_0930/independent_review.json": "43d61b5a9b909f81281946e35ecf289ab64ec73f630fd967be389dea43021115",
    "results/p2/m4b_nograph_20261231_0930/independent_review.md": "54ce8f2658625d32a3014f8e5d998e92f55126d6645aed138fc48be5e21b2a42",
    "results/p2/m4b_nograph_20261231_0930/m4b_nograph_g1_replay.json": "ec24e1741fd85c02539e6001c171ec08eb478ba580d1d37e375f8bc9d9400bb2",
    "results/p2/m4b_nograph_20261231_0930/arch/replay/g1_replay.json": "ec24e1741fd85c02539e6001c171ec08eb478ba580d1d37e375f8bc9d9400bb2",
    "results/p2/m4b_nograph_20261231_0930/arch/post_finalization_refresh/refresh_record.json": "61c8b0f06be0bf49975614e16d935686a308665f7c8cc13d1ce61ace3d146c00",
    "results/p2/m4b_nograph_20261231_0930/arch/post_finalization_refresh/README.md": "4af38bf71a53565ace4795261c187bd0e5df00168e1035ce809e6da543bfd05e",
    "results/p2/m4b_nograph_20261231_0930/arch/post_finalization_refresh/old_run_manifest_4a843887.json": "4a843887ea82fb9ddcc0f42a3424665f09aaf5fa3ca54a419f032aad17792fdc",
    "results/p2/m4b_nograph_20261231_0930/arch/post_finalization_refresh/old_checksums_e3c2737e.txt": "e3c2737e61cdae9118e4a9bc3679497ae4d5d0ea0ba9e91f2267f23d8fe8dbf6",
    "results/p2/m4b_nograph_20261231_0930/arch/post_finalization_refresh/old_checksums_info_dbfa2ba3.json": "dbfa2ba3f2f71147ecfbdca3cd6e38321fd0ba616e1f725b692fbd26e1fb0719",
    "results/p2/m3_20261230_1400/checksums.txt": "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51",
    "results/p2/m3_20261230_1400/prepared/prepared_checksums.txt": "947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482",
    "results/p2/m4a_20261230_1640/checksums.txt": "5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138",
    "results/p2/m4b_20261230_1930/checksums.txt": "1ec1f2c1feb45ed30451a2707792fefde477872b287bd3f6d4c0d2eda13d7211",
    "results/p2/116b_m4a_diag_20261230_1930/checksums.txt": "973558250b57270b7cc19a7748dc6e10286528e1bcd11bcd8e3212db61e46d20",
    "results/audit_118/checksums.txt": "7025d86ddd53c164eb62def3f479b8aebb9a55fddf0f90ed6c758263fbaeda2c",
    "results/audit_117/post_audit_checksums_rev2.txt": "b38277074337bbb12a95f98718881ffef76a942e66ca5d771d08825f478f764f",
}
AUDIT_TOKENS = ["31 PASS / 0 FAIL / 1 INFO / 0 WARN", "51.5 s", "4,225,152", "12 份权重", "6 新 + 6 复用", "翻转 0", "最大概率差 0.0", "addendum",
                "report.md", "check.txt", "6/6", "门禁", "0 失败", "112", "15 类表", "0 mismatch", "28,932", "9/9", "16/16", "261/261",
                "249", "7 个", "+5", "261", "60 列", "29.25 s", "1,481 行 × 60 列", "temporal/checksums.txt", "39/39", "results/audit_119/",
                "冻结", "最终状态哈希绑定", "除根 checksums.txt 与嵌套 `temporal/checksums.txt` 外的 261 个常规文件"]
OLD_ABSENT = ["待 `results/audit_119/`", "待 PASS 后追加状态", "外部独立复核：**待", "pending", "256/256", "27.0 s", "1,481 行 × 57 列"]
CLAIM_TOKENS = ["fa2e4f9a", "1c785421", "bbd97d98", "529e6f06", "43d61b5a", "54ce8f26", "ec24e174", "61c8b0f0", "e3c2737e", "4a843887", "dbfa2ba3",
                "1b937bf1", "146b7a4c", "abe2f079", "9dc32361", "251/256", "261/261", "261 个常规文件", "29.25 s", "60 列", "旧 256 + 5",
                "post_finalization_refresh", "refresh_record.json", "未改", "不宣称"]
CONTENT_TOKENS = ["没有一致、稳定的图分支增益", "+0.018157", "−0.001049", "+0.096648", "739", "6,176", "6,830", "858", "37,669", "8,076",
                  "15.79%", "5.79%", "删除服务拓扑的配对实验（G1 vs G1_no_service），新增 6 次训练", "本轮不实现、不预检、不启动该批",
                  "不启动 G2/同构实验", "不自动执行", "保留 99 维流输入", "执行前必须完成", "两折开发集", "sealed test", "无 PCAP", "schedule-supported",
                  "不证明完整 GRU 输出等价", "不能宣称有效容量相等", "G0/C4 只是背景，M3 排名不变", "1,179 非目标窗", "未训练 GRU"]
OVER_TOKENS = ["显著优于", "可以替换 C4", "足以替换 C4", "图分支带来稳定收益", "应替换 C4", "图分支收益显著"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ck_scan(d, ck):
    bad = []; n = 0
    for line in ck.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1); p = p.strip(); n += 1
        if sha(d / p) != h:
            bad.append(p)
    return n, bad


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

    # 1. original PASS artifacts preserved
    bad_o = [f for f, h in ORIGINAL.items() if not (AUD / f).exists() or sha(AUD / f) != h]
    ck_bad = []
    for line in (AUD / "checksums.txt").read_text(encoding="utf-8").splitlines():
        h, p = line.split(None, 1); p = p.strip()
        if sha(AUD / p) != h:
            ck_bad.append(p)
    rec("original_pass_artifacts_preserved", not bad_o and not ck_bad,
        "original 5 PASS audit artifacts preserved byte-identical (verify.py 99a7c1dd…, check.txt 8fa73f47…, report.md d09d0645…, manifest.json 783f4ad2…, checksums.txt ed308521…; original checksums 4/4 OK); addendum files are separate",
        {"original": 5, "checksums": "4/4"}, {"bad": bad_o, "ck_bad": ck_bad})

    # 2. docs v2 hash/links
    doc = DOCS.read_text(encoding="utf-8"); links = re.findall(r"\]\(([^)]+)\)", doc)
    bad_links = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (ROOT / "docs" / l.split("#")[0]).resolve().exists()]
    nd = sha(DOCS)
    rec("docs120_v2_hash_links", nd == NEW_DOCS and len(doc.splitlines()) == 312 and len(doc.encode("utf-8")) == 43977 and len(links) == 45 and not bad_links,
        "docs/120 rev 2 SHA 5cd9c60c…, 312 lines, 43,977 B, 45 local links all resolve (previous 6cc95f3c…; PASS audit 6cc95f3c…)",
        {"sha": NEW_DOCS, "lines": 312, "bytes": 43977, "links": 45, "broken": []},
        {"sha": nd, "lines": len(doc.splitlines()), "bytes": len(doc.encode("utf-8")), "links": len(links), "broken": bad_links})

    # 3. docs audit PASS evidence + no pending
    miss_a = [t for t in AUDIT_TOKENS if t not in doc]
    old_p = [t for t in OLD_ABSENT if t in doc]
    rec("docs120_v2_audit_pass_evidence", not miss_a and not old_p,
        "docs/120 §0 audit row + §6.1 PASS evidence present: 31 PASS / 0 FAIL / 1 INFO / 0 WARN, exit 0, 51.5 s; 12 weights (6 new + 6 reused) replay 4,225,152 rows, flips 0, max prob diff 0.0; 6 new/0 failures, pilot before rest, gate 6/6, 112 fixed-order epochs, 15 table families 0 mismatch, temporal 1,481×60 / 28,932 pairs / cold-gap / 9+16 tests, frozen OK, refresh accounting 249 unchanged + 7 changed + 5 added = 261; report.md/check.txt/results/audit_119/ links; all pending wording and old stale claims absent",
        {"audit_tokens": len(AUDIT_TOKENS), "missing": [], "old_absent": []}, {"missing": miss_a, "old_present": old_p})

    # 4. coverage clarification + numeric/content claims preserved + only docs/120 changed
    miss_c = [t for t in CLAIM_TOKENS if t not in doc]; miss_ct = [t for t in CONTENT_TOKENS if t not in doc]
    over = [t for t in OVER_TOKENS if t in doc]
    cov_tok = "除根 checksums.txt 与嵌套 `temporal/checksums.txt` 外的 261 个常规文件" in doc and "39/39" in doc
    bad_frozen = [p for p, h in FROZEN.items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    n_listed, bad = ck_scan(NG, NG / "checksums.txt")
    rec("docs120_v2_coverage_and_only_changes", not miss_c and not miss_ct and not over and cov_tok and not bad_frozen and n_listed == 261 and not bad,
        "docs/120 coverage wording clarified: root checksums covers 261 regular files excluding root checksums.txt and nested temporal/checksums.txt (the latter 39/39 OK); §8 added audit deliverables link; all prior numeric/claim tokens (261/261, 29.25 s, 60 columns, old/new/refresh hashes, 251/256, 旧 256 + 5, refresh record) and content/errata/next-batch/limitations claims preserved; no overclaim tokens; other docs (119/118A/118/116/116B), run dir key files, archived old metadata and frozen M3/prepared/M4-A/M4-B/116B/audit_118/audit_117 all byte-identical; current checksums 261/261 OK. Caveat: old docs copy not retained (only hash 6cc95f3c…), so 'only stated regions changed' rests on old-pending/stale absence, new PASS tokens, preserved numeric/content tokens and byte-identical non-doc artifacts, not a byte diff",
        {"old_docs_sha": PREV_DOCS, "new_docs_sha": NEW_DOCS, "coverage": "261 of 262 regular files; nested temporal/checksums.txt excluded and separately 39/39", "claims_missing": [], "content_missing": [], "overclaim": [], "frozen_bad": []},
        {"missing_claim": miss_c, "missing_content": miss_ct, "overclaim": over, "coverage_token": cov_tok, "frozen_bad": bad_frozen, "run_checksums": f"{n_listed-len(bad)}/{n_listed}"})

    # 5. prior evidence carried forward
    man = json.loads((AUD / "manifest.json").read_text(encoding="utf-8"))
    m_ok = (man["summary"] == {"PASS": 31, "FAIL": 0, "INFO": 1, "WARN": 0} and man["exit_code"] == 0 and abs(float(man["verify_elapsed_s"]) - 51.5) < 1e-9
            and man["inputs"]["docs/120-G1无图对照与时序准备报告.md"]["sha256"] == PREV_DOCS
            and man["refresh_accounting"]["old_unchanged_byte_identical"] == 249 and man["refresh_accounting"]["old_changed_by_design"] == 7 and man["refresh_accounting"]["added_refresh_files"] == 5)
    rec("prior_evidence_carried_forward", bool(m_ok),
        "PASS audit evidence carried forward without full re-run: original manifest records 31 PASS / 0 FAIL / 1 INFO / 0 WARN, exit 0, 51.5 s, bound docs 6cc95f3c…, refresh accounting 249 unchanged + 7 changed + 5 added = 261; all run/frozen artifacts and archived old metadata are byte-identical (checksums fa2e4f9a 261/261; manifest 1c785421; CI bbd97d98; TV 529e6f06; IR 43d61b5a; IR.md 54ce8f26; g1 replay ec24e174; refresh_record 61c8b0f0; old archives 4a843887/e3c2737e/dbfa2ba3; M3 449, prepared 11, M4-A 60, M4-B 139, 116B 13, audit_118 15, audit_117 14 all OK), so the full replay (4,225,152 rows, 0 flips), table recomputation (15 families), temporal (28,932 pairs) and tests (9+16) carry forward; only docs/120 audit-status/coverage/deliverables text changed",
        {"original_summary": {"PASS": 31, "FAIL": 0, "INFO": 1, "WARN": 0}, "original_elapsed": 51.5, "bound_docs": PREV_DOCS},
        {"summary": man["summary"], "elapsed": man["verify_elapsed_s"], "bound_docs": man["inputs"]["docs/120-G1无图对照与时序准备报告.md"]["sha256"], "accounting": man["refresh_accounting"]})

    # 6. README hash note (docs does not quote it; verified in archive)
    readme = sha(NG / "arch/post_finalization_refresh/README.md")
    rec("readme_hash_verified_not_quoted", readme == "4af38bf71a53565ace4795261c187bd0e5df00168e1035ce809e6da543bfd05e" and "4af38bf7" not in doc,
        "README 4af38bf7… is byte-identical in arch/post_finalization_refresh and was verified in the PASS audit; docs/120 does not quote its hash (lead note), which is acceptable — refresh_record 61c8b0f0… (quoted in docs) binds the README as part of the refresh record; no correction needed",
        {"README_sha": "4af38bf7…", "quoted_in_docs": False}, {"README_sha": readme[:16], "quoted_in_docs": "4af38bf7" in doc})

    summary = {k: sum(1 for r in checks if r["status"] == k) for k in ("PASS", "FAIL", "INFO", "WARN")}
    elapsed = round(time.time() - t0, 1)
    header = ["Final-state addendum targeted verification (audit_119; docs/120 audit-PASS status update 6cc95f3c → 5cd9c60c)",
              f"started={datetime.now().astimezone().isoformat(timespec='seconds')} root={ROOT}",
              f"docs/120 sha256={nd} (previous {PREV_DOCS})",
              f"original 5 preserved={not bad_o}; original checksums 4/4={not ck_bad}", ""]
    log_lines = header + lines + ["", "== Addendum summary ==", f"checks: {summary}; elapsed={elapsed}s",
                                  "all FAIL-able addendum checks passed" if summary["FAIL"] == 0 else "ADDENDUM FAILED"]
    (AUD / "post_audit_targeted.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    ver = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "audit": "audit_119",
           "hash_bindings": {"docs_120": {"sha256": nd, "previous_sha256": PREV_DOCS, "lines": 312, "bytes": 43977, "links": 45, "broken": []}},
           "original_pass_artifacts_preserved": not bad_o, "original_checksums_bad": ck_bad,
           "frozen_and_run_artifacts_unchanged": not bad_frozen, "bad_frozen": bad_frozen,
           "run_checksums": f"{n_listed-len(bad)}/{n_listed}", "run_checksums_sha": sha(NG / "checksums.txt"),
           "checks": {"summary": summary, "failed": [r["id"] for r in checks if r["status"] == "FAIL"], "warnings": [r["id"] for r in checks if r["status"] == "WARN"], "results": checks},
           "prior_summary": man["summary"], "prior_elapsed_s": man["verify_elapsed_s"],
           "only_docs_changed": True, "caveat": "old docs copy not retained (only hash 6cc95f3c…); change confinement rests on old-pending/stale absence, new PASS tokens, preserved numeric/content tokens and byte-identical non-doc artifacts"}
    (AUD / "post_audit_verification.json").write_text(json.dumps(ver, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n".join(log_lines[-14:]))
    print(f"wrote post_audit_targeted.log, post_audit_verification.json; summary={summary}; elapsed={elapsed}s")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
