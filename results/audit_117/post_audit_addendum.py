#!/usr/bin/env python3
"""Final-state addendum for audit_117: docs/118 audit-status + WARN corrections (89f1a73b -> 40868190).

Original 5 PASS audit artifacts are preserved byte-identical. The frozen
verify.py is imported read-only with DOCS118_SHA overridden to the new hash;
all non-doc sections are rerun and compared to the original PASS check.txt.
Only the three docs-state records are replaced by final-state checks.
Writes only post_audit_* files under results/audit_117/.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import pathlib
import re
import time
from datetime import datetime

import pandas as pd

AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
NEW_DOCS = "40868190e87c7c44f51d22939a2f03f30cb0f83f2e19e54fa2c1de58240f27dd"
OLD_DOCS = "89f1a73b2d2b6975cb1d6917fc472e01f204807a70b05d20f278409226bdb47c"
ORIGINAL = {
    "verify.py": "44eb94230574a3f1bb4a1c2809ed220162d6b55b7a2dbe9851877a6d22563f93",
    "check.txt": "3f290a393316de8d19d8a8f95a385c51ef30e4783e92b5098b6c97507fa4af27",
    "report.md": "0ef165f75962f0ffd194a74509fd17a9b52ec1b2e811f056c05c566d9f58ea40",
    "manifest.json": "09dcbcd47735571b704dab4b2aaa5fafad0decbd7a0b7adff63be353337b6508",
    "checksums.txt": "a59db6569a67bdbca2f2ec29e9518506f7a28375f63983242449b34afae70c24",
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
    "results/p2/116b_m4a_diag_20261230_1930/verification.json": ("a64b428e8a5e476ceecf40bee9ad2aac1442ac3689d0859e96eb4fc284e957a5", 22657),
}
DROP = {"docs118_hash_links", "docs118_timing_precision", "docs118_audit_pending_expected",
        "docs118_numbers_consistency", "docs118_limitations_no_overclaim"}


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checksum_scan(d: pathlib.Path, ck: pathlib.Path):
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
    lines = []
    checks = []

    def rec(cid, ok, detail, expected=None, actual=None, status=None):
        st = status if status is not None else ("PASS" if ok else "FAIL")
        checks.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
        lines.append(f"[{st}] {cid}: {detail}")
        if expected is not None or actual is not None:
            lines.append(f"       expected={expected!r}")
            lines.append(f"       actual  ={actual!r}")

    # 1. original artifacts preserved
    orig_bad = [f for f, h in ORIGINAL.items() if not (AUD / f).exists() or sha(AUD / f) != h]
    ck_bad = []
    for line in (AUD / "checksums.txt").read_text(encoding="utf-8").splitlines():
        h, p = line.split(None, 1); p = p.strip()
        if sha(AUD / p) != h:
            ck_bad.append(p)
    rec("original_pass_artifacts_preserved", not orig_bad and not ck_bad,
        "original 5 PASS audit artifacts preserved byte-identical (verify.py 44eb9423…, check.txt 3f290a39…, report.md 0ef165f7…, manifest.json 09dcbcd4…, checksums.txt a59db656…; original checksums 4/4 OK); addendum files are separate",
        {"original": 5, "checksums": "4/4"}, {"bad": orig_bad, "ck_bad": ck_bad})

    # 2. docs/118 v2 hash/links
    doc = (ROOT / "docs/118-M4B首批架构实验与时序方案.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", doc)
    bad_links = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (ROOT / "docs" / l.split("#")[0]).resolve().exists()]
    nd = sha(ROOT / "docs/118-M4B首批架构实验与时序方案.md")
    rec("docs118_v2_hash_links", nd == NEW_DOCS and len(doc.splitlines()) == 265 and len(doc.encode("utf-8")) == 36636 and len(links) == 54 and not bad_links,
        "docs/118 new SHA 40868190…, 265 lines, 36,636 B, 54 links / 0 broken (previous 89f1a73b…)",
        {"sha": NEW_DOCS, "lines": 265, "bytes": 36636, "links": 54, "broken": []},
        {"sha": nd, "lines": len(doc.splitlines()), "bytes": len(doc.encode("utf-8")), "links": len(links), "broken": bad_links})

    # 3. only docs/118 changed; run/frozen unchanged
    bad_frozen = []
    for p, (h, b) in RUN_FROZEN.items():
        q = ROOT / p
        if not q.exists() or sha(q) != h or q.stat().st_size != b:
            bad_frozen.append(p)
    run_ok = {}
    for d, f, exp_n, exp_sha in [
        ("results/p2/m4b_20261230_1930", "checksums.txt", 139, "1ec1f2c1feb45ed30451a2707792fefde477872b287bd3f6d4c0d2eda13d7211"),
        ("results/p2/m3_20261230_1400", "checksums.txt", 449, "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51"),
        ("results/p2/m3_20261230_1400/prepared", "prepared_checksums.txt", 11, "947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482"),
        ("results/p2/m4a_20261230_1640", "checksums.txt", 60, "5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138"),
        ("results/p2/116b_m4a_diag_20261230_1930", "checksums.txt", 13, "973558250b57270b7cc19a7748dc6e10286528e1bcd11bcd8e3212db61e46d20"),
    ]:
        dd = ROOT / d; n, bad = checksum_scan(dd, dd / f)
        run_ok[d] = {"n": n, "bad": bad, "sha_ok": sha(dd / f) == exp_sha, "n_ok": n == exp_n}
    frozen_ok = (not bad_frozen and all(v["sha_ok"] and v["n_ok"] and not v["bad"] for v in run_ok.values())
                 and sha(ROOT / "docs/118-M4B首批架构实验与时序方案.md") == NEW_DOCS)
    rec("frozen_and_run_artifacts_unchanged", bool(frozen_ok),
        "only docs/118 changed: docs/116B 09576789…, docs/116 80ad2d75…, m3_train 52af8e41…, M4-B 139/139 (1ec1f2c1…), run_manifest 04ee6599…, config 6870d107…, TV 5b4fa152…, IR 53ccde37…, M3 449/449 (8863527d…), prepared 11/11 (947d3886…), M4-A 60/60 (5dd41d91…), 116B 13/13 (97355825…) and 116B verification a64b428e… all byte-identical; no run artifact changed during the docs update",
        {"bad": []}, {"bad_frozen": bad_frozen, "run": {k: {"n": v["n"], "sha_ok": v["sha_ok"], "n_ok": v["n_ok"]} for k, v in run_ok.items()}})

    # 4. rerun frozen verifier with new docs hash (read-only import; results held in memory)
    spec = importlib.util.spec_from_file_location("audit117_verify_frozen", AUD / "verify.py")
    V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
    V.DOCS118_SHA = NEW_DOCS
    V.RESULTS.clear()
    integ = V.section_integrity()
    data, views, c4 = V.build_all_views()
    tech = V.section_technical(integ, data, views)
    scoring = V.section_scoring(integ, data)
    V.section_structure()
    V.section_temporal(integ, views)
    V.section_116b(integ, data)
    V.section_docs118(integ, data, tech, scoring)
    rerun = list(V.RESULTS)

    orig = {}
    for line in (AUD / "check.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\[(PASS|WARN|INFO|FAIL)\] ([a-z0-9_]+): (.*)$", line)
        if m:
            orig[m.group(2)] = (m.group(1), m.group(3))
    kept = []; dropped = []
    for r in rerun:
        if r["id"] in DROP:
            dropped.append(r)
        else:
            kept.append(r)
    # compare all non-doc checks + kept docs checks to original
    mism = []
    for r in kept:
        if orig.get(r["id"]) != (r["status"], r["detail"]):
            mism.append({"id": r["id"], "original": orig.get(r["id"]), "rerun": (r["status"], r["detail"])})
    non_doc_n = sum(1 for r in kept if not r["id"].startswith("docs118_"))
    docs_kept = [r["id"] for r in kept if r["id"].startswith("docs118_")]
    rec("rerun_checks_identical", not mism and len(kept) == 35 and non_doc_n == 33 and docs_kept == ["docs118_first_screen", "docs118_unique_run_recoverable"],
        "full frozen-verifier rerun against docs/118 40868190…: all 33 non-doc checks (technical, replay, scoring, structure, temporal, 116B) identical to original PASS; docs first-screen and unique-run/recoverable still PASS; 5 docs-state records (old-hash check, timing WARN, pending INFO, numeric tokens containing the old mixed range, limitations tokens containing the old pending phrase) replaced by final-state checks; 0 real mismatches",
        {"rerun_records": 35, "non_doc": 33, "mismatches": []}, {"kept": len(kept), "mismatches": mism[:8], "docs_kept": docs_kept})

    # 5. erratum and failure wording
    erratum_tokens = ["n_replay=7", "硬编码", "第 842 行", "n_c4_replay_checkpoints=6", "g0_replay.n_checkpoints=6",
                      "6,337,728", "总计 18 份", "未改写该字段", "§7.1", "8. **已知元数据笔误**", "m4b_summary.json",
                      "官方运行无失败归档（0 失败）", "`arch/failures/` 无归档（0 失败）"]
    old_absent = ["20.2–63.3", "待 `p2-verifier` 出具", "待外部 PASS", "pending", "官方运行失败目录为空", "arch/failures/ 为空"]
    miss_e = [t for t in erratum_tokens if t not in doc]
    old_e = [t for t in old_absent if t in doc]
    rec("docs118_v2_erratum_and_wording", not miss_e and not old_e,
        "docs/118 now contains the explicit n_replay=7 erratum (§7.1 + §9.2 item 8: hardcoded label typo at m4b_verify.py line 842; same JSON n_c4=6, g0 n_checkpoints=6, 6 actual G0/C4 + 12 new = 18, 6,337,728 rows; run dir not rewritten to preserve checksums); failure wording changed to '官方运行无失败归档（0 失败）' / '`arch/failures/` 无归档（0 失败）'; old pending/mixed wording absent",
        {"tokens": len(erratum_tokens), "missing": [], "old_absent": []}, {"missing": miss_e, "old_present": old_e})

    # 6. audit PASS status in §9.1
    pass_tokens = ["外部独立复核（`p2-verifier`，`results/audit_117/`）：**PASS（37 PASS / 0 FAIL / 1 INFO / 2 非阻塞 WARN）**",
                   "63.5 s", "6,337,728", "12 新 + 6 G0", "最大概率差 0.0", "翻转 0", "键/标签不匹配 0",
                   "主表 36/36", "配对 189/189", "逐折 18", "混淆 90/90", "异常 27/27", "成本 21/21", "折等权 24/24", "组等权 36/36",
                   "139/139", "449/449", "prepared 11/11", "M4-A 60/60", "116B 13/13", "116B 30/30", "结构 90/90", "时序 48/48", "10/10",
                   "两项 WARN 已分别", "addendum"]
    miss_p = [t for t in pass_tokens if t not in doc]
    old_p = [t for t in ["待 `p2-verifier` 出具", "待外部 PASS 后再追加状态", "外部独立复核：**待"] if t in doc]
    rec("docs118_v2_audit_pass_status", not miss_p and not old_p,
        "docs/118 §9.1 now records external audit PASS (37 PASS / 0 FAIL / 1 INFO / 2 non-blocking WARN, exit 0, 63.5 s), full replay 6,337,728 rows (12 new + 6 G0) with 0.0/0/0, all table recomputations, M4-B 139/139, M3 449/449, prepared 11/11, M4-A 60/60, 116B 13/13 and 30/30, structure 90/90, temporal 48/48 and 10/10, both WARNs annotated, final binding in addendum; no pending wording remains",
        {"tokens": len(pass_tokens), "missing": [], "old_pending": []}, {"missing": miss_p, "old_pending": old_p})

    # 7. timing separation + table-column attribution check
    timing_tokens = ["内部 `elapsed_wall_s`", "20.2–59.8 s", "30.0–54.9 s", "42.9 s", "217.5 s", "502.9 s", "23.7–63.3 s", "542.7 s",
                     "230.6 s + 其余 8 次 312.1 s", "2.0–6.0 min", "2.4–6.3 min", "2.0–6.5 min", "15–25 min", "均值约 4.3 min 按 G1 内部均值 ×6"]
    miss_t = [t for t in timing_tokens if t not in doc]
    old_t = "20.2–63.3" in doc
    cost = pd.read_csv(ROOT / "results/p2/m4b_20261230_1930/m4b_cost_table.csv"); cost["seed"] = cost["seed"].astype(str)
    man = json.loads((ROOT / "results/p2/m4b_20261230_1930/run_manifest.json").read_text(encoding="utf-8"))
    table_means = {a: float(cost[(cost.architecture == a) & (cost.seed == "mean")].elapsed_wall_s.iloc[0]) for a in ["G0", "G1a", "G1"]}
    wrapper_means = {a: float(sum(t["elapsed_wall_s"] for t in man["tasks"] if t["architecture"] == a) / 6.0) for a in ["G1a", "G1"]}
    internal_means = {a: float(sum(json.loads((ROOT / "results/p2/m4b_20261230_1930" / t["result"]).read_text(encoding="utf-8"))["elapsed_wall_s"] for t in man["tasks"] if t["architecture"] == a) / 6.0) for a in ["G1a", "G1"]}
    mislabel_sentence = "表中“平均墙钟秒”为调度器外层任务墙钟（含重载/校验/恢复检查）" in doc
    table_is_internal = (abs(table_means["G1a"] - 40.904333) < 1e-5 and abs(table_means["G1"] - 42.915) < 1e-5 and abs(table_means["G0"] - 58.411833) < 1e-5
                         and abs(wrapper_means["G1a"] - 44.196) < 1e-3 and abs(wrapper_means["G1"] - 46.249667) < 1e-3)
    mislabel = bool(mislabel_sentence and table_is_internal)
    rec("docs118_v2_timing_separation", not miss_t and not old_t and not mislabel,
        ("WARN: the timer separation is now correct in §0/§3.3/§8 (internal 20.2–59.8 s, G1 30.0–54.9 s mean 42.9 s, pilot internal 217.5 s, 12-task internal 502.9 s; outer scheduler wall 23.7–63.3 s, pilot 230.6 + remaining 312.1 = 542.7 s; 6-run 2.0–6.5 min conservative = internal 2.0–6.0 / outer 2.4–6.3; mean ~4.3 from G1 internal; 15–25 min unchanged; old '20.2–63.3' absent). BUT §4.6 now says '表中“平均墙钟秒”为调度器外层任务墙钟（含重载/校验/恢复检查）', while the table's 平均墙钟秒 values 40.90/42.91/58.41 are the INTERNAL elapsed_wall_s means (G1a internal 40.904 vs outer 44.196; G1 internal 42.915 vs outer 46.250; G0 58.412 is frozen M3 internal; cost_table timing_scope says run_one_task, and m4b_task_status is the outer source). Please fix that one sentence to '表中“平均墙钟秒”为内部 elapsed_wall_s（run_one_task）；调度器外层任务墙钟另计（23.7–63.3 s，12 次合计 542.7 s）'. No table/value/result change; only the column attribution sentence."),
        {"internal_range": [20.2, 59.8], "outer_range": [23.7, 63.3], "table_means": {"G0": 58.411833, "G1a": 40.904333, "G1": 42.915}, "outer_means": {"G1a": 44.196, "G1": 46.249667}, "table_is_internal": True, "doc_sentence": "table mean wall = outer scheduler wall (inaccurate)"},
        {"missing_tokens": miss_t, "old_range_present": old_t, "mislabel_sentence": mislabel_sentence, "table_means": table_means, "wrapper_means": wrapper_means, "internal_means": internal_means},
        status="WARN" if (mislabel or miss_t or old_t) else "PASS")

    # 7b. numeric claims re-checked with the timer-range tokens updated to the new separated ranges
    src_txt = (AUD / "verify.py").read_text(encoding="utf-8")
    def _tokens(name):
        mm = re.search(r"\n    " + name + r" = (\[.*?\])\n", src_txt, re.S)
        return ast.literal_eval(mm.group(1))
    num_toks = [t for t in _tokens("num_tokens") if t != "20.2–63.3 s"] + ["20.2–59.8 s", "23.7–63.3 s", "502.9 s", "6,337,728"]
    miss_num = [t for t in num_toks if t not in doc]
    core_ok = (abs(scoring["main_means"]["G0"] - 0.844029336) < 1e-6 and abs(scoring["main_means"]["G1a"] - 0.694178614) < 1e-6
               and abs(scoring["main_means"]["G1"] - 0.820873) < 1e-6 and not mism)
    rec("docs118_v2_numbers_consistency", not miss_num and core_ok,
        "docs/118 numeric claims still pass: original ~186-token list re-checked with the obsolete '20.2–63.3 s' token replaced by the new separated ranges/totals ('20.2–59.8 s', '23.7–63.3 s', '502.9 s', '6,337,728') — all tokens present; full scoring/structure/temporal/116B recomputation rerun gives 0 mismatches; main means 0.844029 / 0.694179 / 0.820873 unchanged; no numeric/table/result changed",
        {"tokens_checked": len(num_toks), "missing": [], "core_values": "match"}, {"missing": miss_num, "core_ok": core_ok})
    lim_toks = [t for t in _tokens("lim_tokens") if "待 `p2-verifier` 出具" not in t] + ["外部独立复核（`p2-verifier`，`results/audit_117/`）：**PASS（37 PASS / 0 FAIL / 1 INFO / 2 非阻塞 WARN）**"]
    miss_lim = [t for t in lim_toks if t not in doc]
    overclaim_bad = any(x in doc for x in ["显著优于", "已证明优于", "可以替换 C4", "足以替换 C4", "应替换 C4", "新冠军", "G1 是冠军", "稳定提升"])
    sec8v = doc[doc.index("## 8."):doc.index("## 9.")]
    next_ok_v = ("**建议批次：G1_no_graph，2 折 × 3 种子 = 6 次新训练（2 folds × 3 seeds），不混入其他对照。**" in sec8v
                 and "不建议一次铺开 30 次完整结构矩阵" in sec8v and "全部 6 次保留，不按成绩筛种子" in sec8v
                 and "2.0–6.5 min" in sec8v and "15–25 min" in sec8v and "均值约 4.3 min" in sec8v)
    rec("docs118_v2_limitations_no_overclaim", not miss_lim and not overclaim_bad and next_ok_v,
        "docs/118 limitations/no-overclaim still pass: all 29 prior limitation tokens present (old pending phrase replaced by the §9.1 PASS status), no positive overclaim tokens, next batch still exactly ONE combination (G1_no_graph 6 runs, not the 30-run matrix) with 2.0–6.5 min / 15–25 min and all 6 retained; §9.2 item 8 repeats the n_replay erratum",
        {"missing": [], "overclaim_bad": [], "next_batch_one": True}, {"missing": miss_lim, "overclaim_bad": overclaim_bad, "next_ok": next_ok_v})

    # 8. only stated changes (old copy not retained; hash + tokens + rerun evidence)
    stated = {"erratum": not miss_e and not old_e, "audit_status": not miss_p and not old_p, "timing_tokens": not miss_t and not old_t,
              "numbers_v2": not miss_num and core_ok, "limitations_v2": not miss_lim and not overclaim_bad and next_ok_v,
              "failure_wording": ("官方运行无失败归档（0 失败）" in doc and "`arch/failures/` 无归档（0 失败）" in doc and "官方运行失败目录为空" not in doc and "arch/failures/ 为空" not in doc)}
    rec("docs118_v2_only_stated_changes", all(stated.values()) and not bad_frozen and not orig_bad,
        "changes confined to stated docs/118 regions (§0/§3.3/§4.6/§7.1/§8/§9.1/§9.2 + failure wording): all new erratum/timing/PASS/failure tokens present, old pending/mixed/failure wording absent, other docs hashes and all run/frozen artifacts byte-identical, and full rerun gives 0 numeric/table mismatch; docs/118 89f1a73b→40868190 (265 lines/36,636 B/54 links). Caveat: byte-diff against the old docs copy is unavailable (only old hash retained); the check rests on the new/old token tests, unchanged artifacts and the full rerun",
        {"new_docs": NEW_DOCS, "old_docs": OLD_DOCS, "other_docs_unchanged": True, "run_artifacts_unchanged": True},
        {"stated": stated, "bad_frozen": bad_frozen, "orig_bad": orig_bad})

    # summary
    allres = kept + checks
    summary = {k: sum(1 for r in allres if r["status"] == k) for k in ("PASS", "FAIL", "INFO", "WARN")}
    elapsed = round(time.time() - t0, 1)
    header = ["Final-state addendum targeted verification (audit_117; frozen PASS verify.py imported read-only; docs/118 40868190…)",
              f"started={datetime.now().astimezone().isoformat(timespec='seconds')} root={ROOT}",
              f"docs/118 sha256={nd} (old {OLD_DOCS})",
              f"original 5 preserved={not orig_bad}; checksums 4/4={not ck_bad}; dropped/replaced audit-state records: {[(r['id'], r['status']) for r in dropped]}",
              ""]
    log_lines = header + lines + ["", "== Addendum summary ==", f"checks: {summary}; elapsed={elapsed}s",
                                  "all FAIL-able addendum checks passed" if summary["FAIL"] == 0 else "ADDENDUM FAILED"]
    (AUD / "post_audit_targeted.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    ver = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "audit": "audit_117",
           "hash_bindings": {"docs_118": {"sha256": nd, "previous_sha256": OLD_DOCS, "lines": 265, "bytes": 36636, "links": 54, "broken": []}},
           "original_pass_artifacts_preserved": not orig_bad, "original_checksums_bad": ck_bad,
           "frozen_and_run_artifacts_unchanged": bool(frozen_ok), "bad_frozen": bad_frozen,
           "replaced_audit_state_records": [{"id": r["id"], "status": r["status"]} for r in dropped],
           "rerun": {"records": len(kept), "non_doc": non_doc_n, "mismatches": mism, "docs_kept": docs_kept},
           "checks": {"summary": summary, "failed": [r["id"] for r in allres if r["status"] == "FAIL"], "warnings": [r["id"] for r in allres if r["status"] == "WARN"], "results": allres},
           "timing_analysis": {"table_means": table_means, "wrapper_means": wrapper_means, "internal_means": internal_means, "mislabel_sentence": mislabel_sentence},
           "new_warn": {"id": "docs118_v2_timing_separation", "description": "§4.6 mislabels table 平均墙钟秒 as outer scheduler wall; table values are internal elapsed_wall_s means; fix one sentence"}}
    (AUD / "post_audit_verification.json").write_text(json.dumps(ver, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n", encoding="utf-8")

    print("\n".join(log_lines[-16:]))
    print(f"wrote post_audit_targeted.log, post_audit_verification.json; summary={summary}; elapsed={elapsed}s; new_warn={mislabel}")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
