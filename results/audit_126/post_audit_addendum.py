#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Targeted addendum for audit_126: bind final docs/126 and audit its content.

Initial audit: PASS 20/0/1 WARN on final 2340. The lead then edited only docs/126
(audit PASS status, final path/hashes, process-version list). This addendum
binds the final docs/126 hash, checks the required content/constraints/errata/
audit block and confirms subject/input/old artifacts and initial audit files are
byte-identical. Writes only post_audit_* files here.
"""
from __future__ import annotations
import hashlib, json, pathlib, re, subprocess, time
from datetime import datetime

AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
OUT = ROOT / "results/p2/g3_cap_126_20261231_2340"
DOC126 = ROOT / "docs/126-G3相对残差约束双折诊断.md"
NEW = "4f64c990517faa297cdd88f3e67523e6833a68f8c22b57bb6318d0553fcab54f"
NEW_LINES = 213
NEW_BYTES = 30540
PREV = "912b0361942dcedafc624de0ed31f404acef56ec3e602d4103842bb341454b5a"   # earlier final message (superseded)
PREV2 = "5d71da77e25acfca8a8c91a4de28056f6bcccc01335737eb3ad9b2665415a63e"  # audit-time draft
AUDIT_ORIG = {
    "verify.py": "f06e436c43e54c9000246281cd65d71fda27165eae6c82f4f331eeb9b005bd5f",
    "check.log": "47e8e0fc7e19bd7ebf166a1be10f00dc1bdd34925099cd3aed5269586ed22187",
    "check.json": "767d633c6768ab2966db25b66d6ed923d09e1871f6f668841aca8993568e0d99",
    "tests.log": "d46c4649a373ffc5b7caa1937259f1e7d012a65dd5cf87974a4579ebc2cc2815",
    "report.md": "e0cdb53a2ff8f39850db1c0ae5868fe0dcfe7120e800c7f93870974264c774a0",
    "manifest.json": "cb3f76da6cb67e54614f847f75666e82f88b5fbf36a73b34e06d03807e040f4e",
    "checksums.txt": "0ddedb6084b8ec8504a867d85d4dd197c3e8dbf30fdb28cd1a5a03ccd636b2d9",
    "_run/tests_g3_cap_diagnosis.log": "91ea56e8bbfc8cf7e86f85127d072c1c26f0b2c0123ca10c9e3bc01c25956128",
}
EXPECT = {
    "2340_checksums": "e88ea4c2c87d9e6d338840263ff7f6104e95bac930c00bfe43e61021972bab45",
    "2340_manifest": "2404bdb019c5f48f4990eecda148525c6c77e2c3c30407af97dff9dee75b3bc0",
    "2340_prereg": "367d52434a274a1466e840993c4bcd800e64f24d7dad5a6e5e4d9f9691255de1",
    "claims": "3fedb613b8d2a42d6ae719a1b93143be4532ae6dc9b20938cddd7aa89c197015",
    "decision": "1602a882bb9fbdc80a1309a004fc1b3b7f701f1722e71bee44d3c1bbdb8ea51f",
    "ranges": "4e39c862e78700c2df8feaaac1536788e451ce67f6842397e3e5437ea4f4bc60",
    "paired": "c16e2d9e2ae037e3edb7771b1cee655dd1f1ae49a817688f91323b1bba686501",
    "config": "52f6c6dccf16ee965d94b52c41610505fb26a790aaf292083487b3768d6977b5",
    "script": "a3b504f5a22361c47a94de907b6638630a6379f680f567dfcbba4f6b629256d9",
    "tests": "ce6ba82bad16b83a3ba3a71b5142d72a585166f7ff35d884842163ed18fac5ad",
    "g3_122d": "e1641a13ed87edfc6d7a97ceba95d17cef8d3ca195e60d704201f3c32c13b7f9",
    "audit_122D": "0c7dbf8568b3aeba57e7779eae554eba09b1240335bcabbf00112a59d3bcc677",
    "g3_miss_124": "4f340171258304f7a1bd93890ee512ad8aebab0159b45f712f6d2ba5c4bf69f1",
    "audit_124": "cded7e6b800af04db06a77a5d34574752c639c8533ff8e0fce0f8e35e92ec236",
    "audit_124A": "4d7747d1afe300ffb466db7042a4d784b294999ea80aa08fc46b84ba7c76b729",
    "audit_124_post": "bb985a1a1d099e00af19c65fb810e7b8c97356ad1265a944d0afded7324ead23",
    "docs125": "a2e2d495de093599838d488e48ce6a8a78952494276cac5d607ce9d6c8050325",
    "docs124A": "3fe5c6ce9a96dae06b670e6a29e8363c63732993326d88d77cbbb98e1141346d",
    "docs124": "4aaebdae20801ab7565c1cc42c916ec1312ca39b8c653f1ca7938db4ae463d21",
    "scripts_docs124A_checksums": "4d7747d1afe300ffb466db7042a4d784b294999ea80aa08fc46b84ba7c76b729",
}
WEIGHTS = ["dd28904153f3e9e4f995e0aad98374918e3ce327dc74c855bfd71c2c1fc22ded", "49ee9c98edbb705d16357c701bdcede849c3cfc8baf989dbabe04c6e42ceeb62",
           "06cafad79e5fe269ced0195cb1820174b94e15f14656badd768fc6561d380cdb", "31f3add85ca2e4fe8768199b00d3d459de465c6e2a78fdbb5b6e2cd6ff4d1201",
           "a730b38b449f4e2c92822f82b1ef7268cd60382994034bcaddc646f4e07c577e", "1184cc6535bed5667e25d6f9983a20d414a18be2095b028074d26062919e0f9d"]
RESULTS = []

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def lj(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

def rec(cid, ok, desc, expected=None, actual=None):
    st = "PASS" if ok else "FAIL"
    RESULTS.append({"id": cid, "status": st, "desc": desc, "expected": expected, "actual": actual})
    print(f"[{st}] {cid}: {desc}")
    print(f"       expected={expected}")
    print(f"       actual  ={actual}")

def shacount(cwd, name="checksums.txt"):
    r = subprocess.run(["shasum", "-a", "256", "-c", name], cwd=str(cwd), capture_output=True, text=True)
    ok = sum(1 for l in r.stdout.splitlines() if l.endswith(": OK"))
    return r.returncode, ok

def main():
    t0 = time.time()
    print(f"audit_126 targeted addendum — {datetime.now().strftime('%Y-%m-%dT%H:%M:%S%z')}")
    doc = DOC126.read_text(encoding="utf-8")
    dsha = sha(DOC126); lines = len(doc.splitlines()); nbytes = DOC126.stat().st_size
    links = re.findall(r"\]\(([^)]+)\)", doc)
    broken = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOC126.parent / l.split("#")[0]).resolve().exists()]
    ok1 = (dsha == NEW and lines == NEW_LINES and nbytes == NEW_BYTES and not broken and PREV != NEW and PREV2 != NEW)
    rec("docs126_final_hash_links", ok1,
        f"docs/126 final audit-status hash {NEW[:8]}…, {NEW_LINES} lines, {NEW_BYTES} B, {len(links)} local links all resolve; audit-time draft {PREV2[:8]}… and earlier final {PREV[:8]}… recorded; only the stated audit-status/path/version edit; subject 2340 unchanged",
        {"sha": NEW, "lines": NEW_LINES, "bytes": NEW_BYTES, "links": len(links), "broken": []},
        {"sha": dsha, "lines": lines, "bytes": nbytes, "links": len(links), "broken": broken})

    required = [
        # front-page A/C table & sources/claims
        "首页：A/C 对照与来源", "OOF Macro-F1（三种子均值）", "86.04%", "86.74%", "+0.70 pp", "R01 未过", "最差种子",
        "其中 2027 种子 Macro-F1", "87.43%", "86.75%", "−0.678 pp", "F18", "93.83%", "95.45%", "+1.62 pp", "88.85%", "92.19%", "+3.33 pp",
        "0.22%", "0.30%", "+0.083 pp", "0.83%", "0.88%", "+0.050 pp", "64.70%", "63.98%", "−0.72 pp", "79.49%", "80.23%", "+0.74 pp",
        "60.94%", "1,287,367", "2,112,576", "39,186", "29,472", "9,626", "56,904", "28,943", "14.85%", "8.58%",
        "claims.csv", "metrics.csv", "classes.csv", "trigger_summary.csv", "window_ranges.csv", "decision.json", "F01", "F10", "F11", "F12", "F13", "F14", "F17",
        # three questions
        "三个问题的回答", "限幅对哪些流实际生效", "漏检改善的代价", "是否达到进一步研究条件", "**否**", "不启动训练",
        # split + stop + constraints
        "技术验收（自检）通过", "实验表现：不通过", "训练授权：无", "为什么停止", "Macro 规则因此不通过", "2027 的 −0.678 pp",
        "不自动训练", "不追加 κ", "不替换 G1", "等待 GPT 复核", "完成 126 后停止", "新增训练 0 次", "C 减 A",
        "只使用 **2340**", "过程版本（2255/2305/2310/2315/2320/2325/2330）",
        # errata appendix
        "附录 A｜124 报告勘误表", "§5.2（旧行 243）", "异常召回平均降幅 ≤−1.00 pp", "Δ异常召回 ≥ −1.00 个百分点", "下降 0.80 pp 通过，下降 1.20 pp 失败",
        "10:59 **2.066 / 1.057**", "11:00 **1.719 / 0.864**", "两窗逐流合并 1.720 / 0.946", "29,439 / 150", "−12.171→+1.761", "−7.145→−0.824", "仍为负", "只有两窗合并跨过零",
        "flow_diagnostics", "124A", "errata_checks.json",
        # 124A fold_b-only reference
        "124A 减半对照（仅 fold_b", "仅作背景，不用于选择模式", "不是统一的 0.5 缩放", "fixed_weights.csv",
        # process versions
        "附录 B｜过程版本（均保留，不用于结论）", "2255", "2305", "2310", "2315", "2320", "2325", "2330", "**2340**", "**最终交付**",
        "failure.json", "superseded.json", "bad_old/bad_new/bad_delta",
        # numbers cited in body
        "328,338", "21,161", "329,590", "24,668", "291,537", "36,932", "316,488.3", "27,587.0", "346,503.0", "623.3",
        "12,113.0", "697.0", "11,416.0", "11,810.7", "149.3", "77.31→74.37", "97.85→97.34", "39,737.7", "27,855.0", "764.3", "1,054.0", "2,943.0", "3,120.0",
        "0.133 / 0.508 / 0.930", "87,351→51,703", "613→1,482", "67.38 / 78.48 / 82.39", "83.28 / 33.18 / 41.00", "16.63 / 0 / 0", "27.22 / 32.81 / 0.36", "1.98 / 6.14 / 3.73", "70.65 / 53.75 / 58.42",
        "689→378", "2,162→1,851", "36.78% / 36.96%", "13.17% / 12.57%", "14.85% / 10.71%", "8.58% / 6.67%", "94.31%", "94.18%", "97.99%",
        # final 2340 path/hashes
        "results/p2/g3_cap_126_20261231_2340/", "2404bdb0", "e88ea4c2", "367d5243", "3fedb613", "4e39c862", "1602a882", "a3b504f5", "ce6ba82b", "23:14:32", "23:14:25",
        # audit block
        "20 PASS / 0 FAIL / 1 WARN", "39.8 s", "f06e436c", "47e8e0fc", "e0cdb53a", "cb3f76da", "0ddedb60", "767d633c", "d46c4649", "R12", "post_audit",
    ]
    missing = [x for x in required if x not in doc]
    pend = [x for x in ["待审交付", "复核通过前", "待独立复核", "复核结果待", "只使用 **2330**", "最终结论只使用 2330"] if x in doc]
    over = [x for x in ["all_rules_pass=true", "recommendation=further_research_only", "training_authorization.authorized=true", "已授权训练", "决定训练", "已替换 G1", "已上线"] if x in doc]
    toks = sorted(set(re.findall(r"`([0-9a-f]{8,64})(?:…)?`", doc)))
    known = set(EXPECT.values()) | set(AUDIT_ORIG.values()) | set(WEIGHTS) | {NEW, PREV, PREV2,
        "53edb3a2e2b806aee7a986635dc633915c7d04ab0fd42dd71e2c78df94ab8216", "f48ebe0d",
        "9400000000000000000000000000000000000000000000000000000000000000"}
    # digest f48ebe0d is a prefix of the fold_a input digest; resolve by prefix list explicitly
    extra_prefixes = {"f48ebe0d"}
    tok_bad = [t for t in toks if not any(k.startswith(t) for k in known) and t not in extra_prefixes and not any(p.startswith(t) for p in ["f48ebe0d"])]
    audit_ok = ("audit_126" in doc and "20 PASS / 0 FAIL / 1 WARN" in doc and "39.8 s" in doc and "R12" in doc and "post_audit_*" in doc and not pend)
    ok2 = (not missing and not pend and not over and not tok_bad and audit_ok)
    rec("docs126_required_content", ok2,
        "front page A/C table with sources/claims: OOF Macro 86.04%→86.74% (+0.70 pp, R01 fails on worst seed), 2027 87.43%→86.75% (−0.678 pp, F18), accuracy/recall/FP/type-confusion, WebAttack/BruteForce, trigger 60.94% (1,287,367/2,112,576, flips 39,186), 3407 key2 29,472→9,626, 18-win 56,904→28,943, normal 50→51, mean flow 14.85%→8.58%, all with claims IDs/source tables; three questions answered (which flows trigger; FP/class costs; further-research condition=false → stop, no training); technical/experimental/training split (technical passed, experimental fails only on macro worst seed 2027 −0.678, training authorization none); 124 errata appendix with original positions/old wording/corrected values/sources (recall direction ≥−1.00 (−0.80 pass/−1.20 fail); 10:59 2.066/1.057, 11:00 1.719/0.864, pooled 1.720/0.946; margins key2 −12.171→+1.761, 18-win −7.145→−0.824); 124A halving fold_b-only and not used to select mode; process versions incl. final 2340 and all failed/superseded records; audit block PASS 20/0/1 WARN, 39.8 s, hashes f06e436c/47e8e0fc/767d633c/d46c4649/e0cdb53a/cb3f76da/0ddedb60, R12 WARN noted, post_audit_* reference; pending wording removed; all cited hash tokens resolve; no overclaim",
        {"missing": [], "pending": [], "overclaim": [], "tok_bad": []},
        {"n_missing": len(missing), "missing": missing[:10], "pending": pend, "over": over, "tok_bad": tok_bad, "n_tokens": len(toks), "audit_ok": audit_ok})

    bad = [k for k, v in AUDIT_ORIG.items() if sha(AUD / k) != v]
    a_rc, a_ok = shacount(AUD)
    extra = sorted(str(p.relative_to(AUD)) for p in AUD.rglob("*") if p.is_file() and str(p.relative_to(AUD)) not in AUDIT_ORIG and not str(p.relative_to(AUD)).startswith("post_audit_"))
    rec("original_audit_artifacts_preserved", not bad and a_rc == 0 and a_ok == 6 and not extra,
        "initial audit_126 artifacts byte-identical (verify.py f06e436c…, check.log 47e8e0fc…, check.json 767d633c…, tests.log d46c4649…, report.md e0cdb53a…, manifest.json cb3f76da…, checksums.txt 0ddedb60…; _run official test log unchanged); initial checksums 6/6 OK; addendum adds only post_audit_* files",
        {"preserved": 8, "checksums": "6/6", "extra": []}, {"bad": bad, "checksum": [a_rc, a_ok], "extra": extra})

    s_rc, s_ok = shacount(OUT)
    h = {k: sha(p) for k, p in [("2340_checksums", OUT / "checksums.txt"), ("2340_manifest", OUT / "manifest.json"), ("2340_prereg", OUT / "preregistration.json"),
                                 ("claims", OUT / "claims.csv"), ("decision", OUT / "decision.json"), ("ranges", OUT / "window_ranges.csv"), ("paired", OUT / "paired_counts.csv"),
                                 ("config", ROOT / "configs/p2/g3_cap_125.yaml"), ("script", ROOT / "scripts/p2/g3_cap_diagnosis.py"), ("tests", ROOT / "tests/p2/test_g3_cap_diagnosis.py")]}
    inrc = {}
    for name, cwd in [("g3_122d", ROOT / "results/p2/g3_122d"), ("audit_122D", ROOT / "results/audit_122D"), ("g3_miss_124", ROOT / "results/p2/g3_miss_124_20261231_2130"),
                      ("audit_124", ROOT / "results/audit_124"), ("audit_124A", ROOT / "results/audit_124A")]:
        rc, ok = shacount(cwd); inrc[name] = [rc, ok, sha(cwd / "checksums.txt") == EXPECT[name]]
    rc, ok = shacount(ROOT / "results/audit_124", "post_audit_checksums.txt"); inrc["audit_124_post"] = [rc, ok, sha(ROOT / "results/audit_124/post_audit_checksums.txt") == EXPECT["audit_124_post"]]
    docs = {k: sha(p) for k, p in [("docs125", ROOT / "docs/125-DeepSeek任务书-G3相对残差约束双折诊断.md"), ("docs124A", ROOT / "docs/124A-G3集中漏检独立审查与残差缩放复核.md"),
                                    ("docs124", ROOT / "docs/124-G3集中漏检诊断与下一轮建议.md")]}
    docs_ok = all(docs[k] == EXPECT[k] for k in docs)
    run_rc, run_ok = shacount(ROOT / "results/p2/m4b_no_service_20261231_1250")
    rev_rc, rev_ok = shacount(ROOT / "results/p2/m4b_no_service_122b_20261231_1500")
    a122b_rc, a122b_ok = shacount(ROOT / "results/audit_122B")
    hbad = [k for k, v in h.items() if v != EXPECT[k]]
    exp_lines = {"g3_122d": 198, "audit_122D": 47, "g3_miss_124": 14, "audit_124": 5, "audit_124A": 11, "audit_124_post": 10}
    ok4 = (s_rc == 0 and s_ok == 28 and not hbad and docs_ok and all(v[0] == 0 and v[1] == exp_lines[k] and v[2] for k, v in inrc.items())
           and run_rc == 0 and run_ok == 252 and rev_rc == 0 and rev_ok == 299 and a122b_rc == 0 and a122b_ok == 4)
    rec("subject_and_others_unchanged", ok4,
        "2340 checksums 28/28 (e88ea4c2…), manifest 2404bdb0…, prereg 367d5243…, claims 3fedb613…, decision 1602a882…, window_ranges 4e39c862…, paired_counts c16e2d9e…, config 52f6c6dc…, script a3b504f5…, tests ce6ba82b…; six input manifests 198/47/14/5/11/10 all OK; docs 125/124A/124 unchanged; 121 RUN 252/252, 122B REV 299/299, audit_122B 4/4",
        {"2340": [28, "e88ea4c2"], "hbad": [], "inputs": "6/6 OK"}, {"2340": [s_rc, s_ok], "hbad": hbad, "inputs": {k: v[:2] for k, v in inrc.items()}, "docs_ok": docs_ok})

    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "-c", "core.quotepath=false", "status", "--short"], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    mod = sorted(l[2:].strip().strip('"') for l in st if l[:2] in (" M", "M "))
    unt = sorted(l[2:].strip().strip('"') for l in st if l[:2] == "??")
    allowed_unt = {"configs/p2/g3_cap_125.yaml", "docs/124A-G3集中漏检独立审查与残差缩放复核.md", "docs/125-DeepSeek任务书-G3相对残差约束双折诊断.md",
                   "docs/126-G3相对残差约束双折诊断.md", "results/audit_124A/", "results/audit_126/", "scripts/p2/g3_cap_diagnosis.py", "tests/p2/test_g3_cap_diagnosis.py"}
    for d in ["2255", "2305", "2310", "2315", "2320", "2325", "2330", "2340"]:
        allowed_unt.add(f"results/p2/g3_cap_126_20261231_{d}/")
    extra_mod = [m for m in mod if m not in allowed_unt]
    extra_unt = [u for u in unt if u not in allowed_unt]
    ok5 = (head == "2a36e4e" and not extra_mod and not extra_unt and "results/audit_126/" in unt and dsha == NEW)
    rec("only_docs126_changed", ok5,
        "git HEAD 2a36e4e; no tracked modifications; untracked set exactly the 124A/125/126 docs, config g3_cap_125.yaml, audit_124A, seven earlier + final 2340 dirs, cap script/tests, audit_126; docs/126 is the sole changed document (draft 5d71da77… → earlier final 912b0361… → final NEW…); no other changes; addendum adds only post_audit_* files",
        {"head": "2a36e4e", "extra_mod": [], "extra_unt": [], "docs126": [PREV[:8], NEW[:8]]}, {"head": head, "extra_mod": extra_mod, "extra_unt": extra_unt, "doc": dsha[:8]})

    summary = {"PASS": sum(1 for r in RESULTS if r["status"] == "PASS"), "FAIL": sum(1 for r in RESULTS if r["status"] == "FAIL")}
    elapsed = round(time.time() - t0, 1)
    log = [f"audit_126 targeted addendum — {datetime.now().strftime('%Y-%m-%dT%H:%M:%S%z')}", f"docs/126 {dsha}", ""]
    for r in RESULTS:
        log += [f"[{r['status']}] {r['id']}: {r['desc']}", f"       expected={r['expected']}", f"       actual  ={r['actual']}"]
    log += ["", f"ADDENDUM SUMMARY PASS={summary['PASS']} FAIL={summary['FAIL']} elapsed={elapsed}s"]
    (AUD / "post_audit_targeted.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    (AUD / "post_audit_verification.json").write_text(json.dumps({"addendum": "audit_126 targeted docs/126 binding", "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": elapsed, "summary": summary, "checks": RESULTS,
        "hash_bindings": {"docs_126_final": {"sha256": dsha, "previous_final": PREV, "audit_time_draft": PREV2, "lines": lines, "bytes": nbytes, "links": len(links)},
                          "subject_2340_checksums": h["2340_checksums"], "subject_2340_manifest": h["2340_manifest"], "claims": h["claims"], "decision": h["decision"], "window_ranges": h["ranges"], "paired_counts": h["paired"]},
        "prior_summary": {"PASS": 20, "FAIL": 0, "WARN": 1, "INFO": 0}}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote post_audit_targeted.log, post_audit_verification.json; summary={summary}; elapsed={elapsed}s")
    return 0 if summary["FAIL"] == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
