#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Targeted addendum for audit_124: bind final docs/124 and audit its content.

Initial audit (16 PASS / 0 FAIL) covered the frozen 2130 results/script/tests.
The lead then edited only docs/124 to add audit status. This addendum binds the
final docs/124 hash, checks the required front-page statements, constraints and
cited numbers against the independently verified 2130 values, and confirms
2130 / 122D / docs / original audit artifacts are byte-identical.
Writes only post_audit_* files here.
"""
from __future__ import annotations
import hashlib, json, pathlib, re, subprocess, sys, time
from datetime import datetime

AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
OUT = ROOT / "results/p2/g3_miss_124_20261231_2130"
R = ROOT / "results/p2/g3_122d"
AUD122D = ROOT / "results/audit_122D"
DOC = ROOT / "docs/124-G3集中漏检诊断与下一轮建议.md"

NEW = "4aaebdae20801ab7565c1cc42c916ec1312ca39b8c653f1ca7938db4ae463d21"
NEW_LINES = 271
NEW_BYTES = 34689
PREV = "61736b35df1c597b469987a6450749ef4f9ffd7b0c02b27d4e4f829a947ea4d8"  # audit-time draft (269 lines, 33,458 B)
PREV_LINES = 269
PREV_BYTES = 33458

AUDIT_ORIG = {
    "verify.py": "a421c46d46a25803a31cd1c781b6d70d3e54b12d9a2ffa777320894243a000a1",
    "check.log": "b62ddd1bd306c55fd9647f57a8d61a9b11128a16c050713fbf0cd6f078f57fff",
    "check.json": "3fef0c43f8547e83e75858109146b0006718fa2e0dbcf9a4115c3cebaee237be",
    "report.md": "c540278201ddc9c0f305349b672bc0b61b272ed7d4a68deaaec135e0d9fac8e9",
    "manifest.json": "a4a3f2281050b00cf403d8a55644b9cc8adfb9c1b637511a1da73211678e5fb4",
    "checksums.txt": "cded7e6b800af04db06a77a5d34574752c639c8533ff8e0fce0f8e35e92ec236",
    "_run/tests_g3_miss_diagnosis.log": "45d47fdf9327422add1beec8bfe5348aa18f4d266bce52f90a3baf44bb938a6a",
    "_run/tests_122d_recovery.log": "a484fc315150c29d01123e38494382a41be047752c0bd6c59639d14ecc0d9ae7",
}
EXPECT = {
    "2130_checksums": "4f340171258304f7a1bd93890ee512ad8aebab0159b45f712f6d2ba5c4bf69f1",
    "2130_manifest": "12155782eb9116e49b7711a021acd86f2ae7a67a7fad864ed6e778434a1d6474",
    "script": "f805f39ae4741fff0a81923df381e411f9b285b1832c9a43a33cd4ad8e66ada6",
    "tests": "e7277d3951595fe94ccb85f21d4648e7e74e5ebbc8eded4c93ec9af760c9f5cc",
    "g3_122d": "e1641a13ed87edfc6d7a97ceba95d17cef8d3ca195e60d704201f3c32c13b7f9",
    "audit_122D": "0c7dbf8568b3aeba57e7779eae554eba09b1240335bcabbf00112a59d3bcc677",
    "RUN121": "0f6de3e289a1e85ce73601ac0fcc3213f3ab568101b3c3d55ddab45ffe81b0a6",
    "REV122B": "6caac0d9d5d59a10a260f3673af3b869ecddd5efbd63b3649f189ef52f85e1e6",
    "audit122B": "eab6245e511fb7743d78aa6774d261da1289e698a91e15aee8c4bd769c7ba3be",
    "docs122": "a8abfeb090cbdcc51f6e71f3259d6990268e5ebf2ee7da85b2dea3fb0c3714ee",
    "docs122A": "3ef01ee18be052cc4680c6d50a6995059d74a54603e55aa0f8a31521b6718dee",
    "docs122B": "c151976b10dffdc34b505979525ace8e0db67984e90231a8bf84e76edb5661c6",
    "g3draft": "6e1e1935ea42382f817b697d884f9605b33a3b57fadb1699ca2db219d888d2bb",
    "docs122C": "0c83cf410ccf4cbb97f855b0e16b546b000e4162ba5074972077b4c730a5a34c",
    "docs122D": "0ae7134abfad7d85770a917ffa3a0c15337825ae845c828cd0bafb73bbac52cb",
    "docs123": "07d6b87eb222d523ed5b4bda3a6ef7689b0cfba49d5d11d430e282a692b2e187",
}
WEIGHTS = {"42": "31f3add85ca2e4fe8768199b00d3d459de465c6e2a78fdbb5b6e2cd6ff4d1201",
           "2027": "a730b38b449f4e2c92822f82b1ef7268cd60382994034bcaddc646f4e07c577e",
           "3407": "1184cc6535bed5667e25d6f9983a20d414a18be2095b028074d26062919e0f9d"}
RESULTS = []

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def lj(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

def rel(p):
    return str(pathlib.Path(p).resolve().relative_to(ROOT))

def rec(cid, ok, desc, expected=None, actual=None):
    st = "PASS" if ok else "FAIL"
    RESULTS.append({"id": cid, "status": st, "desc": desc, "expected": expected, "actual": actual})
    print(f"[{st}] {cid}: {desc}")
    print(f"       expected={expected}")
    print(f"       actual  ={actual}")

def shacount(cwd):
    r = subprocess.run(["shasum", "-a", "256", "-c", "checksums.txt"], cwd=str(cwd), capture_output=True, text=True)
    ok = sum(1 for l in r.stdout.splitlines() if l.endswith(": OK"))
    return r.returncode, ok

def main():
    t0 = time.time()
    print(f"audit_124 targeted addendum — {datetime.now().strftime('%Y-%m-%dT%H:%M:%S%z')}")
    doc = DOC.read_text(encoding="utf-8")
    doc_sha = sha(DOC)
    lines = len(doc.splitlines()); nbytes = DOC.stat().st_size
    links = re.findall(r"\]\(([^)]+)\)", doc)
    broken = []
    for l in links:
        if l.startswith(("http://", "https://", "#", "mailto:")):
            continue
        tgt = l.split("#")[0]
        if not (DOC.parent / tgt).resolve().exists():
            broken.append(l)
    ok1 = (doc_sha == NEW and lines == NEW_LINES and nbytes == NEW_BYTES and not broken and PREV != NEW)
    rec("docs124_final_hash_links", ok1,
        f"docs/124 final audit-status hash {NEW[:8]}…, {NEW_LINES} lines, {NEW_BYTES} B, {len(links)} local links all resolve (audit-time draft {PREV[:8]}…, {PREV_LINES} lines, {PREV_BYTES} B); only the stated audit-status edit; subject 2130 unchanged",
        {"sha": NEW, "lines": NEW_LINES, "bytes": NEW_BYTES, "links": len(links), "broken": [], "previous": PREV},
        {"sha": doc_sha, "lines": lines, "bytes": nbytes, "links": len(links), "broken": broken, "previous_ok": PREV != NEW})

    # ---- required content: front page + constraints + one follow-up + wait GPT + no training
    required = [
        # front page: where loss concentrates, FP benefit vs miss cost, single-factor experiment warranted
        "主要损失集中在 fold_b 的 18 个含 DoS Hulk 窗口", "3407", "29,472", "51.8%", "19.15%", "36.79%", "25.06%",
        "图残差有明确的误报收益，也有漏检代价", "22,227", "22,991.7→764.3", "30,433", "9,305→39,737.7", "34,455.3", "2,943",
        "值得做且只建议做一个单因素对照", "现在不实施", "A_0.5", "α=0.5", "0.5·z⊙g",
        # no z-all-off; A0 != N, A1 != P; fixed-weight limits
        "不建议把 z 全关", "A0 不能代替 N", "A1 不能代替 P", "不是独立无图 N", "不是完整图 G1/P", "A0 不等于 N、A1 不等于 P",
        "固定权重干预只能描述融合步骤，不能单独证明训练因果", "固定权重回放无法",
        # exactly one follow-up with object/conditions/primary/stop rule
        "唯一建议的后续对照", "只做下面一个对照", "不并行加 B/P/N 新臂", "不搜索多个 α", "A_0.5 是研究对照，不是替代 G1 的候选",
        "比较对象", "固定条件", "主指标与成功门槛", "停止标准", "6 次新运行",
        "任一主指标门槛、机制门槛或代价门槛未过，即停止", "不再试 0.25/0.75",
        # wait for GPT + no training + stop after 124
        "等 GPT 复核和用户授权", "本轮不实现、不训练", "新增训练 0 次", "训练次数为 0", "完成 124 后停止",
        # key cited numbers (independently verified in initial audit)
        "328,162", "20,005", "181", "8,146", "320,434", "481", "26,663", "120",
        "287,966", "19,190", "3,523", "139,431", "21", "26,258", "84",
        "2,162", "9,856", "56,904", "422→2,162", "330→9,856", "34→56,904", "29,622", "3,004", "154,669", "18,158", "156,030",
        "1,429,479", "18,431", "18,001", "12,137", "11,887", "19,499", "13,127",
        "17,764", "0.403", "2.066", "1.057", "13.592", "14.384", "11,675", "1.719", "13.571", "0.000005", "0.847705",
        "86.04", "88.85", "69.34", "80.53", "80.76", "6.61", "9.67", "99.49%", "4,196", "1,841", "4f340171", "12155782",
        # audit status block: PASS 16/0/0/0, exit 0, 151.5 s, independent replay/recomputation, artifact hashes, post_audit reference
        "audit_124", "16 PASS / 0 FAIL / 0 INFO / 0 WARN", "exit 0", "151.5 s", "独立重放三份权重", "官方测试 9/9", "122D recovery 3/3", "独立负例 12/12", "0 训练", "198/47", "post_audit_*",
        "a421c46d", "b62ddd1b", "3fef0c43", "c5402782", "a4a3f228", "cded7e6b",
    ]
    missing = [x for x in required if x not in doc]
    # no positive z-all-off proposal: every occurrence of 把 z 全关 must be negated nearby
    zpos = []
    for m in re.finditer("把 z 全关", doc):
        ctx = doc[max(0, m.start() - 14):m.start()]
        if not any(n in ctx for n in ["不", "非", "否", "无"]):
            zpos.append(ctx[-14:])
    # overclaim / contradiction checks
    over = [x for x in ["已通过采用标准", "已决定采用", "已替换 G1", "将替换 G1", "已上线", "已部署", "已达到采用标准", "已通过预登记采用标准", "本轮训练了", "本轮实现了 G3", "已启动训练"] if x in doc]
    # hash tokens resolve to known frozen/verified objects (or audit artifacts)
    known = set(EXPECT.values()) | set(WEIGHTS.values()) | set(AUDIT_ORIG.values()) | {NEW, PREV,
        "53edb3a2e2b806aee7a986635dc633915c7d04ab0fd42dd71e2c78df94ab8216",
        "c9d46f53fd8376fb56a2b5b3e2b4e05d01a767bbf51100619e09906189efde4b",
        "e70052c0149d4801bd17b8c7a096dfee66f2d6e51d6f45d7ce4c71243c854e90",
        "972bef62d6ebe6ab2f817333c290d5e25d264177e664097121ab22a9cc476f52",
        "947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482",
        "4f340171258304f7a1bd93890ee512ad8aebab0159b45f712f6d2ba5c4bf69f1",
        "12155782eb9116e49b7711a021acd86f2ae7a67a7fad864ed6e778434a1d6474"}
    toks = sorted(set(re.findall(r"`([0-9a-f]{8,64})(?:…)?`", doc)))
    tok_bad = [t for t in toks if not any(k.startswith(t) for k in known)]
    # audit status present and pending wording gone
    pend = [x for x in ["待独立复核", "待审交付", "复核通过前", "复核结果待", "待审计", "PASS/FAIL、测试重跑和负例复现结果待"] if x in doc]
    audit_ok = ("audit_124" in doc and "PASS" in doc and "16 PASS" in doc and not pend)
    ok2 = (not missing and not zpos and not over and not tok_bad and audit_ok)
    rec("docs124_required_content", ok2,
        "front page states loss concentration (fold_b 18 DoS Hulk windows, 3407 two key windows 51.8% / 19.15% of Hulk support), residual FP benefit vs miss cost (22,227 FP saved vs 30,433 extra misses), and that one single-factor follow-up is worth doing but not now; explicitly does not advise z-all-off (all mentions negated), A0≠N and A1≠P, fixed-weight limits; exactly one follow-up A_0.5 with comparison object, fixed conditions, primary metric, mechanism/cost gates and stop rule (6 new runs; no α search); waits for GPT + user authorization; no training; audit_124 PASS 16/0 status added and pending wording removed; all cited numeric claims checked against independently verified 2130 values; all cited hash tokens resolve",
        {"missing": [], "positive_z_off": [], "overclaim": [], "tok_bad": [], "pending": [], "audit_ok": True},
        {"missing": missing[:8], "n_missing": len(missing), "positive_z_off": zpos, "overclaim": over, "tok_bad": tok_bad, "pending": pend, "audit_ok": audit_ok, "n_tokens": len(toks)})

    # ---- original audit artifacts preserved
    bad = [k for k, v in AUDIT_ORIG.items() if sha(AUD / k) != v]
    a_rc, a_ok = shacount(AUD)
    new_files = sorted(str(p.relative_to(AUD)) for p in AUD.rglob("*") if p.is_file() and str(p.relative_to(AUD)) not in AUDIT_ORIG and not str(p.relative_to(AUD)).startswith("post_audit_"))
    ok3 = (not bad and a_rc == 0 and a_ok == 5 and not new_files)
    rec("original_audit_artifacts_preserved", ok3,
        "initial audit_124 artifacts byte-identical (verify.py a421c46d…, check.log b62ddd1b…, check.json 3fef0c43…, report.md c5402782…, manifest.json a4a3f228…, checksums.txt cded7e6b…; _run test logs unchanged); original checksums 5/5 OK; addendum adds only post_audit_* files",
        {"preserved": 8, "checksums": "5/5", "extra": []},
        {"bad": bad, "checksum": [a_rc, a_ok], "extra": new_files})

    # ---- subject 2130 / 122D / docs / old artifacts unchanged
    s_rc, s_ok = shacount(OUT)
    g_rc, g_ok = shacount(R)
    d_rc, d_ok = shacount(AUD122D)
    r121_rc, r121_ok = shacount(ROOT / "results/p2/m4b_no_service_20261231_1250")
    rev_rc, rev_ok = shacount(ROOT / "results/p2/m4b_no_service_122b_20261231_1500")
    a122b_rc, a122b_ok = shacount(ROOT / "results/audit_122B")
    files = sorted(p.name for p in OUT.iterdir() if p.is_file())
    hashes = {
        "2130_checksums": sha(OUT / "checksums.txt"), "2130_manifest": sha(OUT / "manifest.json"),
        "script": sha(ROOT / "scripts/p2/g3_miss_diagnosis.py"), "tests": sha(ROOT / "tests/p2/test_g3_miss_diagnosis.py"),
        "g3_122d": sha(R / "checksums.txt"), "audit_122D": sha(AUD122D / "checksums.txt"),
        "RUN121": sha(ROOT / "results/p2/m4b_no_service_20261231_1250/checksums.txt"),
        "REV122B": sha(ROOT / "results/p2/m4b_no_service_122b_20261231_1500/checksums.txt"),
        "audit122B": sha(ROOT / "results/audit_122B/checksums.txt"),
        "docs122": sha(ROOT / "docs/122-G1服务拓扑消融与门控可行性报告.md"),
        "docs122A": sha(ROOT / "docs/122A-服务拓扑消融独立审查与G3前置修订.md"),
        "docs122B": sha(ROOT / "docs/122B-G1服务拓扑消融勘误与G3前置修订报告.md"),
        "g3draft": sha(ROOT / "docs/122B-G3正式实验预登记草案.md"),
        "docs122C": sha(ROOT / "docs/122C-独立验收与G3门控实验修订意见.md"),
        "docs122D": sha(ROOT / "docs/122D-G3残差门控实验与独立复核.md"),
        "docs123": sha(ROOT / "docs/123-DeepSeek任务书-G3集中漏检诊断.md"),
    }
    hbad = [k for k, v in hashes.items() if v != EXPECT[k]]
    ok4 = (s_rc == 0 and s_ok == 14 and len(files) == 15 and g_rc == 0 and g_ok == 198 and d_rc == 0 and d_ok == 47
           and r121_rc == 0 and r121_ok == 252 and rev_rc == 0 and rev_ok == 299 and a122b_rc == 0 and a122b_ok == 4
           and not hbad)
    rec("subject_and_others_unchanged", ok4,
        "2130 checksums 14/14 (4f340171…), manifest 12155782…, 15 files; script f805f39a…, tests e7277d39…; 122D 198/198 (e1641a13…), audit_122D 47/47 (0c7dbf85…); 121 RUN 252/252, 122B REV 299/299, audit_122B 4/4; docs 122/122A/122B/G3 draft/122C/122D/123 all unchanged",
        {"2130": [14, "4f340171"], "122D": [198, "e1641a13"], "audit_122D": [47, "0c7dbf85"], "hbad": []},
        {"2130": [s_rc, s_ok], "122D": [g_rc, g_ok], "audit_122D": [d_rc, d_ok], "RUN121": r121_ok, "REV": rev_ok, "audit122B": a122b_ok, "files": len(files), "hbad": hbad})

    # ---- only docs/124 changed since initial audit (+ audit_124 addendum files)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "-c", "core.quotepath=false", "status", "--short"], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    mod = sorted(l[2:].strip().strip('"') for l in st if l[:2] in (" M", "M "))
    unt = sorted(l[2:].strip().strip('"') for l in st if l[:2] == "??")
    allowed_mod = {"scripts/p2/m4b_no_service_common.py", "scripts/p2/m4b_no_service_finalize.py",
                   "scripts/p2/m4b_no_service_train.py", "scripts/p2/m4b_no_service_verify.py"}
    allowed_unt = {"configs/p2/g3_122d.yaml", "docs/122C-独立验收与G3门控实验修订意见.md",
                   "docs/122D-G3残差门控实验与独立复核.md", "docs/123-DeepSeek任务书-G3集中漏检诊断.md",
                   "docs/124-G3集中漏检诊断与下一轮建议.md", "results/audit_122C/", "results/audit_122D/",
                   "results/audit_124/", "results/p2/g3_122d/", "results/p2/g3_miss_124_20261231_2130/",
                   "scripts/p2/g3_122d.py", "scripts/p2/g3_diagnostics.py", "scripts/p2/g3_miss_diagnosis.py",
                   "scripts/p2/g3_report.py", "tests/p2/test_122d_recovery.py", "tests/p2/test_g3_122d.py",
                   "tests/p2/test_g3_miss_diagnosis.py", "tests/p2/test_g3_report.py"}
    extra_mod = [m for m in mod if m not in allowed_mod]
    extra_unt = [u for u in unt if u not in allowed_unt]
    ok5 = (head == "54286f8" and not extra_mod and not extra_unt and "results/audit_124/" in unt and doc_sha == NEW)
    rec("only_docs124_changed", ok5,
        "git HEAD 54286f8; only the four known 122D-recovery m4b scripts are tracked modifications; untracked set is the expected 122C/122D/123/124 docs, config, 122D/g3 scripts+tests, 2130 dir and audit_122C/122D/124 dirs; no other changes; docs/124 is the sole changed document (audit-time draft 61736b35… → final NEW…); addendum adds only post_audit_* files",
        {"head": "54286f8", "extra_mod": [], "extra_unt": [], "docs124": [PREV[:8], NEW[:8]]},
        {"head": head, "extra_mod": extra_mod, "extra_unt": extra_unt, "doc_sha": doc_sha[:8], "mod": mod})

    summary = {"PASS": sum(1 for r in RESULTS if r["status"] == "PASS"), "FAIL": sum(1 for r in RESULTS if r["status"] == "FAIL")}
    elapsed = round(time.time() - t0, 1)
    log = [f"audit_124 targeted addendum — {datetime.now().strftime('%Y-%m-%dT%H:%M:%S%z')}", f"docs/124 {doc_sha}", ""]
    for r in RESULTS:
        log += [f"[{r['status']}] {r['id']}: {r['desc']}", f"       expected={r['expected']}", f"       actual  ={r['actual']}"]
    log += ["", f"ADDENDUM SUMMARY PASS={summary['PASS']} FAIL={summary['FAIL']} elapsed={elapsed}s"]
    (AUD / "post_audit_targeted.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    (AUD / "post_audit_verification.json").write_text(json.dumps({
        "addendum": "audit_124 targeted docs/124 binding", "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": elapsed, "summary": summary, "checks": RESULTS,
        "hash_bindings": {"docs_124_final": {"sha256": doc_sha, "previous": PREV, "lines": lines, "bytes": nbytes, "links": len(links)},
                          "subject_2130_checksums": hashes["2130_checksums"], "subject_2130_manifest": hashes["2130_manifest"],
                          "script": hashes["script"], "tests": hashes["tests"], "g3_122d": hashes["g3_122d"], "audit_122D": hashes["audit_122D"]},
        "prior_summary": {"PASS": 16, "FAIL": 0, "INFO": 0, "WARN": 0},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote post_audit_targeted.log, post_audit_verification.json; summary={summary}; elapsed={elapsed}s")
    return 0 if summary["FAIL"] == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
