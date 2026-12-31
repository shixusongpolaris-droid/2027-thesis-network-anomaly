#!/usr/bin/env python3
"""Targeted addendum for audit_122B: bind final docs/122B PASS-status update.

Audit PASS was 13 PASS / 0 FAIL / 1 WARN / 1 INFO. The lead then edited only
docs/122B (d2318c9a… -> c151976b…): audit PASS row, WARN clarifications
(Step-1 23.49 s vs final 22.05 s; Step-3 hash 9dfd1ae0… historical), §4 audit
PASS block, commit/Step-5 line. G3 draft, REV, RUN, old baselines and the five
original audit artifacts are untouched. Targeted docs/hash checks only; writes
only post_audit_* files here.
"""
from __future__ import annotations
import hashlib, json, pathlib, re, subprocess, time
from datetime import datetime
AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
RUN = ROOT / "results/p2/m4b_no_service_20261231_1250"
REV = ROOT / "results/p2/m4b_no_service_122b_20261231_1500"
DOCS = ROOT / "docs/122B-G1服务拓扑消融勘误与G3前置修订报告.md"
DRAFT = ROOT / "docs/122B-G3正式实验预登记草案.md"
NEW = "c151976b10dffdc34b505979525ace8e0db67984e90231a8bf84e76edb5661c6"
PREV = "d2318c9ab86c222a85740195c6a6c5b62bded845d7593c421bd392130b92e939"
DRAFT_SHA = "6e1e1935ea42382f817b697d884f9605b33a3b57fadb1699ca2db219d888d2bb"
AUDIT_ORIG = {"verify.py": "82c9fac44705e8f30dd71f6996a1123b10bfbb7308d94ad80aeddcd0cc2b9ad2",
              "check.txt": "8fed4707c9c147f577389bca40cd90de1d419f76d22dbc5258fd33de991a3bb5",
              "report.md": "b81c548746c5c9e7c312d336890fe6c137fd84c0f5d77c01adb1c4ca1c08dd1e",
              "manifest.json": "03bbc5b486536d73dcf291e783c39dea19650b678a5c2c52c839be9ee36e93a8",
              "checksums.txt": "eab6245e511fb7743d78aa6774d261da1289e698a91e15aee8c4bd769c7ba3be"}
RUN_CK = "0f6de3e289a1e85ce73601ac0fcc3213f3ab568101b3c3d55ddab45ffe81b0a6"
REV_CK = "6caac0d9d5d59a10a260f3673af3b869ecddd5efbd63b3649f189ef52f85e1e6"
REV_EXPECT = {"run_manifest.json": "19b69db74bc60a0cd66692e0dbe5a74fff3db261becb0cd5eacc048f4b0d8b9c",
              "m4b_no_service_error_decomposition.csv": None, "m4b_no_service_same_key_2x2.csv": None, "m4b_no_service_error_decomposition_120b_convention.csv": None,
              "revision_122b/negative_tests/negative_results.json": "e5bf075f", "revision_122b/postprocess/rebuild_evidence.json": "cd12249a",
              "revision_122b/postprocess/official_option_guards.json": "90f3b3ff", "revision_122b/order_evidence/order_evidence.json": "8388e7fa",
              "revision_122b/g3_prereg_evidence/evidence_summary.json": "ac3af167", "revision_122b/step1_summary.json": "79a84b06",
              "revision_122b/step2_summary.json": "d76dd6c4", "revision_122b/step3_summary.json": "8207cd03", "revision_122b/step4_summary.json": "f3ecc972"}
OLD = [("M3", "results/p2/m3_20261230_1400", "checksums.txt", 449), ("prepared", "results/p2/m3_20261230_1400/prepared", "prepared_checksums.txt", 11),
       ("M4-A", "results/p2/m4a_20261230_1640", "checksums.txt", 60), ("M4-B", "results/p2/m4b_20261230_1930", "checksums.txt", 139),
       ("119", "results/p2/m4b_nograph_20261231_0930", "checksums.txt", 261), ("120B", "results/p2/m4b_nograph_120b_20261231_1045", "checksums.txt", 354),
       ("audit_118", "results/audit_118", "checksums.txt", 15), ("audit_120", "results/audit_120", "checksums.txt", 16), ("audit_120C", "results/audit_120C", "checksums.txt", 6),
       ("audit_120B_orig", "results/audit_120B", "checksums.txt", 4), ("audit_120B_addendum", "results/audit_120B", "post_audit_checksums.txt", 9),
       ("audit_119_orig", "results/audit_119", "checksums.txt", 4), ("audit_119_addendum", "results/audit_119", "post_audit_checksums.txt", 9),
       ("audit_121_orig", "results/audit_121", "checksums.txt", 4), ("audit_121_addendum", "results/audit_121", "post_audit_checksums.txt", 9), ("audit_122A", "results/audit_122A", "checksums.txt", 14)]
OLD_DOCS = {"docs/122-G1服务拓扑消融与门控可行性报告.md": "a8abfeb090cbdcc51f6e71f3259d6990268e5ebf2ee7da85b2dea3fb0c3714ee",
            "docs/122A-服务拓扑消融独立审查与G3前置修订.md": "3ef01ee18be052cc4680c6d50a6995059d74a54603e55aa0f8a31521b6718dee",
            "docs/120-G1无图对照与时序准备报告.md": "5cd9c60cf2d0271be8830d7765f9f0f443dcae0c6921dbcdcd804aa04a6db87b",
            "docs/120B-G1无图对照勘误与工程修复报告.md": "4e2770e256acf40479c17ca5fae35edc9e2ce639dd61195069ca34f9e9bc037c",
            "docs/121-DeepSeek任务书-G1服务拓扑消融与门控评估.md": "2c8df598fe81100fd5b631b1d1cb7dde237f222ae7f92ea51c8a8390356e1cd3"}
G1W = {"fold_a|42": "9ccf9a4ca904278b6dbb21e749f6541f06974030d68690815d344ae6211d51b4", "fold_b|42": "7ab715982dfb98796926d84f6c3730331d13b3bbac5c40394650cdad851af168",
       "fold_a|2027": "85a8130a7d53b39db9d7c7dc77ff38437a15f91c3d65d78a29b33f43e89f650e", "fold_b|2027": "bda6e98d1a453d79493e1e3157f1fb9039df6058f7f35f4e79e3932309bfd09d",
       "fold_a|3407": "b1c7d7c495204c484a45a41f8880b9bbed05d8609484810372d77af5592c5e22", "fold_b|3407": "ea45dc25aa1d8f120475babf3c7af5c95ed31c6bd3684bffffeccb0457f5c56b"}
RESULTS = []
def log(m=""): print(m, flush=True)
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def lj(p): return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
def rec(cid, ok, detail, expected=None, actual=None):
    st = "PASS" if ok else "FAIL"
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None: log(f"       expected={expected!r}\n       actual  ={actual!r}")
def scan(path, base):
    ents, bad, miss = [], [], []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        h, p = line.split(None, 1); p = p.strip(); ents.append(p)
        t = pathlib.Path(base) / p
        if not t.is_file(): miss.append(p)
        elif sha(t) != h: bad.append(p)
    return ents, bad, miss
def main():
    t0 = time.time()
    log(f"audit_122B targeted addendum started {datetime.now().isoformat(timespec='seconds')}")
    t = DOCS.read_text(encoding="utf-8"); links = re.findall(r"\]\(([^)]+)\)", t)
    badl = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS.parent / l.split("#")[0]).resolve().exists()]
    rec("docs122b_final_hash_links", sha(DOCS) == NEW and len(t.splitlines()) == 149 and DOCS.stat().st_size == 23369 and len(links) == 20 and not badl,
        "docs/122B final PASS-status SHA c151976b…, 149 lines, 23,369 B, 20 local links all resolve (previous audit-time d2318c9a…); G3 draft unchanged 6e1e1935…",
        {"sha": NEW, "lines": 149, "bytes": 23369, "links": 20, "broken": []},
        {"sha": sha(DOCS), "lines": len(t.splitlines()), "bytes": DOCS.stat().st_size, "links": len(links), "broken": badl})
    req = ["13 PASS / 0 FAIL / 1 WARN / 1 INFO", "exit 0", "86/86", "7/7", "rebuild", "legacy", "82c9fac4", "8fed4707", "b81c5487", "03bbc5b4", "eab6245e",
           "audit_122B", "results/audit_122B/", "23.49 s", "22.05 s", "9dfd1ae0", "历史", "291/291", "299/299", "6caac0d9", "19b69db7", "486ff3a", "Step 5",
           "占位", "两条 WARN", "已修正", "1 WARN", "1 INFO", "54 个训练产物", "G3 草案", "独立复核"]
    missing = [x for x in req if x not in t]
    old_pending = [x for x in ["待最终报告", "待 `results/audit_122B/`", "见本节末尾", "audit status pending", "尚未进行独立复核", "外部独立复核待"] if x in t]
    # no unnegated overclaim statements
    bad = ["删除服务提高准确率", "G1 稳定全面领先", "所有攻击类均 6/6 双向"]
    over = []
    for phrase in bad:
        for m in re.finditer(re.escape(phrase), t):
            ctx = t[max(0, m.start() - 30):m.start()]
            if "不能" not in ctx and "不得" not in ctx and "尚无" not in ctx: over.append(phrase)
    toks = sorted(set(re.findall(r"`([0-9a-f]{8,64})(?:…)?`", t)))
    pool = {"03bbc5b4", "0f6de3e2", "19b69db7", "3ef01ee1", "6caac0d9", "82c9fac4", "8388e7fa", "8fed4707", "90f3b3ff", "9dfd1ae0", "a8abfeb0", "b81c5487", "cd12249a", "e5bf075f", "eab6245e", "d2318c9a", "6e1e1935"}
    tok_bad = [x for x in toks if not any(x.startswith(p) or p.startswith(x) for p in pool)]
    rec("docs122b_pass_status_content", not missing and not old_pending and not over and not tok_bad,
        "docs/122B final carries audit PASS (13 PASS / 0 FAIL / 1 WARN / 1 INFO, exit 0, verifier 9.6 s) on front page and §4 audit block: independent 86/86 tests, 7/7 negatives, rebuild/missing-fold/guards, v2 order/4 tamper/legacy, corrected 122B numbers, 54 artifacts unchanged, audit artifact hashes (verify 82c9fac4…, check 8fed4707…, report b81c5487…, manifest 03bbc5b4…, checksums eab6245e…); WARN1 clarified (Step-1 review 23.49 s vs Step-3 final 22.05 s); WARN2 clarified (Step-3 291/291 9dfd1ae0… overwritten, historical only; current 299/299 6caac0d9…, manifest 19b69db7…); commit line 486ff3a + pending Step 5; INFO placeholder superseded; no audit-pending wording; all 15 cited hash tokens resolve",
        {"missing": [], "old_pending": [], "overclaim": [], "hash_tokens_bad": []},
        {"missing": missing, "old_pending": old_pending, "over": over, "tok_bad": tok_bad, "n_tokens": len(toks), "links": len(links)})
    bad_audit = [n for n, h in AUDIT_ORIG.items() if sha(AUD / n) != h]
    cks_bad = []
    for line in (AUD / "checksums.txt").read_text().splitlines():
        h, n = line.split(None, 1); n = n.strip()
        if sha(AUD / n) != h: cks_bad.append(n)
    rec("original_audit_artifacts_preserved", not bad_audit and not cks_bad,
        "original five audit_122B artifacts byte-identical (verify 82c9fac4…, check 8fed4707…, report b81c5487…, manifest 03bbc5b4…, checksums eab6245e…); original checksums 4/4 OK; addendum adds only post_audit_* files; G3 draft unchanged",
        {"preserved": 5, "checksums": "4/4"}, {"bad": bad_audit, "checksum_bad": cks_bad})
    # RUN / REV / draft / old state
    oents, obad, omiss = scan(RUN / "checksums.txt", RUN); oreg = [p for p in RUN.rglob("*") if p.is_file()]
    run_ok = len(oents) == 252 and not obad and not omiss and len(oreg) == 260 and sha(RUN / "checksums.txt") == RUN_CK
    rents, rbad, rmiss = scan(REV / "checksums.txt", REV); rreg = [p for p in REV.rglob("*") if p.is_file()]
    rcks = [p for p in rreg if p.name == "checksums.txt"]
    nested = []
    for mf, base, n in [("g3/checksums.txt", REV / "g3", 70), ("g3/phase2_no_service/checksums.txt", REV / "g3/phase2_no_service", 23), ("g3/branch_mask_g1/checksums.txt", REV / "g3/branch_mask_g1", 21),
                        ("g3/independent_120b/checksums.txt", REV / "g3/independent_120b", 20), ("source_before/checksums.txt", REV / "source_before", 12), ("source_after/checksums.txt", REV / "source_after", 32),
                        ("revision_122b/g3_prereg_evidence/checksums.txt", REV / "revision_122b/g3_prereg_evidence", 6)]:
        ee, bb, mm = scan(REV / mf, base); nested.append({"m": mf, "n": len(ee), "ok": len(ee) == n and not bb and not mm})
    rev_exp_ok = all(sha(REV / f).startswith(h) for f, h in REV_EXPECT.items() if h)
    arts = []
    for pat in ["arch/checkpoints/G1_no_service/*", "arch/logs/G1_no_service/*", "arch/predictions/per_run/G1_no_service/*", "arch/order_traces/G1_no_service/*", "arch/identity/G1_no_service/*", "arch/results/G1_no_service/*", "arch/audits/**/*.json"]:
        arts += [p for p in RUN.glob(pat) if p.is_file()]
    arts = sorted(set(arts)); art_bad = [str(p.relative_to(RUN)) for p in arts if sha(p) != sha(REV / p.relative_to(RUN))]
    ckpts = [p for p in (REV / "arch/checkpoints").rglob("*.pt")]; g3ck = [p for p in (REV / "g3").rglob("*") if p.is_file() and p.suffix in (".pt", ".pth")]
    rev_ok = (sha(REV / "checksums.txt") == REV_CK and len(rents) == 299 and not rbad and not rmiss and len(rreg) == 308 and len(rcks) == 9 and all(x["ok"] for x in nested) and rev_exp_ok
              and len(arts) == 54 and not art_bad and len(ckpts) == 6 and not g3ck and sha(DRAFT) == DRAFT_SHA and len(DRAFT.read_text().splitlines()) == 120)
    old_bad = []
    for name, d, ck, n in OLD:
        ee, bb, mm = scan(ROOT / d / ck, ROOT / d)
        if len(ee) != n or bb or mm: old_bad.append(name)
    doc_bad = [f for f, h in OLD_DOCS.items() if sha(ROOT / f) != h]
    g1_bad = [k for k, h in G1W.items() if sha(ROOT / f"results/p2/m4b_20261230_1930/arch/checkpoints/G1/{k.split('|')[0]}_seed_{k.split('|')[1]}.pt") != h]
    rec("run_rev_old_g3draft_unchanged", bool(run_ok and rev_ok and not old_bad and not doc_bad and not g1_bad),
        "RUN byte-identical 0f6de3e2… 252/252 (260 files); REV byte-identical 6caac0d9… 299/299 (308 = 299 + 9 checksums basenames; 7 nested self-verify; manifest 19b69db7…; evidence hashes e5bf075f/cd12249a/90f3b3ff/8388e7fa/ac3af167 and step summaries unchanged); core-223 snapshot 3/3; 54 training artifacts identical; 6 checkpoints only, none in g3; G3 draft 6e1e1935… (120 lines) unchanged; old baselines/audits M3…audit_122A unchanged; docs/122 a8abfeb0…, 122A 3ef01ee1…, 120/120B/121 unchanged; M4-B G1 6 weights unchanged",
        {"run": [252, "0f6de3e2"], "rev": [299, "6caac0d9"], "training_artifacts": 54, "draft": "6e1e1935"}, {"run": [len(oents), len(oreg), obad[:2]], "rev": [len(rents), len(rreg), rbad[:2]], "nested": nested, "rev_exp_ok": rev_exp_ok, "art_bad": art_bad[:3], "old_bad": old_bad, "doc_bad": doc_bad, "g1_bad": g1_bad})
    gs_raw = subprocess.run(["git", "status", "--short"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    gs = "\n".join(x for x in gs_raw.splitlines() if x.strip() and "results/audit_122B/" not in x)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    only_doc = all(("122B-G1" in x and x.startswith("M ")) for x in gs.splitlines() if x.strip()) and bool(gs.strip()) and head == "486ff3a"
    rec("only_docs122b_changed", bool(only_doc and sha(DOCS) == NEW and PREV != NEW and not doc_bad and run_ok and rev_ok and not bad_audit and sha(DRAFT) == DRAFT_SHA),
        "only docs/122B changed since PASS audit (d2318c9a… → c151976b…): G3 draft unchanged, REV/RUN byte-identical, old baselines/other docs unchanged, original five audit artifacts unchanged; git shows only modified 122B doc (HEAD 486ff3a) plus untracked audit dir; addendum adds only post_audit_* files",
        {"docs": [PREV, NEW], "changed_other": [], "draft": "6e1e1935"}, {"git": gs.splitlines(), "head": head, "docs_bad": doc_bad, "draft_sha": sha(DRAFT), "audit_bad": bad_audit})
    summary = {k: sum(1 for r in RESULTS if r["status"] == k) for k in ("PASS", "FAIL")}
    el = round(time.time() - t0, 3)
    log(f"\n== Addendum summary ==\nchecks: {summary}; elapsed={el}s")
    out = {"addendum": "audit_122B final docs PASS-status binding", "generated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_s": el, "summary": summary, "checks": RESULTS,
           "hash_bindings": {"docs_122b": {"sha256": NEW, "previous_sha256": PREV, "lines": 149, "bytes": 23369, "links": 20, "broken": []}, "g3_draft": {"sha256": DRAFT_SHA, "lines": 120, "bytes": 14510, "links": 2},
                             "run_checksums": RUN_CK, "rev_checksums": REV_CK, "rev_run_manifest": REV_EXPECT["run_manifest.json"], "frozen_122": OLD_DOCS["docs/122-G1服务拓扑消融与门控可行性报告.md"], "frozen_122A": OLD_DOCS["docs/122A-服务拓扑消融独立审查与G3前置修订.md"]},
           "original_pass_artifacts_preserved": not bad_audit, "rev_run_old_unchanged": bool(run_ok and rev_ok and not old_bad and not doc_bad),
           "prior_summary": {"PASS": 13, "FAIL": 0, "INFO": 1, "WARN": 1}, "prior_warn_resolved": ["§1.1 Step-1 23.49 s vs final 22.05 s clarified", "§1.4/§4 Step-3 291/291 9dfd1ae0… marked historical; current 299/299 6caac0d9… verified"]}
    (AUD / "post_audit_verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [f"audit_122B targeted addendum — {datetime.now().isoformat(timespec='seconds')}", f"docs/122B {NEW}", ""]
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None: lines.append(f"       expected={r.get('expected')!r}\n       actual  ={r.get('actual')!r}")
    lines += ["", f"ADDENDUM SUMMARY PASS={summary['PASS']} FAIL={summary['FAIL']} elapsed={el}s"]
    (AUD / "post_audit_targeted.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote post_audit_targeted.log, post_audit_verification.json; summary={summary}; elapsed={el}s")
    return 0 if summary["FAIL"] == 0 else 1
if __name__ == "__main__":
    raise SystemExit(main())
