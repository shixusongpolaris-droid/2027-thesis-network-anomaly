#!/usr/bin/env python3
"""Final-state addendum for audit_116: docs/116 audit-status update (62c49407 -> 80ad2d75).

Original 5 PASS artifacts are preserved byte-identical. Frozen verify.py is
imported read-only with DOCS116_SHA overridden; all non-test sections rerun.
Writes only post_audit_addendum.md, post_audit_verification.json,
post_audit_targeted.log, post_audit_checksums.txt (and this script).
"""
from __future__ import annotations
import contextlib, hashlib, importlib.util, io, json, pathlib, re, shutil, sys, time

AUD = pathlib.Path(__file__).resolve().parent
ROOT = AUD.parents[1]
M4A = ROOT / "results/p2/m4a_20261230_1640"
M3 = ROOT / "results/p2/m3_20261230_1400"
DOCS = ROOT / "docs/116-M4A实验报告.md"
NEW_DOCS = "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf"
OLD_DOCS = "62c49407ad13498ccc57ee00497e3af6d0027d20cf4ddf5f4f2b1aed11fe853f"
PASS_DOCS = "dafe254fae0b629b2a26cbbba376acccd0c2dc59d49a30430451435e4a944527"
ORIGINAL_PASS = {
    "verify.py": "3ca769f1bcb6b35468a128d24d780a9f1e6e9dca943bb8e2ea2533e49672df4e",
    "check.txt": "0501db95aa7fb18343040da1bf618ce1edb288ffa3046c08e74b03ec2ffddbfe",
    "report.md": "ebbee9df9a7d82bc9fdfaad7e043b2de102ca92d7f24146b36173527e82878e4",
    "manifest.json": "0a851853ac1203b96047fb3071b55f111932a56e2fef41fd3243ceadd4831e33",
    "checksums.txt": "b0dd1f237a782416d97d5e228b62725bf62926b7aebea1f50b5191f682d9e582",
}
M4A_CKSUM = "5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138"
M3_CKSUM = "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51"
M3_TRAIN = "52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5"
DROP = {"docs116_hash_links", "docs116_content_claims"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def load_json(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

def main():
    t0 = time.time()
    tmp = AUD / ".addendum_tmp"
    if tmp.exists(): shutil.rmtree(tmp)
    tmp.mkdir()
    spec = importlib.util.spec_from_file_location("audit116_frozen_verify", AUD / "verify.py")
    v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
    v.DOCS116_SHA = NEW_DOCS
    v.OUT = tmp
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fr = v.section_frozen(); tech = v.section_technical(fr); sc = v.section_scoring(fr, tech); docs = v.section_docs(fr, tech, sc)
    kept = [r for r in v.RESULTS if r["id"] not in DROP]
    dropped = [(r["id"], r["status"]) for r in v.RESULTS if r["id"] in DROP]
    final = []
    def rec(cid, ok, detail, expected=None, actual=None, status=None):
        st = status or ("PASS" if ok else "FAIL")
        final.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    doc = DOCS.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", doc)
    broken = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS.parent / l.split("#")[0]).resolve().exists()]
    req = ["M4A-zero-service-attrs-shuffle", "0.752639", "0.844029", "0.792089", "0.791005", "0.892902", "0.789666", "0.575348",
           "0.001184", "37,760", "22.775%", "0.68532", "0.77011", "0.76027", "0.52557", "0.768691", "0.745171", "0.739161",
           "0.638153", "−0.09907", "−0.08395", "−0.20815", "−0.17422", "+0.02719", "+0.14310", "−0.49155", "148,278",
           "1,820,455", "704,192", "166,237", "23.61%", "77", "6/6", "60", "M3 冠军/排名不变", "M4-B", "未启动", "M5",
           "不是独立验证", "schedule-supported", "97.04%", "31.87%", "39.35%", "69.26%", "3.657%", "71,303",
           "22 PASS / 0 FAIL / 0 INFO / 0 WARN", "70.6 s", "4/4 OK"]
    miss = [t for t in req if t not in doc]
    pending = [l.strip() for l in doc.splitlines() if any(x in l for x in ["待其最终", "pending", "待独立复核", "进行中", "audit_116`（`p2-verifier`）正在"])]
    checks = {
        "negative_conclusion": "该 2×2 组合没有稳定收益" in doc and "负面" in doc,
        "tech_pass": "6/6 完成，0 失败" in doc and "最大概率差 **0.0**" in doc and "类别翻转 **0**" in doc and "77 个 epoch" in doc,
        "interaction_negative": "−0.09907" in doc and "−0.20815" in doc and "−0.17422" in doc and "+0.02719" in doc,
        "seeds_all_retained": "六次全部保留" in doc and "没有按成绩提前停止" in doc,
        "ext_group_not_ranking": "不替换 M3" in doc and "不能用于训练/选模/改冠军" in doc and "同源开发诊断" in doc,
        "m3_unchanged": "M3 冠军/排名不变" in doc and "M3 原协议、代码、prepared、权重、日志、排名和运行目录未修改" in doc,
        "not_started": "M4-B、VM、长测、全量重训、M5 均未启动" in doc and "M5 仍 blocked" in doc,
        "clock_limit": "schedule-supported, minute-start simulated, not packet-verified" in doc and "无 CICIDS2017 PACP" not in doc and "无 CICIDS2017 PCAP" in doc,
        "boundary": "不是独立验证" in doc and "早停使用折内验证标签" in doc and "共享 session/host/service" in doc,
        "pass_recorded": "**PASS，22 PASS / 0 FAIL / 0 INFO / 0 WARN**" in doc and "**PASS：22 PASS / 0 FAIL / 0 INFO / 0 WARN**" in doc,
        "scope_caveats_in_doc": "回放使用冻结 prepared 缓存+项目模型工厂" in doc and "负例注入未重复执行" in doc,
    }
    fids = {r["id"]: r["status"] for r in kept}
    tables_ok = fids.get("docs116_tables_spotcheck") == "PASS"
    rec("docs116_final_state",
        sha(DOCS) == NEW_DOCS and len(doc.splitlines()) == 178 and len(doc.encode()) == 24558 and len(links) == 19 and not broken
        and not miss and not pending and all(checks.values()) and tables_ok,
        "docs/116 SHA 80ad2d75… (178 lines, 24,558 B, 19 links/0 broken): audit PASS status added in §0 bullet and §7 (22 PASS / 0 FAIL / 0 INFO / 0 WARN, 70.6 s, audit checksums 4/4 OK, independent checks/scope caveats); no pending/待其最终 text; all numeric tokens (M4A 0.752639, per-seed, seed3407 fold_b, group 0.68532, extended 0.768691, interaction values, 148,278/1,820,455/704,192/71,303/166,237/23.61% etc.) and negative-conclusion/boundary claims unchanged; table spot-checks pass",
        {"sha": NEW_DOCS, "lines": 178, "bytes": 24558, "links": 19, "pending": 0, "missing": []},
        {"missing": miss, "pending": pending, "checks": checks, "tables": tables_ok})
    key_ids = ["m3_run_untouched", "m3_ranking_unchanged", "m4a_checksums_60", "m4a_manifest_6tasks", "m4a_task_artifacts",
               "m4a_config_entry", "frozen_baseline_91", "pilot_then_rest_and_resume", "no_extra_training", "input_equivalence",
               "order_traces_77", "oof_6run_3merged", "checkpoint_replay_6", "main_table_180", "group_equal_148278",
               "extended_original_match", "extended_1820455", "interaction_2x2", "docs116_exists", "docs116_tables_spotcheck"]
    kst = {r["id"]: r["status"] for r in kept if r["id"] in key_ids}
    rec("numeric_tables_and_tech_unchanged", all(kst.get(i) == "PASS" for i in key_ids) and len(kst) == len(key_ids),
        "all independent recomputations still pass unchanged: 6/6 tasks, 60/60 checksums, 77/77 order epochs, independent replay 0.0/0 (2,112,576 rows), main 48/48, per-fold class 120/120, group-equal 48/48 (148,278 groups), extended 48/48 (1,820,455, original match 704,192 flips 0), interaction 42+22 rows; only docs audit-status text changed",
        {"all_pass": True}, {"failed": [i for i in key_ids if kst.get(i) != "PASS"], "n": len(kst)})
    op_ok = all(sha(AUD / f) == h for f, h in ORIGINAL_PASS.items())
    ck_bad = []
    for line in (AUD / "checksums.txt").read_text().splitlines():
        h, p = line.split(None, 1); p = p.strip()
        if sha(AUD / p) != h: ck_bad.append(p)
    rec("original_pass_artifacts_preserved", op_ok and not ck_bad,
        "original PASS artifacts preserved byte-identical (verify.py 3ca769f1…, check.txt 0501db95…, report.md ebbee9df…, manifest.json 0a851853…, checksums.txt b0dd1f23…); original audit checksums 4/4 OK; addendum files are separate",
        {"original_5": True, "checksums_4_4": True}, {"preserved": op_ok, "ck_bad": ck_bad})
    rec("run_dir_and_no_training",
        sha(M4A / "checksums.txt") == M4A_CKSUM and sha(M3 / "checksums.txt") == M3_CKSUM and sha(ROOT / "scripts/p2/m3_train.py") == M3_TRAIN
        and len([p for p in (ROOT / "results/p2").glob("m4*")]) == 2,
        "M4-A run and M3 run untouched: M4-A checksums 5dd41d91… (60/60), M3 8863527d… (449/449), m3_train 52af8e41…; only m4_preflight + m4a dirs; training 0 beyond the 6 M4-A runs",
        {"m4a_checksums": M4A_CKSUM, "m3_checksums": M3_CKSUM}, {"m4a": sha(M4A / "checksums.txt"), "m3": sha(M3 / "checksums.txt")})
    allres = kept + final
    summary = {k: 0 for k in ("PASS", "FAIL", "INFO", "WARN")}
    for r in allres: summary[r["status"]] = summary.get(r["status"], 0) + 1
    lines = ["Final-state addendum targeted verification (audit_116; frozen PASS verify.py imported read-only; docs audit-status records replaced)",
             f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}",
             f"docs/116 sha256={sha(DOCS)} (expected {NEW_DOCS}; previous {OLD_DOCS}; original PASS {PASS_DOCS})",
             f"replaced audit-state records: {dropped}", ""]
    for r in allres:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r['expected']!r}"); lines.append(f"       actual  ={r['actual']!r}")
    lines += ["", "== Addendum summary ==", f"checks: {summary}; elapsed={time.time()-t0:.1f}s",
              "all FAIL-able addendum checks passed" if summary["FAIL"] == 0 else "FAILED: " + ", ".join(r["id"] for r in allres if r["status"] == "FAIL"),
              "tests/scoring inherited from frozen PASS run (no code/test/raw/run change; independent recomputation rerun above passed)"]
    logp = AUD / "post_audit_targeted.log"; logp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ev = {
        "addendum_id": "audit_116_post_audit_addendum", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reason": "After audit_116 PASS (22/0/0/0, 70.6 s), lead added audit PASS status to docs/116 (§0 bullet, §7 pending->PASS details) with no numeric/table/run change. Original 5 PASS artifacts preserved byte-identical; this addendum binds final docs/116 80ad2d75 and confirms all technical/numeric/table results unchanged.",
        "hash_bindings": {"docs_116": {"sha256": NEW_DOCS, "bytes": len(doc.encode()), "lines": len(doc.splitlines()), "previous_addendum_sha256": OLD_DOCS, "original_pass_sha256": PASS_DOCS},
                          "m4a_checksums": sha(M4A / "checksums.txt"), "m3_checksums": sha(M3 / "checksums.txt"), "m3_train": sha(ROOT / "scripts/p2/m3_train.py")},
        "original_pass_artifact_hashes": ORIGINAL_PASS, "original_pass_artifacts_preserved": op_ok,
        "checks": {"summary": summary, "failed": [r["id"] for r in allres if r["status"] == "FAIL"], "warnings": [r["id"] for r in allres if r["status"] == "WARN"], "replaced": dropped, "results": allres},
        "changes_bound": {"docs_116": "audit PASS status added: §0 bullet (22 PASS / 0 FAIL / 0 INFO / 0 WARN, 70.6 s, 4/4 checksums, independent checks) and §7 (PASS details + scope caveats); no pending text; numeric claims/tables/links unchanged",
                          "run": "M4-A run untouched (60/60 checksums, 5dd41d91…); M3 untouched (449/449, 8863527d…, m3_train 52af8e41…); training 0 beyond 6 M4-A runs"},
        "timing_s": round(time.time() - t0, 1), "log_file": "results/audit_116/post_audit_targeted.log", "log_sha256": sha(logp),
        "addendum_artifacts": ["post_audit_addendum.py", "post_audit_targeted.log", "post_audit_verification.json", "post_audit_addendum.md", "post_audit_checksums.txt"],
        "caveat": "Byte-level diff vs the previous docs/116 copy is not available (only hashes retained); check rests on all numeric/table recomputation and docs checks passing, PASS tokens present, pending absent, and direct inspection of the updated regions.",
    }
    def _js(o):
        if hasattr(o, "item"):
            return o.item()
        return str(o)
    jp = AUD / "post_audit_verification.json"; jp.write_text(json.dumps(ev, ensure_ascii=False, indent=2, default=_js) + "\n", encoding="utf-8")
    md = f"""# Post-audit addendum — final-state binding (audit_116)

Addendum to the PASS audit in this directory (22 PASS / 0 FAIL / 0 INFO / 0 WARN, 70.6 s; exit 0), generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}.

## Why an addendum

After PASS, lead added audit PASS status to docs/116 only (§0 new bullet: PASS 22/0/0, 70.6 s, 4/4 checksums, key independent checks; §7 updated from pending to PASS details + scope caveats). No numeric, table, run, config or script change. The original 5 PASS audit artifacts (`verify.py`, `check.txt`, `report.md`, `manifest.json`, `checksums.txt`) are preserved **byte-identical**; this addendum binds the final docs/116 hash.

## Hash bindings

| item | SHA-256 |
|---|---|
| docs/116 `docs/116-M4A实验报告.md` (final, 178 lines, 24,558 bytes, 19 links / 0 broken) | `{NEW_DOCS}` |
| docs/116 before audit-status update | `{OLD_DOCS}` |
| docs/116 at original PASS audit | `{PASS_DOCS}` |
| M4-A `checksums.txt` (unchanged, 60/60) | `{M4A_CKSUM}` |
| M3 `checksums.txt` (unchanged, 449/449) | `{M3_CKSUM}` |
| frozen `scripts/p2/m3_train.py` (unchanged) | `{M3_TRAIN}` |

## Re-verification result

Frozen `verify.py` was imported read-only with DOCS116_SHA overridden; all sections (frozen/technical/scoring/docs) rerun. The two docs records that intentionally changed (`docs116_hash_links` stale detail, `docs116_content_claims` pending wording) were replaced by final-state checks.

- Addendum checks: **{summary['PASS']} PASS, {summary['FAIL']} FAIL, {summary['WARN']} WARN** (elapsed {time.time()-t0:.1f} s).
- **docs/116 final**: SHA `{NEW_DOCS}`, 178 lines, 24,558 bytes, 19 links / 0 broken; records **PASS 22/0/0/0, exit 0, 70.6 s, audit checksums 4/4 OK** in §0 and §7, with independent-check and scope-caveat details; no pending/待其最终 text; all numeric claims (M4A 0.752639/per-seed 0.892902/0.789666/0.575348; seed3407 fold_b DoS 0.001184, normal-FP 37,760 (22.775%); group 0.68532; extended 0.768691; interaction −0.09907/−0.08395/−0.20815/−0.17422/+0.02719/+0.14310/−0.49155; 148,278/1,820,455/704,192/71,303/166,237/23.61%) and negative conclusion/boundaries unchanged; table spot-checks pass.
- **Technical/scoring unchanged**: independent recomputation rerun passes for 6/6 tasks, 60/60 checksums, 77/77 order epochs, replay 0.0/0 (2,112,576 rows), main 48/48, per-fold class 120/120, group-equal 48/48 (148,278 groups), extended 48/48 (1,820,455; original match 704,192 flips 0), interaction 42+22 rows.
- **Runs untouched**: M4-A checksums `5dd41d91…` (60/60), M3 `8863527d…` (449/449), `m3_train.py` `52af8e41…`; only m4_preflight + m4a dirs; no M4-B/VM/long/full-retrain/M5.
- **Original PASS artifacts preserved**: verify.py `3ca769f1…`, check.txt `0501db95…`, report.md `ebbee9df…`, manifest.json `0a851853…`, checksums.txt `b0dd1f23…`; original audit checksums 4/4 OK.

## Caveat

Byte-level diff vs the pre-update docs/116 copy is not available (only hashes retained); the check rests on all numeric/table recomputation and docs checks passing, PASS tokens present, pending text absent, and direct inspection of the updated regions. No data, table or run-directory change occurred.

## Addendum artifacts

- `post_audit_addendum.py` (this verifier)
- `post_audit_targeted.log`
- `post_audit_verification.json`
- `post_audit_addendum.md` (this file)
- `post_audit_checksums.txt` (original 5 + addendum 4; original `checksums.txt` stays 4/4 OK)

No edits outside `results/audit_116/`; docs/116, run dir and old results were not modified by the auditor.
"""
    (AUD / "post_audit_addendum.md").write_text(md, encoding="utf-8")
    files = ["verify.py", "check.txt", "report.md", "manifest.json", "checksums.txt",
             "post_audit_addendum.py", "post_audit_targeted.log", "post_audit_verification.json", "post_audit_addendum.md"]
    (AUD / "post_audit_checksums.txt").write_text("\n".join(f"{sha(AUD / f)}  {f}" for f in files) + "\n", encoding="utf-8")
    print("\n".join(lines[-10:])); print(f"wrote addendum files; summary={summary}; elapsed={time.time()-t0:.1f}s")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if summary["FAIL"] == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
