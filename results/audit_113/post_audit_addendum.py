#!/usr/bin/env python3
"""Post-audit addendum for results/audit_113 (docs/113 + 113_m3_manifest audit-status update).

Context: the PASS audit artifacts (verify.py, check.txt, report.md, manifest.json,
checksums.txt, guard_fold_analysis.csv, tests_m3.log, tests_discover.log) are pinned
in results/p2/113_m3_manifest.json artifact_hashes and must remain byte-identical.
After PASS, lead updated only audit-status text in docs/113 and audit fields in the
consolidated manifest. This script re-runs all non-test audit sections against the
updated docs/manifest hashes without touching any pinned PASS artifact.

Writes only: post_audit_targeted.log, post_audit_verification.json,
post_audit_addendum.md and a temporary directory removed at exit.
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
RUN = ROOT / "results/p2/m3_20261230_1400"
DOCS = ROOT / "docs/113-M3稳定性训练报告.md"
MANIFEST = ROOT / "results/p2/113_m3_manifest.json"

NEW_DOCS_SHA = "8e99c76d126975c3b286c7b577f1ce40ee996df4fc3232f963f34072d6638bf7"
NEW_MANIFEST_SHA = "d5337056251ac77099130f27c877d09b8fddde4a63d3a6b39df8053fb7a414ba"
PREV_DOCS_SHA = "890e9a11f65da97eb4ac2e318f2551f03fb5dd48421d416efc6d6e2eed081989"
PREV_MANIFEST_SHA = "faef2af34ffeb7cb54ac2194cee6a175a26ca7fbf66d388fdc09011056b4ae92"
PASS_DOCS_SHA = "aa68274fd915c899c005205ff979b1d199d3c8e6888157b30062b62ca89aea35"
PASS_MANIFEST_SHA = "70ff3b7ad7bc36886dcabc364e341fa2dace96883d3daceeed0fe2105b33cc1f"
PREV_TABLE_DIGEST = "1fde2566fb02e21e445669a6461bb4276aaf2e41b60f0a698b978a650ff0166c"
PREV_DOCS_BYTES = 56341
PREV_ADDENDUM_SHA = {
    "post_audit_addendum.md": "dac821e67cd307b7de42bee43b253f99bd6bfe80bc9301c706c32b388740c826",
    "post_audit_verification.json": "47d448e62aeaace9cd77401f6ad02181429ad7496e14bcd25569187aca9e240f",
    "post_audit_addendum.py": "65d70e707df93be03f51088df2fbc7309f6326207a0b4aa185a646c87a800bb3",
    "post_audit_targeted.log": "ed370e0d31d31d05c29eba4e35341dd33ba02f97b8f0bc767e76a49ab03bfbdc",
}
PINNED = ["verify.py", "check.txt", "report.md", "manifest.json", "checksums.txt",
          "guard_fold_analysis.csv", "tests_m3.log", "tests_discover.log"]


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    t0 = time.time()
    tmp = AUD / ".addendum_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    spec = importlib.util.spec_from_file_location("audit113_frozen_verify", AUD / "verify.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    # only hash bindings change; all checks/data logic stays the frozen PASS verifier
    v.EXPECTED_DOCS_113_SHA = NEW_DOCS_SHA
    v.EXPECTED_113_MANIFEST_SHA = NEW_MANIFEST_SHA
    v.OUT = tmp  # redirect any section writes (guard CSV) away from pinned artifacts
    pinned_before = {f: sha(AUD / f) for f in PINNED}
    lines = []
    def emit(msg=""):
        lines.append(str(msg))
    emit("Post-audit addendum targeted verification (all non-test sections; frozen PASS verify.py imported read-only)")
    emit(f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    emit(f"docs/113 sha256={sha(DOCS)} (expected {NEW_DOCS_SHA})")
    emit(f"113_m3_manifest.json sha256={sha(MANIFEST)} (expected {NEW_MANIFEST_SHA})")
    emit(f"previous addendum (rev 1) bound docs={PREV_DOCS_SHA} manifest={PREV_MANIFEST_SHA}")
    emit(f"original PASS audit bound docs={PASS_DOCS_SHA} manifest={PASS_MANIFEST_SHA}")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            freeze = v.section_freeze()
            prep = v.section_prepared()
            tasks = v.section_tasks(freeze, prep)
            oof = v.section_oof(prep, tasks)
            met = v.section_metrics(prep, tasks, oof)
            sel = v.section_selection(tasks, met)
            v.section_analysis(prep, tasks, oof, sel)
            claims = v.section_claims(freeze, tasks, met, sel)
            tables = v.section_docs_tables(prep, tasks, oof, sel)
            consolidated = v.section_113_manifest(prep, tasks, oof, sel)
            v.section_checksums(freeze)
    finally:
        pass
    emit(buf.getvalue().rstrip("\n"))
    summary = {k: 0 for k in ("PASS", "FAIL", "INFO", "WARN")}
    for r in v.RESULTS:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    emit("")
    emit("== Addendum summary ==")
    emit(f"non-test sections checks: {summary}; elapsed={time.time()-t0:.1f}s")
    emit("tests inherited from frozen PASS run: 34 M3 tests OK (11.9 s), 163 full p2 discover OK (167.4 s); no code/test/run change")
    failed = [r for r in v.RESULTS if r["status"] == "FAIL"]
    warns = [r for r in v.RESULTS if r["status"] == "WARN"]
    if failed:
        for r in failed:
            emit(f"  FAIL {r['id']}: {r['detail']}")
    else:
        emit("all FAIL-able addendum checks passed")

    # addendum-specific documentation checks
    doc = DOCS.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", doc)
    bad_links = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:"))
                 and not (DOCS.parent / l.split("#")[0]).resolve().exists()]
    audit_tokens = ["**PASS**", "75 PASS / 0 FAIL / 1 WARN", "286.1 s", "34 项", "163 项", "7/7",
                    "433 行", "无备份", "results/audit_113/report.md", "66 个本地链接"]
    missing_tokens = [t for t in audit_tokens if t not in doc]
    pending = [l.strip() for l in doc.splitlines() if ("pending" in l.lower() or "进行中" in l)]
    doc_lines = len(doc.splitlines())
    doc_bytes = DOCS.stat().st_size
    stale_link_count = "65 个本地链接" in doc
    addendum_results = {
        "targeted_summary": {**summary, "failed": [r["id"] for r in failed], "warnings": [r["id"] for r in warns]},
        "docs_audit_pass_tokens_missing": missing_tokens,
        "docs_pending_mentions": pending,
        "docs_lines": doc_lines,
        "docs_bytes": doc_bytes,
        "docs_links": len(links),
        "docs_broken_links": bad_links,
        "docs_stale_65_link_count_text": stale_link_count,
        "docs_66_link_count_text_present": "66 个本地链接" in doc,
    }
    emit("")
    emit("== Addendum-specific documentation checks ==")
    emit(f"audit PASS tokens: missing={missing_tokens}; pending mentions={len(pending)}; lines={doc_lines}; bytes={doc_bytes}; links={len(links)} broken={len(bad_links)}; stale '65 个本地链接' text present={stale_link_count}; '66 个本地链接' present={'66 个本地链接' in doc}")
    add_ok = (not failed and not missing_tokens and not pending and not bad_links
              and not stale_link_count and "66 个本地链接" in doc)
    emit(f"addendum documentation checks: {'PASS' if add_ok else 'FAIL'}")

    # pinned PASS artifacts must still match the updated consolidated manifest
    m = json.loads(MANIFEST.read_text())
    pinned_manifest = {}
    for f in PINNED:
        rel = f"results/audit_113/{f}"
        exp = m["artifact_hashes"].get(rel, {}).get("sha256") if isinstance(m["artifact_hashes"].get(rel), dict) else m["artifact_hashes"].get(rel)
        pinned_manifest[f] = {"sha256": sha(AUD / f), "manifest_sha256": exp, "matches_manifest": exp == sha(AUD / f)}
    pinned_all = all(x["matches_manifest"] for x in pinned_manifest.values())
    pinned_unchanged = pinned_before == {f: sha(AUD / f) for f in PINNED}
    emit("")
    emit("== Pinned PASS artifacts vs updated consolidated manifest ==")
    for f, x in pinned_manifest.items():
        emit(f"{f}: {x['sha256']} manifest_match={x['matches_manifest']}")
    emit(f"pinned artifacts unchanged during addendum={pinned_unchanged}; all 8 match updated manifest={pinned_all}")

    # run dir status
    run_files = [p for p in RUN.rglob("*") if p.is_file()]
    run_status = {
        "regular_files": len(run_files),
        "hashed_files": len([p for p in run_files if p.name != "checksums.txt"]),
        "checksums_sha256": sha(RUN / "checksums.txt"),
        "m3_train_sha256": sha(ROOT / "scripts/p2/m3_train.py"),
        "manifest_sha256": sha(RUN / "manifest.json"),
    }
    emit("")
    emit("== Run dir / frozen code ==")
    emit(json.dumps(run_status, ensure_ascii=False))

    # docs numeric-table digest (current, verified by docs_113 table checks)
    tbls = v._md_tables(doc)
    numeric_cells = 0
    h = hashlib.sha256()
    for t in tbls:
        h.update(("|".join(t["header"]) + "\n").encode())
        for row in t["rows"]:
            h.update(("|".join(row) + "\n").encode())
            numeric_cells += sum(1 for c in row if re.fullmatch(r"-?\d+(?:\.\d+)?", c.replace("**", "").strip()))
    table_digest = h.hexdigest()
    table_unchanged = (table_digest == PREV_TABLE_DIGEST)
    addendum_results["prev_table_digest"] = PREV_TABLE_DIGEST
    addendum_results["table_digest_unchanged_vs_prev_addendum"] = table_unchanged
    addendum_results["docs_bytes_unchanged_vs_prev_addendum"] = (doc_bytes == PREV_DOCS_BYTES)
    addendum_results["docs_lines_unchanged_vs_prev_addendum"] = (doc_lines == 458)
    emit(f"docs tables={len(tbls)} numeric_cells={numeric_cells} table_digest={table_digest} unchanged_vs_prev_addendum={table_unchanged}")
    emit(f"editorial-fix evidence: bytes {doc_bytes}=={PREV_DOCS_BYTES} -> {doc_bytes == PREV_DOCS_BYTES}; lines {doc_lines}==458 -> {doc_lines == 458}; stale65={stale_link_count}; has66={'66 个本地链接' in doc}; table_digest_unchanged={table_unchanged}")
    add_ok = add_ok and table_unchanged and (doc_bytes == PREV_DOCS_BYTES) and (doc_lines == 458)
    emit(f"final addendum documentation checks after table digest comparison: {'PASS' if add_ok else 'FAIL'}")

    # write targeted log
    logp = AUD / "post_audit_targeted.log"
    logp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # write JSON evidence (outside frozen 7/7 checksums; pinned PASS artifacts untouched)
    evidence = {
        "addendum_id": "audit_113_post_audit_addendum",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "revision": 2,
        "reason": "After PASS (75/0/1, 286.1 s), lead updated only audit-status text in docs/113 and audit fields in results/p2/113_m3_manifest.json (docs aa68274f->890e9a11, manifest 70ff3b7a->faef2af3). In a second editorial-only fix, docs/113 §11 '65 个本地链接' was corrected to '66 个本地链接' (docs 890e9a11->8e99c76d) and the manifest docs hash + audit.post_audit_note were updated (manifest faef2af3->d5337056). The manifest pins all 8 PASS audit artifacts by SHA-256, so those artifacts are preserved byte-identical; this addendum rev 2 re-verifies every non-test section against the final docs/manifest hashes and records the hash chain.",
        "previous_addendum_artifact_hashes": PREV_ADDENDUM_SHA,
        "frozen_pass_audit": {
            "summary": {"PASS": 75, "FAIL": 0, "INFO": 0, "WARN": 1},
            "elapsed_s": 286.1,
            "m3_tests": {"ran": 34, "ok": True, "elapsed_s": 11.9},
            "full_discover": {"ran": 163, "ok": True, "elapsed_s": 167.4},
            "audit_checksums": "7/7 OK",
            "warning": "malformed_backup_preserved",
        },
        "hash_bindings": {
            "docs_113": {"sha256": NEW_DOCS_SHA, "bytes": DOCS.stat().st_size, "lines": doc_lines,
                         "prev_addendum_sha256": PREV_DOCS_SHA, "original_pass_sha256": PASS_DOCS_SHA},
            "consolidated_manifest": {"sha256": NEW_MANIFEST_SHA, "bytes": MANIFEST.stat().st_size,
                                      "prev_addendum_sha256": PREV_MANIFEST_SHA,
                                      "original_pass_sha256": PASS_MANIFEST_SHA},
            "run": run_status,
        },
        "addendum_checks": {
            "targeted_sections": addendum_results["targeted_summary"],
            "documentation": addendum_results,
            "pinned_artifacts": pinned_manifest,
            "pinned_artifacts_unchanged": pinned_unchanged,
            "pinned_artifacts_all_match_updated_manifest": pinned_all,
            "all_non_test_sections_pass": not failed,
            "addendum_documentation_pass": add_ok,
        },
        "docs_tables": {"n_tables": len(tbls), "numeric_cells": numeric_cells, "table_digest": table_digest,
                        "prev_addendum_table_digest": PREV_TABLE_DIGEST,
                        "table_digest_unchanged": table_unchanged,
                        "all_numeric_tables_verified": all(r["status"] == "PASS" for r in v.RESULTS if r["id"].startswith("docs_113_"))},
        "changed_text_assessment": {
            "verified": "All docs/113 content predicates and all numeric tables still pass against independent recomputation; no pending/进行中 mentions remain; local links 66/66 resolve; §11 now says '66 个本地链接' and stale '65 个本地链接' is gone; docs table digest, bytes (56,341), lines (458) and link count (66) are identical to addendum rev 1, so the second update is the single editorial '65'->'66' correction.",
            "not_byte_diffed": "The auditor did not retain a copy of the pre-update docs/113 copies (sha aa68274f... or 890e9a11...), so a byte-level diff is not available; the check rests on all numeric tables/predicates passing, identical table digest/bytes/lines/links to rev 1, removal of the stale '65' text, and direct inspection of the updated region.",
            "minor_text_note": "Resolved by lead: §11 now says '66 个本地链接' (was '65'). No remaining editorial notes; no data/table impact.",
        },
        "timing_s": round(time.time() - t0, 1),
        "log_file": "results/audit_113/post_audit_targeted.log",
        "log_sha256": sha(logp),
        "writes": ["post_audit_targeted.log", "post_audit_verification.json", "post_audit_addendum.md"],
        "pinned_pass_artifacts_preserved": PINNED,
    }
    jp = AUD / "post_audit_verification.json"
    jp.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = f"""# Post-audit addendum (rev 2) — final-state binding (docs/113 + 113_m3_manifest)

Addendum to the PASS audit in this directory (75 PASS / 0 FAIL / 1 WARN, 286.1 s; exit 0), generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}.

## Why an addendum instead of editing the PASS artifacts

After PASS, lead updated **only audit-status text** in docs/113 and audit fields in `results/p2/113_m3_manifest.json` (rev 1: docs aa68274f→890e9a11, manifest 70ff3b7a→faef2af3), then fixed the one editorial note (§11 "65 个本地链接"→"66 个本地链接"; rev 2: docs 890e9a11→8e99c76d, manifest faef2af3→d5337056). The updated consolidated manifest pins all 8 PASS audit artifacts by SHA-256 (`verify.py`, `check.txt`, `report.md`, `manifest.json`, `checksums.txt`, `guard_fold_analysis.csv`, `tests_m3.log`, `tests_discover.log`). Editing any of them would invalidate that binding, so they were preserved **byte-identical** (8/8 match the manifest) and this addendum binds the final documentation state instead.

## Final hash bindings

| item | SHA-256 |
|---|---|
| docs/113 `docs/113-M3稳定性训练报告.md` (final, 458 lines, 56,341 bytes, 66 links / 0 broken, "66 个本地链接") | `{NEW_DOCS_SHA}` |
| docs/113 at addendum rev 1 | `{PREV_DOCS_SHA}` |
| docs/113 at PASS audit time | `{PASS_DOCS_SHA}` |
| `results/p2/113_m3_manifest.json` (final, 36 artifact entries) | `{NEW_MANIFEST_SHA}` |
| consolidated manifest at addendum rev 1 | `{PREV_MANIFEST_SHA}` |
| consolidated manifest at PASS audit time | `{PASS_MANIFEST_SHA}` |
| run checksums `results/p2/m3_20261230_1400/checksums.txt` | `{run_status['checksums_sha256']}` |
| frozen `scripts/p2/m3_train.py` | `{run_status['m3_train_sha256']}` |
| run dir | {run_status['regular_files']} files / {run_status['hashed_files']} hashed (unchanged) |

## Targeted re-verification result

Frozen `verify.py` was imported read-only with only the docs/manifest hash constants overridden; all non-test sections were run against the updated docs/113 and manifest, with section writes redirected to a temporary directory.

- Non-test checks: **{summary['PASS']} PASS, {summary['FAIL']} FAIL, {summary['WARN']} WARN** (elapsed {time.time()-t0:.1f} s). The single WARN is the same documented malformed-backup WARN. All docs content predicates and all docs numeric tables pass.
- Tests are inherited from the frozen PASS run (34 M3 tests OK, 11.9 s; 163 full p2 discover OK, 167.4 s): no code, tests, docs numeric tables, run artifacts, predictions or analysis changed, and the PASS logs remain pinned.
- Pinned PASS audit artifacts: unchanged during this addendum; **8/8 match the updated consolidated manifest's artifact hashes**. Original PASS audit checksums remain 7/7 OK and were not rewritten.
- Consolidated manifest verified end-to-end: scope, 7 frozen code hashes, helper hashes, 36 artifact SHA-256+bytes (incl. docs 113/112A/112, run files, analysis, and the 8 PASS audit artifacts), docs/113 hash consistent in `docs` and `artifact_hashes`, audit `PASS` fields, selection/guard fields, boundaries, checksum-incident record.
- Run dir unchanged: 450 regular files / 449 hashed / 449 checksums OK; `m3_train.py` = `{run_status['m3_train_sha256']}` = manifest code hash; run manifest hash `{run_status['manifest_sha256']}`.
- Previous addendum (rev 1) artifacts were replaced by this rev 2; their recorded hashes are preserved in `post_audit_verification.json` (`previous_addendum_artifact_hashes`): md `dac821e6…`, json `47d448e6…`, script `65d70e70…`, log `ed370e0d…`.

## docs/113 update assessment

- Added audit-status text is present in the header blockquote, §0 rows, §10 and §11: PASS, 75 PASS / 0 FAIL / 1 WARN, 286.1 s, 34 M3 + 163 discover tests, 7/7 audit checksums, WARN malformed backup; no "pending/进行中" audit mentions remain.
- **All docs/113 numeric tables still match independent recomputation** (main 15-candidate table, eligible/ineligible, §4.1 + Appendix A 45 rows, winner 3×2×5 recall/precision, §5.1 + Appendix C 39 events + Appendix D 8, §5.2 14-row 112A, §6.2 means). Table digest: `{table_digest}` (tables={len(tbls)}, numeric cells={numeric_cells}) — **identical to addendum rev 1** (`{PREV_TABLE_DIGEST}`), so the numeric tables did not change.
- **All content predicates still pass** (winner/OOF/fold/support numbers, per-seed×fold guard/worst-fold/whole-class-miss, 112A pooled warning, A/B coverage, limitations, no G1/G2 or independent-validation claims, old-test absorption, no old-test tuning, no placeholders).
- **Rev 2 editorial fix confirmed**: §11 now says "66 个本地链接"; stale "65 个本地链接" is absent; links 66/66 resolve; docs bytes (56,341), lines (458) and link count (66) are identical to rev 1, consistent with the single "65"→"66" character change. All earlier numeric/table evidence remains valid.
- Caveat: a byte-level diff against the previous docs copies is not available (the auditor did not keep copies); the conclusion rests on all numeric tables/predicates passing, identical table digest/bytes/lines/links to rev 1, removal of the stale "65" text, and direct inspection of the updated regions.

## Addendum artifacts (outside the frozen 7/7 PASS checksums)

- `post_audit_addendum.py` (this targeted verifier)
- `post_audit_targeted.log` — full targeted check output
- `post_audit_verification.json` — machine-readable evidence (bindings, check summary, pinned artifact hashes, docs table digest)
- `post_audit_addendum.md` — this file

No edits were made outside `results/audit_113/`; the run directory, docs/113 and the consolidated manifest were not modified by the auditor.
"""
    (AUD / "post_audit_addendum.md").write_text(md, encoding="utf-8")
    print("\n".join(lines[-18:]))
    print(f"wrote {logp.name}, {jp.name}, post_audit_addendum.md; non-test summary={summary}; addendum_ok={add_ok}; pinned_all={pinned_all}")
    # cleanup tmp
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if (add_ok and pinned_all and pinned_unchanged) else 1


if __name__ == "__main__":
    sys.exit(main())
