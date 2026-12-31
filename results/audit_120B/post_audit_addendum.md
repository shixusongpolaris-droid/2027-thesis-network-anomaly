# Audit 120B final-state addendum — docs/120B audit-PASS status binding

Auditor: independent verifier `p2-verifier`. Addendum date: 2026-12-31 (Asia/Shanghai).  
Scope: bind the final docs/120B state after the lead replaced the audit-pending wording with the audit PASS status and §8 PASS evidence. The original five audit artifacts are preserved **byte-identical**; this addendum adds only separate `post_audit_*` files under `results/audit_120B/`. Targeted docs/hash checks only (no full audit re-run): REV and all substantive/frozen artifacts are byte-identical to the audited final state, so the full evidence of the PASS audit (19 PASS / 0 FAIL / 0 WARN / 1 INFO, exit 0, 80.7 s) carries forward.

## 1. Bindings

| item | SHA-256 |
|---|---|
| docs/120B final (`docs/120B-G1无图对照勘误与工程修复报告.md`; 251 lines, 28,845 B, 26 links / 0 broken) | `4e2770e256acf40479c17ca5fae35edc9e2ce639dd61195069ca34f9e9bc037c` |
| docs/120B at PASS audit (previous) | `74f80748859aaaec771f5aa074b89ee74e86733a4e1d884921b070606831b5a6` |
| REV checksums (354/354 OK) / run_manifest / checksums_info / finalization_120b | `95aadc44…` / `3fab5c17…` / `eacc2456…` / `2404b970…` |
| TV / IR (29.66 s, 17 tables, 10,394 comparisons, 0 mismatch) / IR.md | `4acc9916…` / `f001f67a…` / `37d0a65b…` |
| summary / paired / error CSV / error JSON / same-key / main table / index | `a48d64a2…` / `f0d4035f…` / `386b5402…` / `f4e7cbc9…` / `a1f79be8…` / `03b00506…` / `402dc4c4…` |
| original checksums (261/261) / original manifest / original index | `fa2e4f9a…` / `1c785421…` / `5eec87e8…` |
| docs/120 / docs/120A | `5cd9c60c…` / `11fcc584…` |
| original audit artifacts: verify.py / check.txt / report.md / manifest.json / checksums.txt | `569005bb…` / `a5fc1762…` / `e911c9f6…` / `38c61ff6…` / `214e7ef6…` |

Original audit manifests: `post_audit_checksums.txt` covers the 5 original deliverables + 4 addendum files (9 entries); original `checksums.txt` still verifies 4/4.

## 2. Targeted verification (6 PASS / 0 FAIL, 1.5 s)

1. **Docs hash/links:** SHA `4e2770e2…`, 251 lines, 28,845 B, 26 local links all resolve.
2. **PASS status/content:** docs/120B §0 and §8 carry the audit PASS status (19 PASS / 0 FAIL / 0 WARN / 1 INFO, 19/0/0/1, exit 0, 80.7 s) and the PASS evidence set (1,481×62 index; 1,129→0; 51,797/931,320; 301/301; worst 12/12; 4-way 84/84 + 24/24 audit cells; 62 tests + 6/6 gate; independent last-seen replay 28,932 pairs × 12 fields 0 mismatch; main 36/36; 263 common original files = 227 unchanged + 36 expected + 0 unexpected; weights/predictions/logs/results/order/identity/audits + 21 key outputs + 15 parity unchanged; original 261/261; 0 new training; audit artifact hashes; final binding in addendum). Old pending tokens ("待最终报告", "计划 `results/audit_120B/`", "待 `results/audit_120B/`", "外部独立复核：**待") are absent; 120 §4.2/§4.5 supersession, limitations, no-overclaim wording (稳定优势 only negated) and next-step wording are preserved. All 21 unique cited hash tokens resolve, including the five audit artifact hashes quoted in §8. The sentence "唯一 INFO 是审计时的 pending 提示，现已由本节状态替代" is a historical reference to the resolved INFO, not remaining pending wording.
3. **Original audit artifacts preserved:** the five original files are byte-identical; original `checksums.txt` 4/4 OK.
4. **REV unchanged:** root checksums `95aadc44…` 354/354 OK; 359 regular files = 354 + 5 `checksums.txt` manifests; manifest `3fab5c17…`, checksums_info `eacc2456…`, finalization `2404b970…`, TV/IR/IR.md, summary/paired/error/same-key/main/index, updated evidence (README `44022f62…`, comparisons MD `9ab127f8…`, comparisons JSON `27e16afb…`, notes `3688ce64…`) all byte-identical; 6 weights + 12 prediction parquet still identical to original.
5. **Original/frozen unchanged:** original run 261/261 + nested temporal 39/39; manifest/index unchanged; M3 449/449, prepared 11/11, M4-A 60/60, M4-B 139/139, 116B 13/13, audit_118 15/15, audit_117 14/14, audit_119 4/4+9/9, audit_120 16/16; docs/120, 120A, 119, 118A, 118, 116, 116B unchanged.
6. **Only docs/120B changed:** `74f80748…` → `4e2770e2…`; no other doc, REV file, frozen baseline or original audit artifact changed. REV and original run remain exactly as bound in `check.txt`/`manifest.json`.

## 3. Addendum artifacts

| file | SHA-256 |
|---|---|
| `post_audit_addendum.md` | self — see `post_audit_checksums.txt` |
| `post_audit_addendum.py` | `4ce283e786322f65c38daa52da6a82086519d87534089a28d844996cf5d82d6a` |
| `post_audit_verification.json` | `f494abd64db30672c4b3022b01426732fa5a5fd0a9e2499637b2c58447be3bf8` |
| `post_audit_targeted.log` | `1284b9bd8197ce313ffce7900aff1b6cfcb91fc5072e94f0a013d7008da643ef` |
| `post_audit_checksums.txt` | `see post_audit_checksums.txt` |

## 4. Caveat

The pre-update docs copy (`74f80748…`) was not retained; "only stated regions changed" rests on the old-pending/new-PASS token checks, the new docs hash/lines/bytes/links, and the byte-identical non-doc artifacts (REV checksums 354/354, original 261/261, frozen baselines, original audit artifacts), not on a byte diff. Hash bindings and targeted verification log are in `post_audit_verification.json` / `post_audit_targeted.log`.

**Final state:** docs/120B `4e2770e2…`; REV checksums `95aadc44…` 354/354; original 261/261; audit PASS 19 PASS / 0 FAIL / 0 WARN / 1 INFO; original artifacts preserved. Safe to stage/commit/push.
