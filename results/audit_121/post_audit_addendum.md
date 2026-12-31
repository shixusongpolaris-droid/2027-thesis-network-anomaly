# Audit 121 final-state addendum — docs/122 audit-PASS status binding

Auditor: independent verifier `p2-verifier`. Addendum date: 2026-12-31 (Asia/Shanghai).  
Scope: bind the final docs/122 state after the lead replaced the audit-status placeholder with the audit PASS status and evidence. The original five audit_121 artifacts are preserved **byte-identical**; this addendum adds only separate `post_audit_*` files. Targeted docs/hash checks only (no full audit re-run): RUN, old baselines and substantive artifacts are byte-identical to the audited state, so the full evidence of the PASS audit (**19 PASS / 0 FAIL / 0 WARN / 1 INFO**, exit 0, 247.4 s) carries forward.

## 1. Bindings

| item | SHA-256 |
|---|---|
| docs/122 final (`docs/122-G1服务拓扑消融与门控可行性报告.md`; 431 lines, 61,730 B, 34 links / 0 broken) | `a8abfeb090cbdcc51f6e71f3259d6990268e5ebf2ee7da85b2dea3fb0c3714ee` |
| docs/122 at PASS audit (previous) | `59c7e98cf0837f00bd56dd0aeacc100bf911242bcfd3480a1e1aa2c1d4797b9a` |
| RUN root checksums (252/252 OK) / run_manifest / checksums_info / finalization_121_lead | `0f6de3e2…` / `30cdbbfc…` / `dd4b2ca6…` / `d88a04ba…` |
| core-223 snapshot: checksums / run_manifest / checksums_info | `4b5201e5…` / `58db77e2…` / `be7db3d1…` |
| TV / IR / preflight / main / paired | `b2176b19…` / `5864ed48…` / `3c312fd9…` / `c566a966…` / `118212b4…` |
| error decomposition / 120B-convention / same-key / per-class / window | `657d04af…` / `8b8fb494…` / `6d25e4e5…` / `1d570a1f…` / `1067e93b…` |
| G3 recommendation / README / phase2 verification / summary | `cc2010e7…` / `51bd4c1a…` / `7c463f52…` / `9ad5f174…` |
| old report / final report | `fe9c7bf2…` / `962bf55a…` |
| original audit_121: verify.py / check.txt / report.md / manifest.json / checksums.txt | `f5726f60…` / `323145a0…` / `d44bd476…` / `e9606add…` / `647f1cd7…` |

Original audit manifests: `post_audit_checksums.txt` covers the 5 original deliverables + 4 addendum files (9 entries); original `checksums.txt` still verifies 4/4.

## 2. Targeted verification (6 PASS / 0 FAIL, 3.1 s)

1. **Docs hash/links:** SHA `a8abfeb0…`, 431 lines, 61,730 B, 34 local links all resolve (previous `59c7e98c…`).
2. **PASS status/content:** docs/122 final carries the audit PASS status (19 PASS / 0 FAIL / 0 WARN / 1 INFO, 19/0/0/1, exit 0, 247.4 s) on the front page, §8.1 external-review row, and the §8.2 PASS evidence block (audit artifact hashes `f5726f60…`/`323145a0…`/`d44bd476…`/`e9606add…`/`647f1cd7…`, RUN/old-baseline/120C/model/recovery/table recomputations 90/90, 975/975, 54/54, tests 80/80, G3, docs, and the audit-boundary caveats). §8.3 old-baseline sentence now says “外部独立复核已再次核对全部通过”; §9 links `results/audit_121/` with PASS. The previous “独立复核状态” placeholder and all pending wording are gone; no overclaim; all 71 cited hash tokens resolve (including prior docs hashes `59c7e98c…` and earlier).
3. **Original audit artifacts preserved:** five files byte-identical; original `checksums.txt` 4/4 OK.
4. **RUN unchanged:** root `0f6de3e2…` 252/252 OK; 260 on-disk files = 252 + 8 checksum manifests; 6 nested manifests self-verify (70/23/21/20/12/32); core-223 snapshot files match `4b5201e5…`/`58db77e2…`/`be7db3d1…`, historical 223-entry manifest = 220 current same + exactly 3 intentional updates (run_manifest.json, checksums_info.json, g3/README.md), 0 missing; all key content hashes unchanged (manifest, checksums_info, finalization_121_lead, TV, IR, preflight, main, paired, error decomposition/120B-convention, same-key, per-class, window, highlights, stability, five-class, anomaly, ROC, confusion, fold/group-equal, min-recall, supplement, 120C before/after, old_artifacts, post-training fixes, G3 rec/README/phase2 verification/summary, old/final report).
5. **Old baselines/other docs unchanged:** M3 449, prepared 11, M4-A 60, M4-B 139, 119 261, 120B 354, audit_118 15, audit_120 16, audit_120C 6, audit_120B 4+9, audit_119 4+9; docs/120, 120A, 120B, 121, 119, 118A, 118, 116, 116B unchanged; M4-B G1 6 weights unchanged.
6. **Only docs/122 changed:** `59c7e98c…` → `a8abfeb0…`; RUN, old baselines, other docs and the original audit artifacts are unchanged; addendum adds only `post_audit_*` files.

## 3. Addendum artifacts

| file | SHA-256 |
|---|---|
| `post_audit_addendum.md` | self — see `post_audit_checksums.txt` |
| `post_audit_addendum.py` | `aec2bbcf0862f6d54eeea81d58b3dbefb2dc2e92a3c51b994d0df01fffbb02dc` |
| `post_audit_verification.json` | `207d5ec099ba3d17632bc3af97869c81235d2350d96ad2e54c38ec8677d3272c` |
| `post_audit_targeted.log` | `3061c8133b1fbefefb2e651be3ffe398eca7c2f706cef4a829f2cf22e0865def` |
| `post_audit_checksums.txt` | `see post_audit_checksums.txt` |

## 4. Caveat

The pre-update docs copy (`59c7e98c…`) was not retained; “only stated regions changed” rests on old-placeholder/new-PASS token checks, the new docs hash/lines/bytes/links, and byte-identical RUN/old-baseline/audit artifacts, not on a byte diff. The audit's stated review boundaries (6 new checkpoints not independently replayed; G3 not fully re-run; 36 gitignored large files with on-disk 260-file RUN authoritative) are unchanged and are recorded in docs/122 §8.2.

**Final state:** docs/122 `a8abfeb0…`; RUN `0f6de3e2…` 252/252; original audit artifacts preserved; audit PASS 19 PASS / 0 FAIL / 0 WARN / 1 INFO. Safe to stage/commit/push.
