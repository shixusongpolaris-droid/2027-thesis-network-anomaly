# Audit 119 final-state addendum — docs/120 audit-PASS status update

Auditor: independent verifier `p2-verifier`. Addendum date: 2026-12-31 (Asia/Shanghai).
Scope: bind the final docs/120 state after the lead added the audit PASS status, coverage clarification and audit-deliverables link. Original 5 PASS audit artifacts are preserved **byte-identical**; this addendum adds only separate files under `results/audit_119/`. Targeted docs/hash checks only (no full re-run): all run/frozen artifacts remain byte-identical, so the full replay/table/temporal/test evidence of the PASS audit carries forward.

## 1. Bindings

| item | SHA-256 |
|---|---|
| docs/120 final (`docs/120-G1无图对照与时序准备报告.md`; 312 lines, 43,977 B, 45 links / 0 broken) | `5cd9c60cf2d0271be8830d7765f9f0f443dcae0c6921dbcdcd804aa04a6db87b` |
| docs/120 at PASS audit (previous) | `6cc95f3cda9262d2017090e156178c5cb4289ce5d2cb8742b2bc2e853a7fe5f0` |
| run checksums (261/261 OK) / run_manifest / checksums_info | `fa2e4f9a…` / `1c785421…` / `bbd97d98…` |
| TV / IR (29.25 s) / IR.md | `529e6f06…` / `43d61b5a…` / `54ce8f26…` |
| g1_replay (both) / refresh_record / README | `ec24e174…` / `61c8b0f0…` / `4af38bf7…` |
| archived old manifest / checksums (256) / checksums_info | `4a843887…` / `e3c2737e…` / `dbfa2ba3…` |
| frozen M3 449/449, prepared 11/11, M4-A 60/60, M4-B 139/139, 116B 13/13, audit_118 15/15, audit_117 14/14 | all OK, unchanged |

## 2. What changed in docs/120 (verified)

1. **§0** added the independent audit row: PASS 31 PASS / 0 FAIL / 1 INFO / 0 WARN, exit 0, 51.5 s; 12 weights (6 new + 6 reused) replayed 4,225,152 rows, flips 0, max prob diff 0.0; final binding in addendum.
2. **§6.1** replaced the audit-pending bullet with PASS evidence and links to `results/audit_119/`, `report.md`, `check.txt`: 6 new/0 failures, pilot before remaining, gate 6/6, 112 fixed-order epochs, 12 weights/4,225,152 rows replay, 15 table families 0 mismatch, temporal 1,481×60 / 28,932 pairs / cold-gap / 9+16 tests, frozen OK, refresh accounting 249 unchanged + 7 changed + 5 added = 261, audit artifact hashes, final binding in addendum.
3. **§2.3 / §8** clarified checksum coverage: root checksums covers 261 regular files excluding root `checksums.txt` and nested `temporal/checksums.txt`; the nested manifest is separately 39/39 OK.
4. **§8** added the audit deliverables link `results/audit_119/`.
5. No audit-pending wording remains; 45 links all resolve (0 broken); old stale claims (256/256, 27.0 s, 57 columns) absent; overclaim-token scan clean; all prior numeric/claim tokens (261/261, 29.25 s, 60 columns, old/new/refresh hashes, 251/256, 旧 256 + 5, refresh record, errata, next batch, limitations) preserved.

README hash `4af38bf7…` is not quoted in docs/120 (lead note); it remains byte-identical in `arch/post_finalization_refresh/` and was verified in the PASS audit; `refresh_record.json` (61c8b0f0…, quoted in docs) binds the README as part of the refresh record. No correction needed; addendum records this explicitly.

## 3. Run/frozen state (byte-identical; evidence carried forward)

- run checksums `fa2e4f9a…` **261/261 OK**; run_manifest `1c785421…`; checksums_info `bbd97d98…`; TV `529e6f06…`; IR `43d61b5a…` (elapsed 29.25 s); IR.md `54ce8f26…`; both g1_replay `ec24e174…`; refresh_record `61c8b0f0…`; README `4af38bf7…`; old archives `4a843887…`/`e3c2737e…`/`dbfa2ba3…` — all byte-identical to the PASS-audit state.
- M3 449/449, prepared 11/11, M4-A 60/60, M4-B 139/139, 116B 13/13, audit_118 15/15, audit_117 final 14/14 all OK; docs/119, docs/118A, docs/118, docs/116, docs/116B unchanged.
- Original PASS manifest records **31 PASS / 0 FAIL / 1 INFO / 0 WARN**, exit 0, 51.5 s, bound docs `6cc95f3c…`, refresh accounting 249 unchanged + 7 changed + 5 added = 261. Since every run/frozen artifact is byte-identical and only docs/120 text changed, the full independent replay (12 checkpoints / 4,225,152 rows / 0 flips), 15-family table recomputation, temporal counts + 28,932-pair last-seen replay + cold/gap + 9+16 tests carry forward without a full re-run.

Caveat: the pre-update docs copy was not retained (only hash `6cc95f3c…`); “only the stated docs/120 regions changed” rests on old pending/stale absence, new PASS/coverage/deliverable tokens, preserved numeric/content claims, and byte-identical non-doc artifacts — not a byte diff.

## 4. Addendum result and artifacts

**Addendum checks: 6 PASS / 0 FAIL / 0 INFO / 0 WARN**, exit 0, 0.1 s:
`original_pass_artifacts_preserved`, `docs120_v2_hash_links`, `docs120_v2_audit_pass_evidence`, `docs120_v2_coverage_and_only_changes`, `prior_evidence_carried_forward`, `readme_hash_verified_not_quoted`.

Original 5 PASS artifacts preserved byte-identical: `verify.py 99a7c1dd…`, `check.txt 8fa73f47…`, `report.md d09d0645…`, `manifest.json 783f4ad2…`, `checksums.txt ed308521…` (original checksums 4/4 OK).
Addendum files (hashes in `post_audit_checksums.txt`, covering original 5 + addendum 4 = 9/9): `post_audit_addendum.md` (this file), `post_audit_verification.json`, `post_audit_addendum.py`, `post_audit_targeted.log`.

No files outside `results/audit_119/` were modified by the auditor; docs/120 and run dir were not modified by the auditor.

**Final verdict:** docs/120 `5cd9c60c…` (312 lines, 43,977 B, 45 links / 0 broken), run checksums `fa2e4f9a…` (261/261), PASS **31 PASS / 0 FAIL / 1 INFO / 0 WARN**; no open WARN/FAIL; only the informational audit-pending wording is now replaced by the lead's PASS status. Safe to commit/push.
