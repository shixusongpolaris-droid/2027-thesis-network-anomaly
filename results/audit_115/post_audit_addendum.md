# Post-audit addendum — final-state binding (audit_115)

Addendum to the PASS audit in this directory (34 PASS / 0 FAIL / 0 INFO / 1 WARN, 20.0 s; exit 0), generated 2026-12-30T16:24:22+0800.

## Why an addendum instead of rewriting the PASS artifacts

After the PASS audit, lead corrected the single WARN (clock_evidence.md official Hulk/GoldenEye boundaries), added audit PASS/timing to docs/115 and updated the preflight manifest with audit PASS, the clock correction, actual timing and new artifact hashes. The original 5 PASS audit artifacts (`verify.py`, `check.txt`, `report.md`, `manifest.json`, `checksums.txt`) are preserved **byte-identical** (hashes unchanged; PASS audit checksums 4/4 OK). This addendum binds the final docs/115, preflight manifest and corrected clock files.

## Final hash bindings

| item | SHA-256 |
|---|---|
| docs/115 `docs/115-M4开跑核验.md` (final, 125 lines, 22,589 bytes, 12 links / 0 broken) | `6f472ee1275e9c7662cc6221ff016c2a9e3966a0a5b0244287b7c3e2a725c5a5` |
| docs/115 at PASS audit | `c087de35d072f77d48928ce77bcbe6c6e08bc4504d71643cad000cf2fa655ee8` |
| preflight `manifest.json` (final, status `complete_independent_audit_pass_addendum_pending`) | `bf73b0c10a8caab6d4a0c1653b29ebc5640fe53e6fa44e966bc8f365c192c11c` |
| preflight manifest at PASS audit | `c3fef29e1800faa6c01bb6878ec9b1f842dd2dfc6135190fe49b32d3d7457d19` |
| `clock/clock_evidence.md` | `2ffe4f2b25e8bfa31750abc84f90c00b7356f7682583986953d860427b6c45b8` |
| `clock/clock_evidence.json` | `8455062dbe07ab426814696f8e1cba2c663584898b827110c847c93c187696ab` |
| `clock/verify_clock.py` | `10a60224b8dd8301f918560df0d2227c19989327a1b679cf0ae7eb74f7e79dc8` |
| `RUN_COMMANDS.md` (unchanged) | `62e4e025460cab794d8814cb367f6780b0b621a96749a2c97c9a766d5530aafd` |
| M3 run `checksums.txt` (unchanged) | `8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51` |
| frozen `scripts/p2/m3_train.py` | `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` |

## Re-verification result

Frozen `verify.py` was imported read-only with only the docs/manifest hash constants overridden; all non-test sections ran again (raw clock, prepared views, order plans, negative-test evidence, scoring denominator/groups/tables, docs checks). The three audit-state records that intentionally changed (`schedule_narrative_note` old WARN, old `preflight_manifest` pending state, old `docs115_claims_boundary` pending token) were replaced by final-state checks.

- Final addendum checks: **38 PASS, 0 FAIL, 0 WARN** (elapsed 20.8 s).
- **Clock WARN resolved**: `clock_evidence.md` table now shows official Hulk 10:43–11:00 / GoldenEye 11:10–11:23 with deviations 0/+7 and 0/−4 and verdict 小时带一致，边界分钟差; `verify_clock.py` schedule updated and rerun (JSON regenerated); UNB source note attributes page read to lead. Independent raw recomputation still gives 735/636 (6 target/630 context, 469 OOF), 304,508 old99, 71,303 streak>60 (Tue 48,895 / Wed 22,408), 0 CICIDS PCAP / 58 project PCAP — counts unchanged.
- **docs/115 final state**: SHA `6f472ee1275e9c7662cc6221ff016c2a9e3966a0a5b0244287b7c3e2a725c5a5`, 125 lines, 22,589 bytes, 12 links / 0 broken; records audit PASS 34 PASS / 0 FAIL / 0 INFO / 1 WARN (20.0 s, audit checksums 4/4 OK), the WARN correction and actual timing; no pending / 待其最终 PASS/FAIL text; conclusion 限范围推进, M4-A six-run matrix (seed 42 two folds first, then four), M4-B not started, training 0, reuse/limits/D1 correction, numbers and boundaries unchanged. `docs115_content_numbers`, `docs115_tables_spotcheck`, `docs115_hash_links` and `existing_checks_replay` all pass.
- **Counts/tables unchanged**: independent recomputation rerun passes for 735/636/469/304,508/71,303, 2,408 views / 301 windows / 48 order plans / C1-M4A 12/12, negative exits 1,1,1,0,1,1, 1,820,455 denominator, 148,278 groups (67,696/80,582; largest 17,868; mixed 0), 180-row main table (0 mismatches), group-equal means, extended table and the single D1 cell (C2 Scan 56.99 additional-only vs 65.64 all_valid).
- **Preflight manifest final**: SHA `bf73b0c10a8caab6d4a0c1653b29ebc5640fe53e6fa44e966bc8f365c192c11c`, status `complete_independent_audit_pass_addendum_pending`; docs hash/bytes; RUN_COMMANDS unchanged; training 0; independent_audit PASS + WARN correction; clock_summary unchanged counts + official_schedule_correction (+0/+7, 0/−4); actual_timing 26.26/27.22/52.03/4.5/621.9/20.0; **36/36 artifact SHA-256+bytes match**; notes point to audit_115.
- **Original PASS artifacts preserved**: verify.py `33788d06…`, check.txt `3c38b3f8…`, report.md `3e265b7d…`, manifest.json `fa73f093…`, checksums.txt `c98fd319…`; original audit checksums 4/4 OK.
- **Run dir / no training**: M3 run untouched (450 files / 449 hashed / 449 OK; checksums 8863527d…; m3_train 52af8e41…); training 0; only `m4_preflight_20261230_1608` under `results/p2`.

## Caveat

A byte-level diff against the pre-update docs/115 copy is not available (the auditor did not retain it); the check rests on all numeric/table recomputations and docs predicates passing, PASS/WARN tokens present, pending text absent, and direct inspection of the updated regions. No data, prediction, scoring-table or run-directory change occurred.

## Addendum artifacts

- `post_audit_addendum.py` (this targeted verifier)
- `post_audit_targeted.log` — full targeted output
- `post_audit_verification.json` — machine-readable bindings and results
- `post_audit_addendum.md` — this file
- `post_audit_checksums.txt` — SHA-256 for original + addendum artifacts (original `checksums.txt` remains 4/4 OK)

No edits outside `results/audit_115/`; run dir, docs/115, preflight manifest, clock files and old results were not modified by the auditor.
