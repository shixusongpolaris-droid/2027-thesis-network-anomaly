# Post-audit addendum (rev 2) — final rebind for docs/115 timing wording + manifest final status

Addendum rev 2 to the PASS audit in this directory (34 PASS / 0 FAIL / 0 INFO / 1 WARN, 20.0 s; exit 0) and to addendum rev 1 (38 PASS / 0 FAIL / 0 WARN, 20.8 s). Generated 2026-12-30T16:26:39+0800.

## Why rev 2

Rev 1 corrected the single clock WARN (clock_evidence.md official Hulk/GoldenEye boundaries) and bound docs/115 `6f472ee1…` + preflight manifest `bf73b0c1…`. Lead then made one last editorial fix: docs/115 actual-timing wording changed from conservative "~40 min" to "16:00 start, 16:25–16:30, about 25–30 min", and the preflight manifest reached final status `complete_independent_audit_pass`, recording the rev 1 addendum PASS (38/0/0) and hashes. Clock files, scoring, counts and the run dir are unchanged. The original 5 PASS artifacts and all rev 1 addendum files are preserved **byte-identical**; this rev 2 binds the final docs/115 and manifest.

## Hash chain

| item | SHA-256 |
|---|---|
| docs/115 final `docs/115-M4开跑核验.md` (125 lines, 22,611 bytes, 12 links / 0 broken) | `5bdea8f0bd9307921a03cec39878c95b6174058c56b0d93fb234afcc88e47b0d` |
| docs/115 rev 1 | `6f472ee1275e9c7662cc6221ff016c2a9e3966a0a5b0244287b7c3e2a725c5a5` |
| docs/115 at PASS audit | `c087de35d072f77d48928ce77bcbe6c6e08bc4504d71643cad000cf2fa655ee8` |
| preflight `manifest.json` final (`complete_independent_audit_pass`) | `eb7bd926d8ed4079eb953556896e6ed9a874c2db91004a2ca7f58b2483763c84` |
| preflight manifest rev 1 | `bf73b0c10a8caab6d4a0c1653b29ebc5640fe53e6fa44e966bc8f365c192c11c` |
| preflight manifest at PASS audit | `c3fef29e1800faa6c01bb6878ec9b1f842dd2dfc6135190fe49b32d3d7457d19` |
| `clock/clock_evidence.md` (unchanged since rev 1) | `2ffe4f2b25e8bfa31750abc84f90c00b7356f7682583986953d860427b6c45b8` |
| `clock/clock_evidence.json` | `8455062dbe07ab426814696f8e1cba2c663584898b827110c847c93c187696ab` |
| `clock/verify_clock.py` | `10a60224b8dd8301f918560df0d2227c19989327a1b679cf0ae7eb74f7e79dc8` |
| `RUN_COMMANDS.md` (unchanged) | `62e4e025460cab794d8814cb367f6780b0b621a96749a2c97c9a766d5530aafd` |
| M3 run `checksums.txt` (unchanged) | `8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51` |
| frozen `scripts/p2/m3_train.py` | `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` |

## Re-verification result

Frozen `verify.py` was imported read-only with only the docs/manifest hash constants overridden; all non-test sections ran again (raw clock, prepared views, order plans, negative-test evidence, scoring denominator/groups/tables, docs checks). The three audit-state records that intentionally changed (old WARN, old pending manifest, old pending docs claim) were replaced by rev 2 final-state checks.

- Rev 2 addendum checks: **38 PASS, 0 FAIL, 0 WARN** (elapsed 21.2 s).
- **docs/115 rev 2**: 125 lines, 22,611 bytes, 12 links / 0 broken; actual-timing row now "16:00 开始 … 16:25–16:30 … 实际约 25–30 分钟 … 16:25 完成 115，独立复核 20.0 s 与 final addendum 随后完成"; old "约 40 分钟" / "16:40" removed; audit PASS 34/0/0/1 20.0 s, audit checksums 4/4, WARN correction (Hulk 10:43–11:00 / GoldenEye 11:10–11:23, +0/+7, 0/−4), conclusion 限范围推进, M4-A six-run matrix, M4-B not started, training 0, D1 (65.64 vs 56.99 additional-only), numbers and boundaries unchanged; no pending text. `docs115_content_numbers`, `docs115_tables_spotcheck`, `docs115_hash_links`, `existing_checks_replay` all pass.
- **Clock WARN remains resolved**: hashes unchanged (`2ffe4f2b…`, `8455062d…`, `10a60224…`); independent raw recomputation still gives 735/636 (6 target / 630 context, 469 OOF), 304,508 old99, 71,303 streak>60 (Tue 48,895 / Wed 22,408), 0/58 PCAP.
- **Counts/tables unchanged**: independent recomputation rerun passes for 2,408 views / 301 windows / 48 order plans / C1-M4A 12/12, negative exits 1,1,1,0,1,1, 1,820,455 denominator, 148,278 groups (67,696/80,582; largest 17,868; mixed 0), 180-row main table (0 mismatches), group-equal means, extended table and D1 single cell.
- **Preflight manifest rev 2**: SHA `eb7bd926d8ed4079eb953556896e6ed9a874c2db91004a2ca7f58b2483763c84`, status `complete_independent_audit_pass`; docs_115 `5bdea8f0bd9307921a03cec39878c95b6174058c56b0d93fb234afcc88e47b0d` / 22,611 B; RUN_COMMANDS unchanged; training 0; independent_audit records original PASS 34/0/0/1 20.0 s, rev 1 addendum PASS 38/0/0 20.8 s + WARN fix, original 5 and rev 1 addendum hashes, rev 2 note; clock_summary counts unchanged + correction; actual_timing checkpoint 16:25 / completion 16:30 / ~30 min plus 26.26/27.22/52.03/4.5/621.9/20.0; **36/36 artifact SHA-256+bytes match**; notes point to audit_115.
- **Original PASS + rev 1 artifacts preserved**: original verify.py `33788d06…`, check.txt `3c38b3f8…`, report.md `3e265b7d…`, manifest.json `fa73f093…`, checksums.txt `c98fd319…` (4/4 OK); rev 1 post_audit_addendum.md `49ae84e9…`, post_audit_verification.json `92bd4a7e…`, post_audit_addendum.py `4c026847…`, post_audit_targeted.log `d0589f93…`, post_audit_checksums.txt `47159fd7…` (9/9 OK).
- **Run dir / no training**: M3 run untouched (450 files / 449 hashed / 449 OK; checksums 8863527d…; m3_train 52af8e41…); training 0; only `m4_preflight_20261230_1608` under `results/p2`.

## Caveat

A byte-level diff against the rev 1 docs/115 copy is not available (only hashes were retained); the rev 2 check rests on all numeric/table recomputation and docs checks passing, new timing tokens present and old "~40 min"/"16:40" absent, PASS/WARN tokens unchanged, pending text absent, and manifest status/audit fields verified. No data, clock, scoring-table or run-directory change occurred.

## Rev 2 addendum artifacts (rev 1 files remain in place)

- `post_audit_addendum_rev2.py` (this targeted verifier)
- `post_audit_targeted_rev2.log` — full targeted output
- `post_audit_verification_rev2.json` — machine-readable bindings and results
- `post_audit_addendum_rev2.md` — this file
- `post_audit_checksums_rev2.txt` — SHA-256 for original 5 + rev 1 5 + rev 2 4 artifacts (original `checksums.txt` 4/4 OK; rev 1 `post_audit_checksums.txt` 9/9 OK)

No edits outside `results/audit_115/`; run dir, docs/115, preflight manifest, clock files and old results were not modified by the auditor.
