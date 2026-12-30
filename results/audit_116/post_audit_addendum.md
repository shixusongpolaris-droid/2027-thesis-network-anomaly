# Post-audit addendum — final-state binding (audit_116)

Addendum to the PASS audit in this directory (22 PASS / 0 FAIL / 0 INFO / 0 WARN, 70.6 s; exit 0), generated 2026-12-30T17:08:04+0800.

## Why an addendum

After PASS, lead added audit PASS status to docs/116 only (§0 new bullet: PASS 22/0/0, 70.6 s, 4/4 checksums, key independent checks; §7 updated from pending to PASS details + scope caveats). No numeric, table, run, config or script change. The original 5 PASS audit artifacts (`verify.py`, `check.txt`, `report.md`, `manifest.json`, `checksums.txt`) are preserved **byte-identical**; this addendum binds the final docs/116 hash.

## Hash bindings

| item | SHA-256 |
|---|---|
| docs/116 `docs/116-M4A实验报告.md` (final, 178 lines, 24,558 bytes, 19 links / 0 broken) | `80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf` |
| docs/116 before audit-status update | `62c49407ad13498ccc57ee00497e3af6d0027d20cf4ddf5f4f2b1aed11fe853f` |
| docs/116 at original PASS audit | `dafe254fae0b629b2a26cbbba376acccd0c2dc59d49a30430451435e4a944527` |
| M4-A `checksums.txt` (unchanged, 60/60) | `5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138` |
| M3 `checksums.txt` (unchanged, 449/449) | `8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51` |
| frozen `scripts/p2/m3_train.py` (unchanged) | `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` |

## Re-verification result

Frozen `verify.py` was imported read-only with DOCS116_SHA overridden; all sections (frozen/technical/scoring/docs) rerun. The two docs records that intentionally changed (`docs116_hash_links` stale detail, `docs116_content_claims` pending wording) were replaced by final-state checks.

- Addendum checks: **24 PASS, 0 FAIL, 0 WARN** (elapsed 72.2 s).
- **docs/116 final**: SHA `80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf`, 178 lines, 24,558 bytes, 19 links / 0 broken; records **PASS 22/0/0/0, exit 0, 70.6 s, audit checksums 4/4 OK** in §0 and §7, with independent-check and scope-caveat details; no pending/待其最终 text; all numeric claims (M4A 0.752639/per-seed 0.892902/0.789666/0.575348; seed3407 fold_b DoS 0.001184, normal-FP 37,760 (22.775%); group 0.68532; extended 0.768691; interaction −0.09907/−0.08395/−0.20815/−0.17422/+0.02719/+0.14310/−0.49155; 148,278/1,820,455/704,192/71,303/166,237/23.61%) and negative conclusion/boundaries unchanged; table spot-checks pass.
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
