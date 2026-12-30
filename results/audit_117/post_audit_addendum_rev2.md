# Audit 117 final-state addendum — REV 2 binding (docs/118 §4.6 sentence fix)

Auditor: independent verifier `p2-verifier`. Rev 2 date: 2026-12-30 (Asia/Shanghai).
Scope: bind the final docs/118 state (`d0d586da…`) after the single §4.6 table-column sentence fix; original 5 PASS artifacts and all 5 rev 1 addendum artifacts are preserved **byte-identical**. Rev 2 uses docs/sentence/hash checks only (no full re-run), as proposed and agreed; rev 1 already reran the full frozen verifier against docs `40868190…`.

## 1. Bindings

| item | SHA-256 |
|---|---|
| docs/118 rev 2 final (`docs/118-M4B首批架构实验与时序方案.md`; 265 lines, 36,695 B, 54 links / 0 broken) | `d0d586da56dc3bf253b838e848cf7c066d8494b6bf3bb8512814efbf5df1d447` |
| docs/118 rev 1 / at PASS audit | `40868190e87c7c44f51d22939a2f03f30cb0f83f2e19e54fa2c1de58240f27dd` / `89f1a73b…` |
| docs/116B (unchanged) / docs/116 (unchanged) | `09576789…` / `80ad2d75…` |
| M4-B 139/139 (1ec1f2c1…), run_manifest 04ee6599…, config 6870d107…, TV 5b4fa152…, IR 53ccde37… | all unchanged |
| M3 449/449 (8863527d…), prepared 11/11 (947d3886…), M4-A 60/60 (5dd41d91…), 116B 13/13 (97355825…), m3_train 52af8e41… | all unchanged |

## 2. Rev 2 result

**6 PASS / 0 FAIL / 0 INFO / 0 WARN**, exit 0, 0.0 s.

- **§4.6 fixed exactly as stated**: the clause now reads “表中‘平均墙钟秒’为内部 `elapsed_wall_s`（`run_one_task`）；调度器外层任务墙钟另计（23.7–63.3 s，12 次合计 542.7 s）。”; old outer-attribution clause is absent. The table's values remain internal means (G1a 40.904, G1 42.915, G0 58.412) vs outer means (G1a 44.196, G1 46.250), so the sentence now matches `m4b_cost_table.csv` and the table. Rev 1's WARN-3 is **resolved**.
- **Only the sentence changed**: docs/118 `40868190…` → `d0d586da…`, 36,636 → 36,695 B (+59 B net); old pending/mixed/failure/outer-attribution phrases absent; all rev 1 erratum/PASS/timing/failure tokens and the full updated numeric token list still present; docs/116B, docs/116, all M4-B/M3/M4-A/116B artifacts byte-identical.
- **Rev 1 evidence carried forward**: rev 1 bound `40868190…`, preserved the original 5, reran the full frozen verifier with 35 kept records / 33 non-doc identical to original PASS / 0 mismatches, and recorded 43 PASS / 0 FAIL / 2 WARN. Because rev 2 changed only the §4.6 sentence and all run/frozen artifacts and all other docs remain byte-identical, that readiness/recomputation evidence carries forward; only the §4.6 WARN was resolved.
- **No open descriptive WARN remains.** The single disclosed erratum is `n_replay=7` in the frozen `technical_verification.json`/`m4b_summary.json` (hardcoded `m4b_verify.py` line 842; actual 6 G0/C4 checkpoints confirmed by `n_c4_replay_checkpoints=6`, `g0_replay.n_checkpoints=6`, and the independent 6/6 reload; 18 weights incl 12 new, 6,337,728 rows), explicitly documented in docs/118 §7.1 and §9.2 item 8. No result, table or claim depends on 7; the run dir is not rewritten to preserve checksums.

Caveat: no pre-rev-2 docs copy was retained (only hashes), so a byte diff is unavailable; the “sentence only” conclusion rests on the +59 B delta, old-clause absence, all token checks passing, and all other artifacts being byte-identical.

## 3. Artifacts and checksums

Original 5 PASS artifacts (`verify.py 44eb9423…`, `check.txt 3f290a39…`, `report.md 0ef165f7…`, `manifest.json 09dcbcd4…`, `checksums.txt a59db656…`; original checksums 4/4 OK) and rev 1 artifacts (`post_audit_addendum.md 460153d9…`, `post_audit_verification.json 8e9288d4…`, `post_audit_addendum.py b1dd5a65…`, `post_audit_targeted.log 797567be…`, `post_audit_checksums.txt 62d16bcc…`; rev 1 checksums 9/9 OK) are preserved byte-identical.

Rev 2 files (hashes in `post_audit_checksums_rev2.txt`, covering original 5 + rev 1 5 + rev 2 4 = 14/14):
- `post_audit_addendum_rev2.md` (this file), `post_audit_verification_rev2.json`, `post_audit_addendum_rev2.py`, `post_audit_targeted_rev2.log`.

No edits outside `results/audit_117/` by the auditor; docs/118 not modified by the auditor. With docs/118 at `d0d586da…`, the final audit state is **PASS with no open descriptive WARN** and the one disclosed frozen-JSON metadata erratum; safe to commit/push.
