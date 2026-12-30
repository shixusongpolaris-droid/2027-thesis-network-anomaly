# Audit 117 final-state addendum — docs/118 audit status + WARN corrections

Auditor: independent verifier `p2-verifier`. Addendum date: 2026-12-30 (Asia/Shanghai).
Scope: bind the final docs/118 state; the original 5 PASS artifacts are preserved **byte-identical** (see §4); this addendum only adds separate files under `results/audit_117/`.

## 1. Hash bindings

| item | SHA-256 |
|---|---|
| docs/118 final (`docs/118-M4B首批架构实验与时序方案.md`; 265 lines, 36,636 B, 54 links / 0 broken) | `40868190e87c7c44f51d22939a2f03f30cb0f83f2e19e54fa2c1de58240f27dd` |
| docs/118 at PASS audit (previous) | `89f1a73b2d2b6975cb1d6917fc472e01f204807a70b05d20f278409226bdb47c` |
| docs/116B (unchanged) / docs/116 (unchanged) | `09576789…` / `80ad2d75…` |
| M4-B checksums (unchanged, 139/139) / run_manifest | `1ec1f2c1…` / `04ee6599…` |
| TV (unchanged) / IR (unchanged) | `5b4fa152…` / `53ccde37…` |
| M3 449/449 (8863527d…), prepared 11/11 (947d3886…), M4-A 60/60 (5dd41d91…), 116B 13/13 (97355825…), 116B verification a64b428e… | all unchanged |

## 2. What changed in docs/118 (verified by tokens + unchanged artifacts + full rerun)

1. **§7.1 + §9.2 item 8 erratum**: `n_replay=7` is a hardcoded label typo at `m4b_verify.py` line 842; the same JSON's `n_c4_replay_checkpoints=6` / `g0_replay.n_checkpoints=6`, `m4b_g0_replay.json` and independent review confirm **6** G0/C4 checkpoints (plus 12 new weights; 18 total, 6,337,728 rows); no result/table impact; run dir not rewritten to preserve checksums.
2. **Timer separation**: §0/§3.3/§4.6/§8 now distinguish the internal timer (`elapsed_wall_s`, `run_one_task`: 20.2–59.8 s; G1 30.0–54.9 s, mean 42.9 s; pilot internal 217.5 s; 12-task internal 502.9 s) from the outer scheduler task wall (23.7–63.3 s; pilot 230.6 + remaining 312.1 = 542.7 s). 6-run estimate remains **2.0–6.5 min** (conservative; internal 2.0–6.0, outer 2.4–6.3; mean ~4.3 min from G1 internal ×6); whole-round 15–25 min unchanged. Old mixed “20.2–63.3” is absent.
3. **§9.1** replaced pending status with external PASS evidence: **37 PASS / 0 FAIL / 1 INFO / 2 non-blocking WARN**, exit 0, 63.5 s; full replay 6,337,728 rows (12 new + 6 G0) with 0.0/0/0; main 36/36, paired 189/189, per-fold 18, confusion 90/90, anomaly 27/27, cost 21/21, fold-equal 24/24, group-equal 36/36; M4-B 139/139, M3 449/449, prepared 11/11, M4-A 60/60, 116B 13/13 and 30/30, structure 90/90, temporal 48/48 and 10/10; both WARNs annotated; final binding left to this addendum. No pending wording remains.
4. **Failure wording**: “官方运行失败目录为空” → “官方运行无失败归档（0 失败）”; “arch/failures/ 为空” → “`arch/failures/` 无归档（0 失败）”.

Caveat: the pre-update docs copy was not retained (only hash `89f1a73b…`); a byte-level diff is impossible. Change confinement rests on: old wording/phrases absent, all new wording present, other docs hashes unchanged, all run/frozen artifacts unchanged, and a full rerun of the frozen verifier finding 0 numeric/table mismatch.

## 3. Final-state verification and WARN-3

Frozen `verify.py` was imported read-only with `DOCS118_SHA` overridden; all non-doc sections were rerun against the new docs:
- **All 33 non-doc checks** (integrity, technical, replay, scoring, structure, temporal, 116B) are identical to the original PASS: replay 6,337,728 rows / 0.0 diff / 0 flips; main 0.844029 / 0.694179 / 0.820873; paired/group/fold/anomaly/cost/116B all 0 mismatches; M4-B 139/139, M3 449/449, prepared 11/11, M4-A 60/60, 116B 13/13 unchanged.
- docs first-screen, numeric (~186 tokens with the obsolete mixed-range token replaced by the new separated ranges/totals), limitations/no-overclaim and unique-run/recoverable checks still pass.
- **Addendum checks: 43 PASS / 0 FAIL / 0 INFO / 2 WARN**, exit 0, 66.2 s.

**WARN-1 (retained, now annotated):** `technical_verification.json` / `m4b_summary.json` still carry `n_replay=7` (run dir frozen). docs/118 §7.1 and §9.2 item 8 now explicitly document the hardcoded typo and the actual 6 G0/C4 replays; no further action needed for correctness.

**WARN-2 (resolved for §0/§3.3/§8; one sentence introduced a new mislabel):** §4.6 now states “表中‘平均墙钟秒’为调度器外层任务墙钟（含重载/校验/恢复检查）”. The table's “平均墙钟秒” values are **40.90 / 42.91 / 58.41 s** = the **internal** `elapsed_wall_s` means (G1a internal 40.904 vs outer 44.196; G1 internal 42.915 vs outer 46.250; G0 58.412 is frozen M3 internal; `m4b_cost_table.csv` `timing_scope` says `run_one_task`; `m4b_task_status.csv` is the outer source). So this one sentence misattributes the table column to the outer timer. No table value/number/result is wrong, and the rest of the timer separation is correct. Suggested one-sentence fix: **“表中‘平均墙钟秒’为内部 `elapsed_wall_s`（`run_one_task`）；调度器外层任务墙钟另计（23.7–63.3 s，12 次合计 542.7 s）。”** The 6-run 2.0–6.5 min estimate and recommendation are unaffected.

**Verdict of addendum:** PASS on final-state binding and on all numeric/table/claim re-verification; **1 open descriptive WARN** (§4.6 table-column attribution). If that sentence is corrected, docs/118 changes hash; a short rev2 addendum can bind the new hash and check the changed sentence without re-running the full 66 s suite. Otherwise this addendum records the final docs/118 (40868190…) with WARN-3 explicitly disclosed.

## 4. Artifacts

Original 5 PASS artifacts preserved byte-identical:
`verify.py` `44eb9423…`; `check.txt` `3f290a39…`; `report.md` `0ef165f7…`; `manifest.json` `09dcbcd4…`; `checksums.txt` `a59db656…` (original checksums 4/4 OK).

Addendum files (hashes listed in `post_audit_checksums.txt`, which covers original 5 + addendum 4 = 9 files):
- `post_audit_addendum.md` (this file), `post_audit_verification.json`, `post_audit_addendum.py`, `post_audit_targeted.log`.

No files outside `results/audit_117/` were modified by the auditor; docs/118, docs/116B, docs/116, M4-B/M3/M4-A/116B run dirs were not modified by the auditor.
