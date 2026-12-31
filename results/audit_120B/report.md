# Independent audit 120B — G1_no_graph errata revisions + engineering fixes (final re-audit)

Audit directory: `results/audit_120B/` (exclusive write scope; the auditor edited nothing outside it).  
Auditor: independent verifier `p2-verifier` (delegated by lead). Audit window: 2026-12-31 11:04–11:24 (Asia/Shanghai).  
Subject: 120A-authorized corrections with **formal new training = 0**; revision outputs live in `results/p2/m4b_nograph_120b_20261231_1045/` (REV); original run, docs/120, 120A, audit_119, audit_120 and frozen baselines stay read-only.

## 0. Verdict

**PASS on the final re-frozen state — 19 PASS / 0 FAIL / 0 WARN / 1 INFO** (exit 0, 80.7 s, `check.txt`). The single INFO is the expected "external audit pending" wording in docs/120B §0/§8, which the lead will replace after this PASS and bind via addendum.

Audit history: the first pass (11:20) returned **FAIL on documentation count wording only** (16 PASS / 1 FAIL / 1 WARN / 1 INFO) and flagged pre-finalization interim evidence files under REV. The lead corrected docs/120B (`74f80748…`), updated the three interim evidence files, and re-froze REV metadata (`95aadc44…`); this report binds the re-audited final state. No data, table, weight, prediction, log, temporal, test or active-script artifact changed between the first-pass verification and this final run; that was independently re-confirmed here.

## 1. First-pass findings and their resolution

| # | First-pass finding | Resolution verified |
|---|---|---|
| 1 | §4.2 said "25 个 per-seed/fold/attack-class 计数"; `audit_120/error_cells.csv` has **24 data rows** (25 lines incl header) | §4.2 now says "24 个 per-seed/fold/attack-class 数据行（25 行含表头）" |
| 2 | §8 said "`audit_120/error_cells.csv`（25 行）" | §8 now says "的 24 个数据行（25 行含表头），0 差异"; all 24 rows × 4 counts match (0 differences) |
| 3 | §7.1 said "6 份 G1 回放 OOF"; `arch/replay/g1_predictions/` has **3** G1 OOF files (6 fold checkpoints); total predictions = 12 = 9 new (3 OOF + 6 per-run) + 3 G1 replay OOF | §7.1 now says "9 份预测（3 新 OOF + 6 per-run）、3 份 G1 回放 OOF（每种子 1 份；对应 6 个折检查点）" |
| 4 | §0 said "另有 5 个嵌套自校验清单"; there are **4 nested** + root = 5 `checksums.txt` files (354 + 5 = 359) | §0 now says "另有 4 个嵌套自校验清单（加根清单共 5 个 checksums 文件），共 359 个文件" |
| 5 | WARN: `tests/README.md`, `comparisons/original_vs_revised.md`, `run_manifest_120b_notes.json` still described the earlier 46-test / pre-finalization state | All three updated to final state and re-frozen: README 62/62 with 4 suites/logs (`44022f62…`); comparisons MD 62/62, 24 data rows, finalization note that REV manifest/checksums intentionally differ from original (`9ab127f8…`); notes finalized=true/true, tests total 62, 4 lead_final logs (`3688ce64…`) |
| 6 | (note) docs/120B core content/links, all substantive artifacts | PASS in both passes; unchanged |

Final docs/120B: SHA-256 **74f80748859aaaec771f5aa074b89ee74e86733a4e1d884921b070606831b5a6**, 251 lines, 27,688 B, 22 links, 0 broken. Previous first-pass docs SHA was `ee900716…`.

## 2. Verified evidence (PASS)

### 2.1 Docs, frozen baselines, original run, re-frozen revision metadata

- `docs/120B-G1无图对照勘误与工程修复报告.md`: SHA-256 `74f80748…`, 251 lines, 27,688 B, 22 local links, 0 broken. Core content/claims, 120A errata, fixed-FPR conclusions, next step, limits, no-overclaim and all 16 unique cited hash tokens (22 occurrences) verified.
- Original run: `checksums.txt` `fa2e4f9a…`, **261/261 OK**; nested `temporal/checksums.txt` **39/39**; manifest `1c785421…`; temporal index `5eec87e8…`; 263 regular files = 261 covered + root checksums + nested temporal checksums. Old audits/frozen baselines unchanged: M3 449/449, prepared 11/11, M4-A 60/60, M4-B 139/139, 116B 13/13, audit_118 15/15, audit_117 final 14/14, audit_119 original 4/4 + addendum 9/9, audit_120 16/16. docs/120 `5cd9c60c…`, 120A `11fcc584…`, 119 `2dacb698…`, 118A `c901c9bf…`, 118 `d0d586da…`, 116 `80ad2d75…`, 116B `09576789…` unchanged.
- REV root `checksums.txt` `95aadc44…`: **354 entries / 354 OK**; **359** regular files; the 5 excluded files are exactly the five `checksums.txt` manifests (root + temporal 51/51 + source_before 46/46 + source_after 9/9 + source_before/snapshots 26/26), each self-verifying; listed set = regular − 5, 0 missing/unexpected; `checksums_info.json` `eacc2456…` (353 pre-info + info = 354); `run_manifest.json` `3fab5c17…`; `finalization_120b.json` `2404b970…`.
- `finalization_120b.json` internal `hashes` bind all **22** current files (original run checksums/manifest/index; REV index, temporal checksums, TV, IR, IR.md, summary, paired, error CSV/JSON, same-key, main, snapshots, source checksums, comparisons JSON/MD, corrected worst, error comparison) — all match, including the updated comparisons MD `9ab127f8…`.

### 2.2 Scope: formal new training = 0

- REV manifest: status complete; exactly **6** `G1_no_graph` tasks (2 pilot seed 42 + 4 remaining), 0 failures, all_six_complete, post_steps passed; replay counts **6 new + 6 baseline = 12 unique**; all 6×7 task artifacts (result, log, per-row prediction, checkpoint, identity, audit, order trace) match manifest hashes.
- `finalization_120b.json`: `formal_new_training_runs = 0`; 62 tests; 6 gate cases; 12 corrected worst rows; 4-way decomposition matched; invariance 21 key outputs; original 261/261; post-audit refresh note records that only interim evidence + docs wording changed.
- Only new `results/p2` entry is REV; no new G2/service-removal/GRU/VM/isomorph dirs or files; no new official task dirs; **no `fast_guard`/`pilot_gate_binding` artifacts in REV** (no official retraining/resume); git working tree contains only the 3 fixed scripts, 2 new tests, docs/120B, REV (and this audit dir).

### 2.3 Temporal index fix (1,481 × 62)

- REV index `402dc4c4…`: 1,481 rows × 62 columns; 5 sessions; 12 segments/resets; 301 targets (A 159 / B 142); 1,179 non-target observed (517 pre-first + 11 between + 651 tail) + 1 empty = 1,480 observed; 528 prior-context windows; 301/301 targets have earlier observations (min 8); targets 837,374 = 704,192 supervised + 133,182 context = 775 first + 132,407 recurrent; non-target 983,117 = `non_target_first` 51,797 + `non_target_recurrent` 931,320; available 1,820,491; target host pairs 28,932.
- All count columns non-negative; per-row conservation holds; all three non-target graph-context columns are 0.
- Original→REV: original **1,129 negative rows in `n_context_recurrent_in_segment`, sum −51,797** (first row −1,579; first-count +51,797) → **0**. Exactly the two context columns changed on exactly those 1,129 rows (2,258 cells → 0) + 2 appended columns; **301/301 target rows identical on all 60 original columns**; **1,180 non-target rows identical on all other original columns**; column order preserved. Old 67 checks are a subset of new 95 (+28); replay 97→103 (+6); coverage 164→198 (+34).
- `audit_120/index_comparison.csv` (1,481 rows) matches REV on all 7 expected fields and original observed values; `negative_counts_before_after.json` matches.

### 2.4 Independent last-seen replay, cold/gap, parity

- Independent replay from `temporal_index.source_hosts`: full grid 1,481 windows; truncated 830 windows; skip 651 tail windows / 500,147 observations / 45,938 writes; 301 targets; **28,932 host pairs × 12 fields (history/gap/expired/valid/write-from-zero/placeholder, full+truncated) = 0 mismatches**; 0 window-count mismatches; all agree flags on. Full writes 111,910 (from-zero 37,291; expired reads 6,109); truncated reads/writes 65,972 (from-zero 23,563; expired reads 1,646) — match `replay_summary.json`.
- Flow aggregates: OOF 704,192; first_seen **16,630**; expired **1,510**; valid **686,052**; no usable **18,140 = 2.576%**; A 178 expired, B 1,332 expired; fold_a attack cold-start support 0; fold_b BruteForce 5,897 all SSH-Patator, 89 expired, FTP 0; gap=60 26 flows all valid, gap=61 30 flows all expired. Host-key validation: 301 windows, 837,374 flows, 28,932 pairs, 0 mismatches, 16,495/16,896 local-index changes (97.63%).
- **15/15 parity data files byte-identical to original**; checks 95/95, replay 103/103, coverage 198/198, real-data 105/105, revision 251/251, exit 0; no GRU/model trained and no temporal performance metric claimed.

### 2.5 Direction-aware worst deltas (12 rows)

- Recomputed from predictions: **12/12 `audit_120/worst.csv` rows match** paired CSV and recomputation; lower-is-better = maximum delta, higher-is-better = minimum, signs preserved. OOF attack→Normal **42, +0.036469** (old min 2027, +0.017473); OOF normal-FP **2027, −0.003466** (min 3407, −0.008999); OOF type **3407, +0.075238** (min 42, −0.021425); A/B/all-6 rows match (A attack→Normal 2027/A +0.218670; B type 3407/B +0.089450).
- Old numeric minima retained as `min_seed`/`min_fold`/`min_delta` for all 38 mean rows and equal `audit_120/worst.csv` reported values; all mean A/B/std/sign counts unchanged vs original; all 84 per-seed rows unchanged; `summary.json` has all 12 corrected rows (+ `fold_a`/`fold_b`); no stale old worst remains; manual `[−0.03,+0.01,+0.05]`, all-negative and tie expectations pass; report/verify selectors direction-aware.
- Paired means/signs: macro OOF **+0.018157** (per-seed +0.111694/−0.029508/−0.027717; 1+/2−); accuracy −0.015600; anomaly recall −0.025370; attack→Normal +0.025370; normal-FP −0.007114; type +0.012384; DoS −0.035351; BF −0.206125; FTP −0.241935; SSH −0.157933; fold-equal −0.001049; group-equal +0.096648 (3/3).

### 2.6 Four-way both-wrong decomposition (84 rows)

- Recomputed from 6 OOF prediction files; **84/84 CSV rows** and conservation match. OOF 3-seed means: both Normal **6,748.33**; G1 Normal / no_graph wrong attack type **4,892.33**; no_graph Normal / G1 wrong attack type **272.67**; both wrong attack type **1,591.00**; attack both-wrong **13,504.33**; normal-truth both-wrong **336.33**; incl normal **13,840.67**; both correct **650,745.33**. Per-seed attack both-wrong 13,818 / 13,779 / 12,916.
- **24/24 per-seed/fold/attack-class cells** match `audit_120/error_cells.csv` on all four counts (0 differences). JSON `per_seed_oof`/`mean_over_seeds_oof` and all 7 `expected_120a` checks match; `all_expected_120a_match = true`.
- `same_key_2x2.csv` (60 rows) retains all old 2×2 columns; removes flawed `both_wrong_type_confusion` (6,756.0) and adds the four mutually exclusive columns; attack rows equal decomposition, Normal rows NA; sums hold. Per-model independent anomaly/type rates remain from each model's confusion matrix and are unchanged.

### 2.7 Invariance, source changes, recovery guard, tests, substantive evidence

- Original→REV: 263 common files; **227 byte-identical**, **36 expected differences** = 13 derived/non-temporal + root `run_manifest.json`/`checksums.txt`/`checksums_info.json` + `temporal_index.csv` + 19 temporal files; **0 unexpected**. Weights **6**, predictions **12** (9 new + 3 G1 replay OOF), logs 6, results 6, order traces 6, identity 6, audits 7, snapshots/train 14: all byte-identical. Main table `03b00506…`; **21 key outputs** (12 scoring tables + 3 cold + 3 gap + 3 replay) and **15 parity files** byte-identical.
- Only non-corrected diffs: `task_status` checkpoint paths remapped to REV (values unchanged); `oof_verification`/`g1_replay` JSON differ only in `generated_at`; report snapshots hold fixed scripts. `source_before/` holds original manifest/checksums/index/original tables/snapshots byte-identically.
- Active scripts = `source_after`: report `b685202d…` (old `6a77d75d…`), verify `45ee45ba…` (old `6c1dbe7f…`), train `819f1252…` (old `e05ea94c…`); preflight/common/arch/config/existing test unchanged; diff covers the 3 changed scripts.
- Guard: `pilot_gate_binding.json` written at pilot-gate pass (run id, protocol/config, pilot verification/report, pilot weights, dependency/source/input fingerprints); `fast_guard_non_first` before every non-first task (normal transition, later-only, resume); missing/mismatch blocks before task; full replay cached; existing gate compatibility **6/6**.
- Independent reruns (`python -B`): **16 + 9 + 21 + 16 = 62/62 OK**, exit 0; stored `tests/lead/*.log` agree; 21-test file covers temp-copy guard mutations and manual direction/4-way/audit-cell expectations.
- **Substantive evidence unchanged from the audited set:** TV `4acc9916…` (all_passed, exit 0, 6 tasks, 6 replay), IR `f001f67a…` (all_passed, exit 0, **29.66 s**, 17 tables, **10,394** comparisons, 0 mismatches, 12 unique checkpoints = 6 new + 6 reused, G1 baseline 2,112,576 rows / flips 0 / max diff 0.0, 6 OOF passed), IR.md `37d0a65b…`, summary `a48d64a2…`, paired `f0d4035f…`, error CSV `386b5402…` / JSON `f4e7cbc9…`, same-key `a1f79be8…`, main `03b00506…`, index `402dc4c4…`, comparisons JSON `27e16afb…`.

### 2.8 docs/120B content and final-state evidence consistency

- docs/120B carries: 0 new training; the three corrected results; recovery guard; 62 tests + 6/6 gate; 354/354, 261/261, 301/301, main `03b00506`; 17 table families, 10,394 comparisons, 0 mismatches, 29.66 s, 12 unique checkpoints, 2,112,576 G1 baseline rows, 6/6 new OOF; 120A errata and fixed-FPR conclusions (B 0.1% G1 leads all seeds; B 0.5%/1% no_graph leads all seeds; A all caps mean no_graph leads), positive/trade-off signs and ~2,474 fewer normal FPs / ~9,044 more attack misses; 120 §4.2/§4.5 superseded; next step exactly **G1 vs delete-service topology, 6 runs if approved, not implemented/preflighted/started**; limitations retained; no overclaim (稳定优势 only negated); all 16 unique cited hash tokens resolve; 22 links / 0 broken.
- Updated evidence files now match final state: `tests/README.md` 62/62, 4 logs (earlier 46/46 explicitly marked superseded; pre-integration logs kept as history); `comparisons/original_vs_revised.md` 62/62, 24 data rows (25 lines incl header), explicit finalization note that REV manifest/checksums are finalized and **intentionally not** byte-identical to the original; `run_manifest_120b_notes.json` finalized=true/true, tests total 62 incl temporal_120b, 4 lead_final logs, states it was updated from the pre-finalization snapshot.
- Audit pending wording remains in docs/120B §0/§8 (INFO); lead will add PASS status and bind final docs hash with an addendum.

## 3. Limits of this audit

- Weights/predictions were verified byte-identically against the frozen 120 run; the original audit_119 independently replayed all 12 checkpoints (4,225,152 rows, flips 0), and REV's TV/IR record 12 unique checkpoints / 10,394 comparisons / 0 mismatches. This audit did not re-run the 12-checkpoint model replay; it re-verified weight/prediction bytes and unchanged tables, so the replay evidence carries forward.
- Temporal flow-level outcomes were cross-checked by an independent last-seen replay from the corrected index plus 15 parity files, cold/gap CSVs and the 25 temporal tests; per-raw-flow re-inference was not repeated.
- 118A/context claims come from frozen audit_118; the 1,820,455 extended table was not computed/claimed.
- The first-pass docs copy (`ee900716…`) was not retained, so "only stated regions changed" between passes rests on the specific old/new token checks, the new docs hash/size, and the unchanged substantive artifact hashes (TV/IR/summary/paired/error/same-key/main/index), not a byte diff. `finalization_120b.json` binds the current evidence files.

## 4. Bindings and reproduction

Final inputs: docs/120B `74f80748…` (251 lines, 27,688 B, 22 links); REV checksums `95aadc44…` (354/354); run_manifest `3fab5c17…`; checksums_info `eacc2456…`; finalization `2404b970…`; TV `4acc9916…`; IR `f001f67a…` (29.66 s; 17 tables, 10,394 comparisons, 0 mismatches); IR.md `37d0a65b…`; summary `a48d64a2…`; paired `f0d4035f…`; error CSV `386b5402…` / JSON `f4e7cbc9…`; same-key `a1f79be8…`; main `03b00506…`; REV index `402dc4c4…`; updated comparisons MD `9ab127f8…`; tests README `44022f62…`; notes `3688ce64…`; original checksums `fa2e4f9a…` / manifest `1c785421…` / index `5eec87e8…`; docs/120 `5cd9c60c…`; docs/120A `11fcc584…`.

Reproduce (read-only; independent reruns take ~81 s, mostly the 21-test guard suite):

```bash
cd /Users/polaris/项目/2027-thesis-network-anomaly
.venv/bin/python -B results/audit_120B/verify.py
```

Deliverables in `results/audit_120B/`: `verify.py`, `check.txt`, `report.md`, `manifest.json`, `checksums.txt` (hashes in `checksums.txt`).
