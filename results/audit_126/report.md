# Independent audit 126 — task 125 G3 relative-residual cap two-fold fixed-weight diagnosis

Audit directory: `results/audit_126/` (exclusive write scope; the auditor edited nothing outside it).  
Auditor: independent verifier `p2-verifier` (delegated by lead). Audit window: 2026-12-31 23:10–23:25 (Asia/Shanghai).  
Subject: final result dir **`results/p2/g3_cap_126_20261231_2340/`** (the only deliverable used for conclusions), `scripts/p2/g3_cap_diagnosis.py`, `tests/p2/test_g3_cap_diagnosis.py`, `configs/p2/g3_cap_125.yaml`. **0 new training; no training/threshold/kappa search; only the six existing G3 A weights were replayed (CPU float32 `eval`/`inference_mode`).** The auditor independently replayed all six weights, implemented the cap itself, and recomputed every table, decision rule, claim and 124 errata from raw predictions/flow diagnostics with its own code (no `g3_cap_diagnosis` aggregation/decision helpers for core recomputation).

## 0. Verdict

**PASS — 20 PASS / 0 FAIL / 0 INFO / 1 WARN** (exit 0; verifier 39.8 s, including six-weight replay, 2.11 M-row alignment/cap checks, all tables, rules, claims and errata; official tests 25/25; 36 independent negative checks).  
The single WARN is a minor non-blocking observation: claims row R12 (`normal_cost_reported` boolean rule) has empty/null `detail`; the normal-cost raw values are still in `decision.json` (`stats.concentration.normal_cost`, 3407 key2 0→0, 18-win 50→51) and in front-page claims F12/F13, and R12 `pass=true` is consistent. No substantive error was found in 2340.

Version history (preserved, NOT deliverables): 2255/2305/2310/2315 failed (failure.json, no manifest; forward_executed false/false/true/true; rule_change false); 2320 superseded (window_ranges mean rows summed instead of averaged); 2325 superseded (claims rule rows incomplete); 2330 superseded (paired `bad_old/bad_new/bad_delta` helper columns swapped; four cells, old_miss/new_miss, metrics, decision and claims unchanged). Final **2340** only is used.

## 1. Bound inputs, final 2340, provenance

| object | SHA-256 / state |
|---|---|
| 2340 `checksums.txt` | `e88ea4c2…` **28/28 OK**; 29 files = 27 manifest outputs + manifest + checksums |
| 2340 `manifest.json` / `preregistration.json` | `2404bdb0…` / `367d5243…`; 27 outputs; first_replay_at 23:14:32; prereg created 23:14:25 (freeze before replay; snapshot mtimes before prereg) |
| `claims.csv` / `decision.json` / `window_ranges.csv` / `paired_counts.csv` | `3fedb613…` (34×16) / `1602a882…` / `4e39c862…` / `c16e2d9e…` |
| config / script / tests | `52f6c6dc…` / `a3b504f5…` / `ce6ba82b…` — match manifest `code`, prereg and snapshot copies |
| six A weights | fold_a 42 `dd289041…`, 2027 `49ee9c98…`, 3407 `06cafad7…`; fold_b 42 `31f3add8…`, 2027 `a730b38b…`, 3407 `1184cc65…` — all old files (mtime before prereg), matching manifest/verified records |
| six input manifests | g3_122d **198/198** (`e1641a13…`), audit_122D **47/47** (`0c7dbf85…`), g3_miss_124 **14/14** (`4f340171…`), audit_124 **5/5** (`cded7e6b…`), audit_124A **11/11** (`4d7747d1…`), audit_124 post_audit **10/10** (`bb985a1a…`) |
| audit_122D verify | rc0; 12 tasks / 173 epochs / 26,028 forwards; `primary=[false,false]`, `cost=[true,false]`, `accuracy_goal=false` |
| docs | 125 `a2e2d495…`, 124A `3fe5c6ce…`, 124 `4aaebdae…` unchanged; 122D `0ae7134a…`, 122C `0c83cf41…`, 123 `07d6b87e…`, 122 `a8abfeb0…`, 122A `3ef01ee1…`, 122B `c151976b…`, G3 draft `6e1e1935…` unchanged |
| old artifacts | 121 RUN 252/252 (`0f6de3e2…`), 122B REV 299/299 (`6caac0d9…`), audit_122B 4/4 (`eab6245e…`) |
| git | HEAD `2a36e4e`; no tracked modifications; untracked = 124A/125/126 docs, config g3_cap_125.yaml, audit_124A, seven earlier + final 2340 dirs (2255…2340), cap script/tests, audit_126 |

Input checks before/after are identical except timestamp, all_ok, six rc0 checks with exact lines/hashes. `training_runs=0`, `new_formal_training=0`, `replay_weights=6`, `kappa=1.0`, scope “offline fixed-weight diagnostic; no training; no kappa search; no threshold search”. Script writes only under OUT; no optimizer/backward/train call, no alternate kappa/grid/threshold search; 122D 12 old checkpoints unchanged, no new checkpoints. Manifest outputs, code hashes, prereg hash, input checks, audit_122D verify, technical checks, experimental_performance and training_authorization all consistent with `decision.json` and independent results.

## 2. Independent replay of the six A weights (A and C)

Six weights replayed (CPU float32 `eval`/`inference_mode`, frozen views/loader, full context, supervised rows only):

| fold | seed | rows | A max prob diff | C max prob diff | A/C flips | trigger | flips | untrig prob diff | untrig flips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fold_a | 42 | 227,699 | 0.0 | 0.0 | 0 / 0 | 78,567 | 487 | 0.0 | 0 |
| fold_a | 2027 | 227,699 | 0.0 | 0.0 | 0 / 0 | 131,490 | 1,520 | 0.0 | 0 |
| fold_a | 3407 | 227,699 | 0.0 | 0.0 | 0 / 0 | 157,982 | 64 | 0.0 | 0 |
| fold_b | 42 | 476,493 | 0.0 | 0.0 | 0 / 0 | 418,949 | 7,012 | 0.0 | 0 |
| fold_b | 2027 | 476,493 | 0.0 | 0.0 | 0 / 0 | 247,004 | 1,948 | 0.0 | 0 |
| fold_b | 3407 | 476,493 | 0.0 | 0.0 | 0 / 0 | 253,375 | 28,155 | 0.0 | 0 |

- **2,112,576 rows** = 3×227,699 + 3×476,493; keys unique/exact; missing/extra/duplicate 0; field mismatches 0 for fold/window_key/avail_window/target_order/y/activity/capture_batch; train/val supervised-key intersection 0 per fold/seed; each fold 159/142 windows; A and C probabilities finite in [0,1], row-sum ≤1e-5 (max A 2.01e-7, C 2.03e-7), argmax==pred.
- A equals 122D saved OOF (704,192) and per-run predictions exactly (0.0, flips 0); C equals saved C exactly (0.0, flips 0); `alignment.json` and `replay.json` agree. A/C share one forward per weight; untriggered C is carried from A exactly.
- **Cap invariants (all 2,112,576 rows):** `R_cap ≤ F + 1e-6·max(1,F)` with 0 violations (max exceed negative); untriggered (R≤F) rows have `r_cap=r`, `s=1`, `R_cap=R`, A/C probabilities and predictions unchanged (diff 0.0, flips 0); triggered rows `R_cap≈F` (max |R_cap−F| 1.14e-5, relative ≤2.7e-7); residual direction never reversed (min cosine 0.99999975, 0 reversals); trigger = strict `R>F`; no F=0/R>0, R=0 or R=F rows occur in data (covered by unit tests); no-incoming rows 0; saved F/R/s/R_cap/ratio_before/ratio_after equal replay (0.0).
- **Trigger tables:** overall trigger **1,287,367 / 2,112,576 = 0.6093825736920234**; flips **39,186** (42 7,499; 2027 3,468; 3407 28,219). `trigger_rates.csv` 54 rows (3 seeds × fold_a/fold_b/oof × ALL+5 classes) and `trigger_summary.csv` 12 rows (3 seeds + mean × 3 scopes: n, trigger_n/rate, s min/p05/p50/p95/max/mean, before/after ratio p50/p95, flips, triggered attack/normal/A-miss/C-miss/A-fp/C-fp, untriggered diff/flips, cap violations) all match independent recomputation.

## 3. Tables (all recomputed independently)

- **metrics.csv 66 rows** (2 models × 3 seeds × 8 scopes + seed_mean × 8 + fold_equal): all equal. OOF mean **A/C Macro-F1 0.860422 / 0.867422 (+0.7000 pp)**, accuracy **93.8305 / 95.4517 (+1.6211)**, anomaly recall **88.8532 / 92.1864 (+3.3332)**, normal FP rate **0.2198 / 0.3031% (+0.0833)**, type confusion **0.8255 / 0.8752% (+0.0497)**. Per seed OOF Macro: 2027 A 0.874292→C 0.867513 (**−0.677955 pp**), 42 +0.989242, 3407 +1.788712; fold_equal +0.359157; fold_a A/C 80.53/79.70, fold_b 80.76/82.30.
- **classes.csv 330 rows / confusions.csv 1,650 rows:** all equal. OOF mean F1 WebAttack A 0.647023→C 0.639834 (**−0.7189 pp**), BruteForce A 0.794915→C 0.802329 (**+0.7413 pp**); no fold/seed with support has A recall >0 and C recall 0.
- **paired_counts.csv 108 rows / paired_fiveclass.csv 156 rows:** all equal; conservation and direction identities hold. OOF 3407 attack old_miss 64,955→new 36,934, rescued 28,023, new_bad 2; normal old FP 767→960; 2027 normal 925→1,999. OOF three-seed mean attack `bad_old 39,737.667→bad_new 27,855.0` (delta −11,882.667), normal `bad_old 764.333→bad_new 1,054.0` (+289.667) — 2340's corrected helper columns (`bad_old = rescued + always_bad`, `bad_new = new_bad + always_bad`, `bad_delta = bad_new − bad_old`) verified; cells, old_miss/new_miss, metrics, decision and claims are identical to 2325/2330. All rows retained (not triggered-only); type confusion separate from miss.
- **windows.csv 426 rows / window_ranges.csv 20 rows:** all equal. Mean rows are **strict three-seed averages** (n_windows 142/18/2/16/124; supports 154,669/18,158 etc; not sums). 3407 key2 Hulk miss **29,472→9,626**; 18-window **56,904→28,943**; 18-window normal FP 50→51; key2 normal 0→0; three-seed mean 18-window Hulk flow miss **0.148537→0.085837**; valid/unsupported windows and trigger counts match.

## 4. Decision rules, claims and front-page traceability

Frozen rules re-evaluated independently (all differences C−A in pp, per seed first then mean):
- **macro FAILS**: mean +0.7000 >0, positive seeds 2/3 (passes), **worst seed 2027 −0.677955 < −0.50 (fails)**, fold_equal +0.359157 >0 (passes).
- **all other rule groups PASS**: accuracy +1.6211 ≥−0.50; anomaly recall +3.3332 ≥−1.00; normal FP +0.0833 ≤+0.50; type confusion +0.0497 ≤+1.00; minority WebAttack −0.7189 / BruteForce +0.7413 ≥−1.00 and no positive→zero recall; concentration 3407 key2 29,472→9,626, 18-win 56,904→28,943, mean 18-win flow 0.148537→0.085837, same-window normal cost reported (key2 0→0, 18-win 50→51); trigger 1,287,367 effective.
- **all_rules_pass=false; recommendation=stop; trigger_effective=true; training_authorization.authorized=false; run_status=technical_validation_passed; direction “C - A (new minus old)”; kappa=1.0.** No “complete”, “adopted” or “采用” wording; no further_research recommendation. Exactly matches `decision.json`; technical checks match independent replay (A diff 0.0, flips 0, C row-sum dev 2.03e-7, cap/direction/untriggered/no-incoming 0).
- **claims.csv 34 rows × 16 cols** = F01–F20 + R01–R14 with A/C/diff/unit/threshold/operator/pass/rounding/detail: every claim's values equal independent recomputation from metrics/classes/window_ranges/trigger_summary/decision; R01–R14 carry unit and detail JSON (raw values, difference, threshold, pass); **F18 = 2027 worst-seed macro −0.677955**, F19 42 +0.989242, F20 3407 +1.788712; R01 detail `min_seed_diff_pp = −0.677955`, positive_seeds 2; F08–F15 and R09–R13 front-page numbers traceable by source_table/filter/row_key; F16/F17/R14 consistent with failed decision; R12 boolean pass=true with detail null (see WARN).
- **WARN (minor, non-blocking):** R12 (`normal_cost_reported`) `detail` is null; normal-cost raw values are present in `decision.json` `stats.concentration.normal_cost` and front-page claims F12/F13; R12 pass consistent. Optionally embed normal_cost JSON in R12 detail later.

## 5. 124 errata (independently from raw 124 flow_diagnostics + 124A)

- **Recall direction:** frozen rule is Δrecall = C−A ≥ −1.00 pp; synthetic −0.80 passes and −1.20 fails in the independent evaluator; 124A review and 125 task book state ≥ −1.00. 124 original `4aaebdae…` and 124A unchanged.
- **Single-window vs combined ratio medians (3407, true DoS Hulk, same-key outcomes):** 10:59 new_miss n=17,764 ratio median **2.066** / always_detected n=97 **1.057**; 11:00 **11,675 / 1.719** and **53 / 0.864**; **two-window row-pooled 29,439 / 1.720** and **150 / 0.946** (not average of medians; average 1.8925 ≠ 1.7205). Pooled norm medians: new_miss ‖f‖ 8.51, ‖r‖ 15.83; always_detected ‖f‖ 16.91, ‖r‖ 17.89. `ratio_r_f` equals norm_r/(norm_f+1e-8) within 1.3e-7.
- **3407 Hulk Normal margin:** two key windows **−12.170789 → +1.760739** (crosses zero); 18 windows **−7.144661 → −0.824391** (still negative); only key2 crosses zero. Matches the preserved `errata_checks.json` (2255) within float32 precision.
- **124A material:** audit_124A 11/11 OK; `fixed_weights.csv` `d2c3a7c5…` and `class_scores.csv` `8cf60a70…` present; the 0.5-residual halving comparison is fold_b-only and used only as same-scope fixed-weight reference (not for inference-mode selection). No old audit CSV was overwritten.

## 6. Tests and independent negatives

- Official `tests/p2/test_g3_cap_diagnosis.py`: **25/25 OK** (rerun; log in `tests.log` / `_run/`).
- Independent negative reproduction (**36/36**): hand cap cases (F=5/R=10 → s=.5, R_cap=5; F=5/R=2 unchanged; F=R untouched; F=0/R>0 clears; R=0; both zero; no-incoming residual zero; non-finite rejected; idempotence and direction); shuffle restore; duplicate/missing/cross-fold/window/label/wrong-weight rejection; zero-denominator NA; genuine paired table passes; single-cell tamper rejected; equal-opposite two-cell tamper structurally valid but detected by independent raw recompute; per-threshold boundary/pass/fail for macro mean, positive-seeds, worst seed, fold_equal, accuracy, recall, FP, type confusion, minority, positive→zero recall, concentration inequalities, normal-cost reporting, trigger zero, missing values; direction reversal, one-seed lead, failed-decision no-complete/adopted guard; single-vs-combined median. Negative cases only on temp copies; no deliverable modified.

## 7. Caveats and limitations

- **docs/126 not yet audited**: being written concurrently; a targeted addendum will bind its final hash and check the front-page A/C table, the three questions (which flows trigger; FP/class costs; whether further-research condition is met), separation of technical/experimental/training authorization, the 124 errata appendix (original position, old wording, corrected value, source), actual path/commands, “fail → stop”, wait-for-GPT and no-training statements, and cited numbers.
- Audit is of frozen fixed-weight replay outputs; it does not re-run 122D training, does not build features from raw traffic, and does not claim generalization. A/C are fixed-weight interventions; the exploratory rules are not 122D adoption criteria; 124A halving is fold_b-only.
- Earlier versions are preserved with failure/superseded records and were not used for conclusions; 2325/2330 differ only in claims metadata/window_ranges mean semantics (2325) and paired helper columns (2330); 2340 is the final deliverable.
- Verifier reuses frozen 122D view construction and weight reload; all replay extraction, cap computation, alignment, tables, rules, claims and errata are independent code. No edits outside `results/audit_126/`; no training.

## 8. Reproduction and deliverables

```bash
.venv/bin/python -B results/audit_126/verify.py
```

Deliverables in `results/audit_126/`:

| file | SHA-256 |
|---|---|
| `verify.py` | `f06e436c43e54c9000246281cd65d71fda27165eae6c82f4f331eeb9b005bd5f` |
| `check.log` | `47e8e0fc7e19bd7ebf166a1be10f00dc1bdd34925099cd3aed5269586ed22187` |
| `tests.log` | `d46c4649a373ffc5b7caa1937259f1e7d012a65dd5cf87974a4579ebc2cc2815` |
| `check.json` | `767d633c6768ab2966db25b66d6ed923d09e1871f6f668841aca8993568e0d99` |
| `report.md` | self — see `checksums.txt` |
| `manifest.json` | hash in `checksums.txt` |
| `checksums.txt` | covers verify.py, check.log, check.json, tests.log, report.md, manifest.json (not self) |

Supporting: `check.json` (structured results), `_run/tests_g3_cap_diagnosis.log` (official test output). Development logs removed; canonical results are `check.log`/`check.json`.
