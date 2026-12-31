# 120B original vs revised comparison

Scope: 120A errata revisions 1–2 (worst-delta direction and four-way both-wrong
decomposition) plus the training recovery fast guard. No formal training or
new experiment was run. Temporal files are owned by another agent and are not
compared or modified here.

## Status

| Check | Result |
|---|---|
| Original run `results/p2/m4b_nograph_20261231_0930/` | **261/261 OK**, unmodified; checksums SHA-256 `fa2e4f9a…`; run_manifest SHA-256 `1c785421…` |
| Fixed report on REV | exit 0; 19 table/JSON artifacts written (including new error decomposition CSV/JSON) |
| Fixed independent review on REV | **all_passed=True, exit 0, 29.66 s**; 17 tables, **10,394 comparisons, 0 mismatches** |
| Weights / predictions / logs / results / order traces | byte-identical to original (6 weights, 12 prediction parquet incl. 3 new OOF + 6 per-run + 3 G1 replay OOF, 6 logs, 6 results, 6 order traces, 6 identity, 7 audits) |
| Main table | byte-identical to original (all per-seed and mean values unchanged) |
| Tests | 16 existing + 9 existing temporal + **21 new 120B** + **16 new temporal 120B** = **62/62 OK**; existing gate-fault scenarios **6/6** |
| Formal new training | **0** |

## Fixed source hashes

| File | Old (source_before) | New (active / source_after) |
|---|---|---|
| `scripts/p2/m4b_nograph_report.py` | `6a77d75d…` | `b685202d…` |
| `scripts/p2/m4b_nograph_verify.py` | `6c1dbe7f…` | `45ee45ba…` |
| `scripts/p2/m4b_nograph_train.py` | `e05ea94c…` | `819f1252…` |
| `tests/p2/test_m4b_nograph_120b.py` | (new) | `ddeaeecf…` |
| `scripts/p2/m4b_nograph_common.py` | `ab856692…` | unchanged |
| `scripts/p2/m4b_nograph_arch.py` | `8a6ec9bf…` | unchanged |
| `scripts/p2/m4b_nograph_preflight.py` | `c173391e…` | unchanged |

`REV/source_after/checksums.txt` lists all 9 copied files; the unified diff is
`REV/source_after/source_before_after.diff`.

## Corrected worst-delta rows (12)

`worst_*` now uses the metric direction: lower-is-better metrics
(`attack_to_normal_rate`, `normal_fp_rate`, `type_confusion_rate`) take the
**maximum** G1 − G1_no_graph delta; higher-is-better metrics take the minimum.
Signs are preserved. The old numeric-min values remain only as
`min_seed`/`min_fold`/`min_delta`. Full precision is in
`corrected_worst_12.csv`.

| Scope | Metric | Old (wrong) worst | Revised worst | Matches audit_120 |
|---|---|---|---|---:|
| oof_mean_of_seeds | attack_to_normal_rate | 2027, +0.017473 | **42, +0.036469** | yes |
| fold_a | attack_to_normal_rate | 3407, −0.003625 | **2027/fold_a, +0.218670** | yes |
| fold_b | attack_to_normal_rate | 2027, −0.012182 | **42/fold_b, +0.026141** | yes |
| all_6_cells | attack_to_normal_rate | 2027, −0.012182 | **2027/fold_a, +0.218670** | yes |
| oof_mean_of_seeds | normal_fp_rate | 3407, −0.008999 | **2027, −0.003466** | yes |
| fold_a | normal_fp_rate | 3407, −0.015519 | **2027/fold_a, −0.005327** | yes |
| fold_b | normal_fp_rate | 42, −0.003052 | **2027/fold_b, −0.001423** | yes |
| all_6_cells | normal_fp_rate | 3407, −0.015519 | **2027/fold_b, −0.001423** | yes |
| oof_mean_of_seeds | type_confusion_rate | 42, −0.021425 | **3407, +0.075238** | yes |
| fold_a | type_confusion_rate | 42, −0.047603 | **2027/fold_a, −0.000371** | yes |
| fold_b | type_confusion_rate | 2027, −0.019063 | **3407/fold_b, +0.089450** | yes |
| all_6_cells | type_confusion_rate | 42, −0.047603 | **3407/fold_b, +0.089450** | yes |

`m4b_nograph_paired_deltas.csv` now also carries `min_seed`/`min_fold`/`min_delta`
for every mean row (the old numeric-min values, confirmed equal to
`reported_seed`/`reported_delta` in `audit_120/worst.csv`). Means and
positive/negative counts are unchanged. `m4b_nograph_summary.json` now includes
`fold_a` and `fold_b` paired summaries so all 12 audit rows are present.

## Both-wrong decomposition (OOF, three-seed mean unless noted)

The flawed `both_wrong_type_confusion = both_wrong − both_wrong_anomaly_miss`
(6,756.0, which mixed single-model Normal predictions into type confusion) is
removed. Four mutually exclusive attack-class categories replace it, and each
sums to the attack both-wrong total. Full per-seed/fold/class rows and totals
are in `m4b_nograph_error_decomposition.csv` / `.json`.

| Category | 120A expected | Revised mean | seed 42 | seed 2027 | seed 3407 |
|---|---:|---:|---:|---:|---:|
| Both predicted Normal (both miss) | 6,748.33 | 6,748.33 | 7,313 | 7,118 | 5,814 |
| G1 Normal, no-graph wrong attack type | 4,892.33 | 4,892.33 | 5,720 | 5,661 | 3,296 |
| No-graph Normal, G1 wrong attack type | 272.67 | 272.67 | 38 | 58 | 722 |
| Both wrong attack type | 1,591.00 | 1,591.00 | 747 | 942 | 3,084 |
| **Attack both-wrong total** | 13,504.33 | 13,504.33 | 13,818 | 13,779 | 12,916 |
| Both wrong incl. Normal truth | 13,840.67 | 13,840.67 | 13,948 | 14,623 | 12,951 |
| Both correct | 650,745.33 | 650,745.33 | 657,968 | 662,309 | 631,959 |

Each model's independent anomaly miss/type-confusion rates in
`m4b_nograph_main_table.csv` and `m4b_nograph_anomaly_detection.csv` are
unchanged. The 24 data rows (25 lines incl header) of per-seed/fold/attack-class counts in
`m4b_nograph_error_decomposition.csv` match `audit_120/error_cells.csv`; the
review recomputes all rows from per-row predictions with 0 mismatches.

## Changed vs unchanged artifacts (excluding temporal and evidence directories)

**Unchanged (byte-identical):** all model weights, all predictions (new OOF,
per-run, G1 replay OOF), training logs, task results, order traces, identity
and audit files; `m4b_nograph_main_table.csv`, `m4b_nograph_anomaly_detection.csv`,
`m4b_nograph_per_fold_diagnostics.csv`, `m4b_nograph_confusion_matrices.csv`,
`m4b_nograph_five_class_metrics.csv`, `m4b_nograph_fold_equal.csv`,
`m4b_nograph_group_equal.csv`, `m4b_nograph_highlights.csv`,
`m4b_nograph_stability.csv`, `m4b_nograph_cost_table.csv`,
`m4b_nograph_g1_replay.csv`, `m4b_nograph_context_g1_inference_only.csv`.

**Changed (derived only):**

| File | Reason |
|---|---|
| `m4b_nograph_paired_deltas.csv` | corrected 12 worst rows; added `min_*` audit fields |
| `m4b_nograph_same_key_2x2.csv` | four both-wrong categories replace flawed subtraction |
| `m4b_nograph_summary.json` | corrected worst fields, `fold_a`/`fold_b` summaries, new error decomposition, revision note |
| `m4b_nograph_error_decomposition.csv` / `.json` | **new** per-seed/fold/class decomposition and totals |
| `m4b_nograph_task_status.csv` | path-only difference: checkpoint paths now point to REV directory; hashes/values unchanged |
| `m4b_nograph_oof_verification.json` | `generated_at` only; OOF parquet hashes unchanged |
| `m4b_nograph_g1_replay.json`, `arch/replay/g1_replay.json` | `generated_at`/replay record only; G1 replay OOF parquet unchanged |
| `technical_verification.json`, `independent_review.json`, `independent_review.md` | rerun after fixes (17 tables, 0 mismatches) |
| `snapshot_manifest_report.json`, `snapshots/report/…` | fixed report/verify snapshots; old report snapshot archived under `source_before/snapshots/` |

`m4b_nograph_task_status.csv` and the two replay/OOF JSON timestamps are the
only non-corrected differences; no model/training/prediction bytes changed.

**Finalization note:** after temporal integration and the lead's 62-test run,
`REV/run_manifest.json` (659f8abb…→final) and `REV/checksums.txt`
(feafa52d…→final) were finalized by the lead; they are intentionally NOT
byte-identical to the original run (original run remains 261/261 with
`1c785421…`/`fa2e4f9a…`). Pre-finalization clone copies are preserved in
`source_before/`. See `finalization_120b.json`, root `run_manifest.json`,
root `checksums.txt` and docs/120B for the authoritative final hashes.
