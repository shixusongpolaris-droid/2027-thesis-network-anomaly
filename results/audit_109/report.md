# Independent audit — docs/109 P2 first-round fixes

Audit directory: `results/audit_109/` (exclusive write scope; nothing outside it was edited by the auditor).
Auditor: independent verifier `p2-verifier` (delegated by lead), 2026-12-30.
Inputs: raw CSVs + old `rows.csv.gz` + M2 `split_epochs.csv` + canonical run artifacts.

## 0. Verdict

**PASS on all substantive checks.** The final single-command run

```
.venv/bin/python -B results/audit_109/verify.py        # exit code 0
```

reported **153 PASS, 0 FAIL, 2 WARN, 1 INFO** (elapsed **376.5 s** including the four required test modules and the full `tests/p2` discover run). The only WARNs are local markdown relative links inside the strict and time reports (plus one pre-existing broken link in the preserved old-M2 report). No numeric, isolation, fit, invariance, checksum, preservation or test failure was found. Details of the link defects are in §5.

Canonical run IDs (confirmed by lead, and consistent with the artifacts):

| role | canonical run | status |
|---|---|---|
| raw label layer | `results/p2/raw_labels_20261230_1058` | canonical; 19/19 checksums |
| strict isolation + refit | `results/p2/m2_strict_20261230_1127` | canonical; 23/23 checksums; 88/88 checks |
| time-precision sensitivity | `results/p2/time_precision_20261230_1134` | canonical; 24/24 checksums |
| old M2 diagnostics | `results/p2/m2_history_20261230_1023` | canonical and unchanged; 34/34 checksums |

Process/superseded runs (not used as denominators): `m2_strict_20261230_1135` is a **replay** of the same frozen code and reproduces identical numeric artifacts (see §3.5); `time_precision_20261230_1124` is **superseded** by a report-formatter-only bug (minute_end printed as `+60s` instead of `+59.999999s`; JSON/CSV values are identical, see §3.4); `time_precision_20261230_1118` is a failed/aborted attempt without manifest/checksums; `m2_strict_dev_cache*` / `dev_cli_start` are development process directories and were not treated as runs.

This audit verifies the docs/109 fixes and their artifacts. It is not an M3 admission decision and does not re-audit M1/P1/M0 claims, the VM/P1 exact-timestamp measurements, or M3/M4/M5 results.

## 1. What was checked, and how independently

`verify.py` is self-contained. It does **not** call `scripts/p2/raw_observations.py`, `strict_isolation.py`, `build_stream.py` (except importing no p2 modules at all), `graph.py` or `time_precision.py` for its core recomputations. Its own code:

- reads the five raw CSVs in 100k-row chunks (raw text dtype) and computes counts, blank rows, timestamps, durations, endpoints, labels, exact raw-text duplicate groups and canonical retention;
- applies the 12-hour clock rule and its own first-cutoff-≥-flow_end availability arithmetic for offsets 0 / 30s / 59.999999s against M2 `split_epochs.csv`;
- rebuilds all 284 scored-window graphs (nodes, degrees, edges, full `graph_fingerprint`, edge/degree/node hashes) from raw endpoints and independently computed strict-keep membership;
- re-reads the 76 raw flow features from the CSVs (float64, and float32 to mirror the pipeline dtype) for old/strict train rows;
- recomputes temporal/flow76/host/service fits for **all three** time variants from the saved raw 23-dim history payloads plus its own train-row selections and its own rebuilt node graphs;
- recomputes availability-sensitivity CSV (all 81 rows) and JSON groups/crosstabs, history-change rates, fit class supports and the 1124-vs-1134 / 1127-vs-1135 comparisons;
- reruns the required tests, full discover and the standalone raw invariance check.

Indirect items (stored artifacts used because no saved payload permits a full independent rebuild) are listed in §4.

## 2. Commands, exit codes, test results

| step | command | exit | result |
|---|---|---:|---|
| full independent audit | `.venv/bin/python -B results/audit_109/verify.py` | **0** | 153 PASS, 0 FAIL, 2 WARN, 1 INFO; `check.txt` |
| required tests | `.venv/bin/python -B -m unittest tests.p2.test_raw_labels tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_time_precision -v` | **0** | **46 tests, OK** (154.9 s); `tests_required.log` |
| full discover | `.venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_*.py' -v` | **0** | **96 tests, OK** (159.5 s); `tests_discover.log` |
| raw invariance rerun | `.venv/bin/python -B tests/p2/test_raw_labels.py --checks-out results/audit_109/raw_invariance_checks.json` | **0** | 3/3 cases; JSON equal to raw run artifact |
| checksums | own SHA-256 over each line | — | raw 19/19; strict 23/23; time(1134) 24/24; old M2 34/34; 1124 24/24; 1135 23/23 |

Test evidence: required modules = 8 raw-label + 9 strict-isolation + 8 refit + 21 time-precision tests; discover = 96. Both logs show `OK` and exit code 0. The quick rerun of the raw invariance generator reproduces `invariance_checks.json` byte-for-value (all fields, including the base observation/x76/graph/history fingerprints).

## 3. Key independently recomputed results

### 3.1 Raw label layer (own chunked pandas reader; no p2-raw code)

| quantity | independent result | artifact expectation |
|---|---:|---:|
| raw physical rows (5 CSVs) | 2,109,792 | 2,109,792 |
| blank rows (all non-label obs columns missing), all in ThuAM | 288,602 | 288,602 |
| observation-valid nonblank rows | 1,821,190 | 1,821,190 |
| exact non-label duplicate groups / rows / extra context-only | 14 / 39 / 25 | 14 / 39 / 25 |
| hash candidates that are not exact raw-text groups | 0 | 0 |
| canonical rows | 1,821,165 | 1,821,165 |
| duplicate groups by session (Tue/Wed/ThuAM/FriPortScan/FriDDoS) | 4/6/1/1/2 | same |
| duplicate extras by session | 4/17/1/1/2 | same |
| scorable rows (canonical & label valid & no conflict) | 1,821,154 | 1,821,154 |
| label-valid / missing / unknown / out-of-scope | 1,821,179 / 0 / 0 / 11 | same |
| raw-label conflict groups / rows | 0 / 0 | 0 / 0 |
| y counts (Normal, Scan, DoS/DDoS, BruteForce, WebAttack, out-of-scope) | 1,265,546 / 158,930 / 380,688 / 13,835 / 2,180 / 11 | same |
| nonblank timestamps with nonzero seconds/microseconds | 0 | 0 |
| negative-duration sentinels (−1 µs, clipped to 0) | 87 | 87 |
| old frozen scored rows | 704,738 | 704,738 |
| old keys matched to raw observations, all canonical | 704,738 / 704,738 | same |
| old y mismatches / old window mismatches / old Timestamp-text mismatches | 0 / 0 / 0 | 0 / 0 / 0 |
| old rows in duplicate groups (canonical copies) | 6 | 6 |
| old split counts (train/val/test) | 201,720 / 222,617 / 280,401 | same |

`strict_exclusions.csv` exclusion reasons and all-observation excluded count also match independently derived sets.

### 3.2 Start-split → availability-split (12h clock rule + raw Timestamp + Flow Duration + M2 epochs)

Baseline (`minute_start`, offset 0) crosstab, all 1,821,190 observations: train→train 515,194; train→val 669; val→val 611,651; val→test 333; test→test 693,190; test→pending 153. Canonical (1,821,165): same except val→val 611,634 and test→test 693,182. Old frozen scored rows (704,738): train→train **201,051**, train→val **669**, val→val **222,284**, val→test **333**, test→test **280,401**; cross-split **1,002** (669 + 333), pending **0**; all-observation pending **153**. All zero mismatch against the expected tables.

### 3.3 Strict isolation + refit (canonical 1127)

| quantity | independent result |
|---|---:|
| strict scored rows (train / val / test) | **201,051 / 222,284 / 280,401 = 703,736** |
| strict scored windows | 135 / 43 / 106 |
| all-observation exclusions | **1,155** = cross_split 1,002 + pending 153 + invalid 0 + unavailable 0 |
| frozen scored rows excluded | **1,002**, all `cross_split_online` |
| context kept (all strict_keep) | **1,820,035** (canonical 1,820,010; exact-dup context 25) |
| strict scored key SHA-256 | `31397109…f4829` (matches `sample_counts.json`/keys CSV) |
| fit rows (temporal / flow76) | **201,051** (all train; 0 val/test rows in fit) |
| host node rows | **27,418** |
| service node rows | **31,733** |
| flows across 135 train fit-window graphs | **202,318** |
| old online fit n / old host n / old service n | 201,720 / 27,097 / 31,733 |

`strict_scored_keys.csv.gz` matches the independent scored set row-by-row: row_id order, session, record, split_start, flow_start_window, avail_window, y and all mask flags (0 mismatches, 703,736 rows). `strict_exclusions.csv` matches the independent exclusion set row-by-row: 1,155 rows, reasons/splits/flags 0 mismatches; `strict_split_epochs.csv` equals M2 `split_epochs.csv` on all 1,481 windows. `graph_fingerprints.csv` is reproduced for all **284** scored windows on all nine fields (n_flows/n_hosts/n_services, full `graph_fingerprint`, flow-key hash, edges hash, degree hash, host_x hash, service_x hash): 0 mismatches.

Fit recomputation:

- temporal (23) and flow76 (76) from the saved minute_start payload / re-read raw x76 and independent train-row selection match `fit_stats.npz` and `strict_analysis.json` to `<=1e-9` (actually 0 for the compared arrays); all 15 fit-fingerprint entries (`fit_sample_keys`, `temporal_raw/std`, `flow_raw/std`, `host_raw`, `service_raw`, `y_fit`, train graph/context/edges/degree/node/windows) match both `strict_analysis.json` and the canonical 1127 base fingerprints in `perturbation_check.json`/`label_invariance_strict.json`.
- host/service means/scales/medians match `fit_stats.npz` (`<=1e-9`); node rows and all node/edge/degree/graph hashes were rebuilt from raw endpoints.
- flow76 missing: train 312 (156 `Flow Bytes/s` + 156 `Flow Packets/s`), val 1,474, test 120; fallback columns 0.
- before/after max |Δ| vs old references, recomputed and matched to `fit_before_after.json` (means/scales ≤1e-9, medians ≤1e-6 because old medians are only stored rounded to 6 dp):
  temporal mean **0.158020** (`ss_last_gap`), scale **0.117838**; flow76 median **158.5**, mean **284,072.26**, scale **363,627.30**; host mean **0.130691**, scale **1.954514**, median 0; service mean **0.00215444**, scale **0.00831486**, median 1.9073e-05; old-preprocess temporal reference mean **5.29894**, scale **3.82990**.
- Old flow76 recomputed from raw float64 on 201,720 old train rows matches stored `preprocess_stats.npz` exactly; float32 mirroring explains the report's 8.45e-05 median and 0.015277 (`Flow Bytes/s` scale) difference.
- Saved before-reference arrays match stored old references: temporal/flow76 exact, host ≤8.3e-9, service ≤6.6e-9 (within the run's own stated float rounding).

### 3.4 Time precision (canonical 1134)

| variant | strict scored train/val/test | cross (scored / all) | pending (scored / all) | context kept (canonical / total) |
|---|---|---|---:|---:|---:|
| minute_start (+0s) | 201,051 / 222,284 / 280,401 | 1,002 / 1,002 | 0 / 153 | 1,820,010 / 1,820,035 |
| minute_mid (+30s) | 200,815 / 222,088 / 280,401 | 1,434 / 1,695 | 0 / 287 | 1,819,183 / 1,819,208 |
| minute_end (+59.999999s) | 193,808 / 216,627 / 280,401 | 13,902 / 14,276 | 0 / 2,201 | 1,804,688 / 1,804,713 |

All of the above were recomputed from the raw CSVs and match `strict_analysis.json` for all three variants, `strict_variant_comparison.csv` (all 81 availability CSV rows and all JSON groups/crosstabs, 0 mismatches), and `availability_sensitivity.json` (moved counts: scored_old 102,032 / 694,238; all 205,667 / 1,799,082; canonical 205,667 / 1,799,080).

All three variants independently reproduce fit rows/n (temporal 201,051 / 200,815 / 193,808; host 27,418 / 24,942 / 27,806; service 31,733 / 31,725 / 30,718) and every reported fit delta vs minute_start (temporal max|Δmean/scale| 0.039396/0.020465 for mid and 2.23943/0.571169 for end; flow76 57.333 / 65,083.8 / 65,053.1 for mid and 220.448 / 350,248.9 / 1,224,512.4 for end; host/service likewise). Fit class supports (e.g. minute_start Normal 165,614 ... WebAttack 1,239) also match. History-change rates recomputed from the raw payloads match `strict_variant_comparison.json` and the report: minute_mid all/scored **75.0344% / 71.3259%**, minute_end **51.0083% / 51.8821%**, including count of base-only kept flows (827 mid, 15,322 end) and per-split rates.

Code/config identity: all three variants used the same frozen `strict_isolation.py` (64ce2b78…), `raw_observations.py` (71d3d71a…) and `features_strict.yaml` (33c8d22f…), equal to current files and to 1127. `strict_minute_start` fit arrays equal 1127 `fit_stats.npz` (max diff 0).

Report claim checks (1134): explicitly states minute_start is a simulation/earliest-start assumption (not an observation), minute_end is a **conditional** upper bound only under floor/left-truncation (offset 59.999999 s; not a fact under rounding/dropped seconds), public CICIDS2017 cannot establish real second-level availability and must not be used to claim it, and real 15 s latency must come from the VM/P1 exact-timestamp chain (docs/104, docs/108; P1-2/M0/P1-4 figures quoted there were not re-measured here). The 1134 report table shows `minute_end | +59.999999s`; the only `+60s` occurrence is the process note describing the 1124 bug.

1124-superseded check: `availability_sensitivity.csv` is byte-identical between 1124 and 1134; availability JSON and raw-timestamp JSON are value-identical after dropping `run_id`/`generated_at`/`elapsed_s`; 1124's report contains the wrong `| minute_end | +60s |` row, 1134 does not. 1124's own artifacts still pass 24/24 checksums (preserved).

### 3.5 Replay / preservation

- 1127 vs 1135 (replay): identical `fit_before_after.csv/json`, `fit_stats.npz`, `graph_fingerprints.csv`, `strict_exclusions.csv/json`, `strict_stream_meta.csv`, `strict_split_epochs.csv`, `label_invariance_strict.json`, `perturbation_check.json`, `check_table.csv`; `strict_scored_keys.csv.gz` decompresses to identical bytes; `sample_counts.json` is identical except `raw_summary.elapsed_s`. 1135 is therefore a valid replay record but not a superseding/canonical run; its protocol/manifest/report/sample_counts differ in run-id/timestamp/bookkeeping, and `fold_isolation.json`/`isolation_assertions.json` were not compared field-by-field.
- Old M2 1023: 34/34 checksums; `build_stream.py`, `graph.py`, `features.yaml`, guide and old tests hashes match old M2 protocol, first-round manifest and the new runs' frozen hashes; report/manifest/protocol/checksums bytes+sha256 equal the pre-fix `first_round_manifest.json` record (report `e9d971a6…`, 15,600 bytes); old `fit_scope.json` online_full_nolabel n=201,720.
- Raw 1058: 19/19 checksums; manifest counts and old-M2-preservation 34/34 match. No model training: raw `training: not_run`, strict/time `training_runs=0`, no optimizer/checkpoint/model-forward commands; git HEAD unchanged at `9f877fe` (no commit).

### 3.6 Perturbation, label invariance, raw invariance

- Perturbation (`perturbation_check.json`): passed; **9/9** assertions; **15/15** training invariant entries equal (14 hashes + fit_rows_n); **12/12** fitted params diff 0; feature-matrix diffs 0; training graph window field mismatches all 0 (135/135 windows). Non-training effect confirmed: 1,305,996 rows perturbed / 515,194 train context untouched; val/test x76 changed 1,304,841, scoring labels 1,304,830, history rows 939,118 (max diff 241,314); aux graphs 149/149 changed; 1,155 excluded rows perturbed but stream features all NaN. The JSON's base fingerprints match the auditor's independently recomputed base fingerprints (14 hashes).
- Label permutation (`label_invariance_strict.json`): passed; **8/8** assertions; 20/20 fingerprints unchanged (fit+aux), 12/12 params diff 0, history/reset/observation keys/scored keys/masks/exclusions identical; all 703,736 scored labels changed and 1,821,179 raw-layer labels changed; before distribution matches the scored-key y counts, after matches class+1 rotation; `y_fit` hash changes. Base hashes agree with perturbation JSON and independent base recomputation.
- Raw invariance (`invariance_checks.json`): 3/3 cases (missing label, duplicate-label conflict, label permutation) passed; independent rerun is value-identical. Semantics checked: missing label stays in graph/context (y=-1, scorable false), conflict keeps 2 rows with canonical unscorable, permutation changes y only.
- Strict isolation assertions/check table: 88/88 checks passed (`check_table.csv`, `isolation_assertions.json`, manifest agree); fit only train; labels not in stream; fit_includes_val_or_test=false.

## 4. Independent vs indirect

**Independently recomputed here:** raw rows/blank counts; exact duplicate groups and canonical retention; label association and counts; old-key matching; all start→availability crosstabs for 3 offsets; strict exclusions and context/scored keys; strict temporal/flow76/host/service fits and all filter/edge/degree/node hashes for 3 variants; 284 graph fingerprints (all fields); fit before/after deltas; availability CSV/JSON (81 rows + groups + crosstabs); history changes; fit class supports; raw timestamp precision JSON counts; tests; raw invariance rerun; 1124/1134 and 1127/1135 value comparisons; checksums; old M2 hashes and report preservation.

**Indirect / not independently rebuilderable from saved raw payloads:**

1. **Old non-strict online history stream**: no saved 23-dim online feature payload for the old M2 stream, so old online mean/scale and n=201,720 are taken from `m2_history_1023/fit_stats.npz` + `fit_scope.json`; verified they equal `fit_before_after` old values and `before_temporal_*`, and the old train row count (201,720) was independently checked from `rows.csv.gz`. Old online stats were not recomputed from a re-run of the old stream.
2. **Old offline host/service graphs**: old node rows are not saved, so old host n=27,097/service n=31,733 and stored means/scales are taken from `preprocess_stats.npz`; the run's recomputed before-reference arrays match them within 8.3e-9 / 6.6e-9, and strict-side host/service were fully rebuilt. Old host/service **medians** are only saved rounded to 6 decimals in `fit_before_after.csv`, hence the 1e-6 tolerance on the two median delta rows.
3. **Real-data perturbation and real-data strict label-permutation runs** were not re-executed end-to-end (the run consumes raw data and full stream/graph; the auditor instead verified all JSON assertions, matched base hashes to independent recomputation, and reran the unit tests + raw invariance checks which cover the logic, including the real raw-label edit test).
4. **VM/P1 exact-timestamp latency figures** quoted in the time report are not re-measured from VM/P1 artifacts (out of scope; they are cited as the only valid source of real-second evidence).
5. **M1 leave-one-batch-out per-fold refit tables** in the strict report (§5.3, `fold_isolation.json`, `fold_fit_stats.npz`) were not re-derived here; the fold API is covered by the passing `test_refit`/`test_strict_isolation` tests and the report's own assertions, but the audit's minimum checks do not include a per-fold rebuild. The grouped 2-fold and M1 fold tables are stated as no-training development diagnostics.
6. `isolation_assertions.json`/`fold_isolation.json` differences between 1127 and its 1135 replay were not field-diffed (bookkeeping keys likely); all numeric data artifacts that were compared are identical.

## 5. Findings, warnings, caveats

**WARN (documentation only; lead will note in docs/110):**

- Strict report `results/p2/m2_strict_20261230_1127/report.md`: `[...](../docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md)` resolves to `results/p2/docs/...` (missing); should be `../../../docs/...` from the run directory. 1 broken link of 1 local link.
- Time report `results/p2/time_precision_20261230_1134/report.md`: `../109-P2首轮独立复核与M3准入条件.md` and `../108-P2首轮M0-M2与G0-G2交付.md` resolve to `results/p2/...` (missing); should be `../../docs/...`. 2 broken links out of 22 local links; other links fine. (Same defect in superseded 1124; not re-checked as canonical.)
- Preserved old-M2 report `results/p2/m2_history_20261230_1023/report.md` has the same pre-existing `../docs/...` broken guide link; it is a frozen diagnostic and was intentionally not modified.
- Raw report: 0 broken links (2/2 resolve).

**Non-blocking observations:**

- 1124 must not be cited as canonical; its report table misprints minute_end as `+60s`. Values are otherwise identical to 1134 and the bug is recorded in 1134 `process_notes.md`/report §10. 1134 fixes the table to `+59.999999s`.
- 1135 is a replay (same frozen code), not a second independent fit; its report/checksums/protocol identify 1135. Use 1127 as canonical.
- 1118 is a failed attempt (hash guard during a parallel edit); no manifest/checksums. Not a denominator.
- No M3/M4/M5 run is claimed or evidenced; manifests report `training_runs=0`; no git commit (HEAD unchanged).
- `minute_start` remains a simulation for public data; `minute_end` is conditional on floor/left-truncation; no public-data real-second claim is made. The 12h clock correction is schedule-supported, not packet-verified (report states this).
- The strict `check_table.csv` says `graph_flows=202318`; independent rebuild of the 135 train graphs gives 202,318 (verified).
- `fit_before_after.csv` old values are printed to 6 dp, so row-level comparison used 1e-6 tolerance; summary deltas were compared at 1e-9 for means/scales.
- This audit's write scope is `results/audit_109/` only; no implementation scripts/configs/tests/docs/old runs/datasets were modified; no M3/M4 training; no git commit.

## 6. Artifacts in `results/audit_109/`

| file | purpose |
|---|---|
| `verify.py` | single-command independent verifier (writes `check.txt` atomically, keeps previous as `check.prev.txt`; default runs the required test modules and full discover; `--skip-tests`/`--skip-discover` supported for cached logs) |
| `check.txt` | actual output of the final default run (153 PASS / 0 FAIL / 2 WARN / 1 INFO; exit 0) |
| `report.md` | this report |
| `manifest.json` | machine-readable audit manifest: canonical/process runs, hashes, output summary |
| `checksums.txt` | SHA-256 of the audit deliverables and evidence logs |
| `tests_required.log`, `tests_discover.log` | full unittest output (46 tests / 96 tests, OK, exit 0) |
| `raw_invariance_checks.json` | output of the standalone raw-invariance rerun (equal to raw run artifact) |

Reproduce from the repository root:

```
.venv/bin/python -B results/audit_109/verify.py
```

The script checks current code/config hashes against the frozen run protocols/manifests before recomputing, so a later edit to any audited script/config/doc is reported as a FAIL rather than silently producing a different result. No model is loaded or trained; no network/GPU use.
