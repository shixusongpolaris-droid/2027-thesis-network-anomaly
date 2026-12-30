# Independent audit — docs/111 strict v2 target-window graph coverage

Audit directory: `results/audit_111/` (exclusive write scope; the auditor edited nothing outside it).
Auditor: independent verifier `p2-verifier` (delegated by lead), 2026-12-30.
Inputs: five raw CSVs, old `rows.csv.gz`, M2 `split_epochs.csv`, M3 fold table, saved raw 23-dim payloads, and the canonical run artifacts below.

## 0. Verdict

**PASS on all substantive checks.** The final default run

```
.venv/bin/python -B results/audit_111/verify.py       # exit code 0
```

reported **84 PASS, 0 FAIL, 1 WARN, 0 INFO** (elapsed **331.1 s**, including the 71-test required modules and the 163-test full discover). No FAIL; **one WARN** (non-blocking, documentation only): the strict v2 report's three docs links use `../docs/...` and resolve under `results/p2/`; they should be `../../../docs/...`. Time v2 (0/25) and fold cache (0/0) report links are clean. The strict v2 canonical run, time v2 canonical run and fold cache all independently reproduce docs/111's required numbers: target windows **144/49/110**, **150/53/114**, **150/52/113**; v1 gap **19,348** flows / **19** windows resolved; v2 host/service refit **28,679 / 35,345** vs v1 **27,418 / 31,733**; temporal/flow identical v1; supervision exported from actual graphs with missing=extra=duplicate=cross-partition=0 and identical supports; M3 2-fold OOF **704,192** with fold supports.

Canonical run IDs (confirmed by lead):

| role | canonical directory | notes |
|---|---|---|
| strict v2 | `results/p2/m2_strict_v2_20261230_1337` | completed; 156/156 checks; 33/33 checksums; build_strict_v2 `4ebb4cd0…` |
| time v2 | `results/p2/time_precision_v2_20261230_1308` | 44/44 checksums; links 0 broken |
| fold cache (M3 2-fold) | `results/p2/m2_strict_v2_foldcache_20261230_1326` | 25/25 checksums (26 files), 14/14 checks, 4.95 GB |
| v1 strict / time / replay | `m2_strict_20261230_1127` / `time_precision_20261230_1134` / `m2_strict_20261230_1135` | untouched |
| raw labels / old M2 | `raw_labels_20261230_1058` / `m2_history_20261230_1023` | untouched |

Process records (not canonical, ignored): `m2_strict_v2_20261230_1312` failed during report writing (`KeyError: graph_nodes_total`; data artifacts valid); `m2_strict_v2_20261230_1325` finished 150/156 checks (failed 3 pending-flow assertions, `m3_oof_reconcile_v1`, `tests_discover_pass`, `report_written`, again a `graph_nodes_total` report KeyError); `m2_strict_v2_dev1..4`, `m2_strict_v2_foldcache_dev1fc`, `m3_*_dev*`, `m3_smoke_*` are development/process dirs. 1337 is the fixed final run.

This audit verifies docs/111's items 1–6 and the frozen M3 2-fold OOF/fold cache. It does **not** start M3, does not train a model, and is not a GO decision; M3 still needs the lead's explicit GO.

## 1. Method and independence

`verify.py` reuses the auditor's own independent helpers from the docs/109 audit (`results/audit_109/verify.py`: chunked raw-text reader, 12h clock rule, availability arithmetic, exact duplicate handling, label mapping, graph builder incl. edges/degree/full fingerprint, fit functions). It does **not** call `scripts/p2/strict_v2.py`, `build_strict_v2.py`, `strict_v2_fold_cache.py`, `time_precision_v2.py` or any p2 core module for recomputation. It independently:

- rereads all five raw CSVs and old `rows.csv.gz`, recomputes raw counts, labels, duplicates, old-key overlap, strict scored set and exclusions;
- applies its own 12h clock and availability math for offsets 0 / 30 s / 59.999999 s and derives target windows itself from final scored keys;
- rebuilds all **303** fixed-3-split target graphs, all **301** per-fold target graphs, and the mid/end time-v2 target graphs (**317** + **315**) from raw endpoints/timestamps, comparing every graph field (full fingerprint, flow-key/edges/degree/host_x/service_x hashes, node counts);
- refits host/service from rebuilt target graphs and flow76 from raw-re-read numeric features, and recomputes temporal fits from the saved raw 23-dim payloads;
- exports/validates supervised nodes against the scoring mask and graph node sets, independently of the run's own export function;
- recomputes the 2-fold OOF set/supports/lost/reconciliation from raw availability + `configs/p2/folds` table, and the per-fold graph indexes/fit stats;
- reruns the required tests, full discover, and checksums.

## 2. Commands, exit codes, tests

| step | command | exit | result |
|---|---|---:|---|
| independent audit (default) | `.venv/bin/python -B results/audit_111/verify.py` | **0** | 84 PASS, 0 FAIL, 1 WARN, 0 INFO; `check.txt` |
| required v2 tests | `.venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_strict_v2 tests.p2.test_time_precision tests.p2.test_time_precision_v2 -v` | **0** | **71 tests, OK** (90.0 s); `tests_required_v2.log` |
| full discover | `.venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_*.py' -v` | **0** | **163 tests, OK** (175.6 s); `tests_discover_v2.log` |

Required modules = 9 strict-isolation + 8 refit + 14 strict-v2 + 21 time-precision + 19 time-precision-v2. New delayed-flow regression tests `test_fixture_flow_completes_in_same_split_unselected_window` and `test_v2_creates_target_graph_at_avail_window_and_flow_supervised_there` both ran and passed (verified from the log and source).

## 3. Strict v2 target-window coverage and graph content

### 3.1 Target windows and v1 gap (independently derived from raw scored keys)

| item | independent result |
|---|---:|
| fixed 3-split scored rows | 201,051 / 222,284 / 280,401 = 703,736 (same keys as v1, hash `31397109…f4829`) |
| target windows from final scored keys | **303** = 144 train / 49 val / 110 test |
| v1 old start-window graphs | 284 = 135 / 43 / 106 |
| v1 gap: scored flows whose avail_window had no old graph | **19,348** = 517 train / 18,399 val / 432 test |
| gap by class | train Normal 513, Scan 4; val Normal 1,284, DoS/DDoS 17,115; test Normal 432 |
| missing gap windows | **19** = 9 / 6 / 4 |
| added target windows vs v1 / old windows dropped | 19 / 0 |
| delayed scored flows (avail_window != start window) | **167,724** (all supervised at their avail_window; none moved back) |
| target windows under minute_mid / minute_end | **317** = 150/53/114; **315** = 150/52/113 |
| v1 reference gap under mid / end | 20,973 / 66,002; old start windows dropped under end = 2 |

`target_windows.csv` matches the independent list in every field (target_order, session, window_start, epoch, frozen_split, old_start_scored, n_scored, n_delayed; 0 mismatches). `coverage_gap.json` and `time_assumption_coverage.json` match the independent v1-gap/v2-target/delayed accounting. Every scored flow's avail_window is a target window (v2 missing = 0).

### 3.2 Target graphs contain ALL strict-visible flows at avail_window; context not supervised

All **303** target graphs rebuilt from raw endpoints/timestamps. `target_window_graphs.csv` and `graph_fingerprints_v2.csv` match on all fields (n_flows, n_supervised, n_context, n_hosts, n_services, full `graph_fingerprint`, flow_keys/edges/degree/host_x/service_x hashes, epoch/scope): 0 mismatches. Completeness: for every target window, `n_flows` equals the independent count of all strict-keep observations with that avail_window (0 mismatched windows); no context flow dropped and no delayed flow moved back. Graph totals: **838,485** nodes = **703,736** supervised + **134,749** context (6 context-only exact duplicates; label-invalid 0; label-conflict 0; unscored canonical 134,749); `context_only_supervised` = 0. `target_window_graphs.csv` n_supervised sums to 703,736; `scoring_graph_alignment.json` context counts equal the independent classification.

## 4. Refits: host/service changed, temporal/flow identical to v1

Host/service refit on the **144** train target graphs (all strict-visible context included):

| group | v1 n | v2 n | Δn | max mean |Δ| (column) | max scale |Δ| (column) |
|---|---:|---:|---:|---|---|
| host | 27,418 | **28,679** | +1,261 | 5.373552 (`degree`) | 359.1888 (`degree`) |
| service | 31,733 | **35,345** | +3,612 | 0.154884 (`log1p_degree`) | 0.238079 (`log1p_degree`) |

Mean/scale/median arrays, n, and max/relative diffs match `fit_stats_v2.npz` (≤1e-9), `host_service_v1_vs_v2.json` and `v1_v2_fit_comparison.csv`. v1 old-start-window reference is 135 graphs / 27,418 / 31,733.

Temporal 23 and flow76: fit rows **201,051** (train only; val/test 222,284/280,401 not in fit). Independent fits from the saved raw 23-dim payload and raw-re-read x76 match `fit_stats_v2.npz` and v1 1127 arrays to ≤1e-9 (actually exact arrays for temporal/flow), and the fit fingerprints equal v1: `fit_sample_keys a2851565…`, `temporal_raw 0e21b0aa…`, `temporal_std d96636f0…`, `flow_raw 3f18aa15…`, `flow_std c8e18e8a…`, `y_fit 24e84ddb…`. The v2 raw history payload (all 1,821,190 rows, 23 dims) is bit-identical to v1 (`660f2d73…`), as are per-variant payloads vs v1 time runs. `temporal_flow_v1_equality.json` all_equal=true; `fit_before_after.json` 14-row summary recomputed (means/scales ≤1e-9, medians ≤1e-6; old host/service reference recompute vs stored differs ≤8.3e-9/6.6e-9, so those two deltas use 1e-7).

## 5. Supervised-node export, prediction-key manifest, invariance

Supervised nodes exported from actual target-window graphs vs independent strict scoring keys:

- 703,736 rows, 703,736 unique (session, record) keys; **missing = 0, extra_supervised = 0, extra_candidates = 0, duplicate = 0, cross_partition = 0**, avail/split/y mismatches 0; supports and by-split identical (train 201,051 / val 222,284 / test 280,401; per-class supports identical to scoring keys).
- Every row matches independent fields: split == start/availability epoch, avail_window, y, y_graph, row_id, file, record, target_order, window_key, graph fingerprint, node_index bounds/uniqueness, n_window_nodes, n_window_supervised, graph_scope. Every supervised key appears in its independently rebuilt graph's flow-node set. All 167,724 delayed flows are supervised at avail_window. `scoring_graph_alignment.json` reports the same zeros/context counts.
- `prediction_key_manifest.csv.gz` is column-for-column/row-for-row identical to `supervised_nodes.csv.gz` (703,736 rows); same keys/supports for any future M3 model.

Invariance (v2 JSON, tests): perturbation **10/10** assertions, 20/20 training fingerprints equal, 12/12 fitted params diff 0, 144/144 training target graphs field-identical, supervised nodes identical; non-training side actually changed (1,304,841 val/test x76 rows, 502,685 scoring labels, 159/159 aux target graphs, 1,155 excluded rows never in stream). Label permutation **10/10**, 24/24 fingerprints unchanged (incl. target windows/supervised keys), 12/12 params, history/reset/keys/masks/targets/supervised unchanged; all 703,736 scored labels changed. `check_table.csv`, `isolation_assertions.json`, manifest agree: 156/156.

## 6. M3 2-fold OOF / fold cache (canonical 1326)

Independently computed from raw availability + `configs/p2/m3_folds.csv` (and fold cache `fold_table.csv`):

- Fold table equals `m3_folds.csv` on all 1,481 windows (fold_a 386 / fold_b 1,095; odd/even capture-batch groups).
- OOF (fold-epoch isolation: start fold == avail fold): **704,192** keys = fold_a **227,699** + fold_b **476,493**; supports Normal 347,698 / Scan 36,269 / DoS-DDoS 304,275 / BruteForce 13,833 / WebAttack 2,117.
- Lost old-frozen keys: **546** = old split train 213 + val 333; by start fold fold_a 251 / fold_b 295; all `cross_split_online`.
- Reconciliation with v1: intersection **703,667**, v1 lost **69** (start fold fold_a 39 / fold_b 30), v1-extra **525** (old train, fold_a); 704,738 − 546 = 704,192 = 703,667 + 525; 703,667 + 69 = 703,736.
- Per-fold val supports: fold_a Normal 181,904 / Scan 25,099 / DoS-DDoS 11,286 / BruteForce 7,936 / WebAttack 1,474; fold_b 165,794 / 11,170 / 292,989 / 5,897 / 643; train supports are the other fold.
- Per-fold target windows: **301** = fold_a 159 / fold_b 142; old start scored windows 284 = 151 / 133. All 301 target graphs rebuilt with fold isolation; 602 fit/val graph-index rows (n_flows/n_hosts/n_services/n_supervised/n_context/fingerprint/epoch/scope) match 0 mismatches. OOF manifest (704,192) and fold val manifests match keys/supports and all graph/node/target fields; fold summaries, `oof_summary.json`, reconciliation and M3 protocol `runtime_expectations` all match.
- Fold fit stats: n and flow76/host/service arrays independently recomputed from raw x76 + rebuilt fold graphs match `fold_<h>_fit_stats.npz` (fold_a fit rows 476,493, host 22,049, service 61,642; fold_b 227,699, 31,511, 40,259). Temporal fold mean/scale are **not** independently rebuilt (fold-epoch 23-dim history payload is not saved); temporal_n matches and arrays are finite. Fold graph-index/fingerprints were verified from rebuilt graphs, but the 4.95 GB `.pkl` payloads were checksum-verified only, not deserialized.
- Fold cache: 25/25 checksums (26 files) and manifest 14/14 checks; `training_runs=0`. No model training.

## 7. Time-precision v2 (canonical 1308)

- 44/44 checksums; 44-file manifest; report links 0 broken; tests_exit_code 0; training_runs 0.
- Target windows independently reproduced: minute_start **144/49/110** (303), minute_mid **150/53/114** (317), minute_end **150/52/113** (315); scored 201,051/222,284/280,401; 200,815/222,088/280,401; 193,808/216,627/280,401. v2 missing = 0; supervision missing/extra/duplicate/cross-partition = 0 for all three.
- For all three variants the auditor rebuilt every target graph (303/317/315) and recomputed fits: all graph fields match `target_window_graphs.csv`, completeness holds, temporal/flow fits equal v1 1134 arrays and fingerprints (max diff 0), host/service n/mean/scale/median match `strict_fit_stats.npz` and `v1_v2_fit_comparison.csv`:
  - minute_start: host 27,418→28,679, service 31,733→35,345;
  - minute_mid: host 24,942→26,881, service 31,725→37,341;
  - minute_end: host 27,806→30,033, service 30,718→37,039.
- `v2_target_coverage.csv` (all variants/splits/total) matches independent counts, graphs, missing=0, coverage/supervision booleans and scored counts. History payloads equal v1; availability counts equal v1 (CSV byte-identical; JSON numeric sections equal; only role/rationale prose changed); v1_reference_comparison all_unchanged=true.
- time v2 `strict_minute_start` target windows/graphs/supervised export/alignment are identical to canonical strict v2 1337 (decompressed gzip compare).
- Report states target counts, v1 gap 19,348 resolved, v2 host/service n, missing=0 and the minute-only/conditional-upper-bound/public-data caveats.

## 8. Preservation, process records, caveats

- v1 1127 (23/23), v1 time 1134 (24/24), v1 replay 1135 (23/23), raw 1058 (19/19), old M2 1023 (34/34) checksums unchanged; v1 strict/time/raw/old code/config/test hashes unchanged vs their protocols; guide/109/111 docs frozen; git HEAD `9f877fe` unchanged (no commit). No M3/M4 training; `training_runs=0` in strict v2, time v2 and fold cache.
- **WARN (documentation only)**: strict v2 report `results/p2/m2_strict_v2_20261230_1337/report.md` has 3 broken relative links to the guide/docs 110/docs 111 (`../docs/...` should be `../../../docs/...`). Numbers/data are unaffected; the auditor did not modify the frozen run. Time v2 and fold cache reports have 0 broken links.
- **Process records**: 1312 failed in report (`KeyError graph_nodes_total`), 1325 failed 150/156 checks (3 pending-flow assertions + `m3_oof_reconcile_v1` + `tests_discover_pass` + `report_written`, report KeyError); both produced valid data artifacts but are not canonical and are ignored here. 1337 is the fixed final run.
- **Snapshot note**: time v2 protocol snapshots `build_strict_v2.py` as `8694ec1c…` (pre-fix); time v2 only calls the `strict_v2.py` CLI (`cb6d4953…`), and the strict/config/raw hashes it uses match current files. Canonical strict v2 1337 records the final `build_strict_v2.py` hash `4ebb4cd0…`; current files match.
- Fold cache 1326 was built before the last report-only `build_strict_v2.py` changes, but it does not call `build_strict_v2.py`; its protocol hashes for `strict_v2.py`, `strict_v2_fold_cache.py`, config, raw layer and graph/build stream match current files, and its checksums pass.
- Not independently recomputed: fold-epoch temporal 23 mean/scale (no saved payload; n/flow/host/service verified); fold `.pkl` payload contents (checksum-only); v1 broken report links (frozen, not modified); VM/P1 latency evidence (out of scope); actual M3 model predictions (M3 not run).
- The audit itself wrote only `results/audit_111/`; no implementation/config/test/doc/old-run/dataset edits; no training; no git commit.

## 9. Artifacts

`verify.py` (single command, writes `check.txt` atomically, keeps previous as `check.prev.txt`; default runs required + discover tests, `--skip-tests`/`--skip-discover` supported), `check.txt` (final run output), `report.md`, `manifest.json`, `checksums.txt`, `tests_required_v2.log`, `tests_discover_v2.log`.

```
.venv/bin/python -B results/audit_111/verify.py
```
