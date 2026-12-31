# 119 §6 + 120B 时序准备 — G1_no_graph run (`m4b_nograph_120b_20261231_1045`)

**Status:** 120B §二.1 index-context revision complete. The corrected 1,481-window
temporal index has **0 negative count cells**; non-target observations are split into
`non_target_first` **51,797** + `non_target_recurrent` **931,320** = **983,117**; the
301 target windows' graph-context columns are **identical** to the frozen original
index. Lightweight last-seen replay, cold-start/expiry tables and gap boundaries are
unchanged. **Original 9 state-semantics tests + 16 new 120B regression tests = 25/25
pass. No GRU/G1/GAT model was trained; no temporal performance metric exists.**

This workstream only delivers a reproducible corrected index, history/expiry coverage,
replay masks, tests and before/after evidence. Coverage means causal history
availability only, not GRU benefit. Full-grid vs truncated replay agreement is for the
lightweight last-seen history/expiry masks only and **does NOT prove full GRU output
equivalence**.

Scope (exclusive write scope of this workstream, the 120B revision directory):

- `results/p2/m4b_nograph_120b_20261231_1045/temporal/` (everything here)
- `results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv` (top-level, 1,481 rows)
- `tests/p2/test_m4b_nograph_temporal.py` (existing 9 tests, unchanged)
- `tests/p2/test_m4b_nograph_temporal_120b.py` (new 120B regressions)

Not written by this workstream: `results/p2/m4b_nograph_120b_20261231_1045/checksums.txt`,
`.../run_manifest.json`, report/training files, docs, or anything under the frozen
original run `results/p2/m4b_nograph_20261231_0930/`. Lead finalizes run-level checksums
and manifest. The original run remains **261/261** checksum-valid; its own temporal
manifest remains **39/39**; the original index SHA-256 is still
`5eec87e8e878efacb37f89dc0d1f805f6119db7ac4a115f56dc1d244e5704c4f`.

## Time assumption (must be quoted with any result)

Schedule-supported, **minute-start simulated, not packet-verified**. There is no
CICIDS2017 PCAP in the repository. Raw `Timestamp` is floored to the minute; raw
hour<6 is shifted +12h; availability = `start_minute + max(0, floor((max(0, Flow
Duration) - 1) / 60,000,000))` minutes. Availability is assigned to the first grid
minute after the flow ends; no within-window sub-minute simulation is claimed.

## What the 120B fix changed (docs/120A §二.1)

**Original defect.** The original builder set `n_context = 0` on non-target windows but
derived `n_context_first_in_segment = n_obs_first_in_segment - n_supervised_first_in_segment`
from all observations. Those windows have no supervised flows, so the first-occurrence
count used every observation, and
`n_context_recurrent_in_segment = n_context - n_context_first_in_segment`
(= `0 - first`) became negative in **1,129 non-target windows**, summing to **−51,797**
(first grid row `FriDDoS|2017-07-07 15:30:00`: −1,579; minimum −1,807).

**Fix (no clipping).**

- Keep the target-graph meaning of `n_context`: only target windows compute
  `n_context_first_in_segment` and `n_context_recurrent_in_segment`.
- On non-target windows, all three graph-context counts
  (`n_context`, `n_context_first_in_segment`, `n_context_recurrent_in_segment`) are **0**.
- Add separate non-target observation columns `non_target_first` and
  `non_target_recurrent`; they conserve `n_obs`:
  `non_target_first = n_obs_first_in_segment`,
  `non_target_recurrent = n_obs - n_obs_first_in_segment`.
- The helper `derive_context_counts()` in `build_temporal_index.py` performs this split
  and never clips negatives; the builder's checks and tests assert nonnegativity and
  conservation.

| Quantity | Original index | 120B revised index |
|---|---:|---:|
| Negative count cells (all count columns) | **1,129** (all `n_context_recurrent_in_segment`) | **0** |
| Sum of `n_context_recurrent_in_segment` over negative rows | **−51,797** | **0** (none negative) |
| First grid row `n_context_recurrent_in_segment` | −1,579 | 0 |
| Non-target graph-context `n_context_first_in_segment` | 51,797 (wrongly counted) | **0** |
| Non-target graph-context `n_context_recurrent_in_segment` | −51,797 | **0** |
| `non_target_first` (new) | — | **51,797** |
| `non_target_recurrent` (new) | — | **931,320** |
| Non-target first + recurrent | — | **983,117** = non-target `n_obs` 983,117 |
| Target `n_context_first_in_segment` | 775 | **775** (unchanged) |
| Target `n_context_recurrent_in_segment` | 132,407 | **132,407** (unchanged) |
| Target context first + recurrent | 133,182 = target `n_context` | **133,182** (unchanged) |

**Parity with the frozen original index.**

- Changed existing rows: **1,129** (exactly the original negative rows); changed existing
  cells: **2,258** (= 2 corrected columns × 1,129 rows). All changed values are 0.
- Target rows: **301/301** identical on the two context columns and **301/301** identical
  on all 60 original columns; target rows have `non_target_first = non_target_recurrent = 0`.
- Non-target rows: **1,180/1,180** identical on all 57 other original value columns
  (window-key index identical); 1 row is the empty window.
- Original 60 columns keep their order; the two new columns are appended as columns 61–62.
- `results/audit_120/index_comparison.csv` expected corrected values match the revised
  index on **1,481/1,481** rows across all 7 checked fields; the audit's `observed_*`
  columns reproduce the original index.

**Evidence files** (all under this directory):

- `negative_counts_before_after.json` — original vs revised negative counts and totals
- `changed_rows.csv` — the 1,129 changed rows with old/new context values and the new
  non-target split
- `target_unchanged.csv` — 301 target rows, old/new context values and all-column equality
  flags (all true)
- `original_vs_rev_checks.json` — 251 expected/actual checks, output hashes, JSON
  semantic diffs (only metadata/hash/new-index-count/check-total fields differ)
- `real_data_verification.json` — real-data nonnegativity, conservation, structure,
  parity and audit match checks
- `revision_verification.json` — short machine-readable verdict and key numbers

## Exact commands actually run (project root)

```bash
# 1) 120B corrected full-grid index (writes temporal_index.csv + index_summary.json + index_checks.json)
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/build_temporal_index.py \
  > results/p2/m4b_nograph_120b_20261231_1045/temporal/index_stdout.txt 2>&1
echo $? > results/p2/m4b_nograph_120b_20261231_1045/temporal/index_exit_code.txt

# 2) lightweight last-seen replay + cold-start/gap tables (reads the corrected index)
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_last_seen.py \
  > results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_stdout.txt 2>&1
echo $? > results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_exit_code.txt

# 3) original 9 synthetic state-semantics tests (unchanged, read-only import of original replay)
.venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v \
  > results/p2/m4b_nograph_120b_20261231_1045/temporal/test_output.txt 2>&1
echo $? > results/p2/m4b_nograph_120b_20261231_1045/temporal/test_exit_code.txt

# 4) new 16 120B regression tests
.venv/bin/python -B tests/p2/test_m4b_nograph_temporal_120b.py -v \
  > results/p2/m4b_nograph_120b_20261231_1045/temporal/test_120b_output.txt 2>&1
echo $? > results/p2/m4b_nograph_120b_20261231_1045/temporal/test_120b_exit_code.txt

# 5) before/after evidence + original checksum verification (writes the 6 evidence files)
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/verify_revision_120b.py \
  > results/p2/m4b_nograph_120b_20261231_1045/temporal/verification_stdout.txt 2>&1
echo $? > results/p2/m4b_nograph_120b_20261231_1045/temporal/verification_exit_code.txt

# 6) merge checks, parse both test logs, write summary.json/summary.md/coverage_checks.json/test_summary.json
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/build_summary.py \
  > results/p2/m4b_nograph_120b_20261231_1045/temporal/summary_stdout.txt 2>&1
echo $? > results/p2/m4b_nograph_120b_20261231_1045/temporal/summary_exit_code.txt

# 7) write commands.json and temporal checksums.txt for this scope
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/finalize_manifest.py
```

Exit codes: index **0**, replay **0**, existing tests **0**, 120B tests **0**,
verification **0**, summary **0**, finalize **0**. Logs and exit-code files are listed
below; `commands.json` records the command/exit-code bindings.

Verify the original run was not modified:

```bash
(cd results/p2/m4b_nograph_20261231_0930 && shasum -a 256 -c checksums.txt)   # 261/261 OK
# original temporal/checksums.txt paths are project-root-relative:
shasum -a 256 -c results/p2/m4b_nograph_20261231_0930/temporal/checksums.txt       # 39/39 OK
```

Verify this directory's manifest (paths are project-root-relative):

```bash
shasum -a 256 -c results/p2/m4b_nograph_120b_20261231_1045/temporal/checksums.txt
```

## Verified counts (index 95/95 + replay 103/103 = coverage 198/198; verification 251/251)

| Item | Value |
|---|---:|
| Frozen grid rows | **1,481** |
| Sessions / continuous segments | **5 / 12** (6 per fold) |
| State-reset boundaries | **12** segment starts (run_start 1, session_change 4, fold_change 7); 12 segment ends |
| Target windows | **301** (fold_a 159 / fold_b 142) |
| Non-target observed windows | **1,179** = pre-first **517** + between **11** + tail **651** |
| Empty windows | **1** (Tue 2017-07-04 08:53, segment 8 index 0) |
| Observed windows | **1,480** |
| Partition check | 301 + 517 + 11 + 651 + 1 = 1,481 |
| Target positions | first **12**, intermediate **277**, last **12**, single-target **0** |
| Target preceding non-target observed context | pre_first **12** targets (517 windows), between **7** targets (11 windows), none **282** targets; context total **528** |
| Targets with prior observed windows | **301/301** (min 8); 289/301 have prior target windows |
| Target-window observations | **837,374** = supervised OOF **704,192** + context **133,182** |
| Target context first / recurrent | **775 / 132,407** (sum 133,182 = target context) |
| Non-target observations | **983,117** = non_target_first **51,797** + non_target_recurrent **931,320** |
| All available observations | **1,820,491** |
| Raw rows / nonblank Timestamp | 2,109,792 / 1,821,190; avail outside grid 153; cross-segment 546 |
| Revised index rows × columns | **1,481 × 62** (original 60 columns in order + 2 new) |
| Negative count cells (revised) | **0** |

`temporal_index.csv` carries one row per grid window. The original 60 columns are:
`grid_row, window_key, session, fold, grid_minute, window_start, segment_id, seg_index,
seg_len, segment_start, segment_end, is_segment_start, state_reset_before, reset_kind,
is_segment_end, state_reset_after, is_session_start, is_session_end, is_target,
target_order, target_ordinal_in_segment, target_position, window_role,
before_first_target, between_targets, after_last_target, empty_window, observed,
pre_first_target_observed, between_target_observed, tail_after_last_target_observed,
seg_target_count, seg_first_target_index, seg_last_target_index, prior_observed_windows,
prior_target_windows, prior_empty_windows, prior_context_observed_windows,
prior_context_region, n_obs, n_source_hosts, n_observed_host_pairs,
n_obs_first_in_segment, n_obs_recurrent_in_segment, n_supervised, n_context,
n_supervised_first_in_segment, n_supervised_recurrent_in_segment,
n_context_first_in_segment, n_context_recurrent_in_segment, n_oof,
n_oof_first_in_segment, n_oof_expired, n_oof_valid, source_hosts, source_host_count,
source_hosts_sha256, prepared_source_host_count, prepared_source_hosts_sha256,
source_host_set_matches_prepared`; 120B appends `non_target_first,
non_target_recurrent`. `source_hosts` is the sorted `;`-joined raw `Source IP` list;
`source_hosts_sha256` is SHA-256 of the sorted unique host set joined by newline.

## Stable source-host key validation (`host_key_validation.json`, unchanged)

- Raw `Source IP` vs prepared source `host_keys[src_idx]`: **301/301** target-window
  source-host sets match; **837,374/837,374** per-flow target-window observations match
  (0 mismatches).
- Target-window (window, source host) rows **28,932**; unique source hosts **6,622**;
  no source host maps to multiple local indices within one window.
- Same-segment repeat host-window appearances **16,896**; the per-window local host
  index changed in **16,495 (97.63%)** and stayed the same in only 401. The local index
  is therefore recorded only as a negative control and is **never** used as the memory
  key.

## Lightweight last-seen replay (no GRU/model; unchanged from original)

State = only each stable source host's last-seen grid `seg_index`; no learned state, no
G1/GAT, no labels/predictions, no PyTorch. Contract: read-before-write; same-window
write (gap 0) is invisible; reset at every continuous segment start (covers session and
fold changes); empty windows advance the clock by exactly one grid minute and write
nothing; gap = current `seg_index` − last-seen `seg_index` (full grid minutes including
empty windows); `gap > 60` expired, `gap == 60` readable/valid, `gap == 61` expired;
first appearance or expiry reads zero and the next write starts from zero.

| Path | Windows processed | Resets | Empty windows | Writes | Writes from zero | Target-host evals | Target windows |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) full 1,481-window grid | **1,481** | 12 | 1 | **111,910** | 37,291 | **28,932** | 301 |
| (b) stop each segment after last target | **830** | 12 | 1 | **65,972** | 23,563 | **28,932** | 301 |

- Path (b) skips **651** tail windows / **500,147** observations / **45,938** host-window
  writes. It keeps 301 target windows, 528 non-target observed windows (517 pre-first +
  11 between) and 1 empty clock-only window.
- Agreement on every target evaluation: target windows **301/301**, target window ×
  source host pairs **28,932/28,932**, OOF flows **704,192/704,192**; mismatches in
  history existence, gap, expired mask, valid mask, write_from_zero and read state are
  all **0**. Both paths give first_seen **16,630**, expired **1,510**, valid **686,052**.
- `replay_last_seen.py` reads the corrected index; its replay logic is unchanged from
  the original run. All **15/15** data outputs compared
  (`host_window_pairs.csv`, `target_host_replay.csv`, `target_window_replay.csv`,
  `replay_window_log.csv`, `cold_start_*.csv`, `bruteforce_by_fold_activity.csv`,
  `gap_*.csv`, `segment_summary.csv`, `host_key_*.json/csv`,
  `local_index_instability_examples.csv`) are **byte-identical** to the original run
  (hash compare in `original_vs_rev_checks.json`). `replay_summary.json` differs only in
  metadata (`generated_utc`, `run_id`, `baseline_commit`, `index.path/sha256`), the
  added `index.revision`/`index.context_counts_120b` fields, the target-window output
  path and the check total (97→103). The original **97** replay checks are preserved
  unchanged; **6** index-invariant checks were added (103/103 pass).
- **Recommendation (scope-limited):** For the lightweight last-seen history path, future
  development sequences may narrow non-target updates to the **528** pre-first + between
  observed windows, keep the 301 target windows and the empty clock-only window
  (830 processed windows), and skip the 651 tail windows (500,147 observations) without
  changing any target history/expiry evaluation.
- **Boundary:** this does **NOT** prove full GRU output equivalence. Learned GRU hidden
  state, non-linear updates, BPTT/training trajectory, pooling/normalization, or any
  later use of tail-window flows could still change target outputs. Retain the full-grid
  audit and require an explicit full-grid vs truncated model replay (fixed weights)
  before claiming GRU equivalence; do not narrow training sequences on the basis of this
  lightweight check alone.

## Cold-start / expiry (gap > 60), OOF flows (`cold_start_by_fold_class.csv`, unchanged)

Total OOF **704,192**: first appearance **16,630 (2.36%)**, history-expired **1,510
(0.21%)**, still-usable history **686,052 (97.42%)**. No-usable state = 16,630 + 1,510
= **18,140 (2.58%)**. First-appearance rate and no-usable-state rate are reported
separately. Target-host pair level: 28,932 pairs, first_seen 8,281, expired 771, valid
19,880, write_from_zero 9,052.

| fold | class | oof | first_seen | expired | valid |
|---|---|---:|---:|---:|---:|
| fold_a | Normal | 181,904 | 8,366 | 178 | 173,360 |
| fold_a | Scan | 25,099 | 0 | 0 | 25,099 |
| fold_a | DoS/DDoS | 11,286 | 0 | 0 | 11,286 |
| fold_a | BruteForce | 7,936 | 0 | 0 | 7,936 |
| fold_a | WebAttack | 1,474 | 0 | 0 | 1,474 |
| fold_b | Normal | 165,794 | 6,204 | 1,243 | 158,347 |
| fold_b | Scan | 11,170 | 70 | 0 | 11,100 |
| fold_b | DoS/DDoS | 292,989 | 1,990 | 0 | 290,999 |
| fold_b | BruteForce | 5,897 | 0 | 89 | 5,808 |
| fold_b | WebAttack | 643 | 0 | 0 | 643 |
| **ALL** | **ALL** | **704,192** | **16,630** | **1,510** | **686,052** |

- **A fold cold-start attack support = 0**: fold_a first_seen occurs only for Normal
  (8,366); Scan/DoS-DDoS/BruteForce/WebAttack first_seen are all 0. A-fold expired
  support is also Normal only (178), attacks 0.
- **B-fold BruteForce expired = 89; all 89 are SSH-Patator** (B-fold BruteForce = 5,897
  SSH-Patator flows; first_seen 0, valid 5,808). B-fold FTP-Patator has 0 flows. A-fold
  BruteForce is entirely FTP-Patator (7,936; expired 0, first_seen 0).
- **Gap 60/61 boundary:** OOF **gap == 60: 26 flows, all valid** (expired 0);
  **gap == 61: 30 flows, all expired** (valid 0). Target-host pairs: gap 60 **19**, all
  valid; gap 61 **23**, all expired.
- `cold_start`, `gap_buckets`, `paths`, `agreement`, `semantics` and `recommendation`
  blocks of `replay_summary.json` are value-identical to the original run
  (`json_equal` with NaN==NaN in `original_vs_rev_checks.json`).

## Tests (`test_output.txt`, `test_120b_output.txt`, `test_summary.json`)

```bash
.venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v      # Ran 9 tests in 0.013s — OK, exit 0
.venv/bin/python -B tests/p2/test_m4b_nograph_temporal_120b.py -v # Ran 16 tests in 0.337s — OK, exit 0
```

- **Existing 9 tests** (unchanged; import the original replay module read-only): gap 60
  vs 61; read-before-write/same-window invisibility; reset at session/fold/segment
  boundaries; empty window advances clock without fake observations; future
  perturbations do not change current outputs; local-index changes do not cross hosts;
  offline sequential replay equals per-window execution; expired read returns zero and
  next write starts from zero; write-from-zero flags.
- **New 16 120B regressions** (import the revised builder helper and revised replay
  module): synthetic reproduction of the non-target negative-context bug and its fix;
  synthetic nonnegativity/conservation; real-index grid semantics; real before/after
  negatives; real target conservation; real non-target conservation (51,797 / 931,320 /
  983,117); target rows unchanged vs original; non-target other columns unchanged and
  changed rows exactly equal to old negative rows; audit_120 expected values; cold-start,
  gap 60/61 and replay agreement/paths unchanged; 15 data outputs byte-identical to
  original; original 67 index checks and 97 replay checks preserved with 28+6 added;
  original index/checksum manifest frozen; revised `LastSeenMemory` gap/reset/empty
  semantics.
- Tests prove count and state semantics only, not model benefit; no GRU was trained.

## Verification (`verify_revision_120b.py` → `original_vs_rev_checks.json`)

`.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/verify_revision_120b.py`:
**251/251 checks pass, exit 0**. Groups: original_integrity 8, negative_counts 16,
conservation 24, grid_semantics 26, original_parity 20, audit_120 9, output_parity 2,
replay_checks 8, replay_summary 3, cold_gap_replay 118, index_checks 7, index_summary 10.
Index/replay checks: **95/95** (index, 67 original preserved + 28 added) and **103/103**
(replay, 97 original preserved + 6 added) = **198/198** in `coverage_checks.json`.
Original run checksums **261/261 OK**; original temporal checksums **39/39 OK**.

## Files

| File | Purpose |
|---|---|
| `../../temporal_index.csv` (top-level `results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv`) | Corrected 1,481-row index (62 columns; 60 original in order + `non_target_first`, `non_target_recurrent`) |
| `build_temporal_index.py` | Corrected index builder: `derive_context_counts()` target-only graph context + non-target split; original-index and audit_120 parity checks |
| `replay_last_seen.py` | `LastSeenMemory` + full/truncated replay + cold-start/gap tables; reads corrected index, replay logic unchanged; 6 added index-invariant checks |
| `verify_revision_120b.py` | Before/after evidence + original checksum verification + parity/audit checks; writes the 6 evidence files |
| `build_summary.py` | Merges checks, parses both test logs, writes summary.json/md, coverage_checks.json and test_summary.json |
| `finalize_manifest.py` | Writes `commands.json` and this scope's `checksums.txt` |
| `index_summary.json`, `index_checks.json` | Corrected index definitions/counts/hashes; 95 expected/actual checks |
| `segment_summary.csv` | 12-segment summary (matches `audit_118/windows.csv`); byte-identical to original |
| `host_key_validation.json`, `host_key_target_appearances.csv`, `local_index_instability_examples.csv` | Stable host-key validation and local-index negative control; byte-identical to original |
| `replay_summary.json`, `replay_checks.json` | Replay definitions/results; 103 expected/actual checks (97 original preserved + 6 added) |
| `host_window_pairs.csv` | Full-grid host-window history/expiry/write statuses (111,910 rows); identical to original |
| `target_host_replay.csv` | Every target window × source host, full and truncated paths, agreement (28,932 rows); identical to original |
| `target_window_replay.csv` | Per-target-window host/flow aggregates, both paths (301 rows); identical to original |
| `replay_window_log.csv` | Per-window clock/write log, both paths (1,481 rows); identical to original |
| `cold_start_by_fold_class.csv`, `cold_start_by_fold_class_activity.csv`, `cold_start_by_activity.csv`, `bruteforce_by_fold_activity.csv` | Cold-start / expiry tables by fold, class, activity; identical to original |
| `gap_buckets_by_fold_class.csv`, `gap_buckets_long.csv`, `gap_boundary_60_61.csv` | Gap buckets and exact 60/61 boundary; identical to original |
| `negative_counts_before_after.json`, `changed_rows.csv`, `target_unchanged.csv`, `original_vs_rev_checks.json`, `real_data_verification.json`, `revision_verification.json` | 120B before/after evidence and real-data verification |
| `coverage_checks.json` | Combined 198 checks with group/expected/actual/pass/note |
| `summary.json`, `summary.md` | Consolidated machine-readable and human-readable summary |
| `index_stdout.txt`, `index_exit_code.txt`, `replay_stdout.txt`, `replay_exit_code.txt`, `test_output.txt`, `test_exit_code.txt`, `test_120b_output.txt`, `test_120b_exit_code.txt`, `verification_stdout.txt`, `verification_exit_code.txt`, `summary_stdout.txt`, `summary_exit_code.txt` | Actual run logs and exit codes |
| `commands.json`, `checksums.txt` | Command/exit bindings; SHA-256 manifest for this scope |
| `../../../../tests/p2/test_m4b_nograph_temporal.py` | Existing 9 synthetic state-semantics tests (unchanged) |
| `../../../../tests/p2/test_m4b_nograph_temporal_120b.py` | New 16 120B regression tests |

## Key hashes (full manifest in `checksums.txt`; computed before finalize)

```
402dc4c4cee2d6dfb9794c7ba7bd34535feea301ed7e7b1b7798a4a2c438269a  results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv
54c4f509cb2e9e906923d96b4bb20918809694b6d548461e90653b2b191e4dfc  results/p2/m4b_nograph_120b_20261231_1045/temporal/build_temporal_index.py
1840c7d9d77e1cc2f3048aeb1ed9561fe25a9fbcce79f658fabf028b44bb7b74  results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_last_seen.py
1e0919ea61d98a783a5faee5e0c42ef3d6c21c87ff14c60fb108810ec3458b72  results/p2/m4b_nograph_120b_20261231_1045/temporal/build_summary.py
a4b1c864f2f7f80d39d13e504fe3e5a18b945ee834fe300cc87e954edf8adf11  results/p2/m4b_nograph_120b_20261231_1045/temporal/verify_revision_120b.py
183270c44b2507d4b75a1875c36499f2250e800564efa33b14f423333b3f824b  results/p2/m4b_nograph_120b_20261231_1045/temporal/finalize_manifest.py
06a0fdc2d64c1f5a8bb695d21be0b70905cea52d49fdaba52c96cc46f2005193  tests/p2/test_m4b_nograph_temporal.py
4274188922d970f8c1e214115a531063eb41b83cfd9845960c4648659116a0a4  tests/p2/test_m4b_nograph_temporal_120b.py
8e5eb25d8a962627f89cfb573e30e12541b9b07bcfeb94a2e27f66299ff0bb5f  results/p2/m4b_nograph_120b_20261231_1045/temporal/index_summary.json
0aa78bc0d6213a94bf94c6df7cf56502f8fc5248dcb70950dc935c137e109c32  results/p2/m4b_nograph_120b_20261231_1045/temporal/index_checks.json
5d28ea181ece1d29e6d1431cd85b5f3dd337ba9ae7decea3fb30f51bac59f836  results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_summary.json
416e95eff5d820b92a334ae8b3a28353b80bf55b3484ba6a30770d91fceb3ad2  results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_checks.json
7237abeff689dbc020d18d24502823a389db25f16d6fccffb771ea19c21807d4  results/p2/m4b_nograph_120b_20261231_1045/temporal/coverage_checks.json
8c3784f20bfd9b57b03a7c6f180b289076b3263bd4a7789bf2897c6c05886246  results/p2/m4b_nograph_120b_20261231_1045/temporal/summary.json
bfc6120a9c3b2de7f9a21367cb3c5298b60c6fec89f426e84440910f823aebe7  results/p2/m4b_nograph_120b_20261231_1045/temporal/summary.md
265019e83c2f445977475ccf0d67e6a83449de78f747580c10cfdb634f1911c8  results/p2/m4b_nograph_120b_20261231_1045/temporal/test_output.txt
d578cdff7c5a054f6e463698f01cd511e1edec4c5cbba25034f2dda33f6dd925  results/p2/m4b_nograph_120b_20261231_1045/temporal/test_120b_output.txt
0f715de0099344400b19fe848a0f165f8e1122da9d870e2410fbf5a133c630a5  results/p2/m4b_nograph_120b_20261231_1045/temporal/verification_stdout.txt
8cf1f086c5cb3be94a0c842dfd818397c8a005e890ee648bc8e0301ad1ee649b  results/p2/m4b_nograph_120b_20261231_1045/temporal/negative_counts_before_after.json
200f479044c3cdd6139ef8791c4b700e3b9b2a7c3ceedd06c87b364d39eb0298  results/p2/m4b_nograph_120b_20261231_1045/temporal/changed_rows.csv
f861785daf94facb12bfd6e4015676691a46872898c114899a3d83cf5e00769a  results/p2/m4b_nograph_120b_20261231_1045/temporal/target_unchanged.csv
01d68dac66c3f65270055c3b0289884b66e79e43c6ec6d01be40d26dfb2287fc  results/p2/m4b_nograph_120b_20261231_1045/temporal/original_vs_rev_checks.json
198d5c053524ae34172b1126720d9f82e05872a4a125eb950bd256c7a04e8bcd  results/p2/m4b_nograph_120b_20261231_1045/temporal/real_data_verification.json
53ad5db6bd24b47c1ca692736a1b7ded61d01517f4b4a61be06848cbde6482c5  results/p2/m4b_nograph_120b_20261231_1045/temporal/revision_verification.json
```

`checksums.txt` covers all files in this workstream's scope (corrected index, all
temporal outputs/scripts/logs/readme/evidence, both test files), excluding only
`checksums.txt` itself. `commands.json` and `checksums.txt` are regenerated by
`finalize_manifest.py` after the hashes above; their hashes are in `checksums.txt`.
Verification from project root:
`shasum -a 256 -c results/p2/m4b_nograph_120b_20261231_1045/temporal/checksums.txt`.

## Limitations / not trained

- **No GRU/G1/GAT model was trained; no temporal performance metric exists.** Counts
  show history availability only, not GRU benefit; the 23-dim handcrafted history
  already exists in the 99-dim flow input.
- Full-grid vs truncated agreement is only for the lightweight last-seen semantics; it
  does **not** establish full GRU output equivalence.
- Time is schedule-supported, minute-start simulated, not packet-verified; no PCAP.
- Two folds share sessions, hosts and services; this is a two-fold development set only.
- fold_a has zero cold-start attack support and zero expired attack support; A-fold
  cold-start attack recall is not estimable. B-fold BruteForce expired support is 89
  SSH-Patator flows only (B FTP-Patator has no rows; A is FTP-Patator only).
- The 60-window expiry is a proposed state rule (E=60), not tuned/validated; M3's
  handcrafted 23-dim history uses a separate 5-minute timeout and was not changed.
- Target windows are the 301 strict-v2 prepared targets; non-target windows are not
  prepared graphs; no graph/feature build was added. Non-target windows now carry no
  graph context; their observations are counted only in
  `non_target_first`/`non_target_recurrent`.
- The original run (`m4b_nograph_20261231_0930`) was read-only; its 261/261 checksums
  and 39/39 temporal checksums still verify. This workstream did not modify docs,
  report/training files, root REV checksums/manifest, or any frozen input.
- The lead finalizes the REV root checksums/report; no model was trained or evaluated
  in this workstream and no model-benefit claim is made.
