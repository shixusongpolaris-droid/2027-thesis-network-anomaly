# 119 §6 时序准备 — G1_no_graph run (`m4b_nograph_20261231_0930`)

**Status:** full 1,481-window temporal index complete; lightweight last-seen replay
(full grid vs stop-at-last-target) complete; 9/9 synthetic state-semantics tests pass;
**no GRU/model trained; no temporal performance metric exists.** This workstream only
delivers a reproducible index, history/expiry coverage, replay masks and tests.
Coverage means causal history availability only, not GRU benefit. The full-grid vs
truncated replay agreement is for the lightweight last-seen history/expiry masks only
and **does NOT prove full GRU output equivalence**.

Scope (exclusive write scope of this workstream):

- `results/p2/m4b_nograph_20261231_0930/temporal/` (everything here)
- `results/p2/m4b_nograph_20261231_0930/temporal_index.csv` (top-level, 1,481 rows)
- `tests/p2/test_m4b_nograph_temporal.py`

Read-only inputs: `configs/p2/m3_folds.csv`, `results/p2/m3_20261230_1400/prepared/`
(`oof_manifest.csv.gz`, `fold_fold_a_prepared.pkl`), strict-v2 fold-cache graph indexes,
raw `datasets/raw/CICIDS2017/extracted/TrafficLabelling/*.csv`, `results/audit_118/`
(`windows.csv`, `cold.csv`). No frozen input was modified.

## Time assumption (must be quoted with any result)

Schedule-supported, **minute-start simulated, not packet-verified**. There is no
CICIDS2017 PCAP in the repository. Raw `Timestamp` is floored to the minute; raw
hour<6 is shifted +12h; availability = `start_minute + max(0, floor((max(0, Flow
Duration) - 1) / 60,000,000))` minutes. Availability is assigned to the first grid
minute after the flow ends; no within-window sub-minute simulation is claimed.

## Exact commands actually run (project root)

```bash
# 1) full-grid index (writes temporal_index.csv + index_summary.json + index_checks.json)
.venv/bin/python -B results/p2/m4b_nograph_20261231_0930/temporal/build_temporal_index.py \
  > results/p2/m4b_nograph_20261231_0930/temporal/index_stdout.txt 2>&1
echo $? > results/p2/m4b_nograph_20261231_0930/temporal/index_exit_code.txt

# 2) lightweight last-seen replay + cold-start/gap tables
.venv/bin/python -B results/p2/m4b_nograph_20261231_0930/temporal/replay_last_seen.py \
  > results/p2/m4b_nograph_20261231_0930/temporal/replay_stdout.txt 2>&1
echo $? > results/p2/m4b_nograph_20261231_0930/temporal/replay_exit_code.txt

# 3) synthetic state-semantics tests (unittest)
.venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v \
  > results/p2/m4b_nograph_20261231_0930/temporal/test_output.txt 2>&1
echo $? > results/p2/m4b_nograph_20261231_0930/temporal/test_exit_code.txt

# 4) merge checks, parse tests, write summary.json / summary.md / coverage_checks.json
.venv/bin/python -B results/p2/m4b_nograph_20261231_0930/temporal/build_summary.py \
  > results/p2/m4b_nograph_20261231_0930/temporal/summary_stdout.txt 2>&1
echo $? > results/p2/m4b_nograph_20261231_0930/temporal/summary_exit_code.txt

# 5) write commands.json and checksums.txt for this scope
.venv/bin/python -B results/p2/m4b_nograph_20261231_0930/temporal/finalize_manifest.py
```

Exit codes: index 0, replay 0, tests 0, summary 0, finalize 0. Actual stdout/exit code
files are listed below; `commands.json` records the command/exit-code bindings.

## Verified counts (all checks in `coverage_checks.json`: 164/164 pass)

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
| Target preceding non-target observed context | pre_first **12** targets (517 windows), between **7** targets (11 windows), none **282** targets (0 windows); context total **528** |
| Targets with prior observed windows | **301/301** (min 8); 289/301 have prior target windows |
| Target-window observations | **837,374** = supervised OOF **704,192** + context **133,182** |
| Non-target observations / all available | **983,117** / **1,820,491** |
| Raw rows / nonblank Timestamp | 2,109,792 / 1,821,190; avail outside grid 153; cross-segment 546 |

`temporal_index.csv` carries one row per grid window: `session, fold, grid_minute /
window_start, segment_id, seg_index, seg_len, segment_start/end, state_reset_before /
after, reset_kind, is_target, target_order, target_ordinal_in_segment,
target_position, window_role, before_first_target, between_targets,
after_last_target, empty_window, observed, pre_first_target_observed,
between_target_observed, tail_after_last_target_observed, prior_observed_windows,
prior_target_windows, prior_empty_windows, prior_context_observed_windows,
prior_context_region, n_obs, n_source_hosts, n_observed_host_pairs,
n_obs_first_in_segment, n_obs_recurrent_in_segment, n_supervised, n_context,
n_supervised_first_in_segment, n_supervised_recurrent_in_segment,
n_context_first_in_segment, n_context_recurrent_in_segment, n_oof, n_oof_first_in_segment,
n_oof_expired, n_oof_valid, source_hosts, source_host_count, source_hosts_sha256,
prepared_source_host_count, prepared_source_hosts_sha256,
source_host_set_matches_prepared`. `source_hosts` is the sorted `;`-joined raw
`Source IP` list (real source host identity); `source_hosts_sha256` is SHA-256 of the
sorted unique host set joined by newline. The index is machine-readable and covers
all non-target windows too (not only the 301 prepared targets).

## Stable source-host key validation (`host_key_validation.json`)

- Raw `Source IP` vs prepared source `host_keys[src_idx]`: **301/301** target-window
  source-host sets match; **837,374/837,374** per-flow target-window observations match
  (0 mismatches).
- Target-window (window, source host) rows **28,932**; unique source hosts **6,622**;
  no source host maps to multiple local indices within one window.
- Same-segment repeat host-window appearances **16,896**; the per-window local host
  index changed in **16,495 (97.63%)** and stayed the same in only 401. The local index
  is therefore recorded only as a negative control (`host_key_target_appearances.csv`,
  `local_index_instability_examples.csv`) and is **never** used as the memory key.
- Prepared graph source host keys equal raw Source IP; no per-window local index was
  used in the index, replay or tests.

## Lightweight last-seen replay (no GRU/model)

State = only each stable source host's last-seen grid `seg_index`; no learned state, no
G1/GAT, no labels/predictions, no PyTorch. Contract: read-before-write; same-window
write (gap 0) is invisible; reset at every continuous segment start (covers session and
fold changes); empty windows advance the clock by exactly one grid minute and write
nothing; gap = current `seg_index` − last-seen `seg_index` (full grid minutes including
empty windows); `gap > 60` expired, `gap == 60` readable/valid, `gap == 61` expired;
first appearance or expiry reads zero and the next write starts from zero. The
lightweight placeholder state is `last_seen+1` when readable else 0; `write_from_zero`
and `write_prior_state=0` record the "clear old state" rule for a later GRU write.
This is **not** a GRU and says nothing about learned hidden-state benefits.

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

Outputs: `host_window_pairs.csv` (full-grid 111,910 host-window statuses),
`target_host_replay.csv` (28,932 target window × source host rows, both paths),
`target_window_replay.csv` (301 target-window aggregates, both paths),
`replay_window_log.csv` (per-grid-window clock/write log, both paths).

## Cold-start / expiry (gap > 60), OOF flows (`cold_start_by_fold_class.csv`)

Total OOF **704,192**: first appearance **16,630 (2.36%)**, history-expired **1,510
(0.21%)**, still-usable history **686,052 (97.42%)**. No-usable state = 16,630 + 1,510
= **18,140 (2.58%)**. First-appearance rate and no-usable-state rate are reported
separately (they are not the same quantity). Target-host pair level: 28,932 pairs,
first_seen 8,281, expired 771, valid 19,880, write_from_zero 9,052.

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
- B-fold first_seen: Normal 6,204, Scan 70, DoS/DDoS 1,990; BruteForce/WebAttack 0
  (attack cold-start support 2,060 = Scan + DoS/DDoS).
- **B-fold BruteForce expired = 89; all 89 are SSH-Patator** (B-fold BruteForce = 5,897
  SSH-Patator flows; first_seen 0, valid 5,808). B-fold FTP-Patator has 0 flows. A-fold
  BruteForce is entirely FTP-Patator (7,936; expired 0, first_seen 0). Therefore no
  cold-start attack recall can be inferred from fold_a, and B-fold BruteForce expired
  support is SSH-Patator only. See `bruteforce_by_fold_activity.csv` and
  `cold_start_by_fold_class_activity.csv`.

### Gap buckets and exact 60/61 boundary

`gap > 60` expires; `gap == 60` is readable/valid; `gap == 61` is expired. Observed
OOF: **gap == 60: 26 flows, all valid** (expired 0); **gap == 61: 30 flows, all
expired** (valid 0). Target-host pairs: gap 60 **19**, all valid; gap 61 **23**, all
expired. All gap-60/61 flows are Normal. Buckets by fold/class are in
`gap_buckets_by_fold_class.csv` (1 / 2–5 / 6–15 / 16–60 / 61+; first_seen separate),
`gap_buckets_long.csv`, and `gap_boundary_60_61.csv`; bucket sums reconcile to
704,192 and to expired 1,510 / valid 686,052.

## Tests (`test_output.txt`, `test_exit_code.txt`, `test_summary.json`)

`.venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v`:
**Ran 9 tests in 0.017s — OK, exit 0**. Tests are synthetic and prove state semantics
only, not model benefit: gap 60 vs 61; read-before-write and same-window update not
visible; reset at session/fold/segment boundaries; empty window advances clock without
fake observations; future perturbations do not change current outputs; local-index
changes do not cross hosts; offline sequential replay equals per-window execution;
expired read returns zero and next write starts from zero; write-from-zero flags for
first/valid/expired appearances.

## Files

| File | Purpose |
|---|---|
| `../../temporal_index.csv` (top-level `results/p2/m4b_nograph_20261231_0930/temporal_index.csv`) | Full 1,481-row index (57 columns) |
| `build_temporal_index.py` | Index builder: raw availability, segments, target/context roles, host-key validation, audit comparison |
| `replay_last_seen.py` | `LastSeenMemory` + full/truncated replay + cold-start/gap tables |
| `build_summary.py` | Merges checks, parses test log, writes summary.json/md and test_summary.json |
| `finalize_manifest.py` | Writes `commands.json` and `checksums.txt` for this scope |
| `index_summary.json`, `index_checks.json` | Index definitions/counts/hashes; 67 expected/actual checks |
| `segment_summary.csv` | 12-segment summary (matches `audit_118/windows.csv`) |
| `host_key_validation.json`, `host_key_target_appearances.csv`, `local_index_instability_examples.csv` | Stable host-key validation and local-index negative control |
| `replay_summary.json`, `replay_checks.json` | Replay definitions/results; 97 expected/actual checks |
| `host_window_pairs.csv` | Full-grid host-window history/expiry/write statuses (111,910 rows) |
| `target_host_replay.csv` | Every target window × source host, full and truncated paths, agreement (28,932 rows) |
| `target_window_replay.csv` | Per-target-window host/flow aggregates, both paths (301 rows) |
| `replay_window_log.csv` | Per-window clock/write log, both paths (1,481 rows) |
| `cold_start_by_fold_class.csv`, `cold_start_by_fold_class_activity.csv`, `cold_start_by_activity.csv`, `bruteforce_by_fold_activity.csv` | Cold-start / expiry tables by fold, class, activity |
| `gap_buckets_by_fold_class.csv`, `gap_buckets_long.csv`, `gap_boundary_60_61.csv` | Gap buckets and exact 60/61 boundary |
| `coverage_checks.json` | Combined list of 164 checks with group/expected/actual/pass/note |
| `summary.json`, `summary.md` | Consolidated machine-readable and human-readable summary |
| `index_stdout.txt`, `index_exit_code.txt`, `replay_stdout.txt`, `replay_exit_code.txt`, `summary_stdout.txt`, `summary_exit_code.txt`, `test_output.txt`, `test_exit_code.txt` | Actual run logs and exit codes |
| `commands.json`, `checksums.txt` | Command/exit bindings; SHA-256 manifest for this scope |
| `tests/p2/test_m4b_nograph_temporal.py` | Synthetic state-semantics tests |

## Key hashes (full manifest in `checksums.txt`; computed before finalize)

```
5eec87e8e878efacb37f89dc0d1f805f6119db7ac4a115f56dc1d244e5704c4f  results/p2/m4b_nograph_20261231_0930/temporal_index.csv
f8f833412eb78d800a0d8adb8f78e0b9f8e79231478d262ddf84f41aced1d399  results/p2/m4b_nograph_20261231_0930/temporal/build_temporal_index.py
4c1cff8f20fa20bbebe16ae76281ef5d788d0e0af54d32729a7be44f65fc25ff  results/p2/m4b_nograph_20261231_0930/temporal/replay_last_seen.py
27270d7cdc9a6096cd94bd5e625c635153da1fddbabdee5e7bb037f282d5846d  results/p2/m4b_nograph_20261231_0930/temporal/build_summary.py
39314e1a8979ec9c3a7eef0d28ed9cbcb5ac4b7c025cbb5f37bc591beeb092da  results/p2/m4b_nograph_20261231_0930/temporal/finalize_manifest.py
06a0fdc2d64c1f5a8bb695d21be0b70905cea52d49fdaba52c96cc46f2005193  tests/p2/test_m4b_nograph_temporal.py
b3f9012b566bcbe3f8b75a946faed7bbed2ba0d4a7502db30d8792d85829c7dd  results/p2/m4b_nograph_20261231_0930/temporal/coverage_checks.json
7ab7e5ff2d884b06381934f4a1dd7563ee2a968af7869d28fccea9a51f4b68cd  results/p2/m4b_nograph_20261231_0930/temporal/test_output.txt
```

`checksums.txt` covers all files in this workstream's scope (index, all temporal
outputs/scripts/logs/readme/tests), excluding only `checksums.txt` itself. Verification
from project root: `shasum -a 256 -c results/p2/m4b_nograph_20261231_0930/temporal/checksums.txt`.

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
  prepared graphs; no graph/feature build was added. The full-grid audit is retained.
- The lead finalizes full-run checksums/report; this workstream did not modify docs,
  arch/configs/scripts outside its scope, or any frozen input.
