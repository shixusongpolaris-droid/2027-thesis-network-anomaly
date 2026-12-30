# M4-B §6.2 temporal deliverables (`results/p2/m4b_20261230_1930/temporal/`)

**Status (2026-12-30):** coverage analysis complete; synthetic state-semantics tests pass
10/10; prototype design is **proposed and not trained**. No G1+GRU model was trained, no
temporal performance result exists, and `docs/118` was not written by this workstream.
The top-level design/feasibility document is
[`../temporal_plan.md`](../temporal_plan.md) (also at run-dir top level).

## Files

| File | Purpose |
|---|---|
| [`temporal_coverage.py`](temporal_coverage.py) | Reproducible label-free coverage reconstruction from the five raw CSVs + frozen fold table + strict-v2 target/OOF manifests. Read-only on all frozen inputs. Writes `../temporal_coverage.csv` plus the JSON/CSV files below. |
| [`host_memory.py`](host_memory.py) | Minimal **synthetic** numpy read/write/reset/expiry state module (32-d per-source-host GRU-like cell) and chronological replay helper. No training, no G1/GAT, no production integration. |
| [`../temporal_coverage.csv`](../temporal_coverage.csv) | Machine-readable coverage, 29 rows: 12 continuous segments, 2 folds, 5 sessions, 9 fold×session, 1 total. 66 columns. |
| [`coverage_summary.json`](coverage_summary.json) | Definitions, totals, per-fold summaries, OOF cold split, host-key validation, input SHA-256, limitations. |
| [`coverage_checks.json`](coverage_checks.json) | 48 expected-vs-actual checks; all pass. |
| [`oof_cold_start_by_class.csv`](oof_cold_start_by_class.csv) | OOF cold-start vs history-present counts/fractions by fold, class, and overall. |
| [`target_window_history.csv`](target_window_history.csv) | Per-target-window causal history: prior observed/non-target windows, prior flows, source-host history, OOF cold counts, gaps. |
| [`segment_context_windows.csv`](segment_context_windows.csv) | Unsupervised context window/flow counts by position relative to targets per segment. |
| [`coverage_stdout.txt`](coverage_stdout.txt), [`coverage_exit_code.txt`](coverage_exit_code.txt) | Actual coverage run output and exit code (`EXIT=0`). |
| [`test_output.txt`](test_output.txt), [`test_exit_code.txt`](test_exit_code.txt) | Actual unittest output and exit code (`EXIT=0`, 10 tests). |
| [`test_summary.json`](test_summary.json), [`commands.json`](commands.json) | Machine-readable command/exit/test/check summary. |

## Commands actually run

```bash
# from project root
.venv/bin/python -B results/p2/m4b_20261230_1930/temporal/temporal_coverage.py
# -> coverage_stdout.txt: checks_pass=48/48, elapsed_s~10.5, exit 0

.venv/bin/python -B tests/p2/test_m4b_temporal.py -v
# -> test_output.txt: Ran 10 tests in ~0.032s, OK, exit 0
```

## Core definitions (see `coverage_summary.json` for the full text)

- **Grid:** 1,481 frozen one-minute windows, 5 sessions, 2 folds.
- **Continuous segment:** maximal run of consecutive grid minutes with the same session and
  the same fold. There are 12 (6 per fold); state resets at every boundary, including fold
  changes inside one session.
- **Available observation:** label-free raw row with nonblank Timestamp whose start and
  `avail_window` lie in the same continuous segment: **1,820,491**. It includes 11
  out-of-scope (Heartbleed) and 25 noncanonical duplicate rows; the canonical five-class
  subset is **1,820,455** (matching docs/115).
- **Target window:** one of 301 strict-v2 `(session, avail_window)` windows in prepared
  graphs / OOF manifest. Target-window nodes = **837,374** = 704,192 supervised OOF flows
  + 133,182 context nodes; this equals all raw available target-window observations.
- **Source host key:** raw `Source IP` (real identity). Verified equal to prepared source
  `host_keys` on 301/301 target windows. **Never** use per-window local node index: raw
  target-window host sets match, while the local host index changed in 16,495 of 16,896
  same-segment repeat host-window appearances (97.63%).
- **Recurrence/cold:** a `(window, source host)` pair is recurrent if the same source host
  appeared in an earlier observed window of the same segment (strictly before, no future,
  no cross-segment); otherwise cold. An OOF flow is cold if its source host is cold in
  that window (a reset also implies cold).
- **Gap:** current `seg_index` minus last `seg_index` of the same source host within the
  segment, counted in full grid minutes including empty windows.
- **Unsupervised context windows:** non-target grid windows with ≥1 available observation
  (1,179). Of these, 517 are before the first target in their segment and 11 are between
  targets (528 causally usable for targets); 651 are after the last target. Non-target
  total is 1,180 = 1,179 observed + 1 empty.
- **Empty window:** grid minute with zero available same-segment observations (1 total:
  Tue 2017-07-04 08:53, first minute of segment 8).
- **Time assumption:** schedule-supported, minute-start simulated, not packet-verified;
  there is no CICIDS2017 PCAP in the repository. Clock rule raw hour<6 → +12h. Availability
  = `start_minute + max(0, floor((max(0, Flow Duration) - 1) / 60,000,000))` minutes.

## Validation highlights

- 48/48 checks pass; includes 1,481 grid minutes, 12 segments, 301 target windows
  (fold_a 159 / fold_b 142), 704,192 OOF, 837,374 target-window nodes = prepared nodes,
  1,820,491 available = 1,820,455 canonical + 11 out-of-scope + 25 duplicates, 1 empty
  window, 16,630 OOF cold-start flows, 301/301 target windows with prior observed history,
  and host-key equality 301/301.
- Ready-to-replay denominators: 1,179 observed non-target windows contain 983,117
  observations; across the 301 targets, 21,869 of 28,377 prior observed window-instances
  (77.1%) and 17,259,371 of 32,103,604 prior flow-instances (53.8%) are from non-target
  windows. The prepared cache (301 target graphs only) therefore **cannot** replay the
  natural timeline; the 1,179 non-target windows must be built upstream.

## What is NOT here

- No GRU/G1 training, no learned memory state, no validation/test metrics for any memory
  condition, no per-flow temporal predictions.
- No full-grid graph/feature build for the 1,179 non-target windows (only the feasibility
  counts and upstream data requirements are delivered).
- No `docs/118`; no M3/M4-A/frozen file or run-dir edits; no arch/structure files touched.
- Synthetic tests prove **state semantics only**, not model benefit.

See [`../temporal_plan.md`](../temporal_plan.md) for the proposed tensor equations, reset
policy, state expiry, truncated BPTT/optimizer cadence, comparison matrix, and exact
cold-start vs history-present denominators.
