# P1-4 paired 15s vs 60s — summary and decision

- run_id: `20261230_0718`
- scope: Offline cache replay; paired 15s vs 60s under two history rules; no browser/end-to-end latency.
- this file is generated deterministically from raw predictions + matching rules; see AUDIT.md for commands

## Event truth (victim8 attack reference labelled minutes)

| event_id | class | start | end | duration_s | ref flows |
|---|---|---|---|---:|---:|
| EVT01_scan_20261228T153300 | Scan | 2026-12-28T15:33:00 | 2026-12-28T15:34:00 | 60 | 1024 |
| EVT02_brute_20261228T153400 | BruteForce | 2026-12-28T15:34:00 | 2026-12-28T15:35:00 | 60 | 17 |
| EVT03_dos_20261228T153500 | DoS/DDoS | 2026-12-28T15:35:00 | 2026-12-28T15:36:00 | 60 | 2999 |

Merge rule: consecutive labelled minutes with same y merge; adjacent different-class minutes and gaps stay separate; grace=0. Each (window,class) alert matches at most one event; one event matches at most one alert.

## Pre-registered temporal comparison (mean over seeds 42/2027/3407; sample std; worst seed)

| history_rule | alignment | short 15s recall (mean±std, worst) | long 60s recall (mean±std, worst) | short flow macro-F1 (mean±std) | long flow macro-F1 (mean±std) | FA windows short/long (mean) | FA episodes/h short/long (mean) | paired common/short-only/long-only/both-miss (mean) | paired latency diff s mean (short−long) |
|---|---|---|---|---|---|---|---|---|---|
| fixed_seconds_900 | natural | 1.000±0.000 (1.000) | 1.000±0.000 (1.000) | 1.0000±0.0000 | 0.9988±0.0010 | 0.00/0.00 | 0.00/0.00 | 3.00/0.00/0.00/0.00 | -45.0 |
| fixed_seconds_900 | phase7 | 1.000±0.000 (1.000) | 0.667±0.000 (0.667) | 0.9702±0.0077 | 0.7468±0.0011 | 0.33/0.00 | 0.67/0.00 | 2.00/1.00/0.00/0.00 | 0.0 |
| fixed_steps_60 | natural | 1.000±0.000 (1.000) | 1.000±0.000 (1.000) | 1.0000±0.0000 | 0.9988±0.0010 | 0.00/0.00 | 0.00/0.00 | 3.00/0.00/0.00/0.00 | -45.0 |
| fixed_steps_60 | phase7 | 1.000±0.000 (1.000) | 0.667±0.000 (0.667) | 0.9702±0.0077 | 0.7468±0.0011 | 0.33/0.00 | 0.67/0.00 | 2.00/1.00/0.00/0.00 | 0.0 |

Event recall is event-level full recall (matched events / 3). Flow macro-F1 is over combined victim8 attack+normal_ext flows. FA = false-alarm windows/episodes on victim8_normal_ext (primary); episodes/h uses non-empty normal_ext exposure hours. Paired latency difference is defined ONLY for common hits and is offline `matched_window_end - event_start`, short minus long (negative = 15s earlier window end).

Per-event paired details are in `paired_events.csv` (common_hit / short_only / long_only / both_miss; latency columns only meaningful for the stated cases); per-seed metrics in `per_seed.csv`; aggregates in `aggregate.csv` and `paired_aggregate.csv`; per-window predictions in `window_comparison.csv`; per-width event hits in `event_hits.csv`.

### Static (history-independent) reference

| history_rule | alignment | short flow macro-F1 (mean) | long flow macro-F1 (mean) | short recall (mean) | long recall (mean) | FA windows short/long (mean) |
|---|---|---:|---:|---:|---:|---|
| fixed_seconds_900 | natural | 0.9982 | 1.0000 | 1.000 | 1.000 | 0.33/0.00 |
| fixed_seconds_900 | phase7 | 0.9241 | 0.7481 | 1.000 | 0.667 | 1.00/0.00 |
| fixed_steps_60 | natural | 0.9982 | 1.0000 | 1.000 | 1.000 | 0.33/0.00 |
| fixed_steps_60 | phase7 | 0.9241 | 0.7481 | 1.000 | 0.667 | 1.00/0.00 |

Static rows are a reference only; the static model is history-independent and is reused under both history rules.

## Decision (pre-registered descriptive rule)

**Overall label: `mixed_or_no_clear_advantage`**

| history_rule | alignment | label | short recall mean | long recall mean | FA eps/h short | FA eps/h long | common hits mean | latency diff mean s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| fixed_seconds_900 | natural | `15s_advantage` | 1.000 | 1.000 | 0.00 | 0.00 | 3.00 | -45.0 |
| fixed_seconds_900 | phase7 | `mixed_or_no_clear_advantage` | 1.000 | 0.667 | 0.67 | 0.00 | 2.00 | 0.0 |
| fixed_steps_60 | natural | `15s_advantage` | 1.000 | 1.000 | 0.00 | 0.00 | 3.00 | -45.0 |
| fixed_steps_60 | phase7 | `mixed_or_no_clear_advantage` | 1.000 | 0.667 | 0.67 | 0.00 | 2.00 | 0.0 |

Labels are descriptive summaries of 3 seeds and 3 single-capture events, not significance tests.

Decision rule: 15s_advantage requires (per stratum) short event recall >= long, short FA episodes/hour, FA windows and normal_ext flow FA rate <= long, mean paired latency difference <= 0, at least one common hit, and at least one strict improvement; 60s_advantage is symmetric; otherwise mixed. Overall requires the same label in all temporal strata. This is descriptive, not a significance test.

## Resource cost

- Total training time (15 model-seed runs): **30.8 s** (0.51 min), CPU torch threads fixed.
- Total optimizer steps across runs: **4095**
- Total model-forward inference time (val+test natural+phase7, all seeds): **6.651 s** (offline; not browser latency)

| config | width | history_steps | train win/flows | test nat win/flows | test ph7 win/flows | batches/epoch | optimizer steps | train s mean | test nat ms/flow |
|---|---:|---:|---|---|---|---:|---:|---:|---:|
| temporal_w15_h60 | 15 | 60 | 190/12732 | 143/6073 | 144/6086 | 32 | 480 | 3.1 | 0.0530 |
| temporal_w60_h15 | 60 | 15 | 51/12374 | 36/5886 | 37/5894 | 9 | 135 | 1.4 | 0.0149 |
| temporal_w60_h60 | 60 | 60 | 51/12374 | 36/5886 | 37/5894 | 9 | 135 | 1.4 | 0.0148 |
| static_w15 | 15 | 0 | 190/12732 | 143/6073 | 144/6086 | 32 | 480 | 3.0 | 0.0517 |
| static_w60 | 60 | 0 | 51/12374 | 36/5886 | 37/5894 | 9 | 135 | 1.3 | 0.0145 |

15s trains on 190 graphs (32 batches/epoch, 480 updates) vs 60s on 51 graphs (9 batches/epoch, 135 updates) under the fixed-epoch CFG budget; this update-step difference is a resource/optimization confound inherent to the original protocol.

## Caveats / scope limits

1. victim8 test capture was already observed in docs/89; test metrics are exploratory/regression, not independent generalization.
2. Only 3 event truth events (one per class), 3 seeds; no statistical significance and event-level results are single-capture.
3. 15s receives ceil(190/6)*15=480 optimizer updates vs 60s ceil(51/6)*15=135 under fixed-epoch CFG; updates are reported as resource cost.
4. Internal temporal feature spans remain width-dependent: 15s prev15/prev60 = 225s/900s; 60s h15 effective prev15/prev60 = 900s/900s; 60s h60 = 900s/3600s; streak/last_gap use step units.
5. P1-4 training captures are all shorter than 15 steps at 60s (max 11 windows) and shorter than 60 steps at 15s (max 40 windows), so h15, h60 and full-history training features are identical; the 60s h15 vs h60 model pair is expected to have identical weights. The 60s history-rule difference is exercised only at inference on victim8 normal_ext windows after age 15; victim8 attack (<15 windows) features are identical under both 60s rules, so event-level 60s results are expected identical across the two history rules.
6. Phase7 is a fixed +7s boundary shift on victim8 test only; windows may overlap two events and one window may emit class-specific alerts for multiple classes; matching is one-to-one per (window,class) alert.
7. Offline non-empty windows only; empty slots absent; no raw PCAP re-extraction; no browser/page-visible or end-to-end latency; no receipts.
8. Static reference is history-independent and reused under both history rules; not part of the core temporal pairing.

## Audit

- raw per-flow predictions: `results/p1/p1_4_paired_20261230_0718/raw/test_flow_predictions.csv` and `results/p1/p1_4_paired_20261230_0718/raw/val_flow_predictions.csv`
- read-only recomputation: `.venv/bin/python -B scripts/_p1_4_paired.py --check --run-dir results/p1/p1_4_paired_20261230_0718`
- all derived tables are regenerated from raw predictions + event_truth.csv + matching_rules.json; see AUDIT.md.
