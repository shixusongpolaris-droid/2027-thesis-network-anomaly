# P1-3 multi-class event alerting — run `20261230_0652`

Offline evaluation on existing authorised 15s VM caches with frozen `shadow15_v1.pt` (3-seed ensemble). No new attacks, no weight/live/web/state changes.

## Pre-registered rules
- Alert classes: Scan, DoS/DDoS, BruteForce; Normal is non-alert.
- Per-flow ensemble mean probabilities; per class: score S_c = sum_i p_{i,c}, support U_c = #{i: p_{i,c} >= 0.5}.
- Trigger: S_c >= theta_c AND U_c >= m_c, independent per class (one window may emit multiple classes).
- Same-class dedup; cross-window merge when same-class triggers are <= 30s apart (bridges one missed 15s slot); 2 consecutive non-trigger slots recover/close the event.
- Truth: contiguous runs of same-class reference-labeled minutes (one-minute events). No independent per-flow labels.
- Matching: same class+entity; overlap > 0 or gap <= 15s; one-to-one max-cardinality/max-overlap matching; unmatched eligible alerts are duplicates (counted as FP and reported separately).

## Frozen thresholds (selected on victim7 only)
| Class | theta | min_support | blocked | mode |
|---|---:|---:|---|---|
| Scan | 256.0 | 10 | False | validation_margin |
| DoS/DDoS | 256.0 | 10 | False | validation_margin |
| BruteForce | 2.0 | 4 | False | validation_margin |

Frozen at: 2026-12-30T07:17:29+08:00 (before test inference: True)

## Test event-level results (natural / phase7 offset)
### test_natural
| Class | New TP/FP/FN | New P/R | New FA/h | New dup | Legacy RAW TP/FP/FN | Legacy P/R | Legacy FA/h | Legacy dup |
|---|---|---|---:|---:|---|---|---:|---:|
| Scan | 1/0/0 | 1.000/1.000 | 0.000 | 0 | 1/0/0 | 1.000/1.000 | 0.000 | 0 |
| DoS/DDoS | 1/0/0 | 1.000/1.000 | 0.000 | 0 | 1/1/0 | 0.500/1.000 | 1.678 | 1 |
| BruteForce | 1/0/0 | 1.000/1.000 | 0.000 | 0 | 1/2/0 | 0.333/1.000 | 3.357 | 2 |

### test_phase7
| Class | New TP/FP/FN | New P/R | New FA/h | New dup | Legacy RAW TP/FP/FN | Legacy P/R | Legacy FA/h | Legacy dup |
|---|---|---|---:|---:|---|---|---:|---:|
| Scan | 1/0/0 | 1.000/1.000 | 0.000 | 0 | 1/1/0 | 0.500/1.000 | 1.667 | 1 |
| DoS/DDoS | 1/0/0 | 1.000/1.000 | 0.000 | 0 | 1/1/0 | 0.500/1.000 | 1.667 | 1 |
| BruteForce | 1/0/0 | 1.000/1.000 | 0.000 | 0 | 1/2/0 | 0.333/1.000 | 3.333 | 2 |

## Latency (truth start -> first correct alert window close) and page-visible
- test_natural: new latency P50/P95 = 15.000 / 15.000 s; page-visible = NA (receipts received 0, missing 3).
- test_phase7: new latency P50/P95 = 7.000 / 7.000 s; page-visible = NA (receipts received 0, missing 3).

## Recompute (read-only)
```bash
cd '/Users/polaris/项目/2027-thesis-network-anomaly'
.venv/bin/python -B scripts/_p1_3_events.py --phase check --run-dir 'results/p1/p1_3_events_20261230_0652'
```
`--phase check` recomputes truth from reference CSVs, window scores from per-flow probabilities, triggers from frozen thresholds, alert events, one-to-one matching and metrics, compares against saved outputs, and writes only `recompute_check.json`.

## Key files
- `protocol.json`: pre-registered protocol/rules/inputs
- `thresholds.json`: frozen thresholds+selection
- `ground_truth_manifest.csv`: truth events (IDs/start/end/class)
- `event_matches.csv`: new-default one-to-one matches
- `event_metrics.json`: per-class event metrics, legacy comparison, cases, caveats
- `boundary_tests.json`: synthetic logic tests
- `flows_*.csv`: per-flow ensemble probabilities + weak labels
- `window_scores_*.csv`: per-window per-class score/support/trigger inputs
- `alerts_*.csv`: alert events
- `coverage.csv`: observation coverage/hours
- `manifest.json`: commands/hashes/failures

