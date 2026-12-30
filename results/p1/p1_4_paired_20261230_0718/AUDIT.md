# P1-4 paired run — audit guide

Run directory: `results/p1/p1_4_paired_20261230_0718`

## One-command read-only check

```bash
.venv/bin/python -B scripts/_p1_4_paired.py --check --run-dir results/p1/p1_4_paired_20261230_0718
```

The check reads only the run directory and project inputs; it writes nothing. It verifies manifest hashes, protocol/rules/event-truth/input hashes, model and scaler hashes, re-derives event truth from the reference CSV, recomputes every derived table from `raw/test_flow_predictions.csv` + `raw/val_flow_predictions.csv` + `event_truth.csv` + `matching_rules.json`, and compares them to the stored CSV/JSON/MD files. Resource tables are recomputed from `training_manifest.json` and `test_manifest.json`.

Recompute to a new independent directory (refuses overwrite):

```bash
.venv/bin/python -B scripts/_p1_4_paired.py --recompute --run-dir results/p1/p1_4_paired_20261230_0718 --out results/p1/p1_4_paired_20261230_0718_recompute
```

Read-only self-tests (source verification + history/matching boundary tests, no writes):

```bash
.venv/bin/python -B scripts/_p1_4_paired.py --self-test
```

## Raw intermediates (atomic truth for recomputation)

- `raw/test_flow_predictions.csv`: one row per (config, flow) for victim8 test, natural and phase7. Columns: variant, width, history_steps, split, alignment, offset, capture, host, window_start, window_end, age, flow_idx, timestamp, y, per-seed softmax probabilities (`seed42_p0..p3`, `seed2027_p0..p3`, `seed3407_p0..p3`), per-seed argmax (`seed*_pred`), ensemble probabilities (`ens_p0..p3`), ensemble argmax (`ens_pred`).
- `raw/val_flow_predictions.csv`: same schema for victim7 validation (natural only).
- `raw/models/*.pt`: trained model state_dicts with config/seed metadata (15 files); hashes in `training_manifest.json`.
- `raw/scalers/*.json`: per-config training-normal scaler statistics fit on victim4-6 only; hashes in `training_manifest.json`.
- `event_truth.csv` + `event_truth_manifest.json`: event truth from `new_machine8_attack_predictions.csv` labelled minutes, merge rule and reference hash.
- `matching_rules.json`: pre-registered alert definition, one-to-one matching objective, grace=0, latency definitions, false-alarm/episode definitions, history-rule mapping, decision rule.
- `protocol.json`: pre-registered protocol written before any training (hashes, splits, configs, rules, event truth, caveats).
- `source_verification.json`: extraction-script evidence, slot timestamps, cross-width packet conservation for all 15s/60s cache pairs.
- `boundary_tests.json`: synthetic matching boundary tests (one alert cannot match two events, grace/overlap, multi-class alerts, determinism) + history-window boundary tests (15 vs 60 steps on victim8 normal_ext and attack).

## Derived tables (all recomputed by --check)

- `window_comparison.csv`: per config/rule/alignment/seed/window (victim8 attack + normal_ext) truth/pred counts, alarm flags, overlap/matched event IDs, flow accuracy.
- `event_hits.csv`: per width/config/rule/alignment/seed/event hit, matched window, overlap, latency (`latency_s` = window_end − event_start; `legacy_latency_s` = window_end − earliest true-class flow timestamp), flow recall, hit/relevant windows.
- `paired_events.csv`: per history rule/alignment/variant/seed/event pairing status (`common_hit`, `short_only`, `long_only`, `both_miss`), both widths' hits/latencies, paired latency difference only for common hits.
- `paired_summary.csv`, `paired_aggregate.csv`: per-seed and 3-seed mean/sample-std/worst/ensemble pairing counts and latency differences.
- `per_seed.csv`: per width/history/alignment/seed (42/2027/3407/ensemble) flow metrics, event full recall, false-alarm windows/episodes/rates, validation metrics, counts.
- `aggregate.csv`: mean, sample std, worst seed, worst seed ID, ensemble, seed values per metric and config.
- `false_alarms.csv`, `false_alarm_episodes.csv`: victim8 normal_ext false-alarm windows (primary) and attack-capture all-normal windows (secondary), plus contiguous-window episodes on normal_ext.
- `comparison_summary.csv`, `summary.json`, `decision.md`: pre-registered key comparison, fixed decision label, resource summary, caveats.
- `resource_cost.csv`: per config/seed training seconds, optimizer steps, param count, train/val/test windows/flows, inference timings.
- `training_manifest.json`, `test_manifest.json`, `manifest.json`: training runs, test-evaluated-once manifest, final command/exit code/hashes/failures.

## Definitions used by recomputation

- Window aggregation: group raw test flows by (capture, window_start, window_end); counts per class are sums of y and argmax(pred). Ensemble = argmax of float32 mean of the three per-seed probability vectors.
- Alert: window is a class-c alert iff true_c >= 1 and pred_c >= 1. One window may emit at most one alert per class.
- Event matching: same class and overlap(window,event) > 0; exact one-to-one matching maximizing hits, preferring earlier events, then minimizing sum(window_end − event_start), then lexicographic alert index. Grace = 0.
- Latency: event_latency_s = matched alert window_end − event start; legacy_latency_s = matched alert window_end − earliest true-class flow timestamp. Paired differencing only for common hits; short minus long.
- False-alarm episode: contiguous true-normal alarm windows on normal_ext where next.window_start == previous.window_end; exposure hours = sum(widths of non-empty normal_ext windows)/3600.
- History rules: fixed_seconds_900 -> (15s: 60 steps, 60s: 15 steps); fixed_steps_60 -> (15s: 60, 60s: 60). 15s is identical under both rules; static reference is history-independent and reused.
- Seeds: 42/2027/3407 all retained; mean/sample std(ddof=1)/worst seed; ensemble reported separately and excluded from seed stats. No test-set tuning; fixed final epoch.

## Scope limits

- Offline non-empty cache replay; no raw PCAP re-extraction; no browser/page-visible or end-to-end latency; no receipts.
- victim8 test capture was observed in docs/89; results are exploratory/regression, not independent generalization.
- Only 3 event truth events and 3 seeds; descriptive only, no significance claim.
- 15s gets 480 optimizer updates vs 60s 135 under fixed-epoch CFG (more graphs per epoch); reported as resource cost.
- Internal temporal feature spans remain width-dependent (prev15/prev60/streak/last_gap); see `boundary_tests.json` and protocol caveats.
