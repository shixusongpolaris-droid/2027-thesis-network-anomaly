# P0-4 core comparison — corrected CICIDS2017 five-class activity holdout (test split)

Run: `results/p0_4_xgb/20261229_2345/`  
Protocol (pre-registered before training): `protocol.json` — SHA-256 `1086219af6edf9d8e820a10d6d1e45ed93c6b3b0d0c043c8dcece5451c176a1f`

> **Test status:** exploratory/regression: the corrected activity test set was already observed in prior activity-holdout experiments; test numbers are not an independent held-out estimate. All test numbers below are exploratory/regression, not independent held-out estimates.

## Test support

| Class | Normal | Scan | DoS/DDoS | BruteForce | WebAttack | Total |
|---|---:|---:|---:|---:|---:|---:|
| Support | 136810 | 9024 | 128027 | 5897 | 643 | 280401 |

## Selection protocol (validation only)

- XGBoost: best boosting iteration on validation `macro_f1_fixed5` (maximize; custom metric = canonical `read_metric`; early stopping 20 rounds; max 500 rounds; fixed row order). Test was never passed to `xgb.train`; each seed's test set was scored once after the best-iteration model JSON was saved and reloaded.
- Static GAT: best epoch on validation `macro_f1_fixed5` (existing corrected-activity baseline; not rerun).
- Temporal GAT: best epoch on validation `macro_f1_fixed5` (existing corrected-activity baseline; not rerun).
- No test-based tuning, threshold tuning, class weighting, or epoch/iteration re-selection was used.

## Core test table (mean±std across seeds 42/2027/3407; worst seed in parentheses)

| Model | Features | Test accuracy mean±std (worst) | Macro-F1 fixed5 mean±std (worst) | Macro-F1 present mean±std (worst) | Worst-class recall mean±std (worst) | BF recall | DoS recall | Web recall |
|---|---|---|---|---|---|---|---|---|
| Static GAT | 76 | 0.5206±0.0010 (0.5195 @ 3407) | 0.4759±0.0659 (0.3999 @ 3407) | 0.4759±0.0659 (0.3999 @ 3407) | 0.0000±0.0000 (0.0000 @ 42) | 0.0000±0.0000 | 0.0000±0.0000 | 0.9440±0.0215 |
| Temporal GAT | 99 | 0.8037±0.2449 (0.5223 @ 3407) | 0.6322±0.1123 (0.5382 @ 3407) | 0.6322±0.1123 (0.5382 @ 3407) | 0.0043±0.0074 (0.0000 @ 42) | 0.0086±0.0074 | 0.6173±0.5374 | 0.9896±0.0180 |
| XGBoost | 99 | 0.8215±0.0706 (0.7400 @ 42) | 0.5610±0.1291 (0.4495 @ 42) | 0.5610±0.1291 (0.4495 @ 42) | 0.0027±0.0000 (0.0027 @ 42) | 0.0027±0.0000 | 0.6621±0.1568 | 0.9108±0.0317 |

## Per-class test recall / F1 (mean±std; worst in parentheses)

| Model | Class | Support | Recall mean±std (worst) | F1 mean±std (worst) | Precision mean±std |
|---|---|---|---|---|---|
| Static GAT | Normal | 136810 | 0.9969±0.0022 (0.9944 @ 3407) | 0.7623±0.1590 (0.6704 @ 42) | 0.6371±0.2293 |
| Static GAT | Scan | 9024 | 0.9972±0.0041 (0.9925 @ 42) | 0.7055±0.4974 (0.1313 @ 3407) | 0.6832±0.5309 |
| Static GAT | DoS/DDoS | 128027 | 0.0000±0.0000 (0.0000 @ 42) | 0.0000±0.0000 (0.0000 @ 42) | 0.0000±0.0000 |
| Static GAT | BruteForce | 5897 | 0.0000±0.0000 (0.0000 @ 42) | 0.0000±0.0000 (0.0000 @ 42) | 0.0000±0.0000 |
| Static GAT | WebAttack | 643 | 0.9440±0.0215 (0.9316 @ 42) | 0.9115±0.0132 (0.8967 @ 42) | 0.8817±0.0272 |
| Temporal GAT | Normal | 136810 | 0.9987±0.0015 (0.9970 @ 42) | 0.8707±0.1728 (0.6712 @ 3407) | 0.7978±0.2533 |
| Temporal GAT | Scan | 9024 | 0.9984±0.0028 (0.9951 @ 42) | 0.9924±0.0080 (0.9833 @ 42) | 0.9865±0.0132 |
| Temporal GAT | DoS/DDoS | 128027 | 0.6173±0.5374 (0.0000 @ 3407) | 0.6399±0.5549 (0.0000 @ 3407) | 0.6656±0.5764 |
| Temporal GAT | BruteForce | 5897 | 0.0086±0.0074 (0.0000 @ 42) | 0.0170±0.0147 (0.0000 @ 42) | 0.6667±0.5774 |
| Temporal GAT | WebAttack | 643 | 0.9896±0.0180 (0.9689 @ 42) | 0.6412±0.4893 (0.0837 @ 2027) | 0.5949±0.4942 |
| XGBoost | Normal | 136810 | 0.9975±0.0026 (0.9947 @ 2027) | 0.8997±0.0326 (0.8759 @ 42) | 0.8206±0.0567 |
| XGBoost | Scan | 9024 | 0.9435±0.0010 (0.9429 @ 42) | 0.5370±0.2444 (0.3414 @ 42) | 0.4073±0.2667 |
| XGBoost | DoS/DDoS | 128027 | 0.6621±0.1568 (0.4811 @ 42) | 0.7891±0.1208 (0.6496 @ 42) | 1.0000±0.0000 |
| XGBoost | BruteForce | 5897 | 0.0027±0.0000 (0.0027 @ 42) | 0.0054±0.0000 (0.0054 @ 42) | 1.0000±0.0000 |
| XGBoost | WebAttack | 643 | 0.9108±0.0317 (0.8834 @ 42) | 0.5736±0.3256 (0.3754 @ 42) | 0.4963±0.4363 |

## Per-seed test detail

| Model | Seed | Accuracy | Macro-F1 fixed5 | Macro-F1 present | Worst recall | Normal R | Scan R | DoS R | BF R | Web R | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Static GAT | 42 | 0.5211 | 0.5111 | 0.5111 | 0.0000 | 0.9982 | 0.9925 | 0.0000 | 0.0000 | 0.9316 | epoch 3 |
| Static GAT | 2027 | 0.5214 | 0.5166 | 0.5166 | 0.0000 | 0.9981 | 0.9990 | 0.0000 | 0.0000 | 0.9689 | epoch 5 |
| Static GAT | 3407 | 0.5195 | 0.3999 | 0.3999 | 0.0000 | 0.9944 | 1.0000 | 0.0000 | 0.0000 | 0.9316 | epoch 13 |
| Temporal GAT | 42 | 0.9686 | 0.7566 | 0.7566 | 0.0000 | 0.9970 | 0.9951 | 0.9809 | 0.0000 | 0.9689 | epoch 9 |
| Temporal GAT | 2027 | 0.9202 | 0.6019 | 0.6019 | 0.0129 | 0.9998 | 1.0000 | 0.8710 | 0.0129 | 1.0000 | epoch 18 |
| Temporal GAT | 3407 | 0.5223 | 0.5382 | 0.5382 | 0.0000 | 0.9994 | 1.0000 | 0.0000 | 0.0129 | 1.0000 | epoch 26 |
| XGBoost | 42 | 0.7400 | 0.4495 | 0.4495 | 0.0027 | 1.0000 | 0.9429 | 0.4811 | 0.0027 | 0.8834 | iter 8 |
| XGBoost | 2027 | 0.8608 | 0.5309 | 0.5309 | 0.0027 | 0.9947 | 0.9429 | 0.7510 | 0.0027 | 0.9456 | iter 10 |
| XGBoost | 3407 | 0.8638 | 0.7024 | 0.7024 | 0.0027 | 0.9979 | 0.9446 | 0.7543 | 0.0027 | 0.9036 | iter 10 |

## Caveats

- The test set was already observed in prior activity-holdout experiments; this comparison is exploratory/regression, not an independent held-out estimate.
- BruteForce validation windows are all FTP while test windows are all SSH: test BF recall measures cross-service distribution shift, not in-distribution BF performance.
- XGBoost is a per-flow tabular model using the same 99 feature vectors; it does not use graph edges, unlike the GAT baselines.
- Static/temporal GAT baseline numbers were assembled from existing corrected-activity outputs (`activity_holdout_metrics.json`, `baseline_replay.json`, `E2-baseline/metrics.json`) and were not rerun. Cross-checks are recorded in `core_comparison_provenance.json`.
- Static GAT collapses DoS/DDoS and BruteForce test recall to 0.0; temporal GAT has high seed variance and near-zero BF test recall. See per-seed table.

## Files

- `core_comparison.csv` — one row per model with mean±std/worst/worst-seed and per-class recall/F1/support.
- `core_comparison_per_seed.csv` — per-model × per-seed × per-split canonical metrics and per-class detail.
- `core_comparison_per_class.csv` — per-model × per-seed × per-class precision/recall/F1 with aggregate context.
- `core_comparison_provenance.json` — hashes, sources, and exact baseline cross-check results.
- `metrics.json`, `per_seed_comparison.csv`, `per_class_metrics.csv`, `aggregate_metrics.csv` — XGBoost run outputs.
- `models/xgb_seed{42,2027,3407}.json` — saved best-iteration models (SHA-256 in `run_manifest.json`).
- `logs/early_stopping*.csv`, `logs/training_log.json`, `logs/console.log` — early-stopping and training evidence.
