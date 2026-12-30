# P0-4 — XGBoost on corrected CICIDS2017 five-class activity holdout

Run directory: `results/p0_4_xgb/20261229_2345/`  
Script: `scripts/_p0_4_xgb.py`  
Protocol (written before training): `protocol.json` — SHA-256 `1086219af6edf9d8e820a10d6d1e45ed93c6b3b0d0c043c8dcece5451c176a1f`  
Started: 2026-12-29T23:54:35+08:00  
Finished: 2026-12-29T23:54:41+08:00

## Frozen split and features

- 135 train / 43 val / 106 test windows; 201,720 / 222,617 / 280,401 flows.
- 99 features per flow: 76 standardized `g['flow'].x` + 23 standardized `g['flow'].temporal`, consumed exactly as stored. No scaler/preprocessing refit; row order and labels preserved and verified against `rows.csv.gz` before training.
- Classes (fixed order): Normal, Scan, DoS/DDoS, BruteForce, WebAttack.
- Test supports: Normal 136,810; Scan 9,024; DoS/DDoS 128,027; BruteForce 5,897; WebAttack 643 (280,401 total).

> **Test status:** exploratory/regression: the corrected activity test set was already observed in prior activity-holdout experiments; test numbers are not an independent held-out estimate.

## XGBoost protocol (pre-registered)

- `multi:softprob`, 5 classes, `tree_method=hist`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=1`, `reg_lambda=1.0`, `max_bin=256`, `nthread=8`, `seed` = 42 / 2027 / 3407.
- Validation selection: custom eval metric `macro_f1_fixed5` = canonical `scripts/_activity_repair_lib.read_metric` on validation probabilities, maximize. `disable_default_eval_metric=1`; only `('val', dval)` passed to `xgb.train`. Early stopping 20 rounds, max 500 rounds; earliest strict best retained. Best iteration fixed on validation; saved model contains trees `[0:best_iteration+1]`.
- Precision note: XGBoost logs the custom metric to 5 decimals before its EarlyStopping callback sees it, so iteration selection/ties use the logged 5-decimal validation score; all reported val/test metrics are full-precision `read_metric` from the reloaded model (`best_val_macro_f1_fixed5` is the full-precision recomputation; the logged score is stored as `selection_score_logged_rounded`).
- Test was not passed to `xgb.train`. For each seed, test was scored once after the model JSON was saved and reloaded; reported metrics come from the reloaded artifact.
- No class weights, no threshold tuning, no test-based hyperparameter/iteration selection. No preprocessing refit.

## XGBoost test results (per seed)

| Seed | Best iter | Rounds run | Stop | Val macro-F1 | Test acc | Test macro-F1 fixed5 | Test macro-F1 present | Test worst recall | BF recall | DoS recall | Web recall | Train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 8 | 29 | early_stop | 0.7254 | 0.7400 | 0.4495 | 0.4495 | 0.0027 | 0.0027 | 0.4811 | 0.8834 | 1.7 |
| 2027 | 10 | 31 | early_stop | 0.7380 | 0.8608 | 0.5309 | 0.5309 | 0.0027 | 0.0027 | 0.7510 | 0.9456 | 1.7 |
| 3407 | 10 | 31 | early_stop | 0.7740 | 0.8638 | 0.7024 | 0.7024 | 0.0027 | 0.0027 | 0.7543 | 0.9036 | 1.7 |

## XGBoost aggregate across seeds (mean ± sample std ddof=1; worst = minimum)

| Split | Metric | Mean | Std (ddof=1) | Worst | Worst seed | Mean±std |
|---|---|---|---|---|---|---|
| val | accuracy | 0.5136 | 0.0260 | 0.4954 | 42 | 0.5136±0.0260 |
| val | macro_f1_fixed5 | 0.7458 | 0.0252 | 0.7254 | 42 | 0.7458±0.0252 |
| val | macro_f1_present | 0.7458 | 0.0252 | 0.7254 | 42 | 0.7458±0.0252 |
| val | macro_recall_present | 0.8107 | 0.0075 | 0.8051 | 42 | 0.8107±0.0075 |
| val | worst_class_recall | 0.3487 | 0.0350 | 0.3241 | 42 | 0.3487±0.0350 |
| test | accuracy | 0.8215 | 0.0706 | 0.7400 | 42 | 0.8215±0.0706 |
| test | macro_f1_fixed5 | 0.5610 | 0.1291 | 0.4495 | 42 | 0.5610±0.1291 |
| test | macro_f1_present | 0.5610 | 0.1291 | 0.4495 | 42 | 0.5610±0.1291 |
| test | macro_recall_present | 0.7033 | 0.0359 | 0.6620 | 42 | 0.7033±0.0359 |
| test | worst_class_recall | 0.0027 | 0.0000 | 0.0027 | 42 | 0.0027±0.0000 |
| test | per_class.Normal.precision | 0.8206 | 0.0567 | 0.7792 | 42 | 0.8206±0.0567 |
| test | per_class.Normal.recall | 0.9975 | 0.0026 | 0.9947 | 2027 | 0.9975±0.0026 |
| test | per_class.Normal.f1 | 0.8997 | 0.0326 | 0.8759 | 42 | 0.8997±0.0326 |
| test | per_class.Scan.precision | 0.4073 | 0.2667 | 0.2084 | 42 | 0.4073±0.2667 |
| test | per_class.Scan.recall | 0.9435 | 0.0010 | 0.9429 | 42 | 0.9435±0.0010 |
| test | per_class.Scan.f1 | 0.5370 | 0.2444 | 0.3414 | 42 | 0.5370±0.2444 |
| test | per_class.DoS/DDoS.precision | 1.0000 | 0.0000 | 1.0000 | 42 | 1.0000±0.0000 |
| test | per_class.DoS/DDoS.recall | 0.6621 | 0.1568 | 0.4811 | 42 | 0.6621±0.1568 |
| test | per_class.DoS/DDoS.f1 | 0.7891 | 0.1208 | 0.6496 | 42 | 0.7891±0.1208 |
| test | per_class.BruteForce.precision | 1.0000 | 0.0000 | 1.0000 | 42 | 1.0000±0.0000 |
| test | per_class.BruteForce.recall | 0.0027 | 0.0000 | 0.0027 | 42 | 0.0027±0.0000 |
| test | per_class.BruteForce.f1 | 0.0054 | 0.0000 | 0.0054 | 42 | 0.0054±0.0000 |
| test | per_class.WebAttack.precision | 0.4963 | 0.4363 | 0.2384 | 42 | 0.4963±0.4363 |
| test | per_class.WebAttack.recall | 0.9108 | 0.0317 | 0.8834 | 42 | 0.9108±0.0317 |
| test | per_class.WebAttack.f1 | 0.5736 | 0.3256 | 0.3754 | 42 | 0.5736±0.3256 |

## Core comparison (test; already-observed exploratory)

- Static GAT: accuracy 0.5206±0.0010 (worst 0.5195 @ seed 3407); macro-F1 fixed5 0.4759±0.0659 (worst 0.3999 @ seed 3407); BF recall 0.0000±0.0000; DoS recall 0.0000±0.0000; Web recall 0.9440±0.0215
- Temporal GAT: accuracy 0.8037±0.2449 (worst 0.5223 @ seed 3407); macro-F1 fixed5 0.6322±0.1123 (worst 0.5382 @ seed 3407); BF recall 0.0086±0.0074; DoS recall 0.6173±0.5374; Web recall 0.9896±0.0180
- XGBoost: accuracy 0.8215±0.0706 (worst 0.7400 @ seed 42); macro-F1 fixed5 0.5610±0.1291 (worst 0.4495 @ seed 42); BF recall 0.0027±0.0000; DoS recall 0.6621±0.1568; Web recall 0.9108±0.0317

See `core_comparison.md` and `core_comparison.csv` for the full table (accuracy, macro-F1 fixed5/present, worst-class recall, per-class recall/F1/support, mean±std and worst seed).

## Caveats

- The test set was already observed; all test numbers are exploratory/regression, not independent validation.
- BruteForce validation windows are all FTP; test windows are all SSH. BF test recall is a cross-service shift diagnostic, so low BF recall here does not by itself establish in-distribution BF failure.
- XGBoost is per-flow tabular (no graph edges); static/temporal GAT baselines use the graph and were not rerun.
- Static GAT test recall is 0.0 for DoS/DDoS and BruteForce; temporal GAT has high seed variance and near-zero BF test recall.

## Files

- `protocol.json` — pre-registered config and input hashes.
- `metrics.json` — full per-seed val/test canonical `read_metric` outputs (confusion 5x5, per-class precision/recall/F1/support), aggregate mean/std/worst, selection info, params, model SHA-256.
- `per_seed_comparison.csv`, `per_class_metrics.csv`, `aggregate_metrics.csv` — XGBoost tables (per-seed rows + mean/std_ddof1/worst rows).
- `models/xgb_seed{42,2027,3407}.json` — best-iteration XGBoost JSON models.
- `logs/early_stopping.csv`, `logs/early_stopping_seed*.csv`, `logs/training_log.json`, `logs/console.log` — early-stopping curves and training evidence.
- `confusion/confusion_{val,test}_seed*.csv` — per-seed 5x5 confusion matrices with row supports.
- `core_comparison.csv`, `core_comparison_per_seed.csv`, `core_comparison_per_class.csv`, `core_comparison_provenance.json`, `core_comparison.md` — baseline comparison.
- `run_manifest.json` — hashes/sizes of inputs and outputs, environment, integrity checks, failure list.
