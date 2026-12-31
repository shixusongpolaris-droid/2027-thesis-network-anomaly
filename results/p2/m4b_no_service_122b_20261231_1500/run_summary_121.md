# Task 121 run summary — G1_no_service (6 new runs + 2 reused arms)

- Run dir: `results/p2/m4b_no_service_20261231_1250/`
- Protocol: `configs/p2/m4b_no_service_protocol.yaml` (sha256 `278537e65ddd954a75c2eb2555f0bc3630f23a3465cf5f2182a4420857c46813`)
- New runs: **6/6 complete** (seeds 42, 2027, 3407 × fold_a, fold_b). Training failures: **0**.
- Reused arms: G1 replay 6 frozen M4-B checkpoints on the full G1 view (2,112,576 rows, flips 0, max abs prob diff 0.0, mean Macro-F1 0.820873); G1_no_graph 120B OOF predictions byte-identical, no retrain.
- Pilot: seed 42 A/B trained first; technical gate auto-passed (pilot verification exit 0, all_passed true); remaining 4 ran automatically with per-task fast guard (no score gate).
- Timings: training tasks sum 204.8s wall (train 166.2s); whole training invocation 267.4s; preflight 49.2s; finalization 68.9s. Per-task best epoch: 42/A 3 (9 ep), 42/B 13 (19), 2027/A 12 (18), 2027/B 12 (18), 3407/A 8 (14), 3407/B 11 (17).

## Headline (per-seed OOF pooled, mean over 3 seeds; sample std in tables)

| arm | Macro-F1 | accuracy | anomaly recall | normal FP rate | attack→normal | type confusion |
|---|---|---|---|---|---|---|
| G1 | 0.820873 ± 0.068430 | 0.944424 ± 0.023803 | 0.934962 | 0.003774 | 0.065038 | 0.041062 |
| G1_no_service | 0.728563 ± 0.042907 | 0.877769 ± 0.065373 | 0.911509 | 0.018337 | 0.088491 | 0.135072 |
| G1_no_graph | 0.802717 ± 0.024744 | 0.960024 ± 0.001677 | 0.960332 | 0.010889 | 0.039668 | 0.028678 |

## Primary contrast: G1 − G1_no_service (positive = adding the service path increases the metric)

| metric | mean delta | std | worst (direction-aware) | per seed 42 / 2027 / 3407 | pos/neg |
|---|---|---|---|---|---|
| macro_f1 | +0.092310 | 0.031478 | +0.057325 (seed 2027) | +0.118340 / +0.057325 / +0.101265 | 3/0 |
| accuracy | +0.066655 | 0.060017 | +0.002410 (seed 42) | +0.002410 / +0.121282 / +0.076273 | 3/0 |
| anomaly_recall | +0.023452 | 0.066627 | -0.024303 (seed 42) | -0.024303 / -0.004906 / +0.099567 | 1/2 |
| normal_fp_rate | -0.014562 | 0.017085 | -0.001061 (seed 42) | -0.001061 / -0.033771 / -0.008855 | 0/3 |
| attack_to_normal_rate | -0.023452 | 0.066627 | +0.024303 (seed 42) | +0.024303 / +0.004906 / -0.099567 | 2/1 |
| type_confusion_rate | -0.094010 | 0.102040 | -0.028029 (seed 42) | -0.028029 / -0.211541 / -0.042461 | 0/3 |

**Reading.** Removing the service topology and its message path **lowers** accuracy in all three seeds (mean −6.67 pp for G1_no_service vs G1; worst seed 42 only +0.24 pp for G1) and lowers Macro-F1 in all three seeds (mean +9.23 pp for G1). It also **raises** normal-flow false positives in all three seeds (mean +1.46 pp for G1_no_service) and **raises** attack-type confusion in all three seeds (mean +9.40 pp for G1_no_service). Anomaly recall is mixed (G1 higher in 2 seeds, lower in 1). So on this development set the service path is not merely an FP-reduction aid: deleting it degrades both accuracy/Macro-F1 and the FP/type-confusion profile. The answer to "does accuracy improve after deleting the service path" is **no**.

Auxiliary: G1_no_service − G1_no_graph = Macro-F1 −0.074154 (0/3 positive), accuracy −0.082255 (0/3), anomaly recall −0.048823 (0/3), normal FP +0.007448, type confusion +0.106394. Host-only graph messages are worse than no graph messages at all here; G1 − G1_no_graph = Macro-F1 +0.018157 (1/3 positive), accuracy −0.015600 (1/3), anomaly recall −0.025370 (0/3), normal FP −0.007114 (0/3).

## Evidence of technical correctness

- **Params**: G1 91,109 registered / 43,456 service-relation params; G1_no_service 47,653 registered (27 tensors, 4 GATConv = 2 layers × 2 host relations, 0 service modules). First-batch grad-active 39,365; full-run grad-active/updated 39,365; 8,288 non-grad params = `conv2.convs.<flow___to___host>` executed but its Host-target output is not consumed by h_graph (registered + forward-executed only). Flow path 3,429, host graph path 44,224.
- **Init**: per seed an untrained same-seed G1 reference is built via the original G1 factory; all 27 shared tensors copied by name and verified bitwise equal before optimizer creation; RNG state/dropout recorded per run; no trained G1/G1_no_graph weights loaded.
- **Inputs**: no-service view keeps Flow/Host/host edges/masks/keys/activity/avail_window; flow x (99) and host x bitwise identical to G1 view; only Service nodes/edges removed. Per-task adapter rebuilds views from current data and compares component digests to frozen preflight/pilot bindings; same view pair passed to trainer; first optimizer step validates the first training item before `step()`. All 6 runs: `replay_diff=0.0`, `flips=0`, `trainer_input_digest_matches_verified_views=True`, fixed order over all epochs matches.
- **Tests**: 18/18 new tests + 62/62 existing (16+21+9+16) = 80/80. Fault injections (train feature +1, val mask flip, order swap) rejected with 0 optimizer steps and 0 trainer calls; storage-row reorder passes with identical digest; later-only and resume entries pass.
- **Independent verification**: `python -B scripts/p2/m4b_no_service_verify.py --mode all --run-dir results/p2/m4b_no_service_20261231_1250` → 6/6 new tasks, G1 baseline (6 checkpoints, 2,112,576 rows, flips 0, diff 0.0, mean F1 0.820873), 120B reuse unchanged; `--mode review` (weights reload + per-row recomputation + table/conservation checks) all passed; review log written outside the run dir under `results/p2/m4b_no_service_20261231_1250_review_logs/`.
- **Decomposition**: four-way same-key counts conserve; both-wrong attacks split into both-miss / G1-only-miss / G1_no_service-only-miss / both-wrong-type and conserve after fix; 120B-convention CSV added. Per-true-class net correct change (G1_no_service − G1) sums/N = −accuracy primary delta; BruteForce split FTP/SSH; window concentration computed. Stability: 0 zero-recall flags on supported fold×seed DoS/BruteForce.
- **Old artifacts unchanged**: m3 449/449, m3 prepared 11/11, m4a 60/60, m4b 139/139, 119 run 261/261, 120B 354/354, audit_118 15/15, audit_120 16/16, audit_120C 6/6; source_before 12/12; 24 training artifacts unchanged vs manifest records.

## Failures / notes

1. Training: none.
2. First post-step attempt failed at `report` because the merged OOF tables had not been built (entry post-step list omitted the OOF merge); all 6 runs + technical verification had passed. Recovered by `m4b_no_service_finalize.py` (OOF merge → verify all → report → review → supplement), no training and no weight/prediction/log change. Original failure preserved in `run_manifest.json` (`post_step_recovery`) and `post_steps.log`.
3. Report-only bugfixes after training: both-wrong attack split double-counted cases where the other arm was correct; conservation flag compared wrong variable. Fixed in `scripts/p2/m4b_no_service_report.py`; old version preserved in `source_before/`, final in `source_after/`, documented in `post_training_fixes_121.json`. Training snapshot is frozen as executed; report.py is post-training only. Resume on this completed run would intentionally fail the dependency check for report.py; no training remains.
4. `g3/` and `g3_recommendation.md` are owned by another agent and were not touched; `docs/122` not written (lead owns it). `checksums.txt` includes current contents; lead may regenerate after G3 writes.
5. Limitations: two folds share sessions/hosts/services; validation labels participate in early stopping; no independent-generalization claim; differences describe removing the current service topology + message path (not all service information, since manual service history in the 99-dim input is retained). G1_no_service registered params 47,653 vs G1 91,109 (not equal capacity).

## Commands

```
.venv/bin/python -B scripts/p2/m4b_no_service_preflight.py --config configs/p2/m4b_no_service_protocol.yaml
.venv/bin/python -B scripts/p2/m4b_no_service_train.py --config configs/p2/m4b_no_service_protocol.yaml
.venv/bin/python -B scripts/p2/m4b_no_service_finalize.py --run-dir results/p2/m4b_no_service_20261231_1250
.venv/bin/python -B scripts/p2/m4b_no_service_verify.py --mode all --run-dir results/p2/m4b_no_service_20261231_1250
.venv/bin/python -B scripts/p2/m4b_no_service_report.py --run-dir results/p2/m4b_no_service_20261231_1250
.venv/bin/python -B scripts/p2/m4b_no_service_verify.py --mode review --run-dir results/p2/m4b_no_service_20261231_1250 --log-dir results/p2/m4b_no_service_20261231_1250_review_logs
.venv/bin/python -B tests/p2/test_m4b_no_service.py -v
```
