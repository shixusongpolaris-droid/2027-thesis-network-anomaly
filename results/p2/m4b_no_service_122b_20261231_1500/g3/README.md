# G3 evidence analysis — run directory `m4b_no_service_20261231_1250/g3`

Task 121 §5: **G3 本轮只做证据分析** (no G3 training, no new formal training). Owner: `noservice-g3`.
This directory contains only inference-mode diagnostics on frozen weights and secondary analyses of frozen predictions. No upstream file, script, config, doc, old run or audit was modified; no model was trained.

**Status: Phase 1 and Phase 2 complete.** The single final recommendation is [`../g3_recommendation.md`](../g3_recommendation.md). Phase 1 evidence/framework is in [`phase1_synthesis.md`](phase1_synthesis.md); Phase 2 evidence is in [`phase2_no_service/`](phase2_no_service/).

## Contents

| Path | What it is |
|---|---|
| `phase2_no_service_g3.py` | Phase 2: same-key error/complementarity analysis with `G1_no_service` — all 3 independent-model pairs (G1−G1_no_service, G1_no_service−G1_no_graph, G1−G1_no_graph), three-way patterns, net class changes/conservation, windows, highlights (FTP/SSH, 2027/A FTP, 3407/B DoS→Scan), 120A-convention ROC for all 3 arms, cross-checks of all core 121 tables. |
| `phase2_no_service/` | Phase 2 outputs: `error_decomposition_pairs.csv`, `three_way_patterns.csv`, `net_class_changes_by_pair.csv`, `net_class_conservation_by_pair.csv`, `sign_repeat_matrix_by_pair.csv`, `attack_direction_by_pair.csv`, `window_contribution_phase2.csv`, `window_concentration_phase2.json`, `top_windows_phase2.csv`, `highlights_phase2.csv`, `highlights_subgroups_phase2.csv`, `per_fold_min_recall_phase2.csv`, `metrics_by_arm_seed_scope.csv`, `roc_120a_convention.csv`, `roc_summary_phase2.csv`, `roc_direction_by_fold_cap.csv`, `roc_core_quantile_vs_120a.json/.csv`, `verification.json`, `summary.json`, `findings.md`, `manifest.json`, `checksums.txt`. |
| `run_branch_mask_g1.py` | Phase 1: eval-only same-weight branch-masking diagnostics on the 6 frozen M4-B G1 checkpoints (`full_g1`, `graph_zero`, `flow_zero`); same trained head/LayerNorm/encoders, no weight updates. |
| `branch_mask_g1/` | Phase 1 outputs: 9 OOF prediction parquets (3 seeds × 3 interventions; 704,192 rows each = 2,112,576 per intervention), metrics per seed/fold/class, confusion matrices, same-key complementarity, per-window contributions, verification, summary, manifest, checksums. |
| `analyze_120b_independent.py` | Phase 1: independent-model analysis of 120B G1 vs G1_no_graph (recomputed 4-way decomposition, complementarity, net class changes, windows, 120A fixed-FPR extraction, all 120B table checks). |
| `independent_120b/` | Phase 1 outputs: recomputed decomposition, complementarity, sign-repeat matrix, net class changes, window concentration, 120A fixed-FPR, findings, manifest, checksums. |
| `phase1_synthesis.md` | Phase 1 synthesis: evidence, interpretation boundaries, G3 decision framework, caveats. |
| `README.md` | This file: commands, verification, hashes, layout. |

## Exact commands

Run from the project root `/Users/polaris/项目/2027-thesis-network-anomaly` (baseline commit `c15e9ac`; core 121 run frozen at `results/p2/m4b_no_service_20261231_1250/`):

```bash
# Phase 1 (eval-only; ~16 s and ~2.4 s; no weights updated)
.venv/bin/python -B results/p2/m4b_no_service_20261231_1250/g3/run_branch_mask_g1.py
.venv/bin/python -B results/p2/m4b_no_service_20261231_1250/g3/analyze_120b_independent.py

# Phase 2 (~5 s; read-only on core 121 outputs; no training)
.venv/bin/python -B results/p2/m4b_no_service_20261231_1250/g3/phase2_no_service_g3.py

# Verify output integrity
cd results/p2/m4b_no_service_20261231_1250/g3/branch_mask_g1 && shasum -a 256 -c checksums.txt
cd ../independent_120b && shasum -a 256 -c checksums.txt
cd ../phase2_no_service && shasum -a 256 -c checksums.txt
cd .. && shasum -a 256 -c checksums.txt   # top-level G3 manifest incl. ../g3_recommendation.md
```

## Verification

### Phase 2 (G1_no_service evidence; all green)

- Identity/reuse: G1 replay vs 120B and original M4-B, G1_no_graph vs 120B, G1_no_service OOF vs its per-run parquets — all **passed**.
- Core tables independently recomputed from OOF predictions: main table 333/333, paired deltas 336/336, error decomposition 900/900, `same_key_2x2` 225/225, `per_true_class_change` 87/87, window concentration 60/60, highlights 36/36. Net class-change conservation (all 3 pairs) and three-way subset conservation: **passed**. Phase 1 G1-vs-G1_no_graph continuity: 378/378.
- ROC: our 120A tie-preserving recomputation for G1 and G1_no_graph matches `results/audit_120/roc.csv` 36/36; G1_no_service is computed with the same convention.
- **Prior checker mismatches (resolved; core outputs untouched):** (1) ED 45/945 were core NaN in attack-only split columns on Normal-truth rows vs our 0.0 — structurally N/A, now skipped; (2) per_true_class_change 3/87 were the three `SUM_CHECK` rows where core uses `G1_no_service − G1` and our sum uses `G1 − G1_no_service` — sign conversion only, now aligned; (3) ROC 6/36 was a **real estimator difference**: core uses a quantile-threshold rule, 120A uses tie-preserving empirical cuts; the two differ on 13/54 cells across all 3 arms (max |Δrecall| 3.25e-4). G3 uses the 120A convention for all three arms; core's table is left unchanged and is not wrong for its own definition. Details in `phase2_no_service/findings.md` and `roc_core_quantile_vs_120a.json`. `summary.json` has `all_verification_passed: true`.
- Note: core `error_decomposition` / `same_key_2x2` cover the 5 true classes only (9 blank aggregate rows); Phase 2 adds ALL_ATTACK / ALL_CLASSES and the auxiliary contrast G1_no_service vs G1_no_graph.

### Phase 1

- Frozen G1 replay: `full_g1` reproduces 120B G1 replay OOF and original M4-B per-run G1 predictions with **0 flips**, **max abs prob diff 0.0** in all 3 seeds / 6 checkpoints (2,112,576 rows).
- Weight integrity: SHA-256 over all 47 state tensors identical before/after inference for all 6 checkpoints; no optimizer constructed; `torch.no_grad()`, `model.eval()`, `torch.set_num_threads(4)`.
- `graph_zero` equals a `G1_no_graph`-architecture forward loaded with the **same G1 state dict** (max abs logit diff 0.0).
- 120B 4-way error decomposition: 924 cells, 0 mismatch; `same_key_2x2`: 156 cells, 0 mismatch; main table 120/120; paired deltas 54/54; 120A fixed-FPR 12/12; net class-change conservation holds for every seed × scope.
- Isolated supervised flows with no incoming edge: **0** in all 6 checkpoints.

## Key evidence (details in `phase1_synthesis.md`, `phase2_no_service/findings.md`, `../g3_recommendation.md`)

- **Independent models vs same-weight masking.** The three arms are independently trained models. Frozen-G1 same-weight masking (`graph_zero`/`flow_zero`) is inference-only on one model: `graph_zero` OOF mean accuracy 0.8780 and normal FP 16.26%; `flow_zero` accuracy 0.7202 and anomaly recall 59.64%; same-weight `graph_zero` differs from independent `G1_no_graph` on 62,452–102,755 rows per seed. It is not an ablation, not a gate, and its oracle counts are not achievable gains.
- **G1 vs G1_no_service (primary ablation).** Deleting the service path lowers accuracy (Δ G1−NS +0.066655, 3/3), Macro-F1 (+0.092310, 3/3), raises normal FP (−0.014562, G1 lower 3/3) and type confusion (−0.094010, G1 lower 3/3); anomaly recall is mixed (+0.023452, 1/3 G1 higher). It improves 2027/A FTP, B SSH (2027/3407) and eliminates 3407/B DoS→Scan, but creates large new DoS→BruteForce/Normal errors. `G1_no_service` is dominated and is not the gating parent; G1−NS is not equal-capacity (47,653 vs 91,109 params) and retains manual service history.
- **G1 vs G1_no_graph (120B trade-off, unchanged).** G1 lower normal FP 3/3, lower anomaly recall 3/3; Macro-F1 mean +0.018157 (only seed 42 positive); accuracy −0.015600; group-equal +0.096648 (3/3); fold-equal −0.001049 (1/3). Both error directions in 6/6 seed×fold cells; Normal G1-favored 6/6; attack net direction flips across folds (seed 2027 fold_a −9,997 vs fold_b +9,708) and is window-concentrated.
- **Three-way complementarity.** Flow-only uniquely rescues both graph models on 20,115 rows (all 3 seeds); G1 rescues flow on 42,931 rows (all 3 seeds); unique host-only-graph rescue (G1_no_service) only 7,113 rows. Complementarity between flow and full graph is broad; the repeated robust class is Normal (G1 specificity), while attack direction is fold/window-dependent.
- **Fixed-FPR (120A convention, dev only).** At 0.1% G1_no_service is worst in both folds; fold_a means at 0.5%/1.0% favor G1_no_service but driven by seeds 42/3407 while seed 2027 is much worse; fold_b G1_no_service worst at all caps. G1 vs no_graph: fold_b 0.1% G1 leads 3/3; 0.5%/1.0% no_graph 3/3; fold_a means no_graph at all caps.
- **Single recommendation:** a future, separately authorized and preregistered G3 **gated-residual** validation on parent **G1** (flow residual preserved; `z=sigmoid(Linear(64,32)([f,g]))`, `fused=z*f+(1−z)*g`; no-neighbour flows use `f`), with a **separately preregistered fixed-fusion control** (concat projection `Linear(64,32)([f,g])`); static weighted fusion and gated residual are different experiments. No gate gains or oracle upper bounds are claimed; G3 training is not authorized.

## Hashes

### Phase 2 and final recommendation

| File | SHA-256 |
|---|---|
| `phase2_no_service_g3.py` | `7ce3a442da2adea6c061cbbc8bdf7a42e491ba89bacb16affd38eb9368f1182c` |
| `phase2_no_service/manifest.json` | `fa4e7afbdfd846770248a2513b64a5d973c75f9da8bd22cba3f499b0ef682ec3` |
| `phase2_no_service/checksums.txt` | `2d0b07bc898d83ddafc1e71e1d9dcdb27ec95ce8251cb7d0998f6ca9feef82a1` |
| `phase2_no_service/findings.md` | `d99b53cd2781b4b9f95dd191b201f30d9a52740f3993d870bd7a885901868579` |
| `phase2_no_service/verification.json` | `7c463f523ee857a79a800e186c81929929ff1fc788d8ef704f5ba874d2d1c56f` |
| `phase2_no_service/summary.json` | `9ad5f17462271065a46ac7d612baa2bd748c7798353b4807084fbc3ec1c2fc11` |
| `../g3_recommendation.md` | `cc2010e7b9976d867bf019f12d5880d8a71dfa044bf32ff4f0c3160b062ebed2` |

### Phase 1

| File | SHA-256 |
|---|---|
| `run_branch_mask_g1.py` | `e3c725ea50f6bababf18b2c6e45ffa0a5d479a82c80c12ae7aa35621cfd927c8` |
| `analyze_120b_independent.py` | `8388ffb7a909b7c848a345359acd34b3361ac4b1216501e29133f3f14a6fdeab` |
| `phase1_synthesis.md` | `96914c1d7cf51d2d9f08e4ab7f5adee0d5c200e71fc76922c58303d28b7f9388` |
| `branch_mask_g1/manifest.json` | `6782ff98eb0ed4ccadb371fe46de9754f712ba4e45e7503325a8c88a9ad1c501` |
| `branch_mask_g1/checksums.txt` | `e74bb1a06d2ec87c9f310a8ef93475f1bbe4a8d3e5ca75ec9b0c11ada5ae0351` |
| `branch_mask_g1/summary.md` | `e85b408d62a6911f5f999afe2f80601ca01051ed78cd58997d9fd75c790515a7` |
| `independent_120b/manifest.json` | `07362b792568d5a76432dbda5dca14f0257b4614380667540545001adb669a64` |
| `independent_120b/checksums.txt` | `2a6447a13af51c6945c802fd2d2a6a8e2776d3530bd0d6d65f6e1537d7e48ec6` |
| `independent_120b/findings.md` | `f8d2d13dc571a984570f5e58ec1b88fb58b9777d3c5af1d5bf6cce386fd015f2` |

`branch_mask_g1/checksums.txt` covers its 20 outputs + manifest; `independent_120b/checksums.txt` covers its 19 outputs + manifest; `phase2_no_service/checksums.txt` covers its 22 outputs + manifest; `checksums.txt` at this level covers every G3 file plus `../g3_recommendation.md`. Input checkpoint and prediction hashes are recorded in each `manifest.json`.

## Boundaries

- No model was trained or modified by G3; no G3/G2/G4/GRU/VM/long-test/deployment work was done.
- Independent models vs same-weight branch masking are kept distinct; only_X_correct counts are post-hoc complementarity counts, not achievable gate gains; no oracle upper bound is reported as a gain.
- Two-fold development set sharing sessions/hosts/services; validation labels participated in early stopping; no independent sealed test; no significance claim. ROC diagnostics use validation labels and are not deployment thresholds.
- The 121 core outputs and checksums were not modified; the lead may regenerate the run-level checksums after G3 writes.
