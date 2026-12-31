# G3 Phase 1 — frozen G1 branch-masking diagnostics (inference only)

Generated 2026-12-31T12:51:42+08:00 from `run_branch_mask_g1.py`. **No model was trained; no weight was updated.**

## Design

- Checkpoints: 6 frozen M4-B G1 weights (`fold_a`/`fold_b` × seeds 42/2027/3407), eval mode, `no_grad`, CPU float32.
- Rows: same 2,112,576 OOF rows (704,192 unique supervised flows per seed; 227,699 fold_a + 476,493 fold_b).
- Same trained weights, LayerNorm and classifier for all three interventions:
  - `full_g1`: `classifier(norm(h_flow + graph_proj))`
  - `graph_zero`: `classifier(norm(h_flow))` — graph contribution zeroed; equals a G1_no_graph forward built from the same G1 state dict (max logit diff 0.00e+00).
  - `flow_zero`: `classifier(norm(graph_proj))` — flow residual removed, graph path + LN + classifier only.
- Frozen-G1 reproduction for `full_g1`: seed 42: flips=0, max|Δp|=0.00e+00; seed 2027: flips=0, max|Δp|=0.00e+00; seed 3407: flips=0, max|Δp|=0.00e+00; 120B main-table full-G1 metrics reproduced: True.

**Caveat.** These are same-weight inference interventions, not independent trained models, and not a gate's achievable performance. The per-row oracle choice of the correct branch is not a realisable gain.

## OOF metrics (mean over seeds; per-seed values in `metrics_by_seed_fold_intervention.csv`)

| intervention | accuracy | Macro-F1 | anomaly recall | normal FP rate | type-confusion rate |
|---|---:|---:|---:|---:|---:|
| full_g1 | 0.944424 | 0.820873 | 0.934962 | 0.003774 | 0.041062 |
| graph_zero | 0.877994 | 0.651709 | 0.964346 | 0.162575 | 0.046784 |
| flow_zero | 0.720178 | 0.591963 | 0.596384 | 0.006841 | 0.142451 |

## Per-seed OOF

| seed | intervention | accuracy | Macro-F1 | anomaly recall | normal FP rate | type-confusion rate |
|---|---|---:|---:|---:|---:|---:|
| 42 | full_g1 | 0.955660 | 0.896401 | 0.915850 | 0.000584 | 0.002867 |
| 42 | graph_zero | 0.908832 | 0.738224 | 0.984836 | 0.129840 | 0.038287 |
| 42 | flow_zero | 0.580095 | 0.524631 | 0.184497 | 0.005163 | 0.008912 |
| 2027 | full_g1 | 0.960529 | 0.763003 | 0.938821 | 0.009336 | 0.007683 |
| 2027 | graph_zero | 0.844927 | 0.575896 | 0.970179 | 0.241172 | 0.041277 |
| 2027 | flow_zero | 0.920320 | 0.699900 | 0.859521 | 0.009646 | 0.007506 |
| 3407 | full_g1 | 0.917082 | 0.803215 | 0.950215 | 0.001404 | 0.112636 |
| 3407 | graph_zero | 0.880223 | 0.641006 | 0.938024 | 0.116713 | 0.060789 |
| 3407 | flow_zero | 0.660120 | 0.551358 | 0.745135 | 0.005715 | 0.410935 |

## Same-weight branch complementarity (OOF, by seed)

`only_A_correct` / `only_B_correct` are same-key rows where exactly one intervention is right. `net = only_A - only_B` (positive favors A).

| pair (A vs B) | seed | both correct | only A | only B | both wrong | net | only A: B predicted Normal / wrong attack | only B: A predicted Normal / wrong attack |
|---|---:|---:|---:|---:|---:|---:|---|---|
| full_g1 vs graph_zero | 42 | 619875 | 53093 | 20117 | 11107 | +32976 | 861 / 52232 | 19889 / 228 |
| full_g1 vs graph_zero | 2027 | 586240 | 90157 | 8751 | 19044 | +81406 | 6 / 90151 | 7863 / 888 |
| full_g1 vs graph_zero | 3407 | 580922 | 64880 | 38924 | 19466 | +25956 | 16684 / 48196 | 2454 / 36470 |
| full_g1 vs flow_zero | 42 | 406978 | 265990 | 1520 | 29704 | +264470 | 261662 / 4328 | 951 / 569 |
| full_g1 vs flow_zero | 2027 | 646161 | 30236 | 1921 | 25874 | +28315 | 28298 / 1938 | 669 / 1252 |
| full_g1 vs flow_zero | 3407 | 461189 | 184613 | 3662 | 54728 | +180951 | 75342 / 109271 | 2299 / 1363 |
| graph_zero vs flow_zero | 42 | 359632 | 280360 | 48866 | 15334 | +231494 | 275963 / 4397 | 1801 / 47065 |
| graph_zero vs flow_zero | 2027 | 557036 | 37955 | 91046 | 18155 | -53091 | 35415 / 2540 | 632 / 90414 |
| graph_zero vs flow_zero | 3407 | 399241 | 220605 | 65610 | 18736 | +154995 | 75478 / 145127 | 17765 / 47845 |

## Same-weight graph_zero vs independently trained G1_no_graph

| seed | flips | same-pred rate | mean abs prob diff | both correct | only graph_zero | only independent | both wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 62452 | 0.9113 | 0.062357 | 631137 | 8855 | 44107 | 20093 |
| 2027 | 102755 | 0.8541 | 0.071575 | 589205 | 5786 | 86276 | 22925 |
| 3407 | 88737 | 0.8740 | 0.093245 | 607713 | 12133 | 69685 | 14661 |

Full tables: `complementarity.csv`, `complementarity_by_window.csv`, `confusion_matrices.csv`, `per_class_metrics.csv`, `same_weight_vs_independent.csv`.

## Files and hashes

See `manifest.json` (exact command, git head, environment, input/output SHA-256) and `checksums.txt`.
