# G3 Phase 1 — independent-model evidence from 120B (G1 vs G1_no_graph)

Generated 2026-12-31T12:50:57+08:00 by `analyze_120b_independent.py`. Source: frozen 120B predictions, 2,112,576 OOF rows (704,192 unique flows per seed, 3 seeds). **Independent trained models**, not same-weight branch masking.

## Verification

- 120B four-way error decomposition reproduced: 924 cells compared, 0 mismatches; same_key_2x2: 156 cells, 0 mismatches → **True**.
- 120B main table: 120 checks, all passed **True**; paired deltas: 54 checks, all passed **True**.
- 120A fixed-FPR table reproduced: **True**; net class-change conservation: **True**.

## Headline numbers (120B, independently recomputed)

| seed | accuracy Δ | Macro-F1 Δ | anomaly recall Δ | normal FP rate Δ | type-confusion Δ |
|---|---:|---:|---:|---:|---:|
| 42 | -0.003232 | +0.111694 | -0.036469 | -0.008878 | -0.021425 |
| 2027 | +0.001301 | -0.029508 | -0.017473 | -0.003466 | -0.016662 |
| 3407 | -0.044868 | -0.027717 | -0.022169 | -0.008999 | +0.075238 |
| mean | -0.015600 | +0.018157 | -0.025370 | -0.007114 | +0.012384 |

(Δ = G1 − G1_no_graph.)

Weighting checks: group-equal Macro-F1 mean Δ = +0.096648 (3/3 seeds positive); fold-equal Macro-F1 mean Δ = -0.001049 (1/3 seeds positive).

## Where complementarity lives (6 seed×fold cells; pooled counts)

| true class | only G1 correct | only no_graph correct | net (G1−no_graph) | cells G1-favored | cells no_graph-favored | cells with both directions |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 10349 | 2928 | +7421 | 6/6 | 0/6 | 6/6 |
| Scan | 495 | 158 | +337 | 4/6 | 2/6 | 4/6 |
| DoS/DDoS | 29167 | 61436 | -32269 | 2/6 | 4/6 | 6/6 |
| BruteForce | 2421 | 10975 | -8554 | 3/6 | 3/6 | 4/6 |
| WebAttack | 499 | 390 | +109 | 3/6 | 3/6 | 5/6 |
| ALL_ATTACK | 32582 | 72959 | -40377 | 2/6 | 4/6 | 6/6 |
| ALL_CLASSES | 42931 | 75887 | -32956 | 2/6 | 4/6 | 6/6 |

Per-class detail (rescues split by the other arm's prediction):

| true class | only G1: no_graph→Normal | only G1: no_graph→wrong type | only no_graph: G1→Normal | only no_graph: G1→wrong type |
|---|---:|---:|---:|---:|
| Normal | 0 | 10349 | 0 | 2928 |
| Scan | 93 | 402 | 74 | 84 |
| DoS/DDoS | 20074 | 9093 | 25112 | 36324 |
| BruteForce | 1086 | 1335 | 9249 | 1726 |
| WebAttack | 108 | 391 | 200 | 190 |
| ALL_ATTACK | 21361 | 11221 | 34635 | 38324 |
| ALL_CLASSES | 21361 | 21570 | 34635 | 41252 |

## Attack direction by seed × fold (ALL_ATTACK)

| seed | fold | only G1 correct | only no_graph correct | net | favored |
|---|---|---:|---:|---:|---|
| 42 | fold_a | 2203 | 4902 | -2699 | G1_no_graph |
| 42 | fold_b | 9637 | 12301 | -2664 | G1_no_graph |
| 2027 | fold_a | 158 | 10155 | -9997 | G1_no_graph |
| 2027 | fold_b | 10323 | 615 | +9708 | G1 |
| 3407 | fold_a | 2970 | 1834 | +1136 | G1 |
| 3407 | fold_b | 7291 | 43152 | -35861 | G1_no_graph |

## Net class changes per seed (OOF)

| seed | class | only G1 | only no_graph | net | Δrecall |
|---|---|---:|---:|---:|---:|
| 42 | Scan | 175 | 20 | +155 | +0.004274 |
| 42 | DoS/DDoS | 10581 | 15904 | -5323 | -0.017494 |
| 42 | BruteForce | 798 | 1236 | -438 | -0.031663 |
| 42 | WebAttack | 286 | 43 | +243 | +0.114785 |
| 42 | Normal | 3160 | 73 | +3087 | +0.008878 |
| 2027 | Scan | 187 | 88 | +99 | +0.002730 |
| 2027 | DoS/DDoS | 9510 | 3876 | +5634 | +0.018516 |
| 2027 | BruteForce | 691 | 6607 | -5916 | -0.427673 |
| 2027 | WebAttack | 93 | 199 | -106 | -0.050071 |
| 2027 | Normal | 3607 | 2402 | +1205 | +0.003466 |
| 3407 | Scan | 133 | 50 | +83 | +0.002288 |
| 3407 | DoS/DDoS | 9076 | 41656 | -32580 | -0.107074 |
| 3407 | BruteForce | 932 | 3132 | -2200 | -0.159040 |
| 3407 | WebAttack | 120 | 148 | -28 | -0.013226 |
| 3407 | Normal | 3582 | 453 | +3129 | +0.008999 |

Conservation: sum of per-class net changes equals accuracy Δ × n for every seed/scope: True.

## Window concentration

| seed | windows | G1-favored windows | no_graph-favored windows | top1 share of Σ|net| | top3 | top10 | attack top1 share | normal net | normal only G1 / only no_graph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | 301 | 194 | 50 | 0.355 | 0.416 | 0.571 | 0.380 | +3087 | 3160 / 73 |
| 2027 | 301 | 111 | 133 | 0.042 | 0.114 | 0.326 | 0.043 | +1205 | 3607 / 2402 |
| 3407 | 301 | 153 | 122 | 0.123 | 0.242 | 0.537 | 0.128 | +3129 | 3582 / 453 |

Same-window sign agreement across all three seeds: 77/301 windows; share of Σ|net|: 0.136; all-three-G1-favored: 59 windows (share 0.113); all-three-no_graph-favored: 18 windows (share 0.024).

Top |net| windows per seed×fold (top 3 shown):

| seed | fold | window | n | n_attack | only G1 | only no_graph | net | net attack | net normal |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | fold_a | Wed|2017-07-05 10:34:00 | 1923 | 1036 | 18 | 799 | -781 | -791 | +10 |
| 42 | fold_a | Wed|2017-07-05 10:27:00 | 1596 | 848 | 19 | 677 | -658 | -677 | +19 |
| 42 | fold_a | Wed|2017-07-05 10:23:00 | 2287 | 1030 | 5 | 655 | -650 | -655 | +5 |
| 42 | fold_b | Wed|2017-07-05 11:00:00 | 13127 | 11754 | 16 | 10915 | -10899 | -10915 | +16 |
| 42 | fold_b | FriDDoS|2017-07-07 15:56:00 | 2988 | 1990 | 0 | 1111 | -1111 | -1111 | +0 |
| 42 | fold_b | Wed|2017-07-05 10:48:00 | 14063 | 13519 | 766 | 0 | +766 | +749 | +17 |
| 2027 | fold_a | Wed|2017-07-05 10:34:00 | 1923 | 1036 | 11 | 800 | -789 | -798 | +9 |
| 2027 | fold_a | Wed|2017-07-05 10:23:00 | 2287 | 1030 | 9 | 660 | -651 | -655 | +4 |
| 2027 | fold_a | Wed|2017-07-05 10:16:00 | 3142 | 1037 | 38 | 666 | -628 | -664 | +36 |
| 2027 | fold_b | Wed|2017-07-05 11:13:00 | 3450 | 2729 | 895 | 0 | +895 | +895 | +0 |
| 2027 | fold_b | Wed|2017-07-05 10:48:00 | 14063 | 13519 | 751 | 0 | +751 | +728 | +23 |
| 2027 | fold_b | Wed|2017-07-05 10:59:00 | 19499 | 17868 | 676 | 0 | +676 | +667 | +9 |
| 3407 | fold_a | Wed|2017-07-05 10:16:00 | 3142 | 1037 | 854 | 1 | +853 | +817 | +36 |
| 3407 | fold_a | Wed|2017-07-05 10:27:00 | 1596 | 848 | 786 | 4 | +782 | +766 | +16 |
| 3407 | fold_a | Wed|2017-07-05 10:25:00 | 2077 | 349 | 310 | 0 | +310 | +294 | +16 |
| 3407 | fold_b | FriDDoS|2017-07-07 15:57:00 | 9765 | 7524 | 517 | 6348 | -5831 | -5773 | -58 |
| 3407 | fold_b | FriDDoS|2017-07-07 15:58:00 | 9580 | 6644 | 343 | 3606 | -3263 | -3245 | -18 |
| 3407 | fold_b | FriDDoS|2017-07-07 16:01:00 | 9359 | 6852 | 378 | 2752 | -2374 | -2422 | +48 |

## 120A fixed-FPR diagnostic (existing evidence, no new thresholds)

| fold | cap | G1 mean attack recall | no_graph mean attack recall | G1-led seeds |
|---|---:|---:|---:|---|
| fold_a | 0.1% | 73.61% | 76.42% | 2/3 |
| fold_a | 0.5% | 76.23% | 78.58% | 2/3 |
| fold_a | 1.0% | 78.07% | 80.10% | 2/3 |
| fold_b | 0.1% | 97.08% | 93.50% | 3/3 |
| fold_b | 0.5% | 98.07% | 99.28% | 0/3 |
| fold_b | 1.0% | 98.23% | 99.45% | 0/3 |

This is a development-set empirical ROC using validation labels; it describes ranking only and does not provide a deployment threshold.

## Files

- `error_decomposition_recomputed.csv`, `error_decomposition_check.json`
- `metrics_by_seed_fold_arm.csv`, `paired_deltas_recomputed.csv`
- `complementarity_by_seed_fold_class.csv`, `class_complementarity_6cells.csv`, `net_class_changes.csv`, `net_class_conservation.csv`
- `sign_repeat_matrix.csv`, `attack_direction_by_seed_fold.csv`
- `window_contribution.csv`, `window_concentration.json`, `top_windows_by_seed_fold.csv`, `window_sign_agreement.csv`
- `fixed_fpr_120a_summary.csv`, `fixed_fpr_120a_detail.json`, `fixed_fpr_120a_check.json`
- `summary.json`, `manifest.json`, `checksums.txt`
