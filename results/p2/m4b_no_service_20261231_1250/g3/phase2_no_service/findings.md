# G3 Phase 2 — same-key evidence with G1_no_service (independent models)

Generated 2026-12-31T13:48:00+08:00 by `phase2_no_service_g3.py`. Source: frozen 121 run `results/p2/m4b_no_service_20261231_1250`; 2,112,576 OOF rows (704,192 unique flows per seed). **All three arms are independently trained models; no training was run here.**

## Verification

- Identity/reuse: G1 replay vs 120B + original M4-B, G1_no_graph vs 120B, G1_no_service OOF vs per-run: **True**.
- Core main table: 333 checks, 0 failed; paired deltas: 336 checks, 0 failed; error decomposition: 900 checks, 0 failed; same_key_2x2: 225 checks, 0 failed; per_true_class_change: 87 checks, 0 failed.
- Window concentration: 60 checks, 0 failed; highlights: 36 checks, 0 failed; 120A ROC recheck: 36 checks, 0 failed.
- Net class-change conservation (all 3 pairs): **True**; three-way subset conservation: **True**; Phase 1 G1-vs-G1_no_graph continuity: **True**.

Note: the core `error_decomposition` / `same_key_2x2` tables cover the 5 true classes only (9 blank aggregate rows); this Phase 2 analysis adds ALL_ATTACK / ALL_CLASSES and the auxiliary contrast G1_no_service vs G1_no_graph.

### Prior checker mismatches (resolved; core outputs untouched)

1. **error_decomposition 45/945**: the 45 were `m4b_no_service_error_decomposition.csv` attack-only split columns (`both_miss`, `only_g1_miss`, `only_g1_no_service_miss`, `both_wrong_type`) written as NaN on Normal-truth rows; the checker compared NaN with our 0.0. Those cells are structurally N/A, not a data disagreement; the checker now skips core NaN via `pd.isna`. All remaining cells match exactly. The 120B-convention table had no mismatches.
2. **per_true_class_change 3/87**: only the three `SUM_CHECK` rows differed, because core's `net_correct_change` is `G1_no_service − G1` while our `sum_net_class_changes` is `G1 − G1_no_service`; the per-class rows were already aligned with the same sign conversion. The checker now negates the SUM_CHECK comparison (core sum = −our sum); the underlying counts and the conservation flag were correct.
3. **roc_120a_recheck 6/36 (real estimator difference, documented)**: core `m4b_no_service_roc_diagnostics.csv` uses a quantile threshold (`thr = quantile(1−p_Normal[normal], 1−cap)`, `recall = mean((1−p_Normal)[attack] > thr)`), whereas 120A `audit_120/roc.csv` uses tie-preserving empirical cuts (`cut = sorted(p_Normal[normal])[floor(n_normal*cap)]`, `actual_fpr/recall = P(p_Normal < cut)`). The two estimators differ on 13/54 cells across all three arms (6/36 G1/no_graph cells exceeded the original 2e-6 tolerance; max |Δrecall| = 3.25e-4). To keep the G1/no_graph comparison with 120A exact, Phase 2 recomputes the 120A convention for **all three arms**; G1 and G1_no_graph then match `audit_120/roc.csv` on 36/36 rows exactly. The core quantile table is left unchanged and is not wrong for its own definition; cell-level differences are in `roc_core_quantile_vs_120a_cells.csv`.

## Headline contrast deltas (per-seed OOF; Δ = A − B)

| contrast | metric | mean Δ | per-seed Δ (42 / 2027 / 3407) | Δ>0 seeds |
|---|---|---:|---|---|
| G1-vs-G1_no_service | accuracy | +0.066655 | +0.002410 / +0.121282 / +0.076273 | 3/3 |
| G1-vs-G1_no_service | macro_f1_fixed5 | +0.092310 | +0.118340 / +0.057325 / +0.101265 | 3/3 |
| G1-vs-G1_no_service | anomaly_recall | +0.023452 | -0.024303 / -0.004906 / +0.099567 | 1/3 |
| G1-vs-G1_no_service | normal_fp_rate | -0.014562 | -0.001061 / -0.033771 / -0.008855 | 0/3 |
| G1-vs-G1_no_service | type_confusion_rate | -0.094010 | -0.028029 / -0.211541 / -0.042461 | 0/3 |
| G1_no_service-vs-G1_no_graph | accuracy | -0.082255 | -0.005642 / -0.119981 / -0.121142 | 0/3 |
| G1_no_service-vs-G1_no_graph | macro_f1_fixed5 | -0.074154 | -0.006646 / -0.086833 / -0.128982 | 0/3 |
| G1_no_service-vs-G1_no_graph | anomaly_recall | -0.048823 | -0.012166 / -0.012567 / -0.121736 | 0/3 |
| G1_no_service-vs-G1_no_graph | normal_fp_rate | +0.007448 | -0.007817 / +0.030305 / -0.000144 | 1/3 |
| G1_no_service-vs-G1_no_graph | type_confusion_rate | +0.106394 | +0.006603 / +0.194878 / +0.117699 | 3/3 |
| G1-vs-G1_no_graph | accuracy | -0.015600 | -0.003232 / +0.001301 / -0.044868 | 1/3 |
| G1-vs-G1_no_graph | macro_f1_fixed5 | +0.018157 | +0.111694 / -0.029508 / -0.027717 | 1/3 |
| G1-vs-G1_no_graph | anomaly_recall | -0.025370 | -0.036469 / -0.017473 / -0.022169 | 0/3 |
| G1-vs-G1_no_graph | normal_fp_rate | -0.007114 | -0.008878 / -0.003466 / -0.008999 | 0/3 |
| G1-vs-G1_no_graph | type_confusion_rate | +0.012384 | -0.021425 / -0.016662 / +0.075238 | 1/3 |

(For `normal_fp_rate` and `type_confusion_rate` lower is better: positive Δ means A has more of that error.)

## Complementarity by true class (pooled over 3 seeds × 2 folds; independent models)


### G1-vs-G1_no_service

| true class | only A correct | only B correct | net (A−B) | cells A-favored | cells B-favored | cells both directions |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 18708 | 3518 | +15190 | 5/6 | 1/6 | 6/6 |
| Scan | 4341 | 246 | +4095 | 4/6 | 2/6 | 2/6 |
| DoS/DDoS | 176612 | 50195 | +126417 | 3/6 | 3/6 | 5/6 |
| BruteForce | 3434 | 8332 | -4898 | 3/6 | 3/6 | 3/6 |
| WebAttack | 604 | 594 | +10 | 2/6 | 4/6 | 4/6 |
| ALL_ATTACK | 184991 | 59367 | +125624 | 4/6 | 2/6 | 6/6 |
| ALL_CLASSES | 203699 | 62885 | +140814 | 4/6 | 2/6 | 6/6 |

### G1_no_service-vs-G1_no_graph

| true class | only A correct | only B correct | net (A−B) | cells A-favored | cells B-favored | cells both directions |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 9505 | 17274 | -7769 | 4/6 | 2/6 | 6/6 |
| Scan | 462 | 4220 | -3758 | 4/6 | 2/6 | 4/6 |
| DoS/DDoS | 18639 | 177325 | -158686 | 1/6 | 4/6 | 6/6 |
| BruteForce | 4123 | 7779 | -3656 | 3/6 | 3/6 | 6/6 |
| WebAttack | 569 | 470 | +99 | 4/6 | 2/6 | 2/6 |
| ALL_ATTACK | 23793 | 189794 | -166001 | 2/6 | 4/6 | 6/6 |
| ALL_CLASSES | 33298 | 207068 | -173770 | 2/6 | 4/6 | 6/6 |

### G1-vs-G1_no_graph

| true class | only A correct | only B correct | net (A−B) | cells A-favored | cells B-favored | cells both directions |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 10349 | 2928 | +7421 | 6/6 | 0/6 | 6/6 |
| Scan | 495 | 158 | +337 | 4/6 | 2/6 | 4/6 |
| DoS/DDoS | 29167 | 61436 | -32269 | 2/6 | 4/6 | 6/6 |
| BruteForce | 2421 | 10975 | -8554 | 3/6 | 3/6 | 4/6 |
| WebAttack | 499 | 390 | +109 | 3/6 | 3/6 | 5/6 |
| ALL_ATTACK | 32582 | 72959 | -40377 | 2/6 | 4/6 | 6/6 |
| ALL_CLASSES | 42931 | 75887 | -32956 | 2/6 | 4/6 | 6/6 |

## Three-way correctness (pooled 3 seeds, per-seed OOF)

| true class | n | all3 | only G1 | only no_service | only no_graph | G1+NS | G1+NG | NS+NG | none |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 1043094 | 1011845 | 1745 | 901 | 311 | 8604 | 16963 | 2617 | 108 |
| Scan | 108807 | 103672 | 159 | 126 | 38 | 336 | 4182 | 120 | 174 |
| DoS/DDoS | 912825 | 632864 | 13794 | 3266 | 14507 | 15373 | 162818 | 46929 | 23274 |
| BruteForce | 41499 | 12542 | 906 | 2608 | 5251 | 1515 | 2528 | 5724 | 10425 |
| WebAttack | 6351 | 4360 | 142 | 212 | 8 | 357 | 462 | 382 | 428 |
| ALL_ATTACK | 1069482 | 753438 | 15001 | 6212 | 19804 | 17581 | 169990 | 53155 | 34301 |
| ALL_CLASSES | 2112576 | 1765283 | 16746 | 7113 | 20115 | 26185 | 186953 | 55772 | 34409 |

G1+NS = both graph-based models right, flow wrong; G1+NG = full graph + flow right, host-only graph wrong; NS+NG = both reduced models right, full graph wrong. `only no_graph` = both graph models wrong, flow-only right.

## Net class changes per seed (per-seed OOF; Δ = B − A, i.e. removing service)

| seed | class | only G1 | only no_service | net (no_service − G1) | Δrecall (no_service − G1) |
|---|---|---:|---:|---:|---:|
| 42 | Scan | 4125 | 0 | -4125 | -0.113733 |
| 42 | DoS/DDoS | 9834 | 14965 | +5131 | +0.016863 |
| 42 | BruteForce | 2726 | 757 | -1969 | -0.142341 |
| 42 | WebAttack | 435 | 70 | -365 | -0.172414 |
| 42 | Normal | 533 | 164 | -369 | -0.001061 |
| 2027 | Scan | 151 | 101 | -50 | -0.001379 |
| 2027 | DoS/DDoS | 80595 | 471 | -80124 | -0.263328 |
| 2027 | BruteForce | 0 | 6156 | +6156 | +0.445023 |
| 2027 | WebAttack | 5 | 359 | +354 | +0.167218 |
| 2027 | Normal | 14700 | 2958 | -11742 | -0.033771 |
| 3407 | Scan | 65 | 145 | +80 | +0.002206 |
| 3407 | DoS/DDoS | 86183 | 34759 | -51424 | -0.169005 |
| 3407 | BruteForce | 708 | 1419 | +711 | +0.051399 |
| 3407 | WebAttack | 164 | 165 | +1 | +0.000472 |
| 3407 | Normal | 3475 | 396 | -3079 | -0.008855 |

Conservation (Σ per-class net = accuracy Δ × n): **True** across all pairs/seeds/scopes.

## Attack direction by seed × fold

| pair | seed | fold | only A correct (attack) | only B correct (attack) | net (A−B) | favored |
|---|---|---|---:|---:|---:|---|
| G1-vs-G1_no_service | 42 | fold_a | 8482 | 4110 | +4372 | G1 |
| G1-vs-G1_no_service | 42 | fold_b | 8638 | 11682 | -3044 | G1_no_service |
| G1-vs-G1_no_service | 2027 | fold_a | 321 | 4219 | -3898 | G1_no_service |
| G1-vs-G1_no_service | 2027 | fold_b | 80430 | 2868 | +77562 | G1 |
| G1-vs-G1_no_service | 3407 | fold_a | 2299 | 1368 | +931 | G1 |
| G1-vs-G1_no_service | 3407 | fold_b | 84821 | 35120 | +49701 | G1 |
| G1_no_service-vs-G1_no_graph | 42 | fold_a | 1177 | 8248 | -7071 | G1_no_graph |
| G1_no_service-vs-G1_no_graph | 42 | fold_b | 6777 | 6397 | +380 | G1_no_service |
| G1_no_service-vs-G1_no_graph | 2027 | fold_a | 788 | 6887 | -6099 | G1_no_graph |
| G1_no_service-vs-G1_no_graph | 2027 | fold_b | 4715 | 72569 | -67854 | G1_no_graph |
| G1_no_service-vs-G1_no_graph | 3407 | fold_a | 2505 | 2300 | +205 | G1_no_service |
| G1_no_service-vs-G1_no_graph | 3407 | fold_b | 7831 | 93393 | -85562 | G1_no_graph |
| G1-vs-G1_no_graph | 42 | fold_a | 2203 | 4902 | -2699 | G1_no_graph |
| G1-vs-G1_no_graph | 42 | fold_b | 9637 | 12301 | -2664 | G1_no_graph |
| G1-vs-G1_no_graph | 2027 | fold_a | 158 | 10155 | -9997 | G1_no_graph |
| G1-vs-G1_no_graph | 2027 | fold_b | 10323 | 615 | +9708 | G1 |
| G1-vs-G1_no_graph | 3407 | fold_a | 2970 | 1834 | +1136 | G1 |
| G1-vs-G1_no_graph | 3407 | fold_b | 7291 | 43152 | -35861 | G1_no_graph |

## Window concentration

| pair | seed | windows | A-favored | B-favored | top1 share Σ|net| | top3 | top10 | top1 share B-gain | top1 share A-gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G1-vs-G1_no_service | 42 | 301 | 156 | 46 | 0.332 | 0.498 | 0.684 | 0.693 | 0.223 |
| G1-vs-G1_no_service | 2027 | 301 | 53 | 195 | 0.056 | 0.150 | 0.462 | 0.029 | 0.062 |
| G1-vs-G1_no_service | 3407 | 301 | 170 | 74 | 0.128 | 0.311 | 0.607 | 0.188 | 0.178 |
| G1_no_service-vs-G1_no_graph | 42 | 301 | 135 | 107 | 0.176 | 0.297 | 0.529 | 0.263 | 0.070 |
| G1_no_service-vs-G1_no_graph | 2027 | 301 | 188 | 85 | 0.059 | 0.159 | 0.489 | 0.062 | 0.039 |
| G1_no_service-vs-G1_no_graph | 3407 | 301 | 125 | 130 | 0.159 | 0.381 | 0.726 | 0.171 | 0.088 |
| G1-vs-G1_no_graph | 42 | 301 | 194 | 50 | 0.355 | 0.416 | 0.571 | 0.632 | 0.051 |
| G1-vs-G1_no_graph | 2027 | 301 | 111 | 133 | 0.042 | 0.114 | 0.326 | 0.061 | 0.064 |
| G1-vs-G1_no_graph | 3407 | 301 | 153 | 122 | 0.123 | 0.242 | 0.537 | 0.140 | 0.062 |

Same-window sign agreement across all 3 seeds:

| pair | windows all-3 same sign | share Σ|net| | all-3 A-favored | all-3 B-favored |
|---|---:|---:|---:|---:|
| G1-vs-G1_no_service | 36/301 | 0.362 | 26 | 10 |
| G1_no_service-vs-G1_no_graph | 61/301 | 0.051 | 42 | 19 |
| G1-vs-G1_no_graph | 77/301 | 0.136 | 59 | 18 |

Top |net| windows (per pair, top 3 per seed):

| pair | seed | fold | window | n | n_attack | only A | only B | net A−B |
|---|---|---|---|---:|---:|---:|---:|---:|
| G1-vs-G1_no_service | 42 | fold_b | Wed|2017-07-05 11:00:00 | 13127 | 11754 | 1 | 11064 | -11063 |
| G1-vs-G1_no_service | 42 | fold_a | FriPortScan|2017-07-07 14:53:00 | 4618 | 3953 | 3941 | 0 | +3941 |
| G1-vs-G1_no_service | 42 | fold_b | FriDDoS|2017-07-07 15:57:00 | 9765 | 7524 | 1587 | 0 | +1587 |
| G1-vs-G1_no_service | 2027 | fold_b | FriDDoS|2017-07-07 16:15:00 | 10135 | 6991 | 5894 | 0 | +5894 |
| G1-vs-G1_no_service | 2027 | fold_b | FriDDoS|2017-07-07 16:14:00 | 9996 | 6868 | 5047 | 0 | +5047 |
| G1-vs-G1_no_service | 2027 | fold_b | FriDDoS|2017-07-07 16:01:00 | 9359 | 6852 | 4797 | 0 | +4797 |
| G1-vs-G1_no_service | 3407 | fold_b | Wed|2017-07-05 10:59:00 | 19499 | 17868 | 16164 | 0 | +16164 |
| G1-vs-G1_no_service | 3407 | fold_b | Wed|2017-07-05 10:56:00 | 14605 | 12699 | 12231 | 0 | +12231 |
| G1-vs-G1_no_service | 3407 | fold_b | Wed|2017-07-05 10:47:00 | 12319 | 11481 | 10856 | 1 | +10855 |
| G1_no_service-vs-G1_no_graph | 42 | fold_a | FriPortScan|2017-07-07 14:53:00 | 4618 | 3953 | 8 | 3941 | -3933 |
| G1_no_service-vs-G1_no_graph | 42 | fold_b | FriDDoS|2017-07-07 15:57:00 | 9765 | 7524 | 9 | 1585 | -1576 |
| G1_no_service-vs-G1_no_graph | 42 | fold_b | FriDDoS|2017-07-07 15:58:00 | 9580 | 6644 | 0 | 1126 | -1126 |
| G1_no_service-vs-G1_no_graph | 2027 | fold_b | FriDDoS|2017-07-07 16:15:00 | 10135 | 6991 | 2 | 5888 | -5886 |
| G1_no_service-vs-G1_no_graph | 2027 | fold_b | FriDDoS|2017-07-07 16:14:00 | 9996 | 6868 | 0 | 5045 | -5045 |
| G1_no_service-vs-G1_no_graph | 2027 | fold_b | FriDDoS|2017-07-07 16:01:00 | 9359 | 6852 | 12 | 4791 | -4779 |
| G1_no_service-vs-G1_no_graph | 3407 | fold_b | Wed|2017-07-05 10:59:00 | 19499 | 17868 | 0 | 16760 | -16760 |
| G1_no_service-vs-G1_no_graph | 3407 | fold_b | Wed|2017-07-05 10:56:00 | 14605 | 12699 | 0 | 12642 | -12642 |
| G1_no_service-vs-G1_no_graph | 3407 | fold_b | Wed|2017-07-05 10:47:00 | 12319 | 11481 | 16 | 10844 | -10828 |
| G1-vs-G1_no_graph | 42 | fold_b | Wed|2017-07-05 11:00:00 | 13127 | 11754 | 16 | 10915 | -10899 |
| G1-vs-G1_no_graph | 42 | fold_b | FriDDoS|2017-07-07 15:56:00 | 2988 | 1990 | 0 | 1111 | -1111 |
| G1-vs-G1_no_graph | 42 | fold_a | Wed|2017-07-05 10:34:00 | 1923 | 1036 | 18 | 799 | -781 |
| G1-vs-G1_no_graph | 2027 | fold_b | Wed|2017-07-05 11:13:00 | 3450 | 2729 | 895 | 0 | +895 |
| G1-vs-G1_no_graph | 2027 | fold_a | Wed|2017-07-05 10:34:00 | 1923 | 1036 | 11 | 800 | -789 |
| G1-vs-G1_no_graph | 2027 | fold_b | Wed|2017-07-05 10:48:00 | 14063 | 13519 | 751 | 0 | +751 |
| G1-vs-G1_no_graph | 3407 | fold_b | FriDDoS|2017-07-07 15:57:00 | 9765 | 7524 | 517 | 6348 | -5831 |
| G1-vs-G1_no_graph | 3407 | fold_b | FriDDoS|2017-07-07 15:58:00 | 9580 | 6644 | 343 | 3606 | -3263 |
| G1-vs-G1_no_graph | 3407 | fold_b | FriDDoS|2017-07-07 16:01:00 | 9359 | 6852 | 378 | 2752 | -2374 |

## Highlight folds / classes

| subgroup | n | G1 recall | no_service recall | no_graph recall | G1 vs NS only G1 / only NS | G1 vs NG only G1 / only NG |
|---|---:|---:|---:|---:|---|---|
| 2027/A FTP | 7936 | 0.0931 | 0.5282 | 0.8606 | 0 / 3453 | 0 / 6091 |
| 3407/B DoS | 292989 | 0.8544 | 0.6800 | 0.9668 | 84751 / 33671 | 7084 / 40008 |
| 42/B SSH | 5897 | 0.1753 | 0.1582 | 0.1479 | 281 / 180 | 366 / 204 |
| 2027/B SSH | 5897 | 0.2333 | 0.6917 | 0.2037 | 0 / 2703 | 691 / 516 |
| 3407/B SSH | 5897 | 0.0649 | 0.3046 | 0.5959 | 6 / 1419 | 1 / 3132 |
| 42/B DoS | 292989 | 0.9502 | 0.9608 | 0.9605 | 8325 / 11432 | 9024 / 12054 |
| 2027/A DoS | 11286 | 0.0213 | 0.0418 | 0.3593 | 239 / 471 | 60 / 3875 |
| 3407/B DoS->Scan | 292989 | 0.8544 | 0.6800 | 0.9668 | 84751 / 33671 | 7084 / 40008 |

### 3407/B DoS→Scan detailed (y = DoS/DDoS, fold_b, seed 3407)

- n = 292989; G1: correct 250324, →Scan 37669, →BruteForce 0, →Normal 4996
- G1_no_service: correct 199244, →Scan 1, →BruteForce 49777, →Normal 43931
- G1_no_graph: correct 283248, →Scan 8076, →BruteForce 52, →Normal 1613

So removing the service path eliminates the 3407/B DoS→Scan confusion (37,669 → 1) but creates large DoS→BruteForce (49,777) and DoS→Normal (43,931) errors; DoS recall falls from 0.854 to 0.680.

### 2027/A FTP (y = FTP-Patator, fold_a, seed 2027)

- n = 7936; correct G1 739, G1_no_service 4192, G1_no_graph 6830; recall 0.0931 / 0.5282 / 0.8606.
- G1 vs no_service: only G1 0, only no_service 3453; G1 vs no_graph: only G1 0, only no_graph 6091.

### B SSH recall by seed (fold_b)

- seed 42: G1 0.1753, G1_no_service 0.1582, G1_no_graph 0.1479 (n=5897).
- seed 2027: G1 0.2333, G1_no_service 0.6917, G1_no_graph 0.2037 (n=5897).
- seed 3407: G1 0.0649, G1_no_service 0.3046, G1_no_graph 0.5959 (n=5897).

## ROC diagnostics (development-set, validation labels; not deployment thresholds)

| fold | cap | G1 mean recall | G1_no_service mean recall | G1_no_graph mean recall | G1−NS per-seed | NG−NS per-seed |
|---|---:|---:|---:|---:|---|---|
| fold_a | 0.1% | 73.61% | 67.20% | 76.42% | 42:+0.0986 / 2027:+0.0032 / 3407:+0.0903 | 42:+0.0903 / 2027:+0.1334 / 3407:+0.0527 |
| fold_a | 0.5% | 76.23% | 80.31% | 78.58% | 42:+0.0959 / 2027:-0.2506 / 3407:+0.0325 | 42:+0.0828 / 2027:-0.1232 / 3407:-0.0115 |
| fold_a | 1.0% | 78.07% | 83.93% | 80.10% | 42:+0.0873 / 2027:-0.2655 / 3407:+0.0023 | 42:+0.0595 / 2027:-0.1394 / 3407:-0.0349 |
| fold_b | 0.1% | 97.08% | 88.28% | 93.50% | 42:-0.0091 / 2027:+0.0618 / 3407:+0.2115 | 42:-0.0840 / 2027:+0.0347 / 3407:+0.2059 |
| fold_b | 0.5% | 98.07% | 93.35% | 99.28% | 42:-0.0010 / 2027:+0.0414 / 3407:+0.1010 | 42:+0.0062 / 2027:+0.0467 / 3407:+0.1250 |
| fold_b | 1.0% | 98.23% | 94.11% | 99.45% | 42:+0.0000 / 2027:+0.0391 / 3407:+0.0845 | 42:+0.0090 / 2027:+0.0438 / 3407:+0.1072 |

ROC direction detail in `roc_direction_by_fold_cap.csv`; our 120A-convention G1/no_graph rows reproduce `results/audit_120/roc.csv` exactly: **True** (36/36 per-seed/fold/cap rows).

**Estimator note.** The core `m4b_no_service_roc_diagnostics.csv` uses a quantile-threshold rule (`thr = quantile(1-p_Normal[normal], 1-cap)`, `recall = mean((1-p_Normal)[attack] > thr)`), whereas 120A uses tie-preserving empirical cuts (`p_Normal < sorted_normal[floor(n_normal*cap)]`). The two estimators differ on 13/54 cells (max |Δ recall| = 3.25e-04); the table above and the G3 evidence use the 120A convention for all three arms so G1/no_graph remain exactly comparable to 120A. Core outputs are untouched. See `roc_core_quantile_vs_120a.json` for the cell-level differences.

## Interpretation (evidence, not a gate result)

- **G1 vs G1_no_service (primary):** removing the service path lowers accuracy in 3/3 seeds, Macro-F1 in 3/3, raises normal FP in 3/3 and type confusion in 3/3; anomaly recall is mixed (no_service higher in 2 seeds, lower in 1). No_service improves specific class recalls (2027/A FTP 0.093→0.528; B SSH 2027 0.233→0.692 and 3407 0.065→0.305) and eliminates 3407/B DoS→Scan, but creates larger DoS→BruteForce/Normal errors. Net service-path effect is negative overall.
- **G1 vs G1_no_graph (reference, 120B):** G1 has lower normal FP and lower anomaly recall in all 3 seeds; Macro-F1 mean +0.018157 only seed 42 positive; G1_no_graph has higher accuracy in 2/3 seeds. Both error directions appear in 6/6 seed×fold cells; the attack net direction flips across folds/seeds and is window-concentrated.
- **G1_no_service vs G1_no_graph (auxiliary):** host-only graph messages do not substitute for flow-only; see table above for direction.
- **No oracle is an achievable gain.** only_X_correct counts are post-hoc; same-weight masking (Phase 1) shows removing the graph branch from trained G1 destroys normal-flow specificity (normal FP 16.26%), so a gate's achievable performance is unknown and must be tested as a separately trained, pre-registered model.

Full per-class, per-seed/fold, window, three-way and verification tables are in this directory; `summary.json` holds machine-readable aggregates.

## Files

- `error_decomposition_pairs.csv`, `sign_repeat_matrix_by_pair.csv`, `attack_direction_by_pair.csv`
- `three_way_patterns.csv`, `net_class_changes_by_pair.csv`, `net_class_conservation_by_pair.csv`
- `window_contribution_phase2.csv`, `window_concentration_phase2.json`, `top_windows_phase2.csv`
- `highlights_phase2.csv`, `highlights_subgroups_phase2.csv`, `per_fold_min_recall_phase2.csv`
- `metrics_by_arm_seed_scope.csv`, `metrics_mean_over_seeds.csv`, `roc_120a_convention.csv`, `roc_summary_phase2.csv`, `roc_direction_by_fold_cap.csv`, `roc_core_quantile_vs_120a.json`, `roc_core_quantile_vs_120a_cells.csv`
- `verification.json`, `summary.json`, `manifest.json`, `checksums.txt`
