# M4 preflight scoring verification (114C §2.3)

Generated 2026-12-30 16:11:57 CST · run `m4_preflight_20261230_1608` · all files under `results/p2/m4_preflight_20261230_1608/scoring/`

**Scope**: 114C §2.3 scoring comparability only. No training, no model re-inference, no change to frozen M3/config/protocol/prepared/results, no git commit. Scripts here are newly written and do not import 114B code.

**Method**: independent reconstruction from the five raw TrafficLabelling CSVs + frozen fold table + label mapping + duplicate table + saved OOF/per-run parquet; 114B extended outputs reused only after denominator/identity/hash checks. All raw-derived quantities are conditional on the documented minutes-start clock interpretation and frozen 1,481-minute grid.

## 0. Check summary

| Check | Result |
|---|---|
| Extended denominator 1,820,455 / original 704,192 / extra 1,116,263 | PASS |
| 25 duplicate copies / 11 out-of-scope labels | PASS |
| Raw 704,192 keys vs prepared OOF manifest (fold/y/avail_window/activity) | PASS: 0 mismatches |
| 148,278 groups (67,696 / 80,582), largest 17,868, mixed-truth 0 | PASS |
| Five-config group-equal Macro-F1 vs 114B diagnose.txt | PASS: 0 mismatches |
| 45 OOF parquet SHA256 vs M3 checksums; per-run vs OOF equality | PASS: 0 bad hashes, max prob diff 0.0 |
| 30 checkpoints used by 114B vs M3 checksums | PASS: 0 bad hashes |
| Main table (all 15 candidates) vs M3 analysis/selection/summary | PASS: max abs diff 2.3e-16 |
| Extended table identities, original rows, diagnose/full.txt | PASS |
| 114B report table cells vs its own CSVs | **1 discrepancy: C2 extended Scan 56.99% vs 65.64%** |

## 1. Extended denominator: independently rebuilt from raw rows

**Exact definition used**: take the five raw files mapped to `configs/p2/m3_folds.csv` sessions (`FriDDoS`, `FriPortScan`, `ThuAM`, `Tue`, `Wed`; 1,481 target windows). For each CSV row with the original 1-based CSV line number (`record = index+2` after pandas read) and a non-null `Timestamp`: parse `dd/mm/YYYY HH:MM`; if the timestamp is earlier than the session's first target window, add 12 hours; compute `end = b + max(0, floor((max(0, Flow Duration) - 1) / 60,000,000)) minutes`; keep rows where start and end fall in the same contiguous fold segment (this is the available context set). Map stripped label via `label_mapping.csv` (`DDoS`/`DoS` -> `DoS/DDoS`); keep the five classes `Normal, Scan, DoS/DDoS, BruteForce, WebAttack`; drop non-canonical duplicate copies from `duplicate_groups.csv`; exclude rows outside the five classes. The original 704,192 OOF rows are the subset whose `(session, record)` is in `prepared/oof_manifest.csv.gz`.

Result: **1,820,491 valid context records - 11 out-of-scope - 25 duplicate copies = 1,820,455 available five-class flows**. Original = 704,192; additional = 1,116,263; original+additional = 1,820,455. Old rows not in available = 0.

The remaining three raw files (Monday, Thursday Afternoon Infiltration, Friday Morning) are not in the frozen 1,481-minute fold table and contribute no rows. The 11 out-of-scope and 25 duplicate rows are disjoint (1,820,491 - 11 - 25 = 1,820,455).
**Class counts (exact)**:

| class | original | additional | extended total | original share of extended support | % of extra rows |
|---|---:|---:|---:|---:|---:|
| Normal | 347,698 | 917,125 | 1,264,823 | 27.49% | 82.16% |
| Scan | 36,269 | 122,661 | 158,930 | 22.82% | 10.99% |
| DoS/DDoS | 304,275 | 76,412 | 380,687 | 79.93% | 6.85% |
| BruteForce | 13,833 | 2 | 13,835 | 99.99% | 0.00% |
| WebAttack | 2,117 | 63 | 2,180 | 97.11% | 0.01% |
| ALL | 704,192 | 1,116,263 | 1,820,455 | 38.68% | 100.00% |

The extra set is 82.16% Normal by count, but supplies 77.18% of extended Scan support and 20.07% of extended DoS support; BruteForce/WebAttack are almost entirely original (only 2 / 63 extra flows). Extra BruteForce split: fold_a 1 (FTP-Patator), fold_b 1 (SSH-Patator).

**Fold totals**: original fold_a 227,699 / fold_b 476,493; additional fold_a 320,068 / fold_b 796,195; available fold_a 547,767 / fold_b 1,272,688.

**Fold x class counts**:

| class | original a | original b | extra a | extra b | available a | available b |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 181,904 | 165,794 | 197,378 | 719,747 | 379,282 | 885,541 |
| Scan | 25,099 | 11,170 | 122,659 | 2 | 147,758 | 11,172 |
| DoS/DDoS | 11,286 | 292,989 | 4 | 76,408 | 11,290 | 369,397 |
| BruteForce | 7,936 | 5,897 | 1 | 1 | 7,937 | 5,898 |
| WebAttack | 1,474 | 643 | 26 | 37 | 1,500 | 680 |

**Per-session / per-file breakdown**:

| session (file) | raw CSV rows | rows with timestamp | valid context | out-of-scope | dup copies | available | original | extra | available a/b | extra a/b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| FriDDoS (`Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`) | 225,745 | 225,745 | 225,745 | 0 | 2 | 225,743 | 180,115 | 45,628 | 0/225,743 | 0/45,628 |
| FriPortScan (`Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`) | 286,467 | 286,467 | 285,958 | 0 | 1 | 285,957 | 51,647 | 234,310 | 247,556/38,401 | 213,003/21,307 |
| ThuAM (`Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`) | 458,968 | 170,366 | 170,318 | 0 | 1 | 170,317 | 58,082 | 112,235 | 62,285/108,032 | 18,954/93,281 |
| Tue (`Tuesday-WorkingHours.pcap_ISCX.csv`) | 445,909 | 445,909 | 445,880 | 0 | 4 | 445,876 | 164,192 | 281,684 | 116,251/329,625 | 25,274/256,410 |
| Wed (`Wednesday-workingHours.pcap_ISCX.csv`) | 692,703 | 692,703 | 692,590 | 11 | 17 | 692,562 | 250,156 | 442,406 | 121,675/570,887 | 62,837/379,569 |

Out-of-scope: 11 rows, all `Heartbleed`, Wed fold_b. Duplicate copies: 25 (14 exact-duplicate groups, 0 label conflicts); by session: FriDDoS 2, FriPortScan 1, ThuAM 1, Tue 4, Wed 17 (16 Normal + 1 DoS Hulk); by fold: fold_a 1, fold_b 24.

**Raw vs manifest**: for all 704,192 OOF rows, raw-derived fold, y, availability window and activity match `oof_manifest.csv.gz` exactly (0 mismatches); all manifest keys are in the available set. 114B `full.txt` per-session `(available, original)` counts match exactly (5/5). **Conclusion: 114B's extended denominator, overlap, class counts, duplicate/out-of-scope handling and per-session counts are confirmed; no denominator/definition discrepancy.**

## 2. Communication groups (independent grouping from raw keys)

**Definition**: directed group key = (target window, source host, destination host, service key) on the 704,192 supervised OOF rows, where service key = `destination_port*256 + protocol`. Target window is the raw-derived floored availability minute, which equals the manifest `avail_window` for every row; grouping by `window_key`, by `avail_window`, and by manifest `target_order` all give the same 148,278 groups. No group spans folds or sessions.

| statistic | value |
|---|---|
| groups total | 148,278 |
| groups fold_a / fold_b | 67,696 / 80,582 |
| largest group | 17,868 flows (fold_b, DoS/DDoS, Wed|2017-07-05 10:59:00, 172.16.0.1 -> 192.168.10.50, svc 20486) |
| largest fold_a / fold_b | 1,037 / 17,868 |
| mixed-truth groups | 0 |
| group counts by class | Normal 139,991; Scan 8,013; DoS/DDoS 91; BruteForce 125; WebAttack 58 |
| flow counts by class | Normal 347,698; Scan 36,269; DoS/DDoS 304,275; BruteForce 13,833; WebAttack 2,117 |
| group size | min 1, median 1, mean 4.749, p95 5, p99 21, max 17,868 |
| size histogram | 1: 112,847; 2-5: 29,145; 6-20: 4,767; 21-100: 895; 101-1,000: 579; >1,000: 45 |

Mean flows per group: Normal 2.48, Scan 4.53, DoS/DDoS 3,343.7, BruteForce 110.7, WebAttack 36.5. Normal groups are 94.41% of all groups but only 49.37% of flows; DoS groups are 0.061% of groups but 43.21% of flows. This is why group-equal Macro-F1 is a different question, not a corrected flow-level score.

**Group-equal Macro-F1 (each group total weight 1, same 704,192 rows; 3-seed mean; match to 114B `diagnose.txt` exact)**:

| candidate | group-equal Macro-F1 (mean) | per-seed 42 / 2027 / 3407 | multi-pred groups / all-correct range |
|---|---:|---|---|
| C4-zero-service-attrs | 0.68884 | 0.72341 / 0.77547 / 0.56764 | 0 in all fold-seed cells; all-correct 0.9015–0.9984 |
| C1-shuffle | 0.70822 | 0.72222 / 0.56763 / 0.83479 | 0 in all fold-seed cells; all-correct 0.9684–0.9988 |
| C2-activity-equal | 0.56402 | 0.70414 / 0.64416 / 0.34375 | 0 in all fold-seed cells; all-correct 0.7041–0.9980 |
| C0-GAT | 0.66633 | 0.70295 / 0.67290 / 0.62315 | 0 in all fold-seed cells; all-correct 0.9779–0.9988 |
| C0-MLP99 | 0.52989 | 0.56603 / 0.52097 / 0.50268 | fold_a [1022, 1210, 839], fold_b [153, 199, 291]; all-correct 0.6770–0.9967 |

Matches 114B report/diagnose: C1 0.7082, C4 0.6888, C0 GAT 0.6663, C2 0.5640, C0-MLP99 0.5299; per-seed values and 30 consistency lines reproduce exactly. Group stats (fold_a 227,699 nodes/67,696 groups/largest 1,037; fold_b 476,493/80,582/17,868; class group counts) reproduce `diagnose.txt` exactly.

Group consistency detail: C0-GAT, C4, C1, C2 have 0 groups with multiple predicted classes in every fold-seed cell; C0-MLP99 has fold_a 1,022/1,210/839 and fold_b 153/199/291 across seeds 42/2027/3407. Consistent-within-group does not mean correct: e.g. C2 seed 3407 fold_a all-correct rate 0.7041 with 0 multi-prediction groups.

## 3. Extended coverage table recheck (five configs, 1,820,455 rows)

Full per-seed and mean values: `comparability_extended.csv`. Original 704,192 rows of `coverage.csv`/`comparisons.csv` reproduce saved-prediction metrics exactly (max abs diff 1.1e-16); totals/classes/folds match the rebuilt denominator; all cross-scope identities hold (original+additional=all_valid for n, normal support, normal-FP, per-class supports, accuracy, recall; max diff 3.3e-16). `diagnose.txt` expanded-by-seed values and `full.txt` session counts match.

| candidate | orig Macro-F1 | ext Macro-F1 | delta (ext-orig) | orig Acc | ext Acc | orig normal-FP rate | ext normal-FP rate | ext Scan | ext DoS | ext BF | ext Web | per-seed ext Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C4-zero-service-attrs | 0.844029 | 0.745171 | -0.098858 | 89.17% | 91.13% | 0.853% | 1.766% | 82.41% | 72.60% | 53.75% | 80.41% | 0.5526 / 0.8833 / 0.7996 |
| C1-shuffle | 0.791005 | 0.739161 | -0.051844 | 71.37% | 84.36% | 0.405% | 0.702% | 89.79% | 32.71% | 79.05% | 79.66% | 0.6977 / 0.6760 / 0.8438 |
| C2-activity-equal | 0.810142 | 0.678627 | -0.131515 | 84.44% | 87.59% | 3.114% | 3.319% | 65.64% | 67.47% | 61.56% | 90.67% | 0.6377 / 0.8285 / 0.5697 |
| C0-GAT | 0.792089 | 0.638153 | -0.153936 | 77.81% | 84.89% | 0.122% | 0.490% | 64.43% | 46.09% | 50.81% | 89.16% | 0.6342 / 0.5860 / 0.6943 |
| C0-MLP99 | 0.731162 | 0.661187 | -0.069975 | 94.81% | 92.74% | 4.264% | 5.512% | 83.03% | 92.69% | 48.64% | 74.98% | 0.7022 / 0.6968 / 0.5846 |

Report table claims all check except one cell: C4 original accuracy 89.17% -> 91.13%, Macro-F1 drop 0.0989, normal-FP rate 0.853% -> 1.766%; C4-C1 mean gap 0.0530 -> 0.0060; C4 per-seed ext 0.5526/0.8833/0.7996 and C1 0.6977/0.6760/0.8438; C4 leads C1 in only one seed (2027); original list covers 38.68% of extended; extra BruteForce = 2; C4 has the highest extended mean among the five evaluated (other ten not extended-scored).

**Discrepancy (D1)**: 114B report §3 row C2 活动等权 reports extended Scan recall **56.99%**. `comparisons.csv` all_valid C2 Scan per-seed is 47.60% / 99.64% / 49.69% -> mean **65.64%**. 56.99% equals C2's **additional-only** Scan mean (35.47/99.78/35.71). All other 29 report-table cells match all_valid means. This is a single narrative cell; C2 Macro-F1 0.6786, other columns, the 1,820,455 denominator and rankings are unaffected. docs/115 should use 65.64% for all_valid (or label 56.99% as additional-only).

**Evidence boundary**: extended numbers are a same-source development sensitivity diagnostic only. Additional rows were available as context and their sessions were seen during early stopping; this is not independent validation, not a new environment, and **cannot replace the M3 pre-registered 704,192 main table, change the M3 winner/ranking, or be used for model selection without a new protocol and retraining**. Extra predictions are not saved anywhere; 30 frozen-model inferences were reused from 114B, not repeated. 30 checkpoint SHA256 and 114B artifact hashes match the frozen records, and the original segment is anchored exactly to saved predictions; additional-row values rest on 114B's inference outputs.

## 4. Comparability tables for docs/115

### 4.1 Main table (704,192 OOF; all 15 candidates in CSV; five 114B configs below)

Per fold x seed, DoS recall, FTP-Patator (fold_a) / SSH-Patator (fold_b) recall, normal-FP count and rate, and zero-recall flags. `normal FP` = Normal flows predicted as any attack; rate = count / fold Normal support (181,904 fold_a; 165,794 fold_b). Supports: fold_a DoS 11,286, BF 7,936 (FTP-Patator); fold_b DoS 292,989, BF 5,897 (SSH-Patator).

| candidate | seed | DoS a | DoS b | FTP a | SSH b | normal-FP a (rate) | normal-FP b (rate) | zero recall | OOF Macro-F1 |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| C4-zero-service-attrs | 42 | 0.0571 | 0.4502 | 0.8116 | 0.0499 | 232 (0.128%) | 141 (0.085%) | — | 0.7591 |
| C4-zero-service-attrs | 2027 | 0.0000 | 0.9886 | 0.9272 | 0.1240 | 365 (0.201%) | 95 (0.057%) | fold_a DoS | 0.9109 |
| C4-zero-service-attrs | 3407 | 0.2259 | 0.9874 | 0.9433 | 0.0000 | 7,854 (4.318%) | 214 (0.129%) | fold_b BF | 0.8620 |
| C1-shuffle | 42 | 0.1411 | 0.0195 | 0.4982 | 0.8516 | 695 (0.382%) | 98 (0.059%) | — | 0.6725 |
| C1-shuffle | 2027 | 0.2401 | 0.6031 | 0.8957 | 0.8199 | 2 (0.001%) | 3,340 (2.015%) | — | 0.8511 |
| C1-shuffle | 3407 | 0.1234 | 0.4652 | 0.9272 | 0.7685 | 4 (0.002%) | 85 (0.051%) | — | 0.8494 |
| C2-activity-equal | 42 | 0.0769 | 0.3384 | 0.9428 | 0.1260 | 1,167 (0.642%) | 138 (0.083%) | — | 0.7615 |
| C2-activity-equal | 2027 | 0.0000 | 0.8184 | 0.9443 | 0.2269 | 217 (0.119%) | 1,053 (0.635%) | fold_a DoS | 0.8737 |
| C2-activity-equal | 3407 | 0.6891 | 0.9932 | 1.0000 | 0.0945 | 28,570 (15.706%) | 1,342 (0.809%) | — | 0.7952 |
| C0-GAT | 42 | 0.0000 | 0.3897 | 0.5447 | 0.0132 | 486 (0.267%) | 15 (0.009%) | fold_a DoS | 0.7110 |
| C0-GAT | 2027 | 0.0571 | 0.9322 | 1.0000 | 0.1697 | 53 (0.029%) | 556 (0.335%) | — | 0.9107 |
| C0-GAT | 3407 | 0.0322 | 0.2894 | 0.9764 | 0.0000 | 37 (0.020%) | 129 (0.078%) | fold_b BF | 0.7546 |
| C0-MLP99 | 42 | 0.6566 | 0.9336 | 0.7761 | 0.0656 | 6,783 (3.729%) | 352 (0.212%) | — | 0.7291 |
| C0-MLP99 | 2027 | 0.6139 | 0.9836 | 0.7693 | 0.0733 | 23,699 (13.028%) | 571 (0.344%) | — | 0.7082 |
| C0-MLP99 | 3407 | 0.5906 | 0.9851 | 0.8639 | 0.0421 | 12,255 (6.737%) | 813 (0.490%) | — | 0.7562 |

Mean OOF (accounting for the per-fold asymmetry; 3 seeds):

| candidate | mean Macro-F1 | DoS recall | FTP a recall | SSH b recall | pooled BF recall | normal-FP mean count / rate | OOF zero-recall seeds (DoS/BF) |
|---|---:|---:|---:|---:|---:|---|---|
| C4-zero-service-attrs | 0.844029 | 0.7822 | 0.8940 | 0.0579 | 0.5376 | 2,967.0 / 0.853% | none / none |
| C1-shuffle | 0.791005 | 0.3554 | 0.7737 | 0.8134 | 0.7906 | 1,408.0 / 0.405% | none / none |
| C2-activity-equal | 0.810142 | 0.6996 | 0.9624 | 0.1491 | 0.6157 | 10,829.0 / 3.114% | none / none |
| C0-GAT | 0.792089 | 0.5183 | 0.8404 | 0.0610 | 0.5081 | 425.3 / 0.122% | none / none |
| C0-MLP99 | 0.731162 | 0.9546 | 0.8031 | 0.0603 | 0.4864 | 14,824.3 / 4.264% | none / none |

**Key reading**: pooled BF recall hides the SSH/FTP split. C4's pooled BF 0.5376 is FTP 0.8940 vs SSH 0.0579; C0-MLP99 0.4864 is FTP 0.8031 vs SSH 0.0603; C0-GAT 0.5081 is 0.8404 vs 0.0610; C2 0.6157 is 0.9624 vs 0.1491. Only C1-shuffle has strong SSH recall (0.8134, FTP 0.7737), at the cost of low DoS recall (0.3554). C4's DoS zero on fold_a seed 2027 is hidden in OOF DoS 0.7822 because fold_b carries 292,989 of 304,275 DoS flows. This split is the main reason not to read pooled BF/DoS alone.

**Per-fold zero-recall cells for the five configs** (all are complete misses, pred_count=0):

| candidate | seed | fold | class | support | TP | pred_count |
|---|---:|---|---|---:|---:|---:|
| C0-GAT | 42 | fold_a | DoS/DDoS | 11,286 | 0 | 0 |
| C0-GAT | 3407 | fold_b | BruteForce | 5,897 | 0 | 0 |
| C2-activity-equal | 2027 | fold_a | DoS/DDoS | 11,286 | 0 | 0 |
| C4-zero-service-attrs | 2027 | fold_a | DoS/DDoS | 11,286 | 0 | 0 |
| C4-zero-service-attrs | 3407 | fold_b | BruteForce | 5,897 | 0 | 0 |

C1-shuffle and C0-MLP99 have no fold-level zero-recall cell among DoS/BF/Scan/WebAttack/Normal. Across all 15 candidates: 47 candidate-seed-scope-class zero-recall rows = 39 fold-level + 8 OOF-level, all DoS/DDoS or BruteForce (no Scan/WebAttack/Normal zero recall anywhere). 25 of the 47 have non-zero predicted counts; `whole_class_miss` in M3 means recall==0, not pred_count==0 (see D2).

**Normal-FP verification**: for all 15 candidates x 3 seeds x 3 scopes (135 rows), our Normal-FP counts/rates equal `support_Normal - Normal_recall*support_Normal` and `1 - Normal_recall` from M3 class_miss_flags (0 mismatches); 114B original `normal_fp` rows also match exactly. All 15 candidates: `comparability_main.csv` (180 rows = 15 candidates x 3 seeds x {fold_a, fold_b, OOF} per-seed rows + mean rows), with support, accuracy, Macro-F1, worst-class recall, per-class recall/precision/TP/pred_count, zero-recall flags, normal-FP counts/rates, FTP/SSH recall, and seed zero counts. Per-seed count columns are exact integers when read from the per-seed rows; mean rows average per-seed counts (fractional values are seed means, not distinct-flow counts). **M3 cross-check**: per-seed-fold summary 90/90, class metrics 450/450, class-miss 675/675, DoS/BF analysis 90/90, selection means/zero seeds 15/15, summary aggregate 15/15 all match (max abs diff 2.3e-16).

### 4.2 Supplementary group table (`comparability_group.csv`)

148,278 groups equal weight; values above. Each group total weight 1, then weighted confusion -> Macro-F1. C1 0.70822 > C4 0.68884 > C0-GAT 0.66633 > C2 0.56402 > C0-MLP99 0.52989. This table is supplementary and answers a different (communication-group) question; it does not replace the flow-level M3 main table or change the champion. Do not interpret the 91 DoS groups as 91 independent events.

### 4.3 Extended table (`comparability_extended.csv`)

Five configs x 3 seeds + mean rows on 1,820,455 available five-class flows, marked `evidence_class = same-source development sensitivity diagnostic; NOT the M3 pre-registered main table; no independent validation; not for model ranking`. Per-seed values and all columns are in section 3; original reference columns and additional-only columns are included for transparency.

## 5. Discrepancies / clarifications vs 114B and M3

- **D1 (report_table_cell_inconsistency)** — 114B report §3 extended table, row 'C2 活动等权', column '扩展 Scan 召回'.  Reported: 56.99%; verified: 65.6411% (= 65.64% all_valid mean; per-seed 47.60%, 99.64%, 49.69%). Impact: One narrative table cell only. coverage.csv/comparisons.csv, the 1,820,455 denominator, C2 Macro-F1 (0.6786), other columns and all rankings are unaffected. docs/115 should use 65.64% for all_valid or explicitly label 56.99% as additional-only.
- **D2 (metric_label_nuance)** — M3 analysis class_miss_flags.csv / selection strict rule. M3's whole_class_miss flag equals (recall == 0), not (pred_count == 0). 47 of 675 candidate-seed-scope-class rows have recall 0; 25 of those have non-zero predicted counts (e.g. C4-service-bucket seed 3407 fold_a BF: pred_count=3,853, recall=0). Our zero-recall flags reproduce M3 exactly; main CSV also carries pred_count so the distinction is visible.  Impact: Wording only: read 'whole-class miss' as 'zero recall'. No numerical mismatch (all 675 rows match M3).
- **D3 (aggregation_boundary)** — M3 selection.json zero_recall_seeds_* vs per-fold reporting required by 114C §2.3. selection.json's zero-recall seed lists use OOF recall only. Among the five 114B configs, none has an OOF zero-recall seed, but five fold-level zero-recall cells exist: C4 (seed 2027 fold_a DoS; seed 3407 fold_b BF/SSH), C2 (seed 2027 fold_a DoS), C0-GAT (seed 42 fold_a DoS; seed 3407 fold_b BF/SSH). C1-shuffle and C0-MLP99 have none. Across all 15 candidates: 39 fold-level and 8 OOF-level zero-recall cells; all are DoS/DDoS or BruteForce.  Impact: Not an artifact mismatch (selection lists and our OOF zero seeds agree exactly). It means strict eligibility does not exclude fold-level zero recall; docs/115 should report the fold-level zeros, and M4 should keep the per-fold zero-recall report.
- **D4 (minor_narrative_arithmetic)** — 114B report §3: '原名单 15 组模型与种子各 704,192 条，共 10,562,880 个预测类别'. 10,562,880 = 15 x 704,192 (one seed per candidate); the full saved matrix is 15 candidates x 3 seeds x 704,192 = 31,688,640 OOF prediction classes, all verified here (45 OOF parquet files, per-run vs OOF equality, SHA256 match).  Impact: Wording/arithmetic only; no scoring effect.
- **D5 (interpretation_clarification)** — 114B report §3: '新增记录包括大量 Scan 和 DoS，不能简单解释为补入正常流'. The 1,116,263 extra rows are 82.16% Normal by count, but supply 72.51% of extended Normal support, 77.18% of extended Scan support and 20.07% of extended DoS support; they add only 2 BruteForce and 63 WebAttack flows. Saying they are 'not simply normal' is defensible for Scan/DoS coverage, but the count composition is mostly Normal (917,125).  Impact: Framing only; exact class/fold counts are in extended_verification.json and the class composition table.
- **D6 (interpretation_clarification)** — 114B report §4: group consistency 'C0 GAT 和 C4 每折每种子的同组预测类别均一致'. True, and C1-shuffle and C2-activity-equal also have 0 groups with multiple predicted classes in all 30 fold-seed cells. C0-MLP99 has 1,022/1,210/839 (fold_a seeds 42/2027/3407) and 153/199/291 (fold_b), with same-group all-correct rates 0.677-0.997. Group consistency is not unique to GAT/C4, and consistent-within-group does not imply correct (e.g. C2 seed 3407 fold_a all-correct rate 0.7041 with 0 multi-prediction groups).  Impact: No numerical error; add C1/C2 to the statement and avoid implying consistency implies correctness.

No discrepancy was found in the 1,820,455 denominator, class/fold/session counts, 25 duplicate copies, 11 out-of-scope labels, 704,192 original rows, 148,278 groups, group-equal five-config means, or per-seed extended values. **The only 114B numeric inconsistency is the C2 Scan narrative cell (D1).**

## 6. What these tables can and cannot support

**Can support**
- Pre-registered M3 reproducibility on 704,192 OOF flows: per-fold x seed DoS, FTP-Patator/SSH-Patator, normal-FP counts/rates and zero recall; C4 remains the M3 strict winner under the original protocol (mean OOF Macro-F1 0.8440; C2 0.8101; C0-GAT 0.7921; C1 0.7910; C0-MLP99 0.7312 among top five).
- A sharper limitation statement: C4's pooled BF 0.5376 hides SSH-Patator recall 0.0579 (FTP 0.8940); C4 has fold-level zero recall for DoS (seed 2027 fold_a) and BF/SSH (seed 3407 fold_b); C0-GAT likewise; C2 has fold_a DoS zero seed 2027.
- Supplementary group sensitivity: C1 leads on group-equal Macro-F1 (0.7082) vs C4 (0.6888); this is a different weighting of the same 704,192 rows and is consistent with 114B.
- Same-source extended coverage sensitivity among the five evaluated configs; C4 extended mean highest (0.7452), C1 0.7392; C4 only one seed ahead; C4-C1 gap shrinks from 0.0530 to 0.0060; accuracy can move opposite to Macro-F1 (C4 89.17%->91.13% while Macro-F1 drops 0.0989; MLP99 accuracy 94.81%->92.74%).

**Cannot support**
- Any claim that extended scores are independent validation/generalization or a replacement pre-registered main table; any change of M3 winner/ranking/thresholds/weights from extended or group-equal scores. M4 retains all seeds.
- Any claim that C4 improved SSH-Patator detection, or that extended coverage tests SSH migration: only 1 extra SSH-Patator (fold_b) and 1 extra FTP-Patator (fold_a) flow; extended BF recall is essentially unchanged (C4 0.5376 -> 0.5375; C1 0.7906 -> 0.7905).
- Within-group normal/anomaly discrimination: mixed-truth groups = 0; all groups are label-pure in these data. C0-MLP99 is the only one of the five with within-group prediction variation; the other four are group-consistent, which is not evidence of correctness.
- Event-level or operational claims from groups or normal-FP counts: groups are not independent events; normal-FP count/rate is per OOF flow, not per hour; cannot convert to production false-alarm rate.
- Claims about the other ten candidates on the extended set (not extended-scored); extended C4 highest is only among the five.
- Full independence from 114B for additional-row predictions (not saved; 30 inferences not repeated, per instruction) or from the minutes-start clock interpretation.

## 7. Reproducibility

Run from project root with `.venv/bin/python`:

```bash
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/verify_raw_scoring.py
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/verify_groups.py
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/build_comparability.py
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/assemble_report.py
```

Observed wall times: verify_raw_scoring.py 5.7 s; verify_groups.py 19.4 s; build_comparability.py 3.2 s (assemble_report.py is the final writer). No model inference; no training; all writes under this directory.

**Deliverables**: `scoring_verification.json`, `scoring_verification.md`, `comparability_main.csv`, `comparability_group.csv`, `comparability_extended.csv`, plus scripts `verify_raw_scoring.py`, `verify_groups.py`, `build_comparability.py`, `assemble_report.py`; intermediate evidence `extended_verification.json`, `groups_verification.json`, `tables_verification.json`, `raw_old_rows.parquet`, `group_assign.parquet`.

**Frozen provenance checks**: 45 OOF prediction parquet SHA256 = M3 `checksums.txt`; 30 checkpoint SHA256 = M3 `checksums.txt`; 114B coverage/comparisons/diagnose/full/report/script hashes = 114B `checksums.txt`; inputs/outputs hashes in `scoring_verification.json` (`inputs`, `raw_inputs`, `outputs`).

**Open limitation**: extended additional-row predictions are not persisted in the workspace; only aggregate outputs from 114B exist. We did not repeat the 30 inferences (explicitly waived by 114C and lead). Any request to independently reproduce the extended additional-row metrics would require re-running inference with the frozen checkpoints, which was out of this scope.

