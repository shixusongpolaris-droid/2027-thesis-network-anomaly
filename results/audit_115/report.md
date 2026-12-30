# Independent audit 115 — 114C M4 preflight and docs/115

Audit directory: `results/audit_115/` (exclusive write scope; the auditor edited nothing outside it).
Auditor: independent verifier `p2-verifier` (delegated by lead), 2026-12-30.
Inputs: `results/p2/m4_preflight_20261230_1608/` (clock/, input/, scoring/, existing_checks/, manifest.json, RUN_COMMANDS.md), five raw TrafficLabelling CSVs, frozen M3 run `results/p2/m3_20261230_1400`, `configs/p2/m4_preflight/`, `scripts/p2/m4_preflight/`, `results/audit_113a/`, `../毕设独立复核-114B/`, and `docs/115-M4开跑核验.md`.

## 0. Verdict

**PASS on all substantive checks; one non-blocking evidence-narrative WARN.**

```
.venv/bin/python -B results/audit_115/verify.py     # exit 0
```

reported **34 PASS, 0 FAIL, 0 INFO, 1 WARN** (elapsed **20.0 s**). The conclusion in docs/115 — **限范围推进** (only M4-A six development runs after GPT review; seed 42 two folds first, then four; M4-B not started and budget deferred; maximum 0 training runs this round) — is supported by independent recomputation. The single WARN is a minor narrative inconsistency in `clock/clock_evidence.md` (its "official" Hulk/GoldenEye boundaries were set equal to the label ranges, giving "0/0 exact", whereas docs/115 cites the UNB times 10:43–11:00 / 11:10–11:23, giving +0/+7 and 0/−4 min). It does not affect hour-band consistency, the clock conclusion, any count, or docs/115's own table (which uses the correct UNB times).

| item | SHA-256 |
|---|---|
| docs/115 `docs/115-M4开跑核验.md` (21,658 bytes, 12 local links / 0 broken) | `c087de35d072f77d48928ce77bcbe6c6e08bc4504d71643cad000cf2fa655ee8` |
| preflight `manifest.json` | `c3fef29e1800faa6c01bb6878ec9b1f842dd2dfc6135190fe49b32d3d7457d19` |
| preflight `RUN_COMMANDS.md` | `62e4e025460cab794d8814cb367f6780b0b621a96749a2c97c9a766d5530aafd` |
| M3 run `checksums.txt` | `8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51` |
| frozen `scripts/p2/m3_train.py` | `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` |

This audit is not a training GO. It verifies the preflight evidence and docs/115 only; M4-B, VM, long runs, full retraining and M5 remain unstarted.

## 1. Method and independence

`verify.py` does not trust the preflight scripts' derived numbers. It independently:

- reads the five raw CSVs (encoding latin-1 for ThuAM) and recomputes timestamp facts, the `hour<6 +12h` rule, the 1,481-minute grid equality, the 735 shifted windows, old 99 vs extra 636, per-session/fold breakdown, target vs context classification, OOF-row attribution, context-before/after-target counts, corrected label periods and schedule deviations, auxiliary same-source files, PCAP inventory, and the 71,303 streak>60 rows (by inverting the frozen z-score/log1p transform of prepared val-graph temporal columns 5/12/20);
- reads both frozen prepared fold pickles and checks the 301-window sets, 602 fold-window graphs, 99-dim flow construction, labels/supervision/keys, 4-relation edges, service/host structure, zeroed service_x rule, OOF alignment (704,192 keys) and supports;
- independently recomputes all 48 shuffle/fixed epoch plans with `np.random.RandomState(seed*100000+epoch).permutation(n)` and compares against `order_plans.csv`;
- reads `negative_tests.json` and verifies the six expected/actual exits, error substrings, in-memory flag and before/after frozen snapshot;
- rebuilds the extended denominator and communication groups from raw CSV rows + frozen fold table + duplicate table + label mapping;
- reads all 45 OOF parquet files and recomputes the 180-row main table (per-seed fold/OOF + means), normal-FP counts/rates, FTP/SSH recall, zero-recall flags; recomputes group-equal OOF Macro-F1 for the five configs from independently built groups; checks the 20-row extended table against 114B files and recomputes its original segment; parses the 30-cell 114B report table to confirm the D1 discrepancy;
- checks frozen M3 hashes, 449 checksums, 45 OOF and 18 weights and 30 checkpoints against the M3 checksums, and verifies no M4 training directory exists;
- checks docs/115 hash, links, numbers, claims, boundaries, table spot-checks and timing sums.

Not re-executed independently: the preflight scripts' own negative-test injections (evidence JSON + before/after hash snapshot inspected; scripts would write into the evidence directory); the 30-weight 114B inference (reused read-only, 30 checkpoint hashes verified); and the feature-delta of the 221 context-history windows (114B `timeline.py` recomputed history under the same clock assumption).

## 2. Clock evidence (independent checks)

Raw reads: 5 files, **2,109,792 rows**, **1,821,190 non-null timestamps**, 288,602 blank rows, **1,481 unique minutes**; minute precision, no seconds. Corrected ranges: Tue 08:53–17:00, Wed 08:42–17:10, ThuAM 08:59–12:59, FriPortScan 13:00–15:29, FriDDoS 15:30–17:02. Shifted windows 241/251/0/150/93 = 735; all in the strict grid; `time_map.csv` 284 windows = `scored=True` 284; 99 shifted in time_map; extra **636**.

| session | fold | extra | target | context | extra OOF | old-99 OOF |
|---|---|---:|---:|---:|---:|---:|
| Tue | fold_b | 178 | 1 | 177 | 45 | 73,170 |
| Wed | fold_b | 251 | 0 | 251 | 0 | 0 |
| FriPortScan | fold_a | 111 | 4 | 107 | 304 | 34,249 |
| FriPortScan | fold_b | 24 | 0 | 24 | 0 | 17,094 |
| FriDDoS | fold_b | 72 | 1 | 71 | 120 | 179,995 |
| **total** | | **636** | **6** | **630** | **469** | **304,508** |

- 636/636 extra windows have `scored=False`; 6 target windows (Tue 15:12; FriPortScan 13:58, 14:52, 14:54, 15:24; FriDDoS 16:17) carry **469** OOF rows (fold_a 304 / fold_b 165), equal to their supervised-node counts; 630 context windows carry 0 OOF rows.
- OOF impact: old 99 windows **304,508** rows (43.2422%); extra 636 only **469** rows (0.0666%); all shifted **304,977** rows; unshifted 399,215.
- 630 context windows: **221** lie before a later target in the same session/fold (candidate history input); **409** lie after the last target (Tue 108, Wed 251, FriPortScan 5, FriDDoS 45; cannot enter target-graph history under fold/session reset). The broad statement "all 636 affect downstream history" would be wrong; docs/115 states the narrowed count.
- Label periods (corrected): Tue FTP 09:17–10:30, SSH 14:09–15:11; Wed slowloris main 09:48–10:11 (5 outliers raw 02:24–02:25, 1 at 09:01; total 5,796), Slowhttptest 10:15–10:37, Hulk 10:43–11:07, GoldenEye 11:10–11:19, Heartbleed 15:12–15:32; Thu Web 09:15–10:00 / 10:15–10:35 / 10:40–10:42; Fri PortScan 158,930 rows (27 minute bands; 8 ≤01:54, 372 ≤02:50, 138,493 in 02:51–02:56) 13:05–15:23; Fri DDoS 15:56–16:16.
- Against UNB times as cited in docs/115: Tue FTP −3/+10, SSH +9/+11, slowloris +1/+1, Slowhttptest +1/+2, Hulk **+0/+7**, GoldenEye **0/−4**, Heartbleed 0/0, Thu Web 0/0, PortScan −50/−6, DDoS 0/0. All hour bands consistent; slow DoS and PortScan are not minute-exact. **WARN:** `clock/clock_evidence.md` used 10:43–11:07 / 11:10–11:19 as the "official" Hulk/GoldenEye times (giving 0/0 "exact"), inconsistent with docs/115's UNB times; this is a narrative issue only.
- Auxiliary same-source files: FriMorning raw 08:59–12:59 followed by FriPortScan raw from 01:00 (→13:00); ThuAM ends 12:59 followed by ThuAfternoon raw 01:00–05:04; FriPortScan raw ends 03:29 followed by FriDDoS 03:30 (→15:29/15:30). Supports the noon wrap.
- PCAP: 0 CICIDS2017 PCAP (raw dir: 8 CSVs + zip with 8 CSVs, 0 PCAP); project has 58 PCAPs = 57 `vm_lab` + 1 fixture, different source and unusable as CICIDS wall-clock evidence. The clock interpretation remains **schedule-supported, minute-start simulated, not packet-verified**; no evidence found to overturn it.
- Streak>60 independently recomputed from frozen prepared val graphs: **71,303 / 704,192** rows have any streak >60 (Tue **48,895** / Wed **22,408**, others 0). `build_stream.py` keeps streak in state (`last_streak+1` when `gap==1`), while the 60-minute cutoff applies to counts and `last6` only to gap/cv; no future use. VM 60-step truncation is a different pipeline; frozen history unchanged.

## 3. Input equivalence, order and negative tests

- **Frozen baseline**: 12 baseline-frozen paths match the 16:01 snapshot; `frozen_baseline.py` **91/91** (before and after negative tests; frozen path+hash snapshot identical); M3 run dir 450 files / 449 checksums OK; 45 OOF, 18 reuse weights, 30 checkpoints match checksums; 7 M3 code hashes + protocol/folds/prepared hashes unchanged. No M4 training dir exists; only `m4_preflight_20261230_1608` under `results/p2`; training_runs = m4a_runs = m4b_runs = 0.
- **New candidate**: `M4A-zero-service-attrs-shuffle` = C4 `service_view=zero_attrs` + C1 `training_order=shuffle`, model gat, input full99, loss ce, selector pooled, 2 folds × seeds 42/2027/3407 = **6 runs**; vs C1 only service_view, vs C4 only training_order, vs C0 both. Frozen M3 registry unchanged (15 candidates; M4-A not registered). Next-batch matrix allows only M4-A (seed 42 two folds first, then 4); M4-B not_started; VM/long/full retrain/M5 not_started.
- **Prepared views**: both folds cover the same **301** target windows (fit+val = 301 per fold, 602 fold-window graphs); sorted copies reproduce the target_order order used by `build_view_pair`; all graphs have 99-dim float32 `flow_x = [flow76(76), temporal(23)]`, finite, matching labels/mask/keys/4-relation edges/host_x/service_x([S,3]); C4/M4A service_x is all-zero with keys/edges/history unchanged; val supervised keys = **704,192** OOF keys exactly; supports Normal 347,698 / Scan 36,269 / DoS/DDoS 304,275 / BruteForce 13,833 / WebAttack 2,117. The evidence's 2,408 candidate-views = 602 × 4 and 13 spot windows match this structure.
- **Order plans**: independently regenerated 12 plans per candidate (4 candidates × 2 folds × 3 seeds × epochs 1–2 = **48**; 7,224 rows): 48/48 complete permutations and same training sets; C1-shuffle and M4A match on **12/12**; C0/C4 fixed on 24/24; M4A and C1 each differ from fixed 12/12; training history remains frozen; validation order fixed per preflight checks.
- **Negative tests** (six, in memory): exits **1, 1, 1, 0, 1, 1** as expected; delayed-graph delete reports missing target_order 181 and support mismatch −14,605; label swap / row-key swap report mismatches; storage-order control exits 0 with 2,408 digests equal; validation-shuffle and wrong-seed cases exit 1 with expected errors; frozen snapshot unchanged before/after.
- **Reuse**: 113A `replay.txt` (SHA `4111228e…`) has 18 lines with max prob diff 0.0 / flips 0; 114B `full.txt` `397d51fd…`, `compare.txt` `b4005510…`, `diagnose.txt` `37660192…` hashes match; no new inference repeated.

## 4. Scoring: denominator, groups, tables and D1

- **Extended denominator** rebuilt independently from raw CSVs: 5 files, 1,820,491 valid context rows minus 11 out-of-scope (Heartbleed, Wed fold_b) minus 25 non-canonical duplicate copies = **1,820,455**; original **704,192** + additional **1,116,263**; old rows not available = 0; every OOF row's window and five-class y match the raw derivation. Per-session counts match `extended_verification.json`. (Out-of-scope/duplicate counts: Tue 0/4, Wed 11/17, ThuAM 0/1, FriPortScan 0/1, FriDDoS 0/2.)
- **Communication groups** independently grouped from raw keys: **148,278** directed groups (fold_a **67,696** / fold_b **80,582**), largest **17,868** (Wed 10:59, 172.16.0.1→192.168.10.50, svc 20486, DoS/DDoS, fold_b), mixed-truth **0**; groups Normal 139,991 / Scan 8,013 / DoS 91 / BruteForce 125 / WebAttack 58.
- **Main table** (704,192 OOF): all **180/180** rows (15 candidates × 3 seeds × fold_a/fold_b/OOF + 3-seed means) recomputed from all 45 OOF parquet files match `comparability_main.csv` on n, accuracy, Macro-F1, worst-class recall, per-class recall/precision/TP/pred counts, FTP(fold_a BF)/SSH(fold_b BF) recall, normal-FP count/rate and zero-recall flags; **47** zero-recall rows (39 fold + 8 OOF), consistent with M3 notes. M3 pre-registered main table and winner C4-zero-service-attrs are unchanged.
- **Group-equal table**: independently recomputed from the raw-derived groups and saved predictions (each group weight 1): C4 **0.68884**, C1 **0.70822**, C0-GAT **0.66633**, C2 **0.56402**, C0-MLP99 **0.52989**; 60-row CSV per-seed/mean values and recalls match. This answers a different question from the flow-level main table and cannot replace it or change the champion.
- **Extended table**: 20 rows (5 configs × 3 seeds + means) on 1,820,455 all_valid flows; n/original/additional, Macro-F1, accuracy, normal-FP, Scan/DoS/Web/BF recalls match 114B `comparisons.csv` / `coverage.csv`; original segment matches our saved-prediction recomputation. Extra BruteForce = 2; extra rows are 82.16% Normal, supplying 77.18% of extended Scan support and 20.07% of extended DoS support. C4–C1 extended mean gap 0.0060 (original 0.0530); C4 leads only seed 2027; C4 is highest among the five evaluated, other ten not extended-scored.
- **D1 confirmed**: the 114B report §3 extended table has 30 cells; **29** match all_valid means and the single mismatch is **C2 extended Scan 56.99%** (additional-only mean: 35.47/99.78/35.71) versus **65.64%** all_valid (47.60/99.64/49.69). C2 Macro-F1 0.6786, denominator and rankings unaffected. docs/115 uses **65.64%*** and explicitly records 56.99% as additional-only (D1). No other report cell discrepancy.
- **No re-inference**: scoring verification records no training / no model inference / no git commit; M3 still has 45 OOF files; no M4 predictions or training dirs; 30 checkpoints hash-checked.

## 5. docs/115 content, links and boundaries

`docs/115-M4开跑核验.md`: 21,658 bytes, **12 local links / 0 broken**; SHA `c087de35…` matches preflight manifest. Content verified:

- conclusion **限范围推进**; only **M4-A six development runs** after GPT review, seed 42 two folds first then four; M4-B not started with budget deferred; **training 0**; no M4-A/M4-B/VM/long/full retrain/M5 started.
- reuse scope: M3 preserved; C0/C1/C4 18 weights + 9 OOF reused read-only; 113A replay (0 prob diff, 0 flips) and 114B 30-weight category replay cited; no reference retraining, no repeated 30 inferences; new code only under `scripts/p2/m4_preflight/` + new config, frozen M3 registry unchanged.
- clock: 636 decomposition table, 469 rows, 304,508 old rows, 71,303 streak>60, 221/409 context split, 0 CICIDS PCAP/58 project PCAP, fixed schedule-supported/minute-start/non-packet-verified limitation, local conflicts (slowloris outliers, sparse PortScan early labels, stale docs/02/02b/03) disclosed; 114B D1 correction recorded; numbers match independent recomputation.
- boundaries: extended/group tables are same-source development diagnostics, not independent validation, not for ranking/champion/threshold; M5 still lacks independent data; docs marks audit_115 pending (this report supplies the verdict).
- table spot-checks: C4 seed 42 row, corrected C2 extended Scan 65.64%*, C4/C1 mean rows match independent recomputation.
- timing: existing four-program rerun 4/4 exit 0 and stdout byte-identical (existing_checks timing sum 27.22 s; 114C quickcheck reference sums 26.28 s from rounded steps, quoted as 26.26 s); docs quotes 26.26/27.22/52.03/10.4 min/4.5 s and matches the evidence (component-rounding 0.02 s noted).

## 6. WARN, notes and limitations

- **WARN (evidence narrative only)**: `clock/clock_evidence.md` lists "official" Hulk 10:43–11:07 and GoldenEye 11:10–11:19 and calls both 0/0 "exact"; docs/115 and the UNB schedule use 10:43–11:00 / 11:10–11:23. With the correct UNB times the label boundaries deviate +0/+7 and 0/−4 min — still hour-band consistent. No count, clock conclusion, OOF impact, or docs/115 table is affected. Suggested fix: correct the two schedule cells/deviations in clock_evidence.md (or mark them as label-range alignment, not official exact); this would require updating the preflight manifest hash for that evidence file. No data or training impact.
- docs/115 states audit_115 is pending; if lead adds the PASS status, docs/115 SHA and the preflight manifest docs hash will change and an addendum binding (as for 113) will be needed.
- Negative-test injections were inspected from the recorded evidence and source-level explanation, not re-executed by the auditor (the preflight scripts write inside the evidence directory, outside the audit write scope). The six expected/actual exits, error substrings, in-memory flags and before/after frozen snapshot are internally consistent.
- The 30-weight inference for additional rows was reused read-only from 114B (not re-run); its checkpoint and artifact hashes were verified. Additional-only extended metrics therefore rest on 114B's outputs, while the original segment, denominator, groups and all main-table metrics were independently recomputed.
- 221 context-history windows' exact feature deltas were not recomputed here (114B `timeline.py` recomputed 23+8-dim history under the same clock assumption); no evidence to overturn the hour-level clock interpretation.
- No CICIDS2017 PCAP; official schedule is a secondary reference (docs/97, docs/15, docs/115; local direct fetch previously timed out); minute-start is a simulated/earliest-start assumption. No independent validation or real second-level latency claim.

## 7. Final verdict

**PASS on all substantive checks** (34 PASS / 0 FAIL / 1 WARN; 20.0 s; exit 0): M3 frozen baseline untouched (450/449/449, 7 code hashes, protocol/folds/prepared, 45 OOF, 18 reuse weights, 30 checkpoints); clock counts/decomposition/streak/label/PCAP independently reproduced (735=99+636; 6 target/630 context; 469 OOF; 304,508 old; 71,303 streak>60; 0 CICIDS PCAP); new M4-A candidate is exactly C1+C4, 99-dim inputs/labels/edges/history equal C4 with zeroed service_x, 48 order plans and 12/12 C1–M4A match, six negative exit codes as expected; extended denominator 1,820,455, 148,278 groups (67,696/80,582; largest 17,868; mixed 0), 180-row main table and group/extended tables reproduce, 114B D1 confirmed (C2 Scan 65.64 all_valid vs 56.99 additional-only); docs/115 numbers, claims, links and boundaries verified. One non-blocking narrative WARN on clock_evidence.md's Hulk/GoldenEye official-boundary cells. No training/VM/long/full-retrain/M5 started; no edits outside `results/audit_115/`; run dir, docs, configs, prepared and old results untouched by the auditor.
