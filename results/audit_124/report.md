# Independent audit 124 — task 123 G3 concentrated-miss offline diagnosis

Audit directory: `results/audit_124/` (exclusive write scope; the auditor edited nothing outside it).  
Auditor: independent verifier `p2-verifier` (delegated by lead). Audit window: 2026-12-31 21:04–21:24 (Asia/Shanghai).  
Subject: `results/p2/g3_miss_124_20261231_2130/` (final result dir; only deliverable of task 123; the three earlier attempts under `/tmp/g3_miss_124_attempts_20261231_2103/` were not used), `scripts/p2/g3_miss_diagnosis.py`, `tests/p2/test_g3_miss_diagnosis.py`. **0 new training; no G3/model training; no threshold search.** The auditor independently replayed only the three existing `fold_b` A best weights in CPU `eval`/`inference_mode` using the frozen 122D reload logic, and recomputed every aggregate from raw 122D predictions + the M3 manifest with its own implementation (it did not import or call `g3_miss_diagnosis` aggregation helpers).

## 0. Verdict

**PASS — 16 PASS / 0 FAIL / 0 INFO / 0 WARN** (exit 0; verifier 151.5 s, including independent replay of 3 weights, 21-file alignment, all table recomputations, tests and negative reproduction).  
No substantive error was found in the frozen 2130 results, script or tests. The 124 report (`docs/124-G3集中漏检诊断与下一轮建议.md`) was being written concurrently; its content was **not** part of this initial audit (only its presence was recorded). A **targeted addendum** will bind the final docs/124 SHA-256 and check its front-page statements, constraints and cited numbers after the lead sends the final hash.

## 1. Bound inputs and provenance

| object | SHA-256 / state |
|---|---|
| `results/p2/g3_122d/checksums.txt` | `e1641a13…` **198/198 OK**; 199 files = 198 listed + checksums; 12 checkpoints only, all listed, max mtime 20:02:34 < diagnosis start 21:00:38 |
| `results/audit_122D/checksums.txt` | `0c7dbf85…` **47/47 OK**; `audit_122D/verify.py` rc0: 12 tasks, 173 epochs, 26,028 forwards; `primary=[false,false]`, `cost=[true,false]`, `accuracy_goal=false` |
| 122D run manifest | 12 tasks, 173 epochs, 12 completed, reports_valid, deployed false; decision unchanged |
| docs 122C / 122D / 123 | `0c83cf41…` (equals 122D snapshot copy) / `0ae7134a…` (bound by audit_122D 47/47) / `07d6b87e…` (task book, mtime 20:37 < run) |
| config / g3_122d.py / g3_diagnostics.py | `8800ed8d…` / `bedc6672…` / `58e3f09e…` (all bound by 198/47 manifests) |
| M3 manifest / prepared checksums | `972bef62…` / `947d3886…`; 704,192 unique keys; `fold_a` 227,699 / 159 windows, `fold_b` 476,493 / 142 windows |
| freeze / bound | `c9d46f53…` / `e70052c0…` |
| original 121 RUN / 122B REV | **252/252** (`0f6de3e2…`) / **299/299** (`6caac0d9…`); audit_122B 4/4 (`eab6245e…`) |
| docs 122 / 122A / 122B / G3 prereg draft | `a8abfeb0…` / `3ef01ee1…` / `c151976b…` / `6e1e1935…` — unchanged |
| final 2130 manifest / checksums | `12155782…` / `4f340171…` **14/14 OK**; 15 files = 13 outputs + manifest + checksums |
| diagnosis script / tests | `f805f39a…` / `e7277d39…` — match manifest `code`; script `DEFAULT_OUT` = 2130; `manifest.commands.run` = `.venv/bin/python -B scripts/p2/g3_miss_diagnosis.py` (no `--out-dir`, honest for actual run) |
| git | HEAD `54286f8`; only the four 122D-recovery-modified m4b scripts are tracked modifications (current hashes bound by audit_122D 47/47); untracked entries are only 122C/122D/123/124 docs, config, 122D/g3 scripts+tests, final 2130 dir, audit_122C/122D/124 dirs; no other changes |

0-training/provenance: manifest `training_runs=0`, `replay_weights=3`, `new_formal_training=0`, scope “offline diagnosis only; no new training; no G3/A/B/P/N model training; no threshold search”. Script writes only under the output dir; no optimizer / `backward(` / train call / threshold / grid / search tokens (the only “threshold/search” text is the scope string); 12 old checkpoints only, none new. `input_checks_before/after` are identical except timestamp, all rc0 with 198/47 OK and the same decision fingerprint. 2130 mtimes: before-check < outputs ≤ manifest ≤ checksums. `manifest.git_status_short` still lists the three earlier attempt dirs (present at 21:02:19; since moved to `/tmp`); they are historical only and are not referenced by 2130 outputs — only 2130 remains under `results/p2/g3_miss_124_*`.

## 2. Alignment (independently recomputed)

All **21** model/seed combinations (A, B, P, N, A0, A1, Aμ × 42, 2027, 3407) were aligned by `session+record` to the M3 manifest:

- each model/seed: **704,192 rows = 704,192 unique keys**; missing 0, extra 0, duplicate 0;
- `fold`, `window_key`, `avail_window`, `y`, `activity`, `capture_batch` mismatches **0**; y↔activity single-valued (BENIGN=0, PortScan=1, DoS family=2, Patator=3, WebAttack=4);
- all 5 probabilities finite in [0,1], max row-sum deviation ≤ 1e-5 (max 1.99e-7), `argmax == pred` mismatches 0; all 5 classes predicted by every model/seed;
- A0/A1/Aμ each merge `fold_a` 227,699 + `fold_b` 476,493 = 704,192 rows; A/B/P/N 704,192 each; A0/A1/Amu source row counts and file hashes match `alignment.json`;
- every count/file/pred-distribution field agrees with `alignment.json`; overall totals zero.

## 3. Replay of the three `fold_b` A weights

Independent replay (CPU, `eval`, `inference_mode`; frozen `reload_model`, verified fold_b views, full context kept, supervised flows only; 142 windows, 476,493 supervised + 46,756 context = 523,249; bound digest `53edb3a2…` recomputed):

| seed | A weight SHA-256 | rows | A max prob diff | A0 max prob diff | A/A0 flips | ties | no-incoming |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | `31f3add85ca2e4fe8768199b00d3d459de465c6e2a78fdbb5b6e2cd6ff4d1201` | 476,493 | **0.0** | **0.0** | 0 / 0 | 0 / 0 | 0 |
| 2027 | `a730b38b449f4e2c92822f82b1ef7268cd60382994034bcaddc646f4e07c577e` | 476,493 | **0.0** | **0.0** | 0 / 0 | 0 / 0 | 0 |
| 3407 | `1184cc6535bed5667e25d6f9983a20d414a18be2095b028074d26062919e0f9d` | 476,493 | **0.0** | **0.0** | 0 / 0 | 0 / 0 | 0 |

A and A0 five-class probabilities equal history exactly (max abs diff 0.0); replay preds equal historical preds; margin sign matches argmax; `replay.json` fields and `all_passed=true` agree. A1/Aμ were **not replayed**: their historical predictions were verified aligned to the same manifest and compared with the delivered diagnostics; this is the task-allowed boundary. Weight hashes equal the verified task records; `A1_Amu_historical_alignment_verified=true`.

**Flow diagnostics.** `flow_diagnostics.parquet` is **1,429,479 rows × 57 columns = 3 × 476,493**; one row per `(seed, session, record)`; delivered order equals manifest `fold_b` order. All 57 columns were recomputed independently from replay + manifest with **zero mismatches** (replay probabilities/margins/gaps/ties, gate `z_mean`/`z_low_frac`/`z_high_frac`/`z_all_low`, norms, `ratio_r_f`, incoming all true, replay preds, all 7 model preds, manifest fields, window groups/flags, `A0A_outcome`, `group_type`, Δp_Normal, Δmargin, connectivity, window counts). Float32 fields match within tolerance; observed max diffs on replay-derived floats are 0.0. Per-window `n_window_supervised` sums 476,493 and `n_window_context` sums 46,756; delivered counts equal manifest per window.

**Connectivity.** Reverse edges are exact transposes for all 142 windows; host/service neighbour sets are unions of forward+reverse edges; connected-flow sets are deduplicated; `*_other_flows = connected − self` for all 1,429,479 rows and self is present iff a forward edge exists (mismatch 0). All values match the delivered columns.

## 4. Four-cell paired counts (independently recomputed)

`paired_counts.csv` **12,069 rows** = 9 pairs × 3 seeds × {oof, fold_a, fold_b} × {attack_all, Hulk, attack_other, normal + 5 activities} plus 142 windows × 4 groups (empty groups omitted). Every count, string and conservation flag matches the independent raw recomputation; my own independent validator accepts the table. Attack detection is “pred ≠ Normal”; type confusion is counted separately (not a miss); normal FP is any abnormal prediction. `new_bad − rescued = bad_new − bad_old`; four cells sum to support; per-row attack/normal field identities hold.

Key acceptance values (all verified from raw predictions):

- **18 Hulk windows A0→A, Hulk:** 42 422→**2,162** (new 1,746 / rescued 6), 2027 330→**9,856** (9,532 / 6), 3407 34→**56,904** (56,870 / 0); support 154,669.
- **Two key windows A0→A, Hulk:** 116→689 (new 575 / rescued 2), 216→2,524 (2,308 / 0), 33→29,472 (29,439 / 0); support 29,622. **Normal FP:** 583→0, 330→0, 198→0; support 3,004.
- **18-window support:** 154,669 Hulk + 18,158 normal; 18 windows contain only DoS Hulk + BENIGN (no other attack activity); fold_b other attacks = 156,030.
- **3407 key2 Hulk:** A1 miss 29,622, Aμ miss 29,417, A miss 29,472, A0 miss 33. Bidirectional flips checked to avoid cancellation: A1→A always_bad 29,472 / rescued 150 / new_bad 0; A→A1 new_bad 150; Aμ→A always_bad 29,417 / new_bad 55 / rescued 0; A→Aμ rescued 55 / new_bad 0; A0→A kept 33 / new 29,439 / rescued 0.
- **42 OOF A0→A:** attack 328,162 / 20,005 / 181 / 8,146; normal 320,434 / 481 / 26,663 / 120.
- **42 fold_b A0→A:** attack 287,966 / 19,190 / 20 / 3,523; normal 139,431 / 21 / 26,258 / 84.

## 5. Window rates (flow vs window weighted)

`window_level_rates.csv` **426 rows** (3 seeds × 142 fold_b windows) and `window_rates.csv` **20 rows** (3 seeds + mean × 5 ranges) recomputed; every field matches.

- 3407 Hulk18 seed: **flow-weighted 0.367908242763579**, **window-weighted 0.2505760867778462** (both match the task acceptance values); A0 0.022% / 0.015%.
- Valid / unsupported: `fold_b_all142` Hulk **18 / 124**, normal **142 / 0**; `hulk18` Hulk 18 / 0, normal 18 / 0. Unsupported Hulk windows are NA (non_hulk124).
- Key-window contribution: A Hulk misses 31.9% / 25.6% / 51.8% and new misses 32.9% / 24.2% / 51.8% (42 / 2027 / 3407); the two key windows hold 29,622 / 154,669 = **19.15%** of Hulk support.
- fold_b normal FP A0→A: 26,342→105 / 17,995→221 / 13,798→137 (all 142 windows); non-Hulk 124 windows eliminated 22,094 / 15,059 / 11,873 FP.
- Both key windows: 29,622 Hulk + 3,004 normal = 32,626 rows, only Hulk+BENIGN. All 142-window breakdown matches.

## 6. Model metrics (all 7 models)

`model_metrics.csv` **4,060 rows** = 7 models × 3 seeds × {oof, fold_a, fold_b, 142 windows} + mean rows; all counts, macro-F1, accuracy, recall, FP rate, type-confusion rate and mean rows recomputed and equal.

- **Hulk18 misses:** A0 422/330/34; A 2,162/9,856/56,904; A1 154,322/83,876/120,046; Aμ 154,319/44,640/57,136; P 12,051/22/4,993; N 7,732/7,039/56; B 333/3,103/146,523 — all match.
- **Key2 misses:** A0 116/216/33; A 689/2,524/29,472; A1 29,622/29,619/29,622; Aμ 29,619/25,039/29,417; P 12,049/20/643; N 1,142/1,095/24; B 230/53/24,939 — all match.
- **Hulk18 normal FP:** A0 4,196/2,756/1,841; A 32/39/50; P 56/18/22; N 237/212/118; B 211/77/250 — all match. (A1 1/13/44; Aμ 9/29/69 also recomputed.)
- **Overall OOF mean (42/2027/3407 mean):** A macro-F1 **86.04%**, accuracy 93.83%, recall 88.85%, normal FPR 0.22%, type confusion 0.83%, miss 39,737.7, FP 764.3; A0 69.34% / 90.52% / 97.39% / 6.61% / 9.67% / 9,305.0 / 22,991.7; B 81.26%; P 82.09%; N 80.27%; A1 74.14%; Aμ 76.54%. These reproduce 122D's G3 values (86.04%, 0.22%, 88.85%) and its “not adopted” decision.
- **FP benefit vs miss cost:** A0→A OOF means −22,227 FP (−22,991.7→764.3) vs +30,433 misses (9,305→39,737.7); type confusion 34,455.3→2,943. A vs P: −548.0 FP, +16,552.0 misses; A vs N: −3,021.7 FP, +25,596.3 misses (acc −2.17 pp). fold_a is not concentrated (A miss 6,987/45,795; macro 80.53%); fold_b carries the loss (A miss 32,750.7/310,699; macro 80.76%; FP 0.09%).
- A0/A1/Aμ are fixed-A-weight interventions, not retrained models; A0 is not N and A1 is not P. B also collapses on 3407 key2 (24,939) while P/N do not (643/24), so the 3407 failure is not exclusive to A's gate.

## 7. Group summary and same-key cross-seed

`group_summary.csv` **5,984 rows** (11 analysis sets × 8 outcomes × 17 metrics × 3 seeds + mean) and `cross_seed_summary.csv` **8 rows** (4 subsets × 3407 vs 42/2027) recomputed from the independent replay; every `n_rows`/`n_valid`/quantile/median/flip count matches.

- 3407 key2_1059_hulk `new_miss`: n=**17,764**, z_mean p50 **0.403480** (p05 0.378, p95 0.412), z_low_frac 0.469, ‖f‖ 8.520239, ‖g‖ 22.843306, ‖r‖ 17.263138, r/f 2.065941, Δp_Normal 0.860763 [0.649187, 0.971558], Δmargin 13.591884 [8.009190, 14.384483].
- `always_detected`: n=**97**, z_mean 0.415659, ‖f‖ 16.926624, r/f 1.057100, Δp_Normal 0.437931, Δmargin 7.171938.
- 3407 key2_1100_hulk `new_miss`: n=11,675, z_mean 0.416488, r/f 1.719401, Δp_Normal 0.829601, Δmargin 13.570937; `always_detected` n=53, r/f 0.864, Δp_Normal 0.333, Δmargin 7.100.
- 3407 other16 `new_miss`: n=27,431, z_mean 0.399, z_low 0.375, ‖f‖ 10.00, r/f 1.138, Δp_Normal 0.680, Δmargin 6.860; `always_detected` n=97,615, z_mean 0.413, r/f 1.014, Δp_Normal 0.050, Δmargin 5.611.
- Per-seed key-window new_miss counts 42/2027: 10:59 49 / 1,485; 11:00 526 / 823 — distributions recomputed to the same rounded values as the report draft.
- 3407 vs 42 (key2 Hulk): A0 normal **33 / 116**, A normal **29,472 / 689**; median p_Normal A0 0.000005 / 0.000747, A 0.847705 / 0.017210; margin A0 −12.170789 / −6.837130, A +1.760739 / −4.040834. 3407 vs 2027: A0 33 / 216, A 29,472 / 2,524; medians p_Normal A0 0.000005 / 0.006495, A 0.847705 / 0.141475; margins −12.170789 / −4.359796 and +1.760739 / −1.774078.
- Flip decomposition: key2 3407 vs 2027 A0 normal 33 = 33 both + 0 only-3407; A normal 29,472 = 2,524 both + 26,948 only-3407; vs 42 A0 33 = 9 both + 24 only-3407; A 29,472 = 689 both + 28,783 only-3407. fold_b_Hulk 3407 vs 42: A0 34/422, A 56,904/2,162; hulk18_normal A0 16,317/13,962, A 18,108/18,126 — A0 is **not** more Normal-biased in 3407; the Normal shift appears after the residual is added.
- Connectivity claims in the draft also verified: 3407 key windows host neighbours 2 / service 1 per flow; host/service connected distinct flows median 18,431 / 18,001 (10:59) and 12,137 / 11,887 (11:00); supervised flows 19,499 / 13,127; context 0.

## 8. Tests and negative reproduction

- Official `tests/p2/test_g3_miss_diagnosis.py`: **9/9 OK** (0.02 s), independently rerun; log in `_run/`.
- Relevant `tests/p2/test_122d_recovery.py`: 3/3 OK (optional cross-check).
- Independent negative reproduction (**12/12**): (1) shuffled rows restored by key; (2) duplicate key rejected; (3) missing key rejected; (4) window mismatch rejected; (5) type confusion not counted as miss; (6) swapped pair direction changes new_bad/rescued; (7) zero denominator → NA and window-weighted rate; (8) module + independent validators accept the genuine 12,069-row table; (9–11) on **temp copies**, single-cell tampers (`always_good+1`, `new_bad−1`, `new_bad_minus_rescued+1`) are rejected by both the module validator and my independent validator; (12) an equal-transfer tamper (keeping parent sums and direction identity) passes the structural validator but is rejected because my independent raw recomputation shows the four cells differ. Negative cases were executed only in temp copies; no deliverable table was modified.

## 9. Issues, caveats, limitations

- **No blocking issue found.** All 16 checks pass; no numeric discrepancy was found in 2130 outputs, tables, replay evidence, script or tests.
- **Docs/124 not yet audited here.** The draft exists (initial hash `61736b35…`, 269 lines, 33,458 B at 21:06) and is not a frozen input; the lead will send the final hash after adding audit status. The addendum will bind it and check the required front-page statements (where loss concentrates, FP benefit vs miss cost, whether one single-factor experiment is warranted), constraints (no z-all-off; A0≠N, A1≠P; fixed-weight limits; at most one follow-up with object/fixed conditions/primary/stop rule; wait for GPT; no training) and its cited numbers.
- The pre-update docs/124 is not baseline-hashed before the task (it did not exist at run start); docs/122C/122D/123 are bound as above (122C snapshot in g3_122d, 122D in audit_122D checksums, 123 task book present before run with hash recorded).
- Replay reuses the frozen 122D verifier/model reload logic for view construction and weight loading; the auditor's own code performs the forward extraction, all comparisons and all aggregations. A1/Aμ were not replayed (task allowed historical predictions); their alignment and delivered counts were verified independently, and their gate semantics are from 122D.
- 122D training itself was not re-run; the audit relies on the frozen 122D checksums (198/198), audit_122D verify rc0 and decision fingerprint, `run_manifest` 12 tasks/173 epochs, 12 old checkpoints and unchanged `g3_122d` files.
- `manifest.git_status_short` in 2130 lists three earlier attempt dirs as they existed at 21:02:19; they were moved to `/tmp` after the run, are not deliverables and are not referenced by 2130 outputs. Only 2130 exists under `results/p2/g3_miss_124_*`.
- Four m4b scripts are modified relative to git HEAD but their current hashes are bound by audit_122D 47/47 (prior 122D recovery); no other tracked modifications exist.

## 10. Reproduction and deliverables

From the project root:

```bash
.venv/bin/python -B results/audit_124/verify.py
```

The verifier writes `check.log` and `check.json` here and `_run/tests_*.log`; it does not modify 2130, 122D or any other file. Deliverables in `results/audit_124/`:

| file | SHA-256 |
|---|---|
| `verify.py` | `a421c46d46a25803a31cd1c781b6d70d3e54b12d9a2ffa777320894243a000a1` |
| `check.log` | `b62ddd1bd306c55fd9647f57a8d61a9b11128a16c050713fbf0cd6f078f57fff` |
| `check.json` | `3fef0c43f8547e83e75858109146b0006718fa2e0dbcf9a4115c3cebaee237be` |
| `report.md` | self — see `checksums.txt` |
| `manifest.json` | hash in `checksums.txt` |
| `checksums.txt` | covers verify.py, check.log, check.json, report.md, manifest.json (not self) |

Targeted logs: `_run/tests_g3_miss_diagnosis.log`, `_run/tests_122d_recovery.log`. First-pass logs from verifier development were removed; the canonical result is `check.log`/`check.json`.
