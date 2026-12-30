# Independent audit 116 — M4-A run `m4a_20261230_1640` and docs/116

Audit directory: `results/audit_116/` (exclusive write scope; the auditor edited nothing outside it).
Auditor: independent verifier `p2-verifier` (delegated by lead), 2026-12-30.
Inputs: `results/p2/m4a_20261230_1640/`, `configs/p2/m4a_protocol.yaml`, `scripts/p2/m4a_*.py`, frozen M3 run `results/p2/m3_20261230_1400`, prepared fold pickles, five raw CSVs, `configs/p2/m3_folds.csv`, `results/p2/m4_preflight_20261230_1608/`, `../毕设独立复核-114B/`, and `docs/116-M4A实验报告.md`.

## 0. Verdict

**PASS on all substantive checks: 22 PASS, 0 FAIL, 0 INFO, 0 WARN** (exit 0, elapsed **70.6 s**).

The M4-A run is technically complete and reproducible (6/6 tasks, 0 failures, 77/77 actual-order epochs matching the M3 formula, independent checkpoint replay 0.0/0 for 6/6, frozen M3 untouched), and docs/116's central scientific conclusion is supported: on the pre-registered 704,192 development OOF, **M4A-zero-service-attrs-shuffle mean Macro-F1 = 0.752639**, below C4 0.844029, C0 0.792089 and C1 0.791005; the 2×2 interaction is negative for Macro-F1/accuracy/DoS/BF and positive for normal-FP rate; only FTP improves. The six seeds/folds are retained with no score-based stopping; M3 champion/ranking is unchanged; M4-B/VM/long/full-retrain/M5 remain unstarted. Group-equal and extended tables are correctly bounded as same-source development diagnostics, not ranking/validation.

| item | SHA-256 |
|---|---|
| docs/116 `docs/116-M4A实验报告.md` (177 lines, 23,307 bytes, 19 local links / 0 broken) | `62c49407ad13498ccc57ee00497e3af6d0027d20cf4ddf5f4f2b1aed11fe853f` |
| M4-A `run_manifest.json` | `aa0e2c1f310f4e41502488bf0513574c3f433ccfe0be21653dbead39b26e607a` |
| M4-A `checksums.txt` (60/60 files) | `5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138` |
| M3 run `checksums.txt` (unchanged) | `8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51` |
| frozen `scripts/p2/m3_train.py` | `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` |
| `configs/p2/m4a_protocol.yaml` = `config_snapshot.yaml` | `3af05e9fb4bd0f0fd2060d848ebb161af09a322a4a95cf4ad500ecab2bc9b7b4` |

Note: during audit, docs/116 SHA changed once from `dafe254f…` to `62c49407…` because lead added the §6 streak sentence (71,303; Tue 48,895 / Wed 22,408); the final audit run binds `62c49407…`, and the added sentence matches independent clock evidence from audit_115. No run artifact changed.

## 1. Method and independence

`verify.py` independently:

- verifies M3 run integrity (449 checksum lines, 450 files, checksums SHA, `m3_train.py` hash), M3 winner/candidate registry, and that no M4-B/VM/long/full-retrain/M5 run directory exists;
- verifies M4-A run checksums (60/60, set equals every run file except `checksums.txt`), task table/grid, per-task artifact hashes, config/snapshot/frozen hashes, `checksums_info`, frozen-baseline 91/91 before/after, pilot-before-completion file mtimes and resume-SKIP log;
- reads both prepared fold pickles and checks the 301 target windows, 99-dim float32 `flow_x = [flow76, temporal23]`, labels/supervision/keys, 4-relation edges, service structure, zero-service-attribute semantics (C4) and exact OOF key/support alignment;
- reads all six `order_traces/` files and independently regenerates every epoch plan with `np.random.RandomState(seed*100000+epoch).permutation(n_train)`, comparing plan/actual target orders, completeness and first-two-epoch equality with C1 preflight plans;
- validates all 6 per-run parquet files and 3 merged OOF files against the canonical OOF manifest;
- **independently reloads all six checkpoints and re-infers** the frozen validation views with a fresh M4A GAT model (project model factory; `torch.load(weights_only=True)`), comparing probabilities and classes against saved predictions;
- recomputes the 48-row main table from **12 OOF parquet files** (C0/C1/C4/M4A × 3 seeds) and the 120-row per-fold per-class table;
- rebuilds the 148,278 communication groups from raw keys and independently recomputes group-equal metrics (each group total weight 1) for all 48 rows;
- reads `extended_predictions.parquet` (1,820,455), checks the original 704,192 segment against saved OOF predictions (flips 0), recomputes M4A original/additional/all_valid metrics and checks C0/C1/C4 rows against 114B CSVs;
- recomputes the 2×2 interaction cells (42) and summaries (22) from per-seed×fold metrics and checks the arithmetic;
- checks docs/116 hash, 19 links, content/claims, table spot-checks, and boundaries.

Not independently redone: the M4A **additional-row** inference (1,116,263 rows) was produced by the run's `m4a_extended.py` and is verified here via the parquet, denominator/identities, original-segment equality and consistency with 114B; C0/C1/C4 extended rows reuse 114B outputs; negative fault injections in `m4a_verify.py` were not re-executed (they run inside the evidence/run workflow), but independent checkpoint replay and order recomputation were performed.

## 2. Technical verification

- **Run files/checksums**: M4-A run has 61 files incl `checksums.txt`; **60/60** files verify and the set equals all run files except `checksums.txt`; `checksums_info` helper `m4a_checksums.py` SHA `acae615a…`; 60 expected hashed / 59 before info.
- **Tasks**: 6/6 (`fold_a`/`fold_b` × seeds 42/2027/3407), statuses ok, **0 failures**, `all_six_complete`, run status `complete_technical_verified`; every task's result JSON, per-run parquet, log, checkpoint and order trace exists and matches its hash in `run_manifest.json`.
- **Config/entry**: `configs/p2/m4a_protocol.yaml` = `config_snapshot.yaml` = `config_sha256` `3af05e9f…`; candidate `M4A-zero-service-attrs-shuffle` = C4 `zero_attrs` + C1 `shuffle` (gat/full99/ce/pooled, parent C0-GAT, 2 folds × 3 seeds = 6); frozen M3 refs (protocol/folds/prepared/manifest/449 checksums/7 code hashes) and docs_115 hash bound; M3 registry unchanged; M4-B not started.
- **Frozen baseline**: `frozen_baseline` **91/91** before and after training; frozen path+hash snapshot identical; both snapshot hashes match `run_manifest`.
- **Pilot/resume**: `pilot_verification.json` all_passed for seed 42 two folds; seed-42 result mtimes precede 2027/3407 results; `pilot_resume_console.log` shows `resume=True`, `seeds=[42]`, `SKIP verified complete` (no retrain); `last_invocation` is `--resume --seeds 2027 3407`.
- **Inputs (independent)**: both folds cover the same **301** target windows (142 fit + 159 val; 2,408 candidate views); every graph has 99-dim float32 finite `flow_x=[flow76(76),temporal(23)]`; labels/supervision/keys/4-relation edges/service structure intact; M4A zero-service-attribute view = zero `service_x` with service keys/edges/23-dim history unchanged (C4 semantics); val supervised keys = **704,192** OOF keys exactly; supports Normal 347,698 / Scan 36,269 / DoS/DDoS 304,275 / BruteForce 13,833 / WebAttack 2,117; `input_audit.json` all_ok.
- **Order traces**: **6 traces / 77 epochs** (10+15+20+10+15+7) independently replayed: 77/77 plan and actual orders equal `RandomState(seed*100000+epoch).permutation(n_train)`; complete permutations, same training graph set; first two epochs match C1-shuffle preflight plans **12/12**; no mismatch.
- **Predictions/OOF**: six per-run files have exact fold keys (227,699 / 476,493), y/fold/activity/batch equal manifest, probs finite/5 cols/sum≤1e-5 (max dev 1.93e-7), argmax=pred; three merged OOF files each 704,192 rows with exact OOF keys and equal concat of fold predictions.
- **Independent replay**: 6 checkpoints reloaded into fresh M4A GAT; **6/6 max probability absolute difference 0.0, class flips 0, y mismatch 0**, total rows **2,112,576**; matches `technical_verification.json` 6/6 (0.0/0).
- **No extra training**: only `m4_preflight_20261230_1608` and `m4a_20261230_1640` under `results/p2` matching `m4*`; no M4-B/VM/long/full/M5 dir; M3 run dir untouched (450/449/449, `8863527d…`, `m3_train.py` `52af8e41…`).

## 3. Main 704,192 table (four configs)

Independently recomputed from 12 OOF parquet files: all **48/48** rows (4 configs × 3 seeds × fold_a/fold_b/OOF + 3-seed means) match `m4a_main_table.csv` on accuracy, Macro-F1, worst-class recall, per-class precision/recall/F1/support, FTP(fold_a BF)/SSH(fold_b BF) recall, normal-FP count/rate and zero-recall flags; **120/120** rows of `m4a_per_fold_class_recall.csv` match.

| candidate | mean Macro-F1 | accuracy | DoS recall | FTP A | SSH B | BF pooled | normal-FP rate (mean count) |
|---|---:|---:|---:|---:|---:|---:|---|
| C0-GAT | 0.792089 | 77.81% | 51.83% | 84.04% | 6.10% | 50.81% | 0.122% (425) |
| C1-shuffle | 0.791005 | 71.37% | 35.54% | 77.37% | 81.34% | 79.06% | 0.405% (1,408) |
| C4-zero-service-attrs | 0.844029 | 89.17% | 78.22% | 89.40% | 5.79% | 53.76% | 0.853% (2,967) |
| **M4A-zero-service-attrs-shuffle** | **0.752639** | **71.30%** | **39.35%** | **97.04%** | **31.87%** | **69.26%** | **3.657% (12,714)** |

- M4A per-seed OOF Macro-F1: **0.892902 / 0.789666 / 0.575348**; M4A seed 3407 fold_b: DoS recall **0.001184**, normal FP **37,760 (22.775%)**, fold Macro-F1 0.5033, accuracy 30.44%.
- M4A fold-level whole-class zero recall: **only seed 2027 fold_a DoS/DDoS**; OOF zero-recall seeds none (0/0). C0/C1/C4 rows reproduce 113/115 values.
- The negative conclusion is supported: M4A mean is below C4/C0/C1; only FTP (97.04% vs C4 89.40%) improves, while SSH (31.87% vs C1 81.34%) and normal-FP rate (3.657% vs C4 0.853%) worsen.

## 4. Group-equal 148,278 groups

Groups rebuilt independently from raw keys: **148,278** directed groups (fold_a **67,696** / fold_b **80,582**), largest 17,868 (Wed 10:59, 172.16.0.1→192.168.10.50, svc 20486, DoS/DDoS, fold_b), mixed-truth **0**. Group-equal metrics (each group total weight 1, same 704,192 rows) recomputed for 4 configs ×3 seeds ×3 scopes: all **48/48** rows of `m4a_group_equal.csv` match macro-F1, accuracy, per-class recall, zero flags and multi-prediction group counts.

M4A mean group-equal Macro-F1 **0.68532** (per-seed **0.77011 / 0.76027 / 0.52557**); C4 **0.68884**, C1 **0.70822**, C0 **0.66633** — C0/C1/C4 exactly match audit_115. The group table answers a different question from the flow-level main table; it does not replace it or change the champion.

## 5. Extended coverage 1,820,455 (same-source diagnostic)

- `extended_predictions.parquet`: **1,820,455** rows = original **704,192** + additional **1,116,263**; original rows match OOF manifest keys/y/fold/avail_window; for all three seeds M4A original predictions equal saved OOF predictions: matched **704,192**, **flips 0**.
- M4A metrics recomputed per seed for original/additional/all_valid; all 9 `extended_coverage.json` rows, its means, supports (Normal 1,264,823 / Scan 158,930 / DoS/DDoS 380,687 / BF 13,835 / Web 2,180) and folds (547,767 / 1,272,688) match.
- Means: M4A **original 0.752639**, **all_valid 0.768691**, **additional 0.470852**; C4 0.745171, C1 0.739161, C0 0.638153 all_valid — all 48 rows of `m4a_extended_table.csv` match independent recomputation (M4A) and 114B `comparisons.csv`/`coverage.csv` (C0/C1/C4).
- docs/116 correctly states that M4A's higher extended mean does not override its lower original main-table mean; extended rows were seen as context and are not independent validation or ranking evidence.

## 6. 2×2 interaction

Independently recomputed per seed×fold cell (6 cells) and summarized: all **42/42** rows of `m4a_interaction_cells.csv` and **22/22** rows of `m4a_interaction_summary.csv` match (C0/C1/C4/M4A, interaction = M4A−C4−C1+C0, simple effects, main effects, `n_cells`). All-6-cell means:

| metric | C0 | C1 | C4 | M4A | interaction |
|---|---:|---:|---:|---:|---:|
| Macro-F1 | 0.71266 | 0.77628 | 0.74499 | 0.70955 | **−0.09907** |
| accuracy | 0.81907 | 0.77428 | 0.90342 | 0.77469 | **−0.08395** |
| DoS recall | 0.28342 | 0.26539 | 0.45153 | 0.22535 | **−0.20815** |
| BF recall | 0.45069 | 0.79352 | 0.47598 | 0.64459 | **−0.17422** |
| normal-FP rate | 0.00123 | 0.00418 | 0.00820 | 0.03833 | **+0.02719** |
| FTP recall (fold_a) | 0.84039 | 0.77369 | 0.89403 | 0.97043 | **+0.14310** |
| SSH recall (fold_b) | 0.06099 | 0.81335 | 0.05794 | 0.31875 | **−0.49155** |

Fold summaries match docs: fold_a Macro-F1 −0.02144, DoS −0.18902, FTP +0.14310, normal-FP −0.01555; fold_b Macro-F1 −0.17669, DoS −0.22727, SSH −0.49155, normal-FP +0.06992. Per-cell heterogeneity (e.g., seed 3407 fold_b Macro-F1 interaction −0.4957, DoS −1.1620, normal-FP +0.22673) matches. All six seeds are present; no score-based stopping or seed replacement evidence was found.

## 7. docs/116 content, links and claims

`docs/116-M4A实验报告.md`: SHA **62c49407…**, 177 lines, 23,307 bytes, **19 local links / 0 broken**. Verified:

- technical claims (6/6, 0 failures, 77 epochs, 0.0/0 replay, pilot then rest, resume skip, frozen 91/91, 60 checksums) match independent evidence;
- negative scientific conclusion, M4A/C4/C0/C1 numbers, per-seed values, seed3407 fold_b figures, group/extended/interaction claims all match independent recomputation; table spot-checks pass;
- all seeds retained/no score stopping, M3 ranking unchanged, M4-B/VM/long/full-retrain/M5 not started, M5 blocked, clock/data boundaries (schedule-supported, minute-start simulated, not packet-verified; no CICIDS PCAP; 221-window stress test 166,237/704,192 = 23.61%) and same-source diagnostic limits stated;
- docs marks audit_116 pending; this report supplies the verdict.

The only audit-time docs change was the added §6 streak sentence (71,303; Tue 48,895 / Wed 22,408), which matches the independent clock evidence; no run artifact changed.

## 8. Caveats and limits

- Independent replay uses the frozen prepared cache and the project M3 model/feature entry (same architecture as the run, fresh model + checkpoint); it is independent of `m4a_verify.py` but not a second model implementation. It reproduces 0.0/0 for 6/6.
- M4A additional-row predictions (1,116,263) were not re-inferred here; they are verified via `extended_predictions.parquet`, original-segment equality, denominator/identities and cross-consistency; C0/C1/C4 extended rows reuse 114B evidence. Extended is same-source diagnostic only.
- Negative fault-injection cases inside `m4a_verify.py` were not re-run by the auditor; order formula, input structure, OOF alignment and replay were independently checked.
- Development 2-fold CV, shared sessions/hosts/services, weak labels, in-fold early stopping; no independent validation/M5; M4-B not started; 6 runs cannot establish significance.
- docs/116 marks audit_116 pending; if lead adds the PASS status, the docs hash will change and a short addendum binding will be needed.

## 9. Final verdict

**PASS** on all substantive checks (22 PASS / 0 FAIL / 0 WARN; 70.6 s; exit 0): M4-A technical run is complete, reproducible and independent-replay exact (6/6, 77/77 epochs, 0.0/0), M3 untouched; main 704,192, per-fold class, group-equal 148,278, extended 1,820,455 and 2×2 interaction (42 cells/22 summaries) all independently reproduce the reported values; docs/116 claims, links and tables verified. Supported conclusion: M4-A has no stable gain on the pre-registered main table (M4A 0.752639 vs C4 0.844029/C0 0.792089/C1 0.791005; interaction negative for Macro-F1/accuracy/DoS/BF, normal-FP up, only FTP positive); all six runs retained; M3 ranking unchanged; M4-B/VM/long/full-retrain/M5 not started. No edits outside `results/audit_116/`.
