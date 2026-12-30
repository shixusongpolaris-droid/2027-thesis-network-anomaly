# Independent audit — M3 formal campaign 20261230_1400 and docs/113

Audit directory: `results/audit_113/` (exclusive write scope; the auditor edited nothing outside it).
Auditor: independent verifier `p2-verifier` (delegated by lead), 2026-12-30.
Inputs: M3 formal run `results/p2/m3_20261230_1400` (90 runs, prepared cache, 45 OOF parquet files, summary/selection/analysis/report/checksums), frozen protocol `configs/p2/m3_protocol.yaml`, strict v2 canonical 1337, fold cache 1326, `results/audit_111/`, `results/p2/113_m3_manifest.json`, and `docs/113-M3稳定性训练报告.md`.

## 0. Verdict

**PASS on all substantive checks; one documented, non-blocking process WARN.**

The final default run

```
.venv/bin/python -B results/audit_113/verify.py       # exit code 0
```

reported **75 PASS, 0 FAIL, 1 WARN, 0 INFO** (elapsed **286.1 s**, including 34 M3 tests and the full 163-test p2 discover). No FAIL. The single WARN is that the original malformed run-level `checksums.txt` (433 hash-object lines written by the frozen `m3_train.py` `_write_checksums` bug) was overwritten before a backup was preserved; the incident is documented, the malformed file was not fabricated, and the final checksum file was regenerated correctly by a standalone helper and fully verified. All model outputs, predictions, metrics, selection, analysis, docs and manifests verify independently.

Canonical run IDs (confirmed by lead):

| role | directory / file | notes |
|---|---|---|
| M3 formal run | `results/p2/m3_20261230_1400` | 90/90 runs, 0 failures; 450 regular files, 449 hashed; checksums 449/449 OK |
| protocol | `configs/p2/m3_protocol.yaml` | SHA-256 `98701da3fca3bb44f0ac20c383f94d231a62317bbac4452ae0936cc8997a0791` |
| strict v2 canonical | `results/p2/m2_strict_v2_20261230_1337` | frozen; hashes pinned by protocol |
| fold cache (M3 2-fold) | `results/p2/m2_strict_v2_foldcache_20261230_1326` | frozen; OOF 704,192 |
| independent strict-v2 audit | `results/audit_111/` | PASS, 84 PASS / 0 FAIL / 1 documentation WARN |
| docs/113 | `docs/113-M3稳定性训练报告.md` | SHA-256 `aa68274fd915c899c005205ff979b1d199d3c8e6888157b30062b62ca89aea35`; 458 lines; 65 local links, 0 broken |
| consolidated manifest | `results/p2/113_m3_manifest.json` | SHA-256 `70ff3b7ad7bc36886dcabc364e341fa2dace96883d3daceeed0fe2105b33cc1f` |

This audit is not a GO decision for M4/M5. M4 has not started; M5 independent final evaluation remains blocked (no independent data).

## 1. Method and independence

`results/audit_113/verify.py` is a self-contained independent verifier. For recomputation it does **not** import or call `scripts/p2/m3_train.py`, `m3_metrics.py`, `m3_features.py`, `m3_models.py`, `m3_analysis.py`, `m3_common.py`, `m3_prepare.py` or `m3_folds.py`. It:

- hashes the protocol, prepared cache, frozen strict v2/fold-cache artifacts, M3 code, run artifacts, docs/113 and the consolidated manifest;
- re-derives the M3 prepared OOF set from the five raw CSVs + old frozen scoring keys + `configs/p2/m3_folds.csv` (reusing only the auditor's own `results/audit_111/verify.py` raw/availability helpers) and compares every OOF row field with `prepared/oof_manifest.csv.gz` and the frozen fold-cache OOF manifest;
- re-reads all 90 per-run result JSONs, logs, checkpoints and per-run prediction files; verifies identity, pre-registered configuration, budgets, stop-reason arithmetic, C2 class weights, C3 grouped selector and C4-service-bucket summary;
- re-reads all **45** candidate×seed OOF prediction files and validates rows, canonical keys, `y`, fold, activity, capture batch, window key, probabilities and argmax; compares each OOF file with the concatenation of its two per-run fold predictions;
- recomputes from scratch (own numpy/pandas code) the pooled, per-fold, per-activity and per-batch confusion matrices, precision/recall/F1/support, fixed-5 Macro-F1, accuracy, 3-seed aggregates (mean, ddof=1 std, worst, best) and every CSV/JSON summary field;
- independently implements the pre-registered strict eligibility and ranking rule, the lenient diagnostic view, the candidate cost/parameter aggregation, and the per-seed×per-fold guard-class collapse / 112A warning analysis;
- replays all 90 epoch logs (selector, strict >1e-5 best-epoch rule, pooled/grouped best epochs, C3 grouped selection, per-epoch per-class metrics, DoS collapse onset, XGB early-stop best+20);
- reproduces the companion `analysis/` tables (450-row per-seed×fold×class, 90-row per-seed×fold summary, 45-row worst-fold, 675-row class-miss flags, 90-row DoS/BF analysis, activity coverage, selection views, run status, OOF verification JSON);
- parses every numeric table in docs/113 and compares it row-by-row with the independent recomputation;
- verifies the consolidated manifest, the docs/113 hash, the run checksums, the regeneration record and the evidence-boundary wording.

Sampling/scope limits: the two ~515 MB prepared fold pickles were checksum-verified only (not deserialized); the model training loop was not re-run; checkpoint payloads were hash-verified, not deserialized; C4-service-bucket's `bucket_summary` was verified structurally and for cross-seed consistency (the bucket rebuild itself is not re-run); per-run and OOF prediction parquet files were fully read.

## 2. Commands, exit codes, tests

| step | command | exit | result |
|---|---|---:|---|
| independent audit (default) | `.venv/bin/python -B results/audit_113/verify.py` | **0** | 75 PASS, 0 FAIL, 1 WARN, 0 INFO; elapsed 286.1 s; `check.txt` |
| M3 tests | `.venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_m3_*.py' -v` | **0** | **34 tests, OK** (11.9 s); `tests_m3.log` |
| full p2 discover | `.venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_*.py' -v` | **0** | **163 tests, OK** (167.4 s); `tests_discover.log` |

The full discover covers all p2/v2/m3 modules (16 files, 163 test methods). The 34 M3 tests are features 11 + metrics 9 + prepare 2 + protocol 7 + train smoke 5.

## 3. Frozen inputs, GO, prepared OOF

| check | independent result |
|---|---|
| protocol SHA / candidate grid | `98701da3…`; 15 candidates; seeds 42/2027/3407; 2 folds with odd/even capture-batch validation sets; OOF 704,192 |
| prepared checksums | **11/11** files verified (incl. two ~515 MB pickles); `prepared_checksums.txt` itself valid |
| prepared manifest binding | run 1400; protocol hash matches; strict v2 `9409a051…` / `cb6d4953…`; fold cache `1326`; OOF 704,192 with fold counts and supports |
| fold cache frozen hashes | manifest/checksums/OOF manifest/fold table equal protocol `strict_v2_freeze` |
| strict v2 frozen hashes | canonical `1337` manifest/checksums/protocol equal protocol freeze |
| audit_111 present | report, check, manifest, checksums all present |
| GO authorization | run 1400, protocol SHA, explicit GO, 90 runs, G1/G2 and independent-validation boundaries recorded |
| protocol snapshot | pins protocol SHA `98701da3…` |
| run manifest | formal, status complete, failures [], protocol hash matches, evidence boundary development-only |
| M3 code hashes | all **7** manifest code hashes equal current files (frozen `m3_train.py` `52af8e41…` restored after a transient post-run fix attempt; see §9) |

**Independent OOF derivation** (raw CSVs + old frozen scoring keys + fold table): 704,192 rows = fold_a 227,699 + fold_b 476,493; supports Normal 347,698 / Scan 36,269 / DoS/DDoS 304,275 / BruteForce 13,833 / WebAttack 2,117; 546 old-frozen rows lost (all cross-fold; train 213 / val 333; fold_a 251 / fold_b 295). Prepared `oof_manifest.csv.gz` agrees with the independent derivation on **all** fields (session, record, y, fold, avail_window, activity, capture_batch, window_key: 0 mismatches) and with the frozen fold-cache OOF manifest on all fold/row fields. Fold val supports: fold_a Normal 181,904 / Scan 25,099 / DoS/DDoS 11,286 / BruteForce 7,936 / WebAttack 1,474; fold_b 165,794 / 11,170 / 292,989 / 5,897 / 643. Old frozen test rows 280,401 are absorbed in development folds (fold_a 12,320 / fold_b 268,081). `oof_summary.json` reconciles 704,192; lost 546; v1 intersection 703,667; v1 lost 69; extra 525.

## 4. 90 tasks, failures and artifacts

| check | independent result |
|---|---|
| task grid | exactly **90** per-run result JSONs = 15 candidates × 2 folds × 3 seeds; no missing/extra |
| 90 per-run records | identity/model/selector/loss/training order/flow_dim all as pre-registered; log, predictions and checkpoint SHA-256 match each run JSON |
| budgets & stopping | torch: max_epochs 61, patience 6, 4 threads; XGB: max_rounds 500, early stopping 20, nthread 8; every `stop_reason` matches epochs arithmetic (torch early-stop = best+6; XGB early-stop = best+20; otherwise max budget) |
| per-run predictions | each fold parquet has exactly the manifest fold subset (227,699 / 476,493); keys/y/activity/capture_batch/window_key 0 mismatches; probs finite/non-negative/5 cols/sum≈1/pred=argmax |
| candidate-specific fields | C2-class-weight weights recomputed from training-fold counts `N/(5n_c)` (exact); C3 grouped selector and best epoch = grouped best; C4-service-bucket `bucket_summary` present in all 6 runs, identical across seeds per fold, fixed bucket rule, n_graphs 301, 0<bucket≤orig service nodes, example mapping obeys rule; no bucket_summary on other candidates |
| failures | `failures.json` n=0, failures []; summary failures []; manifest failures []; all 15 candidates complete; **90/90 status ok** (no failed/interrupted run suppressed) |
| CPU-only | all 90 run records `device=cpu`; torch runs 4 threads, XGB nthread 8; manifest `device=cpu`, `cuda_available=false`; `mps_available=true` is only reported hardware capability and is never used (m3 models hardcode CPU) |

Training console: `[formal] prepared checks passed (16 checks); oof=704192`; `[formal] done run=20261230_1400 failures=0 elapsed=1697.8s`.

## 5. 45 OOF prediction files

All 45 candidate×seed OOF parquet files pass:

- exactly 45 files (15 candidates × 3 seeds), no missing/extra;
- **704,192** rows each in canonical `oof_order` 0..704,191; **704,192** unique keys exactly equal the OOF manifest → missing = extra = duplicate = 0;
- `y`, `fold`, `activity`, `capture_batch`, `window_key` equal the manifest in canonical order (0 mismatches); per-fold 227,699 / 476,493;
- probabilities finite, non-negative, 5 columns, row sums within 1e-5 (observed max absolute deviation across all 45 files ≈ 2.02e-7), `pred = argmax`;
- identical y/support across all models and seeds: Normal 347,698 / Scan 36,269 / DoS/DDoS 304,275 / BruteForce 13,833 / WebAttack 2,117;
- each OOF file equals the concatenation of its two per-run fold parquets (keys/y/probabilities/pred, tolerance 1e-12).

## 6. Independent metrics and pre-registered selection

`summary.json` (every candidate/seed metric, confusion, per-class, per-fold, per-activity, per-batch and 3-seed aggregate), `summary.csv` (45), `per_class.csv` (225), `per_fold.csv` (90), `per_activity.csv` (495), `per_batch.csv` (540) and `resource_usage.csv` (90) all equal independent recomputation (tolerance 1e-9 for JSON/CSV values; resource fields from run JSONs).

**Strict selection (frozen rule) independently recomputed**; `selection.json`, `summary.selection`, winner, strict/lenient eligibility, ranking key, cost and parameter tie-breakers match exactly. Winner: **C4-zero-service-attrs**; strict-eligible **3**: C4-zero-service-attrs, C2-activity-equal, C0-GAT; ineligible **12**. Lenient diagnostic (diagnostic only): same winner and same 3 eligible.

| rank | eligible candidate | mean OOF fixed5 Macro-F1 | std | worst seed | mean acc | DoS/DDoS mean recall | BruteForce mean recall | cost ms/1000 | params |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **C4-zero-service-attrs** | 0.844029 | 0.077508 | 0.759103 | 0.891696 | 0.782222 | 0.537603 | 3.9499 | 86,821 |
| 2 | C2-activity-equal | 0.810142 | 0.057569 | 0.761490 | 0.844410 | 0.699550 | 0.615677 | 4.1998 | 86,821 |
| 3 | C0-GAT | 0.792089 | 0.105028 | 0.710969 | 0.778118 | 0.518279 | 0.508133 | 4.3927 | 86,821 |

Ineligible highlights (full reasons in `selection.json`): C1-shuffle has mean F1 0.791005 but DoS/DDoS mean recall 0.355368 < C0-GAT 0.518279; C4-hide-port 0.776186 but BF 0.373599 < 0.508133; C0-MLP99 0.731162 but BF 0.486445 < 0.508133; C2-class-weight 0.736738 but BF 0.450083; C5-host-addback 0.672354 but DoS 0.018426; C3 0.669817 (both guards below baseline); C5-no-service-history 0.637803 (DoS below, BF zero seed); C4-service-bucket 0.597793 (DoS below, BF zero seed); C0-XGB99 0.555245 (both below); C0-GAT76 0.526429; C5-host-only 0.501870; C0-MLP76 0.461131.

Epoch-log replay: all 90 logs match epoch/round sequence, strict >1e-5 best-epoch selector, pooled/grouped best epochs, C3 grouped selection, per-epoch per-class recall/precision/F1/support/pred-share, DoS collapse onset/zero epochs and XGB early-stop (best+20).

## 7. Guard-class per-fold collapse and the 112A warning

The strict eligibility rule only checks **pooled OOF** guard recall (plus mean recall vs C0-GAT). Independent per-seed×per-fold analysis shows pervasive fold-level whole-class misses:

| scope | DoS/DDoS whole-class misses | BruteForce whole-class misses |
|---|---:|---:|
| fold_a (45 candidate-seeds) | **10** | **12** |
| fold_b (45 candidate-seeds) | **3** | **14** |
| OOF (45 candidate-seeds) | **0** | **8** |

- DoS/DDoS fold-zero in **13/45** candidate-seeds (all 13 have pooled OOF DoS recall > 0); BruteForce fold-zero in **18/45** (10 have pooled BF > 0; 8 are OOF whole-class misses).
- **All 3 strict-eligible candidates have at least one fold-zero guard seed**:
  - **C4-zero-service-attrs (winner)**: seed 2027 fold_a DoS/DDoS recall 0.000000 (fold_b 0.988597, OOF 0.951928); seed 3407 fold_b BruteForce 0.000000 (fold_a 0.943296, OOF 0.541170); seed 42 fold_b BF 0.049856, fold_b DoS 0.450198.
  - **C2-activity-equal**: seed 2027 fold_a DoS/DDoS 0.000000 (fold_b 0.818382, OOF 0.788027).
  - **C0-GAT**: seed 42 fold_a DoS/DDoS 0.000000 (fold_b 0.389673, OOF 0.375220); seed 3407 fold_b BruteForce 0.000000 (fold_a 0.976436, OOF 0.560182).
- 3-seed mean fold recalls for eligible candidates: winner DoS 0.094335 (fold_a) / 0.808720 (fold_b) / 0.782222 (OOF); BF 0.894027 / 0.057939 / 0.537603. C2 DoS 0.255331 / 0.716662 / 0.699550; BF 0.962366 / 0.149115 / 0.615677. C0 DoS 0.029742 / 0.537098 / 0.518279; BF 0.840390 / 0.060991 / 0.508133.
- A/B support asymmetry: fold_a DoS 11,286 vs fold_b 292,989 → fold_b share **0.9629085531**; BF fold_a 7,936 (FTP-Patator) vs fold_b 5,897 (SSH-Patator) → fold_b share **0.4262994289**. Hence "fold_a all miss, fold_b all hit" can leave pooled DoS ≈ **0.962909** and BF ≈ **0.426299** — the 112A warning is confirmed and active in this run (14 A-miss/B-hit/OOF-positive candidate-seed-class cases).
- The pre-registered rule was **not** changed: winner remains C4-zero-service-attrs. docs/113 explicitly discloses that all three eligible candidates fail a stricter per-fold stability view and recommends GPT review before M4.

## 8. Companion analysis and docs/113 verification

All `results/p2/m3_20261230_1400/analysis/` artifacts are reproduced independently: `analysis_manifest.json` (14 files, code hashes, OOF manifest SHA, 0 failures), `oof_verification.json` (45/45), `run_status.csv` (90/90 ok), `per_seed_fold_summary.csv` (90), `per_seed_fold_class_metrics.csv` (450 = 45×2×5), `worst_fold_summary.csv` (45), `class_miss_flags.csv` (675 = 45×3×5), `dos_bf_analysis.csv` (90), `activity_coverage_by_fold.csv` (13), `selection_strict.json` (= `selection.json`), `selection_lenient_diagnostic.json` (diagnostic only), `selection_strict_vs_lenient.csv` (15 strict + 3 lenient rows), and `analysis_addendum.md` (discloses winner, strict-vs-lenient, 112A exact bounds, A/B activity/support split, fold counts, all three eligible candidates' fold-zero seeds, boundary). Every numeric cell of these tables equals independent recomputation.

`docs/113-M3稳定性训练报告.md` (458 lines; SHA `aa68274f…`; 65 local links, 0 broken) was verified table-by-table against independent recomputation:

- §3.2 main 15-candidate table: order, mean/std/worst F1, mean accuracy, DoS/BF mean recall, OOF zero-recall seed lists, cost ms/1000, params, eligibility and strict ranks — all match.
- §3.3 eligible table (3 rows) and §3.4 ineligible table (12 rows): values/reasons/failing guard classes match.
- §4.1 (3 eligible × 3 seeds) and Appendix A (45 candidate-seeds): fold F1, worst-fold F1 and fold, DoS/DDoS and BruteForce fold recalls — all match.
- §4.3 and Appendix B: winner per-seed×fold 5-class recall (two identical tables) and precision — all 180 values match.
- §5.1 whole-class-miss counts and Appendix C (39 fold-scope events: fold_a 22 / fold_b 17) and Appendix D (8 OOF BruteForce events) — exact event sets and supports.
- §5.2 14-row 112A table: exact flag set and A/B/OOF recalls.
- §6.2 15-candidate DoS/BF fold and OOF mean recall table — all match.
- Evidence boundary: no G1/G2 performance claim (all G1/G2 mentions are negations/out-of-scope statements); no independent-validation/sealed-test claim; old frozen test absorbed into development folds; no old-test tuning artifact; limitations state 2-fold shared sessions/hosts, weak labels, minute_start simulated availability, M5 blocked; M4 not started; audit_113 marked pending (this report supersedes with the final PASS).

`results/p2/113_m3_manifest.json` (SHA `70ff3b7a…`) verified: scope (90 runs, 0 failures, OOF 704,192, fold supports, protocol/fold-table/prepared hashes, CPU 3 jobs × 4 threads), 7 frozen code hashes = run manifest = current files, helper code hashes, 28 artifact SHA-256+byte entries (docs 113/112A/112, run files, analysis), docs/113 hash consistent in both `docs` and `artifact_hashes`, audit pending, boundaries; selection/guard fields equal independent recomputation (winner, 3/12 eligibility and order, 15 candidate entries, whole-class-miss counts, fold-zero 13/18, all 3 eligible with fold-zero, 112A bounds and 14 cases, guard means and worst-fold mean/min); checksum-incident record equals facts. No mismatch found.

## 9. Manifest, checksums and checksum incident

Run directory: **450 regular files**, **449 hashed** (all except `checksums.txt`), `checksums.txt` 449 lines, all valid 64-hex SHA-256 and matching; `checksums.txt` SHA-256 `8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51`; coverage includes prepared/, predictions/, logs/, checkpoints/, results/, analysis/, manifest/summary/selection/report, POST_RUN_NOTES.md, checksums_regeneration.json.

Integrity incident (fully documented; independent verification confirms no data impact):

- The executed/frozen `m3_train.py::_write_checksums` appended the hashlib object repr instead of `hexdigest()`; the original run-level checksums.txt had **433 malformed lines** and no valid 64-hex lines. `prepared/prepared_checksums.txt` was always valid (11/11).
- A transient post-run fix edited `m3_train.py` to `71c734d9…`; per lead direction it was restored to the executed hash `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` = `manifest.json.code_sha256["m3_train.py"]` = current file. The auditor independently confirmed the only difference was `_write_checksums` `h` → `h.hexdigest()`: reversing that single expression in the current file yields exactly the manifest hash `52af8e41…`.
- A standalone helper `scripts/p2/m3_regenerate_checksums.py` (SHA `f6e30e4f…`) regenerated valid checksums for every run file except `checksums.txt`; `checksums_regeneration.json` (SHA `4f4e60fa…`) and `POST_RUN_NOTES.md` (SHA `ef95c2a5…`) record root cause, coverage, unchanged-data list and the fact that the malformed original was overwritten before a backup was preserved. No malformed backup is available and none was fabricated.
- Post-run notes state no prediction/result/log/checkpoint/analysis/manifest/summary/selection data changed during regeneration. Independently, every run JSON's embedded log/prediction/checkpoint hashes match current files; prepared checksums match; `summary.json`/`selection.json` match saved predictions via the run's recompute and via this audit's independent recomputation; `analysis/` outputs match independent recomputation; manifest and docs hashes match.

**WARN (non-blocking, process/documentation):** the original malformed checksums.txt has no preserved backup (overwritten during an earlier repair attempt); the incident is transparently documented and all final checksums verify. Run-level checksums are therefore a post-run regenerated artifact rather than the original training-entry output; this is disclosed in docs/113 §8 and POST_RUN_NOTES.md.

Frozen dir: no writes occurred during this audit; `m3_train.py` hash equals manifest; all 7 manifest code hashes match current files; run checksums recomputed and verified at audit time.

## 10. Tests

- M3 tests: **34 tests, OK** (11.9 s), exit 0 (`tests_m3.log`).
- Full p2 discover: **163 tests, OK** (167.4 s), exit 0 (`tests_discover.log`).

## 11. Caveats and evidence boundaries

- **Development-only**: 2 batch-grouped folds; capture batches are disjoint but sessions/hosts/services are shared across folds; not independent replication.
- **Weak labels** (CICIDS2017 flow-level) and **`minute_start` simulated availability**; public data cannot establish real second-level availability.
- Old frozen test is absorbed into development folds; no sealed-test score; OOF is not comparable to the old fixed 3-split test.
- **Strict eligibility uses pooled OOF** as pre-registered; per-fold whole-class misses are extensive (DoS 13/45, BF 18/45 candidate-seeds), and all three eligible candidates — including the winner — have at least one fold-zero guard seed. The winner ranking must not be read as a stability/usability promise; docs/113 recommends GPT review before M4.
- XGB seeds are deterministic for fixed seed/order; 3 seeds are reported but are not independent evidence for XGB.
- No OOF post-selection/threshold tuning; no G1/G2 experiments; M4 not started; M5 blocked.
- The audit did not re-train models or rebuild the prepared feature tensors; it verified prepared cache hashes and all downstream predictions/metrics/selection/analysis.

## 12. Final verdict

**PASS** on all substantive audit checks: 90/90 tasks with 0 failures, 45/45 OOF predictions fully valid with identical keys/supports, independent metrics and strict selection reproduced exactly (winner **C4-zero-service-attrs**; eligible C4-zero-service-attrs, C2-activity-equal, C0-GAT), guard-class fold collapse and 112A warning independently quantified and disclosed, all companion analysis tables and all docs/113 numeric tables verified, consolidated manifest and run checksums verified. One non-blocking WARN: original malformed run checksums lacked a preserved backup (documented; final checksums regenerated and fully verified). No edits outside `results/audit_113/`; no campaign/training/config/doc modification; no git commit.
