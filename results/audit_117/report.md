# Independent audit 117 — M4-B first-batch run, 116B diagnostics, structure/temporal plans, docs/118 + docs/116B

Audit directory: `results/audit_117/` (exclusive write scope; the auditor edited nothing outside it).
Auditor: independent verifier `p2-verifier` (delegated by lead). Audit window: 2026-12-30 20:01:46–20:20 (Asia/Shanghai); final verifier run **63.5 s**.
Inputs: `results/p2/m4b_20261230_1930/`, `configs/p2/m4b_protocol.yaml`, `scripts/p2/m4b_*.py`, `tests/p2/`, `results/p2/116b_m4a_diag_20261230_1930/`, frozen `results/p2/m3_20261230_1400/` (+ prepared), `results/p2/m4a_20261230_1640/`, `configs/p2/m3_folds.csv`, five raw TrafficLabelling CSVs, `../毕设独立复核-114B/`, `docs/118`, `docs/116B`, `docs/116`.

## 0. Verdict

**PASS on all substantive checks: 37 PASS, 0 FAIL, 1 INFO, 2 non-blocking WARN** (exit 0, 63.5 s, `check.txt`).

The M4-B run is technically complete and independently reproducible; the reported results are supported by per-row recomputation; the scientific conclusion is correctly negative/mixed and not overclaimed; 116B's errata and diagnostics reproduce; structure and temporal are correctly bounded as untested proposals/interface checks; M3/M4-A and docs/116 are untouched. Two documentation/metadata items should be corrected or annotated (details in §2); neither affects any result, table or recommendation.

## 1. Hash bindings at audit time

| item | SHA-256 |
|---|---|
| `docs/118-M4B首批架构实验与时序方案.md` (263 lines, 34,740 B, 54 links / 0 broken) | `89f1a73b2d2b6975cb1d6917fc472e01f204807a70b05d20f278409226bdb47c` |
| `docs/116B-M4A勘误与分类诊断.md` (364 lines, 44,385 B, 37 links / 0 broken) | `095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab` |
| `docs/116-M4A实验报告.md` (unchanged) | `80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf` |
| M4-B `checksums.txt` (139/139 OK; covers all 139 regular files except itself) | `1ec1f2c1feb45ed30451a2707792fefde477872b287bd3f6d4c0d2eda13d7211` |
| M4-B `run_manifest.json` | `04ee6599249eb13729501a4217f84643ec1badf136b54033b4d9fd00e80d1e3a` |
| M4-B `checksums_info.json` | `5ca99ad0e66cc051a193e56a76778fd6c9d81803cae7f0ea25e58eaa05efa2ab` |
| `configs/p2/m4b_protocol.yaml` = `config_snapshot.yaml` | `6870d1079d6bccd742daa5e4cfc01cbf28cb73ce3af528d38611501d6af2bb76` |
| M4-B `technical_verification.json` | `5b4fa1529adf9a6b1ceca7513f5743a928db80198246d32e9a1652b56b1a0edd` |
| M4-B `independent_review.json` | `53ccde37d567d0594bd5211bbbfa1a0d116ef7ace18dc0130000145a64c8e99f` |
| M4-B `pilot_verification.json` / `preflight.json` | `18719d52…` / `082ed9c8…` |
| M4-B `structure/structure_checks.json` / `temporal/coverage_checks.json` | `2da3b7d2…` / `fc299100…` |
| 116B `checksums.txt` (13/13 OK) / `verification.json` (30/30) | `97355825…` / `a64b428e…` |
| M3 `checksums.txt` (449/449 OK) / prepared (11/11 OK) | `8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51` / `947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482` |
| M4-A `checksums.txt` (60/60 OK) | `5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138` |
| `scripts/p2/m3_train.py` | `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` |

## 2. WARN items (non-blocking, to correct or annotate) and minor observations

**WARN-1 — internal `n_replay` metadata says 7, actual G0 checkpoints = 6.** `technical_verification.json` has `"n_replay": 7` and `"n_c4_replay_checkpoints": 6`; the value 7 is hardcoded at `scripts/p2/m4b_verify.py` line 842 (`"n_tasks": len(tasks), "n_replay": 7, ...`). The same JSON's `g0_replay.n_checkpoints = 6`, `independent_review.json` G0 `n_checkpoints = 6`, `m4b_g0_replay.json` `n_checkpoints = 6`, `preflight.json` `g0_replay.n_checkpoints = 6`, and this audit's independent reload/replay confirm **6 G0/C4 checkpoints** (plus 12 new tasks; 18 total). `m4b_summary.json` copies `n_replay=7`. No table, replay result, checksum or docs/118 numeric claim uses 7 (docs/118 says 6 frozen checkpoints; internal review says 6). Recommend either correcting the script/JSON (which changes run hashes) or adding one erratum sentence in docs/118 §7.1/§9.2 noting that `technical_verification.json`'s `n_replay=7` is a hardcoded label typo and actual G0 replays = 6/6 (verified independently). No scientific/technical effect.

**WARN-2 — the "20.2–63.3 s per task" range mixes two timers.** docs/118 §4.6 and §8 report "每任务 20.2–63.3 s" (and estimate 6 runs ≈2.0–6.5 min). The two disclosed timers give:
- internal `run_one_task` wall (result JSON / `m4b_cost_table.csv` `elapsed_wall_s`): **20.233–59.801 s** (min G1a 3407/B, max G1a 42/B); G1 internal **29.976–54.938 s**, mean 42.915 s → 6 runs = **2.02–5.98 min**;
- task-level wrapper wall (`m4b_task_status.csv` / `run_manifest.json` task `elapsed_wall_s`): **23.731–63.339 s**; pilot 230.604 + remaining 312.070 = **542.674 s** (wrapper sum); internal total is 502.916 s; pilot internal = 217.506 s.
The documented range takes its lower bound from internal (20.2) and upper from wrapper (63.3); no single timer spans 20.2–63.3. "G1 30.0–54.9 s", "mean ≈4.3 min" (6×42.915 s) and 217.5 s are internal; 542.7 s is wrapper; both are disclosed and the cost table's mean wall uses internal. The 6-run estimate **2.0–6.5 min is conservative** relative to either consistent timer (internal 2.0–6.0 min; wrapper 2.4–6.3 min), so the next-batch recommendation is unaffected. Recommend wording such as "外层任务墙钟 23.7–63.3 s（合计 542.7 s）/ 内部计时 20.2–59.8 s（pilot 四任务 217.5 s）" and keeping 2.0–6.5 min explicitly as a conservative estimate.

**Minor observations (no correction required, recorded for completeness):**
- `arch/failures/` does not exist in the official run (no failures were archived); `failures.json` has `n_failures=0`, `failures=[]`, `archived_interrupted_tasks=[]`. docs/118's "arch/failures/ 为空" is vacuously true; could be reworded "无 arch/failures 归档（0 失败）".
- 116B's 13/13 checksums cover all regular files except `checksums.txt`, `diagnose.py`, `manifest.json` (i.e. the 13 outputs + RUN_COMMANDS); `diagnose.py`/`manifest.json` are present but not checksummed. 116B `verification.json` checks the digests/hashes it claims; no mismatch found.
- Two wall timers (task wrapper vs internal result) are a consistent design across M4-B (`m4b_task_status.csv` uses wrapper; `m4b_cost_table.csv` uses internal); the audit verified each table against its own source and confirmed docs' 542.7/230.6/312.1 vs 217.5 attribution.

No other mismatch was found: **0 FAIL checks**.

## 3. Technical verification (independently recomputed from raw evidence)

- **Scope/contracts.** `configs/p2/m4b_protocol.yaml` = `config_snapshot.yaml`; only G1a/G1 (6+6 new runs), G0 6-checkpoint replay, pilot 4 (included in 12), remaining 8; fixed order; seeds 42/2027/3407; folds A/B; no G2/homograph/no-service/G1_no_graph/VM/online/long/full-retrain/M5 in the matrix. `task_matrix.json` = 12 new + 6 replay-only; `excluded` lists all unstarted controls.
- **Tasks.** `run_manifest.json` status `complete`, 12/12 tasks ok, 0 failures, `all_twelve_complete=true`; G1a 6 + G1 6; 4 pilot tasks all seed 42 (G1a A/B, G1 A/B). Every task's result, log, per-run parquet, checkpoint and order trace exists and matches its manifest hash; result identity, params (87,909 / 91,109; 45/47 tensors), protocol hash, run id and task-key formula all match. `failures.json` empty; no `arch/failures` archives.
- **Pilot sequencing.** Pilot 4 results were written 19:42:53–19:45:49, pilot gate passed at 19:46:07, remaining 8 results at 19:46:38–19:51:15; `pilot_verification.json` all_passed (4 tasks; internal sum 217.506 s). No score-based gate: only technical verification.
- **Resume.** `arch/resume_console.log` (hash matches manifest) has 12 `SKIP verified complete` lines and 0 training lines; all result/checkpoint mtimes precede the resume start 19:53:13; manifest records 12 skipped / 0 retrained (139.48 s with full re-verify). Task-level resume only.
- **No external training.** Only two `results/p2` dirs created after 19:20: `m4b_20261230_1930` and `116b_m4a_diag_20261230_1930`; only expected M4-B scripts/config/tests and docs/118+116B changed; arch artifacts only G1/G1a (12 checkpoints); no G2/homograph/no-service/G1_no_graph/temporal-model/VM/long/full/M5 artifacts or run dirs.
- **Params/inputs.** Fresh builds: G0 86,821 params / 42 tensors; G1a 87,909 / 45; G1 91,109 / 47 (G1 `flow_encoder` 3,200). Prepared views rebuilt from frozen cache: 301 target windows per fold (fold_a fit 142 + val 159; fold_b fit 159 + val 142 = 602 model views), 99-dim flow, host 2, service 3, `service_x` all zero, four relations, `target_order` ascending per split. G0/G1a/G1 view digests are identical per fold and match all 12 task `input_digest` values. **No incoming supervised flows = 0**, and no incoming flow nodes at all (including context) in all 4 fold/split views; unique OOF supervised = 704,192.
- **Order traces.** 12/12 traces, 198 epochs total (sum `epochs_run`), every epoch equals the fixed plan = `target_order`-sorted windows (first/last 5, target-order lists, plan/actual digests, unique/set checks all match); trace task_key/input_digest match results; `training_order=fixed`; no shuffle/RandomState in `m4b_train.py`. Pilot and remaining tasks all fixed.
- **Gradient probes.** Preflight evidence on real training batches: 6/6 tasks all required grads nonzero finite; G1 `flow_encoder.weight` norm 1.99498 and `bias` 0.41174 present, graph branch active; G1a/G0 `flow_branch_grads={}`. **Independent re-probe** (fresh models, real fold_a val batch via project forward): G1 flow_encoder weight/bias gradients present and all required grads nonzero; G1a/G0 none. This confirms G1's flow branch is active; it does not by itself prove performance benefit.
- **Preflight/internal checks.** preflight 75/75, all_passed; architecture-mismatch refusals 6/6; 5/5 fault injections rejected; no-incoming 0; G0 replay 6 checkpoints/2,112,576 rows/0 flips/0.0; recovery test task-level skip; pilot all_passed. Technical verification 12/12 passed; independent review all_passed, failures [].

## 4. Independent weight + prediction replay

Reloaded each checkpoint into a freshly built model of the explicit architecture (`torch.load(weights_only=True)`, strict key check) and replayed the full prepared validation views; compared to saved per-run predictions on keys.

| group | checkpoints | rows | max abs prob diff | class flips | key missing/extra | y mismatch |
|---|---:|---:|---:|---:|---:|---:|
| G1a/G1 new tasks | 12 (6 + 6) | 4,225,152 | **0.0** | **0** | 0 / 0 | 0 |
| G0/C4 frozen | 6 | 2,112,576 | **0.0** | **0** | 0 / 0 | 0 |
| **total** | **18** | **6,337,728** | **0.0** | **0** | **0 / 0** | **0** |

- Per-task rows: 227,699 on fold_a and 476,493 on fold_b; per-arch 2,112,576 rows; per-task max diff 0.0 and flips 0 for all 18 tasks. Model params on reload: 87,909 (G1a), 91,109 (G1), 86,821 (G0).
- Saved OOF: 6 new files + 3 frozen G0 files, each 704,192 rows, exact manifest key order, fold_a 227,699 / fold_b 476,493; supports Normal 347,698 / Scan 36,269 / DoS 304,275 / BruteForce 13,833 / WebAttack 2,117; probabilities finite, sum=1 (max dev ≤ 2e-7), pred=argmax; each new OOF equals the concatenation of its two per-run files; hashes match `run_manifest.oof_files`.
- Internal evidence cross-check: TV tasks 12/12 passed with 0.0/0; IR G0 6 checkpoints/2,112,576/0/0.0; `m4b_g0_replay.json` 6/2,112,576/0/0.0. Audit replay agrees exactly.
- Pilot tasks are included in the 12 new tasks (4 pilot + 8 remaining); G0 replay is separate (not in the 12-task list), reported separately in `oof_files`/`g0_replay` and `arch/replay/g0_replay.json`. The only metadata discrepancy is WARN-1 (`n_replay=7`).

## 5. Scoring recomputed from per-row predictions (not summary JSON)

**Main 704,192 table — 36/36 rows, all 40 fields, 0 mismatches.** Mean of 3 seeds' OOF Macro-F1:

| arch | mean Macro-F1 | per-seed (42/2027/3407) | accuracy | DoS recall | BF recall | FTP A recall | SSH B recall | normal FP rate |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| G0/C4 | **0.844029** | 0.759103 / 0.910950 / 0.862035 | 89.1696% | 78.2222% | 53.7603% | 89.4027% | 5.7939% | 0.8533% |
| G1a | **0.694179** | 0.825370 / 0.612309 / 0.644859 | 62.1981% | 15.4319% | 54.6182% | 90.4024% | 6.4609% | 0.3965% |
| G1 | **0.820873** | 0.896401 / 0.763003 / 0.803215 | 94.4424% | 90.3622% | 42.1480% | 61.7356% | 15.7877% | 0.3774% |

- Supports 347,698 / 36,269 / 304,275 / 13,833 / 2,117; sample stds 0.077508 / 0.114774 / 0.068430; worst seeds 42 / 2027 / 2027. All per-seed and mean rows match.
- **Paired deltas — 189/189 rows, 0 mismatches** (fold, per-seed OOF, OOF-3-seed mean, 6 cells, fold-specific 3 cells; A/B/delta, mean, ddof=1 std, worst cell, positive counts, direction): G1a−G0 OOF mean **−0.149850** (6-cell −0.071127); G1−G1a **+0.126694** (OOF 3/3 positive; 6-cell +0.067137, 4 positive/2 negative); G1−G0 **−0.023156** (6-cell −0.003990). Other OOF means: accuracy −0.269715 / +0.322443 / +0.052728; DoS −0.627903 / +0.749304 / +0.121400; BF +0.008579 / −0.124702 / −0.116123; normal-FP rate −0.004568 / −0.000191 / −0.004759.
- **Per-fold diagnostics — 18/18 rows, 60 fields each, 0 mismatches.** A fold: DoS 11,286 / FTP 7,936; B fold: DoS 292,989 / SSH 5,897. Zero recalls: G1a 3407/B BruteForce **0.0** (0/5,897); G1 2027/A DoS **0.021265** (240/11,286); G0 pre-existing zeros 2027/A DoS 0 and 3407/B BF 0 (42/B BF low 0.049856). G1a 3407/B: DoS 292,663→Normal, 326 correct; BF 0 correct (4,886→Normal, 1,011→Scan); normal FP 3,595 (2.1684%); attack→Normal 297,594 (95.78%). G1a 2027/B: DoS 289,849→Normal, 3,140 correct; BF 102/5,897. G1 3407/B: DoS 250,324 correct / 37,669→Scan / 4,996→Normal; BF 383 correct / 4,731→Normal / 783→Scan; type confusion 38,488 (12.3876%). G1 2027/A: DoS 240 correct / 10,015→Normal / 197→Scan / 306→BF / 528→Web; attack→Normal 16,525/45,795 (36.0847%); normal FP 3,135 (1.7234%). G1 42/A Macro-F1 0.792776 < G1a 42/A 0.898343.
- **Confusion matrices — 90/90 rows, 0 mismatches** (3 archs × 3 seeds × 2 folds × 5 true classes; full 5×5 verified via supports/counts).
- **Anomaly table — 27/27 rows, 0 mismatches.** OOF denominators attack 356,494 / normal 347,698 (A 45,795/181,904; B 310,699/165,794). G1 3407/B type confusion 38,488; attack→Normal 9,727 (3.1307%); normal FP 206 (0.1243%). OOF 3-seed means: G0 20.1503% / 79.8497% / 0.8533% / 0.4110%; G1a 73.8201% / 26.1799% / 0.3965% / 0.4642%; G1 6.5038% / 93.4962% / 0.3774% / 4.1062% (attack→Normal / anomaly recall / normal-FP / type confusion). Correctly labeled a diagnostic, not alarm-level.
- **Cost/param table — 21/21 rows, 0 mismatches.** Params 86,821/87,909/91,109 (42/45/47 tensors); means: best epoch 7.33/10.33/10.67, epochs 13.33/16.33/16.67, train 56.81/39.84/41.81 s, internal wall 58.41/40.90/42.91 s, peak RSS 4131.7/5337.9/5373.0 MB, inference per 1,000 flows 0.003950/0.002393/0.002469 s. G0 from frozen M3 results (not retrained); task-level wrapper sum 542.674 s vs internal 502.916 s (see WARN-2).
- **Fold-equal — 24/24 rows; group-equal — 36/36 rows, 0 mismatches.** Fold-equal macro G0 **0.744995** / G1a **0.673868** / G1 **0.741005**. Directed communication groups rebuilt from the five raw CSVs: **148,278** groups (A 67,696 / B 80,582), no group spans folds, largest 17,868, per-flow weight 1/group-size, all 704,192 rows mapped; group-equal macro G0 **0.688841** / G1a **0.650467** / G1 **0.727229**. Both are diagnostics only; main table remains 704,192.
- **Internal review genuineness.** TV/IR `all_passed=true`, `failures=[]`, table mismatches 0 (main 774, paired 732, per_fold 1,062, anomaly 351, cost 204, fold_equal 60, group_equal 72 compared); independent recomputation above found **0 true mismatches**. Per-fold diagnostics contain exactly **72 null cells** (fold-specific A/B fields); `m4b_verify.py` compares NaN==NaN (`_isna_scalar`/`close`). The prior `all_passed=false` was therefore only the NaN comparison bug; no real difference is masked.

## 6. Structure controls (untrained; 90/90 + tests)

- `structure_checks.json`: status ok, failures [], **90/90** unique checks true; stored outputs 29 + 6 + 11 = **46** tests OK; independent rerun of `test_models.py` (29), `test_graph.py` (6), `test_m4b_structure.py` (11) all exit 0/OK; `test_m4b_arch.py` 17 tests OK in preflight log; temporal 10 tests OK (→ new tests 17+11+10 = 38). docs counts consistent.
- **Implemented + interface/synthetic-tested, not trained:** G1_no_graph, G2a, G2b. Registered/active (public_5class D=99): G1_no_graph 91,109 / 3,429; G2a 91,109 / 39,461; G2b 134,309 / 56,901 (G2b register +43,200 vs G2a; 67 tensors). G1_no_graph: 8 GATConv built, 0 forward calls; 87,680 graph-branch params / 41 tensors inactive; isolated-flow output diff 0.0 vs no_graph, full-graph diff 1.360884; active 3,429 = flow_encoder 3,200 + LN 64 + classifier 165; no graph-branch gradient, flow path gradient active. G2 role/edge-order: edge-order logit diff 0.0 (G2a/G2b); missing/duplicate reverse edges rejected; roles built from raw endpoints.
- **NOT implemented:** homogeneous GAT (no registry/config/entry; build rejects `homogeneous`/`G1_homogeneous`), service-removal control (no variant/builder; G1 forward accepts a service-less input probe only; C4 zero-attrs probe active 56,549 vs service-removed 39,525; logits diff **0.873738**; C4 zeroing is not a substitute for topological removal; G1 91,109/57,445 active; 4 service-relation GATConv modules = 43,456 registered params arithmetic only, not a control). G3 gated_not_run; G4 deferred. No performance metrics are claimed for any untrained control.

## 7. Temporal plan (proposal only; coverage + synthetic tests)

- `coverage_checks.json` **48/48** pass, exit 0; `test_m4b_temporal.py` **10/10**, exit 0 (independently rerun: 10 tests OK). No training, no weights, no per-method performance metric.
- Counts recomputed from CSVs/target history: **1,481** grid minutes, **12** segments (6/fold), 5 sessions, **301** target windows, **1** empty window (1,480 observed); **1,820,491** available observations (**1,820,455** canonical five-class, from frozen 114B; 36 difference), 837,374 target nodes = 704,192 OOF + 133,182 context; **1,179** non-target windows (517 before first target + 11 between + 651 after) with **983,117** flows; causal non-target windows available = **528**. Target 301/301 have earlier same-segment observation (min 8, max 291); non-target exposure = **77.07%** of prior windows / **53.76%** of prior flows (docs "77.1% / 53.8%"). Cold start: 16,630 = **2.36%** (A 3.67%, B 1.73%); Normal share 87.61% (14,570/16,630); fold_a attack cold-start support 0. Host-window recurrence **72.14%** (80,728/111,910), flow-weighted **96.20%**, stable host-segment **52.95%**; gap median 2 / p90 44 / max 390, >60 = 7.57% of recurrent host-windows, OOF historical flows >60 = 0.22%; 301/301 raw source-host sets = prepared host keys; local host index changed in 16,495/16,896 (**97.63%**) same-segment repeats; memory estimate 32-dim float32 × 7,083/11,036 hosts = 0.91/1.41 MB. Plan includes GRU on 32-dim host memory, E=60 expiry, BPTT 16, one update per window, 76/99 control matrix, zero-reset variant, isolation design; all clearly proposed/analytic.
- **Upstream gap is correctly stated:** the prepared cache has only 301 target graphs; the 1,179 non-target windows must be built with strict v2 before a formal temporal experiment; 301 target graphs must not be treated as a natural sequence. Synthetic tests prove state semantics only, **not** model benefit; docs say so and do not claim benefit. `schedule-supported` clock remains a limitation (not a claim).

## 8. 116B errata/diagnostics (independently recomputed from M4-A saved predictions)

- Integrity: 13/13 checksums OK; `verification.json` **30/30** passed; manifest 30/30; frozen M4-A 60/60, M3 449/449, docs/116 `80ad2d75…`; no retrain/no weight loading/no frozen modifications; only `docs/116B` and the 116B run dir added.
- **Confusion/binary facts — 225/225 confusion rows and 12/12 binary rows match.** 3407/B DoS 292,989 → **347** correct / **292,642** Scan / **0** Normal; Normal 165,794 → **37,760** FP (22.7753%; 37,211→Scan); Scan precision 11,170/341,928 = **3.2668%**; attack→Normal 130/310,699 (0.0418%), anomaly recall 99.9582%, type confusion 293,547 (94.4795%); 2027/A DoS 11,286 → **11,093** Normal / **193** BF / **0** correct; attack→Normal 11,819/45,795 (25.8085%), type confusion 193 (0.4214%), normal FP 0.
- **Scan probability fold_b — 15/15 rows match.** 3407/B DoS p_Scan median 0.998565 / p90 0.999986; Normal median 0.000724 / p90 0.999998; 37,111 (22.38%) Normal with p_Scan≥0.5; predicted Scan 341,928, true Scan 11,170.
- **Epoch logs — 77 logs** (10+15+20+10+15+7); re-reading the jsonl and applying the pre-registered selector rule (strict >1e-5 improvement, earliest best, patience 6) reproduces all six best_epoch/epochs_run (4/10, 9/15, 14/20, 4/10, 9/15, **1/7**); all early_stop; 3407/B saved state is epoch 1; 116B `run_epoch_verification.csv` 6/6 agrees.
- **2×2 interaction — 42/42 cell rows and 22/22 summary rows match** (all_6 8 + fold_a 7 + fold_b 7 = 22 data rows + 1 header). All-6 means: Macro-F1 **−0.099065**, accuracy −0.083947, DoS −0.208150, BF −0.174223, normal-FP rate +0.027186, FTP +0.143103, SSH −0.491549. Macro interaction cells **2 positive** (42/B +0.153425, 3407/A +0.003324) / **4 negative**; only **42/B** has both Macro-F1 and DoS interaction positive. SSH fold_b recall M4A **0.318750** > C4 **0.057939** < C1 **0.813351**. Direct M4A−C4 OOF mean **−0.091390** vs 6-cell interaction **−0.099065** (different quantities, both negative). All six runs retained; no score-based stopping.
- docs/116B content/links: 364 lines, 37 links / 0 broken; all key claims and errata reproduced, including "three seeds × two folds = six runs", no retrain/no weight load, 22 rows, 2+/4−, only 42/B, SSH ordering, direct-vs-interaction separation, scope/limitations, and M4-B status left to lead/118. No correction needed for docs/116B.

## 9. docs/118 review

PASS on content, links and claims: SHA `89f1a73b…`, 263 lines, 34,740 B, **54 links / 0 broken**; §9.1 audit-pending text is expected at audit time and matches internal evidence (IR 54.77 s≈54.8, preflight 75/75, TV 12/12, checksums 139/139); referenced artifacts all exist; unique run dir; recoverable commands exist and `m4b_train.py` supports `--config/--resume/--seeds/--folds`; resume command matches manifest.

- **First screen** states planned 12 (G1a/G1 only; 2 folds × 3 seeds), completed 12/12 with 0 failures, 6 reused G0/C4 frozen checkpoints, blocked/unstarted list (G1+GRU untrained needing 1,179 non-target windows; homogeneous/no-service not implemented; G1_no_graph/G2a/G2b untrained; VM/online/long/full-retrain/M5 not started; M5 blocked), timing 542.7 s (9.0 min; pilot 230.6, remaining 312.1; pilot internal 217.5; round 19:25–19:59 ≈34 min; run dir born 19:25:38, last checksum 19:58:54), **one** next batch (G1_no_graph 6 runs with 2.0–6.5 min / 15–25 min estimates) and the mixed/not-better conclusion (G1 − G1a +0.126694 with 3/3 seeds positive; G1 0.820873 still below C4 0.844029; G1a 0.694179; no evidence G1/G1a stably beats C4; cannot replace C4 or rewrite M3 ranking).
- **Numbers:** ~186 key numeric tokens present; independent recomputation confirms main, per-seed, paired, per-fold diagnostics, anomaly means, cost means, fold/group-equal means, structure/temporal/test counts and all hash prefixes. No fabricated or unsupported metric found.
- **Limitations/no overclaim:** 2-fold dev/shared sessions/inner-validation early stopping/no sealed test; flow-level weak labels/no PCAP/no real second-level latency/not alarm-level; no stable advantage; zero-recall rule (G1a fails BF zero; G1 not "stable good"; G1 2027/A DoS 2.13%; G1 3407/B type confusion 12.39%); structure/temporal untrained/unimplemented/1,179 missing/clock schedule-supported; M3 frozen, M4-B not replacing C4/M4-A, group/fold/anomaly diagnostic-only, main fixed 704,192, no 1,820,455 extended table this round, no 703,736 fixed partition; next batch exactly one combination and all 6 retained; G0 replay not retrained. No positive overclaim tokens found (audit uses negations).
- **To correct/annotate before final freeze:** WARN-1 (`n_replay=7` erratum note or script/JSON correction) and WARN-2 (timing-range wording). Optional: `arch/failures/` wording. Any edit to docs/118 changes its hash; a short audit_117 addendum can bind the final hash and confirm only the stated text changed (as with 115/116).

## 10. Scope, limitations of this audit, and non-claims

- Independent replay uses the frozen prepared cache and the project's model factory/forward path (`m4b_arch`/`m3_models`), not a second model implementation; it independently reloads weights, verifies architecture keys/params, replays validation and compares to saved predictions. It does not retrain.
- 116B recomputation uses saved M4-A/M3 per-row predictions and logs; no inference/weight load was needed. 116B's 225 confusion rows, 12 binary rows, 15 Scan-probability rows, 77 epoch logs/best-epoch rule and 42+22 interaction rows were recomputed.
- Structure probes (logit diffs 1.360884/0.873738, active params, edge-order/role tests) and temporal coverage were validated from `structure_checks.json`/`coverage_checks.json` plus rerunning the unit tests; the preflight and structure runner scripts were not rerun because they write into the frozen run directory. Structure/temporal remain untrained/interface-only; no performance claim is verified or implied.
- Group-equal was independently rebuilt from five raw CSVs and the OOF manifest; fold-equal/main/etc. from saved per-row predictions. The 1,820,455 extended table was **not** computed by M4-B (not claimed in docs/118); only the canonical 1,820,455 count was cross-checked against frozen 114B.
- No training, no VM/online/long/full-retrain/M5 activity; no files outside `results/audit_117/` were modified by the auditor. `check.txt` is the authoritative check-by-check record; `manifest.json` binds inputs, summary and artifacts; `checksums.txt` covers `verify.py`, `check.txt`, `report.md`, `manifest.json` (4/4 verified).

## 11. Audit artifacts and reproduction

- `results/audit_117/verify.py` — independent verifier (run read-only with `.venv/bin/python -B results/audit_117/verify.py`; ~64 s; writes only `check.txt`).
- `results/audit_117/check.txt` — 37 PASS / 0 FAIL / 1 INFO / 2 WARN with expected/actual evidence.
- `results/audit_117/report.md` — this report.
- `results/audit_117/manifest.json` — input/run hash bindings, statuses, artifacts.
- `results/audit_117/checksums.txt` — SHA-256 of the four deliverables (4/4 verified).

**Verdict:** PASS on substance; M4-B run, 116B, structure/temporal plans and docs/118/116B are supported. The two WARNs (internal `n_replay=7` hardcoded label; mixed internal/wrapper timing range 20.2–63.3) should be corrected or explicitly annotated; neither changes any result, table, replay, or the single-combination next-batch recommendation. Safe to freeze after the lead's documentation update and a quick final-state addendum binding the new docs/118 hash.
