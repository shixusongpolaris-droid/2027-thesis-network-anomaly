# Independent audit 119 — G1_no_graph run, temporal index/preparation, docs/120 (+ 118A engineering fixes)

Audit directory: `results/audit_119/` (exclusive write scope; the auditor edited nothing outside it).
Auditor: independent verifier `p2-verifier` (delegated by lead). Audit window: 2026-12-31 09:57:50–10:20 (Asia/Shanghai); final verifier run **51.5 s** (intermediate runs 50–54 s). The audit caught three real finalization issues (5 stale checksum entries, index column count, stale review claims); the lead refreshed metadata and docs; this report binds the **final** state after re-audit.

## 0. Verdict

**PASS on the final state: 31 PASS, 0 FAIL, 1 INFO, 0 WARN** (exit 0, 51.5 s, `check.txt`). The single INFO is the expected “external audit pending” wording in docs/120 §6.1 (lead will replace it after this verdict and bind with an addendum).

The refresh is honest and complete: old metadata bytes are archived, the 5 derived verification files refreshed by the lead's 09:57 review are re-bound, **249 of 256 old entries are byte-identical**, 7 old entries changed by design (5 derived + `run_manifest.json` + `checksums_info.json`), 5 refresh-record files were added, 0 missing, and final checksums verify **261/261**. All model weights, predictions, logs, order traces, results, tables, temporal files, configs, scripts and snapshots are among the unchanged entries and independently re-verified. The G1_no_graph run, all tables, branch/identity evidence and temporal preparation are supported; docs/120's final claims match the artifacts.

## 1. Final hash bindings

| item | SHA-256 |
|---|---|
| `docs/120-G1无图对照与时序准备报告.md` (310 lines, 42,240 B, 41 links / 0 broken) | `6cc95f3cda9262d2017090e156178c5cb4289ce5d2cb8742b2bc2e853a7fe5f0` |
| run `checksums.txt` (261 entries, 261/261 OK) | `fa2e4f9a027b161754bceb55ab88de1bf59d07a3c2091d1b9c404aef51c43c78` |
| `run_manifest.json` (status complete; `finalization_refresh` block) | `1c7854216fe607d175ffa37961aaa9f762caa2365726cfc2737a1a4644593f33` |
| `checksums_info.json` | `bbd97d985fa65b0e63ce3db48c33a467839f2a4fc0b55c03a390546c08cc5607` |
| `technical_verification.json` (current, 09:57:39) | `529e6f06dc6516dce3245b8bd3281f1cf3b45823c42318f82ca93bfc293aae56` |
| `independent_review.json` (current, elapsed 29.25 s, 09:57:39) | `43d61b5a9b909f81281946e35ecf289ab64ec73f630fd967be389dea43021115` |
| `independent_review.md` | `54ce8f2658625d32a3014f8e5d998e92f55126d6645aed138fc48be5e21b2a42` |
| `m4b_nograph_g1_replay.json` = `arch/replay/g1_replay.json` | `ec24e1741fd85c02539e6001c171ec08eb478ba580d1d37e375f8bc9d9400bb2` |
| archived `old_run_manifest_4a843887.json` / `old_checksums_e3c2737e.txt` / `old_checksums_info_dbfa2ba3.json` | `4a843887…` / `e3c2737e…` / `dbfa2ba3…` |
| `arch/post_finalization_refresh/refresh_record.json` / `README.md` | `61c8b0f06be0bf49975614e16d935686a308665f7c8cc13d1ce61ace3d146c00` / `4af38bf71a53565ace4795261c187bd0e5df00168e1035ce809e6da543bfd05e` |
| `configs/p2/m4b_nograph_protocol.yaml` = `config_snapshot.yaml` | `83f21b72ac34444502edc08e25e17885ceb110f4c3954bed2c6f4e8460af2f1c` |
| preflight / pilot_verification / pilot_report / summary / train snapshot / report snapshot | `139b13db…` / `6b0aa89a…` / `457e6252…` / `a0e225cc…` / `1927a001…` / `e67e116c…` |
| `temporal_index.csv` / `temporal/checksums.txt` (39/39 OK) | `5eec87e8…` / `ac654e4f…` |
| frozen M3 449/449 / prepared 11/11 / M4-A 60/60 / M4-B 139/139 / 116B 13/13 / audit_118 15/15 / audit_117 final 14/14 | `8863527d…` / `947d3886…` / `5dd41d91…` / `1ec1f2c1…` / `97355825…` / `7025d86d…` / `b3827707…` |
| docs/119 / 118A / 118 / 116 / 116B (unchanged) | `2dacb698…` / `c901c9bf…` / `d0d586da…` / `80ad2d75…` / `09576789…` |

## 2. Finalization refresh and checksum accounting

- **Final checksums**: `fa2e4f9a…`, **261 entries, 261/261 OK**; the listed set equals all regular files except the root `checksums.txt` and the nested `temporal/checksums.txt` (the nested manifest itself verifies 39/39 from the project root). So the root manifest covers **261 of 262** regular files; the only unlisted regular file is `temporal/checksums.txt`. Docs/120 §2.3 says “除 checksums.txt 外全部文件”; adding “（含嵌套 temporal/checksums.txt）” would be pedantically exact, but the count and all 37 temporal data files + `temporal_index.csv` are covered and this is not a data-integrity issue.
- **Exact accounting vs old 256** (`e3c2737e…`): **249 old entries byte-identical**, **7 old entries changed by design** — the 5 derived verification files (`technical_verification.json` `1b937bf1…`→`529e6f06…`; `independent_review.json` `146b7a4c…`→`43d61b5a…`; `independent_review.md` `abe2f079…`→`54ce8f26…`; `m4b_nograph_g1_replay.json` and `arch/replay/g1_replay.json` `9dc32361…`→`ec24e174…`) plus `run_manifest.json` (`4a843887…`→`1c785421…`) and `checksums_info.json` (`dbfa2ba3…`→`bbd97d98…`) updated by the refresh; **5 added** refresh-record files; **0 missing**. The lead's “251 unchanged” is the **pre-refresh** count of the 5 derived files (251/256); after the refresh also updates manifest + checksums_info, 249 old entries remain byte-identical. docs/120 §2.3 states this correctly (“首次 251/256” and “旧 256 + 5 = 261”; manifest/checksums_info updated).
- **Archived old metadata**: `arch/post_finalization_refresh/` copies `old_run_manifest_4a843887.json`, `old_checksums_e3c2737e.txt` (256 entries), `old_checksums_info_dbfa2ba3.json`; all byte-identical to old hashes. `refresh_record.json` (61c8b0f0…) and README (4af38bf7…) record old/new hashes, mtimes, affected 5 files, old hashes recovered from old checksums, and the no-data-change statements; `refresh_record` correctly records pre-refresh changed=5/unchanged=251/missing=0 and the manifest/CI updates.
- **No data/weight/prediction/log/temporal/table change**: the 7 changed old entries are exactly the 5 derived files + manifest + checksums_info; all other 249 old entries are byte-identical (including every checkpoint, per-run/OOF parquet, log, order trace, result JSON, metric table, temporal artifact, config, script, snapshot). Full independent table recomputation below confirms tables are unchanged and correct. Our audit's checksums check also requires `changed == allowed_changed`, archived hashes, refresh-record consistency and current manifest/CI hashes — all pass.
- **No external training**: only `m4b_nograph_20261231_0930` created after 09:20; only m4b_nograph scripts/config/tests + docs/120 changed; checkpoints only G1_no_graph (6) plus frozen G1 replay predictions; no G2/homograph/no-service/GRU/VM/long/deploy/M5.

## 3. Scope, engineering fixes, snapshots, preflight

- **Scope**: exactly 6 new `G1_no_graph` runs (2 folds × seeds 42/2027/3407), pilot 2 (seed 42 A/B), remaining 4; `run_manifest` status complete, 0 failures, all_six, gate passed, replay_counts 12 (6 new + 6 baseline), frozen unchanged; failures.json empty; no archived failure dirs.
- **Pilot/gate**: pilot results 09:51:09/17 < gate 09:51:35 < remaining 09:51:41–09:52:09; pilot_verification exit 0/all_passed; gate re-ran pilot verification (exit 0, all_passed, report/verification present) before task 3; preflight gate fault tests 6/6 passed. No official resume/retrain.
- **Task artifacts**: 6× (result, log, per-run parquet, checkpoint, order trace, identity) + audit archive present and hash-matched; result identity G1_no_graph / graph_branch=false / fixed / 99-dim / registered 91,109; best/epochs 12/18, 10/16, 9/15, 11/17, 12/18, 22/28; order traces 6, **112 epochs** all fixed target_order sorted plan; 6 logs finite and selector rule reproduces best epochs.
- **Snapshots / 118A**: train snapshot 14/14, report 10/10: current source == snapshot == manifest (1927a001… / e67e116c…); current `m4b_report.py` `d3624092…`; 118A rebuild records old bound `632725f4…` vs current `d3624092…`, 15/15 outputs byte-identical, M4-B 139/139 unchanged, audit_118 15/15.
- **Dynamic replay counts**: TV/IR checkpoint_counts 6 new + 6 reused = 12, replay_counts unique_verified_checkpoints 12; no hardcoded `n_replay=7` in new verify script.
- **Prediction schema**: per-run parquet exactly 16 columns in required order (incl. `avail_window`, explicit p columns); OOF adds `oof_order`; per-key alignment against prepared manifest for window/label/fold/activity/batch/avail_window — 0 missing/extra/dup/cross-fold.
- **Preflight**: 43/43 all_passed; identity refusals 7/7; input/forward/backward/g1 replay/gate fault tests all pass.

## 4. Model/branch identity (independent)

- `G1_no_graph` contract: class G1Model, architecture G1_no_graph, **graph_branch=false**, registered **91,109**, participating **3,429** (flow_encoder 3,200 + LN 64 + classifier 165), unused graph branch **87,680**; 47 state tensors.
- Same-seed G1 vs G1_no_graph builds: 47/47 initial tensors identical. **6/6 trained checkpoints keep all 41 graph-branch tensors bitwise equal to seed initialization** while flow tensors changed. Identity refusals: G1 architecture, G1 trained weights, forged no_graph identity, graph_branch=True, wrong weight hash, missing identity, candidate G1 — all refused (7/7).
- Preflight real-batch forward hooks: GATConv/graph wrappers/graph_proj calls 0 in train and val; manual pure-flow logits diff **0.0**; legal-graph perturbation diff **0.0**. My independent forward on the fold_a checkpoint with real validation item: hooks for GATConv/graph_encoder/graph_proj **0**; manual pure-flow (`classifier(norm(ELU(flow_encoder(flow))))`) diff **0.0**; edge-permuted + host-perturbed legal graph logits diff **0.0**.
- Preflight synthetic and actual first-batch backward: flow grads nonzero/finite, graph grads None/zero, graph params bitwise unchanged (incl. weight decay); no equal-effective-capacity claim (docs explicitly denies).
- Independent audit cannot and does not claim graph-branch effective capacity equals G1's.

## 5. Inputs and independent reload/replay

- **Views rebuilt** from frozen prepared cache: A fit 142/val 159, B fit 159/val 142; 99-dim flow, host 2/service 3, service_x all zero, 4 relations, target_order ascending; val unique OOF 704,192 (A 227,699 / B 476,493); 837,374 flow nodes = 704,192 supervised + **133,182 contexts excluded**; supports 347,698 / 36,269 / 304,275 / 13,833 / 2,117. G1 and G1_no_graph digests identical and match all 6 result `input_digest` (f48ebe0d…/53edb3a2…).
- **Independent replay** (fresh model per checkpoint; identity-bound for G1_no_graph; strict load):

| group | checkpoints | rows | flips | max abs prob diff |
|---|---:|---:|---:|---:|
| G1_no_graph new | 6 | 2,112,576 | 0 | **0.0** (my replay; TV records 3.49e-10 on fold_b/42, well within 1e-5) |
| frozen G1 (M4-B) | 6 | 2,112,576 | 0 | **0.0** |
| total | 12 | 4,225,152 | 0 | ≤3.49e-10 |

- Key/y mismatches 0; G1 merged OOF Macro-F1 exactly **0.8964014801801279 / 0.7630030590239131 / 0.8032148324953138**; 6 new OOF files 704,192 each = per-run concat; 3 G1 replay OOF = frozen M4-B OOF; g1_replay JSON (6 checkpoints, 2,112,576 rows, 0 flips, 0.0, F1 exact) and OOF verification all_passed; TV/IR agree.
- **Resources/timing**: train 32.652 s, internal task wall 35.032 s, outer task wall 52.035 s, whole official invocation 127.687 s; per-task cost 3.319–4.310 GB RSS, inference 0.000238–0.000383 s/1000 flows.

## 6. Results recomputed from per-row predictions

**Primary contrast G1 − G1_no_graph** (704,192 OOF; G0 background only):

| metric (OOF 3-seed mean) | G1 | G1_no_graph | Δ G1−no_graph |
|---|---:|---:|---:|
| Macro-F1 | **0.820873** | **0.802717** | **+0.018157** (per-seed +0.111694 / −0.029508 / −0.027717; std 0.081011; 1+/2−) |
| accuracy | 0.944424 | 0.960024 | −0.015600 |
| anomaly recall | 0.934962 | 0.960332 | −0.025370 (0/3) |
| normal FP rate | 0.003774 | 0.010889 | −0.007114 (0/3; G1 lower) |
| type confusion rate | 0.041062 | 0.028678 | +0.012384 |
| DoS recall | 0.903622 | 0.938973 | −0.035351 |
| BruteForce recall | 0.421480 | 0.627605 | −0.206125 (0/3) |
| FTP recall (fold_a) | 0.617356 | 0.859291 | −0.241935 |
| SSH recall (fold_b) | 0.157877 | 0.315810 | −0.157933 |

- **All tables verified** (current IR also 15 families 0 mismatches): main **36/36 rows** (G1 0.820873, G1_no_graph 0.802717, G0 0.844029; per-seed G1 .896401/.763003/.803215; G1_no_graph .784707/.792511/.830931), paired **122/122** (6-cell mean **−0.001049**, 3+/3−; fold-equal **−0.001049**; group-equal **+0.096648**, 3/3), per-fold diagnostics **18/18 × 77 fields** (A DoS 12.39% vs 29.42%; A FTP 61.74% vs 85.93%; B DoS 93.37% vs 96.38%; B SSH 15.79% vs 31.58%; **2027/A FTP G1 739 correct / 6,176→Normal vs no_graph 6,830 / 858→Normal**; **3407/B DoS→Scan 37,669 vs 8,076**), confusion **180/180**, five-class **180/180**, anomaly **36/36** (G1 attack→Normal 6.5038% / recall 93.4962% / FP 0.3774% / type 4.1062%; no_graph 3.9668% / 96.0332% / 1.0889% / 2.8678%; G0 20.1503% / 79.8497% / 0.8533% / 0.4110%), highlights **45/45**, same-key 2×2 **60/60** (both correct 650,745.5; only G1 14,310.3; only no_graph 25,295.7; both wrong 13,840.6; anomaly-miss 6,748.3 / type-confusion 6,756.0), fold-equal **12/12** (G1 0.741005 vs no_graph 0.742054), group-equal **36/36** (148,278 directed groups rebuilt from raw; A 67,696 / B 80,582; G1 0.727229 vs no_graph 0.630581; per-seed .806252/.614653/.760782 vs .614656/.601770/.675317), stability **42/42** (G1 and G1_no_graph pass zero-recall; G0 background fails pre-existing 2027/A DoS 0 & 3407/B BF 0; G1 min DoS 2.1265% / BF 6.4948%; no_graph min DoS 16.9236% / BF 14.7872%), cost **13/13**, task_status **15/15**, g1_replay **9/9**, context **37/37** (frozen audit_118 inference_only; OOF changed 299,838 = 14.1930%, only-full 208,130, only-muted 67,792).
- **Table conventions confirmed from saved CSVs**: main mean rows sum n/supports/counts and average rates, precision nanmean, f1 mean with zero-pred f1=0.0 (G0 2027/A DoS precision None); confusion mean rows sum support/diag/pred counts and recompute recall/precision/f1 from sums (e.g. G1 fold_a Normal 545,712 / 542,198 → precision 0.9392174); five-class mean rows sum support/pred_count/TP and recompute; anomaly mean rows sum attack_total/normal_total, average counts, retain per-seed denominators (45,795/181,904 etc.); per-fold diagnostics retain global FTP/SSH support & to-Normal counts with fold-specific recall/None; stability summary seed='summary', fold='all'.
- **Internal review**: current TV/IR all_passed, exit 0, failures [], 15 families 0 mismatches with exact counts (1,200; 660; 1,386; 1,800; 1,080; 576; 270; 606; 126; 234; 174; 42; 147; 123; 26), max error ≤2.91e-11; IR elapsed 29.25 s is now bound by final checksums and docs §2.3.

## 7. Temporal index and preparation

- **Index**: 1,481 rows × **60 columns** (docs now states 60; hash 5eec87e8…; index_summary lists 60); 5 sessions, 12 segments, 12 resets (run_start 1/session_change 4/fold_change 7), 301 targets (A 159/B 142), 1,179 non-target observations (pre-first 517 + between 11 + tail 651), 1 empty, 1,480 observed; 528 prior-context windows; 301/301 targets have prior history (min 8); target nodes 837,374 = 704,192 supervised + 133,182 context; non-target flows 983,117; available 1,820,491; target host pairs 28,932; host-key validation 301/301 windows, 837,374/837,374 flows, 16,495/16,896 local-index changes (97.63%); index 67/67 + replay 97/97 = 164/164, exit 0.
- **Independent last-seen replay** from `temporal_index.csv` source_hosts: full 1,481 windows, truncated 830 (skip 651 tail; 500,147 obs / 45,938 writes); 301 targets, **28,932 target host pairs × 12 full/truncated fields = 0 mismatches**, 0 host-count mismatches, all agree flags; flow aggregates 704,192 / first_seen 16,630 / expired 1,510 / valid 686,052 identical in both paths; full writes 111,910 (from-zero 37,291; expired reads 6,109), truncated reads/writes 65,972 (from-zero 23,563; expired 1,646) match replay_summary.
- **Cold/expiry/gap**: 16,630 first-seen (2.36%) + 1,510 expired (0.21%) = 18,140 no-usable (2.58%); valid 686,052 (97.42%); A 8,366/178/219,155; B 8,264/1,332/466,897; fold_a attack cold-start support 0; fold_b BruteForce 5,897 all SSH-Patator with 89 expired (5,808 valid), FTP 0; gap=60 **26 flows all valid**; gap=61 **30 flows all expired**; synthetic tests **9/9** and G1_no_graph tests **16/16** independently rerun exit 0/OK.
- **Boundary**: no GRU/model trained, no temporal weights/performance; 528-vs-1,179 recommendation is explicitly only for the lightweight last-seen path and states it does **not prove full-GRU output equivalence**; time is schedule-supported, minute-start simulated, not packet-verified.

## 8. docs/120 final content and limitations

- **Final docs**: `6cc95f3c…`, 310 lines, 42,240 B, **41 links / 0 broken**. First screen (benefits/losses/evidence boundary/one next batch), 118A errata (SSH 15.79% > G0 5.79%; FTP drop driven by 2027/A 739/6,176; G1 vs G0; fold imbalance; inference-time graph-off diagnostic 299,838/14.1930% not in ranking), all numeric claims match recomputation, next batch is exactly ONE recommendation (**delete-service-topology paired experiment G1 vs G1_no_service, 6 new runs**, prerequisite implementation, not auto-run, no G2/homograph), limitations/no-overclaim, audit-pending wording (expected; INFO).
- **Corrections verified**: §5.1 now says 60 columns; stale 256/256 and 27.0 s replaced by 261/261 and 29.25 s; §2.3 discloses the 09:57 review, old→new hashes, old metadata archive, 251/256 initial state, no data/weights/predictions/tables/logs/temporal change, final hashes; overclaim-token phrasing reworked (my final overclaim token scan is clean). Final hashes in §2.3/§8 all match current artifacts.
- **Pending**: §6.1 still says external audit pending for `results/audit_119/`; after this PASS the lead should replace it and bind this report via addendum. Optional wording precision: root checksums covers 261 of 262 regular files (only nested `temporal/checksums.txt`, itself 39/39 OK, is unlisted); docs “除 checksums.txt 外全部文件” could say “（含嵌套 temporal/checksums.txt）”. No numeric/result change.
- **No overclaim**: G1's +0.018157 mean is driven by seed 42 (1/3 positive); 6-cell/fold-equal −0.001049; group-equal +0.096648 (3/3); no_graph has higher accuracy/anomaly recall/DoS/BF/FTP/SSH, G1 lower normal FP/group-equal; capacity caveat stated. Docs correctly declines “stable graph-branch benefit”, statistical significance, independent generalization, online use.

## 9. Scope/limitations of this audit and artifacts

- Independent replay uses the frozen prepared cache and the project's model factory/forward path; for G1_no_graph it additionally checks the sidecar identity and graph-branch seed-initialization invariant; it independently reloads weights and compares to saved predictions. It does not retrain. It does not implement a second model.
- Structure/temporal **phase coverage** is verified by recomputation of index counts and an independent last-seen replay at target-host level, plus flow aggregates from target-window/cold/gap files; flow-level per-row outcomes were not re-inferred from raw flows (the frozen host-key validation and target replay tables are cross-checked). Structure probes validated from preflight/structure evidence and independent checkpoint/hook checks; preflight/structure runner scripts were not re-executed (they write into the run dir).
- 118A rebuild evidence comes from frozen audit_118 (15/15); context table from frozen audit_118 inference_only; 116B/M4-B/M4-A/M3 are frozen and unchanged. The 1,820,455 extended table is not computed/claimed by this round.
- No training, VM/online/long/full-retrain/M5; no files outside `results/audit_119/` modified by the auditor. `check.txt` is the authoritative check-by-check record; `manifest.json` binds inputs/status/artifacts; `checksums.txt` covers the four deliverables (4/4 verified).
- Reproduce: `.venv/bin/python -B results/audit_119/verify.py` (~52 s; writes only `check.txt`).

**Verdict**: PASS on the final refreshed state (31 PASS / 0 FAIL / 1 expected INFO / 0 WARN). The three issues found in the first pass (stale 5-file checksums, 57-vs-60 index columns, 27.0-vs-29.25 s/256-vs-261 stale docs claims) are fixed and re-verified; archived old metadata is intact; no data/table/weight/prediction/log/temporal changes; docs/120 final claims match. Safe to freeze after the lead replaces the audit-pending wording and binds the final docs hash via addendum.
