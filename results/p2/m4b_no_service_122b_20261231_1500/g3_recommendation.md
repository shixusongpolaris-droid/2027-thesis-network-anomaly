# G3 recommendation — task 121 §5 (evidence analysis only)

2026-12-31. Author: `noservice-g3`. Evidence: frozen 121 run `results/p2/m4b_no_service_20261231_1250/`, 120B run `results/p2/m4b_nograph_120b_20261231_1045/`, 120A audit `results/audit_120/`, and G3 Phase 1/2 analyses under `results/p2/m4b_no_service_20261231_1250/g3/`. **No G3 training was run or is authorized by this document; no model was trained or modified. No upstream/core/120B/120A file was edited.**

## 唯一建议（Single recommendation）

**下一轮（需另行授权并完成预登记）只在父架构 G1 上做一次 G3 门控验证：保留流残差，主臂为早期指南的逐维门控残差（`z=sigmoid(Linear(64,32)([f,g]))`, `fused=z*f+(1−z)*g`），固定融合对照为同一父架构、同一预算下的拼接投影组（`Linear(64,32)([f,g])`）并单独预登记；不以 G1_no_service 为门控父架构，不把同权重屏蔽结果或事后逐行选对的计数当作可实现收益。**

**English one-liner.** One next step: a preregistered G3 **gated-residual** validation on the **G1 parent** (flow residual preserved), with a separately preregistered **fixed-fusion control** (concat projection per the early guide); do not use `G1_no_service` as the gating parent and do not claim gate gains or oracle upper bounds.

Why this and not a localization-only plan: flow vs full-graph complementarity is **not confined to a single seed, fold, class or window** — both directions occur in all 6 seed×fold cells, the G1 normal-flow advantage repeats in 6/6 cells, and flow-only uniquely rescues both graph models on 20,115 rows spread across all 3 seeds. The service ablation did **not** reveal a complementary service-path signal: `G1_no_service` is dominated on accuracy/Macro-F1/normal-FP/type-confusion and its gains are localized (2027/A FTP, 3407/B DoS→Scan, B SSH) with new larger errors. The attack-direction instability and window concentration remain caveats that the next-round preregistration must carry (see §4–§5).

## 1. What was analysed (and what is excluded)

All three arms are **independently trained models** evaluated on the same 2,112,576 OOF rows (704,192 unique supervised flows per seed; 2 folds × 3 seeds; same keys/order/labels):

| arm | path | source |
|---|---|---|
| G1 | flow residual + host+service graph messages | frozen M4-B replay (no retrain) |
| G1_no_service | flow residual + host-only graph messages (service nodes/edges and 4 service GATConv modules removed) | new task-121 arm, 6 runs |
| G1_no_graph | flow residual only, no graph messages | 120B reuse (no retrain) |

Evidence files: `g3/phase2_no_service/` (same-key decompositions for G1−G1_no_service, G1_no_service−G1_no_graph, G1−G1_no_graph; three-way patterns; windows; highlights; ROC; verification), Phase 1 `g3/branch_mask_g1/` and `g3/independent_120b/`.

**Not mixed into these counts:**
- **Same-weight branch masking** on frozen G1 (`full_g1`, `graph_zero`, `flow_zero`, Phase 1). It uses one trained model with a branch contribution zeroed; it is not an independently trained architecture. It cannot be interpreted as `G1_no_graph`/pure-graph performance or as gate performance.
- **Post-hoc oracle counts.** `only_X_correct` counts (e.g. "which model is right per row") describe error complementarity; they are **not** achievable by any gate/selector and are not reported as gains. No oracle fusion accuracy is proposed.

Verification (all green; see `g3/phase2_no_service/verification.json`): identity/reuse of all 3 arms; core main table 333/333, paired deltas 336/336, error decomposition 900/900, same_key_2x2 225/225, per_true_class_change 87/87, window concentration 60/60, highlights 36/36; net class-change conservation all pairs and three-way subset conservation; Phase 1 continuity 378/378. ROC G1/G1_no_graph rows reproduce `audit_120/roc.csv` 36/36 under the 120A tie-preserving convention. Prior checker mismatches and their resolution are documented in §6 and `g3/phase2_no_service/findings.md`.

## 2. Primary ablation: G1 vs G1_no_service (adding the service topology/message path)

Per-seed OOF Δ = G1 − G1_no_service (positive = G1 higher; for error rates positive = G1 higher error):

| metric | mean Δ | seed 42 | seed 2027 | seed 3407 | direction |
|---|---:|---:|---:|---:|---|
| Macro-F1 | **+0.092310** | +0.118340 | +0.057325 | +0.101265 | G1 higher 3/3 |
| accuracy | **+0.066655** | +0.002410 | +0.121282 | +0.076273 | G1 higher 3/3 |
| anomaly recall | +0.023452 | −0.024303 | −0.004906 | +0.099567 | mixed (1/3 G1 higher) |
| normal FP rate | **−0.014562** | −0.001061 | −0.033771 | −0.008855 | G1 lower 3/3 |
| type-confusion rate | **−0.094010** | −0.028029 | −0.211541 | −0.042461 | G1 lower 3/3 |

Mean arm values: G1 0.820873 Macro-F1 / 0.944424 accuracy / 0.934962 anomaly recall / 0.003774 normal FP / 0.041062 type confusion; G1_no_service 0.728563 / 0.877769 / 0.911509 / 0.018337 / 0.135072. Fold-equal Macro-F1 Δ +0.033127; group-equal +0.092197.

**Answer to 121's core question:** deleting the service path **does not** improve accuracy/Macro-F1; it lowers both in all three seeds, raises normal-FP in all three seeds and raises type confusion in all three seeds. Anomaly recall is mixed (higher for G1_no_service in seeds 42 and 2027, much lower in 3407).

Per-class net changes (seed, Δ = G1_no_service − G1): seed 42 Normal −369, Scan −4,125, DoS/DDoS +5,131, BruteForce −1,969, WebAttack −365; seed 2027 Normal −11,742, Scan −50, DoS/DDoS −80,124, BruteForce +6,156, WebAttack +354; seed 3407 Normal −3,079, Scan +80, DoS/DDoS −51,424, BruteForce +711, WebAttack +1. BruteForce split: 2027 FTP +3,453, SSH +2,703; 3407 FTP −702, SSH +1,413; 42 FTP −1,868, SSH −101. Sums equal accuracy Δ × n for every seed/scope.

Localized gains that do exist:
- **2027/A FTP**: recall G1 0.0931 → G1_no_service 0.5282 → G1_no_graph 0.8606; G1 vs no_service only G1 0 / only no_service 3,453.
- **B SSH**: 2027 0.2333 → 0.6917 (no_graph 0.2037); 3407 0.0649 → 0.3046 (no_graph 0.5959); 42 0.1753 → 0.1582 (no_graph 0.1479).
- **3407/B DoS→Scan**: G1 37,669 DoS→Scan → G1_no_service **1**, but G1_no_service introduces DoS→BruteForce 49,777 and DoS→Normal 43,931, and DoS recall falls 0.8544 → 0.6800 (G1_no_graph 0.9668).

Window concentration of the service-path effect: top-1 window share of positive (no_service) gain is **69.9%** (seed 42, `Wed|2017-07-05 11:00:00`: G1 correct 1,622 vs no_service 12,685), 3.0% (seed 2027) and 19.1% (seed 3407); but losses are larger than gains (per-seed net G1 gain +1,697 / +85,406 / +53,711). Same-window sign agreement across all 3 seeds covers 36/301 windows and 36.2% of Σ|net|. The service-path effect is not a stable cross-seed complementary signal.

**Capacity caveat:** G1_no_service has 47,653 registered parameters vs G1 91,109 (4 service-relation GATConv modules removed); the contrast is not equal-capacity, and manual service history remains in the 99-dim flow input. The difference is the increment of the current service topology **plus** message path (and parameter reduction), not "all service information is useless".

**Conclusion:** `G1_no_service` is rejected as G3 parent (dominated on the main metrics; its localized gains come with new larger DoS/BruteForce errors). Its improvement of 2027/A FTP and 3407/B DoS→Scan does not constitute a robust service-path complementarity.

## 3. Flow vs graph complementarity after service removal

### 3.1 G1 vs G1_no_graph (120B reference; independently retrained arms)

| metric (Δ = G1 − G1_no_graph) | mean | per-seed 42 / 2027 / 3407 | direction |
|---|---:|---|---|
| Macro-F1 | +0.018157 | +0.111694 / −0.029508 / −0.027717 | 1/3 G1 higher |
| accuracy | −0.015600 | −0.003232 / +0.001301 / −0.044868 | 1/3 G1 higher |
| anomaly recall | −0.025370 | −0.036469 / −0.017473 / −0.022169 | G1 lower 3/3 |
| normal FP rate | −0.007114 | −0.008878 / −0.003466 / −0.008999 | G1 lower 3/3 |
| type-confusion rate | +0.012384 | −0.021425 / −0.016662 / +0.075238 | 2/3 lower for G1 |

Group-equal Macro-F1 +0.096648 (3/3); fold-equal −0.001049 (1/3); accuracy mean −0.015600. This is the 120B trade-off: full graph G1 buys normal-flow specificity (and Macro-F1 only via seed 42), flow-only buys accuracy in 2/3 seeds and higher anomaly recall in 3/3 seeds.

### 3.2 Complementarity counts (pooled 6 seed×fold cells)

G1 vs G1_no_graph: both directions present in **6/6 cells** for Normal, DoS/DDoS, ALL_ATTACK, ALL_CLASSES; Normal G1-favored **6/6** (only G1 10,349 vs only no_graph 2,928; net +7,421); ALL_ATTACK only G1 32,582 vs only no_graph 72,959 (net −40,377; 2/6 cells G1-favored, 4/6 no_graph-favored). Attack OOF net is no_graph-favored in all 3 seeds (42 −5,363; 2027 −289; 3407 −34,725), but the cell direction flips: seed 2027 fold_a attacks −9,997 vs fold_b +9,708. Attack sign repeats at same windows across all 3 seeds only in 77/301 windows carrying 13.6% of Σ|net|; attack top-1 window shares of Σ|net| are 38.0% / 4.3% / 12.8% for seeds 42/2027/3407.

G1_no_service vs G1_no_graph: flow-only is better on accuracy/Macro-F1/anomaly recall in all 3 seeds (Δ NS−NG: accuracy −0.082255, Macro-F1 −0.074154, anomaly recall −0.048823; type confusion +0.106394), but both directions still occur in 6/6 cells. only no_service 33,298 vs only no_graph 207,068 (ALL_CLASSES, 6 cells). Same-window sign agreement 61/301 windows, 5.1% of Σ|net|. Host-only graph messages do not substitute for flow-only.

### 3.3 Three-way patterns (pooled 3 seeds, per-seed OOF; ALL_CLASSES / ALL_ATTACK)

| subset | ALL_CLASSES | ALL_ATTACK |
|---|---:|---:|
| all three correct | 1,765,283 | 753,438 |
| only G1 | 16,746 | 15,001 |
| only G1_no_service | 7,113 | 6,212 |
| only G1_no_graph | 20,115 | 19,804 |
| G1 + G1_no_service (flow wrong) | 26,185 | 17,581 |
| G1 + G1_no_graph (host-only graph wrong) | 186,953 | 169,990 |
| G1_no_service + G1_no_graph (G1 wrong) | 55,772 | 53,155 |
| none correct | 34,409 | 34,301 |

- **Flow rescues G1 when G1 is wrong:** 75,887 rows (only no_graph 20,115 + no_service+no_graph 55,772), in all 3 seeds (17,276 / 13,172 / 45,439).
- **G1 rescues flow when flow is wrong:** 42,931 rows (only G1 16,746 + G1+no_service 26,185), in all 3 seeds (15,000 / 14,088 / 13,843).
- **Unique flow rescue (both graph models wrong):** 20,115 rows, in all 3 seeds (2,468 / 6,979 / 10,668).
- **Unique host-only-graph rescue (G1 and flow both wrong):** 7,113 rows (1,148 / 3,852 / 2,113) — much smaller; most no_service "rescues" coincide with flow-only being right (55,772).

Thus the repeated complementary signal is between **flow path and full (host+service) graph path**: flow-only's unique value is concentrated on attack rows where graph models fail; G1's value is concentrated on Normal rows (Normal: only G1 1,745, G1+NS 8,604, G1+NG 16,963 vs only no_graph 311 and no_service+no_graph 2,617).

### 3.4 Windows

- G1 vs G1_no_graph: top-1 share of Σ|net| 35.5% / 4.2% / 12.3%; top-3 41.6% / 11.4% / 24.2%. The no_graph advantage is concentrated in a few DoS windows (e.g. seed 42 `Wed|2017-07-05 11:00:00` net −10,899; seed 3407 FriDDoS 15:57–16:01 windows) and G1's attack advantage in other windows (e.g. seed 42 fold_b 10:48/10:50, seed 2027 fold_b 11:13). Direction is not uniform across windows or seeds.
- G1 vs G1_no_service: top-1 share 33.2% / 5.6% / 12.8%; the seed-42 no_service gain is one DoS window (net −11,063), offset by losses elsewhere; seed 2027's no_service gains are spread (195 winning windows) but far smaller than its losses.

## 4. Fixed-FPR diagnostic (120A tie-preserving convention; dev only, not a threshold)

Means over 3 seeds, attack recall at fixed empirical normal-FP caps (our 120A-convention recomputation; G1/G1_no_graph rows reproduce `audit_120/roc.csv`):

| fold | cap | G1 | G1_no_service | G1_no_graph |
|---|---:|---:|---:|---:|
| fold_a | 0.1% | 73.61% | 67.20% | 76.42% |
| fold_a | 0.5% | 76.23% | 80.31% | 78.58% |
| fold_a | 1.0% | 78.07% | 83.93% | 80.10% |
| fold_b | 0.1% | 97.08% | 88.28% | 93.50% |
| fold_b | 0.5% | 98.07% | 93.35% | 99.28% |
| fold_b | 1.0% | 98.23% | 94.11% | 99.45% |

- At the tight 0.1% cap, G1_no_service is **worst in both folds**; G1 leads in fold_b (3/3 seeds), G1_no_graph leads the fold_a mean.
- G1_no_service leads the fold_a mean at 0.5%/1.0% only; that mean is driven by seed 42 (+0.096/+0.087) and seed 3407 (+0.032/+0.002), while seed 2027 is much worse (−0.251/−0.266); at fold_b it is worst at every cap.
- Therefore there is **no robust fixed-budget recall gain** from removing the service path. The 120A conclusion for G1 vs no_graph is unchanged: fold_b 0.1% G1 leads 3/3; fold_b 0.5%/1.0% no_graph leads 3/3; fold_a means favor no_graph at all caps. This is a development-set diagnostic using validation labels; no production threshold is proposed.

## 5. Why the recommendation is a G3 gating validation on G1 (and what must be preregistered)

The evidence supports testing whether an **input-dependent per-flow gate** can keep the graph path's Normal-flow specificity while letting the flow path supply attack recall. This is a hypothesis to test, **not** a demonstrated gain:

- Repeated across seeds/folds: both error directions in 6/6 cells; G1 normal advantage 6/6; flow rescues G1 and G1 rescues flow in all 3 seeds; unique flow rescue 20,115 rows in all 3 seeds.
- Not a single-seed/single-window phenomenon, so a localization-only plan is not the primary next step. (The service ablation's gains are localized and are rejected as a gate branch; the attack net direction and window concentration remain limitations, see §7.)

**Parent architecture: G1** (flow residual preserved; full host+service graph path; C4 99-dim flow input; 2 folds × 3 seeds = 6 runs per arm). Reasons: G1 has the best Macro-F1 and lowest normal FP of the three arms; its service path is beneficial overall (G1−G1_no_service positive on Macro-F1/accuracy and lower FP/type confusion in 3/3 seeds); G1_no_service is dominated and has lower capacity (47,653 vs 91,109), so it is not the parent. `G1_no_graph` and `G1_no_service` remain frozen baselines, not gating parents.

**Arms (separate, pre-registered experiments — do not conflate):**

1. **Gated residual (primary).** Per early guide §7/§176: let `f = ELU(flow_encoder(x_flow))` (the G1 flow path, residual preserved) and `g = graph_proj` (the G1 two-layer graph branch, with the existing incoming-edge zeroing; no-neighbour flows use `f` directly). Gate `z = sigmoid(Linear(64,32)([f,g]))`, `fused = z*f + (1−z)*g`, then the same `LayerNorm(32)` and `Linear(32,5)` classifier. Same data/keys/folds/seeds/recipe/early-stopping rule as 121; same-seed initialisation from the G1 factory (do not warm-start from trained G1 weights unless that is separately pre-registered as a different experiment).
2. **Fixed-fusion control (separate pre-registration).** Concat projection group per early guide §176: `h = ELU(Linear(64,32)([f,g]))` (or the guide's `Linear(64,32)([f,g])` followed by the same normalisation/head), same parent/budget/initialisation. This is the fixed-fusion comparator; its result must not be re-labelled as a gate result.
3. **Weighted fusion vs gated residual are different experiments.** Per the early guide, a static/input-independent weighted fusion (e.g. `f + w*g` with a learned scalar/vector `w`, or the concat-projection fusion above, depending on the pre-registered definition) and the flow-residual **gated** residual `z*f+(1−z)*g` are distinct experiments. If a static weighted residual arm is desired as an additional "加权融合" control, it needs its own pre-registration and budget; it cannot be substituted post hoc for either arm above.

**Pre-registration checklist for the next round (before any G3 training):**
- fixed parent (G1), arms (gated residual, fixed-fusion control), data/view digests and 120C/121 input-validation adapter, folds/seeds/order, class order, recipe and early-stopping rule, expected key set and row counts (2,112,576), parameter counts (gate linear adds 2,080 parameters to 91,109; record and verify), run count (6 gated + 6 fixed-fusion = 12 runs; any static weighted arm is separate), failure handling;
- primary metric as in 121: per-seed pooled 5-class Macro-F1 mean over 3 seeds, with accuracy (the 121 optimization focus), anomaly recall, normal-FP rate and type-confusion rate reported separately, plus per-fold/per-class and worst-seed; no seed or threshold cherry-picking; 96% accuracy is only a reference;
- gate diagnostics: gate values by true class, fold/seed and activity/domain; branch norms; descriptive branch-masked performance; check whether the gate collapses to one branch (early guide: if it relies on one branch long-term, keep the simpler model); no oracle counts as gains;
- decision rule: the gated arm may be preferred only if it shows a repeatable improvement over the fixed-fusion control and the G1 parent on the pre-registered primary metric while reporting the FP/recall trade-off; otherwise retain the simpler model/fusion. Do not select arms post hoc;
- robustness: report every seed/fold/window; because attack complementarity is fold-dependent and window-concentrated (seed 2027 fold flip; DoS windows), pre-register the window/class breakdown and do not claim a broad attack-recall gain from a single fold/window;
- no new model family beyond G3 (no G2/G4/GRU/multi-task/hyperparameter search); no changes to the 121 run or frozen baselines; review and authorize before training.

**Budget note:** this is a recommendation for a future, separately authorized round; `G3` is currently `gated_not_run`/not authorized. No G3 run starts under task 121.

## 6. Checker mismatches from the first Phase 2 pass (resolved; core outputs untouched)

1. **error_decomposition 45/945:** the 45 were `m4b_no_service_error_decomposition.csv` attack-only split columns (`both_miss`, `only_g1_miss`, `only_g1_no_service_miss`, `both_wrong_type`) written as NaN on Normal-truth rows; the checker compared NaN with our 0.0. They are structurally N/A; the checker now skips core NaN. All remaining cells match (900/900 checks pass).
2. **per_true_class_change 3/87:** only the three `SUM_CHECK` rows differed: core's `net_correct_change` is `G1_no_service − G1`, our `sum_net_class_changes` is `G1 − G1_no_service`; per-class rows were already aligned with the same sign conversion. The checker now negates the SUM_CHECK comparison; counts and conservation were correct.
3. **roc_120a_recheck 6/36 (real estimator difference, documented):** core `m4b_no_service_roc_diagnostics.csv` uses a quantile threshold (`thr = quantile(1−p_Normal[normal], 1−cap)`, `recall = mean((1−p_Normal)[attack] > thr)`), whereas 120A `audit_120/roc.csv` uses tie-preserving empirical cuts (`cut = sorted(p_Normal[normal])[floor(n_normal*cap)]`, `actual_fpr/recall = P(p_Normal < cut)`). The two estimators differ on 13/54 cells across all three arms (the original 6/36 G1/no_graph cells at 2e-6 tolerance; max |Δrecall| 3.25e-4). Phase 2 recomputes the 120A convention for all three arms; G1/G1_no_graph then match `audit_120/roc.csv` 36/36. Core's table is untouched and is not wrong for its own definition; cell-level differences are in `g3/phase2_no_service/roc_core_quantile_vs_120a_cells.csv`.

## 7. Caveats and interpretation boundaries

- **Independent models vs same-weight masking.** All contrasts above are between independently trained models. Frozen-G1 same-weight masking (`graph_zero`/`flow_zero`) is inference-only on one trained model: `graph_zero` gives OOF mean accuracy 0.8780 and normal FP 16.26%, `flow_zero` accuracy 0.7202 and anomaly recall 59.64%; same-weight `graph_zero` differs from independent `G1_no_graph` on 62,452–102,755 rows per seed. Neither is an ablation of a retrained architecture nor a gate's achievable performance.
- **No achievable gain claimed.** only_X_correct counts are post-hoc complementarity counts, not oracle gains. A gate's actual performance is unknown until trained and evaluated against the fixed-fusion control; it may be zero or negative.
- **Service ablation is not equal-capacity** (47,653 vs 91,109 registered parameters) and **retains manual service history** in the 99-dim flow input; it removes the current service nodes/relations and their message path only.
- **Development set only.** Two folds share sessions/hosts/services; validation labels participated in early stopping; no independent sealed test; no statistical significance claim. 120A/Phase-2 fixed-FPR diagnostics use validation labels and describe ranking only; no deployment threshold.
- **Attack complementarity is not stable in direction.** Normal is the robustly repeated class (G1 6/6 cells); the attack net direction flips across folds/seeds (seed 2027 fold_a −9,997 vs fold_b +9,708) and is window-concentrated (top windows; same-window all-seed agreement 77/301, 13.6% of Σ|net|). This limits what can be claimed for a gate on attacks; it is a reason to preregister class/window diagnostics, not a reason to claim a gain.
- **Localized service-path gains** (2027/A FTP, 3407/B DoS→Scan, B SSH) are real but come with larger new errors (e.g. 3407/B DoS→BruteForce 49,777, DoS→Normal 43,931) and do not repeat across all seeds/folds; they do not justify a service-path gate or a localization-only recommendation.
- **No G3/G2/G4/GRU/VM/long-test/deployment work** was done or is recommended here; only G3 evidence analysis and this one next-step recommendation.

## 8. Evidence index

- Phase 2: `g3/phase2_no_service/` — `findings.md`, `summary.json`, `verification.json`, `error_decomposition_pairs.csv`, `three_way_patterns.csv`, `net_class_changes_by_pair.csv`, `window_contribution_phase2.csv`, `window_concentration_phase2.json`, `top_windows_phase2.csv`, `highlights_phase2.csv`, `highlights_subgroups_phase2.csv`, `roc_120a_convention.csv`, `roc_summary_phase2.csv`, `roc_direction_by_fold_cap.csv`, `roc_core_quantile_vs_120a.json`, `manifest.json`, `checksums.txt` (script: `g3/phase2_no_service_g3.py`).
- Phase 1: `g3/branch_mask_g1/` (frozen-G1 same-weight masking; 9 OOF parquets, metrics, complementarity, verification), `g3/independent_120b/` (120B recomputation), `g3/phase1_synthesis.md`.
- Commands/hashes: `g3/README.md`; per-directory `manifest.json` and `checksums.txt`.
- Core 121 tables referenced (read-only): `m4b_no_service_main_table.csv`, `m4b_no_service_paired_deltas.csv`, `m4b_no_service_error_decomposition*.csv`, `m4b_no_service_same_key_2x2.csv`, `m4b_no_service_per_true_class_change.csv`, `m4b_no_service_window_concentration.csv`, `m4b_no_service_highlights.csv`, `m4b_no_service_roc_diagnostics.csv`.
