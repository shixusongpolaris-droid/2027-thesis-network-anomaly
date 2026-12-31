# G3 Phase 1 synthesis — frozen-G1 branch masking + 120B independent-model errors

2026-12-31. Task 121 §5 (G3 evidence analysis only; **no G3 training, no new formal training by this author**). Scope: `results/p2/m4b_no_service_20261231_1250/g3/` only.

> Status: **Phase 1 complete; final G3 recommendation deferred to Phase 2**, when `G1_no_service` tables/predictions exist. This file records the Phase 1 evidence, verification and decision framework; it is not the final one-recommendation deliverable.

## 0. Deliverables and verification

| Item | Result |
|---|---|
| Branch-masking script | `g3/run_branch_mask_g1.py` (inference only; 6 frozen M4-B G1 checkpoints; 2,112,576 OOF rows × 3 interventions) |
| Independent-model script | `g3/analyze_120b_independent.py` (120B G1 vs G1_no_graph; same 2,112,576 rows) |
| Frozen-G1 reproduction | 3/3 seeds: **0 flips**, max abs prob diff **0.0** vs 120B G1 replay OOF and vs original M4-B per-run G1 OOF (6/6 checkpoints) |
| 120B main-table full-G1 metrics | 45/45 checks match (accuracy, Macro-F1, anomaly recall, normal FP rate, type-confusion rate) |
| Weight integrity | SHA-256 of all 47 state tensors identical before/after inference, all 6 checkpoints; no optimizer constructed |
| 120B four-way error decomposition | 924 cells compared, **0 mismatch**; `same_key_2x2` 156 cells, **0 mismatch** |
| 120B main table / paired deltas | 120/120 and 54/54 checks pass |
| 120A fixed-FPR table | 12/12 cells reproduced; 120A ranking conclusion unchanged |
| Net class-change conservation | Σ_class net changes = accuracy Δ × n for every seed × scope |
| Isolated supervised flows (flow_zero caveat) | **0** in all 6 checkpoints; `flow_zero` never falls back to classifier bias on this dataset |

All outputs and input SHA-256 are in `branch_mask_g1/manifest.json`, `independent_120b/manifest.json`, and the respective `checksums.txt`. Exact run commands:

```bash
cd /Users/polaris/项目/2027-thesis-network-anomaly
.venv/bin/python -B results/p2/m4b_no_service_20261231_1250/g3/run_branch_mask_g1.py
.venv/bin/python -B results/p2/m4b_no_service_20261231_1250/g3/analyze_120b_independent.py
```

Baseline commit `c15e9ac`; no upstream file was modified.

## 1. Same-weight branch masking on frozen G1 (inference only)

### 1.1 Design

For each of the 6 frozen G1 checkpoints, eval mode, `no_grad`, CPU float32, same trained weights / LayerNorm / classifier / encoders:

- `full_g1`: `classifier(norm(h_flow + graph_proj))`
- `graph_zero`: `classifier(norm(h_flow))` — graph contribution zeroed. Verified identical (max logit diff 0.0) to a `G1_no_graph` architecture forward loaded with the **same G1 state dict**.
- `flow_zero`: `classifier(norm(graph_proj))` — flow residual removed; graph path + LayerNorm + classifier only. `graph_proj` keeps the trained model's incoming-edge zeroing (no isolated supervised flows occurred).

These are **same-weight interventions, not independent trained models**. `graph_zero` re-uses a head/LayerNorm trained with the graph residual; `flow_zero` re-uses a graph encoder trained jointly with the flow residual.

### 1.2 OOF metrics (mean over 3 seeds)

| intervention | accuracy | Macro-F1 | anomaly recall | normal FP rate | type-confusion rate |
|---|---:|---:|---:|---:|---:|
| `full_g1` | 0.944424 | 0.820873 | 0.934962 | 0.003774 | 0.041062 |
| `graph_zero` | 0.877994 | 0.651709 | 0.964346 | 0.162575 | 0.046784 |
| `flow_zero` | 0.720178 | 0.591963 | 0.596384 | 0.006841 | 0.142451 |

Per seed (OOF):

| seed | `full_g1` acc / F1 | `graph_zero` acc / F1 | `flow_zero` acc / F1 | `graph_zero` normal FP | `flow_zero` anomaly recall |
|---|---:|---:|---:|---:|---:|
| 42 | 0.955660 / 0.896401 | 0.908832 / 0.738224 | 0.580095 / 0.524631 | 0.129840 | 0.184497 |
| 2027 | 0.960529 / 0.763003 | 0.844927 / 0.575896 | 0.920320 / 0.699900 | 0.241172 | 0.859521 |
| 3407 | 0.917082 / 0.803215 | 0.880223 / 0.641006 | 0.660120 / 0.551358 | 0.116713 | 0.745135 |

### 1.3 What the masking shows (and does not)

1. **Zeroing the graph contribution in the trained G1 destroys normal-flow specificity.** Normal FP rate rises from 0.38% to 16.26% (mean OOF) while anomaly recall rises from 93.50% to 96.43%. This is far worse than the independently trained `G1_no_graph` (accuracy 0.9600, normal FP 1.09%). The trained G1 head is not robust to removing the graph branch.
2. **Removing the flow residual is catastrophic on average** (accuracy 0.7202, anomaly recall 59.64%), but branch dominance is fold/seed dependent: `flow_zero` is close to `full_g1` in fold_a for seeds 2027 (0.9030 vs 0.9039) and 3407 (0.9555 vs 0.9562), while failing in fold_b (e.g., seed 42 accuracy 0.4165).
3. **`graph_zero` and `flow_zero` rank differently by seed.** `graph_zero` beats `flow_zero` overall for seeds 42/3407 but not 2027 (net −53,091); this is a branch-dominance effect of the trained weights, not a gate result.
4. **Same-weight `graph_zero` is not a proxy for the independent `G1_no_graph` model.** Across seeds, predictions differ on 62,452–102,755 OOF rows (8.9%–14.6%), mean abs prob diff 0.062–0.093; on correctness, only `graph_zero` is right on 5,786–12,133 rows while only independent `G1_no_graph` is right on 44,107–86,276 rows (both wrong 14,661–22,925). Independent retraining is the main driver of the 120B `G1_no_graph` scores, not merely "graph off at inference".
5. **Do not report the oracle as a gain.** `full_g1` vs `graph_zero` per-row "pick the right one" counts (e.g., only full correct 53,093–90,157 per seed; only graph_zero correct 8,751–38,924) are post-hoc oracle counts and are **not** achievable by any gate or selector.

## 2. Independent models: 120B G1 vs G1_no_graph

### 2.1 Trade-off (independently recomputed; Δ = G1 − G1_no_graph)

| seed | accuracy Δ | Macro-F1 Δ | anomaly recall Δ | normal FP rate Δ | type-confusion Δ |
|---|---:|---:|---:|---:|---:|
| 42 | −0.003232 | +0.111694 | −0.036469 | −0.008878 | −0.021425 |
| 2027 | +0.001301 | −0.029508 | −0.017473 | −0.003466 | −0.016662 |
| 3407 | −0.044868 | −0.027717 | −0.022169 | −0.008999 | +0.075238 |
| mean | −0.015600 | +0.018157 | −0.025370 | −0.007114 | +0.012384 |

- G1 has lower normal FP rate in **3/3 seeds** (0.3774% vs 1.0889% mean; about 2,474 fewer normal false positives per seed) and lower anomaly recall in **3/3 seeds** (93.50% vs 96.03%; about 9,044 more missed attacks per seed).
- Macro-F1 mean +0.018157 is carried by seed 42 (+0.111694); seeds 2027/3407 are negative. Fold-equal Macro-F1 **−0.001049** (1/3 positive); group-equal Macro-F1 **+0.096648** (3/3 positive; G1 0.727229 vs no_graph 0.630581).
- 120A fixed-FPR diagnostic (existing evidence, validation labels, ranking only): fold_b at 0.1% G1 leads 3/3 (97.08% vs 93.50%); fold_b at 0.5%/1.0% no_graph leads 3/3 (99.28%/99.45% vs 98.07%/98.23%); fold_a means favor no_graph at all three caps (0.1%: 76.42% vs 73.61%; 0.5%: 78.58% vs 76.23%; 1.0%: 80.10% vs 78.07%), with per-seed directions not uniform at 0.1% (G1 leads 2/3 seeds; the mean is pulled by one seed deficit).

### 2.2 Where complementarity is (6 seed×fold cells; pooled counts)

| true class | only G1 correct | only no_graph correct | net (G1−no_graph) | cells G1-favored | cells no_graph-favored | cells with both directions |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 10,349 | 2,928 | +7,421 | 6/6 | 0/6 | 6/6 |
| Scan | 495 | 158 | +337 | 4/6 | 2/6 | 4/6 |
| DoS/DDoS | 29,167 | 61,436 | −32,269 | 2/6 | 4/6 | 6/6 |
| BruteForce | 2,421 | 10,975 | −8,554 | 3/6 | 3/6 | 4/6 |
| WebAttack | 499 | 390 | +109 | 3/6 | 3/6 | 5/6 |
| ALL_ATTACK | 32,582 | 72,959 | −40,377 | 2/6 | 4/6 | 6/6 |
| ALL_CLASSES | 42,931 | 75,887 | −32,956 | 2/6 | 4/6 | 6/6 |

Rescue types (other arm's prediction):

| true class | only G1: no_graph→Normal | only G1: no_graph→wrong attack type | only no_graph: G1→Normal | only no_graph: G1→wrong attack type |
|---|---:|---:|---:|---:|
| ALL_ATTACK | 21,361 | 11,221 | 34,635 | 38,324 |
| DoS/DDoS | 20,074 | 9,093 | 25,112 | 36,324 |
| BruteForce | 1,086 | 1,335 | 9,249 | 1,726 |
| Scan | 93 | 402 | 74 | 84 |
| WebAttack | 108 | 391 | 200 | 190 |
| Normal | 0 | 10,349 (no_graph false positive) | 0 | 2,928 (G1 false positive) |

120B four-way both-wrong attack split (mean over seeds, verified): both Normal 6,748.33; G1 Normal/no_graph wrong type 4,892.33; no_graph Normal/G1 wrong type 272.67; both wrong type 1,591.00; total 13,504.33.

### 2.3 Does complementarity repeat across seeds / folds / classes / windows?

**Yes in both directions everywhere; no in stable net attack direction.**

- **Both directions present in 6/6 seed×fold cells** for ALL_ATTACK, DoS/DDoS and ALL_CLASSES; 5/6 for WebAttack; 4/6 for BruteForce/Scan. Complementarity is not confined to one seed or one window.
- **Normal: robust G1 advantage, 6/6 cells**, OOF net +3,087/+1,205/+3,129 (seeds 42/2027/3407). At window level, normal net is G1-favored in 194/301, 145/301 and 169/301 windows for seeds 42/2027/3407, and in 127/301 windows for all three seeds simultaneously (only-G1 10,349 vs only-no_graph 2,928 pooled). Normal is the one consistently repeating class signal.
- **Attacks: net direction is not stable.** ALL_ATTACK OOF net is no_graph-favored in all 3 seeds (42 −5,363; 2027 −289; 3407 −34,725), but the cell direction flips: G1-favored in 2/6 cells (3407/A, 2027/B), no_graph-favored in 4/6. The clearest non-repetition is seed 2027: fold_a attacks net **−9,997** vs fold_b **+9,708** (OOF only −289). DoS net flips by seed (42 −5,323; 2027 +5,634; 3407 −32,580) and by cell (2/6 G1). BruteForce OOF favors no_graph in 3/3 seeds, but fold-level cells split 3/3; the 2027/A FTP and 3407/B SSH windows drive it. Scan/WebAttack have small counts (hundreds).
- **Type confusion is as important as misses.** On attacks, no_graph's extra correct rows come slightly more from G1 wrong-type errors (38,324) than from G1→Normal misses (34,635); G1's rescues are more often no_graph misses (21,361) than no_graph wrong-type (11,221). When both fail, G1→Normal/no_graph→wrong-type (4,892 mean) is far more common than the reverse (273 mean).
- **Window concentration is strong for the no_graph attack advantage in two seeds.** Top |net| window share: seed 42 **35.5%** (fold_b `Wed|2017-07-05 11:00:00`: only_no_graph 10,915, only_G1 16, net −10,899), seed 3407 **12.3%** (fold_b FriDDoS 15:57:00, net −5,831; attack top1 share 12.8%), seed 2027 only 4.2% (spread over fold_a DoS windows). Attack top1 share: 38.0% / 4.3% / 12.8%. Same-window sign agreement across all three seeds occurs in 77/301 windows carrying only **13.6%** of Σ|net|; all-three-no_graph-favored windows are 18/301 (2.4% of Σ|net|); all-three-G1-favored 59/301 (11.3%, mostly Normal).
- **Net class changes** (OOF, only G1 − only no_graph): seed 42 Normal +3,087, Scan +155, DoS −5,323, BruteForce −438, WebAttack +243; seed 2027 Normal +1,205, Scan +99, DoS +5,634, BruteForce −5,916, WebAttack −106; seed 3407 Normal +3,129, Scan +83, DoS −32,580, BruteForce −2,200, WebAttack −28. Sums equal accuracy Δ × n for every seed/scope.

### 2.4 Interpretation boundary

Independent-model complementarity says the two trained models make different errors. It does **not** establish that a single gated model with one set of weights can realise that complementarity: the oracle counts are post-hoc, the direction of the attack advantage flips across folds/seeds and is concentrated in a few DoS windows, and the same-weight masking (Section 1) shows the trained G1 head is not robust to simply turning the graph branch off. Any G3 gate or fusion must be trained and compared as a pre-registered model; its achievable gain is unknown and may be zero or negative.

## 3. G3 recommendation framework (to be finalised in Phase 2)

Task 121 §5 requires exactly **one** next recommendation after `G1_no_service` lands. Decision framework:

1. **First decide the parent** from Phase 2 evidence, using pre-registered criteria (accuracy priority; Macro-F1, anomaly recall and normal FP reported jointly; no seed cherry-picking):
   - If `G1_no_service` restores attack recall/accuracy while keeping the normal-FP advantage and does not collapse Macro-F1 → the natural candidate parent is the architecture supported by the phase-2 comparison (flow residual + host-only graph path, or G1 if service topology is retained), with flow residual preserved.
   - If `G1_no_service` shows service removal mostly trades one error for another, the parent question stays on G1/G1_no_graph and the Phase 1 evidence below governs.
2. **If complementarity recurs and a gating validation is justified**, preregister:
   - parent architecture (one), same data/folds/seeds/recipe;
   - **gated residual** arm per early guide (`z = sigmoid(Linear(64,32)([f,g]))`, `fused = z*f + (1−z)*g`, same LayerNorm/head, no-neighbour flows use `f`);
   - **fixed-fusion control** as a separate pre-registered arm (e.g., concat projection `Linear(64,32)([f,g])` / static weighted residual) — weighted fusion and gated residual are **different experiments** per early guide and must not be conflated or selected post hoc;
   - same-weight branch-masking diagnostics as *descriptive only*, with per-class/per-domain gate values and branch norms; oracle upper bounds explicitly excluded from achievable claims; the same 120B/120C key alignment and input-view guards.
3. **If Phase 2 shows the attack complementarity is confined to a single seed/window or disappears once service topology is removed**, the one recommendation is instead a **localization plan** (identify the responsible windows/classes/features, pre-register targeted diagnostic or data/feature checks) rather than a new G3 training round.

Current Phase 1 reading: complementarity is broad (both directions in 6/6 cells; Normal 6/6 G1), but the net attack direction is fold/seed/window dependent (seed 2027 fold flip; DoS window concentration; same-window agreement only 13.6% of Σ|net|) and same-weight masking is not an achievable gate proxy. Phase 2 (`G1_no_service`) is needed to decide whether the service path, rather than gating, is the next lever, and to choose the parent architecture.

## 4. Caveats

- Two-fold development set; folds share sessions/hosts/services; validation labels participated in early stopping; no independent sealed test; no statistical significance claim.
- 120A fixed-FPR ROC uses validation labels and describes ranking only; it provides no deployment threshold.
- Same-weight branch masks are not separately trained architectures; `graph_zero` is not the independently trained `G1_no_graph`; `flow_zero` is not a pure-graph model.
- Per-row oracle counts (only-X-correct) are not realisable gains.
- No G3 training, no new formal training, no changes to upstream runs/audits/docs/scripts were made in Phase 1.
