# P2 M3 pre-GO preparation status

Status (2026-12-30 13:29): **prepared; no formal M3 candidate trained or scored**. Strict v2 code/config frozen and fold cache ready; canonical run 1325 finishing; independent audit pending. Protocol status `ready_for_GO_pending_audit`; formal training remains blocked until audit PASS + lead GO.

- Frozen strict v2 hashes recorded in protocol: strict_v2.py `cb6d4953…`, strict_v2_fold_cache.py `bc46ae48…`, features_strict_v2.yaml `9409a051…`.
- Fold cache verified: `results/p2/m2_strict_v2_foldcache_20261230_1326/` (14/14 checks, checksums verified, manifest code hashes match protocol).
- Non-training prepared cache from frozen fold cache: `results/p2/m3_prep_20261230_1326/` (111.2 s with real raw load; OOF/expectation assertions 10/10; prepared checksums verified). This is pre-GO prep evidence; after audit PASS + GO the protocol status/review/GO fields will be filled (changing the protocol hash), so a formal prepare will be rerun into `results/p2/m3_<RUN_ID>/` for the canonical training run.

## Files

- Protocol (rules frozen; OOF decision frozen; freeze block pending): `configs/p2/m3_protocol.yaml`
- Fold table (1481 grid windows, session/window_start/fold/batch): `configs/p2/m3_folds.csv`
- Code:
  - `scripts/p2/m3_common.py` — constants, candidate registry, one-factor validation, GO gate
  - `scripts/p2/m3_folds.py` — fold table builder + light OOF probe (no training)
  - `scripts/p2/m3_metrics.py` — canonical metrics, per-fold/activity/batch, selection, OOF verification
  - `scripts/p2/m3_features.py` — C4/C5 views, causal source-host behavior features, bucket mapping
  - `scripts/p2/m3_prepare.py` — build prepared fold cache from frozen strict v2 fold cache (no training)
  - `scripts/p2/m3_models.py` — G0 GAT / FlowMLP / XGBoost training loops, losses, diagnostics
  - `scripts/p2/m3_train.py` — synthetic smoke mode + GO-gated formal runner + aggregation/report
- Tests: `tests/p2/test_m3_protocol.py`, `test_m3_metrics.py`, `test_m3_features.py`, `test_m3_prepare.py`, `test_m3_train_smoke.py` (34 tests OK)
- Smoke evidence (synthetic only): `results/p2/m3_smoke_20261230_smoke_full/` (15 candidates × 2 folds × 2 seeds = 60 runs, 0 failures)
- Pre-freeze dev artifacts (not canonical, no model outcomes): `results/p2/m3_folds_dev_20261230_probe/`, `results/p2/m3_dev_prepare1/`
- Strict v2 reference (p2-strict): canonical run `results/p2/m2_strict_v2_<id>`, fold cache `results/p2/m2_strict_v2_foldcache_<id>`

## Frozen OOF decision (lead, 2026-12-30 before any outcome)

Use the strict v2 fold-epoch OOF manifest: **704,192** keys.
- fold_a val 227,699 (Normal 181,904; Scan 25,099; DoS/DDoS 11,286; BruteForce 7,936; WebAttack 1,474)
- fold_b val 476,493 (Normal 165,794; Scan 11,170; DoS/DDoS 292,989; BruteForce 5,897; WebAttack 643)
- OOF supports: Normal 347,698; Scan 36,269; DoS/DDoS 304,275; BruteForce 13,833; WebAttack 2,117
- Accounting: old frozen 704,738 − 546 cross-fold = 704,192; v1 canonical 703,736 − 69 lost (fold_a→b 39, fold_b→a 30, all Normal) + 525 old-frozen Normal intra-fold re-admitted = 704,192; intersection with v1 canonical = 703,667.
- Target windows: 301 (fold_a 159 / fold_b 142); old start-scored windows: 284 (151 / 133).
- Context: total graph nodes 837,374 = 704,192 supervised + 133,182 context; context labels are never used; prepared cache sets context y=-1.

## Candidate matrix (15; 2 folds × 3 seeds = 90 runs)

C0: C0-GAT (parent), C0-XGB99, C0-MLP99, C0-GAT76, C0-MLP76.
C1-shuffle (parent C0-GAT). C2-activity-equal, C2-class-weight (parent C0-GAT). C3-grouped-val-selector (parent C0-GAT). C4-hide-port, C4-zero-service-attrs, C4-service-bucket (parent C0-GAT). C5-no-service-history, C5-host-only, C5-host-addback (parent C0-GAT).

One factor at a time verified by `m3_common.validate_candidate_matrix` and tests. Seeds 42/2027/3407. GAT/MLP: Adam lr 0.005, wd 1e-4, max 61 epochs, patience 6, one optimizer step per training graph, CPU only (4 torch threads). XGB: original-compatible recipe (max 500 rounds, early stop 20, pooled val fixed5), libomp path. 3 workers max.

C5 scope: source-host behavior only (8 causal features: flow count / active windows / dst fanout / service fanout over 15/60-minute windows; read-before-update; resets at session/fold/gap>5min; log1p+z-score fit on training-fold supervised rows only). Destination-host and edge-level behavior features are explicitly **not implemented** and not claimed.

## Commands

### Smoke (allowed now; synthetic only; no raw/strict data)

```bash
.venv/bin/python -B scripts/p2/m3_train.py --smoke --run-id <NEW_ID>
# -> results/p2/m3_smoke_<NEW_ID>/  (~15 s, 15 candidates, 2 folds x 2 seeds, reduced budget)
```

### Tests

```bash
.venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_m3_*.py' -v
# 34 tests OK
```

### After strict v2 freeze + independent review + lead GO

1. Fill `strict_v2_freeze` (script/config hashes, canonical run, fold cache run, review PASS, lead GO) and set `status: frozen_for_M3_training` in `configs/p2/m3_protocol.yaml`; do this before prepare so prepared_manifest records the final protocol hash.
2. Prepare (no training; ~1–2 min real raw):
```bash
.venv/bin/python -B scripts/p2/m3_prepare.py \
  --run-id <RUN_ID> \
  --fold-cache-dir results/p2/m2_strict_v2_foldcache_<id> \
  --go
```
3. Formal training (90 runs; 3 workers × 4 threads; CPU only):
```bash
.venv/bin/python -B scripts/p2/m3_train.py --run-id <RUN_ID> --go --jobs 3
```
4. Recompute summary/selection from saved OOF predictions:
```bash
.venv/bin/python -B scripts/p2/m3_train.py --run-id <RUN_ID> --recompute --jobs 1
```

Runtime estimate: prepare ~1–2 min; 78 GAT runs at 3 workers ≈ 25–50 min typical (per-epoch ~4.1 s fold_a train, ~2.5 s fold_b train; typical early stop 10–30 epochs); MLP/XGB ~2–3 min; aggregation/checksums ~5 min. Worst case all-61-epochs ≈ 85–90 min.

## Evidence boundary

Development 2-fold batch-grouped OOF only. No independent final evaluation; M5 blocked. Old frozen test batches are absorbed into development folds; no sealed-test claim. minute_start availability is a simulation baseline. Shared sessions/hosts remain across folds. Weak labels.
