# 122B Step 3 — per-epoch actual training-order evidence

## Code (active scripts)
- `scripts/p2/m4b_train_adapter.py`: `epochs_evidence_digest`; `check_full_forward_sequence` now records, for every epoch,
  the compact `window_index_sequence` (indices into the verified plan order), `window_sequence_digest`,
  `fingerprint_digest`, `expected_fingerprint_digest` and `matches_plan`, all derived from real forward-hook records.
- `scripts/p2/m4b_no_service_train.py`: NEW runs write `order_evidence_version=2`, `actual_epochs`,
  `actual_epochs_sha256` into `order_traces/` and the digest/version into the audit; order failure also fails
  if per-epoch evidence is not passing. Old 121 traces are never rewritten.
- `scripts/p2/m4b_no_service_verify.py`: `verify_epoch_order_evidence` recomputes each epoch from the compact
  index sequence + expected plan fingerprints and stored digests; `verify_task` enforces it for v2 traces.
  Legacy 121 traces (no version 2) pass the old checks only and report `legacy=true`.
- `tests/p2/test_m4b_no_service_122b.py`: 6 unit tests (clean, permutation, truncation, digest tamper,
  out-of-range/epoch count, adapter actual-order deviation).

## Evidence (`order_evidence/`)
- `order_evidence.json` (+ `run_stdout.log`): real temp `--test-budget 1` run (no formal training) wrote
  version-2 trace for fold_a/seed42 (epochs_run=1, n_train=142; sequence fixed order; digest binding and
  audit digest match). `verify --mode task` passed with `order_epoch_evidence.passed=true, legacy=false`.
  Tampering permutation / truncation / fingerprint_digest / sequence_digest all fail with
  `order_epoch_evidence`. Legacy 121 trace passes old checks (`legacy=true`, version 1); all six legacy
  order traces are byte-identical between original RUN and revision dir. `all_ok=true`.

No formal training; original frozen RUN remains 252/252 OK.
