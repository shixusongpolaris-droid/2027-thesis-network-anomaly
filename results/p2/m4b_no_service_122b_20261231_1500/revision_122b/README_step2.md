# 122B Step 2 — formal shared postprocess and rebuild evidence

## Code (active scripts)
- `scripts/p2/m4b_no_service_common.py`: enhanced `build_no_service_oof` (six fold files pre-checked;
  explicit missing fold/seed/path; fold/seed/candidate/keys/metadata/probability/argmax validation;
  no partial OOF write on missing fold); new `run_post_steps` shared entry.
- `scripts/p2/m4b_no_service_train.py`: `--post-only` entry; unified guard refusing
  `--test-budget`, `--skip-preflight-check`, `--skip-post`, `--no-snapshots` on the official run
  directory before any write; training end uses the shared 5-step postprocess.
- `scripts/p2/m4b_no_service_finalize.py`: thin recovery wrapper around the same shared entry.

## Formal postprocess order
`build_no_service_oof (merge+alignment) -> technical_verification -> report -> supplement -> independent_review`
(supplement writes the 120B-convention 63-row table that review checks).

## Evidence
- `rebuild_evidence.json` (+ `run_stdout.log`): temp copy with six fold predictions kept and three
  derived OOF + old report tables removed; one `--post-only` command rebuilds 3 OOF files and all
  report/supplement tables; second execution leaves weights/logs/per-run predictions unchanged;
  OOF and report-table hashes equal the revision; missing `fold_b_seed_2027.parquet` stops,
  names `fold_b|2027` + path, writes no OOF, weights/logs unchanged. `all_ok=true`.
- `official_option_guards.json`: all four test-only flags refused on the official dir (rc=1) and
  the frozen original RUN state unchanged.
- `../step2_summary.json`, `../tests_step2.log`, `../source_step2/`.

Original frozen RUN remains 252/252 OK; no formal training.
