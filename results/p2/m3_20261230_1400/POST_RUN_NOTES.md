# Post-run integrity notes — M3 run 20261230_1400

## 1. Checksum incident and resolution

- **Root cause:** the executed/frozen `scripts/p2/m3_train.py` `_write_checksums()` appended the `hashlib` object repr (`<sha256 _hashlib.HASH object @ ...>`) instead of `hexdigest()`. The first `checksums.txt` written at the end of formal training was therefore malformed (433 lines at that time, before the companion analysis tree existed).
- **Malformed backup:** not available. The malformed `checksums.txt` was overwritten during an earlier repair attempt before a backup copy was preserved. No `checksums.malformed.bak` is fabricated; the incident is recorded here and in `checksums_regeneration.json`.
- **Frozen code restored/unchanged:** `scripts/p2/m3_train.py` now has sha256 `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5`, identical to `manifest.json.code_sha256["m3_train.py"]` (the executed version). All manifest code hashes match current files. No frozen protocol, strict v2, prepared-cache, or training-logic file was changed.
- **Standalone regeneration helper:** `scripts/p2/m3_regenerate_checksums.py`, sha256 `f6e30e4ff7174178f583b922e4a581dc1033d50c548126188fa507b4d9be6a6b`. It is separate from frozen training code and only writes `checksums.txt` (plus this run's `checksums_regeneration.json` metadata when `--write-info` is used).
- **Command used for the final regeneration:**
  `.venv/bin/python -B scripts/p2/m3_regenerate_checksums.py --run-dir results/p2/m3_20261230_1400 --write-info`
- **Final coverage:** every regular file under `results/p2/m3_20261230_1400/` except `checksums.txt` itself, including `prepared/`, `predictions/`, `logs/`, `checkpoints/`, `results/`, `analysis/`, `manifest.json`, `summary.json`, `summary.csv`, `selection.json`, `report.md`, `POST_RUN_NOTES.md`, and `checksums_regeneration.json`. Exact final counts are recorded in `checksums_regeneration.json` and in the lead handoff (expected final coverage: **449 hashed files**, **450 regular files including checksums.txt**).
- **Verification:** `shasum -a 256 -c checksums.txt` must report all lines OK; the final checksums hash and count are recorded in `checksums_regeneration.json`/handoff.
- **Unchanged data:** predictions, per-run results, logs, checkpoints, prepared cache, analysis CSVs/JSON/MD, `manifest.json`, `summary.json`, `summary.csv`, `selection.json`, `per_*.csv`, `report.md`, `resource_usage.csv`, `failures.json`, `gradient_contributions.csv`, `extreme_graph_impact.csv`, `protocol_snapshot.json`, `train_console.log`, `GO_AUTHORIZATION.md` were not modified by the checksum regeneration. After the final regeneration, the run dir is frozen — no further writes.

## 2. Run completion and verification (for the record)

- 90/90 runs completed (15 candidates × 2 folds × 3 seeds), 0 failures; all result JSONs and per-run prediction files present. 90/90 statuses `ok` in `analysis/run_status.csv`.
- Recompute (`m3_train.py --recompute` on saved predictions) produced byte-identical `selection.json` and identical `summary.json` candidate/selection payload after dropping `generated_at`; failures 0.
- Companion `analysis/oof_verification.json`: 45/45 candidate-seed OOF sets checked, all passed: 704,192 rows, unique keys, missing=extra=duplicate=0, y/fold match canonical manifest, finite 5-class probabilities, sum-to-1 within 1e-5, argmax=pred, identical class supports.
- Strict primary ranking (frozen rule): winner **C4-zero-service-attrs**; eligible: C4-zero-service-attrs, C2-activity-equal, C0-GAT. Lenient diagnostic view: same winner/eligible; lenient is diagnostic only and was not used as primary.
- DoS/DDoS + BruteForce and 112A A/B warning artifacts: `analysis/dos_bf_analysis.csv`, `analysis/analysis_addendum.md`, `analysis/per_seed_fold_class_metrics.csv`, `analysis/worst_fold_summary.csv`, `analysis/class_miss_flags.csv`, `analysis/activity_coverage_by_fold.csv`, `analysis/selection_strict.json`, `analysis/selection_lenient_diagnostic.json`.
- Evidence boundary: development 2-fold batch-grouped OOF only; no independent final evaluation; no sealed-test claim; no G1/G2 claim.
