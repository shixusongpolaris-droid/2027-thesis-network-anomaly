# 120B verification artifacts

- `original_checksums_recheck.txt` — `shasum -a 256 -c checksums.txt` on the
  frozen original run: 261/261 OK (exit 0).
- `report_stdout.txt` — fixed report run against REV (exit 0).
- `verify_review_stdout.txt` — fixed independent review against REV:
  all_passed=True, exit 0, 17 tables, 10,394 comparisons, 0 mismatches,
  12 unique verified checkpoints (6 new + 6 reused baseline), 6/6 OOF passed.
- `verification_summary.json` — machine-readable summary of original integrity,
  report, review, technical verification, test counts, source hashes,
  unchanged/changed artifacts and notes.
- `unchanged_artifacts.csv` — byte-identical non-temporal files with SHA-256.

Temporal artifacts under `REV/temporal/` and `REV/temporal_index.csv` are owned
by another agent and are intentionally excluded from these comparisons.
