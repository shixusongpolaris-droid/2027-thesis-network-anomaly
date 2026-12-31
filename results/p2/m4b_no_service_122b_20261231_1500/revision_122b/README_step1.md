# 122B Step 1 — 63-row error decomposition and independent review fix

Derived revision directory for 122A P1 (error-decomposition aggregation + review
subcount recomputation).  Original frozen RUN `results/p2/m4b_no_service_20261231_1250/`
was NOT modified (252/252 OK).  No training was run.

## What changed
- `scripts/p2/m4b_no_service_report.py`: 63 rows (3 scopes × 3 seeds × 7 labels:
  five classes + ALL_ATTACK + ALL_CLASSES).  Four both-wrong categories are over
  attack-truth rows; Normal-truth both-wrong is separate; ALL_CLASSES both-wrong =
  four attack categories + Normal-truth both-wrong.  No empty/NA labels.
- `scripts/p2/m4b_no_service_supplement.py`: 120B-convention table is now 63 rows
  with the same semantics; all conservation flags true.
- `scripts/p2/m4b_no_service_verify.py` review: independently recomputes all 63
  rows and every outer/split count from per-flow OOF predictions, plus checks
  same-key and 120B tables; rejects empty labels, missing/extra/duplicate rows,
  subitem +1 and equal transfers between subitems.

## Evidence (all under this directory)
- `step1_summary.json`: summary, per-seed support totals (704,192 / 356,494),
  script hashes, review/negative hashes, origin checksum.
- `negative_tests/negative_results.json` + `.log`: 7 cases — clean copy passes;
  subitem +1, equal transfer, empty label, missing row, duplicate row and
  120B-convention tamper are all rejected with first diff.
- `tests_step1.log`: `tests/p2/test_m4b_no_service.py` 18/18 OK.
- `source_step1/`: snapshots of the three changed scripts.
- `../independent_review.json`: revised review `all_passed=true`.

## Commands
```bash
.venv/bin/python -B scripts/p2/m4b_no_service_report.py --run-dir results/p2/m4b_no_service_122b_20261231_1500
.venv/bin/python -B scripts/p2/m4b_no_service_supplement.py --run-dir results/p2/m4b_no_service_122b_20261231_1500
.venv/bin/python -B scripts/p2/m4b_no_service_verify.py --mode review --run-dir results/p2/m4b_no_service_122b_20261231_1500 --log-dir results/p2/m4b_no_service_122b_20261231_1500_review_logs
.venv/bin/python -B results/p2/m4b_no_service_122b_20261231_1500/revision_122b/negative_tests/negative_review_122b.py
```

Step 2 (formal postprocess / rebuild evidence) and Step 3 (per-epoch order
evidence) are still pending; see 122B report for the full revision record.
