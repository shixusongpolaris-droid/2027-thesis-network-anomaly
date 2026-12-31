# 120B test logs (final state)

All tests were run from the project root with the project virtualenv
(`.venv/bin/python -B`); no formal training was run. Final lead-run logs with
16/9/21/16 tests are in `tests/lead/`; earlier pre-integration logs remain at
`tests/` for history (the earlier 46/46 state is superseded by this final state).

| Log (final, tests/lead/) | Command | Result |
|---|---|---|
| `test_m4b_nograph.log` | `.venv/bin/python -B tests/p2/test_m4b_nograph.py -v` | 16 tests, OK |
| `test_m4b_nograph_temporal.log` | `.venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v` | 9 tests, OK |
| `test_m4b_nograph_120b.log` | `.venv/bin/python -B tests/p2/test_m4b_nograph_120b.py -v` | 21 tests, OK |
| `test_m4b_nograph_temporal_120b.log` | `.venv/bin/python -B tests/p2/test_m4b_nograph_temporal_120b.py -v` | 16 tests, OK |

Total: **62/62**. The 21-test 120B file covers manual worst-direction expectations
(`[-0.03, +0.01, +0.05]` lower-better worst `+0.05`, higher-better worst
`-0.03`), all-negative and tie cases, the actual 12 rows against
`results/audit_120/worst.csv`, synthetic and real four-category both-wrong
decomposition against `audit_120/error_cells.csv`, and temp-copy/test-budget
guard integration (normal 2-pilot, later-only, resume, and post-gate mutations
of pilot weight, protocol snapshot, pilot verification/report, dependencies and
sources). The guard tests restore every temporarily mutated source file and
assert its SHA-256 afterwards. The 16-test temporal 120B file covers the
negative-count/index-conservation regressions and state semantics. The
pre-existing 25 tests (16 + 9) also pass.

Additional compatibility check: existing `gate_fault_tests` from
`scripts/p2/m4b_nograph_preflight.py` (run directly against temp directories,
not the frozen original run) passed **6/6** scenario checks with the new fast
guard; see `gate_fault_tests_compat.log`. No preflight output was written into
the original run directory.

Final revision metadata: `run_manifest.json` 659f8abb… (superseded by the
post-tests finalization run recorded in the root manifest), checksums feafa52d…
(354/354 at the first finalization; the authoritative final checksums hash is
recorded in docs/120B and the root manifest/checksums after the last refresh).
