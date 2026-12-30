# Process notes

- results/p2/time_precision_20261230_1118 is preserved as a process/failed attempt: it was aborted by the strict-code hash guard because scripts/p2/strict_isolation.py changed during that run (after minute_start). It has no manifest/checksums and is not the canonical denominator.
- results/p2/time_precision_20261230_1124 is preserved as a superseded process run: all data, strict outputs and frozen code hashes were valid, but report.md formatted minute_end's offset as +60s instead of +59.999999s. It is not the canonical denominator; the report formatting was fixed and the canonical CLI rerun under a new run id.
- The canonical run was launched only after p2-strict's CODE FROZEN notice (strict_isolation.py 64ce2b78..., raw_observations.py 71d3d71a..., features_strict.yaml 33c8d22f...); strict_variant_comparison.json records strict_code_hashes, and the hash guard verifies all three variants used identical scripts/p2/strict_isolation.py, scripts/p2/raw_observations.py and configs/p2/features_strict.yaml.
- No old M2 diagnostics, datasets or P0/P1 artifacts were modified; no M3/M4 training was run; no git commit was made.
