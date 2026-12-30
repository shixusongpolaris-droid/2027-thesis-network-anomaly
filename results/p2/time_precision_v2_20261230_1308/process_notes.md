# Process notes

- v1 canonical run results/p2/time_precision_20261230_1134 and v1 strict run results/p2/m2_strict_20261230_1127 are preserved read-only; v1 code/config/tests are not edited.
- This v2 run uses p2-strict v2 generator scripts/p2/strict_v2.py + configs/p2/features_strict_v2.yaml for all three time assumptions, with a strict-code/config hash guard before/after each variant.
- Hash guard covers strict_v2.py, raw_observations.py, features_strict_v2.yaml and imported dependencies (build_stream.py, graph.py, features.yaml, v1 strict_isolation.py). build_strict_v2.py and strict_v2_fold_cache.py are not imported by this CLI path; their start hashes are recorded in protocol.json/manifest.json but they are not abort-guarded.
- Availability sensitivity counts are expected unchanged from v1 (same raw layer, same offsets, same availability rule); v2 only fixes strict target-window graph coverage.
- No M3/M4 training; no model weights or metrics; no git commit; no datasets/P0/P1/M2 overwrite.
