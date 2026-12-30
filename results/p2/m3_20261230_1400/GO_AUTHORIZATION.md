# M3 formal run GO authorization

- Run ID: `20261230_1400`
- Protocol: `configs/p2/m3_protocol.yaml` (frozen; sha256 `98701da3fca3bb44f0ac20c383f94d231a62317bbac4452ae0936cc8997a0791`)
- Prepared cache: `results/p2/m3_20261230_1400/prepared` (from frozen fold cache `results/p2/m2_strict_v2_foldcache_20261230_1326`)
- Explicit GO: lead message to p2-m3 at 2026-12-30 ~14:11 +08:00, after strict v2 canonical 1337 and independent audit `results/audit_111` (84 PASS / 0 FAIL / 1 documentation-only WARN) and user/GPT review hold.
- Launch command: `.venv/bin/python -B scripts/p2/m3_train.py --run-id 20261230_1400 --go --jobs 3`
- Scope: 15 candidates × 2 folds × 3 seeds = 90 runs; CPU only; 3 workers × 4 torch threads; no protocol/prepared-cache/frozen-file changes after launch; all success/failure/interrupted records preserved; no seed replacement.
- Evidence boundary: development 2-fold batch-grouped OOF only; no G1/G2 claim; no independent validation.
