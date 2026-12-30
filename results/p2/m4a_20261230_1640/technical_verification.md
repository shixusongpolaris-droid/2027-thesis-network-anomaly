# M4-A technical verification (all requested)

- generated: 2026-12-30T16:45:08+08:00
- candidate: `M4A-zero-service-attrs-shuffle`
- run_dir: `/Users/polaris/项目/2027-thesis-network-anomaly/results/p2/m4a_20261230_1640`
- seeds: [42, 2027, 3407]; folds: ['fold_a', 'fold_b']; tolerance: 0.0
- **all_passed: True**

| fold | seed | best epoch | epochs | n | max abs prob diff | flips | passed |
|---|---:|---:|---:|---:|---:|---:|---|
| fold_a | 42 | 4 | 10 | 227699 | 0.0 | 0 | True |
| fold_b | 42 | 9 | 15 | 476493 | 0.0 | 0 | True |
| fold_a | 2027 | 14 | 20 | 227699 | 0.0 | 0 | True |
| fold_b | 2027 | 4 | 10 | 476493 | 0.0 | 0 | True |
| fold_a | 3407 | 9 | 15 | 227699 | 0.0 | 0 | True |
| fold_b | 3407 | 1 | 7 | 476493 | 0.0 | 0 | True |

- frozen baseline unchanged: True; input audit: True; input digest matches audit: True

