# G1_no_graph independent review

- generated: 2026-12-31T10:55:00+08:00
- **all_passed: True** (exit_code 0)
- checkpoints: 6 new + 6 reused = 12 unique verified
- baseline G1 replay: 6 checkpoints, 2112576 rows, flips 0, max diff 0.0
- tables: main=1200cmp/0mm, paired=822cmp/0mm, per_fold=1386cmp/0mm, confusion=1800cmp/0mm, five_class=1080cmp/0mm, anomaly=576cmp/0mm, highlights=270cmp/0mm, same_key=840cmp/0mm, error_decomposition=1392cmp/0mm, fold_equal=126cmp/0mm, group_equal=234cmp/0mm, stability=174cmp/0mm, g1_replay=42cmp/0mm, context=147cmp/0mm, cost=123cmp/0mm, task_status=26cmp/0mm, audit_120=156cmp/0mm

| fold | seed | best epoch | epochs | max prob diff | flips | passed |
|---|---:|---:|---:|---:|---:|---|
| fold_a | 42 | 12 | 18 | 0.0 | 0 | True |
| fold_a | 2027 | 9 | 15 | 0.0 | 0 | True |
| fold_a | 3407 | 12 | 18 | 0.0 | 0 | True |
| fold_b | 42 | 10 | 16 | 3.4924596548080444e-10 | 0 | True |
| fold_b | 2027 | 11 | 17 | 0.0 | 0 | True |
| fold_b | 3407 | 22 | 28 | 0.0 | 0 | True |

- OOF: G1_no_graph|42: n=704192 passed=True; G1_no_graph|2027: n=704192 passed=True; G1_no_graph|3407: n=704192 passed=True; G1|42: n=704192 passed=True; G1|2027: n=704192 passed=True; G1|3407: n=704192 passed=True

