# G1_no_graph preflight (task 119)

- generated: 2026-12-31T09:38:59+08:00
- protocol sha256: `83f21b72ac34444502edc08e25e17885ceb110f4c3954bed2c6f4e8460af2f1c`
- config snapshot sha256: `83f21b72ac34444502edc08e25e17885ceb110f4c3954bed2c6f4e8460af2f1c`
- **all_passed: False** (43 checks, 3 failed)
- elapsed: 68.62 s

| check | passed |
|---|---|
| existing_checksums_m4b_run | True |
| existing_checksums_m3_run | True |
| existing_checksums_m3_prepared | True |
| existing_checksums_m4a_run | True |
| existing_checksums_audit_118 | True |
| audit_118_rebuild_difference_record | True |
| m4b_original_hashes_unchanged_after_rebuild | True |
| frozen_ref_docs_119 | True |
| frozen_ref_docs_118A | True |
| frozen_ref_docs_118 | True |
| frozen_ref_docs_117 | True |
| frozen_ref_architecture_yaml | True |
| frozen_ref_models_py | True |
| frozen_ref_m4b_arch_py | True |
| frozen_ref_m3_protocol | True |
| frozen_ref_m3_folds | True |
| frozen_ref_m3_prepared_manifest | True |
| frozen_ref_m3_checksums | True |
| frozen_ref_m4b_checksums | True |
| frozen_ref_m4a_checksums | True |
| frozen_ref_audit118_checksums | True |
| frozen_ref_audit118_inference_only | True |
| frozen_ref_group_assign | True |
| frozen_ref_m3_train.py | True |
| frozen_ref_m3_models.py | True |
| frozen_ref_m3_common.py | True |
| frozen_ref_m3_features.py | True |
| frozen_ref_m3_metrics.py | True |
| input_equivalence_G1_vs_no_graph_fold_a | True |
| input_equivalence_G1_vs_no_graph_fold_b | True |
| inputs_alignment_all_folds | False |
| input_context_flows_excluded | True |
| architecture_identity_every_build | True |
| same_seed_init_flow_path_identical | True |
| identity_mismatch_refusal_G1_weights | False |
| forward_hooks_manual_logits_graph_invariance | True |
| train_mode_forward_hooks_zero_graph | True |
| synthetic_backward_update_isolation | True |
| actual_first_batch_backward_update_isolation | True |
| effective_capacity_statement | True |
| g1_baseline_replay | True |
| unit_tests_test_m4b_nograph | True |
| first_batch_gate_fault_tests | False |

## Preserved old artifacts

| manifest | lines | OK | failed | sha match |
|---|---:|---:|---:|---|
| m4b_run | 139 | 139 | 0 | True |
| m3_run | 449 | 449 | 0 | True |
| m3_prepared | 11 | 11 | 0 | True |
| m4a_run | 60 | 60 | 0 | True |
| audit_118 | 15 | 15 | 0 | True |

- audit_118 rebuild: bound report `632725f46f21` vs current `d362409277d8`; rebuilt identical lines 15, false 0, M4B original hashes unchanged True
- baseline G1 replay: n=6 rows=2112576 flips=0 max_diff=0.0 passed=True

