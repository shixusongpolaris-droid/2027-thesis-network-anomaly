# G1_no_service preflight (task 121)

- generated: 2026-12-31T13:24:45+08:00
- protocol_sha256: `278537e65ddd954a75c2eb2555f0bc3630f23a3465cf5f2182a4420857c46813`
- checks: 57 total, 0 failed, **all_passed=True**
- elapsed: 49.23s

| check | passed |
|---|---|
| frozen_m3_run | yes |
| frozen_m3_prepared | yes |
| frozen_m4a_run | yes |
| frozen_m4b_run | yes |
| frozen_m4b_nograph_120b_run | yes |
| frozen_audit_118 | yes |
| g1_reference_params_91109 | yes |
| g1_reference_tensors_47 | yes |
| service_relation_params_43456 | yes |
| state_keys_27_no_service | yes |
| registered_params_47653 | yes |
| grad_active_39365 | yes |
| non_grad_unused_8288 | yes |
| no_service_gatconv_modules | yes |
| shared_init_equal_g1_reference_27 | yes |
| initial_equiv_separate_build | yes |
| init_reproducible_same_seed | yes |
| init_differs_across_seeds | yes |
| manual_two_host_relation_forward | yes |
| host_path_gradient_active | yes |
| service_connection_change_before_conversion_invariant | yes |
| first_batch_grad_and_update | yes |
| reject_g1_checkpoint | yes |
| reject_g1_no_graph_checkpoint | yes |
| factory_rejects_g1_candidate | yes |
| manifest_unique_keys_704192 | yes |
| fold_a_train_graphs | yes |
| fold_a_val_graphs | yes |
| fold_a_supervised | yes |
| fold_a_val_alignment_all_zero | yes |
| fold_a_fit_alignment | yes |
| fold_a_fold_labels | yes |
| fold_a_activity_capture_batch_present | yes |
| fold_b_train_graphs | yes |
| fold_b_val_graphs | yes |
| fold_b_supervised | yes |
| fold_b_val_alignment_all_zero | yes |
| fold_b_fit_alignment | yes |
| fold_b_fold_labels | yes |
| fold_b_activity_capture_batch_present | yes |
| context_flows_133182 | yes |
| cross_fold_keys_zero | yes |
| no_service_view_vs_g1_equivalence | yes |
| no_service_validator_accepts_all_views | yes |
| two_relation_validator_rejects_illegal | yes |
| g1_four_relation_validator_not_relaxed | yes |
| g1_baseline_replay | yes |
| g1_no_graph_120b_reuse_unchanged | yes |
| adapter_clean_input_passes | yes |
| adapter_rejects_train_feature +1_before_trainer | yes |
| adapter_rejects_val_supervised_mask_flip_before_trainer | yes |
| adapter_rejects_actual_input_order_swap_before_trainer | yes |
| adapter_storage_row_reorder_passes_identical | yes |
| adapter_later_seed_clean | yes |
| adapter_later_seed_mutation_rejected | yes |
| first_step_gate_rejects_mutated_item | yes |
| first_batch_gate_blocks_without_pilot | yes |

- G1 replay: rows=2112576 flips=0 max_abs_prob_diff=0.0 mean_macro_f1=0.8208731238997848
- G1_no_graph reuse rows=2112576 all_passed=True
