#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Preflight for the 121 G1_no_service run (frozen before any formal training).

Checks: frozen upstream manifests, architecture/init/parameter contract, view
construction and input alignment, G1 baseline replay, G1_no_graph reuse,
adapter input-mutation faults (0 optimizer steps), two-relation validator,
architecture-mismatch refusal and first-batch-gate negative case.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_no_service_arch as ns  # noqa: E402
from scripts.p2 import m4b_no_service_common as nsc  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402

ARCH = ns.ARCH
FOLDS = nsc.FOLDS


class Checks:
    def __init__(self):
        self.items: List[Dict[str, Any]] = []

    def add(self, name: str, passed: bool, expected: Any = None, actual: Any = None):
        self.items.append({"check": name, "passed": bool(passed), "expected": expected, "actual": actual})
        if not passed:
            print(f"[preflight] FAIL {name}: expected={expected} actual={actual}", flush=True)

    @property
    def all_passed(self) -> bool:
        return all(i["passed"] for i in self.items)

    @property
    def n_failed(self) -> int:
        return sum(1 for i in self.items if not i["passed"])


def sha_manifest_checks(name: str, cdir: Path, cfile: str, expected_sha: str, log: Path,
                        expected_lines: int | None = None) -> Dict[str, Any]:
    r = nsc.verify_manifest_checksums(name, cdir, cfile)
    r["expected_sha256_match"] = bool(r["manifest_sha256"] == expected_sha)
    ok = bool(r["passed"] and r["manifest_sha256"] == expected_sha
              and (expected_lines is None or r["total_lines"] == expected_lines))
    return {"name": name, "passed": ok, "lines": r["total_lines"], "returncode": r["returncode"],
            "manifest_sha256": r["manifest_sha256"], "expected_sha256": expected_sha,
            "ok_lines": r["ok_lines"], "fail_lines": r["fail_lines"]}


def architecture_checks(check: Checks, cfg: Dict[str, Any], data, ns_views, g1_views, pre_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    # G1 reference contract
    ref = ns.build_g1_reference(42, 99)
    ref_info = {"n_params": int(sum(p.numel() for p in ref.parameters())), "n_tensors": len(ref.state_dict())}
    out["g1_reference"] = ref_info
    check.add("g1_reference_params_91109", ref_info["n_params"] == 91109, 91109, ref_info["n_params"])
    check.add("g1_reference_tensors_47", ref_info["n_tensors"] == 47, 47, ref_info["n_tensors"])
    # service-relation parameter count from G1 keys
    g1_keys = ma.expected_state_keys("G1")
    ns_keys = ns.expected_state_keys()
    removed = [k for k in g1_keys if "service" in k]
    out["removed_service_keys"] = removed
    check.add("service_relation_params_43456", 43456 == 91109 - ns.REGISTERED_PARAMS, 43456, 91109 - ns.REGISTERED_PARAMS)
    check.add("state_keys_27_no_service", len(ns_keys) == 27 and not any("service" in k for k in ns_keys),
              27, len(ns_keys))
    model = ns.build_model(seed=42)
    info = ns.verify_model_identity(model)
    out["model_contract"] = {k: info[k] for k in ("architecture", "class", "n_params_registered", "n_params_flow_path",
                                                  "n_params_host_graph_path", "n_gatconv_modules", "n_state_tensors",
                                                  "service_modules", "state_keys_sha256", "partition")}
    out["init_equivalence"] = ns.get_last_init()
    check.add("registered_params_47653", info["n_params_registered"] == 47653, 47653, info["n_params_registered"])
    check.add("grad_active_39365", ns.GRAD_ACTIVE_PARAMS == 39365, 39365, ns.GRAD_ACTIVE_PARAMS)
    check.add("non_grad_unused_8288", ns.NON_GRAD_UNUSED_OUTPUT_PARAMS == 8288, 8288, ns.NON_GRAD_UNUSED_OUTPUT_PARAMS)
    check.add("no_service_gatconv_modules", info["n_gatconv_modules"] == 4 and info["service_modules"] == 0, 4, info["n_gatconv_modules"])
    init = ns.get_last_init()
    check.add("shared_init_equal_g1_reference_27", init["all_shared_initial_tensors_equal"] and init["n_shared_tensors"] == 27,
              True, init["n_shared_tensors"])
    out["initial_equivalence_seed42"] = ns.assert_initial_identity_equivalence(42)
    check.add("initial_equiv_separate_build", out["initial_equivalence_seed42"]["all_shared_equal"], True, True)
    # different seeds differ; same seed independently equal
    other = ns.build_model(seed=2027)
    same = bool(all(torch.equal(model.state_dict()[k], ns.build_model(seed=42).state_dict()[k]) for k in ns.expected_state_keys()))
    diff = any(not torch.equal(model.state_dict()[k], other.state_dict()[k]) for k in ("flow_encoder.weight", "conv1.convs.<flow___to___host>.lin_src.weight"))
    check.add("init_reproducible_same_seed", same, True, same)
    check.add("init_differs_across_seeds", diff, True, diff)
    # forward on first actual graph: manual two-host-relation forward, service invariance, host path active
    v = ns_views["fold_a"][0][0]
    fc = ns.forward_checks(model, v, 0)
    out["forward_checks"] = {k: fc[k] for k in ("passed", "gat_modules_called", "gatconv_module_count",
                                               "model_forward_manual_max_abs_diff", "service_connection_change_max_abs_diff",
                                               "host_feature_change_max_abs_diff", "hook_counts", "n_flows", "n_hosts")}
    check.add("manual_two_host_relation_forward", fc["passed"] and fc["model_forward_manual_max_abs_diff"] <= 1e-6,
              "manual diff <= 1e-6", fc["model_forward_manual_max_abs_diff"])
    check.add("host_path_gradient_active", fc["host_feature_change_max_abs_diff"] > 0.0, "> 0", fc["host_feature_change_max_abs_diff"])
    out["conversion_service_invariance"] = ns.conversion_service_invariance(ns.g1_full_views(data, "fold_a")[0][0], model)
    check.add("service_connection_change_before_conversion_invariant",
              out["conversion_service_invariance"]["passed"], True, out["conversion_service_invariance"])
    # backward on first actual training batch
    item = mmodel._prepare_items(ns_views["fold_a"][0], "gat")[0]
    bp = ns.backward_probe(model, item, step=True)
    out["backward_probe_first_batch"] = {"passed": bp["passed"],
                                         "n_params_nonzero_grad": bp["gradient"]["n_params_with_nonzero_grad"],
                                         "non_grad_params_no_grad": bp["gradient"]["non_grad_params_no_grad"],
                                         "grad_active_all_changed": bp["update"]["grad_active_params_all_changed"],
                                         "non_grad_bitwise_unchanged": bp["update"]["non_grad_params_bitwise_unchanged"]}
    check.add("first_batch_grad_and_update", bp["passed"], True, out["backward_probe_first_batch"])
    # reject foreign checkpoints: G1 and G1_no_graph (both 47 tensors)
    foreign = {}
    for label, rel in (("G1", "results/p2/m4b_20261230_1930/arch/checkpoints/G1/fold_a_seed_42.pt"),
                       ("G1_no_graph", "results/p2/m4b_nograph_120b_20261231_1045/arch/checkpoints/G1_no_graph/fold_a_seed_42.pt")):
        p = ROOT / rel
        tmp = pre_dir / f"foreign_{label}.pt"
        shutil.copyfile(p, tmp)
        try:
            ns.load_state_checked(tmp, 42)
            rejected = False; err = None
        except ns.IdentityMismatch as exc:
            rejected = True; err = str(exc)[:220]
        foreign[label] = {"rejected": rejected, "error": err}
        tmp.unlink(missing_ok=True)
    out["foreign_checkpoint_refusal"] = foreign
    check.add("reject_g1_checkpoint", foreign["G1"]["rejected"], True, foreign["G1"])
    check.add("reject_g1_no_graph_checkpoint", foreign["G1_no_graph"]["rejected"], True, foreign["G1_no_graph"])
    # architecture mismatch factory
    try:
        ns.make_model_for_candidate({"id": "G1", "architecture": "G1", "model": "gat"}, 99, 42)
        mismatch_rejected = False
    except ns.IdentityMismatch:
        mismatch_rejected = True
    check.add("factory_rejects_g1_candidate", mismatch_rejected, True, mismatch_rejected)
    return out


def alignment_checks(check: Checks, cfg: Dict[str, Any], data, man, ns_views, g1_views) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    exp = cfg["expected"]
    out["manifest_rows"] = int(len(man))
    out["manifest_unique_keys"] = int(man[["session", "record"]].drop_duplicates().shape[0])
    check.add("manifest_unique_keys_704192", out["manifest_unique_keys"] == exp["unique_supervised_keys"],
              exp["unique_supervised_keys"], out["manifest_unique_keys"])
    for fold in FOLDS:
        n_fit = len(ns_views[fold][0]); n_val = len(ns_views[fold][1])
        n_sup = int(sum(int(v["supervised"].sum()) for v in ns_views[fold][1]))
        n_ctx = int(sum(int(v["x_dict"]["flow"].shape[0]) for v in ns_views[fold][1])) - n_sup
        out[fold] = {"train_graphs": n_fit, "val_graphs": n_val, "supervised": n_sup, "context_val_flows": n_ctx,
                     "supports": {str(k): int(v) for k, v in enumerate(
                                  np.bincount(np.concatenate([v["y"].numpy()[v["supervised"].numpy().astype(bool)]
                                                              for v in ns_views[fold][1]]), minlength=5))}}
        check.add(f"{fold}_train_graphs", n_fit == exp["train_graphs"][fold], exp["train_graphs"][fold], n_fit)
        check.add(f"{fold}_val_graphs", n_val == exp["val_graphs"][fold], exp["val_graphs"][fold], n_val)
        check.add(f"{fold}_supervised", n_sup == exp["supervised_rows"][fold], exp["supervised_rows"][fold], n_sup)
        # actual validation batch export vs manifest
        actual = ma.export_actual_batches(ns_views[fold][1], fold, "val")
        other = set(zip(man[man.fold.astype(str) != fold]["session"].astype(str),
                        man[man.fold.astype(str) != fold]["record"].astype(int)))
        cve = ma.compare_val_export(actual, man, fold, other_fold_keys=other)
        out[fold]["validation_alignment"] = {k: cve[k] for k in ("n_actual", "n_expected", "missing", "extra",
                                                                 "y_mismatch", "avail_window_mismatch", "fold_mismatch",
                                                                 "target_order_mismatch", "node_index_mismatch",
                                                                 "window_key_mismatch", "cross_fold_keys", "order_exact",
                                                                 "duplicate_actual", "passed")}
        check.add(f"{fold}_val_alignment_all_zero", cve["passed"], True, out[fold]["validation_alignment"])
        # fit export vs sorted prepared graphs + disjoint from OOF
        exp_fit = ma.expected_fit_export(ns_views[fold][0], fold)
        act_fit = ma.export_actual_batches(ns_views[fold][0], fold, "fit")
        oof_keys = set(zip(man[man.fold.astype(str) == fold]["session"].astype(str),
                           man[man.fold.astype(str) == fold]["record"].astype(int)))
        fa = ma.fit_alignment(act_fit, exp_fit, oof_keys)
        out[fold]["fit_alignment"] = {k: fa[k] for k in ("n_actual", "n_expected", "missing", "extra",
                                                         "y_mismatch", "overlap_with_oof_keys", "order_exact_sorted",
                                                         "passed")}
        check.add(f"{fold}_fit_alignment", fa["passed"], True, out[fold]["fit_alignment"])
        check.add(f"{fold}_fold_labels", bool((actual["fold"].astype(str) == fold).all()), fold, "ok")
        check.add(f"{fold}_activity_capture_batch_present",
                  bool(cve["n_actual"] == int(actual["node_index"].notna().sum()) and len(actual) > 0), True, True)
    out["total_context_val_flows"] = int(sum(out[f]["context_val_flows"] for f in FOLDS))
    check.add("context_flows_133182", out["total_context_val_flows"] == exp["context_flows_expected"],
              exp["context_flows_expected"], out["total_context_val_flows"])
    # cross-fold key disjointness
    ka = set(zip(man[man.fold.astype(str) == "fold_a"]["session"].astype(str), man[man.fold.astype(str) == "fold_a"]["record"].astype(int)))
    kb = set(zip(man[man.fold.astype(str) == "fold_b"]["session"].astype(str), man[man.fold.astype(str) == "fold_b"]["record"].astype(int)))
    out["cross_fold_keys"] = int(len(ka & kb))
    check.add("cross_fold_keys_zero", len(ka & kb) == 0, 0, len(ka & kb))
    # view equivalence vs G1 reference: flow/host identical, only service removed
    eq = {f: ns.views_equivalence(g1_views[f], ns_views[f]) for f in FOLDS}
    out["view_equivalence_vs_g1"] = eq
    check.add("no_service_view_vs_g1_equivalence", all(v["all_ok"] for v in eq.values()), True,
              {f: eq[f]["splits"] for f in eq})
    # two-relation validator accepts all views, rejects 4-relation G1 views and service mutation
    bad = []
    for fold in FOLDS:
        for v in ns_views[fold][0] + ns_views[fold][1]:
            try:
                ns.validate_no_service_graph_inputs(v["x_dict"], v["edge_index_dict"], node_dims={"flow": 99, "host": 2})
            except Exception as exc:  # noqa: BLE001
                bad.append(str(exc))
    check.add("no_service_validator_accepts_all_views", len(bad) == 0, 0, len(bad))
    g1v = g1_views["fold_a"][1][0]
    rejects = {}
    try:
        ns.validate_no_service_graph_inputs(g1v["x_dict"], g1v["edge_index_dict"], node_dims={"flow": 99, "host": 2})
        rejects["four_relation_g1_view"] = False
    except ns.InputViewError:
        rejects["four_relation_g1_view"] = True
    try:
        x = {"flow": g1v["x_dict"]["flow"], "host": g1v["x_dict"]["host"], "service": g1v["x_dict"]["service"]}
        ns.validate_no_service_graph_inputs(x, {("flow", "to", "host"): g1v["edge_index_dict"][("flow", "to", "host")],
                                                ("host", "rev_to", "flow"): g1v["edge_index_dict"][("host", "rev_to", "flow")]},
                                            node_dims={"flow": 99, "host": 2})
        rejects["service_node_kept"] = False
    except ns.InputViewError:
        rejects["service_node_kept"] = True
    # asymmetric reverse edge rejected
    v0 = ns_views["fold_a"][1][0]
    e = {k: v.clone() for k, v in v0["edge_index_dict"].items()}
    e[("host", "rev_to", "flow")] = e[("host", "rev_to", "flow")][:, :-1].contiguous()
    try:
        ns.validate_no_service_graph_inputs(v0["x_dict"], e, node_dims={"flow": 99, "host": 2})
        rejects["asymmetric_reverse"] = False
    except ns.InputViewError:
        rejects["asymmetric_reverse"] = True
    out["validator_rejections"] = rejects
    check.add("two_relation_validator_rejects_illegal", all(rejects.values()), True, rejects)
    # G1 four-relation validator still requires service (not relaxed)
    try:
        from scripts.p2 import models as pm
        pm.validate_graph_inputs(ns_views["fold_a"][0][0]["x_dict"], ns_views["fold_a"][0][0]["edge_index_dict"],
                                 node_dims={"flow": 99, "host": 2, "service": 3}, family="G1")
        g1_strict = False
    except Exception:  # noqa: BLE001
        g1_strict = True
    check.add("g1_four_relation_validator_not_relaxed", g1_strict, True, g1_strict)
    return out


def adapter_fault_checks(check: Checks, data, ns_views, pre_dir: Path) -> Dict[str, Any]:
    """Same process: bind fresh digests, then inject faults into temp data copies."""
    out: Dict[str, Any] = {"cases": {}}
    tmp = Path(tempfile.mkdtemp(prefix="ns_adapter_fault_"))
    out["temp_root"] = str(tmp)
    expected = adapter.current_bound(ns, data, FOLDS)
    # clean pass: same verified views are returned and passed to trainer
    v0 = adapter.build_verified_views(ns, data, "fold_a", expected, task={"fold": "fold_a", "seed": 2027})
    out["cases"]["clean_input_passes"] = {"passed": bool(v0["passed"]),
                                          "input_digest": v0["combined_digest"]}
    check.add("adapter_clean_input_passes", v0["passed"], True, v0["combined_digest"])

    def run_case(name: str, mutate):
        work = copy.deepcopy(data["folds"])
        mutate(work)
        tmp_data = {"folds": work}
        adapter.reset_stats()
        adapter.reset_task_audit()
        try:
            adapter.build_verified_views(ns, tmp_data, "fold_a", expected, task={"fold": "fold_a", "seed": 2027},
                                         log_path=pre_dir / f"adapter_fault_{name}.json")
            res = {"rejected": False, "first_diff": None, "optimizer_steps": adapter.STATS["adam_steps"],
                   "trainer_calls": adapter.STATS["trainer_calls"]}
        except adapter.InputMismatch as exc:
            res = {"rejected": True, "first_diff": exc.first_diff, "optimizer_steps": adapter.STATS["adam_steps"],
                   "trainer_calls": adapter.STATS["trainer_calls"], "error": str(exc)}
        out["cases"][name] = res
        check.add(f"adapter_rejects_{name}_before_trainer",
                  bool(res["rejected"] and res["optimizer_steps"] == 0 and res["trainer_calls"] == 0),
                  {"rejected": True, "optimizer_steps": 0}, res)
        return res

    def mut_train_feature(work):
        g = work["fold_a"]["graphs_fit"][0]
        g["flow76_std"][0, 0] = np.float32(g["flow76_std"][0, 0] + 1.0)

    def mut_val_mask(work):
        g = work["fold_a"]["graphs_val"][0]
        sup = g["supervised"]
        idx = int(np.flatnonzero(sup)[0])
        sup[idx] = not bool(sup[idx])

    def mut_order(work):
        gs = work["fold_a"]["graphs_fit"]
        gs[0]["target_order"], gs[1]["target_order"] = int(gs[1]["target_order"]), int(gs[0]["target_order"])

    run_case("train_feature +1", mut_train_feature)
    run_case("val_supervised_mask_flip", mut_val_mask)
    run_case("actual_input_order_swap", mut_order)

    def reorder_raw(work):
        work["fold_a"]["graphs_fit"] = list(reversed(work["fold_a"]["graphs_fit"]))
        work["fold_a"]["graphs_val"] = list(reversed(work["fold_a"]["graphs_val"]))

    tmp_data = {"folds": copy.deepcopy(data["folds"])}
    reorder_raw(tmp_data["folds"])
    v1 = adapter.build_verified_views(ns, tmp_data, "fold_a", expected, task={"fold": "fold_a", "seed": 2027})
    out["cases"]["raw_storage_row_reorder_restored_by_stable_keys"] = {
        "passed": bool(v1["passed"] and v1["combined_digest"] == v0["combined_digest"]),
        "digest_before": v0["combined_digest"], "digest_after": v1["combined_digest"],
        "note": "rows reversed in raw storage; rebuild sorts by target_order (stable key) -> identical input"}
    check.add("adapter_storage_row_reorder_passes_identical", v1["combined_digest"] == v0["combined_digest"],
              v0["combined_digest"], v1["combined_digest"])
    # later-only entry: bound from preflight, verify fold_b clean; mutation of fold_b rejected
    vb = adapter.build_verified_views(ns, data, "fold_b", expected, task={"fold": "fold_b", "seed": 3407})
    out["cases"]["later_seed_fold_b_clean"] = {"passed": bool(vb["passed"]), "input_digest": vb["combined_digest"]}
    check.add("adapter_later_seed_clean", vb["passed"], True, vb["combined_digest"])
    work = copy.deepcopy(data["folds"])
    work["fold_b"]["graphs_fit"][0]["flow76_std"][0, 0] = np.float32(work["fold_b"]["graphs_fit"][0]["flow76_std"][0, 0] + 1.0)
    adapter.reset_stats(); adapter.reset_task_audit()
    try:
        adapter.build_verified_views(ns, {"folds": work}, "fold_b", expected, task={"fold": "fold_b", "seed": 3407})
        rb = {"rejected": False}
    except adapter.InputMismatch as exc:
        rb = {"rejected": True, "first_diff": exc.first_diff, "optimizer_steps": adapter.STATS["adam_steps"],
              "trainer_calls": adapter.STATS["trainer_calls"]}
    out["cases"]["later_seed_fold_b_mutated_rejected"] = rb
    check.add("adapter_later_seed_mutation_rejected",
              bool(rb["rejected"] and adapter.STATS["adam_steps"] == 0 and adapter.STATS["trainer_calls"] == 0),
              {"rejected": True, "optimizer_steps": 0}, rb)
    # trainer-entrance check: expected plan vs a mismatched item raises before first step (direct unit)
    adapter.reset_stats(); adapter.reset_task_audit()
    plan = adapter.expected_forward_plan(v0["views_fit"])
    adapter.set_expected_plan(plan)
    bad_item = mmodel._prepare_items(v0["views_fit"], "gat")[0]
    bad_item["x_dict"] = {"flow": bad_item["x_dict"]["flow"].clone(), "host": bad_item["x_dict"]["host"].clone()}
    bad_item["x_dict"]["flow"][0, 0] += 1.0
    adapter._FORWARD_RECORDS.append({"window_key": bad_item.get("window_key"),
                                     "target_order": int(bad_item.get("target_order", -1)),
                                     "fingerprint": adapter.item_fingerprint(bad_item)})
    try:
        adapter.assert_first_step_inputs()
        step_res = {"rejected": False}
    except adapter.InputMismatch as exc:
        step_res = {"rejected": True, "first_diff": exc.first_diff, "optimizer_steps": adapter.STATS["adam_steps"]}
    out["cases"]["first_optimizer_step_input_mismatch_rejected"] = step_res
    check.add("first_step_gate_rejects_mutated_item",
              bool(step_res["rejected"] and adapter.STATS["adam_steps"] == 0), True, step_res)
    adapter.reset_task_audit()
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def gate_negative_check(check: Checks, pre_dir: Path, cfg_path: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """First-batch gate must block non-first tasks when no pilot artifacts exist."""
    import scripts.p2.m4b_no_service_train as train_mod
    import yaml as _yaml
    cfg2 = _yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="ns_gate_neg_"))
    try:
        run_dir = tmp / "empty_run"
        (run_dir / "arch").mkdir(parents=True)
        bound = {"architecture": ARCH, "detail": {}, "input_digests": {}}
        g = train_mod.first_batch_gate(run_dir, nsc.sha(cfg_path), cfg2, test_mode=True,
                                       log_path=pre_dir / "gate_negative_empty_run.json", bound=bound)
        rec = {"passed_blocked": bool(not g["passed"]), "reasons": g["reasons"][:8],
               "reverified_attempted": g.get("reverified", {}).get("ran")}
        check.add("first_batch_gate_blocks_without_pilot", not g["passed"], False, g["passed"])
        return rec
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(nsc.DEFAULT_CONFIG))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--skip-gate-tests", action="store_true", help="debug only")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir).resolve() if args.run_dir else nsc.RUN_DIR
    arch_dir = run_dir / "arch"
    pre_dir = arch_dir / "preflight"; pre_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    protocol_sha = nsc.sha(cfg_path)
    checks = Checks()
    details: Dict[str, Any] = {}
    snap_info = nsc.ensure_config_snapshot(run_dir, cfg_path, protocol_sha)
    train_snap = nsc.ensure_snapshots(run_dir, "train", nsc.TRAIN_SNAPSHOT_FILES, protocol_sha,
                                      str(cfg["output"]["run_id"]), create=True)
    nsc.write_json(run_dir / "env.json", nsc.env_snapshot())
    commands = {
        "preflight": [".venv/bin/python", "-B", "scripts/p2/m4b_no_service_preflight.py", "--config", str(cfg_path.relative_to(ROOT))],
        "train": [".venv/bin/python", "-B", "scripts/p2/m4b_no_service_train.py", "--config", str(cfg_path.relative_to(ROOT))],
        "resume": [".venv/bin/python", "-B", "scripts/p2/m4b_no_service_train.py", "--config", str(cfg_path.relative_to(ROOT)), "--resume"],
        "pilot_verify": [".venv/bin/python", "-B", "scripts/p2/m4b_no_service_verify.py", "--mode", "pilot", "--run-dir", str(run_dir.relative_to(ROOT))],
        "technical_verification": [".venv/bin/python", "-B", "scripts/p2/m4b_no_service_verify.py", "--mode", "all", "--run-dir", str(run_dir.relative_to(ROOT))],
        "report": [".venv/bin/python", "-B", "scripts/p2/m4b_no_service_report.py", "--run-dir", str(run_dir.relative_to(ROOT))],
        "independent_review": [".venv/bin/python", "-B", "scripts/p2/m4b_no_service_verify.py", "--mode", "review", "--run-dir", str(run_dir.relative_to(ROOT)), "--log-dir", "results/p2/m4b_no_service_20261231_1250_review_logs"],
        "check_old": ["(cd results/p2/m4b_20261230_1930 && shasum -a 256 -c checksums.txt)",
                      "(cd results/p2/m4b_nograph_120b_20261231_1045 && shasum -a 256 -c checksums.txt)",
                      "(cd results/p2/m3_20261230_1400 && shasum -a 256 -c checksums.txt)"],
    }
    nsc.write_json(run_dir / "commands.json", commands)
    # 1) frozen upstream manifests
    fi = cfg["frozen_inputs"]
    frozen = [
        sha_manifest_checks("m3_run", ROOT / fi["m3"]["run_dir"], "checksums.txt", fi["m3"]["run_checksums_sha256"], pre_dir / "m3_checksums.log", 449),
        sha_manifest_checks("m3_prepared", ROOT / fi["m3"]["prepared_dir"], "prepared_checksums.txt", fi["m3"]["prepared_checksums_sha256"], pre_dir / "m3_prepared_checksums.log", 11),
        sha_manifest_checks("m4a_run", ROOT / fi["m4a"]["run_dir"], "checksums.txt", fi["m4a"]["run_checksums_sha256"], pre_dir / "m4a_checksums.log", 60),
        sha_manifest_checks("m4b_run", ROOT / fi["m4b"]["run_dir"], "checksums.txt", fi["m4b"]["run_checksums_sha256"], pre_dir / "m4b_checksums.log", 139),
        sha_manifest_checks("m4b_nograph_120b_run", ROOT / fi["m4b_nograph_120b"]["run_dir"], "checksums.txt", fi["m4b_nograph_120b"]["run_checksums_sha256"], pre_dir / "m4b_nograph_120b_checksums.log"),
        sha_manifest_checks("audit_118", ROOT / "results/audit_118", "checksums.txt", fi["audit_118"]["checksums_sha256"], pre_dir / "audit_118_checksums.log"),
    ]
    details["frozen_manifests"] = frozen
    for f in frozen:
        checks.add(f"frozen_{f['name']}", f["passed"], {"lines": f.get("lines"), "sha": f["expected_sha256"]}, f)
    # 2) data & views
    data, man = nsc.load_manifest_and_data(cfg)
    data["candidates"] = {ARCH: ns.candidate()}
    g1_views = nsc.g1_views_for_folds(data)
    ns_views = nsc.no_service_views_for_folds(data)
    bound = {"architecture": ARCH,
             "input_digests": {f: ns.input_digest(ns_views[f][0], ns_views[f][1]) for f in FOLDS},
             "detail": {f: adapter.detail_for(ns_views[f][0], ns_views[f][1]) for f in FOLDS}}
    details["architecture_checks"] = architecture_checks(checks, cfg, data, ns_views, g1_views, pre_dir)
    details["alignment"] = alignment_checks(checks, cfg, data, man, ns_views, g1_views)
    # 3) baseline replay G1 (full G1 view, 6 frozen checkpoints)
    base = nsc.replay_g1_baseline(data, cfg, g1_views, run_dir)
    details["g1_replay"] = {"all_passed": base["all_passed"], "n_checkpoints": base["n_checkpoints"],
                            "total_rows": base["total_rows"], "total_flips": base["total_flips"],
                            "max_abs_prob_diff": base["max_abs_prob_diff"],
                            "mean_macro_f1": base["mean_macro_f1"],
                            "mean_macro_f1_expected": base["mean_macro_f1_expected"],
                            "per_seed": base["per_seed_f1"]}
    checks.add("g1_baseline_replay", base["all_passed"], {"rows": 2112576, "flips": 0, "max_diff<=1e-5": True,
                                                          "mean_f1": 0.820873}, details["g1_replay"])
    # 4) 120B G1_no_graph reuse unchanged
    reuse = nsc.reuse_g1_no_graph(data, cfg, run_dir)
    details["g1_no_graph_reuse"] = {"all_passed": reuse["all_passed"], "total_rows": reuse["total_rows"],
                                    "seeds": reuse["seeds"]}
    checks.add("g1_no_graph_120b_reuse_unchanged", reuse["all_passed"], 2112576, reuse["total_rows"])
    # 5) adapter fault injection
    details["adapter_faults"] = adapter_fault_checks(checks, data, ns_views, pre_dir)
    # 6) first-batch gate negative (no pilot artifacts)
    if not args.skip_gate_tests:
        details["gate_negative"] = gate_negative_check(checks, pre_dir, cfg_path, cfg)
    # 7) preflight result
    elapsed = round(time.perf_counter() - t0, 2)
    result = {"generated_at": nsc.now_iso(), "run_id": str(cfg["output"]["run_id"]), "run_dir": str(run_dir),
              "protocol": str(cfg_path.relative_to(ROOT)), "protocol_sha256": protocol_sha,
              "config_snapshot_sha256": nsc.sha(run_dir / "config_snapshot.yaml"),
              "train_snapshot": train_snap, "architecture": ARCH,
              "input_digests": bound["input_digests"], "input_digest_detail": bound["detail"],
              "all_passed": checks.all_passed, "n_checks": len(checks.items), "n_failed": checks.n_failed,
              "failed": [i for i in checks.items if not i["passed"]], "elapsed_s": elapsed,
              "checks": checks.items, **details,
              "notes": "preflight frozen before training; no formal G1_no_service run started here. "
                       "Input digests/detail are bound here and re-checked per task by m4b_train_adapter."}
    nsc.write_json(run_dir / "preflight.json", result)
    # markdown summary
    lines = ["# G1_no_service preflight (task 121)", "",
             f"- generated: {result['generated_at']}",
             f"- protocol_sha256: `{protocol_sha}`",
             f"- checks: {len(checks.items)} total, {checks.n_failed} failed, **all_passed={checks.all_passed}**",
             f"- elapsed: {elapsed}s", "",
             "| check | passed |", "|---|---|"]
    for i in checks.items:
        lines.append(f"| {i['check']} | {'yes' if i['passed'] else 'NO'} |")
    lines += ["", f"- G1 replay: rows={base['total_rows']} flips={base['total_flips']} "
                  f"max_abs_prob_diff={base['max_abs_prob_diff']} mean_macro_f1={base['mean_macro_f1']}",
              f"- G1_no_graph reuse rows={reuse['total_rows']} all_passed={reuse['all_passed']}", ""]
    (run_dir / "preflight.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[preflight] all_passed={checks.all_passed} checks={len(checks.items)} failed={checks.n_failed} elapsed={elapsed}s")
    if not checks.all_passed:
        for i in checks.items:
            if not i["passed"]:
                print(f"  FAILED: {i['check']}")
    return 0 if checks.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
