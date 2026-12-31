#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for task 121: G1_no_service architecture + reusable input adapter.

Covers (B) architecture unit tests and (A) 120C input-adapter regression tests,
including same-process pilot->mutation rejection with 0 optimizer steps and
entry-level later-only / resume paths (test budget 1, temp run dirs only).
No formal training is started by this file.
"""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "p2", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_no_service_arch as ns  # noqa: E402
from scripts.p2 import m4b_no_service_common as nsc  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402

FOLDS = ["fold_a", "fold_b"]
CFG_PATH = ROOT / "configs/p2/m4b_no_service_protocol.yaml"


def small_view(flow_hosts, n_hosts, *, flow_dim=99, seed=0, n_flows=None):
    """Synthetic valid G1_no_service view.  flow_hosts: list of host-index lists
    (each flow must have 0 or 2 entries; a host may appear twice = A->A)."""
    gen = torch.Generator().manual_seed(seed)
    n = len(flow_hosts)
    xf = torch.randn(n, flow_dim, generator=gen)
    xh = torch.randn(n_hosts, 2, generator=gen)
    f2h, h2f = [], []
    for fi, hs in enumerate(flow_hosts):
        for h in hs:
            f2h.append((fi, h)); h2f.append((h, fi))
    e_fh = torch.tensor(f2h, dtype=torch.int64).t().contiguous() if f2h else torch.empty((2, 0), dtype=torch.int64)
    e_hf = torch.tensor(h2f, dtype=torch.int64).t().contiguous() if h2f else torch.empty((2, 0), dtype=torch.int64)
    y = torch.arange(n, dtype=torch.int64) % 5
    v = {"window_key": f"synth_{seed}", "target_order": 1, "flow_x": xf,
         "y": y, "supervised": torch.ones(n, dtype=torch.bool),
         "activity": torch.zeros(n, dtype=torch.int64), "batch": torch.zeros(n, dtype=torch.int64),
         "flow_keys": [(f"s{i}", i) for i in range(n)],
         "x_dict": {"flow": xf, "host": xh},
         "edge_index_dict": {("flow", "to", "host"): e_fh, ("host", "rev_to", "flow"): e_hf},
         "n_flows": n, "n_hosts": n_hosts, "n_services": 0}
    return v


def _clone_view(v):
    out = {}
    for k, val in v.items():
        if torch.is_tensor(val):
            out[k] = val.clone()
        elif isinstance(val, dict):
            out[k] = {kk: (vv.clone() if torch.is_tensor(vv) else copy.deepcopy(vv)) for kk, vv in val.items()}
        else:
            out[k] = copy.deepcopy(val)
    return out


class TestNoServiceModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ns.build_model(seed=42)
        cls.model.eval()

    def test_parameter_contract(self):
        info = ns.verify_model_identity(self.model)
        self.assertEqual(info["n_params_registered"], 47653)
        self.assertEqual(info["n_params_flow_path"], 3429)
        self.assertEqual(info["n_params_host_graph_path"], 44224)
        self.assertEqual(info["n_gatconv_modules"], 4)
        self.assertEqual(info["service_modules"], 0)
        self.assertEqual(info["n_state_tensors"], 27)
        self.assertEqual(ns.GRAD_ACTIVE_PARAMS, 39365)
        self.assertEqual(ns.NON_GRAD_UNUSED_OUTPUT_PARAMS, 8288)
        self.assertEqual(set(info["partition"]), {"conv1_flow_to_host", "conv1_host_to_flow", "conv2_flow_to_host",
                                                  "conv2_host_to_flow", "graph_proj", "flow_encoder", "norm", "classifier"})
        # G1 counts: 91,109 registered, 43,456 service-relation parameters
        self.assertEqual(91109 - 47653, 43456)
        for k in self.model.state_dict():
            self.assertNotIn("service", k)
        mods = [n for n, m in self.model.named_modules() if type(m).__name__ == "GATConv"]
        self.assertEqual(len(mods), 4)
        self.assertTrue(all("service" not in n for n in mods))

    def test_empty_graph(self):
        v = small_view([], 0)
        out = self.model(v["x_dict"], v["edge_index_dict"])
        self.assertEqual(tuple(out.shape), (0, 5))
        dbg = self.model(v["x_dict"], v["edge_index_dict"], debug=True)
        self.assertEqual(tuple(dbg["graph_proj"].shape), (0, 32))
        # empty flows with existing hosts / no edges also valid
        v2 = small_view([[], []], 2)
        out2 = self.model(v2["x_dict"], v2["edge_index_dict"])
        self.assertEqual(tuple(out2.shape), (2, 5))
        self.assertTrue(torch.isfinite(out2).all())
        self.assertTrue(torch.equal(self.model(v2["x_dict"], v2["edge_index_dict"], debug=True)["graph_proj"],
                                    torch.zeros(2, 32)))

    def test_isolated_flow_graph_branch_zero_flow_path_kept(self):
        v = small_view([[0, 0], []], 2, seed=3)
        self.model.eval()
        with torch.no_grad():
            dbg = self.model(v["x_dict"], v["edge_index_dict"], debug=True)
            iso = 1
            self.assertTrue(bool(torch.equal(dbg["graph_proj"][iso], torch.zeros(32))))
            self.assertTrue(bool((dbg["h_graph"][iso] == 0).all()))
            manual = self.model.classifier(self.model.norm(F.elu(self.model.flow_encoder(v["x_dict"]["flow"][iso:iso + 1]))))
            self.assertTrue(torch.allclose(dbg["logits"][iso:iso + 1], manual, atol=1e-6, rtol=0))
            self.assertGreater(float(dbg["graph_proj"][0].abs().max()), 0.0)

    def test_single_and_multi_neighbor_and_self_loop(self):
        # host0: single flow neighbour (A->A self-loop uses host0 twice); host1: 2 flow neighbours
        v = small_view([[0, 0], [1, 1], [1, 1]], 2, seed=5)
        ns.validate_no_service_graph_inputs(v["x_dict"], v["edge_index_dict"], node_dims={"flow": 99, "host": 2})
        fc = ns.forward_checks(self.model, v, 0)
        self.assertTrue(fc["passed"], fc)
        self.assertEqual(fc["n_flows"], 3)
        self.assertEqual(fc["n_hosts"], 2)
        # host with multiple neighbours receives messages from both flows: changing only one flow's path matters
        v2 = _clone_view(v)
        v2["x_dict"]["flow"][1] = v2["x_dict"]["flow"][1] + 2.0
        with torch.no_grad():
            a = self.model(v["x_dict"], v["edge_index_dict"])[0]
            b = self.model(v2["x_dict"], v2["edge_index_dict"])[0]
        # flow0's own feature unchanged; its host has no other flow -> host unchanged -> flow0 logits unchanged
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        with torch.no_grad():
            a1 = self.model(v["x_dict"], v["edge_index_dict"])[2]
            b1 = self.model(v2["x_dict"], v2["edge_index_dict"])[2]
        self.assertGreater(float((a1 - b1).abs().max()), 1e-6)

    def test_reverse_edges_required_and_asymmetric_rejected(self):
        v = small_view([[0, 1], [0, 1]], 2, seed=6)
        ns.validate_no_service_graph_inputs(v["x_dict"], v["edge_index_dict"], node_dims={"flow": 99, "host": 2})
        e = {k: t.clone() for k, t in v["edge_index_dict"].items()}
        e[("host", "rev_to", "flow")] = e[("host", "rev_to", "flow")][:, :-1].contiguous()
        with self.assertRaises(ns.InputViewError):
            ns.validate_no_service_graph_inputs(v["x_dict"], e, node_dims={"flow": 99, "host": 2})
        e2 = {k: t.clone() for k, t in v["edge_index_dict"].items()}
        e2[("host", "rev_to", "flow")] = torch.cat([e2[("host", "rev_to", "flow")], e2[("host", "rev_to", "flow")][:, :1]], dim=1)
        with self.assertRaises(ns.InputViewError):
            ns.validate_no_service_graph_inputs(v["x_dict"], e2, node_dims={"flow": 99, "host": 2})

    def test_renumbering_invariance(self):
        v = small_view([[0, 1], [0, 1], [1, 1], [0, 0]], 2, seed=7)
        # also non-contiguous host ids via a 4-host graph with unused hosts
        v = small_view([[3, 0], [0, 2], [2, 2], [3, 3]], 4, seed=8)
        perm_flow = torch.tensor([2, 0, 3, 1])
        perm_host = torch.tensor([1, 3, 0, 2])
        # new index i holds old node perm[i]; old -> new mapping is argsort(perm).
        new_flow = torch.argsort(perm_flow)
        new_host = torch.argsort(perm_host)
        v2 = _clone_view(v)
        v2["x_dict"]["flow"] = v["x_dict"]["flow"][perm_flow]
        v2["x_dict"]["host"] = v["x_dict"]["host"][perm_host]
        f2h = v["edge_index_dict"][("flow", "to", "host")]
        h2f = v["edge_index_dict"][("host", "rev_to", "flow")]
        v2["edge_index_dict"][("flow", "to", "host")] = torch.stack([new_flow[f2h[0]], new_host[f2h[1]]])
        v2["edge_index_dict"][("host", "rev_to", "flow")] = torch.stack([new_host[h2f[0]], new_flow[h2f[1]]])
        with torch.no_grad():
            l1 = self.model(v["x_dict"], v["edge_index_dict"])
            l2 = self.model(v2["x_dict"], v2["edge_index_dict"])
        self.assertTrue(torch.allclose(l1, l2[new_flow], atol=1e-6, rtol=0))
        # flow keys travel with the flow nodes: permuted view keeps old flow order -> permute outputs back
        self.assertTrue(torch.allclose(l2[new_flow], l1, atol=1e-6, rtol=0))

    def test_cross_graph_isolation(self):
        # component A: flows 0,1 with hosts 0,1; component B: flows 2,3 with hosts 2,3
        v = small_view([[0, 1], [0, 1], [2, 3], [2, 3]], 4, seed=9)
        v2 = _clone_view(v)
        v2["x_dict"]["host"][2:] = v2["x_dict"]["host"][2:] + 5.0
        v2["x_dict"]["flow"][2:] = v2["x_dict"]["flow"][2:] * 3.0
        with torch.no_grad():
            l1 = self.model(v["x_dict"], v["edge_index_dict"])
            l2 = self.model(v2["x_dict"], v2["edge_index_dict"])
        self.assertTrue(torch.equal(l1[:2], l2[:2]))
        self.assertFalse(torch.allclose(l1[2:], l2[2:]))

    def test_manual_two_host_relation_forward_bitwise(self):
        for seed, v in ((11, small_view([[0, 1], [0, 1], [1, 1]], 2, seed=11)),
                        (12, small_view([[0, 0], [0, 1], [1, 1], [1, 0]], 2, seed=12)),
                        (13, small_view([[3, 0], [0, 2], [2, 2], [3, 3], [1, 1]], 4, seed=13))):
            with torch.no_grad():
                logits = self.model(v["x_dict"], v["edge_index_dict"])
                manual = ns.manual_host_forward(self.model, v["x_dict"], v["edge_index_dict"])
            self.assertLessEqual(float((logits - manual).abs().max()), 1e-6, f"seed {seed}")

    def test_no_service_branch_bias_forward_hooks(self):
        v = small_view([[0, 1], [0, 1]], 2, seed=14)
        fc = ns.forward_checks(self.model, v, 0)
        self.assertTrue(fc["passed"], fc)
        self.assertEqual(sorted(fc["gat_modules_called"]),
                         ["conv1.convs.<flow___to___host>", "conv1.convs.<host___rev_to___flow>",
                          "conv2.convs.<flow___to___host>", "conv2.convs.<host___rev_to___flow>"])
        self.assertTrue(fc["gat_each_once_per_forward"])

    def test_flow_and_host_path_gradients_and_updates(self):
        v = small_view([[0, 1], [0, 1], [1, 1]], 2, seed=15)
        item = mmodel._prepare_items([v], "gat")[0]
        m = ns.build_model(seed=42)
        res = ns.backward_probe(m, item, step=True)
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["gradient"]["n_params_with_nonzero_grad"], 39365)
        self.assertTrue(res["gradient"]["flow_grads_all_present_nonzero_finite"])
        self.assertTrue(res["gradient"]["host_graph_grads_all_present_nonzero_finite"])
        self.assertTrue(res["gradient"]["non_grad_params_no_grad"])
        self.assertTrue(res["update"]["grad_active_params_all_changed"])
        self.assertTrue(res["update"]["non_grad_params_bitwise_unchanged"])
        self.assertTrue(res["update"]["flow_params_changed"])
        # no gradient reaches any non-existent service tensor
        self.assertFalse(any("service" in n for n, _ in m.named_parameters()))

    def test_foreign_checkpoints_rejected(self):
        for label, rel in (("G1", "results/p2/m4b_20261230_1930/arch/checkpoints/G1/fold_a_seed_42.pt"),
                           ("G1_no_graph", "results/p2/m4b_nograph_120b_20261231_1045/arch/checkpoints/G1_no_graph/fold_a_seed_42.pt")):
            p = ROOT / rel
            tmp = Path(tempfile.mkdtemp(prefix="ns_foreign_")) / f"{label}.pt"
            shutil.copyfile(p, tmp)
            try:
                with self.assertRaises(ns.IdentityMismatch):
                    ns.load_state_checked(tmp, 42)
            finally:
                shutil.rmtree(tmp.parent, ignore_errors=True)
        with self.assertRaises(ns.IdentityMismatch):
            ns.make_model_for_candidate({"id": "G1", "architecture": "G1", "model": "gat"}, 99, 42)
        with self.assertRaises(ns.IdentityMismatch):
            ns.make_model_for_candidate({"id": "G1_no_graph", "architecture": "G1_no_graph", "model": "gat"}, 99, 42)

    def test_initial_shared_tensors_equal_g1_reference(self):
        eq = ns.assert_initial_identity_equivalence(2027)
        self.assertTrue(eq["all_shared_equal"])
        self.assertEqual(len(eq["shared_tensors_equal"]), 27)
        self.assertEqual(eq["reference"]["n_params"], 91109)
        init = ns.get_last_init()
        self.assertEqual(init["no_service"]["n_params"], 47653)
        self.assertTrue(init["dropout"]["dropout"] == 0.3 and init["dropout"]["attention_dropout"] == 0.2)
        self.assertIn("rng_after_build", init)

    def test_validator_rejects_service_and_g1_validator_not_relaxed(self):
        v = small_view([[0, 1], [0, 1]], 2, seed=16)
        ns.validate_no_service_graph_inputs(v["x_dict"], v["edge_index_dict"], node_dims={"flow": 99, "host": 2})
        x = {"flow": v["x_dict"]["flow"], "host": v["x_dict"]["host"], "service": torch.zeros(2, 3)}
        with self.assertRaises(ns.InputViewError):
            ns.validate_no_service_graph_inputs(x, v["edge_index_dict"], node_dims={"flow": 99, "host": 2})
        e = dict(v["edge_index_dict"]); e[("flow", "to", "service")] = torch.empty((2, 0), dtype=torch.int64)
        with self.assertRaises(ns.InputViewError):
            ns.validate_no_service_graph_inputs(v["x_dict"], e, node_dims={"flow": 99, "host": 2})
        from scripts.p2 import models as pm
        with self.assertRaises(Exception):
            pm.validate_graph_inputs(v["x_dict"], v["edge_index_dict"],
                                     node_dims={"flow": 99, "host": 2, "service": 3}, family="G1")

    def test_conversion_service_invariance(self):
        data, _ = nsc.load_manifest_and_data(yaml.safe_load(CFG_PATH.read_text(encoding="utf-8")))
        g1v = ns.g1_full_views(data, "fold_a")[0][0]
        m = ns.build_model(seed=42)
        res = ns.conversion_service_invariance(g1v, m)
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["full_view_changed"])
        self.assertTrue(res["converted_views_identical"])
        self.assertEqual(res["inference_max_abs_diff"], 0.0)


class TestNoServiceAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
        cls.data, cls.man = nsc.load_manifest_and_data(cls.cfg)
        cls.data["candidates"] = {ns.ARCH: ns.candidate()}
        cls.bound = adapter.current_bound(ns, cls.data, FOLDS)

    def _mut(self, fn):
        work = copy.deepcopy(self.data["folds"])
        fn(work)
        return {"folds": work}

    def test_clean_and_fault_rejections_before_trainer(self):
        adapter.reset_stats(); adapter.reset_task_audit()
        v0 = adapter.build_verified_views(ns, self.data, "fold_a", self.bound, task={"fold": "fold_a", "seed": 2027})
        self.assertTrue(v0["passed"])
        self.assertEqual(adapter.STATS["trainer_calls"], 0)
        self.assertEqual(adapter.STATS["adam_steps"], 0)

        def train_feature(w):
            g = w["fold_a"]["graphs_fit"][0]
            g["flow76_std"][0, 0] = np.float32(g["flow76_std"][0, 0] + 1.0)

        def val_mask(w):
            g = w["fold_a"]["graphs_val"][0]
            i = int(np.flatnonzero(g["supervised"])[0])
            g["supervised"][i] = not bool(g["supervised"][i])

        def order(w):
            gs = w["fold_a"]["graphs_fit"]
            gs[0]["target_order"], gs[1]["target_order"] = int(gs[1]["target_order"]), int(gs[0]["target_order"])

        for label, fn, expect_prefix in (("train_feature", train_feature, "fold_a/fit["),
                                         ("val_mask", val_mask, "fold_a/val["),
                                         ("order", order, "fold_a/fit[")):
            adapter.reset_stats(); adapter.reset_task_audit()
            with self.assertRaises(adapter.InputMismatch) as ctx:
                adapter.build_verified_views(ns, self._mut(fn), "fold_a", self.bound,
                                             task={"fold": "fold_a", "seed": 2027})
            fd = ctx.exception.first_diff
            self.assertIsNotNone(fd, label)
            self.assertTrue(str(fd["key"]).startswith(expect_prefix), (label, fd))
            self.assertIn("expected", fd); self.assertIn("actual", fd)
            self.assertNotEqual(fd["expected"], fd["actual"])
            self.assertEqual(adapter.STATS["adam_steps"], 0, label)
            self.assertEqual(adapter.STATS["trainer_calls"], 0, label)

        def reorder(w):
            w["fold_a"]["graphs_fit"] = list(reversed(w["fold_a"]["graphs_fit"]))
            w["fold_a"]["graphs_val"] = list(reversed(w["fold_a"]["graphs_val"]))

        v1 = adapter.build_verified_views(ns, self._mut(reorder), "fold_a", self.bound)
        self.assertTrue(v1["passed"])
        self.assertEqual(v1["combined_digest"], v0["combined_digest"])
        self.assertEqual(adapter.STATS["trainer_calls"], 0)

    def test_first_step_gate_rejects_mutated_item_before_update(self):
        adapter.reset_stats(); adapter.reset_task_audit()
        v = adapter.build_verified_views(ns, self.data, "fold_a", self.bound)
        plan = adapter.expected_forward_plan(v["views_fit"])
        adapter.set_expected_plan(plan)
        item = mmodel._prepare_items(v["views_fit"], "gat")[0]
        mutated = dict(item); mutated["x_dict"] = {"flow": item["x_dict"]["flow"].clone(), "host": item["x_dict"]["host"].clone()}
        mutated["x_dict"]["flow"][0, 0] += 1.0
        adapter._FORWARD_RECORDS.append({"window_key": mutated.get("window_key"),
                                         "target_order": int(mutated.get("target_order", -1)),
                                         "fingerprint": adapter.item_fingerprint(mutated)})
        with self.assertRaises(adapter.InputMismatch) as ctx:
            adapter.assert_first_step_inputs()
        self.assertEqual(ctx.exception.first_diff["key"], "train_forward[0].fingerprint")
        self.assertEqual(adapter.STATS["adam_steps"], 0)
        adapter.reset_task_audit()

    def test_same_process_pilot_then_mutation_rejected_zero_steps(self):
        """Run the pilot (42/A,42/B, 1 epoch) in THIS process, bind inputs, then
        mutate one training feature / validation mask / order -> rejected before
        any optimizer step; unchanged passes and later seed runs."""
        from scripts.p2 import m4b_no_service_train as train_mod
        tmp = Path(tempfile.mkdtemp(prefix="ns_sameproc_"))
        try:
            train_mod.install_runtime_patches()
            arch_dir = tmp / "arch"
            train_cfg = {"max_epochs": 1, "patience": 1, "torch_threads": 4}
            bound = adapter.current_bound(ns, self.data, FOLDS)
            for fold in FOLDS:
                train_mod._AUDIT.update({"active": True, "first_step": None, "model": None, "counter": None, "init": None})
                adapter.reset_task_audit(); adapter.reset_stats()
                res, audit = adapter.verified_task({"candidate": ns.ARCH, "fold": fold, "seed": 42}, ns, self.data,
                                                   train_cfg, arch_dir, bound,
                                                   audit_path=tmp / f"input_audit_{fold}.json")
                self.assertTrue(audit["passed"])
                self.assertEqual(res["status"], "ok")
                self.assertGreater(adapter.STATS["adam_steps"], 0)
                self.assertEqual(adapter.STATS["adam_steps"], audit["expected_forward_count"] // max(int(res["epochs_run"]), 1) * int(res["epochs_run"]))
                self.assertTrue(audit["trainer_input_digest_matches_verified_views"])
                self.assertTrue(audit["actual_forward_order_all_epochs_match"])
                train_mod._AUDIT["active"] = False
            # first-batch check completed in-process: bind current actual inputs
            bound_after = adapter.current_bound(ns, self.data, FOLDS)
            self.assertEqual(bound_after["input_digests"], bound["input_digests"])
            # --- mutate -> must be rejected before the trainer (0 optimizer steps)
            g = self.data["folds"]["fold_a"]["graphs_fit"][0]
            old_val = float(g["flow76_std"][0, 0])
            g["flow76_std"][0, 0] = np.float32(old_val + 1.0)
            try:
                adapter.reset_stats(); adapter.reset_task_audit()
                with self.assertRaises(adapter.InputMismatch) as ctx:
                    adapter.build_verified_views(ns, self.data, "fold_a", bound_after, task={"fold": "fold_a", "seed": 2027})
                self.assertEqual(adapter.STATS["adam_steps"], 0)
                self.assertEqual(adapter.STATS["trainer_calls"], 0)
                self.assertTrue(str(ctx.exception.first_diff["key"]).startswith("fold_a/fit["))
                self.assertNotEqual(ctx.exception.first_diff["expected"], ctx.exception.first_diff["actual"])
            finally:
                g["flow76_std"][0, 0] = np.float32(old_val)
            # unchanged passes; later-seed task runs with verified views
            train_mod._AUDIT.update({"active": True, "first_step": None, "model": None, "counter": None, "init": None})
            adapter.reset_stats(); adapter.reset_task_audit()
            res2, audit2 = adapter.verified_task({"candidate": ns.ARCH, "fold": "fold_a", "seed": 2027}, ns, self.data,
                                                 train_cfg, arch_dir, bound_after,
                                                 audit_path=tmp / "input_audit_2027_a.json")
            self.assertTrue(audit2["passed"])
            self.assertEqual(adapter.STATS["trainer_calls"], 1)
            self.assertGreaterEqual(adapter.STATS["adam_steps"], 1)
            train_mod._AUDIT["active"] = False
            self.assertTrue((arch_dir / "results" / ns.ARCH / "fold_a_seed_2027.json").exists())
            self.assertTrue((arch_dir / "checkpoints" / ns.ARCH / "fold_a_seed_2027.pt").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestNoServiceEntry(unittest.TestCase):
    """Entry-level later-only and resume paths with test budget 1 in temp dirs."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="ns_entry_"))
        cls.train = ROOT / "scripts/p2/m4b_no_service_train.py"
        cls.verify = ROOT / "scripts/p2/m4b_no_service_verify.py"
        cls.run_dir = cls.tmp / "pilot"
        cls.pilot = cls._call(cls.train, "--config", CFG_PATH, "--no-snapshots", "--run-dir", cls.run_dir,
                              "--seeds", "42", "--folds", "fold_a", "fold_b", "--phase", "pilot", "--test-budget", "1")
        # stub baseline/reuse records (test budget only; no formal replay needed)
        for name, payload in (("m4b_no_service_g1_replay.json", {"all_passed": True, "n_checkpoints": 6, "total_rows": 2112576,
                                                                 "total_flips": 0, "max_abs_prob_diff": 0.0, "tasks": []}),
                              ("m4b_no_service_g1_no_graph_reuse.json", {"all_passed": True, "total_rows": 2112576, "seeds": []})):
            (cls.run_dir / name).write_text(json.dumps(payload), encoding="utf-8")
        cls.pilot_verify = cls._call(cls.verify, "--mode", "pilot", "--run-dir", cls.run_dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def _call(script, *args):
        return subprocess.run([sys.executable, "-B", str(script), *map(str, args)], cwd=str(ROOT),
                              capture_output=True, text=True)

    def test_later_only_entry_then_resume_skips_verified(self):
        self.assertEqual(self.pilot.returncode, 0, self.pilot.stdout[-2500:] + self.pilot.stderr[-1500:])
        self.assertEqual(self.pilot_verify.returncode, 0, self.pilot_verify.stdout[-2500:] + self.pilot_verify.stderr[-1500:])
        r = self._call(self.train, "--config", CFG_PATH, "--no-snapshots", "--run-dir", self.run_dir,
                       "--seeds", "2027", "--folds", "fold_a", "--test-budget", "1")
        self.assertEqual(r.returncode, 0, r.stdout[-2500:] + r.stderr[-1500:])
        self.assertIn("fast guard passed", r.stdout)
        self.assertTrue((self.run_dir / "arch/results/G1_no_service/fold_a_seed_2027.json").exists())
        self.assertTrue((self.run_dir / "arch/audits/input_adapter/fold_a_seed_2027.json").exists())
        ia = json.loads((self.run_dir / "arch/audits/input_adapter/fold_a_seed_2027.json").read_text(encoding="utf-8"))
        self.assertTrue(ia["passed"])
        self.assertTrue(ia["trainer_input_digest_matches_verified_views"])
        m = json.loads((self.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["status"], "test_complete")
        self.assertTrue(m["fast_guard_before_non_first_task"]["passed"])
        ck = self.run_dir / "arch/checkpoints/G1_no_service/fold_a_seed_2027.pt"
        sha0 = nsc.sha(ck)
        # resume entry: completed task skipped only after re-verification
        r2 = self._call(self.train, "--config", CFG_PATH, "--no-snapshots", "--run-dir", self.run_dir,
                        "--seeds", "2027", "--folds", "fold_a", "--test-budget", "1", "--resume")
        self.assertEqual(r2.returncode, 0, r2.stdout[-2500:] + r2.stderr[-1500:])
        self.assertIn("SKIP verified complete", r2.stdout)
        self.assertEqual(nsc.sha(ck), sha0)
        # binding exists and includes current input detail
        b = json.loads((self.run_dir / "arch/audits/pilot_gate_binding.json").read_text(encoding="utf-8"))
        self.assertTrue(b["values"]["input_digests"])
        self.assertTrue(b["values"]["input_digest_detail"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
