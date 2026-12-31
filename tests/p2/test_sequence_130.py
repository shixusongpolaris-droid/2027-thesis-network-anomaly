#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 130 unit tests: restored RNG, deterministic gradients and pre-use gate.

These tests use only synthetic graphs and never read the prepared caches.
They complement, but do not replace, the actual-object checks in
scripts/p2/sequence_130_preflight.py.
"""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import g1_sequence as gs
from scripts.p2 import m3_models as trainer
from scripts.p2 import m4b_train_adapter as adapter
from scripts.p2 import sequence_130 as s130
from scripts.p2 import synthetic_graph as sg


class TestSequence130(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.graph = sg.multi_neighbor_graph(flow_dim=99, seed=42)
        cls.x = cls.graph.x_dict
        cls.e = cls.graph.edges("legacy")
        cls.n = cls.graph.n_flows
        cls.ref_g1, cls.state_g1 = s130.build_historical_base("G1", 42)
        cls.ref_ng, cls.state_ng = s130.build_historical_base("G1_no_graph", 42)
        cls.models = {k: s130.build_sequence_model(k, 42) for k in ("T", "S", "U")}
        cls.rng_expected = s130.EXPECTED_POST_BASE_CPU_RNG_SHA256_SEED42
        gen = torch.Generator().manual_seed(101)
        cls.hist = (torch.rand((3, 60), generator=gen) * 5).round().clamp(min=1)
        cls.idx = torch.tensor(cls.graph.src_idx, dtype=torch.long) % 3
        cls.y = torch.tensor([0, 1, 2, 3, 4, 0, 1], dtype=torch.long)

    def _make_case(self, window_key="Syn|w0", target_order=0):
        mask = torch.tensor([True, True, True, True, False, False, False])
        y_all = torch.tensor([0, 1, 2, 3, 4, 0, 1])
        activity = torch.zeros(self.n, dtype=torch.int64)
        batch = torch.zeros(self.n, dtype=torch.int64)
        view = {
            "window_key": window_key, "session": "Syn",
            "window_start": "2017-01-01 00:00:00", "target_order": int(target_order),
            "x_dict": self.x, "edge_index_dict": self.e, "flow_x": self.x["flow"],
            "flow_keys": [("Syn", i) for i in range(self.n)],
            "supervised": mask, "y": y_all, "activity": activity, "batch": batch,
            "n_flows": self.n, "n_hosts": int(self.x["host"].shape[0]),
            "n_services": int(self.x["service"].shape[0]),
        }
        item = trainer._prepare_items([view], "gat")[0]
        raw = np.random.default_rng(130).integers(0, 6, size=(3, 60)).astype(np.int32)
        fh = self.e[("flow", "to", "host")]
        src = fh[1, :self.n].detach().cpu().numpy().astype(np.int64)
        uniq = np.unique(src)
        local = np.searchsorted(uniq, src).astype("<i4")
        global_i = local.copy()
        sup = np.flatnonzero(mask.numpy().astype(bool))
        expected = {
            "window_key": window_key, "first_row": 0, "hosts": int(len(uniq)),
            "nodes": int(self.n), "supervised": int(len(sup)),
            "counts_sha256": s130.sha256_int32(raw),
            "local_sha256": s130.sha256_int32(local),
            "global_sha256": s130.sha256_int32(global_i),
            "sup_idx_sha256": s130.sha256_int32(sup),
        }
        binding = s130.build_window_binding(
            view, item, raw, expected, fold="fold_a", split="val",
            expected_components=adapter.view_components(view),
            expected_keys_sha256=s130.keys_digest(item["keys"]),
            expected_y_sha256=s130.sha256_int64(item["y"].numpy()),
            oof_fold="fold_a", target_order=target_order, order_index=target_order)
        return binding, expected

    def test_post_base_rng_and_factory_identity(self):
        self.assertEqual(s130.rng_digest(self.state_g1), self.rng_expected)
        self.assertEqual(s130.rng_digest(self.state_ng), self.rng_expected)
        self.assertTrue(torch.equal(self.state_g1, self.state_ng))
        for arm, model in self.models.items():
            self.assertEqual(model.post_base_cpu_rng_sha256, self.rng_expected)
            self.assertTrue(torch.equal(model.post_base_rng_state, self.state_g1))
            self.assertEqual(gs.parameter_counts(model)["total"], 91629)
        info = gs.initial_identity(self.models, {"T": self.ref_g1, "U": self.ref_ng})
        self.assertTrue(info["base_all_equal"])
        self.assertTrue(info["new_all_equal"])
        self.assertTrue(info["against_reference_bases"]["T"]["all_equal"])
        self.assertTrue(info["against_reference_bases"]["U"]["all_equal"])
        # Building a wrapper must leave the historical post-base state in place.
        for arm in ("T", "S", "U"):
            m = s130.build_sequence_model(arm, 42)
            self.assertEqual(s130.rng_digest(torch.get_rng_state()), self.rng_expected)
            self.assertTrue(torch.equal(torch.get_rng_state(), self.state_g1))
            self.assertTrue(torch.equal(m.post_base_rng_state, self.state_g1))

    def test_train_mode_zero_history_reproduces_base(self):
        zero = torch.zeros((3, 60), dtype=torch.float32)
        for arm, model in self.models.items():
            ref = self.ref_g1 if arm in ("T", "S") else self.ref_ng
            st = self.state_g1 if arm in ("T", "S") else self.state_ng
            model.train()
            ref.train()
            with torch.no_grad():
                torch.set_rng_state(st)
                out_ref = ref(self.x, self.e)
                torch.set_rng_state(st)
                out_arm = model(self.x, self.e, zero, self.idx)
            self.assertEqual(float((out_ref - out_arm).abs().max()), 0.0, arm)
            self.assertTrue(torch.equal(out_ref.argmax(1), out_arm.argmax(1)), arm)

    def test_repeated_gradients_identical_under_restored_state(self):
        for arm, model in self.models.items():
            model.train()
            runs = []
            for _ in range(2):
                torch.set_rng_state(model.post_base_rng_state)
                model.zero_grad(set_to_none=True)
                out = model(self.x, self.e, self.hist, self.idx)
                loss = F.cross_entropy(out, self.y)
                loss.backward()
                grads = {n: (None if p.grad is None else p.grad.detach().clone())
                         for n, p in model.named_parameters()}
                runs.append((out.detach().clone(), float(loss.detach()), grads))
            self.assertTrue(torch.equal(runs[0][0], runs[1][0]), arm)
            self.assertEqual(runs[0][1], runs[1][1], arm)
            for name in runs[0][2]:
                g0, g1 = runs[0][2][name], runs[1][2][name]
                if g0 is None or g1 is None:
                    self.assertIs(g0, g1, (arm, name))
                else:
                    self.assertTrue(torch.equal(g0, g1), (arm, name))
            seq = {n: model.get_parameter(n).grad.norm().item() for n in
                   ("gru.weight_ih_l0", "gru.weight_hh_l0", "proj.weight")}
            self.assertTrue(all(np.isfinite(v) and v > 0 for v in seq.values()), (arm, seq))
            model.zero_grad(set_to_none=True)
            model.eval()

    def test_forward_consumes_rng_no_per_window_reset(self):
        model = self.models["T"]
        model.train()
        torch.set_rng_state(self.state_g1)
        before = torch.get_rng_state().clone()
        with torch.no_grad():
            o1 = model(self.x, self.e, self.hist, self.idx)
        after1 = torch.get_rng_state().clone()
        with torch.no_grad():
            o2 = model(self.x, self.e, self.hist, self.idx)
        after2 = torch.get_rng_state().clone()
        self.assertFalse(torch.equal(before, after1))
        self.assertFalse(torch.equal(after1, after2))
        self.assertFalse(torch.equal(o1, o2))
        model.eval()

    def test_actual_gate_valid_forward_shape_and_graph_calls(self):
        b, _ = self._make_case()
        order = s130.ForwardOrder("fold_a", "val", (0,), (b.window_key,))
        counter = s130.ForwardCallCounter(self.models)
        try:
            res = s130.forward_sequence(self.models, [b.item], [b], order,
                                        return_logits=True, call_counter=counter)
            self.assertEqual(counter.total(), 3)
            self.assertEqual(res["arms"]["T"]["windows"][0]["shape"], [self.n, 5])
            self.assertTrue(res["arms"]["T"]["windows"][0]["all_finite"])
            self.assertEqual(len(res["arms"]["U"]["graph_call_counts"]), 0)
            self.assertGreater(res["arms"]["T"]["graph_call_counts"].get("graph_proj", 0), 0)
            self.assertGreater(res["arms"]["S"]["graph_call_counts"].get("graph_proj", 0), 0)
        finally:
            counter.detach()

    def test_history_values_rejected_before_conversion(self):
        good = np.random.default_rng(131).integers(0, 5, size=(3, 60)).astype(np.int32)
        sha = s130.sha256_int32(good)
        bads = [
            ("nonfinite", np.where(np.arange(180).reshape(3, 60) == 0, np.nan, good).astype(np.float32)),
            ("noninteger", np.where(np.arange(180).reshape(3, 60) == 0, 1.5, good).astype(np.float32)),
            ("negative", np.where(np.arange(180).reshape(3, 60) == 0, -1, good).astype(np.int64)),
            ("overflow", np.where(np.arange(180).reshape(3, 60) == 0, 2 ** 31, good).astype(np.int64)),
            ("bool", np.ones((3, 60), dtype=bool)),
        ]
        for name, arr in bads:
            with self.subTest(name=name):
                with self.assertRaises(s130.InputBindingError) as ctx:
                    s130.validate_history_values(arr, sha, 3)
                self.assertEqual(ctx.exception.detector, "history_values")
        with self.assertRaises(s130.InputBindingError) as ctx:
            s130.validate_history_values(good[:2], sha, 3)
        self.assertEqual(ctx.exception.detector, "history_shape")
        with self.assertRaises(s130.InputBindingError) as ctx:
            s130.validate_history_values(good, "0" * 64, 3)
        self.assertEqual(ctx.exception.detector, "history_counts_sha")
        ok, got = s130.validate_history_values(good, sha, 3)
        self.assertEqual(got, sha)
        self.assertEqual(ok.dtype, np.dtype("<i4"))

    def _assert_negative(self, case, expected_detector, bindings, order, counter):
        counter.reset()
        with self.assertRaises(s130.InputBindingError, msg=case) as ctx:
            s130.forward_sequence(self.models, [b.item for b in bindings], bindings, order,
                                  return_logits=False, call_counter=counter)
        self.assertEqual(ctx.exception.detector, expected_detector, case)
        self.assertEqual(counter.total(), 0, case)

    def test_four_faults_rejected_with_zero_model_forward_calls(self):
        b0, _ = self._make_case("Syn|w0", 0)
        b1, _ = self._make_case("Syn|w1", 1)
        order = s130.ForwardOrder("fold_a", "val", (0, 1), ("Syn|w0", "Syn|w1"))
        # Clones are valid before mutation.
        s130.validate_forward_batch([b0.item], [b0], order, complete=False)
        s130.validate_forward_batch([b1.item], [b1], order, complete=False)
        counter = s130.ForwardCallCounter(self.models)
        try:
            # 1) supervision mask flip on the built view
            c1 = s130.clone_window_binding(b0)
            c1.view["supervised"][0] = ~c1.view["supervised"][0]
            self._assert_negative("supervision", "supervised_slice", [c1], order, counter)

            # 2) swap source host assignment of two context flows
            c2 = s130.clone_window_binding(b0)
            fh = c2.view["edge_index_dict"][("flow", "to", "host")]
            src = fh[1, :self.n].detach().cpu().numpy().astype(np.int64)
            ctx = np.flatnonzero(~c2.view["supervised"].numpy().astype(bool))
            pair = None
            for a in range(len(ctx)):
                for b in range(a + 1, len(ctx)):
                    if src[ctx[a]] != src[ctx[b]]:
                        pair = (int(ctx[a]), int(ctx[b]))
                        break
                if pair:
                    break
            self.assertIsNotNone(pair)
            i, j = pair
            oi, oj = int(fh[1, i]), int(fh[1, j])
            fh[1, i], fh[1, j] = oj, oi
            c2.view["edge_index_dict"][("host", "rev_to", "flow")] = torch.stack([fh[1], fh[0]], dim=0)
            self._assert_negative("host_swap", "flow_host_mapping", [c2], order, counter)

            # 3) change one history count after binding validation
            c3 = s130.clone_window_binding(b0)
            c3.history_raw = c3.history_raw.copy()
            c3.history_raw[0, 0] += 1
            self._assert_negative("history_count", "history_counts_sha", [c3], order, counter)

            # 4) swap two target windows in the actual forward order
            reversed_bindings = [s130.clone_window_binding(b1), s130.clone_window_binding(b0)]
            self._assert_negative("forward_order", "forward_order", reversed_bindings, order, counter)
        finally:
            counter.detach()


if __name__ == "__main__":
    unittest.main(verbosity=2)
