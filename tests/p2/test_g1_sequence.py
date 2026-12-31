#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 129 sequence-model tests: T/S/U wrappers, initialization, gradients, boundaries."""
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import synthetic_graph as sg
from scripts.p2 import g1_sequence as gs


class TestSequenceModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = sg.multi_neighbor_graph(flow_dim=99, seed=42)
        cls.x = cls.graph.x_dict
        cls.e = cls.graph.edges("legacy")
        cls.models = {k: gs.build_sequence_model(k, 42) for k in ("T", "S", "U")}
        cls.ref_g1 = gs.build_base("G1", 42)
        cls.ref_ng = gs.build_base("G1_no_graph", 42)
        cls.ref_g1.eval(); cls.ref_ng.eval()
        # nonconstant positive histories for all three hosts
        gen = torch.Generator().manual_seed(101)
        cls.hist = (torch.rand((3, 60), generator=gen) * 5).round().clamp(min=1)
        cls.idx = torch.tensor(cls.graph.src_idx, dtype=torch.long) % 3
        cls.y = torch.tensor([0, 1, 2, 3, 4, 0, 1], dtype=torch.long)

    def test_initialization_and_parameter_counts(self):
        info = gs.initial_identity(self.models, {"T": self.ref_g1, "U": self.ref_ng})
        self.assertTrue(info["base_all_equal"])
        self.assertTrue(info["new_all_equal"])
        self.assertEqual(info["base_state_keys"], 47)
        self.assertEqual(info["new_state_keys"], 5)
        self.assertEqual(info["params"]["T"]["gru"], 264)
        self.assertEqual(info["params"]["T"]["projection"], 256)
        self.assertEqual(info["params"]["T"]["new_total"], 520)
        self.assertEqual(info["params"]["T"]["total"], 91629)
        self.assertTrue(info["against_reference_bases"]["T"]["all_equal"])
        self.assertTrue(info["against_reference_bases"]["U"]["all_equal"])

    def test_order_transform_and_t_s_identical_when_input_same(self):
        a = torch.tensor([0, 0, 4, 1, 9, 7] + [0] * 54, dtype=torch.float32).unsqueeze(0)
        b = torch.tensor([0, 0, 9, 1, 4, 7] + [0] * 54, dtype=torch.float32).unsqueeze(0)
        self.assertTrue(torch.equal(gs.sequence_input(a, True), gs.sequence_input(b, True)))
        self.assertFalse(torch.equal(gs.sequence_input(a, False), gs.sequence_input(b, False)))
        # input already ascending: T and S compute identical values
        srt = torch.sort(self.hist, dim=1).values
        with torch.no_grad():
            for arm in ("T", "S"):
                self.models[arm].eval()
            ot = self.models["T"](self.x, self.e, srt, self.idx)
            os_ = self.models["S"](self.x, self.e, srt, self.idx)
        self.assertLessEqual(float((ot - os_).abs().max()), 1e-6)

    def test_cold_start_reproduces_g1_and_g1_no_graph(self):
        for arm in ("T", "S", "U"):
            z = gs.zero_history_reproduction(arm, self.models[arm], self.x, self.e)
            self.assertTrue(z["passed"], (arm, z))
        with torch.no_grad():
            zero = torch.zeros((3, 60), dtype=torch.float32)
            for arm in ("T", "S"):
                self.models[arm].eval()
                out = self.models[arm](self.x, self.e, zero, self.idx)
                ref = self.ref_g1(self.x, self.e)
                self.assertLessEqual(float((torch.softmax(out, 1) - torch.softmax(ref, 1)).abs().max()), 1e-5)
                self.assertEqual(int((out.argmax(1) != ref.argmax(1)).sum()), 0)
            self.models["U"].eval()
            out = self.models["U"](self.x, self.e, zero, self.idx)
            ref = self.ref_ng(self.x, self.e)
            self.assertLessEqual(float((torch.softmax(out, 1) - torch.softmax(ref, 1)).abs().max()), 1e-5)
            self.assertEqual(int((out.argmax(1) != ref.argmax(1)).sum()), 0)

    def test_graph_calls_t_s_positive_u_zero(self):
        for arm in ("T", "S"):
            c = gs.GraphCallCounter(self.models[arm].base); self.models[arm].eval()
            with torch.no_grad(): _ = self.models[arm](self.x, self.e, self.hist, self.idx)
            self.assertTrue(len(gs.graph_call_counts(c)) > 0)
            c.detach()
        c = gs.GraphCallCounter(self.models["U"].base); self.models["U"].eval()
        with torch.no_grad(): _ = self.models["U"](self.x, self.e, self.hist, self.idx)
        self.assertEqual(gs.graph_call_counts(c), {})
        c.detach()

    def test_no_incoming_with_history_keeps_f_and_m(self):
        g = sg.isolate_flows(self.graph, [0])
        for arm in ("T", "S", "U"):
            self.models[arm].eval()
            r = gs.no_incoming_history_check(self.models[arm], g.x_dict, g.edges("legacy"),
                                             self.hist, self.idx, 0)
            self.assertTrue(r["retains_f_and_m"], (arm, r))

    def test_sequence_gradients_and_graph_participation(self):
        for arm in ("T", "S", "U"):
            m = self.models[arm]
            m.zero_grad(set_to_none=True); m.train()
            out = m(self.x, self.e, self.hist, self.idx)
            loss = F.cross_entropy(out, self.y)
            loss.backward()
            grads = {n: (None if p.grad is None else float(p.grad.detach().norm())) for n, p in m.named_parameters()}
            for k in ("gru.weight_ih_l0", "gru.weight_hh_l0", "proj.weight"):
                self.assertIsNotNone(grads[k], (arm, k))
                self.assertTrue(torch.isfinite(torch.tensor(grads[k])) and grads[k] > 0, (arm, k, grads[k]))
            graph = {k: v for k, v in grads.items()
                     if k.startswith("base.graph_proj") or k.startswith("base.conv1") or k.startswith("base.conv2")}
            if arm == "U":
                self.assertTrue(all(v is None or v == 0 for v in graph.values()), "U graph grads")
            else:
                self.assertTrue(any(v is not None and v > 0 for v in graph.values()), f"{arm} graph participation")
            m.zero_grad(set_to_none=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
