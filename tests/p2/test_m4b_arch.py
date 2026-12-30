# -*- coding: utf-8 -*-
"""M4-B architecture/entry tests: explicit architecture build, mismatch refusal,
branch gradients, isolated flows, empty graph, cross-graph isolation and
single-batch overfit for G1a / G1 / G0 replay.

Run from the repository root:

    .venv/bin/python -B tests/p2/test_m4b_arch.py -v
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "p2", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import models as p2m  # noqa: E402
import synthetic_graph as sg  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402


def cand(arch: str, cid: str | None = None) -> dict:
    return {"id": cid or arch, "architecture": arch, "model": "gat", "input": "full99",
            "loss": "ce", "selector": "pooled", "training_order": "fixed", "service_view": "zero_attrs"}


class TestExplicitArchitectureBuild(unittest.TestCase):
    def test_expected_param_counts_keys_and_classes(self):
        for arch, cls, n_params, n_keys in [
            ("G0", "G0Model", 86821, 42), ("G1a", "G1aModel", 87909, 45), ("G1", "G1Model", 91109, 47),
        ]:
            with self.subTest(arch=arch):
                m = ma.make_model_for_candidate(cand(arch), 99, 42)
                self.assertEqual(type(m).__name__, cls)
                self.assertEqual(m.architecture, arch)
                self.assertEqual(len(m.state_dict()), n_keys)
                if arch == "G0":
                    # lazy params materialize on first forward; count after
                    g = sg.micro_graph()
                    with torch.no_grad():
                        m(g.x_dict, g.edges("legacy"))
                    c = ma.verify_model_contract(m, arch)
                else:
                    c = ma.verify_model_contract(m, arch)
                self.assertEqual(c["n_params"], n_params)
                self.assertEqual(c["n_state_tensors"], n_keys)

    def test_build_model_gets_explicit_architecture_not_hardcoded_g0(self):
        # The old m3_models.make_model is hardcoded G0; the new entry must not use it.
        m_g1a = ma.make_model_for_candidate(cand("G1a"), 99, 7)
        m_g1 = ma.make_model_for_candidate(cand("G1"), 99, 7)
        self.assertEqual(type(m_g1a).__name__, "G1aModel")
        self.assertEqual(type(m_g1).__name__, "G1Model")
        self.assertNotEqual(type(m_g1a).__name__, "G0Model")
        # parameter names: G1a has no flow_encoder, G1 does
        self.assertNotIn("flow_encoder.weight", dict(m_g1a.named_parameters()))
        self.assertIn("flow_encoder.weight", dict(m_g1.named_parameters()))

    def test_state_dict_key_contract_is_exact(self):
        for arch, n in [("G0", 42), ("G1a", 45), ("G1", 47)]:
            keys = ma.expected_state_keys(arch)
            self.assertEqual(len(keys), n)
            self.assertEqual(len(set(keys)), n)
        self.assertIn("flow_encoder.weight", ma.expected_state_keys("G1"))
        self.assertNotIn("flow_encoder.weight", ma.expected_state_keys("G1a"))
        self.assertNotIn("graph_proj.weight", ma.expected_state_keys("G0"))
        self.assertIn("graph_proj.weight", ma.expected_state_keys("G1a"))


class TestArchitectureMismatchRefusal(unittest.TestCase):
    def test_g1_candidate_forced_to_g0_is_refused(self):
        with self.assertRaises(ma.ArchitectureMismatch):
            ma.build_checked_model(cand("G1"), 99, 42, forced_architecture="G0")

    def test_g1a_candidate_forced_to_g0_is_refused(self):
        with self.assertRaises(ma.ArchitectureMismatch):
            ma.build_checked_model(cand("G1a"), 99, 42, forced_architecture="G0")

    def test_g1_candidate_declaring_g0_architecture_is_refused(self):
        bad = cand("G1")
        bad["architecture"] = "G0"
        with self.assertRaises(ma.ArchitectureMismatch):
            ma.make_model_for_candidate(bad, 99, 42)

    def test_wrong_candidate_id_architecture_pairing_is_refused(self):
        bad = cand("G1", cid="G1a")
        with self.assertRaises(ma.ArchitectureMismatch):
            ma.expected_architecture(bad)

    def test_g0_checkpoint_loaded_as_g1_or_g1a_is_refused(self):
        g = sg.micro_graph()
        g0 = ma.make_model_for_candidate(cand("G0"), 99, 0)
        g0.train()
        g0(g.x_dict, g.edges("legacy"))  # materialize lazy params
        sd = {k: v.detach().clone() for k, v in g0.state_dict().items()}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "g0.pt"
            torch.save(sd, p)
            for arch in ("G1a", "G1"):
                with self.subTest(arch=arch):
                    with self.assertRaises(ma.ArchitectureMismatch):
                        # a G0 checkpoint has 42 keys: key-set mismatch vs 45/47
                        ma.load_and_replay(p, cand(arch), [], 0, expected_architecture_name=arch)

    def test_verify_contract_rejects_g0_model_as_g1(self):
        g = sg.micro_graph()
        g0 = ma.make_model_for_candidate(cand("G0"), 99, 0)
        with torch.no_grad():
            g0(g.x_dict, g.edges("legacy"))
        with self.assertRaises(ma.ArchitectureMismatch):
            ma.verify_model_contract(g0, "G1")


class TestBranchesAndGradients(unittest.TestCase):
    def setUp(self):
        self.g = sg.multi_neighbor_graph(seed=41)
        self.labels = sg.deterministic_labels(self.g.n_flows)
        self.mode = "legacy"

    def _item(self, g):
        sup = torch.arange(g.n_flows, dtype=torch.long)
        return {"x_dict": g.x_dict, "edge_index_dict": g.edges(self.mode),
                "y": self.labels, "sup_idx": sup, "n_total": g.n_flows}

    def test_g1a_and_g1_gradients_reach_required_branches(self):
        for arch in ("G1a", "G1"):
            with self.subTest(arch=arch):
                m = ma.make_model_for_candidate(cand(arch), 99, 42)
                probe = ma.gradient_probe(m, arch, self._item(self.g))
                self.assertTrue(probe["all_required_nonzero_finite"], probe["required_grads"])
                self.assertTrue(probe["graph_branch_ok"])
                if arch == "G1":
                    self.assertTrue(probe["flow_branch_ok"])
                    self.assertGreater(probe["flow_branch_grads"]["flow_encoder.weight"], 1e-9)
                else:
                    self.assertTrue(probe["flow_branch_ok"])
                    self.assertEqual(probe["flow_branch_grads"], {})

    def test_g0_replay_branch_gradients(self):
        m = ma.make_model_for_candidate(cand("G0"), 99, 42)
        probe = ma.gradient_probe(m, "G0", self._item(self.g))
        self.assertTrue(probe["all_required_nonzero_finite"], probe["required_grads"])

    def test_g1_isolated_flows_have_zero_graph_branch_and_flow_gradient(self):
        iso = sg.isolate_flows(self.g, [0, 2, 3])
        m = ma.make_model_for_candidate(cand("G1"), 99, 42)
        m.train()
        m.zero_grad(set_to_none=True)
        logits = m(iso.x_dict, iso.edges(self.mode), debug=True)
        self.assertIn("incoming_mask", logits)
        incoming = logits["incoming_mask"].cpu().numpy().astype(bool)
        self.assertFalse(bool(incoming[[0, 2, 3]].any()))
        gp = logits["graph_proj"].detach().cpu().numpy()
        self.assertEqual(float(np.abs(gp[[0, 2, 3]]).max()), 0.0)
        if incoming.any():
            self.assertGreater(float(np.abs(gp[incoming]).max()), 0.0)
        # flow path alone must be able to learn isolated flows: gradients reach flow_encoder
        loss = F.cross_entropy(logits["logits"], self.labels)
        loss.backward()
        names = dict(m.named_parameters())
        fg = names["flow_encoder.weight"].grad
        self.assertIsNotNone(fg)
        self.assertTrue(torch.isfinite(fg).all())
        self.assertGreater(float(fg.norm()), 1e-9)

    def test_multi_neighbor_gradient_is_nonzero_and_finite(self):
        g = sg.multi_neighbor_graph(seed=44)
        for arch in ("G1a", "G1"):
            with self.subTest(arch=arch):
                m = ma.make_model_for_candidate(cand(arch), 99, 43)
                it = {"x_dict": g.x_dict, "edge_index_dict": g.edges(self.mode),
                      "y": sg.deterministic_labels(g.n_flows),
                      "sup_idx": torch.arange(g.n_flows, dtype=torch.long), "n_total": g.n_flows}
                probe = ma.gradient_probe(m, arch, it)
                self.assertTrue(probe["all_required_nonzero_finite"])
                self.assertTrue(np.isfinite(probe["loss"]))
                self.assertGreater(probe["loss"], 0.0)

    def test_cross_graph_isolation(self):
        g1 = sg.multi_neighbor_graph(seed=51)
        g2 = sg.second_window_graph(seed=52)
        merged, sizes = sg.merge_graphs(g1, g2)
        tol = p2m.load_architecture_config()["pre_registered_tolerances"]["node_permutation_and_batch_split"]
        for arch in ("G1a", "G1"):
            with self.subTest(arch=arch):
                m = ma.make_model_for_candidate(cand(arch), 99, 45)
                m.eval()
                with torch.no_grad():
                    a1 = m(g1.x_dict, g1.edges(self.mode))
                    a2 = m(g2.x_dict, g2.edges(self.mode))
                    both = m(merged.x_dict, merged.edges(self.mode))
                self.assertEqual(tuple(both.shape), (sum(sizes), 5))
                self.assertTrue(torch.allclose(a1, both[: sizes[0]], atol=tol["atol"], rtol=tol["rtol"]))
                self.assertTrue(torch.allclose(a2, both[sizes[0]:], atol=tol["atol"], rtol=tol["rtol"]))

    def test_empty_graph_forward_finite_empty(self):
        empty = sg.empty_graph()
        for arch in ("G0", "G1a", "G1"):
            with self.subTest(arch=arch):
                m = ma.make_model_for_candidate(cand(arch), 99, 14)
                m.eval()
                with torch.no_grad():
                    out = m(empty.x_dict, empty.edges(self.mode))
                self.assertEqual(tuple(out.shape), (0, 5))
                self.assertTrue(torch.isfinite(out).all())


class TestSingleBatchOverfit(unittest.TestCase):
    def test_overfit_single_synthetic_batch(self):
        # Five disjoint single-flow graphs: each flow has its own host pair, so
        # both the graph-only control (G1a) and the residual model (G1) can fit
        # one batch. Class signal is embedded in the flow features.
        g = sg.single_flow_graph(seed=0)
        for i in range(1, 5):
            gi = sg.single_flow_graph(seed=i)
            g, _ = sg.merge_graphs(g, gi)
        labels = sg.deterministic_labels(g.n_flows)
        x = {k: v.clone() for k, v in g.x_dict.items()}
        for k in ("flow", "host", "service"):
            x[k][:, :5] = 0.0
        x["flow"][torch.arange(g.n_flows), labels] = 5.0
        self.assertEqual(g.n_flows, 5)
        for arch in ("G1a", "G1"):
            with self.subTest(arch=arch):
                torch.manual_seed(42)
                m = ma.make_model_for_candidate(cand(arch), 99, 42)
                opt = torch.optim.Adam(m.parameters(), lr=0.02)
                m.eval()  # deterministic single-batch overfit; dropout disabled
                losses = []
                for _ in range(400):
                    opt.zero_grad()
                    logits = m(x, g.edges("legacy"))
                    loss = F.cross_entropy(logits, labels)
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.detach()))
                with torch.no_grad():
                    pred = m(x, g.edges("legacy")).argmax(dim=1)
                acc = float((pred == labels).float().mean())
                self.assertTrue(np.isfinite(losses).all())
                self.assertLess(losses[-1], 0.05, f"{arch} final loss {losses[-1]}")
                self.assertGreater(losses[0], losses[-1])
                self.assertGreaterEqual(acc, 0.99, f"{arch} acc {acc}")

    def test_g1_flow_branch_is_used_during_training(self):
        """A single G1 optimization step changes flow_encoder and graph encoder weights."""
        g = sg.multi_neighbor_graph(seed=62)
        labels = sg.deterministic_labels(g.n_flows)
        m = ma.make_model_for_candidate(cand("G1"), 99, 42)
        before = {k: v.detach().clone() for k, v in m.named_parameters()}
        opt = torch.optim.Adam(m.parameters(), lr=0.01)
        m.train()
        opt.zero_grad()
        loss = F.cross_entropy(m(g.x_dict, g.edges("legacy")), labels)
        loss.backward()
        opt.step()
        after = dict(m.named_parameters())
        for key in ("flow_encoder.weight", "graph_proj.weight",
                    "conv1.convs.<flow___to___host>.lin_src.weight"):
            self.assertTrue(torch.isfinite(after[key]).all())
            self.assertGreater(float((after[key] - before[key]).abs().max().detach()), 0.0, key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
