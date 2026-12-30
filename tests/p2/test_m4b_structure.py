# -*- coding: utf-8 -*-
"""M4-B section 6.1 structure interface / synthetic checks (no training).

Run from the repository root:

    .venv/bin/python -B tests/p2/test_m4b_structure.py -v
    .venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_m4b_structure.py' -v

Scope
-----
These tests only establish interface behaviour and synthetic-graph semantics for
the controls proposed in docs/117 section 6.1.  They do not train models, do not
read M3/M4-A run directories, and make no performance claim:

* G1_no_graph is the same classification head as G1 with the graph branch
  disabled: no graph-branch gradient, flow path active, 91,109 registered
  parameters of which 3,429 participate in gradients on the check graph.
* G1 and G2a/G2b forward on synthetic graphs; G2 source/destination roles come
  from raw flow endpoints and are not inferred from edge storage order; reverse
  edges are validated and never added by the models; isolated flows zero the
  graph branch and keep the flow path.
* G1 accepts a service-node/edge-removed input view (99-dim flow preserved) but
  no dedicated service-removal control or graph-builder mode exists.  C4 zero
  service attributes is structurally different and is not a substitute.
* Homogeneous GAT and the service-removal control are not implemented in
  scripts/p2/models.py / architecture.yaml; the last test documents this
  interface gap and probes that the factory rejects those names.

CPU / float32 only, tiny synthetic graphs, fixed seeds.  Expected parameter
counts are the actual counts measured in results/p2/arch_20261230_1001 and
results/p2/m4b_20261230_1930/structure/structure_checks.json.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "p2", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import models as p2m  # noqa: E402
import synthetic_graph as sg  # noqa: E402

CONFIG = p2m.load_architecture_config()
ALL_VARIANTS = ["G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"]
MODEL_SEED = 42
GRAPH_SEED = 41
GRAD_EPS = 1.0e-12

EXPECTED_PARAMS = {
    ("public_5class", 99): {
        "G0": 86821,
        "G1a": 87909,
        "G1": 91109,
        "G1_no_graph": 91109,
        "G2a": 91109,
        "G2b": 134309,
    },
    ("vm_4class", 99): {
        "G0": 86788,
        "G1a": 87876,
        "G1": 91076,
        "G1_no_graph": 91076,
        "G2a": 91076,
        "G2b": 134276,
    },
    ("public_5class", 76): {
        "G0": 75045,
        "G1a": 76133,
        "G1": 78597,
        "G1_no_graph": 78597,
        "G2a": 78597,
        "G2b": 115909,
    },
}
EXPECTED_TENSORS = {
    "G0": 42,
    "G1a": 45,
    "G1": 47,
    "G1_no_graph": 47,
    "G2a": 47,
    "G2b": 67,
}

# Gradient-active counts measured on the synthetic multi-neighbour graph
# (seed 41) with public_5class / D=99 and model seed 42.  "Active" means the
# parameter tensor has a finite gradient with L2 norm > GRAD_EPS.
EXPECTED_ACTIVE = {
    "G0": 40357,
    "G1a": 54245,
    "G1": 57445,
    "G1_no_graph": 3429,
    "G2a": 39461,
    "G2b": 56901,
}
FLOW_HEAD_NUMEL = 3200 + 64 + 165  # flow_encoder + LayerNorm + classifier = 3,429


def make_model(variant: str, *, seed: int = MODEL_SEED, dataset: str = "public_5class", flow_dim: int = 99):
    torch.manual_seed(seed)
    return p2m.build_model(CONFIG, sg.make_metadata(variant, dataset=dataset, flow_dim=flow_dim))


def edge_mode(variant: str) -> str:
    return "roles" if variant.startswith("G2") else "legacy"


def forward(model, g, variant: str, debug: bool = False):
    return model(g.x_dict, g.edges(edge_mode(variant)), debug=debug)


def assert_close(test: unittest.TestCase, a, b, msg="", atol=1e-6, rtol=1e-5):
    test.assertEqual(tuple(a.shape), tuple(b.shape), msg)
    test.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all(), msg)
    test.assertTrue(bool(torch.allclose(a, b, atol=atol, rtol=rtol)), msg)


def gradient_state(model) -> dict:
    state = {}
    for name, p in model.named_parameters():
        gn = None if p.grad is None else float(p.grad.norm())
        state[name] = {
            "numel": int(p.numel()),
            "grad_norm": gn,
            "active": gn is not None and np.isfinite(gn) and gn > GRAD_EPS,
        }
    return state


def active_numel(state: dict) -> int:
    return int(sum(v["numel"] for v in state.values() if v["active"]))


def backward_state(variant: str, g=None, labels=None) -> dict:
    g = sg.multi_neighbor_graph(seed=GRAPH_SEED) if g is None else g
    labels = sg.deterministic_labels(g.n_flows) if labels is None else labels
    model = make_model(variant)
    model.train()
    model.zero_grad(set_to_none=True)
    loss = p2m.cross_entropy_loss(forward(model, g, variant), labels)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    return {"model": model, "state": gradient_state(model), "loss": float(loss.detach())}


class TestParameterCountsAndVariantContract(unittest.TestCase):
    def test_actual_parameter_counts_public_vm_and_d76(self):
        """Actual unique trainable counts; public D=99 row is the M4-B reference."""
        for (dataset, flow_dim), expected in EXPECTED_PARAMS.items():
            g = sg.micro_graph(flow_dim=flow_dim)
            for v in ALL_VARIANTS:
                with self.subTest(dataset=dataset, flow_dim=flow_dim, variant=v):
                    m = make_model(v, dataset=dataset, flow_dim=flow_dim)
                    m.eval()
                    with torch.no_grad():
                        _ = forward(m, g, v)  # initialise lazy G0 parameters
                    rep = p2m.unique_parameter_report(m)
                    self.assertEqual(rep["unique_trainable_parameters"], expected[v])
                    self.assertEqual(rep["n_unique_parameter_tensors"], EXPECTED_TENSORS[v])
                    self.assertEqual(rep["sum_named_numel"], expected[v])
                    self.assertEqual(rep["alias_groups"], [])
                    self.assertEqual(rep["parameter_storage_bytes_fp32"], expected[v] * 4)

    def test_variant_contract_matches_architecture_config(self):
        self.assertEqual(p2m.VARIANTS["G1_no_graph"]["graph_branch"], False)
        self.assertEqual(p2m.VARIANTS["G1_no_graph"]["flow_path"], True)
        self.assertEqual(p2m.VARIANTS["G1"]["graph_branch"], True)
        self.assertEqual(p2m.VARIANTS["G2a"]["shared_directions"], True)
        self.assertEqual(p2m.VARIANTS["G2b"]["shared_directions"], False)
        for v in ALL_VARIANTS:
            arch = CONFIG["architectures"][v]
            self.assertEqual(bool(arch["graph_branch"]), p2m.VARIANTS[v]["graph_branch"], v)
            self.assertEqual(bool(arch.get("flow_path", False)), p2m.VARIANTS[v]["flow_path"], v)
        # G1_no_graph has no graph-branch gradient by construction.
        self.assertEqual(CONFIG["architectures"]["G1_no_graph"]["debug_branches"][-1], "graph_branch_enabled")


class TestG1NoGraphControl(unittest.TestCase):
    def test_same_head_no_graph_execution_and_flow_only_output(self):
        g = sg.multi_neighbor_graph(seed=GRAPH_SEED)
        g1 = make_model("G1")
        ctrl = make_model("G1_no_graph")
        g1.eval()
        ctrl.eval()

        # Same parameter names/shapes as G1; identical head; only the branch flag differs.
        shapes_g1 = {n: tuple(p.shape) for n, p in g1.named_parameters()}
        shapes_ctrl = {n: tuple(p.shape) for n, p in ctrl.named_parameters()}
        self.assertEqual(shapes_g1, shapes_ctrl)
        self.assertEqual(
            p2m.unique_parameter_report(g1)["unique_trainable_parameters"],
            p2m.unique_parameter_report(ctrl)["unique_trainable_parameters"],
        )
        self.assertEqual(p2m.unique_parameter_report(ctrl)["unique_trainable_parameters"], 91109)
        self.assertIsInstance(ctrl, p2m.G1Model)
        self.assertFalse(ctrl.graph_branch)
        self.assertTrue(g1.graph_branch)

        # Forward hooks prove the graph encoder is never executed.
        calls = {"n": 0}
        hooks = [
            m.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
            for m in ctrl.modules()
            if m.__class__.__name__ == "GATConv"
        ]
        self.assertEqual(len(hooks), 8)  # 4 relations x 2 layers, constructed but not executed
        try:
            with torch.no_grad():
                out = forward(ctrl, g, "G1_no_graph")
                dbg = forward(ctrl, g, "G1_no_graph", debug=True)
        finally:
            for h in hooks:
                h.remove()
        self.assertEqual(calls["n"], 0)
        self.assertFalse(bool(dbg["graph_branch_enabled"]))
        self.assertEqual(tuple(out.shape), (g.n_flows, 5))
        self.assertTrue(torch.equal(out, dbg["logits"]))
        self.assertTrue(torch.equal(dbg["h_graph"], torch.zeros(g.n_flows, 32)))
        self.assertTrue(torch.equal(dbg["graph_proj"], torch.zeros(g.n_flows, 32)))
        self.assertTrue(torch.equal(dbg["fused"], dbg["h_flow"]))

        # Manual same-head flow path: LayerNorm(ELU(Linear(99,32)(x_flow))) -> Linear(32,5).
        f = torch.nn.functional.elu(ctrl.flow_encoder(g.x_dict["flow"]))
        expected = ctrl.classifier(ctrl.norm(f))
        assert_close(self, out, expected, "G1_no_graph flow-only manual", atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.equal(dbg["h_flow"], f))

        # Same weights as G1: on an all-isolated graph G1 must equal G1_no_graph;
        # on the multi-neighbour graph the graph branch must change the logits.
        ctrl.load_state_dict(g1.state_dict(), strict=True)
        g_iso = sg.isolate_flows(g, list(range(g.n_flows)))
        with torch.no_grad():
            out_g1_iso = forward(g1, g_iso, "G1")
            out_ctrl_full = forward(ctrl, g, "G1_no_graph")
            out_g1_full = forward(g1, g, "G1")
        assert_close(self, out_g1_iso, out_ctrl_full, "G1 all-isolated vs G1_no_graph", atol=1e-6, rtol=1e-5)
        self.assertGreater(float((out_g1_full - out_ctrl_full).abs().max()), 1e-4)

    def test_no_graph_branch_gradients_and_exact_active_parameters(self):
        res = backward_state("G1_no_graph")
        state = res["state"]
        active = {n for n, v in state.items() if v["active"]}
        expected_active = {
            "flow_encoder.weight",
            "flow_encoder.bias",
            "norm.weight",
            "norm.bias",
            "classifier.weight",
            "classifier.bias",
        }
        self.assertEqual(active, expected_active)
        self.assertEqual(active_numel(state), FLOW_HEAD_NUMEL)
        self.assertEqual(active_numel(state), 3429)
        self.assertEqual(
            p2m.unique_parameter_report(res["model"])["unique_trainable_parameters"], 91109
        )
        # Every graph-branch parameter (encoder + projection) is unused: None or zero grad.
        graph_branch = {
            n: v
            for n, v in state.items()
            if n.startswith("conv1.") or n.startswith("conv2.") or n == "graph_proj.weight"
        }
        self.assertEqual(len(graph_branch), 41)  # 40 conv tensors + graph_proj.weight
        for n, v in graph_branch.items():
            self.assertFalse(v["active"], n)
            self.assertTrue(v["grad_norm"] is None or v["grad_norm"] <= GRAD_EPS, (n, v["grad_norm"]))
        # Flow path gradients are finite and non-zero.
        for n in expected_active:
            gn = state[n]["grad_norm"]
            self.assertIsNotNone(gn, n)
            self.assertTrue(np.isfinite(gn) and gn > 1e-9, (n, gn))
        # The head and norm are shared, so the active head count equals G1's head count.
        head_numel = sum(state[n]["numel"] for n in ("norm.weight", "norm.bias", "classifier.weight", "classifier.bias"))
        self.assertEqual(head_numel, 229)


class TestG1Branches(unittest.TestCase):
    def test_flow_and_graph_branches_both_receive_gradients(self):
        res = backward_state("G1")
        state = res["state"]
        self.assertEqual(active_numel(state), EXPECTED_ACTIVE["G1"])
        self.assertEqual(p2m.unique_parameter_report(res["model"])["unique_trainable_parameters"], 91109)
        for n in ("flow_encoder.weight", "flow_encoder.bias", "graph_proj.weight",
                  "conv1.convs.<flow___to___host>.lin_src.weight",
                  "conv1.convs.<flow___to___service>.lin_src.weight",
                  "conv2.convs.<host___rev_to___flow>.lin_src.weight",
                  "conv2.convs.<service___rev_to___flow>.lin_src.weight",
                  "norm.weight", "classifier.weight"):
            self.assertTrue(state[n]["active"], n)
            self.assertGreater(state[n]["grad_norm"], 1e-9, n)
        # Graph-path active parameters excluding flow encoder and head.
        graph_numel = sum(
            v["numel"]
            for n, v in state.items()
            if v["active"] and (n.startswith("conv1.") or n.startswith("conv2.") or n == "graph_proj.weight")
        )
        self.assertEqual(graph_numel, 54016)
        self.assertEqual(FLOW_HEAD_NUMEL + graph_numel, EXPECTED_ACTIVE["G1"])
        self.assertEqual(p2m.unique_parameter_report(res["model"])["unique_trainable_parameters"], 91109)


class TestIsolatedFlows(unittest.TestCase):
    def test_isolated_flow_zeroes_graph_branch_and_preserves_flow_path(self):
        base = sg.multi_neighbor_graph(seed=GRAPH_SEED)
        g = sg.isolate_flows(base, [0])
        for v in ("G1", "G2a", "G2b"):
            with self.subTest(variant=v):
                m = make_model(v)
                m.eval()
                with torch.no_grad():
                    dbg = forward(m, g, v, debug=True)
                self.assertEqual(dbg["incoming_mask"].tolist(), [False] + [True] * (g.n_flows - 1))
                self.assertEqual(float(dbg["graph_proj"][0].norm()), 0.0)
                self.assertTrue(torch.equal(dbg["graph_proj"][0], torch.zeros(32)))
                self.assertTrue(torch.equal(dbg["fused"][0], dbg["h_flow"][0]))
                manual_iso = m.classifier(m.norm(dbg["h_flow"][0]))
                assert_close(self, dbg["logits"][0], manual_iso, f"{v} isolated flow manual")
                self.assertGreater(float(dbg["graph_proj"][1:].norm()), 0.0)
        # All flows isolated: G1/G2 must collapse to the flow-only path with zero graph branch.
        g_all = sg.isolate_flows(base, list(range(base.n_flows)))
        for v in ("G1", "G2a", "G2b", "G1_no_graph"):
            with self.subTest(variant=v, all_isolated=True):
                m = make_model(v)
                m.eval()
                with torch.no_grad():
                    dbg = forward(m, g_all, v, debug=True)
                self.assertFalse(bool(dbg["incoming_mask"].any()))
                self.assertTrue(torch.equal(dbg["graph_proj"], torch.zeros(g_all.n_flows, 32)))
                f = torch.nn.functional.elu(m.flow_encoder(g_all.x_dict["flow"]))
                expected = m.classifier(m.norm(f))
                assert_close(self, dbg["logits"], expected, f"{v} all-isolated flow only")


class TestG2RolesAndReverseEdges(unittest.TestCase):
    def test_role_relations_come_from_raw_endpoints_not_edge_order(self):
        from scripts.p2 import graph as p2graph

        # Host indices are intentionally non-monotonic and include A->A at flow 3.
        flows = [
            {"src": "B", "dst": "A", "port": 80, "proto": 6},
            {"src": "A", "dst": "C", "port": 22, "proto": 6},
            {"src": "C", "dst": "C", "port": 443, "proto": 6},
            {"src": "A", "dst": "A", "port": 53, "proto": 17},
        ]
        flow_x = np.random.RandomState(7).randn(4, 99).astype("float32")
        w = p2graph.build_window_graph(flows, flow_x=flow_x)
        self.assertEqual([str(h) for h in w.hosts], ["A", "B", "C"])
        self.assertEqual(w.src_idx.tolist(), [1, 0, 2, 0])
        self.assertEqual(w.dst_idx.tolist(), [0, 2, 2, 0])

        # graph.py builds role edges directly from src_idx/dst_idx/svc_idx; this is
        # the endpoint-role interface, independent of legacy edge storage order.
        self.assertEqual(w.role_edge_index("to_src_host").tolist(), [[0, 1, 2, 3], w.src_idx.tolist()])
        self.assertEqual(w.role_edge_index("to_dst_host").tolist(), [[0, 1, 2, 3], w.dst_idx.tolist()])
        self.assertEqual(w.role_edge_index("to_service").tolist(), [[0, 1, 2, 3], w.svc_idx.tolist()])
        # A->A (flow 3) keeps both source and destination roles.
        self.assertEqual(int(w.role_edge_index("to_src_host")[1, 3]), 0)
        self.assertEqual(int(w.role_edge_index("to_dst_host")[1, 3]), 0)
        # Legacy shared host relation is exactly src edges followed by dst edges.
        legacy_host = w.legacy_host_edge_index()
        self.assertEqual(legacy_host.tolist(), [[0, 1, 2, 3, 0, 1, 2, 3], [1, 0, 2, 0, 0, 2, 2, 0]])
        # Reverse relations are exactly one transposed copy each (never added twice).
        for rel in ("to_src_host", "to_dst_host", "to_service"):
            fwd = w.role_edge_index(rel)
            rev = w.role_edge_index(rel)[::-1].copy()
            self.assertEqual(rev.tolist(), fwd[::-1].tolist())
        self.assertEqual(
            p2graph.role_edge_counts(w),
            {
                "flow|to_src_host|host": 4,
                "host|rev_to_src_host|flow": 4,
                "flow|to_dst_host|host": 4,
                "host|rev_to_dst_host|flow": 4,
                "flow|to_service|service": 4,
                "service|rev_to_service|flow": 4,
            },
        )

        x, e, _ = p2graph.to_torch_dict(w, mode="roles")
        # Role edge order is irrelevant: independently shuffling each relation's
        # columns must not change G2 outputs.
        perm = torch.randperm(4, generator=torch.Generator().manual_seed(3))
        e_shuffled = {k: (v[:, perm] if v.shape[1] == 4 else v.clone()) for k, v in e.items()}
        for v in ("G2a", "G2b"):
            m = make_model(v)
            m.eval()
            with torch.no_grad():
                out_role = m(x, e)
                out_shuf = m(x, e_shuffled)
            self.assertEqual(tuple(out_role.shape), (4, 5))
            self.assertTrue(torch.isfinite(out_role).all())
            assert_close(self, out_role, out_shuf, f"{v} role edge-order invariance", atol=1e-5, rtol=1e-5)

        # Shuffling legacy edges and supplying both modes must not alter G2 roles or
        # outputs: the legacy relation is only a multiset cross-check, not the role source.
        legacy = {k: torch.from_numpy(v.copy()) for k, v in w.edge_index_dict("legacy").items()}
        perm_l = torch.randperm(legacy[("flow", "to", "host")].shape[1], generator=torch.Generator().manual_seed(5))
        legacy[("flow", "to", "host")] = legacy[("flow", "to", "host")][:, perm_l]
        legacy[("host", "rev_to", "flow")] = legacy[("host", "rev_to", "flow")][:, perm_l]
        perm_s = torch.randperm(4, generator=torch.Generator().manual_seed(6))
        legacy[("flow", "to", "service")] = legacy[("flow", "to", "service")][:, perm_s]
        legacy[("service", "rev_to", "flow")] = legacy[("service", "rev_to", "flow")][:, perm_s]
        combined = {**legacy, **e}
        for v in ("G2a", "G2b"):
            m = make_model(v)
            m.eval()
            with torch.no_grad():
                out_role = m(x, e)
                out_comb = m(x, combined)
            assert_close(self, out_role, out_comb, f"{v} legacy shuffle + combined", atol=1e-6, rtol=1e-5)

    def test_reverse_relations_are_validated_not_added(self):
        base = sg.multi_neighbor_graph(seed=GRAPH_SEED)
        for v in ("G1", "G2a", "G2b"):
            with self.subTest(variant=v):
                m = make_model(v)
                m.eval()
                mode = edge_mode(v)
                edges = {k: t.clone() for k, t in base.edges(mode).items()}
                before = {k: t.clone() for k, t in edges.items()}
                with torch.no_grad():
                    out = m(base.x_dict, edges)
                self.assertEqual(tuple(out.shape), (base.n_flows, 5))
                # Model must not add, drop or modify any edge tensor.
                for k in edges:
                    self.assertTrue(torch.equal(edges[k], before[k]), k)
                pairs = p2m.G01_REVERSE_PAIRS if mode == "legacy" else p2m.G2_REVERSE_PAIRS
                for fwd, rev in pairs.items():
                    # reverse multiset equals transposed forward.
                    f = base.edges(mode)[fwd]
                    r = base.edges(mode)[rev]
                    f_codes = sorted((int(f[0, i]), int(f[1, i])) for i in range(f.shape[1]))
                    r_codes = sorted((int(r[1, i]), int(r[0, i])) for i in range(r.shape[1]))
                    self.assertEqual(f_codes, r_codes, (fwd, rev))
                # Missing reverse relation is rejected, not silently added.
                fwd, rev = next(iter(pairs.items()))
                broken = {k: t.clone() for k, t in edges.items()}
                del broken[rev]
                with self.assertRaises(ValueError):
                    m(base.x_dict, broken)
                # Duplicated reverse relation is rejected.
                broken2 = {k: t.clone() for k, t in edges.items()}
                broken2[rev] = torch.cat([broken2[rev], broken2[rev]], dim=1)
                with self.assertRaises(ValueError):
                    m(base.x_dict, broken2)
        from scripts.p2 import graph as p2graph

        self.assertEqual(set(p2graph.LEGACY_RELATIONS), set(p2m.G01_EDGE_TYPES))
        self.assertEqual(set(p2graph.ROLE_RELATIONS), set(p2m.G2_EDGE_TYPES))


class TestG2CapacityAndGradientObservation(unittest.TestCase):
    def test_g2a_g2b_same_structure_and_registered_vs_active_parameters(self):
        g = sg.multi_neighbor_graph(seed=GRAPH_SEED)
        labels = sg.deterministic_labels(g.n_flows)
        results = {}
        for v in ("G1", "G2a", "G2b"):
            res = backward_state(v, g=g, labels=labels)
            results[v] = res
            self.assertEqual(tuple(forward(res["model"], g, v).shape), (g.n_flows, 5))
            rep = p2m.unique_parameter_report(res["model"])
            self.assertEqual(rep["unique_trainable_parameters"], EXPECTED_PARAMS[("public_5class", 99)][v])
            self.assertEqual(active_numel(res["state"]), EXPECTED_ACTIVE[v], v)

        s_g2a = results["G2a"]["state"]
        s_g2b = results["G2b"]["state"]
        # G2a still has the G1-sized registered capacity (shared src/dst directions).
        self.assertEqual(
            p2m.unique_parameter_report(results["G2a"]["model"])["unique_trainable_parameters"],
            p2m.unique_parameter_report(results["G1"]["model"])["unique_trainable_parameters"],
        )
        # G2b unshares src/dst: +43,200 registered params, but only +17,440 active on
        # this synthetic graph because the single-incoming softmax degeneracy kills others.
        self.assertEqual(
            p2m.unique_parameter_report(results["G2b"]["model"])["unique_trainable_parameters"]
            - p2m.unique_parameter_report(results["G2a"]["model"])["unique_trainable_parameters"],
            43200,
        )
        self.assertEqual(EXPECTED_ACTIVE["G2b"] - EXPECTED_ACTIVE["G2a"], 17440)

        # Structural observation for G2: each flow has one incoming edge per role
        # relation, so per-relation softmax is constant 1.  Layer-1 reverse relations
        # only feed layer-2 attention targets and layer-2 host/service outputs are
        # unused -> zero/None gradients.  This is a property of the G2 split, not a
        # statement about trained performance.
        dead_g2a = [
            "conv1.host_reverse.att_src",
            "conv1.host_reverse.att_dst",
            "conv1.host_reverse.bias",
            "conv1.host_reverse.lin_src.weight",
            "conv1.host_reverse.lin_dst.weight",
            "conv1.service_reverse.att_src",
            "conv1.service_reverse.att_dst",
            "conv1.service_reverse.bias",
            "conv1.service_reverse.lin_src.weight",
            "conv1.service_reverse.lin_dst.weight",
            "conv2.host_forward.att_src",
            "conv2.host_forward.att_dst",
            "conv2.host_forward.bias",
            "conv2.host_forward.lin_src.weight",
            "conv2.host_forward.lin_dst.weight",
            "conv2.host_reverse.att_src",
            "conv2.host_reverse.att_dst",
            "conv2.host_reverse.lin_dst.weight",
            "conv2.service_forward.att_src",
            "conv2.service_forward.att_dst",
            "conv2.service_forward.bias",
            "conv2.service_forward.lin_src.weight",
            "conv2.service_forward.lin_dst.weight",
            "conv2.service_reverse.att_src",
            "conv2.service_reverse.att_dst",
            "conv2.service_reverse.lin_dst.weight",
        ]
        for n in dead_g2a:
            self.assertFalse(s_g2a[n]["active"], n)
            self.assertTrue(s_g2a[n]["grad_norm"] is None or s_g2a[n]["grad_norm"] <= GRAD_EPS, (n, s_g2a[n]["grad_norm"]))
        for n in (
            "conv1.host_forward.lin_src.weight",
            "conv1.host_forward.lin_dst.weight",
            "conv1.service_forward.lin_src.weight",
            "conv2.host_reverse.lin_src.weight",
            "conv2.service_reverse.lin_src.weight",
            "graph_proj.weight",
            "flow_encoder.weight",
        ):
            self.assertTrue(s_g2a[n]["active"], n)
            self.assertGreater(s_g2a[n]["grad_norm"], 1e-9, n)
        # G2b has the same dead structure for its unshared modules.
        for n, v in s_g2b.items():
            if n.startswith(("conv1.host_reverse_", "conv1.service_reverse.",
                             "conv2.host_forward_", "conv2.service_forward.")):
                self.assertFalse(v["active"], n)
        for n in (
            "conv1.host_forward_src.lin_src.weight",
            "conv1.host_forward_dst.lin_src.weight",
            "conv1.service_forward.lin_src.weight",
            "conv2.host_reverse_src.lin_src.weight",
            "conv2.host_reverse_dst.lin_src.weight",
            "conv2.service_reverse.lin_src.weight",
            "graph_proj.weight",
            "flow_encoder.weight",
        ):
            self.assertTrue(s_g2b[n]["active"], n)
        # G1 vs G2a: same registered capacity, but relation splitting changes which
        # parameters receive gradients (57,445 -> 39,461 active), so this control is
        # not a pure capacity-matched attention comparison.
        self.assertEqual(EXPECTED_ACTIVE["G1"], 57445)
        self.assertEqual(EXPECTED_ACTIVE["G2a"], 39461)
        self.assertEqual(EXPECTED_ACTIVE["G1"] - EXPECTED_ACTIVE["G2a"], 17984)


class TestServiceRemovalAndUnimplementedControls(unittest.TestCase):
    def test_g1_service_removed_input_interface_and_c4_zero_attrs_not_substitute(self):
        base = sg.multi_neighbor_graph(seed=GRAPH_SEED)
        g_removed = sg.drop_service_edges(base, drop_nodes=True)
        g_zero = base.clone()
        g_zero.x_dict["service"] = torch.zeros_like(g_zero.x_dict["service"])

        # Service removal must keep the 99-dim flow input exactly as in C4.
        self.assertEqual(tuple(g_removed.x_dict["flow"].shape), (base.n_flows, 99))
        self.assertTrue(torch.equal(g_removed.x_dict["flow"], base.x_dict["flow"]))
        self.assertEqual(g_removed.n_services, 0)
        self.assertEqual(g_removed.edges("legacy")[("flow", "to", "service")].shape[1], 0)
        self.assertEqual(g_removed.edges("legacy")[("service", "rev_to", "flow")].shape[1], 0)
        # C4 zero-attrs keeps service nodes and edges (only attributes are zeroed).
        self.assertEqual(g_zero.n_services, base.n_services)
        self.assertEqual(g_zero.edges("legacy")[("flow", "to", "service")].shape[1], base.n_flows)

        m = make_model("G1")
        m.eval()
        with torch.no_grad():
            out_base = forward(m, base, "G1")
            out_zero = forward(m, g_zero, "G1")
            out_removed = forward(m, g_removed, "G1")
        for name, out in (("base", out_base), ("service_zero_attrs", out_zero), ("service_removed", out_removed)):
            self.assertEqual(tuple(out.shape), (base.n_flows, 5), name)
            self.assertTrue(torch.isfinite(out).all(), name)
        # C4 zero-attrs is not equivalent to removing service nodes/edges: the
        # service topology still sends messages when only attributes are zeroed.
        diff_zero_removed = float((out_zero - out_removed).abs().max())
        self.assertGreater(diff_zero_removed, 1e-4)
        self.assertGreater(float((out_base - out_zero).abs().max()), 1e-4)
        # Document that a service-less graph is only a model-input capability here;
        # no dedicated variant / graph-builder mode is registered (next test).

    def test_homogeneous_and_service_removal_controls_are_not_implemented(self):
        # Interface gap, recorded explicitly rather than fabricated.
        arch_keys = set(CONFIG["architectures"])
        self.assertEqual(arch_keys, {"G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b", "G3", "G4"})
        variant_keys = set(p2m.VARIANTS)
        self.assertEqual(variant_keys, {"G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"})
        for key in arch_keys | variant_keys:
            self.assertNotIn("homog", key.lower())
            self.assertNotIn("no_service", key.lower())
            self.assertNotIn("remove_service", key.lower())
        for name in ("homogeneous", "G1_homogeneous", "G1_no_service", "G1_no_service_nodes", "no_service"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as ctx:
                    p2m.build_model(
                        CONFIG,
                        {"architecture": name, "dataset": "public_5class", "flow_dim": 99},
                    )
                self.assertIn("unknown architecture", str(ctx.exception))
        # G3/G4 remain gated/deferred, not active M4-B controls.
        self.assertEqual(CONFIG["architectures"]["G3"]["status"], "gated_not_run")
        self.assertEqual(CONFIG["architectures"]["G4"]["status"], "deferred_formal_experiment")


if __name__ == "__main__":
    unittest.main(verbosity=2)
