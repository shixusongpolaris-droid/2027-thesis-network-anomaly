# -*- coding: utf-8 -*-
"""Unittest-style executable tests for P2 first-round models (G0/G1/G2).

Run from the repository root (exit code nonzero on failure):

    .venv/bin/python -B tests/p2/test_models.py -v
    .venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_models.py' -v

pytest is not installed in the project venv; this file uses only unittest.
The tests are CPU/float32, use tiny synthetic graphs, and do not train models
or touch P0/P1 data/results/services.  Pre-registered tolerances are read from
configs/p2/architecture.yaml (mirrored in configs/p2/protocol.yaml):
G0-vs-old atol=1e-6/rtol=1e-5; permutation/batch-split atol=1e-5/rtol=1e-5.
"""
from __future__ import annotations

import copy
import hashlib
import json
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
TOL_G0 = CONFIG["pre_registered_tolerances"]["g0_vs_old"]
TOL_INV = CONFIG["pre_registered_tolerances"]["node_permutation_and_batch_split"]
ALL_VARIANTS = ["G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"]
RESIDUAL_VARIANTS = ["G1", "G2a", "G2b"]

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
EXPECTED_TENSORS = {"G0": 42, "G1a": 45, "G1": 47, "G1_no_graph": 47, "G2a": 47, "G2b": 67}


def mode_of(variant: str) -> str:
    return "roles" if variant.startswith("G2") else "legacy"


def make_model(
    variant: str,
    *,
    seed: int = 0,
    dataset: str = "public_5class",
    flow_dim: int = 99,
    config=None,
    **meta_extra,
):
    torch.manual_seed(seed)
    meta = sg.make_metadata(variant, dataset=dataset, flow_dim=flow_dim, **meta_extra)
    return p2m.build_model(CONFIG if config is None else config, meta)


def forward(model, g, variant, debug=False):
    return model(g.x_dict, g.edges(mode_of(variant)), debug=debug)


def clone_edges(edges):
    return {k: v.clone() for k, v in edges.items()}


def assert_logits_close(test, a, b, tol, msg=""):
    test.assertEqual(tuple(a.shape), tuple(b.shape), msg)
    test.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all(), msg)
    ok = bool(torch.allclose(a.detach(), b.detach(), atol=tol["atol"], rtol=tol["rtol"]))
    max_abs = float((a.detach() - b.detach()).abs().max()) if a.numel() else 0.0
    test.assertTrue(ok, f"{msg} max_abs={max_abs:.3e} atol={tol['atol']} rtol={tol['rtol']}")
    return max_abs


def _old_lib():
    import _activity_repair_lib as lib  # old reference implementation (read-only)

    return lib


# ---------------------------------------------------------------------------
# Class order, config and gates
# ---------------------------------------------------------------------------
class TestConfigAndClassOrder(unittest.TestCase):
    def test_public_class_order_read_from_label_mapping_and_asserted(self):
        derived = p2m.public_class_order_from_mapping()
        self.assertEqual(
            derived, ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
        )
        self.assertEqual(derived, CONFIG["class_order"]["public_5class"]["class_names"])
        self.assertEqual(derived, CONFIG["datasets"]["public_5class"]["class_names"])
        self.assertEqual(derived, p2m.PUBLIC_CLASS_NAMES)
        # old reference classes and frozen fit scope must agree
        old = _old_lib()
        self.assertEqual(derived, list(old.CLASSES))
        fit = json.loads((ROOT / "results/activity_clock/activity/fit_scope.json").read_text())
        self.assertEqual(derived, fit["classes"])
        # source hash recorded in config matches the original label mapping
        mapping = ROOT / "datasets/CICIDS2017_clean/label_mapping.csv"
        digest = hashlib.sha256(mapping.read_bytes()).hexdigest()
        self.assertEqual(
            digest, CONFIG["class_order"]["public_5class"]["source_sha256"]
        )

        class DummyBadCfg(dict):
            pass

        # config class order drift is rejected (derived order is asserted on every build)
        bad = copy.deepcopy(CONFIG)
        bad["datasets"]["public_5class"]["class_names"] = [
            "Scan",
            "Normal",
            "DoS/DDoS",
            "BruteForce",
            "WebAttack",
        ]
        bad["architectures"]["G1"] = copy.deepcopy(bad["architectures"]["G1"])
        with self.assertRaises(ValueError):
            p2m.build_model(bad, {"architecture": "G1", "flow_dim": 99})

    def test_vm_class_order_configured_separately(self):
        vm_cfg = CONFIG["datasets"]["vm_4class"]
        self.assertEqual(vm_cfg["num_classes"], 4)
        self.assertEqual(
            vm_cfg["class_names"], ["Normal", "Scan", "DoS/DDoS", "BruteForce"]
        )
        vm_src = (ROOT / "lab/vm_multiclass_gnn.py").read_text(encoding="utf-8")
        self.assertIn(
            'CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce"]', vm_src
        )
        self.assertIn("N_CLASSES = 4", vm_src)
        g = sg.micro_graph()
        m_vm = make_model("G1", dataset="vm_4class")
        m_pub = make_model("G1", dataset="public_5class")
        self.assertEqual(tuple(m_vm.classifier.weight.shape), (4, 32))
        self.assertEqual(tuple(m_pub.classifier.weight.shape), (5, 32))
        self.assertEqual(tuple(forward(m_vm, g, "G1").shape), (3, 4))
        self.assertEqual(tuple(forward(m_pub, g, "G1").shape), (3, 5))
        # public model must not silently accept a 4-class metadata override
        with self.assertRaises(ValueError):
            make_model("G1", num_classes=4)
        with self.assertRaises(ValueError):
            make_model("G1", dataset="vm_4class", num_classes=5)
        with self.assertRaises(ValueError):
            make_model("G1", dataset="vm_4class", class_names=["Normal", "Scan"])
        with self.assertRaises(ValueError):
            make_model("G1", dataset="public_5class", class_names=list(p2m.VM_CLASS_NAMES))

    def test_build_model_variants_path_flat_and_debug(self):
        g = sg.micro_graph()
        # full config by path and variant via metadata
        m_path = p2m.build_model(
            str(p2m.ARCHITECTURE_CONFIG),
            {"architecture": "G1", "dataset": "public_5class", "flow_dim": 99},
        )
        self.assertEqual(tuple(forward(m_path, g, "G1").shape), (3, 5))
        # full config variant via top-level key
        cfg_top = {**CONFIG, "architecture": "G1"}
        m_top = p2m.build_model(cfg_top, {"flow_dim": 99})
        self.assertEqual(tuple(forward(m_top, g, "G1").shape), (3, 5))
        # flat config with debug: true returns debug dict by default
        m_dbg = p2m.build_model(
            {"architecture": "G2a", "debug": True}, {"flow_dim": 99}
        )
        # call without debug= so the config default (debug: true) applies
        out = m_dbg(g.x_dict, g.edges("roles"))
        self.assertIsInstance(out, dict)
        self.assertIn("logits", out)
        self.assertEqual(tuple(out["logits"].shape), (3, 5))
        # per-call debug overrides config default (False -> tensor)
        m_plain = make_model("G1")
        self.assertIsInstance(forward(m_plain, g, "G1"), torch.Tensor)
        self.assertIsInstance(forward(m_plain, g, "G1", debug=True), dict)
        # per-call debug=False on a debug-configured model returns tensor
        self.assertIsInstance(m_dbg(g.x_dict, g.edges("roles"), debug=False), torch.Tensor)

    def test_g3_g4_gated_not_active_and_tolerances(self):
        self.assertEqual(CONFIG["architectures"]["G3"]["status"], "gated_not_run")
        self.assertEqual(
            CONFIG["architectures"]["G4"]["status"], "deferred_formal_experiment"
        )
        self.assertNotIn("G3", p2m.VARIANTS)
        self.assertNotIn("G4", p2m.VARIANTS)
        for v in ("G3", "G4"):
            with self.assertRaises(ValueError):
                p2m.build_model(CONFIG, {"architecture": v, "flow_dim": 99})
        self.assertEqual(
            sorted(k for k in CONFIG["architectures"] if k in p2m.VARIANTS),
            ["G0", "G1", "G1_no_graph", "G1a", "G2a", "G2b"],
        )
        # pre-registered tolerances (must match protocol.yaml before any comparison)
        self.assertEqual(TOL_G0["dtype"], "float32")
        self.assertEqual(TOL_G0["atol"], 1.0e-6)
        self.assertEqual(TOL_G0["rtol"], 1.0e-5)
        self.assertEqual(TOL_INV["dtype"], "float32")
        self.assertEqual(TOL_INV["atol"], 1.0e-5)
        self.assertEqual(TOL_INV["rtol"], 1.0e-5)
        proto = (ROOT / "configs/p2/protocol.yaml").read_text(encoding="utf-8")
        self.assertIn("g0_vs_old: {dtype: float32, atol: 1.0e-6, rtol: 1.0e-5", proto)
        self.assertIn(
            "node_permutation_and_batch_split: {dtype: float32, atol: 1.0e-5, rtol: 1.0e-5", proto
        )

    def test_metadata_edge_types_assertion(self):
        with self.assertRaises(ValueError):
            make_model("G1", edge_types=list(p2m.G2_EDGE_TYPES))
        with self.assertRaises(ValueError):
            make_model("G2a", edge_types=list(p2m.G01_EDGE_TYPES))
        m = make_model("G2a", edge_types=[list(e) for e in p2m.G2_EDGE_TYPES])
        g = sg.micro_graph()
        self.assertEqual(tuple(forward(m, g, "G2a").shape), (3, 5))


# ---------------------------------------------------------------------------
# Micro graph, forward shapes, branch wiring
# ---------------------------------------------------------------------------
class TestMicroGraphAndForward(unittest.TestCase):
    def test_micro_graph_counts_roles_and_A_to_A(self):
        g = sg.micro_graph()
        self.assertEqual((g.n_flows, g.n_hosts, g.n_services), (3, 2, 2))
        self.assertEqual(g.hosts, ["A", "B"])
        self.assertEqual(g.services, ["22|6", "80|6"])
        self.assertEqual(g.src_idx.tolist(), [0, 1, 0])
        self.assertEqual(g.dst_idx.tolist(), [1, 0, 0])
        self.assertEqual(g.svc_idx.tolist(), [1, 1, 0])
        counts = sg.edge_counts(g)
        self.assertEqual(
            counts["legacy"],
            {
                "flow|to|host": 6,
                "flow|to|service": 3,
                "host|rev_to|flow": 6,
                "service|rev_to|flow": 3,
            },
        )
        self.assertEqual(
            counts["roles"],
            {
                "flow|to_src_host|host": 3,
                "host|rev_to_src_host|flow": 3,
                "flow|to_dst_host|host": 3,
                "host|rev_to_dst_host|flow": 3,
                "flow|to_service|service": 3,
                "service|rev_to_service|flow": 3,
            },
        )
        # all edge indices int64 [2, E]
        for mode in ("legacy", "roles"):
            for k, e in g.edges(mode).items():
                self.assertEqual(e.dtype, torch.int64, k)
                self.assertEqual(e.dim(), 2, k)
                self.assertEqual(e.shape[0], 2, k)
        # roles are built from raw endpoints, not from cached edge order
        src_e = g.edge_roles[("flow", "to_src_host", "host")]
        dst_e = g.edge_roles[("flow", "to_dst_host", "host")]
        self.assertEqual(src_e[0].tolist(), [0, 1, 2])
        self.assertEqual(src_e[1].tolist(), [0, 1, 0])  # A->B src A; B->A src B; A->A src A
        self.assertEqual(dst_e[0].tolist(), [0, 1, 2])
        self.assertEqual(dst_e[1].tolist(), [1, 0, 0])  # A->B dst B; B->A dst A; A->A dst A
        # A->A (flow 2) keeps BOTH roles, both targeting host A (index 0)
        a_to_a_src = src_e[:, src_e[0] == 2]
        a_to_a_dst = dst_e[:, dst_e[0] == 2]
        self.assertEqual(a_to_a_src.tolist(), [[2], [0]])
        self.assertEqual(a_to_a_dst.tolist(), [[2], [0]])
        # legacy shared host relation = [source edges ; destination edges]
        legacy_host = g.edge_legacy[("flow", "to", "host")]
        self.assertTrue(torch.equal(legacy_host, torch.cat([src_e, dst_e], dim=1)))
        self.assertEqual(
            legacy_host[:, legacy_host[0] == 2].tolist(), [[2, 2], [0, 0]]
        )
        # forward/reverse symmetry for every relation
        for mode, pairs in (
            ("legacy", p2m.G01_REVERSE_PAIRS),
            ("roles", p2m.G2_REVERSE_PAIRS),
        ):
            for fwd, rev in pairs.items():
                ef, er = g.edges(mode)[fwd], g.edges(mode)[rev]
                self.assertTrue(torch.equal(ef.flip(0), er), (mode, fwd, rev))
                self.assertEqual(ef.shape[1], er.shape[1], (mode, fwd, rev))

    def test_forward_all_variants_shapes_and_debug_branches(self):
        g = sg.micro_graph()
        for v in ALL_VARIANTS:
            with self.subTest(variant=v):
                m = make_model(v, seed=1)
                m.eval()
                with torch.no_grad():
                    out = forward(m, g, v)
                    dbg = forward(m, g, v, debug=True)
                self.assertIsInstance(out, torch.Tensor)
                self.assertEqual(tuple(out.shape), (3, 5))
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.equal(out, dbg["logits"]))
                if v == "G0":
                    self.assertEqual(
                        set(dbg.keys()), {"logits", "h_graph"}
                    )
                    self.assertEqual(tuple(dbg["h_graph"].shape), (3, 32))
                elif v == "G1a":
                    self.assertEqual(
                        set(dbg.keys()),
                        {"logits", "h_graph", "graph_proj", "normalized"},
                    )
                    for k in ("h_graph", "graph_proj", "normalized"):
                        self.assertEqual(tuple(dbg[k].shape), (3, 32))
                    self.assertFalse(hasattr(m, "flow_encoder"))
                    self.assertFalse(hasattr(m, "graph_branch_enabled"))
                else:
                    self.assertEqual(
                        set(dbg.keys()),
                        {
                            "logits",
                            "h_graph",
                            "h_flow",
                            "incoming_mask",
                            "graph_proj",
                            "fused",
                            "normalized",
                            "graph_branch_enabled",
                        }
                        | ({"relation_outputs"} if v.startswith("G2") else set()),
                    )
                    for k in ("h_graph", "h_flow", "graph_proj", "fused", "normalized"):
                        self.assertEqual(tuple(dbg[k].shape), (3, 32), (v, k))
                    self.assertEqual(tuple(dbg["incoming_mask"].shape), (3,))
                    self.assertEqual(dbg["incoming_mask"].dtype, torch.bool)
                    self.assertTrue(bool(dbg["incoming_mask"].all()))
                    self.assertTrue(torch.equal(dbg["fused"], dbg["h_flow"] + dbg["graph_proj"]))
                if v.startswith("G2"):
                    rel = dbg["relation_outputs"]
                    self.assertEqual(set(rel.keys()), {"layer1", "layer2"})
                    self.assertEqual(set(rel["layer1"].keys()), set(p2m.G2_EDGE_TYPES))
                    self.assertEqual(set(rel["layer2"].keys()), set(p2m.G2_EDGE_TYPES))
                    target_shapes = {"flow": 3, "host": 2, "service": 2}
                    for k, e in g.edge_roles.items():
                        self.assertEqual(
                            tuple(rel["layer1"][k].shape),
                            (target_shapes[k[2]], 128),
                            k,
                        )
                        self.assertEqual(
                            tuple(rel["layer2"][k].shape), (target_shapes[k[2]], 32), k
                        )

    def test_g1a_is_hgraph_projection_layer_norm_control(self):
        g = sg.multi_neighbor_graph(seed=2)
        m = make_model("G1a", seed=3)
        m.eval()
        with torch.no_grad():
            dbg = forward(m, g, "G1a", debug=True)
        h_graph = dbg["h_graph"]
        self.assertEqual(tuple(m.graph_proj.weight.shape), (32, 32))
        self.assertIsNone(m.graph_proj.bias)
        self.assertEqual(tuple(m.norm.normalized_shape), (32,))
        self.assertEqual(m.norm.eps, 1.0e-5)
        manual = m.classifier(m.norm(m.graph_proj(h_graph)))
        assert_logits_close(self, dbg["logits"], manual, {"atol": 1e-6, "rtol": 1e-5}, "G1a manual")
        # G1a's graph encoder is G0's graph encoder: loading old G0 conv weights
        # gives identical h_graph to G0 (same input, same edge order).
        old_sd = torch.load(
            ROOT / "results/activity_clock/activity/temporal_42.pt",
            map_location="cpu",
            weights_only=True,
        )
        g0 = make_model("G0", seed=0)
        g0.load_state_dict(old_sd, strict=True)
        sub = {k: v for k, v in old_sd.items() if k.startswith("conv1.") or k.startswith("conv2.")}
        missing, unexpected = m.load_state_dict(sub, strict=False)
        self.assertEqual(unexpected, [])
        self.assertEqual(
            set(missing),
            {"graph_proj.weight", "norm.weight", "norm.bias", "classifier.weight", "classifier.bias"},
        )
        g0.eval()
        m.eval()
        with torch.no_grad():
            d0 = forward(g0, g, "G0", debug=True)
            da = forward(m, g, "G1a", debug=True)
        self.assertLessEqual(float((d0["h_graph"] - da["h_graph"]).abs().max()), 1.0e-6)
        self.assertEqual(tuple(da["h_graph"].shape), (7, 32))

    def test_g1_residual_manual_and_no_graph_control(self):
        g = sg.multi_neighbor_graph(seed=4)
        m = make_model("G1", seed=5)
        m.eval()
        with torch.no_grad():
            dbg = forward(m, g, "G1", debug=True)
        f = torch.nn.functional.elu(m.flow_encoder(g.x_dict["flow"]))
        g_raw = m.graph_proj(dbg["h_graph"])
        expected_g = g_raw * dbg["incoming_mask"].unsqueeze(-1).float()
        expected = m.classifier(m.norm(f + expected_g))
        assert_logits_close(self, dbg["logits"], expected, {"atol": 1e-6, "rtol": 1e-5}, "G1 manual")
        self.assertTrue(torch.equal(dbg["h_flow"], f))
        self.assertTrue(torch.equal(dbg["graph_proj"], expected_g))
        self.assertTrue(bool(dbg["graph_branch_enabled"]))
        self.assertEqual(tuple(m.flow_encoder.weight.shape), (32, 99))
        self.assertIsNotNone(m.flow_encoder.bias)

        # Same-head control: graph branch disabled, g=0 for every flow, flow path preserved.
        ctrl = make_model("G1_no_graph", seed=5)
        ctrl.eval()
        with torch.no_grad():
            cdbg = forward(ctrl, g, "G1_no_graph", debug=True)
        self.assertFalse(bool(cdbg["graph_branch_enabled"]))
        self.assertTrue(torch.equal(cdbg["graph_proj"], torch.zeros_like(cdbg["graph_proj"])))
        self.assertTrue(torch.equal(cdbg["h_graph"], torch.zeros_like(cdbg["h_graph"])))
        f_ctrl = torch.nn.functional.elu(ctrl.flow_encoder(g.x_dict["flow"]))
        expected_ctrl = ctrl.classifier(ctrl.norm(f_ctrl))
        assert_logits_close(
            self, cdbg["logits"], expected_ctrl, {"atol": 1e-6, "rtol": 1e-5}, "G1_no_graph manual"
        )
        # G1 on a graph where every flow has no incoming edge must equal G1_no_graph
        # (same weights, graph branch zeroed for all flows).
        g_all_iso = sg.isolate_flows(g, list(range(g.n_flows)))
        m.eval()
        with torch.no_grad():
            iso_dbg = forward(m, g_all_iso, "G1", debug=True)
        self.assertFalse(bool(iso_dbg["incoming_mask"].any()))
        self.assertTrue(torch.equal(iso_dbg["graph_proj"], torch.zeros_like(iso_dbg["graph_proj"])))
        ctrl.eval()
        with torch.no_grad():
            ctrl_out = forward(ctrl, g, "G1_no_graph")
        assert_logits_close(
            self, iso_dbg["logits"], ctrl_out, {"atol": 1e-6, "rtol": 1e-5}, "G1 all-isolated vs no-graph"
        )
        # Same-head means identical architecture/head shapes; only graph branch flag differs.
        self.assertEqual(
            {n: tuple(p.shape) for n, p in m.named_parameters()},
            {n: tuple(p.shape) for n, p in ctrl.named_parameters()},
        )

    def test_isolated_flow_zeroes_graph_branch_preserves_flow_path(self):
        base = sg.multi_neighbor_graph(seed=6)
        g = sg.isolate_flows(base, [0])
        self.assertEqual(g.n_flows, base.n_flows)
        for v in ["G1", "G2a", "G2b"]:
            with self.subTest(variant=v):
                m = make_model(v, seed=7)
                m.eval()
                with torch.no_grad():
                    dbg = forward(m, g, v, debug=True)
                self.assertEqual(
                    dbg["incoming_mask"].tolist(), [False] + [True] * (g.n_flows - 1)
                )
                self.assertEqual(float(dbg["graph_proj"][0].norm()), 0.0)
                self.assertTrue(torch.equal(dbg["graph_proj"][0], torch.zeros(32)))
                self.assertTrue(torch.equal(dbg["fused"][0], dbg["h_flow"][0]))
                # isolated flow: logits = classifier(LayerNorm(h_flow)) via flow path only
                iso_logits = m.classifier(m.norm(dbg["h_flow"][0]))
                assert_logits_close(
                    self,
                    dbg["logits"][0],
                    iso_logits,
                    {"atol": 1e-6, "rtol": 1e-5},
                    f"{v} isolated flow path",
                )
                # non-isolated flows keep a non-zero graph branch
                self.assertGreater(float(dbg["graph_proj"][1:].norm()), 0.0)
                self.assertFalse(bool(dbg["incoming_mask"][1:].eq(False).any()))
        # G1a has no flow path: isolated flow is not zeroed (graph-only control).
        g1a = make_model("G1a", seed=7)
        g1a.eval()
        with torch.no_grad():
            adbg = forward(g1a, g, "G1a", debug=True)
        self.assertTrue(torch.isfinite(adbg["logits"]).all())
        # G1_no_graph: graph branch zero for all flows.
        ctrl = make_model("G1_no_graph", seed=7)
        ctrl.eval()
        with torch.no_grad():
            cdbg = forward(ctrl, g, "G1_no_graph", debug=True)
        self.assertEqual(float(cdbg["graph_proj"].norm()), 0.0)

    def test_g2_shared_and_unshared_parameter_sets(self):
        g = sg.multi_neighbor_graph(seed=8)
        g2a = make_model("G2a", seed=9)
        g2b = make_model("G2b", seed=9)
        g1 = make_model("G1", seed=9)
        g2a.eval()
        for v, m in (("G2a", g2a), ("G2b", g2b), ("G1", g1)):
            m.eval()
            with torch.no_grad():
                out = forward(m, g, v)
            self.assertEqual(tuple(out.shape), (g.n_flows, 5))
        # G2a shares source/destination parameters -> same count as G1.
        self.assertEqual(
            p2m.unique_parameter_report(g2a)["unique_trainable_parameters"],
            p2m.unique_parameter_report(g1)["unique_trainable_parameters"],
        )
        # Module layout: shared directions (one host_forward/host_reverse per layer).
        for layer in (g2a.conv1, g2a.conv2):
            self.assertTrue(hasattr(layer, "host_forward"))
            self.assertTrue(hasattr(layer, "host_reverse"))
            self.assertFalse(hasattr(layer, "host_forward_src"))
            self.assertFalse(hasattr(layer, "host_forward_dst"))
            self.assertIsNot(layer.host_forward, layer.host_reverse)
        # G2b unshares source/destination: separate convs/tensors per direction.
        for layer in (g2b.conv1, g2b.conv2):
            self.assertFalse(hasattr(layer, "host_forward"))
            for name in ("host_forward_src", "host_forward_dst", "host_reverse_src", "host_reverse_dst"):
                self.assertTrue(hasattr(layer, name), name)
            self.assertIsNot(layer.host_forward_src.lin_src.weight, layer.host_forward_dst.lin_src.weight)
            self.assertIsNot(layer.host_reverse_src.lin_dst.weight, layer.host_reverse_dst.lin_dst.weight)
        # Service relations stay independent in both.
        for m in (g2a, g2b):
            self.assertIsNot(m.conv1.service_forward, m.conv1.service_reverse)
            self.assertIsNot(m.conv1.service_forward, m.conv2.service_forward)
        a = p2m.unique_parameter_report(g2a)
        b = p2m.unique_parameter_report(g2b)
        self.assertEqual(a["unique_trainable_parameters"], 91109)
        self.assertEqual(b["unique_trainable_parameters"], 134309)
        self.assertEqual(b["unique_trainable_parameters"] - a["unique_trainable_parameters"], 43200)
        self.assertEqual(a["alias_groups"], [])
        self.assertEqual(b["alias_groups"], [])
        # breakdown of the +43200: host_forward layer1 13312 + layer2 8288, same for reverse
        fwd1 = sum(p.numel() for p in g2b.conv1.host_forward_dst.parameters())
        rev1 = sum(p.numel() for p in g2b.conv1.host_reverse_dst.parameters())
        fwd2 = sum(p.numel() for p in g2b.conv2.host_forward_dst.parameters())
        rev2 = sum(p.numel() for p in g2b.conv2.host_reverse_dst.parameters())
        self.assertEqual((fwd1, rev1, fwd2, rev2), (13312, 13312, 8288, 8288))
        self.assertEqual(fwd1 + rev1 + fwd2 + rev2, 43200)
        # both shared modules are actually called for src and dst in each layer
        calls = {"hf": 0, "hr": 0, "hf_src": 0, "hf_dst": 0, "hr_src": 0, "hr_dst": 0}
        hooks = []
        hooks.append(g2a.conv1.host_forward.register_forward_hook(lambda *a: calls.__setitem__("hf", calls["hf"] + 1)))
        hooks.append(g2a.conv2.host_forward.register_forward_hook(lambda *a: calls.__setitem__("hf", calls["hf"] + 1)))
        hooks.append(g2b.conv1.host_forward_src.register_forward_hook(lambda *a: calls.__setitem__("hf_src", calls["hf_src"] + 1)))
        hooks.append(g2b.conv1.host_forward_dst.register_forward_hook(lambda *a: calls.__setitem__("hf_dst", calls["hf_dst"] + 1)))
        hooks.append(g2b.conv2.host_forward_src.register_forward_hook(lambda *a: calls.__setitem__("hf_src", calls["hf_src"] + 1)))
        hooks.append(g2b.conv2.host_forward_dst.register_forward_hook(lambda *a: calls.__setitem__("hf_dst", calls["hf_dst"] + 1)))
        try:
            with torch.no_grad():
                forward(g2a, g, "G2a")
                forward(g2b, g, "G2b")
        finally:
            for h in hooks:
                h.remove()
        self.assertEqual(calls["hf"], 4)  # 2 relations x 2 layers, one shared module
        self.assertEqual(calls["hf_src"], 2)
        self.assertEqual(calls["hf_dst"], 2)

    def test_g2_message_direction_relation_outputs(self):
        g = sg.micro_graph()
        m = make_model("G2a", seed=10)
        m.eval()
        # Zero biases so a target row is non-zero iff it receives at least one edge
        # in that relation (GATConv sum of attention-weighted messages; no self-loops).
        for mod in m.conv1.modules():
            if mod.__class__.__name__ == "GATConv" and getattr(mod, "bias", None) is not None:
                mod.bias.data.zero_()
        with torch.no_grad():
            dbg = forward(m, g, "G2a", debug=True)
        rel = dbg["relation_outputs"]["layer1"]
        n_by_type = {"flow": g.n_flows, "host": g.n_hosts, "service": g.n_services}
        for k in p2m.G2_EDGE_TYPES:
            e = g.edge_roles[k]
            n_t = n_by_type[k[2]]
            out = rel[k]
            self.assertEqual(tuple(out.shape), (n_t, 128))
            targets = set(int(x) for x in e[1].tolist())
            norms = out.norm(dim=1)
            for i in range(n_t):
                if i in targets:
                    self.assertGreater(float(norms[i]), 1.0e-6, (k, i))
                else:
                    self.assertLess(float(norms[i]), 1.0e-12, (k, i))
        # micro A->A keeps both roles: host A (index 0) is a target of BOTH
        # flow->src and flow->dst relations.
        for k in (("flow", "to_src_host", "host"), ("flow", "to_dst_host", "host")):
            self.assertIn(0, set(int(x) for x in g.edge_roles[k][1].tolist()))
        # Incoming flow messages come from reverse host/service relations only.
        for k in (("host", "rev_to_src_host", "flow"), ("host", "rev_to_dst_host", "flow"), ("service", "rev_to_service", "flow")):
            targets = set(int(x) for x in g.edge_roles[k][1].tolist())
            self.assertEqual(targets, {0, 1, 2})

    def test_g2_role_cross_check_against_legacy_edges(self):
        g = sg.micro_graph()
        m = make_model("G2a", seed=11)
        m.eval()
        combined = {**g.edge_legacy, **g.edge_roles}
        with torch.no_grad():
            out = m(g.x_dict, combined)
        self.assertEqual(tuple(out.shape), (3, 5))
        # Corrupt roles by making dst role duplicate src role (counts still 1/1 per
        # flow and reverse symmetric, but union no longer matches legacy edges).
        bad = dict(g.edge_roles)
        bad[("flow", "to_dst_host", "host")] = g.edge_roles[("flow", "to_src_host", "host")].clone()
        bad[("host", "rev_to_dst_host", "flow")] = g.edge_roles[("host", "rev_to_src_host", "flow")].clone()
        bad_combined = {**g.edge_legacy, **bad}
        with self.assertRaises(ValueError) as ctx:
            m(g.x_dict, bad_combined)
        self.assertIn("recombine", str(ctx.exception))

    def test_edge_validation_rejects_bad_edges_and_never_adds_reverse(self):
        g = sg.micro_graph()
        m1 = make_model("G1", seed=12)
        m1.eval()
        base = g.edge_legacy
        # 1. missing reverse -> rejected (model never adds reverse edges)
        e = clone_edges(base)
        e.pop(("host", "rev_to", "flow"))
        with self.assertRaises(ValueError) as ctx:
            m1(g.x_dict, e)
        self.assertIn("missing required edge relation", str(ctx.exception))
        # 2. duplicated reverse only -> multiset mismatch
        e = clone_edges(base)
        e[("host", "rev_to", "flow")] = torch.cat([e[("host", "rev_to", "flow")], e[("host", "rev_to", "flow")]], dim=1)
        with self.assertRaises(ValueError) as ctx:
            m1(g.x_dict, e)
        self.assertIn("reverse edge mismatch", str(ctx.exception))
        # 3. both directions doubled -> reverse symmetric but per-flow host count 4
        e = clone_edges(base)
        e[("flow", "to", "host")] = torch.cat([e[("flow", "to", "host")], e[("flow", "to", "host")]], dim=1)
        e[("host", "rev_to", "flow")] = torch.cat([e[("host", "rev_to", "flow")], e[("host", "rev_to", "flow")]], dim=1)
        with self.assertRaises(ValueError) as ctx:
            m1(g.x_dict, e)
        self.assertIn("exactly 2 edges", str(ctx.exception))
        # 4. wrong dtype
        e = clone_edges(base)
        e[("flow", "to", "host")] = e[("flow", "to", "host")].to(torch.int32)
        with self.assertRaises(ValueError) as ctx:
            m1(g.x_dict, e)
        self.assertIn("int64", str(ctx.exception))
        # 5. wrong shape
        e = clone_edges(base)
        e[("flow", "to", "host")] = e[("flow", "to", "host")].t().contiguous()
        with self.assertRaises(ValueError) as ctx:
            m1(g.x_dict, e)
        self.assertIn("[2, E]", str(ctx.exception))
        # 6. out-of-range target
        e = clone_edges(base)
        e[("flow", "to", "host")][1, 0] = g.n_hosts + 3
        with self.assertRaises(ValueError) as ctx:
            m1(g.x_dict, e)
        self.assertIn("out of range", str(ctx.exception))
        # 7. G0 uses the same strict validation
        g0 = make_model("G0", seed=12)
        g0.eval()
        with torch.no_grad():
            _ = forward(g0, g, "G0")  # initialise lazy parameters
        e = clone_edges(base)
        e.pop(("service", "rev_to", "flow"))
        with self.assertRaises(ValueError):
            g0(g.x_dict, e)
        e = clone_edges(base)
        e[("flow", "to", "service")] = torch.cat([e[("flow", "to", "service")], e[("flow", "to", "service")]], dim=1)
        e[("service", "rev_to", "flow")] = torch.cat([e[("service", "rev_to", "flow")], e[("service", "rev_to", "flow")]], dim=1)
        with self.assertRaises(ValueError):
            g0(g.x_dict, e)

        # G2 role checks
        m2 = make_model("G2a", seed=12)
        m2.eval()
        rb = g.edge_roles
        # 8. missing role reverse
        e = clone_edges(rb)
        e.pop(("host", "rev_to_src_host", "flow"))
        with self.assertRaises(ValueError) as ctx:
            m2(g.x_dict, e)
        self.assertIn("missing required edge relation", str(ctx.exception))
        # 9. source/destination count mismatch (drop one dst edge and its reverse)
        e = clone_edges(rb)
        for key in (("flow", "to_dst_host", "host"), ("host", "rev_to_dst_host", "flow")):
            keep = torch.ones(e[key].shape[1], dtype=torch.bool)
            keep[2] = False  # flow 2 (A->A) loses its destination-role edge (same column in reverse)
            e[key] = e[key][:, keep]
        with self.assertRaises(ValueError) as ctx:
            m2(g.x_dict, e)
        self.assertIn("role mismatch", str(ctx.exception))
        # 10. duplicated source-role edge
        e = clone_edges(rb)
        e[("flow", "to_src_host", "host")] = torch.cat([e[("flow", "to_src_host", "host")], e[("flow", "to_src_host", "host")][:, :1]], dim=1)
        e[("host", "rev_to_src_host", "flow")] = torch.cat([e[("host", "rev_to_src_host", "flow")], e[("host", "rev_to_src_host", "flow")][:, :1]], dim=1)
        with self.assertRaises(ValueError) as ctx:
            m2(g.x_dict, e)
        self.assertIn("at most one edge per flow", str(ctx.exception))

        # Valid forward never mutates x_dict / edge_index_dict.
        edges_before = clone_edges(base)
        keys_before = set(base.keys())
        x_before = {k: v.clone() for k, v in g.x_dict.items()}
        with torch.no_grad():
            _ = m1(g.x_dict, base)
        self.assertEqual(set(base.keys()), keys_before)
        for k in base:
            self.assertTrue(torch.equal(base[k], edges_before[k]), k)
        for k in g.x_dict:
            self.assertTrue(torch.equal(g.x_dict[k], x_before[k]), k)

    def test_nonfinite_inputs_are_rejected(self):
        g = sg.micro_graph()
        for v in ALL_VARIANTS:
            m = make_model(v, seed=13)
            m.eval()
            for node_type in ("flow", "host", "service"):
                for value in (float("nan"), float("inf"), float("-inf")):
                    with self.subTest(variant=v, node_type=node_type, value=value):
                        bad = sg.set_feature_nonfinite(g, node_type, 0, value)
                        with self.assertRaises(ValueError) as ctx:
                            forward(m, bad, v)
                        msg = str(ctx.exception)
                        self.assertIn("non-finite", msg)
                        self.assertIn(node_type, msg)


# ---------------------------------------------------------------------------
# Empty / single / isolated / empty-relation cases
# ---------------------------------------------------------------------------
class TestEdgeCases(unittest.TestCase):
    def test_empty_window_returns_empty_and_skips_loss(self):
        g = sg.empty_graph()
        for v in ALL_VARIANTS:
            with self.subTest(variant=v):
                m = make_model(v, seed=14)
                m.eval()
                with torch.no_grad():
                    out = forward(m, g, v)
                    dbg = forward(m, g, v, debug=True)
                self.assertEqual(tuple(out.shape), (0, 5))
                self.assertEqual(out.dtype, torch.float32)
                self.assertEqual(tuple(dbg["logits"].shape), (0, 5))
                self.assertEqual(tuple(dbg["h_graph"].shape), (0, 32))
                if v != "G0":
                    self.assertEqual(tuple(dbg["graph_proj"].shape), (0, 32))
                    self.assertEqual(tuple(dbg["normalized"].shape), (0, 32))
                if v not in ("G0", "G1a"):
                    self.assertEqual(tuple(dbg["h_flow"].shape), (0, 32))
                    self.assertEqual(tuple(dbg["incoming_mask"].shape), (0,))
                    self.assertEqual(dbg["incoming_mask"].dtype, torch.bool)
                if v.startswith("G2"):
                    for layer in ("layer1", "layer2"):
                        for k in p2m.G2_EDGE_TYPES:
                            self.assertEqual(tuple(dbg["relation_outputs"][layer][k].shape), (0, 128 if layer == "layer1" else 32))
                # empty window skips loss
                y_empty = torch.zeros(0, dtype=torch.int64)
                self.assertIsNone(p2m.cross_entropy_loss(out, y_empty))
                self.assertIsNone(p2m.cross_entropy_loss(dbg["logits"], y_empty))
        # non-empty window returns a scalar loss; row mismatch is rejected
        g_micro = sg.micro_graph()
        m = make_model("G1", seed=14)
        loss = p2m.cross_entropy_loss(forward(m, g_micro, "G1"), torch.tensor([0, 1, 2]))
        self.assertIsNotNone(loss)
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            p2m.cross_entropy_loss(torch.zeros(3, 5), torch.tensor([0, 1]))

    def test_single_flow_and_A_to_A_single_flow(self):
        for a_to_a in (False, True):
            g = sg.single_flow_graph(a_to_a=a_to_a)
            self.assertEqual((g.n_flows, g.n_hosts, g.n_services), (1, 1 if a_to_a else 2, 1))
            lc = sg.edge_counts(g)["legacy"]
            rc = sg.edge_counts(g)["roles"]
            self.assertEqual(lc["flow|to|host"], 2)
            self.assertEqual(lc["host|rev_to|flow"], 2)
            self.assertEqual(lc["flow|to|service"], 1)
            self.assertEqual(lc["service|rev_to|flow"], 1)
            self.assertEqual(rc["flow|to_src_host|host"], 1)
            self.assertEqual(rc["host|rev_to_src_host|flow"], 1)
            self.assertEqual(rc["flow|to_dst_host|host"], 1)
            self.assertEqual(rc["host|rev_to_dst_host|flow"], 1)
            self.assertEqual(rc["flow|to_service|service"], 1)
            self.assertEqual(rc["service|rev_to_service|flow"], 1)
            if a_to_a:
                # both roles target the single (same) host
                self.assertEqual(g.edge_roles[("flow", "to_src_host", "host")].tolist(), [[0], [0]])
                self.assertEqual(g.edge_roles[("flow", "to_dst_host", "host")].tolist(), [[0], [0]])
            for v in ALL_VARIANTS:
                with self.subTest(variant=v, a_to_a=a_to_a):
                    m = make_model(v, seed=15)
                    m.eval()
                    with torch.no_grad():
                        out = forward(m, g, v)
                        dbg = forward(m, g, v, debug=True)
                    self.assertEqual(tuple(out.shape), (1, 5))
                    self.assertTrue(torch.isfinite(out).all())
                    if v not in ("G0", "G1a", "G1_no_graph"):
                        self.assertTrue(bool(dbg["incoming_mask"].all()))
                        self.assertGreater(float(dbg["graph_proj"].norm()), 0.0)

    def test_empty_relations_and_all_isolated(self):
        base = sg.micro_graph()
        variants = {
            "no_service_edges": sg.drop_service_edges(base),
            "service_nodes_removed": sg.drop_service_edges(base, drop_nodes=True),
            "no_host_edges": sg.drop_host_edges(base),
            "host_nodes_removed": sg.drop_host_edges(base, drop_nodes=True),
            "all_edges_removed": sg.drop_host_edges(sg.drop_service_edges(base)),
            "all_nodes_removed": sg.drop_host_edges(sg.drop_service_edges(base), drop_nodes=True),
        }
        for name, g in variants.items():
            for v in ALL_VARIANTS:
                with self.subTest(case=name, variant=v):
                    m = make_model(v, seed=16)
                    m.eval()
                    with torch.no_grad():
                        dbg = forward(m, g, v, debug=True)
                    self.assertEqual(tuple(dbg["logits"].shape), (g.n_flows, 5))
                    self.assertTrue(torch.isfinite(dbg["logits"]).all())
                    if v not in ("G0", "G1a"):
                        if name in ("all_edges_removed", "all_nodes_removed"):
                            self.assertFalse(bool(dbg["incoming_mask"].any()))
                            self.assertEqual(float(dbg["graph_proj"].norm()), 0.0)
                        if v == "G1_no_graph":
                            self.assertEqual(float(dbg["graph_proj"].norm()), 0.0)
        # With no edges at all, G1/G2 must equal their flow-only manual path;
        # G1a (graph-only) is finite but not zeroed by design.
        g = variants["all_edges_removed"]
        for v in ["G1", "G2a", "G2b"]:
            m = make_model(v, seed=17)
            m.eval()
            with torch.no_grad():
                dbg = forward(m, g, v, debug=True)
            self.assertEqual(float(dbg["graph_proj"].norm()), 0.0)
            f = torch.nn.functional.elu(m.flow_encoder(g.x_dict["flow"]))
            expected = m.classifier(m.norm(f))
            assert_logits_close(self, dbg["logits"], expected, {"atol": 1e-6, "rtol": 1e-5}, f"{v} all-isolated manual")
        # G0 with all edges removed still returns finite logits (bias-only graph path).
        g0 = make_model("G0", seed=17)
        g0.eval()
        with torch.no_grad():
            out0 = forward(g0, g, "G0")
        self.assertTrue(torch.isfinite(out0).all())


# ---------------------------------------------------------------------------
# G0 old-weight compatibility
# ---------------------------------------------------------------------------
class TestG0Compatibility(unittest.TestCase):
    def test_state_dict_keys_and_parameter_count_match_old(self):
        old = _old_lib()
        old_model = old.HeteroGAT(list(p2m.G01_EDGE_TYPES))
        sd = torch.load(
            ROOT / "results/activity_clock/activity/temporal_42.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.assertEqual(len(sd), 42)
        old_model.load_state_dict(sd, strict=True)
        self.assertEqual(sum(p.numel() for p in old_model.parameters()), 86821)
        new = make_model("G0", seed=0)
        missing, unexpected = new.load_state_dict(sd, strict=True)
        self.assertEqual((missing, unexpected), ([], []))
        self.assertEqual(set(new.state_dict().keys()), set(sd.keys()))
        self.assertEqual(len(new.state_dict()), 42)
        # old parameter names are preserved
        for key in (
            "conv1.convs.<flow___to___host>.lin_src.weight",
            "conv1.convs.<flow___to___service>.lin_dst.weight",
            "conv1.convs.<host___rev_to___flow>.lin_dst.weight",
            "conv1.convs.<service___rev_to___flow>.lin_src.weight",
            "conv2.convs.<flow___to___host>.lin_src.weight",
            "lin.weight",
            "lin.bias",
        ):
            self.assertIn(key, sd)
            self.assertIn(key, new.state_dict())
        self.assertEqual(tuple(new.lin.weight.shape), (5, 32))
        self.assertEqual(tuple(new.state_dict()["conv1.convs.<flow___to___host>.lin_src.weight"].shape), (128, 99))
        self.assertEqual(tuple(new.state_dict()["conv2.convs.<flow___to___host>.lin_dst.weight"].shape), (32, 128))
        rep = p2m.unique_parameter_report(new)
        self.assertEqual(rep["unique_trainable_parameters"], 86821)
        self.assertEqual(rep["n_unique_parameter_tensors"], 42)
        self.assertEqual(rep["alias_groups"], [])

    def test_g0_matches_old_implementation_on_same_synthetic_inputs(self):
        old = _old_lib()
        graphs = {
            "micro": sg.micro_graph(seed=21),
            "multi_neighbor": sg.multi_neighbor_graph(seed=22),
        }
        for seed in (42, 2027, 3407):
            weights = ROOT / f"results/activity_clock/activity/temporal_{seed}.pt"
            sd = torch.load(weights, map_location="cpu", weights_only=True)
            old_model = old.HeteroGAT(list(p2m.G01_EDGE_TYPES))
            old_model.load_state_dict(sd, strict=True)
            new_model = make_model("G0", seed=0)
            new_model.load_state_dict(sd, strict=True)
            old_model.eval()
            new_model.eval()
            for gname, g in graphs.items():
                with torch.no_grad():
                    old_logits = old_model(g.x_dict, g.edge_legacy)
                    new_logits = new_model(g.x_dict, g.edge_legacy)
                max_abs = float((old_logits - new_logits).abs().max())
                max_rel = float(
                    ((old_logits - new_logits).abs() / old_logits.abs().clamp_min(1e-12)).max()
                )
                flips = int((old_logits.argmax(1) != new_logits.argmax(1)).sum())
                ok = bool(
                    torch.allclose(
                        new_logits, old_logits, atol=TOL_G0["atol"], rtol=TOL_G0["rtol"]
                    )
                )
                print(
                    f"[G0 compat] seed={seed} graph={gname} n_flows={g.n_flows} "
                    f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} class_flips={flips} "
                    f"atol={TOL_G0['atol']} rtol={TOL_G0['rtol']} ok={ok}"
                )
                self.assertEqual(tuple(new_logits.shape), (g.n_flows, 5))
                self.assertTrue(ok, f"seed={seed} graph={gname} max_abs={max_abs}")
                self.assertEqual(flips, 0, f"seed={seed} graph={gname}")
                self.assertLessEqual(max_abs, TOL_G0["atol"] + TOL_G0["rtol"] * float(old_logits.abs().max()))


# ---------------------------------------------------------------------------
# Eval invariance
# ---------------------------------------------------------------------------
class TestInvariance(unittest.TestCase):
    def test_node_permutation_invariance(self):
        g = sg.multi_neighbor_graph(seed=31)
        rng = np.random.RandomState(123)
        permutations = {
            "random": (
                rng.permutation(g.n_flows),
                rng.permutation(g.n_hosts),
                rng.permutation(g.n_services),
            ),
            "reversed": (
                np.arange(g.n_flows)[::-1].copy(),
                np.arange(g.n_hosts)[::-1].copy(),
                np.arange(g.n_services)[::-1].copy(),
            ),
        }
        g_perms = {name: sg.permute_nodes(g, *perm) for name, perm in permutations.items()}
        inv_flow = {}
        for name, (fp, hp, sp) in permutations.items():
            inv = np.empty_like(fp)
            inv[fp] = np.arange(len(fp))
            inv_flow[name] = torch.as_tensor(inv)
        for v in ALL_VARIANTS:
            with self.subTest(variant=v):
                m = make_model(v, seed=32)
                m.eval()
                with torch.no_grad():
                    _ = forward(m, g, v, debug=True)  # initialise lazy G0 params
                    base = forward(m, g, v, debug=True)
                    for name in permutations:
                        perm = forward(m, g_perms[name], v, debug=True)
                        back = perm["logits"][inv_flow[name]]
                        max_abs = assert_logits_close(
                            self,
                            base["logits"],
                            back,
                            TOL_INV,
                            f"{v} permutation={name}",
                        )
                        print(
                            f"[permutation] {v} {name} n={g.n_flows} max_abs={max_abs:.3e} "
                            f"atol={TOL_INV['atol']} rtol={TOL_INV['rtol']}"
                        )
                        # reproducibility: eval mode is deterministic
                        again = forward(m, g, v, debug=True)
                        self.assertTrue(torch.equal(base["logits"], again["logits"]))

    def test_batch_split_invariance(self):
        g1 = sg.multi_neighbor_graph(seed=33)
        g2 = sg.second_window_graph(seed=34)
        merged, sizes = sg.merge_graphs(g1, g2)
        self.assertEqual(sizes, [g1.n_flows, g2.n_flows])
        self.assertEqual(merged.n_flows, g1.n_flows + g2.n_flows)
        self.assertEqual(merged.n_hosts, g1.n_hosts + g2.n_hosts)
        self.assertEqual(merged.n_services, g1.n_services + g2.n_services)
        for v in ALL_VARIANTS:
            with self.subTest(variant=v):
                m = make_model(v, seed=35)
                m.eval()
                with torch.no_grad():
                    _ = forward(m, g1, v, debug=True)  # initialise lazy G0 params
                    alone1 = forward(m, g1, v)
                    alone2 = forward(m, g2, v)
                    both = forward(m, merged, v)
                self.assertEqual(tuple(both.shape), (sum(sizes), 5))
                split1, split2 = both[: sizes[0]], both[sizes[0] :]
                e1 = assert_logits_close(self, alone1, split1, TOL_INV, f"{v} batch split window1")
                e2 = assert_logits_close(self, alone2, split2, TOL_INV, f"{v} batch split window2")
                print(
                    f"[batch split] {v} n1={sizes[0]} n2={sizes[1]} "
                    f"max_abs_w1={e1:.3e} max_abs_w2={e2:.3e}"
                )
        # Merging an empty window must not change the non-empty window's logits.
        m = make_model("G1", seed=36)
        m.eval()
        empty = sg.empty_graph()
        merged_e, sizes_e = sg.merge_graphs(g1, empty)
        with torch.no_grad():
            alone = forward(m, g1, "G1")
            both = forward(m, merged_e, "G1")
        self.assertEqual(sizes_e, [g1.n_flows, 0])
        assert_logits_close(self, both[: g1.n_flows], alone, TOL_INV, "batch with empty window")


# ---------------------------------------------------------------------------
# Gradients, parameter counts, optimizer uniqueness
# ---------------------------------------------------------------------------
class TestGradientsAndParameters(unittest.TestCase):
    def test_both_paths_receive_effective_gradients(self):
        g = sg.multi_neighbor_graph(seed=41)
        labels = sg.deterministic_labels(g.n_flows)
        for v in ["G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"]:
            with self.subTest(variant=v):
                m = make_model(v, seed=42)
                m.train()
                m.zero_grad(set_to_none=True)
                logits = forward(m, g, v)
                loss = p2m.cross_entropy_loss(logits, labels)
                self.assertIsNotNone(loss)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                named = dict(m.named_parameters())

                def grad_norm(name):
                    p = named[name]
                    return None if p.grad is None else float(p.grad.norm())

                def assert_grad(name, expect_nonzero=True):
                    gnorm = grad_norm(name)
                    if expect_nonzero:
                        self.assertIsNotNone(gnorm, f"{v}: {name} has no grad")
                        self.assertTrue(np.isfinite(gnorm), f"{v}: {name} non-finite grad")
                        self.assertGreater(gnorm, 1e-9, f"{v}: {name} grad norm {gnorm}")
                    else:
                        self.assertTrue(gnorm is None or gnorm == 0.0, f"{v}: {name} grad {gnorm}")
                    return gnorm

                # classifier/normalisation always receive gradients
                assert_grad("lin.weight" if v == "G0" else "classifier.weight")
                if hasattr(m, "norm"):
                    assert_grad("norm.weight")
                if v in ("G1a", "G1"):
                    assert_grad("graph_proj.weight")
                if v == "G0":
                    # Message-path transforms (lin_src) and classifier get gradient;
                    # layer-2 host/service target outputs are not used by the loss
                    # (same as the old HeteroGAT: only flow output feeds lin).
                    assert_grad("conv1.convs.<flow___to___host>.lin_src.weight")
                    assert_grad("conv1.convs.<flow___to___service>.lin_src.weight")
                    assert_grad("conv2.convs.<host___rev_to___flow>.lin_src.weight")
                    assert_grad("conv2.convs.<service___rev_to___flow>.lin_src.weight")
                    assert_grad("lin.weight")
                    self.assertFalse(hasattr(m, "flow_encoder"))
                    print(f"[grad] {v} graph_path_grad_ok=True flow_path=None")
                elif v == "G1a":
                    assert_grad("conv1.convs.<flow___to___host>.lin_src.weight")
                    assert_grad("conv1.convs.<flow___to___service>.lin_src.weight")
                    assert_grad("conv2.convs.<host___rev_to___flow>.lin_src.weight")
                    assert_grad("conv2.convs.<service___rev_to___flow>.lin_src.weight")
                    assert_grad("graph_proj.weight")
                    self.assertFalse(hasattr(m, "flow_encoder"))
                    print(f"[grad] {v} graph_path_grad_ok=True flow_path=None")
                elif v == "G1":
                    fg = assert_grad("flow_encoder.weight")
                    gg = assert_grad("conv1.convs.<flow___to___host>.lin_src.weight")
                    assert_grad("conv1.convs.<flow___to___service>.lin_src.weight")
                    assert_grad("conv2.convs.<host___rev_to___flow>.lin_src.weight")
                    assert_grad("conv2.convs.<service___rev_to___flow>.lin_src.weight")
                    assert_grad("graph_proj.weight")
                    print(f"[grad] {v} flow_grad_norm={fg:.4f} graph_grad_norm={gg:.4f}")
                elif v == "G1_no_graph":
                    fg = assert_grad("flow_encoder.weight")
                    # graph encoder is not executed: no gradient reaches graph params
                    for name in (
                        "conv1.convs.<flow___to___host>.lin_src.weight",
                        "conv2.convs.<host___rev_to___flow>.lin_src.weight",
                        "graph_proj.weight",
                    ):
                        assert_grad(name, expect_nonzero=False)
                    print(f"[grad] {v} flow_grad_norm={fg:.4f} graph_grad=None_or_zero")
                else:  # G2a / G2b
                    fg = assert_grad("flow_encoder.weight")
                    if v == "G2a":
                        # Effective message paths: layer1 flow->host/service (multi-incoming
                        # host attention), layer2 host/service->flow (lin_src), graph_proj.
                        gg = assert_grad("conv1.host_forward.lin_src.weight")
                        assert_grad("conv1.host_forward.lin_dst.weight")
                        assert_grad("conv1.service_forward.lin_src.weight")
                        assert_grad("conv2.host_reverse.lin_src.weight")
                        assert_grad("conv2.service_reverse.lin_src.weight")
                    else:
                        gg = assert_grad("conv1.host_forward_src.lin_src.weight")
                        assert_grad("conv1.host_forward_dst.lin_src.weight")
                        assert_grad("conv1.service_forward.lin_src.weight")
                        assert_grad("conv2.host_reverse_src.lin_src.weight")
                        assert_grad("conv2.host_reverse_dst.lin_src.weight")
                        assert_grad("conv2.service_reverse.lin_src.weight")
                    assert_grad("graph_proj.weight")
                    print(f"[grad] {v} flow_grad_norm={fg:.4f} graph_grad_norm={gg:.4f}")

    def test_g2_role_split_single_incoming_softmax_observation(self):
        """Document a structural observation (not a pass/fail of the guide design).

        In G2 each flow has exactly one incoming edge per role relation
        (src host, dst host, service), so softmax over that target's edges is
        constant 1 and the target-side path is degenerate.  Consequently the
        layer-1 reverse relations (which only feed layer-2 attention targets)
        and the unused layer-2 host/service outputs receive zero/None gradient.
        This is reported as a limitation for M4; the simple G1 candidate remains
        the primary residual architecture.
        """
        g = sg.multi_neighbor_graph(seed=41)
        labels = sg.deterministic_labels(g.n_flows)
        m = make_model("G2a", seed=42)
        m.train()
        m.zero_grad(set_to_none=True)
        loss = p2m.cross_entropy_loss(forward(m, g, "G2a"), labels)
        loss.backward()
        named = dict(m.named_parameters())

        def dead(prefix):
            vals = [
                (n, None if p.grad is None else float(p.grad.norm()))
                for n, p in named.items()
                if n.startswith(prefix)
            ]
            self.assertTrue(len(vals) > 0, prefix)
            for n, gn in vals:
                self.assertTrue(
                    gn is None or gn < 1.0e-12,
                    f"expected dead gradient for {n}, got {gn}",
                )

        # layer-1 reverse relations: single incoming edge per flow -> softmax=1,
        # x1["flow"] only enters layer-2 attention targets -> no gradient.
        dead("conv1.host_reverse.")
        dead("conv1.service_reverse.")
        # layer-2 host/service target outputs are not used by the flow logits.
        dead("conv2.host_forward.")
        dead("conv2.service_forward.")
        # layer-2 reverse target transforms (lin_dst) are constant-softmax too.
        for name in (
            "conv2.host_reverse.lin_dst.weight",
            "conv2.service_reverse.lin_dst.weight",
        ):
            gn = None if named[name].grad is None else float(named[name].grad.norm())
            self.assertTrue(gn is None or gn < 1.0e-12, (name, gn))
        # Effective paths still train (the graph path is not dead overall).
        for name in (
            "conv1.host_forward.lin_src.weight",
            "conv1.host_forward.lin_dst.weight",
            "conv1.service_forward.lin_src.weight",
            "conv2.host_reverse.lin_src.weight",
            "conv2.service_reverse.lin_src.weight",
            "graph_proj.weight",
            "flow_encoder.weight",
        ):
            gn = None if named[name].grad is None else float(named[name].grad.norm())
            self.assertIsNotNone(gn, name)
            self.assertGreater(gn, 1.0e-9, name)
        print(
            "[G2 observation] layer-1 reverse relations and layer-2 target outputs "
            "receive zero/None gradient on multi-neighbour graph (single incoming "
            "edge per flow per relation makes attention softmax constant 1); "
            "flow->host layer-1 target attention remains trainable."
        )

    def test_parameter_counts_and_optimizer_no_duplicates(self):
        for (dataset, flow_dim), expected in EXPECTED_PARAMS.items():
            g = sg.micro_graph(flow_dim=flow_dim)
            for v in ALL_VARIANTS:
                with self.subTest(dataset=dataset, flow_dim=flow_dim, variant=v):
                    m = make_model(v, dataset=dataset, flow_dim=flow_dim, seed=43)
                    m.eval()
                    with torch.no_grad():
                        _ = forward(m, g, v)  # initialise lazy G0 params
                    rep = p2m.unique_parameter_report(m)
                    self.assertEqual(
                        rep["unique_trainable_parameters"], expected[v], (dataset, flow_dim, v)
                    )
                    self.assertEqual(rep["n_unique_parameter_tensors"], EXPECTED_TENSORS[v])
                    self.assertEqual(rep["sum_named_numel"], expected[v])
                    self.assertEqual(rep["alias_groups"], [])
                    self.assertEqual(rep["parameter_storage_bytes_fp32"], expected[v] * 4)
                    opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=1e-4)
                    check = p2m.check_optimizer_no_duplicate_parameters(m, opt)
                    self.assertTrue(check["ok"], (v, check))
                    self.assertEqual(check["optimizer_param_count"], EXPECTED_TENSORS[v])
                    self.assertEqual(check["duplicate_optimizer_entries"], 0)
                    out = forward(m, g, v)
                    self.assertEqual(tuple(out.shape), (3, 4 if dataset == "vm_4class" else 5))
        # G1a/G1/G2a share the same graph encoder shape; documented counts
        self.assertEqual(EXPECTED_PARAMS[("public_5class", 99)]["G1"], 91109)
        self.assertEqual(EXPECTED_PARAMS[("public_5class", 99)]["G2a"], 91109)
        self.assertEqual(EXPECTED_PARAMS[("public_5class", 99)]["G2b"], 134309)

    def test_parameter_shapes_by_layer(self):
        g = sg.multi_neighbor_graph()
        m = make_model("G1", seed=44)
        with torch.no_grad():
            _ = forward(m, g, "G1")
        shapes = {n: tuple(p.shape) for n, p in m.named_parameters()}
        self.assertEqual(shapes["conv1.convs.<flow___to___host>.lin_src.weight"], (128, 99))
        self.assertEqual(shapes["conv1.convs.<flow___to___host>.lin_dst.weight"], (128, 2))
        self.assertEqual(shapes["conv1.convs.<flow___to___service>.lin_dst.weight"], (128, 3))
        self.assertEqual(shapes["conv1.convs.<host___rev_to___flow>.lin_src.weight"], (128, 2))
        self.assertEqual(shapes["conv1.convs.<service___rev_to___flow>.lin_src.weight"], (128, 3))
        self.assertEqual(shapes["conv2.convs.<flow___to___host>.lin_src.weight"], (32, 128))
        self.assertEqual(shapes["conv2.convs.<flow___to___host>.lin_dst.weight"], (32, 128))
        self.assertEqual(shapes["flow_encoder.weight"], (32, 99))
        self.assertEqual(shapes["flow_encoder.bias"], (32,))
        self.assertEqual(shapes["graph_proj.weight"], (32, 32))
        self.assertNotIn("graph_proj.bias", shapes)
        self.assertEqual(shapes["norm.weight"], (32,))
        self.assertEqual(shapes["norm.bias"], (32,))
        self.assertEqual(shapes["classifier.weight"], (5, 32))
        self.assertEqual(shapes["classifier.bias"], (5,))
        # G2b adds separate src/dst host convs with the same per-conv shapes
        g2b = make_model("G2b", seed=44)
        shapes2 = {n: tuple(p.shape) for n, p in g2b.named_parameters()}
        self.assertEqual(shapes2["conv1.host_forward_src.lin_src.weight"], (128, 99))
        self.assertEqual(shapes2["conv1.host_forward_dst.lin_src.weight"], (128, 99))
        self.assertEqual(shapes2["conv1.host_reverse_src.lin_dst.weight"], (128, 99))
        self.assertEqual(shapes2["conv1.host_reverse_dst.lin_dst.weight"], (128, 99))
        self.assertEqual(shapes2["conv1.service_forward.lin_src.weight"], (128, 99))
        self.assertEqual(shapes2["conv2.host_forward_src.lin_src.weight"], (32, 128))
        self.assertEqual(shapes2["graph_proj.weight"], (32, 32))
        self.assertEqual(shapes2["flow_encoder.weight"], (32, 99))


# ---------------------------------------------------------------------------
# Integration with the real graph builder (scripts/p2/graph.py, read-only)
# ---------------------------------------------------------------------------
class TestGraphPyIntegration(unittest.TestCase):
    def test_relation_names_match_graph_py(self):
        from scripts.p2 import graph as p2graph

        self.assertEqual(set(p2graph.LEGACY_RELATIONS), set(p2m.G01_EDGE_TYPES))
        self.assertEqual(set(p2graph.ROLE_RELATIONS), set(p2m.G2_EDGE_TYPES))
        self.assertEqual(p2graph.HOST_FEATURE_DIM, 2)
        self.assertEqual(p2graph.SERVICE_FEATURE_DIM, 3)

    def test_micro_graph_from_graph_py_end_to_end(self):
        from scripts.p2 import graph as p2graph

        rows = [dict(f) for f in sg.MICRO_FLOWS]
        flow_x = np.random.RandomState(5).randn(3, 99).astype("float32")
        w = p2graph.build_window_graph(rows, flow_x=flow_x)
        self.assertEqual((w.n_flows, w.n_hosts, w.n_services), (3, 2, 2))
        self.assertEqual(
            p2graph.legacy_edge_counts(w),
            {
                "flow|to|host": 6,
                "host|rev_to|flow": 6,
                "flow|to|service": 3,
                "service|rev_to|flow": 3,
            },
        )
        self.assertEqual(
            p2graph.role_edge_counts(w),
            {
                "flow|to_src_host|host": 3,
                "host|rev_to_src_host|flow": 3,
                "flow|to_dst_host|host": 3,
                "host|rev_to_dst_host|flow": 3,
                "flow|to_service|service": 3,
                "service|rev_to_service|flow": 3,
            },
        )
        # graph.py role arrays must match our independent synthetic graph
        sg_micro = sg.micro_graph(seed=5)
        self.assertEqual(w.src_idx.tolist(), sg_micro.src_idx.tolist())
        self.assertEqual(w.dst_idx.tolist(), sg_micro.dst_idx.tolist())
        self.assertEqual(w.svc_idx.tolist(), sg_micro.svc_idx.tolist())
        self.assertEqual([str(h) for h in w.hosts], sg_micro.hosts)
        self.assertEqual([str(s) for s in w.services], sg_micro.services)
        for v in ALL_VARIANTS:
            with self.subTest(variant=v):
                mode = "roles" if v.startswith("G2") else "legacy"
                x, e, y = p2graph.to_torch_dict(w, mode=mode)
                m = make_model(v, seed=46)
                m.eval()
                with torch.no_grad():
                    out = m(x, e)
                    dbg = m(x, e, debug=True)
                self.assertEqual(tuple(out.shape), (3, 5))
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.equal(out, dbg["logits"]))
                # compare with our synthetic graph with the same flow_x
                sg_same = sg.build_graph(sg.MICRO_FLOWS, flow_x=torch.from_numpy(flow_x))
                with torch.no_grad():
                    out_sg = m(sg_same.x_dict, sg_same.edges(mode))
                assert_logits_close(
                    self,
                    out,
                    out_sg,
                    {"atol": 1e-6, "rtol": 1e-5},
                    f"{v} graph.py vs synthetic",
                )

    def test_graph_py_empty_window(self):
        from scripts.p2 import graph as p2graph

        w = p2graph.build_window_graph([], flow_x=np.zeros((0, 99), dtype="float32"))
        self.assertEqual(w.n_flows, 0)
        for v in ("G0", "G1", "G2a"):
            mode = "roles" if v.startswith("G2") else "legacy"
            x, e, y = p2graph.to_torch_dict(w, mode=mode)
            m = make_model(v, seed=47)
            m.eval()
            with torch.no_grad():
                out = m(x, e)
            self.assertEqual(tuple(out.shape), (0, 5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
