"""M2/G0-G2 graph builder tests: explicit endpoint roles, no cached edge-order guess."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.graph import (  # noqa: E402
    build_window_graph, graph_fingerprint, legacy_edge_counts, role_edge_counts,
    to_heterodata, to_torch_dict,
)


def micro_flows():
    # Guide sec.7.3: A->B, B->A, A->A; first two same service, third another.
    return pd.DataFrame([
        {"record": 1, "src": "A", "dst": "B", "port": 80, "proto": 6, "y": 0},
        {"record": 2, "src": "B", "dst": "A", "port": 80, "proto": 6, "y": 0},
        {"record": 3, "src": "A", "dst": "A", "port": 443, "proto": 6, "y": 1},
    ])


class TestGraph(unittest.TestCase):
    def test_micro_graph_roles_and_counts(self):
        g = build_window_graph(micro_flows(), window_start="2024-01-01 10:00:00",
                               session="s", split="train")
        self.assertEqual((g.n_flows, g.n_hosts, g.n_services), (3, 2, 2))
        self.assertEqual(g.hosts.tolist(), ["A", "B"])
        self.assertEqual(g.services.tolist(), ["443|6", "80|6"])
        # Roles from raw endpoints, not from edge order.
        # flow 0 A->B, flow 1 B->A, flow 2 A->A
        self.assertEqual(g.src_idx.tolist(), [0, 1, 0])
        self.assertEqual(g.dst_idx.tolist(), [1, 0, 0])
        self.assertEqual(g.svc_idx.tolist(), [1, 1, 0])
        # A->A keeps both roles: 4 A incidences (src flow0, dst flow1, src+dst flow2), B 2.
        np.testing.assert_allclose(g.host_x[:, 1], [4.0, 2.0])
        np.testing.assert_allclose(g.host_x[:, 0], np.log1p([4.0, 2.0]), rtol=1e-6)
        # service 443|6 degree 1, 80|6 degree 2
        np.testing.assert_allclose(g.service_x[:, 0], np.log1p([443.0, 80.0]), rtol=1e-6)
        np.testing.assert_allclose(g.service_x[:, 1], [6.0, 6.0])
        np.testing.assert_allclose(g.service_x[:, 2], np.log1p([1.0, 2.0]), rtol=1e-6)
        # G0 shared host relation: 6 forward edges (2 per flow), 6 reverse; service 3/3.
        legacy = g.edge_index_dict("legacy")
        self.assertEqual(legacy[("flow", "to", "host")].shape, (2, 6))
        self.assertEqual(legacy[("host", "rev_to", "flow")].shape, (2, 6))
        self.assertEqual(legacy[("flow", "to", "service")].shape, (2, 3))
        self.assertEqual(legacy[("service", "rev_to", "flow")].shape, (2, 3))
        # reverse is the exact transpose of forward, added once
        for fwd, rev in [
            (("flow", "to", "host"), ("host", "rev_to", "flow")),
            (("flow", "to", "service"), ("service", "rev_to", "flow")),
        ]:
            np.testing.assert_array_equal(legacy[rev], legacy[fwd][::-1])
        # G2 role relations: source, destination, service each 3 forward + 3 reverse.
        roles = g.edge_index_dict("roles")
        for k in [("flow", "to_src_host", "host"), ("host", "rev_to_src_host", "flow"),
                  ("flow", "to_dst_host", "host"), ("host", "rev_to_dst_host", "flow"),
                  ("flow", "to_service", "service"), ("service", "rev_to_service", "flow")]:
            self.assertEqual(roles[k].shape, (2, 3), k)
        # A->A appears in both source and destination role edges for flow 2.
        src_edges = roles[("flow", "to_src_host", "host")]
        dst_edges = roles[("flow", "to_dst_host", "host")]
        self.assertIn(2, src_edges[0].tolist())
        self.assertIn(2, dst_edges[0].tolist())
        self.assertEqual(int(src_edges[1][src_edges[0] == 2][0]), 0)
        self.assertEqual(int(dst_edges[1][dst_edges[0] == 2][0]), 0)
        self.assertEqual(legacy_edge_counts(g)[("flow|to|host")], 6)
        self.assertEqual(role_edge_counts(g)[("flow|to_src_host|host")], 3)
        # int64 [2,E]
        for arr in list(legacy.values()) + list(roles.values()):
            self.assertEqual(arr.dtype, np.int64)
            self.assertEqual(arr.ndim, 2)
            self.assertEqual(arr.shape[0], 2)

    def test_roles_follow_endpoints_not_cached_order(self):
        # Reversing the input flow order must swap per-flow roles consistently.
        f = micro_flows()
        g1 = build_window_graph(f, window_start="2024-01-01 10:00:00")
        g2 = build_window_graph(f.iloc[::-1].reset_index(drop=True), window_start="2024-01-01 10:00:00")
        # hosts sorted same; per-flow roles reverse with input
        self.assertEqual(g1.hosts.tolist(), g2.hosts.tolist())
        np.testing.assert_array_equal(g1.src_idx[::-1], g2.src_idx)
        np.testing.assert_array_equal(g1.dst_idx[::-1], g2.dst_idx)
        # The A->A flow still has both roles in both orders.
        for g in (g1, g2):
            rows = np.where((g.src_idx == g.dst_idx))[0]
            self.assertEqual(len(rows), 1)

    def test_label_independence(self):
        f = micro_flows()
        f2 = f.copy()
        f2["y"] = [1, 2, 3]
        ga = build_window_graph(f, window_start="2024-01-01 10:00:00", y=f["y"].to_numpy())
        gb = build_window_graph(f2, window_start="2024-01-01 10:00:00", y=f2["y"].to_numpy())
        self.assertEqual(graph_fingerprint(ga), graph_fingerprint(gb))
        self.assertNotEqual(graph_fingerprint(ga, include_y=True),
                            graph_fingerprint(gb, include_y=True))
        np.testing.assert_array_equal(ga.edge_index_dict("legacy")[("flow", "to", "host")],
                                      gb.edge_index_dict("legacy")[("flow", "to", "host")])
        # No label column is required at all.
        f3 = f.drop(columns=["y"])
        gc = build_window_graph(f3, window_start="2024-01-01 10:00:00")
        self.assertEqual(graph_fingerprint(ga), graph_fingerprint(gc))
        self.assertIsNone(gc.flow_y)

    def test_empty_window(self):
        empty = pd.DataFrame(columns=["record", "src", "dst", "port", "proto"])
        g = build_window_graph(empty, window_start="2024-01-01 10:00:00", state="empty")
        self.assertTrue(g.is_empty)
        self.assertEqual((g.n_flows, g.n_hosts, g.n_services), (0, 0, 0))
        self.assertEqual(g.host_x.shape, (0, 2))
        self.assertEqual(g.service_x.shape, (0, 3))
        for k, v in g.edge_index_dict("legacy").items():
            self.assertEqual(v.shape, (2, 0), k)
        for k, v in g.edge_index_dict("roles").items():
            self.assertEqual(v.shape, (2, 0), k)
        self.assertEqual(graph_fingerprint(g), graph_fingerprint(
            build_window_graph(empty, window_start="2024-01-01 10:00:00", state="empty")))

    def test_single_flow_and_self_loop(self):
        f = pd.DataFrame([{"record": 1, "src": "A", "dst": "A", "port": 22, "proto": 6}])
        g = build_window_graph(f, window_start="2024-01-01 10:00:00")
        self.assertEqual((g.n_flows, g.n_hosts, g.n_services), (1, 1, 1))
        np.testing.assert_allclose(g.host_x, [[np.log1p(2.0), 2.0]], rtol=1e-6)
        legacy = g.edge_index_dict("legacy")
        self.assertEqual(legacy[("flow", "to", "host")].shape, (2, 2))
        self.assertEqual(legacy[("host", "rev_to", "flow")].shape, (2, 2))
        roles = g.edge_index_dict("roles")
        self.assertEqual(roles[("flow", "to_src_host", "host")].shape, (2, 1))
        self.assertEqual(roles[("flow", "to_dst_host", "host")].shape, (2, 1))
        # no duplicated reverse edge keys
        self.assertEqual(len(legacy), 4)
        self.assertEqual(len(roles), 6)

    def test_torch_export_shapes(self):
        g = build_window_graph(micro_flows(), window_start="2024-01-01 10:00:00",
                               flow_x=np.zeros((3, 99), dtype=np.float32),
                               temporal=np.zeros((3, 23), dtype=np.float32),
                               y=np.array([0, 0, 1]))
        x, edges, y = to_torch_dict(g, mode="legacy")
        self.assertEqual(tuple(x["flow"].shape), (3, 99))
        self.assertEqual(tuple(x["host"].shape), (2, 2))
        self.assertEqual(tuple(x["service"].shape), (2, 3))
        self.assertEqual(tuple(edges[("flow", "to", "host")].shape), (2, 6))
        self.assertEqual(tuple(y.shape), (3,))
        hd = to_heterodata(g, mode="roles")
        self.assertEqual(tuple(hd["flow"].src_host_idx.shape), (3,))
        self.assertEqual(tuple(hd[("flow", "to_src_host", "host")].edge_index.shape), (2, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
