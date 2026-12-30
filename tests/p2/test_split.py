"""M2 split / label-invariance tests.

A frozen split may NOT be changed by label edits; label-free features and graphs
must not depend on y.  Legacy-style dominant/label reset is tested only as a
diagnostic counterexample.
"""
from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import (  # noqa: E402
    FeatureStream, TCOLS, run_stream, run_variant_by_session,
)
from scripts.p2.graph import build_window_graph, graph_fingerprint  # noqa: E402


def make_flows(rows):
    out = []
    for i, r in enumerate(rows):
        w, src, dst, svc, port, proto, y = r
        out.append({
            "row_id": i,
            "flow_start_window": pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=w),
            "avail_window": pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=w),
            "src": src, "dst": dst, "service": svc, "port": port, "proto": proto,
            "y": y, "session": "s",
        })
    return pd.DataFrame(out)


def assert_no_history(tc, rows):
    rows = np.atleast_2d(rows)
    for ci, c in enumerate(TCOLS):
        expected = 61.0 if c.endswith("_last_gap") else 0.0
        tc.assertTrue(np.allclose(rows[:, ci], expected), f"{c}: {rows[:, ci]}")


def arr_hash(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class TestSplitAndLabelInvariance(unittest.TestCase):
    def setUp(self):
        # 6 windows, 4 keys; labels mixed
        rng = np.random.default_rng(11)
        rows = []
        for w in range(6):
            for _ in range(6):
                rows.append((w, f"s{int(rng.integers(0,2))}", f"d{int(rng.integers(0,2))}",
                             f"svc{int(rng.integers(0,2))}", 80 + int(rng.integers(0,2)), 6,
                             int(rng.integers(0,5))))
        self.flows = make_flows(rows)
        self.grid = [pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=i) for i in range(6)]
        self.split_map = {w: ("train" if i < 3 else "test") for i, w in enumerate(self.grid)}

    def test_fixed_split_label_change_does_not_change_features(self):
        orig = self.flows.copy()
        perm = self.flows.copy()
        perm["y"] = (perm["y"] + 1) % 5
        # The stream receives only keys, windows and topology (no label column).
        f1, m1 = run_stream(orig, self.grid, session="s", mode="offline",
                            split_by_window=self.split_map)
        f2, m2 = run_stream(perm, self.grid, session="s", mode="offline",
                            split_by_window=self.split_map)
        self.assertEqual(arr_hash(f1), arr_hash(f2))
        self.assertTrue(m1.equals(m2))
        # Graph structure/features are label-independent; y is attached only after build.
        for w in self.grid:
            a = orig[orig["flow_start_window"] == w]
            b = perm[perm["flow_start_window"] == w]
            ga = build_window_graph(a, window_start=w, y=a["y"].to_numpy())
            gb = build_window_graph(b, window_start=w, y=b["y"].to_numpy())
            self.assertEqual(graph_fingerprint(ga), graph_fingerprint(gb))
            self.assertNotEqual(graph_fingerprint(ga, include_y=True),
                                graph_fingerprint(gb, include_y=True))
            self.assertFalse(np.array_equal(ga.flow_y, gb.flow_y))
        # Online variant: still label-free.
        fo1, _ = run_stream(orig, self.grid, session="s", mode="online",
                            split_by_window=self.split_map)
        fo2, _ = run_stream(perm, self.grid, session="s", mode="online",
                            split_by_window=self.split_map)
        np.testing.assert_array_equal(fo1, fo2)

    def test_split_transition_resets_history(self):
        # flows in train last window and test first window, same key
        flows = make_flows([
            (0, "s0", "d0", "80|6", 80, 6, 0),
            (1, "s0", "d0", "80|6", 80, 6, 0),
            (2, "s0", "d0", "80|6", 80, 6, 1),  # first test window
            (3, "s0", "d0", "80|6", 80, 6, 1),
        ])
        grid = [pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=i) for i in range(4)]
        split_map = {grid[0]: "train", grid[1]: "train", grid[2]: "test", grid[3]: "test"}
        feats, meta = run_stream(flows, grid, session="s", mode="offline",
                                 split_by_window=split_map)
        # train window 1 has train history
        self.assertAlmostEqual(float(feats[1, TCOLS.index("ss_prev15_count")]), 1.0)
        # first test window must have zero history after split reset
        assert_no_history(self, feats[2])
        self.assertEqual(meta.iloc[2]["reset_reason"], "split")
        # test window 1 only sees test window 0
        self.assertAlmostEqual(float(feats[3, TCOLS.index("ss_prev15_count")]), 1.0)
        # Same result when a fresh stream starts at the test epoch (segmented == continuous reset).
        fresh, _ = run_stream(flows[flows["flow_start_window"] >= grid[2]],
                              grid[2:], session="s", mode="offline",
                              split_by_window=split_map)
        np.testing.assert_array_equal(feats[(flows["flow_start_window"] >= grid[2]).to_numpy()], fresh)

    def test_legacy_dominant_reset_is_label_dependent(self):
        flows = make_flows([
            (0, "s0", "d0", "80|6", 80, 6, 0),
            (1, "s0", "d0", "80|6", 80, 6, 0),
            (2, "s0", "d0", "80|6", 80, 6, 0),
        ])
        for f in (flows,):
            f["split_start"] = "train"
        grid = [pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=i) for i in range(3)]
        grid_df = pd.DataFrame({
            "session": "s", "window_start": grid, "split": "train",
            "dominant": ["Scan", "BruteForce", "Scan"],
        })
        # label-free: no dominant reset
        f_nl, _ = run_variant_by_session(flows, grid_df, mode="offline",
                                         reset_on_dominant=False, timeout_min=5, sessions=["s"])
        # diagnostic legacy: dominant reset changes with label-derived dominant
        grid_df2 = grid_df.copy()
        grid_df2["dominant"] = ["Scan", "Scan", "Scan"]  # labels changed -> same dominant
        f_lab, _ = run_variant_by_session(flows, grid_df, mode="offline",
                                          reset_on_dominant=True, timeout_min=5, sessions=["s"])
        f_lab2, _ = run_variant_by_session(flows, grid_df2, mode="offline",
                                           reset_on_dominant=True, timeout_min=5, sessions=["s"])
        self.assertEqual(arr_hash(f_nl), arr_hash(
            run_variant_by_session(flows, grid_df2, mode="offline", reset_on_dominant=False,
                                   timeout_min=5, sessions=["s"])[0]))
        self.assertAlmostEqual(float(f_lab[1, TCOLS.index("ss_prev15_count")]), 0.0)
        self.assertGreater(float(f_nl[1, TCOLS.index("ss_prev15_count")]), 0.0)
        self.assertNotEqual(arr_hash(f_lab), arr_hash(f_lab2))
        # legacy labels only changed dominant, not structure; label-free path is identical
        self.assertEqual(f_lab[2, TCOLS.index("ss_prev15_count")], 0.0)
        self.assertAlmostEqual(float(f_lab2[2, TCOLS.index("ss_prev15_count")]), 2.0)

    def test_full_grid_context_vs_selected_only(self):
        # window 0 is unselected normal pre-roll; window 1 is the scored window.
        flows = make_flows([
            (0, "s0", "d0", "80|6", 80, 6, 0),
            (0, "s0", "d0", "80|6", 80, 6, 0),
            (0, "s0", "d0", "80|6", 80, 6, 0),
            (1, "s0", "d0", "80|6", 80, 6, 3),
        ])
        grid_full = [pd.Timestamp("2024-01-01 10:00:00"), pd.Timestamp("2024-01-01 10:01:00")]
        scored_grid = [grid_full[1]]
        split_map = {grid_full[0]: "train", grid_full[1]: "train"}
        full, _ = run_stream(flows, grid_full, session="s", mode="offline",
                             split_by_window=split_map)
        selected = flows[flows["flow_start_window"] == grid_full[1]].copy()
        # selected-only run: flow row_ids are global; grid has only the scored window
        sel_feats, _ = run_stream(selected, scored_grid, session="s", mode="offline",
                                  split_by_window=split_map)
        scored_ids = selected["row_id"].to_numpy()
        assert_no_history(self, sel_feats)
        self.assertAlmostEqual(float(full[scored_ids[0], TCOLS.index("ss_prev15_count")]), 3.0)
        self.assertAlmostEqual(float(full[scored_ids[0], TCOLS.index("ss_prev15_windows")]), 1.0)
        # The scored flow sample itself is unchanged (same row ids); only history context differs.
        np.testing.assert_array_equal(selected["row_id"].to_numpy(), scored_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
