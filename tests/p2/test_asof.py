"""M2 as-of / causality tests for the shared label-free history stream.

Run from repo root:
  .venv/bin/python -B -m unittest discover -s tests/p2 -v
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
    FeatureStream, TCOLS, TCOLS_FLOAT, classify_window_state, compute_availability,
    replay_windows, run_stream,
)
from scripts.p2.graph import build_window_graph, graph_fingerprint  # noqa: E402


def make_flows(spec, t0="2024-01-01 10:00:00"):
    """spec: list of (window_offset_min, src, dst, service, port, proto, duration_s[, y])."""
    base = pd.Timestamp(t0)
    rows = []
    for item in spec:
        off, src, dst, svc, port, proto, dur_s = item[:7]
        y = item[7] if len(item) > 7 else 0
        start = base + pd.Timedelta(minutes=off)
        end = start + pd.Timedelta(seconds=dur_s)
        end_floor = end.floor("min")
        avail = end_floor if end > end_floor else end_floor - pd.Timedelta(minutes=1)
        avail = max(avail, start.floor("min"))
        rows.append({
            "row_id": len(rows),
            "flow_start_window": start.floor("min"),
            "avail_window": avail,
            "src": src, "dst": dst, "service": svc, "port": port, "proto": proto,
            "y": y,
        })
    return pd.DataFrame(rows)


def assert_no_history(testcase, rows):
    """First window / reset window: counts=0, windows=0, streak=0, cv=0, last_gap=61."""
    rows = np.atleast_2d(rows)
    for ci, c in enumerate(TCOLS):
        expected = 61.0 if c.endswith("_last_gap") else 0.0
        testcase.assertTrue(np.allclose(rows[:, ci], expected), f"{c}: {rows[:, ci]}")


def grid_from(flows, start=None, end=None):
    lo = flows["flow_start_window"].min() if start is None else pd.Timestamp(start)
    hi = flows["flow_start_window"].max() if end is None else pd.Timestamp(end)
    return list(pd.date_range(lo, hi, freq="1min"))


class TestAsOf(unittest.TestCase):
    def test_read_history_before_update(self):
        flows = make_flows([
            (0, "s0", "d0", "80|6", 80, 6, 1),
            (0, "s0", "d0", "80|6", 80, 6, 1),
            (1, "s0", "d0", "80|6", 80, 6, 1),
        ])
        feats, meta = run_stream(flows, grid_from(flows), session="s", mode="offline")
        idx = TCOLS.index
        assert_no_history(self, feats[:2])
        self.assertTrue(np.allclose(feats[2, idx("ss_prev15_count")], 2.0))
        self.assertTrue(np.allclose(feats[2, idx("ss_prev15_windows")], 1.0))
        self.assertTrue(np.allclose(feats[2, idx("ss_last_gap")], 1.0))
        self.assertTrue(np.allclose(feats[2, idx("ss_streak")], 1.0))
        self.assertTrue(np.allclose(feats[2, idx("ss_prev60_count")], 2.0))
        self.assertTrue(np.allclose(feats[2, idx("sd_prev15_count")], 2.0))
        # Current window is read-only for features then updates state: add a third flow in w=1
        self.assertTrue(np.allclose(feats[2, idx("ds_prev15_extra_sum")], 1.0))
        self.assertEqual(meta.iloc[0]["reset_reason"], "init")
        self.assertEqual(meta.iloc[0]["history_available_steps"], 0)
        self.assertEqual(meta.iloc[1]["history_available_steps"], 1)

    def test_appending_future_does_not_change_past(self):
        rng = np.random.default_rng(7)
        spec = []
        for w in range(12):
            for _ in range(8):
                spec.append((w, f"s{int(rng.integers(0,3))}", f"d{int(rng.integers(0,2))}",
                             f"svc{int(rng.integers(0,2))}", 80 + int(rng.integers(0,2)), 6,
                             int(rng.integers(0, 40))))
        flows = make_flows(spec)
        flows["port"] = flows["port"].astype(int)
        flows["proto"] = flows["proto"].astype(int)
        grid = grid_from(flows)
        cut = grid[6]
        flows_past = flows[flows["flow_start_window"] <= cut].copy()
        for mode in ("offline", "online"):
            full, _ = run_stream(flows, grid, session="s", mode=mode)
            past, _ = run_stream(flows_past, grid[:7], session="s", mode=mode)
            if mode == "offline":
                sel = np.ones(len(flows_past), dtype=bool)
            else:
                sel = (flows_past["avail_window"] <= cut).to_numpy()
            ids = flows_past.loc[sel, "row_id"].to_numpy()
            past_by_id = {int(rid): past[i] for i, rid in enumerate(flows_past["row_id"])}
            got = np.stack([past_by_id[int(rid)] for rid in ids])
            self.assertTrue(np.isfinite(full[ids]).all())
            np.testing.assert_array_equal(full[ids], got)
        # Graphs for the first 7 windows are unchanged when future windows are appended.
        for w in grid[:7]:
            a = build_window_graph(flows[flows["flow_start_window"] == w], window_start=w,
                                   y=flows.loc[flows["flow_start_window"] == w, "y"].to_numpy())
            b = build_window_graph(flows_past[flows_past["flow_start_window"] == w], window_start=w,
                                   y=flows_past.loc[flows_past["flow_start_window"] == w, "y"].to_numpy())
            self.assertEqual(graph_fingerprint(a), graph_fingerprint(b))

    def test_cross_boundary_flow_no_lookahead(self):
        # Flow X starts 10:01, ends 10:04:01 -> becomes visible at 10:04.
        # One anchor flow per window keeps the grid explicit.
        spec = [(0, "a", "b", "80|6", 80, 6, 1)]
        for w in (1, 2, 3, 4):
            spec.append((w, "a", "b", "80|6", 80, 6, 1))
        spec.append((1, "x", "y", "443|6", 443, 6, 181))  # crosses 3 minute boundaries
        flows = make_flows(spec)
        grid = grid_from(flows)
        x = flows.index[flows["src"] == "x"][0]
        self.assertEqual(flows.at[x, "avail_window"], pd.Timestamp("2024-01-01 10:04:00"))
        end, avail, valid = compute_availability(
            pd.Series([pd.Timestamp("2024-01-01 10:01:00")]), pd.Series([181_000_000]))
        self.assertEqual(avail.iloc[0], pd.Timestamp("2024-01-01 10:04:00"))
        self.assertTrue(bool(valid.iloc[0]))
        # Offline: backfilled into start window 10:01 and not available at its cutoff.
        self.assertGreater(end.iloc[0], flows.at[x, "flow_start_window"] + pd.Timedelta(minutes=1))
        # Online truncated before completion: X must not be visible at all.
        online_before, meta_before = run_stream(flows, grid[:3], session="s", mode="online")
        self.assertTrue(np.isnan(online_before[x]).all())
        online_full, meta_full = run_stream(flows, grid, session="s", mode="online")
        self.assertTrue(np.isfinite(online_full[x]).all())
        # Removing X must not change any earlier online window output.
        flows_no_x = flows[flows["src"] != "x"].reset_index(drop=True)
        flows_no_x["row_id"] = np.arange(len(flows_no_x))
        no_x_before, _ = run_stream(flows_no_x, grid[:3], session="s", mode="online")
        # map by key instead of row_id
        keep = flows[flows["src"] != "x"]
        np.testing.assert_array_equal(online_before[keep["row_id"].to_numpy()], no_x_before)
        # Window 10:01 online has no X contribution (visible count is only the anchor).
        self.assertEqual(int(meta_before.iloc[1]["n_visible"]), 1)
        # In full online output, X's history at 10:04 must not include itself.
        self.assertAlmostEqual(float(online_full[x, TCOLS.index("ss_prev15_count")]), 0.0)

    def test_first_and_empty_window(self):
        flows = make_flows([
            (0, "s0", "d0", "80|6", 80, 6, 1),
            (0, "s0", "d0", "80|6", 80, 6, 1),
            (2, "s0", "d0", "80|6", 80, 6, 1),
        ])
        grid = grid_from(flows)
        feats, meta = run_stream(flows, grid, session="s", mode="offline")
        idx = TCOLS.index
        # first window
        assert_no_history(self, feats[:2])
        self.assertEqual(int(meta.iloc[0]["n_visible"]), 2)
        # empty middle window is still processed by the grid clock
        self.assertEqual(int(meta.iloc[1]["n_visible"]), 0)
        self.assertFalse(bool(meta.iloc[1]["reset"]))
        self.assertEqual(int(meta.iloc[1]["history_available_steps"]), 1)
        # window after empty: gap 2, streak reset, history counts retained
        self.assertAlmostEqual(float(feats[2, idx("ss_prev15_count")]), 2.0)
        self.assertAlmostEqual(float(feats[2, idx("ss_prev15_windows")]), 1.0)
        self.assertAlmostEqual(float(feats[2, idx("ss_last_gap")]), 2.0)
        self.assertAlmostEqual(float(feats[2, idx("ss_streak")]), 0.0)
        self.assertEqual(classify_window_state(0, 0), "empty")
        self.assertEqual(classify_window_state(0, 2), "pending_only")
        self.assertEqual(classify_window_state(3, 0), "nonempty")
        self.assertEqual(classify_window_state(3, 2, 1), "error")

    def test_pending_only_window(self):
        # Flow starts 10:00:20, ends 10:03:20; online visibility window = 10:03.
        flows = make_flows([(0, "s", "d", "80|6", 80, 6, 180)])
        flows.loc[0, "flow_start_window"] = pd.Timestamp("2024-01-01 10:00:00")
        flows.loc[0, "avail_window"] = pd.Timestamp("2024-01-01 10:03:00")
        grid = [pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=i) for i in range(4)]
        feats, meta = run_stream(flows, grid, session="s", mode="online")
        self.assertEqual(meta["n_visible"].tolist(), [0, 0, 0, 1])
        self.assertEqual(meta["history_available_steps"].tolist(), [0, 1, 2, 3])
        # State helper: prior windows are pending_only, completion window nonempty
        states = [classify_window_state(int(v), 1 if i < 3 else 0)
                  for i, v in enumerate(meta["n_visible"])]
        self.assertEqual(states, ["pending_only", "pending_only", "pending_only", "nonempty"])
        self.assertTrue(np.isfinite(feats[0]).all())

    def test_availability_boundaries_and_no_backfill(self):
        starts = pd.Series(pd.to_datetime([
            "2024-01-01 10:00:20",  # ends exactly at 10:01:00 -> window 10:00 (cutoff inclusive)
            "2024-01-01 10:00:20",  # ends 10:01:01 -> window 10:01
            "2024-01-01 10:00:00",  # zero duration at minute boundary -> clamped to start window 10:00
            "2024-01-01 10:00:30",  # ends 10:00:50 -> window 10:00
        ]))
        durs = pd.Series([40_000_000, 41_000_000, 0, 20_000_000])  # microseconds
        end, avail, valid = compute_availability(starts, durs)
        self.assertTrue(valid.all())
        self.assertEqual([str(x) for x in avail.tolist()], [
            "2024-01-01 10:00:00", "2024-01-01 10:01:00",
            "2024-01-01 10:00:00", "2024-01-01 10:00:00",
        ])
        start_win = starts.dt.floor("min")
        backfill = end > (start_win + pd.Timedelta(minutes=1))
        self.assertEqual(backfill.tolist(), [False, True, False, False])
        # A flow with end 10:04:01 must not appear in 10:01-10:03 online windows and
        # offline features of its start window are exactly those that would be
        # computed without it when it is excluded from that window in online mode.
        spec = [(0, "a", "b", "80|6", 80, 6, 1), (1, "a", "b", "80|6", 80, 6, 1),
                (1, "x", "y", "443|6", 443, 6, 181)]
        flows = make_flows(spec)
        grid = [pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=i) for i in range(5)]
        _, meta = run_stream(flows, grid, session="s", mode="online")
        # online visibility counts: 10:00 1, 10:01 1 (anchor only), 10:02 0, 10:03 0, 10:04 1
        self.assertEqual(meta["n_visible"].tolist(), [1, 1, 0, 0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
