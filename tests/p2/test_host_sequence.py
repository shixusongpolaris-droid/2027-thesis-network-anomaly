#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 129 streaming history tests (no training; synthetic and local inputs only)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import host_sequence as hs


class TestHistoryBuffer(unittest.TestCase):
    def test_hand_timing_minutes_0_2_3_4(self):
        b = hs.HostHistoryBuffer()
        b.advance({"h": 4}, ["h"])            # t=0: read zeros, write 4
        b.advance({}, ["h"])                  # t=1: read, write 0
        b.advance({"h": 1}, ["h"])            # t=2: read, write 1
        got3 = b.advance({"h": 9}, ["h"])["h"] # t=3: read before writing 9
        got4 = b.advance({"h": 7}, ["h"])["h"] # t=4: read before writing 7
        self.assertEqual(got3[-3:], [4, 0, 1])
        self.assertEqual(got4[-4:], [4, 0, 1, 9])
        # changing t=3 does not change the t=3 read, but changes t=4
        b2 = hs.HostHistoryBuffer()
        b2.advance({"h": 4}, ["h"]); b2.advance({}, ["h"]); b2.advance({"h": 1}, ["h"])
        got3b = b2.advance({"h": 99}, ["h"])["h"]
        got4b = b2.advance({"h": 7}, ["h"])["h"]
        self.assertEqual(got3b[-3:], [4, 0, 1])
        self.assertEqual(got4b[-4:], [4, 0, 1, 99])

    def test_t60_visible_t61_dropped(self):
        b = hs.HostHistoryBuffer()
        b.advance({"h": 4}, ["h"])  # t=0
        for _ in range(1, 60):
            b.advance({}, ["h"])    # t=1..59
        h60 = b.history("h")
        self.assertEqual(h60[0], 4)
        self.assertEqual(h60[1:], [0] * 59)
        b.advance({}, ["h"])        # t=60
        h61 = b.history("h")
        self.assertEqual(h61, [0] * 60)

    def test_empty_window_advances_time(self):
        b = hs.HostHistoryBuffer()
        b.advance({"h": 5}, ["h"])
        b.advance({}, [])  # empty minute: no observation, time still advances
        self.assertEqual(b.history("h")[-2:], [5, 0])

    def test_segment_reset_clears_same_host(self):
        b1 = hs.HostHistoryBuffer(); b1.advance({"same": 7}, ["same"])
        b2 = hs.HostHistoryBuffer()  # a new segment uses fresh state
        got = b2.advance({"same": 1}, ["same"])["same"]
        self.assertEqual(got, [0] * 60)

    def test_observed_missing_minute_is_zero_and_new_host_left_padded(self):
        b = hs.HostHistoryBuffer()
        b.advance({"a": 3}, ["a"])
        got = b.advance({"b": 2}, ["a", "b"])
        self.assertEqual(got["a"][-1], 3)
        self.assertEqual(got["b"], [0] * 60)
        self.assertEqual(b.history("a")[-2:], [3, 0])
        self.assertEqual(b.history("b")[-2:], [0, 2])


def _toy():
    # two independent segments, one target window each; host names are synthetic
    grid = pd.DataFrame({
        "window_key": ["A|0", "A|1", "A|2", "A|3", "B|0", "B|1"],
        "session": ["A"] * 4 + ["B"] * 2,
        "fold": ["fold_a"] * 4 + ["fold_b"] * 2,
        "window_start": ["2020-01-01 00:00", "2020-01-01 00:01", "2020-01-01 00:02",
                         "2020-01-01 00:03", "2020-01-01 01:00", "2020-01-01 01:01"],
        "segment_id": [0, 0, 0, 0, 1, 1],
        "seg_index": [0, 1, 2, 3, 0, 1],
        "seg_len": [4, 4, 4, 4, 2, 2],
        "is_target": [False, False, False, True, False, True],
        "observed": [True, True, True, True, True, True],
        "empty_window": [False] * 6,
        "n_obs": [1, 2, 0, 3, 1, 2],
    })
    pairs = pd.DataFrame({
        "segment_id": [0, 0, 0, 0, 0, 1, 1],
        "seg_index": [0, 1, 1, 3, 3, 0, 1],
        "window_key": ["A|0", "A|1", "A|1", "A|3", "A|3", "B|0", "B|1"],
        "session": ["A", "A", "A", "A", "A", "B", "B"],
        "fold": ["fold_a", "fold_a", "fold_a", "fold_a", "fold_a", "fold_b", "fold_b"],
        "host": ["h1", "h1", "h2", "h1", "h2", "h1", "h1"],
        "n_obs": [1, 1, 1, 2, 1, 1, 2],
        "is_target": [False, False, False, True, True, False, True],
    })
    return grid, pairs


class TestReplay(unittest.TestCase):
    def test_row_order_left_padding_and_segment_reset(self):
        grid, pairs = _toy()
        rep = hs.replay_histories(grid, pairs)
        # target rows: (seg 0, idx 3, h1) then (seg 0, idx 3, h2), (seg 1, idx 1, h1)
        self.assertEqual(len(rep["raw"]), 3)
        self.assertEqual(rep["raw"][0, -4:].tolist(), [0, 1, 1, 0])  # h1: minutes -1,0,1,2 (current t=3 excluded)
        self.assertEqual(rep["raw"][1, -4:].tolist(), [0, 0, 1, 0])  # h2: minute1 only; current t=3 excluded
        self.assertEqual(rep["raw"][2, -2:].tolist(), [0, 1])        # segment 1 reset, h1 minute0
        self.assertTrue((rep["raw"][:2, :-4] == 0).all())
        self.assertTrue((rep["raw"][2, :-2] == 0).all())

    def test_shuffle_grid_and_pairs_gives_same_histories(self):
        grid, pairs = _toy()
        base = hs.replay_histories(grid, pairs)
        g2 = grid.sample(frac=1.0, random_state=5).reset_index(drop=True)
        p2 = pairs.sample(frac=1.0, random_state=6).reset_index(drop=True)
        got = hs.replay_histories(g2, p2)
        np.testing.assert_array_equal(base["raw"], got["raw"])
        self.assertEqual(base["lookup"], got["lookup"])

    def test_stable_host_key_not_local_row_index(self):
        grid, pairs = _toy()
        # Reverse the pair row order within windows; host-key histories must stay
        # attached to the stable host, not to a local row position.
        p2 = pairs.sort_values(["window_key", "host"], ascending=[True, False]).reset_index(drop=True)
        a = hs.replay_histories(grid, pairs)
        b = hs.replay_histories(grid, p2)
        np.testing.assert_array_equal(a["raw"], b["raw"])
        self.assertEqual(a["lookup"], b["lookup"])

    def test_target_order_tamper_rejected(self):
        grid, pairs = _toy()
        rep = hs.replay_histories(grid, pairs)
        row = rep["target_rows"].copy()
        row.iloc[[0, 1]] = row.iloc[[1, 0]].to_numpy()
        with self.assertRaises(RuntimeError):
            hs.validate_target_order(row, pairs)

if __name__ == "__main__":
    unittest.main(verbosity=2)
