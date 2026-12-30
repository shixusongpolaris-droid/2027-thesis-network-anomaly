"""M2 offline vs streaming alignment and segmented/recovery tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import (  # noqa: E402
    FeatureStream, TCOLS, TCOLS_FLOAT, TCOLS_INT, replay_windows, run_stream,
)

CONFIG = yaml.safe_load((ROOT / "configs/p2/features.yaml").read_text(encoding="utf-8"))
ATOL = float(CONFIG["alignment"]["float_atol"])


def assert_no_history(tc, rows):
    rows = np.atleast_2d(rows)
    for ci, c in enumerate(TCOLS):
        expected = 61.0 if c.endswith("_last_gap") else 0.0
        tc.assertTrue(np.allclose(rows[:, ci], expected), f"{c}: {rows[:, ci]}")


def make_flows(spec, t0="2024-01-01 10:00:00"):
    base = pd.Timestamp(t0)
    rows = []
    for off, src, dst, svc, dur_s in spec:
        start = base + pd.Timedelta(minutes=off)
        end = start + pd.Timedelta(seconds=dur_s)
        ef = end.floor("min")
        avail = ef if end > ef else ef - pd.Timedelta(minutes=1)
        avail = max(avail, start.floor("min"))
        rows.append({
            "row_id": len(rows), "flow_start_window": start.floor("min"),
            "avail_window": avail, "src": src, "dst": dst, "service": svc,
        })
    return pd.DataFrame(rows)


class TestReplay(unittest.TestCase):
    def test_tolerance_pre_registered_in_config(self):
        self.assertEqual(CONFIG["alignment"]["int_columns"], TCOLS_INT)
        self.assertEqual(CONFIG["alignment"]["float_columns"], TCOLS_FLOAT)
        self.assertTrue(CONFIG["alignment"]["int_exact"])
        self.assertGreater(ATOL, 0.0)
        self.assertLessEqual(ATOL, 1e-5)
        self.assertEqual(CONFIG["history"]["read_predict_update"], True)
        self.assertEqual(CONFIG["reset"]["on_label_change"], False)
        self.assertEqual(CONFIG["reset"]["on_dominant_change"], False)

    def _compare(self, a, b, label):
        self.assertEqual(a.shape, b.shape, label)
        self.assertEqual(np.isnan(a).tolist(), np.isnan(b).tolist(), f"{label}: nan pattern")
        finite = ~np.isnan(a)
        if not finite.any():
            return
        for c in TCOLS_INT:
            i = TCOLS.index(c)
            av = a[finite[:, i], i].astype(np.float64)
            bv = b[finite[:, i], i].astype(np.float64)
            np.testing.assert_array_equal(av.astype(np.int64), bv.astype(np.int64),
                                          err_msg=f"{label}/{c} integer mismatch")
        for c in TCOLS_FLOAT:
            i = TCOLS.index(c)
            av = a[finite[:, i], i].astype(np.float64)
            bv = b[finite[:, i], i].astype(np.float64)
            d = np.abs(av - bv)
            self.assertLessEqual(float(d.max()) if d.size else 0.0, ATOL,
                                 f"{label}/{c} float max diff {d.max()} > atol {ATOL}")

    def test_offline_and_streaming_align_by_key(self):
        rng = np.random.default_rng(42)
        spec = []
        for w in range(18):
            if w in (5, 11):  # explicit empty windows
                continue
            for _ in range(7):
                dur = int(rng.integers(0, 70))
                spec.append((w, f"s{int(rng.integers(0,3))}", f"d{int(rng.integers(0,2))}",
                             f"{80 + int(rng.integers(0,2))}|6", dur))
        flows = make_flows(spec)
        grid = list(pd.date_range("2024-01-01 10:00:00", periods=20, freq="1min"))
        split_map = {w: ("train" if i < 10 else "test") for i, w in enumerate(grid)}
        for mode in ("offline", "online"):
            batch, meta_b = run_stream(flows, grid, session="s", mode=mode,
                                       split_by_window=split_map)
            stream, meta_s = replay_windows(flows, grid, session="s", mode=mode,
                                            split_by_window=split_map)
            self._compare(batch, stream, f"{mode} batch-vs-stream")
            self.assertTrue(meta_b.equals(meta_s), f"{mode} meta mismatch")
        # Online: a flow whose availability is after the last grid window is pending (NaN).
        spec2 = spec + [(19, "s9", "d9", "443|6", 600)]
        flows2 = make_flows(spec2)
        on, meta = run_stream(flows2, grid, session="s", mode="online")
        last = flows2.index[-1]
        self.assertTrue(np.isnan(on[last]).all())
        self.assertTrue(np.isfinite(on[flows2.index[:-1]]).all())

    def test_segmented_recovery_equals_continuous(self):
        rng = np.random.default_rng(99)
        spec = []
        # segment 1: windows 0-3; timeout gap >5; segment 2: windows 10-14
        for w in range(4):
            for _ in range(5):
                spec.append((w, f"s{int(rng.integers(0,2))}", "d0", "80|6", 10))
        for w in range(10, 15):
            for _ in range(5):
                spec.append((w, f"s{int(rng.integers(0,2))}", "d0", "80|6", 10))
        flows = make_flows(spec)
        all_windows = list(pd.date_range("2024-01-01 10:00:00", periods=15, freq="1min"))
        # Discontinuous observation: windows 4-9 are absent from the stream (timeout).
        grid = all_windows[:4] + all_windows[10:]
        split_map = {w: "train" for w in all_windows}
        full, meta = run_stream(flows, grid, session="s", mode="offline",
                                split_by_window=split_map)
        # continuous run auto-resets at the >5 min gap (window 10 is meta row 4)
        self.assertEqual(meta.iloc[4]["reset_reason"], "timeout")
        # fresh recovery stream starting at window 10 must equal the post-gap outputs
        flows2 = flows[flows["flow_start_window"] >= all_windows[10]]
        fresh, meta2 = run_stream(flows2, all_windows[10:], session="s", mode="offline",
                                  split_by_window=split_map)
        mask = (flows["flow_start_window"] >= all_windows[10]).to_numpy()
        np.testing.assert_array_equal(full[mask], fresh)
        self.assertEqual(meta2.iloc[0]["reset_reason"], "init")
        # A gap <= 5 min does NOT reset: windows 0-1 then 5-6 equals a continuous run
        # whose empty windows 2-4 are processed explicitly.
        spec3 = []
        for w in (0, 1, 5, 6):
            for _ in range(3):
                spec3.append((w, "s0", "d0", "80|6", 10))
        f3 = make_flows(spec3)
        g3 = list(pd.date_range("2024-01-01 10:00:00", periods=7, freq="1min"))
        no_gap, m_no = run_stream(f3, g3, session="s", mode="offline",
                                  split_by_window={w: "train" for w in g3})
        # replaying only non-empty windows 0,1,5,6 (gap 4 <= timeout 5) continues history
        f3_obs = f3[f3["flow_start_window"].isin([g3[0], g3[1], g3[5], g3[6]])]
        gap_run, m_gap = run_stream(
            f3, [g3[0], g3[1], g3[5], g3[6]], session="s", mode="offline",
            split_by_window={w: "train" for w in g3})
        self.assertFalse(bool(m_gap.iloc[2]["reset"]))
        # features at windows 5/6 equal (gap is visible only through last_gap/prev windows)
        mask56 = (f3["flow_start_window"] >= g3[5]).to_numpy()
        np.testing.assert_array_equal(no_gap[mask56], gap_run[mask56])

    def test_segmented_split_reset_matches_fresh(self):
        flows = make_flows([
            (0, "s0", "d0", "80|6", 10), (1, "s0", "d0", "80|6", 10),
            (2, "s0", "d0", "80|6", 10), (3, "s0", "d0", "80|6", 10),
        ])
        grid = list(pd.date_range("2024-01-01 10:00:00", periods=4, freq="1min"))
        split_map = {grid[0]: "train", grid[1]: "train", grid[2]: "test", grid[3]: "test"}
        feats, meta = run_stream(flows, grid, session="s", mode="offline",
                                 split_by_window=split_map)
        self.assertEqual(meta.iloc[2]["reset_reason"], "split")
        fresh, _ = run_stream(flows[flows["flow_start_window"] >= grid[2]], grid[2:],
                              session="s", mode="offline", split_by_window=split_map)
        mask = (flows["flow_start_window"] >= grid[2]).to_numpy()
        np.testing.assert_array_equal(feats[mask], fresh)

    def test_first_and_empty_windows_align(self):
        flows = make_flows([
            (0, "s0", "d0", "80|6", 10), (0, "s0", "d0", "80|6", 10),
            (2, "s0", "d0", "80|6", 10), (2, "s1", "d1", "443|6", 10),
        ])
        grid = [pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=i) for i in range(4)]
        for mode in ("offline", "online"):
            a, ma = run_stream(flows, grid, session="s", mode=mode)
            b, mb = replay_windows(flows, grid, session="s", mode=mode)
            self._compare(a, b, f"first/empty {mode}")
            self.assertTrue(ma.equals(mb))
            self.assertEqual(int(ma.iloc[1]["n_visible"]), 0)
            assert_no_history(self, a[:2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
