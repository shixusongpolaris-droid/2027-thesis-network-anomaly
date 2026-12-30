#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic state-semantics tests for the M4-B §6.2 host-memory design.

Run:
    .venv/bin/python -B tests/p2/test_m4b_temporal.py -v

These tests exercise only the minimal numpy read/write/reset/expiry contract in
``results/p2/m4b_20261230_1930/temporal/host_memory.py`` on synthetic sequences.
They do NOT train a GRU, do NOT instantiate G1/GAT, and do NOT show any model
benefit.  Passing them only shows that the state semantics match the design.
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "results/p2/m4b_20261230_1930/temporal/host_memory.py"


def _load_module():
    if not MODULE_PATH.exists():
        raise FileNotFoundError(f"missing temporal state module: {MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("m4b_host_memory", str(MODULE_PATH))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


HM = _load_module()
GruCell = HM.GruCell
HostGRUMemory = HM.HostGRUMemory
SyntheticScorer = HM.SyntheticScorer
replay_sequence = HM.replay_sequence

H = 32


def vec(seed: int, n: int = H) -> np.ndarray:
    return np.random.RandomState(seed).uniform(-1.0, 1.0, size=n)


def make_memory(expiry: int = 60, seed: int = 0, hidden_dim: int = H) -> HostGRUMemory:
    return HostGRUMemory(hidden_dim=hidden_dim, expiry_windows=expiry, cell=GruCell(hidden_dim, hidden_dim, seed))


def flow(host: str, repr_: np.ndarray, **extra):
    d = {"host": host, "repr": repr_}
    d.update(extra)
    return d


def window(index: int, key: str, flows, is_target: bool = False, **extra):
    d = {"index": index, "key": key, "flows": list(flows), "is_target": is_target}
    d.update(extra)
    return d


def segment(segment_id: int, fold: str, windows):
    return {"segment_id": segment_id, "fold": fold, "windows": list(windows)}


class M4BTemporalStateTests(unittest.TestCase):
    # ------------------------------------------------------------------ 1
    def test_read_before_update_and_zero_init(self):
        """Fresh state reads zero; same-window flows cannot read a same-window write."""
        cell = GruCell(H, H, 0)
        mem = HostGRUMemory(H, 60, cell=cell)
        r0, r1, r2 = vec(1), vec(2), vec(3)
        seq = [
            segment(
                0,
                "fold_a",
                [window(0, "w0", [flow("A", r0), flow("A", r1), flow("B", r2)], is_target=True)],
            )
        ]
        out = replay_sequence(seq, mem, scorer=SyntheticScorer(H, seed=7))
        # all three flows of window 0 read zero state (no prior window)
        self.assertTrue(np.array_equal(out["read_states"]["w0"], np.zeros((3, H))))
        # exactly one update per host, using the mean of A's two representations
        self.assertEqual(out["update_counts"]["w0"], 2)
        self.assertEqual(mem.updates_total, 2)
        expected_a = cell.forward(np.mean(np.stack([r0, r1], axis=0), axis=0), np.zeros(H))
        expected_b = cell.forward(r2, np.zeros(H))
        np.testing.assert_allclose(out["final_state"]["A"], expected_a, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["final_state"]["B"], expected_b, rtol=0, atol=1e-12)
        # even if a caller reads at the same window after the update, it is blocked
        same_window = mem.read(["A", "B"], 0)
        self.assertTrue(np.array_equal(same_window, np.zeros((2, H))))
        self.assertGreaterEqual(mem.blocked_same_window_reads, 2)
        # next natural minute can read the state written in window 0
        next_window = mem.read(["A", "B"], 1)
        np.testing.assert_allclose(next_window, np.stack([expected_a, expected_b], axis=0), rtol=0, atol=1e-12)

    # ------------------------------------------------------------------ 2
    def test_future_windows_do_not_change_current_output(self):
        """Changing later windows must not alter read state or outputs at an earlier target."""
        cell = GruCell(H, H, 0)
        scorer = SyntheticScorer(H, seed=11)
        base_windows = [
            window(0, "w0", [flow("A", vec(10)), flow("B", vec(11))]),
            window(1, "w1", [flow("A", vec(12)), flow("C", vec(13))]),
            window(2, "w2", [flow("A", vec(14)), flow("B", vec(15))], is_target=True),
        ]
        future_a = [
            window(3, "w3", [flow("A", vec(90)), flow("B", vec(91))]),
            window(4, "w4", [flow("C", vec(92)), flow("D", vec(93))], is_target=True),
        ]
        future_b = [
            window(3, "w3", [flow("A", vec(200)), flow("D", vec(201)), flow("E", vec(202))], is_target=True),
            window(4, "w4", [flow("A", vec(203)), flow("B", vec(204))]),
            window(5, "w5", [flow("A", vec(205))]),
        ]
        full = replay_sequence([segment(0, "fold_a", base_windows + future_a)], make_memory(), scorer=scorer)
        altered = replay_sequence([segment(0, "fold_a", base_windows + future_b)], make_memory(), scorer=scorer)
        truncated = replay_sequence([segment(0, "fold_a", base_windows)], make_memory(), scorer=scorer)
        for name, other in (("altered_future", altered), ("truncated_future", truncated)):
            with self.subTest(variant=name):
                np.testing.assert_array_equal(full["read_states"]["w2"], other["read_states"]["w2"])
                np.testing.assert_array_equal(full["outputs"]["w2"], other["outputs"]["w2"])
        # read state at w2 must reflect only windows 0 and 1
        cell_check = GruCell(H, H, 0)
        mem = HostGRUMemory(H, 60, cell=cell_check)
        mem.update_window(0, {"A": [vec(10)], "B": [vec(11)]})
        mem.update_window(1, {"A": [vec(12)], "C": [vec(13)]})
        np.testing.assert_allclose(
            full["read_states"]["w2"], mem.read(["A", "B"], 2), rtol=0, atol=1e-12
        )

    # ------------------------------------------------------------------ 3
    def test_local_index_renumbering_does_not_cross_hosts(self):
        """Memory is keyed by stable source host, not per-window local node index."""
        cell = GruCell(H, H, 0)
        a0, b0, a1, b1 = vec(20), vec(21), vec(22), vec(23)
        # Local positions swap between windows: if code indexed by local int,
        # A in window 1 (local 1) would read B's state and vice versa.
        seq = [
            segment(
                0,
                "fold_a",
                [
                    window(0, "w0", [flow("A", a0, local_index=0), flow("B", b0, local_index=1)]),
                    window(1, "w1", [flow("A", a1, local_index=1), flow("B", b1, local_index=0)], is_target=True),
                ],
            )
        ]
        out = replay_sequence(seq, make_memory(), scorer=SyntheticScorer(H, seed=13))
        expected_a0 = cell.forward(a0, np.zeros(H))
        expected_b0 = cell.forward(b0, np.zeros(H))
        self.assertEqual(out["read_states"]["w1"].shape, (2, H))
        # w1 flow order is [A, B]; A reads A's previous state, B reads B's.
        np.testing.assert_allclose(out["read_states"]["w1"][0], expected_a0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["read_states"]["w1"][1], expected_b0, rtol=0, atol=1e-12)
        self.assertFalse(np.allclose(out["read_states"]["w1"][0], expected_b0))
        # Final states are updated per stable host after w1, never merged across hosts.
        expected_a1 = cell.forward(a1, expected_a0)
        expected_b1 = cell.forward(b1, expected_b0)
        np.testing.assert_allclose(out["final_state"]["A"], expected_a1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["final_state"]["B"], expected_b1, rtol=0, atol=1e-12)

    # ------------------------------------------------------------------ 4
    def test_same_host_across_fold_and_segment_cold_starts(self):
        """The same host name must read zero at a fold or continuous-segment boundary."""
        cell = GruCell(H, H, 0)
        a0, a1, a2 = vec(30), vec(31), vec(32)
        seq = [
            segment(0, "fold_a", [window(0, "seg0_w0", [flow("192.168.10.5", a0)])]),
            # fold change with the same host name -> cold start
            segment(1, "fold_b", [window(0, "seg1_w0", [flow("192.168.10.5", a1)], is_target=True)]),
            # same fold, new continuous segment -> also cold start
            segment(2, "fold_b", [window(0, "seg2_w0", [flow("192.168.10.5", a2)], is_target=True)]),
        ]
        mem = make_memory()
        out = replay_sequence(seq, mem)
        self.assertTrue(np.array_equal(out["read_states"]["seg1_w0"], np.zeros((1, H))))
        self.assertTrue(np.array_equal(out["read_states"]["seg2_w0"], np.zeros((1, H))))
        # State at fold_b has no contribution from fold_a's write.
        expected_seg1 = cell.forward(a1, np.zeros(H))
        expected_seg2 = cell.forward(a2, np.zeros(H))
        np.testing.assert_allclose(mem.state_snapshot()["192.168.10.5"], expected_seg2, rtol=0, atol=1e-12)
        out_two = replay_sequence([seq[0], seq[1]], make_memory())
        np.testing.assert_allclose(
            out_two["final_state"]["192.168.10.5"], expected_seg1, rtol=0, atol=1e-12
        )
        self.assertIn("segment:0", mem.reset_reasons)
        self.assertIn("segment:1", mem.reset_reasons)
        self.assertIn("segment:2", mem.reset_reasons)
        # An explicit reset also clears state and last-write clock.
        mem.reset("fold_switch")
        self.assertEqual(mem.hosts(), [])
        self.assertTrue(np.array_equal(mem.read(["192.168.10.5"], 100), np.zeros((1, H))))
        self.assertIsNone(mem.gap_for("192.168.10.5", 100))

    # ------------------------------------------------------------------ 5
    def test_empty_window_creates_no_fabricated_observations(self):
        """Empty windows advance the clock but write nothing and create no hosts."""
        cell = GruCell(H, H, 0)
        r0, r2 = vec(40), vec(41)
        seq = [
            segment(
                0,
                "fold_a",
                [
                    window(0, "w0", [flow("A", r0)]),
                    window(1, "w1", []),  # empty grid minute
                    window(2, "w2", [flow("A", r2)], is_target=True),
                ],
            )
        ]
        mem = make_memory(expiry=60)
        out = replay_sequence(seq, mem)
        self.assertEqual(out["read_states"]["w1"].shape, (0, H))
        self.assertEqual(out["update_counts"]["w1"], 0)
        self.assertEqual(mem.hosts(), ["A"])
        # Only three host updates happened: A at t=0 and t=2; none for t=1.
        self.assertEqual(mem.updates_total, 2)
        self.assertEqual(len(mem.update_log), 2)
        # At t=2, A still reads the state written at t=0, and the empty minute
        # is counted in the gap (2, not 1), as recorded in the update log.
        s0 = cell.forward(r0, np.zeros(H))
        np.testing.assert_allclose(out["read_states"]["w2"], s0.reshape(1, H), rtol=0, atol=1e-12)
        self.assertEqual(mem.update_log[-1], ("A", 2, 2))
        # With a short expiry, the empty window still counts toward expiry.
        mem_short = make_memory(expiry=1)
        seq_short = [
            segment(
                0,
                "fold_a",
                [window(0, "w0", [flow("A", r0)]), window(1, "w1", []), window(2, "w2", [flow("A", r2)])],
            )
        ]
        out_short = replay_sequence(seq_short, mem_short)
        self.assertTrue(np.array_equal(out_short["read_states"]["w2"], np.zeros((1, H))))
        self.assertGreaterEqual(mem_short.expired_reads, 1)

    # ------------------------------------------------------------------ 6
    def test_offline_sequential_replay_equals_per_window_execution(self):
        """Chronological offline replay and one-window-at-a-time execution agree."""
        scorer = SyntheticScorer(H, seed=17)
        rng = np.random.RandomState(1234)
        segs = []
        for si in range(3):
            wins = []
            for t in range(5):
                if t == 3:
                    flows = []  # include an empty window
                else:
                    flows = [
                        flow(["A", "B", "C"][(si + t + k) % 3], rng.uniform(-1.0, 1.0, size=H))
                        for k in range(2 + (t % 2))
                    ]
                wins.append(window(t if si == 0 else t + 10 * si, f"s{si}_w{t}", flows, is_target=(t % 2 == 0)))
            segs.append(segment(si, "fold_a" if si == 0 else "fold_b", wins))

        offline_mem = make_memory()
        offline = replay_sequence(segs, offline_mem, scorer=scorer)

        online_mem = make_memory()
        online_outputs = {}
        online_reads = {}
        online_counts = {}
        for seg in segs:
            online_mem.reset(reason=f"segment:{seg['segment_id']}")
            for w in seg["windows"]:
                one = replay_sequence(
                    [segment(seg["segment_id"], seg["fold"], [w])],
                    online_mem,
                    scorer=scorer,
                    reset_per_segment=False,
                )
                online_outputs[str(w["key"])] = one["outputs"][str(w["key"])]
                online_reads[str(w["key"])] = one["read_states"][str(w["key"])]
                online_counts[str(w["key"])] = one["update_counts"][str(w["key"])]

        self.assertEqual(set(offline["outputs"]), set(online_outputs))
        self.assertEqual(set(offline["read_states"]), set(online_reads))
        for k in offline["outputs"]:
            np.testing.assert_allclose(offline["outputs"][k], online_outputs[k], rtol=0, atol=1e-12)
            np.testing.assert_allclose(offline["read_states"][k], online_reads[k], rtol=0, atol=1e-12)
            self.assertEqual(offline["update_counts"][k], online_counts[k])
        self.assertEqual(set(offline["final_state"]), set(online_mem.state_snapshot()))
        for h in offline["final_state"]:
            np.testing.assert_allclose(offline["final_state"][h], online_mem.state_snapshot()[h], rtol=0, atol=1e-12)
        self.assertEqual(offline["memory_stats"]["updates_total"], online_mem.updates_total)

    # ------------------------------------------------------------------ 7
    def test_state_expiry_boundary_and_restart_from_zero(self):
        """Gap == expiry is readable; gap > expiry reads zero and restarts from zero."""
        cell = GruCell(H, H, 0)
        r0, r1 = vec(50), vec(51)
        mem = HostGRUMemory(H, 4, cell=cell)
        mem.update_window(0, {"A": [r0]})
        s0 = cell.forward(r0, np.zeros(H))
        np.testing.assert_allclose(mem.read(["A"], 4)[0], s0, rtol=0, atol=1e-12)  # gap 4 allowed
        self.assertEqual(mem.read(["A"], 4).shape, (1, H))
        gaps_before = mem.expired_reads
        expired_read = mem.read(["A"], 5)
        self.assertTrue(np.array_equal(expired_read, np.zeros((1, H))))
        self.assertEqual(mem.expired_reads, gaps_before + 1)
        # Update after expiry must start from zero, not from the stale state.
        mem.update_window(5, {"A": [r1]})
        np.testing.assert_allclose(mem.state_snapshot()["A"], cell.forward(r1, np.zeros(H)), rtol=0, atol=1e-12)
        self.assertFalse(np.allclose(mem.state_snapshot()["A"], cell.forward(r1, s0)))
        self.assertEqual(mem.update_log[-1], ("A", 5, 5))
        # Gap == expiry update uses the prior state (allowed boundary).
        mem2 = HostGRUMemory(H, 4, cell=cell)
        mem2.update_window(0, {"A": [r0]})
        mem2.update_window(4, {"A": [r1]})
        np.testing.assert_allclose(mem2.state_snapshot()["A"], cell.forward(r1, s0), rtol=0, atol=1e-12)

    # ------------------------------------------------------------------ 8
    def test_one_update_per_host_using_mean_and_order_invariance(self):
        """Each host gets exactly one update per window with the mean of its flows."""
        cell = GruCell(H, H, 0)
        r0, r1, r2, r3 = vec(60), vec(61), vec(62), vec(63)
        mem1 = HostGRUMemory(H, 60, cell=cell)
        mem1.update_window(0, {"A": [r0, r1, r2], "B": [r3]})
        expected_a = cell.forward(np.mean(np.stack([r0, r1, r2], axis=0), axis=0), np.zeros(H))
        expected_b = cell.forward(r3, np.zeros(H))
        np.testing.assert_allclose(mem1.state_snapshot()["A"], expected_a, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mem1.state_snapshot()["B"], expected_b, rtol=0, atol=1e-12)
        self.assertEqual(mem1.updates_total, 2)
        self.assertEqual([e[0] for e in mem1.update_log], ["A", "B"])
        # Flow order inside a host does not matter.
        mem2 = HostGRUMemory(H, 60, cell=cell)
        mem2.update_window(0, {"A": [r2, r0, r1], "B": [r3]})
        np.testing.assert_allclose(mem2.state_snapshot()["A"], mem1.state_snapshot()["A"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(mem2.state_snapshot()["B"], mem1.state_snapshot()["B"], rtol=0, atol=1e-12)
        # Second update of the same host in the same window is rejected.
        with self.assertRaises(RuntimeError):
            mem1.update_window(0, {"A": [vec(64)]})
        # Out-of-order (writing an earlier window after a later one) is rejected.
        mem1.update_window(1, {"A": [r3]})
        with self.assertRaises(RuntimeError):
            mem1.update_window(0, {"A": [r0]})

    # ------------------------------------------------------------------ 9
    def test_labels_and_errors_do_not_affect_state(self):
        """Changing labels/predictions/errors (with same observations) leaves memory identical."""
        scorer = SyntheticScorer(H, seed=19)
        base = [
            window(0, "w0", [flow("A", vec(70)), flow("B", vec(71))], label=0, prediction=0, error=0.0),
            window(
                1,
                "w1",
                [flow("A", vec(72), label=2, prediction=0, error=1.0), flow("C", vec(73), label=2, prediction=2, error=0.0)],
                is_target=True,
                label=2,
                prediction=0,
                error=1.0,
            ),
            window(2, "w2", [flow("A", vec(74)), flow("B", vec(75))], is_target=True, label=1, prediction=1, error=0.0),
        ]
        # Same host/flow/timing observations, completely different labels/errors.
        altered = [
            window(0, "w0", [flow("A", vec(70)), flow("B", vec(71))], label=4, prediction=3, error=0.9),
            window(
                1,
                "w1",
                [flow("A", vec(72), label=0, prediction=4, error=0.2), flow("C", vec(73), label=3, prediction=1, error=0.7)],
                is_target=True,
                label=0,
                prediction=4,
                error=0.2,
            ),
            window(2, "w2", [flow("A", vec(74)), flow("B", vec(75))], is_target=True, label=4, prediction=0, error=0.5),
        ]
        a = replay_sequence([segment(0, "fold_a", base)], make_memory(), scorer=scorer)
        b = replay_sequence([segment(0, "fold_a", altered)], make_memory(), scorer=scorer)
        self.assertEqual(set(a["outputs"]), set(b["outputs"]))
        for k in a["outputs"]:
            np.testing.assert_array_equal(a["outputs"][k], b["outputs"][k])
            np.testing.assert_array_equal(a["read_states"][k], b["read_states"][k])
        self.assertEqual(set(a["final_state"]), set(b["final_state"]))
        for h in a["final_state"]:
            np.testing.assert_array_equal(a["final_state"][h], b["final_state"][h])

    # ------------------------------------------------------------------ 10
    def test_gap_logging_counts_empty_windows(self):
        """Gaps are recorded in grid windows and include empty minutes."""
        mem = make_memory(expiry=60)
        mem.update_window(0, {"A": [vec(80)]})  # first appearance: gap None
        # windows 1, 2: empty; no calls to update_window for them
        mem.update_window(3, {"B": [vec(81)]})  # first appearance: gap None
        mem.update_window(5, {"A": [vec(82)]})  # gap 5
        self.assertEqual(mem.update_log, [("A", 0, None), ("B", 3, None), ("A", 5, 5)])
        self.assertEqual(mem.last_gap(), {"A": 5, "B": None})
        # gap_for is measured from the last write (A was written at t=5).
        self.assertEqual(mem.gap_for("A", 6), 1)
        self.assertEqual(mem.gap_for("B", 6), 3)
        self.assertIsNone(mem.gap_for("C", 6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
