#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic state-semantics tests for the 119 §6 lightweight last-seen replay.

Run:
    .venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v

These tests exercise only the read/write/reset/expiry/clock contract of
``results/p2/m4b_nograph_20261231_0930/temporal/replay_last_seen.py`` on
synthetic sequences.  They do NOT train a GRU, do NOT instantiate G1/GAT, and do
NOT show any model benefit.  Passing them only proves state semantics:

  * gap == 60 readable/valid, gap == 61 expired;
  * read-before-write and same-window update not visible;
  * reset at session/fold/segment boundaries;
  * empty windows advance the clock without fake observations;
  * future perturbations do not change current outputs;
  * stable source-host keys (local index changes do not cross hosts);
  * offline sequential replay equals per-window execution;
  * expired read returns zero and the next write starts from zero.
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "results/p2/m4b_nograph_20261231_0930/temporal/replay_last_seen.py"
EXPIRY = 60


def _load_module():
    if not MODULE_PATH.exists():
        raise FileNotFoundError(f"missing temporal replay module: {MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("m4b_nograph_replay_last_seen", str(MODULE_PATH))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


R = _load_module()
LastSeenMemory = R.LastSeenMemory


def make_scenario(segments: Sequence[Dict[str, Any]], counts: Dict[Tuple[str, str], int] | None = None):
    """Build a synthetic (index, window_hosts, n_obs_map) triple.

    segments: list of dicts with ``segment_id``, optional ``session``/``fold``,
    and ``windows``: list of dicts with ``hosts`` (ordered list), optional
    ``is_target``, ``role``, ``n_obs``, ``counts``.  Extra keys such as
    ``local_index`` are intentionally ignored by the replay: only stable host
    strings are accepted as state keys.
    """
    rows: List[Dict[str, Any]] = []
    window_hosts: Dict[str, List[str]] = {}
    n_obs_map: Dict[Tuple[str, str], int] = {}
    for seg in segments:
        sid = int(seg["segment_id"])
        for t, w in enumerate(seg["windows"]):
            wk = f"seg{sid}_t{t}"
            hosts = [str(h) for h in w.get("hosts", [])]
            per_host = dict(w.get("counts", {h: 1 for h in hosts}))
            n_obs = int(w.get("n_obs", sum(per_host.values())))
            if not hosts:
                role = w.get("role", "empty_pre_first")
            elif w.get("is_target", False):
                role = w.get("role", "target")
            else:
                role = w.get("role", "pre_first_observed")
            rows.append(
                {
                    "grid_row": len(rows),
                    "window_key": wk,
                    "session": str(seg.get("session", f"S{sid}")),
                    "fold": str(seg.get("fold", "fold_a")),
                    "segment_id": sid,
                    "seg_index": t,
                    "window_role": role,
                    "is_target": bool(w.get("is_target", False)),
                    "empty_window": len(hosts) == 0,
                    "n_obs": n_obs,
                    "n_source_hosts": len(hosts),
                    "source_hosts": ";".join(hosts),
                }
            )
            window_hosts[wk] = hosts
            for h in hosts:
                n_obs_map[(wk, h)] = int(per_host.get(h, 1))
            for h, c in per_host.items():
                if h not in hosts:
                    n_obs_map[(wk, h)] = int(c)
    index = pd.DataFrame(rows)
    return index, window_hosts, n_obs_map


def target_read(res: Dict[str, Any], window_key: str, host: str) -> Dict[str, Any]:
    return res["target_reads"][(window_key, host)]


class M4BNoGraphTemporalStateTests(unittest.TestCase):
    # ------------------------------------------------------------------ 1
    def test_gap_60_readable_and_gap_61_expired(self):
        """Exact expiry boundary: gap 60 is readable/valid; gap 61 is expired."""
        # gap == 60: last write at t=0, read at t=60
        mem60 = LastSeenMemory(expiry_windows=EXPIRY)
        mem60.begin_window(0)
        self.assertTrue(np.array_equal(mem60.read(["A"], 0)["state"], np.zeros(1)))
        mem60.update_window(0, ["A"])
        for t in range(1, 61):
            mem60.begin_window(t)
            mem60.read([], t)  # empty windows advance the clock only
        r60 = mem60.read(["A"], 60)
        self.assertTrue(bool(r60["history"][0]))
        self.assertEqual(int(r60["gap"][0]), 60)
        self.assertTrue(bool(r60["valid"][0]))
        self.assertFalse(bool(r60["expired"][0]))
        self.assertEqual(float(r60["state"][0]), 1.0)  # last_seen+1 placeholder
        mem60.update_window(60, ["A"])
        entry60 = mem60.update_log[-1]
        self.assertFalse(entry60["from_zero"])
        self.assertEqual(entry60["prior_gap"], 60)
        self.assertEqual(entry60["prior_state"], 1.0)

        # gap == 61: same setup, read at t=61
        mem61 = LastSeenMemory(expiry_windows=EXPIRY)
        mem61.begin_window(0)
        mem61.read(["A"], 0)
        mem61.update_window(0, ["A"])
        for t in range(1, 62):
            mem61.begin_window(t)
            if t == 61:
                r61 = mem61.read(["A"], 61)
            else:
                mem61.read([], t)
        self.assertTrue(bool(r61["history"][0]))
        self.assertEqual(int(r61["gap"][0]), 61)
        self.assertFalse(bool(r61["valid"][0]))
        self.assertTrue(bool(r61["expired"][0]))
        self.assertEqual(float(r61["state"][0]), 0.0)

    # ------------------------------------------------------------------ 2
    def test_read_before_write_and_same_window_update_not_visible(self):
        """A window cannot read its own write; reads must precede updates."""
        mem = LastSeenMemory(expiry_windows=EXPIRY)
        mem.begin_window(0)
        r0 = mem.read(["A", "B"], 0)
        self.assertTrue(np.array_equal(r0["history"], np.zeros(2, dtype=bool)))
        self.assertTrue(np.array_equal(r0["state"], np.zeros(2)))
        mem.update_window(0, ["A", "B"])
        # Reading the same window after its update must return zero (gap 0 blocked)
        r_same = mem.read(["A", "B"], 0)
        self.assertTrue(np.array_equal(r_same["history"], np.zeros(2, dtype=bool)))
        self.assertTrue(np.array_equal(r_same["state"], np.zeros(2)))
        self.assertEqual(mem.blocked_same_window_reads, 2)
        # The next grid minute can read the state written at t=0
        mem.begin_window(1)
        r1 = mem.read(["A", "B"], 1)
        self.assertTrue(np.array_equal(r1["history"], np.ones(2, dtype=bool)))
        self.assertTrue(np.array_equal(r1["gap"], np.ones(2, dtype=np.int64)))
        self.assertTrue(np.array_equal(r1["valid"], np.ones(2, dtype=bool)))
        self.assertTrue(np.array_equal(r1["state"], np.ones(2)))

        # update without a preceding read is rejected
        m2 = LastSeenMemory(expiry_windows=EXPIRY)
        m2.begin_window(0)
        with self.assertRaises(RuntimeError):
            m2.update_window(0, ["A"])
        # opening the next window before updating an observed window is rejected
        m3 = LastSeenMemory(expiry_windows=EXPIRY)
        m3.begin_window(0)
        m3.read(["A"], 0)
        with self.assertRaises(RuntimeError):
            m3.begin_window(1)
        # update host set must equal the read host set at that window
        m4 = LastSeenMemory(expiry_windows=EXPIRY)
        m4.begin_window(0)
        m4.read(["A"], 0)
        with self.assertRaises(RuntimeError):
            m4.update_window(0, ["B"])
        # a window can be updated only once
        with self.assertRaises(RuntimeError):
            mem.update_window(0, ["A", "B"])

    # ------------------------------------------------------------------ 3
    def test_reset_at_segment_session_and_fold_boundaries(self):
        """State resets at every segment start, including session/fold changes."""
        # Segment 0: fold_a; host A appears. Segment 1: same session, fold_b
        # (fold change); segment 2: new session (session change). Each segment
        # resets, so A is first-seen/cold at the start of segments 1 and 2.
        index, wh, nm = make_scenario(
            [
                {"segment_id": 0, "session": "S1", "fold": "fold_a", "windows": [{"hosts": ["A"]}, {"hosts": ["A"], "is_target": True}]},
                {"segment_id": 1, "session": "S1", "fold": "fold_b", "windows": [{"hosts": ["A"], "is_target": True}]},
                {"segment_id": 2, "session": "S2", "fold": "fold_a", "windows": [{"hosts": ["A"], "is_target": True}]},
            ]
        )
        res = R.replay_index(index, wh, nm, expiry_windows=EXPIRY)
        # Same segment: t=1 reads t=0 -> history/gap 1/valid
        r_seg0 = target_read(res, "seg0_t1", "A")
        self.assertTrue(r_seg0["history"])
        self.assertEqual(r_seg0["gap"], 1)
        self.assertTrue(r_seg0["valid"])
        # Fold change and session change: same host name must read zero
        for wk in ["seg1_t0", "seg2_t0"]:
            r = target_read(res, wk, "A")
            self.assertFalse(r["history"], wk)
            self.assertEqual(r["gap"], -1, wk)
            self.assertFalse(r["valid"], wk)
            self.assertTrue(r["write_from_zero"], wk)
            self.assertEqual(r["read_state_placeholder"], 0.0, wk)
        self.assertEqual(res["reset_reasons"], ["segment:0", "segment:1", "segment:2"])
        self.assertEqual(res["stats"]["reset_count"], 3)

        # Direct reset also clears last-seen state and the clock.
        mem = LastSeenMemory(expiry_windows=EXPIRY)
        mem.begin_window(0)
        mem.read(["A"], 0)
        mem.update_window(0, ["A"])
        self.assertEqual(mem.gap_for("A", 3), 3)
        mem.reset("fold_switch")
        self.assertEqual(mem.state_snapshot(), {})
        self.assertIsNone(mem.gap_for("A", 3))
        self.assertIn("fold_switch", mem.reset_reasons)
        # after reset the clock restarts at 0 for the new segment
        mem.begin_window(0)
        r = mem.read(["A"], 0)
        self.assertTrue(np.array_equal(r["state"], np.zeros(1)))

    # ------------------------------------------------------------------ 4
    def test_empty_window_advances_clock_without_fake_observations(self):
        """Empty windows advance the clock, write nothing and create no hosts."""
        index, wh, nm = make_scenario(
            [
                {
                    "segment_id": 0,
                    "windows": [
                        {"hosts": ["A"], "role": "pre_first_observed"},
                        {"hosts": [], "role": "empty_pre_first"},
                        {"hosts": ["A"], "is_target": True},
                    ],
                }
            ]
        )
        res = R.replay_index(index, wh, nm, expiry_windows=EXPIRY, record_pairs=True)
        r = target_read(res, "seg0_t2", "A")
        # gap counts the empty grid minute: 2, not 1
        self.assertTrue(r["history"])
        self.assertEqual(r["gap"], 2)
        self.assertTrue(r["valid"])
        self.assertEqual(res["stats"]["updates_total"], 2)  # A at t=0 and t=2 only
        self.assertEqual(res["stats"]["empty_windows_processed"], 1)
        log = pd.DataFrame(res["window_log"].values()).set_index("window_key")
        self.assertTrue(bool(log.loc["seg0_t1", "empty_window"]))
        self.assertEqual(int(log.loc["seg0_t1", "n_writes"]), 0)
        self.assertEqual(int(log.loc["seg0_t1", "n_writes_from_zero"]), 0)
        # only two host-window pair rows exist; no host was fabricated for t=1
        pairs = pd.DataFrame(res["pairs"])
        self.assertEqual(len(pairs), 2)
        self.assertEqual(set(pairs["host"]), {"A"})
        self.assertEqual(set(pairs["seg_index"]), {0, 2})

        # With expiry=1 the empty-window gap 2 is expired; write restarts from zero.
        res_short = R.replay_index(index, wh, nm, expiry_windows=1)
        r_short = target_read(res_short, "seg0_t2", "A")
        self.assertTrue(r_short["history"])
        self.assertEqual(r_short["gap"], 2)
        self.assertFalse(r_short["valid"])
        self.assertTrue(r_short["expired"])
        self.assertEqual(r_short["read_state_placeholder"], 0.0)
        self.assertTrue(r_short["write_from_zero"])
        self.assertEqual(res_short["stats"]["updates_from_zero"], 2)  # t=0 first + t=2 expired

    # ------------------------------------------------------------------ 5
    def test_future_perturbations_do_not_change_current_target_outputs(self):
        """Changing later windows (or truncating them) leaves earlier targets identical."""
        base_segments = [
            {
                "segment_id": 0,
                "windows": [
                    {"hosts": ["A"]},
                    {"hosts": ["B"]},
                    {"hosts": ["A"], "is_target": True},
                    {"hosts": ["A"]},
                    {"hosts": ["B"], "is_target": True},
                ],
            }
        ]
        altered_segments = [
            {
                "segment_id": 0,
                "windows": [
                    {"hosts": ["A"]},
                    {"hosts": ["B"]},
                    {"hosts": ["A"], "is_target": True},
                    {"hosts": ["C", "D", "B"]},  # changed future (B again at t=3)
                    {"hosts": ["B"], "is_target": True},
                    {"hosts": ["A"]},
                ],
            }
        ]
        truncated_segments = [
            {
                "segment_id": 0,
                "windows": [
                    {"hosts": ["A"]},
                    {"hosts": ["B"]},
                    {"hosts": ["A"], "is_target": True},
                ],
            }
        ]
        base = R.replay_index(*make_scenario(base_segments), expiry_windows=EXPIRY, record_pairs=True)
        altered = R.replay_index(*make_scenario(altered_segments), expiry_windows=EXPIRY, record_pairs=True)
        truncated = R.replay_index(*make_scenario(truncated_segments), expiry_windows=EXPIRY, record_pairs=True)
        b = target_read(base, "seg0_t2", "A")
        for name, other in (("altered_future", altered), ("truncated_future", truncated)):
            with self.subTest(variant=name):
                o = target_read(other, "seg0_t2", "A")
                for field in ["history", "gap", "expired", "valid", "write_from_zero", "read_state_placeholder"]:
                    self.assertEqual(b[field], o[field], f"{name}:{field}")
                # earlier window logs are also unchanged through t=2
                lb = pd.DataFrame(base["window_log"].values()).set_index("window_key")
                lo = pd.DataFrame(other["window_log"].values()).set_index("window_key")
                for wk in ["seg0_t0", "seg0_t1", "seg0_t2"]:
                    for col in ["n_writes", "n_writes_from_zero", "cumulative_writes"]:
                        self.assertEqual(int(lb.loc[wk, col]), int(lo.loc[wk, col]), f"{name}:{wk}:{col}")
        # Sanity: the altered future DOES change the later target (B at t=4),
        # so the invariance above is not vacuous.
        self.assertNotEqual(
            target_read(base, "seg0_t4", "B")["gap"],
            target_read(altered, "seg0_t4", "B")["gap"],
        )
        # Truncated replay stops after its last target; no t=4 in that run.
        self.assertEqual(target_read(truncated, "seg0_t2", "A")["gap"], 2)

    # ------------------------------------------------------------------ 6
    def test_local_index_renumbering_does_not_cross_hosts(self):
        """Memory is keyed by stable source-host strings, not per-window local indices."""
        # Window t=0: A first (local 0). Window t=1: B first (local 0).
        # Window t=2 target: order is ["B", "A"], so B is local 0 and A is local 1.
        # A must read A's own t=0 state (gap 2); B must read B's own t=1 state (gap 1).
        # A per-window local-index memory would cross them (A reads B's gap 1, etc.).
        index, wh, nm = make_scenario(
            [
                {
                    "segment_id": 0,
                    "windows": [
                        {"hosts": ["A"]},
                        {"hosts": ["B"]},
                        {"hosts": ["B", "A"], "is_target": True, "local_index": {"B": 0, "A": 1}},
                    ],
                }
            ]
        )
        res = R.replay_index(index, wh, nm, expiry_windows=EXPIRY)
        ra = target_read(res, "seg0_t2", "A")
        rb = target_read(res, "seg0_t2", "B")
        self.assertTrue(ra["history"] and rb["history"])
        self.assertEqual(ra["gap"], 2, "A must read A's t=0 last-seen, not B's")
        self.assertEqual(rb["gap"], 1, "B must read B's t=1 last-seen, not A's")
        self.assertTrue(ra["valid"] and rb["valid"])
        self.assertEqual(ra["read_state_placeholder"], 1.0)  # last_seen 0 + 1
        self.assertEqual(rb["read_state_placeholder"], 2.0)  # last_seen 1 + 1
        # Hosts are final-state keyed by stable strings, never merged across hosts.
        snap = res["memory"].state_snapshot()
        self.assertEqual(snap, {"A": 2, "B": 2})
        self.assertEqual(set(snap), {"A", "B"})

    # ------------------------------------------------------------------ 7
    def test_offline_sequential_replay_equals_per_window_execution(self):
        """Chronological offline replay and explicit one-window-at-a-time execution agree."""
        segments = [
            {
                "segment_id": 0,
                "windows": [
                    {"hosts": ["A", "B"]},
                    {"hosts": []},
                    {"hosts": ["A"], "is_target": True},
                    {"hosts": ["C"]},
                ],
            },
            {
                "segment_id": 1,
                "windows": [
                    {"hosts": ["A"]},
                    {"hosts": ["B", "A"], "is_target": True},
                    {"hosts": ["A", "C"]},
                    {"hosts": [], "is_target": True, "role": "target"},  # empty target is still an empty clock window
                ],
            },
            {
                "segment_id": 2,
                "windows": [
                    {"hosts": ["B"]},
                    {"hosts": ["B", "C"], "is_target": True},
                ],
            },
        ]
        index, wh, nm = make_scenario(segments)
        offline = R.replay_index(index, wh, nm, expiry_windows=EXPIRY, record_pairs=True)

        # Explicit per-window execution using the same public memory API.
        mem = LastSeenMemory(expiry_windows=EXPIRY)
        online_reads: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for seg in segments:
            mem.reset(reason=f"segment:{int(seg['segment_id'])}")
            sid = int(seg["segment_id"])
            for t, w in enumerate(seg["windows"]):
                wk = f"seg{sid}_t{t}"
                hosts = list(wh[wk])
                mem.begin_window(t)
                reads = mem.read(hosts, t)
                if w.get("is_target", False):
                    for i, h in enumerate(hosts):
                        online_reads[(wk, h)] = {
                            "history": bool(reads["history"][i]),
                            "gap": int(reads["gap"][i]),
                            "expired": bool(reads["expired"][i]),
                            "valid": bool(reads["valid"][i]),
                            "write_from_zero": (not bool(reads["valid"][i])),
                            "read_state_placeholder": float(reads["state"][i]),
                        }
                if hosts:
                    mem.update_window(t, hosts)
                else:
                    mem.empty_windows_processed.append(t)
        self.assertEqual(set(online_reads), set(offline["target_reads"]))
        for k, ref in online_reads.items():
            got = offline["target_reads"][k]
            for field, value in ref.items():
                self.assertEqual(got[field], value, f"{k}:{field}")
            self.assertEqual(got["n_obs"], nm[k])
        self.assertEqual(mem.state_snapshot(), offline["memory"].state_snapshot())
        self.assertEqual(mem.updates_total, offline["memory"].updates_total)
        self.assertEqual(mem.reads_total, offline["memory"].reads_total)
        self.assertEqual(mem.expired_reads, offline["memory"].expired_reads)
        self.assertEqual(mem.updates_from_zero, offline["memory"].updates_from_zero)
        self.assertEqual(mem.empty_windows_processed, offline["memory"].empty_windows_processed)
        self.assertEqual(mem.reset_reasons, offline["memory"].reset_reasons)
        self.assertEqual([e["host"] for e in mem.update_log], [e["host"] for e in offline["memory"].update_log])
        self.assertEqual([e["window"] for e in mem.update_log], [e["window"] for e in offline["memory"].update_log])

    # ------------------------------------------------------------------ 8
    def test_expired_read_returns_zero_and_next_write_starts_from_zero(self):
        """After expiry the read is zero and the next write does not use the old state."""
        mem = LastSeenMemory(expiry_windows=EXPIRY)
        mem.begin_window(0)
        mem.read(["A"], 0)
        mem.update_window(0, ["A"])  # old state written at t=0
        old_state = 1.0  # last_seen(0)+1 placeholder; the old state that must be cleared
        for t in range(1, 62):
            mem.begin_window(t)
            if t == 61:
                r = mem.read(["A"], 61)
            else:
                mem.read([], t)
        self.assertTrue(bool(r["history"][0]))
        self.assertEqual(int(r["gap"][0]), 61)
        self.assertTrue(bool(r["expired"][0]))
        self.assertFalse(bool(r["valid"][0]))
        self.assertEqual(float(r["state"][0]), 0.0)  # expired read returns zero
        # Next write at t=61 must start from zero, not from the old t=0 state.
        mem.update_window(61, ["A"])
        entry = mem.update_log[-1]
        self.assertEqual(entry["host"], "A")
        self.assertEqual(entry["window"], 61)
        self.assertEqual(entry["prior_gap"], 61)
        self.assertTrue(entry["from_zero"])
        self.assertEqual(entry["prior_state"], 0.0)
        self.assertEqual(mem.state_snapshot(), {"A": 61})
        # The state produced at t=61 is readable at t=62 and differs from a
        # continuation of the old state (old state was cleared, not reused).
        mem.begin_window(62)
        r_after = mem.read(["A"], 62)
        self.assertTrue(bool(r_after["valid"][0]))
        self.assertEqual(int(r_after["gap"][0]), 1)
        self.assertEqual(float(r_after["state"][0]), 62.0)
        self.assertNotEqual(float(r_after["state"][0]), old_state)
        # Direct contrast: gap 60 does continue from the prior state.
        mem60 = LastSeenMemory(expiry_windows=EXPIRY)
        mem60.begin_window(0)
        mem60.read(["A"], 0)
        mem60.update_window(0, ["A"])
        for t in range(1, 61):
            mem60.begin_window(t)
            mem60.read([], t)
        r60 = mem60.read(["A"], 60)
        self.assertTrue(bool(r60["valid"][0]))
        self.assertEqual(float(r60["state"][0]), 1.0)
        mem60.update_window(60, ["A"])
        self.assertFalse(mem60.update_log[-1]["from_zero"])
        self.assertEqual(mem60.update_log[-1]["prior_state"], 1.0)

    # ------------------------------------------------------------------ 9
    def test_write_from_zero_flags_for_first_valid_and_expired_appearances(self):
        """Recorded pair flags: first and expired writes start from zero; valid ones continue."""
        index, wh, nm = make_scenario(
            [
                {
                    "segment_id": 0,
                    "windows": [
                        {"hosts": ["A"], "role": "pre_first_observed"},  # first appearance
                        {"hosts": ["A"], "role": "pre_first_observed"},  # gap 1 -> valid, continues
                        {"hosts": ["A"], "is_target": True, "role": "target"},  # gap 1 -> valid, continues
                    ],
                }
            ]
        )
        res = R.replay_index(index, wh, nm, expiry_windows=EXPIRY, record_pairs=True)
        pairs = pd.DataFrame(res["pairs"]).sort_values("seg_index").reset_index(drop=True)
        self.assertEqual(list(pairs["seg_index"]), [0, 1, 2])
        self.assertEqual(list(pairs["history"]), [False, True, True])
        self.assertEqual(list(pairs["write_from_zero"]), [True, False, False])
        self.assertEqual(list(pairs["gap"].fillna(-1).astype(int)), [-1, 1, 1])
        self.assertEqual(list(pairs["write_prior_state_placeholder"]), [0.0, 1.0, 2.0])
        # target read at t=2: valid history (gap 1), read state = t=1 last_seen+1
        r = target_read(res, "seg0_t2", "A")
        self.assertTrue(r["valid"])
        self.assertEqual(r["gap"], 1)
        self.assertEqual(r["read_state_placeholder"], 2.0)

        # Same sequence with expiry=1: the t=1 appearance is still valid (gap 1);
        # the t=2 appearance is expired? No: t=1 was written, so gap at t=2 is 1.
        # Use an empty window to force gap 2 > expiry=1 and check from-zero.
        index2, wh2, nm2 = make_scenario(
            [
                {
                    "segment_id": 0,
                    "windows": [
                        {"hosts": ["A"], "role": "pre_first_observed"},
                        {"hosts": [], "role": "empty_pre_first"},
                        {"hosts": ["A"], "is_target": True, "role": "target"},
                    ],
                }
            ]
        )
        res2 = R.replay_index(index2, wh2, nm2, expiry_windows=1, record_pairs=True)
        pairs2 = pd.DataFrame(res2["pairs"]).sort_values("seg_index").reset_index(drop=True)
        self.assertEqual(list(pairs2["seg_index"]), [0, 2])
        self.assertEqual(list(pairs2["write_from_zero"]), [True, True])  # first, then expired
        self.assertEqual(list(pairs2["expired"]), [False, True])
        self.assertEqual(list(pairs2["write_prior_state_placeholder"]), [0.0, 0.0])
        r2 = target_read(res2, "seg0_t2", "A")
        self.assertTrue(r2["expired"])
        self.assertEqual(r2["gap"], 2)
        self.assertEqual(r2["read_state_placeholder"], 0.0)
        self.assertTrue(r2["write_from_zero"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
