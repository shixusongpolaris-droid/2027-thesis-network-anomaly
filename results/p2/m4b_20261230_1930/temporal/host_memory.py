#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal synthetic host-indexed GRU-like memory for M4-B §6.2 state-semantics tests.

This file is NOT a trained model and NOT the production temporal implementation.
It implements only the read/write/reset/expiry ordering contract on synthetic
sequences so that the six required state-semantics tests can run without
PyTorch or any formal training.

Design contract (mirrors temporal_plan.md):
  * memory is indexed by a stable source-host key (e.g. raw Source IP), never a
    per-window local node index;
  * every window reads the state as of the *previous* grid window, before any
    update from the current window;
  * after the window ends, each host with at least one available observation is
    updated exactly once using the mean of that host's unlabeled flow
    representations;
  * state starts at zero after every reset (session/fold/segment/epoch/train->val
    boundary), and a read older than ``expiry_windows`` grid windows returns zero;
  * the clock advances through empty windows; empty windows write nothing and
    fabricate no observations;
  * updates use representations only; labels/predictions/errors are never
    inputs (the API does not accept them).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = ["GruCell", "HostGRUMemory", "replay_sequence", "SyntheticScorer"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class GruCell:
    """Deterministic forward-only GRU cell (no training, fixed seeded weights).

    The gate order follows PyTorch GRUCell: reset (r), update (z), new (n).
    """

    input_dim: int = 32
    hidden_dim: int = 32
    seed: int = 0
    weight_scale: float = 0.1

    def __post_init__(self) -> None:
        rs = np.random.RandomState(self.seed)
        h, i = self.hidden_dim, self.input_dim
        self.w_ih = rs.uniform(-self.weight_scale, self.weight_scale, size=(3 * h, i))
        self.w_hh = rs.uniform(-self.weight_scale, self.weight_scale, size=(3 * h, h))
        self.b_ih = rs.uniform(-self.weight_scale, self.weight_scale, size=(3 * h,))
        self.b_hh = rs.uniform(-self.weight_scale, self.weight_scale, size=(3 * h,))

    def forward(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).reshape(self.input_dim)
        h = np.asarray(h, dtype=np.float64).reshape(self.hidden_dim)
        gi = self.w_ih @ x + self.b_ih
        gh = self.w_hh @ h + self.b_hh
        i_r, i_z, i_n = np.split(gi, 3)
        h_r, h_z, h_n = np.split(gh, 3)
        r = _sigmoid(i_r + h_r)
        z = _sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h


class HostGRUMemory:
    """Per-source-host 32-d state with read-before-update and expiry semantics."""

    def __init__(
        self,
        hidden_dim: int = 32,
        expiry_windows: int = 60,
        cell: Optional[GruCell] = None,
        seed: int = 0,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.expiry_windows = int(expiry_windows)
        self.cell = cell if cell is not None else GruCell(hidden_dim, hidden_dim, seed)
        self._state: Dict[str, np.ndarray] = {}
        self._last_write: Dict[str, int] = {}
        self._last_gap: Dict[str, Optional[int]] = {}
        self.reset_reasons: List[str] = []
        self.update_log: List[Tuple[str, int, Optional[int]]] = []
        self.updates_total = 0
        self.reads_total = 0
        self.expired_reads = 0
        self.blocked_same_window_reads = 0

    # ------------------------------------------------------------------ state
    def reset(self, reason: str = "reset") -> None:
        """Drop all host state.  Called at session/fold/segment/epoch/val switch."""
        self._state.clear()
        self._last_write.clear()
        # Gap/update logs are cumulative diagnostics, not model state.  The
        # per-host last_gap is cleared together with the state.
        self._last_gap.clear()
        self.reset_reasons.append(str(reason))

    def hosts(self) -> List[str]:
        return sorted(self._state.keys())

    def state_snapshot(self) -> Dict[str, np.ndarray]:
        return {h: v.copy() for h, v in self._state.items()}

    def last_write(self) -> Dict[str, int]:
        return dict(self._last_write)

    def last_gap(self) -> Dict[str, Optional[int]]:
        return dict(self._last_gap)

    def gap_for(self, host: str, window_index: int) -> Optional[int]:
        """Grid-window distance since last write, without applying expiry."""
        if host not in self._last_write:
            return None
        return int(window_index) - int(self._last_write[host])

    # ------------------------------------------------------------------- read
    def read(self, host_keys: Sequence[str], window_index: int) -> np.ndarray:
        """Return [N, H] states as of before any update in ``window_index``.

        A state is readable only when it was written in a strictly earlier
        window (gap >= 1) and is not older than ``expiry_windows``.  Fresh or
        expired hosts read zeros.  ``read`` never mutates host state.
        """
        window_index = int(window_index)
        out = np.zeros((len(host_keys), self.hidden_dim), dtype=np.float64)
        for i, h in enumerate(host_keys):
            self.reads_total += 1
            if h not in self._state:
                continue
            gap = window_index - int(self._last_write[h])
            if gap <= 0:
                # A write from this same window (or a future window) must never
                # be visible to a flow in this window.
                self.blocked_same_window_reads += 1
                continue
            if gap > self.expiry_windows:
                self.expired_reads += 1
                continue
            out[i] = self._state[h]
        return out

    # ----------------------------------------------------------------- update
    def update_window(self, window_index: int, host_to_reprs: Mapping[str, Sequence[np.ndarray]]) -> None:
        """Update each host exactly once using the mean of its flow representations.

        ``host_to_reprs`` maps stable source-host key -> sequence of unlabeled
        32-d flow representations available in this window.  No labels,
        predictions or loss values are accepted.  Calling twice for the same
        host within one window raises, enforcing "one update per host per
        window".
        """
        window_index = int(window_index)
        for host in sorted(host_to_reprs.keys()):
            reprs = list(host_to_reprs[host])
            if not reprs:
                raise ValueError(f"host {host!r} has no representation in window {window_index}")
            if host in self._last_write and int(self._last_write[host]) >= window_index:
                raise RuntimeError(
                    f"host {host!r} already updated at window {self._last_write[host]} "
                    f"(attempted update at {window_index}); exactly one update per window is allowed"
                )
            prev_gap = self.gap_for(host, window_index)
            if host in self._state and prev_gap is not None and 0 < prev_gap <= self.expiry_windows:
                prev = self._state[host]
            else:
                prev = np.zeros(self.hidden_dim, dtype=np.float64)
            mean_repr = np.mean(np.stack([np.asarray(x, dtype=np.float64).reshape(self.hidden_dim) for x in reprs], axis=0), axis=0)
            new_state = self.cell.forward(mean_repr, prev)
            self._state[host] = new_state
            self._last_write[host] = window_index
            self._last_gap[host] = prev_gap  # None on first appearance; includes empty windows
            self.update_log.append((host, window_index, prev_gap))
            self.updates_total += 1

    def stats(self) -> Dict[str, int]:
        return {
            "n_hosts": len(self._state),
            "updates_total": self.updates_total,
            "reads_total": self.reads_total,
            "expired_reads": self.expired_reads,
            "blocked_same_window_reads": self.blocked_same_window_reads,
            "reset_count": len(self.reset_reasons),
        }


class SyntheticScorer:
    """Fixed deterministic scorer used only to observe state effects in tests.

    Returns a scalar/vector output that depends on both the flow representation
    and the read state.  It is never trained.
    """

    def __init__(self, hidden_dim: int = 32, out_dim: int = 3, seed: int = 123) -> None:
        rs = np.random.RandomState(seed)
        self.w_flow = rs.uniform(-0.5, 0.5, size=(hidden_dim, out_dim))
        self.w_state = rs.uniform(-0.5, 0.5, size=(hidden_dim, out_dim))
        self.bias = rs.uniform(-0.1, 0.1, size=(out_dim,))

    def __call__(self, flow_reprs: np.ndarray, states: np.ndarray) -> np.ndarray:
        flow_reprs = np.asarray(flow_reprs, dtype=np.float64)
        states = np.asarray(states, dtype=np.float64)
        return flow_reprs @ self.w_flow + states @ self.w_state + self.bias


def replay_sequence(
    segments: Sequence[Mapping[str, Any]],
    memory: HostGRUMemory,
    scorer: Optional[SyntheticScorer] = None,
    reset_per_segment: bool = True,
) -> Dict[str, Any]:
    """Offline chronological replay of synthetic segments/windows.

    Each segment is a mapping with ``segment_id`` and ``windows``; each window is
    ``{"index": int, "key": str, "flows": [{"host": str, "repr": np.ndarray,
    ...}, ...], "is_target": bool}``.  Extra fields (e.g. label, prediction,
    local_index) are ignored by the memory and never reach ``update_window``.

    Returns outputs/read snapshots per window plus the final state snapshot.
    The runner performs, for every window: read (as of t-1) -> optional scorer
    -> update once per host with the mean of available unlabeled flow
    representations.  Empty windows still advance the clock index but perform
    no update.
    """
    outputs: Dict[str, np.ndarray] = {}
    read_states: Dict[str, np.ndarray] = {}
    update_counts: Dict[str, int] = {}
    for si, seg in enumerate(segments):
        if reset_per_segment:
            memory.reset(reason=f"segment:{seg.get('segment_id', si)}")
        for w in seg["windows"]:
            t = int(w["index"])
            flows = list(w.get("flows", []))
            hosts = [str(f["host"]) for f in flows]
            reprs = (
                np.stack([np.asarray(f["repr"], dtype=np.float64).reshape(memory.hidden_dim) for f in flows], axis=0)
                if flows
                else np.zeros((0, memory.hidden_dim), dtype=np.float64)
            )
            states = memory.read(hosts, t)  # read-before-update, as of t-1
            read_states[str(w["key"])] = states.copy()
            if scorer is not None:
                outputs[str(w["key"])] = scorer(reprs, states) if flows else np.zeros((0, 3), dtype=np.float64)
            # Window ends: group available flows by stable source-host key.
            grouped: Dict[str, List[np.ndarray]] = {}
            for f, r in zip(flows, reprs):
                grouped.setdefault(str(f["host"]), []).append(r)
            before = memory.updates_total
            if grouped:
                memory.update_window(t, grouped)
            update_counts[str(w["key"])] = memory.updates_total - before
    return {
        "outputs": outputs,
        "read_states": read_states,
        "update_counts": update_counts,
        "final_state": memory.state_snapshot(),
        "memory_stats": memory.stats(),
    }
