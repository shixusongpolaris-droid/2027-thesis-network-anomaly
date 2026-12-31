#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""119 §6.2/§6.3: lightweight per-source-host last-seen replay (no GRU/model).

120B revision: reads the corrected 120B temporal index (graph-context counts are
target-window only; non-target observations use non_target_first /
non_target_recurrent).  Replay logic is unchanged from the original run; the
target/cold/gap outputs are expected to be identical.

Only the *last-seen grid window* of each stable source host is stored.  There is
no learned state, no G1/GAT, no PyTorch, and no label/prediction input.  The
replay compares two paths on every target window and source host:

  (a) full 1,481-window grid;
  (b) stop each continuous segment after its last target window.

Semantics:
  * state key = stable raw Source IP (validated against prepared host_keys);
  * reset at every continuous segment start (covers session and fold changes);
  * read-before-write: every read sees only strictly earlier windows; a
    same-window write is never visible (gap 0 -> read blocked/zero);
  * empty grid windows advance the clock with no writes / no fake observations;
  * gap = seg_index - last_seen (full grid minutes, including empty windows);
  * gap > 60 -> expired; gap == 60 is readable/valid; gap == 61 is expired;
  * after first appearance or expiry the write starts from zero: the read mask
    is invalid and the old state is not passed into the write.  In this
    lightweight replay the placeholder state is last_seen+1 (or 0 when
    unreadable); recording write_from_zero makes the "clear old state" rule
    explicit for a later GRU write.  No GRU is trained or evaluated here.

Outputs (all under results/p2/m4b_nograph_120b_20261231_1045/temporal/):
  replay_summary.json, replay_checks.json,
  host_window_pairs.csv (full-grid host-window statuses),
  target_host_replay.csv (every target window x source host, both paths),
  target_window_replay.csv (per-target-window aggregates, both paths),
  replay_window_log.csv (per-grid-window clock/write log, both paths),
  cold_start_by_fold_class.csv, cold_start_by_fold_class_activity.csv,
  cold_start_by_activity.csv, gap_buckets_by_fold_class.csv,
  gap_buckets_long.csv, gap_boundary_60_61.csv.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TEMPORAL_DIR = Path(__file__).resolve().parent
RUN_DIR = TEMPORAL_DIR.parent
ROOT = TEMPORAL_DIR.parents[3]
INDEX_CSV = RUN_DIR / "temporal_index.csv"
AUDIT_DIR = ROOT / "results/audit_118"
FOLD_CSV = ROOT / "configs/p2/m3_folds.csv"
OOF_MANIFEST = ROOT / "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz"

# reuse the read-only raw/index helpers from the sibling builder
_spec = importlib.util.spec_from_file_location("m4b_nograph_temporal_index", str(TEMPORAL_DIR / "build_temporal_index.py"))
B = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(B)

CLASSES = B.CLASSES
EXPIRY_WINDOWS = B.EXPIRY_WINDOWS
TIME_ASSUMPTION = B.TIME_ASSUMPTION


# =========================================================================== memory
class LastSeenMemory:
    """Per-source-host last-seen-time state with read-before-write and expiry.

    This is deliberately *not* a GRU.  It records only the last grid window in
    which each stable source host appeared.  The read/boundary/expiry contract
    is the same one a later per-host GRU memory must obey; synthetic tests in
    tests/p2/test_m4b_nograph_temporal.py exercise this class.
    """

    def __init__(self, expiry_windows: int = 60) -> None:
        self.expiry_windows = int(expiry_windows)
        self._last_seen: Dict[str, int] = {}
        self._clock = -1
        self._window_open: Optional[int] = None
        self._read_hosts: Dict[int, set] = {}
        self._written: set = set()
        self.reset_reasons: List[str] = []
        self.reads_total = 0
        self.blocked_same_window_reads = 0
        self.expired_reads = 0
        self.updates_total = 0
        self.updates_from_zero = 0
        self.empty_windows_processed: List[int] = []
        self.update_log: List[Dict[str, Any]] = []
        self._window_writes: Dict[int, List[str]] = {}

    # ---------------------------------------------------------------- lifecycle
    def reset(self, reason: str = "reset") -> None:
        """Clear all host state, last-seen clock and per-window bookkeeping."""
        self._last_seen.clear()
        self._clock = -1
        self._window_open = None
        self._read_hosts.clear()
        self._written.clear()
        self._window_writes.clear()
        self.reset_reasons.append(str(reason))

    def begin_window(self, window_index: int) -> None:
        """Advance the segment clock by exactly one grid window."""
        t = int(window_index)
        if self._window_open is not None:
            prev = self._window_open
            if prev in self._written:
                pass  # window was closed by its update
            elif len(self._read_hosts.get(prev, set())) == 0:
                pass  # empty window: clock advanced with no writes
            else:
                raise RuntimeError(
                    f"window {prev} had observations but was not updated before opening {t}"
                )
        if t != self._clock + 1:
            raise RuntimeError(
                f"window {t} does not advance the segment clock {self._clock} by exactly one grid minute"
            )
        self._clock = t
        self._window_open = t

    # --------------------------------------------------------------------- read
    def read(self, host_keys: Sequence[str], window_index: int) -> Dict[str, Any]:
        """Read state as of before any update at ``window_index``.

        A state is readable only if written in a strictly earlier window
        (1 <= gap <= expiry_windows).  First appearance, same-window write
        (gap 0), expired (gap > expiry) and any future write all read zero.
        """
        t = int(window_index)
        if self._window_open != t:
            raise RuntimeError(f"read at window {t} requires begin_window({t}) first")
        hosts = [str(h) for h in host_keys]
        self._read_hosts[t] = set(hosts)
        n = len(hosts)
        history = np.zeros(n, dtype=bool)
        gap = np.full(n, -1, dtype=np.int64)
        expired = np.zeros(n, dtype=bool)
        valid = np.zeros(n, dtype=bool)
        state = np.zeros(n, dtype=np.float64)  # placeholder: last_seen+1 when valid, else 0
        for i, h in enumerate(hosts):
            self.reads_total += 1
            if h not in self._last_seen:
                continue
            d = t - int(self._last_seen[h])
            gap[i] = d
            if d <= 0:
                # same-window or future write is never visible; also blocks a
                # read at the same window after that window's update.
                self.blocked_same_window_reads += 1
                continue
            history[i] = True
            if d > self.expiry_windows:
                self.expired_reads += 1
                expired[i] = True
                continue
            valid[i] = True
            state[i] = float(int(self._last_seen[h]) + 1)
        return {"hosts": hosts, "history": history, "gap": gap, "expired": expired, "valid": valid, "state": state}

    # ------------------------------------------------------------------- update
    def update_window(self, window_index: int, host_keys: Optional[Sequence[str]] = None) -> List[str]:
        """Write last_seen = window_index for each observed host, once per host.

        Requires that this window was read first and that the update host set
        equals the hosts read at this window.  A host whose read was invalid
        (first appearance or expired) starts its write from zero and is counted
        in ``updates_from_zero``; a valid read continues from the old state.
        """
        t = int(window_index)
        if self._window_open != t:
            raise RuntimeError(f"update at window {t} requires an open window at {t}")
        if t not in self._read_hosts:
            raise RuntimeError(f"read-before-write violated at window {t}")
        if t in self._written:
            raise RuntimeError(f"window {t} was already updated")
        hosts = list(host_keys) if host_keys is not None else sorted(self._read_hosts[t])
        hosts = [str(h) for h in hosts]
        if len(hosts) != len(set(hosts)):
            raise RuntimeError(f"duplicate host update in window {t}")
        if set(hosts) != set(self._read_hosts[t]):
            raise RuntimeError(f"update hosts differ from hosts read at window {t}")
        written: List[str] = []
        for h in hosts:
            prior = self._last_seen.get(h)
            if prior is not None and 0 < t - int(prior) <= self.expiry_windows:
                from_zero = False
                prior_gap: Optional[int] = t - int(prior)
                prior_state = float(int(prior) + 1)
            else:
                from_zero = True
                prior_gap = (t - int(prior)) if prior is not None else None
                prior_state = 0.0
            if from_zero:
                self.updates_from_zero += 1
            self._last_seen[h] = t
            self.updates_total += 1
            self.update_log.append(
                {"host": h, "window": t, "prior_gap": prior_gap, "from_zero": from_zero, "prior_state": prior_state}
            )
            written.append(h)
        self._written.add(t)
        self._window_writes[t] = written
        return written

    # ---------------------------------------------------------------- utilities
    def gap_for(self, host: str, window_index: int) -> Optional[int]:
        if host not in self._last_seen:
            return None
        return int(window_index) - int(self._last_seen[host])

    def state_snapshot(self) -> Dict[str, int]:
        return dict(self._last_seen)

    def clock_now(self) -> int:
        return int(self._clock)

    def stats(self) -> Dict[str, Any]:
        return {
            "reads_total": self.reads_total,
            "updates_total": self.updates_total,
            "updates_from_zero": self.updates_from_zero,
            "blocked_same_window_reads": self.blocked_same_window_reads,
            "expired_reads": self.expired_reads,
            "reset_count": len(self.reset_reasons),
            "empty_windows_processed": len(self.empty_windows_processed),
            "clock": self._clock,
        }


# =========================================================================== replay
def replay_index(
    index: pd.DataFrame,
    window_hosts: Mapping[str, Sequence[str]],
    n_obs_map: Mapping[Tuple[str, str], int],
    expiry_windows: int = 60,
    stop_after_last_target: bool = False,
    record_pairs: bool = False,
) -> Dict[str, Any]:
    """Chronologically replay the frozen grid using only last-seen state.

    ``stop_after_last_target=True`` processes each segment from its start through
    its last target window inclusive and skips the tail windows after it.
    """
    mem = LastSeenMemory(expiry_windows=expiry_windows)
    target_reads: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pair_rows: List[Dict[str, Any]] = []
    window_log: Dict[str, Dict[str, Any]] = {}
    processed_windows = 0
    for sid, g in index.groupby("segment_id", sort=True):
        g = g.sort_values("seg_index")
        last_target = int(g.loc[g["is_target"], "seg_index"].max())
        mem.reset(reason=f"segment:{int(sid)}")
        for r in g.itertuples(index=False):
            t = int(r.seg_index)
            if stop_after_last_target and t > last_target:
                break
            wk = str(r.window_key)
            hosts = list(window_hosts.get(wk, []))
            mem.begin_window(t)
            reads = mem.read(hosts, t)
            processed_windows += 1
            n_from_zero = int(len(hosts) - int(reads["valid"].sum()))
            if r.is_target:
                for i, h in enumerate(hosts):
                    hist = bool(reads["history"][i])
                    gap_i = int(reads["gap"][i])
                    exp = bool(reads["expired"][i])
                    val = bool(reads["valid"][i])
                    target_reads[(wk, h)] = {
                        "segment_id": int(r.segment_id),
                        "seg_index": t,
                        "window_key": wk,
                        "session": str(r.session),
                        "fold": str(r.fold),
                        "host": h,
                        "n_obs": int(n_obs_map.get((wk, h), 0)),
                        "history": hist,
                        "gap": gap_i,
                        "expired": exp,
                        "valid": val,
                        "write_from_zero": (not val),
                        "read_state_placeholder": float(reads["state"][i]),
                    }
            if hosts:
                mem.update_window(t, hosts)
            if record_pairs:
                for i, h in enumerate(hosts):
                    hist = bool(reads["history"][i])
                    gap_i = int(reads["gap"][i])
                    exp = bool(reads["expired"][i])
                    val = bool(reads["valid"][i])
                    pair_rows.append(
                        {
                            "segment_id": int(r.segment_id),
                            "seg_index": t,
                            "window_key": wk,
                            "session": str(r.session),
                            "fold": str(r.fold),
                            "host": h,
                            "n_obs": int(n_obs_map.get((wk, h), 0)),
                            "is_target": bool(r.is_target),
                            "window_role": str(r.window_role),
                            "last_seen_seg_index": (t - gap_i) if (hist and gap_i > 0) else None,
                            "gap": gap_i if hist else None,
                            "history": hist,
                            "expired": exp,
                            "valid": val,
                            "write_from_zero": (not val),
                            "write_prior_state_placeholder": float(reads["state"][i]),
                        }
                    )
            window_log[wk] = {
                "window_key": wk,
                "grid_row": int(r.grid_row),
                "session": str(r.session),
                "fold": str(r.fold),
                "segment_id": int(r.segment_id),
                "seg_index": t,
                "window_role": str(r.window_role),
                "is_target": bool(r.is_target),
                "empty_window": bool(r.empty_window),
                "n_obs": int(r.n_obs),
                "n_source_hosts": int(r.n_source_hosts),
                "processed": True,
                "n_writes": int(len(hosts)),
                "n_writes_from_zero": n_from_zero,
                "n_writes_continue": int(reads["valid"].sum()),
                "cumulative_writes": int(mem.updates_total),
                "cumulative_writes_from_zero": int(mem.updates_from_zero),
                "clock": int(mem.clock_now()),
            }
            if not hosts:
                mem.empty_windows_processed.append(t)
    return {
        "target_reads": target_reads,
        "pairs": pair_rows,
        "window_log": window_log,
        "processed_windows": processed_windows,
        "memory": mem,
        "stats": mem.stats(),
        "reset_reasons": list(mem.reset_reasons),
    }


# =========================================================================== helpers
def chk(checks: List[Dict[str, Any]], name: str, expected: Any, actual: Any, note: str = "") -> None:
    ok = bool(expected == actual)
    checks.append({"check": name, "expected": expected, "actual": actual, "pass": ok, "note": note})
    if not ok:
        raise AssertionError(f"check failed: {name}: expected={expected!r} actual={actual!r} ({note})")


def chk_close(
    checks: List[Dict[str, Any]], name: str, expected: float, actual: float, note: str = "", tol: float = 1e-12
) -> None:
    ok = bool(abs(float(expected) - float(actual)) <= tol)
    checks.append({"check": name, "expected": expected, "actual": actual, "pass": ok, "note": note or f"tolerance={tol}"})
    if not ok:
        raise AssertionError(f"check failed: {name}: expected={expected!r} actual={actual!r} ({note})")


def sha256_file(path: Path) -> str:
    return B.sha256_file(path)


def _json_default(obj: Any) -> Any:
    return B._json_default(obj)


def _share(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


# =========================================================================== main
def main() -> int:
    t0 = time.time()
    checks: List[Dict[str, Any]] = []
    if not INDEX_CSV.exists():
        raise FileNotFoundError(f"run build_temporal_index.py first: {INDEX_CSV}")
    index = pd.read_csv(INDEX_CSV)
    index["source_hosts"] = index["source_hosts"].fillna("")
    index["window_key"] = index["window_key"].astype(str)
    for c in ["is_target", "is_segment_start", "is_segment_end", "empty_window", "observed"]:
        index[c] = index[c].astype(bool)
    index = index.sort_values(["segment_id", "seg_index"]).reset_index(drop=True)
    window_hosts = {
        wk: ([] if not h else h.split(";")) for wk, h in zip(index["window_key"], index["source_hosts"])
    }

    # re-derive the raw observation universe (label-free) to map OOF records to
    # stable source hosts and to independently verify the index
    fold = pd.read_csv(FOLD_CSV, parse_dates=["window_start"])
    _, win = B.build_segments(fold)
    avail, _ = B.load_raw_observations(win)
    oof = pd.read_csv(OOF_MANIFEST)

    raw_hosts = avail.groupby("window_key")["src"].agg(lambda s: ";".join(sorted(set(s.tolist()))))
    index_hosts = index.set_index("window_key")["source_hosts"]
    host_set_match = int(sum(1 for wk in index_hosts.index if raw_hosts.get(wk, "") == index_hosts[wk]))
    raw_counts = avail.groupby("window_key").size()
    index_counts = index.set_index("window_key")["n_obs"]
    count_match = int(sum(1 for wk in index_counts.index if int(raw_counts.get(wk, 0)) == int(index_counts[wk])))
    n_obs_map = avail.groupby(["window_key", "src"]).size().to_dict()

    oof_flows = oof.merge(
        avail[["session", "record", "src", "window_key", "fold", "segment_id", "seg_index"]],
        on=["session", "record"],
        how="left",
        suffixes=("_oof", ""),
    )
    if oof_flows["src"].isna().any():
        raise AssertionError("OOF flow missing available observation / source host")
    if (oof_flows["fold_oof"] != oof_flows["fold"]).any():
        raise AssertionError("OOF fold mismatch after replay join")
    oof_flows["class"] = oof_flows["y"].map(dict(enumerate(CLASSES)))

    # ---- run both replay paths -------------------------------------------------
    full = replay_index(index, window_hosts, n_obs_map, expiry_windows=EXPIRY_WINDOWS, stop_after_last_target=False, record_pairs=True)
    trunc = replay_index(index, window_hosts, n_obs_map, expiry_windows=EXPIRY_WINDOWS, stop_after_last_target=True, record_pairs=False)

    tf = pd.DataFrame(list(full["target_reads"].values()))
    tt = pd.DataFrame(list(trunc["target_reads"].values()))
    th = tf.merge(tt, on=["window_key", "host"], how="outer", suffixes=("_full", "_trunc"), indicator=True)
    th["both_paths"] = th["_merge"].eq("both")
    for field in ["history", "gap", "expired", "valid", "write_from_zero", "read_state_placeholder"]:
        th[f"agree_{field}"] = th[f"{field}_full"].eq(th[f"{field}_trunc"])
    agree_cols = ["segment_id", "seg_index", "session", "fold", "n_obs", "history", "gap", "expired", "valid", "write_from_zero", "read_state_placeholder"]
    th["agree_all_fields"] = th["both_paths"].copy()
    for field in ["history", "gap", "expired", "valid", "write_from_zero", "read_state_placeholder"]:
        th["agree_all_fields"] = th["agree_all_fields"] & th[f"agree_{field}"]
    # metadata (segment/session/fold/n_obs) must agree too
    for field in ["segment_id", "seg_index", "session", "fold", "n_obs"]:
        th["agree_all_fields"] = th["agree_all_fields"] & th[f"{field}_full"].eq(th[f"{field}_trunc"])
    target_host_rows = int(len(th))
    target_host_mismatch = int((~th["agree_all_fields"]).sum())
    for field in ["history", "gap", "expired", "valid", "write_from_zero", "read_state_placeholder"]:
        chk(checks, f"target_host_full_trunc_mismatch_{field}", 0, int((~th[f"agree_{field}"]).sum()))
    chk(checks, "target_host_full_trunc_mismatch_all_fields", 0, target_host_mismatch)
    chk(checks, "target_host_rows_both_paths", 28932, target_host_rows)
    chk(checks, "target_host_rows_only_one_path", 0, int((~th["both_paths"]).sum()))

    target_host_out = th[
        [
            "segment_id_full", "seg_index_full", "window_key", "session_full", "fold_full", "host",
            "n_obs_full", "history_full", "gap_full", "expired_full", "valid_full",
            "write_from_zero_full", "read_state_placeholder_full",
            "history_trunc", "gap_trunc", "expired_trunc", "valid_trunc",
            "write_from_zero_trunc", "read_state_placeholder_trunc", "agree_all_fields",
        ]
    ].rename(
        columns={
            "segment_id_full": "segment_id",
            "seg_index_full": "seg_index",
            "session_full": "session",
            "fold_full": "fold",
            "n_obs_full": "n_obs",
            "read_state_placeholder_full": "read_state_placeholder_full",
            "read_state_placeholder_trunc": "read_state_placeholder_trunc",
        }
    )
    target_host_out = target_host_out.sort_values(["segment_id", "seg_index", "host"]).reset_index(drop=True)
    target_host_out.to_csv(TEMPORAL_DIR / "target_host_replay.csv", index=False)

    # ---- OOF flow outcomes (weighted by flows) for both paths ------------------
    # th host key is 'host'; oof_flows uses 'src'.  Use explicit join instead.
    flow = oof_flows.merge(
        th.rename(columns={"host": "src"}),
        on=["window_key", "src"],
        how="left",
        suffixes=("", "_th"),
        validate="many_to_many",
    )
    if flow["history_full"].isna().any():
        raise AssertionError("OOF flow missing target host replay result")
    flow["first_seen"] = ~flow["history_full"].astype(bool)
    flow["expired"] = flow["expired_full"].astype(bool)
    flow["valid"] = flow["valid_full"].astype(bool)
    flow["gap"] = flow["gap_full"]
    for field in ["history", "gap", "expired", "valid", "write_from_zero", "read_state_placeholder"]:
        flow[f"flow_agree_{field}"] = flow[f"{field}_full"].eq(flow[f"{field}_trunc"])
    flow["flow_agree_all"] = flow["flow_agree_history"] & flow["flow_agree_gap"] & flow["flow_agree_expired"] & flow["flow_agree_valid"] & flow["flow_agree_write_from_zero"] & flow["flow_agree_read_state_placeholder"]
    chk(checks, "oof_rows", 704192, int(len(flow)))
    chk(checks, "oof_flow_full_trunc_mismatch", 0, int((~flow["flow_agree_all"]).sum()))
    chk(checks, "oof_flows_unmatched_to_target_host_replay", 0, int(flow["history_full"].isna().sum()))
    chk(checks, "oof_first_seen_flows", 16630, int(flow["first_seen"].sum()))
    chk(checks, "oof_expired_flows", 1510, int(flow["expired"].sum()))
    chk(checks, "oof_valid_flows", 686052, int(flow["valid"].sum()))
    chk(checks, "oof_first_seen_plus_expired_plus_valid", 704192, int(flow["first_seen"].sum() + flow["expired"].sum() + flow["valid"].sum()))
    chk_close(checks, "first_seen_share", 16630 / 704192, _share(float(flow["first_seen"].sum()), 704192.0), "first appearance 2.36%")
    chk_close(checks, "no_usable_state_share", 18140 / 704192, _share(float(flow["first_seen"].sum() + flow["expired"].sum()), 704192.0), "first+expired ~2.58%, reported separately from first-seen")
    chk_close(checks, "expired_share", 1510 / 704192, _share(float(flow["expired"].sum()), 704192.0))
    chk_close(checks, "valid_share", 686052 / 704192, _share(float(flow["valid"].sum()), 704192.0))

    # ---- cold-start tables by fold/class ---------------------------------------
    def cold_table(df: pd.DataFrame) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        groups: List[Tuple[str, Optional[int], pd.DataFrame]] = []
        for f in ["fold_a", "fold_b"]:
            for y in range(5):
                groups.append((f, y, df[(df["fold"] == f) & (df["y"] == y)]))
            groups.append((f, None, df[df["fold"] == f]))
        groups.append(("ALL", None, df))
        for f, y, part in groups:
            n = int(len(part))
            fs = int(part["first_seen"].sum())
            ex = int(part["expired"].sum())
            va = int(part["valid"].sum())
            rows.append(
                {
                    "fold": f,
                    "class": CLASSES[y] if y is not None else "ALL",
                    "y": (int(y) if y is not None else -1),
                    "oof": n,
                    "first_seen": fs,
                    "expired": ex,
                    "valid_memory": va,
                    "first_seen_share": _share(fs, n),
                    "expired_share": _share(ex, n),
                    "valid_memory_share": _share(va, n),
                    "no_usable_state": fs + ex,
                    "no_usable_state_share": _share(fs + ex, n),
                }
            )
        return pd.DataFrame(rows)

    cold = cold_table(flow)
    cold.to_csv(TEMPORAL_DIR / "cold_start_by_fold_class.csv", index=False)

    # activity detail (includes SSH 89 expired in fold_b BruteForce)
    act_rows: List[Dict[str, Any]] = []
    for (f, y, activity), part in flow.groupby(["fold", "y", "activity"], sort=True):
        n = int(len(part))
        act_rows.append(
            {
                "fold": f,
                "class": CLASSES[int(y)],
                "y": int(y),
                "activity": activity,
                "oof": n,
                "first_seen": int(part["first_seen"].sum()),
                "expired": int(part["expired"].sum()),
                "valid_memory": int(part["valid"].sum()),
                "first_seen_share": _share(float(part["first_seen"].sum()), n),
                "expired_share": _share(float(part["expired"].sum()), n),
                "valid_memory_share": _share(float(part["valid"].sum()), n),
            }
        )
    act = pd.DataFrame(act_rows)
    act.to_csv(TEMPORAL_DIR / "cold_start_by_fold_class_activity.csv", index=False)

    # explicit BruteForce fold x activity detail (includes zero-support rows)
    bf_rows: List[Dict[str, Any]] = []
    for f in ["fold_a", "fold_b"]:
        for activity in ["FTP-Patator", "SSH-Patator"]:
            part = flow[(flow["y"] == 3) & (flow["fold"] == f) & (flow["activity"] == activity)]
            n = int(len(part))
            bf_rows.append(
                {
                    "fold": f,
                    "class": "BruteForce",
                    "activity": activity,
                    "oof": n,
                    "first_seen": int(part["first_seen"].sum()),
                    "expired": int(part["expired"].sum()),
                    "valid_memory": int(part["valid"].sum()),
                    "first_seen_share": _share(float(part["first_seen"].sum()), n),
                    "expired_share": _share(float(part["expired"].sum()), n),
                    "valid_memory_share": _share(float(part["valid"].sum()), n),
                }
            )
    pd.DataFrame(bf_rows).to_csv(TEMPORAL_DIR / "bruteforce_by_fold_activity.csv", index=False)

    act_all_rows: List[Dict[str, Any]] = []
    for (f, activity), part in flow.groupby(["fold", "activity"], sort=True):
        n = int(len(part))
        act_all_rows.append(
            {
                "fold": f,
                "activity": activity,
                "oof": n,
                "first_seen": int(part["first_seen"].sum()),
                "expired": int(part["expired"].sum()),
                "valid_memory": int(part["valid"].sum()),
                "first_seen_share": _share(float(part["first_seen"].sum()), n),
                "expired_share": _share(float(part["expired"].sum()), n),
                "valid_memory_share": _share(float(part["valid"].sum()), n),
            }
        )
    for activity, part in flow.groupby("activity", sort=True):
        n = int(len(part))
        act_all_rows.append(
            {
                "fold": "ALL",
                "activity": activity,
                "oof": n,
                "first_seen": int(part["first_seen"].sum()),
                "expired": int(part["expired"].sum()),
                "valid_memory": int(part["valid"].sum()),
                "first_seen_share": _share(float(part["first_seen"].sum()), n),
                "expired_share": _share(float(part["expired"].sum()), n),
                "valid_memory_share": _share(float(part["valid"].sum()), n),
            }
        )
    pd.DataFrame(act_all_rows).to_csv(TEMPORAL_DIR / "cold_start_by_activity.csv", index=False)

    # ---- gap buckets -----------------------------------------------------------
    gap_bucket_cols = ["gap_1", "gap_2_5", "gap_6_15", "gap_16_60", "gap_61_plus"]

    def gap_row(part: pd.DataFrame) -> Dict[str, Any]:
        g = part["gap"]
        first = int(part["first_seen"].sum())
        v = {
            "oof": int(len(part)),
            "first_seen": first,
            "gap_1": int((g == 1).sum()),
            "gap_2_5": int(((g >= 2) & (g <= 5)).sum()),
            "gap_6_15": int(((g >= 6) & (g <= 15)).sum()),
            "gap_16_60": int(((g >= 16) & (g <= 60)).sum()),
            "gap_61_plus": int((g >= 61).sum()),
            "gap_60_exact": int((g == 60).sum()),
            "gap_61_exact": int((g == 61).sum()),
        }
        v["expired"] = v["gap_61_plus"]
        v["valid"] = v["gap_1"] + v["gap_2_5"] + v["gap_6_15"] + v["gap_16_60"]
        return v

    gap_rows: List[Dict[str, Any]] = []
    temp_groups: List[Tuple[str, Optional[int], pd.DataFrame]] = []
    for f in ["fold_a", "fold_b"]:
        for y in range(5):
            temp_groups.append((f, y, flow[(flow["fold"] == f) & (flow["y"] == y)]))
        temp_groups.append((f, None, flow[flow["fold"] == f]))
    temp_groups.append(("ALL", None, flow))
    for f, y, part in temp_groups:
        row = {"fold": f, "class": CLASSES[y] if y is not None else "ALL", "y": (int(y) if y is not None else -1)}
        row.update(gap_row(part))
        gap_rows.append(row)
    gap_wide = pd.DataFrame(gap_rows)
    gap_wide = gap_wide[
        ["fold", "class", "y", "oof", "first_seen", "gap_1", "gap_2_5", "gap_6_15", "gap_16_60", "gap_61_plus", "expired", "valid", "gap_60_exact", "gap_61_exact"]
    ]
    gap_wide.to_csv(TEMPORAL_DIR / "gap_buckets_by_fold_class.csv", index=False)

    long_rows: List[Dict[str, Any]] = []
    for _, r in gap_wide.iterrows():
        for b in ["first_seen"] + gap_bucket_cols:
            long_rows.append({"fold": r["fold"], "class": r["class"], "gap_bucket": b, "count": int(r[b])})
    pd.DataFrame(long_rows).to_csv(TEMPORAL_DIR / "gap_buckets_long.csv", index=False)

    # exact gap 60 vs 61 boundary table (flows)
    b_rows: List[Dict[str, Any]] = []
    for _, r in gap_wide.iterrows():
        part = flow[(flow["fold"] == r["fold"]) & (flow["class"] == r["class"])] if (r["fold"] != "ALL" and r["class"] != "ALL") else None
        if r["fold"] == "ALL" and r["class"] == "ALL":
            part = flow
        elif r["class"] == "ALL":
            part = flow[flow["fold"] == r["fold"]]
        elif r["fold"] == "ALL":
            part = flow[flow["class"] == r["class"]]
        if part is None:
            # ALL class for a single fold is not in gap_wide; derive
            part = flow[flow["fold"] == r["fold"]]
        g60 = part[part["gap"] == 60]
        g61 = part[part["gap"] == 61]
        b_rows.append(
            {
                "fold": r["fold"],
                "class": r["class"],
                "y": int(r["y"]),
                "gap_60_flows": int(len(g60)),
                "gap_60_expired": int(g60["expired"].sum()),
                "gap_60_valid": int(g60["valid"].sum()),
                "gap_61_flows": int(len(g61)),
                "gap_61_expired": int(g61["expired"].sum()),
                "gap_61_valid": int(g61["valid"].sum()),
            }
        )
    bnd = pd.DataFrame(b_rows)
    bnd.to_csv(TEMPORAL_DIR / "gap_boundary_60_61.csv", index=False)

    # ---- host-window pair table (full grid) ------------------------------------
    pairs = pd.DataFrame(full["pairs"])
    pair_role = index.set_index("window_key")["window_role"].to_dict()
    pairs["window_role"] = pairs["window_key"].map(pair_role)
    pairs = pairs[
        [
            "segment_id", "seg_index", "window_key", "session", "fold", "host", "n_obs",
            "is_target", "window_role", "last_seen_seg_index", "gap", "history",
            "expired", "valid", "write_from_zero", "write_prior_state_placeholder",
        ]
    ].sort_values(["segment_id", "seg_index", "host"]).reset_index(drop=True)
    pairs.to_csv(TEMPORAL_DIR / "host_window_pairs.csv", index=False)

    # ---- target window aggregates ----------------------------------------------
    # from host rows
    th_full = th[th["both_paths"]].copy()
    th_full["first_seen_host"] = ~th_full["history_full"].astype(bool)
    th_full["expired_host"] = th_full["expired_full"].astype(bool)
    th_full["valid_host"] = th_full["valid_full"].astype(bool)
    th_full["write_from_zero_host"] = th_full["write_from_zero_full"].astype(bool)
    th_trunc = th_full.rename(
        columns={
            "history_trunc": "history_trunc_host",
            "expired_trunc": "expired_trunc_host",
            "valid_trunc": "valid_trunc_host",
            "write_from_zero_trunc": "write_from_zero_trunc_host",
        }
    )
    host_agg = th_full.groupby("window_key").agg(
        n_target_source_hosts=("host", "size"),
        n_hosts_first_seen=("first_seen_host", "sum"),
        n_hosts_expired=("expired_host", "sum"),
        n_hosts_valid=("valid_host", "sum"),
        n_hosts_write_from_zero=("write_from_zero_host", "sum"),
    ).reset_index()
    flow_agg = flow.groupby("window_key").agg(
        n_oof=("record", "size"),
        n_oof_first_seen=("first_seen", "sum"),
        n_oof_expired=("expired", "sum"),
        n_oof_valid=("valid", "sum"),
    ).reset_index()
    # truncated aggregates (derive from *_trunc host columns / flow columns)
    th_full["first_seen_host_trunc"] = ~th_full["history_trunc"].astype(bool)
    th_full["expired_host_trunc"] = th_full["expired_trunc"].astype(bool)
    th_full["valid_host_trunc"] = th_full["valid_trunc"].astype(bool)
    host_agg_t = th_full.groupby("window_key").agg(
        n_target_source_hosts_trunc=("host", "size"),
        n_hosts_first_seen_trunc=("first_seen_host_trunc", "sum"),
        n_hosts_expired_trunc=("expired_host_trunc", "sum"),
        n_hosts_valid_trunc=("valid_host_trunc", "sum"),
    ).reset_index()
    flow_agg_t = flow.groupby("window_key").agg(
        n_oof_trunc=("record", "size"),
        n_oof_first_seen_trunc=("first_seen", "sum"),
        n_oof_expired_trunc=("expired", "sum"),
        n_oof_valid_trunc=("valid", "sum"),
    ).reset_index()
    # NOTE: flow first/expired/valid above are full-path; truncated columns are
    # verified separately by flow_agree_all.  For explicit truncated counts use
    # the *_trunc host columns (identical by the agreement check).

    tw = index.loc[index["is_target"], [
        "grid_row", "window_key", "session", "fold", "segment_id", "seg_index",
        "target_order", "target_position", "window_role", "n_obs", "n_source_hosts",
        "n_supervised", "n_context",
    ]].copy()
    tw = tw.merge(host_agg, on="window_key", how="left").merge(flow_agg, on="window_key", how="left")
    tw = tw.merge(host_agg_t, on="window_key", how="left").merge(flow_agg_t, on="window_key", how="left")
    tw["host_counts_agree"] = (
        tw["n_target_source_hosts"].eq(tw["n_target_source_hosts_trunc"])
        & tw["n_hosts_first_seen"].eq(tw["n_hosts_first_seen_trunc"])
        & tw["n_hosts_expired"].eq(tw["n_hosts_expired_trunc"])
        & tw["n_hosts_valid"].eq(tw["n_hosts_valid_trunc"])
    )
    tw["flow_counts_agree"] = (
        tw["n_oof"].eq(tw["n_oof_trunc"])
        & tw["n_oof_first_seen"].eq(tw["n_oof_first_seen_trunc"])
        & tw["n_oof_expired"].eq(tw["n_oof_expired_trunc"])
        & tw["n_oof_valid"].eq(tw["n_oof_valid_trunc"])
    )
    tw["all_agree"] = tw["host_counts_agree"] & tw["flow_counts_agree"]
    tw = tw.sort_values(["segment_id", "seg_index"]).reset_index(drop=True)
    tw.to_csv(TEMPORAL_DIR / "target_window_replay.csv", index=False)

    chk(checks, "target_windows", 301, int(len(tw)))
    chk(checks, "target_windows_full_trunc_disagree", 0, int((~tw["all_agree"]).sum()))
    chk(checks, "target_window_host_count_agree", 301, int(tw["host_counts_agree"].sum()))
    chk(checks, "target_window_flow_count_agree", 301, int(tw["flow_counts_agree"].sum()))
    chk(checks, "target_host_first_plus_expired_plus_valid", target_host_rows, int(tw["n_hosts_first_seen"].sum() + tw["n_hosts_expired"].sum() + tw["n_hosts_valid"].sum()))
    chk(checks, "target_oof_first_plus_expired_plus_valid", 704192, int(tw["n_oof_first_seen"].sum() + tw["n_oof_expired"].sum() + tw["n_oof_valid"].sum()))

    # ---- window log (both paths) ------------------------------------------------
    fw = pd.DataFrame(full["window_log"].values())
    rw = pd.DataFrame(trunc["window_log"].values()).rename(
        columns={
            "processed": "processed_truncated",
            "n_writes": "n_writes_truncated",
            "n_writes_from_zero": "n_writes_from_zero_truncated",
            "n_writes_continue": "n_writes_continue_truncated",
            "cumulative_writes": "cumulative_writes_truncated",
            "cumulative_writes_from_zero": "cumulative_writes_from_zero_truncated",
            "clock": "clock_truncated",
        }
    )
    log = index[[
        "grid_row", "window_key", "session", "fold", "segment_id", "seg_index",
        "window_role", "is_target", "empty_window", "n_obs", "n_source_hosts",
    ]].copy()
    log = log.merge(
        fw[[
            "window_key", "processed", "n_writes", "n_writes_from_zero", "n_writes_continue",
            "cumulative_writes", "cumulative_writes_from_zero", "clock",
        ]].rename(
            columns={
                "processed": "processed_full",
                "n_writes": "n_writes_full",
                "n_writes_from_zero": "n_writes_from_zero_full",
                "n_writes_continue": "n_writes_continue_full",
                "cumulative_writes": "cumulative_writes_full",
                "cumulative_writes_from_zero": "cumulative_writes_from_zero_full",
                "clock": "clock_full",
            }
        ),
        on="window_key",
        how="left",
    )
    log = log.merge(
        rw[[
            "window_key", "processed_truncated", "n_writes_truncated", "n_writes_from_zero_truncated",
            "n_writes_continue_truncated", "cumulative_writes_truncated",
            "cumulative_writes_from_zero_truncated", "clock_truncated",
        ]],
        on="window_key",
        how="left",
    )
    log["skipped_tail_window"] = ~log["processed_truncated"].fillna(False).astype(bool)
    log = log.sort_values(["segment_id", "seg_index"]).reset_index(drop=True)
    log.to_csv(TEMPORAL_DIR / "replay_window_log.csv", index=False)

    # ---- recompute a few key path statistics from logs/pairs -------------------
    full_write_total = int(pairs["history"].notna().sum())
    trunc_writes = int(log["n_writes_truncated"].fillna(0).sum())
    skipped_writes = int(full_write_total - trunc_writes)
    skipped_tail_obs = int(log.loc[log["skipped_tail_window"], "n_obs"].sum())
    through_last_non_target_obs = int(
        log.loc[log["window_role"].isin(["pre_first_observed", "between_observed"]), "n_obs"].sum()
    )
    truncated_processed = int(log["processed_truncated"].fillna(False).sum())
    skipped_tail_windows = int(log["skipped_tail_window"].sum())
    full_observed_windows = int(log["processed_full"].sum())
    trunc_non_target_observed = int(log.loc[log["processed_truncated"].fillna(False) & log["window_role"].isin(["pre_first_observed", "between_observed"]), "window_key"].nunique())
    trunc_target_windows = int(log.loc[log["processed_truncated"].fillna(False) & log["is_target"], "window_key"].nunique())
    trunc_empty_windows = int(log.loc[log["processed_truncated"].fillna(False) & log["empty_window"], "window_key"].nunique())
    full_non_target_observed = int(log["window_role"].str.endswith("_observed").sum())

    # first appearance / expiry by target host pairs
    pair_t = th_full
    n_first_hosts = int(pair_t["first_seen_host"].sum())
    n_expired_hosts = int(pair_t["expired_host"].sum())
    n_valid_hosts = int(pair_t["valid_host"].sum())
    gap60_hosts = pair_t[pair_t["gap_full"] == 60]
    gap61_hosts = pair_t[pair_t["gap_full"] == 61]

    # ---- 120B §二.1: the replay reads the corrected index; verify its invariants -
    count_cols = [
        "n_obs", "n_source_hosts", "n_observed_host_pairs",
        "n_obs_first_in_segment", "n_obs_recurrent_in_segment",
        "n_supervised", "n_context",
        "n_supervised_first_in_segment", "n_supervised_recurrent_in_segment",
        "n_context_first_in_segment", "n_context_recurrent_in_segment",
        "non_target_first", "non_target_recurrent",
        "n_oof", "n_oof_first_in_segment", "n_oof_expired", "n_oof_valid",
    ]
    index_negative_cells = int((index[count_cols] < 0).sum().sum())
    nt_mask = ~index["is_target"]
    index_nt_context_first = int(index.loc[nt_mask, "n_context_first_in_segment"].sum())
    index_nt_context_recurrent = int(index.loc[nt_mask, "n_context_recurrent_in_segment"].sum())
    index_nt_first = int(index.loc[nt_mask, "non_target_first"].sum())
    index_nt_recurrent = int(index.loc[nt_mask, "non_target_recurrent"].sum())
    index_target_context_total = int(
        index.loc[index["is_target"], "n_context_first_in_segment"].sum()
        + index.loc[index["is_target"], "n_context_recurrent_in_segment"].sum()
    )

    # ---- checks on replay mechanics and cold-start facts -----------------------
    chk(checks, "index_rows", 1481, int(len(index)))
    chk(checks, "index_target_rows", 301, int(index["is_target"].sum()))
    chk(checks, "index_source_host_sets_match_raw", 1481, host_set_match)
    chk(checks, "index_n_obs_match_raw", 1481, count_match)
    chk(
        checks,
        "index_count_columns_nonnegative_cells",
        0,
        index_negative_cells,
        "120B corrected index: no negative per-window quantity cells",
    )
    chk(checks, "index_non_target_context_first_sum", 0, index_nt_context_first)
    chk(checks, "index_non_target_context_recurrent_sum", 0, index_nt_context_recurrent)
    chk(checks, "index_non_target_first_sum", 51797, index_nt_first)
    chk(checks, "index_non_target_recurrent_sum", 931320, index_nt_recurrent)
    chk(checks, "index_target_context_first_plus_recurrent_sum", 133182, index_target_context_total)
    chk(checks, "full_windows_processed", 1481, full["processed_windows"])
    chk(checks, "truncated_windows_processed", 830, truncated_processed)
    chk(checks, "skipped_tail_windows", 651, skipped_tail_windows)
    chk(checks, "full_non_target_observed_windows_processed", 1179, int(full_non_target_observed))
    chk(checks, "truncated_non_target_observed_windows_processed", 528, trunc_non_target_observed)
    chk(checks, "truncated_target_windows_processed", 301, trunc_target_windows)
    chk(checks, "truncated_empty_windows_processed", 1, trunc_empty_windows)
    chk(checks, "full_reset_count", 12, full["stats"]["reset_count"])
    chk(checks, "truncated_reset_count", 12, trunc["stats"]["reset_count"])
    chk(checks, "full_empty_windows_processed", 1, full["stats"]["empty_windows_processed"])
    chk(checks, "truncated_empty_windows_processed_count", 1, trunc["stats"]["empty_windows_processed"])
    chk(checks, "full_target_host_evaluations", 28932, target_host_rows)
    chk(checks, "full_reads_total", 111910, int(full["stats"]["reads_total"]))
    chk(checks, "full_writes_total", 111910, int(full["stats"]["updates_total"]))
    chk(checks, "truncated_reads_total", trunc_writes, int(trunc["stats"]["reads_total"]))
    chk(checks, "truncated_writes_total", trunc_writes, int(trunc["stats"]["updates_total"]))
    chk(checks, "full_write_from_zero_total", int(pairs["write_from_zero"].sum()), int(full["stats"]["updates_from_zero"]))
    chk(checks, "full_blocked_same_window_reads", 0, int(full["stats"]["blocked_same_window_reads"]))
    chk(checks, "truncated_blocked_same_window_reads", 0, int(trunc["stats"]["blocked_same_window_reads"]))
    chk(checks, "full_host_pairs_first_in_segment", 31182, int((~pairs["history"]).sum()))
    chk(checks, "full_host_pairs_repeat_in_segment", 80728, int(pairs["history"].sum()))
    chk(checks, "full_host_pairs_expired", 6109, int(pairs["expired"].sum()))
    chk(checks, "full_host_pairs_valid", 74619, int(pairs["valid"].sum()))
    chk(checks, "full_host_pairs_first_plus_expired_plus_valid", 111910, int((~pairs["history"]).sum() + pairs["expired"].sum() + pairs["valid"].sum()))
    chk(checks, "tail_skipped_observations", 500147, skipped_tail_obs)
    chk(checks, "pre_first_plus_between_observations", 482970, through_last_non_target_obs)
    chk(checks, "full_writes_equal_truncated_plus_skipped", full_write_total, trunc_writes + skipped_writes)
    chk(checks, "skipped_tail_writes", int(log.loc[log["skipped_tail_window"], "n_writes_full"].sum()), skipped_writes)
    chk(checks, "truncated_target_host_evaluations", 28932, target_host_rows)

    # cold-start facts
    cold_idx = cold.set_index(["fold", "class"])
    f_a = flow[flow["fold"] == "fold_a"]
    f_b = flow[flow["fold"] == "fold_b"]
    a_cold_attack = int(f_a.loc[f_a["y"].isin([1, 2, 3, 4]), "first_seen"].sum())
    a_cold_total = int(f_a["first_seen"].sum())
    a_cold_normal = int(f_a.loc[f_a["y"] == 0, "first_seen"].sum())
    a_expired_total = int(f_a["expired"].sum())
    a_expired_attack = int(f_a.loc[f_a["y"].isin([1, 2, 3, 4]), "expired"].sum())
    b_cold_total = int(f_b["first_seen"].sum())
    b_cold_attack = int(f_b.loc[f_b["y"].isin([1, 2, 3, 4]), "first_seen"].sum())
    b_expired_total = int(f_b["expired"].sum())
    bf_b = f_b[f_b["y"] == 3]
    bf_b_expired = int(bf_b["expired"].sum())
    bf_b_first_seen = int(bf_b["first_seen"].sum())
    bf_b_ssh = bf_b[bf_b["activity"] == "SSH-Patator"]
    bf_b_ftp = bf_b[bf_b["activity"] == "FTP-Patator"]
    b_ssh_expired = int(bf_b_ssh["expired"].sum())
    b_ftp_expired = int(bf_b_ftp["expired"].sum())
    chk(checks, "fold_a_cold_start_attack_support", 0, a_cold_attack, "fold_a first-seen labels 1..4 = 0")
    chk(checks, "fold_a_cold_start_total", 8366, a_cold_total)
    chk(checks, "fold_a_cold_start_normal_only", a_cold_total, a_cold_normal, "fold_a first-seen occurs only for Normal")
    chk(checks, "fold_a_expired_attack_support", 0, a_expired_attack)
    chk(checks, "fold_a_expired_total", 178, a_expired_total)
    chk(checks, "fold_b_cold_start_total", 8264, b_cold_total)
    chk(checks, "fold_b_cold_start_attack_support", 2060, b_cold_attack, "Scan 70 + DoS/DDoS 1990")
    chk(checks, "fold_b_expired_total", 1332, b_expired_total)
    chk(checks, "fold_b_bruteforce_expired", 89, bf_b_expired)
    chk(checks, "fold_b_bruteforce_first_seen", 0, bf_b_first_seen)
    chk(checks, "fold_b_bruteforce_ssh_patator_expired", 89, b_ssh_expired)
    chk(checks, "fold_b_bruteforce_ftp_patator_expired", 0, b_ftp_expired)
    chk(checks, "fold_b_ssh_patator_expired_all_bruteforce_expired", bf_b_expired, b_ssh_expired)
    chk(checks, "fold_b_bruteforce_oof", 5897, int(len(bf_b)))
    chk(checks, "fold_b_bruteforce_ssh_patator_oof", 5897, int(len(bf_b_ssh)))
    chk(checks, "fold_b_bruteforce_ftp_patator_oof", 0, int(len(bf_b_ftp)))
    chk(checks, "fold_b_bruteforce_oof_equals_ssh_patator", int(len(bf_b)), int(len(bf_b_ssh)))
    chk(checks, "fold_b_bruteforce_valid", 5808, int(bf_b["valid"].sum()))
    chk(checks, "fold_a_bruteforce_oof", 7936, int(len(flow[(flow["fold"] == "fold_a") & (flow["y"] == 3)])))
    chk(checks, "gap_60_flows", 26, int((flow["gap"] == 60).sum()))
    chk(checks, "gap_60_expired_flows", 0, int(flow.loc[flow["gap"] == 60, "expired"].sum()), "gap == 60 must be readable/valid")
    chk(checks, "gap_60_valid_flows", 26, int(flow.loc[flow["gap"] == 60, "valid"].sum()))
    chk(checks, "gap_61_flows", 30, int((flow["gap"] == 61).sum()))
    chk(checks, "gap_61_valid_flows", 0, int(flow.loc[flow["gap"] == 61, "valid"].sum()), "gap == 61 must be expired")
    chk(checks, "gap_61_expired_flows", 30, int(flow.loc[flow["gap"] == 61, "expired"].sum()))
    chk(checks, "target_host_gap_60_count", 19, int(len(gap60_hosts)))
    chk(checks, "target_host_gap_60_all_valid", 0, int(gap60_hosts["expired_host"].sum()))
    chk(checks, "target_host_gap_61_count", 23, int(len(gap61_hosts)))
    chk(checks, "target_host_gap_61_all_expired", 0, int(gap61_hosts["valid_host"].sum()))
    chk(checks, "gap_60_and_61_flows_observed", True, bool((flow["gap"] == 60).any() and (flow["gap"] == 61).any()))

    # audit comparisons
    audit_cold = pd.read_csv(AUDIT_DIR / "cold.csv")
    ours = cold[(cold["fold"].isin(["fold_a", "fold_b"])) & (cold["y"] >= 0)][["fold", "y", "oof", "first_seen", "expired", "valid_memory"]].rename(columns={"y": "label"})
    cmp = ours.merge(audit_cold, on=["fold", "label"], how="outer", suffixes=("", "_audit"))
    cold_cell_mismatch = 0
    for c in ["oof", "first_seen", "expired", "valid_memory"]:
        cold_cell_mismatch += int((cmp[c] != cmp[c + "_audit"]).sum())
    chk(checks, "audit_118_cold_rows_compared", 10, int(len(cmp)))
    chk(checks, "audit_118_cold_cell_mismatches", 0, cold_cell_mismatch)

    audit_windows = pd.read_csv(AUDIT_DIR / "windows.csv")
    chk(checks, "audit_118_windows_rows_after_last_sum", 500147, int(audit_windows["rows_after_last"].sum()))
    chk(checks, "audit_118_windows_rows_through_last_sum", 482970, int(audit_windows["rows_through_last"].sum()))
    chk(checks, "audit_118_windows_tail_observations_match_replay", int(audit_windows["rows_after_last"].sum()), skipped_tail_obs)
    chk(checks, "audit_118_windows_through_last_match_replay", int(audit_windows["rows_through_last"].sum()), through_last_non_target_obs)

    # bucket sums
    gap_ok = True
    for _, r in gap_wide.iterrows():
        if int(r["oof"]) != int(r["first_seen"]) + int(r["gap_1"]) + int(r["gap_2_5"]) + int(r["gap_6_15"]) + int(r["gap_16_60"]) + int(r["gap_61_plus"]):
            gap_ok = False
        if int(r["expired"]) != int(r["gap_61_plus"]) or int(r["valid"]) != int(r["gap_1"]) + int(r["gap_2_5"]) + int(r["gap_6_15"]) + int(r["gap_16_60"]):
            gap_ok = False
    chk(checks, "gap_bucket_partition_consistent", True, bool(gap_ok))
    chk(checks, "gap_wide_rows", 13, int(len(gap_wide)))

    pass_count = int(sum(c["pass"] for c in checks))
    n_checks = len(checks)

    # ---- summary JSON -----------------------------------------------------------
    cold_rows_json = cold.to_dict(orient="records")
    gap_rows_json = gap_wide.to_dict(orient="records")
    boundary_json = bnd.to_dict(orient="records")
    bf_activity = act[(act["class"] == "BruteForce") & (act["fold"] == "fold_b")].to_dict(orient="records")

    agreement = {
        "target_windows": 301,
        "target_source_host_pairs": target_host_rows,
        "target_host_field_mismatches": target_host_mismatch,
        "target_window_aggregate_disagreements": int((~tw["all_agree"]).sum()),
        "oof_flows": int(len(flow)),
        "oof_flow_outcome_mismatches": int((~flow["flow_agree_all"]).sum()),
        "oof_first_seen": int(flow["first_seen"].sum()),
        "oof_expired": int(flow["expired"].sum()),
        "oof_valid": int(flow["valid"].sum()),
    }
    agreement.update(
        {
            "full_first_seen": int(tw["n_oof_first_seen"].sum()),
            "full_expired": int(tw["n_oof_expired"].sum()),
            "full_valid": int(tw["n_oof_valid"].sum()),
            "truncated_first_seen": int(tw["n_oof_first_seen_trunc"].sum()),
            "truncated_expired": int(tw["n_oof_expired_trunc"].sum()),
            "truncated_valid": int(tw["n_oof_valid_trunc"].sum()),
            "all_target_evaluations_agree": bool(target_host_mismatch == 0 and int((~tw["all_agree"]).sum()) == 0 and int((~flow["flow_agree_all"]).sum()) == 0),
        }
    )

    summary = {
        "task": "119 §6.2/§6.3 lightweight per-source-host last-seen replay (no GRU/model)",
        "run_id": RUN_DIR.name,
        "status": "replay complete; no GRU/model trained; coverage/history-availability evidence only",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_commit": B.git_commit(),
        "time_assumption": TIME_ASSUMPTION,
        "index": {
            "path": "results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv",
            "rows": int(len(index)),
            "sha256": sha256_file(INDEX_CSV),
            "revision": "120B §二.1 corrected index (non-target graph-context counts 0; non_target_first/non_target_recurrent added)",
            "context_counts_120b": {
                "negative_count_cells": index_negative_cells,
                "non_target_context_first_sum": index_nt_context_first,
                "non_target_context_recurrent_sum": index_nt_context_recurrent,
                "non_target_first_sum": index_nt_first,
                "non_target_recurrent_sum": index_nt_recurrent,
                "target_context_first_plus_recurrent_sum": index_target_context_total,
            },
        },
        "semantics": {
            "state": "only each stable source host's last-seen grid seg_index is stored; no GRU/model, no labels/predictions",
            "state_key": "raw Source IP string (stable real source host identity); validated per flow against prepared host_keys[src_idx]; per-window local host index never used",
            "expiry_windows": EXPIRY_WINDOWS,
            "expiry_rule": "gap > 60 -> history-expired; gap == 60 is readable/valid; gap == 61 is expired",
            "read_before_write": "read at window t sees only writes from strictly earlier windows; same-window write (gap 0) is invisible; update at t requires read at t",
            "reset": "state, last-seen clock, gap metadata and per-window bookkeeping clear at every continuous segment start (session/fold boundary); 12 resets",
            "empty_window": "clock advances by exactly one grid minute; no observations, no writes, no fabricated hosts; gaps count the empty minute",
            "write_from_zero": "first appearance or expired read -> write starts from zero (recorded as write_from_zero=true; prior placeholder state 0); valid read -> continues from prior state",
            "placeholder_state": "read state is last_seen+1 when readable (gap 1..60) else 0; this is a last-seen marker only, not a GRU hidden state",
            "not_gru": "no learned hidden state, no BPTT, no model training/evaluation; does not prove full GRU output equivalence or any model benefit",
        },
        "paths": {
            "full_grid": {
                "description": "all 1,481 grid windows in chronological segment order",
                "windows_processed": int(full["processed_windows"]),
                "resets": int(full["stats"]["reset_count"]),
                "empty_windows_processed": int(full["stats"]["empty_windows_processed"]),
                "reads_total": int(full["stats"]["reads_total"]),
                "writes_total": int(full["stats"]["updates_total"]),
                "writes_from_zero": int(full["stats"]["updates_from_zero"]),
                "expired_reads": int(full["stats"]["expired_reads"]),
                "blocked_same_window_reads": int(full["stats"]["blocked_same_window_reads"]),
                "target_windows_evaluated": 301,
                "target_host_evaluations": target_host_rows,
            },
            "truncated_at_last_target": {
                "description": "for each continuous segment, process from segment start through its last target window inclusive, then stop; skip tail windows after the last target",
                "windows_processed": truncated_processed,
                "resets": int(trunc["stats"]["reset_count"]),
                "empty_windows_processed": int(trunc["stats"]["empty_windows_processed"]),
                "reads_total": int(trunc["stats"]["reads_total"]),
                "writes_total": trunc_writes,
                "writes_from_zero": int(trunc["stats"]["updates_from_zero"]),
                "expired_reads": int(trunc["stats"]["expired_reads"]),
                "blocked_same_window_reads": int(trunc["stats"]["blocked_same_window_reads"]),
                "target_windows_evaluated": 301,
                "target_host_evaluations": target_host_rows,
                "skipped_tail_windows": skipped_tail_windows,
                "skipped_tail_observations": skipped_tail_obs,
                "skipped_tail_writes": skipped_writes,
            },
        },
        "agreement": agreement,
        "cold_start": {
            "oof_total": 704192,
            "first_seen": 16630,
            "first_seen_share": _share(16630.0, 704192.0),
            "first_seen_share_pct": 100.0 * _share(16630.0, 704192.0),
            "history_expired": 1510,
            "history_expired_share": _share(1510.0, 704192.0),
            "history_expired_share_pct": 100.0 * _share(1510.0, 704192.0),
            "still_usable_history": 686052,
            "still_usable_history_share": _share(686052.0, 704192.0),
            "still_usable_history_share_pct": 100.0 * _share(686052.0, 704192.0),
            "no_usable_state": 18140,
            "no_usable_state_share": _share(18140.0, 704192.0),
            "no_usable_state_share_pct": 100.0 * _share(18140.0, 704192.0),
            "definition": "first_seen = no earlier appearance of the source host in the same segment; expired = gap > 60; valid = 1 <= gap <= 60. first_seen (2.36%) and no-usable-state (first_seen + expired, ~2.58%) are reported separately.",
            "by_fold_class": cold_rows_json,
            "by_fold_class_activity": act.to_dict(orient="records"),
            "bruteforce_by_fold_activity": bf_rows,
            "fold_a_cold_start_attack_support": a_cold_attack,
            "fold_a_cold_start_total": a_cold_total,
            "fold_a_cold_start_only_normal": {"normal": a_cold_normal, "attack_labels_1_to_4": a_cold_attack},
            "fold_a_expired": {"total": a_expired_total, "attacks": a_expired_attack, "normal": int(f_a.loc[f_a["y"] == 0, "expired"].sum())},
            "fold_b_cold_start": {"total": b_cold_total, "attacks": b_cold_attack, "normal": int(f_b.loc[f_b["y"] == 0, "first_seen"].sum())},
            "fold_b_bruteforce": {
                "oof": int(len(bf_b)),
                "first_seen": bf_b_first_seen,
                "expired": bf_b_expired,
                "valid": int(bf_b["valid"].sum()),
                "by_activity": bf_activity,
                "ssh_patator": {"oof": int(len(bf_b_ssh)), "first_seen": int(bf_b_ssh["first_seen"].sum()), "expired": int(bf_b_ssh["expired"].sum()), "valid": int(bf_b_ssh["valid"].sum())},
                "ftp_patator": {"oof": int(len(bf_b_ftp)), "first_seen": int(bf_b_ftp["first_seen"].sum()), "expired": int(bf_b_ftp["expired"].sum()), "valid": int(bf_b_ftp["valid"].sum())},
                "detail": "all 89 fold_b BruteForce expired flows are SSH-Patator; FTP-Patator has 0 expired and 0 first-seen in fold_b",
            },
            "by_activity": pd.DataFrame(act_all_rows).to_dict(orient="records"),
        },
        "gap_buckets": {
            "definition": "gap = current seg_index - previous seg_index of the same stable source host in the same continuous segment, in full grid minutes including empty windows. Buckets: 1, 2-5, 6-15, 16-60, 61+; first_seen is separate. expired = gap 61+; valid = gap 1..60.",
            "by_fold_class": gap_rows_json,
            "exact_gap_60": {
                "oof_flows": int((flow["gap"] == 60).sum()),
                "expired": int(flow.loc[flow["gap"] == 60, "expired"].sum()),
                "valid": int(flow.loc[flow["gap"] == 60, "valid"].sum()),
                "target_host_pairs": int(len(gap60_hosts)),
                "all_target_host_pairs_valid": bool((~gap60_hosts["expired_host"].any()) if len(gap60_hosts) else True),
            },
            "exact_gap_61": {
                "oof_flows": int((flow["gap"] == 61).sum()),
                "expired": int(flow.loc[flow["gap"] == 61, "expired"].sum()),
                "valid": int(flow.loc[flow["gap"] == 61, "valid"].sum()),
                "target_host_pairs": int(len(gap61_hosts)),
                "all_target_host_pairs_expired": bool((~gap61_hosts["valid_host"].any()) if len(gap61_hosts) else True),
            },
            "boundary_60_61_by_fold_class": boundary_json,
            "target_host_pairs_gap_60_61": {
                "gap_60": int(len(gap60_hosts)),
                "gap_60_expired": int(gap60_hosts["expired_host"].sum()),
                "gap_60_valid": int(gap60_hosts["valid_host"].sum()),
                "gap_61": int(len(gap61_hosts)),
                "gap_61_expired": int(gap61_hosts["expired_host"].sum()),
                "gap_61_valid": int(gap61_hosts["valid_host"].sum()),
            },
            "target_host_pairs": {
                "total": target_host_rows,
                "first_seen": n_first_hosts,
                "expired": n_expired_hosts,
                "valid": n_valid_hosts,
                "write_from_zero": int(pair_t["write_from_zero_host"].sum()),
            },
        },
        "target_window_replay": {
            "rows": int(len(tw)),
            "full_vs_truncated_agree_rows": int(tw["all_agree"].sum()),
            "output": "results/p2/m4b_nograph_120b_20261231_1045/temporal/target_window_replay.csv",
        },
        "recommendation": {
            "statement": (
                "Full-grid and truncated-at-last-target last-seen replay agree on every target evaluation: "
                "301/301 target windows, 28,932/28,932 (target window, source host) pairs, and 704,192/704,192 "
                "OOF flow outcomes (history existence, gap, expiry mask, read/write-from-zero). For the lightweight "
                "last-seen history path, future development sequences may therefore narrow non-target updates to the "
                "528 pre-first + between observed windows (517 + 11), keep the 301 target windows and the empty "
                "clock-only window (830 processed windows), and skip the 651 tail windows (500,147 observations; "
                "not updating their host state) without changing any target history/expiry evaluation."
            ),
            "non_target_windows_recommended": 528,
            "non_target_windows_full_grid": 1179,
            "tail_windows_skipped": 651,
            "tail_observations_skipped": 500147,
            "does_not_prove": (
                "This does NOT prove full GRU output equivalence. A learned GRU hidden state, non-linear "
                "updates, BPTT/training trajectory, any pooling/normalization, or later use of tail-window "
                "flows could still change target outputs. Retain the full-grid audit and require an explicit "
                "full-grid vs truncated model replay (weights fixed) before claiming GRU equivalence; do not "
                "narrow training sequences on the basis of this lightweight check alone."
            ),
            "not_trained": "No GRU/G1/GAT model was trained; no temporal performance metric exists.",
        },
        "audit_118_comparison": {
            "cold_rows_compared": int(len(cmp)),
            "cold_cell_mismatches": cold_cell_mismatch,
            "windows_rows_after_last_sum": int(audit_windows["rows_after_last"].sum()),
            "windows_rows_through_last_sum": int(audit_windows["rows_through_last"].sum()),
        },
        "checks": {"total": n_checks, "passed": pass_count, "failed": n_checks - pass_count},
        "limitations": [
            "No GRU/model was trained; this is a last-seen availability replay, not a performance experiment.",
            "Agreement between full-grid and truncated paths is only for the lightweight last-seen semantics; it does not establish full GRU output equivalence.",
            "Coverage/history-availability does not imply GRU benefit; the 23-dim handcrafted history already exists.",
            "Time is schedule-supported, minute-start simulated, not packet-verified; no PCAP exists in the repository.",
            "Two folds share sessions, hosts and services; this is a two-fold development set only.",
            "fold_a has zero cold-start attack support and zero expired attack support; A-fold cold-start attack recall is not estimable.",
            "B-fold BruteForce expired support is 89 SSH-Patator flows only; B FTP-Patator has no expired/first-seen support.",
            "The 60-window expiry rule is a proposed state rule (E=60), not a tuned/validated performance choice; M3's handcrafted 23-dim history uses a separate 5-minute timeout and is not changed here.",
            "Target windows are the 301 strict-v2 prepared targets; non-target windows are not prepared graphs; no graph/feature build was added.",
        ],
        "outputs": [
            "temporal/host_window_pairs.csv",
            "temporal/target_host_replay.csv",
            "temporal/target_window_replay.csv",
            "temporal/replay_window_log.csv",
            "temporal/cold_start_by_fold_class.csv",
            "temporal/cold_start_by_fold_class_activity.csv",
            "temporal/cold_start_by_activity.csv",
            "temporal/gap_buckets_by_fold_class.csv",
            "temporal/gap_buckets_long.csv",
            "temporal/gap_boundary_60_61.csv",
            "temporal/bruteforce_by_fold_activity.csv",
            "temporal/replay_summary.json",
            "temporal/replay_checks.json",
        ],
    }
    with open(TEMPORAL_DIR / "replay_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    with open(TEMPORAL_DIR / "replay_checks.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2, default=_json_default)

    elapsed = time.time() - t0
    print(
        f"full_windows={full['processed_windows']} truncated_windows={truncated_processed} "
        f"target_host_evals={target_host_rows} target_windows=301 oof={len(flow)} "
        f"first_seen=16630 expired=1510 valid=686052 agreement_mismatches={target_host_mismatch + int((~tw['all_agree']).sum()) + int((~flow['flow_agree_all']).sum())} "
        f"checks_pass={pass_count}/{n_checks} elapsed_s={elapsed:.1f}"
    )
    print(
        f"gap60_flows={int((flow['gap'] == 60).sum())} gap61_flows={int((flow['gap'] == 61).sum())} "
        f"gap60_hosts={len(gap60_hosts)} gap61_hosts={len(gap61_hosts)} skipped_tail_windows={skipped_tail_windows} "
        f"skipped_tail_obs={skipped_tail_obs} truncated_writes={trunc_writes}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
