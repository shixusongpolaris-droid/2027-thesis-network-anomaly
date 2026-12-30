#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the P2 raw observation/label layer (docs/109 issue 3).

Run individually:
    .venv/bin/python -B -m unittest tests.p2.test_raw_labels -v
Run via discover:
    .venv/bin/python -B -m unittest discover -s tests/p2 -p "test_*.py" -v
Emit synthetic invariance fingerprints for the audit run:
    .venv/bin/python -B tests/p2/test_raw_labels.py --checks-out <path>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import run_stream  # noqa: E402
from scripts.p2.graph import build_window_graph, graph_fingerprint  # noqa: E402
from scripts.p2.raw_observations import (  # noqa: E402
    CLASSES,
    LABEL_COLUMNS,
    MASK_COLUMNS,
    OBSERVATION_COLUMNS,
    attach_labels,
    load_raw_observations,
    observation_fingerprint,
)

RAW_COLS = [
    "Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port",
    "Protocol", "Timestamp", "Flow Duration", "Total Fwd Packets", "Total Bwd Packets",
    "Flow Bytes/s", "Label",
]
FEATURES = ["Flow Duration", "Total Fwd Packets", "Total Bwd Packets", "Flow Bytes/s"]
TUE = "Tuesday-WorkingHours.pcap_ISCX.csv"
WED = "Wednesday-workingHours.pcap_ISCX.csv"
LABEL_MAP_PATH = ROOT / "datasets/CICIDS2017_clean/label_mapping.csv"


def _row(
    fid: str, src: str, dst: str, port: int, ts: str, dur: int, fwd: int, bwd: int,
    bps: float, label: str, sport: int = 40000, proto: int = 6,
) -> List[str]:
    return [
        fid, src, str(sport), dst, str(port), str(proto), ts,
        str(dur), str(fwd), str(bwd), str(bps), label,
    ]


def _base_tue() -> List[List[str]]:
    return [
        _row("f1", "10.0.0.1", "10.0.0.2", 80, "4/7/2017 9:00", 1000, 1, 0, 10.0, "BENIGN"),
        _row("f2", "10.0.0.3", "10.0.0.2", 443, "4/7/2017 9:00", 2000, 2, 1, 20.0, "PortScan"),
        _row("f3", "10.0.0.1", "10.0.0.4", 22, "4/7/2017 9:01", 3000, 3, 2, 30.0, "BENIGN"),
        # Exact duplicate of the previous row (same non-label columns, same label).
        _row("f3", "10.0.0.1", "10.0.0.4", 22, "4/7/2017 9:01", 3000, 3, 2, 30.0, "BENIGN"),
        _row("f5", "10.0.0.5", "10.0.0.6", 8080, "4/7/2017 9:02", 4000, 4, 3, 40.0, "FTP-Patator"),
        _row("f6", "10.0.0.6", "10.0.0.7", 53, "4/7/2017 9:10", 5000, 5, 4, 50.0, "BENIGN"),
    ]


def _base_wed() -> List[List[str]]:
    return [
        _row("g1", "10.0.0.7", "10.0.0.8", 80, "5/7/2017 9:00", 6000, 6, 5, 60.0, "Web Attack - XSS"),
        _row("g2", "10.0.0.9", "10.0.0.8", 443, "5/7/2017 9:00", 7000, 7, 6, 70.0, "BENIGN"),
    ]


def _label_map() -> Dict[str, str]:
    lm = pd.read_csv(LABEL_MAP_PATH)
    return {str(k): str(v) for k, v in lm.set_index(lm.columns[0])[lm.columns[1]].items()}


def _write_csv(path: Path, rows: Sequence[Sequence[Any]]) -> None:
    with open(path, "w", newline="", encoding="latin-1") as f:
        w = csv.writer(f)
        w.writerow(RAW_COLS)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])


@contextmanager
def _loaded(tue_rows: Sequence[Sequence[Any]], wed_rows: Sequence[Sequence[Any]]):
    sessions = []
    if tue_rows is not None:
        sessions.append(TUE)
    if wed_rows is not None:
        sessions.append(WED)
    with tempfile.TemporaryDirectory() as td:
        raw_dir = Path(td) / "raw"
        raw_dir.mkdir()
        if tue_rows is not None:
            _write_csv(raw_dir / TUE, tue_rows)
        if wed_rows is not None:
            _write_csv(raw_dir / WED, wed_rows)
        cfg = {
            "inputs": {
                "raw_dir": str(raw_dir),
                "sessions": sessions,
                "label_mapping": str(LABEL_MAP_PATH),
            },
            "clock": {"shift_cutoff_hour": 6, "shift_hours": 12},
        }
        yield load_raw_observations(cfg, feature_cols=FEATURES, verbose=False), cfg


def _labels_frame(raw: dict) -> pd.DataFrame:
    o = raw["observations"]
    return o[["file", "record", "raw_label"]].rename(columns={"raw_label": "Label"}).copy()


def _sha256_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _signatures(raw: dict) -> Dict[str, Any]:
    """Observation, graph, history and reset signatures from raw-layer output."""
    obs = raw["observations"]
    x76 = raw["x76"]
    graph_fps = []
    reset_points = []
    n_visible = {}
    temporal_hashes = []
    graph_flow_keys = {}
    sessions = obs["session"].drop_duplicates().tolist()
    for sess in sessions:
        f = obs[obs["session"] == sess].sort_values("row_id").reset_index(drop=True)
        sess_ids = f["row_id"].to_numpy()
        x_sess = x76[sess_ids]
        wmin = f["flow_start_window"].min()
        wmax = f["flow_start_window"].max()
        grid = pd.date_range(wmin, wmax, freq="1min")
        split_map = {w: ("train" if i < 2 else "val") for i, w in enumerate(grid)}
        feats, meta = run_stream(
            f, grid, session=sess, mode="offline", split_by_window=split_map,
            dominant_by_window=None, timeout_min=5,
        )
        temporal_hashes.append(_sha256_array(feats))
        resets = [
            (str(r.window_start), bool(r.reset), str(r.reset_reason))
            for r in meta.itertuples()
        ]
        # A gapped grid exercises the >5 minute timeout reset without changing flows.
        gapped = sorted(f["flow_start_window"].unique().tolist())
        split_gap = {w: ("train" if i < 2 else "val") for i, w in enumerate(gapped)}
        _feats_gap, meta_gap = run_stream(
            f, gapped, session=sess, mode="offline", split_by_window=split_gap,
            dominant_by_window=None, timeout_min=5,
        )
        gap_resets = [
            (str(r.window_start), bool(r.reset), str(r.reset_reason))
            for r in meta_gap.itertuples()
        ]
        reset_points.append({"session": sess, "full_grid": resets, "gapped_grid": gap_resets})
        n_visible[sess] = {str(r.window_start): int(r.n_visible) for r in meta.itertuples()}
        for w in sorted(f["flow_start_window"].unique()):
            m = (f["flow_start_window"] == w).to_numpy()
            sub = f.loc[m]
            g = build_window_graph(
                sub,
                window_start=w,
                session=sess,
                flow_x=x_sess[m],
                temporal=feats[m],
                y=sub["y"].to_numpy(),
                flow_keys=list(zip(sub["session"], sub["record"])),
            )
            graph_fps.append({
                "session": sess,
                "window": str(w),
                "fingerprint": graph_fingerprint(g, include_y=False),
                "include_y_fingerprint": graph_fingerprint(g, include_y=True),
                "flow_keys": [(str(a), int(b)) for a, b in g.flow_keys],
                "n_flows": int(g.n_flows),
            })
            graph_flow_keys[f"{sess}:{w}"] = [(str(a), int(b)) for a, b in g.flow_keys]
    return {
        "observation_fingerprint": observation_fingerprint(obs),
        "x76_sha256": _sha256_array(x76),
        "temporal_sha256": temporal_hashes,
        "reset_points": reset_points,
        "graph_fingerprints": graph_fps,
        "graph_flow_keys": graph_flow_keys,
        "n_visible": n_visible,
    }


def _signatures_with(base: dict, obs: pd.DataFrame) -> Dict[str, Any]:
    """Signatures for a label-edited observations frame keeping base x76."""
    return _signatures({**base, "observations": obs, "x76": base["x76"]})


def _old_label_including_dedup_keep_count(rows: Sequence[Sequence[Any]]) -> int:
    """Simulate the old M2 hash+drop_duplicates(full raw row including Label)."""
    df = pd.DataFrame(list(rows), columns=RAW_COLS)
    df = df.dropna(subset=["Flow ID", "Label"])
    hashes = pd.util.hash_pandas_object(df, index=False)
    return int(pd.Series(hashes).nunique())


def _non_label_non_mask_columns() -> List[str]:
    return [
        c for c in OBSERVATION_COLUMNS
        if c not in LABEL_COLUMNS and c not in MASK_COLUMNS and c != "row_id"
    ]


class RawLabelContextTests(unittest.TestCase):
    """Tests 1-4: label association is separate from observation processing."""

    def test_01_missing_label_stays_in_context_and_is_supervised_as_missing(self):
        with _loaded(_base_tue(), _base_wed()) as (base, cfg):
            obs = base["observations"]
            labels = _labels_frame(base)
            # Record 2 is the first Tuesday flow.  Empty its label.
            self.assertEqual(int(labels.loc[labels["record"] == 2, "file"].map({TUE: 0, WED: 1}).iloc[0]), 0)
            labels.loc[(labels["file"] == TUE) & (labels["record"] == 2), "Label"] = ""
            missing = attach_labels(obs, labels, _label_map())
            row = missing[(missing["file"] == TUE) & (missing["record"] == 2)].iloc[0]
            self.assertEqual(row["label_status"], "missing")
            self.assertEqual(int(row["y"]), -1)
            self.assertFalse(bool(row["label_valid"]))
            self.assertFalse(bool(row["scorable"]))
            self.assertTrue(bool(row["context_only"]) is False)
            self.assertTrue(bool(row["canonical"]))
            self.assertTrue(bool(row["obs_valid"]))
            # It is retained in observations/context, including its window's graph.
            self.assertIn(2, missing.loc[missing["session"] == "Tue", "record"].tolist())
            sig_base = _signatures(base)
            sig_missing = _signatures_with(base, missing)
            self.assertEqual(sig_missing["observation_fingerprint"], sig_base["observation_fingerprint"])
            self.assertEqual(sig_missing["x76_sha256"], sig_base["x76_sha256"])
            self.assertEqual(sig_missing["temporal_sha256"], sig_base["temporal_sha256"])
            self.assertEqual(sig_missing["reset_points"], sig_base["reset_points"])
            self.assertEqual(
                [g["fingerprint"] for g in sig_missing["graph_fingerprints"]],
                [g["fingerprint"] for g in sig_base["graph_fingerprints"]],
            )
            self.assertEqual(sig_missing["graph_flow_keys"], sig_base["graph_flow_keys"])
            key = "Tue:2017-07-04 09:00:00"
            self.assertEqual(sig_missing["n_visible"]["Tue"]["2017-07-04 09:00:00"], 2)
            self.assertIn(("Tue", 2), sig_missing["graph_flow_keys"][key])
            # Filling the label later changes only label/mask fields.
            filled_labels = labels.copy()
            filled_labels.loc[(filled_labels["file"] == TUE) & (filled_labels["record"] == 2), "Label"] = "BENIGN"
            filled = attach_labels(obs, filled_labels, _label_map())
            sig_filled = _signatures_with(base, filled)
            self.assertEqual(sig_filled["observation_fingerprint"], sig_missing["observation_fingerprint"])
            self.assertEqual(sig_filled["graph_flow_keys"], sig_missing["graph_flow_keys"])
            self.assertEqual(sig_filled["temporal_sha256"], sig_missing["temporal_sha256"])
            self.assertEqual(sig_filled["reset_points"], sig_missing["reset_points"])
            self.assertEqual(
                filled.loc[(filled["file"] == TUE) & (filled["record"] == 2), "label_status"].iloc[0], "ok"
            )
            ncols = _non_label_non_mask_columns()
            self.assertTrue(missing[ncols].equals(filled[ncols]))
            self.assertTrue(missing["exact_dup_group"].equals(filled["exact_dup_group"]))
            self.assertTrue(missing["canonical"].equals(filled["canonical"]))
            self.assertTrue(missing["context_only"].equals(filled["context_only"]))

    def test_02_duplicate_label_conflict_retained_context_canonical_not_scorable(self):
        with _loaded(_base_tue(), _base_wed()) as (base, cfg):
            obs = base["observations"]
            # Tuesday records 4 and 5 are the exact duplicate group.  Give the
            # noncanonical copy a different valid label.
            labels_conflict = _labels_frame(base)
            labels_conflict.loc[(labels_conflict["file"] == TUE) & (labels_conflict["record"] == 5), "Label"] = "PortScan"
            conflict = attach_labels(obs, labels_conflict, _label_map())
            g = conflict[conflict["is_exact_dup"] & (conflict["session"] == "Tue")]
            self.assertEqual(sorted(g["record"].tolist()), [4, 5])
            self.assertEqual(sorted(g["exact_dup_rank"].tolist()), [1, 2])
            canon = g[g["exact_dup_rank"] == 1].iloc[0]
            copy = g[g["exact_dup_rank"] == 2].iloc[0]
            self.assertTrue(bool(canon["canonical"]))
            self.assertFalse(bool(copy["canonical"]))
            self.assertTrue(bool(copy["context_only"]))
            self.assertTrue(bool(canon["label_conflict"]))
            self.assertTrue(bool(copy["label_conflict"]))
            self.assertFalse(bool(canon["scorable"]))
            self.assertFalse(bool(copy["scorable"]))
            # All rows remain in observations/context and in the graph.
            self.assertEqual(int(conflict[(conflict["session"] == "Tue") & (conflict["flow_start_window"] == pd.Timestamp("2017-07-04 09:01"))].shape[0]), 2)
            # Same observations with identical labels: only label/mask fields differ.
            labels_same = _labels_frame(base)
            labels_same.loc[(labels_same["file"] == TUE) & (labels_same["record"] == 5), "Label"] = "BENIGN"
            same = attach_labels(obs, labels_same, _label_map())
            sig_conflict = _signatures_with(base, conflict)
            sig_same = _signatures_with(base, same)
            self.assertEqual(sig_conflict["observation_fingerprint"], sig_same["observation_fingerprint"])
            self.assertEqual(sig_conflict["x76_sha256"], sig_same["x76_sha256"])
            self.assertEqual(sig_conflict["graph_flow_keys"], sig_same["graph_flow_keys"])
            self.assertEqual(
                [g["fingerprint"] for g in sig_conflict["graph_fingerprints"]],
                [g["fingerprint"] for g in sig_same["graph_fingerprints"]],
            )
            self.assertEqual(sig_conflict["temporal_sha256"], sig_same["temporal_sha256"])
            self.assertEqual(sig_conflict["reset_points"], sig_same["reset_points"])
            same_g = same[same["is_exact_dup"] & (same["session"] == "Tue")]
            same_canon = same_g[same_g["exact_dup_rank"] == 1].iloc[0]
            self.assertFalse(bool(same_canon["label_conflict"]))
            self.assertTrue(bool(same_canon["scorable"]))
            self.assertFalse(bool(same_g[same_g["exact_dup_rank"] == 2].iloc[0]["scorable"]))
            ncols = _non_label_non_mask_columns()
            self.assertTrue(conflict[ncols].equals(same[ncols]))
            self.assertTrue(conflict["exact_dup_group"].equals(same["exact_dup_group"]))
            self.assertTrue(conflict["exact_dup_rank"].equals(same["exact_dup_rank"]))
            self.assertTrue(conflict["canonical"].equals(same["canonical"]))
            self.assertTrue(conflict["context_only"].equals(same["context_only"]))

    def test_03_label_permutation_changes_only_labels_and_masks(self):
        with _loaded(_base_tue(), _base_wed()) as (base, cfg):
            obs = base["observations"]
            labels = _labels_frame(base)
            cycle = ["BENIGN", "PortScan", "DoS Hulk", "FTP-Patator", "Web Attack - XSS"]
            labels["Label"] = [cycle[i % len(cycle)] for i in range(len(labels))]
            permuted = attach_labels(obs, labels, _label_map())
            sig_base = _signatures(base)
            sig_perm = _signatures_with(base, permuted)
            self.assertEqual(sig_perm["observation_fingerprint"], sig_base["observation_fingerprint"])
            self.assertEqual(sig_perm["x76_sha256"], sig_base["x76_sha256"])
            self.assertEqual(
                [g["fingerprint"] for g in sig_perm["graph_fingerprints"]],
                [g["fingerprint"] for g in sig_base["graph_fingerprints"]],
            )
            self.assertEqual(sig_perm["graph_flow_keys"], sig_base["graph_flow_keys"])
            self.assertEqual(sig_perm["temporal_sha256"], sig_base["temporal_sha256"])
            self.assertEqual(sig_perm["reset_points"], sig_base["reset_points"])
            # y changed (labels are not trivially identical) while observation
            # columns and duplicate structure are unchanged.
            self.assertFalse(np.array_equal(obs["y"].to_numpy(), permuted["y"].to_numpy()))
            ncols = _non_label_non_mask_columns()
            self.assertTrue(obs[ncols].equals(permuted[ncols]))
            self.assertTrue(obs["exact_dup_group"].equals(permuted["exact_dup_group"]))
            self.assertTrue(obs["canonical"].equals(permuted["canonical"]))
            self.assertTrue(obs["context_only"].equals(permuted["context_only"]))
            self.assertTrue(obs["is_exact_dup"].equals(permuted["is_exact_dup"]))

    def test_04_exact_duplicates_retained_and_old_label_dependent_dedup_comparison(self):
        with _loaded(_base_tue(), _base_wed()) as (base, cfg):
            obs = base["observations"]
            dup = obs[obs["is_exact_dup"] & (obs["session"] == "Tue")]
            self.assertEqual(dup["record"].tolist(), [4, 5])
            self.assertEqual(dup["exact_dup_group"].nunique(), 1)
            canon = obs[(obs["file"] == TUE) & (obs["record"] == 4)].iloc[0]
            copy = obs[(obs["file"] == TUE) & (obs["record"] == 5)].iloc[0]
            self.assertTrue(bool(canon["canonical"]))
            self.assertTrue(bool(copy["context_only"]))
            self.assertTrue(bool(canon["scorable"]))
            self.assertFalse(bool(copy["scorable"]))
            self.assertEqual(int(dup["exact_dup_rank"].min()), 1)
            self.assertEqual(int(dup["exact_dup_rank"].max()), 2)
            self.assertEqual(int(base["raw_summary"]["duplicates"]["groups"]), 1)
            self.assertEqual(int(base["raw_summary"]["duplicates"]["extra_rows"]), 1)

            # Label edits of the duplicate group do not change grouping/masks.
            labels = _labels_frame(base)
            labels.loc[(labels["file"] == TUE) & (labels["record"] == 5), "Label"] = "PortScan"
            edited = attach_labels(obs, labels, _label_map())
            cols = ["exact_dup_group", "exact_dup_rank", "canonical", "context_only", "is_exact_dup", "obs_valid"]
            self.assertTrue(obs[cols].equals(edited[cols]))
            # Conflict flag/scorable may change, but rows and keys stay.
            self.assertTrue(bool(edited.loc[(edited["file"] == TUE) & (edited["record"] == 4), "label_conflict"].iloc[0]))
            self.assertFalse(bool(edited.loc[(edited["file"] == TUE) & (edited["record"] == 4), "scorable"].iloc[0]))
            self.assertEqual(observation_fingerprint(edited), observation_fingerprint(obs))

            # Compare old label-including hash dedup vs new label-free grouping.
            rows_same = _base_tue()
            old_keep_same = _old_label_including_dedup_keep_count(rows_same)
            self.assertEqual(old_keep_same, len(rows_same) - 1)  # old drops one copy
            rows_diff = [list(r) for r in rows_same]
            rows_diff[3][-1] = "PortScan"  # mutate the duplicate copy's Label only
            old_keep_diff = _old_label_including_dedup_keep_count(rows_diff)
            self.assertEqual(old_keep_diff, len(rows_diff))  # old keeps both once labels differ

            # New label-free grouping is identical in both cases; canonical stays
            # the same and only the conflict mask changes.
            with _loaded(rows_diff, _base_wed()) as (loaded_diff, _cfg):
                diff_dup = loaded_diff["observations"]
                diff_dup = diff_dup[diff_dup["is_exact_dup"] & (diff_dup["session"] == "Tue")]
                self.assertEqual(diff_dup["record"].tolist(), [4, 5])
                self.assertEqual(
                    sorted(diff_dup["exact_dup_rank"].tolist()), [1, 2]
                )
                self.assertEqual(diff_dup["exact_dup_group"].nunique(), 1)
                self.assertTrue(bool(diff_dup.loc[diff_dup["exact_dup_rank"] == 1, "canonical"].iloc[0]))
                self.assertTrue(bool(diff_dup.loc[diff_dup["exact_dup_rank"] == 1, "label_conflict"].iloc[0]))
                self.assertFalse(bool(diff_dup.loc[diff_dup["exact_dup_rank"] == 1, "scorable"].iloc[0]))
                self.assertFalse(bool(diff_dup.loc[diff_dup["exact_dup_rank"] == 2, "scorable"].iloc[0]))
                self.assertEqual(
                    diff_dup["exact_dup_rank"].tolist(),
                    dup["exact_dup_rank"].tolist(),
                )
                self.assertEqual(
                    diff_dup["exact_dup_group"].tolist(),
                    dup["exact_dup_group"].tolist(),
                )
                self.assertEqual(
                    observation_fingerprint(loaded_diff["observations"]),
                    observation_fingerprint(obs),
                )


class RawRecordKeyAndAuditTests(unittest.TestCase):
    """Test 5: fixed raw record keys, label-free validity, missing/conflict counts."""

    def _rows(self, blank_has_label: bool = True) -> List[List[str]]:
        blank_label = "BENIGN" if blank_has_label else ""
        return [
            _row("a", "10.0.0.1", "10.0.0.2", 80, "4/7/2017 9:00", 1000, 1, 0, 10.0, "BENIGN"),          # rec 2 valid
            [""] * (len(RAW_COLS) - 1) + [blank_label],                                                   # rec 3 blank
            _row("b", "10.0.0.3", "10.0.0.2", 443, "4/7/2017 9:00", 2000, 2, 1, 20.0, ""),               # rec 4 label missing
            _row("c", "10.0.0.1", "10.0.0.4", 22, "4/7/2017 9:01", 3000, 3, 2, 30.0, "NotALabel"),      # rec 5 unknown
            _row("d", "10.0.0.5", "10.0.0.6", 8080, "4/7/2017 9:01", 4000, 4, 3, 40.0, "Heartbleed"),   # rec 6 out of scope
            _row("e", "10.0.0.7", "10.0.0.8", 80, "4/7/2017 9:02", 5000, 5, 4, 50.0, "BENIGN"),         # rec 7 duplicate A
            _row("e", "10.0.0.7", "10.0.0.8", 80, "4/7/2017 9:02", 5000, 5, 4, 50.0, "PortScan"),       # rec 8 duplicate B
            _row("f", "10.0.0.9", "10.0.0.2", 53, "", 6000, 6, 5, 60.0, "BENIGN"),                      # rec 9 missing timestamp
            _row("", "10.0.0.9", "10.0.0.2", 53, "4/7/2017 9:03", 7000, 7, 6, 70.0, "BENIGN"),          # rec 10 missing flow id
            _row("g", "10.0.0.9", "10.0.0.2", 53, "not-a-date", 8000, 8, 7, 80.0, "BENIGN"),            # rec 11 bad timestamp
            [""] * (len(RAW_COLS) - 1) + [blank_label],                                                   # rec 12 blank
        ]

    def test_05_fixed_record_keys_invalid_blank_rows_and_label_counts(self):
        rows = self._rows(blank_has_label=True)
        with _loaded(rows, None) as (raw, cfg):
            obs = raw["observations"]
            self.assertEqual(sorted(obs["record"].tolist()), [2, 4, 5, 6, 7, 8])
            self.assertTrue((obs["session"] == "Tue").all())
            self.assertTrue((obs["file"] == TUE).all())
            self.assertTrue(not obs.duplicated(["session", "record"]).any())
            self.assertEqual(obs["row_id"].tolist(), list(range(len(obs))))
            s = raw["raw_summary"]
            self.assertEqual(int(s["raw_rows_total"]), 11)
            self.assertEqual(int(s["observation_rows"]), 6)
            self.assertEqual(int(s["excluded_raw_rows"]), 5)
            self.assertEqual(
                s["excluded_reason_counts"],
                {"blank_all_observation_columns": 2, "missing_timestamp": 1, "missing_flow_id": 1, "unparseable_timestamp": 1},
            )
            # Blank rows are excluded from observation columns alone, even though
            # record 3 carries a non-empty Label.
            self.assertNotIn(3, obs["record"].tolist())
            self.assertNotIn(12, obs["record"].tolist())
            self.assertEqual(raw["raw_records"]["record_key_rule"].split(";")[0], "record = original CSV data row index + 2 (1-based data row + header)")
            self.assertTrue(raw["raw_records"]["record_key_unique_within_file"])
            self.assertEqual(int(raw["raw_records"]["excluded_reason_counts"]["blank_all_observation_columns"]), 2)
            # Labels: missing 1, unknown 1, out-of-scope 1, valid 3; one conflict group/2 rows.
            self.assertEqual(int(s["label"]["missing"]), 1)
            self.assertEqual(int(s["label"]["unknown"]), 1)
            self.assertEqual(int(s["label"]["out_of_scope"]), 1)
            self.assertEqual(int(s["label"]["valid"]), 3)
            self.assertEqual(int(s["label"]["conflict_groups"]), 1)
            self.assertEqual(int(s["label"]["conflict_rows"]), 2)
            by_rec = obs.set_index("record")
            self.assertEqual(by_rec.loc[4, "label_status"], "missing")
            self.assertEqual(int(by_rec.loc[4, "y"]), -1)
            self.assertEqual(by_rec.loc[5, "label_status"], "unknown")
            self.assertEqual(int(by_rec.loc[5, "y"]), -1)
            self.assertEqual(by_rec.loc[6, "label_status"], "out_of_scope")
            self.assertEqual(int(by_rec.loc[6, "y"]), -1)
            self.assertFalse(bool(by_rec.loc[6, "label_valid"]))
            self.assertEqual(by_rec.loc[7, "raw_label"], "BENIGN")
            self.assertEqual(by_rec.loc[8, "raw_label"], "PortScan")
            # Duplicate group records 7/8: canonical 7, noncanonical 8, conflict.
            self.assertEqual(sorted(obs.loc[obs["is_exact_dup"], "record"].tolist()), [7, 8])
            dup_only = obs[obs["is_exact_dup"]]
            self.assertEqual(int(dup_only.loc[dup_only["exact_dup_rank"] == 1, "record"].iloc[0]), 7)
            self.assertEqual(int(dup_only.loc[dup_only["exact_dup_rank"] == 2, "record"].iloc[0]), 8)
            self.assertTrue(bool(by_rec.loc[7, "label_conflict"]))
            self.assertFalse(bool(by_rec.loc[7, "scorable"]))
            self.assertTrue(bool(by_rec.loc[8, "context_only"]))
            self.assertFalse(bool(by_rec.loc[8, "scorable"]))
            # Only record 2 is scorable here (records 4/5/6 invalid labels; 7 conflict; 8 context copy).
            self.assertEqual(int(s["scorable_rows"]), 1)
            self.assertEqual(int(s["canonical_rows"]), 5)
            # Record key == CSV data row index + 2 for every kept row.
            expected_records = {2, 4, 5, 6, 7, 8}
            self.assertEqual(set(obs["record"].tolist()), expected_records)

        # Same validity when the invalid rows' Labels are blank instead of BENIGN:
        # observation keys/fingerprint and invalid counts must not change.
        with _loaded(self._rows(blank_has_label=False), None) as (raw2, _cfg):
            obs2 = raw2["observations"]
            self.assertEqual(obs2["record"].tolist(), [2, 4, 5, 6, 7, 8])
            self.assertEqual(observation_fingerprint(obs2), observation_fingerprint(raw["observations"]))
            self.assertTrue(raw2["x76"].shape == raw["x76"].shape)
            self.assertTrue(np.array_equal(raw2["x76"], raw["x76"]))
            self.assertEqual(raw2["raw_summary"]["excluded_reason_counts"], {"blank_all_observation_columns": 2, "missing_timestamp": 1, "missing_flow_id": 1, "unparseable_timestamp": 1})
            self.assertEqual(raw2["raw_summary"]["excluded_raw_rows"], 5)


_REAL_CACHE: Optional[dict] = None


def _real_result() -> dict:
    global _REAL_CACHE
    if _REAL_CACHE is None:
        cfg = yaml.safe_load((ROOT / "configs/p2/features.yaml").read_text(encoding="utf-8"))
        _REAL_CACHE = load_raw_observations(cfg, verbose=False)
    return _REAL_CACHE


class RealRawAuditTests(unittest.TestCase):
    """Test 6: real raw audit against current CICIDS2017 data."""

    @classmethod
    def setUpClass(cls):
        cls.raw = _real_result()
        cls.obs = cls.raw["observations"]
        cls.s = cls.raw["raw_summary"]

    def test_06_real_counts_and_old_scored_overlap(self):
        raw, obs, s = self.raw, self.obs, self.s
        self.assertEqual(int(s["raw_rows_total"]), 2109792)
        self.assertEqual(int(s["observation_rows"]), 1821190)
        self.assertEqual(len(obs), 1821190)
        self.assertEqual(int(s["excluded_raw_rows"]), 288602)
        self.assertEqual(s["excluded_reason_counts"].get("blank_all_observation_columns"), 288602)
        self.assertEqual(
            s["raw_rows_by_file"],
            {
                TUE: 445909,
                WED: 692703,
                "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": 458968,
                "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": 286467,
                "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": 225745,
            },
        )
        self.assertEqual(s["excluded_rows_by_file"]["Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"], 288602)
        # x76 alignment/shape.
        self.assertEqual(raw["x76"].shape, (1821190, 76))
        self.assertEqual(raw["x76"].dtype, np.float32)
        self.assertEqual(len(raw["features76"]), 76)
        self.assertEqual(len(set(raw["features76"])), 76)
        self.assertEqual(int(s["x76_shape"][0]), len(obs))
        # Labels: 0 missing, 0 unknown, 11 out-of-scope (Heartbleed), 0 conflicts.
        self.assertEqual(int(s["label"]["missing"]), 0)
        self.assertEqual(int(s["label"]["unknown"]), 0)
        self.assertEqual(int(s["label"]["out_of_scope"]), 11)
        self.assertEqual(int(s["label"]["valid"]), 1821179)
        self.assertEqual(int(s["label"]["conflict_groups"]), 0)
        self.assertEqual(int(s["label"]["conflict_rows"]), 0)
        self.assertEqual(raw["label_audit"]["status_counts"], {"ok": 1821179, "out_of_scope": 11})
        self.assertEqual(raw["label_audit"]["y_counts"]["-1"], 11)
        # Exact duplicates / canonical / context-only.
        d = s["duplicates"]
        self.assertEqual(int(d["groups"]), 14)
        self.assertEqual(int(d["rows_in_groups"]), 39)
        self.assertEqual(int(d["extra_rows"]), 25)
        self.assertEqual(int(d["canonical_rows"]), 1821165)
        self.assertEqual(int(d["context_only_rows"]), 25)
        self.assertEqual(int(d["label_conflict_groups"]), 0)
        self.assertEqual(int(s["canonical_rows"]), 1821165)
        self.assertEqual(int(s["context_only_rows"]), 25)
        self.assertEqual(int(s["scorable_rows"]), 1821154)
        self.assertEqual(int((~obs["canonical"]).sum()), 25)
        self.assertEqual(int((obs["is_exact_dup"]).sum()), 39)
        # Noncanonical copies are exactly the 25 context-only rows and never scorable.
        self.assertTrue((obs.loc[~obs["canonical"], "context_only"]).all())
        self.assertFalse((obs.loc[obs["context_only"], "scorable"]).any())
        # Time precision: seconds are zero for valid observations.
        self.assertEqual(int(raw["time_precision_audit"]["valid_seconds_nonzero"]), 0)
        self.assertEqual(int(raw["time_precision_audit"]["microseconds_nonzero_valid"]), 0)
        self.assertEqual(int(obs["seconds_nonzero"].sum()), 0)
        # Old scored overlap: all 704,738 keys canonical and scorable.
        ov = s["old_scored_overlap"]
        self.assertTrue(ov["available"])
        self.assertEqual(int(ov["n_old_keys"]), 704738)
        self.assertEqual(int(ov["matched"]), 704738)
        self.assertEqual(int(ov["unmatched"]), 0)
        self.assertEqual(int(ov["matched_canonical"]), 704738)
        self.assertEqual(int(ov["matched_noncanonical"]), 0)
        self.assertEqual(int(ov["matched_scorable"]), 704738)
        self.assertEqual(int(ov["matched_duplicate_group_members"]), 6)
        self.assertEqual(int(ov["matched_extra_duplicate_copies"]), 0)
        self.assertEqual(int(ov["old_y_mismatch"]), 0)
        self.assertEqual(int(ov["old_window_mismatch"]), 0)
        self.assertEqual(ov["split_counts"], {"test": 280401, "val": 222617, "train": 201720})
        dg = raw["duplicate_groups"]
        self.assertEqual(len(dg), 39)
        self.assertEqual(int(dg["in_old_scored"].sum()), 6)
        self.assertTrue(dg.loc[dg["in_old_scored"], "canonical"].all())
        self.assertFalse(dg.loc[dg["in_old_scored"], "context_only"].any())
        # Invariants from the loader.
        ch = raw["checks"]
        for key in [
            "observation_fingerprint_unchanged_by_label_attach",
            "row_id_contiguous",
            "unique_session_record",
            "canonical_plus_context_only_equals_observations",
            "label_valid_implies_y_ge_0",
            "scorable_matches_definition",
            "old_scored_all_matched",
            "old_scored_all_canonical",
            "old_scored_all_scorable",
        ]:
            self.assertTrue(ch[key], key)
        self.assertEqual(int(ch["old_scored_extra_duplicate_copies"]), 0)
        self.assertEqual(int(ch["duplicate_extra_rows_dropped"]), 0)
        # Observation identity/order is sorted deterministically.
        order = obs[["flow_start", "session", "record"]].sort_values(
            ["flow_start", "session", "record"], kind="stable"
        ).index
        self.assertTrue(np.array_equal(order.to_numpy(), np.arange(len(obs))))

    def test_07_real_label_edit_only_changes_labels_masks_not_observation_identity(self):
        raw, obs = self.raw, self.obs
        # Mutate one noncanonical duplicate copy's label on the real data and
        # verify observation identity/keys and dedup grouping remain unchanged.
        dg = raw["duplicate_groups"]
        copy = dg[dg["exact_dup_rank"] > 1].iloc[0]
        labels = obs[["file", "record", "raw_label"]].rename(columns={"raw_label": "Label"}).copy()
        mask = (labels["file"] == copy["file"]) & (labels["record"] == int(copy["record"]))
        self.assertEqual(int(mask.sum()), 1)
        labels.loc[mask, "Label"] = "PortScan" if copy["raw_label"] != "PortScan" else "BENIGN"
        edited = attach_labels(obs, labels, _label_map())
        cols = ["exact_dup_group", "exact_dup_rank", "canonical", "context_only", "is_exact_dup", "obs_valid", "scorable"]
        # exact_dup_group and canonical/context_only/obs_valid are invariant;
        # conflict/scorable may legitimately change for that group.
        for c in ["exact_dup_group", "exact_dup_rank", "canonical", "context_only", "is_exact_dup", "obs_valid"]:
            self.assertTrue(obs[c].equals(edited[c]), c)
        self.assertEqual(observation_fingerprint(obs), observation_fingerprint(edited))
        self.assertTrue(obs[OBSERVATION_COLUMNS].equals(edited[OBSERVATION_COLUMNS]))
        # The edited copy's group becomes a conflict: canonical is no longer scorable.
        gid = copy["exact_dup_group"]
        grp = edited[edited["exact_dup_group"] == gid]
        self.assertTrue(bool(grp["label_conflict"].all()))
        self.assertEqual(int(grp["scorable"].sum()), 0)
        self.assertEqual(len(grp), len(obs[obs["exact_dup_group"] == gid]))
        # Restoring labels returns to exactly the original scorable state.
        restored = attach_labels(edited, obs[["file", "record", "raw_label"]].rename(columns={"raw_label": "Label"}), _label_map())
        self.assertTrue(obs[LABEL_COLUMNS].equals(restored[LABEL_COLUMNS]))
        self.assertTrue(obs["scorable"].equals(restored["scorable"]))


def run_invariance_checks() -> Dict[str, Any]:
    """Synthetic invariance fingerprints for the audit artifact."""
    out: Dict[str, Any] = {"cases": {}, "passed": True}
    with _loaded(_base_tue(), _base_wed()) as (base, cfg):
        base_sig = _signatures(base)
        obs = base["observations"]

        def summarize(name: str, variant: pd.DataFrame, extra: Dict[str, Any]) -> None:
            sig = _signatures({**base, "observations": variant, "x76": base["x76"]})
            ok = (
                sig["observation_fingerprint"] == base_sig["observation_fingerprint"]
                and sig["x76_sha256"] == base_sig["x76_sha256"]
                and sig["graph_flow_keys"] == base_sig["graph_flow_keys"]
                and [g["fingerprint"] for g in sig["graph_fingerprints"]]
                == [g["fingerprint"] for g in base_sig["graph_fingerprints"]]
                and sig["temporal_sha256"] == base_sig["temporal_sha256"]
                and sig["reset_points"] == base_sig["reset_points"]
                and bool(extra.get("passed", True))
            )
            out["cases"][name] = {
                "observation_fingerprint": sig["observation_fingerprint"],
                "base_observation_fingerprint": base_sig["observation_fingerprint"],
                "x76_sha256": sig["x76_sha256"],
                "graph_fingerprints": [g["fingerprint"] for g in sig["graph_fingerprints"]],
                "graph_fingerprints_equal": [g["fingerprint"] for g in sig["graph_fingerprints"]]
                == [g["fingerprint"] for g in base_sig["graph_fingerprints"]],
                "history_sha256": sig["temporal_sha256"],
                "history_equal": sig["temporal_sha256"] == base_sig["temporal_sha256"],
                "reset_points_equal": sig["reset_points"] == base_sig["reset_points"],
                "graph_flow_keys_equal": sig["graph_flow_keys"] == base_sig["graph_flow_keys"],
                **extra,
                "passed": bool(ok),
            }
            out["passed"] = bool(out["passed"] and ok)

        labels_missing = _labels_frame(base)
        labels_missing.loc[(labels_missing["file"] == TUE) & (labels_missing["record"] == 2), "Label"] = ""
        missing = attach_labels(obs, labels_missing, _label_map())
        row = missing[(missing["file"] == TUE) & (missing["record"] == 2)].iloc[0]
        summarize("raw_label_missing", missing, {
            "unlabeled_row_status": row["label_status"],
            "unlabeled_row_y": int(row["y"]),
            "unlabeled_row_scorable": bool(row["scorable"]),
            "unlabeled_row_in_graph": ("Tue", 2) in _signatures({**base, "observations": missing, "x76": base["x76"]})["graph_flow_keys"]["Tue:2017-07-04 09:00:00"],
            "passed": row["label_status"] == "missing" and int(row["y"]) == -1 and not bool(row["scorable"]),
        })

        labels_conflict = _labels_frame(base)
        labels_conflict.loc[(labels_conflict["file"] == TUE) & (labels_conflict["record"] == 5), "Label"] = "PortScan"
        conflict = attach_labels(obs, labels_conflict, _label_map())
        c4 = conflict[(conflict["file"] == TUE) & (conflict["record"] == 4)].iloc[0]
        summarize("duplicate_label_conflict", conflict, {
            "canonical_label_conflict": bool(c4["label_conflict"]),
            "canonical_scorable": bool(c4["scorable"]),
            "conflict_group_rows_retained": int(len(conflict[conflict["is_exact_dup"] & (conflict["session"] == "Tue")])),
            "passed": bool(c4["label_conflict"]) and not bool(c4["scorable"]) and len(conflict) == len(obs),
        })

        labels_perm = _labels_frame(base)
        cycle = ["BENIGN", "PortScan", "DoS Hulk", "FTP-Patator", "Web Attack - XSS"]
        labels_perm["Label"] = [cycle[i % len(cycle)] for i in range(len(labels_perm))]
        perm = attach_labels(obs, labels_perm, _label_map())
        summarize("label_permutation", perm, {
            "y_changed": bool(not np.array_equal(obs["y"].to_numpy(), perm["y"].to_numpy())),
            "observation_columns_equal": bool(obs[_non_label_non_mask_columns()].equals(perm[_non_label_non_mask_columns()])),
            "passed": bool(not np.array_equal(obs["y"].to_numpy(), perm["y"].to_numpy())),
        })
        out["base"] = {
            "observation_fingerprint": base_sig["observation_fingerprint"],
            "x76_sha256": base_sig["x76_sha256"],
            "history_sha256": base_sig["temporal_sha256"],
            "graph_fingerprints": [g["fingerprint"] for g in base_sig["graph_fingerprints"]],
        }
    out["note"] = "Synthetic two-session dataset; y/mask edits leave observation identity/order, x76, graph fingerprints, history features and reset points unchanged."
    return out


class InvarianceArtifactTests(unittest.TestCase):
    def test_08_synthetic_invariance_checks_pass(self):
        checks = run_invariance_checks()
        self.assertTrue(checks["passed"], checks)
        self.assertTrue(all(c["passed"] for c in checks["cases"].values()))
        self.assertTrue(all(c["history_equal"] for c in checks["cases"].values()))
        self.assertTrue(all(c["reset_points_equal"] for c in checks["cases"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-out", default=None)
    args = parser.parse_args()
    if args.checks_out:
        checks = run_invariance_checks()
        Path(args.checks_out).write_text(
            json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"passed": checks["passed"], "cases": list(checks["cases"])}, ensure_ascii=False))
        sys.exit(0 if checks["passed"] else 1)
    unittest.main()
