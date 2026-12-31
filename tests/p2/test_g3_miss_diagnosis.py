#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 123 regression tests (temporary copies only; no training/data writes)."""
import sys, tempfile, unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import g3_miss_diagnosis as d


def _manifest(n=4):
    return pd.DataFrame({
        "session": [f"s{i}" for i in range(n)], "record": [100 + i for i in range(n)],
        "fold": ["fold_a" if i < 2 else "fold_b" for i in range(n)],
        "window_key": [f"w{i}" for i in range(n)], "avail_window": [f"t{i}" for i in range(n)],
        "y": [0, 1, 2, 3], "activity": ["BENIGN", "PortScan", "DoS Hulk", "FTP-Patator"],
        "capture_batch": ["b0", "b0", "b1", "b1"], "oof_order": [2, 0, 3, 1]})


def _preds(man):
    p = np.array([[0.8, 0.05, 0.05, 0.05, 0.05], [0.1, 0.7, 0.1, 0.05, 0.05],
                  [0.9, 0.02, 0.04, 0.02, 0.02], [0.1, 0.1, 0.1, 0.6, 0.1]], dtype=float)
    out = man.copy()
    for i, c in enumerate(d.PROBS):
        out[c] = p[:, i]
    out["pred"] = p.argmax(1)
    return out


def _valid_pair_row():
    return {"pair": "A0->A", "old_arm": "A0", "new_arm": "A", "comparison_type": "same_weight_intervention",
            "seed": 42, "scope": "oof", "fold": "", "window_key": "", "window_group": "", "activity": "",
            "flow_group": "attack_all", "group_type": "attack", "n_support": 10, "always_good": 5,
            "new_bad": 2, "rescued": 1, "always_bad": 2, "bad_old": 3, "bad_new": 4, "bad_delta": 1,
            "new_bad_minus_rescued": 1, "old_miss": 3, "new_miss": 4, "old_fp": 0, "new_fp": 0,
            "old_type_confusion": 0, "new_type_confusion": 0, "sum4": 10, "conservation_ok": True}


class TestAlignmentAndErrors(unittest.TestCase):
    def test_shuffle_input_rows_recovered_by_key(self):
        man = _manifest(); df = _preds(man)
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        aligned, info = d.align_to_manifest(shuffled, man, "shuffled")
        self.assertEqual(info["n"], len(man)); self.assertEqual(info["duplicate"], 0)
        self.assertEqual(info["missing"], 0); self.assertEqual(info["extra"], 0)
        self.assertEqual(aligned["session"].astype(str).tolist(), man["session"].tolist())
        self.assertEqual(aligned["record"].astype(int).tolist(), man["record"].tolist())
        np.testing.assert_allclose(aligned[d.PROBS].to_numpy(), df[d.PROBS].to_numpy())
        self.assertEqual(aligned["pred"].tolist(), df["pred"].tolist())

    def test_duplicate_key_rejected(self):
        man = _manifest(); df = pd.concat([_preds(man), _preds(man).iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError): d.align_to_manifest(df, man, "dup")

    def test_missing_key_rejected(self):
        man = _manifest(); df = _preds(man).iloc[1:].copy()
        with self.assertRaises(ValueError): d.align_to_manifest(df, man, "missing")

    def test_window_mismatch_rejected(self):
        man = _manifest(); df = _preds(man); df.loc[2, "window_key"] = "different"
        with self.assertRaises(ValueError) as ctx: d.align_to_manifest(df, man, "window")
        self.assertIn("field mismatch window_key", str(ctx.exception))

    def test_type_confusion_not_counted_as_miss(self):
        # row0: true DoS (2) predicted Scan (1) -> type confusion, not miss
        # row1: true DoS (2) predicted Normal (0) -> miss
        c = d.error_counts(np.array([2, 2, 0]), np.array([1, 0, 0]))
        self.assertEqual(c["type_confusion"], 1); self.assertEqual(c["miss"], 1)
        self.assertEqual(c["attack_detected"], 1); self.assertEqual(c["normal_fp"], 0)
        self.assertEqual(c["attack_support"], 2); self.assertEqual(c["normal_support"], 1)

    def test_swap_pair_direction_changes_cells(self):
        y = np.array([2, 2, 2]); old = np.array([0, 0, 2]); new = np.array([2, 2, 2])
        fwd = d.four_cell_counts(old, new, np.array([True, True, True]))
        rev = d.four_cell_counts(new, old, np.array([True, True, True]))
        self.assertEqual((fwd["new_bad"], fwd["rescued"]), (0, 2))
        self.assertEqual((rev["new_bad"], rev["rescued"]), (2, 0))
        self.assertEqual(fwd["n_support"], 3); self.assertEqual(rev["n_support"], 3)

    def test_zero_denominator_is_na(self):
        self.assertIsNone(d.safe_rate(0, 0)); self.assertEqual(d.safe_rate(3, 4), 0.75)
        r, valid, unsupported = d.window_weighted_rate(np.array([0, 1, 0]), np.array([0, 2, 0]))
        self.assertEqual((valid, unsupported), (1, 2)); self.assertAlmostEqual(r, 0.5)
        r2, v2, u2 = d.window_weighted_rate(np.array([0, 0]), np.array([0, 0]))
        self.assertIsNone(r2); self.assertEqual((v2, u2), (0, 2))


class TestPairedTableNegative(unittest.TestCase):
    def test_valid_row_passes_and_single_cell_tamper_fails(self):
        row = _valid_pair_row()
        df = pd.DataFrame([row]); d.validate_paired_table(df)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "paired.csv"; df.to_csv(p, index=False)
            bad = pd.read_csv(p); bad.loc[0, "always_good"] += 1  # only one four-cell count changed
            with self.assertRaises(ValueError): d.validate_paired_table(bad)
            bad2 = pd.read_csv(p); bad2.loc[0, "new_bad"] -= 1  # break direction identity / sum
            with self.assertRaises(ValueError): d.validate_paired_table(bad2)

    def test_equal_transfer_between_subitems_kept_consistent_but_verified_elsewhere(self):
        # validate_paired_table checks arithmetic consistency; an equal transfer that also updates
        # derived fields cannot be detected there and is meant to be caught by independent recompute.
        row = _valid_pair_row(); row["n_support"] = 12; row["always_good"] = 5; row["new_bad"] = 2
        row["rescued"] = 0; row["always_bad"] = 5; row["bad_old"] = 5; row["bad_new"] = 7
        row["bad_delta"] = 2; row["new_bad_minus_rescued"] = 2; row["old_miss"] = 5; row["new_miss"] = 7
        row["sum4"] = 12
        d.validate_paired_table(pd.DataFrame([row]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
