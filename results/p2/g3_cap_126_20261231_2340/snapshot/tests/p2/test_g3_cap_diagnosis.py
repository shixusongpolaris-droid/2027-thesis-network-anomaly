#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 125 regression tests (synthetic vectors / temporary files only; no training)."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import g3_cap_diagnosis as d


class TestCapMath(unittest.TestCase):
    def test_f5_r10_scales_to_five(self):
        f = np.array([[3.0, 4.0]])
        r = np.array([[6.0, 8.0]])
        out = d.cap_residual_np(f, r, np.ones_like(r))
        self.assertAlmostEqual(float(out["F"][0]), 5.0, places=12)
        self.assertAlmostEqual(float(out["R"][0]), 10.0, places=12)
        self.assertAlmostEqual(float(out["s"][0]), 0.5, places=12)
        self.assertAlmostEqual(float(out["R_cap"][0]), 5.0, places=12)
        self.assertAlmostEqual(float(out["r_cap"][0, 0]), 3.0, places=12)
        np.testing.assert_allclose(out["r_cap"], r * 0.5)
        self.assertTrue(bool(out["triggered"][0]))

    def test_f5_r2_untriggered_unchanged(self):
        f = np.array([[3.0, 4.0]])
        r = np.array([[1.2, 1.6]])
        out = d.cap_residual_np(f, r, np.ones_like(r))
        self.assertFalse(bool(out["triggered"][0]))
        self.assertEqual(float(out["s"][0]), 1.0)
        np.testing.assert_array_equal(out["r_cap"], r)
        self.assertEqual(float(out["R_cap"][0]), float(out["R"][0]))

    def test_f_eq_r_boundary_untouched(self):
        f = np.array([[3.0, 4.0]])
        r = np.array([[3.0, 4.0]])
        out = d.cap_residual_np(f, r, np.ones_like(r))
        self.assertFalse(bool(out["triggered"][0]))
        self.assertEqual(float(out["s"][0]), 1.0)
        np.testing.assert_array_equal(out["r_cap"], r)

    def test_f_zero_r_positive_clears_residual(self):
        f = np.zeros((1, 2)); r = np.array([[1.0, 0.0]])
        out = d.cap_residual_np(f, r, np.ones_like(r))
        self.assertTrue(bool(out["triggered"][0]))
        self.assertEqual(float(out["s"][0]), 0.0)
        np.testing.assert_array_equal(out["r_cap"], np.zeros_like(r))
        self.assertEqual(float(out["R_cap"][0]), 0.0)

    def test_r_zero_and_both_zero(self):
        f = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        g = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        z = np.ones((3, 2))
        out = d.cap_residual_np(f, g, z)
        self.assertFalse(bool(out["triggered"].any()))
        np.testing.assert_array_equal(out["r_cap"], np.zeros_like(g))
        self.assertEqual(float(out["R_cap"].max()), 0.0)

    def test_no_incoming_masks_not_used_and_residual_zero(self):
        f = np.array([[3.0, 4.0], [0.0, 0.0]])
        g = np.zeros((2, 2))
        z = np.ones((2, 2))
        out = d.cap_residual_np(f, g, z, incoming=np.array([False, True]))
        self.assertFalse(bool(out["triggered"].any()))
        np.testing.assert_array_equal(out["r_cap"], g)

    def test_nonfinite_rejected(self):
        f = np.array([[np.nan, 0.0]]); g = np.ones((1, 2)); z = np.ones((1, 2))
        with self.assertRaises(RuntimeError):
            d.cap_residual_np(f, g, z)

    def test_repeated_cap_idempotent_and_direction_kept(self):
        rng = np.random.default_rng(7)
        f = rng.normal(size=(50, 32)).astype(np.float64)
        g = rng.normal(size=(50, 32)).astype(np.float64)
        z = rng.random((50, 32)).astype(np.float64)
        one = d.cap_residual_np(f, g, z)
        two = d.cap_residual_np(f, g, z, kappa=1.0)
        again = d.cap_residual_np(f, one["r_cap"], np.ones_like(z))
        np.testing.assert_allclose(one["r_cap"], again["r_cap"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(one["r_cap"], two["r_cap"], atol=0, rtol=0)
        trig = one["triggered"]
        if trig.any():
            dot = (one["r_cap"][trig] * one["r"][trig]).sum(1)
            self.assertTrue((dot >= -1e-12).all())
            self.assertTrue((one["R_cap"] <= one["F"] + 1e-6 * np.maximum(1.0, one["F"]) + 1e-7).all())
            self.assertTrue((one["s"][trig] > 0).all())
        inv = d.cap_invariant_checks(one)
        self.assertEqual(inv["cap_violations"], 0)
        self.assertEqual(inv["direction_reversals"], 0)
        self.assertLessEqual(inv["untriggered_max_abs_change"], 1e-12)


def _man(n=6):
    return pd.DataFrame({
        "session": ["s0", "s0", "s1", "s1", "s2", "s2"],
        "record": [1, 2, 3, 4, 5, 6],
        "fold": ["fold_a", "fold_a", "fold_a", "fold_b", "fold_b", "fold_b"],
        "window_key": ["w0", "w0", "w0", "w1", "w1", "w1"],
        "avail_window": ["t0", "t1", "t2", "t3", "t4", "t5"],
        "target_order": [0, 0, 0, 1, 1, 1],
        "y": [0, 1, 2, 0, 1, 2],
        "activity": ["BENIGN", "PortScan", "DoS Hulk", "BENIGN", "PortScan", "DoS Hulk"],
        "capture_batch": ["b0", "b0", "b0", "b1", "b1", "b1"],
        "oof_order": [5, 4, 3, 2, 1, 0],
    })


def _preds(man, name="A"):
    p = np.array([[0.8, 0.05, 0.05, 0.05, 0.05], [0.1, 0.7, 0.1, 0.05, 0.05],
                  [0.9, 0.02, 0.04, 0.02, 0.02], [0.8, 0.05, 0.05, 0.05, 0.05],
                  [0.1, 0.7, 0.1, 0.05, 0.05], [0.9, 0.02, 0.04, 0.02, 0.02]], dtype=float)
    out = man.copy()
    for i, c in enumerate(d.CLASSES):
        out[f"p_{name}_{c}"] = p[:, i]
    out[f"pred_{name}"] = p.argmax(1)
    return out


class TestAlignment(unittest.TestCase):
    def test_shuffle_restore_by_key(self):
        man = _man(); df = _preds(man)
        sh = df.sample(frac=1.0, random_state=3).reset_index(drop=True)
        al, info = d.align_predictions(sh, man, "shuffle")
        self.assertEqual(info["missing"], 0); self.assertEqual(info["duplicate"], 0)
        self.assertEqual(al["session"].tolist(), man["session"].tolist())
        self.assertEqual(al["record"].tolist(), man["record"].tolist())
        np.testing.assert_allclose(al["p_A_Normal"], df["p_A_Normal"])
        self.assertEqual(al["pred_A"].tolist(), df["pred_A"].tolist())

    def test_duplicate_missing_and_cross_fold_rejected(self):
        man = _man(); df = _preds(man)
        dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError): d.align_predictions(dup, man, "dup")
        with self.assertRaises(ValueError): d.align_predictions(df.iloc[1:], man, "missing")
        swapped = df.copy()
        swapped.loc[0, ["session", "record"]] = ["s2", 6]
        with self.assertRaises(ValueError): d.align_predictions(swapped, man, "cross_fold")

    def test_window_and_label_only_change_rejected(self):
        man = _man(); df = _preds(man)
        w = df.copy(); w.loc[2, "window_key"] = "different"
        with self.assertRaises(ValueError): d.align_predictions(w, man, "window")
        y = df.copy(); y.loc[2, "y"] = 0
        with self.assertRaises(ValueError): d.align_predictions(y, man, "label_only")

    def test_wrong_weight_binding_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "w.pt"; p.write_bytes(b"abc")
            verified = {"passed": True, "hashes": {"weights": "0" * 64}}
            with self.assertRaises(RuntimeError):
                d.check_weight_binding(p, verified)
            ok = {"passed": True, "hashes": {"weights": d.sha(p)}}
            self.assertEqual(d.check_weight_binding(p, ok), d.sha(p))
            with self.assertRaises(RuntimeError):
                d.check_weight_binding(p, ok, "f" * 64)


class TestPairedAndErrors(unittest.TestCase):
    def test_type_confusion_not_miss(self):
        c = d.error_counts(np.array([2, 2, 0]), np.array([1, 0, 0]))
        self.assertEqual(c["type_confusion"], 1); self.assertEqual(c["miss"], 1)
        self.assertEqual(c["attack_detected"], 1); self.assertEqual(c["normal_fp"], 0)

    def test_swap_direction_changes_cells(self):
        y = np.array([2, 2, 2]); old = np.array([0, 0, 2]); new = np.array([2, 2, 2])
        fwd = d.paired_record(y, old, new, True)
        rev = d.paired_record(y, new, old, True)
        self.assertEqual(fwd["new_bad"], 0); self.assertEqual(fwd["rescued"], 2)
        self.assertEqual(rev["new_bad"], 2); self.assertEqual(rev["rescued"], 0)
        self.assertEqual(fwd["bad_old"], 2); self.assertEqual(fwd["bad_new"], 0)
        self.assertEqual(fwd["bad_new"] - fwd["bad_old"], fwd["bad_delta"])
        self.assertEqual(fwd["bad_delta"], -2)

    def test_zero_denominator_is_none(self):
        self.assertIsNone(d.safe_rate(0, 0))
        self.assertIsNone(d.safe_rate(1, 0))
        self.assertEqual(d.safe_rate(1, 2), 0.5)

    def test_valid_row_and_single_cell_tamper(self):
        row = {"n_support": 12, "always_good": 5, "new_bad": 2, "rescued": 1, "always_bad": 4,
               "bad_old": 5, "bad_new": 6, "bad_delta": 1, "new_bad_minus_rescued": 1,
               "sum4": 12, "conservation_ok": True, "old_correct": 6, "new_correct": 7}
        d.validate_paired_table([row])
        bad = copy.deepcopy(row); bad["new_bad"] += 1
        with self.assertRaises(RuntimeError): d.validate_paired_table([bad])

    def test_equal_transfer_structural_pass_but_raw_recompute_detects(self):
        y = np.array([2, 2, 2, 2, 2, 2, 2])
        old = np.array([0, 0, 2, 2, 2, 2, 0])
        new = np.array([2, 2, 2, 2, 0, 0, 0])
        rec = d.paired_record(y, old, new, True)
        # values from raw: always_good 2, new_bad 2, rescued 2, always_bad 1
        rec.update({"n_support": 7, "sum4": 7, "conservation_ok": True})
        d.validate_paired_table([rec])
        tam = copy.deepcopy(rec)
        # equal-opposite transfer keeping support and bad_old/bad_new intact
        tam["always_good"] -= 1; tam["always_bad"] -= 1; tam["new_bad"] += 1; tam["rescued"] += 1
        tam["bad_old"] = tam["rescued"] + tam["always_bad"]
        tam["bad_new"] = tam["new_bad"] + tam["always_bad"]
        tam["new_bad_minus_rescued"] = tam["new_bad"] - tam["rescued"]
        d.validate_paired_table([tam])  # structural guard alone cannot catch this
        raw = d.paired_record(y, old, new, True)
        self.assertNotEqual(tam["new_bad"], raw["new_bad"])
        self.assertNotEqual(tam["rescued"], raw["rescued"])

    def test_single_vs_combined_median(self):
        x = np.array([10.0, 20.0]); y = np.array([30.0])
        med1, med2 = np.median(x), np.median(y)
        mean_of_medians = (med1 + med2) / 2
        combined = float(np.median(np.concatenate([x, y])))
        self.assertNotEqual(combined, mean_of_medians)


def _base_stats():
    return {
        "macro": {"mean_diff_pp": 1.0, "positive_seeds": 3, "min_seed_diff_pp": 0.2, "fold_equal_diff_pp": 0.5},
        "accuracy": {"mean_diff_pp": 0.0}, "anomaly_recall": {"mean_diff_pp": 0.0},
        "normal_fp_rate": {"mean_diff_pp": 0.0}, "type_confusion_rate": {"mean_diff_pp": 0.0},
        "minority": {"WebAttack": {"f1_mean_diff_pp": 0.0}, "BruteForce": {"f1_mean_diff_pp": 0.0}},
        "minority_zero_recall": [],
        "concentration": {"seed3407_key2_hulk_miss_A": 10, "seed3407_key2_hulk_miss_C": 5,
                          "seed3407_hulk18_hulk_miss_A": 100, "seed3407_hulk18_hulk_miss_C": 50,
                          "mean_hulk18_hulk_flow_miss_rate_A": 0.2, "mean_hulk18_hulk_flow_miss_rate_C": 0.1,
                          "normal_cost_reported": True},
        "trigger": {"trigger_n": 10, "trigger_rate": 0.1},
    }


class TestDecisionRules(unittest.TestCase):
    def ev(self, mut):
        s = _base_stats(); mut(s); return d.evaluate_rules(s)

    def test_base_passes_and_direction(self):
        r = self.ev(lambda s: None)
        self.assertTrue(r["all_rules_pass"]); self.assertEqual(r["recommendation"], "further_research_only")
        r = self.ev(lambda s: s["macro"].update(mean_diff_pp=-1.0))
        self.assertFalse(r["rules"]["macro"]["pass"])

    def test_macro_boundaries(self):
        self.assertFalse(self.ev(lambda s: s["macro"].update(mean_diff_pp=0.0))["rules"]["macro"]["pass"])
        self.assertTrue(self.ev(lambda s: s["macro"].update(mean_diff_pp=0.01))["rules"]["macro"]["pass"])
        self.assertFalse(self.ev(lambda s: s["macro"].update(positive_seeds=1))["rules"]["macro"]["pass"])
        self.assertTrue(self.ev(lambda s: s["macro"].update(positive_seeds=2))["rules"]["macro"]["pass"])
        self.assertTrue(self.ev(lambda s: s["macro"].update(min_seed_diff_pp=-0.50))["rules"]["macro"]["pass"])
        self.assertFalse(self.ev(lambda s: s["macro"].update(min_seed_diff_pp=-0.51))["rules"]["macro"]["pass"])
        self.assertFalse(self.ev(lambda s: s["macro"].update(fold_equal_diff_pp=0.0))["rules"]["macro"]["pass"])
        self.assertTrue(self.ev(lambda s: s["macro"].update(fold_equal_diff_pp=0.01))["rules"]["macro"]["pass"])
        # mean lead but only one seed positive
        r = self.ev(lambda s: s["macro"].update(mean_diff_pp=1.0, positive_seeds=1))
        self.assertFalse(r["rules"]["macro"]["pass"])
        # worst seed out of bounds
        r = self.ev(lambda s: s["macro"].update(min_seed_diff_pp=-0.60))
        self.assertFalse(r["rules"]["macro"]["pass"])

    def test_rate_boundaries(self):
        cases = [
            ("accuracy", -0.50, True), ("accuracy", -0.51, False),
            ("anomaly_recall", -1.00, True), ("anomaly_recall", -1.01, False),
            ("normal_fp_rate", 0.50, True), ("normal_fp_rate", 0.51, False),
            ("type_confusion_rate", 1.00, True), ("type_confusion_rate", 1.01, False),
        ]
        for name, val, expected in cases:
            r = self.ev(lambda s, n=name, v=val: s[n].update(mean_diff_pp=v))
            self.assertEqual(r["rules"][name]["pass"], expected, (name, val))

    def test_minority_boundaries_and_zero_recall(self):
        for cls in ["WebAttack", "BruteForce"]:
            r = self.ev(lambda s, c=cls: s["minority"][c].update(f1_mean_diff_pp=-1.00))
            self.assertTrue(r["rules"]["minority"]["pass"])
            r = self.ev(lambda s, c=cls: s["minority"][c].update(f1_mean_diff_pp=-1.01))
            self.assertFalse(r["rules"]["minority"]["pass"])
        r = self.ev(lambda s: s.update(minority_zero_recall=["WebAttack|fold_b|3407"]))
        self.assertFalse(r["rules"]["minority"]["pass"])

    def test_concentration_and_trigger_boundaries(self):
        # equality fails strict less-than; normal cost must be reported
        self.assertFalse(self.ev(lambda s: s["concentration"].update(seed3407_key2_hulk_miss_C=10))["rules"]["concentration"]["pass"])
        self.assertFalse(self.ev(lambda s: s["concentration"].update(mean_hulk18_hulk_flow_miss_rate_C=0.2))["rules"]["concentration"]["pass"])
        self.assertFalse(self.ev(lambda s: s["concentration"].update(normal_cost_reported=False))["rules"]["concentration"]["pass"])
        self.assertFalse(self.ev(lambda s: s.update(trigger={"trigger_n": 0, "trigger_rate": 0.0}))["rules"]["trigger"]["pass"])
        self.assertFalse(self.ev(lambda s: s.update(trigger={"trigger_n": 0, "trigger_rate": 0.0}))["trigger_effective"])

    def test_missing_values_fail(self):
        r = self.ev(lambda s: s["macro"].pop("mean_diff_pp"))
        self.assertFalse(r["rules"]["macro"]["pass"])
        r = self.ev(lambda s: s["accuracy"].pop("mean_diff_pp"))
        self.assertFalse(r["rules"]["accuracy"]["pass"])
        r = self.ev(lambda s: s["concentration"].pop("seed3407_hulk18_hulk_miss_C"))
        self.assertFalse(r["rules"]["concentration"]["pass"])

    def test_failed_decision_not_complete_or_adopted(self):
        rules = self.ev(lambda s: s["macro"].update(mean_diff_pp=-1.0))
        dec = {"experimental_performance": {"all_rules_pass": rules["all_rules_pass"],
                                            "recommendation": rules["recommendation"]},
               "training_authorization": {"authorized": False}}
        d.validate_decision_shape(dec)
        bad = copy.deepcopy(dec); bad["experimental_performance"]["recommendation"] = "complete"
        with self.assertRaises(RuntimeError):
            d.validate_decision_shape(bad)
        bad2 = copy.deepcopy(dec); bad2["experimental_performance"]["adopted"] = True
        with self.assertRaises(RuntimeError):
            d.validate_decision_shape(bad2)
        bad3 = copy.deepcopy(dec); bad3["training_authorization"]["authorized"] = True
        with self.assertRaises(RuntimeError):
            d.validate_decision_shape(bad3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
