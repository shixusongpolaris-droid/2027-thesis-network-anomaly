#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M3 canonical metrics / selection / OOF verification tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scripts.p2 import m3_metrics as mm  # noqa: E402
from scripts.p2.m3_common import CLASSES, SEEDS  # noqa: E402


def _old_read_metric(y, probs):
    from _activity_repair_lib import read_metric
    return read_metric(y, probs)


def _onehot_probs(pred):
    p = np.zeros((len(pred), 5), dtype=np.float64)
    p[np.arange(len(pred)), pred] = 1.0
    return p


class TestCanonicalMetrics(unittest.TestCase):
    def test_matches_old_read_metric_random_all_classes(self):
        rng = np.random.default_rng(123)
        for n in (1, 7, 50, 500):
            y = rng.integers(0, 5, size=n)
            # force all classes present for n>=5
            if n >= 5:
                y[:5] = np.arange(5)
            probs = rng.dirichlet(np.ones(5), size=n)
            new = mm.metrics_from_probs(y, probs)
            old = _old_read_metric(y, probs)
            for k in ("n", "accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present",
                      "worst_class_recall", "legacy_macro_union"):
                self.assertAlmostEqual(float(new[k]), float(old[k]), places=12, msg=f"{k} n={n}")
            self.assertEqual(new["missing_true_classes"], old["missing_true_classes"])
            self.assertEqual(new["support"], old["support"])
            self.assertEqual(new["pred_counts"], old["pred_counts"])
            self.assertEqual(new["confusion"], old["confusion"])
            for c in CLASSES:
                for k in ("precision", "recall", "f1", "support"):
                    a, b = new["per_class"][c][k], old["per_class"][c][k]
                    if a is None or b is None:
                        self.assertEqual(a, b)
                    else:
                        self.assertAlmostEqual(float(a), float(b), places=12, msg=f"{c}.{k} n={n}")

    def test_missing_class_semantics_and_present_only(self):
        # y has only Normal and Scan; predictions also contain DoS/DDoS
        y = np.array([0, 0, 1, 1, 1, 0])
        pred = np.array([0, 2, 1, 2, 1, 0])
        rng = np.random.default_rng(0)
        probs = _onehot_probs(pred) * 0.99 + rng.dirichlet(np.ones(5), size=6) * 0.01
        probs = probs / probs.sum(axis=1, keepdims=True)
        new = mm.metrics_from_probs(y, probs)
        old = _old_read_metric(y, probs)
        self.assertEqual(new["missing_true_classes"], ["DoS/DDoS", "BruteForce", "WebAttack"])
        self.assertEqual(new["macro_present_classes"], ["Normal", "Scan"])
        self.assertIsNone(new["per_class"]["DoS/DDoS"]["recall"])
        self.assertEqual(new["per_class"]["DoS/DDoS"]["precision"], 0.0)
        self.assertEqual(new["per_class"]["DoS/DDoS"]["f1"], 0.0)
        # fixed5 includes absent classes as 0, present-only excludes them
        self.assertAlmostEqual(new["macro_f1_fixed5"], float(np.mean([new["per_class"][c]["f1"] for c in CLASSES])), places=12)
        self.assertAlmostEqual(new["macro_f1_present"], float(np.mean([new["per_class"][c]["f1"] for c in ("Normal", "Scan")])), places=12)
        for k in ("accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall"):
            self.assertAlmostEqual(float(new[k]), float(old[k]), places=12, msg=k)

    def test_all_same_class_and_single_row(self):
        for y in (np.array([0]), np.array([4, 4, 4]), np.array([2, 2, 0, 0])):
            pred = np.full(len(y), y[0])
            new = mm.metrics_from_pred(y, pred)
            old = _old_read_metric(y, _onehot_probs(pred))
            for k in ("accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall"):
                self.assertAlmostEqual(float(new[k]), float(old[k]), places=12, msg=f"{k} {y}")

    def test_aggregate_seed_metrics(self):
        rng = np.random.default_rng(5)
        seeds = {42: None, 2027: None, 3407: None}
        y = np.array([0, 1, 2, 3, 4] * 20)
        for s in seeds:
            p = rng.dirichlet(np.ones(5), size=len(y))
            p[np.arange(len(y)), y] += 0.5
            p /= p.sum(axis=1, keepdims=True)
            seeds[s] = mm.metrics_from_probs(y, p)
        agg = mm.aggregate_seed_metrics(seeds)
        vals = [seeds[s]["macro_f1_fixed5"] for s in seeds]
        self.assertAlmostEqual(agg["scalars"]["macro_f1_fixed5"]["mean"], float(np.mean(vals)), places=12)
        self.assertAlmostEqual(agg["scalars"]["macro_f1_fixed5"]["std"], float(np.std(vals, ddof=1)), places=12)
        self.assertAlmostEqual(agg["scalars"]["macro_f1_fixed5"]["worst"], float(np.min(vals)), places=12)
        self.assertEqual(agg["support"], seeds[42]["support"])
        with self.assertRaises(ValueError):
            bad = {42: seeds[42], 2027: dict(seeds[2027], support={"Normal": 999, "Scan": 0, "DoS/DDoS": 0, "BruteForce": 0, "WebAttack": 0})}
            mm.aggregate_seed_metrics(bad)

    def test_grouped_and_activity_metrics(self):
        y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
        pred = y.copy()
        group_codes = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        g = mm.grouped_metrics(y, pred, group_codes, ["g0", "g1"], expected_groups=["g0", "g1"])
        self.assertEqual(g["grouped_macro_f1_fixed5_mean"], 1.0)
        g2 = mm.grouped_metrics(y, pred, group_codes, ["g0", "g1", "g2"], expected_groups=["g0", "g1", "g2"])
        self.assertEqual(g2["missing_groups"], ["g2"])
        self.assertEqual(g2["grouped_macro_f1_fixed5_mean"], 1.0)
        act_codes = np.array([0, 1, 2, 3, 4, 0, 0, 1, 1, 2])
        acts = ["A0", "A1", "A2", "A3", "A4"]
        am = mm.per_activity_metrics(y, pred, act_codes, acts)
        self.assertEqual(am["activity_equal_macro_recall"], 1.0)
        self.assertEqual(am["per_activity"]["A0"]["support"], {"Normal": 2, "Scan": 1, "DoS/DDoS": 0, "BruteForce": 0, "WebAttack": 0})
        self.assertIsNone(am["per_activity"]["A0"]["per_class_recall"]["DoS/DDoS"])


class TestSelection(unittest.TestCase):
    def _metric(self, recalls):
        """Build a valid 5-class metric dict with requested per-class recalls and equal support 10."""
        y = np.repeat(np.arange(5), 10)
        pred = y.copy()
        for c, r in enumerate(recalls):
            miss = int(round((1.0 - r) * 10))
            if miss:
                pred[c * 10:c * 10 + miss] = (c + 1) % 5
        return mm.metrics_from_pred(y, pred)

    def _entry(self, seed_recalls, cost=1.0, npar=1000):
        sm = {seed: self._metric(rec) for seed, rec in zip(SEEDS, seed_recalls)}
        return {"seed_metrics": sm, "aggregate": mm.aggregate_seed_metrics(sm),
                "inference_seconds_per_1000_flows": cost, "n_params": npar}

    def test_selection_guard_and_ranking(self):
        cands = {
            "C0-GAT": self._entry([[0.9, 0.8, 0.5, 0.5, 0.8]] * 3, cost=2.0, npar=100),
            "good": self._entry([[0.9, 0.8, 0.6, 0.6, 0.9]] * 3, cost=1.0, npar=200),
            "below_recall": self._entry([[0.9, 0.8, 0.4, 0.6, 0.9]] * 3, cost=0.5, npar=50),
            "zero_seed": self._entry([[0.9, 0.8, 0.6, 0.6, 0.9], [0.9, 0.8, 0.0, 0.6, 0.9], [0.9, 0.8, 0.6, 0.6, 0.9]], cost=0.1, npar=10),
            "zero_bf": self._entry([[0.9, 0.8, 0.6, 0.0, 0.9]] * 3, cost=0.1, npar=10),
            "good_high_cost": self._entry([[0.9, 0.8, 0.6, 0.6, 0.9]] * 3, cost=5.0, npar=10),
        }
        sel = mm.selection_rank(cands, baseline_id="C0-GAT")
        self.assertEqual(sel["winner"], "good")
        elig = {r["candidate"]: r for r in sel["eligible"]}
        inel = {r["candidate"]: r for r in sel["ineligible"]}
        self.assertIn("good", elig); self.assertIn("good_high_cost", elig); self.assertIn("C0-GAT", elig)
        self.assertIn("below_recall", inel); self.assertIn("zero_seed", inel); self.assertIn("zero_bf", inel)
        self.assertTrue(any("DoS/DDoS" in x for x in inel["zero_seed"]["reasons"]))
        self.assertTrue(any("BruteForce" in x for x in inel["zero_bf"]["reasons"]))
        self.assertTrue(any("below C0-GAT" in x for x in inel["below_recall"]["reasons"]))
        # tie on Macro-F1/worst: lower cost wins
        sel2 = mm.selection_rank({
            "C0-GAT": self._entry([[0.9, 0.8, 0.5, 0.5, 0.8]] * 3, cost=2.0, npar=100),
            "cheap": self._entry([[0.9, 0.8, 0.6, 0.6, 0.9]] * 3, cost=0.5, npar=500),
            "expensive": self._entry([[0.9, 0.8, 0.6, 0.6, 0.9]] * 3, cost=2.0, npar=10),
        }, baseline_id="C0-GAT")
        self.assertEqual(sel2["winner"], "cheap")


class TestVerifyOOF(unittest.TestCase):
    def _base(self):
        man = pd.DataFrame({"session": ["Tue"] * 4, "record": [1, 2, 3, 4], "fold": ["fold_a"] * 4, "y": [0, 1, 2, 3]})
        pred = man.copy()
        probs = np.zeros((4, 5)); probs[np.arange(4), [0, 1, 2, 3]] = 1.0
        for i, c in enumerate(CLASSES):
            pred["p_" + c] = probs[:, i]
        pred["pred"] = probs.argmax(1)
        return man, pred

    def test_valid_predictions_pass(self):
        man, pred = self._base()
        v = mm.verify_oof_predictions(pred, man)
        self.assertTrue(v["passed"], v)
        self.assertEqual(v["missing"], 0); self.assertEqual(v["extra"], 0)
        self.assertEqual(v["duplicate_predictions"], 0); self.assertEqual(v["y_mismatch"], 0)

    def test_missing_extra_duplicate_mismatch(self):
        man, pred = self._base()
        v = mm.verify_oof_predictions(pred.iloc[:-1], man)
        self.assertFalse(v["passed"]); self.assertEqual(v["missing"], 1)
        v = mm.verify_oof_predictions(pd.concat([pred, pred.iloc[[0]]], ignore_index=True), man)
        self.assertFalse(v["passed"]); self.assertEqual(v["duplicate_predictions"], 1)
        extra = pred.iloc[[0]].copy(); extra["record"] = 999
        v = mm.verify_oof_predictions(pd.concat([pred, extra], ignore_index=True), man)
        self.assertFalse(v["passed"]); self.assertEqual(v["extra"], 1)
        bad = pred.copy(); bad.loc[0, "y"] = 4
        v = mm.verify_oof_predictions(bad, man)
        self.assertFalse(v["passed"]); self.assertEqual(v["y_mismatch"], 1)
        bad = pred.copy(); bad.loc[0, "pred"] = 4
        v = mm.verify_oof_predictions(bad, man)
        self.assertFalse(v["passed"]); self.assertFalse(v["pred_matches_argmax"])
        bad = pred.copy(); bad.loc[0, "p_Normal"] = 0.6; bad.loc[0, "p_Scan"] = 0.5
        v = mm.verify_oof_predictions(bad, man)
        self.assertFalse(v["passed"]); self.assertGreater(v["probs_sum_max_abs_dev"], 1e-5)
        bad = pred.copy(); bad.loc[0, "fold"] = "fold_b"
        v = mm.verify_oof_predictions(bad, man)
        self.assertFalse(v["passed"]); self.assertEqual(v["fold_mismatch"], 1)

    def test_support_mismatch(self):
        man, pred = self._base()
        # manifest support changed while keys match -> verify's support check compares OOF rows to manifest rows
        man2 = man.copy(); man2.loc[0, "y"] = 4
        # pred y still follows old manifest; y_mismatch and support_mismatch both catch
        v = mm.verify_oof_predictions(pred, man2)
        self.assertFalse(v["passed"])
        self.assertTrue(v["support_mismatch"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
