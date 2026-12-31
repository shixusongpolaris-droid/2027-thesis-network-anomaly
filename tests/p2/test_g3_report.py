"""Regression checks for 122D descriptive tables."""
from collections import defaultdict
from unittest import TestCase, main

import numpy as np
from scripts.p2.g3_diagnostics import gate_stats
from scripts.p2.g3_report import budget, paired, scores


class TestReport(TestCase):
    def test_no_incoming(self):
        stats = gate_stats(np.zeros((5,32)), np.zeros(5), np.zeros(5,dtype=bool))
        self.assertEqual(stats, dict(eligible=0,isolated=5))

    def test_all_low_requires_every_dimension(self):
        g = np.full((3,32),.05)
        g[1,-1] = .051
        stats = gate_stats(g, np.ones(3), np.array([True,True,False]))
        self.assertEqual(stats["all_low_count"],1)
        self.assertEqual(stats["all_low"],.5)
        self.assertEqual(stats["low"],63/64)

    def test_error_subcounts(self):
        t = defaultdict(list)
        paired(np.array([0,1,1,1,1,1]),np.array([1,0,0,2,2,1]),
               np.array([2,0,2,0,2,0]),{},t)
        row = t["paired_errors"][-1]
        self.assertEqual([row[k] for k in ["both_miss","left_miss_right_type","left_type_right_miss",
                                          "both_type","normal_both_fp","left_only"]], [1]*6)
        self.assertEqual(row["both_wrong"],5)
        self.assertEqual(t["paired_errors"][-2]["both_wrong"],4)

    def test_ties_in_fpr(self):
        t = defaultdict(list)
        budget(np.array([0]*1000+[1,1]),np.array([.6]*1000+[.6,.7]),{},t)
        for row in t["fpr_budgets"]:
            self.assertEqual(row["fp"],0)
            self.assertEqual(row["hits"],1)

    def test_counts_with_empty_class(self):
        t = defaultdict(list)
        summary = scores(np.array([0,1,2]),np.array([0,1,1]),None,np.array(["x"]*3),{},t)
        self.assertAlmostEqual(summary["macro"],(1+2/3)/5)
        self.assertTrue(np.isnan(summary["brute_recall"]))
        self.assertTrue(np.isnan(summary["web_precision"]))
        self.assertAlmostEqual(summary["type_error"],.5)


if __name__=="__main__":
    main()
