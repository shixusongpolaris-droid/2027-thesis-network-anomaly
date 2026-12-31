#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""120B regression tests for the G1_no_graph errata revision.

Covers the three 120A fixes without any formal training:
  1. direction-aware worst paired delta (lower-is-better -> maximum delta,
     higher-is-better -> minimum delta), with manual expectations, all-negative
     and tie cases, and the 12 actual rows against results/audit_120/worst.csv;
  2. four mutually exclusive both-wrong categories with real totals against
     results/audit_120/error_cells.csv and recomputation from REV predictions;
  3. per-non-first-task fast guard (pilot weights / protocol snapshot / pilot
     verification / dependencies / sources) using temp copies and test budget.

Run from repository root:
    .venv/bin/python -B tests/p2/test_m4b_nograph_120b.py -v
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "p2", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.p2 import m4b_nograph_common as nc  # noqa: E402
from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_report as report  # noqa: E402
from scripts.p2 import m4b_nograph_train as train  # noqa: E402
from scripts.p2 import m4b_nograph_verify as verify  # noqa: E402

ORIG = ROOT / "results/p2/m4b_nograph_20261231_0930"
REV = ROOT / "results/p2/m4b_nograph_120b_20261231_1045"
AUDIT = ROOT / "results/audit_120"
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
LOWER_BETTER = ("attack_to_normal_rate", "normal_fp_rate", "type_confusion_rate")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cells_from_deltas(deltas):
    return [(seed, "fold_a", 0.0, 0.0, float(d)) for seed, d in zip(SEEDS, deltas)]


class TestWorstDirection(unittest.TestCase):
    def test_lower_better_selects_maximum_delta(self):
        cells = cells_from_deltas([-0.03, 0.01, 0.05])
        for fn in (report.worst_cell, verify._select_worst_cell):
            for metric in LOWER_BETTER:
                w = fn(cells, metric)
                self.assertAlmostEqual(w[4], 0.05)
                self.assertEqual(w[0], 3407)

    def test_higher_better_selects_minimum_delta(self):
        cells = cells_from_deltas([-0.03, 0.01, 0.05])
        for fn in (report.worst_cell, verify._select_worst_cell):
            for metric in ("macro_f1", "accuracy", "anomaly_recall", "DoS_recall", "SSH_recall"):
                w = fn(cells, metric)
                self.assertAlmostEqual(w[4], -0.03)
                self.assertEqual(w[0], 42)

    def test_all_negative_deltas(self):
        cells = cells_from_deltas([-0.03, -0.01, -0.02])
        for fn in (report.worst_cell, verify._select_worst_cell):
            # lower-is-better: least negative is worst; higher-is-better: most negative is worst
            self.assertAlmostEqual(fn(cells, "normal_fp_rate")[4], -0.01)
            self.assertEqual(fn(cells, "normal_fp_rate")[0], 2027)
            self.assertAlmostEqual(fn(cells, "anomaly_recall")[4], -0.03)
            self.assertEqual(fn(cells, "anomaly_recall")[0], 42)

    def test_ties_keep_first_canonical_cell(self):
        cases = [
            ([0.05, 0.05, -0.01], 42, 0.05, 3407, -0.01),
            ([0.02, 0.02, 0.02], 42, 0.02, 42, 0.02),
            ([-0.02, -0.02, -0.02], 42, -0.02, 42, -0.02),
        ]
        for deltas, low_seed, low_delta, high_seed, high_delta in cases:
            cells = cells_from_deltas(deltas)
            for fn in (report.worst_cell, verify._select_worst_cell):
                lw = fn(cells, "attack_to_normal_rate")
                hw = fn(cells, "macro_f1")
                self.assertEqual(lw[0], low_seed)
                self.assertAlmostEqual(lw[4], low_delta)
                self.assertEqual(hw[0], high_seed)
                self.assertAlmostEqual(hw[4], high_delta)

    def test_numeric_min_is_retained_separately_and_direction_independent(self):
        cells = cells_from_deltas([-0.03, 0.01, 0.05])
        for fn in (report.numeric_min_cell, verify._select_numeric_min_cell):
            self.assertAlmostEqual(fn(cells)[4], -0.03)
            self.assertEqual(fn(cells)[0], 42)

    def test_actual_12_rows_recomputed_and_match_audit_120(self):
        paired = pd.read_csv(REV / "m4b_nograph_paired_deltas.csv")
        audit = pd.read_csv(AUDIT / "worst.csv")
        self.assertEqual(len(audit), 12)
        seed_order = {42: 0, 2027: 1, 3407: 2}
        fold_order = {"fold_a": 0, "fold_b": 1}

        def cells_for(metric, scope):
            if scope == "oof_mean_of_seeds":
                d = paired[(paired.metric == metric) & (paired.scope == "per_seed_oof")].copy()
                d["so"] = d.seed.astype(int).map(seed_order)
                d = d.sort_values("so")
                return [(int(r.seed), None, float(r.A_value), float(r.B_value), float(r.delta))
                        for _, r in d.iterrows()]
            if scope in ("fold_a", "fold_b"):
                d = paired[(paired.metric == metric) & (paired.scope == scope) & (paired.seed != "mean")].copy()
                d["so"] = d.seed.astype(int).map(seed_order)
                d = d.sort_values("so")
                return [(int(r.seed), scope, float(r.A_value), float(r.B_value), float(r.delta))
                        for _, r in d.iterrows()]
            if scope == "all_6_cells":
                d = paired[(paired.metric == metric) & (paired.scope.isin(FOLDS)) & (paired.seed != "mean")].copy()
                d["so"] = d.seed.astype(int).map(seed_order)
                d["fo"] = d.scope.map(fold_order)
                d = d.sort_values(["so", "fo"])
                return [(int(r.seed), str(r.scope), float(r.A_value), float(r.B_value), float(r.delta))
                        for _, r in d.iterrows()]
            raise KeyError(scope)

        for _, arow in audit.iterrows():
            metric = arow["metric"]; scope = arow["scope"]
            cells = cells_for(metric, scope)
            self.assertEqual(len(cells), 3 if scope != "all_6_cells" else 6)
            saved = paired[(paired.metric == metric) & (paired.scope == scope)
                           & (paired.seed.astype(str) == "mean")].iloc[0]
            for fn in (report.worst_cell, verify._select_worst_cell):
                w = fn(cells, metric)
                self.assertAlmostEqual(w[4], arow["worst_delta"], places=12)
                self.assertAlmostEqual(float(w[0]), float(arow["worst_seed"]), places=12)
                exp_fold = arow["worst_fold"]
                if scope == "oof_mean_of_seeds":
                    self.assertIsNone(w[1])
                else:
                    self.assertEqual(str(w[1]), str(exp_fold))
            self.assertAlmostEqual(float(saved["worst_delta"]), arow["worst_delta"], places=12)
            self.assertAlmostEqual(float(saved["worst_seed"]), float(arow["worst_seed"]), places=12)
            saved_fold = "OOF" if pd.isna(saved["worst_fold"]) else str(saved["worst_fold"])
            self.assertEqual(saved_fold, str(arow["worst_fold"]))
            # old numeric-min values remain available as clearly named min_* fields
            mn = report.numeric_min_cell(cells)
            self.assertAlmostEqual(float(saved["min_delta"]), arow["reported_delta"], places=12)
            self.assertAlmostEqual(float(saved["min_seed"]), float(arow["reported_seed"]), places=12)
            self.assertAlmostEqual(mn[4], arow["reported_delta"], places=12)
            vmn = verify._select_numeric_min_cell(cells)
            self.assertAlmostEqual(vmn[4], arow["reported_delta"], places=12)


class TestSameKeyDecomposition(unittest.TestCase):
    def _synthetic(self):
        # true class 2 = DoS/DDoS for all rows
        y = np.array([2, 2, 2, 2, 2, 2, 2, 2, 2], dtype=np.int64)
        p1 = np.array([2, 2, 2, 3, 0, 0, 0, 3, 3], dtype=np.int64)  # G1
        p2 = np.array([2, 3, 0, 2, 2, 0, 3, 0, 4], dtype=np.int64)  # G1_no_graph
        mask = np.ones(len(y), dtype=bool)
        return y, p1, p2, mask

    def test_report_four_categories_are_mutually_exclusive(self):
        y, p1, p2, mask = self._synthetic()
        c = report.same_key_counts(y, p1, p2, 2, mask)
        self.assertEqual(c["support"], 9)
        self.assertEqual(c["both_correct"], 1)
        self.assertEqual(c["only_G1_correct"], 2)
        self.assertEqual(c["only_G1_no_graph_correct"], 2)
        self.assertEqual(c["both_wrong"], 4)
        self.assertEqual(c["both_wrong_both_normal"], 1)
        self.assertEqual(c["both_wrong_G1_normal_no_graph_wrong_type"], 1)
        self.assertEqual(c["both_wrong_no_graph_normal_G1_wrong_type"], 1)
        self.assertEqual(c["both_wrong_both_wrong_attack_type"], 1)
        self.assertEqual(sum(c[k] for k in report.FOUR_BOTH_WRONG_CATEGORIES), c["both_wrong"])
        self.assertEqual(c["both_wrong_anomaly_miss"], 1)  # alias, no subtraction
        self.assertEqual(c["only_G1_correct_other_anomaly_miss"], 1)  # p2 Normal, G1 correct
        self.assertEqual(c["only_G1_correct_other_type_confusion"], 1)  # p2=3, G1 correct
        self.assertEqual(c["only_G1_no_graph_correct_other_anomaly_miss"], 1)  # p1=0, p2 correct
        self.assertEqual(c["only_G1_no_graph_correct_other_type_confusion"], 1)

    def test_verify_independent_four_categories_match(self):
        y, p1, p2, mask = self._synthetic()
        exp = verify._same_key_expected(p1, p2, mask & (y == 2), 2)
        self.assertEqual(exp["both_wrong_both_normal"], 1)
        self.assertEqual(exp["both_wrong_G1_normal_no_graph_wrong_type"], 1)
        self.assertEqual(exp["both_wrong_no_graph_normal_G1_wrong_type"], 1)
        self.assertEqual(exp["both_wrong_both_wrong_attack_type"], 1)
        self.assertEqual(sum(exp[k] for k in verify.FOUR_BOTH_WRONG_CATEGORIES), exp["both_wrong"])
        rep = report.same_key_counts(y, p1, p2, 2, mask)
        for k in report.FOUR_BOTH_WRONG_CATEGORIES:
            self.assertEqual(rep[k], exp[k], k)

    def test_normal_class_has_no_attack_categories(self):
        y = np.array([0, 0], dtype=np.int64); p1 = np.array([0, 2]); p2 = np.array([0, 3])
        mask = np.ones(2, bool)
        c = report.same_key_counts(y, p1, p2, 0, mask)
        self.assertEqual(c["both_correct"], 1); self.assertEqual(c["both_wrong"], 1)
        for k in report.FOUR_BOTH_WRONG_CATEGORIES:
            self.assertIsNone(c[k])
        exp = verify._same_key_expected(p1, p2, mask, 0)
        for k in verify.FOUR_BOTH_WRONG_CATEGORIES:
            self.assertIsNone(exp[k])

    def test_real_totals_match_120a_expected(self):
        doc = json.loads((REV / "m4b_nograph_error_decomposition.json").read_text(encoding="utf-8"))
        mean = doc["mean_over_seeds_oof"]
        expected = {
            "both_wrong_both_normal": 6748.33,
            "both_wrong_G1_normal_no_graph_wrong_type": 4892.33,
            "both_wrong_no_graph_normal_G1_wrong_type": 272.67,
            "both_wrong_both_wrong_attack_type": 1591.00,
            "both_wrong_attack_only": 13504.33,
            "both_wrong_incl_normal": 13840.67,
            "both_correct": 650745.33,
        }
        for k, v in expected.items():
            self.assertAlmostEqual(float(mean[k]), v, places=2, msg=k)
        cats = [mean[k] for k in report.FOUR_BOTH_WRONG_CATEGORIES]
        self.assertAlmostEqual(sum(cats), mean["both_wrong_attack_only"], places=9)
        self.assertAlmostEqual(mean["both_wrong_attack_only"] + mean["both_wrong_normal_truth"],
                               mean["both_wrong_incl_normal"], places=9)
        self.assertTrue(doc["all_expected_120a_match"])

    def test_real_per_seed_counts_match_audit_error_cells(self):
        doc = json.loads((REV / "m4b_nograph_error_decomposition.json").read_text(encoding="utf-8"))
        audit = pd.read_csv(AUDIT / "error_cells.csv")
        mapping = {
            "both_miss": "both_wrong_both_normal",
            "only_G1_miss": "both_wrong_G1_normal_no_graph_wrong_type",
            "only_no_graph_miss": "both_wrong_no_graph_normal_G1_wrong_type",
            "both_wrong_attack_type": "both_wrong_both_wrong_attack_type",
        }
        for seed in SEEDS:
            sub = audit[audit.seed.astype(int) == seed]
            target = doc["per_seed_oof"][str(seed)]
            for acol, our in mapping.items():
                self.assertEqual(int(sub[acol].sum()), int(target[our]), (seed, acol))
            self.assertEqual(int(sub[["both_miss", "only_G1_miss", "only_no_graph_miss",
                                      "both_wrong_attack_type"]].to_numpy().sum()),
                             int(target["both_wrong_attack_only"]))
            self.assertEqual(int(target["both_wrong_attack_only"])
                             + int(target["both_wrong_normal_truth"]), int(target["both_wrong_incl_normal"]))
        for acol, our in mapping.items():
            self.assertAlmostEqual(float(audit[acol].sum()) / 3.0, mean_expected(doc, our), places=9)

    def test_same_key_csv_and_recomputation_from_rev_predictions(self):
        cfg, _ = nc.load_run_config(REV)
        data, man = nc.load_manifest_and_data(cfg)
        preds = nc.load_arm_predictions(REV, man)
        y = man["y"].to_numpy(dtype=np.int64)
        fold = man["fold"].astype(str).to_numpy()
        masks = {"fold_a": fold == "fold_a", "fold_b": fold == "fold_b", "OOF": np.ones(len(man), bool)}
        # independent verify recomputation of the error-decomposition CSV rows
        exp_rows = verify._expected_decomposition_rows(y, masks, preds)
        saved = pd.read_csv(REV / "m4b_nograph_error_decomposition.csv")
        self.assertEqual(len(saved), len(exp_rows))
        saved_keys = {(str(r["scope"]), str(r["seed"]), str(r["true_class"])): r for _, r in saved.iterrows()}
        for exp in exp_rows:
            kt = (str(exp["scope"]), str(exp["seed"]), str(exp["true_class"]))
            self.assertIn(kt, saved_keys)
            row = saved_keys[kt]
            for fld in ("n_support", "both_correct", "only_G1_correct", "only_G1_no_graph_correct",
                        "both_wrong", *verify.FOUR_BOTH_WRONG_CATEGORIES,
                        "both_wrong_attack_categories_sum", "both_wrong_normal_truth"):
                self.assertAlmostEqual(float(row[fld]), float(exp[fld]), places=9, msg=(kt, fld))
            self.assertEqual(bool(row["category_sum_plus_normal_truth_equals_both_wrong"]),
                             bool(exp["category_sum_plus_normal_truth_equals_both_wrong"]))
            if exp["true_class"] in ("ALL_ATTACK", "ALL_CLASSES") or exp["true_class"] != "Normal":
                self.assertTrue(bool(exp["category_sum_plus_normal_truth_equals_both_wrong"]))
        # same_key_2x2 categories agree with the decomposition for attack classes
        sk = pd.read_csv(REV / "m4b_nograph_same_key_2x2.csv")
        for _, row in sk[sk.seed.astype(str) == "42"].iterrows():
            if row["true_class"] == "Normal":
                continue
            self.assertAlmostEqual(
                sum(float(row[k]) for k in report.FOUR_BOTH_WRONG_CATEGORIES),
                float(row["both_wrong"]), places=9)
        # no flawed subtraction column remains
        self.assertNotIn("both_wrong_type_confusion", sk.columns)


def mean_expected(doc, key):
    return float(doc["mean_over_seeds_oof"][key])


class TestRevisionInvariants(unittest.TestCase):
    """Weights, per-run predictions, logs, results, order traces and main table are unchanged."""

    def test_original_and_rev_unchanged_artifact_hashes(self):
        rels = [
            "m4b_nograph_main_table.csv", "m4b_nograph_anomaly_detection.csv",
            "m4b_nograph_per_fold_diagnostics.csv", "m4b_nograph_confusion_matrices.csv",
            "m4b_nograph_five_class_metrics.csv", "m4b_nograph_fold_equal.csv",
            "m4b_nograph_group_equal.csv", "m4b_nograph_highlights.csv",
            "m4b_nograph_stability.csv", "m4b_nograph_cost_table.csv",
            "m4b_nograph_g1_replay.csv", "m4b_nograph_context_g1_inference_only.csv",
        ]
        for rel in rels:
            self.assertEqual(sha(ORIG / rel), sha(REV / rel), rel)
        # model weights, per-run predictions, logs, results, order traces, identity, audits
        for sub in ("arch/checkpoints", "arch/predictions", "arch/logs", "arch/results",
                    "arch/order_traces", "arch/identity", "arch/audits"):
            for p in sorted((ORIG / sub).rglob("*")):
                if p.is_file():
                    rel = str(p.relative_to(ORIG))
                    self.assertEqual(sha(ORIG / rel), sha(REV / rel), rel)
        # OOF parquet and G1 baseline replay predictions
        for p in sorted((ORIG / "arch").rglob("*.parquet")):
            rel = str(p.relative_to(ORIG))
            self.assertEqual(sha(ORIG / rel), sha(REV / rel), rel)
        # original frozen run checksums: 261/261 OK
        chk = subprocess.run(["shasum", "-a", "256", "-c", "checksums.txt"], cwd=str(ORIG),
                             capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stdout[-1000:] + chk.stderr[-1000:])
        self.assertEqual(sum(1 for line in chk.stdout.splitlines() if line.endswith(": OK")), 261)


class TestTrainingGuard(unittest.TestCase):
    """Temp-copy/test-budget integration tests for the per-non-first-task guard."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="nograph_120b_guard_"))
        cls.cfg_path = ROOT / "configs/p2/m4b_nograph_protocol.yaml"
        cls.train = ROOT / "scripts/p2/m4b_nograph_train.py"
        cls.verify = ROOT / "scripts/p2/m4b_nograph_verify.py"
        cls.pilot = cls.tmp / "pilot"
        cls.pilot_train = cls._run(cls.train, "--config", cls.cfg_path, "--no-snapshots",
                                   "--run-dir", cls.pilot, "--seeds", "42",
                                   "--folds", "fold_a", "fold_b", "--phase", "pilot",
                                   "--test-budget", "1")
        cls.pilot_verify = cls._run(cls.verify, "--mode", "pilot", "--run-dir", cls.pilot)
        cls.cfg, cls.protocol_sha = nc.load_run_config(cls.pilot)
        data, cls.man = nc.load_manifest_and_data(cls.cfg)
        views = nc.views_for_folds(data)
        cls.input_digests = {f: na.input_digest(views[f][0], views[f][1]) for f in FOLDS}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def _run(script, *args):
        return subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                              cwd=str(ROOT), capture_output=True, text=True)

    def _temp_source_root(self, name):
        """120C: temporary SOURCE COPY so dependency-mutation tests never touch the
        project working tree.  scripts/ + configs/ are copied; results/ and
        datasets/ are symlinked read-only."""
        src = self.tmp / f"src_{name}"
        if src.exists():
            shutil.rmtree(src)
        src.mkdir(parents=True)
        shutil.copytree(ROOT / "scripts", src / "scripts")
        shutil.copytree(ROOT / "configs", src / "configs")
        for d in ("results", "datasets"):
            (src / d).symlink_to(ROOT / d)
        return src

    def _run_src(self, src, *args):
        script = src / "scripts/p2/m4b_nograph_train.py"
        return subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                              cwd=str(src), capture_output=True, text=True)

    def _copy(self, name):
        dst = self.tmp / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.pilot, dst)
        return dst

    def _manifest(self, run):
        return json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))

    def test_normal_two_pilot_runs_and_verifies_in_temp_copy(self):
        self.assertEqual(self.pilot_train.returncode, 0, self.pilot_train.stdout[-2000:])
        self.assertEqual(self.pilot_verify.returncode, 0, self.pilot_verify.stdout[-2000:])
        self.assertEqual(self.pilot_train.stdout.count("fast guard"), 0)
        for fold in FOLDS:
            self.assertTrue((self.pilot / f"arch/results/G1_no_graph/{fold}_seed_42.json").exists())
            self.assertTrue((self.pilot / f"arch/checkpoints/G1_no_graph/{fold}_seed_42.pt").exists())
        ver = json.loads((self.pilot / "pilot_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(ver["all_passed"]); self.assertEqual(ver["exit_code"], 0)
        rep = json.loads((self.pilot / "pilot_report.json").read_text(encoding="utf-8"))
        self.assertEqual(set(rep["weight_hashes"]), {"fold_a|42", "fold_b|42"})
        self.assertTrue(rep["input_digests"])

    def test_later_only_entry_passes_fast_guard_and_continues(self):
        run = self._copy("later_only")
        r = self._run(self.train, "--config", self.cfg_path, "--no-snapshots", "--run-dir", run,
                      "--seeds", "2027", "--folds", "fold_a", "--test-budget", "1")
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1000:])
        self.assertTrue((run / "arch/results/G1_no_graph/fold_a_seed_2027.json").exists())
        m = self._manifest(run)
        self.assertEqual(m["status"], "test_complete")
        self.assertTrue(m["fast_guard_before_non_first_task"]["passed"])
        g = json.loads((run / "arch/audits/fast_guard/fold_a_seed_2027.json").read_text(encoding="utf-8"))
        self.assertTrue(g["passed"]); self.assertEqual(g["reasons"], [])
        b = json.loads((run / train.PILOT_BINDING_REL).read_text(encoding="utf-8"))
        self.assertTrue(b["values"]["pilot_weight_hashes"]["fold_a|42"])
        self.assertTrue(b["values"]["pilot_weight_hashes"]["fold_b|42"])

    def test_resume_with_pilot_tasks_present_uses_fast_guard_before_each_task(self):
        run = self._copy("resume_entry")
        pilot_ck = {f: sha(run / f"arch/checkpoints/G1_no_graph/{f}_seed_42.pt") for f in FOLDS}
        r = self._run(self.train, "--config", self.cfg_path, "--no-snapshots", "--run-dir", run,
                      "--seeds", "42", "2027", "--folds", "fold_a", "fold_b", "--resume",
                      "--test-budget", "1")
        self.assertEqual(r.returncode, 0, r.stdout[-2500:] + r.stderr[-1000:])
        for fold in FOLDS:
            self.assertTrue((run / f"arch/results/G1_no_graph/{fold}_seed_2027.json").exists())
            self.assertTrue((run / f"arch/audits/fast_guard/{fold}_seed_2027.json").exists())
            self.assertEqual(sha(run / f"arch/checkpoints/G1_no_graph/{fold}_seed_42.pt"), pilot_ck[fold])
        m = self._manifest(run)
        self.assertEqual(m["status"], "test_complete")
        self.assertTrue(m["fast_guard_before_non_first_task"]["passed"])
        gate = json.loads((run / "arch/audits/first_batch_gate.json").read_text(encoding="utf-8"))
        self.assertTrue(gate["passed"])

    def _gate(self, run):
        return train.first_batch_gate(run, self.protocol_sha, self.cfg, test_mode=True,
                                      log_path=run / "arch/audits/first_batch_gate.json",
                                      input_digests=self.input_digests)

    def test_fast_guard_passes_after_gate_and_blocks_all_mutations(self):
        run = self._copy("fast_guard_mutations")
        gate = self._gate(run)
        self.assertTrue(gate["passed"], gate["reasons"])
        self.assertTrue(gate["binding"]["written"])
        fg = train.fast_guard_non_first(run, self.protocol_sha, self.cfg, self.input_digests)
        self.assertTrue(fg["passed"], fg["reasons"])

        def check_blocked(label, reasons_expected, **kwargs):
            g = train.fast_guard_non_first(kwargs.pop("run", run), kwargs.pop("protocol_sha", self.protocol_sha),
                                           self.cfg, kwargs.pop("input_digests", self.input_digests))
            self.assertFalse(g["passed"], label)
            joined = "\n".join(g["reasons"])
            for token in reasons_expected:
                self.assertIn(token, joined, (label, joined))
            return g

        # (a) current pilot weight changed
        ck = run / "arch/checkpoints/G1_no_graph/fold_a_seed_42.pt"
        old = ck.read_bytes(); old_sha = sha(ck)
        try:
            bb = bytearray(old); bb[len(bb) // 2] ^= 0xFF; ck.write_bytes(bytes(bb))
            check_blocked("pilot weight", ["pilot_weight_hashes", "fold_a|42"])
        finally:
            ck.write_bytes(old)
        self.assertEqual(sha(ck), old_sha)

        # (b) protocol/config snapshot and protocol argument changed
        snap = run / "config_snapshot.yaml"
        old = snap.read_bytes(); old_sha = sha(snap)
        try:
            snap.write_bytes(old + b"\n# mutated protocol snapshot\n")
            check_blocked("protocol snapshot", ["config_snapshot_sha256"])
        finally:
            snap.write_bytes(old)
        self.assertEqual(sha(snap), old_sha)
        check_blocked("protocol argument", ["protocol_sha256"], protocol_sha="0" * 64)

        # (c) pilot verification report changed after gate
        pv = run / "pilot_verification.json"
        old = pv.read_bytes(); old_sha = sha(pv)
        try:
            pv.write_bytes(old + b"\n")
            check_blocked("pilot verification", ["pilot_verification_sha256"])
        finally:
            pv.write_bytes(old)
        self.assertEqual(sha(pv), old_sha)

        # (d) pilot report changed after gate
        pr = run / "pilot_report.json"
        old = pr.read_bytes(); old_sha = sha(pr)
        try:
            pr.write_bytes(old + b"\n")
            check_blocked("pilot report", ["pilot_report_sha256"])
        finally:
            pr.write_bytes(old)
        self.assertEqual(sha(pr), old_sha)

        # (e) dependency changed (in-process return-value mutation of dependency map)
        deps = nc.dependency_hashes(self.cfg)
        first = sorted(deps)[0]
        mut = dict(deps); mut[first] = "0" * 64
        with mock.patch.object(nc, "dependency_hashes", return_value=mut):
            check_blocked("dependency map", ["dependency_hashes", first])

        # (f) dependency/source file changed on disk — 120C: operate ONLY on a
        # temporary source copy; the project tree is never written.
        project_dep = ROOT / "scripts/p2/m4b_nograph_preflight.py"
        project_sha = sha(project_dep)
        src = self._temp_source_root("guard_fast")
        dep_file = src / "scripts/p2/m4b_nograph_preflight.py"
        old = dep_file.read_bytes(); old_sha = sha(dep_file)
        try:
            dep_file.write_bytes(old + b"\n# 120b guard dependency mutation test (temp copy)\n")
            with mock.patch.object(nc, "ROOT", src), mock.patch.object(train, "ROOT", src):
                g = check_blocked("dependency file", ["dependency_hashes", "train_source_hashes",
                                                      "scripts/p2/m4b_nograph_preflight.py"])
                self.assertTrue(any("dependency_hashes" in r for r in g["reasons"]))
                self.assertTrue(any("train_source_hashes" in r for r in g["reasons"]))
        finally:
            dep_file.write_bytes(old)
        self.assertEqual(sha(dep_file), old_sha)
        self.assertEqual(sha(project_dep), project_sha)
        self.assertTrue(train.fast_guard_non_first(run, self.protocol_sha, self.cfg, self.input_digests)["passed"])

    def test_entry_level_weight_mutation_blocks_before_next_task(self):
        run = self._copy("entry_changed_weight")
        ck = run / "arch/checkpoints/G1_no_graph/fold_a_seed_42.pt"
        bb = bytearray(ck.read_bytes()); bb[len(bb) // 2] ^= 0xFF; ck.write_bytes(bytes(bb))
        r = self._run(self.train, "--config", self.cfg_path, "--no-snapshots", "--run-dir", run,
                      "--seeds", "2027", "--folds", "fold_a", "--test-budget", "1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("BLOCKED first-batch gate", r.stdout)
        self.assertFalse((run / "arch/results/G1_no_graph/fold_a_seed_2027.json").exists())
        self.assertEqual(self._manifest(run).get("status"), "blocked_first_batch_gate")

    def test_entry_level_verification_mutation_blocks_after_gate_binding_exists(self):
        run = self._copy("entry_changed_verification")
        gate = self._gate(run)
        self.assertTrue(gate["passed"], gate["reasons"])
        pv = run / "pilot_verification.json"
        old = pv.read_bytes()
        pv.write_bytes(old + b"\n")
        r = self._run(self.train, "--config", self.cfg_path, "--no-snapshots", "--run-dir", run,
                      "--seeds", "2027", "--folds", "fold_a", "--test-budget", "1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("BLOCKED first-batch gate", r.stdout)
        self.assertIn("pilot_verification_sha256", r.stdout)
        self.assertFalse((run / "arch/results/G1_no_graph/fold_a_seed_2027.json").exists())
        self.assertEqual(self._manifest(run).get("status"), "blocked_first_batch_gate")

    def test_entry_level_dependency_mutation_blocks_before_next_task(self):
        run = self._copy("entry_changed_dependency")
        gate = self._gate(run)
        self.assertTrue(gate["passed"], gate["reasons"])
        # 120C: mutate the preflight script only in a temporary SOURCE COPY and run
        # the entry from that copy; the project working tree is untouched.
        src = self._temp_source_root("entry_dependency")
        dep_file = src / "scripts/p2/m4b_nograph_preflight.py"
        old = dep_file.read_bytes(); old_sha = sha(dep_file)
        project_dep = ROOT / "scripts/p2/m4b_nograph_preflight.py"
        project_sha = sha(project_dep)
        try:
            dep_file.write_bytes(old + b"\n# 120b guard entry dependency mutation test (temp copy)\n")
            r = self._run_src(src, "--config", self.cfg_path, "--no-snapshots", "--run-dir", run,
                              "--seeds", "2027", "--folds", "fold_a", "--test-budget", "1")
        finally:
            dep_file.write_bytes(old)
        self.assertEqual(sha(dep_file), old_sha)
        self.assertEqual(sha(project_dep), project_sha)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("BLOCKED first-batch gate", r.stdout)
        self.assertFalse((run / "arch/results/G1_no_graph/fold_a_seed_2027.json").exists())
        self.assertEqual(self._manifest(run).get("status"), "blocked_first_batch_gate")

    def test_entry_level_protocol_snapshot_mutation_blocks_after_gate_binding_exists(self):
        run = self._copy("entry_changed_protocol")
        gate = self._gate(run)
        self.assertTrue(gate["passed"], gate["reasons"])
        snap = run / "config_snapshot.yaml"
        old = snap.read_bytes()
        snap.write_bytes(old + b"\n# 120b mutated protocol snapshot\n")
        r = self._run(self.train, "--config", self.cfg_path, "--no-snapshots", "--run-dir", run,
                      "--seeds", "2027", "--folds", "fold_a", "--test-budget", "1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("REFUSE: existing config snapshot hash", r.stdout + r.stderr)
        self.assertFalse((run / "arch/results/G1_no_graph/fold_a_seed_2027.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
