#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M3 protocol / candidate matrix / GO-gate / fold-table contract tests (no training)."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402


class TestM3Protocol(unittest.TestCase):
    def test_protocol_loads_and_has_required_sections(self):
        p = mc.load_protocol()
        for key in ("version", "go_gate", "data", "folds", "seeds", "runtime", "budgets",
                    "candidate_matrix", "loss_and_weights", "selector", "metrics",
                    "selection_and_reporting", "artifacts", "strict_v2_freeze", "runtime_expectations"):
            self.assertIn(key, p, key)
        self.assertEqual(p["seeds"], [42, 2027, 3407])
        self.assertEqual(p["runtime"]["device"], "cpu")
        self.assertTrue(p["runtime"]["forbid_mps"])
        self.assertEqual(p["budgets"]["gat"]["lr"], 0.005)
        self.assertEqual(p["budgets"]["gat"]["weight_decay"], 0.0001)
        self.assertEqual(p["budgets"]["gat"]["max_epochs"], 61)
        self.assertEqual(p["budgets"]["gat"]["early_stopping_patience"], 6)
        self.assertEqual(p["runtime"]["torch_threads"], 4)
        self.assertEqual(p["runtime"]["max_parallel_jobs"], 3)

    def test_candidate_matrix_15_one_factor(self):
        res = mc.validate_candidate_matrix()
        self.assertTrue(res["ok"], res["problems"])
        self.assertEqual(res["n_candidates"], 15)
        self.assertEqual(res["n_runs"], 90)
        self.assertEqual([c["id"] for c in mc.CANDIDATES], [
            "C0-GAT", "C0-XGB99", "C0-MLP99", "C0-GAT76", "C0-MLP76",
            "C1-shuffle", "C2-activity-equal", "C2-class-weight", "C3-grouped-val-selector",
            "C4-hide-port", "C4-zero-service-attrs", "C4-service-bucket",
            "C5-no-service-history", "C5-host-only", "C5-host-addback"])
        # parent ids and one-factor semantics
        self.assertIsNone(mc.CANDIDATE_BY_ID["C0-GAT"]["parent"])
        for cid in ("C1-shuffle", "C2-activity-equal", "C2-class-weight", "C3-grouped-val-selector",
                    "C4-hide-port", "C4-zero-service-attrs", "C4-service-bucket",
                    "C5-no-service-history", "C5-host-only", "C5-host-addback"):
            c = mc.CANDIDATE_BY_ID[cid]
            self.assertEqual(c["parent"], "C0-GAT", cid)
            p = mc.CANDIDATE_BY_ID["C0-GAT"]
            changed = [f for f in mc.FACTOR_FIELDS if c[f] != p[f]]
            self.assertEqual(len(changed), 1, f"{cid}: {changed}")
        self.assertEqual([mc.CANDIDATE_BY_ID[c][f] for c in ("C1-shuffle",) for f in ("training_order",)], ["shuffle"])
        self.assertEqual(mc.CANDIDATE_BY_ID["C2-activity-equal"]["loss"], "activity_equal")
        self.assertEqual(mc.CANDIDATE_BY_ID["C2-class-weight"]["loss"], "class_weight")
        self.assertEqual(mc.CANDIDATE_BY_ID["C3-grouped-val-selector"]["selector"], "grouped")
        self.assertEqual(mc.CANDIDATE_BY_ID["C4-service-bucket"]["service_view"], "bucket")
        self.assertEqual(mc.CANDIDATE_BY_ID["C5-host-addback"]["input"], "host_addback86")
        self.assertEqual(mc.INPUT_DIM, {"full99": 99, "full76": 76, "no_service_history84": 84,
                                        "host_only78": 78, "host_addback86": 86})

    def test_validate_rejects_two_factor_change(self):
        cands = copy.deepcopy(mc.CANDIDATES)
        for c in cands:
            if c["id"] == "C1-shuffle":
                c["loss"] = "class_weight"
        res = mc.validate_candidate_matrix(cands)
        self.assertFalse(res["ok"])
        self.assertTrue(any("C1-shuffle" in p for p in res["problems"]))

    def test_oof_decision_frozen_and_accounting(self):
        p = mc.load_protocol()
        dec = p["folds"]["oof_manifest_decision"]
        self.assertEqual(dec["decision"], "use the strict v2 fold-epoch OOF manifest (704,192 keys) for all M3 candidates; frozen before any outcome; no future change")
        a = dec["exact_accounting"]
        self.assertEqual(a["old_frozen_scored_matched"], 704738)
        self.assertEqual(a["lost_to_cross_fold_isolation"], 546)
        self.assertEqual(a["oof_keys"], 704192)
        self.assertEqual(a["old_frozen_scored_matched"] - a["lost_to_cross_fold_isolation"], a["oof_keys"])
        self.assertEqual(a["oof_by_fold"]["fold_a"] + a["oof_by_fold"]["fold_b"], a["oof_keys"])
        self.assertEqual(sum(a["oof_supports"].values()), a["oof_keys"])
        self.assertEqual(a["v1_canonical_strict_keys"], 703736)
        self.assertEqual(a["intersection_oof_with_v1_canonical"], 703667)
        self.assertEqual(a["v1_canonical_lost_in_fold_oof"], 69)
        self.assertEqual(a["oof_extra_vs_v1_canonical"], 525)
        self.assertEqual(a["v1_canonical_strict_keys"] - a["v1_canonical_lost_in_fold_oof"] + a["oof_extra_vs_v1_canonical"], a["oof_keys"])
        self.assertEqual(a["intersection_oof_with_v1_canonical"] + a["oof_extra_vs_v1_canonical"], a["oof_keys"])
        exp = p["runtime_expectations"]
        self.assertEqual(exp["oof_supervised_keys"], 704192)
        self.assertEqual(exp["oof_by_fold"], {"fold_a": 227699, "fold_b": 476493})
        self.assertEqual(exp["oof_class_supports"], {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275,
                                                     "BruteForce": 13833, "WebAttack": 2117})
        self.assertEqual(sum(exp["fold_a_val_supports"].values()), 227699)
        self.assertEqual(sum(exp["fold_b_val_supports"].values()), 476493)
        self.assertEqual(exp["target_windows_total"], 301)
        self.assertEqual(exp["target_windows_fold_a"], 159)
        self.assertEqual(exp["target_windows_fold_b"], 142)

    def test_fold_allocation_contract(self):
        p = mc.load_protocol()
        self.assertEqual(p["folds"]["val_batches"]["fold_a"], ["cb01", "cb03", "cb05", "cb07", "cb09", "cb11"])
        self.assertEqual(p["folds"]["val_batches"]["fold_b"], ["cb02", "cb04", "cb06", "cb08", "cb10", "cb12"])
        self.assertEqual(sorted(mc.FOLD_VAL_BATCHES["fold_a"] + mc.FOLD_VAL_BATCHES["fold_b"]), mc.ALL_BATCHES)
        for f in mc.FOLDS:
            self.assertEqual(sorted(mc.FOLD_VAL_BATCHES[f]), sorted(mc.FOLD_TRAIN_BATCHES["fold_b" if f == "fold_a" else "fold_a"]))

    def test_go_gate_blocks_before_freeze_and_go(self):
        p = mc.load_protocol()
        r = mc.go_gate(p, go_flag=False)
        self.assertFalse(r["allowed"])
        self.assertFalse(r["go"])
        # GO alone is insufficient while protocol is draft / v2 not frozen (explicit draft copy)
        draft = copy.deepcopy(p)
        draft["status"] = "draft_pre_GO_pending_strict_v2_freeze_and_independent_review"
        draft["strict_v2_freeze"] = {"status": "pending", "script_sha256": None, "config_sha256": None,
                                     "canonical_run": None, "fold_cache_run": None, "independent_review": None}
        r2 = mc.go_gate(draft, go_flag=True)
        self.assertFalse(r2["allowed"])
        self.assertTrue(any("status" in x or "strict_v2_freeze" in x for x in r2["reasons"]))
        # synthetic frozen protocol + explicit GO passes
        pf = copy.deepcopy(p)
        pf["status"] = "frozen_for_M3_training"
        pf["strict_v2_freeze"] = {"status": "frozen", "script_sha256": "a" * 64, "config_sha256": "b" * 64,
                                  "canonical_run": "results/p2/m2_strict_v2_x",
                                  "fold_cache_run": "results/p2/m2_strict_v2_foldcache_x",
                                  "independent_review": "PASS"}
        ok = mc.go_gate(pf, go_flag=True)
        self.assertTrue(ok["allowed"], ok["reasons"])
        bad = mc.go_gate(pf, go_flag=True, freeze_manifest={"script_sha256": "c" * 64, "config_sha256": "b" * 64,
                                                             "canonical_run": "results/p2/m2_strict_v2_x"})
        self.assertFalse(bad["allowed"])
        # prepare gate: draft not allowed; frozen code/cache state (current protocol) or frozen training state allowed
        self.assertFalse(mc.prepare_gate(draft)["allowed"])
        self.assertTrue(mc.prepare_gate(pf)["allowed"])
        self.assertTrue(mc.prepare_gate(p)["allowed"], mc.prepare_gate(p)["reasons"])
        # a protocol whose code/config hashes are present but caches missing is not ready for prepare
        noch = copy.deepcopy(p)
        noch["strict_v2_freeze"] = dict(noch["strict_v2_freeze"])
        noch["strict_v2_freeze"].pop("canonical_run", None)
        self.assertFalse(mc.prepare_gate(noch)["allowed"])


class TestM3FoldsCsv(unittest.TestCase):
    def test_fold_table_coverage_and_batches(self):
        f = pd.read_csv(ROOT / mc.FOLDS_PATH)
        self.assertEqual(list(f.columns), ["session", "window_start", "fold", "batch"])
        f["window_start"] = pd.to_datetime(f["window_start"])
        self.assertEqual(len(f), 1481)
        self.assertEqual(set(f["fold"]), {"fold_a", "fold_b"})
        self.assertEqual(f["fold"].value_counts().to_dict(), {"fold_b": 1095, "fold_a": 386})
        mb = f[f["batch"].notna() & (f["batch"].astype(str) != "")]
        self.assertEqual(sorted(mb["batch"].unique()), mc.ALL_BATCHES)
        for fold, batches in mc.FOLD_VAL_BATCHES.items():
            got = sorted(f.loc[f["fold"] == fold, "batch"].dropna().astype(str).unique())
            self.assertEqual(got, sorted(batches), fold)
        # unique session/window; four sessions are shared by design; FriDDoS only exists in fold_b (cb12)
        self.assertFalse(f.duplicated(["session", "window_start"]).any())
        for fold in mc.FOLDS:
            got = set(f.loc[f["fold"] == fold, "session"])
            self.assertTrue(got.issubset(set(mc.SESSION_ORDER)))
            if fold == "fold_b":
                self.assertEqual(got, set(mc.SESSION_ORDER))
            else:
                self.assertEqual(got, {"Tue", "Wed", "ThuAM", "FriPortScan"})
        shared = set(f.loc[f["fold"] == "fold_a", "session"]) & set(f.loc[f["fold"] == "fold_b", "session"])
        self.assertEqual(shared, {"Tue", "Wed", "ThuAM", "FriPortScan"})
        # each M1 batch block maps to one fold and the number of windows in the batch range matches the M1 table
        cv = pd.read_csv(ROOT / mc.M1_CV_BATCHES)
        sm = pd.read_csv(ROOT / "results/activity_clock/activity/split_manifest.csv", parse_dates=["window_1min"])
        from scripts.p2 import strict_isolation as si
        from scripts.p2 import strict_v2 as sv2
        cfg = sv2.load_config(str(ROOT / mc.STRICT_V2_CONFIG))
        cutoff = int(cfg["clock"]["shift_cutoff_hour"]); shift = int(cfg["clock"]["shift_hours"])
        bfold = {b: fold for fold, bs in mc.FOLD_VAL_BATCHES.items() for b in bs}
        for _, row in cv.iterrows():
            b = row["heldout_batch"]
            self.assertEqual(mb.loc[mb["batch"] == b, "fold"].nunique(), 1, b)
            self.assertEqual(bfold[b], mb.loc[mb["batch"] == b, "fold"].iloc[0], b)
            # old scored windows in the corrected batch range equal the M1 window count and map to this batch/fold
            a = pd.Timestamp(row["raw_start"]); z = pd.Timestamp(row["raw_end"])
            if a.hour < cutoff:
                a = a + pd.Timedelta(hours=shift)
            if z.hour < cutoff:
                z = z + pd.Timedelta(hours=shift)
            short = si.M1_FOLD_FILE_TO_SHORT[str(row["file"])]
            old = sm[(sm["file"].map(si.SESSION_SHORT) == short) & (sm["window_1min"] >= a) & (sm["window_1min"] <= z)]
            self.assertEqual(len(old), int(row["windows"]), b)
            mm = f.merge(old[["window_1min"]].assign(session=short).rename(columns={"window_1min": "window_start"}),
                         on=["session", "window_start"], how="inner")
            self.assertEqual(len(mm), len(old), b)
            self.assertTrue((mm["batch"] == b).all(), b)
            self.assertTrue((mm["fold"] == bfold[b]).all(), b)
        # both folds contain all 5 classes in old batch supports (pre-isolation)
        for fold, batches in mc.FOLD_VAL_BATCHES.items():
            rows = cv[cv["heldout_batch"].isin(batches)]
            for c in mc.CLASSES:
                self.assertGreater(int(rows[f"val_{c}_flows"].sum()), 0, f"{fold}/{c}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
