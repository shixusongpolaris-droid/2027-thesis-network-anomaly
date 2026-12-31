#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""122A P2 unit tests: per-epoch actual-order evidence and its verifier."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m4b_no_service_verify as nv
from scripts.p2 import m4b_train_adapter as adapter


def _fps(n=4):
    return [hashlib.sha256(f"item{i}".encode()).hexdigest() for i in range(n)]


def _plan(n=4):
    fps = _fps(n)
    return {"fingerprints": fps, "n_train": n,
            "epoch_digest": hashlib.sha256("\n".join(fps).encode()).hexdigest(),
            "order": [{"window_key": f"w{i}", "target_order": i} for i in range(n)]}


def _epoch(e, seq, fps, exp):
    rec_fps = [fps[j] for j in seq]
    return {"epoch": e, "n_forwards": len(seq), "window_index_sequence": list(seq),
            "window_sequence_digest": hashlib.sha256(",".join(map(str, seq)).encode()).hexdigest(),
            "fingerprint_digest": hashlib.sha256("\n".join(rec_fps).encode()).hexdigest(),
            "expected_fingerprint_digest": exp, "matches_plan": seq == list(range(len(fps)))}


def _trace(plan, epochs=2):
    fps, exp = plan["fingerprints"], plan["epoch_digest"]
    actual = [_epoch(e + 1, list(range(len(fps))), fps, exp) for e in range(epochs)]
    return {"order_evidence_version": 2, "order_epoch_evidence_passed": True, "actual_epochs": actual,
            "actual_epochs_sha256": adapter.epochs_evidence_digest(actual)}


class TestEpochOrderEvidence(unittest.TestCase):
    def test_clean_v2_passes_and_legacy_is_preserved(self):
        plan = _plan(); tr = _trace(plan)
        ev = nv.verify_epoch_order_evidence(tr, plan, 2)
        self.assertTrue(ev["passed"]); self.assertFalse(ev["legacy"])
        self.assertEqual(ev["n_epochs"], 2)
        leg = nv.verify_epoch_order_evidence({"all_epochs_match": True}, plan, 1)
        self.assertIsNone(leg["passed"]); self.assertTrue(leg["legacy"])

    def test_permutation_rejected(self):
        plan = _plan(); tr = _trace(plan)
        tr["actual_epochs"][1]["window_index_sequence"] = [0, 2, 1, 3]
        ev = nv.verify_epoch_order_evidence(tr, plan, 2)
        self.assertFalse(ev["passed"])
        self.assertTrue(any("order differs" in x for x in ev["issues"]))

    def test_truncated_and_missing_rejected(self):
        plan = _plan(); tr = _trace(plan)
        tr2 = json.loads(json.dumps(tr)); tr2["actual_epochs"] = tr2["actual_epochs"][:1]
        self.assertFalse(nv.verify_epoch_order_evidence(tr2, plan, 2)["passed"])
        tr3 = json.loads(json.dumps(tr)); tr3.pop("actual_epochs")
        self.assertFalse(nv.verify_epoch_order_evidence(tr3, plan, 2)["passed"])

    def test_digest_tamper_rejected(self):
        plan = _plan(); tr = _trace(plan)
        tr["actual_epochs"][0]["fingerprint_digest"] = "0" * 64
        self.assertFalse(nv.verify_epoch_order_evidence(tr, plan, 2)["passed"])
        tr2 = _trace(plan); tr2["actual_epochs_sha256"] = "0" * 64
        self.assertFalse(nv.verify_epoch_order_evidence(tr2, plan, 2)["passed"])
        tr3 = _trace(plan); tr3["actual_epochs"][0]["window_sequence_digest"] = "0" * 64
        self.assertFalse(nv.verify_epoch_order_evidence(tr3, plan, 2)["passed"])

    def test_out_of_range_and_epoch_count_rejected(self):
        plan = _plan(); tr = _trace(plan)
        tr["actual_epochs"][0]["window_index_sequence"] = [0, 1, 2, 9]
        self.assertFalse(nv.verify_epoch_order_evidence(tr, plan, 2)["passed"])
        tr2 = _trace(plan); tr2["actual_epochs"][0]["epoch"] = 7
        self.assertFalse(nv.verify_epoch_order_evidence(tr2, plan, 2)["passed"])


class TestAdapterPerEpochRecords(unittest.TestCase):
    def test_check_full_forward_sequence_records_per_epoch_and_detects_deviation(self):
        plan = _plan(3)
        old_plan, old_recs = adapter._EXPECTED_PLAN, list(adapter._FORWARD_RECORDS)
        try:
            adapter._EXPECTED_PLAN = plan
            recs = []
            for _ in range(2):
                for i in range(3):
                    recs.append({"window_key": f"w{i}", "target_order": i,
                                 "fingerprint": plan["fingerprints"][i], "n_sup": 1})
            adapter._FORWARD_RECORDS[:] = recs
            seq = adapter.check_full_forward_sequence(2)
            self.assertTrue(seq["passed"])
            self.assertEqual(seq["order_evidence_version"], 2)
            self.assertEqual(len(seq["actual_epochs"]), 2)
            self.assertEqual(seq["actual_epochs"][0]["window_index_sequence"], [0, 1, 2])
            self.assertTrue(all(e["matches_plan"] for e in seq["actual_epochs"]))
            self.assertEqual(seq["actual_epochs_sha256"], adapter.epochs_evidence_digest(seq["actual_epochs"]))
            # swap two actual forwards in epoch 2 -> mismatch and digest changes
            adapter._FORWARD_RECORDS[4], adapter._FORWARD_RECORDS[5] = adapter._FORWARD_RECORDS[5], adapter._FORWARD_RECORDS[4]
            bad = adapter.check_full_forward_sequence(2)
            self.assertFalse(bad["passed"])
            self.assertFalse(bad["actual_epochs"][1]["matches_plan"])
            self.assertNotEqual(bad["actual_epochs"][1]["window_index_sequence"], [0, 1, 2])
        finally:
            adapter._EXPECTED_PLAN = old_plan
            adapter._FORWARD_RECORDS[:] = old_recs


if __name__ == "__main__":
    unittest.main(verbosity=2)
