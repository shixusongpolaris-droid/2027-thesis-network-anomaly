#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M3 prepare-mode tests: GO gate and canonical OOF manifest ordering/metadata."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_prepare as mp  # noqa: E402


class TestPrepare(unittest.TestCase):
    def test_prepare_cli_rejects_missing_fold_cache_without_side_effects(self):
        rid = f"gate_{os.getpid()}"
        out = ROOT / "results/p2" / f"m3_{rid}"
        if out.exists():
            import shutil
            shutil.rmtree(out)
        cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m3_prepare.py"),
               "--run-id", rid, "--fold-cache-dir", "results/p2/nonexistent_foldcache"]
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 2, p.stdout[-1000:] + p.stderr[-1000:])
        self.assertIn("fold cache dir missing or incomplete", p.stderr)
        self.assertFalse(out.exists())

    def test_canonical_oof_manifest_order_and_metadata(self):
        base = pd.Timestamp("2017-07-04 09:19:00")
        obs = pd.DataFrame({
            "row_id": [0, 1, 2, 3],
            "session": ["Wed", "Tue", "Tue", "Wed"],
            "record": [20, 30, 10, 5],
            "flow_start_window": [base + pd.Timedelta(days=1), base, base, base + pd.Timedelta(days=1)],
            "avail_window": [base + pd.Timedelta(days=1), base, base, base + pd.Timedelta(days=1)],
            "raw_label": ["PortScan", "BENIGN", "DoS Hulk", "BENIGN"],
            "scored": [True, True, True, True],
            "strict_keep": [True, True, True, True],
        })
        ft = pd.DataFrame({
            "session": ["Tue", "Wed"],
            "window_start": [base, base + pd.Timedelta(days=1)],
            "fold": ["fold_a", "fold_a"],
            "batch": ["cb01", "cb03"],
        })
        man = pd.DataFrame({
            "session": ["Wed", "Tue", "Tue", "Wed"],
            "record": [20, 30, 10, 5],
            "fold": ["fold_a"] * 4,
            "y": [1, 0, 2, 0],
            "target_order": [1, 0, 0, 1],
            "node_index": [0, 0, 1, 1],
            "avail_window": [str(base + pd.Timedelta(days=1))] * 2 + [str(base)] * 2,
            "window_key": ["Wed|x", "Tue|y", "Tue|y", "Wed|x"],
            "graph_fingerprint": ["a", "b", "b", "a"],
            "n_window_nodes": [10] * 4,
            "n_window_supervised": [10] * 4,
        })
        vocab = ["BENIGN", "DoS Hulk", "PortScan"]
        out = mp.canonical_oof_manifest(man, obs, vocab, mc.ALL_BATCHES, ft)
        # canonical order: Tue records 10,30 then Wed records 5,20
        self.assertEqual(out["session"].tolist(), ["Tue", "Tue", "Wed", "Wed"])
        self.assertEqual(out["record"].tolist(), [10, 30, 5, 20])
        self.assertEqual(out["oof_order"].tolist(), [0, 1, 2, 3])
        self.assertEqual(out["activity"].tolist(), ["DoS Hulk", "BENIGN", "BENIGN", "PortScan"])
        self.assertEqual(out["capture_batch"].tolist(), ["cb01", "cb01", "cb03", "cb03"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
