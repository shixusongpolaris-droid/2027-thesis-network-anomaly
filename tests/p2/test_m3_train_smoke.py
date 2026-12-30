#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M3 training harness tests: loss formulas, determinism and synthetic CLI smoke."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_metrics as mm  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m3_train as mt  # noqa: E402


class TestLossFormulas(unittest.TestCase):
    def test_plain_activity_equal_class_weight(self):
        torch.manual_seed(0)
        logits = torch.randn(12, 5, requires_grad=True)
        y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4])
        activity = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3])
        # plain CE
        loss, diag = mmodel._loss_and_diag(logits, y, activity, "ce", None)
        self.assertAlmostEqual(float(loss.detach()), float(torch.nn.functional.cross_entropy(logits.detach(), y)), places=6)
        # activity-equal: mean over activities of within-activity mean CE (weights pre-registered)
        ce = torch.nn.functional.cross_entropy(logits, y, reduction="none")
        acts = np.unique(activity)
        exp = sum(float(ce.detach()[torch.as_tensor(activity == a)].mean()) for a in acts) / len(acts)
        loss_a, diag_a = mmodel._loss_and_diag(logits, y, activity, "activity_equal", None)
        self.assertAlmostEqual(float(loss_a.detach()), exp, places=6)
        # activity losses sum to the graph loss; an activity's share is mean_CE_a / sum_b mean_CE_b
        # (the equal weighting is implemented by the per-flow weights u_i=1/(A*n_a), verified via loss_a)
        A = len(acts)
        self.assertAlmostEqual(sum(diag_a["activity_loss"].values()) / float(loss_a.detach()), 1.0, places=6)
        ce_by_act = [float(ce.detach()[torch.as_tensor(activity == a)].mean()) for a in acts]
        exp_share = [x / sum(ce_by_act) for x in ce_by_act]
        for a in acts:
            self.assertAlmostEqual(diag_a["activity_loss"][int(a)] / float(loss_a.detach()), exp_share[list(acts).index(a)], places=5)
        # class weights: exact PyTorch weighted CE mean
        w = torch.tensor([1.0, 2.0, 1.5, 0.7, 3.0])
        loss_c, diag_c = mmodel._loss_and_diag(logits, y, activity, "class_weight", w)
        exp_c = torch.nn.functional.cross_entropy(logits, y, weight=w)
        self.assertAlmostEqual(float(loss_c.detach()), float(exp_c.detach()), places=6)
        # gradient shares sum to 1 and loss shares sum to 1
        for d in (diag, diag_a, diag_c):
            self.assertAlmostEqual(sum(d["class_loss"]) / d["loss"], 1.0, places=5)
            self.assertAlmostEqual(sum(d["class_grad"]) / d["total_grad_mass"], 1.0, places=5)
            self.assertAlmostEqual(sum(d["activity_loss"].values()) / d["loss"], 1.0, places=5)
            self.assertAlmostEqual(sum(d["activity_grad"].values()) / d["total_grad_mass"], 1.0, places=5)


class TestDeterminism(unittest.TestCase):
    def test_mlp_same_seed_reproducible(self):
        data = mt.make_smoke_data()
        cand = mc.CANDIDATE_BY_ID["C0-MLP99"]
        views_fit, views_val, _ = mt.build_view_pair(data["folds"]["fold_a"]["graphs_fit"],
                                                     data["folds"]["fold_a"]["graphs_val"], cand)
        exp = mt._expected_val_codes("fold_a", data["batch_vocab"])
        kw = dict(fold="fold_a", activity_vocab=data["activity_vocab"], batch_vocab=data["batch_vocab"],
                  expected_val_batch_codes=exp, max_epochs=3, patience=2, torch_threads=1)
        r1 = mmodel.train_torch_candidate(views_fit, views_val, cand, 42, **kw)
        r2 = mmodel.train_torch_candidate(views_fit, views_val, cand, 42, **kw)
        p1 = r1["predictions"]; p2 = r2["predictions"]
        self.assertTrue(np.array_equal(p1["y"].to_numpy(), p2["y"].to_numpy()))
        self.assertTrue(np.allclose(p1[[f"p_{c}" for c in mc.CLASSES]].to_numpy(),
                                    p2[[f"p_{c}" for c in mc.CLASSES]].to_numpy(), atol=1e-7))
        self.assertTrue(np.array_equal(p1["pred"].to_numpy(), p2["pred"].to_numpy()))
        self.assertEqual(r1["best_epoch"], r2["best_epoch"])
        self.assertEqual(r1["n_params"], r2["n_params"])
        # gradient contribution logs exist
        self.assertEqual(len(r1["logs"]), r1["epochs_run"])
        g = r1["logs"][0]["gradient"]
        for k in ("class_loss_share", "class_grad_mass_share", "activity_loss_share", "activity_grad_mass_share",
                  "top_graphs", "n_graphs", "total_grad_mass"):
            self.assertIn(k, g)


class TestSmokeCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_id = f"test_{os.getpid()}"
        cls.out = ROOT / "results/p2" / f"m3_smoke_{cls.run_id}"
        if cls.out.exists():
            shutil.rmtree(cls.out)
        cls.cands = ["C0-GAT", "C0-XGB99", "C0-MLP99", "C2-activity-equal", "C2-class-weight",
                     "C3-grouped-val-selector", "C4-service-bucket", "C5-host-addback"]
        cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m3_train.py"), "--smoke",
               "--run-id", cls.run_id, "--candidates", ",".join(cls.cands)]
        cls.proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
        cls.stdout = cls.proc.stdout
        cls.stderr = cls.proc.stderr

    @classmethod
    def tearDownClass(cls):
        if cls.out.exists():
            shutil.rmtree(cls.out)

    def test_exit_and_failures(self):
        self.assertEqual(self.proc.returncode, 0, msg=(self.stdout[-3000:] + "\n" + self.stderr[-3000:]))
        f = json.loads((self.out / "failures.json").read_text(encoding="utf-8"))
        self.assertEqual(f["n"], 0, f)

    def test_manifest_and_checksums(self):
        man = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(man["synthetic_only"])
        self.assertFalse(man["used_raw_data"])
        self.assertIn("SYNTHETIC", man["stage"])
        self.assertEqual(man["seeds"], [42, 2027])
        self.assertEqual(sorted(man["candidates"]), sorted(self.cands))
        chk = (self.out / "checksums.txt").read_text(encoding="utf-8").strip().splitlines()
        self.assertGreater(len(chk), 30)
        self.assertTrue((self.out / "report.md").exists())
        self.assertTrue((self.out / "selection.json").exists())
        self.assertTrue((self.out / "summary.json").exists())
        self.assertTrue((self.out / "summary.csv").exists())

    def test_all_candidates_complete_and_predictions_verify(self):
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["mode"], "smoke")
        for c in self.cands:
            self.assertTrue(summary["candidates"][c]["complete"], c)
        man = pd.read_csv(self.out / "prepared" / "oof_manifest.csv.gz") if (self.out / "prepared" / "oof_manifest.csv.gz").exists() else None
        # smoke OOF manifest is not written to prepared; reconstruct canonical from one predictions file
        preds = sorted((self.out / "predictions").glob("*_seed_*_oof.parquet"))
        self.assertEqual(len(preds), len(self.cands) * len(mt.SMOKE_SEEDS))
        base = pd.read_parquet(self.out / "predictions" / "C0-GAT_seed_42_oof.parquet")
        manifest = base[["session", "record", "fold", "y"]].copy()
        # all models share exactly the same prediction keys and supports
        for c in self.cands:
            for s in mt.SMOKE_SEEDS:
                p = pd.read_parquet(self.out / "predictions" / f"{c}_seed_{s}_oof.parquet")
                v = mm.verify_oof_predictions(p, manifest)
                self.assertTrue(v["passed"], f"{c}/{s}: {v}")
                self.assertEqual(set(zip(p["session"], p["record"])), set(zip(base["session"], base["record"])))
        # C2 gradient diagnostics present in logs
        log_path = self.out / "logs" / "C2-activity-equal" / "fold_a_seed_42.jsonl"
        rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertIn("activity_loss_share", rec["gradient"])
        self.assertIn("class_grad_mass_share", rec["gradient"])
        self.assertIn("top_graphs", rec["gradient"])
        # C3 uses grouped selector
        c3 = json.loads((self.out / "results" / "C3-grouped-val-selector" / "fold_a_seed_42.json").read_text(encoding="utf-8"))
        self.assertEqual(c3["selector"], "grouped")
        # C5 host-addback uses 86 flow dims
        c5 = json.loads((self.out / "results" / "C5-host-addback" / "fold_a_seed_42.json").read_text(encoding="utf-8"))
        self.assertEqual(c5["flow_dim"], 86)
        # validation grouped metrics logged every epoch for GAT runs
        rec_gat = json.loads((self.out / "logs" / "C0-GAT" / "fold_a_seed_42.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertIn("grouped", rec_gat["val"])
        self.assertIn("per_class_recall", rec_gat["val"]["pooled"])
        self.assertIn("per_class_precision", rec_gat["val"]["pooled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
