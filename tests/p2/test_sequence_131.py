#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 131 regression tests: task-scoped guard and synthetic trainer smoke.

Only synthetic graphs/histories are used.  The optimizer smoke is not a formal
study task and consumes no study budget.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_models as m3m  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402
from scripts.p2 import sequence_130 as s130  # noqa: E402
from scripts.p2 import sequence_131 as s  # noqa: E402
from scripts.p2 import sequence_131_train as t131  # noqa: E402
from scripts.p2 import synthetic_graph as sg  # noqa: E402


class TestSequence131(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.graph = sg.multi_neighbor_graph(flow_dim=99, seed=42)
        cls.x = cls.graph.x_dict
        cls.e = cls.graph.edges("legacy")
        cls.n = cls.graph.n_flows

    def _case(self):
        mask = torch.tensor([True, True, True, True, False, False, False])
        y_all = torch.tensor([0, 1, 2, 3, 4, 0, 1])
        activity = torch.zeros(self.n, dtype=torch.int64)
        batch = torch.zeros(self.n, dtype=torch.int64)
        raw = np.random.default_rng(131).integers(0, 6, size=(3, 60)).astype(np.int32)
        fh = self.e[("flow", "to", "host")]
        src = fh[1, :self.n].detach().cpu().numpy().astype(np.int64)
        uniq = np.unique(src)
        local = np.searchsorted(uniq, src).astype("<i4")
        global_i = local.copy()
        sup = np.flatnonzero(mask.numpy().astype(bool))
        expected = {
            "first_row": 0, "hosts": int(len(uniq)), "nodes": int(self.n),
            "supervised": int(len(sup)),
            "counts_sha256": s130.sha256_int32(raw),
            "local_sha256": s130.sha256_int32(local),
            "global_sha256": s130.sha256_int32(global_i),
            "sup_idx_sha256": s130.sha256_int32(sup),
        }
        windows, targets, comps, items = [], [], [], []
        for k in (0, 1):
            w = f"Syn|w{k}"
            view = {
                "window_key": w, "session": "Syn", "window_start": "2017-01-01 00:00:00",
                "target_order": k, "x_dict": self.x, "edge_index_dict": self.e,
                "flow_x": self.x["flow"], "flow_keys": [("Syn", i) for i in range(self.n)],
                "supervised": mask, "y": y_all, "activity": activity, "batch": batch,
                "n_flows": self.n, "n_hosts": int(self.x["host"].shape[0]),
                "n_services": int(self.x["service"].shape[0]),
            }
            item = m3m._prepare_items([view], "gat")[0]
            windows.append(w); targets.append(k); comps.append(adapter.view_components(view))
            items.append((view, item))
        detail = {
            "windows_fit": windows, "target_orders_fit": targets, "components_fit": comps,
            "n_fit": 2,
            "windows_val": windows, "target_orders_val": targets, "components_val": comps,
            "n_val": 2,
        }
        bound = {"architecture": "G1", "input_digests": {"fold_a": "synthetic"},
                 "detail": {"fold_a": detail}}
        fit_bindings, val_bindings = [], []
        for k, (view, item) in enumerate(items):
            w = windows[k]
            keys_sha = s130.keys_digest(item["keys"])
            y_sha = s130.sha256_int64(item["y"].numpy())
            e = dict(expected)
            fit_bindings.append(s130.build_window_binding(
                view, item, raw, e, fold="fold_a", split="fit",
                expected_components=comps[k], expected_keys_sha256=keys_sha,
                expected_y_sha256=y_sha, oof_fold="fold_b", target_order=k, order_index=k))
            val_bindings.append(s130.build_window_binding(
                view, item, raw, e, fold="fold_a", split="val",
                expected_components=comps[k], expected_keys_sha256=keys_sha,
                expected_y_sha256=y_sha, oof_fold="fold_a", target_order=k, order_index=k))
        task = s.TaskSpec("syn_T_fold_a", "pilot", "T", 42, "fold_a", "fit", "val",
                          "fold_b", "fold_a")
        guard = s.TaskGuard(task, bound, fit_bindings, val_bindings)
        return {"task": task, "bound": bound, "guard": guard, "fit": fit_bindings,
                "val": val_bindings, "items": items, "detail": detail, "raw": raw}

    def test_task_manifest_fixed_18(self):
        info = s.load_task_manifest()
        self.assertEqual(len(info["tasks"]), 18)
        self.assertEqual([t.task_id for t in info["tasks"][:6]],
                         ["seed42_T_fold_a", "seed42_T_fold_b", "seed42_S_fold_a",
                          "seed42_S_fold_b", "seed42_U_fold_a", "seed42_U_fold_b"])
        self.assertEqual(sum(t.batch == "pilot" for t in info["tasks"]), 6)

    def test_task_scope_and_order_rejections(self):
        c = self._case(); guard = c["guard"]; bound = c["bound"]; val = c["val"]
        order = guard.orders["val"]
        # Legal complete batch + both order metadata dimensions.
        out = s.check_task_batch("fold_a", "val", bound, order, val, complete=True)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(guard.check_complete("fit")), 2)
        with self.assertRaises(s130.InputBindingError) as ctx:
            s.check_task_batch("fold_a", "val", bound,
                               s130.ForwardOrder("fold_b", "val", (0, 1), ("Syn|w0", "Syn|w1")),
                               val, complete=True)
        self.assertEqual(ctx.exception.detector, "task_schedule")
        # Other-fold training binding cannot stand in for this fold's val batch.
        with self.assertRaises(s130.InputBindingError) as ctx:
            s.check_task_batch("fold_a", "val", bound, order, c["fit"], complete=True)
        self.assertEqual(ctx.exception.detector, "task_scope")
        # Same order/window names but wrong fold metadata on a binding.
        fake = s130.clone_window_binding(val[0]); fake.fold = "fold_b"
        with self.assertRaises(s130.InputBindingError) as ctx:
            s.check_task_batch("fold_a", "val", bound, order, [fake], complete=False)
        self.assertEqual(ctx.exception.detector, "task_scope")
        # Components retained from another fold/reference cannot pass.
        fake2 = s130.clone_window_binding(val[0])
        fake2.expected_components = {"x_dict.flow": "not-the-bound-component"}
        with self.assertRaises(s130.InputBindingError) as ctx:
            s.check_task_batch("fold_a", "val", bound, order, [fake2], complete=False)
        self.assertEqual(ctx.exception.detector, "task_bound_components")
        # Reverse actual order.
        with self.assertRaises(s130.InputBindingError) as ctx:
            s.check_task_batch("fold_a", "val", bound, order, [val[1], val[0]], complete=False)
        self.assertEqual(ctx.exception.detector, "forward_order")

    def test_fractional_supervision_rejected_before_conversion(self):
        c = self._case(); guard = c["guard"]; val = c["val"]
        frac = s130.clone_window_binding(val[0])
        frac.item["sup_idx"] = frac.item["sup_idx"].double() + 0.5
        with self.assertRaises(s130.InputBindingError) as ctx:
            s.check_task_batch("fold_a", "val", c["bound"], guard.orders["val"], [frac], complete=False)
        self.assertEqual(ctx.exception.detector, "dtype_sup_idx")
        # Wrong mask dtype.
        badmask = s130.clone_window_binding(val[0])
        badmask.view["supervised"] = badmask.view["supervised"].float()
        with self.assertRaises(s130.InputBindingError) as ctx:
            s.check_task_batch("fold_a", "val", c["bound"], guard.orders["val"], [badmask], complete=False)
        self.assertEqual(ctx.exception.detector, "mask")

    def test_guard_continuous_position_and_forward_order(self):
        c = self._case(); guard = c["guard"]; val = c["val"]
        guard.reset_pass("val")
        step = guard.prepare_step("val", 0, val[0])
        self.assertEqual(step.window_key, "Syn|w0")
        self.assertEqual(tuple(step.history.shape), (3, 60))
        self.assertEqual(step.history_index.dtype, torch.int64)
        # Same position again violates continuity.
        with self.assertRaises(s130.InputBindingError) as ctx:
            guard.prepare_step("val", 0, val[0])
        self.assertEqual(ctx.exception.detector, "task_continuity")
        # Binding order_index 1 cannot be executed at position 0.
        guard.reset_pass("val")
        with self.assertRaises(s130.InputBindingError) as ctx:
            guard.prepare_step("val", 0, val[1])
        self.assertEqual(ctx.exception.detector, "forward_order")

    def test_synthetic_trainer_smoke_updates_gru_proj_and_graph(self):
        c = self._case(); guard = c["guard"]; task = c["task"]
        model = s130.build_sequence_model("T", 42)
        opt = s.CountingAdam(model.parameters(), lr=0.005, weight_decay=0.0001)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            trainer = s.Sequence131Trainer(task, guard, model, opt, torch_threads=4,
                                           best_weights_path=tmp / "weights.pt")
            try:
                guard.check_complete("fit"); guard.check_complete("val")
                fit = trainer.fit(max_epochs=1, patience=6, improvement=1e-5,
                                  epoch_log_path=tmp / "epochs.jsonl",
                                  step_log_path=tmp / "steps.jsonl")
                self.assertEqual(fit["epochs_run"], 1)
                self.assertEqual(fit["optimizer_steps"], 2)
                self.assertEqual(opt.step_calls, 2)
                self.assertIsNotNone(fit["first_effective_update"])
                self.assertTrue(fit["flags"]["gru_update_observed"])
                self.assertTrue(fit["flags"]["proj_update_observed"])
                self.assertTrue(fit["flags"]["graph_grad_observed"])
                self.assertTrue(fit["flags"]["graph_update_observed"])
                self.assertGreater(len(trainer.graph_call_counts()), 0)
                self.assertTrue((tmp / "weights.pt").is_file())
                self.assertTrue((tmp / "epochs.jsonl").is_file())
                self.assertTrue((tmp / "steps.jsonl").is_file())
                self.check_epoch_file(tmp / "epochs.jsonl", 1)
                # Prediction builder + M3-shape validation on a tiny synthetic OOF table.
                rows = []
                oof = 0
                for k, (view, item) in enumerate(c["items"]):
                    sup = np.flatnonzero(c["val"][k].view["supervised"].numpy().astype(bool))
                    for j, node in enumerate(sup):
                        rows.append({
                            "session": "Syn", "record": 100 * k + j, "fold": "fold_a",
                            "y": int(item["y"][j]), "activity": "BENIGN",
                            "capture_batch": "cb01", "avail_window": "2017-01-01 00:00:00",
                            "window_key": view["window_key"], "target_order": k,
                            "node_index": int(node), "oof_order": oof,
                        })
                        oof += 1
                man = pd.DataFrame(rows)
                df, pchecks = trainer.predict(man)
                self.assertEqual(len(df), 8)
                self.assertTrue(pchecks["argmax_correct"])
                summary = t131.validate_predictions(df, man, task, expected_rows=8)
                self.assertEqual(summary["rows"], 8)
                self.assertTrue(summary["m3_alignment"])
            finally:
                trainer.detach()

    def check_epoch_file(self, path, n):
        lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        self.assertEqual(len(lines), n)
        self.assertIn("val", lines[0])
        self.assertIn("selector_value", lines[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
