# -*- coding: utf-8 -*-
"""G1_no_graph tests (task 119): identity, forward hooks, manual pure-flow logits,
legal-graph invariance, backward/update isolation, identity binding, prediction
schema and protocol invariants.

Run from repository root:
    .venv/bin/python -B tests/p2/test_m4b_nograph.py -v
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "p2", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import synthetic_graph as sg  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402


class TestModelIdentity(unittest.TestCase):
    def test_identity_counts_and_partition(self):
        m = na.build_model(seed=42)
        info = na.verify_model_identity(m)
        self.assertEqual(type(m).__name__, "G1Model")
        self.assertEqual(m.architecture, "G1_no_graph")
        self.assertIs(m.graph_branch, False)
        self.assertEqual(info["n_params_registered"], 91109)
        self.assertEqual(info["n_params_participating"], 3429)
        self.assertEqual(info["n_params_unused_graph_branch"], 87680)
        self.assertEqual(info["n_state_tensors"], 47)
        self.assertEqual(info["param_partition"], {"flow_encoder": 3200, "norm": 64, "classifier": 165,
                                                   "graph_branch": 87680, "registered_total": 91109})
        named = dict(m.named_parameters())
        self.assertEqual(sum(int(named[k].numel()) for k in na.FLOW_PARAM_NAMES), 3429)
        self.assertEqual(sum(int(named[k].numel()) for k in na.graph_param_names()), 87680)

    def test_g1_and_graph_enabled_models_rejected(self):
        g1 = na.build_model(seed=42)
        # build G1 directly and prove the no-graph identity check refuses it
        from scripts.p2 import models as p2models
        torch.manual_seed(42)
        g1_real = p2models.build_model(str(na.ARCH_CONFIG), metadata={
            "architecture": "G1", "dataset": "public_5class", "flow_dim": 99,
            "node_dims": {"flow": 99, "host": 2, "service": 3}})
        self.assertEqual(g1_real.architecture, "G1")
        self.assertIs(g1_real.graph_branch, True)
        with self.assertRaises(na.IdentityMismatch):
            na.verify_model_identity(g1_real)
        # G1 and no-graph have identical state keys, so keys alone are not identity
        self.assertEqual(list(g1_real.state_dict().keys()), list(g1.state_dict().keys()))
        # factory refuses candidate id/architecture G1
        with self.assertRaises(na.IdentityMismatch):
            na.make_model_for_candidate({"id": "G1", "architecture": "G1", "model": "gat"}, 99, 42)

    def test_same_seed_initial_tensors_match_g1(self):
        out = na.assert_initial_identity_equivalence(42)
        self.assertTrue(all(out["flow_path_keys_equal"].values()))
        self.assertTrue(out["all_47_state_tensors_equal"])
        self.assertTrue(out["state_keys_identical"])
        # different seed should differ
        a = na.build_model(seed=1); b = na.build_model(seed=2)
        self.assertFalse(torch.equal(a.flow_encoder.weight, b.flow_encoder.weight))

    def test_task_key_binds_fields(self):
        base = na.task_key("fold_a", 42, "p" * 64, "r")
        vals = {base, na.task_key("fold_b", 42, "p" * 64, "r"), na.task_key("fold_a", 2027, "p" * 64, "r"),
                na.task_key("fold_a", 42, "q" * 64, "r"), na.task_key("fold_a", 42, "p" * 64, "r2")}
        self.assertEqual(len(vals), 5)


class TestForwardAndBackward(unittest.TestCase):
    def test_forward_hooks_manual_logits_and_legal_graph_invariance(self):
        g = sg.multi_neighbor_graph(flow_dim=99, seed=3)
        view = {"x_dict": g.x_dict, "edge_index_dict": g.edges("legacy")}
        model = na.build_model(seed=42)
        res = na.forward_checks(model, view, flow_idx=0)
        self.assertTrue(res["passed"], json.dumps({k: v for k, v in res.items() if k != "changed_graph_info"}, default=str)[:1500])
        c = res["hook_counts"]
        for k in ("GATConv", "graph_encoder_conv", "graph_proj"):
            self.assertEqual(c[k], {"train": 0, "val": 0}, k)
        self.assertGreaterEqual(c["flow_encoder"]["val"], 1)
        self.assertEqual(res["max_abs_diff_vs_manual_pure_flow_logits"], 0.0)
        self.assertEqual(res["debug_graph_proj_max_abs"], 0.0)
        self.assertEqual(res["debug_h_graph_max_abs"], 0.0)
        self.assertTrue(res["changed_legal_graph_valid"])
        self.assertEqual(res["changed_legal_graph_output_max_abs_diff"], 0.0)
        self.assertTrue(res["changed_legal_graph_output_bitwise_equal"])
        # nodes are kept, edges stay non-empty and legal
        info = res["changed_graph_info"]
        self.assertEqual(info["nodes_kept"]["flow"], g.n_flows)
        self.assertEqual(info["nodes_kept"]["host"], g.n_hosts)
        self.assertGreater(info["edges_after"]["('flow', 'to', 'service')"], 0)
        self.assertEqual(info["edges_after"]["('flow', 'to', 'host')"], info["edges_before"]["('flow', 'to', 'host')"] - 2)

    def test_train_mode_forward_hooks_zero_graph(self):
        g = sg.micro_graph(flow_dim=99, seed=0)
        model = na.build_model(seed=42)
        model.train()
        counter = na.ForwardCallCounter(model)
        with torch.no_grad():
            _ = model(g.x_dict, g.edges("legacy"))
        c = na.graph_call_counts(counter)
        counter.detach()
        self.assertEqual(c["GATConv"], {"train": 0, "val": 0})
        self.assertEqual(c["graph_encoder_conv"], {"train": 0, "val": 0})
        self.assertEqual(c["graph_proj"], {"train": 0, "val": 0})
        self.assertEqual(c["flow_encoder"], {"train": 1, "val": 0})
        self.assertEqual(c["model_forward"], {"train": 1, "val": 0})

    def test_illegal_partial_host_edge_still_rejected(self):
        # The graph interface remains active/legally validated even with graph_branch=False.
        g = sg.micro_graph(flow_dim=99, seed=0)
        edges = {k: v.clone() for k, v in g.edges("legacy").items()}
        fwd = ("flow", "to", "host"); rev = ("host", "rev_to", "flow")
        # remove only one forward edge and its reverse -> one flow has 1 host edge (illegal)
        keep = np.ones(edges[fwd].shape[1], dtype=bool); keep[0] = False
        edges[fwd] = edges[fwd][:, keep].contiguous()
        # remove the matching reverse edge from the tail so reverse multiset stays balanced
        rev_idx = int(np.where((g.edges("legacy")[rev][1] == g.edges("legacy")[fwd][0, 0]).numpy())[0][-1])
        kr = np.ones(edges[rev].shape[1], dtype=bool); kr[rev_idx] = False
        edges[rev] = edges[rev][:, kr].contiguous()
        model = na.build_model(seed=42)
        with self.assertRaises(ValueError):
            model(g.x_dict, edges)

    def test_synthetic_backward_and_update_isolation(self):
        res = na.synthetic_backward_check(seed=42)
        self.assertTrue(res["passed"])
        g = res["gradient"]
        self.assertEqual(g["n_params_registered"], 91109)
        self.assertEqual(g["n_params_with_nonzero_grad"], 3429)
        self.assertTrue(g["flow_grads_all_present_nonzero_finite"])
        self.assertTrue(g["graph_grads_all_none_or_zero"])
        self.assertEqual(len(g["graph_branch_grads"]), 41)  # 47 state tensors - 6 flow-path tensors
        u = res["update"]
        self.assertTrue(u["graph_params_bitwise_unchanged"])
        self.assertTrue(u["graph_params_unchanged_after_adam_incl_weight_decay"])
        self.assertTrue(u["flow_params_any_changed"])
        self.assertEqual(u["lr"], 0.005)
        self.assertEqual(u["weight_decay"], 0.0001)
        self.assertTrue(all(v == 0.0 for v in u["graph_max_abs_delta"].values()))

    def test_actual_first_batch_backward_isolation(self):
        cfg = yaml.safe_load(Path(nc.DEFAULT_CONFIG).read_text(encoding="utf-8"))
        data, _ = nc.load_manifest_and_data(cfg)
        vf, _vv = na.make_views(data, "fold_a")
        from scripts.p2 import m3_models as mmodel
        item = mmodel._prepare_items(vf, "gat")[0]
        model = na.build_model(seed=42)
        res = na.backward_probe(model, item, step=True)
        self.assertTrue(res["passed"])
        self.assertEqual(res["gradient"]["n_params_with_nonzero_grad"], 3429)
        self.assertTrue(res["update"]["graph_params_bitwise_unchanged"])
        self.assertTrue(res["update"]["flow_params_any_changed"])


class TestIdentityBindingAndReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = yaml.safe_load(Path(nc.DEFAULT_CONFIG).read_text(encoding="utf-8"))
        data, _ = nc.load_manifest_and_data(cfg)
        cls.vf, cls.vv = na.make_views(data, "fold_a")
        cls.digest = na.input_digest(cls.vf, cls.vv)

    def _identity(self, ckpt_sha: str, **over):
        ident = {"architecture": "G1_no_graph", "architecture_class": "G1Model", "graph_branch": False,
                 "fold": "fold_a", "seed": 42, "protocol_sha256": "a" * 64, "input_digest": self.digest,
                 "weight_sha256": ckpt_sha, "run_id": "testrun", "task_key": na.task_key("fold_a", 42, "a" * 64, "testrun"),
                 "dataset": "public_5class", "class_names": na.CLASSES, "n_state_tensors": 47,
                 "graph_params_untrained": True, "graph_init_sha256": na.graph_init_signature(42)}
        ident.update(over)
        return ident

    def test_checkpoint_replay_roundtrip_and_refusals(self):
        with tempfile.TemporaryDirectory(prefix="nograph_id_") as td:
            td = Path(td)
            model = na.build_model(seed=42)
            ckpt = td / "fold_a_seed_42.pt"
            torch.save(model.state_dict(), ckpt)
            sha = na.sha256_file(ckpt)
            ident_path = td / "identity.json"
            na.write_identity(ident_path, fold="fold_a", seed=42, protocol_sha256="a" * 64,
                              input_digest=self.digest, weight_sha256=sha, run_id="testrun",
                              task_key_value=na.task_key("fold_a", 42, "a" * 64, "testrun"))
            rep, info = na.load_and_replay(ckpt, ident_path, self.vv, fold="fold_a", seed=42,
                                           protocol_sha256="a" * 64, run_id="testrun",
                                           input_digest_value=self.digest)
            self.assertEqual(info["model"]["architecture"], "G1_no_graph")
            self.assertIs(info["model"]["graph_branch"], False)
            self.assertEqual(len(rep["keys"]), sum(int(v["supervised"].sum()) for v in self.vv))
            # G1 weights/file: architecture identity G1 must be refused
            bad = dict(json.loads(ident_path.read_text()), architecture="G1")
            (td / "g1_identity.json").write_text(json.dumps(bad))
            with self.assertRaises(na.IdentityMismatch):
                na.load_and_replay(ckpt, td / "g1_identity.json", self.vv, fold="fold_a", seed=42,
                                   protocol_sha256="a" * 64, run_id="testrun")
            # graph_branch=True identity refused
            bad2 = dict(json.loads(ident_path.read_text()), graph_branch=True)
            (td / "sw_identity.json").write_text(json.dumps(bad2))
            with self.assertRaises(na.IdentityMismatch):
                na.load_and_replay(ckpt, td / "sw_identity.json", self.vv, fold="fold_a", seed=42,
                                   protocol_sha256="a" * 64, run_id="testrun")
            # tampered weight file -> weight hash mismatch
            model2 = na.build_model(seed=7)
            torch.save(model2.state_dict(), ckpt)
            with self.assertRaises(na.IdentityMismatch):
                na.load_and_replay(ckpt, ident_path, self.vv, fold="fold_a", seed=42,
                                   protocol_sha256="a" * 64, run_id="testrun")
            # missing identity -> refused (state keys alone cannot distinguish G1)
            with self.assertRaises(na.IdentityMismatch):
                na.load_and_replay(ckpt, td / "missing.json", self.vv, fold="fold_a", seed=42,
                                   protocol_sha256="a" * 64, run_id="testrun")
            # forged no-graph identity carrying a G1 trained checkpoint (graph params changed) -> refused
            from scripts.p2 import models as p2models
            torch.manual_seed(42)
            g1m = p2models.build_model(str(na.ARCH_CONFIG), metadata={
                "architecture": "G1", "dataset": "public_5class", "flow_dim": 99,
                "node_dims": {"flow": 99, "host": 2, "service": 3}})
            with torch.no_grad():
                for n, prm in g1m.named_parameters():
                    if n in na.graph_param_names():
                        prm.add_(0.01)  # simulate trained G1 graph weights
            ckpt_g1 = td / "g1.pt"
            torch.save(g1m.state_dict(), ckpt_g1)
            g1sha = na.sha256_file(ckpt_g1)
            forged = self._identity(g1sha)
            forged_path = td / "forged.json"
            forged_path.write_text(json.dumps(forged))
            with self.assertRaises(na.IdentityMismatch):
                na.load_and_replay(ckpt_g1, forged_path, self.vv, fold="fold_a", seed=42,
                                   protocol_sha256="a" * 64, run_id="testrun",
                                   input_digest_value=self.digest)

    def test_wrong_fold_seed_protocol_input_refused(self):
        with tempfile.TemporaryDirectory(prefix="nograph_id2_") as td:
            td = Path(td)
            model = na.build_model(seed=42)
            ckpt = td / "c.pt"
            torch.save(model.state_dict(), ckpt)
            sha = na.sha256_file(ckpt)
            for over in ({"fold": "fold_b"}, {"seed": 2027}, {"protocol_sha256": "b" * 64},
                         {"input_digest": "c" * 64}, {"weight_sha256": "d" * 64}):
                ident = self._identity(sha, **over)
                if "protocol_sha256" in over:
                    ident["task_key"] = na.task_key("fold_a", 42, over["protocol_sha256"], "testrun")
                p = td / "bad.json"; p.write_text(json.dumps(ident))
                with self.assertRaises(na.IdentityMismatch):
                    na.load_and_replay(ckpt, p, self.vv, fold="fold_a", seed=42,
                                       protocol_sha256="a" * 64, run_id="testrun",
                                       input_digest_value=self.digest)


class TestPredictionSchema(unittest.TestCase):
    def _fake(self):
        man = pd.DataFrame({
            "oof_order": [0, 1, 2], "session": ["S", "S", "S"], "record": [1, 2, 3], "fold": ["fold_a"] * 3,
            "y": [0, 1, 2], "activity": ["BENIGN", "Scan", "DoS/DDoS"],
            "capture_batch": ["cb01", "cb01", "cb02"],
            "avail_window": ["2017-07-04 09:19:00"] * 3,
            "window_key": ["S|2017-07-04 09:19:00"] * 3,
            "target_order": [0, 0, 0], "node_index": [1, 2, 3],
        })
        probs = np.array([[0.8, 0.1, 0.1, 0.0, 0.0], [0.1, 0.7, 0.1, 0.1, 0.0], [0.0, 0.0, 0.9, 0.1, 0.0]], dtype=np.float32)
        pred = pd.DataFrame({"candidate": ["G1_no_graph"] * 3, "seed": [42] * 3, "fold": ["fold_a"] * 3,
                             "session": ["S"] * 3, "record": [1, 2, 3], "window_key": ["S|2017-07-04 09:19:00"] * 3,
                             "y": [0, 1, 2], "activity": ["BENIGN", "Scan", "DoS/DDoS"],
                             "capture_batch": ["cb01", "cb01", "cb02"]})
        for i, c in enumerate(na.PROB_COLS):
            pred[c] = probs[:, i]
        pred["pred"] = probs.argmax(1).astype(int)
        return man, pred

    def test_finalize_adds_fields_and_verifies_keys(self):
        man, pred = self._fake()
        with tempfile.TemporaryDirectory(prefix="nograph_pred_") as td:
            p = Path(td) / "pred.parquet"
            pred.to_parquet(p, index=False)
            res = na.finalize_predictions(p, man, "fold_a", 42)
            self.assertTrue(res["passed"])
            out = pd.read_parquet(p)
            self.assertEqual(list(out.columns), na.TASK_REQUIRED_FIELDS)
            self.assertEqual(out["avail_window"].iloc[0], "2017-07-04 09:19:00")
            self.assertEqual(out["candidate"].iloc[0], "G1_no_graph")
            self.assertEqual(int(out["pred"].iloc[2]), 2)
            v = na.verify_prediction_table(p, man, "fold_a", 42)
            self.assertTrue(v["passed"])

    def test_wrong_label_window_activity_batch_rejected(self):
        for col, bad_val in (("y", 4), ("window_key", "S|wrong"), ("activity", "FTP-Patator"), ("capture_batch", "cb99")):
            man, pred = self._fake()
            pred.loc[1, col] = bad_val
            with tempfile.TemporaryDirectory(prefix="nograph_pred2_") as td:
                p = Path(td) / "pred.parquet"; pred.to_parquet(p, index=False)
                with self.assertRaises(RuntimeError):
                    na.finalize_predictions(p, man, "fold_a", 42)

    def test_missing_extra_duplicate_rejected(self):
        man, pred = self._fake()
        # extra key
        extra = pred.iloc[[0]].copy(); extra["record"] = 99
        with tempfile.TemporaryDirectory(prefix="nograph_pred3_") as td:
            p = Path(td) / "pred.parquet"; pd.concat([pred, extra], ignore_index=True).to_parquet(p, index=False)
            with self.assertRaises(RuntimeError):
                na.finalize_predictions(p, man, "fold_a", 42)
        # missing key
        with tempfile.TemporaryDirectory(prefix="nograph_pred4_") as td:
            p = Path(td) / "pred.parquet"; pred.iloc[:2].to_parquet(p, index=False)
            with self.assertRaises(RuntimeError):
                na.finalize_predictions(p, man, "fold_a", 42)


class TestProtocolAndRunInvariants(unittest.TestCase):
    def test_protocol_frozen_recipe(self):
        cfg = yaml.safe_load(Path(nc.DEFAULT_CONFIG).read_text(encoding="utf-8"))
        self.assertEqual(cfg["architecture"]["id"], "G1_no_graph")
        self.assertIs(cfg["architecture"]["graph_branch"], False)
        self.assertEqual(cfg["architecture"]["expected_params_registered"], 91109)
        self.assertEqual(cfg["architecture"]["expected_params_participating"], 3429)
        self.assertEqual(cfg["architecture"]["expected_params_graph_branch_unused"], 87680)
        r = cfg["recipe"]
        self.assertEqual(r["optimizer"], "Adam lr=0.005 weight_decay=1e-4")
        self.assertEqual(r["early_stopping"]["improvement"], "strictly > 0.00001")
        self.assertEqual(r["early_stopping"]["patience"], 6)
        self.assertEqual(r["early_stopping"]["max_epochs"], 61)
        self.assertTrue(r["early_stopping"]["earliest_best"])
        self.assertTrue(r["early_stopping"]["independent_per_arm"])
        self.assertTrue(r["early_stopping"]["no_merge_reselection"])
        self.assertEqual(r["torch_threads"], 4)
        self.assertEqual(r["seeds"], [42, 2027, 3407])
        self.assertEqual(r["folds"], ["fold_a", "fold_b"])
        self.assertEqual(cfg["batches"]["total_new_runs"], 6)
        self.assertFalse(cfg["authorization"]["score_gate"])
        self.assertEqual(sum(cfg["expected"]["fold_supports"]["fold_a"].values()), 227699)
        self.assertEqual(sum(cfg["expected"]["fold_supports"]["fold_b"].values()), 476493)
        self.assertEqual(sum(cfg["expected"]["supports"].values()), 704192)
        self.assertEqual(sum(cfg["expected"]["fold_supports"]["fold_a"].values())
                         + sum(cfg["expected"]["fold_supports"]["fold_b"].values()), 704192)
        self.assertEqual(cfg["baseline_replay"]["n_checkpoints"], 6)
        self.assertEqual(cfg["context_only"]["g1_inference_graph_off"]["in_ranking"], False)

    def test_prediction_field_order_constant(self):
        self.assertEqual(na.TASK_REQUIRED_FIELDS, ["session", "record", "fold", "seed", "candidate", "avail_window",
                                                   "window_key", "y", "activity", "capture_batch",
                                                   "p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack", "pred"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
