#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M3 C4/C5 feature views, causal host behavior, bucket mapping and metadata tests."""
from __future__ import annotations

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
from scripts.p2 import m3_features as mf  # noqa: E402
from scripts.p2 import models as p2models  # noqa: E402


def _obs_frame(rows, session="S1"):
    """rows: list of (minute, src, dst, svc, keep)."""
    base = pd.Timestamp("2017-07-04 09:00:00")
    data = []
    for i, (minute, src, dst, svc, keep) in enumerate(rows):
        w = base + pd.Timedelta(minutes=int(minute))
        data.append({"row_id": i, "session": session, "record": 1000 + i,
                     "flow_start_window": w, "avail_window": w,
                     "src_code": src, "dst_code": dst, "svc_code": svc,
                     "strict_keep": bool(keep), "raw_label": "BENIGN", "scored": False})
    return pd.DataFrame(data)


def _grid(windows, session="S1", epoch="fold_a"):
    base = pd.Timestamp("2017-07-04 09:00:00")
    return pd.DataFrame({"session": [session] * len(windows),
                         "window_start": [base + pd.Timedelta(minutes=int(m)) for m in windows],
                         "epoch": [epoch] * len(windows)})


def _tiny_graph(seed=0, fold="fold_a", batch="cb01", session="Tue", n=10, n_sup=6, target_order=0):
    rng = np.random.default_rng(seed)
    H, S = 3, 3
    f76 = rng.normal(size=(n, 76)).astype(np.float32)
    temporal = rng.normal(size=(n, 23)).astype(np.float32)
    hb_raw = rng.integers(0, 5, size=(n, 8)).astype(np.float32)
    hb_std = ((hb_raw - hb_raw.mean(0)) / (hb_raw.std(0) + 1e-6)).astype(np.float32)
    service_keys = ["21|6", "80|6", "50000|6"]
    service_x_raw = np.array([[np.log1p(21), 6, np.log1p(3)], [np.log1p(80), 6, np.log1p(2)],
                              [np.log1p(50000), 6, np.log1p(1)]], dtype=np.float32)
    sx = (service_x_raw - service_x_raw.mean(0)) / (service_x_raw.std(0) + 1e-6)
    svc = rng.integers(0, S, size=n).astype(np.int64)
    src = rng.integers(0, H, size=n).astype(np.int64)
    dst = rng.integers(0, H, size=n).astype(np.int64)
    f = np.arange(n, dtype=np.int64)
    ed = {
        ("flow", "to", "host"): np.stack([np.concatenate([f, f]), np.concatenate([src, dst])], 0),
        ("host", "rev_to", "flow"): np.stack([np.concatenate([src, dst]), np.concatenate([f, f])], 0),
        ("flow", "to", "service"): np.stack([f, svc], 0),
        ("service", "rev_to", "flow"): np.stack([svc, f], 0),
    }
    y = np.full(n, -1, dtype=np.int8); y[:n_sup] = np.arange(n_sup, dtype=np.int8) % 5
    activity = np.full(n, -1, dtype=np.int16); activity[:n_sup] = np.arange(n_sup, dtype=np.int16) % 3
    batch_code = np.full(n, mc.ALL_BATCHES.index(batch), dtype=np.int16)
    rec = np.arange(1000 + seed * 100, 1000 + seed * 100 + n, dtype=np.int64)
    return {
        "window_key": f"{session}|2017-07-04 09:{target_order:02d}:00", "session": session,
        "window_start": str(pd.Timestamp("2017-07-04 09:00:00") + pd.Timedelta(minutes=target_order)),
        "epoch": fold, "scope": "fit", "target_order": target_order, "old_start_scored": True,
        "n_flows": n, "n_hosts": H, "n_services": S,
        "flow_keys": [(session, int(r)) for r in rec], "y": y, "supervised": y >= 0,
        "flow76_std": f76, "temporal_std": temporal,
        "host_keys": [f"h{i}" for i in range(H)], "service_keys": service_keys,
        "host_x": rng.normal(size=(H, 2)).astype(np.float32),
        "service_x": sx.astype(np.float32), "service_x_raw": service_x_raw,
        "src_idx": src, "dst_idx": dst, "svc_idx": svc, "edge_index": ed,
        "graph_fingerprint": f"fp_{seed}", "obs_index": rec, "activity_code": activity,
        "batch_code": batch_code, "hb_raw": hb_raw, "hb_std": hb_std,
    }


class TestBucketMapping(unittest.TestCase):
    def test_boundaries(self):
        p = np.array([0, 1, 2, 1023, 1024, 49151, 49152, 65535])
        self.assertEqual(mf.bucket_id_for_ports(p).tolist(), [0, 1, 1, 1, 2, 2, 3, 3])
        with self.assertRaises(ValueError):
            mf.bucket_id_for_ports([-1])
        with self.assertRaises(ValueError):
            mf.bucket_id_for_ports([65536])

    def test_rebuild_bucket_graphs(self):
        g = _tiny_graph(seed=1)
        before = g["edge_index"][("flow", "to", "host")].copy()
        out = mf.rebuild_service_bucket_graphs([g], fit_graphs=[g])
        gb = out["graphs"][0]
        # 21|6 and 80|6 both map to bucket 1; 50000|6 -> bucket 3
        self.assertEqual(gb["service_keys"], ["1|6", "3|6"])
        self.assertEqual(gb["n_services"], 2)
        self.assertTrue(np.array_equal(gb["edge_index"][("flow", "to", "host")], before))
        self.assertEqual(gb["edge_index"][("flow", "to", "service")].shape, (2, g["n_flows"]))
        self.assertEqual(gb["edge_index"][("service", "rev_to", "flow")].shape, (2, g["n_flows"]))
        # each flow maps to a bucket node in bounds
        self.assertTrue((gb["svc_idx"] >= 0).all() and (gb["svc_idx"] < 2).all())
        # raw attrs: [log1p(bucket), proto, log1p(degree)]
        deg = np.bincount(gb["svc_idx"], minlength=2)
        exp = np.column_stack([[np.log1p(1), np.log1p(3)], [6.0, 6.0], np.log1p(deg)])
        self.assertTrue(np.allclose(gb["service_x_raw"], exp, atol=1e-6))
        # service_x standardized with fit mean/scale
        sx = (gb["service_x_raw"] - np.array(out["fit"]["mean"])) / np.array(out["fit"]["scale"])
        self.assertTrue(np.allclose(gb["service_x"], sx, atol=1e-5))
        self.assertEqual(out["fit"]["n"], 2)
        self.assertEqual(out["summary"]["orig_service_nodes_total"], 3)
        self.assertEqual(out["summary"]["bucket_service_nodes_total"], 2)

    def test_apply_service_view(self):
        g = _tiny_graph(seed=2)
        base = mf.apply_service_view([g], "baseline")[0]
        hp = mf.apply_service_view([g], "hide_port")[0]
        za = mf.apply_service_view([g], "zero_attrs")[0]
        self.assertTrue(np.array_equal(base["service_x"], g["service_x"]))
        self.assertTrue(np.allclose(hp["service_x"][:, 0], 0.0))
        self.assertTrue(np.array_equal(hp["service_x"][:, 1:], g["service_x"][:, 1:]))
        self.assertTrue(np.allclose(za["service_x"], 0.0))
        self.assertTrue(np.array_equal(hp["edge_index"][("flow", "to", "service")], g["edge_index"][("flow", "to", "service")]))
        # baseline graph unchanged
        self.assertTrue(np.array_equal(g["service_x"], base["service_x"]))


class TestFlowViews(unittest.TestCase):
    def test_input_dims_and_slices(self):
        g = _tiny_graph(seed=3)
        n = g["n_flows"]
        self.assertEqual(mf.flow_x_for_input(g, "full99").shape, (n, 99))
        self.assertEqual(mf.flow_x_for_input(g, "full76").shape, (n, 76))
        x84 = mf.flow_x_for_input(g, "no_service_history84")
        x78 = mf.flow_x_for_input(g, "host_only78")
        x86 = mf.flow_x_for_input(g, "host_addback86")
        self.assertEqual(x84.shape, (n, 84)); self.assertEqual(x78.shape, (n, 78)); self.assertEqual(x86.shape, (n, 86))
        # no-service-history keeps sd(6)+sh(2), drops ss+ds (15)
        self.assertTrue(np.allclose(x84[:, 76:], g["temporal_std"][:, mf.SD_SH_IDX]))
        self.assertTrue(np.allclose(x78[:, 76:], g["temporal_std"][:, mf.SH_IDX]))
        self.assertTrue(np.allclose(x86[:, 76:78], g["temporal_std"][:, mf.SH_IDX]))
        self.assertTrue(np.allclose(x86[:, 78:], g["hb_std"]))
        # service history indices are exactly ss+ds and are excluded from both C5 history views
        self.assertEqual(sorted(mf.SERVICE_HISTORY_IDX + mf.SD_SH_IDX), list(range(23)))
        self.assertEqual(sorted(mf.SD_SH_IDX), sorted(mf.SH_IDX + [mf.TCOLS.index(c) for c in mf.SD_COLS]))
        self.assertEqual(len(set(mf.SERVICE_HISTORY_IDX)), 15)
        g2 = dict(g); g2.pop("hb_std")
        with self.assertRaises(KeyError):
            mf.flow_x_for_input(g2, "host_addback86")

    def test_graph_to_model_view_all_views_and_forward(self):
        g = _tiny_graph(seed=4)
        for input_name in ("full99", "full76", "no_service_history84", "host_only78", "host_addback86"):
            v = mf.graph_to_model_view(g, input_name, "baseline", need_graph=True)
            d = mc.INPUT_DIM[input_name]
            self.assertEqual(v["x_dict"]["flow"].shape, (g["n_flows"], d))
            self.assertTrue(torch.isfinite(v["x_dict"]["flow"]).all())
            model = p2models.build_model(str(ROOT / mc.ARCH_CONFIG),
                                         metadata={"architecture": "G0", "dataset": "public_5class", "flow_dim": d,
                                                   "node_dims": {"flow": d, "host": 2, "service": 3}})
            model.eval()
            with torch.no_grad():
                logits = model(v["x_dict"], v["edge_index_dict"])
            self.assertEqual(tuple(logits.shape), (g["n_flows"], 5))
        # view for MLP/XGB needs no graph
        v = mf.graph_to_model_view(g, "full99", "baseline", need_graph=False)
        self.assertNotIn("x_dict", v)
        self.assertEqual(v["flow_x"].shape, (g["n_flows"], 99))


class TestHostBehavior(unittest.TestCase):
    def test_read_before_update_and_cutoffs(self):
        # full grid minutes 0..20, flows at 0,5,20 from source 1
        rows = [(0, 1, 10, 100, True), (0, 1, 11, 101, True), (5, 1, 12, 102, True), (20, 1, 13, 103, True)]
        obs = _obs_frame(rows)
        grid = _grid(range(0, 21))
        hb, meta = mf.compute_host_behavior_features(obs, grid, timeout_min=5)
        # t0: no prior -> 0
        self.assertTrue((hb[0] == 0).all() and (hb[1] == 0).all())
        # t5: prior t0 only: flow_count 2, active windows 1, dst fanout 2, svc fanout 2 (15 and 60)
        exp5 = [2, 2, 1, 1, 2, 2, 2, 2]
        self.assertEqual(hb[2].tolist(), exp5)
        # same window t0 flows share snapshot (row 1 also 0)
        # t20: prior t0 age 20 (>15, <=60), t5 age 15 (<=15)
        # c15=1 (t5), c60=3; w15=1, w60=2; d15=1 (dst12), d60=3; s15=1, s60=3
        self.assertEqual(hb[3].tolist(), [1, 3, 1, 2, 1, 3, 1, 3])
        # meta
        self.assertTrue(meta["read_before_update"]); self.assertFalse(meta["labels_used"])
        self.assertEqual(meta["n_resets"], 1)
        # future rows do not change earlier outputs; labels do not matter
        rows2 = rows + [(20, 1, 14, 104, True)]
        obs2 = _obs_frame(rows2)
        hb2, _ = mf.compute_host_behavior_features(obs2, grid, timeout_min=5)
        self.assertTrue(np.array_equal(hb[:len(obs)], hb2[:len(obs)]))
        obs3 = _obs_frame(rows); obs3["raw_label"] = "DoS Hulk"
        hb3, _ = mf.compute_host_behavior_features(obs3, grid, timeout_min=5)
        self.assertTrue(np.array_equal(hb, hb3))

    def test_timeout_reset(self):
        # grid gap 5 -> no reset; gap 6 -> reset (after prior window)
        rows = [(0, 1, 10, 100, True), (5, 1, 11, 101, True), (11, 1, 12, 102, True)]
        obs = _obs_frame(rows)
        # grid includes minutes 0..5 then jumps to 11 (gap 6 from last_t=5) -> reset before t11
        grid = _grid(list(range(0, 6)) + [11])
        hb, meta = mf.compute_host_behavior_features(obs, grid, timeout_min=5)
        self.assertEqual(hb[0].tolist(), [0] * 8)
        # t5: prior t0 (age 5) visible
        self.assertEqual(hb[1].tolist(), [1, 1, 1, 1, 1, 1, 1, 1])
        # t11: gap 6 -> reset => 0
        self.assertEqual(hb[2].tolist(), [0] * 8)
        self.assertEqual(meta["n_resets"], 2)
        # gap exactly 5 does NOT reset
        grid2 = _grid([0, 5])
        obs2 = _obs_frame([(0, 1, 10, 100, True), (5, 1, 11, 101, True)])
        hb2, meta2 = mf.compute_host_behavior_features(obs2, grid2, timeout_min=5)
        self.assertEqual(hb2[1].tolist(), [1, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(meta2["n_resets"], 1)

    def test_epoch_and_session_reset_and_nonkept(self):
        # epoch changes reset state
        obs = _obs_frame([(0, 1, 10, 100, True), (1, 1, 11, 101, True)])
        base = pd.Timestamp("2017-07-04 09:00:00")
        grid = pd.DataFrame({"session": ["S1", "S1"],
                             "window_start": [base, base + pd.Timedelta(minutes=1)],
                             "epoch": ["fold_a", "fold_b"]})
        hb, meta = mf.compute_host_behavior_features(obs, grid)
        self.assertEqual(hb[1].tolist(), [0] * 8)  # reset at epoch change
        self.assertEqual(meta["n_resets"], 2)
        # non-strict-kept rows do not update state and receive zeros
        obs2 = _obs_frame([(0, 1, 10, 100, True), (0, 2, 10, 100, False), (1, 1, 11, 101, True)])
        grid2 = _grid([0, 1])
        hb2, _ = mf.compute_host_behavior_features(obs2, grid2)
        # state only sees src1 at t0; src2 non-kept ignored; t1 features for src1 = 1,1,1,1,1,1,1,1
        self.assertTrue((hb2[1] == 0).all())
        self.assertEqual(hb2[2].tolist(), [1, 1, 1, 1, 1, 1, 1, 1])

    def test_fit_train_only_and_transform(self):
        raw = np.array([[0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 2, 1, 2, 1, 2, 1, 2],
                        [3, 4, 3, 4, 3, 4, 3, 4],
                        [100, 100, 100, 100, 100, 100, 100, 100]], dtype=np.float32)
        fit_mask = np.array([True, True, False, False])
        fit = mf.fit_host_behavior(raw, fit_mask)
        logfit = np.log1p(raw[:2].astype(np.float64))
        self.assertTrue(np.allclose(fit["mean"], logfit.mean(0)))
        self.assertTrue(np.allclose(fit["scale"], logfit.std(0)))
        self.assertEqual(fit["n"], 2)
        out = mf.transform_host_behavior(raw, fit)
        self.assertTrue(np.isfinite(out).all())
        self.assertLessEqual(float(np.abs(out).max()), 20.0)
        # changing non-fit rows does not change fit
        raw2 = raw.copy(); raw2[2:] = 9999
        fit2 = mf.fit_host_behavior(raw2, fit_mask)
        self.assertTrue(np.array_equal(fit["mean"], fit2["mean"]) and np.array_equal(fit["scale"], fit2["scale"]))


class TestMetadata(unittest.TestCase):
    def test_activity_and_batch_assignment(self):
        base = pd.Timestamp("2017-07-04 09:19:00")
        # batch cb01 Tue; fold_a. Build three supervised rows + one context with missing raw label.
        obs = pd.DataFrame({
            "row_id": [0, 1, 2, 3], "session": ["Tue"] * 4, "record": [10, 11, 12, 13],
            "flow_start_window": [base, base, base, base],
            "avail_window": [base, base, base, base],
            "raw_label": ["BENIGN", "PortScan", "DoS Hulk", ""],
            "scored": [True, True, True, False],
            "strict_keep": [True, True, True, True],
        })
        ft = pd.DataFrame({"session": ["Tue", "Tue"], "window_start": [base, base + pd.Timedelta(minutes=1)],
                           "fold": ["fold_a", "fold_a"], "batch": ["cb01", "cb02"]})
        ab = mf.assign_activity_and_batch(obs, ft)
        self.assertEqual(ab["fallback_activity_rows"], 0)
        self.assertEqual(ab["batch_vocab"], mc.ALL_BATCHES)
        self.assertEqual(ab["batch_code"].tolist(), [0, 0, 0, 0])
        self.assertEqual([ab["activity_vocab"][c] for c in ab["activity_code"][:3]], ["BENIGN", "PortScan", "DoS Hulk"])
        self.assertEqual(int(ab["activity_code"][3]), -1)
        # scored row with unknown raw label gets UNKNOWN|<batch> fallback
        obs2 = obs.copy(); obs2.loc[2, "raw_label"] = ""
        ab2 = mf.assign_activity_and_batch(obs2, ft)
        self.assertEqual(ab2["fallback_activity_rows"], 1)
        self.assertEqual(ab2["activity_vocab"][int(ab2["activity_code"][2])], "UNKNOWN|cb01")
        # supervised row outside any batch must raise
        obs3 = obs.copy(); obs3.loc[0, "flow_start_window"] = base + pd.Timedelta(minutes=5)
        with self.assertRaises(RuntimeError):
            mf.assign_activity_and_batch(obs3, ft)

    def test_attach_graph_metadata(self):
        g = _tiny_graph(seed=5)
        obs = pd.DataFrame({
            "session": [s for s, r in g["flow_keys"]], "record": [r for s, r in g["flow_keys"]],
            "strict_keep": [True] * g["n_flows"],
            "raw_label": ["BENIGN"] * g["n_flows"],
            "scored": [False] * g["n_flows"],
        })
        # minimal required columns for key index only
        ki = mf.build_obs_key_index(obs)
        # override activity/batch for test
        g2 = mf.attach_graph_metadata([g], obs, ki, np.arange(g["n_flows"]) % 5, np.zeros(g["n_flows"], dtype=np.int16),
                                      hb_raw=g["hb_raw"], hb_std=g["hb_std"])
        self.assertEqual(g2[0]["activity_code"].tolist(), list(np.arange(g["n_flows"]) % 5))
        self.assertEqual(g2[0]["hb_std"].shape, (g["n_flows"], 8))
        self.assertTrue(np.array_equal(g2[0]["flow_keys"], g["flow_keys"]))
        # missing key raises
        obs_bad = obs.iloc[:-1]
        with self.assertRaises(KeyError):
            mf.attach_graph_metadata([g], obs_bad, mf.build_obs_key_index(obs_bad), np.arange(g["n_flows"]) % 5,
                                     np.zeros(g["n_flows"], dtype=np.int16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
