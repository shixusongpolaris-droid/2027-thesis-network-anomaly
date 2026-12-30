"""Strict refit tests (docs/109 issue 1): temporal / flow76 / host / service + per-fold.

Run from the repo root:
  .venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import LOG1P_INDICES, TCOLS  # noqa: E402
from scripts.p2.strict_isolation import (  # noqa: E402
    _fit_flow76, _fit_node, _window_graphs, apply_time_assumption, assign_epochs,
    fit_temporal_strict, grouped_2fold_table, mark_scored, run_fold_refit,
    stream_strict, transform_flow76, transform_temporal,
)
from tests.p2.test_strict_isolation import (  # noqa: E402
    BASE_TS, FEATS, SYN_CFG, analyze, make_synthetic_dataset,
)


class TestStrictRefit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = make_synthetic_dataset()
        cls.base = analyze(cls.ds, collect_features=True, return_obs=True)

    # ---- temporal -------------------------------------------------------
    def test_temporal_stats_refit_on_strict_train_rows_only(self):
        fit = self.base["fit"]
        obs = self.base["obs"]
        features = self.base["features"]
        scored = self.base["scored"]
        train = scored & obs["strict_keep"].to_numpy() & (obs["split_start"].astype(str).to_numpy() == "train")
        n_train = int(train.sum())
        self.assertEqual(fit["fit_rows"], n_train)
        self.assertEqual(fit["temporal"]["n"], n_train)
        # recompute independently from raw history features of strict train rows
        x = features[train].astype(np.float64).copy()
        x[:, LOG1P_INDICES] = np.log1p(np.maximum(x[:, LOG1P_INDICES], 0.0))
        np.testing.assert_allclose(fit["temporal"]["mean"], x.mean(axis=0), rtol=0, atol=1e-12)
        exp_scale = x.std(axis=0, ddof=0)
        exp_scale[exp_scale < 1e-6] = 1.0
        np.testing.assert_allclose(fit["temporal"]["scale"], exp_scale, rtol=0, atol=1e-12)
        np.testing.assert_allclose(fit["temporal"]["median_log1p"], np.median(x, axis=0), rtol=0, atol=1e-12)
        # fits are not the old fit_stats values (synthetic data -> clearly different)
        self.assertGreater(float(np.max(np.abs(fit["temporal"]["mean"]))), 0.0)

    def test_temporal_scale_zero_to_one_and_clip(self):
        rng = np.random.default_rng(0)
        raw = rng.normal(size=(6, len(TCOLS)))
        raw[:, 0] = 0.0  # constant column -> zero scale -> 1
        mask = np.array([True, True, True, False, False, False])
        fit = fit_temporal_strict(raw, mask)
        self.assertEqual(float(fit["scale"][0]), 1.0)
        self.assertEqual(fit["n"], 3)
        # huge held-out values are clipped at +-20 in standardized space
        raw_big = raw.copy()
        raw_big[:, 1] = raw_big[:, 1] * 1e6 + 1e9
        std = transform_temporal(raw_big, fit["mean"], fit["scale"])
        self.assertLessEqual(float(np.abs(std).max()), 20.0)
        self.assertAlmostEqual(float(np.abs(std).max()), 20.0, places=5)

    # ---- flow76 ---------------------------------------------------------
    def test_flow76_median_missing_fallback_and_train_only(self):
        x = np.array([
            [1.0, np.nan, np.nan],
            [3.0, 2.0, np.nan],
            [5.0, 4.0, np.nan],
            [100.0, 200.0, np.nan],  # val row, must not enter fit
        ], dtype=np.float32)
        train = np.array([True, True, True, False])
        f = _fit_flow76(x, train)
        self.assertEqual(f["n"], 3)
        self.assertEqual(int(f["missing"][0]), 0)
        self.assertEqual(int(f["missing"][1]), 1)
        self.assertEqual(int(f["missing"][2]), 3)
        self.assertEqual(f["missing_total"], 4)
        np.testing.assert_allclose(f["median"], [3.0, 3.0, 0.0])  # all-NaN col -> 0
        self.assertTrue(bool(f["fallback"][2]))
        self.assertFalse(bool(f["fallback"][0]))
        # mean/std on median-imputed train rows, ddof=0
        xi = np.array([[1.0, 3.0, 0.0], [3.0, 2.0, 0.0], [5.0, 4.0, 0.0]])
        np.testing.assert_allclose(f["mean"], xi.mean(axis=0), atol=1e-12)
        exp_scale = xi.std(axis=0, ddof=0)
        exp_scale[exp_scale < 1e-6] = 1.0
        np.testing.assert_allclose(f["scale"], exp_scale, atol=1e-12)
        # transform uses train median only: val row (100, 200, nan) -> imputed with train median
        t = transform_flow76(x, f["median"], f["mean"], f["scale"])
        expected_val = (np.array([100.0, 200.0, 0.0]) - f["mean"]) / f["scale"]
        np.testing.assert_allclose(t[3], expected_val, rtol=1e-6, atol=1e-5)
        # perturbing the held-out row does not change the fit
        x2 = x.copy()
        x2[3] = [9e6, 8e6, 7e6]
        f2 = _fit_flow76(x2, train)
        for k in ("median", "mean", "scale", "fallback", "missing"):
            np.testing.assert_array_equal(f[k], f2[k], err_msg=k)

    def test_flow76_strict_fit_uses_strict_train_rows(self):
        fit = self.base["fit"]
        obs = self.base["obs"]
        train = self.base["scored"] & obs["strict_keep"].to_numpy() & (
            obs["split_start"].astype(str).to_numpy() == "train")
        self.assertEqual(fit["flow76"]["n"], int(train.sum()))
        f = _fit_flow76(self.ds["x76"], train)
        for k in ("median", "mean", "scale", "fallback", "missing"):
            np.testing.assert_array_equal(fit["flow76"][k], f[k], err_msg=k)
        # missing values exist in the strict train rows and are recorded
        self.assertGreater(fit["flow76"]["missing_total"], 0)
        # zero-scale guard in flow transform
        self.assertTrue((fit["flow76"]["scale"] > 0).all())

    # ---- host / service node stats -------------------------------------
    def test_host_service_refit_from_strict_train_window_graphs(self):
        fit = self.base["fit"]
        obs = self.base["obs"]
        grid = self.ds["grid"]
        rows_fit = fit["graph_rows_fit"]
        # only train scored windows enter the node fit
        train_windows = {(s, pd.Timestamp(w)) for s, w in
                         zip(grid.loc[grid["scored"] & (grid["epoch"] == "train"), "session"],
                             grid.loc[grid["scored"] & (grid["epoch"] == "train"), "window_start"])}
        self.assertEqual({(r["session"], pd.Timestamp(r["window_start"])) for r in rows_fit}, train_windows)
        self.assertEqual(len(rows_fit), 10)  # 5 scored train windows per session
        self.assertEqual(fit["host"]["n"], sum(r["n_hosts"] for r in rows_fit))
        self.assertEqual(fit["service"]["n"], sum(r["n_services"] for r in rows_fit))
        # rebuild the exact window graphs and compare raw node matrices / fitted params
        epoch_lookup = {(str(s), pd.Timestamp(w)): str(e) for s, w, e in
                        zip(grid["session"], grid["window_start"], grid["epoch"])}
        recs = _window_graphs(obs, grid, [(r["session"], pd.Timestamp(r["window_start"])) for r in rows_fit],
                              epoch_lookup)
        host_raw = np.concatenate([r["graph"].host_x.astype(np.float64) for r in recs], axis=0)
        svc_raw = np.concatenate([r["graph"].service_x.astype(np.float64) for r in recs], axis=0)
        h = _fit_node(host_raw)
        s = _fit_node(svc_raw)
        np.testing.assert_array_equal(fit["host"]["mean"], h["mean"])
        np.testing.assert_array_equal(fit["host"]["scale"], h["scale"])
        np.testing.assert_array_equal(fit["service"]["mean"], s["mean"])
        np.testing.assert_array_equal(fit["service"]["scale"], s["scale"])
        self.assertEqual(fit["host"]["n"], len(host_raw))
        self.assertEqual(fit["service"]["n"], len(svc_raw))
        # node fit scope: strict-kept context flows visible online at each train window,
        # including context-only duplicates and excluding cross-split/pending flows.
        kept = obs[obs["strict_keep"]]
        for r in rows_fit:
            w = pd.Timestamp(r["window_start"])
            sub = kept[(kept["session"] == r["session"]) & (kept["avail_window"] == w)]
            self.assertEqual(r["n_flows"], len(sub))
            self.assertGreater(len(sub), 0)
        # the train-window graphs contain a context-only duplicate but no cross/pending rows
        train_graph_keys = set()
        for rec in recs:
            train_graph_keys |= set(rec["flow_keys"])
        dup_kept = obs[(~obs["canonical"].astype(bool)) & obs["strict_keep"]]
        self.assertGreater(len(dup_kept), 0)
        self.assertTrue(set(zip(dup_kept["session"], dup_kept["record"])).issubset(train_graph_keys)
                        or any(k in train_graph_keys for k in zip(dup_kept["session"], dup_kept["record"])))
        excl_ids = set(zip(obs.loc[~obs["strict_keep"], "session"], obs.loc[~obs["strict_keep"], "record"]))
        self.assertEqual(len(excl_ids & train_graph_keys), 0)

    # ---- per-fold refit -------------------------------------------------
    def test_grouped_2fold_table_covers_all_windows(self):
        ds = self.ds
        tab = grouped_2fold_table(ds["grid"])
        self.assertEqual(len(tab), len(ds["grid"]))
        self.assertFalse(tab.duplicated(["session", "window_start"]).any())
        self.assertEqual(set(tab["fold"]), {"fold_a", "fold_b"})
        merged = ds["grid"].merge(tab, on=["session", "window_start"], how="left")
        self.assertFalse(merged["fold"].isna().any())
        # first unscored pre-roll window takes the next scored window's fold
        first = merged[merged["session"] == "A"].sort_values("window_start").iloc[0]
        self.assertFalse(bool(first["scored"]))
        self.assertEqual(first["fold"], "fold_a")
        # each fold has scored windows
        for f in ("fold_a", "fold_b"):
            self.assertGreater(int((merged["scored"] & (merged["fold"] == f)).sum()), 0)

    def test_per_fold_refit_isolates_cross_fold_flows_and_refits(self):
        ds = self.ds
        obs = ds["obs"]
        tab = grouped_2fold_table(ds["grid"])
        fg = run_fold_refit(ds["cfg"], obs, ds["x76"], ds["grid"], ds["frozen"], tab,
                            scheme="grouped_2fold", feature_names=FEATS,
                            fold_meta={"description": "test"}, manifest=ds["manifest"])
        self.assertEqual(fg["fold_results"].keys(), {"fold_a", "fold_b"})
        # fold_b's fit partition is fold_a, and vice versa; fit rows are recomputed per fold
        grid = ds["grid"]
        scored = self.base["scored"]
        keep = self.base["obs"]["strict_keep"].to_numpy()
        # fold assignment stream: cross-fold flows (train w5 -> val w6, fold_a -> fold_b) excluded
        epoch_lookup = {(str(s), pd.Timestamp(w)): str(e) for s, w, e in
                        zip(grid["session"], grid["window_start"], grid["epoch"])}
        flags = assign_epochs(apply_time_assumption(obs), grid_with_folds(grid, tab), ds["cfg"])
        keep = flags["strict_keep"].to_numpy()
        cross = flags[flags["exclusion_reason"] == "cross_split_online"]
        self.assertGreaterEqual(len(cross), 2)
        self.assertTrue((cross["split_start"] == "fold_a").any() and (cross["split_avail"] == "fold_b").any())
        fa = fg["fold_results"]["fold_a"]
        fb = fg["fold_results"]["fold_b"]
        # fit rows for held-out fold_a = scored strict rows in fold_b (train partition)
        sp = flags["split_start"].astype(str).to_numpy()
        scored_flags, _ = mark_scored(flags, ds["frozen"])
        sc = scored_flags["scored"].to_numpy()
        self.assertEqual(fa["fit_rows"], int((sc & keep & (sp == "fold_b")).sum()))
        self.assertEqual(fb["fit_rows"], int((sc & keep & (sp == "fold_a")).sum()))
        self.assertNotEqual(fa["fit_rows"], fb["fit_rows"])
        # per-fold stats are refit, not the global fit, and differ between partitions
        fa_mean = np.array(fa["fit_stats"]["temporal"]["mean"])
        fb_mean = np.array(fb["fit_stats"]["temporal"]["mean"])
        self.assertGreater(float(np.max(np.abs(fa_mean - fb_mean))), 1e-6)
        self.assertFalse(np.allclose(fa_mean, self.base["fit"]["temporal"]["mean"]))
        # fold_b's train partition is fold_a, which equals the frozen train scored windows;
        # its strict fit therefore reproduces the global strict train fit exactly.
        np.testing.assert_allclose(fb_mean, self.base["fit"]["temporal"]["mean"], rtol=0, atol=1e-12)
        self.assertEqual(fb["fit_rows"], self.base["fit"]["fit_rows"])
        self.assertEqual(fa["fit_ranges"]["fit_epochs"], ["fold_b"])
        self.assertEqual(fb["fit_ranges"]["fit_epochs"], ["fold_a"])
        # fit windows are exactly the other fold's scored windows; val windows are the held-out fold
        self.assertTrue(all(r["epoch"] == "fold_b" for r in fa["graph_rows_fit"]))
        self.assertTrue(all(r["epoch"] == "fold_a" for r in fa["graph_rows_aux"]))
        self.assertTrue(all(r["epoch"] == "fold_a" for r in fb["graph_rows_fit"]))
        self.assertTrue(all(r["epoch"] == "fold_b" for r in fb["graph_rows_aux"]))
        # val supports and intersection are recorded; scored flow keys/windows are disjoint
        self.assertEqual(fa["val"]["n_scored_rows"], int((sc & keep & (sp == "fold_a")).sum()))
        self.assertEqual(fb["val"]["n_scored_rows"], int((sc & keep & (sp == "fold_b")).sum()))
        self.assertEqual(fa["intersection"]["n_scored_flow_keys_shared"], 0)
        self.assertEqual(fa["intersection"]["n_scored_windows_shared"], 0)
        self.assertEqual(sum(fa["val"]["class_supports"].values()), fa["val"]["n_scored_rows"])
        self.assertIn("temporal", fa["fit_stats"])
        self.assertEqual(len(fa["fit_stats"]["temporal"]["mean"]), len(TCOLS))
        self.assertEqual(len(fa["fit_stats"]["flow76"]["median"]), 76)
        self.assertEqual(len(fa["fit_stats"]["host"]["mean"]), 2)
        self.assertEqual(len(fa["fit_stats"]["service"]["mean"]), 3)

    def test_fit_rows_are_strict_train_only(self):
        obs = self.base["obs"]
        sc = self.base["scored"]
        keep = obs["strict_keep"].to_numpy()
        sp = obs["split_start"].astype(str).to_numpy()
        fit_mask = sc & keep & (sp == "train")
        val_mask = sc & keep & (sp == "val")
        self.assertEqual(self.base["fit"]["fit_rows"], int(fit_mask.sum()))
        self.assertEqual(int((fit_mask & val_mask).sum()), 0)
        # fit window graphs never include val/test scored windows
        gw = {(r["session"], str(r["window_start"])) for r in self.base["fit"]["graph_rows_fit"]}
        aux = {(r["session"], str(r["window_start"])) for r in self.base["fit"]["graph_rows_aux"]}
        self.assertEqual(len(gw & aux), 0)
        self.assertGreater(len(aux), 0)


def grid_with_folds(grid, table):
    from scripts.p2.strict_isolation import grid_with_epochs
    return grid_with_epochs(grid, table)


if __name__ == "__main__":
    unittest.main()
