"""Strict v2 target-window graph coverage tests (docs/111).

Run from the repo root:
  .venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_strict_v2 -v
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

from scripts.p2.build_stream import TCOLS  # noqa: E402
from scripts.p2 import strict_isolation as si  # noqa: E402
from scripts.p2 import strict_v2 as s2  # noqa: E402
from tests.p2.test_strict_isolation import (  # noqa: E402
    BASE_TS, FEATS, SYN_CFG, analyze, build_obs, make_synthetic_dataset, make_x76,
)

# single-session config for the delayed-flow / time-assumption fixtures
ONE_CFG = {"inputs": {"sessions": ["sess_a.csv"], "session_short": {"sess_a.csv": "A"}},
           "reset": {"on_gap_gt_min": 5}}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def make_delayed_dataset():
    """Minimal fixture: a scored flow starts in the last old scored window (train w2)
    and completes in the same-split UNSELECTED trailing window w3 (train epoch).

    Old start-window marker (manifest): scored w0, w1, w2 (all train).  Grid extends
    to w4 because context flows exist at w3/w4; trailing unscored windows inherit the
    last split (train).  The delayed flow D starts w2 (so it is in frozen old scoring
    keys) but is only visible at w3.  v1 has no graph at w3; v2 must build a target
    graph at w3 and supervise D there, not move it back to w2.
    """
    rows = []
    # normal scored flows in w0/w1/w2 (1s -> avail = start window)
    for w in (0, 1, 2):
        for i in range(3):
            rows.append({"w": w, "dur_s": 1.0, "src": f"s{i}", "dst": f"d{i}",
                         "port": 80 if i % 2 == 0 else 22, "proto": 6, "y": 0})
    # delayed scored flow D: starts w2 (last old scored window), completes w3 (unscored, same split train)
    rows.append({"w": 2, "dur_s": 90.0, "src": "sd", "dst": "dd", "port": 443, "proto": 6, "y": 1,
                 "raw_label": "PortScan", "label7": "Scan"})
    # unscored context flows at w3 and w4
    rows.append({"w": 3, "dur_s": 1.0, "src": "sc", "dst": "dc", "port": 80, "proto": 6, "y": 0})
    rows.append({"w": 4, "dur_s": 1.0, "src": "se", "dst": "de", "port": 80, "proto": 6, "y": 0})
    # exact duplicate context copy of D (noncanonical; same timing -> also visible at w3)
    obs = build_obs(rows)
    dup = obs[(obs["duration_us"] == 90e6)].iloc[0].to_dict()
    dup.update({"record": int(obs["record"].max()) + 1, "canonical": False, "context_only": True,
                "scorable": False, "is_exact_dup": True, "exact_dup_group": int(dup["record"]),
                "exact_dup_rank": 1, "row_id": -1})
    obs = pd.concat([obs, pd.DataFrame([dup])], ignore_index=True)
    obs = obs.sort_values(["flow_start", "session", "record"], kind="stable").reset_index(drop=True)
    obs["row_id"] = np.arange(len(obs), dtype=np.int64)
    obs["record"] = obs["record"].astype(np.int64)
    x76 = make_x76(obs, seed=11)
    # old start-window marker: scored windows w0,w1,w2 only (all train); w3,w4 unscored trailing
    man = pd.DataFrame([{"window_1min": BASE_TS + pd.Timedelta(minutes=w), "file": "sess_a.csv",
                         "split": "train", "dominant_6": "Normal", "flows": 3} for w in (0, 1, 2)])
    wset = set(man["window_1min"])
    # frozen old scoring keys = canonical valid rows STARTING in old scored windows (incl. D at w2)
    fro = obs[obs["canonical"] & obs["label_valid"] & obs["flow_start_window"].isin(wset)].copy()
    fro = fro[["file", "record", "flow_start_window", "session", "y"]].rename(
        columns={"flow_start_window": "window_1min"})
    fro["split"] = "train"
    grid = si.build_strict_grid(obs, man, ONE_CFG)
    return {"obs": obs, "x76": x76, "manifest": man, "frozen": fro, "grid": grid,
            "cfg": ONE_CFG, "features": FEATS}


def analyze_v2(ds, obs=None, x=None, **kw):
    return s2.analyze_strict_v2(ds["cfg"], obs_override=ds["obs"] if obs is None else obs,
                                x76_override=ds["x76"] if x is None else x,
                                grid_df=ds["grid"], frozen=ds["frozen"], manifest=ds["manifest"],
                                feature_names=FEATS, **kw)


# ---------------------------------------------------------------------------
# Required regression: delayed flow supervised at avail_window target graph
# ---------------------------------------------------------------------------
class TestDelayedFlowTargetWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = make_delayed_dataset()
        cls.v1 = analyze(cls.ds, collect_features=True, return_obs=True)
        cls.v2 = analyze_v2(cls.ds, collect_features=True, return_obs=True)

    def test_fixture_flow_completes_in_same_split_unselected_window(self):
        ds = self.ds
        d = ds["obs"][ds["obs"]["duration_us"] == 90e6]
        self.assertEqual(len(d), 2)  # scored D + context-only duplicate copy
        dec = d[d["canonical"]].iloc[0]
        self.assertEqual(dec["flow_start_window"], BASE_TS + pd.Timedelta(minutes=2))
        self.assertEqual(dec["avail_window"], BASE_TS + pd.Timedelta(minutes=3))
        w3 = ds["grid"][ds["grid"]["window_start"] == BASE_TS + pd.Timedelta(minutes=3)].iloc[0]
        self.assertFalse(bool(w3["scored"]))      # not an old start-window scored graph
        self.assertEqual(w3["epoch"], "train")    # same split as the start window
        self.assertIn(dec["record"], set(ds["frozen"]["record"]))  # it is an old scoring key

    def test_v2_creates_target_graph_at_avail_window_and_flow_supervised_there(self):
        ds = self.ds
        w2 = BASE_TS + pd.Timedelta(minutes=2)
        w3 = BASE_TS + pd.Timedelta(minutes=3)
        scored_key = (ds["obs"][ds["obs"]["duration_us"] == 90e6]["session"].iloc[0],
                      int(ds["obs"][ds["obs"]["duration_us"] == 90e6]["record"].iloc[0]))
        scored_key = (str(scored_key[0]), int(scored_key[1]))
        # v1: scored flow is in the scoring mask, but there is no graph at w3 (old start marker gap)
        v1_scored = self.v1["scored"]
        obs1 = self.v1["obs"]
        self.assertTrue(bool(obs1.loc[obs1["record"] == scored_key[1], "scored"].iloc[0]))
        v1_windows = {(r["session"], str(pd.Timestamp(r["window_start"]))) for r in self.v1["fit"]["graph_rows_fit"]} | \
                     {(r["session"], str(pd.Timestamp(r["window_start"]))) for r in self.v1["fit"]["graph_rows_aux"]}
        self.assertNotIn(("A", str(w3)), v1_windows)
        self.assertIn(("A", str(w2)), v1_windows)
        # v2: target window at avail window w3; graph contains D + context copy + unscored context flow
        targets = self.v2["targets"]
        tw = {(r.session, pd.Timestamp(r.window_start)) for r in targets.itertuples()}
        self.assertIn(("A", w3), tw)
        self.assertIn(("A", w2), tw)
        rows = self.v2["fit"]["target_rows"]
        g3 = [r for r in rows if r["session"] == "A" and pd.Timestamp(r["window_start"]) == w3]
        self.assertEqual(len(g3), 1)
        self.assertEqual(g3[0]["n_flows"], 3)       # D + duplicate copy + context flow C3
        self.assertEqual(g3[0]["n_supervised"], 1)  # only D is supervised
        self.assertEqual(g3[0]["n_context"], 2)
        g2 = [r for r in rows if r["session"] == "A" and pd.Timestamp(r["window_start"]) == w2]
        self.assertEqual(g2[0]["n_supervised"], 3)  # w2 normal flows; D not visible at w2
        # supervision manifest: D appears exactly once, at avail_window w3 (not moved back to w2)
        man = self.v2["fit"]["supervised_manifest"]
        dm = man[(man["session"] == "A") & (man["record"] == scored_key[1])]
        self.assertEqual(len(dm), 1)
        self.assertEqual(pd.Timestamp(dm["avail_window"].iloc[0]), w3)
        self.assertEqual(str(dm["split"].iloc[0]), "train")
        self.assertEqual(int(dm["y"].iloc[0]), 1)
        self.assertEqual(str(dm["window_key"].iloc[0]), f"A|{w3}")
        # D is not supervised in the w2 graph, and the duplicate context copy is never supervised
        self.assertEqual(int((man["avail_window"].astype(str) == str(w2)).sum()), 3)
        self.assertEqual(len(man), int(self.v2["scored"].sum()))
        self.assertFalse(any((man["record"] == int(ds["obs"].loc[~ds["obs"]["canonical"], "record"].iloc[0]))))
        # context copy record: present in graph nodes but not supervised
        al = self.v2["supervision"]
        self.assertEqual(al["missing"], 0)
        self.assertEqual(al["extra_candidates"], 0)
        self.assertEqual(al["extra_supervised"], 0)
        self.assertEqual(al["duplicate"], 0)
        self.assertEqual(al["cross_partition"], 0)
        self.assertEqual(al["avail_window_mismatch"], 0)
        self.assertEqual(al["context"]["context_only_duplicates"], 1)
        # v1 gap computed from data: exactly the delayed scored flow, one missing window (w3)
        gap = self.v2["coverage"]["coverage_gap_v1"]
        self.assertEqual(gap["scored_flows_without_start_window_graph"], 1)
        self.assertEqual(gap["missing_windows"], 1)
        self.assertEqual(gap["by_split"], {"train": 1})
        self.assertEqual(len(gap["missing_window_list"]), 1)
        self.assertIn(str(w3), gap["missing_window_list"][0])
        self.assertEqual(self.v2["coverage"]["coverage_gap_v2"]["scored_flows_without_target_graph"], 0)

    def test_v2_temporal_flow_identical_to_v1_host_service_refit_on_target_graphs(self):
        f1, f2 = self.v1["fit"], self.v2["fit"]
        # temporal 23 and flow76 fit rows / statistics are bit-identical to v1
        self.assertEqual(f2["fit_rows"], f1["fit_rows"])
        for grp in ("temporal", "flow76"):
            for k in f1[grp]:
                if isinstance(f1[grp][k], np.ndarray):
                    np.testing.assert_array_equal(f2[grp][k], f1[grp][k], err_msg=f"{grp}.{k}")
                else:
                    self.assertEqual(f2[grp][k], f1[grp][k], f"{grp}.{k}")
        for k in ("fit_sample_keys_sha256", "temporal_raw_sha256", "temporal_std_sha256",
                  "flow_raw_sha256", "flow_std_sha256", "y_fit_sha256"):
            self.assertEqual(f2["fingerprints"][k], f1["fingerprints"][k], k)
        # v1 fit windows = old start-scored w0,w1,w2; v2 fit windows = target w0,w1,w2,w3
        self.assertEqual(len(f1["graph_rows_fit"]), 3)
        self.assertEqual(len(f2["graph_rows_fit"]), 4)
        self.assertIn(("A", str(BASE_TS + pd.Timedelta(minutes=3))),
                      {(r["session"], str(pd.Timestamp(r["window_start"]))) for r in f2["graph_rows_fit"]})
        # host/service nodes refit on target graphs -> include D + duplicate copy + context C3 at w3
        self.assertGreater(f2["host"]["n"], f1["host"]["n"])
        self.assertGreater(f2["service"]["n"], f1["service"]["n"])
        self.assertEqual(f2["host"]["n"], sum(r["n_hosts"] for r in f2["graph_rows_fit"]))
        self.assertEqual(f2["service"]["n"], sum(r["n_services"] for r in f2["graph_rows_fit"]))
        self.assertFalse(np.array_equal(f2["host"]["mean"], f1["host"]["mean"]))
        self.assertFalse(np.array_equal(f2["service"]["mean"], f1["service"]["mean"]))

    def test_target_windows_use_only_scored_avail_windows(self):
        # w4 has only unscored context flow C4 -> not a target window (no scored flow completes there)
        targets = self.v2["targets"]
        tw = {(r.session, pd.Timestamp(r.window_start)) for r in targets.itertuples()}
        self.assertNotIn(("A", BASE_TS + pd.Timedelta(minutes=4)), tw)
        for r in targets.itertuples():
            self.assertGreater(int(r.n_scored), 0)
        # every scored flow's avail window is a target window; every target has >=1 scored row
        obs = self.v2["obs"]; scored = self.v2["scored"]
        avail = set(zip(obs.loc[scored, "session"].astype(str), obs.loc[scored, "avail_window"]))
        self.assertTrue(avail.issubset(tw))
        self.assertEqual(avail, tw)


# ---------------------------------------------------------------------------
# Real synthetic fixture (v1 test dataset): alignment, perturbation, labels, folds
# ---------------------------------------------------------------------------
class TestV2AlignmentAndInvariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = make_synthetic_dataset()
        cls.v1 = analyze(cls.ds, collect_features=True, return_obs=True)
        cls.base = analyze_v2(cls.ds, collect_features=True, return_obs=True)

    def test_bidirectional_diff_supports_and_prediction_manifest(self):
        al = self.base["supervision"]
        self.assertEqual(al["n_scored_keys"], int(self.base["scored"].sum()))
        self.assertEqual(al["n_supervised_nodes_from_graphs"], int(self.base["scored"].sum()))
        for k in ("missing", "extra_candidates", "extra_supervised", "duplicate", "cross_partition",
                  "avail_window_mismatch", "split_mismatch", "y_mismatch"):
            self.assertEqual(al[k], 0, k)
        self.assertTrue(al["supports_identical"])
        self.assertTrue(al["by_split_identical"])
        self.assertEqual(al["expected_supports"], al["supervised_supports"])
        man = self.base["fit"]["supervised_manifest"]
        self.assertEqual(len(man), int(self.base["scored"].sum()))
        keys = list(zip(man["session"].astype(str), man["record"].astype(np.int64)))
        self.assertEqual(len(keys), len(set(keys)))
        # required manifest columns for M3 prediction keys
        for c in ("file", "record", "session", "avail_window", "split", "y", "node_index",
                  "window_key", "graph_fingerprint", "target_order"):
            self.assertIn(c, man.columns)
        # supervised nodes are exactly the strict scoring keys (v1/v2 scored masks identical)
        v1_scored = set(zip(self.v1["obs"].loc[self.v1["scored"], "session"].astype(str),
                            self.v1["obs"].loc[self.v1["scored"], "record"].astype(np.int64)))
        self.assertEqual(set(keys), v1_scored)
        self.assertEqual(self.base["sample_counts"]["scored_strict"]["key_sha256"],
                         self.v1["sample_counts"]["scored_strict"]["key_sha256"])
        # context-only duplicate nodes are in graphs but never supervised
        self.assertGreater(al["context"]["context_only_duplicates"], 0)
        noncanon = set(self.ds["obs"].loc[~self.ds["obs"]["canonical"], "record"].astype(np.int64))
        self.assertEqual(len(set(man["record"].astype(np.int64)) & noncanon), 0)
        out_of_scope = set(self.ds["obs"].loc[~self.ds["obs"]["label_valid"], "record"].astype(np.int64))
        self.assertEqual(len(set(man["record"].astype(np.int64)) & out_of_scope), 0)

    def test_strict_fit_v2_target_windows_and_context_completeness(self):
        fit = self.base["fit"]
        targets = self.base["targets"]
        kept = self.base["obs"][self.base["obs"]["strict_keep"].astype(bool)]
        cnt = kept.groupby(["session", "avail_window"], sort=False).size().to_dict()
        rows = fit["target_rows"]
        self.assertEqual(len(rows), len(targets))
        for r in rows:
            w = pd.Timestamp(r["window_start"])
            self.assertEqual(r["n_flows"], int(cnt.get((r["session"], w), 0)),
                             "target graph must include ALL strict-visible context flows")
            self.assertEqual(r["n_flows"], r["n_supervised"] + r["n_context"])
            self.assertGreaterEqual(r["n_context"], 0)
        # every target window has >= 1 supervised node; n_supervised sums to scored rows
        self.assertEqual(sum(r["n_supervised"] for r in rows), int(self.base["scored"].sum()))
        # training target graphs only from fit epochs (train); aux from val/test
        for r in fit["graph_rows_fit"]:
            self.assertEqual(r["epoch"], "train")
        for r in fit["graph_rows_aux"]:
            self.assertIn(r["epoch"], ("val", "test"))
        # target rows / fit ranges
        tc = fit["fit_ranges"]["target_window_counts"]
        self.assertEqual(tc["added_target_windows_vs_old_start"], 0)  # synthetic 1s flows; delayed case covered separately
        self.assertEqual(tc["target_windows_all"], len(targets))
        self.assertEqual(tc["target_windows_fit"], len(fit["graph_rows_fit"]))
        self.assertEqual(tc["target_windows_aux"], len(fit["graph_rows_aux"]))
        # v1 coverage gap: synthetic val/test cross-split flows are excluded by isolation;
        # gap arises only from same-split delayed scored flows (here val w8->w9 is same fold? no:
        # fixed 3-split val->test is cross-split and excluded, so gap only from delayed same-split)
        gap = self.base["coverage"]["coverage_gap_v1"]
        self.assertEqual(gap["scored_flows_without_start_window_graph"], 0)
        self.assertEqual(self.base["coverage"]["coverage_gap_v2"]["scored_flows_without_target_graph"], 0)

    def test_temporal_flow_identical_to_v1(self):
        f1, f2 = self.v1["fit"], self.base["fit"]
        self.assertEqual(f2["fit_rows"], f1["fit_rows"])
        for grp in ("temporal", "flow76"):
            for k in f1[grp]:
                if isinstance(f1[grp][k], np.ndarray):
                    np.testing.assert_array_equal(f2[grp][k], f1[grp][k], err_msg=f"{grp}.{k}")
                else:
                    self.assertEqual(f2[grp][k], f1[grp][k])
        for k in ("fit_sample_keys_sha256", "temporal_raw_sha256", "temporal_std_sha256",
                  "flow_raw_sha256", "flow_std_sha256", "y_fit_sha256"):
            self.assertEqual(f2["fingerprints"][k], f1["fingerprints"][k], k)
        # on this fixture target windows == old start windows for training (no delayed same-split flows),
        # so host/service stats coincide; target rows cover all old scored windows
        self.assertEqual(len(f2["graph_rows_fit"]), len(f1["graph_rows_fit"]))
        self.assertEqual(f2["host"]["n"], f1["host"]["n"])
        self.assertEqual(f2["service"]["n"], f1["service"]["n"])

    def test_perturbation_v2_training_invariants(self):
        base = self.base
        obs = base["obs"]; scored = base["scored"]
        p_obs, p_x, p_rep = si.perturb_non_train(
            obs, self.ds["x76"], scored, obs["split_start"].astype(str).to_numpy(),
            obs["strict_keep"].to_numpy(), FEATS)
        pres = analyze_v2(self.ds, obs=p_obs, x=p_x, return_obs=True)
        a, b = base["fit"]["fingerprints"], pres["fit"]["fingerprints"]
        for k in ("fit_sample_keys_sha256", "fit_rows_n", "temporal_raw_sha256", "temporal_std_sha256",
                  "flow_raw_sha256", "flow_std_sha256", "host_raw_sha256", "service_raw_sha256",
                  "y_fit_sha256", "train_graph_fingerprints_sha256", "train_context_keys_sha256",
                  "train_edges_sha256", "train_degree_sha256", "train_node_keys_sha256",
                  "train_windows_sha256", "train_target_windows_sha256", "all_target_windows_sha256",
                  "supervised_keys_sha256", "supervised_fit_y_by_key_sha256"):
            self.assertEqual(a[k], b[k], k)
        # training fitted params identical
        for grp in ("temporal", "flow76", "host", "service"):
            for stat in ("mean", "scale", "median", "median_log1p"):
                if stat in base["fit"][grp]:
                    np.testing.assert_array_equal(base["fit"][grp][stat], pres["fit"][grp][stat],
                                                  err_msg=f"{grp}.{stat}")
        # training target graphs identical; aux target graphs changed; target windows unchanged
        self.assertTrue(base["targets"].equals(pres["targets"]))
        tr_fields = ("graph_fingerprint", "flow_keys_sha256", "edges_sha256", "degree_sha256",
                     "host_x_sha256", "service_x_sha256", "n_flows", "n_supervised")
        for ra, rb in zip(base["fit"]["target_rows"], pres["fit"]["target_rows"]):
            if ra["scope"] == "fit_train":
                for f in tr_fields:
                    self.assertEqual(ra[f], rb[f], f)
        aux_a = [r for r in base["fit"]["target_rows"] if r["scope"] == "aux_val_test"]
        aux_b = [r for r in pres["fit"]["target_rows"] if r["scope"] == "aux_val_test"]
        self.assertGreater(sum(1 for x, y in zip(aux_a, aux_b) if x["graph_fingerprint"] != y["graph_fingerprint"]), 0)
        # aux supervised labels changed (non-train labels rotated); training supervised labels unchanged
        man_a = base["fit"]["supervised_manifest"]; man_b = pres["fit"]["supervised_manifest"]
        fit_a = man_a[man_a["split"] == "train"].sort_values(["session", "record"])
        fit_b = man_b[man_b["split"] == "train"].sort_values(["session", "record"])
        np.testing.assert_array_equal(fit_a["y"].to_numpy(), fit_b["y"].to_numpy())
        # target windows and isolation decisions unchanged (timing untouched)
        self.assertTrue(base["targets"].equals(pres["targets"]))
        np.testing.assert_array_equal(obs["strict_keep"].to_numpy(), pres["obs"]["strict_keep"].to_numpy())
        self.assertTrue(base["exclusions"]["table"][["row_id", "exclusion_reason"]]
                        .sort_values("row_id").reset_index(drop=True).equals(
            pres["exclusions"]["table"][["row_id", "exclusion_reason"]]
            .sort_values("row_id").reset_index(drop=True)))
        # non-training effect: aux supervised labels changed, x76 changed
        vt = man_a[man_a["split"].isin(["val", "test"])].sort_values(["session", "record"])
        vt_b = man_b[man_b["split"].isin(["val", "test"])].sort_values(["session", "record"])
        self.assertGreater(int((vt["y"].to_numpy() != vt_b["y"].to_numpy()).sum()), 0)

    def test_label_permutation_v2_invariants(self):
        base = self.base
        l_obs, l_rep = si.permute_labels_cycle5(self.ds["obs"])
        lres = analyze_v2(self.ds, obs=l_obs, collect_features=True, return_obs=True)
        self.assertGreater(l_rep["rows_changed"], 0)
        self.assertEqual(l_rep["label_valid_changed"], 0)
        self.assertEqual(l_rep["label_conflict_changed"], 0)
        # features, reset metadata, target windows and all graph fingerprints unchanged
        self.assertTrue(np.array_equal(base["features"], lres["features"], equal_nan=True))
        self.assertTrue(base["stream"]["meta"].equals(lres["stream"]["meta"]))
        self.assertTrue(base["targets"].equals(lres["targets"]))
        a, b = base["fit"]["fingerprints"], lres["fit"]["fingerprints"]
        for k in ("fit_sample_keys_sha256", "fit_rows_n", "temporal_raw_sha256", "temporal_std_sha256",
                  "flow_raw_sha256", "flow_std_sha256", "host_raw_sha256", "service_raw_sha256",
                  "train_graph_fingerprints_sha256", "train_context_keys_sha256",
                  "train_edges_sha256", "train_degree_sha256", "train_node_keys_sha256",
                  "aux_graph_fingerprints_sha256", "aux_context_keys_sha256", "aux_edges_sha256",
                  "aux_degree_sha256", "aux_node_keys_sha256", "train_target_windows_sha256",
                  "aux_target_windows_sha256", "all_target_windows_sha256", "supervised_keys_sha256"):
            self.assertEqual(a[k], b[k], k)
        for grp in ("temporal", "flow76", "host", "service"):
            for stat in ("mean", "scale", "median", "median_log1p"):
                if stat in base["fit"][grp]:
                    np.testing.assert_array_equal(base["fit"][grp][stat], lres["fit"][grp][stat])
        # scoring labels changed, sample keys/supports unchanged
        man_a = base["fit"]["supervised_manifest"].sort_values(["session", "record"]).reset_index(drop=True)
        man_b = lres["fit"]["supervised_manifest"].sort_values(["session", "record"]).reset_index(drop=True)
        self.assertTrue(man_a[["session", "record", "avail_window", "split"]].equals(
            man_b[["session", "record", "avail_window", "split"]]))
        self.assertFalse(np.array_equal(man_a["y"].to_numpy(), man_b["y"].to_numpy()))
        self.assertNotEqual(a["y_fit_sha256"], b["y_fit_sha256"])
        self.assertEqual(base["supervision"]["missing"], 0)
        self.assertEqual(lres["supervision"]["missing"], 0)
        self.assertTrue(lres["supervision"]["supports_identical"])
        self.assertNotEqual(base["supervision"]["expected_supports"],
                            lres["supervision"]["expected_supports"])

    def test_build_target_graph_payload_model_input(self):
        base = self.base
        payload = s2.build_target_graph_payload(
            base["obs"], base["features"], self.ds["x76"], self.ds["grid"], base["scored"],
            base["fit"], ("train",), FEATS, scope_filter="fit")
        self.assertEqual(len(payload), len(base["fit"]["graph_rows_fit"]))
        n_sup = 0
        for g in payload:
            n = g["n_flows"]
            self.assertEqual(g["flow_x"].shape, (n, 99))
            self.assertEqual(g["temporal_std"].shape, (n, 23))
            self.assertEqual(g["flow76_std"].shape, (n, 76))
            self.assertEqual(g["host_x"].shape, (g["n_hosts"], 2))
            self.assertEqual(g["service_x"].shape, (g["n_services"], 3))
            self.assertEqual(g["supervised"].shape, (n,))
            self.assertEqual(g["y"].shape, (n,))
            self.assertTrue(set(g["edge_index"].keys()) == {
                ("flow", "to", "host"), ("host", "rev_to", "flow"),
                ("flow", "to", "service"), ("service", "rev_to", "flow")})
            legacy = g["edge_index"][("flow", "to", "host")]
            self.assertEqual(legacy.shape, (2, 2 * n))
            # context nodes are present (unsupervised) but marked supervised=False
            self.assertTrue(np.array_equal(g["supervised"], ~pd.isna(g["y"]) & g["supervised"]))
            n_sup += int(g["supervised"].sum())
            # feature matrix is finite for all nodes (context included)
            self.assertTrue(np.isfinite(g["flow_x"]).all())
            self.assertTrue(np.isfinite(g["host_x"]).all())
        obs = base["obs"]
        train_scored = base["scored"] & (obs["split_start"].astype(str).to_numpy() == "train")
        self.assertEqual(n_sup, int(train_scored.sum()))


# ---------------------------------------------------------------------------
# Per-fold v2 and time-assumption generator
# ---------------------------------------------------------------------------
class TestV2FoldAndTime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = make_synthetic_dataset()
        cls.base = analyze_v2(cls.ds, collect_features=True, return_obs=True)

    def test_fold_refit_v2_uses_target_windows_and_same_temporal_flow_as_v1(self):
        ds = self.ds
        obs = ds["obs"]
        tab = si.grouped_2fold_table(ds["grid"])
        fg_v2 = s2.run_fold_refit_v2(ds["cfg"], obs, ds["x76"], ds["grid"], ds["frozen"], tab,
                                     scheme="grouped_2fold", feature_names=FEATS,
                                     fold_meta={"description": "test"}, manifest=ds["manifest"])
        fg_v1 = si.run_fold_refit(ds["cfg"], obs, ds["x76"], ds["grid"], ds["frozen"], tab,
                                  scheme="grouped_2fold", feature_names=FEATS,
                                  fold_meta={"description": "test"}, manifest=ds["manifest"],
                                  include_graph_rows=False)
        self.assertEqual(set(fg_v2["fold_results"]), {"fold_a", "fold_b"})
        self.assertEqual(fg_v2["oof"]["n_scored_keys_kept"], fg_v2["scored_rows_after_isolation"])
        self.assertGreaterEqual(fg_v2["oof"]["n_scored_keys_kept"], int(self.base["scored"].sum()))
        for h in ("fold_a", "fold_b"):
            e2 = fg_v2["fold_results"][h]; e1 = fg_v1["fold_results"][h]
            # fit rows and temporal/flow76 statistics identical to v1 fold refit
            self.assertEqual(e2["fit_rows"], e1["fit_rows"])
            for grp in ("temporal", "flow76"):
                for k in ("mean", "scale", "median_log1p", "median"):
                    if k in e1["fit_stats"][grp]:
                        np.testing.assert_array_equal(np.asarray(e2["fit_stats"][grp][k]),
                                                      np.asarray(e1["fit_stats"][grp][k]), err_msg=f"{h}.{grp}.{k}")
            # fold epoch targets: fit = other fold target windows; aux = heldout target windows
            train_folds = e2["train_folds"]
            self.assertEqual(e2["target_windows"]["aux"], e2["val"]["n_windows"])
            self.assertEqual(e2["val"]["n_scored_rows"], e1["val"]["n_scored_rows"])
            self.assertEqual(e2["val"]["class_supports"], e1["val"]["class_supports"])
            self.assertTrue(e2["supervision"]["supports_identical"])
            self.assertEqual(e2["supervision"]["missing"], 0)
            self.assertEqual(e2["intersection"]["n_scored_flow_keys_shared"], 0)
            self.assertEqual(e2["intersection"]["n_scored_windows_shared"], 0)
            # host/service refit on fold target graphs: node rows = graph sums
            self.assertEqual(e2["fit_stats"]["host"]["n"], e2["fit_ranges"]["node_graph_totals"]["n_hosts"])
            self.assertEqual(e2["fit_stats"]["service"]["n"], e2["fit_ranges"]["node_graph_totals"]["n_services"])
            self.assertEqual(e2["fit_ranges"]["node_graph_totals"]["n_windows"],
                             e2["target_windows"]["fit"])
            self.assertEqual(e2["fit_ranges"]["node_graph_totals"]["n_flows"],
                             sum(v["n_flows"] for v in e2["fit_ranges"]["node_graph_windows"].values()))
            self.assertGreater(e2["target_windows"]["fit"], 0)
            self.assertGreater(e2["target_windows"]["aux"], 0)
            # target windows for fold assignment are derived from scored keys (all epochs)
            self.assertEqual(e2["target_windows"]["all"],
                             e2["target_windows"]["fit"] + e2["target_windows"]["aux"])

    def test_target_windows_generator_matches_fold_epochs(self):
        ds = self.ds
        tab = si.grouped_2fold_table(ds["grid"])
        grid_fold = si.grid_with_epochs(ds["grid"], tab)
        flags = si.assign_epochs(si.apply_time_assumption(ds["obs"]), grid_fold, ds["cfg"])
        obs_s, _ = si.mark_scored(flags, ds["frozen"])
        scored = obs_s["scored"].to_numpy(dtype=bool)
        tw = s2.derive_target_windows(obs_s, scored, grid_fold)
        self.assertFalse(tw.duplicated(["session", "window_start"]).any())
        self.assertTrue(set(tw["epoch"]).issubset({"fold_a", "fold_b"}))
        # unique (session, avail_window, epoch) from scored keys equals generator output
        exp = obs_s.loc[scored, ["session", "avail_window", "split_start"]].drop_duplicates()
        self.assertEqual(len(exp), len(tw))
        # fold fit/aux target windows are exactly the target windows of the corresponding epochs
        fg = s2.run_fold_refit_v2(ds["cfg"], ds["obs"], ds["x76"], ds["grid"], ds["frozen"], tab,
                                  scheme="grouped_2fold", feature_names=FEATS, manifest=ds["manifest"])
        for h in ("fold_a", "fold_b"):
            e = fg["fold_results"][h]
            train_folds = set(e["train_folds"])
            fit_tw = tw[tw["epoch"].isin(train_folds)]
            aux_tw = tw[tw["epoch"] == h]
            self.assertEqual(e["target_windows"]["fit"], len(fit_tw))
            self.assertEqual(e["target_windows"]["aux"], len(aux_tw))
            self.assertEqual(e["fit_ranges"]["target_window_counts"]["target_windows_fit"], len(fit_tw))

    def test_time_assumption_uses_same_generator(self):
        # tiny fixture: one scored train flow (29s) in w0; trailing unscored train windows w1,w2
        rows = [{"w": 0, "dur_s": 29.0, "src": "s0", "dst": "d0", "port": 80, "proto": 6, "y": 0},
                {"w": 1, "dur_s": 1.0, "src": "s1", "dst": "d1", "port": 80, "proto": 6, "y": 0},
                {"w": 2, "dur_s": 1.0, "src": "s2", "dst": "d2", "port": 80, "proto": 6, "y": 0}]
        obs = build_obs(rows)
        x = make_x76(obs, seed=3)
        man = pd.DataFrame([{"window_1min": BASE_TS, "file": "sess_a.csv", "split": "train",
                             "dominant_6": "Normal", "flows": 1}])
        fro = obs[obs["canonical"] & obs["label_valid"] & (obs["flow_start_window"] == BASE_TS)].copy()
        fro = fro[["file", "record", "flow_start_window", "session", "y"]].rename(
            columns={"flow_start_window": "window_1min"})
        fro["split"] = "train"
        ds = {"obs": obs, "x76": x, "manifest": man, "frozen": fro,
              "grid": si.build_strict_grid(obs, man, ONE_CFG), "cfg": ONE_CFG}
        r_start = s2.analyze_strict_v2(ds["cfg"], obs_override=obs, x76_override=x, grid_df=ds["grid"],
                                       frozen=fro, manifest=man, feature_names=FEATS,
                                       time_assumption="minute_start", collect_features=True,
                                       return_obs=True)
        r_end = s2.analyze_strict_v2(ds["cfg"], obs_override=obs, x76_override=x, grid_df=ds["grid"],
                                     frozen=fro, manifest=man, feature_names=FEATS,
                                     time_assumption="minute_end", collect_features=True,
                                     return_obs=True)
        self.assertEqual(r_start["time_offset_us"], 0)
        self.assertEqual(r_end["time_offset_us"], 59_999_999)
        # recorded start minute unchanged; only avail window moves w0 -> w1
        self.assertEqual(obs.loc[0, "flow_start_window"], BASE_TS)
        e0 = r_start["obs"].loc[0, "avail_window"]; e1 = r_end["obs"].loc[0, "avail_window"]
        self.assertEqual(e0, BASE_TS)
        self.assertEqual(e1, BASE_TS + pd.Timedelta(minutes=1))
        # target window of the scored flow moves with the same generator
        tw0 = {(r.session, pd.Timestamp(r.window_start)) for r in r_start["targets"].itertuples()}
        tw1 = {(r.session, pd.Timestamp(r.window_start)) for r in r_end["targets"].itertuples()}
        self.assertEqual(tw0, {("A", BASE_TS)})
        self.assertEqual(tw1, {("A", BASE_TS + pd.Timedelta(minutes=1))})
        for res, w in ((r_start, BASE_TS), (r_end, BASE_TS + pd.Timedelta(minutes=1))):
            al = res["supervision"]
            self.assertEqual(al["missing"], 0)
            self.assertEqual(al["extra_supervised"], 0)
            self.assertEqual(al["avail_window_mismatch"], 0)
            self.assertEqual(al["cross_partition"], 0)
            self.assertEqual(al["supports_identical"], True)
            man_s = res["fit"]["supervised_manifest"]
            self.assertEqual(len(man_s), 1)
            self.assertEqual(pd.Timestamp(man_s["avail_window"].iloc[0]), w)

    def test_custom_fold_assignment_csv(self):
        ds = self.ds
        tab = si.grouped_2fold_table(ds["grid"])
        csv_path = Path("/tmp/_v2_custom_fold_test.csv")
        tab.assign(window_start=tab["window_start"].astype(str)).to_csv(csv_path, index=False)
        t2, meta = s2.load_fold_assignment_csv(csv_path, ds["grid"])
        self.assertEqual(len(t2), len(ds["grid"]))
        self.assertEqual(set(t2["fold"]), {"fold_a", "fold_b"})
        self.assertEqual(meta["name"], "custom_csv")
        fg = s2.run_fold_refit_v2(ds["cfg"], ds["obs"], ds["x76"], ds["grid"], ds["frozen"], t2,
                                  scheme="custom", feature_names=FEATS, manifest=ds["manifest"])
        self.assertEqual(set(fg["fold_results"]), {"fold_a", "fold_b"})
        self.assertEqual(fg["oof"]["n_scored_keys_kept"], fg["scored_rows_after_isolation"])
        self.assertGreaterEqual(fg["oof"]["n_scored_keys_kept"], int(self.base["scored"].sum()))


if __name__ == "__main__":
    unittest.main()
