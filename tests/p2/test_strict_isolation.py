"""Strict online isolation tests (docs/109 issue 1).

Run from the repo root:
  .venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import (  # noqa: E402
    CLASSES, TCOLS, classify_window_state, compute_availability, run_stream,
    series_to_minute,
)
from scripts.p2.strict_isolation import (  # noqa: E402
    FEATURE_VERSION, TIME_ASSUMPTIONS_US, analyze_strict, apply_time_assumption,
    assign_epochs, build_strict_grid, extract_feature_payload, history_change_summary,
    mark_scored, permute_labels_cycle5, perturb_non_train, stream_strict,
)

FEATS = [c for c in json.loads(
    (ROOT / "datasets/CICIDS2017_clean/clean_summary.json").read_text())["features"] if c != "hour"]
assert len(FEATS) == 76
BASE_TS = pd.Timestamp("2024-01-01 10:00:00")
SYN_CFG = {
    "inputs": {"sessions": ["sess_a.csv", "sess_b.csv"],
               "session_short": {"sess_a.csv": "A", "sess_b.csv": "B"}},
    "reset": {"on_gap_gt_min": 5},
}


# ---------------------------------------------------------------------------
# Synthetic fixtures (no real data; shared with test_refit.py)
# ---------------------------------------------------------------------------
def build_obs(rows, *, base=BASE_TS, session="A", file="sess_a.csv", start_record=2):
    """Build observation rows with the raw_observations schema subset used by strict code."""
    out = []
    rec = start_record
    for r in rows:
        w = int(r["w"])
        dur_s = float(r.get("dur_s", 1.0))
        start = base + pd.Timedelta(minutes=w)
        raw_label = r.get("raw_label", "BENIGN")
        label7 = r.get("label7", "Normal")
        y = int(r.get("y", 0))
        canonical = bool(r.get("canonical", True))
        label_valid = bool(r.get("label_valid", True))
        label_status = r.get("label_status", "ok" if label_valid else "missing")
        obs_valid = bool(r.get("obs_valid", True))
        port = int(r.get("port", 80))
        proto = int(r.get("proto", 6))
        out.append({
            "session": r.get("session", session), "file": r.get("file", file),
            "record": int(r.get("record", rec)), "raw_start": start, "flow_start": start,
            "offset_hours": int(r.get("offset_hours", 0)),
            "flow_start_window": start.floor("min"),
            "duration_us": float(r.get("duration_us", dur_s * 1e6)),
            "duration_negative_sentinel": False,
            "src": r.get("src", "s0"), "dst": r.get("dst", "d0"),
            "port": port, "proto": proto, "service": f"{port}|{proto}",
            "raw_label": raw_label, "label7": label7, "y": y,
            "label_valid": label_valid, "label_status": label_status,
            "label_conflict": bool(r.get("label_conflict", False)),
            "is_exact_dup": bool(r.get("is_exact_dup", False)),
            "exact_dup_group": int(r.get("exact_dup_group", -1)),
            "exact_dup_rank": int(r.get("exact_dup_rank", 0)),
            "canonical": canonical, "context_only": not canonical,
            "scorable": bool(canonical and label_valid and not r.get("label_conflict", False)),
            "obs_valid": obs_valid, "seconds_nonzero": False,
            "row_id": int(r.get("row_id", 0)),
        })
        rec += 1
    obs = pd.DataFrame(out)
    dur = pd.to_numeric(obs["duration_us"], errors="coerce")
    fe, av, _ = compute_availability(obs["flow_start"], dur.clip(lower=0))
    obs["flow_end"] = fe.to_numpy()
    obs["avail_window"] = av.to_numpy()
    obs = obs.sort_values(["flow_start", "session", "record"], kind="stable").reset_index(drop=True)
    obs["row_id"] = np.arange(len(obs), dtype=np.int64)
    obs["record"] = obs["record"].astype(np.int64)
    return obs


def make_x76(obs, *, seed=7, nan_col=13, nan_every=17):
    rng = np.random.default_rng(seed)
    n = len(obs)
    x = rng.normal(size=(n, 76)).astype(np.float32) * 3.0
    x[:, 0] = 1000.0
    x[::nan_every, nan_col] = np.nan
    return x


def make_grid(obs, manifest, cfg=SYN_CFG):
    return build_strict_grid(obs, manifest, cfg)


def make_synthetic_dataset(seed=7):
    """Two sessions x 12 windows; train 1-5, val 6-8, test 9-11; includes:
    cross-split flows (train->val, val->test), pending session-end flow,
    out-of-scope label row, missing-label row, unscored pre-roll window,
    exact-duplicate context rows, and missing x76 values."""
    rows = []
    for sess, fn in (("A", "sess_a.csv"), ("B", "sess_b.csv")):
        for w in range(12):
            for i in range(4 if sess == "A" else 3):
                rows.append({"w": w, "dur_s": 1 + i * 0.1, "src": f"{sess}{i % 2}",
                             "dst": f"{sess}d{i % 2}", "port": 80 if i % 2 == 0 else 22,
                             "proto": 6, "y": 0, "session": sess, "file": fn})
        # cross-boundary train->val (w5 -> w6)
        rows.append({"w": 5, "dur_s": 90, "src": f"{sess}0", "dst": f"{sess}d0",
                     "port": 80, "proto": 6, "y": 0, "session": sess, "file": fn})
        # cross-boundary val->test (w8 -> w9)
        rows.append({"w": 8, "dur_s": 90, "src": f"{sess}1", "dst": f"{sess}d1",
                     "port": 22, "proto": 6, "y": 0, "session": sess, "file": fn})
        # pending at session end (w11 -> beyond grid)
        rows.append({"w": 11, "dur_s": 300, "src": f"{sess}0", "dst": f"{sess}d1",
                     "port": 80, "proto": 6, "y": 0, "session": sess, "file": fn})
        # out-of-scope Botnet row in w2
        rows.append({"w": 2, "dur_s": 1, "src": f"{sess}b", "dst": f"{sess}db", "port": 80,
                     "proto": 6, "y": -1, "raw_label": "Bot", "label7": "Botnet",
                     "label_valid": False, "label_status": "out_of_scope",
                     "session": sess, "file": fn})
        # missing-label row in w1
        rows.append({"w": 1, "dur_s": 1, "src": f"{sess}m", "dst": f"{sess}dm", "port": 80,
                     "proto": 6, "y": -1, "raw_label": "", "label7": None,
                     "label_valid": False, "label_status": "missing",
                     "session": sess, "file": fn})
    obs = build_obs(rows)
    # exact duplicates: one train row and one val row (A only); distinct record, noncanonical
    dup_src = []
    for sess, fn, w in (("A", "sess_a.csv", 2), ("A", "sess_a.csv", 6)):
        r = obs[(obs["session"] == sess) & (obs["flow_start_window"] == BASE_TS + pd.Timedelta(minutes=w))].iloc[0]
        dup_src.append(r)
    dup_rows = []
    for r in dup_src:
        rec = int(obs["record"].max()) + 1 + len(dup_rows)
        d = r.to_dict()
        d.update({"record": rec, "canonical": False, "context_only": True, "scorable": False,
                  "is_exact_dup": True, "exact_dup_group": int(r["record"]), "exact_dup_rank": 1,
                  "row_id": -1})
        dup_rows.append(d)
    obs = pd.concat([obs, pd.DataFrame(dup_rows)], ignore_index=True)
    obs = obs.sort_values(["flow_start", "session", "record"], kind="stable").reset_index(drop=True)
    obs["row_id"] = np.arange(len(obs), dtype=np.int64)
    obs["record"] = obs["record"].astype(np.int64)
    x76 = make_x76(obs)
    man = []
    for sess, fn in (("A", "sess_a.csv"), ("B", "sess_b.csv")):
        for w in range(1, 12):
            sp = "train" if w <= 5 else ("val" if w <= 8 else "test")
            man.append({"window_1min": BASE_TS + pd.Timedelta(minutes=w), "file": fn,
                        "split": sp, "dominant_6": "Normal", "flows": 5})
    man = pd.DataFrame(man)
    # frozen scoring keys = canonical valid rows in scored windows
    wset = set(man["window_1min"])
    fro = obs[obs["canonical"] & obs["label_valid"] & obs["flow_start_window"].isin(wset)].copy()
    fro = fro[["file", "record", "flow_start_window", "session", "y"]].rename(
        columns={"flow_start_window": "window_1min"})
    split_map = dict(zip(man["window_1min"], man["split"]))
    fro["split"] = fro["window_1min"].map(split_map)
    return {"obs": obs, "x76": x76, "manifest": man, "frozen": fro,
            "grid": make_grid(obs, man), "cfg": SYN_CFG, "features": FEATS}


def analyze(ds, obs=None, x=None, **kw):
    return analyze_strict(ds["cfg"], obs_override=ds["obs"] if obs is None else obs,
                          x76_override=ds["x76"] if x is None else x,
                          grid_df=ds["grid"], frozen=ds["frozen"], manifest=ds["manifest"],
                          feature_names=FEATS, **kw)


# ---------------------------------------------------------------------------
# 1. Cross-boundary / pending history regression
# ---------------------------------------------------------------------------
class TestCrossBoundaryHistory(unittest.TestCase):
    def _case(self, with_cross=True):
        rows = [
            {"w": 0, "dur_s": 1, "src": "s0", "dst": "d0", "port": 80, "proto": 6},  # train
            {"w": 1, "dur_s": 1, "src": "s0", "dst": "d0", "port": 80, "proto": 6},  # train
        ]
        if with_cross:
            rows.append({"w": 1, "dur_s": 90, "src": "s0", "dst": "d0",
                         "port": 80, "proto": 6})  # starts train w1, completes val w2
        rows += [
            {"w": 2, "dur_s": 1, "src": "s0", "dst": "d0", "port": 80, "proto": 6},  # val
            {"w": 3, "dur_s": 1, "src": "s0", "dst": "d0", "port": 80, "proto": 6},  # val later
        ]
        obs = build_obs(rows)
        grid = pd.DataFrame({
            "window_start": [BASE_TS + pd.Timedelta(minutes=i) for i in range(4)],
            "session": "A", "file": "sess_a.csv",
            "split": ["train", "train", "val", "val"],
            "scored": [True, True, True, True],
            "epoch": ["train", "train", "val", "val"],
        })
        return obs, grid

    def test_cross_boundary_flow_excluded_before_history_update(self):
        obs, grid = self._case(with_cross=True)
        pooled = apply_time_assumption(obs)
        flags = assign_epochs(pooled, grid, SYN_CFG)
        cross = flags[(flags["flow_start_window"] == BASE_TS + pd.Timedelta(minutes=1))
                      & (flags["duration_us"] == 90e6)]
        self.assertEqual(len(cross), 1)
        self.assertEqual(cross["split_start"].iloc[0], "train")
        self.assertEqual(cross["split_avail"].iloc[0], "val")
        self.assertTrue(bool(cross["cross_split_online"].iloc[0]))
        self.assertFalse(bool(cross["strict_keep"].iloc[0]))
        self.assertEqual(cross["exclusion_reason"].iloc[0], "cross_split_online")

        # Strict stream: cross-boundary flow never updates the val-window history.
        strict = stream_strict(flags, grid, SYN_CFG)
        later = flags[flags["flow_start_window"] == BASE_TS + pd.Timedelta(minutes=3)].iloc[0]
        strict_vals = strict["features"][int(later["row_id"])]
        c = TCOLS.index("ss_prev15_count")
        self.assertAlmostEqual(float(strict_vals[c]), 1.0)  # only the w2 val flow updated w2
        self.assertAlmostEqual(float(strict_vals[TCOLS.index("ss_prev60_count")]), 1.0)
        # The cross-boundary row itself has no strict features (NaN, excluded before stream).
        self.assertTrue(np.isnan(strict["features"][int(cross["row_id"].iloc[0])]).all())

        # Counterfactual: if the cross-boundary flow is NOT excluded, it becomes visible in
        # val w2 (after the split reset) and would change the later val window's history.
        flows = flags[["row_id", "flow_start_window", "avail_window", "src", "dst", "service"]].copy()
        split_map = dict(zip(grid["window_start"], grid["epoch"]))
        from scripts.p2.build_stream import run_stream as _run
        fv_all, _ = _run(flows, grid["window_start"].tolist(), session="A", mode="online",
                         split_by_window=split_map, timeout_min=5)
        self.assertAlmostEqual(float(fv_all[int(later["row_id"]), c]), 2.0)
        # Strict stream equals a stream that never contains the cross flow.
        no_cross = flags[flags["strict_keep"]].reset_index(drop=True)
        fv_wo, _ = _run(no_cross[["row_id", "flow_start_window", "avail_window", "src", "dst", "service"]],
                        grid["window_start"].tolist(), session="A", mode="online",
                        split_by_window=split_map, timeout_min=5)
        pos = int(np.flatnonzero(no_cross["row_id"].to_numpy() == int(later["row_id"]))[0])
        self.assertAlmostEqual(float(fv_wo[pos, c]), 1.0)
        np.testing.assert_array_equal(strict["features"][int(later["row_id"])], fv_wo[pos])
        # The difference really comes from the cross flow updating the val window.
        self.assertGreater(float(fv_all[int(later["row_id"]), c]), float(strict_vals[c]))

    def test_pending_session_end_flow_excluded(self):
        rows = [
            {"w": 0, "dur_s": 1}, {"w": 1, "dur_s": 1}, {"w": 2, "dur_s": 1},
            {"w": 3, "dur_s": 1},
            {"w": 3, "dur_s": 300, "src": "p0", "dst": "pd0"},  # pending: avail beyond grid
        ]
        obs = build_obs(rows)
        grid = pd.DataFrame({
            "window_start": [BASE_TS + pd.Timedelta(minutes=i) for i in range(4)],
            "session": "A", "file": "sess_a.csv",
            "split": ["train", "train", "val", "val"],
            "scored": [True, True, True, True],
            "epoch": ["train", "train", "val", "val"],
        })
        flags = assign_epochs(apply_time_assumption(obs), grid, SYN_CFG)
        pend = flags[flags["duration_us"] == 300e6].iloc[0]
        self.assertTrue(bool(pend["pending_online"]))
        self.assertFalse(bool(pend["strict_keep"]))
        self.assertEqual(pend["exclusion_reason"], "pending_online")
        self.assertTrue(pd.isna(pend["split_avail"]))
        strict = stream_strict(flags, grid, SYN_CFG)
        self.assertTrue(np.isnan(strict["features"][int(pend["row_id"])]).all())
        # Kept rows (same key p0 did not exist) are unaffected by the pending row.
        other = flags[flags["strict_keep"]]
        self.assertNotIn(int(pend["row_id"]), set(flags.loc[flags["strict_keep"], "row_id"]))
        self.assertEqual(int(other["row_id"].max()) < len(flags), True)

    def test_unavailable_obs_without_availability_split(self):
        obs = build_obs([{"w": 0, "dur_s": 1}, {"w": 1, "dur_s": 1}])
        obs["avail_window"] = obs["avail_window"].astype(object)
        obs.loc[1, "avail_window"] = pd.NaT
        grid = pd.DataFrame({
            "window_start": [BASE_TS + pd.Timedelta(minutes=i) for i in range(2)],
            "session": "A", "file": "sess_a.csv", "split": ["train", "train"],
            "scored": [True, True], "epoch": ["train", "train"],
        })
        flags = assign_epochs(obs, grid, SYN_CFG)
        self.assertEqual(flags.loc[1, "exclusion_reason"], "unavailable_no_availability_split")
        self.assertFalse(bool(flags.loc[1, "strict_keep"]))
        # obs_valid=False is excluded first
        obs2 = obs.copy()
        obs2.loc[0, "obs_valid"] = False
        obs2.loc[1, "avail_window"] = BASE_TS + pd.Timedelta(minutes=1)
        flags2 = assign_epochs(obs2, grid, SYN_CFG)
        self.assertEqual(flags2.loc[0, "exclusion_reason"], "invalid_observation")


# ---------------------------------------------------------------------------
# 2. Time-assumption hook (p2-time): shifts availability only
# ---------------------------------------------------------------------------
class TestTimeAssumption(unittest.TestCase):
    def test_offsets_shift_availability_not_start_window(self):
        # flow starts at minute 0; 29s duration stays in w0 under start/mid, moves to w1 at minute end
        obs = build_obs([
            {"w": 0, "dur_s": 29, "src": "s0", "dst": "d0"},
            {"w": 0, "dur_s": 1, "src": "s1", "dst": "d1"},
            {"w": 3, "dur_s": 1, "src": "s2", "dst": "d2"},
        ])
        start = apply_time_assumption(obs, "minute_start")
        mid = apply_time_assumption(obs, "minute_mid")
        end = apply_time_assumption(obs, "minute_end")
        for df in (start, mid, end):
            pd.testing.assert_series_equal(df["flow_start_window"], obs["flow_start_window"])
        self.assertEqual(start.loc[0, "avail_window"], BASE_TS)
        self.assertEqual(mid.loc[0, "avail_window"], BASE_TS)
        self.assertEqual(end.loc[0, "avail_window"], BASE_TS + pd.Timedelta(minutes=1))
        # 1s flow: still w0 at mid; moves to w1 at minute_end (0:59.999999 + 1s = 1:00.999999)
        self.assertEqual(start.loc[1, "avail_window"], BASE_TS)
        self.assertEqual(mid.loc[1, "avail_window"], BASE_TS)
        self.assertEqual(end.loc[1, "avail_window"], BASE_TS + pd.Timedelta(minutes=1))
        # zero-second edge: 1us flow at minute_end ends exactly at the next minute boundary -> still w0
        self.assertEqual(TIME_ASSUMPTIONS_US["minute_mid"], 30_000_000)
        self.assertEqual(TIME_ASSUMPTIONS_US["minute_end"], 59_999_999)

    def test_time_assumption_changes_exclusion_but_not_recorded_minute(self):
        ds = make_synthetic_dataset()
        # add a flow in train w5 with duration 29s: at minute_end it becomes avail w6 -> cross-split
        extra = build_obs([{"w": 5, "dur_s": 29, "src": "A0", "dst": "Ad0", "port": 80, "proto": 6,
                            "record": 99999}])
        obs = pd.concat([ds["obs"], extra], ignore_index=True)
        obs = obs.sort_values(["flow_start", "session", "record"], kind="stable").reset_index(drop=True)
        obs["row_id"] = np.arange(len(obs), dtype=np.int64)
        rng = np.random.default_rng(999)
        extra_x = rng.normal(size=(1, 76)).astype(np.float32) * 3.0
        extra_x[:, 0] = 1000.0
        x_ext = np.vstack([ds["x76"], extra_x])
        grid = ds["grid"]
        r_start = analyze_strict(ds["cfg"], obs_override=obs, x76_override=x_ext,
                                 grid_df=grid, frozen=ds["frozen"], manifest=ds["manifest"],
                                 feature_names=FEATS, time_assumption="minute_start",
                                 collect_features=True, return_obs=True)
        r_end = analyze_strict(ds["cfg"], obs_override=obs, x76_override=x_ext, grid_df=grid,
                               frozen=ds["frozen"], manifest=ds["manifest"], feature_names=FEATS,
                               time_assumption="minute_end", collect_features=True, return_obs=True)
        self.assertEqual(r_start["time_assumption"], "minute_start")
        self.assertEqual(r_end["time_assumption"], "minute_end")
        self.assertEqual(r_end["time_offset_us"], 59_999_999)
        # minute_end shifts nearly all short flows into the next window, so scored counts drop
        self.assertEqual(r_start["sample_counts"]["scored_strict"]["by_split"]["val"], 21)
        self.assertLess(r_end["sample_counts"]["scored_strict"]["by_split"]["val"], 21)
        # the 29s flow: start split train; avail split train at minute_start, val at minute_end
        row = int(obs.index[obs["record"] == 99999][0])
        self.assertTrue(bool(r_end["obs"].loc[row, "cross_split_online"]))
        self.assertFalse(bool(r_start["obs"].loc[row, "cross_split_online"]))
        self.assertEqual(r_end["obs"].loc[row, "split_start"], "train")
        self.assertEqual(r_end["obs"].loc[row, "split_avail"], "val")
        # recorded start minute unchanged in both
        self.assertEqual(r_end["obs"].loc[row, "flow_start_window"], BASE_TS + pd.Timedelta(minutes=5))


# ---------------------------------------------------------------------------
# 3. Perturbation / label invariance on the synthetic strict pipeline
# ---------------------------------------------------------------------------
class TestPerturbationAndLabelInvariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = make_synthetic_dataset()
        cls.base = analyze(cls.ds, collect_features=True, return_obs=True)
        cls.fp = cls.base["fit"]["fingerprints"]

    def test_strict_sample_counts_synthetic(self):
        c = self.base["sample_counts"]
        self.assertEqual(c["old_scored"]["by_split"], {"train": 37, "val": 23, "test": 23})
        self.assertEqual(c["scored_strict"]["by_split"], {"train": 35, "val": 21, "test": 21})
        self.assertEqual(c["scored_excluded"]["by_reason"]["cross_split_online"], 4)
        self.assertEqual(c["scored_excluded"]["by_reason"]["pending_online"], 2)
        self.assertEqual(c["scored_strict"]["total"], 77)
        self.assertEqual(c["context_kept"]["of_which_scored"], 77)
        self.assertGreater(c["context_kept"]["unscored_context_total"], 0)
        self.assertEqual(c["exact_duplicate_context_extras"], 2)
        self.assertEqual(c["context_kept"]["context_only_duplicates"], 2)
        self.assertTrue(c["masks_ok"])

    def test_perturb_val_test_excluded_does_not_change_training(self):
        obs = self.base["obs"]
        scored = self.base["scored"]
        p_obs, p_x, p_rep = perturb_non_train(
            obs, self.ds["x76"], scored, obs["split_start"].astype(str).to_numpy(),
            obs["strict_keep"].to_numpy(), FEATS)
        self.assertGreater(p_rep["n_rows_perturbed"], 0)
        self.assertGreater(p_rep["n_labels_changed"], 0)
        self.assertEqual(p_rep["n_rows_untouched"] + p_rep["n_rows_perturbed"], len(obs))
        pres = analyze(self.ds, obs=p_obs, x=p_x, return_obs=True)
        a, b = self.fp, pres["fit"]["fingerprints"]
        # training feature matrices, graphs/edges/degrees/context keys, sample keys, y unchanged
        for k in ("fit_sample_keys_sha256", "fit_rows_n",
                  "temporal_raw_sha256", "temporal_std_sha256",
                  "flow_raw_sha256", "flow_std_sha256",
                  "host_raw_sha256", "service_raw_sha256", "y_fit_sha256",
                  "train_graph_fingerprints_sha256", "train_context_keys_sha256",
                  "train_edges_sha256", "train_degree_sha256", "train_node_keys_sha256",
                  "train_windows_sha256"):
            self.assertEqual(a[k], b[k], k)
        # training fitted parameters are identical
        for grp in ("temporal", "flow76", "host", "service"):
            for stat in ("mean", "scale", "median", "median_log1p"):
                if stat in self.base["fit"][grp]:
                    np.testing.assert_array_equal(self.base["fit"][grp][stat], pres["fit"][grp][stat],
                                                  err_msg=f"{grp}.{stat}")
        # perturbation actually reached val/test windows and scoring labels
        self.assertNotEqual(a["aux_graph_fingerprints_sha256"], b["aux_graph_fingerprints_sha256"])
        self.assertNotEqual(a["aux_node_keys_sha256"], b["aux_node_keys_sha256"])
        # training labels are untouched by the non-training perturbation
        self.assertEqual(self.base["fit"]["fingerprints"]["y_fit_sha256"],
                         pres["fit"]["fingerprints"]["y_fit_sha256"])
        # isolation decisions are identical (timing untouched)
        np.testing.assert_array_equal(obs["strict_keep"].to_numpy(), pres["obs"]["strict_keep"].to_numpy())
        self.assertTrue(self.base["exclusions"]["table"][
            ["row_id", "exclusion_reason"]].equals(pres["exclusions"]["table"][["row_id", "exclusion_reason"]]))
        # val/test scored features (x76) changed; train features unchanged
        tr = self.base["scored"] & (obs["split_start"].astype(str).to_numpy() == "train")
        self.assertTrue(np.array_equal(self.ds["x76"][tr], p_x[tr], equal_nan=True))
        vt = ~tr
        self.assertGreater(int(np.nansum(np.abs(self.ds["x76"][vt] - p_x[vt]) > 0)), 0)

    def test_label_permutation_at_raw_layer(self):
        l_obs, l_rep = permute_labels_cycle5(self.ds["obs"])
        self.assertGreater(l_rep["rows_changed"], 0)
        self.assertEqual(l_rep["label_valid_changed"], 0)
        self.assertEqual(l_rep["label_conflict_changed"], 0)
        self.assertTrue(l_rep["scored_mask_unchanged"])
        lres = analyze(self.ds, obs=l_obs, collect_features=True, return_obs=True)
        a, b = self.fp, lres["fit"]["fingerprints"]
        # observation keys, history features, reset metadata, graphs and fitted params unchanged
        self.assertTrue(np.array_equal(self.base["features"], lres["features"], equal_nan=True))
        self.assertTrue(self.base["stream"]["meta"].equals(lres["stream"]["meta"]))
        for k in ("fit_sample_keys_sha256", "fit_rows_n", "temporal_raw_sha256", "temporal_std_sha256",
                  "flow_raw_sha256", "flow_std_sha256", "host_raw_sha256", "service_raw_sha256",
                  "train_graph_fingerprints_sha256", "train_context_keys_sha256",
                  "train_edges_sha256", "train_degree_sha256", "train_node_keys_sha256",
                  "aux_graph_fingerprints_sha256", "aux_context_keys_sha256",
                  "aux_edges_sha256", "aux_degree_sha256", "aux_node_keys_sha256"):
            self.assertEqual(a[k], b[k], k)
        for grp in ("temporal", "flow76", "host", "service"):
            for stat in ("mean", "scale", "median", "median_log1p"):
                if stat in self.base["fit"][grp]:
                    np.testing.assert_array_equal(self.base["fit"][grp][stat], lres["fit"][grp][stat])
        # ... but scoring labels changed (same scored keys)
        self.assertEqual(self.base["sample_counts"]["scored_strict"]["key_sha256"],
                         lres["sample_counts"]["scored_strict"]["key_sha256"])
        y0 = self.base["obs"].loc[self.base["scored"], "y"].to_numpy()
        y1 = lres["obs"].loc[lres["scored"], "y"].to_numpy()
        self.assertFalse(np.array_equal(y0, y1))
        self.assertNotEqual(a["y_fit_sha256"], b["y_fit_sha256"])
        # labels of scored rows moved by +1 mod 5
        np.testing.assert_array_equal(y1, (y0 + 1) % 5)
        # row keys unchanged
        self.assertTrue(self.ds["obs"][["session", "record"]].equals(lres["obs"][["session", "record"]]))

    def test_history_change_summary_helper(self):
        base = extract_feature_payload(self.base["obs"], self.base["features"])
        # variant: shift features of one kept row and drop one kept row's keep flag
        var = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()}
        kept = np.flatnonzero(var["strict_keep"])
        var["features"] = var["features"].copy()
        var["features"][kept[0], TCOLS.index("ss_prev15_count")] += 5.0
        var["strict_keep"] = var["strict_keep"].copy()
        var["strict_keep"][kept[-1]] = False
        rep = history_change_summary(base, var)
        self.assertEqual(rep["n_base_kept"], rep["n_var_kept"] + 1)
        self.assertEqual(rep["n_base_only_kept"], 1)
        self.assertEqual(rep["n_common_kept"], rep["n_base_kept"] - 1)
        self.assertEqual(rep["rows_any_column_changed"], 1)
        self.assertAlmostEqual(rep["max_abs_diff_overall"], 5.0)


if __name__ == "__main__":
    unittest.main()
