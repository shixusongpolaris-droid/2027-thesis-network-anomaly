#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""120B §二.1 temporal-index revision regressions (no GRU/model).

Run:
    .venv/bin/python -B tests/p2/test_m4b_nograph_temporal_120b.py -v

Covers:
  * synthetic reproduction of the original non-target ``n_context`` negative
    bug and the corrected target-only graph-context derivation;
  * real revised-index nonnegativity and conservation (target + non-target);
  * non-target first/recurrent totals 51,797 / 931,320 (sum 983,117);
  * 301/301 target windows unchanged vs the frozen original index;
  * audit_120/index_comparison.csv expected corrected values;
  * cold-start / expiry / gap 60-61 / full-vs-truncated replay values unchanged;
  * reset and empty-window semantics;
  * REPLAY/INDEX checks updated and original checks preserved.

No GRU/G1/GAT is trained or evaluated; passing tests prove count/state semantics
and parity only, not any model benefit.  The full evidence (including original
run 261/261 checksum verification and byte-hash parity of all data outputs) is
written by temporal/verify_revision_120b.py and saved as JSON.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / "results/p2/m4b_nograph_120b_20261231_1045"
ORIG = ROOT / "results/p2/m4b_nograph_20261231_0930"
REV_TEMPORAL = REV / "temporal"
ORIG_TEMPORAL = ORIG / "temporal"
REV_INDEX = REV / "temporal_index.csv"
ORIG_INDEX = ORIG / "temporal_index.csv"
AUDIT_120 = ROOT / "results/audit_120/index_comparison.csv"

REV_INDEX_SHA256 = "402dc4c4cee2d6dfb9794c7ba7bd34535feea301ed7e7b1b7798a4a2c438269a"
ORIG_INDEX_SHA256 = "5eec87e8e878efacb37f89dc0d1f805f6119db7ac4a115f56dc1d244e5704c4f"

CORRECTED_COLS = ["n_context_first_in_segment", "n_context_recurrent_in_segment"]
ADDED_COLS = ["non_target_first", "non_target_recurrent"]
COUNT_COLS = [
    "n_obs",
    "n_source_hosts",
    "n_observed_host_pairs",
    "n_obs_first_in_segment",
    "n_obs_recurrent_in_segment",
    "n_supervised",
    "n_context",
    "n_supervised_first_in_segment",
    "n_supervised_recurrent_in_segment",
    "n_context_first_in_segment",
    "n_context_recurrent_in_segment",
    "non_target_first",
    "non_target_recurrent",
    "n_oof",
    "n_oof_first_in_segment",
    "n_oof_expired",
    "n_oof_valid",
]
PARITY_FILES = [
    "temporal/host_window_pairs.csv",
    "temporal/target_host_replay.csv",
    "temporal/target_window_replay.csv",
    "temporal/replay_window_log.csv",
    "temporal/cold_start_by_fold_class.csv",
    "temporal/cold_start_by_fold_class_activity.csv",
    "temporal/cold_start_by_activity.csv",
    "temporal/bruteforce_by_fold_activity.csv",
    "temporal/gap_buckets_by_fold_class.csv",
    "temporal/gap_buckets_long.csv",
    "temporal/gap_boundary_60_61.csv",
    "temporal/segment_summary.csv",
    "temporal/host_key_validation.json",
    "temporal/host_key_target_appearances.csv",
    "temporal/local_index_instability_examples.csv",
]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# The revised builder's pure helper and the revised replay module (state API).
B = _load(REV_TEMPORAL / "build_temporal_index.py", "m4b_nograph_120b_build_index")
R = _load(REV_TEMPORAL / "replay_last_seen.py", "m4b_nograph_120b_replay_last_seen")
LastSeenMemory = R.LastSeenMemory
EXPIRY = 60


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def json_equal(a: Any, b: Any) -> bool:
    """Equality that treats NaN == NaN (JSON summaries contain NaN shares)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def synthetic_windows() -> pd.DataFrame:
    """Four-window synthetic segment with non-target first observations and a target.

    Reproduces the original bug: non-target windows have n_context=0 but
    n_obs_first_in_segment>0, so the old formula produced negative
    n_context_recurrent_in_segment.  Counts conserve in the revised helper.
    """
    return pd.DataFrame(
        [
            # non-target, all hosts first in segment
            {
                "window_key": "s|t0", "is_target": False, "n_obs": 5, "n_source_hosts": 5, "n_observed_host_pairs": 5,
                "n_obs_first_in_segment": 5, "n_obs_recurrent_in_segment": 0,
                "n_supervised": 0, "n_context": 0, "n_supervised_first_in_segment": 0, "n_supervised_recurrent_in_segment": 0,
                "n_oof": 0, "n_oof_first_in_segment": 0, "n_oof_expired": 0, "n_oof_valid": 0,
            },
            # non-target, 2 new hosts + 5 repeats
            {
                "window_key": "s|t1", "is_target": False, "n_obs": 7, "n_source_hosts": 3, "n_observed_host_pairs": 3,
                "n_obs_first_in_segment": 2, "n_obs_recurrent_in_segment": 5,
                "n_supervised": 0, "n_context": 0, "n_supervised_first_in_segment": 0, "n_supervised_recurrent_in_segment": 0,
                "n_oof": 0, "n_oof_first_in_segment": 0, "n_oof_expired": 0, "n_oof_valid": 0,
            },
            # empty non-target window
            {
                "window_key": "s|t2", "is_target": False, "n_obs": 0, "n_source_hosts": 0, "n_observed_host_pairs": 0,
                "n_obs_first_in_segment": 0, "n_obs_recurrent_in_segment": 0,
                "n_supervised": 0, "n_context": 0, "n_supervised_first_in_segment": 0, "n_supervised_recurrent_in_segment": 0,
                "n_oof": 0, "n_oof_first_in_segment": 0, "n_oof_expired": 0, "n_oof_valid": 0,
            },
            # target: n_obs 10 = n_supervised 6 + n_context 4; context first 4-3=1, recurrent 3
            {
                "window_key": "s|t3", "is_target": True, "n_obs": 10, "n_source_hosts": 4, "n_observed_host_pairs": 4,
                "n_obs_first_in_segment": 4, "n_obs_recurrent_in_segment": 6,
                "n_supervised": 6, "n_context": 4, "n_supervised_first_in_segment": 3, "n_supervised_recurrent_in_segment": 3,
                "n_oof": 6, "n_oof_first_in_segment": 3, "n_oof_expired": 0, "n_oof_valid": 3,
            },
        ]
    )


class M4BNoGraphTemporal120BRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rev = pd.read_csv(REV_INDEX)
        cls.orig = pd.read_csv(ORIG_INDEX)
        cls.rev_k = cls.rev.set_index("window_key").sort_index()
        cls.orig_k = cls.orig.set_index("window_key").sort_index()
        cls.target = cls.rev_k["is_target"].astype(bool)
        cls.non_target = ~cls.target
        cls.rev_rs = load_json(REV_TEMPORAL / "replay_summary.json")
        cls.orig_rs = load_json(ORIG_TEMPORAL / "replay_summary.json")
        cls.rev_ic = load_json(REV_TEMPORAL / "index_checks.json")
        cls.orig_ic = load_json(ORIG_TEMPORAL / "index_checks.json")
        cls.rev_rc = load_json(REV_TEMPORAL / "replay_checks.json")
        cls.orig_rc = load_json(ORIG_TEMPORAL / "replay_checks.json")

    # ------------------------------------------------------------------ synthetic
    def test_synthetic_non_target_negative_bug_reproduced_and_fixed(self):
        """Old formula makes non-target recurrent context negative; revised helper fixes it."""
        w = synthetic_windows().set_index("window_key")

        # Original (buggy) formula, applied to every window:
        old_first = w["n_obs_first_in_segment"] - w["n_supervised_first_in_segment"]
        old_recurrent = w["n_context"] - old_first
        old_nt = ~w["is_target"]
        self.assertEqual(int((old_recurrent < 0).sum()), 2, "bug reproduces on 2 non-target windows")
        self.assertEqual(int(old_recurrent[old_nt].sum()), -7, "old non-target recurrent sum is negative")
        self.assertEqual(int(old_first[old_nt].sum()), 7, "old non-target context-first wrongly counts all observations")
        self.assertEqual(int(old_recurrent[w["is_target"]].sum()), 3, "target recurrent was already correct")

        # Revised helper: only target windows compute graph context; no clipping.
        new = B.derive_context_counts(synthetic_windows().reset_index(drop=True))
        self.assertGreaterEqual(int(new[COUNT_COLS].to_numpy().min()), 0)
        self.assertEqual(int(new.loc[new["is_target"], "n_context_first_in_segment"].sum()), 1)
        self.assertEqual(int(new.loc[new["is_target"], "n_context_recurrent_in_segment"].sum()), 3)
        self.assertEqual(int(new.loc[new["is_target"], "n_context_first_in_segment"].sum() + new.loc[new["is_target"], "n_context_recurrent_in_segment"].sum()), 4)
        # target graph-context counts are exactly the old target values (unchanged)
        t = new["is_target"].astype(bool)
        t_arr = t.to_numpy()
        self.assertEqual(old_first.to_numpy()[t_arr].tolist(), new.loc[t, "n_context_first_in_segment"].tolist())
        self.assertEqual(old_recurrent.to_numpy()[t_arr].tolist(), new.loc[t, "n_context_recurrent_in_segment"].tolist())
        # non-target: all graph-context counts 0, separate first/recurrent conserve n_obs
        nt = ~t
        self.assertTrue((new.loc[nt, ["n_context", "n_context_first_in_segment", "n_context_recurrent_in_segment"]] == 0).all().all())
        self.assertEqual(int(new.loc[nt, "non_target_first"].sum()), 7)
        self.assertEqual(int(new.loc[nt, "non_target_recurrent"].sum()), 5)
        self.assertEqual(int(new.loc[nt, "non_target_first"].sum() + new.loc[nt, "non_target_recurrent"].sum()), int(new.loc[nt, "n_obs"].sum()))

    def test_synthetic_conservation_and_nonnegativity(self):
        new = B.derive_context_counts(synthetic_windows().reset_index(drop=True))
        self.assertTrue((new[COUNT_COLS] >= 0).all().all(), "no negative values and no clipping needed")
        t = new["is_target"].astype(bool)
        nt = ~t
        self.assertTrue((new.loc[t, "n_obs"] == new.loc[t, "n_supervised"] + new.loc[t, "n_context"]).all())
        self.assertTrue((new.loc[t, "n_context"] == new.loc[t, "n_context_first_in_segment"] + new.loc[t, "n_context_recurrent_in_segment"]).all())
        self.assertTrue((new.loc[t, "n_supervised"] == new.loc[t, "n_supervised_first_in_segment"] + new.loc[t, "n_supervised_recurrent_in_segment"]).all())
        self.assertTrue((new.loc[t, "n_oof"] == new.loc[t, "n_oof_first_in_segment"] + new.loc[t, "n_oof_expired"] + new.loc[t, "n_oof_valid"]).all())
        self.assertTrue((new.loc[nt, "n_obs"] == new.loc[nt, "non_target_first"] + new.loc[nt, "non_target_recurrent"]).all())
        self.assertTrue((new.loc[t, "non_target_first"] == 0).all() and (new.loc[t, "non_target_recurrent"] == 0).all())
        # helper must not mutate its input
        raw = synthetic_windows()
        before = raw.copy()
        B.derive_context_counts(raw)
        pd.testing.assert_frame_equal(raw, before)

    # ------------------------------------------------------------------ real index
    def test_real_index_grid_and_reset_empty_semantics(self):
        rev = self.rev
        self.assertEqual(rev.shape, (1481, 62))
        self.assertEqual(rev["window_key"].nunique(), 1481)
        self.assertEqual(int(rev["session"].nunique()), 5)
        self.assertEqual(int(rev["segment_id"].nunique()), 12)
        self.assertEqual(int(rev["state_reset_before"].astype(bool).sum()), 12)
        self.assertEqual(int(rev["state_reset_after"].astype(bool).sum()), 12)
        kinds = {str(k): int(v) for k, v in rev["reset_kind"].dropna().value_counts().items()}
        self.assertEqual(kinds, {"run_start": 1, "session_change": 4, "fold_change": 7})
        self.assertEqual(int(self.target.sum()), 301)
        self.assertEqual(int((self.target & self.rev_k["fold"].eq("fold_a")).sum()), 159)
        self.assertEqual(int((self.target & self.rev_k["fold"].eq("fold_b")).sum()), 142)
        self.assertEqual(int(rev["window_role"].astype(str).str.endswith("_observed").sum()), 1179)
        self.assertEqual(int(rev["pre_first_target_observed"].astype(bool).sum()), 517)
        self.assertEqual(int(rev["between_target_observed"].astype(bool).sum()), 11)
        self.assertEqual(int(rev["tail_after_last_target_observed"].astype(bool).sum()), 651)
        self.assertEqual(int(rev["empty_window"].astype(bool).sum()), 1)
        self.assertEqual(int(rev["observed"].astype(bool).sum()), 1480)
        self.assertEqual(int(pd.to_numeric(rev["prior_context_observed_windows"]).sum()), 528)
        self.assertEqual(int(rev["target_position"].eq("first_target").sum()), 12)
        self.assertEqual(int(rev["target_position"].eq("intermediate_target").sum()), 277)
        self.assertEqual(int(rev["target_position"].eq("last_target").sum()), 12)
        self.assertEqual(int(rev["target_position"].eq("single_target").sum()), 0)
        # empty window: Tue 2017-07-04 08:53, first window of a segment; clock advances, no fake obs
        empty = rev.loc[rev["empty_window"].astype(bool)]
        self.assertEqual(len(empty), 1)
        row = empty.iloc[0]
        self.assertEqual(row["window_key"], "Tue|2017-07-04 08:53:00")
        self.assertTrue(bool(row["state_reset_before"]))
        self.assertEqual(int(row["seg_index"]), 0)
        self.assertEqual(int(row["n_obs"]), 0)
        self.assertFalse(bool(row["observed"]))
        for c in ["n_context", "n_context_first_in_segment", "n_context_recurrent_in_segment", "non_target_first", "non_target_recurrent"]:
            self.assertEqual(int(row[c]), 0, c)

    def test_real_index_negative_before_and_zero_after(self):
        orig_nt = ~self.orig_k["is_target"].astype(bool)
        orig_rec = self.orig_k["n_context_recurrent_in_segment"]
        self.assertEqual(int((orig_rec < 0).sum()), 1129)
        self.assertEqual(int(orig_rec[orig_nt].sum()), -51797)
        self.assertEqual(int(orig_rec.min()), -1807)
        self.assertEqual(int(self.orig_k.iloc[0]["n_context_recurrent_in_segment"]), -1579)
        self.assertEqual(str(self.orig_k.index[0]), "FriDDoS|2017-07-07 15:30:00")
        # Revised: every per-window quantity column is nonnegative
        self.assertTrue((self.rev_k[COUNT_COLS] >= 0).all().all())
        self.assertEqual(int((self.rev_k[COUNT_COLS] < 0).sum().sum()), 0)
        self.assertEqual(int((self.rev_k.loc[self.non_target, COUNT_COLS] < 0).any(axis=1).sum()), 0)
        self.assertEqual(int((self.rev_k.loc[self.target, COUNT_COLS] < 0).any(axis=1).sum()), 0)

    def test_real_target_conservation(self):
        t = self.rev_k.loc[self.target]
        self.assertEqual(len(t), 301)
        self.assertTrue((t["n_obs"] == t["n_supervised"] + t["n_context"]).all())
        self.assertTrue((t["n_context"] == t["n_context_first_in_segment"] + t["n_context_recurrent_in_segment"]).all())
        self.assertTrue((t["n_supervised"] == t["n_supervised_first_in_segment"] + t["n_supervised_recurrent_in_segment"]).all())
        self.assertTrue((t["n_oof"] == t["n_oof_first_in_segment"] + t["n_oof_expired"] + t["n_oof_valid"]).all())
        self.assertTrue((t["n_oof"] == t["n_supervised"]).all())
        self.assertEqual(int(t["n_obs"].sum()), 837374)
        self.assertEqual(int(t["n_supervised"].sum()), 704192)
        self.assertEqual(int(t["n_context"].sum()), 133182)
        self.assertEqual(int(t["n_context_first_in_segment"].sum()), 775)
        self.assertEqual(int(t["n_context_recurrent_in_segment"].sum()), 132407)
        self.assertEqual(int(t["n_context_first_in_segment"].sum() + t["n_context_recurrent_in_segment"].sum()), 133182)
        self.assertEqual(int(t["n_oof_first_in_segment"].sum()), 16630)
        self.assertEqual(int(t["n_oof_expired"].sum()), 1510)
        self.assertEqual(int(t["n_oof_valid"].sum()), 686052)
        self.assertTrue((t["non_target_first"] == 0).all())
        self.assertTrue((t["non_target_recurrent"] == 0).all())

    def test_real_non_target_conservation(self):
        nt = self.rev_k.loc[self.non_target]
        self.assertEqual(len(nt), 1180)  # 1,179 observed + 1 empty
        self.assertTrue((nt["n_obs"] == nt["non_target_first"] + nt["non_target_recurrent"]).all())
        self.assertTrue((nt["n_obs"] == nt["n_obs_first_in_segment"] + nt["n_obs_recurrent_in_segment"]).all())
        self.assertTrue((nt["non_target_first"] == nt["n_obs_first_in_segment"]).all())
        self.assertTrue((nt["non_target_recurrent"] == nt["n_obs_recurrent_in_segment"]).all())
        self.assertEqual(int(nt["non_target_first"].sum()), 51797)
        self.assertEqual(int(nt["non_target_recurrent"].sum()), 931320)
        self.assertEqual(int(nt["non_target_first"].sum() + nt["non_target_recurrent"].sum()), 983117)
        self.assertEqual(int(nt["n_obs"].sum()), 983117)
        # graph-context meaning preserved: non-target windows have zero graph context
        for c in ["n_context", "n_context_first_in_segment", "n_context_recurrent_in_segment"]:
            self.assertEqual(int(nt[c].sum()), 0, c)
        self.assertTrue((nt[["n_context", "n_context_first_in_segment", "n_context_recurrent_in_segment"]] == 0).all().all())
        self.assertTrue((nt["n_supervised"] == 0).all())
        self.assertTrue((nt["n_oof"] == 0).all())

    def test_target_rows_unchanged_vs_original(self):
        self.assertTrue(self.orig_k.index.equals(self.rev_k.index))
        self.assertEqual(list(self.rev.columns[:60]), list(self.orig.columns))
        self.assertEqual(list(self.rev.columns[60:]), ADDED_COLS)
        o = self.orig_k.loc[self.target, [c for c in self.orig.columns if c != "window_key"]]
        r = self.rev_k.loc[self.target, [c for c in self.orig.columns if c != "window_key"]]
        for c in o.columns:
            self.assertEqual(o[c].astype(object).where(o[c].notna(), None).tolist(), r[c].astype(object).where(r[c].notna(), None).tolist(), f"target column changed: {c}")
        self.assertEqual(o["n_context_first_in_segment"].tolist(), r["n_context_first_in_segment"].tolist())
        self.assertEqual(o["n_context_recurrent_in_segment"].tolist(), r["n_context_recurrent_in_segment"].tolist())
        # all 301 target rows match on all 60 original columns
        matched = 0
        for wk in o.index:
            if all(
                (pd.isna(self.orig_k.at[wk, c]) and pd.isna(self.rev_k.at[wk, c]))
                or self.orig_k.at[wk, c] == self.rev_k.at[wk, c]
                for c in self.orig.columns
                if c != "window_key"
            ):
                matched += 1
        self.assertEqual(matched, 301)

    def test_non_target_other_columns_unchanged(self):
        other = [c for c in self.orig.columns if c != "window_key" and c not in CORRECTED_COLS]
        o = self.orig_k.loc[self.non_target, other]
        r = self.rev_k.loc[self.non_target, other]
        for c in other:
            self.assertEqual(o[c].astype(object).where(o[c].notna(), None).tolist(), r[c].astype(object).where(r[c].notna(), None).tolist(), f"non-target column changed: {c}")
        self.assertEqual(len(other), 57)
        # the only changed existing cells are the two context columns on exactly the 1,129 old-negative rows
        old_neg = self.orig_k.loc[self.non_target, "n_context_recurrent_in_segment"] < 0
        self.assertEqual(int(old_neg.sum()), 1129)
        r_nt = self.rev_k.loc[self.non_target]
        old_nt = self.orig_k.loc[self.non_target]
        changed = (r_nt[CORRECTED_COLS].values != old_nt[CORRECTED_COLS].values).any(axis=1)
        self.assertEqual(int(changed.sum()), 1129)
        self.assertTrue(np.array_equal(changed, old_neg.values))
        self.assertEqual(int((r_nt[CORRECTED_COLS].values != old_nt[CORRECTED_COLS].values).sum()), 2258)
        self.assertTrue((r_nt.loc[changed, CORRECTED_COLS] == 0).all().all())

    def test_audit_120_expected_corrected_values_match(self):
        audit = pd.read_csv(AUDIT_120).set_index("window_key").sort_index()
        self.assertEqual(len(audit), 1481)
        self.assertTrue(audit.index.equals(self.rev_k.index))
        fields = ["is_target", "n_obs", "n_context", "n_context_first_in_segment", "n_context_recurrent_in_segment", "non_target_first", "non_target_recurrent"]
        for c in fields:
            self.assertEqual(audit[c].tolist(), self.rev_k[c].tolist(), f"audit expected mismatch: {c}")
        # audit observed_* columns record the original index values
        self.assertEqual(audit["observed_n_context_first_in_segment"].tolist(), self.orig_k["n_context_first_in_segment"].tolist())
        self.assertEqual(audit["observed_n_context_recurrent_in_segment"].tolist(), self.orig_k["n_context_recurrent_in_segment"].tolist())
        self.assertEqual(int(audit["non_target_first"].sum()), 51797)
        self.assertEqual(int(audit["non_target_recurrent"].sum()), 931320)
        self.assertEqual(int((audit[CORRECTED_COLS + ADDED_COLS] < 0).sum().sum()), 0)

    # ------------------------------------------------------------------ replay / cold / gap
    def test_cold_start_stats_unchanged(self):
        rs = self.rev_rs
        cold = rs["cold_start"]
        self.assertEqual(cold["oof_total"], 704192)
        self.assertEqual(cold["first_seen"], 16630)
        self.assertEqual(cold["history_expired"], 1510)
        self.assertEqual(cold["still_usable_history"], 686052)
        self.assertEqual(cold["no_usable_state"], 18140)
        self.assertEqual(cold["first_seen"] + cold["history_expired"], cold["no_usable_state"])
        self.assertEqual(round(cold["no_usable_state_share_pct"], 2), 2.58)
        self.assertEqual(round(cold["first_seen_share_pct"], 2), 2.36)
        self.assertEqual(round(cold["history_expired_share_pct"], 2), 0.21)
        self.assertEqual(cold["fold_a_cold_start_attack_support"], 0)
        bf = cold["fold_b_bruteforce"]
        self.assertEqual((bf["oof"], bf["first_seen"], bf["expired"], bf["valid"]), (5897, 0, 89, 5808))
        self.assertEqual(bf["ssh_patator"]["oof"], 5897)
        self.assertEqual(bf["ssh_patator"]["expired"], 89)
        self.assertEqual(bf["ftp_patator"]["oof"], 0)
        self.assertEqual(bf["ftp_patator"]["expired"], 0)
        # cold-start block is value-identical to the original run
        self.assertTrue(json_equal(cold, self.orig_rs["cold_start"]))

    def test_gap_60_61_boundary_unchanged(self):
        g = self.rev_rs["gap_buckets"]
        g60, g61 = g["exact_gap_60"], g["exact_gap_61"]
        self.assertEqual((g60["oof_flows"], g60["expired"], g60["valid"]), (26, 0, 26))
        self.assertEqual((g60["target_host_pairs"], g60["all_target_host_pairs_valid"]), (19, True))
        self.assertEqual((g61["oof_flows"], g61["expired"], g61["valid"]), (30, 30, 0))
        self.assertEqual((g61["target_host_pairs"], g61["all_target_host_pairs_expired"]), (23, True))
        self.assertTrue(json_equal(g, self.orig_rs["gap_buckets"]))
        self.assertEqual(sha256_file(REV_TEMPORAL / "gap_boundary_60_61.csv"), sha256_file(ORIG_TEMPORAL / "gap_boundary_60_61.csv"))

    def test_replay_agreement_and_paths_unchanged(self):
        rs = self.rev_rs
        agr = rs["agreement"]
        self.assertEqual(agr["target_windows"], 301)
        self.assertEqual(agr["target_source_host_pairs"], 28932)
        self.assertEqual(agr["oof_flows"], 704192)
        self.assertEqual(agr["target_host_field_mismatches"], 0)
        self.assertEqual(agr["target_window_aggregate_disagreements"], 0)
        self.assertEqual(agr["oof_flow_outcome_mismatches"], 0)
        self.assertTrue(agr["all_target_evaluations_agree"])
        for k in ["oof_first_seen", "oof_expired", "oof_valid", "full_first_seen", "full_expired", "full_valid", "truncated_first_seen", "truncated_expired", "truncated_valid"]:
            self.assertEqual(agr[k], {"oof_first_seen": 16630, "oof_expired": 1510, "oof_valid": 686052, "full_first_seen": 16630, "full_expired": 1510, "full_valid": 686052, "truncated_first_seen": 16630, "truncated_expired": 1510, "truncated_valid": 686052}[k], k)
        full = rs["paths"]["full_grid"]
        trunc = rs["paths"]["truncated_at_last_target"]
        self.assertEqual((full["windows_processed"], full["resets"], full["empty_windows_processed"]), (1481, 12, 1))
        self.assertEqual((full["reads_total"], full["writes_total"], full["writes_from_zero"]), (111910, 111910, 37291))
        self.assertEqual((trunc["windows_processed"], trunc["resets"], trunc["empty_windows_processed"]), (830, 12, 1))
        self.assertEqual((trunc["reads_total"], trunc["writes_total"], trunc["writes_from_zero"]), (65972, 65972, 23563))
        self.assertEqual((trunc["skipped_tail_windows"], trunc["skipped_tail_observations"], trunc["skipped_tail_writes"]), (651, 500147, 45938))
        self.assertTrue(json_equal(rs["agreement"], self.orig_rs["agreement"]))
        self.assertTrue(json_equal(rs["paths"], self.orig_rs["paths"]))
        self.assertTrue(json_equal(rs["semantics"], self.orig_rs["semantics"]))
        self.assertTrue(json_equal(rs["recommendation"], self.orig_rs["recommendation"]))

    def test_replay_data_outputs_identical_to_original(self):
        for rel in PARITY_FILES:
            self.assertEqual(sha256_file(REV / rel), sha256_file(ORIG / rel), f"data output changed: {rel}")

    def test_checks_updated_and_original_checks_preserved(self):
        # index checks: 67 original all preserved, 28 added; all revised checks pass
        self.assertEqual(len(self.orig_ic), 67)
        self.assertEqual(len(self.rev_ic), 95)
        orig_by = {c["check"]: c for c in self.orig_ic}
        rev_by = {c["check"]: c for c in self.rev_ic}
        self.assertTrue(set(orig_by).issubset(rev_by))
        for name, rec in orig_by.items():
            self.assertEqual(orig_by[name], rev_by[name], f"original index check changed: {name}")
        self.assertTrue(all(c["pass"] for c in self.rev_ic))
        self.assertEqual(len(set(rev_by) - set(orig_by)), 28)
        # replay checks: 97 original all preserved, 6 added; all revised checks pass
        self.assertEqual(len(self.orig_rc), 97)
        self.assertEqual(len(self.rev_rc), 103)
        orig_by = {c["check"]: c for c in self.orig_rc}
        rev_by = {c["check"]: c for c in self.rev_rc}
        self.assertTrue(set(orig_by).issubset(rev_by))
        for name, rec in orig_by.items():
            self.assertEqual(orig_by[name], rev_by[name], f"original replay check changed: {name}")
        self.assertTrue(all(c["pass"] for c in self.rev_rc))
        added = set(rev_by) - set(orig_by)
        self.assertEqual(len(added), 6)
        self.assertEqual(
            added,
            {
                "index_count_columns_nonnegative_cells",
                "index_non_target_context_first_sum",
                "index_non_target_context_recurrent_sum",
                "index_non_target_first_sum",
                "index_non_target_recurrent_sum",
                "index_target_context_first_plus_recurrent_sum",
            },
        )

    def test_original_run_index_frozen(self):
        self.assertEqual(sha256_file(ORIG_INDEX), ORIG_INDEX_SHA256)
        self.assertEqual(sha256_file(REV_INDEX), REV_INDEX_SHA256)
        # original run checksum manifest still has 261 entries (full 261/261 verified by the evidence script)
        lines = [ln for ln in (ORIG / "checksums.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 261)

    # ------------------------------------------------------------------ revised replay module state semantics
    def test_rev_last_seen_memory_gap_reset_empty(self):
        """Exercise the REV replay module: gap 60 valid, 61 expired, reset, empty clock."""
        mem = LastSeenMemory(expiry_windows=EXPIRY)
        mem.reset("run_start")
        mem.begin_window(0)
        mem.read(["A"], 0)
        mem.update_window(0, ["A"])
        for t in range(1, 61):
            mem.begin_window(t)
            mem.read([], t)  # empty windows advance the clock only
        r60 = mem.read(["A"], 60)
        self.assertTrue(bool(r60["history"][0]) and bool(r60["valid"][0]) and not bool(r60["expired"][0]))
        self.assertEqual(int(r60["gap"][0]), 60)
        mem.update_window(60, ["A"])
        # gap 61: read at 61 after write at 0 is expired
        mem61 = LastSeenMemory(expiry_windows=EXPIRY)
        mem61.begin_window(0)
        mem61.read(["A"], 0)
        mem61.update_window(0, ["A"])
        for t in range(1, 62):
            mem61.begin_window(t)
            if t == 61:
                r61 = mem61.read(["A"], 61)
            else:
                mem61.read([], t)
        self.assertTrue(bool(r61["history"][0]) and bool(r61["expired"][0]) and not bool(r61["valid"][0]))
        self.assertEqual(int(r61["gap"][0]), 61)
        self.assertEqual(float(r61["state"][0]), 0.0)
        # reset at a segment start clears the host clock
        mem61.reset("session_change")
        mem61.begin_window(0)
        r_after = mem61.read(["A"], 0)
        self.assertFalse(bool(r_after["history"][0]))
        # empty window: opening with no read/write advances the clock without fake hosts
        m = LastSeenMemory(expiry_windows=EXPIRY)
        m.begin_window(0)
        m.read([], 0)
        m.begin_window(1)
        m.read(["A"], 1)
        self.assertFalse(bool(m.read(["A"], 1)["history"][0]))
        self.assertEqual(m._last_seen, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
