"""P2 time precision / within-minute start sensitivity tests (docs/109 issue 2).

Run from repo root:
  .venv/bin/python -B -m unittest tests.p2.test_time_precision -v
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import time_precision as tp  # noqa: E402
from scripts.p2.time_precision import (  # noqa: E402
    AUDIT_BASELINE_ELIGIBLE,
    AUDIT_BASELINE_TABLE,
    EXPECTED_OFFSETS_US,
    EXPECTED_RAW_SCAN,
    EXPECTED_VARIANTS,
    assumption_statement,
    build_epoch_info,
    compute_availability_sensitivity,
    compute_availability_with_offset,
    compute_variant_frame,
    cutoff_inclusive,
    load_config,
    offset_microseconds,
    prepare_observation_frame,
    validate_config,
)

RAW_OBS_MODULE = ROOT / "scripts/p2/raw_observations.py"
SEC = 1_000_000
T0 = pd.Timestamp("2017-07-04 09:19:00")


class TestAvailabilityBoundaries(unittest.TestCase):
    """Exact boundary table: duration 0, 1us, 60s, 60s+1us x offsets 0/30s/59.999999s."""

    durations_us = [0, 1, 60 * SEC, 60 * SEC + 1]
    expected_avail_offsets = {
        0: [0, 0, 0, 1],
        30 * SEC: [0, 0, 1, 1],
        60 * SEC - 1: [0, 0, 1, 1],
    }

    def _calc(self, offset_us, durations=None):
        durations = self.durations_us if durations is None else durations
        starts = pd.Series([T0] * len(durations))
        return compute_availability_with_offset(starts, pd.Series(durations, dtype="float64"), offset_us)

    def test_exact_boundary_table(self):
        for offset_us in (0, 30 * SEC, 60 * SEC - 1):
            res = self._calc(offset_us)
            got = ((res["avail_window"] - T0) / pd.Timedelta(minutes=1)).astype(int).tolist()
            self.assertEqual(got, self.expected_avail_offsets[offset_us],
                             f"offset {offset_us} us boundary table mismatch: {got}")
            # Start window always stays the recorded minute.
            self.assertTrue((res["flow_start_window"] == T0).all())
            self.assertTrue((res["avail_window"] >= res["flow_start_window"]).all())

    def test_flow_end_formula_and_start_window(self):
        for offset_us in (0, 30 * SEC, 60 * SEC - 1):
            res = self._calc(offset_us)
            expected_end = [T0 + pd.Timedelta(microseconds=offset_us + d) for d in self.durations_us]
            self.assertEqual([pd.Timestamp(x) for x in res["flow_end"]],
                             [pd.Timestamp(x) for x in expected_end])
            self.assertTrue((res["flow_start_window"] == T0).all())

    def test_cutoff_inclusive_rules(self):
        # flow_end exactly at wall-clock minute boundary is visible in the preceding window
        # (its cutoff equals flow_end; inclusion uses <=).
        self.assertTrue(cutoff_inclusive("2017-07-04 09:20:00", T0))
        self.assertTrue(cutoff_inclusive("2017-07-04 09:19:59.999999", T0))
        self.assertFalse(cutoff_inclusive("2017-07-04 09:20:00.000001", T0))
        # offset 0, duration 60s: flow_end == cutoff of start window -> start window.
        r = self._calc(0, [60 * SEC]).iloc[0]
        self.assertEqual(pd.Timestamp(r["flow_end"]), T0 + pd.Timedelta(minutes=1))
        self.assertEqual(pd.Timestamp(r["avail_window"]), T0)
        # offset 0, duration 60s+1us: one microsecond past cutoff -> next window.
        r = self._calc(0, [60 * SEC + 1]).iloc[0]
        self.assertEqual(pd.Timestamp(r["avail_window"]), T0 + pd.Timedelta(minutes=1))
        # offset 30s, duration 30s: flow_end == start+60s == cutoff -> start window.
        r = self._calc(30 * SEC, [30 * SEC]).iloc[0]
        self.assertEqual(pd.Timestamp(r["flow_end"]), T0 + pd.Timedelta(minutes=1))
        self.assertEqual(pd.Timestamp(r["avail_window"]), T0)
        # offset 30s, duration 30s+1us -> next window.
        r = self._calc(30 * SEC, [30 * SEC + 1]).iloc[0]
        self.assertEqual(pd.Timestamp(r["avail_window"]), T0 + pd.Timedelta(minutes=1))
        # offset 60s-1us, duration 1us: flow_end == start+60s == cutoff -> start window.
        r = self._calc(60 * SEC - 1, [1]).iloc[0]
        self.assertEqual(pd.Timestamp(r["flow_end"]), T0 + pd.Timedelta(minutes=1))
        self.assertEqual(pd.Timestamp(r["avail_window"]), T0)
        # offset 60s-1us, duration 2us -> one microsecond past cutoff -> next window.
        r = self._calc(60 * SEC - 1, [2]).iloc[0]
        self.assertEqual(pd.Timestamp(r["avail_window"]), T0 + pd.Timedelta(minutes=1))
        # negative duration sentinel is clipped to 0 and stays in the start window.
        r = self._calc(60 * SEC - 1, [-1]).iloc[0]
        self.assertEqual(pd.Timestamp(r["flow_end"]), T0 + pd.Timedelta(microseconds=60 * SEC - 1))
        self.assertEqual(pd.Timestamp(r["avail_window"]), T0)

    def test_start_window_never_moves(self):
        # 09:20:00 recorded start + 59.999999s is still floor-minute 09:20.
        start = pd.Timestamp("2017-07-04 09:20:00")
        for offset_us in (0, 30 * SEC, 60 * SEC - 1):
            res = compute_availability_with_offset(pd.Series([start]), pd.Series([0.0]), offset_us)
            self.assertEqual(pd.Timestamp(res["flow_start_window"].iloc[0]), start)
            self.assertEqual(pd.Timestamp(res["avail_window"].iloc[0]), start)

    def test_invalid_offsets_raise(self):
        for bad in (-1, 60 * SEC, 60 * SEC + 1):
            with self.assertRaises(ValueError):
                compute_availability_with_offset(pd.Series([T0]), pd.Series([0.0]), bad)


class TestProtocolConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_pre_registered_offsets_and_variants(self):
        validate_config(self.cfg)
        self.assertEqual(list(EXPECTED_OFFSETS_US), ["minute_start", "minute_mid", "minute_end"])
        self.assertEqual(offset_microseconds(self.cfg, "minute_start"), 0)
        self.assertEqual(offset_microseconds(self.cfg, "minute_mid"), 30 * SEC)
        self.assertEqual(offset_microseconds(self.cfg, "minute_end"), 60 * SEC - 1)
        self.assertEqual(offset_microseconds(self.cfg, "minute_end"), 59_999_999)
        self.assertEqual(offset_microseconds(self.cfg, "minute_end") + 1, 60 * SEC)
        self.assertEqual(EXPECTED_VARIANTS, ["minute_start", "minute_mid", "minute_end"])
        ta = self.cfg["time_assumptions"]
        self.assertFalse(ta["minute_start"]["is_observation"])
        self.assertTrue(ta["minute_start"]["simulation"])
        self.assertFalse(ta["minute_start"]["conditional"])
        self.assertFalse(ta["minute_mid"]["conditional"])
        self.assertTrue(ta["minute_end"]["conditional"])
        self.assertTrue(ta["minute_end"]["requires_assumption"])
        self.assertEqual(self.cfg["raw_timestamp"]["can_recover_exact_seconds"], False)
        self.assertEqual(self.cfg["raw_timestamp"]["expected_seconds_nonzero"], 0)

    def test_tampered_pre_registration_is_rejected(self):
        bad = copy.deepcopy(self.cfg)
        bad["time_assumptions"]["minute_mid"]["offset_us"] = 31 * SEC
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = copy.deepcopy(self.cfg)
        bad["time_assumptions"]["minute_end"]["conditional"] = False
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = copy.deepcopy(self.cfg)
        bad["raw_timestamp"]["can_recover_exact_seconds"] = True
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = copy.deepcopy(self.cfg)
        bad["strict_comparison"]["reference"] = "minute_mid"
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_assumption_statement_has_required_caveats(self):
        st = assumption_statement(self.cfg)
        self.assertIs(st["seconds_recoverable"], False)
        self.assertIn("cannot confirm", st["rounding_rule"])
        self.assertIn("floored, rounded, or dropped", st["rounding_rule"])
        self.assertIn("schedule-supported", st["clock_correction"])
        self.assertIn("not packet-verified", st["clock_correction"])
        self.assertIn("simulation", st["minute_start"].lower())
        self.assertIn("earliest-start", st["minute_start"].lower())
        self.assertIn("conditional", st["minute_end"].lower())
        self.assertIn("conditional upper bound", st["minute_end"].lower())
        self.assertIn("Public data cannot establish real second-level availability", st["public_data_claim"])
        self.assertIn("VM/P1 exact-timestamp chain", st["true_latency_evidence"])
        self.assertIn("15.122", st["true_latency_evidence"])
        self.assertIn("1,490.76", st["true_latency_evidence"])
        # Every variant explicitly disclaims being an observation / real availability.
        for name in EXPECTED_VARIANTS:
            self.assertFalse(st["variants"][name]["is_observation"], name)
            self.assertTrue(st["variants"][name]["simulation"], name)
            self.assertIn("Not real second-level availability", st["variants"][name]["claim_limit"])
        self.assertTrue(st["variants"]["minute_end"]["conditional"])
        self.assertFalse(st["variants"]["minute_start"]["conditional"])
        self.assertIn("cannot establish real second-level availability",
                      " ".join(st["limitations"]))

    def test_deterministic_helpers(self):
        starts = pd.Series([T0, T0, T0, T0])
        durs = pd.Series([0.0, 1.0, 60 * SEC, 60 * SEC + 1])
        a = compute_availability_with_offset(starts, durs, 60 * SEC - 1)
        b = compute_availability_with_offset(starts, durs, 60 * SEC - 1)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(json.dumps(assumption_statement(self.cfg), sort_keys=True, ensure_ascii=False),
                         json.dumps(assumption_statement(self.cfg), sort_keys=True, ensure_ascii=False))
        self.assertEqual(json.dumps(assumption_statement(self.cfg), sort_keys=True, default=str),
                         json.dumps(assumption_statement(load_config()), sort_keys=True, default=str))


class TestRawTimestampPrecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.scan = tp.scan_raw_timestamp_precision(cls.cfg)
        cls.agg = cls.scan["aggregate"]

    def test_all_valid_timestamps_seconds_zero(self):
        self.assertTrue(self.scan["checks"]["all_ok"], self.scan["checks"])
        self.assertEqual(self.agg["nonblank_rows"], EXPECTED_RAW_SCAN["nonblank_rows"])
        self.assertEqual(self.agg["minute_format_rows"], EXPECTED_RAW_SCAN["nonblank_rows"])
        self.assertEqual(self.agg["seconds_format_rows"], 0)
        self.assertEqual(self.agg["other_format_rows"], 0)
        self.assertEqual(self.agg["parsed_seconds_nonzero"], 0)
        self.assertEqual(self.agg["parsed_microseconds_nonzero"], 0)
        self.assertEqual(self.agg["nonblank_rows_empty_timestamp"], 0)
        self.assertTrue(self.agg["all_unique_timestamps_match_minute_pattern"])
        for fn, st in self.scan["files"].items():
            self.assertEqual(st["parsed_seconds_nonzero"], 0, fn)
            self.assertEqual(st["parsed_microseconds_nonzero"], 0, fn)
            self.assertEqual(st["corrected_seconds_nonzero"], 0, fn)
            self.assertEqual(st["corrected_microseconds_nonzero"], 0, fn)
            self.assertTrue(st["corrected_minute_aligned"], fn)
            self.assertEqual(st["nonblank_rows_empty_timestamp"], 0, fn)

    def test_blank_rows_have_nat_timestamp(self):
        self.assertEqual(self.agg["blank_rows"], EXPECTED_RAW_SCAN["blank_rows"])
        self.assertEqual(self.agg["blank_rows_with_timestamp"], 0)
        self.assertTrue(self.agg["blank_timestamp_parses_to_nat"])
        # Empty timestamp string parses to NaT; blank rows are all in ThuAM.
        self.assertTrue(bool(pd.isna(pd.to_datetime(pd.Series([""]), format="mixed")).all()))
        for fn, st in self.scan["files"].items():
            self.assertEqual(st["blank_rows_with_timestamp"], 0, fn)
            if fn.startswith("Thursday-WorkingHours-Morning-WebAttacks"):
                self.assertEqual(st["blank_rows"], 288602)
                self.assertEqual(st["nonblank_rows"], 170366)
            else:
                self.assertEqual(st["blank_rows"], 0, fn)

    def test_per_file_counts_and_unique_minutes(self):
        expected = {
            "Tuesday-WorkingHours.pcap_ISCX.csv": (445909, 0, 488),
            "Wednesday-workingHours.pcap_ISCX.csv": (692703, 0, 509),
            "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": (170366, 288602, 241),
            "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": (286467, 0, 150),
            "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": (225745, 0, 93),
        }
        self.assertEqual(set(self.scan["files"]), set(expected))
        for fn, (nonblank, blank, uniq) in expected.items():
            st = self.scan["files"][fn]
            self.assertEqual(st["nonblank_rows"], nonblank, fn)
            self.assertEqual(st["blank_rows"], blank, fn)
            self.assertEqual(st["unique_timestamps"], uniq, fn)
            self.assertEqual(st["minute_format_rows"], nonblank, fn)
        self.assertEqual(self.agg["unique_timestamps"], 1481)
        self.assertEqual(sum(v[2] for v in expected.values()), 1481)

    def test_no_exact_seconds_recoverable_and_no_naive_claim(self):
        self.assertFalse(self.agg["exact_seconds_recoverable"])
        self.assertIn("unknown", self.agg["rounding_rule"])
        self.assertIn("cannot confirm whether true start seconds were floored, rounded, or dropped",
                      self.scan["conclusion"])
        self.assertIn("cannot establish real second-level availability", self.scan["interpretation"])
        self.assertIn("not evidence that flows", self.scan["interpretation"])
        self.assertTrue(self.scan["checks"]["all_ok"])
        # No raw timestamp string contains a seconds field (minute-only format).
        self.assertFalse(self.agg["any_seconds_or_subsecond_field_in_raw"])


class _SyntheticMixin:
    """Deterministic synthetic flows at a recorded minute 09:20 with mixed durations."""

    durations_us = [0, 1, 1_000, 29_999_999, 30_000_000, 30_000_001,
                    59_999_999, 60_000_000, 60_000_001, 90_000_000, 120_000_000]

    @classmethod
    def make_data(cls):
        windows = pd.date_range(T0, periods=7, freq="1min")  # 09:19..09:25
        splits = ["train", "train", "val", "val", "test", "test", "test"]
        scored = [False, True, True, True, True, True, True]
        epochs = pd.DataFrame({"session": "S", "window_start": windows,
                               "split_epoch": splits, "scored": scored})
        epoch_info = build_epoch_info(epochs)
        n = len(cls.durations_us)
        obs = pd.DataFrame({
            "row_id": np.arange(n, dtype=np.int64),
            "session": "S",
            "record": np.arange(2, 2 + n, dtype=np.int64),
            "flow_start": pd.Timestamp("2017-07-04 09:20:00"),
            "flow_start_window": pd.Timestamp("2017-07-04 09:20:00"),
            "duration_us": np.asarray(cls.durations_us, dtype="float64"),
            "canonical": True,
            "obs_valid": True,
            "context_only": False,
            "scorable": True,
        })
        base = prepare_observation_frame(obs)
        return base, epoch_info, obs


class TestSensitivitySynthetic(unittest.TestCase, _SyntheticMixin):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.base, cls.epoch_info, cls.obs = cls.make_data()

    def test_offsets_shift_some_flows_and_counts_consistent(self):
        self.assertEqual(int(self.base.attrs["flow_start_window_mismatch_with_source"]), 0)
        report, frames, _ = compute_availability_sensitivity(self.base, self.epoch_info, self.cfg)
        self.assertEqual(list(frames), ["minute_start", "minute_mid", "minute_end"])
        # Start window is always the recorded minute, even under minute_end.
        for name, f in frames.items():
            self.assertTrue((f["flow_start_window"] == pd.Timestamp("2017-07-04 09:20:00")).all(), name)
            self.assertTrue((f["shift_minutes"] >= 0).all(), name)
        # Exact synthetic shift counts: mid moves 4 of 11 flows; end moves 8 of 11.
        g_mid = report["variants"]["minute_mid"]["universes"]["canonical_observations"]["groups"]["all"]
        g_end = report["variants"]["minute_end"]["universes"]["canonical_observations"]["groups"]["all"]
        g_start = report["variants"]["minute_start"]["universes"]["canonical_observations"]["groups"]["all"]
        self.assertEqual(g_start["n_flows"], 11)
        self.assertEqual(g_start["n_shifted"], 0)
        self.assertEqual(g_mid["n_shifted"], 4)
        self.assertEqual(g_end["n_shifted"], 8)
        self.assertGreater(g_end["n_shifted"], g_mid["n_shifted"])
        self.assertEqual(g_mid["shift_0"] + g_mid["shift_1"] + g_mid["shift_2plus"], 11)
        self.assertEqual(g_end["shift_0"] + g_end["shift_1"] + g_end["shift_2plus"], 11)
        # Known duration-level expectations.
        # offset 30s: duration 30s exactly stays at start (cutoff inclusive); 30s+1us moves.
        self.assertEqual(pd.Timestamp(frames["minute_mid"]["avail_window"].iloc[4]),
                         pd.Timestamp("2017-07-04 09:20:00"))
        self.assertEqual(pd.Timestamp(frames["minute_mid"]["avail_window"].iloc[5]),
                         pd.Timestamp("2017-07-04 09:21:00"))
        # offset 59.999999s: duration 1us is exactly at next cutoff -> stays at start; 2us moves.
        self.assertEqual(pd.Timestamp(frames["minute_end"]["avail_window"].iloc[1]),
                         pd.Timestamp("2017-07-04 09:20:00"))
        self.assertEqual(pd.Timestamp(frames["minute_end"]["flow_end"].iloc[1]),
                         pd.Timestamp("2017-07-04 09:21:00"))
        # Consistency for every variant / universe / group in the CSV production path.
        for name in EXPECTED_VARIANTS:
            ct = report["variants"][name]["universes"]["scored_old"]["crosstab_start_to_avail"]
            total = ct["total"]
            self.assertEqual(total["avail_train"] + total["avail_val"] + total["avail_test"]
                             + total["avail_pending"], total["total"], name)
            for group in ("all", "train", "val", "test"):
                g = report["variants"][name]["universes"]["scored_old"]["groups"][group]
                self.assertEqual(g["shift_0"] + g["shift_1"] + g["shift_2plus"], g["n_flows"], (name, group))
                self.assertEqual(g["cross_split_online"] + g["pending_online"] + g["strict_eligible"],
                                 g["n_flows"], (name, group))
                self.assertEqual(g["avail_train"] + g["avail_val"] + g["avail_test"]
                                 + g["avail_pending"] + g["avail_unmapped"], g["n_flows"], (name, group))
        # Expected split-crossing counts on the synthetic rows.
        self.assertEqual(report["variants"]["minute_start"]["universes"]["scored_old"]["groups"]["all"]["cross_split_online"], 3)
        self.assertEqual(report["variants"]["minute_mid"]["universes"]["scored_old"]["groups"]["all"]["cross_split_online"], 6)
        self.assertEqual(report["variants"]["minute_end"]["universes"]["scored_old"]["groups"]["all"]["cross_split_online"], 9)
        self.assertEqual(report["variants"]["minute_end"]["universes"]["scored_old"]["groups"]["all"]["strict_eligible"], 2)

    def test_label_free_invariance(self):
        rep0, frames0, _ = compute_availability_sensitivity(self.base, self.epoch_info, self.cfg)
        # Add labels (truth and permuted) to the observation rows; sensitivity must not change.
        obs_lab = self.obs.copy()
        obs_lab["y"] = np.arange(len(obs_lab)) % 5
        obs_lab["label7"] = ["Normal", "Scan", "DoS", "DDoS", "BruteForce", "WebAttack",
                             "Normal", "Scan", "DoS", "DDoS", "BruteForce"][:len(obs_lab)]
        obs_lab["raw_label"] = ["BENIGN"] * len(obs_lab)
        base_lab = prepare_observation_frame(obs_lab)
        rep1, frames1, _ = compute_availability_sensitivity(base_lab, self.epoch_info, self.cfg)
        # Strip label-only columns; all availability frames must be bit-identical.
        for name in EXPECTED_VARIANTS:
            cols = ["row_id", "session", "record", "flow_start", "flow_start_window",
                    "flow_end", "avail_window", "start_split", "avail_split",
                    "pending_online", "cross_split_online", "strict_eligible",
                    "scored_old", "shift_minutes"]
            pd.testing.assert_frame_equal(frames0[name][cols], frames1[name][cols])
        self.assertEqual(json.dumps(rep0["variants"], sort_keys=True, default=str),
                         json.dumps(rep1["variants"], sort_keys=True, default=str))

    def test_deterministic_sensitivity(self):
        rep0, frames0, rows0 = compute_availability_sensitivity(self.base, self.epoch_info, self.cfg)
        rep1, frames1, rows1 = compute_availability_sensitivity(self.base, self.epoch_info, self.cfg)
        self.assertEqual(json.dumps(rep0, sort_keys=True, default=str),
                         json.dumps(rep1, sort_keys=True, default=str))
        for name in EXPECTED_VARIANTS:
            pd.testing.assert_frame_equal(frames0[name], frames1[name])
        self.assertEqual(rows0, rows1)

    def test_minute_start_is_earliest_and_end_never_earlier(self):
        _, frames, _ = compute_availability_sensitivity(self.base, self.epoch_info, self.cfg)
        start = frames["minute_start"]["avail_window"]
        mid = frames["minute_mid"]["avail_window"]
        end = frames["minute_end"]["avail_window"]
        self.assertTrue((mid >= start).all())
        self.assertTrue((end >= mid).all())
        # Exact boundary rows.
        self.assertEqual(pd.Timestamp(start.iloc[0]), T0 + pd.Timedelta(minutes=1))  # 09:20
        self.assertEqual(pd.Timestamp(mid.iloc[0]), T0 + pd.Timedelta(minutes=1))
        self.assertEqual(pd.Timestamp(end.iloc[0]), T0 + pd.Timedelta(minutes=1))
        self.assertEqual(pd.Timestamp(end.iloc[5]), T0 + pd.Timedelta(minutes=2))  # 30s+1us -> 09:21


@unittest.skipUnless(RAW_OBS_MODULE.exists(), "scripts/p2/raw_observations.py not yet available")
class TestRealDataSensitivity(unittest.TestCase):
    """Integration assertions on the real label-free observation layer (canonical set)."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.raw = tp.load_observations(cls.cfg)
        cls.obs = cls.raw["observations"]
        cls.base_all = prepare_observation_frame(cls.obs)
        cls.base = cls.base_all[cls.base_all["obs_valid"]].reset_index(drop=True)
        cls.epoch_info = tp.load_epochs(cls.cfg)
        cls.report, cls.frames, cls.rows = compute_availability_sensitivity(
            cls.base, cls.epoch_info, cls.cfg)

    def test_observation_and_scored_denominators(self):
        self.assertEqual(len(self.obs), 1_821_190)
        self.assertEqual(int(self.base["canonical"].sum()), 1_821_165)
        self.assertEqual(int(self.base["context_only"].sum()), 25)
        scored = self.report["variants"]["minute_start"]["universes"]["scored_old"]["groups"]["all"]
        self.assertEqual(scored["n_flows"], 704_738)
        self.assertEqual(int(self.base.attrs.get("flow_start_window_mismatch_with_source", 0)), 0)
        self.assertTrue((self.base["flow_start_window"] == self.base["flow_start"].dt.floor("min")).all())

    def test_minute_start_reproduces_audit_baseline(self):
        cmp_ = self.report["variants"]["minute_start"]["audit_baseline_comparison"]
        self.assertTrue(cmp_["table_matches_baseline"], cmp_)
        observed = cmp_["observed_start_to_avail_scored_old"]
        self.assertEqual(observed, AUDIT_BASELINE_TABLE)
        self.assertEqual(cmp_["observed_strict_eligible"], AUDIT_BASELINE_ELIGIBLE)
        self.assertEqual(cmp_["strict_eligible_delta"], {"train": 0, "val": 0, "test": 0})
        self.assertEqual(cmp_["observed_total_scored"], 704_738)
        # Cross-split / pending counts under minute_start (canonical full set).
        g = self.report["variants"]["minute_start"]["universes"]["canonical_observations"]["groups"]["all"]
        self.assertEqual(g["cross_split_online"], 1002)
        self.assertEqual(g["pending_online"], 153)

    def test_sensitivity_shifts_flows_and_counts_consistent(self):
        by = self.report["variants"]
        # Exact canonical shift counts (all 1,821,165 canonical observations).
        mid_all = by["minute_mid"]["universes"]["canonical_observations"]["groups"]["all"]
        end_all = by["minute_end"]["universes"]["canonical_observations"]["groups"]["all"]
        self.assertEqual(mid_all["n_shifted"], 205_667)
        self.assertEqual(end_all["n_shifted"], 1_799_080)
        self.assertGreater(mid_all["n_shifted"], 0)
        self.assertGreater(end_all["n_shifted"], mid_all["n_shifted"])
        # Scored-old exact counts.
        mid_s = by["minute_mid"]["universes"]["scored_old"]["groups"]["all"]
        end_s = by["minute_end"]["universes"]["scored_old"]["groups"]["all"]
        self.assertEqual(mid_s["n_shifted"], 102_032)
        self.assertEqual(end_s["n_shifted"], 694_238)
        # Cross/pending grow as the start moves later; test split remains fully eligible
        # (no scored test flow crosses or pends in this data).
        self.assertEqual(mid_all["cross_split_online"], 1_695)
        self.assertEqual(end_all["cross_split_online"], 14_276)
        self.assertEqual(mid_all["pending_online"], 287)
        self.assertEqual(end_all["pending_online"], 2_201)
        for name in EXPECTED_VARIANTS:
            g = by[name]["universes"]["scored_old"]["groups"]
            self.assertEqual(g["all"]["pending_online"], 0, name)
            self.assertEqual(g["test"]["strict_eligible"], 280_401, name)
            self.assertEqual(g["test"]["cross_split_online"], 0, name)
        self.assertLess(by["minute_mid"]["universes"]["scored_old"]["groups"]["train"]["strict_eligible"],
                        by["minute_start"]["universes"]["scored_old"]["groups"]["train"]["strict_eligible"])
        self.assertLess(by["minute_end"]["universes"]["scored_old"]["groups"]["train"]["strict_eligible"],
                        by["minute_mid"]["universes"]["scored_old"]["groups"]["train"]["strict_eligible"])
        self.assertLess(by["minute_end"]["universes"]["scored_old"]["groups"]["val"]["strict_eligible"],
                        by["minute_mid"]["universes"]["scored_old"]["groups"]["val"]["strict_eligible"])
        # Scored crosstab deltas vs audit baseline.
        self.assertEqual(by["minute_mid"]["audit_baseline_comparison"]["strict_eligible_delta"],
                         {"train": -236, "val": -196, "test": 0})
        self.assertEqual(by["minute_end"]["audit_baseline_comparison"]["strict_eligible_delta"],
                         {"train": -7243, "val": -5657, "test": 0})
        # No shift is negative and every histogram/consistency identity holds.
        for name in EXPECTED_VARIANTS:
            for universe in ("all_nonblank_records", "canonical_observations", "scored_old"):
                for group, g in by[name]["universes"][universe]["groups"].items():
                    self.assertEqual(g["shift_negative"], 0, (name, universe, group))
                    self.assertEqual(g["shift_0"] + g["shift_1"] + g["shift_2plus"],
                                     g["n_flows"], (name, universe, group))
                    self.assertEqual(g["cross_split_online"] + g["pending_online"]
                                     + g["strict_eligible"], g["n_flows"], (name, universe, group))
                    self.assertEqual(g["avail_train"] + g["avail_val"] + g["avail_test"]
                                     + g["avail_pending"] + g["avail_unmapped"],
                                     g["n_flows"], (name, universe, group))
            # Duration boundary: with minute_mid, [30s,60s) shifts fully; [60s,90s) does not.
            db = {r["bracket"]: r for r in by[name]["universes"]["canonical_observations"]["duration_brackets"]}
            if name == "minute_mid":
                self.assertEqual(db["[30,60)s"]["n_shifted"], db["[30,60)s"]["n_flows"])
                self.assertEqual(db["[60,90)s"]["n_shifted"], 0)
            if name == "minute_end":
                self.assertEqual(db["[0,1e-06)s"]["n_shifted"], 0)
                self.assertGreater(db["[1e-06,30)s"]["n_shifted"], 0)

    def test_real_label_free_invariance(self):
        # Labels are not columns in base; adding/permuting them must not change sensitivity.
        base = self.base.copy()
        rng = np.random.default_rng(42)
        base["y"] = rng.integers(0, 5, len(base))
        base["label7"] = "Normal"
        base["raw_label"] = "BENIGN"
        frames0 = self.frames
        rep1, frames1, rows1 = compute_availability_sensitivity(base, self.epoch_info, self.cfg)
        cols = ["flow_start_window", "flow_end", "avail_window", "start_split", "avail_split",
                "pending_online", "cross_split_online", "strict_eligible", "shift_minutes"]
        for name in EXPECTED_VARIANTS:
            pd.testing.assert_frame_equal(frames0[name][cols], frames1[name][cols])
        self.assertEqual(json.dumps(self.report["variants"], sort_keys=True, default=str),
                         json.dumps(rep1["variants"], sort_keys=True, default=str))
        self.assertEqual(self.rows, rows1)


if __name__ == "__main__":
    unittest.main()
