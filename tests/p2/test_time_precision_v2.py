"""P2 time precision v2 tests: strict v2 target-window coverage (docs/111).

Run from repo root:
  .venv/bin/python -B -m unittest tests.p2.test_time_precision_v2 -v
or together with v1:
  .venv/bin/python -B -m unittest tests.p2.test_time_precision tests.p2.test_time_precision_v2 -v

The canonical v2 runner sets TIME_PRECISION_V2_OUT to the run directory so these
tests can verify the freshly generated v2 outputs without re-running strict_v2.
Standalone runs auto-detect the latest results/p2/time_precision_v2_* run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import time_precision as tp  # noqa: E402
from scripts.p2 import time_precision_v2 as tv2  # noqa: E402

V2_OUT_ENV = "TIME_PRECISION_V2_OUT"
V1_RUN = ROOT / "results/p2/time_precision_20261230_1134"


def find_v2_out():
    env = os.environ.get(V2_OUT_ENV)
    if env and (Path(env) / "strict_variant_comparison.json").exists():
        return Path(env)
    for cand in sorted(ROOT.glob("results/p2/time_precision_v2_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if (cand / "strict_variant_comparison.json").exists():
            return cand
    return None


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


class TestV2ProtocolConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = tv2.tp.load_config(ROOT / "configs/p2/time_precision_v2.yaml")

    def test_v2_offsets_same_as_v1(self):
        tv2.validate_v2_config(self.cfg)
        v1 = tp.load_config(ROOT / "configs/p2/time_precision.yaml")
        for name in tp.EXPECTED_VARIANTS:
            self.assertEqual(tv2.tp.offset_microseconds(self.cfg, name),
                             tp.offset_microseconds(v1, name), name)
        self.assertEqual(tv2.tp.offset_microseconds(self.cfg, "minute_mid"), 30_000_000)
        self.assertEqual(tv2.tp.offset_microseconds(self.cfg, "minute_end"), 59_999_999)
        self.assertFalse(self.cfg["time_assumptions"]["minute_start"]["is_observation"])
        self.assertTrue(self.cfg["time_assumptions"]["minute_start"]["simulation"])
        self.assertFalse(self.cfg["time_assumptions"]["minute_mid"]["conditional"])
        self.assertTrue(self.cfg["time_assumptions"]["minute_end"]["conditional"])

    def test_expected_target_windows_and_missing_flows_preregistered(self):
        exp = self.cfg["strict_comparison"]["expected"]
        self.assertEqual({k: int(v) for k, v in exp["target_windows_by_split"]["minute_start"].items()},
                         {"train": 144, "val": 49, "test": 110})
        self.assertEqual({k: int(v) for k, v in exp["target_windows_by_split"]["minute_mid"].items()},
                         {"train": 150, "val": 53, "test": 114})
        self.assertEqual({k: int(v) for k, v in exp["target_windows_by_split"]["minute_end"].items()},
                         {"train": 150, "val": 52, "test": 113})
        self.assertEqual(int(exp["v1_missing_flow_count_minute_start"]), 19_348)
        self.assertEqual({k: int(v) for k, v in exp["missing_flow_count"].items()},
                         {"minute_start": 0, "minute_mid": 0, "minute_end": 0})
        self.assertEqual(self.cfg["v1_gap_reference"]["missing_flow_count"], 19_348)
        self.assertEqual({k: int(v) for k, v in self.cfg["v1_gap_reference"]["missing_flows_by_split"].items()},
                         {"train": 517, "val": 18_399, "test": 432})
        self.assertEqual({k: int(v) for k, v in self.cfg["v1_gap_reference"]["existing_graphs_by_split"].items()},
                         {"train": 135, "val": 43, "test": 106})
        self.assertEqual(self.cfg["strict_comparison"]["expected"]["scored_strict_by_split"]["minute_start"],
                         {"train": 201051, "val": 222284, "test": 280401})
        self.assertEqual(self.cfg["strict_comparison"]["expected"]["scored_strict_by_split"]["minute_mid"],
                         {"train": 200815, "val": 222088, "test": 280401})
        self.assertEqual(self.cfg["strict_comparison"]["expected"]["scored_strict_by_split"]["minute_end"],
                         {"train": 193808, "val": 216627, "test": 280401})

    def test_v1_preserved_by_protocol(self):
        self.assertEqual(self.cfg["inputs"]["v1_reference_run"], "results/p2/time_precision_20261230_1134")
        notes = " ".join(self.cfg.get("process_notes", []))
        self.assertIn("preserved", notes)
        self.assertIn("v1", notes)
        self.assertIn("19,348", self.cfg["v1_gap_reference"]["note"])
        self.assertIn("not real second-level availability", self.cfg["time_assumptions"]["minute_end"]["claim_limit"].lower())
        self.assertIn("simulation", self.cfg["time_assumptions"]["minute_start"]["role"].lower())

    def test_tampered_preregistration_rejected(self):
        bad = copy.deepcopy(self.cfg)
        bad["strict_comparison"]["expected"]["target_windows_by_split"]["minute_start"]["train"] = 135
        with self.assertRaises(ValueError):
            tv2.validate_v2_config(bad)
        bad = copy.deepcopy(self.cfg)
        bad["strict_comparison"]["expected"]["v1_missing_flow_count_minute_start"] = 0
        with self.assertRaises(ValueError):
            tv2.validate_v2_config(bad)
        bad = copy.deepcopy(self.cfg)
        bad["strict_comparison"]["expected"]["missing_flow_count"]["minute_mid"] = 1
        with self.assertRaises(ValueError):
            tv2.validate_v2_config(bad)
        bad = copy.deepcopy(self.cfg)
        bad["strict_comparison"]["feature_version"] = "p2_history_fullgrid_strict_v1"
        with self.assertRaises(ValueError):
            tv2.validate_v2_config(bad)


class TestV2CoverageHelpers(unittest.TestCase):
    def test_counts_by_split_and_gzip(self):
        df = pd.DataFrame({"epoch": ["train", "train", "val", "test", "test", "test"]})
        self.assertEqual(tv2._counts_by_split(df), {"train": 2, "val": 1, "test": 3})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv.gz"
            pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_csv(p, index=False, compression="gzip")
            self.assertEqual(tv2._gzip_data_rows(p), 3)

    def test_supervision_diff_extraction(self):
        sup = {"missing": 0, "extra": 0, "duplicate": 0, "cross_partition": 0, "n_supported_nodes": 10}
        d = tv2._supervision_diffs(sup)
        self.assertEqual({k: d[k] for k in ("missing", "extra", "duplicate", "cross_partition")},
                         {"missing": 0, "extra": 0, "duplicate": 0, "cross_partition": 0})
        self.assertEqual(d["n_supported_nodes"], 10)
        d2 = tv2._supervision_diffs({"missing": 1, "extra": 2, "duplicate": 3, "cross_partition": 4})
        self.assertEqual([d2[k] for k in ("missing", "extra", "duplicate", "cross_partition")], [1, 2, 3, 4])
        self.assertEqual(tv2._supervision_diffs({})["missing"], None)

    def test_compare_fit_arrays_equal_and_diff(self):
        a = {
            "temporal": {"mean": np.arange(3.0), "scale": np.ones(3), "median_log1p": np.zeros(3), "n": 5},
            "flow76": {"median": np.ones(4), "mean": np.ones(4), "scale": np.ones(4),
                       "fallback": np.zeros(4, dtype=bool), "missing": np.zeros(4, dtype=np.int64),
                       "n": 5, "missing_total": 0},
            "host": {"mean": np.ones(2), "scale": np.ones(2), "median": np.ones(2), "n": 7},
            "service": {"mean": np.ones(3), "scale": np.ones(3), "median": np.ones(3), "n": 9},
        }
        b = copy.deepcopy(a)
        r = tv2.compare_fit_arrays(a, b)
        self.assertTrue(r["temporal"]["equal"])
        self.assertTrue(r["flow76"]["equal"])
        self.assertTrue(r["host"]["equal"])
        b["temporal"]["mean"][1] = 1.5
        b["host"]["scale"][0] = 2.5
        r = tv2.compare_fit_arrays(a, b)
        self.assertFalse(r["temporal"]["equal"])
        self.assertFalse(r["host"]["equal"])
        self.assertTrue(r["flow76"]["equal"])
        self.assertAlmostEqual(r["temporal"]["fields"]["mean"]["max_abs_diff"], 0.5)
        self.assertAlmostEqual(r["host"]["fields"]["scale"]["max_abs_diff"], 1.5)
        # null handling
        x = {"fold": {"mean": np.array([1.0, np.nan])}}
        y = {"fold": {"mean": np.array([1.0, np.nan])}}
        self.assertTrue(tv2.compare_fit_arrays(x, y, components=("fold",))["fold"]["equal"])

    def test_compare_payloads_identical_and_changed(self):
        base = {
            "row_id": np.arange(4), "session": np.array(["S"] * 4), "record": np.arange(10, 14, dtype=np.int64),
            "split_start": np.array(["train"] * 4), "split_avail": np.array(["train"] * 4),
            "strict_keep": np.array([True, True, False, True]),
            "features": np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan], [5.0, 6.0]], dtype=np.float32),
        }
        same = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base.items()}
        r = tv2.compare_payloads(base, same)
        self.assertTrue(r["features_equal"])
        self.assertTrue(r["strict_keep_equal"])
        self.assertEqual(r["features_max_abs_diff"], 0.0)
        changed = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base.items()}
        changed["features"][0, 0] = 9.5
        r = tv2.compare_payloads(base, changed)
        self.assertFalse(r["features_equal"])
        self.assertAlmostEqual(r["features_max_abs_diff"], 8.5)
        changed = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base.items()}
        changed["strict_keep"][0] = False
        r = tv2.compare_payloads(base, changed)
        self.assertFalse(r["strict_keep_equal"])
        self.assertEqual(r["strict_keep_mismatch"], 1)

    def test_coverage_summary_resolves_v1_gap(self):
        # Synthetic small target set; patch expected constants to keep this unit test small.
        expected = {"train": 2, "val": 2, "test": 1}
        v1_existing = {"train": 1, "val": 1, "test": 1}
        v1_missing = {"train": 1, "val": 1, "test": 0, "total": 2}
        target_rows = [
            {"session": "S", "window_start": "2024-01-01 10:00:00", "epoch": "train", "old_start_scored": True},
            {"session": "S", "window_start": "2024-01-01 10:01:00", "epoch": "train", "old_start_scored": False},
            {"session": "S", "window_start": "2024-01-01 10:02:00", "epoch": "val", "old_start_scored": True},
            {"session": "S", "window_start": "2024-01-01 10:03:00", "epoch": "val", "old_start_scored": False},
            {"session": "S", "window_start": "2024-01-01 10:04:00", "epoch": "test", "old_start_scored": True},
        ]
        graph_rows = [
            {"session": "S", "window_start": "2024-01-01 10:00:00", "epoch": "train", "n_flows": 5, "n_supervised": 3, "n_context": 2, "graph_fingerprint": "a"},
            {"session": "S", "window_start": "2024-01-01 10:01:00", "epoch": "train", "n_flows": 4, "n_supervised": 3, "n_context": 1, "graph_fingerprint": "b"},
            {"session": "S", "window_start": "2024-01-01 10:02:00", "epoch": "val", "n_flows": 3, "n_supervised": 2, "n_context": 1, "graph_fingerprint": "c"},
            {"session": "S", "window_start": "2024-01-01 10:03:00", "epoch": "val", "n_flows": 2, "n_supervised": 2, "n_context": 0, "graph_fingerprint": "d"},
            {"session": "S", "window_start": "2024-01-01 10:04:00", "epoch": "test", "n_flows": 2, "n_supervised": 2, "n_context": 0, "graph_fingerprint": "e"},
        ]
        analysis = {
            "sample_counts": {"scored_strict": {"total": 12}},
            "coverage": {"target_windows_by_split": dict(expected), "missing_flow_count": 0},
            "supervision": {"missing": 0, "extra": 0, "duplicate": 0, "cross_partition": 0, "n_supported_nodes": 12},
        }
        with tempfile.TemporaryDirectory() as d:
            sdir = Path(d)
            pd.DataFrame(target_rows).to_csv(sdir / "target_windows.csv", index=False)
            pd.DataFrame(graph_rows).to_csv(sdir / "target_window_graphs.csv", index=False)
            pd.DataFrame({"session": ["S"] * 12, "record": np.arange(12)}).to_csv(
                sdir / "supervised_nodes.csv.gz", index=False, compression="gzip")
            pd.DataFrame({"session": ["S"] * 12, "record": np.arange(12)}).to_csv(
                sdir / "prediction_key_manifest.csv.gz", index=False, compression="gzip")
            _write_json(sdir / "scoring_graph_alignment.json", {"missing": 0, "extra": 0, "duplicate": 0, "cross_partition": 0})
            with mock.patch.object(tv2, "EXPECTED_TARGET_WINDOWS", {"x": expected}), \
                    mock.patch.object(tv2, "V1_EXISTING_GRAPHS", v1_existing), \
                    mock.patch.object(tv2, "V1_MISSING_FLOWS_BY_VARIANT", {"x": v1_missing}):
                r = tv2.coverage_summary(analysis, sdir, {}, "x")
                self.assertEqual(r["target_window_graphs_by_split"], expected)
                self.assertEqual(r["missing_flow_count_v2"], 0)
                self.assertEqual(r["missing_flow_count_v1_reference"], 2)
                self.assertEqual(r["supervision_diffs"]["missing"], 0)
                self.assertTrue(r["graphs_cover_all_target_windows"])
                self.assertTrue(r["n_supervised_equals_scored_total"])
                self.assertEqual(r["old_start_scored_windows_by_split"], v1_existing)
                self.assertTrue(r["resolved"])
                # Remove one target graph -> coverage must fail.
                pd.DataFrame(graph_rows[:-1]).to_csv(sdir / "target_window_graphs.csv", index=False)
                r2 = tv2.coverage_summary(analysis, sdir, {}, "x")
                self.assertFalse(r2["graphs_cover_all_target_windows"])
                self.assertFalse(r2["graphs_counts_match_expected"])
                self.assertFalse(r2["resolved"])
                # Restore graph, make missing_flow_count nonzero -> resolved false.
                pd.DataFrame(graph_rows).to_csv(sdir / "target_window_graphs.csv", index=False)
                a_bad = copy.deepcopy(analysis)
                a_bad["coverage"]["missing_flow_count"] = 2
                r3 = tv2.coverage_summary(a_bad, sdir, {}, "x")
                self.assertEqual(r3["missing_flow_count_v2"], 2)
                self.assertFalse(r3["resolved"])


class TestV1Preserved(unittest.TestCase):
    def test_v1_1134_checksums_intact(self):
        res = tv2.verify_checksums_dir(V1_RUN)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["n_fail"], 0)
        self.assertGreaterEqual(res["n_ok"], 20)

    def test_v1_code_config_tests_unchanged(self):
        manifest = json.loads((V1_RUN / "manifest.json").read_text(encoding="utf-8"))
        code = manifest.get("code_sha256") or json.loads(
            (V1_RUN / "protocol.json").read_text(encoding="utf-8"))["code_sha256_at_start"]
        for rel in ("scripts/p2/time_precision.py", "configs/p2/time_precision.yaml",
                    "tests/p2/test_time_precision.py", "scripts/p2/build_stream.py",
                    "scripts/p2/graph.py", "configs/p2/features.yaml"):
            if rel in code:
                self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), code[rel], rel)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["training_runs"], 0)


@unittest.skipUnless(find_v2_out() is not None, "no v2 canonical outputs found; run time_precision_v2.py first")
class TestV2CanonicalOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = find_v2_out()
        cls.rep = json.loads((cls.out / "strict_variant_comparison.json").read_text(encoding="utf-8"))
        cls.avail = json.loads((cls.out / "availability_sensitivity.json").read_text(encoding="utf-8"))
        cls.manifest = json.loads((cls.out / "manifest.json").read_text(encoding="utf-8")) \
            if (cls.out / "manifest.json").exists() else None
        cls.v1_avail = json.loads((V1_RUN / "availability_sensitivity.json").read_text(encoding="utf-8"))
        cls.v1_rep = json.loads((V1_RUN / "strict_variant_comparison.json").read_text(encoding="utf-8"))

    def test_status_and_frozen_hashes(self):
        self.assertEqual(self.rep["status"], "ok")
        self.assertTrue(self.rep["cross_checks_all_passed"])
        self.assertTrue(self.rep["v1_reference"]["preserved_checksums"]["ok"])
        hashes = self.rep["strict_v2_code_hashes"]
        self.assertIn("strict_v2_module", hashes)
        self.assertIn("raw_observations_module", hashes)
        self.assertIn("strict_v2_config", hashes)
        hashes_for_test = self.manifest["strict_v2"]["strict_v2_code_hashes"] if self.manifest else hashes
        self.assertIn("strict_v2_module", hashes_for_test)
        per = self.rep["strict_v2_code_hashes_per_variant"]
        for name in tp.EXPECTED_VARIANTS:
            self.assertEqual(per[name], hashes, name)
        if self.manifest:
            self.assertTrue(self.manifest["v1_reference"]["preserved"])
            self.assertEqual(self.manifest["training_runs"], 0)
            self.assertEqual(self.manifest["status"], "ok")

    def test_v2_target_window_coverage_expected(self):
        expected_dropped = {"minute_start": 0, "minute_mid": 0, "minute_end": 2}
        for name in tp.EXPECTED_VARIANTS:
            c = self.rep["variants"][name]["target_coverage"]
            self.assertEqual(c["target_window_graphs_by_split"], tv2.EXPECTED_TARGET_WINDOWS[name], name)
            self.assertEqual(c["expected_target_windows_by_split"], tv2.EXPECTED_TARGET_WINDOWS[name], name)
            self.assertEqual(c["target_windows_csv_by_split"], tv2.EXPECTED_TARGET_WINDOWS[name], name)
            self.assertEqual(c["target_window_graphs_rows"], sum(tv2.EXPECTED_TARGET_WINDOWS[name].values()), name)
            old = c["old_start_scored_windows_by_split"]
            self.assertTrue(c["old_start_consistency"], name)
            self.assertEqual(sum(old.values()) + int(c["old_start_dropped_vs_v1"]),
                             sum(tv2.V1_EXISTING_GRAPHS.values()), name)
            self.assertEqual(int(c["old_start_dropped_vs_v1"]), expected_dropped[name], name)
            if expected_dropped[name] == 0:
                self.assertEqual(old, tv2.V1_EXISTING_GRAPHS, name)
            self.assertEqual(c["new_target_graphs_by_split"],
                             {sp: tv2.EXPECTED_TARGET_WINDOWS[name][sp] - old[sp]
                              for sp in ("train", "val", "test")}, name)

    def test_v2_missing_flows_resolved_and_supervision_aligned(self):
        for name in tp.EXPECTED_VARIANTS:
            c = self.rep["variants"][name]["target_coverage"]
            self.assertEqual(c["missing_flow_count_v2"], 0, name)
            self.assertEqual(c["missing_flow_count_v1_reference"],
                             tv2.V1_MISSING_FLOWS_BY_VARIANT[name]["total"], name)
            self.assertTrue(c["graphs_cover_all_target_windows"], name)
            self.assertEqual(c["supervision_diffs"]["missing"], 0, name)
            self.assertEqual(c["supervision_diffs"]["extra"], 0, name)
            self.assertEqual(c["supervision_diffs"]["duplicate"], 0, name)
            self.assertEqual(c["supervision_diffs"]["cross_partition"], 0, name)
            self.assertTrue(c["supervision_alignment_zero"], name)
            self.assertEqual(c["n_supervised_sum"], c["scored_strict_total"], name)
            self.assertEqual(c["n_supervised_equals_scored_total"], True, name)
            self.assertTrue(c["resolved"], name)
            self.assertEqual(c["supervised_nodes"]["data_rows"], c["scored_strict_total"], name)
            self.assertEqual(c["prediction_manifest"]["data_rows"], c["scored_strict_total"], name)
        self.assertEqual(self.rep["variants"]["minute_start"]["target_coverage"]["missing_flow_count_v1_reference"], 19348)

    def test_v2_sample_counts_match_v1_and_expected(self):
        for name in tp.EXPECTED_VARIANTS:
            got = self.rep["variants"][name]["sample_counts"]["scored_strict"]["by_split"]
            self.assertEqual(got, tv2.EXPECTED_SCORED_STRICT[name], name)
            self.assertEqual(self.avail["variants"][name]["universes"]["scored_old"]["groups"]["all"]["strict_eligible"],
                             sum(tv2.EXPECTED_SCORED_STRICT[name].values()), name)
        self.assertTrue(self.avail["v1_reference_comparison"]["all_unchanged"])

    def test_temporal_flow_history_equal_to_v1(self):
        for name in tp.EXPECTED_VARIANTS:
            x = self.rep["variants"][name]["v1_vs_v2"]
            self.assertTrue(x["temporal_equal_to_v1"], name)
            self.assertTrue(x["flow76_equal_to_v1"], name)
            self.assertEqual(x["temporal"]["fields"]["mean"]["max_abs_diff"], 0.0, name)
            self.assertEqual(x["temporal"]["fields"]["scale"]["max_abs_diff"], 0.0, name)
            self.assertEqual(x["flow76"]["fields"]["mean"]["max_abs_diff"], 0.0, name)
            self.assertEqual(x["flow76"]["fields"]["scale"]["max_abs_diff"], 0.0, name)
            self.assertTrue(x["history_payload_equal_to_v1"], name)
            self.assertEqual(x["history_payload"]["features_max_abs_diff"], 0.0, name)
            self.assertEqual(x["history_payload"]["strict_keep_mismatch"], 0, name)
            self.assertTrue(self.rep["variants"][name]["history_changes_equal_to_v1"], name)

    def test_host_service_refit_reported_and_changed(self):
        changed = 0
        for name in tp.EXPECTED_VARIANTS:
            x = self.rep["variants"][name]["v1_vs_v2"]
            ho, se = x["host"], x["service"]
            self.assertEqual(ho["n_v1"], self.v1_rep["variants"][name]["fit"]["host"]["n"])
            self.assertEqual(se["n_v1"], self.v1_rep["variants"][name]["fit"]["service"]["n"])
            self.assertEqual(ho["n_v2"], self.rep["variants"][name]["fit"]["host"]["n"])
            self.assertEqual(se["n_v2"], self.rep["variants"][name]["fit"]["service"]["n"])
            self.assertIsInstance(ho["max_abs_mean_diff"], (int, float))
            self.assertIsInstance(ho["max_abs_scale_diff"], (int, float))
            self.assertIsInstance(se["max_abs_mean_diff"], (int, float))
            self.assertIsInstance(se["max_abs_scale_diff"], (int, float))
            if ho["n_v2"] != ho["n_v1"] or se["n_v2"] != se["n_v1"]:
                changed += 1
        self.assertGreaterEqual(changed, 1)

    def test_availability_counts_unchanged_vs_v1(self):
        for name in tp.EXPECTED_VARIANTS:
            v2g = self.avail["variants"][name]["universes"]
            v1g = self.v1_avail["variants"][name]["universes"]
            for universe in ("all_nonblank_records", "canonical_observations", "scored_old"):
                for group in ("all", "train", "val", "test"):
                    self.assertEqual(v2g[universe]["groups"][group], v1g[universe]["groups"][group],
                                     (name, universe, group))

    def test_target_artifacts_and_checksums(self):
        for name in tp.EXPECTED_VARIANTS:
            d = self.out / f"strict_{name}"
            for fn in ("strict_analysis.json", "strict_fit_stats.npz", "strict_features.npz",
                       "target_windows.csv", "target_window_graphs.csv", "supervised_nodes.csv.gz",
                       "prediction_key_manifest.csv.gz", "scoring_graph_alignment.json"):
                self.assertTrue((d / fn).exists(), f"{name}/{fn}")
            g = pd.read_csv(d / "target_window_graphs.csv")
            self.assertEqual(int(g["n_supervised"].sum()), sum(tv2.EXPECTED_SCORED_STRICT[name].values()), name)
        self.assertTrue((self.out / "v2_target_coverage.csv").exists())
        self.assertTrue((self.out / "v1_v2_fit_comparison.csv").exists())
        # During the canonical run tests execute before report/manifest/checksums
        # are written; standalone runs after completion verify all of them.
        if (self.out / "report.md").exists():
            self.assertTrue((self.out / "manifest.json").exists())
            chk = tv2.verify_checksums_dir(self.out)
            self.assertTrue(chk["ok"], chk)


if __name__ == "__main__":
    unittest.main()
