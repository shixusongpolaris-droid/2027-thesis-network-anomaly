#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 130 rejection test: a simulated measured failure must exit nonzero.

The inner preflight still runs its genuine checks and passing unit tests; the
test-only flag then forces one measured check false.  This verifies that the
main entry actually rejects a failed measured condition instead of merely
writing a JSON flag.  Run separately from the inner unit-test suite.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# A real measured condition recorded by the main entry (actual forward output
# shape/finite check for fold_a).  The unit test file itself stays unchanged.
FAIL_CHECK = "forward.fold_a.output"


class TestMeasuredFailureRejection(unittest.TestCase):
    def test_simulated_measured_failure_is_nonzero_with_passing_unit_tests(self):
        prior = os.environ.get("SEQUENCE_130_REJECTION_OUT")
        parent = None
        if prior:
            out = Path(prior)
        else:
            parent = Path(tempfile.mkdtemp(prefix="sequence_130_rejection_"))
            out = parent / "out"
        if prior and out.exists():
            self.fail(f"SEQUENCE_130_REJECTION_OUT must not exist: {out}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = [sys.executable, "-B", "scripts/p2/sequence_130_preflight.py",
               "--out-dir", str(out), "--simulate-measured-failure", FAIL_CHECK]
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                               text=True, timeout=900)
            self.assertNotEqual(r.returncode, 0,
                                f"simulated measured failure must be rejected\nstdout={r.stdout[-2000:]}\nstderr={r.stderr[-2000:]}")
            self.assertTrue((out / "failure.json").is_file(), "failure.json not preserved")
            failure = json.loads((out / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure.get("stage"), "measured_assertion", failure)
            self.assertIn(FAIL_CHECK, failure.get("failed_checks", []), failure)
            self.assertEqual(failure.get("tests_rc"), 0, failure)
            self.assertTrue(failure.get("tests_passed"), failure)
            self.assertEqual(int(failure.get("training_runs", -1)), 0, failure)
            self.assertEqual(int(failure.get("optimizer_step_calls", -1)), 0, failure)
            self.assertFalse((out / "manifest.json").exists(),
                             "a rejected run must not publish a success manifest")
            log = (out / "tests.log").read_text(encoding="utf-8")
            self.assertIn("OK", log, "unit tests did not run/pass inside rejected run")
            self.assertIn("test_sequence_130.py", log)
        finally:
            if parent is not None:
                shutil.rmtree(parent, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
