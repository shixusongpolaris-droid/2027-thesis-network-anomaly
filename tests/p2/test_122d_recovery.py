"""122D regression tests. No writes to any frozen experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import json

from scripts.p2 import m4b_no_service_common as c
from scripts.p2 import m4b_no_service_train as train
from scripts.p2 import m4b_no_service_verify as verify
from tests.p2.test_m4b_no_service_122b import _plan, _trace


class Recovery(TestCase):
    def test_order_identity(self):
        plan = _plan()
        trace = dict(_trace(plan), epochs_run=2, task_key="k", fold="fold_a", seed=42)
        docs = [trace, trace.copy(), dict(trace, task=dict(fold="fold_a", seed=42))]

        def passed():
            return verify.check_new_order(*docs, plan, 2, "fold_a", 42, "k")["passed"]

        self.assertTrue(passed())
        for doc in docs:
            for k, value in [("order_evidence_version", x) for x in (None, 1, 3)] + [
                    ("actual_epochs_sha256", ""), ("order_epoch_evidence_passed", False)]:
                with patch.dict(doc, {k: value}):
                    self.assertFalse(passed(), k)
        with patch.dict(docs[-1]["task"], seed=3407):
            self.assertFalse(passed())
        with patch.dict(trace, actual_epochs=[]):
            self.assertFalse(passed())

    def test_guard(self):
        with TemporaryDirectory() as tmp, patch.object(train, "ROOT", Path(tmp).resolve()):
            official = train.ROOT / "results/p2" / c.RUN_DIR.name
            alias = train.ROOT / "alias"
            alias.symlink_to(official)
            for d in [official, alias]:
                for flag in [["--test-budget","1"], ["--no-snapshots"], ["--skip-post"], ["--skip-preflight-check"]]:
                    for extra in [[], ["--run-id","other"]]:
                        with self.assertRaises(SystemExit):
                            train.main(["--run-dir",str(d),*flag,*extra])
                        self.assertFalse(official.exists())

    def test_failure_and_recovery(self):
        for n in [5,6]:
            with TemporaryDirectory() as tmp:
                run = Path(tmp)
                m = dict(completed_tasks=n, all_six_complete=n==6, status="complete" if n==6 else "partial",
                         frozen_unchanged_after_training=True)
                base = run / "arch/predictions/per_run" / c.ARCH
                base.mkdir(parents=True)
                files = [base / f"{f}_seed_{s}.parquet" for f in c.FOLDS for s in c.SEEDS]
                for p in files[:-1]:
                    p.touch()
                c.write_json(run / "technical_verification.json", {"tasks":[{"passed":True}]*6})
                for failed in [0, 3, None]:
                    if failed == 3:
                        files[-1].touch()
                    steps = [{"returncode":int(i==failed)} for i in range(5)]
                    ok = c.record_post_result(run, m, steps)
                    saved = json.loads((run / "run_manifest.json").read_text())
                    self.assertEqual(ok, failed is None)
                    self.assertEqual(saved["status"]=="complete",ok)
                    self.assertEqual(saved["reports_valid"],ok)
                    self.assertEqual(saved["training_history"]["completed_tasks"],n)
                    self.assertEqual(saved["verified_tasks"],0 if failed==0 else 6)
                m["frozen_unchanged_after_training"] = False
                self.assertFalse(c.record_post_result(run, m, steps))

if __name__ == "__main__":
    main()
