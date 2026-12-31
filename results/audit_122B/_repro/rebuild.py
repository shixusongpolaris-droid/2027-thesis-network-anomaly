#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""122A P1 post-process rebuild evidence.

Uses temp copies of the revision run: keeps the six per-run fold predictions,
deletes the three derived OOF predictions and derived report/verify tables,
then runs ONE formal postprocess command (`m4b_no_service_train.py --post-only`)
twice.  Checks rebuild equality, idempotence (weights/logs unchanged) and missing
fold localisation.  Frozen RUN and revision dir are never modified by this script.
"""
from __future__ import annotations

import hashlib, json, shutil, subprocess, sys, tempfile
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path("/Users/polaris/项目/2027-thesis-network-anomaly")
REV = ROOT / "results/p2/m4b_no_service_122b_20261231_1500"
ORIG = ROOT / "results/p2/m4b_no_service_20261231_1250"
OUT = Path(__file__).resolve().parent
TRAIN = ROOT / "scripts/p2/m4b_no_service_train.py"
CFG = ROOT / "configs/p2/m4b_no_service_protocol.yaml"
REPORT_FILES = [
    "m4b_no_service_main_table.csv", "m4b_no_service_paired_deltas.csv",
    "m4b_no_service_fold_equal.csv", "m4b_no_service_group_equal.csv",
    "m4b_no_service_confusion_matrices.csv", "m4b_no_service_five_class_metrics.csv",
    "m4b_no_service_anomaly_detection.csv", "m4b_no_service_highlights.csv",
    "m4b_no_service_error_decomposition.csv", "m4b_no_service_same_key_2x2.csv",
    "m4b_no_service_per_true_class_change.csv", "m4b_no_service_window_concentration.csv",
    "m4b_no_service_stability.csv", "m4b_no_service_roc_diagnostics.csv",
    "m4b_no_service_error_decomposition_120b_convention.csv",
    "m4b_no_service_per_fold_min_recall.csv",
]
DERIVED_JSON = ["m4b_no_service_oof.json", "technical_verification.json", "independent_review.json"]
FOLD_PREDS = [f"arch/predictions/per_run/G1_no_service/{fold}_seed_{seed}.parquet"
              for seed in (42, 2027, 3407) for fold in ("fold_a", "fold_b")]
WEIGHTS = [f"arch/checkpoints/G1_no_service/{fold}_seed_{seed}.pt"
           for seed in (42, 2027, 3407) for fold in ("fold_a", "fold_b")]
LOGS = [f"arch/logs/G1_no_service/{fold}_seed_{seed}.jsonl"
        for seed in (42, 2027, 3407) for fold in ("fold_a", "fold_b")]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hashes(base: Path, rels):
    return {r: sha(base / r) for r in rels}


def run_post(root: Path):
    return subprocess.run([sys.executable, "-B", str(TRAIN), "--config", str(CFG),
                           "--post-only", "--run-dir", str(root)],
                          cwd=str(ROOT), capture_output=True, text=True)


def clean_copy(tmp: Path) -> Path:
    dest = tmp / "run"
    shutil.copytree(REV, dest)
    # remove three derived OOF predictions and derived tables; keep six per-run fold predictions
    for p in (dest / "arch/predictions").glob("G1_no_service_seed_*_oof.parquet"):
        p.unlink()
    for f in REPORT_FILES:
        (dest / f).unlink(missing_ok=True)
    for f in DERIVED_JSON + ["post_steps.log", "m4b_no_service_postprocess_probe.json"]:
        (dest / f).unlink(missing_ok=True)
    for f in ["m4b_no_service_supplement.json", "m4b_no_service_alignment_supplement.json",
              "m4b_no_service_120c_before_after.json"]:
        (dest / f).unlink(missing_ok=True)
    return dest


def main():
    out = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "revision_dir": str(REV.relative_to(ROOT)), "origin_run": str(ORIG.relative_to(ROOT)),
           "command": "m4b_no_service_train.py --config configs/p2/m4b_no_service_protocol.yaml --post-only --run-dir <temp copy>",
           "cases": {}}
    # ---------- case A: clean rebuild from six fold predictions, then run twice ----------
    with tempfile.TemporaryDirectory(prefix="post122b_rebuild_") as td:
        tmp = Path(td); dest = clean_copy(tmp)
        before = {"weights": hashes(dest, WEIGHTS), "logs": hashes(dest, LOGS),
                  "fold_predictions": hashes(dest, FOLD_PREDS)}
        r1 = run_post(dest)
        after1 = {"weights": hashes(dest, WEIGHTS), "logs": hashes(dest, LOGS),
                  "fold_predictions": hashes(dest, FOLD_PREDS)}
        oofs = sorted((dest / "arch/predictions").glob("G1_no_service_seed_*_oof.parquet"))
        tables = {f: (dest / f).exists() for f in REPORT_FILES}
        ed = pd.read_csv(dest / "m4b_no_service_error_decomposition.csv") if tables["m4b_no_service_error_decomposition.csv"] else None
        rebuilt_rel = {f: sha(dest / f) for f in REPORT_FILES if (dest / f).exists()}
        ref_rel = {f: sha(REV / f) for f in REPORT_FILES if (REV / f).exists()}
        rebuilt_oof = {p.name: sha(p) for p in oofs}
        ref_oof = {p.name: sha(REV / "arch/predictions" / p.name) for p in oofs}
        man1 = json.loads((dest / "run_manifest.json").read_text()) if (dest / "run_manifest.json").exists() else {}
        r2 = run_post(dest)
        after2 = {"weights": hashes(dest, WEIGHTS), "logs": hashes(dest, LOGS),
                  "fold_predictions": hashes(dest, FOLD_PREDS)}
        man2 = json.loads((dest / "run_manifest.json").read_text()) if (dest / "run_manifest.json").exists() else {}
        out["cases"]["clean_rebuild_two_runs"] = {
            "first_rc": r1.returncode, "second_rc": r2.returncode,
            "first_stdout_tail": r1.stdout.strip().splitlines()[-3:],
            "second_stdout_tail": r2.stdout.strip().splitlines()[-3:],
            "first_stderr_tail": r1.stderr.strip().splitlines()[-2:],
            "oof_files_rebuilt": len(oofs),
            "oof_hashes_equal_revision": rebuilt_oof == ref_oof,
            "oof_hash_details": rebuilt_oof,
            "report_tables_rebuilt": tables,
            "report_table_hashes_equal_revision": rebuilt_rel == ref_rel,
            "ed_rows": None if ed is None else int(len(ed)),
            "ed_labels": None if ed is None else sorted(ed["true_class"].astype(str).unique().tolist()),
            "weights_unchanged_run1": before["weights"] == after1["weights"],
            "logs_unchanged_run1": before["logs"] == after1["logs"],
            "fold_predictions_unchanged_run1": before["fold_predictions"] == after1["fold_predictions"],
            "weights_unchanged_run2": after1["weights"] == after2["weights"],
            "logs_unchanged_run2": after1["logs"] == after2["logs"],
            "fold_predictions_unchanged_run2": after1["fold_predictions"] == after2["fold_predictions"],
            "post_steps_first": [(s.get("name"), s.get("returncode")) for s in man1.get("post_steps", [])],
            "post_steps_second": [(s.get("name"), s.get("returncode")) for s in man2.get("post_steps", [])],
        }
    # ---------- case B: missing one fold prediction must stop and locate it ----------
    with tempfile.TemporaryDirectory(prefix="post122b_missing_") as td:
        dest = clean_copy(Path(td))
        missing_rel = "arch/predictions/per_run/G1_no_service/fold_b_seed_2027.parquet"
        (dest / missing_rel).unlink()
        before = {"weights": hashes(dest, WEIGHTS), "logs": hashes(dest, LOGS)}
        rm = run_post(dest)
        after = {"weights": hashes(dest, WEIGHTS), "logs": hashes(dest, LOGS)}
        man = json.loads((dest / "run_manifest.json").read_text()) if (dest / "run_manifest.json").exists() else {}
        steps = man.get("post_steps", [])
        err = steps[0].get("error") if steps else None
        oof_files = list((dest / "arch/predictions").glob("G1_no_service_seed_*_oof.parquet"))
        out["cases"]["missing_one_fold"] = {
            "removed": missing_rel, "rc": rm.returncode,
            "stdout_tail": rm.stdout.strip().splitlines()[-3:],
            "stderr_tail": rm.stderr.strip().splitlines()[-2:],
            "post_steps": [(s.get("name"), s.get("returncode"), s.get("error")) for s in steps],
            "error": err,
            "locates_fold_seed_path": bool(err and "fold_b|2027" in err and missing_rel in err),
            "stopped_before_oof_write": len(oof_files) == 0,
            "weights_unchanged": before["weights"] == after["weights"],
            "logs_unchanged": before["logs"] == after["logs"],
        }
    out["all_ok"] = bool(
        out["cases"]["clean_rebuild_two_runs"]["first_rc"] == 0 and
        out["cases"]["clean_rebuild_two_runs"]["second_rc"] == 0 and
        out["cases"]["clean_rebuild_two_runs"]["oof_files_rebuilt"] == 3 and
        out["cases"]["clean_rebuild_two_runs"]["oof_hashes_equal_revision"] and
        out["cases"]["clean_rebuild_two_runs"]["report_table_hashes_equal_revision"] and
        out["cases"]["clean_rebuild_two_runs"]["ed_rows"] == 63 and
        all(out["cases"]["clean_rebuild_two_runs"][k] for k in [
            "weights_unchanged_run1", "logs_unchanged_run1", "fold_predictions_unchanged_run1",
            "weights_unchanged_run2", "logs_unchanged_run2", "fold_predictions_unchanged_run2"]) and
        out["cases"]["missing_one_fold"]["rc"] != 0 and
        out["cases"]["missing_one_fold"]["locates_fold_seed_path"] and
        out["cases"]["missing_one_fold"]["stopped_before_oof_write"] and
        out["cases"]["missing_one_fold"]["weights_unchanged"] and
        out["cases"]["missing_one_fold"]["logs_unchanged"])
    (OUT / "rebuild_evidence.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": out["all_ok"],
                      "clean": {k: out["cases"]["clean_rebuild_two_runs"][k] for k in [
                          "first_rc", "second_rc", "oof_files_rebuilt", "oof_hashes_equal_revision",
                          "report_table_hashes_equal_revision", "ed_rows",
                          "weights_unchanged_run1", "logs_unchanged_run1",
                          "weights_unchanged_run2", "logs_unchanged_run2"]},
                      "missing": out["cases"]["missing_one_fold"]}, ensure_ascii=False, indent=2))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
