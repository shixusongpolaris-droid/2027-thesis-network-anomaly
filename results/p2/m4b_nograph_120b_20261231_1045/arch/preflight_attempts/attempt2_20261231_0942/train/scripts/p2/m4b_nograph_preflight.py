#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1_no_graph preflight (task 119 §2-§5): preserve old artifacts, save training
snapshots BEFORE training, verify inputs/architecture/forward/backward, replay
the 6 frozen G1 checkpoints, run unit tests and first-batch-gate fault tests.

Read-only on frozen M3/M4-A/M4-B/audit_118; temp copies only for fault tests.
Writes preflight.json/md, logs, commands, env, config + train script snapshots.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402

FOLDS = nc.FOLDS
ARCH = na.ARCH
CLASSES = na.CLASSES


class Checks:
    def __init__(self):
        self.rows: List[Dict[str, Any]] = []
        self.failed: List[str] = []

    def add(self, name: str, expected: Any, actual: Any, passed: bool, *, note: str = "",
            exit_code: Any = None, detail: Any = None) -> bool:
        row = {"check": name, "expected": expected, "actual": actual, "passed": bool(passed)}
        if note:
            row["note"] = note
        if exit_code is not None:
            row["exit_code"] = exit_code
        if detail is not None:
            row["detail"] = detail
        self.rows.append(row)
        if not passed:
            self.failed.append(name)
        return bool(passed)


def input_checks(data, views, man: pd.DataFrame, cfg) -> Dict[str, Any]:
    """Time/supervision/input alignment checks for G1_no_graph on frozen M3 views."""
    out: Dict[str, Any] = {"folds": {}, "all_passed": True}
    other = {}
    all_keys = set(zip(man["session"].astype(str), man["record"].astype(int)))
    expected = cfg["expected"]
    for fold in FOLDS:
        vf, vv = views[fold]
        gf = data["folds"][fold]["graphs_fit"]; gv = data["folds"][fold]["graphs_val"]
        raw_fit = [int(g.get("target_order", 0)) for g in gf]; raw_val = [int(g.get("target_order", 0)) for g in gv]
        order_fit = [int(v.get("target_order", 0)) for v in vf]; order_val = [int(v.get("target_order", 0)) for v in vv]
        dims = sorted({int(v["flow_x"].shape[1]) for v in vf + vv})
        sx = all(bool(np.all(v["x_dict"]["service"].detach().cpu().numpy() == 0.0)) for v in vf + vv)
        host_dim = sorted({int(v["x_dict"]["host"].shape[1]) for v in vf + vv})
        n_total = int(sum(int(v["x_dict"]["flow"].shape[0]) for v in vv))
        n_sup = int(sum(int(v["supervised"].sum()) for v in vv))
        n_fit_sup = int(sum(int(v["supervised"].sum()) for v in vf))
        # full extraction pipeline (actual entry batches) vs canonical manifest
        actual_val = ma.export_actual_batches(vv, fold, "val")
        other_keys = set(zip(man[man["fold"].astype(str) != fold]["session"].astype(str),
                             man[man["fold"].astype(str) != fold]["record"].astype(int)))
        cmp = ma.compare_val_export(actual_val, man, fold, other_keys)
        fit = ma.export_actual_batches(vf, fold, "fit")
        exp_fit = ma.expected_fit_export(vf, fold)
        same_fold_val = set(zip(man[man["fold"].astype(str) == fold]["session"].astype(str),
                                man[man["fold"].astype(str) == fold]["record"].astype(int)))
        fa = ma.fit_alignment(fit, exp_fit, same_fold_val)
        window_consistent = bool((man["window_key"].astype(str) == (man["session"].astype(str) + "|" + man["avail_window"].astype(str))).all())
        sup_expected = {str(k): int(v) for k, v in expected["fold_supports"][fold].items()}
        sup_actual = {CLASSES[int(k)]: int(v) for k, v in actual_val["y"].value_counts().sort_index().items()}
        fd = {
            "n_fit_graphs": len(vf), "n_val_graphs": len(vv),
            "graph_counts_match": bool(len(vf) == expected["train_graphs"][fold] and len(vv) == expected["val_graphs"][fold]),
            "flow_dims": dims, "flow_dim_99": dims == [99], "base_plus_history": "76 base + 23 history = 99 from frozen prepared cache",
            "service_x_all_zero": sx, "host_dim_2": host_dim == [2],
            "target_order_fit_strictly_increasing": all(order_fit[i] < order_fit[i + 1] for i in range(len(order_fit) - 1)),
            "target_order_val_strictly_increasing": all(order_val[i] < order_val[i + 1] for i in range(len(order_val) - 1)),
            "raw_storage_target_order_sorted": bool(raw_fit == sorted(raw_fit) and raw_val == sorted(raw_val)),
            "n_val_graphs_supervised": int((actual_val.groupby(["window_key"]).size() > 0).sum()) if len(actual_val) else 0,
            "n_fit_supervised": n_fit_sup, "n_val_supervised": n_sup, "n_val_window_flow_nodes": n_total,
            "n_context_val_flows": n_total - n_sup,
            "context_flows_excluded_from_loss": bool(n_total > n_sup),
            "val_supports": sup_actual, "supports_match_expected": sup_actual == sup_expected,
            "val_alignment": {k: cmp[k] for k in ("missing", "extra", "duplicate_actual", "duplicate_expected", "y_mismatch",
                                                  "avail_window_mismatch", "fold_mismatch", "target_order_mismatch",
                                                  "node_index_mismatch", "window_key_mismatch", "cross_fold_keys", "order_exact", "passed")},
            "fit_alignment": {k: fa[k] for k in ("missing", "extra", "duplicate_actual", "y_mismatch", "avail_window_mismatch",
                                                 "target_order_mismatch", "node_index_mismatch", "overlap_with_oof_keys", "passed")},
            "manifest_window_key_equals_session_avail_window": window_consistent,
            "cross_fold_zero": cmp["cross_fold_keys"] == 0,
            "wrong_window_zero": cmp["avail_window_mismatch"] == 0 and cmp["window_key_mismatch"] == 0,
            "wrong_label_zero": cmp["y_mismatch"] == 0,
            "duplicate_zero": cmp["duplicate_actual"] == 0,
            "missing_zero": cmp["missing"] == 0, "extra_zero": cmp["extra"] == 0,
        }
        fd["passed"] = bool(fd["graph_counts_match"] and fd["flow_dim_99"] and fd["service_x_all_zero"]
                            and fd["host_dim_2"] and fd["target_order_fit_strictly_increasing"]
                            and fd["target_order_val_strictly_increasing"] and fd["supports_match_expected"]
                            and cmp["passed"] and fa["passed"] and window_consistent
                            and n_sup == expected["supervised_rows"][fold] and fd["val_alignment"]["duplicate_expected"] == 0)
        out["folds"][fold] = fd
        out["all_passed"] = bool(out["all_passed"] and fd["passed"])
    # combined unique keys
    keys = list(zip(man["session"].astype(str), man["record"].astype(int)))
    out["combined_rows"] = int(len(man)); out["combined_unique_keys"] = int(len(set(keys)))
    out["combined_expected"] = int(expected["unique_supervised_keys"])
    out["combined_unique_ok"] = bool(out["combined_unique_keys"] == expected["unique_supervised_keys"] == 704192 and len(man) == 704192)
    out["fold_rows"] = {f: int((man["fold"].astype(str) == f).sum()) for f in FOLDS}
    out["fold_rows_ok"] = bool(out["fold_rows"] == {"fold_a": 227699, "fold_b": 476493})
    out["total_context_flows"] = int(sum(v["n_context_val_flows"] for v in out["folds"].values()))
    out["context_expected"] = int(expected["context_flows_expected"])
    out["context_ok"] = bool(out["total_context_flows"] == out["context_expected"])
    # cross-fold key disjointness
    ka = set(zip(man[man.fold.astype(str) == "fold_a"]["session"].astype(str), man[man.fold.astype(str) == "fold_a"]["record"].astype(int)))
    kb = set(zip(man[man.fold.astype(str) == "fold_b"]["session"].astype(str), man[man.fold.astype(str) == "fold_b"]["record"].astype(int)))
    out["cross_fold_keys_between_folds"] = int(len(ka & kb))
    out["cross_fold_zero"] = len(ka & kb) == 0
    out["all_passed"] = bool(out["all_passed"] and out["combined_unique_ok"] and out["fold_rows_ok"]
                             and out["context_ok"] and out["cross_fold_zero"])
    return out


def gate_fault_tests(cfg_path: Path, pre_dir: Path, cfg) -> Dict[str, Any]:
    """Temp-copy end-to-end gate tests (test budget 1, never the official dir)."""
    out: Dict[str, Any] = {"note": "temp run dirs + test budget 1 epoch; official run dir untouched", "cases": {}}
    tmp = Path(tempfile.mkdtemp(prefix="nograph_gate_"))
    out["temp_root"] = str(tmp)
    train = ROOT / "scripts/p2/m4b_nograph_train.py"
    verify = ROOT / "scripts/p2/m4b_nograph_verify.py"
    runA = tmp / "pilot"
    base_train = [sys.executable, "-B", str(train), "--config", str(cfg_path), "--no-snapshots"]
    r1 = nc.run_cmd(base_train + ["--run-dir", str(runA), "--seeds", "42", "--folds", "fold_a", "fold_b",
                                  "--phase", "pilot", "--test-budget", "1"], ROOT, pre_dir / "gate_pilot_train.log")
    r2 = nc.run_cmd([sys.executable, "-B", str(verify), "--mode", "pilot", "--run-dir", str(runA)],
                    ROOT, pre_dir / "gate_pilot_verify.log")
    out["pilot_fixture"] = {"train_rc": r1["returncode"], "verify_rc": r2["returncode"],
                            "verify_tail": r2["stdout"].strip().splitlines()[-4:],
                            "pilot_ok": bool(r1["returncode"] == 0 and r2["returncode"] == 0)}
    if not out["pilot_fixture"]["pilot_ok"]:
        out["all_passed"] = False
        return out

    def copy(name: str) -> Path:
        d = tmp / name
        shutil.copytree(runA, d)
        return d

    def cont(run: Path, log_name: str):
        r = nc.run_cmd(base_train + ["--run-dir", str(run), "--seeds", "2027", "--folds", "fold_a", "--test-budget", "1"],
                       ROOT, pre_dir / log_name)
        mpath = run / "run_manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        started = (run / "arch/results" / ARCH / "fold_a_seed_2027.json").exists()
        blocked = bool(r["returncode"] != 0 and "BLOCKED first-batch gate" in r["stdout"]
                       and m.get("status") == "blocked_first_batch_gate")
        return {"returncode": r["returncode"], "started_2027A": started, "blocked": blocked,
                "status": m.get("status"), "stdout_tail": r["stdout"].strip().splitlines()[-6:]}

    # (a) passing pilot -> continuation starts and finishes (1 epoch test)
    a = copy("passing")
    ares = cont(a, "gate_case_a_continue.log")
    out["cases"]["passing_continues"] = {**ares, "passed": bool(ares["returncode"] == 0 and ares["started_2027A"] and not ares["blocked"])}
    # (b) changed weight file -> blocked
    b = copy("changed_weight")
    ck = b / "arch/checkpoints" / ARCH / "fold_a_seed_42.pt"
    bb = bytearray(ck.read_bytes()); bb[len(bb) // 2] ^= 0xFF; ck.write_bytes(bytes(bb))
    bres = cont(b, "gate_case_b_changed_weight.log")
    out["cases"]["changed_weight_blocked"] = {**bres, "passed": bool(bres["blocked"] and not bres["started_2027A"])}
    # (c) failed verification flag -> blocked
    c = copy("failed_verification")
    vp = c / "pilot_verification.json"
    v = json.loads(vp.read_text(encoding="utf-8")); v["all_passed"] = False; v["exit_code"] = 1
    vp.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cres = cont(c, "gate_case_c_failed_verification.log")
    out["cases"]["failed_verification_blocked"] = {**cres, "passed": bool(cres["blocked"] and not cres["started_2027A"])}
    # (d) verification missing AND pilot artifact missing -> re-verification fails -> blocked
    d = copy("missing_verification_bad_artifacts")
    for f in ("pilot_verification.json", "pilot_report.json"):
        (d / f).unlink(missing_ok=True)
    (d / "arch/checkpoints" / ARCH / "fold_b_seed_42.pt").unlink()
    dres = cont(d, "gate_case_d_missing_verification_bad.log")
    out["cases"]["missing_verification_bad_artifacts_blocked"] = {**dres, "passed": bool(dres["blocked"] and not dres["started_2027A"])}
    # (e) verification missing but pilot artifacts valid -> gate re-verifies -> passes -> continues
    e = copy("missing_verification_valid")
    for f in ("pilot_verification.json", "pilot_report.json"):
        (e / f).unlink(missing_ok=True)
    eres = cont(e, "gate_case_e_missing_verification_valid.log")
    out["cases"]["missing_verification_reverified_continues"] = {**eres, "passed": bool(eres["returncode"] == 0 and eres["started_2027A"] and not eres["blocked"])}
    # (f) only-later-batch with no pilot artifacts at all -> blocked
    f = tmp / "no_pilot"
    f.mkdir(parents=True, exist_ok=True)
    fres = cont(f, "gate_case_f_no_pilot.log")
    out["cases"]["no_pilot_artifacts_blocked"] = {**fres, "passed": bool(fres["blocked"] and not fres["started_2027A"])}
    out["all_passed"] = bool(all(v["passed"] for v in out["cases"].values()))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(nc.DEFAULT_CONFIG))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--skip-existing", action="store_true", help="debug only: skip old checksum manifests/rebuild")
    ap.add_argument("--skip-gate-tests", action="store_true", help="debug only")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_id = args.run_id or str(cfg["output"]["run_id"])
    run_dir = Path(args.run_dir).resolve() if args.run_dir else ROOT / "results/p2" / f"m4b_nograph_{run_id}"
    arch_dir = run_dir / "arch"
    pre_dir = arch_dir / "preflight"
    pre_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    protocol_sha = nc.sha(cfg_path)
    checks = Checks()
    details: Dict[str, Any] = {}
    # snapshots BEFORE any training
    snap_info = nc.ensure_config_snapshot(run_dir, cfg_path, protocol_sha)
    train_snap = nc.ensure_snapshots(run_dir, "train", nc.TRAIN_SNAPSHOT_FILES, protocol_sha, run_id, create=True)
    (run_dir / "env.json").write_text(json.dumps(nc.env_snapshot(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    commands = {
        "preflight": [".venv/bin/python", "-B", "scripts/p2/m4b_nograph_preflight.py", "--config", str(cfg_path.relative_to(ROOT))],
        "existing_checks": [
            "(cd results/p2/m4b_20261230_1930 && shasum -a 256 -c checksums.txt)  # 139/139",
            "(cd results/p2/m3_20261230_1400 && shasum -a 256 -c checksums.txt)  # 449/449",
            "(cd results/p2/m3_20261230_1400/prepared && shasum -a 256 -c prepared_checksums.txt)  # 11/11",
            "(cd results/p2/m4a_20261230_1640 && shasum -a 256 -c checksums.txt)  # 60/60",
            "(cd results/audit_118 && shasum -a 256 -c checksums.txt)  # 15/15",
            ".venv/bin/python -B results/audit_118/rebuild.py  # report rebuild difference record",
            ".venv/bin/python -B tests/p2/test_m4b_nograph.py -v",
        ],
        "train": [".venv/bin/python", "-B", "scripts/p2/m4b_nograph_train.py", "--config", str(cfg_path.relative_to(ROOT))],
        "resume": [".venv/bin/python", "-B", "scripts/p2/m4b_nograph_train.py", "--config", str(cfg_path.relative_to(ROOT)), "--resume"],
        "pilot_verify": [".venv/bin/python", "-B", "scripts/p2/m4b_nograph_verify.py", "--mode", "pilot", "--run-dir", str(run_dir.relative_to(ROOT))],
        "baseline_replay": [".venv/bin/python", "-B", "scripts/p2/m4b_nograph_verify.py", "--mode", "baseline", "--run-dir", str(run_dir.relative_to(ROOT))],
        "report": [".venv/bin/python", "-B", "scripts/p2/m4b_nograph_report.py", "--run-dir", str(run_dir.relative_to(ROOT))],
        "independent_review": [".venv/bin/python", "-B", "scripts/p2/m4b_nograph_verify.py", "--mode", "review", "--run-dir", str(run_dir.relative_to(ROOT))],
        "checksums": [".venv/bin/python", "-B", "scripts/p2/m4a_checksums.py", "--run-dir", str(run_dir.relative_to(ROOT)), "--write-info"],
        "note": "first batch seed42 A/B (2 runs) then remaining 4 only if pilot verification exit code 0/all_passed; no score gate; no round-level resume.",
    }
    (run_dir / "commands.json").write_text(json.dumps(commands, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    task_matrix = {
        "run_id": run_id, "protocol_sha256": protocol_sha, "created_at": nc.now_iso(),
        "new_runs_total": 6, "pilot_runs": 2, "remaining_runs": 4,
        "tasks": [{"architecture": ARCH, "fold": f, "seed": int(s), "pilot": int(s) == 42,
                   "task_key": na.task_key(f, int(s), protocol_sha, run_id),
                   "expected_params_registered": 91109, "expected_params_participating": 3429,
                   "expected_params_graph_unused": 87680}
                  for s in nc.SEEDS for f in FOLDS],
        "baseline_replay": [{"architecture": "G1", "role": "frozen M4-B checkpoints reused, replay only", "fold": f, "seed": int(s)}
                            for s in nc.SEEDS for f in FOLDS],
        "background": [{"architecture": "G0", "role": "M3 C4 frozen predictions, background only"}],
        "context_only": ["G1 inference-time graph-off (audit_118)"],
        "excluded": ["G2", "homograph", "no-service", "GRU", "VM", "long", "deploy", "M5"],
    }
    (run_dir / "task_matrix.json").write_text(json.dumps(task_matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------- 1) preserved old artifacts + audit_118 rebuild
    fi = cfg["frozen_inputs"]
    old = {}
    if args.skip_existing:
        checks.add("existing_checks_skipped", "run", "skipped", True, note="debug only")
    else:
        for name, cdir, cfile, lines, exp_sha in [
            ("m4b_run", ROOT / fi["m4b"]["run_dir"], "checksums.txt", 139, fi["m4b"]["run_checksums_sha256"]),
            ("m3_run", ROOT / fi["m3"]["run_dir"], "checksums.txt", 449, fi["m3"]["run_checksums_sha256"]),
            ("m3_prepared", ROOT / fi["m3"]["prepared_dir"], "prepared_checksums.txt", 11, fi["m3"]["prepared_checksums_sha256"]),
            ("m4a_run", ROOT / fi["m4a"]["run_dir"], "checksums.txt", 60, fi["m4a"]["run_checksums_sha256"]),
            ("audit_118", ROOT / "results/audit_118", "checksums.txt", 15, fi["audit_118"]["checksums_sha256"]),
        ]:
            r = nc.verify_manifest_checksums(name, cdir, cfile, expected_lines=lines, expected_sha256=exp_sha,
                                             log_path=pre_dir / f"existing_{name}.log")
            old[name] = r
            checks.add(f"existing_checksums_{name}", {"lines": lines, "all_ok": True, "manifest_sha_match": True},
                       {"lines": r["total_lines"], "ok": r["ok_lines"], "fail": r["fail_lines"],
                        "manifest_sha_match": r["manifest_sha_match"]}, r["passed"], exit_code=r["returncode"],
                       note=r["command"], detail={"manifest_sha256": r["manifest_sha256"]})
        # audit_118 rebuild: report-code mismatch record + independent rebuild on temp copy
        rebuild_txt = ROOT / fi["audit_118"]["rebuild_txt"]
        rb_text = rebuild_txt.read_text(encoding="utf-8")
        rb_sha = nc.sha(rebuild_txt)
        rb = nc.run_cmd([sys.executable, "-B", str(ROOT / "results/audit_118/rebuild.py")], ROOT, pre_dir / "audit_118_rebuild.log")
        lines = [ln.strip() for ln in rb["stdout"].splitlines() if ln.strip()]
        bound = next((ln.split()[1] for ln in lines if ln.startswith("bound ")), None)
        current = next((ln.split()[1] for ln in lines if ln.startswith("current ")), None)
        true_lines = [ln for ln in lines if ln.endswith(" True")]
        false_lines = [ln for ln in lines if ln.endswith(" False")]
        unchanged = any("M4B original hashes unchanged" in ln for ln in lines)
        bound_expected = json.loads((ROOT / fi["m4b"]["run_manifest"]).read_text(encoding="utf-8"))["code_fingerprints"]["scripts/p2/m4b_report.py"]["sha256"]
        cur_script = nc.sha(ROOT / "scripts/p2/m4b_report.py")
        rebuild = {"rebuild_txt_sha256": rb_sha, "rebuild_txt_expected_sha256": fi["audit_118"]["rebuild_txt_sha256"],
                   "rebuild_txt_sha_match": rb_sha == fi["audit_118"]["rebuild_txt_sha256"],
                   "bound_report_sha256": bound, "current_report_sha256": current,
                   "bound_expected": bound_expected, "current_actual": cur_script,
                   "bound_matches_manifest": bound == bound_expected, "current_matches_script": current == cur_script,
                   "mismatch_documented": bool(bound is not None and current is not None and bound != current),
                   "rebuilt_true_lines": len(true_lines), "rebuilt_false_lines": len(false_lines),
                   "m4b_original_hashes_unchanged": unchanged, "returncode": rb["returncode"],
                   "stdout_tail": lines[-6:], "log": rb["log"],
                   "passed": bool(rb["returncode"] == 0 and len(false_lines) == 0 and len(true_lines) == 15 and unchanged
                                  and bound == bound_expected and current == cur_script and rb_sha == fi["audit_118"]["rebuild_txt_sha256"])}
        old["audit_118_rebuild"] = rebuild
        checks.add("audit_118_rebuild_difference_record", {"15 rebuilt artifacts identical": True, "M4B original hashes unchanged": True,
                                                           "bound != current documented": True},
                   {"true": len(true_lines), "false": len(false_lines), "unchanged": unchanged,
                    "bound": (bound or "")[:12], "current": (current or "")[:12], "rebuild_txt_sha_match": rebuild["rebuild_txt_sha_match"]},
                   rebuild["passed"], exit_code=rb["returncode"], note="results/audit_118/rebuild.py re-run on temp copy (report-code hash mismatch recorded in 118A)")
        # M4B original hashes unchanged after rebuild
        r = nc.verify_manifest_checksums("m4b_run_after_rebuild", ROOT / fi["m4b"]["run_dir"], "checksums.txt",
                                         expected_lines=139, expected_sha256=fi["m4b"]["run_checksums_sha256"],
                                         log_path=pre_dir / "existing_m4b_after_rebuild.log")
        checks.add("m4b_original_hashes_unchanged_after_rebuild", {"all_ok": True}, {"lines": r["total_lines"], "ok": r["ok_lines"], "fail": r["fail_lines"]},
                   r["passed"], exit_code=r["returncode"])
        old["m4b_after_rebuild"] = r
    details["existing_checks"] = old

    # ---------- 2) frozen reference hashes
    refs = {
        "docs_119": (ROOT / cfg["authorization"]["docs_119"], cfg["authorization"]["docs_119_sha256"]),
        "docs_118A": (ROOT / cfg["authorization"]["docs_118A"], cfg["authorization"]["docs_118A_sha256"]),
        "docs_118": (ROOT / cfg["authorization"]["docs_118"], cfg["authorization"]["docs_118_sha256"]),
        "docs_117": (ROOT / cfg["authorization"]["docs_117"], cfg["authorization"]["docs_117_sha256"]),
        "architecture_yaml": (ROOT / fi["architecture"]["config"], fi["architecture"]["config_sha256"]),
        "models_py": (ROOT / fi["architecture"]["models_py"], fi["architecture"]["models_py_sha256"]),
        "m4b_arch_py": (ROOT / fi["architecture"]["m4b_arch_py"], fi["architecture"]["m4b_arch_py_sha256"]),
        "m3_protocol": (ROOT / fi["m3"]["protocol"], fi["m3"]["protocol_sha256"]),
        "m3_folds": (ROOT / fi["m3"]["folds"], fi["m3"]["folds_sha256"]),
        "m3_prepared_manifest": (ROOT / fi["m3"]["prepared_dir"] / "prepared_manifest.json", fi["m3"]["prepared_manifest_sha256"]),
        "m3_checksums": (ROOT / fi["m3"]["run_checksums"], fi["m3"]["run_checksums_sha256"]),
        "m4b_checksums": (ROOT / fi["m4b"]["run_checksums"], fi["m4b"]["run_checksums_sha256"]),
        "m4a_checksums": (ROOT / fi["m4a"]["run_checksums"], fi["m4a"]["run_checksums_sha256"]),
        "audit118_checksums": (ROOT / fi["audit_118"]["checksums"], fi["audit_118"]["checksums_sha256"]),
        "audit118_inference_only": (ROOT / fi["audit_118"]["inference_only_csv"], fi["audit_118"]["inference_only_csv_sha256"]),
        "group_assign": (ROOT / fi["scoring"]["group_assign"], fi["scoring"]["group_assign_sha256"]),
    }
    for name, (p, exp) in refs.items():
        act = nc.sha(p) if p.exists() else None
        checks.add(f"frozen_ref_{name}", exp, act, act == exp, exit_code=0)
    for name, exp in [("m3_train.py", fi["architecture"]["m3_train_py_sha256"]), ("m3_models.py", fi["architecture"]["m3_models_py_sha256"]),
                      ("m3_common.py", fi["architecture"]["m3_common_py_sha256"]), ("m3_features.py", fi["architecture"]["m3_features_py_sha256"]),
                      ("m3_metrics.py", fi["architecture"]["m3_metrics_py_sha256"])]:
        act = nc.sha(ROOT / "scripts/p2" / name)
        checks.add(f"frozen_ref_{name}", exp, act, act == exp, exit_code=0)

    # ---------- 3) data / input checks
    data, man = nc.load_manifest_and_data(cfg)
    views = nc.views_for_folds(data)
    # input equality between G1 views and G1_no_graph views
    g1_views = {}
    for fold in FOLDS:
        cand = {"id": "G1", "architecture": "G1", "model": "gat", "input": "full99", "loss": "ce", "selector": "pooled",
                "training_order": "fixed", "service_view": "zero_attrs"}
        vf, vv, _ = m3t.build_view_pair(data["folds"][fold]["graphs_fit"], data["folds"][fold]["graphs_val"], cand)
        g1_views[fold] = (vf, vv)
    inp = input_checks(data, views, man, cfg)
    for fold in FOLDS:
        same_fit = ma.views_digest(g1_views[fold][0]) == ma.views_digest(views[fold][0])
        same_val = ma.views_digest(g1_views[fold][1]) == ma.views_digest(views[fold][1])
        checks.add(f"input_equivalence_G1_vs_no_graph_{fold}", True, {"fit_digest_equal": same_fit, "val_digest_equal": same_val},
                   same_fit and same_val, note="G1 and G1_no_graph consume identical 99-dim views/edges on the same prepared cache")
        inp["folds"][fold]["views_equal_to_G1"] = bool(same_fit and same_val)
    details["input_checks"] = inp
    checks.add("inputs_alignment_all_folds", {"A 159 graphs/227699 sup; B 142/476493; 704192 unique keys; missing/extra/dup/wrong-window/wrong-label/cross-fold=0; services zero; 99 dims; contexts excluded; targets sorted": True},
               {"A": {"graphs": inp["folds"]["fold_a"]["n_val_graphs"], "sup": inp["folds"]["fold_a"]["n_val_supervised"]},
                "B": {"graphs": inp["folds"]["fold_b"]["n_val_graphs"], "sup": inp["folds"]["fold_b"]["n_val_supervised"]},
                "unique_keys": inp["combined_unique_keys"], "context_flows": inp["total_context_flows"],
                "cross_fold_zero": inp["cross_fold_zero"]}, inp["all_passed"],
               note="actual entry batches (m3_models._prepare_items) vs canonical OOF manifest / target_order-sorted fit rows")
    checks.add("input_context_flows_excluded", 133182, inp["total_context_flows"], inp["context_ok"],
               note="context flow nodes forwarded with legal graph input; loss/predictions only supervised mask")

    # ---------- 4) architecture identity
    arch = {}
    for seed in (42, 2027, 3407):
        m = na.build_model(seed=seed)
        info = na.verify_model_identity(m)
        arch[f"build_seed_{seed}"] = {"class": info["class"], "architecture": info["architecture"],
                                      "graph_branch": info["graph_branch"], "n_params_registered": info["n_params_registered"],
                                      "n_params_participating": info["n_params_participating"],
                                      "n_params_unused_graph_branch": info["n_params_unused_graph_branch"],
                                      "n_state_tensors": info["n_state_tensors"]}
    checks.add("architecture_identity_every_build", {"architecture": "G1_no_graph", "class": "G1Model", "graph_branch": False,
                                                     "registered": 91109, "participating": 3429, "graph_unused": 87680, "state_tensors": 47},
               {k: {kk: v[kk] for kk in ("architecture", "class", "graph_branch", "n_params_registered", "n_params_participating", "n_params_unused_graph_branch", "n_state_tensors")} for k, v in arch.items()},
               all(v["architecture"] == "G1_no_graph" and v["class"] == "G1Model" and v["graph_branch"] is False
                   and v["n_params_registered"] == 91109 and v["n_params_participating"] == 3429
                   and v["n_params_unused_graph_branch"] == 87680 and v["n_state_tensors"] == 47 for v in arch.values()),
               note="every build verified class/architecture/switch/task identity/keys/parameter partition")
    init_eq = na.assert_initial_identity_equivalence(42)
    checks.add("same_seed_init_flow_path_identical", {"flow_encoder/LayerNorm/classifier identical": True, "all 47 tensors identical": True},
               {"flow_path_keys_equal": init_eq["flow_path_keys_equal"], "all_47": init_eq["all_47_state_tensors_equal"]},
               all(init_eq["flow_path_keys_equal"].values()) and init_eq["all_47_state_tensors_equal"],
               note="G1 and G1_no_graph initialized separately with seed 42")
    # mismatch refusals
    mism = {}
    try:
        nc_g1 = na.build_model(seed=42)
        from scripts.p2 import models as p2models
        torch.manual_seed(42)
        g1m = p2models.build_model(str(na.ARCH_CONFIG), metadata={"architecture": "G1", "dataset": "public_5class", "flow_dim": 99,
                                                                  "node_dims": {"flow": 99, "host": 2, "service": 3}})
        try:
            na.verify_model_identity(g1m); mism["G1_model_identity"] = {"refused": False}
        except na.IdentityMismatch as exc:
            mism["G1_model_identity"] = {"refused": True, "error": str(exc)[:180]}
        try:
            na.make_model_for_candidate({"id": "G1", "architecture": "G1", "model": "gat"}, 99, 42)
            mism["candidate_G1_factory"] = {"refused": False}
        except na.IdentityMismatch as exc:
            mism["candidate_G1_factory"] = {"refused": True, "error": str(exc)[:180]}
        g1ck = ROOT / fi["m4b"]["g1_checkpoints"] / "fold_a_seed_42.pt"
        ck_sha = nc.sha(g1ck)
        with tempfile.TemporaryDirectory(prefix="nograph_mism_") as td:
            td = Path(td)
            base = {"architecture": "G1_no_graph", "architecture_class": "G1Model", "graph_branch": False, "fold": "fold_a",
                    "seed": 42, "protocol_sha256": protocol_sha, "input_digest": na.input_digest(views["fold_a"][0], views["fold_a"][1]),
                    "weight_sha256": ck_sha, "run_id": run_id, "task_key": na.task_key("fold_a", 42, protocol_sha, run_id),
                    "dataset": "public_5class", "class_names": na.CLASSES, "n_state_tensors": 47,
                    "graph_params_untrained": True, "graph_init_sha256": na.graph_init_signature(42)}
            cases = {
                "G1_ckpt_with_G1_identity": {**base, "architecture": "G1", "task_key": na.task_key("fold_a", 42, protocol_sha, run_id)},
                "G1_ckpt_with_forged_no_graph_identity": base,
                "G1_ckpt_with_switch_true": {**base, "graph_branch": True},
                "G1_ckpt_with_wrong_weight_hash": {**base, "weight_sha256": "0" * 64},
            }
            for name, ident in cases.items():
                p = td / f"{name}.json"
                p.write_text(json.dumps(ident, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                try:
                    na.load_and_replay(g1ck, p, views["fold_a"][1], fold="fold_a", seed=42, protocol_sha256=protocol_sha,
                                       run_id=run_id, input_digest_value=base["input_digest"], require_identity=True)
                    mism[name] = {"refused": False}
                except na.IdentityMismatch as exc:
                    mism[name] = {"refused": True, "error": str(exc)[:220]}
            # missing identity on G1 weights must also be refused
            try:
                na.load_and_replay(g1ck, td / "missing.json", views["fold_a"][1], fold="fold_a", seed=42,
                                   protocol_sha256=protocol_sha, run_id=run_id)
                mism["G1_ckpt_missing_identity"] = {"refused": False}
            except na.IdentityMismatch as exc:
                mism["G1_ckpt_missing_identity"] = {"refused": True, "error": str(exc)[:220]}
    except Exception as exc:  # noqa: BLE001
        mism["error"] = f"{type(exc).__name__}: {exc}"
    details["identity_mismatch_refusal"] = mism
    checks.add("identity_mismatch_refusal_G1_weights", {"all refused": True},
               {k: v.get("refused") for k, v in mism.items() if isinstance(v, dict)},
               all(v.get("refused") for k, v in mism.items() if isinstance(v, dict)) and "error" not in mism,
               note="G1 model/candidate/G1 checkpoint with G1/forged/missing identity all refused; identical state keys are not accepted as identity")

    # ---------- 5) forward/backward actual checks
    fwd = {}
    for fold in FOLDS:
        for split, view in (("fit", views[fold][0][0]), ("val", views[fold][1][0])):
            r = na.forward_checks(na.build_model(seed=42), view)
            fwd[f"{fold}|{split}"] = {k: r[k] for k in ("passed", "hook_counts", "max_abs_diff_vs_manual_pure_flow_logits",
                                                        "debug_graph_proj_max_abs", "debug_h_graph_max_abs",
                                                        "changed_legal_graph_output_max_abs_diff", "changed_legal_graph_valid")}
    checks.add("forward_hooks_manual_logits_graph_invariance", {"all passed": True, "graph calls 0": True, "manual diff 0": True, "changed graph diff 0": True},
               {k: {kk: v[kk] for kk in ("passed", "max_abs_diff_vs_manual_pure_flow_logits", "changed_legal_graph_output_max_abs_diff", "changed_legal_graph_valid")} for k, v in fwd.items()},
               all(v["passed"] and v["hook_counts"]["GATConv"] == {"train": 0, "val": 0}
                   and v["hook_counts"]["graph_proj"] == {"train": 0, "val": 0}
                   and v["max_abs_diff_vs_manual_pure_flow_logits"] <= 1e-7
                   and v["changed_legal_graph_valid"] and v["changed_legal_graph_output_max_abs_diff"] <= 1e-7 for v in fwd.values()),
               note="eval forward on real fold_a/fold_b fit+val first graphs; graph branch calls 0; manual pure-flow logits match; host feature +1.25 and legal host-edge removal leave output unchanged")
    details["forward_checks"] = fwd
    # train-mode hook probe on synthetic
    from scripts.p2 import synthetic_graph as sg
    g = sg.multi_neighbor_graph(flow_dim=99, seed=5)
    mt = na.build_model(seed=42); mt.train(); ctr = na.ForwardCallCounter(mt)
    with torch.no_grad():
        _ = mt(g.x_dict, g.edges("legacy"))
    tc = na.graph_call_counts(ctr); ctr.detach()
    checks.add("train_mode_forward_hooks_zero_graph", {"GATConv/graph_proj train 0": True, "flow_encoder train 1": True},
               {"GATConv": tc["GATConv"], "graph_proj": tc["graph_proj"], "flow_encoder": tc["flow_encoder"], "model_forward": tc["model_forward"]},
               tc["GATConv"] == {"train": 0, "val": 0} and tc["graph_proj"] == {"train": 0, "val": 0}
               and tc["flow_encoder"]["train"] == 1 and tc["model_forward"]["train"] == 1)
    syn = na.synthetic_backward_check(seed=42)
    checks.add("synthetic_backward_update_isolation", {"passed": True, "participating": 3429, "registered": 91109, "graph grads None/zero": True, "graph params unchanged": True},
               {"passed": syn["passed"], "loss": syn["loss"], "registered": syn["gradient"]["n_params_registered"],
                "nonzero_grad": syn["gradient"]["n_params_with_nonzero_grad"],
                "graph_grads_all_none_or_zero": syn["gradient"]["graph_grads_all_none_or_zero"],
                "graph_unchanged": syn["update"]["graph_params_bitwise_unchanged"],
                "flow_changed": syn["update"]["flow_params_any_changed"], "lr": syn["update"]["lr"], "wd": syn["update"]["weight_decay"]},
               syn["passed"], note="non-degenerate multi-neighbor synthetic graph; one Adam step incl. weight decay")
    details["synthetic_backward"] = syn
    real_bwd = {}
    from scripts.p2 import m3_models as mmodel
    for fold in FOLDS:
        item = mmodel._prepare_items(views[fold][0], "gat")[0]
        r = na.backward_probe(na.build_model(seed=42), item, step=True)
        real_bwd[fold] = {"passed": r["passed"], "window_key": item.get("window_key"), "n_supervised": int(item["y"].numel()),
                          "loss": r["loss"], "registered": r["gradient"]["n_params_registered"],
                          "nonzero_grad": r["gradient"]["n_params_with_nonzero_grad"],
                          "graph_grads_all_none_or_zero": r["gradient"]["graph_grads_all_none_or_zero"],
                          "graph_unchanged": r["update"]["graph_params_bitwise_unchanged"],
                          "flow_changed": r["update"]["flow_params_any_changed"],
                          "flow_grad_norms": r["gradient"]["flow_branch_grads"]}
    checks.add("actual_first_batch_backward_update_isolation", {"fold_a passed": True, "fold_b passed": True},
               {k: {kk: v[kk] for kk in ("passed", "window_key", "registered", "nonzero_grad", "graph_grads_all_none_or_zero", "graph_unchanged", "flow_changed")} for k, v in real_bwd.items()},
               all(v["passed"] and v["registered"] == 91109 and v["nonzero_grad"] == 3429
                   and v["graph_grads_all_none_or_zero"] and v["graph_unchanged"] and v["flow_changed"] for v in real_bwd.values()),
               note="first actual training batch per fold; participating flow params 3200+64+165=3429; 87,680 graph params unused; Adam wd 1e-4 does not touch them")
    details["actual_first_batch_backward"] = real_bwd
    checks.add("effective_capacity_statement", "registered 91,109 both arms; participating 3,429 (no_graph) vs full G1; not equal effective capacity",
               {"registered": 91109, "participating": 3429, "graph_unused": 87680}, True,
               note="reporting registered vs actual participating; does not claim equal effective capacity")

    # ---------- 6) frozen G1 baseline replay
    base = nc.replay_g1_baseline(data, cfg, views, run_dir)
    checks.add("g1_baseline_replay", {"n_checkpoints": 6, "rows": 2112576, "flips": 0, "max_abs_prob_diff<=1e-5": True,
                                      "f1 approx 0.896401/0.763003/0.803215 (abs tol 1e-6)": True},
               {"n_checkpoints": base["n_checkpoints"], "rows": base["total_rows"], "flips": base["total_flips"],
                "max_abs_prob_diff": base["max_abs_prob_diff"], "per_seed_f1": base["per_seed_f1"]},
               bool(base["all_passed"] and base["n_checkpoints"] == 6 and base["total_rows"] == 2112576
                    and base["total_flips"] == 0 and base["max_abs_prob_diff"] <= 1e-5),
               note="6 frozen M4-B G1 checkpoints reloaded on the same G1_no_graph inputs; compared per-key with M4B saved per-run and OOF predictions; no auto retrain")
    details["g1_replay"] = {k: base[k] for k in ("all_passed", "n_checkpoints", "total_rows", "total_flips", "max_abs_prob_diff",
                                                "per_seed_f1", "rows_match_expected", "unique_verified_checkpoints", "oof")}

    # ---------- 7) unit tests
    ut = nc.run_cmd([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/p2", "-p", "test_m4b_nograph.py", "-v"],
                    ROOT, pre_dir / "test_m4b_nograph.log")
    m = re.search(r"Ran (\d+) tests?", (ut["stdout"] or "") + "\n" + (ut["stderr"] or ""))
    n_tests = int(m.group(1)) if m else None
    ok_ut = bool(ut["returncode"] == 0 and n_tests and "OK" in (ut["stdout"] + ut["stderr"]))
    checks.add("unit_tests_test_m4b_nograph", {"returncode": 0, "tests": ">0"}, {"returncode": ut["returncode"], "tests_ran": n_tests},
               ok_ut, exit_code=ut["returncode"], note="tests/p2/test_m4b_nograph.py -v")
    details["unit_tests"] = {"ran": n_tests, "returncode": ut["returncode"], "log": ut["log"]}

    # ---------- 8) first-batch gate fault tests
    if args.skip_gate_tests:
        checks.add("first_batch_gate_fault_tests_skipped", "run", "skipped", True, note="debug only")
    else:
        try:
            gt = gate_fault_tests(cfg_path, pre_dir, cfg)
        except Exception as exc:  # noqa: BLE001
            import traceback
            gt = {"all_passed": False, "error": f"{type(exc).__name__}: {exc}",
                  "traceback_tail": traceback.format_exc().splitlines()[-8:]}
        details["first_batch_gate_fault_tests"] = gt
        checks.add("first_batch_gate_fault_tests", {"passing_continues": True, "changed_weight_blocked": True,
                                                    "failed_verification_blocked": True, "missing_verification_bad_artifacts_blocked": True,
                                                    "missing_verification_reverified_continues": True, "no_pilot_artifacts_blocked": True},
                   {k: v.get("passed") for k, v in gt.get("cases", {}).items()}, bool(gt.get("all_passed")),
                   detail={"pilot_fixture": gt.get("pilot_fixture"), "cases": {k: {kk: v.get(kk) for kk in ("passed", "returncode", "started_2027A", "blocked", "status")} for k, v in gt.get("cases", {}).items()}},
                   note="temp copies + test budget 1 epoch; official run dir untouched")

    # ---------- summary
    all_passed = len(checks.failed) == 0
    out = {
        "generated_at": nc.now_iso(), "run_id": run_id, "run_dir": str(run_dir),
        "protocol": str(cfg_path.relative_to(ROOT)), "protocol_sha256": protocol_sha,
        "config_snapshot_sha256": nc.sha(run_dir / "config_snapshot.yaml"),
        "train_snapshot": train_snap, "all_passed": bool(all_passed),
        "n_checks": len(checks.rows), "n_failed": len(checks.failed), "failed": checks.failed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checks": checks.rows,
        "models": arch, "identity_mismatch_refusal": mism, "initial_identity_equivalence": init_eq,
        "input_checks": inp, "forward_checks": fwd, "synthetic_backward": syn, "actual_first_batch_backward": real_bwd,
        "g1_replay": details["g1_replay"], "fault_tests_gate": details.get("first_batch_gate_fault_tests"),
        "old_artifacts": old,
        "notes": [
            "Preflight read-only on frozen M3/M4-A/M4-B/audit_118; temp copies only for gate fault tests.",
            "G1 baseline replay must pass before training; any mismatch stops training with no auto retrain.",
            "First batch seed42 x fold_a/fold_b; remaining 4 only after gate exit 0/all_passed; scores do not gate.",
            "No round-level resume; completed tasks skipped only after per-item re-verification.",
            "No G2 / homograph / no-service / GRU / VM / long / deploy / M5 training was started.",
        ],
    }
    (run_dir / "preflight.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# G1_no_graph preflight (task 119)", "", f"- generated: {out['generated_at']}",
          f"- protocol sha256: `{protocol_sha}`", f"- config snapshot sha256: `{out['config_snapshot_sha256']}`",
          f"- **all_passed: {all_passed}** ({len(checks.rows)} checks, {len(checks.failed)} failed)", f"- elapsed: {out['elapsed_s']} s", "",
          "| check | passed |", "|---|---|"]
    for r in checks.rows:
        md.append(f"| {r['check']} | {r['passed']} |")
    md += ["", "## Preserved old artifacts", "", "| manifest | lines | OK | failed | sha match |", "|---|---:|---:|---:|---|"]
    for name in ("m4b_run", "m3_run", "m3_prepared", "m4a_run", "audit_118"):
        r = old.get(name, {})
        md.append(f"| {name} | {r.get('total_lines')} | {r.get('ok_lines')} | {r.get('fail_lines')} | {r.get('manifest_sha_match')} |")
    rb = old.get("audit_118_rebuild", {})
    md += ["", f"- audit_118 rebuild: bound report `{str(rb.get('bound_report_sha256'))[:12]}` vs current `{str(rb.get('current_report_sha256'))[:12]}`; "
               f"rebuilt identical lines {rb.get('rebuilt_true_lines')}, false {rb.get('rebuilt_false_lines')}, M4B original hashes unchanged {rb.get('m4b_original_hashes_unchanged')}",
           f"- baseline G1 replay: n={base.get('n_checkpoints')} rows={base.get('total_rows')} flips={base.get('total_flips')} max_diff={base.get('max_abs_prob_diff')} passed={base.get('all_passed')}", ""]
    (run_dir / "preflight.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": all_passed, "n_checks": len(checks.rows), "n_failed": len(checks.failed),
                      "failed": checks.failed, "elapsed_s": out["elapsed_s"],
                      "old": {k: {kk: v.get(kk) for kk in ("total_lines", "ok_lines", "fail_lines", "passed")} for k, v in old.items() if isinstance(v, dict)},
                      "inputs_all_passed": inp["all_passed"],
                      "g1_replay": {k: base[k] for k in ("all_passed", "n_checkpoints", "total_rows", "total_flips", "max_abs_prob_diff", "per_seed_f1")},
                      "identity_refusals": {k: v.get("refused") for k, v in mism.items() if isinstance(v, dict)},
                      "gate_cases": {k: v.get("passed") for k, v in (details.get("first_batch_gate_fault_tests", {}) or {}).get("cases", {}).items()},
                      "unit_tests": n_tests}, ensure_ascii=False, indent=2), flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
