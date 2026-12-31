#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-B preflight (docs/117 §3): freeze snapshots, run existing checks and all
new checks before any M4-B training. Writes preflight.json (expected/actual/rc).

Existing checks: SHA-256 of the three frozen checksum manifests + every listed
file (M3 run, M3 prepared, M4-A run), tests/p2/test_models.py -v, frozen_baseline.
New checks: protocol/code/data fingerprints; time/supervision alignment from the
actual entry batches vs the canonical OOF manifest; input equivalence across
G0/G1a/G1; G0/C4 replay (6 checkpoints, 2,112,576 rows); architecture contract,
mismatch refusal, branch gradients and no-incoming supervised counts; synthetic
tests; temp-copy fault injection (unsorted order / wrong window / duplicate key /
nonzero service attrs / wrong weights), storage-order-only sorting, validation
numeric perturbation invariance; task-level recovery (skip after re-verify,
corrupt/partial restart keeping failure logs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_train as mt  # noqa: E402
from scripts.p2 import m4b_verify as mv  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/m4b_protocol.yaml"
FOLDS = ["fold_a", "fold_b"]
ARCHS = ["G0", "G1a", "G1"]
NEW_ARCHS = ["G1a", "G1"]
SEEDS = [42, 2027, 3407]
C4_ID = "C4-zero-service-attrs"


def sha(p: Path) -> str:
    return ma.sha256_file(p)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Checks:
    def __init__(self) -> None:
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

    def section(self, name: str, ok: bool, **detail) -> None:
        self.add(name, True, bool(ok), bool(ok), detail=detail or None)


def run_cmd(cmd: List[str], cwd: Path, log_path: Path, timeout: int = 1800) -> Dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
        f.write("$ " + " ".join(cmd) + "\n")
        f.write(r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr else "") + f"\n[rc={r.returncode}]\n")
    return {"command": cmd, "returncode": r.returncode, "elapsed_s": round(time.perf_counter() - t0, 2),
            "stdout": r.stdout, "stderr": r.stderr, "log": str(log_path),
            "sha256": sha(log_path)}


def parse_unittest(stdout: str) -> Dict[str, Any]:
    # unittest writes its summary to stderr; callers pass stdout+stderr
    m = re.search(r"Ran (\d+) tests?", stdout)
    n = int(m.group(1)) if m else None
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    return {"tests_ran": n, "ok": bool(lines and lines[-1] == "OK"),
            "failed": bool("FAILED" in stdout)}


def service_zero_check(views) -> Dict[str, Any]:
    bad = []
    for v in views:
        if "x_dict" not in v:
            continue
        sx = np.asarray(v["x_dict"]["service"].detach().cpu().numpy())
        if not np.all(sx == 0.0):
            bad.append({"window_key": v.get("window_key"), "max_abs": float(np.max(np.abs(sx)))})
    return {"all_zero": len(bad) == 0, "n_views": len(views), "bad": bad[:5]}


def normalized_log(path: Path) -> List[Dict[str, Any]]:
    """Log records with timing fields removed (only wall-clock fields differ across identical restarts)."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r.pop("elapsed_s", None); r.pop("epoch_seconds", None)
        out.append(r)
    return out


def deep_copy_view(v):
    out = dict(v)
    out["x_dict"] = {k: t.clone() for k, t in v["x_dict"].items()}
    out["edge_index_dict"] = {k: t.clone() for k, t in v["edge_index_dict"].items()}
    out["flow_x"] = v["flow_x"].clone()
    out["y"] = v["y"].clone(); out["supervised"] = v["supervised"].clone()
    out["flow_keys"] = list(v["flow_keys"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--skip-existing", action="store_true", help="skip long existing checksum/test commands (debug only)")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_id = args.run_id or str(cfg["output"]["run_id"])
    run_dir = Path(args.run_dir).resolve() if args.run_dir else ROOT / "results/p2" / f"m4b_{run_id}"
    arch_dir = run_dir / "arch"
    pre_dir = arch_dir / "preflight"
    pre_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    protocol_sha = sha(cfg_path)
    checks = Checks()
    details: Dict[str, Any] = {}

    # ---------- frozen snapshots before training
    snap = run_dir / "config_snapshot.yaml"
    if snap.exists():
        ok = sha(snap) == protocol_sha
        checks.add("config_snapshot_matches_protocol", protocol_sha, sha(snap), ok,
                   note="frozen protocol snapshot must equal configs/p2/m4b_protocol.yaml")
        if not ok:
            raise SystemExit("REFUSE: existing protocol snapshot differs; do not overwrite frozen protocol")
    else:
        snap.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
        checks.add("config_snapshot_written", protocol_sha, sha(snap), sha(snap) == protocol_sha)
    (run_dir / "env.json").write_text(json.dumps(mt.env_snapshot(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    task_matrix = {
        "run_id": run_id, "protocol_sha256": protocol_sha, "created_at": now_iso(),
        "new_runs_total": 12, "pilot_runs": 4, "remaining_runs": 8,
        "tasks": [{"architecture": a, "fold": f, "seed": int(s), "pilot": int(s) == 42,
                   "task_key": ma.task_key(a, f, int(s), protocol_sha, run_id),
                   "expected_params": ma.ARCH_SPECS[a]["params"]}
                  for s in SEEDS for a in NEW_ARCHS for f in FOLDS],
        "replay_only": [{"architecture": "G0", "reference": C4_ID, "fold": f, "seed": int(s),
                         "source_checkpoint": f"results/p2/m3_20261230_1400/checkpoints/{C4_ID}/{f}_seed_{s}.pt"}
                        for s in SEEDS for f in FOLDS],
        "excluded": ["G2", "homograph", "G1_no_graph", "no-service", "VM", "online", "long", "full retrain", "M5"],
        "recovery": {"task_key": "sha256(architecture|fold|seed|protocol_sha256|run_id)", "round_level_resume": False},
    }
    (run_dir / "task_matrix.json").write_text(json.dumps(task_matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    commands = {
        "preflight": [".venv/bin/python", "-B", "scripts/p2/m4b_preflight.py", "--config", str(cfg_path.relative_to(ROOT))],
        "existing_checks": [
            "(cd results/p2/m3_20261230_1400 && shasum -a 256 -c checksums.txt)",
            "(cd results/p2/m3_20261230_1400/prepared && shasum -a 256 -c prepared_checksums.txt)",
            "(cd results/p2/m4a_20261230_1640 && shasum -a 256 -c checksums.txt)",
            ".venv/bin/python -B tests/p2/test_models.py -v",
            ".venv/bin/python -B tests/p2/test_m4b_arch.py -v",
        ],
        "pilot_then_remaining_all": [".venv/bin/python", "-B", "scripts/p2/m4b_train.py", "--config", str(cfg_path.relative_to(ROOT))],
        "resume": [".venv/bin/python", "-B", "scripts/p2/m4b_train.py", "--config", str(cfg_path.relative_to(ROOT)), "--resume"],
        "g0_replay": [".venv/bin/python", "-B", "scripts/p2/m4b_verify.py", "--mode", "g0", "--run-dir", "results/p2/m4b_20261230_1930"],
        "report": [".venv/bin/python", "-B", "scripts/p2/m4b_report.py", "--run-dir", "results/p2/m4b_20261230_1930"],
        "independent_review": [".venv/bin/python", "-B", "scripts/p2/m4b_verify.py", "--mode", "review", "--run-dir", "results/p2/m4b_20261230_1930"],
        "checksums": [".venv/bin/python", "-B", "scripts/p2/m4a_checksums.py", "--run-dir", "results/p2/m4b_20261230_1930", "--write-info"],
        "note": "pilot (seed 42, 4 runs) is followed automatically by the remaining 8 only if pilot_verification.json all_passed; no score approval gate.",
    }
    (run_dir / "commands.json").write_text(json.dumps(commands, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------- 1) existing frozen checks
    frozen = cfg["frozen_inputs"]
    expected_manifests = {
        "m3_run": (ROOT / frozen["m3"]["run_checksums"], frozen["m3"]["run_checksums_sha256"]),
        "m3_prepared": (ROOT / frozen["m3"]["prepared_checksums"], frozen["m3"]["prepared_checksums_sha256"]),
        "m4a_run": (ROOT / frozen["m4a"]["run_checksums"], frozen["m4a"]["run_checksums_sha256"]),
    }
    for name, (p, exp) in expected_manifests.items():
        act = sha(p)
        checks.add(f"manifest_sha256_{name}", exp, act, act == exp, exit_code=0)
    checksum_runs = {}
    if args.skip_existing:
        checks.add("existing_checksum_files_skipped", "run", "skipped", True, note="debug only")
    else:
        for name, cdir, cfile in [
            ("m3_run", ROOT / frozen["m3"]["run_dir"], "checksums.txt"),
            ("m3_prepared", ROOT / frozen["m3"]["prepared_dir"], "prepared_checksums.txt"),
            ("m4a_run", ROOT / frozen["m4a"]["run_dir"], "checksums.txt"),
        ]:
            r = run_cmd(["shasum", "-a", "256", "-c", cfile], cdir, pre_dir / f"existing_{name}.log")
            ok_lines = sum(1 for l in r["stdout"].splitlines() if l.endswith(": OK"))
            fail_lines = sum(1 for l in r["stdout"].splitlines() if not l.endswith(": OK"))
            checksum_runs[name] = {"ok_lines": ok_lines, "fail_lines": fail_lines, **r}
            checks.add(f"existing_checksums_{name}", "all OK", {"ok": ok_lines, "fail": fail_lines}, r["returncode"] == 0 and fail_lines == 0,
                       exit_code=r["returncode"], note=str(cfile))
        for name, script, log_name in [
            ("test_models", "tests/p2/test_models.py", "test_models.log"),
            ("test_m4b_arch", "tests/p2/test_m4b_arch.py", "test_m4b_arch.log"),
        ]:
            r = run_cmd([sys.executable, "-B", str(ROOT / script), "-v"], ROOT, pre_dir / log_name)
            pu = parse_unittest((r["stdout"] or "") + "\n" + (r["stderr"] or ""))
            checks.add(f"existing_{name}_passed", {"returncode": 0, "tests": ">0"}, {"returncode": r["returncode"], **pu},
                       r["returncode"] == 0 and pu["ok"] and (pu["tests_ran"] or 0) > 0, exit_code=r["returncode"],
                       note=script)
            checksum_runs[name] = {"parsed": pu, **r}
        fb = run_cmd([sys.executable, "-B", str(ROOT / "scripts/p2/m4_preflight/frozen_baseline.py"),
                      "--out", str(pre_dir / "frozen_baseline_before.json")], ROOT, pre_dir / "frozen_baseline.log")
        checks.add("existing_frozen_baseline_before", 0, fb["returncode"], fb["returncode"] == 0, exit_code=fb["returncode"],
                   note="read-only M3 baseline: 7 code hashes, protocol/folds/prepared, 449 checksums, 45 OOF, 18 weights, 90 artifacts")
        checksum_runs["frozen_baseline"] = fb
    details["existing_checks"] = {k: {kk: vv for kk, vv in v.items() if kk != "stdout"} for k, v in checksum_runs.items()}

    # ---------- 2) frozen reference hashes
    ref_pairs = [
        ("m3_protocol", ROOT / frozen["m3"]["protocol"], frozen["m3"]["protocol_sha256"]),
        ("m3_folds", ROOT / frozen["m3"]["folds"], frozen["m3"]["folds_sha256"]),
        ("m3_prepared_manifest", ROOT / frozen["m3"]["prepared_dir"] / "prepared_manifest.json", frozen["m3"]["prepared_manifest_sha256"]),
        ("m3_manifest", ROOT / frozen["m3"]["run_dir"] / "manifest.json", frozen["m3"]["manifest_sha256"]),
        ("architecture_yaml", ROOT / frozen["architecture"]["config"], frozen["architecture"]["config_sha256"]),
        ("models_py", ROOT / frozen["architecture"]["models_py"], frozen["architecture"]["models_py_sha256"]),
        ("m4a_protocol", ROOT / "configs/p2/m4a_protocol.yaml", "3af05e9fb4bd0f0fd2060d848ebb161af09a322a4a95cf4ad500ecab2bc9b7b4"),
    ]
    for name, p, exp in ref_pairs:
        act = sha(p)
        checks.add(f"frozen_ref_{name}", exp, act, act == exp, exit_code=0)
    for name, exp in frozen["m3"]["m3_code_sha256"].items():
        act = sha(ROOT / "scripts/p2" / name)
        checks.add(f"frozen_ref_m3_code_{name}", exp, act, act == exp, exit_code=0)
    docs117 = sha(ROOT / "docs/117-DeepSeek任务书-M4B架构实验与跨窗口时序设计.md")
    checks.add("frozen_ref_docs117", cfg["authorization"]["docs_117_sha256"], docs117,
               docs117 == cfg["authorization"]["docs_117_sha256"], exit_code=0)
    for a in NEW_ARCHS:
        cand = dict(cfg["candidates"][a])
        ok = (cand["architecture"] == a and cand["model"] == "gat" and cand["input"] == "full99"
              and cand["loss"] == "ce" and cand["selector"] == "pooled" and cand["training_order"] == "fixed"
              and cand["service_view"] == "zero_attrs" and a not in mc.CANDIDATE_BY_ID)
        checks.add(f"candidate_config_{a}", "fixed C4 recipe + new id not in M3 registry", cand, ok)
    checks.add("candidate_ids_not_in_m3_registry", "G1a,G1 not in M3 registry",
               [a for a in NEW_ARCHS if a in mc.CANDIDATE_BY_ID], all(a not in mc.CANDIDATE_BY_ID for a in NEW_ARCHS))

    # ---------- 3) prepared data + views
    data = m3t.load_prepared_data(ROOT / frozen["m3"]["run_dir"])
    proto = mc.load_protocol(ROOT / frozen["m3"]["protocol"])
    prep_checks = m3t.validate_prepared_for_formal(data, proto, ROOT / frozen["m3"]["run_dir"])
    checks.section("prepared_formal_validation", prep_checks["passed"], n_checks=len(prep_checks["checks"]))
    (pre_dir / "prepared_checks.json").write_text(json.dumps(prep_checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)

    views: Dict[str, Dict[str, Any]] = {a: {} for a in ARCHS}
    for a in ARCHS:
        cand = dict(cfg["candidates"][a]) if a in NEW_ARCHS else {**mc.CANDIDATE_BY_ID[C4_ID], "architecture": "G0"}
        for f in FOLDS:
            gf = data["folds"][f]["graphs_fit"]; gv = data["folds"][f]["graphs_val"]
            vf, vv, _ = m3t.build_view_pair(gf, gv, cand)
            views[a][f] = (vf, vv)
        checks.add(f"input_flow_dim_{a}", 99, sorted({int(v["flow_x"].shape[1]) for f in FOLDS for v in views[a][f][0] + views[a][f][1]}),
                   sorted({int(v["flow_x"].shape[1]) for f in FOLDS for v in views[a][f][0] + views[a][f][1]}) == [99])
        for f in FOLDS:
            sz = service_zero_check(views[a][f][0] + views[a][f][1])
            checks.add(f"service_zero_{a}_{f}", True, sz["all_zero"], sz["all_zero"], detail=sz)
            n_fit, n_val = len(views[a][f][0]), len(views[a][f][1])
            exp_fit = cfg["expected"]["train_graphs"][f]; exp_val = cfg["expected"]["val_graphs"][f]
            checks.add(f"graph_counts_{a}_{f}", {"fit": exp_fit, "val": exp_val}, {"fit": n_fit, "val": n_val},
                       n_fit == exp_fit and n_val == exp_val)

    # input equivalence across G0/G1a/G1
    groups = {a: {f: {"fit": views[a][f][0], "val": views[a][f][1]} for f in FOLDS} for a in ARCHS}
    eq = ma.input_equivalence(groups)
    checks.section("input_equivalence_G0_G1a_G1", eq["all_ok"], folds={
        f: {s: {"n_graphs": eq["folds"][f][s]["n_graphs"], "flow_dims": eq["folds"][f][s]["flow_dims"],
                "service_x_all_zero": eq["folds"][f][s]["service_x_all_zero"],
                "digest_equal_across_archs": eq["folds"][f][s]["digest_equal_across_archs"],
                "target_order_strictly_increasing": eq["folds"][f][s]["target_order_strictly_increasing"]}
            for s in ("fit", "val")} for f in FOLDS})
    details["input_equivalence"] = {f: {s: {k: v for k, v in eq["folds"][f][s].items()} for s in ("fit", "val")} for f in FOLDS}

    # ---------- 4) time/supervision alignment from actual entry batches
    inputs_dir = arch_dir / "inputs"; inputs_dir.mkdir(parents=True, exist_ok=True)
    align = {}
    for f in FOLDS:
        for split in ("fit", "val"):
            v = views["G1a"][f][0 if split == "fit" else 1]
            actual = ma.export_actual_batches(v, f, split)
            actual.to_parquet(inputs_dir / f"actual_batches_{f}_{split}.parquet", index=False)
            align[f"{f}|{split}|n"] = int(len(actual))
            align[f"{f}|{split}|export_sha256"] = hashlib.sha256(
                pd.util.hash_pandas_object(actual, index=False).values.tobytes()).hexdigest()
        # val: all three archs export identical rows
        other_keys = set(zip(man[man.fold != f].session.astype(str), man[man.fold != f].record.astype(int)))
        exports = {a: ma.export_actual_batches(views[a][f][1], f, "val") for a in ARCHS}
        identical = all(exports[a].equals(exports["G1a"]) for a in ARCHS)
        cmp = ma.compare_val_export(exports["G1a"], man, f, other_keys)
        align[f"{f}|val|compare"] = cmp
        # manifest row order must not drive batches: shuffle manifest copy and re-run
        man_shuf = man.sample(frac=1.0, random_state=7).reset_index(drop=True)
        cmp_shuf = ma.compare_val_export(exports["G1a"], man_shuf, f, other_keys)
        checks.add(f"alignment_val_{f}", {"missing": 0, "extra": 0, "duplicate": 0, "y_mismatch": 0, "window_mismatch": 0,
                                          "node_mismatch": 0, "order_exact": True, "cross_fold": 0, "passed": True},
                   {k: cmp[k] for k in ("missing", "extra", "duplicate_actual", "y_mismatch", "avail_window_mismatch",
                                        "node_index_mismatch", "order_exact", "cross_fold_keys", "passed")},
                   cmp["passed"] and identical and cmp_shuf["passed"],
                   note="actual entry batches (m3_models._prepare_items) vs canonical OOF manifest; order = target_order,node_index; no filename/disk-order dependence",
                   detail={"arch_exports_identical": identical, "manifest_shuffled_passes": cmp_shuf["passed"],
                           "manifest_oof_order_equals_eval_order": cmp["manifest_oof_order_equals_eval_order"]})
        checks.add(f"alignment_val_manifest_order_independent_{f}", True, cmp_shuf["passed"], cmp_shuf["passed"])
        # fit: vs sorted prepared graph expectation + disjoint from same-fold val
        fit = ma.export_actual_batches(views["G1a"][f][0], f, "fit")
        exp_fit = ma.expected_fit_export(views["G1a"][f][0], f)
        same_fold_val = set(zip(man[man.fold == f].session.astype(str), man[man.fold == f].record.astype(int)))
        fa = ma.fit_alignment(fit, exp_fit, same_fold_val)
        align[f"{f}|fit|alignment"] = fa
        rt = {}
        exp_sup = proto["runtime_expectations"][f"{f}_train_supports"]
        act_sup = {mc.CLASSES[int(k)]: int(v) for k, v in fa["supports"].items()}
        checks.add(f"alignment_fit_{f}", {"overlap_same_fold_val": 0, "passed": True, "train_supports": exp_sup},
                   {"overlap_same_fold_val": fa["overlap_with_oof_keys"], "passed": fa["passed"], "train_supports": act_sup},
                   fa["passed"] and act_sup == exp_sup,
                   note="fit batches vs target_order-sorted prepared graphs; only same-fold validation keys are disjoint (cross-fold reuse by 2-fold CV design is expected)")
        # raw storage order check (prepared cache is not target_order-sorted)
        raw_orders_fit = [int(g.get("target_order", 0)) for g in data["folds"][f]["graphs_fit"]]
        raw_orders_val = [int(g.get("target_order", 0)) for g in data["folds"][f]["graphs_val"]]
        align[f"{f}|raw_storage_sorted"] = bool(raw_orders_fit == sorted(raw_orders_fit) and raw_orders_val == sorted(raw_orders_val))
    checks.section("alignment_all_folds", all(v.get("passed", True) for k, v in align.items() if k.endswith("|compare") or k.endswith("|alignment")),
                   summary={"n_fit": {f: align[f"{f}|fit|n"] for f in FOLDS}, "n_val": {f: align[f"{f}|val|n"] for f in FOLDS},
                            "raw_storage_target_order_sorted": {f: align[f"{f}|raw_storage_sorted"] for f in FOLDS},
                            "note": "prepared cache storage order is NOT sorted; entry sorts views by target_order and batch order is verified against the manifest"})

    # ---------- 5) model contract, gradient evidence, no-incoming counts
    mmodel.make_model = ma.make_model_for_candidate  # explicit-architecture factory (test entry)
    models_info = {}
    for a in ARCHS:
        cand = {"id": a, "architecture": a, "model": "gat"}
        model = ma.build_checked_model(cand, 99, 42)
        if a == "G0":
            g0v = views["G0"]["fold_a"][0][0]
            model.train()
            model(g0v["x_dict"], g0v["edge_index_dict"])  # materialize lazy G0 params
        contract = ma.verify_model_contract(model, a)
        models_info[a] = contract
        checks.add(f"model_contract_{a}", {"class": ma.ARCH_SPECS[a]["class"], "n_params": ma.ARCH_SPECS[a]["params"],
                                           "n_state_tensors": ma.ARCH_SPECS[a]["n_state"]},
                   {"class": contract["class"], "n_params": contract["n_params"], "n_state_tensors": contract["n_state_tensors"]},
                   contract["class"] == ma.ARCH_SPECS[a]["class"] and contract["n_params"] == ma.ARCH_SPECS[a]["params"]
                   and contract["n_state_tensors"] == ma.ARCH_SPECS[a]["n_state"],
                   note="class, state-dict key order, param count and branch presence verified")
        checks.add(f"branch_structure_{a}", {"graph_proj": a != "G0", "flow_encoder": a == "G1"},
                   {"graph_proj": contract["has_graph_proj"], "flow_encoder": contract["has_flow_encoder"]},
                   contract["has_graph_proj"] == (a != "G0") and contract["has_flow_encoder"] == (a == "G1"))
    # negative architecture mismatch probes
    mismatch = {}
    for a in NEW_ARCHS:
        try:
            ma.build_checked_model({"id": a, "architecture": a, "model": "gat"}, 99, 42, forced_architecture="G0")
            mismatch[f"{a}_forced_G0"] = {"refused": False}
        except ma.ArchitectureMismatch as exc:
            mismatch[f"{a}_forced_G0"] = {"refused": True, "error": str(exc)[:220]}
        bad = {"id": a, "architecture": "G0", "model": "gat"}
        try:
            ma.make_model_for_candidate(bad, 99, 42)
            mismatch[f"{a}_declared_G0"] = {"refused": False}
        except ma.ArchitectureMismatch as exc:
            mismatch[f"{a}_declared_G0"] = {"refused": True, "error": str(exc)[:220]}
    # G0 checkpoint into G1a/G1 must be refused; perturbed checkpoint must fail replay tolerance
    c4_ckpt = ROOT / frozen["m3"]["run_dir"] / "checkpoints" / C4_ID / "fold_a_seed_42.pt"
    g0_saved = pd.read_parquet(ROOT / frozen["m3"]["run_dir"] / "predictions/per_run" / C4_ID / "fold_a_seed_42.parquet")
    for a in NEW_ARCHS:
        try:
            ma.load_and_replay(c4_ckpt, {"id": a, "architecture": a, "model": "gat"}, views[a]["fold_a"][1], 42,
                               expected_architecture_name=a)
            mismatch[f"G0_ckpt_into_{a}"] = {"refused": False}
        except ma.ArchitectureMismatch as exc:
            mismatch[f"G0_ckpt_into_{a}"] = {"refused": True, "error": str(exc)[:220]}
    details["architecture_mismatch_refusal"] = mismatch
    checks.add("negative_architecture_mismatch_refusal", {"G1_forced_G0": True, "G1a_forced_G0": True,
                                                         "G1_declared_G0": True, "G1a_declared_G0": True,
                                                         "G0_ckpt_into_G1a": True, "G0_ckpt_into_G1": True},
               {k: v["refused"] for k, v in mismatch.items()}, all(v["refused"] for v in mismatch.values()))

    # gradient evidence on the first actual training batch for each arch/fold
    grad_evidence = {}
    for a in ARCHS:
        cand = {"id": a, "architecture": a, "model": "gat"}
        for f in FOLDS:
            items = mmodel._prepare_items(views[a][f][0], "gat")
            model = ma.build_checked_model(cand, 99, 42)
            probe = ma.gradient_probe(model, a, items[0])
            grad_evidence[f"{a}|{f}"] = probe
            checks.add(f"gradient_branches_{a}_{f}", {"all_required_nonzero_finite": True, "flow_branch_ok": True, "graph_branch_ok": True},
                       {k: probe[k] for k in ("all_required_nonzero_finite", "flow_branch_ok", "graph_branch_ok", "n_supervised", "window_key")},
                       probe["all_required_nonzero_finite"] and probe["flow_branch_ok"] and probe["graph_branch_ok"],
                       note="backward on first actual training batch; flow_encoder/graph_proj/conv/classifier grads nonzero and finite")
    # G1 isolated-flow zero check on actual validation views (if any no-incoming flows exist)
    g1_model = ma.build_checked_model({"id": "G1", "architecture": "G1", "model": "gat"}, 99, 42)
    iso_check = ma.debug_isolated_zero_check(g1_model, views["G1"]["fold_a"][1])
    checks.add("g1_isolated_graph_branch_zero", True, iso_check["isolated_graph_branch_zero"], iso_check["isolated_graph_branch_zero"],
               detail=iso_check, note="G1 debug graph_proj exactly zero on no-incoming flows (synthetic isolated-flow test is in test_m4b_arch.py)")
    # no-incoming supervised counts
    noinc = {}
    for f in FOLDS:
        for split in ("fit", "val"):
            v = views["G1a"][f][0 if split == "fit" else 1]
            noinc[f"{f}|{split}"] = ma.no_incoming_counts(v, f, split)
    total_noinc_sup = int(sum(v["no_incoming_supervised_flows"] for v in noinc.values()))
    checks.add("no_incoming_supervised_flows", "recorded (0 if every supervised flow has incoming edges)",
               {"total_supervised_no_incoming": total_noinc_sup,
                "per_split": {k: v["no_incoming_supervised_flows"] for k, v in noinc.items()},
                "total_no_incoming_flow_nodes": int(sum(v["no_incoming_flow_nodes"] for v in noinc.values()))},
               True, note="G1 graph branch active for every supervised flow if this count is 0; G1a comparison is projection+LN only")
    details["no_incoming"] = noinc

    # ---------- 6) G0/C4 replay (6 frozen checkpoints, 2,112,576 rows)
    mv._RUN_DIR = run_dir
    g0 = mv.replay_g0(data, cfg)
    checks.add("g0_c4_replay", {"n_checkpoints": 6, "rows": 2112576, "flips": 0, "max_abs_prob_diff<=1e-5": True, "all_passed": True},
               {"n_checkpoints": g0["n_checkpoints"], "rows": g0["total_rows"], "flips": g0["total_flips"],
                "max_abs_prob_diff": g0["max_abs_prob_diff"], "all_passed": g0["all_passed"]},
               bool(g0["all_passed"] and g0["total_rows"] == 2112576 and g0["total_flips"] == 0 and g0["max_abs_prob_diff"] <= 1e-5),
               note="new entry built G0 explicitly; reloaded M3 C4 checkpoints; compared per-key with saved M3 per-run and OOF predictions")

    # ---------- 7) temp-copy fault injection
    fault: Dict[str, Any] = {}
    f = "fold_a"
    val_export = ma.export_actual_batches(views["G1a"][f][1], f, "val")
    other_keys = set(zip(man[man.fold != f].session.astype(str), man[man.fold != f].record.astype(int)))
    # 7a unsorted actual order (swap two windows' rows)
    act_unsorted = val_export.copy()
    tgt = sorted(act_unsorted.target_order.unique())
    i0 = act_unsorted.index[act_unsorted.target_order == tgt[0]][0]
    i1 = act_unsorted.index[act_unsorted.target_order == tgt[1]][0]
    row0 = act_unsorted.loc[i0].copy()
    act_unsorted.loc[i0] = act_unsorted.loc[i1]
    act_unsorted.loc[i1] = row0
    c = ma.compare_val_export(act_unsorted, man, f, other_keys)
    fault["unsorted_order"] = {"rejected": not c["passed"], "order_exact": c["order_exact"],
                               "first_order_diff": c["first_order_diff"]}
    # 7b wrong window
    act_win = val_export.copy()
    act_win.loc[0, "avail_window"] = "1999-01-01 00:00:00"
    c = ma.compare_val_export(act_win, man, f, other_keys)
    fault["wrong_window"] = {"rejected": not c["passed"], "avail_window_mismatch": c["avail_window_mismatch"]}
    # 7c duplicate key
    act_dup = pd.concat([val_export, val_export.iloc[[0]]], ignore_index=True)
    c = ma.compare_val_export(act_dup, man, f, other_keys)
    fault["duplicate_key"] = {"rejected": not c["passed"], "duplicate_actual": c["duplicate_actual"], "extra": c["extra"]}
    # 7d nonzero service attrs (temp copy of one view)
    bad_views = [deep_copy_view(v) for v in views["G1a"][f][0][:2]]
    bad_views[0]["x_dict"]["service"][0, 0] = 1.0
    sz = service_zero_check(bad_views)
    fault["nonzero_service_attrs"] = {"rejected": not sz["all_zero"], "bad": sz["bad"]}
    # 7e wrong weights: (i) wrong arch refused (above); (ii) perturbed G0 weights fail replay
    sd = torch.load(c4_ckpt, map_location="cpu", weights_only=True)
    k0 = list(sd.keys())[0]
    sd_bad = {k: v.clone() for k, v in sd.items()}
    sd_bad[k0] = sd_bad[k0] + 1.0
    with tempfile.TemporaryDirectory(prefix="m4b_badw_") as td:
        badp = Path(td) / "bad.pt"
        torch.save(sd_bad, badp)
        rep, info = ma.load_and_replay(badp, mv.c4_cand(), views["G0"][f][1], 42, expected_architecture_name="G0")
        rp = pd.DataFrame({"session": [k[0] for k in rep["keys"]], "record": [int(k[1]) for k in rep["keys"]]})
        for i, col in enumerate(mv.PROB_COLS):
            rp[col + "_r"] = rep["probs"][:, i]
        saved_here = g0_saved[g0_saved["fold"].astype(str) == f] if "fold" in g0_saved.columns else g0_saved
        j = saved_here.merge(rp, on=["session", "record"], validate="one_to_one")
        md = float(np.max(np.abs(j[mv.PROB_COLS].to_numpy(dtype=np.float64)
                                 - j[[col + "_r" for col in mv.PROB_COLS]].to_numpy(dtype=np.float64))))
        fl = int((j[mv.PROB_COLS].to_numpy().argmax(axis=1)
                  != j[[col + "_r" for col in mv.PROB_COLS]].to_numpy().argmax(axis=1)).sum())
        rejected = bool(fl > 0 or md > 1e-5)
        fault["wrong_weights_perturbed"] = {"rejected": rejected, "flips": fl, "max_abs_prob_diff": md,
                                            "tolerance": 1e-5, "perturbed_tensor": k0}
    checks.add("fault_injection_rejected", {"unsorted_order": True, "wrong_window": True, "duplicate_key": True,
                                           "nonzero_service_attrs": True, "wrong_weights_perturbed": True},
               {k: v["rejected"] for k, v in fault.items()}, all(v["rejected"] for v in fault.values()),
               detail=fault)
    details["fault_injection"] = fault

    # 7f storage-order-only sorted passes: temp copy with reversed fit/val storage order
    storage = {}
    with tempfile.TemporaryDirectory(prefix="m4b_storage_") as td:
        td = Path(td)
        prep = td / "prepared"; prep.mkdir()
        src_prep = ROOT / frozen["m3"]["prepared_dir"]
        for p in src_prep.iterdir():
            if p.name == "fold_fold_a_prepared.pkl":
                continue
            (prep / p.name).symlink_to(p)
        with open(src_prep / "fold_fold_a_prepared.pkl", "rb") as fh:
            pf = pickle.load(fh)
        pf2 = dict(pf)
        pf2["graphs_fit"] = list(reversed(pf["graphs_fit"]))
        pf2["graphs_val"] = list(reversed(pf["graphs_val"]))
        with open(prep / "fold_fold_a_prepared.pkl", "wb") as fh:
            pickle.dump(pf2, fh, protocol=pickle.HIGHEST_PROTOCOL)
        data2 = m3t.load_prepared_data(td)
        raw_order_new = [int(g.get("target_order", 0)) for g in data2["folds"]["fold_a"]["graphs_fit"]]
        cand = dict(cfg["candidates"]["G1a"])
        vf2, vv2, _ = m3t.build_view_pair(data2["folds"]["fold_a"]["graphs_fit"], data2["folds"]["fold_a"]["graphs_val"], cand)
        dig_same = ([ma.digest_view(v) for v in vf2] == [ma.digest_view(v) for v in views["G1a"]["fold_a"][0]]
                    and [ma.digest_view(v) for v in vv2] == [ma.digest_view(v) for v in views["G1a"]["fold_a"][1]])
        exp2 = ma.export_actual_batches(vv2, "fold_a", "val")
        c2 = ma.compare_val_export(exp2, man, "fold_a", other_keys)
        storage = {"temp_copy_storage_order_reversed": True,
                   "raw_storage_target_order_sorted": bool(raw_order_new == sorted(raw_order_new)),
                   "raw_storage_first3_target_order": raw_order_new[:3],
                   "views_digest_identical_after_resort": bool(dig_same),
                   "alignment_passes_after_resort": c2["passed"],
                   "passed": bool(dig_same and c2["passed"] and not (raw_order_new == sorted(raw_order_new)))}
        checks.add("storage_order_only_sorted_passes", {"raw_storage_sorted": False, "views_identical": True, "alignment_passes": True},
                   {"raw_storage_target_order_sorted": storage["raw_storage_target_order_sorted"],
                    "views_digest_identical_after_resort": storage["views_digest_identical_after_resort"],
                    "alignment_passes_after_resort": storage["alignment_passes_after_resort"]},
                   storage["passed"], note="temp copy of prepared cache with reversed disk order; entry sorts by target_order and reproduces identical views/batches")
    details["storage_order_test"] = storage

    # 7g validation numeric perturbation must not change training inputs or fits
    vf, vv = views["G1a"]["fold_a"]
    cand = {"id": "G1a", "architecture": "G1a", "model": "gat", "input": "full99", "loss": "ce",
            "selector": "pooled", "training_order": "fixed", "service_view": "zero_attrs"}
    exp_codes = [list(data["batch_vocab"]).index(b) for b in mc.FOLD_VAL_BATCHES["fold_a"]]
    val_pert = []
    for v in vv:
        c = deep_copy_view(v)
        c["x_dict"]["flow"] = c["x_dict"]["flow"] + 1.0
        c["flow_x"] = c["flow_x"] + 1.0
        val_pert.append(c)
    train_digest_before = ma.views_digest(vf)
    t_pt = time.perf_counter()
    res_a = mmodel.train_torch_candidate(vf, vv, cand, 42, fold="fold_a", activity_vocab=data["activity_vocab"],
                                         batch_vocab=data["batch_vocab"], expected_val_batch_codes=exp_codes,
                                         max_epochs=1, patience=1, torch_threads=4, grad_logging=False)
    res_b = mmodel.train_torch_candidate(vf, val_pert, cand, 42, fold="fold_a", activity_vocab=data["activity_vocab"],
                                         batch_vocab=data["batch_vocab"], expected_val_batch_codes=exp_codes,
                                         max_epochs=1, patience=1, torch_threads=4, grad_logging=False)
    train_digest_after = ma.views_digest(vf)
    state_equal = all(torch.equal(res_a["best_state"][k], res_b["best_state"][k]) for k in res_a["best_state"])
    loss_equal = bool(res_a["logs"][0]["train_loss_sup_weighted"] == res_b["logs"][0]["train_loss_sup_weighted"])
    val_pred_diff = float(np.max(np.abs(res_a["predictions"][mv.PROB_COLS].to_numpy(dtype=np.float64)
                                        - res_b["predictions"][mv.PROB_COLS].to_numpy(dtype=np.float64))))
    checks.add("validation_perturbation_invariance", {"train_inputs_unchanged": True, "train_loss_identical": True,
                                                      "state_dict_identical": True, "val_perturbation_elapsed_s": t_pt},
               {"train_inputs_unchanged": train_digest_before == train_digest_after,
                "train_loss_identical": loss_equal, "state_dict_identical": bool(state_equal),
                "val_probs_max_abs_diff": val_pred_diff},
               bool(train_digest_before == train_digest_after and loss_equal and state_equal),
               note="1-epoch G1a fold_a fit with canonical vs +1.0-perturbed validation inputs: train inputs/loss/first-epoch state identical; val scores may change")
    details["validation_perturbation"] = {"state_dict_identical": bool(state_equal), "train_loss_identical": loss_equal,
                                          "val_probs_max_abs_diff": val_pred_diff,
                                          "train_digest_identical": train_digest_before == train_digest_after}

    # ---------- 8) recoverability: task key + temp-run recovery tests
    key_variants = {
        "base": ma.task_key("G1a", "fold_a", 42, protocol_sha, run_id),
        "arch": ma.task_key("G1", "fold_a", 42, protocol_sha, run_id),
        "fold": ma.task_key("G1a", "fold_b", 42, protocol_sha, run_id),
        "seed": ma.task_key("G1a", "fold_a", 2027, protocol_sha, run_id),
        "protocol": ma.task_key("G1a", "fold_a", 42, "0" * 64, run_id),
    }
    checks.add("task_key_binds_arch_fold_seed_protocol", "all distinct", len(set(key_variants.values())) == len(key_variants),
               len(set(key_variants.values())) == len(key_variants), detail=key_variants)
    recovery: Dict[str, Any] = {"note": "temp run dirs, test budget max_epochs=1, G1a fold_a seed 42; no official artifacts"}
    try:
        tmp = Path(tempfile.mkdtemp(prefix="m4b_recovery_"))
        runA = tmp / "runA"
        base_cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_train.py"), "--config", str(cfg_path),
                    "--seeds", "42", "--folds", "fold_a", "--architectures", "G1a", "--test-budget", "1"]
        r1 = subprocess.run(base_cmd + ["--run-dir", str(runA)], cwd=str(ROOT), capture_output=True, text=True)
        recA = {k: sha(runA / "arch" / p) for k, p in {
            "checkpoint": "checkpoints/G1a/fold_a_seed_42.pt", "log": "logs/G1a/fold_a_seed_42.jsonl",
            "pred": "predictions/per_run/G1a/fold_a_seed_42.parquet", "result": "results/G1a/fold_a_seed_42.json"}.items()}
        # (a) completed task skipped only after re-verification
        t_skip = time.perf_counter()
        r2 = subprocess.run(base_cmd + ["--run-dir", str(runA), "--resume"], cwd=str(ROOT), capture_output=True, text=True)
        recA2 = {k: sha(runA / "arch" / p) for k, p in {
            "checkpoint": "checkpoints/G1a/fold_a_seed_42.pt", "log": "logs/G1a/fold_a_seed_42.jsonl",
            "pred": "predictions/per_run/G1a/fold_a_seed_42.parquet", "result": "results/G1a/fold_a_seed_42.json"}.items()}
        skip_ok = bool(r1.returncode == 0 and r2.returncode == 0 and "SKIP verified complete" in r2.stdout
                       and recA == recA2 and time.perf_counter() - t_skip < 20)
        recovery["completed_skip_after_reverify"] = {"clean_rc": r1.returncode, "resume_rc": r2.returncode,
                                                     "skip_logged": "SKIP verified complete" in r2.stdout,
                                                     "hashes_unchanged": recA == recA2,
                                                     "resume_elapsed_s": round(time.perf_counter() - t_skip, 2), "passed": skip_ok,
                                                     "stdout_tail": r2.stdout.strip().splitlines()[-4:]}
        # (b) corrupted completed task: detect, archive, restart from same seed, reproduce clean weights
        runB = tmp / "runB"; shutil.copytree(runA, runB)
        cp = runB / "arch/checkpoints/G1a/fold_a_seed_42.pt"
        b = bytearray(cp.read_bytes()); b[len(b) // 2] ^= 0xFF; cp.write_bytes(bytes(b))
        r3 = subprocess.run(base_cmd + ["--run-dir", str(runB), "--resume"], cwd=str(ROOT), capture_output=True, text=True)
        recB = {k: sha(runB / "arch" / p) for k, p in {
            "checkpoint": "checkpoints/G1a/fold_a_seed_42.pt", "log": "logs/G1a/fold_a_seed_42.jsonl",
            "pred": "predictions/per_run/G1a/fold_a_seed_42.parquet", "result": "results/G1a/fold_a_seed_42.json"}.items()}
        failB = list((runB / "arch/failures").glob("G1a_fold_a_seed_42_*")) if (runB / "arch/failures").exists() else []
        logB_same = normalized_log(runB / "arch/logs/G1a/fold_a_seed_42.jsonl") == normalized_log(runA / "arch/logs/G1a/fold_a_seed_42.jsonl")
        corrupt_ok = bool(r3.returncode == 0 and "archived invalid/partial" in r3.stdout and failB
                          and recB["checkpoint"] == recA["checkpoint"] and recB["pred"] == recA["pred"] and logB_same)
        recovery["corrupt_completed_restarts_same_seed"] = {"rc": r3.returncode, "archived": [str(p.name) for p in failB],
                                                            "checkpoint_identical_to_clean": recB["checkpoint"] == recA["checkpoint"],
                                                            "log_identical_to_clean_excluding_timings": logB_same,
                                                            "pred_identical_to_clean": recB["pred"] == recA["pred"],
                                                            "stdout_tail": r3.stdout.strip().splitlines()[-5:], "passed": corrupt_ok}
        # (c) interrupted partial task (log+checkpoint kept, result/order/pred missing): archive keeps logs, restart same seed
        runC = tmp / "runC"; shutil.copytree(runA, runC)
        for rel in ("results/G1a/fold_a_seed_42.json", "order_traces/G1a/fold_a_seed_42.json",
                    "predictions/per_run/G1a/fold_a_seed_42.parquet"):
            (runC / "arch" / rel).unlink()
        r4 = subprocess.run(base_cmd + ["--run-dir", str(runC), "--resume"], cwd=str(ROOT), capture_output=True, text=True)
        recC = {k: sha(runC / "arch" / p) for k, p in {
            "checkpoint": "checkpoints/G1a/fold_a_seed_42.pt", "log": "logs/G1a/fold_a_seed_42.jsonl",
            "pred": "predictions/per_run/G1a/fold_a_seed_42.parquet", "result": "results/G1a/fold_a_seed_42.json"}.items()}
        failC = list((runC / "arch/failures").glob("G1a_fold_a_seed_42_*")) if (runC / "arch/failures").exists() else []
        kept_logs = any(any((p / "logs").rglob("*.jsonl")) for p in failC)
        logC_same = normalized_log(runC / "arch/logs/G1a/fold_a_seed_42.jsonl") == normalized_log(runA / "arch/logs/G1a/fold_a_seed_42.jsonl")
        partial_ok = bool(r4.returncode == 0 and "archived invalid/partial" in r4.stdout and kept_logs
                          and recC["checkpoint"] == recA["checkpoint"] and recC["pred"] == recA["pred"] and logC_same)
        recovery["interrupted_partial_restarts_keeps_logs"] = {"rc": r4.returncode, "archived": [str(p.name) for p in failC],
                                                               "failure_log_kept": kept_logs,
                                                               "checkpoint_identical_to_clean": recC["checkpoint"] == recA["checkpoint"],
                                                               "log_identical_to_clean_excluding_timings": logC_same,
                                                               "pred_identical_to_clean": recC["pred"] == recA["pred"],
                                                               "stdout_tail": r4.stdout.strip().splitlines()[-5:], "passed": partial_ok}
        checks.add("recovery_completed_skip_after_reverify", True, skip_ok, skip_ok, detail=recovery["completed_skip_after_reverify"])
        checks.add("recovery_corrupt_completed_restarts_same_seed", True, corrupt_ok, corrupt_ok, detail=recovery["corrupt_completed_restarts_same_seed"])
        checks.add("recovery_interrupted_partial_keeps_logs_restarts", True, partial_ok, partial_ok, detail=recovery["interrupted_partial_restarts_keeps_logs"])
        recovery["temp_root"] = str(tmp)
        recovery["all_passed"] = bool(skip_ok and corrupt_ok and partial_ok)
    except Exception as exc:
        import traceback
        recovery["error"] = f"{type(exc).__name__}: {exc}"
        recovery["traceback_tail"] = traceback.format_exc().splitlines()[-8:]
        recovery["all_passed"] = False
        checks.add("recovery_tests", True, False, False, detail=recovery)
    details["recovery"] = recovery

    # ---------- 9) summary preflight.json
    all_passed = len(checks.failed) == 0
    out = {
        "generated_at": now_iso(), "run_id": run_id, "run_dir": str(run_dir),
        "protocol": str(cfg_path.relative_to(ROOT)), "protocol_sha256": protocol_sha,
        "config_snapshot_sha256": sha(snap), "all_passed": bool(all_passed),
        "n_checks": len(checks.rows), "n_failed": len(checks.failed), "failed": checks.failed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checks": checks.rows,
        "models": {a: models_info[a] for a in ARCHS},
        "architecture_mismatch_refusal": mismatch,
        "gradient_branch_evidence": grad_evidence,
        "no_incoming_supervised_flows": noinc,
        "no_incoming_supervised_total": total_noinc_sup,
        "input_alignment": {k: v for k, v in align.items()},
        "input_equivalence": {f: {s: eq["folds"][f][s] for s in ("fit", "val")} for f in FOLDS},
        "g0_replay": {k: g0[k] for k in ("all_passed", "n_checkpoints", "total_rows", "total_flips", "max_abs_prob_diff", "rows_match_expected")},
        "fault_injection": fault,
        "storage_order_test": storage,
        "validation_perturbation": details["validation_perturbation"],
        "recovery": recovery,
        "existing_checks": details["existing_checks"],
        "notes": [
            "Preflight is read-only on frozen M3/M4-A data; temp copies are used only for fault injection and recovery tests.",
            "Validation labels are used for early stopping (M3 recipe); two folds share sessions/hosts/services.",
            "No G2 / homograph / G1_no_graph / no-service / VM / online / long / full retrain / M5 training was started.",
            "G0 is replay-only: 6 frozen C4 checkpoints; no G0 retraining.",
        ],
    }
    (run_dir / "preflight.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# M4-B preflight", "", f"- generated: {out['generated_at']}", f"- protocol sha256: `{protocol_sha}`",
          f"- **all_passed: {all_passed}** ({len(checks.rows)} checks, {len(checks.failed)} failed)", f"- elapsed: {out['elapsed_s']} s", "",
          "| check | passed |", "|---|---|"]
    for r in checks.rows:
        md.append(f"| {r['check']} | {r['passed']} |")
    (run_dir / "preflight.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": all_passed, "n_checks": len(checks.rows), "n_failed": len(checks.failed),
                      "failed": checks.failed, "elapsed_s": out["elapsed_s"],
                      "g0_replay": out["g0_replay"], "mismatch_refusal": {k: v["refused"] for k, v in mismatch.items()},
                      "fault_rejected": {k: v["rejected"] for k, v in fault.items()},
                      "recovery": {k: recovery.get(k, {}).get("passed") if isinstance(recovery.get(k), dict) else recovery.get(k)
                                   for k in ("completed_skip_after_reverify", "corrupt_completed_restarts_same_seed",
                                             "interrupted_partial_keeps_logs_restarts")},
                      "no_incoming_supervised_total": total_noinc_sup}, ensure_ascii=False, indent=2), flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
