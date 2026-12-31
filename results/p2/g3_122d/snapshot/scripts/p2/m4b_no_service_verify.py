#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verification / independent review for the 121 G1_no_service run.

Modes:
  --mode task   --fold F --seed S : verify one new task from artifacts + weights
  --mode pilot  : verify seed42 A/B, write pilot_verification.json + pilot_report.json
  --mode all    : verify 6 new + reload 6 G1 baseline + 120B reuse; write technical_verification.json
  --mode review : read-only independent recomputation from weights + per-row tables;
                  log written OUTSIDE the run dir; writes independent_review.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_metrics as mm  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_no_service_arch as ns  # noqa: E402
from scripts.p2 import m4b_no_service_common as nsc  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402

ARCH = ns.ARCH
FOLDS = nsc.FOLDS
SEEDS = nsc.SEEDS
PILOT_SEED = 42


def task_paths(run_dir: Path, fold: str, seed: int) -> Dict[str, Path]:
    arch = run_dir / "arch"
    return {
        "result": arch / "results" / ARCH / f"{fold}_seed_{seed}.json",
        "log": arch / "logs" / ARCH / f"{fold}_seed_{seed}.jsonl",
        "pred": arch / "predictions" / "per_run" / ARCH / f"{fold}_seed_{seed}.parquet",
        "checkpoint": arch / "checkpoints" / ARCH / f"{fold}_seed_{seed}.pt",
        "order_trace": arch / "order_traces" / ARCH / f"{fold}_seed_{seed}.json",
        "identity": arch / "identity" / ARCH / f"{fold}_seed_{seed}.json",
        "audit": arch / "audits" / ARCH / f"{fold}_seed_{seed}.json",
        "input_audit": arch / "audits" / "input_adapter" / f"{fold}_seed_{seed}.json",
    }


def verify_epoch_order_evidence(trace: Mapping[str, Any], plan: Mapping[str, Any],
                                epochs_run: Any) -> Dict[str, Any]:
    """Recompute per-epoch actual order evidence from disk (122A P2).

    The compact window-index sequence is indices into the verified plan order;
    the verifier rebuilds each epoch's fingerprint digest from that sequence and
    the expected plan fingerprints, then checks the stored digests and the
    expected plan digest.  Old 121 traces (no order_evidence_version>=2) are
    legacy evidence and are not required to contain per-epoch records.
    """
    ver = int(trace.get("order_evidence_version", 1) or 1)
    if ver < 2:
        return {"passed": None, "legacy": True, "version": ver,
                "note": "legacy trace (121): per-epoch actual sequence not recorded; plan/first-last3/aggregate flags only"}
    fps = list(plan.get("fingerprints", []))
    n = len(fps); exp_digest = plan.get("epoch_digest")
    issues: List[str] = []
    actual = trace.get("actual_epochs")
    try:
        n_epochs = int(epochs_run)
    except Exception:  # noqa: BLE001
        n_epochs = -1
    if not isinstance(actual, list):
        issues.append("missing actual_epochs list")
    elif len(actual) != n_epochs:
        issues.append(f"actual_epochs length {len(actual)} != epochs_run {n_epochs}")
    if isinstance(actual, list):
        for i, ep in enumerate(actual):
            if not isinstance(ep, Mapping):
                issues.append(f"epoch[{i}] not an object"); continue
            if int(ep.get("epoch", -1)) != i + 1:
                issues.append(f"epoch[{i}] epoch number {ep.get('epoch')} != {i + 1}")
            if int(ep.get("n_forwards", -1)) != n:
                issues.append(f"epoch[{i}] n_forwards {ep.get('n_forwards')} != {n}")
            seq = ep.get("window_index_sequence")
            if not isinstance(seq, list) or len(seq) != n:
                issues.append(f"epoch[{i}] window_index_sequence length/type invalid")
                continue
            if any((not isinstance(x, int)) or x < 0 or x >= n for x in seq):
                issues.append(f"epoch[{i}] window_index_sequence has out-of-range/non-int values")
                continue
            if seq != list(range(n)):
                issues.append(f"epoch[{i}] actual window order differs from fixed planned order")
            rec_fps = [fps[j] for j in seq]
            rec_digest = hashlib.sha256("\n".join(rec_fps).encode()).hexdigest()
            rec_seq_digest = hashlib.sha256(",".join(map(str, seq)).encode()).hexdigest()
            if rec_digest != ep.get("fingerprint_digest"):
                issues.append(f"epoch[{i}] fingerprint_digest does not match reconstructed sequence")
            if rec_digest != exp_digest:
                issues.append(f"epoch[{i}] reconstructed fingerprint digest != expected planned epoch digest")
            if rec_seq_digest != ep.get("window_sequence_digest"):
                issues.append(f"epoch[{i}] window_sequence_digest does not match sequence")
            if ep.get("expected_fingerprint_digest") != exp_digest:
                issues.append(f"epoch[{i}] stored expected_fingerprint_digest != plan epoch digest")
            if ep.get("matches_plan") is not True:
                issues.append(f"epoch[{i}] matches_plan is not True")
        try:
            ev_sha = adapter.epochs_evidence_digest(actual)
            if trace.get("actual_epochs_sha256") != ev_sha:
                issues.append("actual_epochs_sha256 does not bind actual_epochs")
        except Exception as exc:  # noqa: BLE001
            issues.append(f"failed to digest actual_epochs: {type(exc).__name__}: {exc}")
    return {"passed": bool(not issues), "legacy": False, "version": ver,
            "n_epochs": len(actual) if isinstance(actual, list) else None,
            "n_issues": len(issues), "issues": issues[:10],
            "actual_epochs_sha256": trace.get("actual_epochs_sha256"),
            "note": "per-epoch actual order recomputed from compact window_index_sequence + expected plan fingerprints"}


def frozen_121_task(paths, run_dir, fold, seed):
    """Only an exact copy of a pinned task may use aggregate evidence."""
    if fold not in FOLDS or seed not in SEEDS:
        return False
    index = nsc.RUN_DIR / "checksums.txt"
    if not index.is_file() or nsc.sha(index) != "0f6de3e289a1e85ce73601ac0fcc3213f3ab568101b3c3d55ddab45ffe81b0a6":
        return False
    known = {name: h for h, name in (line.split(maxsplit=1) for line in index.read_text().splitlines())}
    return paths == task_paths(run_dir, fold, seed) and all(
        known.get(str(p.relative_to(run_dir))) == nsc.sha(p) for p in paths.values())


def check_new_order(trace, audit, inputs, plan, epochs, fold, seed, task_key):
    """Require v2 in all three independent records, including task identity."""
    errors = []
    for name, doc in (("trace", trace), ("audit", audit), ("input_adapter", inputs)):
        identity = doc.get("task", {}) if name == "input_adapter" else doc
        if identity.get("fold") != fold or identity.get("seed") != seed:
            errors.append(name + ".fold/seed")
        if name != "input_adapter" and doc.get("task_key") != task_key:
            errors.append(name + ".task_key")
        if doc.get("order_evidence_version") != 2:
            errors.append(name + ".order_evidence_version")
        if doc.get("order_epoch_evidence_passed") is not True:
            errors.append(name + ".order_epoch_evidence_passed")
        if not doc.get("actual_epochs_sha256") or doc["actual_epochs_sha256"] != trace.get("actual_epochs_sha256"):
            errors.append(name + ".actual_epochs_sha256")
    if inputs.get("actual_epochs") != trace.get("actual_epochs"):
        errors.append("input_adapter.actual_epochs")
    if epochs <= 0 or trace.get("epochs_run") != epochs or audit.get("epochs_run") != epochs:
        errors.append("epochs_run")
    if not errors:
        try:
            return verify_epoch_order_evidence(trace, plan, epochs)
        except (ValueError, TypeError, OverflowError) as exc:
            errors.append(str(exc))
    return {"passed": False, "legacy": False, "issues": errors}


def _reload_log(path: Path) -> Dict[str, Any]:
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"n": len(recs), "records": recs}


def _early_stop_from_log(recs: List[Mapping[str, Any]]) -> Dict[str, Any]:
    best_sel = -float("inf"); best_epoch = 0; bad = 0; expected_epochs = []
    for e, r in enumerate(recs, 1):
        sel = float(r["selector_value"])
        improved = bool(sel > best_sel + 1e-5)
        expected_epochs.append({"epoch": e, "selector_value": sel, "improved": improved})
        if improved:
            best_sel = sel; best_epoch = e; bad = 0
        else:
            bad += 1
        if bool(r.get("improved", improved)) != improved:
            return {"ok": False, "reason": f"log improved flag mismatch at epoch {e}"}
        if r.get("selector_name") != "pooled":
            return {"ok": False, "reason": f"selector {r.get('selector_name')} != pooled"}
        if e < len(recs) and bad >= 6:
            return {"ok": False, "reason": f"patience exceeded at epoch {e} but training continued"}
        if bad >= 6:
            break
    return {"ok": True, "best_epoch": best_epoch, "best_selector": best_sel,
            "epochs_run": len(recs), "bad_epochs_at_end": bad,
            "stop_reason": "early_stop" if bad >= 6 else "max_epochs"}


def verify_task(fold: str, seed: int, run_dir: Path, data: Mapping[str, Any], cfg: Mapping[str, Any],
                man: pd.DataFrame, protocol_sha: str, run_id: str,
                bound: Optional[Mapping[str, Any]] = None, require_official: bool = False) -> Dict[str, Any]:
    failed: List[str] = []
    summary: Dict[str, Any] = {}
    first_diff: Optional[Dict[str, Any]] = None
    paths = task_paths(run_dir, fold, seed)
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        return {"passed": False, "failed": [f"missing:{','.join(missing)}"], "summary": summary,
                "first_diff": {"key": "missing", "expected": [], "actual": missing}}
    bound = bound or {"architecture": ARCH, "detail": {}, "input_digests": {}}
    try:
        v = adapter.build_verified_views(ns, data, fold, bound, task={"fold": fold, "seed": int(seed)})
    except adapter.InputMismatch as exc:
        return {"passed": False, "failed": ["input_digest"], "summary": summary,
                "first_diff": exc.first_diff, "error": str(exc)}
    views_val = v["views_val"]
    expected_combined = v["combined_digest"]
    rj = json.loads(paths["result"].read_text(encoding="utf-8"))
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    ident = json.loads(paths["identity"].read_text(encoding="utf-8"))
    trace = json.loads(paths["order_trace"].read_text(encoding="utf-8"))
    input_audit = json.loads(paths["input_audit"].read_text(encoding="utf-8"))
    pred = pd.read_parquet(paths["pred"])
    # identity + task binding
    try:
        ns.verify_identity(ident, fold=fold, seed=int(seed), protocol_sha256=protocol_sha,
                           weight_sha256=nsc.sha(paths["checkpoint"]), run_id=run_id,
                           input_digest_value=expected_combined)
    except ns.IdentityMismatch as exc:
        failed.append("identity"); first_diff = first_diff or {"key": "identity", "error": str(exc)}
    if rj.get("task_key") != ns.task_key(fold, int(seed), protocol_sha, run_id):
        failed.append("result_task_key")
    if rj.get("input_digest") != expected_combined:
        failed.append("result_input_digest")
    if rj.get("trainer_input_digest_first_epoch") != input_audit.get("trainer_input_digest_actual_first_epoch"):
        failed.append("trainer_input_digest_mismatch")
    if not input_audit.get("trainer_input_digest_matches_verified_views"):
        failed.append("trainer_input_digest_not_verified")
    # weights reload + replay of the same verified validation views
    try:
        rep, info = ns.load_and_replay(paths["checkpoint"], paths["identity"], views_val, fold=fold,
                                       seed=int(seed), protocol_sha256=protocol_sha, run_id=run_id,
                                       input_digest_value=expected_combined)
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "failed": failed + ["reload_replay"], "summary": summary,
                "first_diff": {"key": "reload_replay", "error": f"{type(exc).__name__}: {exc}"}}
    keys = [tuple(k) for k in rep["keys"]]
    rp = pd.DataFrame({"session": [str(k[0]) for k in keys], "record": [int(k[1]) for k in keys]})
    for i, c in enumerate(ns.PROB_COLS):
        rp[c] = rep["probs"][:, i].astype(np.float64)
    rp["y_r"] = rep["y"].astype(int)
    rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
    d = pred.copy(); d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
    j = d.merge(rp, on=["session", "record"], how="inner", validate="one_to_one", suffixes=("", "_r"))
    max_prob_diff = float(np.max(np.abs(j[ns.PROB_COLS].to_numpy(dtype=np.float64)
                                        - j[[c + "_r" for c in ns.PROB_COLS]].to_numpy(dtype=np.float64)))) if len(j) == len(d) else float("nan")
    flips = int((j[ns.PROB_COLS].to_numpy().argmax(axis=1) != j["pred"].to_numpy(dtype=int)).sum()) if len(j) == len(d) else -1
    y_mis = int((j["y"].astype(int).to_numpy() != j["y_r"].to_numpy(dtype=int)).sum()) if len(j) == len(d) else -1
    if not (len(j) == len(d) and np.isfinite(max_prob_diff) and max_prob_diff <= 1e-5 and flips == 0 and y_mis == 0):
        failed.append("replay_tolerance")
        first_diff = first_diff or {"key": "replay", "expected": {"flips": 0, "max_abs_prob_diff": 0.0},
                                    "actual": {"flips": flips, "max_abs_prob_diff": max_prob_diff}}
    summary.update({"max_abs_prob_diff": max_prob_diff, "class_flips": flips, "y_mismatch": y_mis,
                    "n_replay": int(len(j)), "n_saved": int(len(d))})
    # prediction schema / keys / support
    pv = ns.verify_prediction_table(paths["pred"], man, fold, int(seed))
    if not pv["passed"]:
        failed.append("prediction_table")
        first_diff = first_diff or {"key": "prediction_table", "expected": "passed", "actual": pv}
    summary["prediction_table"] = pv
    # log / early stopping
    log = _reload_log(paths["log"])
    es = _early_stop_from_log(log["records"])
    if not es.get("ok"):
        failed.append("early_stop_reconstruct")
        first_diff = first_diff or {"key": "early_stop", "expected": "consistent", "actual": es}
    else:
        if int(es["best_epoch"]) != int(rj.get("best_epoch", -1)):
            failed.append("best_epoch_mismatch")
            first_diff = first_diff or {"key": "best_epoch", "expected": es["best_epoch"], "actual": rj.get("best_epoch")}
        if int(es["epochs_run"]) != int(rj.get("epochs_run", -1)):
            failed.append("epochs_run_mismatch")
            first_diff = first_diff or {"key": "epochs_run", "expected": es["epochs_run"], "actual": rj.get("epochs_run")}
    summary.update({"best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
                    "best_selector_value": rj.get("best_selector_value"), "early_stop": es})
    # baseline replay equivalence at task level: saved predictions vs replay (done) and label support
    y_saved = d["y"].to_numpy(dtype=int)
    if not pv.get("passed"):
        pass
    # audit / branch / parameter checks
    if not audit.get("first_real_training_batch_ok"):
        failed.append("first_real_training_batch")
        first_diff = first_diff or {"key": "first_real_training_batch", "expected": "ok", "actual": audit.get("first_real_training_batch_update")}
    if not audit.get("no_service_gat_modules"):
        failed.append("no_service_modules")
    if not audit.get("hook_counts_match"):
        failed.append("hook_counts")
        first_diff = first_diff or {"key": "hook_counts", "expected": audit.get("hook_counts_expected"), "actual": audit.get("hook_counts_actual")}
    if not audit.get("parameters_ok"):
        failed.append("parameters")
        first_diff = first_diff or {"key": "parameters", "expected": "ok", "actual": audit.get("init_equivalence", {}).get("no_service")}
    if not audit.get("actual_forward_order_all_epochs_match"):
        failed.append("forward_order")
    if not trace.get("all_epochs_match"):
        failed.append("order_trace")
    # A missing version cannot grant the historical exception.
    key = ns.task_key(fold, int(seed), protocol_sha, run_id)
    plan = adapter.expected_forward_plan(v["views_fit"])
    if frozen_121_task(paths, run_dir, fold, seed):
        ev = {"passed": None, "legacy": True, "version": 1,
              "note": "Frozen 121 artifacts. No per-epoch sequence available."}
    else:
        ev = check_new_order(trace, audit, input_audit, plan, log["n"], fold, seed, key)
        if not ev["passed"]:
            failed.append("order_epoch_evidence")
            first_diff = first_diff or {"key": "order_epoch_evidence", "issues": ev["issues"][:4]}
    summary["order_epoch_evidence"] = ev
    summary["forward_order_all_epochs_match"] = bool(audit.get("actual_forward_order_all_epochs_match"))
    summary["first_real_training_batch_ok"] = bool(audit.get("first_real_training_batch_ok"))
    summary["no_service_gat_modules"] = bool(audit.get("no_service_gat_modules"))
    summary["hook_counts_match"] = bool(audit.get("hook_counts_match"))
    # macro metrics from saved predictions
    st = nsc.stats(y_saved, d["pred"].to_numpy(dtype=int))
    summary["macro_f1"] = st["macro_f1"]; summary["accuracy"] = st["accuracy"]; summary["n"] = st["n"]
    summary["support"] = {str(i): int(v) for i, v in enumerate(st["support"])}
    return {"passed": len(failed) == 0, "failed": failed, "first_diff": first_diff, "summary": summary,
            "fold": fold, "seed": int(seed), "task": {"fold": fold, "seed": int(seed)},
            "checkpoint": {"path": str(paths["checkpoint"].relative_to(run_dir)),
                                                                      "sha256": nsc.sha(paths["checkpoint"])}}


def _weight_hashes(run_dir: Path) -> Dict[str, Optional[str]]:
    """Hashes of checkpoints that exist at report time (the pilot batch)."""
    out = {}
    for seed in SEEDS:
        for fold in FOLDS:
            p = task_paths(run_dir, fold, seed)["checkpoint"]
            if p.exists():
                out[f"{fold}|{seed}"] = nsc.sha(p)
    return out


def verify_pilot(data: Mapping[str, Any], cfg: Mapping[str, Any], run_dir: Path, protocol_sha: str,
                 run_id: str, bound: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if bound is None:
        import scripts.p2.m4b_no_service_train as train_mod
        bound = train_mod.load_bound(run_dir, ns) or {"architecture": ARCH, "detail": {}, "input_digests": {}}
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    tasks = []
    for fold in FOLDS:
        r = verify_task(fold, PILOT_SEED, run_dir, data, cfg, man, protocol_sha, run_id, bound)
        tasks.append(r)
    g1 = json.loads((run_dir / "m4b_no_service_g1_replay.json").read_text(encoding="utf-8"))
    reuse = json.loads((run_dir / "m4b_no_service_g1_no_graph_reuse.json").read_text(encoding="utf-8"))
    all_passed = bool(all(t["passed"] for t in tasks) and g1.get("all_passed") and reuse.get("all_passed"))
    out = {"generated_at": nsc.now_iso(), "mode": "pilot", "run_id": run_id, "protocol_sha256": protocol_sha,
           "config_snapshot_sha256": nsc.sha(run_dir / "config_snapshot.yaml"),
           "architecture": ARCH, "exit_code": 0 if all_passed else 1, "all_passed": all_passed,
           "tasks": tasks, "g1_replay": {"all_passed": g1.get("all_passed"), "n_checkpoints": g1.get("n_checkpoints"),
                                         "total_rows": g1.get("total_rows"), "total_flips": g1.get("total_flips"),
                                         "max_abs_prob_diff": g1.get("max_abs_prob_diff"),
                                         "mean_macro_f1": g1.get("mean_macro_f1")},
           "g1_no_graph_reuse": {"all_passed": reuse.get("all_passed"), "total_rows": reuse.get("total_rows")},
           "elapsed_s": round(time.perf_counter() - t0, 2)}
    nsc.write_json(run_dir / "pilot_verification.json", out)
    # pilot report (binding hashes: protocol/config/weights/deps/input digests/detail)
    rep = {"generated_at": nsc.now_iso(), "run_id": run_id, "architecture": ARCH,
           "protocol_sha256": protocol_sha, "config_snapshot_sha256": nsc.sha(run_dir / "config_snapshot.yaml"),
           "test_mode": False, "scope": "first batch: seed 42 fold_a/fold_b (technical gate only; scores do not gate continuation)",
           "tasks": [{"fold": t["task"]["fold"], "seed": t["task"]["seed"], "passed": t["passed"],
                      "summary": t["summary"]} for t in tasks],
           "weight_hashes": _weight_hashes(run_dir),
           "dependencies": nsc.dependency_hashes(cfg),
           "input_digests": dict(bound.get("input_digests", {})),
           "input_digest_detail": bound.get("detail"),
           "train_snapshot_manifest_sha256": nsc.sha(run_dir / "snapshot_manifest_train.json")
           if (run_dir / "snapshot_manifest_train.json").exists() else None,
           "g1_replay": g1, "g1_no_graph_reuse": reuse}
    nsc.write_json(run_dir / "pilot_report.json", rep)
    return out


def verify_baseline(data: Mapping[str, Any], cfg: Mapping[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Read-only re-verification of the G1 baseline replay against existing OOF files."""
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int)
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    g1_views = nsc.g1_views_for_folds(data)
    g1_cand = {"id": "G1", "architecture": "G1", "model": "gat"}
    m4b = ROOT / cfg["frozen_inputs"]["m4b"]["run_dir"]
    out: Dict[str, Any] = {"tasks": [], "total_rows": 0, "total_flips": 0, "max_abs_prob_diff": 0.0,
                           "all_passed": True, "per_seed_f1": {}}
    for seed in SEEDS:
        parts = []
        for fold in FOLDS:
            ckpt = m4b / "arch/checkpoints/G1" / f"{fold}_seed_{seed}.pt"
            rep, _ = ma.load_and_replay(ckpt, g1_cand, g1_views[fold][1], seed, expected_architecture_name="G1")
            saved = pd.read_parquet(m4b / "arch/predictions/per_run/G1" / f"{fold}_seed_{seed}.parquet")
            saved["session"] = saved.session.astype(str); saved["record"] = saved.record.astype(int)
            keys = [tuple(k) for k in rep["keys"]]
            rp = pd.DataFrame({"session": [str(k[0]) for k in keys], "record": [int(k[1]) for k in keys]})
            for i, c in enumerate(ns.PROB_COLS):
                rp[c] = rep["probs"][:, i].astype(np.float32)
            rp["y"] = rep["y"].astype(int); rp["pred"] = rep["probs"].argmax(axis=1).astype(int)
            j = saved.merge(rp, on=["session", "record"], how="inner", validate="one_to_one", suffixes=("", "_r"))
            diff = float(np.max(np.abs(j[ns.PROB_COLS].to_numpy(dtype=np.float64)
                                      - j[[c + "_r" for c in ns.PROB_COLS]].to_numpy(dtype=np.float64)))) if len(j) == len(saved) else float("nan")
            flips = int((j[ns.PROB_COLS].to_numpy().argmax(axis=1) != j["pred_r"].to_numpy()).sum()) if len(j) == len(saved) else -1
            ok = bool(len(j) == len(saved) and flips == 0 and diff <= 1e-5)
            out["tasks"].append({"fold": fold, "seed": int(seed), "n": int(len(j)), "flips": flips,
                                 "max_abs_prob_diff": diff, "passed": ok,
                                 "checkpoint_sha256": nsc.sha(ckpt)})
            out["total_rows"] += int(len(j)); out["total_flips"] += max(flips, 0)
            out["max_abs_prob_diff"] = max(out["max_abs_prob_diff"], diff if np.isfinite(diff) else 0.0)
            out["all_passed"] = bool(out["all_passed"] and ok)
            parts.append(rp.assign(fold=fold))
        d = pd.concat(parts, ignore_index=True).set_index(["session", "record"]).reindex(idx).reset_index()
        p = run_dir / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet"
        if not p.exists():
            out["all_passed"] = False; out["missing_oof"] = str(p); continue
        saved_oof = pd.read_parquet(p)
        saved_oof["session"] = saved_oof.session.astype(str); saved_oof["record"] = saved_oof.record.astype(int)
        mo = saved_oof.set_index(["session", "record"]).reindex(idx)
        rr = d.set_index(["session", "record"]).reindex(idx)
        diff = float(np.max(np.abs(mo[ns.PROB_COLS].to_numpy(dtype=np.float64)
                                  - rr[ns.PROB_COLS].to_numpy(dtype=np.float64)))) if mo["pred"].notna().all() else float("nan")
        flips = int((mo[ns.PROB_COLS].to_numpy().argmax(axis=1) != rr["pred"].to_numpy()).sum()) if mo["pred"].notna().all() else -1
        f1 = nsc.stats(rr["y"].to_numpy(dtype=int), rr["pred"].to_numpy(dtype=int))["macro_f1"]
        out["per_seed_f1"][str(seed)] = {"macro_f1": f1, "flips_vs_saved_oof": flips,
                                         "max_abs_prob_diff_vs_saved_oof": diff,
                                         "passed": bool(flips == 0 and diff <= 1e-5)}
        out["all_passed"] = bool(out["all_passed"] and flips == 0 and diff <= 1e-5)
    out["n_checkpoints"] = len(out["tasks"])
    out["rows_match_expected"] = bool(out["total_rows"] == int(cfg["expected"]["baseline_replay_rows"]))
    out["mean_macro_f1"] = float(np.mean([v["macro_f1"] for v in out["per_seed_f1"].values()]))
    out["mean_macro_f1_expected"] = float(cfg["expected"]["baseline_g1_mean_f1"])
    out["mean_macro_f1_ok"] = bool(abs(out["mean_macro_f1"] - out["mean_macro_f1_expected"]) <= float(cfg["expected"]["baseline_f1_abs_tolerance"]))
    out["all_passed"] = bool(out["all_passed"] and out["rows_match_expected"] and out["mean_macro_f1_ok"])
    return out


def verify_all(data: Mapping[str, Any], cfg: Mapping[str, Any], run_dir: Path, protocol_sha: str,
               run_id: str, bound: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    import scripts.p2.m4b_no_service_train as train_mod
    t0 = time.perf_counter()
    if bound is None:
        bound = train_mod.load_bound(run_dir, ns) or {"architecture": ARCH, "detail": {}, "input_digests": {}}
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    tasks = []
    for seed in SEEDS:
        for fold in FOLDS:
            tasks.append(verify_task(fold, int(seed), run_dir, data, cfg, man, protocol_sha, run_id, bound))
    base = verify_baseline(data, cfg, run_dir)
    reuse = nsc.reuse_g1_no_graph(data, cfg, run_dir) if False else json.loads(
        (run_dir / "m4b_no_service_g1_no_graph_reuse.json").read_text(encoding="utf-8"))
    # verify reused 120B files are byte-identical to source
    src_dir = ROOT / cfg["frozen_inputs"]["m4b_nograph_120b"]["run_dir"]
    reuse_ok = bool(reuse.get("all_passed") and reuse.get("total_rows") == 2112576)
    for seed in SEEDS:
        src = src_dir / "arch/predictions" / f"G1_no_graph_seed_{seed}_oof.parquet"
        dst = run_dir / "arch/predictions" / f"G1_no_graph_seed_{seed}_oof.parquet"
        reuse_ok = reuse_ok and src.exists() and dst.exists() and nsc.sha(src) == nsc.sha(dst)
    all_passed = bool(all(t["passed"] for t in tasks) and base.get("all_passed") and reuse_ok)
    out = {"generated_at": nsc.now_iso(), "mode": "all", "run_id": run_id, "protocol_sha256": protocol_sha,
           "exit_code": 0 if all_passed else 1, "all_passed": all_passed,
           "tasks": tasks, "baseline_replay": base,
           "g1_no_graph_reuse": {"all_passed": reuse_ok, "total_rows": reuse.get("total_rows"),
                                 "source": str(src_dir.relative_to(ROOT))},
           "n_new_tasks_passed": sum(1 for t in tasks if t["passed"]),
           "n_new_tasks": len(tasks), "elapsed_s": round(time.perf_counter() - t0, 2)}
    nsc.write_json(run_dir / "technical_verification.json", out)
    return out


def _preds_for_report(run_dir: Path, man: pd.DataFrame) -> Dict[Any, np.ndarray]:
    import scripts.p2.m4b_nograph_common as nc
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    out: Dict[Any, np.ndarray] = {}
    for seed in SEEDS:
        for arm in ("G1", "G1_no_graph"):
            pth = (run_dir / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet") if arm == "G1" \
                else (run_dir / "arch/predictions" / f"{arm}_seed_{seed}_oof.parquet")
            d = pd.read_parquet(pth)
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
            d = d.set_index(["session", "record"]).reindex(idx)
            if d["pred"].isna().any():
                raise RuntimeError(f"{arm} OOF missing keys for seed {seed}")
            out[(arm, seed)] = d["pred"].to_numpy(dtype=np.int64)
        d = pd.read_parquet(run_dir / "arch/predictions" / f"{ARCH}_seed_{seed}_oof.parquet")
        d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
        d = d.set_index(["session", "record"]).reindex(idx)
        if d["pred"].isna().any():
            raise RuntimeError(f"{ARCH} OOF missing keys for seed {seed}")
        out[(ARCH, seed)] = d["pred"].to_numpy(dtype=np.int64)
    return out


_ED_LABELS = list(ns.CLASSES) + ["ALL_ATTACK", "ALL_CLASSES"]
_DECOMP_FIELDS = [
    "n_support", "both_correct", "only_g1_correct", "only_g1_no_service_correct", "both_wrong",
    "both_miss", "only_g1_miss", "only_g1_no_service_miss", "both_wrong_type",
    "both_wrong_attack_categories_sum", "both_wrong_normal_truth",
    "both_wrong_total_components_sum", "both_wrong_split_sum",
    "both_wrong_split_conserved", "counts_conserve_n_support",
]
_CONV_FIELDS = [
    "n_support", "both_correct", "only_G1_correct", "only_G1_no_service_correct", "both_wrong",
    "both_wrong_both_normal", "both_wrong_G1_normal_no_service_wrong_type",
    "both_wrong_no_service_normal_G1_wrong_type", "both_wrong_both_wrong_attack_type",
    "both_wrong_attack_categories_sum", "both_wrong_normal_truth",
]


def _num_close(saved: Any, expected: Any, tol: float = 1e-9) -> bool:
    if isinstance(expected, (bool, np.bool_)):
        return bool(saved) == bool(expected)
    if saved is None:
        return False
    try:
        if pd.isna(saved):
            return False
    except Exception:  # noqa: BLE001
        pass
    try:
        return abs(float(saved) - float(expected)) <= tol
    except Exception:  # noqa: BLE001
        return False


def _check_decomp_structure(df: pd.DataFrame, name: str) -> List[Dict[str, Any]]:
    """Reject empty labels, missing/extra/duplicate rows and wrong support totals."""
    issues: List[Dict[str, Any]] = []
    only1, only2 = (("only_G1_correct", "only_G1_no_service_correct")
                    if name == "120b_convention" else ("only_g1_correct", "only_g1_no_service_correct"))
    need = ["scope", "seed", "true_class", "n_support", "both_correct",
            only1, only2, "both_wrong"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        return [{"kind": name, "error": "missing columns", "columns": missing}]
    if len(df) != 63:
        issues.append({"kind": name, "error": "expected 63 rows", "actual": int(len(df))})
    if df["true_class"].isna().any() or (df["true_class"].astype(str).str.strip() == "").any():
        issues.append({"kind": name, "error": "empty/NA true_class label"})
    got_labels = set(df["true_class"].astype(str))
    if got_labels != set(_ED_LABELS):
        issues.append({"kind": name, "error": "label set mismatch",
                       "missing": sorted(set(_ED_LABELS) - got_labels),
                       "extra": sorted(got_labels - set(_ED_LABELS))})
    if df.duplicated(["scope", "seed", "true_class"]).any():
        issues.append({"kind": name, "error": "duplicate (scope, seed, true_class) rows",
                       "n_duplicates": int(df.duplicated(["scope", "seed", "true_class"]).sum())})
    if set(df["scope"].astype(str)) != {"per_seed_oof", "fold_a", "fold_b"}:
        issues.append({"kind": name, "error": "scope set mismatch",
                       "actual": sorted(set(df["scope"].astype(str)))})
    try:
        if set(int(x) for x in df["seed"].astype(int)) != set(int(x) for x in SEEDS):
            issues.append({"kind": name, "error": "seed set mismatch"})
    except Exception:  # noqa: BLE001
        issues.append({"kind": name, "error": "non-integer seed"})
    if name == "120b_convention" and "pair" in df.columns and set(df["pair"].astype(str)) != {"G1-G1_no_service"}:
        issues.append({"kind": name, "error": "pair column mismatch"})
    return issues


def _expected_decomposition(preds: Mapping[Any, np.ndarray], y: np.ndarray,
                            man: pd.DataFrame) -> Dict[Tuple[str, int, str], Dict[str, Any]]:
    """Independent expected counts for 63 rows (3 scopes x 3 seeds x 7 labels)."""
    folds = man["fold"].astype(str).to_numpy()
    masks = {"per_seed_oof": np.ones(len(y), dtype=bool), "fold_a": folds == "fold_a",
             "fold_b": folds == "fold_b"}
    out: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    for seed in SEEDS:
        p1 = preds[("G1", seed)]; p2 = preds[(ARCH, seed)]
        for scope, mask in masks.items():
            for label in _ED_LABELS:
                if label == "ALL_CLASSES":
                    cmask = mask
                elif label == "ALL_ATTACK":
                    cmask = mask & (y != 0)
                else:
                    cmask = mask & (y == int(ns.CLASSES.index(label)))
                yy = y[cmask]; p1c = p1[cmask]; p2c = p2[cmask]
                c1 = p1c == yy; c2 = p2c == yy
                both = int((c1 & c2).sum()); only1 = int((c1 & ~c2).sum()); only2 = int((~c1 & c2).sum())
                bothw = int((~c1 & ~c2).sum()); n = int(cmask.sum())
                atk = yy != 0
                m_both = int((atk & (p1c == 0) & (p2c == 0)).sum())
                m_g1 = int((atk & (p1c == 0) & (p2c != 0) & (p2c != yy)).sum())
                m_ns = int((atk & (p1c != 0) & (p1c != yy) & (p2c == 0)).sum())
                m_ty = int((atk & (p1c != 0) & (p2c != 0) & (p1c != yy) & (p2c != yy)).sum())
                atk_sum = m_both + m_g1 + m_ns + m_ty
                normal_bw = int(((yy == 0) & (p1c != yy) & (p2c != yy)).sum())
                total = atk_sum + normal_bw
                row = {
                    "scope": scope, "seed": int(seed), "true_class": label, "n_support": n,
                    "both_correct": both, "only_g1_correct": only1,
                    "only_g1_no_service_correct": only2, "both_wrong": bothw,
                    "both_miss": m_both, "only_g1_miss": m_g1,
                    "only_g1_no_service_miss": m_ns, "both_wrong_type": m_ty,
                    "both_wrong_attack_categories_sum": atk_sum,
                    "both_wrong_normal_truth": normal_bw,
                    "both_wrong_total_components_sum": total,
                    "both_wrong_split_sum": atk_sum,
                    "both_wrong_split_conserved": bool(total == bothw),
                    "counts_conserve_n_support": bool(both + only1 + only2 + bothw == n),
                    "sum_conserved": bool(both + only1 + only2 + bothw == n),
                    "both_wrong_both_normal": m_both,
                    "both_wrong_G1_normal_no_service_wrong_type": m_g1,
                    "both_wrong_no_service_normal_G1_wrong_type": m_ns,
                    "both_wrong_both_wrong_attack_type": m_ty,
                    "category_sum_plus_normal_truth_equals_both_wrong": bool(atk_sum + normal_bw == bothw),
                    "only_G1_correct": only1, "only_G1_no_service_correct": only2,
                }
                out[(scope, int(seed), label)] = row
    return out


def review(data: Mapping[str, Any], cfg: Mapping[str, Any], run_dir: Path, protocol_sha: str, run_id: str,
           log_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Independent recomputation from saved per-row predictions + weights."""
    import scripts.p2.m4b_no_service_train as train_mod
    import scripts.p2.m4b_no_service_report as report_mod
    t0 = time.perf_counter()
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    y = man["y"].to_numpy(dtype=np.int64)
    bound = train_mod.load_bound(run_dir, ns) or {"architecture": ARCH, "detail": {}, "input_digests": {}}
    # 1) reload the 6 new checkpoints and replay on verified views
    replay_new = []
    for seed in SEEDS:
        for fold in FOLDS:
            r = verify_task(fold, int(seed), run_dir, data, cfg, man, protocol_sha, run_id, bound)
            replay_new.append({"fold": fold, "seed": int(seed), "passed": r["passed"], "failed": r["failed"],
                               "max_abs_prob_diff": r["summary"].get("max_abs_prob_diff"),
                               "class_flips": r["summary"].get("class_flips")})
    # 2) reload 6 G1 baseline checkpoints
    base = verify_baseline(data, cfg, run_dir)
    # 3) reused 120B predictions unchanged
    src_dir = ROOT / cfg["frozen_inputs"]["m4b_nograph_120b"]["run_dir"]
    reuse_ok = True
    for seed in SEEDS:
        src = src_dir / "arch/predictions" / f"G1_no_graph_seed_{seed}_oof.parquet"
        dst = run_dir / "arch/predictions" / f"G1_no_graph_seed_{seed}_oof.parquet"
        reuse_ok = reuse_ok and src.exists() and dst.exists() and nsc.sha(src) == nsc.sha(dst)
    # 4) recompute per-seed OOF metrics for three arms from per-row predictions
    preds = _preds_for_report(run_dir, man)
    recomputed = {}
    for arm in ("G1", ARCH, "G1_no_graph"):
        rows = []
        for seed in SEEDS:
            st = nsc.stats(y, preds[(arm, seed)])
            an = nsc.anomaly_stats(y, preds[(arm, seed)])
            rows.append({"arm": arm, "seed": int(seed), "n": st["n"], "accuracy": st["accuracy"],
                         "macro_f1": st["macro_f1"], "anomaly_recall": an["anomaly_recall"],
                         "normal_fp_rate": an["normal_fp_rate"]})
        recomputed[arm] = rows
    # compare with report main table
    cmp_rows = []
    main_csv = run_dir / "m4b_no_service_main_table.csv"
    main_ok = main_csv.exists()
    if main_ok:
        mt = pd.read_csv(main_csv)
        for arm in ("G1", ARCH, "G1_no_graph"):
            sub = mt[(mt["arm"] == arm) & (mt["scope"] == "per_seed_oof")]
            for seed in SEEDS:
                row = sub[sub["seed"].astype(str) == str(seed)]
                if len(row) != 1:
                    cmp_rows.append({"arm": arm, "seed": int(seed), "passed": False, "error": "row missing/duplicate"})
                    main_ok = False; continue
                rr = recomputed[arm][list(SEEDS).index(seed)]
                ok = True; diffs = {}
                for k in ("accuracy", "macro_f1", "anomaly_recall", "normal_fp_rate"):
                    a = float(row.iloc[0][k]); b = float(rr[k])
                    diffs[k] = abs(a - b); ok = ok and abs(a - b) <= 1e-9
                cmp_rows.append({"arm": arm, "seed": int(seed), "passed": ok, "max_abs_diff": max(diffs.values())})
                main_ok = main_ok and ok
    # 5) error decomposition / same-key / 120B-convention: independent recompute
    # from per-flow predictions (122A P1).  63 rows = 3 scopes x 3 seeds x 7 labels.
    # Every outer count AND every attack both-wrong sub-count AND Normal-truth
    # both-wrong are recomputed; no field is trusted from the report CSV.
    exp_decomp = _expected_decomposition(preds, y, man)
    ed_path = run_dir / "m4b_no_service_error_decomposition.csv"
    sk_path = run_dir / "m4b_no_service_same_key_2x2.csv"
    cv_path = run_dir / "m4b_no_service_error_decomposition_120b_convention.csv"
    ed_ok = False; ed_detail = {}
    ed_mism = []; ed_struct = []
    if not ed_path.exists():
        ed_struct.append({"error": "missing error decomposition csv"})
    else:
        ed = pd.read_csv(ed_path)
        ed_struct = _check_decomp_structure(ed, "error_decomposition")
        for _, r in ed.iterrows():
            key = (str(r.get("scope")), int(r.get("seed", -1)), str(r.get("true_class")))
            e = exp_decomp.get(key)
            if e is None:
                ed_mism.append({"key": key, "field": "row", "expected": "known label/scope/seed",
                                "actual": "unexpected"})
                continue
            for f in _DECOMP_FIELDS:
                if f not in ed.columns:
                    ed_mism.append({"key": key, "field": f, "expected": "column present", "actual": "missing"})
                    continue
                sv = r[f]; ev = e[f]
                okf = _num_close(sv, ev)
                if not okf:
                    ed_mism.append({"key": key, "field": f,
                                    "saved": (None if pd.isna(sv) else sv),
                                    "expected": ev})
        # no expected row may be absent
        for key in exp_decomp:
            if key not in set(zip(ed["scope"].astype(str), ed["seed"].astype(int), ed["true_class"].astype(str))):
                ed_mism.append({"key": list(key), "field": "row", "expected": "present", "actual": "missing"})
        ed_ok = bool(not ed_struct and not ed_mism and len(ed) == len(exp_decomp))
        ed_detail = {"n_rows": int(len(ed)), "n_expected": int(len(exp_decomp)),
                     "n_mismatches": int(len(ed_mism)), "n_structure_issues": int(len(ed_struct)),
                     "mismatches": ed_mism[:10], "structure": ed_struct[:10]}
    # independent recompute of same_key_2x2 (63 rows)
    sk_ok = False; sk_detail = {}
    if not sk_path.exists():
        sk_detail = {"error": "missing same_key_2x2 csv"}
    else:
        sk = pd.read_csv(sk_path)
        sk_struct = _check_decomp_structure(sk, "same_key_2x2")
        sk_mism = []
        sk_fields = ["n_support", "both_correct", "only_g1_correct", "only_g1_no_service_correct",
                     "both_wrong", "both_miss", "only_g1_miss", "only_g1_no_service_miss",
                     "both_wrong_type", "both_wrong_attack_categories_sum", "both_wrong_normal_truth",
                     "both_wrong_total_components_sum"]
        for _, r in sk.iterrows():
            key = (str(r.get("scope")), int(r.get("seed", -1)), str(r.get("true_class")))
            e = exp_decomp.get(key)
            if e is None:
                sk_mism.append({"key": key, "field": "row", "expected": "known", "actual": "unexpected"})
                continue
            for f in sk_fields:
                if f not in sk.columns or not _num_close(r[f], e[f]):
                    sk_mism.append({"key": key, "field": f,
                                    "saved": (None if f not in sk.columns or pd.isna(r[f]) else r[f]),
                                    "expected": e[f]})
            if "sum_conserved" not in sk.columns or not bool(r.get("sum_conserved")):
                sk_mism.append({"key": key, "field": "sum_conserved", "expected": True,
                                "saved": (None if "sum_conserved" not in sk.columns else r.get("sum_conserved"))})
        sk_ok = bool(not sk_struct and not sk_mism and len(sk) == len(exp_decomp))
        sk_detail = {"n_rows": int(len(sk)), "n_expected": int(len(exp_decomp)),
                     "n_mismatches": int(len(sk_mism)), "mismatches": sk_mism[:10],
                     "structure": sk_struct[:10]}
    # independent recompute of 120B-convention table (63 rows)
    cv_ok = False; cv_detail = {}
    if not cv_path.exists():
        cv_detail = {"error": "missing 120B-convention csv"}
    else:
        cv = pd.read_csv(cv_path)
        cv_struct = _check_decomp_structure(cv, "120b_convention")
        cv_mism = []
        for _, r in cv.iterrows():
            key = (str(r.get("scope")), int(r.get("seed", -1)), str(r.get("true_class")))
            e = exp_decomp.get(key)
            if e is None:
                cv_mism.append({"key": key, "field": "row", "expected": "known", "actual": "unexpected"})
                continue
            for f in _CONV_FIELDS:
                if f not in cv.columns or not _num_close(r[f], e[f]):
                    cv_mism.append({"key": key, "field": f,
                                    "saved": (None if f not in cv.columns or pd.isna(r[f]) else r[f]),
                                    "expected": e[f]})
            for f in ("category_sum_plus_normal_truth_equals_both_wrong", "counts_conserve_n_support"):
                if f not in cv.columns or not bool(r.get(f)):
                    cv_mism.append({"key": key, "field": f, "expected": True,
                                    "saved": (None if f not in cv.columns else r.get(f))})
        cv_ok = bool(not cv_struct and not cv_mism and len(cv) == len(exp_decomp))
        cv_detail = {"n_rows": int(len(cv)), "n_expected": int(len(exp_decomp)),
                     "n_mismatches": int(len(cv_mism)), "mismatches": cv_mism[:10],
                     "structure": cv_struct[:10]}
    decomp_ok = bool(ed_ok and sk_ok and cv_ok)
    decomp_detail = {"n_groups": int(len(exp_decomp)),
                     "conservation_violations": int(ed_detail.get("n_mismatches", len(exp_decomp))),
                     "ok": decomp_ok, "ed": ed_detail, "same_key": sk_detail, "convention_120b": cv_detail}
    # 6) review passes only if replays + main + full 63-row decomposition checks pass
    review_ok = bool(all(r["passed"] for r in replay_new) and base.get("all_passed") and reuse_ok and main_ok
                     and decomp_ok)
    out = {"generated_at": nsc.now_iso(), "mode": "review", "run_id": run_id, "protocol_sha256": protocol_sha,
           "all_passed": review_ok, "exit_code": 0 if review_ok else 1,
           "new_checkpoint_replay": replay_new, "g1_baseline_replay": {
               "all_passed": base.get("all_passed"), "n_checkpoints": base.get("n_checkpoints"),
               "total_rows": base.get("total_rows"), "total_flips": base.get("total_flips"),
               "max_abs_prob_diff": base.get("max_abs_prob_diff"),
               "per_seed_f1": base.get("per_seed_f1"), "mean_macro_f1": base.get("mean_macro_f1")},
           "g1_no_graph_reuse_sha_unchanged": reuse_ok,
           "recomputed_per_seed_oof": recomputed, "main_table_comparison": cmp_rows, "main_table_ok": main_ok,
           "error_decomposition_conservation": decomp_detail,
           "error_decomposition_full_check": {"ok": decomp_ok, "ed": ed_detail,
                                              "same_key": sk_detail, "convention_120b": cv_detail},
           "recomputed_from": "per-row predictions (arch/predictions/*_seed_*_oof.parquet) + weights reload",
           "elapsed_s": round(time.perf_counter() - t0, 2)}
    nsc.write_json(run_dir / "independent_review.json", out)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        nsc.write_json(log_dir / f"independent_review_{time.strftime('%Y%m%d_%H%M%S')}.json", out)
        nsc.write_json(log_dir / "independent_review_latest.json", out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["task", "pilot", "all", "review"], required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--config", default=str(nsc.DEFAULT_CONFIG))
    ap.add_argument("--fold", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--log-dir", default=None, help="outside-run log dir for --mode review")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = nc_load_cfg(cfg_path)
    run_id = str(cfg["output"]["run_id"])
    run_dir = Path(args.run_dir).resolve() if args.run_dir else nsc.RUN_DIR
    protocol_sha = nsc.sha(run_dir / "config_snapshot.yaml") if (run_dir / "config_snapshot.yaml").exists() else nsc.sha(cfg_path)
    data, man = nsc.load_manifest_and_data(cfg)
    if args.mode == "task":
        if args.fold is None or args.seed is None:
            raise SystemExit("--mode task needs --fold and --seed")
        import scripts.p2.m4b_no_service_train as train_mod
        bound = train_mod.load_bound(run_dir, ns)
        r = verify_task(args.fold, args.seed, run_dir, data, cfg, man, protocol_sha, run_id, bound)
        log = run_dir / "arch/verification" / f"task_{args.fold}_seed_{args.seed}.json"
        nsc.write_json(log, r)
        print(json.dumps({"passed": r["passed"], "failed": r["failed"], "summary": r["summary"]}, ensure_ascii=False))
        return 0 if r["passed"] else 1
    if args.mode == "pilot":
        import scripts.p2.m4b_no_service_train as train_mod
        bound = train_mod.load_bound(run_dir, ns)
        r = verify_pilot(data, cfg, run_dir, protocol_sha, run_id, bound)
        print(f"[verify] pilot all_passed={r['all_passed']} tasks={[(t['task']['fold'], t['task']['seed'], t['passed']) for t in r['tasks']]}")
        return 0 if r["all_passed"] else 1
    if args.mode == "all":
        import scripts.p2.m4b_no_service_train as train_mod
        bound = train_mod.load_bound(run_dir, ns)
        r = verify_all(data, cfg, run_dir, protocol_sha, run_id, bound)
        print(f"[verify] all_passed={r['all_passed']} new={r['n_new_tasks_passed']}/{r['n_new_tasks']} "
              f"baseline={r['baseline_replay'].get('all_passed')} reuse={r['g1_no_graph_reuse'].get('all_passed')}")
        return 0 if r["all_passed"] else 1
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / "results/p2/m4b_no_service_20261231_1250_review_logs"
    r = review(data, cfg, run_dir, protocol_sha, run_id, log_dir=log_dir)
    print(f"[verify] review all_passed={r['all_passed']} new={sum(1 for x in r['new_checkpoint_replay'] if x['passed'])}/6 "
          f"baseline={r['g1_baseline_replay'].get('all_passed')} reuse={r['g1_no_graph_reuse_sha_unchanged']} "
          f"main={r['main_table_ok']} decomp={r['error_decomposition_conservation'].get('ok')} log_dir={log_dir}")
    return 0 if r["all_passed"] else 1


def nc_load_cfg(path: Path) -> Dict[str, Any]:
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
