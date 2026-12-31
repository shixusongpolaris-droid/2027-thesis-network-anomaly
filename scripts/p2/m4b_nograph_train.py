#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1_no_graph training entry for task 119 (docs/119 §2-§4).

6 new runs = G1_no_graph x 2 folds x 3 seeds (42, 2027, 3407).  First batch =
seed 42 x fold_a/fold_b (2 runs).  Before ANY non-first task (normal entry,
only-later-batch, specified seeds, resume) the first-batch gate verifies:
seed42 A+B complete, pilot verification exit code 0 and pass flag true, pilot
report / dependencies / current weights / protocol hashes consistent.  Missing
verification triggers re-verification; failure blocks all remaining tasks.

Runtime evidence captured on every real task: actual training order trace,
forward-hook counts (8 GATConv + graph_proj calls == 0 in train and val),
first-real-batch gradient/Adam update audit (graph params bitwise unchanged
including weight decay), explicit prediction fields, identity binding, and
immediate full replay verification.  Completed tasks are skipped only after
per-item re-verification.  No round-level resume.

Run from project root:
  .venv/bin/python -B scripts/p2/m4b_nograph_train.py --config configs/p2/m4b_nograph_protocol.yaml
  .venv/bin/python -B scripts/p2/m4b_nograph_train.py --config configs/p2/m4b_nograph_protocol.yaml --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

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
from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402
from scripts.p2 import m4b_nograph_verify as nv  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402

DEFAULT_CONFIG = nc.DEFAULT_CONFIG
ARCH = na.ARCH
FOLDS = nc.FOLDS
SEEDS = nc.SEEDS
PILOT_SEED = 42
_ORDER_RECORDS: List[Dict[str, Any]] = []
_ORIG_FORWARD = None
_ORIG_MAKE = None
_ORIG_ADAM = torch.optim.Adam
_AUDIT: Dict[str, Any] = {"active": False, "first_step": None, "model": None, "counter": None}


class AuditedAdam(_ORIG_ADAM):
    """Adam that records the first actual training update (incl. weight decay)."""

    def step(self, closure=None):
        audit = _AUDIT
        if audit.get("active") and audit.get("first_step") is None and audit.get("model") is not None:
            model = audit["model"]
            adapter.assert_first_step_inputs()  # 120C: reject BEFORE any optimizer update
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            grads = {n: (None if p.grad is None else float(p.grad.detach().double().norm().item()))
                     for n, p in model.named_parameters()}
            out = super().step(closure)
            after = {n: p.detach().clone() for n, p in model.named_parameters()}
            flow_delta = {k: float((after[k] - before[k]).abs().max().item()) for k in na.FLOW_PARAM_NAMES}
            graph_delta = {k: float((after[k] - before[k]).abs().max().item()) for k in na.graph_param_names()}
            graph_eq = {k: bool(torch.equal(before[k], after[k])) for k in na.graph_param_names()}
            flow_eq = {k: bool(torch.equal(before[k], after[k])) for k in na.FLOW_PARAM_NAMES}
            n_grad = int(sum(int(dict(model.named_parameters())[n].numel()) for n, v in grads.items() if v is not None))
            n_nonzero = int(sum(int(dict(model.named_parameters())[n].numel()) for n, v in grads.items()
                                if v is not None and v > 0))
            audit["first_step"] = {
                "step_taken": True, "lr": float(self.param_groups[0]["lr"]),
                "weight_decay": float(self.param_groups[0].get("weight_decay", 0.0)),
                "registered_params": int(sum(int(p.numel()) for p in model.parameters())),
                "n_params_with_grad_tensor": n_grad, "n_params_with_nonzero_grad": n_nonzero,
                "flow_grad_norms": {k: grads[k] for k in na.FLOW_PARAM_NAMES},
                "graph_grad_norms": {k: grads[k] for k in na.graph_param_names()},
                "flow_grads_all_present_nonzero_finite": bool(all(
                    grads[k] is not None and np.isfinite(grads[k]) and grads[k] > 1e-12 for k in na.FLOW_PARAM_NAMES)),
                "graph_grads_all_none_or_zero": bool(all(
                    grads[k] is None or (np.isfinite(grads[k]) and grads[k] == 0.0) for k in na.graph_param_names())),
                "flow_max_abs_delta": flow_delta, "graph_max_abs_delta": graph_delta,
                "flow_params_changed": {k: not v for k, v in flow_eq.items()},
                "flow_params_any_changed": bool(any(not v for v in flow_eq.values())),
                "graph_params_bitwise_unchanged": bool(all(graph_eq.values())),
                "graph_params_unchanged_after_adam_incl_weight_decay": bool(all(graph_eq.values())),
                "param_digest_before": na._param_digest(before), "param_digest_after": na._param_digest(after),
            }
            return out
        out = super().step(closure)
        if audit.get("active"):
            adapter.STATS["adam_steps"] += 1
        return out


def task_paths(arch_dir: Path, fold: str, seed: int) -> Dict[str, Path]:
    return {
        "result": arch_dir / "results" / ARCH / f"{fold}_seed_{seed}.json",
        "log": arch_dir / "logs" / ARCH / f"{fold}_seed_{seed}.jsonl",
        "pred": arch_dir / "predictions" / "per_run" / ARCH / f"{fold}_seed_{seed}.parquet",
        "checkpoint": arch_dir / "checkpoints" / ARCH / f"{fold}_seed_{seed}.pt",
        "order_trace": arch_dir / "order_traces" / ARCH / f"{fold}_seed_{seed}.json",
        "identity": arch_dir / "identity" / ARCH / f"{fold}_seed_{seed}.json",
        "audit": arch_dir / "audits" / ARCH / f"{fold}_seed_{seed}.json",
    }


def install_runtime_patches() -> None:
    global _ORIG_FORWARD, _ORIG_MAKE
    if _ORIG_MAKE is None:
        _ORIG_MAKE = mmodel.make_model
    if _ORIG_FORWARD is None:
        _ORIG_FORWARD = mmodel._forward_item

    def factory(candidate, flow_dim, seed):
        model = na.make_model_for_candidate(candidate, flow_dim, seed)
        _AUDIT["model"] = model
        _AUDIT["counter"] = na.get_active_counter()
        return model

    def hooked(model, item, model_type):
        if bool(getattr(model, "training", False)):
            _ORDER_RECORDS.append({"window_key": item.get("window_key"),
                                   "target_order": int(item.get("target_order", -1))})
        return _ORIG_FORWARD(model, item, model_type)

    mmodel.make_model = factory
    mmodel._forward_item = hooked
    torch.optim.Adam = AuditedAdam


def build_order_trace(views_fit, fold: str, seed: int, epochs_run: int,
                      actual_records: Sequence[Mapping[str, Any]], input_digest: str,
                      task_key: str) -> Dict[str, Any]:
    ordered = sorted(list(views_fit), key=lambda g: int(g.get("target_order", 0)))
    windows = [str(v.get("window_key")) for v in ordered]
    orders = [int(v.get("target_order", 0)) for v in ordered]
    n = len(windows)
    if len(actual_records) != int(epochs_run) * n:
        raise RuntimeError(f"actual training forward count {len(actual_records)} != epochs_run*n_train {int(epochs_run)}*{n}")
    epochs = []
    all_match = True
    for e in range(1, int(epochs_run) + 1):
        plan = np.arange(n, dtype=np.int64)
        plan_keys = [windows[int(i)] for i in plan]
        plan_orders = [orders[int(i)] for i in plan]
        chunk = actual_records[(e - 1) * n:e * n]
        actual_keys = [str(r["window_key"]) for r in chunk]
        actual_orders = [int(r["target_order"]) for r in chunk]
        complete = len(set(int(x) for x in plan)) == n and set(int(x) for x in plan) == set(range(n))
        set_equal = len(set(actual_keys)) == n and set(actual_keys) == set(windows)
        match = actual_keys == plan_keys and actual_orders == plan_orders
        all_match = all_match and match and complete and set_equal
        epochs.append({
            "epoch": e, "n_train": n, "complete_permutation_plan": bool(complete),
            "actual_unique_keys": len(set(actual_keys)), "actual_set_equals_canonical": bool(set_equal),
            "order_matches_plan": bool(match),
            "plan_digest": hashlib.sha256("\n".join(plan_keys).encode()).hexdigest(),
            "actual_digest": hashlib.sha256("\n".join(actual_keys).encode()).hexdigest(),
            "plan_first5": plan_keys[:5], "actual_first5": actual_keys[:5],
            "plan_last5": plan_keys[-5:], "actual_last5": actual_keys[-5:],
            "plan_target_order": plan_orders, "actual_target_order": actual_orders,
        })
    return {"architecture": ARCH, "fold": fold, "seed": int(seed), "training_order": "fixed",
            "epochs_run": int(epochs_run), "n_train": n, "task_key": task_key,
            "input_digest": input_digest,
            "formula": "fixed: np.arange(n_train, dtype=int64) over target_order-sorted views",
            "all_epochs_match": bool(all_match), "epochs": epochs}


def archive_failure(arch_dir: Path, fold: str, seed: int, reason: str) -> Optional[str]:
    paths = task_paths(arch_dir, fold, seed)
    existing = {k: p for k, p in paths.items() if p.exists()}
    if not existing:
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = arch_dir / "failures" / f"{ARCH}_{fold}_seed_{seed}_{stamp}"
    dst.mkdir(parents=True, exist_ok=True)
    for k, p in existing.items():
        target = dst / p.relative_to(arch_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(target))
    nc.write_json(dst / "failure_reason.json", {"architecture": ARCH, "fold": fold, "seed": int(seed),
                                                "reason": reason, "archived_at": nc.now_iso(),
                                                "kept_failure_logs": True})
    return str(dst.relative_to(arch_dir))


def completed_task_status(run_dir: Path, fold: str, seed: int, cfg: Mapping[str, Any],
                          views_fit, views_val, man: pd.DataFrame, protocol_sha: str,
                          run_id: str) -> Dict[str, Any]:
    """Completed skip requires full re-verification including checkpoint reload."""
    paths = task_paths(run_dir / "arch", fold, seed)
    existing = [k for k, v in paths.items() if v.exists()]
    if not existing:
        return {"state": "absent"}
    if len(existing) != len(paths):
        return {"state": "partial", "existing": existing}
    try:
        res = nv.verify_task(fold, int(seed), run_dir, views_fit, views_val, cfg, man,
                             protocol_sha, run_id, require_official=(run_dir == nc.RUN_DIR))
        if not res.get("passed"):
            return {"state": "invalid", "failed": res.get("failed"), "summary": res.get("summary")}
        return {"state": "complete", "best_epoch": res["summary"]["best_epoch"],
                "epochs_run": res["summary"]["epochs_run"],
                "max_abs_prob_diff": res["summary"]["max_abs_prob_diff"],
                "class_flips": res["summary"]["class_flips"]}
    except Exception as exc:  # noqa: BLE001
        return {"state": "invalid", "error": f"{type(exc).__name__}: {exc}"}


def _current_checkpoint_hashes(arch_dir: Path) -> Dict[str, Optional[str]]:
    out = {}
    for seed in SEEDS:
        for fold in FOLDS:
            p = task_paths(arch_dir, fold, seed)["checkpoint"]
            out[f"{fold}|{seed}"] = nc.sha(p) if p.exists() else None
    return out


PILOT_BINDING_REL = "arch/audits/pilot_gate_binding.json"
BINDING_SCALAR_KEYS = ("run_id", "protocol_sha256", "config_snapshot_sha256",
                       "pilot_verification_sha256", "pilot_report_sha256",
                       "train_snapshot_manifest_sha256")
BINDING_MAP_KEYS = ("dependency_hashes", "train_source_hashes", "input_digests", "pilot_weight_hashes")
BINDING_DETAIL_KEY = "input_digest_detail"


def _pilot_weight_hashes(arch_dir: Path) -> Dict[str, Optional[str]]:
    out = {}
    for fold in FOLDS:
        p = task_paths(arch_dir, fold, PILOT_SEED)["checkpoint"]
        out[f"{fold}|{PILOT_SEED}"] = nc.sha(p) if p.exists() else None
    return out


def _source_snapshot_hashes() -> Dict[str, Optional[str]]:
    """Current hashes of the training source/config snapshot files."""
    out: Dict[str, Optional[str]] = {}
    for rel in nc.TRAIN_SNAPSHOT_FILES:
        p = ROOT / rel
        out[rel] = nc.sha(p) if p.exists() else None
    return out


def _pilot_binding_values(run_dir: Path, protocol_sha: str, cfg: Mapping[str, Any],
                          input_digests: Optional[Mapping[str, str]],
                          input_detail: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Fingerprints that must stay fixed after the pilot gate passed."""
    ver_path = run_dir / "pilot_verification.json"
    rep_path = run_dir / "pilot_report.json"
    snap_path = run_dir / "config_snapshot.yaml"
    manifest_path = run_dir / "snapshot_manifest_train.json"
    return {
        "run_id": str(cfg["output"]["run_id"]),
        "protocol_sha256": protocol_sha,
        "config_snapshot_sha256": nc.sha(snap_path) if snap_path.exists() else None,
        "pilot_verification_sha256": nc.sha(ver_path) if ver_path.exists() else None,
        "pilot_report_sha256": nc.sha(rep_path) if rep_path.exists() else None,
        "pilot_weight_hashes": _pilot_weight_hashes(run_dir / "arch"),
        "dependency_hashes": nc.dependency_hashes(cfg),
        "train_source_hashes": _source_snapshot_hashes(),
        "input_digests": dict(input_digests) if input_digests is not None else None,
        "input_digest_detail": dict(input_detail) if input_detail is not None else None,
        "train_snapshot_manifest_sha256": nc.sha(manifest_path) if manifest_path.exists() else None,
    }


def _binding_differences(saved: Mapping[str, Any], current: Mapping[str, Any]) -> List[str]:
    reasons: List[str] = []
    for k in BINDING_SCALAR_KEYS:
        if saved.get(k) != current.get(k):
            reasons.append(f"pilot gate binding mismatch: {k} (saved={saved.get(k)}, current={current.get(k)})")
    for k in BINDING_MAP_KEYS:
        sm = saved.get(k)
        cm = current.get(k)
        if not isinstance(sm, Mapping) or not isinstance(cm, Mapping):
            reasons.append(f"pilot gate binding mismatch: {k} is not a mapping")
            continue
        for name in sorted(set(sm) | set(cm)):
            if sm.get(name) != cm.get(name):
                reasons.append(f"pilot gate binding mismatch: {k} changed: {name} "
                               f"(saved={sm.get(name)}, current={cm.get(name)})")
    sm_d = saved.get(BINDING_DETAIL_KEY); cm_d = current.get(BINDING_DETAIL_KEY)
    if sm_d is not None or cm_d is not None:
        for fold in FOLDS:
            a = (sm_d or {}).get(fold) if isinstance(sm_d, Mapping) else None
            b = (cm_d or {}).get(fold) if isinstance(cm_d, Mapping) else None
            if a != b:
                first = None
                if isinstance(a, Mapping) and isinstance(b, Mapping):
                    for key in ("n_fit", "n_val", "fit_digest", "val_digest", "combined"):
                        if a.get(key) != b.get(key):
                            first = {"key": f"input_digest_detail.{fold}.{key}", "expected": a.get(key), "actual": b.get(key)}
                            break
                    if first is None:
                        ea = a.get("components_fit", []); eb = b.get("components_fit", [])
                        for i in range(min(len(ea), len(eb))):
                            for ck in sorted(set(ea[i]) | set(eb[i])):
                                if ea[i].get(ck) != eb[i].get(ck):
                                    first = {"key": f"input_digest_detail.{fold}/fit[{i}].{ck}",
                                             "expected": ea[i].get(ck), "actual": eb[i].get(ck)}
                                    break
                            if first: break
                        if first is None:
                            ea = a.get("components_val", []); eb = b.get("components_val", [])
                            for i in range(min(len(ea), len(eb))):
                                for ck in sorted(set(ea[i]) | set(eb[i])):
                                    if ea[i].get(ck) != eb[i].get(ck):
                                        first = {"key": f"input_digest_detail.{fold}/val[{i}].{ck}",
                                                 "expected": ea[i].get(ck), "actual": eb[i].get(ck)}
                                        break
                                if first: break
                reasons.append(f"pilot gate binding mismatch: input_digest_detail changed: {fold} "
                               f"first_diff={first}")
    saved_weights = saved.get("pilot_weight_hashes") if isinstance(saved.get("pilot_weight_hashes"), Mapping) else {}
    for fold in FOLDS:
        key = f"{fold}|{PILOT_SEED}"
        if not saved_weights.get(key):
            reasons.append(f"pilot gate binding missing pilot weight hash: {key}")
    return reasons


def fast_guard_non_first(run_dir: Path, protocol_sha: str, cfg: Mapping[str, Any],
                         input_digests: Optional[Mapping[str, str]],
                         log_path: Optional[Path] = None,
                         input_detail: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Fast re-check run before EACH non-first task.

    Compares the current protocol/config snapshot, pilot verification/report
    files, current pilot weight hashes, dependency hashes, source snapshot
    hashes and input digests with the values bound when the pilot gate passed.
    Full replay stays cached in first_batch_gate; this guard is cheap and is
    executed every time another non-first task is about to start.
    """
    binding_path = run_dir / PILOT_BINDING_REL
    reasons: List[str] = []
    record: Optional[Dict[str, Any]] = None
    if not binding_path.exists():
        reasons.append(f"pilot gate binding missing: {PILOT_BINDING_REL}")
    else:
        try:
            record = json.loads(binding_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"pilot gate binding unreadable: {type(exc).__name__}: {exc}")
    current = _pilot_binding_values(run_dir, protocol_sha, cfg, input_digests, input_detail)
    if record is not None:
        saved = record.get("values")
        if not isinstance(saved, Mapping):
            reasons.append("pilot gate binding malformed: values missing")
        else:
            reasons.extend(_binding_differences(saved, current))
        if record.get("run_id") is not None and record.get("run_id") != current["run_id"]:
            reasons.append(f"pilot gate binding run_id mismatch: {record.get('run_id')} != {current['run_id']}")
    out = {
        "checked_at": nc.now_iso(), "passed": len(reasons) == 0, "reasons": reasons,
        "binding_path": str(binding_path.relative_to(run_dir)) if binding_path.exists() else None,
        "binding_sha256": nc.sha(binding_path) if binding_path.exists() else None,
        "protocol_sha256": protocol_sha,
        "current": {
            "run_id": current["run_id"],
            "protocol_sha256": current["protocol_sha256"],
            "config_snapshot_sha256": current["config_snapshot_sha256"],
            "pilot_verification_sha256": current["pilot_verification_sha256"],
            "pilot_report_sha256": current["pilot_report_sha256"],
            "pilot_weight_hashes": current["pilot_weight_hashes"],
            "input_digests": current["input_digests"],
            "input_digest_detail_sha256": nc.hashlib.sha256(json.dumps(current["input_digest_detail"], sort_keys=True).encode()).hexdigest() if current["input_digest_detail"] else None,
            "train_snapshot_manifest_sha256": current["train_snapshot_manifest_sha256"],
            "n_dependency_hashes": len(current["dependency_hashes"]),
            "n_source_hashes": len(current["train_source_hashes"]),
        },
        "rule": "before each non-first task, compare protocol/config, pilot verification/report, pilot weights, dependencies, sources and inputs against the values bound when the pilot gate passed; any missing/mismatch blocks before the task starts",
    }
    if log_path is not None:
        nc.write_json(log_path, out)
    return out


def first_batch_gate(run_dir: Path, protocol_sha: str, cfg: Mapping[str, Any], test_mode: bool,
                     log_path: Optional[Path] = None,
                     input_digests: Optional[Mapping[str, str]] = None,
                     input_detail: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Gate before ANY non-first task. Checks 42 A+B complete, verification exit
    code 0 / pass flag true, pilot report / dependencies / current weights /
    protocol hashes consistent.  Missing verification triggers re-verification;
    failure blocks all remaining tasks."""
    run_id = str(cfg["output"]["run_id"])
    ver_path = run_dir / "pilot_verification.json"
    rep_path = run_dir / "pilot_report.json"
    reasons: List[str] = []
    reverify: Dict[str, Any] = {"ran": False}
    if not ver_path.exists() or not rep_path.exists():
        cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_nograph_verify.py"), "--mode", "pilot",
               "--run-dir", str(run_dir)]
        r = nc.run_cmd(cmd, ROOT, log_path)
        reverify = {"ran": True, "command": cmd, "returncode": r["returncode"],
                    "stdout_tail": r["stdout"].strip().splitlines()[-10:],
                    "stderr_tail": r["stderr"].strip().splitlines()[-10:]}
    ver = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else None
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else None
    if ver is None:
        reasons.append("pilot verification missing after re-verification attempt")
    else:
        if int(ver.get("exit_code", -1)) != 0:
            reasons.append(f"pilot verification exit_code {ver.get('exit_code')} != 0")
        if ver.get("all_passed") is not True:
            reasons.append("pilot verification all_passed is not true")
        if ver.get("protocol_sha256") != protocol_sha:
            reasons.append("pilot verification protocol hash mismatch")
        tasks = ver.get("tasks", [])
        done = {(t.get("fold"), int(t.get("seed", -1))) for t in tasks if t.get("passed")}
        for fold in FOLDS:
            if (fold, PILOT_SEED) not in done:
                reasons.append(f"pilot task {fold} seed 42 not passed/complete")
    if rep is None:
        reasons.append("pilot report missing")
    else:
        if rep.get("protocol_sha256") != protocol_sha:
            reasons.append("pilot report protocol hash mismatch vs current protocol")
        snap = run_dir / "config_snapshot.yaml"
        if not snap.exists() or rep.get("config_snapshot_sha256") != nc.sha(snap):
            reasons.append("pilot report config snapshot hash mismatch")
        if rep.get("run_id") != run_id:
            reasons.append("pilot report run_id mismatch")
        if input_digests is not None:
            saved_in = rep.get("input_digests", {})
            for fold in FOLDS:
                if saved_in.get(fold) != input_digests.get(fold):
                    reasons.append(f"pilot report input digest mismatch for {fold}")
            if input_detail is not None and rep.get("input_digest_detail"):
                for fold in FOLDS:
                    if (rep.get("input_digest_detail") or {}).get(fold) != input_detail.get(fold):
                        reasons.append(f"pilot report input digest detail mismatch for {fold}")
        # dependencies
        cur_deps = nc.dependency_hashes(cfg)
        saved_deps = rep.get("dependencies", {})
        for k, v in saved_deps.items():
            if cur_deps.get(k) != v:
                reasons.append(f"dependency changed since pilot report: {k}")
        # current weights
        cur_w = _current_checkpoint_hashes(run_dir / "arch")
        saved_w = rep.get("weight_hashes", {})
        for k, v in saved_w.items():
            if cur_w.get(k) != v:
                reasons.append(f"current weight hash mismatch for {k}")
        for fold in FOLDS:
            k = f"{fold}|{PILOT_SEED}"
            if cur_w.get(k) is None:
                reasons.append(f"pilot weight missing: {k}")
            if k not in saved_w:
                reasons.append(f"pilot report lacks weight hash: {k}")
        # baseline replay record (official mode)
        if not test_mode:
            base = rep.get("g1_replay", {})
            if not base.get("all_passed"):
                reasons.append("pilot report baseline G1 replay not passed")
            for t in base.get("tasks", []):
                ck = ROOT / t.get("checkpoint", "")
                if not ck.exists() or nc.sha(ck) != t.get("checkpoint_sha256"):
                    reasons.append(f"baseline G1 checkpoint changed: {t.get('checkpoint')}")
    # manifest pilot tasks complete
    man_path = run_dir / "run_manifest.json"
    if man_path.exists():
        m = json.loads(man_path.read_text(encoding="utf-8"))
        ok = {(t.get("fold"), int(t.get("seed", -1))) for t in m.get("tasks", []) if t.get("status") == "ok"}
        for fold in FOLDS:
            if (fold, PILOT_SEED) not in ok:
                reasons.append(f"manifest lacks completed pilot task {fold}|{PILOT_SEED}")
    else:
        reasons.append("run manifest missing")
    # Bind the fingerprints that every later non-first task must re-check.
    # Existing binding values are never overwritten silently: a matching
    # binding is reused; a mismatch blocks unless the full gate just re-ran
    # pilot verification (explicit re-verification policy); a fresh binding is
    # written only after all gate checks above passed.
    binding_path = run_dir / PILOT_BINDING_REL
    binding_values = _pilot_binding_values(run_dir, protocol_sha, cfg, input_digests, input_detail)
    existing_binding: Optional[Dict[str, Any]] = None
    prior_binding_sha: Optional[str] = None
    if binding_path.exists():
        try:
            existing_binding = json.loads(binding_path.read_text(encoding="utf-8"))
            prior_binding_sha = nc.sha(binding_path)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"pilot gate binding unreadable: {type(exc).__name__}: {exc}")
    reverified_now = bool(reverify.get("ran"))
    rebound = False
    binding_written = False
    binding_sha: Optional[str] = None
    if len(reasons) == 0 and existing_binding is not None and not reverified_now:
        saved_vals = existing_binding.get("values")
        if not isinstance(saved_vals, Mapping):
            reasons.append("pilot gate binding malformed: values missing")
        else:
            reasons.extend(_binding_differences(saved_vals, binding_values))
        if existing_binding.get("run_id") is not None and existing_binding.get("run_id") != str(cfg["output"]["run_id"]):
            reasons.append("pilot gate binding run_id mismatch")
    elif len(reasons) == 0 and existing_binding is not None and reverified_now:
        rebound = True
    if len(reasons) == 0:
        if existing_binding is not None and not reverified_now:
            binding_sha = prior_binding_sha
        else:
            record = {"generated_at": nc.now_iso(), "run_id": str(cfg["output"]["run_id"]),
                      "protocol_sha256": protocol_sha,
                      "values": binding_values,
                      "prior_binding_sha256": prior_binding_sha if rebound else None,
                      "rebound_after_reverify": bool(rebound),
                      "rule": "bound when the pilot gate passed; every non-first task re-checks protocol/config, pilot verification/report, pilot weights, dependency/source/input fingerprints before starting"}
            nc.write_json(binding_path, record)
            binding_sha = nc.sha(binding_path)
            binding_written = True
    passed = len(reasons) == 0
    out = {"checked_at": nc.now_iso(), "passed": bool(passed), "reasons": reasons,
           "reverified": reverify, "verification_exit_code": (ver or {}).get("exit_code"),
           "verification_all_passed": (ver or {}).get("all_passed"),
           "pilot_report_present": rep is not None, "pilot_verification_present": ver is not None,
           "current_weight_hashes": _current_checkpoint_hashes(run_dir / "arch"),
           "protocol_sha256": protocol_sha,
           "binding": {"path": str(binding_path.relative_to(run_dir)) if binding_path.exists() else None,
                       "sha256": binding_sha, "written": bool(binding_written),
                       "rebound_after_reverify": bool(rebound),
                       "prior_binding_sha256": prior_binding_sha if rebound else None,
                       "scalar_values": {k: binding_values[k] for k in BINDING_SCALAR_KEYS},
                       "pilot_weight_hashes": binding_values["pilot_weight_hashes"],
                       "input_digests": binding_values["input_digests"],
                       "n_dependency_hashes": len(binding_values["dependency_hashes"]),
                       "n_source_hashes": len(binding_values["train_source_hashes"])}}
    if log_path is not None:
        nc.write_json(log_path, out)
    return out


def run_post_steps(run_dir: Path, cfg_path: Path) -> List[Dict[str, Any]]:
    steps = []
    cmds = [
        ("baseline_replay", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_nograph_verify.py"), "--mode", "baseline", "--run-dir", str(run_dir)]),
        ("report", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_nograph_report.py"), "--run-dir", str(run_dir)]),
        ("independent_review", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_nograph_verify.py"), "--mode", "review", "--run-dir", str(run_dir)]),
    ]
    log_path = run_dir / "post_steps.log"
    with open(log_path, "a", encoding="utf-8") as lf:
        for name, cmd in cmds:
            lf.write(f"\n=== post step {name}: {' '.join(cmd)}\n"); lf.flush()
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            lf.write(r.stdout + ("\nSTDERR:\n" + r.stderr if r.stderr else "") + f"\n[rc={r.returncode}]\n"); lf.flush()
            steps.append({"name": name, "command": cmd, "returncode": r.returncode,
                          "stdout_tail": r.stdout.strip().splitlines()[-12:]})
            if r.returncode != 0:
                break
    return steps


def dynamic_replay_counts(run_dir: Path) -> Dict[str, Any]:
    """Derive replay/checkpoint counts from the verified unique checkpoint set."""
    verified: Dict[str, Dict[str, Any]] = {}
    new_verified: Dict[str, Dict[str, Any]] = {}
    base_verified: Dict[str, Dict[str, Any]] = {}

    def add(bucket: Dict[str, Any], ckpt: str, csha: str, source: str) -> None:
        if not ckpt or not csha:
            return
        bucket[f"{ckpt}|{csha}"] = {"path": ckpt, "sha256": csha, "source": source}

    tv_path = run_dir / "technical_verification.json"
    if tv_path.exists():
        tv = json.loads(tv_path.read_text(encoding="utf-8"))
        for t in tv.get("tasks", []):
            if t.get("passed"):
                c = t.get("checkpoint", {})
                add(new_verified, c.get("path", ""), c.get("sha256", ""), "new")
        for t in tv.get("baseline_replay", {}).get("tasks", []):
            if t.get("passed"):
                add(base_verified, t.get("checkpoint", ""), t.get("checkpoint_sha256", ""), "reused_baseline")
    for k, v in new_verified.items():
        verified[k] = v
    for k, v in base_verified.items():
        verified[k] = v
    return {"new_verified_unique_checkpoints": len(new_verified),
            "baseline_reused_unique_checkpoints": len(base_verified),
            "unique_verified_checkpoints": len(verified),
            "derivation": "unique (checkpoint path, sha256) over passed task records in technical_verification.json; not hardcoded",
            "new": sorted(new_verified.values(), key=lambda x: x["path"]),
            "baseline_reused": sorted(base_verified.values(), key=lambda x: x["path"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--run-dir", default=None, help="override run directory (only for preflight/recovery tests)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--resume", action="store_true", help="skip only fully re-verified completed tasks; archive/restart invalid ones")
    ap.add_argument("--phase", choices=["all", "pilot", "rest"], default="all")
    ap.add_argument("--test-budget", type=int, default=None, help="TEST ONLY: override max_epochs/patience; never allowed on official run dir")
    ap.add_argument("--skip-preflight-check", action="store_true", help="TEST ONLY")
    ap.add_argument("--skip-post", action="store_true", help="TEST ONLY / manual post control")
    ap.add_argument("--no-snapshots", action="store_true", help="TEST ONLY: skip snapshot creation for temp gate fixtures")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_id = args.run_id or str(cfg["output"]["run_id"])
    official_dir = ROOT / "results/p2" / f"m4b_nograph_{run_id}"
    run_dir = Path(args.run_dir).resolve() if args.run_dir else official_dir
    arch_dir = run_dir / "arch"
    test_mode = args.test_budget is not None
    if test_mode and run_dir == official_dir:
        raise SystemExit("REFUSE: --test-budget is not allowed on the official run directory")
    if test_mode and args.test_budget < 1:
        raise SystemExit("REFUSE: --test-budget must be >= 1")
    seeds = [int(s) for s in (args.seeds if args.seeds is not None else cfg["recipe"]["seeds"])]
    folds = list(args.folds if args.folds is not None else cfg["recipe"]["folds"])
    allowed_seeds = [int(x) for x in cfg["recipe"]["seeds"]]
    for s in seeds:
        if s not in allowed_seeds:
            raise SystemExit(f"REFUSE: seed {s} not allowed by frozen 119 protocol")
    for f in folds:
        if f not in cfg["recipe"]["folds"]:
            raise SystemExit(f"REFUSE: fold {f} not allowed by frozen 119 protocol")
    if args.phase == "pilot" and not (set(seeds) == {PILOT_SEED} and set(folds) == set(FOLDS)):
        raise SystemExit("REFUSE: pilot phase must be exactly seed 42 both folds")
    if args.phase == "rest" and PILOT_SEED in seeds:
        raise SystemExit("REFUSE: rest phase must not include seed 42")
    # protocol hash: config snapshot if present (must match config file); else config file
    protocol_sha = nc.sha(cfg_path)
    if (run_dir / "config_snapshot.yaml").exists():
        snap_sha = nc.sha(run_dir / "config_snapshot.yaml")
        if snap_sha != protocol_sha:
            raise SystemExit(f"REFUSE: existing config snapshot hash {snap_sha} != current protocol {protocol_sha}; do not overwrite frozen protocol")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        nc.ensure_config_snapshot(run_dir, cfg_path, protocol_sha)
    t0 = time.perf_counter()
    # snapshots BEFORE training; on resume compare first and refuse if changed
    snapshot_info: Dict[str, Any] = {}
    if not args.no_snapshots:
        try:
            snapshot_info = nc.ensure_snapshots(run_dir, "train", nc.TRAIN_SNAPSHOT_FILES, protocol_sha, run_id,
                                                create=True)
        except nc.SnapshotMismatch as exc:
            print(f"[nograph] REFUSE: {exc}", flush=True)
            return 3
    existing_train_artifacts = any((arch_dir / sub).exists() and any((arch_dir / sub).rglob("*"))
                                   for sub in ("checkpoints", "logs", "predictions", "results", "order_traces"))
    if existing_train_artifacts and not args.resume and not test_mode:
        raise SystemExit(f"REFUSE: training artifacts already exist under {run_dir}; use --resume or a fresh run dir")
    # preflight gate (official run)
    pre = None
    if run_dir == official_dir and not args.skip_preflight_check:
        pre_path = run_dir / "preflight.json"
        if not pre_path.exists():
            raise SystemExit("REFUSE: missing preflight.json; run m4b_nograph_preflight.py first")
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        if not pre.get("all_passed"):
            raise SystemExit("REFUSE: preflight did not pass; not starting 119 training")
        if pre.get("protocol_sha256") != protocol_sha:
            raise SystemExit("REFUSE: preflight protocol hash does not match current protocol")
        if pre.get("run_id") != run_id:
            raise SystemExit("REFUSE: preflight run_id does not match")
        base_path = run_dir / "m4b_nograph_g1_replay.json"
        if not base_path.exists():
            raise SystemExit("REFUSE: baseline G1 replay record missing; baseline replay must pass before training")
        base = json.loads(base_path.read_text(encoding="utf-8"))
        if not base.get("all_passed") or base.get("n_checkpoints") != 6 or base.get("total_rows") != 2112576 \
                or base.get("total_flips") != 0 or base.get("max_abs_prob_diff", 1.0) > 1e-5:
            raise SystemExit("REFUSE: baseline G1 replay not passed; stopping training, no auto retrain")
        for t in base.get("tasks", []):
            ck = ROOT / t["checkpoint"]
            if not ck.exists() or nc.sha(ck) != t.get("checkpoint_sha256"):
                raise SystemExit(f"REFUSE: baseline G1 checkpoint hash changed: {t['checkpoint']}; stopping training, no auto retrain")
    (run_dir / "env.json").write_text(json.dumps(nc.env_snapshot(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # data/views
    data, man = nc.load_manifest_and_data(cfg)
    proto = mc.load_protocol(ROOT / cfg["frozen_inputs"]["m3"]["protocol"])
    data["candidates"] = {ARCH: na.candidate()}
    views = nc.views_for_folds(data)
    input_digests = {fold: na.input_digest(views[fold][0], views[fold][1]) for fold in FOLDS}
    # 120C: bound digests AND per-graph components, built from the actual current views.
    start_bound = {"architecture": ARCH, "input_digests": dict(input_digests),
                   "detail": {fold: adapter.detail_for(views[fold][0], views[fold][1]) for fold in FOLDS}}
    # input expectations (pre-registered; hard failures)
    expected = cfg["expected"]
    for fold in FOLDS:
        vf, vv = views[fold]
        if len(vf) != expected["train_graphs"][fold] or len(vv) != expected["val_graphs"][fold]:
            raise SystemExit(f"REFUSE: graph counts {fold} fit/val {len(vf)}/{len(vv)} != protocol")
        n_sup = int(sum(int(v["supervised"].sum()) for v in vv))
        if n_sup != expected["supervised_rows"][fold]:
            raise SystemExit(f"REFUSE: supervised rows {fold} {n_sup} != {expected['supervised_rows'][fold]}")
    if int(len(man)) != int(expected["unique_supervised_keys"]) or int(man.duplicated(["session", "record"]).sum()) != 0:
        raise SystemExit("REFUSE: manifest unique key count mismatch")
    task_matrix = {
        "run_id": run_id, "protocol_sha256": protocol_sha, "created_at": nc.now_iso(),
        "new_runs_total": 6, "pilot_runs": 2, "remaining_runs": 4,
        "tasks": [{"architecture": ARCH, "fold": f, "seed": int(s), "pilot": int(s) == PILOT_SEED,
                   "task_key": na.task_key(f, int(s), protocol_sha, run_id),
                   "expected_params_registered": na.REGISTERED_PARAMS,
                   "expected_params_participating": na.PARTICIPATING_PARAMS,
                   "expected_params_graph_unused": na.GRAPH_PARAMS}
                  for s in SEEDS for f in FOLDS],
        "baseline_replay": [{"architecture": "G1", "role": "frozen M4-B checkpoints reused, replay only",
                             "fold": f, "seed": int(s),
                             "checkpoint": f"results/p2/m4b_20261230_1930/arch/checkpoints/G1/{f}_seed_{s}.pt"}
                            for s in SEEDS for f in FOLDS],
        "background": [{"architecture": "G0", "role": "M3 C4 frozen predictions, background only, not reranked"}],
        "context_only": ["G1 inference-time graph-off (audit_118 inference_only.csv)"],
        "excluded": ["G2", "homograph", "no-service", "GRU", "VM", "long", "deploy", "M5"],
    }
    (run_dir / "task_matrix.json").write_text(json.dumps(task_matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # train config
    train_cfg = {"max_epochs": 61, "patience": 6, "torch_threads": 4, "max_rounds": 500,
                 "early_stopping_rounds": 20, "nthread": 8}
    if test_mode:
        train_cfg["max_epochs"] = int(args.test_budget)
        train_cfg["patience"] = 1 if args.test_budget <= 2 else min(int(args.test_budget), 6)
    train_code_manifest = run_dir / "snapshot_manifest_train.json"
    train_code_sha = nc.sha(train_code_manifest) if train_code_manifest.exists() else None
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists() and args.resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_sha256") != protocol_sha:
            raise SystemExit("REFUSE: run manifest protocol hash mismatch on resume")
    elif manifest_path.exists() and test_mode:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_sha256") != protocol_sha:
            raise SystemExit("REFUSE: run manifest protocol hash mismatch")
    else:
        manifest = {"run_id": run_id, "protocol": str(cfg_path.relative_to(ROOT)), "protocol_sha256": protocol_sha,
                    "created_at": nc.now_iso(), "test_mode": bool(test_mode),
                    "test_budget": train_cfg["max_epochs"] if test_mode else None,
                    "config_snapshot_sha256": protocol_sha, "tasks": [], "failures": [], "replays": []}
    manifest["code_snapshot"] = snapshot_info
    manifest["train_snapshot_manifest_sha256"] = train_code_sha
    manifest["input_digests"] = input_digests
    manifest["budget"] = dict(train_cfg)
    manifest["status"] = "running"
    manifest["last_invocation"] = {"started_at": nc.now_iso(), "seeds_requested": seeds, "folds_requested": folds,
                                   "phase": args.phase, "resume": bool(args.resume), "test_mode": bool(test_mode),
                                   "command": [sys.executable] + sys.argv}
    nc.write_json(manifest_path, manifest)
    install_runtime_patches()
    adapter.install_forward_hook()
    # 120C: if a pilot report exists, its bound input digests must equal the CURRENT actual input.
    _rep_path = run_dir / "pilot_report.json"
    if _rep_path.exists():
        _rep = json.loads(_rep_path.read_text(encoding="utf-8"))
        _bad = [f for f in FOLDS if (_rep.get("input_digests") or {}).get(f) != input_digests.get(f)]
        if _bad:
            _fd = {"key": f"{_bad[0]}/combined", "expected": (_rep.get("input_digests") or {}).get(_bad[0]),
                   "actual": input_digests.get(_bad[0])}
            manifest["failures"] = list(manifest.get("failures", [])) + [
                {"scope": "startup_input_digest", "error": "current actual input differs from pilot report bound input; "
                 "refusing to start any task", "first_diff": _fd, "minimal_rerun_set": _bad}]
            manifest["status"] = "failed_input_mismatch"
            manifest["input_digest_mismatch"] = _fd
            nc.write_json(manifest_path, manifest)
            print(f"[nograph] REFUSE: input digest mismatch vs pilot report at {_fd['key']}: "
                  f"expected={_fd['expected']} actual={_fd['actual']} (0 optimizer steps)", flush=True)
            return 1
    order_seeds = sorted(seeds, key=lambda s: (s != PILOT_SEED, s))
    if args.phase == "pilot":
        order_seeds = [PILOT_SEED]
    if args.phase == "rest":
        order_seeds = [s for s in order_seeds if s != PILOT_SEED]
    tasks = [{"fold": f, "seed": int(s), "pilot": int(s) == PILOT_SEED} for s in order_seeds for f in folds]
    failures = list(manifest.get("failures", []))
    completed = {(t.get("fold"), int(t.get("seed", -1))) for t in manifest.get("tasks", []) if t.get("status") == "ok"}
    expected_all = {(f, int(s)) for s in SEEDS for f in FOLDS}
    gate_result: Optional[Dict[str, Any]] = None
    pilot_verified = False
    non_pilot_requested = any(int(t["seed"]) != PILOT_SEED for t in tasks)

    def block_gate(reason_scope: str) -> int:
        nonlocal failures
        failures.append({"scope": reason_scope, "error": "first-batch gate failed; no non-first task started",
                         "gate": gate_result})
        manifest["failures"] = failures
        manifest["status"] = "blocked_first_batch_gate"
        manifest["first_batch_gate"] = gate_result
        manifest["last_invocation"]["finished_at"] = nc.now_iso()
        nc.write_json(manifest_path, manifest)
        print(f"[nograph] BLOCKED first-batch gate: {gate_result.get('reasons')}", flush=True)
        return 1

    # If ONLY non-first tasks are requested (no pilot task in this invocation), gate BEFORE doing any work.
    # A normal all-seeds entry runs the pilot tasks first, then gates before its first non-first task.
    if non_pilot_requested and not any(int(t["seed"]) == PILOT_SEED for t in tasks):
        _cur = adapter.current_bound(na, data, FOLDS)
        gate_result = first_batch_gate(run_dir, protocol_sha, cfg, test_mode,
                                       run_dir / "arch/audits/first_batch_gate.json",
                                       input_digests=_cur["input_digests"], input_detail=_cur["detail"])
        manifest["first_batch_gate"] = gate_result
        if not gate_result["passed"]:
            return block_gate("first_batch_gate")
        pilot_verified = True
        print(f"[nograph] first-batch gate passed (before non-first tasks); reverified={gate_result['reverified'].get('ran')}", flush=True)

    for i, task in enumerate(tasks, 1):
        fold, seed = task["fold"], task["seed"]
        tkey = na.task_key(fold, seed, protocol_sha, run_id)
        # Gate before EVERY non-first task. The expensive full pilot replay is
        # cached in first_batch_gate after its first pass, but the cheap guard
        # below re-checks protocol/config, pilot verification/report hashes,
        # current pilot weights and dependency/source/input fingerprints every
        # time a non-first task is about to start (normal transition, later
        # seeds/folds, rest-only entry and --resume all reach this point).
        if seed != PILOT_SEED:
            _cur = adapter.current_bound(na, data, FOLDS)
            if not pilot_verified:
                gate_result = first_batch_gate(run_dir, protocol_sha, cfg, test_mode,
                                               run_dir / "arch/audits/first_batch_gate.json",
                                               input_digests=_cur["input_digests"], input_detail=_cur["detail"])
                manifest["first_batch_gate"] = gate_result
                if not gate_result["passed"]:
                    return block_gate("first_batch_gate")
                pilot_verified = True
            guard_log = run_dir / "arch/audits/fast_guard" / f"{fold}_seed_{seed}.json"
            fg = fast_guard_non_first(run_dir, protocol_sha, cfg, _cur["input_digests"], guard_log,
                                      input_detail=_cur["detail"])
            manifest["fast_guard_before_non_first_task"] = fg
            if not fg["passed"]:
                gate_result = {"checked_at": fg["checked_at"], "passed": False, "reasons": fg["reasons"],
                               "fast_guard": fg, "protocol_sha256": protocol_sha}
                manifest["first_batch_gate"] = gate_result
                return block_gate("fast_guard_before_non_first_task")
            nc.write_json(manifest_path, manifest)
            print(f"[nograph] fast guard passed before {fold} seed={seed} binding={fg.get('binding_sha256')}", flush=True)
        # 120C: build the ACTUAL view pair from current data and verify it against the
        # frozen/bound digests BEFORE anything else; the same pair is passed to the trainer.
        try:
            _vt = adapter.build_verified_views(na, data, fold, start_bound,
                                               task={"fold": fold, "seed": int(seed), "candidate": ARCH},
                                               log_path=run_dir / "arch/audits/input_adapter" / f"{fold}_seed_{seed}.json")
        except adapter.InputMismatch as exc:
            _cur = adapter.current_bound(na, data, FOLDS)
            gate_result = {"checked_at": nc.now_iso(), "passed": False, "reasons": [str(exc)],
                           "first_diff": exc.first_diff, "input_digests": _cur["input_digests"]}
            manifest["first_batch_gate"] = gate_result
            manifest["failures"] = list(manifest.get("failures", [])) + [
                {"fold": fold, "seed": seed, "task_key": tkey, "error": str(exc), "first_diff": exc.first_diff,
                 "optimizer_steps": adapter.STATS["adam_steps"], "minimal_rerun_set": [f"{fold}|{seed}"]}]
            manifest["status"] = "failed_input_mismatch"
            nc.write_json(manifest_path, manifest)
            print(f"[nograph] FAILED input check {fold} seed={seed}: {exc}", flush=True)
            return 1
        vf, vv = _vt["views_fit"], _vt["views_val"]
        _task_digest = _vt["combined_digest"]
        # completed / invalid check (full re-verification incl. replay)
        st = completed_task_status(run_dir, fold, seed, cfg, vf, vv, man, protocol_sha, run_id)
        if st["state"] == "complete":
            if not args.resume and not test_mode:
                raise SystemExit(f"REFUSE: task artifacts exist without --resume: {fold} seed={seed}")
            print(f"[nograph {i}/{len(tasks)}] SKIP verified complete {fold} seed={seed} best_epoch={st.get('best_epoch')} "
                  f"replay_diff={st.get('max_abs_prob_diff')} flips={st.get('class_flips')}", flush=True)
            completed.add((fold, seed))
            # ensure manifest record exists even if manifest was rebuilt
            if not any(t.get("fold") == fold and int(t.get("seed", -1)) == seed and t.get("status") == "ok"
                       for t in manifest.get("tasks", [])):
                rj = json.loads(task_paths(arch_dir, fold, seed)["result"].read_text(encoding="utf-8"))
                manifest["tasks"].append({"architecture": ARCH, "fold": fold, "seed": seed, "status": "ok",
                                          "task_key": tkey, "pilot": seed == PILOT_SEED,
                                          "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
                                          "result_sha256": nc.sha(task_paths(arch_dir, fold, seed)["result"]),
                                          "checkpoint_sha256": nc.sha(task_paths(arch_dir, fold, seed)["checkpoint"]),
                                          "skipped_after_reverify": True})
                nc.write_json(manifest_path, manifest)
            continue
        if st["state"] in ("partial", "invalid"):
            if not args.resume:
                msg = f"refuse partial/invalid artifacts without --resume: {fold} seed={seed}: {st}"
                failures.append({"fold": fold, "seed": seed, "task_key": tkey, "error": msg})
                manifest["failures"] = failures; manifest["status"] = "failed"; nc.write_json(manifest_path, manifest)
                print(f"[nograph] FAILED: {msg}", flush=True)
                return 1
            archived = archive_failure(arch_dir, fold, seed, f"interrupted/invalid before resume: {st}")
            failures.append({"fold": fold, "seed": seed, "task_key": tkey,
                             "error": f"interrupted/invalid task archived and restarted from same seed: {st}",
                             "archived_to": archived, "kept_failure_logs": True})
            manifest["failures"] = failures
            print(f"[nograph] archived invalid/partial {fold} seed={seed} -> {archived}; restarting from same seed", flush=True)
            nc.write_json(manifest_path, manifest)
        _ORDER_RECORDS.clear()
        _AUDIT.update({"active": True, "first_step": None, "model": None, "counter": None})
        adapter.reset_task_audit()
        adapter.reset_stats()
        t_task = time.perf_counter()
        try:
            _adapter_audit_path = run_dir / "arch/audits/input_adapter" / f"{fold}_seed_{seed}.json"
            _, _adapter_audit = adapter.verified_task(
                {"candidate": ARCH, "fold": fold, "seed": int(seed), "pilot": seed == PILOT_SEED},
                na, data, train_cfg, arch_dir, start_bound, audit_path=_adapter_audit_path)
        except adapter.InputMismatch as exc:
            _AUDIT["active"] = False
            manifest["failures"] = list(manifest.get("failures", [])) + [
                {"fold": fold, "seed": seed, "task_key": tkey,
                 "error": f"input check rejected before any optimizer step: {exc}", "first_diff": exc.first_diff,
                 "optimizer_steps": adapter.STATS["adam_steps"], "minimal_rerun_set": [f"{fold}|{seed}"]}]
            manifest["status"] = "failed_input_mismatch"
            nc.write_json(manifest_path, manifest)
            print(f"[nograph] FAILED input check {fold} seed={seed}: {exc}", flush=True)
            return 1
        except Exception as exc:  # noqa: BLE001
            import traceback
            _AUDIT["active"] = False
            failures.append({"fold": fold, "seed": seed, "task_key": tkey,
                             "error": f"{type(exc).__name__}: {exc}",
                             "traceback_tail": traceback.format_exc().splitlines()[-8:],
                             "minimal_rerun_set": [f"{fold}|{seed}"]})
            manifest["failures"] = failures; manifest["status"] = "failed"
            manifest["last_invocation"]["last_error"] = failures[-1]
            nc.write_json(manifest_path, manifest)
            print(f"[nograph] FAILED {fold} seed={seed}: {type(exc).__name__}: {exc}", flush=True)
            return 1
        actual = list(_ORDER_RECORDS)
        counter = _AUDIT.get("counter")
        hook_counts = na.graph_call_counts(counter) if counter is not None else None
        first_step = _AUDIT.get("first_step")
        _AUDIT["active"] = False
        paths = task_paths(arch_dir, fold, seed)
        rj = json.loads(paths["result"].read_text(encoding="utf-8"))
        # validation / context counts
        n_val_total = int(sum(int(v["x_dict"]["flow"].shape[0]) for v in vv))
        n_val_sup = int(sum(int(v["supervised"].sum()) for v in vv))
        n_val_items = int(sum(1 for v in vv if int(v["supervised"].sum()) > 0))
        n_fit_items = int(sum(1 for v in vf if int(v["supervised"].sum()) > 0))
        # augment result with task identity/fingerprints before hashing
        rj.update({"task_key": tkey, "protocol_sha256": protocol_sha, "run_id": run_id, "architecture": ARCH,
                   "architecture_class": na.ARCH_CLASS, "graph_branch": False,
                   "task_identity": {"dataset": "public_5class", "class_names": na.CLASSES, "flow_dim": 99},
                   "input_digest": _task_digest,
                   "trainer_input_digest_first_epoch": _adapter_audit["trainer_input_digest_actual_first_epoch"],
                   "input_adapter_verified_before_trainer": True, "parameters": {
                       "registered": na.REGISTERED_PARAMS, "participating": na.PARTICIPATING_PARAMS,
                       "unused_graph_branch": na.GRAPH_PARAMS},
                   "train_code_snapshot_manifest_sha256": train_code_sha,
                   "validation_counts": {"n_val_graphs": len(vv), "n_val_supervised": n_val_sup,
                                         "n_val_flow_nodes": n_val_total, "n_val_items": n_val_items,
                                         "n_fit_items": n_fit_items, "n_fit_graphs": len(vf),
                                         "n_context_val_flows_excluded": n_val_total - n_val_sup}})
        nc.write_json(paths["result"], rj)
        # actual training order trace
        trace = build_order_trace(vf, fold, int(seed), int(rj["epochs_run"]), actual, _task_digest, tkey)
        trace["trainer_input_digest_first_epoch"] = _adapter_audit["trainer_input_digest_actual_first_epoch"]
        trace["trainer_input_digest_matches_verified_views"] = _adapter_audit["trainer_input_digest_matches_verified_views"]
        trace["actual_forward_order_all_epochs_match"] = _adapter_audit["actual_forward_order_all_epochs_match"]
        trace["input_adapter_verified_before_trainer"] = True
        paths["order_trace"].parent.mkdir(parents=True, exist_ok=True)
        nc.write_json(paths["order_trace"], trace)
        if not trace["all_epochs_match"]:
            failures.append({"fold": fold, "seed": seed, "task_key": tkey,
                             "error": "actual fixed training order does not match target_order-sorted plan",
                             "first_diff": "order trace epoch mismatch", "minimal_rerun_set": [f"{fold}|{seed}"]})
            manifest["failures"] = failures; manifest["status"] = "failed"; nc.write_json(manifest_path, manifest)
            print(f"[nograph] FAILED order trace {fold} seed={seed}", flush=True)
            return 1
        # explicit prediction schema + per-key window/label/activity/batch/mask verification
        actual_val = adapter.LAST_VAL_EXPORT if adapter.LAST_VAL_EXPORT is not None else ma.export_actual_batches(vv, fold, "val")
        pred_info = na.finalize_predictions(paths["pred"], man, fold, int(seed), actual_export=actual_val,
                                            n_total_flows=n_val_total, n_context_flows=n_val_total - n_val_sup)
        rj["predictions_sha256"] = nc.sha(paths["pred"])
        rj["prediction_schema"] = pred_info
        # training-time branch/update audit
        hook_ok = bool(hook_counts is not None and all(hook_counts[k]["train"] == 0 and hook_counts[k]["val"] == 0
                                                       for k in ("GATConv", "graph_encoder_conv", "graph_proj")))
        expected_counts = {"model_forward": {"train": int(rj["epochs_run"]) * n_fit_items,
                                             "val": (int(rj["epochs_run"]) + 1) * n_val_items},
                           "flow_encoder": {"train": int(rj["epochs_run"]) * n_fit_items,
                                            "val": (int(rj["epochs_run"]) + 1) * n_val_items},
                           "norm": {"train": int(rj["epochs_run"]) * n_fit_items,
                                    "val": (int(rj["epochs_run"]) + 1) * n_val_items},
                           "classifier": {"train": int(rj["epochs_run"]) * n_fit_items,
                                          "val": (int(rj["epochs_run"]) + 1) * n_val_items},
                           "GATConv": {"train": 0, "val": 0}, "graph_encoder_conv": {"train": 0, "val": 0},
                           "graph_proj": {"train": 0, "val": 0}}
        counts_match = bool(hook_counts is not None and hook_counts == expected_counts)
        first_ok = bool(first_step is not None and first_step["flow_grads_all_present_nonzero_finite"]
                        and first_step["graph_grads_all_none_or_zero"]
                        and first_step["n_params_with_nonzero_grad"] == na.PARTICIPATING_PARAMS
                        and first_step["registered_params"] == na.REGISTERED_PARAMS
                        and first_step["graph_params_unchanged_after_adam_incl_weight_decay"]
                        and first_step["flow_params_any_changed"]
                        and first_step["lr"] == 0.005 and first_step["weight_decay"] == 1e-4)
        audit = {"generated_at": nc.now_iso(), "architecture": ARCH, "architecture_class": na.ARCH_CLASS,
                 "graph_branch": False, "flow_path": na.FLOW_PATH, "fold": fold, "seed": int(seed),
                 "task_key": tkey, "protocol_sha256": protocol_sha, "input_digest": _task_digest,
                 "input_adapter_verified_before_trainer": True,
                 "trainer_input_digest_first_epoch": _adapter_audit["trainer_input_digest_actual_first_epoch"],
                 "trainer_input_digest_matches_verified_views": _adapter_audit["trainer_input_digest_matches_verified_views"],
                 "actual_forward_order_all_epochs_match": _adapter_audit["actual_forward_order_all_epochs_match"],
                 "identity": na.verify_model_identity(na.build_model(seed=int(seed))),
                 "hook_counts_actual": hook_counts, "hook_counts_expected": expected_counts,
                 "hook_counts_match": counts_match, "graph_calls_zero": hook_ok,
                 "first_real_training_batch_update": first_step,
                 "first_real_training_batch_ok": first_ok,
                 "order_all_epochs_match": trace["all_epochs_match"],
                 "n_fit_items": n_fit_items, "n_val_items": n_val_items,
                 "epochs_run": int(rj["epochs_run"]),
                 "note": "forward hooks attached to the actual trained model; counts cover every train epoch forward and every validation forward incl. final reload; first Adam step audit includes weight decay"}
        nc.write_json(paths["audit"], audit)
        rj["audit"] = {"path": str(paths["audit"].relative_to(run_dir)), "sha256": nc.sha(paths["audit"]),
                       "hook_counts_match": counts_match, "graph_calls_zero": hook_ok,
                       "first_real_training_batch_ok": first_ok}
        # identity binding (weight/log/pred/task/protocol/input/code)
        ident = na.write_identity(paths["identity"], fold=fold, seed=int(seed), protocol_sha256=protocol_sha,
                                  input_digest=_task_digest, weight_sha256=nc.sha(paths["checkpoint"]),
                                  run_id=run_id, task_key_value=tkey,
                                  extra={"predictions_sha256": rj["predictions_sha256"],
                                         "log_sha256": rj["log_sha256"],
                                         "train_code_snapshot_manifest_sha256": train_code_sha,
                                         "audit_sha256": nc.sha(paths["audit"]),
                                         "result_path": str(paths["result"].relative_to(run_dir))})
        rj["identity"] = {"path": str(paths["identity"].relative_to(run_dir)), "sha256": nc.sha(paths["identity"])}
        nc.write_json(paths["result"], rj)
        # immediate full verification (architecture reload, replay, keys, order, early stop, branch/update)
        try:
            vr = nv.verify_task(fold, int(seed), run_dir, vf, vv, cfg, man, protocol_sha, run_id,
                                require_official=(run_dir == nc.RUN_DIR))
        except Exception as exc:  # noqa: BLE001
            import traceback
            vr = {"passed": False, "failed": ["verify_exception"], "error": f"{type(exc).__name__}: {exc}",
                  "traceback_tail": traceback.format_exc().splitlines()[-8:]}
        if not vr.get("passed"):
            failures.append({"fold": fold, "seed": seed, "task_key": tkey,
                             "error": "post-task technical verification failed", "failed_checks": vr.get("failed"),
                             "first_diff": vr.get("first_diff"),
                             "minimal_rerun_set": [f"{fold}|{seed}"],
                             "dependencies": nc.dependency_hashes(cfg)})
            manifest["failures"] = failures; manifest["status"] = "failed_technical_verification"
            nc.write_json(manifest_path, manifest)
            print(f"[nograph] FAILED post-task verification {fold} seed={seed}: {vr.get('failed')}", flush=True)
            return 1
        rec = {"architecture": ARCH, "fold": fold, "seed": int(seed), "status": "ok", "task_key": tkey,
               "pilot": seed == PILOT_SEED, "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
               "selector": rj.get("selector"), "loss": rj.get("loss"), "training_order": rj.get("training_order"),
               "flow_dim": rj.get("flow_dim"), "n_params_registered": rj.get("n_params"),
               "n_params_participating": na.PARTICIPATING_PARAMS,
               "n_params_graph_unused": na.GRAPH_PARAMS,
               "elapsed_wall_s": round(time.perf_counter() - t_task, 3),
               "train_seconds": rj.get("train_seconds"), "total_seconds": rj.get("total_seconds"),
               "peak_rss_mb": rj.get("peak_rss_mb"),
               "inference_seconds_per_1000_flows": rj.get("inference_seconds_per_1000_flows"),
               "input_digest": _task_digest,
               "trainer_input_digest_first_epoch": _adapter_audit["trainer_input_digest_actual_first_epoch"],
               "input_adapter_verified_before_trainer": True,
               "result": str(paths["result"].relative_to(run_dir)), "result_sha256": nc.sha(paths["result"]),
               "log_sha256": nc.sha(paths["log"]), "predictions_sha256": nc.sha(paths["pred"]),
               "checkpoint_sha256": nc.sha(paths["checkpoint"]), "identity_sha256": nc.sha(paths["identity"]),
               "audit_sha256": nc.sha(paths["audit"]),
               "order_trace": str(paths["order_trace"].relative_to(run_dir)), "order_trace_sha256": nc.sha(paths["order_trace"]),
               "order_all_epochs_match": trace["all_epochs_match"],
               "replay_max_abs_prob_diff": vr["summary"]["max_abs_prob_diff"],
               "replay_class_flips": vr["summary"]["class_flips"],
               "graph_calls_zero": hook_ok, "hook_counts_match": counts_match,
               "first_real_training_batch_ok": first_ok,
               "prediction_schema_passed": pred_info["passed"]}
        manifest["tasks"] = [x for x in manifest.get("tasks", [])
                             if (x.get("fold"), int(x.get("seed", -1))) != (fold, int(seed))]
        manifest["tasks"].append(rec)
        manifest["tasks"].sort(key=lambda x: (int(x["seed"]), x["fold"]))
        manifest["failures"] = failures
        manifest["status"] = "running"
        manifest["last_invocation"]["last_completed"] = rec
        nc.write_json(manifest_path, manifest)
        print(f"[nograph {i}/{len(tasks)}] {fold} seed={seed} best_epoch={rj.get('best_epoch')} sel={rj.get('best_selector_value')} "
              f"epochs={rj.get('epochs_run')} hooks_ok={counts_match} first_step_ok={first_ok} "
              f"replay_diff={vr['summary']['max_abs_prob_diff']} flips={vr['summary']['class_flips']} "
              f"elapsed={rec['elapsed_wall_s']}s", flush=True)
        completed.add((fold, seed))
        # pilot gate: after both seed42 tasks complete, before ANY non-first task
        done = {(t.get("fold"), int(t.get("seed", -1))) for t in manifest["tasks"] if t.get("status") == "ok"}
        pilot_done = all((f, PILOT_SEED) in done for f in FOLDS)
        remaining_requested = any(int(t["seed"]) != PILOT_SEED for t in tasks)
        if not test_mode and pilot_done and (remaining_requested or args.phase == "pilot") and not pilot_verified:
            _cur = adapter.current_bound(na, data, FOLDS)
            gate_result = first_batch_gate(run_dir, protocol_sha, cfg, test_mode,
                                           run_dir / "arch/audits/first_batch_gate.json",
                                           input_digests=_cur["input_digests"], input_detail=_cur["detail"])
            manifest["first_batch_gate"] = gate_result
            nc.write_json(manifest_path, manifest)
            if not gate_result["passed"]:
                return block_gate("pilot_gate")
            pilot_verified = True
            print(f"[nograph] pilot gate passed (seed 42 both folds verified); continuing", flush=True)
            if args.phase == "pilot":
                manifest["status"] = "pilot_complete"
                manifest["last_invocation"]["finished_at"] = nc.now_iso()
                manifest["last_invocation"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
                manifest["round_timing"] = {"whole_invocation_elapsed_s": round(time.perf_counter() - t0, 3),
                                            "sum_task_elapsed_wall_s": float(sum(t.get("elapsed_wall_s", 0.0) for t in manifest["tasks"])),
                                            "sum_train_seconds": float(sum((t.get("train_seconds") or 0.0) for t in manifest["tasks"]))}
                nc.write_json(manifest_path, manifest)
                print(f"[nograph] pilot phase complete; all_passed={gate_result['passed']}", flush=True)
                return 0
    # after loop: all requested tasks processed
    done = {(t.get("fold"), int(t.get("seed", -1))) for t in manifest["tasks"] if t.get("status") == "ok"}
    all_six = expected_all.issubset(done)
    if not test_mode and all_six and not args.skip_post:
        # report-time snapshots are saved by report before generating tables; verify review compares them
        post = run_post_steps(run_dir, cfg_path)
        manifest["post_steps"] = post
        manifest["post_steps_all_passed"] = bool(len(post) == 3 and all(s["returncode"] == 0 for s in post))
        if (run_dir / "technical_verification.json").exists():
            manifest["replay_counts"] = dynamic_replay_counts(run_dir)
        if (run_dir / "technical_verification.json").exists():
            manifest["replay_counts"] = dynamic_replay_counts(run_dir)
        # frozen artifacts unchanged after training
        frozen = {}
        for name, cdir, cfile in [
            ("m3_run", ROOT / cfg["frozen_inputs"]["m3"]["run_dir"], "checksums.txt"),
            ("m3_prepared", ROOT / cfg["frozen_inputs"]["m3"]["prepared_dir"], "prepared_checksums.txt"),
            ("m4a_run", ROOT / cfg["frozen_inputs"]["m4a"]["run_dir"], "checksums.txt"),
            ("m4b_run", ROOT / cfg["frozen_inputs"]["m4b"]["run_dir"], "checksums.txt"),
        ]:
            r = subprocess.run(["shasum", "-a", "256", "-c", cfile], cwd=str(cdir), capture_output=True, text=True)
            frozen[name] = {"returncode": r.returncode,
                            "ok_lines": sum(1 for l in r.stdout.splitlines() if l.endswith(": OK")),
                            "fail_lines": sum(1 for l in r.stdout.splitlines() if l.strip() and not l.endswith(": OK"))}
        manifest["frozen_recheck_after"] = frozen
        manifest["frozen_unchanged_after_training"] = bool(all(v["returncode"] == 0 for v in frozen.values()))
    manifest["completed_tasks"] = len(done)
    manifest["all_six_complete"] = bool(all_six)
    manifest["last_invocation"]["finished_at"] = nc.now_iso()
    manifest["last_invocation"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
    manifest["round_timing"] = {
        "whole_invocation_elapsed_s": round(time.perf_counter() - t0, 3),
        "sum_task_elapsed_wall_s": float(sum(t.get("elapsed_wall_s", 0.0) for t in manifest["tasks"])),
        "sum_train_seconds": float(sum((t.get("train_seconds") or 0.0) for t in manifest["tasks"])),
        "note": "train vs whole-round recorded separately; whole invocation includes verification/replay/report/post steps",
    }
    if test_mode:
        manifest["status"] = "test_complete" if manifest.get("failures") == [] else "test_failed"
        nc.write_json(manifest_path, manifest)
        print(f"[nograph] test done tasks={len(done)} status={manifest['status']} elapsed={round(time.perf_counter()-t0,2)}s", flush=True)
        return 0
    if not all_six:
        manifest["status"] = "partial"
    elif manifest.get("frozen_unchanged_after_training") is False:
        manifest["status"] = "failed_frozen_changed"
    elif manifest.get("post_steps_all_passed") is False:
        manifest["status"] = "failed_post_steps"
    else:
        manifest["status"] = "complete"
    manifest["replay_counts"] = dynamic_replay_counts(run_dir) if all_six else manifest.get("replay_counts")
    # explicit failure / recovery list (empty failures is still preserved)
    nc.write_json(run_dir / "failures.json", {"generated_at": nc.now_iso(), "run_id": run_id,
                                               "failures": failures, "archived_failure_dirs": sorted(
                                                   str(p.relative_to(run_dir)) for p in (arch_dir / "failures").glob("*")) if (arch_dir / "failures").exists() else [],
                                               "recovery": "task-level only; completed tasks skipped only after per-item re-verification; invalid/partial archived with logs kept; no round-level resume",
                                               "gate": manifest.get("first_batch_gate")})
    # record the checksums command in the manifest BEFORE running it; checksums.txt is written LAST
    checksums_cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m4a_checksums.py"), "--run-dir", str(run_dir), "--write-info"]
    manifest["checksums"] = {"command": checksums_cmd, "written_last": True,
                             "note": "run after final run_manifest/technical_verification writes; lead may regenerate full-run checksums after temporal integration"}
    manifest["last_invocation"]["finished_at"] = nc.now_iso()
    nc.write_json(manifest_path, manifest)
    checksums = None
    if all_six or test_mode:
        r = subprocess.run(checksums_cmd, cwd=str(ROOT), capture_output=True, text=True)
        checksums = {"returncode": r.returncode, "stdout_tail": r.stdout.strip().splitlines()[-3:]}
        if r.returncode != 0:
            manifest["status"] = "failed_checksums"; manifest["checksums"]["returncode"] = r.returncode
            nc.write_json(manifest_path, manifest)
            r2 = subprocess.run(checksums_cmd, cwd=str(ROOT), capture_output=True, text=True)
            checksums = {"returncode": r2.returncode, "stdout_tail": r2.stdout.strip().splitlines()[-3:]}
        print(f"[nograph] checksums rc={checksums['returncode']} {checksums['stdout_tail']}", flush=True)
    print(f"[nograph] done completed_total={len(done)} all_six={all_six} status={manifest['status']} "
          f"elapsed={round(time.perf_counter()-t0,2)}s", flush=True)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
