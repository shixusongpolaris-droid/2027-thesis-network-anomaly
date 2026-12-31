#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1_no_service training entry (task 121).

6 new runs = G1_no_service x 2 folds x 3 seeds (42, 2027, 3407).  First batch =
seed 42 x fold_a/fold_b.  Before EVERY task the reusable adapter
(m4b_train_adapter.py) rebuilds the actual train/val views from current data,
compares their component digests with the frozen preflight / pilot-bound
digests, and passes the SAME verified view pair directly to the trainer.
Optimizer updates are validated before the first step (0 steps on rejection).

Outputs only under results/p2/m4b_no_service_<run_id>/; read-only upstream.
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
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_no_service_arch as ns  # noqa: E402
from scripts.p2 import m4b_no_service_common as nsc  # noqa: E402
from scripts.p2 import m4b_no_service_verify as nv  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402

DEFAULT_CONFIG = nsc.DEFAULT_CONFIG
ARCH = ns.ARCH
FOLDS = nsc.FOLDS
SEEDS = nsc.SEEDS
PILOT_SEED = 42
_ORIG_MAKE = None
_ORIG_ADAM = torch.optim.Adam
_AUDIT: Dict[str, Any] = {"active": False, "first_step": None, "model": None, "counter": None, "init": None}


class AuditedAdam(_ORIG_ADAM):
    """Adam recording the first actual training update (incl. weight decay).

    The first optimizer step validates the trainer input (adapter) BEFORE
    super().step(); a mismatch raises InputMismatch and leaves 0 updates.
    """

    def step(self, closure=None):
        audit = _AUDIT
        if audit.get("active") and audit.get("first_step") is None and audit.get("model") is not None:
            model = audit["model"]
            adapter.assert_first_step_inputs()  # raises before any parameter update
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            grads = {n: (None if p.grad is None else float(p.grad.detach().double().norm().item()))
                     for n, p in model.named_parameters()}
            out = super().step(closure)
            adapter.STATS["adam_steps"] += 1
            after = {n: p.detach().clone() for n, p in model.named_parameters()}
            flow_names = ns.FLOW_PARAM_NAMES
            grad_active = [k for k in ns.graph_param_names() if not k.startswith(ns.NON_GRAD_PARAM_PREFIXES)]
            non_grad = [k for k in ns.graph_param_names() if k.startswith(ns.NON_GRAD_PARAM_PREFIXES)]
            flow_delta = {k: float((after[k] - before[k]).abs().max().item()) for k in flow_names}
            graph_delta = {k: float((after[k] - before[k]).abs().max().item()) for k in grad_active}
            nongrad_delta = {k: float((after[k] - before[k]).abs().max().item()) for k in non_grad}
            flow_eq = {k: bool(torch.equal(before[k], after[k])) for k in flow_names}
            ga_eq = {k: bool(torch.equal(before[k], after[k])) for k in grad_active}
            ng_eq = {k: bool(torch.equal(before[k], after[k])) for k in non_grad}
            n_grad = int(sum(int(dict(model.named_parameters())[n].numel()) for n, v in grads.items() if v is not None))
            n_nonzero = int(sum(int(dict(model.named_parameters())[n].numel()) for n, v in grads.items()
                                if v is not None and v > 0))
            audit["first_step"] = {
                "step_taken": True, "lr": float(self.param_groups[0]["lr"]),
                "weight_decay": float(self.param_groups[0].get("weight_decay", 0.0)),
                "registered_params": int(sum(int(p.numel()) for p in model.parameters())),
                "n_params_with_grad_tensor": n_grad, "n_params_with_nonzero_grad": n_nonzero,
                "n_params_grad_active_expected": ns.GRAD_ACTIVE_PARAMS,
                "n_params_non_grad_unused_output_expected": ns.NON_GRAD_UNUSED_OUTPUT_PARAMS,
                "flow_grad_norms": {k: grads[k] for k in flow_names},
                "host_graph_grad_norms": {k: grads[k] for k in grad_active},
                "non_grad_unused_output_grad_norms": {k: grads[k] for k in non_grad},
                "flow_grads_all_present_nonzero_finite": bool(all(
                    grads[k] is not None and np.isfinite(grads[k]) and grads[k] > 1e-12 for k in flow_names)),
                "host_graph_grads_all_present_nonzero_finite": bool(all(
                    grads[k] is not None and np.isfinite(grads[k]) and grads[k] > 1e-12 for k in grad_active)),
                "non_grad_unused_output_grads_all_none_or_zero": bool(all(
                    grads[k] is None or (np.isfinite(grads[k]) and grads[k] == 0.0) for k in non_grad)),
                "all_grads_finite": bool(all(v is None or np.isfinite(v) for v in grads.values())),
                "flow_max_abs_delta": flow_delta, "host_graph_max_abs_delta": graph_delta,
                "non_grad_unused_output_max_abs_delta": nongrad_delta,
                "flow_params_changed": {k: not v for k, v in flow_eq.items()},
                "flow_params_any_changed": bool(any(not v for v in flow_eq.values())),
                "grad_active_params_changed": {k: not v for k, v in ga_eq.items()},
                "grad_active_params_all_changed": bool(all(not v for v in ga_eq.values())),
                "non_grad_params_bitwise_unchanged": bool(all(ng_eq.values())),
                "non_grad_params_unchanged_after_adam_incl_weight_decay": bool(all(ng_eq.values())),
                "param_digest_before": ns._param_digest(before), "param_digest_after": ns._param_digest(after),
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
        "input_audit": arch_dir / "audits" / "input_adapter" / f"{fold}_seed_{seed}.json",
    }


def install_runtime_patches() -> None:
    global _ORIG_MAKE
    if _ORIG_MAKE is None:
        _ORIG_MAKE = mmodel.make_model

    def factory(candidate, flow_dim, seed):
        model = ns.make_model_for_candidate(candidate, flow_dim, seed)
        _AUDIT["model"] = model
        _AUDIT["counter"] = ns.get_active_counter()
        _AUDIT["init"] = ns.get_last_init()
        return model

    mmodel.make_model = factory
    torch.optim.Adam = AuditedAdam
    adapter.install_forward_hook()


# ---------------------------------------------------------------------------
# Frozen bound input digests
# ---------------------------------------------------------------------------
def load_bound(run_dir: Path, arch_module: Any = ns) -> Optional[Dict[str, Any]]:
    """Bound input digest record: pilot report (after pilot) else preflight."""
    rep = run_dir / "pilot_report.json"
    if rep.exists():
        r = json.loads(rep.read_text(encoding="utf-8"))
        if isinstance(r.get("input_digest_detail"), Mapping) and r.get("input_digest_detail"):
            return {"architecture": r.get("architecture") if isinstance(r.get("architecture"), str) else ARCH,
                    "detail": r["input_digest_detail"],
                    "input_digests": r.get("input_digests", {}), "source": "pilot_report.json"}
    pre = run_dir / "preflight.json"
    if pre.exists():
        p = json.loads(pre.read_text(encoding="utf-8"))
        if isinstance(p.get("input_digest_detail"), Mapping) and p.get("input_digest_detail"):
            return {"architecture": p.get("architecture") if isinstance(p.get("architecture"), str) else ARCH,
                    "detail": p["input_digest_detail"],
                    "input_digests": p.get("input_digests", {}), "source": "preflight.json"}
    man = run_dir / "run_manifest.json"
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        if isinstance(m.get("input_digest_detail"), Mapping) and m.get("input_digest_detail"):
            return {"architecture": ARCH, "detail": m["input_digest_detail"],
                    "input_digests": m.get("input_digests", {}), "source": "run_manifest.json"}
    return None


# ---------------------------------------------------------------------------
# Pilot binding / fast guard / first-batch gate
# ---------------------------------------------------------------------------
PILOT_BINDING_REL = "arch/audits/pilot_gate_binding.json"
BINDING_SCALAR_KEYS = ("run_id", "protocol_sha256", "config_snapshot_sha256",
                       "pilot_verification_sha256", "pilot_report_sha256",
                       "train_snapshot_manifest_sha256")
BINDING_MAP_KEYS = ("dependency_hashes", "train_source_hashes", "input_digests", "pilot_weight_hashes")


def _pilot_weight_hashes(arch_dir: Path) -> Dict[str, Optional[str]]:
    out = {}
    for fold in FOLDS:
        p = task_paths(arch_dir, fold, PILOT_SEED)["checkpoint"]
        out[f"{fold}|{PILOT_SEED}"] = nsc.sha(p) if p.exists() else None
    return out


def _source_snapshot_hashes() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for rel in nsc.TRAIN_SNAPSHOT_FILES:
        p = ROOT / rel
        out[rel] = nsc.sha(p) if p.exists() else None
    return out


def _pilot_binding_values(run_dir: Path, protocol_sha: str, cfg: Mapping[str, Any],
                          bound: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    ver_path = run_dir / "pilot_verification.json"
    rep_path = run_dir / "pilot_report.json"
    snap_path = run_dir / "config_snapshot.yaml"
    manifest_path = run_dir / "snapshot_manifest_train.json"
    return {
        "run_id": str(cfg["output"]["run_id"]),
        "protocol_sha256": protocol_sha,
        "config_snapshot_sha256": nsc.sha(snap_path) if snap_path.exists() else None,
        "pilot_verification_sha256": nsc.sha(ver_path) if ver_path.exists() else None,
        "pilot_report_sha256": nsc.sha(rep_path) if rep_path.exists() else None,
        "pilot_weight_hashes": _pilot_weight_hashes(run_dir / "arch"),
        "dependency_hashes": nsc.dependency_hashes(cfg),
        "train_source_hashes": _source_snapshot_hashes(),
        "input_digests": dict((bound or {}).get("input_digests", {})) if bound else None,
        "input_digest_detail": (bound or {}).get("detail") if bound else None,
        "train_snapshot_manifest_sha256": nsc.sha(manifest_path) if manifest_path.exists() else None,
    }


def _binding_differences(saved: Mapping[str, Any], current: Mapping[str, Any]) -> List[str]:
    reasons: List[str] = []
    for k in BINDING_SCALAR_KEYS:
        if saved.get(k) != current.get(k):
            reasons.append(f"pilot gate binding mismatch: {k} (saved={saved.get(k)}, current={current.get(k)})")
    for k in BINDING_MAP_KEYS + ("input_digest_detail",):
        sm = saved.get(k); cm = current.get(k)
        if k == "input_digest_detail":
            for fold in FOLDS:
                a = (sm or {}).get(fold) if isinstance(sm, Mapping) else None
                b = (cm or {}).get(fold) if isinstance(cm, Mapping) else None
                if a != b:
                    first = None
                    if isinstance(a, Mapping) and isinstance(b, Mapping):
                        for key in ("n_fit", "n_val", "fit_digest", "val_digest", "combined"):
                            if a.get(key) != b.get(key):
                                first = {"key": f"input_digest_detail.{fold}.{key}", "expected": a.get(key),
                                         "actual": b.get(key)}
                                break
                        if first is None:
                            first = {"key": f"input_digest_detail.{fold}", "expected": "components differ",
                                     "actual": "components differ"}
                    reasons.append(f"pilot gate binding mismatch: input_digest_detail changed: {fold} "
                                   f"first_diff={first}")
            continue
        if not isinstance(sm, Mapping) or not isinstance(cm, Mapping):
            reasons.append(f"pilot gate binding mismatch: {k} is not a mapping")
            continue
        for name in sorted(set(sm) | set(cm)):
            if sm.get(name) != cm.get(name):
                reasons.append(f"pilot gate binding mismatch: {k} changed: {name} "
                               f"(saved={sm.get(name)}, current={cm.get(name)})")
    saved_weights = saved.get("pilot_weight_hashes") if isinstance(saved.get("pilot_weight_hashes"), Mapping) else {}
    for fold in FOLDS:
        key = f"{fold}|{PILOT_SEED}"
        if not saved_weights.get(key):
            reasons.append(f"pilot gate binding missing pilot weight hash: {key}")
    return reasons


def fast_guard_non_first(run_dir: Path, protocol_sha: str, cfg: Mapping[str, Any],
                         bound: Optional[Mapping[str, Any]],
                         log_path: Optional[Path] = None) -> Dict[str, Any]:
    """Fast re-check before EACH non-first task: protocol, sources, deps, pilot
    verification/report, pilot weights and CURRENT actual input digests."""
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
    current = _pilot_binding_values(run_dir, protocol_sha, cfg, bound)
    if record is not None:
        saved = record.get("values")
        if not isinstance(saved, Mapping):
            reasons.append("pilot gate binding malformed: values missing")
        else:
            reasons.extend(_binding_differences(saved, current))
        if record.get("run_id") is not None and record.get("run_id") != current["run_id"]:
            reasons.append(f"pilot gate binding run_id mismatch: {record.get('run_id')} != {current['run_id']}")
    out = {
        "checked_at": nsc.now_iso(), "passed": len(reasons) == 0, "reasons": reasons,
        "binding_path": str(binding_path.relative_to(run_dir)) if binding_path.exists() else None,
        "binding_sha256": nsc.sha(binding_path) if binding_path.exists() else None,
        "protocol_sha256": protocol_sha,
        "current": {"run_id": current["run_id"], "protocol_sha256": current["protocol_sha256"],
                    "config_snapshot_sha256": current["config_snapshot_sha256"],
                    "pilot_verification_sha256": current["pilot_verification_sha256"],
                    "pilot_report_sha256": current["pilot_report_sha256"],
                    "pilot_weight_hashes": current["pilot_weight_hashes"],
                    "input_digests": current["input_digests"],
                    "train_snapshot_manifest_sha256": current["train_snapshot_manifest_sha256"],
                    "n_dependency_hashes": len(current["dependency_hashes"]),
                    "n_source_hashes": len(current["train_source_hashes"])},
        "rule": "before each non-first task, compare protocol/config, pilot verification/report, pilot weights, "
                "dependencies, sources and CURRENT actual input digests/detail against the values bound when the "
                "pilot gate passed; any missing/mismatch blocks before the task starts",
    }
    if log_path is not None:
        nsc.write_json(log_path, out)
    return out


def first_batch_gate(run_dir: Path, protocol_sha: str, cfg: Mapping[str, Any], test_mode: bool,
                     log_path: Optional[Path] = None,
                     bound: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Gate before ANY non-first task: pilot 42 A+B complete, verification exit
    code 0 / pass flag true, pilot report / deps / current weights / protocol /
    current actual input digests consistent."""
    run_id = str(cfg["output"]["run_id"])
    ver_path = run_dir / "pilot_verification.json"
    rep_path = run_dir / "pilot_report.json"
    reasons: List[str] = []
    reverify: Dict[str, Any] = {"ran": False}
    if not ver_path.exists() or not rep_path.exists():
        cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_no_service_verify.py"), "--mode", "pilot",
               "--run-dir", str(run_dir)]
        r = nsc.run_cmd(cmd, ROOT, log_path)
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
        done = {(t.get("fold"), int(t.get("seed", -1))) for t in ver.get("tasks", []) if t.get("passed")}
        for fold in FOLDS:
            if (fold, PILOT_SEED) not in done:
                reasons.append(f"pilot task {fold} seed 42 not passed/complete")
    if rep is None:
        reasons.append("pilot report missing")
    else:
        if rep.get("protocol_sha256") != protocol_sha:
            reasons.append("pilot report protocol hash mismatch vs current protocol")
        snap = run_dir / "config_snapshot.yaml"
        if not snap.exists() or rep.get("config_snapshot_sha256") != nsc.sha(snap):
            reasons.append("pilot report config snapshot hash mismatch")
        if rep.get("run_id") != run_id:
            reasons.append("pilot report run_id mismatch")
        if bound is not None:
            saved_in = rep.get("input_digests", {})
            for fold in FOLDS:
                if saved_in.get(fold) != bound.get("input_digests", {}).get(fold):
                    reasons.append(f"pilot report input digest mismatch for {fold}")
                if (rep.get("input_digest_detail") or {}).get(fold) != (bound.get("detail") or {}).get(fold):
                    reasons.append(f"pilot report input detail mismatch for {fold}")
        cur_deps = nsc.dependency_hashes(cfg)
        for k, v in (rep.get("dependencies") or {}).items():
            if cur_deps.get(k) != v:
                reasons.append(f"dependency changed since pilot report: {k}")
        cur_w = _current_checkpoint_hashes(run_dir / "arch")
        for k, v in (rep.get("weight_hashes") or {}).items():
            if cur_w.get(k) != v:
                reasons.append(f"current weight hash mismatch for {k}")
        for fold in FOLDS:
            k = f"{fold}|{PILOT_SEED}"
            if cur_w.get(k) is None:
                reasons.append(f"pilot weight missing: {k}")
            if k not in (rep.get("weight_hashes") or {}):
                reasons.append(f"pilot report lacks weight hash: {k}")
        if not test_mode:
            base = rep.get("g1_replay", {})
            if not base.get("all_passed"):
                reasons.append("pilot report baseline G1 replay not passed")
            for t in base.get("tasks", []):
                ck = ROOT / t.get("checkpoint", "")
                if not ck.exists() or nsc.sha(ck) != t.get("checkpoint_sha256"):
                    reasons.append(f"baseline G1 checkpoint changed: {t.get('checkpoint')}")
            reuse = rep.get("g1_no_graph_reuse", {})
            if not reuse.get("all_passed"):
                reasons.append("pilot report G1_no_graph reuse check not passed")
    man_path = run_dir / "run_manifest.json"
    if man_path.exists():
        m = json.loads(man_path.read_text(encoding="utf-8"))
        ok = {(t.get("fold"), int(t.get("seed", -1))) for t in m.get("tasks", []) if t.get("status") == "ok"}
        for fold in FOLDS:
            if (fold, PILOT_SEED) not in ok:
                reasons.append(f"manifest lacks completed pilot task {fold}|{PILOT_SEED}")
    else:
        reasons.append("run manifest missing")
    binding_path = run_dir / PILOT_BINDING_REL
    binding_values = _pilot_binding_values(run_dir, protocol_sha, cfg, bound)
    existing_binding: Optional[Dict[str, Any]] = None
    prior_binding_sha: Optional[str] = None
    if binding_path.exists():
        try:
            existing_binding = json.loads(binding_path.read_text(encoding="utf-8"))
            prior_binding_sha = nsc.sha(binding_path)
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
    elif len(reasons) == 0 and existing_binding is not None and reverified_now:
        rebound = True
    if len(reasons) == 0:
        if existing_binding is not None and not reverified_now:
            binding_sha = prior_binding_sha
        else:
            record = {"generated_at": nsc.now_iso(), "run_id": run_id, "protocol_sha256": protocol_sha,
                      "values": binding_values, "prior_binding_sha256": prior_binding_sha if rebound else None,
                      "rebound_after_reverify": bool(rebound),
                      "rule": "bound when the pilot gate passed; every non-first task re-checks protocol/config, pilot verification/report, pilot weights, dependency/source hashes and current actual input digests/detail before starting"}
            nsc.write_json(binding_path, record)
            binding_sha = nsc.sha(binding_path)
            binding_written = True
    passed = len(reasons) == 0
    out = {"checked_at": nsc.now_iso(), "passed": bool(passed), "reasons": reasons,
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
        nsc.write_json(log_path, out)
    return out


def _current_checkpoint_hashes(arch_dir: Path) -> Dict[str, Optional[str]]:
    out = {}
    for seed in SEEDS:
        for fold in FOLDS:
            p = task_paths(arch_dir, fold, seed)["checkpoint"]
            out[f"{fold}|{seed}"] = nsc.sha(p) if p.exists() else None
    return out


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
    nsc.write_json(dst / "failure_reason.json", {"architecture": ARCH, "fold": fold, "seed": int(seed),
                                                 "reason": reason, "archived_at": nsc.now_iso(),
                                                 "kept_failure_logs": True})
    return str(dst.relative_to(arch_dir))


def completed_task_status(run_dir: Path, fold: str, seed: int, data: Mapping[str, Any],
                          cfg: Mapping[str, Any], man: pd.DataFrame, protocol_sha: str,
                          run_id: str, bound: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    paths = task_paths(run_dir / "arch", fold, seed)
    existing = [k for k, v in paths.items() if v.exists()]
    if not existing:
        return {"state": "absent"}
    core = ["result", "log", "pred", "checkpoint", "order_trace", "identity", "audit", "input_audit"]
    if not all(paths[k].exists() for k in core):
        return {"state": "partial", "existing": existing}
    try:
        res = nv.verify_task(fold, int(seed), run_dir, data, cfg, man, protocol_sha, run_id, bound,
                             require_official=(run_dir == nsc.RUN_DIR))
        if not res.get("passed"):
            return {"state": "invalid", "failed": res.get("failed"), "summary": res.get("summary")}
        return {"state": "complete", "best_epoch": res["summary"].get("best_epoch"),
                "epochs_run": res["summary"].get("epochs_run"),
                "max_abs_prob_diff": res["summary"].get("max_abs_prob_diff"),
                "class_flips": res["summary"].get("class_flips")}
    except Exception as exc:  # noqa: BLE001
        return {"state": "invalid", "error": f"{type(exc).__name__}: {exc}"}


def run_post_steps(run_dir: Path, cfg_path: Path) -> List[Dict[str, Any]]:
    # Shared with recovery: see m4b_no_service_common.run_post_steps.
    # Training end and `--post-only`/finalize all use the same 5-step entry
    # (OOF merge + alignment validation -> verify -> report -> review -> supplement).
    cfg, _ = nsc.load_run_config(Path(run_dir).resolve())
    return nsc.run_post_steps(Path(run_dir).resolve(), cfg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--run-dir", default=None, help="override run directory (only for preflight/recovery tests)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--resume", action="store_true", help="skip only fully re-verified completed tasks")
    ap.add_argument("--phase", choices=["all", "pilot", "rest"], default="all")
    ap.add_argument("--test-budget", type=int, default=None, help="TEST ONLY: override max_epochs/patience")
    ap.add_argument("--skip-preflight-check", action="store_true", help="TEST ONLY")
    ap.add_argument("--skip-post", action="store_true", help="TEST ONLY / manual post control")
    ap.add_argument("--no-snapshots", action="store_true", help="TEST ONLY")
    ap.add_argument("--post-only", action="store_true",
                    help="formal post-process entry: rebuild OOF/verify/report/review/supplement from existing fold predictions")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_id = str(cfg["output"]["run_id"])
    if args.run_id is not None and args.run_id != run_id:
        raise SystemExit("REFUSE: run-id conflicts with protocol")
    official_dir = ROOT / "results/p2" / f"m4b_no_service_{run_id}"
    run_dir = Path(args.run_dir).resolve() if args.run_dir else official_dir
    arch_dir = run_dir / "arch"
    test_mode = args.test_budget is not None
    # 122A P1: on the official run directory ALL test-only flags are refused
    # before any write/mkdir.  Test runs must use a non-official --run-dir.
    test_only_flags = []
    if args.test_budget is not None:
        test_only_flags.append("--test-budget")
    if args.skip_preflight_check:
        test_only_flags.append("--skip-preflight-check")
    if args.skip_post:
        test_only_flags.append("--skip-post")
    if args.no_snapshots:
        test_only_flags.append("--no-snapshots")
    meta = run_dir / "run_manifest.json"
    existing = json.loads(meta.read_text()) if meta.is_file() else {}
    if existing and existing.get("run_id") != run_id:
        raise SystemExit("REFUSE: run directory belongs to a different protocol ID")
    protected = (not args.run_dir or run_dir == official_dir.resolve() or
                 run_dir.is_relative_to((ROOT / "results/p2").resolve()) or
                 (existing and existing.get("test_mode") is not True))
    if protected and test_only_flags:
        raise SystemExit("REFUSE: test-only options are not allowed on the official run directory: "
                         + ", ".join(test_only_flags))
    if args.post_only:
        if not (run_dir / "config_snapshot.yaml").exists():
            raise SystemExit(f"REFUSE: --post-only requires an existing run dir/config snapshot: {run_dir}")
        cfg_post, _protocol_post = nsc.load_run_config(run_dir)
        t_post = time.perf_counter()
        steps = nsc.run_post_steps(run_dir, cfg_post)
        all_ok = bool(len(steps) == 5 and all(s["returncode"] == 0 for s in steps))
        mp = run_dir / "run_manifest.json"
        if mp.exists():
            mn = json.loads(mp.read_text(encoding="utf-8"))
            mn["post_steps"] = steps
            mn["post_steps_all_passed"] = all_ok
            mn["postprocessing_entry"] = ("m4b_no_service_train.py --post-only -> "
                                          "shared m4b_no_service_common.run_post_steps")
            mn["last_invocation"] = dict(mn.get("last_invocation", {}))
            mn["last_invocation"]["post_only_finished_at"] = nsc.now_iso()
            mn["last_invocation"]["post_only_elapsed_s"] = round(time.perf_counter() - t_post, 3)
            all_ok = nsc.record_post_result(run_dir, mn, steps)
        else:
            raise SystemExit("REFUSE: missing run manifest")
        print(f"[no_service] post-only all_ok={all_ok} steps={[(s['name'], s['returncode']) for s in steps]} "
              f"elapsed={round(time.perf_counter()-t_post,2)}s", flush=True)
        return 0 if all_ok else 1
    if test_mode and args.test_budget < 1:
        raise SystemExit("REFUSE: --test-budget must be >= 1")
    seeds = [int(s) for s in (args.seeds if args.seeds is not None else cfg["recipe"]["seeds"])]
    folds = list(args.folds if args.folds is not None else cfg["recipe"]["folds"])
    for s in seeds:
        if s not in [int(x) for x in cfg["recipe"]["seeds"]]:
            raise SystemExit(f"REFUSE: seed {s} not allowed by frozen 121 protocol")
    for f in folds:
        if f not in cfg["recipe"]["folds"]:
            raise SystemExit(f"REFUSE: fold {f} not allowed by frozen 121 protocol")
    if args.phase == "pilot" and not (set(seeds) == {PILOT_SEED} and set(folds) == set(FOLDS)):
        raise SystemExit("REFUSE: pilot phase must be exactly seed 42 both folds")
    if args.phase == "rest" and PILOT_SEED in seeds:
        raise SystemExit("REFUSE: rest phase must not include seed 42")
    protocol_sha = nsc.sha(cfg_path)
    if (run_dir / "config_snapshot.yaml").exists():
        snap_sha = nsc.sha(run_dir / "config_snapshot.yaml")
        if snap_sha != protocol_sha:
            raise SystemExit(f"REFUSE: existing config snapshot hash {snap_sha} != current protocol {protocol_sha}; do not overwrite frozen protocol")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        nsc.ensure_config_snapshot(run_dir, cfg_path, protocol_sha)
    t0 = time.perf_counter()
    snapshot_info: Dict[str, Any] = {}
    if not args.no_snapshots:
        try:
            snapshot_info = nsc.ensure_snapshots(run_dir, "train", nsc.TRAIN_SNAPSHOT_FILES, protocol_sha, run_id,
                                                 create=True)
        except nsc.SnapshotMismatch as exc:
            print(f"[no_service] REFUSE: {exc}", flush=True)
            return 3
    # Only NEW-arm artifacts count; preflight-reused G1_no_graph OOF files and G1 replay
    # predictions live under arch/predictions and arch/replay before training by design.
    def _new_artifacts(sub: str) -> bool:
        d = arch_dir / sub
        if not d.exists():
            return False
        for p in d.rglob("*"):
            if not p.is_file():
                continue
            if sub == "predictions" and p.name.startswith("G1_no_graph_"):
                continue
            return True
        return False

    existing_train_artifacts = any(_new_artifacts(sub)
                                   for sub in ("checkpoints", "logs", "predictions", "results", "order_traces"))
    if existing_train_artifacts and not args.resume and not test_mode:
        raise SystemExit(f"REFUSE: training artifacts already exist under {run_dir}; use --resume or a fresh run dir")
    pre = None
    if run_dir == official_dir and not args.skip_preflight_check:
        pre_path = run_dir / "preflight.json"
        if not pre_path.exists():
            raise SystemExit("REFUSE: missing preflight.json; run m4b_no_service_preflight.py first")
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        if not pre.get("all_passed"):
            raise SystemExit("REFUSE: preflight did not pass; not starting 121 training")
        if pre.get("protocol_sha256") != protocol_sha:
            raise SystemExit("REFUSE: preflight protocol hash does not match current protocol")
        if pre.get("run_id") != run_id:
            raise SystemExit("REFUSE: preflight run_id does not match")
        if not pre.get("input_digest_detail"):
            raise SystemExit("REFUSE: preflight lacks frozen input digests/detail")
        base_path = run_dir / "m4b_no_service_g1_replay.json"
        if not base_path.exists():
            raise SystemExit("REFUSE: baseline G1 replay record missing; baseline replay must pass before training")
        base = json.loads(base_path.read_text(encoding="utf-8"))
        if not base.get("all_passed") or base.get("n_checkpoints") != 6 or base.get("total_rows") != 2112576 \
                or base.get("total_flips") != 0 or base.get("max_abs_prob_diff", 1.0) > 1e-5:
            raise SystemExit("REFUSE: baseline G1 replay not passed; stopping training, no auto retrain")
        for t in base.get("tasks", []):
            ck = ROOT / t["checkpoint"]
            if not ck.exists() or nsc.sha(ck) != t.get("checkpoint_sha256"):
                raise SystemExit(f"REFUSE: baseline G1 checkpoint hash changed: {t['checkpoint']}; stopping training, no auto retrain")
        reuse_path = run_dir / "m4b_no_service_g1_no_graph_reuse.json"
        if not reuse_path.exists():
            raise SystemExit("REFUSE: G1_no_graph reuse record missing")
        reuse = json.loads(reuse_path.read_text(encoding="utf-8"))
        if not reuse.get("all_passed") or reuse.get("total_rows") != 2112576:
            raise SystemExit("REFUSE: G1_no_graph reuse check not passed")
    nsc.write_json(run_dir / "env.json", nsc.env_snapshot())
    data, man = nsc.load_manifest_and_data(cfg)
    data["candidates"] = {ARCH: ns.candidate()}
    expected = cfg["expected"]
    # counts on fresh no-service views and G1 reference views
    g1_views = nsc.g1_views_for_folds(data)
    ns_views = nsc.no_service_views_for_folds(data)
    equiv = {f: ns.views_equivalence(g1_views[f], ns_views[f]) for f in FOLDS}
    if not all(v["all_ok"] for v in equiv.values()):
        raise SystemExit(f"REFUSE: no-service view equivalence failed: {json.dumps(equiv, ensure_ascii=False)[:600]}")
    start_bound = {"architecture": ARCH,
                   "input_digests": {f: ns.input_digest(ns_views[f][0], ns_views[f][1]) for f in FOLDS},
                   "detail": {f: adapter.detail_for(ns_views[f][0], ns_views[f][1]) for f in FOLDS}}
    for fold in FOLDS:
        vf, vv = ns_views[fold]
        if len(vf) != expected["train_graphs"][fold] or len(vv) != expected["val_graphs"][fold]:
            raise SystemExit(f"REFUSE: graph counts {fold} fit/val {len(vf)}/{len(vv)} != protocol")
        n_sup = int(sum(int(v["supervised"].sum()) for v in vv))
        if n_sup != expected["supervised_rows"][fold]:
            raise SystemExit(f"REFUSE: supervised rows {fold} {n_sup} != {expected['supervised_rows'][fold]}")
    if int(len(man)) != int(expected["unique_supervised_keys"]) or int(man.duplicated(["session", "record"]).sum()) != 0:
        raise SystemExit("REFUSE: manifest unique key count mismatch")
    # frozen bound from preflight for official runs; test mode binds its own fresh digests
    bound: Optional[Dict[str, Any]] = None
    if run_dir == official_dir and not args.skip_preflight_check:
        bound = {"architecture": ARCH, "detail": pre["input_digest_detail"],
                 "input_digests": pre.get("input_digests", {}), "source": "preflight.json"}
        for fold in FOLDS:
            if bound["input_digests"].get(fold) != start_bound["input_digests"][fold]:
                raise SystemExit(f"REFUSE: current actual input digest for {fold} differs from frozen preflight; "
                                 "do not train on changed input")
    task_matrix = {
        "run_id": run_id, "protocol_sha256": protocol_sha, "created_at": nsc.now_iso(),
        "new_runs_total": 6, "pilot_runs": 2, "remaining_runs": 4,
        "tasks": [{"architecture": ARCH, "fold": f, "seed": int(s), "pilot": int(s) == PILOT_SEED,
                   "task_key": ns.task_key(f, int(s), protocol_sha, run_id),
                   "expected_params_registered": ns.REGISTERED_PARAMS,
                   "expected_params_grad_active": ns.GRAD_ACTIVE_PARAMS,
                   "expected_params_non_grad_unused_output": ns.NON_GRAD_UNUSED_OUTPUT_PARAMS}
                  for s in SEEDS for f in FOLDS],
        "baseline_replay": [{"architecture": "G1", "role": "frozen M4-B checkpoints reused, replay only",
                             "fold": f, "seed": int(s),
                             "checkpoint": f"results/p2/m4b_20261230_1930/arch/checkpoints/G1/{f}_seed_{s}.pt"}
                            for s in SEEDS for f in FOLDS],
        "reused_arm": [{"architecture": "G1_no_graph", "role": "120B OOF predictions reused unchanged, no retraining",
                        "source": f"results/p2/m4b_nograph_120b_20261231_1045/arch/predictions/G1_no_graph_seed_{s}_oof.parquet",
                        "seed": int(s)} for s in SEEDS],
        "background": [{"architecture": "G0", "role": "M3 C4 frozen predictions, background only, not reranked"}],
        "excluded": ["G2", "G3 training", "homograph", "GRU", "VM", "online", "long", "deploy", "M5"],
    }
    nsc.write_json(run_dir / "task_matrix.json", task_matrix)
    train_cfg = {"max_epochs": 61, "patience": 6, "torch_threads": 4, "max_rounds": 500,
                 "early_stopping_rounds": 20, "nthread": 8}
    if test_mode:
        train_cfg["max_epochs"] = int(args.test_budget)
        train_cfg["patience"] = 1 if args.test_budget <= 2 else min(int(args.test_budget), 6)
    train_code_manifest = run_dir / "snapshot_manifest_train.json"
    train_code_sha = nsc.sha(train_code_manifest) if train_code_manifest.exists() else None
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists() and (args.resume or test_mode):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_sha256") != protocol_sha:
            raise SystemExit("REFUSE: run manifest protocol hash mismatch")
    else:
        manifest = {"run_id": run_id, "protocol": str(cfg_path.relative_to(ROOT)), "protocol_sha256": protocol_sha,
                    "created_at": nsc.now_iso(), "test_mode": bool(test_mode),
                    "test_budget": train_cfg["max_epochs"] if test_mode else None,
                    "config_snapshot_sha256": protocol_sha, "tasks": [], "failures": [], "replays": []}
    manifest["code_snapshot"] = snapshot_info
    manifest["train_snapshot_manifest_sha256"] = train_code_sha
    manifest["input_digests"] = start_bound["input_digests"]
    manifest["input_digest_detail"] = start_bound["detail"]
    manifest["budget"] = dict(train_cfg)
    manifest["status"] = "running"
    manifest["last_invocation"] = {"started_at": nsc.now_iso(), "seeds_requested": seeds, "folds_requested": folds,
                                   "phase": args.phase, "resume": bool(args.resume), "test_mode": bool(test_mode),
                                   "command": [sys.executable] + sys.argv}
    nsc.write_json(manifest_path, manifest)
    install_runtime_patches()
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
    pilot_done_checked = False
    non_pilot_requested = any(int(t["seed"]) != PILOT_SEED for t in tasks)

    def current_actual_bound() -> Dict[str, Any]:
        return adapter.current_bound(ns, data, FOLDS)

    def block_gate(reason_scope: str) -> int:
        nonlocal failures
        failures.append({"scope": reason_scope, "error": "first-batch gate failed; no non-first task started",
                         "gate": gate_result})
        manifest["failures"] = failures
        manifest["status"] = "blocked_first_batch_gate"
        manifest["first_batch_gate"] = gate_result
        manifest["last_invocation"]["finished_at"] = nsc.now_iso()
        nsc.write_json(manifest_path, manifest)
        print(f"[no_service] BLOCKED first-batch gate: {gate_result.get('reasons')}", flush=True)
        return 1

    if non_pilot_requested and not any(int(t["seed"]) == PILOT_SEED for t in tasks):
        cur = current_actual_bound()
        gate_result = first_batch_gate(run_dir, protocol_sha, cfg, test_mode,
                                       run_dir / "arch/audits/first_batch_gate.json", bound=cur)
        manifest["first_batch_gate"] = gate_result
        if not gate_result["passed"]:
            return block_gate("first_batch_gate")
        pilot_verified = True
        print(f"[no_service] first-batch gate passed (before non-first tasks); reverified={gate_result['reverified'].get('ran')}", flush=True)

    for i, task in enumerate(tasks, 1):
        fold, seed = task["fold"], task["seed"]
        tkey = ns.task_key(fold, seed, protocol_sha, run_id)
        # Gate before EVERY non-first task with CURRENT actual input digests.
        if seed != PILOT_SEED:
            cur = current_actual_bound()
            if not pilot_verified:
                gate_result = first_batch_gate(run_dir, protocol_sha, cfg, test_mode,
                                               run_dir / "arch/audits/first_batch_gate.json", bound=cur)
                manifest["first_batch_gate"] = gate_result
                if not gate_result["passed"]:
                    return block_gate("first_batch_gate")
                pilot_verified = True
            guard_log = run_dir / "arch/audits/fast_guard" / f"{fold}_seed_{seed}.json"
            fg = fast_guard_non_first(run_dir, protocol_sha, cfg, cur, guard_log)
            manifest["fast_guard_before_non_first_task"] = fg
            if not fg["passed"]:
                gate_result = {"checked_at": fg["checked_at"], "passed": False, "reasons": fg["reasons"],
                               "fast_guard": fg, "protocol_sha256": protocol_sha}
                manifest["first_batch_gate"] = gate_result
                return block_gate("fast_guard_before_non_first_task")
            nsc.write_json(manifest_path, manifest)
            print(f"[no_service] fast guard passed before {fold} seed={seed} binding={fg.get('binding_sha256')}", flush=True)
        # task bound: pilot report detail (after pilot) else preflight/frozen start
        bound_task = load_bound(run_dir, ns)
        if bound_task is None or run_dir != official_dir:
            bound_task = start_bound
        if bound_task.get("architecture") not in (None, ARCH):
            raise SystemExit(f"REFUSE: bound architecture {bound_task.get('architecture')} != {ARCH}")
        st = completed_task_status(run_dir, fold, seed, data, cfg, man, protocol_sha, run_id, bound_task)
        if st["state"] == "complete":
            if not args.resume and not test_mode:
                raise SystemExit(f"REFUSE: task artifacts exist without --resume: {fold} seed={seed}")
            print(f"[no_service {i}/{len(tasks)}] SKIP verified complete {fold} seed={seed} "
                  f"best_epoch={st.get('best_epoch')} replay_diff={st.get('max_abs_prob_diff')} flips={st.get('class_flips')}", flush=True)
            completed.add((fold, seed))
            if not any(t.get("fold") == fold and int(t.get("seed", -1)) == seed and t.get("status") == "ok"
                       for t in manifest.get("tasks", [])):
                rj = json.loads(task_paths(arch_dir, fold, seed)["result"].read_text(encoding="utf-8"))
                manifest["tasks"].append({"architecture": ARCH, "fold": fold, "seed": seed, "status": "ok",
                                          "task_key": tkey, "pilot": seed == PILOT_SEED,
                                          "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
                                          "result_sha256": nsc.sha(task_paths(arch_dir, fold, seed)["result"]),
                                          "checkpoint_sha256": nsc.sha(task_paths(arch_dir, fold, seed)["checkpoint"]),
                                          "skipped_after_reverify": True})
                nsc.write_json(manifest_path, manifest)
            continue
        if st["state"] in ("partial", "invalid"):
            if not args.resume:
                msg = f"refuse partial/invalid artifacts without --resume: {fold} seed={seed}: {st}"
                failures.append({"fold": fold, "seed": seed, "task_key": tkey, "error": msg})
                manifest["failures"] = failures; manifest["status"] = "failed"; nsc.write_json(manifest_path, manifest)
                print(f"[no_service] FAILED: {msg}", flush=True)
                return 1
            archived = archive_failure(arch_dir, fold, seed, f"interrupted/invalid before resume: {st}")
            failures.append({"fold": fold, "seed": seed, "task_key": tkey,
                             "error": f"interrupted/invalid task archived and restarted from same seed: {st}",
                             "archived_to": archived, "kept_failure_logs": True})
            manifest["failures"] = failures
            print(f"[no_service] archived invalid/partial {fold} seed={seed} -> {archived}; restarting from same seed", flush=True)
            nsc.write_json(manifest_path, manifest)
        _AUDIT.update({"active": True, "first_step": None, "model": None, "counter": None, "init": None})
        adapter.reset_task_audit()
        adapter.reset_stats()
        t_task = time.perf_counter()
        paths = task_paths(arch_dir, fold, seed)
        try:
            _, input_audit = adapter.verified_task({"candidate": ARCH, "fold": fold, "seed": int(seed)},
                                                   ns, data, train_cfg, arch_dir, bound_task,
                                                   audit_path=paths["input_audit"])
        except adapter.InputMismatch as exc:
            _AUDIT["active"] = False
            failures.append({"fold": fold, "seed": seed, "task_key": tkey,
                             "error": f"input check rejected before any optimizer step: {exc}",
                             "first_diff": exc.first_diff, "optimizer_steps": adapter.STATS["adam_steps"],
                             "minimal_rerun_set": [f"{fold}|{seed}"], "dependencies": nsc.dependency_hashes(cfg)})
            manifest["failures"] = failures; manifest["status"] = "failed_input_mismatch"
            manifest["last_invocation"]["last_error"] = failures[-1]
            nsc.write_json(manifest_path, manifest)
            print(f"[no_service] FAILED input check {fold} seed={seed}: {exc}", flush=True)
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
            nsc.write_json(manifest_path, manifest)
            print(f"[no_service] FAILED {fold} seed={seed}: {type(exc).__name__}: {exc}", flush=True)
            return 1
        counter = _AUDIT.get("counter")
        hook_counts = ns.graph_call_counts(counter) if counter is not None else None
        first_step = _AUDIT.get("first_step")
        init_info = _AUDIT.get("init")
        _AUDIT["active"] = False
        rj = json.loads(paths["result"].read_text(encoding="utf-8"))
        views_info = input_audit["view_counts"]
        n_val_total = int(views_info["n_val_flow_nodes"]); n_val_sup = int(views_info["n_val_supervised"])
        n_val_items = int(views_info["n_val_items"]); n_fit_items = int(views_info["n_fit_items"])
        epochs_run = int(rj["epochs_run"])
        expected_counts = {
            "model_forward": {"train": epochs_run * n_fit_items, "val": (epochs_run + 1) * n_val_items},
            "flow_encoder": {"train": epochs_run * n_fit_items, "val": (epochs_run + 1) * n_val_items},
            "norm": {"train": epochs_run * n_fit_items, "val": (epochs_run + 1) * n_val_items},
            "classifier": {"train": epochs_run * n_fit_items, "val": (epochs_run + 1) * n_val_items},
            "graph_encoder_conv": {"train": 2 * epochs_run * n_fit_items, "val": 2 * (epochs_run + 1) * n_val_items},
            "graph_proj": {"train": epochs_run * n_fit_items, "val": (epochs_run + 1) * n_val_items},
            "GATConv": {"train": 4 * epochs_run * n_fit_items, "val": 4 * (epochs_run + 1) * n_val_items},
        }
        counts_match = False
        if hook_counts is not None:
            counts_match = bool(all(hook_counts.get(k, {}).get(ph) == v for k, d in expected_counts.items()
                                    for ph, v in d.items()))
        gat_modules = hook_counts.get("gat_by_module", {}) if hook_counts else {}
        no_service_modules = bool(hook_counts is not None and len(gat_modules) == 4
                                  and all("service" not in k for k in gat_modules))
        first_ok = bool(first_step is not None
                        and first_step["flow_grads_all_present_nonzero_finite"]
                        and first_step["host_graph_grads_all_present_nonzero_finite"]
                        and first_step["non_grad_unused_output_grads_all_none_or_zero"]
                        and first_step["all_grads_finite"]
                        and first_step["n_params_with_nonzero_grad"] == ns.GRAD_ACTIVE_PARAMS
                        and first_step["n_params_with_grad_tensor"] == ns.GRAD_ACTIVE_PARAMS
                        and first_step["registered_params"] == ns.REGISTERED_PARAMS
                        and first_step["grad_active_params_all_changed"]
                        and first_step["non_grad_params_bitwise_unchanged"]
                        and first_step["flow_params_any_changed"]
                        and first_step["lr"] == 0.005 and first_step["weight_decay"] == 1e-4)
        params_ok = bool(init_info is not None and init_info["all_shared_initial_tensors_equal"]
                         and init_info["no_service"]["n_params"] == ns.REGISTERED_PARAMS
                         and init_info["reference"]["n_params"] == ns.G1_REGISTERED_PARAMS)
        rj.update({"task_key": tkey, "protocol_sha256": protocol_sha, "run_id": run_id, "architecture": ARCH,
                   "architecture_class": ns.ARCH_CLASS, "graph_branch": True,
                   "graph_relations": [list(e) for e in ns.HOST_EDGE_TYPES],
                   "task_identity": {"dataset": "public_5class", "class_names": ns.CLASSES, "flow_dim": 99},
                   "input_digest": input_audit["input_digest"],
                   "trainer_input_digest_first_epoch": input_audit["trainer_input_digest_actual_first_epoch"],
                   "trainer_input_digest_matches_verified_views": input_audit["trainer_input_digest_matches_verified_views"],
                   "parameters": {"registered": ns.REGISTERED_PARAMS, "grad_active": ns.GRAD_ACTIVE_PARAMS,
                                  "non_grad_unused_output": ns.NON_GRAD_UNUSED_OUTPUT_PARAMS,
                                  "flow_path": 3429, "host_graph": 44224,
                                  "non_grad_param_prefixes": list(ns.NON_GRAD_PARAM_PREFIXES)},
                   "train_code_snapshot_manifest_sha256": train_code_sha,
                   "validation_counts": {"n_val_graphs": int(views_info["n_val_graphs"]),
                                         "n_val_supervised": n_val_sup, "n_val_flow_nodes": n_val_total,
                                         "n_val_items": n_val_items, "n_fit_items": n_fit_items,
                                         "n_fit_graphs": int(views_info["n_fit_graphs"]),
                                         "n_context_val_flows_excluded": n_val_total - n_val_sup}})
        nsc.write_json(paths["result"], rj)
        # order trace from actual adapter forward records + verified plan
        plan = adapter.expected_forward_plan(adapter.build_verified_views(ns, data, fold, bound_task,
                                                                          task={"fold": fold, "seed": seed})["views_fit"]) if False else None
        trace = {"architecture": ARCH, "fold": fold, "seed": int(seed), "task_key": tkey,
                 "input_digest": input_audit["input_digest"],
                 "trainer_input_digest_first_epoch": input_audit["trainer_input_digest_actual_first_epoch"],
                 "trainer_input_digest_matches_verified_views": input_audit["trainer_input_digest_matches_verified_views"],
                 "actual_forward_count": input_audit["actual_forward_count"],
                 "expected_forward_count": input_audit["expected_forward_count"],
                 "all_epochs_match": input_audit["actual_forward_order_all_epochs_match"],
                 "epochs_run": epochs_run, "n_train": n_fit_items,
                 "formula": "fixed: np.arange(n_train, dtype=int64) over target_order-sorted training views",
                 "planned_train_order": input_audit["planned_train_order"],
                 "actual_records_first3": adapter.get_forward_records()[:3],
                 "actual_records_last3": adapter.get_forward_records()[-3:],
                 "order_evidence_version": 2,
                 "actual_epochs": input_audit.get("actual_epochs", []),
                 "actual_epochs_sha256": input_audit.get("actual_epochs_sha256"),
                 "order_epoch_evidence_passed": input_audit.get("order_epoch_evidence_passed"),
                 "epoch_evidence_schema": "per-epoch actual window_index_sequence (indices into planned_train_order), window_sequence_digest, fingerprint_digest, expected_fingerprint_digest; from read-only forward hook",
                 "note": "actual order/fingerprints recorded by read-only wrapper of m3_models._forward_item during training; planned_train_order is the verified plan and is not copied into actual_epochs"}
        nsc.write_json(paths["order_trace"], trace)
        if not (input_audit["actual_forward_order_all_epochs_match"]
                and input_audit.get("order_epoch_evidence_passed")):
            failures.append({"fold": fold, "seed": seed, "task_key": tkey,
                             "error": "actual fixed training order/inputs do not match verified plan",
                             "first_diff": input_audit.get("forward_order_first_diff"),
                             "minimal_rerun_set": [f"{fold}|{seed}"]})
            manifest["failures"] = failures; manifest["status"] = "failed"; nsc.write_json(manifest_path, manifest)
            print(f"[no_service] FAILED order trace {fold} seed={seed}", flush=True)
            return 1
        actual_val = adapter.LAST_VAL_EXPORT
        pred_info = ns.finalize_predictions(paths["pred"], man, fold, int(seed), actual_export=actual_val,
                                            n_total_flows=n_val_total, n_context_flows=n_val_total - n_val_sup)
        rj["predictions_sha256"] = nsc.sha(paths["pred"])
        rj["prediction_schema"] = pred_info
        audit = {"generated_at": nsc.now_iso(), "architecture": ARCH, "architecture_class": ns.ARCH_CLASS,
                 "graph_branch": True, "graph_relations": [list(e) for e in ns.HOST_EDGE_TYPES],
                 "fold": fold, "seed": int(seed), "task_key": tkey, "protocol_sha256": protocol_sha,
                 "input_digest": input_audit["input_digest"],
                 "input_adapter_verified_before_trainer": True,
                 "trainer_input_digest_first_epoch": input_audit["trainer_input_digest_actual_first_epoch"],
                 "trainer_input_digest_matches_verified_views": input_audit["trainer_input_digest_matches_verified_views"],
                 "actual_forward_order_all_epochs_match": input_audit["actual_forward_order_all_epochs_match"],
                 "order_evidence_version": input_audit.get("order_evidence_version", 2),
                 "order_epoch_evidence_passed": input_audit.get("order_epoch_evidence_passed"),
                 "actual_epochs_sha256": input_audit.get("actual_epochs_sha256"),
                 "init_equivalence": init_info,
                 "identity": ns.verify_model_identity(ns.build_model(seed=int(seed))),
                 "hook_counts_actual": hook_counts, "hook_counts_expected": expected_counts,
                 "hook_counts_match": counts_match, "no_service_gat_modules": no_service_modules,
                 "first_real_training_batch_update": first_step,
                 "first_real_training_batch_ok": first_ok,
                 "parameters_ok": params_ok,
                 "n_fit_items": n_fit_items, "n_val_items": n_val_items,
                 "epochs_run": epochs_run,
                 "optimizer_steps_total": adapter.STATS["adam_steps"],
                 "note": "G1_no_service has 4 host-relation GATConv modules (2 layers x 2 relations); service modules absent. "
                         "Registered 47,653 = grad-active 39,365 + unused-target-output 8,288 (conv2 flow->host, executed but not in loss)."}
        nsc.write_json(paths["audit"], audit)
        rj["audit"] = {"path": str(paths["audit"].relative_to(run_dir)), "sha256": nsc.sha(paths["audit"]),
                       "hook_counts_match": counts_match, "no_service_gat_modules": no_service_modules,
                       "first_real_training_batch_ok": first_ok, "parameters_ok": params_ok}
        ident = ns.write_identity(paths["identity"], fold=fold, seed=int(seed), protocol_sha256=protocol_sha,
                                  input_digest=input_audit["input_digest"], weight_sha256=nsc.sha(paths["checkpoint"]),
                                  run_id=run_id, task_key_value=tkey,
                                  extra={"predictions_sha256": rj["predictions_sha256"], "log_sha256": rj["log_sha256"],
                                         "train_code_snapshot_manifest_sha256": train_code_sha,
                                         "audit_sha256": nsc.sha(paths["audit"]),
                                         "trainer_input_digest_first_epoch": input_audit["trainer_input_digest_actual_first_epoch"],
                                         "result_path": str(paths["result"].relative_to(run_dir))})
        rj["identity"] = {"path": str(paths["identity"].relative_to(run_dir)), "sha256": nsc.sha(paths["identity"])}
        nsc.write_json(paths["result"], rj)
        try:
            vr = nv.verify_task(fold, int(seed), run_dir, data, cfg, man, protocol_sha, run_id, bound_task,
                                require_official=(run_dir == nsc.RUN_DIR))
        except Exception as exc:  # noqa: BLE001
            import traceback
            vr = {"passed": False, "failed": ["verify_exception"], "error": f"{type(exc).__name__}: {exc}",
                  "traceback_tail": traceback.format_exc().splitlines()[-8:]}
        if not vr.get("passed"):
            failures.append({"fold": fold, "seed": seed, "task_key": tkey,
                             "error": "post-task technical verification failed", "failed_checks": vr.get("failed"),
                             "first_diff": vr.get("first_diff"), "minimal_rerun_set": [f"{fold}|{seed}"],
                             "dependencies": nsc.dependency_hashes(cfg)})
            manifest["failures"] = failures; manifest["status"] = "failed_technical_verification"
            nsc.write_json(manifest_path, manifest)
            print(f"[no_service] FAILED post-task verification {fold} seed={seed}: {vr.get('failed')}", flush=True)
            return 1
        rec = {"architecture": ARCH, "fold": fold, "seed": int(seed), "status": "ok", "task_key": tkey,
               "pilot": seed == PILOT_SEED, "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
               "selector": rj.get("selector"), "loss": rj.get("loss"), "training_order": rj.get("training_order"),
               "flow_dim": rj.get("flow_dim"), "n_params_registered": ns.REGISTERED_PARAMS,
               "n_params_grad_active": ns.GRAD_ACTIVE_PARAMS,
               "n_params_non_grad_unused_output": ns.NON_GRAD_UNUSED_OUTPUT_PARAMS,
               "elapsed_wall_s": round(time.perf_counter() - t_task, 3),
               "train_seconds": rj.get("train_seconds"), "total_seconds": rj.get("total_seconds"),
               "peak_rss_mb": rj.get("peak_rss_mb"),
               "inference_seconds_per_1000_flows": rj.get("inference_seconds_per_1000_flows"),
               "input_digest": input_audit["input_digest"],
               "trainer_input_digest_first_epoch": input_audit["trainer_input_digest_actual_first_epoch"],
               "result": str(paths["result"].relative_to(run_dir)), "result_sha256": nsc.sha(paths["result"]),
               "log_sha256": nsc.sha(paths["log"]), "predictions_sha256": nsc.sha(paths["pred"]),
               "checkpoint_sha256": nsc.sha(paths["checkpoint"]), "identity_sha256": nsc.sha(paths["identity"]),
               "audit_sha256": nsc.sha(paths["audit"]),
               "order_trace": str(paths["order_trace"].relative_to(run_dir)), "order_trace_sha256": nsc.sha(paths["order_trace"]),
               "order_all_epochs_match": input_audit["actual_forward_order_all_epochs_match"],
               "replay_max_abs_prob_diff": vr["summary"]["max_abs_prob_diff"],
               "replay_class_flips": vr["summary"]["class_flips"],
               "no_service_gat_modules": no_service_modules, "hook_counts_match": counts_match,
               "first_real_training_batch_ok": first_ok, "parameters_ok": params_ok,
               "input_adapter_verified_before_trainer": True,
               "prediction_schema_passed": pred_info["passed"]}
        manifest["tasks"] = [x for x in manifest.get("tasks", [])
                             if (x.get("fold"), int(x.get("seed", -1))) != (fold, int(seed))]
        manifest["tasks"].append(rec)
        manifest["tasks"].sort(key=lambda x: (int(x["seed"]), x["fold"]))
        manifest["failures"] = failures
        manifest["status"] = "running"
        manifest["last_invocation"]["last_completed"] = rec
        nsc.write_json(manifest_path, manifest)
        print(f"[no_service {i}/{len(tasks)}] {fold} seed={seed} best_epoch={rj.get('best_epoch')} "
              f"sel={rj.get('best_selector_value')} epochs={rj.get('epochs_run')} hooks_ok={counts_match} "
              f"first_step_ok={first_ok} no_service={no_service_modules} "
              f"replay_diff={vr['summary']['max_abs_prob_diff']} flips={vr['summary']['class_flips']} "
              f"elapsed={rec['elapsed_wall_s']}s", flush=True)
        completed.add((fold, seed))
        done = {(t.get("fold"), int(t.get("seed", -1))) for t in manifest["tasks"] if t.get("status") == "ok"}
        pilot_done = all((f, PILOT_SEED) in done for f in FOLDS)
        remaining_requested = any(int(t["seed"]) != PILOT_SEED for t in tasks)
        if not test_mode and pilot_done and (remaining_requested or args.phase == "pilot") and not pilot_verified:
            cur = current_actual_bound()
            gate_result = first_batch_gate(run_dir, protocol_sha, cfg, test_mode,
                                           run_dir / "arch/audits/first_batch_gate.json", bound=cur)
            manifest["first_batch_gate"] = gate_result
            nsc.write_json(manifest_path, manifest)
            if not gate_result["passed"]:
                return block_gate("pilot_gate")
            pilot_verified = True
            print(f"[no_service] pilot gate passed (seed 42 both folds verified); continuing", flush=True)
            pilot_done_checked = True
            if args.phase == "pilot":
                manifest["status"] = "pilot_complete"
                manifest["last_invocation"]["finished_at"] = nsc.now_iso()
                manifest["last_invocation"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
                manifest["round_timing"] = {"whole_invocation_elapsed_s": round(time.perf_counter() - t0, 3),
                                            "sum_task_elapsed_wall_s": float(sum(t.get("elapsed_wall_s", 0.0) for t in manifest["tasks"])),
                                            "sum_train_seconds": float(sum((t.get("train_seconds") or 0.0) for t in manifest["tasks"]))}
                nsc.write_json(manifest_path, manifest)
                print(f"[no_service] pilot phase complete; all_passed={gate_result['passed']}", flush=True)
                return 0
    done = {(t.get("fold"), int(t.get("seed", -1))) for t in manifest["tasks"] if t.get("status") == "ok"}
    pilot_done = all((f, PILOT_SEED) in done for f in FOLDS)
    if not test_mode and pilot_done and args.phase == "pilot" and not pilot_verified:
        cur = current_actual_bound()
        gate_result = first_batch_gate(run_dir, protocol_sha, cfg, test_mode,
                                       run_dir / "arch/audits/first_batch_gate.json", bound=cur)
        manifest["first_batch_gate"] = gate_result
        nsc.write_json(manifest_path, manifest)
        if not gate_result["passed"]:
            return block_gate("pilot_gate")
        pilot_verified = True
        manifest["status"] = "pilot_complete"
        manifest["last_invocation"]["finished_at"] = nsc.now_iso()
        nsc.write_json(manifest_path, manifest)
        print(f"[no_service] pilot phase complete; all_passed={gate_result['passed']}", flush=True)
        return 0
    all_six = expected_all.issubset(done)
    if not test_mode and all_six and not args.skip_post:
        post = run_post_steps(run_dir, cfg_path)
        manifest["post_steps"] = post
        manifest["post_steps_all_passed"] = bool(len(post) == 5 and all(s["returncode"] == 0 for s in post))
        frozen = {}
        for name, cdir, cfile in [
            ("m3_run", ROOT / cfg["frozen_inputs"]["m3"]["run_dir"], "checksums.txt"),
            ("m3_prepared", ROOT / cfg["frozen_inputs"]["m3"]["prepared_dir"], "prepared_checksums.txt"),
            ("m4a_run", ROOT / cfg["frozen_inputs"]["m4a"]["run_dir"], "checksums.txt"),
            ("m4b_run", ROOT / cfg["frozen_inputs"]["m4b"]["run_dir"], "checksums.txt"),
            ("m4b_nograph_120b", ROOT / cfg["frozen_inputs"]["m4b_nograph_120b"]["run_dir"], "checksums.txt"),
            ("audit_118", ROOT / "results/audit_118", "checksums.txt"),
        ]:
            r = subprocess.run(["shasum", "-a", "256", "-c", cfile], cwd=str(cdir), capture_output=True, text=True)
            frozen[name] = {"returncode": r.returncode,
                            "ok_lines": sum(1 for l in r.stdout.splitlines() if l.endswith(": OK")),
                            "fail_lines": sum(1 for l in r.stdout.splitlines() if l.strip() and not l.endswith(": OK"))}
        manifest["frozen_recheck_after"] = frozen
        manifest["frozen_unchanged_after_training"] = bool(all(v["returncode"] == 0 for v in frozen.values()))
    manifest["completed_tasks"] = len(done)
    manifest["all_six_complete"] = bool(all_six)
    manifest["last_invocation"]["finished_at"] = nsc.now_iso()
    manifest["last_invocation"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
    manifest["round_timing"] = {
        "whole_invocation_elapsed_s": round(time.perf_counter() - t0, 3),
        "sum_task_elapsed_wall_s": float(sum(t.get("elapsed_wall_s", 0.0) for t in manifest["tasks"])),
        "sum_train_seconds": float(sum((t.get("train_seconds") or 0.0) for t in manifest["tasks"])),
        "note": "train vs whole-round recorded separately; whole invocation includes verification/replay/report/post steps",
    }
    if test_mode:
        manifest["status"] = "test_complete" if manifest.get("failures") == [] else "test_failed"
        nsc.write_json(manifest_path, manifest)
        print(f"[no_service] test done tasks={len(done)} status={manifest['status']} elapsed={round(time.perf_counter()-t0,2)}s", flush=True)
        return 0
    if not all_six:
        manifest["status"] = "partial"
    elif manifest.get("frozen_unchanged_after_training") is False:
        manifest["status"] = "failed_frozen_changed"
    elif manifest.get("post_steps_all_passed") is False:
        manifest["status"] = "failed_post_steps"
    else:
        manifest["status"] = "complete"
    nsc.write_json(run_dir / "failures.json", {"generated_at": nsc.now_iso(), "run_id": run_id,
                                               "failures": failures,
                                               "archived_failure_dirs": sorted(str(p.relative_to(run_dir))
                                                                               for p in (arch_dir / "failures").glob("*"))
                                               if (arch_dir / "failures").exists() else [],
                                               "recovery": "task-level only; completed tasks skipped only after per-item re-verification; invalid/partial archived with logs kept; no round-level resume",
                                               "gate": manifest.get("first_batch_gate")})
    checksums_cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m4a_checksums.py"), "--run-dir", str(run_dir), "--write-info"]
    manifest["checksums"] = {"command": checksums_cmd, "written_last": True,
                             "note": "run after final run_manifest/technical_verification writes"}
    manifest["last_invocation"]["finished_at"] = nsc.now_iso()
    nsc.write_json(manifest_path, manifest)
    checksums = None
    if all_six or test_mode:
        r = subprocess.run(checksums_cmd, cwd=str(ROOT), capture_output=True, text=True)
        checksums = {"returncode": r.returncode, "stdout_tail": r.stdout.strip().splitlines()[-3:]}
        if r.returncode != 0:
            manifest["status"] = "failed_checksums"; manifest["checksums"]["returncode"] = r.returncode
            nsc.write_json(manifest_path, manifest)
            r2 = subprocess.run(checksums_cmd, cwd=str(ROOT), capture_output=True, text=True)
            checksums = {"returncode": r2.returncode, "stdout_tail": r2.stdout.strip().splitlines()[-3:]}
        print(f"[no_service] checksums rc={checksums['returncode']} {checksums['stdout_tail']}", flush=True)
    print(f"[no_service] done completed_total={len(done)} all_six={all_six} status={manifest['status']} "
          f"elapsed={round(time.perf_counter()-t0,2)}s", flush=True)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
