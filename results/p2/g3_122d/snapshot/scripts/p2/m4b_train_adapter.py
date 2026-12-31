#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reusable training adapter for task 121 / 120C input verification.

Before EVERY task (pilot, later-only, specified seeds, resume) this adapter:

1. rebuilds the actual training and validation view pair from the CURRENT
   in-memory data (``data['folds'][fold]``) through the architecture's own
   ``make_views`` (which calls the frozen M3 ``build_view_pair``);
2. computes their per-graph component digests and compares them with the frozen
   preflight / pilot-bound digests for that architecture, fold and split;
3. on any mismatch raises ``InputMismatch`` with the first differing key and
   expected/actual digests BEFORE the trainer (and therefore before any
   optimizer step);
4. passes the SAME verified view pair directly to the trainer (no rebuild);
5. records the trainer-entrance digest and the actual forward order; an
   ``AuditedAdam`` hook validates the first training item BEFORE the first
   ``optimizer.step`` and the post-task check compares the full actual forward
   sequence with the plan derived from the verified views.

Fault injection in tests only ever touches temporary copies.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class InputMismatch(RuntimeError):
    """The actual training/validation views differ from the frozen bound input."""

    def __init__(self, message: str, first_diff: Optional[Dict[str, Any]] = None,
                 task: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.first_diff = first_diff
        self.task = dict(task) if task else None


# ---------------------------------------------------------------------------
# Process-level audit counters (used by tests to prove 0 optimizer steps)
# ---------------------------------------------------------------------------
STATS: Dict[str, Any] = {"trainer_calls": 0, "adam_steps": 0}
_FORWARD_RECORDS: List[Dict[str, Any]] = []
_EXPECTED_PLAN: Optional[Dict[str, Any]] = None
_ORIG_FORWARD = None
_HOOK_INSTALLED = False
LAST_VAL_EXPORT = None
LAST_VIEW_COUNTS: Dict[str, Any] = {}


def reset_stats() -> None:
    STATS["trainer_calls"] = 0
    STATS["adam_steps"] = 0


def reset_task_audit() -> None:
    global _EXPECTED_PLAN
    _FORWARD_RECORDS.clear()
    _EXPECTED_PLAN = None


def get_forward_records() -> List[Dict[str, Any]]:
    return list(_FORWARD_RECORDS)


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------
def _arr(x: Any) -> np.ndarray:
    try:
        return x.detach().cpu().numpy()
    except AttributeError:
        return np.asarray(x)


def _sha_arr(h: Any, a: Any) -> None:
    a = np.ascontiguousarray(np.asarray(a))
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def view_components(v: Mapping[str, Any]) -> Dict[str, str]:
    """Per-component fingerprints of one actual model input view (stable keys)."""
    out: Dict[str, str] = {}
    for key in ("flow_x", "y", "supervised", "activity", "batch"):
        h = hashlib.sha256(); _sha_arr(h, _arr(v[key])); out[key] = h.hexdigest()
    out["window_key"] = _sha_bytes(str(v.get("window_key")).encode())
    out["target_order"] = _sha_bytes(str(int(v.get("target_order", 0))).encode())
    out["flow_keys"] = _sha_bytes(json.dumps([list(map(str, k)) if isinstance(k, (tuple, list)) else str(k)
                                              for k in v.get("flow_keys", [])], ensure_ascii=False).encode())
    for k in sorted(v.get("x_dict", {})):
        h = hashlib.sha256(); _sha_arr(h, _arr(v["x_dict"][k])); out[f"x_dict.{k}"] = h.hexdigest()
    edges = v.get("edge_index_dict", {})
    for k in sorted(edges, key=str):
        h = hashlib.sha256(); h.update(str(k).encode()); _sha_arr(h, _arr(edges[k])); out[f"edge.{k}"] = h.hexdigest()
    return out


def view_digest(v: Mapping[str, Any]) -> str:
    return ma.digest_view(v)


def detail_for(vf: Sequence[Mapping[str, Any]], vv: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    fit = ma.views_digest(vf); val = ma.views_digest(vv)
    return {
        "fit_digest": fit, "val_digest": val,
        "combined": hashlib.sha256((fit + "|" + val).encode()).hexdigest(),
        "n_fit": len(vf), "n_val": len(vv),
        "components_fit": [view_components(v) for v in vf],
        "components_val": [view_components(v) for v in vv],
        "target_orders_fit": [int(v.get("target_order", 0)) for v in vf],
        "target_orders_val": [int(v.get("target_order", 0)) for v in vv],
        "windows_fit": [str(v.get("window_key")) for v in vf],
        "windows_val": [str(v.get("window_key")) for v in vv],
        "order_rule": "views sorted by target_order ascending; order is part of the digest",
    }


def current_bound(arch_module: Any, data: Mapping[str, Any], folds: Sequence[str]) -> Dict[str, Any]:
    """Build the actual view pair for each fold from CURRENT data and return the
    bound record (combined digests + per-graph components).  Also used to bind
    frozen preflight digests."""
    detail: Dict[str, Any] = {}
    digests: Dict[str, str] = {}
    for fold in folds:
        vf, vv = arch_module.make_views(data, fold)
        d = detail_for(vf, vv)
        detail[fold] = d
        digests[fold] = d["combined"]
    return {"architecture": getattr(arch_module, "ARCH", None), "input_digests": digests,
            "detail": detail, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def _first_component_diff(fold: str, split: str, exp_comp: Sequence[Mapping[str, str]],
                          cur_comp: Sequence[Mapping[str, str]]) -> Optional[Dict[str, Any]]:
    n = min(len(exp_comp), len(cur_comp))
    for i in range(n):
        for key in sorted(set(exp_comp[i]) | set(cur_comp[i])):
            if exp_comp[i].get(key) != cur_comp[i].get(key):
                return {"key": f"{fold}/{split}[{i}].{key}", "graph_index": i, "component": key,
                        "split": split,
                        "window_key": None,
                        "expected": exp_comp[i].get(key), "actual": cur_comp[i].get(key)}
    if len(exp_comp) != len(cur_comp):
        return {"key": f"{fold}/{split}.n_graphs", "split": split,
                "expected": len(exp_comp), "actual": len(cur_comp)}
    return None


def compare_to_bound(arch_module: Any, fold: str, vf: Sequence[Mapping[str, Any]],
                     vv: Sequence[Mapping[str, Any]], expected: Mapping[str, Any]) -> Dict[str, Any]:
    """Compare current actual views with the frozen expected detail/combined digest.

    Returns {"passed": bool, "first_diff": ..., "current": detail}.  Never raises.
    """
    cur = detail_for(vf, vv)
    exp_detail = expected.get("detail") if isinstance(expected, Mapping) else None
    exp_fold = exp_detail.get(fold) if isinstance(exp_detail, Mapping) else None
    first: Optional[Dict[str, Any]] = None
    problems: List[str] = []
    if isinstance(exp_fold, Mapping):
        if exp_fold.get("n_fit") != cur["n_fit"]:
            first = {"key": f"{fold}/fit.n_graphs", "expected": exp_fold.get("n_fit"), "actual": cur["n_fit"]}
        elif exp_fold.get("n_val") != cur["n_val"]:
            first = {"key": f"{fold}/val.n_graphs", "expected": exp_fold.get("n_val"), "actual": cur["n_val"]}
        else:
            first = _first_component_diff(fold, "fit", exp_fold.get("components_fit", []), cur["components_fit"])
            if first is None:
                first = _first_component_diff(fold, "val", exp_fold.get("components_val", []), cur["components_val"])
        if first is None and exp_fold.get("combined") != cur["combined"]:
            first = {"key": f"{fold}/combined", "expected": exp_fold.get("combined"), "actual": cur["combined"]}
        if first is not None:
            # attach window key for readability when it is a graph-level component
            if "split" in first and first.get("graph_index") is not None:
                wins = cur["windows_fit"] if first["split"] == "fit" else cur["windows_val"]
                if first["graph_index"] < len(wins):
                    first["window_key"] = wins[first["graph_index"]]
            problems.append(f"input digest mismatch at {first['key']}: expected={first.get('expected')} actual={first.get('actual')}")
    else:
        exp_comb = None
        if isinstance(expected, Mapping):
            if isinstance(expected.get("input_digests"), Mapping):
                exp_comb = expected["input_digests"].get(fold)
            elif fold in expected:
                exp_comb = expected.get(fold)
        if exp_comb != cur["combined"]:
            first = {"key": f"{fold}/combined", "expected": exp_comb, "actual": cur["combined"]}
            problems.append(f"input digest mismatch at {first['key']}: expected={exp_comb} actual={cur['combined']}")
    # order sanity: strictly increasing target_order
    for split in ("fit", "val"):
        orders = cur[f"target_orders_{split}"]
        if any(orders[i] >= orders[i + 1] for i in range(len(orders) - 1)):
            first = first or {"key": f"{fold}/{split}.target_order_order", "expected": "strictly increasing",
                              "actual": orders}
            problems.append(f"{fold}/{split} target_order not strictly increasing in actual views")
    return {"passed": len(problems) == 0, "first_diff": first, "reasons": problems, "current": cur}


# ---------------------------------------------------------------------------
# Verified views
# ---------------------------------------------------------------------------
def build_verified_views(arch_module: Any, data: Mapping[str, Any], fold: str,
                         expected: Mapping[str, Any], *, task: Optional[Mapping[str, Any]] = None,
                         log_path: Optional[Path] = None) -> Dict[str, Any]:
    """Build actual views from current data, verify against bound digests, and
    return the SAME view pair for direct use by the trainer."""
    vf, vv = arch_module.make_views(data, fold)
    cmp = compare_to_bound(arch_module, fold, vf, vv, expected)
    rec = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "architecture": getattr(arch_module, "ARCH", None),
           "fold": fold, "task": dict(task) if task else None, "passed": cmp["passed"],
           "first_diff": cmp["first_diff"], "reasons": cmp["reasons"],
           "expected_combined_digest": (expected.get("detail", {}).get(fold, {}) or {}).get("combined")
           if isinstance(expected.get("detail"), Mapping) else None,
           "actual_combined_digest": cmp["current"]["combined"],
           "n_fit": cmp["current"]["n_fit"], "n_val": cmp["current"]["n_val"]}
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not cmp["passed"]:
        raise InputMismatch(f"REFUSED before trainer (0 optimizer steps): {cmp['reasons'][0]}",
                            first_diff=cmp["first_diff"], task=task)
    return {"views_fit": vf, "views_val": vv, "detail": cmp["current"],
            "combined_digest": cmp["current"]["combined"],
            "fit_digest": cmp["current"]["fit_digest"], "val_digest": cmp["current"]["val_digest"],
            "built_from": "current_in_memory_data", "passed": True}


# ---------------------------------------------------------------------------
# Trainer input / forward-order audit
# ---------------------------------------------------------------------------
def item_fingerprint(item: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(item.get("x_dict", {})):
        h.update(str(k).encode()); _sha_arr(h, _arr(item["x_dict"][k]))
    edges = item.get("edge_index_dict", {})
    for k in sorted(edges, key=str):
        h.update(str(k).encode()); _sha_arr(h, _arr(edges[k]))
    for key in ("y", "sup_idx"):
        if key in item:
            h.update(key.encode()); _sha_arr(h, _arr(item[key]))
    if "activity" in item:
        h.update(b"activity"); _sha_arr(h, _arr(item["activity"]))
    if "batch" in item:
        h.update(b"batch"); _sha_arr(h, _arr(item["batch"]))
    h.update(str(item.get("window_key")).encode())
    h.update(str(int(item.get("target_order", 0))).encode())
    h.update(json.dumps([list(map(str, k)) for k in item.get("keys", [])], ensure_ascii=False).encode())
    return h.hexdigest()


def expected_forward_plan(views_fit: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Fingerprints of the exact item order the trainer will forward in epoch 1."""
    items = mmodel._prepare_items(views_fit, "gat")
    fps = [item_fingerprint(it) for it in items]
    seq = hashlib.sha256("\n".join(fps).encode()).hexdigest()
    return {"fingerprints": fps, "n_train": len(fps), "epoch_digest": seq,
            "expected_first_epoch_trainer_input_digest": seq,
            "order": [{"window_key": str(it.get("window_key")), "target_order": int(it.get("target_order", -1))}
                      for it in items],
            "note": "items are references to the SAME verified view tensors passed to train_torch_candidate; "
                    "fixed order = np.arange(n_train) over target_order-sorted views"}


def install_forward_hook() -> None:
    """Wrap m3_models._forward_item once; record every TRAINING forward's actual
    item fingerprint.  Read-only with respect to the forwarded tensors."""
    global _ORIG_FORWARD, _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    _ORIG_FORWARD = mmodel._forward_item

    def hooked(model, item, model_type):
        if bool(getattr(model, "training", False)):
            _FORWARD_RECORDS.append({
                "window_key": item.get("window_key"),
                "target_order": int(item.get("target_order", -1)),
                "fingerprint": item_fingerprint(item),
                "n_sup": int(item.get("n_sup", 0)),
            })
        return _ORIG_FORWARD(model, item, model_type)

    mmodel._forward_item = hooked
    _HOOK_INSTALLED = True


def set_expected_plan(plan: Mapping[str, Any]) -> None:
    global _EXPECTED_PLAN
    _EXPECTED_PLAN = dict(plan)


def assert_first_step_inputs() -> Dict[str, Any]:
    """Called by AuditedAdam immediately BEFORE the first optimizer step.

    Validates that the supervised items forwarded so far are exactly the first
    items of the verified plan; raises InputMismatch otherwise (0 updates).
    """
    if _EXPECTED_PLAN is None:
        return {"checked": False, "reason": "no expected plan registered"}
    fps = _EXPECTED_PLAN["fingerprints"]
    actual = _FORWARD_RECORDS
    if not actual:
        raise InputMismatch("first-step input audit: no training forward recorded before optimizer step",
                            first_diff={"key": "forward_records", "expected": len(fps), "actual": 0})
    for i, rec in enumerate(actual):
        want = fps[i] if i < len(fps) else None
        if rec["fingerprint"] != want:
            raise InputMismatch(
                f"REFUSED before first optimizer step (0 updates): trainer input at forward {i} differs from verified plan",
                first_diff={"key": f"train_forward[{i}].fingerprint", "expected": want,
                            "actual": rec["fingerprint"], "window_key": rec.get("window_key"),
                            "target_order": rec.get("target_order")})
    return {"checked": True, "n_forwarded": len(actual), "first_forward_match": True}


def epochs_evidence_digest(actual_epochs: Sequence[Mapping[str, Any]]) -> str:
    """Canonical digest binding the per-epoch actual-order evidence."""
    return hashlib.sha256(json.dumps(list(actual_epochs), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def check_full_forward_sequence(epochs_run: int) -> Dict[str, Any]:
    """Compare actual training forwards with plan * epochs_run; returns audit.

    122A P2: besides the aggregate flags, record for EVERY epoch the actual
    fingerprint digest and a compact window-index sequence (indices into the
    verified plan order) so a later verifier can recompute the order from disk.
    These are derived from real forward-hook records, never from the plan.
    """
    if _EXPECTED_PLAN is None:
        return {"passed": False, "error": "no expected plan registered"}
    fps = _EXPECTED_PLAN["fingerprints"]; n = len(fps)
    actual = _FORWARD_RECORDS
    expected_len = int(epochs_run) * n
    ok_len = len(actual) == expected_len
    first_diff = None
    match = ok_len
    if ok_len:
        for i, rec in enumerate(actual):
            want = fps[i % n]
            if rec["fingerprint"] != want:
                match = False
                first_diff = {"key": f"train_forward[{i}].fingerprint", "epoch": i // n + 1,
                              "index_in_epoch": i % n, "expected": want, "actual": rec["fingerprint"],
                              "window_key": rec.get("window_key")}
                break
    else:
        first_diff = {"key": "n_train_forwards", "expected": expected_len, "actual": len(actual)}
    actual_epoch_digest = hashlib.sha256("\n".join(r["fingerprint"] for r in actual[:n]).encode()).hexdigest() if len(actual) >= n else None
    ok = bool(ok_len and match and actual_epoch_digest == _EXPECTED_PLAN["epoch_digest"])
    plan_order = _EXPECTED_PLAN.get("order", [])
    key_to_idx: Dict[Any, int] = {}
    for i, o in enumerate(plan_order):
        key = (str(o.get("window_key")), int(o.get("target_order", -1)))
        if key not in key_to_idx:
            key_to_idx[key] = i
    actual_epochs: List[Dict[str, Any]] = []
    for e in range(int(epochs_run)):
        recs = actual[e * n:(e + 1) * n] if ok_len else []
        seq = [key_to_idx.get((str(r.get("window_key")), int(r.get("target_order", -1))), -1)
               for r in recs]
        fd = hashlib.sha256("\n".join(r["fingerprint"] for r in recs).encode()).hexdigest() if recs else None
        wd = hashlib.sha256(",".join(map(str, seq)).encode()).hexdigest() if recs else None
        actual_epochs.append({
            "epoch": e + 1, "n_forwards": len(recs),
            "window_index_sequence": seq, "window_sequence_digest": wd,
            "fingerprint_digest": fd,
            "expected_fingerprint_digest": _EXPECTED_PLAN["epoch_digest"],
            "matches_plan": bool(ok_len and seq == list(range(n)) and fd == _EXPECTED_PLAN["epoch_digest"]),
        })
    ev_sha = epochs_evidence_digest(actual_epochs)
    return {"passed": ok, "n_train": n, "epochs_run": int(epochs_run),
            "expected_forward_count": expected_len, "actual_forward_count": len(actual),
            "all_epochs_match": bool(match and ok_len),
            "first_diff": first_diff,
            "expected_trainer_input_digest_first_epoch": _EXPECTED_PLAN["epoch_digest"],
            "actual_trainer_input_digest_first_epoch": actual_epoch_digest,
            "trainer_input_digest_matches_verified_views": bool(actual_epoch_digest == _EXPECTED_PLAN["epoch_digest"]),
            "actual_order_first3": [{"window_key": r["window_key"], "target_order": r["target_order"]}
                                    for r in actual[:3]],
            "actual_order_last3": [{"window_key": r["window_key"], "target_order": r["target_order"]}
                                   for r in actual[-3:]],
            "order_evidence_version": 2,
            "actual_epochs": actual_epochs,
            "actual_epochs_sha256": ev_sha,
            "order_epoch_evidence_passed": bool(len(actual_epochs) == int(epochs_run)
                                                and all(x["matches_plan"] for x in actual_epochs))}


# ---------------------------------------------------------------------------
# Trainer call with the verified views (mirrors m3_train.run_one_task, without
# rebuilding the view pair after verification)
# ---------------------------------------------------------------------------
def run_task_with_views(task: Mapping[str, Any], data: Mapping[str, Any], train_cfg: Mapping[str, Any],
                        out_dir: Path, views_fit: Sequence[Mapping[str, Any]],
                        views_val: Sequence[Mapping[str, Any]], write_artifacts: bool = True) -> Dict[str, Any]:
    """Same artifact contract as m3_train.run_one_task, but uses the passed
    view pair directly (no rebuild, no copy)."""
    import torch as _torch
    cid = str(task["candidate"]); fold = str(task["fold"]); seed = int(task["seed"])
    cand = mc.CANDIDATE_BY_ID.get(cid, data.get("candidates", {}).get(cid))
    if cand is None:
        raise ValueError(f"unknown candidate {cid}")
    run_t0 = time.perf_counter()
    exp_codes = [list(data["batch_vocab"]).index(b) for b in mc.FOLD_VAL_BATCHES[fold]]
    STATS["trainer_calls"] += 1
    res = mmodel.train_torch_candidate(
        views_fit, views_val, cand, seed, fold=fold,
        activity_vocab=data["activity_vocab"], batch_vocab=data["batch_vocab"],
        expected_val_batch_codes=exp_codes,
        max_epochs=int(train_cfg["max_epochs"]), patience=int(train_cfg["patience"]),
        torch_threads=int(train_cfg["torch_threads"]), grad_logging=True,
    )
    res["config"] = dict(cand)
    log_rel = f"logs/{cid}/{fold}_seed_{seed}.jsonl"
    pred_rel = f"predictions/per_run/{cid}/{fold}_seed_{seed}.parquet"
    res_rel = f"results/{cid}/{fold}_seed_{seed}.json"
    ckpt_dir = out_dir / "checkpoints" / cid
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / log_rel; log_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / pred_rel; pred_path.parent.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / res_rel; res_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{fold}_seed_{seed}.pt"
    torch_state = res.pop("best_state")
    _torch.save(torch_state, ckpt_path)
    ckpt_rel = mc.relpath(ckpt_path) if write_artifacts else None
    ckpt_sha = mc.sha256_file(ckpt_path)
    res["checkpoint"] = {"path": ckpt_rel, "sha256": ckpt_sha, "resolved": str(ckpt_path)}
    logs = res.pop("logs")
    with open(log_path, "w", encoding="utf-8") as f:
        for rec in logs:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=True) + "\n")
    pred_df = res.pop("predictions")
    pred_df.to_parquet(pred_path, index=False)
    res["paths"] = {"log": log_rel, "predictions": pred_rel, "result": res_rel, "checkpoint": ckpt_rel}
    res["log_sha256"] = mc.sha256_file(log_path)
    res["predictions_sha256"] = mc.sha256_file(pred_path)
    res["n_log_entries"] = int(len(logs))
    res["run_dir"] = mc.relpath(out_dir)
    res["elapsed_wall_s"] = round(time.perf_counter() - run_t0, 3)
    tmp = res_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(mc._jsonable(res), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(res_path)
    return {"candidate": cid, "fold": fold, "seed": seed, "status": "ok",
            "result_path": res_rel, "pred_path": pred_rel, "log_path": log_rel,
            "best_epoch": res.get("best_epoch"), "epochs_run": res.get("epochs_run"),
            "selector_value": res.get("best_selector_value"),
            "n_params": res.get("n_params"), "train_seconds": res.get("train_seconds"),
            "inference_seconds_per_1000_flows": res.get("inference_seconds_per_1000_flows"),
            "elapsed_wall_s": res["elapsed_wall_s"]}


def verified_task(task: Mapping[str, Any], arch_module: Any, data: Mapping[str, Any],
                  train_cfg: Mapping[str, Any], out_dir: Path, expected: Mapping[str, Any],
                  audit_path: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Full adapter entry: build + verify current views, run trainer on the same
    views, validate trainer-input digest and actual forward order.

    Raises InputMismatch before the trainer on digest mismatch (0 Adam steps).
    """
    install_forward_hook()
    fold = str(task["fold"]); seed = int(task["seed"])
    reset_task_audit()
    t0 = time.perf_counter()
    v = build_verified_views(arch_module, data, fold, expected, task=task)
    global LAST_VAL_EXPORT, LAST_VIEW_COUNTS
    n_val_flows = int(sum(int(x["x_dict"]["flow"].shape[0]) for x in v["views_val"]))
    n_val_sup = int(sum(int(x["supervised"].sum()) for x in v["views_val"]))
    LAST_VAL_EXPORT = ma.export_actual_batches(v["views_val"], fold, "val")
    LAST_VIEW_COUNTS = {"n_fit_graphs": len(v["views_fit"]), "n_val_graphs": len(v["views_val"]),
                        "n_fit_items": int(sum(1 for x in v["views_fit"] if int(x["supervised"].sum()) > 0)),
                        "n_val_items": int(sum(1 for x in v["views_val"] if int(x["supervised"].sum()) > 0)),
                        "n_val_flow_nodes": n_val_flows, "n_val_supervised": n_val_sup,
                        "n_context_val_flows": n_val_flows - n_val_sup}
    audit: Dict[str, Any] = {
        "task": {"fold": fold, "seed": seed, "candidate": task.get("candidate")},
        "views_built_from": v["built_from"], "verified_before_trainer": True,
        "input_digest": v["combined_digest"], "fit_digest": v["fit_digest"], "val_digest": v["val_digest"],
        "n_fit_graphs": len(v["views_fit"]), "n_val_graphs": len(v["views_val"]),
        "view_counts": dict(LAST_VIEW_COUNTS),
    }
    plan = expected_forward_plan(v["views_fit"])
    set_expected_plan(plan)
    audit["expected_trainer_input_digest_first_epoch"] = plan["epoch_digest"]
    audit["planned_train_order"] = plan["order"]
    try:
        res = run_task_with_views(task, data, train_cfg, out_dir, v["views_fit"], v["views_val"])
    except InputMismatch as exc:
        audit.update({"passed": False, "stage": "first_optimizer_step", "first_diff": exc.first_diff,
                      "error": str(exc), "optimizer_steps": STATS["adam_steps"]})
        if audit_path is not None:
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    actual = get_forward_records()
    seq = check_full_forward_sequence(int(res["epochs_run"]))
    audit.update({
        "trainer_input_digest_actual_first_epoch": seq["actual_trainer_input_digest_first_epoch"],
        "trainer_input_digest_matches_verified_views": seq["trainer_input_digest_matches_verified_views"],
        "actual_forward_order_all_epochs_match": seq["all_epochs_match"],
        "actual_forward_count": seq["actual_forward_count"],
        "expected_forward_count": seq["expected_forward_count"],
        "forward_order_first_diff": seq["first_diff"],
        "order_evidence_version": seq.get("order_evidence_version", 2),
        "actual_epochs": seq.get("actual_epochs", []),
        "actual_epochs_sha256": seq.get("actual_epochs_sha256"),
        "order_epoch_evidence_passed": seq.get("order_epoch_evidence_passed"),
        "first_optimizer_step_audit": "checked in AuditedAdam.step before super().step()",
    })
    audit["passed"] = bool(seq["passed"] and seq["trainer_input_digest_matches_verified_views"])
    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not audit["passed"]:
        raise RuntimeError(f"trainer input/forward audit failed: {seq['first_diff']}")
    return res, audit


__all__ = [
    "InputMismatch", "STATS", "reset_stats", "reset_task_audit", "get_forward_records",
    "view_components", "view_digest", "detail_for", "current_bound", "compare_to_bound",
    "build_verified_views", "item_fingerprint", "expected_forward_plan", "install_forward_hook",
    "set_expected_plan", "assert_first_step_inputs", "check_full_forward_sequence",
    "run_task_with_views", "verified_task",
]
