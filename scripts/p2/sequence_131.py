#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 131 — task-scoped input guard and sequence model trainer.

This module integrates the two remaining 130A requirements into the SAME code
path used for training and validation:

* the expected fold/split/components and OOF fold are taken from an external
  task manifest and frozen 122D bound, never inferred from the candidate batch;
* mask/label/supervision-index and raw-count types and ranges are checked BEFORE
  any cast (so fractional supervision indices cannot pass);
* each training and validation window re-enters the task-scoped guard; the
  actual tensors and the single validated history array are used for the model
  forward (no second copy);
* the model architecture and recipe are unchanged from 128/122D.

The training forward is a real gradient-enabled forward in train mode.  The
130 eval/no_grad helper is not used for training.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import pickle
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from scripts.p2 import g1_sequence as gs
from scripts.p2 import g3_122d as g122
from scripts.p2 import m3_metrics as mm
from scripts.p2 import m3_models as m3m
from scripts.p2 import m4b_train_adapter as adapter
from scripts.p2 import sequence_130 as s130

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "configs/p2/sequence_131.yaml"
CFG = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PROBS = ["p_" + c for c in CLASSES]
FOLDS = ("fold_a", "fold_b")
MODELS = ("T", "S", "U")
INT32_MAX = 2 ** 31 - 1


class TaskInputError(s130.InputBindingError):
    pass


def other_fold(fold: str) -> str:
    if fold == "fold_a":
        return "fold_b"
    if fold == "fold_b":
        return "fold_a"
    raise ValueError(f"unknown fold {fold!r}")


def sha256_file(path: Path) -> str:
    return s130.sha256_file(path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().cpu()
        a = np.ascontiguousarray(t.numpy())
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(a.dtype).encode("ascii"))
        h.update(b"\x00")
        h.update(str(tuple(a.shape)).encode("ascii"))
        h.update(b"\x00")
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def rng_digest(label: str = "") -> str:
    return s130.rng_digest()


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# External task manifest and frozen references
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    batch: str
    model: str
    seed: int
    fold: str
    fit_split: str
    val_split: str
    fit_oof_fold: str
    val_oof_fold: str

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def load_task_manifest(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path is not None else ROOT / CFG["tasks"]
    obj = read_json(p)
    seeds = [int(x) for x in obj.get("seeds", [])]
    folds = list(obj.get("folds", []))
    models = list(obj.get("models", []))
    if seeds != [42, 2027, 3407] or folds != list(FOLDS) or models != list(MODELS):
        raise RuntimeError("task manifest seeds/folds/models differ from 131 fixed design")
    tasks: List[TaskSpec] = []
    for row in obj.get("tasks", []):
        t = TaskSpec(
            task_id=str(row["task_id"]), batch=str(row["batch"]), model=str(row["model"]),
            seed=int(row["seed"]), fold=str(row["fold"]),
            fit_split=str(row["fit_split"]), val_split=str(row["val_split"]),
            fit_oof_fold=str(row["fit_oof_fold"]), val_oof_fold=str(row["val_oof_fold"]),
        )
        if t.model not in MODELS or t.seed not in seeds or t.fold not in FOLDS:
            raise RuntimeError(f"bad task identity {t}")
        if t.fit_split != "fit" or t.val_split != "val":
            raise RuntimeError(f"bad task split fields {t}")
        if t.val_oof_fold != t.fold or t.fit_oof_fold != other_fold(t.fold):
            raise RuntimeError(f"bad task OOF fold mapping {t}")
        if t.batch != ("pilot" if t.seed == 42 else "rest"):
            raise RuntimeError(f"bad task batch {t}")
        tasks.append(t)
    combos = [(t.model, t.seed, t.fold) for t in tasks]
    expected = [(m, s, f) for s in seeds for m in models for f in folds]
    if combos != expected:
        raise RuntimeError("task order/coverage differs from fixed 18-task design")
    if len({t.task_id for t in tasks}) != 18:
        raise RuntimeError("task_id not unique")
    return {"version": obj.get("version"), "seeds": seeds, "folds": folds,
            "models": models, "tasks": tasks, "path": str(p)}


def get_task(tasks: Sequence[TaskSpec], task_id: str) -> TaskSpec:
    for t in tasks:
        if t.task_id == task_id:
            return t
    raise KeyError(task_id)


def load_task_data(fold: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Load only the task-fold prepared cache plus the M3 OOF manifest."""
    prep = ROOT / CFG["prepared"]
    with (prep / f"fold_{fold}_prepared.pkl").open("rb") as f:
        pf = pickle.load(f)
    if str(pf.get("fold")) != fold:
        raise RuntimeError(f"prepared fold identity {pf.get('fold')} != {fold}")
    data = {"folds": {fold: {
        "graphs_fit": pf["graphs_fit"], "graphs_val": pf["graphs_val"],
        "meta": pf["meta"], "fit_stats": pf.get("fit_stats"), "hb_fit": pf.get("hb_fit"),
    }}}
    man = pd.read_csv(ROOT / CFG["oof_manifest"]).sort_values("oof_order").reset_index(drop=True)
    return data, man


def load_all_data() -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Load both prepared caches through the 122D loader (preflight only)."""
    data, man = g122.load()
    man = man.sort_values("oof_order").reset_index(drop=True)
    return data, man


def load_expected_bound_raw() -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
    expected = read_json(ROOT / CFG["expected"])
    bound = read_json(ROOT / CFG["bound"])
    raw = np.load(ROOT / CFG["history_counts"], allow_pickle=False)
    if raw.shape != (28932, 60):
        raise RuntimeError(f"history matrix shape {raw.shape}")
    if s130.sha256_int32(raw) != "54765006416fde0aa9ff638f9eef1269ca2d1c3502bba1a9a8d28ce87ccad8de":
        raise RuntimeError("history matrix fingerprint differs from 128 reference")
    return expected, bound, raw


# ---------------------------------------------------------------------------
# OOF reference and task batches
# ---------------------------------------------------------------------------
def build_oof_reference(man: pd.DataFrame, expected: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    if len(man) != 704192 or man["window_key"].nunique() != 301:
        raise RuntimeError("OOF manifest shape differs")
    if man.duplicated(["session", "record"]).any():
        raise RuntimeError("duplicate M3 OOF keys")
    windows = expected["windows"]
    out: Dict[str, Dict[str, Any]] = {}
    for w, grp in man.groupby("window_key", sort=False):
        ws = str(w)
        g = grp.sort_values("node_index", kind="mergesort").reset_index(drop=True)
        node = g["node_index"].to_numpy(dtype=np.int64)
        if len(node) != len(set(node.tolist())):
            raise RuntimeError(f"duplicate node_index in {ws}")
        folds = sorted(set(g["fold"].astype(str)))
        orders = sorted(set(g["target_order"].astype(int)))
        if len(folds) != 1 or len(orders) != 1:
            raise RuntimeError(f"inconsistent fold/order in {ws}")
        keys = list(zip(g["session"].astype(str), g["record"].astype(int)))
        out[ws] = {
            "node_index": node,
            "keys_sha256": s130.keys_digest(keys),
            "labels_sha256": s130.sha256_int64(g["y"].to_numpy(dtype=np.int64)),
            "fold": folds[0], "target_order": int(orders[0]), "rows": len(g),
        }
    if set(out) != set(windows):
        raise RuntimeError("OOF windows differ from expected windows")
    if sum(v["rows"] for v in out.values()) != 704192:
        raise RuntimeError("OOF supervised row sum differs")
    return out


def fold_key_stats(man: pd.DataFrame) -> Dict[str, Any]:
    counts = {str(k): int(v) for k, v in man.groupby("fold").size().items()}
    a = man.loc[man["fold"] == "fold_a", ["session", "record"]].drop_duplicates()
    b = man.loc[man["fold"] == "fold_b", ["session", "record"]].drop_duplicates()
    inter = len(a.merge(b, on=["session", "record"], how="inner"))
    return {"fold_rows": counts, "fold_a_keys": int(len(a)), "fold_b_keys": int(len(b)),
            "fold_key_intersection": int(inter),
            "total_rows": int(len(man)), "unique_keys": int(len(a) + len(b) - inter)}


def build_task_batches(task: TaskSpec, data: Mapping[str, Any], man: pd.DataFrame,
                       raw: np.ndarray, expected: Mapping[str, Any], bound: Mapping[str, Any],
                       oof_ref: Mapping[str, Mapping[str, Any]]) -> "TaskBatches":
    if task.fold not in data.get("folds", {}):
        raise RuntimeError(f"data missing task fold {task.fold}")
    views = adapter.build_verified_views(g122.VIEW, data, task.fold, bound)
    detail = bound["detail"][task.fold]
    if not views.get("passed") or views["combined_digest"] != bound["input_digests"][task.fold]:
        raise RuntimeError(f"{task.fold} verified view digest mismatch")
    all_bindings: Dict[str, List[s130.WindowBinding]] = {}
    orders: Dict[str, s130.ForwardOrder] = {}
    view_info: Dict[str, Any] = {"combined_digest": views["combined_digest"],
                                 "fit_digest": views["fit_digest"],
                                 "val_digest": views["val_digest"]}
    for split in ("fit", "val"):
        windows = list(detail["windows_" + split])
        targets = [int(x) for x in detail["target_orders_" + split]]
        comps = list(detail["components_" + split])
        view_list = views["views_" + split]
        if not (len(view_list) == len(windows) == len(targets) == len(comps)):
            raise RuntimeError(f"{task.fold}/{split} view counts differ from bound")
        order = s130.ForwardOrder(task.fold, split, tuple(targets), tuple(windows))
        order.check_meta()
        items = m3m._prepare_items(view_list, "gat")
        if [str(it["window_key"]) for it in items] != windows:
            raise RuntimeError(f"{task.fold}/{split} actual item order differs from bound")
        expected_oof = task.val_oof_fold if split == "val" else task.fit_oof_fold
        bindings: List[s130.WindowBinding] = []
        for i, (view, item) in enumerate(zip(view_list, items)):
            w = str(view["window_key"])
            e = expected["windows"][w]
            oe = oof_ref[w]
            if oe["fold"] != expected_oof:
                raise TaskInputError("task_scope", "OOF fold differs from external task",
                                     window_key=w, detail={"expected": expected_oof, "actual": oe["fold"]})
            if oe["target_order"] != targets[i]:
                raise TaskInputError("task_order", "OOF target_order differs from bound",
                                     window_key=w, detail={"expected": targets[i], "actual": oe["target_order"]})
            raw_slice = raw[int(e["first_row"]):int(e["first_row"]) + int(e["hosts"])]
            b = s130.build_window_binding(
                view, item, raw_slice, e, fold=task.fold, split=split,
                expected_components=comps[i], expected_keys_sha256=oe["keys_sha256"],
                expected_y_sha256=oe["labels_sha256"], oof_fold=expected_oof,
                target_order=targets[i], order_index=i, finite_check=True)
            if not np.array_equal(b.sup_idx.astype(np.int64), oe["node_index"]):
                raise TaskInputError("supervised_slice", "view supervision differs from OOF node_index",
                                     window_key=w)
            bindings.append(b)
        all_bindings[split] = bindings
        orders[split] = order
        view_info[split] = {"n_windows": len(windows), "nodes": int(sum(int(x["nodes"]) for x in [expected["windows"][w] for w in windows])),
                            "supervised": int(sum(int(x["supervised"]) for x in [expected["windows"][w] for w in windows])),
                            "hosts": int(sum(int(x["hosts"]) for x in [expected["windows"][w] for w in windows]))}
    kstats = fold_key_stats(man)
    fit_oof, val_oof = task.fit_oof_fold, task.val_oof_fold
    fit_keys = int(kstats["fold_a_keys"] if fit_oof == "fold_a" else kstats["fold_b_keys"])
    val_keys = int(kstats["fold_a_keys"] if val_oof == "fold_a" else kstats["fold_b_keys"])
    key_info = {"fit_oof_fold": fit_oof, "val_oof_fold": val_oof,
                "fit_supervised_keys": fit_keys, "val_supervised_keys": val_keys,
                "fit_val_key_intersection": int(kstats["fold_key_intersection"]),
                "oof_total_rows": int(kstats["total_rows"]),
                "oof_unique_keys": int(kstats["unique_keys"])}
    return TaskBatches(task=task, fit_bindings=all_bindings["fit"], val_bindings=all_bindings["val"],
                       orders=orders, views=views, view_info=view_info, key_info=key_info,
                       fit_oof_fold=fit_oof, val_oof_fold=val_oof)


@dataclass
class TaskBatches:
    task: TaskSpec
    fit_bindings: List[s130.WindowBinding]
    val_bindings: List[s130.WindowBinding]
    orders: Dict[str, s130.ForwardOrder]
    views: Mapping[str, Any]
    view_info: Mapping[str, Any]
    key_info: Mapping[str, Any]
    fit_oof_fold: str
    val_oof_fold: str


@dataclass
class PreparedStep:
    binding: s130.WindowBinding
    item: Mapping[str, Any]
    x_dict: Mapping[str, torch.Tensor]
    edge_index_dict: Mapping[Any, torch.Tensor]
    history: torch.Tensor
    history_index: torch.Tensor
    sup_idx: torch.Tensor
    y: torch.Tensor
    history_raw: np.ndarray
    local_index: np.ndarray
    window_key: str
    target_order: int
    n_sup: int
    n_total: int
    history_nonzero_rows: int
    history_nonzero_entries: int


# ---------------------------------------------------------------------------
# Task-scoped guard integrated in training and validation
# ---------------------------------------------------------------------------
def _fail(detector: str, message: str, window_key: Optional[str] = None,
          detail: Optional[Mapping[str, Any]] = None) -> None:
    raise TaskInputError(detector, message, window_key=window_key, detail=detail)


def _strict_binding_types(b: s130.WindowBinding) -> None:
    """Reject wrong mask/label/index/count types BEFORE s130 casts anything."""
    w = b.window_key
    view = b.view
    item = b.item
    mask = view.get("supervised")
    if not (torch.is_tensor(mask) and mask.dtype == torch.bool and mask.ndim == 1):
        _fail("mask", "supervised must be a 1-D bool torch.Tensor", w)
    for field in ("sup_idx", "y"):
        t = item.get(field)
        if not (torch.is_tensor(t) and t.dtype == torch.long and t.ndim == 1):
            _fail("dtype_" + field, f"item {field} must be a 1-D torch.long tensor", w,
                  {"dtype": str(getattr(t, "dtype", type(t))), "ndim": int(getattr(t, "ndim", -1))})
    for field in ("local_index", "global_index", "sup_idx"):
        a = np.asarray(getattr(b, field))
        if a.ndim != 1 or a.dtype.kind not in "iu" or a.size == 0:
            _fail("dtype_" + field, f"binding {field} must be a non-empty integer vector", w,
                  {"dtype": str(a.dtype), "shape": list(a.shape)})
        if int(a.min()) < 0 or int(a.max()) >= INT32_MAX:
            _fail("range_" + field, f"binding {field} out of integer range", w,
                  {"min": int(a.min()), "max": int(a.max())})
    h = np.asarray(b.history_raw)
    if h.ndim != 2 or h.shape[1] != 60:
        _fail("history_shape", "history matrix must be [H,60]", w, {"shape": list(h.shape)})
    if h.dtype.kind not in "iuf":
        _fail("history_values", "history matrix must be numeric", w, {"dtype": str(h.dtype)})
    if h.dtype.kind == "f":
        if not bool(np.isfinite(h).all()):
            _fail("history_values", "non-finite history count", w)
        if not bool(np.equal(h, np.trunc(h)).all()):
            _fail("history_values", "non-integer history count", w)
    if h.size and (int(h.min()) < 0 or int(h.max()) > INT32_MAX):
        _fail("history_values", "history count out of int32 range", w)


def _expected_components(bound: Mapping[str, Any], task_fold: str, task_split: str) -> List[Mapping[str, str]]:
    detail = bound.get("detail", {}).get(task_fold)
    if detail is None:
        raise TaskInputError("task_fold", f"bound has no detail for {task_fold}")
    return list(detail["components_" + task_split])


def _check_task_meta(task_fold: str, task_split: str, bound: Mapping[str, Any],
                     order: s130.ForwardOrder) -> Tuple[Tuple[str, ...], Tuple[int, ...], List[Mapping[str, str]]]:
    if task_fold not in FOLDS or task_split not in ("fit", "val"):
        _fail("task_meta", f"invalid task fold/split {task_fold}/{task_split}")
    detail = bound["detail"][task_fold]
    windows = tuple(detail["windows_" + task_split])
    targets = tuple(int(x) for x in detail["target_orders_" + task_split])
    comps = list(detail["components_" + task_split])
    if (order.fold, order.split) != (task_fold, task_split):
        _fail("task_schedule", "order fold/split metadata differs from external task",
              detail={"expected": [task_fold, task_split], "actual": [order.fold, order.split]})
    if tuple(order.windows) != windows or tuple(order.target_orders) != targets:
        _fail("task_order", "order window list/target orders differ from frozen bound")
    return windows, targets, comps


def check_task_batch(task_fold: str, task_split: str, bound: Mapping[str, Any],
                     order: s130.ForwardOrder, bindings: Sequence[s130.WindowBinding], *,
                     complete: bool = True, finite_check: bool = True
                     ) -> List[Tuple[np.ndarray, np.ndarray, s130.WindowBinding]]:
    """Check a full or partial task batch against the external fold/split.

    Order of checks is deliberate: schedule/order metadata, task scope, strict
    types, frozen component equality, then the 130 content checks.  Fractional
    supervision indices are therefore rejected before any conversion/cast.
    """
    windows, targets, comps = _check_task_meta(task_fold, task_split, bound, order)
    ids = s130.validate_forward_order([b.item for b in bindings], bindings, order, complete=complete)
    if not ids:
        _fail("task_batch_empty", "empty task batch")
    expected_oof = task_fold if task_split == "val" else other_fold(task_fold)
    for i, b in zip(ids, bindings):
        if (b.fold, b.split, b.oof_fold, b.order_index) != (task_fold, task_split, expected_oof, int(i)):
            _fail("task_scope", "binding fold/split/OOF fold/position differs from external task",
                  b.window_key, {"expected": [task_fold, task_split, expected_oof, int(i)],
                                 "actual": [b.fold, b.split, b.oof_fold, b.order_index]})
        if b.window_key != windows[int(i)] or int(b.target_order) != targets[int(i)]:
            _fail("task_order", "binding window/target_order differs from frozen task order",
                  b.window_key)
        _strict_binding_types(b)
        if b.expected_components != comps[int(i)]:
            _fail("task_bound_components", "binding expected components differ from frozen task components",
                  b.window_key)
    return s130.validate_forward_batch([b.item for b in bindings], bindings, order,
                                        complete=complete, finite_check=finite_check)


class TaskGuard:
    """External task-scoped guard used by every train/validation step."""

    def __init__(self, task: TaskSpec, bound: Mapping[str, Any],
                 fit_bindings: Sequence[s130.WindowBinding],
                 val_bindings: Sequence[s130.WindowBinding]):
        self.task = task
        self.bound = bound
        self.bindings = {"fit": list(fit_bindings), "val": list(val_bindings)}
        detail = bound["detail"][task.fold]
        self.orders = {
            split: s130.ForwardOrder(
                task.fold, split,
                tuple(int(x) for x in detail["target_orders_" + split]),
                tuple(detail["windows_" + split]))
            for split in ("fit", "val")
        }
        self._last = {"fit": -1, "val": -1}
        self.expected_oof = {"fit": task.fit_oof_fold, "val": task.val_oof_fold}

    def order(self, split: str) -> s130.ForwardOrder:
        return self.orders[split]

    def reset_pass(self, split: str) -> None:
        self._last[split] = -1

    def check_complete(self, split: str, finite_check: bool = True):
        return check_task_batch(self.task.fold, split, self.bound, self.orders[split],
                                self.bindings[split], complete=True, finite_check=finite_check)

    def check_epoch_order(self, split: str) -> Dict[str, Any]:
        """Full order/count check at the start of every epoch/pass."""
        order = self.orders[split]
        windows, targets, comps = _check_task_meta(self.task.fold, split, self.bound, order)
        bs = self.bindings[split]
        if len(bs) != len(windows):
            _fail("task_count", f"batch count {len(bs)} != frozen {len(windows)}", detail={"split": split})
        for i, b in enumerate(bs):
            if b.window_key != windows[i] or int(b.target_order) != targets[i] or int(b.order_index) != i:
                _fail("task_order", "batch order differs from frozen order", b.window_key,
                      {"expected_position": i})
            if (b.fold, b.split, b.oof_fold) != (self.task.fold, split, self.expected_oof[split]):
                _fail("task_scope", "batch binding scope differs from external task", b.window_key)
        h = hashlib.sha256()
        for w, t in zip(windows, targets):
            h.update(w.encode("utf-8")); h.update(b"\x00"); h.update(str(t).encode("ascii")); h.update(b"\n")
        return {"split": split, "n_windows": len(windows), "order_sha256": h.hexdigest(),
                "first_window": windows[0] if windows else None, "last_window": windows[-1] if windows else None}

    def prepare_step(self, split: str, position: int, binding: s130.WindowBinding, *,
                     order_override: Optional[s130.ForwardOrder] = None,
                     finite_check: bool = False) -> PreparedStep:
        if split not in ("fit", "val"):
            _fail("task_split", f"bad split {split}")
        order = order_override if order_override is not None else self.orders[split]
        windows, targets, comps = _check_task_meta(self.task.fold, split, self.bound, order)
        if not (0 <= int(position) < len(windows)):
            _fail("task_position", f"position {position} out of range")
        # Fold/use binding (external task, not batch-inferred)
        if (binding.fold, binding.split, binding.oof_fold) != (self.task.fold, split, self.expected_oof[split]):
            _fail("task_scope", "binding fold/split/OOF fold differs from external task",
                  binding.window_key,
                  {"expected": [self.task.fold, split, self.expected_oof[split]],
                   "actual": [binding.fold, binding.split, binding.oof_fold]})
        # Continuous position and actual forward order.
        if (int(binding.order_index) != int(position) or binding.window_key != windows[int(position)]
                or int(binding.target_order) != targets[int(position)]):
            _fail("forward_order", "binding position/window/target_order differs from actual forward position",
                  binding.window_key,
                  {"expected_position": int(position), "binding_position": int(binding.order_index)})
        if self._last[split] != int(position) - 1:
            _fail("task_continuity", "non-contiguous window position in actual pass", binding.window_key,
                  {"expected_previous": int(position) - 1, "actual_previous": int(self._last[split])})
        _strict_binding_types(binding)
        if binding.expected_components != comps[int(position)]:
            _fail("task_bound_components", "binding components differ from frozen task components",
                  binding.window_key)
        # Actual view/history/supervision/key checks from 130, using the live view.
        arr, local = s130.check_binding(binding, finite_check=finite_check)
        item = binding.item
        hist = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        idx = torch.from_numpy(np.ascontiguousarray(local, dtype=np.int64))
        n_rows = int(np.any(arr > 0, axis=1).sum())
        n_entries = int((arr > 0).sum())
        self._last[split] = int(position)
        return PreparedStep(
            binding=binding, item=item, x_dict=item["x_dict"], edge_index_dict=item["edge_index_dict"],
            history=hist, history_index=idx, sup_idx=item["sup_idx"], y=item["y"],
            history_raw=arr, local_index=local, window_key=binding.window_key,
            target_order=int(binding.target_order), n_sup=int(item["y"].numel()),
            n_total=int(item["x_dict"]["flow"].shape[0]), history_nonzero_rows=n_rows,
            history_nonzero_entries=n_entries,
        )


# ---------------------------------------------------------------------------
# Optimizer, counters and real sequence trainer
# ---------------------------------------------------------------------------
class CountingAdam(torch.optim.Adam):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.step_calls = 0

    def step(self, closure=None):
        self.step_calls += 1
        return super().step(closure)


class ForwardPreCounter:
    def __init__(self, model: nn.Module):
        self.calls = 0
        self._handle = model.register_forward_pre_hook(lambda m, args: setattr(self, "calls", self.calls + 1))

    def reset(self):
        self.calls = 0

    def detach(self):
        self._handle.remove()


@dataclass
class Tracker:
    names: Tuple[str, ...]


class Sequence131Trainer:
    """Real train-mode gradient trainer for T/S/U with task-scoped guard."""

    TRACKED = (
        ("gru.weight_ih_l0", "gru_ih"),
        ("gru.weight_hh_l0", "gru_hh"),
        ("proj.weight", "proj"),
        ("base.graph_proj.weight", "graph_proj"),
        ("base.conv1.convs.<flow___to___host>.att_src", "graph_conv1_att"),
        ("base.flow_encoder.weight", "flow_encoder"),
        ("base.classifier.weight", "classifier"),
    )

    def __init__(self, task: TaskSpec, guard: TaskGuard, model: nn.Module,
                 optimizer: CountingAdam, *, torch_threads: int = 4, best_weights_path: Optional[Path] = None):
        self.task = task
        self.guard = guard
        self.model = model
        self.optimizer = optimizer
        self.torch_threads = int(torch_threads)
        self.best_weights_path = Path(best_weights_path) if best_weights_path else None
        self.named = dict(model.named_parameters())
        missing = [n for n, _ in self.TRACKED if n not in self.named]
        if missing:
            raise RuntimeError(f"tracked parameters missing: {missing}")
        self.step_calls = 0
        self.forward_calls = 0
        self.graph_counter = gs.GraphCallCounter(model.base)
        self.flags = {
            "any_grad_observed": False,
            "effective_history_observed": False,
            "gru_grad_observed": False, "proj_grad_observed": False,
            "gru_update_observed": False, "proj_update_observed": False,
            "graph_grad_observed": False, "graph_update_observed": False,
        }
        self.first_any_grad: Optional[Dict[str, Any]] = None
        self.first_effective_update: Optional[Dict[str, Any]] = None
        self.first_graph_update: Optional[Dict[str, Any]] = None
        self.forward_order_seen: Dict[str, List[str]] = {"fit": [], "val": []}

    def graph_call_counts(self) -> Dict[str, int]:
        return gs.graph_call_counts(self.graph_counter)

    def detach(self) -> None:
        self.graph_counter.detach()

    def _grad_norms(self) -> Tuple[Dict[str, Optional[float]], bool]:
        out: Dict[str, Optional[float]] = {}
        finite = True
        for name, _ in self.TRACKED:
            g = self.named[name].grad
            if g is None:
                out[name] = None
            else:
                finite = finite and bool(torch.isfinite(g).all())
                out[name] = float(g.detach().norm())
        return out, finite

    def _all_grads_finite(self) -> bool:
        for p in self.model.parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                return False
        return True

    def _update_deltas(self, before: Mapping[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for name, _ in self.TRACKED:
            p = self.named[name].detach().cpu()
            d = p - before[name]
            out[name] = {"max_abs": float(d.abs().max()) if d.numel() else 0.0,
                         "l2": float(d.norm()) if d.numel() else 0.0}
        return out

    def _snapshot_tracked(self) -> Dict[str, torch.Tensor]:
        return {name: self.named[name].detach().cpu().clone() for name, _ in self.TRACKED}

    def forward_only(self, split: str, position: int, binding: s130.WindowBinding, *,
                     order_override: Optional[s130.ForwardOrder] = None) -> Tuple[torch.Tensor, PreparedStep]:
        step = self.guard.prepare_step(split, position, binding, order_override=order_override)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(step.x_dict, step.edge_index_dict, step.history, step.history_index)
            self.forward_calls += 1
            sup_logits = logits[step.sup_idx]
        return sup_logits, step

    def train_step(self, epoch: int, position: int, binding: s130.WindowBinding, *,
                   split: str = "fit",
                   order_override: Optional[s130.ForwardOrder] = None,
                   step_log: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        # Guard runs BEFORE any model call, zero_grad, backward or optimizer step.
        step = self.guard.prepare_step(split, position, binding, order_override=order_override)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(step.x_dict, step.edge_index_dict, step.history, step.history_index)
        self.forward_calls += 1
        sup_logits = logits[step.sup_idx]
        loss = F.cross_entropy(sup_logits, step.y)
        if not bool(torch.isfinite(loss).all()):
            raise RuntimeError(f"non-finite training loss epoch={epoch} step={position} window={step.window_key}")
        loss.backward()
        if not self._all_grads_finite():
            raise RuntimeError(f"non-finite gradient epoch={epoch} step={position} window={step.window_key}")
        grad_norms, tracked_finite = self._grad_norms()
        if not tracked_finite:
            raise RuntimeError(f"non-finite tracked gradient epoch={epoch} step={position}")
        before = self._snapshot_tracked()
        self.optimizer.step()
        self.step_calls += 1
        deltas = self._update_deltas(before)
        loss_val = float(loss.detach())

        gn = grad_norms
        seq_grad_ok = all(gn[n] is not None and gn[n] > 0 for n in
                          ("gru.weight_ih_l0", "gru.weight_hh_l0", "proj.weight"))
        seq_update_ok = all(deltas[n]["max_abs"] > 0 for n in
                            ("gru.weight_ih_l0", "gru.weight_hh_l0", "proj.weight"))
        graph_grad_ok = (gn["base.graph_proj.weight"] is not None and gn["base.graph_proj.weight"] > 0
                         and gn["base.conv1.convs.<flow___to___host>.att_src"] is not None
                         and gn["base.conv1.convs.<flow___to___host>.att_src"] > 0)
        graph_update_ok = (deltas["base.graph_proj.weight"]["max_abs"] > 0
                           and deltas["base.conv1.convs.<flow___to___host>.att_src"]["max_abs"] > 0)
        any_grad = any((v is not None and v > 0) for v in gn.values())
        if any_grad and not self.flags["any_grad_observed"]:
            self.flags["any_grad_observed"] = True
            self.first_any_grad = {"epoch": epoch, "position": position, "window_key": step.window_key,
                                   "loss": loss_val, "grad_norms": gn, "deltas": deltas,
                                   "optimizer_steps": self.step_calls}
        if gn["gru.weight_ih_l0"] and gn["gru.weight_ih_l0"] > 0:
            self.flags["gru_grad_observed"] = True
        if gn["proj.weight"] and gn["proj.weight"] > 0:
            self.flags["proj_grad_observed"] = True
        if deltas["gru.weight_ih_l0"]["max_abs"] > 0:
            self.flags["gru_update_observed"] = True
        if deltas["proj.weight"]["max_abs"] > 0:
            self.flags["proj_update_observed"] = True
        if graph_grad_ok:
            self.flags["graph_grad_observed"] = True
        if graph_update_ok:
            self.flags["graph_update_observed"] = True
            if self.first_graph_update is None:
                self.first_graph_update = {"epoch": epoch, "position": position, "window_key": step.window_key,
                                           "loss": loss_val, "grad_norms": gn, "deltas": deltas,
                                           "optimizer_steps": self.step_calls}
        effective_history = step.history_nonzero_rows > 0
        if effective_history:
            self.flags["effective_history_observed"] = True
        if effective_history and seq_grad_ok and seq_update_ok and self.first_effective_update is None:
            self.first_effective_update = {
                "epoch": epoch, "position": position, "window_key": step.window_key,
                "history_nonzero_rows": step.history_nonzero_rows,
                "history_nonzero_entries": step.history_nonzero_entries,
                "loss": loss_val, "grad_norms": gn, "deltas": deltas,
                "optimizer_steps": self.step_calls,
                "note": "GRU and projection gradients nonzero and weights updated under effective history",
            }
        rec = {
            "epoch": int(epoch), "step": int(position), "window_key": step.window_key,
            "target_order": int(step.target_order), "window_index": int(binding.order_index),
            "n_sup": int(step.n_sup), "n_total": int(step.n_total),
            "history_nonzero_rows": int(step.history_nonzero_rows),
            "history_nonzero_entries": int(step.history_nonzero_entries),
            "loss": loss_val, "grad_norms": gn, "deltas": deltas,
            "optimizer_steps": int(self.step_calls),
        }
        if step_log is not None:
            step_log.append(rec)
        return rec

    def evaluate(self, epoch: int) -> Dict[str, Any]:
        """Eval-mode validation pass in frozen target_order with guard per window."""
        self.guard.reset_pass("val")
        order_info = self.guard.check_epoch_order("val")
        self.model.eval()
        ys: List[np.ndarray] = []
        probs_list: List[np.ndarray] = []
        loss_sum = 0.0
        seen_windows: List[str] = []
        with torch.no_grad():
            for position, b in enumerate(self.guard.bindings["val"]):
                step = self.guard.prepare_step("val", position, b, finite_check=False)
                logits = self.model(step.x_dict, step.edge_index_dict, step.history, step.history_index)
                self.forward_calls += 1
                sup_logits = logits[step.sup_idx]
                loss_sum += float(F.cross_entropy(sup_logits, step.y, reduction="sum").detach())
                p = F.softmax(sup_logits, dim=1).detach().cpu().numpy().astype(np.float64)
                y = step.y.detach().cpu().numpy().astype(np.int64)
                if not bool(np.isfinite(p).all()):
                    raise RuntimeError(f"non-finite validation probability at {step.window_key}")
                probs_list.append(p)
                ys.append(y)
                seen_windows.append(step.window_key)
        if not probs_list:
            raise RuntimeError("no validation flows")
        y_all = np.concatenate(ys); probs_all = np.concatenate(probs_list, axis=0)
        metrics = mm.metrics_from_probs(y_all, probs_all)
        self.forward_order_seen["val"] = seen_windows
        return {
            "epoch": int(epoch),
            "n_windows": len(seen_windows), "n_supervised": int(len(y_all)),
            "val_loss_mean": float(loss_sum / max(len(y_all), 1)),
            "accuracy": float(metrics["accuracy"]),
            "macro_f1_fixed5": float(metrics["macro_f1_fixed5"]),
            "macro_f1_present": float(metrics["macro_f1_present"]),
            "macro_recall_present": float(metrics["macro_recall_present"]),
            "worst_class_recall": metrics["worst_class_recall"],
            "per_class_recall": {c: metrics["per_class"][c]["recall"] for c in CLASSES},
            "per_class_precision": {c: metrics["per_class"][c]["precision"] for c in CLASSES},
            "per_class_f1": {c: metrics["per_class"][c]["f1"] for c in CLASSES},
            "support": metrics["support"], "pred_counts": metrics["pred_counts"],
            "val_order_sha256": order_info["order_sha256"],
            "val_first_window": order_info["first_window"], "val_last_window": order_info["last_window"],
        }

    def fit(self, *, max_epochs: int = 61, patience: int = 6, improvement: float = 1e-5,
            epoch_log_path: Path, step_log_path: Path, progress=None) -> Dict[str, Any]:
        """Train in fixed target_order, one Adam step per target window."""
        epoch_log_path = Path(epoch_log_path); step_log_path = Path(step_log_path)
        epoch_log_path.parent.mkdir(parents=True, exist_ok=True)
        step_log_path.parent.mkdir(parents=True, exist_ok=True)
        t_start = time.perf_counter()
        best_sel = -float("inf"); best_epoch = 0; best_state = None; bad = 0
        stop_reason = "max_epochs"
        epoch_logs: List[Dict[str, Any]] = []
        fit_orders_seen: List[List[str]] = []
        with epoch_log_path.open("w", encoding="utf-8") as ef, step_log_path.open("w", encoding="utf-8") as sf:
            for epoch in range(1, int(max_epochs) + 1):
                epoch_t0 = time.perf_counter()
                self.guard.reset_pass("fit")
                fit_order_info = self.guard.check_epoch_order("fit")
                fit_orders_seen.append(list(self.guard.orders["fit"].windows))
                self.forward_order_seen["fit"] = list(self.guard.orders["fit"].windows)
                # The guard itself enforces contiguous positions and live input binding.
                total_graph_loss = 0.0
                total_sup = 0
                weighted_loss = 0.0
                for position, b in enumerate(self.guard.bindings["fit"]):
                    rec = self.train_step(epoch, position, b)
                    total_graph_loss += rec["loss"]
                    total_sup += rec["n_sup"]
                    weighted_loss += rec["loss"] * rec["n_sup"]
                    sf.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                    sf.flush()
                val = self.evaluate(epoch)
                sel = float(val["macro_f1_fixed5"])
                improved = bool(sel > best_sel + float(improvement))
                if improved:
                    best_sel, best_epoch, bad = sel, int(epoch), 0
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
                    if self.best_weights_path is not None:
                        self.best_weights_path.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(best_state, self.best_weights_path)
                else:
                    bad += 1
                elog = {
                    "epoch": int(epoch),
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                    "epoch_seconds": round(time.perf_counter() - epoch_t0, 3),
                    "n_train_windows": len(self.guard.bindings["fit"]),
                    "n_train_supervised": int(total_sup),
                    "optimizer_steps": int(self.step_calls),
                    "train_loss_graph_mean": float(total_graph_loss / max(len(self.guard.bindings["fit"]), 1)),
                    "train_loss_sup_weighted": float(weighted_loss / max(total_sup, 1)),
                    "selector_name": "macro_f1_fixed5",
                    "selector_value": sel,
                    "best_so_far": float(best_sel),
                    "best_epoch_so_far": int(best_epoch),
                    "bad_epochs": int(bad),
                    "improved": improved,
                    "fit_order_sha256": fit_order_info["order_sha256"],
                    "fit_order_count": fit_order_info["n_windows"],
                    "fit_first_window": fit_order_info["first_window"],
                    "fit_last_window": fit_order_info["last_window"],
                    "val": val,
                }
                epoch_logs.append(elog)
                ef.write(json.dumps(elog, ensure_ascii=False, allow_nan=False) + "\n")
                ef.flush()
                if progress is not None:
                    progress(elog)
                if bad >= int(patience):
                    stop_reason = "early_stop"
                    break
        if best_state is None:
            raise RuntimeError("no best state recorded")
        self.model.load_state_dict(best_state)
        final_epoch_order = self.guard.check_epoch_order("val")
        if final_epoch_order["n_windows"] != len(self.guard.bindings["val"]):
            raise RuntimeError("validation order count changed at end")
        return {
            "epochs_run": int(len(epoch_logs)), "best_epoch": int(best_epoch),
            "best_selector_value": float(best_sel), "selector_name": "macro_f1_fixed5",
            "stop_reason": stop_reason, "max_epochs": int(max_epochs), "patience": int(patience),
            "improvement": float(improvement), "optimizer_steps": int(self.step_calls),
            "expected_optimizer_steps": int(len(self.guard.bindings["fit"]) * len(epoch_logs)),
            "fit_windows_per_epoch": len(self.guard.bindings["fit"]),
            "val_windows_per_epoch": len(self.guard.bindings["val"]),
            "actual_fit_order": list(self.guard.orders["fit"].windows),
            "actual_fit_target_orders": list(self.guard.orders["fit"].target_orders),
            "actual_val_order": list(self.guard.orders["val"].windows),
            "actual_val_target_orders": list(self.guard.orders["val"].target_orders),
            "flags": dict(self.flags),
            "first_any_grad": self.first_any_grad,
            "first_effective_update": self.first_effective_update,
            "first_graph_update": self.first_graph_update,
        }

    def oof_val_groups(self, man: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        sub = man[man["fold"] == self.task.fold]
        out = {}
        for w, grp in sub.groupby("window_key", sort=False):
            out[str(w)] = grp.sort_values("node_index", kind="mergesort").reset_index(drop=True)
        return out

    def predict(self, man: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Eval replay with guard per window; returns per-flow prediction rows."""
        self.guard.reset_pass("val")
        order_info = self.guard.check_epoch_order("val")
        groups = self.oof_val_groups(man)
        self.model.eval()
        frames: List[pd.DataFrame] = []
        p_all: List[np.ndarray] = []
        with torch.no_grad():
            for position, b in enumerate(self.guard.bindings["val"]):
                step = self.guard.prepare_step("val", position, b, finite_check=False)
                logits = self.model(step.x_dict, step.edge_index_dict, step.history, step.history_index)
                self.forward_calls += 1
                sup_logits = logits[step.sup_idx]
                p = F.softmax(sup_logits, dim=1).detach().cpu().numpy().astype(np.float64)
                if not bool(np.isfinite(p).all()):
                    raise RuntimeError(f"non-finite prediction probability at {step.window_key}")
                g = groups.get(step.window_key)
                if g is None:
                    raise RuntimeError(f"missing OOF metadata for {step.window_key}")
                if len(g) != step.n_sup or not np.array_equal(g["node_index"].to_numpy(dtype=np.int64),
                                                               step.sup_idx.detach().cpu().numpy().astype(np.int64)):
                    raise RuntimeError(f"OOF node_index misaligned at {step.window_key}")
                if not np.array_equal(g["y"].to_numpy(dtype=np.int64), step.y.detach().cpu().numpy().astype(np.int64)):
                    raise RuntimeError(f"OOF labels misaligned at {step.window_key}")
                p_all.append(p)
                y = g["y"].to_numpy(dtype=np.int64)
                pred = p.argmax(axis=1)
                df = pd.DataFrame({
                    "model": [self.task.model] * len(g),
                    "seed": [int(self.task.seed)] * len(g),
                    "fold": [self.task.fold] * len(g),
                    "task_id": [self.task.task_id] * len(g),
                    "session": g["session"].astype(str).to_numpy(),
                    "record": g["record"].to_numpy(dtype=np.int64),
                    "window_key": g["window_key"].astype(str).to_numpy(),
                    "avail_window": g["avail_window"].astype(str).to_numpy(),
                    "target_order": g["target_order"].to_numpy(dtype=np.int64),
                    "node_index": g["node_index"].to_numpy(dtype=np.int64),
                    "oof_order": g["oof_order"].to_numpy(dtype=np.int64),
                    "y": y,
                    "y_class": [CLASSES[int(v)] for v in y],
                    "activity": g["activity"].astype(str).to_numpy(),
                    "capture_batch": g["capture_batch"].astype(str).to_numpy(),
                    "pred": pred.astype(np.int64),
                    "pred_class": [CLASSES[int(v)] for v in pred],
                })
                for i, c in enumerate(CLASSES):
                    df["p_" + c] = p[:, i].astype(np.float32)
                frames.append(df)
        if not frames:
            raise RuntimeError("no prediction rows")
        df = pd.concat(frames, ignore_index=True)
        df = df.sort_values("oof_order", kind="mergesort").reset_index(drop=True)
        p = df[PROBS].to_numpy(dtype=np.float64)
        sums = p.sum(axis=1)
        checks = {
            "rows": int(len(df)),
            "probability_finite": bool(np.isfinite(p).all()),
            "probability_sum_error": float(np.abs(sums - 1.0).max()),
            "argmax_correct": bool((df["pred"].to_numpy() == p.argmax(axis=1)).all()),
            "val_order_sha256": order_info["order_sha256"],
            "all_windows": len(frames),
        }
        if not (checks["probability_finite"] and checks["probability_sum_error"] <= 1e-5 and checks["argmax_correct"]):
            raise RuntimeError(f"prediction probability checks failed: {checks}")
        return df, checks


__all__ = [
    "CFG", "CLASSES", "PROBS", "FOLDS", "MODELS", "TaskSpec", "TaskBatches", "TaskGuard",
    "TaskInputError", "CountingAdam", "ForwardPreCounter", "Sequence131Trainer",
    "load_task_manifest", "get_task", "load_task_data", "load_all_data",
    "load_expected_bound_raw", "build_oof_reference", "fold_key_stats", "build_task_batches",
    "check_task_batch", "other_fold", "state_dict_sha256", "sha256_file", "write_json", "read_json",
]
