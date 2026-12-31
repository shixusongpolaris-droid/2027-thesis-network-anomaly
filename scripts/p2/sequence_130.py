#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 130 — RNG-preserving G1 sequence factory and pre-use input binding gate.

The model architecture is unchanged: the same frozen G1/G1_no_graph base and
the same SequenceG1 wrapper/GRU/projection from task 129 are reused.  This
module only changes (a) how the base factory RNG state is preserved across
initialization of the new sequence parameters, and (b) how the exact tensors,
supervision slices, keys, history rows and forward order handed to the model
are bound to independent references immediately before any forward call.

No optimizer is imported or called here.  No training loop exists here.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from scripts.p2 import g1_sequence as gs
from scripts.p2 import m3_models as trainer
from scripts.p2 import m4b_arch
from scripts.p2 import m4b_nograph_arch as nograph
from scripts.p2 import m4b_train_adapter as adapter

ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_LEN = 60
SEQUENCE_SEED_OFFSET = 200000
INT32_MAX = 2 ** 31 - 1

# Reference values pinned by the 129A review / 122D freeze / 128 reference.
EXPECTED_POST_BASE_CPU_RNG_SHA256_SEED42 = (
    "37f55b066c2a8f990774fa89c27ac0f38f3cca1c5c7f97abb83d85712c1e06ee"
)
EXPECTED_BOUND_SHA256 = "e70052c0149d4801bd17b8c7a096dfee66f2d6e51d6f45d7ce4c71243c854e90"
EXPECTED_AUDIT129_CHECKSUMS_SHA256 = "3a62ea458381ca0eb735def459d99cfe9e1d62dcca2f1debd82ab21047992518"
EXPECTED_AUDIT129_JSON_SHA256 = "b44f4ccc66d48846fdd97b4f26baf145637c412f118e54cbc25d292f54c2bbdc"
EXPECTED_AUDIT129_EXPECTED_PY_SHA256 = "e171d4c4aa6111bcf2955dbe3c40672da5a0568656df288acace878f94160ba6"
EXPECTED_REFERENCE_JSON_SHA256 = "b565c87dbb0f0a47bc051600ba25b2939878fa7dc8ab846c1eaeaa247ffb3132"
EXPECTED_FREEZE_JSON_SHA256 = "c9d46f53fd8376fb56a2b5b3e2b4e05d01a767bbf51100619e09906189efde4b"


class InputBindingError(RuntimeError):
    """Rejection before any model forward call, with a machine-readable cause."""

    def __init__(self, detector: str, message: str, *, window_key: Optional[str] = None,
                 detail: Optional[Mapping[str, Any]] = None):
        self.detector = str(detector)
        self.window_key = window_key
        self.detail = dict(detail or {})
        loc = f" [{window_key}]" if window_key else ""
        super().__init__(f"{self.detector}{loc}: {message}")


def require(ok: Any, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


# ---------------------------------------------------------------------------
# Hashes / canonical encodings
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_int32(array: Any) -> str:
    a = np.ascontiguousarray(array, dtype="<i4")
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def sha256_int64(array: Any) -> str:
    a = np.ascontiguousarray(array, dtype="<i8")
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def rng_digest(state: Optional[torch.Tensor] = None) -> str:
    s = torch.get_rng_state() if state is None else state
    arr = np.asarray(s.detach().cpu().numpy(), dtype=np.uint8)
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


def canonical_keys(keys: Sequence[Any]) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for k in keys:
        if not isinstance(k, (tuple, list)) or len(k) != 2:
            raise InputBindingError("supervision_keys", f"malformed flow key {k!r}")
        out.append((str(k[0]), int(k[1])))
    return out


def keys_digest(keys: Sequence[Any]) -> str:
    h = hashlib.sha256()
    for session, record in canonical_keys(keys):
        h.update(session.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(int(record)).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _np(x: Any) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# ---------------------------------------------------------------------------
# Historical model factories + post-base CPU RNG state
# ---------------------------------------------------------------------------
def build_historical_base(arch: str, seed: int = 42, flow_dim: int = 99) -> Tuple[nn.Module, torch.Tensor]:
    """Build G1/G1_no_graph with the historical factory and keep its post-build RNG.

    The historical G1 factory (122D) and the independent no-graph factory both
    leave the global CPU RNG at the state after base construction.  That state
    is the starting point for any subsequent training randomness (dropout).
    """
    seed = int(seed)
    flow_dim = int(flow_dim)
    if arch == "G1":
        base = m4b_arch.build_model_for_architecture("G1", flow_dim, seed)
    elif arch == "G1_no_graph":
        base = nograph.build_model(flow_dim=flow_dim, seed=seed)
    else:
        raise RuntimeError(f"unsupported historical base architecture {arch!r}")
    state = torch.get_rng_state().clone()
    require(type(base).__name__ == "G1Model", "base is not G1Model")
    require(getattr(base, "architecture", None) == arch, "base architecture identity")
    require(getattr(base, "graph_branch", None) is (arch == "G1"), "base graph_branch identity")
    return base, state


def build_sequence_model(kind: str, seed: int = 42, flow_dim: int = 99) -> gs.SequenceG1:
    """Build T/S/U with unchanged architecture and a restored post-base CPU RNG.

    The base is constructed by the historical factory.  GRU and projection are
    initialized inside a separate forked RNG with seed 200000+seed.  After the
    fork the *post-base* RNG state is explicitly restored, so training randomness
    starts where the corresponding G1/G1_no_graph baseline starts.
    """
    require(kind in ("T", "S", "U"), f"unknown sequence arm {kind!r}")
    arch = "G1_no_graph" if kind == "U" else "G1"
    base, post_state = build_historical_base(arch, seed=seed, flow_dim=flow_dim)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEQUENCE_SEED_OFFSET + int(seed))
        gru = nn.GRU(input_size=1, hidden_size=gs.GRU_HIDDEN, bias=True,
                     batch_first=True, dropout=0.0, num_layers=1, bidirectional=False)
        proj = nn.Linear(gs.GRU_HIDDEN, gs.PROJ_DIM, bias=False)
    # fork_rng restores the pre-fork state, which is the post-base state.  Make
    # the intended state explicit and check it before returning the model.
    torch.set_rng_state(post_state)
    require(torch.equal(torch.get_rng_state(), post_state), "post-base CPU RNG state not restored")
    model = gs.SequenceG1(base, gru, proj, sort_history=(kind == "S"), graph_enabled=(kind != "U"))
    model.architecture = arch
    model.arm = kind
    model.sequence_len = SEQUENCE_LEN
    model.post_base_rng_state = post_state.clone()
    model.post_base_cpu_rng_sha256 = rng_digest(post_state)
    return model


# ---------------------------------------------------------------------------
# History value validation and source-host mapping from the actual view
# ---------------------------------------------------------------------------
def validate_history_values(raw: Any, expected_sha256: str, expected_hosts: int, *,
                            window_key: Optional[str] = None) -> Tuple[np.ndarray, str]:
    """Reject non-finite, non-integer, negative or int32-out-of-range counts
    BEFORE any conversion; then hash little-endian int32 C-order bytes."""
    arr = np.asarray(raw)
    if arr.ndim != 2 or arr.shape[1] != SEQUENCE_LEN:
        raise InputBindingError("history_shape", f"expected shape [H,{SEQUENCE_LEN}], got {arr.shape}",
                                window_key=window_key)
    if int(arr.shape[0]) != int(expected_hosts):
        raise InputBindingError("history_shape", f"expected {expected_hosts} rows, got {arr.shape[0]}",
                                window_key=window_key)
    kind = arr.dtype.kind
    if kind not in "iuf":
        raise InputBindingError("history_values", f"unsupported count dtype {arr.dtype}",
                                window_key=window_key)
    if kind == "f":
        if not bool(np.isfinite(arr).all()):
            raise InputBindingError("history_values", "non-finite history count",
                                    window_key=window_key)
        if not bool(np.equal(arr, np.trunc(arr)).all()):
            raise InputBindingError("history_values", "non-integer history count",
                                    window_key=window_key)
    if arr.size:
        lo = arr.min()
        hi = arr.max()
        if bool(lo < 0):
            raise InputBindingError("history_values", f"negative history count {lo}",
                                    window_key=window_key)
        if bool(hi > INT32_MAX):
            raise InputBindingError("history_values", f"history count out of int32 range: {hi}",
                                    window_key=window_key)
    # Conversion happens only after all value checks above.
    arr_i = np.ascontiguousarray(arr, dtype="<i4")
    sha = hashlib.sha256(arr_i.tobytes(order="C")).hexdigest()
    if sha != expected_sha256:
        raise InputBindingError("history_counts_sha", "history count fingerprint mismatch",
                                window_key=window_key,
                                detail={"expected": expected_sha256, "actual": sha})
    return arr_i, sha


def derive_flow_history_mapping(view: Mapping[str, Any], expected: Mapping[str, Any], *,
                                 window_key: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Derive per-flow local/global history rows from the actual model view.

    In the G1 view, ``edge_index_dict[('flow','to','host')]`` stores all source
    host edges first (one per flow, flow ids 0..N-1) and destination edges
    second.  Source host node ids are sorted in the same string order as the
    stable source-host keys, so their rank is the local history row (0-based).
    """
    w = window_key or str(view.get("window_key"))
    try:
        x = view["x_dict"]
        e = view["edge_index_dict"][("flow", "to", "host")]
    except Exception as exc:
        raise InputBindingError("flow_host_mapping", f"missing host tensors: {exc}", window_key=w)
    if not torch.is_tensor(e):
        e = torch.as_tensor(e)
    n_flow = int(x["flow"].shape[0])
    if tuple(e.shape) != (2, 2 * n_flow):
        raise InputBindingError("flow_host_mapping",
                                f"flow->host shape {tuple(e.shape)} != (2,{2 * n_flow})", window_key=w)
    arr = e.detach().cpu().numpy().astype(np.int64, copy=False)
    expected_flow_ids = np.arange(n_flow, dtype=np.int64)
    if not (np.array_equal(arr[0, :n_flow], expected_flow_ids)
            and np.array_equal(arr[0, n_flow:], expected_flow_ids)):
        raise InputBindingError("flow_host_mapping",
                                "flow->host edge convention changed (source/destination halves)", window_key=w)
    src_nodes = arr[1, :n_flow]
    n_host_nodes = int(x["host"].shape[0])
    if src_nodes.size and (int(src_nodes.min()) < 0 or int(src_nodes.max()) >= n_host_nodes):
        raise InputBindingError("flow_host_mapping", "source host node index out of range", window_key=w)
    uniq = np.unique(src_nodes)
    hosts = int(expected["hosts"])
    if len(uniq) != hosts:
        raise InputBindingError("flow_host_mapping",
                                f"source host count {len(uniq)} != expected {hosts}", window_key=w)
    local = np.searchsorted(uniq, src_nodes).astype(np.int64)
    local_i = np.ascontiguousarray(local, dtype="<i4")
    first_row = int(expected["first_row"])
    global_i = first_row + local_i.astype(np.int64)
    if int(global_i.min()) < 0 or int(global_i.max()) > INT32_MAX:
        raise InputBindingError("flow_host_mapping", "global history row out of int32 range", window_key=w)
    global_i = np.ascontiguousarray(global_i, dtype="<i4")
    if sha256_int32(local_i) != expected["local_sha256"]:
        raise InputBindingError("flow_host_mapping", "local history row fingerprint mismatch",
                                window_key=w,
                                detail={"expected_local": expected["local_sha256"],
                                        "actual_local": sha256_int32(local_i),
                                        "expected_global": expected["global_sha256"],
                                        "actual_global": sha256_int32(global_i)})
    if sha256_int32(global_i) != expected["global_sha256"]:
        raise InputBindingError("flow_host_mapping", "global history row fingerprint mismatch",
                                window_key=w,
                                detail={"expected_global": expected["global_sha256"],
                                        "actual_global": sha256_int32(global_i)})
    return local_i, global_i


# ---------------------------------------------------------------------------
# Forward-order binding and per-window input binding
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ForwardOrder:
    fold: str
    split: str
    target_orders: Tuple[int, ...]
    windows: Tuple[str, ...]

    def check_meta(self) -> None:
        require(len(self.target_orders) == len(self.windows), "forward order metadata length")
        require(len(set(self.windows)) == len(self.windows), "duplicate windows in forward order")
        require(all(self.target_orders[i] < self.target_orders[i + 1]
                    for i in range(len(self.target_orders) - 1)),
                "forward order target_order not strictly increasing")

    @property
    def window_to_index(self) -> Dict[str, int]:
        return {w: i for i, w in enumerate(self.windows)}


@dataclass
class WindowBinding:
    fold: str
    split: str
    window_key: str
    target_order: int
    order_index: int
    view: Mapping[str, Any]
    item: Mapping[str, Any]
    history_raw: np.ndarray
    local_index: np.ndarray
    global_index: np.ndarray
    sup_idx: np.ndarray
    expected: Mapping[str, Any]
    expected_components: Optional[Mapping[str, str]]
    oof_keys_sha256: str
    oof_y_sha256: str
    oof_fold: str


def check_binding(binding: WindowBinding, *, finite_check: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Final binding check; returns (validated int32 history, local index).

    The order of checks is intentional: count tampering, host-mapping changes,
    supervision-slice changes, item/keys/labels, tensor digests and finally
    finite/range checks each have a distinct rejection reason.
    """
    w = binding.window_key
    e = binding.expected
    view = binding.view
    item = binding.item

    def fail(detector: str, message: str, detail: Optional[Mapping[str, Any]] = None) -> None:
        raise InputBindingError(detector, message, window_key=w, detail=detail)

    if str(view.get("window_key")) != w or str(item.get("window_key")) != w:
        fail("window_key", "view/item window key differs from binding")
    if int(view.get("target_order", -1)) != int(binding.target_order) or int(item.get("target_order", -1)) != int(binding.target_order):
        fail("target_order", "view/item target_order differs from binding")
    x = view.get("x_dict")
    edges = view.get("edge_index_dict")
    if not isinstance(x, Mapping) or not isinstance(edges, Mapping):
        fail("actual_view_tensors", "view lacks x_dict/edge_index_dict mappings")
    if item.get("x_dict") is not x or item.get("edge_index_dict") is not edges:
        fail("item_view_binding", "item tensors are not the actual verified view tensors")
    n_flow = int(x["flow"].shape[0])
    if n_flow != int(e["nodes"]):
        fail("nodes", f"node count {n_flow} != expected {e['nodes']}")
    if int(np.asarray(_np(view["supervised"]), dtype=bool).sum()) != int(e["supervised"]):
        fail("supervised_slice", "view supervised count differs from expected")

    # 1) history counts actually about to be used (no conversion before checks)
    arr, _ = validate_history_values(binding.history_raw, str(e["counts_sha256"]),
                                     int(e["hosts"]), window_key=w)
    # 2) host ownership -> local/global history rows, derived from actual view
    local, global_i = derive_flow_history_mapping(view, e, window_key=w)
    if not np.array_equal(np.asarray(binding.local_index, dtype=np.int64), local.astype(np.int64)):
        fail("flow_host_mapping", "binding local index differs from actual view mapping")
    if not np.array_equal(np.asarray(binding.global_index, dtype=np.int64), global_i.astype(np.int64)):
        fail("flow_host_mapping", "binding global index differs from actual view mapping")
    # 3) supervision slice from actual view, then item slice/keys/labels
    sup = np.flatnonzero(np.asarray(_np(view["supervised"]), dtype=bool))
    if len(sup) != int(e["supervised"]) or sha256_int32(sup) != e["sup_idx_sha256"]:
        fail("supervised_slice", "view supervised slice differs from expected sup_idx",
             {"expected": e["sup_idx_sha256"], "actual": sha256_int32(sup)})
    if not np.array_equal(np.asarray(binding.sup_idx, dtype=np.int64), sup.astype(np.int64)):
        fail("supervised_slice", "binding sup_idx differs from actual view")
    item_sup = np.asarray(_np(item["sup_idx"]), dtype=np.int64)
    if not np.array_equal(item_sup, sup.astype(np.int64)):
        fail("item_supervised_slice", "item sup_idx differs from actual view slice")
    view_y = np.asarray(_np(view["y"]), dtype=np.int64)
    item_y = np.asarray(_np(item["y"]), dtype=np.int64)
    if not np.array_equal(item_y, view_y[sup]):
        fail("item_labels", "item labels differ from view supervised labels")
    if sha256_int64(item_y) != binding.oof_y_sha256:
        fail("supervision_keys", "item labels differ from OOF label slice")
    if keys_digest(item["keys"]) != binding.oof_keys_sha256:
        fail("supervision_keys", "item keys differ from OOF key slice")
    view_keys = [view["flow_keys"][int(i)] for i in sup]
    if keys_digest(view_keys) != binding.oof_keys_sha256:
        fail("supervision_keys", "view keys differ from OOF key slice")
    if keys_digest(item["keys"]) != keys_digest(view_keys):
        fail("supervision_keys", "item keys differ from view slice")
    for field in ("activity", "batch"):
        if field in view and field in item:
            vv = np.asarray(_np(view[field]), dtype=np.int64)[sup]
            ii = np.asarray(_np(item[field]), dtype=np.int64)
            if not np.array_equal(vv, ii):
                fail("item_fields", f"item {field} differs from view slice")
    if int(item.get("n_sup", -1)) != len(sup) or int(item.get("n_total", -1)) != n_flow:
        fail("item_fields", "item supervision counts differ from actual view")

    # 4) actual view tensor digests against the frozen bound components
    if binding.expected_components is not None:
        cur = adapter.view_components(view)
        exp = binding.expected_components
        diffs = {k: {"expected": exp.get(k), "actual": cur.get(k)}
                 for k in sorted(set(exp) | set(cur)) if exp.get(k) != cur.get(k)}
        if diffs:
            fail("actual_view_tensors", "actual view tensor digests differ from bound", diffs)

    # 5) finite/range checks on the tensors that are actually handed to the model
    if finite_check:
        for name, value in x.items():
            if torch.is_tensor(value) and value.is_floating_point() and not bool(torch.isfinite(value).all()):
                fail("actual_view_tensors", f"non-finite x_dict[{name}]")
        node_counts = {"flow": n_flow, "host": int(x["host"].shape[0]), "service": int(x["service"].shape[0])}
        for rel, edge in edges.items():
            if not torch.is_tensor(edge) or edge.dtype not in (torch.int64, torch.int32):
                fail("actual_view_tensors", f"bad edge tensor {rel!r}")
            if tuple(edge.shape)[0] != 2:
                fail("actual_view_tensors", f"bad edge shape {rel!r}: {tuple(edge.shape)}")
            if edge.numel():
                for row, node_type in ((0, rel[0]), (1, rel[2])):
                    vals = edge[row]
                    if int(vals.min()) < 0 or int(vals.max()) >= node_counts.get(node_type, 0):
                        fail("actual_view_tensors", f"edge node index out of range in {rel!r}")
    return arr, local


def build_window_binding(view: Mapping[str, Any], item: Mapping[str, Any], raw_full: np.ndarray,
                         expected: Mapping[str, Any], *, fold: str, split: str,
                         expected_components: Optional[Mapping[str, str]],
                         expected_keys_sha256: str, expected_y_sha256: str,
                         oof_fold: str, target_order: int, order_index: int,
                         finite_check: bool = True) -> WindowBinding:
    """Bind one actual view/item pair to the reference and validate it."""
    w = str(view.get("window_key"))
    if w != str(expected.get("window_key", w)):
        raise InputBindingError("window_key", "view window key differs from reference", window_key=w)
    if int(view.get("target_order", -1)) != int(target_order):
        raise InputBindingError("target_order", "view target_order differs from bound order",
                                window_key=w, detail={"expected": int(target_order),
                                                      "actual": int(view.get("target_order", -1))})
    arr, _ = validate_history_values(raw_full, str(expected["counts_sha256"]),
                                     int(expected["hosts"]), window_key=w)
    local, global_i = derive_flow_history_mapping(view, expected, window_key=w)
    sup = np.flatnonzero(np.asarray(_np(view["supervised"]), dtype=bool))
    binding = WindowBinding(
        fold=str(fold), split=str(split), window_key=w, target_order=int(target_order),
        order_index=int(order_index), view=view, item=item,
        history_raw=arr, local_index=local, global_index=global_i, sup_idx=sup.astype(np.int64),
        expected=expected, expected_components=expected_components,
        oof_keys_sha256=str(expected_keys_sha256), oof_y_sha256=str(expected_y_sha256),
        oof_fold=str(oof_fold),
    )
    check_binding(binding, finite_check=finite_check)
    return binding


def _validate_order(items: Sequence[Mapping[str, Any]], bindings: Sequence[WindowBinding],
                    order: ForwardOrder, *, complete: bool) -> List[int]:
    order.check_meta()
    if len(items) != len(bindings):
        raise InputBindingError("forward_order", "items/bindings length mismatch")
    if complete and len(items) != len(order.target_orders):
        raise InputBindingError("forward_order",
                                f"complete batch length {len(items)} != {len(order.target_orders)}")
    mapping = order.window_to_index
    indices: List[int] = []
    for i, (item, binding) in enumerate(zip(items, bindings)):
        if item is not binding.item:
            raise InputBindingError("forward_order", "item is not the bound actual item",
                                    window_key=binding.window_key)
        w = str(item.get("window_key"))
        if w != binding.window_key:
            raise InputBindingError("forward_order", "item window differs from binding",
                                    window_key=w)
        idx = mapping.get(w)
        if idx is None:
            raise InputBindingError("forward_order", "window not present in expected forward order",
                                    window_key=w)
        if complete and idx != i:
            raise InputBindingError("forward_order",
                                    f"complete order mismatch at position {i}: {w} belongs at {idx}",
                                    window_key=w, detail={"expected_index": idx, "actual_index": i})
        expected_order = int(order.target_orders[idx])
        if int(item.get("target_order", -1)) != expected_order or int(binding.target_order) != expected_order:
            raise InputBindingError("forward_order", "target_order differs from bound forward order",
                                    window_key=w, detail={"expected": expected_order,
                                                          "item": int(item.get("target_order", -1)),
                                                          "binding": int(binding.target_order)})
        if indices and idx <= indices[-1]:
            raise InputBindingError("forward_order",
                                    f"actual forward order inverted: {bindings[i - 1].window_key} then {w}",
                                    window_key=w, detail={"previous_index": indices[-1], "actual_index": idx})
        indices.append(idx)
    return indices


def validate_forward_order(items: Sequence[Mapping[str, Any]], bindings: Sequence[WindowBinding],
                           order: ForwardOrder, *, complete: bool = False) -> List[int]:
    return _validate_order(items, bindings, order, complete=complete)


def validate_forward_batch(items: Sequence[Mapping[str, Any]], bindings: Sequence[WindowBinding],
                           order: ForwardOrder, *, complete: bool = False,
                           finite_check: bool = True) -> List[Tuple[np.ndarray, np.ndarray, WindowBinding]]:
    """Validate order and every binding BEFORE any model forward call."""
    validate_forward_order(items, bindings, order, complete=complete)
    prepared: List[Tuple[np.ndarray, np.ndarray, WindowBinding]] = []
    for binding in bindings:
        arr, local = check_binding(binding, finite_check=finite_check)
        prepared.append((arr, local, binding))
    return prepared


# ---------------------------------------------------------------------------
# Model call counters and actual forward execution
# ---------------------------------------------------------------------------
class ForwardCallCounter:
    """Count every call into a SequenceG1/T or S/U model (including negatives)."""

    def __init__(self, models: Mapping[str, nn.Module]):
        self.counts: Dict[str, int] = {k: 0 for k in models}
        self._handles = []
        for name, model in models.items():
            self._handles.append(model.register_forward_hook(
                lambda m, i, o, k=name: self.counts.__setitem__(k, self.counts.get(k, 0) + 1)))

    def reset(self) -> None:
        for k in self.counts:
            self.counts[k] = 0

    def total(self) -> int:
        return int(sum(self.counts.values()))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def forward_sequence(models_by_arm: Mapping[str, nn.Module],
                     items: Sequence[Mapping[str, Any]],
                     bindings: Sequence[WindowBinding], order: ForwardOrder, *,
                     complete: bool = False, return_logits: bool = False,
                     call_counter: Optional[ForwardCallCounter] = None,
                     finite_check: bool = True) -> Dict[str, Any]:
    """Validate the actual batch, then run the actual models (inference only).

    All validation (order, history matrix, mapping, supervision slice, labels,
    keys, tensor digests) completes before the first model call.  The same
    model-ready history tensor is handed to T, S and U; S sorts a local copy
    inside its own branch.  This function never touches the RNG and never calls
    an optimizer.
    """
    prepared = validate_forward_batch(items, bindings, order, complete=complete,
                                      finite_check=finite_check)
    model_inputs: List[Tuple[torch.Tensor, torch.Tensor, WindowBinding]] = []
    for arr, local, binding in prepared:
        hist = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        idx = torch.from_numpy(np.ascontiguousarray(local, dtype=np.int64))
        model_inputs.append((hist, idx, binding))

    result: Dict[str, Any] = {
        "windows": [b.window_key for b in bindings],
        "n_calls": len(model_inputs),
        "shared_history_tensor_for_all_arms": True,
        "training_runs": 0, "optimizer_step_calls": 0,
        "arms": {}, "logits": {},
    }
    for arm, model in models_by_arm.items():
        model.eval()
        counter = gs.GraphCallCounter(model.base)
        rows: List[Dict[str, Any]] = []
        try:
            with torch.no_grad():
                for hist, idx, binding in model_inputs:
                    item = binding.item
                    logits = model(item["x_dict"], item["edge_index_dict"], hist, idx)
                    n_node = int(item["x_dict"]["flow"].shape[0])
                    shape_ok = tuple(logits.shape) == (n_node, 5)
                    finite_ok = bool(torch.isfinite(logits).all())
                    if not shape_ok or not finite_ok:
                        raise InputBindingError(
                            "model_output", f"{arm} output shape/finite check failed",
                            window_key=binding.window_key,
                            detail={"shape": list(logits.shape), "n_node": n_node,
                                    "all_finite": finite_ok})
                    rows.append({"window_key": binding.window_key, "fold": binding.fold,
                                 "split": binding.split, "shape": [int(x) for x in logits.shape],
                                 "all_finite": finite_ok})
                    if return_logits:
                        result["logits"][(binding.window_key, arm)] = logits.detach().cpu().clone()
        finally:
            call_counts = gs.graph_call_counts(counter)
            counter.detach()
        if arm == "U":
            if call_counts:
                raise InputBindingError("graph_call_contract", f"U called graph modules: {call_counts}")
        else:
            expected_proj = len(model_inputs)
            if int(call_counts.get("graph_proj", 0)) != expected_proj:
                raise InputBindingError("graph_call_contract",
                                        f"{arm} graph_proj calls {call_counts.get('graph_proj', 0)} != {expected_proj}")
        result["arms"][arm] = {
            "call_count": len(rows), "graph_call_counts": call_counts,
            "graph_enabled": arm != "U", "windows": rows,
        }
    if call_counter is not None:
        result["call_counter_total"] = call_counter.total()
    return result


def clone_window_binding(binding: WindowBinding) -> WindowBinding:
    """Deep-copy a bound view/item/history for temporary fault-injection only."""
    view_copy = copy.deepcopy(binding.view)
    item_copy = trainer._prepare_items([view_copy], "gat")[0]
    return WindowBinding(
        fold=binding.fold, split=binding.split, window_key=binding.window_key,
        target_order=binding.target_order, order_index=binding.order_index,
        view=view_copy, item=item_copy, history_raw=binding.history_raw.copy(),
        local_index=binding.local_index.copy(), global_index=binding.global_index.copy(),
        sup_idx=binding.sup_idx.copy(), expected=binding.expected,
        expected_components=binding.expected_components,
        oof_keys_sha256=binding.oof_keys_sha256, oof_y_sha256=binding.oof_y_sha256,
        oof_fold=binding.oof_fold,
    )


__all__ = [
    "SEQUENCE_LEN", "SEQUENCE_SEED_OFFSET", "INT32_MAX",
    "EXPECTED_POST_BASE_CPU_RNG_SHA256_SEED42", "EXPECTED_BOUND_SHA256",
    "EXPECTED_AUDIT129_CHECKSUMS_SHA256", "EXPECTED_AUDIT129_JSON_SHA256",
    "EXPECTED_AUDIT129_EXPECTED_PY_SHA256", "EXPECTED_REFERENCE_JSON_SHA256",
    "EXPECTED_FREEZE_JSON_SHA256",
    "InputBindingError", "sha256_file", "sha256_int32", "sha256_int64", "rng_digest",
    "canonical_keys", "keys_digest", "build_historical_base", "build_sequence_model",
    "validate_history_values", "derive_flow_history_mapping", "ForwardOrder",
    "WindowBinding", "check_binding", "build_window_binding", "validate_forward_order",
    "validate_forward_batch", "ForwardCallCounter", "forward_sequence",
    "clone_window_binding",
]
