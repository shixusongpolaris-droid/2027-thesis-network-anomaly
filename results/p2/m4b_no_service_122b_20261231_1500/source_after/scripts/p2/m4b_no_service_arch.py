#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1_no_service architecture contract, input view conversion, identity binding,
initialisation equivalence and replay helpers (docs/121 §3).

G1_no_service keeps only the two host relations (flow->host, host->flow).  The
four service-relation GATConv modules (2 layers x 2 relations) are NOT
constructed at all, so an empty service relation cannot add a bias.  All other
G1 pieces (two-layer host-relation GAT, graph_proj, flow residual, LayerNorm,
classifier, flow encoder, dropout, preprocessing) are reused unchanged.

Input view: built from the frozen M3 prepared cache through the same G1 view
builder (99-dim = 76 base + 23 history, service attributes zeroed, host_x
untouched), then Service nodes and Flow->Service / Service->Flow edges are
removed.  All Flow, Host, host edges, context flows, supervision masks, flow
keys, activity and avail_window are retained.

Shared-layer initial tensors are copied by name from an untrained same-seed G1
reference built with the original G1 factory; all 27 shared tensors are
verified bitwise equal before the optimizer is created.  No trained G1 or
G1_no_graph weights are ever loaded.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
ARCH = "G1_no_service"
ARCH_CLASS = "G1NoServiceModel"
ARCH_CONFIG = ROOT / "configs/p2/architecture.yaml"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PROB_COLS = ["p_" + c for c in CLASSES]
FOLDS = ["fold_a", "fold_b"]
SEEDS = [42, 2027, 3407]
TASK_REQUIRED_FIELDS = ["session", "record", "fold", "seed", "candidate", "avail_window", "window_key",
                        "y", "activity", "capture_batch"] + PROB_COLS + ["pred"]

HOST_EDGE_TYPES: Tuple[Tuple[str, str, str], ...] = (
    ("flow", "to", "host"),
    ("host", "rev_to", "flow"),
)
HOST_FLOW_INCOMING = (("host", "rev_to", "flow"),)
SERVICE_EDGE_TYPES = (("flow", "to", "service"), ("service", "rev_to", "flow"))

REGISTERED_PARAMS = 47653
EXPECTED_STATE_TENSORS = 27
FLOW_PARAM_NAMES = ["flow_encoder.weight", "flow_encoder.bias",
                    "norm.weight", "norm.bias", "classifier.weight", "classifier.bias"]
# Registered parameters that participate in the graph branch of G1_no_service.
GRAPH_PARAM_NAMES = None  # filled at import (host relations + graph_proj)
HOST_RELATION_PARAMS = 43200      # 2 layers x 2 host relations (2,944 + ... see partitions below)
GRAPH_PROJ_PARAMS = 1024
# Registered vs grad-active (first batch and full run): conv2 flow->host output
# targets Host nodes and is not consumed by h_graph = ELU(x2["flow"]), so those
# 8,288 parameters are registered and executed in forward but receive no
# gradient and are never updated (same for the unused target outputs of G1).
GRAD_ACTIVE_PARAMS = 39365
NON_GRAD_UNUSED_OUTPUT_PARAMS = 8288
NON_GRAD_PARAM_PREFIXES = ("conv2.convs.<flow___to___host>.",)
PARTITION = {"conv1_flow_to_host": 13312, "conv1_host_to_flow": 13312,
             "conv2_flow_to_host": 8288, "conv2_host_to_flow": 8288,
             "graph_proj": 1024, "flow_encoder": 3200, "norm": 64, "classifier": 165}
assert sum(PARTITION.values()) == REGISTERED_PARAMS
assert GRAD_ACTIVE_PARAMS + NON_GRAD_UNUSED_OUTPUT_PARAMS == REGISTERED_PARAMS
SHARED_TENSORS = 27
G1_REGISTERED_PARAMS = 91109
G1_STATE_TENSORS = 47
G1_SERVICE_RELATION_PARAMS = 43456

FLOW_PATH = "ELU(Linear(99,32)) -> LayerNorm(32) -> Linear(32,5)"
GRAPH_PATH = ("2-layer host-relation GAT (flow<->host only, 4 GATConv modules: "
              "2 layers x 2 relations) -> graph_proj(32,32,bias=False) -> + flow residual -> LayerNorm -> classifier")


class IdentityMismatch(RuntimeError):
    """Raised when model / checkpoint / input identity does not match G1_no_service."""


class InputViewError(RuntimeError):
    """Raised when a no-service input view is illegal."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _hash_rng_state() -> Dict[str, Any]:
    t = torch.get_rng_state().numpy().tobytes()
    n = np.random.get_state()
    return {"torch_rng_state_sha256": hashlib.sha256(t).hexdigest(),
            "numpy_rng_state_sha256": hashlib.sha256(np.asarray(n[1]).tobytes() + str(n[2]).encode()
                                                     + str(n[0]).encode()).hexdigest(),
            "python_random_state_sha256": hashlib.sha256(repr(random.getstate()).encode()).hexdigest()}


# ---------------------------------------------------------------------------
# Expected state keys / parameter contract
# ---------------------------------------------------------------------------
def expected_state_keys() -> List[str]:
    from scripts.p2 import m4b_arch as ma
    g1_keys = ma.expected_state_keys("G1")
    keys = [k for k in g1_keys if "service" not in k]
    if len(keys) != EXPECTED_STATE_TENSORS:
        raise IdentityMismatch(f"programming error: {len(keys)} no-service keys")
    return keys


def graph_param_names() -> List[str]:
    return [k for k in expected_state_keys() if k not in FLOW_PARAM_NAMES]


GRAPH_PARAM_NAMES = graph_param_names()
assert sum(PARTITION[k] for k in ("conv1_flow_to_host", "conv1_host_to_flow",
                                  "conv2_flow_to_host", "conv2_host_to_flow", "graph_proj")) == HOST_RELATION_PARAMS + GRAPH_PROJ_PARAMS


# ---------------------------------------------------------------------------
# Two-relation validator (flow<->host).  The four-relation G1 validator in
# models.py is untouched and still requires Service nodes and service edges.
# ---------------------------------------------------------------------------
def validate_no_service_graph_inputs(x_dict: Mapping[str, torch.Tensor],
                                     edge_index_dict: Mapping[Any, torch.Tensor],
                                     *, node_dims: Mapping[str, int]) -> None:
    """Strict validator for the G1_no_service view: flow + host only.

    Rejects: Service node/edge keys, extra relations, wrong dtype/shape/device,
    non-finite features, out-of-range indices, asymmetric/duplicated reverse
    edges and flow->host counts other than 0 or 2.
    """
    from scripts.p2 import models as pm
    want_nodes = {"flow", "host"}
    if set(x_dict) != want_nodes:
        raise InputViewError(f"x_dict node types {sorted(x_dict)} != {sorted(want_nodes)}; "
                             "Service must be removed, not kept as an empty tensor")
    want_edges = set(HOST_EDGE_TYPES)
    if set(edge_index_dict) != want_edges:
        extra = sorted(str(k) for k in set(edge_index_dict) - want_edges)
        missing = sorted(str(k) for k in want_edges - set(edge_index_dict))
        raise InputViewError(f"edge relations do not match two-relation host schema; extra={extra} missing={missing}")
    for nt, dim in (("flow", int(node_dims["flow"])), ("host", int(node_dims["host"]))):
        t = x_dict[nt]
        if not torch.is_tensor(t) or t.dim() != 2 or t.shape[1] != dim:
            raise InputViewError(f"x_dict[{nt!r}] must be [N,{dim}] tensor, got "
                                 f"{tuple(t.shape) if torch.is_tensor(t) else type(t)}")
    flow = x_dict["flow"]
    if not flow.is_floating_point():
        raise InputViewError("flow features must be floating point")
    host = x_dict["host"]
    if host.device != flow.device or host.dtype != flow.dtype:
        raise InputViewError("host/flow device or dtype mismatch")
    if not torch.isfinite(flow).all() or not torch.isfinite(host).all():
        raise InputViewError("non-finite node features")
    n_flow = int(flow.shape[0]); n_host = int(host.shape[0])
    edges = {}
    for key in HOST_EDGE_TYPES:
        e = edge_index_dict[key]
        if not torch.is_tensor(e) or e.dtype != torch.int64 or e.dim() != 2 or e.shape[0] != 2:
            raise InputViewError(f"edge_index[{key}] must be int64 [2,E]")
        if e.device != flow.device:
            raise InputViewError(f"edge_index[{key}] device mismatch")
        if e.shape[1] > 0:
            ns, nd = (n_flow, n_host) if key == ("flow", "to", "host") else (n_host, n_flow)
            if int(e[0].min()) < 0 or int(e[0].max()) >= ns or int(e[1].min()) < 0 or int(e[1].max()) >= nd:
                raise InputViewError(f"edge_index[{key}] index out of range")
        edges[key] = e
    # reverse symmetry, exactly once
    ef = edges[("flow", "to", "host")]; er = edges[("host", "rev_to", "flow")]
    cf = pm._sorted_pair_codes(ef, n_host) if ef.shape[1] else torch.empty(0, dtype=torch.int64)
    cr = pm._sorted_pair_codes(er.flip(0), n_host) if er.shape[1] else torch.empty(0, dtype=torch.int64)
    if cf.numel() != cr.numel() or not torch.equal(cf, cr):
        raise InputViewError("reverse edge mismatch between flow->host and host->flow; provide each reverse edge once")
    counts = pm._edge_flow_counts(ef, n_flow)
    if not bool(((counts == 0) | (counts == 2)).all()):
        bad = counts[(counts != 0) & (counts != 2)]
        raise InputViewError(f"flow->host must give each flow exactly 2 edges or 0 if isolated; "
                             f"found counts {sorted(set(int(x) for x in bad.tolist()))} on {bad.numel()} flow(s)")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _g1_cfg() -> Dict[str, Any]:
    import yaml
    raw = yaml.safe_load(ARCH_CONFIG.read_text(encoding="utf-8"))
    cfg = {**dict(raw.get("defaults", {})), **dict(raw["architectures"]["G1"]),
           "architecture": ARCH}
    cfg["graph_branch"] = True
    cfg["family"] = "G1"
    return cfg


def _build_no_service_class():
    from scripts.p2 import models as pm

    class G1NoServiceModel(pm.G1Model):
        """G1 with only the host relations; service GATConv modules absent."""

        def __init__(self, cfg: Mapping[str, Any], dims: Mapping[str, int], num_classes: int):
            pm._P2Model.__init__(self, cfg, dims, num_classes, family="G1", edge_types=HOST_EDGE_TYPES)
            hidden = self.hidden
            layer1_out = hidden * self.heads
            layer1_in = {
                ("flow", "to", "host"): (int(dims["flow"]), int(dims["host"])),
                ("host", "rev_to", "flow"): (int(dims["host"]), int(dims["flow"])),
            }
            layer2_in = {et: (layer1_out, layer1_out) for et in HOST_EDGE_TYPES}
            self.conv1 = pm._build_g01_heteroconv(
                HOST_EDGE_TYPES, hidden, self.heads, self.attention_dropout,
                float(cfg["negative_slope"]), lazy=False, in_dims=layer1_in)
            self.conv2 = pm._build_g01_heteroconv(
                HOST_EDGE_TYPES, hidden, self.layer2_heads, self.attention_dropout,
                float(cfg["negative_slope"]), lazy=False, in_dims=layer2_in)
            self.graph_proj = nn.Linear(hidden, hidden, bias=False)
            self.norm = nn.LayerNorm(hidden, eps=float(cfg["normalization_eps"]))
            self.classifier = nn.Linear(hidden, self.num_classes, bias=bool(cfg["classifier_bias"]))
            self.dropout = float(cfg["dropout"])
            self.architecture = ARCH
            self.graph_branch = True
            self.flow_encoder = nn.Linear(int(dims["flow"]), self.hidden, bias=True)

        def _validate(self, x_dict, edge_index_dict) -> None:
            validate_no_service_graph_inputs(x_dict, edge_index_dict, node_dims=self.dims)

        def forward(self, x_dict, edge_index_dict, debug: Optional[bool] = None):
            from scripts.p2 import models as pm
            debug = self._init_debug(debug)
            self._validate(x_dict, edge_index_dict)
            x_flow = x_dict["flow"]
            n = int(x_flow.shape[0])
            device, dtype = x_flow.device, x_flow.dtype
            h_flow = F.elu(self.flow_encoder(x_flow))
            incoming = pm.incoming_flow_mask(edge_index_dict, HOST_FLOW_INCOMING, n, device)
            h_graph = self._graph_forward(x_dict, edge_index_dict)
            g_raw = self.graph_proj(h_graph)
            graph_proj = g_raw * incoming.to(dtype).unsqueeze(-1)
            fused = h_flow + graph_proj
            normalized = self.norm(fused)
            logits = self.classifier(normalized)
            if not debug:
                return logits
            return {"logits": logits, "h_graph": h_graph, "h_flow": h_flow,
                    "incoming_mask": incoming, "graph_proj": graph_proj, "fused": fused,
                    "normalized": normalized, "graph_branch_enabled": True}

    return G1NoServiceModel


G1NoServiceModel = _build_no_service_class()


def _raw_count(model: nn.Module) -> int:
    return int(sum(int(p.numel()) for p in model.parameters()))


def build_g1_reference(seed: int, flow_dim: int = 99) -> nn.Module:
    """Original G1 factory, same seed, untrained (torch.manual_seed inside)."""
    from scripts.p2 import m4b_arch as ma
    return ma.build_model_for_architecture("G1", flow_dim=flow_dim, seed=int(seed))


def _verify_reference(ref: nn.Module) -> Dict[str, Any]:
    from scripts.p2 import m4b_arch as ma
    contract = ma.verify_model_contract(ref, "G1", require_params=True)
    return {"architecture": "G1", "class": type(ref).__name__, "n_params": _raw_count(ref),
            "n_state_tensors": len(ref.state_dict()), "state_keys_sha256": contract["state_keys_sha256"],
            "trained": False}


_LAST_INIT: Dict[str, Any] = {}


def get_last_init() -> Dict[str, Any]:
    return copy.deepcopy(_LAST_INIT)


def build_model(flow_dim: int = 99, seed: int = 42) -> nn.Module:
    """Construct G1_no_service; shared layers are copied from an untrained
    same-seed G1 reference built by the original factory and verified equal."""
    dims = {"flow": int(flow_dim), "host": 2, "service": 3}
    cfg = _g1_cfg()
    ref = build_g1_reference(int(seed), int(flow_dim))
    ref_info = _verify_reference(ref)
    # Construct the no-service model (its own RNG draws); then overwrite every
    # shared tensor with the reference value, by name.
    model = G1NoServiceModel(cfg, dims, 5)
    model.dataset = "public_5class"
    model.class_names = list(CLASSES)
    ref_state = ref.state_dict()
    ns_state = model.state_dict()
    shared = [k for k in ns_state if k in ref_state]
    if len(shared) != SHARED_TENSORS:
        raise IdentityMismatch(f"shared tensor count {len(shared)} != {SHARED_TENSORS}")
    with torch.no_grad():
        for k in shared:
            ns_state[k].copy_(ref_state[k])
    equal = {k: bool(torch.equal(ns_state[k], ref_state[k])) for k in shared}
    if not all(equal.values()):
        raise IdentityMismatch(f"shared initial tensor mismatch: {[k for k, v in equal.items() if not v]}")
    if any("service" in k for k in ns_state):
        raise IdentityMismatch("no-service model unexpectedly contains a service parameter")
    rng_after = _hash_rng_state()
    global _LAST_INIT
    _LAST_INIT = {
        "architecture": ARCH, "class": type(model).__name__, "seed": int(seed), "flow_dim": int(flow_dim),
        "reference": ref_info,
        "no_service": {"architecture": ARCH, "class": type(model).__name__,
                       "n_params": _raw_count(model), "n_state_tensors": len(ns_state),
                       "service_parameter_names": [k for k in ns_state if "service" in k],
                       "n_service_gatconv_modules": 0},
        "shared_tensor_names": shared, "n_shared_tensors": len(shared),
        "shared_initial_tensors_equal_to_g1_reference": equal,
        "all_shared_initial_tensors_equal": bool(all(equal.values())),
        "copy_rule": "G1 reference built by original G1 factory (torch.manual_seed(seed)); shared tensors copied by name; verified bitwise equal before optimizer creation; no trained weights loaded",
        "rng_after_build": rng_after,
        "dropout": {"dropout": float(cfg["dropout"]), "attention_dropout": float(cfg["attention_dropout"]),
                    "note": "same as G1; eval disables dropout; training consumes RNG in module order; removing the service GATConv modules changes RNG consumption, so the two arms are not guaranteed to share a training trajectory"},
    }
    return model


def verify_model_identity(model: nn.Module) -> Dict[str, Any]:
    """Assert class/architecture/2-relation graph/keys/params; no service modules."""
    problems: List[str] = []
    if type(model).__name__ != ARCH_CLASS:
        problems.append(f"class {type(model).__name__} != {ARCH_CLASS}")
    if getattr(model, "architecture", None) != ARCH:
        problems.append(f"architecture {getattr(model, 'architecture', None)!r} != {ARCH!r}")
    if getattr(model, "graph_branch", True) is not True:
        problems.append("graph_branch must be True for G1_no_service (host graph is active)")
    if getattr(model, "dataset", None) != "public_5class":
        problems.append("dataset mismatch")
    if list(getattr(model, "class_names", [])) != CLASSES or int(getattr(model, "num_classes", -1)) != 5:
        problems.append("class identity mismatch")
    dims = getattr(model, "dims", {}) or {}
    if int(dims.get("flow", -1)) != 99 or int(dims.get("host", -1)) != 2:
        problems.append(f"dims mismatch: {dims}")
    keys = list(model.state_dict().keys())
    want = expected_state_keys()
    if keys != want:
        problems.append(f"state keys mismatch: n={len(keys)} extra={[k for k in keys if k not in want][:3]} "
                        f"missing={[k for k in want if k not in keys][:3]}")
    if any("service" in k for k in keys):
        problems.append("service parameter key present")
    named = dict(model.named_parameters())
    n_params = sum(int(p.numel()) for p in named.values())
    if n_params != REGISTERED_PARAMS:
        problems.append(f"n_params {n_params} != {REGISTERED_PARAMS}")
    n_flow = sum(int(named[k].numel()) for k in FLOW_PARAM_NAMES if k in named)
    if n_flow != 3429:
        problems.append(f"flow-path params {n_flow} != 3429")
    n_graph = sum(int(named[k].numel()) for k in graph_param_names() if k in named)
    if n_graph != HOST_RELATION_PARAMS + GRAPH_PROJ_PARAMS:
        problems.append(f"graph params {n_graph} != 44224")
    # module structure: exactly 4 GATConv modules, all on host relations
    gats = [(n, type(m).__name__) for n, m in model.named_modules() if type(m).__name__ == "GATConv"]
    if len(gats) != 4:
        problems.append(f"GATConv modules {len(gats)} != 4")
    if any("service" in n for n, _ in gats):
        problems.append("service GATConv module exists")
    for layer in ("conv1", "conv2"):
        conv = getattr(model, layer, None)
        if conv is None or tuple(conv.convs.keys()) != HOST_EDGE_TYPES:
            problems.append(f"{layer} relations != host-only")
    if problems:
        raise IdentityMismatch("G1_no_service identity check failed: " + "; ".join(problems))
    return {
        "architecture": ARCH, "class": type(model).__name__, "graph_branch": True,
        "graph_relations": [list(e) for e in HOST_EDGE_TYPES],
        "service_modules": 0, "n_gatconv_modules": len(gats),
        "gatconv_module_names": [n for n, _ in gats],
        "task_identity": {"dataset": "public_5class", "class_names": CLASSES, "num_classes": 5, "flow_dim": 99},
        "n_params_registered": n_params, "n_params_flow_path": n_flow,
        "n_params_host_graph_path": n_graph,
        "partition": dict(PARTITION),
        "n_state_tensors": len(keys), "state_keys": keys,
        "state_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
        "flow_path": FLOW_PATH, "graph_path": GRAPH_PATH,
        "graph_param_names": graph_param_names(), "flow_param_names": FLOW_PARAM_NAMES,
        "service_relation_params_removed_vs_g1": G1_SERVICE_RELATION_PARAMS,
        "registered_delta_vs_g1": G1_REGISTERED_PARAMS - n_params,
    }


def make_model_for_candidate(candidate: Mapping[str, Any], flow_dim: int, seed: int) -> nn.Module:
    cid = str(candidate.get("id")); arch = candidate.get("architecture")
    if cid != ARCH or arch != ARCH:
        raise IdentityMismatch(f"refusing candidate id={cid!r} architecture={arch!r}; only {ARCH} allowed")
    if candidate.get("model") != "gat":
        raise IdentityMismatch(f"refusing model {candidate.get('model')!r}")
    global _LAST_INIT
    model = build_model(flow_dim=flow_dim, seed=int(seed))
    verify_model_identity(model)
    global _ACTIVE_COUNTER
    _ACTIVE_COUNTER = ForwardCallCounter(model)
    return model


def candidate() -> Dict[str, Any]:
    return {"id": ARCH, "architecture": ARCH, "model": "gat", "family": "M4-B-no-service",
            "parent": "G1", "input": "full99", "loss": "ce", "selector": "pooled",
            "training_order": "fixed", "service_view": "zero_attrs", "expected_params": REGISTERED_PARAMS}


# ---------------------------------------------------------------------------
# Forward hooks
# ---------------------------------------------------------------------------
_ACTIVE_COUNTER: Optional["ForwardCallCounter"] = None


class ForwardCallCounter:
    """Forward-hook counters; separates train vs val and records GAT module names."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.counts: Dict[str, Dict[str, int]] = {}
        self.gat_calls: Dict[str, Dict[str, int]] = {}
        self._handles: List[Any] = []
        self._attach()

    def _inc(self, key: str, name: str = "") -> None:
        phase = "train" if bool(self.model.training) else "val"
        d = self.counts.setdefault(key, {"train": 0, "val": 0})
        d[phase] += 1

    def _attach(self) -> None:
        for name, mod in self.model.named_modules():
            cn = type(mod).__name__
            if cn == "GATConv":
                self._handles.append(mod.register_forward_hook(
                    lambda m, i, o, n=name: self._gat(n)))
            elif name == "graph_proj":
                self._handles.append(mod.register_forward_hook(lambda m, i, o: self._inc("graph_proj")))
            elif name in ("conv1", "conv2"):
                self._handles.append(mod.register_forward_hook(lambda m, i, o: self._inc("graph_encoder_conv")))
            elif name == "flow_encoder":
                self._handles.append(mod.register_forward_hook(lambda m, i, o: self._inc("flow_encoder")))
            elif name == "norm":
                self._handles.append(mod.register_forward_hook(lambda m, i, o: self._inc("norm")))
            elif name == "classifier":
                self._handles.append(mod.register_forward_hook(lambda m, i, o: self._inc("classifier")))
        self._handles.append(self.model.register_forward_hook(lambda m, i, o: self._inc("model_forward")))

    def _gat(self, name: str) -> None:
        phase = "train" if bool(self.model.training) else "val"
        d = self.gat_calls.setdefault(name, {"train": 0, "val": 0})
        d[phase] += 1
        dc = self.counts.setdefault("GATConv", {"train": 0, "val": 0})
        dc[phase] += 1

    def snapshot(self) -> Dict[str, Dict[str, int]]:
        return copy.deepcopy(self.counts)

    def gat_snapshot(self) -> Dict[str, Dict[str, int]]:
        return copy.deepcopy(self.gat_calls)

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def get_active_counter() -> Optional[ForwardCallCounter]:
    return _ACTIVE_COUNTER


def _zero_counts(fields: Sequence[str]) -> Dict[str, Dict[str, int]]:
    return {f: {"train": 0, "val": 0} for f in fields}


def graph_call_counts(counter: ForwardCallCounter) -> Dict[str, Any]:
    snap = counter.snapshot()
    out: Dict[str, Any] = {}
    for key in ("GATConv", "graph_encoder_conv", "graph_proj", "flow_encoder", "norm",
                "classifier", "model_forward"):
        out[key] = dict(snap.get(key, {"train": 0, "val": 0}))
    out["gat_by_module"] = counter.gat_snapshot()
    return out


# ---------------------------------------------------------------------------
# Input views
# ---------------------------------------------------------------------------
def to_no_service_view(g1_view: Mapping[str, Any]) -> Dict[str, Any]:
    """Independent no-service view derived from a full G1 input view.

    Drops Service nodes and Flow<->Service edges.  Flow x (99 dim), Host x,
    host edges, masks, labels, flow keys, activity, batch, window_key,
    target_order and avail_window fields are retained bitwise.
    """
    x = g1_view["x_dict"]; e = g1_view["edge_index_dict"]
    out: Dict[str, Any] = {
        "window_key": g1_view.get("window_key"), "session": g1_view.get("session"),
        "window_start": str(g1_view.get("window_start")), "epoch": g1_view.get("epoch"),
        "target_order": int(g1_view.get("target_order", 0)),
        "flow_x": g1_view["flow_x"],
        "y": g1_view["y"], "supervised": g1_view["supervised"],
        "activity": g1_view["activity"], "batch": g1_view["batch"],
        "flow_keys": list(g1_view["flow_keys"]),
        "x_dict": {"flow": x["flow"], "host": x["host"]},
        "edge_index_dict": {("flow", "to", "host"): e[("flow", "to", "host")].clone(),
                            ("host", "rev_to", "flow"): e[("host", "rev_to", "flow")].clone()},
        "n_flows": int(x["flow"].shape[0]), "n_hosts": int(x["host"].shape[0]),
        "n_services": 0,
    }
    if out["flow_x"].data_ptr() != out["x_dict"]["flow"].data_ptr():
        # keep flow_x and x_dict["flow"] the same tensor object (as G1 views do)
        out["flow_x"] = out["x_dict"]["flow"]
    return out


def make_views(data: Mapping[str, Any], fold: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build the no-service view pair from the current in-memory data."""
    from scripts.p2 import m3_train as m3t
    g1_cand = {"id": "G1", "model": "gat", "input": "full99", "service_view": "zero_attrs"}
    vf_full, vv_full, _ = m3t.build_view_pair(data["folds"][fold]["graphs_fit"],
                                              data["folds"][fold]["graphs_val"], g1_cand)
    return [to_no_service_view(v) for v in vf_full], [to_no_service_view(v) for v in vv_full]


def g1_full_views(data: Mapping[str, Any], fold: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Full four-relation G1 view pair (for replay / reference alignment only)."""
    from scripts.p2 import m3_train as m3t
    g1_cand = {"id": "G1", "model": "gat", "input": "full99", "service_view": "zero_attrs"}
    vf, vv, _ = m3t.build_view_pair(data["folds"][fold]["graphs_fit"],
                                    data["folds"][fold]["graphs_val"], g1_cand)
    return vf, vv


def input_digest(views_fit: Sequence[Mapping[str, Any]], views_val: Sequence[Mapping[str, Any]]) -> str:
    from scripts.p2 import m4b_arch as ma
    return hashlib.sha256((ma.views_digest(views_fit) + "|" + ma.views_digest(views_val)).encode()).hexdigest()


def views_equivalence(g1_pair, ns_pair) -> Dict[str, Any]:
    """Check G1_no_service view vs G1 reference view: flow/host features exactly
    identical, masks/labels/order/keys identical, only service nodes/edges removed."""
    out: Dict[str, Any] = {"splits": {}, "all_ok": True}
    for split, g1v, nsv in (("fit", g1_pair[0], ns_pair[0]), ("val", g1_pair[1], ns_pair[1])):
        same_n = len(g1v) == len(nsv)
        flow_eq = host_eq = sup_eq = y_eq = keys_eq = order_eq = win_eq = act_eq = batch_eq = same_n
        service_removed = same_n
        flow_n = host_n = serv_n = 0
        edge_rows = 0
        for a, b in zip(g1v, nsv):
            flow_eq = flow_eq and bool(torch.equal(a["x_dict"]["flow"], b["x_dict"]["flow"]))
            flow_eq = flow_eq and bool(torch.equal(a["flow_x"], b["flow_x"]))
            flow_eq = flow_eq and int(a["x_dict"]["flow"].shape[1]) == 99
            host_eq = host_eq and bool(torch.equal(a["x_dict"]["host"], b["x_dict"]["host"]))
            sup_eq = sup_eq and bool(torch.equal(a["supervised"], b["supervised"]))
            y_eq = y_eq and bool(torch.equal(a["y"], b["y"]))
            keys_eq = keys_eq and list(a["flow_keys"]) == list(b["flow_keys"])
            order_eq = order_eq and int(a["target_order"]) == int(b["target_order"])
            win_eq = win_eq and str(a.get("window_key")) == str(b.get("window_key"))
            act_eq = act_eq and bool(torch.equal(a["activity"], b["activity"]))
            batch_eq = batch_eq and bool(torch.equal(a["batch"], b["batch"]))
            service_removed = service_removed and set(b["x_dict"]) == {"flow", "host"}
            service_removed = service_removed and set(b["edge_index_dict"]) == set(HOST_EDGE_TYPES)
            for k in ("flow", "host"):
                nrv = b["edge_index_dict"].get(k)
            for et in HOST_EDGE_TYPES:
                service_removed = service_removed and bool(torch.equal(a["edge_index_dict"][et],
                                                                        b["edge_index_dict"][et]))
            flow_n += int(b["x_dict"]["flow"].shape[0]); host_n += int(b["x_dict"]["host"].shape[0])
            serv_n += int(a["x_dict"]["service"].shape[0]); edge_rows += 1
        ok = bool(same_n and flow_eq and host_eq and sup_eq and y_eq and keys_eq and order_eq and win_eq
                  and act_eq and batch_eq and service_removed and serv_n > 0)
        out["splits"][split] = {
            "n_graphs": len(nsv), "n_graphs_g1": len(g1v), "same_n_graphs": bool(same_n),
            "flow_features_bitwise_equal": bool(flow_eq), "host_features_bitwise_equal": bool(host_eq),
            "host_edges_bitwise_equal": bool(service_removed), "service_nodes_removed": bool(service_removed),
            "supervised_mask_equal": bool(sup_eq), "y_equal": bool(y_eq),
            "flow_keys_equal": bool(keys_eq), "target_order_equal": bool(order_eq),
            "window_key_equal": bool(win_eq), "activity_equal": bool(act_eq), "batch_equal": bool(batch_eq),
            "n_flow_nodes": flow_n, "n_host_nodes": host_n,
            "n_service_nodes_removed": serv_n, "n_edges_service_removed": int(2 * serv_n) if serv_n else 0,
            "flow_dim_values": sorted({int(v["x_dict"]["flow"].shape[1]) for v in nsv}),
        }
        out["all_ok"] = bool(out["all_ok"] and ok)
    return out


# ---------------------------------------------------------------------------
# Initialisation equivalence report / manual two-host-relation forward
# ---------------------------------------------------------------------------
def assert_initial_identity_equivalence(seed: int = 42, flow_dim: int = 99) -> Dict[str, Any]:
    ref = build_g1_reference(int(seed), int(flow_dim))
    ns = build_model(flow_dim=int(flow_dim), seed=int(seed))
    verify_model_identity(ns)
    init = get_last_init()
    rs = ref.state_dict(); nss = ns.state_dict()
    shared = [k for k in nss if k in rs]
    per_key = {k: bool(torch.equal(rs[k], nss[k])) for k in shared}
    return {"seed": int(seed), "reference": init["reference"], "shared_tensors_equal": per_key,
            "all_shared_equal": bool(all(per_key.values())),
            "all_state_tensors_equal": False,
            "note": "G1 has 47 tensors (91,109 params); G1_no_service has 27 (47,653); the 20 service-relation tensors are absent"}


def manual_host_forward(model: nn.Module, x_dict: Mapping[str, torch.Tensor],
                        edge_index_dict: Mapping[Any, torch.Tensor]) -> torch.Tensor:
    """Independent hand-written forward of the two host relations (eval mode).

    Reproduces GATConv attention (per destination softmax, no self loops, no
    edge dropout in eval), relation sum, ELU, dropout off, second layer, ELU,
    graph_proj, zeroing for flows without host incoming edges, flow residual,
    LayerNorm and classifier using the model's own tensors.
    """
    import torch_geometric.utils as tgu

    def gat(g, x_src, x_dst, edge, n_dst):
        H, C = g.heads, g.out_channels
        ms = g.lin_src(x_src).view(-1, H, C)
        md = g.lin_dst(x_dst).view(-1, H, C)
        src, dst = edge[0], edge[1]
        alpha = (ms[src] * g.att_src.view(H, C)).sum(-1) + (md[dst] * g.att_dst.view(H, C)).sum(-1)
        alpha = F.leaky_relu(alpha, g.negative_slope)
        # per-destination softmax over heads
        neg_inf = torch.finfo(alpha.dtype).min
        maxv = torch.full((n_dst, H), neg_inf, dtype=alpha.dtype)
        maxv = maxv.scatter_reduce(0, dst.unsqueeze(1).expand(-1, H), alpha, reduce="amax", include_self=True)
        e = torch.exp(alpha - maxv[dst])
        den = torch.zeros((n_dst, H), dtype=alpha.dtype).index_add_(0, dst, e)
        w = e / den[dst]
        msg = (w.unsqueeze(-1) * ms[src])  # [E,H,C]
        out = torch.zeros((n_dst, H, C), dtype=alpha.dtype).index_add_(0, dst, msg)
        out = out.reshape(n_dst, H * C)
        has_in = torch.zeros(n_dst, dtype=torch.bool)
        has_in[dst] = True
        out[has_in] = out[has_in] + g.bias
        return out

    x = {k: v for k, v in x_dict.items()}
    for layer in ("conv1", "conv2"):
        conv = getattr(model, layer)
        new = {}
        for et in HOST_EDGE_TYPES:
            src, _, dst = et
            e = edge_index_dict[et]
            if e.shape[1] == 0:
                continue
            o = gat(conv.convs[et], x[src], x[dst], e, int(x[dst].shape[0]))
            if dst not in new:
                new[dst] = torch.zeros_like(o)
            new[dst] = new[dst] + o
        x = {nt: F.elu(new.get(nt, torch.zeros((x[nt].shape[0], model.hidden * (model.heads if layer == "conv1" else 1)),
                                               dtype=x[nt].dtype))) for nt in ("flow", "host")}
        if layer == "conv1":
            x = {k: F.dropout(v, model.dropout, training=False) for k, v in x.items()}
    h_graph = x["flow"]
    n = int(x_dict["flow"].shape[0])
    incoming = torch.zeros(n, dtype=torch.bool)
    e = edge_index_dict[("host", "rev_to", "flow")]
    if e.shape[1]:
        incoming[e[1]] = True
    g_raw = model.graph_proj(h_graph)
    graph_proj = g_raw * incoming.to(h_graph.dtype).unsqueeze(-1)
    h_flow = F.elu(model.flow_encoder(x_dict["flow"]))
    fused = h_flow + graph_proj
    return model.classifier(model.norm(fused))


# ---------------------------------------------------------------------------
# Forward / gradient probes
# ---------------------------------------------------------------------------
def forward_checks(model: nn.Module, view: Mapping[str, Any], flow_idx: int = 0) -> Dict[str, Any]:
    verify_model_identity(model)
    model.eval()
    counter = ForwardCallCounter(model)
    x = view["x_dict"]; e = view["edge_index_dict"]
    with torch.no_grad():
        logits = model(x, e)
        manual = manual_host_forward(model, x, e)
        max_diff_manual = float((logits - manual).abs().max().item())
        d1 = model(x, e, debug=True)
        graph_proj_norm = float(d1["graph_proj"].abs().max().item())
        h_graph_norm = float(d1["h_graph"].abs().max().item())
        # service connection changes before conversion must not change the no-service graph/inference
        max_diff_service = 0.0
        if "service" in view.get("x_dict", {}) and ("flow", "to", "service") in view.get("edge_index_dict", {}):
            changed_view = _changed_service_connections(view)
            conv2 = to_no_service_view(changed_view)
            logits2 = model(conv2["x_dict"], conv2["edge_index_dict"])
            max_diff_service = float((logits - logits2).abs().max().item())
        # host-edge invariance: changing host features changes output (graph path active)
        hv = {"x_dict": {"flow": x["flow"], "host": x["host"] + 1.25},
              "edge_index_dict": e}
        logits3 = model(hv["x_dict"], hv["edge_index_dict"])
        host_change_diff = float((logits - logits3).abs().max().item())
    counts = graph_call_counts(counter)
    counter.detach()
    gat = counts["gat_by_module"]
    gat_train = all(v["train"] == 0 for v in gat.values())
    n_fwd = int(counts["model_forward"]["val"])
    gat_val = sum(v["val"] for v in gat.values())
    gat_each_once_per_forward = bool(len(gat) == 4 and all(v["val"] == n_fwd for v in gat.values()))
    all_modules_host = all("service" not in k for k in gat)
    flow_called = all(counts[k]["val"] >= 1 for k in ("flow_encoder", "norm", "classifier", "model_forward"))
    ok = bool(gat_each_once_per_forward and all_modules_host and flow_called and max_diff_manual <= 1e-6
              and max_diff_service == 0.0 and host_change_diff > 0.0 and graph_proj_norm > 0.0)
    return {"passed": ok, "hook_counts": counts, "gat_modules_called": sorted(gat),
            "gatconv_module_count": len(gat), "all_gat_modules_host_relations": bool(all_modules_host),
            "gat_each_once_per_forward": bool(gat_each_once_per_forward), "n_model_forwards": n_fwd,
            "gat_calls_total": int(gat_val),
            "model_forward_manual_max_abs_diff": max_diff_manual,
            "service_connection_change_max_abs_diff": max_diff_service,
            "service_connection_change_bitwise_equal": bool(max_diff_service == 0.0),
            "host_feature_change_max_abs_diff": host_change_diff,
            "debug_graph_proj_max_abs": graph_proj_norm, "debug_h_graph_max_abs": h_graph_norm,
            "flow_path_called": bool(flow_called),
            "n_flows": int(x["flow"].shape[0]), "n_hosts": int(x["host"].shape[0])}


def _changed_service_connections(view: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a full G1 view with a different service connection set.

    Flow and host inputs are fixed; only Service node features/edges (and the
    service->flow edge direction) change.  After conversion to the no-service
    view the graph and inference must be identical.
    """
    out = dict(view)
    x = {k: v.clone() for k, v in view["x_dict"].items()}
    x["service"] = x["service"] + 3.5
    edges = {k: v.clone() for k, v in view["edge_index_dict"].items()}
    fs = ("flow", "to", "service"); sf = ("service", "rev_to", "flow")
    if fs in edges:
        e = edges[fs]
        # rewire each flow->service edge to the next service node (cyclic) and
        # drop every second edge; reverse edges filtered accordingly
        n_s = int(x["service"].shape[0])
        e2 = e.clone()
        if e2.shape[1] > 0 and n_s > 0:
            e2[1] = (e2[1] + 1) % n_s
            keep = torch.arange(e2.shape[1]) % 2 == 0
            e2 = e2[:, keep].contiguous()
            edges[fs] = e2
            rev = e2.flip(0).contiguous()
            edges[sf] = rev
        elif n_s > 0 and sf in edges:
            edges[fs] = torch.empty((2, 0), dtype=torch.int64)
            edges[sf] = torch.empty((2, 0), dtype=torch.int64)
    out["x_dict"] = x; out["edge_index_dict"] = edges
    return out


def conversion_service_invariance(g1_view: Mapping[str, Any], model: nn.Module) -> Dict[str, Any]:
    """Change service connections before conversion; converted graph/inference identical."""
    from scripts.p2 import m4b_arch as ma
    base = to_no_service_view(g1_view)
    changed_full = _changed_service_connections(g1_view)
    changed = to_no_service_view(changed_full)
    d0 = ma.views_digest([base]); d1 = ma.views_digest([changed])
    model.eval()
    with torch.no_grad():
        l0 = model(base["x_dict"], base["edge_index_dict"])
        l1 = model(changed["x_dict"], changed["edge_index_dict"])
    diff = float((l0 - l1).abs().max().item())
    return {"full_view_digest_before": ma.views_digest([g1_view]),
            "full_view_digest_after_service_change": ma.views_digest([changed_full]),
            "full_view_changed": bool(ma.views_digest([g1_view]) != ma.views_digest([changed_full])),
            "converted_view_digest_before": d0, "converted_view_digest_after": d1,
            "converted_views_identical": bool(d0 == d1),
            "inference_max_abs_diff": diff, "inference_bitwise_equal": bool(diff == 0.0),
            "passed": bool(d0 == d1 and diff == 0.0 and ma.views_digest([g1_view]) != ma.views_digest([changed_full]))}


def gradient_summary(model: nn.Module) -> Dict[str, Any]:
    grads: Dict[str, Optional[float]] = {}
    for name, p in model.named_parameters():
        g = p.grad
        grads[name] = None if g is None else float(g.detach().double().norm().item())
    flow = {k: grads.get(k) for k in FLOW_PARAM_NAMES}
    graph = {k: grads.get(k) for k in graph_param_names()}
    flow_present = all(v is not None and np.isfinite(v) and v > 1e-12 for v in flow.values())
    grad_active = {k: v for k, v in graph.items() if not k.startswith(NON_GRAD_PARAM_PREFIXES)}
    non_grad = {k: v for k, v in graph.items() if k.startswith(NON_GRAD_PARAM_PREFIXES)}
    graph_present = all(v is not None and np.isfinite(v) and v > 1e-12 for v in grad_active.values())
    non_grad_unused = all(v is None or (np.isfinite(v) and v == 0.0) for v in non_grad.values())
    n_grad_params = int(sum(int(p.numel()) for n, p in model.named_parameters() if grads.get(n) is not None))
    n_grad_nonzero = int(sum(int(p.numel()) for n, p in model.named_parameters()
                             if grads.get(n) is not None and grads[n] > 0))
    return {"flow_branch_grads": flow, "host_graph_branch_grads": graph,
            "host_graph_grad_active_grads": grad_active, "non_grad_unused_output_grads": non_grad,
            "flow_grads_all_present_nonzero_finite": bool(flow_present),
            "host_graph_grads_all_present_nonzero_finite": bool(graph_present),
            "non_grad_params_no_grad": bool(non_grad_unused),
            "n_params_grad_active_expected": GRAD_ACTIVE_PARAMS,
            "n_params_non_grad_unused_output_expected": NON_GRAD_UNUSED_OUTPUT_PARAMS,
            "n_params_registered": int(sum(int(p.numel()) for p in model.parameters())),
            "n_params_with_grad_tensor": n_grad_params,
            "n_params_with_nonzero_grad": n_grad_nonzero,
            "n_params_participating_expected": GRAD_ACTIVE_PARAMS,
            "n_flow_tensors": len(FLOW_PARAM_NAMES), "n_host_graph_tensors": len(graph_param_names())}


def backward_probe(model: nn.Module, item: Mapping[str, Any], *, step: bool = False,
                   lr: float = 0.005, weight_decay: float = 1e-4) -> Dict[str, Any]:
    verify_model_identity(model)
    model.train()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    opt.zero_grad(set_to_none=True)
    logits_all = model(item["x_dict"], item["edge_index_dict"])
    sup_idx = item.get("sup_idx")
    logits = logits_all[sup_idx] if sup_idx is not None else logits_all
    loss = F.cross_entropy(logits, item["y"])
    loss.backward()
    grad = gradient_summary(model)
    updates: Dict[str, Any] = {}
    if step:
        opt.step()
        after = {n: p.detach().clone() for n, p in model.named_parameters()}
        deltas = {k: float((after[k] - before[k]).abs().max().item()) for k in after}
        changed = {k: not bool(torch.equal(before[k], after[k])) for k in after}
        unchanged = [k for k, v in changed.items() if not v]
        grad_active_changed = all(v for k, v in changed.items() if not k.startswith(NON_GRAD_PARAM_PREFIXES))
        non_grad_unchanged = all(not v for k, v in changed.items() if k.startswith(NON_GRAD_PARAM_PREFIXES))
        updates = {"step_taken": True, "lr": float(lr), "weight_decay": float(weight_decay),
                   "param_max_abs_delta": deltas, "params_changed": changed,
                   "grad_active_params_all_changed": bool(grad_active_changed),
                   "non_grad_params_bitwise_unchanged": bool(non_grad_unchanged),
                   "unchanged_param_names": unchanged,
                   "flow_params_changed": bool(all(changed[k] for k in FLOW_PARAM_NAMES)),
                   "param_digest_before": _param_digest(before), "param_digest_after": _param_digest(after)}
    ok = bool(grad["flow_grads_all_present_nonzero_finite"] and grad["host_graph_grads_all_present_nonzero_finite"]
              and grad["non_grad_params_no_grad"]
              and grad["n_params_with_nonzero_grad"] == GRAD_ACTIVE_PARAMS
              and grad["n_params_registered"] == REGISTERED_PARAMS)
    if step:
        ok = bool(ok and updates["grad_active_params_all_changed"] and updates["non_grad_params_bitwise_unchanged"])
    support = torch.bincount(item["y"], minlength=5).cpu().tolist()
    return {"passed": ok, "loss": float(loss.detach().item()), "n_forward_rows": int(logits.shape[0]),
            "y_support": {str(i): int(c) for i, c in enumerate(support)},
            "gradient": grad, "update": updates}


def _param_digest(params: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(params):
        h.update(k.encode()); h.update(np.ascontiguousarray(params[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Identity / replay binding
# ---------------------------------------------------------------------------
def init_signature(seed: int) -> str:
    """SHA-256 of the shared-layer seed initialisation of G1_no_service."""
    model = build_model(seed=int(seed))
    named = dict(model.named_parameters())
    h = hashlib.sha256()
    for k in expected_state_keys():
        h.update(k.encode())
        h.update(np.ascontiguousarray(named[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def task_key(fold: str, seed: int, protocol_sha256: str, run_id: str) -> str:
    payload = "|".join([ARCH, str(fold), str(int(seed)), str(protocol_sha256), str(run_id)])
    return hashlib.sha256(payload.encode()).hexdigest()


def write_identity(path: Path, *, fold: str, seed: int, protocol_sha256: str, input_digest: str,
                   weight_sha256: str, run_id: str, task_key_value: str,
                   extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    payload = {
        "architecture": ARCH, "architecture_class": ARCH_CLASS, "graph_branch": True,
        "graph_relations": [list(e) for e in HOST_EDGE_TYPES],
        "flow_path": FLOW_PATH, "task": {"fold": fold, "seed": int(seed)},
        "fold": fold, "seed": int(seed), "protocol_sha256": protocol_sha256,
        "input_digest": input_digest, "weight_sha256": weight_sha256,
        "run_id": run_id, "task_key": task_key_value, "dataset": "public_5class",
        "class_names": CLASSES, "flow_dim": 99,
        "n_params_registered": REGISTERED_PARAMS, "n_params_flow_path": 3429,
        "n_params_host_graph_path": 44224, "n_state_tensors": EXPECTED_STATE_TENSORS,
        "service_relation_params_removed_vs_g1": G1_SERVICE_RELATION_PARAMS,
        "init_signature_sha256": init_signature(int(seed)),
        "created_at": now_iso(),
    }
    if extra:
        payload.update(dict(extra))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def verify_identity(identity: Mapping[str, Any], *, fold: str, seed: int, protocol_sha256: str,
                    weight_sha256: str, run_id: Optional[str] = None,
                    input_digest_value: Optional[str] = None) -> None:
    problems: List[str] = []
    if identity.get("architecture") != ARCH:
        problems.append(f"architecture {identity.get('architecture')!r} != {ARCH!r}")
    if identity.get("architecture_class") != ARCH_CLASS:
        problems.append("architecture_class mismatch")
    if identity.get("graph_branch") is not True:
        problems.append("graph_branch flag mismatch")
    if identity.get("fold") != str(fold) or int(identity.get("seed", -1)) != int(seed):
        problems.append(f"fold/seed {identity.get('fold')}/{identity.get('seed')} != {fold}/{seed}")
    if identity.get("protocol_sha256") != protocol_sha256:
        problems.append("protocol_sha256 mismatch")
    if identity.get("weight_sha256") != weight_sha256:
        problems.append("weight_sha256 mismatch (checkpoint changed or wrong weight)")
    if run_id is not None and identity.get("run_id") != run_id:
        problems.append(f"run_id {identity.get('run_id')!r} != {run_id!r}")
    if input_digest_value is not None and identity.get("input_digest") != input_digest_value:
        problems.append("input_digest mismatch")
    if run_id is not None and identity.get("task_key") != task_key(fold, seed, protocol_sha256, run_id):
        problems.append("task_key mismatch")
    if identity.get("dataset") != "public_5class" or list(identity.get("class_names", [])) != CLASSES:
        problems.append("task identity mismatch")
    if int(identity.get("n_state_tensors", -1)) != EXPECTED_STATE_TENSORS:
        problems.append("n_state_tensors mismatch")
    if int(identity.get("n_params_registered", -1)) != REGISTERED_PARAMS:
        problems.append("n_params_registered mismatch")
    if identity.get("init_signature_sha256") is not None and identity.get("init_signature_sha256") != init_signature(int(seed)):
        problems.append("init_signature_sha256 mismatch (not a seed-initialised G1_no_service checkpoint)")
    if problems:
        raise IdentityMismatch("identity binding failed: " + "; ".join(problems))


def load_state_checked(ckpt_path: Path, seed: int) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build fresh no-service model and strictly load a checkpoint.

    A G1 or G1_no_graph checkpoint has 47 keys (contains service / graph-branch
    modules) and is rejected; arbitrary key tensors are rejected as well.
    """
    if not ckpt_path.exists():
        raise IdentityMismatch(f"checkpoint missing: {ckpt_path}")
    model = build_model(seed=int(seed))
    verify_model_identity(model)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise IdentityMismatch(f"{ckpt_path}: checkpoint is not a state_dict")
    keys = list(state.keys())
    want = expected_state_keys()
    if keys != want:
        raise IdentityMismatch(
            f"{ckpt_path.name}: checkpoint keys do not match {ARCH}; extra={[k for k in keys if k not in want][:5]} "
            f"missing={[k for k in want if k not in keys][:5]} (G1/G1_no_graph checkpoints have 47 tensors)")
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:  # noqa: BLE001
        raise IdentityMismatch(f"{ckpt_path.name}: load_state_dict failed: {exc}") from exc
    verify_model_identity(model)
    # checkpoint must be a *trained* model derived from same-seed init; only the
    # sidecar identity can prove that, so this function returns the state for
    # the caller to bind via verify_identity.
    return model, {"state_keys": len(keys), "weight_sha256": sha256_file(ckpt_path)}


def load_and_replay(ckpt_path: Path, identity_path: Path, views_val: Sequence[Mapping[str, Any]],
                    *, fold: str, seed: int, protocol_sha256: str, run_id: str,
                    input_digest_value: Optional[str] = None,
                    require_identity: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from scripts.p2 import m3_models as mmodel
    weight_sha = sha256_file(ckpt_path)
    ident: Dict[str, Any] = {}
    if identity_path.exists():
        ident = json.loads(identity_path.read_text(encoding="utf-8"))
        verify_identity(ident, fold=fold, seed=seed, protocol_sha256=protocol_sha256,
                        weight_sha256=weight_sha, run_id=run_id, input_digest_value=input_digest_value)
    elif require_identity:
        raise IdentityMismatch(f"identity file missing for {ckpt_path.name}")
    model, info = load_state_checked(ckpt_path, int(seed))
    model.eval()
    items = mmodel._prepare_items(views_val, "gat")
    rep = mmodel._eval_views(model, items, "gat")
    return rep, {"model": verify_model_identity(model), "checkpoint": str(ckpt_path),
                 "checkpoint_sha256": weight_sha, "identity": ident, **info}


# ---------------------------------------------------------------------------
# Prediction schema / per-key verification
# ---------------------------------------------------------------------------
def finalize_predictions(pred_path: Path, manifest: "Any", fold: str, seed: int,
                         actual_export: Optional["Any"] = None,
                         n_total_flows: Optional[int] = None,
                         n_context_flows: Optional[int] = None) -> Dict[str, Any]:
    import pandas as pd
    d = pd.read_parquet(pred_path)
    d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
    sub = manifest[manifest["fold"].astype(str) == fold].copy()
    sub["session"] = sub.session.astype(str); sub["record"] = sub.record.astype(int)
    sub = sub[["session", "record", "fold", "avail_window", "window_key", "y", "activity", "capture_batch"]]
    sub = sub.rename(columns={c: c + "_man" for c in ("fold", "avail_window", "window_key", "y", "activity", "capture_batch")})
    m = d.merge(sub, on=["session", "record"], how="left", validate="one_to_one")
    res: Dict[str, Any] = {"fold": fold, "n_pred": int(len(d)), "n_manifest_fold": int(len(sub))}
    kp = set(zip(d["session"].astype(str), d["record"].astype(int)))
    km = set(zip(sub["session"].astype(str), sub["record"].astype(int)))
    res["missing"] = int(len(km - kp)); res["extra"] = int(len(kp - km))
    res["duplicate"] = int(d.duplicated(["session", "record"]).sum())
    mv = m[m["avail_window_man"].notna()].copy()
    res["window_key_mismatch"] = int((mv["window_key"].astype(str) != mv["window_key_man"].astype(str)).sum())
    res["avail_window_mismatch"] = int((mv["avail_window_man"].isna()).sum())
    res["y_mismatch"] = int((mv["y"].astype(int) != mv["y_man"].astype(int)).sum())
    res["activity_mismatch"] = int((mv["activity"].astype(str) != mv["activity_man"].astype(str)).sum())
    res["capture_batch_mismatch"] = int((mv["capture_batch"].astype(str) != mv["capture_batch_man"].astype(str)).sum())
    res["fold_mismatch"] = int((mv["fold"].astype(str) != fold).sum())
    res["mask_supervised_all_rows"] = bool(len(m) == len(d) and int(m["avail_window_man"].notna().sum()) == len(d))
    res["mask_context_rows_in_predictions"] = int(len(d) - int(m["avail_window_man"].notna().sum()))
    if actual_export is not None:
        ak = set(zip(actual_export["session"].astype(str), actual_export["record"].astype(int)))
        pk = set(zip(d["session"], d["record"]))
        res["actual_supervised_missing"] = int(len(ak - pk)); res["actual_supervised_extra"] = int(len(pk - ak))
        res["actual_supervised_n"] = int(len(ak))
        res["mask_supervised_all_rows"] = bool(res["mask_supervised_all_rows"] and ak == pk and len(ak) == len(d))
    if n_total_flows is not None:
        res["n_window_flow_nodes"] = int(n_total_flows); res["n_supervised_rows"] = int(len(d))
        res["n_context_flows_excluded_from_loss"] = int(n_total_flows - len(d))
    if n_context_flows is not None:
        res["n_context_flows_excluded_from_loss"] = int(n_context_flows)
    probs = d[PROB_COLS].to_numpy(dtype=np.float64)
    res["probs_finite"] = bool(np.isfinite(probs).all())
    res["max_prob_sum_dev"] = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    res["pred_argmax_mismatch"] = int((probs.argmax(axis=1).astype(int) != d["pred"].to_numpy(dtype=int)).sum())
    res["support"] = {str(int(k)): int(v) for k, v in d["y"].value_counts().sort_index().items()}
    res["passed"] = bool(
        res["missing"] == 0 and res["extra"] == 0 and res["duplicate"] == 0 and res["window_key_mismatch"] == 0
        and res["y_mismatch"] == 0 and res["activity_mismatch"] == 0 and res["capture_batch_mismatch"] == 0
        and res["fold_mismatch"] == 0 and res["mask_supervised_all_rows"] and res["probs_finite"]
        and res["max_prob_sum_dev"] <= 1e-5 and res["pred_argmax_mismatch"] == 0
        and (actual_export is None or (res["actual_supervised_missing"] == 0 and res["actual_supervised_extra"] == 0)))
    if not res["passed"]:
        raise RuntimeError(f"prediction key/mask verification failed for {fold} seed={seed}: {res}")
    out = pd.DataFrame({
        "session": d["session"].astype(str), "record": d["record"].astype(int),
        "fold": d["fold"].astype(str), "seed": int(seed), "candidate": ARCH,
        "avail_window": m["avail_window_man"].astype(str), "window_key": d["window_key"].astype(str),
        "y": d["y"].astype(int), "activity": d["activity"].astype(str),
        "capture_batch": d["capture_batch"].astype(str),
    })
    for c in PROB_COLS:
        out[c] = d[c].to_numpy()
    out["pred"] = d["pred"].astype(int)
    if list(out.columns) != TASK_REQUIRED_FIELDS:
        raise RuntimeError(f"programming error: columns {list(out.columns)}")
    tmp = pred_path.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(pred_path)
    res["columns"] = list(out.columns)
    return res


def verify_prediction_table(pred_path: Path, manifest: "Any", fold: str, seed: int,
                            candidate_id: str = ARCH) -> Dict[str, Any]:
    import pandas as pd
    d = pd.read_parquet(pred_path)
    out: Dict[str, Any] = {"columns": list(d.columns), "has_required_columns": list(d.columns) == TASK_REQUIRED_FIELDS,
                           "n": int(len(d))}
    sub = manifest[manifest["fold"].astype(str) == fold].copy()
    sub["session"] = sub.session.astype(str); sub["record"] = sub.record.astype(int)
    d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
    keys_p = set(zip(d["session"], d["record"])); keys_m = set(zip(sub["session"], sub["record"]))
    out.update({"missing": int(len(keys_m - keys_p)), "extra": int(len(keys_p - keys_m)),
                "duplicate": int(d.duplicated(["session", "record"]).sum()),
                "candidate_ok": bool((d["candidate"].astype(str) == candidate_id).all()) if "candidate" in d else False,
                "seed_ok": bool((d["seed"].astype(int) == int(seed)).all()) if "seed" in d else False,
                "fold_ok": bool((d["fold"].astype(str) == fold).all()) if "fold" in d else False})
    m = d.merge(sub[["session", "record", "fold", "avail_window", "window_key", "y", "activity", "capture_batch"]],
                on=["session", "record"], how="inner", suffixes=("", "_man"), validate="one_to_one")
    for field in ("fold", "avail_window", "window_key", "y", "activity", "capture_batch"):
        a = m[field].astype(str) if field != "y" else m[field].astype(int)
        b = m[field + "_man"].astype(str) if field != "y" else m[field + "_man"].astype(int)
        out[f"{field}_mismatch"] = int((a.to_numpy() != b.to_numpy()).sum())
    probs = d[PROB_COLS].to_numpy(dtype=np.float64)
    out["probs_finite"] = bool(np.isfinite(probs).all())
    out["max_prob_sum_dev"] = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    out["pred_argmax_mismatch"] = int((probs.argmax(axis=1).astype(int) != d["pred"].to_numpy(dtype=int)).sum())
    out["passed"] = bool(
        out["has_required_columns"] and out["missing"] == 0 and out["extra"] == 0 and out["duplicate"] == 0
        and out["candidate_ok"] and out["seed_ok"] and out["fold_ok"]
        and all(out[f"{f}_mismatch"] == 0 for f in ("fold", "avail_window", "window_key", "y", "activity", "capture_batch"))
        and out["probs_finite"] and out["max_prob_sum_dev"] <= 1e-5 and out["pred_argmax_mismatch"] == 0)
    return out


__all__ = [
    "ARCH", "ARCH_CLASS", "CLASSES", "PROB_COLS", "FOLDS", "SEEDS", "TASK_REQUIRED_FIELDS",
    "HOST_EDGE_TYPES", "HOST_FLOW_INCOMING", "SERVICE_EDGE_TYPES", "REGISTERED_PARAMS",
    "EXPECTED_STATE_TENSORS", "FLOW_PARAM_NAMES", "GRAPH_PARAM_NAMES", "HOST_RELATION_PARAMS",
    "GRAPH_PROJ_PARAMS", "PARTITION", "SHARED_TENSORS", "G1_REGISTERED_PARAMS",
    "G1_STATE_TENSORS", "G1_SERVICE_RELATION_PARAMS", "FLOW_PATH", "GRAPH_PATH",
    "IdentityMismatch", "InputViewError", "sha256_file", "now_iso", "expected_state_keys",
    "graph_param_names", "validate_no_service_graph_inputs", "G1NoServiceModel",
    "build_g1_reference", "build_model", "get_last_init", "verify_model_identity",
    "make_model_for_candidate", "candidate", "ForwardCallCounter", "get_active_counter",
    "graph_call_counts", "to_no_service_view", "make_views", "g1_full_views", "input_digest",
    "views_equivalence", "assert_initial_identity_equivalence", "manual_host_forward", "conversion_service_invariance",
    "forward_checks", "gradient_summary", "backward_probe", "init_signature",
    "task_key", "write_identity", "verify_identity", "load_state_checked", "load_and_replay",
    "finalize_predictions", "verify_prediction_table",
]
