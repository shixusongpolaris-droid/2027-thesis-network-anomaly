#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1_no_graph architecture contract, identity binding, forward/backward evidence,
prediction-schema export and checkpoint replay helpers (docs/119 §2/§3).

Read-only with respect to frozen M3 / M4-A / M4-B artifacts.  Every build/replay
asserts: class G1Model, architecture name G1_no_graph, graph_branch == False,
task identity (dataset/classes/flow_dim), exact 47 state keys, 91,109 registered
parameters.  The flow path is ELU(Linear(99,32)) -> LayerNorm -> Linear(32,5).
Only 3,429 parameters participate in the forward/backward computation; the graph
branch (87,680) exists for weight-key parity but is never executed.
"""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
ARCH = "G1_no_graph"
ARCH_CLASS = "G1Model"
ARCH_CONFIG = ROOT / "configs/p2/architecture.yaml"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PROB_COLS = ["p_" + c for c in CLASSES]
FOLDS = ["fold_a", "fold_b"]
SEEDS = [42, 2027, 3407]
TASK_REQUIRED_FIELDS = ["session", "record", "fold", "seed", "candidate", "avail_window", "window_key",
                        "y", "activity", "capture_batch"] + PROB_COLS + ["pred"]

REGISTERED_PARAMS = 91109
EXPECTED_STATE_TENSORS = 47
# The only parameters whose autograd graph participates when graph_branch == False.
FLOW_PARAM_NAMES = ["flow_encoder.weight", "flow_encoder.bias",
                    "norm.weight", "norm.bias", "classifier.weight", "classifier.bias"]
FLOW_PARAM_COUNTS = {"flow_encoder": 3200, "norm": 64, "classifier": 165}
PARTICIPATING_PARAMS = 3429          # 3200 + 64 + 165
GRAPH_PARAMS = 87680                 # conv1 + conv2 + graph_proj; constructed, never executed
FLOW_PATH = "ELU(Linear(99,32)) -> LayerNorm(32) -> Linear(32,5)"


class IdentityMismatch(RuntimeError):
    """Raised when model / checkpoint identity does not match G1_no_graph."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# State keys / model construction / identity
# ---------------------------------------------------------------------------
def expected_state_keys() -> List[str]:
    """G1_no_graph shares the exact G1 state-dict key order (47 tensors)."""
    from scripts.p2 import m4b_arch as ma
    keys = ma.expected_state_keys("G1")
    if len(keys) != EXPECTED_STATE_TENSORS:
        raise IdentityMismatch(f"programming error: {len(keys)} keys")
    return keys


def graph_param_names() -> List[str]:
    return [k for k in expected_state_keys() if k not in FLOW_PARAM_NAMES]


def build_model(flow_dim: int = 99, seed: int = 42, config: Path = ARCH_CONFIG) -> torch.nn.Module:
    """Build G1_no_graph with the seed applied immediately before construction."""
    from scripts.p2 import models as p2models
    torch.manual_seed(int(seed))
    model = p2models.build_model(
        str(config),
        metadata={"architecture": ARCH, "dataset": "public_5class", "flow_dim": int(flow_dim),
                  "node_dims": {"flow": int(flow_dim), "host": 2, "service": 3}},
    )
    return model


def verify_model_identity(model: torch.nn.Module) -> Dict[str, Any]:
    """Assert class/architecture/switch/task identity/keys/parameter partition."""
    problems: List[str] = []
    cls = type(model).__name__
    if cls != ARCH_CLASS:
        problems.append(f"class {cls} != {ARCH_CLASS}")
    if getattr(model, "architecture", None) != ARCH:
        problems.append(f"architecture {getattr(model, 'architecture', None)!r} != {ARCH!r}")
    if getattr(model, "graph_branch", True) is not False:
        problems.append(f"graph_branch {getattr(model, 'graph_branch', None)!r} is not False")
    if getattr(model, "dataset", None) != "public_5class":
        problems.append(f"dataset {getattr(model, 'dataset', None)!r} != public_5class")
    if list(getattr(model, "class_names", [])) != CLASSES:
        problems.append(f"class_names {getattr(model, 'class_names', None)!r} != {CLASSES}")
    if int(getattr(model, "num_classes", -1)) != 5:
        problems.append(f"num_classes {getattr(model, 'num_classes', None)!r} != 5")
    dims = getattr(model, "dims", {}) or {}
    if int(dims.get("flow", -1)) != 99:
        problems.append(f"flow dim {dims.get('flow')} != 99")
    if not hasattr(model, "flow_encoder") or not isinstance(model.flow_encoder, torch.nn.Linear):
        problems.append("flow_encoder missing")
    else:
        if tuple(model.flow_encoder.weight.shape) != (32, 99):
            problems.append(f"flow_encoder.weight shape {tuple(model.flow_encoder.weight.shape)} != (32,99)")
    keys = list(model.state_dict().keys())
    want = expected_state_keys()
    if keys != want:
        problems.append(f"state keys mismatch: n={len(keys)} extra={[k for k in keys if k not in want][:3]} "
                        f"missing={[k for k in want if k not in keys][:3]}")
    named = dict(model.named_parameters())
    n_params = int(sum(int(p.numel()) for p in named.values()))
    if n_params != REGISTERED_PARAMS:
        problems.append(f"n_params {n_params} != {REGISTERED_PARAMS}")
    flow_n = int(sum(int(named[k].numel()) for k in FLOW_PARAM_NAMES if k in named))
    graph_names = graph_param_names()
    graph_n = int(sum(int(named[k].numel()) for k in graph_names if k in named))
    if flow_n != PARTICIPATING_PARAMS:
        problems.append(f"flow-path params {flow_n} != {PARTICIPATING_PARAMS}")
    if graph_n != GRAPH_PARAMS:
        problems.append(f"graph-branch params {graph_n} != {GRAPH_PARAMS}")
    if flow_n + graph_n != n_params:
        problems.append("flow + graph partition does not equal registered params")
    if problems:
        raise IdentityMismatch("G1_no_graph identity check failed: " + "; ".join(problems))
    return {
        "architecture": ARCH, "class": cls, "graph_branch": False, "task_identity":
            {"dataset": "public_5class", "class_names": CLASSES, "num_classes": 5, "flow_dim": 99},
        "n_params_registered": n_params, "n_params_participating": flow_n,
        "n_params_unused_graph_branch": graph_n,
        "param_partition": {"flow_encoder": 3200, "norm": 64, "classifier": 165,
                            "graph_branch": graph_n, "registered_total": n_params},
        "n_state_tensors": len(keys),
        "state_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
        "flow_path": FLOW_PATH,
        "flow_param_names": FLOW_PARAM_NAMES,
        "graph_param_names": graph_names,
    }


def make_model_for_candidate(candidate: Mapping[str, Any], flow_dim: int, seed: int) -> torch.nn.Module:
    """Factory for the M3 training loop: explicit architecture + identity assert + hooks."""
    cid = str(candidate.get("id"))
    arch = candidate.get("architecture")
    if cid != ARCH or arch != ARCH:
        raise IdentityMismatch(f"refusing candidate id={cid!r} architecture={arch!r}; only {ARCH} allowed")
    if candidate.get("model") != "gat":
        raise IdentityMismatch(f"refusing model {candidate.get('model')!r}")
    model = build_model(flow_dim=flow_dim, seed=int(seed))
    verify_model_identity(model)
    global _ACTIVE_COUNTER
    _ACTIVE_COUNTER = ForwardCallCounter(model)
    return model


def assert_initial_identity_equivalence(seed: int = 42, flow_dim: int = 99) -> Dict[str, Any]:
    """Same seed initializes G1 and G1_no_graph separately; compare tensors."""
    from scripts.p2 import models as p2models

    def _build(arch: str) -> torch.nn.Module:
        torch.manual_seed(int(seed))
        return p2models.build_model(
            str(ARCH_CONFIG),
            metadata={"architecture": arch, "dataset": "public_5class", "flow_dim": int(flow_dim),
                      "node_dims": {"flow": int(flow_dim), "host": 2, "service": 3}},
        )

    g1 = _build("G1")
    ng = _build(ARCH)
    verify_model_identity(ng)
    if getattr(g1, "architecture", None) != "G1" or getattr(g1, "graph_branch", None) is not True:
        raise IdentityMismatch("G1 reference model did not build with graph_branch=True")
    keys = ["flow_encoder.weight", "flow_encoder.bias", "norm.weight", "norm.bias",
            "classifier.weight", "classifier.bias"]
    g1s = g1.state_dict(); ngs = ng.state_dict()
    per_key = {k: bool(torch.equal(g1s[k], ngs[k])) for k in keys}
    all_equal = {k: bool(torch.equal(g1s[k], ngs[k])) for k in g1s}
    same_seed_but_different = False
    if not all(per_key.values()):
        raise IdentityMismatch(f"initial tensor mismatch between G1 and G1_no_graph: {per_key}")
    return {"seed": int(seed), "flow_path_keys_equal": per_key,
            "all_47_state_tensors_equal": bool(all(all_equal.values())),
            "state_keys_identical": list(g1s.keys()) == list(ngs.keys()),
            "note": "same seed, separate independent builds; flow encoder/LayerNorm/classifier initial tensors identical"}


# ---------------------------------------------------------------------------
# Forward hooks: prove the graph branch is never executed (train or val)
# ---------------------------------------------------------------------------
_ACTIVE_COUNTER: Optional["ForwardCallCounter"] = None


class ForwardCallCounter:
    """Forward-hook counters attached to one model; separates train vs val calls."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.counts: Dict[str, Dict[str, int]] = {}
        self._handles: List[Any] = []
        self._attach()

    def _inc(self, key: str) -> None:
        phase = "train" if bool(self.model.training) else "val"
        d = self.counts.setdefault(key, {"train": 0, "val": 0})
        d[phase] += 1

    def _attach(self) -> None:
        for name, mod in self.model.named_modules():
            cn = type(mod).__name__
            if cn == "GATConv":
                self._handles.append(mod.register_forward_hook(lambda m, i, o: self._inc("GATConv")))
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

    def snapshot(self) -> Dict[str, Dict[str, int]]:
        return copy.deepcopy(self.counts)

    def reset(self) -> None:
        self.counts.clear()

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def get_active_counter() -> Optional[ForwardCallCounter]:
    return _ACTIVE_COUNTER


def _zero_counts(fields: Sequence[str]) -> Dict[str, Dict[str, int]]:
    return {f: {"train": 0, "val": 0} for f in fields}


def graph_call_counts(counter: ForwardCallCounter) -> Dict[str, Dict[str, int]]:
    snap = counter.snapshot()
    out = {}
    for key in ("GATConv", "graph_encoder_conv", "graph_proj", "flow_encoder", "norm", "classifier", "model_forward"):
        out[key] = dict(snap.get(key, {"train": 0, "val": 0}))
    return out


# ---------------------------------------------------------------------------
# Forward path checks: hooks, manual pure-flow logits, graph-input invariance
# ---------------------------------------------------------------------------
def _manual_flow_logits(model: torch.nn.Module, x_flow: torch.Tensor) -> torch.Tensor:
    h = F.elu(model.flow_encoder(x_flow))
    z = model.norm(h)
    return model.classifier(z)


def _changed_legal_graph(view: Mapping[str, Any], flow_idx: int = 0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Change host features and legally remove all host edges of one flow.

    Keeps nodes in place (no node deletion) and keeps a non-empty legal graph:
    per-flow flow->host count goes from 2 to 0 (allowed 0/2) and the reverse
    host->flow multiset is filtered identically; service edges are untouched.
    """
    new = dict(view)
    x_dict = {k: v.clone() for k, v in view["x_dict"].items()}
    x_dict["host"] = x_dict["host"] + 1.25
    edges = {k: v.clone() for k, v in view["edge_index_dict"].items()}
    before = {str(k): int(v.shape[1]) for k, v in edges.items()}
    fwd = ("flow", "to", "host")
    rev = ("host", "rev_to", "flow")
    if fwd in edges:
        keep_fwd = edges[fwd][0] != int(flow_idx)
        edges[fwd] = edges[fwd][:, keep_fwd].contiguous()
    if rev in edges:
        keep_rev = edges[rev][1] != int(flow_idx)
        edges[rev] = edges[rev][:, keep_rev].contiguous()
    new["x_dict"] = x_dict
    new["edge_index_dict"] = edges
    info = {"flow_idx": int(flow_idx), "host_feature_shift": 1.25,
            "edges_before": before, "edges_after": {str(k): int(v.shape[1]) for k, v in edges.items()},
            "nodes_kept": {k: int(v.shape[0]) for k, v in x_dict.items()}}
    return new, info


def forward_checks(model: torch.nn.Module, view: Mapping[str, Any], flow_idx: int = 0) -> Dict[str, Any]:
    """Eval-mode forward: hook counts, manual pure-flow match, graph-input invariance."""
    verify_model_identity(model)
    model.eval()
    counter = ForwardCallCounter(model)
    x = view["x_dict"]; e = view["edge_index_dict"]
    with torch.no_grad():
        logits = model(x, e)
        manual = _manual_flow_logits(model, x["flow"])
        max_diff_manual = float((logits - manual).abs().max().item())
        d1 = model(x, e, debug=True)
        graph_proj_norm = float(d1["graph_proj"].abs().max().item())
        h_graph_norm = float(d1["h_graph"].abs().max().item())
        changed, change_info = _changed_legal_graph(view, flow_idx)
        try:
            logits2 = model(changed["x_dict"], changed["edge_index_dict"])
            changed_valid = True
        except Exception as exc:  # noqa: BLE001
            changed_valid = False
            logits2 = None
            change_info["validation_error"] = f"{type(exc).__name__}: {exc}"
        if logits2 is not None:
            max_diff_changed = float((logits - logits2).abs().max().item())
            bitwise_equal = bool(torch.equal(logits, logits2))
        else:
            max_diff_changed = None
            bitwise_equal = False
    counts = graph_call_counts(counter)
    counter.detach()
    graph_calls = {k: v for k, v in counts.items() if k in ("GATConv", "graph_encoder_conv", "graph_proj")}
    graph_zero = all(v["train"] == 0 and v["val"] == 0 for v in graph_calls.values())
    flow_called = all(counts[k]["val"] >= 1 for k in ("flow_encoder", "norm", "classifier", "model_forward"))
    ok = bool(graph_zero and flow_called and max_diff_manual <= 1e-7 and graph_proj_norm == 0.0
              and h_graph_norm == 0.0 and changed_valid and max_diff_changed is not None
              and max_diff_changed <= 1e-7)
    return {
        "passed": ok, "hook_counts": counts, "graph_branch_calls_zero": bool(graph_zero),
        "flow_path_called": bool(flow_called), "max_abs_diff_vs_manual_pure_flow_logits": max_diff_manual,
        "debug_graph_proj_max_abs": graph_proj_norm, "debug_h_graph_max_abs": h_graph_norm,
        "changed_legal_graph_output_max_abs_diff": max_diff_changed,
        "changed_legal_graph_output_bitwise_equal": bitwise_equal,
        "changed_legal_graph_valid": bool(changed_valid), "changed_graph_info": change_info,
        "n_flows": int(x["flow"].shape[0]),
        "note": "eval mode; graph inputs changed (host features +1.25, flow[0] host edges removed as 2->0, reverse filtered); "
                "nodes/edges kept so input interface stays legal; flow features fixed",
    }


# ---------------------------------------------------------------------------
# Backward / parameter participation / update checks
# ---------------------------------------------------------------------------
def gradient_summary(model: torch.nn.Module) -> Dict[str, Any]:
    """Grad norms by parameter; classify participating vs unused graph parameters."""
    grads: Dict[str, Optional[float]] = {}
    for name, p in model.named_parameters():
        g = p.grad
        grads[name] = None if g is None else float(g.detach().double().norm().item())
    flow = {k: grads.get(k) for k in FLOW_PARAM_NAMES}
    graph = {k: grads.get(k) for k in graph_param_names()}
    flow_present = all(v is not None and np.isfinite(v) and v > 1e-12 for v in flow.values())
    graph_unused = all(v is None or (np.isfinite(v) and v == 0.0) for v in graph.values())
    n_grad_params = int(sum(int(p.numel()) for n, p in model.named_parameters() if grads.get(n) is not None))
    n_grad_nonzero = int(sum(int(p.numel()) for n, p in model.named_parameters()
                             if grads.get(n) is not None and grads[n] > 0))
    return {
        "flow_branch_grads": flow, "graph_branch_grads": graph,
        "flow_grads_all_present_nonzero_finite": bool(flow_present),
        "graph_grads_all_none_or_zero": bool(graph_unused),
        "n_params_registered": int(sum(int(p.numel()) for p in model.parameters())),
        "n_params_with_grad_tensor": n_grad_params,
        "n_params_with_nonzero_grad": n_grad_nonzero,
        "n_params_participating_expected": PARTICIPATING_PARAMS,
        "n_params_unused_graph_expected": GRAPH_PARAMS,
        "n_flow_tensors": len(FLOW_PARAM_NAMES), "n_graph_tensors": len(graph_param_names()),
    }


def backward_probe(model: torch.nn.Module, item: Mapping[str, Any], *, step: bool = False,
                   lr: float = 0.005, weight_decay: float = 1e-4) -> Dict[str, Any]:
    """One forward/backward (optionally Adam step) on a batch; verify branch gradients
    and that an update (incl. weight decay) never touches graph-branch parameters."""
    verify_model_identity(model)
    model.train()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    opt.zero_grad(set_to_none=True)
    logits_all = model(item["x_dict"], item["edge_index_dict"])
    sup_idx = item.get("sup_idx")
    logits = logits_all[sup_idx] if sup_idx is not None else logits_all
    y = item["y"]
    loss = F.cross_entropy(logits, y)
    loss.backward()
    grad = gradient_summary(model)
    updates: Dict[str, Any] = {}
    if step:
        opt.step()
        after = {n: p.detach().clone() for n, p in model.named_parameters()}
        flow_delta = {k: float((after[k] - before[k]).abs().max().item()) for k in FLOW_PARAM_NAMES}
        graph_delta = {k: float((after[k] - before[k]).abs().max().item()) for k in graph_param_names()}
        graph_bitwise = {k: bool(torch.equal(before[k], after[k])) for k in graph_param_names()}
        flow_bitwise = {k: bool(torch.equal(before[k], after[k])) for k in FLOW_PARAM_NAMES}
        updates = {
            "step_taken": True, "lr": float(lr), "weight_decay": float(weight_decay),
            "flow_max_abs_delta": flow_delta, "graph_max_abs_delta": graph_delta,
            "graph_params_bitwise_unchanged": bool(all(graph_bitwise.values())),
            "flow_params_any_changed": bool(any(not v for v in flow_bitwise.values())),
            "graph_params_unchanged_after_adam_incl_weight_decay": bool(all(graph_bitwise.values())),
            "flow_params_changed": {k: not v for k, v in flow_bitwise.items()},
            "param_digest_before": _param_digest(before), "param_digest_after": _param_digest(after),
        }
    ok = bool(grad["flow_grads_all_present_nonzero_finite"] and grad["graph_grads_all_none_or_zero"]
              and grad["n_params_with_nonzero_grad"] == PARTICIPATING_PARAMS
              and grad["n_params_registered"] == REGISTERED_PARAMS)
    if step:
        ok = bool(ok and updates["graph_params_bitwise_unchanged"] and updates["flow_params_any_changed"])
    support = torch.bincount(y, minlength=5).cpu().tolist()
    return {"passed": ok, "loss": float(loss.detach().item()), "n_forward_rows": int(logits.shape[0]),
            "y_support": {str(i): int(c) for i, c in enumerate(support)},
            "gradient": grad, "update": updates}


def _param_digest(params: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(params):
        h.update(k.encode()); h.update(np.ascontiguousarray(params[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def synthetic_backward_check(seed: int = 42) -> Dict[str, Any]:
    """Non-degenerate synthetic graph batch: backward + Adam step evidence."""
    from scripts.p2 import synthetic_graph as sg
    g = sg.micro_graph(flow_dim=99, seed=seed)
    n = g.n_flows
    y = torch.arange(n, dtype=torch.long) % 5
    item = {"x_dict": g.x_dict, "edge_index_dict": g.edges("legacy"), "y": y,
            "sup_idx": torch.arange(n, dtype=torch.long)}
    model = build_model(seed=seed)
    res = backward_probe(model, item, step=True)
    res["synthetic"] = {"n_flows": n, "n_hosts": g.n_hosts, "n_services": g.n_services,
                        "edge_counts": {str(k): int(v.shape[1]) for k, v in g.edges("legacy").items()},
                        "labels": y.tolist()}
    return res


# ---------------------------------------------------------------------------
# Identity / replay binding
# ---------------------------------------------------------------------------
def graph_init_signature(seed: int) -> str:
    """SHA-256 of the seed-initialized graph-branch tensors of G1_no_graph.

    A genuine G1_no_graph training run never updates the graph branch (grad None,
    weight decay does not touch it), so its saved graph tensors are bitwise equal
    to this signature.  A trained G1 checkpoint differs and is refused.
    """
    m = build_model(seed=int(seed))
    named = dict(m.named_parameters())
    h = hashlib.sha256()
    for k in graph_param_names():
        h.update(k.encode())
        h.update(np.ascontiguousarray(named[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def check_graph_params_initial(state: Mapping[str, Any], seed: int) -> Dict[str, Any]:
    """Check checkpoint graph-branch tensors are bitwise equal to seed initialization."""
    fresh = build_model(seed=int(seed))
    named = dict(fresh.named_parameters())
    bad = []
    for k in graph_param_names():
        v = state.get(k)
        if v is None or not torch.equal(v.detach().cpu(), named[k].detach().cpu()):
            bad.append(k)
    return {"graph_params_match_seed_initialization": len(bad) == 0,
            "mismatched_graph_tensors": bad[:8], "n_graph_tensors_checked": len(graph_param_names()),
            "graph_init_sha256": graph_init_signature(int(seed))}


def task_key(fold: str, seed: int, protocol_sha256: str, run_id: str) -> str:
    payload = "|".join([ARCH, str(fold), str(int(seed)), str(protocol_sha256), str(run_id)])
    return hashlib.sha256(payload.encode()).hexdigest()


def input_digest(views_fit: Sequence[Mapping[str, Any]], views_val: Sequence[Mapping[str, Any]]) -> str:
    from scripts.p2 import m4b_arch as ma
    return hashlib.sha256((ma.views_digest(views_fit) + "|" + ma.views_digest(views_val)).encode()).hexdigest()


def make_views(data: Mapping[str, Any], fold: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from scripts.p2 import m3_train as m3t
    cand = candidate()
    vf, vv, _ = m3t.build_view_pair(data["folds"][fold]["graphs_fit"], data["folds"][fold]["graphs_val"], cand)
    return vf, vv


def candidate() -> Dict[str, Any]:
    return {"id": ARCH, "architecture": ARCH, "model": "gat", "family": "M4-B-no-graph",
            "parent": "G1", "input": "full99", "loss": "ce", "selector": "pooled",
            "training_order": "fixed", "service_view": "zero_attrs", "expected_params": REGISTERED_PARAMS}


def write_identity(path: Path, *, fold: str, seed: int, protocol_sha256: str, input_digest: str,
                   weight_sha256: str, run_id: str, task_key_value: str,
                   extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    payload = {
        "architecture": ARCH, "architecture_class": ARCH_CLASS, "graph_branch": False,
        "flow_path": FLOW_PATH, "task": {"fold": fold, "seed": int(seed)},
        "fold": fold, "seed": int(seed), "protocol_sha256": protocol_sha256,
        "input_digest": input_digest, "weight_sha256": weight_sha256,
        "run_id": run_id, "task_key": task_key_value, "dataset": "public_5class",
        "class_names": CLASSES, "flow_dim": 99,
        "n_params_registered": REGISTERED_PARAMS, "n_params_participating": PARTICIPATING_PARAMS,
        "n_params_unused_graph_branch": GRAPH_PARAMS, "n_state_tensors": EXPECTED_STATE_TENSORS,
        "graph_params_untrained": True, "graph_init_sha256": graph_init_signature(int(seed)),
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
    """Refuse any architecture/switch/fold/seed/protocol/input/weight mismatch."""
    problems: List[str] = []
    if identity.get("architecture") != ARCH:
        problems.append(f"architecture {identity.get('architecture')!r} != {ARCH!r}")
    if identity.get("graph_branch") is not False:
        problems.append(f"graph_branch {identity.get('graph_branch')!r} is not False")
    if identity.get("fold") != str(fold) or int(identity.get("seed", -1)) != int(seed):
        problems.append(f"fold/seed {identity.get('fold')}/{identity.get('seed')} != {fold}/{seed}")
    if identity.get("protocol_sha256") != protocol_sha256:
        problems.append("protocol_sha256 mismatch")
    if identity.get("weight_sha256") != weight_sha256:
        problems.append("weight_sha256 mismatch (checkpoint file changed or wrong weight)")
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
    if identity.get("graph_params_untrained") is not True:
        problems.append("graph_params_untrained flag is not true")
    if identity.get("graph_init_sha256") is not None and identity.get("graph_init_sha256") != graph_init_signature(int(seed)):
        problems.append("graph_init_sha256 mismatch (graph-branch tensors not seed-initialized)")
    if problems:
        raise IdentityMismatch("identity binding failed: " + "; ".join(problems))


def load_and_replay(ckpt_path: Path, identity_path: Path, views_val: Sequence[Mapping[str, Any]],
                    *, fold: str, seed: int, protocol_sha256: str, run_id: str,
                    input_digest_value: Optional[str] = None,
                    require_identity: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reload a G1_no_graph checkpoint into a fresh model and replay validation.

    The checkpoint is bound by a sidecar identity JSON; a G1 checkpoint or a
    checkpoint whose file hash changed is refused (identical state keys are not
    enough to identify the model).
    """
    from scripts.p2 import m3_models as mmodel
    if not ckpt_path.exists():
        raise IdentityMismatch(f"checkpoint missing: {ckpt_path}")
    weight_sha = sha256_file(ckpt_path)
    ident: Dict[str, Any] = {}
    if identity_path.exists():
        ident = json.loads(identity_path.read_text(encoding="utf-8"))
        verify_identity(ident, fold=fold, seed=seed, protocol_sha256=protocol_sha256,
                        weight_sha256=weight_sha, run_id=run_id, input_digest_value=input_digest_value)
    elif require_identity:
        raise IdentityMismatch(f"identity file missing for {ckpt_path.name}: cannot distinguish G1 from G1_no_graph weights")
    model = build_model(seed=int(seed))
    contract = verify_model_identity(model)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise IdentityMismatch(f"{ckpt_path}: checkpoint is not a state_dict")
    keys = list(state.keys())
    want = expected_state_keys()
    if keys != want:
        raise IdentityMismatch(f"{ckpt_path.name}: checkpoint keys mismatch: extra={[k for k in keys if k not in want][:5]} "
                               f"missing={[k for k in want if k not in keys][:5]}")
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:  # noqa: BLE001
        raise IdentityMismatch(f"{ckpt_path.name}: load_state_dict failed: {exc}") from exc
    verify_model_identity(model)
    graph_check = check_graph_params_initial(state, int(seed))
    if not graph_check["graph_params_match_seed_initialization"]:
        raise IdentityMismatch(
            "checkpoint graph-branch tensors differ from seed initialization: not an untrained-graph "
            f"G1_no_graph checkpoint (G1 trained weights or wrong seed); mismatched={graph_check['mismatched_graph_tensors'][:3]}")
    model.eval()
    items = mmodel._prepare_items(views_val, "gat")
    rep = mmodel._eval_views(model, items, "gat")
    return rep, {"model": contract, "checkpoint": str(ckpt_path), "checkpoint_sha256": weight_sha,
                 "identity": ident, "state_keys": len(keys), "graph_branch_untrained_check": graph_check}


# ---------------------------------------------------------------------------
# Prediction schema / per-key verification
# ---------------------------------------------------------------------------
def finalize_predictions(pred_path: Path, manifest: "Any", fold: str, seed: int,
                         actual_export: Optional["Any"] = None,
                         n_total_flows: Optional[int] = None,
                         n_context_flows: Optional[int] = None) -> Dict[str, Any]:
    """Attach avail_window and rewrite per-run predictions with explicit fields.

    Required field order: session, record, fold, seed, candidate, avail_window,
    window_key, y, activity, capture_batch, p_Normal, p_Scan, p_DoS/DDoS,
    p_BruteForce, p_WebAttack, pred.  Per key verify window/label/activity/batch
    and that every row is a supervised (mask=1) validation flow.
    """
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
    res["missing"] = int(len(km - kp))
    res["extra"] = int(len(kp - km))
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
        res["actual_supervised_missing"] = int(len(ak - pk))
        res["actual_supervised_extra"] = int(len(pk - ak))
        res["actual_supervised_n"] = int(len(ak))
        res["mask_supervised_all_rows"] = bool(res["mask_supervised_all_rows"] and ak == pk and len(ak) == len(d))
    if n_total_flows is not None:
        res["n_window_flow_nodes"] = int(n_total_flows)
        res["n_supervised_rows"] = int(len(d))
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
    """Standalone per-key verification of a saved prediction table."""
    import pandas as pd
    d = pd.read_parquet(pred_path)
    out: Dict[str, Any] = {"columns": list(d.columns), "has_required_columns": list(d.columns) == TASK_REQUIRED_FIELDS,
                           "n": int(len(d))}
    sub = manifest[manifest["fold"].astype(str) == fold].copy()
    sub["session"] = sub.session.astype(str); sub["record"] = sub.record.astype(int)
    d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
    keys_p = set(zip(d["session"], d["record"])); keys_m = set(zip(sub["session"], sub["record"]))
    out.update({
        "missing": int(len(keys_m - keys_p)), "extra": int(len(keys_p - keys_m)),
        "duplicate": int(d.duplicated(["session", "record"]).sum()),
        "candidate_ok": bool((d["candidate"].astype(str) == candidate_id).all()) if "candidate" in d else False,
        "seed_ok": bool((d["seed"].astype(int) == int(seed)).all()) if "seed" in d else False,
        "fold_ok": bool((d["fold"].astype(str) == fold).all()) if "fold" in d else False,
    })
    m = d.merge(sub[["session", "record", "fold", "avail_window", "window_key", "y", "activity", "capture_batch"]],
                on=["session", "record"], how="inner", suffixes=("", "_man"), validate="one_to_one")
    for field in ("fold", "avail_window", "window_key", "y", "activity", "capture_batch"):
        a = m[field].astype(str) if field in ("fold", "avail_window", "window_key", "activity", "capture_batch") else m[field].astype(int)
        b = m[field + "_man"].astype(str) if field in ("fold", "avail_window", "window_key", "activity", "capture_batch") else m[field + "_man"].astype(int)
        out[f"{field}_mismatch"] = int((a.to_numpy() != b.to_numpy()).sum())
    probs = d[PROB_COLS].to_numpy(dtype=np.float64)
    out["probs_finite"] = bool(np.isfinite(probs).all())
    out["max_prob_sum_dev"] = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    out["pred_argmax_mismatch"] = int((probs.argmax(axis=1).astype(int) != d["pred"].to_numpy(dtype=int)).sum())
    out["passed"] = bool(
        out["has_required_columns"] and out["missing"] == 0 and out["extra"] == 0 and out["duplicate"] == 0
        and out["candidate_ok"] and out["seed_ok"] and out["fold_ok"]
        and all(out[f"{f}_mismatch"] == 0 for f in ("fold", "avail_window", "window_key", "y", "activity", "capture_batch"))
        and out["probs_finite"] and out["max_prob_sum_dev"] <= 1e-5 and out["pred_argmax_mismatch"] == 0
        and "avail_window" in d.columns)
    return out


__all__ = [
    "ARCH", "ARCH_CLASS", "CLASSES", "PROB_COLS", "FOLDS", "SEEDS", "TASK_REQUIRED_FIELDS",
    "REGISTERED_PARAMS", "EXPECTED_STATE_TENSORS", "FLOW_PARAM_NAMES", "FLOW_PARAM_COUNTS",
    "PARTICIPATING_PARAMS", "GRAPH_PARAMS", "FLOW_PATH", "IdentityMismatch",
    "sha256_file", "now_iso", "expected_state_keys", "graph_param_names", "build_model",
    "verify_model_identity", "make_model_for_candidate", "assert_initial_identity_equivalence",
    "ForwardCallCounter", "get_active_counter", "graph_call_counts", "forward_checks",
    "gradient_summary", "backward_probe", "synthetic_backward_check", "task_key", "input_digest",
    "make_views", "candidate", "write_identity", "verify_identity", "load_and_replay",
    "graph_init_signature", "check_graph_params_initial",
    "finalize_predictions", "verify_prediction_table",
]
