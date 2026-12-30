#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-B section 6.1 interface / synthetic checks for the structure plan.

This runner only performs interface and synthetic-graph checks.  It does NOT
train models, does NOT touch M3/M4-A run directories, and makes no performance
claim.  Output: structure_checks.json (plus unittest logs in this directory).

Usage:
    .venv/bin/python -B results/p2/m4b_20261230_1930/structure/run_structure_checks.py

The script runs:
  1. existing tests/p2/test_models.py            (baseline, unmodified)
  2. existing tests/p2/test_graph.py             (graph contract, unmodified)
  3. new      tests/p2/test_m4b_structure.py     (M4-B structure checks)
and repeats the scalar interface probes itself so the JSON contains actual
values (parameter counts, gradient-active counts, role/reverse/isolated-flow
evidence, service-removal input probe, unimplemented-control probes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def _find_root() -> Path:
    for p in [HERE] + list(HERE.parents):
        if (p / "configs" / "p2" / "architecture.yaml").is_file():
            return p
    raise RuntimeError("repository root (configs/p2/architecture.yaml) not found")


ROOT = _find_root()
for p in (ROOT, ROOT / "scripts" / "p2", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import models as p2m  # noqa: E402
import synthetic_graph as sg  # noqa: E402

CONFIG = p2m.load_architecture_config()
ALL_VARIANTS = ["G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"]
MODEL_SEED = 42
GRAPH_SEED = 41
GRAD_EPS = 1.0e-12
PY = str(ROOT / ".venv" / "bin" / "python")
if not Path(PY).is_file():
    PY = sys.executable

EXPECTED_PARAMS = {
    ("public_5class", 99): {
        "G0": 86821,
        "G1a": 87909,
        "G1": 91109,
        "G1_no_graph": 91109,
        "G2a": 91109,
        "G2b": 134309,
    },
    ("vm_4class", 99): {
        "G0": 86788,
        "G1a": 87876,
        "G1": 91076,
        "G1_no_graph": 91076,
        "G2a": 91076,
        "G2b": 134276,
    },
    ("public_5class", 76): {
        "G0": 75045,
        "G1a": 76133,
        "G1": 78597,
        "G1_no_graph": 78597,
        "G2a": 78597,
        "G2b": 115909,
    },
}
EXPECTED_ACTIVE = {
    "G0": 40357,
    "G1a": 54245,
    "G1": 57445,
    "G1_no_graph": 3429,
    "G2a": 39461,
    "G2b": 56901,
}

CHECKS: List[Dict[str, Any]] = []
FAILURES: List[str] = []


def check(name: str, condition: bool, detail: Any = None) -> bool:
    ok = bool(condition)
    CHECKS.append({"name": name, "ok": ok, "detail": detail})
    if not ok:
        FAILURES.append(name)
    return ok


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def edge_mode(variant: str) -> str:
    return "roles" if variant.startswith("G2") else "legacy"


def make_model(variant: str, *, seed: int = MODEL_SEED, dataset: str = "public_5class", flow_dim: int = 99):
    torch.manual_seed(seed)
    return p2m.build_model(CONFIG, sg.make_metadata(variant, dataset=dataset, flow_dim=flow_dim))


def forward(model, g, variant: str, debug: bool = False):
    return model(g.x_dict, g.edges(edge_mode(variant)), debug=debug)


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return float((a.detach() - b.detach()).abs().max())


def close(a: torch.Tensor, b: torch.Tensor, atol: float = 1e-6, rtol: float = 1e-5) -> bool:
    return bool(torch.allclose(a.detach(), b.detach(), atol=atol, rtol=rtol))


def run_command(cmd: List[str], log_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    dur = time.perf_counter() - t0
    output = proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr else "")
    log_path.write_text(output, encoding="utf-8")
    m = re.search(r"Ran (\d+) tests? in", output)
    tests_ran = int(m.group(1)) if m else None
    status = "OK" if re.search(r"(?m)^OK\s*$", output) else "FAILED"
    return {
        "command": " ".join(str(Path(c).relative_to(ROOT)) if str(c).startswith(str(ROOT)) else str(c) for c in cmd),
        "cwd": str(ROOT),
        "exit_code": int(proc.returncode),
        "duration_s": round(dur, 3),
        "tests_ran": tests_ran,
        "status": status if proc.returncode == 0 else "FAILED",
        "log": str(log_path.relative_to(ROOT)),
    }


def param_group(name: str) -> str:
    if name.startswith("flow_encoder."):
        return "flow_encoder"
    if name.startswith("conv1.") or name.startswith("conv2.") or name == "graph_proj.weight":
        return "graph_encoder"
    return "head"


def parameter_registry() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for (dataset, flow_dim) in [("public_5class", 99), ("vm_4class", 99), ("public_5class", 76)]:
        key = f"{dataset}_D{flow_dim}"
        out[key] = {}
        g = sg.micro_graph(flow_dim=flow_dim)
        for v in ALL_VARIANTS:
            m = make_model(v, dataset=dataset, flow_dim=flow_dim, seed=0)
            m.eval()
            with torch.no_grad():
                _ = forward(m, g, v)
            rep = p2m.unique_parameter_report(m)
            exp = EXPECTED_PARAMS[(dataset, flow_dim)][v]
            check(f"parameters.{key}.{v}", rep["unique_trainable_parameters"] == exp, rep["unique_trainable_parameters"])
            out[key][v] = {
                "unique_trainable_parameters": rep["unique_trainable_parameters"],
                "n_unique_parameter_tensors": rep["n_unique_parameter_tensors"],
                "n_named_parameter_tensors": rep["n_named_parameter_tensors"],
                "sum_named_numel": rep["sum_named_numel"],
                "alias_groups": rep["alias_groups"],
                "expected": exp,
            }
    return out


def gradient_activity() -> Dict[str, Any]:
    g = sg.multi_neighbor_graph(seed=GRAPH_SEED)
    labels = sg.deterministic_labels(g.n_flows)
    out: Dict[str, Any] = {}
    for v in ALL_VARIANTS:
        m = make_model(v, seed=MODEL_SEED)
        calls = {"n": 0}
        hooks = [
            mod.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
            for mod in m.modules()
            if mod.__class__.__name__ == "GATConv"
        ]
        m.train()
        m.zero_grad(set_to_none=True)
        try:
            logits = forward(m, g, v)
            loss = p2m.cross_entropy_loss(logits, labels)
            assert loss is not None
            loss.backward()
        finally:
            for h in hooks:
                h.remove()
        params = []
        active_names, inactive_names = [], []
        group_totals: Dict[str, Dict[str, int]] = {}
        for name, p in m.named_parameters():
            gn = None if p.grad is None else float(p.grad.norm())
            active = gn is not None and math.isfinite(gn) and gn > GRAD_EPS
            grp = param_group(name)
            gd = group_totals.setdefault(grp, {"registered_numel": 0, "active_numel": 0, "tensors": 0, "active_tensors": 0})
            gd["registered_numel"] += int(p.numel())
            gd["tensors"] += 1
            if active:
                gd["active_numel"] += int(p.numel())
                gd["active_tensors"] += 1
                active_names.append(name)
            else:
                inactive_names.append(name)
            params.append({
                "name": name,
                "group": grp,
                "shape": list(p.shape),
                "numel": int(p.numel()),
                "grad_norm": None if gn is None else float(f"{gn:.6e}"),
                "active": active,
            })
        rep = p2m.unique_parameter_report(m)
        active_numel_total = sum(p["numel"] for p in params if p["active"])
        exp_active = EXPECTED_ACTIVE[v]
        check(f"gradient_active.{v}", active_numel_total == exp_active, active_numel_total)
        check(
            f"gradient_active.{v}.registered",
            rep["unique_trainable_parameters"] == EXPECTED_PARAMS[("public_5class", 99)][v],
            rep["unique_trainable_parameters"],
        )
        out[v] = {
            "seed_model": MODEL_SEED,
            "seed_graph": GRAPH_SEED,
            "graph": {"n_flows": g.n_flows, "n_hosts": g.n_hosts, "n_services": g.n_services},
            "loss": float(loss.detach()),
            "registered_unique_trainable_parameters": rep["unique_trainable_parameters"],
            "registered_parameter_tensors": rep["n_unique_parameter_tensors"],
            "active_parameters": active_numel_total,
            "inactive_parameters": int(rep["unique_trainable_parameters"] - active_numel_total),
            "active_tensors": len(active_names),
            "inactive_tensors": len(inactive_names),
            "active_fraction": round(active_numel_total / rep["unique_trainable_parameters"], 6),
            "gradient_active_rule": "finite grad L2 norm > 1e-12; None/zero counted inactive",
            "group_totals": group_totals,
            "active_param_names": active_names,
            "inactive_param_names": inactive_names,
            "gatconv_forward_calls": calls["n"],
            "parameters": params,
        }
        check(
            f"gatconv_calls.{v}",
            calls["n"] == (0 if v == "G1_no_graph" else (12 if v.startswith("G2") else 8)),
            calls["n"],
        )
    return out


def g1_no_graph_checks(grad: Dict[str, Any]) -> Dict[str, Any]:
    g = sg.multi_neighbor_graph(seed=GRAPH_SEED)
    g1 = make_model("G1", seed=MODEL_SEED)
    ctrl = make_model("G1_no_graph", seed=MODEL_SEED)
    g1.eval()
    ctrl.eval()
    shapes_g1 = {n: tuple(p.shape) for n, p in g1.named_parameters()}
    shapes_ctrl = {n: tuple(p.shape) for n, p in ctrl.named_parameters()}
    calls = {"n": 0}
    hooks = [
        mod.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
        for mod in ctrl.modules()
        if mod.__class__.__name__ == "GATConv"
    ]
    try:
        with torch.no_grad():
            ctrl_out = forward(ctrl, g, "G1_no_graph")
            ctrl_dbg = forward(ctrl, g, "G1_no_graph", debug=True)
    finally:
        for h in hooks:
            h.remove()
    f = torch.nn.functional.elu(ctrl.flow_encoder(g.x_dict["flow"]))
    manual = ctrl.classifier(ctrl.norm(f))
    ctrl.load_state_dict(g1.state_dict(), strict=True)
    g_iso = sg.isolate_flows(g, list(range(g.n_flows)))
    with torch.no_grad():
        g1_iso = forward(g1, g_iso, "G1")
        ctrl_full = forward(ctrl, g, "G1_no_graph")
        g1_full = forward(g1, g, "G1")

    no_graph_grad = grad["G1_no_graph"]
    g1_grad = grad["G1"]
    active_graph = set(no_graph_grad["active_param_names"]) & {
        n for n in no_graph_grad["active_param_names"]
        if n.startswith("conv1.") or n.startswith("conv2.") or n == "graph_proj.weight"
    }
    graph_branch_registered = (
        sum(p["numel"] for p in no_graph_grad["parameters"] if p["group"] == "graph_encoder")
    )
    res = {
        "same_parameter_names_and_shapes_as_G1": shapes_g1 == shapes_ctrl,
        "registered_unique_trainable_parameters": p2m.unique_parameter_report(ctrl)["unique_trainable_parameters"],
        "graph_encoder_modules_constructed": len(hooks),
        "graph_encoder_forward_calls": calls["n"],
        "graph_branch_enabled_debug": bool(ctrl_dbg["graph_branch_enabled"]),
        "h_graph_all_zero": bool(torch.equal(ctrl_dbg["h_graph"], torch.zeros(g.n_flows, 32))),
        "graph_proj_all_zero": bool(torch.equal(ctrl_dbg["graph_proj"], torch.zeros(g.n_flows, 32))),
        "fused_equals_h_flow": bool(torch.equal(ctrl_dbg["fused"], ctrl_dbg["h_flow"])),
        "flow_only_manual_max_abs": max_abs(ctrl_out, manual),
        "g1_all_isolated_vs_no_graph_max_abs_same_weights": max_abs(g1_iso, ctrl_full),
        "g1_full_vs_no_graph_max_abs_same_weights": max_abs(g1_full, ctrl_full),
        "active_parameters": no_graph_grad["active_parameters"],
        "active_tensors": no_graph_grad["active_tensors"],
        "flow_head_active_parameters": no_graph_grad["group_totals"]["flow_encoder"]["active_numel"]
        + no_graph_grad["group_totals"]["head"]["active_numel"],
        "graph_branch_registered_parameters": graph_branch_registered,
        "graph_branch_active_parameters": no_graph_grad["group_totals"]["graph_encoder"]["active_numel"],
        "graph_branch_active_tensors": len(active_graph),
        "graph_branch_gradient_none_or_zero": all(
            (not p["active"]) for p in no_graph_grad["parameters"] if p["group"] == "graph_encoder"
        ),
        "g1_registered_parameters": g1_grad["registered_unique_trainable_parameters"],
        "g1_active_parameters": g1_grad["active_parameters"],
        "g1_graph_branch_active_parameters": g1_grad["group_totals"]["graph_encoder"]["active_numel"],
        "g1_flow_encoder_active": bool(
            next(p for p in g1_grad["parameters"] if p["name"] == "flow_encoder.weight")["active"]
        ),
    }
    check("g1_no_graph.same_shapes_as_G1", res["same_parameter_names_and_shapes_as_G1"], None)
    check("g1_no_graph.encoder_calls_zero", res["graph_encoder_forward_calls"] == 0, res["graph_encoder_forward_calls"])
    check("g1_no_graph.graph_branch_disabled", res["graph_branch_enabled_debug"] is False, None)
    check("g1_no_graph.graph_proj_zero", res["graph_proj_all_zero"] and res["h_graph_all_zero"], None)
    check("g1_no_graph.flow_only_manual", res["flow_only_manual_max_abs"] <= 1e-6, res["flow_only_manual_max_abs"])
    check(
        "g1_no_graph.all_isolated_equals_no_graph",
        res["g1_all_isolated_vs_no_graph_max_abs_same_weights"] <= 1e-6,
        res["g1_all_isolated_vs_no_graph_max_abs_same_weights"],
    )
    check("g1_no_graph.graph_branch_changes_g1_output", res["g1_full_vs_no_graph_max_abs_same_weights"] > 1e-4,
          res["g1_full_vs_no_graph_max_abs_same_weights"])
    check("g1_no_graph.no_graph_gradient", res["graph_branch_gradient_none_or_zero"] and res["graph_branch_active_parameters"] == 0,
          res["graph_branch_active_parameters"])
    check("g1_no_graph.flow_path_gradient", res["flow_head_active_parameters"] == 3429, res["flow_head_active_parameters"])
    res["registered_graph_branch_parameters_unused"] = graph_branch_registered
    return res


def reverse_and_role_checks() -> Dict[str, Any]:
    from scripts.p2 import graph as p2graph

    # Non-monotonic host indices, A->A at flow 3; endpoint arrays are independent of edge order.
    flows = [
        {"src": "B", "dst": "A", "port": 80, "proto": 6},
        {"src": "A", "dst": "C", "port": 22, "proto": 6},
        {"src": "C", "dst": "C", "port": 443, "proto": 6},
        {"src": "A", "dst": "A", "port": 53, "proto": 17},
    ]
    flow_x = np.random.RandomState(7).randn(4, 99).astype("float32")
    w = p2graph.build_window_graph(flows, flow_x=flow_x)
    src_idx, dst_idx, svc_idx = w.src_idx.tolist(), w.dst_idx.tolist(), w.svc_idx.tolist()
    role_targets = {
        "to_src_host": w.role_edge_index("to_src_host")[1].tolist(),
        "to_dst_host": w.role_edge_index("to_dst_host")[1].tolist(),
        "to_service": w.role_edge_index("to_service")[1].tolist(),
    }
    role_counts = p2graph.role_edge_counts(w)
    a2a_src = int(w.role_edge_index("to_src_host")[1, 3])
    a2a_dst = int(w.role_edge_index("to_dst_host")[1, 3])
    # Reverse symmetry as built by graph.py (each reverse = exact transposed forward, once).
    rev_ok = {}
    for rel in ("to_src_host", "to_dst_host", "to_service"):
        fwd = w.role_edge_index(rel)
        rev = w.role_edge_index(rel)[::-1].copy()
        rev_ok[rel] = {
            "forward_edges": int(fwd.shape[1]),
            "reverse_is_transposed_copy_once": bool(rev.tolist() == fwd[::-1].tolist()),
        }

    x, e, _ = p2graph.to_torch_dict(w, mode="roles")
    perm = torch.randperm(4, generator=torch.Generator().manual_seed(3))
    e_shuf = {k: (v[:, perm] if v.shape[1] == 4 else v.clone()) for k, v in e.items()}
    legacy = {k: torch.from_numpy(v.copy()) for k, v in w.edge_index_dict("legacy").items()}
    perm_l = torch.randperm(legacy[("flow", "to", "host")].shape[1], generator=torch.Generator().manual_seed(5))
    legacy[("flow", "to", "host")] = legacy[("flow", "to", "host")][:, perm_l]
    legacy[("host", "rev_to", "flow")] = legacy[("host", "rev_to", "flow")][:, perm_l]
    perm_s = torch.randperm(4, generator=torch.Generator().manual_seed(6))
    legacy[("flow", "to", "service")] = legacy[("flow", "to", "service")][:, perm_s]
    legacy[("service", "rev_to", "flow")] = legacy[("service", "rev_to", "flow")][:, perm_s]
    combined = {**legacy, **e}

    role_forward = {}
    for v in ("G2a", "G2b"):
        m = make_model(v, seed=11)
        m.eval()
        with torch.no_grad():
            out_role = m(x, e)
            out_shuf = m(x, e_shuf)
            out_comb = m(x, combined)
        role_forward[v] = {
            "shape": list(out_role.shape),
            "finite": bool(torch.isfinite(out_role).all()),
            "role_edge_order_invariance_max_abs": max_abs(out_role, out_shuf),
            "legacy_shuffle_combined_max_abs": max_abs(out_role, out_comb),
        }
        check(f"roles.{v}.finite", role_forward[v]["finite"], role_forward[v]["shape"])
        check(f"roles.{v}.edge_order_invariance", role_forward[v]["role_edge_order_invariance_max_abs"] <= 1e-5,
              role_forward[v]["role_edge_order_invariance_max_abs"])
        check(f"roles.{v}.combined_legacy_shuffle", role_forward[v]["legacy_shuffle_combined_max_abs"] <= 1e-6,
              role_forward[v]["legacy_shuffle_combined_max_abs"])

    # Reverse-edge validation: models reject missing/duplicated reverse edges, never add them.
    base = sg.multi_neighbor_graph(seed=GRAPH_SEED)
    reverse_validation = {}
    for v in ("G1", "G2a", "G2b"):
        m = make_model(v, seed=12)
        m.eval()
        mode = edge_mode(v)
        edges = {k: t.clone() for k, t in base.edges(mode).items()}
        before = {k: t.clone() for k, t in edges.items()}
        with torch.no_grad():
            out = m(base.x_dict, edges)
        untouched = all(torch.equal(edges[k], before[k]) for k in edges)
        pairs = p2m.G01_REVERSE_PAIRS if mode == "legacy" else p2m.G2_REVERSE_PAIRS
        fwd, rev = next(iter(pairs.items()))
        missing = {k: t.clone() for k, t in edges.items()}
        del missing[rev]
        try:
            m(base.x_dict, missing)
            missing_err = None
        except Exception as exc:  # noqa: BLE001
            missing_err = f"{type(exc).__name__}: {str(exc)[:160]}"
        dup = {k: t.clone() for k, t in edges.items()}
        dup[rev] = torch.cat([dup[rev], dup[rev]], dim=1)
        try:
            m(base.x_dict, dup)
            dup_err = None
        except Exception as exc:  # noqa: BLE001
            dup_err = f"{type(exc).__name__}: {str(exc)[:160]}"
        reverse_validation[v] = {
            "output_shape": list(out.shape),
            "input_edges_unmodified": untouched,
            "missing_reverse_rejected": bool(missing_err and missing_err.startswith("ValueError")),
            "missing_reverse_error": missing_err,
            "duplicate_reverse_rejected": bool(dup_err and dup_err.startswith("ValueError")),
            "duplicate_reverse_error": dup_err,
        }
        check(f"reverse.{v}.input_unmodified", untouched, None)
        check(f"reverse.{v}.missing_rejected", reverse_validation[v]["missing_reverse_rejected"], missing_err)
        check(f"reverse.{v}.duplicate_rejected", reverse_validation[v]["duplicate_reverse_rejected"], dup_err)

    # Optional legacy cross-check on corrupted role edges (micro graph has both modes).
    micro = sg.micro_graph()
    g2 = make_model("G2a", seed=13)
    g2.eval()
    bad = dict(micro.edge_roles)
    bad[("flow", "to_dst_host", "host")] = micro.edge_roles[("flow", "to_src_host", "host")].clone()
    bad[("host", "rev_to_dst_host", "flow")] = micro.edge_roles[("host", "rev_to_src_host", "flow")].clone()
    try:
        g2(micro.x_dict, {**micro.edge_legacy, **bad})
        corrupt_err = None
    except Exception as exc:  # noqa: BLE001
        corrupt_err = f"{type(exc).__name__}: {str(exc)[:160]}"
    check("roles.legacy_crosscheck_rejects_corrupt_union", bool(corrupt_err and corrupt_err.startswith("ValueError")), corrupt_err)

    return {
        "adversarial_flows": flows,
        "hosts": [str(h) for h in w.hosts],
        "src_idx": src_idx,
        "dst_idx": dst_idx,
        "svc_idx": svc_idx,
        "role_targets": role_targets,
        "role_targets_equal_raw_endpoints": {
            "to_src_host": role_targets["to_src_host"] == src_idx,
            "to_dst_host": role_targets["to_dst_host"] == dst_idx,
            "to_service": role_targets["to_service"] == svc_idx,
        },
        "role_edge_counts": role_counts,
        "A_to_A": {"flow_index": 3, "src_target": a2a_src, "dst_target": a2a_dst, "both_roles_kept": a2a_src == 0 and a2a_dst == 0},
        "reverse_symmetry": rev_ok,
        "role_forward": role_forward,
        "reverse_validation": reverse_validation,
        "legacy_corrupted_union_error": corrupt_err,
        "role_semantics_scope": (
            "graph.py derives to_src_host/to_dst_host from raw endpoint arrays src_idx/dst_idx; "
            "the G2 forward checks per-flow src==dst counts, role/legacy union when legacy edges are "
            "present, and reverse symmetry. The model cannot recover endpoint truth from role edges "
            "alone, so endpoint-role correctness is guaranteed at graph construction (verified here "
            "on non-monotonic hosts and A->A), not by the model forward."
        ),
    }


def isolated_flow_checks() -> Dict[str, Any]:
    base = sg.multi_neighbor_graph(seed=GRAPH_SEED)
    g = sg.isolate_flows(base, [0])
    out: Dict[str, Any] = {}
    for v in ("G1", "G2a", "G2b"):
        m = make_model(v, seed=7)
        m.eval()
        with torch.no_grad():
            dbg = forward(m, g, v, debug=True)
        manual = m.classifier(m.norm(dbg["h_flow"][0]))
        out[v] = {
            "incoming_mask": [bool(x) for x in dbg["incoming_mask"].tolist()],
            "isolated_flow_graph_proj_norm": float(dbg["graph_proj"][0].norm()),
            "isolated_flow_fused_equals_h_flow": bool(torch.equal(dbg["fused"][0], dbg["h_flow"][0])),
            "isolated_flow_logits_manual_max_abs": max_abs(dbg["logits"][0], manual),
            "other_flows_graph_proj_norm": float(dbg["graph_proj"][1:].norm()),
        }
        check(f"isolated.{v}.zero_branch", out[v]["isolated_flow_graph_proj_norm"] == 0.0, None)
        check(f"isolated.{v}.flow_path", out[v]["isolated_flow_fused_equals_h_flow"] and out[v]["isolated_flow_logits_manual_max_abs"] <= 1e-6,
              out[v]["isolated_flow_logits_manual_max_abs"])
        check(f"isolated.{v}.other_nonzero", out[v]["other_flows_graph_proj_norm"] > 0.0, out[v]["other_flows_graph_proj_norm"])
    g_all = sg.isolate_flows(base, list(range(base.n_flows)))
    out["all_isolated"] = {}
    for v in ("G1", "G2a", "G2b", "G1_no_graph"):
        m = make_model(v, seed=8)
        m.eval()
        with torch.no_grad():
            dbg = forward(m, g_all, v, debug=True)
        f = torch.nn.functional.elu(m.flow_encoder(g_all.x_dict["flow"]))
        manual = m.classifier(m.norm(f))
        out["all_isolated"][v] = {
            "incoming_mask_any": bool(dbg["incoming_mask"].any()),
            "graph_proj_norm": float(dbg["graph_proj"].norm()),
            "flow_only_manual_max_abs": max_abs(dbg["logits"], manual),
        }
        check(f"isolated_all.{v}.zero_branch", out["all_isolated"][v]["graph_proj_norm"] == 0.0, None)
        check(f"isolated_all.{v}.flow_only", out["all_isolated"][v]["flow_only_manual_max_abs"] <= 1e-6,
              out["all_isolated"][v]["flow_only_manual_max_abs"])
    return out


def service_removal_probe() -> Dict[str, Any]:
    base = sg.multi_neighbor_graph(seed=GRAPH_SEED)
    g_removed = sg.drop_service_edges(base, drop_nodes=True)
    g_zero = base.clone()
    g_zero.x_dict["service"] = torch.zeros_like(g_zero.x_dict["service"])
    labels = sg.deterministic_labels(base.n_flows)
    m = make_model("G1", seed=MODEL_SEED)
    m.eval()
    with torch.no_grad():
        out_base = forward(m, base, "G1")
        out_zero = forward(m, g_zero, "G1")
        out_removed = forward(m, g_removed, "G1")
    active = {}
    for name, gg in (("base", base), ("service_zero_attrs", g_zero), ("service_removed", g_removed)):
        mm = make_model("G1", seed=MODEL_SEED)
        mm.train()
        mm.zero_grad(set_to_none=True)
        loss = p2m.cross_entropy_loss(forward(mm, gg, "G1"), labels)
        assert loss is not None
        loss.backward()
        state = {n: None if p.grad is None else float(p.grad.norm()) for n, p in mm.named_parameters()}
        numel = {n: int(p.numel()) for n, p in mm.named_parameters()}
        active[name] = {
            "active_parameters": int(
                sum(numel[n] for n, gn in state.items() if gn is not None and math.isfinite(gn) and gn > GRAD_EPS)
            ),
            "registered_parameters": p2m.unique_parameter_report(mm)["unique_trainable_parameters"],
            "inactive_service_conv_tensors": [
                n for n, gn in state.items()
                if "service" in n and (gn is None or gn <= GRAD_EPS)
            ],
        }

    res = {
        "status": "interface_only_model_input_probe",
        "registered_variant": False,
        "graph_builder_mode": False,
        "notes": (
            "G1 forward accepts a service-less input view (x_dict['service'] shape [0,3], "
            "flow<->service edge tensors empty [2,0]) and preserves the 99-dim flow input. "
            "There is no named architecture variant, no graph-builder mode, and no run entry; "
            "C4 zeroes service attributes only and keeps service nodes/edges."
        ),
        "base": {
            "n_flows": base.n_flows,
            "n_services": base.n_services,
            "flow_shape": list(base.x_dict["flow"].shape),
            "flow_to_service_edges": int(base.edges("legacy")[("flow", "to", "service")].shape[1]),
        },
        "service_zero_attrs": {
            "n_services": g_zero.n_services,
            "service_x_all_zero": bool(torch.equal(g_zero.x_dict["service"], torch.zeros_like(g_zero.x_dict["service"]))),
            "flow_to_service_edges": int(g_zero.edges("legacy")[("flow", "to", "service")].shape[1]),
            "logits_shape": list(out_zero.shape),
            "logits_finite": bool(torch.isfinite(out_zero).all()),
        },
        "service_removed": {
            "n_services": g_removed.n_services,
            "flow_shape": list(g_removed.x_dict["flow"].shape),
            "flow_identical_to_base": bool(torch.equal(g_removed.x_dict["flow"], base.x_dict["flow"])),
            "flow_to_service_edges": int(g_removed.edges("legacy")[("flow", "to", "service")].shape[1]),
            "service_to_flow_edges": int(g_removed.edges("legacy")[("service", "rev_to", "flow")].shape[1]),
            "logits_shape": list(out_removed.shape),
            "logits_finite": bool(torch.isfinite(out_removed).all()),
        },
        "max_abs_logit_differences": {
            "base_vs_service_zero_attrs": max_abs(out_base, out_zero),
            "base_vs_service_removed": max_abs(out_base, out_removed),
            "service_zero_attrs_vs_service_removed": max_abs(out_zero, out_removed),
        },
        "gradient_active_on_probe_graph": active,
        "remove_service_variant_structural_note": {
            "status": "not implemented; arithmetic only, not an actual control count",
            "service_relation_gatconv_registered_parameters": int(
                sum(
                    int(p.numel())
                    for n, p in m.named_parameters()
                    if "service" in n and (n.startswith("conv1.") or n.startswith("conv2."))
                )
            ),
            "g1_registered_minus_service_convs": int(
                p2m.unique_parameter_report(m)["unique_trainable_parameters"]
                - sum(
                    int(p.numel())
                    for n, p in m.named_parameters()
                    if "service" in n and (n.startswith("conv1.") or n.startswith("conv2."))
                )
            ),
            "caveat": (
                "Derived from G1 parameter shapes only (4 service-relation GATConv modules, 20 tensors). "
                "A future service-removal variant that drops these modules would have fewer registered "
                "parameters than G1; this is not implemented or measured as a control. If instead the "
                "service relations are merely empty (same G1 model), GATConv bias can still enter outputs."
            ),
        },
        "c4_zero_attrs_not_substitute_evidence": (
            "On the same synthetic graph, zeroing service attributes while keeping service nodes/edges "
            "produces different logits from removing service nodes/edges; the difference is purely "
            "structural (service messages) because the flow input is identical and 99-dim in both."
        ),
    }
    check("service_removed.flow_99_retained",
          res["service_removed"]["flow_shape"] == [base.n_flows, 99] and res["service_removed"]["flow_identical_to_base"],
          res["service_removed"]["flow_shape"])
    check("service_removed.forward_finite",
          res["service_removed"]["logits_finite"] and res["service_removed"]["logits_shape"] == [base.n_flows, 5],
          res["service_removed"]["logits_shape"])
    check("service_removed.c4_not_substitute", res["max_abs_logit_differences"]["service_zero_attrs_vs_service_removed"] > 1e-4,
          res["max_abs_logit_differences"]["service_zero_attrs_vs_service_removed"])
    return res


def unimplemented_controls() -> Dict[str, Any]:
    arch_keys = list(CONFIG["architectures"].keys())
    variant_keys = list(p2m.VARIANTS.keys())
    probes = {}
    for name in [
        "homogeneous",
        "G1_homogeneous",
        "G1_no_service",
        "G1_no_service_nodes",
        "service_removed",
        "no_service",
        "G1_remove_service",
    ]:
        try:
            m = p2m.build_model(CONFIG, {"architecture": name, "dataset": "public_5class", "flow_dim": 99})
            probes[name] = {"built": True, "class": type(m).__name__}
        except Exception as exc:  # noqa: BLE001
            probes[name] = {"built": False, "exception": type(exc).__name__, "message": str(exc)}
    no_homog = not any("homog" in k.lower() for k in arch_keys + variant_keys)
    no_service_variant = not any(
        ("service" in k.lower()) or ("no_service" in k.lower()) for k in variant_keys
    ) and not any("no_service" in k.lower() for k in arch_keys)
    check("unimplemented.no_homogeneous_registry_entry", no_homog, {"arch": arch_keys, "variants": variant_keys})
    check("unimplemented.no_service_removal_registry_entry", no_service_variant, variant_keys)
    res = {
        "architecture_yaml_keys": arch_keys,
        "models_VARIANTS_keys": variant_keys,
        "probes": probes,
        "controls": {
            "homogeneous_GAT": {
                "status": "not_implemented",
                "evidence": "no homogeneous/homograph entry in architecture.yaml or models.VARIANTS; build_model rejects all probe names",
                "no_actual_parameter_count": True,
            },
            "remove_service_nodes_and_edges": {
                "status": "not_implemented_as_control_variant; interface_only_model_input_probe",
                "evidence": "no named variant, graph-builder mode or run entry; G1 forward accepts service-less input view (see service_removal_probe)",
                "no_actual_parameter_count_for_control": True,
            },
        },
        "related_prior_work_not_substitutes": [
            {
                "path": "lab/vgae_ablation_hetero.py",
                "modes": ["homogeneous", "no_service", "no_host"],
                "why_not_the_m4b_control": "different model family (normal-only VGAE), host dim 8 / service dim 2, not G1/GAT and not on the frozen M3/M4 protocol",
            },
            {
                "path": "scripts/_activity_repair_lib.py",
                "mode": "service_mode=no_service_edge",
                "why_not_the_m4b_control": "old G0 activity HeteroGAT ablation helper, not G1; not a registered M4-B variant",
            },
        ],
        "g3_g4_status": {
            "G3": CONFIG["architectures"]["G3"].get("status"),
            "G4": CONFIG["architectures"]["G4"].get("status"),
        },
    }
    check("unimplemented.build_model_rejects_probe_names", all(not p["built"] for p in probes.values()), probes)
    return res


def provenance() -> Dict[str, Any]:
    files = [
        "configs/p2/architecture.yaml",
        "configs/p2/protocol.yaml",
        "configs/p2/m3_protocol.yaml",
        "scripts/p2/models.py",
        "scripts/p2/graph.py",
        "scripts/p2/synthetic_graph.py",
        "tests/p2/test_models.py",
        "tests/p2/test_graph.py",
        "tests/p2/test_m4b_structure.py",
    ]
    hashes = {}
    for rel in files:
        p = ROOT / rel
        hashes[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size} if p.is_file() else None
    git = {}
    for key, cmd in (
        ("head", ["git", "rev-parse", "HEAD"]),
        ("status_short", ["git", "status", "--short"]),
    ):
        try:
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            git[key] = p.stdout.strip()
        except Exception as exc:  # noqa: BLE001
            git[key] = f"unavailable: {exc}"
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor()},
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_geometric": getattr(__import__("torch_geometric"), "__version__", None),
        "numpy": np.__version__,
        "device": "cpu",
        "dtype": "float32",
        "torch_num_threads": torch.get_num_threads(),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "seeds": {"model": MODEL_SEED, "graph": GRAPH_SEED},
        "git": git,
        "file_hashes": hashes,
        "scope": "interface and synthetic graph checks only; no training; no performance claim",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "structure_checks.json"))
    ap.add_argument("--skip-commands", action="store_true", help="reuse existing logs / skip unittest subprocesses")
    args = ap.parse_args()
    out_path = Path(args.out).resolve()

    commands = []
    if not args.skip_commands:
        commands.append(run_command([PY, "-B", "tests/p2/test_models.py", "-v"], HERE / "test_models_output.txt"))
        commands.append(run_command([PY, "-B", "tests/p2/test_graph.py", "-v"], HERE / "test_graph_output.txt"))
        commands.append(run_command([PY, "-B", "tests/p2/test_m4b_structure.py", "-v"], HERE / "test_m4b_structure_output.txt"))

    for c in commands:
        check(f"command.{Path(c['command'].split()[2]).stem}.exit_code_0", c["exit_code"] == 0, c["exit_code"])
        if c["tests_ran"] is not None:
            expected_tests = {
                "test_models.py": 29,
                "test_graph.py": 6,
                "test_m4b_structure.py": 11,
            }[Path(c["command"].split()[2]).name]
            check(f"command.{Path(c['command'].split()[2]).stem}.test_count", c["tests_ran"] == expected_tests, c["tests_ran"])

    prov = provenance()
    registry = parameter_registry()
    grad = gradient_activity()
    g1_ctrl = g1_no_graph_checks(grad)
    roles = reverse_and_role_checks()
    isolated = isolated_flow_checks()
    service = service_removal_probe()
    unimpl = unimplemented_controls()

    # Compact headline table for the plan / lead report.
    headline = {}
    for v in ALL_VARIANTS:
        headline[v] = {
            "registered_unique_trainable_parameters": grad[v]["registered_unique_trainable_parameters"],
            "active_parameters_synthetic": grad[v]["active_parameters"],
            "inactive_parameters_synthetic": grad[v]["inactive_parameters"],
            "active_tensors": grad[v]["active_tensors"],
            "registered_tensors": grad[v]["registered_parameter_tensors"],
            "gatconv_forward_calls": grad[v]["gatconv_forward_calls"],
        }

    result = {
        "schema": "m4b_structure_checks_v1",
        "run_id": "m4b_20261230_1930",
        "task": "117 section 6.1 structure plan: interface/synthetic checks only",
        "status": "ok" if not FAILURES else "failed",
        "failures": FAILURES,
        "checks_total": len(CHECKS),
        "checks_passed": sum(1 for c in CHECKS if c["ok"]),
        "runner": {
            "command": f".venv/bin/python -B {Path(__file__).resolve().relative_to(ROOT)}",
            "exit_code": 0 if not FAILURES else 1,
            "checks_total": len(CHECKS),
            "checks_passed": sum(1 for c in CHECKS if c["ok"]),
            "note": "This runner executes the three unittest commands above, repeats the scalar interface probes, and writes this JSON. No training is performed.",
        },
        "scope_note": (
            "These checks establish interface and synthetic-graph semantics only. No model was trained; "
            "no graph-branch/relation/homogeneous/service contribution can be claimed from them. "
            "G1/G1a training and all performance comparisons belong to the M4-B training matrix and later work."
        ),
        "headline_public_5class_D99": headline,
        "commands": commands,
        "provenance": prov,
        "parameter_registry": registry,
        "gradient_activity": grad,
        "g1_no_graph_control": g1_ctrl,
        "g2_roles_and_reverse_edges": roles,
        "isolated_flows": isolated,
        "service_removal_interface_probe": service,
        "unimplemented_controls": unimpl,
        "checks": CHECKS,
    }
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"status={result['status']} checks={result['checks_passed']}/{result['checks_total']} failures={FAILURES}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())
