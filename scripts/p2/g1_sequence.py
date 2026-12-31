#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 129 — T/S/U sequence wrappers around the frozen G1/G1_no_graph models.

Only the wrapper is new.  It reuses the actual G1Model flow encoder, graph
projection, incoming-edge mask, LayerNorm and classifier; it never changes the
frozen models.  The GRU and the 8->32 projection are initialized in a separate
forked RNG with seed 200000+seed (GRU first, then projection).
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from scripts.p2 import models

ROOT = Path(__file__).resolve().parents[2]
ARCH_CONFIG = ROOT / "configs/p2/architecture.yaml"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEQUENCE_LEN = 60
GRU_HIDDEN = 8
PROJ_DIM = 32
SEQUENCE_SEED_OFFSET = 200000
SEQUENCE_PARAMS = 520
GRU_PARAMS = 264
PROJ_PARAMS = 256


def require(ok: Any, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def build_base(arch: str, seed: int = 42, flow_dim: int = 99) -> nn.Module:
    """Build an unmodified G1 (graphs enabled) or G1_no_graph base, seed-isolated."""
    require(arch in ("G1", "G1_no_graph"), f"unsupported base architecture {arch}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        base = models.build_model(
            str(ARCH_CONFIG),
            metadata={"architecture": arch, "dataset": "public_5class", "flow_dim": int(flow_dim),
                      "node_dims": {"flow": int(flow_dim), "host": 2, "service": 3}},
        )
    require(type(base).__name__ == "G1Model", "base is not G1Model")
    require(getattr(base, "architecture", None) == arch, "base architecture identity")
    require(getattr(base, "graph_branch", None) is (arch == "G1"), "base graph_branch identity")
    return base


def sequence_input(history: torch.Tensor, sort_history: bool = False) -> torch.Tensor:
    """Raw counts [H,60] -> log1p(float32(c)) or log1p(sort(c)); returns [H,60,1]."""
    h = torch.as_tensor(history, dtype=torch.float32)
    require(h.ndim == 2 and h.shape[1] == SEQUENCE_LEN, f"history shape {tuple(h.shape)}")
    require(bool(torch.isfinite(h).all()) and bool((h >= 0).all()), "history must be finite nonnegative counts")
    if sort_history:
        h = torch.sort(h, dim=1).values
    return torch.log1p(h).unsqueeze(-1)


class SequenceG1(nn.Module):
    """G1/G1_no_graph plus a source-host count GRU and a 8->32 projection."""

    def __init__(self, base: nn.Module, gru: nn.GRU, proj: nn.Linear,
                 sort_history: bool, graph_enabled: bool):
        super().__init__()
        self.base = base
        self.gru = gru
        self.proj = proj
        self.sort_history = bool(sort_history)
        self.graph_enabled = bool(graph_enabled)

    def forward(self, x_dict: Mapping[str, torch.Tensor], edge_index_dict: Mapping[Any, torch.Tensor],
                history: torch.Tensor, history_index: torch.Tensor,
                debug: bool = False) -> Any:
        dbg = self.base(x_dict, edge_index_dict, debug=True)
        f = dbg["h_flow"]
        g = dbg["graph_proj"] if self.graph_enabled else torch.zeros_like(f)
        hist = torch.as_tensor(history, dtype=torch.float32, device=f.device)
        idx = torch.as_tensor(history_index, dtype=torch.long, device=f.device)
        require(hist.ndim == 2 and hist.shape[1] == SEQUENCE_LEN, "history shape")
        require(hist.shape[0] > 0, "history has no rows")
        require(idx.ndim == 1 and idx.numel() == f.shape[0], "history_index length")
        require(int(idx.min()) >= 0 and int(idx.max()) < hist.shape[0], "history_index range")
        x = sequence_input(hist, self.sort_history)
        out, h_n = self.gru(x)
        h_last = h_n[-1]
        mask = (hist.sum(dim=1) > 0).to(f.dtype).unsqueeze(1)
        m = self.proj(h_last) * mask
        m_nodes = m[idx]
        fused = f + g + m_nodes if self.graph_enabled else f + m_nodes
        logits = self.base.classifier(self.base.norm(fused))
        if debug:
            return {"logits": logits, "f": f, "g": g, "m": m, "m_nodes": m_nodes,
                    "hidden": h_last, "history_mask": mask.squeeze(1),
                    "incoming": dbg.get("incoming_mask"), "graph_branch_enabled": self.graph_enabled}
        return logits


def build_sequence_model(kind: str, seed: int = 42, flow_dim: int = 99) -> SequenceG1:
    require(kind in ("T", "S", "U"), f"unknown sequence arm {kind}")
    arch = "G1_no_graph" if kind == "U" else "G1"
    graph_enabled = kind != "U"
    sort_history = kind == "S"
    base = build_base(arch, seed=int(seed), flow_dim=int(flow_dim))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(SEQUENCE_SEED_OFFSET) + int(seed))
        gru = nn.GRU(input_size=1, hidden_size=GRU_HIDDEN, bias=True,
                     batch_first=True, dropout=0.0, num_layers=1, bidirectional=False)
        proj = nn.Linear(GRU_HIDDEN, PROJ_DIM, bias=False)
    model = SequenceG1(base, gru, proj, sort_history=sort_history, graph_enabled=graph_enabled)
    model.architecture = arch
    model.arm = kind
    model.sequence_len = SEQUENCE_LEN
    return model


def parameter_counts(model: SequenceG1) -> Dict[str, int]:
    base_n = int(sum(p.numel() for p in model.base.parameters()))
    gru_n = int(sum(p.numel() for p in model.gru.parameters()))
    proj_n = int(sum(p.numel() for p in model.proj.parameters()))
    total = int(sum(p.numel() for p in model.parameters()))
    return {"base": base_n, "gru": gru_n, "projection": proj_n,
            "new_total": gru_n + proj_n, "total": total}


def initial_identity(models_by_arm: Mapping[str, SequenceG1],
                     reference_models: Optional[Mapping[str, nn.Module]] = None) -> Dict[str, Any]:
    """Compare all shared base tensors and all new GRU/projection tensors."""
    require(set(models_by_arm.keys()) == {"T", "S", "U"}, "T/S/U arms required")
    ts = {k: v.state_dict() for k, v in models_by_arm.items()}
    base_keys = [k for k in ts["T"] if k.startswith("base.")]
    new_keys = [k for k in ts["T"] if k.startswith("gru.") or k.startswith("proj.")]
    base_equal = {k: bool(torch.equal(ts["T"][k], ts["S"][k]) and torch.equal(ts["T"][k], ts["U"][k]))
                  for k in base_keys}
    new_equal = {k: bool(torch.equal(ts["T"][k], ts["S"][k]) and torch.equal(ts["T"][k], ts["U"][k]))
                 for k in new_keys}
    max_base_diff = max(float((ts["T"][k] - ts["S"][k]).abs().max().item()) for k in base_keys)
    max_new_diff = max(float((ts["T"][k] - ts["S"][k]).abs().max().item()) for k in new_keys)
    out = {
        "arms": sorted(models_by_arm.keys()),
        "base_state_keys": len(base_keys), "new_state_keys": len(new_keys),
        "base_all_equal": all(base_equal.values()), "new_all_equal": all(new_equal.values()),
        "base_equal": base_equal, "new_equal": new_equal,
        "max_base_diff_T_S": max_base_diff, "max_new_diff_T_S": max_new_diff,
        "params": {k: parameter_counts(v) for k, v in models_by_arm.items()},
        "note": "T/S share G1; U uses G1_no_graph; all 47 base tensors are compared, not only flow features.",
    }
    if reference_models:
        ref_out = {}
        for arm, ref in reference_models.items():
            rs = ref.state_dict()
            arm_ts = ts[arm]
            common = [k for k in rs if ("base." + k) in arm_ts]
            ref_out[arm] = {
                "n_common": len(common),
                "all_equal": all(torch.equal(rs[k], arm_ts["base." + k]) for k in common),
                "max_abs_diff": max(float((rs[k] - arm_ts["base." + k]).abs().max().item()) for k in common),
            }
        out["against_reference_bases"] = ref_out
    return out


class GraphCallCounter:
    """Count calls into the original graph modules of a base G1 model."""

    def __init__(self, base: nn.Module):
        self.base = base
        self.counts: Dict[str, int] = {}
        self._handles = []
        for name, mod in base.named_modules():
            if type(mod).__name__ == "GATConv" or name in ("conv1", "conv2", "graph_proj"):
                key = name if name else type(mod).__name__
                self._handles.append(mod.register_forward_hook(
                    lambda m, i, o, k=key: self.counts.__setitem__(k, self.counts.get(k, 0) + 1)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def zero_history_reproduction(arm: str, model: SequenceG1, x_dict: Mapping[str, torch.Tensor],
                              edge_index_dict: Mapping[Any, torch.Tensor], y: Optional[torch.Tensor] = None,
                              n_hist: int = 3) -> Dict[str, Any]:
    """All-zero history must reproduce the corresponding frozen base output."""
    model.eval()
    n_flow = int(x_dict["flow"].shape[0])
    hist = torch.zeros((n_hist, SEQUENCE_LEN), dtype=torch.float32)
    idx = torch.arange(n_flow, dtype=torch.long) % n_hist
    with torch.no_grad():
        out = model(x_dict, edge_index_dict, hist, idx)
        base = model.base(x_dict, edge_index_dict)
        p = torch.softmax(out, dim=1); pb = torch.softmax(base, dim=1)
        flips = int((out.argmax(1) != base.argmax(1)).sum())
    return {"arm": arm, "max_abs_prob_diff": float((p - pb).abs().max()),
            "class_flips": flips, "passed": bool(float((p - pb).abs().max()) <= 1e-5 and flips == 0)}


def no_incoming_history_check(model: SequenceG1, x_dict: Mapping[str, torch.Tensor],
                              edge_index_dict: Mapping[Any, torch.Tensor],
                              history: torch.Tensor, history_index: torch.Tensor,
                              isolated_flow: int) -> Dict[str, Any]:
    """An isolated (no-incoming) flow with history must keep f and m (g stays zero)."""
    model.eval()
    with torch.no_grad():
        dbg = model(x_dict, edge_index_dict, history, history_index, debug=True)
        inc = dbg["incoming"]
        g_isolated = dbg["g"][isolated_flow]
        m_isolated = dbg["m_nodes"][isolated_flow]
        f_isolated = dbg["f"][isolated_flow]
        zero = torch.zeros_like(history)
        out0 = model(x_dict, edge_index_dict, zero, history_index)
        f0 = model(x_dict, edge_index_dict, history, history_index)
        diff = float((f0[isolated_flow] - out0[isolated_flow]).abs().max())
    return {"arm": getattr(model, "arm", "?"), "incoming_false": bool(not bool(inc[isolated_flow])),
            "g_zero": bool(float(g_isolated.abs().max()) == 0.0),
            "m_nonzero": bool(float(m_isolated.abs().max()) > 0),
            "f_norm": float(f_isolated.norm()),
            "with_vs_zero_history_logit_diff": diff,
            "retains_f_and_m": bool((not bool(inc[isolated_flow])) and float(g_isolated.abs().max()) == 0.0
                                    and float(m_isolated.abs().max()) > 0 and diff > 0)}


def graph_call_counts(counter: GraphCallCounter) -> Dict[str, int]:
    return dict(counter.counts)
