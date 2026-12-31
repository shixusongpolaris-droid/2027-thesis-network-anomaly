# -*- coding: utf-8 -*-
"""Small synthetic graphs for P2 G0/G1/G2 model tests (first-round deliverable).

This helper is intentionally independent of scripts/p2/graph.py so the model
tests do not depend on the real builder; it follows the same relation names and
role semantics and tests import graph.py separately for an end-to-end check.

Edges are constructed from raw endpoint roles (``src``/``dst``) and services:

- legacy (G0/G1/G1a): ``flow->to->host`` contains one source-role edge and one
  destination-role edge per flow (A->A contributes two edges), plus
  ``flow->to->service`` and the two reverse relations.
- roles (G2a/G2b): separate ``to_src_host`` / ``to_dst_host`` / ``to_service``
  relations and their reverses (A->A keeps both roles).

Every reverse edge is created once by swapping the two rows (same column
order); no edge is added twice.  All tensors are CPU float32/int64.  Helper
mutators (isolate_flows, drop_service_edges, drop_host_edges, permute_nodes,
merge_graphs) return new graphs and never modify the input graph.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

try:  # importable both as ``scripts.p2.synthetic_graph`` and from scripts/p2 on sys.path
    from . import models as _models
except ImportError:  # pragma: no cover - direct script/sys.path import
    import models as _models  # type: ignore

LEGACY_RELATIONS: Tuple[Tuple[str, str, str], ...] = _models.G01_EDGE_TYPES
ROLE_RELATIONS: Tuple[Tuple[str, str, str], ...] = _models.G2_EDGE_TYPES
HOST_DIM = 2
SERVICE_DIM = 3

MICRO_FLOWS: List[Dict[str, Any]] = [
    {"src": "A", "dst": "B", "port": 80, "proto": 6},
    {"src": "B", "dst": "A", "port": 80, "proto": 6},
    {"src": "A", "dst": "A", "port": 22, "proto": 6},
]

MULTI_FLOWS: List[Dict[str, Any]] = [
    {"src": "A", "dst": "B", "port": 80, "proto": 6},
    {"src": "B", "dst": "A", "port": 80, "proto": 6},
    {"src": "A", "dst": "A", "port": 22, "proto": 6},
    {"src": "A", "dst": "C", "port": 443, "proto": 6},
    {"src": "C", "dst": "A", "port": 443, "proto": 6},
    {"src": "B", "dst": "C", "port": 80, "proto": 6},
    {"src": "C", "dst": "B", "port": 22, "proto": 6},
]

SECOND_WINDOW_FLOWS: List[Dict[str, Any]] = [
    {"src": "D", "dst": "E", "port": 21, "proto": 6},
    {"src": "E", "dst": "D", "port": 21, "proto": 6},
    {"src": "D", "dst": "D", "port": 53, "proto": 17},
    {"src": "D", "dst": "F", "port": 53, "proto": 17},
]


def _service_key(port: Any, proto: Any) -> str:
    return f"{int(port)}|{int(proto)}"


def _t(x: Any, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(dtype=dtype).contiguous()
    return torch.as_tensor(np.asarray(x), dtype=dtype).contiguous()


@dataclass
class SyntheticGraph:
    """Small window graph with both legacy and role-specific edge indices."""

    flows: List[Dict[str, Any]]
    hosts: List[str]
    services: List[str]
    src_idx: np.ndarray
    dst_idx: np.ndarray
    svc_idx: np.ndarray
    x_dict: Dict[str, torch.Tensor]
    edge_legacy: Dict[Tuple[str, str, str], torch.Tensor]
    edge_roles: Dict[Tuple[str, str, str], torch.Tensor]
    flow_dim: int = 99

    @property
    def n_flows(self) -> int:
        return int(len(self.src_idx))

    @property
    def n_hosts(self) -> int:
        return int(len(self.hosts))

    @property
    def n_services(self) -> int:
        return int(len(self.services))

    def edges(self, mode: str = "legacy") -> Dict[Tuple[str, str, str], torch.Tensor]:
        if mode == "legacy":
            return self.edge_legacy
        if mode == "roles":
            return self.edge_roles
        raise ValueError("mode must be 'legacy' or 'roles'")

    def clone(self) -> "SyntheticGraph":
        return SyntheticGraph(
            flows=[dict(f) for f in self.flows],
            hosts=list(self.hosts),
            services=list(self.services),
            src_idx=self.src_idx.copy(),
            dst_idx=self.dst_idx.copy(),
            svc_idx=self.svc_idx.copy(),
            x_dict={k: v.clone() for k, v in self.x_dict.items()},
            edge_legacy={k: v.clone() for k, v in self.edge_legacy.items()},
            edge_roles={k: v.clone() for k, v in self.edge_roles.items()},
            flow_dim=int(self.flow_dim),
        )


def build_graph(
    flows: Sequence[Mapping[str, Any]],
    *,
    flow_dim: int = 99,
    seed: int = 0,
    flow_x: Optional[Any] = None,
    host_x: Optional[Any] = None,
    service_x: Optional[Any] = None,
) -> SyntheticGraph:
    """Build a synthetic window graph from raw flow rows (src, dst, port, proto).

    Host/service features are the raw unstandardised §7.1 definitions:
    host = [log1p(degree), degree] (A->A counts twice), service =
    [log1p(port), protocol, log1p(degree)].  Tests may pass explicit flow_x /
    host_x / service_x.  flow_x defaults to deterministic N(0,1) values.
    """
    flows = [dict(f) for f in flows]
    n = len(flows)
    for f in flows:
        if not all(k in f for k in ("src", "dst", "port", "proto")):
            raise ValueError(f"flow row missing src/dst/port/proto: {f}")
        f["src"] = str(f["src"])
        f["dst"] = str(f["dst"])
        f["port"] = int(f["port"])
        f["proto"] = int(f["proto"])
    src = [f["src"] for f in flows]
    dst = [f["dst"] for f in flows]
    svc_keys = [_service_key(f["port"], f["proto"]) for f in flows]

    hosts = sorted(set(src) | set(dst))
    services = sorted(set(svc_keys))
    host_pos = {h: i for i, h in enumerate(hosts)}
    svc_pos = {s: i for i, s in enumerate(services)}
    src_idx = np.array([host_pos[s] for s in src], dtype=np.int64)
    dst_idx = np.array([host_pos[d] for d in dst], dtype=np.int64)
    svc_idx = np.array([svc_pos[s] for s in svc_keys], dtype=np.int64)

    # Host degree = endpoint incidences (source + destination; A->A twice).
    deg = np.bincount(np.concatenate([src_idx, dst_idx]), minlength=len(hosts)).astype(np.float64)
    default_host_x = np.column_stack([np.log1p(deg), deg]).astype(np.float32) if len(hosts) else np.zeros((0, HOST_DIM), dtype=np.float32)
    # Service features from key and flow count.
    svc_deg = np.bincount(svc_idx, minlength=len(services)).astype(np.float64)
    svc_ports = np.array([int(s.split("|")[0]) for s in services], dtype=np.float64)
    svc_protos = np.array([int(s.split("|")[1]) for s in services], dtype=np.float64)
    default_service_x = (
        np.column_stack([np.log1p(svc_ports), svc_protos, np.log1p(svc_deg)]).astype(np.float32)
        if len(services)
        else np.zeros((0, SERVICE_DIM), dtype=np.float32)
    )

    if flow_x is None:
        g = torch.Generator().manual_seed(int(seed))
        flow_t = torch.randn((n, int(flow_dim)), generator=g, dtype=torch.float32)
    else:
        flow_t = _t(flow_x, torch.float32)
        if flow_t.shape != (n, int(flow_dim)):
            raise ValueError(f"flow_x shape {tuple(flow_t.shape)} != ({n}, {flow_dim})")
    host_t = _t(default_host_x if host_x is None else host_x, torch.float32)
    svc_t = _t(default_service_x if service_x is None else service_x, torch.float32)
    if host_t.shape != (len(hosts), HOST_DIM):
        raise ValueError(f"host_x shape {tuple(host_t.shape)} != ({len(hosts)}, {HOST_DIM})")
    if svc_t.shape != (len(services), SERVICE_DIM):
        raise ValueError(f"service_x shape {tuple(svc_t.shape)} != ({len(services)}, {SERVICE_DIM})")
    x_dict = {"flow": flow_t, "host": host_t, "service": svc_t}

    flow_ids = torch.arange(n, dtype=torch.int64)
    src_fwd = torch.stack([flow_ids, _t(src_idx, torch.int64)], dim=0)
    dst_fwd = torch.stack([flow_ids, _t(dst_idx, torch.int64)], dim=0)
    svc_fwd = torch.stack([flow_ids, _t(svc_idx, torch.int64)], dim=0)
    legacy_host_fwd = torch.cat([src_fwd, dst_fwd], dim=1)  # [src edges ; dst edges]
    empty = torch.empty((2, 0), dtype=torch.int64)

    edge_legacy: Dict[Tuple[str, str, str], torch.Tensor] = {
        ("flow", "to", "host"): legacy_host_fwd.contiguous(),
        ("flow", "to", "service"): svc_fwd.contiguous(),
        ("host", "rev_to", "flow"): (legacy_host_fwd.flip(0).contiguous() if n else empty.clone()),
        ("service", "rev_to", "flow"): (svc_fwd.flip(0).contiguous() if n else empty.clone()),
    }
    edge_roles: Dict[Tuple[str, str, str], torch.Tensor] = {
        ("flow", "to_src_host", "host"): src_fwd.contiguous(),
        ("host", "rev_to_src_host", "flow"): (src_fwd.flip(0).contiguous() if n else empty.clone()),
        ("flow", "to_dst_host", "host"): dst_fwd.contiguous(),
        ("host", "rev_to_dst_host", "flow"): (dst_fwd.flip(0).contiguous() if n else empty.clone()),
        ("flow", "to_service", "service"): svc_fwd.contiguous(),
        ("service", "rev_to_service", "flow"): (svc_fwd.flip(0).contiguous() if n else empty.clone()),
    }
    for d in (edge_legacy, edge_roles):
        for k, v in d.items():
            assert v.dtype == torch.int64 and v.dim() == 2 and v.shape[0] == 2, (k, v.shape)
    return SyntheticGraph(
        flows=flows,
        hosts=hosts,
        services=services,
        src_idx=src_idx,
        dst_idx=dst_idx,
        svc_idx=svc_idx,
        x_dict=x_dict,
        edge_legacy=edge_legacy,
        edge_roles=edge_roles,
        flow_dim=int(flow_dim),
    )


def micro_graph(flow_dim: int = 99, seed: int = 0) -> SyntheticGraph:
    """Three flows A->B, B->A, A->A; first two same service, third another."""
    return build_graph(MICRO_FLOWS, flow_dim=flow_dim, seed=seed)


def single_flow_graph(a_to_a: bool = False, flow_dim: int = 99, seed: int = 0) -> SyntheticGraph:
    row = {"src": "A", "dst": "A" if a_to_a else "B", "port": 80, "proto": 6}
    return build_graph([row], flow_dim=flow_dim, seed=seed)


def multi_neighbor_graph(flow_dim: int = 99, seed: int = 0) -> SyntheticGraph:
    """Seven flows over A/B/C with shared services; every flow has incoming edges."""
    return build_graph(MULTI_FLOWS, flow_dim=flow_dim, seed=seed)


def second_window_graph(flow_dim: int = 99, seed: int = 1) -> SyntheticGraph:
    """Independent window (D/E/F, different services) for batch-split tests."""
    return build_graph(SECOND_WINDOW_FLOWS, flow_dim=flow_dim, seed=seed)


def empty_graph(flow_dim: int = 99) -> SyntheticGraph:
    """Empty window: 0 flows, 0 hosts, 0 services, all relations [2, 0]."""
    return build_graph([], flow_dim=flow_dim, seed=0)


# ---------------------------------------------------------------------------
# Non-mutating transforms used by tests
# ---------------------------------------------------------------------------
def _map_edge_dict(
    edges: Mapping[Tuple[str, str, str], torch.Tensor],
    transform,
) -> Dict[Tuple[str, str, str], torch.Tensor]:
    return {k: transform(k, v.clone()).contiguous() for k, v in edges.items()}


def isolate_flows(g: SyntheticGraph, flow_indices: Sequence[int]) -> SyntheticGraph:
    """Remove every edge touching the given flow nodes (keeps hosts/services)."""
    out = g.clone()
    idx = torch.as_tensor(sorted(set(int(i) for i in flow_indices)), dtype=torch.int64)
    if idx.numel() == 0:
        return out

    def filt(k: Tuple[str, str, str], e: torch.Tensor) -> torch.Tensor:
        if e.shape[1] == 0:
            return e
        # Node indices are per node type: only compare flow row(s) to flow ids.
        drop = torch.zeros(e.shape[1], dtype=torch.bool)
        if k[0] == "flow":
            drop |= torch.isin(e[0], idx)
        if k[2] == "flow":
            drop |= torch.isin(e[1], idx)
        return e[:, ~drop]

    out.edge_legacy = _map_edge_dict(g.edge_legacy, filt)
    out.edge_roles = _map_edge_dict(g.edge_roles, filt)
    return out


def drop_service_edges(g: SyntheticGraph, drop_nodes: bool = False) -> SyntheticGraph:
    """Remove all flow<->service edges (and optionally the service nodes)."""
    out = g.clone()
    empty = torch.empty((2, 0), dtype=torch.int64)

    def filt(k: Tuple[str, str, str], e: torch.Tensor) -> torch.Tensor:
        if "service" in (k[0], k[2]):
            return empty.clone()
        return e

    out.edge_legacy = _map_edge_dict(g.edge_legacy, filt)
    out.edge_roles = _map_edge_dict(g.edge_roles, filt)
    if drop_nodes:
        out.services = []
        out.svc_idx = np.zeros((g.n_flows,), dtype=np.int64)
        out.x_dict["service"] = torch.zeros((0, SERVICE_DIM), dtype=torch.float32)
    return out


def drop_host_edges(g: SyntheticGraph, drop_nodes: bool = False) -> SyntheticGraph:
    """Remove all flow<->host edges (and optionally the host nodes)."""
    out = g.clone()
    empty = torch.empty((2, 0), dtype=torch.int64)

    def filt(k: Tuple[str, str, str], e: torch.Tensor) -> torch.Tensor:
        if "host" in (k[0], k[2]):
            return empty.clone()
        return e

    out.edge_legacy = _map_edge_dict(g.edge_legacy, filt)
    out.edge_roles = _map_edge_dict(g.edge_roles, filt)
    if drop_nodes:
        out.hosts = []
        out.src_idx = np.zeros((g.n_flows,), dtype=np.int64)
        out.dst_idx = np.zeros((g.n_flows,), dtype=np.int64)
        out.x_dict["host"] = torch.zeros((0, HOST_DIM), dtype=torch.float32)
    return out


def permute_nodes(
    g: SyntheticGraph,
    flow_perm: Sequence[int],
    host_perm: Sequence[int],
    service_perm: Sequence[int],
) -> SyntheticGraph:
    """Relabel nodes consistently: new_x[j] = old_x[perm[j]].

    Edge indices are remapped through the inverse permutation so the graph is
    isomorphic; edge column order is preserved.  Returned logits must be mapped
    back with the inverse of ``flow_perm`` (new position of old flow i).
    """
    fp = np.asarray(flow_perm, dtype=np.int64)
    hp = np.asarray(host_perm, dtype=np.int64)
    sp = np.asarray(service_perm, dtype=np.int64)
    for name, perm, size in (("flow", fp, g.n_flows), ("host", hp, g.n_hosts), ("service", sp, g.n_services)):
        if sorted(perm.tolist()) != list(range(size)):
            raise ValueError(f"{name} permutation must be a permutation of range({size})")
    perms = {"flow": fp, "host": hp, "service": sp}
    inv = {nt: np.empty_like(p, dtype=np.int64) for nt, p in perms.items()}
    for nt, p in perms.items():
        inv[nt][p] = np.arange(len(p), dtype=np.int64)
    inv_t = {nt: torch.as_tensor(v, dtype=torch.int64) for nt, v in inv.items()}

    out = g.clone()
    out.x_dict = {nt: g.x_dict[nt][torch.as_tensor(perms[nt], dtype=torch.int64)].clone() for nt in ("flow", "host", "service")}
    out.hosts = [g.hosts[i] for i in hp.tolist()]
    out.services = [g.services[i] for i in sp.tolist()]
    out.src_idx = np.asarray([int(inv["host"][i]) for i in g.src_idx], dtype=np.int64)
    out.dst_idx = np.asarray([int(inv["host"][i]) for i in g.dst_idx], dtype=np.int64)
    out.svc_idx = np.asarray([int(inv["service"][i]) for i in g.svc_idx], dtype=np.int64)

    def remap(k: Tuple[str, str, str], e: torch.Tensor) -> torch.Tensor:
        if e.shape[1] == 0:
            return e
        out_e = e.clone()
        out_e[0] = inv_t[k[0]][e[0]]
        out_e[1] = inv_t[k[2]][e[1]]
        return out_e

    out.edge_legacy = _map_edge_dict(g.edge_legacy, remap)
    out.edge_roles = _map_edge_dict(g.edge_roles, remap)
    return out


def merge_graphs(g1: SyntheticGraph, g2: SyntheticGraph) -> Tuple[SyntheticGraph, List[int]]:
    """Disjoint union of two independent windows; no cross-window edges."""
    if g1.flow_dim != g2.flow_dim:
        raise ValueError("flow_dim mismatch")
    out = g1.clone()
    n1 = {"flow": g1.n_flows, "host": g1.n_hosts, "service": g1.n_services}
    out.flows = [dict(f) for f in g1.flows] + [dict(f) for f in g2.flows]
    out.hosts = list(g1.hosts) + list(g2.hosts)
    out.services = list(g1.services) + list(g2.services)
    out.src_idx = np.concatenate([g1.src_idx, g2.src_idx + g1.n_hosts]).astype(np.int64)
    out.dst_idx = np.concatenate([g1.dst_idx, g2.dst_idx + g1.n_hosts]).astype(np.int64)
    out.svc_idx = np.concatenate([g1.svc_idx, g2.svc_idx + g1.n_services]).astype(np.int64)
    out.x_dict = {nt: torch.cat([g1.x_dict[nt], g2.x_dict[nt]], dim=0) for nt in ("flow", "host", "service")}

    def merge_edges(e1: Mapping[Tuple[str, str, str], torch.Tensor], e2: Mapping[Tuple[str, str, str], torch.Tensor]):
        merged = {}
        for k in e1:
            a = e1[k]
            b = e2[k].clone()
            b[0] = b[0] + n1[k[0]]
            b[1] = b[1] + n1[k[2]]
            merged[k] = torch.cat([a, b], dim=1).contiguous()
        return merged

    out.edge_legacy = merge_edges(g1.edge_legacy, g2.edge_legacy)
    out.edge_roles = merge_edges(g1.edge_roles, g2.edge_roles)
    return out, [g1.n_flows, g2.n_flows]


def set_feature_nonfinite(g: SyntheticGraph, node_type: str = "flow", index: int = 0, value: float = float("nan")) -> SyntheticGraph:
    """Return a clone with one non-finite feature value (test helper)."""
    out = g.clone()
    t = out.x_dict[node_type].clone()
    t[index, 0] = float(value)
    out.x_dict[node_type] = t
    return out


# ---------------------------------------------------------------------------
# Reporting / metadata helpers
# ---------------------------------------------------------------------------
def edge_counts(g: SyntheticGraph) -> Dict[str, Dict[str, int]]:
    return {
        mode: {"|".join(k): int(v.shape[1]) for k, v in g.edges(mode).items()}
        for mode in ("legacy", "roles")
    }


def make_metadata(
    architecture: str = "G1",
    dataset: str = "public_5class",
    flow_dim: int = 99,
    **extra: Any,
) -> Dict[str, Any]:
    """Metadata mapping for build_model, matching configs/p2/architecture.yaml."""
    cfg = _models.load_architecture_config()
    ds = cfg["datasets"][dataset]
    meta: Dict[str, Any] = {
        "architecture": architecture,
        "dataset": dataset,
        "flow_dim": int(flow_dim),
        "host_dim": HOST_DIM,
        "service_dim": SERVICE_DIM,
        "node_dims": {"flow": int(flow_dim), "host": HOST_DIM, "service": SERVICE_DIM},
        "num_classes": int(ds["num_classes"]),
        "class_names": list(ds["class_names"]),
    }
    meta.update(extra)
    return meta


def deterministic_labels(n: int, num_classes: int = 5) -> torch.Tensor:
    """Deterministic labels for gradient checks (not used for training)."""
    return torch.arange(n, dtype=torch.int64) % int(num_classes)


__all__ = [
    "HOST_DIM",
    "LEGACY_RELATIONS",
    "MICRO_FLOWS",
    "MULTI_FLOWS",
    "ROLE_RELATIONS",
    "SECOND_WINDOW_FLOWS",
    "SERVICE_DIM",
    "SyntheticGraph",
    "build_graph",
    "deterministic_labels",
    "drop_host_edges",
    "drop_service_edges",
    "edge_counts",
    "empty_graph",
    "isolate_flows",
    "make_metadata",
    "merge_graphs",
    "micro_graph",
    "multi_neighbor_graph",
    "permute_nodes",
    "second_window_graph",
    "set_feature_nonfinite",
    "single_flow_graph",
]
