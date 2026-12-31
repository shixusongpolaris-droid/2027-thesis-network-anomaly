"""Label-free window graph builder for P2 (M2/G0/G2 interface).

Design rules (P2 guide sec.7):
- Build host edges from the original flow endpoints with explicit source/destination
  roles.  Never infer roles from cached edge order.
- A->B contributes one source-role edge and one destination-role edge; A->A keeps
  both roles.
- The legacy G0 shared relation (`flow -> host`) is generated from the role arrays
  as [source edges ; destination edges]; G2 relations are separate.
- Reverse edges are added once, explicitly.  No edge is ever added twice.
- Labels are never used to construct nodes, edges or node features; an optional y
  vector may be attached only after construction and is excluded from graph
  fingerprints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Sequence

import hashlib
import json

import numpy as np
import pandas as pd

HOST_FEATURE_DIM = 2
SERVICE_FEATURE_DIM = 3

LEGACY_RELATIONS = [
    ("flow", "to", "host"),
    ("host", "rev_to", "flow"),
    ("flow", "to", "service"),
    ("service", "rev_to", "flow"),
]
ROLE_RELATIONS = [
    ("flow", "to_src_host", "host"),
    ("host", "rev_to_src_host", "flow"),
    ("flow", "to_dst_host", "host"),
    ("host", "rev_to_dst_host", "flow"),
    ("flow", "to_service", "service"),
    ("service", "rev_to_service", "flow"),
]


def _as_flow_frame(flows: Any) -> pd.DataFrame:
    if isinstance(flows, pd.DataFrame):
        df = flows.copy()
    else:
        df = pd.DataFrame(flows)
    if len(df) == 0:
        for c in ("src", "dst", "port", "proto"):
            if c not in df.columns:
                df[c] = pd.Series(dtype="object" if c in ("src", "dst") else "int64")
        return df.reset_index(drop=True)
    if "service" in df.columns and ("port" not in df.columns or "proto" not in df.columns):
        parts = df["service"].astype(str).str.split("|", n=1, expand=True)
        df["port"] = pd.to_numeric(parts[0], errors="raise").astype("int64")
        df["proto"] = pd.to_numeric(parts[1], errors="raise").astype("int64")
    if "port" not in df.columns:
        # Allow explicit service strings "port|proto" without split columns.
        parts = df["service"].astype(str).str.split("|", n=1, expand=True)
        df["port"] = pd.to_numeric(parts[0], errors="raise").astype("int64")
        df["proto"] = pd.to_numeric(parts[1], errors="raise").astype("int64")
    for c in ("src", "dst"):
        if c not in df.columns:
            raise ValueError(f"flows missing endpoint column {c!r}")
    for c in ("port", "proto"):
        if c not in df.columns:
            raise ValueError(f"flows missing service column {c!r}")
    return df.reset_index(drop=True)


@dataclass
class WindowGraph:
    """Single-window heterogeneous graph with explicit endpoint roles."""

    window_start: Optional[pd.Timestamp] = None
    session: Optional[str] = None
    split: Optional[str] = None
    segment_id: Optional[int] = None
    state: str = "nonempty"
    flow_keys: list[tuple] = field(default_factory=list)
    flow_y: Optional[np.ndarray] = None
    hosts: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    services: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    src_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    dst_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    svc_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    host_x: np.ndarray = field(default_factory=lambda: np.zeros((0, HOST_FEATURE_DIM), dtype=np.float32))
    service_x: np.ndarray = field(default_factory=lambda: np.zeros((0, SERVICE_FEATURE_DIM), dtype=np.float32))
    flow_x: Optional[np.ndarray] = None
    temporal: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_flows(self) -> int:
        return int(len(self.src_idx))

    @property
    def n_hosts(self) -> int:
        return int(len(self.hosts))

    @property
    def n_services(self) -> int:
        return int(len(self.services))

    @property
    def is_empty(self) -> bool:
        return self.n_flows == 0

    def role_edge_index(self, relation: str) -> np.ndarray:
        """Return forward int64 edge_index for a role-specific relation."""
        n = self.n_flows
        flow_ids = np.arange(n, dtype=np.int64)
        if relation in ("to_src_host", "src_host"):
            return np.stack([flow_ids, self.src_idx.astype(np.int64)], axis=0)
        if relation in ("to_dst_host", "dst_host"):
            return np.stack([flow_ids, self.dst_idx.astype(np.int64)], axis=0)
        if relation in ("to_service", "service"):
            return np.stack([flow_ids, self.svc_idx.astype(np.int64)], axis=0)
        raise KeyError(relation)

    def legacy_host_edge_index(self) -> np.ndarray:
        """G0 shared relation: source-role edges followed by destination-role edges."""
        n = self.n_flows
        src = self.role_edge_index("to_src_host")
        dst = self.role_edge_index("to_dst_host")
        return np.concatenate([src, dst], axis=1)

    def edge_index_dict(self, mode: str = "roles") -> Dict[tuple, np.ndarray]:
        """int64 [2,E] edge indices; forward and reverse both present exactly once.

        mode='legacy' -> G0 relation names; mode='roles' -> G2 relation names.
        """
        out: Dict[tuple, np.ndarray] = {}
        n = self.n_flows
        host_edges = {
            "legacy": {
                "fwd": self.legacy_host_edge_index(),
                "rev": self.legacy_host_edge_index()[::-1].copy(),
                "names": [
                    ("flow", "to", "host"),
                    ("host", "rev_to", "flow"),
                ],
            },
            "roles": {
                "src_fwd": self.role_edge_index("to_src_host"),
                "src_rev": self.role_edge_index("to_src_host")[::-1].copy(),
                "dst_fwd": self.role_edge_index("to_dst_host"),
                "dst_rev": self.role_edge_index("to_dst_host")[::-1].copy(),
                "names": [
                    ("flow", "to_src_host", "host"),
                    ("host", "rev_to_src_host", "flow"),
                    ("flow", "to_dst_host", "host"),
                    ("host", "rev_to_dst_host", "flow"),
                ],
            },
        }
        svc_fwd = self.role_edge_index("to_service")
        svc_rev = svc_fwd[::-1].copy()
        if mode == "legacy":
            h = host_edges["legacy"]
            out[("flow", "to", "host")] = h["fwd"]
            out[("host", "rev_to", "flow")] = h["rev"]
        elif mode == "roles":
            h = host_edges["roles"]
            out[("flow", "to_src_host", "host")] = h["src_fwd"]
            out[("host", "rev_to_src_host", "flow")] = h["src_rev"]
            out[("flow", "to_dst_host", "host")] = h["dst_fwd"]
            out[("host", "rev_to_dst_host", "flow")] = h["dst_rev"]
        else:
            raise ValueError("mode must be 'legacy' or 'roles'")
        if mode == "legacy":
            out[("flow", "to", "service")] = svc_fwd
            out[("service", "rev_to", "flow")] = svc_rev
        else:
            out[("flow", "to_service", "service")] = svc_fwd
            out[("service", "rev_to_service", "flow")] = svc_rev
        for k, v in out.items():
            assert v.dtype == np.int64 and v.ndim == 2 and v.shape[0] == 2
            if v.shape[1] == 0:
                assert v.shape == (2, 0)
            else:
                assert v.min() >= 0
                # target node index bounds
                tgt_type = k[2]
                if tgt_type == "flow":
                    assert v[1].max() < max(n, 1)
                elif tgt_type == "host":
                    assert v[1].max() < max(self.n_hosts, 1)
                elif tgt_type == "service":
                    assert v[1].max() < max(self.n_services, 1)
        return out

    def x_dict(self) -> Dict[str, np.ndarray]:
        """Feature tensors by node type. flow x is 76 or 99 dims if provided."""
        x: Dict[str, np.ndarray] = {
            "host": self.host_x.astype(np.float32),
            "service": self.service_x.astype(np.float32),
        }
        if self.flow_x is not None:
            x["flow"] = self.flow_x.astype(np.float32)
        elif self.temporal is not None:
            x["flow"] = self.temporal.astype(np.float32)
        else:
            x["flow"] = np.zeros((self.n_flows, 0), dtype=np.float32)
        return x


def build_window_graph(
    flows: Any,
    *,
    window_start: Optional[pd.Timestamp] = None,
    session: Optional[str] = None,
    split: Optional[str] = None,
    segment_id: Optional[int] = None,
    state: str = "nonempty",
    flow_x: Optional[np.ndarray] = None,
    temporal: Optional[np.ndarray] = None,
    y: Optional[Sequence[int]] = None,
    flow_keys: Optional[Sequence[tuple]] = None,
) -> WindowGraph:
    """Construct one window graph from raw endpoint rows only.

    `flows` needs src, dst, port, proto (or service "port|proto"); optional
    `record`/`session` for anonymous keys.  y is attached only after the graph
    is fully constructed and never influences structure.
    """
    df = _as_flow_frame(flows)
    n = len(df)
    if window_start is not None:
        window_start = pd.Timestamp(window_start)
    if n == 0:
        return WindowGraph(
            window_start=window_start,
            session=session,
            split=split,
            segment_id=segment_id,
            state=state,
            flow_keys=[],
            flow_y=None,
            flow_x=np.zeros((0, 76 if flow_x is None else flow_x.shape[1]), dtype=np.float32)
            if flow_x is not None or temporal is None
            else None,
            temporal=np.zeros((0, temporal.shape[1]), dtype=np.float32) if temporal is not None else None,
            metadata={"label_used_for_structure": False},
        )

    src = df["src"].astype(str).to_numpy(dtype=object)
    dst = df["dst"].astype(str).to_numpy(dtype=object)
    ports = df["port"].to_numpy(dtype=np.int64)
    protos = df["proto"].to_numpy(dtype=np.int64)
    service_str = np.array([f"{int(p)}|{int(q)}" for p, q in zip(ports, protos)], dtype=object)

    hosts = np.unique(np.concatenate([src, dst]))
    services = np.unique(service_str)
    host_pos = {str(h): i for i, h in enumerate(hosts.tolist())}
    svc_pos = {str(s): i for i, s in enumerate(services.tolist())}
    src_idx = np.array([host_pos[str(x)] for x in src.tolist()], dtype=np.int64)
    dst_idx = np.array([host_pos[str(x)] for x in dst.tolist()], dtype=np.int64)
    svc_idx = np.array([svc_pos[str(x)] for x in service_str.tolist()], dtype=np.int64)

    # Host degree = src occurrences + dst occurrences; A->A contributes twice.
    host_deg = np.bincount(np.concatenate([src_idx, dst_idx]), minlength=len(hosts)).astype(np.float64)
    host_x = np.column_stack([np.log1p(host_deg), host_deg]).astype(np.float32)

    # Service attributes from its own key; degree = number of flows using service.
    svc_deg = np.bincount(svc_idx, minlength=len(services)).astype(np.float64)
    svc_port = np.array([int(str(s).split("|")[0]) for s in services.tolist()], dtype=np.float64)
    svc_proto = np.array([int(str(s).split("|")[1]) for s in services.tolist()], dtype=np.float64)
    service_x = np.column_stack([np.log1p(svc_port), svc_proto, np.log1p(svc_deg)]).astype(np.float32)

    if flow_keys is None:
        if "record" in df.columns and "session" in df.columns:
            flow_keys = list(zip(df["session"].astype(str), df["record"].astype(np.int64)))
        elif "record" in df.columns:
            flow_keys = [(session or "", int(r)) for r in df["record"].astype(np.int64)]
        else:
            flow_keys = [(session or "", i) for i in range(n)]

    if flow_x is not None:
        flow_x = np.asarray(flow_x, dtype=np.float32)
        if flow_x.shape[0] != n:
            raise ValueError("flow_x rows != flow count")
    if temporal is not None:
        temporal = np.asarray(temporal, dtype=np.float32)
        if temporal.shape[0] != n:
            raise ValueError("temporal rows != flow count")
    if y is not None:
        y_arr = np.asarray(y, dtype=np.int64)
        if y_arr.shape[0] != n:
            raise ValueError("y rows != flow count")
    else:
        y_arr = None

    return WindowGraph(
        window_start=window_start,
        session=session,
        split=split,
        segment_id=segment_id,
        state=state,
        flow_keys=list(flow_keys),
        flow_y=y_arr,
        hosts=hosts,
        services=services,
        src_idx=src_idx,
        dst_idx=dst_idx,
        svc_idx=svc_idx,
        host_x=host_x,
        service_x=service_x,
        flow_x=flow_x,
        temporal=temporal,
        metadata={"label_used_for_structure": False},
    )


def graph_fingerprint(g: WindowGraph, *, include_y: bool = False) -> str:
    """Deterministic SHA-256 over topology and features; y excluded by default."""
    h = hashlib.sha256()
    h.update(str((g.n_flows, g.n_hosts, g.n_services)).encode())
    for name, arr in (
        ("hosts", g.hosts.astype(str)),
        ("services", g.services.astype(str)),
        ("src_idx", g.src_idx),
        ("dst_idx", g.dst_idx),
        ("svc_idx", g.svc_idx),
        ("host_x", g.host_x),
        ("service_x", g.service_x),
    ):
        a = np.ascontiguousarray(arr)
        h.update(name.encode())
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    for name, arr in (("flow_x", g.flow_x), ("temporal", g.temporal)):
        if arr is not None:
            a = np.ascontiguousarray(arr)
            h.update(name.encode())
            h.update(str((a.shape, a.dtype)).encode())
            h.update(a.tobytes())
    for k, v in sorted(g.edge_index_dict("legacy").items()):
        h.update(str(k).encode())
        h.update(v.tobytes())
    if include_y:
        if g.flow_y is None:
            h.update(b"y=None")
        else:
            h.update(b"y=")
            h.update(np.ascontiguousarray(g.flow_y).tobytes())
    return h.hexdigest()


def to_torch_dict(g: WindowGraph, *, mode: str = "legacy"):
    """Return torch tensors (x_dict, edge_index_dict, y) for model.forward."""
    import torch

    x = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in g.x_dict().items()}
    edges = {
        k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in g.edge_index_dict(mode).items()
    }
    y = None if g.flow_y is None else torch.from_numpy(np.ascontiguousarray(g.flow_y))
    return x, edges, y


def to_heterodata(g: WindowGraph, *, mode: str = "legacy"):
    """Convert to PyG HeteroData without calling ToUndirected (reverse already present)."""
    import torch
    from torch_geometric.data import HeteroData

    data = HeteroData()
    data.window = None if g.window_start is None else str(g.window_start)
    data.session = g.session
    data.split = g.split
    data.segment_id = g.segment_id
    data.state = g.state
    x = g.x_dict()
    for nt in ("flow", "host", "service"):
        if nt in x:
            data[nt].x = torch.from_numpy(np.ascontiguousarray(x[nt]))
    if g.flow_y is not None:
        data["flow"].y = torch.from_numpy(np.ascontiguousarray(g.flow_y))
    # preserve explicit role arrays for G2/debugging
    data["flow"].src_host_idx = torch.from_numpy(g.src_idx.astype(np.int64))
    data["flow"].dst_host_idx = torch.from_numpy(g.dst_idx.astype(np.int64))
    data["flow"].service_idx = torch.from_numpy(g.svc_idx.astype(np.int64))
    for k, v in g.edge_index_dict(mode).items():
        data[k].edge_index = torch.from_numpy(np.ascontiguousarray(v))
    return data


def role_edge_counts(g: WindowGraph) -> Dict[str, int]:
    """Explicit forward/reverse edge counts per role relation (micro-graph audit)."""
    edges = g.edge_index_dict("roles")
    counts = {}
    for k, v in edges.items():
        counts["|".join(k)] = int(v.shape[1])
    return counts


def legacy_edge_counts(g: WindowGraph) -> Dict[str, int]:
    edges = g.edge_index_dict("legacy")
    return {"|".join(k): int(v.shape[1]) for k, v in edges.items()}


__all__ = [
    "WindowGraph",
    "build_window_graph",
    "graph_fingerprint",
    "to_torch_dict",
    "to_heterodata",
    "role_edge_counts",
    "legacy_edge_counts",
    "HOST_FEATURE_DIM",
    "SERVICE_FEATURE_DIM",
]
