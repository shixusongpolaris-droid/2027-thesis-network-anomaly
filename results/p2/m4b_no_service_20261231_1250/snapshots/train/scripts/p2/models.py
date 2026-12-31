# -*- coding: utf-8 -*-
"""P2 first-round heterogeneous GAT models: G0, G1a, G1, G1_no_graph, G2a, G2b.

Scope (docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md sections 3, 4D, 7):

- ``build_model(config, metadata)`` builds one architecture variant.
- ``forward(x_dict, edge_index_dict)`` returns raw ``[N, C]`` logits.
  ``forward(..., debug=True)`` (or ``debug: true`` in config) returns a dict
  with ``logits`` plus branch tensors.
- All edge indices are ``int64`` ``[2, E]`` with row 0 = source, row 1 = target.
  The graph must already contain reverse edges exactly once.  Forward validates
  reverse symmetry and never adds or deduplicates edges.  Host roles are the
  original flow source/destination endpoints (see scripts/p2/graph.py); G2
  requires role-specific relations and never infers roles from cached order.
- G0 preserves the old parameter names / loading method of
  ``scripts/_activity_repair_lib.HeteroGAT`` (conv1, conv2, lin).
- G1a = G0 h_graph -> bias-free Linear(32,32) -> LayerNorm(32) -> classifier.
- G1  = G1a + ELU(Linear(D,32)(x_flow)) before LayerNorm; flows without
  incoming edges have the graph branch explicitly zeroed; G1_no_graph is the
  same-head control with the graph branch disabled.
- G2a splits host relations into source/destination roles: the two flow->host
  relations share one GATConv per layer, the two host->flow relations share
  another, forward/reverse are independent, per-relation attention is
  normalised separately and outputs are summed; service relations are
  independent.  G2b removes source/destination parameter sharing.
- G3 is gated and G4 is a deferred formal-experiment structure control; neither
  is an active candidate here.

Inputs (already prepared upstream; the model does not impute/standardize):

- ``flow``    ``[N, D]``  D = 99 by default (76 base + 23 history concatenated
  once by the loader); feature-ablation D is read from metadata/config.
- ``host``    ``[H, 2]``  [log1p(degree), degree], train-fold standardised.
- ``service`` ``[S, 3]``  [log1p(port), protocol, log1p(degree)], train-fold
  standardised.
- Raw (standardised) host/service inputs participate in first-layer target
  attention via GATConv; IP indices are never continuous features.
- Public class order is read from the original label mapping and asserted;
  the VM four-class head is configured separately (dataset="vm_4class").

Non-finite inputs raise ``ValueError`` (fail fast); imputation belongs to the
feature pipeline.  Empty windows return ``[0, C]`` and ``cross_entropy_loss``
returns ``None`` so the training loop can skip the loss/optimizer step.

The module has no training loop and performs no M3/M4 training.  See
configs/p2/architecture.yaml for the frozen structure/tolerances and
results/p2/arch_<run_id>/ for the first-round checks and report.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HeteroConv

try:  # PyYAML is available in the project venv; keep a clear error if missing.
    import yaml
except Exception:  # pragma: no cover - environment guard
    yaml = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURE_CONFIG = REPO_ROOT / "configs/p2/architecture.yaml"
PUBLIC_LABEL_MAPPING = REPO_ROOT / "datasets/CICIDS2017_clean/label_mapping.csv"

NODE_TYPES: Tuple[str, ...] = ("flow", "host", "service")

PUBLIC_CLASS_NAMES: List[str] = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
VM_CLASS_NAMES: List[str] = ["Normal", "Scan", "DoS/DDoS", "BruteForce"]

# Relation names match scripts/p2/graph.py (LEGACY_RELATIONS / ROLE_RELATIONS).
# G0/G1 use the legacy shared-host relation.  The order below matches the old
# HeteroGAT state_dict key order (flow->host, flow->service, host->flow,
# service->flow), which keeps G0 parameter names/load exactly compatible.
G01_EDGE_TYPES: Tuple[Tuple[str, str, str], ...] = (
    ("flow", "to", "host"),
    ("flow", "to", "service"),
    ("host", "rev_to", "flow"),
    ("service", "rev_to", "flow"),
)
G01_REVERSE_PAIRS: Dict[Tuple[str, str, str], Tuple[str, str, str]] = {
    ("flow", "to", "host"): ("host", "rev_to", "flow"),
    ("flow", "to", "service"): ("service", "rev_to", "flow"),
}

# G2 role-specific relations.  Service relations are renamed in roles mode
# (graph.py ROLE_RELATIONS); they stay independent parameter sets.
G2_EDGE_TYPES: Tuple[Tuple[str, str, str], ...] = (
    ("flow", "to_src_host", "host"),
    ("host", "rev_to_src_host", "flow"),
    ("flow", "to_dst_host", "host"),
    ("host", "rev_to_dst_host", "flow"),
    ("flow", "to_service", "service"),
    ("service", "rev_to_service", "flow"),
)
G2_REVERSE_PAIRS: Dict[Tuple[str, str, str], Tuple[str, str, str]] = {
    ("flow", "to_src_host", "host"): ("host", "rev_to_src_host", "flow"),
    ("flow", "to_dst_host", "host"): ("host", "rev_to_dst_host", "flow"),
    ("flow", "to_service", "service"): ("service", "rev_to_service", "flow"),
}

G2_SRC_FWD = ("flow", "to_src_host", "host")
G2_SRC_REV = ("host", "rev_to_src_host", "flow")
G2_DST_FWD = ("flow", "to_dst_host", "host")
G2_DST_REV = ("host", "rev_to_dst_host", "flow")
G2_SVC_FWD = ("flow", "to_service", "service")
G2_SVC_REV = ("service", "rev_to_service", "flow")

G01_FLOW_INCOMING = (("host", "rev_to", "flow"), ("service", "rev_to", "flow"))
G2_FLOW_INCOMING = (G2_SRC_REV, G2_DST_REV, G2_SVC_REV)

# Variant structure contract.  architecture.yaml must agree with these flags
# (enforced in build_model), so YAML and code cannot silently drift.
VARIANTS: Dict[str, Dict[str, Any]] = {
    "G0": {"family": "G0", "flow_path": False, "graph_branch": True},
    "G1a": {"family": "G1", "flow_path": False, "graph_branch": True},
    "G1": {"family": "G1", "flow_path": True, "graph_branch": True},
    "G1_no_graph": {"family": "G1", "flow_path": True, "graph_branch": False},
    "G2a": {"family": "G2", "flow_path": True, "graph_branch": True, "shared_directions": True},
    "G2b": {"family": "G2", "flow_path": True, "graph_branch": True, "shared_directions": False},
}

DEFAULT_MODEL_CONFIG: Dict[str, Any] = {
    "hidden": 32,
    "heads": 4,
    "layer2_heads": 1,
    "attention_dropout": 0.2,
    "negative_slope": 0.2,
    "dropout": 0.3,
    "add_self_loops": False,
    "normalization_eps": 1.0e-5,
    "classifier_bias": True,
    "debug": False,
}

_BUILTIN_DATASETS: Dict[str, Dict[str, Any]] = {
    "public_5class": {
        "num_classes": 5,
        "class_names": list(PUBLIC_CLASS_NAMES),
        "class_order_source": str(PUBLIC_LABEL_MAPPING),
        "flow_dim_default": 99,
        "node_dims": {"flow": 99, "host": 2, "service": 3},
    },
    "vm_4class": {
        "num_classes": 4,
        "class_names": list(VM_CLASS_NAMES),
        "flow_dim_default": 99,
        "node_dims": {"flow": 99, "host": 2, "service": 3},
    },
}


# ---------------------------------------------------------------------------
# Class order and config helpers
# ---------------------------------------------------------------------------
def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def public_class_order_from_mapping(
    label_mapping_path: str | Path = PUBLIC_LABEL_MAPPING,
) -> List[str]:
    """Derive the public five-class order from the original label mapping.

    ``datasets/CICIDS2017_clean/label_mapping.csv`` maps raw labels to
    ``label7``.  The old activity pipeline (scripts/_build_activity_v2.py)
    collapsed ``DDoS`` and ``DoS`` to ``DoS/DDoS`` and used the fixed order
    Normal, Scan, DoS/DDoS, BruteForce, WebAttack (Botnet/Other excluded).
    Here the order is re-derived from the mapping file's first occurrences and
    asserted against the pre-registered order; build_model calls this on every
    public model build so the class head can never silently reorder.
    """
    path = _resolve_path(label_mapping_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"original label mapping not found: {path}; public class order cannot be asserted"
        )
    # label7 -> public five-class label (Botnet and Other are out of scope).
    to_public = {
        "Normal": "Normal",
        "Scan": "Scan",
        "DoS": "DoS/DDoS",
        "DDoS": "DoS/DDoS",
        "BruteForce": "BruteForce",
        "WebAttack": "WebAttack",
    }
    order: List[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "label7" not in reader.fieldnames:
            raise ValueError(f"label mapping {path} has no label7 column: {reader.fieldnames}")
        for row in reader:
            lab = (row.get("label7") or "").strip()
            pub = to_public.get(lab)
            if pub is not None and pub not in order:
                order.append(pub)
    if order != PUBLIC_CLASS_NAMES:
        raise ValueError(
            f"public class order derived from {path} is {order}, "
            f"expected pre-registered {PUBLIC_CLASS_NAMES}"
        )
    return order


def load_architecture_config(path: str | Path = ARCHITECTURE_CONFIG) -> Dict[str, Any]:
    """Load configs/p2/architecture.yaml (read-only helper)."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to load architecture.yaml")
    p = _resolve_path(path)
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"architecture config {p} is not a mapping")
    return cfg


def _as_edge_type(et: Any) -> Tuple[str, str, str]:
    if isinstance(et, str):
        for sep in ("|", ",", "->"):
            if sep in et:
                parts = [p.strip() for p in et.split(sep)]
                break
        else:
            raise ValueError(f"cannot parse edge type string {et!r}")
    else:
        parts = list(et)
    if len(parts) != 3:
        raise ValueError(f"edge type must have three names, got {et!r}")
    return (str(parts[0]), str(parts[1]), str(parts[2]))


# ---------------------------------------------------------------------------
# Graph input validation (strict, fail fast; never mutates edge_index_dict)
# ---------------------------------------------------------------------------
def _edge_flow_counts(
    edges: torch.Tensor, n_flows: int
) -> torch.Tensor:
    """Outgoing edge count per flow (source row is the flow index)."""
    if edges.shape[1] == 0:
        return torch.zeros(n_flows, dtype=torch.int64, device=edges.device)
    return torch.bincount(edges[0], minlength=n_flows)


def _sorted_pair_codes(edges: torch.Tensor, n_dst: int) -> torch.Tensor:
    """Multiset key for edge pairs, using forward (source, target) coordinates."""
    if edges.shape[1] == 0:
        return torch.empty(0, dtype=torch.int64, device=edges.device)
    return torch.sort(edges[0] * int(n_dst) + edges[1]).values


def _require_edge(
    edge_index_dict: Mapping[Any, torch.Tensor],
    key: Tuple[str, str, str],
    n_src: int,
    n_dst: int,
    flow_device: torch.device,
) -> torch.Tensor:
    if key not in edge_index_dict:
        raise ValueError(
            f"missing required edge relation {key}; the graph must supply it with reverse edges"
        )
    e = edge_index_dict[key]
    if not torch.is_tensor(e):
        raise TypeError(f"edge_index[{key}] is not a tensor: {type(e)}")
    if e.dtype != torch.int64:
        raise ValueError(f"edge_index[{key}] dtype must be torch.int64, got {e.dtype}")
    if e.dim() != 2 or e.shape[0] != 2:
        raise ValueError(f"edge_index[{key}] must have shape [2, E], got {tuple(e.shape)}")
    if e.device != flow_device:
        raise ValueError(
            f"edge_index[{key}] device {e.device} != flow feature device {flow_device}"
        )
    if e.shape[1] > 0:
        if int(e[0].min()) < 0 or int(e[0].max()) >= n_src:
            raise ValueError(
                f"edge_index[{key}] source indices out of range [0, {n_src}): "
                f"min={int(e[0].min())}, max={int(e[0].max())}"
            )
        if int(e[1].min()) < 0 or int(e[1].max()) >= n_dst:
            raise ValueError(
                f"edge_index[{key}] target indices out of range [0, {n_dst}): "
                f"min={int(e[1].min())}, max={int(e[1].max())}"
            )
    return e


def _check_reverse_pair(
    edges: Mapping[Tuple[str, str, str], torch.Tensor],
    fwd: Tuple[str, str, str],
    rev: Tuple[str, str, str],
    n_nodes: Mapping[str, int],
) -> None:
    ef, er = edges[fwd], edges[rev]
    n_dst = n_nodes[fwd[2]]
    cf = _sorted_pair_codes(ef, n_dst)
    # Reverse edges in forward coordinates: flip reverse rows -> (fwd_src, fwd_dst).
    cr = _sorted_pair_codes(er.flip(0), n_dst)
    if cf.numel() != cr.numel() or not torch.equal(cf, cr):
        raise ValueError(
            f"reverse edge mismatch for {fwd} ({ef.shape[1]} edges) vs {rev} "
            f"({er.shape[1]} edges): provide each reverse edge exactly once; "
            "the model never adds, symmetrises or deduplicates edges"
        )


def validate_graph_inputs(
    x_dict: Mapping[str, torch.Tensor],
    edge_index_dict: Mapping[Any, torch.Tensor],
    *,
    node_dims: Mapping[str, int],
    family: str,
) -> None:
    """Validate node features and edge indices end-to-end.

    Raises ValueError/TypeError on: missing node types/relations, wrong
    dtype/shape/device, out-of-range indices, non-finite features, asymmetric
    or duplicated reverse edges, and role inconsistencies.  Does not modify
    either dictionary or any tensor.

    Role checks:
    - G0/G1: every flow has 0 or 2 outgoing ``flow->host`` edges (source +
      destination; A->A contributes two edges) and 0/1 ``flow->service`` edge.
      A non-standard count (1, 3, 4, ...) indicates dropped or double-added
      edges and is rejected.
    - G2: every flow has equal source-role and destination-role counts, each
      0 or 1 (A->A keeps both roles); service count 0 or 1.  If the legacy
      shared ``flow->host``/``flow->service`` relations are also present, their
      edge multisets must equal the union of the role relations.
    """
    for nt in NODE_TYPES:
        if nt not in x_dict:
            raise ValueError(f"x_dict missing node type {nt!r}; required {NODE_TYPES}")
        t = x_dict[nt]
        if not torch.is_tensor(t):
            raise TypeError(f"x_dict[{nt!r}] is not a tensor: {type(t)}")
        if t.dim() != 2:
            raise ValueError(f"x_dict[{nt!r}] must be 2D, got shape {tuple(t.shape)}")
        if t.shape[1] != int(node_dims[nt]):
            raise ValueError(
                f"x_dict[{nt!r}] feature width {t.shape[1]} != expected {node_dims[nt]}"
            )
        if not t.is_floating_point():
            raise ValueError(f"x_dict[{nt!r}] must be floating point, got {t.dtype}")
    flow = x_dict["flow"]
    for nt in ("host", "service"):
        t = x_dict[nt]
        if t.device != flow.device:
            raise ValueError(f"x_dict[{nt!r}] device {t.device} != flow device {flow.device}")
        if t.dtype != flow.dtype:
            raise ValueError(f"x_dict[{nt!r}] dtype {t.dtype} != flow dtype {flow.dtype}")
        if not torch.isfinite(t).all():
            bad = int((~torch.isfinite(t)).sum().item())
            raise ValueError(f"x_dict[{nt!r}] contains {bad} non-finite value(s)")
    if not torch.isfinite(flow).all():
        bad = int((~torch.isfinite(flow)).sum().item())
        raise ValueError(f"x_dict['flow'] contains {bad} non-finite value(s)")

    n_nodes = {nt: int(x_dict[nt].shape[0]) for nt in NODE_TYPES}
    device = flow.device

    if family in ("G0", "G1"):
        required = G01_EDGE_TYPES
        reverse_pairs = G01_REVERSE_PAIRS
    elif family == "G2":
        required = G2_EDGE_TYPES
        reverse_pairs = G2_REVERSE_PAIRS
    else:  # pragma: no cover - guarded by build_model
        raise ValueError(f"unknown model family {family!r}")

    edges: Dict[Tuple[str, str, str], torch.Tensor] = {}
    for key in required:
        edges[key] = _require_edge(
            edge_index_dict, key, n_nodes[key[0]], n_nodes[key[2]], device
        )
    for fwd, rev in reverse_pairs.items():
        _check_reverse_pair(edges, fwd, rev, n_nodes)

    n_flows = n_nodes["flow"]
    if family in ("G0", "G1"):
        host_counts = _edge_flow_counts(edges[("flow", "to", "host")], n_flows)
        if not bool(((host_counts == 0) | (host_counts == 2)).all()):
            bad = host_counts[(host_counts != 0) & (host_counts != 2)]
            raise ValueError(
                "legacy flow->host relation must give each flow exactly 2 edges "
                "(source+destination) or 0 if isolated; found counts "
                f"{sorted(set(int(x) for x in bad.tolist()))} on {bad.numel()} flow(s). "
                "Do not infer roles from cached edge order or add reverse edges twice."
            )
        svc_counts = _edge_flow_counts(edges[("flow", "to", "service")], n_flows)
        if bool((svc_counts > 1).any()):
            raise ValueError(
                "flow->service must have at most one edge per flow; found count >1 "
                "(possible duplicated edges)"
            )
    else:
        src_counts = _edge_flow_counts(edges[G2_SRC_FWD], n_flows)
        dst_counts = _edge_flow_counts(edges[G2_DST_FWD], n_flows)
        svc_counts = _edge_flow_counts(edges[G2_SVC_FWD], n_flows)
        if bool((src_counts > 1).any()) or bool((dst_counts > 1).any()):
            raise ValueError(
                "each role relation may have at most one edge per flow; "
                "source/destination roles must come from original endpoints"
            )
        if not torch.equal(src_counts, dst_counts):
            diff = int((src_counts != dst_counts).sum().item())
            raise ValueError(
                f"G2 role mismatch: {diff} flow(s) have different source-role and "
                "destination-role edge counts; every flow keeps both roles (A->A "
                "keeps both) or neither (isolated flow)"
            )
        if bool((svc_counts > 1).any()):
            raise ValueError("flow->service (role mode) must have at most one edge per flow")

        # Cross-check role edges against legacy shared relations if the graph
        # supplies both modes (guards against building roles from cached order).
        legacy_host = ("flow", "to", "host")
        legacy_host_rev = ("host", "rev_to", "flow")
        if legacy_host in edge_index_dict or legacy_host_rev in edge_index_dict:
            lh = _require_edge(
                edge_index_dict, legacy_host, n_nodes["flow"], n_nodes["host"], device
            )
            lhr = _require_edge(
                edge_index_dict, legacy_host_rev, n_nodes["host"], n_nodes["flow"], device
            )
            _check_reverse_pair(
                {legacy_host: lh, legacy_host_rev: lhr},
                legacy_host,
                legacy_host_rev,
                n_nodes,
            )
            union = torch.cat([edges[G2_SRC_FWD], edges[G2_DST_FWD]], dim=1)
            if not torch.equal(
                _sorted_pair_codes(lh, n_nodes["host"]),
                _sorted_pair_codes(union, n_nodes["host"]),
            ):
                raise ValueError(
                    "G2 source/destination role edges do not recombine to the legacy "
                    "flow->host edge multiset; roles must be built from raw endpoints"
                )
        legacy_svc = ("flow", "to", "service")
        legacy_svc_rev = ("service", "rev_to", "flow")
        if legacy_svc in edge_index_dict or legacy_svc_rev in edge_index_dict:
            ls = _require_edge(
                edge_index_dict, legacy_svc, n_nodes["flow"], n_nodes["service"], device
            )
            lsr = _require_edge(
                edge_index_dict, legacy_svc_rev, n_nodes["service"], n_nodes["flow"], device
            )
            _check_reverse_pair(
                {legacy_svc: ls, legacy_svc_rev: lsr},
                legacy_svc,
                legacy_svc_rev,
                n_nodes,
            )
            if not torch.equal(
                _sorted_pair_codes(ls, n_nodes["service"]),
                _sorted_pair_codes(edges[G2_SVC_FWD], n_nodes["service"]),
            ):
                raise ValueError(
                    "G2 flow->service role edges do not match the legacy flow->service "
                    "edge multiset"
                )


def incoming_flow_mask(
    edge_index_dict: Mapping[Any, torch.Tensor],
    flow_incoming_relations: Sequence[Tuple[str, str, str]],
    n_flows: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask [N]: flow has at least one incoming message edge."""
    mask = torch.zeros(n_flows, dtype=torch.bool, device=device)
    if n_flows == 0:
        return mask
    parts = [
        edge_index_dict[k][1]
        for k in flow_incoming_relations
        if k in edge_index_dict and edge_index_dict[k].shape[1] > 0
    ]
    if parts:
        idx = torch.cat(parts)
        mask[idx] = True
    return mask


# ---------------------------------------------------------------------------
# Graph encoders
# ---------------------------------------------------------------------------
def _build_g01_heteroconv(
    edge_types: Sequence[Tuple[str, str, str]],
    hidden: int,
    heads: int,
    attention_dropout: float,
    negative_slope: float,
    *,
    lazy: bool,
    in_dims: Optional[Mapping[Tuple[str, str, str], Tuple[int, int]]] = None,
) -> HeteroConv:
    """Per-relation GATConv wrapped in HeteroConv(aggr='sum').

    G0 uses lazy in_channels=(-1,-1), exactly like the old implementation, so
    old state_dicts load strictly.  G1a/G1 use explicit in_dims; the resulting
    parameter names/shapes are identical to G0's graph encoder.
    """
    convs: Dict[Tuple[str, str, str], GATConv] = {}
    for et in edge_types:
        if lazy:
            in_ch: Tuple[int, int] | Tuple[int, int] = (-1, -1)
        else:
            if in_dims is None or et not in in_dims:
                raise ValueError(f"missing explicit input dims for relation {et}")
            in_ch = in_dims[et]
        convs[et] = GATConv(
            in_ch,
            hidden,
            heads=heads,
            add_self_loops=False,
            dropout=attention_dropout,
            negative_slope=negative_slope,
        )
    return HeteroConv(convs, aggr="sum")


class G2Layer(nn.Module):
    """One direction-aware GAT layer for G2a (shared directions) / G2b (unshared).

    Each relation is passed through its GATConv with its own ``edge_index`` so
    attention is normalised per relation; forward and reverse always use
    different GATConv modules.  In G2a the two flow->host relations call the
    same ``host_forward`` module and the two host->flow relations call the same
    ``host_reverse`` module (shared parameters, separate softmax); in G2b each
    direction has its own module.  Service relations have independent modules
    in both variants.  Target-node outputs are summed per node type.
    """

    def __init__(
        self,
        in_dims: Mapping[str, int],
        hidden: int,
        heads: int,
        attention_dropout: float,
        negative_slope: float,
        shared_directions: bool,
    ):
        super().__init__()
        self.shared_directions = bool(shared_directions)
        flow_d = int(in_dims["flow"])
        host_d = int(in_dims["host"])
        svc_d = int(in_dims["service"])

        def mk(in_ch: Tuple[int, int]) -> GATConv:
            return GATConv(
                in_ch,
                hidden,
                heads=heads,
                add_self_loops=False,
                dropout=attention_dropout,
                negative_slope=negative_slope,
            )

        if self.shared_directions:
            self.host_forward = mk((flow_d, host_d))
            self.host_reverse = mk((host_d, flow_d))
        else:
            self.host_forward_src = mk((flow_d, host_d))
            self.host_forward_dst = mk((flow_d, host_d))
            self.host_reverse_src = mk((host_d, flow_d))
            self.host_reverse_dst = mk((host_d, flow_d))
        self.service_forward = mk((flow_d, svc_d))
        self.service_reverse = mk((svc_d, flow_d))

    def forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[Any, torch.Tensor],
        capture: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[Tuple[str, str, str], torch.Tensor]]]:
        xf, xh, xs = x_dict["flow"], x_dict["host"], x_dict["service"]
        ed = edge_index_dict

        if self.shared_directions:
            # Same parameters for src/dst, called separately -> per-relation softmax.
            hf_src = self.host_forward((xf, xh), ed[G2_SRC_FWD])
            hf_dst = self.host_forward((xf, xh), ed[G2_DST_FWD])
            hr_src = self.host_reverse((xh, xf), ed[G2_SRC_REV])
            hr_dst = self.host_reverse((xh, xf), ed[G2_DST_REV])
        else:
            hf_src = self.host_forward_src((xf, xh), ed[G2_SRC_FWD])
            hf_dst = self.host_forward_dst((xf, xh), ed[G2_DST_FWD])
            hr_src = self.host_reverse_src((xh, xf), ed[G2_SRC_REV])
            hr_dst = self.host_reverse_dst((xh, xf), ed[G2_DST_REV])
        sf = self.service_forward((xf, xs), ed[G2_SVC_FWD])
        sr = self.service_reverse((xs, xf), ed[G2_SVC_REV])

        out = {
            "flow": hr_src + hr_dst + sr,
            "host": hf_src + hf_dst,
            "service": sf,
        }
        rel_out = None
        if capture:
            rel_out = {
                G2_SRC_FWD: hf_src,
                G2_DST_FWD: hf_dst,
                G2_SRC_REV: hr_src,
                G2_DST_REV: hr_dst,
                G2_SVC_FWD: sf,
                G2_SVC_REV: sr,
            }
        return out, rel_out


# ---------------------------------------------------------------------------
# Base class / G0 / G1a / G1 / G2
# ---------------------------------------------------------------------------
class _P2Model(nn.Module):
    def __init__(
        self,
        cfg: Mapping[str, Any],
        dims: Mapping[str, int],
        num_classes: int,
        family: str,
        edge_types: Sequence[Tuple[str, str, str]],
    ):
        super().__init__()
        self.architecture = str(cfg["architecture"])
        self.family = str(family)
        self.cfg = dict(cfg)
        self.dims = dict(dims)
        self.num_classes = int(num_classes)
        self.edge_types = tuple(edge_types)
        self.debug = bool(cfg.get("debug", False))
        self.hidden = int(cfg["hidden"])
        self.heads = int(cfg["heads"])
        self.layer2_heads = int(cfg["layer2_heads"])
        self.dropout = float(cfg["dropout"])
        self.attention_dropout = float(cfg["attention_dropout"])

    def _validate(self, x_dict: Mapping[str, torch.Tensor], edge_index_dict: Mapping[Any, torch.Tensor]) -> None:
        validate_graph_inputs(
            x_dict, edge_index_dict, node_dims=self.dims, family=self.family
        )

    def _init_debug(self, debug: Optional[bool]) -> bool:
        return self.debug if debug is None else bool(debug)


class G0Model(_P2Model):
    """Original two-layer heterogeneous GAT (G0).

    Parameter names and loading method are preserved from
    scripts/_activity_repair_lib.HeteroGAT: conv1/conv2 per-relation GATConv
    with lazy in_channels, relation sum, ELU, dropout 0.3 after layer 1,
    second layer 1 head x 32, ELU, then lin: Linear(32, C).
    """

    def __init__(self, cfg: Mapping[str, Any], dims: Mapping[str, int], num_classes: int):
        super().__init__(cfg, dims, num_classes, family="G0", edge_types=G01_EDGE_TYPES)
        # Keep the old construction exactly (lazy (-1,-1), GATConv defaults).
        self.conv1 = _build_g01_heteroconv(
            G01_EDGE_TYPES,
            self.hidden,
            self.heads,
            self.attention_dropout,
            float(cfg["negative_slope"]),
            lazy=True,
        )
        self.conv2 = _build_g01_heteroconv(
            G01_EDGE_TYPES,
            self.hidden,
            self.layer2_heads,
            self.attention_dropout,
            float(cfg["negative_slope"]),
            lazy=True,
        )
        self.lin = nn.Linear(self.hidden, self.num_classes)
        self.dropout = float(cfg["dropout"])

    def forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[Any, torch.Tensor],
        debug: Optional[bool] = None,
    ):
        debug = self._init_debug(debug)
        self._validate(x_dict, edge_index_dict)
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        h_graph = F.elu(x["flow"])
        logits = self.lin(h_graph)
        if not debug:
            return logits
        return {"logits": logits, "h_graph": h_graph}


class G1aModel(_P2Model):
    """Projection/normalisation control: G0 h_graph -> Linear(32,32) -> LN -> head."""

    def __init__(self, cfg: Mapping[str, Any], dims: Mapping[str, int], num_classes: int):
        super().__init__(cfg, dims, num_classes, family="G1", edge_types=G01_EDGE_TYPES)
        hidden = self.hidden
        layer1_out = hidden * self.heads
        layer1_in = {
            ("flow", "to", "host"): (int(dims["flow"]), int(dims["host"])),
            ("flow", "to", "service"): (int(dims["flow"]), int(dims["service"])),
            ("host", "rev_to", "flow"): (int(dims["host"]), int(dims["flow"])),
            ("service", "rev_to", "flow"): (int(dims["service"]), int(dims["flow"])),
        }
        layer2_in = {et: (layer1_out, layer1_out) for et in G01_EDGE_TYPES}
        self.conv1 = _build_g01_heteroconv(
            G01_EDGE_TYPES,
            hidden,
            self.heads,
            self.attention_dropout,
            float(cfg["negative_slope"]),
            lazy=False,
            in_dims=layer1_in,
        )
        self.conv2 = _build_g01_heteroconv(
            G01_EDGE_TYPES,
            hidden,
            self.layer2_heads,
            self.attention_dropout,
            float(cfg["negative_slope"]),
            lazy=False,
            in_dims=layer2_in,
        )
        self.graph_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden, eps=float(cfg["normalization_eps"]))
        self.classifier = nn.Linear(
            hidden, self.num_classes, bias=bool(cfg["classifier_bias"])
        )
        self.dropout = float(cfg["dropout"])

    def _graph_forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[Any, torch.Tensor],
    ) -> torch.Tensor:
        """G0 graph encoder: returns h_graph [N, 32] (flow nodes after ELU)."""
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        return F.elu(x["flow"])

    def forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[Any, torch.Tensor],
        debug: Optional[bool] = None,
    ):
        debug = self._init_debug(debug)
        self._validate(x_dict, edge_index_dict)
        h_graph = self._graph_forward(x_dict, edge_index_dict)
        graph_proj = self.graph_proj(h_graph)
        normalized = self.norm(graph_proj)
        logits = self.classifier(normalized)
        if not debug:
            return logits
        return {
            "logits": logits,
            "h_graph": h_graph,
            "graph_proj": graph_proj,
            "normalized": normalized,
        }


class G1Model(G1aModel):
    """Flow residual: LayerNorm(ELU(Linear(D,32)(x_flow)) + W h_graph).

    Flows with no incoming edge have the graph branch explicitly zeroed so only
    the flow path is used.  With ``graph_branch=False`` (variant G1_no_graph)
    the graph encoder is not executed and g=0 for every flow; the head and
    parameter shapes stay the same as G1.
    """

    def __init__(self, cfg: Mapping[str, Any], dims: Mapping[str, int], num_classes: int):
        super().__init__(cfg, dims, num_classes)
        self.architecture = str(cfg["architecture"])
        self.graph_branch = bool(cfg["graph_branch"])
        self.flow_encoder = nn.Linear(int(dims["flow"]), self.hidden, bias=True)

    def forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[Any, torch.Tensor],
        debug: Optional[bool] = None,
    ):
        debug = self._init_debug(debug)
        self._validate(x_dict, edge_index_dict)
        x_flow = x_dict["flow"]
        n = int(x_flow.shape[0])
        device, dtype = x_flow.device, x_flow.dtype

        h_flow = F.elu(self.flow_encoder(x_flow))
        incoming = incoming_flow_mask(edge_index_dict, G01_FLOW_INCOMING, n, device)

        if self.graph_branch:
            h_graph = self._graph_forward(x_dict, edge_index_dict)
            g_raw = self.graph_proj(h_graph)
            # Explicit zeroing for flows with no incoming message edges.
            graph_proj = g_raw * incoming.to(dtype).unsqueeze(-1)
        else:
            # Same-head control: graph encoder not executed; effective branch is 0.
            h_graph = torch.zeros((n, self.hidden), dtype=dtype, device=device)
            graph_proj = torch.zeros((n, self.hidden), dtype=dtype, device=device)

        fused = h_flow + graph_proj
        normalized = self.norm(fused)
        logits = self.classifier(normalized)
        if not debug:
            return logits
        return {
            "logits": logits,
            "h_graph": h_graph,
            "h_flow": h_flow,
            "incoming_mask": incoming,
            "graph_proj": graph_proj,
            "fused": fused,
            "normalized": normalized,
            "graph_branch_enabled": self.graph_branch,
        }


class G2Model(_P2Model):
    """Directional-relation residual model (G2a shared directions / G2b unshared)."""

    def __init__(self, cfg: Mapping[str, Any], dims: Mapping[str, int], num_classes: int):
        super().__init__(cfg, dims, num_classes, family="G2", edge_types=G2_EDGE_TYPES)
        self.shared_directions = bool(cfg["shared_directions"])
        self.graph_branch = bool(cfg["graph_branch"])
        hidden = self.hidden
        layer1_out = hidden * self.heads
        layer1_in = {
            "flow": int(dims["flow"]),
            "host": int(dims["host"]),
            "service": int(dims["service"]),
        }
        layer2_in = {
            "flow": layer1_out,
            "host": layer1_out,
            "service": layer1_out,
        }
        self.conv1 = G2Layer(
            layer1_in,
            hidden,
            self.heads,
            self.attention_dropout,
            float(cfg["negative_slope"]),
            self.shared_directions,
        )
        self.conv2 = G2Layer(
            layer2_in,
            hidden,
            self.layer2_heads,
            self.attention_dropout,
            float(cfg["negative_slope"]),
            self.shared_directions,
        )
        self.flow_encoder = nn.Linear(int(dims["flow"]), hidden, bias=True)
        self.graph_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden, eps=float(cfg["normalization_eps"]))
        self.classifier = nn.Linear(
            hidden, self.num_classes, bias=bool(cfg["classifier_bias"])
        )
        self.dropout = float(cfg["dropout"])

    def forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[Any, torch.Tensor],
        debug: Optional[bool] = None,
    ):
        debug = self._init_debug(debug)
        self._validate(x_dict, edge_index_dict)
        x_flow = x_dict["flow"]
        n = int(x_flow.shape[0])
        device, dtype = x_flow.device, x_flow.dtype

        h_flow = F.elu(self.flow_encoder(x_flow))
        incoming = incoming_flow_mask(edge_index_dict, G2_FLOW_INCOMING, n, device)

        relation_outputs: Dict[str, Dict[Tuple[str, str, str], torch.Tensor]] = {
            "layer1": {},
            "layer2": {},
        }
        if self.graph_branch:
            x1, rel1 = self.conv1(x_dict, edge_index_dict, capture=debug)
            x1 = {k: F.elu(v) for k, v in x1.items()}
            x1 = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x1.items()}
            x2, rel2 = self.conv2(x1, edge_index_dict, capture=debug)
            h_graph = F.elu(x2["flow"])
            g_raw = self.graph_proj(h_graph)
            graph_proj = g_raw * incoming.to(dtype).unsqueeze(-1)
            if debug and rel1 is not None and rel2 is not None:
                relation_outputs = {"layer1": rel1, "layer2": rel2}
        else:
            h_graph = torch.zeros((n, self.hidden), dtype=dtype, device=device)
            graph_proj = torch.zeros((n, self.hidden), dtype=dtype, device=device)

        fused = h_flow + graph_proj
        normalized = self.norm(fused)
        logits = self.classifier(normalized)
        if not debug:
            return logits
        return {
            "logits": logits,
            "h_graph": h_graph,
            "h_flow": h_flow,
            "incoming_mask": incoming,
            "graph_proj": graph_proj,
            "fused": fused,
            "normalized": normalized,
            "graph_branch_enabled": self.graph_branch,
            "relation_outputs": relation_outputs,
        }


# ---------------------------------------------------------------------------
# Public model factory
# ---------------------------------------------------------------------------
def _load_config_mapping(config: Any) -> Dict[str, Any]:
    if isinstance(config, (str, Path)):
        if yaml is None:
            raise RuntimeError("PyYAML is required to load a config file")
        with _resolve_path(config).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise ValueError(f"config {config} is not a mapping")
        return cfg
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"config must be a mapping or YAML path, got {type(config)}")


def _resolve_model_config(
    config: Any, metadata: Mapping[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, int], int, List[str], str, nn.Module]:
    raw = _load_config_mapping(config)
    metadata = dict(metadata or {})
    full = "architectures" in raw
    if full:
        variant = metadata.get("architecture") or raw.get("architecture") or raw.get("variant")
        if variant is None:
            raise ValueError(
                "architecture variant not specified: set metadata['architecture'] or config['architecture']"
            )
        archs = raw["architectures"]
        if variant not in archs:
            raise ValueError(f"unknown architecture {variant!r}; available {sorted(archs)}")
        defaults = dict(raw.get("defaults", {}))
        arch_cfg = dict(raw.get("architectures")[variant] or {})
        arch_cfg = {**defaults, **arch_cfg, "architecture": variant}
        datasets = dict(raw.get("datasets", {}))
        dataset = metadata.get("dataset") or arch_cfg.get("dataset") or "public_5class"
        if dataset not in datasets:
            raise ValueError(f"unknown dataset {dataset!r}; available {sorted(datasets)}")
        ds_cfg = dict(datasets[dataset])
    else:
        flat = dict(raw)
        variant = (
            metadata.get("architecture")
            or flat.pop("architecture", None)
            or flat.pop("variant", None)
        )
        if variant is None:
            raise ValueError(
                "architecture variant not specified: set metadata['architecture'] or config['architecture']"
            )
        dataset = metadata.get("dataset") or flat.pop("dataset", None) or "public_5class"
        if dataset not in _BUILTIN_DATASETS:
            raise ValueError(f"unknown dataset {dataset!r}; available {sorted(_BUILTIN_DATASETS)}")
        ds_cfg = dict(_BUILTIN_DATASETS[dataset])
        if variant not in VARIANTS:
            raise ValueError(f"unknown architecture {variant!r}; available {sorted(VARIANTS)}")
        arch_cfg = {**DEFAULT_MODEL_CONFIG, **VARIANTS[variant], **flat, "architecture": variant}

    if variant not in VARIANTS:
        raise ValueError(f"unknown architecture {variant!r}; available {sorted(VARIANTS)}")
    expected = VARIANTS[variant]
    cfg = {**DEFAULT_MODEL_CONFIG, **arch_cfg, "architecture": variant}

    # architecture.yaml structure must agree with the code's variant contract.
    if str(cfg.get("family")) != expected["family"]:
        raise ValueError(
            f"variant {variant}: config family {cfg.get('family')!r} != code {expected['family']!r}"
        )
    if bool(cfg.get("flow_path", False)) != expected["flow_path"]:
        raise ValueError(f"variant {variant}: config flow_path disagrees with code")
    if bool(cfg.get("graph_branch", True)) != expected["graph_branch"]:
        raise ValueError(f"variant {variant}: config graph_branch disagrees with code")
    if expected["family"] == "G2":
        if bool(cfg.get("shared_directions", True)) != expected["shared_directions"]:
            raise ValueError(f"variant {variant}: config shared_directions disagrees with code")
    if bool(cfg.get("add_self_loops", True)) is not False:
        raise ValueError("add_self_loops must be false (guide section 7.2)")
    if int(cfg["layer2_heads"]) != 1:
        raise ValueError("layer2_heads must be 1 (guide section 7.2: second layer 1 head)")
    if int(cfg["hidden"]) <= 0 or int(cfg["heads"]) <= 0:
        raise ValueError("hidden and heads must be positive")

    # Class order: public order is re-derived from the original mapping and
    # asserted against config on every build; VM head is configured separately.
    class_names = [str(c) for c in ds_cfg["class_names"]]
    num_classes = int(ds_cfg["num_classes"])
    if len(class_names) != num_classes:
        raise ValueError(
            f"dataset {dataset}: {len(class_names)} class_names != num_classes {num_classes}"
        )
    if dataset == "public_5class":
        mapping_path = (
            metadata.get("label_mapping")
            or ds_cfg.get("class_order_source")
            or PUBLIC_LABEL_MAPPING
        )
        derived = public_class_order_from_mapping(mapping_path)
        if derived != class_names:
            raise ValueError(
                f"public class order in config {class_names} != derived from label mapping {derived}"
            )
    if "class_names" in metadata and metadata["class_names"] is not None:
        if [str(c) for c in metadata["class_names"]] != class_names:
            raise ValueError(
                f"metadata class_names {list(metadata['class_names'])} != config {class_names}"
            )
    if "num_classes" in metadata and metadata["num_classes"] is not None:
        if int(metadata["num_classes"]) != num_classes:
            raise ValueError(
                f"metadata num_classes {metadata['num_classes']} != config {num_classes} "
                f"(dataset={dataset}); use dataset='vm_4class' for the separate 4-class head"
            )

    # Input dimensions: D is read from metadata/config (feature ablation may
    # change it, e.g. 76 base features); host=2 and service=3 are fixed by the
    # guide's input contract.
    md_dims = dict(metadata.get("node_dims") or {})
    flow_dim = int(
        metadata.get("flow_dim", md_dims.get("flow", ds_cfg.get("flow_dim_default", 99)))
    )
    host_dim = int(
        metadata.get("host_dim", md_dims.get("host", ds_cfg.get("node_dims", {}).get("host", 2)))
    )
    service_dim = int(
        metadata.get(
            "service_dim",
            md_dims.get("service", ds_cfg.get("node_dims", {}).get("service", 3)),
        )
    )
    if flow_dim <= 0:
        raise ValueError(f"flow_dim must be positive, got {flow_dim}")
    if host_dim != 2 or service_dim != 3:
        raise ValueError(
            f"host_dim/service_dim must be 2/3 per guide section 7.1, got {host_dim}/{service_dim}"
        )
    for k, v in md_dims.items():
        if k in ("flow", "host", "service"):
            expected_dim = {"flow": flow_dim, "host": host_dim, "service": service_dim}[k]
            if int(v) != expected_dim:
                raise ValueError(f"metadata node_dims[{k!r}]={v} != resolved {expected_dim}")
    node_dims = {"flow": flow_dim, "host": host_dim, "service": service_dim}

    # Optional metadata edge-type assertion (must match this family's schema).
    if metadata.get("edge_types") is not None:
        got = {_as_edge_type(e) for e in metadata["edge_types"]}
        want = set(G2_EDGE_TYPES if expected["family"] == "G2" else G01_EDGE_TYPES)
        if got != want:
            raise ValueError(
                f"metadata edge_types {sorted(got)} != required {sorted(want)} for family {expected['family']}"
            )

    # Structural config consistency checks (values in YAML).
    hidden = int(cfg["hidden"])
    if not full:
        # Flat configs only carry overrides; fill structural defaults from the
        # resolved hyperparameters (full YAML configs are validated as written).
        cfg.setdefault(
            "graph_projection", {"in": hidden, "out": hidden, "bias": False}
        )
        cfg.setdefault(
            "normalization",
            {
                "type": "LayerNorm",
                "normalized_shape": hidden,
                "eps": float(cfg.get("normalization_eps", 1.0e-5)),
                "elementwise_affine": True,
            },
        )
        if expected["flow_path"]:
            cfg.setdefault(
                "flow_encoder",
                {"in": flow_dim, "out": hidden, "bias": True, "activation": "ELU"},
            )
    if expected["family"] in ("G1", "G2"):
        gp = cfg.get("graph_projection")
        if not isinstance(gp, Mapping):
            raise ValueError(f"variant {variant}: graph_projection config required")
        if int(gp.get("in")) != hidden or int(gp.get("out")) != hidden:
            raise ValueError(
                f"variant {variant}: graph_projection in/out {gp.get('in')}/{gp.get('out')} != hidden {hidden}"
            )
        if bool(gp.get("bias", True)):
            raise ValueError(f"variant {variant}: graph_projection must be bias-free")
        norm_cfg = cfg.get("normalization")
        if not isinstance(norm_cfg, Mapping) or int(norm_cfg.get("normalized_shape")) != hidden:
            raise ValueError(
                f"variant {variant}: normalization normalized_shape must equal hidden {hidden}"
            )
    if expected["flow_path"]:
        fe = cfg.get("flow_encoder")
        if not isinstance(fe, Mapping):
            raise ValueError(f"variant {variant}: flow_encoder config required")
        if int(fe.get("out")) != hidden:
            raise ValueError(f"variant {variant}: flow_encoder out {fe.get('out')} != hidden {hidden}")
        if str(fe.get("activation", "ELU")).upper() != "ELU":
            raise ValueError(f"variant {variant}: flow_encoder activation must be ELU")

    if expected["family"] == "G0":
        model: nn.Module = G0Model(cfg, node_dims, num_classes)
    elif expected["family"] == "G1":
        model = G1Model(cfg, node_dims, num_classes) if expected["flow_path"] else G1aModel(
            cfg, node_dims, num_classes
        )
    else:
        model = G2Model(cfg, node_dims, num_classes)

    # Plain attributes for downstream metadata logging (not parameters/buffers).
    model.dataset = dataset  # type: ignore[attr-defined]
    model.class_names = class_names  # type: ignore[attr-defined]
    return cfg, node_dims, num_classes, class_names, dataset, model


def build_model(config: Any, metadata: Optional[Mapping[str, Any]] = None) -> nn.Module:
    """Build one G0/G1a/G1/G1_no_graph/G2a/G2b model.

    Parameters
    ----------
    config:
        Mapping or path to configs/p2/architecture.yaml (full config), or a flat
        mapping with ``architecture``/``variant`` plus optional overrides
        (hidden, heads, debug, ...).  A full config may select the variant via
        ``config["architecture"]``; otherwise metadata["architecture"] is used.
    metadata:
        ``architecture`` (if not in config), ``dataset`` (public_5class or
        vm_4class), ``flow_dim`` (default 99), optional ``class_names`` /
        ``num_classes`` (must agree with dataset), optional ``node_dims``,
        optional ``label_mapping`` path, optional ``edge_types`` assertion.

    Returns a torch.nn.Module whose ``forward(x_dict, edge_index_dict, debug=None)``
    returns raw [N, C] logits (or a debug dict when debug is enabled).
    """
    cfg, node_dims, num_classes, class_names, dataset, model = _resolve_model_config(
        config, metadata or {}
    )
    return model


# ---------------------------------------------------------------------------
# Small helpers for training/summary code (no training loop here)
# ---------------------------------------------------------------------------
def cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Cross entropy directly on raw logits; returns None for an empty window.

    The training loop must skip the loss/optimizer step when None is returned
    (guide section 7.3: empty window returns [0,C] and skips loss).
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be [N,C], got shape {tuple(logits.shape)}")
    if targets.dim() != 1:
        raise ValueError(f"targets must be [N], got shape {tuple(targets.shape)}")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            f"logits rows {logits.shape[0]} != target rows {targets.shape[0]}"
        )
    if targets.numel() == 0:
        return None
    return F.cross_entropy(logits, targets, weight=weight)


def parameter_table(
    model: nn.Module, only_trainable: bool = True
) -> List[Dict[str, Any]]:
    """Per-parameter name/shape/numel; requires lazy parameters to be initialised."""
    rows: List[Dict[str, Any]] = []
    for name, p in model.named_parameters():
        if only_trainable and not p.requires_grad:
            continue
        if isinstance(p, torch.nn.parameter.UninitializedParameter):
            raise RuntimeError(
                f"parameter {name} is still an UninitializedParameter (lazy G0); "
                "run a forward pass or load old weights before counting"
            )
        rows.append({"name": name, "shape": list(p.shape), "numel": int(p.numel())})
    return rows


def unique_parameter_report(model: nn.Module) -> Dict[str, Any]:
    """Count unique trainable parameters and report shared-module aliases.

    ``named_parameters`` deduplicates by default; we additionally scan with
    ``remove_duplicate=False`` to prove no parameter object is registered twice
    and that an optimizer built from ``model.parameters()`` cannot contain
    duplicate tensors (G2a shares a conv by calling it twice, not by registering
    it under two names).
    """
    by_id: Dict[int, List[str]] = {}
    numel_by_id: Dict[int, int] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if not p.requires_grad:
            continue
        if isinstance(p, torch.nn.parameter.UninitializedParameter):
            raise RuntimeError(
                f"parameter {name} is still an UninitializedParameter (lazy G0); "
                "run a forward pass or load old weights before counting"
            )
        by_id.setdefault(id(p), []).append(name)
        numel_by_id[id(p)] = int(p.numel())
    alias_groups = [names for names in by_id.values() if len(names) > 1]
    unique_tensors = len(numel_by_id)
    unique_numel = int(sum(numel_by_id.values()))
    rows = parameter_table(model)
    return {
        "n_named_parameter_tensors": len(rows),
        "sum_named_numel": int(sum(r["numel"] for r in rows)),
        "n_unique_parameter_tensors": unique_tensors,
        "unique_trainable_parameters": unique_numel,
        "alias_groups": alias_groups,
        "parameter_storage_bytes_fp32": unique_numel * 4,
        "adam_state_bytes_fp32": unique_numel * 8,
        "parameter_plus_adam_bytes_fp32": unique_numel * 12,
    }


def check_optimizer_no_duplicate_parameters(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> Dict[str, Any]:
    """Assert that optimizer param ids are unique and match model.parameters()."""
    opt_ids: List[int] = []
    for group in optimizer.param_groups:
        opt_ids.extend(id(p) for p in group["params"])
    model_ids = [id(p) for p in model.parameters() if p.requires_grad]
    duplicates = len(opt_ids) - len(set(opt_ids))
    return {
        "optimizer_param_count": len(opt_ids),
        "optimizer_unique_ids": len(set(opt_ids)),
        "duplicate_optimizer_entries": duplicates,
        "model_unique_trainable_count": len(set(model_ids)),
        "ok": duplicates == 0 and set(opt_ids) == set(model_ids),
    }


__all__ = [
    "ARCHITECTURE_CONFIG",
    "DEFAULT_MODEL_CONFIG",
    "G01_EDGE_TYPES",
    "G01_FLOW_INCOMING",
    "G01_REVERSE_PAIRS",
    "G2_EDGE_TYPES",
    "G2_FLOW_INCOMING",
    "G2_REVERSE_PAIRS",
    "G2_DST_FWD",
    "G2_DST_REV",
    "G2_SRC_FWD",
    "G2_SRC_REV",
    "G2_SVC_FWD",
    "G2_SVC_REV",
    "G0Model",
    "G1Model",
    "G1aModel",
    "G2Layer",
    "G2Model",
    "NODE_TYPES",
    "PUBLIC_CLASS_NAMES",
    "PUBLIC_LABEL_MAPPING",
    "REPO_ROOT",
    "VARIANTS",
    "VM_CLASS_NAMES",
    "build_model",
    "check_optimizer_no_duplicate_parameters",
    "cross_entropy_loss",
    "incoming_flow_mask",
    "load_architecture_config",
    "parameter_table",
    "public_class_order_from_mapping",
    "unique_parameter_report",
    "validate_graph_inputs",
]
