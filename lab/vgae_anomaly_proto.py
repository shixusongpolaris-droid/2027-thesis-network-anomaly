#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Normal-only heterogeneous VGAE prototype for window-level network anomaly detection.

This is a timeboxed research prototype for docs/68.  It deliberately differs from
the earlier negative GNN pilot (docs/67) in three ways:

1. Graph design: per-minute heterogeneous graph with
   - ``flow`` nodes (99 dims = 76 CICFlowMeter features + 23 causal temporal
     features; target-normal-only standardisation),
   - ``host`` nodes (IP addresses are used ONLY as topology, never as features;
     host features are structural counts/roles),
   - ``service`` nodes (dst_port|protocol, with log1p(port) + protocol as features).
   Canonical relations: flow->src_host, flow->dst_host, flow->service,
   host->dst_host ("talks_to").  Reverse relations exist only for message passing.

2. VGAE objective: node-feature reconstruction (flow/host/service) + explicit
   STRUCTURE reconstruction (link prediction with negative edge sampling) + KL,
   trained with node feature masking + edge drop.

3. Graph-level anomaly score: standardised components for feature reconstruction,
   structure reconstruction, and KL.  The pre-declared equal-weight combination,
   the individual components, and structure per relation are all evaluated and
   reported as ablations.  Attack labels are used ONLY for evaluation.

Protocols:
- ``ext`` (default, 30-min normal baselines): chronological first 20 normal windows
  train / last 10 calibration; multiple campaigns per victim (auto-discovered
  ``new_machine{v}_attack*_predictions.csv``), first window of EACH campaign
  skipped as warm-up; full datetime keys (no HH:MM collisions).
- ``legacy`` (10-min data, for reproducing docs/68): 7 train / 4 calibration,
  only ``new_machine{v}_attack``, same fixed 1-window warm-up.

In both protocols:
- alert = structure-reconstruction graph score (``struct``) > threshold, where the
  threshold is the maximum of the calibration-window graph scores (0 calibration
  alerts by construction); mean+2sd, mean+3sd, max*1.05 and q99 are reported as
  threshold-sensitivity ablations;
- 3 seeds (42/2027/3407), per-seed and majority-vote results;
- the equal-weight feature+structure+KL score (``full``), feature-only, KL-only,
  embedding one-class and per-relation structure scores are kept as ablations;
- no n-rule is used by the graph model; n-only rules (n > max train n and
  n > 2*max train n) are reported only as baselines;
- attack labels are used ONLY for evaluation, never for training/scaler/threshold.

``struct`` is the pre-registered primary score for the 30-min dev / victim8 blind
test, but it was selected post hoc on the 10-min victim4/victim7 data (where the
pre-declared equal-weight ``full`` missed Brute); this disclosure is kept in every
result JSON and in docs/68.

Usage:
    .venv/bin/python lab/vgae_anomaly_proto.py --smoke
    .venv/bin/python lab/vgae_anomaly_proto.py --protocol ext \
        --victims victim4 victim7 --out results/vgae_anomaly_ext.json
    .venv/bin/python lab/vgae_anomaly_proto.py --protocol legacy \
        --out /tmp/vgae_anomaly_proto.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from _lab_flow_columns import MODEL_FEATURES  # noqa: E402
from _paths import EXPERIMENTS  # noqa: E402

LAB = Path(EXPERIMENTS) / "vm_lab"
torch.set_num_threads(4)

# ---------------------------------------------------------------------------
# Data / feature configuration
# ---------------------------------------------------------------------------
TCOLS = [
    "ss_prev15_count", "ss_prev15_windows", "ss_prev60_count", "ss_prev60_windows",
    "ss_last_gap", "ss_streak", "ss_gap_cv",
    "ds_prev15_count", "ds_prev15_windows", "ds_prev60_count", "ds_prev60_windows",
    "ds_last_gap", "ds_streak", "ds_prev15_extra_sum", "ds_gap_cv",
    "sd_prev15_count", "sd_prev15_windows", "sd_prev60_count", "sd_prev60_windows",
    "sd_last_gap", "sd_streak", "sh_prev15_windows", "sh_prev60_windows",
]
LOG_TCOLS = [i for i, c in enumerate(TCOLS) if any(x in c for x in ("count", "windows", "extra_sum", "streak"))]
FEAT_DIM = len(MODEL_FEATURES) + len(TCOLS)
assert FEAT_DIM == 99, FEAT_DIM
LOG_TCOLS = [i + len(MODEL_FEATURES) for i in LOG_TCOLS]  # indices in concatenated 99-dim vector

VICTIMS = {
    "victim4": {"num": "4", "ae_key": "new_machine4"},
    "victim7": {"num": "7", "ae_key": "new_machine7"},
    # victim8 is supported by the script but MUST NOT be run/tuned on during dev.
    "victim8": {"num": "8", "ae_key": "new_machine8"},
}
PROTOCOLS = {
    "ext": {"train_windows": 20, "cal_windows": 10, "normal_suffix": "normal_ext", "multi_campaign": True},
    "legacy": {"train_windows": 7, "cal_windows": 4, "normal_suffix": "normal", "multi_campaign": False},
}
ATTACK_TYPE_NAMES = {1: "Scan", 2: "DoS", 3: "BruteForce"}
PRIMARY_SCORE = "struct"
PRIMARY_DISCLOSURE = (
    "struct was selected post hoc on the 10-min victim4/victim7 dev data after the "
    "pre-declared equal-weight full score missed Brute; it is frozen as the primary "
    "score for the 30-min dev and victim8 blind test. full/feat/KL/emb/relations "
    "remain reported ablations; do not re-select components on victim8."
)
SEEDS = [42, 2027, 3407]

# Canonical relation name -> (src node type, dst node type, structure loss weight).
# Weights are fixed a priori: flow-service is the main structural signal; the two
# flow-host incidences are secondary; host->host is a coarse coarse traffic edge.
RELATIONS = [
    ("flow_from_host", "flow", "host", 0.15),
    ("flow_to_host", "flow", "host", 0.15),
    ("flow_uses", "flow", "service", 0.50),
    ("host_talks_to", "host", "host", 0.20),
]
REL_NAMES = [r[0] for r in RELATIONS]
REL_SRC = {r[0]: r[1] for r in RELATIONS}
REL_DST = {r[0]: r[2] for r in RELATIONS}
REL_WEIGHT = {r[0]: r[3] for r in RELATIONS}
NODE_TYPES = ["flow", "host", "service"]

# Host features are purely structural (no IP value): normalized degree, log degree,
# number of distinct services, and pure-source / pure-sink role flags.
HOST_DIM = 8
# Service features: log1p(port), protocol.
SVC_DIM = 2
IN_DIMS = {"flow": FEAT_DIM, "host": HOST_DIM, "service": SVC_DIM}

SCORE_NEG_K = 2  # negatives sampled per positive edge at scoring time


# ---------------------------------------------------------------------------
# Feature extraction and graph construction
# ---------------------------------------------------------------------------
def window_flow_features(sub: pd.DataFrame) -> np.ndarray:
    """Return raw 99-dim features for one window (temporal count cols log1p'd)."""
    x = sub[MODEL_FEATURES].to_numpy(np.float32).copy()
    t = sub[TCOLS].to_numpy(np.float32).copy()
    t[:, [i - len(MODEL_FEATURES) for i in LOG_TCOLS]] = np.log1p(np.maximum(t[:, [i - len(MODEL_FEATURES) for i in LOG_TCOLS]], 0))
    return np.hstack([x, t]).astype(np.float32)


def build_raw_graph(sub: pd.DataFrame, window: str) -> dict:
    """Build a graph from one window, WITHOUT feature standardisation yet."""
    sub = sub.reset_index(drop=True)
    n = len(sub)
    flow_x = window_flow_features(sub)

    src = sub["src_ip"].astype(str).to_numpy()
    dst = sub["dst_ip"].astype(str).to_numpy()
    hosts = pd.unique(np.concatenate([src, dst]))
    host_id = {h: i for i, h in enumerate(hosts)}
    h = len(hosts)
    si = np.array([host_id[x] for x in src], dtype=np.int64)
    di = np.array([host_id[x] for x in dst], dtype=np.int64)

    svc_key = (sub["dst_port"].astype("int64").astype(str) + "|" + sub["protocol"].astype(str)).to_numpy()
    services = pd.unique(svc_key)
    svc_id = {s: i for i, s in enumerate(services)}
    s = len(services)
    svi = np.array([svc_id[x] for x in svc_key], dtype=np.int64)

    # Structural-only host features.
    out_cnt = np.bincount(si, minlength=h).astype(np.float32)
    in_cnt = np.bincount(di, minlength=h).astype(np.float32)
    # distinct services per host role
    n_out_svc = np.zeros(h, dtype=np.float32)
    n_in_svc = np.zeros(h, dtype=np.float32)
    for hi in range(h):
        n_out_svc[hi] = len(np.unique(svi[si == hi])) if (si == hi).any() else 0
        n_in_svc[hi] = len(np.unique(svi[di == hi])) if (di == hi).any() else 0
    host_x = np.stack(
        [
            out_cnt / max(n, 1),
            in_cnt / max(n, 1),
            np.log1p(out_cnt),
            np.log1p(in_cnt),
            n_out_svc,
            n_in_svc,
            (out_cnt > 0).astype(np.float32),
            (in_cnt > 0).astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)

    # Service features: port and protocol, taken from the first flow using it.
    ports = np.zeros(s, dtype=np.float32)
    protos = np.zeros(s, dtype=np.float32)
    for k in range(s):
        m = svi == k
        ports[k] = sub["dst_port"].to_numpy()[m][0]
        protos[k] = sub["protocol"].to_numpy()[m][0]
    svc_x = np.stack([np.log1p(np.maximum(ports, 0)), protos], axis=1).astype(np.float32)

    fid = np.arange(n, dtype=np.int64)
    edges = {
        "flow_from_host": torch.tensor(np.stack([fid, si]), dtype=torch.long),
        "flow_to_host": torch.tensor(np.stack([fid, di]), dtype=torch.long),
        "flow_uses": torch.tensor(np.stack([fid, svi]), dtype=torch.long),
    }
    # Unique host -> host traffic pairs.
    hh = np.unique(si * h + di)
    hh_src, hh_dst = hh // h, hh % h
    edges["host_talks_to"] = torch.tensor(np.stack([hh_src, hh_dst]), dtype=torch.long)

    y = (sub["y"].to_numpy() != 0).astype(np.int64) if "y" in sub.columns else np.zeros(n, dtype=np.int64)
    y4 = sub["y"].to_numpy() if "y" in sub.columns else np.zeros(n, dtype=np.int64)
    g = {
        "window": window,
        "time": window[11:16] if len(window) >= 16 else window,
        "n_flows": n,
        "n_hosts": h,
        "n_src_hosts": int(len(np.unique(si))),
        "n_dst_hosts": int(len(np.unique(di))),
        "n_services": s,
        "x_raw": {"flow": flow_x, "host": host_x, "service": svc_x},
        "edges": edges,
        "y_flow": y,
        "y4_flow": y4,
        "has_attack": bool(y.any()),
        "attack_types": sorted(set(int(v) for v in y4 if v != 0)),
    }
    return g


class FeatureScaler:
    """Target-normal-only standardiser for flow/host/service node features."""

    def __init__(self, train_graphs: List[dict]):
        self.stats = {}
        for nt in NODE_TYPES:
            arr = np.concatenate([g["x_raw"][nt] for g in train_graphs], axis=0)
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0)
            # Constant dims in the training windows keep unit scale: they are not
            # dropped, because a normal-constant feature can be strongly anomalous.
            sd = np.where(sd < 1e-8, 1.0, sd)
            self.stats[nt] = (mu.astype(np.float32), sd.astype(np.float32))

    def transform_graph(self, g: dict, clip: float = 8.0) -> dict:
        out = dict(g)
        out["x"] = {}
        for nt in NODE_TYPES:
            mu, sd = self.stats[nt]
            x = np.clip((g["x_raw"][nt] - mu) / sd, -clip, clip).astype(np.float32)
            out["x"][nt] = torch.from_numpy(x)
        out["edges"] = {k: v.clone() for k, v in g["edges"].items()}
        return out


def load_windows(tag: str) -> Dict[str, pd.DataFrame]:
    """Load one predictions CSV keyed by FULL datetime (no HH:MM collisions)."""
    df = pd.read_csv(LAB / f"{tag}_predictions.csv")
    df["window_1min"] = pd.to_datetime(df["window_1min"])
    if df["window_1min"].isna().any():
        raise ValueError(f"{tag}: NaT in window_1min")
    return {w.strftime("%Y-%m-%d %H:%M"): sub.reset_index(drop=True) for w, sub in df.groupby("window_1min", sort=True)}


def discover_campaigns(name: str, explicit: List[str] | None = None) -> tuple[List[str], List[str]]:
    """Return existing attack campaign tags for a victim (base first, then sorted)."""
    num = VICTIMS[name]["num"]
    base = f"new_machine{num}_attack"
    if explicit:
        candidates = list(explicit)
    else:
        candidates = [base]
        candidates += sorted(p.name[: -len("_predictions.csv")] for p in LAB.glob(f"{base}_*_predictions.csv"))
    found = [t for t in candidates if (LAB / f"{t}_predictions.csv").exists()]
    expected = [base, f"{base}_ab", f"{base}_slow"]
    missing = [t for t in expected if t not in found]
    return found, missing


def split_normal_windows(
    norm_keys: List[str], n_train: int, n_cal: int, drop_edge_windows: bool = False
) -> tuple[List[str], List[str], dict]:
    """Chronological train/cal split with explicit metadata (no hardcoded 11/7/4)."""
    keys = list(norm_keys)
    dropped_edges: List[str] = []
    if drop_edge_windows and len(keys) > 2:
        dropped_edges = [keys[0], keys[-1]]
        keys = keys[1:-1]
    if len(keys) < 4:
        raise ValueError(f"not enough normal windows for a train/cal split: {len(keys)}")
    if len(keys) >= n_train + n_cal:
        train = keys[:n_train]
        cal = keys[-n_cal:]
        dropped_middle = keys[n_train : len(keys) - n_cal]
    else:
        # Preserve the requested train count when possible and shrink calibration
        # (e.g. 29 windows -> 20 train / 9 cal rather than failing or shuffling).
        cal_eff = min(n_cal, max(2, len(keys) - n_train))
        train = keys[: len(keys) - cal_eff]
        cal = keys[len(keys) - cal_eff :]
        dropped_middle = []
    return train, cal, {
        "n_normal_windows_loaded": len(norm_keys),
        "n_normal_windows_used": len(keys),
        "n_train": len(train),
        "n_cal": len(cal),
        "dropped_edge_windows": dropped_edges,
        "dropped_middle_windows": dropped_middle,
        "policy": "chronological; first n_train train, last n_cal calibration; no shuffling; no concatenation with 10-min capture",
    }


# ---------------------------------------------------------------------------
# Heterogeneous VGAE model
# ---------------------------------------------------------------------------
def directed_edge_types() -> List[Tuple[str, str, str]]:
    """Canonical relations plus their reverse relations for message passing."""
    out = []
    for name, src, dst, _ in RELATIONS:
        out.append((name, src, dst))
        out.append(("rev_" + name, dst, src))
    return out


class HeteroLayer(nn.Module):
    def __init__(self, hidden: int, edge_types: List[Tuple[str, str, str]]):
        super().__init__()
        self.edge_types = edge_types
        self.self_lins = nn.ModuleDict({nt: nn.Linear(hidden, hidden) for nt in NODE_TYPES})
        self.rel_lins = nn.ModuleDict({name: nn.Linear(hidden, hidden, bias=False) for name, _, _ in edge_types})
        self.norms = nn.ModuleDict({nt: nn.LayerNorm(hidden) for nt in NODE_TYPES})

    def forward(self, x: Dict[str, torch.Tensor], edge_index: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = {nt: self.self_lins[nt](x[nt]) for nt in NODE_TYPES}
        for name, src, dst in self.edge_types:
            ei = edge_index.get(name)
            if ei is None or ei.numel() == 0:
                continue
            msg = self.rel_lins[name](x[src][ei[0]])
            n_dst = x[dst].shape[0]
            agg = torch.zeros(n_dst, msg.shape[1], dtype=msg.dtype, device=msg.device)
            agg.index_add_(0, ei[1], msg)
            deg = torch.bincount(ei[1], minlength=n_dst).clamp(min=1).to(msg.dtype).unsqueeze(1)
            out[dst] = out[dst] + agg / deg
        return {nt: F.elu(self.norms[nt](out[nt])) for nt in NODE_TYPES}


def all_edge_index(g: dict, drop_masks: Dict[str, torch.Tensor] | None = None) -> Dict[str, torch.Tensor]:
    """Build forward + reverse edge_index from canonical relations.

    ``drop_masks`` maps canonical relation name -> bool keep mask (for edge drop).
    """
    ei = {}
    for name, src, dst, _ in RELATIONS:
        e = g["edges"][name]
        if drop_masks is not None and name in drop_masks:
            keep = drop_masks[name]
            e = e[:, keep]
        ei[name] = e
        ei["rev_" + name] = torch.stack([e[1], e[0]], dim=0)
    return ei


def sample_negative_edges(
    g: dict, name: str, rng: np.random.Generator, k: int, device: torch.device | None = None
) -> torch.Tensor:
    """Sample k negative edges per positive edge for a canonical relation.

    Returns int64 tensor [2, E*k] with (source, negative target) pairs.  For very
    small relations (e.g. host->host in a 2-host window) we try to ensure the
    sampled pair is not a positive edge; if no alternative exists we keep the
    sampled pair (a false negative) rather than fail.
    """
    e = g["edges"][name]
    if e.numel() == 0:
        return torch.zeros((2, 0), dtype=torch.long)
    src, dst = e[0].numpy(), e[1].numpy()
    n_src = g["x"]["flow"].shape[0] if REL_SRC[name] == "flow" else g["x"]["host"].shape[0]
    n_dst = g["x"]["host"].shape[0] if REL_DST[name] == "host" else g["x"]["service"].shape[0]
    pos = set(int(u) * n_dst + int(v) for u, v in zip(src, dst))
    neg_u, neg_v = [], []
    for u, v in zip(src, dst):
        for _ in range(k):
            cand = int(rng.integers(0, n_dst))
            if n_dst > 1:
                for _try in range(20):
                    if int(u) * n_dst + cand not in pos:
                        break
                    cand = int(rng.integers(0, n_dst))
            neg_u.append(int(u))
            neg_v.append(cand)
    out = torch.tensor(np.stack([neg_u, neg_v]), dtype=torch.long)
    return out


class HeteroVGAE(nn.Module):
    def __init__(self, hidden: int = 64, latent: int = 24, n_layers: int = 2):
        super().__init__()
        self.hidden = hidden
        self.latent = latent
        self.hidden_dim = hidden
        self.edge_types = directed_edge_types()
        self.in_proj = nn.ModuleDict({nt: nn.Linear(IN_DIMS[nt], hidden) for nt in NODE_TYPES})
        self.layers = nn.ModuleList([HeteroLayer(hidden, self.edge_types) for _ in range(n_layers)])
        self.mu_heads = nn.ModuleDict({nt: nn.Linear(hidden, latent) for nt in NODE_TYPES})
        self.logstd_heads = nn.ModuleDict({nt: nn.Linear(hidden, latent) for nt in NODE_TYPES})
        self.feat_dec = nn.ModuleDict(
            {
                nt: nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, IN_DIMS[nt]))
                for nt in NODE_TYPES
            }
        )
        self.struct_proj = nn.ModuleDict({name: nn.Linear(latent, latent, bias=False) for name in REL_NAMES})
        self.struct_bias = nn.ParameterDict({name: nn.Parameter(torch.zeros(1)) for name in REL_NAMES})

    def encode(self, x: Dict[str, torch.Tensor], edge_index: Dict[str, torch.Tensor]):
        h = {nt: F.elu(self.in_proj[nt](x[nt])) for nt in NODE_TYPES}
        for layer in self.layers:
            h = {nt: h[nt] + layer(h, edge_index)[nt] for nt in NODE_TYPES}
        mu = {nt: self.mu_heads[nt](h[nt]) for nt in NODE_TYPES}
        logstd = {nt: self.logstd_heads[nt](h[nt]).clamp(-6.0, 4.0) for nt in NODE_TYPES}
        return mu, logstd

    @staticmethod
    def reparameterize(mu, logstd):
        return {nt: mu[nt] + torch.randn_like(mu[nt]) * torch.exp(logstd[nt]) for nt in NODE_TYPES}

    @staticmethod
    def kl_per_type(mu, logstd):
        return {
            nt: (-0.5 * (1 + 2 * logstd[nt] - mu[nt] ** 2 - torch.exp(2 * logstd[nt]))).sum(dim=-1)
            for nt in NODE_TYPES
        }

    def decode_features(self, z: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {nt: self.feat_dec[nt](z[nt]) for nt in NODE_TYPES}

    def edge_logits(self, z: Dict[str, torch.Tensor], name: str, edges: torch.Tensor) -> torch.Tensor:
        src, dst = REL_SRC[name], REL_DST[name]
        u, v = edges[0], edges[1]
        proj = self.struct_proj[name](z[src][u])
        val = (proj * z[dst][v]).sum(dim=-1) / math.sqrt(self.latent)
        return val + self.struct_bias[name]

    def forward_loss(
        self,
        x_in: Dict[str, torch.Tensor],
        edge_index_in: Dict[str, torch.Tensor],
        target_graph: dict,
        rng: np.random.Generator,
    ) -> dict:
        mu, logstd = self.encode(x_in, edge_index_in)
        z = self.reparameterize(mu, logstd)
        x_hat = self.decode_features(z)
        feat = {nt: F.mse_loss(x_hat[nt], target_graph["x"][nt]) for nt in NODE_TYPES}
        feat_loss = feat["flow"] + 0.25 * feat["host"] + 0.25 * feat["service"]

        struct = {}
        for name, src, dst, _ in RELATIONS:
            pos = target_graph["edges"][name]
            if pos.numel() == 0:
                struct[name] = torch.zeros((), dtype=torch.float32)
                continue
            neg = sample_negative_edges(target_graph, name, rng, k=1)
            logits_pos = self.edge_logits(z, name, pos)
            logits_neg = self.edge_logits(z, name, neg)
            pos_bce = F.binary_cross_entropy_with_logits(logits_pos, torch.ones_like(logits_pos))
            neg_bce = F.binary_cross_entropy_with_logits(logits_neg, torch.zeros_like(logits_neg))
            struct[name] = 0.5 * (pos_bce + neg_bce)
        struct_loss = sum(REL_WEIGHT[n] * struct[n] for n in REL_NAMES)

        kl = self.kl_per_type(mu, logstd)
        kl_mean = {nt: kl[nt].mean() for nt in NODE_TYPES}
        kl_loss = sum(kl_mean.values()) / len(NODE_TYPES)
        return {
            "loss": feat_loss + struct_loss + 0.10 * kl_loss,
            "feat": feat,
            "feat_loss": feat_loss,
            "struct": struct,
            "struct_loss": struct_loss,
            "kl": kl_mean,
            "kl_loss": kl_loss,
            "z": z,
            "x_hat": x_hat,
        }


# ---------------------------------------------------------------------------
# Corruption (node feature masking + edge drop)
# ---------------------------------------------------------------------------
def corrupt_graph(g: dict, rng: np.random.Generator, node_mask: float = 0.20, feat_mask: float = 0.15, edge_drop: float = 0.20):
    x_in = {nt: g["x"][nt].clone() for nt in NODE_TYPES}
    # Mask entire feature vectors of a random subset of flow nodes (and a lighter
    # fraction of host/service nodes), then random individual feature entries.
    for nt, p_node in (("flow", node_mask), ("host", node_mask * 0.5), ("service", node_mask * 0.5)):
        x = x_in[nt]
        n = x.shape[0]
        if n == 0:
            continue
        nm = torch.from_numpy(rng.random(n) < p_node)
        x[nm] = 0.0
        fm = torch.from_numpy(rng.random(tuple(x.shape)) < feat_mask)
        x[fm] = 0.0
    drop_masks = {}
    for name in REL_NAMES:
        e = g["edges"][name]
        if e.shape[1] == 0:
            drop_masks[name] = torch.zeros(0, dtype=torch.bool)
            continue
        keep = torch.from_numpy(rng.random(e.shape[1]) >= edge_drop)
        if not bool(keep.any()):
            keep[int(rng.integers(0, e.shape[1]))] = True
        drop_masks[name] = keep
    edge_index_in = all_edge_index(g, drop_masks)
    return x_in, edge_index_in


# ---------------------------------------------------------------------------
# Training and graph-level scoring
# ---------------------------------------------------------------------------
def subsample_vgae_graph(g: dict, rng: np.random.Generator, max_flows: int = 64) -> dict:
    """VM-scale induced subgraph of a pure-normal CICIDS graph (no rescaling)."""
    n = int(g["n_flows"])
    if n <= max_flows:
        return g
    sel = np.sort(rng.choice(n, size=max_flows, replace=False))
    sel_t = torch.as_tensor(sel, dtype=torch.long)
    e_from = g["edges"]["flow_from_host"][:, sel_t]
    e_to = g["edges"]["flow_to_host"][:, sel_t]
    e_uses = g["edges"]["flow_uses"][:, sel_t]
    used_h = torch.unique(torch.cat([e_from[1], e_to[1]]))
    hremap = torch.full((g["x"]["host"].shape[0],), -1, dtype=torch.long)
    hremap[used_h] = torch.arange(used_h.shape[0], dtype=torch.long)
    used_s = torch.unique(e_uses[1])
    sremap = torch.full((g["x"]["service"].shape[0],), -1, dtype=torch.long)
    sremap[used_s] = torch.arange(used_s.shape[0], dtype=torch.long)
    hh = g["edges"]["host_talks_to"]
    if hh.numel() > 0:
        keep = (hremap[hh[0]] >= 0) & (hremap[hh[1]] >= 0)
        hh = torch.stack([hremap[hh[0][keep]], hremap[hh[1][keep]]], dim=0)
    fid = torch.arange(len(sel), dtype=torch.long)
    return {
        "window": g.get("window", ""),
        "time": g.get("time", ""),
        "n_flows": len(sel),
        "n_hosts": int(used_h.shape[0]),
        "n_services": int(used_s.shape[0]),
        "x": {
            "flow": g["x"]["flow"][sel_t].clone(),
            "host": g["x"]["host"][used_h].clone(),
            "service": g["x"]["service"][used_s].clone(),
        },
        "edges": {
            "flow_from_host": torch.stack([fid, hremap[e_from[1]]], dim=0),
            "flow_to_host": torch.stack([fid, hremap[e_to[1]]], dim=0),
            "flow_uses": torch.stack([fid, sremap[e_uses[1]]], dim=0),
            "host_talks_to": hh,
        },
        "has_attack": False,
        "attack_types": [],
    }


_CICIDS_POOL_CACHE: dict = {}


def load_cicids_normal_pool(pretrain_cfg: dict) -> dict:
    """Load ONLY CICIDS train-split pure-normal graphs; x is already standardised."""
    path = Path(pretrain_cfg["graphs_path"])
    split_csv = Path(pretrain_cfg["split_csv"])
    split = pretrain_cfg.get("split", "train")
    key = (str(path), str(split_csv), split)
    if key in _CICIDS_POOL_CACHE:
        return _CICIDS_POOL_CACHE[key]
    if not path.exists() or not split_csv.exists():
        raise FileNotFoundError(f"CICIDS pure-normal graphs/split not found: {path} / {split_csv}")
    lab_dir = str(REPO / "lab")
    if lab_dir not in sys.path:
        sys.path.insert(0, lab_dir)
    from build_cicids_normal_only_graphs import graph_to_vgae_dict

    graphs = torch.load(path, weights_only=False, map_location="cpu")
    sp = pd.read_csv(split_csv)
    assert len(sp) == len(graphs), (len(sp), len(graphs))
    idx = np.flatnonzero(sp["split"].to_numpy() == split).tolist()
    assert idx, f"no CICIDS graphs in split {split}"
    assert str(pd.Timestamp(graphs[idx[0]].window)) == str(pd.Timestamp(sp.iloc[idx[0]]["window_1min"])), "graphs/split order mismatch"
    # Keep only the train-split pure-normal graphs in memory.
    train_graphs = [graphs[i] for i in idx]
    del graphs
    pool = {
        "graphs": train_graphs,
        "to_dict": graph_to_vgae_dict,
        "split": split,
        "n_total": int(len(sp)),
        "n_split": int(len(idx)),
        "path": str(path),
        "split_csv": str(split_csv),
    }
    _CICIDS_POOL_CACHE[key] = pool
    return pool


def pretrain_cicids_model(seed: int, pretrain_cfg: dict) -> tuple[HeteroVGAE, dict]:
    """Normal-only source-domain pretraining (CICIDS train split; no labels)."""
    pool = load_cicids_normal_pool(pretrain_cfg)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    rng = np.random.default_rng(seed + 9001)
    model = HeteroVGAE()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = int(pretrain_cfg["epochs"])
    gpe = min(int(pretrain_cfg["graphs_per_epoch"]), pool["n_split"])
    max_flows = int(pretrain_cfg["max_flows"])
    history = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        chosen = rng.choice(pool["n_split"], size=gpe, replace=False)
        total = 0.0
        parts = {"feat": 0.0, "struct": 0.0, "kl": 0.0}
        for gi in chosen:
            raw = pool["to_dict"](pool["graphs"][int(gi)])
            g = subsample_vgae_graph(raw, rng, max_flows=max_flows)
            x_in, edge_in = corrupt_graph(g, rng)
            out = model.forward_loss(x_in, edge_in, g, rng)
            total = total + out["loss"]
            parts["feat"] += float(out["feat_loss"].detach())
            parts["struct"] += float(out["struct_loss"].detach())
            parts["kl"] += float(out["kl_loss"].detach())
        loss = total / gpe
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ep in (0, epochs - 1) or (ep + 1) % max(1, epochs // 5) == 0:
            history.append(
                {
                    "epoch": ep + 1,
                    "loss": round(float(loss.detach()), 4),
                    "feat": round(parts["feat"] / gpe, 4),
                    "struct": round(parts["struct"] / gpe, 4),
                    "kl": round(parts["kl"] / gpe, 4),
                }
            )
    meta = {
        "enabled": True,
        "source": "CICIDS2017 pure-normal graphs (train split only; no attack labels)",
        "graphs_path": pretrain_cfg["graphs_path"],
        "split_csv": pretrain_cfg["split_csv"],
        "split": pool["split"],
        "n_split_graphs": pool["n_split"],
        "graphs_per_epoch": gpe,
        "max_flows_per_sampled_graph": max_flows,
        "epochs": epochs,
        "standardisation": "pre-standardised CICIDS train-normal scaler; NOT rescaled (docs/72)",
        "history": history,
    }
    return model, meta


def train_model(train_graphs: List[dict], seed: int, epochs: int = 200, init_model: HeteroVGAE | None = None) -> tuple[HeteroVGAE, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    rng = np.random.default_rng(seed)
    model = init_model if init_model is not None else HeteroVGAE()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    history = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        total = 0.0
        parts = {"feat": 0.0, "struct": 0.0, "kl": 0.0}
        for g in train_graphs:
            x_in, edge_in = corrupt_graph(g, rng)
            out = model.forward_loss(x_in, edge_in, g, rng)
            total = total + out["loss"]
            parts["feat"] += float(out["feat_loss"].detach())
            parts["struct"] += float(out["struct_loss"].detach())
            parts["kl"] += float(out["kl_loss"].detach())
        total = total / len(train_graphs)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ep in (0, epochs - 1) or (ep + 1) % 50 == 0:
            history.append(
                {
                    "epoch": ep + 1,
                    "loss": round(float(total.detach()), 4),
                    "feat": round(parts["feat"] / len(train_graphs), 4),
                    "struct": round(parts["struct"] / len(train_graphs), 4),
                    "kl": round(parts["kl"] / len(train_graphs), 4),
                }
            )
    return model, {"history": history}


def score_graph(model: HeteroVGAE, g: dict, score_seed: int = 12345, k_neg: int = SCORE_NEG_K) -> dict:
    """Deterministic graph-level scoring of one window (no masking, no edge drop)."""
    model.eval()
    with torch.no_grad():
        edge_index = all_edge_index(g, None)
        mu, logstd = model.encode(g["x"], edge_index)
        z = mu  # posterior mean at inference
        x_hat = model.decode_features(z)
        feat_flow = float(F.mse_loss(x_hat["flow"], g["x"]["flow"]))
        feat_host = float(F.mse_loss(x_hat["host"], g["x"]["host"]))
        feat_service = float(F.mse_loss(x_hat["service"], g["x"]["service"]))
        feat = feat_flow + 0.25 * feat_host + 0.25 * feat_service

        rng = np.random.default_rng(score_seed)
        struct = {}
        for name in REL_NAMES:
            pos = g["edges"][name]
            if pos.shape[1] == 0:
                struct[name] = 0.0
                continue
            neg = sample_negative_edges(g, name, rng, k=k_neg)
            lp = model.edge_logits(z, name, pos)
            ln = model.edge_logits(z, name, neg)
            pos_bce = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp))
            neg_bce = F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
            # average per-edge BCE, weighted so positives and negatives contribute equally
            struct[name] = float(0.5 * (pos_bce + neg_bce))
        struct_score = float(sum(REL_WEIGHT[n] * struct[n] for n in REL_NAMES))
        kl = model.kl_per_type(mu, logstd)
        kl_mean = {nt: float(kl[nt].mean()) for nt in NODE_TYPES}
        kl_score = float(sum(kl_mean.values()) / len(NODE_TYPES))
        graph_emb = z["flow"].mean(dim=0).cpu().numpy().astype(np.float64)
    return {
        "feat_flow": feat_flow,
        "feat_host": feat_host,
        "feat_service": feat_service,
        "feat": float(feat),
        "struct": struct_score,
        "struct_by_rel": struct,
        "kl": kl_score,
        "kl_by_type": kl_mean,
        "graph_emb": graph_emb,
        "n_flows": g["n_flows"],
        "n_hosts": g["n_hosts"],
        "n_services": g["n_services"],
        "has_attack": g["has_attack"],
        "attack_types": g["attack_types"],
    }


# ---------------------------------------------------------------------------
# Calibration / evaluation helpers
# ---------------------------------------------------------------------------
def threshold_quantile(cal_scores: np.ndarray, q: float = 0.99) -> float:
    """Quantile of calibration graph scores (with only 4 windows q=.99 ~= max)."""
    return float(np.quantile(cal_scores, q))


def component_standardizer(train_scores: List[dict], keys: List[str]):
    stats = {}
    for k in keys:
        v = np.array([s[k] for s in train_scores], dtype=np.float64)
        mu = float(v.mean())
        sd = float(v.std())
        stats[k] = (mu, max(sd, 1e-4))
    return stats


def apply_component_score(sc: dict, comp_stats: dict, weights: dict) -> float:
    return float(sum(weights[k] * (sc[k] - comp_stats[k][0]) / comp_stats[k][1] for k in weights))


def fit_embedding_oc(train_embs: List[np.ndarray]):
    arr = np.stack(train_embs)
    mu = arr.mean(axis=0)
    var = arr.var(axis=0)
    var = np.maximum(var, 1e-3)
    return {"mean": mu, "var": var}


def embedding_oc_score(sc: dict, oc: dict) -> float:
    return float(np.mean((sc["graph_emb"] - oc["mean"]) ** 2 / oc["var"]))


def binary_counts(rows: List[dict], key: str = "alert_full") -> dict:
    tp = fp = fn = tn = 0
    for r in rows:
        a, y = bool(r[key]), bool(r["attack"])
        tp += int(a and y)
        fp += int(a and not y)
        fn += int((not a) and y)
        tn += int((not a) and (not y))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def majority_rows(per_seed_rows: List[List[dict]]) -> List[dict]:
    """Majority vote + mean/std score across seeds for each evaluation window."""
    n_seeds = len(per_seed_rows)
    alert_keys = [k for k in per_seed_rows[0][0] if k.startswith("alert_")]
    score_keys = [k for k in per_seed_rows[0][0] if k.startswith("score_")]
    out = []
    for i in range(len(per_seed_rows[0])):
        base = dict(per_seed_rows[0][i])
        for k in alert_keys:
            votes = sum(1 for s in per_seed_rows if bool(s[i][k]))
            base["votes_" + k[6:]] = votes
            base[k] = votes > n_seeds / 2
        for k in score_keys:
            vals = [float(s[i][k]) for s in per_seed_rows]
            base[k + "_mean"] = float(np.mean(vals))
            base[k + "_std"] = float(np.std(vals))
        out.append(base)
    return out


def counts_by_campaign(rows: List[dict], alert_key: str) -> dict:
    """TP/FP/FN/TN pooled and per campaign."""
    out = {"pooled": binary_counts(rows, alert_key)}
    for camp in sorted({r["campaign"] for r in rows}):
        out[camp] = binary_counts([r for r in rows if r["campaign"] == camp], alert_key)
    return out


def recall_by_attack_type(rows: List[dict], alert_key: str) -> dict:
    """Window-level recall per attack type (a multi-type window counts for each)."""
    out = {}
    for t, nm in ATTACK_TYPE_NAMES.items():
        m = [r for r in rows if t in r["attack_types"]]
        alerts = sum(1 for r in m if bool(r[alert_key]))
        out[nm] = {"windows": len(m), "alerts": alerts, "recall": (alerts / len(m)) if m else None}
    return out


def auc_metrics(rows: List[dict], score_key: str) -> dict:
    """Descriptive window-level AUROC/AP (small n; report with all scores)."""
    y = np.array([1 if r["attack"] else 0 for r in rows], dtype=int)
    s = np.array([float(r[score_key]) for r in rows], dtype=float)
    out = {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "score": score_key}
    if y.min() == y.max():
        out.update({"auroc": None, "ap": None, "note": "single class"})
        return out
    out["auroc"] = float(roc_auc_score(y, s))
    out["ap"] = float(average_precision_score(y, s))
    return out


def run_victim(
    name: str,
    epochs: int,
    seeds: List[int],
    protocol: str = "ext",
    n_train: int | None = None,
    n_cal: int | None = None,
    drop_edge_windows: bool = False,
    campaigns: List[str] | None = None,
    pretrain_cfg: dict | None = None,
    min_normal_flows: int | None = None,
    verbose: bool = True,
) -> dict:
    """Train one model per seed on target-normal windows and evaluate all campaigns."""
    cfg = VICTIMS[name]
    pcfg = PROTOCOLS[protocol]
    n_train_req = pcfg["train_windows"] if n_train is None else n_train
    n_cal_req = pcfg["cal_windows"] if n_cal is None else n_cal
    t0 = time.time()

    normal_tag = f"new_machine{cfg['num']}_{pcfg['normal_suffix']}"
    norm_path = LAB / f"{normal_tag}_predictions.csv"
    if not norm_path.exists():
        raise FileNotFoundError(f"normal predictions not found: {norm_path}")

    norm_wins = load_windows(normal_tag)
    norm_keys_all = sorted(norm_wins)
    # Drop incomplete/partial baseline windows (e.g. victim4 14:48 has 1 flow).
    min_flows_eff = (20 if protocol == "ext" else 0) if min_normal_flows is None else int(min_normal_flows)
    dropped_low_flow = [k for k in norm_keys_all if len(norm_wins[k]) < min_flows_eff]
    norm_keys = [k for k in norm_keys_all if k not in set(dropped_low_flow)]
    if verbose and dropped_low_flow:
        print(f"[{name}] dropping {len(dropped_low_flow)} normal windows below {min_flows_eff} flows: {[(k, len(norm_wins[k])) for k in dropped_low_flow]}", flush=True)
    span_min = (
        (pd.Timestamp(norm_keys[-1]) - pd.Timestamp(norm_keys[0])).total_seconds() / 60.0
        if len(norm_keys) > 1
        else 0.0
    )
    total_flows = int(sum(len(norm_wins[k]) for k in norm_keys))
    # Guard against partial/old extended captures: the failed 30-min attempt had
    # only 36 packets.  A valid 30-min baseline has ~29-30 full 1-min windows and
    # >1000 flows; refuse to train/calibrate on a stale or partial prediction file.
    if protocol == "ext":
        if len(norm_keys) < 24 or span_min < 20 or total_flows < 300:
            raise RuntimeError(
                f"{normal_tag}_predictions.csv looks incomplete/partial: windows={len(norm_keys)}, "
                f"span_min={span_min:.1f}, total_flows={total_flows}. Refusing to run extended protocol; "
                "wait for complete 30-min predictions."
            )
    train_keys, cal_keys, split_meta = split_normal_windows(
        norm_keys, n_train_req, n_cal_req, drop_edge_windows=drop_edge_windows
    )
    split_meta.update({"span_min": round(span_min, 2) if protocol == "ext" else None, "total_flows": total_flows})
    split_meta.update(
        {
            "n_normal_windows_raw": len(norm_keys_all),
            "min_normal_flows_filter": min_flows_eff,
            "dropped_low_flow_windows": [(k, int(len(norm_wins[k]))) for k in dropped_low_flow],
        }
    )
    camp_tags, missing_camps = discover_campaigns(name, explicit=campaigns)
    if not camp_tags:
        raise FileNotFoundError(f"no attack prediction CSVs found for {name} (looked for new_machine{cfg['num']}_attack*)")
    if verbose and missing_camps:
        print(f"[{name}] campaigns not present yet: {missing_camps}", flush=True)

    # Normal graphs first: scaler is fit ONLY on train normal windows.
    raw_norm = {k: build_raw_graph(norm_wins[k], k) for k in norm_keys}
    scaler = FeatureScaler([raw_norm[k] for k in train_keys])
    norm_graphs = {k: scaler.transform_graph(raw_norm[k]) for k in norm_keys}
    train_graphs = [norm_graphs[k] for k in train_keys]
    cal_graphs = [norm_graphs[k] for k in cal_keys]
    maxn_train = max(g["n_flows"] for g in train_graphs)
    maxn_cal = max(g["n_flows"] for g in cal_graphs)
    max_hosts_train = max(g["n_hosts"] for g in train_graphs)
    max_src_hosts_train = max(g["n_src_hosts"] for g in train_graphs)
    max_services_train = max(g["n_services"] for g in train_graphs)
    # Same-threshold-rule simple count baselines: max over the 4/10 calibration
    # windows (fair comparison with the graph score's max(cal) threshold).
    cal_max_counts = {
        "n": max(g["n_flows"] for g in cal_graphs),
        "n_hosts": max(g["n_hosts"] for g in cal_graphs),
        "n_src_hosts": max(g["n_src_hosts"] for g in cal_graphs),
        "n_services": max(g["n_services"] for g in cal_graphs),
    }

    # Campaigns are loaded in separate namespaces; full datetime is the key.
    camp_windows: Dict[str, List[str]] = {}
    camp_graphs: Dict[str, Dict[str, dict]] = {}
    for camp in camp_tags:
        wins = load_windows(camp)
        ks = sorted(wins)
        raw_c = {k: build_raw_graph(wins[k], k) for k in ks}
        camp_windows[camp] = ks
        camp_graphs[camp] = {k: scaler.transform_graph(raw_c[k]) for k in ks}
    # Guard against the old HH:MM collision failure mode.
    for camp, ks in camp_windows.items():
        assert len(set(ks)) == len(ks), f"duplicate full-datetime keys in {camp}"

    if verbose:
        print(f"\n==== {name} [{protocol}] ====", flush=True)
        print(f"normal tag: {normal_tag}; loaded {len(norm_keys)} windows; split {len(train_keys)} train / {len(cal_keys)} cal", flush=True)
        print(f"train windows: {train_keys}", flush=True)
        print(f"cal windows:   {cal_keys}", flush=True)
        print(f"campaigns: {camp_tags}; missing candidates: {missing_camps}", flush=True)
        for camp, ks in camp_windows.items():
            print(f"  {camp}: {len(ks)} windows, first (warm-up) {ks[0]}, n={[camp_graphs[camp][k]['n_flows'] for k in ks]}", flush=True)
        print(
            f"max train normal: n={maxn_train}, hosts={max_hosts_train}, src_hosts={max_src_hosts_train}, services={max_services_train}; max cal n={maxn_cal}",
            flush=True,
        )
        print(
            "graph sizes train (n,H,S):",
            [(g["n_flows"], g["n_hosts"], g["n_services"]) for g in train_graphs],
            flush=True,
        )

    # Component weights fixed a priori: equal weight for feature / structure / KL.
    COMP_WEIGHTS = {"feat": 1 / 3, "struct": 1 / 3, "kl": 1 / 3}
    comp_keys = list(COMP_WEIGHTS)
    var_keys = ["full", "feat", "struct", "kl", "emb"] + ["rel_" + n for n in REL_NAMES]

    per_seed = []
    for seed in seeds:
        pretrain_meta = None
        init_model = None
        if pretrain_cfg and pretrain_cfg.get("enabled"):
            init_model, pretrain_meta = pretrain_cicids_model(seed, pretrain_cfg)
            if verbose:
                print(
                    f"seed {seed}: CICIDS pure-normal pretrain done: split={pretrain_meta['split']} "
                    f"graphs={pretrain_meta['n_split_graphs']} epochs={pretrain_meta['epochs']} "
                    f"gpe={pretrain_meta['graphs_per_epoch']} max_flows={pretrain_meta['max_flows_per_sampled_graph']}",
                    flush=True,
                )
        model, hist = train_model(train_graphs, seed, epochs=epochs, init_model=init_model)
        train_scores = [score_graph(model, g) for g in train_graphs]
        cal_scores = [score_graph(model, g) for g in cal_graphs]
        atk_scores = {
            (camp, k): score_graph(model, g)
            for camp in camp_tags
            for k, g in camp_graphs[camp].items()
        }
        comp_stats = component_standardizer(train_scores, comp_keys)
        oc = fit_embedding_oc([s["graph_emb"] for s in train_scores])

        def variants(sc: dict) -> dict:
            return {
                "full": apply_component_score(sc, comp_stats, COMP_WEIGHTS),
                "feat": apply_component_score(sc, comp_stats, {"feat": 1.0}),
                "struct": apply_component_score(sc, comp_stats, {"struct": 1.0}),
                "kl": apply_component_score(sc, comp_stats, {"kl": 1.0}),
                "emb": embedding_oc_score(sc, oc),
            }

        def variants_all(sc: dict) -> dict:
            v = variants(sc)
            for n in REL_NAMES:
                v["rel_" + n] = sc["struct_by_rel"][n]
            return v

        cal_v = {v: np.array([variants_all(s)[v] for s in cal_scores], dtype=np.float64) for v in var_keys}
        thr_v = {v: float(cal_v[v].max()) for v in cal_v}
        cal_alerts = {v: int((cal_v[v] > thr_v[v]).sum()) for v in cal_v}
        raw_cal = {
            "feat": np.array([s["feat"] for s in cal_scores], dtype=np.float64),
            "struct": np.array([s["struct"] for s in cal_scores], dtype=np.float64),
            "kl": np.array([s["kl"] for s in cal_scores], dtype=np.float64),
        }
        raw_thr = {k: float(v.max()) for k, v in raw_cal.items()}
        alt_thr = {}
        for base in ("full", "struct"):
            alt_thr[base] = {
                "max": thr_v[base],
                "max_x1.05": float(cal_v[base].max() * 1.05),
                "mean_plus_2sd": float(cal_v[base].mean() + 2 * cal_v[base].std()),
                "mean_plus_3sd": float(cal_v[base].mean() + 3 * cal_v[base].std()),
                "q99": threshold_quantile(cal_v[base], 0.99),
            }

        rows = []
        for camp in camp_tags:
            for ci, k in enumerate(camp_windows[camp]):
                g = camp_graphs[camp][k]
                sc = atk_scores[(camp, k)]
                v = variants_all(sc)
                row = {
                    "campaign": camp,
                    "campaign_window_i": ci,
                    "window": k,
                    "time": g["time"],
                    "n": g["n_flows"],
                    "n_hosts": g["n_hosts"],
                    "n_src_hosts": g["n_src_hosts"],
                    "n_dst_hosts": g["n_dst_hosts"],
                    "n_services": g["n_services"],
                    "attack": g["has_attack"],
                    "attack_types": g["attack_types"],
                    "warmup_skipped": ci == 0,
                    "feat": round(sc["feat"], 6),
                    "feat_flow": round(sc["feat_flow"], 6),
                    "feat_host": round(sc["feat_host"], 6),
                    "feat_service": round(sc["feat_service"], 6),
                    "struct": round(sc["struct"], 6),
                    "struct_by_rel": {kk: round(vv, 6) for kk, vv in sc["struct_by_rel"].items()},
                    "kl": round(sc["kl"], 6),
                    "kl_by_type": {kk: round(vv, 6) for kk, vv in sc["kl_by_type"].items()},
                    "threshold_struct": round(thr_v["struct"], 6),
                    "margin_struct": round(v["struct"] - thr_v["struct"], 6),
                    "raw_threshold_struct": round(raw_thr["struct"], 6),
                    "raw_margin_struct": round(sc["struct"] - raw_thr["struct"], 6),
                    "alert_n_gt_max_train": bool(g["n_flows"] > maxn_train),
                    "alert_n_gt_2max_train": bool(g["n_flows"] > 2 * maxn_train),
                    "alert_hosts_gt_max_train": bool(g["n_hosts"] > max_hosts_train),
                    "alert_src_hosts_gt_max_train": bool(g["n_src_hosts"] > max_src_hosts_train),
                    "alert_services_gt_max_train": bool(g["n_services"] > max_services_train),
                    "alert_n_gt_max_cal": bool(g["n_flows"] > cal_max_counts["n"]),
                    "alert_hosts_gt_max_cal": bool(g["n_hosts"] > cal_max_counts["n_hosts"]),
                    "alert_src_hosts_gt_max_cal": bool(g["n_src_hosts"] > cal_max_counts["n_src_hosts"]),
                    "alert_services_gt_max_cal": bool(g["n_services"] > cal_max_counts["n_services"]),
                }
                for vk in var_keys:
                    row["score_" + vk] = round(v[vk], 6)
                    row["alert_" + vk] = bool(v[vk] > thr_v[vk])
                for base in ("full", "struct"):
                    for alt, t in alt_thr[base].items():
                        row[f"alert_{base}_{alt}"] = bool(v[base] > t)
                rows.append(row)

        eval_rows = [r for r in rows if not r["warmup_skipped"]]
        counts_by_camp = {vk: counts_by_campaign(eval_rows, "alert_" + vk) for vk in var_keys}
        n_only_counts = {
            "n_gt_max_train": counts_by_campaign(eval_rows, "alert_n_gt_max_train"),
            "n_gt_2max_train": counts_by_campaign(eval_rows, "alert_n_gt_2max_train"),
        }
        host_count_counts = {
            "hosts_gt_max_train": counts_by_campaign(eval_rows, "alert_hosts_gt_max_train"),
            "src_hosts_gt_max_train": counts_by_campaign(eval_rows, "alert_src_hosts_gt_max_train"),
            "services_gt_max_train": counts_by_campaign(eval_rows, "alert_services_gt_max_train"),
        }
        alt_counts = {
            base: {a: binary_counts(eval_rows, f"alert_{base}_{a}") for a in alt_thr[base]} for base in ("full", "struct")
        }
        seed_result = {
            "seed": seed,
            "maxn_train": maxn_train,
            "maxn_cal": maxn_cal,
            "thresholds": {v: round(thr_v[v], 6) for v in thr_v},
            "raw_thresholds": {k: round(t, 6) for k, t in raw_thr.items()},
            "alt_thresholds": {base: {a: round(t, 6) for a, t in alt_thr[base].items()} for base in alt_thr},
            "calibration_cal_alerts_at_threshold": cal_alerts,
            "train_component_stats": {k: {"mean": round(v[0], 6), "std": round(v[1], 6)} for k, v in comp_stats.items()},
            "cal_scores": {
                "raw": [
                    {
                        "window": k,
                        "time": k[11:16],
                        "feat": round(s["feat"], 6),
                        "struct": round(s["struct"], 6),
                        "kl": round(s["kl"], 6),
                        "struct_by_rel": {kk: round(vv, 6) for kk, vv in s["struct_by_rel"].items()},
                    }
                    for k, s in zip(cal_keys, cal_scores)
                ],
                "standardised": {v: [round(float(x), 6) for x in cal_v[v]] for v in cal_v},
            },
            "history": hist["history"],
            "pretrain": pretrain_meta if pretrain_meta is not None else {"enabled": False},
            "rows": rows,
            "counts_by_campaign": counts_by_camp,
            "n_only_counts": n_only_counts,
            "host_count_counts": host_count_counts,
            "alt_counts": alt_counts,
            "recall_by_type": {vk: recall_by_attack_type(eval_rows, "alert_" + vk) for vk in var_keys},
            "n_only_recall_by_type": {
                "n_gt_max_train": recall_by_attack_type(eval_rows, "alert_n_gt_max_train"),
                "n_gt_2max_train": recall_by_attack_type(eval_rows, "alert_n_gt_2max_train"),
            },
            "auc": {vk: auc_metrics(eval_rows, "score_" + vk) for vk in var_keys},
        }
        per_seed.append(seed_result)
        if verbose:
            print(f"seed {seed}: maxn_train={maxn_train}; struct threshold={thr_v['struct']:.6f} (raw {raw_thr['struct']:.6f})", flush=True)
            print("  struct pooled counts:", counts_by_camp["struct"]["pooled"], flush=True)
            print("  n-only n>max_train:", n_only_counts["n_gt_max_train"]["pooled"], "n>2*max_train:", n_only_counts["n_gt_2max_train"]["pooled"], flush=True)
            print("  count baselines pooled:", {k: v["pooled"] for k, v in host_count_counts.items()}, flush=True)
            for r in eval_rows:
                print(
                    f"   {r['campaign']} {r['time']} n={r['n']} atk={r['attack']}{r['attack_types']} "
                    f"struct={r['score_struct']:.2f} margin={r['margin_struct']:.2f} alert_struct={r['alert_struct']} "
                    f"full={r['alert_full']} | n>max={r['alert_n_gt_max_train']} n>2max={r['alert_n_gt_2max_train']}",
                    flush=True,
                )

    # Majority vote across seeds (rows are aligned across seeds).
    maj_all = majority_rows([s["rows"] for s in per_seed])
    maj_eval = [r for r in maj_all if not r["warmup_skipped"]]
    maj_counts = {vk: counts_by_campaign(maj_eval, "alert_" + vk) for vk in var_keys}
    maj_recall = {vk: recall_by_attack_type(maj_eval, "alert_" + vk) for vk in var_keys}
    maj_n_only = {
        "n_gt_max_train": counts_by_campaign(maj_eval, "alert_n_gt_max_train"),
        "n_gt_2max_train": counts_by_campaign(maj_eval, "alert_n_gt_2max_train"),
    }
    maj_n_recall = {
        "n_gt_max_train": recall_by_attack_type(maj_eval, "alert_n_gt_max_train"),
        "n_gt_2max_train": recall_by_attack_type(maj_eval, "alert_n_gt_2max_train"),
    }
    maj_host_counts = {
        "hosts_gt_max_train": counts_by_campaign(maj_eval, "alert_hosts_gt_max_train"),
        "src_hosts_gt_max_train": counts_by_campaign(maj_eval, "alert_src_hosts_gt_max_train"),
        "services_gt_max_train": counts_by_campaign(maj_eval, "alert_services_gt_max_train"),
    }
    maj_host_recall = {
        "hosts_gt_max_train": recall_by_attack_type(maj_eval, "alert_hosts_gt_max_train"),
        "src_hosts_gt_max_train": recall_by_attack_type(maj_eval, "alert_src_hosts_gt_max_train"),
        "services_gt_max_train": recall_by_attack_type(maj_eval, "alert_services_gt_max_train"),
    }
    maj_cal_counts = {
        "n_gt_max_cal": counts_by_campaign(maj_eval, "alert_n_gt_max_cal"),
        "hosts_gt_max_cal": counts_by_campaign(maj_eval, "alert_hosts_gt_max_cal"),
        "src_hosts_gt_max_cal": counts_by_campaign(maj_eval, "alert_src_hosts_gt_max_cal"),
        "services_gt_max_cal": counts_by_campaign(maj_eval, "alert_services_gt_max_cal"),
    }
    maj_cal_recall = {
        "n_gt_max_cal": recall_by_attack_type(maj_eval, "alert_n_gt_max_cal"),
        "hosts_gt_max_cal": recall_by_attack_type(maj_eval, "alert_hosts_gt_max_cal"),
        "src_hosts_gt_max_cal": recall_by_attack_type(maj_eval, "alert_src_hosts_gt_max_cal"),
        "services_gt_max_cal": recall_by_attack_type(maj_eval, "alert_services_gt_max_cal"),
    }
    # Correlations of primary score with window size.
    n_arr = np.array([r["n"] for r in maj_eval], dtype=float)
    h_arr = np.array([r["n_hosts"] for r in maj_eval], dtype=float)
    sh_arr = np.array([r["n_src_hosts"] for r in maj_eval], dtype=float)
    sv_arr = np.array([r["n_services"] for r in maj_eval], dtype=float)
    s_arr = np.array([r["score_struct_mean"] for r in maj_eval], dtype=float)
    raw_arr = np.array([r["struct"] for r in maj_eval], dtype=float)
    try:
        from scipy.stats import spearmanr

        sp = float(spearmanr(n_arr, s_arr).correlation)
        sp_raw = float(spearmanr(n_arr, raw_arr).correlation)
        sp_h = float(spearmanr(h_arr, s_arr).correlation)
        sp_sh = float(spearmanr(sh_arr, s_arr).correlation)
        sp_sv = float(spearmanr(sv_arr, s_arr).correlation)
    except Exception:
        sp = sp_raw = sp_h = sp_sh = sp_sv = None
    corr = {
        "note": "window-level descriptive only (n=all eval windows across campaigns)",
        "pearson_score_struct_mean_vs_n": float(np.corrcoef(n_arr, s_arr)[0, 1]) if len(n_arr) > 1 else None,
        "spearman_score_struct_mean_vs_n": sp,
        "spearman_raw_struct_vs_n": sp_raw,
        "spearman_score_struct_mean_vs_n_hosts": sp_h,
        "spearman_score_struct_mean_vs_n_src_hosts": sp_sh,
        "spearman_score_struct_mean_vs_n_services": sp_sv,
    }

    # Warm-up rows and per-campaign majority summary (campaign first windows).
    warmup_rows = []
    for s in per_seed:
        for r in s["rows"]:
            if r["warmup_skipped"]:
                warmup_rows.append(
                    {
                        "seed": s["seed"],
                        "campaign": r["campaign"],
                        "window": r["window"],
                        "time": r["time"],
                        "n": r["n"],
                        "n_hosts": r["n_hosts"],
                        "n_src_hosts": r["n_src_hosts"],
                        "n_services": r["n_services"],
                        "attack": r["attack"],
                        "attack_types": r["attack_types"],
                        "score_full": r["score_full"],
                        "alert_full": r["alert_full"],
                        "score_struct": r["score_struct"],
                        "alert_struct": r["alert_struct"],
                        "score_feat": r["score_feat"],
                        "score_kl": r["score_kl"],
                        "margin_struct": r["margin_struct"],
                    }
                )
    warmup_by_camp = []
    for r in maj_all:
        if not r["warmup_skipped"]:
            continue
        per_seed_struct = [
            {"seed": s["seed"], "score_struct": next(x["score_struct"] for x in s["rows"] if x["campaign"] == r["campaign"] and x["window"] == r["window"]), "alert_struct": next(x["alert_struct"] for x in s["rows"] if x["campaign"] == r["campaign"] and x["window"] == r["window"])}
            for s in per_seed
        ]
        warmup_by_camp.append(
            {
                "campaign": r["campaign"],
                "window": r["window"],
                "time": r["time"],
                "n": r["n"],
                "attack": r["attack"],
                "attack_types": r["attack_types"],
                "struct_votes": r.get("votes_struct", 0),
                "alert_struct_majority": r["alert_struct"],
                "alert_full_majority": r["alert_full"],
                "per_seed": per_seed_struct,
            }
        )

    # Baseline reference: legacy 10-min results only; ext needs a matched rerun.
    if protocol == "legacy":
        baseline = None
        try:
            if name == "victim4":
                b = json.loads((REPO / "results" / "v21_highcount_eval.json").read_text())["new_machine4"]
                baseline = {"source": "results/v21_highcount_eval.json:new_machine4", "protocol": "legacy-10min", "tp": b["tp"], "fp": b["fp"], "fn": b["fn"], "tn": b["tn"], "rows": b["rows"]}
            elif name == "victim7":
                b = json.loads((REPO / "results" / "new_machine7_validation.json").read_text())
                baseline = {"source": "results/new_machine7_validation.json", "protocol": "legacy-10min", "tp": b["tp"], "fp": b["fp"], "fn": b["fn"], "tn": b["tn"], "rows": [{k: r.get(k) for k in ("time", "n", "attack", "alert")} for r in b["windows"] if not r.get("warmup", False)]}
        except Exception as e:  # pragma: no cover
            baseline = {"error": repr(e)}
    else:
        baseline = {
            "status": "not_recomputed_in_this_script",
            "protocol": "ext-30min",
            "note": "30-min matched AE v2.1 rerun (CICIDS Normal 30k + target 30-min normal train, same split/threshold rule) is required for a fair comparison; see docs/70. Do not compare extended VGAE counts against the 10-min AE counts.",
            "legacy_10min_reference": {"victim4": "3/0/0/2", "victim7": "3/0/0/1", "source": "results/v21_highcount_eval.json / results/new_machine7_validation.json"},
        }

    config = {
        "protocol": protocol,
        "normal_tag": normal_tag,
        "campaigns": camp_tags,
        "campaigns_expected_missing": missing_camps,
        "epochs": epochs,
        "seeds": seeds,
        "feature_dim": FEAT_DIM,
        "feature_normalisation": "target-normal train windows only; constant dims keep unit scale; clip +/-8",
        "relations": [{"name": n, "src": s, "dst": d, "struct_weight": w} for n, s, d, w in RELATIONS],
        "host_features": "structural counts/roles only (no raw IP)",
        "service_features": "log1p(dst_port), protocol",
        "node_mask": 0.20,
        "feat_mask": 0.15,
        "edge_drop": 0.20,
        "kl_weight": 0.10,
        "component_weights": COMP_WEIGHTS,
        "score_neg_k": SCORE_NEG_K,
        "threshold_rule": "maximum of the calibration-window graph scores per seed (0 calibration alerts by construction); q99/max*1.05/mean+2sd/mean+3sd reported as sensitivity",
        "primary_score": PRIMARY_SCORE,
        "primary_disclosure": PRIMARY_DISCLOSURE,
        "working_score": "struct (structure reconstruction); full = equal-weight feat+struct+KL is the pre-declared combination and is reported as an ablation",
        "warmup": "first window of EACH campaign skipped (per campaign), no alert counted; full datetime keys",
        "n_only_rules": {"n_gt_max_train": "n > max train-normal window flows", "n_gt_2max_train": "n > 2 * max train-normal window flows"},
        "host_count_rules": {
            "hosts_gt_max_train": "n_hosts > max train-normal window hosts",
            "src_hosts_gt_max_train": "n_src_hosts > max train-normal window distinct source hosts",
            "services_gt_max_train": "n_services > max train-normal window services",
        },
        "host_count_train_max": {"n_hosts": max_hosts_train, "n_src_hosts": max_src_hosts_train, "n_services": max_services_train},
        "calibrated_count_rules": {
            "n_gt_max_cal": "n > max calibration-window flow count",
            "hosts_gt_max_cal": "n_hosts > max calibration-window hosts",
            "src_hosts_gt_max_cal": "n_src_hosts > max calibration-window distinct source hosts",
            "services_gt_max_cal": "n_services > max calibration-window services",
        },
        "calibrated_count_cal_max": cal_max_counts,
        "pretrain": pretrain_cfg if pretrain_cfg else {"enabled": False},
        "split": split_meta,
        "max_normal_train_window_flows": maxn_train,
        "max_normal_cal_window_flows": maxn_cal,
    }
    result = {
        "victim": name,
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "windows": {
            "normal": norm_keys,
            "train": train_keys,
            "cal": cal_keys,
            "campaigns": camp_windows,
            "warmup_skipped": {camp: ks[0] for camp, ks in camp_windows.items()},
        },
        "baseline_ae_v21": baseline,
        "primary": {
            "score": PRIMARY_SCORE,
            "disclosure": PRIMARY_DISCLOSURE,
            "threshold_rule": "max(calibration graph scores) per seed; 0 calibration alerts by construction",
            "aggregation": "majority vote across seeds for decisions; per-seed and 3-seed mean scores reported",
            "majority_counts_by_campaign": maj_counts[PRIMARY_SCORE],
            "majority_recall_by_type": maj_recall[PRIMARY_SCORE],
            "majority_auc": auc_metrics(maj_eval, "score_struct_mean"),
            "majority_warmup": warmup_by_camp,
            "per_seed_counts_by_campaign": {s["seed"]: s["counts_by_campaign"][PRIMARY_SCORE] for s in per_seed},
            "per_seed_recall_by_type": {s["seed"]: s["recall_by_type"][PRIMARY_SCORE] for s in per_seed},
            "per_seed_calibration_cal_alerts": {s["seed"]: s["calibration_cal_alerts_at_threshold"][PRIMARY_SCORE] for s in per_seed},
        },
        "ablations": {
            "majority_counts_by_campaign": {vk: maj_counts[vk] for vk in var_keys},
            "majority_recall_by_type": {vk: maj_recall[vk] for vk in var_keys},
            "auc_3seed_mean": {vk: auc_metrics(maj_eval, "score_" + vk + "_mean") for vk in var_keys},
        },
        "n_only_baseline": {
            "max_normal_train_window_flows": maxn_train,
            "max_normal_cal_window_flows": maxn_cal,
            "rules": {"n_gt_max_train": "n > max train-normal window flows", "n_gt_2max_train": "n > 2 * max train-normal window flows"},
            "counts_by_campaign": maj_n_only,
            "recall_by_type": maj_n_recall,
        },
        "host_count_baselines": {
            "max_train": {"n_hosts": max_hosts_train, "n_src_hosts": max_src_hosts_train, "n_services": max_services_train},
            "rules": {
                "hosts_gt_max_train": "n_hosts > max train-normal window hosts",
                "src_hosts_gt_max_train": "n_src_hosts > max train-normal window distinct source hosts",
                "services_gt_max_train": "n_services > max train-normal window services",
            },
            "counts_by_campaign": maj_host_counts,
            "recall_by_type": maj_host_recall,
        },
        "calibrated_count_baselines": {
            "threshold_rule": "max over calibration windows for each statistic (same rule as graph score); no attack labels",
            "cal_max": cal_max_counts,
            "rules": {
                "n_gt_max_cal": "n > max calibration-window flow count",
                "hosts_gt_max_cal": "n_hosts > max calibration-window hosts",
                "src_hosts_gt_max_cal": "n_src_hosts > max calibration-window distinct source hosts",
                "services_gt_max_cal": "n_services > max calibration-window services",
            },
            "counts_by_campaign": maj_cal_counts,
            "recall_by_type": maj_cal_recall,
        },
        "correlation_primary_vs_n": corr,
        "pretrain_enabled": bool(pretrain_cfg and pretrain_cfg.get("enabled")),
        "pretrain_meta": [s["pretrain"] for s in per_seed],
        "per_seed": per_seed,
        "majority": {
            "rows": maj_all,
            "counts_by_campaign": maj_counts,
            "recall_by_type": maj_recall,
            "n_only_counts": maj_n_only,
            "n_only_recall_by_type": maj_n_recall,
            "host_count_counts": maj_host_counts,
            "host_count_recall_by_type": maj_host_recall,
            "calibrated_count_counts": maj_cal_counts,
            "calibrated_count_recall_by_type": maj_cal_recall,
        },
        "warmup_rows": warmup_rows,
        "warmup_by_campaign": warmup_by_camp,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return result


def run_smoke(epochs: int = 8) -> None:
    """Assert graph/model invariants and the legacy path without caring about accuracy."""
    print("smoke: loading victim4 legacy windows...", flush=True)
    norm_wins = load_windows("new_machine4_normal")
    atk_wins = load_windows("new_machine4_attack")
    norm_keys = sorted(norm_wins)
    assert all(len(k) == 16 and k[4] == "-" and k[13] == ":" for k in norm_keys), norm_keys
    train_keys, cal_keys, meta = split_normal_windows(norm_keys, 7, 4)
    assert (len(train_keys), len(cal_keys)) == (7, 4), meta
    raw = {k: build_raw_graph(norm_wins[k], k) for k in norm_keys}
    raw.update({k: build_raw_graph(atk_wins[k], k) for k in sorted(atk_wins)})
    scaler = FeatureScaler([raw[k] for k in train_keys])
    graphs = {k: scaler.transform_graph(raw[k]) for k in raw}
    g = graphs["2026-12-28 10:36"]
    assert g["window"] == "2026-12-28 10:36" and g["time"] == "10:36"
    assert g["x"]["flow"].shape == (g["n_flows"], 99)
    assert g["x"]["host"].shape == (g["n_hosts"], HOST_DIM)
    assert g["x"]["service"].shape == (g["n_services"], SVC_DIM)
    assert torch.isfinite(g["x"]["flow"]).all()
    assert g["x"]["host"].abs().max() <= 8
    print("smoke: full-datetime keys + graph shapes ok", {k: tuple(v.shape) for k, v in g["x"].items()}, flush=True)
    train_graphs = [graphs[k] for k in train_keys]
    model, hist = train_model(train_graphs, 42, epochs=epochs)
    assert torch.isfinite(torch.tensor(hist["history"][-1]["loss"]))
    sc = score_graph(model, graphs["2026-12-28 10:47"])
    sc2 = score_graph(model, graphs["2026-12-28 10:36"])
    sc3 = score_graph(model, graphs["2026-12-28 10:47"])
    assert all(np.isfinite(sc[k]) for k in ("feat", "struct", "kl")) and np.isfinite(sc2["struct"])
    assert abs(sc["struct"] - sc3["struct"]) < 1e-9
    print("smoke: finite deterministic scores ok", {k: round(sc[k], 4) for k in ("feat", "struct", "kl")}, flush=True)
    # Exercise the full generalized runner on legacy data (single campaign, 7/4).
    res = run_victim("victim4", epochs=epochs, seeds=[42], protocol="legacy", verbose=False)
    p = res["primary"]["majority_counts_by_campaign"]["pooled"]
    assert set(p.keys()) == {"tp", "fp", "fn", "tn"}
    assert res["baseline_ae_v21"] and res["baseline_ae_v21"]["tp"] in (0, 1, 2, 3)
    assert res["config"]["primary_score"] == "struct"
    assert res["majority"]["rows"] and all("window" in r and len(r["window"]) == 16 for r in res["majority"]["rows"])
    print("smoke: generalized runner ok; legacy victim4 struct pooled (1 seed, short epochs):", p, flush=True)
    print("smoke: PASS", flush=True)


def git_commit() -> str | None:
    try:
        import subprocess

        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="ext")
    ap.add_argument("--victims", nargs="+", default=["victim4", "victim7"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--normal-train", type=int, default=None, help="override train window count (default: ext 20 / legacy 7)")
    ap.add_argument("--normal-cal", type=int, default=None, help="override calibration window count (default: ext 10 / legacy 4)")
    ap.add_argument("--drop-edge-windows", action="store_true", help="drop first and last normal window before split")
    ap.add_argument("--min-normal-flows", type=int, default=None, help="drop normal windows with fewer flows before split (default: ext 20, legacy 0)")
    ap.add_argument("--campaigns", nargs="+", default=None, help="explicit attack tags (use with a single victim; default auto-discover)")
    ap.add_argument("--cicids-pretrain", action="store_true", help="optional CICIDS2017 pure-normal (train split only) pretraining before target training")
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--pretrain-graphs-per-epoch", type=int, default=16)
    ap.add_argument("--pretrain-flow-sample", type=int, default=64, help="max flow nodes per sampled CICIDS graph (VM-scale subsample)")
    ap.add_argument("--pretrain-graphs-path", type=str, default=None)
    ap.add_argument("--pretrain-split-csv", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    if args.smoke:
        run_smoke(epochs=min(args.epochs, 12))
        return
    pretrain_cfg = None
    if args.cicids_pretrain:
        cdir = Path(EXPERIMENTS) / "cicids2017_normal_only_graphs"
        pretrain_cfg = {
            "enabled": True,
            "graphs_path": args.pretrain_graphs_path or str(cdir / "cicids2017_normal_only_graphs.pt"),
            "split_csv": args.pretrain_split_csv or str(cdir / "window_split_normal.csv"),
            "split": "train",
            "epochs": args.pretrain_epochs,
            "graphs_per_epoch": args.pretrain_graphs_per_epoch,
            "max_flows": args.pretrain_flow_sample,
            "note": "CICIDS2017 pure-normal graphs; train split only; x pre-standardised and NOT rescaled; no attack labels.",
        }
    if args.out:
        out_path = args.out
    elif args.protocol == "ext":
        out_path = "results/vgae_anomaly_ext_cicids_pretrain.json" if args.cicids_pretrain else "results/vgae_anomaly_ext.json"
    else:
        out_path = "/tmp/vgae_anomaly_proto_cicids_pretrain.json" if args.cicids_pretrain else "/tmp/vgae_anomaly_proto.json"
    out = {
        "meta": {
            "script": "lab/vgae_anomaly_proto.py",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "protocol": args.protocol,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "victims": args.victims,
            "normal_train_override": args.normal_train,
            "normal_cal_override": args.normal_cal,
            "drop_edge_windows": args.drop_edge_windows,
            "campaigns_override": args.campaigns,
            "cicids_pretrain": bool(args.cicids_pretrain),
            "pretrain_config": pretrain_cfg,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "git_commit": git_commit(),
            "primary_score": PRIMARY_SCORE,
            "primary_disclosure": PRIMARY_DISCLOSURE,
        }
    }
    for name in args.victims:
        out[name] = run_victim(
            name,
            epochs=args.epochs,
            seeds=args.seeds,
            protocol=args.protocol,
            n_train=args.normal_train,
            n_cal=args.normal_cal,
            drop_edge_windows=args.drop_edge_windows,
            campaigns=args.campaigns,
            pretrain_cfg=pretrain_cfg,
            min_normal_flows=args.min_normal_flows,
            verbose=True,
        )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\nsaved", out_path, flush=True)
    print("\n==== SUMMARY ====", flush=True)
    for name in args.victims:
        r = out[name]
        cfg = r["config"]
        print(f"{name} [{cfg['protocol']}]: normal={cfg['split']['n_normal_windows_loaded']} -> train {cfg['split']['n_train']} / cal {cfg['split']['n_cal']}; campaigns={cfg['campaigns']}; missing={cfg['campaigns_expected_missing']}; maxn_train={cfg['max_normal_train_window_flows']}", flush=True)
        print("  primary struct majority counts by campaign:", r["primary"]["majority_counts_by_campaign"], flush=True)
        print("  primary struct per-seed pooled:", {s["seed"]: s["counts_by_campaign"]["struct"]["pooled"] for s in r["per_seed"]}, flush=True)
        print("  primary struct recall by type:", r["primary"]["majority_recall_by_type"], flush=True)
        print("  full(equal) majority counts:", r["ablations"]["majority_counts_by_campaign"]["full"], flush=True)
        print("  n-only counts:", {k: v["pooled"] for k, v in r["n_only_baseline"]["counts_by_campaign"].items()}, "recall:", {k: {t: vv["recall"] for t, vv in v.items()} for k, v in r["n_only_baseline"]["recall_by_type"].items()}, flush=True)
        print("  host-count baselines:", {k: v["pooled"] for k, v in r["host_count_baselines"]["counts_by_campaign"].items()}, "max_train:", r["host_count_baselines"]["max_train"], flush=True)
        print("  host-count recall:", {k: {t: vv["recall"] for t, vv in v.items()} for k, v in r["host_count_baselines"]["recall_by_type"].items()}, flush=True)
        print("  calibrated count baselines (max-cal thresholds, same as graph score):", {k: v["pooled"] for k, v in r["calibrated_count_baselines"]["counts_by_campaign"].items()}, "cal_max:", r["calibrated_count_baselines"]["cal_max"], flush=True)
        print("  calibrated count recall:", {k: {t: vv["recall"] for t, vv in v.items()} for k, v in r["calibrated_count_baselines"]["recall_by_type"].items()}, flush=True)
        print("  pretrain enabled:", r["pretrain_enabled"], "history tail:", [h.get("history", [])[-1] for h in r["pretrain_meta"] if h.get("enabled")], flush=True)
        print("  warmup struct:", [(w["campaign"], w["time"], w["struct_votes"], w["alert_struct_majority"]) for w in r["warmup_by_campaign"]], flush=True)
        print("  AUC (3-seed mean struct):", r["primary"]["majority_auc"], flush=True)


if __name__ == "__main__":
    main()
