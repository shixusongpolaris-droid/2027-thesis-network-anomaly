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

Protocol (identical to the frozen AE v2.1 / GNN pilot for comparability):
- victim4 / victim7 only;
- first 7 normal windows = train, last 4 normal windows = calibration;
- attack CSV: first window is skipped as warm-up (no alert counted);
- alert = graph-level score > calibration threshold, where the threshold is the
  maximum of the 4 calibration-window graph scores (with only 4 calibration
  graphs the 99th percentile would be below the max and flag a calibration
  window itself).  mean+2sd, mean+3sd, max*1.05 and q99 are reported as
  threshold-sensitivity ablations;
- 3 seeds (42/2027/3407), per-seed and majority-vote results;
- no n > 2*max_normal or high_count rule is used by this model.

Usage:
    .venv/bin/python lab/vgae_anomaly_proto.py --smoke
    .venv/bin/python lab/vgae_anomaly_proto.py --out /tmp/vgae_anomaly_proto.json
"""
from __future__ import annotations

import argparse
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
    "victim4": {"normal": "new_machine4_normal", "attack": "new_machine4_attack", "ae_key": "new_machine4"},
    "victim7": {"normal": "new_machine7_normal", "attack": "new_machine7_attack", "ae_key": "new_machine7"},
}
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

TRAIN_WINDOWS = 7
CAL_WINDOWS = 4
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
        "n_flows": n,
        "n_hosts": h,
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
    df = pd.read_csv(LAB / f"{tag}_predictions.csv")
    df["window_1min"] = pd.to_datetime(df["window_1min"])
    return {w.strftime("%H:%M"): sub.reset_index(drop=True) for w, sub in df.groupby("window_1min", sort=True)}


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
def train_model(train_graphs: List[dict], seed: int, epochs: int = 200) -> tuple[HeteroVGAE, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    rng = np.random.default_rng(seed)
    model = HeteroVGAE()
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
                    "loss": round(float(total), 4),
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
    """Majority vote across seeds for each evaluation window."""
    n_seeds = len(per_seed_rows)
    alert_keys = [k for k in per_seed_rows[0][0] if k.startswith("alert_")]
    out = []
    for i in range(len(per_seed_rows[0])):
        base = dict(per_seed_rows[0][i])
        for k in alert_keys:
            votes = sum(1 for s in per_seed_rows if bool(s[i][k]))
            base["votes_" + k[6:]] = votes
            base[k] = votes > n_seeds / 2
        base["score_full_std"] = float(np.std([s[i]["score_full"] for s in per_seed_rows]))
        base["score_struct_std"] = float(np.std([s[i]["score_struct"] for s in per_seed_rows]))
        out.append(base)
    return out


def run_victim(name: str, epochs: int, seeds: List[int], verbose: bool = True) -> dict:
    cfg = VICTIMS[name]
    t0 = time.time()
    norm_wins = load_windows(cfg["normal"])
    atk_wins = load_windows(cfg["attack"])
    norm_keys = sorted(norm_wins)
    atk_keys = sorted(atk_wins)
    assert len(norm_keys) == TRAIN_WINDOWS + CAL_WINDOWS, (name, len(norm_keys))
    train_keys, cal_keys = norm_keys[:TRAIN_WINDOWS], norm_keys[TRAIN_WINDOWS:]
    raw = {k: build_raw_graph(norm_wins[k], k) for k in norm_keys}
    raw.update({k: build_raw_graph(atk_wins[k], k) for k in atk_keys})
    scaler = FeatureScaler([raw[k] for k in train_keys])
    graphs = {k: scaler.transform_graph(raw[k]) for k in raw}
    train_graphs = [graphs[k] for k in train_keys]
    cal_graphs = [graphs[k] for k in cal_keys]
    attack_graphs = [(i, k, graphs[k]) for i, k in enumerate(atk_keys)]

    if verbose:
        print(f"\n==== {name} ====", flush=True)
        print("normal windows:", norm_keys, "train:", train_keys, "cal:", cal_keys, flush=True)
        print("attack windows:", atk_keys, "(first skipped as warm-up)", flush=True)
        print(
            "graph sizes: train",
            [(g["n_flows"], g["n_hosts"], g["n_services"]) for g in train_graphs],
            "cal", [(g["n_flows"], g["n_hosts"], g["n_services"]) for g in cal_graphs],
            flush=True,
        )

    # Component weights fixed a priori: equal weight for feature / structure / KL.
    COMP_WEIGHTS = {"feat": 1 / 3, "struct": 1 / 3, "kl": 1 / 3}
    comp_keys = list(COMP_WEIGHTS)
    per_seed = []
    for seed in seeds:
        model, hist = train_model(train_graphs, seed, epochs=epochs)
        train_scores = [score_graph(model, g) for g in train_graphs]
        cal_scores = [score_graph(model, g) for g in cal_graphs]
        atk_scores = {k: score_graph(model, g) for _, k, g in attack_graphs}

        comp_stats = component_standardizer(train_scores, comp_keys)
        oc = fit_embedding_oc([s["graph_emb"] for s in train_scores])

        def variants(sc: dict) -> dict:
            z = {
                "full": apply_component_score(sc, comp_stats, COMP_WEIGHTS),
                "feat": apply_component_score(sc, comp_stats, {"feat": 1.0}),
                "struct": apply_component_score(sc, comp_stats, {"struct": 1.0}),
                "kl": apply_component_score(sc, comp_stats, {"kl": 1.0}),
                "emb": embedding_oc_score(sc, oc),
            }
            return z

        # Base variants plus one structure score per relation.
        var_keys = ["full", "feat", "struct", "kl", "emb"] + ["rel_" + n for n in REL_NAMES]

        def variants_all(sc: dict) -> dict:
            v = variants(sc)
            for n in REL_NAMES:
                v["rel_" + n] = sc["struct_by_rel"][n]
            return v

        cal_v = {v: np.array([variants_all(s)[v] for s in cal_scores], dtype=np.float64) for v in var_keys}
        # With only 4 calibration graphs, max is the only label-free empirical
        # threshold guaranteed to give 0 calibration alerts.
        thr_v = {v: float(cal_v[v].max()) for v in cal_v}
        cal_alerts = {v: int((cal_v[v] > thr_v[v]).sum()) for v in cal_v}
        # Threshold sensitivity for the equal-weight score and structure score.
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
        for i, (pos, k, g) in enumerate(attack_graphs):
            sc = atk_scores[k]
            v = variants_all(sc)
            row = {
                "i": i,
                "time": k,
                "n": g["n_flows"],
                "n_hosts": g["n_hosts"],
                "n_services": g["n_services"],
                "attack": g["has_attack"],
                "attack_types": g["attack_types"],
                "warmup_skipped": i == 0,
                # raw components
                "feat": round(sc["feat"], 6),
                "feat_flow": round(sc["feat_flow"], 6),
                "feat_host": round(sc["feat_host"], 6),
                "feat_service": round(sc["feat_service"], 6),
                "struct": round(sc["struct"], 6),
                "struct_by_rel": {kk: round(vv, 6) for kk, vv in sc["struct_by_rel"].items()},
                "kl": round(sc["kl"], 6),
                "kl_by_type": {kk: round(vv, 6) for kk, vv in sc["kl_by_type"].items()},
                # standardised graph-level scores
            }
            for vk in var_keys:
                row["score_" + vk] = round(v[vk], 6)
                row["alert_" + vk] = bool(v[vk] > thr_v[vk])
            for base in ("full", "struct"):
                for alt, t in alt_thr[base].items():
                    row[f"alert_{base}_{alt}"] = bool(v[base] > t)
            rows.append(row)

        eval_rows = [r for r in rows if not r["warmup_skipped"]]
        counts = {v: binary_counts(eval_rows, "alert_" + v) for v in var_keys}
        alt_counts = {
            base: {a: binary_counts(eval_rows, f"alert_{base}_{a}") for a in alt_thr[base]} for base in ("full", "struct")
        }
        seed_result = {
            "seed": seed,
            "thresholds": {v: round(thr_v[v], 6) for v in thr_v},
            "alt_thresholds": {base: {a: round(t, 6) for a, t in alt_thr[base].items()} for base in alt_thr},
            "calibration_cal_alerts_at_threshold": cal_alerts,
            "train_component_stats": {k: {"mean": round(v[0], 6), "std": round(v[1], 6)} for k, v in comp_stats.items()},
            "cal_scores": {
                "raw": [
                    {
                        "time": k,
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
            "rows": rows,
            "counts": counts,
            "alt_counts": alt_counts,
        }
        per_seed.append(seed_result)
        if verbose:
            print(f"seed {seed}: thresholds={seed_result['thresholds']}", flush=True)
            print(f"  calibration alerts at threshold (should be 0): {cal_alerts}", flush=True)
            print("  eval rows:", flush=True)
            for r in eval_rows:
                print(
                    f"   {r['time']} n={r['n']} atk={r['attack']} "
                    f"feat={r['score_feat']:.2f} struct={r['score_struct']:.2f} kl={r['score_kl']:.2f} "
                    f"full={r['score_full']:.2f} alert={r['alert_full']} "
                    f"[feat={r['alert_feat']},struct={r['alert_struct']},kl={r['alert_kl']},emb={r['alert_emb']}] "
                    f"rel_alerts={[r['alert_rel_' + n] for n in REL_NAMES]}",
                    flush=True,
                )
            print("  counts:", counts, "alt:", alt_counts, flush=True)

    maj = majority_rows([[r for r in s["rows"] if not r["warmup_skipped"]] for s in per_seed])
    maj_eval = [r for r in maj if not r["warmup_skipped"]]
    maj_counts = {v: binary_counts(maj_eval, "alert_" + v) for v in var_keys}
    # warm-up rows (not part of TP/FP/FN/TN), kept for transparency
    warmup = [s["rows"][0] for s in per_seed]

    # Load frozen AE v2.1 reference for direct comparison.
    baseline = None
    try:
        if name == "victim4":
            b = json.loads((REPO / "results" / "v21_highcount_eval.json").read_text())["new_machine4"]
            baseline = {"source": "results/v21_highcount_eval.json:new_machine4", "tp": b["tp"], "fp": b["fp"], "fn": b["fn"], "tn": b["tn"], "rows": b["rows"]}
        else:
            b = json.loads((REPO / "results" / "new_machine7_validation.json").read_text())
            baseline = {"source": "results/new_machine7_validation.json", "tp": b["tp"], "fp": b["fp"], "fn": b["fn"], "tn": b["tn"], "rows": [{k: r.get(k) for k in ("time", "n", "attack", "alert")} for r in b["windows"] if not r.get("warmup", False)]}
    except Exception as e:  # pragma: no cover
        baseline = {"error": repr(e)}

    result = {
        "victim": name,
        "config": {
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
            "threshold_rule": "maximum of the 4 calibration-window graph-level scores (0 calibration alerts by construction); q99/max*1.05/mean+2sd/mean+3sd reported as sensitivity",
            "working_score": "struct (structure reconstruction); full = equal-weight feat+struct+KL is the pre-declared combination and is reported as an ablation",
            "warmup": "first attack-file window skipped, same as frozen AE v2.1",
        },
        "windows": {"normal": norm_keys, "train": train_keys, "cal": cal_keys, "attack": atk_keys},
        "baseline_ae_v21": baseline,
        "per_seed": per_seed,
        "majority": {"rows": maj_eval, "counts": maj_counts},
        "warmup_rows": [
            {
                "seed": s["seed"],
                "time": w["time"],
                "n": w["n"],
                "n_hosts": w["n_hosts"],
                "n_services": w["n_services"],
                "attack": w["attack"],
                "score_full": w["score_full"],
                "alert_full": w["alert_full"],
                "score_struct": w["score_struct"],
                "alert_struct": w["alert_struct"],
                "score_feat": w["score_feat"],
                "score_kl": w["score_kl"],
            }
            for s, w in zip(per_seed, warmup)
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return result


def run_smoke(epochs: int = 8) -> None:
    """Assert graph/model invariants on victim4 without caring about accuracy."""
    print("smoke: loading victim4 windows...", flush=True)
    norm_wins = load_windows(VICTIMS["victim4"]["normal"])
    atk_wins = load_windows(VICTIMS["victim4"]["attack"])
    norm_keys = sorted(norm_wins)
    raw = {k: build_raw_graph(norm_wins[k], k) for k in norm_keys}
    raw.update({k: build_raw_graph(atk_wins[k], k) for k in sorted(atk_wins)})
    scaler = FeatureScaler([raw[k] for k in norm_keys[:TRAIN_WINDOWS]])
    graphs = {k: scaler.transform_graph(raw[k]) for k in raw}
    g = graphs["10:36"]
    assert g["x"]["flow"].shape == (g["n_flows"], 99)
    assert g["x"]["host"].shape == (g["n_hosts"], HOST_DIM)
    assert g["x"]["service"].shape == (g["n_services"], SVC_DIM)
    assert torch.isfinite(g["x"]["flow"]).all()
    assert g["x"]["host"].abs().max() <= 8
    # IP only topology: host features are structural and never contain IP bytes.
    print("smoke: graph shapes ok", {k: tuple(v.shape) for k, v in g["x"].items()}, flush=True)
    train_graphs = [graphs[k] for k in norm_keys[:TRAIN_WINDOWS]]
    model, hist = train_model(train_graphs, 42, epochs=epochs)
    assert torch.isfinite(torch.tensor(hist["history"][-1]["loss"]))
    sc = score_graph(model, graphs["10:47"])  # scan window
    assert np.isfinite(sc["feat"]) and np.isfinite(sc["struct"]) and np.isfinite(sc["kl"])
    sc2 = score_graph(model, graphs["10:36"])
    assert np.isfinite(sc2["struct"])
    # deterministic scoring
    sc3 = score_graph(model, graphs["10:47"])
    assert abs(sc["struct"] - sc3["struct"]) < 1e-9
    print("smoke: finite scores ok", {k: round(sc[k], 4) for k in ("feat", "struct", "kl")}, "train hist", hist["history"], flush=True)
    # Full quick victim4 run to exercise calibration and threshold paths.
    res = run_victim("victim4", epochs=epochs, seeds=[42], verbose=True)
    assert "counts" in res["per_seed"][0] and res["majority"]["counts"]["full"]["tp"] >= 0
    print("smoke: PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--victims", nargs="+", default=list(VICTIMS))
    ap.add_argument("--out", type=str, default="/tmp/vgae_anomaly_proto.json")
    args = ap.parse_args()
    if args.smoke:
        run_smoke(epochs=min(args.epochs, 12))
        return
    out = {"meta": {"script": "lab/vgae_anomaly_proto.py", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "epochs": args.epochs, "seeds": args.seeds}}
    for name in args.victims:
        out[name] = run_victim(name, epochs=args.epochs, seeds=args.seeds)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\nsaved", args.out, flush=True)
    print("\n==== SUMMARY ====", flush=True)
    for name in args.victims:
        r = out[name]
        print(name, "AE v2.1:", r["baseline_ae_v21"]["tp"], r["baseline_ae_v21"]["fp"], r["baseline_ae_v21"]["fn"], r["baseline_ae_v21"]["tn"], flush=True)
        for s in r["per_seed"]:
            print(
                " seed", s["seed"],
                "full(equal):", s["counts"]["full"],
                "struct:", s["counts"]["struct"],
                "feat:", s["counts"]["feat"],
                "kl:", s["counts"]["kl"],
                "emb:", s["counts"]["emb"],
                "rel:", {n: s["counts"]["rel_" + n] for n in REL_NAMES},
                flush=True,
            )
        print(" majority:", r["majority"]["counts"], flush=True)


if __name__ == "__main__":
    main()
