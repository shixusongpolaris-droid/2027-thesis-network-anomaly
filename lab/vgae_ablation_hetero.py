#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Heterogeneity ablation for the normal-only VGAE prototype (30-min ext data).

Variants (same protocol as docs/68 §8: 20 train / 10 cal chronological; first window
of EACH campaign skipped; threshold = max(cal graph scores); no n-rule; 3 seeds):
  - homogeneous : collapse flow/host/service into ONE node type (host/service feature
                  vectors zero-padded to 99 dims) and all canonical relations into ONE
                  edge type ``edge``; one structure decoder over all edges.
  - no_service  : remove service nodes and flow->service edges; keep flow+host edges
                  (service-count host feature columns zeroed to avoid service leakage).
  - no_host     : remove host nodes and flow->host/host->host edges; keep flow->service.
  - full hetero : reference from results/vgae_anomaly_ext.json (not re-run).
  - simple count baselines: reference from results/vgae_anomaly_ext.json.

No attack labels are used in training/scaler/threshold, and victim8 is never used for
tuning.  Node features: flow=99, host=8 structural-only (no raw IP), service=2; for
homogeneous, host/service are zero-padded to 99.  Flow's 99 dims include 23 causal
temporal features, so no_service/no_host remove graph nodes/edges only, not the
temporal host/service history already inside flow features.

Usage:
  .venv/bin/python lab/vgae_ablation_hetero.py --victims victim4 --out /tmp/abl_v4.json
  .venv/bin/python lab/vgae_ablation_hetero.py --victims victim4 victim7 victim8 \
      --out results/vgae_ablation_hetero.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
import vgae_anomaly_proto as vp  # noqa: E402

torch.set_num_threads(4)
SEEDS = [42, 2027, 3407]
EPOCHS = 200
SCORE_NEG_K = 2

# Mode definitions. For no_service, original structure weights 0.15/0.15/0.20 are
# renormalised by their sum 0.5 -> 0.30/0.30/0.40. For no_host only flow_uses -> 1.0.
MODES = {
    "homogeneous": {
        "node_types": ["node"],
        "in_dims": {"node": 99},
        "relations": [("edge", "node", "node", 1.0)],
        "feature_weights": {"node": 1.0},
        "description": "flow+host+service collapsed into one node type; host/service zero-padded to 99; all canonical relations collapsed into one edge type.",
    },
    "no_service": {
        "node_types": ["flow", "host"],
        "in_dims": {"flow": 99, "host": 8},
        "relations": [
            ("flow_from_host", "flow", "host", 0.30),
            ("flow_to_host", "flow", "host", 0.30),
            ("host_talks_to", "host", "host", 0.40),
        ],
        "feature_weights": {"flow": 1.0, "host": 0.25},
        "description": "service nodes and flow->service edges removed; host n_out_services/n_in_services feature columns zeroed; flow+host edges kept with renormalised weights.",
    },
    "no_host": {
        "node_types": ["flow", "service"],
        "in_dims": {"flow": 99, "service": 2},
        "relations": [("flow_uses", "flow", "service", 1.0)],
        "feature_weights": {"flow": 1.0, "service": 0.25},
        "description": "host nodes and flow->host/host->host edges removed; flow->service edges kept.",
    },
    # AutoGraphAD-style IP+connection graph, adapted to our VM graph schema.
    # Connection (flow) nodes carry the 99-dim flow features; IP (host) nodes
    # carry structural role features and are not reconstructed (feature weight
    # 0). Only con<->IP incidence edges are used; service nodes and host->host
    # edges are removed. Structure-only scoring follows this script's common
    # evaluation protocol; AutoGraphAD's equal-weight feat+struct+KL score is
    # not reproduced here (documented as a method-level proxy).
    "ip_connection": {
        "node_types": ["con", "ip"],
        "in_dims": {"con": 99, "ip": 8},
        "relations": [
            ("con_src_ip", "con", "ip", 0.5),
            ("con_dst_ip", "con", "ip", 0.5),
        ],
        "feature_weights": {"con": 1.0, "ip": 0.0},
        "description": "AutoGraphAD-style IP+connection proxy: flow=connection node, host=IP node; con->src/dst IP edges only; no service nodes, no host->host edges.",
    },
}


# ---------------------------------------------------------------------------
# Data loading (reuse prototype graph construction; ext protocol only)
# ---------------------------------------------------------------------------
def load_ext_victim(name: str) -> dict:
    num = vp.VICTIMS[name]["num"]
    normal_tag = f"new_machine{num}_normal_ext"
    norm_wins = vp.load_windows(normal_tag)
    norm_keys_all = sorted(norm_wins)
    min_flows = 20
    dropped = [k for k in norm_keys_all if len(norm_wins[k]) < min_flows]
    norm_keys = [k for k in norm_keys_all if k not in set(dropped)]
    train_keys, cal_keys, split_meta = vp.split_normal_windows(norm_keys, 20, 10)
    split_meta.update({"n_normal_windows_raw": len(norm_keys_all), "min_normal_flows_filter": min_flows, "dropped_low_flow_windows": [(k, int(len(norm_wins[k]))) for k in dropped]})
    camp_tags, missing = vp.discover_campaigns(name)
    if not camp_tags:
        raise FileNotFoundError(f"no campaigns for {name}")
    raw_norm = {k: vp.build_raw_graph(norm_wins[k], k) for k in norm_keys}
    scaler = vp.FeatureScaler([raw_norm[k] for k in train_keys])
    norm_graphs = {k: scaler.transform_graph(raw_norm[k]) for k in norm_keys}
    camp_windows, camp_graphs = {}, {}
    for camp in camp_tags:
        wins = vp.load_windows(camp)
        ks = sorted(wins)
        raw_c = {k: vp.build_raw_graph(wins[k], k) for k in ks}
        camp_windows[camp] = ks
        camp_graphs[camp] = {k: scaler.transform_graph(raw_c[k]) for k in ks}
    return {
        "victim": name,
        "normal_tag": normal_tag,
        "train_keys": train_keys,
        "cal_keys": cal_keys,
        "norm_graphs": norm_graphs,
        "campaigns": camp_tags,
        "campaigns_missing": missing,
        "camp_windows": camp_windows,
        "camp_graphs": camp_graphs,
        "split_meta": split_meta,
    }


# ---------------------------------------------------------------------------
# Graph conversion for each mode
# ---------------------------------------------------------------------------
def _pad(x: torch.Tensor, dim: int = 99) -> torch.Tensor:
    if x.shape[1] == dim:
        return x
    return torch.cat([x, torch.zeros(x.shape[0], dim - x.shape[1], dtype=x.dtype)], dim=1)


def convert_graph(g: dict, mode: str) -> dict:
    """Convert one prototype graph dict to a mode-specific graph dict."""
    if mode == "homogeneous":
        n, h, s = g["n_flows"], g["n_hosts"], g["n_services"]
        x = torch.cat([_pad(g["x"]["flow"]), _pad(g["x"]["host"]), _pad(g["x"]["service"])], dim=0)
        efh = g["edges"]["flow_from_host"]
        efh_dst = g["edges"]["flow_to_host"]
        euse = g["edges"]["flow_uses"]
        ehh = g["edges"]["host_talks_to"]
        edges = torch.cat(
            [
                torch.stack([efh[0], efh[1] + n]),
                torch.stack([efh_dst[0], efh_dst[1] + n]),
                torch.stack([euse[0], euse[1] + n + h]),
                torch.stack([ehh[0] + n, ehh[1] + n]) if ehh.numel() > 0 else torch.zeros((2, 0), dtype=torch.long),
            ],
            dim=1,
        )
        out = dict(g)
        out["x"] = {"node": x}
        out["edges"] = {"edge": edges}
        out["mode_nodes"] = n + h + s
        out["mode_edges"] = int(edges.shape[1])
        return out
    if mode == "no_service":
        host_x = g["x"]["host"].clone()
        host_x[:, 4:6] = 0.0  # n_out_services, n_in_services: avoid service leakage via host features
        out = dict(g)
        out["x"] = {"flow": g["x"]["flow"], "host": host_x}
        out["edges"] = {k: g["edges"][k] for k in ["flow_from_host", "flow_to_host", "host_talks_to"]}
        out["mode_nodes"] = g["n_flows"] + g["n_hosts"]
        out["mode_edges"] = int(sum(v.shape[1] for v in out["edges"].values()))
        return out
    if mode == "no_host":
        out = dict(g)
        out["x"] = {"flow": g["x"]["flow"], "service": g["x"]["service"]}
        out["edges"] = {"flow_uses": g["edges"]["flow_uses"]}
        out["mode_nodes"] = g["n_flows"] + g["n_services"]
        out["mode_edges"] = int(g["edges"]["flow_uses"].shape[1])
        return out
    if mode == "ip_connection":
        out = dict(g)
        out["x"] = {"con": g["x"]["flow"], "ip": g["x"]["host"]}
        out["edges"] = {"con_src_ip": g["edges"]["flow_from_host"], "con_dst_ip": g["edges"]["flow_to_host"]}
        out["mode_nodes"] = g["n_flows"] + g["n_hosts"]
        out["mode_edges"] = int(g["edges"]["flow_from_host"].shape[1] + g["edges"]["flow_to_host"].shape[1])
        return out
    raise ValueError(mode)


def all_edge_index(g: dict, relations: List[Tuple[str, str, str, float]], keep_masks=None) -> Dict[str, torch.Tensor]:
    ei = {}
    for name, src, dst, _ in relations:
        e = g["edges"][name]
        if keep_masks is not None:
            e = e[:, keep_masks[name]]
        ei[name] = e
        ei["rev_" + name] = torch.stack([e[1], e[0]], dim=0)
    return ei


def sample_negatives(g: dict, relation, rng: np.random.Generator, k: int) -> torch.Tensor:
    name, src, dst, _ = relation
    e = g["edges"][name]
    if e.numel() == 0:
        return torch.zeros((2, 0), dtype=torch.long)
    src_ids, dst_ids = e[0].numpy(), e[1].numpy()
    n_dst = g["x"][dst].shape[0]
    pos = set(int(u) * n_dst + int(v) for u, v in zip(src_ids, dst_ids))
    neg_u, neg_v = [], []
    for u, v in zip(src_ids, dst_ids):
        for _ in range(k):
            cand = int(rng.integers(0, n_dst))
            if n_dst > 1:
                for _try in range(20):
                    if int(u) * n_dst + cand not in pos:
                        break
                    cand = int(rng.integers(0, n_dst))
            neg_u.append(int(u))
            neg_v.append(cand)
    return torch.tensor(np.stack([neg_u, neg_v]), dtype=torch.long)


# ---------------------------------------------------------------------------
# Generic VGAE (same hidden/latent/layers as prototype)
# ---------------------------------------------------------------------------
class GLayer(nn.Module):
    def __init__(self, hidden: int, node_types: List[str], edge_types: List[Tuple[str, str, str]]):
        super().__init__()
        self.node_types = node_types
        self.edge_types = edge_types
        self.self_lins = nn.ModuleDict({nt: nn.Linear(hidden, hidden) for nt in node_types})
        self.rel_lins = nn.ModuleDict({name: nn.Linear(hidden, hidden, bias=False) for name, _, _ in edge_types})
        self.norms = nn.ModuleDict({nt: nn.LayerNorm(hidden) for nt in node_types})

    def forward(self, x, ei):
        out = {nt: self.self_lins[nt](x[nt]) for nt in self.node_types}
        for name, src, dst in self.edge_types:
            e = ei.get(name)
            if e is None or e.numel() == 0:
                continue
            msg = self.rel_lins[name](x[src][e[0]])
            n_dst = x[dst].shape[0]
            agg = torch.zeros(n_dst, msg.shape[1], dtype=msg.dtype)
            agg.index_add_(0, e[1], msg)
            deg = torch.bincount(e[1], minlength=n_dst).clamp(min=1).to(msg.dtype).unsqueeze(1)
            out[dst] = out[dst] + agg / deg
        return {nt: F.elu(self.norms[nt](out[nt])) for nt in self.node_types}


class GenericVGAE(nn.Module):
    def __init__(self, mode_cfg: dict, hidden: int = 64, latent: int = 24, n_layers: int = 2):
        super().__init__()
        self.node_types = mode_cfg["node_types"]
        self.in_dims = mode_cfg["in_dims"]
        self.relations = mode_cfg["relations"]
        self.feature_weights = mode_cfg["feature_weights"]
        self.hidden = hidden
        self.latent = latent
        self.edge_types = []
        for name, src, dst, _ in self.relations:
            self.edge_types.append((name, src, dst))
            self.edge_types.append(("rev_" + name, dst, src))
        self.in_proj = nn.ModuleDict({nt: nn.Linear(self.in_dims[nt], hidden) for nt in self.node_types})
        self.layers = nn.ModuleList([GLayer(hidden, self.node_types, self.edge_types) for _ in range(n_layers)])
        self.mu_heads = nn.ModuleDict({nt: nn.Linear(hidden, latent) for nt in self.node_types})
        self.logstd_heads = nn.ModuleDict({nt: nn.Linear(hidden, latent) for nt in self.node_types})
        self.feat_dec = nn.ModuleDict(
            {nt: nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, self.in_dims[nt])) for nt in self.node_types}
        )
        self.struct_proj = nn.ModuleDict({name: nn.Linear(latent, latent, bias=False) for name, _, _, _ in self.relations})
        self.struct_bias = nn.ParameterDict({name: nn.Parameter(torch.zeros(1)) for name, _, _, _ in self.relations})

    def encode(self, x, ei):
        h = {nt: F.elu(self.in_proj[nt](x[nt])) for nt in self.node_types}
        for layer in self.layers:
            h = {nt: h[nt] + layer(h, ei)[nt] for nt in self.node_types}
        mu = {nt: self.mu_heads[nt](h[nt]) for nt in self.node_types}
        logstd = {nt: self.logstd_heads[nt](h[nt]).clamp(-6.0, 4.0) for nt in self.node_types}
        return mu, logstd

    def edge_logits(self, z, name, src, dst, edges):
        u, v = edges[0], edges[1]
        proj = self.struct_proj[name](z[src][u])
        return (proj * z[dst][v]).sum(dim=-1) / (self.latent ** 0.5) + self.struct_bias[name]

    def kl_per_type(self, mu, logstd):
        return {nt: (-0.5 * (1 + 2 * logstd[nt] - mu[nt] ** 2 - torch.exp(2 * logstd[nt]))).sum(dim=-1) for nt in self.node_types}

    def forward_loss(self, x_in, ei_in, target, rng):
        mu, logstd = self.encode(x_in, ei_in)
        z = {nt: mu[nt] + torch.randn_like(mu[nt]) * torch.exp(logstd[nt]) for nt in self.node_types}
        x_hat = {nt: self.feat_dec[nt](z[nt]) for nt in self.node_types}
        feat = {nt: F.mse_loss(x_hat[nt], target["x"][nt]) for nt in self.node_types}
        feat_loss = sum(self.feature_weights[nt] * feat[nt] for nt in self.node_types)
        struct = {}
        for name, src, dst, w in self.relations:
            pos = target["edges"][name]
            if pos.numel() == 0:
                struct[name] = torch.zeros((), dtype=torch.float32)
                continue
            neg = sample_negatives(target, (name, src, dst, w), rng, k=1)
            lp = self.edge_logits(z, name, src, dst, pos)
            ln = self.edge_logits(z, name, src, dst, neg)
            struct[name] = 0.5 * (
                F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp))
                + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
            )
        struct_loss = sum(w * struct[name] for name, _, _, w in self.relations)
        kl = self.kl_per_type(mu, logstd)
        kl_mean = {nt: kl[nt].mean() for nt in self.node_types}
        kl_loss = sum(kl_mean.values()) / len(self.node_types)
        return {"loss": feat_loss + struct_loss + 0.10 * kl_loss, "feat_loss": feat_loss, "struct_loss": struct_loss, "kl_loss": kl_loss}


# ---------------------------------------------------------------------------
# Corruption / training / scoring
# ---------------------------------------------------------------------------
def corrupt(g: dict, rng: np.random.Generator, mode_cfg: dict, node_mask: float = 0.20, feat_mask: float = 0.15, edge_drop: float = 0.20):
    x_in = {}
    for nt in mode_cfg["node_types"]:
        x = g["x"][nt].clone()
        p_node = node_mask if nt in ("flow", "node", "con") else node_mask * 0.5
        if x.shape[0] > 0:
            nm = torch.from_numpy(rng.random(x.shape[0]) < p_node)
            x[nm] = 0.0
            fm = torch.from_numpy(rng.random(tuple(x.shape)) < feat_mask)
            x[fm] = 0.0
        x_in[nt] = x
    keep = {}
    for name, _, _, _ in mode_cfg["relations"]:
        e = g["edges"][name]
        if e.shape[1] == 0:
            keep[name] = torch.zeros(0, dtype=torch.bool)
            continue
        k = torch.from_numpy(rng.random(e.shape[1]) >= edge_drop)
        if not bool(k.any()):
            k[int(rng.integers(0, e.shape[1]))] = True
        keep[name] = k
    return x_in, all_edge_index(g, mode_cfg["relations"], keep)


def train_generic(train_graphs: List[dict], mode_cfg: dict, seed: int, epochs: int = 200):
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    rng = np.random.default_rng(seed)
    model = GenericVGAE(mode_cfg)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    history = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        total = 0.0
        parts = {"feat": 0.0, "struct": 0.0, "kl": 0.0}
        for g in train_graphs:
            x_in, ei_in = corrupt(g, rng, mode_cfg)
            out = model.forward_loss(x_in, ei_in, g, rng)
            total = total + out["loss"]
            parts["feat"] += float(out["feat_loss"].detach())
            parts["struct"] += float(out["struct_loss"].detach())
            parts["kl"] += float(out["kl_loss"].detach())
        total = total / len(train_graphs)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ep in (0, epochs - 1) or (ep + 1) % 50 == 0:
            history.append({"epoch": ep + 1, "loss": round(float(total.detach()), 4), "feat": round(parts["feat"] / len(train_graphs), 4), "struct": round(parts["struct"] / len(train_graphs), 4), "kl": round(parts["kl"] / len(train_graphs), 4)})
    return model, history


def score_graph(model: GenericVGAE, g: dict, mode_cfg: dict, score_seed: int = 12345) -> dict:
    model.eval()
    with torch.no_grad():
        ei = all_edge_index(g, mode_cfg["relations"])
        mu, _ = model.encode(g["x"], ei)
        z = mu
        rng = np.random.default_rng(score_seed)
        struct = {}
        for name, src, dst, w in mode_cfg["relations"]:
            pos = g["edges"][name]
            if pos.numel() == 0:
                struct[name] = 0.0
                continue
            neg = sample_negatives(g, (name, src, dst, w), rng, k=SCORE_NEG_K)
            lp = model.edge_logits(z, name, src, dst, pos)
            ln = model.edge_logits(z, name, src, dst, neg)
            pos_bce = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp))
            neg_bce = F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
            struct[name] = float(0.5 * (pos_bce + neg_bce))
        score = float(sum(w * struct[name] for name, _, _, w in mode_cfg["relations"]))
    return {"struct": score, "struct_by_rel": struct, "mode_nodes": int(g.get("mode_nodes", 0)), "mode_edges": int(g.get("mode_edges", 0))}


def run_mode(data: dict, mode: str, seeds: List[int], epochs: int) -> dict:
    mode_cfg = MODES[mode]
    norm_g = data["norm_graphs"]
    camp_g = data["camp_graphs"]
    train_graphs = [convert_graph(norm_g[k], mode) for k in data["train_keys"]]
    cal_graphs = [convert_graph(norm_g[k], mode) for k in data["cal_keys"]]
    camp_graphs = {camp: {k: convert_graph(g, mode) for k, g in kd.items()} for camp, kd in camp_g.items()}
    t0 = time.time()
    per_seed = []
    for seed in seeds:
        model, hist = train_generic(train_graphs, mode_cfg, seed, epochs=epochs)
        cal_scores = [score_graph(model, g, mode_cfg) for g in cal_graphs]
        threshold = float(max(s["struct"] for s in cal_scores))
        atk_scores = {(camp, k): score_graph(model, g, mode_cfg) for camp, kd in camp_graphs.items() for k, g in kd.items()}
        rows = []
        for camp in data["campaigns"]:
            for ci, k in enumerate(data["camp_windows"][camp]):
                g = camp_graphs[camp][k]
                sc = atk_scores[(camp, k)]
                rows.append(
                    {
                        "campaign": camp,
                        "campaign_window_i": ci,
                        "window": k,
                        "time": g["time"],
                        "n": g["n_flows"],
                        "n_hosts": g["n_hosts"],
                        "n_src_hosts": g["n_src_hosts"],
                        "n_services": g["n_services"],
                        "attack": g["has_attack"],
                        "attack_types": g["attack_types"],
                        "warmup_skipped": ci == 0,
                        "struct": round(sc["struct"], 6),
                        "struct_by_rel": {kk: round(vv, 6) for kk, vv in sc["struct_by_rel"].items()},
                        "threshold": round(threshold, 6),
                        "margin": round(sc["struct"] - threshold, 6),
                        "score_struct": round(sc["struct"], 6),
                        "alert_struct": bool(sc["struct"] > threshold),
                        "mode_nodes": sc["mode_nodes"],
                        "mode_edges": sc["mode_edges"],
                    }
                )
        eval_rows = [r for r in rows if not r["warmup_skipped"]]
        per_seed.append(
            {
                "seed": seed,
                "threshold": round(threshold, 6),
                "cal_scores": [round(s["struct"], 6) for s in cal_scores],
                "cal_alerts": int(sum(1 for s in cal_scores if s["struct"] > threshold)),
                "history": hist,
                "rows": rows,
                "counts_by_campaign": vp.counts_by_campaign(eval_rows, "alert_struct"),
                "recall_by_type": vp.recall_by_attack_type(eval_rows, "alert_struct"),
                "auc": vp.auc_metrics(eval_rows, "score_struct"),
            }
        )
    maj_all = vp.majority_rows([s["rows"] for s in per_seed])
    maj_eval = [r for r in maj_all if not r["warmup_skipped"]]
    warmup = []
    for r in maj_all:
        if not r["warmup_skipped"]:
            continue
        votes = int(r.get("votes_struct", 0))
        warmup.append(
            {
                "campaign": r["campaign"],
                "window": r["window"],
                "time": r["time"],
                "n": r["n"],
                "attack": r["attack"],
                "struct_votes": votes,
                "alert_struct_majority": bool(r["alert_struct"]),
                "per_seed": [{"seed": s["seed"], "struct": next(x["struct"] for x in s["rows"] if x["campaign"] == r["campaign"] and x["window"] == r["window"]), "alert": next(x["alert_struct"] for x in s["rows"] if x["campaign"] == r["campaign"] and x["window"] == r["window"])} for s in per_seed],
            }
        )
    return {
        "mode": mode,
        "description": mode_cfg["description"],
        "config": {
            "node_types": mode_cfg["node_types"],
            "in_dims": mode_cfg["in_dims"],
            "relations": [{"name": n, "src": s, "dst": d, "struct_weight": w} for n, s, d, w in mode_cfg["relations"]],
            "feature_weights": mode_cfg["feature_weights"],
            "hidden": 64,
            "latent": 24,
            "layers": 2,
            "epochs": epochs,
            "seeds": seeds,
            "node_mask": 0.20,
            "feat_mask": 0.15,
            "edge_drop": 0.20,
            "kl_weight": 0.10,
            "neg_k_train": 1,
            "neg_k_score": SCORE_NEG_K,
            "threshold_rule": "max(cal graph structure scores) per seed; raw score, 0 cal alerts by construction",
            "warmup": "first window of each campaign skipped",
            "no_n_rule": True,
            "no_raw_ip_feature": True,
            "homogeneous_padding": "host (8) and service (2) node features zero-padded to 99" if mode == "homogeneous" else None,
            "no_service_host_feature_leak_guard": "host columns n_out_services/n_in_services zeroed" if mode == "no_service" else None,
            "flow_feature_note": "99-dim flow features include 23 temporal ss/ds/sd/sh history features; no_service/no_host remove graph nodes/edges only, not these flow features",
        },
        "per_seed": per_seed,
        "majority": {
            "rows": maj_all,
            "counts_by_campaign": vp.counts_by_campaign(maj_eval, "alert_struct"),
            "recall_by_type": vp.recall_by_attack_type(maj_eval, "alert_struct"),
            "auc_3seed_mean": vp.auc_metrics(maj_eval, "score_struct_mean"),
        },
        "warmup": warmup,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def reference(name: str) -> dict:
    path = REPO / "results" / "vgae_anomaly_ext.json"
    ref = {"source": str(path)}
    if not path.exists():
        return ref
    d = json.loads(path.read_text())
    if name not in d:
        return ref
    r = d[name]
    ref["full_hetero"] = {
        "source": "results/vgae_anomaly_ext.json (target-only; same 30-min ext protocol)",
        "primary_counts_by_campaign": r["primary"]["majority_counts_by_campaign"],
        "recall_by_type": r["primary"]["majority_recall_by_type"],
        "auc_3seed_mean": r["primary"]["majority_auc"],
        "per_seed_counts_by_campaign": r["primary"]["per_seed_counts_by_campaign"],
        "warmup": r["primary"]["majority_warmup"],
    }
    ref["simple_baselines"] = {
        "source": "results/vgae_anomaly_ext.json calibrated_count_baselines (max(cal) threshold)",
        "cal_max": r["calibrated_count_baselines"]["cal_max"],
        "counts_by_campaign": r["calibrated_count_baselines"]["counts_by_campaign"],
        "recall_by_type": r["calibrated_count_baselines"]["recall_by_type"],
        "n_only_train_max": r["n_only_baseline"]["counts_by_campaign"],
    }
    ref["hetero_ablation_reference"] = {
        "full": {
            "counts_by_campaign": r["ablations"]["majority_counts_by_campaign"]["full"],
            "recall_by_type": r["ablations"]["majority_recall_by_type"]["full"],
        },
        "per_relation": {
            k: {"counts_by_campaign": r["ablations"]["majority_counts_by_campaign"][k], "recall_by_type": r["ablations"]["majority_recall_by_type"][k]}
            for k in r["ablations"]["majority_counts_by_campaign"]
            if k.startswith("rel_")
        },
    }
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--victims", nargs="+", default=["victim4", "victim7", "victim8"])
    ap.add_argument("--modes", nargs="+", default=["homogeneous", "no_service", "no_host"], choices=list(MODES))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    out = {
        "meta": {
            "script": "lab/vgae_ablation_hetero.py",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "protocol": "ext-30min: 20 train / 10 cal chronological; each campaign first window skipped; threshold=max(cal); no n-rule; 3 seeds; target-only (no CICIDS pretrain)",
            "modes": args.modes,
            "seeds": args.seeds,
            "epochs": args.epochs,
            "vitim8_blind": "victim8 run with frozen graph-mode configs; no victim8 tuning",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "proto_sha256": hashlib.sha256((REPO / "lab" / "vgae_anomaly_proto.py").read_bytes()).hexdigest(),
            "sources": {"full_hetero": "results/vgae_anomaly_ext.json", "simple_baselines": "results/vgae_anomaly_ext.json", "ae_v21_ext": "datasets/experiments/vm_lab/ae_v21_ext_eval.json"},
            "note": "full hetero and simple n/host-count baselines are referenced from results/vgae_anomaly_ext.json; homogeneous/no_service/no_host are newly trained here with same protocol.",
        },
        "victims": {},
    }
    for name in args.victims:
        t0 = time.time()
        print(f"\n==== loading {name} ====", flush=True)
        data = load_ext_victim(name)
        print(f"{name}: train={len(data['train_keys'])} cal={len(data['cal_keys'])} campaigns={data['campaigns']} missing={data['campaigns_missing']}", flush=True)
        vres = {
            "victim": name,
            "split": data["split_meta"],
            "campaigns": data["campaigns"],
            "campaigns_missing": data["campaigns_missing"],
            "campaign_windows": data["camp_windows"],
            "train_windows": data["train_keys"],
            "cal_windows": data["cal_keys"],
            "reference": reference(name),
            "modes": {},
        }
        for mode in args.modes:
            print(f"{name}: running mode {mode} ...", flush=True)
            mres = run_mode(data, mode, args.seeds, args.epochs)
            vres["modes"][mode] = mres
            pooled = mres["majority"]["counts_by_campaign"]["pooled"]
            print(f"  {mode}: pooled={pooled}; per-seed={[s['counts_by_campaign']['pooled'] for s in mres['per_seed']]}; recall={ {k: v['recall'] for k, v in mres['majority']['recall_by_type'].items()} }; warmup={[(w['campaign'], w['time'], w['struct_votes']) for w in mres['warmup']]}", flush=True)
        out["victims"][name] = vres
        print(f"{name}: done in {round(time.time() - t0, 1)}s", flush=True)
    out_path = args.out or "results/vgae_ablation_hetero.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\nsaved", out_path, flush=True)


if __name__ == "__main__":
    main()
