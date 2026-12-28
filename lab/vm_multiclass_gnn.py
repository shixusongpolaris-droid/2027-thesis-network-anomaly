#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VM 4-class attack type recognition with a temporal heterogeneous GAT.

Task (docs/73): separate from the frozen anomaly-detection line and from the
CICIDS six-class line, train a 4-class flow classifier on VM lab campaigns:

    0 Normal / 1 Scan / 2 DoS-DDoS / 3 BruteForce

Training data (all labeled VM campaigns available before victim8):
    c6, c7, c8 + victim2 .. victim7 (normal, attack, and the extended/ab
    captures where they exist).
Test data (blind, labels ONLY for evaluation):
    victim8 normal_ext + victim8 attack.
    Victim8 labels are never used for training, class weights, or scaling.

Model: 2-layer heterogeneous GAT (HeteroConv + GATConv) over a per-minute
flow / host / service graph, in the same spirit as the CICIDS temporal GAT in
``lab/analyze_campaign.py`` and the normal-only VGAE in
``lab/vgae_anomaly_proto.py``:

  flow    -- 99 dims = 76 CICFlowMeter features + 23 causal history features
  host    -- 8 structural dims (degree / distinct services / role; no IP value)
  service -- 2 dims (log1p(dst_port), protocol)
  relations: flow->src_host, flow->dst_host, flow->service, host->host talks_to
             (plus their reverse edges for message passing only)

The 23 temporal columns in the prediction CSVs are already CICIDS-train
standardised by the capture pipeline (see ``analyze_campaign.py``).  They are
treated as given and target-normal standardised together with the raw 76 flow
features (no second log1p); see docs/73 for the rationale and the comparison
with the VGAE prototype's helper.

Standardisation: TARGET-NORMAL ONLY.  Mean/std are fit on training normal flows
(y == 0) of the training captures, host/service stats on all-normal training
windows.  Victim8 is excluded from every fit.  No CICIDS scaler is used for the
primary model.  Standardised features are clipped to +-8.

Class imbalance: sqrt-inverse-frequency class weights, normalised to mean 1,
computed from the *labeled* training flows only.

Label budgets: full; 5% and 1% of attack flows.  Normal flows are always fully
labeled.  Attack flows are sampled uniformly at random per class (labels are a
stratified subset); a floor of 4 flows per attack class is kept, mirroring the
convention in ``lab/cascade_label_budget.py`` (1% of ~187 BruteForce flows is
otherwise only ~2 flows).  Unlabeled attack flows stay in the graph but do not
contribute to the loss (transductive semi-supervised evaluation).

Baselines: MLP on the same 99-dim standardised features (no graph) and MLP on
the 76 flow features only (no temporal, no graph), same budgets / seeds /
weights / label masks.

Seeds: 42 / 2027 / 3407.  Primary metric: flow-level Macro-F1 over the 4
classes on victim8 (normal_ext + attack concatenated).  Also reported:
accuracy, per-class precision/recall/F1, confusion matrix, per-capture slices,
independent attack-flow classification (3 attack classes), and per-window
majority metrics.

Usage:
    .venv/bin/python lab/vm_multiclass_gnn.py --epochs 2 --seeds 42 \
        --budgets full --out /tmp/vm_multiclass_smoke.json
    .venv/bin/python lab/vm_multiclass_gnn.py --epochs 30 \
        --out results/vm_multiclass_gnn.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, HeteroConv
from torch_geometric.transforms import ToUndirected

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from _lab_flow_columns import MODEL_FEATURES  # noqa: E402
from _paths import EXPERIMENTS  # noqa: E402

LAB = Path(EXPERIMENTS) / "vm_lab"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce"]
N_CLASSES = 4
SEEDS_DEFAULT = [42, 2027, 3407]
BUDGETS = {"full": 1.0, "5%": 0.05, "1%": 0.01}
BUDGET_ORDER = ["full", "5%", "1%"]

# Same order as ``TCOLS`` in lab/vgae_anomaly_proto.py and the CSV columns.
TCOLS = [
    "ss_prev15_count", "ss_prev15_windows", "ss_prev60_count", "ss_prev60_windows",
    "ss_last_gap", "ss_streak", "ss_gap_cv",
    "ds_prev15_count", "ds_prev15_windows", "ds_prev60_count", "ds_prev60_windows",
    "ds_last_gap", "ds_streak", "ds_prev15_extra_sum", "ds_gap_cv",
    "sd_prev15_count", "sd_prev15_windows", "sd_prev60_count", "sd_prev60_windows",
    "sd_last_gap", "sd_streak", "sh_prev15_windows", "sh_prev60_windows",
]
assert len(MODEL_FEATURES) == 76 and len(TCOLS) == 23
FEAT_DIM = len(MODEL_FEATURES) + len(TCOLS)  # 99
assert FEAT_DIM == 99

# Training captures: c6-c8 + victim2-victim7, all labeled files that exist.
TRAIN_FILES: List[Tuple[str, str]] = [
    ("c6", "lab_campaign6_predictions.csv"),
    ("c7", "lab_campaign7_predictions.csv"),
    ("c8", "lab_campaign8_predictions.csv"),
    ("victim2_normal", "new_machine_normal_predictions.csv"),
    ("victim2_attack", "new_machine_attack_predictions.csv"),
    ("victim3_normal", "new_machine3_normal_predictions.csv"),
    ("victim3_attack", "new_machine3_attack_predictions.csv"),
    ("victim4_normal", "new_machine4_normal_predictions.csv"),
    ("victim4_normal_ext", "new_machine4_normal_ext_predictions.csv"),
    ("victim4_attack", "new_machine4_attack_predictions.csv"),
    ("victim4_attack_ab", "new_machine4_attack_ab_predictions.csv"),
    ("victim5_normal", "new_machine5_normal_predictions.csv"),
    ("victim5_attack", "new_machine5_attack_predictions.csv"),
    ("victim6_normal", "new_machine6_normal_predictions.csv"),
    ("victim6_attack", "new_machine6_attack_predictions.csv"),
    ("victim6_attack_ext", "new_machine6_attack_ext_predictions.csv"),
    ("victim7_normal", "new_machine7_normal_predictions.csv"),
    ("victim7_normal_ext", "new_machine7_normal_ext_predictions.csv"),
    ("victim7_attack", "new_machine7_attack_predictions.csv"),
    ("victim7_attack_ab", "new_machine7_attack_ab_predictions.csv"),
]
TEST_FILES: List[Tuple[str, str]] = [
    ("victim8_normal_ext", "new_machine8_normal_ext_predictions.csv"),
    ("victim8_attack", "new_machine8_attack_predictions.csv"),
]

LOAD_COLS = ["src_ip", "dst_ip", "dst_port", "protocol", "window_1min", "y"] + MODEL_FEATURES + TCOLS
EDGE_RELATIONS = [
    ("flow", "from_host", "host"),
    ("flow", "to_host", "host"),
    ("flow", "uses", "service"),
    ("host", "talks_to", "host"),
]
NODE_TYPES = ["flow", "host", "service"]


# ---------------------------------------------------------------------------
# Data loading and raw graph construction
# ---------------------------------------------------------------------------
def load_capture(fname: str, capture: str) -> pd.DataFrame:
    path = LAB / fname
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, usecols=LOAD_COLS)
    df["window_1min"] = pd.to_datetime(df["window_1min"])
    if df["window_1min"].isna().any():
        raise ValueError(f"{fname}: NaT in window_1min")
    df["y"] = df["y"].astype(int)
    if not df["y"].isin(range(N_CLASSES)).all():
        raise ValueError(f"{fname}: unexpected labels {sorted(df['y'].unique())}")
    return df


def raw_flow_matrix(sub: pd.DataFrame) -> np.ndarray:
    """99-dim raw flow vector: raw 76 flow features + given 23 temporal cols."""
    x = sub[MODEL_FEATURES].to_numpy(np.float32, copy=True)
    t = sub[TCOLS].to_numpy(np.float32, copy=True)
    x[~np.isfinite(x)] = 0.0
    t[~np.isfinite(t)] = 0.0
    return np.hstack([x, t]).astype(np.float32)


def build_raw_graph(sub: pd.DataFrame, window: str, capture: str) -> dict:
    """One window -> raw hetero graph (no standardisation yet)."""
    sub = sub.reset_index(drop=True)
    n = len(sub)
    flow_x = raw_flow_matrix(sub)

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

    # Structural-only host features (no IP value): normalized degree, log degree,
    # number of distinct services in each role, pure source / sink flags.
    out_cnt = np.bincount(si, minlength=h).astype(np.float32)
    in_cnt = np.bincount(di, minlength=h).astype(np.float32)
    pair_out = np.unique(si * s + svi)
    pair_in = np.unique(di * s + svi)
    n_out_svc = np.bincount(pair_out // s, minlength=h).astype(np.float32)
    n_in_svc = np.bincount(pair_in // s, minlength=h).astype(np.float32)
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

    # Service features: log1p(port), protocol (first flow using the service).
    _, first = np.unique(svi, return_index=True)
    ports = sub["dst_port"].to_numpy(np.float32)[first]
    protos = sub["protocol"].to_numpy(np.float32)[first]
    svc_x = np.stack([np.log1p(np.maximum(ports, 0)), protos], axis=1).astype(np.float32)

    fid = np.arange(n, dtype=np.int64)
    hh = np.unique(si * h + di)
    edges = {
        "flow_from_host": np.stack([fid, si]).astype(np.int64),
        "flow_to_host": np.stack([fid, di]).astype(np.int64),
        "flow_uses": np.stack([fid, svi]).astype(np.int64),
        "host_talks_to": np.stack([hh // h, hh % h]).astype(np.int64),
    }
    return {
        "capture": capture,
        "window": window,
        "n_flows": int(n),
        "n_hosts": int(h),
        "n_services": int(s),
        "x_raw": {"flow": flow_x, "host": host_x, "service": svc_x},
        "edges": edges,
        "y": sub["y"].to_numpy(np.int64),
    }


def build_graphs(df: pd.DataFrame, capture: str) -> List[dict]:
    graphs: List[dict] = []
    for win, sub in df.groupby("window_1min", sort=True):
        graphs.append(build_raw_graph(sub, win.strftime("%Y-%m-%d %H:%M"), capture))
    return graphs


class TargetNormalScaler:
    """Per-dimension z-score fit on training normal flows / normal windows only."""

    def __init__(self, train_graphs: List[dict], clip: float = 8.0):
        normal_flow = np.concatenate(
            [g["x_raw"]["flow"][g["y"] == 0] for g in train_graphs if bool((g["y"] == 0).any())],
            axis=0,
        )
        normal_windows = [g for g in train_graphs if int(g["y"].sum()) == 0]
        if not normal_windows:
            raise ValueError("no all-normal training windows")
        host_arr = np.concatenate([g["x_raw"]["host"] for g in normal_windows], axis=0)
        svc_arr = np.concatenate([g["x_raw"]["service"] for g in normal_windows], axis=0)
        self.clip = float(clip)
        self.stats = {}
        self.n_const = {}
        for nt, arr in (("flow", normal_flow), ("host", host_arr), ("service", svc_arr)):
            mu = arr.mean(axis=0).astype(np.float32)
            sd = arr.std(axis=0).astype(np.float32)
            self.n_const[nt] = int((sd < 1e-8).sum())
            sd = np.where(sd < 1e-8, 1.0, sd).astype(np.float32)
            self.stats[nt] = (mu, sd)
        self.info = {
            "fit_on": "training captures only (c6-c8 + victim2-victim7); victim8 excluded",
            "flow": "mean/std over training normal flows (y==0), all training captures",
            "host_service": "mean/std over all-normal training windows",
            "clip": self.clip,
            "n_const_dims": dict(self.n_const),
            "flow_dim": FEAT_DIM,
            "host_dim": int(host_arr.shape[1]),
            "service_dim": int(svc_arr.shape[1]),
            "flow_mu_min": float(self.stats["flow"][0].min()),
            "flow_mu_max": float(self.stats["flow"][0].max()),
        }

    def flow_matrix(self, g: dict) -> np.ndarray:
        mu, sd = self.stats["flow"]
        return np.clip((g["x_raw"]["flow"] - mu) / sd, -self.clip, self.clip).astype(np.float32)

    def graph(self, g: dict) -> HeteroData:
        d = HeteroData()
        for nt in NODE_TYPES:
            mu, sd = self.stats[nt]
            x = np.clip((g["x_raw"][nt] - mu) / sd, -self.clip, self.clip).astype(np.float32)
            d[nt].x = torch.from_numpy(x)
        d["flow"].y = torch.from_numpy(g["y"].copy())
        d["flow", "from_host", "host"].edge_index = torch.from_numpy(g["edges"]["flow_from_host"])
        d["flow", "to_host", "host"].edge_index = torch.from_numpy(g["edges"]["flow_to_host"])
        d["flow", "uses", "service"].edge_index = torch.from_numpy(g["edges"]["flow_uses"])
        d["host", "talks_to", "host"].edge_index = torch.from_numpy(g["edges"]["host_talks_to"])
        d = ToUndirected()(d)
        d["flow"].y = torch.from_numpy(g["y"].copy())  # ToUndirected keeps it, re-attach for clarity
        d.window = g["window"]
        d.capture = g["capture"]
        return d


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class TemporalHeteroGAT(nn.Module):
    """2-layer HeteroConv/GATConv; temporal info enters via 23 flow features."""

    def __init__(self, edge_types, hidden: int = 32, heads: int = 4, dropout: float = 0.3, out: int = N_CLASSES):
        super().__init__()
        self.conv1 = HeteroConv(
            {et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types},
            aggr="sum",
        )
        self.conv2 = HeteroConv(
            {et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types},
            aggr="sum",
        )
        self.lin = nn.Linear(hidden, out)
        self.dropout = dropout

    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


class FlowMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2, out: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, out),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Label masks, class weights, training
# ---------------------------------------------------------------------------
def make_label_mask(y_all: np.ndarray, frac: float, rng_seed: int = 12345) -> np.ndarray:
    """All normal flows labeled; attack flows sampled per class (floor 4)."""
    if frac >= 1.0:
        return np.ones(len(y_all), dtype=bool)
    rng = np.random.RandomState(rng_seed + int(round(frac * 1000)))
    mask = y_all == 0
    for c in range(1, N_CLASSES):
        idx = np.flatnonzero(y_all == c)
        n = min(len(idx), max(4, int(round(frac * len(idx)))))
        if n > 0:
            mask[rng.choice(idx, size=n, replace=False)] = True
    return mask


def class_weights(y_labeled: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
    cnt = np.bincount(y_labeled, minlength=N_CLASSES).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32), cnt


def masks_per_graph(graphs: List[HeteroData], mask: np.ndarray) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    off = 0
    for g in graphs:
        n = int(g["flow"].num_nodes)
        out.append(torch.from_numpy(mask[off:off + n]))
        off += n
    assert off == len(mask)
    return out


def train_gat(
    graphs: List[HeteroData],
    label_mask: np.ndarray,
    seed: int,
    cfg: dict,
) -> Tuple[TemporalHeteroGAT, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    y_all = np.concatenate([g["flow"].y.numpy() for g in graphs])
    gmasks = masks_per_graph(graphs, label_mask)
    cw, cnt = class_weights(y_all[label_mask])
    criterion = nn.CrossEntropyLoss(weight=cw)
    edge_types = graphs[0].edge_types
    model = TemporalHeteroGAT(
        edge_types, hidden=cfg["hidden"], heads=cfg["heads"], dropout=cfg["dropout"], out=N_CLASSES
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    t0 = time.time()
    n = len(graphs)
    for _epoch in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(n)
        for i in order:
            g = graphs[i]
            m = gmasks[i]
            if not bool(m.any()):
                continue
            opt.zero_grad()
            logits = model(g.x_dict, g.edge_index_dict)
            loss = criterion(logits[m], g["flow"].y[m])
            loss.backward()
            opt.step()
    return model, time.time() - t0


def train_mlp(
    X: np.ndarray,
    y: np.ndarray,
    label_mask: np.ndarray,
    seed: int,
    cfg: dict,
) -> Tuple[FlowMLP, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.from_numpy(X).float()
    yt = torch.from_numpy(y).long()
    mt = torch.from_numpy(label_mask)
    cw, _ = class_weights(y[label_mask])
    criterion = nn.CrossEntropyLoss(weight=cw)
    model = FlowMLP(X.shape[1], hidden=cfg["mlp_hidden"], dropout=cfg["mlp_dropout"], out=N_CLASSES)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["mlp_lr"], weight_decay=cfg["wd"])
    t0 = time.time()
    for _epoch in range(cfg["mlp_epochs"]):
        model.train()
        opt.zero_grad()
        loss = criterion(model(Xt[mt]), yt[mt])
        loss.backward()
        opt.step()
    return model, time.time() - t0


@torch.no_grad()
def predict_gat(model: TemporalHeteroGAT, graphs: List[HeteroData]) -> np.ndarray:
    model.eval()
    probs = []
    for g in graphs:
        logits = model(g.x_dict, g.edge_index_dict)
        probs.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def predict_mlp(model: FlowMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    return F.softmax(model(torch.from_numpy(X).float()), dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[int]) -> dict:
    labels = list(labels)
    pr, rc, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            CLASSES[c]: {
                "precision": float(pr[i]),
                "recall": float(rc[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i, c in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "confusion_matrix_labels": [CLASSES[c] for c in labels],
    }


def _window_type_from_flows(y: np.ndarray) -> int:
    """Window type: majority attack class if any attack flow, else Normal."""
    att = y[y > 0]
    if len(att) == 0:
        return 0
    return int(np.bincount(att, minlength=N_CLASSES).argmax())


def window_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    capture: np.ndarray,
    window: np.ndarray,
) -> dict:
    """Per-window aggregation.

    Two aggregations are reported because naive majority over all flows erases a
    small attack inside a mostly-normal window (victim8's Brute window is
    17 Brute + 54 Normal flows, so its flow majority is Normal):

    - ``majority_all_flows``: window truth = majority true flow class, window
      prediction = majority predicted flow class (the usual per-window vote).
    - ``attack_priority``: window truth = attack class present if any true attack
      flow else Normal; window prediction = majority among predicted attack
      flows if any flow is predicted as an attack, else Normal.  This is the
      "attack type recognition" view for a window that is mostly background.
    """
    df = pd.DataFrame({"y": y_true, "pred": y_pred, "capture": capture, "window": window})
    rows = []
    for (cap, win), sub in df.groupby(["capture", "window"], sort=True):
        yt = sub["y"].to_numpy()
        yp = sub["pred"].to_numpy()
        t_counts = np.bincount(yt, minlength=N_CLASSES)
        p_counts = np.bincount(yp, minlength=N_CLASSES)
        t_maj = int(t_counts.argmax())
        p_maj = int(p_counts.argmax())
        t_type = _window_type_from_flows(yt)
        p_type = _window_type_from_flows(yp)
        rows.append(
            {
                "capture": str(cap),
                "window": str(win),
                "n_flows": int(len(sub)),
                "true_majority": CLASSES[t_maj],
                "true_majority_frac": float(t_counts[t_maj] / len(sub)),
                "pred_majority": CLASSES[p_maj],
                "pred_majority_frac": float(p_counts[p_maj] / len(sub)),
                "true_window_type": CLASSES[t_type],
                "pred_window_type": CLASSES[p_type],
                "flow_accuracy": float((yt == yp).mean()),
                "true_counts": {CLASSES[c]: int(t_counts[c]) for c in range(N_CLASSES)},
                "pred_counts": {CLASSES[c]: int(p_counts[c]) for c in range(N_CLASSES)},
            }
        )

    def aggregate(truth_key: str, pred_key: str) -> dict:
        yt = np.array([CLASSES.index(r[truth_key]) for r in rows])
        yp = np.array([CLASSES.index(r[pred_key]) for r in rows])
        attack_rows = [r for r in rows if r[truth_key] != "Normal"]
        normal_rows = [r for r in rows if r[truth_key] == "Normal"]
        return {
            "overall": classification_metrics(yt, yp, [0, 1, 2, 3]),
            "attack_windows": attack_rows,
            "n_normal_windows": len(normal_rows),
            "n_normal_windows_false_alarm": int(sum(r[pred_key] != "Normal" for r in normal_rows)),
        }

    return {
        "majority_all_flows": aggregate("true_majority", "pred_majority"),
        "attack_priority": aggregate("true_window_type", "pred_window_type"),
        "rows": rows,
        "notes": (
            "majority_all_flows is the naive per-window vote and misses attacks that are a minority of flows "
            "(victim8 Brute window: 17 Brute / 54 Normal -> true majority Normal); attack_priority defines a "
            "window as attack if any true attack flow exists and takes the majority among attack flows."
        ),
    }


def evaluate_all(
    y_true: np.ndarray,
    probs: np.ndarray,
    capture: np.ndarray,
    window: np.ndarray,
) -> dict:
    """Flow-level slices + per-window majority on victim8."""
    y_pred = probs.argmax(axis=1)
    is_normal_cap = capture == "victim8_normal_ext"
    is_attack_cap = capture == "victim8_attack"
    is_normal_flow = y_true == 0
    is_attack_flow = y_true > 0
    attack_flow_in_attack_cap = is_attack_cap & is_attack_flow
    background_normal_in_attack_cap = is_attack_cap & is_normal_flow

    def slice_metrics(mask, labels):
        return classification_metrics(y_true[mask], y_pred[mask], labels)

    return {
        "flow_level": {
            "combined": slice_metrics(np.ones(len(y_true), dtype=bool), [0, 1, 2, 3]),
            "victim8_normal_ext": slice_metrics(is_normal_cap, [0, 1, 2, 3]),
            "victim8_attack": slice_metrics(is_attack_cap, [0, 1, 2, 3]),
            "attack_capture_background_normal": slice_metrics(background_normal_in_attack_cap, [0, 1, 2, 3]),
            "attack_flows_only": slice_metrics(is_attack_flow, [1, 2, 3]),
            "attack_flows_in_attack_capture": slice_metrics(attack_flow_in_attack_cap, [1, 2, 3]),
        },
        "normal_ext_false_alarm": {
            "n_normal_flows": int(is_normal_cap.sum()),
            "n_predicted_attack": int((y_pred[is_normal_cap] != 0).sum()),
            "flow_false_alarm_rate": float((y_pred[is_normal_cap] != 0).mean()),
            "predicted_class_counts": {CLASSES[c]: int((y_pred[is_normal_cap] == c).sum()) for c in range(N_CLASSES)},
        },
        "window_level": window_metrics(y_true, y_pred, capture, window),
    }


def summarize_seed_metrics(seed_results: List[dict]) -> dict:
    keys = ["macro_f1", "accuracy"]
    out = {}
    for k in keys:
        vals = [r["flow_level_combined"][k] for r in seed_results]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    for c in CLASSES:
        vals = [r["flow_level_combined"]["per_class"][c]["recall"] for r in seed_results]
        out[f"recall_{c}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
        vals = [r["flow_level_combined"]["per_class"][c]["f1"] for r in seed_results]
        out[f"f1_{c}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    wvals = [r["window_level_attack_priority"]["accuracy"] for r in seed_results]
    out["window_accuracy_attack_priority"] = {"mean": float(np.mean(wvals)), "std": float(np.std(wvals)), "values": wvals}
    wvals_m = [r["window_level_majority"]["accuracy"] for r in seed_results]
    out["window_accuracy_majority"] = {"mean": float(np.mean(wvals_m)), "std": float(np.std(wvals_m)), "values": wvals_m}
    return out


def dataset_summary(dfs: Dict[str, pd.DataFrame]) -> dict:
    files = []
    y_all = []
    for cap, df in dfs.items():
        y_all.append(df["y"].to_numpy())
        files.append(
            {
                "capture": cap,
                "n_flows": int(len(df)),
                "n_windows": int(df["window_1min"].nunique()),
                "time_range": [str(df["window_1min"].min()), str(df["window_1min"].max())],
                "class_counts": {CLASSES[c]: int(v) for c, v in enumerate(np.bincount(df["y"], minlength=N_CLASSES))},
            }
        )
    y_cat = np.concatenate(y_all)
    return {
        "files": files,
        "n_files": len(files),
        "n_flows": int(len(y_cat)),
        "n_windows": int(sum(f["n_windows"] for f in files)),
        "class_counts": {CLASSES[c]: int(v) for c, v in enumerate(np.bincount(y_cat, minlength=N_CLASSES))},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="VM 4-class temporal heterogeneous GAT")
    ap.add_argument("--budgets", nargs="+", default=BUDGET_ORDER)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--epochs", type=int, default=30, help="GAT epochs")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--mlp-epochs", type=int, default=100)
    ap.add_argument("--mlp-hidden", type=int, default=128)
    ap.add_argument("--mlp-lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dropout", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--clip", type=float, default=8.0)
    ap.add_argument("--mask-seed", type=int, default=12345)
    ap.add_argument("--no-mlp", action="store_true")
    ap.add_argument("--out", default=str(REPO / "results" / "vm_multiclass_gnn.json"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    for b in args.budgets:
        if b not in BUDGETS:
            raise SystemExit(f"unknown budget {b!r}; choose from {list(BUDGETS)}")

    t_start = time.time()
    print("loading VM lab predictions ...", flush=True)
    train_dfs: Dict[str, pd.DataFrame] = {}
    for cap, fname in TRAIN_FILES:
        train_dfs[cap] = load_capture(fname, cap)
        print(f"  train {cap:22s} {len(train_dfs[cap]):5d} flows", flush=True)
    test_dfs: Dict[str, pd.DataFrame] = {}
    for cap, fname in TEST_FILES:
        test_dfs[cap] = load_capture(fname, cap)
        print(f"  test  {cap:22s} {len(test_dfs[cap]):5d} flows", flush=True)

    train_raw: List[dict] = []
    for cap, df in train_dfs.items():
        train_raw.extend(build_graphs(df, cap))
    test_raw: List[dict] = []
    for cap, df in test_dfs.items():
        test_raw.extend(build_graphs(df, cap))
    print(f"raw graphs: train {len(train_raw)}, test {len(test_raw)}", flush=True)

    scaler = TargetNormalScaler(train_raw, clip=args.clip)
    # Victim8 is NOT in train_raw; assert no victim8 capture leaked into the fit.
    assert all(not str(g["capture"]).startswith("victim8") for g in train_raw)
    print("scaler:", json.dumps(scaler.info, ensure_ascii=False), flush=True)

    train_graphs = [scaler.graph(g) for g in train_raw]
    test_graphs = [scaler.graph(g) for g in test_raw]
    edge_types = train_graphs[0].edge_types
    assert train_graphs[0].edge_types == test_graphs[0].edge_types

    y_train = np.concatenate([g["flow"].y.numpy() for g in train_graphs])
    y_test = np.concatenate([g["flow"].y.numpy() for g in test_graphs])
    cap_test = np.concatenate([np.full(int(g["flow"].num_nodes), g.capture) for g in test_graphs])
    win_test = np.concatenate([np.full(int(g["flow"].num_nodes), g.window) for g in test_graphs])
    X_train = np.concatenate([scaler.flow_matrix(g) for g in train_raw], axis=0)
    X_test = np.concatenate([scaler.flow_matrix(g) for g in test_raw], axis=0)
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)

    cfg = {
        "epochs": args.epochs,
        "hidden": args.hidden,
        "heads": args.heads,
        "lr": args.lr,
        "weight_decay": args.wd,
        "wd": args.wd,
        "dropout": args.dropout,
        "class_weight": "sqrt-inverse frequency from labeled training flows, normalized mean 1",
        "optimizer": "Adam",
        "mlp_epochs": args.mlp_epochs,
        "mlp_hidden": args.mlp_hidden,
        "mlp_lr": args.mlp_lr,
        "mlp_dropout": args.mlp_dropout,
        "gat_threads": args.threads,
        "mask_seed": args.mask_seed,
        "label_mask_policy": "normal all labeled; attack uniformly sampled per class; floor 4 per attack class; unlabeled attack flows remain in graphs (no loss)",
        "primary_metric": "flow-level Macro-F1 on victim8 combined (normal_ext + attack), 3-seed probability ensemble",
    }

    results = {
        "experiment": "VM 4-class attack type recognition with temporal heterogeneous GAT",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "classes": CLASSES,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": __import__("torch_geometric").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": "cpu",
            "platform": platform.platform(),
        },
        "config": cfg,
        "data": {
            "train": dataset_summary(train_dfs),
            "test": dataset_summary(test_dfs),
            "scaler": scaler.info,
            "notes": "victim8 labels are used only for evaluation; victim8 is excluded from training and from scaler fitting",
        },
        "models": {},
        "victim8_headline": {},
        "runtime_seconds": None,
    }

    for budget in args.budgets:
        frac = BUDGETS[budget]
        mask = make_label_mask(y_train, frac, rng_seed=args.mask_seed)
        labeled_counts = {CLASSES[c]: int(v) for c, v in enumerate(np.bincount(y_train[mask], minlength=N_CLASSES))}
        attack_total = int((y_train > 0).sum())
        attack_labeled = int(((y_train > 0) & mask).sum())
        budget_entry = {
            "frac": frac,
            "labeled_counts": labeled_counts,
            "n_labeled": int(mask.sum()),
            "n_train": int(len(y_train)),
            "attack_flows_labeled": attack_labeled,
            "attack_flows_total": attack_total,
            "attack_flow_labeled_fraction": float(attack_labeled / max(attack_total, 1)),
            "models": {},
        }
        print(
            f"\n=== budget {budget} (frac={frac}) labeled {int(mask.sum())}/{len(y_train)} "
            f"attack {attack_labeled}/{attack_total} {labeled_counts} ===",
            flush=True,
        )

        # ---- GAT ----
        gat_seed_metrics = []
        gat_probs = []
        gat_times = []
        for seed in args.seeds:
            model, secs = train_gat(train_graphs, mask, seed, cfg)
            probs = predict_gat(model, test_graphs)
            pred = probs.argmax(axis=1)
            gat_probs.append(probs)
            gat_times.append(secs)
            m = classification_metrics(y_test, pred, [0, 1, 2, 3])
            wm = window_metrics(y_test, pred, cap_test, win_test)
            gat_seed_metrics.append(
                {
                    "seed": int(seed),
                    "train_seconds": float(secs),
                    "flow_level_combined": m,
                    "window_level_majority": wm["majority_all_flows"]["overall"],
                    "window_level_attack_priority": wm["attack_priority"]["overall"],
                }
            )
            print(
                f"  GAT seed {seed}: macro_f1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
                f"normal_recall={m['per_class']['Normal']['recall']:.4f} "
                f"scan_recall={m['per_class']['Scan']['recall']:.4f} "
                f"dos_recall={m['per_class']['DoS/DDoS']['recall']:.4f} "
                f"brute_recall={m['per_class']['BruteForce']['recall']:.4f} ({secs:.1f}s)",
                flush=True,
            )
        ens_probs = np.mean(gat_probs, axis=0)
        ens = evaluate_all(y_test, ens_probs, cap_test, win_test)
        budget_entry["models"]["gat_temporal_hetero"] = {
            "description": "2-layer HeteroConv/GATConv over flow/host/service graphs; 99-dim flow features (76 flow + 23 temporal)",
            "seeds": gat_seed_metrics,
            "seed_summary": summarize_seed_metrics(gat_seed_metrics),
            "ensemble": ens,
            "train_seconds_per_seed": gat_times,
        }
        budget_entry["models"]["gat_temporal_hetero"]["config"] = {
            "epochs": args.epochs,
            "hidden": args.hidden,
            "heads": args.heads,
            "lr": args.lr,
            "weight_decay": args.wd,
            "dropout": args.dropout,
            "edge_types": [list(et) for et in edge_types],
            "in_dims": {nt: int(train_graphs[0][nt].x.shape[1]) for nt in NODE_TYPES},
            "n_gat_params": int(sum(p.numel() for p in model.parameters())),
        }
        ens_c = ens["flow_level"]["combined"]
        print(
            f"  GAT ensemble: macro_f1={ens_c['macro_f1']:.4f} acc={ens_c['accuracy']:.4f} "
            f"per-class recall="
            + ", ".join(f"{c}={ens_c['per_class'][c]['recall']:.4f}" for c in CLASSES),
            flush=True,
        )

        # ---- MLP baselines ----
        if not args.no_mlp:
            for name, dims in (("mlp_99", 99), ("mlp_76_flow_only", 76)):
                seed_metrics = []
                probs_list = []
                times = []
                for seed in args.seeds:
                    model, secs = train_mlp(X_train[:, :dims], y_train, mask, seed, cfg)
                    probs = predict_mlp(model, X_test[:, :dims])
                    pred = probs.argmax(axis=1)
                    probs_list.append(probs)
                    times.append(secs)
                    m = classification_metrics(y_test, pred, [0, 1, 2, 3])
                    wm = window_metrics(y_test, pred, cap_test, win_test)
                    seed_metrics.append(
                        {
                            "seed": int(seed),
                            "train_seconds": float(secs),
                            "flow_level_combined": m,
                            "window_level_majority": wm["majority_all_flows"]["overall"],
                            "window_level_attack_priority": wm["attack_priority"]["overall"],
                        }
                    )
                    print(
                        f"  {name} seed {seed}: macro_f1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
                        f"normal_recall={m['per_class']['Normal']['recall']:.4f} "
                        f"brute_recall={m['per_class']['BruteForce']['recall']:.4f}",
                        flush=True,
                    )
                ens_mlp = evaluate_all(y_test, np.mean(probs_list, axis=0), cap_test, win_test)
                budget_entry["models"][name] = {
                    "description": (
                        "MLP on 99-dim flow features (76 flow + 23 temporal), no graph"
                        if dims == 99
                        else "MLP on 76 flow features only (no temporal, no graph)"
                    ),
                    "seeds": seed_metrics,
                    "seed_summary": summarize_seed_metrics(seed_metrics),
                    "ensemble": ens_mlp,
                    "train_seconds_per_seed": times,
                    "config": {
                        "epochs": args.mlp_epochs,
                        "hidden": args.mlp_hidden,
                        "lr": args.mlp_lr,
                        "weight_decay": args.wd,
                        "dropout": args.mlp_dropout,
                        "in_dim": dims,
                    },
                }
                c = ens_mlp["flow_level"]["combined"]
                print(
                    f"  {name} ensemble: macro_f1={c['macro_f1']:.4f} acc={c['accuracy']:.4f} "
                    + ", ".join(f"{cc}_recall={c['per_class'][cc]['recall']:.4f}" for cc in CLASSES),
                    flush=True,
                )

        results["models"][budget] = budget_entry
        # compact headline row
        head = {
            "labeled_counts": labeled_counts,
            "attack_flow_labeled_fraction": budget_entry["attack_flow_labeled_fraction"],
            "gat": {
                "macro_f1": ens_c["macro_f1"],
                "accuracy": ens_c["accuracy"],
                "per_class_recall": {c: ens_c["per_class"][c]["recall"] for c in CLASSES},
                "per_class_f1": {c: ens_c["per_class"][c]["f1"] for c in CLASSES},
                "macro_f1_seed_mean": budget_entry["models"]["gat_temporal_hetero"]["seed_summary"]["macro_f1"]["mean"],
                "macro_f1_seed_std": budget_entry["models"]["gat_temporal_hetero"]["seed_summary"]["macro_f1"]["std"],
                "window_accuracy_attack_priority": ens["window_level"]["attack_priority"]["overall"]["accuracy"],
                "window_accuracy_majority": ens["window_level"]["majority_all_flows"]["overall"]["accuracy"],
                "n_attack_windows_attack_priority": len(ens["window_level"]["attack_priority"]["attack_windows"]),
            },
        }
        for name in ["mlp_99", "mlp_76_flow_only"]:
            if name in budget_entry["models"]:
                mc = budget_entry["models"][name]["ensemble"]["flow_level"]["combined"]
                head[name] = {
                    "macro_f1": mc["macro_f1"],
                    "accuracy": mc["accuracy"],
                    "per_class_recall": {c: mc["per_class"][c]["recall"] for c in CLASSES},
                }
        results["victim8_headline"][budget] = head

    results["runtime_seconds"] = float(time.time() - t_start)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved {out_path} ({results['runtime_seconds']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
