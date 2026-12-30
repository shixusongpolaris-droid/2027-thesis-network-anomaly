#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real-time VM 4-class attack type recognition monitor.

Pipeline (parity with lab/vm_multiclass_gnn.py + lab/analyze_new_machine8.py):
    pcap -> cicflowmeter -> filter lab hosts (victim endpoint) -> inf/nan=0
    -> 23 causal temporal TCOLS exactly as analyze_new_machine8.py
       (historical aggregates over previous windows, log1p, CICIDS TMU/TSD
       from temporal_features.pkl train rows, clip +-20)
    -> 99-dim flow vector (76 raw + 23 temporal) -> saved target-normal scaler
       (clip +-8)
    -> per-window hetero graph (flow/host/service, 7 directed edge types:
       flow->from_host, flow->to_host, flow->uses, host->talks_to + 3 reverse;
       ToUndirected does not duplicate the self-type host->host relation)
    -> 3-seed GAT ensemble mean softmax -> per-flow argmax
    -> window pred_type = majority among predicted attack flows if any, else
       Normal (same attack-priority rule as offline).

The 23 temporal columns are the only place the CICIDS temporal scaler is used;
flow features are NOT put through scaler_6class.npz because the offline VM GAT
used target-normal standardization (see docs/73).  scaler_6class.npz is loaded
only for provenance/shape sanity, never applied to the model input.

Modes:
    --mode replay --replay-pcap <pcap>
        Process an existing pcap; windows are flow-timestamp floor('1min')
        in chronological order.  Optional --schedule for plan_label audit.
    --mode dir --pcap-dir <local dir>
        Each sorted *.pcap file in the directory is one window (per-minute
        files, e.g. copied from tcpdump -G 60).  With --total-windows N the
        monitor waits for new files; otherwise processes existing files.
    --mode live --schedule <live schedule json>
        Poll victim8's rotating tcpdump directory over SSH/SCP.  Window i is
        t0 + i*window_seconds (floored to minute); schedule provides t0,
        windows and plan labels.  tcpdump is started by
        lab/run_live_multiclass_campaign.py (not by this monitor).

State is published atomically (tmp + os.replace) to
``web/data/multiclass_live_state.json`` after every window.  ``plan_label``
comes only from an optional demo schedule and is never used by the model.

Usage:
    # parity replay of the recorded victim8 attack capture
    .venv/bin/python lab/live_monitor_multiclass.py --mode replay \
        --replay-pcap datasets/experiments/vm_lab/new_machine8_attack.pcap \
        --schedule datasets/experiments/vm_lab/new_machine8_attack_schedule.json \
        --state web/data/multiclass_live_state.json --campaign replay_victim8_attack

    # live (campaign script starts tcpdump/normal loop and invokes this)
    .venv/bin/python lab/live_monitor_multiclass.py --mode live \
        --schedule lab/live_multiclass_schedule.json \
        --state web/data/multiclass_live_state.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts"))

import vm_multiclass_gnn as vm  # noqa: E402
from _lab_flow_columns import MAP, MODEL_FEATURES  # noqa: E402
from _paths import EXPERIMENTS  # noqa: E402

LAB = Path(EXPERIMENTS) / "vm_lab"
DEFAULT_MODEL = HERE / "live_multiclass_state.pt"
DEFAULT_STATE = REPO / "web" / "data" / "multiclass_live_state.json"
DEFAULT_REMOTE_DIR = "/tmp/live_multiclass_cap"
CICFLOW = str(REPO / ".venv-lab" / "bin" / "cicflowmeter")

CLASSES = list(vm.CLASSES)
TCOLS = list(vm.TCOLS)
# Versioned bounded-history protocol (P0-3): offline replay, training caches and
# online inference all retain at most the previous 60 time steps.
# For 15s mode one synthetic minute represents one 15s step (60 steps = 900s);
# for 60s mode it is 60 real minutes.
HISTORY_STEPS = 60
HISTORY_PROTOCOL = "causal_history_steps60_v2"
TITLE = "VM 实验床 · 攻击类型识别（实时）"
SUBTITLE = "时序异构图 GAT · Normal / Scan / DoS-DDoS / BruteForce"
MODEL_DESC = "时序异构图 GAT（3-seed 集成，full-label）"
TRAINING_DESC = "c6,c7,c8 + victim2–victim7；199 窗 / 58,303 flow"
NOTE = (
    "full-label 4 类监督模型（3-seed 集成）；victim8 不参与训练/标准化；"
    "窗口类型=预测攻击 flow 的多数类（无攻击预测则 Normal）；"
    "plan_label 仅来自 demo schedule 供审计，模型从不使用；"
    "目标域标准化 target-normal，flow 特征不使用 CICIDS scaler。"
)
SSH = [
    "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
]
SCP = [
    "scp", "-q", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
]


# ---------------------------------------------------------------------------
# Time helpers / state
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class StateWriter:
    """Atomic JSON state writer; optionally scp every publish to a VM-hosted web dir."""

    def __init__(self, path: str | Path, state: dict, remote: Optional[str] = None):
        self.path = Path(path)
        self.state = state
        self.remote = remote or None
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def publish(self, status: Optional[str] = None, error: Optional[str] = None) -> None:
        if status is not None:
            self.state["status"] = status
        if error is not None:
            self.state["error"] = error
        self.state["updated_at"] = now_iso()
        tmp = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        if self.remote:
            try:
                r = subprocess.run(
                    [
                        "scp", "-q", "-o", "BatchMode=yes",
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ConnectTimeout=7",
                        str(self.path), self.remote,
                    ],
                    capture_output=True, text=True, timeout=15,
                )
                if r.returncode != 0:
                    print(f"[state-push] WARN scp rc={r.returncode}: {r.stderr[-200:]}", flush=True)
            except Exception as exc:
                print(f"[state-push] WARN {type(exc).__name__}: {exc}", flush=True)


def make_state(
    mode_name: str,
    campaign: str,
    live_flag: bool,
    total_windows: int,
    started_at: Optional[str] = None,
    note_extra: str = "",
) -> dict:
    started = started_at or now_iso()
    note = NOTE + ((" " + note_extra) if note_extra else "")
    return {
        "mode": mode_name,
        "title": TITLE,
        "subtitle": SUBTITLE,
        "live": bool(live_flag),
        "campaign": campaign,
        "model": MODEL_DESC,
        "training": TRAINING_DESC,
        "window_seconds": 60,
        "feature_protocol": HISTORY_PROTOCOL,
        "history_steps": HISTORY_STEPS,
        "started_at": started,
        "updated_at": started,
        "status": "running",
        "total_windows": int(total_windows),
        "warmup_windows": 0,
        "target_attack_used": True,
        "note": note,
        "windows": [],
    }


# ---------------------------------------------------------------------------
# Model / scaler / CICIDS temporal stats
# ---------------------------------------------------------------------------
def load_cicids_temporal_stats() -> dict:
    """Exact reproduce of analyze_new_machine8.py's CICIDS temporal mu/sd."""
    tf = pd.read_pickle(Path(EXPERIMENTS) / "window_graphs_7class" / "temporal_features.pkl")
    tcols_pkl = [c for c in tf.columns if c != "window"]
    if tcols_pkl != TCOLS:
        raise ValueError("TCOLS mismatch between temporal_features.pkl and vm_multiclass_gnn.py")
    t0 = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
    log_cols = [i for i, c in enumerate(TCOLS) if any(x in c for x in ["count", "windows", "extra_sum", "streak"])]
    t0[:, log_cols] = np.log1p(np.maximum(t0[:, log_cols], 0))
    orig = torch.load(Path(EXPERIMENTS) / "window_graphs_6class" / "six_window_graphs.pt", weights_only=False)
    sp = pd.read_csv(Path(EXPERIMENTS) / "window_graphs_6class" / "window_split_6class.csv")
    sp["window_1min"] = pd.to_datetime(sp["window_1min"])
    split_map = {str(r.window_1min): r.split for r in sp.itertuples()}
    train_mask = np.concatenate(
        [np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in orig]
    )
    mu = t0[train_mask].mean(0).astype(np.float32)
    sd = t0[train_mask].std(0).astype(np.float32)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return {"mu": mu, "sd": sd, "log_cols": log_cols}


def _dummy_hetero(edge_types, in_dims) -> "torch.Tensor":
    from torch_geometric.data import HeteroData

    d = HeteroData()
    d["flow"].x = torch.zeros(2, int(in_dims["flow"]), dtype=torch.float32)
    d["host"].x = torch.zeros(2, int(in_dims["host"]), dtype=torch.float32)
    d["service"].x = torch.zeros(2, int(in_dims["service"]), dtype=torch.float32)
    for src, rel, dst in edge_types:
        d[src, rel, dst].edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    return d


def load_bundle(model_path: str | Path) -> dict:
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != "vm_multiclass_live_state_v1":
        raise ValueError(f"unexpected checkpoint format: {ckpt.get('format')}")
    if list(ckpt["classes"]) != CLASSES:
        raise ValueError(f"checkpoint classes {ckpt['classes']} != {CLASSES}")
    edge_types = [tuple(et) for et in ckpt["edge_types"]]
    tr = ckpt["config"]["training"]
    dummy = _dummy_hetero(edge_types, ckpt["in_dims"])
    models = []
    for sd in ckpt["state_dicts"]:
        m = vm.TemporalHeteroGAT(
            edge_types, hidden=int(tr["hidden"]), heads=int(tr["heads"]), dropout=float(tr["dropout"]), out=len(CLASSES)
        )
        m.eval()
        # materialise lazy GATConv params before loading the trained state dict
        with torch.no_grad():
            m(dummy.x_dict, dummy.edge_index_dict)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)

    scaler = vm.TargetNormalScaler.__new__(vm.TargetNormalScaler)
    sc = ckpt["scaler"]
    scaler.clip = float(sc["clip"])
    scaler.stats = {
        "flow": (np.asarray(sc["flow_mu"], dtype=np.float32), np.asarray(sc["flow_sd"], dtype=np.float32)),
        "host": (np.asarray(sc["host_mu"], dtype=np.float32), np.asarray(sc["host_sd"], dtype=np.float32)),
        "service": (np.asarray(sc["svc_mu"], dtype=np.float32), np.asarray(sc["svc_sd"], dtype=np.float32)),
    }
    cicids = load_cicids_temporal_stats()
    fp = ckpt.get("feature_provenance", {})
    if "cicids_temporal_mu" in fp:
        if not np.allclose(cicids["mu"], np.asarray(fp["cicids_temporal_mu"], dtype=np.float32), atol=1e-6):
            raise ValueError("CICIDS temporal mu differs from checkpoint")
        if not np.allclose(cicids["sd"], np.asarray(fp["cicids_temporal_sd"], dtype=np.float32), atol=1e-6):
            raise ValueError("CICIDS temporal sd differs from checkpoint")

    # Provenance sanity only: scaler_6class.npz is NOT applied to the 99-dim flow input.
    sc6 = np.load(Path(EXPERIMENTS) / "window_graphs_6class" / "scaler_6class.npz")
    assert sc6["flow_mu"].shape == (1, 76) and sc6["flow_sd"].shape == (1, 76)
    assert sc6["host_mu"].shape == (1, 2) and sc6["svc_mu"].shape == (1, 3)
    return {
        "ckpt": ckpt,
        "models": models,
        "scaler": scaler,
        "cicids": cicids,
        "edge_types": edge_types,
        "model_path": str(model_path),
    }


# ---------------------------------------------------------------------------
# Flow preprocessing and temporal features (exact analyze_new_machine8.py logic)
# ---------------------------------------------------------------------------
def run_cicflowmeter(pcap_path: str | Path, out_csv: str | Path) -> Tuple[pd.DataFrame, Optional[str]]:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        out_csv.unlink()
    cmd = [CICFLOW, "-f", str(pcap_path), "-c", str(out_csv)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), f"cicflowmeter exception: {e}"
    if r.returncode != 0 or not out_csv.exists() or out_csv.stat().st_size == 0:
        return pd.DataFrame(), f"cicflowmeter rc={r.returncode} {r.stderr[-300:]}"
    try:
        raw = pd.read_csv(out_csv)
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), f"cicflowmeter csv read error: {e}"
    return raw, None


def prepare_flows(
    raw: pd.DataFrame,
    victim: str,
    attacker: str,
    normal: str,
    window_ts: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Filter to lab hosts / victim endpoint, clean 76 features, assign window."""
    if len(raw) == 0:
        return pd.DataFrame(columns=["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp", "window_1min"] + list(MODEL_FEATURES))
    flow = raw[list(MAP.keys())].rename(columns=MAP)[MODEL_FEATURES].copy()
    meta = raw[["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]].copy()
    meta["timestamp"] = pd.to_datetime(meta["timestamp"], errors="coerce")
    meta["window_1min"] = meta["timestamp"].dt.floor("1min")
    df = pd.concat([meta, flow], axis=1)
    df = df[df["timestamp"].notna()].copy()
    keep = (
        df["src_ip"].isin([victim, attacker, normal])
        & df["dst_ip"].isin([victim, attacker, normal])
        & ((df["src_ip"] == victim) | (df["dst_ip"] == victim))
    )
    df = df[keep].copy()
    X = df[MODEL_FEATURES].to_numpy(dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = 0.0
    df[MODEL_FEATURES] = X.astype(np.float32)
    if window_ts is not None:
        df["window_1min"] = pd.Timestamp(window_ts).floor("min")
    return df.reset_index(drop=True)


def _group_ids(df: pd.DataFrame, keys: List[str]):
    changed = df[keys].ne(df[keys].shift()).any(axis=1).to_numpy()
    return np.flatnonzero(changed), np.r_[np.flatnonzero(changed)[1:], len(df)]


def history_features(
    df: pd.DataFrame,
    keys: List[str],
    prefix: str,
    extra_sum_col: Optional[str] = None,
    with_cv: bool = False,
) -> pd.DataFrame:
    """Exact copy of analyze_new_machine8.history_features (causal, previous rows only)."""
    df = df.sort_values(keys + ["window_1min"]).reset_index(drop=True)
    n = len(df)
    t = (df["window_1min"].astype("datetime64[ns]").astype("int64") // 60_000_000_000).to_numpy()
    cnt = df["n"].to_numpy(dtype=np.float32)
    extra = df[extra_sum_col].to_numpy(dtype=np.float32) if extra_sum_col else None
    starts, ends = _group_ids(df, keys)
    out = {
        f"{prefix}_prev15_count": np.zeros(n, np.float32),
        f"{prefix}_prev15_windows": np.zeros(n, np.float32),
        f"{prefix}_prev60_count": np.zeros(n, np.float32),
        f"{prefix}_prev60_windows": np.zeros(n, np.float32),
        f"{prefix}_last_gap": np.full(n, 61.0, np.float32),
        f"{prefix}_streak": np.zeros(n, np.float32),
    }
    if extra is not None:
        out[f"{prefix}_prev15_extra_sum"] = np.zeros(n, np.float32)
    if with_cv:
        out[f"{prefix}_gap_cv"] = np.zeros(n, np.float32)
    for a, b in zip(starts, ends):
        tt = t[a:b]
        cc = cnt[a:b]
        pref = np.r_[0.0, np.cumsum(cc, dtype=np.float64)]
        ex_pref = np.r_[0.0, np.cumsum(extra[a:b], dtype=np.float64)] if extra is not None else None
        l15 = l60 = 0
        streak_run = 0
        for i in range(b - a):
            ti = tt[i]
            while l15 < i and ti - tt[l15] > 15:
                l15 += 1
            while l60 < i and ti - tt[l60] > 60:
                l60 += 1
            gi = a + i
            out[f"{prefix}_prev15_count"][gi] = pref[i] - pref[l15]
            out[f"{prefix}_prev15_windows"][gi] = i - l15
            out[f"{prefix}_prev60_count"][gi] = pref[i] - pref[l60]
            out[f"{prefix}_prev60_windows"][gi] = i - l60
            if ex_pref is not None:
                out[f"{prefix}_prev15_extra_sum"][gi] = ex_pref[i] - ex_pref[l15]
            if i > 0:
                gap = int(tt[i] - tt[i - 1])
                out[f"{prefix}_last_gap"][gi] = min(gap, 61)
                streak_run = streak_run + 1 if gap == 1 else 0
            out[f"{prefix}_streak"][gi] = streak_run
            if with_cv and i >= 2:
                gaps = np.diff(tt[max(0, i - 5):i + 1]).astype(np.float32)
                mean = float(gaps.mean())
                if mean > 0:
                    out[f"{prefix}_gap_cv"][gi] = float(gaps.std() / mean)
    df = df.copy()
    for k, v in out.items():
        df[k] = v
    return df[["window_1min"] + keys + list(out)]


def add_temporal_features(
    hist: pd.DataFrame,
    cur: pd.DataFrame,
    cicids: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the 23 causal TCOLS for current window using accumulated history.

    Returns (hist_new, cur_with_tcols). ``cur_with_tcols`` rows are in the same
    order as ``cur`` and contain raw 76 flow features + standardized 23 TCOLS.
    """
    n_hist = len(hist)
    allf = pd.concat([hist, cur], ignore_index=True) if n_hist else cur.copy().reset_index(drop=True)
    allf = allf.reset_index(drop=True)
    allf["_row_id"] = np.arange(len(allf))
    f = allf.copy()
    f["Source IP"] = f["src_ip"]
    f["Destination IP"] = f["dst_ip"]
    f["service"] = f["dst_port"].astype("int64").astype(str) + "|" + f["protocol"].astype(str)
    ss = f.groupby(["window_1min", "Source IP", "service"], observed=True).size().rename("n").reset_index()
    ds = f.groupby(["window_1min", "Destination IP", "service"], observed=True).agg(n=("Source IP", "size"), src_unique=("Source IP", "nunique")).reset_index()
    sdg = f.groupby(["window_1min", "Source IP", "Destination IP"], observed=True).size().rename("n").reset_index()
    sh = f.groupby(["window_1min", "Source IP"], observed=True).size().rename("n").reset_index()
    ssf = history_features(ss, ["Source IP", "service"], "ss", with_cv=True)
    dsf = history_features(ds, ["Destination IP", "service"], "ds", extra_sum_col="src_unique", with_cv=True)
    sdf = history_features(sdg, ["Source IP", "Destination IP"], "sd")
    shf = history_features(sh, ["Source IP"], "sh")[["Source IP", "window_1min", "sh_prev15_windows", "sh_prev60_windows"]]
    fl = f.copy()
    fl = fl.merge(ssf, on=["window_1min", "Source IP", "service"], how="left").merge(
        dsf, on=["window_1min", "Destination IP", "service"], how="left"
    )
    fl = fl.merge(sdf, on=["window_1min", "Source IP", "Destination IP"], how="left").merge(
        shf, on=["window_1min", "Source IP"], how="left"
    )
    fl = fl.sort_values("_row_id").reset_index(drop=True)
    T = fl[TCOLS].to_numpy(dtype=np.float32, copy=True)
    T[:, cicids["log_cols"]] = np.log1p(np.maximum(T[:, cicids["log_cols"]], 0))
    T = np.clip((T - cicids["mu"]) / cicids["sd"], -20, 20).astype(np.float32)
    fl[TCOLS] = T
    cur_out = fl[fl["_row_id"] >= n_hist].drop(columns=["_row_id"]).reset_index(drop=True)
    # sanity: cur_out must be exactly the current rows, in order
    if len(cur_out) != len(cur):
        raise RuntimeError(f"temporal feature row count mismatch: {len(cur_out)} != {len(cur)}")
    hist_new = allf.drop(columns=["_row_id"]).reset_index(drop=True)
    return hist_new, cur_out


def trim_history(hist: pd.DataFrame, current: pd.Timestamp, max_steps: int = HISTORY_STEPS) -> pd.DataFrame:
    """Keep only previous windows within the bounded history window.

    ``window_1min`` is a synthetic minute per time step in 15s mode and a real
    minute in 60s mode; therefore ``max_steps=60`` means 60 previous steps in
    both modes (900s for 15s, 3600s for 60s).  Rows in the current window are
    never part of history.
    """
    if hist is None or hist.empty:
        return pd.DataFrame() if hist is None else hist.copy()
    cur = pd.Timestamp(current)
    cutoff = cur - pd.Timedelta(minutes=int(max_steps))
    keep = (hist["window_1min"] >= cutoff) & (hist["window_1min"] < cur)
    return hist.loc[keep].copy()


def add_temporal_features_bounded(
    hist: pd.DataFrame,
    cur: pd.DataFrame,
    cicids: dict,
    max_steps: int = HISTORY_STEPS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Advance one slot at a time, returning chronological state and input-order rows."""
    if cur.empty:
        return hist, cur.copy()
    times = cur["window_1min"]
    if times.isna().any():
        raise ValueError("missing window_1min in temporal batch")
    if times.nunique() == 1:
        hist = trim_history(hist, times.iloc[0], max_steps)
        return add_temporal_features(hist, cur, cicids)

    # Use positional indices: batches can have duplicate or unsorted row labels.
    parts = []
    for stamp, positions in cur.groupby("window_1min", sort=True).indices.items():
        hist = trim_history(hist, stamp, max_steps)
        hist, feat = add_temporal_features(hist, cur.iloc[positions], cicids)
        feat.index = positions
        parts.append(feat)
    return hist, pd.concat(parts).sort_index().reset_index(drop=True)


def sequential_temporal_features(
    d: pd.DataFrame,
    cicids: dict,
    max_steps: int = HISTORY_STEPS,
) -> pd.DataFrame:
    """Offline replay follows the same per-slot state transitions as online batches."""
    return add_temporal_features_bounded(pd.DataFrame(), d, cicids, max_steps)[1]


# ---------------------------------------------------------------------------
# Graph + model inference
# ---------------------------------------------------------------------------
def predict_window(cur_with_tcols: pd.DataFrame, window_str: str, bundle: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Return (probs [n,4], pred [n]) for one window; empty input -> empty arrays."""
    n = len(cur_with_tcols)
    if n == 0:
        return np.zeros((0, len(CLASSES)), dtype=np.float32), np.zeros(0, dtype=np.int64)
    sub = cur_with_tcols.copy()
    sub["y"] = 0  # dummy; live inference never uses labels
    raw_graph = vm.build_raw_graph(sub, window_str, "live")
    g = bundle["scaler"].graph(raw_graph)
    per_seed = []
    with torch.no_grad():
        for m in bundle["models"]:
            m.eval()
            per_seed.append(torch.softmax(m(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy().astype(np.float32))
    probs = np.mean(np.stack(per_seed, axis=0), axis=0)
    pred = probs.argmax(axis=1).astype(np.int64)
    return probs, pred


def summarize_window(
    probs: np.ndarray,
    pred: np.ndarray,
    i: int,
    win_ts: pd.Timestamp,
    plan_label: Optional[str],
) -> dict:
    n = int(len(pred))
    counts = np.bincount(pred, minlength=len(CLASSES)) if n else np.zeros(len(CLASSES), dtype=np.int64)
    attack_counts = counts[1:]
    if n and int(attack_counts.sum()) > 0:
        pred_type = int(attack_counts.argmax()) + 1
    else:
        pred_type = 0
    mean_probs = probs.mean(axis=0) if n else np.zeros(len(CLASSES), dtype=np.float32)
    attack_share = float((pred != 0).mean()) if n else 0.0
    return {
        "i": int(i),
        "time": win_ts.strftime("%H:%M"),
        "window": win_ts.strftime("%Y-%m-%d %H:%M"),
        "n_flows": n,
        "pred_type": CLASSES[pred_type],
        "pred_counts": {CLASSES[c]: int(counts[c]) for c in range(len(CLASSES))},
        "mean_probs": {CLASSES[c]: round(float(mean_probs[c]), 6) for c in range(len(CLASSES))},
        "attack_flow_share": round(attack_share, 4),
        "plan_label": plan_label,
        "warmup": False,
        "alert": bool(pred_type != 0),
    }


def write_audit(audit_dir: Optional[str | Path], i: int, cur_with_tcols: pd.DataFrame, probs: np.ndarray, pred: np.ndarray) -> None:
    if not audit_dir:
        return
    d = Path(audit_dir)
    d.mkdir(parents=True, exist_ok=True)
    df = cur_with_tcols[["timestamp", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "window_1min"]].copy()
    df["pred"] = [CLASSES[int(x)] for x in pred]
    df["pred_conf"] = probs.max(axis=1) if len(probs) else np.zeros(0)
    for c, name in enumerate(CLASSES):
        df[f"prob_{name}"] = probs[:, c] if len(probs) else np.zeros(0)
    df.to_csv(d / f"win_{int(i):02d}_flows.csv", index=False)


# ---------------------------------------------------------------------------
# plan_label from schedule (audit only, never used by model)
# ---------------------------------------------------------------------------
def load_schedule(path: Optional[str | Path]) -> Optional[dict]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def plan_label_for(win_ts: pd.Timestamp, schedule: Optional[dict], window_seconds: int = 60, exact_start: bool = False) -> Optional[str]:
    """Majority-overlap label from schedule segments (demo audit only)."""
    if not schedule:
        return None
    segs = schedule.get("segments") or []
    if not segs:
        return None
    if schedule.get("t0_iso"):
        base = pd.Timestamp(schedule["t0_iso"])
    elif schedule.get("t0") is not None:
        base = pd.Timestamp(datetime.fromtimestamp(float(schedule["t0"]))).floor("s")
    else:
        return None
    t0 = float(schedule.get("t0", 0.0))
    w0 = pd.Timestamp(win_ts) if exact_start else pd.Timestamp(win_ts).floor("min")
    w1 = w0 + pd.Timedelta(seconds=window_seconds)
    best_label = None
    best_overlap = 0.0
    for seg in segs:
        if "start" in seg and "end" in seg:
            s = base + pd.Timedelta(seconds=float(seg["start"]) - t0)
            e = base + pd.Timedelta(seconds=float(seg["end"]) - t0)
        elif "start_iso" in seg and "end_iso" in seg:
            s, e = pd.Timestamp(seg["start_iso"]), pd.Timestamp(seg["end_iso"])
        else:
            continue
        ov = (min(w1, e) - max(w0, s)).total_seconds()
        if ov > best_overlap:
            best_overlap = ov
            best_label = seg.get("label")
    return best_label


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
class MonitorRunner:
    def __init__(self, args, bundle: dict, schedule: Optional[dict], state: dict, writer: StateWriter):
        self.args = args
        self.bundle = bundle
        self.schedule = schedule
        self.state = state
        self.writer = writer
        self.hist = pd.DataFrame()
        self.work_dir = Path(args.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def _process_and_publish(
        self,
        i: int,
        win_ts: pd.Timestamp,
        pcap_path: Optional[Path],
        plan_ts: Optional[pd.Timestamp] = None,
    ) -> dict:
        win_ts = pd.Timestamp(win_ts).floor("min")
        window_str = win_ts.strftime("%Y-%m-%d %H:%M")
        # For live windows the pcap file spans [t0+i*60-0.7s, t0+(i+1)*60-0.7s];
        # when t0 is not minute-aligned, floor(win_ts) would shift the plan label.
        plan = plan_label_for(plan_ts if plan_ts is not None else win_ts, self.schedule,
                              int(self.args.window_seconds), exact_start=plan_ts is not None)
        raw = pd.DataFrame()
        err = None
        if pcap_path is not None and Path(pcap_path).exists() and Path(pcap_path).stat().st_size > 0:
            raw, err = run_cicflowmeter(pcap_path, self.work_dir / f"win_{i:02d}_flows_raw.csv")
        elif pcap_path is not None and Path(pcap_path).exists():
            err = f"pcap empty (0 bytes): {pcap_path}"
        else:
            err = f"pcap missing: {pcap_path}"
        if err:
            print(f"[win {i}] WARN {err}", flush=True)
        cur = prepare_flows(
            raw, self.args.victim, self.args.attacker, self.args.normal, window_ts=win_ts
        )
        if len(cur) == 0:
            probs = np.zeros((0, len(CLASSES)), dtype=np.float32)
            pred = np.zeros(0, dtype=np.int64)
            row = summarize_window(probs, pred, i, win_ts, plan)
        else:
            self.hist, cur_feat = add_temporal_features_bounded(self.hist, cur, self.bundle["cicids"])
            probs, pred = predict_window(cur_feat, window_str, self.bundle)
            row = summarize_window(probs, pred, i, win_ts, plan)
            write_audit(self.args.audit_dir, i, cur_feat, probs, pred)
        self.state["windows"].append(row)
        self.writer.publish()
        print(
            f"[win {i}] {row['window']} n={row['n_flows']} pred={row['pred_type']} "
            f"share={row['attack_flow_share']} counts={row['pred_counts']} plan={row['plan_label']}",
            flush=True,
        )
        return row

    # ---- replay ----
    def run_replay(self) -> None:
        pcap = Path(self.args.replay_pcap)
        if not pcap.exists():
            raise FileNotFoundError(pcap)
        raw_path = self.work_dir / "replay_flows_raw.csv"
        print(f"[replay] cicflowmeter {pcap.name} ...", flush=True)
        raw, err = run_cicflowmeter(pcap, raw_path)
        if err:
            raise RuntimeError(err)
        cur_all = prepare_flows(raw, self.args.victim, self.args.attacker, self.args.normal)
        if len(cur_all) == 0:
            raise RuntimeError("replay: no lab flows after filtering")
        windows = sorted(cur_all["window_1min"].unique())
        self.state["total_windows"] = len(windows)
        self.writer.publish()
        for i, w in enumerate(windows):
            cur = cur_all[cur_all["window_1min"] == w].reset_index(drop=True)
            # add temporal features sequentially using accumulated history
            self.hist, cur_feat = add_temporal_features_bounded(self.hist, cur, self.bundle["cicids"])
            probs, pred = predict_window(cur_feat, pd.Timestamp(w).strftime("%Y-%m-%d %H:%M"), self.bundle)
            row = summarize_window(probs, pred, i, pd.Timestamp(w), plan_label_for(pd.Timestamp(w), self.schedule, int(self.args.window_seconds)))
            write_audit(self.args.audit_dir, i, cur_feat, probs, pred)
            self.state["windows"].append(row)
            self.writer.publish()
            print(
                f"[win {i}] {row['window']} n={row['n_flows']} pred={row['pred_type']} "
                f"share={row['attack_flow_share']} counts={row['pred_counts']} plan={row['plan_label']}",
                flush=True,
            )

    # ---- local per-minute pcap dir ----
    def run_dir(self) -> None:
        pdir = Path(self.args.pcap_dir)
        if not pdir.exists():
            raise FileNotFoundError(pdir)
        pattern = self.args.pattern
        total = self.args.total_windows
        t0 = None
        if self.schedule:
            t0 = self.schedule.get("t0")
            if total is None:
                total = self.schedule.get("windows")
        done = 0
        seen = set()
        while True:
            files = sorted(pdir.glob(pattern))
            pending = [f for f in files if f.name not in seen]
            for f in pending:
                if total is not None and done >= int(total):
                    break
                win_ts = self._dir_window_ts(f, done, t0)
                seen.add(f.name)
                self._process_and_publish(done, win_ts, f)
                done += 1
            if total is not None:
                if done >= int(total):
                    break
                time.sleep(float(self.args.poll_interval))
            else:
                break

    def _dir_window_ts(self, pcap_path: Path, i: int, t0: Optional[float]) -> pd.Timestamp:
        if t0 is not None:
            return pd.Timestamp(datetime.fromtimestamp(float(t0) + i * int(self.args.window_seconds))).floor("min")
        m = re.search(r"(\d{8})[_-](\d{6})", pcap_path.name)
        if m:
            try:
                return pd.Timestamp(datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")).floor("min")
            except ValueError:
                pass
        # fallback: file mtime floored to minute
        return pd.Timestamp(datetime.fromtimestamp(pcap_path.stat().st_mtime)).floor("min")

    # ---- live poll from victim8 rotating dir ----
    def _ssh(self, remote: str, timeout: int = 30) -> subprocess.CompletedProcess:
        return subprocess.run(SSH + [f"debian@{self.args.victim}", remote], capture_output=True, text=True, timeout=timeout)

    def _remote_pcaps(self) -> List[str]:
        r = self._ssh(f"ls -1 {self.args.remote_dir}/*.pcap 2>/dev/null | sort", timeout=20)
        return [x.strip() for x in r.stdout.splitlines() if x.strip()]

    def _remote_size(self, remote: str) -> int:
        r = self._ssh(f"stat -c %s {remote} 2>/dev/null || echo 0", timeout=15)
        try:
            return int((r.stdout or "0").strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            return 0

    def run_live(self) -> None:
        if not self.schedule:
            raise RuntimeError("live mode requires --schedule with t0/windows/segments")
        t0 = float(self.schedule["t0"])
        total = int(self.args.total_windows or self.schedule.get("windows"))
        self.state["total_windows"] = total
        self.writer.publish()
        print(f"[live] t0={self.schedule.get('t0_iso')} total={total} remote={self.args.remote_dir}", flush=True)
        for i in range(total):
            target = t0 + (i + 1) * int(self.args.window_seconds) + float(self.args.wait_offset)
            d = target - time.time()
            if d > 0:
                time.sleep(d)
            files: List[str] = []
            selected: Optional[str] = None
            deadline = time.time() + float(self.args.poll_timeout)
            while time.time() < deadline:
                files = self._remote_pcaps()
                if len(files) > i:
                    cand = files[i]
                    # A rotating tcpdump file can be 0 bytes while it is still open
                    # (idle minute) and only gets its 24-byte pcap header on close.
                    # Accept it once it has data, or once the next rotated file exists.
                    if self._remote_size(cand) > 0 or len(files) > i + 1:
                        selected = cand
                        break
                time.sleep(float(self.args.poll_interval))
            if selected is None and len(files) > i:
                selected = files[i]  # timeout: take what exists (possibly empty)
            win_ts = pd.Timestamp(datetime.fromtimestamp(t0 + i * int(self.args.window_seconds))).floor("min")
            plan_ts = pd.Timestamp(datetime.fromtimestamp(t0 + i * int(self.args.window_seconds)))
            if selected is None:
                print(f"[live] WARN window {i}: only {len(files)} pcap files after timeout", flush=True)
                self._process_and_publish(i, win_ts, None, plan_ts=plan_ts)
                continue
            local = self.work_dir / f"win_{i:02d}.pcap"
            if local.exists():
                local.unlink()
            r = subprocess.run(
                SCP + [f"debian@{self.args.victim}:{selected}", str(local)], capture_output=True, text=True, timeout=120
            )
            if r.returncode != 0 or not local.exists():
                print(f"[live] WARN window {i}: scp failed: {r.stderr[-200:]}", flush=True)
                self._process_and_publish(i, win_ts, None, plan_ts=plan_ts)
                continue
            self._process_and_publish(i, win_ts, local, plan_ts=plan_ts)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Real-time VM 4-class temporal hetero GAT monitor")
    ap.add_argument("--mode", choices=["replay", "dir", "live"], required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--state", default=str(DEFAULT_STATE))
    ap.add_argument("--push-state-remote", default=None,
                    help="optional scp target (user@host:/path/state.json) pushed after every state publish")
    ap.add_argument("--campaign", default=None)
    ap.add_argument("--schedule", default=None, help="optional demo schedule JSON (t0, windows, segments); plan_label only")
    ap.add_argument("--window-seconds", type=int, default=60)
    ap.add_argument("--state-mode", choices=["auto", "live", "replay"], default="auto",
                    help="auto: live/dir -> mode=live live=true/false; replay -> mode=replay live=false")
    ap.add_argument("--victim", default=os.environ.get("MULTICLASS_VICTIM_IP", "192.168.64.17"))
    ap.add_argument("--attacker", default=os.environ.get("MULTICLASS_ATTACKER_IP", "192.168.64.3"))
    ap.add_argument("--normal", default=os.environ.get("MULTICLASS_NORMAL_IP", "192.168.64.18"))
    ap.add_argument("--victim-name", default="victim8")
    ap.add_argument("--replay-pcap", default=None)
    ap.add_argument("--pcap-dir", default=None)
    ap.add_argument("--pattern", default="*.pcap")
    ap.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--total-windows", type=int, default=None)
    ap.add_argument("--wait-offset", type=float, default=3.0)
    ap.add_argument("--poll-timeout", type=float, default=45.0)
    ap.add_argument("--poll-interval", type=float, default=1.0)
    ap.add_argument("--audit-dir", default=None, help="optional dir to dump per-flow audit CSVs (not used by UI)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.mode == "replay" and not args.replay_pcap:
        raise SystemExit("--replay-pcap required for --mode replay")
    if args.mode == "dir" and not args.pcap_dir:
        raise SystemExit("--pcap-dir required for --mode dir")
    if args.mode == "live" and not args.schedule:
        raise SystemExit("--schedule required for --mode live")

    schedule = load_schedule(args.schedule)
    # derive campaign name
    if args.campaign:
        campaign = args.campaign
    elif args.mode == "live":
        t0 = schedule.get("t0") if schedule else time.time()
        campaign = "live_multiclass_" + datetime.fromtimestamp(float(t0)).strftime("%Y%m%d_%H%M")
    elif args.mode == "replay":
        campaign = "replay_" + Path(args.replay_pcap).stem
    else:
        campaign = "dir_" + Path(args.pcap_dir).name
    if schedule and schedule.get("campaign"):
        campaign = schedule["campaign"] if not args.campaign else args.campaign

    if args.state_mode == "auto":
        state_mode = "live" if args.mode in ("live", "dir") else "replay"
    else:
        state_mode = args.state_mode
    live_flag = True if (args.mode == "live" or state_mode == "live") else False
    note_extra = ""
    if args.mode == "replay":
        note_extra = f"（回放：{Path(args.replay_pcap).name}）"
    elif args.mode == "dir":
        note_extra = f"（本地目录：{Path(args.pcap_dir).name}）"
    work_dir = args.work_dir or str(Path("/tmp") / f"vm_multiclass_{campaign}")
    args.work_dir = work_dir

    initial_total = int(args.total_windows or (schedule.get("windows") if schedule else 0) or 0)
    state = make_state(state_mode, campaign, live_flag, initial_total, note_extra=note_extra)
    writer = StateWriter(args.state, state, remote=args.push_state_remote)

    print(f"loading model bundle {args.model} ...", flush=True)
    bundle = load_bundle(args.model)
    runner = MonitorRunner(args, bundle, schedule, state, writer)
    writer.publish("running")
    print(f"state -> {args.state}; campaign={campaign}; mode={args.mode}; total={initial_total}", flush=True)
    try:
        if args.mode == "replay":
            runner.run_replay()
        elif args.mode == "dir":
            runner.run_dir()
        else:
            runner.run_live()
        state["total_windows"] = len(state["windows"])
        writer.publish("completed")
        print(f"DONE status=completed windows={len(state['windows'])} state={args.state}", flush=True)
    except Exception as e:  # noqa: BLE001
        writer.publish("error", error=f"{type(e).__name__}: {e}")
        print(f"ERROR {type(e).__name__}: {e}", flush=True)
        raise


if __name__ == "__main__":
    main()
