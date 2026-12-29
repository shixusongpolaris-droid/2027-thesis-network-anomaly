#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Service-aware edge-level E-GraphSAGE on the VM four-class benchmark.

Protocol matches lab/vm_multiclass_gnn.py as closely as possible:
  * training captures c6/c7/c8 + victim2..victim7; victim8 never in training;
  * victim8 normal_ext + victim8 attack are the unseen test target;
  * 99-dim target-normal-scaled flow features = 76 CICFlowMeter + 23 causal
    temporal columns;
  * full / 1% attack-label budgets with normal flows always labeled and a
    per-class floor of 4 attack labels (same make_label_mask);
  * sqrt-inverse class weights (same class_weights) and 42/2027/3407 seeds.

Model: host:port flow-edge graph + service-aware port one-hot + edge residual
(E-GraphSAGE layers + classifier on [h_src, h_dst, edge_attr]). This is the
same edge-level innovation prototyped on CICIDS, now tested on VM four-class.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
import vm_multiclass_gnn as V  # noqa: E402
from repro_egraphsage_cicids_hostport import EGraphSAGEWithResidual, _service_relation  # noqa: E402

VM_LAB = REPO / "datasets/experiments/vm_lab"
LOAD_COLS = ["src_ip", "src_port", "dst_ip", "dst_port", "protocol", "window_1min", "y"] + V.MODEL_FEATURES + V.TCOLS
N_CLASSES = V.N_CLASSES
CLASSES = V.CLASSES


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_capture(fname: str, capture: str) -> pd.DataFrame:
    df = pd.read_csv(VM_LAB / fname, usecols=LOAD_COLS)
    df["window_1min"] = pd.to_datetime(df["window_1min"])
    df["y"] = df["y"].astype(int)
    return df


def build_window_graph(sub: pd.DataFrame, cap: str, win: str, scaler: V.TargetNormalScaler,
                       service_rel: bool = True, use_temporal: bool = True):
    sub = sub.reset_index(drop=True)
    raw = V.raw_flow_matrix(sub)
    mu, sd = scaler.stats["flow"]
    if not use_temporal:
        raw = raw[:, :len(V.MODEL_FEATURES)]
        mu, sd = mu[:len(V.MODEL_FEATURES)], sd[:len(V.MODEL_FEATURES)]
    x = np.clip((raw - mu) / sd, -scaler.clip, scaler.clip).astype(np.float32)
    if service_rel:
        rel = _service_relation(sub["dst_port"])
        x = np.concatenate([x, np.eye(6, dtype=np.float32)[rel]], axis=1)
    src = (sub["src_ip"].astype(str) + ":" + sub["src_port"].astype(str)).to_numpy()
    dst = (sub["dst_ip"].astype(str) + ":" + sub["dst_port"].astype(str)).to_numpy()
    nodes = pd.unique(np.concatenate([src, dst]))
    nmap = {v: i for i, v in enumerate(nodes)}
    si = np.array([nmap[v] for v in src], dtype=np.int64)
    di = np.array([nmap[v] for v in dst], dtype=np.int64)
    ei = np.concatenate([np.stack([si, di]), np.stack([di, si])], axis=1)
    ea = np.concatenate([x, x], axis=0)
    y = sub["y"].to_numpy(np.int64)
    yy = np.concatenate([y, y])
    return {"edge_index": torch.from_numpy(ei), "edge_attr": torch.from_numpy(ea), "y": torch.from_numpy(yy),
            "n_nodes": len(nodes), "n_flows": len(sub), "window": win, "capture": cap}


def _train(model, graphs, masks, epochs, lr, wd, seed, feat_dim: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    y_all = np.concatenate([g["y"].numpy() for g in graphs])
    # mirror masks to match mirrored edges
    full_mask = np.concatenate([np.concatenate([m, m]) for m in masks])
    cw, _ = V.class_weights(y_all[full_mask])
    criterion = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    n = len(graphs)
    for ep in range(epochs):
        model.train()
        for i in rng.permutation(n):
            m = masks[i]
            if not bool(m.any()):
                continue
            g = graphs[i]
            # mask is over original flow edges; duplicate for mirrored edges
            mt = torch.from_numpy(np.concatenate([m, m]))
            opt.zero_grad()
            logits = model(torch.ones(g["n_nodes"], feat_dim), g["edge_index"], g["edge_attr"])
            loss = criterion(logits[mt], g["y"][mt])
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, graphs, feat_dim: int):
    model.eval()
    probs, ys, caps, wins = [], [], [], []
    for g in graphs:
        logits = model(torch.ones(g["n_nodes"], feat_dim), g["edge_index"], g["edge_attr"])
        p = torch.softmax(logits, dim=1).numpy()
        probs.append(p)
        ys.append(g["y"].numpy())
        caps.append(np.full(len(g["y"]), g["capture"]))
        wins.append(np.full(len(g["y"]), g["window"]))
    return np.concatenate(probs), np.concatenate(ys), np.concatenate(caps), np.concatenate(wins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", nargs="+", default=["full", "1%"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 2027, 3407])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--mask-seed", type=int, default=12345)
    ap.add_argument("--no-temporal", action="store_true", help="use 76 flow features only (no 23 temporal); still service-aware + residual")
    ap.add_argument("--out", default=str(REPO / "results/innov_service_edge_vm.json"))
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(max(1, min(15, torch.get_num_threads())))

    # Load training and test captures; build raw graphs only for the target-normal scaler.
    train_dfs, test_dfs = {}, {}
    raw_graphs = []
    for cap, fname in V.TRAIN_FILES:
        df = load_capture(fname, cap)
        train_dfs[cap] = df
        for win, sub in df.groupby("window_1min", sort=True):
            raw_graphs.append(V.build_raw_graph(sub, win.strftime("%Y-%m-%d %H:%M"), cap))
    for cap, fname in V.TEST_FILES:
        test_dfs[cap] = load_capture(fname, cap)
    scaler = V.TargetNormalScaler(raw_graphs)
    _log(f"train captures={len(train_dfs)} test captures={len(test_dfs)}; scaler fit on train normal flows")

    # Build edge graphs in a deterministic order (capture order, chronological windows).
    train_graphs = []
    for cap, _ in V.TRAIN_FILES:
        df = train_dfs[cap]
        for win, sub in df.groupby("window_1min", sort=True):
            train_graphs.append(build_window_graph(sub, cap, win.strftime("%Y-%m-%d %H:%M"), scaler, True, not args.no_temporal))
    test_graphs = []
    for cap, _ in V.TEST_FILES:
        df = test_dfs[cap]
        for win, sub in df.groupby("window_1min", sort=True):
            test_graphs.append(build_window_graph(sub, cap, win.strftime("%Y-%m-%d %H:%M"), scaler, True, not args.no_temporal))
    y_all = np.concatenate([g["y"].numpy()[::2] for g in train_graphs])  # un-mirrored flow labels, same order
    _log(f"train windows={len(train_graphs)} flows={len(y_all)} test windows={len(test_graphs)}")
    _log(f"train class counts={np.bincount(y_all, minlength=N_CLASSES).tolist()}")
    _log(f"train nodes min/median/max={np.percentile([g['n_nodes'] for g in train_graphs], [0,50,100]).astype(int).tolist()}; "
         f"edges total={sum(g['edge_index'].shape[1] for g in train_graphs)}")

    # masks over original (un-mirrored) flow labels
    budget_masks = {}
    for b in args.budgets:
        frac = 1.0 if b == "full" else float(b.rstrip("%")) / 100.0
        budget_masks[b] = V.make_label_mask(y_all, frac, args.mask_seed)
    out = {"config": vars(args), "data": {"train_windows": len(train_graphs), "train_flows": int(len(y_all)),
                                          "train_class_counts": np.bincount(y_all, minlength=N_CLASSES).tolist(),
                                          "test_windows": len(test_graphs)}, "budgets": {}, "runtime_seconds": None}
    for b in args.budgets:
        _log(f"===== budget {b} =====")
        out["budgets"][b] = {"seeds": [], "summary": {}}
        for seed in args.seeds:
            masks = []
            off = 0
            for g in train_graphs:
                n = g["n_flows"]
                masks.append(budget_masks[b][off:off + n])
                off += n
            feat_dim = int(train_graphs[0]["edge_attr"].shape[1])
            model = EGraphSAGEWithResidual(feat_dim, args.hidden, N_CLASSES, args.dropout)
            _train(model, train_graphs, masks, args.epochs, args.lr, args.wd, seed, feat_dim)
            probs, ys, caps, wins = predict(model, test_graphs, feat_dim)
            metrics = V.evaluate_all(ys, probs, caps, wins)
            out["budgets"][b]["seeds"].append({"seed": seed, "metrics": metrics})
            fl = metrics["flow_level"]["combined"]
            _log(f"budget {b} seed {seed}: macroF1={fl['macro_f1']:.4f} acc={fl['accuracy']:.4f} "
                 f"BruteRecall={fl['per_class']['BruteForce']['recall']:.4f} "
                 f"windowAcc={metrics['window_level']['attack_priority']['overall']['accuracy']:.4f}")
        compat = []
        for s in out["budgets"][b]["seeds"]:
            m = s["metrics"]
            compat.append({
                "flow_level_combined": m["flow_level"]["combined"],
                "window_level_attack_priority": {"accuracy": m["window_level"]["attack_priority"]["overall"]["accuracy"]},
                "window_level_majority": {"accuracy": m["window_level"]["majority_all_flows"]["overall"]["accuracy"]},
            })
        out["budgets"][b]["summary"] = V.summarize_seed_metrics(compat)
    out["runtime_seconds"] = float(time.time() - t0)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"saved {args.out} ({out['runtime_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
