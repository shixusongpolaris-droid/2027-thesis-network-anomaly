#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train and export the VM 4-class temporal heterogeneous GAT for live use.

This script deliberately imports the exact data loading, graph construction,
target-normal scaler and training routine from ``lab/vm_multiclass_gnn.py`` so
the live model is the same model as the offline full-label baseline:

    * training captures: c6, c7, c8 + victim2 .. victim7 (20 labeled files);
    * 199 windows / 58,303 flows, full labels;
    * target-normal standardization fit only on training normal flows;
    * seeds 42 / 2027 / 3407, 30 epochs, hidden=32, heads=4, lr=3e-3,
      weight_decay=1e-4, dropout=0.3, class weights sqrt-inverse frequency;
    * victim8 is NOT loaded here for training or scaling.

The checkpoint (default ``lab/live_multiclass_state.pt``) contains:
    - state_dicts for the 3 GAT seeds;
    - target-normal scaler stats (flow/host/service mu/sd, clip);
    - class list / class order;
    - model config and edge types / node types / in_dims;
    - feature provenance (76 flow + 23 temporal feature names, temporal
      standardization provenance, training files and counts);
    - CICIDS temporal TMU/TSD used by the live feature pipeline (the same
      statistics as ``lab/analyze_new_machine8.py`` derives from
      ``temporal_features.pkl`` + ``window_split_6class.csv`` +
      ``six_window_graphs.pt``);
    - self-check metrics on victim8 via the offline CSV path (sanity check
      only, not used in training/scaling) and per-window predictions.

Usage:
    .venv/bin/python lab/train_live_multiclass.py
    .venv/bin/python lab/train_live_multiclass.py --out lab/live_multiclass_state.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts"))

import vm_multiclass_gnn as vm  # noqa: E402
from _paths import EXPERIMENTS  # noqa: E402
from _lab_flow_columns import MODEL_FEATURES  # noqa: E402

LAB = Path(EXPERIMENTS) / "vm_lab"
DEFAULT_OUT = HERE / "live_multiclass_state.pt"
DEFAULT_OFFLINE_RESULTS = REPO / "results" / "vm_multiclass_gnn.json"
CLASSES = list(vm.CLASSES)
SEEDS = [42, 2027, 3407]
TCOLS = list(vm.TCOLS)


def load_cicids_temporal_stats() -> dict:
    """Reproduce analyze_new_machine8.py's CICIDS temporal mu/sd.

    Exactly the same steps as lab/analyze_new_machine8.py:
      T0 = temporal_features.pkl[TCOLS]; log1p on count/windows/extra_sum/streak;
      train_mask = flow rows of six_window_graphs.pt whose window split == train;
      mu/sd over T0[train_mask]; sd<1e-6 -> 1.
    """
    tf = pd.read_pickle(Path(EXPERIMENTS) / "window_graphs_7class" / "temporal_features.pkl")
    tcols_pkl = [c for c in tf.columns if c != "window"]
    if tcols_pkl != TCOLS:
        raise ValueError(f"TCOLS mismatch between temporal_features.pkl and vm_multiclass_gnn.py: {tcols_pkl} != {TCOLS}")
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
    return {
        "tcols": TCOLS,
        "log_cols": [TCOLS[i] for i in log_cols],
        "mu": mu,
        "sd": sd,
        "n_train_rows": int(train_mask.sum()),
        "provenance": {
            "source": "lab/analyze_new_machine8.py temporal feature pipeline",
            "temporal_features": str(Path(EXPERIMENTS) / "window_graphs_7class" / "temporal_features.pkl"),
            "split": str(Path(EXPERIMENTS) / "window_graphs_6class" / "window_split_6class.csv"),
            "graphs": str(Path(EXPERIMENTS) / "window_graphs_6class" / "six_window_graphs.pt"),
            "rule": "log1p(count/windows/extra_sum/streak); target CICIDS TMU/TSD from train rows; clip +-20 in monitor",
        },
    }


def load_train_data() -> tuple[list, vm.TargetNormalScaler, list, dict]:
    if any("victim8" in fname or "new_machine8" in fname for _, fname in vm.TRAIN_FILES):
        raise AssertionError("victim8 leaked into TRAIN_FILES")
    train_dfs = {}
    for cap, fname in vm.TRAIN_FILES:
        train_dfs[cap] = vm.load_capture(fname, cap)
    train_raw = []
    for cap, df in train_dfs.items():
        train_raw.extend(vm.build_graphs(df, cap))
    assert all(not str(g["capture"]).startswith("victim8") for g in train_raw)
    scaler = vm.TargetNormalScaler(train_raw, clip=8.0)
    graphs = [scaler.graph(g) for g in train_raw]
    y = np.concatenate([g["flow"].y.numpy() for g in graphs])
    counts = {CLASSES[c]: int(v) for c, v in enumerate(np.bincount(y, minlength=4))}
    stats = {
        "files": [
            {
                "capture": cap,
                "n_flows": int(len(df)),
                "n_windows": int(df["window_1min"].nunique()),
                "class_counts": {
                    CLASSES[c]: int(v) for c, v in enumerate(np.bincount(df["y"].to_numpy(), minlength=4))
                },
            }
            for cap, df in train_dfs.items()
        ],
        "n_files": len(train_dfs),
        "n_windows": len(graphs),
        "n_flows": int(len(y)),
        "class_counts": counts,
    }
    return graphs, scaler, y, stats


def load_victim8_offline():
    """Load victim8 test graphs exactly as vm_multiclass_gnn.py did (CSV path)."""
    test_dfs = {}
    for cap, fname in vm.TEST_FILES:
        test_dfs[cap] = vm.load_capture(fname, cap)
    raw = []
    for cap, df in test_dfs.items():
        raw.extend(vm.build_graphs(df, cap))
    return raw, test_dfs


def eval_victim8(models, scaler, raw_graphs, test_dfs, offline_json: Path | None) -> dict:
    graphs = [scaler.graph(g) for g in raw_graphs]
    probs = []
    with torch.no_grad():
        for m in models:
            m.eval()
            ps = []
            for g in graphs:
                ps.append(torch.softmax(m(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy())
            probs.append(np.concatenate(ps, axis=0))
    ens = np.mean(probs, axis=0)
    pred = ens.argmax(1)
    y = np.concatenate([g["flow"].y.numpy() for g in graphs])
    cap = np.concatenate([np.full(int(g["flow"].num_nodes), g.capture) for g in graphs])
    win = np.concatenate([np.full(int(g["flow"].num_nodes), g.window) for g in graphs])

    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3], zero_division=0)
    combined = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "per_class": {
            CLASSES[c]: {
                "precision": float(pr[i]),
                "recall": float(rc[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i, c in enumerate([0, 1, 2, 3])
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
    }
    # per-window attack-priority prediction, same rule as monitor/offline
    wrows = []
    off = 0
    for g in graphs:
        n = int(g["flow"].num_nodes)
        yt = y[off:off + n]
        pt = pred[off:off + n]
        t_counts = np.bincount(yt, minlength=4)
        p_counts = np.bincount(pt, minlength=4)
        t_type = int(np.bincount(yt[yt > 0], minlength=4).argmax()) if (yt > 0).any() else 0
        p_type = int(np.bincount(pt[pt > 0], minlength=4).argmax()) if (pt > 0).any() else 0
        wrows.append(
            {
                "capture": g.capture,
                "window": g.window,
                "n_flows": n,
                "pred_type": CLASSES[p_type],
                "true_window_type": CLASSES[t_type],
                "true_counts": {CLASSES[c]: int(t_counts[c]) for c in range(4)},
                "pred_counts": {CLASSES[c]: int(p_counts[c]) for c in range(4)},
                "alert": bool(p_type != 0),
            }
        )
        off += n
    offline_win_match = None
    offline_attack_windows = None
    if offline_json is not None and offline_json.exists():
        oj = json.loads(offline_json.read_text())
        off_rows = oj["models"]["full"]["models"]["gat_temporal_hetero"]["ensemble"]["window_level"]["rows"]
        off_map = {(r["capture"], r["window"]): r["pred_window_type"] for r in off_rows}
        live_map = {(r["capture"], r["window"]): r["pred_type"] for r in wrows}
        offline_win_match = all(off_map.get(k) == v for k, v in live_map.items()) and len(off_map) == len(live_map)
        offline_attack_windows = [
            {"window": r["window"], "pred_type": r["pred_window_type"], "true_type": r["true_window_type"]}
            for r in off_rows
            if r["capture"] == "victim8_attack"
        ]
    return {
        "combined": combined,
        "windows": wrows,
        "offline_window_predictions_match": offline_win_match,
        "offline_victim8_attack_windows": offline_attack_windows,
        "note": "self-check on offline CSVs; victim8 used for evaluation only, never training/scaling",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train/export 3-seed full-label VM 4-class GAT for live use")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--offline-results", default=str(DEFAULT_OFFLINE_RESULTS))
    ap.add_argument("--no-self-check", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t_all = time.time()
    print("loading training captures (c6-c8 + victim2-victim7) ...", flush=True)
    graphs, scaler, y_train, train_stats = load_train_data()
    print(f"train: {train_stats['n_files']} files, {train_stats['n_windows']} windows, {train_stats['n_flows']} flows", flush=True)
    print(f"train class counts: {train_stats['class_counts']}", flush=True)
    # Hard checks against the frozen offline baseline.
    assert train_stats["n_windows"] == 199, train_stats["n_windows"]
    assert train_stats["n_flows"] == 58303, train_stats["n_flows"]
    assert train_stats["class_counts"] == {"Normal": 13896, "Scan": 11876, "DoS/DDoS": 32327, "BruteForce": 204}, train_stats["class_counts"]

    cfg = {
        "hidden": args.hidden,
        "heads": args.heads,
        "dropout": args.dropout,
        "lr": args.lr,
        "wd": args.wd,
        "epochs": args.epochs,
    }
    label_mask = np.ones(len(y_train), dtype=bool)  # full-label
    state_dicts = []
    seed_seconds = []
    for seed in args.seeds:
        print(f"training GAT seed {seed} ...", flush=True)
        model, secs = vm.train_gat(graphs, label_mask, int(seed), cfg)
        model.eval()
        state_dicts.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        seed_seconds.append(float(secs))
        print(f"  seed {seed} done in {secs:.1f}s", flush=True)
    train_seconds = float(time.time() - t_all)

    print("loading CICIDS temporal standardization stats ...", flush=True)
    cicids_t = load_cicids_temporal_stats()

    self_check = None
    if not args.no_self_check:
        print("self-check on victim8 offline CSV path (evaluation only) ...", flush=True)
        raw_test, test_dfs = load_victim8_offline()
        models = []
        for sd in state_dicts:
            m = vm.TemporalHeteroGAT(graphs[0].edge_types, hidden=args.hidden, heads=args.heads, dropout=args.dropout, out=4)
            m.eval()
            # materialise lazy GATConv parameters before loading the trained state dict
            with torch.no_grad():
                m(graphs[0].x_dict, graphs[0].edge_index_dict)
            m.load_state_dict(sd)
            m.eval()
            models.append(m)
        self_check = eval_victim8(models, scaler, raw_test, test_dfs, Path(args.offline_results))
        c = self_check["combined"]
        print(
            f"  victim8 offline-path self-check: macro_f1={c['macro_f1']:.4f} acc={c['accuracy']:.4f}; "
            f"matches offline window preds={self_check['offline_window_predictions_match']}",
            flush=True,
        )
        for w in self_check["windows"]:
            if w["capture"] == "victim8_attack":
                print(f"    {w['window']} n={w['n_flows']:4d} pred={w['pred_type']:10s} true={w['true_window_type']}", flush=True)

    checkpoint = {
        "format": "vm_multiclass_live_state_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_name": "TemporalHeteroGAT",
        "classes": CLASSES,
        "edge_types": [list(et) for et in graphs[0].edge_types],
        "node_types": list(vm.NODE_TYPES),
        "in_dims": {
            "flow": int(graphs[0]["flow"].x.shape[1]),
            "host": int(graphs[0]["host"].x.shape[1]),
            "service": int(graphs[0]["service"].x.shape[1]),
        },
        "config": {
            "model": "2-layer HeteroConv/GATConv; hidden=32, heads=4 (layer1) / 1 (layer2), dropout=0.3, GAT dropout=0.2; aggr=sum; out=4",
            "training": cfg,
            "seeds": [int(s) for s in args.seeds],
            "label_budget": "full (all 58,303 training flows)",
            "class_weight": "sqrt-inverse frequency from labeled training flows, normalized mean 1",
            "optimizer": "Adam",
            "target_normal_clip": float(scaler.clip),
            "device": "cpu",
            "torch_threads": int(args.threads),
            "pytorch": torch.__version__,
            "torch_geometric": __import__("torch_geometric").__version__,
            "python": platform.python_version(),
        },
        "state_dicts": state_dicts,
        "scaler": {
            "flow_mu": scaler.stats["flow"][0].astype(np.float32),
            "flow_sd": scaler.stats["flow"][1].astype(np.float32),
            "host_mu": scaler.stats["host"][0].astype(np.float32),
            "host_sd": scaler.stats["host"][1].astype(np.float32),
            "svc_mu": scaler.stats["service"][0].astype(np.float32),
            "svc_sd": scaler.stats["service"][1].astype(np.float32),
            "clip": float(scaler.clip),
            "info": scaler.info,
        },
        "feature_provenance": {
            "flow_features_76": list(MODEL_FEATURES),
            "temporal_features_23": list(TCOLS),
            "flow_dim": 99,
            "normalization": "target-normal z-score: fit on training normal flows (y==0) / all-normal training windows; victim8 excluded; clip +-8",
            "temporal_pipeline": "live monitor recomputes 23 causal TCOLS exactly as lab/analyze_new_machine8.py: log1p on count/windows/extra_sum/streak, CICIDS TMU/TSD from temporal_features.pkl train rows, clip +-20; then target-normal z-score with saved scaler",
            "cicids_temporal_mu": cicids_t["mu"],
            "cicids_temporal_sd": cicids_t["sd"],
            "cicids_temporal_log_cols": cicids_t["log_cols"],
            "cicids_temporal_n_train_rows": cicids_t["n_train_rows"],
            "cicids_temporal_provenance": cicids_t["provenance"],
            "cicids_scaler_6class_note": "scaler_6class.npz is NOT applied to flow features for this model; the offline GAT uses target-normal scaler. The file is still used elsewhere by the capture analysis pipeline, unchanged.",
            "train_files": [f["capture"] for f in train_stats["files"]],
            "train_stats": train_stats,
            "victim8_used_in_training_or_scaler": False,
            "train_file_hashes_sha256": {
                cap: _sha256(LAB / fname) for cap, fname in vm.TRAIN_FILES
            },
        },
        "training_report": {
            "n_windows": train_stats["n_windows"],
            "n_flows": train_stats["n_flows"],
            "class_counts": train_stats["class_counts"],
            "seeds": [int(s) for s in args.seeds],
            "seed_train_seconds": seed_seconds,
            "total_seconds_with_self_check": float(time.time() - t_all),
            "label_mask_n_labeled": int(label_mask.sum()),
        },
        "self_check_victim8_offline_csv": self_check,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(out_path)
    size_mb = out_path.stat().st_size / 1e6
    print(f"saved {out_path} ({size_mb:.2f} MB)", flush=True)
    print(f"seeds: {args.seeds}; seed train seconds: {[round(s, 1) for s in seed_seconds]}; total {time.time() - t_all:.1f}s", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    main()
