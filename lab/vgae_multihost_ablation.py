#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-host "break the simple baseline" ablation for normal-only VGAE.

Target: victim6 multi-host benign baseline (`new_machine6_normal_ext`, 30 min; benign
source hosts normal4/6/7/8 + lab-attacker .3; benign .3 sends only HTTP/iperf) and
ONLY the `new_machine6_multi_attack` campaign (hping3 from .3; old single-host
`new_machine6_attack` / `new_machine6_attack_ext` campaigns are deliberately ignored).

Protocol (same as docs/68 §8/§9):
  - 20 chronological train normal windows / 10 calibration normal windows;
  - first window of the attack campaign skipped as warm-up; no n-rule in the VGAE;
  - threshold = max(calibration graph scores) per seed; strict >;
  - 3 seeds (42/2027/3407), 200 epochs, target-only (no CICIDS pretrain);
  - victim6 is used as the new multi-host test; no tuning beyond the frozen configs.

Graph modes:
  - full_hetero : flow+host+service, 4 canonical relations (original weights)
  - homogeneous : all nodes collapsed to one type (host/service zero-padded to 99),
                  all canonical edges to one `edge` type
  - no_service  : remove service nodes / flow->service edges; zero host service-count cols
  - no_host     : remove host nodes / flow->host / host->host edges; keep flow->service

Simple baselines (same max(cal) threshold rule):
  n, n_hosts, n_src_hosts, n_new_src_hosts, n_services, port22_flows, port22_share.
  `n_new_src_hosts` counts source hosts in the window not seen as a source in any TRAIN
  normal window; `n_new_src_hosts_allnormal` uses train+cal normal sources as reference.
  IPs are used ONLY for these evaluation baselines, never as model features.

Usage:
  .venv/bin/python lab/vgae_multihost_ablation.py --epochs 2 --seeds 42 \
      --victim victim4 --normal-tag new_machine4_normal_ext \
      --campaigns new_machine4_attack --out /tmp/mh_smoke.json   # code smoke only
  .venv/bin/python lab/vgae_multihost_ablation.py \
      --out results/vgae_multihost_ablation.json                 # victim6 real run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
import vgae_anomaly_proto as vp  # noqa: E402
from vgae_ablation_hetero import MODES, convert_graph, score_graph, train_generic  # noqa: E402

torch.set_num_threads(4)
SEEDS = [42, 2027, 3407]
EPOCHS = 200

FULL_HETERO_CFG = {
    "node_types": ["flow", "host", "service"],
    "in_dims": {"flow": 99, "host": 8, "service": 2},
    "relations": [
        ("flow_from_host", "flow", "host", 0.15),
        ("flow_to_host", "flow", "host", 0.15),
        ("flow_uses", "flow", "service", 0.50),
        ("host_talks_to", "host", "host", 0.20),
    ],
    "feature_weights": {"flow": 1.0, "host": 0.25, "service": 0.25},
    "description": "full hetero: flow+host+service; 4 canonical relations with original weights (0.15/0.15/0.50/0.20).",
}
MODE_CFGS = {"full_hetero": FULL_HETERO_CFG, **MODES}


# ---------------------------------------------------------------------------
# Data loading (explicit campaign list; no auto-discovery of old victim6 campaigns)
# ---------------------------------------------------------------------------
def load_data(victim: str, normal_tag: str, campaigns: List[str], min_flows: int = 20) -> dict:
    norm_wins = vp.load_windows(normal_tag)
    norm_keys_all = sorted(norm_wins)
    dropped = [k for k in norm_keys_all if len(norm_wins[k]) < min_flows]
    norm_keys = [k for k in norm_keys_all if k not in set(dropped)]
    if len(norm_keys) < 24:
        raise RuntimeError(f"{normal_tag}: only {len(norm_keys)} normal windows after min-flow filter; predictions may not be ready")
    span_min = (pd.Timestamp(norm_keys[-1]) - pd.Timestamp(norm_keys[0])).total_seconds() / 60.0
    total_flows = int(sum(len(norm_wins[k]) for k in norm_keys))
    if span_min < 20 or total_flows < 300:
        raise RuntimeError(f"{normal_tag}: partial normal data (windows={len(norm_keys)}, span={span_min:.1f}, flows={total_flows})")
    train_keys, cal_keys, split_meta = vp.split_normal_windows(norm_keys, 20, 10)
    split_meta.update({"n_normal_windows_raw": len(norm_keys_all), "min_normal_flows_filter": min_flows, "dropped_low_flow_windows": [(k, int(len(norm_wins[k]))) for k in dropped], "span_min": round(span_min, 2), "total_flows": total_flows})

    camp_wins = {}
    for camp in campaigns:
        p = vp.LAB / f"{camp}_predictions.csv"
        if not p.exists():
            raise FileNotFoundError(f"attack campaign predictions not found: {p}")
        camp_wins[camp] = vp.load_windows(camp)

    raw_norm = {k: vp.build_raw_graph(norm_wins[k], k) for k in norm_keys}
    scaler = vp.FeatureScaler([raw_norm[k] for k in train_keys])
    norm_graphs = {k: scaler.transform_graph(raw_norm[k]) for k in norm_keys}
    camp_windows, camp_graphs = {}, {}
    for camp in campaigns:
        wins = camp_wins[camp]
        ks = sorted(wins)
        raw_c = {k: vp.build_raw_graph(wins[k], k) for k in ks}
        camp_windows[camp] = ks
        camp_graphs[camp] = {k: scaler.transform_graph(raw_c[k]) for k in ks}
    return {
        "victim": victim,
        "normal_tag": normal_tag,
        "campaigns": campaigns,
        "train_keys": train_keys,
        "cal_keys": cal_keys,
        "split_meta": split_meta,
        "norm_wins": norm_wins,
        "camp_wins": camp_wins,
        "norm_graphs": norm_graphs,
        "camp_graphs": camp_graphs,
        "camp_windows": camp_windows,
    }


# ---------------------------------------------------------------------------
# Simple graph-statistic baselines (max(cal) threshold, strict >)
# ---------------------------------------------------------------------------
BASELINE_STATS = [
    "n",
    "n_hosts",
    "n_src_hosts",
    "n_new_src_hosts",
    "n_new_src_hosts_allnormal",
    "n_new_hosts",
    "n_services",
    "port22_flows",
    "port22_share",
]


def window_stats(df: pd.DataFrame, train_src: set, train_hosts: set, allnorm_src: set) -> dict:
    df = df.reset_index(drop=True)
    src = df["src_ip"].astype(str)
    dst = df["dst_ip"].astype(str)
    src_set, dst_set = set(src), set(dst)
    hosts = src_set | dst_set
    services = set(zip(df["dst_port"].astype("int64"), df["protocol"].astype("int64")))
    n = int(len(df))
    port22 = int((df["dst_port"].astype("int64") == 22).sum())
    return {
        "n": n,
        "n_hosts": len(hosts),
        "n_src_hosts": len(src_set),
        "n_new_src_hosts": len(src_set - train_src),
        "n_new_src_hosts_allnormal": len(src_set - allnorm_src),
        "n_new_hosts": len(hosts - train_hosts),
        "n_services": len(services),
        "port22_flows": port22,
        "port22_share": (port22 / n) if n else 0.0,
    }


def compute_baselines(data: dict) -> dict:
    norm_wins, camp_wins = data["norm_wins"], data["camp_wins"]
    train_dfs = [norm_wins[k] for k in data["train_keys"]]
    cal_dfs = [norm_wins[k] for k in data["cal_keys"]]
    train_src = set().union(*[set(d["src_ip"].astype(str)) for d in train_dfs])
    train_hosts = set().union(*[set(d["src_ip"].astype(str)) | set(d["dst_ip"].astype(str)) for d in train_dfs])
    allnorm_src = train_src | set().union(*[set(d["src_ip"].astype(str)) for d in cal_dfs])
    cal_stats = [window_stats(d, train_src, train_hosts, allnorm_src) for d in cal_dfs]
    out = {
        "reference_sets": {
            "train_source_hosts": sorted(train_src),
            "train_all_hosts": sorted(train_hosts),
            "train_plus_cal_source_hosts": sorted(allnorm_src),
            "note": "IPs are used only for evaluation baselines, never as model features.",
        },
        "threshold_rule": "max over the 10 calibration normal windows for each statistic; alert = stat > threshold (strict)",
        "rules": {},
    }
    rows_all = []
    for camp in data["campaigns"]:
        for ci, k in enumerate(data["camp_windows"][camp]):
            df = camp_wins[camp][k]
            st = window_stats(df, train_src, train_hosts, allnorm_src)
            g = data["camp_graphs"][camp][k]
            rows_all.append({"campaign": camp, "campaign_window_i": ci, "window": k, "time": g["time"], "attack": g["has_attack"], "attack_types": g["attack_types"], "warmup_skipped": ci == 0, **st})
    for stat in BASELINE_STATS:
        thr = float(max(s[stat] for s in cal_stats))
        cal_vals = [round(float(s[stat]), 6) for s in cal_stats]
        rows = []
        for r in rows_all:
            val = float(r[stat])
            rows.append({**r, "value": round(val, 6), "threshold": round(thr, 6), "margin": round(val - thr, 6), "alert": bool(val > thr)})
        eval_rows = [r for r in rows if not r["warmup_skipped"]]
        counts = vp.counts_by_campaign(eval_rows, "alert")
        recall = vp.recall_by_attack_type(eval_rows, "alert")
        out["rules"][stat] = {
            "threshold": round(thr, 6),
            "cal_values": cal_vals,
            "cal_max": round(thr, 6),
            "counts_by_campaign": counts,
            "pooled": counts["pooled"],
            "recall_by_type": recall,
            "rows": rows,
            "warmup_rows": [{k: r[k] for k in ("campaign", "window", "time", "value", "threshold", "margin", "alert", "attack")} for r in rows if r["warmup_skipped"]],
        }
    return out


# ---------------------------------------------------------------------------
# Generic model modes
# ---------------------------------------------------------------------------
def _mode_graph(g: dict, mode: str) -> dict:
    return g if mode == "full_hetero" else convert_graph(g, mode)


def run_mode(data: dict, mode: str, seeds: List[int], epochs: int) -> dict:
    cfg = MODE_CFGS[mode]
    train_graphs = [_mode_graph(data["norm_graphs"][k], mode) for k in data["train_keys"]]
    cal_graphs = [_mode_graph(data["norm_graphs"][k], mode) for k in data["cal_keys"]]
    camp_graphs = {camp: {k: _mode_graph(g, mode) for k, g in kd.items()} for camp, kd in data["camp_graphs"].items()}
    t0 = time.time()
    per_seed = []
    for seed in seeds:
        model, hist = train_generic(train_graphs, cfg, seed, epochs=epochs)
        cal_scores = [score_graph(model, g, cfg) for g in cal_graphs]
        threshold = float(max(s["struct"] for s in cal_scores))
        atk_scores = {(camp, k): score_graph(model, g, cfg) for camp, kd in camp_graphs.items() for k, g in kd.items()}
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
        warmup.append(
            {
                "campaign": r["campaign"],
                "window": r["window"],
                "time": r["time"],
                "n": r["n"],
                "attack": r["attack"],
                "struct_votes": int(r.get("votes_struct", 0)),
                "alert_struct_majority": bool(r["alert_struct"]),
                "per_seed": [{"seed": s["seed"], "struct": next(x["struct"] for x in s["rows"] if x["campaign"] == r["campaign"] and x["window"] == r["window"]), "alert": next(x["alert_struct"] for x in s["rows"] if x["campaign"] == r["campaign"] and x["window"] == r["window"])} for s in per_seed],
            }
        )
    return {
        "mode": mode,
        "description": cfg["description"],
        "config": {
            "node_types": cfg["node_types"],
            "in_dims": cfg["in_dims"],
            "relations": [{"name": n, "src": s, "dst": d, "struct_weight": w} for n, s, d, w in cfg["relations"]],
            "feature_weights": cfg["feature_weights"],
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
            "neg_k_score": 2,
            "threshold_rule": "max(cal graph structure scores) per seed; raw score, 0 cal alerts by construction",
            "warmup": "first window of each campaign skipped",
            "no_n_rule": True,
            "no_raw_ip_feature": True,
            "no_service_host_feature_leak_guard": "host n_out_services/n_in_services zeroed" if mode == "no_service" else None,
            "homogeneous_padding": "host(8), service(2) zero-padded to 99" if mode == "homogeneous" else None,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--victim", default="victim6")
    ap.add_argument("--normal-tag", default="new_machine6_normal_ext")
    ap.add_argument("--campaigns", nargs="+", default=["new_machine6_multi_attack"])
    ap.add_argument("--ignored-campaigns", nargs="+", default=["new_machine6_attack", "new_machine6_attack_ext"])
    ap.add_argument("--modes", nargs="+", default=["full_hetero", "homogeneous", "no_service", "no_host"], choices=list(MODE_CFGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--min-normal-flows", type=int, default=20, help="drop normal windows below this flow count before 20/10 split (victim6: 60 drops only the 15:59 partial window)")
    ap.add_argument("--out", default="results/vgae_multihost_ablation.json")
    args = ap.parse_args()
    t0 = time.time()
    data = load_data(args.victim, args.normal_tag, args.campaigns, min_flows=args.min_normal_flows)
    print(f"loaded {args.victim}: normal={data['normal_tag']} train={len(data['train_keys'])} cal={len(data['cal_keys'])} campaigns={data['campaigns']}", flush=True)
    print(f"split: train {data['train_keys'][0]}..{data['train_keys'][-1]} | cal {data['cal_keys'][0]}..{data['cal_keys'][-1]}", flush=True)
    for camp in data["campaigns"]:
        print(f"  campaign {camp}: {[(k, len(data['camp_wins'][camp][k]), int((data['camp_wins'][camp][k]['y'] != 0).sum())) for k in data['camp_windows'][camp]]}", flush=True)
    baselines = compute_baselines(data)
    print("baselines:", {k: v["pooled"] for k, v in baselines["rules"].items()}, flush=True)
    modes = {}
    for mode in args.modes:
        print(f"running mode {mode} ...", flush=True)
        mres = run_mode(data, mode, args.seeds, args.epochs)
        modes[mode] = mres
        print(f"  {mode}: pooled={mres['majority']['counts_by_campaign']['pooled']}; per-seed={[s['counts_by_campaign']['pooled'] for s in mres['per_seed']]}; recall={ {k: v['recall'] for k, v in mres['majority']['recall_by_type'].items()} }; warmup={[(w['campaign'], w['time'], w['struct_votes']) for w in mres['warmup']]}", flush=True)
    summary = {
        "modes": {
            m: {
                "pooled": modes[m]["majority"]["counts_by_campaign"]["pooled"],
                "per_seed": [s["counts_by_campaign"]["pooled"] for s in modes[m]["per_seed"]],
                "recall_by_type": {k: v["recall"] for k, v in modes[m]["majority"]["recall_by_type"].items()},
                "auc": modes[m]["majority"]["auc_3seed_mean"],
                "warmup": [(w["campaign"], w["time"], w["struct_votes"], w["alert_struct_majority"]) for w in modes[m]["warmup"]],
                "thresholds": [s["threshold"] for s in modes[m]["per_seed"]],
            }
            for m in modes
        },
        "baselines": {
            k: {"pooled": v["pooled"], "recall_by_type": {t: x["recall"] for t, x in v["recall_by_type"].items()}, "threshold": v["threshold"], "cal_values": v["cal_values"]}
            for k, v in baselines["rules"].items()
        },
        "reference_sets": baselines["reference_sets"],
    }
    out = {
        "meta": {
            "script": "lab/vgae_multihost_ablation.py",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "victim": args.victim,
            "protocol": "ext-30min: 20 train / 10 cal chronological; first window of the attack campaign skipped; threshold=max(cal); no n-rule in VGAE; 3 seeds; target-only (no CICIDS pretrain)",
            "normal_tag": args.normal_tag,
            "campaigns": args.campaigns,
            "ignored_campaigns": args.ignored_campaigns,
            "ignored_note": "old single-host-normal victim6 campaigns are not loaded; only the explicit multi-host campaign is used",
            "modes": args.modes,
            "seeds": args.seeds,
            "epochs": args.epochs,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "proto_sha256": hashlib.sha256((REPO / "lab" / "vgae_anomaly_proto.py").read_bytes()).hexdigest(),
            "ablation_sha256": hashlib.sha256((REPO / "lab" / "vgae_ablation_hetero.py").read_bytes()).hexdigest(),
        },
        "victim": args.victim,
        "split": data["split_meta"],
        "campaign_windows": data["camp_windows"],
        "train_windows": data["train_keys"],
        "cal_windows": data["cal_keys"],
        "reference_sets": baselines["reference_sets"],
        "baselines": baselines["rules"],
        "modes": modes,
        "summary": summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\nsaved", args.out, flush=True)
    print("elapsed", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
