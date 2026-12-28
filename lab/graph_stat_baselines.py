#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple graph-statistic baselines for the normal-only anomaly detection pilot.

Independent of the VGAE prototype.  Uses the existing 10-minute victim4/victim7
window protocol from docs/64/67/68:

- normal capture: 11 one-minute windows; first 7 train, last 4 calibration;
- attack capture: first window skipped as warm-up; every remaining window is
  evaluated, including the normal padding windows before/after the attacks;
- attack labels are used ONLY to score the evaluation windows.  They never
  enter a statistic, a threshold, or the normal profile;
- each statistic is a scalar window-level graph statistic (flow count, host /
  service counts, degree/share, port-22 share, entropy, ...);
- threshold rules: max(calibration values) or 99th percentile of calibration
  values; alert is strict ``>`` (upper-tail) or ``> hi or < lo`` (two-sided,
  only for the concentration/entropy diagnostics);
- 10-minute data are read from ``datasets/experiments/vm_lab``; this script
  never touches VMs and never reads the 30-minute extension captures.

Run:
    .venv/bin/python lab/graph_stat_baselines.py
    .venv/bin/python lab/graph_stat_baselines.py --out results/graph_stat_baselines.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from _paths import EXPERIMENTS  # noqa: E402

LAB = Path(EXPERIMENTS) / "vm_lab"
TRAIN_WINDOWS = 7
CAL_WINDOWS = 4
WARMUP_FIRST = True

VICTIMS = {
    "victim4": {"normal": "new_machine4_normal", "attack": "new_machine4_attack", "ae_key": "new_machine4"},
    "victim7": {"normal": "new_machine7_normal", "attack": "new_machine7_attack", "ae_key": "new_machine7"},
}

# y value -> attack type name in the VM predictions CSVs.
TYPE_NAMES = {1: "Scan", 2: "DoS/DDoS", 3: "BruteForce"}
ATTACK_TYPES = ["Scan", "BruteForce", "DoS/DDoS"]

# Statistics reported as upper-tail anomalies.  All are computed from the flow
# table only (IPs are topology, never numeric model features).
STATS = [
    "n",
    "n_src_hosts",
    "n_dst_hosts",
    "n_hosts",
    "n_services",
    "n_host_pairs",
    "n_new_src_hosts",
    "n_new_hosts",
    "n_new_services",
    "max_service_degree",
    "max_service_share",
    "port22_count",
    "port22_share",
    "host_entropy",
    "service_entropy",
]
# Extreme-low values are also meaningful for concentration/entropy statistics
# (e.g. DoS concentrates on one service; Scan spreads over many).  Evaluated as
# a separate diagnostic, not as a replacement for the upper-tail table.
TWO_SIDED_STATS = ["max_service_degree", "max_service_share", "host_entropy", "service_entropy"]

STAT_DEFINITIONS = {
    "n": "number of flows in the 1-min window",
    "n_src_hosts": "number of unique source IPs",
    "n_dst_hosts": "number of unique destination IPs",
    "n_hosts": "number of unique hosts (source union destination)",
    "n_services": "number of unique services (dst_port|protocol)",
    "n_host_pairs": "number of unique directed (src host, dst host) pairs",
    "n_new_src_hosts": "source IPs not seen in the 7 training-normal windows (normal profile only)",
    "n_new_hosts": "hosts not seen in the 7 training-normal windows (normal profile only)",
    "n_new_services": "services not seen in the 7 training-normal windows (normal profile only)",
    "max_service_degree": "maximum number of flows using one service",
    "max_service_share": "max_service_degree / n",
    "port22_count": "number of flows with dst_port == 22",
    "port22_share": "port22_count / n",
    "host_entropy": "Shannon entropy (nats) of the host degree distribution, counting src and dst endpoints of each flow",
    "service_entropy": "Shannon entropy (nats) of the service degree distribution",
}


def _entropy(counts: Iterable[float]) -> float:
    arr = np.asarray(list(counts), dtype=np.float64)
    arr = arr[arr > 0]
    if arr.size == 0:
        return 0.0
    p = arr / arr.sum()
    return float(-(p * np.log(p)).sum())


def _service_key(df: pd.DataFrame) -> np.ndarray:
    return (df["dst_port"].astype("int64").astype(str) + "|" + df["protocol"].astype(str)).to_numpy()


def normal_profile(df: pd.DataFrame, train_keys: List[pd.Timestamp]) -> Dict[str, object]:
    """Normal host/service sets from training-normal windows only (no labels used)."""
    sub = df[df["window_1min"].isin(train_keys)]
    src = sub["src_ip"].astype(str).to_numpy()
    dst = sub["dst_ip"].astype(str).to_numpy()
    svc = _service_key(sub)
    return {
        "hosts": sorted(set(src) | set(dst)),
        "services": sorted(set(svc)),
        "n_train_flows": int(len(sub)),
        "n_train_windows": int(len(train_keys)),
    }


def compute_stats(sub: pd.DataFrame, profile: Dict[str, object]) -> Dict[str, float]:
    sub = sub.reset_index(drop=True)
    n = int(len(sub))
    if n == 0:
        raise ValueError("empty window")
    src = sub["src_ip"].astype(str).to_numpy()
    dst = sub["dst_ip"].astype(str).to_numpy()
    svc = _service_key(sub)
    ports = sub["dst_port"].astype("int64").to_numpy()

    host_counts = pd.Series(np.concatenate([src, dst])).value_counts().to_numpy()
    svc_counts = pd.Series(svc).value_counts().to_numpy()
    src_counts = pd.Series(src).value_counts().to_numpy()
    dst_counts = pd.Series(dst).value_counts().to_numpy()

    seen_hosts = set(profile["hosts"])
    seen_svcs = set(profile["services"])
    src_set, dst_set, svc_set = set(src), set(dst), set(svc)

    return {
        "n": n,
        "n_src_hosts": len(src_set),
        "n_dst_hosts": len(dst_set),
        "n_hosts": len(src_set | dst_set),
        "n_services": len(svc_set),
        "n_host_pairs": len(set(zip(src, dst))),
        "n_new_src_hosts": len(src_set - seen_hosts),
        "n_new_hosts": len((src_set | dst_set) - seen_hosts),
        "n_new_services": len(svc_set - seen_svcs),
        "max_service_degree": int(svc_counts.max()),
        "max_service_share": float(svc_counts.max() / n),
        "port22_count": int((ports == 22).sum()),
        "port22_share": float((ports == 22).mean()),
        "host_entropy": _entropy(host_counts),
        "service_entropy": _entropy(svc_counts),
        # kept internally for diagnostics / sanity checks; not primary table columns
        "_n_src_distinct": int(src_counts.size),
        "_n_dst_distinct": int(dst_counts.size),
    }


def thresholds(cal_values: List[float], direction: str, rule: str) -> Dict[str, float]:
    arr = np.asarray(cal_values, dtype=np.float64)
    if direction == "upper":
        if rule == "max_cal":
            return {"threshold": float(arr.max())}
        if rule == "q99_cal":
            return {"threshold": float(np.quantile(arr, 0.99))}
    elif direction == "two_sided":
        if rule == "max_cal":
            return {"threshold_lo": float(arr.min()), "threshold_hi": float(arr.max())}
        if rule == "q99_cal":
            return {"threshold_lo": float(np.quantile(arr, 0.01)), "threshold_hi": float(np.quantile(arr, 0.99))}
    raise ValueError((direction, rule))


def alert_value(value: float, thr: Dict[str, float], direction: str) -> bool:
    if direction == "upper":
        return bool(value > thr["threshold"])
    return bool(value > thr["threshold_hi"] or value < thr["threshold_lo"])


def _empty_counts() -> Dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def evaluate_rule(rows: List[dict], stat: str, thr: Dict[str, float], direction: str) -> Dict[str, object]:
    counts = _empty_counts()
    per_attack = {t: {"detected": 0, "total": 0} for t in ATTACK_TYPES}
    out_rows = []
    for r in rows:
        value = float(r[stat])
        alert = alert_value(value, thr, direction)
        y = bool(r["attack"])
        if alert and y:
            counts["tp"] += 1
        elif alert and not y:
            counts["fp"] += 1
        elif (not alert) and y:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
        for t in r["attack_types"]:
            per_attack[t]["total"] += 1
            per_attack[t]["detected"] += int(alert)
        row = {
            "window": r["window"],
            "time": r["time"],
            "n": r["n"],
            "attack": y,
            "attack_types": r["attack_types"],
            "value": round(value, 6),
            "alert": alert,
        }
        row.update({k: round(v, 8) for k, v in thr.items()})
        out_rows.append(row)
    recall = {
        t: (round(per_attack[t]["detected"] / per_attack[t]["total"], 6) if per_attack[t]["total"] else None)
        for t in ATTACK_TYPES
    }
    return {
        "thresholds": {k: round(v, 8) for k, v in thr.items()},
        "counts": counts,
        "per_attack_recall": recall,
        "per_attack": per_attack,
        "rows": out_rows,
    }


def find_reference(victim: str, cache: Dict[str, object]) -> Dict[str, object]:
    """Load AE v2.1 and VGAE structure-only references when available; else docs constants."""
    out: Dict[str, object] = {}
    # AE v2.1 (frozen official result): results/anomaly_v21_freeze.json
    try:
        if "ae" not in cache:
            cache["ae"] = json.loads((REPO / "results" / "anomaly_v21_freeze.json").read_text())
        ae = cache["ae"]["datasets"][VICTIMS[victim]["ae_key"]]
        out["ae_v21"] = {
            "source": "results/anomaly_v21_freeze.json (docs/64)",
            "counts": {k: int(ae[k]) for k in ("tp", "fp", "fn", "tn")},
        }
    except Exception as exc:  # pragma: no cover - only if results file moves
        out["ae_v21"] = {
            "source": "docs/64 (hardcoded fallback)",
            "counts": ({"tp": 3, "fp": 0, "fn": 0, "tn": 2} if victim == "victim4" else {"tp": 3, "fp": 0, "fn": 0, "tn": 1}),
            "load_error": repr(exc),
        }
    # VGAE structure-only (docs/68): results/vgae_anomaly_proto.json
    try:
        if "vgae" not in cache:
            cache["vgae"] = json.loads((REPO / "results" / "vgae_anomaly_proto.json").read_text())
        vg = cache["vgae"][victim]
        per_seed = [s["counts"]["struct"] for s in vg.get("per_seed", [])]
        warm = vg.get("warmup_rows", [])
        warm_alert = int(sum(bool(w.get("alert_struct")) for w in warm)) if warm else None
        out["vgae_struct_only"] = {
            "source": "results/vgae_anomaly_proto.json / docs/68",
            "counts": {k: int(vg["majority"]["counts"]["struct"][k]) for k in ("tp", "fp", "fn", "tn")},
            "per_seed_counts": per_seed,
            "warmup_alerts": warm_alert,
            "warmup_seeds": len(warm) if warm else None,
        }
    except Exception as exc:  # pragma: no cover
        out["vgae_struct_only"] = {
            "source": "docs/68 (hardcoded fallback)",
            "counts": ({"tp": 3, "fp": 0, "fn": 0, "tn": 2} if victim == "victim4" else {"tp": 3, "fp": 0, "fn": 0, "tn": 1}),
            "load_error": repr(exc),
        }
    return out


def run_victim(name: str, cache: Dict[str, object]) -> Dict[str, object]:
    cfg = VICTIMS[name]
    normal_df = pd.read_csv(LAB / f"{cfg['normal']}_predictions.csv")
    attack_df = pd.read_csv(LAB / f"{cfg['attack']}_predictions.csv")
    for df in (normal_df, attack_df):
        df["window_1min"] = pd.to_datetime(df["window_1min"])

    normal_keys = sorted(normal_df["window_1min"].unique())
    attack_keys = sorted(attack_df["window_1min"].unique())
    if len(normal_keys) != TRAIN_WINDOWS + CAL_WINDOWS:
        raise ValueError(f"{name}: expected 11 normal windows for the 10-min protocol, got {len(normal_keys)}")
    if len(attack_keys) < 5:
        raise ValueError(f"{name}: expected >=5 attack-file windows, got {len(attack_keys)}")

    train_keys, cal_keys = normal_keys[:TRAIN_WINDOWS], normal_keys[TRAIN_WINDOWS:]
    profile = normal_profile(normal_df, train_keys)

    def window_entry(window: pd.Timestamp, sub: pd.DataFrame, split: str, eval_row: bool = False) -> dict:
        stats = compute_stats(sub, profile)
        stats.pop("_n_src_distinct", None)
        stats.pop("_n_dst_distinct", None)
        y = sub["y"].astype(int).to_numpy() if "y" in sub.columns else np.zeros(len(sub), dtype=int)
        types = sorted({TYPE_NAMES[int(v)] for v in np.unique(y) if int(v) != 0})
        return {
            "window": window.strftime("%Y-%m-%d %H:%M:%S"),
            "time": window.strftime("%H:%M"),
            "split": split,
            "n": int(stats["n"]),
            "attack": bool(types),
            "attack_types": types,
            **stats,
        }

    normal_windows = []
    for w in normal_keys:
        sub = normal_df[normal_df["window_1min"] == w]
        split = "train" if w in train_keys else "cal"
        normal_windows.append(window_entry(w, sub, split))

    attack_windows = []
    for i, w in enumerate(attack_keys):
        sub = attack_df[attack_df["window_1min"] == w]
        row = window_entry(w, sub, "warmup" if (WARMUP_FIRST and i == 0) else "attack_eval")
        row["warmup"] = bool(WARMUP_FIRST and i == 0)
        attack_windows.append(row)

    eval_rows = [r for r in attack_windows if not r["warmup"]]
    warm_row = next((r for r in attack_windows if r["warmup"]), None)

    calibration: Dict[str, dict] = {}
    evaluation: Dict[str, dict] = {"upper": {}, "two_sided": {}}
    for stat in STATS:
        cal_vals = [float(r[stat]) for r in normal_windows if r["split"] == "cal"]
        calibration[stat] = {"cal_values": [round(v, 8) for v in cal_vals]}
        for rule in ("max_cal", "q99_cal"):
            thr = thresholds(cal_vals, "upper", rule)
            res = evaluate_rule(eval_rows, stat, thr, "upper")
            cal_alerts = int(sum(alert_value(v, thr, "upper") for v in cal_vals))
            res["calibration_alerts_in_4_cal_windows"] = cal_alerts
            evaluation["upper"].setdefault(rule, {})[stat] = res
            calibration[stat][rule] = {**{k: round(v, 8) for k, v in thr.items()}, "cal_alerts": cal_alerts}
        if stat in TWO_SIDED_STATS:
            for rule in ("max_cal", "q99_cal"):
                thr = thresholds(cal_vals, "two_sided", rule)
                res = evaluate_rule(eval_rows, stat, thr, "two_sided")
                cal_alerts = int(sum(alert_value(v, thr, "two_sided") for v in cal_vals))
                res["calibration_alerts_in_4_cal_windows"] = cal_alerts
                evaluation["two_sided"].setdefault(rule, {})[stat] = res
                calibration[stat]["two_sided_" + rule] = {**{k: round(v, 8) for k, v in thr.items()}, "cal_alerts": cal_alerts}

    # n-only rules (window size alone).  Strict > except the explicitly marked tie sensitivity.
    train_n = [int(r["n"]) for r in normal_windows if r["split"] == "train"]
    cal_n = [int(r["n"]) for r in normal_windows if r["split"] == "cal"]
    all_n = [int(r["n"]) for r in normal_windows]
    n_rule_defs = {
        "n_gt_cal_max": ("n > max(cal normal n); same max-cal rule as the statistic table", max(cal_n)),
        "n_gt_cal_q99": ("n > q99(cal normal n)", float(np.quantile(cal_n, 0.99))),
        "n_gt_train_max": ("n > max(train normal n) = v2.1 max_normal_window_flows", max(train_n)),
        "n_gt_all_normal_max": ("n > max(all 11 normal n)", max(all_n)),
        "n_gt_2x_train_max": ("n > 2 * max(train normal n) = v2.1 size-only clause", 2 * max(train_n)),
        "n_gt_1.05x_train_max": ("n > 1.05 * max(train normal n) (margin sensitivity)", 1.05 * max(train_n)),
    }
    n_only: Dict[str, dict] = {}
    for key, (desc, thr) in n_rule_defs.items():
        counts = _empty_counts()
        per_attack = {t: {"detected": 0, "total": 0} for t in ATTACK_TYPES}
        rows = []
        for r in eval_rows:
            alert = bool(r["n"] > thr)
            y = bool(r["attack"])
            if alert and y:
                counts["tp"] += 1
            elif alert and not y:
                counts["fp"] += 1
            elif (not alert) and y:
                counts["fn"] += 1
            else:
                counts["tn"] += 1
            for t in r["attack_types"]:
                per_attack[t]["total"] += 1
                per_attack[t]["detected"] += int(alert)
            rows.append({"time": r["time"], "n": r["n"], "attack": y, "attack_types": r["attack_types"], "alert": alert})
        n_only[key] = {
            "description": desc,
            "threshold": round(float(thr), 4),
            "counts": counts,
            "per_attack_recall": {
                t: (round(per_attack[t]["detected"] / per_attack[t]["total"], 6) if per_attack[t]["total"] else None)
                for t in ATTACK_TYPES
            },
            "rows": rows,
        }
    # tie sensitivity: alert if n >= max(train normal n)
    thr_ge = max(train_n)
    counts = _empty_counts()
    per_attack = {t: {"detected": 0, "total": 0} for t in ATTACK_TYPES}
    rows = []
    for r in eval_rows:
        alert = bool(r["n"] >= thr_ge)
        y = bool(r["attack"])
        if alert and y:
            counts["tp"] += 1
        elif alert and not y:
            counts["fp"] += 1
        elif (not alert) and y:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
        for t in r["attack_types"]:
            per_attack[t]["total"] += 1
            per_attack[t]["detected"] += int(alert)
        rows.append({"time": r["time"], "n": r["n"], "attack": y, "attack_types": r["attack_types"], "alert": alert})
    n_only["n_ge_train_max_tie_sensitivity"] = {
        "description": "n >= max(train normal n) (tie sensitivity; not the primary strict rule)",
        "threshold": int(thr_ge),
        "counts": counts,
        "per_attack_recall": {
            t: (round(per_attack[t]["detected"] / per_attack[t]["total"], 6) if per_attack[t]["total"] else None) for t in ATTACK_TYPES
        },
        "rows": rows,
    }

    # warm-up alert diagnostics (the skipped first attack-file window)
    warmup = None
    if warm_row is not None:
        warmup = {"window": warm_row["window"], "time": warm_row["time"], "n": warm_row["n"], "attack": warm_row["attack"]}
        for direction in ("upper", "two_sided"):
            for rule in ("max_cal", "q99_cal"):
                stat_list = STATS if direction == "upper" else TWO_SIDED_STATS
                warmup[f"{direction}_{rule}"] = {
                    stat: alert_value(float(warm_row[stat]), thresholds(
                        [float(r[stat]) for r in normal_windows if r["split"] == "cal"], direction, rule
                    ), direction)
                    for stat in stat_list
                }

    references = find_reference(name, cache)
    return {
        "victim": name,
        "data_files": {"normal": str(LAB / f"{cfg['normal']}_predictions.csv"), "attack": str(LAB / f"{cfg['attack']}_predictions.csv")},
        "windows": {
            "normal": [r["time"] for r in normal_windows],
            "train": [r["time"] for r in normal_windows if r["split"] == "train"],
            "cal": [r["time"] for r in normal_windows if r["split"] == "cal"],
            "attack": [r["time"] for r in attack_windows],
            "attack_eval": [r["time"] for r in eval_rows],
            "warmup": [r["time"] for r in attack_windows if r["warmup"]],
        },
        "normal_profile": profile,
        "normal_windows": normal_windows,
        "attack_windows": attack_windows,
        "calibration": calibration,
        "evaluation": evaluation,
        "n_only_rules": n_only,
        "warmup_diagnostics": warmup,
        "references": references,
    }


def counts_equal(a: Dict[str, int], b: Dict[str, int]) -> bool:
    return all(int(a[k]) == int(b[k]) for k in ("tp", "fp", "fn", "tn"))


def build_matches(results: Dict[str, dict]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for ref_key in ("ae_v21", "vgae_struct_only"):
        out[ref_key] = {"upper_max_cal": [], "upper_q99_cal": [], "two_sided_max_cal": [], "two_sided_q99_cal": [], "n_rules": {}}
        for direction in ("upper", "two_sided"):
            for rule in ("max_cal", "q99_cal"):
                key = f"{direction}_{rule}"
                for stat in STATS:
                    if stat not in results["victim4"]["evaluation"][direction][rule]:
                        continue
                    ok = all(
                        counts_equal(
                            results[v]["evaluation"][direction][rule][stat]["counts"],
                            results[v]["references"][ref_key]["counts"],
                        )
                        for v in results
                    )
                    if ok:
                        out[ref_key][key].append(stat)
        for rule, info in results["victim4"]["n_only_rules"].items():
            ok = all(
                counts_equal(results[v]["n_only_rules"][rule]["counts"], results[v]["references"][ref_key]["counts"])
                for v in results
            )
            out[ref_key]["n_rules"][rule] = ok
    return out


def build_summary(victim_results: Dict[str, dict]) -> Dict[str, object]:
    summary = {}
    for v, r in victim_results.items():
        s: Dict[str, object] = {"references": r["references"], "upper": {}, "two_sided": {}, "n_only_rules": {}}
        for direction in ("upper", "two_sided"):
            for rule in ("max_cal", "q99_cal"):
                table = {}
                for stat, res in r["evaluation"][direction][rule].items():
                    table[stat] = {
                        "counts": res["counts"],
                        "per_attack_recall": res["per_attack_recall"],
                        "thresholds": res["thresholds"],
                    }
                s[direction][rule] = table
        for rule, info in r["n_only_rules"].items():
            s["n_only_rules"][rule] = {
                "threshold": info["threshold"],
                "counts": info["counts"],
                "per_attack_recall": info["per_attack_recall"],
            }
        # warm-up alerts under max-cal rule (for comparison with docs/68 struct warm-up)
        s["warmup_alerts_max_cal"] = {
            "upper": [k for k, a in (r["warmup_diagnostics"] or {}).get("upper_max_cal", {}).items() if a],
            "two_sided": [k for k, a in (r["warmup_diagnostics"] or {}).get("two_sided_max_cal", {}).items() if a],
        }
        summary[v] = s
    return summary


def print_report(out: Dict[str, object]) -> None:
    print("== graph statistic baselines (10-min victim4/victim7 protocol) ==")
    for v in ("victim4", "victim7"):
        r = out["victims"][v]
        refs = r["references"]
        print(f"\n-- {v}: windows train={r['windows']['train']} cal={r['windows']['cal']} eval={r['windows']['attack_eval']} warmup={r['windows']['warmup']}")
        print("refs:", {k: (val["counts"], val.get("warmup_alerts")) for k, val in refs.items()})
        print("upper-tail / max(cal):")
        for stat, res in r["evaluation"]["upper"]["max_cal"].items():
            c = res["counts"]
            print(f"  {stat:20s} thr={res['thresholds']['threshold']:>10.4f}  {c['tp']}/{c['fp']}/{c['fn']}/{c['tn']}  recall={res['per_attack_recall']}")
        print("n-only rules:")
        for rule, info in r["n_only_rules"].items():
            c = info["counts"]
            print(f"  {rule:28s} thr={info['threshold']:>8.3f}  {c['tp']}/{c['fp']}/{c['fn']}/{c['tn']}  recall={info['per_attack_recall']}")
        print("warm-up alerts (max-cal):", out["summary"][v]["warmup_alerts_max_cal"])
    print("\n== matches with references (both victims) ==")
    for ref_key, m in out["matches"].items():
        print(ref_key, json.dumps(m, ensure_ascii=False))
    for v in ("victim4", "victim7"):
        print(f"\n{v} attack-window values (selected):")
        for row in out["victims"][v]["attack_windows"]:
            print(
                f"  {row['time']} n={row['n']:4d} atk={row['attack_types']} "
                f"src={row['n_src_hosts']} dst={row['n_dst_hosts']} hosts={row['n_hosts']} svc={row['n_services']} "
                f"maxsvc={row['max_service_share']:.3f} p22={row['port22_share']:.3f} "
                f"Hh={row['host_entropy']:.3f} Hs={row['service_entropy']:.3f} new_src={row['n_new_src_hosts']} warmup={row['warmup']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO / "results" / "graph_stat_baselines.json"))
    ap.add_argument("--victims", nargs="+", default=list(VICTIMS))
    args = ap.parse_args()

    cache: Dict[str, object] = {}
    victims = {v: run_victim(v, cache) for v in args.victims}
    out = {
        "meta": {
            "script": "lab/graph_stat_baselines.py",
            "created": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "protocol": "10-min victim4/victim7: normal 11 windows = first 7 train + last 4 calibration; attack first window skipped as warm-up; attack labels only for evaluation; strict > threshold; seeds not applicable (deterministic statistics).",
            "threshold_rules": ["max_cal", "q99_cal"],
            "directions": "upper-tail for all statistics; two_sided as diagnostic for max_service_degree/max_service_share/host_entropy/service_entropy",
            "stats": STAT_DEFINITIONS,
            "attack_types": TYPE_NAMES,
            "data_note": "Reads only the existing 10-min *_normal_predictions.csv / *_attack_predictions.csv; does not read or touch 30-min captures or VMs.",
            "references_note": "AE v2.1 from results/anomaly_v21_freeze.json (docs/64); VGAE structure-only from results/vgae_anomaly_proto.json / docs/68.",
        },
        "victims": victims,
        "summary": build_summary(victims),
    }
    out["matches"] = build_matches(victims)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print_report(out)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
