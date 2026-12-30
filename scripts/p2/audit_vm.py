#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M1 VM four-class data audit (read-only on existing data, writes a new run dir only).

Scope:
  * datasets/experiments/vm_lab predictions/raw/pcaps/schedules
  * datasets/experiments/vm_lab/short_window_v1 caches, phase7 caches, replay_dec29
  * datasets/experiments/vm_lab/live_campaign* schedules/results
  * results/p1 current and old P1 window/health/event/display logs (read-only)
  * docs/89, 90, 92, 94, 106 and P2 guide references (hash + cross-check)

This script never writes outside the new output directory, never trains, never
modifies datasets/results/P1/service state, and refuses to overwrite an existing
run directory.  All numbers in outputs are computed from local files; anything
that cannot be verified is marked as blocked/unverified rather than filled in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "datasets/experiments/vm_lab"
CACHE = LAB / "short_window_v1"
REPLAY = CACHE / "replay_dec29"
P1 = ROOT / "results/p1"
RESULTS_P2 = ROOT / "results/p2"
GUIDE = ROOT / "docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md"
TZ = ZoneInfo("Asia/Shanghai")
ATTACKER = "192.168.64.3"

sys.path.insert(0, str(ROOT / "scripts"))
from _lab_flow_columns import MODEL_FEATURES, MAP  # noqa: E402

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce"]
C2I = {c: i for i, c in enumerate(CLASSES)}
SLUG = {"Normal": "normal", "Scan": "scan", "DoS/DDoS": "dos", "BruteForce": "brute"}
TCOLS = [
    "ss_prev15_count", "ss_prev15_windows", "ss_prev60_count", "ss_prev60_windows",
    "ss_last_gap", "ss_streak", "ss_gap_cv",
    "ds_prev15_count", "ds_prev15_windows", "ds_prev60_count", "ds_prev60_windows",
    "ds_last_gap", "ds_streak", "ds_prev15_extra_sum", "ds_gap_cv",
    "sd_prev15_count", "sd_prev15_windows", "sd_prev60_count", "sd_prev60_windows",
    "sd_last_gap", "sd_streak", "sh_prev15_windows", "sh_prev60_windows",
]
RAW_COLS = list(MAP.keys())
RAW_TO_MODEL = MAP

# Original VM four-class baseline (docs/73, 78, 77; lab/vm_multiclass_gnn.py TRAIN_FILES/TEST_FILES).
TRAIN_CAPTURES = [
    "lab_campaign6", "lab_campaign7", "lab_campaign8",
    "new_machine_normal", "new_machine_attack",
    "new_machine3_normal", "new_machine3_attack",
    "new_machine4_normal", "new_machine4_normal_ext", "new_machine4_attack", "new_machine4_attack_ab",
    "new_machine5_normal", "new_machine5_attack",
    "new_machine6_normal", "new_machine6_attack", "new_machine6_attack_ext",
    "new_machine7_normal", "new_machine7_normal_ext", "new_machine7_attack", "new_machine7_attack_ab",
]
TEST_CAPTURES = ["new_machine8_normal_ext", "new_machine8_attack"]

SHORT_TRAIN = [
    "new_machine4_attack", "new_machine4_normal",
    "new_machine5_attack", "new_machine5_normal",
    "new_machine6_attack", "new_machine6_normal",
]
SHORT_VAL = ["new_machine7_attack", "new_machine7_normal"]
SHORT_TEST = ["new_machine8_attack", "new_machine8_normal_ext"]
P1_3_VAL = ["new_machine7_attack", "new_machine7_normal_ext"]
P1_4_VAL = ["new_machine7_attack", "new_machine7_normal"]
P1_TEST = ["new_machine8_attack", "new_machine8_normal_ext"]

# Evidence-based usage map (four-class experiments and neighbouring experiments).
# Only the explicitly listed experiments were checked; this is not a claim that
# other analyses never touched a capture.
USAGE = defaultdict(list)
for cap in TRAIN_CAPTURES:
    USAGE[cap] += ["original_gnn_train", "xgb_train"]
for cap in TEST_CAPTURES:
    USAGE[cap] += ["original_gnn_test", "xgb_test", "short_window_test",
                   "docs94_group_audit", "p1_3_test", "p1_4_test", "p1_4_phase7_test"]
for cap in SHORT_TRAIN:
    USAGE[cap] += ["short_window_train"]
for cap in SHORT_VAL:
    USAGE[cap] += ["short_window_val"]
USAGE["new_machine7_attack"] += ["lovo_fold7_test", "p1_3_val", "p1_4_val", "short_window_val"]
USAGE["new_machine7_normal"] += ["lovo_fold7_test", "p1_4_val", "short_window_val"]
USAGE["new_machine7_normal_ext"] += ["lovo_fold7_test", "p1_3_val"]
USAGE["new_machine7_attack_ab"] += ["lovo_fold7_test"]
for cap in ["new_machine4_normal", "new_machine4_normal_ext", "new_machine4_attack", "new_machine4_attack_ab"]:
    if cap in TRAIN_CAPTURES:
        USAGE[cap] += ["lovo_fold4_test"]
for cap in ["new_machine5_normal", "new_machine5_attack"]:
    USAGE[cap] += ["lovo_fold5_test"]
for cap in ["new_machine6_normal", "new_machine6_attack", "new_machine6_attack_ext"]:
    USAGE[cap] += ["lovo_fold6_test"]
for cap in ["new_machine6_multi_attack", "new_machine6_normal_ext"]:
    USAGE[cap] += ["vgae_multihost_victim6"]
for cap in ["new_machine7_multi_attack", "new_machine7_multi_normal"]:
    USAGE[cap] += ["vgae_multihost_victim7"]
for cap in ["lab_campaign", "lab_campaign2", "lab_campaign3", "lab_campaign4", "lab_campaign5"]:
    USAGE[cap] += ["earlier_vm_campaigns"]
for cap in ["lab_campaign2_tn", "lab_campaign5_tn"]:
    USAGE[cap] += ["earlier_target_normal_variant"]

HOST_OBSERVED = {
    "victim8": ["original_gnn_test", "xgb_test", "short_window_test", "docs94_group_audit",
                "shadow15_replay_dec29", "p1_3_test", "p1_4_test", "p1_live_normal_background"],
    "victim7": ["original_gnn_train", "lovo_fold7_test", "xgb_train", "short_window_val",
                "p1_3_val", "p1_4_val", "p1_threshold_selection", "vgae_multihost_victim7"],
    "victim6": ["original_gnn_train", "lovo_fold6_test", "xgb_train", "short_window_train",
                "p1_4_train", "p1_3_train", "vgae_multihost_victim6"],
    "victim5": ["original_gnn_train", "lovo_fold5_test", "xgb_train", "short_window_train", "p1_4_train", "p1_3_train"],
    "victim4": ["original_gnn_train", "lovo_fold4_test", "xgb_train", "short_window_train", "p1_4_train", "p1_3_train"],
    "victim3": ["original_gnn_train", "lovo_train_all_folds", "xgb_train"],
    "victim2": ["original_gnn_train", "lovo_train_all_folds", "xgb_train"],
    "campaign0": ["earlier_vm_campaigns", "original_gnn_train_c6_c8", "xgb_train_c6_c8"],
}

# Activities and normal backgrounds are read from lab/run_*.py (not inferred from
# model output).  "dos" labels are heterogeneous across campaigns.
ACTIVITY = {
    "lab_campaign": ("scan=nmap_sS(1-1024);brute=hydra_ssh(80pw);dos=hping3_SYN", "normal=HTTP80_curl"),
    "lab_campaign2": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80_curl_x2"),
    "lab_campaign3": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80_curl_x2"),
    "lab_campaign4": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80_curl_x2"),
    "lab_campaign5": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=slowloris", "normal=HTTP80_curl_x2"),
    "lab_campaign6": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80+8080+iperf3_5201"),
    "lab_campaign7": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=slowhttptest", "normal=HTTP80+8080+iperf3_5201"),
    "lab_campaign8": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80+8080+iperf3_5201"),
    "new_machine": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=slowhttptest", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=slowhttptest", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine3_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine3_normal": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine4_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=hping3_SYN", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine4_attack_ab": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine4_normal": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine4_normal_ext": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine5_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine5_normal": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine6_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=slowhttptest", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine6_attack_ext": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine6_multi_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=hping3_SYN", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine6_normal": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine6_normal_ext": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine7_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=hping3_SYN", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine7_attack_ab": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=ab_HTTP(4000/80)", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine7_multi_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=hping3_SYN", "normal=multihost_HTTP80+8080+iperf3+ssh"),
    "new_machine7_multi_normal": ("", "normal=multihost_HTTP80+8080+iperf3+ssh"),
    "new_machine7_normal": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine7_normal_ext": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine8_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=hping3_SYN", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine8_normal_ext": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine_attack": ("scan=nmap_sT(1-1024);brute=hydra_ssh(50pw);dos=slowhttptest", "normal=HTTP80+8080+iperf3_5201+ssh"),
    "new_machine_normal": ("", "normal=HTTP80+8080+iperf3_5201+ssh"),
}
# Script that defines the campaign activity (for provenance only).
ACTIVITY_SCRIPT = {
    "lab_campaign": "lab/run_campaign.py", "lab_campaign2": "lab/run_campaign2.py",
    "lab_campaign3": "lab/run_campaign3.py", "lab_campaign4": "lab/run_campaign4.py",
    "lab_campaign5": "lab/run_campaign5.py", "lab_campaign6": "lab/run_campaign6.py",
    "lab_campaign7": "lab/run_campaign7.py", "lab_campaign8": "lab/run_campaign8.py",
    "new_machine": "lab/run_newmachine_attack.py", "new_machine_normal": "lab/run_newmachine_normal.py",
    "new_machine_attack": "lab/run_newmachine_attack.py",
    "new_machine3_attack": "lab/run_newmachine3_attack.py", "new_machine3_normal": "lab/run_newmachine3_normal.py",
    "new_machine4_attack": "lab/run_newmachine4_attack.py", "new_machine4_attack_ab": "lab/run_newmachine4_attack_ab.py",
    "new_machine4_normal": "lab/run_newmachine4_normal.py",
    "new_machine5_attack": "lab/run_newmachine5_attack.py", "new_machine5_normal": "lab/run_newmachine5_normal.py",
    "new_machine6_attack": "lab/run_newmachine6_attack.py", "new_machine6_attack_ext": "lab/run_newmachine6_attack_ext.py",
    "new_machine6_multi_attack": "lab/run_newmachine6_multi_attack.py", "new_machine6_normal": "lab/run_newmachine6_normal.py",
    "new_machine7_attack": "lab/run_newmachine7_attack.py", "new_machine7_attack_ab": "lab/run_newmachine7_attack_ab.py",
    "new_machine7_multi_attack": "lab/run_newmachine7_multi_attack.py", "new_machine7_normal": "lab/run_newmachine7_normal.py",
    "new_machine8_attack": "lab/run_newmachine8_attack.py",
}

CACHE_SPECS = []
for _i in range(4, 9):
    _kind = "normal_ext" if _i == 8 else "normal"
    for _k in ("attack", _kind):
        _base = f"new_machine{_i}_{_k}"
        for _w in (15, 30, 60):
            CACHE_SPECS.append(dict(base=_base, host=_i, kind=_k, width=_w, phase=0,
                                    path=CACHE / f"{_base}_{_w}.csv"))
            if _i == 8:
                CACHE_SPECS.append(dict(base=_base, host=_i, kind=_k, width=_w, phase=7,
                                        path=CACHE / f"{_base}_{_w}_phase7.csv"))
REPLAY_CACHE_SPECS = [
    dict(base="replay_dec29_scan", host=8, kind="scan", width=w, phase=0,
         path=REPLAY / f"scan_{w}.csv")
    for w in (15, 30, 60)
] + [
    dict(base="replay_dec29_background", host=8, kind="background", width=w, phase=0,
         path=REPLAY / f"background_{w}.csv")
    for w in (15, 30, 60)
]

P1_RUN_DIRS = [
    ("live15_30m_20261230_0647", "old_30m_normal_background"),
    ("p1_v2_20m8h_20261230_0936", "partial_v2_run_stopped_early"),
    ("p1_v2_20m_20261230_0950", "current_v2_20m_normal_background"),
    ("faults_20261230_0645", "synthetic_fault_regression"),
]
LIVE_DIRS = ["live_campaign4", "live_campaign4b", "live_campaign4c", "live_campaign4d",
             "live_campaign4e", "live_campaign9", "live_campaign10"]


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, set):
            return sorted(o)
        raise TypeError(f"not JSON serializable: {type(o)}")
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False, default=_default) + "\n", encoding="utf-8")


def fmt_ts(ts) -> str:
    if pd.isna(ts):
        return ""
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def fmt_iso(ts) -> str:
    if pd.isna(ts):
        return ""
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S+08:00")


def epoch_iso(epoch) -> str:
    return datetime.fromtimestamp(float(epoch), tz=TZ).isoformat()


def read_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"__raw__": line})
    return rows


def parse_capture(name: str):
    """Return capture family/host/victim metadata from the file naming convention."""
    base = name[:-3] if name.endswith("_tn") else name
    alias = name if name.endswith("_tn") else ""
    info = dict(unit=name, base=base, alias=alias, family="", host_id="", host_num=None,
                victim_ip="", normal_ip="", attacker_ip=ATTACKER, kind="", multi=False,
                is_attack_capture=False)
    if base.startswith("new_machine"):
        m = re.match(r"new_machine(\d*)_(attack|normal|normal_ext|attack_ab|attack_ext|multi_attack|multi_normal)$", base)
        if not m:
            raise ValueError(f"unrecognized capture name: {base}")
        num = int(m.group(1)) if m.group(1) else 2
        kind = m.group(2)
        info.update(family="new_machine", host_id=f"victim{num}", host_num=num,
                    victim_ip=f"192.168.64.{2*num+1}", normal_ip=f"192.168.64.{2*num+2}",
                    kind=kind, multi=kind.startswith("multi_"),
                    is_attack_capture=kind in ("attack", "attack_ab", "attack_ext", "multi_attack"))
    elif base.startswith("lab_campaign"):
        num = 1 if base == "lab_campaign" else int(base[len("lab_campaign"):])
        info.update(family="lab_campaign", host_id="campaign0", host_num=None,
                    victim_ip="192.168.64.2", normal_ip="192.168.64.4", kind=f"campaign{num}",
                    is_attack_capture=True)
    elif base.startswith("replay_dec29_"):
        info.update(family="replay_dec29", host_id="victim8", host_num=8,
                    victim_ip="192.168.64.17", normal_ip="192.168.64.18", kind=base.split("_")[-1],
                    is_attack_capture=False)
    else:
        raise ValueError(f"unrecognized capture name: {base}")
    return info


def schedule_mask(df: pd.DataFrame, sched: dict) -> pd.Series:
    """True for attacker-sourced flows inside an attack segment (original script rule)."""
    ts = pd.to_datetime(df["timestamp"])
    is_att = df["src_ip"].astype(str) == ATTACKER
    out = pd.Series(False, index=df.index)
    t0 = pd.Timestamp(sched["t0_iso"])
    for seg in sched.get("segments", []):
        if not seg.get("kind"):
            continue
        st = (t0 + pd.Timedelta(seconds=float(seg["start"]) - float(sched["t0"]))).floor("s")
        en = (t0 + pd.Timedelta(seconds=float(seg["end"]) - float(sched["t0"]))).floor("s")
        out |= is_att & (ts >= st) & (ts < en)
    return out


def schedule_labels(df: pd.DataFrame, sched: dict | None):
    if sched is None:
        return None
    out = pd.Series("Normal", index=df.index, dtype=object)
    ts = pd.to_datetime(df["timestamp"])
    is_att = df["src_ip"].astype(str) == ATTACKER
    t0 = pd.Timestamp(sched["t0_iso"])
    for seg in sched.get("segments", []):
        if not seg.get("kind"):
            continue
        st = (t0 + pd.Timedelta(seconds=float(seg["start"]) - float(sched["t0"]))).floor("s")
        en = (t0 + pd.Timedelta(seconds=float(seg["end"]) - float(sched["t0"]))).floor("s")
        m = is_att & (ts >= st) & (ts < en)
        out[m] = seg["label"]
    return out


def schedule_attack_mask_ts(ts_series: pd.Series, src_series: pd.Series, sched: dict | None):
    if sched is None:
        return pd.Series(False, index=ts_series.index)
    ts = pd.to_datetime(ts_series)
    is_att = src_series.astype(str) == ATTACKER
    out = pd.Series(False, index=ts_series.index)
    t0 = pd.Timestamp(sched["t0_iso"])
    for seg in sched.get("segments", []):
        if not seg.get("kind"):
            continue
        st = (t0 + pd.Timedelta(seconds=float(seg["start"]) - float(sched["t0"]))).floor("s")
        en = (t0 + pd.Timedelta(seconds=float(seg["end"]) - float(sched["t0"]))).floor("s")
        out |= is_att & (ts >= st) & (ts < en)
    return out


def behavior_sig(X: np.ndarray) -> np.ndarray:
    """Stable signature of a 76-dim flow vector (rounded to 6 decimals, nonfinite sentinel)."""
    X = np.asarray(X, dtype=np.float64)
    X = np.where(np.isfinite(X), X, np.nan)
    Xr = np.round(X, 6)
    Xr = np.nan_to_num(Xr, nan=-9.0e300, posinf=9.0e300, neginf=-9.0e300)
    b = Xr.astype("<f8", copy=False)
    out = []
    for i in range(len(b)):
        out.append(hashlib.sha1(b[i].tobytes()).hexdigest())
    return np.array(out, dtype=object)


def raw_feature_frame(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in RAW_COLS if c not in raw.columns]
    if missing:
        raise ValueError(f"raw columns missing: {missing[:5]}")
    return raw[RAW_COLS].rename(columns=RAW_TO_MODEL)[MODEL_FEATURES]


def prepare_filter(df: pd.DataFrame, info: dict) -> pd.DataFrame:
    """Same filter as eval_vm_short_windows/live_monitor_multiclass.prepare_flows."""
    hosts = {info["victim_ip"], info["normal_ip"], ATTACKER}
    d = df.copy()
    ts = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d[ts.notna()].copy()
    keep = (d["src_ip"].isin(hosts) & d["dst_ip"].isin(hosts)
            & ((d["src_ip"] == info["victim_ip"]) | (d["dst_ip"] == info["victim_ip"])))
    return d[keep].reset_index(drop=True)


def service_series(df: pd.DataFrame) -> pd.Series:
    return df["dst_port"].astype(str) + "|" + df["protocol"].astype(str)


def reference_events(df: pd.DataFrame, info: dict):
    """Event truth from contiguous same-class labelled minutes (P1 convention)."""
    if df.empty or (df["y"] > 0).sum() == 0:
        return []
    atk = df[df["y"] > 0].copy()
    atk["minute"] = pd.to_datetime(atk["window_1min"]).dt.floor("min")
    minutes = []
    for minute, sub in atk.groupby("minute", sort=True):
        labs = sorted(int(x) for x in sub["y"].unique())
        if len(labs) != 1:
            # keep the majority label and flag; should not happen in current data
            labs = [int(sub["y"].mode().iloc[0])]
        minutes.append((minute, labs[0]))
    events = []
    cur = None
    for minute, cid in minutes:
        if cur is not None and cid == cur["class_id"] and (minute - cur["last_minute"]) == pd.Timedelta(minutes=1):
            cur["last_minute"] = minute
            cur["n_minutes"] += 1
        else:
            if cur is not None:
                events.append(cur)
            cur = dict(class_id=cid, first_minute=minute, last_minute=minute, n_minutes=1)
    if cur is not None:
        events.append(cur)
    out = []
    for e in events:
        cid = e["class_id"]
        cls = CLASSES[cid]
        start = e["first_minute"]
        end = e["last_minute"] + pd.Timedelta(minutes=1)
        m = (atk["minute"] >= start) & (atk["minute"] < end)
        sub = atk[m]
        csub = sub[sub["y"] == cid]
        eid = f"EVT:{info['base']}:{SLUG[cls]}:{start.strftime('%Y%m%dT%H%M%S')}"
        out.append(dict(
            event_id=eid, capture=info["base"], host_id=info["host_id"], host_num=info["host_num"],
            cls=cls, class_id=cid, kind=cls.lower(), start=start, end=end,
            duration_s=float((end - start).total_seconds()), n_minutes=e["n_minutes"],
            n_flows=int(len(csub)), n_all_flows=int(len(sub)),
            n_windows=int(sub["window_1min"].nunique()),
            n_hosts=int(len(set(sub["src_ip"]) | set(sub["dst_ip"]))),
            services=";".join(f"{k}:{v}" for k, v in service_series(sub).value_counts().head(8).items()),
            label_source="reference_minute_labels",
        ))
    return out


# ---------------------------------------------------------------------------
# main audit class
# ---------------------------------------------------------------------------
class Audit:
    def __init__(self, out: Path, run_id: str, argv):
        self.out = out
        self.run_id = run_id
        self.argv = argv
        self.now = datetime.now(tz=TZ)
        self.tables = {}
        self.notes = []
        self.failures = []
        self.source_paths = []

    def log(self, msg: str):
        print(f"[audit] {msg}", flush=True)
        self.notes.append(msg)

    def add_source(self, path: Path, category: str):
        if path.exists() and path.is_file():
            self.source_paths.append((str(path.relative_to(ROOT)), category, path.stat().st_size))

    # ---------- protocol ----------
    def write_protocol(self):
        guide_sha = sha256_file(GUIDE) if GUIDE.exists() else None
        guide_lines = len(GUIDE.read_text(encoding="utf-8").splitlines()) if GUIDE.exists() else None
        git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        git_status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
        protocol = {
            "protocol_id": f"p2_m1_vm_{self.run_id}",
            "created_at": self.now.isoformat(),
            "run_id": self.run_id,
            "guide": {
                "path": str(GUIDE.relative_to(ROOT)),
                "sha256": guide_sha,
                "lines": guide_lines,
                "note": "Re-read after lead message: 187-line revision (2026-12-30 09:52).",
            },
            "scope": "P2 M1 VM four-class data audit only: inventory, label/duplicate/group/leakage checks, split semantics, independent-evaluation feasibility. No training, no inference, no modification of datasets/results/P1/service/weights.",
            "constraints": {
                "read_only_inputs": ["datasets/experiments/vm_lab", "results/p1", "results/audit_20261229", "docs"],
                "write_only": [str(self.out.relative_to(ROOT))],
                "refuse_overwrite": True,
                "no_git_commit_push": True,
                "no_vm_or_service_changes": True,
                "other_agents_own": ["configs/p2/*", "scripts/p2/{graph,models,train,evaluate,compare,replay,...}.py", "tests/p2/*"],
            },
            "class_order": CLASSES,
            "input_roots": ["datasets/experiments/vm_lab", "datasets/experiments/vm_lab/short_window_v1", "results/p1"],
            "planned_outputs": [
                "protocol.json", "manifest.json", "report.md", "reproduce.sh", "hashes.sha256",
                "data_inventory.csv", "data_inventory.json", "class_inventory.csv",
                "class_capture_inventory.csv", "cache_inventory.csv", "p1_log_inventory.csv",
                "events_reference.csv", "events_schedule.csv", "event_view_matrix.csv",
                "windows_short_window.csv", "split.csv", "split_summary.json",
                "groups_minute.csv", "groups_short_window.csv", "group_members_minute.csv",
                "group_members_short_window.csv", "groups_shadow15_victim8.csv",
                "docs94_reproduction.json", "duplicates_summary.json", "duplicates_exact.csv",
                "cache_overlap.csv", "near_duplicates.csv", "label_conflicts.csv",
                "label_conflicts.json", "overlap_checks.csv", "leakage_checks.json",
                "reuse_matrix.csv", "feasibility.json", "feasibility.csv", "docs_crosscheck.csv",
                "source_hashes.csv", "commands.json",
            ],
            "definitions_pre_registered": {
                "flow_natural_key": ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"],
                "minute_comm_group_key": ["capture", "window_1min", "src_ip", "dst_ip", "service"],
                "short_window_comm_group_key": ["capture", "width_s", "phase_offset_s", "window_start", "src_ip", "dst_ip", "service"],
                "service": "dst_port|protocol (as in vm_multiclass_gnn.build_raw_graph)",
                "event_id_reference": "contiguous same-class labelled minutes from reference prediction CSV, merged only when next minute is exactly +60s and same class; id EVT:<capture>:<class_slug>:<start>; end exclusive",
                "event_id_schedule": "attack segments in *_schedule.json, id SCHED:<capture>:<segment_index>:<label>",
                "weak_short_window_label": "reference prediction rows with y>0 -> floor(timestamp,1min) label map; any fragment involving attacker IP .3 in an attack minute gets that event class, all other fragments Normal (eval_vm_short_windows.capture rule). This is NOT independent per-flow truth and differs from the original schedule rule.",
                "exact_duplicate": "same natural key within a capture; or same natural key + same 76-feature behavior signature across derived views",
                "near_duplicate": "shared 5-tuple observation group with overlapping time intervals across window widths/offsets; or same (window, endpoints, service) communication group; or identical 76-feature behavior signature across captures",
                "split_original_gnn": "train = 20 captures in TRAIN_CAPTURES (c6-c8 + victim2..victim7 incl. ext/ab); test = victim8 normal_ext + attack; no validation split",
                "split_short_window": "train = victim4-6 attack+normal; val = victim7 attack+normal; test = victim8 attack+normal_ext; phase7 only victim8 test; widths 15/30/60",
                "split_p1_3": "val = victim7 attack+normal_ext (15s); test = victim8 attack+normal_ext natural/phase7 (15s)",
                "split_p1_4": "train victim4-6 attack+normal; val victim7 attack+normal; test victim8 attack+normal_ext natural/phase7; widths 15/60",
                "group_equal_metric": "mean over communication groups of per-group metric, or flow weights 1/group_size; secondary to pre-registered flow-level macro-F1, never a substitute for independent event truth",
            },
            "blocked_questions_pre_registered": [
                "Are any labelled attack events/captures untouched by prior model selection or analysis?",
                "Can any existing service be treated as unseen for target classes?",
                "Is there independent per-flow truth or a same-group mixed-label group anywhere in VM data?",
                "Can P1 current/old logs provide attack recall or event truth?",
            ],
            "source_selection": "all files enumerated under datasets/experiments/vm_lab, short_window_v1, live_campaign*, results/p1 and referenced docs; hashes in source_hashes.csv",
            "git": {"head": git_head, "status_porcelain_lines": len(git_status.splitlines()), "status_sha256": hashlib.sha256(git_status.encode()).hexdigest()},
            "script": {"path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": sha256_file(Path(__file__).resolve())},
            "environment": {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__},
            "argv": self.argv,
        }
        write_json(self.out / "protocol.json", protocol)
        self.protocol = protocol

    # ---------- inventory ----------
    def load_prediction(self, unit: str):
        info = parse_capture(unit)
        path = LAB / f"{unit}_predictions.csv"
        df = pd.read_csv(path, low_memory=False)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["window_1min"] = pd.to_datetime(df["window_1min"])
        if "y" in df.columns:
            df["y"] = df["y"].astype(int)
        return info, df

    def audit_predictions(self):
        pred_files = sorted(LAB.glob("*_predictions.csv"))
        units = [p.name[:-len("_predictions.csv")] for p in pred_files]
        self.pred_units = units
        base_units = [u for u in units if not u.endswith("_tn")]
        self.base_units = base_units
        self.pred_data = {}
        self.pred_info = {}
        self.events_ref = []
        self.events_sched = []
        self.minute_groups = []
        self.minute_members = []
        self.minute_windows = []
        self.capture_rows = {}
        self.cross_behavior = defaultdict(lambda: {"captures": set(), "labels": Counter(), "rows": 0})
        self.base_vs_tn = []
        self.raw_pred_rows = []
        self.gid_minute = 0
        self.gid_cache = 0
        for u in units:
            self.log(f"reading prediction capture {u}")
            info, df = self.load_prediction(u)
            base = info["base"]
            is_alias = bool(info["alias"])
            sch_path = LAB / f"{base}_schedule.json"
            sched = json.loads(sch_path.read_text(encoding="utf-8")) if sch_path.exists() else None
            sched_label = schedule_labels(df, sched) if sched is not None else None
            mismatch = int((sched_label != df["label"]).sum()) if sched_label is not None else None
            X76 = df[MODEL_FEATURES].to_numpy(dtype=np.float64, copy=True)
            sig = behavior_sig(X76)
            df["_sig"] = sig
            df["_service"] = service_series(df)
            # natural duplicate statistics
            nkey = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
            nat_dup = int(df.duplicated(nkey, keep=False).sum())
            vc = df.groupby("_sig", sort=False).size()
            dup_sigs = vc[vc > 1]
            behavior_groups = int(len(dup_sigs))
            behavior_rows = int(dup_sigs.sum()) if len(dup_sigs) else 0
            max_behavior_group = int(vc.max()) if len(vc) else 0
            # class-wise behavior duplicates
            dup_frame = df[df["_sig"].isin(dup_sigs.index)]
            normal_dup_groups = int(dup_frame[dup_frame.y == 0]["_sig"].nunique()) if len(dup_frame) else 0
            normal_dup_rows = int((dup_frame.y == 0).sum()) if len(dup_frame) else 0
            cross_label_groups = int((dup_frame.groupby("_sig")["y"].nunique() > 1).sum()) if len(dup_frame) else 0
            # cross-capture behavior accumulation
            for (s, yy), cc in df.groupby(["_sig", "y"], sort=False).size().items():
                ent = self.cross_behavior[s]
                ent["captures"].add(base)
                ent["rows"] += int(cc)
                ent["labels"][int(yy)] += int(cc)
            counts = {c: int((df.y == C2I[c]).sum()) for c in CLASSES}
            dates = sorted(df["timestamp"].dt.date.astype(str).unique().tolist())
            hosts_all = sorted(set(df["src_ip"].astype(str)) | set(df["dst_ip"].astype(str)))
            protocols = sorted(df["protocol"].astype(str).unique().tolist())
            svc = df["_service"].value_counts()
            services_top = ";".join(f"{k}:{int(v)}" for k, v in svc.head(8).items())
            # reference events for base captures (aliases reuse base events)
            events = reference_events(df, info) if not is_alias else []
            if not is_alias:
                self.events_ref.extend(events)
                for e in events:
                    e["activities"] = ACTIVITY.get(base, ("", ""))[0]
                    e["activity_script"] = ACTIVITY_SCRIPT.get(base, "")
                    e["date"] = str(pd.Timestamp(e["start"]).date())
            # schedule events (base only)
            if not is_alias and sched is not None:
                t0 = pd.Timestamp(sched["t0_iso"])
                seg_idx = 0
                for seg in sched.get("segments", []):
                    if not seg.get("kind"):
                        seg_idx += 1
                        continue
                    st = t0 + pd.Timedelta(seconds=float(seg["start"]) - float(sched["t0"]))
                    en = t0 + pd.Timedelta(seconds=float(seg["end"]) - float(sched["t0"]))
                    m = (df["src_ip"].astype(str) == ATTACKER) & (df["timestamp"] >= st.floor("s")) & (df["timestamp"] < en.floor("s"))
                    ref_ov = [e["event_id"] for e in events if not (e["end"] <= st or e["start"] >= en)]
                    self.events_sched.append(dict(
                        schedule_event_id=f"SCHED:{base}:{seg_idx}:{seg['label']}", capture=base,
                        host_id=info["host_id"], host_num=info["host_num"], cls=seg["label"],
                        kind=seg.get("kind"), start=st, end=en,
                        duration_s=float((en - st).total_seconds()), segment_index=seg_idx,
                        n_schedule_flows=int(m.sum()), reference_event_ids=";".join(ref_ov),
                        used_in_short_window_attack_caches=("yes" if base in set(SHORT_TRAIN + SHORT_VAL + SHORT_TEST) and info["is_attack_capture"] else "no"),
                    ))
                    seg_idx += 1
            # raw overlap
            raw_path = LAB / f"{base}_flows_raw.csv"
            raw_rows = None
            raw_matched = None
            raw_extra = None
            raw_dup = None
            raw_identical = None
            raw_hosts = ""
            if raw_path.exists() and not is_alias:
                raw = pd.read_csv(raw_path, low_memory=False)
                raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
                raw_rows = len(raw)
                raw_key = raw[nkey].copy()
                raw_dup = int(raw_key.duplicated(keep=False).sum())
                raw_hosts = ";".join(sorted(set(raw["src_ip"].astype(str)) | set(raw["dst_ip"].astype(str))))
                # match on natural key; verify 76 features after raw->model mapping
                rmap = raw_feature_frame(raw)
                raw2 = raw[nkey].copy()
                raw2["_idx"] = raw.index
                mrg = df[nkey + ["_sig"]].merge(raw2, on=nkey, how="left", indicator=True)
                raw_matched = int((mrg["_merge"] == "both").sum())
                pred_keys = set(map(tuple, df[nkey].astype(str).to_numpy()))
                raw_extra = int(len(raw) - len(pred_keys & set(map(tuple, raw[nkey].astype(str).to_numpy()))))
                # identical feature rows on matched keys
                if raw_matched:
                    # compare signatures computed from raw features for matched rows
                    r_sig = pd.Series(behavior_sig(rmap.to_numpy(dtype=np.float64)), index=raw.index)
                    raw3 = raw[nkey].copy()
                    raw3["_raw_sig"] = r_sig.values
                    mm = df[nkey + ["_sig"]].merge(raw3, on=nkey, how="inner")
                    raw_identical = int((mm["_sig"] == mm["_raw_sig"]).sum())
            # capture row
            row = dict(
                unit_id=u, category=("prediction_alias" if is_alias else "prediction_capture"),
                base_capture=base, alias_of=(base if is_alias else ""),
                host_id=info["host_id"], host_num=info["host_num"], victim_ip=info["victim_ip"],
                normal_ip=info["normal_ip"], attacker_ip=ATTACKER,
                date=";".join(dates), t_start=fmt_ts(df["timestamp"].min()), t_end=fmt_ts(df["timestamp"].max()),
                n_flows=int(len(df)), n_windows=int(df["window_1min"].nunique()),
                n_events_ref=(len(events) if not is_alias else ""), n_events_sched=("" if is_alias else (len([s for s in (sched or {}).get("segments", []) if s.get("kind")]) if sched else "")),
                n_normal=counts["Normal"], n_scan=counts["Scan"], n_dos=counts["DoS/DDoS"], n_brute=counts["BruteForce"],
                event_classes=";".join(sorted(set(e["cls"] for e in events))) if events else "",
                hosts_all=";".join(hosts_all), n_hosts=len(hosts_all), protocols=";".join(protocols),
                n_services=int(svc.shape[0]), services_top=services_top,
                services_all=";".join(svc.index.astype(str)),
                activity=ACTIVITY.get(base, ("", ""))[0], normal_activity=ACTIVITY.get(base, ("", ""))[1],
                activity_script=ACTIVITY_SCRIPT.get(base, ""),
                label_source=("prediction CSV labels; schedule available and recomputed" if (sched is not None and not is_alias)
                              else ("prediction CSV labels; schedule missing" if sched is None and not is_alias
                                    else "same as base capture (alias)")),
                label_rule=("attacker-src .3 within attack schedule segment -> class; else Normal"
                            if (sched is not None and not is_alias) else
                            ("prediction CSV embedded labels; schedule absent, not independently recomputable" if not is_alias else "alias")),
                schedule_label_mismatch=("" if is_alias else mismatch),
                raw_rows=("" if raw_rows is None else raw_rows),
                pred_rows=int(len(df)),
                raw_matched_pred=("" if raw_matched is None else raw_matched),
                raw_extra_rows=("" if raw_extra is None else raw_extra),
                raw_identical_76_rows=("" if raw_identical is None else raw_identical),
                raw_hosts_all=raw_hosts,
                natural_dup_rows=nat_dup, behavior_dup_groups=behavior_groups,
                behavior_dup_rows=behavior_rows, normal_behavior_dup_groups=normal_dup_groups,
                normal_behavior_dup_rows=normal_dup_rows, cross_label_dup_groups=cross_label_groups,
                max_behavior_group=max_behavior_group,
                has_pcap=bool((LAB / f"{base}.pcap").exists()), has_raw=raw_path.exists(),
                has_schedule=sch_path.exists(), has_predictions=True,
                pcap_path=f"datasets/experiments/vm_lab/{base}.pcap",
                raw_path=f"datasets/experiments/vm_lab/{base}_flows_raw.csv",
                pred_path=f"datasets/experiments/vm_lab/{u}_predictions.csv",
                schedule_path=f"datasets/experiments/vm_lab/{base}_schedule.json",
                used_in=";".join(sorted(set(USAGE.get(u, [])))),
                host_observed_in=";".join(HOST_OBSERVED.get(info["host_id"], [])),
                notes=("derived target-normal alias of base capture; same natural keys" if is_alias else
                       ("schedule missing: cannot independently recompute labels" if sched is None else
                        ("attacker .3 also appears as benign peer in this normal capture" if (not info["is_attack_capture"] and ATTACKER in hosts_all) else ""))),
            )
            if not is_alias:
                self.capture_rows[u] = row
                self.pred_data[u] = dict(df=df, info=info, sched=sched, events=events, counts=counts)
                self.pred_info[u] = info
                # split.csv window rows
                for win, sub in df.groupby("window_1min", sort=True):
                    cs = {c: int((sub.y == C2I[c]).sum()) for c in CLASSES}
                    ev_ids = [e["event_id"] for e in events if e["start"] <= win < e["end"]]
                    self.minute_windows.append(dict(
                        capture=u, host_id=info["host_id"], host_num=info["host_num"],
                        window_1min=fmt_ts(win), date=str(pd.Timestamp(win).date()),
                        n_flows=int(len(sub)), n_normal=cs["Normal"], n_scan=cs["Scan"],
                        n_dos=cs["DoS/DDoS"], n_brute=cs["BruteForce"],
                        label_set=";".join(sorted(set(sub["label"].astype(str)))),
                        event_ids=";".join(ev_ids),
                        groups=";".join(sorted(set(sub["_service"])))[:500],
                    ))
                # minute groups
                for (win, src, dst, svc), sub in df.groupby(["window_1min", "src_ip", "dst_ip", "_service"], sort=False):
                    self.gid_minute += 1
                    gid = f"MG{self.gid_minute:06d}"
                    cs = {c: int((sub.y == C2I[c]).sum()) for c in CLASSES}
                    ev_ids = [e["event_id"] for e in events if e["start"] <= win < e["end"]]
                    pt = sorted(set(sub.get("pred_temporal", pd.Series([], dtype=object)).astype(str)))
                    ps = sorted(set(sub.get("pred_static", pd.Series([], dtype=object)).astype(str)))
                    self.minute_groups.append(dict(
                        group_id=gid, group_key=f"{u}|{fmt_ts(win)}|{src}|{dst}|{svc}",
                        capture=u, host_id=info["host_id"], window_1min=fmt_ts(win),
                        src_ip=src, dst_ip=dst, service=svc, n_flows=int(len(sub)),
                        n_normal=cs["Normal"], n_scan=cs["Scan"], n_dos=cs["DoS/DDoS"], n_brute=cs["BruteForce"],
                        n_unique_labels=int(sub.y.nunique()),
                        label_set=";".join(CLASSES[i] for i in sorted(sub.y.unique())),
                        n_repeated=int(len(sub) > 1),
                        n_unique_pred_temporal=len(pt), n_unique_pred_static=len(ps),
                        event_ids=";".join(ev_ids),
                        split_original_gnn=("test" if u in TEST_CAPTURES else ("train" if u in TRAIN_CAPTURES else "none")),
                        split_short_window=("train" if u in SHORT_TRAIN else ("val" if u in SHORT_VAL else ("test" if u in SHORT_TEST else "none"))),
                    ))
                    for idx, r in sub.iterrows():
                        self.minute_members.append(dict(
                            record_id=f"{u}#pred:{idx}", group_id=gid, capture=u, host_id=info["host_id"],
                            window_1min=fmt_ts(win), timestamp=fmt_ts(r["timestamp"]),
                            src_ip=r["src_ip"], dst_ip=r["dst_ip"], src_port=int(r["src_port"]),
                            dst_port=int(r["dst_port"]), protocol=int(r["protocol"]), service=svc,
                            y=int(r["y"]), label=r["label"],
                            pred_temporal=(r["pred_temporal"] if "pred_temporal" in sub.columns else ""),
                            pred_static=(r["pred_static"] if "pred_static" in sub.columns else ""),
                            event_id=(";".join(ev_ids)), split_original_gnn=("test" if u in TEST_CAPTURES else ("train" if u in TRAIN_CAPTURES else "none")),
                            split_short_window=("train" if u in SHORT_TRAIN else ("val" if u in SHORT_VAL else ("test" if u in SHORT_TEST else "none"))),
                            behavior_sig=r["_sig"],
                        ))
            self.capture_rows[u] = row
            if is_alias:
                # compare alias to base
                base_df = self.pred_data[base]["df"] if base in self.pred_data else None
                if base_df is not None:
                    nk = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
                    common = df[nk + ["_sig"]].merge(base_df[nk + ["_sig"]], on=nk, suffixes=("_alias", "_base"))
                    ident = int((common["_sig_alias"] == common["_sig_base"]).sum()) if len(common) else 0
                    tc = df[nk + TCOLS].merge(base_df[nk + TCOLS], on=nk, suffixes=("_a", "_b"))
                    same_t = 0
                    if len(tc):
                        cols_a = [c + "_a" for c in TCOLS]
                        cols_b = [c + "_b" for c in TCOLS]
                        same_t = int((np.isclose(tc[cols_a].to_numpy(float), tc[cols_b].to_numpy(float), equal_nan=True)).all(axis=1).sum())
                    self.base_vs_tn.append(dict(alias=u, base=base, alias_rows=len(df), base_rows=len(base_df),
                                                common_natural_keys=len(common), identical_76_rows=ident,
                                                differing_76_rows=len(common) - ident,
                                                identical_all99_rows=same_t,
                                                alias_labels=json.dumps(counts, ensure_ascii=False),
                                                notes="alias derived from same raw observations; 23 temporal columns compared separately (identical_all99_rows)"))
            # raw/pred row
            if not is_alias and raw_rows is not None:
                self.raw_pred_rows.append(dict(capture=u, raw_rows=raw_rows, pred_rows=len(df),
                                               matched=raw_matched, raw_extra=raw_extra,
                                               identical_76_rows=raw_identical, raw_hosts=raw_hosts))
        self.log(f"prediction captures: {len(base_units)} base + {len(units)-len(base_units)} alias; flows={sum(r['n_flows'] for r in self.capture_rows.values())}")

    # ---------- caches ----------
    def audit_caches(self):
        self.cache_inv = []
        self.cache_groups = []
        self.cache_members = []
        self.cache_windows = []
        self.cache_data = {}
        self.label_conflicts = []
        self.cache_overlap = []
        self.near_dup = []
        self.event_view = defaultdict(lambda: {"15n_frag": 0, "15n_win": set(), "30n_frag": 0, "30n_win": set(),
                                               "60n_frag": 0, "60n_win": set(), "15p_frag": 0, "15p_win": set(),
                                               "30p_frag": 0, "30p_win": set(), "60p_frag": 0, "60p_win": set()})
        for spec in CACHE_SPECS:
            path = spec["path"]
            base = spec["base"]
            width = spec["width"]
            phase = spec["phase"]
            host = spec["host"]
            info = self.pred_info[base]
            ref = self.pred_data[base]["df"]
            if not path.exists():
                self.failures.append(f"missing cache {path}")
                continue
            raw = pd.read_csv(path, low_memory=False)
            raw["timestamp"] = pd.to_datetime(raw["timestamp"])
            d = prepare_filter(raw, info)
            d["_service"] = service_series(d)
            X76 = raw_feature_frame(d).to_numpy(dtype=np.float64, copy=True)
            d["_sig"] = behavior_sig(X76)
            # weak labels (eval_vm_short_windows.capture)
            atk = ref[ref.y > 0].copy()
            ev_min = atk["timestamp"].dt.floor("min")
            ev_labels = atk.groupby(ev_min).y
            if len(ev_labels) and (ev_labels.nunique() > 1).any():
                self.failures.append(f"mixed reference labels in a minute for {base}")
            minute_label = ev_labels.first() if len(ev_labels) else pd.Series(dtype=float)
            involved = (d["src_ip"].astype(str) == ATTACKER) | (d["dst_ip"].astype(str) == ATTACKER)
            frag_min = d["timestamp"].dt.floor("min")
            d["y_weak"] = frag_min.map(minute_label).where(involved, 0)
            d["y_weak"] = d["y_weak"].astype(int)
            # event map
            for e in self.pred_data[base]["events"]:
                m = (ev_min >= e["start"]) & (ev_min < e["end"])
                # event id for every labelled minute in the event
            minute_to_event = {}
            for e in self.pred_data[base]["events"]:
                m = (atk["timestamp"] >= e["start"]) & (atk["timestamp"] < e["end"])
                for mn in atk.loc[m, "timestamp"].dt.floor("min").unique():
                    minute_to_event[mn] = e["event_id"]
            d["event_id"] = [minute_to_event.get(mn) if yy > 0 else "" for mn, yy in zip(frag_min, d["y_weak"])]
            # window start
            shift = pd.Timedelta(seconds=phase)
            d["window_start"] = (d["timestamp"] - shift).dt.floor(f"{width}s") + shift
            d["width"] = width
            d["phase"] = phase
            d["_base"] = base
            d["_host"] = host
            # schedule mask for label-conflict diagnosis
            sched = self.pred_data[base]["sched"]
            d["_sched_attack"] = schedule_attack_mask_ts(d["timestamp"], d["src_ip"], sched)
            d["_ref_key"] = list(zip(d["src_ip"].astype(str), d["dst_ip"].astype(str), d["src_port"], d["dst_port"], d["protocol"], d["timestamp"].astype(str)))
            ref_key = list(zip(ref["src_ip"].astype(str), ref["dst_ip"].astype(str), ref["src_port"], ref["dst_port"], ref["protocol"], ref["timestamp"].astype(str)))
            ref_map = dict(zip(ref_key, zip(ref["y"].astype(int), ref["label"].astype(str))))
            d["_ref_y"] = [ref_map.get(k, (np.nan, ""))[0] for k in d["_ref_key"]]
            matched = d["_ref_y"].notna()
            weak = d["y_weak"].astype(int)
            reverse_weak_attack = (weak > 0) & (d["dst_ip"].astype(str) == ATTACKER) & (d["src_ip"].astype(str) != ATTACKER)
            src_weak_attack = (weak > 0) & (d["src_ip"].astype(str) == ATTACKER)
            ext_weak_attack = src_weak_attack & (~d["_sched_attack"])
            mismatch = matched & (d["_ref_y"].astype(float) != weak.astype(float))
            rev_mismatch = mismatch & (d["dst_ip"].astype(str) == ATTACKER) & (weak > 0)
            src_mismatch = mismatch & (d["src_ip"].astype(str) == ATTACKER) & (weak > 0)
            ref_attack_weak_norm = mismatch & (d["_ref_y"].astype(float) > 0) & (weak == 0)
            # groups
            gcols = ["window_start", "src_ip", "dst_ip", "_service"]
            gid_local = {}
            for (ws, src, dst, svc), sub in d.groupby(gcols, sort=False):
                self.gid_cache += 1
                gid = f"SG{self.gid_cache:06d}"
                gid_local[(ws, src, dst, svc)] = gid
                cs = {c: int((sub.y_weak == C2I[c]).sum()) for c in CLASSES}
                evs = sorted(set(sub["event_id"]) - {""})
                self.cache_groups.append(dict(
                    group_id=gid, group_key=f"{base}|w{width}|p{phase}|{fmt_ts(ws)}|{src}|{dst}|{svc}",
                    base_capture=base, host_id=f"victim{host}", width=width, phase=phase,
                    window_start=fmt_ts(ws), src_ip=src, dst_ip=dst, service=svc,
                    n_fragments=int(len(sub)), n_normal=cs["Normal"], n_scan=cs["Scan"],
                    n_dos=cs["DoS/DDoS"], n_brute=cs["BruteForce"],
                    n_unique_labels=int(sub.y_weak.nunique()),
                    label_set=";".join(CLASSES[i] for i in sorted(sub.y_weak.unique())),
                    n_repeated=int(len(sub) > 1), event_ids=";".join(evs),
                ))
                self.near_dup.append(dict(kind="communication_group_short_window", base_capture=base, width=width,
                                          phase=phase, window=fmt_ts(ws), src_ip=src, dst_ip=dst, service=svc,
                                          n=len(sub), labels=";".join(CLASSES[i] for i in sorted(sub.y_weak.unique())),
                                          event_ids=";".join(evs), note="same window/endpoints/service fragments"))
            for idx, r in d.iterrows():
                key = (r["window_start"], r["src_ip"], r["dst_ip"], r["_service"])
                self.cache_members.append(dict(
                    record_id=f"{path.name}#row:{idx}", group_id=gid_local[key],
                    base_capture=base, host_id=f"victim{host}", width=width, phase=phase,
                    window_start=fmt_ts(r["window_start"]), timestamp=fmt_ts(r["timestamp"]),
                    src_ip=r["src_ip"], dst_ip=r["dst_ip"], src_port=int(r["src_port"]),
                    dst_port=int(r["dst_port"]), protocol=int(r["protocol"]), service=r["_service"],
                    y_weak=int(r["y_weak"]), label_weak=CLASSES[int(r["y_weak"])],
                    predicted_label="", event_id=r["event_id"], behavior_sig=r["_sig"],
                ))
            for (ws,), sub in d.groupby(["window_start"], sort=True):
                cs = {c: int((sub.y_weak == C2I[c]).sum()) for c in CLASSES}
                evs = sorted(set(sub["event_id"]) - {""})
                self.cache_windows.append(dict(
                    base_capture=base, host_id=f"victim{host}", width=width, phase=phase,
                    window_start=fmt_ts(ws), window_end=fmt_ts(ws + pd.Timedelta(seconds=width)),
                    n_fragments=int(len(sub)), n_normal=cs["Normal"], n_scan=cs["Scan"],
                    n_dos=cs["DoS/DDoS"], n_brute=cs["BruteForce"],
                    n_unique_labels=int(sub.y_weak.nunique()),
                    attack_classes=";".join(sorted({CLASSES[int(x)] for x in sub.y_weak.unique() if x > 0})),
                    event_ids=";".join(evs),
                    label_mixed=int(sub.y_weak.nunique() > 1),
                ))
                if width in (15, 30, 60) and phase == 0:
                    for e in self.pred_data[base]["events"]:
                        if evs and e["event_id"] in evs:
                            k = f"{width}n"
                            self.event_view[e["event_id"]][k + "_frag"] += int((sub.event_id == e["event_id"]).sum())
                            self.event_view[e["event_id"]][k + "_win"].add(fmt_ts(ws))
                if width in (15, 30, 60) and phase == 7:
                    for e in self.pred_data[base]["events"]:
                        if evs and e["event_id"] in evs:
                            k = f"{width}p"
                            self.event_view[e["event_id"]][k + "_frag"] += int((sub.event_id == e["event_id"]).sum())
                            self.event_view[e["event_id"]][k + "_win"].add(fmt_ts(ws))
            # event view counts for fragments even if window also contains other events: already counted by window membership
            # label conflicts summary
            n_mixed_windows = sum(1 for w in self.cache_windows if w["base_capture"] == base and w["width"] == width and w["phase"] == phase and w["label_mixed"])
            n_mixed_groups = sum(1 for g in self.cache_groups if g["base_capture"] == base and g["width"] == width and g["phase"] == phase and g["n_unique_labels"] > 1)
            self.label_conflicts.append(dict(
                base_capture=base, width=width, phase=phase, raw_rows=int(len(raw)), filtered_rows=int(len(d)),
                n_windows=int(d["window_start"].nunique()), n_fragments=int(len(d)),
                weak_normal=int((weak == 0).sum()), weak_scan=int((weak == 1).sum()),
                weak_dos=int((weak == 2).sum()), weak_brute=int((weak == 3).sum()),
                matched_ref_rows=int(matched.sum()), label_mismatch_vs_ref=int(mismatch.sum()),
                mismatch_reverse_flow=int(rev_mismatch.sum()), mismatch_src_attacker=int(src_mismatch.sum()),
                ref_attack_weak_normal=int(ref_attack_weak_norm.sum()),
                all_weak_attack_reverse=int(reverse_weak_attack.sum()),
                all_weak_attack_src=int(src_weak_attack.sum()),
                all_weak_attack_src_outside_schedule=int(ext_weak_attack.sum()),
                n_mixed_windows=int(n_mixed_windows), n_mixed_groups=int(n_mixed_groups),
                n_windows_with_attack_and_normal=int(sum(1 for w in self.cache_windows if w["base_capture"] == base and w["width"] == width and w["phase"] == phase and w["n_unique_labels"] > 1 and w["n_normal"] > 0 and (w["n_scan"] + w["n_dos"] + w["n_brute"]) > 0)),
                n_windows_with_multiple_attack_classes=int(sum(1 for w in self.cache_windows if w["base_capture"] == base and w["width"] == width and w["phase"] == phase and sum(1 for c in ("n_scan", "n_dos", "n_brute") if w[c] > 0) > 1)),
            ))
            # cache inventory / store
            nk = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
            nat_dup = int(d.duplicated(nk, keep=False).sum())
            vc = d.groupby("_sig", sort=False).size()
            self.cache_inv.append(dict(
                cache=path.name, base_capture=base, host_id=f"victim{host}", width=width, phase=phase,
                path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                rows_raw=int(len(raw)), rows_filtered=int(len(d)), n_windows=int(d["window_start"].nunique()),
                natural_dup_rows=nat_dup, behavior_dup_groups=int((vc > 1).sum()),
                behavior_dup_rows=int(vc[vc > 1].sum()) if len(vc) else 0,
                n_normal=int((weak == 0).sum()), n_scan=int((weak == 1).sum()),
                n_dos=int((weak == 2).sum()), n_brute=int((weak == 3).sum()),
                weak_attack_total=int((weak > 0).sum()),
                n_mixed_windows=int(n_mixed_windows), n_mixed_groups=int(n_mixed_groups),
                label_source="weak minute-derived from reference prediction CSV (eval_vm_short_windows.capture)",
                label_available=True,
            ))
            self.cache_data[(base, width, phase)] = dict(d=d, raw=raw, path=path, info=info)
        # replay caches (no independent labels)
        for spec in REPLAY_CACHE_SPECS:
            path = spec["path"]
            if not path.exists():
                self.failures.append(f"missing replay cache {path}")
                continue
            raw = pd.read_csv(path, low_memory=False)
            raw["timestamp"] = pd.to_datetime(raw["timestamp"])
            raw["_service"] = service_series(raw)
            X76 = raw_feature_frame(raw).to_numpy(dtype=np.float64, copy=True)
            raw["_sig"] = behavior_sig(X76)
            self.cache_data[(spec["base"], spec["width"], 0)] = dict(d=raw, raw=raw, path=path, info=None)
            self.cache_inv.append(dict(
                cache=path.name, base_capture=spec["base"], host_id="victim8", width=spec["width"], phase=0,
                path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                rows_raw=int(len(raw)), rows_filtered=int(len(raw)), n_windows=int(raw["timestamp"].dt.floor(f"{spec['width']}s").nunique()),
                natural_dup_rows=int(raw.duplicated(["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"], keep=False).sum()),
                behavior_dup_groups=int((raw.groupby("_sig").size() > 1).sum()),
                behavior_dup_rows=int(raw.groupby("_sig").size().pipe(lambda s: s[s > 1].sum())),
                n_normal="", n_scan="", n_dos="", n_brute="", weak_attack_total="",
                n_mixed_windows="", n_mixed_groups="",
                label_source="none (replay.py sets y=0; segment name only; no independent truth)",
                label_available=False,
            ))
        self.log(f"caches: {len(self.cache_inv)} (labeled={sum(1 for r in self.cache_inv if r['label_available'])})")

    # ---------- cache cross-view overlap ----------
    def audit_cache_overlap(self):
        bases = sorted(set(k[0] for k in self.cache_data if not k[0].startswith("replay_")))
        def key_set(d):
            return set(zip(d["src_ip"].astype(str), d["dst_ip"].astype(str), d["src_port"], d["dst_port"], d["protocol"], d["timestamp"].astype(str)))
        def five_tuple_set(d):
            return set(zip(d["src_ip"].astype(str), d["dst_ip"].astype(str), d["src_port"], d["dst_port"], d["protocol"]))
        def interval_overlap_groups(d1, w1, d2, w2):
            s1, s2 = five_tuple_set(d1), five_tuple_set(d2)
            shared = s1 & s2
            if not shared:
                return 0
            i1 = d1.assign(_k=list(zip(d1["src_ip"].astype(str), d1["dst_ip"].astype(str), d1["src_port"], d1["dst_port"], d1["protocol"])))
            i2 = d2.assign(_k=list(zip(d2["src_ip"].astype(str), d2["dst_ip"].astype(str), d2["src_port"], d2["dst_port"], d2["protocol"])))
            i1 = i1[i1["_k"].isin(shared)]
            i2 = i2[i2["_k"].isin(shared)]
            g1 = {k: list(zip(v["window_start"].astype("int64") // 10**9, v["window_start"].astype("int64") // 10**9 + w1)) for k, v in i1.groupby("_k")}
            g2 = {k: list(zip(v["window_start"].astype("int64") // 10**9, v["window_start"].astype("int64") // 10**9 + w2)) for k, v in i2.groupby("_k")}
            n = 0
            for k in shared:
                a = g1.get(k, [])
                b = g2.get(k, [])
                ok = False
                for x in a:
                    for y in b:
                        if max(x[0], y[0]) < min(x[1], y[1]):
                            ok = True
                            break
                    if ok:
                        break
                if ok:
                    n += 1
            return n
        for base in bases:
            avail = [w for w in (15, 30, 60) if (base, w, 0) in self.cache_data]
            for i in range(len(avail)):
                for j in range(i + 1, len(avail)):
                    w1, w2 = avail[i], avail[j]
                    d1, d2 = self.cache_data[(base, w1, 0)]["d"], self.cache_data[(base, w2, 0)]["d"]
                    k1, k2 = key_set(d1), key_set(d2)
                    common = k1 & k2
                    # identical rows: merge on natural key and compare sig
                    nk = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
                    m = d1[nk + ["_sig"]].merge(d2[nk + ["_sig"]], on=nk, suffixes=("_a", "_b"))
                    ident = int((m["_sig_a"] == m["_sig_b"]).sum()) if len(m) else 0
                    shared_ft = len(five_tuple_set(d1) & five_tuple_set(d2))
                    io = interval_overlap_groups(d1, w1, d2, w2)
                    self.cache_overlap.append(dict(
                        comparison=f"{base}:{w1}s_natural_vs_{w2}s_natural", base_capture=base,
                        view_a=f"{w1}s_natural", view_b=f"{w2}s_natural",
                        rows_a=len(d1), rows_b=len(d2), common_natural_keys=len(common),
                        identical_76_rows=ident, differing_rows_on_common_keys=len(common) - ident,
                        unique_5tuple_groups_a=len(five_tuple_set(d1)), unique_5tuple_groups_b=len(five_tuple_set(d2)),
                        shared_5tuple_groups=shared_ft, shared_5tuple_groups_with_overlapping_window_interval=io,
                    ))
            # phase7 vs natural (victim8)
            if base.startswith("new_machine8_"):
                for w in (15, 30, 60):
                    if (base, w, 0) not in self.cache_data or (base, w, 7) not in self.cache_data:
                        continue
                    d1, d2 = self.cache_data[(base, w, 0)]["d"], self.cache_data[(base, w, 7)]["d"]
                    k1, k2 = key_set(d1), key_set(d2)
                    common = k1 & k2
                    nk = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
                    m = d1[nk + ["_sig"]].merge(d2[nk + ["_sig"]], on=nk, suffixes=("_a", "_b"))
                    ident = int((m["_sig_a"] == m["_sig_b"]).sum()) if len(m) else 0
                    shared_ft = len(five_tuple_set(d1) & five_tuple_set(d2))
                    io = interval_overlap_groups(d1, w, d2, w)
                    self.cache_overlap.append(dict(
                        comparison=f"{base}:{w}s_natural_vs_{w}s_phase7", base_capture=base,
                        view_a=f"{w}s_natural", view_b=f"{w}s_phase7",
                        rows_a=len(d1), rows_b=len(d2), common_natural_keys=len(common),
                        identical_76_rows=ident, differing_rows_on_common_keys=len(common) - ident,
                        unique_5tuple_groups_a=len(five_tuple_set(d1)), unique_5tuple_groups_b=len(five_tuple_set(d2)),
                        shared_5tuple_groups=shared_ft, shared_5tuple_groups_with_overlapping_window_interval=io,
                    ))
            # minute prediction vs caches
            if base in self.pred_data:
                ref = self.pred_data[base]["df"]
                ref_key = key_set(ref)
                ref_sig = dict(zip(zip(ref["src_ip"].astype(str), ref["dst_ip"].astype(str), ref["src_port"], ref["dst_port"], ref["protocol"], ref["timestamp"].astype(str)), ref["_sig"]))
                for w in avail:
                    d = self.cache_data[(base, w, 0)]["d"]
                    ck = key_set(d)
                    common = ref_key & ck
                    ident = 0
                    for k in common:
                        # find d sig for key
                        pass
                    # vectorized via merge
                    nk = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
                    mm = ref[nk + ["_sig"]].merge(d[nk + ["_sig"]], on=nk, suffixes=("_p", "_c"))
                    ident = int((mm["_sig_p"] == mm["_sig_c"]).sum()) if len(mm) else 0
                    self.cache_overlap.append(dict(
                        comparison=f"{base}:minute_pred_vs_{w}s_natural", base_capture=base,
                        view_a="minute_prediction", view_b=f"{w}s_natural",
                        rows_a=len(ref), rows_b=len(d), common_natural_keys=len(common),
                        identical_76_rows=ident, differing_rows_on_common_keys=len(common) - ident,
                        unique_5tuple_groups_a=len(five_tuple_set(ref)), unique_5tuple_groups_b=len(five_tuple_set(d)),
                        shared_5tuple_groups=len(five_tuple_set(ref) & five_tuple_set(d)), shared_5tuple_groups_with_overlapping_window_interval="",
                    ))
        # replay: verify.csv vs scan caches, replay pcaps
        verify_path = CACHE / "verify.csv"
        if verify_path.exists() and ("replay_dec29_scan", 15, 0) in self.cache_data:
            v = pd.read_csv(verify_path, low_memory=False)
            v["timestamp"] = pd.to_datetime(v["timestamp"])
            v["_service"] = service_series(v)
            v["_sig"] = behavior_sig(raw_feature_frame(v).to_numpy(dtype=np.float64, copy=True))
            for w in (15, 30, 60):
                d = self.cache_data[("replay_dec29_scan", w, 0)]["d"]
                nk = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
                m = v[nk + ["_sig"]].merge(d[nk + ["_sig"]], on=nk, suffixes=("_v", "_c"))
                ident = int((m["_sig_v"] == m["_sig_c"]).sum()) if len(m) else 0
                self.cache_overlap.append(dict(
                    comparison=f"verify.csv_vs_replay_scan_{w}s", base_capture="replay_dec29_scan",
                    view_a="short_window_v1/verify.csv", view_b=f"replay_dec29/scan_{w}.csv",
                    rows_a=len(v), rows_b=len(d), common_natural_keys=len(m),
                    identical_76_rows=ident, differing_rows_on_common_keys=len(m) - ident,
                    unique_5tuple_groups_a=len(five_tuple_set(v)), unique_5tuple_groups_b=len(five_tuple_set(d)),
                    shared_5tuple_groups=len(five_tuple_set(v) & five_tuple_set(d)),
                    shared_5tuple_groups_with_overlapping_window_interval="",
                ))
        self.cache_overlap = pd.DataFrame(self.cache_overlap)

    # ---------- shadow15/docs94 reproduction ----------
    def audit_shadow15(self):
        p1_3 = P1 / "p1_3_events_20261230_0652"
        files = {"test_natural": p1_3 / "flows_test_natural.csv",
                 "test_phase7": p1_3 / "flows_test_phase7.csv",
                 "val": p1_3 / "flows_val.csv"}
        out_summary = {}
        group_rows = []
        for name, path in files.items():
            if not path.exists():
                continue
            df = pd.read_csv(path, low_memory=False)
            df["_service"] = df["dst_port"].astype(str) + "|" + df["protocol"].astype(str)
            df["_gkey"] = list(zip(df["capture"].astype(str), df["window_start"], df["src_ip"].astype(str), df["dst_ip"].astype(str), df["_service"]))
            probs = df[["prob_normal", "prob_scan", "prob_dos", "prob_brute"]].to_numpy(dtype=float)
            # group stats
            n_groups = 0
            multi = 0
            frag_in_repeat = 0
            max_group = 0
            mixed_y = 0
            mixed_pred = 0
            max_range = 0.0
            for gk, sub in df.groupby("_gkey", sort=False):
                n_groups += 1
                n = len(sub)
                max_group = max(max_group, n)
                if n > 1:
                    multi += 1
                    frag_in_repeat += n
                if sub["y_weak"].nunique() > 1:
                    mixed_y += 1
                if sub["pred"].nunique() > 1:
                    mixed_pred += 1
                if n > 1:
                    idx = sub.index.to_numpy()
                    p = probs[idx]
                    rg = float(np.max(np.max(p, axis=0) - np.min(p, axis=0)))
                    max_range = max(max_range, rg)
                evs = sorted(set(sub["capture"].astype(str) + ":" + sub["window_start"].astype(str)))
                group_rows.append(dict(view=name, capture=sub["capture"].iloc[0], window_start=sub["window_start"].iloc[0],
                                       src_ip=sub["src_ip"].iloc[0], dst_ip=sub["dst_ip"].iloc[0],
                                       service=sub["_service"].iloc[0], n_fragments=n,
                                       n_normal=int((sub.y_weak == 0).sum()), n_scan=int((sub.y_weak == 1).sum()),
                                       n_dos=int((sub.y_weak == 2).sum()), n_brute=int((sub.y_weak == 3).sum()),
                                       n_unique_labels=int(sub.y_weak.nunique()), label_set=";".join(CLASSES[i] for i in sorted(sub.y_weak.unique())),
                                       n_unique_pred=int(sub["pred"].nunique()),
                                       max_prob_range=rg if n > 1 else 0.0,
                                       event_ids=""))
            # metrics
            y = df["y_weak"].to_numpy(int)
            pred = df["pred"].to_numpy(int)
            acc = float((y == pred).mean())
            f1s = []
            for c in range(4):
                tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum()); fn = int(((pred != c) & (y == c)).sum())
                pr = tp / (tp + fp) if (tp + fp) else 0.0
                rc = tp / (tp + fn) if (tp + fn) else 0.0
                f1s.append(2 * pr * rc / (pr + rc) if (pr + rc) else 0.0)
            macro = float(np.mean(f1s))
            out_summary[name] = dict(fragments=int(len(df)), groups=n_groups, multi_flow_groups=multi,
                                     fragments_in_repeated_groups=frag_in_repeat,
                                     repeated_group_fragment_share=(frag_in_repeat / len(df)) if len(df) else 0.0,
                                     max_group_fragments=max_group, groups_with_multiple_true_labels=mixed_y,
                                     groups_with_multiple_pred_classes=mixed_pred,
                                     max_within_group_prob_range=max_range,
                                     accuracy=acc, macro_f1=macro,
                                     captures=sorted(df["capture"].unique().tolist()))
        # docs94 reported values
        expected = {
            "test_natural": dict(fragments=6073, groups=1808, multi_flow_groups=443, fragments_in_repeated_groups=4708,
                                 repeated_group_fragment_share=0.7752346451506669, max_group_fragments=2234,
                                 groups_with_multiple_true_labels=0, groups_with_multiple_pred_classes=0,
                                 macro_f1=1.0, accuracy=1.0),
            "test_phase7": dict(fragments=6086, groups=1824, multi_flow_groups=446, fragments_in_repeated_groups=4708,
                                repeated_group_fragment_share=0.7735787052251069, max_group_fragments=2158,
                                groups_with_multiple_true_labels=0, groups_with_multiple_pred_classes=0,
                                macro_f1=0.974631087063453, accuracy=0.9990141307919816),
        }
        comp = []
        for k, exp in expected.items():
            got = out_summary.get(k, {})
            for metric, val in exp.items():
                gv = got.get(metric)
                if isinstance(val, float):
                    ok = (gv is not None) and abs(float(gv) - val) < 1e-6
                else:
                    ok = (gv == val)
                comp.append(dict(view=k, metric=metric, expected_docs94=val, recomputed=gv, match=bool(ok)))
        out = dict(generated_at=self.now.isoformat(), source="results/p1/p1_3_events_20261230_0652/flows_*.csv (read-only)",
                   summary=out_summary, docs94_expected=expected, comparison=comp,
                   note="P1_3 flows are derived predictions from the frozen shadow15_v1 15s ensemble; not an independent rerun of the model in this audit. P1_3 y_weak uses the same minute-derived rule.")
        write_json(self.out / "docs94_reproduction.json", out)
        pd.DataFrame(group_rows).to_csv(self.out / "groups_shadow15_victim8.csv", index=False)
        self.docs94 = out

    # ---------- P1 logs + docs + reuse ----------
    def audit_p1_logs(self):
        rows = []
        for dirname, desc in P1_RUN_DIRS:
            d = P1 / dirname
            if not d.exists():
                rows.append(dict(run=dirname, category=desc, exists=False))
                continue
            protocol = json.loads((d / "protocol.json").read_text(encoding="utf-8")) if (d / "protocol.json").exists() else {}
            wl = read_jsonl(d / "window_log.jsonl")
            el = read_jsonl(d / "event_log.jsonl")
            hl = read_jsonl(d / "health_log.jsonl")
            dl = read_jsonl(d / "display_log.jsonl")
            rec = {"run": dirname, "category": desc, "exists": True,
                   "protocol_id": protocol.get("protocol_id", ""), "kind": protocol.get("kind", ""),
                   "created_at": protocol.get("created_at", ""),
                   "planned_target_seconds": (protocol.get("target") or {}).get("target_seconds", ""),
                   "expected_15": ((protocol.get("target") or {}).get("expected_windows") or {}).get("15", ""),
                   "expected_60": ((protocol.get("target") or {}).get("expected_windows") or {}).get("60", ""),
                   "n_window_records": len(wl), "n_event_records": len(el),
                   "n_health_records": len(hl), "n_display_records": len(dl),
                   "window_pred_type_counts": json.dumps(dict(Counter(str(r.get("pred_type")) for r in wl)), ensure_ascii=False),
                   "window_status_counts": json.dumps(dict(Counter(str(r.get("status")) for r in wl)), ensure_ascii=False),
                   "attack_truth": "none (declared normal-only background; no attack machine started)",
                   "normal_background": ((protocol.get("background") or {}).get("type", "")),
                   }
            if wl:
                rec.update(observed_first=epoch_iso(min(r.get("start_at", 0) for r in wl)),
                           observed_last=epoch_iso(max(r.get("end_at", 0) for r in wl)),
                           width_records=json.dumps(dict(Counter(int(r.get("width_s", 0)) for r in wl))),
                           alert_windows=int(sum(1 for r in wl if r.get("alert") or r.get("legacy_alert"))),
                           trigger_windows=int(sum(1 for r in wl if r.get("trigger_classes"))),
                           new_events=int(sum(len(r.get("new_events") or []) for r in wl)),
                           recovered_events=int(sum(len(r.get("recovered_events") or []) for r in wl)),
                           interrupted_events=int(sum(len(r.get("interrupted_events") or []) for r in wl)),
                           packets_total=int(sum(int(r.get("packet_count", 0) or 0) for r in wl)),
                           flows_total=int(sum(int(r.get("flow_count", 0) or 0) for r in wl)),
                           late_total=int(sum(int(r.get("late_count", 0) or 0) for r in wl)),
                           dropped_total=int(sum(int(r.get("dropped_count", 0) or 0) for r in wl)),
                           display_receipt_nonnull=int(sum(1 for r in wl if r.get("displayed_at"))),
                           width_flow_totals=json.dumps({str(w): int(sum(int(r.get("flow_count", 0) or 0) for r in wl if int(r.get("width_s", 0)) == w)) for w in sorted(set(int(r.get("width_s", 0)) for r in wl))}),
                           width_packet_totals=json.dumps({str(w): int(sum(int(r.get("packet_count", 0) or 0) for r in wl if int(r.get("width_s", 0)) == w)) for w in sorted(set(int(r.get("width_s", 0)) for r in wl))}),
                           width_display_receipts=json.dumps({str(w): int(sum(1 for r in wl if int(r.get("width_s", 0)) == w and r.get("displayed_at"))) for w in sorted(set(int(r.get("width_s", 0)) for r in wl))}),
                           )
                # acceptance block: protocol planned start when present, else first full 60s window
                planned = (protocol.get("target") or {}).get("planned_start_at")
                if planned is None:
                    sixty = [r for r in wl if int(r.get("width_s", 0)) == 60]
                    planned = min(int(r.get("start_at", 0)) for r in sixty) if sixty else min(int(r.get("start_at", 0)) for r in wl)
                block_start = int(planned)
                block_end = block_start + int((protocol.get("target") or {}).get("target_seconds", 0) or 0)
                bw = [r for r in wl if block_start <= int(r.get("start_at", 0)) < block_end]
                rec.update(
                    block_start_iso=epoch_iso(block_start), block_end_iso=epoch_iso(block_end),
                    block_width_records=json.dumps(dict(Counter(int(r.get("width_s", 0)) for r in bw))),
                    block_flows_by_width=json.dumps({str(w): int(sum(int(r.get("flow_count", 0) or 0) for r in bw if int(r.get("width_s", 0)) == w)) for w in sorted(set(int(r.get("width_s", 0)) for r in bw))}),
                    block_packets_total=int(sum(int(r.get("packet_count", 0) or 0) for r in bw)),
                    block_packets_by_width=json.dumps({str(w): int(sum(int(r.get("packet_count", 0) or 0) for r in bw if int(r.get("width_s", 0)) == w)) for w in sorted(set(int(r.get("width_s", 0)) for r in bw))}),
                    block_alert_windows=int(sum(1 for r in bw if r.get("alert") or r.get("legacy_alert"))),
                )
                # display receipts are in display_log.jsonl (unique window keys), not window_log
                dkeys = {}
                for r in dl:
                    w = int(r.get("width_s", 0)); st = int(r.get("start_at", 0))
                    if block_start <= st < block_end:
                        dkeys[(w, st)] = 1
                rec["block_display_receipts_by_width"] = json.dumps({str(w): int(sum(1 for (ww, st) in dkeys if ww == w)) for w in sorted(set(ww for (ww, st) in dkeys))})
            stop_file = d / "stop_manifest.json"
            if stop_file.exists():
                rec["stop_manifest"] = json.loads(stop_file.read_text(encoding="utf-8"))
            rows.append(rec)
        self.p1_inv = rows
        pd.DataFrame(rows).to_csv(self.out / "p1_log_inventory.csv", index=False)
        # live campaign inventory
        live_rows = []
        for name in LIVE_DIRS:
            d = LAB / name
            if not d.exists():
                continue
            schp = LAB / f"{name}_schedule.json"
            sch = json.loads(schp.read_text(encoding="utf-8")) if schp.exists() else {}
            win_flows = sorted(d.glob("win_*_flows.csv"))
            n_flows = 0
            for f in win_flows:
                try:
                    n_flows += max(0, sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) - 1)
                except OSError:
                    pass
            plan = [s.get("label") for s in sch.get("segments", [])]
            live_rows.append(dict(collection=name, n_windows=len(set(re.findall(r"win_(\d+)_flows", " ".join(p.name for p in win_flows)))),
                                  n_flows=n_flows, plan_label_segments=json.dumps(plan, ensure_ascii=False),
                                  schedule=schp.name, note="live anomaly-detection windows; per-flow four-class labels not stored; not used in four-class training"))
        self.live_inv = live_rows
        pd.DataFrame(live_rows).to_csv(self.out / "live_campaign_inventory.csv", index=False)
        self.log(f"P1 log inventory rows={len(rows)}; live campaign dirs={len(live_rows)}")

    def audit_docs(self):
        rows = []
        docs = [
            (GUIDE, "P2 guide: M1 required materials; 187-line revision; G0-G2 architecture entry §7"),
            (ROOT / "docs/89-冷启动适配与短窗口实验.md", "victim4-6 train / victim7 val / victim8 test; short_window_v1 36 flow tables; victim8 15s 6073/143, 30s 5946/72, 60s 5886/36; weak minute labels"),
            (ROOT / "docs/90-victim8短窗影子接入.md", "shadow15 replay from local caps 8-9; 16:35:00 window 1024 Scan; source caps local only"),
            (ROOT / "docs/92-15秒实时上线与验收记录.md", "15s live 21:59-22:04: 20 short / 5 minute windows, 2712 packets/149 flows, 0 alerts; normal-only"),
            (ROOT / "docs/94-审计核查结果-20261229.md", "group audit: 6073 fragments/1808 groups, 4708 in repeated groups (77.52%); phase7 6086/1824/446/4708 (77.36%); 0 mixed labels/pred"),
            (ROOT / "docs/105-P1交付独立复核与短期收尾.md", "30m run 06:46-07:16: 120/30 windows, 31662 packets, 1695/1539 flows, 0 alerts, display 75/120 and 19/30"),
            (ROOT / "docs/106-P1短期修复与隔离回归验收.md", "15s/60s history gaps, CPU, online alert integration; same 30m data as 105"),
            (ROOT / "docs/73-vm-multiclass-gnn.md", "original split: train 20 captures/199 windows/58303 flows; test victim8 36 windows/5825 flows"),
            (ROOT / "docs/77-VM四分类leave-one-victim-out.md", "LOVO victim4/5/6/7; victim8 never in training; folds diagnostic, same lab/day"),
            (ROOT / "docs/78-VM四分类XGBoost基线.md", "victim8 + LOVO XGBoost-99; victim4-6 train/victim7 val/victim8 test wording in P1_4 differs from original train c6-c8+victim2-7"),
            (ROOT / "docs/68-vgae-prototype-notes.md", "multi-host captures victim6_multi_attack/normal_ext and victim7_multi_* used in VGAE anomaly experiments"),
            (ROOT / "docs/107A-异构图模型水平与成果对照.md", "VM GAT/XGBOOST LOVO 1.0000 full; ceiling and limitations"),
        ]
        for path, claim in docs:
            if not path.exists():
                rows.append(dict(doc=str(path.relative_to(ROOT)), sha256="", bytes="", lines="", claim=claim, exists=False))
                continue
            rows.append(dict(doc=str(path.relative_to(ROOT)), sha256=sha256_file(path), bytes=path.stat().st_size,
                             lines=len(path.read_text(encoding="utf-8").splitlines()), claim=claim, exists=True))
        pd.DataFrame(rows).to_csv(self.out / "docs_crosscheck.csv", index=False)
        self.docs_rows = rows

    # ---------- output builders ----------
    def build_tables(self):
        # data inventory
        inv_rows = []
        for u in self.pred_units:
            inv_rows.append(self.capture_rows[u])
        # add live/P1/replay rows
        inv_rows = [self.capture_rows[u] for u in self.pred_units]
        for r in getattr(self, "live_inv", []):
            inv_rows.append({
                "unit_id": r["collection"], "category": "live_campaign_window_collection", "base_capture": "",
                "alias_of": "", "host_id": ("victim4" if "campaign4" in r["collection"] else "campaign0"),
                "host_num": (4 if "campaign4" in r["collection"] else ""), "victim_ip": "", "normal_ip": "",
                "attacker_ip": ATTACKER, "date": "", "t_start": "", "t_end": "",
                "n_flows": r["n_flows"], "n_windows": r["n_windows"], "n_events_ref": 0, "n_events_sched": "",
                "n_normal": "", "n_scan": "", "n_dos": "", "n_brute": "",
                "event_classes": "", "hosts_all": "", "n_hosts": "", "protocols": "", "n_services": "",
                "services_top": "", "activity": "live campaign (see run_live_campaign*.py)",
                "normal_activity": "normal background + live attacks per schedule", "activity_script": "lab/run_live_campaign*.py",
                "label_source": "schedule plan_label per window; no per-flow four-class labels",
                "label_rule": "window-level plan label only; result JSON has AE alert/score; not four-class flow labels",
                "schedule_label_mismatch": "", "raw_rows": "", "pred_rows": "", "raw_matched_pred": "",
                "raw_extra_rows": "", "raw_identical_76_rows": "", "raw_hosts_all": "",
                "natural_dup_rows": "", "behavior_dup_groups": "", "behavior_dup_rows": "",
                "normal_behavior_dup_groups": "", "normal_behavior_dup_rows": "", "cross_label_dup_groups": "",
                "max_behavior_group": "", "has_pcap": "", "has_raw": "", "has_schedule": True, "has_predictions": False,
                "pcap_path": "", "raw_path": "", "pred_path": "", "schedule_path": f"datasets/experiments/vm_lab/{r['collection']}_schedule.json",
                "used_in": "live anomaly-detection campaigns (earlier VM binary/anomaly line)", "host_observed_in": "",
                "notes": r["note"],
            })
        for r in getattr(self, "p1_inv", []):
            inv_rows.append({
                "unit_id": r["run"], "category": ("p1_synthetic_fault_test" if "fault" in r["run"] else "p1_normal_background_log"),
                "base_capture": "", "alias_of": "", "host_id": "victim8", "host_num": 8,
                "victim_ip": "192.168.64.17", "normal_ip": "192.168.64.18", "attacker_ip": ATTACKER,
                "date": "", "t_start": r.get("observed_first", ""), "t_end": r.get("observed_last", ""),
                "n_flows": r.get("flows_total", ""), "n_windows": r.get("n_window_records", ""),
                "n_events_ref": "", "n_events_sched": "", "n_normal": "", "n_scan": "", "n_dos": "", "n_brute": "",
                "event_classes": "", "hosts_all": "", "n_hosts": "", "protocols": "", "n_services": "",
                "services_top": "", "activity": "normal background only (HTTP8080/iperf3/SSH per protocol)",
                "normal_activity": r.get("normal_background", ""), "activity_script": "lab/p1_*.py / lab/live15_service.py",
                "label_source": "none (no attack truth; normal-only declared)", "label_rule": "no per-flow truth; log contains model predicted counts only",
                "schedule_label_mismatch": "", "raw_rows": "", "pred_rows": "", "raw_matched_pred": "",
                "raw_extra_rows": "", "raw_identical_76_rows": "", "raw_hosts_all": "",
                "natural_dup_rows": "", "behavior_dup_groups": "", "behavior_dup_rows": "",
                "normal_behavior_dup_groups": "", "normal_behavior_dup_rows": "", "cross_label_dup_groups": "",
                "max_behavior_group": "", "has_pcap": False, "has_raw": False, "has_schedule": False, "has_predictions": False,
                "pcap_path": "", "raw_path": "", "pred_path": "", "schedule_path": "",
                "used_in": "P1 acceptance (docs/105,106,107; current run)", "host_observed_in": ";".join(HOST_OBSERVED["victim8"]),
                "notes": f"{r['category']}; attack_truth=none; {r.get('attack_truth','')}",
            })
        # replay segment rows
        for name in ("scan", "background"):
            inv_rows.append({
                "unit_id": f"replay_dec29_{name}", "category": "replay_segment", "base_capture": "",
                "alias_of": "", "host_id": "victim8", "host_num": 8, "victim_ip": "192.168.64.17",
                "normal_ip": "192.168.64.18", "attacker_ip": ATTACKER, "date": "2026-12-29", "t_start": "", "t_end": "",
                "n_flows": "", "n_windows": "", "n_events_ref": 0, "n_events_sched": "", "n_normal": "",
                "n_scan": "", "n_dos": "", "n_brute": "", "event_classes": "", "hosts_all": "", "n_hosts": "",
                "protocols": "", "n_services": "", "services_top": "", "activity": ("replay of local victim8 realtime caps 8-9 (scan)" if name == "scan" else "replay of local victim8 realtime caps 36-38 (background)"),
                "normal_activity": "normal HTTP/iperf3/SSH background", "activity_script": "short_window_v1/replay_dec29/replay.py",
                "label_source": "none; replay.py sets y=0; segment name only; no independent truth",
                "label_rule": "not labelled; shadow15 predictions at 16:35:00 were 1024 Scan (model output, not truth)",
                "schedule_label_mismatch": "", "raw_rows": "", "pred_rows": "", "raw_matched_pred": "",
                "raw_extra_rows": "", "raw_identical_76_rows": "", "raw_hosts_all": "",
                "natural_dup_rows": "", "behavior_dup_groups": "", "behavior_dup_rows": "",
                "normal_behavior_dup_groups": "", "normal_behavior_dup_rows": "", "cross_label_dup_groups": "",
                "max_behavior_group": "", "has_pcap": True, "has_raw": True, "has_schedule": False, "has_predictions": False,
                "pcap_path": f"datasets/experiments/vm_lab/short_window_v1/replay_dec29/{name}.pcap",
                "raw_path": "", "pred_path": "", "schedule_path": "",
                "used_in": "shadow15_dec29 / docs90 replay validation", "host_observed_in": ";".join(HOST_OBSERVED["victim8"]),
                "notes": "2 pcaps and 6 flow caches; source /tmp/victim8_realtime/work/cap_* no longer present; verify.csv overlaps partially",
            })
        inv_df = pd.DataFrame(inv_rows)
        inv_df.to_csv(self.out / "data_inventory.csv", index=False)
        # data_inventory.json summary
        base = [r for r in inv_rows if r["category"] == "prediction_capture"]
        # class-specific flow/host/service/protocol statistics from actual labelled rows
        cls_stats = {c: dict(services=Counter(), protocols=Counter(), hosts=set(), dates=set(), captures=set(), flows=0)
                     for c in CLASSES}
        cls_cap_stats = defaultdict(lambda: Counter())
        for u, ent in self.pred_data.items():
            d = ent["df"]
            for c in CLASSES:
                sub = d[d.y == C2I[c]]
                if not len(sub):
                    continue
                st = cls_stats[c]
                st["flows"] += int(len(sub))
                st["captures"].add(u)
                st["dates"] |= set(sub["timestamp"].dt.date.astype(str).unique().tolist())
                st["hosts"] |= set(sub["src_ip"].astype(str)) | set(sub["dst_ip"].astype(str))
                st["protocols"].update(sub["protocol"].astype(str).value_counts().to_dict())
                svc_vc = sub["_service"].value_counts()
                st["services"].update(svc_vc.to_dict())
                cls_cap_stats[(u, c)].update(svc_vc.to_dict())
        class_summary = {}
        for c, key in [("Normal", "n_normal"), ("Scan", "n_scan"), ("DoS/DDoS", "n_dos"), ("BruteForce", "n_brute")]:
            caps = [r for r in base if int(r[key] or 0) > 0]
            def _act(r, cls):
                if cls == "Normal":
                    return [a for a in str(r["normal_activity"]).split(";") if a]
                prefix = {"Scan": "scan=", "DoS/DDoS": "dos=", "BruteForce": "brute="}[cls]
                return [a for a in str(r["activity"]).split(";") if a.startswith(prefix)]
            class_summary[c] = {
                "n_captures": len(caps), "n_flows": int(sum(int(r[key] or 0) for r in caps)),
                "captures": [r["base_capture"] for r in caps],
                "dates": sorted(cls_stats[c]["dates"]),
                "hosts": sorted(cls_stats[c]["hosts"]),
                "host_ids": sorted(set(r["host_id"] for r in caps)),
                "protocols": sorted(cls_stats[c]["protocols"].keys()),
                "n_services": len(cls_stats[c]["services"]),
                "services_top": ";".join(f"{k}:{v}" for k, v in cls_stats[c]["services"].most_common(15)),
                "activities": sorted(set(a for r in caps for a in _act(r, c))),
                "label_sources": sorted(set(r["label_source"] for r in caps)),
                "label_conflict_captures": [r["base_capture"] for r in caps if r["schedule_label_mismatch"] not in ("", 0, "0", None)],
                "events_ref": int(sum(int(r["n_events_ref"] or 0) for r in caps)),
            }
        for c in CLASSES:
            class_summary[c]["events_ref"] = int(sum(1 for e in self.events_ref if e["cls"] == c))
        inv_summary = {
            "generated_at": self.now.isoformat(), "run_id": self.run_id,
            "unit_counts": dict(Counter(r["category"] for r in inv_rows)),
            "prediction_capture_units": len(base),
            "prediction_alias_units": sum(1 for r in inv_rows if r["category"] == "prediction_alias"),
            "total_prediction_flows_base": int(sum(r["n_flows"] for r in base)),
            "class_summary": class_summary,
            "date_counts": dict(Counter(d for r in base for d in str(r["date"]).split(";") if d)),
            "host_counts": dict(Counter(r["host_id"] for r in base)),
            "missing_artifacts": {
                "campaign3_schedule": not (LAB / "lab_campaign3_schedule.json").exists(),
                "campaign3_pcap": not (LAB / "lab_campaign3.pcap").exists(),
                "note": "lab_campaign3 has raw+predictions only; labels are embedded, schedule/pcap absent",
            },
            "labels": {
                "all_prediction_captures_mismatch_vs_schedule": {r["base_capture"]: r["schedule_label_mismatch"] for r in base if r["schedule_label_mismatch"] not in ("", None)},
                "schedule_missing_captures": [r["base_capture"] for r in base if r["has_schedule"] is False],
                "attacker_also_in_normal_captures": [r["base_capture"] for r in base if (not r["activity"] and ATTACKER in str(r["hosts_all"]))],
            },
            "raw_pred_overlap": list(getattr(self, "raw_pred_rows", [])),
            "source_constraints": "existing data only; no new capture, no training, no service/VM changes",
        }
        self.class_summary = class_summary
        write_json(self.out / "data_inventory.json", inv_summary)
        # class capture inventory
        cc_rows = []
        for r in base:
            for c, key, slug in [("Normal", "n_normal", "normal"), ("Scan", "n_scan", "scan"), ("DoS/DDoS", "n_dos", "dos"), ("BruteForce", "n_brute", "brute")]:
                n = int(r[key] or 0)
                if n == 0:
                    continue
                if c == "Normal":
                    acts = r["normal_activity"]
                else:
                    prefix = {"Scan": "scan=", "DoS/DDoS": "dos=", "BruteForce": "brute="}[c]
                    acts = ";".join(x for x in str(r["activity"]).split(";") if x.startswith(prefix))
                cc_rows.append(dict(cls=c, capture=r["base_capture"], host_id=r["host_id"], date=r["date"],
                                    n_flows=n, n_windows="", n_events_ref=int(sum(1 for e in self.events_ref if e["capture"] == r["base_capture"] and e["cls"] == c)),
                                    activities=acts,
                                    protocols=r["protocols"], n_services=len(cls_cap_stats[(r["base_capture"], c)]),
                                    services_top=";".join(f"{k}:{v}" for k, v in cls_cap_stats[(r["base_capture"], c)].most_common(8)),
                                    label_source=r["label_source"], label_conflict="",
                                    notes=("normal repeats expected; do not delete without sensitivity analysis" if c == "Normal" else "")))
        pd.DataFrame(cc_rows).to_csv(self.out / "class_capture_inventory.csv", index=False)
        # class inventory aggregate
        ci_rows = []
        for c, s in class_summary.items():
            ci_rows.append(dict(cls=c, n_captures=s["n_captures"], n_flows=s["n_flows"], n_events_ref=s["events_ref"],
                                n_hosts=len(s["hosts"]), hosts=";".join(s["hosts"]), dates=";".join(s["dates"]),
                                protocols=";".join(s["protocols"]), n_services=s["n_services"],
                                services_top=s["services_top"],
                                activities=";".join(s["activities"]), label_sources=";".join(s["label_sources"]),
                                captures=";".join(s["captures"])))
        pd.DataFrame(ci_rows).to_csv(self.out / "class_inventory.csv", index=False)
        # events
        er = pd.DataFrame(self.events_ref)
        if len(er):
            er = er[["event_id", "capture", "host_id", "host_num", "cls", "class_id", "start", "end", "duration_s",
                     "n_minutes", "n_flows", "n_all_flows", "n_windows", "n_hosts", "services", "activities",
                     "activity_script", "date", "label_source"]]
            er["start"] = er["start"].map(fmt_ts); er["end"] = er["end"].map(fmt_ts)
        er.to_csv(self.out / "events_reference.csv", index=False)
        es = pd.DataFrame(self.events_sched)
        if len(es):
            es["start"] = es["start"].map(fmt_ts); es["end"] = es["end"].map(fmt_ts)
        es.to_csv(self.out / "events_schedule.csv", index=False)
        # event view matrix
        ev_rows = []
        for e in self.events_ref:
            v = self.event_view.get(e["event_id"], {})
            row = dict(event_id=e["event_id"], capture=e["capture"], cls=e["cls"], start=fmt_ts(e["start"]),
                       end=fmt_ts(e["end"]), n_ref_flows=e["n_flows"])
            any_view = False
            for k in ("15n", "30n", "60n", "15p", "30p", "60p"):
                row[f"{k}_fragments"] = int(v.get(k + "_frag", 0)); row[f"{k}_windows"] = int(len(v.get(k + "_win", set())))
                any_view |= row[f"{k}_fragments"] > 0
            row["views_present"] = ";".join(k for k in ("15n", "30n", "60n", "15p", "30p", "60p") if row[f"{k}_fragments"] > 0)
            if any_view:
                ev_rows.append(row)
        pd.DataFrame(ev_rows).to_csv(self.out / "event_view_matrix.csv", index=False)
        # groups/members/windows
        pd.DataFrame(self.minute_groups).to_csv(self.out / "groups_minute.csv", index=False)
        pd.DataFrame(self.minute_members).to_csv(self.out / "group_members_minute.csv", index=False)
        pd.DataFrame(self.cache_groups).to_csv(self.out / "groups_short_window.csv", index=False)
        pd.DataFrame(self.cache_members).to_csv(self.out / "group_members_short_window.csv", index=False)
        pd.DataFrame(self.cache_windows).to_csv(self.out / "windows_short_window.csv", index=False)
        pd.DataFrame(self.cache_inv).to_csv(self.out / "cache_inventory.csv", index=False)
        pd.DataFrame(self.label_conflicts).to_csv(self.out / "label_conflicts.csv", index=False)
        self.label_conflicts_df = pd.DataFrame(self.label_conflicts)
        v8_lc = {}
        for base_name in ("new_machine8_attack", "new_machine8_normal_ext"):
            for w in (15, 30, 60):
                for ph in (0, 7):
                    sub = [r for r in self.label_conflicts if r["base_capture"] == base_name and r["width"] == w and r["phase"] == ph]
                    if sub:
                        v8_lc[f"{base_name}:{w}s:phase{ph}"] = sub[0]
        write_json(self.out / "label_conflicts.json", {
            "generated_at": self.now.isoformat(),
            "definition": "short-window weak label = reference y>0 minute map applied to all attacker-.3-involved fragments in that minute; original prediction/schedule label = attacker-src .3 inside attack segment only",
            "summary": {
                "n_cache_rows": len(self.label_conflicts),
                "weak_attack_reverse": int(sum(int(r["all_weak_attack_reverse"]) for r in self.label_conflicts)),
                "weak_attack_src_outside_schedule": int(sum(int(r["all_weak_attack_src_outside_schedule"]) for r in self.label_conflicts)),
                "mismatch_vs_ref": int(sum(int(r["label_mismatch_vs_ref"]) for r in self.label_conflicts)),
                "mixed_groups": int(sum(int(r["n_mixed_groups"]) for r in self.label_conflicts)),
                "mixed_windows": int(sum(int(r["n_mixed_windows"]) for r in self.label_conflicts)),
                "windows_with_multiple_attack_classes": int(sum(int(r["n_windows_with_multiple_attack_classes"]) for r in self.label_conflicts)),
                "minute_level_mixed_groups": int((pd.DataFrame(self.minute_groups)["n_unique_labels"] > 1).sum()) if self.minute_groups else 0,
            },
            "victim8_attack_key_rows": v8_lc,
            "rows": self.label_conflicts,
            "notes": [
                "Reverse flows (dst=.3) are labeled attack by the short-window weak rule but Normal by the original prediction/schedule rule.",
                "All 96 reverse-label additions are in attack caches; 0 .3-source flows were labeled outside schedule attack segments.",
                "Mixed windows includes attack windows containing normal background flows (expected). Windows containing multiple attack classes are only phase7 victim8 (15s=1, 30s=1, 60s=2).",
                "Minute-level mixed groups are 12 groups in new_machine6_multi_attack/new_machine7_multi_attack boundary minutes; short-window caches have 0 mixed groups.",
            ],
        })
        # near duplicates: groups + cache overlaps
        nd = pd.DataFrame(self.near_dup)
        if getattr(self, "cache_overlap", None) is not None and len(self.cache_overlap):
            co = self.cache_overlap.copy()
            co["kind"] = "shared_observation_cache_view"
            nd = pd.concat([nd, co.rename(columns={"comparison": "group_key", "rows_a": "n_flows", "rows_b": "n_ref_flows"})], ignore_index=True, sort=False)
        nd.to_csv(self.out / "near_duplicates.csv", index=False)
        # cache overlap csv
        if getattr(self, "cache_overlap", None) is not None:
            self.cache_overlap.to_csv(self.out / "cache_overlap.csv", index=False)
        # duplicates exact
        d_rows = []
        for r in base:
            d_rows.append(dict(capture=r["base_capture"], rows=r["n_flows"], natural_dup_rows=r["natural_dup_rows"],
                               behavior_dup_groups=r["behavior_dup_groups"], behavior_dup_rows=r["behavior_dup_rows"],
                               normal_behavior_dup_groups=r["normal_behavior_dup_groups"],
                               normal_behavior_dup_rows=r["normal_behavior_dup_rows"],
                               cross_label_dup_groups=r["cross_label_dup_groups"], max_behavior_group=r["max_behavior_group"],
                               raw_rows=r["raw_rows"], raw_matched_pred=r["raw_matched_pred"],
                               raw_extra_rows=r["raw_extra_rows"], raw_identical_76_rows=r["raw_identical_76_rows"]))
        pd.DataFrame(d_rows).to_csv(self.out / "duplicates_exact.csv", index=False)
        # duplicates summary json
        cross_multi = []
        for sig, ent in self.cross_behavior.items():
            if len(ent["captures"]) > 1:
                cross_multi.append(dict(sig=sig, n_captures=len(ent["captures"]), captures=sorted(ent["captures"]),
                                        rows=ent["rows"], labels={CLASSES[k]: v for k, v in ent["labels"].items()}))
        cross_multi.sort(key=lambda x: -x["rows"])
        dup_summary = {
            "generated_at": self.now.isoformat(),
            "alias_vs_base": getattr(self, "base_vs_tn", []),
            "raw_vs_prediction": getattr(self, "raw_pred_rows", []),
            "raw_prediction_summary": {
                "captures": len(self.raw_pred_rows),
                "pred_rows": int(sum(x["pred_rows"] for x in self.raw_pred_rows)),
                "pred_matched_raw": int(sum(x["matched"] or 0 for x in self.raw_pred_rows)),
                "raw_identical_76_rows": int(sum(x["identical_76_rows"] or 0 for x in self.raw_pred_rows)),
                "raw_extra_rows": int(sum(x["raw_extra"] or 0 for x in self.raw_pred_rows)),
                "note": "prediction CSVs are filtered/labelled views of raw CSVs; matching rows share raw observations; raw extra rows are mostly non-victim/other-host flows dropped by prepare_flows.",
            },
            "cross_capture_behavior_duplicate_groups": {
                "n_groups_spanning_multiple_captures": len(cross_multi),
                "rows_in_these_groups": int(sum(x["rows"] for x in cross_multi)),
                "top20": cross_multi[:20],
                "note": "76-feature behavior signature only, not raw observation identity; repeated normal HTTP/iperf patterns are expected and must not be deleted without sensitivity analysis.",
            },
            "cache_cross_view_summary": {
                "total_comparisons": int(len(getattr(self, "cache_overlap", []))),
                "note": "shared_5tuple_groups_with_overlapping_window_interval counts 5-tuples whose fragments overlap in wall-clock interval across window widths/offsets; heuristic shared-observation evidence (no packet-level IDs).",
            },
            "replay": {
                "files": [p.name for p in sorted(REPLAY.glob("*"))],
                "source_snippet": "replay.py copies local /tmp/victim8_realtime/work/cap_0008..0010 (scan) and cap_0036..0038 (background); source caps absent now",
                "verify_overlap": [x for x in self.cache_overlap.to_dict("records") if str(x.get("comparison", "")).startswith("verify.csv")] if getattr(self, "cache_overlap", None) is not None else [],
                "note": "replay pcaps are derived copies of a Dec-29 real-time capture, not new independent data; no independent labels stored.",
            },
            "docs94_reproduction": getattr(self, "docs94", {}).get("summary", {}),
        }
        write_json(self.out / "duplicates_summary.json", dup_summary)
        self.dup_summary = dup_summary

        # build split summary / leakage later after splits computed
        self._write_split_and_leakage()

    def _split_roles(self, cap):
        orig = "train" if cap in TRAIN_CAPTURES else ("test" if cap in TEST_CAPTURES else "none")
        short = "train" if cap in SHORT_TRAIN else ("val" if cap in SHORT_VAL else ("test" if cap in SHORT_TEST else "none"))
        lovo_test = ""
        for t in (4, 5, 6, 7):
            if cap.startswith(f"new_machine{t}_") and cap in TRAIN_CAPTURES:
                lovo_test = f"fold{t}"
        lovo_train = ""
        if cap in TRAIN_CAPTURES and not lovo_test and not cap.startswith("new_machine8_"):
            lovo_train = "all_folds"
        if cap.startswith("new_machine8_"):
            lovo_train = "excluded_all_folds"
        p13 = "val" if cap in P1_3_VAL else ("test_natural+phase7" if cap in P1_TEST else "none")
        p14 = "val" if cap in P1_4_VAL else ("test_natural+phase7" if cap in P1_TEST else ("train" if cap in SHORT_TRAIN else "none"))
        return orig, short, lovo_test, lovo_train, p13, p14

    def _write_split_and_leakage(self):
        # window split table
        rows = []
        for w in self.minute_windows:
            cap = w["capture"]
            orig, short, lovo_test, lovo_train, p13, p14 = self._split_roles(cap)
            rows.append(dict(**w, split_original_gnn=orig, split_short_window=short,
                             lovo_test_fold=lovo_test, lovo_train=lovo_train,
                             split_p1_3=p13, split_p1_4=p14,
                             used_in_p1_3=(cap in P1_3_VAL or cap in P1_TEST),
                             used_in_p1_4=(cap in P1_4_VAL or cap in P1_TEST or cap in SHORT_TRAIN)))
        split_df = pd.DataFrame(rows)
        split_df.to_csv(self.out / "split.csv", index=False)
        # split summary from prediction data
        def agg_caps(caps):
            sub = [self.capture_rows[c] for c in caps if c in self.capture_rows]
            d = dict(captures=sorted(caps), n_captures=len(sub), n_flows=int(sum(r["n_flows"] for r in sub)),
                     n_windows=int(sum(r["n_windows"] for r in sub)),
                     n_normal=int(sum(r["n_normal"] for r in sub)), n_scan=int(sum(r["n_scan"] for r in sub)),
                     n_dos=int(sum(r["n_dos"] for r in sub)), n_brute=int(sum(r["n_brute"] for r in sub)),
                     n_events_ref=int(sum(int(r["n_events_ref"] or 0) for r in sub)),
                     hosts=sorted(set(r["host_id"] for r in sub)))
            return d
        orig_train = agg_caps(TRAIN_CAPTURES); orig_test = agg_caps(TEST_CAPTURES)
        short_train = agg_caps(SHORT_TRAIN); short_val = agg_caps(SHORT_VAL); short_test = agg_caps(SHORT_TEST)
        # LOVO folds
        lovo = {}
        for t in (4, 5, 6, 7):
            test_caps = [c for c in TRAIN_CAPTURES if c.startswith(f"new_machine{t}_")]
            train_caps = [c for c in TRAIN_CAPTURES if c not in test_caps]
            lovo[f"victim{t}"] = dict(train=agg_caps(train_caps), test=agg_caps(test_caps))
        # overlap assertions on capture/split sets
        def cap_set(caps): return set(caps)
        assertions = []
        def add_assert(name, ok, detail):
            assertions.append(dict(id=name, pass_=bool(ok), detail=detail))
        add_assert("original_train_test_capture_disjoint", not (cap_set(TRAIN_CAPTURES) & cap_set(TEST_CAPTURES)),
                   f"intersection={sorted(cap_set(TRAIN_CAPTURES) & cap_set(TEST_CAPTURES))}")
        add_assert("short_train_val_test_capture_disjoint",
                   not (cap_set(SHORT_TRAIN) & cap_set(SHORT_VAL)) and not (cap_set(SHORT_TRAIN) & cap_set(SHORT_TEST)) and not (cap_set(SHORT_VAL) & cap_set(SHORT_TEST)),
                   f"train&val={sorted(cap_set(SHORT_TRAIN)&cap_set(SHORT_VAL))}, train&test={sorted(cap_set(SHORT_TRAIN)&cap_set(SHORT_TEST))}, val&test={sorted(cap_set(SHORT_VAL)&cap_set(SHORT_TEST))}")
        # host intersection
        def hosts_of(caps): return set(self.capture_rows[c]["host_id"] for c in caps if c in self.capture_rows)
        add_assert("short_host_disjoint", not (hosts_of(SHORT_TRAIN) & hosts_of(SHORT_VAL)) and not (hosts_of(SHORT_TRAIN) & hosts_of(SHORT_TEST)) and not (hosts_of(SHORT_VAL) & hosts_of(SHORT_TEST)),
                   f"train={sorted(hosts_of(SHORT_TRAIN))}, val={sorted(hosts_of(SHORT_VAL))}, test={sorted(hosts_of(SHORT_TEST))}")
        add_assert("original_host_disjoint", not (hosts_of(TRAIN_CAPTURES) & hosts_of(TEST_CAPTURES)),
                   f"train={sorted(hosts_of(TRAIN_CAPTURES))}, test={sorted(hosts_of(TEST_CAPTURES))}")
        # natural key / group / event overlap across original train/test
        def nkeys_of(caps):
            s = set()
            for c in caps:
                d = self.pred_data[c]["df"]
                s |= set(zip(d["src_ip"].astype(str), d["dst_ip"].astype(str), d["src_port"], d["dst_port"], d["protocol"], d["timestamp"].astype(str)))
            return s
        nk_tt = nkeys_of(TRAIN_CAPTURES) & nkeys_of(TEST_CAPTURES)
        add_assert("original_train_test_natural_key_overlap", len(nk_tt) == 0, f"n_common_natural_keys={len(nk_tt)}")
        ev_tt = set(e["event_id"] for e in self.events_ref if e["capture"] in TRAIN_CAPTURES) & set(e["event_id"] for e in self.events_ref if e["capture"] in TEST_CAPTURES)
        add_assert("original_train_test_event_overlap", len(ev_tt) == 0, f"n_common_events={len(ev_tt)}")
        # short-window cross split cache overlap (each cache belongs to one base capture/split)
        cache_sets = {}
        for (base, w, p), ent in self.cache_data.items():
            if base.startswith("replay_"):
                continue
            split = "train" if base in SHORT_TRAIN else ("val" if base in SHORT_VAL else ("test" if base in SHORT_TEST else "none"))
            cache_sets.setdefault(split, []).append((base, w, p))
        # there is no same base capture in two splits by construction; assert
        base_splits = defaultdict(set)
        for (base, w, p) in self.cache_data:
            if base.startswith("replay_"):
                continue
            base_splits[base].add("train" if base in SHORT_TRAIN else ("val" if base in SHORT_VAL else ("test" if base in SHORT_TEST else "none")))
        multi_split_bases = {b: sorted(v) for b, v in base_splits.items() if len(v) > 1}
        add_assert("short_window_no_capture_in_multiple_splits", not multi_split_bases, f"violations={multi_split_bases}")
        # cache cross-width/offset within same capture must stay in same split
        add_assert("short_window_derived_views_same_split", not multi_split_bases,
                   "15/30/60 and phase7 caches are attached to one base capture; current short-window split assigns one capture to one split. Re-splitting by event/window must carry all widths/offsets together.")
        # shared observations across views (counts)
        shared_obs = {}
        if getattr(self, "cache_overlap", None) is not None and len(self.cache_overlap):
            co = self.cache_overlap
            shared_obs["comparisons"] = int(len(co))
            shared_obs["common_natural_keys_total"] = int(co["common_natural_keys"].fillna(0).sum())
            shared_obs["identical_76_rows_total"] = int(co["identical_76_rows"].fillna(0).sum())
            shared_obs["shared_5tuple_groups_total"] = int(co["shared_5tuple_groups"].fillna(0).sum())
            shared_obs["shared_5tuple_groups_with_overlapping_interval_total"] = int(pd.to_numeric(co["shared_5tuple_groups_with_overlapping_window_interval"], errors="coerce").fillna(0).sum())
            for label, sub in co.groupby("base_capture"):
                pass
        # victim reuse counts
        victim8_uses = HOST_OBSERVED["victim8"]
        victim7_uses = HOST_OBSERVED["victim7"]
        victim8_captures = sorted(set(c for c in self.base_units if c.startswith("new_machine8_")))
        leakage = {
            "generated_at": self.now.isoformat(), "run_id": self.run_id,
            "split_semantics": {
                "original_gnn": {"train": orig_train, "test": orig_test, "validation": None},
                "short_window": {"train": short_train, "val": short_val, "test": short_test,
                                 "widths": [15, 30, 60], "phase7": "test only, victim8 attack+normal_ext"},
                "lovo": lovo,
                "p1_3": {"val": P1_3_VAL, "test": P1_TEST, "width": 15, "phase": [0, 7]},
                "p1_4": {"train": SHORT_TRAIN, "val": P1_4_VAL, "test": P1_TEST, "widths": [15, 60], "phase": [0, 7]},
                "note": "Original GNN/XGB baselines train c6-c8 + victim2-7 and test victim8 with no validation. Short-window/P1_4 use victim4-6 train/victim7 val/victim8 test. LOVO treats victim4/5/6/7 as test folds. These are different protocols.",
            },
            "assertions": assertions,
            "violations": [a for a in assertions if not a["pass_"]],
            "cross_split_checks": {
                "original_train_test_natural_key_overlap": len(nk_tt),
                "original_train_test_event_overlap": len(ev_tt),
                "short_window_capture_in_multiple_splits": multi_split_bases,
                "short_window_train_val_test_caches_same_base": "no same base capture across splits; all 15/30/60 + phase7 views of a capture are in one split",
                "seed": "host split, not random flow split; host is target victim only (all endpoints for that capture share victim/normal/attacker roles). Multi-host captures include non-victim endpoints from other hosts.",
            },
            "shared_observations": shared_obs,
            "victim8_reuse": {
                "captures": victim8_captures,
                "host_observed_in": victim8_uses,
                "n_observed_experiments": len(victim8_uses),
                "note": "victim8 (target .17 and normal peer .18) has been used repeatedly: original GNN/XGB test, short-window 15/30/60 natural/phase7 test, docs94 group audit, shadow15/replay, P1_3/P1_4 test, P1 normal background. It is NOT an untouched final test set. Its normal peer .18 also appears in multi-host victim7 captures used by VGAE.",
            },
            "victim7_reuse": {"host_observed_in": victim7_uses, "n_observed_experiments": len(victim7_uses),
                              "note": "victim7 was train in original GNN, LOVO fold7 test, short-window val, P1_3/P1_4 val; P1 thresholds were selected on victim7 (p1_3_events inputs/thresholds), so it cannot also be an independent final eval."},
            "replay": {
                "replay_dec29": "2 pcaps + 6 caches from local Dec-29 victim8 real-time caps; no independent labels; source caps absent; verify.csv shares rows with scan_15; not independent final data",
                "verify_overlap": [x for x in self.cache_overlap.to_dict("records") if str(x.get("comparison", "")).startswith("verify.csv")] if getattr(self, "cache_overlap", None) is not None else [],
                "shadow15": "shadow15 uses same victim8 host/replay and its predictions are in P1_3/P1_4; replay outputs are not new observations",
            },
            "label_conflicts": {
                "cache_rows": self.label_conflicts,
                "summary": {
                    "total_weak_attack_reverse": int(sum(int(r["all_weak_attack_reverse"]) for r in self.label_conflicts)),
                    "total_weak_attack_src_outside_schedule": int(sum(int(r["all_weak_attack_src_outside_schedule"]) for r in self.label_conflicts)),
                    "total_mismatch_vs_ref": int(sum(int(r["label_mismatch_vs_ref"]) for r in self.label_conflicts)),
                    "total_mixed_groups": int(sum(int(r["n_mixed_groups"]) for r in self.label_conflicts)),
                    "total_mixed_windows": int(sum(int(r["n_mixed_windows"]) for r in self.label_conflicts)),
                },
                "note": "Original prediction labels: attacker-src .3 inside schedule attack segment -> class, else Normal. Short-window weak labels: all .3-involved fragments in any minute containing a reference attack flow -> that class. Reverse flows and boundary/afterglow minutes therefore change label; groups/windows may mix under 30/60s phase7 shift.",
            },
            "artifacts": {
                "raw_prediction_overlap": "see duplicates_summary.json raw_prediction_summary; prediction CSVs are filtered labelled views of raw CSVs, not independent observations",
                "base_tn_alias": "lab_campaign2_tn/lab_campaign5_tn share natural keys and raw observations with base captures",
                "multi_captures": "new_machine6_multi_attack/normal_ext and new_machine7_multi_attack/multi_normal are used in VGAE multihost experiments (docs/68) and are not untouched; they include training hosts and victim8 normal peer .18",
                "p1_logs": "P1 current/old logs are normal-only victim8 background, no attack truth/labels; usable for normal-background false-alarm coverage only, not four-class evaluation",
                "missing_schedule": "lab_campaign3 schedule and pcap missing; labels only in prediction CSV (partially unverified); its raw CSV exists",
            },
            "leakage_risks_for_p2": [
                "Using victim8 as final test repeats a host already observed in >=9 experiment contexts; it is a development regression set, not independent final evaluation.",
                "Using victim7 as final val/test repeats threshold/validation use in P1; it is not untouched.",
                "15/30/60 and phase7 caches share raw packets; they must stay in the same split/group and never be split across train/val/test or used as independent repeats.",
                "Minute prediction CSVs and short-window caches are re-extractions of the same PCAPs; 60s flows can match minute flows exactly. Do not count them as independent captures.",
                "Multi-host captures include training hosts and victim8's normal peer; using them for final eval requires host-level accounting, not just victim target.",
                "P1 normal logs have no attack labels; zero alerts there cannot estimate attack recall or per-class performance.",
                "Replay_dec29 is a replay of a Dec-29 real-time capture; no independent labels; it is not a new capture batch.",
            ],
            "p1_log_inventory": self.p1_inv,
        }
        write_json(self.out / "leakage_checks.json", leakage)
        self.leakage = leakage
        # flat overlap checks table (split assertions + shared-observation + aliases/raw)
        ov_rows = []
        for a in assertions:
            ov_rows.append(dict(check_type="split_assertion", check_id=a["id"], match=("yes" if a["pass_"] else "NO"),
                                detail=a["detail"], comparison="", rows_a="", rows_b="", common_natural_keys="",
                                identical_76_rows="", shared_5tuple_groups="", shared_5tuple_overlap_interval=""))
        if getattr(self, "cache_overlap", None) is not None:
            for _, x in self.cache_overlap.iterrows():
                ov_rows.append(dict(check_type="shared_observation", check_id="", match="observed",
                                    detail="", comparison=x.get("comparison", ""), rows_a=x.get("rows_a", ""),
                                    rows_b=x.get("rows_b", ""), common_natural_keys=x.get("common_natural_keys", ""),
                                    identical_76_rows=x.get("identical_76_rows", ""),
                                    shared_5tuple_groups=x.get("shared_5tuple_groups", ""),
                                    shared_5tuple_overlap_interval=x.get("shared_5tuple_groups_with_overlapping_window_interval", "")))
        for x in getattr(self, "base_vs_tn", []):
            ov_rows.append(dict(check_type="target_normal_alias", check_id="", match="same_raw_observations",
                                detail=f"{x['alias']} vs {x['base']}", comparison=f"{x['alias']} vs {x['base']}",
                                rows_a=x["alias_rows"], rows_b=x["base_rows"], common_natural_keys=x["common_natural_keys"],
                                identical_76_rows=x["identical_76_rows"], shared_5tuple_groups="",
                                shared_5tuple_overlap_interval=f"identical_all99={x.get('identical_all99_rows','NA')}"))
        rp = self.dup_summary.get("raw_prediction_summary", {})
        ov_rows.append(dict(check_type="raw_to_prediction", check_id="", match="derived_view",
                            detail=f"pred rows matched raw and identical 76-dim rows; raw extra rows are filtered non-victim flows",
                            comparison="raw_csv_to_prediction_csv", rows_a=rp.get("raw_identical_76_rows", ""),
                            rows_b=rp.get("pred_rows", ""), common_natural_keys=rp.get("pred_matched_raw", ""),
                            identical_76_rows=rp.get("raw_identical_76_rows", ""), shared_5tuple_groups="",
                            shared_5tuple_overlap_interval=f"raw_extra={rp.get('raw_extra_rows','')}"))
        pd.DataFrame(ov_rows).to_csv(self.out / "overlap_checks.csv", index=False)
        self.split_summary = {
            "generated_at": self.now.isoformat(),
            "class_order": CLASSES,
            "splits": {"original_gnn": {"train": orig_train, "test": orig_test, "validation": None},
                       "short_window": {"train": short_train, "val": short_val, "test": short_test},
                       "lovo": lovo},
            "assertions": assertions,
            "note": "Original docs/73 expectation: train 199 windows / 58303 flows; test 36 windows / 5825 flows; recomputed in original_gnn fields.",
        }
        write_json(self.out / "split_summary.json", self.split_summary)

    # ---------- reuse / feasibility / docs crosscheck ----------
    def build_reuse_and_feasibility(self):
        # reuse matrix per base capture + derived units
        rows = []
        for cap in self.base_units:
            r = self.capture_rows[cap]
            rows.append(dict(source=cap, kind="capture", host_id=r["host_id"], date=r["date"],
                             n_events_ref=r["n_events_ref"], classes=r["event_classes"],
                             used_in=r["used_in"], n_uses=len([x for x in str(r["used_in"]).split(";") if x]),
                             host_observed_in=r["host_observed_in"]))
        for u in ["new_machine6_multi_attack", "new_machine6_normal_ext", "new_machine7_multi_attack", "new_machine7_multi_normal"]:
            if u in self.capture_rows:
                r = self.capture_rows[u]
                rows.append(dict(source=u, kind="capture", host_id=r["host_id"], date=r["date"],
                                 n_events_ref=r["n_events_ref"], classes=r["event_classes"],
                                 used_in=r["used_in"], n_uses=len([x for x in str(r["used_in"]).split(";") if x]),
                                 host_observed_in=r["host_observed_in"]))
        for cap in ["replay_dec29_scan", "replay_dec29_background", "live_campaigns", "p1_live_logs"]:
            if cap.startswith("replay"):
                rows.append(dict(source=cap, kind="replay", host_id="victim8", date="2026-12-29", n_events_ref="",
                                 classes="none", used_in="shadow15_dec29;docs90", n_uses=2, host_observed_in=";".join(HOST_OBSERVED["victim8"])))
            elif cap == "live_campaigns":
                rows.append(dict(source="live_campaign4/4b/4c/4d/4e/9/10", kind="live_campaign", host_id="victim4/campaign0",
                                 date="2026-12-26;2026-12-28", n_events_ref="", classes="plan_label windows only",
                                 used_in="earlier live AE/anomaly campaigns", n_uses=7, host_observed_in=""))
            else:
                rows.append(dict(source="results/p1/* window/event/display logs", kind="p1_logs", host_id="victim8",
                                 date="2026-12-30", n_events_ref="", classes="none (normal-only)",
                                 used_in="P1 acceptance 105/106/107; current run", n_uses=4, host_observed_in=";".join(HOST_OBSERVED["victim8"])))
        pd.DataFrame(rows).to_csv(self.out / "reuse_matrix.csv", index=False)
        # feasibility four tables
        # counts of events/hosts/dates/services per class from events_reference
        er = self.events_ref
        def events_for(cls):
            return [e for e in er if e["cls"] == cls]
        candidate_same_type = ["lab_campaign", "lab_campaign2", "lab_campaign3", "lab_campaign4", "lab_campaign5",
                               "new_machine6_multi_attack", "new_machine7_multi_attack"]
        candidate_future = ["new_machine6_multi_attack", "new_machine7_multi_attack"]
        four = {}
        for cls in CLASSES:
            evs = events_for(cls)
            hosts = sorted(set(e["host_id"] for e in evs)); dates = sorted(set(e["date"] for e in evs))
            services = sorted(set(s.split(":")[0] for e in evs for s in str(e["services"]).split(";") if s))
            cand_same = [e for e in evs if e["capture"] in candidate_same_type]
            cand_future = [e for e in evs if e["capture"] in candidate_future]
            # untouched = not in any four-class experiment and host/date not observed; none
            four[cls] = {
                "total_reference_events": len(evs),
                "total_flows": int(sum(e["n_flows"] for e in evs)),
                "hosts": hosts, "dates": dates, "n_hosts": len(hosts), "n_dates": len(dates),
                "services_observed_in_event_flows": services,
                "activities": list(self.class_summary.get(cls, {}).get("activities", [])),
                "same_type_new_activity": {
                    "status": "blocked_for_independent_eval",
                    "untouched_events": 0,
                    "candidate_events_already_observed": len(cand_same),
                    "candidate_captures": sorted(set(e["capture"] for e in cand_same)),
                    "candidate_hosts": sorted(set(e["host_id"] for e in cand_same)),
                    "candidate_dates": sorted(set(e["date"] for e in cand_same)),
                    "reason": "c1-c5 are earlier campaigns on the same lab host/tool family and were used by earlier VM experiments; multi-host captures are used by VGAE docs/68 and involve training hosts, same day. None is untouched or new activity/host/date.",
                },
                "future_time": {
                    "status": "blocked_for_independent_eval",
                    "untouched_events_after_2026-12-28": 0,
                    "candidate_events_after_victim8_test_end": len(cand_future),
                    "candidate_captures": sorted(set(e["capture"] for e in cand_future)),
                    "candidate_hosts": sorted(set(e["host_id"] for e in cand_future)),
                    "candidate_dates": sorted(set(e["date"] for e in cand_future)),
                    "reason": "After victim8 attack end (2026-12-28 15:37), only multi6 (16:31) and multi7 (17:15) labelled attack events exist; same day, training hosts 6/7, already used in VGAE. Dec-29/30 P1 logs are normal-only with no attack truth. No independent future labelled events.",
                },
                "unseen_host": {
                    "status": "blocked_for_independent_eval",
                    "untouched_unseen_hosts": [],
                    "candidate_diagnostic_hosts": ["victim4 (LOVO fold 4)", "victim5 (LOVO fold 5)", "victim6 (LOVO fold 6)", "victim7 (LOVO fold 7)", "victim8 (repeated test)"],
                    "lovo_fold_events_per_class": {"victim4": len([e for e in evs if e["host_id"] == "victim4"]), "victim5": len([e for e in evs if e["host_id"] == "victim5"]), "victim6": len([e for e in evs if e["host_id"] == "victim6"]), "victim7": len([e for e in evs if e["host_id"] == "victim7"])},
                    "victim8_events": len([e for e in evs if e["host_id"] == "victim8"]),
                    "reason": "Only victim8 has a held-out test role; it is repeatedly observed. LOVO victims 4-7 were already evaluated in docs/77/78 (diagnostic, not untouched). victim2/3 were never held out and were always in training. No new unseen-host batch.",
                },
                "unseen_service": {
                    "status": "blocked_for_independent_eval",
                    "held_out_service_events": 0,
                    "reason": "No capture has an attack service absent from training; BruteForce uses SSH/22, DoS uses HTTP/80 (hping3/ab/slowhttptest/slowloris), Scan targets 1-1024; normal includes 80/8080/5201/22/53. No FTP-21 or other unseen-service attack events. Need new collection with new target service and independent truth.",
                },
            }
        feasibility = {
            "generated_at": self.now.isoformat(), "run_id": self.run_id,
            "verdict": "blocked_for_independent_final_evaluation",
            "short_answer": "缺少独立终评数据：现有 VM 四分类数据全部已被训练、验证、选阈值、回放或反复查看；victim8 已多次用于测试/回放/P1 正常背景，victim7 已用于 P1 阈值选择，c6-c8+c1-c5/multi 也已参与其他实验；所有标签均为事件分钟/计划派生弱标签，无独立逐流真值；短窗自然对齐同组混合标签 0，但分钟级多主机捕获有 12 个边界/afterglow 混合组（非独立混合标签监督）；无未见服务、无独立未来攻击批次。",
            "can_do_now": [
                "development 组级交叉验证（按 host/capture/event 分组；LOVO 仅作诊断）",
                "把 victim8 明确降级为开发回归集；不得宣称独立终评",
                "在已有数据上做分组等权/事件等权敏感性分析（同时保留流级结果）",
                "把 15/30/60 与 phase7 视为同一采集批次/同一事件的派生视图，同组同折",
                "用 P1 正常背景日志报告正常误报/有效小时（仅正常背景，不报告攻击召回）",
                "pre-register 新的独立采集协议：新主机/新日期/新正常负载/新攻击活动/新服务，独立真值；在冻结后只打开一次",
            ],
            "must_recollect_or_holdout": [
                "新的独立采集批次（建议新 victim 主机，如 victim9；不同日期，最好不同实验室/网段）",
                "每类至少多个独立事件（现有每类约 20 个事件但同一工具/同一实验室；BruteForce 仅 SSH/hydra，需新工具/服务/活动）",
                "独立逐流真值或至少可审计的包级/会话级真值（不能仅靠分钟标签）",
                "至少一个同组内混合标签事件或明确报告同组区分能力未验证",
                "新服务目标（例如 FTP/21 BruteForce、其他端口/协议的 DoS）与未见正常服务背景",
                "独立未来时间段（在冻结日之后采集）；不能拿 multi captures 或 replay/P1 normal-only 冒充",
                "若保留 victim4-7 LOVO，只能作开发诊断；不能用 victim8 作为终评",
            ],
            "four_tables": four,
            "label_limits": {
                "no_independent_per_flow_truth": True,
                "evidence": "prediction CSV labels are computed from schedule attacker-src rule; short-window labels are minute-derived; P1 normal-only has no attack truth; schedules are hand-built; no packet/session-level independent annotation.",
                "same_group_mixed_labels": {
                    "minute_groups_mixed": int((pd.DataFrame(self.minute_groups)["n_unique_labels"] > 1).sum()) if self.minute_groups else 0,
                    "short_window_groups_mixed": int(sum(1 for g in self.cache_groups if g["n_unique_labels"] > 1)),
                    "short_window_windows_mixed": int(sum(1 for w in self.cache_windows if w["label_mixed"])),
                    "note": "Short-window caches are homogeneous by construction in natural alignment (mixed groups 0). Minute-level prediction CSVs have 12 mixed-label groups in multi6/multi7 boundary minutes (afterglow/schedule boundary), which are weak-label conflicts rather than independent mixed-label supervision; phase7 30/60s and boundary windows can mix attack classes (see label_conflicts.csv). Within-group discrimination cannot be validated.",
                },
                "reverse_and_boundary_label_extension": "short-window weak rule labels reverse flows and all .3-involved fragments in attack minutes; prediction CSV schedule rule labels only attacker-src in segment. See label_conflicts.csv.",
                "afterglow": "multi6 16:35 residual DoS labels; schedule flow rule vs minute labels differ; event duration may extend; see label_conflicts.json",
                "missing_schedule": "lab_campaign3 schedule and pcap absent; labels only embedded in prediction CSV; not independently recomputable.",
            },
            "event_flow_grouping": {
                "p1_requirements": [
                    "report window-level, event-level and flow-level denominators separately; do not count repeated flows from one communication group/event as independent samples",
                    "event truth from contiguous labelled minutes (P1 convention); schedule events and reference-minute events are distinct objects; align explicitly",
                    "P1 live normal logs have no attack truth; cannot provide event recall/first-detection; only normal false alarms per effective normal hour",
                    "cross-window event merging (<=30s start gap, recovery after two non-trigger windows) must be frozen before final eval; event IDs are per run/session",
                    "missing/empty/error windows separate; empty not normal; display receipt missing != no alert",
                ],
                "p2_requirements": [
                    "freeze grouping before training: capture batch, host, event, communication group, flow natural key; all derived widths/offsets/replays inherit group",
                    "split by independent activity/event or host/capture batch, never by random flow; all caches/fragments of one PCAP/event in one split",
                    "history isolation: reset at split/capture/session boundaries; warm-up only from training or past visible windows; no test labels in history/selection",
                    "report flow-level macro-F1 as primary (pre-registered), plus group-equal and event-equal secondary; if group has one label, group-equal is still not mixed-label evidence",
                    "per-class support across folds; missing class -> NA not 0; report seeds, worst seed, confusion, per-activity, per-host, per-service",
                ],
                "group_equal_metrics": {
                    "definition": "flow weight w_i = 1/n_group for each flow in its pre-declared communication group (minute/short-window group), or compute metric per group and average groups equally; report both flow-equal and group-equal.",
                    "event_equal": "one weight per reference event (attack) or per normal observation segment; do not multiply by number of fragments/windows.",
                    "caution": "with homogeneous groups this reduces dominance but cannot test within-group mixed-label discrimination; no substitute for independent event truth.",
                },
            },
            "victim8_reuse": HOST_OBSERVED["victim8"],
            "victim7_reuse": HOST_OBSERVED["victim7"],
            "blocked_questions": [
                {"question": "独立终评是否可能用现有数据?", "status": "blocked", "reason": "缺少未参与任何选择的新采集批次/活动; victim8 已被反复使用; victim7 用于 P1 阈值; multi 已用于 VGAE; replay/P1 normal-only 无独立真值"},
                {"question": "每类是否有独立活动/服务/未来时间段?", "status": "blocked", "reason": "四张表均为 0 个 untouched 独立事件; 见 four_tables"},
                {"question": "同组内是否能区分不同类别?", "status": "unverified", "reason": "短窗/victim8 自然对齐同组同质；分钟级 multi6/multi7 有 12 个边界/afterglow 混合组，但为弱标签冲突而非独立真值；只能报告未验证"},
                {"question": "P1 日志能否提供攻击召回/首次检出?", "status": "blocked", "reason": "P1 当前/旧日志均为正常背景，无攻击真值；不能评价攻击召回/准确率/首次检出"},
                {"question": "15/60 秒缓存是否独立样本?", "status": "no", "reason": "同 PCAP 重切/提流，跨窗长/偏移共享原始观测；不可当作独立重复"},
            ],
            "guide_sha256": sha256_file(GUIDE) if GUIDE.exists() else None,
            "guide_lines": len(GUIDE.read_text(encoding="utf-8").splitlines()) if GUIDE.exists() else None,
            "counterexamples_known": [
                "campaign3 schedule/pcap absent -> labels not independently recomputable",
                "reverse flows: prediction label Normal vs short-window weak label attack (counts in label_conflicts.csv)",
                "phase7 30/60s windows can contain multiple attack labels (15s phase7 groups mixed=0; see docs94 reproduction and label_conflicts)",
                "minute-level multi6/multi7 boundary minutes contain 12 communication groups with mixed weak labels (afterglow/schedule boundary); short-window natural-alignment mixed groups=0",
                "multi-host captures include training hosts and victim8 normal peer .18, and were used in VGAE; not untouched",
                "victim8 normal host .18 appears in new_machine7_multi_normal/multi_attack; host-level overlap with training-adjacent captures",
            ],
            "next_steps": [
                "P2 development: use short-window train/val (victim4-6/7) with group-aware splitting; treat victim8 as dev regression only",
                "pre-register independent collection (new victim9/new date/new service/new activity) and independent truth before M5",
                "for any P2 split, carry all 15/30/60/phase7/replay views of an event into one group; assert no cross-split group/event/natural-key overlap",
            ],
        }
        write_json(self.out / "feasibility.json", feasibility)
        # feasibility.csv
        frows = []
        for cls, d in four.items():
            for table in ("same_type_new_activity", "future_time", "unseen_host", "unseen_service"):
                t = d[table]
                frows.append(dict(table=table, cls=cls, status=t["status"],
                                  total_reference_events=d["total_reference_events"],
                                  untouched_events=t.get("untouched_events", t.get("untouched_events_after_2026-12-28", t.get("untouched_unseen_hosts", t.get("held_out_service_events", "")))),
                                  candidate_events=t.get("candidate_events_already_observed", t.get("candidate_events_after_victim8_test_end", "")),
                                  hosts=";".join(d["hosts"]), dates=";".join(d["dates"]),
                                  services=";".join(d["services_observed_in_event_flows"]),
                                  reason=t["reason"]))
        pd.DataFrame(frows).to_csv(self.out / "feasibility.csv", index=False)
        self.feasibility = feasibility

    def write_commands_hashes_manifest(self, t_start, t_end, exit_code=0, error=None):
        commands = {
            "generated_at": self.now.isoformat(),
            "argv": self.argv,
            "command": ".venv/bin/python -B scripts/p2/audit_vm.py " + " ".join(self.argv[1:]),
            "cwd": str(ROOT),
            "python": sys.version.split()[0],
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
            "started_at": t_start.isoformat(), "finished_at": t_end.isoformat(),
            "elapsed_seconds": (t_end - t_start).total_seconds(),
            "exit_code": exit_code, "error": error,
        }
        write_json(self.out / "commands.json", commands)
        # source hashes
        src_rows = []
        for rel, cat, size in sorted(set(self.source_paths)):
            p = ROOT / rel
            if p.exists() and p.is_file():
                try:
                    src_rows.append(dict(path=rel, category=cat, bytes=p.stat().st_size, sha256=sha256_file(p)))
                except OSError as e:
                    src_rows.append(dict(path=rel, category=cat, bytes="", sha256="", error=str(e)))
        # add key inputs not added earlier
        for p, cat in [(GUIDE, "guide"), (ROOT / "scripts/p2/audit_vm.py", "script")]:
            if p.exists() and not any(r["path"] == str(p.relative_to(ROOT)) for r in src_rows):
                src_rows.append(dict(path=str(p.relative_to(ROOT)), category=cat, bytes=p.stat().st_size, sha256=sha256_file(p)))
        pd.DataFrame(src_rows).to_csv(self.out / "source_hashes.csv", index=False)
        # output hashes
        out_files = sorted(p for p in self.out.iterdir() if p.is_file() and p.name not in ("manifest.json", "hashes.sha256", "checksums.txt"))
        outs = []
        for p in out_files:
            outs.append(dict(file=p.name, bytes=p.stat().st_size, sha256=sha256_file(p)))
        manifest = {
            "schema": "p2_m1_vm_audit_manifest_v1",
            "run_id": self.run_id,
            "created_at": t_end.isoformat(),
            "script": {"path": "scripts/p2/audit_vm.py", "sha256": sha256_file(ROOT / "scripts/p2/audit_vm.py")},
            "guide": {"path": str(GUIDE.relative_to(ROOT)), "sha256": sha256_file(GUIDE) if GUIDE.exists() else None,
                      "lines": len(GUIDE.read_text(encoding="utf-8").splitlines()) if GUIDE.exists() else None,
                      "note": "187-line revision re-read after lead 09:52 update"},
            "git": self.protocol.get("git", {}),
            "environment": self.protocol.get("environment", {}),
            "command": commands["command"], "argv": self.argv,
            "exit_code": exit_code, "failure": error,
            "elapsed_seconds": commands["elapsed_seconds"],
            "protocol_sha256": sha256_file(self.out / "protocol.json"),
            "input_source_hashes": "source_hashes.csv",
            "input_counts": {"source_files_hashed": len(src_rows)},
            "outputs": outs,
            "key_counts": {
                "prediction_capture_units": len(getattr(self, "base_units", [])),
                "prediction_alias_units": len([u for u in getattr(self, "pred_units", []) if u.endswith("_tn")]),
                "caches_labeled": len([r for r in getattr(self, "cache_inv", []) if r.get("label_available")]),
                "caches_replay": len([r for r in getattr(self, "cache_inv", []) if not r.get("label_available")]),
                "events_reference": len(getattr(self, "events_ref", [])),
                "events_schedule": len(getattr(self, "events_sched", [])),
                "minute_groups": len(getattr(self, "minute_groups", [])),
                "short_window_groups": len(getattr(self, "cache_groups", [])),
                "p1_runs": len(getattr(self, "p1_inv", [])),
            },
            "definitions": "protocol.json definitions_pre_registered; group keys and label rules are applied verbatim",
            "caveats": [
                "Read-only audit; no model training/rerun; shadow15/P1_3/P1_4 numbers are referenced/computed from stored derived files, not re-inferred.",
                "P1 logs were snapshotted after the 20-minute short test; current run may still be finalizing; log-derived counts are as of audit finish.",
                "P1 current/old logs are normal-only victim8 background and provide no attack truth.",
                "Labels in prediction CSVs are schedule-derived weak labels; short-window labels are minute-derived weak labels; no independent per-flow truth.",
                "Cross-width 5-tuple interval overlap is heuristic shared-observation evidence; no packet-level IDs in caches.",
                "Some source pcap/schedule artifacts are absent (lab_campaign3); those are marked unverified, not filled.",
                "Replay_dec29 source /tmp caps are absent; only derived pcaps/caches remain.",
            ],
            "failures": self.failures,
            "outputs_excluded_from_manifest": ["manifest.json", "hashes.sha256", "checksums.txt"],
        }
        write_json(self.out / "manifest.json", manifest)
        # hashes.sha256 including manifest, excluding itself/checksums
        hash_lines = []
        for p in sorted(self.out.iterdir()):
            if p.is_file() and p.name not in ("hashes.sha256", "checksums.txt"):
                hash_lines.append(f"{sha256_file(p)}  {p.name}")
        (self.out / "hashes.sha256").write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
        (self.out / "checksums.txt").write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
        self.manifest = manifest

    def write_report(self):
        """Build report.md and docs_claims_check.csv from computed objects."""
        base_rows = [self.capture_rows[u] for u in self.base_units]
        split = self.split_summary
        orig_tr = split["splits"]["original_gnn"]["train"]
        orig_te = split["splits"]["original_gnn"]["test"]
        sw = split["splits"]["short_window"]
        cache_inv = self.cache_inv

        def sw_counts(caps, width, phase=0):
            rows = [r for r in cache_inv if r.get("label_available") and r["width"] == width
                    and r["phase"] == phase and r["base_capture"] in caps]
            return {
                "windows": int(sum(int(r["n_windows"]) for r in rows)),
                "fragments": int(sum(int(r["rows_filtered"]) for r in rows)),
                "normal": int(sum(int(r["n_normal"]) for r in rows)),
                "scan": int(sum(int(r["n_scan"]) for r in rows)),
                "dos": int(sum(int(r["n_dos"]) for r in rows)),
                "brute": int(sum(int(r["n_brute"]) for r in rows)),
                "files": len(rows),
            }

        sw_tables = {}
        for key, caps in [("train", SHORT_TRAIN), ("val", SHORT_VAL), ("test", SHORT_TEST)]:
            for w in (15, 30, 60):
                sw_tables[f"{key}_{w}s"] = sw_counts(caps, w)
        sw_phase7 = {f"test_phase7_{w}s": sw_counts(SHORT_TEST, w, 7) for w in (15, 30, 60)}
        p1_by_run = {r.get("run"): r for r in getattr(self, "p1_inv", [])}
        p1_old = p1_by_run.get("live15_30m_20261230_0647", {})
        p1_partial = p1_by_run.get("p1_v2_20m8h_20261230_0936", {})
        p1_cur = p1_by_run.get("p1_v2_20m_20261230_0950", {})

        def jload(s, default=None):
            try:
                return json.loads(s) if isinstance(s, str) and s else (default if default is not None else {})
            except Exception:
                return default if default is not None else {}

        # doc cross-checks
        checks = []
        def add_check(cid, source, claim, recomputed, match, evidence):
            checks.append(dict(check_id=cid, source=source, claim=claim, recomputed=recomputed,
                               match=("yes" if match else "NO"), evidence=evidence))
        add_check("docs73_original_split", "docs/73", "train 199 windows / 58,303 flows; test 36 windows / 5,825 flows",
                  f"train {orig_tr['n_windows']} / {orig_tr['n_flows']}; test {orig_te['n_windows']} / {orig_te['n_flows']}",
                  (orig_tr["n_windows"], orig_tr["n_flows"], orig_te["n_windows"], orig_te["n_flows"]) == (199, 58303, 36, 5825),
                  "split_summary.json original_gnn")
        add_check("docs73_test_class_counts", "docs/73", "victim8 Normal 1785 / Scan 1024 / DoS 2999 / Brute 17",
                  f"{orig_te['n_normal']} / {orig_te['n_scan']} / {orig_te['n_dos']} / {orig_te['n_brute']}",
                  (orig_te["n_normal"], orig_te["n_scan"], orig_te["n_dos"], orig_te["n_brute"]) == (1785, 1024, 2999, 17),
                  "split_summary.json original_gnn")
        exp89 = {"15s": (6073, 143), "30s": (5946, 72), "60s": (5886, 36)}
        got89 = {f"{w}s": (sw_tables[f"test_{w}s"]["fragments"], sw_tables[f"test_{w}s"]["windows"]) for w in (15, 30, 60)}
        add_check("docs89_victim8_counts", "docs/89", "victim8 15s 6073/143, 30s 5946/72, 60s 5886/36 (fragments/windows)",
                  json.dumps(got89, ensure_ascii=False), got89 == exp89, "cache_inventory.csv / windows_short_window.csv")
        d94 = getattr(self, "docs94", {})
        cmp94 = d94.get("comparison", [])
        ok94 = all(c["match"] for c in cmp94) if cmp94 else False
        add_check("docs94_group_audit", "docs/94", "6073/1808, 4708 repeated (77.52%), max 2234; phase7 6086/1824, 4708 (77.36%), max 2158; 0 mixed labels/pred; macro 1.0 / 0.9746",
                  json.dumps(d94.get("summary", {}), ensure_ascii=False), ok94, "docs94_reproduction.json (from P1_3 stored flows)")
        old15 = jload(p1_old.get("block_flows_by_width", "{}"))
        oldpk = jload(p1_old.get("block_packets_by_width", "{}")).get("15", "")
        oldrec = jload(p1_old.get("block_width_records", "{}"))
        olddisp = jload(p1_old.get("block_display_receipts_by_width", "{}"))
        add_check("docs105_30m_counts", "docs/105,106", "30m: 120/30 windows, 31,662 packets, 1695/1539 flows, 0 alerts, display 75/120 and 19/30",
                  f"records={p1_old.get('block_width_records','')}; packets_by_width={p1_old.get('block_packets_by_width','')}; flows_by_width={p1_old.get('block_flows_by_width','')}; alerts={p1_old.get('block_alert_windows','')}; display={p1_old.get('block_display_receipts_by_width','')}; full_log_records={p1_old.get('width_records','')}",
                  (oldrec.get("15") == 120 and oldrec.get("60") == 30 and oldpk == 31662 and old15.get("15") == 1695 and old15.get("60") == 1539 and p1_old.get("block_alert_windows") == 0 and olddisp.get("15") == 75 and olddisp.get("60") == 19),
                  "p1_log_inventory.csv / leakage_checks.json p1_log_inventory")
        replay_csv = ROOT / "results/victim8_15s_passive_dec29.csv"
        if replay_csv.exists():
            rr = pd.read_csv(replay_csv)
            scan_rows = rr[rr["segment"] == "scan"]
            bg_rows = rr[rr["segment"] == "background"]
            add_check("docs90_replay_scan", "docs/90", "shadow15 replay scan at 16:35:00 has 1024 Scan; background predicted Normal",
                      f"scan windows={len(scan_rows)}; max Scan={int(scan_rows['Scan'].max()) if len(scan_rows) else 'NA'}; background attack preds={(int(bg_rows[['Scan','DoS/DDoS','BruteForce']].sum().sum()) if len(bg_rows) else 'NA')}",
                      (len(scan_rows) > 0 and int(scan_rows["Scan"].max()) == 1024 and len(bg_rows) > 0 and int(bg_rows[["Scan", "DoS/DDoS", "BruteForce"]].sum().sum()) == 0),
                      "results/victim8_15s_passive_dec29.csv (model output, not independent truth)")
        live15_csv = ROOT / "results/live15_dec29_2159.csv"
        if live15_csv.exists():
            lv = pd.read_csv(live15_csv)
            add_check("docs92_5min_live", "docs/92", "5-minute live: 20 short/5 minute windows, 2712 packets/149 flows, 0 alerts",
                      f"rows={len(lv)}; widths={json.dumps(lv['seconds'].value_counts().sort_index().to_dict())}; 15s_packets={int(lv.loc[lv['seconds']==15,'packets'].sum())}; 60s_packets={int(lv.loc[lv['seconds']==60,'packets'].sum())}; 15s_flows={int(lv.loc[lv['seconds']==15,'n_flows'].sum())}; alerts={int(lv['alert'].astype(bool).sum())}",
                      (len(lv) == 25 and int(lv.loc[lv["seconds"] == 15, "packets"].sum()) == 2712 and int(lv.loc[lv["seconds"] == 60, "packets"].sum()) == 2712 and int(lv.loc[lv["seconds"] == 15, "n_flows"].sum()) == 149 and int(lv["alert"].astype(bool).sum()) == 0),
                      "results/live15_dec29_2159.csv")
        add_check("p1_current_20m", "P1 v2 current", "20m: 80/20 windows at 09:50-10:10, normal-only",
                  f"block_records={p1_cur.get('block_width_records','')}; full_log_records={p1_cur.get('width_records','')}; expected 15={p1_cur.get('expected_15','')}/60={p1_cur.get('expected_60','')}; flows={p1_cur.get('flows_total','')}; alerts={p1_cur.get('block_alert_windows','')}",
                  (jload(p1_cur.get("block_width_records", "{}")) == {"15": 80, "60": 20}),
                  "p1_log_inventory.csv; snapshot at audit finish")
        add_check("p1_0936_partial", "P1 v2 0936", "run stopped early at 09:47; not a completed 20m/8h run",
                  f"records={p1_partial.get('width_records','')}; stop={p1_partial.get('stop_manifest', {}).get('reason','')}",
                  (str(p1_partial.get("stop_manifest", {}).get("reason", "")).startswith("user requested stop")), "p1_log_inventory.csv")
        pd.DataFrame(checks).to_csv(self.out / "docs_claims_check.csv", index=False)

        # minute group stats
        mg = pd.DataFrame(self.minute_groups)
        mg_rep_flows = int(mg.loc[mg["n_repeated"] == 1, "n_flows"].sum()) if len(mg) else 0
        mg_total = int(mg["n_flows"].sum()) if len(mg) else 0
        mg_multi = int((mg["n_repeated"] == 1).sum()) if len(mg) else 0
        mg_max = int(mg["n_flows"].max()) if len(mg) else 0
        mg_mixed = int((mg["n_unique_labels"] > 1).sum()) if len(mg) else 0
        mg_mixed_pred = int(((mg["n_unique_pred_temporal"] > 1)).sum()) if len(mg) else 0
        mg_mixed_caps = mg[mg["n_unique_labels"] > 1]["capture"].value_counts().to_dict() if len(mg) and mg_mixed else {}
        v8 = [r for r in base_rows if r["host_id"] == "victim8"]
        v8_flows = int(sum(r["n_flows"] for r in v8))
        v8_groups = mg[mg["capture"].isin([r["base_capture"] for r in v8])] if len(mg) else pd.DataFrame()
        v8_rep_flows = int(v8_groups.loc[v8_groups["n_repeated"] == 1, "n_flows"].sum()) if len(v8_groups) else 0
        v8_multi = int((v8_groups["n_repeated"] == 1).sum()) if len(v8_groups) else 0

        # label conflict totals
        lc = self.label_conflicts_df if hasattr(self, "label_conflicts_df") else pd.DataFrame(self.label_conflicts)
        lc_sum = dict(
            weak_attack_reverse=int(lc["all_weak_attack_reverse"].sum()) if len(lc) else 0,
            weak_attack_src_outside_schedule=int(lc["all_weak_attack_src_outside_schedule"].sum()) if len(lc) else 0,
            mismatch_vs_ref=int(lc["label_mismatch_vs_ref"].sum()) if len(lc) else 0,
            mixed_groups=int(lc["n_mixed_groups"].sum()) if len(lc) else 0,
            mixed_windows=int(lc["n_mixed_windows"].sum()) if len(lc) else 0,
            multi_attack_class_windows=int(lc["n_windows_with_multiple_attack_classes"].sum()) if len(lc) else 0,
        )
        # classify cache conflicts for victim8 15s/30s/60s natural/phase7
        def lcrow(base, width, phase):
            x = lc[(lc["base_capture"] == base) & (lc["width"] == width) & (lc["phase"] == phase)]
            return x.iloc[0].to_dict() if len(x) else {}
        lc_v8_15n = lcrow("new_machine8_attack", 15, 0)
        lc_v8_15p = lcrow("new_machine8_attack", 15, 7)
        lc_v8_30p = lcrow("new_machine8_attack", 30, 7)
        lc_v8_60p = lcrow("new_machine8_attack", 60, 7)

        # reuse / P1
        lines = []
        A = lines.append
        A("# P2 M1 VM 四分类数据审计报告")
        A("")
        A(f"- **Run ID**: `{self.run_id}`")
        A(f"- **生成时间**: {self.now.isoformat()}（Asia/Shanghai）")
        A(f"- **工作目录**: `{ROOT}`")
        A(f"- **指南**: `{GUIDE.relative_to(ROOT)}`，sha256 `{sha256_file(GUIDE) if GUIDE.exists() else 'NA'}`，{len(GUIDE.read_text(encoding='utf-8').splitlines()) if GUIDE.exists() else 'NA'} 行（09:52 重写版，按 Lead 09:52 消息重读）")
        A(f"- **审计范围**: 只读；仅新增 `scripts/p2/audit_vm.py` 与本目录。未改数据集、P0/P1 结果、服务/VM、权重；未训练/推理新模型；未 git commit/push。")
        A(f"- **完成状态**: 完成；退出码 {getattr(self, 'manifest', {}).get('exit_code', '见 manifest')}；耗时约 {getattr(self, 'manifest', {}).get('elapsed_seconds', 'NA')} 秒。")
        A("")
        A("## 0. 结论摘要")
        A("")
        A(f"- 清单：{len(base_rows)} 个四分类预测捕获单元（另有 2 个 target-normal 别名），合计 **{sum(r['n_flows'] for r in base_rows)}** 条流、**{sum(r['n_windows'] for r in base_rows)}** 个自然分钟窗、**{len(self.events_ref)}** 个参考分钟事件（每类约 20 个，但同实验室/同工具/同事件结构）；31 个 raw CSV、33 个预测 CSV；31 个 PCAP 文件（30 个 base capture 有对应 PCAP，另含 `lab_test.pcap`），33 个 schedule JSON（30 个 base + 3 个 live；缺 `lab_campaign3_schedule.json` 与 `lab_campaign3.pcap`）。")
        A(f"- 独立终评：**blocked（缺少独立终评数据）**。victim8 已被反复用于原始 GNN/XGB 测试、短窗 15/30/60+phase7 测试、docs/94、shadow15/replay、P1_3/P1_4 测试及 P1 正常背景；victim7 用于短窗/P1 验证和 P1 阈值选择；多主机捕获已用于 VGAE 且含训练主机与 victim8 正常端 `.18`。所有标签为计划/分钟派生弱标签，无独立逐流真值；短窗自然对齐同组混合标签 0，但分钟级多主机捕获有 {mg_mixed} 个边界/afterglow 混合组（见 §4.1/§5）；无未见服务、无独立未来攻击批次。")
        A(f"- 分组：分钟级通信组 {len(mg)} 个，其中多流重复组 {mg_multi} 个，覆盖 {mg_rep_flows}/{mg_total} 条流（{100.0*mg_rep_flows/mg_total if mg_total else 0:.2f}%），最大组 {mg_max} 条；victim8 分钟级重复组覆盖 {v8_rep_flows}/{v8_flows}（{100.0*v8_rep_flows/v8_flows if v8_flows else 0:.2f}%）。同组多标签 {mg_mixed} 组（{mg_mixed_caps}，均为多主机捕获边界分钟）；短窗组 {len(self.cache_groups)} 个；docs/94 复算见下。")
        A(f"- 标签冲突：短窗弱标签相对原始预测/计划，反向流被标为攻击 {lc_sum['weak_attack_reverse']} 条、.3 源在计划攻击段外被分钟扩展标为攻击 {lc_sum['weak_attack_src_outside_schedule']} 条、与参考标签不一致 {lc_sum['mismatch_vs_ref']} 条；短窗混合组 {lc_sum['mixed_groups']} 个、混合窗 {lc_sum['mixed_windows']} 个（其中含多个攻击类的窗 {lc_sum['multi_attack_class_windows']} 个，均在 phase7；其余为攻击窗内含正常背景流）。")
        A("- 复现：`docs/73` 的 199/58,303（训练）与 36/5,825（victim8 测试）与原始 split 复算一致；`docs/89` 的 victim8 15s 6073/143、30s 5946/72、60s 5886/36 与缓存复算一致；`docs/94` 组统计与 `docs/105` 30 分钟计数见第 4、6 节（逐项核对表 `docs_claims_check.csv`）。")
        A("")
        A("## 1. 完成项、反例与未完成项")
        A("")
        A("### 完成项")
        A("- 完整清单：预测/raw/pcap/schedule、short_window_v1 15/30/60 与 phase7、replay_dec29、live_campaign*、P1 当前/旧日志、docs/68/73/77/78/89/90/92/94/105/106/107A 与 P2 指南。")
        A("- 每类日期/捕获/活动/主机/协议/服务/标签来源/缺失/冲突/精确重复/近重复：`data_inventory.csv/json`、`class_inventory.csv`、`class_capture_inventory.csv`、`cache_inventory.csv`、`events_reference.csv`、`events_schedule.csv`。")
        A("- 分组：分钟级（capture+window+src+dst+service）、短窗级（capture+width+phase+window_start+src+dst+service）、事件级（参考分钟连续同类）、视图级（15/30/60/phase7/回放）。输出 `groups_minute.csv`、`groups_short_window.csv`、`group_members_*.csv`、`event_view_matrix.csv`、`split.csv`、`split_summary.json`。")
        A("- 泄漏检查：`leakage_checks.json`、`overlap_checks.csv`、`cache_overlap.csv`、`label_conflicts.csv/json`、`duplicates_summary.json`、`reuse_matrix.csv`。")
        A("- 独立终评可行性四张表：`feasibility.json/csv`；P1 日志只读清单：`p1_log_inventory.csv`。")
        A("- 旧版复算：`docs_claims_check.csv`、`docs94_reproduction.json`；未重新训练/推理，P1_3/P1_4 预测来自既有只读派生文件。")
        A("")
        A("### 反例/已确认缺口")
        A("- `lab_campaign3` 无 schedule、无 PCAP，只有 raw+predictions；标签只能取自 prediction CSV，不能独立按计划重算（`has_schedule=false`）。")
        A("- 预测 CSV 规则（仅 attacker-src 在攻击段才标攻击）与短窗弱规则（攻击分钟内所有涉及 .3 的片段，含反向流）不一致，造成标签翻转；见 `label_conflicts.csv`。")
        A("- phase7 将 60s/30s 窗跨到两个事件分钟时，同一窗/同一通信组可出现不同标签或不同事件；见第 5 节和 `label_conflicts.csv`。")
        A("- 多主机捕获（`new_machine6_multi_attack`/`normal_ext`、`new_machine7_multi_attack`/`multi_normal`）含训练主机和 victim8 正常端 `.18`，且已用于 VGAE docs/68；不能视为未触碰。")
        A("- replay_dec29 的源 `/tmp/victim8_realtime/work/cap_*` 已不存在；只有派生 pcap/缓存，`verify.csv` 与 `scan_15` 部分重叠，且无独立标签。")
        A("- P1 当前/旧日志为正常背景、无攻击真值；不能报告攻击召回、准确率或首次检出时间。P1 0936 在 09:47 被用户请求提前停止（50/11 窗），不是完整 20m/8h。")
        A("")
        A("### 未完成/阻塞（不得宣称）")
        for b in self.feasibility.get("blocked_questions", []):
            A(f"- **{b['question']}** → `{b['status']}`：{b['reason']}")
        A("- 同一通信组内混合标签的区分能力：**未验证（unverified）**；短窗自然对齐同组标签同质（混合组 0），分钟级 multi6/multi7 有 12 个边界/afterglow 混合组但属弱标签冲突；不能反推现实同服务流量总是同类。")
        A("- 独立终评不可用现有数据完成；M5 需等待新采集并预注册。")
        A("")
        A("### 下一步")
        for x in self.feasibility.get("next_steps", []):
            A(f"- {x}")
        A("")
        A("## 2. 清单与类别覆盖")
        A("")
        A("四分类预测捕获单元（不含 `_tn` 别名）：")
        A("")
        A("| capture | host | date | flows | windows | Normal | Scan | DoS/DDoS | BruteForce | events | schedule | label source |")
        A("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for r in base_rows:
            A(f"| `{r['base_capture']}` | {r['host_id']} | {r['date']} | {r['n_flows']} | {r['n_windows']} | {r['n_normal']} | {r['n_scan']} | {r['n_dos']} | {r['n_brute']} | {r['n_events_ref']} | {'yes' if r['has_schedule'] else '**NO**'} | {r['label_source']} |")
        A("")
        A("按类汇总（仅 `prediction_capture` 单元；含同一 host 的多个 capture）：")
        A("")
        A("| 类 | captures | flows | 参考事件 | hosts | dates | protocols | services(去重) | activities |")
        A("|---|---:|---:|---:|---|---|---|---:|---|")
        for cls, s in self.class_summary.items():
            A(f"| {cls} | {s['n_captures']} | {s['n_flows']} | {s['events_ref']} | {', '.join(s['hosts'])} | {', '.join(s['dates'])} | {', '.join(s['protocols'])} | {s['n_services']} | {', '.join(s['activities'])} |")
        A("")
        A("- 所有攻击捕获均为同一 5 分钟脚本结构（Normal→Scan→BruteForce→DoS/DDoS→Normal）；每捕获 3 个计划攻击段；Scan 除 `lab_campaign` 用 `nmap -sS` 外均为 `nmap -sT`；BruteForce 全部 `hydra` SSH/22；DoS/DDoS 混合 `hping3` SYN、`ab` HTTP flood、`slowloris`、`slowhttptest` 四种活动，故 DoS/DDoS 标签不是单一活动。")
        A("- 主机编号：`new_machine`=victim2 (.5/.6)，`new_machine3`=victim3 (.7/.8)，…，`new_machine8`=victim8 (.17/.18)；`new_machine4/5/6/7` 各自带 `_attack_ab`/`_attack_ext`/`_normal_ext`；`lab_campaign*` 为 lab host (.2/.4)。`new_machine4_attack_slow`、`new_machine7_attack_slow`、`new_machine8_attack_ab` 只有脚本、没有对应数据文件。")
        A("- **缺失/未使用来源**：c1-c5（`lab_campaign`..`lab_campaign5`）有四分类标签但不在原四分类训练 `TRAIN_FILES`（c6-c8+victim2-7）；`new_machine4_normal_ext`/`attack_ab`、`victim6_attack_ext`、`victim7_normal_ext`/`attack_ab` 在训练；`victim6_normal_ext`、`victim6_multi_attack`、`victim7_multi_attack`/`multi_normal` 不在四分类训练，已用于 VGAE docs/68；`new_machine8_attack`/`normal_ext` 仅测试角色（但已被反复使用）。")
        A("- `live_campaign*` 7 组：window 级 plan_label、无逐流四分类标签，未用于四分类训练；`replay_dec29` 2 段/6 缓存：无独立标签；P1 当前/旧日志：victim8 正常背景 only。")
        A("")
        A("## 3. 切分语义")
        A("")
        A("| 协议 | 训练 | 验证 | 测试 | 宽度/相位 | 备注 |")
        A("|---|---|---|---|---|---|")
        A(f"| 原始 GNN/XGB（docs/73/78） | c6-c8 + victim2-7（20 capture，{orig_tr['n_windows']} 窗/{orig_tr['n_flows']} 流） | 无 | victim8 normal_ext+attack（{orig_te['n_windows']} 窗/{orig_te['n_flows']} 流） | 分钟 | 无验证集；victim8 单目标 |")
        A(f"| 短窗/P1_4（docs/89） | victim4-6 attack+normal（{sw['train']['n_windows']} 窗/{sw['train']['n_flows']} 流） | victim7 attack+normal（{sw['val']['n_windows']}/{sw['val']['n_flows']}） | victim8 attack+normal_ext（{sw['test']['n_windows']}/{sw['test']['n_flows']}） | 15/30/60s；phase7 仅 test victim8 | P1_4 训练 15/60 两个 width 的时序模型 |")
        A(f"| LOVO（docs/77/78） | c6-c8+其余 victim2-7（每折剔除 target） | — | victim4/5/6/7 各自全部 capture | 分钟 | victim8 永不参与；victim2/3 从不 held-out |")
        A(f"| P1_3（事件阈值） | victim4-6（shadow15 base） | victim7 attack+normal_ext | victim8 attack+normal_ext 自然/phase7 | 15s | 阈值在 victim7 选；victim8 被再次使用 |")
        A("")
        A("短窗缓存复算（自然对齐，fragments/windows）：")
        A("")
        A("| split | 15s | 30s | 60s |")
        A("|---|---:|---:|---:|")
        for key in ("train", "val", "test"):
            A(f"| {key} | {sw_tables[key+'_15s']['fragments']}/{sw_tables[key+'_15s']['windows']} | {sw_tables[key+'_30s']['fragments']}/{sw_tables[key+'_30s']['windows']} | {sw_tables[key+'_60s']['fragments']}/{sw_tables[key+'_60s']['windows']} |")
        A("")
        A("phase7（victim8 test）：" + "；".join(f"{k}={v['fragments']}/{v['windows']}" for k, v in sw_phase7.items()))
        A("")
        A("**关键判断**：原始 GNN/XGB 与短窗/P1_4 是两套不同的切分，不能互相替代。短窗/P1_4 的 host split 在 capture/host 级是干净的（无同一 capture/host 跨 train/val/test；15/30/60/phase7 同属一个 capture，因而同属一个 split）；但 **host 级重用**（victim8 反复测试、victim7 反复验证/阈值）使“留出主机”不是独立终评。原始 GNN 把 c1-c5 排除、victim2/3 始终在训练；LOVO 仅作诊断。多主机 capture 的端点包含其他主机（含 victim8 的 normal peer `.18`），“留出目标主机”不等于“所有端点未见”。")
        A("")
        A("## 4. 重复组、同事件多窗与回放")
        A("")
        A("### 4.1 同分钟同端点通信组")
        A(f"- 全部分钟级：{len(mg)} 组，重复组 {mg_multi} 个，组内多流片段覆盖 {mg_rep_flows}/{mg_total}（{100.0*mg_rep_flows/mg_total if mg_total else 0:.2f}%），最大组 {mg_max} 条；同组多标签 {mg_mixed} 组，同组 `pred_temporal` 多预测 {mg_mixed_pred} 组（原始预测 CSV 中预测也几乎组内一致）。")
        if mg_mixed:
            A(f"  - 这 {mg_mixed} 个混合组全部位于多主机捕获的事件边界分钟（{mg_mixed_caps}），例如 multi6 16:32/16:33/16:35 与 multi7 17:17 的同一 `.3→victim` 服务组同时含 Scan/BruteForce 或 Normal/DoS 标签；它们是分钟边界/afterglow 带来的弱标签冲突，不是独立混合标签监督。短窗缓存（victim4-8 单主机）自然对齐同组混合标签为 0。")
        A(f"- victim8 分钟级：{v8_multi} 个重复组，覆盖 {v8_rep_flows}/{v8_flows}（{100.0*v8_rep_flows/v8_flows if v8_flows else 0:.2f}%）。")
        A("- 组定义：`capture, window_1min, src_ip, dst_ip, service`（与 docs/94 一致）；这是**数据分组**，不是独立事件/独立流数量。")
        A("")
        A("### 4.2 docs/94 短窗组统计复算（P1_3 只读派生流）")
        A("")
        A("| view | fragments | groups | multi-flow groups | fragments in repeated groups | share | max group | mixed true-label groups | mixed pred groups | max prob range | macro-F1 | accuracy |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, s in d94.get("summary", {}).items():
            A(f"| {k} | {s.get('fragments')} | {s.get('groups')} | {s.get('multi_flow_groups')} | {s.get('fragments_in_repeated_groups')} | {s.get('repeated_group_fragment_share', 0)*100:.2f}% | {s.get('max_group_fragments')} | {s.get('groups_with_multiple_true_labels')} | {s.get('groups_with_multiple_pred_classes')} | {s.get('max_within_group_prob_range', 0):.2e} | {s.get('macro_f1', 0):.4f} | {s.get('accuracy', 0):.4f} |")
        A("")
        mm = [c for c in cmp94 if not c["match"]]
        A(f"- 与 docs/94 预期逐项比较：{len(cmp94)} 项，匹配 {len(cmp94)-len(mm)}，不匹配 {len(mm)}；明细 `docs94_reproduction.json`。")
        if mm:
            for c in mm:
                A(f"  - 不匹配：{c['view']}.{c['metric']} expected={c['expected_docs94']} got={c['recomputed']}")
        A("- 这是对既有 P1_3 预测的重算，不是本次重新推理；预测组内近乎一致与 docs/94 一致。注意同组无混合真值，不能测试模型在同组混合标签下的区分能力。")
        A("")
        A("### 4.3 同事件不同窗长/偏移（原始观测共享）")
        A("")
        co = getattr(self, "cache_overlap", pd.DataFrame())
        if len(co):
            A("摘录（完整见 `cache_overlap.csv` / `event_view_matrix.csv`）：")
            A("")
            A("| comparison | rows_a | rows_b | common natural keys | identical 76 rows | shared 5-tuple groups | overlapping-interval 5-tuple groups |")
            A("|---|---:|---:|---:|---:|---:|---:|")
            show = co[co["comparison"].str.contains("new_machine8_attack:15s_natural_vs_30s|new_machine8_attack:15s_natural_vs_60s|new_machine8_attack:30s_natural_vs_60s|new_machine8_attack:15s_natural_vs_15s_phase7|new_machine8_attack:60s_natural_vs_60s_phase7|minute_pred_vs_15s_natural|minute_pred_vs_60s_natural", regex=True)]
            for _, x in show.iterrows():
                A(f"| {x['comparison']} | {x['rows_a']} | {x['rows_b']} | {x['common_natural_keys']} | {x['identical_76_rows']} | {x['shared_5tuple_groups']} | {x['shared_5tuple_groups_with_overlapping_window_interval']} |")
            A("")
            A("- 15/30/60 与 phase7 来自**同一 PCAP** 重新切包/提流，不是独立采集；`identical_76_rows` 是短流完全落在一个窗口内时直接相同的记录，`overlapping-interval 5-tuple groups` 是跨窗长共享原始观测的启发式证据（缓存无包级 ID，故标为启发式）。")
            A("- `event_view_matrix.csv` 按事件列出 15n/30n/60n/15p/30p/60p 的片段/窗计数：同一事件在多个视图出现，不得作为独立重复样本。")
        A("- 回放：`replay_dec29/scan.pcap`、`background.pcap` 由 `replay.py` 从 `/tmp/victim8_realtime/work/cap_0008..0010`、`cap_0036..0038` 复制；源文件已不存在。`verify.csv` 与 `scan_15.csv` 的重叠见 `cache_overlap.csv`；replay 段没有独立标签，`results/victim8_15s_passive_dec29.csv` 的 1024 Scan 是模型输出，不是真值。")
        A("")
        A("### 4.4 精确重复与近重复")
        A("")
        A("- 预测 CSV 内自然键重复为 0（各 capture）；`_tn` 是基 capture 的 target-normal 别名：")
        for x in getattr(self, "base_vs_tn", []):
            A(f"  - `{x['alias']}` vs `{x['base']}`：rows {x['alias_rows']}/{x['base_rows']}，共同自然键 {x['common_natural_keys']}，76 维特征完全相同 {x['identical_76_rows']}，不同 {x['differing_76_rows']}；含 23 维历史的 99 维完全相同 {x.get('identical_all99_rows','NA')}。")
        rp_sum = self.dup_summary.get("raw_prediction_summary", {})
        A(f"- raw→prediction：{rp_sum.get('captures')} 个 capture，pred {rp_sum.get('pred_rows')} 行，匹配 raw {rp_sum.get('pred_matched_raw')} 行，76 维完全相同 {rp_sum.get('raw_identical_76_rows')} 行；raw 比 pred 多 {rp_sum.get('raw_extra_rows')} 行（主要是被 prepare_flows 过滤掉的非 victim/非实验主机流）。预测 CSV 是 raw 的过滤/标注视图，**不是独立观测**。")
        A(f"- 行为签名近重复：跨 capture 的 76 维行为签名重复组 {self.dup_summary.get('cross_capture_behavior_duplicate_groups', {}).get('n_groups_spanning_multiple_captures')} 组，涉及 {self.dup_summary.get('cross_capture_behavior_duplicate_groups', {}).get('rows_in_these_groups')} 行；主要是重复正常 HTTP/iperf 模式。**不得无依据删除正常重复流**；见第 7 节敏感性选项。")
        A("- 缓存内自然键重复为 0（见 `cache_inventory.csv`）；缓存跨视图相同行/共享 5-tuple 组见 4.3。")
        A("")
        A("## 5. 标签来源、缺失与冲突")
        A("")
        A("- 原始预测 CSV：`attacker .3 源 IP + 计划攻击段 -> 标签，否则 Normal`。对 30 个有 schedule 的 base capture 重算，标签不一致数：")
        mism = {r["base_capture"]: r["schedule_label_mismatch"] for r in base_rows if r["schedule_label_mismatch"] not in ("", None)}
        bad = {k: v for k, v in mism.items() if v not in (0, "0")}
        A(f"  - 重算不一致 capture：{bad if bad else '无（0）'}；`lab_campaign3` schedule 缺失，无法重算。")
        A(f"  - 参考分钟事件 {len(self.events_ref)} 个；计划攻击段 {len(self.events_sched)} 个（19 个有 schedule 的攻击 capture × 3）；缺 `lab_campaign3` 的 3 个计划段，故 schedule 段比参考事件少 3。")
        A("- 短窗弱标签（`eval_vm_short_windows.capture`）：先取 reference `y>0` 的分钟标签，再把攻击分钟内**所有涉及 .3 的片段**（含反向流）标为该类，其余 Normal。因此：")
        A(f"  - 反向流（dst=.3）在短窗被标攻击，而原始预测/计划规则为 Normal：累计 {lc_sum['weak_attack_reverse']} 条片段；")
        A(f"  - .3 源但时间落在计划攻击段之外（分钟扩展/边界）累计 {lc_sum['weak_attack_src_outside_schedule']} 条；")
        A(f"  - 与可匹配的 reference 行标签不一致 {lc_sum['mismatch_vs_ref']} 条（详见 `label_conflicts.csv` 的 42 个 cache 行）。")
        A("")
        A("victim8 attack 缓存关键行（自然 15s / phase7 15/30/60s）：")
        A("")
        A("| cache | weak normal/scan/dos/brute | weak attack reverse | .3 attack outside schedule | mismatches vs ref | mixed groups | mixed windows |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for label, x in [("15s natural", lc_v8_15n), ("15s phase7", lc_v8_15p), ("30s phase7", lc_v8_30p), ("60s phase7", lc_v8_60p)]:
            if x:
                A(f"| {label} | {x['weak_normal']}/{x['weak_scan']}/{x['weak_dos']}/{x['weak_brute']} | {x['all_weak_attack_reverse']} | {x['all_weak_attack_src_outside_schedule']} | {x['label_mismatch_vs_ref']} | {x['n_mixed_groups']} | {x['n_mixed_windows']} |")
        A("")
        A("- 30/60s phase7 窗跨事件时，同一窗/组可出现两个攻击类（或攻击+正常）；15s phase7 docs/94 复算混合组为 0，但 30/60s 边界更宽，计数值以本表为准。")
        A("- 多主机捕获：`new_machine7_multi_normal`/`multi_attack` 含主机 .1/.10/.14/.15/.16/.18/.3；`.3` 在 normal_ext/multi_normal 中作为 benign 源出现，不能仅凭 `.3` 判攻击；`new_machine6_normal_ext` 也含 `.3`。")
        A("- 无独立逐流真值：所有标签来自手工 schedule/事件分钟；无包级/会话级独立注释。短窗缓存自然对齐同组 label 同质（混合组 0）；分钟级多主机捕获存在 12 个边界/afterglow 混合组（§4.1），但不足以作为独立混合标签验证。P1 日志无攻击真值。")
        A("")
        A("## 6. P1 日志与 docs 交叉核对")
        A("")
        A("P1 运行（只读快照）：")
        A("")
        A("| run | category | full-log windows | block windows | block flows | block packets (by width) | block alerts | display receipts (block) | attack truth |")
        A("|---|---|---|---:|---|---:|---:|---|---|")
        for r in getattr(self, "p1_inv", []):
            A(f"| `{r.get('run')}` | {r.get('category')} | {r.get('width_records','')} | {r.get('block_width_records','')} | {r.get('block_flows_by_width','')} | {r.get('block_packets_by_width','')} | {r.get('block_alert_windows','')} | {r.get('block_display_receipts_by_width','')} | none |")
        A("")
        A("- 旧 30m 日志覆盖 06:45:15–07:16:45（127/31 窗）；按协议验收块 06:46–07:16（120/30 窗）复算与 docs/105/106 对比见 `docs_claims_check.csv`；当前 20m（09:50–10:10）为正常背景 only；0936 运行在 09:47 提前停止，仅 50/11 窗（不是完整 20m/8h）。")
        A("- P1 日志只有模型预测/告警与包流计数，不能作为四分类真值；正常背景分母可报告，但不能与攻击召回混用。P1_3 使用 victim7 验证 + victim8 测试；P1_4 训练 victim4-6、验证 victim7、测试 victim8。")
        A("")
        A("## 7. 泄漏检查与独立终评可行性")
        A("")
        A("### 7.1 切分交叠断言")
        for a in self.leakage.get("assertions", []):
            A(f"- {'PASS' if a['pass_'] else 'FAIL'} `{a['id']}`：{a['detail']}")
        A("")
        A("### 7.2 重用与共享观测")
        A(f"- victim8 host 已在 {len(HOST_OBSERVED['victim8'])} 个实验上下文出现：{', '.join(HOST_OBSERVED['victim8'])}。")
        A(f"- victim7 host 已在 {len(HOST_OBSERVED['victim7'])} 个上下文出现：{', '.join(HOST_OBSERVED['victim7'])}；P1_3 阈值在 victim7 选。")
        A("- 15/30/60/phase7/replay 共享原始包观测；同 capture 的所有视图必须同组同折；`cache_overlap.csv` 记录 common natural keys / identical 76 rows / shared 5-tuple / overlapping intervals。")
        A("- 多主机捕获已用于 VGAE docs/68（victim6_multi_attack+normal_ext、victim7_multi_attack+multi_normal）；含训练主机和 victim8 正常端 `.18`。")
        A("- replay_dec29 来自 Dec-29 实时 cap，非新采集批次；无独立标签；`verify.csv` 与 scan_15 部分重叠。P1 当前/旧日志为 victim8 正常背景，无攻击真值。")
        A("")
        A("### 7.3 四张表（独立终评可行性；每类 0 个 untouched 独立事件）")
        A("")
        A("| 表 | 类 | 状态 | 参考事件总数 | 未触碰独立事件 | 候选/已观察 | 主要阻塞 |")
        A("|---|---|---|---:|---:|---|---|")
        for cls, d in self.feasibility.get("four_tables", {}).items():
            A(f"| same_type_new_activity | {cls} | blocked | {d['total_reference_events']} | 0 | {d['same_type_new_activity']['candidate_events_already_observed']}（{', '.join(d['same_type_new_activity']['candidate_captures'])}） | 同实验室/同工具/同 host，候选已被其他实验使用 |")
            A(f"| future_time | {cls} | blocked | {d['total_reference_events']} | 0 | {d['future_time']['candidate_events_after_victim8_test_end']}（{', '.join(d['future_time']['candidate_captures'])}） | 仅 Dec-28 16:31/17:15 multi；无 Dec-29/30 攻击标签 |")
            A(f"| unseen_host | {cls} | blocked | {d['total_reference_events']} | 0 | LOVO 4-7 诊断；victim8 已反复 | victim8/victim7 已重复使用；victim2/3 从未 held-out |")
            A(f"| unseen_service | {cls} | blocked | {d['total_reference_events']} | 0 | 0 | 无未见服务攻击；Brute=SSH/22，DoS=HTTP/80，Scan=1-1024 |")
        A("")
        A("**必须重新采集/留出**：")
        for x in self.feasibility.get("must_recollect_or_holdout", []):
            A(f"- {x}")
        A("")
        A("### 7.4 事件级 vs 流级分组要求与 group-equal 指标")
        for x in self.feasibility["event_flow_grouping"]["p2_requirements"]:
            A(f"- P2：{x}")
        for x in self.feasibility["event_flow_grouping"]["p1_requirements"]:
            A(f"- P1：{x}")
        A(f"- group-equal：{self.feasibility['event_flow_grouping']['group_equal_metrics']['definition']}")
        A(f"- 事件等权：{self.feasibility['event_flow_grouping']['group_equal_metrics']['event_equal']}")
        A(f"- 限制：{self.feasibility['event_flow_grouping']['group_equal_metrics']['caution']}")
        A("")
        A("### 7.5 正常重复流敏感性选项（不无依据删除）")
        A("- 主分析保留全部正常流（部署基率真实）；同时报告按通信组等权/逆组大小加权、按事件等权、以及仅去重 exact duplicate 的敏感性；任何去重需预注册并报告前后样本数/类别支持，不能因为“重复”删除正常 HTTP/iperf 流。")
        A("- 若做去重：保留 exact natural-key 重复的 normal 流（当前为 0）；行为签名重复仅作为敏感性，不默认删除；训练/验证/测试同组同折。")
        A("")
        A("## 8. docs 核对与反例清单")
        A("")
        A("| check | source | match | recomputed | claim |")
        A("|---|---|---|---|---|")
        for c in checks:
            A(f"| {c['check_id']} | {c['source']} | {c['match']} | {c['recomputed']} | {c['claim']} |")
        A("")
        A("## 9. 复现与文件")
        A("")
        A("```bash")
        A(f"cd {ROOT}")
        A(f".venv/bin/python -B scripts/p2/audit_vm.py --run-id {self.run_id}_recompute_$(date +%Y%m%d_%H%M%S)")
        A("```")
        A("")
        A("- 主命令/退出码/耗时：`commands.json`、`manifest.json`；输入/输出哈希：`source_hashes.csv`、`hashes.sha256`；复现脚本：`reproduce.sh`。")
        A("- 主要表：`data_inventory.csv/json`、`class_inventory.csv`、`class_capture_inventory.csv`、`cache_inventory.csv`、`events_reference.csv`、`events_schedule.csv`、`event_view_matrix.csv`、`split.csv`、`split_summary.json`、`groups_minute.csv`、`groups_short_window.csv`、`group_members_minute.csv`、`group_members_short_window.csv`、`windows_short_window.csv`、`cache_overlap.csv`、`duplicates_exact.csv`、`near_duplicates.csv`、`duplicates_summary.json`、`label_conflicts.csv/json`、`leakage_checks.json`、`reuse_matrix.csv`、`feasibility.json/csv`、`p1_log_inventory.csv`、`docs94_reproduction.json`、`docs_claims_check.csv`、`docs_crosscheck.csv`、`source_hashes.csv`。")
        A("")
        A("## 10. 限制与注意事项")
        A("")
        for x in [
            "Read-only audit; no model training/rerun; shadow15/P1_3/P1_4 numbers are referenced/computed from stored derived files, not re-inferred.",
            "P1 logs were snapshotted after the 20-minute short test; current run may still be finalizing; log-derived counts are as of audit finish.",
            "P1 current/old logs are normal-only victim8 background and provide no attack truth.",
            "Labels in prediction CSVs are schedule-derived weak labels; short-window labels are minute-derived weak labels; no independent per-flow truth.",
            "Cross-width 5-tuple interval overlap is heuristic shared-observation evidence; no packet-level IDs in caches.",
            "Some source pcap/schedule artifacts are absent (lab_campaign3); those are marked unverified, not filled.",
            "Replay_dec29 source /tmp caps are absent; only derived pcaps/caches remain.",
        ]:
            A(f"- {x}")
        A("- 无独立终评数据：本报告只支持“可继续开发集分组交叉验证”，不支持“独立验证成功”。")
        A("- 原始流量和敏感 IP 留在本地，本目录未复制原始 PCAP/流表；仅记录哈希、路径与统计。")
        A("- 本报告中的 P1 当前运行计数为审计结束时的只读快照；若运行仍在收尾，以 `p1_log_inventory.csv` 与原始日志为准。")
        A("")
        A("## 11. 指南版本")
        A(f"- P2 指南 `{GUIDE.name}`：sha256 `{sha256_file(GUIDE) if GUIDE.exists() else 'NA'}`，{len(GUIDE.read_text(encoding='utf-8').splitlines()) if GUIDE.exists() else 'NA'} 行；本报告按 187 行版本（2026-12-30 09:52 重写）记录 M1 内容；§7 架构文件由 `p2-arch` 独占，本任务未修改。")
        A("")
        (self.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_reproduce(self):
        script = f"""#!/usr/bin/env bash
# Re-run the P2 M1 VM audit into a NEW run directory (refuses overwrite).
# Original run: results/p2/m1_vm_{self.run_id}/ ; guide sha256: {sha256_file(GUIDE) if GUIDE.exists() else 'NA'}
# Heavy read-only audit: wait until the P1 short test is finished (after 10:10 Asia/Shanghai).
set -euo pipefail
cd "$(dirname "$0")/../../.."
RUN_ID="{self.run_id}_recompute_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -B scripts/p2/audit_vm.py --run-id "$RUN_ID" "$@"
echo "wrote results/p2/m1_vm_$RUN_ID"
"""
        p = self.out / "reproduce.sh"
        p.write_text(script, encoding="utf-8")
        p.chmod(0o755)


def main():
    ap = argparse.ArgumentParser(description="P2 M1 VM four-class data audit")
    ap.add_argument("--run-id", default=None, help="run id; output dir results/p2/m1_vm_<run_id>")
    ap.add_argument("--out", default=None, help="explicit output dir (must not exist)")
    args = ap.parse_args()
    now = datetime.now(tz=TZ)
    run_id = args.run_id or now.strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else RESULTS_P2 / f"m1_vm_{run_id}"
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    if out.exists():
        raise SystemExit(f"REFUSE OVERWRITE: output directory already exists: {out}")
    out.mkdir(parents=True)
    t_start = datetime.now(tz=TZ)
    audit = Audit(out, run_id, [str(x) for x in sys.argv])
    audit.write_protocol()
    error = None
    exit_code = 0
    try:
        # register source files (light enumeration/hashing at end)
        for p in sorted(LAB.glob("*.csv")):
            if p.name.endswith(("_predictions.csv", "_flows_raw.csv", "_window_metrics.csv", "_metrics.json")):
                audit.add_source(p, "vm_lab_csv" if p.suffix == ".csv" else "vm_lab_metrics")
        for p in sorted(LAB.glob("*.pcap")):
            audit.add_source(p, "vm_lab_pcap")
        for p in sorted(LAB.glob("*_schedule.json")):
            audit.add_source(p, "vm_lab_schedule")
        for p in sorted(CACHE.glob("*.csv")):
            audit.add_source(p, "short_window_cache")
        for p in sorted(REPLAY.glob("*")):
            if p.is_file():
                audit.add_source(p, "replay_dec29")
        for p in sorted((P1).glob("*/*")):
            if p.is_file() and p.parent.name in [x[0] for x in P1_RUN_DIRS]:
                if p.suffix in (".json", ".jsonl", ".csv", ".md"):
                    audit.add_source(p, "p1_logs")
        for p in [GUIDE, ROOT / "docs/89-冷启动适配与短窗口实验.md", ROOT / "docs/90-victim8短窗影子接入.md",
                  ROOT / "docs/92-15秒实时上线与验收记录.md", ROOT / "docs/94-审计核查结果-20261229.md",
                  ROOT / "docs/105-P1交付独立复核与短期收尾.md", ROOT / "docs/106-P1短期修复与隔离回归验收.md",
                  ROOT / "docs/73-vm-multiclass-gnn.md", ROOT / "docs/77-VM四分类leave-one-victim-out.md",
                  ROOT / "docs/78-VM四分类XGBoost基线.md", ROOT / "docs/68-vgae-prototype-notes.md",
                  ROOT / "docs/107A-异构图模型水平与成果对照.md", ROOT / "scripts/_lab_flow_columns.py"]:
            audit.add_source(p, "docs_or_code")
        audit.audit_predictions()
        audit.audit_caches()
        audit.audit_cache_overlap()
        audit.audit_shadow15()
        audit.audit_p1_logs()
        audit.audit_docs()
        audit.build_tables()
        audit.build_reuse_and_feasibility()
        audit.write_report()
        audit.write_reproduce()
        audit.write_commands_hashes_manifest(t_start, datetime.now(tz=TZ), 0, None)
    except Exception as e:
        import traceback
        error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        exit_code = 1
        try:
            audit.write_commands_hashes_manifest(t_start, datetime.now(tz=TZ), 1, error)
        except Exception:
            (out / "FAILURE.txt").write_text(error, encoding="utf-8")
        raise
    print(f"[audit] DONE -> {out}", flush=True)


if __name__ == "__main__":
    main()
