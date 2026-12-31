#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 123 — G3 concentrated-miss offline diagnosis (0 new training).

Uses only frozen 122D G3 predictions, interventions (A0/A1/Amu), P/N baselines
and fold_b A best weights.  Reads inputs read-only, replays the three fold_b A
weights once each in eval/inference_mode, and writes outputs to a new directory.

Run from repository root:
    .venv/bin/python -B scripts/p2/g3_miss_diagnosis.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.p2 import g3_122d as g  # noqa: E402
from scripts.p2 import m3_models as trainer  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402

import torch  # noqa: E402

R = g.ROOT
PROBS = list(g.PROBS)
CLASSES = list(g.CLASSES)
KEY = list(g.KEY)
FOLDS = list(g.FOLDS)
SEEDS = list(g.SEEDS)
MODELS = ["A", "B", "P", "N", "A0", "A1", "Amu"]
MODE = {"A0": "zero", "A1": "one", "Amu": "mean"}
KEY_WINDOWS = ["Wed|2017-07-05 10:59:00", "Wed|2017-07-05 11:00:00"]
MATCH_KEYS = ["fold", "window_key", "avail_window", "y", "activity", "capture_batch"]
DEFAULT_OUT = Path("results/p2/g3_miss_124_20261231_2130")
# ordered pairs: old -> new.  Main pair is A0 -> A (123 section 3.1).
PAIRS: List[Tuple[str, str]] = [
    ("A0", "A"), ("A1", "A"), ("A", "A1"), ("Amu", "A"), ("A", "Amu"),
    ("A", "P"), ("P", "A"), ("A", "N"), ("N", "A"),
]
OUTCOME_ATTACK = ["new_miss", "always_detected", "rescued_miss", "always_miss"]
OUTCOME_NORMAL = ["always_normal", "new_fp", "eliminated_fp", "always_fp"]
ALL_OUTCOMES = OUTCOME_ATTACK + OUTCOME_NORMAL
OUTCOME_TYPE = {**{o: "attack" for o in OUTCOME_ATTACK}, **{o: "normal" for o in OUTCOME_NORMAL}}
GROUP_SUMMARY_METRICS = [
    "z_mean", "z_low_frac", "z_high_frac", "norm_f", "norm_g", "norm_r", "ratio_r_f",
    "d_pnormal_A_minus_A0", "d_margin_A_minus_A0", "margin_A0", "margin_A",
    "host_conn_flows", "service_conn_flows", "host_nbr_count", "service_nbr_count",
    "n_window_supervised", "n_window_context",
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def safe_rate(num: float, den: float) -> Optional[float]:
    """Rate with NA for zero denominator."""
    return None if den == 0 else float(num) / float(den)


def window_weighted_rate(miss: np.ndarray, support: np.ndarray) -> Tuple[Optional[float], int, int]:
    miss = np.asarray(miss, dtype=float); support = np.asarray(support, dtype=float)
    valid = support > 0
    if not valid.any():
        return None, 0, int(len(support))
    return float(np.mean(miss[valid] / support[valid])), int(valid.sum()), int((~valid).sum())


def error_counts(y: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    """Count misses (attack->Normal) separately from attack type confusion."""
    y = np.asarray(y, dtype=int); pred = np.asarray(pred, dtype=int)
    attack = y > 0; normal = ~attack
    return {
        "n": int(len(y)), "attack_support": int(attack.sum()), "normal_support": int(normal.sum()),
        "correct": int((pred == y).sum()),
        "attack_detected": int((attack & (pred != 0)).sum()),
        "miss": int((attack & (pred == 0)).sum()),
        "type_confusion": int((attack & (pred != 0) & (pred != y)).sum()),
        "normal_fp": int((normal & (pred != 0)).sum()),
        "attack_correct": int((attack & (pred == y)).sum()),
        "normal_correct": int((normal & (pred == 0)).sum()),
    }


def macro_f1_from_pred(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y, dtype=int); pred = np.asarray(pred, dtype=int)
    cm = np.bincount(5 * y + pred, minlength=25).reshape(5, 5)
    tp = cm.diagonal(); denom = cm.sum(0) + cm.sum(1)
    f1 = np.zeros_like(tp, dtype=float)
    np.divide(2.0 * tp, denom, out=f1, where=denom > 0)
    return float(f1.mean())


def metrics_row(y: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    c = error_counts(y, pred)
    c["macro_f1"] = macro_f1_from_pred(y, pred)
    c["accuracy"] = c["correct"] / c["n"] if c["n"] else None
    c["anomaly_recall"] = safe_rate(c["attack_detected"], c["attack_support"])
    c["normal_fp_rate"] = safe_rate(c["normal_fp"], c["normal_support"])
    c["type_confusion_rate"] = safe_rate(c["type_confusion"], c["attack_support"])
    c["sum_conserved"] = bool(c["correct"] + c["miss"] + c["type_confusion"] + c["normal_fp"] == c["n"])
    return c


def four_cell_counts(old_pred: np.ndarray, new_pred: np.ndarray, is_attack: np.ndarray) -> Dict[str, int]:
    """Ordered old->new four cells. Attack: good=detected, bad=miss; normal: good=Normal, bad=FP."""
    old = np.asarray(old_pred); new = np.asarray(new_pred); atk = np.asarray(is_attack, dtype=bool)
    old_bad = np.where(atk, old == 0, old != 0)
    new_bad = np.where(atk, new == 0, new != 0)
    return {
        "n_support": int(len(old)),
        "always_good": int((~old_bad & ~new_bad).sum()),
        "new_bad": int((~old_bad & new_bad).sum()),
        "rescued": int((old_bad & ~new_bad).sum()),
        "always_bad": int((old_bad & new_bad).sum()),
        "bad_old": int(old_bad.sum()),
        "bad_new": int(new_bad.sum()),
    }


def validate_paired_table(df: pd.DataFrame) -> None:
    """Structural checks for paired_counts rows (raises ValueError on any fault)."""
    required = ["pair", "old_arm", "new_arm", "seed", "scope", "flow_group", "group_type",
                "n_support", "always_good", "new_bad", "rescued", "always_bad", "bad_old",
                "bad_new", "new_bad_minus_rescued", "bad_delta", "sum4", "conservation_ok"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"paired table missing columns: {miss}")
    if df.duplicated(["pair", "seed", "scope", "fold", "window_key", "activity", "flow_group"]).any():
        raise ValueError("paired table has duplicate key rows")
    for i, r in df.iterrows():
        s4 = int(r["always_good"]) + int(r["new_bad"]) + int(r["rescued"]) + int(r["always_bad"])
        if s4 != int(r["n_support"]) or int(r["sum4"]) != s4:
            raise ValueError(f"four-cell sum != support at row {i} ({r['pair']} {r['seed']} {r['scope']})")
        nd = int(r["new_bad"]) - int(r["rescued"])
        if int(r["new_bad_minus_rescued"]) != nd:
            raise ValueError(f"new_bad-rescued mismatch at row {i}")
        if int(r["bad_delta"]) != int(r["bad_new"]) - int(r["bad_old"]):
            raise ValueError(f"bad_delta mismatch at row {i}")
        if nd != int(r["bad_new"]) - int(r["bad_old"]):
            raise ValueError(f"direction identity violated at row {i}")
        if not bool(r["conservation_ok"]):
            raise ValueError(f"conservation flag false at row {i}")


def align_to_manifest(df: pd.DataFrame, man: pd.DataFrame, name: str = "input") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Align by session+record to manifest order, verify fields/probabilities, reject faults."""
    d = df.copy()
    d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
    req = ["session", "record"] + MATCH_KEYS + PROBS + ["pred"]
    missing_cols = [c for c in req if c not in d.columns]
    if missing_cols:
        raise ValueError(f"{name}: missing columns {missing_cols}")
    dkeys = pd.MultiIndex.from_frame(d[["session", "record"]])
    if not dkeys.is_unique:
        raise ValueError(f"{name}: duplicate (session, record) keys ({int(dkeys.duplicated().sum())})")
    m = man.copy(); m["session"] = m.session.astype(str); m["record"] = m.record.astype(int)
    mkeys = pd.MultiIndex.from_frame(m[["session", "record"]])
    if not mkeys.is_unique:
        raise ValueError(f"{name}: manifest keys not unique")
    missing = mkeys.difference(dkeys); extra = dkeys.difference(mkeys)
    if len(missing) or len(extra) or len(d) != len(m):
        raise ValueError(f"{name}: key mismatch rows={len(d)} expected={len(m)} missing={len(missing)} extra={len(extra)}")
    d = d.set_index(["session", "record"]).reindex(mkeys).reset_index()
    mismatch = {}
    for c in MATCH_KEYS:
        a = d[c].astype(int) if c == "y" else d[c].astype(str)
        b = m[c].astype(int) if c == "y" else m[c].astype(str)
        if not np.array_equal(a.to_numpy(), b.to_numpy()):
            bad = int(np.where(a.to_numpy() != b.to_numpy())[0][0])
            raise ValueError(f"{name}: field mismatch {c} at key {tuple(m.iloc[bad][KEY])}: {a.iloc[bad]!r} != {b.iloc[bad]!r}")
        mismatch[c] = 0
    p = d[PROBS].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError(f"{name}: invalid probabilities")
    sum_dev = float(np.abs(p.sum(1) - 1.0).max())
    if sum_dev > 1e-5:
        raise ValueError(f"{name}: probability sum deviation {sum_dev}")
    pred = d["pred"].to_numpy(dtype=np.int64)
    if not np.array_equal(pred, p.argmax(1)):
        raise ValueError(f"{name}: pred != argmax(probabilities)")
    info = {"name": name, "n": int(len(d)), "unique_keys": int(dkeys.nunique()), "missing": 0,
            "extra": 0, "duplicate": 0, "field_mismatches": mismatch,
            "max_prob_sum_dev": sum_dev, "argmax_mismatch": 0,
            "fold_counts": {str(k): int(v) for k, v in d["fold"].value_counts().items()},
            "window_counts": {str(k): int(v) for k, v in d.groupby("fold")["window_key"].nunique().items()}}
    return d, info


def model_source(model: str, seed: int) -> List[Path]:
    if model in ("A", "B"):
        return [R / "arch/predictions" / f"{model}_seed_{seed}_oof.parquet"]
    if model in ("P", "N"):
        return [g.baseline(model, seed)]
    mode = MODE[model]
    return [R / "diagnostics" / f"{mode}_{fold}_{seed}.parquet" for fold in FOLDS]


def load_model(model: str, seed: int, man: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    paths = model_source(model, seed)
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(p)
    if len(paths) == 1:
        raw = pd.read_parquet(paths[0])
    else:
        raw = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    d, info = align_to_manifest(raw, man, f"{model}/{seed}")
    info["files"] = [{"path": str(p), "sha256": sha(p)} for p in paths]
    info["pred_distribution"] = {str(k): int(v) for k, v in d["pred"].value_counts().items()}
    # keep slim traceable frame
    keep = ["session", "record", "fold", "window_key", "avail_window", "y", "activity",
            "capture_batch", "oof_order"] + PROBS + ["pred"]
    return d[keep].copy(), info


def run_input_checks() -> Dict[str, Any]:
    """Readonly 123 section 2 checks: both checksum manifests and audit_122D/verify.py."""
    res: Dict[str, Any] = {"generated_at": time.strftime("%FT%T%z")}
    for name, cwd, cmd in [
        ("g3_122d_checksums", R, ["shasum", "-a", "256", "-c", "checksums.txt"]),
        ("audit_122D_checksums", REPO / "results/audit_122D", ["shasum", "-a", "256", "-c", "checksums.txt"]),
        ("audit_122D_verify", REPO, [sys.executable, "-B", "results/audit_122D/verify.py"]),
    ]:
        r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
        ok_lines = sum(1 for l in r.stdout.splitlines() if l.endswith(": OK"))
        res[name] = {"cmd": cmd, "cwd": str(cwd), "returncode": r.returncode,
                     "ok_lines": ok_lines, "stdout_tail": r.stdout.strip().splitlines()[-8:],
                     "stderr_tail": r.stderr.strip().splitlines()[-2:]}
    return res


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def window_group_of(w: str, hulk_windows: Iterable[str]) -> str:
    if w == KEY_WINDOWS[0]:
        return "key2_1059"
    if w == KEY_WINDOWS[1]:
        return "key2_1100"
    return "hulk_other16" if w in set(hulk_windows) else "non_hulk124"


def paired_record(old_arm: str, new_arm: str, y: np.ndarray, oldp: np.ndarray, newp: np.ndarray,
                  is_attack: np.ndarray, meta: Mapping[str, Any]) -> Dict[str, Any]:
    y = np.asarray(y, dtype=int); oldp = np.asarray(oldp, dtype=int); newp = np.asarray(newp, dtype=int)
    is_attack = np.asarray(is_attack, dtype=bool)
    if np.any(is_attack) and not np.all(is_attack):
        raise ValueError("mixed attack/normal rows in paired group")
    fc = four_cell_counts(oldp, newp, is_attack)
    n = int(len(y))
    atk = is_attack; nor = ~is_attack
    old_miss = int(((oldp == 0) & atk).sum()); new_miss = int(((newp == 0) & atk).sum())
    old_fp = int(((oldp != 0) & nor).sum()); new_fp = int(((newp != 0) & nor).sum())
    old_tc = int((atk & (oldp != 0) & (oldp != y)).sum())
    new_tc = int((atk & (newp != 0) & (newp != y)).sum())
    sum4 = fc["always_good"] + fc["new_bad"] + fc["rescued"] + fc["always_bad"]
    nd = fc["new_bad"] - fc["rescued"]
    return {
        "pair": f"{old_arm}->{new_arm}", "old_arm": old_arm, "new_arm": new_arm,
        "comparison_type": ("same_weight_intervention" if old_arm in ("A0", "A1", "Amu", "A")
                            and new_arm in ("A0", "A1", "Amu", "A") else "independent_performance_only"),
        **meta,
        "n_support": n, "always_good": fc["always_good"], "new_bad": fc["new_bad"],
        "rescued": fc["rescued"], "always_bad": fc["always_bad"], "bad_old": fc["bad_old"],
        "bad_new": fc["bad_new"], "bad_delta": fc["bad_new"] - fc["bad_old"],
        "new_bad_minus_rescued": nd, "old_miss": old_miss, "new_miss": new_miss,
        "old_fp": old_fp, "new_fp": new_fp, "old_type_confusion": old_tc,
        "new_type_confusion": new_tc, "sum4": int(sum4),
        "conservation_ok": bool(sum4 == n and nd == fc["bad_new"] - fc["bad_old"]),
    }


def build_pairs_for_seed(seed: int, man: pd.DataFrame, dfs: Mapping[str, pd.DataFrame],
                         hulk_windows: Sequence[str], fb_win_group: Mapping[str, str]) -> List[Dict[str, Any]]:
    y = man["y"].to_numpy(dtype=int)
    activity = man["activity"].astype(str).to_numpy()
    fold = man["fold"].astype(str).to_numpy()
    window = man["window_key"].astype(str).to_numpy()
    preds = {m: dfs[m]["pred"].to_numpy(dtype=int) for m in MODELS}
    scopes = {"oof": np.ones(len(y), dtype=bool), "fold_a": fold == "fold_a", "fold_b": fold == "fold_b"}
    rows: List[Dict[str, Any]] = []
    acts = sorted(set(activity.tolist()))
    for old, new in PAIRS:
        # overall scopes: attack_all, Hulk, attack_other, normal
        for scope, sm in scopes.items():
            groups = [
                ("attack_all", sm & (y > 0), "attack"),
                ("Hulk", sm & (activity == "DoS Hulk"), "attack"),
                ("attack_other", sm & (y > 0) & (activity != "DoS Hulk"), "attack"),
                ("normal", sm & (y == 0), "normal"),
            ]
            for fg, mask, gt in groups:
                if not mask.any():
                    continue
                is_atk = np.ones(int(mask.sum()), dtype=bool) if gt == "attack" else np.zeros(int(mask.sum()), dtype=bool)
                rows.append(paired_record(old, new, y[mask], preds[old][mask], preds[new][mask], is_atk,
                                          {"seed": int(seed), "scope": scope, "fold": scope if scope != "oof" else "",
                                           "window_key": "", "window_group": "", "activity": "",
                                           "flow_group": fg, "group_type": gt}))
            # activity breakdown for each scope (true activity filter)
            for act in acts:
                mask = sm & (activity == act)
                if not mask.any():
                    continue
                gt = "normal" if act == "BENIGN" else "attack"
                is_atk = np.ones(int(mask.sum()), dtype=bool) if gt == "attack" else np.zeros(int(mask.sum()), dtype=bool)
                rows.append(paired_record(old, new, y[mask], preds[old][mask], preds[new][mask], is_atk,
                                          {"seed": int(seed), "scope": scope, "fold": scope if scope != "oof" else "",
                                           "window_key": "", "window_group": "", "activity": act,
                                           "flow_group": "activity", "group_type": gt}))
        # fold_b window rows (all 142 windows, four flow groups)
        fb_pos = np.where(fold == "fold_b")[0]
        fb_window = window[fb_pos]
        for w in sorted(set(fb_window.tolist())):
            wpos = fb_pos[fb_window == w]
            yy = y[wpos]; aa = activity[wpos]
            wg = fb_win_group.get(w, window_group_of(w, hulk_windows))
            wgroups = [
                ("attack_all", yy > 0, "attack"),
                ("Hulk", aa == "DoS Hulk", "attack"),
                ("attack_other", (yy > 0) & (aa != "DoS Hulk"), "attack"),
                ("normal", yy == 0, "normal"),
            ]
            for fg, lm, gt in wgroups:
                if not lm.any():
                    continue
                idx = wpos[lm]
                is_atk = np.ones(len(idx), dtype=bool) if gt == "attack" else np.zeros(len(idx), dtype=bool)
                rows.append(paired_record(old, new, y[idx], preds[old][idx], preds[new][idx], is_atk,
                                          {"seed": int(seed), "scope": "fold_b_window", "fold": "fold_b",
                                           "window_key": w, "window_group": wg, "activity": "",
                                           "flow_group": fg, "group_type": gt}))
    return rows


def build_metrics_for_seed(seed: int, man: pd.DataFrame, dfs: Mapping[str, pd.DataFrame],
                           hulk_windows: Sequence[str], fb_win_group: Mapping[str, str]) -> List[Dict[str, Any]]:
    y = man["y"].to_numpy(dtype=int); fold = man["fold"].astype(str).to_numpy()
    fb_pos = np.where(fold == "fold_b")[0]; fb_window = man["window_key"].astype(str).to_numpy()[fb_pos]
    rows: List[Dict[str, Any]] = []
    scopes = {"oof": np.ones(len(y), dtype=bool), "fold_a": fold == "fold_a", "fold_b": fold == "fold_b"}
    for model in MODELS:
        pred = dfs[model]["pred"].to_numpy(dtype=int)
        for scope, mask in scopes.items():
            st = metrics_row(y[mask], pred[mask])
            rows.append({"model": model, "seed": int(seed), "scope": scope,
                         "fold": scope if scope != "oof" else "", "window_key": "", "window_group": "",
                         "aggregation": "per_seed", **st})
        for w in sorted(set(fb_window.tolist())):
            idx = fb_pos[fb_window == w]
            st = metrics_row(y[idx], pred[idx])
            rows.append({"model": model, "seed": int(seed), "scope": "fold_b_window", "fold": "fold_b",
                         "window_key": w, "window_group": fb_win_group.get(w, window_group_of(w, hulk_windows)),
                         "aggregation": "per_seed", **st})
    return rows


def window_rates_for_seed(seed: int, df: pd.DataFrame, hulk_windows: Sequence[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """df: fold_b aligned frame with pred_A/pred_A0, y, activity, window_key."""
    windows = sorted(df["window_key"].astype(str).unique().tolist())
    per = []
    for w in windows:
        sub = df[df["window_key"].astype(str) == w]
        hu = sub[sub["activity"] == "DoS Hulk"]; no = sub[sub["y"] == 0]
        hs = len(hu); ns = len(no)
        a_h = int((hu["pred_A"] == 0).sum()); a0_h = int((hu["pred_A0"] == 0).sum())
        a_n = int((no["pred_A"] != 0).sum()); a0_n = int((no["pred_A0"] != 0).sum())
        new_h = int(((hu["pred_A0"] != 0) & (hu["pred_A"] == 0)).sum())
        res_h = int(((hu["pred_A0"] == 0) & (hu["pred_A"] != 0)).sum())
        new_n = int(((no["pred_A0"] == 0) & (no["pred_A"] != 0)).sum())
        eli_n = int(((no["pred_A0"] != 0) & (no["pred_A"] == 0)).sum())
        per.append({"seed": int(seed), "window_key": w, "window_group": window_group_of(w, hulk_windows),
                    "hulk_support": hs, "hulk_miss_A": a_h, "hulk_miss_A0": a0_h,
                    "hulk_miss_rate_A": safe_rate(a_h, hs), "hulk_miss_rate_A0": safe_rate(a0_h, hs),
                    "new_hulk_miss": new_h, "rescued_hulk_miss": res_h,
                    "normal_support": ns, "normal_fp_A": a_n, "normal_fp_A0": a0_n,
                    "normal_fp_rate_A": safe_rate(a_n, ns), "normal_fp_rate_A0": safe_rate(a0_n, ns),
                    "new_normal_fp": new_n, "eliminated_normal_fp": eli_n})
    pdf = pd.DataFrame(per)
    all_h = df[df["activity"] == "DoS Hulk"]
    all_n = df[df["y"] == 0]
    all_hulk_miss_A = int((all_h["pred_A"] == 0).sum())
    all_new_h = int(((all_h["pred_A0"] != 0) & (all_h["pred_A"] == 0)).sum())
    key2 = set(KEY_WINDOWS)
    k2_h = all_h[all_h["window_key"].astype(str).isin(key2)]
    k2_a_miss = int((k2_h["pred_A"] == 0).sum())
    k2_new = int(((k2_h["pred_A0"] != 0) & (k2_h["pred_A"] == 0)).sum())
    share_all = safe_rate(k2_a_miss, all_hulk_miss_A)
    share_new = safe_rate(k2_new, all_new_h)
    ranges = {
        "fold_b_all142": windows,
        "hulk18": [w for w in hulk_windows],
        "key2": list(KEY_WINDOWS),
        "hulk_other16": [w for w in hulk_windows if w not in key2],
        "non_hulk124": [w for w in windows if w not in set(hulk_windows)],
    }
    rows = []
    for rng, ws in ranges.items():
        wset = set(ws)
        sub = df[df["window_key"].astype(str).isin(wset)]
        hu = sub[sub["activity"] == "DoS Hulk"]; no = sub[sub["y"] == 0]
        hs = len(hu); ns = len(no)
        a_h = int((hu["pred_A"] == 0).sum()); a0_h = int((hu["pred_A0"] == 0).sum())
        a_n = int((no["pred_A"] != 0).sum()); a0_n = int((no["pred_A0"] != 0).sum())
        wsub = pdf[pdf["window_key"].isin(wset)]
        # Hulk window-weighted (valid windows with Hulk support)
        hvalid = wsub[wsub["hulk_support"] > 0]
        nvalid = wsub[wsub["normal_support"] > 0]
        row = {
            "seed": int(seed), "aggregation": "per_seed", "range": rng, "n_windows": len(ws),
            "hulk_support": hs, "hulk_miss_A": a_h, "hulk_miss_A0": a0_h,
            "hulk_flow_miss_rate_A": safe_rate(a_h, hs), "hulk_flow_miss_rate_A0": safe_rate(a0_h, hs),
            "hulk_window_miss_rate_A": (float(hvalid["hulk_miss_rate_A"].mean()) if len(hvalid) else None),
            "hulk_window_miss_rate_A0": (float(hvalid["hulk_miss_rate_A0"].mean()) if len(hvalid) else None),
            "hulk_valid_windows": int(len(hvalid)), "hulk_unsupported_windows": int(len(wsub) - len(hvalid)),
            "normal_support": ns, "normal_fp_A": a_n, "normal_fp_A0": a0_n,
            "normal_flow_fp_rate_A": safe_rate(a_n, ns), "normal_flow_fp_rate_A0": safe_rate(a0_n, ns),
            "normal_window_fp_rate_A": (float(nvalid["normal_fp_rate_A"].mean()) if len(nvalid) else None),
            "normal_window_fp_rate_A0": (float(nvalid["normal_fp_rate_A0"].mean()) if len(nvalid) else None),
            "normal_valid_windows": int(len(nvalid)), "normal_unsupported_windows": int(len(wsub) - len(nvalid)),
            "new_hulk_miss": int(((hu["pred_A0"] != 0) & (hu["pred_A"] == 0)).sum()),
            "rescued_hulk_miss": int(((hu["pred_A0"] == 0) & (hu["pred_A"] != 0)).sum()),
            "new_normal_fp": int(((no["pred_A0"] == 0) & (no["pred_A"] != 0)).sum()),
            "eliminated_normal_fp": int(((no["pred_A0"] != 0) & (no["pred_A"] == 0)).sum()),
            "key2_share_of_A_hulk_miss": (share_all if rng in ("fold_b_all142", "hulk18") else None),
            "key2_share_of_new_hulk_miss": (share_new if rng in ("fold_b_all142", "hulk18") else None),
        }
        rows.append(row)
    return rows, per


def connectivity_for_items(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, np.ndarray]]:
    """Per-supervised-flow host/service graph connectivity, deduplicated across reverse edges."""
    out: List[Dict[str, np.ndarray]] = []
    for it in items:
        E = it["edge_index_dict"]
        fh = E[("flow", "to", "host")].detach().cpu().numpy()
        hf = E[("host", "rev_to", "flow")].detach().cpu().numpy()
        fs = E[("flow", "to", "service")].detach().cpu().numpy()
        sf = E[("service", "rev_to", "flow")].detach().cpu().numpy()
        if not np.array_equal(fh, hf[::-1]) or not np.array_equal(fs, sf[::-1]):
            raise RuntimeError("reverse edges are not exact transposes")
        # canonical undirected sets: relation forward sufficient; reverse counted separately per relation
        fwd_host_of_flow: Dict[int, set] = {}; rev_host_of_flow: Dict[int, set] = {}
        host_to_flows: Dict[int, set] = {}
        for f, h in zip(fh[0].tolist(), fh[1].tolist()):
            fwd_host_of_flow.setdefault(int(f), set()).add(int(h)); host_to_flows.setdefault(int(h), set()).add(int(f))
        for h, f in zip(hf[0].tolist(), hf[1].tolist()):
            rev_host_of_flow.setdefault(int(f), set()).add(int(h))
        fwd_svc_of_flow: Dict[int, set] = {}; rev_svc_of_flow: Dict[int, set] = {}
        svc_to_flows: Dict[int, set] = {}
        for f, s in zip(fs[0].tolist(), fs[1].tolist()):
            fwd_svc_of_flow.setdefault(int(f), set()).add(int(s)); svc_to_flows.setdefault(int(s), set()).add(int(f))
        for s, f in zip(sf[0].tolist(), sf[1].tolist()):
            rev_svc_of_flow.setdefault(int(f), set()).add(int(s))
        sup = it["sup_idx"].detach().cpu().numpy().astype(int)
        cols: Dict[str, List[int]] = {k: [] for k in [
            "host_nbr_count", "host_fwd_nbr_count", "host_rev_nbr_count", "service_nbr_count",
            "service_fwd_nbr_count", "service_rev_nbr_count", "host_conn_flows", "service_conn_flows",
            "host_conn_other_flows", "service_conn_other_flows"]}
        for idx in sup.tolist():
            hfwd = fwd_host_of_flow.get(idx, set()); hrev = rev_host_of_flow.get(idx, set())
            hunion = hfwd | hrev
            sfwd = fwd_svc_of_flow.get(idx, set()); srev = rev_svc_of_flow.get(idx, set())
            sunion = sfwd | srev
            hconn = set().union(*[host_to_flows[h] for h in hunion]) if hunion else set()
            sconn = set().union(*[svc_to_flows[s] for s in sunion]) if sunion else set()
            cols["host_nbr_count"].append(len(hunion)); cols["host_fwd_nbr_count"].append(len(hfwd))
            cols["host_rev_nbr_count"].append(len(hrev)); cols["service_nbr_count"].append(len(sunion))
            cols["service_fwd_nbr_count"].append(len(sfwd)); cols["service_rev_nbr_count"].append(len(srev))
            cols["host_conn_flows"].append(len(hconn)); cols["service_conn_flows"].append(len(sconn))
            cols["host_conn_other_flows"].append(len(hconn) - (1 if idx in hconn else 0))
            cols["service_conn_other_flows"].append(len(sconn) - (1 if idx in sconn else 0))
        arr = {k: np.asarray(v, dtype=np.int32) for k, v in cols.items()}
        arr["n_window_supervised"] = np.full(len(sup), int(it["n_sup"]), dtype=np.int32)
        arr["n_window_context"] = np.full(len(sup), int(it["n_total"]) - int(it["n_sup"]), dtype=np.int32)
        out.append(arr)
    return out


@torch.inference_mode()
def replay_one_seed(seed: int, items: Sequence[Mapping[str, Any]], conns: Sequence[Mapping[str, np.ndarray]],
                    fb_man: pd.DataFrame, dfs: Mapping[str, pd.DataFrame], hulk_windows: Sequence[str],
                    fb_win_group: Mapping[str, str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    ps = g.paths("A", "fold_b", seed)
    verified = g.read(ps["verified"])
    wsha = sha(ps["weights"])
    if wsha != verified["hashes"]["weights"]:
        raise RuntimeError(f"weight hash mismatch for A fold_b seed {seed}")
    model = g.reload_model("A", "fold_b", seed)
    frames = []
    for it, conn in zip(items, conns):
        out, f, g_, z, incoming = model(it["x_dict"], it["edge_index_dict"], True)
        sup = it["sup_idx"]
        out_s = out[sup]; f_s = f[sup]; g_s = g_[sup]; z_s = z[sup]; inc_s = incoming[sup]
        logits0 = model.head(f_s)
        pA = torch.softmax(out_s, dim=1); pA0 = torch.softmax(logits0, dim=1)
        margin_A = out_s[:, 0] - out_s[:, 1:].max(dim=1).values
        margin_A0 = logits0[:, 0] - logits0[:, 1:].max(dim=1).values
        topA = torch.topk(out_s, 2, dim=1).values
        topA0 = torch.topk(logits0, 2, dim=1).values
        gapA = topA[:, 0] - topA[:, 1]
        gapA0 = topA0[:, 0] - topA0[:, 1]
        r_s = z_s * g_s
        nf = torch.linalg.vector_norm(f_s, dim=1); ng = torch.linalg.vector_norm(g_s, dim=1)
        nr = torch.linalg.vector_norm(r_s, dim=1)
        keys = it["keys"]
        d = {
            "session": [str(k[0]) for k in keys], "record": [int(k[1]) for k in keys],
            "p_Normal_A": pA[:, 0].cpu().numpy().astype(np.float64),
            "p_Normal_A0": pA0[:, 0].cpu().numpy().astype(np.float64),
            "margin_A": margin_A.cpu().numpy().astype(np.float64),
            "margin_A0": margin_A0.cpu().numpy().astype(np.float64),
            "logit_gap_A": gapA.cpu().numpy().astype(np.float64),
            "logit_gap_A0": gapA0.cpu().numpy().astype(np.float64),
            "tie_A": (gapA <= 1e-12).cpu().numpy(),
            "tie_A0": (gapA0 <= 1e-12).cpu().numpy(),
            "z_mean": z_s.mean(dim=1).cpu().numpy(),
            "z_low_frac": (z_s <= 0.05).float().mean(dim=1).cpu().numpy(),
            "z_high_frac": (z_s >= 0.95).float().mean(dim=1).cpu().numpy(),
            "z_all_low": (z_s <= 0.05).all(dim=1).cpu().numpy(),
            "norm_f": nf.cpu().numpy(), "norm_g": ng.cpu().numpy(), "norm_r": nr.cpu().numpy(),
            "ratio_r_f": (nr / (nf + 1e-8)).cpu().numpy(),
            "incoming": inc_s.cpu().numpy().astype(bool),
            "pred_replay_A": out_s.argmax(dim=1).cpu().numpy().astype(np.int64),
            "pred_replay_A0": logits0.argmax(dim=1).cpu().numpy().astype(np.int64),
        }
        for i in range(5):
            d[f"_rA_{i}"] = pA[:, i].cpu().numpy().astype(np.float64)
            d[f"_rA0_{i}"] = pA0[:, i].cpu().numpy().astype(np.float64)
        for k, v in conn.items():
            d[k] = np.asarray(v)
        frames.append(pd.DataFrame(d))
    rep = pd.concat(frames, ignore_index=True)
    rep["session"] = rep.session.astype(str); rep["record"] = rep.record.astype(int)
    fb_keys = pd.MultiIndex.from_frame(fb_man[["session", "record"]])
    rep = rep.set_index(["session", "record"]).reindex(fb_keys)
    if rep["p_Normal_A"].isna().any():
        raise RuntimeError(f"replay missing keys for seed {seed}")
    rep = rep.reset_index()
    if len(rep) != len(fb_man) or not (rep["session"].astype(str).to_numpy() == fb_man["session"].astype(str).to_numpy()).all() \
            or not (rep["record"].astype(int).to_numpy() == fb_man["record"].astype(int).to_numpy()).all():
        raise RuntimeError(f"replay key alignment failed for seed {seed}")
    fb_m = {m: dfs[m][dfs[m]["fold"] == "fold_b"].reset_index(drop=True) for m in MODELS}
    for m in MODELS:
        if not (fb_m[m]["session"].astype(str).to_numpy() == fb_man["session"].astype(str).to_numpy()).all():
            raise RuntimeError(f"historical fold_b key order mismatch for {m} seed {seed}")
        rep[f"pred_{m}"] = fb_m[m]["pred"].to_numpy(dtype=np.int64)
    # replay-vs-history checks (A and A0 mandatory, full five-class probabilities)
    histA = fb_m["A"][PROBS].to_numpy(dtype=np.float64)
    histA0 = fb_m["A0"][PROBS].to_numpy(dtype=np.float64)
    rA_full = rep[[f"_rA_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
    rA0_full = rep[[f"_rA0_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
    dA = float(np.abs(rA_full - histA).max()) if np.isfinite(rA_full).all() else float("inf")
    dA0 = float(np.abs(rA0_full - histA0).max()) if np.isfinite(rA0_full).all() else float("inf")
    flipsA = int((rA_full.argmax(1) != fb_m["A"]["pred"].to_numpy()).sum())
    flipsA0 = int((rA0_full.argmax(1) != fb_m["A0"]["pred"].to_numpy()).sum())
    first_mismatch_A = first_mismatch_A0 = None
    if dA > 1e-5:
        i = int(np.argmax(np.abs(rA_full - histA).max(1))); first_mismatch_A = {"key": [str(rep.iloc[i]["session"]), int(rep.iloc[i]["record"])], "max_abs_diff": float(np.abs(rA_full[i] - histA[i]).max())}
    if dA0 > 1e-5:
        i = int(np.argmax(np.abs(rA0_full - histA0).max(1))); first_mismatch_A0 = {"key": [str(rep.iloc[i]["session"]), int(rep.iloc[i]["record"])], "max_abs_diff": float(np.abs(rA0_full[i] - histA0[i]).max())}
    info = {"seed": int(seed), "fold": "fold_b", "weight_path": str(ps["weights"]), "weight_sha256": wsha,
            "input_digest": g.read(g.ROOT / "bound.json")["input_digests"]["fold_b"],
            "n_items": len(items), "n_supervised": int(len(rep)),
            "replay_A_max_abs_prob_diff": dA, "replay_A0_max_abs_prob_diff": dA0,
            "replay_A_flips": flipsA, "replay_A0_flips": flipsA0,
            "first_mismatch_A": first_mismatch_A, "first_mismatch_A0": first_mismatch_A0,
            "tie_A_count": int(rep["tie_A"].sum()), "tie_A0_count": int(rep["tie_A0"].sum()),
            "no_incoming_supervised": int((~rep["incoming"].to_numpy()).sum()),
            "A1_Amu_historical_alignment_verified": True}
    if dA > 1e-5 or dA0 > 1e-5 or flipsA or flipsA0:
        raise RuntimeError(f"replay mismatch seed {seed}: A diff {dA} flips {flipsA}; A0 diff {dA0} flips {flipsA0}")
    rep.drop(columns=[f"_rA_{i}" for i in range(5)] + [f"_rA0_{i}" for i in range(5)], inplace=True)
    # attach manifest metadata + historical preds
    for c in ["fold", "window_key", "avail_window", "y", "activity", "capture_batch", "oof_order", "target_order"]:
        if c in fb_man.columns:
            rep[c] = fb_man[c].to_numpy()
    rep["seed"] = int(seed)
    rep["window_group"] = rep["window_key"].astype(str).map(lambda w: fb_win_group.get(w, window_group_of(w, hulk_windows)))
    rep["is_key2"] = rep["window_key"].astype(str).isin(set(KEY_WINDOWS))
    rep["is_hulk_window"] = rep["window_key"].astype(str).isin(set(hulk_windows))
    rep["is_hulk"] = rep["activity"].astype(str) == "DoS Hulk"
    rep["d_pnormal_A_minus_A0"] = rep["p_Normal_A"] - rep["p_Normal_A0"]
    rep["d_margin_A_minus_A0"] = rep["margin_A"] - rep["margin_A0"]
    yv = rep["y"].to_numpy(dtype=int); a0 = rep["pred_A0"].to_numpy(); a1 = rep["pred_A"].to_numpy()
    attack = yv > 0
    out = np.empty(len(rep), dtype=object); gt = np.where(attack, "attack", "normal")
    out[attack & (a0 != 0) & (a1 == 0)] = "new_miss"
    out[attack & (a0 != 0) & (a1 != 0)] = "always_detected"
    out[attack & (a0 == 0) & (a1 != 0)] = "rescued_miss"
    out[attack & (a0 == 0) & (a1 == 0)] = "always_miss"
    nrm = ~attack
    out[nrm & (a0 == 0) & (a1 == 0)] = "always_normal"
    out[nrm & (a0 == 0) & (a1 != 0)] = "new_fp"
    out[nrm & (a0 != 0) & (a1 == 0)] = "eliminated_fp"
    out[nrm & (a0 != 0) & (a1 != 0)] = "always_fp"
    rep["A0A_outcome"] = out; rep["group_type"] = gt
    return rep, info


def build_group_summary(flow_df: pd.DataFrame, hulk_windows: Sequence[str]) -> pd.DataFrame:
    hulk18 = set(hulk_windows); key2 = set(KEY_WINDOWS)
    set_window = {"key2_1059_all_rows": KEY_WINDOWS[0], "key2_1100_all_rows": KEY_WINDOWS[1],
                  "key2_1059_hulk": KEY_WINDOWS[0], "key2_1100_hulk": KEY_WINDOWS[1]}
    rows = []
    for seed in SEEDS:
        sd = flow_df[flow_df["seed"] == seed]
        sets = {
            "fold_b_all": np.ones(len(sd), dtype=bool),
            "fold_b_hulk": sd["is_hulk"].to_numpy(dtype=bool),
            "hulk18_all_rows": sd["is_hulk_window"].to_numpy(dtype=bool),
            "key2_1059_all_rows": (sd["window_key"].astype(str) == KEY_WINDOWS[0]).to_numpy(),
            "key2_1100_all_rows": (sd["window_key"].astype(str) == KEY_WINDOWS[1]).to_numpy(),
            "hulk_other16_all_rows": (sd["window_group"].astype(str) == "hulk_other16").to_numpy(),
            "non_hulk124_all_rows": (sd["window_group"].astype(str) == "non_hulk124").to_numpy(),
            "fold_b_other_activities": (sd["activity"].astype(str) != "DoS Hulk").to_numpy(),
            "key2_1059_hulk": ((sd["window_key"].astype(str) == KEY_WINDOWS[0]) & sd["is_hulk"]).to_numpy(),
            "key2_1100_hulk": ((sd["window_key"].astype(str) == KEY_WINDOWS[1]) & sd["is_hulk"]).to_numpy(),
            "hulk_other16_hulk": ((sd["window_group"].astype(str) == "hulk_other16") & sd["is_hulk"]).to_numpy(),
        }
        for name, mask in sets.items():
            sub = sd[mask]
            for outcome in ALL_OUTCOMES:
                q = sub[sub["A0A_outcome"] == outcome]
                for metric in GROUP_SUMMARY_METRICS:
                    vals = q[metric].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    n = len(vals)
                    p05, p50, p95 = (np.quantile(vals, [0.05, 0.5, 0.95]).tolist() if n else [None, None, None])
                    rows.append({"seed": int(seed), "aggregation": "per_seed", "analysis_set": name,
                                 "window_key": set_window.get(name, ""), "outcome_group": outcome,
                                 "group_type": OUTCOME_TYPE[outcome], "metric": metric,
                                 "n_rows": int(len(q)), "n_valid": int(n), "p05": p05, "p50": p50, "p95": p95})
    df = pd.DataFrame(rows)
    num = ["n_rows", "n_valid", "p05", "p50", "p95"]
    mean = (df.groupby(["analysis_set", "window_key", "outcome_group", "group_type", "metric"], dropna=False)[num]
            .mean().reset_index())
    mean["seed"] = "mean"; mean["aggregation"] = "mean_of_seeds"
    mean = mean[["seed", "aggregation", "analysis_set", "window_key", "outcome_group", "group_type", "metric", "n_rows", "n_valid", "p05", "p50", "p95"]]
    return pd.concat([df, mean], ignore_index=True)


def build_cross_seed(flow_df: pd.DataFrame, hulk_windows: Sequence[str]) -> pd.DataFrame:
    key2 = set(KEY_WINDOWS); hulk18 = set(hulk_windows)
    subsets = {
        "fold_b_Hulk": flow_df["is_hulk"].to_numpy(dtype=bool),
        "key2_Hulk": ((flow_df["window_key"].astype(str).isin(key2)) & flow_df["is_hulk"]).to_numpy(),
        "hulk18_normal": ((flow_df["is_hulk_window"].to_numpy(dtype=bool)) & (flow_df["y"].to_numpy() == 0)),
        "hulk18_all_rows": flow_df["is_hulk_window"].to_numpy(dtype=bool),
    }
    rows = []
    keys = ["session", "record"]
    for name, mask in subsets.items():
        sub = flow_df[mask]
        pv = sub.pivot(index=keys, columns="seed", values=["pred_A0", "pred_A", "p_Normal_A0", "p_Normal_A", "margin_A0", "margin_A"])
        for other in (42, 2027):
            a0_3407 = pv[("pred_A0", 3407)].to_numpy(); a0_o = pv[("pred_A0", other)].to_numpy()
            a_3407 = pv[("pred_A", 3407)].to_numpy(); a_o = pv[("pred_A", other)].to_numpy()
            def cnt(x, y):
                return int((x & y).sum())
            r = {"subset": name, "compare": f"3407_vs_{other}", "n_keys": int(len(pv)),
                 "A0_normal_3407": int((a0_3407 == 0).sum()), "A0_normal_other": int((a0_o == 0).sum()),
                 "A0_only_3407": cnt(a0_3407 == 0, a0_o != 0), "A0_only_other": cnt(a0_3407 != 0, a0_o == 0),
                 "A0_both": cnt(a0_3407 == 0, a0_o == 0), "A0_neither": cnt(a0_3407 != 0, a0_o != 0),
                 "A_normal_3407": int((a_3407 == 0).sum()), "A_normal_other": int((a_o == 0).sum()),
                 "A_only_3407": cnt(a_3407 == 0, a_o != 0), "A_only_other": cnt(a_3407 != 0, a_o == 0),
                 "A_both": cnt(a_3407 == 0, a_o == 0), "A_neither": cnt(a_3407 != 0, a_o != 0)}
            for col in ("p_Normal_A0", "p_Normal_A", "margin_A0", "margin_A"):
                r[f"median_{col}_3407"] = float(np.median(pv[(col, 3407)].to_numpy()))
                r[f"median_{col}_other"] = float(np.median(pv[(col, other)].to_numpy()))
            rows.append(r)
    return pd.DataFrame(rows)


def manifest_file_list(out: Path) -> List[Dict[str, Any]]:
    files = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "checksums.txt":
            files.append({"path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": sha(p)})
    return files


def write_checksums(out: Path) -> None:
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "checksums.txt")
    lines = [f"{sha(p)}  {p.relative_to(out).as_posix()}" for p in files]
    (out / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    out = Path(args.out_dir)
    if out.exists():
        raise SystemExit(f"REFUSE overwrite existing diagnosis dir: {out}; choose a new timestamped dir")
    out.mkdir(parents=True)
    work = {"out_dir": str(out)}
    # -------- section 2 input checks (before) --------
    before = run_input_checks()
    write_json(out / "input_checks_before.json", before)
    if any(before[k]["returncode"] != 0 for k in ("g3_122d_checksums", "audit_122D_checksums", "audit_122D_verify")):
        raise SystemExit("REFUSE: 122D read-only checks failed before diagnosis")
    if before["g3_122d_checksums"]["ok_lines"] != 198 or before["audit_122D_checksums"]["ok_lines"] != 47:
        raise SystemExit("REFUSE: unexpected 122D checksum manifest sizes")
    if "PASS decisions {'primary': [False, False], 'cost': [True, False], 'effective': False, 'net': False, 'accuracy_goal': False}" not in "\n".join(before["audit_122D_verify"]["stdout_tail"]):
        raise SystemExit("REFUSE: audit_122D decision fingerprint changed")
    # -------- load / align / replay / tables --------
    data, man = g.load()
    man = man.copy(); man["session"] = man.session.astype(str); man["record"] = man.record.astype(int)
    man["fold"] = man.fold.astype(str); man["window_key"] = man.window_key.astype(str)
    if len(man) != 704192 or man.duplicated(KEY).any():
        raise RuntimeError("manifest keys")
    fold_counts = man.groupby("fold").size().to_dict()
    win_counts = man.groupby("fold")["window_key"].nunique().to_dict()
    if fold_counts != {"fold_a": 227699, "fold_b": 476493} or win_counts != {"fold_a": 159, "fold_b": 142}:
        raise RuntimeError(f"manifest counts unexpected: {fold_counts} {win_counts}")
    bound = g.read(R / "bound.json")
    v = adapter.build_verified_views(g.VIEW, data, "fold_b", bound)
    if v["combined_digest"] != bound["input_digests"]["fold_b"]:
        raise RuntimeError("fold_b verified input digest mismatch")
    items = trainer._prepare_items(v["views_val"], "gat")
    if len(items) != 142 or sum(int(it["n_sup"]) for it in items) != 476493:
        raise RuntimeError("fold_b items count")
    if sum(int(it["n_total"]) - int(it["n_sup"]) for it in items) != 46756:
        raise RuntimeError("fold_b context flow count")
    conns = connectivity_for_items(items)
    fb_man = man[man["fold"] == "fold_b"].reset_index(drop=True)
    hulk_windows = sorted(fb_man.loc[fb_man["activity"] == "DoS Hulk", "window_key"].unique().tolist())
    if len(hulk_windows) != 18 or not set(KEY_WINDOWS).issubset(set(hulk_windows)):
        raise RuntimeError("Hulk window set")
    fb_win_group = {w: window_group_of(w, hulk_windows) for w in fb_man["window_key"].unique().tolist()}
    align_infos = []; replay_infos = []; metric_rows = []; paired_rows = []; wr_rows = []; wl_rows = []; diag_frames = []
    for seed in SEEDS:
        dfs: Dict[str, pd.DataFrame] = {}; infos = {}
        for model in MODELS:
            d, info = load_model(model, int(seed), man)
            dfs[model] = d; infos[model] = info
        align_infos.append({"seed": int(seed), "models": infos})
        metric_rows.extend(build_metrics_for_seed(int(seed), man, dfs, hulk_windows, fb_win_group))
        prows = build_pairs_for_seed(int(seed), man, dfs, hulk_windows, fb_win_group)
        validate_paired_table(pd.DataFrame(prows))
        paired_rows.extend(prows)
        # fold_b frame for window rates
        fbmask = dfs["A"]["fold"].to_numpy() == "fold_b"
        fb = dfs["A"].loc[fbmask, ["session", "record", "window_key", "activity", "y"]].reset_index(drop=True)
        fb["pred_A"] = dfs["A"].loc[fbmask, "pred"].to_numpy(dtype=int)
        fb["pred_A0"] = dfs["A0"].loc[fbmask, "pred"].to_numpy(dtype=int)
        wr, wl = window_rates_for_seed(int(seed), fb, hulk_windows)
        wr_rows.extend(wr); wl_rows.extend(wl)
        diag, rinfo = replay_one_seed(int(seed), items, conns, fb_man, dfs, hulk_windows, fb_win_group)
        diag_frames.append(diag); replay_infos.append(rinfo)
        print(f"[g3_miss] seed {seed} aligned/replayed: {rinfo['n_supervised']} flows, "
              f"A diff {rinfo['replay_A_max_abs_prob_diff']:.3g}, A0 diff {rinfo['replay_A0_max_abs_prob_diff']:.3g}", flush=True)
    # -------- metrics with mean rows --------
    mm = pd.DataFrame(metric_rows)
    numcols = [c for c in mm.columns if c not in ("model", "seed", "scope", "fold", "window_key", "window_group", "aggregation")]
    mean = mm.groupby(["model", "scope", "fold", "window_key", "window_group"], dropna=False)[numcols].mean().reset_index()
    mean["seed"] = "mean"; mean["aggregation"] = "mean_of_seeds"
    mm = pd.concat([mm, mean[mm.columns]], ignore_index=True)
    mm.to_csv(out / "model_metrics.csv", index=False)
    # -------- paired counts --------
    pc = pd.DataFrame(paired_rows)
    validate_paired_table(pc)
    pc.to_csv(out / "paired_counts.csv", index=False)
    # -------- window rates with mean rows last --------
    wrdf = pd.DataFrame(wr_rows)
    meanwr = wrdf.groupby(["range"], dropna=False)[[c for c in wrdf.columns if c not in ("seed", "aggregation", "range")]].mean().reset_index()
    meanwr["seed"] = "mean"; meanwr["aggregation"] = "mean_of_seeds"
    wrdf = pd.concat([wrdf, meanwr[wrdf.columns]], ignore_index=True)
    wrdf.to_csv(out / "window_rates.csv", index=False)
    pd.DataFrame(wl_rows).to_csv(out / "window_level_rates.csv", index=False)
    # -------- flow diagnostics --------
    fd = pd.concat(diag_frames, ignore_index=True)
    fd = fd.sort_values(["seed", "oof_order"], kind="stable").reset_index(drop=True)
    if len(fd) != 1429479:
        raise RuntimeError(f"flow_diagnostics rows {len(fd)} != 1429479")
    if fd.duplicated(["seed", "session", "record"]).any():
        raise RuntimeError("flow_diagnostics duplicate keys")
    fd.to_parquet(out / "flow_diagnostics.parquet", index=False)
    # -------- group / cross-seed summaries --------
    gs = build_group_summary(fd, hulk_windows); gs.to_csv(out / "group_summary.csv", index=False)
    cs = build_cross_seed(fd, hulk_windows); cs.to_csv(out / "cross_seed_summary.csv", index=False)
    # -------- known acceptance checks from 123 section 3 --------
    def pair_sum(seed, old, new, scope, fg, wsets):
        q = pc[(pc["pair"] == f"{old}->{new}") & (pc["seed"] == seed) & (pc["scope"] == scope)
               & (pc["flow_group"] == fg) & (pc["window_key"].isin(wsets))]
        return q
    expected = {
        "42": {"hulk": (422, 2162, 1746, 6), "key2_h": (116, 689), "key2_n": (583, 0)},
        "2027": {"hulk": (330, 9856, 9532, 6), "key2_h": (216, 2524), "key2_n": (330, 0)},
        "3407": {"hulk": (34, 56904, 56870, 0), "key2_h": (33, 29472), "key2_n": (198, 0)},
    }
    checks = []
    for seed in SEEDS:
        q18 = pc[(pc["pair"] == "A0->A") & (pc["seed"] == int(seed)) & (pc["scope"] == "fold_b_window")
                 & (pc["flow_group"] == "Hulk") & (pc["window_group"].isin(["key2_1059", "key2_1100", "hulk_other16"]))]
        vals = (int(q18["n_support"].sum()), int(q18["bad_old"].sum()), int(q18["bad_new"].sum()),
                int(q18["new_bad"].sum()), int(q18["rescued"].sum()))
        exp = expected[str(seed)]["hulk"]
        checks.append({"check": f"{seed}_18win_hulk", "values": vals, "expected": (154669, exp[0], exp[1], exp[2], exp[3]), "ok": bool(vals == (154669, exp[0], exp[1], exp[2], exp[3]))})
        qk2h = pc[(pc["pair"] == "A0->A") & (pc["seed"] == int(seed)) & (pc["scope"] == "fold_b_window")
                  & (pc["flow_group"] == "Hulk") & (pc["window_group"].isin(["key2_1059", "key2_1100"]))]
        v2 = (int(qk2h["n_support"].sum()), int(qk2h["bad_old"].sum()), int(qk2h["bad_new"].sum()))
        checks.append({"check": f"{seed}_key2_hulk", "values": v2, "expected": (29622, expected[str(seed)]["key2_h"][0], expected[str(seed)]["key2_h"][1]), "ok": bool(v2 == (29622, expected[str(seed)]["key2_h"][0], expected[str(seed)]["key2_h"][1]))})
        qk2n = pc[(pc["pair"] == "A0->A") & (pc["seed"] == int(seed)) & (pc["scope"] == "fold_b_window")
                  & (pc["flow_group"] == "normal") & (pc["window_group"].isin(["key2_1059", "key2_1100"]))]
        v3 = (int(qk2n["n_support"].sum()), int(qk2n["bad_old"].sum()), int(qk2n["bad_new"].sum()))
        checks.append({"check": f"{seed}_key2_normal", "values": v3, "expected": (3004, expected[str(seed)]["key2_n"][0], expected[str(seed)]["key2_n"][1]), "ok": bool(v3 == (3004, expected[str(seed)]["key2_n"][0], expected[str(seed)]["key2_n"][1]))})
    # 18-window total supports Hulk/normal (same across seeds)
    qallh = pc[(pc["pair"] == "A0->A") & (pc["seed"] == 42) & (pc["scope"] == "fold_b_window") & (pc["flow_group"] == "Hulk")
               & (pc["window_group"].isin(["key2_1059", "key2_1100", "hulk_other16"]))]
    qalln = pc[(pc["pair"] == "A0->A") & (pc["seed"] == 42) & (pc["scope"] == "fold_b_window") & (pc["flow_group"] == "normal")
               & (pc["window_group"].isin(["key2_1059", "key2_1100", "hulk_other16"]))]
    checks.append({"check": "18win_support_hulk_normal", "values": (int(qallh["n_support"].sum()), int(qalln["n_support"].sum())), "expected": (154669, 18158), "ok": bool((int(qallh["n_support"].sum()), int(qalln["n_support"].sum())) == (154669, 18158))})
    # 3407 key2 Hulk A1 / Amu misses
    for arm, exp in (("A1", 29622), ("Amu", 29417)):
        q = pc[(pc["pair"] == f"{arm}->A") & (pc["seed"] == 3407) & (pc["scope"] == "fold_b_window") & (pc["flow_group"] == "Hulk")
               & (pc["window_group"].isin(["key2_1059", "key2_1100"]))]
        v = int(q["bad_old"].sum())
        checks.append({"check": f"3407_key2_hulk_{arm}_miss", "values": v, "expected": exp, "ok": bool(v == exp)})
    # 3407 hulk18 flow/window rates
    w3407 = wrdf[(wrdf["seed"] == 3407) & (wrdf["range"] == "hulk18")].iloc[0]
    checks.append({"check": "3407_hulk18_flow_window_rate", "values": (float(w3407["hulk_flow_miss_rate_A"]), float(w3407["hulk_window_miss_rate_A"])),
                   "expected_approx": (0.3679082428, 0.2505760868),
                   "ok": bool(abs(float(w3407["hulk_flow_miss_rate_A"]) - 0.3679082428) < 5e-7 and abs(float(w3407["hulk_window_miss_rate_A"]) - 0.2505760868) < 5e-7)})
    known_ok = all(c["ok"] for c in checks)
    if not known_ok:
        bad = [c for c in checks if not c["ok"]]
        raise RuntimeError(f"known acceptance checks failed: {bad}")
    # -------- write alignment/replay JSON --------
    alignment = {"generated_at": time.strftime("%FT%T%z"), "manifest": {"rows": int(len(man)),
                 "fold_counts": {k: int(v) for k, v in fold_counts.items()}, "window_counts": {k: int(v) for k, v in win_counts.items()},
                 "manifest_sha256": sha(Path("results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz"))},
                 "checks": align_infos,
                 "all_unique": True, "missing_total": 0, "extra_total": 0, "duplicate_total": 0,
                 "field_mismatch_total": 0, "prob_argmax_mismatch_total": 0,
                 "note": "aligned per model/seed by session+record to M3 manifest; fields checked: fold, window_key, avail_window, y, activity, capture_batch; probabilities finite/[0,1]/sum<=1e-5/argmax=pred"}
    write_json(out / "alignment.json", alignment)
    replay_json = {"generated_at": time.strftime("%FT%T%z"), "fold": "fold_b", "rows": "3 seeds x 476,493 = 1,429,479",
                   "replay_weights": 3, "replayed_arm": "A", "conditions": ["A (learned z)", "A0 (forced z=0)"],
                   "A1_Amu": "historical verified predictions used (not replayed); same keys aligned; A1=z=1, Amu=train-fold per-dim mean",
                   "seed_details": replay_infos, "all_passed": all(x["replay_A_flips"] == 0 and x["replay_A0_flips"] == 0
                   and x["replay_A_max_abs_prob_diff"] <= 1e-5 and x["replay_A0_max_abs_prob_diff"] <= 1e-5 for x in replay_infos)}
    write_json(out / "replay.json", replay_json)
    # -------- after input checks --------
    after = run_input_checks()
    write_json(out / "input_checks_after.json", after)
    if any(after[k]["returncode"] != 0 for k in ("g3_122d_checksums", "audit_122D_checksums", "audit_122D_verify")):
        raise RuntimeError("input checks failed after diagnosis")
    if after["g3_122d_checksums"]["ok_lines"] != 198 or after["audit_122D_checksums"]["ok_lines"] != 47:
        raise RuntimeError("input checksum sizes changed after diagnosis")
    # save logs
    (out / "input_checks_before.log").write_text(json.dumps(before, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "input_checks_after.log").write_text(json.dumps(after, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # -------- manifest --------
    outputs = manifest_file_list(out)
    manifest = {
        "task": "123 G3 concentrated-miss offline diagnosis",
        "generated_at": time.strftime("%FT%T%z"), "out_dir": str(out), "elapsed_s": round(time.perf_counter() - t0, 2),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True).stdout.strip(),
        "git_status_short": subprocess.run(["git", "status", "--short"], cwd=str(REPO), capture_output=True, text=True).stdout.strip().splitlines(),
        "scope": "offline diagnosis only; no new training; no G3/A/B/P/N model training; no threshold search",
        "training_runs": 0, "replay_weights": 3, "new_formal_training": 0,
        "inputs": {"g3_122d_checksums": {"sha256": sha(R / "checksums.txt"), "lines": 198, "before_rc": before["g3_122d_checksums"]["returncode"], "after_rc": after["g3_122d_checksums"]["returncode"]},
                   "audit_122D_checksums": {"sha256": sha(REPO / "results/audit_122D/checksums.txt"), "lines": 47, "before_rc": before["audit_122D_checksums"]["returncode"], "after_rc": after["audit_122D_checksums"]["returncode"]},
                   "freeze": {"path": str(R / "freeze.json"), "sha256": sha(R / "freeze.json"), "sha256_expected": "c9d46f53fd8376fb56a2b5b3e2b4e05d01a767bbf51100619e09906189efde4b"},
                   "bound": {"path": str(R / "bound.json"), "sha256": sha(R / "bound.json")},
                   "prepared_manifest": {"path": "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz", "sha256": sha(REPO / "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz")},
                   "prepared_checksums": {"path": "results/p2/m3_20261230_1400/prepared/prepared_checksums.txt", "sha256": sha(REPO / "results/p2/m3_20261230_1400/prepared/prepared_checksums.txt")}},
        "audit_122D_verify_before": before["audit_122D_verify"], "audit_122D_verify_after": after["audit_122D_verify"],
        "input_checks_before_after_ok": True,
        "known_acceptance_checks": {"all_ok": known_ok, "checks": checks},
        "outputs": outputs,
        "commands": {
            "run": [sys.executable, "-B", "scripts/p2/g3_miss_diagnosis.py", *sys.argv[1:]],
            "readonly_checks": ["(cd results/p2/g3_122d && shasum -a 256 -c checksums.txt)",
                                "(cd results/audit_122D && shasum -a 256 -c checksums.txt)",
                                ".venv/bin/python -B results/audit_122D/verify.py"]},
        "code": {"g3_miss_diagnosis.py": sha(REPO / "scripts/p2/g3_miss_diagnosis.py"),
                 "tests/p2/test_g3_miss_diagnosis.py": (sha(REPO / "tests/p2/test_g3_miss_diagnosis.py") if (REPO / "tests/p2/test_g3_miss_diagnosis.py").exists() else None)},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
                        "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "cpu": platform.processor()},
    }
    write_json(out / "manifest.json", manifest)
    write_checksums(out)
    print(json.dumps({"out_dir": str(out), "rows_flow_diagnostics": int(len(fd)), "known_ok": known_ok,
                      "replay": [{"seed": x["seed"], "A_diff": x["replay_A_max_abs_prob_diff"], "A0_diff": x["replay_A0_max_abs_prob_diff"], "A_flips": x["replay_A_flips"], "A0_flips": x["replay_A0_flips"]} for x in replay_infos],
                      "elapsed_s": manifest["elapsed_s"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
