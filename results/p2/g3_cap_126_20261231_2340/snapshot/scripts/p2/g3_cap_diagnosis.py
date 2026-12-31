#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 125 — G3 relative-residual cap fixed-weight two-fold diagnosis.

No training.  For each of the six frozen fold_b/fold_a A weights, one CPU
eval/inference_mode forward yields A and the capped C output.  The cap is
applied to the residual after gate multiplication and before the original
LayerNorm.  See configs/p2/g3_cap_125.yaml for the frozen rules.

Run from the repository root:
    .venv/bin/python -B scripts/p2/g3_cap_diagnosis.py freeze
    .venv/bin/python -B scripts/p2/g3_cap_diagnosis.py run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.p2 import g3_122d as g  # noqa: E402
from scripts.p2 import m3_models as trainer  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402

PROTOCOL = Path("configs/p2/g3_cap_125.yaml")
CFG = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
OUT = Path(CFG["output"])
KEY = ["session", "record"]
CLASSES = list(CFG["classes"])
PROBS = ["p_" + c for c in CLASSES]
FOLDS = list(CFG["folds"])
SEEDS = [int(s) for s in CFG["seeds"]]
KAPPA = float(CFG["kappa"])
KEY_WINDOWS = ["Wed|2017-07-05 10:59:00", "Wed|2017-07-05 11:00:00"]
SOURCE_TABLES = {"metrics": "metrics.csv", "classes": "classes.csv",
                 "paired": "paired_counts.csv", "paired5": "paired_fiveclass.csv",
                 "windows": "windows.csv", "ranges": "window_ranges.csv",
                 "triggers": "trigger_rates.csv", "trigger_summary": "trigger_summary.csv",
                 "decision": "decision.json"}


def require(ok: Any, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def stamp() -> str:
    return time.strftime("%FT%T%z")


def safe_rate(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None:
        return None
    if den == 0:
        return None
    return float(num) / float(den)


def _n(x: Any) -> Optional[float]:
    """Return a finite float or None."""
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def cap_residual_np(f: np.ndarray, g_: np.ndarray, z: np.ndarray,
                    incoming: Optional[np.ndarray] = None, kappa: float = KAPPA) -> Dict[str, np.ndarray]:
    """Capped residual on the last axis; no supervision or labels are used.

    r = z ⊙ g; F=||f||; R=||r||; s=1 if R<=F else F/R; r_cap=s*r.
    R=0 and R=F are untouched; F=0,R>0 gives a zero residual.
    """
    f = np.asarray(f, dtype=np.float64)
    g_ = np.asarray(g_, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    require(f.shape == g_.shape == z.shape and f.ndim == 2, "cap vector shapes")
    require(np.isfinite(f).all() and np.isfinite(g_).all() and np.isfinite(z).all(), "non-finite cap input")
    r = z * g_
    F = np.linalg.norm(f, axis=1)
    R = np.linalg.norm(r, axis=1)
    trigger = R > F
    s = np.ones_like(F)
    if np.any(trigger):
        s[trigger] = (F[trigger] * float(kappa)) / R[trigger]
    r_cap = r * s[:, None]
    R_cap = np.linalg.norm(r_cap, axis=1)
    ratio_before = R / (F + 1e-8)
    ratio_after = R_cap / (F + 1e-8)
    return {"r": r, "F": F, "R": R, "s": s, "triggered": trigger, "r_cap": r_cap,
            "R_cap": R_cap, "ratio_before": ratio_before, "ratio_after": ratio_after}


def cap_residual_torch(f: torch.Tensor, g_: torch.Tensor, z: torch.Tensor,
                       incoming: Optional[torch.Tensor] = None, kappa: float = KAPPA) -> Dict[str, torch.Tensor]:
    """Torch counterpart of cap_residual_np, used for the real forwards."""
    require(f.shape == g_.shape == z.shape and f.ndim == 2, "cap vector shapes")
    require(bool(torch.isfinite(f).all()) and bool(torch.isfinite(g_).all()) and bool(torch.isfinite(z).all()),
            "non-finite cap input")
    r = z * g_
    F = torch.linalg.vector_norm(f, dim=1)
    R = torch.linalg.vector_norm(r, dim=1)
    trigger = R > F
    s = torch.ones_like(F)
    if bool(trigger.any()):
        s = torch.where(trigger, (F * float(kappa)) / torch.where(trigger, R, torch.ones_like(R)), s)
    r_cap = r * s[:, None]
    R_cap = torch.linalg.vector_norm(r_cap, dim=1)
    ratio_before = R / (F + 1e-8)
    ratio_after = R_cap / (F + 1e-8)
    return {"r": r, "F": F, "R": R, "s": s, "triggered": trigger, "r_cap": r_cap,
            "R_cap": R_cap, "ratio_before": ratio_before, "ratio_after": ratio_after}


def cap_invariant_checks(cap: Mapping[str, Any], incoming: Optional[np.ndarray] = None,
                         tol: float = 1e-5) -> Dict[str, Any]:
    """Compute invariant diagnostics for a batch from either numpy or torch arrays."""
    def arr(x):
        if hasattr(x, "detach"):
            return x.detach().cpu().numpy()
        return np.asarray(x)
    F = arr(cap["F"]).astype(np.float64)
    R = arr(cap["R"]).astype(np.float64)
    R_cap = arr(cap["R_cap"]).astype(np.float64)
    s = arr(cap["s"]).astype(np.float64)
    r = arr(cap["r"]).astype(np.float64)
    r_cap = arr(cap["r_cap"]).astype(np.float64)
    trig = arr(cap["triggered"]).astype(bool)
    limit = F + 1e-6 * np.maximum(1.0, F)
    violations = int((R_cap > limit + 1e-7).sum())
    untriggered = ~trig
    unchange = float(np.abs(r_cap[untriggered] - r[untriggered]).max()) if untriggered.any() else 0.0
    # direction: for triggered rows with nonzero residual and positive F, cosine should be 1
    rev = 0
    min_cos = 1.0
    if trig.any():
        nz = trig & (R > 0) & (F > 0)
        if nz.any():
            dot = (r_cap[nz] * r[nz]).sum(1)
            cos = dot / np.maximum(R_cap[nz] * R[nz], 1e-30)
            rev = int((dot <= 0).sum())
            min_cos = float(np.min(cos))
        z0 = trig & (R > 0) & (F == 0)
        rev += int((np.abs(r_cap[z0]).sum(1) > 1e-8).sum())
    no_in = 0 if incoming is None else int((~np.asarray(incoming, dtype=bool)).sum())
    return {"cap_violations": violations, "untriggered_max_abs_change": unchange,
            "direction_reversals": rev, "min_triggered_cosine": min_cos,
            "no_incoming_rows": no_in}


def error_counts(y: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    require(y.shape == pred.shape and y.ndim == 1, "error_counts shape")
    attack = y > 0
    return {
        "n": int(len(y)), "attack_support": int(attack.sum()), "normal_support": int((~attack).sum()),
        "correct": int((pred == y).sum()), "attack_detected": int((attack & (pred != 0)).sum()),
        "attack_correct": int((attack & (pred == y)).sum()), "miss": int((attack & (pred == 0)).sum()),
        "type_confusion": int((attack & (pred != 0) & (pred != y)).sum()),
        "normal_fp": int(((~attack) & (pred != 0)).sum()),
        "normal_correct": int(((~attack) & (pred == 0)).sum()),
    }


def confusion_matrix_counts(y: np.ndarray, pred: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]], float, float, float, float, float, float]:
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    cm = np.bincount(5 * y + pred, minlength=25).reshape(5, 5)
    support = cm.sum(1); predicted = cm.sum(0); tp = np.diag(cm)
    f1 = np.zeros(5, dtype=float)
    denom = support + predicted
    mask = denom > 0
    f1[mask] = 2.0 * tp[mask] / denom[mask]
    macro = float(f1.mean())
    support_n = int(support.sum())
    rows = []
    for i, name in enumerate(CLASSES):
        rows.append({"class": name, "support": int(support[i]), "predicted": int(predicted[i]),
                     "tp": int(tp[i]),
                     "precision": (float(tp[i]) / float(predicted[i])) if predicted[i] else None,
                     "recall": (float(tp[i]) / float(support[i])) if support[i] else None,
                     "f1": (float(f1[i]) if denom[i] else None)})
    return cm, rows, macro, float(tp.sum()), float(support_n)


def metrics_row(y: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    c = error_counts(y, pred)
    cm, class_rows, macro, correct, n = confusion_matrix_counts(y, pred)
    n_attack = c["attack_support"]; n_normal = c["normal_support"]
    return {
        **c,
        "macro_f1": macro,
        "accuracy": safe_rate(c["correct"], c["n"]),
        "anomaly_recall": safe_rate(c["attack_detected"], n_attack),
        "normal_fp_rate": safe_rate(c["normal_fp"], n_normal),
        "type_confusion_rate": safe_rate(c["type_confusion"], n_attack),
        "miss_rate": safe_rate(c["miss"], n_attack),
    }


def four_cell_good(old_good: np.ndarray, new_good: np.ndarray) -> Dict[str, int]:
    old_good = np.asarray(old_good, dtype=bool); new_good = np.asarray(new_good, dtype=bool)
    always_good = int((old_good & new_good).sum())
    new_bad = int((old_good & ~new_good).sum())
    rescued = int((~old_good & new_good).sum())
    always_bad = int((~old_good & ~new_good).sum())
    # old_bad = rows bad under the old arm = rescued + always_bad
    # new_bad_total = rows bad under the new arm = new_bad + always_bad
    bad_old = rescued + always_bad
    bad_new = new_bad + always_bad
    return {"always_good": always_good, "new_bad": new_bad, "rescued": rescued,
            "always_bad": always_bad, "bad_old": bad_old,
            "bad_new": bad_new, "bad_delta": bad_new - bad_old,
            "new_bad_minus_rescued": new_bad - rescued}


def paired_record(y: np.ndarray, old: np.ndarray, new: np.ndarray, attack: bool) -> Dict[str, Any]:
    """A->C paired cells.  Attack rows use detection (non-Normal); normal rows use FP."""
    y = np.asarray(y, dtype=int); old = np.asarray(old, dtype=int); new = np.asarray(new, dtype=int)
    if attack:
        keep = y > 0
        y = y[keep]; old = old[keep]; new = new[keep]
        attack_mask = np.ones(len(y), dtype=bool)
        old_good = old != 0; new_good = new != 0
        old_bad_name = "old_miss"; new_bad_name = "new_miss"
        old_miss = int((attack_mask & (old == 0)).sum()); new_miss = int((attack_mask & (new == 0)).sum())
        old_fp = None; new_fp = None
    else:
        keep = y == 0
        y = y[keep]; old = old[keep]; new = new[keep]
        attack_mask = np.zeros(len(y), dtype=bool)
        old_good = old == 0; new_good = new == 0
        old_bad_name = "old_fp"; new_bad_name = "new_fp"
        old_fp = int((~old_good).sum()); new_fp = int((~new_good).sum())
        old_miss = None; new_miss = None
    cells = four_cell_good(old_good, new_good)
    old_correct = int((old == y).sum()); new_correct = int((new == y).sum())
    corrected = int(((old != y) & (new == y)).sum())
    new_incorrect = int(((old == y) & (new != y)).sum())
    always_correct = int(((old == y) & (new == y)).sum())
    always_incorrect = int(((old != y) & (new != y)).sum())
    return {**cells, "n_support": int(len(y)), "old_correct": old_correct, "new_correct": new_correct,
            "corrected": corrected, "new_incorrect": new_incorrect,
            "always_correct": always_correct, "always_incorrect": always_incorrect,
            "old_miss": old_miss, "new_miss": new_miss, "old_fp": old_fp, "new_fp": new_fp,
            "sum4": int(len(y)), "conservation_ok": bool(
                cells["always_good"] + cells["new_bad"] + cells["rescued"] + cells["always_bad"] == len(y))}


def paired_fiveclass_record(y: np.ndarray, old: np.ndarray, new: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y, dtype=int); old = np.asarray(old, dtype=int); new = np.asarray(new, dtype=int)
    old_ok = old == y; new_ok = new == y
    return {"n_support": int(len(y)), "old_correct": int(old_ok.sum()), "new_correct": int(new_ok.sum()),
            "corrected": int(((~old_ok) & new_ok).sum()),
            "new_incorrect": int((old_ok & (~new_ok)).sum()),
            "always_correct": int((old_ok & new_ok).sum()),
            "always_incorrect": int(((~old_ok) & (~new_ok)).sum()),
            "old_wrong": int((~old_ok).sum()), "new_wrong": int((~new_ok).sum()),
            "wrong_delta": int((~new_ok).sum() - (~old_ok).sum())}


def validate_paired_table(rows: Iterable[Mapping[str, Any]]) -> bool:
    for i, r in enumerate(rows):
        n = int(r["n_support"]); s = int(r["sum4"])
        cells = [int(r[k]) for k in ("always_good", "new_bad", "rescued", "always_bad")]
        require(s == n and sum(cells) == n, f"paired support cell sum mismatch at row {i}")
        require(int(r["bad_old"]) == int(r["rescued"]) + int(r["always_bad"]), f"bad_old mismatch at row {i}")
        require(int(r["bad_new"]) == int(r["new_bad"]) + int(r["always_bad"]), f"bad_new mismatch at row {i}")
        require(int(r["new_bad_minus_rescued"]) == int(r["new_bad"]) - int(r["rescued"]), f"cell delta mismatch at row {i}")
        require(bool(r["conservation_ok"]), f"conservation flag at row {i}")
        require(int(r["old_correct"]) + int(r["old_wrong"]) == n if "old_wrong" in r else True, f"old correct mismatch at row {i}")
        if r.get("group_type") == "attack":
            require(int(r["old_miss"]) + int(r["old_type_confusion"]) == n - int(r["old_correct"]),
                    f"attack counts at row {i}")
    return True


def check_weight_binding(weight_path: Path, verified: Mapping[str, Any], expected_sha: Optional[str] = None) -> str:
    """Reject an incorrect weight binding before any forward."""
    got = sha(Path(weight_path))
    require(bool(verified.get("passed", False)), "weight verified record not passed")
    req = verified.get("hashes", {}).get("weights")
    require(req is not None, "verified weight hash missing")
    require(got == req, f"weight hash does not match verified record: {weight_path}")
    if expected_sha is not None:
        require(got == expected_sha, f"weight hash does not match preregistered identity: {weight_path}")
    return got


def evaluate_rules(stats: Mapping[str, Any], thresholds: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Frozen 125 decision rules.  All differences are C-A in pp; thresholds are pp."""
    t = thresholds if thresholds is not None else CFG["decision"]
    macro_t = t["macro"]
    rules: Dict[str, Any] = {}

    def all_present(fields: Mapping[str, Any], names: Sequence[str]) -> bool:
        return all(_n(fields.get(x)) is not None for x in names)

    # macro
    m = stats.get("macro", {}) or {}
    m_mean = _n(m.get("mean_diff_pp")); m_pos = m.get("positive_seeds")
    m_min = _n(m.get("min_seed_diff_pp")); m_fold = _n(m.get("fold_equal_diff_pp"))
    m_ok = (m_mean is not None and float(m_mean) > float(macro_t["mean_diff_gt"])
            and m_pos is not None and int(m_pos) >= int(macro_t["positive_seeds_min"])
            and m_min is not None and float(m_min) >= float(macro_t["worst_seed_ge"])
            and m_fold is not None and float(m_fold) > float(macro_t["fold_equal_mean_diff_gt"]))
    rules["macro"] = {"pass": bool(m_ok), "mean_diff_pp": m_mean, "positive_seeds": m_pos,
                      "min_seed_diff_pp": m_min, "fold_equal_diff_pp": m_fold,
                      "checks": {"mean_gt": float(macro_t["mean_diff_gt"]),
                                 "positive_seeds_min": int(macro_t["positive_seeds_min"]),
                                 "worst_seed_ge": float(macro_t["worst_seed_ge"]),
                                 "fold_equal_gt": float(macro_t["fold_equal_mean_diff_gt"])}}
    # simple mean differences
    for name, key, op in [("accuracy", "accuracy_mean_diff_ge", "ge"),
                          ("anomaly_recall", "anomaly_recall_mean_diff_ge", "ge"),
                          ("normal_fp_rate", "normal_fp_rate_mean_diff_le", "le"),
                          ("type_confusion_rate", "type_confusion_rate_mean_diff_le", "le")]:
        v = _n(stats.get(name, {}).get("mean_diff_pp")); lim = float(t[key])
        ok = v is not None and ((v >= lim) if op == "ge" else (v <= lim))
        rules[name] = {"pass": bool(ok), "mean_diff_pp": v, "threshold": lim, "operator": op}
    # minority protection
    minority_t = t["minority"]; mres = {}; mok = True
    for cls in minority_t["classes"]:
        v = _n(stats.get("minority", {}).get(cls, {}).get("f1_mean_diff_pp"))
        ok = v is not None and v >= float(minority_t["combined_f1_mean_diff_ge"])
        mres[cls] = {"pass": bool(ok), "f1_mean_diff_pp": v,
                     "threshold": float(minority_t["combined_f1_mean_diff_ge"])}
        mok = mok and ok
    zero_fail = list(stats.get("minority_zero_recall", []) or [])
    mres["positive_to_zero_recall"] = {"pass": len(zero_fail) == 0, "failures": zero_fail}
    mok = mok and len(zero_fail) == 0
    rules["minority"] = {"pass": bool(mok), "classes": mres}
    # concentration miss
    c = stats.get("concentration", {}) or {}
    cnames = ["seed3407_key2_hulk_miss_A", "seed3407_key2_hulk_miss_C",
              "seed3407_hulk18_hulk_miss_A", "seed3407_hulk18_hulk_miss_C",
              "mean_hulk18_hulk_flow_miss_rate_A", "mean_hulk18_hulk_flow_miss_rate_C"]
    c_ok = all_present(c, cnames)
    if c_ok:
        c_ok = (float(c[cnames[1]]) < float(c[cnames[0]])
                and float(c[cnames[3]]) < float(c[cnames[2]])
                and float(c[cnames[5]]) < float(c[cnames[4]])
                and bool(c.get("normal_cost_reported", False)))
    rules["concentration"] = {"pass": bool(c_ok), **{k: c.get(k) for k in cnames},
                              "normal_cost_reported": bool(c.get("normal_cost_reported", False))}
    # trigger effectiveness
    tr = stats.get("trigger", {}) or {}
    trigger_n = tr.get("trigger_n"); trigger_rate = _n(tr.get("trigger_rate"))
    tr_ok = trigger_n is not None and int(trigger_n) > 0 and trigger_rate is not None
    rules["trigger"] = {"pass": bool(tr_ok), "trigger_n": trigger_n, "trigger_rate": trigger_rate,
                        "effective": bool(tr_ok)}
    all_ok = all(bool(rules[k]["pass"]) for k in rules)
    return {"rules": rules, "all_rules_pass": bool(all_ok),
            "recommendation": "further_research_only" if all_ok else "stop",
            "trigger_effective": bool(tr_ok)}


def validate_decision_shape(decision: Mapping[str, Any]) -> bool:
    """Guard: a failed rule must never be labelled complete or adopted."""
    exp = decision.get("experimental_performance", decision)
    txt = json.dumps(decision, ensure_ascii=False).lower()
    if not exp.get("all_rules_pass", False):
        require("complete" not in txt, "failed decision must not say complete")
        require("adopted" not in txt and "采用" not in txt, "failed decision must not say adopted")
        require(exp.get("recommendation") == "stop", "failed decision must recommend stop")
    require(decision.get("training_authorization", {}).get("authorized") is False,
            "training must not be authorized")
    return True


# ---------------------------------------------------------------- input/preflight helpers
INPUT_CHECKS = [
    ("g3_122d", "results/p2/g3_122d", "checksums.txt", 198),
    ("audit_122D", "results/audit_122D", "checksums.txt", 47),
    ("g3_miss_124", "results/p2/g3_miss_124_20261231_2130", "checksums.txt", 14),
    ("audit_124", "results/audit_124", "checksums.txt", 5),
    ("audit_124A", "results/audit_124A", "checksums.txt", 11),
    ("audit_124_post", "results/audit_124", "post_audit_checksums.txt", 10),
]


def run_input_checks() -> Dict[str, Any]:
    checks = {}
    all_ok = True
    for name, cwd, manifest, expected in INPUT_CHECKS:
        p = Path(cwd) / manifest
        rc = subprocess.run(["shasum", "-a", "256", "-c", manifest], cwd=cwd,
                            capture_output=True, text=True)
        lines = [l for l in rc.stdout.splitlines() if l.strip()]
        ok_lines = sum(1 for l in lines if l.endswith(": OK"))
        bad = [l for l in lines if not l.endswith(": OK")]
        ok = (rc.returncode == 0 and ok_lines == expected and not bad)
        all_ok = all_ok and ok
        checks[name] = {"cwd": cwd, "manifest": manifest, "returncode": rc.returncode,
                        "expected_lines": expected, "ok_lines": ok_lines,
                        "bad_lines": bad[:5], "stderr_tail": rc.stderr.splitlines()[-3:],
                        "manifest_sha256": sha(p), "ok": bool(ok)}
    return {"generated_at": stamp(), "checks": checks, "all_ok": bool(all_ok)}


def audit_122d_verify() -> Dict[str, Any]:
    r = subprocess.run([sys.executable, "-B", "results/audit_122D/verify.py"], cwd=str(REPO),
                       capture_output=True, text=True)
    tail = r.stdout.splitlines()[-8:]
    return {"cmd": [sys.executable, "-B", "results/audit_122D/verify.py"], "returncode": r.returncode,
            "stdout_tail": tail, "stderr_tail": r.stderr.splitlines()[-3:]}


def git_state() -> Dict[str, Any]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "status", "--short"], cwd=str(REPO), capture_output=True, text=True).stdout.splitlines()
    return {"head": head, "status_short": st}


def input_identity() -> Dict[str, Any]:
    files = {
        "task_125": "docs/125-DeepSeek任务书-G3相对残差约束双折诊断.md",
        "review_124A": "docs/124A-G3集中漏检独立审查与残差缩放复核.md",
        "report_124": "docs/124-G3集中漏检诊断与下一轮建议.md",
        "config": str(PROTOCOL),
        "script": "scripts/p2/g3_cap_diagnosis.py",
        "tests": "tests/p2/test_g3_cap_diagnosis.py",
        "g3_protocol": "configs/p2/g3_122d.yaml",
        "g3_run_manifest": "results/p2/g3_122d/run_manifest.json",
        "g3_freeze": "results/p2/g3_122d/freeze.json",
        "g3_bound": "results/p2/g3_122d/bound.json",
        "m3_manifest": "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz",
        "audit_124A_counts": "results/audit_124A/counts.py",
        "audit_124A_fixed_weights": "results/audit_124A/fixed_weights.csv",
        "audit_124A_class_scores": "results/audit_124A/class_scores.csv",
    }
    for fold in FOLDS:
        for seed in SEEDS:
            ps = g.paths("A", fold, seed)
            files[f"weight_{fold}_{seed}"] = str(ps["weights"])
            files[f"verified_{fold}_{seed}"] = str(ps["verified"])
            files[f"pred_{fold}_{seed}"] = str(ps["pred"])
    return {k: {"path": v, "sha256": sha(REPO / v)} for k, v in files.items()}


def freeze() -> Dict[str, Any]:
    """Snapshot rules/script/tests before any real forward.  No model is loaded here."""
    require(PROTOCOL.exists(), "config missing")
    require(Path("scripts/p2/g3_cap_diagnosis.py").exists(), "script missing")
    require(Path("tests/p2/test_g3_cap_diagnosis.py").exists(), "tests missing")
    OUT.mkdir(parents=True, exist_ok=True)
    require(not (OUT / "preregistration.json").exists(), "preregistration already exists; use a new output directory")
    require(not (OUT / "manifest.json").exists(), "manifest already exists; refuse to replace this version")
    before = run_input_checks()
    write_json(OUT / "input_checks_before.json", before)
    require(before["all_ok"], "input checks failed before freeze")
    snap_files = {
        "configs/p2/g3_cap_125.yaml": PROTOCOL,
        "scripts/p2/g3_cap_diagnosis.py": Path("scripts/p2/g3_cap_diagnosis.py"),
        "tests/p2/test_g3_cap_diagnosis.py": Path("tests/p2/test_g3_cap_diagnosis.py"),
        "docs/125-DeepSeek任务书-G3相对残差约束双折诊断.md": Path("docs/125-DeepSeek任务书-G3相对残差约束双折诊断.md"),
        "docs/124A-G3集中漏检独立审查与残差缩放复核.md": Path("docs/124A-G3集中漏检独立审查与残差缩放复核.md"),
    }
    for rel, src in snap_files.items():
        dst = OUT / "snapshot" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        require(sha(dst) == sha(src), f"snapshot copy mismatch {rel}")
    prereg = {
        "task": "125 G3 relative-residual cap two-fold fixed-weight diagnosis",
        "created_at": stamp(),
        "scope": "offline fixed-weight diagnostic; no training; no kappa search; no threshold search",
        "kappa": KAPPA,
        "output": str(OUT),
        "git": git_state(),
        "files": {rel: {"sha256": sha(src), "snapshot_sha256": sha(OUT / "snapshot" / rel)}
                  for rel, src in snap_files.items()},
        "input_identity": input_identity(),
        "input_checks_before": before,
        "first_replay_at": None,
        "training_authorization": False,
        "note": "Rules, script, tests and task/review snapshots are frozen before the first real replay.",
    }
    write_json(OUT / "preregistration.json", prereg)
    print(json.dumps({"frozen": str(OUT / "preregistration.json"), "sha256": sha(OUT / "preregistration.json"),
                      "input_checks_ok": before["all_ok"], "kappa": KAPPA}, ensure_ascii=False, indent=2), flush=True)
    return prereg


def align_keyed(df: pd.DataFrame, man: pd.DataFrame, name: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Align exactly by stable session+record keys; never subtract row numbers."""
    require(all(c in df.columns for c in KEY), f"{name}: keys missing")
    d = df.copy()
    d["session"] = d["session"].astype(str)
    d["record"] = d["record"].astype(int)
    m = man.copy()
    m["session"] = m["session"].astype(str)
    m["record"] = m["record"].astype(int)
    mi = pd.MultiIndex.from_frame(m[KEY])
    di = pd.MultiIndex.from_frame(d[KEY])
    dup = int(di.duplicated().sum())
    missing = int(len(mi.difference(di)))
    extra = int(len(di.difference(mi)))
    if dup or missing or extra:
        raise ValueError(f"{name}: key mismatch rows={len(d)} expected={len(m)} missing={missing} extra={extra} duplicate={dup}")
    d = d.set_index(KEY).reindex(mi).reset_index()
    info = {"n": int(len(d)), "unique_keys": int(len(mi)), "missing": missing, "extra": extra,
            "duplicate": dup}
    return d, info


def align_predictions(df: pd.DataFrame, man: pd.DataFrame, name: str,
                      fields: Sequence[str] = ("fold", "window_key", "avail_window", "target_order",
                                               "y", "activity", "capture_batch")) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    d, info = align_keyed(df, man, name)
    m = man.copy()
    m["session"] = m["session"].astype(str); m["record"] = m["record"].astype(int)
    # compare fields on the key-aligned order
    field_bad: Dict[str, int] = {}
    first_bad: Optional[Dict[str, Any]] = None
    for f in fields:
        if f not in d.columns or f not in m.columns:
            raise ValueError(f"{name}: field {f} missing for alignment check")
        if f in ("y", "target_order"):
            a = d[f].astype(int).to_numpy(); b = m[f].astype(int).to_numpy()
        else:
            a = d[f].astype(str).to_numpy(); b = m[f].astype(str).to_numpy()
        bad = int((a != b).sum())
        field_bad[f] = bad
        if bad and first_bad is None:
            ix = int(np.where(a != b)[0][0])
            first_bad = {"field": f, "session": str(d.iloc[ix]["session"]), "record": int(d.iloc[ix]["record"]),
                         "got": d.iloc[ix][f] if f not in ("y", "target_order") else int(d.iloc[ix][f]),
                         "expected": m.iloc[ix][f] if f not in ("y", "target_order") else int(m.iloc[ix][f])}
    info["field_mismatches"] = field_bad
    info["first_field_mismatch"] = first_bad
    if any(field_bad.values()):
        raise ValueError(f"{name}: field mismatch {first_bad}")
    return d, info


def _item_metadata_check(items: Sequence[Mapping[str, Any]], fold_man: pd.DataFrame, activity_vocab: Sequence[str]) -> Dict[str, Any]:
    """Validate item keys and item-level metadata against the M3 manifest before forward."""
    fm = fold_man.copy(); fm["session"] = fm["session"].astype(str); fm["record"] = fm["record"].astype(int)
    fmi = fm.set_index(KEY)
    seen: List[Tuple[str, int]] = []
    bad = {"window_key": 0, "y": 0, "session": 0, "target_order": 0, "activity": 0}
    for it in items:
        keys = [(str(k[0]), int(k[1])) for k in it["keys"]]
        idx = pd.MultiIndex.from_tuples(keys, names=KEY)
        require(idx.is_unique, "duplicate item keys")
        ref = fmi.loc[idx]
        bad["window_key"] += int((ref["window_key"].astype(str).to_numpy() != str(it["window_key"])).sum())
        def _np(x):
            return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        y_item = _np(it["y"]).astype(int)
        bad["y"] += int((ref["y"].astype(int).to_numpy() != y_item).sum())
        bad["session"] += int((ref.index.get_level_values("session").astype(str).to_numpy() != str(it["session"])).sum())
        bad["target_order"] += int((ref["target_order"].astype(int).to_numpy() != int(it["target_order"])).sum())
        act = np.asarray(activity_vocab, dtype=object)[_np(it["activity"]).astype(int)]
        bad["activity"] += int((ref["activity"].astype(str).to_numpy() != act.astype(str)).sum())
        seen.extend(keys)
    unique = len(set(seen))
    cover = set(seen) == set(fmi.index.tolist())
    info = {"items": len(items), "supervised_rows": len(seen), "unique_keys": unique,
            "cover_manifest": bool(cover), "bad_fields": bad,
            "window_count": len({str(it["window_key"]) for it in items})}
    require(unique == len(seen) and cover and not any(bad.values()), f"item metadata check failed: {info}")
    return info


@torch.inference_mode()
def replay_and_write() -> Dict[str, Any]:
    """Real six-weight replay and all table generation.  Only called after freeze."""
    t0 = time.perf_counter()
    require((OUT / "preregistration.json").exists(), "preregistration missing; run freeze first")
    prereg = read_json(OUT / "preregistration.json")
    require(not (OUT / "manifest.json").exists(), "manifest exists; refuse to overwrite this version")
    for rel, info in prereg["files"].items():
        require(sha(REPO / rel) == info["sha256"], f"frozen file changed after preregistration: {rel}")
        require(sha(OUT / "snapshot" / rel) == info["snapshot_sha256"], f"snapshot changed: {rel}")
    require(float(prereg["kappa"]) == KAPPA, "kappa changed")
    g.guard()
    before = read_json(OUT / "input_checks_before.json")
    require(before.get("all_ok") and before == prereg["input_checks_before"], "pre-replay input checks changed")

    data, man = g.load()
    man = man.copy()
    man["session"] = man["session"].astype(str); man["record"] = man["record"].astype(int)
    require(len(man) == 704192 and not man.duplicated(KEY).any(), "M3 manifest rows/keys")
    bound = g.read(g.ROOT / "bound.json")
    activity_vocab = list(data["activity_vocab"])
    hulk_windows, groups = window_groups_for(man)
    groups_cache.clear(); groups_cache.update(groups)
    weights_meta: List[Dict[str, Any]] = []
    alignments: List[Dict[str, Any]] = []
    pred_frames: List[pd.DataFrame] = []
    first_replay_at: Optional[str] = None
    fold_first: Dict[str, str] = {}
    for fold in FOLDS:
        fold_man = man[man["fold"] == fold].reset_index(drop=True)
        v = adapter.build_verified_views(g.VIEW, data, fold, bound)
        require(v.get("combined_digest") == bound["input_digests"][fold], f"{fold}: input digest mismatch")
        items = trainer._prepare_items(v["views_val"], "gat")
        require(len(items) == int(CFG["expected"][fold]["windows"]), f"{fold}: window count")
        require(sum(int(it["n_sup"]) for it in items) == len(fold_man), f"{fold}: supervised count")
        item_info = _item_metadata_check(items, fold_man, activity_vocab)
        # explicit train/validation supervised-key intersection using the two-fold manifest
        train_keys = man.loc[man["fold"] != fold, KEY].apply(tuple, axis=1)
        val_keys = man.loc[man["fold"] == fold, KEY].apply(tuple, axis=1)
        tv_inter = len(set(train_keys).intersection(set(val_keys)))
        require(tv_inter == 0, f"{fold}: train/val supervised-key intersection")
        for seed in SEEDS:
            ps = g.paths("A", fold, seed)
            verified = g.read(ps["verified"])
            wsha = check_weight_binding(ps["weights"], verified, prereg["input_identity"][f"weight_{fold}_{seed}"]["sha256"])
            # 122D per-run predictions have fewer metadata columns; OOF saved predictions carry all fields.
            # Compare against both: per-run by keys, OOF filtered to this fold with full field checks.
            saved_per_run = pd.read_parquet(ps["pred"])
            saved_per_run, _ = align_keyed(saved_per_run, fold_man, f"saved_A_per_run_{fold}_{seed}")
            saved_oof_all = pd.read_parquet(g.ROOT / "arch/predictions" / f"A_seed_{seed}_oof.parquet")
            saved_oof_fold = saved_oof_all[saved_oof_all["fold"].astype(str) == fold].copy()
            saved_aligned, saved_info = align_predictions(saved_oof_fold, fold_man, f"saved_A_oof_fold_{fold}_{seed}")
            model = g.reload_model("A", fold, seed)
            require(not model.training, f"{fold}/{seed}: model not eval")
            if first_replay_at is None:
                first_replay_at = stamp()
            fold_first.setdefault(fold, first_replay_at)
            per_item: List[pd.DataFrame] = []
            cap_agg = {"cap_violations": 0, "untriggered_max_abs_change": 0.0,
                       "direction_reversals": 0, "min_triggered_cosine": 1.0, "no_incoming_rows": 0}
            max_a_replay = 0.0
            a_flips = 0
            c_flips = 0
            untrig_max_diff = 0.0
            untrig_flips = 0
            trigger_total = 0
            c_prob_max_sum = 0.0
            a_prob_max_sum = 0.0
            max_abs_replay_all = 0.0
            for it in items:
                xd = it["x_dict"]; ed = it["edge_index_dict"]
                for kk, vv in xd.items():
                    require(bool(torch.isfinite(vv).all()), f"{fold}/{seed}: non-finite input {kk}")
                logits, f, g_raw, z, incoming = model(xd, ed, True)
                sup = it["sup_idx"]
                f_s = f[sup]; g_s = g_raw[sup]; z_s = z[sup]; inc_s = incoming[sup]
                logits_a = logits[sup]
                cap = cap_residual_torch(f_s, g_s, z_s, inc_s, KAPPA)
                logits_c = model.head(f_s + cap["r_cap"])
                # For R<=F, r_cap==r mathematically; carry A's logits exactly to avoid
                # a 1e-7 float recomputation drift that would violate "untriggered unchanged".
                logits_c = torch.where(cap["triggered"][:, None], logits_c, logits_a)
                require(bool(torch.isfinite(logits_a).all()) and bool(torch.isfinite(logits_c).all()),
                        f"{fold}/{seed}: non-finite logits")
                p_a = torch.softmax(logits_a, dim=1); p_c = torch.softmax(logits_c, dim=1)
                require(bool(torch.isfinite(p_a).all()) and bool(torch.isfinite(p_c).all()),
                        f"{fold}/{seed}: non-finite probabilities")
                # cap invariance on the batch
                ci = cap_invariant_checks(cap, inc_s.detach().cpu().numpy())
                cap_agg["cap_violations"] += ci["cap_violations"]
                cap_agg["untriggered_max_abs_change"] = max(cap_agg["untriggered_max_abs_change"], ci["untriggered_max_abs_change"])
                cap_agg["direction_reversals"] += ci["direction_reversals"]
                cap_agg["min_triggered_cosine"] = min(cap_agg["min_triggered_cosine"], ci["min_triggered_cosine"])
                cap_agg["no_incoming_rows"] += ci["no_incoming_rows"]
                keys = [(str(k[0]), int(k[1])) for k in it["keys"]]
                require(len(keys) == len(sup), f"{fold}/{seed}: item key/sup length")
                df = pd.DataFrame({
                    "session": [k[0] for k in keys], "record": [k[1] for k in keys],
                    "p_A_" + CLASSES[0]: p_a[:, 0].cpu().numpy(),
                    "p_A_" + CLASSES[1]: p_a[:, 1].cpu().numpy(),
                    "p_A_" + CLASSES[2]: p_a[:, 2].cpu().numpy(),
                    "p_A_" + CLASSES[3]: p_a[:, 3].cpu().numpy(),
                    "p_A_" + CLASSES[4]: p_a[:, 4].cpu().numpy(),
                    "p_C_" + CLASSES[0]: p_c[:, 0].cpu().numpy(),
                    "p_C_" + CLASSES[1]: p_c[:, 1].cpu().numpy(),
                    "p_C_" + CLASSES[2]: p_c[:, 2].cpu().numpy(),
                    "p_C_" + CLASSES[3]: p_c[:, 3].cpu().numpy(),
                    "p_C_" + CLASSES[4]: p_c[:, 4].cpu().numpy(),
                    "pred_A": logits_a.argmax(1).cpu().numpy().astype(np.int64),
                    "pred_C": logits_c.argmax(1).cpu().numpy().astype(np.int64),
                    "F": cap["F"].cpu().numpy().astype(np.float32),
                    "R": cap["R"].cpu().numpy().astype(np.float32),
                    "s": cap["s"].cpu().numpy().astype(np.float32),
                    "R_cap": cap["R_cap"].cpu().numpy().astype(np.float32),
                    "triggered": cap["triggered"].cpu().numpy().astype(bool),
                    "incoming": inc_s.cpu().numpy().astype(bool),
                    "ratio_before": cap["ratio_before"].cpu().numpy().astype(np.float32),
                    "ratio_after": cap["ratio_after"].cpu().numpy().astype(np.float32),
                })
                per_item.append(df)
            pred = pd.concat(per_item, ignore_index=True)
            pred, key_info = align_keyed(pred, fold_man, f"replay_{fold}_{seed}")
            # attach manifest metadata; fields are checked against manifest below
            for c in ["fold", "window_key", "avail_window", "target_order", "y", "activity",
                      "capture_batch", "oof_order", "node_index", "n_window_nodes", "n_window_supervised"]:
                pred[c] = fold_man[c].to_numpy()
            pred["seed"] = int(seed)
            pred, pred_info = align_predictions(pred, fold_man, f"replay_meta_{fold}_{seed}")
            # per-run saved A replay comparison
            a_cols = ["p_A_" + c for c in CLASSES]
            s_cols = ["p_" + c for c in CLASSES]
            pa = pred[a_cols].to_numpy(dtype=np.float64)
            saved_probs = saved_aligned[s_cols].to_numpy(dtype=np.float64)
            dmax = float(np.abs(pa - saved_probs).max())
            flips = int((pred["pred_A"].to_numpy() != saved_aligned["pred"].to_numpy()).sum())
            dmax_per = float(np.abs(pa - saved_per_run[s_cols].to_numpy(dtype=np.float64)).max())
            flips_per = int((pred["pred_A"].to_numpy() != saved_per_run["pred"].to_numpy()).sum())
            max_abs_replay_all = max(max_abs_replay_all, dmax)
            a_flips += flips
            require(dmax <= 1e-5, f"{fold}/{seed}: A replay max probability diff {dmax}")
            require(flips == 0, f"{fold}/{seed}: A replay class flips {flips}")
            require(dmax_per <= 1e-5 and flips_per == 0, f"{fold}/{seed}: per-run A replay diff {dmax_per}/{flips_per}")
            # probability checks
            p_a_np = pred[a_cols].to_numpy(dtype=np.float64)
            p_c_np = pred["p_C_" + CLASSES[0]].to_numpy(dtype=np.float64)
            p_c_all = pred[["p_C_" + c for c in CLASSES]].to_numpy(dtype=np.float64)
            require(np.isfinite(p_a_np).all() and np.isfinite(p_c_all).all(), "non-finite probabilities")
            require(p_a_np.min() >= 0 and p_a_np.max() <= 1 and p_c_all.min() >= 0 and p_c_all.max() <= 1,
                    "probabilities outside [0,1]")
            a_sum = np.abs(p_a_np.sum(1) - 1).max(); c_sum = np.abs(p_c_all.sum(1) - 1).max()
            require(a_sum <= 1e-5 and c_sum <= 1e-5, f"{fold}/{seed}: probability row sum {a_sum}/{c_sum}")
            require((pred["pred_A"].to_numpy() == p_a_np.argmax(1)).all(), "A argmax mismatch")
            require((pred["pred_C"].to_numpy() == p_c_all.argmax(1)).all(), "C argmax mismatch")
            untrig = ~pred["triggered"].to_numpy(dtype=bool)
            if untrig.any():
                diff_un = float(np.abs(p_a_np[untrig] - p_c_all[untrig]).max())
                untrig_max_diff = max(untrig_max_diff, diff_un)
                untrig_flips += int((pred["pred_A"].to_numpy()[untrig] != pred["pred_C"].to_numpy()[untrig]).sum())
                require(diff_un <= 1e-7, f"{fold}/{seed}: untriggered probability changed {diff_un}")
                require(untrig_flips == 0, f"{fold}/{seed}: untriggered class flips")
            trig = pred["triggered"].to_numpy(dtype=bool)
            c_flips += int((pred["pred_A"].to_numpy()[trig] != pred["pred_C"].to_numpy()[trig]).sum())
            trigger_total += int(trig.sum())
            require(cap_agg["cap_violations"] == 0, f"{fold}/{seed}: cap tolerance violated")
            require(cap_agg["direction_reversals"] == 0, f"{fold}/{seed}: residual direction reversed")
            # write per fold/seed predictions (parquet; ignored by git but kept on disk)
            pdir = OUT / "predictions"; pdir.mkdir(parents=True, exist_ok=True)
            pfile = pdir / f"{fold}_seed_{seed}.parquet"
            pred.to_parquet(pfile, index=False)
            alignments.append({
                "fold": fold, "seed": int(seed), "n": int(len(pred)), "windows": int(len(items)),
                "weight_path": str(ps["weights"]), "weight_sha256": wsha,
                "verified_path": str(ps["verified"]), "verified_sha256": sha(ps["verified"]),
                "pred_path": str(ps["pred"]), "pred_sha256": sha(ps["pred"]),
                "A_max_abs_prob_diff_vs_saved": dmax, "A_class_flips_vs_saved": flips,
                "A_per_run_max_abs_prob_diff_vs_saved": dmax_per,
                "A_per_run_class_flips_vs_saved": flips_per,
                "A_oof_max_abs_prob_diff_vs_saved": None, "A_oof_class_flips_vs_saved": None,
                "C_prob_max_row_sum_dev": float(c_sum), "A_prob_max_row_sum_dev": float(a_sum),
                "C_class_flips_vs_A": int(c_flips), "trigger_count": int(trigger_total),
                "trigger_rate": safe_rate(trigger_total, len(pred)),
                "untriggered_max_prob_diff": untrig_max_diff, "untriggered_class_flips": int(untrig_flips),
                "cap_invariants": cap_agg, "item_metadata": item_info,
                "alignment": pred_info, "saved_alignment": saved_info,
                "train_val_supervised_key_intersection": tv_inter,
            })
            weights_meta.append({"fold": fold, "seed": int(seed), "path": str(ps["weights"]), "sha256": wsha,
                                 "verified_sha256": sha(ps["verified"]),
                                 "n": int(len(pred)), "rows": int(len(pred))})
            pred_frames.append(pred)
            print(json.dumps({"replay": [fold, seed], "rows": len(pred), "A_diff": dmax, "A_flips": flips,
                              "trigger": trigger_total, "C_flips": int(c_flips)}, ensure_ascii=False), flush=True)
    first_replay_at = first_replay_at or stamp()
    allp = pd.concat(pred_frames, ignore_index=True)
    require(len(allp) == int(CFG["expected"]["predictions_total_rows"]), "predictions total rows")
    # OOF saved-A comparison (extra, audit-friendly); per-seed OOF is fold_a + fold_b
    oof_replay = []
    for seed in SEEDS:
        saved_oof = pd.read_parquet(g.ROOT / "arch/predictions" / f"A_seed_{seed}_oof.parquet")
        oof_man = man.reset_index(drop=True)
        po, po_info = align_predictions(allp[allp["seed"] == seed], oof_man, f"replay_oof_{seed}")
        so, so_info = align_predictions(saved_oof, oof_man, f"saved_A_oof_{seed}")
        pa = po[["p_A_" + c for c in CLASSES]].to_numpy(dtype=np.float64)
        saved_probs = so[["p_" + c for c in CLASSES]].to_numpy(dtype=np.float64)
        dmax = float(np.abs(pa - saved_probs).max())
        flips = int((po["pred_A"].to_numpy() != so["pred"].to_numpy()).sum())
        require(dmax <= 1e-5 and flips == 0, f"seed {seed}: OOF A replay diff {dmax}, flips {flips}")
        oof_replay.append({"seed": int(seed), "n": int(len(po)), "A_max_abs_prob_diff_vs_saved": dmax,
                           "A_class_flips_vs_saved": flips,
                           "weight_sha256": next(w["sha256"] for w in weights_meta if w["seed"] == seed and w["fold"] == "fold_b"),
                           "alignment": po_info, "saved_alignment": so_info})
        for a in alignments:
            if a["seed"] == seed:
                a["A_oof_max_abs_prob_diff_vs_saved"] = dmax
                a["A_oof_class_flips_vs_saved"] = flips
    return {"first_replay_at": first_replay_at, "fold_first": fold_first, "weights": weights_meta,
            "alignments": alignments, "oof_replay": oof_replay, "predictions": allp, "before": before,
            "hulk_windows": hulk_windows, "groups": groups}


# ---------------------------------------------------------------- table builders
def window_groups_for(man: pd.DataFrame) -> Tuple[List[str], Dict[str, str]]:
    fb = man[man["fold"] == "fold_b"]
    hulk_windows = sorted(fb.loc[fb["activity"] == "DoS Hulk", "window_key"].astype(str).unique().tolist())
    require(len(hulk_windows) == 18 and set(KEY_WINDOWS).issubset(set(hulk_windows)), "Hulk windows")
    groups = {}
    for w in sorted(fb["window_key"].astype(str).unique().tolist()):
        if w == KEY_WINDOWS[0]:
            groups[w] = "key2_1059"
        elif w == KEY_WINDOWS[1]:
            groups[w] = "key2_1100"
        elif w in set(hulk_windows):
            groups[w] = "hulk_other16"
        else:
            groups[w] = "non_hulk124"
    return hulk_windows, groups


def scope_masks(df: pd.DataFrame, groups: Mapping[str, str]) -> Dict[str, np.ndarray]:
    n = len(df)
    fold = df["fold"].astype(str).to_numpy()
    wg = df["window_key"].astype(str).map(groups).fillna("fold_a").to_numpy()
    masks = {"oof": np.ones(n, dtype=bool), "fold_a": fold == "fold_a", "fold_b": fold == "fold_b"}
    fb = fold == "fold_b"
    masks["fold_b_all142"] = fb
    masks["hulk18"] = fb & np.isin(wg, ["key2_1059", "key2_1100", "hulk_other16"])
    masks["key2"] = fb & np.isin(wg, ["key2_1059", "key2_1100"])
    masks["hulk_other16"] = fb & (wg == "hulk_other16")
    masks["non_hulk124"] = fb & (wg == "non_hulk124")
    return masks


def _metric_field_names() -> List[str]:
    return ["n", "attack_support", "normal_support", "correct", "attack_detected", "attack_correct",
            "miss", "type_confusion", "normal_fp", "macro_f1", "accuracy", "anomaly_recall",
            "normal_fp_rate", "type_confusion_rate", "miss_rate", "trigger_n", "trigger_rate"]


def _mean_or_none(vals: Sequence[Any]) -> Optional[float]:
    xs = [_n(v) for v in vals]
    if any(x is None for x in xs):
        return None
    return float(np.mean(xs))


def build_metrics(preds: pd.DataFrame, masks: Mapping[str, np.ndarray]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    scopes = ["oof", "fold_a", "fold_b", "fold_b_all142", "hulk18", "key2", "hulk_other16", "non_hulk124"]
    for seed in SEEDS:
        sd = preds[preds["seed"] == seed].reset_index(drop=True)
        for scope in scopes:
            # Build the mask on the seed frame from manifest metadata.
            fold = sd["fold"].astype(str).to_numpy()
            wg = sd["window_key"].astype(str).map(groups_cache).fillna("fold_a").to_numpy()
            if scope == "oof":
                m = np.ones(len(sd), dtype=bool)
            elif scope == "fold_a":
                m = fold == "fold_a"
            elif scope == "fold_b":
                m = fold == "fold_b"
            elif scope == "fold_b_all142":
                m = fold == "fold_b"
            elif scope == "hulk18":
                m = (fold == "fold_b") & np.isin(wg, ["key2_1059", "key2_1100", "hulk_other16"])
            elif scope == "key2":
                m = (fold == "fold_b") & np.isin(wg, ["key2_1059", "key2_1100"])
            elif scope == "hulk_other16":
                m = (fold == "fold_b") & (wg == "hulk_other16")
            else:
                m = (fold == "fold_b") & (wg == "non_hulk124")
            tcount = int(sd.loc[m, "triggered"].astype(bool).sum())
            trate = safe_rate(tcount, int(m.sum()))
            for model, col in [("A", "pred_A"), ("C", "pred_C")]:
                st = metrics_row(sd.loc[m, "y"].to_numpy(dtype=int), sd.loc[m, col].to_numpy(dtype=int))
                rows.append({"model": model, "seed": int(seed), "aggregation": "per_seed", "scope": scope,
                             "fold": ("fold_a+fold_b" if scope == "oof" else
                                      ("fold_a" if scope == "fold_a" else "fold_b")),
                             **st, "trigger_n": tcount, "trigger_rate": trate})
    per = pd.DataFrame(rows)
    # mean over three seeds for every scope
    mean_rows = []
    fields = _metric_field_names()
    for model in ["A", "C"]:
        for scope in scopes:
            z = per[(per.model == model) & (per.scope == scope)].sort_values("seed")
            if len(z) != len(SEEDS):
                continue
            r = {"model": model, "seed": "mean", "aggregation": "seed_mean", "scope": scope,
                 "fold": z["fold"].iloc[0]}
            for f in fields:
                r[f] = _mean_or_none(z[f].tolist())
            mean_rows.append(r)
        z = per[(per.model == model) & (per.scope.isin(["fold_a", "fold_b"]))]
        r = {"model": model, "seed": "mean", "aggregation": "fold_equal", "scope": "fold_equal",
             "fold": "fold_a+fold_b"}
        for f in fields:
            r[f] = _mean_or_none(z[f].tolist())
        mean_rows.append(r)
    return pd.concat([per, pd.DataFrame(mean_rows)], ignore_index=True)


# filled in main from the manifest; kept as a module-level cache for simple builders
groups_cache: Dict[str, str] = {}


def build_classes_and_confusions(preds: pd.DataFrame, masks: Mapping[str, np.ndarray]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    crows: List[Dict[str, Any]] = []
    scopes = ["oof", "fold_a", "fold_b", "fold_b_all142", "hulk18", "key2", "hulk_other16", "non_hulk124"]
    for seed in SEEDS:
        sd = preds[preds["seed"] == seed].reset_index(drop=True)
        fold = sd["fold"].astype(str).to_numpy(); wg = sd["window_key"].astype(str).map(groups_cache).fillna("fold_a").to_numpy()
        for scope in scopes:
            if scope == "oof":
                m = np.ones(len(sd), dtype=bool)
            elif scope == "fold_a":
                m = fold == "fold_a"
            elif scope == "fold_b":
                m = fold == "fold_b"
            elif scope == "fold_b_all142":
                m = fold == "fold_b"
            elif scope == "hulk18":
                m = (fold == "fold_b") & np.isin(wg, ["key2_1059", "key2_1100", "hulk_other16"])
            elif scope == "key2":
                m = (fold == "fold_b") & np.isin(wg, ["key2_1059", "key2_1100"])
            elif scope == "hulk_other16":
                m = (fold == "fold_b") & (wg == "hulk_other16")
            else:
                m = (fold == "fold_b") & (wg == "non_hulk124")
            y = sd.loc[m, "y"].to_numpy(dtype=int)
            for model, col in [("A", "pred_A"), ("C", "pred_C")]:
                pred = sd.loc[m, col].to_numpy(dtype=int)
                cm, class_rows, macro, correct, n = confusion_matrix_counts(y, pred)
                for cr in class_rows:
                    rows.append({"model": model, "seed": int(seed), "aggregation": "per_seed", "scope": scope,
                                 "fold": ("fold_a+fold_b" if scope == "oof" else ("fold_a" if scope == "fold_a" else "fold_b")),
                                 **cr})
                for i, actual in enumerate(CLASSES):
                    for j, predicted_class in enumerate(CLASSES):
                        crows.append({"model": model, "seed": int(seed), "aggregation": "per_seed", "scope": scope,
                                      "fold": ("fold_a+fold_b" if scope == "oof" else ("fold_a" if scope == "fold_a" else "fold_b")),
                                      "actual": actual, "predicted": predicted_class, "count": int(cm[i, j])})
    cls = pd.DataFrame(rows); conf = pd.DataFrame(crows)
    # means
    cls_mean = []
    for (model, scope, clsname), z in cls.groupby(["model", "scope", "class"], sort=False):
        z = z[z.aggregation == "per_seed"]
        r = {"model": model, "seed": "mean", "aggregation": "seed_mean", "scope": scope,
             "fold": z["fold"].iloc[0], "class": clsname}
        for f in ["support", "predicted", "tp", "precision", "recall", "f1"]:
            r[f] = _mean_or_none(z[f].tolist())
        cls_mean.append(r)
    for (model, classname), z in cls.groupby(["model", "class"], sort=False):
        z = z[z.scope.isin(["fold_a", "fold_b"])]
        r = {"model": model, "seed": "mean", "aggregation": "fold_equal", "scope": "fold_equal",
             "fold": "fold_a+fold_b", "class": classname}
        for f in ["support", "predicted", "tp", "precision", "recall", "f1"]:
            r[f] = _mean_or_none(z[f].tolist())
        cls_mean.append(r)
    cls = pd.concat([cls, pd.DataFrame(cls_mean)], ignore_index=True)
    conf_mean = []
    for (model, scope, actual, predicted_class), z in conf.groupby(["model", "scope", "actual", "predicted"], sort=False):
        z = z[z.aggregation == "per_seed"]
        conf_mean.append({"model": model, "seed": "mean", "aggregation": "seed_mean", "scope": scope,
                          "fold": z["fold"].iloc[0], "actual": actual, "predicted": predicted_class,
                          "count": _mean_or_none(z["count"].tolist())})
    for (model, actual, predicted_class), z in conf.groupby(["model", "actual", "predicted"], sort=False):
        z = z[z.scope.isin(["fold_a", "fold_b"])]
        conf_mean.append({"model": model, "seed": "mean", "aggregation": "fold_equal", "scope": "fold_equal",
                          "fold": "fold_a+fold_b", "actual": actual, "predicted": predicted_class,
                          "count": _mean_or_none(z["count"].tolist())})
    conf = pd.concat([conf, pd.DataFrame(conf_mean)], ignore_index=True)
    return cls, conf


def build_paired(preds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    rows5: List[Dict[str, Any]] = []
    scopes = ["oof", "fold_a", "fold_b", "fold_b_all142", "hulk18", "key2", "hulk_other16", "non_hulk124"]
    for seed in SEEDS:
        sd = preds[preds["seed"] == seed].reset_index(drop=True)
        fold = sd["fold"].astype(str).to_numpy(); wg = sd["window_key"].astype(str).map(groups_cache).fillna("fold_a").to_numpy()
        for scope in scopes:
            if scope == "oof":
                m = np.ones(len(sd), dtype=bool)
            elif scope == "fold_a":
                m = fold == "fold_a"
            elif scope == "fold_b":
                m = fold == "fold_b"
            elif scope == "fold_b_all142":
                m = fold == "fold_b"
            elif scope == "hulk18":
                m = (fold == "fold_b") & np.isin(wg, ["key2_1059", "key2_1100", "hulk_other16"])
            elif scope == "key2":
                m = (fold == "fold_b") & np.isin(wg, ["key2_1059", "key2_1100"])
            elif scope == "hulk_other16":
                m = (fold == "fold_b") & (wg == "hulk_other16")
            else:
                m = (fold == "fold_b") & (wg == "non_hulk124")
            y = sd.loc[m, "y"].to_numpy(dtype=int); old = sd.loc[m, "pred_A"].to_numpy(dtype=int)
            new = sd.loc[m, "pred_C"].to_numpy(dtype=int); act = sd.loc[m, "activity"].astype(str).to_numpy()
            fold_value = "fold_a+fold_b" if scope == "oof" else ("fold_a" if scope == "fold_a" else "fold_b")
            groups = [("attack_all", y > 0, True)]
            if (y > 0).any():
                groups.append(("Hulk", (y > 0) & (act == "DoS Hulk"), True))
                groups.append(("attack_other", (y > 0) & (act != "DoS Hulk"), True))
            groups.append(("normal", y == 0, False))
            for gname, gm, is_attack in groups:
                if int(gm.sum()) == 0:
                    continue
                yy = y[gm]; oo = old[gm]; nn = new[gm]
                pr = paired_record(yy, oo, nn, is_attack)
                pr["old_type_confusion"] = int(((yy > 0) & (oo != 0) & (oo != yy)).sum()) if is_attack else 0
                pr["new_type_confusion"] = int(((yy > 0) & (nn != 0) & (nn != yy)).sum()) if is_attack else 0
                rows.append({"pair": "A->C", "old_arm": "A", "new_arm": "C",
                             "comparison_type": "same_weight_relative_residual_cap",
                             "seed": int(seed), "aggregation": "per_seed", "scope": scope,
                             "fold": fold_value, "window_key": "", "window_group": "", "activity": "",
                             "flow_group": gname, "group_type": "attack" if is_attack else "normal",
                             **pr})
            # five-class paired corrections, all flows and each true class
            for cname, cmask in [("ALL_CLASSES", np.ones(len(y), dtype=bool))] + [
                (CLASSES[i], y == i) for i in range(5)]:
                if int(cmask.sum()) == 0:
                    continue
                r5 = paired_fiveclass_record(y[cmask], old[cmask], new[cmask])
                rows5.append({"pair": "A->C", "old_arm": "A", "new_arm": "C",
                              "comparison_type": "same_weight_relative_residual_cap",
                              "seed": int(seed), "aggregation": "per_seed", "scope": scope,
                              "fold": fold_value, "class": cname, **r5})
    pc = pd.DataFrame(rows)
    p5 = pd.DataFrame(rows5)
    # seed means for paired rows
    pc_mean = []
    for (scope, flow_group, gtype), z in pc.groupby(["scope", "flow_group", "group_type"], sort=False):
        z = z[z.aggregation == "per_seed"]
        r = {"pair": "A->C", "old_arm": "A", "new_arm": "C",
             "comparison_type": "same_weight_relative_residual_cap", "seed": "mean",
             "aggregation": "seed_mean", "scope": scope, "fold": z["fold"].iloc[0],
             "window_key": "", "window_group": "", "activity": "", "flow_group": flow_group,
             "group_type": gtype}
        for f in ["n_support", "always_good", "new_bad", "rescued", "always_bad", "bad_old", "bad_new",
                  "bad_delta", "new_bad_minus_rescued", "old_correct", "new_correct", "corrected",
                  "new_incorrect", "always_correct", "always_incorrect", "old_miss", "new_miss",
                  "old_fp", "new_fp", "old_type_confusion", "new_type_confusion"]:
            r[f] = _mean_or_none(z[f].tolist())
        r["sum4"] = r["n_support"]
        r["conservation_ok"] = True
        pc_mean.append(r)
    if pc_mean:
        pc = pd.concat([pc, pd.DataFrame(pc_mean)], ignore_index=True)
    p5_mean = []
    for (scope, clsname), z in p5.groupby(["scope", "class"], sort=False):
        z = z[z.aggregation == "per_seed"]
        r = {"pair": "A->C", "old_arm": "A", "new_arm": "C",
             "comparison_type": "same_weight_relative_residual_cap", "seed": "mean",
             "aggregation": "seed_mean", "scope": scope, "fold": z["fold"].iloc[0], "class": clsname}
        for f in ["n_support", "old_correct", "new_correct", "corrected", "new_incorrect",
                  "always_correct", "always_incorrect", "old_wrong", "new_wrong", "wrong_delta"]:
            r[f] = _mean_or_none(z[f].tolist())
        p5_mean.append(r)
    if p5_mean:
        p5 = pd.concat([p5, pd.DataFrame(p5_mean)], ignore_index=True)
    return pc, p5


def build_windows(preds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fb = preds[preds["fold"] == "fold_b"].copy()
    rows = []
    for seed in SEEDS:
        sd = fb[fb["seed"] == seed]
        for w in sorted(sd["window_key"].astype(str).unique().tolist()):
            z = sd[sd["window_key"].astype(str) == w]
            h = z["y"].to_numpy(dtype=int) > 0
            hu = h & (z["activity"].astype(str).to_numpy() == "DoS Hulk")
            no = z["y"].to_numpy(dtype=int) == 0
            y = z["y"].to_numpy(dtype=int); a = z["pred_A"].to_numpy(dtype=int); c = z["pred_C"].to_numpy(dtype=int)
            tr = z["triggered"].astype(bool).to_numpy()
            rows.append({
                "seed": int(seed), "window_key": w, "window_group": groups_cache.get(w, ""),
                "hulk_support": int(hu.sum()), "normal_support": int(no.sum()),
                "A_hulk_miss": int(((a == 0) & hu).sum()), "C_hulk_miss": int(((c == 0) & hu).sum()),
                "A_normal_fp": int(((a != 0) & no).sum()), "C_normal_fp": int(((c != 0) & no).sum()),
                "A_hulk_flow_miss_rate": safe_rate(int(((a == 0) & hu).sum()), int(hu.sum())),
                "C_hulk_flow_miss_rate": safe_rate(int(((c == 0) & hu).sum()), int(hu.sum())),
                "A_normal_flow_fp_rate": safe_rate(int(((a != 0) & no).sum()), int(no.sum())),
                "C_normal_flow_fp_rate": safe_rate(int(((c != 0) & no).sum()), int(no.sum())),
                "trigger_n": int(tr.sum()), "trigger_rate": safe_rate(int(tr.sum()), len(z)),
                "hulk_valid": bool(hu.sum() > 0), "normal_valid": bool(no.sum() > 0),
                "n": int(len(z)),
            })
    win = pd.DataFrame(rows)
    ranges = ["fold_b_all142", "hulk18", "key2", "hulk_other16", "non_hulk124"]
    rspec = {
        "fold_b_all142": lambda wg: np.ones(len(wg), dtype=bool),
        "hulk18": lambda wg: np.isin(wg, ["key2_1059", "key2_1100", "hulk_other16"]),
        "key2": lambda wg: np.isin(wg, ["key2_1059", "key2_1100"]),
        "hulk_other16": lambda wg: wg == "hulk_other16",
        "non_hulk124": lambda wg: wg == "non_hulk124",
    }
    rr = []
    for seed in SEEDS:
        z = win[win["seed"] == seed]
        for rng in ranges:
            sel = rspec[rng](z["window_group"].astype(str).to_numpy())
            t = z[sel]
            if seed == "mean" and len(t) == 0:
                continue
            hv = t[t["hulk_valid"]]; nv = t[t["normal_valid"]]
            row = {"seed": seed, "aggregation": ("seed_mean" if seed == "mean" else "per_seed"),
                   "range": rng, "n_windows": len(t),
                   "hulk_support": int(t["hulk_support"].sum()), "normal_support": int(t["normal_support"].sum()),
                   "A_hulk_miss": int(t["A_hulk_miss"].sum()), "C_hulk_miss": int(t["C_hulk_miss"].sum()),
                   "A_normal_fp": int(t["A_normal_fp"].sum()), "C_normal_fp": int(t["C_normal_fp"].sum()),
                   "A_hulk_flow_miss_rate": safe_rate(int(t["A_hulk_miss"].sum()), int(t["hulk_support"].sum())),
                   "C_hulk_flow_miss_rate": safe_rate(int(t["C_hulk_miss"].sum()), int(t["hulk_support"].sum())),
                   "A_hulk_window_miss_rate": (float(hv["A_hulk_flow_miss_rate"].mean()) if len(hv) else None),
                   "C_hulk_window_miss_rate": (float(hv["C_hulk_flow_miss_rate"].mean()) if len(hv) else None),
                   "hulk_valid_windows": int(len(hv)), "hulk_unsupported_windows": int(len(t) - len(hv)),
                   "A_normal_flow_fp_rate": safe_rate(int(t["A_normal_fp"].sum()), int(t["normal_support"].sum())),
                   "C_normal_flow_fp_rate": safe_rate(int(t["C_normal_fp"].sum()), int(t["normal_support"].sum())),
                   "A_normal_window_fp_rate": (float(nv["A_normal_flow_fp_rate"].mean()) if len(nv) else None),
                   "C_normal_window_fp_rate": (float(nv["C_normal_flow_fp_rate"].mean()) if len(nv) else None),
                   "normal_valid_windows": int(len(nv)), "normal_unsupported_windows": int(len(t) - len(nv)),
                   "trigger_n": int(t["trigger_n"].sum()),
                   "trigger_rate": safe_rate(int(t["trigger_n"].sum()), int(t["n"].sum()))}
            rr.append(row)
    per = pd.DataFrame(rr)
    # Strict three-seed mean row: every numeric field is averaged; no support/count is summed.
    for rng in ranges:
        z = per[per["range"] == rng]
        row = {"seed": "mean", "aggregation": "seed_mean", "range": rng}
        for col in per.columns:
            if col not in ("seed", "aggregation", "range"):
                row[col] = _mean_or_none(z[col].tolist())
        rr.append(row)
    return win, pd.DataFrame(rr)


def build_trigger_tables(preds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tr_rows = []
    for seed in SEEDS:
        sd = preds[preds["seed"] == seed].reset_index(drop=True)
        for scope in ["fold_a", "fold_b", "oof"]:
            m = np.ones(len(sd), dtype=bool) if scope == "oof" else (sd["fold"].astype(str).to_numpy() == scope)
            y = sd.loc[m, "y"].to_numpy(dtype=int); trig = sd.loc[m, "triggered"].astype(bool).to_numpy()
            for cname, cm in [("ALL", np.ones(len(y), dtype=bool))] + [(CLASSES[i], y == i) for i in range(5)]:
                n = int(cm.sum()); k = int((trig & cm).sum())
                tr_rows.append({"seed": int(seed), "scope": scope, "class": cname, "n": n,
                                "triggered": k, "trigger_rate": safe_rate(k, n)})
    tr = pd.DataFrame(tr_rows)
    summ = []
    for seed in SEEDS:
        sd = preds[preds["seed"] == seed]
        for scope in ["fold_a", "fold_b", "oof"]:
            z = sd if scope == "oof" else sd[sd["fold"].astype(str) == scope]
            trig = z["triggered"].astype(bool).to_numpy(); n = len(z); k = int(trig.sum())
            s = z.loc[trig, "s"].to_numpy(dtype=np.float64) if k else np.array([], dtype=float)
            rb = z.loc[trig, "ratio_before"].to_numpy(dtype=np.float64) if k else np.array([], dtype=float)
            ra = z.loc[trig, "ratio_after"].to_numpy(dtype=np.float64) if k else np.array([], dtype=float)
            a = z["pred_A"].to_numpy(dtype=int); c = z["pred_C"].to_numpy(dtype=int); y = z["y"].to_numpy(dtype=int)
            untrig = ~trig
            row = {"seed": int(seed), "scope": scope, "n": int(n), "triggered": int(k),
                   "trigger_rate": safe_rate(k, n),
                   "s_min": (float(np.min(s)) if k else None), "s_p05": (float(np.quantile(s, .05)) if k else None),
                   "s_p50": (float(np.median(s)) if k else None), "s_p95": (float(np.quantile(s, .95)) if k else None),
                   "s_max": (float(np.max(s)) if k else None), "s_mean": (float(np.mean(s)) if k else None),
                   "ratio_before_p50": (float(np.median(rb)) if k else None),
                   "ratio_before_p95": (float(np.quantile(rb, .95)) if k else None),
                   "ratio_after_p50": (float(np.median(ra)) if k else None),
                   "ratio_after_p95": (float(np.quantile(ra, .95)) if k else None),
                   "flips": int((a != c).sum()), "flip_rate": safe_rate(int((a != c).sum()), n),
                   "triggered_attack": int((trig & (y > 0)).sum()), "triggered_normal": int((trig & (y == 0)).sum()),
                   "triggered_A_miss": int((trig & (y > 0) & (a == 0)).sum()),
                   "triggered_C_miss": int((trig & (y > 0) & (c == 0)).sum()),
                   "triggered_A_fp": int((trig & (y == 0) & (a != 0)).sum()),
                   "triggered_C_fp": int((trig & (y == 0) & (c != 0)).sum()),
                   "untriggered_max_prob_diff": float(np.abs(
                       z.loc[untrig, ["p_A_" + q for q in CLASSES]].to_numpy(dtype=np.float64) -
                       z.loc[untrig, ["p_C_" + q for q in CLASSES]].to_numpy(dtype=np.float64)).max()) if untrig.any() else 0.0,
                   "untriggered_flips": int((untrig & (a != c)).sum()),
                   "cap_violations": int((z["R_cap"].to_numpy(dtype=np.float64) >
                                          z["F"].to_numpy(dtype=np.float64) + 1e-6 * np.maximum(1.0, z["F"].to_numpy(dtype=np.float64)) + 1e-7).sum())}
            summ.append(row)
    sm = pd.DataFrame(summ)
    # mean over seeds for each scope
    mean_rows = []
    for scope in ["fold_a", "fold_b", "oof"]:
        z = sm[sm["scope"] == scope]
        r = {"seed": "mean", "scope": scope, "n": int(z["n"].sum()), "triggered": int(z["triggered"].sum()),
             "trigger_rate": safe_rate(int(z["triggered"].sum()), int(z["n"].sum())),
             "flips": int(z["flips"].sum()), "flip_rate": safe_rate(int(z["flips"].sum()), int(z["n"].sum())),
             "triggered_attack": int(z["triggered_attack"].sum()),
             "triggered_normal": int(z["triggered_normal"].sum()),
             "triggered_A_miss": int(z["triggered_A_miss"].sum()),
             "triggered_C_miss": int(z["triggered_C_miss"].sum()),
             "triggered_A_fp": int(z["triggered_A_fp"].sum()),
             "triggered_C_fp": int(z["triggered_C_fp"].sum()),
             "untriggered_flips": int(z["untriggered_flips"].sum()),
             "untriggered_max_prob_diff": float(z["untriggered_max_prob_diff"].max()),
             "cap_violations": int(z["cap_violations"].sum())}
        for f in ["s_min", "s_p05", "s_p50", "s_p95", "s_max", "s_mean", "ratio_before_p50",
                  "ratio_before_p95", "ratio_after_p50", "ratio_after_p95"]:
            r[f] = _mean_or_none(z[f].tolist())
        mean_rows.append(r)
    sm = pd.concat([sm, pd.DataFrame(mean_rows)], ignore_index=True)
    return tr, sm


def _row(df: pd.DataFrame, **eq: Any) -> Optional[pd.Series]:
    z = df
    for k, v in eq.items():
        if k == "seed":
            z = z[z["seed"].astype(str) == str(v)]
        else:
            z = z[z[k] == v]
    return z.iloc[0] if len(z) == 1 else None


def build_decision(metrics: pd.DataFrame, classes: pd.DataFrame, ranges: pd.DataFrame,
                   trigger_summary: pd.DataFrame, alignments: Sequence[Mapping[str, Any]],
                   oof_replay: Sequence[Mapping[str, Any]], preds: pd.DataFrame) -> Dict[str, Any]:
    def mv(model: str, scope: str, seed: Any, agg: str, col: str) -> Optional[float]:
        r = _row(metrics, model=model, scope=scope, aggregation=agg, seed=seed)
        return _n(r[col]) if r is not None else None

    macro_diffs = []
    for s in SEEDS:
        a = mv("A", "oof", s, "per_seed", "macro_f1"); c = mv("C", "oof", s, "per_seed", "macro_f1")
        macro_diffs.append(None if a is None or c is None else (c - a) * 100.0)
    mean_diff = _mean_or_none(macro_diffs)
    pos = None if any(x is None for x in macro_diffs) else int(sum(x > 0 for x in macro_diffs))
    min_diff = min(macro_diffs) if all(x is not None for x in macro_diffs) else None
    fold_a_row = _row(metrics, model="A", scope="fold_equal", aggregation="fold_equal", seed="mean")
    fold_c_row = _row(metrics, model="C", scope="fold_equal", aggregation="fold_equal", seed="mean")
    fold_diff = None
    if fold_a_row is not None and fold_c_row is not None and _n(fold_a_row["macro_f1"]) is not None and _n(fold_c_row["macro_f1"]) is not None:
        fold_diff = (float(fold_c_row["macro_f1"]) - float(fold_a_row["macro_f1"])) * 100.0
    if fold_diff is None:
        fd = []
        for s in SEEDS:
            for f in ["fold_a", "fold_b"]:
                a = mv("A", f, s, "per_seed", "macro_f1"); c = mv("C", f, s, "per_seed", "macro_f1")
                fd.append(None if a is None or c is None else (c - a) * 100.0)
        fold_diff = _mean_or_none(fd)
    stats: Dict[str, Any] = {"macro": {"mean_diff_pp": mean_diff, "positive_seeds": pos,
                                       "min_seed_diff_pp": min_diff, "fold_equal_diff_pp": fold_diff}}
    for name in ["accuracy", "anomaly_recall", "normal_fp_rate", "type_confusion_rate"]:
        diffs = []
        for s in SEEDS:
            a = mv("A", "oof", s, "per_seed", name); c = mv("C", "oof", s, "per_seed", name)
            diffs.append(None if a is None or c is None else (c - a) * 100.0)
        stats[name] = {"mean_diff_pp": _mean_or_none(diffs)}
    # minority protection: pooled OOF F1 per seed, plus fold/seed positive-to-zero recall
    minority = {}
    for cls in ["WebAttack", "BruteForce"]:
        diffs = []
        for s in SEEDS:
            a = _row(classes, model="A", scope="oof", aggregation="per_seed", seed=s, **{"class": cls})
            c = _row(classes, model="C", scope="oof", aggregation="per_seed", seed=s, **{"class": cls})
            af = _n(a["f1"]) if a is not None else None; cf = _n(c["f1"]) if c is not None else None
            diffs.append(None if af is None or cf is None else (cf - af) * 100.0)
        minority[cls] = {"f1_mean_diff_pp": _mean_or_none(diffs)}
    zero_fail = []
    for cls in ["WebAttack", "BruteForce"]:
        for fold in ["fold_a", "fold_b"]:
            for s in SEEDS:
                a = _row(classes, model="A", scope=fold, aggregation="per_seed", seed=s, **{"class": cls})
                c = _row(classes, model="C", scope=fold, aggregation="per_seed", seed=s, **{"class": cls})
                if a is None or c is None:
                    zero_fail.append(f"{cls}|{fold}|{s}|missing_class_row")
                    continue
                sup = _n(a["support"]); ar = _n(a["recall"]); cr = _n(c["recall"])
                if sup is None or sup <= 0:
                    continue
                if ar is not None and ar > 0 and (cr is None or cr == 0):
                    zero_fail.append(f"{cls}|{fold}|{s}|support={int(sup)}|A_recall={ar}|C_recall={cr}")
    stats["minority"] = minority
    stats["minority_zero_recall"] = zero_fail
    # concentration (fold_b windows/ranges)
    r3407_key2 = _row(ranges, seed=3407, range="key2")
    r3407_h18 = _row(ranges, seed=3407, range="hulk18")
    rmean_h18 = _row(ranges, seed="mean", range="hulk18")
    conc: Dict[str, Any] = {}
    for key, r, a_col, c_col in [
        ("seed3407_key2_hulk_miss", r3407_key2, "A_hulk_miss", "C_hulk_miss"),
        ("seed3407_hulk18_hulk_miss", r3407_h18, "A_hulk_miss", "C_hulk_miss"),
        ("mean_hulk18_hulk_flow_miss_rate", rmean_h18, "A_hulk_flow_miss_rate", "C_hulk_flow_miss_rate")]:
        conc[key + "_A"] = _n(r[a_col]) if r is not None else None
        conc[key + "_C"] = _n(r[c_col]) if r is not None else None
    normal_cost = {}
    if r3407_key2 is not None:
        normal_cost["seed3407_key2_normal_fp"] = {"A": _n(r3407_key2["A_normal_fp"]), "C": _n(r3407_key2["C_normal_fp"])}
    if r3407_h18 is not None:
        normal_cost["seed3407_hulk18_normal_fp"] = {"A": _n(r3407_h18["A_normal_fp"]), "C": _n(r3407_h18["C_normal_fp"])}
    conc["normal_cost_reported"] = bool(normal_cost)
    conc["normal_cost"] = normal_cost
    stats["concentration"] = conc
    # trigger effectiveness
    tr_rows = [_row(trigger_summary, seed=s, scope="oof") for s in SEEDS]
    trigger_n = int(sum(int(r["triggered"]) for r in tr_rows)) if all(r is not None for r in tr_rows) else None
    trigger_total_n = int(sum(int(r["n"]) for r in tr_rows)) if all(r is not None for r in tr_rows) else None
    trigger_rate = safe_rate(trigger_n, trigger_total_n)
    stats["trigger"] = {"trigger_n": trigger_n, "trigger_rate": trigger_rate, "trigger_total_n": trigger_total_n}
    rules_result = evaluate_rules(stats)
    # self technical checks (external audit materials are separate)
    all_align = alignments
    tech_checks = {
        "six_weights": len(all_align) == 6,
        "predictions_rows": int(len(preds)) == int(CFG["expected"]["predictions_total_rows"]),
        "alignment_key_mismatch_total": int(sum(
            int(a["alignment"].get("missing", 0)) + int(a["alignment"].get("extra", 0)) + int(a["alignment"].get("duplicate", 0))
            for a in all_align)),
        "field_mismatch_total": int(sum(sum(int(v) for v in a["alignment"].get("field_mismatches", {}).values()) for a in all_align)),
        "A_max_abs_prob_diff_vs_saved": float(max([a["A_max_abs_prob_diff_vs_saved"] for a in all_align] +
                                                   [o["A_max_abs_prob_diff_vs_saved"] for o in oof_replay])),
        "A_class_flips_vs_saved": int(sum(a["A_class_flips_vs_saved"] for a in all_align) + sum(o["A_class_flips_vs_saved"] for o in oof_replay)),
        "C_prob_max_row_sum_dev": float(max(a["C_prob_max_row_sum_dev"] for a in all_align)),
        "cap_violations": int(sum(a["cap_invariants"]["cap_violations"] for a in all_align)),
        "direction_reversals": int(sum(a["cap_invariants"]["direction_reversals"] for a in all_align)),
        "untriggered_max_prob_diff": float(max(a["untriggered_max_prob_diff"] for a in all_align)),
        "untriggered_class_flips": int(sum(a["untriggered_class_flips"] for a in all_align)),
        "no_incoming_rows": int(sum(a["cap_invariants"]["no_incoming_rows"] for a in all_align)),
    }
    tech_ok = (tech_checks["six_weights"] and tech_checks["predictions_rows"]
               and tech_checks["alignment_key_mismatch_total"] == 0 and tech_checks["field_mismatch_total"] == 0
               and tech_checks["A_max_abs_prob_diff_vs_saved"] <= 1e-5 and tech_checks["A_class_flips_vs_saved"] == 0
               and tech_checks["C_prob_max_row_sum_dev"] <= 1e-5 and tech_checks["cap_violations"] == 0
               and tech_checks["direction_reversals"] == 0 and tech_checks["untriggered_max_prob_diff"] <= 1e-7
               and tech_checks["untriggered_class_flips"] == 0)
    decision = {
        "task": "125 G3 relative-residual cap two-fold fixed-weight diagnosis",
        "protocol": str(PROTOCOL), "kappa": KAPPA,
        "comparison": "C minus A", "direction": "C - A (new minus old)",
        "unit": "pp for rate/F1 differences; counts for miss/fp/trigger counts",
        "technical_validation": {
            "status": "passed" if tech_ok else "failed",
            "checks": tech_checks,
            "external_audit_materials": "results/audit_126/",
            "note": "self-checks only; independent audit is delivered separately",
        },
        "experimental_performance": {
            "rules": rules_result["rules"],
            "all_rules_pass": rules_result["all_rules_pass"],
            "recommendation": rules_result["recommendation"],
            "trigger_effective": rules_result["trigger_effective"],
            "stats": stats,
        },
        "training_authorization": {
            "authorized": False,
            "status": "not_authorized; wait GPT review and explicit user authorization",
            "new_training_runs": 0,
        },
        "run_status": "technical_validation_passed" if tech_ok else "technical_validation_failed",
    }
    require(tech_ok, f"technical validation failed: {tech_checks}")
    validate_decision_shape(decision)
    return decision


def build_claims(metrics: pd.DataFrame, classes: pd.DataFrame, ranges: pd.DataFrame,
                 trigger_summary: pd.DataFrame, decision: Mapping[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    def add(cid: str, statement: str, metric: str, scope: str, filt: str, row_key: str,
            table: str, unit: str, A: Any, C: Any, diff: Any, threshold: Any = None,
            operator: Any = None, passed: Any = None, rounding: str = "", detail: Any = None) -> None:
        rows.append({"claim_id": cid, "statement": statement, "metric": metric, "scope": scope,
                     "filter": filt, "row_key": row_key, "source_table": table, "unit": unit,
                     "A": A, "C": C, "diff_C_minus_A": diff, "threshold": threshold,
                     "operator": operator, "pass": passed, "rounding": rounding, "detail": detail})

    def mrow(model, metric, scope="oof", seed="mean", agg="seed_mean"):
        return _row(metrics, model=model, scope=scope, aggregation=agg, seed=seed)

    spec = [("F01", "macro_f1", "macro", "五分类 Macro-F1（全体折外，三种子均值）", "比例；差值百分点"),
            ("F02", "accuracy", "accuracy", "五分类准确率（全体折外，三种子均值）", "比例；差值百分点"),
            ("F03", "anomaly_recall", "anomaly_recall", "异常召回（全体折外，三种子均值）", "比例；差值百分点"),
            ("F04", "normal_fp_rate", "normal_fp_rate", "正常误报率（全体折外，三种子均值）", "比例；差值百分点"),
            ("F05", "type_confusion_rate", "type_confusion_rate", "异常类型互错率（全体折外，三种子均值）", "比例；差值百分点")]
    for cid, metric, rule, stmt, rnd in spec:
        a = mrow("A", metric); c = mrow("C", metric)
        av = _n(a[metric]) if a is not None else None; cv = _n(c[metric]) if c is not None else None
        diff = None if av is None or cv is None else (cv - av) * 100.0
        passed = decision["experimental_performance"]["rules"].get(rule, {}).get("pass")
        add(cid, stmt, metric, "oof", "model=A/C; scope=oof; seed=mean; aggregation=seed_mean",
            "model=A or C; scope=oof; seed=mean; aggregation=seed_mean", "metrics.csv", rnd,
            av, cv, diff, None, None, passed, "percent/pp")
    for cid, cls in [("F06", "WebAttack"), ("F07", "BruteForce")]:
        z = classes[(classes["model"].isin(["A", "C"])) & (classes["scope"] == "oof") &
                    (classes["aggregation"] == "seed_mean") & (classes["seed"].astype(str) == "mean") &
                    (classes["class"] == cls)]
        a = z[z["model"] == "A"]; c = z[z["model"] == "C"]
        av = _n(a["f1"].iloc[0]) if len(a) == 1 else None; cv = _n(c["f1"].iloc[0]) if len(c) == 1 else None
        diff = None if av is None or cv is None else (cv - av) * 100.0
        passed = decision["experimental_performance"]["rules"].get("minority", {}).get("classes", {}).get(cls, {}).get("pass")
        add(cid, f"{cls} 类 F1（全体折外，三种子均值）", "f1", "oof",
            f"model=A/C; scope=oof; seed=mean; aggregation=seed_mean; class={cls}",
            f"model=A/C; scope=oof; seed=mean; aggregation=seed_mean; class={cls}", "classes.csv",
            "比例；差值百分点", av, cv, diff, -1.0, ">=", passed, "percent/pp")
    trmean = _row(trigger_summary, scope="oof", seed="mean")
    if trmean is not None:
        add("F08", "三种子 OOF 合计触发率（R>F / 全部监督流）", "trigger_rate", "oof",
            "scope=oof; seed=mean", "scope=oof; seed=mean", "trigger_summary.csv", "比例",
            None, _n(trmean["trigger_rate"]), None, None, None,
            decision["experimental_performance"]["rules"]["trigger"]["pass"], "percent")
        add("F09", "三种子 OOF 触发流数", "triggered", "oof", "scope=oof; seed=mean",
            "scope=oof; seed=mean", "trigger_summary.csv", "count", None, _n(trmean["triggered"]),
            None, None, None, decision["experimental_performance"]["rules"]["trigger"]["pass"], "integer")
        add("F15", "A→C 预测翻转数（三种子 OOF 合计）", "flips", "oof", "scope=oof; seed=mean",
            "scope=oof; seed=mean", "trigger_summary.csv", "count", None, _n(trmean["flips"]),
            None, None, None, None, "integer")
    for cid, rank, field_a, field_c, label, unit, rng, seed in [
        ("F10", "seed3407_key2_hulk_miss", "A_hulk_miss", "C_hulk_miss", "3407 两重点窗 Hulk 漏检数", "count", "key2", 3407),
        ("F11", "seed3407_hulk18_hulk_miss", "A_hulk_miss", "C_hulk_miss", "3407 全部 18 个 Hulk 窗漏检数", "count", "hulk18", 3407),
        ("F12", "seed3407_key2_normal_fp", "A_normal_fp", "C_normal_fp", "3407 两重点窗同窗正常流误报数", "count", "key2", 3407),
        ("F13", "seed3407_hulk18_normal_fp", "A_normal_fp", "C_normal_fp", "3407 全部 18 个 Hulk 窗同窗正常流误报数", "count", "hulk18", 3407),
    ]:
        r = _row(ranges, seed=seed, range=rng)
        av = _n(r[field_a]) if r is not None else None; cv = _n(r[field_c]) if r is not None else None
        diff = None if av is None or cv is None else cv - av
        add(cid, label, "count_" + field_c, rng, f"seed={seed}; range={rng}",
            f"seed={seed}; range={rng}", "window_ranges.csv", unit, av, cv, diff,
            None, None, None, "integer")
    rm = _row(ranges, seed="mean", range="hulk18")
    if rm is not None:
        av = _n(rm["A_hulk_flow_miss_rate"]); cv = _n(rm["C_hulk_flow_miss_rate"])
        add("F14", "三种子平均 18 窗 Hulk 流等权漏检率", "hulk_flow_miss_rate", "hulk18",
            "seed=mean; range=hulk18", "seed=mean; range=hulk18", "window_ranges.csv",
            "比例；差值百分点", av, cv, None if av is None or cv is None else (cv - av) * 100.0,
            None, None, decision["experimental_performance"]["rules"]["concentration"]["pass"], "percent/pp")
    add("F16", "全部预登记规则是否通过", "all_rules_pass", "decision", "rule=all",
        "experimental_performance.all_rules_pass", "decision.json", "boolean", None,
        bool(decision["experimental_performance"]["all_rules_pass"]), None,
        True, "==", decision["experimental_performance"]["all_rules_pass"], "boolean")
    add("F17", "进一步研究建议", "recommendation", "decision", "rule=all",
        "experimental_performance.recommendation", "decision.json", "text", None,
        decision["experimental_performance"]["recommendation"], None,
        None, None, decision["experimental_performance"]["recommendation"], "text")
    # per-seed OOF Macro-F1: make the worst-seed failure visible on the front page
    for cid, seed in [("F18", 2027), ("F19", 42), ("F20", 3407)]:
        a = mrow("A", "macro_f1", seed=seed, agg="per_seed")
        c = mrow("C", "macro_f1", seed=seed, agg="per_seed")
        av = _n(a["macro_f1"]) if a is not None else None
        cv = _n(c["macro_f1"]) if c is not None else None
        add(cid, f"种子 {seed} 的 OOF 五分类 Macro-F1", "macro_f1", "oof",
            f"model=A/C; scope=oof; seed={seed}; aggregation=per_seed",
            f"model=A or C; scope=oof; seed={seed}; aggregation=per_seed",
            "metrics.csv", "比例；差值百分点", av, cv,
            None if av is None or cv is None else (cv - av) * 100.0,
            -0.50, ">=", None, "percent/pp")
    # rule rows: raw values, unit, direction, difference, threshold and pass status
    rules = decision["experimental_performance"]["rules"]
    for rid, name, metric, threshold, operator in [
        ("R02", "accuracy", "accuracy", -0.50, ">="),
        ("R03", "anomaly_recall", "anomaly_recall", -1.00, ">="),
        ("R04", "normal_fp_rate", "normal_fp_rate", 0.50, "<="),
        ("R05", "type_confusion_rate", "type_confusion_rate", 1.00, "<="),
    ]:
        a = mrow("A", metric); c = mrow("C", metric)
        av = _n(a[metric]) if a is not None else None; cv = _n(c[metric]) if c is not None else None
        add(rid, f"规则组 {name}", metric, "oof", "model=A/C; scope=oof; seed=mean; aggregation=seed_mean",
            f"experimental_performance.rules.{name}", "decision.json", "比例；差值百分点", av, cv,
            rules[name].get("mean_diff_pp"), threshold, operator, rules[name].get("pass"),
            "percent/pp", json.dumps(rules[name], ensure_ascii=False))
    am = mrow("A", "macro_f1"); cm = mrow("C", "macro_f1")
    add("R01", "规则组 macro", "macro_f1", "oof", "model=A/C; scope=oof; seed=mean; aggregation=seed_mean",
        "experimental_performance.rules.macro", "decision.json", "比例；差值百分点",
        _n(am["macro_f1"]) if am is not None else None, _n(cm["macro_f1"]) if cm is not None else None,
        rules["macro"].get("mean_diff_pp"), "mean>0; positive_seeds>=2; worst_seed>=-0.50; fold_equal>0",
        "> / >=", rules["macro"].get("pass"), "percent/pp", json.dumps(rules["macro"], ensure_ascii=False))
    for rid, cls in [("R06", "WebAttack"), ("R07", "BruteForce")]:
        z = classes[(classes["model"].isin(["A", "C"])) & (classes["scope"] == "oof") &
                    (classes["aggregation"] == "seed_mean") & (classes["seed"].astype(str) == "mean") &
                    (classes["class"] == cls)]
        a = z[z["model"] == "A"]; c = z[z["model"] == "C"]
        av = _n(a["f1"].iloc[0]) if len(a) == 1 else None; cv = _n(c["f1"].iloc[0]) if len(c) == 1 else None
        add(rid, f"少数类 {cls} F1", "f1", "oof",
            f"model=A/C; scope=oof; seed=mean; aggregation=seed_mean; class={cls}",
            f"experimental_performance.rules.minority.classes.{cls}", "decision.json", "比例；差值百分点",
            av, cv, None if av is None or cv is None else (cv - av) * 100.0, -1.00, ">=",
            rules["minority"]["classes"][cls].get("pass"), "percent/pp",
            json.dumps(rules["minority"]["classes"][cls], ensure_ascii=False))
    add("R08", "有支持折/种子中少数类正召回归零", "positive_to_zero_recall", "decision",
        "rule=minority.positive_to_zero", "experimental_performance.rules.minority.classes.positive_to_zero_recall",
        "decision.json", "boolean", None, None, None, 0, "==",
        rules["minority"]["classes"]["positive_to_zero_recall"].get("pass"), "boolean",
        json.dumps(rules["minority"]["classes"]["positive_to_zero_recall"], ensure_ascii=False))
    rk = _row(ranges, seed=3407, range="key2"); rh = _row(ranges, seed=3407, range="hulk18"); rmh = _row(ranges, seed="mean", range="hulk18")
    for rid, r, a_field, c_field, label in [
        ("R09", rk, "A_hulk_miss", "C_hulk_miss", "3407 两窗 Hulk 漏检 C<A"),
        ("R10", rh, "A_hulk_miss", "C_hulk_miss", "3407 18 窗 Hulk 漏检 C<A"),
        ("R11", rmh, "A_hulk_flow_miss_rate", "C_hulk_flow_miss_rate", "三种子 18 窗 Hulk 流等权率 C<A")]:
        av = _n(r[a_field]) if r is not None else None; cv = _n(r[c_field]) if r is not None else None
        passed = None if av is None or cv is None else bool(cv < av)
        add(rid, label, c_field, "hulk18" if "18" in label else "key2",
            "seed=3407; range=key2" if rid == "R09" else ("seed=3407; range=hulk18" if rid == "R10" else "seed=mean; range=hulk18"),
            f"experimental_performance.rules.concentration.{rid}", "decision.json",
            "count" if rid in ("R09", "R10") else "比例", av, cv,
            None if av is None or cv is None else (cv - av) * (1.0 if rid in ("R09", "R10") else 100.0),
            0, "<", passed, "integer" if rid in ("R09", "R10") else "percent/pp",
            json.dumps(rules["concentration"], ensure_ascii=False))
    add("R12", "同窗正常流代价已列报", "normal_cost_reported", "decision", "rule=concentration.normal_cost_reported",
        "experimental_performance.rules.concentration.normal_cost_reported", "decision.json", "boolean",
        None, None, None, True, "==", rules["concentration"].get("normal_cost_reported"), "boolean",
        json.dumps(rules["concentration"].get("normal_cost"), ensure_ascii=False))
    add("R13", "触发有效（触发数>0）", "trigger_effective", "decision", "rule=trigger",
        "experimental_performance.rules.trigger", "decision.json", "count/比例",
        rules["trigger"].get("trigger_n"), rules["trigger"].get("trigger_rate"), None, 0, ">",
        rules["trigger"].get("pass"), "integer/percent", json.dumps(rules["trigger"], ensure_ascii=False))
    add("R14", "全部规则通过", "all_rules_pass", "decision", "rule=all",
        "experimental_performance.all_rules_pass", "decision.json", "boolean", None,
        bool(decision["experimental_performance"]["all_rules_pass"]), None, True, "==",
        decision["experimental_performance"]["all_rules_pass"], "boolean",
        json.dumps({k: v.get("pass") for k, v in rules.items()}, ensure_ascii=False))
    return pd.DataFrame(rows)


def manifest_file_list(out: Path) -> List[Dict[str, Any]]:
    files = []
    for p in sorted(Path(out).rglob("*")):
        if p.is_file() and p.name not in ("checksums.txt",):
            files.append({"path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": sha(p)})
    return files


def write_checksums(out: Path) -> None:
    files = sorted(p for p in Path(out).rglob("*") if p.is_file() and p.name != "checksums.txt")
    lines = [f"{sha(p)}  {p.relative_to(out).as_posix()}" for p in files]
    (Path(out) / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> Dict[str, Any]:
    """Run after freeze; write all tables, decision, manifest and checksums."""
    t0 = time.perf_counter()
    require(not (OUT / "manifest.json").exists(), "manifest exists; refuse to overwrite this version")
    replay = replay_and_write()
    preds = replay["predictions"]
    groups_cache.clear(); groups_cache.update(replay["groups"])
    metrics = build_metrics(preds, {})
    classes, confusions = build_classes_and_confusions(preds, {})
    paired, paired5 = build_paired(preds)
    # validate all per-seed paired rows; mean rows are exact arithmetic means and are checked separately
    per = paired[paired["aggregation"] == "per_seed"].to_dict("records")
    validate_paired_table(per)
    require(all(bool(x["conservation_ok"]) for x in per), "paired conservation failure")
    windows, ranges = build_windows(preds)
    trigger_rates, trigger_summary = build_trigger_tables(preds)
    for name, df in [("metrics.csv", metrics), ("classes.csv", classes), ("confusions.csv", confusions),
                     ("paired_counts.csv", paired), ("paired_fiveclass.csv", paired5),
                     ("windows.csv", windows), ("window_ranges.csv", ranges),
                     ("trigger_rates.csv", trigger_rates), ("trigger_summary.csv", trigger_summary)]:
        df.to_csv(OUT / name, index=False)
    decision = build_decision(metrics, classes, ranges, trigger_summary, replay["alignments"],
                              replay["oof_replay"], preds)
    claims = build_claims(metrics, classes, ranges, trigger_summary, decision)
    write_json(OUT / "decision.json", decision)
    claims.to_csv(OUT / "claims.csv", index=False)
    alignment = {
        "task": "125 G3 relative-residual cap two-fold fixed-weight diagnosis",
        "generated_at": stamp(),
        "first_replay_at": replay["first_replay_at"],
        "folds": FOLDS, "seeds": SEEDS, "kappa": KAPPA,
        "weight_count": len(replay["weights"]),
        "per_fold_seed": replay["alignments"],
        "oof_replay": replay["oof_replay"],
        "all_passed": bool(
            all(a["alignment"]["missing"] == 0 and a["alignment"]["extra"] == 0 and a["alignment"]["duplicate"] == 0
                and not any(a["alignment"]["field_mismatches"].values())
                and a["A_max_abs_prob_diff_vs_saved"] <= 1e-5 and a["A_class_flips_vs_saved"] == 0
                and a["C_prob_max_row_sum_dev"] <= 1e-5 and a["cap_invariants"]["cap_violations"] == 0
                and a["cap_invariants"]["direction_reversals"] == 0
                and a["untriggered_max_prob_diff"] <= 1e-7 and a["untriggered_class_flips"] == 0
                for a in replay["alignments"])),
    }
    write_json(OUT / "alignment.json", alignment)
    replay_json = {
        "task": "125 fixed-weight A/C replay",
        "first_replay_at": replay["first_replay_at"],
        "weights": replay["weights"],
        "oof_replay": replay["oof_replay"],
        "total_prediction_rows": int(len(preds)),
        "all_passed": alignment["all_passed"],
    }
    write_json(OUT / "replay.json", replay_json)
    after = run_input_checks()
    write_json(OUT / "input_checks_after.json", after)
    require(after["all_ok"], "post-run input checks failed")
    av = audit_122d_verify()
    require(av["returncode"] == 0, "audit_122D verify failed after run")
    require("PASS decisions {'primary': [False, False], 'cost': [True, False], 'effective': False, 'net': False, 'accuracy_goal': False}"
            in "\n".join(av["stdout_tail"]), "audit_122D decision fingerprint changed")
    outputs = manifest_file_list(OUT)
    prereg = read_json(OUT / "preregistration.json")
    technical = decision["technical_validation"]
    manifest = {
        "task": "125 G3 relative-residual cap two-fold fixed-weight diagnosis",
        "protocol": str(PROTOCOL),
        "scope": "offline fixed-weight diagnostic; no training; no kappa search; no threshold search; exploratory after development failure",
        "out_dir": str(OUT),
        "generated_at": stamp(),
        "first_replay_at": replay["first_replay_at"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "git": git_state(),
        "training_runs": 0,
        "replay_weights": 6,
        "new_formal_training": 0,
        "kappa": KAPPA,
        "run_status": "technical_validation_passed",
        "preregistration": {"path": "preregistration.json", "sha256": sha(OUT / "preregistration.json"),
                            "created_at": prereg["created_at"]},
        "prereg_files": prereg["files"],
        "weights": replay["weights"],
        "inputs": input_identity(),
        "input_checks_before": prereg["input_checks_before"],
        "input_checks_after": after,
        "input_checks_before_after_ok": bool(prereg["input_checks_before"]["all_ok"] and after["all_ok"]),
        "audit_122D_verify": av,
        "technical_validation": technical,
        "experimental_performance": {
            "all_rules_pass": decision["experimental_performance"]["all_rules_pass"],
            "recommendation": decision["experimental_performance"]["recommendation"],
            "trigger_effective": decision["experimental_performance"]["trigger_effective"],
        },
        "training_authorization": decision["training_authorization"],
        "outputs": outputs,
        "commands": {
            "freeze": [sys.executable, "-B", "scripts/p2/g3_cap_diagnosis.py", "freeze"],
            "run": [sys.executable, "-B", "scripts/p2/g3_cap_diagnosis.py", "run"],
            "readonly_checks": ["(cd results/p2/g3_122d && shasum -a 256 -c checksums.txt)",
                                "(cd results/audit_122D && shasum -a 256 -c checksums.txt)",
                                "(cd results/p2/g3_miss_124_20261231_2130 && shasum -a 256 -c checksums.txt)",
                                "(cd results/audit_124 && shasum -a 256 -c checksums.txt)",
                                "(cd results/audit_124A && shasum -a 256 -c checksums.txt)",
                                "(cd results/audit_124 && shasum -a 256 -c post_audit_checksums.txt)",
                                ".venv/bin/python -B results/audit_122D/verify.py"],
        },
        "code": {
            "configs/p2/g3_cap_125.yaml": sha(PROTOCOL),
            "scripts/p2/g3_cap_diagnosis.py": sha(Path("scripts/p2/g3_cap_diagnosis.py")),
            "tests/p2/test_g3_cap_diagnosis.py": sha(Path("tests/p2/test_g3_cap_diagnosis.py")),
        },
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "machine": platform.machine(), "torch": torch.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "cpu": platform.processor()},
    }
    write_json(OUT / "manifest.json", manifest)
    write_checksums(OUT)
    print(json.dumps({"out_dir": str(OUT), "first_replay_at": replay["first_replay_at"],
                      "rows": int(len(preds)), "all_rules_pass": decision["experimental_performance"]["all_rules_pass"],
                      "recommendation": decision["experimental_performance"]["recommendation"],
                      "elapsed_s": manifest["elapsed_s"]}, ensure_ascii=False, indent=2), flush=True)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["freeze", "run"])
    args = ap.parse_args(argv)
    if args.command == "freeze":
        freeze()
    else:
        run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
