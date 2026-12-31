#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G3 Phase 2 — same-key error / complementarity analysis with G1_no_service.

Task 121 §5: combine 120B and the new same-key errors to judge whether the flow
path and the graph path show repeated complementary signals across folds, seeds
and classes.  This script is read-only on the frozen 121 run outputs; it writes
only under results/p2/m4b_no_service_20261231_1250/g3/phase2_no_service/.

Arms (all INDEPENDENTLY TRAINED models, all on the same 2,112,576 OOF rows):
  G1             frozen M4-B replay (flow + host + service graph)
  G1_no_service  task-121 new arm (flow + host-only graph, service relations removed)
  G1_no_graph    120B reuse (flow only, no graph branch)

Contrasts:
  primary   G1 vs G1_no_service     (adding the service topology/message path)
  auxiliary G1_no_service vs G1_no_graph (adding the host-only graph path)
  reference G1 vs G1_no_graph       (120B; flow+host+service graph vs flow only)

Interpretation boundary:
  * These are independent trained models.  Same-weight branch masking on G1
    (graph_zero / flow_zero) is in ../branch_mask_g1/ and is NOT mixed into
    these counts; it is not a separately trained architecture and not a gate.
  * Per-row "only X correct" counts are post-hoc complementarity counts, not
    achievable gate/fusion gains.  No oracle upper bound is reported as gain.
  * A per-row oracle selector is never proposed as a result.

Outputs: error decomposition for all three pairs (5 classes + ALL_ATTACK +
ALL_CLASSES), three-way correctness patterns, net class changes with
conservation, sign-repeat matrices, window contribution/concentration,
specific folds (2027/A FTP, 3407/B DoS->Scan, B SSH, A DoS), ROC diagnostics
summary, all cross-checks against the core 121 tables, findings and manifest.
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
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402

RUN_REL = "results/p2/m4b_no_service_20261231_1250"
OUT_REL = RUN_REL + "/g3/phase2_no_service"
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
ALL_CLASSES = CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]
SCOPES = ["per_seed_oof", "fold_a", "fold_b"]  # core naming
SCOPE_TO_OURS = {"per_seed_oof": "OOF", "fold_a": "fold_a", "fold_b": "fold_b"}
ARMS = ["G1", "G1_no_service", "G1_no_graph"]
PAIRS = [("G1", "G1_no_service"), ("G1_no_service", "G1_no_graph"), ("G1", "G1_no_graph")]
PROB_COLS = ["p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]
N_RUN = {"fold_a": 227699, "fold_b": 476493, "per_seed_oof": 704192}
N_TOTAL = 2112576
PREPARED_MANIFEST_REL = "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz"
NOGRAPH_120B_REL = "results/p2/m4b_nograph_120b_20261231_1045"
M4B_OOF_REL = "results/p2/m4b_20261230_1930/arch/predictions"
ROC_120A_REL = "results/audit_120/roc.csv"
PHASE1_COMP_REL = RUN_REL + "/g3/independent_120b/complementarity_by_seed_fold_class.csv"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def git_info() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, cmd in [("git_head", ["git", "rev-parse", "HEAD"]),
                     ("git_status_short", ["git", "status", "--porcelain"])]:
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            out[key] = r.stdout.strip() if r.returncode == 0 else None
        except Exception as exc:  # pragma: no cover
            out[key] = f"error: {exc}"
    return out


# ---------------------------------------------------------------------------
# General two-arm same-key breakdown (120B-compatible)
# ---------------------------------------------------------------------------
def breakdown(
    y: np.ndarray, pa: np.ndarray, pb: np.ndarray, class_filter: str,
    name_a: str = "A", name_b: str = "B",
) -> Dict[str, Any]:
    """Mutually exclusive same-key counts for truth `class_filter`.

    A = first arm, B = second arm (e.g. G1, G1_no_service).
    On attack rows the both-wrong set is split into four exclusive categories:
      both_normal,
      A_normal_B_wrong_type,
      B_normal_A_wrong_type,
      both_wrong_attack_type.
    only_A_correct / only_B_correct are also split by the other arm's
    prediction: other_normal (attack miss) vs other_wrong_type (type confusion).
    On Normal truth, other_*_miss/type are None (a wrong other arm is a false
    positive, not a miss).  Their predicted-label distributions are recorded.
    """
    y = np.asarray(y, dtype=np.int64)
    a = np.asarray(pa, dtype=np.int64)
    b = np.asarray(pb, dtype=np.int64)
    if class_filter == "ALL_CLASSES":
        sel = np.ones(len(y), dtype=bool)
    elif class_filter == "ALL_ATTACK":
        sel = y != 0
    else:
        sel = y == CLASSES.index(class_filter)
    yy, aa, bb = y[sel], a[sel], b[sel]
    n = int(len(yy))
    a_ok = aa == yy
    b_ok = bb == yy
    both_ok = a_ok & b_ok
    only_a = a_ok & ~b_ok
    only_b = ~a_ok & b_ok
    bw = ~a_ok & ~b_ok
    is_atk = yy != 0
    bn = bw & (aa == 0) & (bb == 0)
    a_norm_b_type = bw & is_atk & (aa == 0) & (bb != 0)
    b_norm_a_type = bw & is_atk & (bb == 0) & (aa != 0)
    both_type = bw & is_atk & (aa != 0) & (bb != 0) & (aa != yy) & (bb != yy)
    row: Dict[str, Any] = {
        "n_support": n,
        "both_correct": int(both_ok.sum()),
        "only_A_correct": int(only_a.sum()),
        "only_B_correct": int(only_b.sum()),
        "both_wrong": int(bw.sum()),
        "both_wrong_both_normal": int(bn.sum()),
        "both_wrong_A_normal_B_wrong_type": int(a_norm_b_type.sum()),
        "both_wrong_B_normal_A_wrong_type": int(b_norm_a_type.sum()),
        "both_wrong_both_wrong_attack_type": int(both_type.sum()),
        "both_wrong_attack_categories_sum": int((bn | a_norm_b_type | b_norm_a_type | both_type).sum()),
        "both_wrong_normal_truth": int((bw & ~is_atk).sum()),
        "net_A_minus_B": int(only_a.sum() - only_b.sum()),
    }
    for ci, cname in enumerate(CLASSES):
        row[f"only_A_correct_B_pred_{cname}"] = int((only_a & (bb == ci)).sum())
        row[f"only_B_correct_A_pred_{cname}"] = int((only_b & (aa == ci)).sum())
    if class_filter in ("ALL_ATTACK",) or class_filter in CLASSES[1:]:
        row["only_A_correct_other_normal"] = int((only_a & (bb == 0)).sum())
        row["only_A_correct_other_wrong_type"] = int((only_a & (bb != 0)).sum())
        row["only_B_correct_other_normal"] = int((only_b & (aa == 0)).sum())
        row["only_B_correct_other_wrong_type"] = int((only_b & (aa != 0)).sum())
    else:
        row["only_A_correct_other_normal"] = None
        row["only_A_correct_other_wrong_type"] = None
        row["only_B_correct_other_normal"] = None
        row["only_B_correct_other_wrong_type"] = None
    row["conservation_ok"] = bool(
        row["both_correct"] + row["only_A_correct"] + row["only_B_correct"] + row["both_wrong"] == n
    )
    atk_bw = row["both_wrong"] - row["both_wrong_normal_truth"]
    row["attack_both_wrong_conservation_ok"] = bool(atk_bw == row["both_wrong_attack_categories_sum"])
    return row


def three_way_counts(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray,
                     class_filter: str) -> Dict[str, Any]:
    """Correctness subsets for (G1, G1_no_service, G1_no_graph)."""
    y = np.asarray(y, dtype=np.int64)
    p1 = np.asarray(p1, dtype=np.int64); p2 = np.asarray(p2, dtype=np.int64); p3 = np.asarray(p3, dtype=np.int64)
    if class_filter == "ALL_CLASSES":
        sel = np.ones(len(y), dtype=bool)
    elif class_filter == "ALL_ATTACK":
        sel = y != 0
    else:
        sel = y == CLASSES.index(class_filter)
    yy = y[sel]; c1 = p1[sel] == yy; c2 = p2[sel] == yy; c3 = p3[sel] == yy
    n = int(len(yy))
    d: Dict[str, Any] = {"n_support": n}
    d["all3_correct"] = int((c1 & c2 & c3).sum())
    d["only_G1"] = int((c1 & ~c2 & ~c3).sum())
    d["only_no_service"] = int((~c1 & c2 & ~c3).sum())
    d["only_no_graph"] = int((~c1 & ~c2 & c3).sum())
    d["G1_no_service_only"] = int((c1 & c2 & ~c3).sum())  # both graph models right, flow wrong
    d["G1_no_graph_only"] = int((c1 & ~c2 & c3).sum())    # G1 + flow right, host-only graph wrong
    d["no_service_no_graph_only"] = int((~c1 & c2 & c3).sum())  # G1 wrong, both reduced models right
    d["none_correct"] = int((~c1 & ~c2 & ~c3).sum())
    # derived rescue/dominance counts
    d["flow_only_rescue_both_graph_models_wrong"] = d["only_no_graph"]
    d["flow_rescue_when_G1_wrong"] = int((~c1 & c3).sum())
    d["flow_rescue_when_no_service_wrong"] = int((~c2 & c3).sum())
    d["no_service_rescue_when_G1_wrong"] = int((~c1 & c2).sum())
    d["no_service_rescue_when_flow_wrong"] = int((~c3 & c2).sum())
    d["G1_rescue_when_flow_wrong"] = int((~c3 & c1).sum())
    d["G1_rescue_when_no_service_wrong"] = int((~c2 & c1).sum())
    d["any_graph_model_rescue_when_flow_wrong"] = int((~c3 & (c1 | c2)).sum())
    d["subset_sum"] = int(sum(d[k] for k in ["all3_correct", "only_G1", "only_no_service", "only_no_graph",
                                             "G1_no_service_only", "G1_no_graph_only",
                                             "no_service_no_graph_only", "none_correct"]))
    d["conservation_ok"] = bool(d["subset_sum"] == n)
    return d


def sel_scope(man_fold: np.ndarray, scope: str) -> np.ndarray:
    return np.ones(len(man_fold), dtype=bool) if scope == "per_seed_oof" else (man_fold == scope)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / RUN_REL))
    ap.add_argument("--out-dir", default=str(ROOT / OUT_REL))
    args = ap.parse_args()
    t0 = time.time()
    RUN = Path(args.run_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print("[g3-p2] loading manifest and frozen OOF predictions ...", flush=True)

    man = pd.read_csv(ROOT / PREPARED_MANIFEST_REL)
    man["session"] = man["session"].astype(str)
    man["record"] = man["record"].astype(int)
    man = man.sort_values("oof_order").reset_index(drop=True)
    if len(man) != N_TOTAL // 3:
        raise RuntimeError(f"manifest rows {len(man)}")
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    man_y = man["y"].to_numpy(dtype=np.int64)
    man_fold = man["fold"].astype(str).to_numpy()
    man_activity = man["activity"].astype(str).to_numpy()
    man_window = man["window_key"].astype(str).to_numpy()
    man_avail = man["avail_window"].astype(str).to_numpy()

    oof_paths: Dict[Tuple[str, int], Path] = {}
    for seed in SEEDS:
        oof_paths[("G1", seed)] = RUN / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet"
        oof_paths[("G1_no_service", seed)] = RUN / "arch/predictions" / f"G1_no_service_seed_{seed}_oof.parquet"
        oof_paths[("G1_no_graph", seed)] = RUN / "arch/predictions" / f"G1_no_graph_seed_{seed}_oof.parquet"
    arms: Dict[str, Dict[int, pd.DataFrame]] = {a: {} for a in ARMS}
    input_hashes: Dict[str, str] = {}
    for arm in ARMS:
        for seed in SEEDS:
            p = oof_paths[(arm, seed)]
            d = pd.read_parquet(p)
            input_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
            d["session"] = d["session"].astype(str)
            d["record"] = d["record"].astype(int)
            # canonical oof_order check
            if "oof_order" in d.columns:
                d = d.sort_values("oof_order").reset_index(drop=True)
                if not np.array_equal(d["oof_order"].to_numpy(dtype=np.int64), np.arange(len(d))):
                    raise RuntimeError(f"{arm} seed {seed}: oof_order not 0..n-1")
            d = d.set_index(["session", "record"]).reindex(idx)
            if d["y"].isna().any():
                raise RuntimeError(f"{arm} seed {seed}: missing manifest keys")
            if not np.array_equal(d["y"].to_numpy(dtype=np.int64), man_y):
                raise RuntimeError(f"{arm} seed {seed}: y mismatch")
            if not np.array_equal(d["window_key"].astype(str).to_numpy(), man_window):
                raise RuntimeError(f"{arm} seed {seed}: window_key mismatch")
            if not np.array_equal(d["fold"].astype(str).to_numpy(), man_fold):
                raise RuntimeError(f"{arm} seed {seed}: fold mismatch")
            arms[arm][seed] = d

    # ---- identity / reuse checks -------------------------------------------------
    identity_checks: Dict[str, Any] = {}
    identity_checks["G1_replay_vs_120B_and_M4B"] = []
    for seed in SEEDS:
        for label, path in [
            ("120B_replay", ROOT / NOGRAPH_120B_REL / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet"),
            ("M4B_original", ROOT / M4B_OOF_REL / f"G1_seed_{seed}_oof.parquet"),
        ]:
            r = pd.read_parquet(path)
            r["session"] = r.session.astype(str); r["record"] = r.record.astype(int)
            r = r.set_index(["session", "record"]).reindex(idx)
            if r["y"].isna().any():
                raise RuntimeError(f"G1 {label} seed {seed}: missing rows")
            diff = float(np.max(np.abs(arms["G1"][seed][PROB_COLS].to_numpy(dtype=np.float64)
                                       - r[PROB_COLS].to_numpy(dtype=np.float64))))
            flips = int((arms["G1"][seed]["pred"].to_numpy(dtype=np.int64) != r["pred"].to_numpy(dtype=np.int64)).sum())
            identity_checks["G1_replay_vs_120B_and_M4B"].append(
                {"seed": seed, "reference": label, "flips": flips, "max_abs_prob_diff": diff,
                 "passed": bool(flips == 0 and diff <= 1e-5)})
    identity_checks["G1_no_graph_vs_120B"] = []
    for seed in SEEDS:
        r = pd.read_parquet(ROOT / NOGRAPH_120B_REL / "arch/predictions" / f"G1_no_graph_seed_{seed}_oof.parquet")
        r["session"] = r.session.astype(str); r["record"] = r.record.astype(int)
        r = r.set_index(["session", "record"]).reindex(idx)
        diff = float(np.max(np.abs(arms["G1_no_graph"][seed][PROB_COLS].to_numpy(dtype=np.float64)
                                   - r[PROB_COLS].to_numpy(dtype=np.float64))))
        flips = int((arms["G1_no_graph"][seed]["pred"].to_numpy(dtype=np.int64) != r["pred"].to_numpy(dtype=np.int64)).sum())
        identity_checks["G1_no_graph_vs_120B"].append(
            {"seed": seed, "flips": flips, "max_abs_prob_diff": diff, "passed": bool(flips == 0 and diff <= 1e-5)})
    identity_checks["G1_no_service_oof_vs_per_run"] = []
    for seed in SEEDS:
        parts = []
        for fold in FOLDS:
            pf = pd.read_parquet(RUN / "arch/predictions/per_run/G1_no_service" / f"{fold}_seed_{seed}.parquet")
            pf["session"] = pf.session.astype(str); pf["record"] = pf.record.astype(int)
            parts.append(pf)
        concat = pd.concat(parts, ignore_index=True)
        concat = concat.set_index(["session", "record"])
        oof = arms["G1_no_service"][seed]
        j = oof.join(concat, how="inner", lsuffix="_oof", rsuffix="_run")
        if len(j) != len(oof) or len(j) != len(concat):
            raise RuntimeError(f"G1_no_service seed {seed}: OOF/per-run key mismatch")
        diff = float(np.max(np.abs(j[[c + "_oof" for c in PROB_COLS]].to_numpy(dtype=np.float64)
                                   - j[[c + "_run" for c in PROB_COLS]].to_numpy(dtype=np.float64))))
        flips = int((j["pred_oof"].to_numpy(dtype=np.int64) != j["pred_run"].to_numpy(dtype=np.int64)).sum())
        identity_checks["G1_no_service_oof_vs_per_run"].append(
            {"seed": seed, "n": int(len(j)), "flips": flips, "max_abs_prob_diff": diff,
             "passed": bool(flips == 0 and diff <= 1e-5)})
    identity_ok = all(c["passed"] for grp in identity_checks.values() for c in grp)
    if not identity_ok:
        raise RuntimeError(f"identity/reuse check failed: {identity_checks}")

    # ---- metrics by arm / seed / scope ------------------------------------------
    print("[g3-p2] computing metrics for 3 arms x 3 seeds x 3 scopes ...", flush=True)
    metrics: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    metric_rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for scope in SCOPES:
                sel = sel_scope(man_fold, scope)
                y = man_y[sel]
                pred = arms[arm][seed]["pred"].to_numpy(dtype=np.int64)[sel]
                st = nc.stats(y, pred)
                an = nc.anomaly_stats(y, pred)
                act = man_activity[sel]
                row: Dict[str, Any] = {
                    "arm": arm, "seed": int(seed), "scope": scope, "n": int(st["n"]),
                    "accuracy": st["accuracy"], "macro_f1_fixed5": st["macro_f1"],
                    "anomaly_recall": an["anomaly_recall"], "attack_total": an["attack_total"],
                    "attack_correct": an["attack_correct_count"],
                    "attack_to_normal_count": an["attack_to_normal_count"],
                    "attack_to_normal_rate": an["attack_to_normal_rate"],
                    "normal_count": an["normal_total"], "normal_fp_count": an["normal_fp_count"],
                    "normal_fp_rate": an["normal_fp_rate"],
                    "type_confusion_count": an["type_confusion_count"],
                    "type_confusion_rate": an["type_confusion_rate"],
                }
                for ci, cname in enumerate(CLASSES):
                    row[f"recall_{cname}"] = st["recall"][ci]
                    row[f"precision_{cname}"] = st["precision"][ci]
                    row[f"f1_{cname}"] = st["f1"][ci]
                    row[f"support_{cname}"] = int(st["support"][ci])
                # FTP / SSH breakdown from activity codes
                for act_name, prefix in [("FTP-Patator", "FTP_Patator"), ("SSH-Patator", "SSH_Patator")]:
                    m = act == act_name
                    n_a = int(m.sum())
                    if n_a:
                        corr = int((pred[m] == y[m]).sum())
                        row[f"{prefix}_support"] = n_a
                        row[f"{prefix}_recall"] = corr / n_a
                    else:
                        row[f"{prefix}_support"] = None
                        row[f"{prefix}_recall"] = None
                metrics[(arm, seed, scope)] = row
                metric_rows.append(row)
    mdf = pd.DataFrame(metric_rows)
    mdf.to_csv(out / "metrics_by_arm_seed_scope.csv", index=False)
    # mean/std over seeds per arm/scope
    mean_rows = []
    for arm in ARMS:
        for scope in SCOPES:
            sub = mdf[(mdf["arm"] == arm) & (mdf["scope"] == scope)]
            for metric in ["accuracy", "macro_f1_fixed5", "anomaly_recall", "normal_fp_rate",
                           "type_confusion_rate", "attack_to_normal_rate"]:
                vals = sub[metric].to_numpy(dtype=float)
                mean_rows.append({"arm": arm, "scope": scope, "metric": metric, "mean": float(vals.mean()),
                                  "sample_std": float(vals.std(ddof=1)), "min": float(vals.min()),
                                  "max": float(vals.max())})
    pd.DataFrame(mean_rows).to_csv(out / "metrics_mean_over_seeds.csv", index=False)

    # ---- verification against core main table and paired deltas ----------------
    print("[g3-p2] cross-checking core main table / paired deltas ...", flush=True)
    main_checks = []
    mt = pd.read_csv(RUN / "m4b_no_service_main_table.csv")
    mt["seed"] = mt["seed"].astype(str)
    scope_map = {"per_seed_oof": "per_seed_oof", "fold_a": "fold_a", "fold_b": "fold_b"}
    for arm in ARMS:
        for seed in SEEDS:
            for scope in SCOPES:
                rows = mt[(mt["arm"] == arm) & (mt["seed"] == str(seed)) & (mt["scope"] == scope)]
                if len(rows) != 1:
                    raise RuntimeError(f"main table row missing/duplicate: {arm} {seed} {scope}: {len(rows)}")
                r = rows.iloc[0]
                ours = metrics[(arm, seed, scope)]
                pairs = [("accuracy", "accuracy"), ("macro_f1", "macro_f1_fixed5"),
                         ("anomaly_recall", "anomaly_recall"), ("normal_fp_rate", "normal_fp_rate"),
                         ("type_confusion_rate", "type_confusion_rate"),
                         ("attack_to_normal_rate", "attack_to_normal_rate")]
                for c_mt, c_our in pairs:
                    a, b = float(r[c_mt]), float(ours[c_our])
                    main_checks.append({"arm": arm, "seed": seed, "scope": scope, "metric": c_mt,
                                        "core": a, "ours": b, "abs_diff": abs(a - b),
                                        "passed": bool(abs(a - b) <= 2e-6)})
                for cname in CLASSES:
                    a, b = float(r[f"{cname}_recall"]), float(ours[f"recall_{cname}"])
                    main_checks.append({"arm": arm, "seed": seed, "scope": scope,
                                        "metric": f"recall_{cname}", "core": a, "ours": b,
                                        "abs_diff": abs(a - b), "passed": bool(abs(a - b) <= 2e-6)})
                for prefix in ["FTP_Patator", "SSH_Patator"]:
                    a = r.get(f"{prefix}_recall"); b = ours.get(f"{prefix}_recall")
                    if pd.isna(a) and b is None:
                        continue
                    a = float(a); b = float(b)
                    main_checks.append({"arm": arm, "seed": seed, "scope": scope,
                                        "metric": f"{prefix}_recall", "core": a, "ours": b,
                                        "abs_diff": abs(a - b), "passed": bool(abs(a - b) <= 2e-6)})
    # paired deltas
    pd_core = pd.read_csv(RUN / "m4b_no_service_paired_deltas.csv")
    pd_core["seed"] = pd_core["seed"].astype(str)
    contrast_map = {
        "G1_minus_G1_no_service": ("G1", "G1_no_service"),
        "G1_no_service_minus_G1_no_graph": ("G1_no_service", "G1_no_graph"),
        "G1_minus_G1_no_graph": ("G1", "G1_no_graph"),
    }
    metric_map = {"macro_f1": "macro_f1_fixed5", "accuracy": "accuracy", "anomaly_recall": "anomaly_recall",
                  "normal_fp_rate": "normal_fp_rate", "type_confusion_rate": "type_confusion_rate",
                  "attack_to_normal_rate": "attack_to_normal_rate",
                  "DoS_recall": "recall_DoS/DDoS", "BruteForce_recall": "recall_BruteForce",
                  "FTP_Patator_recall": "FTP_Patator_recall", "SSH_Patator_recall": "SSH_Patator_recall"}
    delta_checks = []
    for _, r in pd_core.iterrows():
        contrast = str(r["contrast"]); metric = str(r["metric"]); scope = str(r["scope"]); seed_s = str(r["seed"])
        if contrast not in contrast_map or metric not in metric_map:
            continue
        if scope not in SCOPES:
            continue
        arm_a, arm_b = contrast_map[contrast]
        our_metric = metric_map[metric]
        if seed_s in [str(s) for s in SEEDS]:
            seed = int(seed_s)
            va = metrics[(arm_a, seed, scope)].get(our_metric)
            vb = metrics[(arm_b, seed, scope)].get(our_metric)
            if va is None or vb is None or pd.isna(r["delta"]):
                continue
            our_delta = float(va) - float(vb)
            core_delta = float(r["delta"])
            delta_checks.append({"contrast": contrast, "metric": metric, "scope": scope, "seed": seed_s,
                                 "core": core_delta, "ours": our_delta,
                                 "abs_diff": abs(core_delta - our_delta),
                                 "passed": bool(abs(core_delta - our_delta) <= 2e-6)})
        elif seed_s == "mean":
            vals = []
            for seed in SEEDS:
                va = metrics[(arm_a, seed, scope)].get(our_metric)
                vb = metrics[(arm_b, seed, scope)].get(our_metric)
                if va is None or vb is None:
                    vals = []
                    break
                vals.append(float(va) - float(vb))
            if not vals or pd.isna(r["mean"]):
                continue
            our_mean = float(np.mean(vals))
            core_mean = float(r["mean"])
            delta_checks.append({"contrast": contrast, "metric": metric, "scope": scope, "seed": "mean",
                                 "core": core_mean, "ours": our_mean,
                                 "abs_diff": abs(core_mean - our_mean),
                                 "passed": bool(abs(core_mean - our_mean) <= 2e-6)})
    main_ok = all(c["passed"] for c in main_checks)
    delta_ok = all(c["passed"] for c in delta_checks)

    # ---- pairwise same-key decomposition for all 3 pairs -----------------------
    print("[g3-p2] pairwise same-key decomposition for 3 pairs ...", flush=True)
    pred = {(arm, seed): arms[arm][seed]["pred"].to_numpy(dtype=np.int64) for arm in ARMS for seed in SEEDS}
    pair_rows: List[Dict[str, Any]] = []
    for (arm_a, arm_b) in PAIRS:
        pair_label = f"{arm_a}-vs-{arm_b}"
        for seed in SEEDS:
            for scope in SCOPES:
                sel = sel_scope(man_fold, scope)
                for cname in ALL_CLASSES:
                    r = {"pair": pair_label, "arm_A": arm_a, "arm_B": arm_b, "seed": int(seed),
                         "scope": scope, "true_class": cname}
                    r.update(breakdown(man_y[sel], pred[(arm_a, seed)][sel], pred[(arm_b, seed)][sel],
                                       cname, arm_a, arm_b))
                    pair_rows.append(r)
    pairdf = pd.DataFrame(pair_rows)
    # add seed-mean rows for counts
    count_cols = [c for c in pairdf.columns if c not in
                  ("pair", "arm_A", "arm_B", "seed", "scope", "true_class",
                   "conservation_ok", "attack_both_wrong_conservation_ok")]
    mean_rows = []
    for (arm_a, arm_b) in PAIRS:
        pair_label = f"{arm_a}-vs-{arm_b}"
        for scope in SCOPES:
            for cname in ALL_CLASSES:
                sub = pairdf[(pairdf["pair"] == pair_label) & (pairdf["scope"] == scope)
                             & (pairdf["true_class"] == cname)]
                r = {"pair": pair_label, "arm_A": arm_a, "arm_B": arm_b, "seed": "mean",
                     "scope": scope, "true_class": cname,
                     "conservation_ok": True,
                     "attack_both_wrong_conservation_ok": True}
                for c in count_cols:
                    vals = sub[c].dropna()
                    r[c] = float(vals.mean()) if len(vals) else None
                mean_rows.append(r)
    pair_full = pd.concat([pairdf, pd.DataFrame(mean_rows)], ignore_index=True)
    pair_full.to_csv(out / "error_decomposition_pairs.csv", index=False)

    # primary pair core decomposition cross-check
    core_ed = pd.read_csv(RUN / "m4b_no_service_error_decomposition_120b_convention.csv")
    core_ed2 = pd.read_csv(RUN / "m4b_no_service_error_decomposition.csv")
    map1 = {"n_support": "n_support", "both_correct": "both_correct", "only_G1_correct": "only_A_correct",
            "only_G1_no_service_correct": "only_B_correct", "both_wrong": "both_wrong",
            "both_wrong_both_normal": "both_wrong_both_normal",
            "both_wrong_G1_normal_no_service_wrong_type": "both_wrong_A_normal_B_wrong_type",
            "both_wrong_no_service_normal_G1_wrong_type": "both_wrong_B_normal_A_wrong_type",
            "both_wrong_both_wrong_attack_type": "both_wrong_both_wrong_attack_type",
            "both_wrong_attack_categories_sum": "both_wrong_attack_categories_sum",
            "both_wrong_normal_truth": "both_wrong_normal_truth"}
    prim = pairdf[(pairdf["pair"] == "G1-vs-G1_no_service") & (pairdf["seed"].isin(SEEDS))]
    prim_idx = prim.set_index(["scope", "seed", "true_class"])
    ed_checks = []
    for _, r in core_ed.iterrows():
        tc = r["true_class"]
        if pd.isna(tc):
            continue
        key = (str(r["scope"]), int(r["seed"]), str(tc))
        if key not in prim_idx.index:
            ed_checks.append({"key": str(key), "column": "ROW", "core": "present", "ours": "missing", "passed": False})
            continue
        ours = prim_idx.loc[key]
        for c_core, c_our in map1.items():
            a, b = float(r[c_core]), float(ours[c_our])
            ed_checks.append({"key": str(key), "column": c_core, "core": a, "ours": b,
                              "abs_diff": abs(a - b), "passed": bool(abs(a - b) <= 1e-9)})
    map2 = {"n_support": "n_support", "both_correct": "both_correct", "only_g1_correct": "only_A_correct",
            "only_g1_no_service_correct": "only_B_correct", "both_wrong": "both_wrong",
            "both_miss": "both_wrong_both_normal",
            "only_g1_miss": "both_wrong_A_normal_B_wrong_type",
            "only_g1_no_service_miss": "both_wrong_B_normal_A_wrong_type",
            "both_wrong_type": "both_wrong_both_wrong_attack_type",
            "both_wrong_split_sum": "both_wrong_attack_categories_sum"}
    for _, r in core_ed2.iterrows():
        tc = r["true_class"]
        if pd.isna(tc):
            continue
        key = (str(r["scope"]), int(r["seed"]), str(tc))
        ours = prim_idx.loc[key]
        for c_core, c_our in map2.items():
            if pd.isna(r[c_core]):
                # structurally N/A: core writes NaN for the attack-only both-wrong
                # split columns on Normal-truth rows; ours writes 0.
                continue
            a, b = float(r[c_core]), float(ours[c_our])
            ed_checks.append({"key": str(key), "column": "ed2:" + c_core, "core": a, "ours": b,
                              "abs_diff": abs(a - b), "passed": bool(abs(a - b) <= 1e-9)})
    ed_ok = all(c["passed"] for c in ed_checks)

    # core same_key_2x2
    sk = pd.read_csv(RUN / "m4b_no_service_same_key_2x2.csv")
    sk_checks = []
    for _, r in sk.iterrows():
        tc = r["true_class"]
        if pd.isna(tc):
            continue
        key = (str(r["scope"]), int(r["seed"]), str(tc))
        ours = prim_idx.loc[key]
        for c_core, c_our in [("n_support", "n_support"), ("both_correct", "both_correct"),
                              ("only_g1_correct", "only_A_correct"),
                              ("only_g1_no_service_correct", "only_B_correct"),
                              ("both_wrong", "both_wrong")]:
            a, b = float(r[c_core]), float(ours[c_our])
            sk_checks.append({"key": str(key), "column": c_core, "core": a, "ours": b,
                              "passed": bool(abs(a - b) <= 1e-9)})
    sk_ok = all(c["passed"] for c in sk_checks)

    # ---- net class changes + conservation for each pair ------------------------
    print("[g3-p2] net class changes and conservation ...", flush=True)
    net_rows = []
    cons_rows = []
    for (arm_a, arm_b) in PAIRS:
        pair_label = f"{arm_a}-vs-{arm_b}"
        for seed in SEEDS:
            for scope in SCOPES:
                sel = sel_scope(man_fold, scope)
                n = int(sel.sum())
                net_sum = 0
                for cname in CLASSES:
                    r = pairdf[(pairdf["pair"] == pair_label) & (pairdf["seed"] == seed)
                               & (pairdf["scope"] == scope) & (pairdf["true_class"] == cname)].iloc[0]
                    ra = metrics[(arm_a, seed, scope)][f"recall_{cname}"]
                    rb = metrics[(arm_b, seed, scope)][f"recall_{cname}"]
                    net_rows.append({"pair": pair_label, "seed": int(seed), "scope": scope, "true_class": cname,
                                     "support": int(r["n_support"]),
                                     "only_A_correct": int(r["only_A_correct"]),
                                     "only_B_correct": int(r["only_B_correct"]),
                                     "net_A_minus_B": int(r["net_A_minus_B"]),
                                     "recall_A": ra, "recall_B": rb,
                                     "recall_delta_A_minus_B": ra - rb})
                    net_sum += int(r["net_A_minus_B"])
                acc_a = metrics[(arm_a, seed, scope)]["accuracy"]
                acc_b = metrics[(arm_b, seed, scope)]["accuracy"]
                acc_delta_count = int(round((acc_a - acc_b) * n))
                cons_rows.append({"pair": pair_label, "seed": int(seed), "scope": scope, "n": n,
                                  "sum_net_class_changes": int(net_sum),
                                  "accuracy_delta_times_n": acc_delta_count,
                                  "diff": int(net_sum - acc_delta_count),
                                  "conservation_ok": bool(net_sum == acc_delta_count)})
    netdf = pd.DataFrame(net_rows)
    netdf.to_csv(out / "net_class_changes_by_pair.csv", index=False)
    consdf = pd.DataFrame(cons_rows)
    consdf.to_csv(out / "net_class_conservation_by_pair.csv", index=False)
    net_cons_ok = bool(consdf["conservation_ok"].all())

    # core per_true_class_change cross-check (primary pair; net_correct_change = B - A)
    ptc = pd.read_csv(RUN / "m4b_no_service_per_true_class_change.csv")
    ptc_checks = []
    for _, r in ptc.iterrows():
        tc = str(r["true_class"])
        seed = int(r["seed"])
        key_scope = "per_seed_oof"
        if tc in CLASSES:
            ours = netdf[(netdf["pair"] == "G1-vs-G1_no_service") & (netdf["seed"] == seed)
                         & (netdf["scope"] == key_scope) & (netdf["true_class"] == tc)].iloc[0]
            cmps = [("n_support", int(r["n_support"]), int(ours["support"]), "core"),
                    ("g1_correct", None, None, None)]
            a_sup = int(r["n_support"]); b_sup = int(ours["support"])
            ptc_checks.append({"seed": seed, "true_class": tc, "column": "n_support", "core": a_sup,
                               "ours": b_sup, "passed": bool(a_sup == b_sup)})
            # g1_correct = both_correct + only_G1_correct from our pair table
            pr_row = pairdf[(pairdf["pair"] == "G1-vs-G1_no_service") & (pairdf["seed"] == seed)
                            & (pairdf["scope"] == key_scope) & (pairdf["true_class"] == tc)].iloc[0]
            g1c = int(pr_row["both_correct"] + pr_row["only_A_correct"])
            nsc = int(pr_row["both_correct"] + pr_row["only_B_correct"])
            for col, ours_v in [("g1_correct", g1c), ("g1_no_service_correct", nsc)]:
                a = int(r[col]) if not pd.isna(r[col]) else None
                ptc_checks.append({"seed": seed, "true_class": tc, "column": col, "core": a,
                                   "ours": ours_v, "passed": bool(a is not None and abs(a - ours_v) <= 0)})
            # core net_correct_change = ns - g1 = -(net_A_minus_B)
            core_net = int(r["net_correct_change"]) if not pd.isna(r["net_correct_change"]) else None
            our_net = -int(ours["net_A_minus_B"])
            ptc_checks.append({"seed": seed, "true_class": tc, "column": "net_correct_change",
                               "core": core_net, "ours": our_net,
                               "passed": bool(core_net is not None and abs(core_net - our_net) <= 0)})
        elif tc in ("BruteForce_FTP-Patator", "BruteForce_SSH-Patator"):
            act_name = "FTP-Patator" if "FTP" in tc else "SSH-Patator"
            act = man_activity
            m = act == act_name
            y_sub = man_y[m]
            ours = {"support": int(m.sum())}
            for arm in ARMS:
                pr = pred[(arm, seed)][m]
                ours[f"{arm}_correct"] = int((pr == y_sub).sum())
            # core columns are g1_correct / g1_no_service_correct
            for col, arm in [("g1_correct", "G1"), ("g1_no_service_correct", "G1_no_service")]:
                a = int(r[col]) if not pd.isna(r[col]) else None
                b = ours[f"{arm}_correct"]
                ptc_checks.append({"seed": seed, "true_class": tc, "column": col, "core": a,
                                   "ours": b, "passed": bool(a is not None and abs(a - b) <= 0)})
            a_sup = int(r["n_support"])
            ptc_checks.append({"seed": seed, "true_class": tc, "column": "n_support", "core": a_sup,
                               "ours": ours["support"], "passed": bool(a_sup == ours["support"])})
            core_net = int(r["net_correct_change"]) if not pd.isna(r["net_correct_change"]) else None
            our_net = ours["G1_no_service_correct"] - ours["G1_correct"]
            ptc_checks.append({"seed": seed, "true_class": tc, "column": "net_correct_change",
                               "core": core_net, "ours": our_net,
                               "passed": bool(core_net is not None and abs(core_net - our_net) <= 0)})
        elif tc == "SUM_CHECK":
            core_sum = int(r["net_correct_change"])  # core convention: no_service - G1
            our_sum_g1_minus_ns = int(consdf[(consdf["pair"] == "G1-vs-G1_no_service") & (consdf["seed"] == seed)
                                             & (consdf["scope"] == key_scope)]["sum_net_class_changes"].iloc[0])
            our_sum = -our_sum_g1_minus_ns  # convert to core convention
            ptc_checks.append({"seed": seed, "true_class": tc, "column": "net_correct_change",
                               "core": core_sum, "ours_A_minus_B_negated": our_sum,
                               "ours_A_minus_B": our_sum_g1_minus_ns,
                               "passed": bool(core_sum == our_sum)})
    ptc_ok = all(c["passed"] for c in ptc_checks)

    # ---- three-way correctness patterns -----------------------------------------
    print("[g3-p2] three-way patterns (G1, G1_no_service, G1_no_graph) ...", flush=True)
    tw_rows = []
    for seed in SEEDS:
        for scope in SCOPES:
            sel = sel_scope(man_fold, scope)
            for cname in ALL_CLASSES:
                r = {"seed": int(seed), "scope": scope, "true_class": cname}
                r.update(three_way_counts(man_y[sel], pred[("G1", seed)][sel],
                                          pred[("G1_no_service", seed)][sel],
                                          pred[("G1_no_graph", seed)][sel], cname))
                tw_rows.append(r)
    twdf = pd.DataFrame(tw_rows)
    # seed-mean rows
    tw_mean = []
    for scope in SCOPES:
        for cname in ALL_CLASSES:
            sub = twdf[(twdf["scope"] == scope) & (twdf["true_class"] == cname)]
            r = {"seed": "mean", "scope": scope, "true_class": cname}
            for c in twdf.columns:
                if c not in ("seed", "scope", "true_class", "conservation_ok"):
                    r[c] = float(sub[c].mean())
            r["conservation_ok"] = True
            tw_mean.append(r)
    tw_full = pd.concat([twdf, pd.DataFrame(tw_mean)], ignore_index=True)
    tw_full.to_csv(out / "three_way_patterns.csv", index=False)
    tw_cons_ok = bool(twdf["conservation_ok"].all())

    # ---- sign repeat matrices and attack direction ------------------------------
    sign_rows = []
    for (arm_a, arm_b) in PAIRS:
        pair_label = f"{arm_a}-vs-{arm_b}"
        for cname in ALL_CLASSES:
            for scope in SCOPES:
                sub = pairdf[(pairdf["pair"] == pair_label) & (pairdf["true_class"] == cname)
                             & (pairdf["scope"] == scope)].sort_values("seed")
                net = sub["net_A_minus_B"].to_numpy(dtype=np.int64)
                sign_rows.append({
                    "pair": pair_label, "true_class": cname, "scope": scope,
                    "net_by_seed": {str(int(s)): int(v) for s, v in zip(sub["seed"], net)},
                    "n_seeds": int(len(net)),
                    "n_A_favored": int((net > 0).sum()), "n_B_favored": int((net < 0).sum()),
                    "n_tie": int((net == 0).sum()),
                    "all_seeds_have_both_directions": bool(
                        ((sub["only_A_correct"] > 0) & (sub["only_B_correct"] > 0)).all()),
                    "n_seeds_with_both_directions": int(
                        ((sub["only_A_correct"] > 0) & (sub["only_B_correct"] > 0)).sum()),
                })
    signdf = pd.DataFrame(sign_rows)
    signdf.to_csv(out / "sign_repeat_matrix_by_pair.csv", index=False)

    attack_rows = []
    for (arm_a, arm_b) in PAIRS:
        pair_label = f"{arm_a}-vs-{arm_b}"
        for seed in SEEDS:
            for fold in FOLDS:
                r = pairdf[(pairdf["pair"] == pair_label) & (pairdf["seed"] == seed)
                           & (pairdf["scope"] == fold) & (pairdf["true_class"] == "ALL_ATTACK")].iloc[0]
                attack_rows.append({"pair": pair_label, "seed": int(seed), "fold": fold,
                                    "only_A_correct_attack": int(r["only_A_correct"]),
                                    "only_B_correct_attack": int(r["only_B_correct"]),
                                    "net_attack_A_minus_B": int(r["net_A_minus_B"]),
                                    "both_wrong": int(r["both_wrong"]),
                                    "favored_arm": arm_a if r["net_A_minus_B"] > 0 else arm_b})
    pd.DataFrame(attack_rows).to_csv(out / "attack_direction_by_pair.csv", index=False)

    # ---- window contribution / concentration ------------------------------------
    print("[g3-p2] window-level analysis ...", flush=True)
    win_rows = []
    for seed in SEEDS:
        dfw = pd.DataFrame({"fold": man_fold, "window_key": man_window, "avail_window": man_avail,
                            "y": man_y, "G1": pred[("G1", seed)],
                            "G1_no_service": pred[("G1_no_service", seed)],
                            "G1_no_graph": pred[("G1_no_graph", seed)]})
        for (fold, wk, aw), g in dfw.groupby(["fold", "window_key", "avail_window"], sort=True):
            y_w = g["y"].to_numpy()
            row: Dict[str, Any] = {"seed": int(seed), "fold": fold, "window_key": wk, "avail_window": aw,
                                   "n": int(len(g)), "n_attack": int((y_w != 0).sum()),
                                   "n_normal": int((y_w == 0).sum())}
            for cname in CLASSES:
                row[f"n_{cname}"] = int((y_w == CLASSES.index(cname)).sum())
            for (arm_a, arm_b) in PAIRS:
                tag = f"{arm_a}_vs_{arm_b}"
                cb = breakdown(y_w, g[arm_a].to_numpy(dtype=np.int64), g[arm_b].to_numpy(dtype=np.int64),
                               "ALL_CLASSES")
                row[f"{tag}_only_A"] = cb["only_A_correct"]
                row[f"{tag}_only_B"] = cb["only_B_correct"]
                row[f"{tag}_net"] = cb["net_A_minus_B"]
                row[f"{tag}_both_wrong"] = cb["both_wrong"]
            tw = three_way_counts(y_w, g["G1"].to_numpy(dtype=np.int64),
                                  g["G1_no_service"].to_numpy(dtype=np.int64),
                                  g["G1_no_graph"].to_numpy(dtype=np.int64), "ALL_CLASSES")
            for k in ["all3_correct", "only_G1", "only_no_service", "only_no_graph",
                      "G1_no_service_only", "G1_no_graph_only", "no_service_no_graph_only", "none_correct"]:
                row[f"threeway_{k}"] = tw[k]
            # normal-only and attack-only net for every pair
            for (arm_a, arm_b) in PAIRS:
                tag = f"{arm_a}_vs_{arm_b}"
                for cfilter, suffix in [("ALL_ATTACK", "attack"), ("Normal", "normal")]:
                    cb = breakdown(y_w, g[arm_a].to_numpy(dtype=np.int64),
                                   g[arm_b].to_numpy(dtype=np.int64), cfilter)
                    row[f"{tag}_net_{suffix}"] = cb["net_A_minus_B"]
                    row[f"{tag}_only_A_{suffix}"] = cb["only_A_correct"]
                    row[f"{tag}_only_B_{suffix}"] = cb["only_B_correct"]
            win_rows.append(row)
    windf = pd.DataFrame(win_rows)
    windf.to_csv(out / "window_contribution_phase2.csv", index=False)

    # concentration summaries per pair and seed
    conc: Dict[str, Any] = {}
    top_rows = []
    for (arm_a, arm_b) in PAIRS:
        pair_label = f"{arm_a}-vs-{arm_b}"
        tag = f"{arm_a}_vs_{arm_b}"
        conc[pair_label] = []
        for seed in SEEDS:
            w = windf[windf["seed"] == seed]
            net = w[f"{tag}_net"].to_numpy(dtype=np.int64)
            absnet = pd.Series(np.abs(net)).sort_values(ascending=False)
            tot = float(absnet.sum())
            pos_a = float(np.maximum(net, 0).sum())   # A gains
            neg_b = float(np.maximum(-net, 0).sum())  # B gains
            entry = {
                "seed": int(seed), "n_windows": int(len(w)),
                "n_windows_A_favored": int((net > 0).sum()),
                "n_windows_B_favored": int((net < 0).sum()),
                "n_windows_tie": int((net == 0).sum()),
                "sum_abs_net": tot,
                "A_gain_total": pos_a, "B_gain_total": neg_b,
                "top1_share_abs_net": float(absnet.iloc[0] / tot) if tot else None,
                "top3_share_abs_net": float(absnet.iloc[:3].sum() / tot) if tot else None,
                "top10_share_abs_net": float(absnet.iloc[:10].sum() / tot) if tot else None,
                "top1_share_B_gain": float(w.sort_values(f"{tag}_only_B", ascending=False)[f"{tag}_only_B"].iloc[0]
                                           / max(int(w[f"{tag}_only_B"].sum()), 1)),
                "top1_share_A_gain": float(w.sort_values(f"{tag}_only_A", ascending=False)[f"{tag}_only_A"].iloc[0]
                                           / max(int(w[f"{tag}_only_A"].sum()), 1)),
            }
            conc[pair_label].append(entry)
            w2 = w.copy()
            w2["abs_net"] = np.abs(net)
            for _, r in w2.sort_values("abs_net", ascending=False).head(5).iterrows():
                top_rows.append({
                    "pair": pair_label, "seed": int(seed), "fold": r["fold"],
                    "window_key": r["window_key"], "n": int(r["n"]), "n_attack": int(r["n_attack"]),
                    "n_normal": int(r["n_normal"]),
                    "only_A": int(r[f"{tag}_only_A"]), "only_B": int(r[f"{tag}_only_B"]),
                    "net_A_minus_B": int(r[f"{tag}_net"]),
                    "net_attack": int(r[f"{tag}_net_attack"]),
                    "net_normal": int(r[f"{tag}_net_normal"]),
                    "threeway_only_G1": int(r["threeway_only_G1"]),
                    "threeway_only_no_service": int(r["threeway_only_no_service"]),
                    "threeway_only_no_graph": int(r["threeway_only_no_graph"]),
                    "threeway_none_correct": int(r["threeway_none_correct"]),
                })
        # same-window sign agreement across all 3 seeds
        piv = windf.pivot_table(index=["fold", "window_key"], columns="seed", values=f"{tag}_net", aggfunc="sum").dropna()
        vals = piv[[42, 2027, 3407]].to_numpy(dtype=float)
        nz = (vals != 0).sum(axis=1)
        all_same = (nz == 3) & ((np.all(vals > 0, axis=1)) | (np.all(vals < 0, axis=1)))
        all_a = np.all(vals > 0, axis=1)
        all_b = np.all(vals < 0, axis=1)
        tot_abs = float(np.abs(vals).sum())
        conc[pair_label + "_same_window_sign_agreement"] = {
            "n_windows": int(len(piv)),
            "n_all_three_same_sign_nonzero": int(all_same.sum()),
            "share_abs_net_all_three_same_sign": float(np.abs(vals[all_same]).sum() / tot_abs) if tot_abs else None,
            "n_all_three_A_favored": int(all_a.sum()),
            "share_abs_net_all_three_A_favored": float(np.abs(vals[all_a]).sum() / tot_abs) if tot_abs else None,
            "n_all_three_B_favored": int(all_b.sum()),
            "share_abs_net_all_three_B_favored": float(np.abs(vals[all_b]).sum() / tot_abs) if tot_abs else None,
        }
    write_json(out / "window_concentration_phase2.json", conc)
    pd.DataFrame(top_rows).to_csv(out / "top_windows_phase2.csv", index=False)

    # core window_concentration cross-check for primary pair
    core_wc = pd.read_csv(RUN / "m4b_no_service_window_concentration.csv")
    wc_checks = []
    primary_conc = conc["G1-vs-G1_no_service"]
    for seed in SEEDS:
        w = windf[windf["seed"] == seed]
        # core net = ns - g1 = -net_A_minus_B; positive gain = B gains
        core_net = -w["G1_vs_G1_no_service_net"].to_numpy(dtype=np.int64)
        pos_gain = np.maximum(core_net, 0)
        neg_loss = np.minimum(core_net, 0)
        order = np.argsort(-pos_gain)
        pos_total = float(pos_gain.sum())
        calc = {
            "n_windows": int(len(w)),
            "n_windows_positive_gain": int((core_net > 0).sum()),
            "n_windows_negative_gain": int((core_net < 0).sum()),
            "total_net_change": int(core_net.sum()),
            "positive_gain_total": int(pos_gain.sum()),
            "negative_loss_total": int(neg_loss.sum()),
            "top1_share_of_positive_gain": float(pos_gain[order[0]] / pos_total) if pos_total else None,
            "top5_share_of_positive_gain": float(pos_gain[order[:5]].sum() / pos_total) if pos_total else None,
            "top10_share_of_positive_gain": float(pos_gain[order[:10]].sum() / pos_total) if pos_total else None,
            "top20_share_of_positive_gain": float(pos_gain[order[:20]].sum() / pos_total) if pos_total else None,
        }
        for key, val in calc.items():
            rows = core_wc[(core_wc["seed"].astype(str) == str(seed)) & (core_wc["summary"] == key)]
            if len(rows) != 1:
                wc_checks.append({"seed": seed, "summary": key, "core": "missing", "ours": val, "passed": False})
                continue
            a = rows.iloc[0]["value"]
            if key.startswith("top") and key.endswith("share_of_positive_gain"):
                ok = abs(float(a) - float(val)) <= 1e-9
            else:
                ok = int(round(float(a))) == int(val)
            wc_checks.append({"seed": seed, "summary": key, "core": float(a), "ours": float(val),
                              "passed": bool(ok)})
        # top windows: compare core top_window rows (value = ns - g1) by key
        core_top = core_wc[(core_wc["seed"].astype(str) == str(seed)) & (core_wc["summary"] == "top_window")]
        w_by_key = w.set_index("window_key")
        for i, (_, cr) in enumerate(core_top.iterrows()):
            wk = str(cr["window_key"])
            if wk not in w_by_key.index:
                wc_checks.append({"seed": seed, "summary": f"top_window[{i}]", "core": wk,
                                  "ours": None, "passed": False})
                continue
            orow = w_by_key.loc[wk]
            # g1_correct = subsets where G1 correct; ns_correct = subsets where G1_no_service correct
            g1_correct = int(orow["threeway_all3_correct"] + orow["threeway_only_G1"]
                             + orow["threeway_G1_no_service_only"] + orow["threeway_G1_no_graph_only"])
            ns_correct = int(orow["threeway_all3_correct"] + orow["threeway_only_no_service"]
                             + orow["threeway_G1_no_service_only"] + orow["threeway_no_service_no_graph_only"])
            gain = int(orow["G1_vs_G1_no_service_net"]) * -1
            ok = bool(int(cr["n"]) == int(orow["n"])
                      and int(cr["g1_correct"]) == g1_correct
                      and int(cr["ns_correct"]) == ns_correct
                      and abs(float(cr["value"]) - float(gain)) <= 1e-9)
            wc_checks.append({"seed": seed, "summary": f"top_window[{i}]", "core": wk,
                              "core_g1": int(cr["g1_correct"]), "our_g1": g1_correct,
                              "core_ns": int(cr["ns_correct"]), "our_ns": ns_correct,
                              "core_value": float(cr["value"]), "our_gain": gain, "passed": ok})
    wc_ok = all(c["passed"] for c in wc_checks)

    # ---- highlights: FTP/SSH, 2027/A FTP, 3407/B DoS->Scan ----------------------
    print("[g3-p2] highlights: FTP/SSH, 2027/A FTP, 3407/B DoS->Scan ...", flush=True)
    hl_rows = []
    for armi, arm in enumerate(ARMS):
        for seed in SEEDS:
            for fold in FOLDS:
                sel = man_fold == fold
                y = man_y[sel]; pr = pred[(arm, seed)][sel]; act = man_activity[sel]
                # DoS
                m_dos = y == CLASSES.index("DoS/DDoS")
                if m_dos.any():
                    p_dos = pr[m_dos]
                    hl_rows.append({
                        "highlight": f"{fold}_DoS", "arm": arm, "seed": int(seed), "support": int(m_dos.sum()),
                        "correct_count": int((p_dos == CLASSES.index("DoS/DDoS")).sum()),
                        "recall": float((p_dos == CLASSES.index("DoS/DDoS")).mean()),
                        "to_normal": int((p_dos == 0).sum()),
                        "to_scan": int((p_dos == CLASSES.index("Scan")).sum()),
                        "to_bruteforce": int((p_dos == CLASSES.index("BruteForce")).sum()),
                        "to_dos": int((p_dos == CLASSES.index("DoS/DDoS")).sum()),
                    })
                for act_name, tag in [("FTP-Patator", "FTP"), ("SSH-Patator", "SSH")]:
                    m_act = act == act_name
                    if m_act.any():
                        hl_rows.append({
                            "highlight": f"{fold}_{tag}", "arm": arm, "seed": int(seed),
                            "support": int(m_act.sum()),
                            "correct_count": int((pr[m_act] == y[m_act]).sum()),
                            "recall": float((pr[m_act] == y[m_act]).mean()),
                            "to_normal": int((pr[m_act] == 0).sum()),
                        })
    hldf = pd.DataFrame(hl_rows)
    hldf.to_csv(out / "highlights_phase2.csv", index=False)
    # verify against core highlights
    core_hl = pd.read_csv(RUN / "m4b_no_service_highlights.csv")
    hl_checks = []
    for _, r in core_hl.iterrows():
        tag = str(r["highlight"])
        fold, kind = tag.split("_", 1)
        sub = hldf[(hldf["highlight"] == tag) & (hldf["arm"] == r["arm"]) & (hldf["seed"] == int(r["seed"]))]
        if len(sub) != 1:
            hl_checks.append({"key": f"{tag}/{r['arm']}/{r['seed']}", "passed": False})
            continue
        o = sub.iloc[0]
        ok = bool(int(r["support"]) == int(o["support"])
                  and int(r["correct_count"]) == int(o["correct_count"])
                  and abs(float(r["recall"]) - float(o["recall"])) <= 2e-6)
        if kind == "DoS":
            ok = ok and all(int(r[c]) == int(o[o_col]) for c, o_col in
                            [("to_normal_count", "to_normal"), ("to_scan_count", "to_scan"),
                             ("to_bruteforce_count", "to_bruteforce"), ("to_DOS_count", "to_dos")])
        hl_checks.append({"key": f"{tag}/{r['arm']}/{r['seed']}", "passed": ok})
    hl_ok = all(c["passed"] for c in hl_checks)

    # pairwise transitions for key subgroups
    subgroup_rows = []
    subgroups = [
        ("2027/A FTP", 2027, "fold_a", "activity:FTP-Patator"),
        ("3407/B DoS", 3407, "fold_b", "class:DoS/DDoS"),
        ("42/B SSH", 42, "fold_b", "activity:SSH-Patator"),
        ("2027/B SSH", 2027, "fold_b", "activity:SSH-Patator"),
        ("3407/B SSH", 3407, "fold_b", "activity:SSH-Patator"),
        ("42/B DoS", 42, "fold_b", "class:DoS/DDoS"),
        ("2027/A DoS", 2027, "fold_a", "class:DoS/DDoS"),
        ("3407/B DoS->Scan", 3407, "fold_b", "class:DoS/DDoS"),
    ]
    for label, seed, fold, filt in subgroups:
        sel = man_fold == fold
        kind, val = filt.split(":", 1)
        if kind == "activity":
            m = sel & (man_activity == val)
        else:
            m = sel & (man_y == CLASSES.index(val))
        y_sub = man_y[m]
        row: Dict[str, Any] = {"subgroup": label, "seed": int(seed), "fold": fold, "n": int(m.sum())}
        for arm in ARMS:
            pr = pred[(arm, seed)][m]
            row[f"{arm}_correct"] = int((pr == y_sub).sum())
            row[f"{arm}_recall"] = float((pr == y_sub).mean())
        for (arm_a, arm_b) in PAIRS:
            cb = breakdown(y_sub, pred[(arm_a, seed)][m], pred[(arm_b, seed)][m], "ALL_CLASSES")
            row[f"{arm_a}_vs_{arm_b}_only_A"] = cb["only_A_correct"]
            row[f"{arm_a}_vs_{arm_b}_only_B"] = cb["only_B_correct"]
            row[f"{arm_a}_vs_{arm_b}_both"] = cb["both_correct"]
            row[f"{arm_a}_vs_{arm_b}_both_wrong"] = cb["both_wrong"]
        # DoS->Scan counts when DoS class
        if kind == "class" and val == "DoS/DDoS":
            for arm in ARMS:
                pr = pred[(arm, seed)][m]
                row[f"{arm}_to_scan"] = int((pr == CLASSES.index("Scan")).sum())
                row[f"{arm}_to_bruteforce"] = int((pr == CLASSES.index("BruteForce")).sum())
                row[f"{arm}_to_normal"] = int((pr == 0).sum())
        subgroup_rows.append(row)
    pd.DataFrame(subgroup_rows).to_csv(out / "highlights_subgroups_phase2.csv", index=False)

    # per-fold min recall + zero-recall stability
    min_rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for fold in FOLDS:
                r = metrics[(arm, seed, fold)]
                sup_classes = [c for c in CLASSES if r[f"support_{c}"] > 0]
                mn = min(((r[f"recall_{c}"], c) for c in sup_classes))
                min_rows.append({"arm": arm, "seed": int(seed), "fold": fold, "min_recall": mn[0],
                                 "min_recall_class": mn[1],
                                 "n_classes_supported": len(sup_classes),
                                 "zero_recall_supported": bool(mn[0] == 0.0)})
    mindf = pd.DataFrame(min_rows)
    mindf.to_csv(out / "per_fold_min_recall_phase2.csv", index=False)

    # ---- ROC diagnostics ---------------------------------------------------------
    # Core `m4b_no_service_roc_diagnostics.csv` uses a quantile-threshold convention:
    #   thr = quantile(score[normal], 1-cap); recall = mean(score[attack] > thr)
    # with score = 1 - p_Normal.  The 120A reference (results/audit_120/roc.csv) uses a
    # tie-preserving empirical ROC:
    #   cut = sorted(p_Normal[normal])[floor(n_normal*cap)]
    #   actual_fpr = P(p_Normal[normal] < cut); attack_recall = P(p_Normal[attack] < cut)
    # They are different estimators and can differ by ~1e-4 on some cells.  For G3 we
    # recompute the 120A convention for ALL THREE arms so G1/no_graph are exactly
    # comparable with 120A and G1_no_service is measured the same way; we also report
    # the core quantile table separately and quantify the difference explicitly.
    print("[g3-p2] ROC diagnostics (120A tie-preserving convention for all 3 arms) ...", flush=True)
    roc_rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for fold in FOLDS:
                sel = man_fold == fold
                y = man_y[sel]
                pn = arms[arm][seed]["p_Normal"].to_numpy(dtype=np.float64)[sel]
                neg = np.sort(pn[y == 0])
                pos = np.sort(pn[y != 0])
                for cap in (0.001, 0.005, 0.01):
                    cut = neg[int(np.floor(len(neg) * cap))]
                    fp = float(np.searchsorted(neg, cut, side="left") / len(neg))
                    tp = float(np.searchsorted(pos, cut, side="left") / len(pos))
                    roc_rows.append({"arm": arm, "seed": int(seed), "fold": fold, "cap": float(cap),
                                     "actual_fpr": fp, "attack_recall": tp, "attack_n": int(len(pos)),
                                     "cut_p_normal": float(cut),
                                     "source": "in-fold empirical ROC, 120A tie-preserving convention; dev diagnostic only"})
    roc = pd.DataFrame(roc_rows)
    roc.to_csv(out / "roc_120a_convention.csv", index=False)
    rocdf = roc.groupby(["arm", "fold", "cap"], as_index=False).agg(
        n_seeds=("seed", "nunique"), mean_attack_recall=("attack_recall", "mean"),
        min_attack_recall=("attack_recall", "min"), max_attack_recall=("attack_recall", "max"),
        mean_actual_fpr=("actual_fpr", "mean"))
    rocdf.to_csv(out / "roc_summary_phase2.csv", index=False)
    # verify our G1 / G1_no_graph rows exactly against audit_120/roc.csv
    roc120 = pd.read_csv(ROOT / ROC_120A_REL)
    roc_checks = []
    for _, r in roc120.iterrows():
        sub = roc[(roc["arm"] == r["model"]) & (roc["seed"] == int(r["seed"]))
                  & (roc["fold"] == r["fold"]) & (np.isclose(roc["cap"], float(r["cap"])))]
        if len(sub) != 1:
            roc_checks.append({"key": f"{r['model']}/{r['seed']}/{r['fold']}/{r['cap']}", "passed": False})
            continue
        o = sub.iloc[0]
        ok = bool(abs(float(o["attack_recall"]) - float(r["attack_recall"])) <= 2e-9)
        roc_checks.append({"key": f"{r['model']}/{r['seed']}/{r['fold']}/{r['cap']}",
                           "recomputed_attack_recall": float(o["attack_recall"]),
                           "audit120_attack_recall": float(r["attack_recall"]),
                           "recomputed_actual_fpr": float(o["actual_fpr"]),
                           "audit120_actual_fpr": float(r["actual_fpr"]),
                           "passed": ok})
    roc_120_ok = all(c["passed"] for c in roc_checks)
    # compare core quantile-based table against the 120A convention (documented difference)
    core_roc = pd.read_csv(RUN / "m4b_no_service_roc_diagnostics.csv")
    core_roc["seed"] = core_roc["seed"].astype(int)
    core_roc = core_roc.rename(columns={"normal_fpr_cap": "cap"})
    cmp = core_roc.merge(roc, on=["arm", "seed", "fold", "cap"], suffixes=("_core", "_120a"), how="outer", indicator=True)
    cmp["abs_diff_attack_recall"] = (cmp["attack_recall_core"] - cmp["attack_recall_120a"]).abs()
    # core table has no actual_fpr column (quantile threshold does not guarantee <= cap);
    # the 120A-convention actual_fpr is kept in the cells CSV for reference.
    diff_rows = cmp[cmp["abs_diff_attack_recall"] > 1e-9]
    roc_core_compare = {
        "core_source": "m4b_no_service_roc_diagnostics.csv (quantile threshold: score > quantile(score[normal], 1-cap))",
        "reference_source": "results/audit_120/roc.csv (tie-preserving empirical cut: p_Normal < sorted_normal[floor(n_normal*cap)])",
        "core_convention": "thr = quantile(1 - p_Normal[normal], 1-cap); attack_recall = mean((1-p_Normal)[attack] > thr)",
        "120a_convention": "cut = sorted(p_Normal[normal])[floor(n_normal*cap)]; actual_fpr = P(normal p_Normal < cut); attack_recall = P(attack p_Normal < cut)",
        "n_cells_compared": int(len(cmp)),
        "n_rows_differing_gt_1e-9": int(len(diff_rows)),
        "max_abs_diff_attack_recall": float(cmp["abs_diff_attack_recall"].max()),
        "core_actual_fpr_column_present": False,
        "note_actual_fpr": "core roc table has no actual_fpr column; the 120A-convention actual_fpr is in roc_120a_convention.csv",
        "diff_rows": diff_rows[["arm", "seed", "fold", "cap", "attack_recall_core", "attack_recall_120a",
                                 "actual_fpr", "abs_diff_attack_recall"]].to_dict(orient="records"),
        "conclusion": "The 6 prior roc_120a_recheck mismatches were a real estimator difference, not a naming error: "
                      "core's quantile-threshold table differs from the 120A tie-preserving ROC on 13/54 cells across all "
                      "three arms (of which 6/36 G1/no_graph cells exceeded the original 2e-6 tolerance; max |delta recall| "
                      "3.25e-4). G1 and G1_no_graph under the 120A convention reproduce audit_120/roc.csv exactly (36/36); "
                      "the G3 ROC table uses the 120A convention for all three arms. Core's table is left untouched and is "
                      "not wrong for its own definition.",
    }
    write_json(out / "roc_core_quantile_vs_120a.json", roc_core_compare)
    cmp.to_csv(out / "roc_core_quantile_vs_120a_cells.csv", index=False)
    # per-seed direction vs G1_no_service and G1 vs no_graph (120A convention)
    roc_dir = []
    for fold in FOLDS:
        for cap in sorted(roc["cap"].unique()):
            for a, b in [("G1", "G1_no_service"), ("G1_no_graph", "G1_no_service"),
                         ("G1", "G1_no_graph")]:
                ga = roc[(roc["arm"] == a) & (roc["fold"] == fold) & (np.isclose(roc["cap"], cap))].sort_values("seed")
                gb = roc[(roc["arm"] == b) & (roc["fold"] == fold) & (np.isclose(roc["cap"], cap))].sort_values("seed")
                d = ga["attack_recall"].to_numpy() - gb["attack_recall"].to_numpy()
                roc_dir.append({"fold": fold, "cap": float(cap), "A": a, "B": b,
                                "mean_A": float(ga["attack_recall"].mean()),
                                "mean_B": float(gb["attack_recall"].mean()),
                                "delta_A_minus_B": {str(int(s)): float(v) for s, v in zip(ga["seed"], d)},
                                "n_A_led": int((d > 0).sum()), "n_B_led": int((d < 0).sum())})
    pd.DataFrame(roc_dir).to_csv(out / "roc_direction_by_fold_cap.csv", index=False)

    # ---- Phase 1 continuity: G1 vs G1_no_graph must equal Phase 1 independent table
    p1_comp = pd.read_csv(ROOT / PHASE1_COMP_REL)
    p1_idx = p1_comp.set_index(["seed", "scope", "true_class"])
    cont_checks = []
    for seed in SEEDS:
        for scope in SCOPES:
            for cname in ALL_CLASSES:
                p1_scope = SCOPE_TO_OURS[scope]
                key = (int(seed), p1_scope, cname)
                if key not in p1_idx.index:
                    cont_checks.append({"key": str(key), "column": "ROW", "passed": False})
                    continue
                o = p1_idx.loc[key]
                ours = pairdf[(pairdf["pair"] == "G1-vs-G1_no_graph") & (pairdf["seed"] == seed)
                              & (pairdf["scope"] == scope) & (pairdf["true_class"] == cname)]
                if len(ours) != 1:
                    cont_checks.append({"key": str(key), "column": "ROW2", "passed": False})
                    continue
                ours = ours.iloc[0]
                for c_p1, c_our in [("n_support", "n_support"), ("both_correct", "both_correct"),
                                    ("only_G1_correct", "only_A_correct"),
                                    ("only_G1_no_graph_correct", "only_B_correct"),
                                    ("both_wrong", "both_wrong"),
                                    ("net_correct_G1_minus_no_graph", "net_A_minus_B")]:
                    a, b = float(o[c_p1]), float(ours[c_our])
                    cont_checks.append({"key": str(key), "column": c_p1, "phase1": a, "phase2": b,
                                        "passed": bool(abs(a - b) <= 1e-9)})
    cont_ok = all(c["passed"] for c in cont_checks)

    # ---- save verification / summary --------------------------------------------
    verification = {
        "generated_at": now_iso(),
        "role": "G3 Phase 2 same-key error/complementarity analysis with G1_no_service; read-only on core 121 outputs; no training",
        "rows": {"per_seed": {str(s): int(N_RUN["per_seed_oof"]) for s in SEEDS},
                 "total": int(3 * N_RUN["per_seed_oof"]),
                 "fold_a": N_RUN["fold_a"], "fold_b": N_RUN["fold_b"]},
        "arms": ARMS, "pairs": [f"{a}-vs-{b}" for a, b in PAIRS],
        "identity_and_reuse": identity_checks, "identity_all_passed": identity_ok,
        "main_table_check": {"n_checks": len(main_checks),
                             "n_failed": int(sum(1 for c in main_checks if not c["passed"])),
                             "all_passed": main_ok},
        "paired_deltas_check": {"n_checks": len(delta_checks),
                                "n_failed": int(sum(1 for c in delta_checks if not c["passed"])),
                                "all_passed": delta_ok},
        "error_decomposition_check": {"n_checks": len(ed_checks),
                                      "n_failed": int(sum(1 for c in ed_checks if not c["passed"])),
                                      "all_passed": ed_ok,
                                      "note": "core error_decomposition tables cover 5 true classes only; ALL_ATTACK/ALL_CLASSES rows are supplied by this Phase 2 analysis"},
        "same_key_2x2_check": {"n_checks": len(sk_checks),
                               "n_failed": int(sum(1 for c in sk_checks if not c["passed"])),
                               "all_passed": sk_ok},
        "per_true_class_change_check": {"n_checks": len(ptc_checks),
                                        "n_failed": int(sum(1 for c in ptc_checks if not c["passed"])),
                                        "all_passed": ptc_ok},
        "window_concentration_check": {"n_checks": len(wc_checks),
                                       "n_failed": int(sum(1 for c in wc_checks if not c["passed"])),
                                       "all_passed": wc_ok},
        "highlights_check": {"n_checks": len(hl_checks),
                             "n_failed": int(sum(1 for c in hl_checks if not c["passed"])),
                             "all_passed": hl_ok},
        "roc_120a_recheck": {"n_checks": len(roc_checks),
                             "n_failed": int(sum(1 for c in roc_checks if not c["passed"])),
                             "all_passed": roc_120_ok,
                             "note": "our recomputed 120A tie-preserving ROC for G1 and G1_no_graph vs results/audit_120/roc.csv"},
        "roc_core_quantile_vs_120a": roc_core_compare,
        "net_class_conservation_all_pairs": net_cons_ok,
        "three_way_conservation": tw_cons_ok,
        "phase1_g1_vs_no_graph_continuity": {"n_checks": len(cont_checks),
                                             "n_failed": int(sum(1 for c in cont_checks if not c["passed"])),
                                             "all_passed": cont_ok},
        "caveats": [
            "All three arms are independently trained models; same-weight branch masking on G1 is in ../branch_mask_g1/ and is not mixed in.",
            "Deleting the service topology + message path also removes 4 service-relation GATConv modules (G1_no_service 47,653 registered params vs G1 91,109); the contrast is not equal-capacity and retains manual service history in the 99-dim flow input.",
            "only_X_correct counts are post-hoc complementarity counts, not achievable gate/fusion gains; no oracle upper bound is reported as a gain.",
            "Two-fold development set sharing sessions/hosts/services; validation labels participated in early stopping; no independent sealed test; no significance claim.",
            "ROC diagnostics are development-set empirical diagnostics using validation labels; not deployment thresholds.",
        ],
    }
    # include failure details if any
    def failed(items: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
        return [c for c in items if not c.get("passed", False)]
    verification["failures"] = {
        "main": failed(main_checks)[:10], "deltas": failed(delta_checks)[:10],
        "ed": failed(ed_checks)[:10], "sk": failed(sk_checks)[:10],
        "ptc": failed(ptc_checks)[:10], "wc": failed(wc_checks)[:10],
        "hl": failed(hl_checks)[:10], "roc": failed(roc_checks)[:10],
        "cont": failed(cont_checks)[:10],
    }
    write_json(out / "verification.json", verification)
    all_ok = bool(identity_ok and main_ok and delta_ok and ed_ok and sk_ok and ptc_ok and wc_ok and hl_ok
                  and roc_120_ok and net_cons_ok and tw_cons_ok and cont_ok)
    if not all_ok:
        # still write findings but make failure loud
        print("[g3-p2] WARNING: some verification checks failed; see verification.json failures", flush=True)

    # ---- derived phase-2 summary numbers for findings/recommendation -----------
    summary: Dict[str, Any] = {
        "generated_at": now_iso(),
        "all_verification_passed": all_ok,
        "contrast_deltas": {},
        "sign_repeat": {},
        "three_way_pooled": {},
    }
    for (arm_a, arm_b) in PAIRS:
        label = f"{arm_a}-vs-{arm_b}"
        d: Dict[str, Any] = {}
        for metric in ["accuracy", "macro_f1_fixed5", "anomaly_recall", "normal_fp_rate",
                       "type_confusion_rate", "attack_to_normal_rate"]:
            vals = [metrics[(arm_a, seed, "per_seed_oof")][metric] - metrics[(arm_b, seed, "per_seed_oof")][metric]
                    for seed in SEEDS]
            d[metric] = {"by_seed": {str(s): float(v) for s, v in zip(SEEDS, vals)},
                         "mean": float(np.mean(vals)),
                         "n_positive": int((np.array(vals) > 0).sum()),
                         "n_negative": int((np.array(vals) < 0).sum())}
        summary["contrast_deltas"][label] = d
    for (arm_a, arm_b) in PAIRS:
        label = f"{arm_a}-vs-{arm_b}"
        s = signdf[(signdf["pair"] == label) & (signdf["scope"] == "per_seed_oof")]
        summary["sign_repeat"][label] = {
            r["true_class"]: {"net_by_seed": r["net_by_seed"], "n_A_favored": int(r["n_A_favored"]),
                              "n_B_favored": int(r["n_B_favored"]),
                              "all_seeds_have_both_directions": bool(r["all_seeds_have_both_directions"])}
            for _, r in s.iterrows()}
    for cname in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
        sub = tw_full[(tw_full["true_class"] == cname) & (tw_full["scope"] == "per_seed_oof")
                      & (tw_full["seed"].astype(str).isin([str(x) for x in SEEDS]))]
        summary["three_way_pooled"][cname] = {
            "n_support": int(sub["n_support"].sum()),
            "all3_correct": int(sub["all3_correct"].sum()),
            "only_G1": int(sub["only_G1"].sum()),
            "only_no_service": int(sub["only_no_service"].sum()),
            "only_no_graph": int(sub["only_no_graph"].sum()),
            "G1_no_service_only": int(sub["G1_no_service_only"].sum()),
            "G1_no_graph_only": int(sub["G1_no_graph_only"].sum()),
            "no_service_no_graph_only": int(sub["no_service_no_graph_only"].sum()),
            "none_correct": int(sub["none_correct"].sum()),
            "flow_rescue_when_G1_wrong": int(sub["flow_rescue_when_G1_wrong"].sum()),
            "no_service_rescue_when_G1_wrong": int(sub["no_service_rescue_when_G1_wrong"].sum()),
            "G1_rescue_when_flow_wrong": int(sub["G1_rescue_when_flow_wrong"].sum()),
        }
    write_json(out / "summary.json", summary)

    # ---- findings.md -------------------------------------------------------------
    md: List[str] = []
    md.append("# G3 Phase 2 — same-key evidence with G1_no_service (independent models)\n")
    md.append(f"Generated {now_iso()} by `{Path(__file__).name}`. Source: frozen 121 run `{RUN_REL}`; 2,112,576 OOF rows "
              "(704,192 unique flows per seed). **All three arms are independently trained models; no training was run here.**\n")
    md.append("## Verification\n")
    md.append(f"- Identity/reuse: G1 replay vs 120B + original M4-B, G1_no_graph vs 120B, G1_no_service OOF vs per-run: **{identity_ok}**.")
    md.append(f"- Core main table: {len(main_checks)} checks, {sum(1 for c in main_checks if not c['passed'])} failed; "
              f"paired deltas: {len(delta_checks)} checks, {sum(1 for c in delta_checks if not c['passed'])} failed; "
              f"error decomposition: {len(ed_checks)} checks, {sum(1 for c in ed_checks if not c['passed'])} failed; "
              f"same_key_2x2: {len(sk_checks)} checks, {sum(1 for c in sk_checks if not c['passed'])} failed; "
              f"per_true_class_change: {len(ptc_checks)} checks, {sum(1 for c in ptc_checks if not c['passed'])} failed.")
    md.append(f"- Window concentration: {len(wc_checks)} checks, {sum(1 for c in wc_checks if not c['passed'])} failed; "
              f"highlights: {len(hl_checks)} checks, {sum(1 for c in hl_checks if not c['passed'])} failed; "
              f"120A ROC recheck: {len(roc_checks)} checks, {sum(1 for c in roc_checks if not c['passed'])} failed.")
    md.append(f"- Net class-change conservation (all 3 pairs): **{net_cons_ok}**; three-way subset conservation: **{tw_cons_ok}**; "
              f"Phase 1 G1-vs-G1_no_graph continuity: **{cont_ok}**.")
    md.append("\nNote: the core `error_decomposition` / `same_key_2x2` tables cover the 5 true classes only (9 blank aggregate rows); "
              "this Phase 2 analysis adds ALL_ATTACK / ALL_CLASSES and the auxiliary contrast G1_no_service vs G1_no_graph.\n")
    md.append("### Prior checker mismatches (resolved; core outputs untouched)\n")
    md.append("1. **error_decomposition 45/945**: the 45 were `m4b_no_service_error_decomposition.csv` attack-only split columns "
              "(`both_miss`, `only_g1_miss`, `only_g1_no_service_miss`, `both_wrong_type`) written as NaN on Normal-truth rows; "
              "the checker compared NaN with our 0.0. Those cells are structurally N/A, not a data disagreement; the checker now "
              "skips core NaN via `pd.isna`. All remaining cells match exactly. The 120B-convention table had no mismatches.")
    md.append("2. **per_true_class_change 3/87**: only the three `SUM_CHECK` rows differed, because core's `net_correct_change` is "
              "`G1_no_service − G1` while our `sum_net_class_changes` is `G1 − G1_no_service`; the per-class rows were already "
              "aligned with the same sign conversion. The checker now negates the SUM_CHECK comparison (core sum = −our sum); "
              "the underlying counts and the conservation flag were correct.")
    md.append("3. **roc_120a_recheck 6/36 (real estimator difference, documented)**: core `m4b_no_service_roc_diagnostics.csv` "
              "uses a quantile threshold (`thr = quantile(1−p_Normal[normal], 1−cap)`, `recall = mean((1−p_Normal)[attack] > thr)`), "
              "whereas 120A `audit_120/roc.csv` uses tie-preserving empirical cuts "
              "(`cut = sorted(p_Normal[normal])[floor(n_normal*cap)]`, `actual_fpr/recall = P(p_Normal < cut)`). "
              "The two estimators differ on 13/54 cells across all three arms (6/36 G1/no_graph cells exceeded the original 2e-6 tolerance; max |Δrecall| = 3.25e-4). To keep the G1/no_graph comparison with 120A exact, "
              "Phase 2 recomputes the 120A convention for **all three arms**; G1 and G1_no_graph then match `audit_120/roc.csv` "
              "on 36/36 rows exactly. The core quantile table is left unchanged and is not wrong for its own definition; "
              "cell-level differences are in `roc_core_quantile_vs_120a_cells.csv`.\n")
    md.append("## Headline contrast deltas (per-seed OOF; Δ = A − B)\n")
    md.append("| contrast | metric | mean Δ | per-seed Δ (42 / 2027 / 3407) | Δ>0 seeds |")
    md.append("|---|---|---:|---|---|")
    for (arm_a, arm_b) in PAIRS:
        label = f"{arm_a}-vs-{arm_b}"
        for metric in ["accuracy", "macro_f1_fixed5", "anomaly_recall", "normal_fp_rate", "type_confusion_rate"]:
            d = summary["contrast_deltas"][label][metric]
            vals = " / ".join(f"{d['by_seed'][str(s)]:+.6f}" for s in SEEDS)
            md.append(f"| {label} | {metric} | {d['mean']:+.6f} | {vals} | {d['n_positive']}/3 |")
    md.append("\n(For `normal_fp_rate` and `type_confusion_rate` lower is better: positive Δ means A has more of that error.)\n")
    md.append("## Complementarity by true class (pooled over 3 seeds × 2 folds; independent models)\n")
    for (arm_a, arm_b) in PAIRS:
        label = f"{arm_a}-vs-{arm_b}"
        sub = pairdf[(pairdf["pair"] == label) & (pairdf["scope"].isin(FOLDS))]
        md.append(f"\n### {label}\n")
        md.append("| true class | only A correct | only B correct | net (A−B) | cells A-favored | cells B-favored | cells both directions |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for cname in ALL_CLASSES:
            s = sub[sub["true_class"] == cname]
            md.append(f"| {cname} | {int(s['only_A_correct'].sum())} | {int(s['only_B_correct'].sum())} | "
                      f"{int(s['net_A_minus_B'].sum()):+d} | {int((s['net_A_minus_B'] > 0).sum())}/6 | "
                      f"{int((s['net_A_minus_B'] < 0).sum())}/6 | "
                      f"{int(((s['only_A_correct'] > 0) & (s['only_B_correct'] > 0)).sum())}/6 |")
    md.append("\n## Three-way correctness (pooled 3 seeds, per-seed OOF)\n")
    md.append("| true class | n | all3 | only G1 | only no_service | only no_graph | G1+NS | G1+NG | NS+NG | none |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cname in ALL_CLASSES:
        r = summary["three_way_pooled"][cname]
        md.append(f"| {cname} | {r['n_support']} | {r['all3_correct']} | {r['only_G1']} | {r['only_no_service']} | "
                  f"{r['only_no_graph']} | {r['G1_no_service_only']} | {r['G1_no_graph_only']} | "
                  f"{r['no_service_no_graph_only']} | {r['none_correct']} |")
    md.append("\nG1+NS = both graph-based models right, flow wrong; G1+NG = full graph + flow right, host-only graph wrong; "
              "NS+NG = both reduced models right, full graph wrong. `only no_graph` = both graph models wrong, flow-only right.\n")
    md.append("## Net class changes per seed (per-seed OOF; Δ = B − A, i.e. removing service)\n")
    md.append("| seed | class | only G1 | only no_service | net (no_service − G1) | Δrecall (no_service − G1) |")
    md.append("|---|---|---:|---:|---:|---:|")
    for seed in SEEDS:
        sub = netdf[(netdf["pair"] == "G1-vs-G1_no_service") & (netdf["seed"] == seed)
                    & (netdf["scope"] == "per_seed_oof")]
        for _, r in sub.iterrows():
            if r["true_class"] == "Normal":
                continue
            md.append(f"| {seed} | {r['true_class']} | {r['only_A_correct']} | {r['only_B_correct']} | "
                      f"{-r['net_A_minus_B']:+d} | {r['recall_delta_A_minus_B'] * -1:+.6f} |")
        r = sub[sub["true_class"] == "Normal"].iloc[0]
        md.append(f"| {seed} | Normal | {r['only_A_correct']} | {r['only_B_correct']} | {-r['net_A_minus_B']:+d} | {-r['recall_delta_A_minus_B']:+.6f} |")
    md.append("\nConservation (Σ per-class net = accuracy Δ × n): "
              f"**{net_cons_ok}** across all pairs/seeds/scopes.\n")
    md.append("## Attack direction by seed × fold\n")
    md.append("| pair | seed | fold | only A correct (attack) | only B correct (attack) | net (A−B) | favored |")
    md.append("|---|---|---|---:|---:|---:|---|")
    for _, r in pd.DataFrame(attack_rows).iterrows():
        md.append(f"| {r['pair']} | {r['seed']} | {r['fold']} | {r['only_A_correct_attack']} | {r['only_B_correct_attack']} | "
                  f"{r['net_attack_A_minus_B']:+d} | {r['favored_arm']} |")
    md.append("\n## Window concentration\n")
    md.append("| pair | seed | windows | A-favored | B-favored | top1 share Σ|net| | top3 | top10 | top1 share B-gain | top1 share A-gain |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label in [f"{a}-vs-{b}" for a, b in PAIRS]:
        for r in conc[label]:
            md.append(f"| {label} | {r['seed']} | {r['n_windows']} | {r['n_windows_A_favored']} | {r['n_windows_B_favored']} | "
                      f"{r['top1_share_abs_net']:.3f} | {r['top3_share_abs_net']:.3f} | {r['top10_share_abs_net']:.3f} | "
                      f"{r['top1_share_B_gain']:.3f} | {r['top1_share_A_gain']:.3f} |")
    md.append("\nSame-window sign agreement across all 3 seeds:\n")
    md.append("| pair | windows all-3 same sign | share Σ|net| | all-3 A-favored | all-3 B-favored |")
    md.append("|---|---:|---:|---:|---:|")
    for label in [f"{a}-vs-{b}" for a, b in PAIRS]:
        c = conc[label + "_same_window_sign_agreement"]
        md.append(f"| {label} | {c['n_all_three_same_sign_nonzero']}/{c['n_windows']} | "
                  f"{c['share_abs_net_all_three_same_sign']:.3f} | {c['n_all_three_A_favored']} | {c['n_all_three_B_favored']} |")
    top = pd.read_csv(out / "top_windows_phase2.csv")
    md.append("\nTop |net| windows (per pair, top 3 per seed):\n")
    md.append("| pair | seed | fold | window | n | n_attack | only A | only B | net A−B |")
    md.append("|---|---|---|---|---:|---:|---:|---:|---:|")
    for label in [f"{a}-vs-{b}" for a, b in PAIRS]:
        for seed in SEEDS:
            for _, r in top[(top["pair"] == label) & (top["seed"] == seed)].head(3).iterrows():
                md.append(f"| {label} | {seed} | {r['fold']} | {r['window_key']} | {r['n']} | {r['n_attack']} | "
                          f"{r['only_A']} | {r['only_B']} | {r['net_A_minus_B']:+d} |")
    md.append("\n## Highlight folds / classes\n")
    md.append("| subgroup | n | G1 recall | no_service recall | no_graph recall | G1 vs NS only G1 / only NS | G1 vs NG only G1 / only NG |")
    md.append("|---|---:|---:|---:|---:|---|---|")
    hlsub = pd.read_csv(out / "highlights_subgroups_phase2.csv")
    for _, r in hlsub.iterrows():
        md.append(f"| {r['subgroup']} | {r['n']} | {r['G1_recall']:.4f} | {r['G1_no_service_recall']:.4f} | "
                  f"{r['G1_no_graph_recall']:.4f} | {r['G1_vs_G1_no_service_only_A']} / {r['G1_vs_G1_no_service_only_B']} | "
                  f"{r['G1_vs_G1_no_graph_only_A']} / {r['G1_vs_G1_no_graph_only_B']} |")
    md.append("\n### 3407/B DoS→Scan detailed (y = DoS/DDoS, fold_b, seed 3407)\n")
    r3407 = hlsub[hlsub["subgroup"] == "3407/B DoS"].iloc[0]
    md.append(f"- n = {int(r3407['n'])}; G1: correct {int(r3407['G1_correct'])}, →Scan {int(r3407['G1_to_scan'])}, "
              f"→BruteForce {int(r3407['G1_to_bruteforce'])}, →Normal {int(r3407['G1_to_normal'])}")
    md.append(f"- G1_no_service: correct {int(r3407['G1_no_service_correct'])}, →Scan {int(r3407['G1_no_service_to_scan'])}, "
              f"→BruteForce {int(r3407['G1_no_service_to_bruteforce'])}, →Normal {int(r3407['G1_no_service_to_normal'])}")
    md.append(f"- G1_no_graph: correct {int(r3407['G1_no_graph_correct'])}, →Scan {int(r3407['G1_no_graph_to_scan'])}, "
              f"→BruteForce {int(r3407['G1_no_graph_to_bruteforce'])}, →Normal {int(r3407['G1_no_graph_to_normal'])}\n")
    md.append("So removing the service path eliminates the 3407/B DoS→Scan confusion (37,669 → 1) but creates large "
              "DoS→BruteForce (49,777) and DoS→Normal (43,931) errors; DoS recall falls from 0.854 to 0.680.\n")
    md.append("### 2027/A FTP (y = FTP-Patator, fold_a, seed 2027)\n")
    rftp = hlsub[hlsub["subgroup"] == "2027/A FTP"].iloc[0]
    md.append(f"- n = {int(rftp['n'])}; correct G1 {int(rftp['G1_correct'])}, G1_no_service {int(rftp['G1_no_service_correct'])}, "
              f"G1_no_graph {int(rftp['G1_no_graph_correct'])}; recall {rftp['G1_recall']:.4f} / "
              f"{rftp['G1_no_service_recall']:.4f} / {rftp['G1_no_graph_recall']:.4f}.")
    md.append(f"- G1 vs no_service: only G1 {int(rftp['G1_vs_G1_no_service_only_A'])}, only no_service {int(rftp['G1_vs_G1_no_service_only_B'])}; "
              f"G1 vs no_graph: only G1 {int(rftp['G1_vs_G1_no_graph_only_A'])}, only no_graph {int(rftp['G1_vs_G1_no_graph_only_B'])}.\n")
    md.append("### B SSH recall by seed (fold_b)\n")
    for seed in SEEDS:
        r = hlsub[(hlsub["subgroup"] == f"{seed}/B SSH")].iloc[0] if len(hlsub[hlsub["subgroup"].str.startswith(f"{seed}/B SSH")]) else None
        if r is not None:
            md.append(f"- seed {seed}: G1 {r['G1_recall']:.4f}, G1_no_service {r['G1_no_service_recall']:.4f}, "
                      f"G1_no_graph {r['G1_no_graph_recall']:.4f} (n={int(r['n'])}).")
    md.append("\n## ROC diagnostics (development-set, validation labels; not deployment thresholds)\n")
    md.append("| fold | cap | G1 mean recall | G1_no_service mean recall | G1_no_graph mean recall | G1−NS per-seed | NG−NS per-seed |")
    md.append("|---|---:|---:|---:|---:|---|---|")
    roc_dir_df = pd.DataFrame(roc_dir)
    for fold in FOLDS:
        for cap in sorted(roc["cap"].unique()):
            g1 = rocdf[(rocdf["arm"] == "G1") & (rocdf["fold"] == fold) & (np.isclose(rocdf["cap"], cap))].iloc[0]
            ns = rocdf[(rocdf["arm"] == "G1_no_service") & (rocdf["fold"] == fold) & (np.isclose(rocdf["cap"], cap))].iloc[0]
            ng = rocdf[(rocdf["arm"] == "G1_no_graph") & (rocdf["fold"] == fold) & (np.isclose(rocdf["cap"], cap))].iloc[0]
            d1 = roc_dir_df[(roc_dir_df["fold"] == fold) & (np.isclose(roc_dir_df["cap"], cap))
                            & (roc_dir_df["A"] == "G1") & (roc_dir_df["B"] == "G1_no_service")].iloc[0]
            d2 = roc_dir_df[(roc_dir_df["fold"] == fold) & (np.isclose(roc_dir_df["cap"], cap))
                            & (roc_dir_df["A"] == "G1_no_graph") & (roc_dir_df["B"] == "G1_no_service")].iloc[0]
            fmt_delta = lambda dd: " / ".join(f"{k}:{v:+.4f}" for k, v in dd.items())
            md.append(f"| {fold} | {cap * 100:.1f}% | {g1['mean_attack_recall'] * 100:.2f}% | {ns['mean_attack_recall'] * 100:.2f}% | "
                      f"{ng['mean_attack_recall'] * 100:.2f}% | {fmt_delta(d1['delta_A_minus_B'])} | {fmt_delta(d2['delta_A_minus_B'])} |")
    md.append("\nROC direction detail in `roc_direction_by_fold_cap.csv`; our 120A-convention G1/no_graph rows reproduce "
              f"`results/audit_120/roc.csv` exactly: **{roc_120_ok}** (36/36 per-seed/fold/cap rows).\n")
    md.append("**Estimator note.** The core `m4b_no_service_roc_diagnostics.csv` uses a quantile-threshold rule "
              "(`thr = quantile(1-p_Normal[normal], 1-cap)`, `recall = mean((1-p_Normal)[attack] > thr)`), whereas 120A "
              "uses tie-preserving empirical cuts (`p_Normal < sorted_normal[floor(n_normal*cap)]`). The two estimators "
              f"differ on {roc_core_compare['n_rows_differing_gt_1e-9']}/{roc_core_compare['n_cells_compared']} cells "
              f"(max |Δ recall| = {roc_core_compare['max_abs_diff_attack_recall']:.2e}); the table above and the G3 "
              "evidence use the 120A convention for all three arms so G1/no_graph remain exactly comparable to 120A. "
              "Core outputs are untouched. See `roc_core_quantile_vs_120a.json` for the cell-level differences.\n")
    md.append("## Interpretation (evidence, not a gate result)\n")
    md.append("- **G1 vs G1_no_service (primary):** removing the service path lowers accuracy in 3/3 seeds, Macro-F1 in 3/3, "
              "raises normal FP in 3/3 and type confusion in 3/3; anomaly recall is mixed (no_service higher in 2 seeds, lower in 1). "
              "No_service improves specific class recalls (2027/A FTP 0.093→0.528; B SSH 2027 0.233→0.692 and 3407 0.065→0.305) "
              "and eliminates 3407/B DoS→Scan, but creates larger DoS→BruteForce/Normal errors. Net service-path effect is negative overall.")
    md.append("- **G1 vs G1_no_graph (reference, 120B):** G1 has lower normal FP and lower anomaly recall in all 3 seeds; "
              "Macro-F1 mean +0.018157 only seed 42 positive; G1_no_graph has higher accuracy in 2/3 seeds. "
              "Both error directions appear in 6/6 seed×fold cells; the attack net direction flips across folds/seeds and is window-concentrated.")
    md.append("- **G1_no_service vs G1_no_graph (auxiliary):** host-only graph messages do not substitute for flow-only; see table above for direction.")
    md.append("- **No oracle is an achievable gain.** only_X_correct counts are post-hoc; same-weight masking (Phase 1) shows "
              "removing the graph branch from trained G1 destroys normal-flow specificity (normal FP 16.26%), so a gate's achievable "
              "performance is unknown and must be tested as a separately trained, pre-registered model.")
    md.append("\nFull per-class, per-seed/fold, window, three-way and verification tables are in this directory; `summary.json` holds machine-readable aggregates.\n")
    md.append("## Files\n")
    md.append("- `error_decomposition_pairs.csv`, `sign_repeat_matrix_by_pair.csv`, `attack_direction_by_pair.csv`")
    md.append("- `three_way_patterns.csv`, `net_class_changes_by_pair.csv`, `net_class_conservation_by_pair.csv`")
    md.append("- `window_contribution_phase2.csv`, `window_concentration_phase2.json`, `top_windows_phase2.csv`")
    md.append("- `highlights_phase2.csv`, `highlights_subgroups_phase2.csv`, `per_fold_min_recall_phase2.csv`")
    md.append("- `metrics_by_arm_seed_scope.csv`, `metrics_mean_over_seeds.csv`, `roc_120a_convention.csv`, `roc_summary_phase2.csv`, `roc_direction_by_fold_cap.csv`, `roc_core_quantile_vs_120a.json`, `roc_core_quantile_vs_120a_cells.csv`")
    md.append("- `verification.json`, `summary.json`, `manifest.json`, `checksums.txt`")
    (out / "findings.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- manifest / checksums ----------------------------------------------------
    manifest = {
        "generated_at": now_iso(),
        "task": "docs/121 §5 G3 Phase 2 — same-key error/complementarity analysis with G1_no_service",
        "command": sys.argv,
        "script": {"path": str(Path(__file__).resolve().relative_to(ROOT)),
                   "sha256": sha256_file(Path(__file__).resolve())},
        "env": {"platform": platform.platform(), "python": sys.version.split()[0],
                "numpy": np.__version__, "pandas": pd.__version__, **git_info()},
        "run_dir": RUN_REL,
        "inputs": {
            "prepared_manifest": {"path": PREPARED_MANIFEST_REL, "sha256": sha256_file(ROOT / PREPARED_MANIFEST_REL)},
            "oof_predictions": input_hashes,
            "core_tables": {name: {"path": f"{RUN_REL}/{name}", "sha256": sha256_file(RUN / name)}
                            for name in ["m4b_no_service_main_table.csv", "m4b_no_service_paired_deltas.csv",
                                         "m4b_no_service_error_decomposition.csv",
                                         "m4b_no_service_error_decomposition_120b_convention.csv",
                                         "m4b_no_service_same_key_2x2.csv",
                                         "m4b_no_service_per_true_class_change.csv",
                                         "m4b_no_service_window_concentration.csv",
                                         "m4b_no_service_highlights.csv",
                                         "m4b_no_service_roc_diagnostics.csv"]},
            "roc_120a": {"path": ROC_120A_REL, "sha256": sha256_file(ROOT / ROC_120A_REL)},
            "phase1_independent": {"path": PHASE1_COMP_REL, "sha256": sha256_file(ROOT / PHASE1_COMP_REL)},
        },
        "outputs": {},
        "all_verification_passed": all_ok,
        "elapsed_s": round(time.time() - t0, 2),
    }
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name not in ("manifest.json", "checksums.txt"):
            manifest["outputs"][p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    write_json(out / "manifest.json", manifest)
    lines = [f"{m['sha256']}  {rel}" for rel, m in manifest["outputs"].items()]
    lines.append(f"{sha256_file(out / 'manifest.json')}  manifest.json")
    (out / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[g3-p2] done in {time.time() - t0:.1f}s; all_verification_passed={all_ok}; outputs in {out}", flush=True)
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
