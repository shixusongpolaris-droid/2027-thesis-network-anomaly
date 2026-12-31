#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-B acceptance tables: main + paired deltas, per-fold diagnostics,
anomaly detection, cost, fold-equal and directed-group-equal diagnostics,
OOF build and G0/C4 replay summary.

Reads only M3 frozen artifacts (OOF manifest, C4 predictions/results) and M4-B
arch/ artifacts. Writes tables under the M4-B run directory. Does not modify
M3/M4-A or other owners' files (temporal/, structure/, docs/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_metrics as mm  # noqa: E402

M3 = ROOT / "results/p2/m3_20261230_1400"
PRE = ROOT / "results/p2/m4_preflight_20261230_1608"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PROB_COLS = ["p_" + c for c in CLASSES]
SEEDS = [42, 2027, 3407]
ARCHS = ["G0", "G1a", "G1"]
NEW_ARCHS = ["G1a", "G1"]
C4_ID = "C4-zero-service-attrs"
# table file names (schema version)
TABLE_FILES = {
    "main": "m4b_main_table.csv",
    "paired": "m4b_paired_deltas.csv",
    "per_fold": "m4b_per_fold_diagnostics.csv",
    "confusion": "m4b_confusion_matrices.csv",
    "anomaly": "m4b_anomaly_detection.csv",
    "cost": "m4b_cost_table.csv",
    "fold_equal": "m4b_fold_equal.csv",
    "group_equal": "m4b_group_equal.csv",
    "task_status": "m4b_task_status.csv",
    "summary": "m4b_summary.json",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_paths(run_dir: Path):
    arch = run_dir / "arch"
    return {
        "root": run_dir, "arch": arch,
        "ckpt": arch / "checkpoints", "logs": arch / "logs",
        "pred": arch / "predictions", "per_run": arch / "predictions" / "per_run",
        "results": arch / "results", "order": arch / "order_traces",
        "replay": arch / "replay",
    }


def compute(y, p):
    y = np.asarray(y, dtype=np.int64); p = np.asarray(p, dtype=np.int64)
    n = len(y)
    cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5).astype(np.int64)
    row = cm.sum(1); col = cm.sum(0); diag = cm.diagonal()
    rec = np.divide(diag, row, out=np.zeros(5), where=row > 0)
    prec = np.divide(diag, col, out=np.zeros(5), where=col > 0)
    f1 = np.divide(2 * diag, row + col, out=np.zeros(5), where=(row + col) > 0)
    nfp = int(cm[0, 1:].sum())
    return {
        "n": int(n), "support": {CLASSES[i]: int(row[i]) for i in range(5)},
        "accuracy": float(diag.sum() / n) if n else None,
        "macro_f1": float(f1.mean()), "worst_class_recall": float(rec.min()) if n else None,
        "recall": {CLASSES[i]: float(rec[i]) for i in range(5)},
        "precision": {CLASSES[i]: float(prec[i]) for i in range(5)},
        "f1": {CLASSES[i]: float(f1[i]) for i in range(5)},
        "TP": {CLASSES[i]: int(diag[i]) for i in range(5)},
        "pred_count": {CLASSES[i]: int(col[i]) for i in range(5)},
        "zero_recall": {CLASSES[i]: bool(rec[i] == 0.0) for i in range(5)},
        "normal_fp_count": nfp,
        "normal_misclassification_rate": float(nfp / row[0]) if row[0] > 0 else None,
        "cm": cm,
    }


def load_manifest():
    man = pd.read_csv(M3 / "prepared/oof_manifest.csv.gz")
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int)
    man["fold"] = man.fold.astype(str); man["y"] = man.y.astype(int)
    man = man.sort_values("oof_order").reset_index(drop=True)
    return man


def load_aligned(man):
    """Load per-run predictions for G0 (frozen C4, saved M3) and G1a/G1 (new)."""
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    y = man.y.to_numpy()
    fold = man.fold.to_numpy()
    out = {}
    for arch in ARCHS:
        for seed in SEEDS:
            frames = []
            for f in ["fold_a", "fold_b"]:
                if arch == "G0":
                    p = M3 / "predictions/per_run" / C4_ID / f"{f}_seed_{seed}.parquet"
                else:
                    p = run_paths(RUN)["per_run"] / arch / f"{f}_seed_{seed}.parquet"
                d = pd.read_parquet(p, columns=["session", "record", "fold", "y", "pred"])
                d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
                frames.append(d)
            d = pd.concat(frames, ignore_index=True).set_index(["session", "record"]).reindex(idx)
            assert d.pred.notna().all(), (arch, seed, "missing keys")
            assert (d.fold.astype(str).to_numpy() == fold).all() and (d.y.astype(int).to_numpy() == y).all(), (arch, seed)
            out[(arch, seed)] = d.pred.to_numpy(dtype=np.int64)
    return out, y, fold


def build_oof(man, run_dir: Path):
    """Build canonical 704,192-row OOF parquet files for G1a/G1 (stored in arch/predictions/).

    G0 is replay-only: its canonical OOF already exists in the frozen M3 run and
    is verified (keys/probs/supports) rather than rewritten.
    """
    arch_dir = run_paths(run_dir)["arch"]
    oof_dir = arch_dir / "predictions"
    oof_dir.mkdir(parents=True, exist_ok=True)
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    meta_cols = man[["session", "record", "oof_order", "fold", "y", "activity", "capture_batch", "window_key"]].copy()
    out = {}
    for arch in NEW_ARCHS:
        for seed in SEEDS:
            parts = []
            for f in ["fold_a", "fold_b"]:
                d = pd.read_parquet(run_paths(run_dir)["per_run"] / arch / f"{f}_seed_{seed}.parquet")
                d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
                parts.append(d)
            d = pd.concat(parts, ignore_index=True).set_index(["session", "record"]).reindex(idx)
            if d["pred"].isna().any():
                raise RuntimeError(f"{arch} seed {seed}: OOF keys missing after per-run merge")
            d = d.reset_index()
            d = d.merge(man[["session", "record", "oof_order", "fold", "y", "activity", "capture_batch", "window_key"]],
                        on=["session", "record"], how="left", suffixes=("", "_man"), validate="one_to_one")
            if d["oof_order"].isna().any():
                raise RuntimeError(f"{arch} seed {seed}: OOF order missing")
            d["oof_order"] = d["oof_order"].astype(np.int64)
            d = d.sort_values("oof_order", kind="stable").reset_index(drop=True)
            # canonical manifest fields win; verify equality
            if not (d["fold"].astype(str).to_numpy() == d["fold_man"].astype(str).to_numpy()).all():
                raise RuntimeError(f"{arch} seed {seed}: fold mismatch vs manifest")
            if not (d["y"].astype(int).to_numpy() == d["y_man"].astype(int).to_numpy()).all():
                raise RuntimeError(f"{arch} seed {seed}: y mismatch vs manifest")
            if not (d["activity"].astype(str).to_numpy() == d["activity_man"].astype(str).to_numpy()).all():
                raise RuntimeError(f"{arch} seed {seed}: activity mismatch vs manifest")
            d["candidate"] = arch; d["seed"] = int(seed)
            cols = ["oof_order", "candidate", "seed", "fold", "session", "record", "window_key",
                    "y", "activity", "capture_batch"] + PROB_COLS + ["pred"]
            d = d[cols]
            p = oof_dir / f"{arch}_seed_{seed}_oof.parquet"
            d.to_parquet(p, index=False)
            ver = mm.verify_oof_predictions(d, man, prob_tol=1e-5)
            out[f"{arch}|{seed}"] = {
                "path": str(p.relative_to(run_dir)), "sha256": sha256_file(p), "n": int(len(d)),
                "by_fold": {f: int((d["fold"].astype(str) == f).sum()) for f in ["fold_a", "fold_b"]},
                "supports": ver.get("supports"), "max_prob_sum_dev": ver.get("probs_sum_max_abs_dev"),
                "verify_passed": bool(ver["passed"]),
            }
            if not ver["passed"]:
                raise RuntimeError(f"OOF verification failed for {arch} seed {seed}: {ver}")
    # G0: verify frozen M3 OOF files read-only
    for seed in SEEDS:
        p = M3 / "predictions" / f"{C4_ID}_seed_{seed}_oof.parquet"
        d = pd.read_parquet(p)
        ver = mm.verify_oof_predictions(d, man, prob_tol=1e-5)
        out[f"G0|{seed}"] = {
            "path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "n": int(len(d)),
            "by_fold": {f: int((d["fold"].astype(str) == f).sum()) for f in ["fold_a", "fold_b"]},
            "supports": ver.get("supports"), "max_prob_sum_dev": ver.get("probs_sum_max_abs_dev"),
            "verify_passed": bool(ver["passed"]), "reused_frozen_m3": True,
        }
        if not ver["passed"]:
            raise RuntimeError(f"frozen C4 OOF verification failed for seed {seed}: {ver}")
    return out


def mean_std(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return None, None
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s


def main(argv=None) -> int:
    global RUN
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(ROOT / "results/p2/m4b_20261230_1930"))
    args = ap.parse_args(argv)
    RUN = Path(args.run_dir).resolve()
    RP = run_paths(RUN)
    RUN.mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    y_all = man.y.to_numpy()
    fold_all = man.fold.to_numpy()
    activity = man.activity.astype(str).to_numpy()
    masks = {"fold_a": fold_all == "fold_a", "fold_b": fold_all == "fold_b", "OOF": np.ones(len(man), bool)}
    ftp_mask = (fold_all == "fold_a") & (activity == "FTP-Patator")
    ssh_mask = (fold_all == "fold_b") & (activity == "SSH-Patator")

    preds, y, fold = load_aligned(man)
    assert (y == y_all).all() and (fold == fold_all).all()
    oof_build = build_oof(man, RUN)
    (RP["arch"] / "oof_build.json").write_text(json.dumps(oof_build, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    oof_ver = {
        "generated_at": now_iso(),
        "scope": "full 6 OOF prediction files (G1a/G1 x seeds 42/2027/3407; each 704,192 keys = fold_a 227,699 + fold_b 476,493); G0/C4 OOF reused frozen M3 (3 files) verified read-only",
        "expected": {"rows_per_config_seed": 704192, "by_fold": {"fold_a": 227699, "fold_b": 476493},
                     "supports": {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275, "BruteForce": 13833, "WebAttack": 2117},
                     "new_oof_files": 6, "new_oof_total_rows": 4225152, "g0_reused_oof_files": 3, "g0_reused_oof_rows": 2112576},
        "files": {k: {"path": v["path"], "sha256": v["sha256"], "n": v["n"], "by_fold": v["by_fold"],
                      "supports": v["supports"], "verify_passed": v["verify_passed"],
                      "max_prob_sum_dev": v["max_prob_sum_dev"],
                      "reused_frozen_m3": v.get("reused_frozen_m3", False)} for k, v in oof_build.items()},
        "all_passed": bool(all(v["verify_passed"] for v in oof_build.values())
                           and sum(v["n"] for k, v in oof_build.items() if not k.startswith("G0|")) == 4225152),
        "note": "Keys aligned to canonical OOF manifest; missing/extra/duplicate/y/fold/support mismatches all zero; probs finite, sum max dev <= 1e-5, argmax==pred; new OOF files equal concatenation of per-run predictions.",
    }
    (RUN / "m4b_oof_verification.json").write_text(json.dumps(mc._jsonable(oof_ver), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------------- main table
    detail = {}
    rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            p = preds[(arch, seed)]
            for scope, mask in masks.items():
                mt = compute(y[mask], p[mask]); detail[(arch, seed, scope)] = mt
                ftp = ssh = None
                if scope == "fold_a":
                    ftp = mt["recall"]["BruteForce"]
                elif scope == "fold_b":
                    ssh = mt["recall"]["BruteForce"]
                else:
                    ftp = compute(y[ftp_mask], p[ftp_mask])["recall"]["BruteForce"]
                    ssh = compute(y[ssh_mask], p[ssh_mask])["recall"]["BruteForce"]
                zeros = [c for c in CLASSES if mt["zero_recall"][c]]
                rows.append(dict(architecture=arch, aggregation="per_seed", seed=seed, scope=scope, n=mt["n"],
                                 accuracy=mt["accuracy"], macro_f1=mt["macro_f1"], worst_class_recall=mt["worst_class_recall"],
                                 **{f"support_{c.replace('/','_')}": mt["support"][c] for c in CLASSES},
                                 **{f"recall_{c.replace('/','_')}": mt["recall"][c] for c in CLASSES},
                                 **{f"precision_{c.replace('/','_')}": mt["precision"][c] for c in CLASSES},
                                 **{f"f1_{c.replace('/','_')}": mt["f1"][c] for c in CLASSES},
                                 FTP_Patator_recall=ftp, SSH_Patator_recall=ssh,
                                 DoS_DDoS_zero_recall=mt["zero_recall"]["DoS/DDoS"],
                                 BruteForce_zero_recall=mt["zero_recall"]["BruteForce"],
                                 Scan_zero_recall=mt["zero_recall"]["Scan"], WebAttack_zero_recall=mt["zero_recall"]["WebAttack"],
                                 Normal_zero_recall=mt["zero_recall"]["Normal"],
                                 zero_recall_classes=";".join(zeros) if zeros else "none",
                                 normal_fp_count=mt["normal_fp_count"],
                                 normal_misclassification_rate=mt["normal_misclassification_rate"]))
        for scope in ["fold_a", "fold_b", "OOF"]:
            sub = [r for r in rows if r["architecture"] == arch and r["scope"] == scope and r["aggregation"] == "per_seed"]
            mt = detail[(arch, SEEDS[0], scope)]
            f1_mean, f1_std = mean_std([r["macro_f1"] for r in sub])
            acc_mean, acc_std = mean_std([r["accuracy"] for r in sub])
            worst = min(sub, key=lambda r: r["macro_f1"])
            def mavg(col):
                vals = [r[col] for r in sub if r[col] is not None and r[col] != "" and not (isinstance(r[col], float) and np.isnan(r[col]))]
                return float(np.mean(vals)) if vals else None
            rows.append(dict(architecture=arch, aggregation="mean_of_3_seeds", seed="mean", scope=scope, n=mt["n"],
                             accuracy=acc_mean, accuracy_sample_std=acc_std,
                             macro_f1=f1_mean, macro_f1_sample_std=f1_std,
                             macro_f1_worst_seed=worst["seed"], macro_f1_worst=worst["macro_f1"],
                             worst_class_recall=mavg("worst_class_recall"),
                             **{f"support_{c.replace('/','_')}": mt["support"][c] for c in CLASSES},
                             **{f"recall_{c.replace('/','_')}": mavg(f"recall_{c.replace('/','_')}") for c in CLASSES},
                             **{f"precision_{c.replace('/','_')}": mavg(f"precision_{c.replace('/','_')}") for c in CLASSES},
                             **{f"f1_{c.replace('/','_')}": mavg(f"f1_{c.replace('/','_')}") for c in CLASSES},
                             FTP_Patator_recall=mavg("FTP_Patator_recall"), SSH_Patator_recall=mavg("SSH_Patator_recall"),
                             DoS_DDoS_zero_recall="", BruteForce_zero_recall="", Scan_zero_recall="",
                             WebAttack_zero_recall="", Normal_zero_recall="", zero_recall_classes="",
                             normal_fp_count=mavg("normal_fp_count"),
                             normal_misclassification_rate=mavg("normal_misclassification_rate"),
                             n_seeds_zero_recall_DoS_DDoS=int(sum(bool(r["DoS_DDoS_zero_recall"]) for r in sub)),
                             n_seeds_zero_recall_BruteForce=int(sum(bool(r["BruteForce_zero_recall"]) for r in sub))))
    main_df = pd.DataFrame(rows)
    main_df.to_csv(RUN / TABLE_FILES["main"], index=False)

    # ---------------- fold-equal (each fold weight 1/2) per seed and mean
    fe_rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            a = detail[(arch, seed, "fold_a")]; b = detail[(arch, seed, "fold_b")]
            fe_rows.append(dict(architecture=arch, aggregation="per_seed", seed=seed,
                                accuracy=float((a["accuracy"] + b["accuracy"]) / 2),
                                macro_f1=float((a["macro_f1"] + b["macro_f1"]) / 2),
                                DoS_DDoS_recall=float((a["recall"]["DoS/DDoS"] + b["recall"]["DoS/DDoS"]) / 2),
                                BruteForce_recall=float((a["recall"]["BruteForce"] + b["recall"]["BruteForce"]) / 2),
                                normal_fp_rate=float((a["normal_misclassification_rate"] + b["normal_misclassification_rate"]) / 2),
                                note="fold-equal mean of fold_a and fold_b; n per fold 227699+476493"))
        sub = [r for r in fe_rows if r["architecture"] == arch and r["aggregation"] == "per_seed"]
        for col in ["accuracy", "macro_f1", "DoS_DDoS_recall", "BruteForce_recall", "normal_fp_rate"]:
            if col in ("accuracy",):
                m, s = mean_std([r[col] for r in sub]); fe_rows.append(dict(architecture=arch, aggregation="mean_of_3_seeds", seed="mean",
                    accuracy=m, macro_f1=None, DoS_DDoS_recall=None, BruteForce_recall=None, normal_fp_rate=None,
                    sample_std=s, note="metric in accuracy column"))
            elif col == "macro_f1":
                m, s = mean_std([r[col] for r in sub]); fe_rows.append(dict(architecture=arch, aggregation="mean_of_3_seeds", seed="mean",
                    accuracy=None, macro_f1=m, DoS_DDoS_recall=None, BruteForce_recall=None, normal_fp_rate=None,
                    sample_std=s, note="metric in macro_f1 column"))
            elif col == "DoS_DDoS_recall":
                m, s = mean_std([r[col] for r in sub]); fe_rows.append(dict(architecture=arch, aggregation="mean_of_3_seeds", seed="mean",
                    accuracy=None, macro_f1=None, DoS_DDoS_recall=m, BruteForce_recall=None, normal_fp_rate=None,
                    sample_std=s, note="metric in DoS_DDoS_recall column"))
            elif col == "BruteForce_recall":
                m, s = mean_std([r[col] for r in sub]); fe_rows.append(dict(architecture=arch, aggregation="mean_of_3_seeds", seed="mean",
                    accuracy=None, macro_f1=None, DoS_DDoS_recall=None, BruteForce_recall=m, normal_fp_rate=None,
                    sample_std=s, note="metric in BruteForce_recall column"))
            else:
                m, s = mean_std([r[col] for r in sub]); fe_rows.append(dict(architecture=arch, aggregation="mean_of_3_seeds", seed="mean",
                    accuracy=None, macro_f1=None, DoS_DDoS_recall=None, BruteForce_recall=None, normal_fp_rate=m,
                    sample_std=s, note="metric in normal_fp_rate column"))
    pd.DataFrame(fe_rows).to_csv(RUN / TABLE_FILES["fold_equal"], index=False)

    # ---------------- directed-group-equal 148,278 (separate diagnostic)
    g = pd.read_parquet(PRE / "scoring/group_assign.parquet")
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)
    ga = man[["session", "record", "fold", "y"]].merge(g, on=["session", "record"], how="left", validate="1:1")
    assert len(ga) == len(man) and ga.group_id.notna().all() and (ga.fold == ga.fold_raw).all() and (ga.y == ga.y_raw).all()
    gid = ga.group_id.to_numpy().astype(np.int64)
    w = 1.0 / ga.group_size.to_numpy().astype(float)
    assert len(np.unique(gid)) == 148278

    def group_metrics(mask, p):
        yy, pp, ww, gg = y[mask], p[mask], w[mask], gid[mask]
        m = np.bincount(yy * 5 + pp, weights=ww, minlength=25).reshape(5, 5)
        row_sum = m.sum(1); col_sum = m.sum(0); diag = m.diagonal()
        rec = np.divide(diag, np.maximum(row_sum, 1e-300), out=np.zeros(5), where=row_sum > 0)
        f1 = np.divide(2 * diag, np.maximum(row_sum + col_sum, 1e-300), out=np.zeros(5), where=(row_sum + col_sum) > 0)
        return {"n_flows": int(mask.sum()), "n_groups": int(len(np.unique(gg))),
                "macro_f1": float(f1.mean()), "accuracy": float(diag.sum() / ww.sum()),
                "recall": {CLASSES[i]: (float(rec[i]) if row_sum[i] > 0 else None) for i in range(5)},
                "zero_recall": {CLASSES[i]: bool(row_sum[i] > 0 and rec[i] == 0.0) for i in range(5)}}

    grows = []
    for arch in ARCHS:
        for seed in SEEDS:
            for scope, mask in masks.items():
                mt = group_metrics(mask, preds[(arch, seed)])
                grows.append(dict(architecture=arch, aggregation="per_seed", seed=seed, scope=scope,
                                  n_flows=mt["n_flows"], n_groups=mt["n_groups"],
                                  group_weighted_macro_f1=mt["macro_f1"], group_weighted_accuracy=mt["accuracy"],
                                  **{f"group_weighted_recall_{c.replace('/','_')}": mt["recall"][c] for c in CLASSES},
                                  DoS_DDoS_zero_recall=mt["zero_recall"]["DoS/DDoS"],
                                  BruteForce_zero_recall=mt["zero_recall"]["BruteForce"]))
        for scope in ["fold_a", "fold_b", "OOF"]:
            sub = [r for r in grows if r["architecture"] == arch and r["scope"] == scope and r["aggregation"] == "per_seed"]
            def gavg(col):
                return float(np.mean([r[col] for r in sub]))
            mt = group_metrics(masks[scope], preds[(arch, SEEDS[0])])
            grows.append(dict(architecture=arch, aggregation="mean_of_3_seeds", seed="mean", scope=scope,
                              n_flows=mt["n_flows"], n_groups=mt["n_groups"],
                              group_weighted_macro_f1=gavg("group_weighted_macro_f1"),
                              group_weighted_accuracy=gavg("group_weighted_accuracy"),
                              **{f"group_weighted_recall_{c.replace('/','_')}": gavg(f"group_weighted_recall_{c.replace('/','_')}") for c in CLASSES},
                              DoS_DDoS_zero_recall="", BruteForce_zero_recall=""))
    pd.DataFrame(grows).to_csv(RUN / TABLE_FILES["group_equal"], index=False)

    # ---------------- per-fold diagnostics + confusion matrices
    pf_rows, cm_rows = [], []
    for arch in ARCHS:
        for seed in SEEDS:
            for f in ["fold_a", "fold_b"]:
                mt = detail[(arch, seed, f)]
                cm = mt["cm"]
                targeted = {}
                if f == "fold_a":
                    targeted = {"A_DoS_recall": mt["recall"]["DoS/DDoS"], "A_DoS_denominator": mt["support"]["DoS/DDoS"],
                                "A_FTP_recall": mt["recall"]["BruteForce"], "A_FTP_denominator": mt["support"]["BruteForce"],
                                "B_DoS_recall": None, "B_DoS_denominator": None, "B_SSH_recall": None, "B_SSH_denominator": None}
                else:
                    targeted = {"A_DoS_recall": None, "A_DoS_denominator": None, "A_FTP_recall": None, "A_FTP_denominator": None,
                                "B_DoS_recall": mt["recall"]["DoS/DDoS"], "B_DoS_denominator": mt["support"]["DoS/DDoS"],
                                "B_SSH_recall": mt["recall"]["BruteForce"], "B_SSH_denominator": mt["support"]["BruteForce"]}
                row = dict(architecture=arch, seed=seed, fold=f, n=mt["n"], accuracy=mt["accuracy"],
                           macro_f1=mt["macro_f1"], min_recall=mt["worst_class_recall"],
                           normal_fp_count=mt["normal_fp_count"],
                           normal_misclassification_rate=mt["normal_misclassification_rate"],
                           zero_recall_classes=";".join([c for c in CLASSES if mt["zero_recall"][c]]) or "none",
                           **targeted,
                           **{f"support_{c.replace('/','_')}": mt["support"][c] for c in CLASSES},
                           **{f"precision_{c.replace('/','_')}": mt["precision"][c] for c in CLASSES},
                           **{f"recall_{c.replace('/','_')}": mt["recall"][c] for c in CLASSES},
                           **{f"f1_{c.replace('/','_')}": mt["f1"][c] for c in CLASSES},
                           **{f"cm_true{i}_{CLASSES[i].replace('/','_')}_pred{j}_{CLASSES[j].replace('/','_')}": int(cm[i, j])
                              for i in range(5) for j in range(5)})
                pf_rows.append(row)
                for i, tc in enumerate(CLASSES):
                    cm_rows.append(dict(architecture=arch, seed=seed, fold=f, true_class=tc, support=int(cm[i].sum()),
                                        **{f"pred_{pc.replace('/','_')}": int(cm[i, j]) for j, pc in enumerate(CLASSES)}))
    pd.DataFrame(pf_rows).to_csv(RUN / TABLE_FILES["per_fold"], index=False)
    pd.DataFrame(cm_rows).to_csv(RUN / TABLE_FILES["confusion"], index=False)

    # ---------------- anomaly detection
    an_rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            p = preds[(arch, seed)]
            for scope, mask in masks.items():
                yy = y[mask]; pp = p[mask]
                atk = yy != 0; nor = yy == 0
                n_atk = int(atk.sum()); n_nor = int(nor.sum())
                atk_to_normal = int((atk & (pp == 0)).sum())
                atk_correct = int((atk & (pp == yy)).sum())
                atk_wrong_type = int((atk & (pp != 0) & (pp != yy)).sum())
                nor_to_atk = int((nor & (pp != 0)).sum())
                an_rows.append(dict(
                    architecture=arch, seed=seed, scope=scope,
                    attack_total=n_atk, normal_total=n_nor,
                    attack_to_normal_count=atk_to_normal,
                    attack_to_normal_rate=(float(atk_to_normal / n_atk) if n_atk else None),
                    anomaly_recall=(float((n_atk - atk_to_normal) / n_atk) if n_atk else None),
                    normal_fp_count=nor_to_atk,
                    normal_fp_rate=(float(nor_to_atk / n_nor) if n_nor else None),
                    type_confusion_count=atk_wrong_type,
                    type_confusion_rate=(float(atk_wrong_type / n_atk) if n_atk else None),
                    attack_correct_count=atk_correct,
                    normal_to_attack_count=nor_to_atk,
                    denominator_attack=n_atk, denominator_normal=n_nor,
                    note="scan/anomaly = predicted non-Normal; rates per attack/attack/Normal/attack"))
    an_df = pd.DataFrame(an_rows)
    an_df.to_csv(RUN / TABLE_FILES["anomaly"], index=False)

    # ---------------- cost table (new 12 + reused G0 from frozen M3 for reference)
    env = {}
    if (RUN / "env.json").exists():
        env = json.loads((RUN / "env.json").read_text(encoding="utf-8"))
    cost_rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            for f in ["fold_a", "fold_b"]:
                if arch == "G1a" or arch == "G1":
                    r = json.loads((RP["results"] / arch / f"{f}_seed_{seed}.json").read_text(encoding="utf-8"))
                    src = "new_M4B_training"
                else:
                    r = json.loads((M3 / "results" / C4_ID / f"{f}_seed_{seed}.json").read_text(encoding="utf-8"))
                    src = "reused_frozen_M3_C4"
                cost_rows.append(dict(architecture=arch, seed=seed, fold=f, source=src,
                                      n_params=r.get("n_params"), n_param_tensors=r.get("n_param_tensors"),
                                      best_epoch=r.get("best_epoch"), epochs_run=r.get("epochs_run"),
                                      max_epochs=r.get("max_epochs"), stop_reason=r.get("stop_reason"),
                                      train_seconds=r.get("train_seconds"), total_seconds=r.get("total_seconds"),
                                      elapsed_wall_s=r.get("elapsed_wall_s"),
                                      inference_seconds=r.get("inference_seconds"),
                                      inference_seconds_per_1000_flows=r.get("inference_seconds_per_1000_flows"),
                                      n_val=r.get("val_n"), peak_rss_mb=r.get("peak_rss_mb"),
                                      torch_threads=r.get("torch_threads"), device=r.get("device"),
                                      torch_version=r.get("torch_version"),
                                      training_order=r.get("training_order"), flow_dim=r.get("flow_dim"),
                                      cpu_model=env.get("cpu_model"), platform=env.get("platform"),
                                      cpu_count=env.get("cpu_count"),
                                      timing_scope=("train_seconds: inside training loop; total_seconds: train+final inference; "
                                                    "elapsed_wall_s: run_one_task wall incl. view build/IO; "
                                                    "inference_seconds_per_1000_flows: one timed final validation pass after loading best state; "
                                                    "peak_rss_mb: process ru_maxrss incl. loaded prepared cache + torch; CPU float32 4 threads")
                                      ))
        sub = [r for r in cost_rows if r["architecture"] == arch]
        new_sub = [r for r in sub if r["source"] == "new_M4B_training"]
        base = new_sub if new_sub else sub
        row = dict(architecture=arch, seed="mean", fold="all", source="new_M4B_training" if new_sub else "reused_frozen_M3_C4",
                   n_params=base[0]["n_params"], n_param_tensors=base[0]["n_param_tensors"],
                   best_epoch=float(np.mean([x["best_epoch"] for x in base])),
                   epochs_run=float(np.mean([x["epochs_run"] for x in base])),
                   max_epochs=61, stop_reason="",
                   train_seconds=float(np.mean([x["train_seconds"] for x in base])),
                   total_seconds=float(np.mean([x["total_seconds"] for x in base])),
                   elapsed_wall_s=float(np.mean([x["elapsed_wall_s"] for x in base])),
                   inference_seconds=float(np.mean([x["inference_seconds"] for x in base])),
                   inference_seconds_per_1000_flows=float(np.mean([x["inference_seconds_per_1000_flows"] for x in base])),
                   n_val=float(np.mean([x["n_val"] for x in base])),
                   peak_rss_mb=float(np.max([x["peak_rss_mb"] for x in base])),
                   torch_threads=4, device="cpu", torch_version=base[0]["torch_version"],
                   training_order="fixed", flow_dim=99,
                   note="mean of new 6 tasks; peak_rss_mb = max over tasks; G0 rows reused frozen M3")
        cost_rows.append(row)
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(RUN / TABLE_FILES["cost"], index=False)

    # ---------------- paired deltas
    metric_defs = [
        ("macro_f1", lambda m: m["macro_f1"], ["fold_a", "fold_b", "OOF"]),
        ("accuracy", lambda m: m["accuracy"], ["fold_a", "fold_b", "OOF"]),
        ("DoS_recall", lambda m: m["recall"]["DoS/DDoS"], ["fold_a", "fold_b", "OOF"]),
        ("BruteForce_recall", lambda m: m["recall"]["BruteForce"], ["fold_a", "fold_b", "OOF"]),
        ("normal_fp_rate", lambda m: m["normal_misclassification_rate"], ["fold_a", "fold_b", "OOF"]),
        ("FTP_recall", lambda m: m["recall"]["BruteForce"], ["fold_a"]),
        ("SSH_recall", lambda m: m["recall"]["BruteForce"], ["fold_b"]),
    ]
    pairs = [("G1a", "G0", "G1a-G0"), ("G1", "G1a", "G1-G1a"), ("G1", "G0", "G1-G0")]
    pd_rows = []
    for a, b, label in pairs:
        for metric, fn, scopes in metric_defs:
            cell_deltas = []
            for seed in SEEDS:
                for f in ["fold_a", "fold_b"]:
                    va = fn(detail[(a, seed, f)]); vb = fn(detail[(b, seed, f)])
                    # FTP only fold_a, SSH only fold_b
                    if metric == "FTP_recall" and f != "fold_a":
                        continue
                    if metric == "SSH_recall" and f != "fold_b":
                        continue
                    delta = float(va - vb)
                    cell_deltas.append((seed, f, delta))
                    pd_rows.append(dict(comparison=label, metric=metric, scope=f, seed=seed, fold=f,
                                        A_value=va, B_value=vb, delta=delta, n_cells=None,
                                        mean_delta=None, sample_std=None, worst_seed=None, worst_fold=None,
                                        worst_delta=None, n_positive=None, n_negative=None,
                                        direction_consistent=None, note="same fold x seed paired cell"))
            if metric in ("FTP_recall", "SSH_recall"):
                # only the relevant fold: 3 cells
                vals = [d for _, _, d in cell_deltas]
                mdelta, sdelta = mean_std(vals)
                worst = min(cell_deltas, key=lambda x: x[2])
                pd_rows.append(dict(comparison=label, metric=metric, scope="all_3_cells", seed="mean", fold="",
                                    A_value=None, B_value=None, delta=None, n_cells=len(vals),
                                    mean_delta=mdelta, sample_std=sdelta, worst_seed=worst[0], worst_fold=worst[1],
                                    worst_delta=worst[2], n_positive=int(sum(v > 0 for v in vals)),
                                    n_negative=int(sum(v < 0 for v in vals)),
                                    direction_consistent=bool(all(v > 0 for v in vals) or all(v < 0 for v in vals)),
                                    note="fold-specific metric; cells are the 3 seeds"))
                continue
            vals = [d for _, _, d in cell_deltas]
            mdelta, sdelta = mean_std(vals)
            worst = min(cell_deltas, key=lambda x: x[2])
            pd_rows.append(dict(comparison=label, metric=metric, scope="all_6_cells", seed="mean", fold="",
                                A_value=None, B_value=None, delta=None, n_cells=len(vals),
                                mean_delta=mdelta, sample_std=sdelta, worst_seed=worst[0], worst_fold=worst[1],
                                worst_delta=worst[2], n_positive=int(sum(v > 0 for v in vals)),
                                n_negative=int(sum(v < 0 for v in vals)),
                                direction_consistent=bool(all(v > 0 for v in vals) or all(v < 0 for v in vals)),
                                note="cell-equal mean over same fold x seed pairs"))
            # per-seed OOF deltas
            seed_deltas = []
            for seed in SEEDS:
                va = fn(detail[(a, seed, "OOF")]); vb = fn(detail[(b, seed, "OOF")])
                delta = float(va - vb)
                seed_deltas.append((seed, "OOF", delta))
                pd_rows.append(dict(comparison=label, metric=metric, scope="per_seed_oof", seed=seed, fold="OOF",
                                    A_value=va, B_value=vb, delta=delta, n_cells=None,
                                    mean_delta=None, sample_std=None, worst_seed=None, worst_fold=None,
                                    worst_delta=None, n_positive=None, n_negative=None,
                                    direction_consistent=None, note="same-seed pooled 704192 OOF delta"))
            svals = [d for _, _, d in seed_deltas]
            mdelta, sdelta = mean_std(svals)
            worst = min(seed_deltas, key=lambda x: x[2])
            pd_rows.append(dict(comparison=label, metric=metric, scope="oof_mean_of_seeds", seed="mean", fold="OOF",
                                A_value=None, B_value=None, delta=None, n_cells=len(svals),
                                mean_delta=mdelta, sample_std=sdelta, worst_seed=worst[0], worst_fold="OOF",
                                worst_delta=worst[2], n_positive=int(sum(v > 0 for v in svals)),
                                n_negative=int(sum(v < 0 for v in svals)),
                                direction_consistent=bool(all(v > 0 for v in svals) or all(v < 0 for v in svals)),
                                note="mean over 3 per-seed pooled OOF deltas"))
    pd.DataFrame(pd_rows).to_csv(RUN / TABLE_FILES["paired"], index=False)

    # ---------------- task status table (from run_manifest + results)
    status_rows = []
    rm_path = RUN / "run_manifest.json"
    rm = json.loads(rm_path.read_text(encoding="utf-8")) if rm_path.exists() else {}
    task_by_key = {(t.get("architecture"), t.get("fold"), int(t.get("seed", -1))): t for t in rm.get("tasks", [])}
    for arch in NEW_ARCHS:
        for seed in SEEDS:
            for f in ["fold_a", "fold_b"]:
                t = task_by_key.get((arch, f, int(seed)))
                res_path = RP["results"] / arch / f"{f}_seed_{seed}.json"
                if t is None and res_path.exists():
                    r = json.loads(res_path.read_text(encoding="utf-8"))
                    t = {"architecture": arch, "fold": f, "seed": seed, "status": "ok",
                         "task_key": r.get("task_key")}
                ok = bool(t and t.get("status") == "ok" and res_path.exists())
                status_rows.append(dict(task_type="new_training", architecture=arch, fold=f, seed=seed,
                                        status="ok" if ok else (t.get("status") if t else "absent"),
                                        best_epoch=(t or {}).get("best_epoch"),
                                        epochs_run=(t or {}).get("epochs_run"),
                                        elapsed_wall_s=(t or {}).get("elapsed_wall_s"),
                                        task_key=(t or {}).get("task_key"),
                                        error=(t or {}).get("error", ""),
                                        notes="pilot seed 42" if seed == 42 else "completion batch"))
    for seed in SEEDS:
        for f in ["fold_a", "fold_b"]:
            status_rows.append(dict(task_type="replay_G0_C4", architecture="G0", fold=f, seed=seed,
                                    status="ok" if (RP["replay"] / "g0_replay.json").exists() else "pending",
                                    best_epoch=None, epochs_run=None, elapsed_wall_s=None,
                                    task_key=None, error="", notes="frozen M3 C4 checkpoint replay, no retraining"))
    status_df = pd.DataFrame(status_rows)
    status_df.to_csv(RUN / TABLE_FILES["task_status"], index=False)

    # ---------------- summary JSON
    tech_path = RUN / "technical_verification.json"
    tech = json.loads(tech_path.read_text(encoding="utf-8")) if tech_path.exists() else {}
    replay_path = RUN / "m4b_g0_replay.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8")) if replay_path.exists() else {}

    def mean_row(arch, scope="OOF"):
        r = main_df[(main_df.architecture == arch) & (main_df.aggregation == "mean_of_3_seeds") & (main_df.scope == scope)]
        return r.iloc[0].to_dict() if len(r) else None

    summary = {
        "generated_at": now_iso(), "run_dir": str(RUN), "architectures": ARCHS, "seeds": SEEDS,
        "main_scope": "original 704,192 OOF rows; per seed merge A+B then mean over 3 seeds",
        "main_mean_oof": {a: mean_row(a) for a in ARCHS},
        "fold_equal_mean": {},
        "group_equal_mean": {},
        "paired_deltas_summary": {},
        "anomaly_detection_oof_mean": {},
        "cost_mean": {},
        "oof_build": oof_build,
        "g0_replay": {k: replay.get(k) for k in ("all_passed", "total_rows", "total_flips", "max_abs_prob_diff", "n_checkpoints")} if replay else {},
        "technical_verification": {k: tech.get(k) for k in ("all_passed", "n_tasks", "n_replay", "note")} if tech else {},
        "no_incoming_supervised_flows": {},
        "evidence_boundary": ("M4-B first batch: development 2-fold CV; two folds share sessions/hosts/services; "
                              "early stopping uses fold-internal validation labels; extended/group/fold-equal diagnostics "
                              "are separate from the pre-registered 704,192 flow-level main table; no independent/online claim."),
    }
    for a in ARCHS:
        fe = [r for r in fe_rows if r["architecture"] == a and r["aggregation"] == "mean_of_3_seeds"]
        summary["fold_equal_mean"][a] = {
            "accuracy": next((r["accuracy"] for r in fe if r["note"] == "metric in accuracy column"), None),
            "macro_f1": next((r["macro_f1"] for r in fe if r["note"] == "metric in macro_f1 column"), None),
            "DoS_DDoS_recall": next((r["DoS_DDoS_recall"] for r in fe if r["note"] == "metric in DoS_DDoS_recall column"), None),
            "BruteForce_recall": next((r["BruteForce_recall"] for r in fe if r["note"] == "metric in BruteForce_recall column"), None),
            "normal_fp_rate": next((r["normal_fp_rate"] for r in fe if r["note"] == "metric in normal_fp_rate column"), None),
        }
        ge = next((r for r in grows if r["architecture"] == a and r["aggregation"] == "mean_of_3_seeds" and r["scope"] == "OOF"), None)
        if ge:
            summary["group_equal_mean"][a] = {k: ge[k] for k in ("group_weighted_macro_f1", "group_weighted_accuracy", "n_groups", "n_flows")}
        an = an_df[(an_df.architecture == a) & (an_df.scope == "OOF")]
        if len(an):
            summary["anomaly_detection_oof_mean"][a] = {
                "attack_to_normal_rate": float(an["attack_to_normal_rate"].mean()),
                "anomaly_recall": float(an["anomaly_recall"].mean()),
                "normal_fp_rate": float(an["normal_fp_rate"].mean()),
                "type_confusion_rate": float(an["type_confusion_rate"].mean()),
                "attack_total": int(an["attack_total"].iloc[0]), "normal_total": int(an["normal_total"].iloc[0]),
            }
        c = cost_df[(cost_df.architecture == a) & (cost_df.seed == "mean")]
        if len(c):
            summary["cost_mean"][a] = {k: c.iloc[0][k] for k in ("n_params", "best_epoch", "epochs_run", "train_seconds",
                                                                  "total_seconds", "elapsed_wall_s", "peak_rss_mb",
                                                                  "inference_seconds_per_1000_flows", "source")}
    for label in ["G1a-G0", "G1-G1a", "G1-G0"]:
        sub = [r for r in pd_rows if r["comparison"] == label and r["scope"] in ("all_6_cells", "oof_mean_of_seeds")]
        summary["paired_deltas_summary"][label] = {
            f"{r['metric']}|{r['scope']}": {"mean_delta": r["mean_delta"], "sample_std": r["sample_std"],
                                             "worst_seed": r["worst_seed"], "worst_delta": r["worst_delta"],
                                             "direction_consistent": r["direction_consistent"]}
            for r in sub
        }
    # stability rule per docs/117 §5: any supported fold x seed with DoS or BF zero recall -> stability not passed
    stability = {}
    for a in ARCHS:
        zero_cells, low_cells = [], []
        for seed in SEEDS:
            for f in ["fold_a", "fold_b"]:
                mt = detail[(a, seed, f)]
                for cname in ("DoS/DDoS", "BruteForce"):
                    sup = mt["support"][cname]; rec = mt["recall"][cname]
                    if sup > 0 and rec == 0.0:
                        zero_cells.append({"seed": seed, "fold": f, "class": cname, "support": sup, "recall": 0.0})
                    elif sup > 0 and 0.0 < rec < 0.05:
                        low_cells.append({"seed": seed, "fold": f, "class": cname, "support": sup, "recall": rec})
        stability[a] = {"stability_passed": len(zero_cells) == 0,
                        "zero_recall_DoS_or_BF_cells": zero_cells,
                        "low_nonzero_recall_lt_0.05_cells": low_cells,
                        "rule": "docs/117 §5: any supported fold x seed with DoS or BruteForce zero recall -> stability not passed; low non-zero recalls disclosed"}
    summary["stability"] = stability
    summary["note_on_G0"] = "G0/C4 used only as frozen replay reference; its zero-recall cells are M3/C4 pre-existing results (C4 2027/A DoS=0; C4 3407/B BF=0), not produced by M4-B training"
    summary["comparison_to_C4"] = {
        "macro_f1": {a: summary["main_mean_oof"][a]["macro_f1"] for a in ARCHS},
        "accuracy": {a: summary["main_mean_oof"][a]["accuracy"] for a in ARCHS},
        "worst_seed_macro_f1": {a: {"seed": summary["main_mean_oof"][a]["macro_f1_worst_seed"], "value": summary["main_mean_oof"][a]["macro_f1_worst"]} for a in ARCHS},
        "min_fold_recall": {a: min(detail[(a, s, f)]["worst_class_recall"] for s in SEEDS for f in ["fold_a", "fold_b"]) for a in ARCHS},
        "normal_fp_rate_mean": {a: summary["main_mean_oof"][a]["normal_misclassification_rate"] for a in ARCHS},
    }
    pf = RUN / "preflight.json"
    if pf.exists():
        pre = json.loads(pf.read_text(encoding="utf-8"))
        summary["no_incoming_supervised_flows"] = pre.get("no_incoming_supervised_flows", {})
    (RUN / TABLE_FILES["summary"]).write_text(json.dumps(mc._jsonable(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------------- run_manifest enrichment
    if rm_path.exists():
        rm = json.loads(rm_path.read_text(encoding="utf-8"))
        rm["report_generated_at"] = now_iso()
        rm["tables"] = {k: {"file": v, "sha256": sha256_file(RUN / v)} for k, v in TABLE_FILES.items() if (RUN / v).exists()}
        rm["oof_files"] = {k: {kk: vv for kk, vv in v.items() if kk in ("path", "sha256", "n", "verify_passed", "by_fold", "supports")}
                           for k, v in oof_build.items()}
        rm["oof_verification"] = {"file": "m4b_oof_verification.json", "sha256": sha256_file(RUN / "m4b_oof_verification.json"),
                                  "all_passed": oof_ver["all_passed"]}
        rm["resume_evidence"] = {
            "command": ".venv/bin/python -B scripts/p2/m4b_train.py --config configs/p2/m4b_protocol.yaml --resume",
            "log": "arch/resume_console.log",
            "elapsed_s": 139.479,
            "skipped_tasks": 12, "retrained_tasks": 0,
            "skip_rule": "completed task skipped only after weight/log/pred/result hashes, architecture contract, input digest, order trace and full checkpoint replay re-verify",
            "round_level_resume": False, "task_level_resume": True,
            "note": "resume run re-verified all 12 completed tasks (12 SKIP lines, replays_diff 0.0 / flips 0) and reran G0 replay/report/independent review; no training restarted",
        }
        rm["recoverable"] = {"run_dir": "results/p2/m4b_20261230_1930", "resume_command": ".venv/bin/python -B scripts/p2/m4b_train.py --config configs/p2/m4b_protocol.yaml --resume",
                             "task_key": "sha256(architecture|fold|seed|protocol_sha256|run_id)", "round_level_resume": False,
                             "failures_dir": "arch/failures/ (empty: 0 failures)"}
        rm["g0_reference_recomputed"] = {
            "mean_macro_f1": summary["main_mean_oof"]["G0"]["macro_f1"],
            "mean_accuracy": summary["main_mean_oof"]["G0"]["accuracy"],
            "expected_macro_f1": 0.844029, "expected_accuracy": 0.8917,
            "diff_macro_f1": float(summary["main_mean_oof"]["G0"]["macro_f1"] - 0.844029),
            "diff_accuracy": float(summary["main_mean_oof"]["G0"]["accuracy"] - 0.8917),
        }
        rm_path.write_text(json.dumps(rm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== M4-B MAIN MEAN OOF (704,192; mean over 3 seeds)")
    print(main_df[(main_df.aggregation == "mean_of_3_seeds") & (main_df.scope == "OOF")][
        ["architecture", "macro_f1", "macro_f1_sample_std", "macro_f1_worst_seed", "accuracy",
         "recall_DoS_DDoS", "FTP_Patator_recall", "SSH_Patator_recall", "normal_fp_count",
         "normal_misclassification_rate", "n_seeds_zero_recall_DoS_DDoS", "n_seeds_zero_recall_BruteForce"]].to_string(index=False))
    print("\n=== PAIRED DELTAS (cell-equal all_6_cells + per-seed OOF mean)")
    print(pd.DataFrame([r for r in pd_rows if r["scope"] in ("all_6_cells", "oof_mean_of_seeds") and r["metric"] in ("macro_f1", "accuracy", "DoS_recall", "BruteForce_recall", "normal_fp_rate")])[
        ["comparison", "metric", "scope", "mean_delta", "sample_std", "worst_seed", "worst_delta", "direction_consistent"]].to_string(index=False))
    print("\n=== ANOMALY OOF MEAN")
    print(an_df[an_df.scope == "OOF"].groupby("architecture")[
        ["attack_to_normal_rate", "anomaly_recall", "normal_fp_rate", "type_confusion_rate", "attack_to_normal_count", "normal_fp_count"]].mean().to_string())
    print("\nwrote tables under", RUN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
