#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""116B | M4-A errata and classification diagnostics (offline flow-level only).

Reads the frozen M4-A run (results/p2/m4a_20261230_1640), the frozen M3 run
(checksum verification only) and, if present, the independent 116A audit
directory. Writes ONLY this directory. No training, no model loading, no edits
to M3/M4-A artifacts, docs/116 or any frozen list.

Outputs (all in this directory):
  confusion_matrices.csv / .json      6 seed x fold 5-class matrices + 3 OOF matrices
  binary_anomaly_table.csv / .json    binary anomaly metrics, counts and denominators
  scan_probability_fold_b.csv / .json 3407/B p_Scan by true class + same-fold seed comparison
  dos_activity_breakdown.csv          DoS/DDoS activity-subclass prediction breakdown
  epoch_log_summary.csv               per-epoch aggregate logs (77 rows)
  run_epoch_verification.csv          best-epoch / log / prediction consistency per run
  probability_availability.json       what per-epoch evidence exists or is missing
  correction_evidence.json            116/116A errata evidence (rows, interactions, SSH, direct diffs)
  verification.json                   every check with expected/actual/passed
  RUN_COMMANDS.md                     reproduce command
  checksums.txt                       SHA-256 of outputs (excludes manifest.json and itself)
  manifest.json                       inputs/outputs hashes, environment, runtime

Run from the project root:
  .venv/bin/python -B results/p2/116b_m4a_diag_20261230_1930/diagnose.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "results/p2/m4a_20261230_1640"
M3 = ROOT / "results/p2/m3_20261230_1400"
SIBLING = ROOT.parent / "毕设复核-116A"
OUT = HERE

CID = "M4A-zero-service-attrs-shuffle"
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
SCOPES = ["fold_a", "fold_b", "OOF"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PROB_COLS = ["p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]
SUFFIX = {"Normal": "Normal", "Scan": "Scan", "DoS/DDoS": "DoS_DDoS",
          "BruteForce": "BruteForce", "WebAttack": "WebAttack"}

# Frozen reference values stated in docs/117 (preflight) and docs/113/116.
EXPECTED = {
    "m4a_checksums_sha256": "5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138",
    "m3_checksums_sha256": "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51",
    "prepared_checksums_sha256": "947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482",
    "m3_protocol_sha256": "98701da3fca3bb44f0ac20c383f94d231a62317bbac4452ae0936cc8997a0791",
    "m3_folds_sha256": "fb1fecd2bf4341d177acf9c4fe6950830bcfa45294115dc655057e0a6e01f564",
    "m4a_protocol_sha256": "3af05e9fb4bd0f0fd2060d848ebb161af09a322a4a95cf4ad500ecab2bc9b7b4",
    "m3_train_sha256": "52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5",
    "docs116_sha256_at_116b": "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_info(path: Path, role: str) -> Dict[str, Any]:
    return {"role": role,
            "path": str(path.relative_to(ROOT.parent)) if ROOT.parent in path.parents else str(path),
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size}


def py(x: Any) -> Any:
    """Convert numpy/pandas scalars and paths into JSON-safe Python objects."""
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [py(v) for v in x]
    if isinstance(x, np.ndarray):
        return py(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(py(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def check(checks: List[Dict[str, Any]], cid: str, description: str,
          expected: Any, actual: Any, passed: bool) -> None:
    checks.append({"id": cid, "description": description,
                   "expected": py(expected), "actual": py(actual), "passed": bool(passed)})


def matrix_from(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    return np.bincount(5 * y + pred, minlength=25).reshape(5, 5)


def nan_to_none(x: float) -> Any:
    return None if x is None or not np.isfinite(x) else float(x)


def matrix_metrics(M: np.ndarray) -> Dict[str, Any]:
    M = np.asarray(M, dtype=np.int64)
    support = M.sum(axis=1)
    pred_count = M.sum(axis=0)
    tp = np.diag(M)
    precision = [nan_to_none(tp[i] / pred_count[i]) if pred_count[i] > 0 else None for i in range(5)]
    recall = [nan_to_none(tp[i] / support[i]) if support[i] > 0 else None for i in range(5)]
    f1: List[Any] = []
    for i in range(5):
        denom = support[i] + pred_count[i]
        if denom == 0:
            f1.append(0.0)
        else:
            f1.append(float(2 * tp[i] / denom))
    f1_fixed5 = float(np.mean([float(v) if v is not None else 0.0 for v in f1]))
    return {
        "n": int(M.sum()),
        "matrix": M.tolist(),
        "support": {CLASSES[i]: int(support[i]) for i in range(5)},
        "pred_counts": {CLASSES[i]: int(pred_count[i]) for i in range(5)},
        "pred_share": {CLASSES[i]: float(pred_count[i] / M.sum()) for i in range(5)},
        "precision": {CLASSES[i]: precision[i] for i in range(5)},
        "recall": {CLASSES[i]: recall[i] for i in range(5)},
        "f1": {CLASSES[i]: f1[i] for i in range(5)},
        "accuracy": float(np.trace(M) / M.sum()),
        "macro_f1_fixed5": f1_fixed5,
        "worst_class_recall": nan_to_none(min(v for v in recall if v is not None)),
    }


def binary_metrics(M: np.ndarray) -> Dict[str, Any]:
    """Binary anomaly view. Row = true class, col = predicted class; Normal=0.

    attack -> Normal = anomaly miss; anomaly recall = attack -> any attack;
    normal -> attack = normal false positive; attack type confusion = attack ->
    attack but wrong class. Denominators: attacks for miss/recall/type confusion;
    normal for normal FP.
    """
    M = np.asarray(M, dtype=np.int64)
    normal_total = int(M[0].sum())
    attacks_total = int(M[1:].sum())
    attack_anomaly = int(M[1:, 1:].sum())
    attack_correct = int(np.trace(M[1:, 1:]))
    attack_to_normal = int(M[1:, 0].sum())
    normal_to_attack = int(M[0, 1:].sum())
    type_confusion = int(sum(M[i, j] for i in range(1, 5) for j in range(1, 5) if i != j))
    predicted_anomaly = int(M[:, 1:].sum())
    anomaly_precision = (attack_anomaly / predicted_anomaly) if predicted_anomaly else None
    return {
        "n_total": int(M.sum()),
        "attacks_total": attacks_total,
        "normal_total": normal_total,
        "attack_correct": attack_correct,
        "attack_correct_rate": attack_correct / attacks_total,
        "attack_anomaly": attack_anomaly,
        "attack_to_normal": attack_to_normal,
        "attack_miss_rate": attack_to_normal / attacks_total,
        "anomaly_recall": attack_anomaly / attacks_total,
        "attack_type_confusion": type_confusion,
        "attack_type_confusion_rate": type_confusion / attacks_total,
        "normal_to_attack": normal_to_attack,
        "normal_fp_rate": normal_to_attack / normal_total,
        "normal_correct": int(M[0, 0]),
        "normal_correct_rate": int(M[0, 0]) / normal_total,
        "predicted_anomaly_total": predicted_anomaly,
        "predicted_normal_total": int(M[:, 0].sum()),
        "anomaly_precision": anomaly_precision,
        "binary_accuracy": (int(M[0, 0]) + attack_anomaly) / int(M.sum()),
    }


def compare(a: float, b: float) -> float:
    return float("nan") if (pd.isna(a) or pd.isna(b)) else float(abs(float(a) - float(b)))


def verify_checksums(directory: Path, checksum_file: Path) -> Dict[str, Any]:
    lines = checksum_file.read_text(encoding="utf-8").splitlines()
    ok = 0
    failed: List[str] = []
    for line in lines:
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        p = directory / rel.strip()
        if p.exists() and file_sha256(p) == digest:
            ok += 1
        else:
            failed.append(rel.strip())
    return {"checksum_file": str(checksum_file.relative_to(ROOT.parent)), "listed": len(lines),
            "ok": ok, "failed": failed}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    t0 = time.perf_counter()
    checks: List[Dict[str, Any]] = []
    inputs: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ inputs
    for rel, role in [
        ("docs/116-M4A实验报告.md", "document_116_audited"),
        ("docs/117-DeepSeek任务书-M4B架构实验与跨窗口时序设计.md", "task_book_117"),
        ("docs/115-M4开跑核验.md", "document_115"),
        ("docs/113-M3稳定性训练报告.md", "document_113"),
        ("configs/p2/m4a_protocol.yaml", "m4a_protocol"),
        ("configs/p2/m3_protocol.yaml", "m3_protocol"),
        ("configs/p2/m3_folds.csv", "m3_folds"),
        ("scripts/p2/m4a_train.py", "m4a_train_entry"),
        ("scripts/p2/m3_train.py", "m3_train_entry"),
        ("scripts/p2/m3_models.py", "m3_model_and_loop"),
        ("results/p2/m3_20261230_1400/checksums.txt", "m3_checksums"),
        ("results/p2/m3_20261230_1400/prepared/prepared_checksums.txt", "m3_prepared_checksums"),
        ("results/p2/m4a_20261230_1640/checksums.txt", "m4a_checksums"),
        ("results/p2/m4a_20261230_1640/run_manifest.json", "m4a_run_manifest"),
        ("results/p2/m4a_20261230_1640/config_snapshot.yaml", "m4a_config_snapshot"),
        ("results/p2/m4a_20261230_1640/m4a_main_table.csv", "m4a_main_table"),
        ("results/p2/m4a_20261230_1640/m4a_per_fold_class_recall.csv", "m4a_per_fold_class_recall"),
        ("results/p2/m4a_20261230_1640/m4a_interaction_summary.csv", "m4a_interaction_summary"),
        ("results/p2/m4a_20261230_1640/m4a_interaction_cells.csv", "m4a_interaction_cells"),
        ("results/p2/m4a_20261230_1640/m4a_summary.json", "m4a_summary_json"),
        ("results/p2/m4a_20261230_1640/extended_predictions.parquet", "m4a_extended_final_predictions"),
    ]:
        p = ROOT / rel
        if p.exists():
            inputs.append(file_info(p, role))
    for seed in SEEDS:
        for fold in FOLDS:
            p = RUN / f"predictions/per_run/{CID}/{fold}_seed_{seed}.parquet"
            inputs.append(file_info(p, "m4a_per_run_prediction"))
            p = RUN / f"results/{CID}/{fold}_seed_{seed}.json"
            inputs.append(file_info(p, "m4a_result_json"))
            p = RUN / f"logs/{CID}/{fold}_seed_{seed}.jsonl"
            inputs.append(file_info(p, "m4a_epoch_log"))
            p = RUN / f"checkpoints/{CID}/{fold}_seed_{seed}.pt"
            inputs.append(file_info(p, "m4a_best_checkpoint"))
            p = RUN / f"order_traces/{CID}/{fold}_seed_{seed}.json"
            inputs.append(file_info(p, "m4a_order_trace"))
        p = RUN / f"predictions/{CID}_seed_{seed}_oof.parquet"
        inputs.append(file_info(p, "m4a_oof_prediction"))
    if SIBLING.exists():
        for name, role in [
            ("116A-M4A独立复核与M4B建议.md", "sibling_audit_116a_md"),
            ("binary.csv", "sibling_audit_binary"),
            ("recomputed.csv", "sibling_audit_recomputed"),
            ("audit.txt", "sibling_audit_log"),
        ]:
            p = SIBLING / name
            if p.exists():
                inputs.append(file_info(p, role))

    # ------------------------------------------------- frozen integrity checks
    m4a_checksum = verify_checksums(RUN, RUN / "checksums.txt")
    m3_checksum = verify_checksums(M3, M3 / "checksums.txt")
    m4a_cksum_sha = file_sha256(RUN / "checksums.txt")
    m3_cksum_sha = file_sha256(M3 / "checksums.txt")
    check(checks, "A1_m4a_checksums_identity",
          "M4-A checksums.txt SHA-256 equals docs/117 preflight value",
          EXPECTED["m4a_checksums_sha256"], m4a_cksum_sha, m4a_cksum_sha == EXPECTED["m4a_checksums_sha256"])
    check(checks, "A2_m4a_checksums_revalidated",
          "M4-A run directory re-hashed read-only against its checksums.txt",
          {"listed": 60, "ok": 60, "failed": 0},
          {"listed": m4a_checksum["listed"], "ok": m4a_checksum["ok"], "failed": len(m4a_checksum["failed"])},
          m4a_checksum["listed"] == 60 and m4a_checksum["ok"] == 60 and not m4a_checksum["failed"])
    check(checks, "A3_m3_checksums_identity",
          "M3 checksums.txt SHA-256 equals docs/117 preflight value",
          EXPECTED["m3_checksums_sha256"], m3_cksum_sha, m3_cksum_sha == EXPECTED["m3_checksums_sha256"])
    check(checks, "A4_m3_checksums_revalidated",
          "M3 run directory re-hashed read-only against its checksums.txt",
          {"listed": 449, "ok": 449, "failed": 0},
          {"listed": m3_checksum["listed"], "ok": m3_checksum["ok"], "failed": len(m3_checksum["failed"])},
          m3_checksum["listed"] == 449 and m3_checksum["ok"] == 449 and not m3_checksum["failed"])
    docs116_sha = file_sha256(ROOT / "docs/116-M4A实验报告.md")
    check(checks, "A5_docs116_unchanged",
          "docs/116 SHA-256 equals the value captured before 116B was written",
          EXPECTED["docs116_sha256_at_116b"], docs116_sha, docs116_sha == EXPECTED["docs116_sha256_at_116b"])
    protocol_sha = file_sha256(ROOT / "configs/p2/m4a_protocol.yaml")
    snapshot_sha = file_sha256(RUN / "config_snapshot.yaml")
    manifest_cfg_sha = json.loads((RUN / "run_manifest.json").read_text(encoding="utf-8")).get("config_sha256")
    check(checks, "A6_m4a_protocol_identity",
          "m4a_protocol.yaml == config_snapshot.yaml == run_manifest.config_sha256",
          EXPECTED["m4a_protocol_sha256"], [protocol_sha, snapshot_sha, manifest_cfg_sha],
          protocol_sha == snapshot_sha == manifest_cfg_sha == EXPECTED["m4a_protocol_sha256"])
    ref_hashes = {
        "m3_protocol": file_sha256(ROOT / "configs/p2/m3_protocol.yaml"),
        "m3_folds": file_sha256(ROOT / "configs/p2/m3_folds.csv"),
        "prepared_checksums": file_sha256(M3 / "prepared/prepared_checksums.txt"),
        "m3_train": file_sha256(ROOT / "scripts/p2/m3_train.py"),
    }
    check(checks, "A7_m3_reference_hashes",
          "M3 protocol/folds/prepared list/m3_train hashes equal docs/113 & 116 documented values",
          {k: EXPECTED[k] for k in ["m3_protocol_sha256", "m3_folds_sha256",
                                    "prepared_checksums_sha256", "m3_train_sha256"]},
          {"m3_protocol": ref_hashes["m3_protocol"], "m3_folds": ref_hashes["m3_folds"],
           "prepared_checksums": ref_hashes["prepared_checksums"], "m3_train": ref_hashes["m3_train"]},
          ref_hashes["m3_protocol"] == EXPECTED["m3_protocol_sha256"]
          and ref_hashes["m3_folds"] == EXPECTED["m3_folds_sha256"]
          and ref_hashes["prepared_checksums"] == EXPECTED["prepared_checksums_sha256"]
          and ref_hashes["m3_train"] == EXPECTED["m3_train_sha256"])

    # ------------------------------------------------------- load predictions
    preds: Dict[Any, pd.DataFrame] = {}
    matrices: Dict[Any, np.ndarray] = {}
    results: Dict[Any, Dict[str, Any]] = {}
    logs: Dict[Any, List[Dict[str, Any]]] = {}
    for seed in SEEDS:
        for fold in FOLDS:
            p = pd.read_parquet(RUN / f"predictions/per_run/{CID}/{fold}_seed_{seed}.parquet")
            preds[(seed, fold)] = p
            results[(seed, fold)] = json.loads((RUN / f"results/{CID}/{fold}_seed_{seed}.json").read_text(encoding="utf-8"))
            logs[(seed, fold)] = [json.loads(line) for line in
                                  (RUN / f"logs/{CID}/{fold}_seed_{seed}.jsonl").read_text(encoding="utf-8").splitlines()]
            matrices[(seed, fold)] = matrix_from(p["y"].to_numpy(), p["pred"].to_numpy())
        oof = pd.read_parquet(RUN / f"predictions/{CID}_seed_{seed}_oof.parquet")
        preds[(seed, "OOF")] = oof
        matrices[(seed, "OOF")] = matrix_from(oof["y"].to_numpy(), oof["pred"].to_numpy())

    # --------------------------------------------------- prediction validity
    n_pred_files = 0
    max_sum_dev = 0.0
    total_flips = 0
    total_rows = 0
    for key, p in preds.items():
        n_pred_files += 1
        probs = p[PROB_COLS].to_numpy(dtype=np.float64)
        total_rows += len(p)
        finite = bool(np.isfinite(probs).all())
        in_range = bool((probs >= 0).all() and (probs <= 1).all())
        dev = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
        max_sum_dev = max(max_sum_dev, dev)
        flips = int(np.sum(probs.argmax(axis=1) != p["pred"].to_numpy(dtype=np.int64)))
        total_flips += flips
        if not (finite and in_range and dev <= 1e-5 and flips == 0):
            check(checks, f"B2_probability_validity_{key}", "probability validity", "valid", "invalid", False)
    check(checks, "B1_prediction_files_rows",
          "6 per-run + 3 OOF prediction files; per-run fold row counts 227,699 / 476,493; each seed OOF 704,192; 9 files / 4,225,152 rows total",
          {"files": 9, "fold_a_per_seed": 227699, "fold_b_per_seed": 476493, "OOF_per_seed": 704192, "total_rows": 6 * 704192},
          {"files": n_pred_files,
           "fold_a_per_seed": sorted(set(len(preds[(s, 'fold_a')]) for s in SEEDS)),
           "fold_b_per_seed": sorted(set(len(preds[(s, 'fold_b')]) for s in SEEDS)),
           "OOF_per_seed": sorted(set(len(preds[(s, 'OOF')]) for s in SEEDS)),
           "total_rows": total_rows},
          n_pred_files == 9 and all(len(preds[(s, 'fold_a')]) == 227699 for s in SEEDS)
          and all(len(preds[(s, 'fold_b')]) == 476493 for s in SEEDS)
          and all(len(preds[(s, 'OOF')]) == 704192 for s in SEEDS) and total_rows == 6 * 704192)
    check(checks, "B2_probability_validity",
          "finite, [0,1], row sums within 1e-5 of 1, argmax == pred, across 6 per-run + 3 OOF files (6,337,728 rows)",
          {"max_abs_rowsum_deviation": "<=1e-5", "pred_flips": 0},
          {"max_abs_rowsum_deviation": max_sum_dev, "pred_flips": total_flips},
          max_sum_dev <= 1e-5 and total_flips == 0)

    # OOF == concat(per-run) by stable keys, labels, predictions and all probabilities
    oof_match = {}
    for seed in SEEDS:
        concat = pd.concat([preds[(seed, "fold_a")], preds[(seed, "fold_b")]], ignore_index=True)
        a = concat.set_index(["fold", "session", "record", "window_key"]).sort_index()
        b = preds[(seed, "OOF")].set_index(["fold", "session", "record", "window_key"]).sort_index()
        same_index = bool(a.index.equals(b.index))
        mismatches = 0
        if same_index:
            for col in ["y", "pred"] + PROB_COLS:
                mismatches += int(np.sum(a[col].to_numpy() != b[col].to_numpy()))
        oof_match[str(seed)] = {"rows": int(len(b)), "same_keys": same_index, "value_mismatches": mismatches}
    check(checks, "B3_oof_equals_per_run_concat",
          "OOF is the per-run fold_a+fold_b concatenation: same keys, y, pred and probabilities (3 seeds, 2,112,576 rows)",
          {str(s): {"rows": 704192, "same_keys": True, "value_mismatches": 0} for s in SEEDS},
          oof_match,
          all(v["rows"] == 704192 and v["same_keys"] and v["value_mismatches"] == 0 for v in oof_match.values()))

    # matrices vs result JSON and OOF == sum of folds
    conf_mismatch = 0
    for seed in SEEDS:
        for fold in FOLDS:
            ref = np.asarray(results[(seed, fold)]["final_pooled"]["confusion"], dtype=np.int64)
            conf_mismatch += int(np.sum(ref != matrices[(seed, fold)]))
    oof_sum_mismatch = 0
    for seed in SEEDS:
        oof_sum_mismatch += int(np.sum(matrices[(seed, "fold_a")] + matrices[(seed, "fold_b")] != matrices[(seed, "OOF")]))
    check(checks, "B4_confusion_vs_result_json",
          "6 per-run confusions equal result JSON final_pooled.confusion; 3 OOF matrices equal sum of folds",
          {"per_run_cell_mismatches": 0, "oof_sum_cell_mismatches": 0},
          {"per_run_cell_mismatches": conf_mismatch, "oof_sum_cell_mismatches": oof_sum_mismatch},
          conf_mismatch == 0 and oof_sum_mismatch == 0)

    # ------------------------------------------------ five-class matrices table
    conf_rows: List[Dict[str, Any]] = []
    conf_json: List[Dict[str, Any]] = []
    for seed in SEEDS:
        for scope in SCOPES:
            M = matrices[(seed, scope)]
            mm = matrix_metrics(M)
            conf_json.append({"seed": seed, "scope": scope, **mm})
            for i, tname in enumerate(CLASSES):
                for j, pname in enumerate(CLASSES):
                    conf_rows.append({
                        "candidate": CID, "seed": seed, "scope": scope,
                        "true_index": i, "true_class": tname,
                        "pred_index": j, "pred_class": pname,
                        "count": int(M[i, j]),
                        "true_support": int(M[i].sum()),
                        "row_share": float(M[i, j] / M[i].sum()) if M[i].sum() else None,
                    })
    pd.DataFrame(conf_rows).to_csv(OUT / "confusion_matrices.csv", index=False)
    write_json(OUT / "confusion_matrices.json", {
        "candidate": CID,
        "definition": "5x5 confusion matrix; row = true class, col = predicted class; counts are flows. "
                      "Class order: Normal, Scan, DoS/DDoS, BruteForce, WebAttack. "
                      "Per-run matrices are from saved final (best-epoch) predictions; OOF = fold_a + fold_b. "
                      "Offline flow-level only.",
        "class_order": CLASSES,
        "scopes": SCOPES,
        "matrices": conf_json,
    })

    # --------------------------------------- main table / class recall checks
    main = pd.read_csv(RUN / "m4a_main_table.csv")
    main["seed"] = main["seed"].astype(str)
    m4a_main = main[main["candidate"] == CID].copy()
    main_max_diff = 0.0
    main_rows_checked = 0
    for seed in SEEDS:
        for scope in SCOPES:
            row = m4a_main[(m4a_main["aggregation"] == "per_seed") & (m4a_main["seed"] == str(seed)) & (m4a_main["scope"] == scope)]
            assert len(row) == 1, (seed, scope)
            row = row.iloc[0]
            mm = matrix_metrics(matrices[(seed, scope)])
            main_rows_checked += 1
            diffs = [compare(row["accuracy"], mm["accuracy"]), compare(row["macro_f1"], mm["macro_f1_fixed5"])]
            for c in CLASSES:
                s = SUFFIX[c]
                diffs.append(compare(row[f"recall_{s}"], mm["recall"][c]))
                diffs.append(compare(row[f"precision_{s}"], mm["precision"][c]))
                diffs.append(compare(row[f"f1_{s}"], mm["f1"][c]))
                assert int(row[f"support_{s}"]) == mm["support"][c]
            bm = binary_metrics(matrices[(seed, scope)])
            diffs.append(compare(row["normal_fp_count"], bm["normal_to_attack"]))
            diffs.append(compare(row["normal_misclassification_rate"], bm["normal_fp_rate"]))
            main_max_diff = max(main_max_diff, max(diffs))
    # mean_of_3_seeds rows vs mean of per_seed rows
    mean_max_diff = 0.0
    mean_rows = 0
    for scope in SCOPES:
        ref = m4a_main[(m4a_main["aggregation"] == "mean_of_3_seeds") & (m4a_main["scope"] == scope)].iloc[0]
        per = m4a_main[(m4a_main["aggregation"] == "per_seed") & (m4a_main["scope"] == scope)]
        mean_rows += 1
        for col in ["accuracy", "macro_f1", "recall_Normal", "recall_Scan", "recall_DoS_DDoS",
                    "recall_BruteForce", "recall_WebAttack", "precision_Scan",
                    "f1_DoS_DDoS", "normal_fp_count", "normal_misclassification_rate"]:
            mean_max_diff = max(mean_max_diff, compare(ref[col], per[col].astype(float).mean()))
        for col in ["FTP_Patator_recall", "SSH_Patator_recall"]:
            if pd.notna(ref[col]):
                mean_max_diff = max(mean_max_diff, compare(ref[col], per[col].astype(float).mean()))
    check(checks, "B5_main_table_matches_recomputation",
          "M4-A m4a_main_table.csv per-seed rows (9) and mean_of_3_seeds rows (3) match recomputed confusion metrics",
          {"per_seed_rows": 9, "mean_rows": 3, "max_abs_diff": "<=1e-9"},
          {"per_seed_rows": main_rows_checked, "mean_rows": mean_rows,
           "max_abs_diff_per_seed": main_max_diff, "max_abs_diff_means": mean_max_diff},
          main_max_diff <= 1e-9 and mean_max_diff <= 1e-9 and main_rows_checked == 9 and mean_rows == 3)

    pfc = pd.read_csv(RUN / "m4a_per_fold_class_recall.csv")
    pfc["seed"] = pfc["seed"].astype(str)
    m4a_pfc = pfc[pfc["candidate"] == CID]
    pfc_max_diff = 0.0
    pfc_rows = 0
    for seed in SEEDS:
        for fold in FOLDS:
            mm = matrix_metrics(matrices[(seed, fold)])
            for c in CLASSES:
                row = m4a_pfc[(m4a_pfc["seed"] == str(seed)) & (m4a_pfc["fold"] == fold) & (m4a_pfc["class"] == c)]
                assert len(row) == 1, (seed, fold, c)
                row = row.iloc[0]
                pfc_rows += 1
                assert int(row["support"]) == mm["support"][c]
                pfc_max_diff = max(pfc_max_diff, compare(row["precision"], mm["precision"][c]),
                                   compare(row["recall"], mm["recall"][c]), compare(row["f1"], mm["f1"][c]),
                                   compare(row["accuracy"], mm["accuracy"]),
                                   compare(row["macro_f1"], mm["macro_f1_fixed5"]))
    check(checks, "B6_per_fold_class_recall_matches",
          "M4-A m4a_per_fold_class_recall.csv (30 rows) matches recomputed per-class P/R/F1/support/accuracy/Macro-F1",
          {"rows": 30, "max_abs_diff": "<=1e-9"},
          {"rows": pfc_rows, "max_abs_diff": pfc_max_diff},
          pfc_rows == 30 and pfc_max_diff <= 1e-9)

    # ------------------------------------------------ 117 expected diagnostics
    m3407b = matrices[(3407, "fold_b")]
    m2027a = matrices[(2027, "fold_a")]
    b3407b = binary_metrics(m3407b)
    b2027a = binary_metrics(m2027a)
    expected_117 = {
        "3407_fold_b": {
            "DoS_support": {"expected": 292989, "actual": int(m3407b[2].sum())},
            "DoS_pred_DoS_correct": {"expected": 347, "actual": int(m3407b[2, 2])},
            "DoS_pred_Scan": {"expected": 292642, "actual": int(m3407b[2, 1])},
            "DoS_pred_Normal": {"expected": 0, "actual": int(m3407b[2, 0])},
        },
        "2027_fold_a": {
            "DoS_support": {"expected": 11286, "actual": int(m2027a[2].sum())},
            "DoS_pred_Normal": {"expected": 11093, "actual": int(m2027a[2, 0])},
            "DoS_pred_BruteForce": {"expected": 193, "actual": int(m2027a[2, 3])},
            "DoS_pred_DoS_correct": {"expected": 0, "actual": int(m2027a[2, 2])},
        },
        "3407_fold_b_extra": {
            "Normal_support": {"expected": 165794, "actual": int(m3407b[0].sum())},
            "Normal_to_Scan": {"expected": 37211, "actual": int(m3407b[0, 1])},
            "Normal_FP_total": {"expected": 37760, "actual": int(m3407b[0, 1:].sum())},
            "Scan_precision": {"expected": 0.03266769612316043, "actual": float(mm_scan_precision(m3407b))},
            "Scan_pred_count": {"expected": 341928, "actual": int(m3407b[:, 1].sum())},
            "Scan_true_support": {"expected": 11170, "actual": int(m3407b[1].sum())},
        },
        "2027_fold_a_extra": {
            "DoS_to_Scan": {"expected": 0, "actual": int(m2027a[2, 1])},
            "DoS_to_Web": {"expected": 0, "actual": int(m2027a[2, 4])},
            "Normal_to_attack": {"expected": 0, "actual": int(m2027a[0, 1:].sum())},
        },
    }
    expected_ok = all(
        (abs(v["expected"] - v["actual"]) <= 1e-12 if isinstance(v["expected"], float) else v["expected"] == v["actual"])
        for group in expected_117.values() for v in group.values()
    )
    check(checks, "B7_expected_diagnostics_117",
          "All docs/117 section-1 expected 3407/B and 2027/A counts, normal->Scan, 3407/B normal FP and Scan precision match actual saved predictions exactly",
          expected_117, expected_117, expected_ok)

    # ------------------------------------------------------- binary table
    binary_rows: List[Dict[str, Any]] = []
    seed_binary: Dict[Any, Dict[str, Any]] = {}
    for seed in SEEDS:
        for scope in SCOPES:
            b = binary_metrics(matrices[(seed, scope)])
            mm = matrix_metrics(matrices[(seed, scope)])
            seed_binary[(seed, scope)] = {**b, "macro_f1_fixed5": mm["macro_f1_fixed5"], "accuracy": mm["accuracy"],
                                          "five_class_macro_f1": mm["macro_f1_fixed5"], "five_class_accuracy": mm["accuracy"]}
            binary_rows.append({"candidate": CID, "row_type": "seed_scope", "seed": str(seed), "fold": scope,
                                "five_class_macro_f1": mm["macro_f1_fixed5"],
                                "five_class_accuracy": mm["accuracy"], **b})
    binary_mean_rows: List[Dict[str, Any]] = []
    binary_mean: Dict[str, Dict[str, Any]] = {}
    for scope in ["OOF", "fold_a", "fold_b"]:
        keys = ["n_total", "attacks_total", "normal_total", "attack_correct", "attack_correct_rate",
                "attack_to_normal", "attack_miss_rate", "anomaly_recall", "attack_type_confusion",
                "attack_type_confusion_rate", "normal_to_attack", "normal_fp_rate", "normal_correct",
                "normal_correct_rate", "predicted_anomaly_total", "predicted_normal_total",
                "anomaly_precision", "binary_accuracy", "five_class_macro_f1", "five_class_accuracy"]
        agg = {k: float(np.mean([seed_binary[(s, scope)][k] for s in SEEDS])) for k in keys}
        binary_mean[scope] = agg
        binary_mean_rows.append({"candidate": CID, "row_type": "3seed_mean", "seed": "mean", "fold": scope, **agg})
    binary_df = pd.DataFrame(binary_rows + binary_mean_rows)
    binary_csv_cols = ["candidate", "row_type", "seed", "fold", "n_total", "attacks_total", "normal_total",
                       "attack_correct", "attack_correct_rate", "attack_to_normal", "attack_miss_rate",
                       "anomaly_recall", "attack_type_confusion", "attack_type_confusion_rate",
                       "normal_to_attack", "normal_fp_rate", "normal_correct", "normal_correct_rate",
                       "predicted_anomaly_total", "predicted_normal_total", "anomaly_precision",
                       "binary_accuracy", "five_class_accuracy", "five_class_macro_f1"]
    binary_df[binary_csv_cols].to_csv(OUT / "binary_anomaly_table.csv", index=False)
    write_json(OUT / "binary_anomaly_table.json", {
        "candidate": CID,
        "scope_note": "Offline flow-level only. No online alert threshold, grouping/dedup, or alert-level metric is applied. "
                      "Rows are the 704,192 OOF supervised flows / fold rows, not the 1,820,455 extended table.",
        "definitions": {
            "attack": "true class in {Scan, DoS/DDoS, BruteForce, WebAttack}; Normal is the only non-attack class",
            "anomaly_prediction": "predicted class != Normal (any of the four attack classes)",
            "attack_to_normal": "true attack, predicted Normal (anomaly miss); denominator = attacks_total",
            "attack_miss_rate": "attack_to_normal / attacks_total = 1 - anomaly_recall",
            "anomaly_recall": "true attack predicted as any attack class / attacks_total",
            "attack_correct_rate": "true attack predicted as its own class / attacks_total",
            "normal_to_attack": "true Normal predicted as any attack class (normal false positive); denominator = normal_total",
            "normal_fp_rate": "normal_to_attack / normal_total",
            "attack_type_confusion": "true attack predicted as a different attack class; denominator = attacks_total",
            "attack_type_confusion_rate": "attack_type_confusion / attacks_total",
            "identity": "attack_miss_rate + attack_correct_rate + attack_type_confusion_rate = 1; anomaly_recall = attack_correct_rate + attack_type_confusion_rate",
            "3seed_mean": "arithmetic mean of the three per-seed values; OOF is the primary scope (each seed pools fold_a+fold_b first). "
                          "fold_a/fold_b means are seed means within that fold. Denominators are constant across seeds, so rate means equal ratio of mean counts.",
            "predicted_anomaly_total": "rows predicted as any attack class (true attack or Normal)",
            "anomaly_precision": "attack_correct / (attack_correct + normal_to_attack)",
        },
        "rows": binary_rows,
        "three_seed_means": binary_mean_rows,
    })

    # ------------------------------------------------------ scan probability
    scan_overall: List[Dict[str, Any]] = []
    scan_by_class: List[Dict[str, Any]] = []
    for seed in SEEDS:
        p = preds[(seed, "fold_b")]
        total = int(len(p))
        true_scan_support = int((p["y"] == 1).sum())
        pred_scan_mask = p["pred"].to_numpy() == 1
        pred_scan_count = int(pred_scan_mask.sum())
        tp = int(((p["y"] == 1).to_numpy() & pred_scan_mask).sum())
        comp_counts = {CLASSES[i]: int((p["y"].to_numpy()[pred_scan_mask] == i).sum()) for i in range(5)}
        comp_share = {CLASSES[i]: (comp_counts[CLASSES[i]] / pred_scan_count if pred_scan_count else None) for i in range(5)}
        scan_overall.append({
            "seed": seed, "fold": "fold_b", "n": total,
            "best_epoch": int(results[(seed, "fold_b")]["best_epoch"]),
            "epochs_run": int(results[(seed, "fold_b")]["epochs_run"]),
            "true_scan_support": true_scan_support,
            "pred_scan_count": pred_scan_count,
            "pred_scan_share": pred_scan_count / total,
            "scan_tp": tp,
            "scan_precision": tp / pred_scan_count if pred_scan_count else None,
            "scan_recall": tp / true_scan_support if true_scan_support else None,
            "predicted_scan_true_composition_counts": comp_counts,
            "predicted_scan_true_composition_share": comp_share,
            "predicted_scan_wrong_share": 1.0 - (tp / pred_scan_count) if pred_scan_count else None,
        })
        for i, cname in enumerate(CLASSES):
            x = p[p["y"] == i]
            ps = x["p_Scan"].to_numpy(dtype=np.float64)
            pc = int((x["pred"] == 1).sum())
            scan_by_class.append({
                "seed": seed, "fold": "fold_b", "true_class": cname,
                "support": int(len(x)),
                "p_scan_mean": float(np.mean(ps)),
                "p_scan_median": float(np.median(ps)),
                "p_scan_p10": float(np.quantile(ps, 0.10)),
                "p_scan_p25": float(np.quantile(ps, 0.25)),
                "p_scan_p75": float(np.quantile(ps, 0.75)),
                "p_scan_p90": float(np.quantile(ps, 0.90)),
                "p_scan_p95": float(np.quantile(ps, 0.95)),
                "p_scan_min": float(np.min(ps)),
                "p_scan_max": float(np.max(ps)),
                "p_scan_ge_0_5_count": int((ps >= 0.5).sum()),
                "p_scan_ge_0_5_share": float((ps >= 0.5).mean()),
                "pred_scan_count": pc,
                "pred_scan_share_in_class": pc / len(x),
                "share_of_all_predicted_scan": (pc / pred_scan_count if pred_scan_count else None),
                "predicted_correctly_count": int((x["pred"] == i).sum()),
                "predicted_correctly_share": float((x["pred"] == i).mean()),
            })
    scan_df = pd.DataFrame(scan_by_class)
    scan_df.to_csv(OUT / "scan_probability_fold_b.csv", index=False)
    write_json(OUT / "scan_probability_fold_b.json", {
        "candidate": CID,
        "scope_note": "fold_b only, same-fold seed comparison (42, 2027, 3407); offline flow-level. "
                      "Probabilities are the saved final per-row probabilities from the selected best-epoch state "
                      "(best_epoch: 42->9, 2027->4, 3407->1 by the pre-registered pooled Macro-F1 early-stopping rule). "
                      "These are not same-epoch snapshots.",
        "source_files": [f"results/p2/m4a_20261230_1640/predictions/per_run/{CID}/fold_b_seed_{s}.parquet" for s in SEEDS],
        "probability_source": "saved per-row p_Scan (float32) from best-state predictions; cast to float64 for quantiles",
        "quantile_method": "numpy.quantile linear interpolation (default); no binning; p90 = 90th percentile",
        "scan_prediction_rule": "pred == argmax of the five saved probabilities (not p_Scan >= 0.5); p_Scan >= 0.5 counts are also reported",
        "class_order": CLASSES,
        "overall": scan_overall,
        "by_true_class": scan_by_class,
    })

    # ------------------------------------------- DoS activity breakdown
    dos_rows: List[Dict[str, Any]] = []
    for seed in SEEDS:
        for fold in FOLDS:
            p = preds[(seed, fold)]
            d = p[p["y"] == 2]
            for act in sorted(d["activity"].unique()):
                g = d[d["activity"] == act]
                counts = {CLASSES[j]: int((g["pred"] == j).sum()) for j in range(5)}
                dos_rows.append({
                    "seed": seed, "fold": fold, "true_class": "DoS/DDoS", "activity": act,
                    "n": int(len(g)),
                    "n_to_Normal": counts["Normal"], "n_to_Scan": counts["Scan"],
                    "n_to_DoS_DDoS": counts["DoS/DDoS"], "n_to_BruteForce": counts["BruteForce"],
                    "n_to_WebAttack": counts["WebAttack"],
                    "dos_recall": counts["DoS/DDoS"] / len(g),
                    "share_to_Normal": counts["Normal"] / len(g),
                    "share_to_Scan": counts["Scan"] / len(g),
                    "share_to_BruteForce": counts["BruteForce"] / len(g),
                })
    pd.DataFrame(dos_rows).to_csv(OUT / "dos_activity_breakdown.csv", index=False)

    # ----------------------------------------------------- epoch logs
    epoch_rows: List[Dict[str, Any]] = []
    run_verif_rows: List[Dict[str, Any]] = []
    epoch_verif: Dict[str, Any] = {}
    for seed in SEEDS:
        for fold in FOLDS:
            r = results[(seed, fold)]
            lg = logs[(seed, fold)]
            pred_path = RUN / f"predictions/per_run/{CID}/{fold}_seed_{seed}.parquet"
            log_path = RUN / f"logs/{CID}/{fold}_seed_{seed}.jsonl"
            log_sha_ok = file_sha256(log_path) == r.get("log_sha256")
            pred_sha_ok = file_sha256(pred_path) == r.get("predictions_sha256")
            # recompute best epoch from log using the pre-registered rule
            best_sel = -float("inf")
            best_ep = None
            bad = 0
            improved_epochs: List[int] = []
            for e in lg:
                sel = float(e["selector_value"])
                if sel > best_sel + 1e-5:
                    best_sel = sel
                    best_ep = int(e["epoch"])
                    bad = 0
                    improved_epochs.append(int(e["epoch"]))
                else:
                    bad += 1
            best_ok = (best_ep == int(r["best_epoch"]) and abs(best_sel - float(r["best_selector_value"])) <= 1e-12)
            count_ok = len(lg) == int(r["epochs_run"])
            epoch_num_ok = [int(e["epoch"]) for e in lg] == list(range(1, len(lg) + 1))
            # final_pooled must equal the validation block at the selected best epoch.
            # The result JSON stores per-class fields under final_pooled["per_class"][c],
            # whereas the epoch log stores flattened per_class_recall/precision/f1.
            best_log = lg[int(r["best_epoch"]) - 1]["val"]["pooled"]
            final_pooled = r["final_pooled"]
            fp_norm = {
                "accuracy": final_pooled["accuracy"],
                "macro_f1_fixed5": final_pooled["macro_f1_fixed5"],
                "macro_f1_present": final_pooled["macro_f1_present"],
                "macro_recall_present": final_pooled["macro_recall_present"],
                "worst_class_recall": final_pooled["worst_class_recall"],
                "per_class_recall": {c: final_pooled["per_class"][c]["recall"] for c in CLASSES},
                "per_class_precision": {c: final_pooled["per_class"][c]["precision"] for c in CLASSES},
                "per_class_f1": {c: final_pooled["per_class"][c]["f1"] for c in CLASSES},
                "support": {c: final_pooled["support"][c] for c in CLASSES},
                "pred_counts": {c: final_pooled["pred_counts"][c] for c in CLASSES},
                "pred_share": {c: final_pooled["pred_share"][c] for c in CLASSES},
            }
            log_norm = {k: best_log[k] for k in fp_norm}
            fp_ok = True
            fp_diff = 0.0
            for key in fp_norm:
                a, b = fp_norm[key], log_norm[key]
                if isinstance(a, dict):
                    for c in CLASSES:
                        if a[c] is None or b[c] is None:
                            fp_ok = fp_ok and (a[c] is None and b[c] is None)
                        else:
                            fp_diff = max(fp_diff, compare(a[c], b[c]))
                            fp_ok = fp_ok and compare(a[c], b[c]) <= 1e-12
                else:
                    fp_diff = max(fp_diff, compare(a, b))
                    fp_ok = fp_ok and compare(a, b) <= 1e-12
            for e in lg:
                p = e["val"]["pooled"]
                row = {
                    "seed": seed, "fold": fold,
                    "best_epoch": int(r["best_epoch"]), "epochs_run": int(r["epochs_run"]),
                    "epoch": int(e["epoch"]),
                    "selector_name": e["selector_name"],
                    "selector_value": float(e["selector_value"]),
                    "improved": bool(e["improved"]),
                    "best_epoch_so_far": int(e["best_epoch_so_far"]),
                    "bad_epochs": int(e["bad_epochs"]),
                    "train_loss_sup_weighted": float(e["train_loss_sup_weighted"]),
                    "train_loss_graph_mean": float(e["train_loss_graph_mean"]),
                    "val_accuracy": float(p["accuracy"]),
                    "val_macro_f1_fixed5": float(p["macro_f1_fixed5"]),
                    "val_worst_class_recall": float(p["worst_class_recall"]),
                }
                for c in CLASSES:
                    s = SUFFIX[c]
                    row[f"val_recall_{s}"] = float(p["per_class_recall"][c])
                    row[f"val_precision_{s}"] = float(p["per_class_precision"][c])
                    row[f"val_f1_{s}"] = float(p["per_class_f1"][c])
                    row[f"val_pred_count_{s}"] = int(p["pred_counts"][c])
                    row[f"val_pred_share_{s}"] = float(p["pred_share"][c])
                epoch_rows.append(row)
            rv = {
                "seed": seed, "fold": fold,
                "best_epoch_result": int(r["best_epoch"]),
                "epochs_run_result": int(r["epochs_run"]),
                "n_log_entries": len(lg),
                "best_epoch_from_log": best_ep,
                "best_selector_from_log": float(best_sel),
                "best_selector_result": float(r["best_selector_value"]),
                "stop_reason_result": r.get("stop_reason"),
                "improved_epochs": ";".join(str(x) for x in improved_epochs),
                "log_sha_match": log_sha_ok,
                "predictions_sha_match": pred_sha_ok,
                "final_pooled_equals_log_at_best_epoch": fp_ok,
                "final_pooled_vs_best_log_max_abs_diff": fp_diff,
                "final_pooled_macro_f1": float(r["final_pooled"]["macro_f1_fixed5"]),
                "final_pooled_accuracy": float(r["final_pooled"]["accuracy"]),
                "best_epoch_is_1": int(r["best_epoch"]) == 1,
            }
            run_verif_rows.append(rv)
            epoch_verif[f"fold_{'a' if fold == 'fold_a' else 'b'}_seed_{seed}"] = {
                **rv, "count_ok": count_ok, "epoch_numbering_ok": epoch_num_ok,
                "best_ok": best_ok,
            }
            check(checks, f"B8_epoch_rule_{fold}_{seed}",
                  f"{fold} seed {seed}: recomputed best epoch from logs, epochs_run, final_pooled == log at best epoch, hashes",
                  {"best_epoch": int(r["best_epoch"]), "epochs_run": int(r["epochs_run"]), "best_selector": float(r["best_selector_value"]),
                   "final_equals_log_at_best": True, "log_sha_match": True, "pred_sha_match": True},
                  {"best_epoch": best_ep, "epochs_run": len(lg), "best_selector": float(best_sel),
                   "final_equals_log_at_best": fp_ok, "fp_max_abs_diff": fp_diff,
                   "log_sha_match": log_sha_ok, "pred_sha_match": pred_sha_ok},
                  best_ok and count_ok and epoch_num_ok and fp_ok and log_sha_ok and pred_sha_ok)
    pd.DataFrame(epoch_rows).to_csv(OUT / "epoch_log_summary.csv", index=False)
    pd.DataFrame(run_verif_rows).to_csv(OUT / "run_epoch_verification.csv", index=False)

    b3407_epochs = [e for e in epoch_rows if e["seed"] == 3407 and e["fold"] == "fold_b"]
    b3407_check = {
        "best_epoch_result": int(results[(3407, "fold_b")]["best_epoch"]),
        "epochs_run_result": int(results[(3407, "fold_b")]["epochs_run"]),
        "stop_reason": results[(3407, "fold_b")].get("stop_reason"),
        "log_epochs": len(logs[(3407, "fold_b")]),
        "improved_epochs": [e["epoch"] for e in b3407_epochs if e["improved"]],
        "epoch1_pooled_macro_f1": b3407_epochs[0]["val_macro_f1_fixed5"],
        "epoch1_DoS_recall": b3407_epochs[0]["val_recall_DoS_DDoS"],
        "epoch1_pred_scan_share": b3407_epochs[0]["val_pred_share_Scan"],
        "epoch1_pred_scan_precision": b3407_epochs[0]["val_precision_Scan"],
        "epoch1_Scan_recall": b3407_epochs[0]["val_recall_Scan"],
        "epoch7_pooled_macro_f1": b3407_epochs[-1]["val_macro_f1_fixed5"],
        "epoch7_DoS_recall": b3407_epochs[-1]["val_recall_DoS_DDoS"],
        "epoch7_pred_scan_share": b3407_epochs[-1]["val_pred_share_Scan"],
        "non_improving_epochs": [e["epoch"] for e in b3407_epochs if not e["improved"]],
        "bad_epochs_trajectory": [e["bad_epochs"] for e in b3407_epochs],
        "best_epoch_so_far_trajectory": [e["best_epoch_so_far"] for e in b3407_epochs],
        "best_selector_trajectory": [e["selector_value"] for e in b3407_epochs],
        "all_6_best_epochs": {f"{'a' if f == 'fold_a' else 'b'}_{s}": int(results[(s, f)]["best_epoch"]) for s in SEEDS for f in FOLDS},
        "all_6_epochs_run": {f"{'a' if f == 'fold_a' else 'b'}_{s}": int(results[(s, f)]["epochs_run"]) for s in SEEDS for f in FOLDS},
    }
    check(checks, "B9_3407_fold_b_best_epoch_1",
          "3407/fold_b: best_epoch=1, epochs_run=7, early_stop, only epoch 1 improved; epochs 2-7 non-improving; final predictions are epoch-1 state",
          {"best_epoch": 1, "epochs_run": 7, "improved_epochs": [1], "non_improving_epochs": [2, 3, 4, 5, 6, 7]},
          {"best_epoch": b3407_check["best_epoch_result"], "epochs_run": b3407_check["epochs_run_result"],
           "stop_reason": b3407_check["stop_reason"], "improved_epochs": b3407_check["improved_epochs"],
           "non_improving_epochs": b3407_check["non_improving_epochs"]},
          b3407_check["best_epoch_result"] == 1 and b3407_check["epochs_run_result"] == 7
          and b3407_check["stop_reason"] == "early_stop" and b3407_check["improved_epochs"] == [1]
          and b3407_check["non_improving_epochs"] == [2, 3, 4, 5, 6, 7]
          and b3407_check["epoch1_pooled_macro_f1"] == results[(3407, "fold_b")]["final_pooled"]["macro_f1_fixed5"])

    # --------------------------------------- probability availability check
    parquet_files = sorted(str(p.relative_to(ROOT)) for p in RUN.rglob("*.parquet"))
    per_epoch_named = [p for p in parquet_files if "epoch" in Path(p).name.lower()]
    log_keys: set = set()
    for seed in SEEDS:
        for fold in FOLDS:
            for e in logs[(seed, fold)]:
                log_keys.update(e.keys())
                log_keys.update("val.pooled." + k for k in e["val"]["pooled"].keys())
    prob_like_keys = sorted(k for k in log_keys if any(t in k.lower() for t in ["p_scan", "prob", "proba", "p_normal", "p_dos", "p_brute", "p_web"]))
    pred_cols = sorted(set().union(*[set(p.columns) for p in preds.values()]))
    epoch_col_in_preds = [c for c in pred_cols if "epoch" in c.lower()]
    extended_cols = list(pd.read_parquet(RUN / "extended_predictions.parquet").columns)
    availability = {
        "question": "Are per-epoch per-row probabilities (and hence a per-epoch probability trajectory or per-epoch 5x5 confusion matrices) available?",
        "answer": "No. Only final selected-best-epoch per-row probabilities and OOF probabilities exist; logs contain per-epoch aggregate metrics only.",
        "evidence": {
            "parquet_files_under_run": parquet_files,
            "per_epoch_row_level_parquet_files": per_epoch_named,
            "prediction_parquet_counts": {"per_run": 6, "oof": 3, "extended_final_class_only": 1},
            "per_run_prediction_columns": pred_cols,
            "epoch_column_in_predictions": epoch_col_in_preds,
            "extended_predictions_columns": extended_cols,
            "extended_predictions_note": "1,820,455 rows x 3 seeds of final predicted class only (columns 42/2027/3407); no probabilities, no epoch, outside the 704,192 OOF main scope",
            "checkpoint_files": sorted(str(p.relative_to(ROOT)) for p in RUN.rglob("*.pt")),
            "checkpoint_note": "6 best-state state_dict files only (torch.save(best_state) in m3_models.train_torch_candidate); no optimizer/epoch snapshots, no probabilities",
            "log_files": sorted(str(p.relative_to(ROOT)) for p in RUN.rglob("*.jsonl")),
            "per_epoch_log_keys": sorted(log_keys),
            "per_epoch_probability_like_keys": prob_like_keys,
            "per_epoch_fields_available": ["per-class recall", "per-class precision", "per-class F1", "support",
                                           "pred_counts", "pred_share", "accuracy", "macro_f1_fixed5", "worst_class_recall",
                                           "train losses", "selector_value", "improved", "best_epoch_so_far", "bad_epochs",
                                           "gradient aggregate summaries", "dos_collapse trajectories"],
            "per_epoch_fields_missing": ["per-row p_Normal/p_Scan/p_DoS-DDoS/p_BruteForce/p_WebAttack for epochs 1..7",
                                         "per-epoch p_Scan medians/p90/per-class probability quantiles",
                                         "per-epoch full 5x5 confusion matrix (logs give margins/diagonal, not off-diagonal cells)",
                                         "per-epoch per-row predictions"],
            "source_code_evidence": {
                "scripts/p2/m3_models.py": "train_torch_candidate appends only aggregate blocks to logs (per-class recall/precision/F1/support/pred_counts/pred_share and gradient summaries); after reloading best_state it builds final per-row predictions once (final_val -> _build_predictions).",
                "scripts/p2/m3_train.py": "run_one_task writes logs, one per-run prediction parquet, one best checkpoint and one result JSON per task; no per-epoch prediction artifacts.",
            },
        },
        "consequences": [
            "The saved 3407/B per-row probabilities are epoch-1 probabilities because best_epoch=1.",
            "A per-epoch probability trajectory for 3407/B (or any run) cannot be reconstructed from saved artifacts.",
            "Per-epoch aggregate trajectories (pred_share, recall, precision, Macro-F1) are available and reproducible from logs.",
            "This diagnostic does not retrain or re-run inference to obtain missing per-epoch probabilities.",
        ],
    }
    write_json(OUT / "probability_availability.json", availability)
    check(checks, "B10_no_per_epoch_probabilities",
          "No per-epoch per-row probabilities, per-epoch parquet or per-epoch off-diagonal confusion are present in the M4-A run",
          {"per_epoch_row_level_parquet_files": [], "per_epoch_probability_like_log_keys": []},
          {"per_epoch_row_level_parquet_files": per_epoch_named, "per_epoch_probability_like_log_keys": prob_like_keys,
           "n_parquet_files": len(parquet_files)},
          not per_epoch_named and not prob_like_keys and len(parquet_files) == 10)

    # --------------------------------------------- cross-check 116A audit
    sibling_checks: Dict[str, Any] = {"sibling_present": SIBLING.exists()}
    if (SIBLING / "binary.csv").exists():
        sb = pd.read_csv(SIBLING / "binary.csv")
        sb = sb[sb["model"] == CID]
        diffs: List[float] = []
        compared = 0
        for _, row in sb.iterrows():
            s = int(row["seed"])
            sc = str(row["fold"])
            M = matrices[(s, sc)]
            b = binary_metrics(M)
            diffs.extend([
                compare(row["attack_recall"], b["anomaly_recall"]),
                compare(row["normal_fp"], b["normal_fp_rate"]),
                compare(row["dos_to_normal"], M[2, 0]),
                compare(row["dos_to_scan"], M[2, 1]),
                compare(row["dos_to_dos"], M[2, 2]),
                compare(row["dos_to_bf"], M[2, 3]),
                compare(row["dos_to_web"], M[2, 4]),
                compare(row["scan_precision"], mm_scan_precision(M)),
            ])
            compared += 1
        sibling_checks["binary_csv"] = {"rows_compared": compared, "expected_rows": 9,
                                        "max_abs_diff": max(diffs) if diffs else None}
        check(checks, "B11_116a_binary_csv_matches",
              "116A binary.csv M4A rows (9) match recomputed anomaly recall, normal FP rate, DoS destination counts and Scan precision",
              {"rows": 9, "max_abs_diff": "<=1e-9"},
              sibling_checks["binary_csv"], compared == 9 and max(diffs) <= 1e-9)
    if (SIBLING / "recomputed.csv").exists():
        sr = pd.read_csv(SIBLING / "recomputed.csv")
        sr = sr[(sr["candidate"] == CID) & (sr["mode"] == "flow")]
        diffs = []
        compared = 0
        for _, row in sr.iterrows():
            s = int(row["seed"])
            sc = str(row["scope"])
            M = matrices[(s, sc)]
            mm = matrix_metrics(M)
            diffs.extend([
                compare(row["macro_f1"], mm["macro_f1_fixed5"]),
                compare(row["accuracy"], mm["accuracy"]),
                compare(row["DoS_recall"], mm["recall"]["DoS/DDoS"]),
                compare(row["BF_recall"], mm["recall"]["BruteForce"]),
                compare(row["normal_FP_rate"], 1.0 - mm["recall"]["Normal"]),
            ])
            compared += 1
        sibling_checks["recomputed_csv"] = {"rows_compared": compared, "expected_rows": 9,
                                            "max_abs_diff": max(diffs) if diffs else None}
        check(checks, "B12_116a_recomputed_csv_matches",
              "116A recomputed.csv flow-level M4A rows (9) match recomputed Macro-F1, accuracy, DoS/BF recall and normal FP rate",
              {"rows": 9, "max_abs_diff": "<=1e-9"},
              sibling_checks["recomputed_csv"], compared == 9 and max(diffs) <= 1e-9)

    # --------------------------------------------- 116/116A errata evidence
    inter_sum = pd.read_csv(RUN / "m4a_interaction_summary.csv")
    inter_lines = (RUN / "m4a_interaction_summary.csv").read_text(encoding="utf-8").splitlines()
    inter_cells = pd.read_csv(RUN / "m4a_interaction_cells.csv")
    macro_cells = inter_cells[inter_cells["metric"] == "macro_f1"]
    dos_cells = inter_cells[inter_cells["metric"] == "DoS_recall"]
    macro_pos = [{"seed": int(r["seed"]), "fold": r["fold"], "interaction": float(r["interaction"])}
                 for _, r in macro_cells[macro_cells["interaction"] > 0].iterrows()]
    macro_neg = [{"seed": int(r["seed"]), "fold": r["fold"], "interaction": float(r["interaction"])}
                 for _, r in macro_cells[macro_cells["interaction"] < 0].iterrows()]
    dos_pos = [{"seed": int(r["seed"]), "fold": r["fold"], "interaction": float(r["interaction"])}
               for _, r in dos_cells[dos_cells["interaction"] > 0].iterrows()]
    both_pos = sorted(set((d["seed"], d["fold"]) for d in macro_pos) & set((d["seed"], d["fold"]) for d in dos_pos))
    macro_map = {(r["seed"], r["fold"]): float(r["interaction"]) for _, r in macro_cells.iterrows()}
    dos_map = {(r["seed"], r["fold"]): float(r["interaction"]) for _, r in dos_cells.iterrows()}
    ssh_rows = inter_sum[(inter_sum["metric"] == "SSH_recall") & (inter_sum["scope"] == "fold_b")]
    ssh = ssh_rows.iloc[0]
    ssh_vals = {"C0": float(ssh["C0"]), "C1": float(ssh["C1"]), "C4": float(ssh["C4"]), "M4A": float(ssh["M4A"]),
                "interaction": float(ssh["interaction"])}
    # direct model differences on pooled OOF, per-seed means (m4a_main_table mean_of_3_seeds OOF)
    mean_oof = m4a_main[(m4a_main["aggregation"] == "mean_of_3_seeds") & (m4a_main["scope"] == "OOF")]
    means = {str(r["candidate"]): r for _, r in mean_oof.iterrows()}
    # candidate rows exist in m4a_main; for the other candidates read from full main table
    mean_oof_all = main[(main["aggregation"] == "mean_of_3_seeds") & (main["scope"] == "OOF")]
    means = {str(r["candidate"]): r for _, r in mean_oof_all.iterrows()}
    cands = ["C0-GAT", "C1-shuffle", "C4-zero-service-attrs", CID]

    def mean_metric(cand: str, col: str) -> float:
        return float(means[cand][col])

    direct = {}
    for metric, col in [("macro_f1", "macro_f1"), ("accuracy", "accuracy"), ("DoS_recall", "recall_DoS_DDoS"),
                        ("BF_recall", "recall_BruteForce"), ("FTP_recall", "FTP_Patator_recall"),
                        ("SSH_recall", "SSH_Patator_recall"), ("normal_FP_rate", "normal_misclassification_rate")]:
        vals = {c: mean_metric(c, col) for c in cands}
        direct[metric] = {
            "C0": vals["C0-GAT"], "C1": vals["C1-shuffle"], "C4": vals["C4-zero-service-attrs"], "M4A": vals[CID],
            "M4A_minus_C0": vals[CID] - vals["C0-GAT"],
            "M4A_minus_C1": vals[CID] - vals["C1-shuffle"],
            "M4A_minus_C4": vals[CID] - vals["C4-zero-service-attrs"],
            "interaction_M4A_minus_C4_minus_C1_plus_C0": vals[CID] - vals["C4-zero-service-attrs"] - vals["C1-shuffle"] + vals["C0-GAT"],
        }
    all6_macro = inter_sum[(inter_sum["scope"] == "all_6_cells") & (inter_sum["metric"] == "macro_f1")].iloc[0]
    all6_dos = inter_sum[(inter_sum["scope"] == "all_6_cells") & (inter_sum["metric"] == "DoS_recall")].iloc[0]
    # recognition vs anomaly miss
    recog = {}
    for label, M in [("3407_fold_b", m3407b), ("2027_fold_a", m2027a)]:
        b = binary_metrics(M)
        recog[label] = {
            "DoS_support": int(M[2].sum()),
            "DoS_correct": int(M[2, 2]), "DoS_correct_rate": float(M[2, 2] / M[2].sum()),
            "DoS_to_Normal": int(M[2, 0]), "DoS_to_Scan": int(M[2, 1]),
            "DoS_to_BruteForce": int(M[2, 3]),
            "attacks_total": b["attacks_total"], "attack_to_normal": b["attack_to_normal"],
            "attack_miss_rate": b["attack_miss_rate"], "anomaly_recall": b["anomaly_recall"],
            "type_confusion": b["attack_type_confusion"], "type_confusion_rate": b["attack_type_confusion_rate"],
            "normal_total": b["normal_total"], "normal_to_attack": b["normal_to_attack"],
            "normal_fp_rate": b["normal_fp_rate"],
        }
    run_counts = {"seeds": 3, "folds": 2, "training_runs": 6,
                  "result_jsons": len(list((RUN / f"results/{CID}").glob("*.json"))),
                  "logs": len(list((RUN / f"logs/{CID}").glob("*.jsonl"))),
                  "per_run_predictions": len(list((RUN / f"predictions/per_run/{CID}").glob("*.parquet"))),
                  "checkpoints": len(list((RUN / f"checkpoints/{CID}").glob("*.pt"))),
                  "interaction_cells": int(len(macro_cells))}
    correction_evidence = {
        "scope_note": "Evidence for docs/116B errata. All numbers recomputed from frozen M4-A artifacts; no values in docs/116 were altered.",
        "interaction_summary_rows": {
            "csv_data_rows": int(len(inter_sum)), "csv_header_rows": 1, "csv_total_lines": len(inter_lines),
            "expected_117": 22, "note": "22 data rows + 1 header = 23 lines; not 24 (docs/116 line 146) and not 21.",
            "csv_columns": list(inter_sum.columns),
            "cells_rows": int(len(inter_cells)),
        },
        "macro_f1_interaction_cells": {
            "values": {f"{s}_{f}": v for (s, f), v in sorted(macro_map.items())},
            "positive": macro_pos, "negative": macro_neg,
            "n_positive": len(macro_pos), "n_negative": len(macro_neg),
        },
        "DoS_interaction_cells": {
            "values": {f"{s}_{f}": v for (s, f), v in sorted(dos_map.items())},
            "positive": dos_pos, "n_positive": len(dos_pos),
        },
        "both_macro_and_DoS_interaction_positive": [f"{s}_{f}" for s, f in both_pos],
        "SSH_recall_fold_b": {
            "values": ssh_vals,
            "M4A_gt_C4": ssh_vals["M4A"] > ssh_vals["C4"],
            "M4A_lt_C1": ssh_vals["M4A"] < ssh_vals["C1"],
            "M4A_minus_C4": ssh_vals["M4A"] - ssh_vals["C4"],
            "M4A_minus_C1": ssh_vals["M4A"] - ssh_vals["C1"],
            "C1_minus_C4": ssh_vals["C1"] - ssh_vals["C4"],
            "note": "SSH recall compares direct model values; interaction is (M4A-C4)-(C1-C0), a different quantity.",
        },
        "direct_model_differences_oof_seed_mean": direct,
        "interaction_all_6_cells": {
            "macro_f1": float(all6_macro["interaction"]),
            "DoS_recall": float(all6_dos["interaction"]),
            "note": "docs/116's -0.09907 is the equal-weight 6 seed x fold cell interaction; pooling folds first per seed gives -0.090306 (116A). Both are negative; direct M4A-C4 = -0.091390 is a different quantity.",
        },
        "run_counts_wording": {
            **run_counts,
            "correct_wording": "三个种子、两折、共六次训练（3 seeds x 2 folds = 6 runs）",
            "not": "六个种子 / 六个 seed",
        },
        "DoSed_recognition_vs_anomaly_miss": recog,
    }
    write_json(OUT / "correction_evidence.json", correction_evidence)
    check(checks, "B13_interaction_summary_rows_22",
          "m4a_interaction_summary.csv has 22 data rows + 1 header = 23 lines (not 21, not 24); 42 cell rows",
          {"data_rows": 22, "header_rows": 1, "total_lines": 23, "cells_rows": 42},
          {"data_rows": len(inter_sum), "header_rows": 1, "total_lines": len(inter_lines), "cells_rows": len(inter_cells)},
          len(inter_sum) == 22 and len(inter_lines) == 23 and len(inter_cells) == 42)
    check(checks, "B14_macro_interaction_2pos_4neg",
          "Macro-F1 interaction: 2 positive (42/fold_b +0.1534, 3407/fold_a +0.0033), 4 negative; only 42/fold_b also has positive DoS interaction",
          {"positive": [{"seed": 42, "fold": "fold_b"}, {"seed": 3407, "fold": "fold_a"}], "n_positive": 2, "n_negative": 4,
           "both_macro_and_DoS_positive": ["42_fold_b"]},
          {"positive": macro_pos, "n_positive": len(macro_pos), "n_negative": len(macro_neg),
           "DoS_positive": dos_pos, "both": correction_evidence["both_macro_and_DoS_interaction_positive"]},
          len(macro_pos) == 2 and len(macro_neg) == 4
          and sorted((d["seed"], d["fold"]) for d in macro_pos) == [(42, "fold_b"), (3407, "fold_a")]
          and correction_evidence["both_macro_and_DoS_interaction_positive"] == ["42_fold_b"])
    check(checks, "B15_SSH_recall_ordering",
          "SSH recall: M4A 0.31875 > C4 0.05794 and < C1 0.81335; interaction -0.49155 is distinct from direct differences",
          {"M4A": 0.3187496467130179, "C4": 0.05793906506133062, "C1": 0.813351421626816,
           "order": "C4 < M4A < C1", "M4A_minus_C4": 0.2608105816516873, "M4A_minus_C1": -0.49460177491379803},
          {"M4A": ssh_vals["M4A"], "C4": ssh_vals["C4"], "C1": ssh_vals["C1"],
           "order": "C4 < M4A < C1" if ssh_vals["C4"] < ssh_vals["M4A"] < ssh_vals["C1"] else "other",
           "M4A_minus_C4": ssh_vals["M4A"] - ssh_vals["C4"], "M4A_minus_C1": ssh_vals["M4A"] - ssh_vals["C1"]},
          ssh_vals["C4"] < ssh_vals["M4A"] < ssh_vals["C1"]
          and abs((ssh_vals["M4A"] - ssh_vals["C4"]) - 0.2608105816516873) <= 1e-12
          and abs((ssh_vals["M4A"] - ssh_vals["C1"]) - (-0.49460177491379803)) <= 1e-12)
    check(checks, "B16_three_seeds_two_folds_six_runs",
          "Run counts: 3 seeds x 2 folds = 6 training runs, 6 result JSON, 6 logs, 6 per-run predictions, 6 checkpoints; 6 interaction cells",
          {"seeds": 3, "folds": 2, "runs": 6, "result_jsons": 6, "logs": 6, "per_run_predictions": 6, "checkpoints": 6, "cells": 6},
          run_counts, run_counts["training_runs"] == 6 and run_counts["result_jsons"] == 6
          and run_counts["logs"] == 6 and run_counts["per_run_predictions"] == 6
          and run_counts["checkpoints"] == 6 and run_counts["interaction_cells"] == 6)

    # ------------------------------------- recognition vs anomaly miss check
    r3407 = recog["3407_fold_b"]
    r2027 = recog["2027_fold_a"]
    check(checks, "B17_recognition_vs_anomaly_miss",
          "Separate DoS type recognition from anomaly miss: 3407/B is 94.48% attack type confusion with 99.96% anomaly recall; 2027/A is 25.81% attack miss (DoS->Normal 11,093) with 0.42% type confusion",
          {"3407_fold_b": {"DoS_correct": 347, "DoS_to_Scan": 292642, "DoS_to_Normal": 0,
                           "anomaly_recall": 0.9995815886114857, "attack_to_normal": 130,
                           "type_confusion": 293547, "type_confusion_rate": 0.944795, "normal_to_attack": 37760,
                           "normal_fp_rate": 0.22775251215363643},
           "2027_fold_a": {"DoS_to_Normal": 11093, "DoS_to_BruteForce": 193, "DoS_correct": 0,
                           "attack_to_normal": 11819, "attack_miss_rate": 0.258085, "anomaly_recall": 0.741915,
                           "type_confusion": 193, "type_confusion_rate": 0.004214, "normal_to_attack": 0}},
          {"3407_fold_b": {k: r3407[k] for k in ["DoS_correct", "DoS_to_Scan", "DoS_to_Normal", "anomaly_recall",
                                                 "attack_to_normal", "type_confusion", "type_confusion_rate",
                                                 "normal_to_attack", "normal_fp_rate"]},
           "2027_fold_a": {k: r2027[k] for k in ["DoS_to_Normal", "DoS_to_BruteForce", "DoS_correct",
                                                 "attack_to_normal", "attack_miss_rate", "anomaly_recall",
                                                 "type_confusion", "type_confusion_rate", "normal_to_attack"]}},
          r3407["DoS_correct"] == 347 and r3407["DoS_to_Scan"] == 292642 and r3407["DoS_to_Normal"] == 0
          and abs(r3407["anomaly_recall"] - 0.9995815886114857) <= 1e-12
          and r3407["attack_to_normal"] == 130 and r3407["type_confusion"] == 293547
          and r3407["normal_to_attack"] == 37760
          and r2027["DoS_to_Normal"] == 11093 and r2027["DoS_to_BruteForce"] == 193
          and r2027["DoS_correct"] == 0 and r2027["type_confusion"] == 193
          and r2027["normal_to_attack"] == 0)

    # ------------------------------------------- binary identities check
    max_identity_diff = 0.0
    for seed in SEEDS:
        for scope in SCOPES:
            b = binary_metrics(matrices[(seed, scope)])
            max_identity_diff = max(max_identity_diff,
                                    abs(b["attack_miss_rate"] + b["anomaly_recall"] - 1.0),
                                    abs(b["anomaly_recall"] - b["attack_correct_rate"] - b["attack_type_confusion_rate"]),
                                    abs(b["normal_correct_rate"] + b["normal_fp_rate"] - 1.0))
    check(checks, "B18_binary_identities",
          "Binary identities hold for all 9 seed x scope rows: miss + anomaly recall = 1; anomaly recall = correct rate + type-confusion rate; normal correct + FP = 1",
          {"max_abs_diff": "<=1e-12"}, {"max_abs_diff": max_identity_diff}, max_identity_diff <= 1e-12)

    # ------------------------------------------------- write verification
    failed = [c for c in checks if not c["passed"]]
    verification = {
        "candidate": CID,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_checks": len(checks),
        "n_passed": len(checks) - len(failed),
        "n_failed": len(failed),
        "all_passed": len(failed) == 0,
        "checks": checks,
        "sibling_116a_cross_check": sibling_checks,
    }
    write_json(OUT / "verification.json", verification)

    # --------------------------------------------------------- reproduce doc
    run_commands = "\n".join([
        "# 116B 复现命令（M4-A 勘误与分类诊断）",
        "",
        "在项目根目录执行（只读冻结产物，只写本目录；不训练、不加载权重、不改 docs/116）：",
        "",
        "```bash",
        ".venv/bin/python -B results/p2/116b_m4a_diag_20261230_1930/diagnose.py",
        "```",
        "",
        "脚本读取：",
        "",
        "- `results/p2/m4a_20261230_1640/`：6 个 per-run 预测、3 个 OOF 预测、6 个 result JSON、6 个逐轮日志、6 个检查点/顺序轨迹（仅哈希）、汇总 CSV/JSON；",
        "- `results/p2/m3_20261230_1400/` 与 `configs/p2/m3_*.yaml/csv`：只读校验和/哈希复核；",
        "- 文档 `docs/116`、`docs/117`、`docs/115`、`docs/113`（仅计算哈希/记录引用）；",
        "- 若存在，外部 116A 复核目录 `../毕设复核-116A/` 的 `binary.csv`、`recomputed.csv`（逐项交叉核对，缺失则跳过）。",
        "",
        "输出：`confusion_matrices.{csv,json}`、`binary_anomaly_table.{csv,json}`、`scan_probability_fold_b.{csv,json}`、`dos_activity_breakdown.csv`、`epoch_log_summary.csv`、`run_epoch_verification.csv`、`probability_availability.json`、`correction_evidence.json`、`verification.json`、`manifest.json`、`checksums.txt`。",
        "",
        "- `verification.json` 逐项记录预期值/实测值/是否通过；任一项失败时脚本退出码为 1。",
        "- `manifest.json` 记录输入/输出 SHA-256、环境、耗时；`checksums.txt` 覆盖除 `manifest.json` 与自身外的全部输出。",
        "- 分析输出在给定输入下确定；`manifest.json` 含时间戳与实测耗时，故不纳入 `checksums.txt`。",
        "",
    ])
    (OUT / "RUN_COMMANDS.md").write_text(run_commands, encoding="utf-8")

    # --------------------------------------------------------- manifest
    outputs: Dict[str, Dict[str, Any]] = {}
    output_names = [
        "confusion_matrices.csv", "confusion_matrices.json",
        "binary_anomaly_table.csv", "binary_anomaly_table.json",
        "scan_probability_fold_b.csv", "scan_probability_fold_b.json",
        "dos_activity_breakdown.csv", "epoch_log_summary.csv", "run_epoch_verification.csv",
        "probability_availability.json", "correction_evidence.json", "verification.json",
        "RUN_COMMANDS.md",
    ]
    for name in output_names:
        p = OUT / name
        outputs[name] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
    # checksums.txt covers all outputs except manifest.json and itself
    checksum_lines = [f"{outputs[n]['sha256']}  {n}" for n in sorted(outputs)]
    (OUT / "checksums.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    outputs["checksums.txt"] = {"sha256": file_sha256(OUT / "checksums.txt"), "bytes": (OUT / "checksums.txt").stat().st_size}
    outputs["diagnose.py"] = {"sha256": file_sha256(OUT / "diagnose.py"), "bytes": (OUT / "diagnose.py").stat().st_size}
    elapsed = time.perf_counter() - t0
    manifest = {
        "report": "116B-M4A勘误与分类诊断",
        "run_id": OUT.name,
        "candidate": CID,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope_note": "Offline flow-level diagnostics only. No training, no model/checkpoint loading, no edits to M3/M4-A artifacts, docs/116 or frozen lists. Writes only this directory.",
        "inputs": inputs,
        "frozen_integrity": {
            "m4a_checksums": m4a_checksum,
            "m3_checksums": m3_checksum,
            "docs116_sha256_at_116b": docs116_sha,
        },
        "outputs": outputs,
        "manifest_policy": "manifest.json lists all outputs except itself; checksums.txt lists all outputs except manifest.json and checksums.txt. Analysis outputs are deterministic given inputs; manifest.json records timestamps/runtime and is excluded from checksums.",
        "script": {"path": "results/p2/116b_m4a_diag_20261230_1930/diagnose.py", "sha256": file_sha256(OUT / "diagnose.py")},
        "reproduce_command": ".venv/bin/python -B results/p2/116b_m4a_diag_20261230_1930/diagnose.py",
        "environment": {
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": __import__("pyarrow").__version__,
        },
        "runtime_seconds": round(elapsed, 3),
        "runtime_note": "Includes read-only re-hashing of the 449-file M3 run directory and 60-file M4-A run directory; varies with filesystem cache.",
        "verification_summary": {"n_checks": len(checks), "n_passed": len(checks) - len(failed), "n_failed": len(failed), "all_passed": not failed},
    }
    write_json(OUT / "manifest.json", manifest)

    print(f"[116b] checks: {len(checks) - len(failed)}/{len(checks)} passed, failed={len(failed)}")
    if failed:
        for c in failed:
            print("FAILED:", c["id"], c["expected"], "!=", c["actual"])
    print(f"[116b] outputs written to {OUT} ({len(outputs)} files listed in manifest); elapsed={elapsed:.2f}s")
    print("[116b] binary 3-seed OOF mean:", {k: round(v, 6) for k, v in binary_mean["OOF"].items()
                                            if k in ["anomaly_recall", "attack_miss_rate", "normal_fp_rate",
                                                     "normal_to_attack", "attack_type_confusion_rate",
                                                     "binary_accuracy", "five_class_macro_f1"]})
    print("[116b] 3407/B:", {k: round(r3407[k], 6) if isinstance(r3407[k], float) else r3407[k]
                             for k in ["DoS_support", "DoS_correct", "DoS_to_Scan", "DoS_to_Normal",
                                       "attacks_total", "attack_to_normal", "anomaly_recall",
                                       "type_confusion", "type_confusion_rate", "normal_to_attack"]})
    print("[116b] scan fold_b overall:", [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items()
                                           if k in ["seed", "best_epoch", "pred_scan_count", "pred_scan_share",
                                                    "scan_precision", "scan_recall", "true_scan_support"]}
                                          for o in scan_overall])
    return 0 if not failed else 1


def mm_scan_precision(M: np.ndarray) -> float:
    M = np.asarray(M, dtype=np.int64)
    return float(M[1, 1] / M[:, 1].sum()) if M[:, 1].sum() else float("nan")


if __name__ == "__main__":
    raise SystemExit(main())
