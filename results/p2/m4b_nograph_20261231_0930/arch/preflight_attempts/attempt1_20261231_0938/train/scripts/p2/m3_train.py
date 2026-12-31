#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M3 training harness (formal GO-gated) + synthetic smoke mode.

Formal mode (only after strict v2 freeze + independent review + lead GO):
  .venv/bin/python -B scripts/p2/m3_prepare.py --run-id <id> --fold-cache-dir <v2 fold cache> --go
  .venv/bin/python -B scripts/p2/m3_train.py --run-id <id> --go --jobs 3

Smoke mode (tiny synthetic only, never reads raw/strict data; allowed before GO):
  .venv/bin/python -B scripts/p2/m3_train.py --smoke --run-id <id>

Outputs:
  formal: results/p2/m3_<runid>/   smoke: results/p2/m3_smoke_<runid>/
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _ensure_libomp() -> None:
    """Re-exec with bundled libomp on DYLD_LIBRARY_PATH for XGBoost (macOS)."""
    if sys.platform != "darwin" or os.environ.get("M3_LIBOMP_REEXEC") == "1":
        return
    base = Path(__file__).resolve().parents[2] / ".tools" / "libomp"
    libdirs = sorted({str(p.parent) for p in base.glob("*/lib/libomp.dylib")})
    if not libdirs:
        return
    current = [p for p in os.environ.get("DYLD_LIBRARY_PATH", "").split(":") if p]
    if all(d in current for d in libdirs):
        return
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = ":".join(libdirs + current)
    env["M3_LIBOMP_REEXEC"] = "1"
    argv = getattr(sys, "orig_argv", None) or [sys.executable] + sys.argv
    os.execve(sys.executable, argv, env)


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_features as mf  # noqa: E402
from scripts.p2 import m3_metrics as mm  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402

FORMAL_BUDGET = {"max_epochs": 61, "patience": 6, "max_rounds": 500,
                 "early_stopping_rounds": 20, "torch_threads": 4, "nthread": 8}
SMOKE_BUDGET = {"max_epochs": 8, "patience": 3, "max_rounds": 40,
                "early_stopping_rounds": 8, "torch_threads": 4, "nthread": 4}
SMOKE_SEEDS = [42, 2027]


def build_view_pair(graphs_fit: Sequence[Mapping[str, Any]], graphs_val: Sequence[Mapping[str, Any]],
                    candidate: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    gf = sorted(list(graphs_fit), key=lambda g: int(g.get("target_order", 0)))
    gv = sorted(list(graphs_val), key=lambda g: int(g.get("target_order", 0)))
    service_view = candidate["service_view"]
    bucket_summary = None
    if service_view == "bucket":
        rb = mf.rebuild_service_bucket_graphs(gf + gv, fit_graphs=gf)
        allg = rb["graphs"]
        gf, gv = allg[:len(gf)], allg[len(gf):]
        bucket_summary = rb["summary"]
        service_view = "bucket"
    need_graph = candidate["model"] == "gat"
    views_fit = [mf.graph_to_model_view(g, candidate["input"], service_view, need_graph=need_graph) for g in gf]
    views_val = [mf.graph_to_model_view(g, candidate["input"], service_view, need_graph=need_graph) for g in gv]
    exp_dim = mc.INPUT_DIM[candidate["input"]]
    for v in views_fit + views_val:
        d = int(v["flow_x"].shape[1])
        if d != exp_dim:
            raise RuntimeError(f"{candidate['id']}: flow dim {d} != pre-registered {exp_dim}")
    return views_fit, views_val, bucket_summary


def _expected_val_codes(fold: str, batch_vocab: Sequence[str]) -> List[int]:
    return [list(batch_vocab).index(b) for b in mc.FOLD_VAL_BATCHES[fold]]


def run_one_task(task: Mapping[str, Any], data: Mapping[str, Any], train_cfg: Mapping[str, Any],
                 out_dir: Path, write_artifacts: bool = True) -> Dict[str, Any]:
    cid = str(task["candidate"]); fold = str(task["fold"]); seed = int(task["seed"])
    cand = mc.CANDIDATE_BY_ID.get(cid, data.get("candidates", {}).get(cid))
    if cand is None:
        raise ValueError(f"unknown candidate {cid}")
    run_t0 = time.perf_counter()
    graphs_fit = data["folds"][fold]["graphs_fit"]
    graphs_val = data["folds"][fold]["graphs_val"]
    views_fit, views_val, bucket_summary = build_view_pair(graphs_fit, graphs_val, cand)
    exp_codes = _expected_val_codes(fold, data["batch_vocab"])
    if cand["model"] in ("gat", "mlp"):
        res = mmodel.train_torch_candidate(
            views_fit, views_val, cand, seed, fold=fold,
            activity_vocab=data["activity_vocab"], batch_vocab=data["batch_vocab"],
            expected_val_batch_codes=exp_codes,
            max_epochs=int(train_cfg["max_epochs"]), patience=int(train_cfg["patience"]),
            torch_threads=int(train_cfg["torch_threads"]), grad_logging=True,
        )
    elif cand["model"] == "xgb":
        res = mmodel.train_xgb_candidate(
            views_fit, views_val, cand, seed, fold=fold,
            activity_vocab=data["activity_vocab"], batch_vocab=data["batch_vocab"],
            expected_val_batch_codes=exp_codes,
            max_rounds=int(train_cfg["max_rounds"]),
            early_stopping_rounds=int(train_cfg["early_stopping_rounds"]),
            nthread=int(train_cfg["nthread"]),
        )
    else:
        raise ValueError(cand["model"])
    if bucket_summary is not None:
        res["bucket_summary"] = {k: v for k, v in bucket_summary.items() if k not in ("fit_mean", "fit_scale")}
    res["config"] = dict(cand)
    # artifact paths
    log_rel = f"logs/{cid}/{fold}_seed_{seed}.jsonl"
    pred_rel = f"predictions/per_run/{cid}/{fold}_seed_{seed}.parquet"
    res_rel = f"results/{cid}/{fold}_seed_{seed}.json"
    ckpt_dir = out_dir / "checkpoints" / cid
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / log_rel; log_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / pred_rel; pred_path.parent.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / res_rel; res_path.parent.mkdir(parents=True, exist_ok=True)
    # save checkpoint
    if cand["model"] in ("gat", "mlp"):
        ckpt_path = ckpt_dir / f"{fold}_seed_{seed}.pt"
        torch_state = res.pop("best_state")
        import torch
        torch.save(torch_state, ckpt_path)
        ckpt_rel = mc.relpath(ckpt_path) if write_artifacts else None
        ckpt_sha = mc.sha256_file(ckpt_path)
    else:
        booster = res.pop("booster")
        ckpt_path = ckpt_dir / f"{fold}_seed_{seed}.json"
        booster.save_model(str(ckpt_path))
        ckpt_rel = mc.relpath(ckpt_path) if write_artifacts else None
        ckpt_sha = mc.sha256_file(ckpt_path)
    res["checkpoint"] = {"path": ckpt_rel, "sha256": ckpt_sha,
                         "resolved": str(ckpt_path)}
    # logs
    logs = res.pop("logs")
    with open(log_path, "w", encoding="utf-8") as f:
        for rec in logs:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=True) + "\n")
    pred_df = res.pop("predictions")
    pred_df.to_parquet(pred_path, index=False)
    res["paths"] = {"log": log_rel, "predictions": pred_rel, "result": res_rel,
                    "checkpoint": ckpt_rel}
    res["log_sha256"] = mc.sha256_file(log_path)
    res["predictions_sha256"] = mc.sha256_file(pred_path)
    res["n_log_entries"] = int(len(logs))
    res["run_dir"] = mc.relpath(out_dir)
    res["elapsed_wall_s"] = round(time.perf_counter() - run_t0, 3)
    # write result atomically
    tmp = res_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(mc._jsonable(res), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(res_path)
    return {"candidate": cid, "fold": fold, "seed": seed, "status": "ok",
            "result_path": res_rel, "pred_path": pred_rel, "log_path": log_rel,
            "best_epoch": res.get("best_epoch"), "epochs_run": res.get("epochs_run"),
            "selector_value": res.get("best_selector_value"),
            "n_params": res.get("n_params"), "train_seconds": res.get("train_seconds"),
            "inference_seconds_per_1000_flows": res.get("inference_seconds_per_1000_flows"),
            "elapsed_wall_s": res["elapsed_wall_s"]}


# ---------------------------------------------------------------------------
# Worker globals for formal multiprocessing
# ---------------------------------------------------------------------------
_WORKER: Dict[str, Any] = {}


def _worker_init(run_dir: str, protocol_path: str, train_cfg: Mapping[str, Any]) -> None:
    data = load_prepared_data(Path(run_dir))
    _WORKER.update({"data": data, "train_cfg": dict(train_cfg), "out_dir": Path(run_dir)})


def _worker_run(task: Mapping[str, Any]) -> Dict[str, Any]:
    try:
        return run_one_task(task, _WORKER["data"], _WORKER["train_cfg"], _WORKER["out_dir"], write_artifacts=True)
    except Exception as e:
        return {"candidate": task["candidate"], "fold": task["fold"], "seed": task["seed"],
                "status": "failed", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


# ---------------------------------------------------------------------------
# Prepared data loading and formal validation
# ---------------------------------------------------------------------------
def load_prepared_data(run_dir: Path) -> Dict[str, Any]:
    prep = Path(run_dir) / "prepared"
    man_meta = json.loads((prep / "prepared_manifest.json").read_text(encoding="utf-8"))
    oof_man = pd.read_csv(prep / "oof_manifest.csv.gz")
    folds: Dict[str, Any] = {}
    for h in mc.FOLDS:
        with open(prep / f"fold_{h}_prepared.pkl", "rb") as f:
            pf = pickle.load(f)
        folds[h] = {"graphs_fit": pf["graphs_fit"], "graphs_val": pf["graphs_val"],
                    "meta": pf["meta"], "fit_stats": pf.get("fit_stats"), "hb_fit": pf.get("hb_fit")}
    return {
        "mode": "formal", "prepared_dir": str(prep), "prepared_manifest": man_meta,
        "activity_vocab": list(man_meta["activity_vocab"]),
        "batch_vocab": list(man_meta["batch_vocab"]),
        "oof_manifest": oof_man, "folds": folds,
    }


def validate_prepared_for_formal(data: Mapping[str, Any], protocol: Mapping[str, Any], run_dir: Path) -> Dict[str, Any]:
    prep_meta = data["prepared_manifest"]
    checks: List[Dict[str, Any]] = []

    def chk(name: str, expected: Any, actual: Any, passed: Optional[bool] = None):
        ok = bool(expected == actual) if passed is None else bool(passed)
        checks.append({"check": name, "expected": expected, "actual": actual, "passed": ok})
        if not ok:
            raise RuntimeError(f"formal pre-check failed: {name}: expected {expected!r}, actual {actual!r}")

    chk("protocol_sha256_matches_prepared", mc.protocol_sha256(), prep_meta.get("protocol_sha256"))
    # strict v2 freeze hashes
    frz = protocol.get("strict_v2_freeze") or {}
    chk("strict_v2_script_sha256_matches", frz.get("script_sha256"), prep_meta["strict_v2"].get("strict_v2_sha256"))
    chk("strict_v2_config_sha256_matches", frz.get("config_sha256"), prep_meta["strict_v2"].get("config_sha256"))
    # expected OOF numbers (frozen decision)
    exp = protocol["runtime_expectations"]
    oof = data["oof_manifest"]
    chk("oof_n", int(exp["oof_supervised_keys"]), int(len(oof)))
    chk("oof_unique_keys", int(exp["oof_supervised_keys"]), int(oof[["session", "record"]].drop_duplicates().shape[0]))
    by_fold = {f: int((oof["fold"].astype(str) == f).sum()) for f in mc.FOLDS}
    chk("oof_by_fold", {f: int(exp["oof_by_fold"][f]) for f in mc.FOLDS}, by_fold)
    sup = {c: int((oof["y"].astype(int) == i).sum()) for i, c in enumerate(mc.CLASSES)}
    chk("oof_class_supports", {c: int(exp["oof_class_supports"][c]) for c in mc.CLASSES}, sup)
    for f in mc.FOLDS:
        sub = oof[oof["fold"].astype(str) == f]
        s = {c: int((sub["y"].astype(int) == i).sum()) for i, c in enumerate(mc.CLASSES)}
        chk(f"val_supports_{f}", {c: int(exp[f"{f}_val_supports"][c]) for c in mc.CLASSES}, s)
        chk(f"n_val_graphs_{f}", int(exp["target_windows_fold_a" if f == "fold_a" else "target_windows_fold_b"]),
            int(data["folds"][f]["meta"]["n_val_graphs"]))
        train_key = "fold_a_train_supports" if f == "fold_a" else "fold_b_train_supports"
        # recompute train supports from prepared fit graphs
        tc = np.zeros(5, dtype=np.int64)
        for g in data["folds"][f]["graphs_fit"]:
            supv = np.asarray(g["supervised"], dtype=bool)
            y = np.asarray(g["y"], dtype=np.int64)[supv]
            tc += np.bincount(y, minlength=5)
        chk(f"train_supports_{f}", {c: int(exp[train_key][c]) for c in mc.CLASSES},
            {c: int(tc[i]) for i, c in enumerate(mc.CLASSES)})
    # disjoint folds
    fa = set(zip(oof.loc[oof["fold"] == "fold_a", "session"].astype(str), oof.loc[oof["fold"] == "fold_a", "record"].astype(int)))
    fb = set(zip(oof.loc[oof["fold"] == "fold_b", "session"].astype(str), oof.loc[oof["fold"] == "fold_b", "record"].astype(int)))
    chk("fold_val_keys_disjoint", 0, len(fa & fb))
    chk("fold_val_keys_union", int(len(oof)), len(fa | fb))
    chk("oof_unique", int(len(oof)), int(oof[["session", "record"]].drop_duplicates().shape[0]))
    return {"checks": checks, "passed": all(c["passed"] for c in checks)}


# ---------------------------------------------------------------------------
# Aggregation / summary / selection
# ---------------------------------------------------------------------------
def _load_manifest(data: Mapping[str, Any]) -> pd.DataFrame:
    m = data["oof_manifest"].copy()
    m["session"] = m["session"].astype(str); m["record"] = m["record"].astype(np.int64)
    m["fold"] = m["fold"].astype(str); m["y"] = m["y"].astype(np.int64)
    if "oof_order" not in m.columns:
        so = {s: i for i, s in enumerate(mc.SESSION_ORDER)}
        m["_so"] = m["session"].map(so).fillna(99).astype(int)
        m = m.sort_values(["_so", "record"], kind="stable").drop(columns=["_so"]).reset_index(drop=True)
        m["oof_order"] = np.arange(len(m), dtype=np.int64)
    else:
        m["oof_order"] = m["oof_order"].astype(np.int64)
        m = m.sort_values("oof_order", kind="stable").reset_index(drop=True)
    return m


def aggregate_run(run_dir: Path, data: Mapping[str, Any], mode: str, protocol: Mapping[str, Any],
                  candidates: Sequence[str], seeds: Sequence[int]) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    man = _load_manifest(data)
    man_idx = man.set_index(["session", "record"])
    activity_vocab = list(data["activity_vocab"])
    batch_vocab = list(data["batch_vocab"])
    failures: List[Dict[str, Any]] = []
    candidate_entries: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    per_fold_rows: List[Dict[str, Any]] = []
    per_activity_rows: List[Dict[str, Any]] = []
    per_batch_rows: List[Dict[str, Any]] = []
    resource_rows: List[Dict[str, Any]] = []
    run_results: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for cid in candidates:
        seed_metrics: Dict[int, Dict[str, Any]] = {}
        seed_fold_metrics: Dict[int, Dict[str, Any]] = {}
        seed_act_metrics: Dict[int, Dict[str, Any]] = {}
        seed_batch_metrics: Dict[int, Dict[str, Any]] = {}
        cand_complete = True
        for seed in seeds:
            try:
                fold_frames = []
                for h in mc.FOLDS:
                    rp = run_dir / "results" / cid / f"{h}_seed_{seed}.json"
                    pp = run_dir / "predictions" / "per_run" / cid / f"{h}_seed_{seed}.parquet"
                    if not rp.exists() or not pp.exists():
                        raise FileNotFoundError(f"missing run artifact for {cid}/{h}/{seed}")
                    rj = json.loads(rp.read_text(encoding="utf-8"))
                    run_results[(cid, h, int(seed))] = rj
                    df = pd.read_parquet(pp)
                    fold_frames.append(df)
                pred = pd.concat(fold_frames, ignore_index=True)
                # verify keys/supports/partitions against canonical OOF manifest
                ver = mm.verify_oof_predictions(pred, man)
                if not ver["passed"]:
                    raise RuntimeError(f"OOF prediction verification failed: {json.dumps(ver, ensure_ascii=False)}")
                # merge oof_order and canonical manifest fields
                p2 = pred.merge(man[["session", "record", "oof_order", "activity", "capture_batch", "fold"]].rename(
                    columns={"activity": "activity_man", "capture_batch": "batch_man", "fold": "fold_man"}),
                    on=["session", "record"], how="left", validate="one_to_one")
                if p2["oof_order"].isna().any():
                    raise RuntimeError("OOF alignment missing oof_order")
                p2["oof_order"] = p2["oof_order"].astype(np.int64)
                p2 = p2.sort_values("oof_order", kind="stable").reset_index(drop=True)
                if not (p2["activity"].astype(str).to_numpy() == p2["activity_man"].astype(str).to_numpy()).all():
                    raise RuntimeError("activity label mismatch vs manifest")
                if not (p2["capture_batch"].astype(str).to_numpy() == p2["batch_man"].astype(str).to_numpy()).all():
                    raise RuntimeError("capture batch mismatch vs manifest")
                # save canonical OOF predictions
                oof_dir = run_dir / "predictions"
                oof_dir.mkdir(parents=True, exist_ok=True)
                oof_p = oof_dir / f"{cid}_seed_{seed}_oof.parquet"
                cols_out = ["oof_order", "candidate", "seed", "fold", "session", "record", "window_key",
                            "y", "activity", "capture_batch"] + ["p_" + c for c in mc.CLASSES] + ["pred"]
                p2[cols_out].to_parquet(oof_p, index=False)
                # metrics
                y = man["y"].to_numpy(dtype=np.int64)
                probs = p2[["p_" + c for c in mc.CLASSES]].to_numpy(dtype=np.float64)
                pooled = mm.metrics_from_probs(y, probs)
                seed_metrics[int(seed)] = pooled
                # per fold
                pf = {}
                for h in mc.FOLDS:
                    mh = p2["fold"].astype(str).to_numpy() == h
                    met = mm.metrics_from_probs(y[mh], probs[mh])
                    pf[h] = met
                    per_fold_rows.append({"candidate": cid, "seed": int(seed), "fold": h, "n": met["n"],
                                          "accuracy": met["accuracy"], "macro_f1_fixed5": met["macro_f1_fixed5"],
                                          "macro_f1_present": met["macro_f1_present"],
                                          "macro_recall_present": met["macro_recall_present"],
                                          "worst_class_recall": met["worst_class_recall"],
                                          **{f"recall_{c}": met["per_class"][c]["recall"] for c in mc.CLASSES},
                                          **{f"support_{c}": met["support"][c] for c in mc.CLASSES}})
                seed_fold_metrics[int(seed)] = pf
                # per activity
                act_codes = np.array([activity_vocab.index(a) if a in activity_vocab else -1 for a in p2["activity"].astype(str)], dtype=np.int64)
                actm = mm.per_activity_metrics(y, p2["pred"].to_numpy(dtype=np.int64), act_codes, activity_vocab)
                seed_act_metrics[int(seed)] = actm
                for a, v in actm["per_activity"].items():
                    per_activity_rows.append({"candidate": cid, "seed": int(seed), "activity": a, "n": v["n"],
                                              "accuracy": v["accuracy"], "macro_f1_fixed5": v["macro_f1_fixed5"],
                                              "macro_f1_present": v["macro_f1_present"],
                                              "macro_recall_present": v["macro_recall_present"],
                                              **{f"recall_{c}": v["per_class_recall"][c] for c in mc.CLASSES},
                                              **{f"support_{c}": v["per_class_support"][c] for c in mc.CLASSES}})
                # per batch (all 12)
                bnames = list(mc.ALL_BATCHES)
                bcodes = np.array([bnames.index(b) if b in bnames else -1 for b in p2["capture_batch"].astype(str)], dtype=np.int64)
                bm = mm.grouped_metrics(y, p2["pred"].to_numpy(dtype=np.int64), bcodes, bnames, expected_groups=bnames)
                seed_batch_metrics[int(seed)] = bm
                for b, v in bm["per_group"].items():
                    if v is None:
                        per_batch_rows.append({"candidate": cid, "seed": int(seed), "batch": b, "n": 0})
                    else:
                        per_batch_rows.append({"candidate": cid, "seed": int(seed), "batch": b, "n": v["n"],
                                               "macro_f1_fixed5": v["macro_f1_fixed5"],
                                               "macro_f1_present": v["macro_f1_present"],
                                               "accuracy": v["accuracy"],
                                               **{f"recall_{c}": v["per_class"][c]["recall"] for c in mc.CLASSES},
                                               **{f"support_{c}": v["support"][c] for c in mc.CLASSES}})
                # summary row per candidate-seed
                row = {"candidate": cid, "seed": int(seed), "n": pooled["n"],
                       "accuracy": pooled["accuracy"], "macro_f1_fixed5": pooled["macro_f1_fixed5"],
                       "macro_f1_present": pooled["macro_f1_present"],
                       "macro_recall_present": pooled["macro_recall_present"],
                       "worst_class_recall": pooled["worst_class_recall"]}
                for c in mc.CLASSES:
                    row[f"recall_{c}"] = pooled["per_class"][c]["recall"]
                    row[f"precision_{c}"] = pooled["per_class"][c]["precision"]
                    row[f"f1_{c}"] = pooled["per_class"][c]["f1"]
                    row[f"support_{c}"] = pooled["support"][c]
                    row[f"pred_share_{c}"] = pooled["pred_share"][c]
                    per_class_rows.append({"candidate": cid, "seed": int(seed), "class": c,
                                           "support": pooled["support"][c],
                                           "precision": pooled["per_class"][c]["precision"],
                                           "recall": pooled["per_class"][c]["recall"],
                                           "f1": pooled["per_class"][c]["f1"]})
                # run timing/params from fold results
                rr = [run_results[(cid, h, int(seed))] for h in mc.FOLDS]
                row["best_epoch_fold_a"] = rr[0].get("best_epoch")
                row["best_epoch_fold_b"] = rr[1].get("best_epoch")
                row["epochs_run_total"] = int(sum(int(r.get("epochs_run") or 0) for r in rr))
                row["inference_seconds_per_1000_flows"] = float(np.mean([r.get("inference_seconds_per_1000_flows") for r in rr]))
                row["n_params"] = int(rr[0].get("n_params")) if rr[0].get("n_params") is not None else None
                row["model"] = rr[0].get("model")
                summary_rows.append(row)
                for r, h in zip(rr, mc.FOLDS):
                    resource_rows.append({"candidate": cid, "fold": h, "seed": int(seed), "model": r.get("model"),
                                          "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                                          "stop_reason": r.get("stop_reason"), "n_params": r.get("n_params"),
                                          "n_param_tensors": r.get("n_param_tensors"),
                                          "train_seconds": r.get("train_seconds"), "total_seconds": r.get("total_seconds"),
                                          "cpu_seconds": r.get("cpu_seconds"), "peak_rss_mb": r.get("peak_rss_mb"),
                                          "inference_seconds": r.get("inference_seconds"),
                                          "inference_seconds_per_1000_flows": r.get("inference_seconds_per_1000_flows"),
                                          "torch_threads": r.get("torch_threads"), "nthread": r.get("nthread"),
                                          "flow_dim": r.get("flow_dim"), "selector": r.get("selector"),
                                          "loss": r.get("loss"), "training_order": r.get("training_order")})
            except Exception as e:
                cand_complete = False
                failures.append({"candidate": cid, "seed": int(seed), "stage": "aggregate_or_run",
                                 "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        if not cand_complete or len(seed_metrics) != len(list(seeds)):
            candidate_entries[cid] = {"complete": False, "failure": "missing/failed runs"}
            continue
        agg = mm.aggregate_seed_metrics(seed_metrics)
        mean_cost = float(np.mean([summary_rows[i]["inference_seconds_per_1000_flows"] for i in range(len(summary_rows))
                                   if summary_rows[i]["candidate"] == cid]))
        npar_vals = [summary_rows[i]["n_params"] for i in range(len(summary_rows))
                     if summary_rows[i]["candidate"] == cid and summary_rows[i]["n_params"] is not None]
        npar = int(round(float(np.mean(npar_vals)))) if npar_vals else None
        rr0 = run_results[(cid, "fold_a", int(list(seeds)[0]))]
        factor_details = {
            "flow_dim": rr0.get("flow_dim"), "loss": rr0.get("loss"), "selector": rr0.get("selector"),
            "training_order": rr0.get("training_order"),
            "bucket_summary": rr0.get("bucket_summary"),
            "class_weights": rr0.get("class_weights") if rr0.get("loss") == "class_weight" else None,
            "dos_collapse": {h: run_results[(cid, h, int(s))].get("dos_collapse")
                             for h in mc.FOLDS for s in [int(list(seeds)[0])]},
            "best_epochs": {str(s): {h: run_results[(cid, h, int(s))].get("best_epoch") for h in mc.FOLDS}
                            for s in seeds},
        }
        candidate_entries[cid] = {
            "complete": True, "aggregate": agg, "seed_metrics": seed_metrics,
            "per_fold": seed_fold_metrics, "per_activity": seed_act_metrics,
            "per_batch": seed_batch_metrics,
            "inference_seconds_per_1000_flows": mean_cost, "n_params": npar,
            "config": dict(mc.CANDIDATE_BY_ID.get(cid, {})),
            "factor_details": factor_details,
        }
    # selection
    selection = None
    sel_error = None
    try:
        rank_input = {}
        for cid, e in candidate_entries.items():
            if e.get("complete"):
                rank_input[cid] = {"aggregate": e["aggregate"], "seed_metrics": e["seed_metrics"],
                                   "inference_seconds_per_1000_flows": e["inference_seconds_per_1000_flows"],
                                   "n_params": e["n_params"]}
        if "C0-GAT" in rank_input:
            selection = mm.selection_rank(rank_input, baseline_id="C0-GAT")
        else:
            sel_error = "C0-GAT baseline not complete"
    except Exception as e:
        sel_error = f"{type(e).__name__}: {e}"
        failures.append({"stage": "selection", "error": sel_error, "traceback": traceback.format_exc()})
    # write csvs
    out = run_dir
    pd.DataFrame(summary_rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(per_fold_rows).to_csv(out / "per_fold.csv", index=False)
    pd.DataFrame(per_activity_rows).to_csv(out / "per_activity.csv", index=False)
    pd.DataFrame(per_batch_rows).to_csv(out / "per_batch.csv", index=False)
    pd.DataFrame(resource_rows).to_csv(out / "resource_usage.csv", index=False)
    # summary.json
    cand_json = {}
    for cid, e in candidate_entries.items():
        if not e.get("complete"):
            cand_json[cid] = e
            continue
        seed_metrics_json = {str(s): m for s, m in e["seed_metrics"].items()}
        cand_json[cid] = {
            "complete": True, "config": e["config"],
            "aggregate": e["aggregate"],
            "per_seed": {str(s): {"macro_f1_fixed5": m["macro_f1_fixed5"], "accuracy": m["accuracy"],
                                  "macro_f1_present": m["macro_f1_present"],
                                  "macro_recall_present": m["macro_recall_present"],
                                  "worst_class_recall": m["worst_class_recall"],
                                  "per_class": m["per_class"], "support": m["support"],
                                  "pred_counts": m["pred_counts"], "pred_share": m["pred_share"],
                                  "confusion": m["confusion"]} for s, m in e["seed_metrics"].items()},
            "per_fold": {str(s): {h: {"n": m["n"], "accuracy": m["accuracy"], "macro_f1_fixed5": m["macro_f1_fixed5"],
                                      "macro_f1_present": m["macro_f1_present"],
                                      "macro_recall_present": m["macro_recall_present"],
                                      "worst_class_recall": m["worst_class_recall"],
                                      "per_class": m["per_class"], "support": m["support"]}
                                 for h, m in pf.items()} for s, pf in e["per_fold"].items()},
            "per_activity": {str(s): {"activity_equal_macro_recall": a["activity_equal_macro_recall"],
                                      "activity_equal_macro_f1_present": a["activity_equal_macro_f1_present"],
                                      "per_activity": {k: {"n": v["n"], "macro_f1_fixed5": v["macro_f1_fixed5"],
                                                           "macro_recall_present": v["macro_recall_present"],
                                                           "per_class_recall": v["per_class_recall"]}
                                                       for k, v in a["per_activity"].items()}}
                              for s, a in e["per_activity"].items()},
            "per_batch": {str(s): {"grouped_macro_f1_fixed5_mean": b["grouped_macro_f1_fixed5_mean"],
                                   "grouped_macro_f1_present_mean": b["grouped_macro_f1_present_mean"],
                                   "per_group_macro_f1_fixed5": b["per_group_macro_f1_fixed5"]}
                          for s, b in e["per_batch"].items()},
            "inference_seconds_per_1000_flows": e["inference_seconds_per_1000_flows"],
            "n_params": e["n_params"],
            "factor_details": e.get("factor_details", {}),
        }
    summary = {
        "run_id": out.name.replace("m3_", "", 1), "mode": mode,
        "generated_at": mc.now_iso(),
        "candidates": cand_json,
        "selection": selection,
        "selection_error": sel_error,
        "failures": failures,
        "oof_manifest": {
            "n": int(len(man)), "by_fold": {f: int((man["fold"] == f).sum()) for f in mc.FOLDS},
            "supports": {c: int((man["y"] == i).sum()) for i, c in enumerate(mc.CLASSES)},
        },
        "notes": ("SYNTHETIC SMOKE - NOT M3 EVIDENCE; tiny synthetic tensors, reduced budget." if mode == "smoke"
                  else "Development 2-fold batch-grouped OOF only; no independent final evaluation; see protocol."),
    }
    mc.write_json(out / "summary.json", summary)
    mc.write_json(out / "selection.json", selection if selection is not None else {"error": sel_error})
    mc.write_json(out / "failures.json", {"failures": failures, "n": len(failures)})
    # gradient / extreme-graph diagnostics table (C0-GAT, C2 variants; all epochs)
    grad_rows: List[Dict[str, Any]] = []
    ext_rows: List[Dict[str, Any]] = []
    for cid in ("C0-GAT", "C2-activity-equal", "C2-class-weight"):
        for h in mc.FOLDS:
            for seed in seeds:
                lp = out / "logs" / cid / f"{h}_seed_{int(seed)}.jsonl"
                if not lp.exists():
                    continue
                for line in lp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    g = rec.get("gradient", {})
                    if not g.get("enabled"):
                        continue
                    ep = rec["epoch"]
                    for grp in mc.CLASSES:
                        grad_rows.append({"candidate": cid, "fold": h, "seed": int(seed), "epoch": ep,
                                          "group_type": "class", "group": grp,
                                          "loss_share": g["class_loss_share"].get(grp),
                                          "grad_mass_share": g["class_grad_mass_share"].get(grp)})
                    for grp in g["activity_loss_share"]:
                        grad_rows.append({"candidate": cid, "fold": h, "seed": int(seed), "epoch": ep,
                                          "group_type": "activity", "group": grp,
                                          "loss_share": g["activity_loss_share"].get(grp),
                                          "grad_mass_share": g["activity_grad_mass_share"].get(grp)})
                    ext_rows.append({"candidate": cid, "fold": h, "seed": int(seed), "epoch": ep,
                                     "n_graphs": g.get("n_graphs"), "n_extreme_graphs": g.get("n_extreme_graphs"),
                                     "extreme_threshold_n_sup": g.get("extreme_threshold_n_sup"),
                                     "extreme_share_loss": g.get("extreme_share_loss"),
                                     "extreme_share_grad": g.get("extreme_share_grad"),
                                     "top1_n_sup_share_loss": g.get("top1_n_sup_share_loss"),
                                     "top5_n_sup_share_loss": g.get("top5_n_sup_share_loss"),
                                     "top5_n_sup_share_grad": g.get("top5_n_sup_share_grad"),
                                     "total_graph_loss": g.get("total_graph_loss"),
                                     "total_grad_mass": g.get("total_grad_mass")})
    if grad_rows:
        pd.DataFrame(grad_rows).to_csv(out / "gradient_contributions.csv", index=False)
        pd.DataFrame(ext_rows).to_csv(out / "extreme_graph_impact.csv", index=False)
    # report
    _write_report(out, summary, man, data, mode, protocol)
    return summary


def _write_report(out: Path, summary: Mapping[str, Any], man: pd.DataFrame, data: Mapping[str, Any],
                  mode: str, protocol: Mapping[str, Any]) -> None:
    L: List[str] = []
    L.append(f"# P2 M3 {'SYNTHETIC SMOKE (NOT M3 EVIDENCE)' if mode == 'smoke' else 'C0-C5 stability development report'}｜{out.name}")
    L.append("")
    L.append(f"- generated_at: {summary['generated_at']}")
    L.append(f"- mode: `{mode}`")
    if mode == "smoke":
        L.append("- **本报告为合成小张量 smoke 测试，不是 M3 正式结果，不得引用为模型性能证据。**")
    L.append(f"- OOF manifest: {len(man):,} flows; by fold: " + ", ".join(f"{f}={int((man['fold']==f).sum()):,}" for f in mc.FOLDS))
    L.append("- OOF supports: " + ", ".join(f"{c}={int((man['y']==i).sum()):,}" for i, c in enumerate(mc.CLASSES)))
    if mode != "smoke":
        L.append("- OOF decision: strict v2 fold-epoch manifest = 704,192 keys (old frozen 704,738 - 546 cross-fold lost; intersection with v1 canonical 703,736 = 703,667; +525 old-frozen Normal re-admitted intra-fold). No future change.")
        L.append("- Development only: 2 folds, shared sessions/hosts, weak labels, minute_start simulated availability; no independent final evaluation; old frozen test absorbed into development folds.")
        L.append("- Candidate matrix: 15 candidates; C0-GAT parent for C1-C5 one-factor changes; 2 folds x 3 seeds = 90 runs; CPU only; 3 workers x 4 threads.")
    L.append("")
    L.append("## 1. Selection (pre-registered rule)")
    L.append("")
    sel = summary.get("selection")
    if sel:
        L.append(f"- winner: **{sel.get('winner')}**; eligible: {len(sel.get('eligible', []))}; ineligible: {len(sel.get('ineligible', []))}")
        L.append(f"- lenient diagnostic (mean/OOF recall >0 and >= C0-GAT, no per-seed zero guard): winner {sel.get('lenient_winner')}; lenient-eligible: {len(sel.get('lenient_eligible', []))}. Diagnostic only; not promoted if strict eligibility is empty.")
        L.append(f"- rule: {sel.get('ranking_rule')}")
        if sel.get("no_eligible_action"):
            L.append(f"- no eligible: {sel.get('no_eligible_action')}")
    else:
        L.append(f"- selection not computed: {summary.get('selection_error')}")
    L.append("")
    L.append("## 2. Main candidate table (pooled OOF, 3 seeds unless smoke)")
    L.append("")
    L.append("| candidate | mean Macro-F1 | std | worst | mean acc | DoS recall mean | BF recall mean | zero-recall seeds | cost ms/1000 flows | eligible |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---|")
    cands = summary["candidates"]
    for cid, e in cands.items():
        if not e.get("complete"):
            L.append(f"| {cid} | NA | NA | NA | NA | NA | NA | NA | NA | incomplete |")
            continue
        ag = e["aggregate"]; sc = ag["scalars"]
        zr = []
        for c in ("DoS/DDoS", "BruteForce"):
            zs = ag["per_class"][c]["zero_recall_seeds"]
            if zs:
                zr.append(f"{c}:{len(zs)}")
        elig = ""
        if sel:
            found = [r for r in sel["eligible"] + sel["ineligible"] if r["candidate"] == cid]
            elig = "yes" if found and found[0]["eligible"] else "no"
        cost = e.get("inference_seconds_per_1000_flows")
        L.append(f"| {cid} | {sc['macro_f1_fixed5']['mean']:.6f} | {sc['macro_f1_fixed5']['std'] if sc['macro_f1_fixed5']['std'] is not None else float('nan'):.6f} | "
                 f"{sc['macro_f1_fixed5']['worst']:.6f} | {sc['accuracy']['mean']:.6f} | "
                 f"{ag['per_class']['DoS/DDoS']['recall']['mean']:.6f} | {ag['per_class']['BruteForce']['recall']['mean']:.6f} | "
                 f"{';'.join(zr) if zr else '0'} | {cost*1000 if cost is not None else float('nan'):.4f} | {elig} |")
    L.append("")
    L.append("## 3. Per-fold Macro-F1 by candidate/seed")
    L.append("")
    L.append("| candidate | seed | fold_a | fold_b |")
    L.append("|---|---:|---:|---:|")
    for cid, e in cands.items():
        if not e.get("complete"):
            continue
        for s, pf in e["per_fold"].items():
            L.append(f"| {cid} | {s} | {pf['fold_a']['macro_f1_fixed5']:.6f} | {pf['fold_b']['macro_f1_fixed5']:.6f} |")
    L.append("")
    L.append("## 4. Per-class OOF metrics (mean over seeds)")
    L.append("")
    L.append("| candidate | class | support | precision | recall | F1 |")
    L.append("|---|---|---:|---:|---:|---:|")
    for cid, e in cands.items():
        if not e.get("complete"):
            continue
        for c in mc.CLASSES:
            p = e["aggregate"]["per_class"][c]
            L.append(f"| {cid} | {c} | {p['support']} | {p['precision']['mean']:.6f} | {p['recall']['mean']:.6f} | {p['f1']['mean']:.6f} |")
    L.append("")
    L.append("## 5. Selection details (eligibility / ranking)")
    L.append("")
    if sel:
        L.append("| rank | candidate | eligible | mean Macro-F1 | worst seed | DoS recall mean | BF recall mean | cost ms/1000 | reasons |")
        L.append("|---:|---|---|---:|---:|---:|---:|---:|---|")
        for r in sel["eligible"]:
            L.append(f"| {r['rank']} | {r['candidate']} | yes | {r['mean_macro_f1_fixed5']:.6f} | {r['worst_seed_macro_f1_fixed5']:.6f} | "
                     f"{r['mean_recall_DoS_DDoS']:.6f} | {r['mean_recall_BruteForce']:.6f} | {r['inference_seconds_per_1000_flows']*1000:.4f} | |")
        for r in sel["ineligible"]:
            L.append(f"| - | {r['candidate']} | no | {r['mean_macro_f1_fixed5']:.6f} | {r['worst_seed_macro_f1_fixed5']:.6f} | "
                     f"{r['mean_recall_DoS_DDoS']:.6f} | {r['mean_recall_BruteForce']:.6f} | {r['inference_seconds_per_1000_flows']*1000:.4f} | {'; '.join(r['reasons'])} |")
    else:
        L.append(f"- selection not computed: {summary.get('selection_error')}")
    L.append("")
    L.append("## 6. Validation grouped selector / DoS collapse (selected run diagnostics)")
    L.append("")
    L.append("Per-epoch logs (including per-class recall/pred share/support and gradient contributions) are in `logs/<candidate>/<fold>_seed_<seed>.jsonl` (e.g. `fold_a_seed_42.jsonl`); per-run summaries in `results/<candidate>/...json` contain `dos_collapse`.")
    L.append("")
    L.append("| candidate | flow_dim | loss | selector | order | bucket nodes (orig→bucket) | DoS collapse onset (fold_a) | best epoch (fold_a/fold_b, seed 42; grouped if C3 else pooled; XGB round+1) |")
    L.append("|---|---:|---|---|---|---|---|---|")
    for cid, e in cands.items():
        if not e.get("complete"):
            continue
        fd = e.get("factor_details", {})
        bs = fd.get("bucket_summary")
        btxt = "" if not bs else f"{bs.get('orig_service_nodes_total')}→{bs.get('bucket_service_nodes_total')}"
        dc = fd.get("dos_collapse", {})
        d0 = dc.get("fold_a") or {}
        onset = d0.get("onset_zero_recall_epoch")
        be = fd.get("best_epochs", {}).get("42", {})
        L.append(f"| {cid} | {fd.get('flow_dim')} | {fd.get('loss')} | {fd.get('selector')} | {fd.get('training_order')} | {btxt} | "
                 f"{'none' if onset is None else onset} | {be.get('fold_a')}/{be.get('fold_b')} |")
    L.append("")
    L.append("- C2 details: `gradient_contributions.csv` and `extreme_graph_impact.csv` (C0-GAT, C2-activity-equal, C2-class-weight; every epoch; per-class and per-activity loss/gradient-mass shares; extreme-large graphs defined as n_supervised >= 10,000, plus top-1/top-5 by n_supervised). Class weights are recorded in each C2-class-weight run JSON (`class_weights`).")
    L.append("- C3 details: per-epoch pooled and grouped validation metrics, per-class recall/precision/F1/support/pred share are in the JSONL logs; `best_epoch_pooled_selector`, `best_epoch_grouped_selector` and `dos_collapse` are in each C3 run JSON.")
    L.append("- C4/C5 details: `bucket_summary` is in C4-service-bucket run JSON; C4 hide-port/zero-service-attrs change only the service attribute columns and keep edges/history; C5 flow dims are in the table above; host behavior fit mean/scale are in prepared manifests and C5 feature metadata is dumped by prepare (`host_behavior_meta.json`).")
    L.append("")
    L.append("## 7. Failures")
    L.append("")
    if summary.get("failures"):
        for f in summary["failures"]:
            L.append(f"- {f.get('candidate')}/{f.get('fold')}/{f.get('seed')} [{f.get('stage')}]: {f.get('error')}")
    else:
        L.append("- none")
    L.append("")
    L.append("## 8. Evidence boundary")
    L.append("")
    for b in protocol.get("scope", {}).get("claims_forbidden", []):
        L.append(f"- forbidden claim: {b}")
    L.append("- No independent final-eval data; M5 blocked. Old frozen test is absorbed into development folds.")
    if mode == "smoke":
        L.append("- This smoke report is synthetic plumbing verification only.")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _write_checksums(out: Path) -> None:
    import hashlib

    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("checksums.txt",):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            lines.append(f"{h}  {p.relative_to(out)}")
    (out / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _env_info() -> Dict[str, Any]:
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "machine": platform.machine(), "cpu_count": os.cpu_count(),
           "torch": None, "xgboost": None, "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        pass
    try:
        import xgboost as xgb
        env["xgboost"] = getattr(xgb, "__version__", None)
    except Exception as e:
        env["xgboost_error"] = str(e)
    env["libomp_dir"] = os.environ.get("DYLD_LIBRARY_PATH", "")
    env["device"] = "cpu"
    return env


# ---------------------------------------------------------------------------
# Synthetic smoke data
# ---------------------------------------------------------------------------
def _batch_session(batch: str) -> str:
    return {"cb01": "Tue", "cb02": "Tue", "cb03": "Wed", "cb04": "Wed", "cb05": "ThuAM",
            "cb06": "ThuAM", "cb07": "FriPortScan", "cb08": "FriPortScan", "cb09": "FriPortScan",
            "cb10": "FriPortScan", "cb11": "FriPortScan", "cb12": "FriDDoS"}[batch]


SMOKE_ACTIVITIES = ["BENIGN", "DoS GoldenEye", "DoS Hulk", "FTP-Patator", "PortScan",
                    "SSH-Patator", "Web Attack - Brute Force", "Web Attack - XSS"]


def _make_smoke_graph(fold: str, batch: str, target_order: int, record_start: int, rng: np.random.Generator,
                      activity_vocab: Sequence[str]) -> Tuple[Dict[str, Any], List[Tuple[str, int, int, int]]]:
    session = _batch_session(batch)
    n_sup = 24; n_ctx = 6; n = n_sup + n_ctx
    # classes: [6,5,5,4,4] shuffled
    y_sup = np.concatenate([np.zeros(6, dtype=np.int8), np.ones(5, dtype=np.int8), np.full(5, 2, np.int8),
                            np.full(4, 3, np.int8), np.full(4, 4, np.int8)])
    rng.shuffle(y_sup)
    y = np.concatenate([y_sup, -np.ones(n_ctx, dtype=np.int8)]).astype(np.int8)
    # activities per class
    act_by_class = {0: ["BENIGN"], 1: ["PortScan"], 2: ["DoS Hulk", "DoS GoldenEye"],
                    3: ["FTP-Patator", "SSH-Patator"], 4: ["Web Attack - Brute Force", "Web Attack - XSS"]}
    activity = []
    for yy in y:
        if yy < 0:
            activity.append(-1)
        else:
            acts = act_by_class[int(yy)]
            activity.append(activity_vocab.index(acts[int(rng.integers(len(acts)))]))
    activity = np.array(activity, dtype=np.int16)
    f76 = rng.normal(size=(n, 76)).astype(np.float32)
    for i in range(n_sup):
        f76[i, int(y_sup[i])] += 1.8
    temporal = rng.normal(size=(n, 23)).astype(np.float32)
    hb_raw = rng.integers(0, 6, size=(n, 8)).astype(np.float32)
    hb_std = ((hb_raw - hb_raw.mean(axis=0, keepdims=True)) / (hb_raw.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)
    H, S = 4, 3
    host_x = rng.normal(size=(H, 2)).astype(np.float32)
    service_keys = ["21|6", "80|6", "443|6"]
    service_x = rng.normal(size=(S, 3)).astype(np.float32)
    svc_idx = rng.integers(0, S, size=n).astype(np.int64)
    deg = np.bincount(svc_idx, minlength=S).astype(np.float64)
    service_x_raw = np.column_stack([
        np.log1p(np.array([21, 80, 443], dtype=np.float64)),
        np.full(S, 6.0),
        np.log1p(deg),
    ]).astype(np.float32)
    src = rng.integers(0, H, size=n).astype(np.int64)
    dst = rng.integers(0, H, size=n).astype(np.int64)
    flow_ids = np.arange(n, dtype=np.int64)
    fwd_h = np.stack([np.concatenate([flow_ids, flow_ids]), np.concatenate([src, dst])], axis=0)
    rev_h = np.stack([np.concatenate([src, dst]), np.concatenate([flow_ids, flow_ids])], axis=0)
    fwd_s = np.stack([flow_ids, svc_idx], axis=0)
    rev_s = np.stack([svc_idx, flow_ids], axis=0)
    edge_index = {("flow", "to", "host"): fwd_h, ("host", "rev_to", "flow"): rev_h,
                  ("flow", "to", "service"): fwd_s, ("service", "rev_to", "flow"): rev_s}
    record = np.arange(record_start, record_start + n, dtype=np.int64)
    keys = [(session, int(r)) for r in record]
    window_start = str(pd.Timestamp("2017-07-04 09:00:00") + pd.Timedelta(minutes=int(target_order)))
    g = {
        "window_key": f"{session}|{window_start}", "session": session, "window_start": window_start,
        "epoch": fold, "scope": "fit" if batch in mc.FOLD_TRAIN_BATCHES[fold] else "aux",
        "target_order": int(target_order), "old_start_scored": True,
        "n_flows": n, "n_hosts": H, "n_services": S,
        "flow_keys": keys, "y": y, "supervised": (y >= 0),
        "flow76_std": f76, "temporal_std": temporal,
        "host_keys": [f"h{i}" for i in range(H)], "service_keys": service_keys,
        "host_x": host_x, "service_x": service_x, "service_x_raw": service_x_raw,
        "src_idx": src, "dst_idx": dst, "svc_idx": svc_idx, "edge_index": edge_index,
        "graph_fingerprint": f"smoke_{fold}_{batch}_{target_order}",
        "obs_index": record.copy(), "activity_code": activity,
        "batch_code": np.full(n, list(mc.ALL_BATCHES).index(batch), dtype=np.int16),
        "hb_raw": hb_raw, "hb_std": hb_std,
    }
    rows = []
    for i in range(n_sup):
        rows.append((session, int(record[i]), int(y[i]), int(activity[i])))
    return g, rows


def make_smoke_data(seeds: Sequence[int] = SMOKE_SEEDS) -> Dict[str, Any]:
    rng = np.random.default_rng(20261230)
    activity_vocab = list(SMOKE_ACTIVITIES)
    data: Dict[str, Any] = {"mode": "smoke", "activity_vocab": activity_vocab,
                            "batch_vocab": list(mc.ALL_BATCHES), "folds": {}, "seeds": list(seeds)}
    record = 100000
    target_order = 0
    oof_rows = []
    for fold in mc.FOLDS:
        graphs_fit, graphs_val = [], []
        for batch in mc.FOLD_TRAIN_BATCHES[fold]:
            g, _ = _make_smoke_graph(fold, batch, target_order, record, rng, activity_vocab)
            graphs_fit.append(g); record += g["n_flows"]; target_order += 1
        for batch in mc.FOLD_VAL_BATCHES[fold]:
            g, rows = _make_smoke_graph(fold, batch, target_order, record, rng, activity_vocab)
            graphs_val.append(g)
            for j, (s, r, y, a) in enumerate(rows):
                oof_rows.append({"session": s, "record": r, "fold": fold, "y": y,
                                 "activity": activity_vocab[a], "capture_batch": batch,
                                 "window_key": g["window_key"], "target_order": target_order,
                                 "node_index": j, "n_window_nodes": g["n_flows"],
                                 "n_window_supervised": int(g["supervised"].sum()),
                                 "graph_fingerprint": g["graph_fingerprint"]})
            record += g["n_flows"]; target_order += 1
        data["folds"][fold] = {"graphs_fit": graphs_fit, "graphs_val": graphs_val,
                               "meta": {"fold": fold, "n_fit_graphs": len(graphs_fit), "n_val_graphs": len(graphs_val)}}
    man = pd.DataFrame(oof_rows)
    so = {s: i for i, s in enumerate(mc.SESSION_ORDER)}
    man["_so"] = man["session"].map(so).fillna(99).astype(int)
    man = man.sort_values(["_so", "record"], kind="stable").drop(columns=["_so"]).reset_index(drop=True)
    man["oof_order"] = np.arange(len(man), dtype=np.int64)
    data["oof_manifest"] = man
    return data


# ---------------------------------------------------------------------------
# CLI modes
# ---------------------------------------------------------------------------
def _all_tasks(seeds: Sequence[int], candidates: Sequence[str], folds: Sequence[str] = mc.FOLDS) -> List[Dict[str, Any]]:
    return [{"candidate": c, "fold": f, "seed": int(s)} for c in candidates for f in folds for s in seeds]


def run_smoke(args) -> int:
    run_id = str(args.run_id).replace("/", "_")
    out = ROOT / "results/p2" / f"m3_smoke_{run_id}"
    if out.exists():
        print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    data = make_smoke_data()
    candidates = _read_candidate_arg(args.candidates) or [c["id"] for c in mc.CANDIDATES]
    for c in candidates:
        if c not in mc.CANDIDATE_BY_ID:
            print(f"unknown candidate {c}", file=sys.stderr); return 2
    tasks = _all_tasks(SMOKE_SEEDS, candidates)
    train_cfg = dict(SMOKE_BUDGET)
    failures = []
    for i, task in enumerate(tasks, 1):
        try:
            r = run_one_task(task, data, train_cfg, out, write_artifacts=True)
            print(f"[smoke {i}/{len(tasks)}] {task['candidate']} {task['fold']} seed={task['seed']} "
                  f"best_epoch={r.get('best_epoch')} sel={r.get('selector_value')}", flush=True)
        except Exception as e:
            failures.append({"candidate": task["candidate"], "fold": task["fold"], "seed": task["seed"],
                             "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
            print(f"[smoke {i}/{len(tasks)}] FAILED {task}: {e}", flush=True)
    summary = aggregate_run(out, data, "smoke", mc.load_protocol(), candidates, SMOKE_SEEDS)
    summary["failures"] = failures + summary.get("failures", [])
    mc.write_json(out / "failures.json", {"failures": summary["failures"], "n": len(summary["failures"])})
    # harness manifest
    mc.write_json(out / "manifest.json", {
        "run_id": out.name, "stage": "m3_smoke_SYNTHETIC_NOT_EVIDENCE", "created_at": mc.now_iso(),
        "mode": "smoke", "seeds": list(SMOKE_SEEDS), "candidates": candidates,
        "budget": train_cfg, "elapsed_s": round(time.perf_counter() - t0, 2),
        "code_sha256": {name: mc.sha256_file(ROOT / "scripts/p2" / name) for name in
                        ("m3_train.py", "m3_models.py", "m3_features.py", "m3_metrics.py", "m3_common.py")},
        "protocol_sha256": mc.protocol_sha256(),
        "environment": _env_info(),
        "synthetic_only": True, "used_raw_data": False,
        "note": "Tiny synthetic tensors and reduced budgets; plumbing verification only; NOT M3 evidence.",
        "failures": summary["failures"],
    })
    _write_checksums(out)
    print(f"[smoke] wrote {out} failures={len(summary['failures'])} elapsed={round(time.perf_counter()-t0,1)}s", flush=True)
    return 0 if not summary["failures"] else 1


def _read_candidate_arg(val: Optional[str]) -> Optional[List[str]]:
    if not val:
        return None
    return [x.strip() for x in str(val).split(",") if x.strip()]


def run_formal(args) -> int:
    proto = mc.load_protocol(args.protocol)
    gate = mc.go_gate(proto, go_flag=args.go, require_frozen=True)
    if not gate["allowed"]:
        print("REFUSE: formal M3 training requires strict v2 freeze + independent review + explicit GO.\nReasons: "
              + "; ".join(gate["reasons"]), file=sys.stderr)
        return 3
    run_id = str(args.run_id).replace("/", "_")
    out = ROOT / "results/p2" / f"m3_{run_id}"
    if not (out / "prepared" / "prepared_manifest.json").exists():
        print(f"REFUSE: prepared M3 cache missing under {out}/prepared; run m3_prepare.py first.", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    data = load_prepared_data(out)
    checks = validate_prepared_for_formal(data, proto, out)
    print(f"[formal] prepared checks passed ({len(checks['checks'])} checks); oof={len(data['oof_manifest'])}", flush=True)
    jobs = int(args.jobs)
    if jobs < 1 or jobs > 3:
        print("REFUSE: --jobs must be 1..3 (pre-registered 3 workers x 4 threads)", file=sys.stderr)
        return 2
    candidates = _read_candidate_arg(args.candidates) or [c["id"] for c in mc.CANDIDATES]
    for c in candidates:
        if c not in mc.CANDIDATE_BY_ID:
            print(f"unknown candidate {c}", file=sys.stderr); return 2
    seeds = list(mc.SEEDS)
    tasks = _all_tasks(seeds, candidates)
    # resume / overwrite policy
    results_dir = out / "results"
    existing = list(results_dir.rglob("*.json")) if results_dir.exists() else []
    if existing and not args.resume:
        print(f"REFUSE: {out} already has {len(existing)} run results; use --resume to continue", file=sys.stderr)
        return 2
    done = set()
    if args.resume:
        for t in tasks:
            rp = out / "results" / t["candidate"] / f"{t['fold']}_seed_{t['seed']}.json"
            pp = out / "predictions" / "per_run" / t["candidate"] / f"{t['fold']}_seed_{t['seed']}.parquet"
            if rp.exists() and pp.exists():
                done.add((t["candidate"], t["fold"], t["seed"]))
    todo = [t for t in tasks if (t["candidate"], t["fold"], t["seed"]) not in done]
    print(f"[formal] run={run_id} candidates={len(candidates)} tasks={len(tasks)} done={len(done)} todo={len(todo)} jobs={jobs}", flush=True)
    failures: List[Dict[str, Any]] = []
    train_cfg = dict(FORMAL_BUDGET)
    if jobs == 1:
        for i, task in enumerate(todo, 1):
            try:
                r = run_one_task(task, data, train_cfg, out, write_artifacts=True)
                print(f"[formal {i}/{len(todo)}] {task['candidate']} {task['fold']} seed={task['seed']} "
                      f"best_epoch={r.get('best_epoch')} sel={r.get('selector_value')} elapsed={r.get('elapsed_wall_s')}s", flush=True)
            except Exception as e:
                failures.append({"candidate": task["candidate"], "fold": task["fold"], "seed": task["seed"],
                                 "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
                print(f"[formal {i}/{len(todo)}] FAILED {task}: {e}", flush=True)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_worker_init,
                                 initargs=(str(out), str(args.protocol), train_cfg)) as ex:
            futs = {ex.submit(_worker_run, t): t for t in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                t = futs[fut]
                try:
                    r = fut.result()
                    if r.get("status") != "ok":
                        failures.append(r)
                        print(f"[formal {i}/{len(todo)}] FAILED {t['candidate']} {t['fold']} seed={t['seed']}: {r.get('error')}", flush=True)
                    else:
                        print(f"[formal {i}/{len(todo)}] {t['candidate']} {t['fold']} seed={t['seed']} "
                              f"best_epoch={r.get('best_epoch')} sel={r.get('selector_value')} elapsed={r.get('elapsed_wall_s')}s", flush=True)
                except Exception as e:
                    failures.append({"candidate": t["candidate"], "fold": t["fold"], "seed": t["seed"],
                                     "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
                    print(f"[formal {i}/{len(todo)}] FAILED {t}: {e}", flush=True)
    # aggregate
    summary = aggregate_run(out, data, "formal", proto, candidates, seeds)
    all_fail = failures + summary.get("failures", [])
    # manifest / environment / checksums
    man_meta = data["prepared_manifest"]
    mc.write_json(out / "manifest.json", {
        "run_id": out.name, "stage": "m3_formal_C0_C5", "created_at": mc.now_iso(),
        "mode": "formal", "status": "complete" if not all_fail else "completed_with_failures",
        "protocol_path": mc.relpath(Path(args.protocol)), "protocol_sha256": mc.protocol_sha256(args.protocol),
        "strict_v2_freeze": proto.get("strict_v2_freeze", {}),
        "prepared_manifest": man_meta,
        "prepared_checksums_sha256": mc.sha256_file(out / "prepared" / "prepared_checksums.txt") if (out / "prepared" / "prepared_checksums.txt").exists() else None,
        "seeds": seeds, "candidates": candidates, "folds": mc.FOLDS,
        "budget": train_cfg, "jobs": jobs,
        "oof_manifest": summary["oof_manifest"],
        "code_sha256": {name: mc.sha256_file(ROOT / "scripts/p2" / name) for name in
                        ("m3_train.py", "m3_models.py", "m3_features.py", "m3_metrics.py", "m3_common.py", "m3_prepare.py", "m3_folds.py")},
        "environment": _env_info(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "failures": all_fail,
        "commands": {
            "prepare": f".venv/bin/python -B scripts/p2/m3_prepare.py --run-id {run_id} --fold-cache-dir {man_meta['strict_v2'].get('fold_cache_dir')} --go",
            "train": f".venv/bin/python -B scripts/p2/m3_train.py --run-id {run_id} --go --jobs {jobs}",
            "recompute": f".venv/bin/python -B scripts/p2/m3_train.py --run-id {run_id} --recompute --jobs 1",
            "tests": ".venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_m3_*.py' -v",
        },
        "evidence_boundary": "development 2-fold batch-grouped OOF only; no independent final eval; no sealed test claim",
    })
    _write_checksums(out)
    print(f"[formal] done run={run_id} failures={len(all_fail)} elapsed={round(time.perf_counter()-t0,1)}s", flush=True)
    return 0 if not all_fail else 1


def run_recompute(args) -> int:
    run_id = str(args.run_id).replace("/", "_")
    out = ROOT / "results/p2" / f"m3_{run_id}"
    if not (out / "prepared" / "prepared_manifest.json").exists():
        print(f"REFUSE: prepared cache missing under {out}/prepared", file=sys.stderr); return 2
    data = load_prepared_data(out)
    proto = mc.load_protocol(args.protocol)
    candidates = _read_candidate_arg(args.candidates) or [c["id"] for c in mc.CANDIDATES]
    summary = aggregate_run(out, data, "formal", proto, candidates, list(mc.SEEDS))
    mc.write_json(out / "failures.json", {"failures": summary.get("failures", []), "n": len(summary.get("failures", []))})
    _write_checksums(out)
    print(f"[recompute] rebuilt summary/selection from saved predictions for {out.name}; failures={len(summary.get('failures', []))}", flush=True)
    return 0 if not summary.get("failures") else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P2 M3 training harness (formal GO-gated) / synthetic smoke")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--smoke", action="store_true", help="run tiny synthetic smoke only (no raw/strict data, no GO needed)")
    ap.add_argument("--recompute", action="store_true", help="rebuild summary/selection from saved OOF predictions only")
    ap.add_argument("--protocol", default=str(mc.PROTOCOL_PATH))
    ap.add_argument("--go", action="store_true", help="explicit GO for formal training (or M3_GO=1)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--candidates", default=None, help="optional comma-separated subset (debug/resume); formal default = all 15")
    args = ap.parse_args(argv)
    if args.smoke:
        return run_smoke(args)
    if args.recompute:
        return run_recompute(args)
    return run_formal(args)


if __name__ == "__main__":
    _ensure_libomp()
    raise SystemExit(main())
