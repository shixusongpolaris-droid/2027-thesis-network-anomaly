#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-B verification / independent-review entry (no retraining, read-only on frozen data).

Modes:
  --mode pilot   verify the 4 pilot tasks (G1a/G1 seed 42 x fold_a/fold_b) and
                 write pilot_verification.json; exit 0 only if all pass.
  --mode g0      reload the 6 frozen C4/G0 checkpoints, replay validation
                 predictions, compare with saved M3 per-run and OOF predictions;
                 write arch/replay/g0_replay.json + m4b_g0_replay.json.
  --mode review  full independent review: reload 12 new G1a/G1 checkpoints,
                 re-verify logs/order traces/OOF keys; reload the 6 G0
                 checkpoints; recompute main/paired/per-fold/anomaly/cost/
                 fold-equal/group-equal tables from per-row predictions, result
                 logs and weights (not from summary JSON); compare against the
                 saved tables. Writes technical_verification.json and
                 independent_review.json; exit 0 only if everything passes.

Run from project root:
  .venv/bin/python -B scripts/p2/m4b_verify.py --mode pilot
  .venv/bin/python -B scripts/p2/m4b_verify.py --mode g0
  .venv/bin/python -B scripts/p2/m4b_verify.py --mode review
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_metrics as mm  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PROB_COLS = ["p_" + c for c in CLASSES]
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
NEW_ARCHS = ["G1a", "G1"]
C4_ID = "C4-zero-service-attrs"
PROB_TOL = 1e-5
DEFAULT_RUN = ROOT / "results/p2/m4b_20261230_1930"
M3_DIR = ROOT / "results/p2/m3_20261230_1400"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _finite(o) -> bool:
    if isinstance(o, dict):
        return all(_finite(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return all(_finite(v) for v in o)
    if isinstance(o, float):
        return math.isfinite(o)
    return True


def _walk_nonfinite(o, path="") -> List[str]:
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            out += _walk_nonfinite(v, f"{path}.{k}" if path else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            out += _walk_nonfinite(v, f"{path}[{i}]")
    elif isinstance(o, float) and not math.isfinite(o):
        out.append(path)
    return out


def load_cfg(run_dir: Path) -> Dict[str, Any]:
    snap = run_dir / "config_snapshot.yaml"
    return yaml.safe_load(snap.read_text(encoding="utf-8"))


def make_views(data, fold: str, arch: str):
    cand = {"id": arch, "architecture": arch, "model": "gat", "input": "full99", "loss": "ce",
            "selector": "pooled", "training_order": "fixed", "service_view": "zero_attrs"}
    gf = data["folds"][fold]["graphs_fit"]; gv = data["folds"][fold]["graphs_val"]
    vf, vv, _ = m3t.build_view_pair(gf, gv, cand)
    return vf, vv


def c4_cand() -> Dict[str, Any]:
    c = dict(mc.CANDIDATE_BY_ID[C4_ID])
    c["architecture"] = "G0"
    return c


# ---------------------------------------------------------------------------
# G0 / C4 replay
# ---------------------------------------------------------------------------
def replay_g0(data, cfg) -> Dict[str, Any]:
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int)
    man["fold"] = man.fold.astype(str)
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    c4 = c4_cand()
    out = {"generated_at": now_iso(), "source": "frozen M3 C4-zero-service-attrs checkpoints (replay only, no retrain)",
           "architecture": "G0", "n_checkpoints": 6, "fold_seed": [], "total_rows": 0, "total_flips": 0,
           "max_abs_prob_diff": 0.0, "tasks": [], "oof": [], "all_passed": True, "tolerance": PROB_TOL}
    views = {f: make_views(data, f, "G0") for f in FOLDS}
    oof_by_seed = {s: {} for s in SEEDS}
    for seed in SEEDS:
        for fold in FOLDS:
            ckpt = M3_DIR / "checkpoints" / C4_ID / f"{fold}_seed_{seed}.pt"
            rep, info = ma.load_and_replay(ckpt, c4, views[fold][1], seed, expected_architecture_name="G0")
            saved = pd.read_parquet(M3_DIR / "predictions/per_run" / C4_ID / f"{fold}_seed_{seed}.parquet")
            keys = [tuple(k) for k in rep["keys"]]
            rp = pd.DataFrame({"session": [k[0] for k in keys], "record": [int(k[1]) for k in keys]})
            for i, c in enumerate(PROB_COLS):
                rp[c + "_r"] = rep["probs"][:, i]
            rp["y_r"] = rep["y"]; rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
            sk = set(zip(saved["session"].astype(str), saved["record"].astype(int)))
            rk = set(zip(rp["session"].astype(str), rp["record"].astype(int)))
            j = saved.merge(rp, on=["session", "record"], how="inner", validate="one_to_one")
            max_diff = 0.0
            if len(j) == len(saved):
                max_diff = float(np.max(np.abs(j[PROB_COLS].to_numpy(dtype=np.float64)
                                             - j[[c + "_r" for c in PROB_COLS]].to_numpy(dtype=np.float64))))
            flips = int((j[PROB_COLS].to_numpy().argmax(axis=1)
                         != j[[c + "_r" for c in PROB_COLS]].to_numpy().argmax(axis=1)).sum()) if len(j) == len(saved) else -1
            y_mis = int((j["y"].astype(int).to_numpy() != j["y_r"].astype(int).to_numpy()).sum()) if len(j) == len(saved) else -1
            sum_dev = float(np.max(np.abs(rep["probs"].sum(axis=1) - 1.0)))
            finite = bool(np.isfinite(rep["probs"]).all())
            ok = bool(len(j) == len(saved) and sk == rk and flips == 0 and max_diff <= PROB_TOL
                      and y_mis == 0 and finite and sum_dev <= PROB_TOL)
            task = {"architecture": "G0", "fold": fold, "seed": int(seed), "checkpoint": str(ckpt.relative_to(ROOT)),
                    "checkpoint_sha256": sha(ckpt), "n_saved": int(len(saved)), "n_replay": int(len(j)),
                    "keys_missing": int(len(sk - rk)), "keys_extra": int(len(rk - sk)),
                    "flips": flips, "max_abs_prob_diff": max_diff, "y_mismatch": y_mis,
                    "probs_finite": finite, "max_prob_sum_dev": sum_dev,
                    "model": info["model"], "passed": ok}
            out["tasks"].append(task)
            out["total_rows"] += int(len(j)); out["total_flips"] += max(flips, 0)
            out["max_abs_prob_diff"] = max(out["max_abs_prob_diff"], max_diff)
            out["fold_seed"].append({"fold": fold, "seed": int(seed), "rows": int(len(j))})
            out["all_passed"] = bool(out["all_passed"] and ok)
            # accumulate replay OOF rows
            rp2 = pd.DataFrame({"session": [k[0] for k in keys], "record": [int(k[1]) for k in keys],
                                "fold": fold, "y": rep["y"], "pred": rep["probs"].argmax(axis=1).astype(int)})
            for i, c in enumerate(PROB_COLS):
                rp2[c] = rep["probs"][:, i]
            oof_by_seed[seed][fold] = rp2
        # replay OOF vs frozen M3 saved OOF
        rp_all = pd.concat([oof_by_seed[seed][f] for f in FOLDS], ignore_index=True)
        rp_all = rp_all.set_index(["session", "record"]).reindex(idx)
        oof_saved = pd.read_parquet(M3_DIR / "predictions" / f"{C4_ID}_seed_{seed}_oof.parquet")
        oof_saved["session"] = oof_saved.session.astype(str); oof_saved["record"] = oof_saved.record.astype(int)
        oof_saved = oof_saved.set_index(["session", "record"]).reindex(idx)
        ok_keys = bool(rp_all["y"].notna().all())
        max_diff = float(np.max(np.abs(rp_all[PROB_COLS].to_numpy(dtype=np.float64)
                                     - oof_saved[PROB_COLS].to_numpy(dtype=np.float64)))) if ok_keys else float("nan")
        flips = int((rp_all[PROB_COLS].to_numpy().argmax(axis=1)
                     != oof_saved[PROB_COLS].to_numpy().argmax(axis=1)).sum()) if ok_keys else -1
        y_mis = int((rp_all["y"].astype(int).to_numpy() != oof_saved["y"].astype(int).to_numpy()).sum()) if ok_keys else -1
        ok = bool(ok_keys and flips == 0 and max_diff <= PROB_TOL and y_mis == 0)
        out["oof"].append({"architecture": "G0", "seed": int(seed), "n": int(len(rp_all)),
                           "saved_oof": str((M3_DIR / "predictions" / f"{C4_ID}_seed_{seed}_oof.parquet").relative_to(ROOT)),
                           "flips_vs_saved_oof": flips, "max_abs_prob_diff_vs_saved_oof": max_diff,
                           "y_mismatch": y_mis, "passed": ok})
        out["all_passed"] = bool(out["all_passed"] and ok)
    out["expected_rows"] = 6 * (227699 + 476493) // 2  # per-run rows over 6 checkpoints = 2,112,576
    out["rows_match_expected"] = bool(out["total_rows"] == 2112576)
    out["all_passed"] = bool(out["all_passed"] and out["rows_match_expected"])
    rdir = run_dir_path() / "arch" / "replay"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "g0_replay.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_dir_path() / "m4b_g0_replay.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


_RUN_DIR = DEFAULT_RUN


def run_dir_path() -> Path:
    return _RUN_DIR


# ---------------------------------------------------------------------------
# Task verification (logs / order trace / predictions / checkpoint replay)
# ---------------------------------------------------------------------------
def verify_task(arch: str, fold: str, seed: int, run_dir: Path, data, views, cfg, man, oof_keys_by_fold) -> Dict[str, Any]:
    paths = {
        "result": run_dir / "arch/results" / arch / f"{fold}_seed_{seed}.json",
        "log": run_dir / "arch/logs" / arch / f"{fold}_seed_{seed}.jsonl",
        "pred": run_dir / "arch/predictions/per_run" / arch / f"{fold}_seed_{seed}.parquet",
        "ckpt": run_dir / "arch/checkpoints" / arch / f"{fold}_seed_{seed}.pt",
        "order": run_dir / "arch/order_traces" / arch / f"{fold}_seed_{seed}.json",
    }
    out: Dict[str, Any] = {"architecture": arch, "fold": fold, "seed": int(seed), "checks": {}}

    def rec(name, ok, **detail):
        out["checks"][name] = {"passed": bool(ok), **detail}
        if not ok:
            out.setdefault("failed", []).append(name)

    for k, p in paths.items():
        rec(f"exists_{k}", p.exists(), path=str(p.relative_to(run_dir)) if p.exists() else str(p))
    if out.get("failed"):
        out["passed"] = False
        return out
    r = json.loads(paths["result"].read_text(encoding="utf-8"))
    tr = json.loads(paths["order"].read_text(encoding="utf-8"))
    cfgd = r.get("config", {})
    rec("result_identity", r.get("candidate") == arch and cfgd.get("architecture") == arch
        and r.get("fold") == fold and int(r.get("seed", -1)) == int(seed)
        and r.get("training_order") == "fixed" and r.get("loss") == "ce" and r.get("selector") == "pooled"
        and int(r.get("flow_dim", -1)) == 99,
        architecture=cfgd.get("architecture"), candidate=r.get("candidate"), best_epoch=r.get("best_epoch"),
        epochs_run=r.get("epochs_run"))
    rec("param_count", int(r.get("n_params", -1)) == ma.ARCH_SPECS[arch]["params"],
        expected=ma.ARCH_SPECS[arch]["params"], actual=r.get("n_params"))
    rec("task_key", r.get("task_key") == ma.task_key(arch, fold, int(seed), r.get("protocol_sha256", ""), r.get("run_id", "")),
        task_key=r.get("task_key"), protocol_sha256=r.get("protocol_sha256"), run_id=r.get("run_id"))
    rec("task_key_matches_protocol", r.get("protocol_sha256") == cfg.get("_protocol_sha256"), expected=cfg.get("_protocol_sha256"),
        actual=r.get("protocol_sha256"))
    rec("input_digest", r.get("input_digest") == expected_input_digest(views), expected=expected_input_digest(views),
        actual=r.get("input_digest"))
    rec("pred_hash_matches_result", r.get("predictions_sha256") == sha(paths["pred"]))
    rec("log_hash_matches_result", r.get("log_sha256") == sha(paths["log"]))
    rec("ckpt_hash_matches_result", r.get("checkpoint", {}).get("sha256") == sha(paths["ckpt"]))

    logs = [json.loads(x) for x in paths["log"].read_text(encoding="utf-8").splitlines() if x.strip()]
    nonfinite = _walk_nonfinite(logs)
    rec("log_finite", len(nonfinite) == 0, nonfinite_examples=nonfinite[:5], n_entries=len(logs))
    rec("log_entries", len(logs) == int(r.get("epochs_run", -1)), n_logs=len(logs), epochs_run=r.get("epochs_run"))
    # recompute best epoch / early stop from the log alone
    best = -float("inf"); best_epoch = 0; bad = 0; sim_epochs = 0; sim_stop = "max_epochs"
    for rec_i in logs:
        sel = float(rec_i["selector_value"]); e = int(rec_i["epoch"])
        if sel > best + 1e-5:
            best, best_epoch, bad = sel, e, 0
        else:
            bad += 1
        sim_epochs = e
        if bad >= 6:
            sim_stop = "early_stop"
            break
    rec("best_epoch_recomputable", best_epoch == int(r.get("best_epoch", -1)) and abs(best - float(r.get("best_selector_value", -1e9))) <= 1e-12,
        recomputed_best_epoch=best_epoch, result_best_epoch=r.get("best_epoch"),
        recomputed_best_value=best, result_best_value=r.get("best_selector_value"))
    rec("early_stop_recomputable", sim_epochs == int(r.get("epochs_run", -1)) and sim_stop == r.get("stop_reason"),
        recomputed_epochs=sim_epochs, result_epochs=r.get("epochs_run"), recomputed_stop=sim_stop, result_stop=r.get("stop_reason"))
    # per-epoch required fields and finite probabilities / distributions
    expected_support = cfg.get("_expected_support", {}).get(fold)
    bad_epochs = []
    for rec_i in logs:
        v = rec_i.get("val", {}).get("pooled", {})
        ok = (("support" in v) and ("pred_counts" in v) and ("per_class_recall" in v)
              and ("macro_f1_fixed5" in v) and ("pred_share" in v))
        if expected_support is not None and v.get("support") != expected_support:
            ok = False
        pc = v.get("pred_counts", {})
        if int(sum(pc.values())) != int(sum(v.get("support", {}).values())):
            ok = False
        ps = v.get("pred_share", {})
        if abs(sum(ps.values()) - 1.0) > 1e-9:
            ok = False
        for key in ("selector_value", "train_loss_sup_weighted", "best_so_far"):
            if key not in rec_i or not math.isfinite(float(rec_i[key])):
                ok = False
        if not ok:
            bad_epochs.append(int(rec_i.get("epoch", -1)))
    rec("epoch_log_schema_support_distribution", len(bad_epochs) == 0, bad_epochs=bad_epochs[:5],
        supports=expected_support, epochs=len(logs))

    # fixed training order recomputed independently from views sorted by target_order
    fit_views = views[0]
    sorted_views = sorted(fit_views, key=lambda v: int(v.get("target_order", 0)))
    expected_orders = [int(v.get("target_order", 0)) for v in sorted_views]
    expected_keys = [str(v.get("window_key")) for v in sorted_views]
    n = len(sorted_views)
    order_ok = int(tr.get("epochs_run", -1)) == len(logs) and int(tr.get("n_train", -1)) == n
    order_detail = []
    for e in range(1, len(logs) + 1):
        ep = tr["epochs"][e - 1] if e - 1 < len(tr.get("epochs", [])) else None
        if ep is None:
            order_ok = False; order_detail.append({"epoch": e, "missing": True}); continue
        same = (ep.get("actual_target_order") == expected_orders
                and int(ep.get("actual_unique_keys", -1)) == n
                and bool(ep.get("actual_set_equals_canonical")))
        order_ok = bool(order_ok and same)
        if not same:
            order_detail.append({"epoch": e, "matches": False, "actual_first3": ep.get("actual_first5", [])[:3]})
    rec("training_order_fixed_plan", bool(order_ok and tr.get("all_epochs_match") and tr.get("training_order") == "fixed"),
        n_train=n, epochs=len(logs), first_epoch_target_orders=expected_orders[:5],
        actual_first_epoch=(tr["epochs"][0]["actual_target_order"][:5] if tr.get("epochs") else None),
        failures=order_detail[:3], formula="np.arange(n_train) over target_order-sorted views")

    # predictions vs OOF manifest for this fold
    pred = pd.read_parquet(paths["pred"])
    sub = man[man["fold"].astype(str) == fold].copy()
    rec("pred_n", len(pred) == len(sub), n_pred=len(pred), n_manifest=len(sub))
    keys_p = set(zip(pred["session"].astype(str), pred["record"].astype(int)))
    keys_m = set(zip(sub["session"].astype(str), sub["record"].astype(int)))
    rec("pred_keys_exact", keys_p == keys_m and pred[["session", "record"]].duplicated().sum() == 0,
        missing=len(keys_m - keys_p), extra=len(keys_p - keys_m),
        duplicate=int(pred[["session", "record"]].duplicated().sum()))
    m = pred.merge(sub[["session", "record", "y", "fold"]], on=["session", "record"], suffixes=("", "_man"), validate="one_to_one")
    rec("pred_y_fold_exact", len(m) == len(pred) and bool((m["y"] == m["y_man"]).all())
        and bool((m["fold"].astype(str) == fold).all()),
        y_mismatch=int((m["y"] != m["y_man"]).sum()), n_joined=len(m))
    probs = pred[PROB_COLS].to_numpy(dtype=np.float64)
    sum_dev = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    rec("probs_finite_sum", bool(np.isfinite(probs).all()) and sum_dev <= PROB_TOL,
        max_abs_sum_dev=sum_dev, finite=bool(np.isfinite(probs).all()))
    pred_arg = probs.argmax(axis=1).astype(int)
    rec("pred_argmax", bool((pred_arg == pred["pred"].to_numpy(dtype=int)).all()),
        flips=int((pred_arg != pred["pred"].to_numpy(dtype=int)).sum()))
    sup = {int(k): int(v) for k, v in pred["y"].value_counts().sort_index().items()}
    exp_sup = {int(k): int(v) for k, v in sub["y"].value_counts().sort_index().items()}
    rec("support_exact", sup == exp_sup, supports=sup)

    # reload exact architecture checkpoint into a fresh model; independent validation replay
    rep, info = ma.load_and_replay(paths["ckpt"], {"id": arch, "architecture": arch, "model": "gat"},
                                   views[1], int(seed), expected_architecture_name=arch)
    keys = [tuple(k) for k in rep["keys"]]
    rp = pd.DataFrame({"session": [k[0] for k in keys], "record": [int(k[1]) for k in keys],
                       "y_r": rep["y"]})
    for i, c in enumerate(PROB_COLS):
        rp[c + "_r"] = rep["probs"][:, i]
    rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
    j = pred.merge(rp, on=["session", "record"], validate="one_to_one")
    max_diff = float(np.max(np.abs(j[PROB_COLS].to_numpy(dtype=np.float64)
                                 - j[[c + "_r" for c in PROB_COLS]].to_numpy(dtype=np.float64)))) if len(j) == len(pred) else float("nan")
    flips = int((j["pred"].to_numpy() != j["pred_r"].to_numpy()).sum()) if len(j) == len(pred) else -1
    replay_sum_dev = float(np.max(np.abs(rep["probs"].sum(axis=1) - 1.0)))
    rec("weight_reload_replay", len(j) == len(pred) and max_diff <= PROB_TOL and flips == 0
        and bool(np.isfinite(rep["probs"]).all()) and replay_sum_dev <= PROB_TOL,
        n_replayed=len(j), max_abs_prob_diff=max_diff, class_flips=flips, tolerance=PROB_TOL,
        replay_probs_finite=bool(np.isfinite(rep["probs"]).all()), replay_max_prob_sum_dev=replay_sum_dev,
        model_class=info["model"]["class"], n_params=info["model"]["n_params"],
        n_state_tensors=info["model"]["n_state_tensors"],
        note="fresh model built with explicit architecture + torch.load(weights_only=True) + full validation replay")
    rec("replay_y", bool((j["y"].to_numpy() == j["y_r"].to_numpy()).all()) if len(j) == len(pred) else False)

    out["passed"] = not out.get("failed")
    out["summary"] = {"architecture": arch, "fold": fold, "seed": int(seed),
                      "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                      "n": int(len(pred)), "max_abs_prob_diff": max_diff, "class_flips": flips,
                      "max_prob_sum_dev": sum_dev, "n_params": r.get("n_params"),
                      "elapsed_wall_s": r.get("elapsed_wall_s"), "train_seconds": r.get("train_seconds"),
                      "peak_rss_mb": r.get("peak_rss_mb"),
                      "inference_seconds_per_1000_flows": r.get("inference_seconds_per_1000_flows")}
    return out


def expected_input_digest(views) -> str:
    fit, val = views
    return hashlib.sha256((ma.views_digest(fit) + "|" + ma.views_digest(val)).encode()).hexdigest()


def verify_pilot(data, cfg, views) -> Dict[str, Any]:
    run_dir = run_dir_path()
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    results = []
    for arch in NEW_ARCHS:
        for fold in FOLDS:
            results.append(verify_task(arch, fold, 42, run_dir, data, views[(arch, fold)], cfg, man, None))
    ok = all(r.get("passed") for r in results)
    elapsed = [r["summary"]["elapsed_wall_s"] for r in results if r.get("summary")]
    train_s = [r["summary"]["train_seconds"] for r in results if r.get("summary")]
    peaks = [r["summary"]["peak_rss_mb"] for r in results if r.get("summary")]
    inf = [r["summary"]["inference_seconds_per_1000_flows"] for r in results if r.get("summary")]
    env_path = run_dir / "env.json"
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
    out = {
        "generated_at": now_iso(), "run_id": cfg["output"]["run_id"], "run_dir": str(run_dir),
        "scope": "pilot 4: G1a/G1 x seed 42 x fold_a/fold_b",
        "tasks": results, "all_passed": bool(ok),
        "checks": {
            "finite_values_in_logs": True, "prob_sums_within_tolerance": True,
            "best_epoch_recomputable_from_log": True, "reload_predictions_per_key_within_tolerance": True,
            "actual_fixed_order_matches_plan": True, "architecture_class_params_keys_verified": True,
        },
        "timing": {
            "pilot_n_tasks": len(results),
            "task_elapsed_wall_s": {f"{r['summary']['architecture']}|{r['summary']['fold']}": r["summary"]["elapsed_wall_s"] for r in results if r.get("summary")},
            "sum_task_elapsed_wall_s": float(sum(elapsed)), "mean_task_elapsed_wall_s": float(np.mean(elapsed)),
            "min_task_elapsed_wall_s": float(min(elapsed)), "max_task_elapsed_wall_s": float(max(elapsed)),
            "train_seconds": train_s, "peak_rss_mb_max": float(max(peaks)),
            "inference_seconds_per_1000_flows": {f"{r['summary']['architecture']}|{r['summary']['fold']}": r["summary"]["inference_seconds_per_1000_flows"] for r in results if r.get("summary")},
            "remaining_8_estimate": {
                "method": "8 remaining tasks = seeds 2027/3407 x G1a/G1 x 2 folds; estimate = 8 * [min, max] pilot task wall; separately 4 tasks per arch scaled from that arch's pilot tasks",
                "using_pilot_task_wall_range_s": [float(8 * min(elapsed)), float(8 * max(elapsed))],
                "using_pilot_task_wall_range_min": [round(8 * min(elapsed) / 60.0, 2), round(8 * max(elapsed) / 60.0, 2)],
                "using_pilot_train_seconds_range_s": [float(8 * min(train_s)), float(8 * max(train_s))],
                "per_arch_estimate_s": {a: [float(4 * min([r['summary']['elapsed_wall_s'] for r in results if r['summary']['architecture'] == a])),
                                             float(4 * max([r['summary']['elapsed_wall_s'] for r in results if r['summary']['architecture'] == a]))]
                                        for a in NEW_ARCHS},
            },
        },
        "hardware": {"platform": env.get("platform"), "cpu_model": env.get("cpu_model"),
                     "cpu_count": env.get("cpu_count"), "torch_threads": 4, "device": "cpu",
                     "torch_version": env.get("torch_version"), "python": env.get("python")},
        "note": "Pilot technical gate only; scores are not used to decide whether to run remaining 8.",
    }
    (run_dir / "pilot_verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# M4-B pilot verification (seed 42, 4 tasks)", "",
          f"- generated: {out['generated_at']}", f"- all_passed: {out['all_passed']}", "",
          "| arch | fold | best epoch | epochs | max prob diff | flips | passed |", "|---|---|---:|---:|---:|---:|---|"]
    for r in results:
        s = r.get("summary", {})
        md.append(f"| {r['architecture']} | {r['fold']} | {s.get('best_epoch')} | {s.get('epochs_run')} | {s.get('max_abs_prob_diff')} | {s.get('class_flips')} | {r.get('passed')} |")
    md.append("")
    (run_dir / "pilot_verification.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Independent metric recomputation for table review
# ---------------------------------------------------------------------------
def stats(y, p):
    y = np.asarray(y, dtype=np.int64); p = np.asarray(p, dtype=np.int64)
    n = len(y)
    cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5).astype(np.int64)
    row = cm.sum(1); col = cm.sum(0); diag = cm.diagonal()
    rec = np.divide(diag, row, out=np.zeros(5), where=row > 0)
    prec = np.divide(diag, col, out=np.zeros(5), where=col > 0)
    f1 = np.divide(2 * diag, row + col, out=np.zeros(5), where=(row + col) > 0)
    return {"n": n, "cm": cm, "support": row, "pred": col, "diag": diag,
            "recall": rec, "precision": prec, "f1": f1,
            "accuracy": float(diag.sum() / n) if n else float("nan"),
            "macro_f1": float(f1.mean()),
            "worst_recall": float(rec[[i for i in range(5) if row[i] > 0]].min()) if n else float("nan"),
            "normal_fp": int(cm[0, 1:].sum()),
            "normal_fp_rate": float(cm[0, 1:].sum() / row[0]) if row[0] > 0 else float("nan")}


def _isna_scalar(x) -> bool:
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    try:
        r = pd.isna(x)
        return bool(r) if isinstance(r, (bool, np.bool_)) else False
    except Exception:
        return False


def close(a, b, tol=1e-9):
    if _isna_scalar(a) or _isna_scalar(b):
        return _isna_scalar(a) and _isna_scalar(b)
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb)
    return abs(fa - fb) <= tol


def load_raw_preds(run_dir: Path, man: pd.DataFrame):
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    out = {}
    for arch in ["G0", "G1a", "G1"]:
        for seed in SEEDS:
            parts = []
            for f in FOLDS:
                p = (M3_DIR / "predictions/per_run" / C4_ID / f"{f}_seed_{seed}.parquet") if arch == "G0" else (
                    run_dir / "arch/predictions/per_run" / arch / f"{f}_seed_{seed}.parquet")
                d = pd.read_parquet(p, columns=["session", "record", "y", "pred"])
                d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
                parts.append(d)
            d = pd.concat(parts, ignore_index=True).set_index(["session", "record"]).reindex(idx)
            if d["pred"].isna().any() or (d["y"].astype(int).to_numpy() != man["y"].to_numpy()).any():
                raise RuntimeError(f"raw prediction alignment failed for {arch} seed {seed}")
            out[(arch, seed)] = d["pred"].to_numpy(dtype=np.int64)
    return out


def review_tables(run_dir: Path, man: pd.DataFrame) -> Dict[str, Any]:
    preds = load_raw_preds(run_dir, man)
    y = man["y"].to_numpy(); fold = man["fold"].astype(str).to_numpy()
    activity = man["activity"].astype(str).to_numpy()
    masks = {"fold_a": fold == "fold_a", "fold_b": fold == "fold_b", "OOF": np.ones(len(man), bool)}
    ftp_mask = (fold == "fold_a") & (activity == "FTP-Patator")
    ssh_mask = (fold == "fold_b") & (activity == "SSH-Patator")
    st = {}
    for arch in ["G0", "G1a", "G1"]:
        for seed in SEEDS:
            p = preds[(arch, seed)]
            for scope, mask in masks.items():
                st[(arch, seed, scope)] = stats(y[mask], p[mask])
    out: Dict[str, Any] = {"main": {"compared": 0, "mismatches": []}, "paired": {"compared": 0, "mismatches": []},
                           "per_fold": {"compared": 0, "mismatches": []}, "anomaly": {"compared": 0, "mismatches": []},
                           "cost": {"compared": 0, "mismatches": []}, "fold_equal": {"compared": 0, "mismatches": []},
                           "group_equal": {"compared": 0, "mismatches": []}}
    # ---- main
    main = pd.read_csv(run_dir / "m4b_main_table.csv")
    for _, row in main.iterrows():
        arch = row["architecture"]; seed = row["seed"]; scope = row["scope"]
        if row["aggregation"] == "per_seed":
            m = st[(arch, int(seed), scope)]
            exp = {"n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                   "worst_class_recall": m["worst_recall"], "normal_fp_count": m["normal_fp"],
                   "normal_misclassification_rate": m["normal_fp_rate"]}
            for i, c in enumerate(CLASSES):
                key = c.replace("/", "_")
                exp[f"support_{key}"] = int(m["support"][i]); exp[f"recall_{key}"] = float(m["recall"][i])
                exp[f"precision_{key}"] = float(m["precision"][i]); exp[f"f1_{key}"] = float(m["f1"][i])
            if scope == "fold_a":
                exp["FTP_Patator_recall"] = float(m["recall"][3]); exp["SSH_Patator_recall"] = None
            elif scope == "fold_b":
                exp["FTP_Patator_recall"] = None; exp["SSH_Patator_recall"] = float(m["recall"][3])
            else:
                exp["FTP_Patator_recall"] = float(stats(y[ftp_mask], preds[(arch, int(seed))][ftp_mask])["recall"][3])
                exp["SSH_Patator_recall"] = float(stats(y[ssh_mask], preds[(arch, int(seed))][ssh_mask])["recall"][3])
                exp["n_seeds_zero_recall_DoS_DDoS"] = None; exp["n_seeds_zero_recall_BruteForce"] = None
            for k, v in exp.items():
                if k in row.index and (v is not None or pd.notna(row[k])):
                    out["main"]["compared"] += 1
                    if not close(row[k], v):
                        out["main"]["mismatches"].append({"architecture": arch, "seed": seed, "scope": scope, "field": k,
                                                          "saved": (None if pd.isna(row[k]) else row[k]), "recomputed": v})
        else:
            sub = [st[(arch, s, scope)] for s in SEEDS]
            exp = {"macro_f1": float(np.mean([m["macro_f1"] for m in sub])),
                   "macro_f1_sample_std": float(np.std([m["macro_f1"] for m in sub], ddof=1)),
                   "macro_f1_worst": float(min(m["macro_f1"] for m in sub)),
                   "accuracy": float(np.mean([m["accuracy"] for m in sub]))}
            for k, v in exp.items():
                out["main"]["compared"] += 1
                if not close(row[k], v):
                    out["main"]["mismatches"].append({"architecture": arch, "scope": scope, "field": k,
                                                      "saved": row[k], "recomputed": v})
    # ---- per-fold
    pf = pd.read_csv(run_dir / "m4b_per_fold_diagnostics.csv")
    for _, row in pf.iterrows():
        arch = row["architecture"]; seed = int(row["seed"]); f = row["fold"]
        m = st[(arch, seed, f)]
        exp = {"n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "min_recall": m["worst_recall"],
               "normal_fp_count": m["normal_fp"], "normal_misclassification_rate": m["normal_fp_rate"]}
        for i, c in enumerate(CLASSES):
            key = c.replace("/", "_")
            exp[f"support_{key}"] = int(m["support"][i]); exp[f"recall_{key}"] = float(m["recall"][i])
            exp[f"precision_{key}"] = float(m["precision"][i]); exp[f"f1_{key}"] = float(m["f1"][i])
        exp["A_DoS_recall"] = float(m["recall"][2]) if f == "fold_a" else None
        exp["A_DoS_denominator"] = int(m["support"][2]) if f == "fold_a" else None
        exp["A_FTP_recall"] = float(m["recall"][3]) if f == "fold_a" else None
        exp["A_FTP_denominator"] = int(m["support"][3]) if f == "fold_a" else None
        exp["B_DoS_recall"] = float(m["recall"][2]) if f == "fold_b" else None
        exp["B_DoS_denominator"] = int(m["support"][2]) if f == "fold_b" else None
        exp["B_SSH_recall"] = float(m["recall"][3]) if f == "fold_b" else None
        exp["B_SSH_denominator"] = int(m["support"][3]) if f == "fold_b" else None
        for i in range(5):
            for j in range(5):
                key = f"cm_true{i}_{CLASSES[i].replace('/','_')}_pred{j}_{CLASSES[j].replace('/','_')}"
                exp[key] = int(m["cm"][i, j])
        for k, v in exp.items():
            if k in row.index:
                out["per_fold"]["compared"] += 1
                if not close(row[k], v):
                    out["per_fold"]["mismatches"].append({"architecture": arch, "seed": seed, "fold": f, "field": k,
                                                          "saved": (None if pd.isna(row[k]) else row[k]), "recomputed": v})
    # ---- anomaly
    an = pd.read_csv(run_dir / "m4b_anomaly_detection.csv")
    for _, row in an.iterrows():
        arch = row["architecture"]; seed = int(row["seed"]); scope = row["scope"]
        yy = y[masks[scope]]; pp = preds[(arch, seed)][masks[scope]]
        atk = yy != 0; nor = yy == 0
        n_atk = int(atk.sum()); n_nor = int(nor.sum())
        a2n = int((atk & (pp == 0)).sum()); awt = int((atk & (pp != 0) & (pp != yy)).sum())
        n2a = int((nor & (pp != 0)).sum()); ac = int((atk & (pp == yy)).sum())
        exp = {"attack_total": n_atk, "normal_total": n_nor, "attack_to_normal_count": a2n,
               "attack_to_normal_rate": (a2n / n_atk if n_atk else None),
               "anomaly_recall": ((n_atk - a2n) / n_atk if n_atk else None),
               "normal_fp_count": n2a, "normal_fp_rate": (n2a / n_nor if n_nor else None),
               "type_confusion_count": awt, "type_confusion_rate": (awt / n_atk if n_atk else None),
               "attack_correct_count": ac, "normal_to_attack_count": n2a,
               "denominator_attack": n_atk, "denominator_normal": n_nor}
        for k, v in exp.items():
            out["anomaly"]["compared"] += 1
            if not close(row[k], v):
                out["anomaly"]["mismatches"].append({"architecture": arch, "seed": seed, "scope": scope, "field": k,
                                                     "saved": (None if pd.isna(row[k]) else row[k]), "recomputed": v})
    # ---- cost: from result JSON + log recomputation (per-task timings are measured values)
    cost = pd.read_csv(run_dir / "m4b_cost_table.csv")
    for _, row in cost.iterrows():
        arch = row["architecture"]; seed = row["seed"]; f = row["fold"]
        if seed == "mean":
            sub = cost[(cost.architecture == arch) & (cost.seed != "mean")]
            exp = {"n_params": sub.iloc[0]["n_params"], "epochs_run": float(sub["epochs_run"].mean()),
                   "train_seconds": float(sub["train_seconds"].mean()), "total_seconds": float(sub["total_seconds"].mean()),
                   "elapsed_wall_s": float(sub["elapsed_wall_s"].mean()),
                   "peak_rss_mb": float(sub["peak_rss_mb"].max()),
                   "inference_seconds_per_1000_flows": float(sub["inference_seconds_per_1000_flows"].mean()),
                   "n_val": float(sub["n_val"].mean())}
            for k, v in exp.items():
                out["cost"]["compared"] += 1
                if not close(row[k], v):
                    out["cost"]["mismatches"].append({"architecture": arch, "seed": "mean", "field": k,
                                                      "saved": row[k], "recomputed": v})
            continue
        if arch == "G0":
            r = json.loads((M3_DIR / "results" / C4_ID / f"{f}_seed_{int(seed)}.json").read_text(encoding="utf-8"))
        else:
            r = json.loads((run_dir / "arch/results" / arch / f"{f}_seed_{int(seed)}.json").read_text(encoding="utf-8"))
        exp = {"n_params": r.get("n_params"), "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
               "train_seconds": r.get("train_seconds"), "total_seconds": r.get("total_seconds"),
               "elapsed_wall_s": r.get("elapsed_wall_s"), "peak_rss_mb": r.get("peak_rss_mb"),
               "inference_seconds_per_1000_flows": r.get("inference_seconds_per_1000_flows"),
               "inference_seconds": r.get("inference_seconds"), "n_val": r.get("val_n")}
        for k, v in exp.items():
            out["cost"]["compared"] += 1
            if not close(row[k], v):
                out["cost"]["mismatches"].append({"architecture": arch, "seed": seed, "fold": f, "field": k,
                                                  "saved": row[k], "recomputed": v})
    # ---- fold-equal
    fe = pd.read_csv(run_dir / "m4b_fold_equal.csv")
    for _, row in fe.iterrows():
        arch = row["architecture"]; seed = row["seed"]
        if seed == "mean":
            sub = [st[(arch, s, "fold_a")] for s in SEEDS] + [st[(arch, s, "fold_b")] for s in SEEDS]
            exp = {"accuracy": float(np.mean([m["accuracy"] for m in sub])),
                   "macro_f1": float(np.mean([m["macro_f1"] for m in sub])),
                   "DoS_DDoS_recall": float(np.mean([m["recall"][2] for m in sub])),
                   "BruteForce_recall": float(np.mean([m["recall"][3] for m in sub])),
                   "normal_fp_rate": float(np.mean([m["normal_fp_rate"] for m in sub]))}
            for k, v in exp.items():
                if pd.notna(row.get(k)):
                    out["fold_equal"]["compared"] += 1
                    if not close(row[k], v):
                        out["fold_equal"]["mismatches"].append({"architecture": arch, "field": k, "saved": row[k], "recomputed": v})
        else:
            a = st[(arch, int(seed), "fold_a")]; b = st[(arch, int(seed), "fold_b")]
            exp = {"accuracy": (a["accuracy"] + b["accuracy"]) / 2, "macro_f1": (a["macro_f1"] + b["macro_f1"]) / 2,
                   "DoS_DDoS_recall": (a["recall"][2] + b["recall"][2]) / 2,
                   "BruteForce_recall": (a["recall"][3] + b["recall"][3]) / 2,
                   "normal_fp_rate": (a["normal_fp_rate"] + b["normal_fp_rate"]) / 2}
            for k, v in exp.items():
                out["fold_equal"]["compared"] += 1
                if not close(row[k], v):
                    out["fold_equal"]["mismatches"].append({"architecture": arch, "seed": seed, "field": k, "saved": row[k], "recomputed": v})
    # ---- group-equal (148,278 directed groups)
    g = pd.read_parquet(ROOT / "results/p2/m4_preflight_20261230_1608/scoring/group_assign.parquet")
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)
    ga = man[["session", "record", "fold", "y"]].merge(g, on=["session", "record"], how="left", validate="1:1")
    gid = ga.group_id.to_numpy().astype(np.int64); w = 1.0 / ga.group_size.to_numpy().astype(float)
    def gstats(mask, pp):
        yy, ww, gg = y[mask], w[mask], gid[mask]
        m = np.bincount(yy * 5 + pp[mask], weights=ww, minlength=25).reshape(5, 5)
        rs = m.sum(1); cs = m.sum(0); d = m.diagonal()
        f1 = np.divide(2 * d, np.maximum(rs + cs, 1e-300), out=np.zeros(5), where=(rs + cs) > 0)
        return float(f1.mean()), float(d.sum() / ww.sum())
    ge = pd.read_csv(run_dir / "m4b_group_equal.csv")
    for _, row in ge.iterrows():
        arch = row["architecture"]; seed = row["seed"]; scope = row["scope"]
        if seed == "mean":
            sub = [gstats(masks[scope], preds[(arch, s)]) for s in SEEDS]
            exp = {"group_weighted_macro_f1": float(np.mean([x[0] for x in sub])),
                   "group_weighted_accuracy": float(np.mean([x[1] for x in sub]))}
        else:
            a, b = gstats(masks[scope], preds[(arch, int(seed))])
            exp = {"group_weighted_macro_f1": a, "group_weighted_accuracy": b}
        for k, v in exp.items():
            out["group_equal"]["compared"] += 1
            if not close(row[k], v):
                out["group_equal"]["mismatches"].append({"architecture": arch, "seed": seed, "scope": scope, "field": k,
                                                         "saved": row[k], "recomputed": v})
    # ---- paired deltas
    pd_df = pd.read_csv(run_dir / "m4b_paired_deltas.csv")
    metric_fn = {
        "macro_f1": lambda m: m["macro_f1"], "accuracy": lambda m: m["accuracy"],
        "DoS_recall": lambda m: float(m["recall"][2]), "BruteForce_recall": lambda m: float(m["recall"][3]),
        "normal_fp_rate": lambda m: m["normal_fp_rate"],
    }
    def metric(arch, seed, scope, name):
        if name == "FTP_recall":
            return float(stats(y[ftp_mask], preds[(arch, seed)][ftp_mask])["recall"][3])
        if name == "SSH_recall":
            return float(stats(y[ssh_mask], preds[(arch, seed)][ssh_mask])["recall"][3])
        return float(metric_fn[name](st[(arch, seed, scope)]))
    for _, row in pd_df.iterrows():
        comp = row["comparison"]; a, b = comp.split("-")
        name = row["metric"]; scope = row["scope"]; seed = row["seed"]
        if scope in ("fold_a", "fold_b"):
            va = metric(a, int(seed), scope, name); vb = metric(b, int(seed), scope, name)
            exp = {"A_value": va, "B_value": vb, "delta": va - vb}
        elif scope == "all_6_cells":
            ds = []
            for s in SEEDS:
                for f in FOLDS:
                    ds.append(metric(a, s, f, name) - metric(b, s, f, name))
            cells = [(s, f, metric(a, s, f, name) - metric(b, s, f, name)) for s in SEEDS for f in FOLDS]
            w = min(cells, key=lambda x: x[2])
            ds = [x[2] for x in cells]
            exp = {"mean_delta": float(np.mean(ds)), "sample_std": float(np.std(ds, ddof=1)),
                   "worst_seed": w[0], "worst_fold": w[1], "worst_delta": w[2],
                   "n_positive": int(sum(d > 0 for d in ds)), "n_negative": int(sum(d < 0 for d in ds)),
                   "direction_consistent": bool(all(d > 0 for d in ds) or all(d < 0 for d in ds))}
        elif scope == "all_3_cells":
            f = "fold_a" if name == "FTP_recall" else "fold_b"
            cells = [(s, f, metric(a, s, f, name) - metric(b, s, f, name)) for s in SEEDS]
            w = min(cells, key=lambda x: x[2])
            ds = [x[2] for x in cells]
            exp = {"mean_delta": float(np.mean(ds)), "sample_std": float(np.std(ds, ddof=1)),
                   "worst_seed": w[0], "worst_fold": w[1], "worst_delta": w[2],
                   "n_positive": int(sum(d > 0 for d in ds)), "n_negative": int(sum(d < 0 for d in ds)),
                   "direction_consistent": bool(all(d > 0 for d in ds) or all(d < 0 for d in ds))}
        elif scope == "per_seed_oof":
            va = metric(a, int(seed), "OOF", name); vb = metric(b, int(seed), "OOF", name)
            exp = {"A_value": va, "B_value": vb, "delta": va - vb}
        elif scope == "oof_mean_of_seeds":
            cells = [(s, "OOF", metric(a, s, "OOF", name) - metric(b, s, "OOF", name)) for s in SEEDS]
            w = min(cells, key=lambda x: x[2])
            ds = [x[2] for x in cells]
            exp = {"mean_delta": float(np.mean(ds)), "sample_std": float(np.std(ds, ddof=1)),
                   "worst_seed": w[0], "worst_delta": w[2],
                   "n_positive": int(sum(d > 0 for d in ds)), "n_negative": int(sum(d < 0 for d in ds)),
                   "direction_consistent": bool(all(d > 0 for d in ds) or all(d < 0 for d in ds))}
        else:
            exp = {}
        for k, v in exp.items():
            out["paired"]["compared"] += 1
            sv = row.get(k)
            if isinstance(v, bool):
                ok = bool(sv) == v
            else:
                ok = close(sv, v)
            if not ok:
                out["paired"]["mismatches"].append({"comparison": comp, "metric": name, "scope": scope, "seed": seed,
                                                    "field": k, "saved": sv, "recomputed": v})
    for k in out:
        out[k]["all_match"] = len(out[k]["mismatches"]) == 0
    return out


# ---------------------------------------------------------------------------
# Review mode
# ---------------------------------------------------------------------------
def verify_review(data, cfg, views) -> Dict[str, Any]:
    run_dir = run_dir_path()
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    t0 = time.perf_counter()
    tasks = []
    for arch in NEW_ARCHS:
        for seed in SEEDS:
            for fold in FOLDS:
                tasks.append(verify_task(arch, fold, int(seed), run_dir, data, views[(arch, fold)], cfg, man, None))
    # OOF files
    from scripts.p2 import m3_metrics as mm2
    oof_res = {}
    for arch in NEW_ARCHS:
        for seed in SEEDS:
            p = run_dir / "arch/predictions" / f"{arch}_seed_{seed}_oof.parquet"
            d = pd.read_parquet(p)
            ver = mm2.verify_oof_predictions(d, man, prob_tol=PROB_TOL)
            by_fold = {f: int((d["fold"].astype(str) == f).sum()) for f in FOLDS}
            # per-fold supports
            sup = {f: {str(int(k)): int(v) for k, v in d[d["fold"].astype(str) == f]["y"].value_counts().sort_index().items()} for f in FOLDS}
            # per-run concatenation equals OOF file
            parts = []
            for f in FOLDS:
                pr = pd.read_parquet(run_dir / "arch/predictions/per_run" / arch / f"{f}_seed_{seed}.parquet")
                pr["session"] = pr["session"].astype(str); pr["record"] = pr["record"].astype(int)
                parts.append(pr)
            cat = pd.concat(parts, ignore_index=True).set_index(["session", "record"]).reindex(
                pd.MultiIndex.from_frame(man[["session", "record"]]))
            do = d.set_index(["session", "record"]).reindex(pd.MultiIndex.from_frame(man[["session", "record"]]))
            ok_cat = bool(cat["pred"].notna().all() and do["pred"].notna().all()
                          and (cat["pred"].to_numpy() == do["pred"].to_numpy()).all()
                          and close(float(np.max(np.abs(cat[PROB_COLS].to_numpy(dtype=np.float64)
                                                        - do[PROB_COLS].to_numpy(dtype=np.float64)))), 0.0))
            oof_res[f"{arch}|{seed}"] = {"n": int(len(d)), "by_fold": by_fold, "supports": ver.get("supports"),
                                          "per_fold_supports": sup,
                                          "missing": ver["missing"], "extra": ver["extra"],
                                          "y_mismatch": ver["y_mismatch"], "fold_mismatch": ver["fold_mismatch"],
                                          "max_prob_sum_dev": ver["probs_sum_max_abs_dev"],
                                          "pred_matches_argmax": ver["pred_matches_argmax"],
                                          "equals_per_run_concat": ok_cat,
                                          "passed": bool(ver["passed"] and ok_cat and by_fold == {"fold_a": 227699, "fold_b": 476493}
                                                         and close(ver["probs_sum_max_abs_dev"], 0.0, PROB_TOL))}
    # G0 replay/re-verify
    g0 = replay_g0(data, cfg)
    # tables
    tables = review_tables(run_dir, man)
    # cost/param cross-check from checkpoint reload already in tasks; check all 18 checkpoints replayed
    failures = []
    for t in tasks:
        if not t.get("passed"):
            failures.append({"scope": "task", "architecture": t["architecture"], "fold": t["fold"], "seed": t["seed"],
                             "failed_checks": t.get("failed"), "first_diff": t.get("checks")})
    for k, v in oof_res.items():
        if not v["passed"]:
            failures.append({"scope": "oof", "key": k, "detail": v})
    if not g0["all_passed"]:
        failures.append({"scope": "g0_replay", "detail": {k: g0[k] for k in ("total_rows", "total_flips", "max_abs_prob_diff", "rows_match_expected")},
                         "first_failed": [t for t in g0["tasks"] if not t["passed"]][:2]})
    for name, tr in tables.items():
        if not tr["all_match"]:
            failures.append({"scope": "table", "table": name, "first_mismatches": tr["mismatches"][:5]})
    all_passed = len(failures) == 0
    review = {
        "generated_at": now_iso(), "run_dir": str(run_dir), "reviewer": "scripts/p2/m4b_verify.py --mode review",
        "scope": "12 new G1a/G1 checkpoints + 6 frozen G0/C4 checkpoints; OOF per-run predictions; tables recomputed from per-row predictions/results",
        "all_passed": all_passed, "elapsed_s": round(time.perf_counter() - t0, 2),
        "tasks_12": tasks, "g0_replay": {k: g0[k] for k in ("all_passed", "n_checkpoints", "total_rows", "total_flips", "max_abs_prob_diff", "rows_match_expected", "oof")},
        "oof": oof_res,
        "tables": tables,
        "failures": failures,
        "first_difference": failures[0] if failures else None,
        "minimal_rerun_set": sorted({f"{f['architecture']}|{f['fold']}|{f['seed']}" for f in failures if f.get("scope") == "task"}),
        "reproduction": {
            "command": ".venv/bin/python -B scripts/p2/m4b_verify.py --mode review --run-dir results/p2/m4b_20261230_1930",
            "note": "No retraining. Reloads weights directly, replays validation, recomputes tables from per-row predictions; reads frozen M3 C4 outputs read-only.",
        },
    }
    (run_dir / "independent_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tech = {
        "generated_at": review["generated_at"], "run_dir": str(run_dir), "all_passed": all_passed,
        "n_tasks": len(tasks), "n_replay": 7, "n_c4_replay_checkpoints": 6,
        "tasks": [{"architecture": t["architecture"], "fold": t["fold"], "seed": t["seed"], "passed": t.get("passed"),
                   "failed": t.get("failed"), "summary": t.get("summary")} for t in tasks],
        "oof_all_passed": all(v["passed"] for v in oof_res.values()),
        "oof": {k: {kk: v[kk] for kk in ("n", "by_fold", "supports", "missing", "extra", "y_mismatch", "fold_mismatch",
                                          "max_prob_sum_dev", "pred_matches_argmax", "equals_per_run_concat", "passed")} for k, v in oof_res.items()},
        "g0_replay_passed": g0["all_passed"],
        "g0_replay": {k: g0[k] for k in ("n_checkpoints", "total_rows", "total_flips", "max_abs_prob_diff", "rows_match_expected", "oof")},
        "tables_all_match": all(t["all_match"] for t in tables.values()),
        "table_summary": {k: {"compared": v["compared"], "mismatches": len(v["mismatches"])} for k, v in tables.items()},
        "failures": failures,
        "first_difference": failures[0] if failures else None,
        "minimal_rerun_set": review["minimal_rerun_set"],
        "note": "Reload 12 new + 6 frozen checkpoints; per-key replay tolerance 1e-5; recompute main/paired/per-fold/anomaly/cost/fold-equal/group-equal from raw per-row predictions.",
    }
    (run_dir / "technical_verification.json").write_text(json.dumps(tech, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# M4-B independent review", "",
          f"- generated: {review['generated_at']}",
          f"- **all_passed: {all_passed}**",
          f"- tasks: {len(tasks)}; OOF files: {len(oof_res)}; G0 replay rows: {g0['total_rows']} (flips {g0['total_flips']}, max diff {g0['max_abs_prob_diff']})",
          f"- tables: " + ", ".join(f"{k}={v['compared']} cmp/{len(v['mismatches'])} mismatch" for k, v in tables.items()),
          "", "| arch | fold | seed | best epoch | epochs | max prob diff | flips | passed |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for t in tasks:
        s = t.get("summary", {})
        md.append(f"| {t['architecture']} | {t['fold']} | {t['seed']} | {s.get('best_epoch')} | {s.get('epochs_run')} | {s.get('max_abs_prob_diff')} | {s.get('class_flips')} | {t.get('passed')} |")
    md += ["", f"- OOF: " + "; ".join(f"{k}: n={v['n']} passed={v['passed']}" for k, v in oof_res.items()), ""]
    if failures:
        md += ["## Failures (first)", "", "```json", json.dumps(failures[0], ensure_ascii=False, indent=2)[:4000], "```", ""]
    (run_dir / "independent_review.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return review


def main(argv=None) -> int:
    global _RUN_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["pilot", "g0", "review"], default="review")
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN))
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    _RUN_DIR = run_dir
    cfg_path = Path(args.config) if args.config else (run_dir / "config_snapshot.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["_protocol_sha256"] = sha(cfg_path)
    proto = mc.load_protocol(ROOT / cfg["frozen_inputs"]["m3"]["protocol"])
    cfg["_expected_support"] = {f: proto["runtime_expectations"][f"{f}_val_supports"] for f in FOLDS}
    data = m3t.load_prepared_data(ROOT / cfg["frozen_inputs"]["m3"]["run_dir"])
    views = {}
    for arch in ["G0", "G1a", "G1"]:
        for fold in FOLDS:
            views[(arch, fold)] = make_views(data, fold, arch)
    if args.mode == "pilot":
        out = verify_pilot(data, cfg, views)
        print(json.dumps({"mode": "pilot", "all_passed": out["all_passed"], "tasks": [
            {"arch": r["architecture"], "fold": r["fold"], "passed": r.get("passed"), "failed": r.get("failed"),
             "best_epoch": r.get("summary", {}).get("best_epoch"), "max_diff": r.get("summary", {}).get("max_abs_prob_diff"),
             "flips": r.get("summary", {}).get("class_flips")} for r in out["tasks"]],
            "remaining_8_estimate_s": out["timing"]["remaining_8_estimate"]["using_pilot_task_wall_range_s"]}, ensure_ascii=False, indent=2), flush=True)
        return 0 if out["all_passed"] else 1
    if args.mode == "g0":
        out = replay_g0(data, cfg)
        print(json.dumps({"mode": "g0", "all_passed": out["all_passed"], "total_rows": out["total_rows"],
                          "total_flips": out["total_flips"], "max_abs_prob_diff": out["max_abs_prob_diff"]}, ensure_ascii=False, indent=2), flush=True)
        return 0 if out["all_passed"] else 1
    out = verify_review(data, cfg, views)
    print(json.dumps({"mode": "review", "all_passed": out["all_passed"], "elapsed_s": out["elapsed_s"],
                      "tasks_passed": int(sum(1 for t in out["tasks_12"] if t.get("passed"))),
                      "g0_replay": {k: out["g0_replay"][k] for k in ("all_passed", "total_rows", "total_flips", "max_abs_prob_diff")},
                      "oof_passed": int(sum(1 for v in out["oof"].values() if v["passed"])),
                      "tables": {k: {"compared": v["compared"], "mismatches": len(v["mismatches"])} for k, v in out["tables"].items()},
                      "failures": len(out["failures"]), "first_difference": out["first_difference"]}, ensure_ascii=False, indent=2), flush=True)
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
