#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 131 — formal 18-run training, replay verification and acceptance gates.

Subcommands:
  train-task  train one external task (model/seed/fold) with integrated guard
  verify-task replay best weights and verify probabilities/keys
  accept      technical acceptance for a seed batch or final (no performance gate)
  run-all     pilot 6 -> technical acceptance -> rest 12 -> final acceptance

Formal tasks are isolated subprocesses.  Training forward is train-mode with
gradients; validation/prediction/replay are eval/no-grad.  No extra training
outside the 18 pre-registered tasks is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import g1_sequence as gs  # noqa: E402
from scripts.p2 import sequence_130 as s130  # noqa: E402
from scripts.p2 import sequence_131 as s  # noqa: E402

CFG = s.CFG


def sha(path: Path) -> str:
    return s.sha256_file(path)


def read_json(path: Path) -> Any:
    return s.read_json(path)


def write_json(path: Path, obj: Any) -> None:
    s.write_json(path, obj)


def now() -> str:
    return time.strftime("%FT%T%z")


def task_dir(run_dir: Path, task_id: str) -> Path:
    return run_dir / "tasks" / task_id


def paths(run_dir: Path, task_id: str) -> Dict[str, Path]:
    d = task_dir(run_dir, task_id)
    return {
        "dir": d, "result": d / "result.json", "verification": d / "verification.json",
        "failure": d / "failure.json", "weights": d / "weights.pt",
        "predictions": d / "predictions.parquet",
        "epochs": d / "epochs.jsonl", "steps": d / "steps.jsonl",
        "checksums": d / "checksums.txt",
    }


def write_checksums(run_dir: Path) -> int:
    run_dir = Path(run_dir)
    root_checksums = (run_dir / "checksums.txt").resolve()
    files = sorted(p for p in run_dir.rglob("*")
                   if p.is_file() and p.resolve() != root_checksums)
    rows = []
    for p in files:
        rows.append(f"{sha(p)}  {p.relative_to(run_dir).as_posix()}")
    (run_dir / "checksums.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def verify_freeze(run_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    freeze_path = run_dir / "freeze.json"
    if not freeze_path.is_file():
        raise RuntimeError(f"missing freeze.json in {run_dir}")
    freeze = read_json(freeze_path)
    bad = []
    for rel, want in freeze.get("hashes", {}).items():
        p = Path(rel)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            bad.append({"path": rel, "reason": "missing"})
            continue
        actual = sha(p)
        if actual != want:
            bad.append({"path": rel, "expected": want, "actual": actual})
    if bad:
        raise RuntimeError(f"freeze verification failed ({len(bad)} files): {bad[:3]}")
    prereg_path = run_dir / freeze.get("preregistration_path", "preregistration.json")
    if sha(prereg_path) != freeze.get("preregistration_sha256"):
        raise RuntimeError("preregistration sha differs from freeze")
    prereg = read_json(prereg_path)
    return freeze, prereg


def validate_predictions(df: pd.DataFrame, man: pd.DataFrame, task: s.TaskSpec, *,
                         expected_rows: Optional[int] = None) -> Dict[str, Any]:
    required = ["model", "seed", "fold", "task_id", "session", "record", "window_key",
                "avail_window", "target_order", "node_index", "oof_order", "y", "y_class",
                "activity", "capture_batch", "p_Normal", "p_Scan", "p_DoS/DDoS",
                "p_BruteForce", "p_WebAttack", "pred", "pred_class"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"prediction columns missing: {missing}")
    if len(df) != int(expected_rows if expected_rows is not None else
                      (227699 if task.fold == "fold_a" else 476493)):
        raise RuntimeError(f"prediction rows {len(df)} != expected fold rows")
    if df.duplicated(["session", "record"]).any():
        raise RuntimeError("duplicate prediction keys")
    if not (df["model"].astype(str).eq(task.model).all()
            and df["seed"].astype(int).eq(task.seed).all()
            and df["fold"].astype(str).eq(task.fold).all()
            and df["task_id"].astype(str).eq(task.task_id).all()):
        raise RuntimeError("prediction identity columns differ from task")
    df = df.sort_values("oof_order", kind="mergesort").reset_index(drop=True)
    ref = man[man["fold"] == task.fold].sort_values("oof_order", kind="mergesort").reset_index(drop=True)
    if len(df) != len(ref):
        raise RuntimeError("prediction rows differ from M3 fold rows")
    for col in ("session", "record", "fold", "window_key", "avail_window", "target_order",
                "node_index", "oof_order", "y", "activity", "capture_batch"):
        a = df[col].astype(str).to_numpy() if col in ("session", "window_key", "avail_window", "activity", "capture_batch") else df[col].to_numpy()
        b = ref[col].astype(str).to_numpy() if col in ("session", "window_key", "avail_window", "activity", "capture_batch") else ref[col].to_numpy()
        if not np.array_equal(a, b):
            raise RuntimeError(f"prediction M3 alignment differs in column {col}")
    if not np.array_equal(df["y_class"].astype(str).to_numpy(),
                          np.array([s.CLASSES[int(v)] for v in ref["y"].to_numpy()])):
        raise RuntimeError("y_class differs from truth")
    p = df[s.PROBS].to_numpy(dtype=np.float64)
    if not bool(np.isfinite(p).all()):
        raise RuntimeError("non-finite prediction probability")
    sum_err = float(np.abs(p.sum(axis=1) - 1.0).max())
    maybe_prob_ok = sum_err <= float(CFG["acceptance"]["probability_sum_error"])
    pred = p.argmax(axis=1)
    argmax_ok = bool((df["pred"].to_numpy(dtype=np.int64) == pred).all())
    pred_class_ok = bool((df["pred_class"].astype(str).to_numpy()
                          == np.array([s.CLASSES[int(v)] for v in pred])).all())
    if not (maybe_prob_ok and argmax_ok and pred_class_ok):
        raise RuntimeError(f"prediction probability checks failed: sum_err={sum_err}, argmax={argmax_ok}")
    return {"rows": int(len(df)), "probability_sum_error": sum_err,
            "argmax_correct": argmax_ok, "pred_class_correct": pred_class_ok,
            "unique_keys": int(len(df)), "folds": {task.fold: int(len(df))},
            "probability_finite": True, "m3_alignment": True}


def _technical_flags_ok(task: s.TaskSpec, result: Mapping[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    tr = result.get("training", {})
    flags = tr.get("flags", {})
    epochs = int(tr.get("epochs_run", 0))
    steps = int(tr.get("optimizer_steps", 0))
    expected_steps = int(tr.get("expected_optimizer_steps", -1))
    graph_calls = result.get("graph_call_counts", {})
    checks = {
        "epochs_range": 1 <= epochs <= int(CFG["recipe"]["max_epochs"]),
        "best_epoch_range": 1 <= int(tr.get("best_epoch", 0)) <= epochs,
        "stop_reason": tr.get("stop_reason") in ("early_stop", "max_epochs"),
        "optimizer_steps_match": steps == expected_steps,
        "optimizer_counter_match": steps == int(result.get("optimizer_step_calls", -2)),
        "effective_history_update": tr.get("first_effective_update") is not None,
        "gru_update": bool(flags.get("gru_update_observed")),
        "proj_update": bool(flags.get("proj_update_observed")),
        "effective_history_observed": bool(flags.get("effective_history_observed")),
        "init_rng_matches": bool(result.get("initial", {}).get("rng_ok")),
        "init_state_matches": bool(result.get("initial", {}).get("state_ok")),
        "key_intersection_zero": int(result.get("key_info", {}).get("fit_val_key_intersection", -1)) == 0,
        "fit_keys_count": int(result.get("key_info", {}).get("fit_supervised_keys", -1))
                           == (476493 if task.fold == "fold_a" else 227699),
        "val_keys_count": int(result.get("key_info", {}).get("val_supervised_keys", -1))
                          == (227699 if task.fold == "fold_a" else 476493),
        "weights_present": bool(result.get("weights", {}).get("sha256")),
        "predictions_present": bool(result.get("predictions", {}).get("sha256")),
    }
    if task.model == "U":
        checks["graph_not_called"] = len(graph_calls) == 0
        checks["graph_flags_absent"] = (not flags.get("graph_grad_observed")
                                        and not flags.get("graph_update_observed"))
    else:
        checks["graph_called"] = len(graph_calls) > 0
        checks["graph_grad_observed"] = bool(flags.get("graph_grad_observed"))
        checks["graph_update_observed"] = bool(flags.get("graph_update_observed"))
        checks["first_graph_update"] = tr.get("first_graph_update") is not None
    return bool(all(checks.values())), checks


def exec_trainTask(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    freeze, prereg = verify_freeze(run_dir)
    tasks_info = s.load_task_manifest()
    task = s.get_task(tasks_info["tasks"], args.task_id)
    p = paths(run_dir, task.task_id)
    if p["dir"].exists():
        raise SystemExit(f"REFUSE overwrite existing task directory: {p['dir']}")
    p["dir"].mkdir(parents=True)
    started = now()
    t0 = time.perf_counter()
    stage = "init"
    model = None
    optimizer = None
    trainer = None
    try:
        torch.set_num_threads(int(CFG["recipe"]["torch_threads"]))
        expected, bound, raw = s.load_expected_bound_raw()
        data, man = s.load_task_data(task.fold)
        oof_ref = s.build_oof_reference(man, expected)
        stage = "task_bindings"
        batches = s.build_task_batches(task, data, man, raw, expected, bound, oof_ref)
        guard = s.TaskGuard(task, bound, batches.fit_bindings, batches.val_bindings)
        # Full task-specific checks BEFORE model construction/training; no forward.
        prepared_fit = guard.check_complete("fit", finite_check=True)
        prepared_val = guard.check_complete("val", finite_check=True)
        fit_info = guard.check_epoch_order("fit"); val_info = guard.check_epoch_order("val")
        if batches.key_info["fit_val_key_intersection"] != 0:
            raise RuntimeError(f"fit/val key intersection {batches.key_info['fit_val_key_intersection']}")
        if int(batches.view_info["fit"]["n_windows"]) + int(batches.view_info["val"]["n_windows"]) != 301:
            raise RuntimeError("task target window count != 301")

        # Formal task initialization: the ONLY RNG setup/reset; no probe forward.
        stage = "model_init"
        random.seed(task.seed); np.random.seed(task.seed)
        model = s130.build_sequence_model(task.model, task.seed)
        rng_after_build = s.rng_digest()
        init_state_sha = s.state_dict_sha256(model.state_dict())
        expected_rng = prereg["factory_validation"]["expected_rng_by_seed"][str(task.seed)]
        expected_init = prereg["factory_validation"]["expected_initial_state_sha256_by_seed_arm"][f"{task.seed}_{task.model}"]
        rng_ok = rng_after_build == expected_rng
        state_ok = init_state_sha == expected_init
        params = gs.parameter_counts(model)
        if not (rng_ok and state_ok and params["total"] == 91629):
            raise RuntimeError(f"initialization differs from frozen factory: rng_ok={rng_ok} state_ok={state_ok} params={params}")
        optimizer = s.CountingAdam(model.parameters(), lr=float(CFG["recipe"]["lr"]),
                                   weight_decay=float(CFG["recipe"]["weight_decay"]))
        trainer = s.Sequence131Trainer(task, guard, model, optimizer,
                                       torch_threads=int(CFG["recipe"]["torch_threads"]),
                                       best_weights_path=p["weights"])
        # No RNG reset after this point. Confirm optimizer/trainer construction did not consume it.
        rng_before_train = s.rng_digest()
        if rng_before_train != rng_after_build:
            raise RuntimeError("RNG changed between model initialization and training start")

        stage = "training"
        def progress(elog):
            print(f"[{task.task_id}] epoch={elog['epoch']} best={elog['best_so_far']:.6f} "
                  f"val_f1={elog['selector_value']:.6f} steps={elog['optimizer_steps']} "
                  f"bad={elog['bad_epochs']}", flush=True)
        fit = trainer.fit(
            max_epochs=int(CFG["recipe"]["max_epochs"]),
            patience=int(CFG["recipe"]["patience"]),
            improvement=float(CFG["recipe"]["improvement"]),
            epoch_log_path=p["epochs"], step_log_path=p["steps"], progress=progress,
        )
        graph_calls = trainer.graph_call_counts()
        stage = "final_predictions"
        pred_df, pred_checks = trainer.predict(man)
        pred_summary = validate_predictions(pred_df, man, task)
        pred_df.to_parquet(p["predictions"], index=False)
        pred_sha = sha(p["predictions"])
        weights_sha = sha(p["weights"]) if p["weights"].is_file() else None
        trainer.detach()
        if weights_sha is None:
            raise RuntimeError("best weights file missing")
        technical, tech_checks = _technical_flags_ok(task, {
            "training": fit, "graph_call_counts": graph_calls,
            "optimizer_step_calls": int(optimizer.step_calls),
            "initial": {"rng_ok": rng_ok, "state_ok": state_ok},
            "key_info": batches.key_info,
            "weights": {"sha256": weights_sha}, "predictions": {"sha256": pred_sha},
        })
        if not technical:
            raise RuntimeError(f"technical training checks failed: {tech_checks}")

        stage = "result"
        result = {
            "task": task.as_dict(), "task_id": task.task_id, "run_dir": str(run_dir),
            "freeze_sha256": sha(run_dir / "freeze.json"), "started_at": started,
            "finished_at": now(), "elapsed_s": round(time.perf_counter() - t0, 3),
            "recipe": CFG["recipe"],
            "architecture": {"yaml_sha256": sha(ROOT / "configs/p2/architecture.yaml"),
                             "model": task.model,
                             "note": "unchanged 129/130 sequence wrapper + frozen base"},
            "view_info": batches.view_info, "key_info": batches.key_info,
            "guard": {"fit_complete": len(prepared_fit), "val_complete": len(prepared_val),
                      "fit_order": fit_info, "val_order": val_info,
                      "fit_bindings": len(guard.bindings["fit"]), "val_bindings": len(guard.bindings["val"])},
            "initial": {"rng_sha256": rng_after_build, "expected_rng_sha256": expected_rng,
                        "rng_ok": bool(rng_ok), "state_sha256": init_state_sha,
                        "expected_state_sha256": expected_init, "state_ok": bool(state_ok),
                        "rng_before_train": rng_before_train,
                        "params": params, "initialization_mode": "historical factory + fork 200000+seed, restored once"},
            "optimizer": {"type": "Adam", "lr": float(CFG["recipe"]["lr"]),
                          "weight_decay": float(CFG["recipe"]["weight_decay"]),
                          "steps": int(optimizer.step_calls), "expected_steps_rule": "n_fit_windows * epochs_run"},
            "training": fit,
            "graph_call_counts": graph_calls,
            "model_forward_calls": int(trainer.forward_calls),
            "optimizer_step_calls": int(optimizer.step_calls),
            "weights": {"path": "weights.pt", "sha256": weights_sha},
            "predictions": {"path": "predictions.parquet", "sha256": pred_sha,
                            "checks": pred_checks, "summary": pred_summary},
            "logs": {"epochs": "epochs.jsonl", "steps": "steps.jsonl"},
            "formal_training_runs": 1, "training_runs": 1,
            "technical_checks": {"passed": bool(technical), "checks": tech_checks},
            "passed": bool(technical),
        }
        write_json(p["result"], result)
        print(f"TRAIN_OK {task.task_id} epochs={fit['epochs_run']} best_epoch={fit['best_epoch']} "
              f"optimizer_steps={optimizer.step_calls} pred_rows={len(pred_df)}", flush=True)
        return 0
    except Exception as exc:
        try:
            if trainer is not None:
                trainer.detach()
        except Exception:
            pass
        try:
            write_json(p["failure"], {
                "stage": stage, "task": task.as_dict(), "error_type": type(exc).__name__,
                "message": str(exc), "formal_training_runs": 0 if stage in ("init", "task_bindings", "model_init") else 1,
                "optimizer_step_calls": int(getattr(optimizer, "step_calls", 0)) if optimizer is not None else 0,
                "weights_present": p["weights"].is_file(), "predictions_present": p["predictions"].is_file(),
            })
        except Exception:
            pass
        raise


def exec_verifyTask(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    verify_freeze(run_dir)
    tasks_info = s.load_task_manifest()
    task = s.get_task(tasks_info["tasks"], args.task_id)
    p = paths(run_dir, task.task_id)
    if not p["result"].is_file() or not p["weights"].is_file() or not p["predictions"].is_file():
        raise RuntimeError(f"task outputs missing for {task.task_id}")
    if p["verification"].exists():
        raise SystemExit(f"REFUSE overwrite existing verification: {p['verification']}")
    result = read_json(p["result"])
    started = now()
    torch.set_num_threads(int(CFG["recipe"]["torch_threads"]))
    expected, bound, raw = s.load_expected_bound_raw()
    data, man = s.load_task_data(task.fold)
    oof_ref = s.build_oof_reference(man, expected)
    batches = s.build_task_batches(task, data, man, raw, expected, bound, oof_ref)
    guard = s.TaskGuard(task, bound, batches.fit_bindings, batches.val_bindings)
    guard.check_complete("fit", finite_check=True); guard.check_complete("val", finite_check=True)
    model = s130.build_sequence_model(task.model, task.seed)
    state = torch.load(p["weights"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    optimizer = s.CountingAdam(model.parameters(), lr=float(CFG["recipe"]["lr"]),
                               weight_decay=float(CFG["recipe"]["weight_decay"]))
    trainer = s.Sequence131Trainer(task, guard, model, optimizer,
                                   torch_threads=int(CFG["recipe"]["torch_threads"]))
    try:
        replay, replay_checks = trainer.predict(man)
        replay_summary = validate_predictions(replay, man, task)
        saved = pd.read_parquet(p["predictions"])
        saved_summary = validate_predictions(saved, man, task)
        if not saved["oof_order"].sort_values().reset_index(drop=True).equals(replay["oof_order"]):
            raise RuntimeError("saved/replay oof_order differs")
        saved = saved.sort_values("oof_order", kind="mergesort").reset_index(drop=True)
        replay = replay.sort_values("oof_order", kind="mergesort").reset_index(drop=True)
        # Exact row identity check (saved order must equal OOF order)
        for col in ("session", "record", "window_key", "target_order", "node_index", "oof_order", "y"):
            if not np.array_equal(saved[col].astype(str).to_numpy(), replay[col].astype(str).to_numpy()):
                raise RuntimeError(f"saved/replay key metadata differs in {col}")
        p_saved = saved[s.PROBS].to_numpy(dtype=np.float64)
        p_replay = replay[s.PROBS].to_numpy(dtype=np.float64)
        max_diff = float(np.abs(p_saved - p_replay).max())
        flips = int((saved["pred"].to_numpy(dtype=np.int64) != replay["pred"].to_numpy(dtype=np.int64)).sum())
        summary = {
            "replay_rows": int(len(replay)), "max_abs_probability_diff": max_diff,
            "class_flips": flips,
            "probability_finite": bool(np.isfinite(p_replay).all()),
            "probability_sum_error": float(np.abs(p_replay.sum(axis=1) - 1.0).max()),
            "argmax_correct": bool((replay["pred"].to_numpy() == p_replay.argmax(axis=1)).all()),
            "saved_probability_finite": bool(np.isfinite(p_saved).all()),
            "saved_probability_sum_error": float(np.abs(p_saved.sum(axis=1) - 1.0).max()),
            "saved_argmax_correct": bool((saved["pred"].to_numpy() == p_saved.argmax(axis=1)).all()),
            "max_abs_probability_diff_allowed": float(CFG["acceptance"]["replay_max_prob_diff"]),
        }
        passed = bool(
            max_diff <= float(CFG["acceptance"]["replay_max_prob_diff"])
            and flips == int(CFG["acceptance"]["replay_class_flips"])
            and summary["probability_finite"] and summary["argmax_correct"]
            and summary["probability_sum_error"] <= float(CFG["acceptance"]["probability_sum_error"])
            and summary["saved_probability_finite"] and summary["saved_argmax_correct"]
            and summary["saved_probability_sum_error"] <= float(CFG["acceptance"]["probability_sum_error"])
            and int(result.get("optimizer_step_calls", -1)) == int(result.get("optimizer", {}).get("steps", -2))
        )
        technical, tech_checks = _technical_flags_ok(task, result)
        verification = {
            "task": task.as_dict(), "task_id": task.task_id,
            "started_at": started, "finished_at": now(),
            "weights_sha256": sha(p["weights"]),
            "saved_predictions_sha256": sha(p["predictions"]),
            "replay": summary, "saved": saved_summary,
            "rows": int(len(replay)), "key_coverage": replay_summary,
            "train_val_key_intersection": int(batches.key_info["fit_val_key_intersection"]),
            "training_technical_checks": {"passed": bool(technical), "checks": tech_checks},
            "optimizer_step_calls_during_verification": int(optimizer.step_calls),
            "passed": bool(passed and technical),
        }
        write_json(p["verification"], verification)
        if not verification["passed"]:
            raise RuntimeError(f"replay verification failed: {summary}; technical={tech_checks}")
        write_checksums(p["dir"])
        print(f"VERIFY_OK {task.task_id} rows={len(replay)} max_prob_diff={max_diff} flips={flips}", flush=True)
        return 0
    finally:
        try:
            trainer.detach()
        except Exception:
            pass


def _batch_tasks(tasks: Sequence[s.TaskSpec], batch: str) -> List[s.TaskSpec]:
    if batch in ("seed42", "seed2027", "seed3407"):
        seed = int(batch.replace("seed", ""))
        return [t for t in tasks if t.seed == seed]
    if batch in ("final", "all"):
        return list(tasks)
    raise ValueError(batch)


def _combined_checks(run_dir: Path, tasks: Sequence[s.TaskSpec], man: pd.DataFrame) -> List[Dict[str, Any]]:
    combos = sorted({(t.model, t.seed) for t in tasks})
    rows = []
    for model, seed in combos:
        ts = [t for t in tasks if t.model == model and t.seed == seed]
        if {t.fold for t in ts} != {"fold_a", "fold_b"}:
            raise RuntimeError(f"incomplete folds for {model}/{seed}")
        frames = []
        for t in ts:
            df = pd.read_parquet(paths(run_dir, t.task_id)["predictions"])
            validate_predictions(df, man, t)
            frames.append(df)
        combined = pd.concat(frames, ignore_index=True).sort_values("oof_order", kind="mergesort").reset_index(drop=True)
        ref = man.sort_values("oof_order", kind="mergesort").reset_index(drop=True)
        if len(combined) != int(CFG["acceptance"]["per_model_seed_oof_rows"]) or combined.duplicated(["session", "record"]).any():
            raise RuntimeError(f"combined row/unique failure for {model}/{seed}")
        if {str(k): int(v) for k, v in combined.groupby("fold").size().items()} != CFG["acceptance"]["per_fold_rows"]:
            raise RuntimeError(f"combined fold counts failure for {model}/{seed}")
        for col in ("session", "record", "fold", "window_key", "avail_window", "target_order",
                    "node_index", "oof_order", "y", "activity", "capture_batch"):
            a = combined[col].astype(str).to_numpy() if col in ("session", "window_key", "avail_window", "activity", "capture_batch") else combined[col].to_numpy()
            b = ref[col].astype(str).to_numpy() if col in ("session", "window_key", "avail_window", "activity", "capture_batch") else ref[col].to_numpy()
            if not np.array_equal(a, b):
                raise RuntimeError(f"combined M3 alignment differs in {col} for {model}/{seed}")
        if not (combined["model"].astype(str).eq(model).all() and combined["seed"].astype(int).eq(seed).all()):
            raise RuntimeError(f"combined identity differs for {model}/{seed}")
        p = combined[s.PROBS].to_numpy(dtype=np.float64)
        sum_err = float(np.abs(p.sum(axis=1) - 1.0).max())
        rows.append({
            "model": model, "seed": int(seed), "rows": int(len(combined)),
            "unique_keys": int(len(combined)),
            "fold_counts": {str(k): int(v) for k, v in combined.groupby("fold").size().items()},
            "m3_alignment": True, "probability_finite": bool(np.isfinite(p).all()),
            "probability_sum_error": sum_err,
            "argmax_correct": bool((combined["pred"].to_numpy() == p.argmax(axis=1)).all()),
        })
        if not (rows[-1]["probability_finite"] and sum_err <= float(CFG["acceptance"]["probability_sum_error"])
                and rows[-1]["argmax_correct"]):
            raise RuntimeError(f"combined probability checks failed for {model}/{seed}")
    return rows


def exec_accept(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    verify_freeze(run_dir)
    tasks_info = s.load_task_manifest()
    tasks = tasks_info["tasks"]
    selected = _batch_tasks(tasks, args.batch)
    if not selected:
        raise RuntimeError(f"no tasks for batch {args.batch}")
    man = pd.read_csv(ROOT / CFG["oof_manifest"]).sort_values("oof_order").reset_index(drop=True)
    task_rows = []
    all_ok = True
    for t in selected:
        p = paths(run_dir, t.task_id)
        if not (p["result"].is_file() and p["verification"].is_file()):
            raise RuntimeError(f"task not trained/verified: {t.task_id}")
        result = read_json(p["result"]); verification = read_json(p["verification"])
        result_passed = bool(result.get("passed"))
        verify_passed = bool(verification.get("passed"))
        weights_ok = bool(result.get("weights", {}).get("sha256") == sha(p["weights"]))
        pred_ok = bool(result.get("predictions", {}).get("sha256") == sha(p["predictions"]))
        replay_ok = bool(verification.get("replay", {}).get("max_abs_probability_diff", 99) <= float(CFG["acceptance"]["replay_max_prob_diff"])
                         and verification.get("replay", {}).get("class_flips", 99) == int(CFG["acceptance"]["replay_class_flips"])
                         and verification.get("replay", {}).get("probability_finite")
                         and verification.get("replay", {}).get("argmax_correct")
                         and verification.get("replay", {}).get("probability_sum_error", 99) <= float(CFG["acceptance"]["probability_sum_error"]))
        tech_ok, tech_checks = _technical_flags_ok(t, result)
        task_passed = bool(result_passed and verify_passed and weights_ok and pred_ok and replay_ok and tech_ok)
        all_ok = all_ok and task_passed
        task_rows.append({"task_id": t.task_id, "model": t.model, "seed": t.seed, "fold": t.fold,
                          "result_passed": result_passed, "verification_passed": verify_passed,
                          "weights_sha_ok": bool(weights_ok), "predictions_sha_ok": bool(pred_ok),
                          "replay_ok": replay_ok, "technical_ok": bool(tech_ok),
                          "technical_checks": tech_checks, "passed": task_passed})
    try:
        combos = _combined_checks(run_dir, selected, man)
    except Exception as exc:
        combos = [{"error": str(exc)}]
        all_ok = False
    acceptance = {
        "batch": args.batch, "created": now(), "tasks": [t.task_id for t in selected],
        "n_tasks": len(selected), "task_results": task_rows,
        "combined_model_seed": combos, "passed": bool(all_ok),
        "technical_only": True,
        "note": "no performance criterion or seed/model selection; GPT computes metrics independently",
    }
    out_dir = run_dir / "acceptance"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.batch}.json"
    write_json(out_path, acceptance)
    print(f"ACCEPT_{'OK' if all_ok else 'FAIL'} batch={args.batch} tasks={len(selected)} path={out_path}", flush=True)
    return 0 if all_ok else 1


def _run_sub(cmd: List[str], pipeline_log: Path) -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with pipeline_log.open("a", encoding="utf-8") as lf:
        ff = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert ff.stdout is not None
        for line in ff.stdout:
            sys.stdout.write(line); sys.stdout.flush()
            lf.write(line); lf.flush()
        rc = ff.wait()
        lf.write(f"[driver] command rc={rc}: {' '.join(cmd)}\n"); lf.flush()
    return rc


def exec_runAll(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    freeze, prereg = verify_freeze(run_dir)
    if (run_dir / "failure.json").exists():
        raise SystemExit("previous root failure.json exists; inspect before resuming")
    tasks_info = s.load_task_manifest()
    tasks = tasks_info["tasks"]
    pipeline_log = run_dir / "pipeline.log"
    started = now()
    completed: List[str] = []

    def log(msg: str) -> None:
        line = f"[driver {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with pipeline_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"start run-all tasks={len(tasks)} pilot={sum(t.batch=='pilot' for t in tasks)}")
    try:
        batches = [("seed42", "pilot")] + [
            (f"seed{seed}", "rest") for seed in tasks_info["seeds"] if seed != 42
        ]
        for batch, phase in batches:
            bt = _batch_tasks(tasks, batch)
            log(f"PHASE {batch} ({phase}) tasks={[t.task_id for t in bt]}")
            for t in bt:
                p = paths(run_dir, t.task_id)
                if p["result"].is_file() and p["verification"].is_file():
                    r = read_json(p["result"]); v = read_json(p["verification"])
                    if r.get("passed") and v.get("passed"):
                        log(f"skip already verified {t.task_id}")
                        if t.task_id not in completed:
                            completed.append(t.task_id)
                        continue
                    raise RuntimeError(f"incomplete existing task outputs for {t.task_id}")
                if p["dir"].exists():
                    raise RuntimeError(f"incomplete task directory without verification: {p['dir']}")
                log(f"train {t.task_id}")
                rc = _run_sub([sys.executable, "-B", str(Path(__file__).resolve()),
                               "train-task", "--run-dir", str(run_dir), "--task-id", t.task_id],
                              pipeline_log)
                if rc != 0:
                    raise RuntimeError(f"train-task failed for {t.task_id} rc={rc}")
                log(f"verify {t.task_id}")
                rc = _run_sub([sys.executable, "-B", str(Path(__file__).resolve()),
                               "verify-task", "--run-dir", str(run_dir), "--task-id", t.task_id],
                              pipeline_log)
                if rc != 0:
                    raise RuntimeError(f"verify-task failed for {t.task_id} rc={rc}")
                completed.append(t.task_id)
            rc = _run_sub([sys.executable, "-B", str(Path(__file__).resolve()),
                           "accept", "--run-dir", str(run_dir), "--batch", batch], pipeline_log)
            if rc != 0:
                raise RuntimeError(f"acceptance failed for batch {batch} rc={rc}")
            acc = read_json(run_dir / "acceptance" / f"{batch}.json")
            gate = {"batch": batch, "phase": phase, "passed": bool(acc.get("passed")),
                    "acceptance_path": f"acceptance/{batch}.json",
                    "acceptance_sha256": sha(run_dir / "acceptance" / f"{batch}.json"),
                    "created": now(), "tasks": [t.task_id for t in bt]}
            write_json(run_dir / ("pilot_gate.json" if batch == "seed42" else f"gate_{batch}.json"), gate)
            if batch == "seed42":
                log("pilot technical acceptance passed; proceeding to 12 rest tasks")
            if not gate["passed"]:
                raise RuntimeError(f"batch gate not passed: {batch}")
        rc = _run_sub([sys.executable, "-B", str(Path(__file__).resolve()),
                       "accept", "--run-dir", str(run_dir), "--batch", "final"], pipeline_log)
        if rc != 0:
            raise RuntimeError(f"final acceptance failed rc={rc}")
        final = read_json(run_dir / "acceptance" / "final.json")
        if not final.get("passed"):
            raise RuntimeError("final acceptance not passed")
        log(f"FINAL_ACCEPTANCE passed tasks={len(completed)} rows_total={sum(c.get('rows',0) for c in final.get('combined_model_seed',[]))}")
        n = write_checksums(run_dir)
        log(f"checksums written: {n} files")
        print(f"RUN_ALL_OK {len(completed)} tasks", flush=True)
        return 0
    except Exception as exc:
        payload = {"stage": "run-all", "error_type": type(exc).__name__, "message": str(exc),
                   "started": started, "completed_tasks": completed,
                   "formal_training_runs": len(completed), "note": "technical failure: stopped immediately; no retry"}
        try:
            write_json(run_dir / "failure.json", payload)
        except Exception:
            pass
        try:
            n = write_checksums(run_dir)
            log(f"failure preserved; checksums written: {n} files")
        except Exception:
            pass
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train-task"); p.add_argument("--run-dir", required=True); p.add_argument("--task-id", required=True)
    p.set_defaults(func=exec_trainTask)
    p = sub.add_parser("verify-task"); p.add_argument("--run-dir", required=True); p.add_argument("--task-id", required=True)
    p.set_defaults(func=exec_verifyTask)
    p = sub.add_parser("accept"); p.add_argument("--run-dir", required=True); p.add_argument("--batch", required=True)
    p.set_defaults(func=exec_accept)
    p = sub.add_parser("run-all"); p.add_argument("--run-dir", required=True)
    p.set_defaults(func=exec_runAll)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
