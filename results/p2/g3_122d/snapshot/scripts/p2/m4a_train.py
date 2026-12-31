#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-A independent training entry (114C / docs/115 / 115A).

Only new candidate: M4A-zero-service-attrs-shuffle = C4 zero_attrs + C1 shuffle.
Reuses frozen M3 prepared cache, feature views, model, optimizer, early stopping
and shuffle formula through read-only imports. Writes only a NEW run directory;
never edits M3 scripts/config/prepared/run directory/old results.

Records, for every completed task:
  * actual input fingerprints for every fit/val target window and M4A vs C4 equality
  * per-epoch actual training order (captured from model.training forwards) vs the
    M3 shuffle/fixed formula plan, with complete-permutation/set checks and digests
  * M3-compatible checkpoints/logs/per-run predictions/results plus hashes
  * resume support: an already complete task is skipped only after artifact hashes
    and order trace are verified.

Run from project root:
  .venv/bin/python -B scripts/p2/m4a_train.py --config configs/p2/m4a_protocol.yaml --seeds 42
  .venv/bin/python -B scripts/p2/m4a_train.py --config configs/p2/m4a_protocol.yaml --resume --seeds 2027 3407
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/m4a_protocol.yaml"
REUSE_BASELINE_ID = "C4-zero-service-attrs"
_ORDER_RECORDS: List[Dict[str, Any]] = []
_ORIG_FORWARD = None


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _h_array(h, a) -> None:
    a = np.ascontiguousarray(np.asarray(a))
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())


def _np(x):
    try:
        return x.detach().cpu().numpy()
    except AttributeError:
        return np.asarray(x)


def digest_view(v: Mapping[str, Any]) -> str:
    """Stable digest of the actual model input view arrays/keys used for training."""
    h = hashlib.sha256()
    for key in ("flow_x", "y", "supervised", "activity", "batch"):
        _h_array(h, _np(v[key]))
    h.update(str(v.get("window_key")).encode())
    h.update(str(int(v.get("target_order", 0))).encode())
    h.update(json.dumps([list(map(str, k)) if isinstance(k, (tuple, list)) else str(k)
                         for k in v.get("flow_keys", [])], ensure_ascii=False).encode())
    if "x_dict" in v:
        for k in sorted(v["x_dict"]):
            _h_array(h, _np(v["x_dict"][k]))
    if "edge_index_dict" in v:
        for k in sorted(v["edge_index_dict"]):
            h.update(str(k).encode())
            _h_array(h, _np(v["edge_index_dict"][k]))
    return h.hexdigest()


def install_order_hook() -> None:
    """Read-only runtime hook: record every training forward's graph identity."""
    global _ORIG_FORWARD
    if _ORIG_FORWARD is not None:
        return
    _ORIG_FORWARD = mmodel._forward_item

    def hooked(model, item, model_type):
        if bool(getattr(model, "training", False)):
            _ORDER_RECORDS.append({"window_key": item.get("window_key"),
                                   "target_order": int(item.get("target_order", -1))})
        return _ORIG_FORWARD(model, item, model_type)

    mmodel._forward_item = hooked


def load_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def verify_config_refs(cfg: Mapping[str, Any], cfg_path: Path) -> Dict[str, Any]:
    fm = cfg["frozen_m3"]
    checks = []
    def chk(name, expected, actual):
        checks.append({"check": name, "expected": expected, "actual": actual,
                       "passed": bool(expected == actual)})
        if expected != actual:
            raise RuntimeError(f"frozen reference mismatch: {name}: expected {expected}, actual {actual}")
    chk("protocol_sha256", fm["protocol_sha256"], sha_file(ROOT / fm["protocol"]))
    chk("folds_sha256", fm["folds_sha256"], sha_file(ROOT / fm["folds"]))
    chk("prepared_manifest_sha256", fm["prepared_manifest_sha256"],
        sha_file(ROOT / fm["prepared_dir"] / "prepared_manifest.json"))
    chk("prepared_checksums_sha256", fm["prepared_checksums_sha256"],
        sha_file(ROOT / fm["prepared_dir"] / "prepared_checksums.txt"))
    chk("m3_manifest_sha256", fm["manifest_sha256"], sha_file(ROOT / fm["run_dir"] / "manifest.json"))
    chk("m3_run_checksums_sha256", fm["run_checksums_sha256"], sha_file(ROOT / fm["run_dir"] / "checksums.txt"))
    for name, h in fm["m3_code_sha256"].items():
        chk(f"m3_code_{name}", h, sha_file(ROOT / "scripts/p2" / name))
    chk("preflight_config_sha256", fm["preflight_config_sha256"], sha_file(ROOT / fm["preflight_config"]))
    # new candidate must not be registered in frozen M3 registry
    if cfg["candidate"]["id"] in mc.CANDIDATE_BY_ID:
        raise RuntimeError("M4-A candidate id must not exist in frozen M3 registry")
    return {"checks": checks, "n_checks": len(checks), "all_passed": all(c["passed"] for c in checks),
            "config_path": str(cfg_path), "config_sha256": sha_file(cfg_path)}


def run_frozen_baseline(out_path: Path) -> Dict[str, Any]:
    cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m4_preflight/frozen_baseline.py"), "--out", str(out_path)]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"frozen_baseline failed rc={r.returncode}: {r.stdout[-1000:]} {r.stderr[-1000:]}")
    return {"command": cmd, "returncode": r.returncode, "stdout_tail": r.stdout.strip().splitlines()[-5:],
            "out": str(out_path), "sha256": sha_file(out_path)}


def build_input_audit(data: Mapping[str, Any], cfg: Mapping[str, Any], run_dir: Path) -> Dict[str, Any]:
    cand = dict(cfg["candidate"])
    c4 = dict(mc.CANDIDATE_BY_ID[REUSE_BASELINE_ID])
    out: Dict[str, Any] = {"candidate": cand["id"], "reference": REUSE_BASELINE_ID,
                           "folds": {}, "methods": "build_view_pair read-only; digest_view over flow_x/y/supervised/activity/batch/flow_keys/x_dict/edge_index_dict"}
    for fold in cfg["folds"]:
        gf = data["folds"][fold]["graphs_fit"]
        gv = data["folds"][fold]["graphs_val"]
        vm_fit, vm_val, _ = m3t.build_view_pair(gf, gv, cand)
        vc_fit, vc_val, _ = m3t.build_view_pair(gf, gv, c4)
        fd: Dict[str, Any] = {"n_fit": len(vm_fit), "n_val": len(vm_val), "checks": {}}
        all_ok = True
        for tag, a_list, b_list in (("fit", vm_fit, vc_fit), ("val", vm_val, vc_val)):
            ok = len(a_list) == len(b_list)
            dims = [int(v["flow_x"].shape[1]) for v in a_list]
            sx_zero = all(bool(np.all(_np(v["x_dict"]["service"]) == 0.0)) for v in a_list if "x_dict" in v)
            dig_a = [digest_view(v) for v in a_list]
            dig_b = [digest_view(v) for v in b_list]
            # C4 and M4A differ only in training_order, not in any view tensor
            same = ok and dig_a == dig_b and sx_zero and all(d == 99 for d in dims)
            fd["checks"][tag] = {"n": len(a_list), "flow_dims": sorted(set(dims)), "service_x_all_zero": sx_zero,
                                 "digest_matches_c4": dig_a == dig_b, "all_ok": bool(same)}
            fd[f"{tag}_window_digests"] = [{"window_key": v.get("window_key"),
                                            "target_order": int(v.get("target_order", 0)),
                                            "digest": d} for v, d in zip(a_list, dig_a)]
            all_ok = all_ok and same
        fd["all_ok"] = bool(all_ok)
        out["folds"][fold] = fd
        if not all_ok:
            raise RuntimeError(f"input audit failed for {fold}")
    out["all_ok"] = all(v["all_ok"] for v in out["folds"].values())
    (run_dir / "input_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # compact digest-per-fold summary for the run manifest
    out["fold_digests"] = {f: {"fit": hashlib.sha256(json.dumps([x["digest"] for x in v["fit_window_digests"]]).encode()).hexdigest(),
                               "val": hashlib.sha256(json.dumps([x["digest"] for x in v["val_window_digests"]]).encode()).hexdigest()}
                           for f, v in out["folds"].items()}
    return out


def build_order_trace(data: Mapping[str, Any], cfg: Mapping[str, Any], fold: str, seed: int,
                      epochs_run: int, actual_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    gf = data["folds"][fold]["graphs_fit"]
    windows = [str(g.get("window_key")) for g in sorted(list(gf), key=lambda g: int(g.get("target_order", 0)))]
    n = len(windows)
    if len(actual_records) != int(epochs_run) * n:
        raise RuntimeError(f"actual forward count {len(actual_records)} != epochs_run*n_train {int(epochs_run)}*{n}")
    training_order = cfg["candidate"]["training_order"]
    epochs = []
    all_match = True
    for e in range(1, int(epochs_run) + 1):
        if training_order == "fixed":
            plan = np.arange(n, dtype=np.int64)
        elif training_order == "shuffle":
            plan = np.random.RandomState(int(seed) * 100000 + int(e)).permutation(n)
        else:
            raise ValueError(training_order)
        plan_keys = [windows[int(i)] for i in plan]
        chunk = actual_records[(e - 1) * n:e * n]
        actual_keys = [str(r["window_key"]) for r in chunk]
        actual_orders = [int(r["target_order"]) for r in chunk]
        plan_orders = [int(sorted(list(gf), key=lambda g: int(g.get("target_order", 0)))[int(i)].get("target_order", 0)) for i in plan]
        complete = (len(set(int(x) for x in plan)) == n and set(int(x) for x in plan) == set(range(n)))
        set_equal = (len(set(actual_keys)) == n and set(actual_keys) == set(windows))
        match = actual_keys == plan_keys and actual_orders == plan_orders
        all_match = all_match and match and complete and set_equal
        epochs.append({
            "epoch": e, "n_train": n, "complete_permutation_plan": bool(complete),
            "actual_unique_keys": len(set(actual_keys)), "actual_set_equals_canonical": bool(set_equal),
            "order_matches_plan": bool(match),
            "plan_digest": hashlib.sha256("\n".join(plan_keys).encode()).hexdigest(),
            "actual_digest": hashlib.sha256("\n".join(actual_keys).encode()).hexdigest(),
            "plan_first5": plan_keys[:5], "plan_last5": plan_keys[-5:],
            "actual_first5": actual_keys[:5], "actual_last5": actual_keys[-5:],
            "plan_target_order": plan_orders, "actual_target_order": actual_orders,
        })
    return {"candidate": cfg["candidate"]["id"], "fold": fold, "seed": int(seed),
            "training_order": training_order, "epochs_run": int(epochs_run), "n_train": n,
            "formula": cfg["training_order"]["formula"], "all_epochs_match": bool(all_match),
            "epochs": epochs}


def task_paths(out_dir: Path, cid: str, fold: str, seed: int) -> Dict[str, Path]:
    return {
        "result": out_dir / "results" / cid / f"{fold}_seed_{seed}.json",
        "log": out_dir / "logs" / cid / f"{fold}_seed_{seed}.jsonl",
        "pred": out_dir / "predictions" / "per_run" / cid / f"{fold}_seed_{seed}.parquet",
        "checkpoint": out_dir / "checkpoints" / cid / f"{fold}_seed_{seed}.pt",
        "order_trace": out_dir / "order_traces" / cid / f"{fold}_seed_{seed}.json",
    }


def existing_task_status(out_dir: Path, cid: str, fold: str, seed: int) -> Dict[str, Any]:
    p = task_paths(out_dir, cid, fold, seed)
    existing = [k for k, v in p.items() if v.exists()]
    if not existing:
        return {"state": "absent"}
    if len(existing) != len(p):
        return {"state": "partial", "existing": existing}
    try:
        r = json.loads(p["result"].read_text(encoding="utf-8"))
        ok = (r.get("status", "ok") == "ok"
              and r.get("candidate") == cid and int(r.get("seed", -1)) == int(seed) and r.get("fold") == fold
              and r.get("predictions_sha256") == sha_file(p["pred"])
              and r.get("log_sha256") == sha_file(p["log"])
              and r.get("checkpoint", {}).get("sha256") == sha_file(p["checkpoint"]))
        tr = json.loads(p["order_trace"].read_text(encoding="utf-8"))
        ok = ok and bool(tr.get("all_epochs_match")) and int(tr.get("epochs_run", -1)) == int(r.get("epochs_run", -2))
        return {"state": "complete" if ok else "invalid", "result": str(p["result"]),
                "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run")}
    except Exception as exc:
        return {"state": "invalid", "error": f"{type(exc).__name__}: {exc}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run-id", default=None, help="override output run id; default from config")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--resume", action="store_true", help="skip only fully verified completed tasks; refuse partial/corrupt")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    cid = cfg["candidate"]["id"]
    run_id = args.run_id or str(cfg["output"]["run_id"])
    out_dir = ROOT / "results/p2" / f"m4a_{run_id}"
    seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
    folds = args.folds if args.folds is not None else list(cfg["folds"])
    for s in seeds:
        if int(s) not in [int(x) for x in cfg["seeds"]]:
            raise SystemExit(f"seed {s} not allowed by frozen M4-A config")
    for f in folds:
        if f not in cfg["folds"]:
            raise SystemExit(f"fold {f} not allowed by frozen M4-A config")
    if out_dir.exists() and not args.resume:
        # allow a fresh run dir created only to tee the console log; refuse real artifacts
        existing_names = {p.name for p in out_dir.iterdir()}
        if existing_names - {"train_console.log"}:
            raise SystemExit(f"REFUSE: run dir exists: {out_dir}; use --resume for completed-task recovery")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[m4a] run_id={run_id} candidate={cid} seeds={seeds} folds={folds} resume={args.resume}", flush=True)
    refs = verify_config_refs(cfg, cfg_path)
    (out_dir / "frozen_ref_checks.json").write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    snap = out_dir / "config_snapshot.yaml"
    if snap.exists():
        if sha_file(snap) != refs["config_sha256"]:
            raise SystemExit("REFUSE: config snapshot hash mismatch on resume")
    else:
        snap.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[m4a] frozen refs passed ({refs['n_checks']}/{refs['n_checks']}); config sha {refs['config_sha256'][:12]}", flush=True)

    fb_before = run_frozen_baseline(out_dir / "frozen_baseline_before.json")
    print(f"[m4a] frozen_baseline before passed: {fb_before['stdout_tail']}", flush=True)

    data = m3t.load_prepared_data(ROOT / cfg["frozen_m3"]["run_dir"])
    proto = mc.load_protocol(ROOT / cfg["frozen_m3"]["protocol"])
    prepared_checks = m3t.validate_prepared_for_formal(data, proto, ROOT / cfg["frozen_m3"]["run_dir"])
    (out_dir / "prepared_checks.json").write_text(json.dumps(prepared_checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[m4a] prepared checks passed ({len(prepared_checks['checks'])} checks)", flush=True)

    cand = dict(cfg["candidate"])
    data["candidates"] = {cid: cand}
    train_cfg = dict(cfg["budget"])
    train_cfg.update({"max_rounds": 500, "early_stopping_rounds": 20, "nthread": 8})

    input_audit_path = out_dir / "input_audit.json"
    if input_audit_path.exists():
        input_audit = json.loads(input_audit_path.read_text(encoding="utf-8"))
        if not input_audit.get("all_ok"):
            raise SystemExit("REFUSE: existing input_audit not passed")
    else:
        input_audit = build_input_audit(data, cfg, out_dir)
    print(f"[m4a] input audit passed: {input_audit['all_ok']} (all target windows digest-match C4 semantics; 99-dim; service_x zero)", flush=True)

    install_order_hook()
    manifest_path = out_dir / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"run_id": run_id, "candidate": cid, "created_at": now_iso(), "config_sha256": refs["config_sha256"],
                    "frozen_ref_checks": refs["n_checks"], "input_audit_file": "input_audit.json",
                    "input_audit_sha256": sha_file(input_audit_path), "tasks": [], "failures": []}
    manifest["last_invocation"] = {"started_at": now_iso(), "seeds_requested": seeds, "folds_requested": folds,
                                   "resume": bool(args.resume)}
    manifest["status"] = "running"

    tasks = [{"candidate": cid, "fold": f, "seed": int(s)} for s in seeds for f in folds]
    failures = list(manifest.get("failures", []))
    completed = {(t["candidate"], t["fold"], int(t["seed"])) for t in manifest.get("tasks", []) if t.get("status") == "ok"}
    for i, task in enumerate(tasks, 1):
        st = existing_task_status(out_dir, cid, task["fold"], task["seed"])
        if st["state"] == "complete":
            if not args.resume:
                raise SystemExit(f"REFUSE: task artifacts exist without --resume: {task}")
            print(f"[m4a {i}/{len(tasks)}] SKIP verified complete {cid} {task['fold']} seed={task['seed']} best_epoch={st.get('best_epoch')}", flush=True)
            key = (task["candidate"], task["fold"], int(task["seed"]))
            if key not in completed:
                completed.add(key)
            continue
        if st["state"] in ("partial", "invalid"):
            msg = f"refuse partial/invalid task artifacts; inspect {out_dir}: {st}"
            failures.append({**task, "error": msg})
            manifest["failures"] = failures
            manifest["status"] = "failed"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise SystemExit(f"FAILED: {msg}")
        _ORDER_RECORDS.clear()
        t_task = time.perf_counter()
        try:
            res = m3t.run_one_task(task, data, train_cfg, out_dir, write_artifacts=True)
        except Exception as exc:
            failures.append({**task, "error": f"{type(exc).__name__}: {exc}"})
            manifest["failures"] = failures
            manifest["status"] = "failed"
            manifest["last_invocation"]["last_error"] = failures[-1]
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[m4a] FAILED {task}: {type(exc).__name__}: {exc}", flush=True)
            return 1
        actual = list(_ORDER_RECORDS)
        rj = json.loads((out_dir / "results" / cid / f"{task['fold']}_seed_{task['seed']}.json").read_text(encoding="utf-8"))
        trace = build_order_trace(data, cfg, task["fold"], int(task["seed"]), int(rj["epochs_run"]), actual)
        trace_path = task_paths(out_dir, cid, task["fold"], int(task["seed"]))["order_trace"]
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if not trace["all_epochs_match"]:
            failures.append({**task, "error": "actual training order does not match M3 shuffle/fixed plan"})
            manifest["failures"] = failures
            manifest["status"] = "failed"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[m4a] FAILED order trace {task}", flush=True)
            return 1
        rec = {"candidate": cid, "fold": task["fold"], "seed": int(task["seed"]), "status": "ok",
               "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
               "selector": rj.get("selector"), "loss": rj.get("loss"), "training_order": rj.get("training_order"),
               "flow_dim": rj.get("flow_dim"), "n_params": rj.get("n_params"),
               "elapsed_wall_s": round(time.perf_counter() - t_task, 3),
               "order_trace": str(trace_path.relative_to(out_dir)), "order_trace_sha256": sha_file(trace_path),
               "order_all_epochs_match": trace["all_epochs_match"],
               "result": str((out_dir / "results" / cid / f"{task['fold']}_seed_{task['seed']}.json").relative_to(out_dir)),
               "result_sha256": sha_file(out_dir / "results" / cid / f"{task['fold']}_seed_{task['seed']}.json"),
               "predictions_sha256": rj.get("predictions_sha256"), "log_sha256": rj.get("log_sha256"),
               "checkpoint_sha256": rj.get("checkpoint", {}).get("sha256")}
        # replace existing record if any
        manifest["tasks"] = [x for x in manifest.get("tasks", []) if (x["candidate"], x["fold"], int(x["seed"])) != (cid, task["fold"], int(task["seed"]))]
        manifest["tasks"].append(rec)
        manifest["tasks"].sort(key=lambda x: (int(x["seed"]), x["fold"]))
        manifest["failures"] = failures
        manifest["status"] = "running"
        manifest["last_invocation"]["last_completed"] = rec
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[m4a {i}/{len(tasks)}] {cid} {task['fold']} seed={task['seed']} best_epoch={rj.get('best_epoch')} sel={rj.get('best_selector_value')} "
              f"epochs={rj.get('epochs_run')} order_ok={trace['all_epochs_match']} elapsed={rec['elapsed_wall_s']}s", flush=True)

    fb_after = run_frozen_baseline(out_dir / "frozen_baseline_after.json")
    manifest["frozen_baseline_before"] = {k: fb_before[k] for k in ("returncode", "sha256", "out")}
    manifest["frozen_baseline_after"] = {k: fb_after[k] for k in ("returncode", "sha256", "out")}
    fb_b = json.loads((out_dir / "frozen_baseline_before.json").read_text(encoding="utf-8"))
    fb_a = json.loads((out_dir / "frozen_baseline_after.json").read_text(encoding="utf-8"))
    manifest["frozen_unchanged_after_training"] = bool(
        fb_b.get("passed") and fb_a.get("passed")
        and fb_b.get("frozen_paths_and_hashes") == fb_a.get("frozen_paths_and_hashes")
        and fb_b.get("oof_predictions_45") == fb_a.get("oof_predictions_45")
        and fb_b.get("frozen_weights_18") == fb_a.get("frozen_weights_18"))
    manifest["frozen_baseline_before_sha256"] = fb_before["sha256"]
    manifest["frozen_baseline_after_sha256"] = fb_after["sha256"]
    if not manifest["frozen_unchanged_after_training"]:
        manifest["status"] = "failed_frozen_changed"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise SystemExit("FAILED: frozen M3 hashes changed during M4-A run")
    manifest["last_invocation"]["finished_at"] = now_iso()
    manifest["last_invocation"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
    done = {(x["candidate"], x["fold"], int(x["seed"])) for x in manifest.get("tasks", []) if x.get("status") == "ok"}
    expected = {(cid, f, int(s)) for s in cfg["seeds"] for f in cfg["folds"]}
    manifest["completed_tasks"] = len(done)
    manifest["all_six_complete"] = expected.issubset(done)
    manifest["status"] = "complete" if expected.issubset(done) else "pilot_or_partial"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[m4a] done requested={len(tasks)} completed_total={len(done)} all_six={manifest['all_six_complete']} elapsed={round(time.perf_counter()-t0,2)}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
