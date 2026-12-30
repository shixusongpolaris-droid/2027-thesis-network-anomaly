#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-B first-batch training entry (docs/117 §2/§4): G1a and G1 only.

12 new runs = 2 architectures x 2 folds x 3 seeds (42, 2027, 3407), fixed order.
Pilot = G1a/G1 x seed42 x fold_a/fold_b (4 runs); after pilot technical checks
pass (m4b_verify --mode pilot), the remaining 8 runs start automatically.
G0/C4 is replay-only (6 frozen checkpoints, handled by m4b_verify --mode g0).

The new entry patches the read-only M3 training loop's model factory with
m4b_arch.make_model_for_candidate, which explicitly passes the architecture to
scripts/p2/models.py build_model and verifies class/state keys/param count.

Task-level recovery only: an already-complete task is skipped only after
weight/log/prediction/result hashes, architecture contract, input digest, order
trace and task key re-verify (including a checkpoint reload replay). Partial or
invalid artifacts are archived under arch/failures/ (logs kept) and the task is
restarted from the same seed. There is no round-level resume.

Run from project root:
  .venv/bin/python -B scripts/p2/m4b_train.py --config configs/p2/m4b_protocol.yaml
  .venv/bin/python -B scripts/p2/m4b_train.py --config configs/p2/m4b_protocol.yaml --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_verify as mv  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/m4b_protocol.yaml"
NEW_ARCHS = ["G1a", "G1"]
FOLDS = ["fold_a", "fold_b"]
PILOT_SEED = 42
_ORDER_RECORDS: List[Dict[str, Any]] = []
_ORIG_FORWARD = None
_ORIG_MAKE = None


def sha(path: Path) -> str:
    return ma.sha256_file(path)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def env_snapshot() -> Dict[str, Any]:
    info = {
        "generated_at": now_iso(), "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_model": None, "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0], "python_executable": sys.executable,
        "torch_version": torch.__version__, "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "device": "cpu", "dtype": "float32",
    }
    try:
        import numpy, pandas, pyarrow
        info.update({"numpy_version": numpy.__version__, "pandas_version": pandas.__version__,
                     "pyarrow_version": pyarrow.__version__})
    except Exception as exc:  # pragma: no cover
        info["version_error"] = str(exc)
    try:
        import subprocess as sp
        info["cpu_model"] = sp.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or None
    except Exception:
        pass
    try:
        import yaml as _y
        info["pyyaml_version"] = _y.__version__
    except Exception:
        pass
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True)
        info["git_head"] = r.stdout.strip() if r.returncode == 0 else None
        r2 = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True)
        info["git_status_short"] = r2.stdout.strip().splitlines()[:50] if r2.returncode == 0 else None
    except Exception:
        pass
    info["env"] = {k: v for k, v in os.environ.items() if k in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED", "TZ", "LANG", "LC_ALL")}
    info["threads_note"] = "m3_models.train_torch_candidate calls torch.set_num_threads(4) from frozen budget"
    return info


def code_fingerprints() -> Dict[str, Any]:
    files = {
        "configs/p2/m4b_protocol.yaml": None,
        "configs/p2/architecture.yaml": None,
        "scripts/p2/models.py": None,
        "scripts/p2/m3_train.py": None,
        "scripts/p2/m3_models.py": None,
        "scripts/p2/m3_common.py": None,
        "scripts/p2/m3_features.py": None,
        "scripts/p2/m3_metrics.py": None,
        "scripts/p2/m4b_arch.py": None,
        "scripts/p2/m4b_train.py": None,
        "scripts/p2/m4b_verify.py": None,
        "scripts/p2/m4b_preflight.py": None,
        "scripts/p2/m4b_report.py": None,
        "tests/p2/test_m4b_arch.py": None,
    }
    out = {}
    for f in files:
        p = ROOT / f
        if p.exists():
            out[f] = {"sha256": sha(p), "bytes": p.stat().st_size, "mtime": datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")}
        else:
            out[f] = {"missing": True}
    return out


def install_runtime_patches() -> None:
    """Patch model factory (explicit architecture) and order hook (read-only wrappers)."""
    global _ORIG_FORWARD, _ORIG_MAKE
    if _ORIG_MAKE is None:
        _ORIG_MAKE = mmodel.make_model
        mmodel.make_model = ma.make_model_for_candidate
    if _ORIG_FORWARD is None:
        _ORIG_FORWARD = mmodel._forward_item

        def hooked(model, item, model_type):
            if bool(getattr(model, "training", False)):
                _ORDER_RECORDS.append({"window_key": item.get("window_key"),
                                       "target_order": int(item.get("target_order", -1))})
            return _ORIG_FORWARD(model, item, model_type)

        mmodel._forward_item = hooked


def task_paths(arch_dir: Path, arch: str, fold: str, seed: int) -> Dict[str, Path]:
    return {
        "result": arch_dir / "results" / arch / f"{fold}_seed_{seed}.json",
        "log": arch_dir / "logs" / arch / f"{fold}_seed_{seed}.jsonl",
        "pred": arch_dir / "predictions" / "per_run" / arch / f"{fold}_seed_{seed}.parquet",
        "checkpoint": arch_dir / "checkpoints" / arch / f"{fold}_seed_{seed}.pt",
        "order_trace": arch_dir / "order_traces" / arch / f"{fold}_seed_{seed}.json",
    }


def build_order_trace(views_fit, arch: str, fold: str, seed: int, epochs_run: int,
                      actual_records: Sequence[Mapping[str, Any]], input_digest: str,
                      task_key: str) -> Dict[str, Any]:
    windows = [str(v.get("window_key")) for v in sorted(list(views_fit), key=lambda g: int(g.get("target_order", 0)))]
    orders = [int(v.get("target_order", 0)) for v in sorted(list(views_fit), key=lambda g: int(g.get("target_order", 0)))]
    n = len(windows)
    if len(actual_records) != int(epochs_run) * n:
        raise RuntimeError(f"actual forward count {len(actual_records)} != epochs_run*n_train {int(epochs_run)}*{n}")
    epochs = []
    all_match = True
    for e in range(1, int(epochs_run) + 1):
        plan = np.arange(n, dtype=np.int64)  # fixed order (docs/117 §2.2)
        plan_keys = [windows[int(i)] for i in plan]
        plan_orders = [orders[int(i)] for i in plan]
        chunk = actual_records[(e - 1) * n:e * n]
        actual_keys = [str(r["window_key"]) for r in chunk]
        actual_orders = [int(r["target_order"]) for r in chunk]
        complete = len(set(int(x) for x in plan)) == n and set(int(x) for x in plan) == set(range(n))
        set_equal = len(set(actual_keys)) == n and set(actual_keys) == set(windows)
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
    return {"architecture": arch, "fold": fold, "seed": int(seed), "training_order": "fixed",
            "epochs_run": int(epochs_run), "n_train": n, "task_key": task_key,
            "input_digest": input_digest,
            "formula": "fixed: np.arange(n_train, dtype=int64) over target_order-sorted views",
            "all_epochs_match": bool(all_match), "epochs": epochs}


def archive_failure(arch_dir: Path, arch: str, fold: str, seed: int, reason: str) -> Optional[str]:
    paths = task_paths(arch_dir, arch, fold, seed)
    existing = {k: p for k, p in paths.items() if p.exists()}
    if not existing:
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = arch_dir / "failures" / f"{arch}_{fold}_seed_{seed}_{stamp}"
    dst.mkdir(parents=True, exist_ok=True)
    for k, p in existing.items():
        rel = p.relative_to(arch_dir)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(target))
    write_json(dst / "failure_reason.json", {"architecture": arch, "fold": fold, "seed": int(seed),
                                             "reason": reason, "archived_at": now_iso(),
                                             "files": sorted(str(p) for p in existing.values())})
    return str(dst.relative_to(arch_dir))


def completed_task_status(arch_dir: Path, arch: str, fold: str, seed: int, cfg: Mapping[str, Any],
                          views, protocol_sha: str) -> Dict[str, Any]:
    """Completed skip requires full re-verification incl. checkpoint reload replay."""
    paths = task_paths(arch_dir, arch, fold, seed)
    existing = [k for k, v in paths.items() if v.exists()]
    if not existing:
        return {"state": "absent"}
    if len(existing) != len(paths):
        return {"state": "partial", "existing": existing}
    try:
        cfg2 = dict(cfg)
        cfg2["_protocol_sha256"] = protocol_sha
        proto = mc.load_protocol(ROOT / cfg["frozen_inputs"]["m3"]["protocol"])
        cfg2["_expected_support"] = {f: proto["runtime_expectations"][f"{f}_val_supports"] for f in FOLDS}
        man = None
        data = {"oof_manifest": None}
        # verify_task only needs the manifest for val key checks: load from prepared
        import pandas as pd
        man = pd.read_csv(ROOT / cfg["frozen_inputs"]["m3"]["run_dir"] / "prepared/oof_manifest.csv.gz")
        man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
        res = mv.verify_task(arch, fold, int(seed), arch_dir.parent, {"oof_manifest": man}, views, cfg2, man, None)
        if not res.get("passed"):
            return {"state": "invalid", "failed": res.get("failed"), "summary": res.get("summary")}
        r = json.loads(paths["result"].read_text(encoding="utf-8"))
        return {"state": "complete", "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                "max_abs_prob_diff": res["summary"]["max_abs_prob_diff"],
                "class_flips": res["summary"]["class_flips"]}
    except Exception as exc:
        return {"state": "invalid", "error": f"{type(exc).__name__}: {exc}"}


def run_post_steps(run_dir: Path, config_path: Path, log_path: Path) -> List[Dict[str, Any]]:
    steps = []
    cmds = [
        ("g0_replay", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_verify.py"), "--mode", "g0", "--run-dir", str(run_dir)]),
        ("report", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_report.py"), "--run-dir", str(run_dir)]),
        ("independent_review", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_verify.py"), "--mode", "review", "--run-dir", str(run_dir)]),
    ]
    with open(log_path, "a", encoding="utf-8") as lf:
        for name, cmd in cmds:
            lf.write(f"\n=== post step {name}: {' '.join(cmd)}\n"); lf.flush()
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            lf.write(r.stdout + ("\nSTDERR:\n" + r.stderr if r.stderr else "") + f"\n[rc={r.returncode}]\n"); lf.flush()
            steps.append({"name": name, "command": cmd, "returncode": r.returncode,
                          "stdout_tail": r.stdout.strip().splitlines()[-12:]})
            if r.returncode != 0:
                break
    return steps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--run-dir", default=None, help="override run directory (only for preflight recovery tests)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--architectures", nargs="+", default=None, help="test-only subset; official runs use G1a and G1")
    ap.add_argument("--resume", action="store_true", help="skip only fully re-verified completed tasks; archive/restart invalid ones")
    ap.add_argument("--phase", choices=["all", "pilot", "rest"], default="all")
    ap.add_argument("--test-budget", type=int, default=None, help="TEST ONLY: override max_epochs/patience (1); never allowed for official run dir")
    ap.add_argument("--skip-preflight-check", action="store_true", help="TEST ONLY")
    ap.add_argument("--skip-post", action="store_true", help="TEST ONLY: skip g0/report/review post steps")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_id = args.run_id or str(cfg["output"]["run_id"])
    official_dir = ROOT / "results/p2" / f"m4b_{run_id}"
    run_dir = Path(args.run_dir).resolve() if args.run_dir else official_dir
    arch_dir = run_dir / "arch"
    if args.test_budget is not None and run_dir == official_dir:
        raise SystemExit("REFUSE: --test-budget is not allowed on the official M4-B run directory")
    seeds = args.seeds if args.seeds is not None else list(cfg["recipe"]["seeds"])
    folds = args.folds if args.folds is not None else list(cfg["recipe"]["folds"])
    archs = args.architectures if args.architectures is not None else list(NEW_ARCHS)
    for a in archs:
        if a not in NEW_ARCHS:
            raise SystemExit(f"REFUSE: architecture {a} not allowed by frozen M4-B first batch")
    allowed_seeds = [int(x) for x in cfg["recipe"]["seeds"]]
    for s in seeds:
        if int(s) not in allowed_seeds:
            raise SystemExit(f"REFUSE: seed {s} not allowed by frozen M4-B protocol")
    for f in folds:
        if f not in cfg["recipe"]["folds"]:
            raise SystemExit(f"REFUSE: fold {f} not allowed by frozen M4-B protocol")
    if args.phase == "pilot" and (set(int(s) for s in seeds) != {PILOT_SEED} or set(folds) != set(FOLDS)):
        raise SystemExit("REFUSE: pilot phase must be exactly seed 42 both folds")
    if args.phase == "rest" and 42 in [int(s) for s in seeds]:
        raise SystemExit("REFUSE: rest phase must not include seed 42")
    protocol_sha = sha(cfg_path)
    # Existing run dir safety: allow snapshot/preflight files, refuse real artifacts without --resume
    if run_dir.exists() and not args.resume and args.test_budget is None:
        real = [p for p in run_dir.rglob("*") if p.is_file() and (
            p.relative_to(run_dir).parts[0] == "arch"
            and len(p.relative_to(run_dir).parts) > 1
            and p.relative_to(run_dir).parts[1] in ("checkpoints", "logs", "predictions", "results", "order_traces"))]
        if real:
            raise SystemExit(f"REFUSE: training artifacts already exist under {run_dir}; use --resume or a fresh run dir")
    run_dir.mkdir(parents=True, exist_ok=True)
    arch_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # protocol snapshot (frozen before training); refuse mismatch with existing snapshot
    snap = run_dir / "config_snapshot.yaml"
    if snap.exists():
        if sha(snap) != protocol_sha:
            raise SystemExit(f"REFUSE: existing config snapshot hash {sha(snap)} != protocol {protocol_sha}")
    else:
        snap.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    # preflight gate (official run)
    pre_path = run_dir / "preflight.json"
    if args.test_budget is None and not args.skip_preflight_check:
        if not pre_path.exists():
            raise SystemExit(f"REFUSE: missing preflight.json under {run_dir}; run m4b_preflight.py first")
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        if not pre.get("all_passed"):
            raise SystemExit("REFUSE: preflight did not pass; not starting M4-B training")
        if pre.get("protocol_sha256") != protocol_sha:
            raise SystemExit("REFUSE: preflight protocol hash does not match current protocol")
        if pre.get("run_id") != run_id:
            raise SystemExit("REFUSE: preflight run_id does not match")
    (run_dir / "env.json").write_text(json.dumps(env_snapshot(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    task_matrix = {
        "run_id": run_id, "protocol_sha256": protocol_sha, "created_at": now_iso(),
        "new_runs_total": 12, "pilot_runs": 4, "remaining_runs": 8,
        "tasks": [{"architecture": a, "fold": f, "seed": int(s), "pilot": int(s) == PILOT_SEED,
                   "task_key": ma.task_key(a, f, int(s), protocol_sha, run_id),
                   "expected_params": ma.ARCH_SPECS[a]["params"]}
                  for a in archs for s in seeds for f in folds],
        "replay_only": [{"architecture": "G0", "reference": "C4-zero-service-attrs", "fold": f, "seed": int(s),
                         "source_checkpoint": f"results/p2/m3_20261230_1400/checkpoints/C4-zero-service-attrs/{f}_seed_{s}.pt"}
                        for s in [42, 2027, 3407] for f in FOLDS],
        "excluded": ["G2", "homograph", "G1_no_graph", "no-service", "VM", "online", "long", "full retrain", "M5"],
    }
    (run_dir / "task_matrix.json").write_text(json.dumps(task_matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    install_runtime_patches()
    data = m3t.load_prepared_data(ROOT / cfg["frozen_inputs"]["m3"]["run_dir"])
    proto = mc.load_protocol(ROOT / cfg["frozen_inputs"]["m3"]["protocol"])
    prepare_checks = m3t.validate_prepared_for_formal(data, proto, ROOT / cfg["frozen_inputs"]["m3"]["run_dir"])
    (arch_dir / "prepared_checks.json").write_text(json.dumps(prepare_checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # build views once (read-only; each candidate gets an independent view)
    views: Dict[str, Dict[str, Any]] = {}
    input_digests: Dict[str, str] = {}
    for arch in NEW_ARCHS:
        cand = dict(cfg["candidates"][arch])
        views[arch] = {}
        for fold in FOLDS:
            gf = data["folds"][fold]["graphs_fit"]; gv = data["folds"][fold]["graphs_val"]
            vf, vv, _ = m3t.build_view_pair(gf, gv, cand)
            views[arch][fold] = (vf, vv)
            input_digests[f"{arch}|{fold}"] = hashlib.sha256((ma.views_digest(vf) + "|" + ma.views_digest(vv)).encode()).hexdigest()
    data["candidates"] = {a: dict(cfg["candidates"][a]) for a in NEW_ARCHS}
    train_cfg = {"max_epochs": int(cfg["recipe"]["early_stopping"]["max_epochs"]),
                 "patience": int(cfg["recipe"]["early_stopping"]["patience"]),
                 "torch_threads": int(cfg["recipe"]["torch_threads"]),
                 "max_rounds": 500, "early_stopping_rounds": 20, "nthread": 8}
    test_mode = args.test_budget is not None
    if test_mode:
        train_cfg["max_epochs"] = int(args.test_budget)
        train_cfg["patience"] = min(int(args.test_budget), 1) if args.test_budget <= 2 else 6
    print(f"[m4b] run_dir={run_dir} protocol={protocol_sha[:12]} seeds={seeds} folds={folds} phase={args.phase} resume={args.resume} max_epochs={train_cfg['max_epochs']}", flush=True)

    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists() and args.resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_sha256") != protocol_sha:
            raise SystemExit("REFUSE: run manifest protocol hash mismatch on resume")
    else:
        manifest = {"run_id": run_id, "protocol": str(cfg_path.relative_to(ROOT)), "protocol_sha256": protocol_sha,
                    "created_at": now_iso(), "test_mode": bool(test_mode),
                    "test_budget": train_cfg["max_epochs"] if test_mode else None,
                    "preflight_sha256": sha(pre_path) if pre_path.exists() else None,
                    "config_snapshot_sha256": protocol_sha, "tasks": [], "failures": [], "replays": []}
    manifest["code_fingerprints"] = code_fingerprints()
    manifest["task_matrix_sha256"] = sha(run_dir / "task_matrix.json")
    manifest["input_digests"] = input_digests
    manifest["budget"] = dict(train_cfg)
    manifest["status"] = "running"
    manifest["last_invocation"] = {"started_at": now_iso(), "seeds_requested": [int(s) for s in seeds],
                                   "folds_requested": folds, "phase": args.phase, "resume": bool(args.resume),
                                   "test_mode": bool(test_mode), "command": [sys.executable] + sys.argv}
    write_json(manifest_path, manifest)

    # task order: pilot seed first then remaining seeds; arch G1a then G1; fold_a then fold_b
    order_seeds = sorted([int(s) for s in seeds], key=lambda s: (s != PILOT_SEED, s))
    if args.phase == "pilot":
        order_seeds = [PILOT_SEED]
    if args.phase == "rest":
        order_seeds = [s for s in order_seeds if s != PILOT_SEED]
    tasks = [{"architecture": a, "fold": f, "seed": int(s), "pilot": int(s) == PILOT_SEED}
             for s in order_seeds for a in archs for f in folds]
    failures = list(manifest.get("failures", []))
    completed = {(t.get("architecture"), t.get("fold"), int(t.get("seed", -1))) for t in manifest.get("tasks", []) if t.get("status") == "ok"}
    expected_pilot = {(a, f, PILOT_SEED) for a in NEW_ARCHS for f in FOLDS}
    expected_all = {(a, f, int(s)) for a in archs for f in FOLDS for s in cfg["recipe"]["seeds"]}
    host_seed_42_verified = False

    for i, task in enumerate(tasks, 1):
        arch, fold, seed = task["architecture"], task["fold"], task["seed"]
        tkey = ma.task_key(arch, fold, seed, protocol_sha, run_id)
        views_task = views[arch][fold]
        # completed / invalid check (full re-verification incl. replay)
        st = completed_task_status(arch_dir, arch, fold, seed, cfg, views_task, protocol_sha)
        if st["state"] == "complete":
            if not args.resume and args.test_budget is None:
                raise SystemExit(f"REFUSE: task artifacts exist without --resume: {arch} {fold} seed={seed}")
            print(f"[m4b {i}/{len(tasks)}] SKIP verified complete {arch} {fold} seed={seed} best_epoch={st.get('best_epoch')} replays_diff={st.get('max_abs_prob_diff')} flips={st.get('class_flips')}", flush=True)
            key = (arch, fold, seed)
            if key not in completed:
                completed.add(key)
            if key in expected_pilot:
                host_seed_42_verified = host_seed_42_verified or True
            continue
        if st["state"] in ("partial", "invalid"):
            if not args.resume:
                msg = f"refuse partial/invalid artifacts without --resume: {arch} {fold} seed={seed}: {st}"
                failures.append({"architecture": arch, "fold": fold, "seed": seed, "task_key": tkey, "error": msg})
                manifest["failures"] = failures; manifest["status"] = "failed"; write_json(manifest_path, manifest)
                print(f"[m4b] FAILED: {msg}", flush=True)
                return 1
            archived = archive_failure(arch_dir, arch, fold, seed, f"interrupted/invalid before resume: {st}")
            failures.append({"architecture": arch, "fold": fold, "seed": seed, "task_key": tkey,
                             "error": f"interrupted/invalid task archived and restarted from same seed: {st}",
                             "archived_to": archived, "kept_failure_logs": True})
            manifest["failures"] = failures
            print(f"[m4b] archived invalid/partial {arch} {fold} seed={seed} -> {archived}; restarting from same seed", flush=True)
            write_json(manifest_path, manifest)
        _ORDER_RECORDS.clear()
        t_task = time.perf_counter()
        try:
            m3t.run_one_task({"candidate": arch, "fold": fold, "seed": int(seed)}, data, train_cfg, arch_dir, write_artifacts=True)
        except Exception as exc:
            import traceback
            failures.append({"architecture": arch, "fold": fold, "seed": seed, "task_key": tkey,
                             "error": f"{type(exc).__name__}: {exc}", "traceback_tail": traceback.format_exc().splitlines()[-8:]})
            manifest["failures"] = failures; manifest["status"] = "failed"; manifest["last_invocation"]["last_error"] = failures[-1]
            write_json(manifest_path, manifest)
            print(f"[m4b] FAILED {arch} {fold} seed={seed}: {type(exc).__name__}: {exc}", flush=True)
            return 1
        actual = list(_ORDER_RECORDS)
        paths = task_paths(arch_dir, arch, fold, seed)
        rj = json.loads(paths["result"].read_text(encoding="utf-8"))
        # augment result with task identity/fingerprints before hashing
        rj["task_key"] = tkey
        rj["protocol_sha256"] = protocol_sha
        rj["run_id"] = run_id
        rj["architecture"] = arch
        rj["input_digest"] = input_digests[f"{arch}|{fold}"]
        write_json(paths["result"], rj)
        # order trace built from actual training forwards
        trace = build_order_trace(views_task[0], arch, fold, int(seed), int(rj["epochs_run"]), actual,
                                  input_digests[f"{arch}|{fold}"], tkey)
        paths["order_trace"].parent.mkdir(parents=True, exist_ok=True)
        write_json(paths["order_trace"], trace)
        if not trace["all_epochs_match"]:
            failures.append({"architecture": arch, "fold": fold, "seed": seed, "task_key": tkey,
                             "error": "actual fixed training order does not match target_order-sorted plan"})
            manifest["failures"] = failures; manifest["status"] = "failed"; write_json(manifest_path, manifest)
            print(f"[m4b] FAILED order trace {arch} {fold} seed={seed}", flush=True)
            return 1
        # immediate full verification (architecture reload, replay, keys, order, best epoch) on this task
        arch_dir_parent = arch_dir.parent
        st2 = completed_task_status(arch_dir, arch, fold, seed, cfg, views_task, protocol_sha)
        if st2["state"] != "complete":
            failures.append({"architecture": arch, "fold": fold, "seed": seed, "task_key": tkey,
                             "error": f"post-task verification failed: {st2}", "first_diff": st2.get("failed") or st2.get("error")})
            manifest["failures"] = failures; manifest["status"] = "failed"; write_json(manifest_path, manifest)
            print(f"[m4b] FAILED post-task verification {arch} {fold} seed={seed}: {st2}", flush=True)
            return 1
        rec = {"architecture": arch, "fold": fold, "seed": int(seed), "status": "ok", "task_key": tkey,
               "pilot": int(seed) == PILOT_SEED, "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
               "selector": rj.get("selector"), "loss": rj.get("loss"), "training_order": rj.get("training_order"),
               "flow_dim": rj.get("flow_dim"), "n_params": rj.get("n_params"),
               "elapsed_wall_s": round(time.perf_counter() - t_task, 3),
               "train_seconds": rj.get("train_seconds"), "peak_rss_mb": rj.get("peak_rss_mb"),
               "inference_seconds_per_1000_flows": rj.get("inference_seconds_per_1000_flows"),
               "input_digest": input_digests[f"{arch}|{fold}"],
               "result": str(paths["result"].relative_to(run_dir)), "result_sha256": sha(paths["result"]),
               "log_sha256": sha(paths["log"]), "predictions_sha256": sha(paths["pred"]),
               "checkpoint_sha256": sha(paths["checkpoint"]),
               "order_trace": str(paths["order_trace"].relative_to(run_dir)), "order_trace_sha256": sha(paths["order_trace"]),
               "order_all_epochs_match": trace["all_epochs_match"],
               "replay_max_abs_prob_diff": st2.get("max_abs_prob_diff"), "replay_class_flips": st2.get("class_flips")}
        manifest["tasks"] = [x for x in manifest.get("tasks", [])
                             if (x.get("architecture"), x.get("fold"), int(x.get("seed", -1))) != (arch, fold, int(seed))]
        manifest["tasks"].append(rec)
        manifest["tasks"].sort(key=lambda x: (int(x["seed"]), x["architecture"], x["fold"]))
        manifest["failures"] = failures
        manifest["status"] = "running"
        manifest["last_invocation"]["last_completed"] = rec
        write_json(manifest_path, manifest)
        print(f"[m4b {i}/{len(tasks)}] {arch} {fold} seed={seed} best_epoch={rj.get('best_epoch')} sel={rj.get('best_selector_value')} "
              f"epochs={rj.get('epochs_run')} params={rj.get('n_params')} order_ok={trace['all_epochs_match']} "
              f"replay_diff={st2.get('max_abs_prob_diff')} flips={st2.get('class_flips')} elapsed={rec['elapsed_wall_s']}s", flush=True)

        # pilot technical gate: after the 4 pilot tasks, before any remaining seed
        done = {(x["architecture"], x["fold"], int(x["seed"])) for x in manifest["tasks"] if x.get("status") == "ok"}
        if not test_mode and int(seed) == PILOT_SEED and expected_pilot.issubset(done) and not manifest.get("pilot_gate"):
            cmd = [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_verify.py"), "--mode", "pilot", "--run-dir", str(run_dir)]
            print(f"[m4b] pilot gate: {' '.join(cmd)}", flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            gate = {"command": cmd, "returncode": r.returncode, "stdout_tail": r.stdout.strip().splitlines()[-20:],
                    "stderr_tail": r.stderr.strip().splitlines()[-10:], "finished_at": now_iso()}
            manifest["pilot_gate"] = gate
            manifest["pilot_gate_sha256"] = sha(run_dir / "pilot_verification.json") if (run_dir / "pilot_verification.json").exists() else None
            write_json(manifest_path, manifest)
            print(f"[m4b] pilot gate rc={r.returncode}: {gate['stdout_tail'][-3:]}", flush=True)
            if r.returncode != 0:
                failures.append({"scope": "pilot_gate", "error": "pilot technical verification failed; remaining 8 NOT started",
                                 "stdout_tail": gate["stdout_tail"], "stderr_tail": gate["stderr_tail"]})
                manifest["failures"] = failures; manifest["status"] = "failed_pilot_gate"; write_json(manifest_path, manifest)
                return 1

    # after-training frozen recheck: original checksum manifests + frozen baseline
    frozen_recheck = {}
    for name, cdir, cfile in [
        ("m3_run", ROOT / "results/p2/m3_20261230_1400", "checksums.txt"),
        ("m3_prepared", ROOT / "results/p2/m3_20261230_1400/prepared", "prepared_checksums.txt"),
        ("m4a_run", ROOT / "results/p2/m4a_20261230_1640", "checksums.txt"),
    ]:
        r = subprocess.run(["shasum", "-a", "256", "-c", cfile], cwd=str(cdir), capture_output=True, text=True)
        frozen_recheck[name] = {"returncode": r.returncode, "ok_lines": sum(1 for l in r.stdout.splitlines() if l.endswith(": OK")),
                                "fail_lines": sum(1 for l in r.stdout.splitlines() if not l.endswith(": OK")),
                                "checksums_file_sha256": sha(cdir / cfile)}
    fb = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/p2/m4_preflight/frozen_baseline.py"),
                         "--out", str(arch_dir / "frozen_baseline_after.json")], cwd=str(ROOT), capture_output=True, text=True)
    frozen_recheck["frozen_baseline_after"] = {"returncode": fb.returncode,
                                               "stdout_tail": fb.stdout.strip().splitlines()[-5:]}
    manifest["frozen_recheck_after"] = frozen_recheck
    fb_ok = bool(frozen_recheck["frozen_baseline_after"]["returncode"] == 0)
    for k in ("m3_run", "m3_prepared", "m4a_run"):
        fb_ok = fb_ok and frozen_recheck[k]["returncode"] == 0
    manifest["frozen_unchanged_after_training"] = bool(fb_ok)

    # post steps: G0 replay, report tables, independent review
    post_steps = []
    if not test_mode and not args.skip_post:
        post_steps = run_post_steps(run_dir, cfg_path, run_dir / "post_steps.log")
        manifest["post_steps"] = post_steps
        manifest["post_steps_all_passed"] = bool(all(s["returncode"] == 0 for s in post_steps) and len(post_steps) == 3)
    else:
        manifest["post_steps"] = []
        manifest["post_steps_all_passed"] = None
    done = {(x["architecture"], x["fold"], int(x["seed"])) for x in manifest["tasks"] if x.get("status") == "ok"}
    manifest["completed_tasks"] = len(done)
    manifest["all_twelve_complete"] = bool(expected_all.issubset(done))
    manifest["last_invocation"]["finished_at"] = now_iso()
    manifest["last_invocation"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
    if not manifest["frozen_unchanged_after_training"]:
        manifest["status"] = "failed_frozen_changed"
    elif test_mode:
        manifest["status"] = "complete" if expected_all.issubset(done) else "test_complete"
    elif not manifest["all_twelve_complete"]:
        manifest["status"] = "pilot_or_partial"
    elif not manifest["post_steps_all_passed"]:
        manifest["status"] = "failed_post_steps"
    else:
        manifest["status"] = "complete"
    write_json(manifest_path, manifest)
    print(f"[m4b] done requested={len(tasks)} completed_total={len(done)} all_twelve={manifest['all_twelve_complete']} "
          f"status={manifest['status']} elapsed={round(time.perf_counter()-t0,2)}s", flush=True)
    return 0 if manifest["status"] in ("complete", "test_complete", "pilot_or_partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
