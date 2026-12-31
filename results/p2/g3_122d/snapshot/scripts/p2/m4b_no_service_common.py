#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for the 121 G1_no_service run: hashing, snapshots, frozen
input checks, alignment and baseline/G1_no_graph reuse (read-only upstream)."""
from __future__ import annotations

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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402
from scripts.p2 import m4b_no_service_arch as ns  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/m4b_no_service_protocol.yaml"
RUN_ID = "20261231_1250"
RUN_DIR = ROOT / "results/p2/m4b_no_service_20261231_1250"
FOLDS = ["fold_a", "fold_b"]
SEEDS = [42, 2027, 3407]
ARCH = ns.ARCH
PROB_COLS = ns.PROB_COLS
CLASSES = ns.CLASSES
PROB_TOL = 1e-5
G1_NOGRAPH_120B = ROOT / "results/p2/m4b_nograph_120b_20261231_1045"
M4B_RUN = ROOT / "results/p2/m4b_20261230_1930"

TRAIN_SNAPSHOT_FILES = [
    "configs/p2/m4b_no_service_protocol.yaml",
    "configs/p2/m4b_protocol.yaml",
    "configs/p2/m4b_nograph_protocol.yaml",
    "configs/p2/architecture.yaml",
    "scripts/p2/m4b_no_service_arch.py",
    "scripts/p2/m4b_no_service_common.py",
    "scripts/p2/m4b_no_service_preflight.py",
    "scripts/p2/m4b_no_service_train.py",
    "scripts/p2/m4b_no_service_verify.py",
    "scripts/p2/m4b_no_service_report.py",
    "scripts/p2/m4b_train_adapter.py",
    "scripts/p2/models.py",
    "scripts/p2/m3_train.py",
    "scripts/p2/m3_models.py",
    "scripts/p2/m3_common.py",
    "scripts/p2/m3_features.py",
    "scripts/p2/m3_metrics.py",
    "scripts/p2/m4b_arch.py",
    "scripts/p2/m4b_nograph_train.py",
    "scripts/p2/m4b_nograph_arch.py",
    "scripts/p2/m4b_nograph_common.py",
]
REPORT_SNAPSHOT_FILES = [
    "configs/p2/m4b_no_service_protocol.yaml",
    "configs/p2/architecture.yaml",
    "scripts/p2/m4b_no_service_arch.py",
    "scripts/p2/m4b_no_service_common.py",
    "scripts/p2/m4b_no_service_report.py",
    "scripts/p2/m4b_no_service_verify.py",
    "scripts/p2/m4b_train_adapter.py",
    "scripts/p2/models.py",
    "scripts/p2/m3_common.py",
    "scripts/p2/m3_metrics.py",
    "scripts/p2/m4b_arch.py",
    "scripts/p2/m4b_nograph_common.py",
    "scripts/p2/m4b_nograph_arch.py",
]


class SnapshotMismatch(RuntimeError):
    pass


def sha(p: Path) -> str:
    return ns.sha256_file(p)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def rel_to_root(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")
    tmp.replace(path)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def run_cmd(cmd: Sequence[str], cwd: Path, log_path: Optional[Path] = None,
            timeout: int = 3600) -> Dict[str, Any]:
    t0 = time.perf_counter()
    r = subprocess.run(list(cmd), cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    out = r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr else "")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("$ " + " ".join(cmd) + "\n" + out + f"\n[rc={r.returncode}]\n", encoding="utf-8")
    return {"command": [str(c) for c in cmd], "returncode": r.returncode,
            "elapsed_s": round(time.perf_counter() - t0, 2), "stdout": r.stdout, "stderr": r.stderr,
            "log": str(log_path) if log_path is not None else None}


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
        info["cpu_model"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           capture_output=True, text=True).stdout.strip() or None
    except Exception:
        pass
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True)
        info["git_head"] = r.stdout.strip() if r.returncode == 0 else None
        r2 = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True)
        info["git_status_short"] = r2.stdout.strip().splitlines()[:80] if r2.returncode == 0 else None
    except Exception:
        pass
    info["env"] = {k: v for k, v in os.environ.items() if k in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED", "TZ", "LANG", "LC_ALL")}
    info["threads_note"] = "m3_models.train_torch_candidate calls torch.set_num_threads(4) from frozen recipe"
    return info


def load_run_config(run_dir: Path) -> Tuple[Dict[str, Any], str]:
    snap = run_dir / "config_snapshot.yaml"
    if not snap.exists():
        raise SnapshotMismatch(f"missing config snapshot: {snap}")
    return yaml.safe_load(snap.read_text(encoding="utf-8")), sha(snap)


def ensure_config_snapshot(run_dir: Path, cfg_path: Path, protocol_sha: str) -> Dict[str, Any]:
    snap = run_dir / "config_snapshot.yaml"
    if snap.exists():
        existing = sha(snap)
        if existing != protocol_sha:
            raise SnapshotMismatch(f"existing config snapshot {existing} != current protocol {protocol_sha}")
        return {"created": False, "path": rel_to_root(snap), "sha256": existing}
    run_dir.mkdir(parents=True, exist_ok=True)
    snap.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {"created": True, "path": rel_to_root(snap), "sha256": sha(snap)}


def ensure_snapshots(run_dir: Path, kind: str, files: Sequence[str], protocol_sha: str,
                     run_id: str, *, create: bool = True) -> Dict[str, Any]:
    if kind not in ("train", "report"):
        raise ValueError(kind)
    snap_dir = run_dir / "snapshots" / kind
    manifest_path = run_dir / f"snapshot_manifest_{kind}.json"
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        changed = []
        for rel, rec in man.get("files", {}).items():
            cur = ROOT / rel
            cur_sha = sha(cur) if cur.exists() else None
            if cur_sha != rec.get("sha256"):
                changed.append({"source": rel, "saved_sha256": rec.get("sha256"), "current_sha256": cur_sha})
        extra = [f for f in files if f not in man.get("files", {})]
        if man.get("protocol_sha256") != protocol_sha:
            changed.append({"source": "configs/p2/m4b_no_service_protocol.yaml", "saved_sha256": man.get("protocol_sha256"),
                            "current_sha256": protocol_sha})
        if extra:
            changed.append({"source": "file_list", "saved_sha256": sorted(man.get("files", {})), "current_sha256": list(files)})
        if changed:
            raise SnapshotMismatch(
                f"{kind} snapshot fingerprint mismatch on resume: {json.dumps(changed, ensure_ascii=False)[:600]}; "
                "refusing to continue and NOT overwriting saved fingerprint values")
        return {"created": False, "unchanged": True, "manifest": rel_to_root(manifest_path),
                "manifest_sha256": sha(manifest_path), "files": len(man.get("files", {})),
                "snapshots": {k: v.get("snapshot") for k, v in man.get("files", {}).items()}}
    if not create:
        raise SnapshotMismatch(f"{kind} snapshot manifest missing: {manifest_path}")
    if snap_dir.exists() and any(snap_dir.rglob("*")):
        raise SnapshotMismatch(f"{kind} snapshot directory exists without manifest; refusing to overwrite")
    entries = {}
    for rel in files:
        src = ROOT / rel
        if not src.exists():
            raise SnapshotMismatch(f"missing source for {kind} snapshot: {rel}")
        dst = snap_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        entries[rel] = {"source": rel, "snapshot": str(dst.relative_to(run_dir)),
                        "sha256": sha(src), "snapshot_sha256": sha(dst), "bytes": src.stat().st_size,
                        "mtime": datetime.fromtimestamp(src.stat().st_mtime).astimezone().isoformat(timespec="seconds")}
        if entries[rel]["sha256"] != entries[rel]["snapshot_sha256"]:
            raise SnapshotMismatch(f"snapshot copy differs for {rel}")
    man = {"kind": kind, "run_id": run_id, "created_at": now_iso(), "protocol_sha256": protocol_sha,
           "rule": "saved before training/report; compare current source hashes with saved values and refuse if changed; never overwrite old values before comparing",
           "files": entries}
    write_json(manifest_path, man)
    return {"created": True, "unchanged": True, "manifest": rel_to_root(manifest_path),
            "manifest_sha256": sha(manifest_path), "files": len(entries),
            "snapshots": {k: v["snapshot"] for k, v in entries.items()}}


def dependency_hashes(cfg: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    paths = set([
        "configs/p2/m4b_no_service_protocol.yaml", "configs/p2/m4b_protocol.yaml",
        "configs/p2/m4b_nograph_protocol.yaml", "configs/p2/architecture.yaml",
        "configs/p2/m3_protocol.yaml", "configs/p2/m3_folds.csv",
        "scripts/p2/models.py", "scripts/p2/m3_train.py", "scripts/p2/m3_models.py",
        "scripts/p2/m3_common.py", "scripts/p2/m3_features.py", "scripts/p2/m3_metrics.py",
        "scripts/p2/m4b_arch.py", "scripts/p2/m4b_nograph_arch.py", "scripts/p2/m4b_nograph_common.py",
        "scripts/p2/m4b_nograph_train.py", "scripts/p2/m4b_no_service_arch.py",
        "scripts/p2/m4b_no_service_common.py", "scripts/p2/m4b_no_service_preflight.py",
        "scripts/p2/m4b_no_service_train.py", "scripts/p2/m4b_no_service_verify.py",
        "scripts/p2/m4b_no_service_report.py", "scripts/p2/m4b_train_adapter.py",
        "tests/p2/test_m4b_no_service.py", "tests/p2/test_m4b_nograph_120b.py",
        "results/p2/m4b_nograph_120b_20261231_1045/arch/predictions/G1_no_graph_seed_42_oof.parquet",
        "results/p2/m4b_nograph_120b_20261231_1045/arch/predictions/G1_no_graph_seed_2027_oof.parquet",
        "results/p2/m4b_nograph_120b_20261231_1045/arch/predictions/G1_no_graph_seed_3407_oof.parquet",
    ])
    f = cfg.get("frozen_inputs", {})
    for sec, keys in (("m3", ["run_checksums", "protocol", "folds", "prepared_manifest_sha256", "prepared_checksums"]),
                      ("m4a", ["run_checksums"]), ("m4b", ["run_checksums", "run_manifest", "protocol"]),
                      ("m4b_nograph_120b", ["run_checksums", "run_manifest"]),
                      ("audit_118", ["rebuild_txt", "checksums", "inference_only_csv"]),
                      ("scoring", ["group_assign"])):
        for k in keys:
            v = f.get(sec, {}).get(k)
            if v and not k.endswith("sha256"):
                paths.add(str(v))
    paths.add("results/p2/m3_20261230_1400/prepared/prepared_manifest.json")
    paths.add("results/p2/m3_20261230_1400/prepared/prepared_checksums.txt")
    out: Dict[str, Optional[str]] = {}
    for rel in sorted(paths):
        p = ROOT / rel
        out[rel] = sha(p) if p.exists() else None
    return out


def load_manifest_and_data(cfg: Mapping[str, Any]) -> Tuple[Dict[str, Any], pd.DataFrame]:
    data = m3t.load_prepared_data(ROOT / cfg["frozen_inputs"]["m3"]["run_dir"])
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str)
    man["record"] = man.record.astype(int)
    man["fold"] = man.fold.astype(str)
    man = man.sort_values("oof_order").reset_index(drop=True)
    return data, man


def g1_views_for_folds(data: Mapping[str, Any]) -> Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    return {fold: ns.g1_full_views(data, fold) for fold in FOLDS}


def no_service_views_for_folds(data: Mapping[str, Any]) -> Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    return {fold: ns.make_views(data, fold) for fold in FOLDS}


verify_manifest_checksums = nc.verify_manifest_checksums


def stats(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    return nc.stats(y, p)


def anomaly_stats(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    return nc.anomaly_stats(y, p)


# ---------------------------------------------------------------------------
# G1 baseline replay (full G1 view, 6 frozen M4-B checkpoints)
# ---------------------------------------------------------------------------
def replay_g1_baseline(data: Mapping[str, Any], cfg: Mapping[str, Any],
                       g1_views: Mapping[str, Tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]],
                       run_dir: Path) -> Dict[str, Any]:
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    g1_cand = {"id": "G1", "architecture": "G1", "model": "gat"}
    m4b = ROOT / cfg["frozen_inputs"]["m4b"]["run_dir"]
    out: Dict[str, Any] = {"generated_at": now_iso(),
                           "role": "baseline replay G1 (primary comparison arm); frozen M4-B checkpoints; no retraining",
                           "architecture": "G1", "n_checkpoints": 0, "total_rows": 0, "total_flips": 0,
                           "max_abs_prob_diff": 0.0, "tolerance": PROB_TOL, "tasks": [], "oof": [],
                           "all_passed": True,
                           "expected_f1_per_seed": {str(k): v for k, v in cfg["expected"]["baseline_g1_f1_per_seed"].items()},
                           "f1_abs_tolerance": float(cfg["expected"]["baseline_f1_abs_tolerance"])}
    outdir = run_dir / "arch/replay/g1_predictions"
    outdir.mkdir(parents=True, exist_ok=True)
    per_seed_rows = {}
    for seed in SEEDS:
        parts = []
        for fold in FOLDS:
            ckpt = m4b / "arch/checkpoints/G1" / f"{fold}_seed_{seed}.pt"
            rep, info = ma.load_and_replay(ckpt, g1_cand, g1_views[fold][1], seed, expected_architecture_name="G1")
            saved = pd.read_parquet(m4b / "arch/predictions/per_run/G1" / f"{fold}_seed_{seed}.parquet")
            saved["session"] = saved.session.astype(str); saved["record"] = saved.record.astype(int)
            keys = [tuple(k) for k in rep["keys"]]
            rp = pd.DataFrame({"session": [str(k[0]) for k in keys], "record": [int(k[1]) for k in keys]})
            rp_cols = [c + "_r" for c in PROB_COLS]
            for i, c in enumerate(PROB_COLS):
                rp[c + "_r"] = rep["probs"][:, i].astype(np.float32)
            rp["y_r"] = rep["y"].astype(np.int64)
            rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
            sk = set(zip(saved["session"], saved["record"])); rk = set(zip(rp["session"], rp["record"]))
            j = saved.merge(rp, on=["session", "record"], how="inner", validate="one_to_one")
            max_diff = float(np.max(np.abs(j[PROB_COLS].to_numpy(dtype=np.float64)
                                          - j[rp_cols].to_numpy(dtype=np.float64)))) if len(j) == len(saved) else float("nan")
            flips = int((j[PROB_COLS].to_numpy().argmax(axis=1)
                         != j[rp_cols].to_numpy().argmax(axis=1)).sum()) if len(j) == len(saved) else -1
            y_mis = int((j["y"].to_numpy(dtype=int) != j["y_r"].to_numpy(dtype=int)).sum()) if len(j) == len(saved) else -1
            sum_dev = float(np.max(np.abs(rep["probs"].sum(axis=1) - 1.0)))
            finite = bool(np.isfinite(rep["probs"]).all())
            ok = bool(len(j) == len(saved) and sk == rk and flips == 0 and max_diff <= PROB_TOL
                      and y_mis == 0 and finite and sum_dev <= PROB_TOL)
            out["tasks"].append({"architecture": "G1", "fold": fold, "seed": int(seed),
                                 "checkpoint": str(ckpt.relative_to(ROOT)), "checkpoint_sha256": sha(ckpt),
                                 "n_saved": int(len(saved)), "n_replay": int(len(j)),
                                 "keys_missing": int(len(sk - rk)), "keys_extra": int(len(rk - sk)),
                                 "flips": flips, "max_abs_prob_diff": max_diff, "y_mismatch": y_mis,
                                 "probs_finite": finite, "max_prob_sum_dev": sum_dev, "passed": ok})
            out["total_rows"] += int(len(j)); out["total_flips"] += max(flips, 0)
            out["max_abs_prob_diff"] = max(out["max_abs_prob_diff"], max_diff if np.isfinite(max_diff) else 0.0)
            out["all_passed"] = bool(out["all_passed"] and ok)
            sub = man[man["fold"].astype(str) == fold].copy()
            sub["session"] = sub.session.astype(str); sub["record"] = sub.record.astype(int)
            m = rp.merge(sub[["session", "record", "fold", "avail_window", "window_key", "y", "activity", "capture_batch"]],
                         on=["session", "record"], how="left", validate="one_to_one")
            if m["avail_window"].isna().any() or len(m) != len(sub):
                raise RuntimeError(f"G1 replay keys do not match manifest for seed {seed} {fold}")
            parts.append(m[["session", "record", "fold", "avail_window", "window_key", "y", "activity", "capture_batch"] + rp_cols + ["pred_r"]])
        d = pd.concat(parts, ignore_index=True)
        d = d.set_index(["session", "record"]).reindex(idx).reset_index()
        if d["avail_window"].isna().any():
            raise RuntimeError(f"G1 replay merge missing keys for seed {seed}")
        d["candidate"] = "G1"; d["seed"] = int(seed)
        for c in PROB_COLS:
            d[c] = d[c + "_r"].astype(np.float32)
        d["pred"] = d["pred_r"].astype(int)
        d = d.merge(man[["session", "record", "oof_order"]], on=["session", "record"], how="left", validate="one_to_one")
        d = d.sort_values("oof_order", kind="stable").reset_index(drop=True)
        outcols = ["oof_order", "session", "record", "fold", "seed", "candidate", "avail_window", "window_key",
                   "y", "activity", "capture_batch"] + PROB_COLS + ["pred"]
        d = d[outcols]
        p = outdir / f"G1_seed_{seed}_oof.parquet"
        d.to_parquet(p, index=False)
        f1 = stats(d["y"].to_numpy(), d["pred"].to_numpy())["macro_f1"]
        exp_f1 = float(cfg["expected"]["baseline_g1_f1_per_seed"].get(str(seed), cfg["expected"]["baseline_g1_f1_per_seed"].get(int(seed))))
        f1_diff = abs(f1 - exp_f1)
        mo = pd.read_parquet(m4b / "arch/predictions" / f"G1_seed_{seed}_oof.parquet")
        mo["session"] = mo.session.astype(str); mo["record"] = mo.record.astype(int)
        mo = mo.set_index(["session", "record"]).reindex(idx)
        rr = d.set_index(["session", "record"]).reindex(idx)
        ok_keys = bool(mo["pred"].notna().all() and rr["pred"].notna().all())
        f_diff = float(np.max(np.abs(mo[PROB_COLS].to_numpy(dtype=np.float64)
                                     - rr[PROB_COLS].to_numpy(dtype=np.float64)))) if ok_keys else float("nan")
        f_flips = int((mo[PROB_COLS].to_numpy().argmax(axis=1)
                       != rr[PROB_COLS].to_numpy().argmax(axis=1)).sum()) if ok_keys else -1
        y_mis = int((mo["y"].astype(int).to_numpy() != rr["y"].astype(int).to_numpy()).sum()) if ok_keys else -1
        ok_oof = bool(ok_keys and f_flips == 0 and f_diff <= PROB_TOL and y_mis == 0
                      and f1_diff <= float(cfg["expected"]["baseline_f1_abs_tolerance"]))
        out["oof"].append({"seed": int(seed), "n": int(len(d)), "path": str(p.relative_to(run_dir)),
                           "sha256": sha(p), "replay_macro_f1": f1, "expected_macro_f1": exp_f1,
                           "f1_abs_diff": f1_diff, "flips_vs_saved_oof": f_flips,
                           "max_abs_prob_diff_vs_saved_oof": f_diff, "y_mismatch": y_mis, "passed": ok_oof})
        out["all_passed"] = bool(out["all_passed"] and ok_oof)
        per_seed_rows[str(seed)] = {"macro_f1": f1, "expected": exp_f1, "abs_diff": f1_diff}
    out["n_checkpoints"] = len(out["tasks"])
    out["unique_verified_checkpoints"] = len({(t["checkpoint"], t["checkpoint_sha256"]) for t in out["tasks"] if t["passed"]})
    out["total_rows"] = int(sum(t["n_replay"] for t in out["tasks"]))
    out["rows_match_expected"] = bool(out["total_rows"] == int(cfg["expected"]["baseline_replay_rows"]))
    out["per_seed_f1"] = per_seed_rows
    out["mean_macro_f1"] = float(np.mean([v["macro_f1"] for v in per_seed_rows.values()]))
    out["mean_macro_f1_expected"] = float(cfg["expected"]["baseline_g1_mean_f1"])
    out["mean_macro_f1_abs_diff"] = abs(out["mean_macro_f1"] - out["mean_macro_f1_expected"])
    out["mean_macro_f1_ok"] = bool(out["mean_macro_f1_abs_diff"] <= float(cfg["expected"]["baseline_f1_abs_tolerance"]))
    out["all_passed"] = bool(out["all_passed"] and out["rows_match_expected"]
                             and out["n_checkpoints"] == int(cfg["expected"]["baseline_replay_checkpoints"])
                             and out["mean_macro_f1_ok"])
    write_json(run_dir / "arch/replay/g1_replay.json", out)
    write_json(run_dir / "m4b_no_service_g1_replay.json", out)
    return out


# ---------------------------------------------------------------------------
# G1_no_graph arm: reuse 120B predictions unchanged (no retrain)
# ---------------------------------------------------------------------------
def reuse_g1_no_graph(data: Mapping[str, Any], cfg: Mapping[str, Any], run_dir: Path) -> Dict[str, Any]:
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    src_dir = ROOT / cfg["frozen_inputs"]["m4b_nograph_120b"]["run_dir"]
    outdir = run_dir / "arch/predictions"; outdir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"generated_at": now_iso(),
                           "role": "G1_no_graph auxiliary comparison arm; 120B OOF predictions reused unchanged, no retraining",
                           "source_run": str(src_dir.relative_to(ROOT)), "seeds": [], "total_rows": 0,
                           "all_passed": True}
    for seed in SEEDS:
        src = src_dir / "arch/predictions" / f"G1_no_graph_seed_{seed}_oof.parquet"
        d = pd.read_parquet(src)
        d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
        d = d.set_index(["session", "record"]).reindex(idx)
        if d["pred"].isna().any():
            raise RuntimeError(f"120B G1_no_graph OOF missing keys for seed {seed}")
        aligned = bool((d["y"].astype(int).to_numpy() == man["y"].to_numpy()).all())
        dst = outdir / f"G1_no_graph_seed_{seed}_oof.parquet"
        dst.write_bytes(src.read_bytes())
        same_bytes = sha(dst) == sha(src)
        # per-row comparison: keys, y, pred, probabilities unchanged
        orig = pd.read_parquet(src); orig["session"] = orig.session.astype(str); orig["record"] = orig.record.astype(int)
        orig = orig.set_index(["session", "record"]).reindex(idx).reset_index()
        same_pred = bool((orig["pred"].astype(int).to_numpy() == d["pred"].astype(int).to_numpy()).all())
        same_y = bool((orig["y"].astype(int).to_numpy() == man["y"].to_numpy()).all())
        max_prob_diff = float(np.max(np.abs(orig[PROB_COLS].to_numpy(dtype=np.float64)
                                             - d[PROB_COLS].to_numpy(dtype=np.float64))))

        def _f1(dd):
            return stats(dd["y"].to_numpy(), dd["pred"].to_numpy())["macro_f1"]
        rec = {"seed": int(seed), "n": int(len(d)), "source_path": str(src.relative_to(ROOT)),
               "source_sha256": sha(src), "copied_sha256": sha(dst),
               "source_bytes_unchanged": bool(same_bytes),
               "keys_aligned_to_manifest": bool(aligned), "pred_unchanged_after_alignment": bool(same_pred),
               "y_unchanged_after_alignment": bool(same_y), "max_abs_prob_diff": max_prob_diff,
               "macro_f1": _f1(d), "passed": bool(same_bytes and aligned and same_pred and same_y and max_prob_diff == 0.0)}
        out["seeds"].append(rec); out["total_rows"] += int(len(d))
        out["all_passed"] = bool(out["all_passed"] and rec["passed"])
    out["rows_match_expected"] = bool(out["total_rows"] == int(cfg["expected"]["oof_total_rows"]))
    out["all_passed"] = bool(out["all_passed"] and out["rows_match_expected"])
    write_json(run_dir / "m4b_no_service_g1_no_graph_reuse.json", out)
    return out


def build_no_service_oof(run_dir: Path, man: pd.DataFrame, cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Merge six per-run fold predictions into three per-seed OOF tables.

    122A P1: the OOF merge and full alignment validation are part of the formal
    post-process.  Missing/extra/duplicate keys, wrong fold/seed/candidate,
    metadata mismatch, non-finite probabilities, sum!=1 or argmax!=pred all stop
    the merge; a missing fold file is named explicitly (fold|seed + path).
    """
    man = man.copy()
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int)
    man["fold"] = man.fold.astype(str)
    out: Dict[str, Any] = {"generated_at": now_iso(), "seeds": [], "total_rows": 0, "all_passed": True,
                            "validation": {"per_run_files": {}, "missing": []}}
    expected_rows = int(cfg["expected"]["oof_rows_per_seed"])
    fold_expected = {k: int(v) for k, v in cfg["expected"]["oof_rows_per_fold"].items()}
    req_cols = ["session", "record", "fold", "seed", "candidate", "avail_window", "window_key",
                "y", "activity", "capture_batch"] + PROB_COLS + ["pred"]
    prob_tol = float(cfg["expected"].get("prob_sum_tolerance", 1e-5))
    # 0) all six fold files must exist BEFORE any output is written
    files: Dict[Tuple[str, int], Path] = {}
    missing = []
    for seed in SEEDS:
        for fold in FOLDS:
            p = run_dir / "arch/predictions/per_run" / ARCH / f"{fold}_seed_{seed}.parquet"
            files[(fold, seed)] = p
            if not p.exists():
                missing.append(f"{fold}|{seed}: {p.relative_to(run_dir)}")
    if missing:
        raise RuntimeError("missing per-run fold predictions (stop and locate): " + "; ".join(missing))
    outdir = run_dir / "arch/predictions"; outdir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        parts = []
        for fold in FOLDS:
            p = files[(fold, seed)]
            d = pd.read_parquet(p)
            miss_cols = [c for c in req_cols if c not in d.columns]
            if miss_cols:
                raise RuntimeError(f"fold prediction {fold}|{seed} missing columns: {miss_cols}")
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
            if not (d["fold"].astype(str) == fold).all():
                raise RuntimeError(f"fold prediction {fold}|{seed}: fold column mismatch")
            if not (d["seed"].astype(int) == int(seed)).all():
                raise RuntimeError(f"fold prediction {fold}|{seed}: seed column mismatch")
            if not (d["candidate"].astype(str) == ARCH).all():
                raise RuntimeError(f"fold prediction {fold}|{seed}: candidate mismatch")
            if int(d.duplicated(["session", "record"]).sum()) != 0:
                raise RuntimeError(f"fold prediction {fold}|{seed}: duplicate keys")
            exp_fold = man[man["fold"] == fold][["session", "record"]].copy()
            if len(d) != len(exp_fold) or len(exp_fold) != fold_expected[fold]:
                raise RuntimeError(f"fold prediction {fold}|{seed}: rows {len(d)} vs expected {len(exp_fold)} "
                                   f"(config {fold_expected[fold]})")
            idx = pd.MultiIndex.from_frame(exp_fold[["session", "record"]])
            fd = d.set_index(["session", "record"]).reindex(idx)
            if fd["y"].isna().any():
                raise RuntimeError(f"fold prediction {fold}|{seed}: missing keys vs manifest "
                                   f"({int(fd['y'].isna().sum())})")
            # metadata must match the manifest exactly (all keys; no extra keys)
            man_fold = man[man["fold"] == fold].reset_index(drop=True)
            fd = fd.reset_index().reset_index(drop=True)
            for c in ("fold", "seed", "candidate", "avail_window", "window_key", "y", "activity", "capture_batch"):
                if c in man_fold.columns:
                    a = fd[c].astype(str).to_numpy(); b = man_fold[c].astype(str).to_numpy()
                    if not np.array_equal(a, b):
                        bad = int(np.where(a != b)[0][0])
                        raise RuntimeError(f"fold prediction {fold}|{seed}: metadata mismatch at row {bad} "
                                           f"field {c}: file={a[bad]!r} manifest={b[bad]!r}")
            pp = fd[PROB_COLS].to_numpy(dtype=np.float64)
            if not np.isfinite(pp).all() or pp.min() < 0.0 or pp.max() > 1.0:
                raise RuntimeError(f"fold prediction {fold}|{seed}: non-finite or out-of-range probabilities")
            if float(np.abs(pp.sum(axis=1) - 1.0).max()) > prob_tol:
                raise RuntimeError(f"fold prediction {fold}|{seed}: probabilities do not sum to 1")
            pred = fd["pred"].to_numpy(dtype=np.int64)
            if not np.array_equal(pred, pp.argmax(axis=1)):
                raise RuntimeError(f"fold prediction {fold}|{seed}: pred != argmax(probabilities)")
            parts.append(fd)
            out["validation"]["per_run_files"][f"{fold}|{seed}"] = {
                "path": str(p.relative_to(run_dir)), "n": int(len(fd)), "sha256": sha(p),
                "fold": fold, "seed": int(seed), "passed": True}
        d = pd.concat(parts, ignore_index=True)
        if int(d.duplicated(["session", "record"]).sum()) != 0:
            raise RuntimeError(f"G1_no_service duplicate keys across folds for seed {seed}")
        if len(d) != expected_rows:
            raise RuntimeError(f"G1_no_service OOF rows for seed {seed}: {len(d)} != {expected_rows}")
        d = d.merge(man[["session", "record", "oof_order"]], on=["session", "record"],
                    how="left", validate="one_to_one")
        if d["oof_order"].isna().any():
            raise RuntimeError(f"G1_no_service OOF missing oof_order for seed {seed}")
        d = d.sort_values("oof_order", kind="stable").reset_index(drop=True)
        if not (d["y"].astype(int).to_numpy() == man["y"].to_numpy()).all():
            raise RuntimeError(f"G1_no_service OOF y differs from manifest for seed {seed}")
        cols = ["oof_order", "session", "record", "fold", "seed", "candidate", "avail_window", "window_key",
                "y", "activity", "capture_batch"] + PROB_COLS + ["pred"]
        d = d[cols]
        pth = outdir / f"G1_no_service_seed_{seed}_oof.parquet"
        d.to_parquet(pth, index=False)
        f1 = stats(d["y"].to_numpy(), d["pred"].to_numpy())["macro_f1"]
        rec = {"seed": int(seed), "n": int(len(d)), "path": str(pth.relative_to(run_dir)),
               "sha256": sha(pth), "y_matches_manifest": True, "macro_f1": f1,
               "passed": bool(len(d) == expected_rows)}
        out["seeds"].append(rec); out["total_rows"] += int(len(d))
        out["all_passed"] = bool(out["all_passed"] and rec["passed"])
    out["all_passed"] = bool(out["all_passed"] and out["total_rows"] == int(cfg["expected"]["oof_total_rows"]))
    write_json(run_dir / "m4b_no_service_oof.json", out)
    return out


def run_post_steps(run_dir: Path, cfg: Optional[Mapping[str, Any]] = None, *,
                   log_name: str = "post_steps.log",
                   review_log_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Single formal post-process entry shared by training end and recovery.

    Order: OOF merge + full alignment validation -> technical verification ->
    report -> independent review -> supplement.  Any failure stops before
    downstream steps; the log records the exact failure (e.g. missing fold).
    No training, weight, log or per-run prediction is modified here.
    """
    run_dir = Path(run_dir).resolve()
    if cfg is None:
        cfg, _ = load_run_config(run_dir)
    if review_log_dir is None:
        review_log_dir = run_dir.parent / f"{run_dir.name}_review_logs"
    steps: List[Dict[str, Any]] = []
    log_path = run_dir / log_name
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== shared postprocess start {now_iso()} run_dir={run_dir}\n")
        lf.write("=== step build_no_service_oof (OOF merge + alignment validation)\n"); lf.flush()
        try:
            data, man = load_manifest_and_data(cfg)
            oof = build_no_service_oof(run_dir, man, cfg)
            st = {"name": "build_no_service_oof", "command": ["internal", "build_no_service_oof"],
                  "returncode": 0 if oof["all_passed"] else 1, "total_rows": oof["total_rows"],
                  "seeds": oof["seeds"], "per_run_files": oof["validation"].get("per_run_files", {})}
            lf.write(json.dumps(st, ensure_ascii=False)[:4000] + "\n")
        except Exception as exc:  # noqa: BLE001
            st = {"name": "build_no_service_oof", "command": ["internal", "build_no_service_oof"],
                  "returncode": 1, "error": f"{type(exc).__name__}: {exc}"}
            lf.write(json.dumps(st, ensure_ascii=False) + "\n")
        steps.append(st); lf.flush()
        if st["returncode"] == 0:
            cmds = [
                ("technical_verification", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_no_service_verify.py"),
                                            "--mode", "all", "--run-dir", str(run_dir)]),
                ("report", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_no_service_report.py"),
                            "--run-dir", str(run_dir)]),
                # supplement writes the 120B-convention 63-row table checked by review
                ("supplement", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_no_service_supplement.py"),
                                "--run-dir", str(run_dir)]),
                ("independent_review", [sys.executable, "-B", str(ROOT / "scripts/p2/m4b_no_service_verify.py"),
                                        "--mode", "review", "--run-dir", str(run_dir),
                                        "--log-dir", str(review_log_dir)]),
            ]
            for name, cmd in cmds:
                lf.write(f"\n=== post step {name}: {' '.join(cmd)}\n"); lf.flush()
                r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
                lf.write(r.stdout + ("\nSTDERR:\n" + r.stderr if r.stderr else "") + f"\n[rc={r.returncode}]\n"); lf.flush()
                steps.append({"name": name, "command": cmd, "returncode": r.returncode,
                              "stdout_tail": r.stdout.strip().splitlines()[-12:]})
                if r.returncode != 0:
                    break
        else:
            lf.write("=== stopped: OOF merge/alignment failed; verify/report/review/supplement skipped\n")
    return steps


__all__ = [
    "ROOT", "DEFAULT_CONFIG", "RUN_ID", "RUN_DIR", "FOLDS", "SEEDS", "ARCH", "PROB_COLS", "CLASSES",
    "PROB_TOL", "G1_NOGRAPH_120B", "M4B_RUN", "TRAIN_SNAPSHOT_FILES", "REPORT_SNAPSHOT_FILES",
    "SnapshotMismatch", "sha", "now_iso", "rel_to_root", "write_json", "run_cmd", "env_snapshot",
    "load_run_config", "ensure_config_snapshot", "ensure_snapshots", "dependency_hashes",
    "load_manifest_and_data", "g1_views_for_folds", "no_service_views_for_folds", "verify_manifest_checksums", "stats",
    "anomaly_stats", "replay_g1_baseline", "reuse_g1_no_graph", "build_no_service_oof", "run_post_steps",
]

def record_post_result(run_dir, manifest, steps):
    """Keep training history separate from the latest verified deliverables."""
    manifest.setdefault("training_history", {k: manifest.get(k) for k in
                        ("completed_tasks", "all_six_complete", "status")})
    pred = run_dir / "arch/predictions/per_run" / ARCH
    available = sum((pred / f"{fold}_seed_{seed}.parquet").is_file()
                    for fold in FOLDS for seed in SEEDS)
    verified = 0
    if len(steps) >= 2 and all(s["returncode"] == 0 for s in steps[:2]):
        check = json.loads((run_dir / "technical_verification.json").read_text())
        verified = sum(t.get("passed") is True for t in check["tasks"])
    ok = len(steps) == 5 and all(s["returncode"] == 0 for s in steps)
    ready = (ok and verified == available == 6 and
             manifest.get("frozen_unchanged_after_training") is True and
             not manifest.get("test_mode"))
    manifest.update(post_steps=steps, post_steps_all_passed=ok, reports_valid=ready,
                    available_fold_predictions=available, verified_tasks=verified,
                    status="complete" if ready else "failed_post_steps")
    write_json(run_dir / "run_manifest.json", manifest)
    return ready
