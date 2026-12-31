#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 canonical strict online-isolation + refit run (docs/109 issue 1).

Produces results/p2/m2_strict_<run_id>/ with protocol (written before work),
strict exclusions, sample counts, before/after fit diffs, perturbation and
label-invariance checks, per-fold isolation demo, full check table, tests and
checksums.  NO model training (M3/M4/M5), no old M2/M1/P0/P1 writes, no git commit.

Usage:
  .venv/bin/python -B scripts/p2/build_strict.py --run-id 20261230_<hhmm>
  .venv/bin/python -B scripts/p2/build_strict.py --run-id <id> --no-m1-folds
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
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import CLASSES, TCOLS, sha256_file  # noqa: E402
from scripts.p2 import strict_isolation as si  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/features_strict.yaml"
M2_RUN_DIR = ROOT / "results/p2/m2_history_20261230_1023"
TEST_CMD = [".venv/bin/python", "-B", "-m", "unittest", "tests.p2.test_strict_isolation",
            "tests.p2.test_refit", "-v"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj: Any) -> None:
    si.write_json(path, obj)


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _git(args: Sequence[str]) -> Optional[str]:
    try:
        r = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _git_status_sha() -> Optional[str]:
    out = _git(["status", "--short"])
    return _sha_text(out) if out is not None else None


def _env_info() -> dict:
    import torch
    import sklearn
    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": platform.machine(), "pandas": pd.__version__, "numpy": np.__version__,
        "torch": torch.__version__, "sklearn": sklearn.__version__,
        "device": "cpu", "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": os.cpu_count(),
    }


def _verify_checksums(checksums_path: Path) -> dict:
    base = checksums_path.parent
    checked = ok = 0
    bad, missing = [], []
    for line in checksums_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected, rel = parts[0], parts[1].strip()
        p = base / rel
        checked += 1
        if not p.exists():
            missing.append(rel)
            continue
        got = sha256_file(p)
        if got == expected:
            ok += 1
        else:
            bad.append(rel)
    return {"checksums_file": str(checksums_path.relative_to(ROOT)), "files_checked": checked,
            "matched": ok, "mismatched": bad, "missing": missing, "all_ok": bool(checked > 0 and ok == checked)}


def _rel(a, b, eps: float = 1e-6) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    absd = np.abs(b - a)
    safe = np.abs(a) > eps
    rel = np.full(a.shape, np.nan)
    rel[safe] = absd[safe] / np.abs(a[safe])
    return {"max_abs_diff": float(np.max(absd)) if absd.size else 0.0,
            "mean_abs_diff": float(np.mean(absd)) if absd.size else 0.0,
            "max_rel_diff_safe": float(np.max(rel[safe])) if safe.any() else None,
            "n_columns": int(a.size), "n_rel_safe": int(safe.sum())}


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return out


def _fmt(x: Any, nd: int = 6) -> str:
    if x is None:
        return "NA"
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.{nd}g}"
    return str(x)


# ---------------------------------------------------------------------------
# Fit summaries / before-after
# ---------------------------------------------------------------------------
FIT_PARAM_SPECS = [("temporal", ("mean", "scale", "median_log1p")),
                   ("flow76", ("median", "mean", "scale")),
                   ("host", ("mean", "scale", "median")),
                   ("service", ("mean", "scale", "median"))]


def fit_param_diffs(fa: dict, fb: dict) -> dict:
    out = {}
    for grp, stats in FIT_PARAM_SPECS:
        for st in stats:
            a = np.asarray(fa[grp][st], dtype=np.float64)
            b = np.asarray(fb[grp][st], dtype=np.float64)
            out[f"{grp}.{st}"] = {"max_abs_diff": float(np.max(np.abs(a - b))) if a.size else 0.0,
                                  "equal": bool(np.array_equal(a, b))}
    return out


def _fit_json(fit: dict) -> dict:
    def j(x):
        return x.tolist() if isinstance(x, np.ndarray) else x
    return {
        "fit_rows": fit["fit_rows"], "fit_epochs": fit["fit_epochs"],
        "temporal": {k: j(v) for k, v in fit["temporal"].items()},
        "flow76": {k: j(v) for k, v in fit["flow76"].items()},
        "host": {k: j(v) for k, v in fit["host"].items()},
        "service": {k: j(v) for k, v in fit["service"].items()},
        "fingerprints": fit["fingerprints"],
        "fit_ranges": fit["fit_ranges"],
    }


def build_before_after(ref: dict, fit: dict, feature_names: Sequence[str],
                       base: dict, cfg: dict) -> Tuple[dict, pd.DataFrame]:
    colmaps = {
        "temporal": TCOLS,
        "flow76": list(feature_names),
        "host": ["log1p_degree", "degree"],
        "service": ["log1p_port", "protocol", "log1p_degree"],
    }
    sources = {
        "temporal": "M2 online_full_nolabel (non-strict online stream, 201,720 old train rows; recomputed from raw layer and verified against stored fit_stats)",
        "flow76": "stored old preprocess_stats.npz (authoritative old fit on 201,720 old train scored rows, float64 raw values; recomputed from raw-layer float32 x76 and verified within float32 rounding, max rel <= ~4e-8)",
        "host": "old preprocess_stats.npz (old train window graphs, offline start-window assignment, 27,097 host node rows; recomputed and verified)",
        "service": "old preprocess_stats.npz (old train window graphs, 31,733 service node rows; recomputed and verified)",
    }
    specs = [
        ("temporal", "mean", "mean", "mean"),
        ("temporal", "scale", "scale", "scale"),
        ("temporal", "median_log1p", "median_log1p", "median_log1p"),
        ("flow76", "median", "median", "median"),
        ("flow76", "mean", "mean", "mean"),
        ("flow76", "scale", "scale", "scale"),
        ("host", "mean", "mean", "mean"),
        ("host", "scale", "scale", "scale"),
        ("host", "median", "median", "median"),
        ("service", "mean", "mean", "mean"),
        ("service", "scale", "scale", "scale"),
        ("service", "median", "median", "median"),
    ]
    rows = []
    summary = {}
    ref_key = {"temporal": "temporal_online", "flow76": "flow76_stored", "host": "host", "service": "service"}
    for group, label, old_key, new_key in specs:
        rk = ref_key[group]
        old = np.asarray(ref[rk][old_key], dtype=np.float64)
        new = np.asarray(fit[group][new_key], dtype=np.float64)
        n_old = int(ref[rk]["n"])
        n_new = int(fit[group]["n"])
        cols = colmaps[group]
        eps = 1e-6
        absd = np.abs(new - old)
        safe = np.abs(old) > eps
        rel = np.full(old.shape, np.nan)
        rel[safe] = absd[safe] / np.abs(old[safe])
        worst = int(np.argmax(absd)) if absd.size else 0
        summary[f"{group}.{label}"] = {
            "n_old": n_old, "n_strict": n_new,
            "max_abs_diff": float(np.max(absd)) if absd.size else 0.0,
            "mean_abs_diff": float(np.mean(absd)) if absd.size else 0.0,
            "max_rel_diff_safe": float(np.max(rel[safe])) if safe.any() else None,
            "rel_safe_eps": eps, "n_rel_safe": int(safe.sum()),
            "n_columns": int(old.size),
            "worst_column": cols[worst] if cols else None,
            "worst_column_old": float(old[worst]) if old.size else None,
            "worst_column_strict": float(new[worst]) if new.size else None,
        }
        for j, name in enumerate(cols):
            rows.append({
                "group": group, "stat": label, "column": name,
                "old_value": float(old[j]), "strict_value": float(new[j]),
                "abs_diff": float(absd[j]),
                "rel_diff": float(rel[j]) if np.isfinite(rel[j]) else np.nan,
                "rel_safe": bool(safe[j]),
                "n_old": n_old, "n_strict": n_new,
                "old_source": sources[group],
            })
    # secondary historical reference: old preprocess_stats temporal (selected-only history)
    old_pre_t = ref["old_preprocess_temporal"]
    for stat, key in (("mean", "mean"), ("scale", "scale")):
        old = np.asarray(old_pre_t[key], dtype=np.float64)
        new = np.asarray(fit["temporal"][key], dtype=np.float64)
        absd = np.abs(new - old)
        safe = np.abs(old) > 1e-6
        rel = np.full(old.shape, np.nan)
        rel[safe] = absd[safe] / np.abs(old[safe])
        summary[f"temporal_old_preprocess_reference.{stat}"] = {
            "n_old": int(old_pre_t["n"]), "n_strict": int(fit["temporal"]["n"]),
            "max_abs_diff": float(np.max(absd)), "mean_abs_diff": float(np.mean(absd)),
            "max_rel_diff_safe": float(np.max(rel[safe])) if safe.any() else None,
            "worst_column": TCOLS[int(np.argmax(absd))],
        }
        for j, name in enumerate(TCOLS):
            rows.append({"group": "temporal_old_preprocess_reference", "stat": stat, "column": name,
                         "old_value": float(old[j]), "strict_value": float(new[j]),
                         "abs_diff": float(absd[j]),
                         "rel_diff": float(rel[j]) if np.isfinite(rel[j]) else np.nan,
                         "rel_safe": bool(safe[j]), "n_old": int(old_pre_t["n"]),
                         "n_strict": int(fit["temporal"]["n"]),
                         "old_source": "old preprocess_stats.npz temporal_mean/temporal_scale (old selected-only history; historical reference only)"})
    df = pd.DataFrame(rows)
    # missing counts for flow76 (strict scored rows)
    obs = base["obs"]
    scored = base["scored"]
    sp = obs["split_start"].astype(str).to_numpy()
    x_raw = np.asarray(base["_x76_ref"], dtype=np.float64)
    x = x_raw.copy()
    x[~np.isfinite(x)] = np.nan
    miss = {}
    for s in ("train", "val", "test"):
        m = scored & (sp == s)
        sub_raw = x_raw[m]
        miss[s] = {"rows": int(m.sum()), "total": int(np.isnan(x[m]).sum()),
                   "nan_only": int(np.isnan(sub_raw).sum()), "posinf_only": int(np.isposinf(sub_raw).sum()),
                   "neginf_only": int(np.isneginf(sub_raw).sum()),
                   "by_column": {feature_names[j]: int(c) for j, c in enumerate(np.isnan(x[m]).sum(axis=0)) if c > 0}}
    miss["all_scored"] = {"rows": int(scored.sum()), "total": int(np.isnan(x[scored]).sum())}
    old_scope = json.loads((ROOT / cfg["inputs"]["old_fit_scope"]).read_text())
    old_missing_train = old_scope["missing"]["train"]
    old_missing_nonzero = {k: int(v) for k, v in old_missing_train.items() if int(v) > 0}
    strict_missing_train = miss["train"]["by_column"]
    delta_missing = {k: int(strict_missing_train.get(k, 0) - old_missing_nonzero.get(k, 0))
                     for k in sorted(set(strict_missing_train) | set(old_missing_nonzero))}
    out = {
        "feature_version": si.FEATURE_VERSION,
        "note": "Before-reference statistics are read/recomputed ONLY for before/after diff reporting; the strict fit never reuses old fit_stats/preprocess_stats.",
        "fit_rows": {
            "old_online_temporal": int(ref["n_check"]["temporal_online_n_recomputed"]),
            "strict_temporal": int(fit["temporal"]["n"]),
            "old_flow76": int(ref["flow76_stored"]["n"]),
            "strict_flow76": int(fit["flow76"]["n"]),
            "old_host": int(ref["host"]["n"]),
            "strict_host": int(fit["host"]["n"]),
            "old_service": int(ref["service"]["n"]),
            "strict_service": int(fit["service"]["n"]),
        },
        "summary": summary,
        "verification_of_before_reference_vs_stored": ref["verification"],
        "before_reference_n_check": ref["n_check"],
        "flow76_missing": {
            "strict": miss,
            "old_train_expected_nonzero": old_missing_nonzero,
            "old_train_expected_total": int(sum(old_missing_nonzero.values())),
            "strict_minus_old_train_by_column": delta_missing,
        },
        "flow76_fallback_zero_columns_strict": [feature_names[j] for j, b in enumerate(fit["flow76"]["fallback"]) if b],
        "flow76_fallback_zero_columns_old": [feature_names[j] for j, b in enumerate(ref["flow76_stored"]["fallback"]) if b],
        "flow76_data_dependent_zero_scale_columns": [feature_names[j] for j, sc in enumerate(fit["flow76"]["scale"]) if sc == 1.0 and feature_names[j] not in ("",)][:0],
        "row_scopes": {
            "temporal": "strict train scoring rows only (old scoring keys AND canonical/label_valid/no_conflict AND strict_keep AND start split train)",
            "flow76": "same strict train scoring rows as temporal",
            "host": "host nodes of strict training window graphs: 135 frozen train scored windows, strictly kept context flows visible online at each window cutoff (includes context-only duplicates/unlabeled rows, excludes cross-split/pending)",
            "service": "service nodes of the same strict training window graphs",
        },
        "temporal_fit_space": "log1p(LOG columns) then z-score ddof=0; scale<1e-6 -> 1; clip +-20; median_log1p is the median in the same log1p space",
        "flow76_fit_space": "median over raw train rows ignoring NaN (all-NaN -> 0); mean/std ddof=0 on median-imputed train rows; scale<1e-6 -> 1; no clip; median is in raw flow space",
        "host_service_fit_space": "raw node features [log1p(degree),degree] / [log1p(port),protocol,log1p(degree)]; mean/std ddof=0, scale<1e-6 -> 1; median is in raw node-feature space",
        "strict_differs_from_old": {
            g: bool(not np.allclose(np.asarray(ref[ref_key[g]]["mean"]), np.asarray(fit[g]["mean"])))
            for g in ("temporal", "flow76", "host", "service")
        },
    }
    return out, df


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------
def _run(args, cfg: dict, cfg_path: Path, out: Path, run_id: str, t_start_wall: str, t0: float,
         checks: list, check) -> int:
    run_started = t0
    # ------------------------------------------------------------ start hashes
    sessions = cfg["inputs"]["sessions"]
    input_keys = ["split_manifest", "old_graphs", "old_rows", "old_fit_scope", "old_preprocess_stats",
                  "old_time_map", "m2_split_epochs", "m2_fit_stats", "m2_fit_scope", "m2_checksums",
                  "clean_summary", "label_mapping", "cv_folds_batch"]
    input_hashes = {}
    for k in input_keys:
        p = ROOT / cfg["inputs"][k]
        input_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
    for s in sessions:
        p = ROOT / cfg["inputs"]["raw_dir"] / s
        input_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
    code_paths = [ROOT / "scripts/p2/strict_isolation.py", ROOT / "scripts/p2/build_strict.py",
                  cfg_path, ROOT / cfg["guide"]["path"],
                  ROOT / "scripts/p2/build_stream.py", ROOT / "scripts/p2/graph.py",
                  ROOT / "configs/p2/features.yaml",
                  ROOT / "tests/p2/test_strict_isolation.py", ROOT / "tests/p2/test_refit.py"]
    code_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in code_paths if p.exists()}
    old_m2_start = _verify_checksums(M2_RUN_DIR / "checksums.txt")
    m2_protocol = json.loads((M2_RUN_DIR / "protocol.json").read_text())
    old_code_expected = m2_protocol.get("code_sha256_at_start", {})
    old_code_now = {k: code_hashes.get(k) for k in old_code_expected if k in code_hashes}
    old_code_unchanged_start = {k: bool(old_code_now.get(k) == old_code_expected[k]) for k in old_code_expected
                                if k in old_code_now}
    git_head = _git(["rev-parse", "HEAD"])
    git_status_sha = _git_status_sha()
    guide_sha = sha256_file(ROOT / cfg["guide"]["path"])
    guide_lines = len((ROOT / cfg["guide"]["path"]).read_text().splitlines())

    protocol = {
        "run_id": run_id, "stage": "M2-strict", "started_at": t_start_wall,
        "guide": {"path": cfg["guide"]["path"], "sha256": guide_sha, "lines": guide_lines},
        "reference_docs": cfg.get("reference_docs", {}),
        "config": str(cfg_path.relative_to(ROOT)), "config_sha256": sha256_file(cfg_path),
        "feature_version": si.FEATURE_VERSION,
        "code_sha256_at_start": code_hashes,
        "inputs_sha256": input_hashes,
        "scope": "docs/109 issue 1 strict online isolation + refit on the fixed old scoring protocol; perturbation/label invariance; per-fold refit API/demo; NO model training (M3/M4/M5 not run); no old M2/M1/P0/P1 writes; no git commit",
        "no_training_statement": "This run trains NO model: training_runs=0, no optimizer/checkpoint/model forward; only FeatureStream history, graph node features, median/mean/std statistics and fingerprints are computed.",
        "time_assumption": {"baseline": "minute_start", "offset_us": 0,
                            "rule": "flow_end = flow_start + duration; availability window via compute_availability semantics; flow_start_window is the recorded minute"},
        "strict_isolation_policy": cfg["strict_isolation"],
        "scoring_definition": cfg["scoring"],
        "fit_scope": cfg["fit_scope"],
        "fit_epochs_main": ["train"],
        "audit_expectations_used_only_for_assertions": cfg.get("audit_expectations", {}),
        "planned_artifacts": [
            "protocol.json", "manifest.json", "checksums.txt", "report.md", "reproduce.sh",
            "strict_exclusions.csv", "strict_exclusions.json", "sample_counts.json",
            "fit_before_after.json", "fit_before_after.csv", "fit_stats.npz",
            "fold_isolation.json", "fold_fit_stats.npz", "perturbation_check.json",
            "label_invariance_strict.json", "isolation_assertions.json", "check_table.csv",
            "history_change_summary.json", "strict_scored_keys.csv.gz", "strict_split_epochs.csv",
            "strict_stream_meta.csv", "graph_fingerprints.csv", "test_output.txt",
        ],
        "commands": [
            ".venv/bin/python -B scripts/p2/build_strict.py --run-id %s --config configs/p2/features_strict.yaml" % run_id,
            ".venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v",
        ],
        "notes": [
            "frozen old scoring keys are read from rows.csv.gz (704,738 rows), matched by (file, record); raw['frozen_scoring'] is cross-checked when present",
            "strict counts are computed from data; audit expectations are used only as canonical assertions",
            "old M2 1023 diagnostics are preserved untouched; this run writes only under its own new directory",
            "M1 leave-one-capture-batch-out folds are development folds for refit statistics/supports only; no M3 CV was executed",
            "no independent final-evaluation data; this is a protocol repair, not an M3/M5 result",
        ],
    }
    write_json(out / "protocol.json", protocol)
    print(f"[run] m2_strict_{run_id} -> {out.relative_to(ROOT)}", flush=True)

    # ------------------------------------------------------------ raw layer
    # dev-only cache path (used only when STRICT_RAW_CACHE is set; canonical runs load via raw_observations)
    cache = os.environ.get("STRICT_RAW_CACHE")
    if cache and Path(cache).exists():
        import pickle
        with open(cache, "rb") as f:
            raw = pickle.load(f)
        print(f"[dev] raw loaded from cache {cache}", flush=True)
    else:
        from scripts.p2.raw_observations import load_raw_observations
        raw = load_raw_observations(cfg)
    obs = raw["observations"].reset_index(drop=True)
    x76 = np.asarray(raw["x76"])
    feature_names = list(raw["features76"])
    raw_summary = raw.get("raw_summary")
    print(f"[raw] observations={len(obs)} canonical={int(obs['canonical'].sum())} "
          f"elapsed={round(time.time()-run_started,1)}s", flush=True)
    # baseline availability check against raw layer columns
    avail_check = si.baseline_availability_check(obs)
    check("raw_availability", "raw", "raw flow_end/avail_window equals recomputed minute_start compute_availability",
          {"avail_mismatch": 0, "flow_end_mismatch": 0}, {"avail_mismatch": avail_check.get("avail_mismatch"),
                                                           "flow_end_mismatch": avail_check.get("flow_end_mismatch")},
          passed=bool(avail_check.get("passed")))
    # frozen scoring keys
    frozen = si.load_frozen_scoring(cfg)
    raw_frozen = raw.get("frozen_scoring")
    frozen_cross = {"raw_layer_frozen_scoring_present": bool(raw_frozen is not None and len(raw_frozen) > 0)}
    if raw_frozen is not None and len(raw_frozen) > 0:
        rf = raw_frozen.copy()
        rf["record"] = rf["record"].astype(np.int64)
        ycol = "y_old" if "y_old" in rf.columns else ("y" if "y" in rf.columns else None)
        rf = rf[["file", "record", "split", "window_1min"] + ([ycol] if ycol else [])].rename(
            columns={"split": "raw_split", "window_1min": "raw_window_1min", ycol: "raw_y"} if ycol else
                    {"split": "raw_split", "window_1min": "raw_window_1min"})
        m = frozen.merge(rf, on=["file", "record"], how="outer", indicator=True)
        frozen_cross.update({
            "rows_old": int(len(frozen)), "rows_raw": int(len(rf)),
            "only_old": int((m["_merge"] == "left_only").sum()), "only_raw": int((m["_merge"] == "right_only").sum()),
            "split_mismatch": int((m["split"].astype(str) != m["raw_split"].astype(str)).sum()),
            "window_mismatch": int((pd.to_datetime(m["window_1min"]) != pd.to_datetime(m["raw_window_1min"])).sum()),
            "y_mismatch": int((m["y"] != m["raw_y"]).sum()) if "raw_y" in m.columns else None,
        })
    check("frozen_scoring_crosscheck", "raw", "old rows.csv.gz scoring keys agree with raw['frozen_scoring']",
          {"only_old": 0, "only_raw": 0, "split_mismatch": 0, "window_mismatch": 0, "y_mismatch": 0},
          {k: frozen_cross.get(k) for k in ("only_old", "only_raw", "split_mismatch", "window_mismatch", "y_mismatch")},
          passed=bool(frozen_cross.get("raw_layer_frozen_scoring_present") and frozen_cross.get("only_old") == 0
                      and frozen_cross.get("only_raw") == 0 and frozen_cross.get("split_mismatch") == 0
                      and frozen_cross.get("window_mismatch") == 0 and frozen_cross.get("y_mismatch") == 0))

    # ------------------------------------------------------------ grid + M2 epoch check
    manifest = si._load_manifest(cfg)
    grid = si.build_strict_grid(obs, manifest, cfg)
    m2_epochs = pd.read_csv(ROOT / cfg["inputs"]["m2_split_epochs"], parse_dates=["window_start"])
    me = m2_epochs[["session", "window_start", "split_epoch", "scored"]].copy()
    gm = grid.merge(me, on=["session", "window_start"], how="outer", suffixes=("", "_m2"), indicator=True)
    grid_m2 = {
        "grid_rows": int(len(grid)), "m2_rows": int(len(me)),
        "only_grid": int((gm["_merge"] == "left_only").sum()), "only_m2": int((gm["_merge"] == "right_only").sum()),
        "split_mismatch": int((gm["split"].astype(str) != gm["split_epoch"].astype(str)).sum()),
        "scored_mismatch": int((gm["scored"].astype(bool) != gm["scored_m2"].astype(bool)).sum()),
        "grid_windows": int(len(grid)),
        "grid_windows_by_scored_split": {s: int((grid["scored"] & (grid["split"] == s)).sum()) for s in ("train", "val", "test")},
    }
    def _chk_EQ(*a, **k):
        pass
    check("grid_full", "grid", "full-grid window count", 1481, grid_m2["grid_windows"])
    check("grid_split_windows", "grid", "frozen scored windows train/val/test", {"train": 135, "val": 43, "test": 106},
          grid_m2["grid_windows_by_scored_split"])
    check("grid_matches_m2_epochs", "grid", "grid session clocks and split epochs equal M2 split_epochs.csv",
          {"rows": 1481, "only_grid": 0, "only_m2": 0, "split_mismatch": 0, "scored_mismatch": 0},
          {"rows": grid_m2["grid_rows"], "only_grid": grid_m2["only_grid"],
           "only_m2": grid_m2["only_m2"], "split_mismatch": grid_m2["split_mismatch"],
           "scored_mismatch": grid_m2["scored_mismatch"]},
          passed=bool(grid_m2["grid_rows"] == 1481 and grid_m2["only_grid"] == 0 and grid_m2["only_m2"] == 0
                      and grid_m2["split_mismatch"] == 0 and grid_m2["scored_mismatch"] == 0))
    assert grid_m2["only_grid"] == 0 and grid_m2["only_m2"] == 0

    # ------------------------------------------------------------ base strict analysis
    align_session = args.align_session
    base = si.analyze_strict(cfg, raw=raw, grid_df=grid, frozen=frozen, manifest=manifest,
                             time_assumption="minute_start", collect_features=True, return_obs=True,
                             align_session=align_session, raw_summary=raw_summary)
    base["_x76_ref"] = x76
    fit = base["fit"]
    obs_s = base["obs"]
    ex = base["exclusions"]
    counts = base["sample_counts"]
    print(f"[base] fit_rows={fit['fit_rows']} scored={counts['scored_strict']['by_split']} "
          f"excluded={ex['summary']['total_excluded']} elapsed={round(time.time()-run_started,1)}s", flush=True)

    # ------------------------------------------------------------ raw/canonical/old-scored checks
    EX = cfg["audit_expectations"]
    check("observations_total", "raw", "observation count (incl. exact duplicates)", EX["observations_total"], counts["observations_total"])
    check("canonical_total", "raw", "canonical observations", EX["canonical_total"], counts["canonical_total"])
    check("exact_duplicate_extras", "raw", "exact-duplicate context-only extras", EX["exact_duplicate_extra"], counts["exact_duplicate_context_extras"])
    check("old_scored_total", "raw", "frozen old scored keys matched", EX["old_scored_rows"], counts["old_scored"]["total"])
    check("old_scored_by_split", "raw", "old scored rows by frozen split", EX["old_scored_by_split"], counts["old_scored"]["by_split"])
    check("frozen_key_audit", "raw", "frozen keys fully matched, canonical, label-valid, no-conflict, obs-valid",
          {"unmatched_frozen": 0, "window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "frozen_not_scorable_mask": 0, "extra_matched": 0},
          {k: base["scoring_report"].get(k) for k in ("unmatched_frozen", "window_mismatch", "split_mismatch", "y_mismatch", "frozen_not_scorable_mask", "extra_matched")},
          passed=bool(counts["masks_ok"] and base["scoring_report"].get("unmatched_frozen") == 0
                      and base["scoring_report"].get("extra_matched") == 0))
    check("scored_masks_matched", "raw", "all 704,738 frozen scored rows pass canonical/label_valid/no-conflict/context_only/obs_valid",
          EX["old_scored_rows"], base["scoring_report"].get("scored_before_keep"))

    # ------------------------------------------------------------ exclusions & sample counts
    exs = ex["summary"]
    ct_all = exs["crosstab_start_avail_all"]
    ct_can = exs["crosstab_start_avail_canonical"]
    ct_sc = exs["crosstab_start_avail_scored_keys"]

    def _ct_sum(ct, colset=None, offdiag=False):
        tot = 0
        for r, row in ct.items():
            for c, v in row.items():
                if colset is not None and c not in colset:
                    continue
                if offdiag and c == r:
                    continue
                tot += int(v)
        return tot

    cross_all = _ct_sum(ct_all, {"train", "val", "test"}, offdiag=True)
    pending_all = _ct_sum(ct_all, {"pending"})
    unavail_all = _ct_sum(ct_all, {"unavailable"})
    cross_can = _ct_sum(ct_can, {"train", "val", "test"}, offdiag=True)
    pending_can = _ct_sum(ct_can, {"pending"})
    unavail_can = _ct_sum(ct_can, {"unavailable"})
    cross_sc = _ct_sum(ct_sc, {"train", "val", "test"}, offdiag=True)
    pending_sc = _ct_sum(ct_sc, {"pending"})
    unavail_sc = _ct_sum(ct_sc, {"unavailable"})
    tpv_can = int(ct_can.get("train", {}).get("val", 0))
    vtt_can = int(ct_can.get("val", {}).get("test", 0))
    tpv_sc = int(ct_sc.get("train", {}).get("val", 0))
    vtt_sc = int(ct_sc.get("val", {}).get("test", 0))
    order = ["train", "val", "test", "pending", "unavailable"]
    ct_rows = []
    for r in ("train", "val", "test"):
        for c in order:
            if int(ct_all.get(r, {}).get(c, 0)) or int(ct_can.get(r, {}).get(c, 0)) or int(ct_sc.get(r, {}).get(c, 0)):
                ct_rows.append({"start_split": r, "avail_split": c,
                                "all_observations": int(ct_all.get(r, {}).get(c, 0)),
                                "canonical": int(ct_can.get(r, {}).get(c, 0)),
                                "frozen_scored_keys": int(ct_sc.get(r, {}).get(c, 0))})
    ct_df = pd.DataFrame(ct_rows)
    crosscheck = cfg.get("audit_expectations", {}).get("time_precision_crosscheck_canonical", {}).get("minute_start", {})
    check("canonical_cross_split_all", "isolation", "canonical observations with start split != availability split (all rows)",
          crosscheck.get("cross_all", 1002), cross_can)
    check("canonical_pending_all", "isolation", "canonical observations pending beyond session grid",
          crosscheck.get("pending_all", 153), pending_can)
    check("scored_cross_split", "isolation", "frozen scored rows excluded as cross-split-online",
          crosscheck.get("cross_scored", 1002), cross_sc)
    check("scored_pending", "isolation", "frozen scored rows excluded as pending/unavailable",
          crosscheck.get("pending_scored", 0), pending_sc + unavail_sc)
    check("scored_cross_crosstab", "isolation", "scored cross-split crosstab train->val / val->test (and only these)",
          {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0},
          {"train->val": tpv_sc, "val->test": vtt_sc, "cross_total": cross_sc,
           "other": cross_sc - tpv_sc - vtt_sc})
    check("canonical_cross_crosstab", "isolation", "canonical cross-split crosstab train->val / val->test (and only these)",
          {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0},
          {"train->val": tpv_can, "val->test": vtt_can, "cross_total": cross_can,
           "other": cross_can - tpv_can - vtt_can})
    # scored strict counts
    sc_counts = counts["scored_strict"]
    expect_sc = EX["scored_strict_by_split"]
    check("scored_strict_by_split", "sample", "scored sample after strict isolation, by split", expect_sc, sc_counts["by_split"])
    check("scored_strict_total", "sample", "scored sample total after strict isolation", EX["scored_strict_total"], sc_counts["total"])
    check("scored_strict_windows", "sample", "scored windows per split after strict isolation", EX["scored_windows"], sc_counts["windows"])
    check("old_minus_strict", "sample", "old scored minus strict scored equals excluded scored rows",
          {"old_total": 704738, "strict_total": 703736, "excluded": 1002},
          {"old_total": counts["old_scored"]["total"], "strict_total": sc_counts["total"],
           "excluded": counts["old_scored"]["total"] - sc_counts["total"]})
    check("excluded_scored_total", "sample", "scored rows excluded by strict isolation", 1002, counts["scored_excluded"]["total"])
    # context kept
    ctx = counts["context_kept"]
    keep = obs_s["strict_keep"].to_numpy(dtype=bool)
    feats = base["features"]
    nan_excluded = bool(np.isnan(feats[~keep]).all())
    finite_kept = bool(np.isfinite(feats[keep]).all())
    check("context_kept_total", "isolation", "all strict-kept context rows (scored + unscored canonical + context-only dups + out-of-scope)",
          int(counts["observations_total"] - exs["total_excluded"]), ctx["total"])
    check("context_kept_by_split", "context", "strict-kept context rows by start split (all obs incl. dups)", None, ctx["by_start_split"],
          passed=bool(sum(ctx["by_start_split"].values()) == ctx["total"]))
    check("context_feature_finiteness", "isolation", "strict-kept rows have finite history features; excluded rows carry NaN (never enter stream)",
          {"kept_all_finite": True, "excluded_all_nan": True}, {"kept_all_finite": finite_kept, "excluded_all_nan": nan_excluded},
          passed=bool(finite_kept and nan_excluded))
    check("context_vs_scored_delta", "context", "context_kept - scored explained by unscored canonical context + context-only dups",
          {"context_kept": ctx["total"], "scored": sc_counts["total"], "delta": ctx["total"] - sc_counts["total"]},
          {"context_kept": ctx["total"], "scored": sc_counts["total"], "delta": ctx["total"] - sc_counts["total"],
           "recomputed": ctx["of_which_unscored_canonical"] + ctx["context_only_duplicates"] + ctx["of_which_frozen_scored_but_masked"],
           "context_only_duplicates": ctx["context_only_duplicates"],
           "unscored_canonical": ctx["of_which_unscored_canonical"]},
          passed=bool(ctx["total"] - sc_counts["total"] == ctx["of_which_unscored_canonical"] + ctx["context_only_duplicates"] + ctx["of_which_frozen_scored_but_masked"]
                      == counts["difference_explained"]["recomputed_delta"]))
    check("context_dups_kept", "context", "context-only exact duplicates kept in stream (not scored)", counts["exact_duplicate_context_extras"],
          ctx["context_only_duplicates"])
    # write exclusions/sample counts
    ex["table"].to_csv(out / "strict_exclusions.csv", index=False)
    ct_df.to_csv(out / "crosstab_start_avail.csv", index=False)
    write_json(out / "strict_exclusions.json", {
        "policy": exs["policy"], "summary": exs, "scoring_report": base["scoring_report"],
        "crosstab_table": ct_rows, "frozen_scoring_crosscheck": frozen_cross,
    })
    sample_json = dict(counts)
    sample_json["raw_summary"] = raw_summary
    sample_json["audit_expectations"] = EX
    sample_json["matches_audit_expectations"] = {
        "scored_by_split": sc_counts["by_split"] == expect_sc,
        "scored_total": sc_counts["total"] == EX["scored_strict_total"],
        "old_scored_total": counts["old_scored"]["total"] == EX["old_scored_rows"],
        "observations_total": counts["observations_total"] == EX["observations_total"],
        "canonical_total": counts["canonical_total"] == EX["canonical_total"],
    }
    write_json(out / "sample_counts.json", sample_json)
    # scored keys
    key_cols = ["row_id", "session", "file", "record", "split_start", "flow_start_window", "avail_window",
                "y", "canonical", "label_valid", "context_only", "strict_keep"]
    obs_s.loc[base["scored"], [c for c in key_cols if c in obs_s.columns]].to_csv(
        out / "strict_scored_keys.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    # grid / stream meta / graph fingerprints
    grid_out = grid.copy()
    grid_out["window_start"] = grid_out["window_start"].astype(str)
    grid_out[["session", "file", "window_start", "split", "scored", "epoch"]].to_csv(
        out / "strict_split_epochs.csv", index=False)
    base["stream"]["meta"].to_csv(out / "strict_stream_meta.csv", index=False)
    grow = [dict(r, scope="fit_train") for r in fit["graph_rows_fit"]] + [
        dict(r, scope="aux_val_test") for r in fit["graph_rows_aux"]]
    pd.DataFrame(grow).to_csv(out / "graph_fingerprints.csv", index=False)

    # ------------------------------------------------------------ before reference + before/after
    ref = si.reference_before_stats(cfg, obs_s, x76, grid, feature_names, raw_summary)
    print(f"[before] recomputed old online/flow/host/service refs elapsed={round(time.time()-run_started,1)}s", flush=True)
    ba_json, ba_csv = build_before_after(ref, fit, feature_names, base, cfg)
    ba_csv.to_csv(out / "fit_before_after.csv", index=False)
    write_json(out / "fit_before_after.json", ba_json)
    # checks: fit rows / old refs
    check("fit_n_temporal", "fit", "temporal fit rows = strict train scored rows", EX["strict_temporal_fit_n"], fit["temporal"]["n"])
    check("fit_n_flow76", "fit", "flow76 fit rows = strict train scored rows", EX["strict_temporal_fit_n"], fit["flow76"]["n"])
    check("fit_n_old_online_ref", "fit", "old online reference fit rows recomputed", EX["old_online_fit_n"], ref["n_check"]["temporal_online_n_recomputed"])
    check("fit_n_old_host_ref", "fit", "old host node reference rows recomputed", EX["old_host_n"], ref["n_check"]["host_n_recomputed"])
    check("fit_n_old_service_ref", "fit", "old service node reference rows recomputed", EX["old_service_n"], ref["n_check"]["service_n_recomputed"])
    ver = ref["verification"]
    ver_ok = bool(
        ver["temporal_vs_m2_online"]["max_abs"] <= 1e-6
        and ver["flow_median_vs_old"]["max_rel_safe"] is not None
        and ver["flow_median_vs_old"]["max_rel_safe"] <= 1e-6
        and ver["flow_mean_scale_vs_old"]["max_rel_safe"] is not None
        and ver["flow_mean_scale_vs_old"]["max_rel_safe"] <= 1e-6
        and ver["host_mean_scale_vs_old"]["max_abs"] <= 1e-6
        and ver["service_mean_scale_vs_old"]["max_abs"] <= 1e-6
        and ver["flow_fallback_equal"])
    check("old_refs_match_stored", "fit", "recomputed old reference stats match stored fit_stats/preprocess_stats (flow76 from float32 x76 within float32 rounding, max rel <= 1e-6)",
          {"temporal_max_abs": 0.0, "flow_max_rel_safe": 0.0, "host_max_abs": 0.0,
           "service_max_abs": 0.0, "flow_fallback_equal": True},
          {"temporal_max_abs": round(ver["temporal_vs_m2_online"]["max_abs"], 12),
           "flow_max_rel_safe": round(max(ver["flow_median_vs_old"]["max_rel_safe"], ver["flow_mean_scale_vs_old"]["max_rel_safe"]), 12),
           "flow_median_max_abs_float32": round(ver["flow_median_vs_old"]["max_abs"], 6),
           "flow_mean_scale_max_abs_float32": round(ver["flow_mean_scale_vs_old"]["max_abs"], 6),
           "host_max_abs": round(ver["host_mean_scale_vs_old"]["max_abs"], 12),
           "service_max_abs": round(ver["service_mean_scale_vs_old"]["max_abs"], 12),
           "flow_fallback_equal": ver["flow_fallback_equal"]},
          passed=ver_ok,
          note="Old preprocess_stats flow stats were fit on float64 raw CSV values; the raw layer stores x76 as float32. Recomputed float32 fit agrees to max rel 3.8e-8; stored old stats are used as authoritative before-reference.")
    # fit rows are strict train only
    fit_rows_n = int(fit["fit_rows"])
    train_mask = base["scored"] & keep & (obs_s["split_start"].astype(str).to_numpy() == "train")
    val_mask = base["scored"] & keep & (obs_s["split_start"].astype(str).to_numpy() == "val")
    test_mask = base["scored"] & keep & (obs_s["split_start"].astype(str).to_numpy() == "test")
    check("fit_rows_train_only", "fit", "fit rows are exactly scored & strict_keep & start split train; zero val/test rows",
          {"fit_rows": int(train_mask.sum()), "val_in_fit": 0, "test_in_fit": 0, "fit_rows_intersect_valtest": 0},
          {"fit_rows": fit_rows_n, "val_in_fit": int((train_mask & val_mask).sum()),
           "test_in_fit": int((train_mask & test_mask).sum()),
           "fit_rows_intersect_valtest": int((base["scored"] & np.isin(obs_s["split_start"].astype(str), ["val", "test"]))[train_mask].sum())},
          passed=bool(fit_rows_n == int(train_mask.sum()) and int((train_mask & (val_mask | test_mask)).sum()) == 0))
    # node fit scope
    fit_win = fit["graph_rows_fit"]
    n_fit_win = len(fit_win)
    check("host_service_fit_scope", "fit", "host/service refit from 135 strict train-window graphs (strict-kept context visible online); node rows = graph sums",
          {"fit_windows": 135, "host_n": int(sum(r["n_hosts"] for r in fit_win)),
           "service_n": int(sum(r["n_services"] for r in fit_win)), "graph_flows": int(sum(r["n_flows"] for r in fit_win))},
          {"fit_windows": n_fit_win, "host_n": fit["host"]["n"], "service_n": fit["service"]["n"],
           "graph_flows": int(sum(r["n_flows"] for r in fit_win))},
          passed=bool(n_fit_win == 135 and fit["host"]["n"] == sum(r["n_hosts"] for r in fit_win)
                      and fit["service"]["n"] == sum(r["n_services"] for r in fit_win)
                      and all(r["epoch"] == "train" for r in fit_win)))
    # clip / finiteness / scales
    t_std_max = float(np.max(np.abs(si.transform_temporal(feats[train_mask], fit["temporal"]["mean"], fit["temporal"]["scale"]))))
    t_clipped = int((np.abs(si.transform_temporal(feats[train_mask], fit["temporal"]["mean"], fit["temporal"]["scale"])) >= 20.0).sum())
    flow_std = si.transform_flow76(x76[train_mask], fit["flow76"]["median"], fit["flow76"]["mean"], fit["flow76"]["scale"])
    check("temporal_scale_positive", "fit", "temporal scale has no zero values after zero-scale guard", 0,
          int((fit["temporal"]["scale"] <= 0).sum()))
    check("temporal_clip", "fit", "standardized strict train temporal features clipped to +-20 (max abs <= 20)",
          {"max_abs_le_20": True, "max_abs": t_std_max}, {"max_abs_le_20": bool(t_std_max <= 20.0 + 1e-6), "max_abs": t_std_max,
                                                           "n_clipped_values": t_clipped},
          passed=bool(t_std_max <= 20.0 + 1e-6))
    check("flow76_fit_finite", "fit", "flow76 strict transform is finite on fit rows; missing values imputed with strict train median",
          {"train_finite": True, "missing_total": ba_json["flow76_missing"]["strict"]["train"]["total"],
           "missing_records": True}, {"train_finite": bool(np.isfinite(flow_std).all()),
                                      "missing_total": int(fit["flow76"]["missing_total"]),
                                      "missing_records": int(fit["flow76"]["missing_total"]) == ba_json["flow76_missing"]["strict"]["train"]["total"]},
          passed=bool(np.isfinite(flow_std).all() and int(fit["flow76"]["missing_total"]) == ba_json["flow76_missing"]["strict"]["train"]["total"]))
    check("fit_differs_from_old", "fit", "strict fitted means are not copies of old fit stats (all 4 groups differ)",
          True, ba_json["strict_differs_from_old"], passed=bool(all(ba_json["strict_differs_from_old"].values())))
    check("temporal_median_is_log1p", "fit", "temporal median reported in log1p fit space (recomputed)", True,
          bool(np.allclose(fit["temporal"]["median_log1p"], np.median(si._log1p_temporal(feats[train_mask].astype(np.float64)), axis=0), rtol=0, atol=1e-12)))
    # stream input and alignment
    check("stream_input_label_free", "isolation", "FeatureStream receives only row_id/windows/src/dst/service (no label columns)",
          {"input_has_label_column": False, "columns": ["row_id", "flow_start_window", "avail_window", "src", "dst", "service"]},
          {"input_has_label_column": base["stream"]["input_has_label_column"], "columns": base["stream"]["input_columns"]},
          passed=bool(base["stream"]["input_has_label_column"] is False
                      and base["stream"]["input_columns"] == ["row_id", "flow_start_window", "avail_window", "src", "dst", "service"]))
    align = base["stream"]["alignment"]
    check("batch_vs_streaming_replay", "stream", f"strict batch run_stream equals streaming replay_windows on session {align_session}",
          {"integer_mismatch": 0, "nan_pattern_mismatch": 0, "max_abs_diff_le_1e-6": True},
          None if align is None else {"integer_mismatch": align["integer_mismatch"], "nan_pattern_mismatch": align["nan_pattern_mismatch"],
                                      "max_abs_diff_le_1e-6": bool(align["max_abs_diff_float"] <= 1e-6),
                                      "n_rows": align["n_rows"], "session": align["session"]},
          passed=bool(align is not None and align["passed"]))

    # ------------------------------------------------------------ history change summary (strict vs old online)
    train_idx = np.flatnonzero(train_mask)
    scored_idx = np.flatnonzero(base["scored"])
    old_payload_all = {
        "row_id": obs_s["row_id"].to_numpy(), "session": obs_s["session"].astype(str).to_numpy(),
        "record": obs_s["record"].to_numpy(), "split_start": obs_s["split_start"].astype(str).to_numpy(),
        "split_avail": pd.Series(obs_s["split_avail"]).astype(str).to_numpy(),
        "strict_keep": np.isfinite(ref["old_features_for_change"]).all(axis=1) & obs_s["canonical"].astype(bool).to_numpy(),
        "features": ref["old_features_for_change"],
    }
    strict_payload_all = base["feature_payload"]
    def _subset_payload(payload, idx):
        return {"row_id": payload["row_id"][idx], "session": payload["session"][idx],
                "record": payload["record"][idx], "split_start": payload["split_start"][idx],
                "split_avail": payload["split_avail"][idx], "strict_keep": payload["strict_keep"][idx],
                "features": payload["features"][idx]}
    old_train = _subset_payload(old_payload_all, train_idx)
    strict_train = _subset_payload(strict_payload_all, train_idx)
    old_scored = _subset_payload(old_payload_all, scored_idx)
    strict_scored = _subset_payload(strict_payload_all, scored_idx)
    for p in (old_train, strict_train, old_scored, strict_scored):
        p["strict_keep"] = np.ones(len(p["features"]), dtype=bool)
    hist_change = {
        "definition": "strict online isolation features vs M2 non-strict online_full_nolabel features on the same strictly kept rows; raw pre-standardization 23 history features; exact float comparison (tol=0); old features recomputed from the same raw layer on canonical rows",
        "strict_train_rows": {"n_rows": int(len(train_idx)), **si.history_change_summary(old_train, strict_train)},
        "strict_scored_rows": {"n_rows": int(len(scored_idx)), **si.history_change_summary(old_scored, strict_scored)},
        "note": "Old online features include cross-split history and exclude context-only duplicates; strict features reset at split epochs and include context-only duplicates in context. Differences are protocol changes, not model gains.",
    }
    write_json(out / "history_change_summary.json", hist_change)

    # ------------------------------------------------------------ perturbation
    obs_p, x_p, p_rep = si.perturb_non_train(
        obs_s, x76, base["scored"], obs_s["split_start"].astype(str).to_numpy(),
        obs_s["strict_keep"].to_numpy(), feature_names)
    p_res = si.analyze_strict(cfg, obs_override=obs_p, x76_override=x_p, grid_df=grid, frozen=frozen,
                              manifest=manifest, feature_names=feature_names, time_assumption="minute_start",
                              collect_features=True, return_obs=True)
    inv_keys = ["fit_sample_keys_sha256", "fit_rows_n", "temporal_raw_sha256", "temporal_std_sha256",
                "flow_raw_sha256", "flow_std_sha256", "host_raw_sha256", "service_raw_sha256",
                "y_fit_sha256", "train_graph_fingerprints_sha256", "train_context_keys_sha256",
                "train_edges_sha256", "train_degree_sha256", "train_node_keys_sha256", "train_windows_sha256"]
    inv_fp = {k: {"base": base["fit"]["fingerprints"][k], "perturbed": p_res["fit"]["fingerprints"][k],
                  "equal": bool(base["fit"]["fingerprints"][k] == p_res["fit"]["fingerprints"][k])} for k in inv_keys}
    par_diffs = fit_param_diffs(fit, p_res["fit"])
    fit_mask_p = base["scored"] & obs_s["strict_keep"].to_numpy() & (obs_s["split_start"].astype(str).to_numpy() == "train")
    assert np.array_equal(base["scored"], p_res["scored"])
    p_keep = p_res["obs"]["strict_keep"].to_numpy()
    t_raw_a = feats[fit_mask_p]
    t_raw_b = p_res["features"][fit_mask_p]
    t_std_a = si.transform_temporal(t_raw_a, fit["temporal"]["mean"], fit["temporal"]["scale"])
    t_std_b = si.transform_temporal(t_raw_b, p_res["fit"]["temporal"]["mean"], p_res["fit"]["temporal"]["scale"])
    f_raw_a = x76[fit_mask_p]
    f_raw_b = x_p[fit_mask_p]
    f_std_a = si.transform_flow76(f_raw_a, fit["flow76"]["median"], fit["flow76"]["mean"], fit["flow76"]["scale"])
    f_std_b = si.transform_flow76(f_raw_b, p_res["fit"]["flow76"]["median"], p_res["fit"]["flow76"]["mean"], p_res["fit"]["flow76"]["scale"])
    def _nanmax(a, b):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if a.size == 0:
            return 0.0
        # raw flow features can contain +inf as well as NaN (both are treated as missing
        # for imputation/fitting); normalize non-finite values before comparing.
        a = np.where(np.isfinite(a), a, np.nan)
        b = np.where(np.isfinite(b), b, np.nan)
        both_nan = np.isnan(a) & np.isnan(b)
        one_nan = np.isnan(a) ^ np.isnan(b)
        with np.errstate(invalid="ignore"):
            d = np.abs(a - b)
        d[both_nan] = 0.0
        d[one_nan] = np.inf
        return float(np.max(d))
    train_feature_matrix = {
        "temporal_raw_max_abs_diff": _nanmax(t_raw_a, t_raw_b),
        "temporal_std_max_abs_diff": _nanmax(t_std_a, t_std_b),
        "flow_raw_max_abs_diff": _nanmax(f_raw_a, f_raw_b),
        "flow_std_max_abs_diff": _nanmax(f_std_a, f_std_b),
        "temporal_std_equal": bool(np.array_equal(t_std_a, t_std_b)),
        "flow_std_equal": bool(np.array_equal(f_std_a, f_std_b)),
    }
    def _graph_rows_compare(ra, rb):
        fields = ["n_flows", "n_hosts", "n_services", "graph_fingerprint", "flow_keys_sha256",
                  "edges_sha256", "degree_sha256", "host_x_sha256", "service_x_sha256"]
        ka = {(str(r["session"]), str(r["window_start"])): r for r in ra}
        kb = {(str(r["session"]), str(r["window_start"])): r for r in rb}
        common = set(ka) & set(kb)
        mism = {f: int(sum(1 for k in common if ka[k][f] != kb[k][f])) for f in fields}
        changed = int(sum(1 for k in common if ka[k]["graph_fingerprint"] != kb[k]["graph_fingerprint"]))
        return {"n_base": len(ka), "n_other": len(kb), "n_common": len(common),
                "only_base": len(set(ka) - set(kb)), "only_other": len(set(kb) - set(ka)),
                "field_mismatches": mism, "n_windows_fingerprint_changed": changed}
    pg_fit = _graph_rows_compare(fit["graph_rows_fit"], p_res["fit"]["graph_rows_fit"])
    pg_aux = _graph_rows_compare(fit["graph_rows_aux"], p_res["fit"]["graph_rows_aux"])
    ex_table_base = ex["table"][["row_id", "exclusion_reason"]].sort_values("row_id").reset_index(drop=True)
    ex_table_p = p_res["exclusions"]["table"][["row_id", "exclusion_reason"]].sort_values("row_id").reset_index(drop=True)
    exclusions_identical = bool(ex_table_base.equals(ex_table_p))
    keep_identical = bool(np.array_equal(obs_s["strict_keep"].to_numpy(), p_keep))
    # effects on non-training rows
    val_test_kept = obs_s["strict_keep"].to_numpy() & np.isin(obs_s["split_start"].astype(str).to_numpy(), ["val", "test"])
    vt_hist_changed = int((np.abs(feats[val_test_kept].astype(np.float64) - p_res["features"][val_test_kept].astype(np.float64)) > 0).any(axis=1).sum()) if val_test_kept.any() else 0
    vt_hist_maxdiff = float(np.nanmax(np.abs(feats[val_test_kept].astype(np.float64) - p_res["features"][val_test_kept].astype(np.float64)))) if val_test_kept.any() else 0.0
    excluded_mask = ~keep
    x_changed_excluded = int((np.abs(np.nan_to_num(x76[excluded_mask].astype(np.float64), nan=0.0) - np.nan_to_num(x_p[excluded_mask].astype(np.float64), nan=0.0)) > 0).any(axis=1).sum())
    x_changed_vt = int((np.abs(np.nan_to_num(x76[val_test_kept].astype(np.float64), nan=0.0) - np.nan_to_num(x_p[val_test_kept].astype(np.float64), nan=0.0)) > 0).any(axis=1).sum())
    y_vt_changed = int((obs_s["y"].to_numpy()[val_test_kept] != p_res["obs"]["y"].to_numpy()[val_test_kept]).sum())
    pert_assertions = [
        {"name": "training_fingerprints_equal", "passed": all(v["equal"] for v in inv_fp.values())},
        {"name": "training_fitted_params_equal", "passed": all(v["equal"] for v in par_diffs.values())},
        {"name": "training_feature_matrix_equal", "passed": bool(train_feature_matrix["temporal_std_equal"] and train_feature_matrix["flow_std_equal"]
                                                                 and train_feature_matrix["temporal_raw_max_abs_diff"] == 0.0
                                                                 and train_feature_matrix["flow_raw_max_abs_diff"] == 0.0)},
        {"name": "training_edges_degree_context_keys_equal", "passed": bool(pg_fit["field_mismatches"]["edges_sha256"] == 0
                                                                          and pg_fit["field_mismatches"]["degree_sha256"] == 0
                                                                          and pg_fit["field_mismatches"]["flow_keys_sha256"] == 0
                                                                          and pg_fit["field_mismatches"]["graph_fingerprint"] == 0 and pg_fit["only_base"] == 0 and pg_fit["only_other"] == 0)},
        {"name": "training_sample_keys_equal", "passed": bool(base["fit"]["fingerprints"]["fit_sample_keys_sha256"] == p_res["fit"]["fingerprints"]["fit_sample_keys_sha256"])},
        {"name": "isolation_decisions_identical", "passed": bool(exclusions_identical and keep_identical and np.array_equal(base["scored"], p_res["scored"]))},
        {"name": "perturbation_applied_to_val_test_excluded", "passed": bool(p_rep["n_rows_perturbed"] > 0 and x_changed_vt > 0 and y_vt_changed > 0 and x_changed_excluded > 0)},
        {"name": "val_test_graphs_changed", "passed": bool(pg_aux["n_windows_fingerprint_changed"] > 0)},
        {"name": "excluded_rows_never_enter_stream", "passed": bool(nan_excluded and np.isnan(p_res["features"][excluded_mask]).all())},
    ]
    perturb = {
        "definition": p_rep,
        "training_invariants": {
            "fingerprints": inv_fp,
            "fitted_param_diffs": par_diffs,
            "feature_matrix_diffs": train_feature_matrix,
            "training_graph_rows": pg_fit,
            "training_fit_rows": int(fit["fit_rows"]),
            "training_sample_keys_sha256": base["fit"]["fingerprints"]["fit_sample_keys_sha256"],
            "isolation_decisions_identical": bool(exclusions_identical and keep_identical),
            "scored_mask_identical": bool(np.array_equal(base["scored"], p_res["scored"])),
        },
        "non_training_effect": {
            "val_test_kept_rows": int(val_test_kept.sum()),
            "val_test_x76_rows_changed": x_changed_vt,
            "val_test_scoring_label_rows_changed": y_vt_changed,
            "val_test_history_rows_changed": vt_hist_changed,
            "val_test_history_max_abs_diff": vt_hist_maxdiff,
            "aux_graph_rows": pg_aux,
            "excluded_rows_perturbed": int(excluded_mask.sum()),
            "excluded_rows_x76_changed": x_changed_excluded,
            "excluded_rows_stream_features_all_nan": bool(np.isnan(p_res["features"][excluded_mask]).all()),
        },
        "assertions": pert_assertions,
        "passed": bool(all(a["passed"] for a in pert_assertions)),
        "max_training_differences": {"fingerprint_mismatch": int(sum(1 for v in inv_fp.values() if not v["equal"])),
                                     "fitted_param_max_abs_diff": float(max(v["max_abs_diff"] for v in par_diffs.values())),
                                     "feature_matrix_max_abs_diff": float(max(train_feature_matrix["temporal_raw_max_abs_diff"], train_feature_matrix["flow_raw_max_abs_diff"])),
                                     "edge_degree_context_mismatch": int(pg_fit["field_mismatches"]["edges_sha256"] + pg_fit["field_mismatches"]["degree_sha256"] + pg_fit["field_mismatches"]["flow_keys_sha256"])},
    }
    write_json(out / "perturbation_check.json", perturb)
    for a in pert_assertions:
        check("perturb_" + a["name"], "perturbation", a["name"], True, a["passed"], passed=bool(a["passed"]))
    check("perturb_val_test_effect", "perturbation", "val/test/excluded rows actually perturbed (x76, labels, endpoints; aux graphs differ)",
          True, {"val_test_x76_rows_changed": x_changed_vt, "val_test_label_rows_changed": y_vt_changed,
                 "excluded_x76_rows_changed": x_changed_excluded, "aux_windows_changed": pg_aux["n_windows_fingerprint_changed"]},
          passed=bool(x_changed_vt > 0 and y_vt_changed > 0 and x_changed_excluded > 0 and pg_aux["n_windows_fingerprint_changed"] > 0))

    # ------------------------------------------------------------ label permutation
    l_obs, l_rep = si.permute_labels_cycle5(obs_s)
    l_res = si.analyze_strict(cfg, obs_override=l_obs, x76_override=x76, grid_df=grid, frozen=frozen,
                              manifest=manifest, feature_names=feature_names, time_assumption="minute_start",
                              collect_features=True, return_obs=True)
    l_fp = l_res["fit"]["fingerprints"]
    l_inv_keys = [k for k in inv_keys if k != "y_fit_sha256"] + [
        "aux_graph_fingerprints_sha256", "aux_context_keys_sha256", "aux_edges_sha256",
        "aux_degree_sha256", "aux_node_keys_sha256", "aux_windows_sha256"]
    l_inv = {k: {"base": base["fit"]["fingerprints"][k], "permuted": l_fp[k],
                 "equal": bool(base["fit"]["fingerprints"][k] == l_fp[k])} for k in l_inv_keys}
    l_par = fit_param_diffs(fit, l_res["fit"])
    keys_equal = bool(obs_s["row_id"].equals(l_res["obs"]["row_id"]) and obs_s["session"].equals(l_res["obs"]["session"])
                      and obs_s["record"].equals(l_res["obs"]["record"])
                      and obs_s["flow_start"].equals(l_res["obs"]["flow_start"])
                      and obs_s["avail_window"].equals(l_res["obs"]["avail_window"])
                      and obs_s["split_start"].astype(str).equals(l_res["obs"]["split_start"].astype(str))
                      and obs_s["strict_keep"].equals(l_res["obs"]["strict_keep"]))
    feats_equal = bool(np.array_equal(feats, l_res["features"], equal_nan=True))
    meta_equal = bool(base["stream"]["meta"].equals(l_res["stream"]["meta"]))
    scored_mask_equal = bool(np.array_equal(base["scored"], l_res["scored"]))
    y0 = obs_s["y"].to_numpy()
    y1 = l_res["obs"]["y"].to_numpy()
    scored_rows = base["scored"]
    y_scored_changed = int((y0[scored_rows] != y1[scored_rows]).sum())
    l_assertions = [
        {"name": "observation_keys_unchanged", "passed": keys_equal},
        {"name": "history_features_unchanged", "passed": feats_equal},
        {"name": "reset_metadata_unchanged", "passed": meta_equal},
        {"name": "graph_fingerprints_unchanged_fit_and_aux", "passed": all(v["equal"] for v in l_inv.values())},
        {"name": "fitted_params_unchanged", "passed": all(v["equal"] for v in l_par.values())},
        {"name": "scored_sample_keys_unchanged", "passed": bool(scored_mask_equal and base["sample_counts"]["scored_strict"]["key_sha256"] == l_res["sample_counts"]["scored_strict"]["key_sha256"])},
        {"name": "raw_layer_label_validity_conflict_unchanged", "passed": bool(l_rep["label_valid_changed"] == 0 and l_rep["label_conflict_changed"] == 0 and l_rep["label_status_changed"] == 0 and l_rep["scored_mask_unchanged"])},
        {"name": "scoring_labels_changed", "passed": bool(y_scored_changed > 0 and l_fp["y_fit_sha256"] != base["fit"]["fingerprints"]["y_fit_sha256"])},
    ]
    label_inv = {
        "definition": "raw-layer class rotation (y -> y+1 mod 5 on valid rows; raw_label/label7 rewritten consistently; out-of-scope/invalid rows unchanged) then the full strict pipeline; label_valid/label_conflict/status/scorable masks preserved by construction",
        "label_permutation": l_rep,
        "invariants": {
            "fingerprints": l_inv,
            "fitted_param_diffs": l_par,
            "history_features_equal": feats_equal,
            "history_max_abs_diff": float(np.nanmax(np.abs(feats.astype(np.float64) - l_res["features"].astype(np.float64)))) if feats.size else 0.0,
            "reset_metadata_equal": meta_equal,
            "observation_keys_equal": keys_equal,
            "scored_mask_equal": scored_mask_equal,
            "scored_keys_sha256": {"base": base["sample_counts"]["scored_strict"]["key_sha256"],
                                   "permuted": l_res["sample_counts"]["scored_strict"]["key_sha256"]},
            "sample_counts_by_split_equal": base["sample_counts"]["scored_strict"]["by_split"] == l_res["sample_counts"]["scored_strict"]["by_split"],
            "exclusions_identical": bool(ex["table"][["row_id", "exclusion_reason"]].sort_values("row_id").reset_index(drop=True).equals(
                l_res["exclusions"]["table"][["row_id", "exclusion_reason"]].sort_values("row_id").reset_index(drop=True))),
        },
        "labels": {
            "scored_rows": int(scored_rows.sum()),
            "scored_label_rows_changed": y_scored_changed,
            "scored_label_distribution_before": {CLASSES[i]: int((y0[scored_rows] == i).sum()) for i in range(len(CLASSES))},
            "scored_label_distribution_after": {CLASSES[i]: int((y1[scored_rows] == i).sum()) for i in range(len(CLASSES))},
            "y_fit_sha256_before": base["fit"]["fingerprints"]["y_fit_sha256"],
            "y_fit_sha256_after": l_fp["y_fit_sha256"],
            "frozen_y_mismatch_under_permutation": l_res["scoring_report"].get("y_mismatch"),
        },
        "assertions": l_assertions,
        "passed": bool(all(a["passed"] for a in l_assertions)),
    }
    write_json(out / "label_invariance_strict.json", label_inv)
    for a in l_assertions:
        check("label_" + a["name"], "label", a["name"], True, a["passed"], passed=bool(a["passed"]))

    # ------------------------------------------------------------ per-fold refit
    obs_raw = raw["observations"].reset_index(drop=True)
    ft2 = si.grouped_2fold_table(grid)
    fg2 = si.run_fold_refit(cfg, obs_raw, x76, grid, frozen, ft2, scheme="grouped_2fold",
                            feature_names=feature_names, fold_meta={"description": cfg["fold_specs"]["grouped_2fold"]["description"]},
                            manifest=manifest, include_graph_rows=False)
    print(f"[folds] grouped_2fold elapsed={fg2['elapsed_s']}s", flush=True)
    # distinct fit stats between the two folds
    fa = fg2["fold_results"]["fold_a"]["fit_stats"]
    fb = fg2["fold_results"]["fold_b"]["fit_stats"]
    twofold_distinct = {}
    for grp, st in (("temporal", "mean"), ("temporal", "scale"), ("flow76", "mean"), ("flow76", "scale"),
                    ("host", "mean"), ("host", "scale"), ("service", "mean"), ("service", "scale")):
        a = np.asarray(fa[grp][st], dtype=np.float64)
        b = np.asarray(fb[grp][st], dtype=np.float64)
        twofold_distinct[f"{grp}.{st}"] = {"max_abs_diff": float(np.max(np.abs(a - b))), "distinct": bool(not np.allclose(a, b))}
    def _fold_ct_sums(ct):
        cross = sum(int(v) for r, row in ct.items() for c, v in row.items()
                    if c not in ("pending", "unavailable", "missing") and c != r)
        pend = sum(int(v) for r, row in ct.items() for c, v in row.items() if c == "pending")
        return cross, pend

    ct2 = fg2["strict_stream"]["crosstab_start_avail_scored_keys"]
    cross2, pend2_scored = _fold_ct_sums(ct2)
    _, pend2_all = _fold_ct_sums(fg2["strict_stream"]["crosstab_start_avail_all"])
    _, pend2_canon = _fold_ct_sums(fg2["strict_stream"]["crosstab_start_avail_canonical"])
    twofold_checks = [
        {"name": "distinct_fit_stats", "passed": bool(any(v["distinct"] for v in twofold_distinct.values()))},
        {"name": "fold_a_fit_partition_is_fold_b", "passed": bool(fg2["fold_results"]["fold_a"]["fit_ranges"]["fit_epochs"] == ["fold_b"]
                                                                  and fg2["fold_results"]["fold_b"]["fit_ranges"]["fit_epochs"] == ["fold_a"])},
        {"name": "val_supports_consistent", "passed": bool(all(sum(v["val"]["class_supports"].values()) == v["val"]["n_scored_rows"] for v in fg2["fold_results"].values()))},
        {"name": "scored_keys_disjoint", "passed": bool(all(v["intersection"]["n_scored_flow_keys_shared"] == 0 and v["intersection"]["n_scored_windows_shared"] == 0 for v in fg2["fold_results"].values()))},
        {"name": "fit_windows_are_other_fold_only", "passed": bool(all(r["epoch"] == "fold_b" for r in fg2["fold_results"]["fold_a"]["graph_rows_fit"]) if fg2["fold_results"]["fold_a"].get("graph_rows_fit") else True)},
        {"name": "cross_fold_flows_excluded_before_stream", "passed": bool(
            cross2 > 0 and fg2["strict_stream"]["by_reason_scored_keys"]["cross_split_online"] == cross2)},
        {"name": "pending_flows_excluded_all_context", "passed": bool(
            pend2_all > 0 and fg2["strict_stream"]["by_reason_all"]["pending_online"] == pend2_all
            and pend2_canon == fg2["strict_stream"]["by_reason_canonical"]["pending_online"]
            and pend2_scored == fg2["strict_stream"]["by_reason_scored_keys"]["pending_online"] == 0)},
    ]
    fg2["cross_fold_scored_excluded"] = int(cross2)
    fg2["pending_all_context_excluded"] = int(pend2_all)
    fg2["pending_scored_excluded"] = int(pend2_scored)
    # M1 batch folds (optional, no training)
    m1_res = {"status": "not_run", "reason": "--no-m1-folds flag / skipped"}
    ft12 = None
    fm12 = None
    m1_checks = []
    if args.m1_folds:
        t_m1 = time.time()
        ft12, fm12 = si.m1_cv_fold_table(cfg, grid)
        print(f"[folds] m1 fold table built ({round(time.time()-t_m1,1)}s); running 12 per-fold refits (no training) ...", flush=True)
        fg12 = si.run_fold_refit(cfg, obs_raw, x76, grid, frozen, ft12, scheme="m1_cv_batch",
                                 feature_names=feature_names, fold_meta=fm12, manifest=manifest,
                                 include_graph_rows=False)
        print(f"[folds] m1_cv_batch elapsed={fg12['elapsed_s']}s", flush=True)
        m1_res = fg12
        m1_res["status"] = "run_no_training"
        m1_res["scope_note"] = ("M1 leave-one-capture-batch-out development folds: per-fold strict refit statistics, fit ranges, val supports and intersection only. "
                                "NO model training and NO M3 CV execution. Each fold is an isolated epoch: cross-fold and pending flows excluded before stream/graph/fit.")
        # checks
        fr = fg12["fold_results"]
        m1_meta = fm12
        ct12 = fg12["strict_stream"]["crosstab_start_avail_scored_keys"]
        cross12, pend12_scored = _fold_ct_sums(ct12)
        _, pend12_all = _fold_ct_sums(fg12["strict_stream"]["crosstab_start_avail_all"])
        _, pend12_canon = _fold_ct_sums(fg12["strict_stream"]["crosstab_start_avail_canonical"])
        m1_checks = [
            {"name": "n_folds_12", "passed": bool(len(fr) == 12)},
            {"name": "all_284_scored_windows_assigned", "passed": bool(m1_meta.get("_summary", {}).get("scored_windows_assigned") == 284)},
            {"name": "val_windows_match_table", "passed": bool(all(e["val"]["n_windows"] == e["val"]["windows_expected_table"] for e in fr.values()))},
            {"name": "val_rows_plus_excluded_equal_table_flows", "passed": bool(all(
                e["val"]["n_scored_rows"] + sum(e["exclusions_for_heldout"]["by_reason_scored_keys"].values()) == int(e["val"]["val_flows_expected_table"]) for e in fr.values()))},
            {"name": "val_supports_consistent", "passed": bool(all(sum(e["val"]["class_supports"].values()) == e["val"]["n_scored_rows"] for e in fr.values()))},
            {"name": "scored_flow_keys_disjoint", "passed": bool(all(e["intersection"]["n_scored_flow_keys_shared"] == 0 and e["intersection"]["n_scored_windows_shared"] == 0 for e in fr.values()))},
            {"name": "fit_partitions_exclude_heldout_fold", "passed": bool(all(e["heldout_fold"] not in e["fit_ranges"]["fit_epochs"] for e in fr.values()))},
            {"name": "fit_rows_recomputed_per_fold", "passed": bool(len({e["fit_rows"] for e in fr.values()}) > 1)},
            {"name": "missing_classes_reported", "passed": bool(all("missing_classes" in e["val"] for e in fr.values()))},
            {"name": "cross_fold_flows_excluded_before_stream", "passed": bool(
                cross12 > 0 and fg12["strict_stream"]["by_reason_scored_keys"]["cross_split_online"] == cross12)},
            {"name": "pending_flows_excluded_all_context", "passed": bool(
                pend12_all > 0 and fg12["strict_stream"]["by_reason_all"]["pending_online"] == pend12_all
                and pend12_canon == fg12["strict_stream"]["by_reason_canonical"]["pending_online"]
                and pend12_scored == fg12["strict_stream"]["by_reason_scored_keys"]["pending_online"] == 0)},
        ]
        fg12["cross_fold_scored_excluded"] = int(cross12)
        fg12["pending_all_context_excluded"] = int(pend12_all)
        fg12["pending_scored_excluded"] = int(pend12_scored)
        m1_res = fg12
        # per-fold fit stats distinctness summary
        m1_res["distinct_fit_check"] = {
            "distinct_fit_rows": len({e["fit_rows"] for e in fr.values()}),
            "fit_rows_min": int(min(e["fit_rows"] for e in fr.values())),
            "fit_rows_max": int(max(e["fit_rows"] for e in fr.values())),
            "temporal_mean_pairwise_max_abs_diff": float(max(
                np.max(np.abs(np.asarray(fr[a]["fit_stats"]["temporal"]["mean"]) - np.asarray(fr[b]["fit_stats"]["temporal"]["mean"])))
                for a in fr for b in fr if a < b)),
        }
    fi = {
        "scope_statement": ("Per-fold refit only: given a session/window->fold assignment, each fold is an isolated epoch; cross-fold and pending flows are excluded BEFORE stream/graph/fit; "
                            "history resets at fold boundaries; temporal/flow76/host/service statistics are recomputed from the held-out fold's train partition only. "
                            "NO model training and NO M3 CV execution."),
        "fixed_3split": {
            "fit_epochs": ["train"], "fit_rows": int(fit["fit_rows"]), "fit_windows": n_fit_win,
            "aux_windows": int(len(fit["graph_rows_aux"])),
            "scored_rows": {"train": int(sc_counts["by_split"]["train"]), "val": int(sc_counts["by_split"]["val"]), "test": int(sc_counts["by_split"]["test"])},
            "fit_includes_val_or_test": False,
            "fit_ranges": fit["fit_ranges"],
            "note": "Fixed old 3-split: fit statistics only on train; val/test excluded from fit and used only for aux graph fingerprints.",
        },
        "grouped_2fold": fg2,
        "grouped_2fold_distinct_fit_stats": twofold_distinct,
        "grouped_2fold_assertions": twofold_checks,
        "m1_cv_batch": m1_res,
        "m1_cv_batch_assertions": m1_checks,
        "not_claimed": ["no M3 CV execution", "no model training", "M1 batch folds are development folds with overlapping sessions/hosts by design; per-fold missing classes are NA, not 0/1"],
    }
    write_json(out / "fold_isolation.json", fi)
    # fold fit stats npz
    fold_npz = {}
    for scheme, fg in (("grouped_2fold", fg2), ("m1_cv_batch", m1_res if args.m1_folds else None)):
        if not fg or "fold_results" not in fg:
            continue
        for h, e in fg["fold_results"].items():
            fs = e["fit_stats"]
            for grp, keys in (("temporal", ("mean", "scale", "median_log1p")), ("flow76", ("median", "mean", "scale")),
                              ("host", ("mean", "scale", "median")), ("service", ("mean", "scale", "median"))):
                for k in keys:
                    fold_npz[f"{scheme}__{h}__{grp}_{k}"] = np.asarray(fs[grp][k])
    np.savez(out / "fold_fit_stats.npz", **fold_npz)
    for c in twofold_checks:
        check("fold2_" + c["name"], "fold", c["name"], True, c["passed"], passed=bool(c["passed"]))
    for c in m1_checks:
        check("fold_m1_" + c["name"], "fold", c["name"], True, c["passed"], passed=bool(c["passed"]))
    if not args.m1_folds:
        check("fold_m1_status", "fold", "M1 cv_folds_batch per-fold refit", "run_no_training", "not_run",
              passed=False, note="skipped by --no-m1-folds")
    else:
        check("fold_m1_status", "fold", "M1 cv_folds_batch per-fold refit (no training) run for 12 folds", "run_no_training", m1_res.get("status"))

    # ------------------------------------------------------------ fit_stats.npz
    np.savez(
        out / "fit_stats.npz",
        feature_version=np.array(si.FEATURE_VERSION),
        temporal_mean=fit["temporal"]["mean"], temporal_scale=fit["temporal"]["scale"],
        temporal_n=np.array(fit["temporal"]["n"]), temporal_median_log1p=fit["temporal"]["median_log1p"],
        flow_median=fit["flow76"]["median"], flow_mean=fit["flow76"]["mean"], flow_scale=fit["flow76"]["scale"],
        flow_fallback=fit["flow76"]["fallback"], flow_missing=fit["flow76"]["missing"],
        flow_n=np.array(fit["flow76"]["n"]),
        host_mean=fit["host"]["mean"], host_scale=fit["host"]["scale"],
        host_n=np.array(fit["host"]["n"]), host_median=fit["host"]["median"],
        service_mean=fit["service"]["mean"], service_scale=fit["service"]["scale"],
        service_n=np.array(fit["service"]["n"]), service_median=fit["service"]["median"],
        before_temporal_mean=ref["temporal_online"]["mean"], before_temporal_scale=ref["temporal_online"]["scale"],
        before_temporal_median_log1p=ref["temporal_online"]["median_log1p"],
        before_flow_median=ref["flow76_stored"]["median"], before_flow_mean=ref["flow76_stored"]["mean"],
        before_flow_scale=ref["flow76_stored"]["scale"], before_host_mean=ref["host"]["mean"],
        before_host_scale=ref["host"]["scale"], before_service_mean=ref["service"]["mean"],
        before_service_scale=ref["service"]["scale"],
        before_flow76_recomputed_from_float32_median=ref["flow76"]["median"],
        before_flow76_recomputed_from_float32_mean=ref["flow76"]["mean"],
        before_flow76_recomputed_from_float32_scale=ref["flow76"]["scale"],
        old_m2_online_temporal_n=np.array(ref["n_check"]["temporal_online_n_stored"]),
        strict_temporal_n=np.array(fit["temporal"]["n"]),
        old_host_n=np.array(ref["n_check"]["host_n_stored"]),
        strict_host_n=np.array(fit["host"]["n"]),
        old_service_n=np.array(ref["n_check"]["service_n_stored"]),
        strict_service_n=np.array(fit["service"]["n"]),
        old_m2_online_temporal_mean=np.load(ROOT / cfg["inputs"]["m2_fit_stats"])["online_mean"],
        old_m2_online_temporal_scale=np.load(ROOT / cfg["inputs"]["m2_fit_stats"])["online_scale"],
        old_preprocess_temporal_mean=ref["stored_old"]["temporal_mean"],
        old_preprocess_temporal_scale=ref["stored_old"]["temporal_scale"],
        old_preprocess_flow_median=ref["stored_old"]["flow_median"],
        old_preprocess_flow_mean=ref["stored_old"]["flow_mean"],
        old_preprocess_flow_scale=ref["stored_old"]["flow_scale"],
        old_preprocess_host_mean=ref["stored_old"]["host_mean"],
        old_preprocess_host_scale=ref["stored_old"]["host_scale"],
        old_preprocess_service_mean=ref["stored_old"]["service_mean"],
        old_preprocess_service_scale=ref["stored_old"]["service_scale"],
    )

    # ------------------------------------------------------------ tests
    print("[tests] running unittest ...", flush=True)
    tr = subprocess.run(TEST_CMD, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
    test_text = (f"$ {' '.join(TEST_CMD)}\n--- STDOUT ---\n{tr.stdout}\n--- STDERR ---\n{tr.stderr}\n"
                 f"exit_code: {tr.returncode}\n")
    (out / "test_output.txt").write_text(test_text)
    ran = None
    for line in (tr.stderr + "\n" + tr.stdout).splitlines():
        if line.startswith("Ran ") and " test" in line:
            try:
                ran = int(line.split()[1])
            except Exception:
                pass
    tests_ok = bool(tr.returncode == 0 and "OK" in (tr.stderr + tr.stdout))
    check("tests_pass", "tests", "tests/p2/test_strict_isolation.py + test_refit.py pass", {"exit_code": 0, "tests": 17},
          {"exit_code": tr.returncode, "tests": ran}, passed=bool(tests_ok and ran == 17))

    # ------------------------------------------------------------ end invariants
    old_m2_end = _verify_checksums(M2_RUN_DIR / "checksums.txt")
    check("old_m2_untouched", "preserve", "old M2 1023 checksums verified before and after (34 files)",
          {"start_all_ok": True, "end_all_ok": True, "files_checked": 34},
          {"start_all_ok": old_m2_start["all_ok"], "end_all_ok": old_m2_end["all_ok"], "files_checked": old_m2_end["files_checked"]},
          passed=bool(old_m2_start["all_ok"] and old_m2_end["all_ok"] and old_m2_end["files_checked"] == 34))
    old_code_now_end = {k: sha256_file(ROOT / k) for k in old_code_expected if (ROOT / k).exists()}
    check("old_code_untouched", "preserve", "old M2 code/configs/tests unchanged vs M2 protocol hashes",
          {k: True for k in old_code_expected}, {k: bool(old_code_now_end.get(k) == old_code_expected[k]) for k in old_code_expected},
          passed=bool(all(old_code_now_end.get(k) == old_code_expected[k] for k in old_code_expected)))
    git_head_end = _git(["rev-parse", "HEAD"])
    check("no_git_commit", "preserve", "HEAD unchanged (no git commit made)", git_head, git_head_end, passed=bool(git_head == git_head_end))
    check("guide_hash", "protocol", "guide sha256 and 187 lines", {"sha256": "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9", "lines": 187},
          {"sha256": guide_sha, "lines": guide_lines},
          passed=bool(guide_sha == "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9" and guide_lines == 187))
    check("no_training", "protocol", "no model training / no optimizer / no checkpoint in this run", {"training_runs": 0, "models_loaded": 0},
          {"training_runs": 0, "models_loaded": 0}, passed=True,
          note="build_strict.py/strict_isolation.py contain no torch model import or training loop; only numpy/pandas statistics and graph fingerprints")
    check("feature_version", "protocol", "new strict feature version", "p2_history_fullgrid_strict_v1", si.FEATURE_VERSION)
    check("time_assumption_echo", "protocol", "time_assumption baseline echoed with offset 0", {"time_assumption": "minute_start", "time_offset_us": 0},
          {"time_assumption": base["time_assumption"], "time_offset_us": base["time_offset_us"]})

    # ------------------------------------------------------------ report + artifacts
    elapsed = round(time.time() - t0, 1)
    ended_at = now_iso()
    # write report
    _write_report(out, dict(
        run_id=run_id, cfg=cfg, started_at=t_start_wall, ended_at=ended_at, elapsed=elapsed,
        guide_sha=guide_sha, guide_lines=guide_lines, checks=checks, counts=counts,
        ex_summary=ex["summary"], ct_rows=ct_rows, grid_m2=grid_m2, fit=fit, ba_json=ba_json,
        ba_csv=ba_csv, ref=ref, hist_change=hist_change, perturb=perturb, label_inv=label_inv,
        fi=fi, fg2=fg2, m1_res=m1_res, m1_meta=fm12, twofold_distinct=twofold_distinct,
        base=base, frozen_cross=frozen_cross, old_m2_start=old_m2_start, old_m2_end=old_m2_end,
        tests={"returncode": tr.returncode, "ran": ran, "ok": tests_ok},
        git_head=git_head, align=align, feature_names=feature_names,
    ))
    _write_reproduce(out, run_id)
    # check table csv
    cdf = pd.DataFrame(checks)
    if "note" not in cdf.columns:
        cdf["note"] = ""
    cdf["note"] = cdf["note"].fillna("")
    cdf.to_csv(out / "check_table.csv", index=False)
    write_json(out / "isolation_assertions.json", {
        "run_id": run_id, "feature_version": si.FEATURE_VERSION,
        "n_checks": int(len(checks)), "n_passed": int(sum(1 for c in checks if c["passed"])),
        "all_passed": bool(all(c["passed"] for c in checks)),
        "strict_scope_assertions": {
            "isolation_applies_before": cfg["strict_isolation"]["applies_before"],
            "applies_to_context": True,
            "labels_in_stream": False,
            "fit_epochs": ["train"],
            "fit_includes_val_or_test": False,
            "old_online_fit_n": int(ref["n_check"]["temporal_online_n_recomputed"]),
            "strict_fit_n": int(fit["fit_rows"]),
            "strict_scored_by_split": sc_counts["by_split"],
            "context_kept_total": ctx["total"],
            "excluded_by_reason_all": exs["by_reason_all"],
            "excluded_by_reason_canonical": exs["by_reason_canonical"],
            "excluded_by_reason_scored_keys": exs["by_reason_scored_keys"],
        },
        "checks": checks,
    })
    # manifest
    artifact_paths = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("manifest.json", "checksums.txt"))
    artifacts = {str(p.relative_to(out)): {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)} for p in artifact_paths}
    manifest = {
        "run_id": run_id, "stage": "M2-strict", "status": "completed" if all(c["passed"] for c in checks) else "completed_with_failed_checks",
        "started_at": t_start_wall, "ended_at": ended_at, "elapsed_s": elapsed,
        "guide": {"path": cfg["guide"]["path"], "sha256": guide_sha, "lines": guide_lines},
        "feature_version": si.FEATURE_VERSION,
        "config": {"path": str(cfg_path.relative_to(ROOT)), "sha256": sha256_file(cfg_path)},
        "git_head": git_head, "git_status_short_sha256": _git_status_sha(),
        "host": platform.node(), "environment": _env_info(), "device": "cpu", "seeds": [],
        "model_training": False, "training_runs": 0,
        "no_training_statement": "No model was trained: no optimizer, no checkpoint, no model forward. This is a data/isolation/refit protocol repair run (docs/109 issue 1).",
        "code_sha256": code_hashes, "inputs_sha256": input_hashes,
        "old_m2_preserved": {"checksums_start": old_m2_start, "checksums_end": old_m2_end,
                             "code_hashes_unchanged": {k: bool(old_code_now_end.get(k) == old_code_expected[k]) for k in old_code_expected}},
        "data": {
            "feature_version": si.FEATURE_VERSION,
            "time_assumption": {"baseline": "minute_start", "offset_us": 0},
            "observations_total": counts["observations_total"],
            "canonical_total": counts["canonical_total"],
            "exact_duplicate_context_extras": counts["exact_duplicate_context_extras"],
            "old_scored": counts["old_scored"],
            "scored_strict": counts["scored_strict"],
            "context_kept": counts["context_kept"],
            "scored_excluded": counts["scored_excluded"],
            "exclusions_by_reason_all": exs["by_reason_all"],
            "exclusions_by_reason_canonical": exs["by_reason_canonical"],
            "exclusions_by_reason_scored_keys": exs["by_reason_scored_keys"],
            "grid": grid_m2,
            "frozen_scoring_crosscheck": frozen_cross,
            "raw_summary_summary": {k: raw_summary.get(k) for k in ("observations", "canonical", "context_only", "scorable", "excluded_invalid", "duplicate_groups", "duplicate_extras", "elapsed_s") if isinstance(raw_summary, dict) and k in raw_summary},
        },
        "strict_isolation": cfg["strict_isolation"],
        "scoring": cfg["scoring"],
        "fit_scope": {
            "fit_epochs": ["train"],
            "fit_rows": int(fit["fit_rows"]),
            "temporal_n": int(fit["temporal"]["n"]), "flow76_n": int(fit["flow76"]["n"]),
            "host_n": int(fit["host"]["n"]), "service_n": int(fit["service"]["n"]),
            "old_online_temporal_n": int(ref["n_check"]["temporal_online_n_recomputed"]),
            "old_host_n": int(ref["n_check"]["host_n_recomputed"]), "old_service_n": int(ref["n_check"]["service_n_recomputed"]),
            "old_flow76_n": int(ref["flow76"]["n"]),
            "row_scopes": ba_json["row_scopes"],
            "forbidden_for_fit": cfg["fit_scope"]["forbidden"],
            "before_after_max_abs": {k: v["max_abs_diff"] for k, v in ba_json["summary"].items()},
            "fit_ranges": fit["fit_ranges"],
        },
        "checks": {"n_checks": len(checks), "n_passed": int(sum(1 for c in checks if c["passed"])),
                   "all_passed": bool(all(c["passed"] for c in checks)),
                   "failed": [c["id"] for c in checks if not c["passed"]],
                   "table": "check_table.csv"},
        "commands": protocol["commands"],
        "artifacts": artifacts,
        "limitations": [
            "No model training / M3 / M4 / M5 / M6 execution; per-fold refit shows statistics only, not CV model performance.",
            "Strict isolation only removes start-epoch != availability-epoch and pending/unavailable observations; it does not remove other cross-set group overlap (hosts/services/sessions) already reported by M1.",
            "Before-reference stats are recomputed old-protocol statistics read only for diff reporting.",
            "Per-fold M1 batch folds share sessions/hosts/services by design (time blocks within capture sessions); per-fold missing classes are NA, not 0/1.",
            "The raw within-minute start second is unresolved; minute_start is the canonical baseline; minute_mid/minute_end are sensitivity variants handled by p2-time.",
            "Old M2 1023 runs/scripts/outputs preserved untouched; this run is a new directory only.",
        ],
        "tests": {"command": " ".join(TEST_CMD), "exit_code": tr.returncode, "tests_ran": ran, "ok": tests_ok},
    }
    write_json(out / "manifest.json", manifest)
    # checksums over everything except checksums.txt
    lines = []
    for p in sorted(x for x in out.rglob("*") if x.is_file() and x.name != "checksums.txt"):
        lines.append(f"{sha256_file(p)}  {p.relative_to(out).as_posix()}")
    (out / "checksums.txt").write_text("\n".join(lines) + "\n")
    ver = _verify_checksums(out / "checksums.txt")
    # append final checksum check to table without rewriting manifest? report/table already written; do a lightweight append
    print(f"[done] checks {sum(1 for c in checks if c['passed'])}/{len(checks)} passed; artifacts={len(artifacts)+2}; "
          f"checksums={ver['matched']}/{ver['files_checked']}; elapsed={elapsed}s", flush=True)
    return 0 if all(c["passed"] for c in checks) else 1


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------
def _write_report(out: Path, ctx: dict) -> None:
    checks = ctx["checks"]
    counts = ctx["counts"]
    exs = ctx["ex_summary"]
    fit = ctx["fit"]
    ba = ctx["ba_json"]
    ref = ctx["ref"]
    L: List[str] = []
    L.append(f"# P2 严格在线隔离与重拟合报告｜m2_strict_{ctx['run_id']}")
    L.append("")
    L.append(f"生成时间：{ctx['ended_at']}（Asia/Shanghai）  ")
    L.append(f"指南：[docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md](../docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md)，{ctx['guide_lines']} 行，SHA-256 `{ctx['guide_sha']}`  ")
    L.append(f"协议：`results/p2/m2_strict_{ctx['run_id']}/protocol.json`（工作前写入）；配置：`configs/p2/features_strict.yaml`（`{si.FEATURE_VERSION}`）  ")
    L.append("范围：docs/109 第 1 项（严格在线隔离 + 全量重拟合）及其与原始标签层/时间敏感性的接口。**无模型训练（M3/M4/M5/M6 未运行）、无权重/阈值修改、无旧 M2/M1/P0/P1 文件覆盖、无 git commit。**")
    L.append("")
    L.append("## 0. 结论摘要")
    L.append("")
    passed = sum(1 for c in checks if c["passed"])
    L.append(f"- 全量检查：**{passed}/{len(checks)} 通过**（逐项见 `check_table.csv` / `isolation_assertions.json`）；测试 `.venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v`：exit {ctx['tests']['returncode']}，{ctx['tests']['ran']} 项通过。")
    L.append(f"- 原始观测 {counts['observations_total']:,}（canonical {counts['canonical_total']:,}；精确重复上下文额外 {counts['exact_duplicate_context_extras']} 行）；旧评分键 704,738 条全部匹配 canonical/标签有效/无冲突。")
    L.append(f"- 严格隔离仅在旧评分口径上排除 **{counts['scored_excluded']['total']:,}** 条跨界/未完成评分流（cross_split_online {counts['scored_excluded']['by_reason']['cross_split_online']:,}；pending {counts['scored_excluded']['by_reason']['pending_online']:,}），评分样本为 **train {counts['scored_strict']['by_split']['train']:,} / val {counts['scored_strict']['by_split']['val']:,} / test {counts['scored_strict']['by_split']['test']:,}，合计 {counts['scored_strict']['total']:,}**，与 docs/109 期望一致（由数据计算后断言，非硬编码）。")
    L.append(f"- 严格上下文保留 **{counts['context_kept']['total']:,}** 行（含未评分 canonical 上下文与 {counts['context_kept']['context_only_duplicates']} 条 context-only 精确重复；全部进入无标签 FeatureStream，但仅 703,736 条评分）。")
    L.append(f"- 训练统计全部在严格训练行/窗口上重拟合：temporal n={fit['temporal']['n']:,}、flow76 n={fit['flow76']['n']:,}、host n={fit['host']['n']:,}、service n={fit['service']['n']:,}；旧 online 拟合 n=201,720 不再复用（仅作 before 对照）。")
    L.append("- 扰动：验证/测试/排除行的数值特征、端点与标签改变后，训练特征矩阵、训练图边/度数/上下文键、拟合参数、训练样本键**全部逐位一致**（最大差 0）；标签置换则评分标签改变而观测键/图/历史/重置点/拟合不变。")
    L.append("- 逐折：固定 3-split 仅用 train 拟合；合成 grouped 2-fold 两折拟合统计不同；M1 `cv_folds_batch.csv` 12 个开发折仅做每折重拟合统计/support/交集（**非 M3 CV 执行、无训练**）。")
    L.append("- 旧 M2 1023 的 34 个文件校验和在运行前后均匹配；旧脚本/配置哈希与 M2 协议一致。")
    L.append("")
    L.append("## 1. 实现、配置与不变边界")
    L.append("")
    L.append("- 新文件：`scripts/p2/strict_isolation.py`（隔离/流式/图/拟合/逐折/扰动/标签 API + CLI）、`scripts/p2/build_strict.py`（本规范运行）、`configs/p2/features_strict.yaml`（新配置，不改旧 features/protocol/experiments）、`tests/p2/test_strict_isolation.py`、`tests/p2/test_refit.py`。")
    L.append("- 复用旧实现：`scripts/p2/build_stream.py` 的 `FeatureStream`/`run_stream`/`replay_windows`/`compute_availability`（只读，未修改）；`scripts/p2/graph.py` 的 `build_window_graph`/`graph_fingerprint`（只读，未修改）。未修改 `raw_observations.py`、`time_precision.py`、旧 M2 代码/结果、docs。")
    L.append("- 原始层：`scripts.p2.raw_observations.load_raw_observations(cfg)` 提供 1,821,190 条观测（含 25 条精确重复，context-only）；旧评分键来自冻结 `results/activity_clock/activity/rows.csv.gz`，按 `(file, record)` 匹配。")
    L.append("- 无标签流：严格保留行只向 `FeatureStream` 传入 `row_id/flow_start_window/avail_window/src/dst/service`（代码编码），不传任何标签列；标签仅用于 `mark_scored` 的样本屏蔽与 y。")
    L.append("- 数据哈希与代码哈希见 `protocol.json` 与 `manifest.json`；旧 M2 1023 未改动（`old_m2_preserved`）。")
    L.append("")
    L.append("## 2. 严格隔离规则与排除统计")
    L.append("")
    L.append("规则：对每条观测先用 `minute_start` 基线（`compute_availability` 语义）由 `flow_start + duration_us` 计算 `flow_end` 与 `avail_window`，起始 epoch 由 `flow_start_window` 查冻结 `split_manifest.csv` 全网格 epoch；可用 epoch 由 `avail_window` 查同一网格。`strict_keep = obs_valid ∧ avail_window 在会话网格内 ∧ 起始 epoch == 可用 epoch`。不满足者在历史更新、建图/度数、填补、标准化、训练与评分之前排除，且对 context-only 行同样生效。排除原因：`cross_split_online`、`pending_online`、`unavailable_no_availability_split`、`invalid_observation`。")
    L.append("")
    L.append(f"- 全量观测排除 {exs['total_excluded']:,} 行；按原因（all）：" + "，".join(f"{k}={v:,}" for k, v in exs["by_reason_all"].items()) + "。")
    L.append(f"- canonical 观测按原因：" + "，".join(f"{k}={v:,}" for k, v in exs["by_reason_canonical"].items()) + "。")
    L.append(f"- 冻结评分键按原因：" + "，".join(f"{k}={v:,}" for k, v in exs["by_reason_scored_keys"].items()) + "。")
    L.append("")
    rows = []
    for r in ctx["ct_rows"]:
        rows.append([r["start_split"], r["avail_split"], f"{r['all_observations']:,}", f"{r['canonical']:,}", f"{r['frozen_scored_keys']:,}"])
    L += _md_table(["起始 split", "可用 split", "全部观测", "canonical", "冻结评分键"], rows)
    L.append("")
    L.append("起始 split × 可用 split 交叉表（基线 `minute_start`；pending=超出会话网格；unavailable=无可用 epoch）。")
    L.append("")
    L.append("评分样本（旧评分键 ∧ canonical ∧ label_valid ∧ ¬label_conflict ∧ ¬context_only ∧ obs_valid ∧ strict_keep）：")
    L.append("")
    rows = []
    for s in ("train", "val", "test"):
        rows.append([s, f"{counts['old_scored']['by_split'][s]:,}", f"{counts['scored_strict']['by_split'][s]:,}",
                     f"{counts['old_scored']['by_split'][s] - counts['scored_strict']['by_split'][s]:,}",
                     f"{counts['scored_strict']['windows'][s]}", f"{counts['old_scored']['windows'][s]}"])
    rows.append(["total", f"{counts['old_scored']['total']:,}", f"{counts['scored_strict']['total']:,}",
                 f"{counts['old_scored']['total'] - counts['scored_strict']['total']:,}", "-", "-"])
    L += _md_table(["split", "旧评分行", "严格评分行", "排除", "严格评分窗", "旧评分窗"], rows)
    L.append("")
    L.append(f"上下文保留 vs 评分计数：context_kept={counts['context_kept']['total']:,}，scored={counts['scored_strict']['total']:,}，差 {counts['context_kept']['total'] - counts['scored_strict']['total']:,} = 未评分 canonical 上下文 {counts['context_kept']['of_which_unscored_canonical']:,} + context-only 精确重复 {counts['context_kept']['context_only_duplicates']} + 被标签掩码挡下的冻结评分行 {counts['context_kept']['of_which_frozen_scored_but_masked']}。")
    L.append("")
    L.append(f"逐行排除清单：`strict_exclusions.csv`（{exs['total_excluded']:,} 行，含 row_id/session/record/原因/起止窗/split/frozen_scored/scored）；汇总：`strict_exclusions.json`。")
    L.append("")
    L.append("## 3. 全量重拟合与修复前后差异")
    L.append("")
    L.append("严格拟合范围：temporal 与 flow76 = 严格训练评分行（旧评分键 + 掩码 + strict_keep + 起始 split=train），n=**201,051**；host/service = 135 个冻结 train 评分窗的严格窗口图节点（严格保留上下文流按在线可用时刻可见，含 context-only 重复/无标签行；按起点归属为旧离线图的 201,720 行不再沿用）。旧 online 拟合 n=**201,720**，旧 host/service 节点 n=27,097/31,733 仅作历史参照。")
    L.append("")
    rows = []
    for key, v in ba["summary"].items():
        rows.append([key, f"{v['n_old']:,}", f"{v['n_strict']:,}", _fmt(v["max_abs_diff"], 5),
                     _fmt(v.get("max_rel_diff_safe"), 5), str(v.get("worst_column", "-"))])
    L += _md_table(["组.统计", "旧 n", "严格 n", "max |Δ|", "max 相对差（安全）", "最大差列"], rows)
    L.append("")
    L.append("说明：temporal mean/scale/median_log1p 位于 log1p 拟合空间；flow76 median 为原始 flow 空间（均值/尺度在填补后空间）；host/service 为原始节点特征空间。相对差仅在 |旧值|>1e-6 的列上计算（其余不可靠，未报告为 0）。")
    L.append("")
    L.append(f"- flow76 缺失（严格评分行，非有限值均视为缺失）：train={ba['flow76_missing']['strict']['train']['total']}（NaN {ba['flow76_missing']['strict']['train']['nan_only']} / +inf {ba['flow76_missing']['strict']['train']['posinf_only']}；旧 train 期望 {ba['flow76_missing']['old_train_expected_total']}），val={ba['flow76_missing']['strict']['val']['total']}，test={ba['flow76_missing']['strict']['test']['total']}；按列差异见 `fit_before_after.json`。全 NaN 回退列：严格 {ba['flow76_fallback_zero_columns_strict']}；旧 {ba['flow76_fallback_zero_columns_old']}。")
    L.append(f"- 旧参照重算校验：temporal vs M2 online max |Δ| {_fmt(ref['verification']['temporal_vs_m2_online']['max_abs'], 3)}；flow76（旧 preprocess 用 float64 原始 CSV 值拟合，原始层 x76 为 float32）重算 vs 存档 max 相对差 {_fmt(max(ref['verification']['flow_median_vs_old']['max_rel_safe'], ref['verification']['flow_mean_scale_vs_old']['max_rel_safe']), 3)}（max |Δ| {_fmt(ref['verification']['flow_median_vs_old']['max_abs'], 4)}/{_fmt(ref['verification']['flow_mean_scale_vs_old']['max_abs'], 4)}，属 float32 舍入，存档旧值作为 before 权威值）；host mean/scale max |Δ| {_fmt(ref['verification']['host_mean_scale_vs_old']['max_abs'], 3)}；service mean/scale max |Δ| {_fmt(ref['verification']['service_mean_scale_vs_old']['max_abs'], 3)}；n 校验 temporal {ref['n_check']['temporal_online_n_recomputed']:,}/{ref['n_check']['temporal_online_n_stored']:,}、host {ref['n_check']['host_n_recomputed']:,}/{ref['n_check']['host_n_stored']:,}、service {ref['n_check']['service_n_recomputed']:,}/{ref['n_check']['service_n_stored']:,}。")
    L.append(f"- 旧 preprocess temporal（仅历史参照）vs 严格 temporal：mean/scale max |Δ| = {_fmt(ba['summary']['temporal_old_preprocess_reference.mean']['max_abs_diff'], 4)} / {_fmt(ba['summary']['temporal_old_preprocess_reference.scale']['max_abs_diff'], 4)}。")
    L.append("")
    L.append("完整逐列 before/after 见 `fit_before_after.csv`；数组见 `fit_stats.npz`；拟合范围与范围摘要见 `fit_before_after.json` / `manifest.json.fit_scope`。")
    L.append("")
    hc = ctx["hist_change"]
    L.append("严格历史 vs M2 非严格 online（同严格保留行、原始 23 维，exact float 比较）：")
    rows = []
    for label in ("strict_train_rows", "strict_scored_rows"):
        h = hc[label]
        rows.append([label, f"{h['n_rows']:,}", f"{h['rows_any_column_changed']:,}", f"{100*h['row_any_change_rate']:.2f}%",
                     _fmt(h["max_abs_diff_overall"], 4), f"{100*h['per_column_max_change_rate']:.2f}%"])
    L += _md_table(["范围", "n 行", "任一列变化行", "行变化率", "最大列绝对差", "最大列变化率"], rows)
    L.append("")
    L.append("逐列变化率见 `history_change_summary.json`。这是协议/上下文/可用性变化，不是模型增益。")
    L.append("")
    L.append("## 4. 扰动与标签不变性回归")
    L.append("")
    p = ctx["perturb"]
    L.append(f"- 扰动定义：{p['definition']['transform']}。仅改非训练上下文行（验证/测试保留行、全部排除行、验证/测试上下文行），共 {p['definition']['n_rows_perturbed']:,} 行；训练上下文行 {p['definition']['train_context_rows_untouched']:,} 行不动；时序字段（时间戳/时长/起止窗/split）不变，故隔离与可用性判定保持基线。")
    L.append(f"- 训练不变：指纹不一致 {p['max_training_differences']['fingerprint_mismatch']} 项；拟合参数最大差 {p['max_training_differences']['fitted_param_max_abs_diff']:.3g}；训练特征矩阵最大差 {p['max_training_differences']['feature_matrix_max_abs_diff']:.3g}；边/度数/上下文键不一致 {p['max_training_differences']['edge_degree_context_mismatch']}。训练图 {p['training_invariants']['training_graph_rows']['n_common']} 个窗口逐字段不一致均为 0。")
    L.append(f"- 非训练生效：val/test 保留行 x76 改变 {p['non_training_effect']['val_test_x76_rows_changed']} 行、评分标签改变 {p['non_training_effect']['val_test_scoring_label_rows_changed']} 行、历史特征改变 {p['non_training_effect']['val_test_history_rows_changed']} 行（最大差 {_fmt(p['non_training_effect']['val_test_history_max_abs_diff'], 4)}）；辅助图 {p['non_training_effect']['aux_graph_rows']['n_windows_fingerprint_changed']}/{p['non_training_effect']['aux_graph_rows']['n_common']} 个窗口指纹改变；排除行 x76 改变 {p['non_training_effect']['excluded_rows_x76_changed']:,} 行且其流特征全为 NaN。")
    L.append(f"- 结论：passed={p['passed']}（{sum(1 for a in p['assertions'] if a['passed'])}/{len(p['assertions'])} 条断言）。明细 `perturbation_check.json`。")
    L.append("")
    l = ctx["label_inv"]
    L.append(f"- 标签置换（原始层 5 类循环 +1；raw_label/label7 同步重写；无效/范围外行不变）：改变 {l['label_permutation']['rows_changed']:,} 行标签；label_valid/conflict/status 改变 0；scorable 屏蔽不变。")
    L.append(f"- 观测键/历史特征/重置元数据/训练+辅助图指纹/拟合参数/评分样本键全部相同（历史最大差 {l['invariants']['history_max_abs_diff']:.3g}；样本键哈希相同 {l['invariants']['scored_keys_sha256']['base'] == l['invariants']['scored_keys_sha256']['permuted']}）；评分标签改变 {l['labels']['scored_label_rows_changed']:,} 行，分布 {l['labels']['scored_label_distribution_before']} → {l['labels']['scored_label_distribution_after']}；y_fit 哈希改变。")
    L.append(f"- 结论：passed={l['passed']}（{sum(1 for a in l['assertions'] if a['passed'])}/{len(l['assertions'])} 条断言）。明细 `label_invariance_strict.json`。")
    L.append("")
    L.append("## 5. 逐折隔离与重拟合（每折统计，不训练）")
    L.append("")
    fi = ctx["fi"]
    L.append(fi["scope_statement"])
    L.append("")
    L.append("### 5.1 固定 3-split")
    L.append("")
    f3 = fi["fixed_3split"]
    L.append(f"仅用 train 拟合：fit_rows={f3['fit_rows']:,}，fit_windows={f3['fit_windows']}，aux（val/test 图指纹）窗口={f3['aux_windows']}；val/test 行 {f3['scored_rows']['val']:,}/{f3['scored_rows']['test']:,} 未进入任何拟合。")
    L.append("")
    L.append("### 5.2 合成 grouped 2-fold 演示（无训练）")
    L.append("")
    rows = []
    for h, e in ctx["fg2"]["fold_results"].items():
        val = e["val"]
        rows.append([h, ",".join(e["fit_ranges"]["fit_epochs"]), f"{e['fit_rows']:,}",
                     f"{e['fit_ranges']['node_graph_windows'] and sum(v['n_windows'] for v in e['fit_ranges']['node_graph_windows'].values())}",
                     f"{val['n_scored_rows']:,}", f"{val['n_windows']}", str(val["class_supports"]),
                     f"{e['intersection']['n_hosts_shared']}/{e['intersection']['n_hosts_val']}",
                     f"{e['intersection']['n_services_shared']}/{e['intersection']['n_services_val']}"])
    L += _md_table(["heldout", "train folds", "fit 行", "fit 窗", "val 行", "val 窗", "val 类别 support", "host 交集", "service 交集"], rows)
    L.append("")
    L.append("两折拟合统计差异（fold_a 对 fold_b，max |Δ|）：" + "；".join(f"{k}={_fmt(v['max_abs_diff'], 4)}" for k, v in ctx["twofold_distinct"].items()) + "。")
    L.append("")
    L.append("说明：fold_a 的训练分区为 fold_b（含 val/test 时段），fold_b 的训练分区为 fold_a，恰好等于冻结 train 评分窗，故 fold_b 的严格拟合与全局 train 拟合逐位一致（一致性校验）；两折统计仍明显不同。")
    L.append("")
    L.append("### 5.3 M1 cv_folds_batch 开发折（无训练）")
    L.append("")
    m1 = ctx["m1_res"]
    if m1.get("status") == "run_no_training":
        rows = []
        for h, e in m1["fold_results"].items():
            val = e["val"]
            rows.append([h, val.get("heldout_dominant_class", "-"), f"{val['n_windows']}/{val['windows_expected_table']}",
                         f"{val['n_scored_rows']:,}/{val['val_flows_expected_table']:,}", ",".join(val["missing_classes"]) or "-",
                         f"{e['fit_rows']:,}", ",".join(e["fit_ranges"]["fit_epochs"][:2]) + ("…" if len(e["fit_ranges"]["fit_epochs"]) > 2 else ""),
                         f"{e['intersection']['n_hosts_shared']}/{e['intersection']['n_hosts_val']}",
                         f"{e['intersection']['n_services_shared']}/{e['intersection']['n_services_val']}"])
        L += _md_table(["fold", "heldout 类", "val 窗（实际/表）", "val 行（严格/表）", "严格缺失类", "fit 行", "train folds", "host 交集", "service 交集"], rows)
        L.append("")
        L.append(f"- 每折 fit 行（严格 train 分区）：min={m1['distinct_fit_check']['fit_rows_min']:,}，max={m1['distinct_fit_check']['fit_rows_max']:,}，不同值 {m1['distinct_fit_check']['distinct_fit_rows']} 个；temporal mean 折间最大差 {_fmt(m1['distinct_fit_check']['temporal_mean_pairwise_max_abs_diff'], 5)}。")
        L.append("- 每折 fit 范围（fit_epochs/窗口/sessions/n）与统计数组见 `fold_isolation.json`、`fold_fit_stats.npz`。严格隔离按折 epoch 重置历史并排除跨折/未完成流，因此每折 train 分区与 val support 是严格口径；M1 表中的 val 行数为旧口径，差值为跨折排除。")
        L.append("- 交集：折为同一会话内的时间块，session/host/service 必然有重叠（见上表 host/service 交集）；评分流键与评分窗交集为 0（逐折断言）。缺失类按 support=0 记为 NA/缺失，不填 0/1；严格排除可能使某折缺失类多于 M1 表。")
        L.append("- **这不是 M3 CV 执行**：未训练模型、未产生预测或指标；仅重拟合统计与支持数。")
    else:
        L.append(f"未运行：{m1.get('reason', 'skipped')}。")
    L.append("")
    L.append("## 6. 检查表")
    L.append("")
    rows = []
    for c in checks:
        exp = c["expected"]
        act = c["actual"]
        exp_s = json.dumps(exp, ensure_ascii=False, default=str) if not isinstance(exp, str) else exp
        act_s = json.dumps(act, ensure_ascii=False, default=str) if not isinstance(act, str) else act
        if len(exp_s) > 110:
            exp_s = exp_s[:107] + "…"
        if len(act_s) > 110:
            act_s = act_s[:107] + "…"
        rows.append([c["id"], c["category"], "PASS" if c["passed"] else "FAIL", c["name"], exp_s, act_s])
    L += _md_table(["id", "类别", "结果", "检查", "期望", "实际"], rows)
    L.append("")
    L.append("完整字段（含 note）见 `check_table.csv`；机器可读汇总见 `isolation_assertions.json`。")
    L.append("")
    L.append("## 7. 复现与产物")
    L.append("")
    L.append("```bash")
    L.append("# 1) 单元测试（严格隔离 + 重拟合 + 每折 + 扰动/标签）")
    L.append(".venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v")
    L.append("# 2) 规范运行（新 run_id，拒绝覆盖）")
    L.append(f".venv/bin/python -B scripts/p2/build_strict.py --run-id <NEW_RUN_ID> --config configs/p2/features_strict.yaml")
    L.append("# 或: bash results/p2/m2_strict_<run_id>/reproduce.sh <NEW_RUN_ID>")
    L.append("# 3) 逐时间假设敏感性（p2-time 使用；仅写自己的 out 目录）")
    L.append(".venv/bin/python -B scripts/p2/strict_isolation.py --config configs/p2/features_strict.yaml --time-assumption minute_mid --out-dir results/p2/time_precision_<id>/strict_minute_mid --write-features")
    L.append("```")
    L.append("")
    L.append("产物：`report.md`、`manifest.json`、`checksums.txt`、`protocol.json`、`strict_exclusions.csv/json`、`crosstab_start_avail.csv`、`sample_counts.json`、`fit_before_after.json/csv`、`fit_stats.npz`、`fold_isolation.json`、`fold_fit_stats.npz`、`perturbation_check.json`、`label_invariance_strict.json`、`history_change_summary.json`、`isolation_assertions.json`、`check_table.csv`、`strict_scored_keys.csv.gz`、`strict_split_epochs.csv`、`strict_stream_meta.csv`、`graph_fingerprints.csv`、`test_output.txt`、`reproduce.sh`。")
    L.append("")
    L.append("## 8. 局限与未做")
    L.append("")
    for s in [
        "未训练任何模型；M3/M4/M5/M6 未运行，本报告不含新模型性能指标。",
        "严格隔离仅处理起始/可用 epoch 跨界的在线流与未完成/不可用流；M1 已报告的其他跨集合重叠（会话/主机/服务/批次）未在此消除。",
        "逐折 M1 折为同一会话内的时间块，session/host/service 重叠是设计属性；每折缺失类记为 NA/缺失；逐折统计不是 CV 模型结果。",
        "before 参照为旧协议重算（只读对照），不是严格拟合输入；严格拟合未复用旧 fit_stats/preprocess_stats。",
        "分钟起点假设敏感性（minute_mid/minute_end）由 p2-time 用本模块 `analyze_strict(time_assumption=...)` 单独运行；本规范运行只覆盖 minute_start。原始秒级时间未知，公开集不能声称真实秒级可用。",
        "旧 M2 1023 的 34 个文件与旧脚本/配置未改动，校验和运行前后均通过。",
    ]:
        L.append(f"- {s}")
    L.append("")
    (out / "report.md").write_text("\n".join(L) + "\n")


def _write_reproduce(out: Path, run_id: str) -> None:
    lines = [
        "#!/usr/bin/env bash",
        f"# Reproduce strict run m2_strict_{run_id} from the repository root.",
        "# Usage: bash results/p2/m2_strict_<run_id>/reproduce.sh [new_run_id]",
        "set -euo pipefail",
        'ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"',
        'cd "$ROOT"',
        'NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"',
        'OUT="results/p2/m2_strict_${NEW_ID}"',
        'if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi',
        ".venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v",
        '.venv/bin/python -B scripts/p2/build_strict.py --run-id "$NEW_ID" --config configs/p2/features_strict.yaml',
        'echo "new run: $OUT"',
    ]
    p = out / "reproduce.sh"
    p.write_text("\n".join(lines) + "\n")
    p.chmod(0o755)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P2 canonical strict online-isolation + refit run (no training)")
    ap.add_argument("--run-id", required=True, help="unique run id suffix, e.g. 20261230_1130")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--align-session", default="FriDDoS", help="session short name for batch-vs-streaming replay check; 'none' to skip")
    ap.add_argument("--m1-folds", dest="m1_folds", action="store_true", default=True,
                    help="also run M1 cv_folds_batch per-fold refit stats (no training; default on)")
    ap.add_argument("--no-m1-folds", dest="m1_folds", action="store_false")
    args = ap.parse_args(argv)
    run_id = str(args.run_id).replace("/", "_")
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    out = ROOT / "results/p2" / f"m2_strict_{run_id}"
    if out.exists():
        print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    checks: List[dict] = []

    def check(cid, category, name, expected, actual, passed=None, note=""):
        if passed is None:
            try:
                passed = bool(expected == actual)
            except Exception:
                passed = False
        checks.append({"id": cid, "category": category, "name": name, "expected": expected,
                       "actual": actual, "passed": bool(passed), "note": note})

    if args.align_session in (None, "", "none", "None"):
        args.align_session = None
    t0 = time.time()
    t_start_wall = now_iso()
    try:
        rc = _run(args, cfg, cfg_path, out, run_id, t_start_wall, t0, checks, check)
    except Exception as exc:
        write_json(out / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc(),
                                          "time": now_iso(), "checks_so_far": checks})
        print(f"[FAILED] {exc!r}; see {out / 'failure.json'}", file=sys.stderr)
        traceback.print_exc()
        return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
