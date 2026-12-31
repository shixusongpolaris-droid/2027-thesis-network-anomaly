#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 130 — pre-training input binding and random-state revision preflight.

Run from the repository root:
    PYTHONPATH=. .venv/bin/python -B scripts/p2/sequence_130_preflight.py \
        --out-dir results/p2/sequence_130_<timestamp>

This entry performs read-only checks only.  It never instantiates an optimizer,
never updates weights, never trains a model and never writes a checkpoint.
The real-input forward sample runs in eval/no-grad mode.  The synthetic backward
probe uses fixed initial weights and restores the post-base RNG state before
each controlled comparison; it does not call optimizer.step().
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import g1_sequence as gs  # noqa: E402
from scripts.p2 import g3_122d as g122  # noqa: E402
from scripts.p2 import host_sequence as hs  # noqa: E402
from scripts.p2 import m3_models as trainer  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402
from scripts.p2 import sequence_130 as s130  # noqa: E402
from scripts.p2 import synthetic_graph as sg  # noqa: E402

GRID = Path("results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv")
PAIRS = Path("results/p2/m4b_nograph_120b_20261231_1045/temporal/host_window_pairs.csv")
FOLDS = Path("configs/p2/m3_folds.csv")
OOF = Path("results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz")
PREPARED = Path("results/p2/m3_20261230_1400/prepared")
REFERENCE = Path("results/audit_128/reference.json")
EXPECTED = Path("results/audit_129/expected.json")
EXPECTED_PY = Path("results/audit_129/expected.py")
AUDIT129_CHECKSUMS = Path("results/audit_129/checksums.txt")
BOUND = Path("results/p2/g3_122d/bound.json")
FREEZE = Path("results/p2/g3_122d/freeze.json")
PRIOR_129 = Path("results/p2/sequence_129_20270101_0025")
HISTORY_NPY = PRIOR_129 / "history_counts.npy"
SORTED_NPY = PRIOR_129 / "history_sorted_counts.npy"
OOF_MAP_NPY = PRIOR_129 / "oof_to_history.npy"
TARGET_ROWS = PRIOR_129 / "target_rows.csv"

FROZEN_FILES = [
    "configs/p2/architecture.yaml",
    "configs/p2/g3_122d.yaml",
    "configs/p2/m4b_protocol.yaml",
    "scripts/p2/g3_122d.py",
    "scripts/p2/m4b_train_adapter.py",
    "scripts/p2/m4b_no_service_arch.py",
    "scripts/p2/m4b_arch.py",
    "scripts/p2/m4b_nograph_arch.py",
    "scripts/p2/m3_train.py",
    "scripts/p2/m3_models.py",
    "scripts/p2/m3_features.py",
    "scripts/p2/models.py",
    "results/p2/g3_122d/bound.json",
]

OWN_FILES = [
    "scripts/p2/sequence_130.py",
    "scripts/p2/sequence_130_preflight.py",
    "tests/p2/test_sequence_130.py",
    "tests/p2/test_sequence_130_rejection.py",
    "scripts/p2/g1_sequence.py",
    "scripts/p2/host_sequence.py",
    "scripts/p2/sequence_preflight.py",
    "configs/p2/architecture.yaml",
    "configs/p2/g3_122d.yaml",
    "configs/p2/m4b_protocol.yaml",
    "configs/p2/m3_folds.csv",
    "scripts/p2/g3_122d.py",
    "scripts/p2/m4b_train_adapter.py",
    "scripts/p2/m4b_no_service_arch.py",
    "scripts/p2/m4b_arch.py",
    "scripts/p2/m4b_nograph_arch.py",
    "scripts/p2/m3_train.py",
    "scripts/p2/m3_models.py",
    "scripts/p2/m3_features.py",
    "scripts/p2/models.py",
    "results/p2/g3_122d/bound.json",
    "results/p2/g3_122d/freeze.json",
    "results/audit_129/expected.json",
    "results/audit_128/reference.json",
]

LEGACY_TESTS = [
    "tests/p2/test_host_sequence.py",
    "tests/p2/test_g1_sequence.py",
]
NEW_TESTS = ["tests/p2/test_sequence_130.py"]

REQUIRED_CHECKS = [
    "inputs.pinned_files",
    "inputs.reference_inputs",
    "inputs.frozen_hashes",
    "inputs.129_prior_hashes",
    "inputs.0025_arrays",
    "source.grid_pairs_validation",
    "source.replay_0025",
    "source.target_rows_alignment",
    "source.host_order",
    "source.first_rows",
    "source.shuffle_recovery",
    "oof.window_groups",
    "views.fold_a.bound",
    "views.fold_a.fit",
    "views.fold_a.val",
    "views.fold_b.bound",
    "views.fold_b.fit",
    "views.fold_b.val",
    "views.unique_windows",
    "views.totals",
    "model.reference_rng",
    "model.arm_rng",
    "model.params",
    "model.initial_identity",
    "model.synthetic_output.T",
    "model.synthetic_output.S",
    "model.synthetic_output.U",
    "model.order_control",
    "model.no_incoming",
    "model.zero_history_eval",
    "model.rng_advances",
    "model.zero_history_train.T",
    "model.zero_history_train.S",
    "model.zero_history_train.U",
    "model.gradients.T",
    "model.gradients.S",
    "model.gradients.U",
    "model.repeat_gradients.T",
    "model.repeat_gradients.S",
    "model.repeat_gradients.U",
    "model.graph_calls.T",
    "model.graph_calls.S",
    "model.graph_calls.U",
    "forward.fold_a.output",
    "forward.fold_b.output",
    "faults.case.supervised_mask",
    "faults.case.context_host_swap",
    "faults.case.history_count",
    "faults.case.forward_order",
    "faults.all_detected",
    "faults.legal_shuffle",
    "history.raw_unchanged",
    "tests.unit",
]


class MeasuredCheckError(RuntimeError):
    def __init__(self, failed: Sequence[str]):
        self.failed_checks = list(failed)
        super().__init__("measured checks failed: " + ", ".join(self.failed_checks))


class CheckBook:
    """Every measured condition is recorded and actively asserted."""

    def __init__(self) -> None:
        self.items: List[Dict[str, Any]] = []
        self._by_name: Dict[str, Dict[str, Any]] = {}

    def record(self, name: str, ok: Any, detail: Any = None) -> bool:
        if name in self._by_name:
            raise RuntimeError(f"duplicate measured check name: {name}")
        entry = {"name": name, "passed": bool(ok), "detail": detail}
        self.items.append(entry)
        self._by_name[name] = entry
        return entry["passed"]

    def require(self, name: str, ok: Any, detail: Any = None) -> None:
        val = self.record(name, ok, detail)
        if not val:
            raise MeasuredCheckError([name])

    def force_false(self, name: str, detail: Any = None) -> None:
        if name not in self._by_name:
            raise RuntimeError(f"unknown measured check for simulated failure: {name}")
        self._by_name[name]["passed"] = False
        self._by_name[name]["detail"] = detail

    def false_names(self) -> List[str]:
        return [e["name"] for e in self.items if not e["passed"]]

    def false_details(self) -> List[Dict[str, Any]]:
        return [e for e in self.items if not e["passed"]]

    def assert_all(self, required: Optional[Sequence[str]] = None) -> None:
        failed = self.false_names()
        if required is not None:
            missing = [n for n in required if n not in self._by_name]
            if missing:
                raise MeasuredCheckError(missing)
        if failed:
            raise MeasuredCheckError(failed)

    def payload(self, required: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        return {"count": len(self.items), "all_passed": all(e["passed"] for e in self.items),
                "required": list(required or []), "false": self.false_names(),
                "checks": self.items}


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return s130.sha256_file(path)


def to_numpy(x: Any) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def git_state() -> Dict[str, Any]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                          capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], cwd=str(ROOT),
                            capture_output=True, text=True).stdout.splitlines()
    return {"head": head, "status_short": status}


def prior_failed_attempts(out: Path) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    for d in sorted((ROOT / "results/p2").glob("sequence_130_*")):
        if d.resolve() == out.resolve():
            continue
        fp = d / "failure.json"
        if not fp.is_file():
            continue
        try:
            f = read_json(fp)
        except Exception:
            f = {}
        found.append({"path": str(d.relative_to(ROOT)), "stage": f.get("stage"),
                      "error_type": f.get("error_type", f.get("error")),
                      "failed_checks": f.get("failed_checks", []),
                      "training_runs": f.get("training_runs", 0)})
    return found


def _check_file_hash(path: Path, expected: str) -> Dict[str, Any]:
    actual = sha(ROOT / path)
    return {"path": str(path), "expected": expected, "actual": actual, "ok": actual == expected}


def validate_inputs(checks: CheckBook, log) -> Dict[str, Any]:
    """Verify pinned input hashes before reading any reference payload."""
    pinned = {
        REFERENCE: s130.EXPECTED_REFERENCE_JSON_SHA256,
        AUDIT129_CHECKSUMS: s130.EXPECTED_AUDIT129_CHECKSUMS_SHA256,
        EXPECTED: s130.EXPECTED_AUDIT129_JSON_SHA256,
        EXPECTED_PY: s130.EXPECTED_AUDIT129_EXPECTED_PY_SHA256,
        BOUND: s130.EXPECTED_BOUND_SHA256,
        FREEZE: s130.EXPECTED_FREEZE_JSON_SHA256,
    }
    pin_rows = {str(p): _check_file_hash(p, want) for p, want in pinned.items()}
    checks.require("inputs.pinned_files", all(v["ok"] for v in pin_rows.values()), pin_rows)

    # Audit-129 checksum index must actually list the independent reference files.
    audit_lines = {}
    for line in (ROOT / AUDIT129_CHECKSUMS).read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            audit_lines[parts[1].strip()] = parts[0].strip()
    audit_index_ok = (audit_lines.get("expected.json") == s130.EXPECTED_AUDIT129_JSON_SHA256
                      and audit_lines.get("expected.py") == s130.EXPECTED_AUDIT129_EXPECTED_PY_SHA256)
    checks.require("inputs.audit129_index", audit_index_ok,
                   {"expected.json": audit_lines.get("expected.json"),
                    "expected.py": audit_lines.get("expected.py")})

    reference = read_json(ROOT / REFERENCE)
    freeze = read_json(ROOT / FREEZE)
    expected = read_json(ROOT / EXPECTED)
    bound = read_json(ROOT / BOUND)
    checks.require("inputs.reference_meta",
                   isinstance(reference.get("inputs"), Mapping) and len(reference["inputs"]) == 8,
                   {"n_inputs": len(reference.get("inputs", {}))})
    inputs = {p: _check_file_hash(Path(p), want) for p, want in reference["inputs"].items()}
    checks.require("inputs.reference_inputs", all(v["ok"] for v in inputs.values()) and len(inputs) == 8,
                   inputs)

    frozen_rows = {}
    for p in FROZEN_FILES:
        want = freeze.get("hashes", {}).get(p)
        actual = sha(ROOT / p)
        frozen_rows[p] = {"expected": want, "actual": actual, "ok": bool(want is not None and actual == want)}
    checks.require("inputs.frozen_hashes", all(v["ok"] for v in frozen_rows.values()),
                   {"architecture_yaml_sha256": frozen_rows["configs/p2/architecture.yaml"]["actual"],
                    "files": frozen_rows})
    checks.require("inputs.architecture_unchanged",
                   frozen_rows["configs/p2/architecture.yaml"]["actual"]
                   == "52fcb74052077a3a16b87e8f54565bb29506ef4d123d593e157c2594a0d3a15a",
                   {"architecture_yaml_sha256": frozen_rows["configs/p2/architecture.yaml"]["actual"]})
    checks.require("inputs.freeze_bound_relation",
                   freeze.get("hashes", {}).get("results/p2/g3_122d/bound.json")
                   == s130.EXPECTED_BOUND_SHA256,
                   {"bound_in_freeze": freeze.get("hashes", {}).get("results/p2/g3_122d/bound.json")})

    # Original 129 code/test files must be byte-identical to the accepted 0025 manifest.
    prior_manifest = read_json(PRIOR_129 / "manifest.json")
    prior_code = {}
    for p, want in prior_manifest.get("code", {}).items():
        actual = sha(ROOT / p)
        prior_code[p] = {"expected": want, "actual": actual, "ok": actual == want}
    checks.require("inputs.129_prior_hashes", all(v["ok"] for v in prior_code.values()),
                   {"prior_manifest_sha256": sha(PRIOR_129 / "manifest.json"), "files": prior_code})

    # Reused 0025 history evidence: counts, sorted counts and OOF mapping.
    raw, counts_sha = s130.validate_history_values(
        np.load(ROOT / HISTORY_NPY, allow_pickle=False), reference["counts_sha256"], 28932,
        window_key=None)
    sorted_raw, sorted_sha = s130.validate_history_values(
        np.load(ROOT / SORTED_NPY, allow_pickle=False), reference["sorted_sha256"], 28932)
    mapping = np.load(ROOT / OOF_MAP_NPY, allow_pickle=False)
    mapping_sha = s130.sha256_int32(mapping)
    checks.require("inputs.0025_arrays",
                   raw.shape == (28932, 60) and counts_sha == reference["counts_sha256"]
                   and sorted_sha == reference["sorted_sha256"]
                   and mapping_sha == reference["oof_to_history_sha256"]
                   and mapping.shape == (704192,),
                   {"counts_sha256": counts_sha, "sorted_sha256": sorted_sha,
                    "oof_to_history_sha256": mapping_sha,
                    "counts_shape": list(raw.shape), "mapping_shape": list(mapping.shape),
                    "files": {p.name: sha(p) for p in (HISTORY_NPY, SORTED_NPY, OOF_MAP_NPY, TARGET_ROWS)}})
    target_rows = pd.read_csv(ROOT / TARGET_ROWS)
    checks.require("inputs.torch_version",
                   str(torch.__version__) == str(expected.get("torch_version")),
                   {"expected": expected.get("torch_version"), "actual": torch.__version__})
    checks.require("inputs.expected_meta",
                   len(expected.get("windows", {})) == 301
                   and int(sum(v["hosts"] for v in expected["windows"].values())) == 28932
                   and int(sum(v["nodes"] for v in expected["windows"].values())) == 837374
                   and int(sum(v["supervised"] for v in expected["windows"].values())) == 704192
                   and expected.get("post_base_cpu_rng_sha256_seed42")
                   == s130.EXPECTED_POST_BASE_CPU_RNG_SHA256_SEED42,
                   {"windows": len(expected.get("windows", {})),
                    "rng_reference": expected.get("post_base_cpu_rng_sha256_seed42")})

    input_validation = {
        "pinned_files": pin_rows,
        "audit129_index": {"expected.json": audit_lines.get("expected.json"),
                           "expected.py": audit_lines.get("expected.py"),
                           "index_sha256": sha(AUDIT129_CHECKSUMS)},
        "reference": {"path": str(REFERENCE), "sha256": sha(REFERENCE),
                      "inputs": inputs, "all_input_hashes_ok": all(v["ok"] for v in inputs.values())},
        "freeze": {"path": str(FREEZE), "sha256": sha(FREEZE), "files": frozen_rows},
        "expected": {"path": str(EXPECTED), "sha256": sha(EXPECTED),
                     "windows": len(expected["windows"])},
        "bound": {"path": str(BOUND), "sha256": sha(BOUND),
                  "architecture": bound.get("architecture"),
                  "input_digests": bound.get("input_digests")},
        "prior_129_code": prior_code,
        "prior_129_manifest_sha256": sha(PRIOR_129 / "manifest.json"),
        "history_0025": {"counts_sha256": counts_sha, "sorted_sha256": sorted_sha,
                         "oof_to_history_sha256": mapping_sha,
                         "npy_files": {p.name: sha(p) for p in (HISTORY_NPY, SORTED_NPY, OOF_MAP_NPY)},
                         "target_rows_sha256": sha(TARGET_ROWS)},
    }
    return {"reference": reference, "freeze": freeze, "expected": expected, "bound": bound,
            "raw": raw, "sorted_raw": sorted_raw, "mapping": mapping, "target_rows": target_rows,
            "input_validation": input_validation, "prior_manifest": prior_manifest}


def validate_source_alignment(raw: np.ndarray, expected: Mapping[str, Any],
                              pairs: pd.DataFrame, target_rows: pd.DataFrame,
                              grid: pd.DataFrame, folds: pd.DataFrame,
                              checks: CheckBook, log) -> Dict[str, Any]:
    windows = expected["windows"]
    log("validate grid/pairs and original replay")
    grid_info = hs.validate_grid(grid, folds)
    pair_info = hs.validate_pairs(grid, pairs)
    checks.require("source.grid_pairs_validation",
                   grid_info["rows"] == 1481 and pair_info["pair_rows"] == 111910
                   and pair_info["target_rows"] == 28932 and pair_info["target_n_obs"] == 837374,
                   {"grid": grid_info, "pairs": pair_info})
    rep = hs.replay_histories(grid, pairs)
    replay_ok = (np.array_equal(rep["raw"], raw)
                 and rep["raw"].shape == raw.shape
                 and len(rep["lookup"]) == 28932)
    checks.require("source.replay_0025", replay_ok,
                   {"raw_equal": bool(np.array_equal(rep["raw"], raw)),
                    "raw_sha256": s130.sha256_int32(rep["raw"]),
                    "lookup_rows": len(rep["lookup"])})

    log("validate stable host order, first_row and 0025 target_rows.csv")
    t = pairs[pairs["is_target"]].sort_values(
        ["segment_id", "seg_index", "host"], kind="mergesort").reset_index(drop=True)
    t["host_ordinal"] = t.groupby("window_key", sort=False).cumcount().astype(np.int64)
    t["history_row"] = t.index.astype(np.int64)
    cols = ["history_row", "segment_id", "seg_index", "window_key", "host_ordinal", "n_obs"]
    target_match = t[cols].equals(target_rows[cols])
    checks.require("source.target_rows_alignment", target_match,
                   {"rows": len(t), "columns": cols, "equal": bool(target_match)})

    host_ok = True
    first_ok = True
    n_windows = 0
    total_hosts = 0
    first_rows = []
    for w, grp in t.groupby("window_key", sort=False):
        e = windows.get(str(w))
        if e is None:
            host_ok = False
            break
        n_windows += 1
        total_hosts += len(grp)
        first_rows.append((int(e["first_row"]), len(grp)))
        if not (len(grp) == int(e["hosts"])
                and int(grp.index[0]) == int(e["first_row"])
                and int(grp.index[-1]) == int(e["first_row"]) + int(e["hosts"]) - 1
                and bool(grp["host"].is_monotonic_increasing)):
            host_ok = False
            first_ok = False
    first_rows.sort()
    cursor = 0
    for row, cnt in first_rows:
        if row != cursor:
            first_ok = False
        cursor += cnt
    if cursor != len(t):
        first_ok = False
    checks.require("source.host_order",
                   bool(host_ok and n_windows == 301 and total_hosts == 28932
                        and set(windows) == set(t["window_key"].astype(str))),
                   {"windows": n_windows, "hosts": total_hosts,
                    "sorted_within_window": bool(host_ok),
                    "host_strings_serialized": False})
    checks.require("source.first_rows", bool(first_ok),
                   {"first_row_contiguous": bool(first_ok), "rows": len(t),
                    "note": "every window row block starts at expected first_row"})

    log("legal source-row shuffle recovered by stable keys")
    gsh = grid.sample(frac=1.0, random_state=130).reset_index(drop=True)
    psh = pairs.sample(frac=1.0, random_state=131).reset_index(drop=True)
    rep_shuf = hs.replay_histories(gsh, psh)
    shuf_ok = (np.array_equal(rep_shuf["raw"], raw)
               and rep_shuf["lookup"] == rep["lookup"])
    checks.require("source.shuffle_recovery", shuf_ok,
                   {"grid_rows_shuffled": len(gsh), "pair_rows_shuffled": len(psh),
                    "raw_equal": bool(np.array_equal(rep_shuf["raw"], raw)),
                    "lookup_equal": bool(rep_shuf["lookup"] == rep["lookup"]),
                    "shuffled_counts_sha256": s130.sha256_int32(rep_shuf["raw"])})
    return {"grid": grid_info, "pairs": pair_info, "replay": rep,
            "target": t, "shuffled_raw": rep_shuf["raw"],
            "summary": {
                "grid": grid_info, "pairs": pair_info,
                "replay_matches_0025": bool(replay_ok),
                "target_rows_match": bool(target_match),
                "host_order": {"windows": n_windows, "hosts": total_hosts,
                               "sorted_within_window": bool(host_ok)},
                "first_rows_contiguous": bool(first_ok),
                "shuffle": {"grid_rows_shuffled": len(gsh), "pair_rows_shuffled": len(psh),
                            "raw_equal": bool(np.array_equal(rep_shuf["raw"], raw)),
                            "lookup_equal": bool(rep_shuf["lookup"] == rep["lookup"])},
            }}


def prepare_oof_expectations(man: pd.DataFrame, expected: Mapping[str, Any],
                             checks: CheckBook, log) -> Dict[str, Dict[str, Any]]:
    windows = expected["windows"]
    require = s130.require
    require(len(man) == 704192, "OOF row count")
    require(man["window_key"].nunique() == 301, "OOF window count")
    out: Dict[str, Dict[str, Any]] = {}
    for w, grp in man.groupby("window_key", sort=False):
        ws = str(w)
        g = grp.sort_values("node_index", kind="mergesort").reset_index(drop=True)
        node = g["node_index"].to_numpy(dtype=np.int64)
        require(len(node) == len(set(node.tolist())), f"duplicate OOF node_index in {ws}")
        folds = sorted(set(g["fold"].astype(str)))
        orders = sorted(set(g["target_order"].astype(int)))
        require(len(folds) == 1 and len(orders) == 1, f"OOF fold/order inconsistent in {ws}")
        keys = list(zip(g["session"].astype(str), g["record"].astype(int)))
        out[ws] = {
            "node_index": node,
            "keys_sha256": s130.keys_digest(keys),
            "labels_sha256": s130.sha256_int64(g["y"].to_numpy(dtype=np.int64)),
            "fold": folds[0], "target_order": int(orders[0]), "rows": len(g),
        }
    require(set(out) == set(windows), "OOF windows differ from expected windows")
    require(sum(v["rows"] for v in out.values()) == 704192, "OOF rows sum")
    require(sum(int(windows[w]["supervised"]) for w in out) == 704192, "expected supervised sum")
    checks.require("oof.window_groups",
                   all(v["fold"] in ("fold_a", "fold_b") for v in out.values())
                   and sorted(out) == sorted(windows),
                   {"windows": len(out), "rows": sum(v["rows"] for v in out.values()),
                    "fold_counts": man.groupby("fold").size().astype(int).to_dict()})
    return out


def context_host_pair(view: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
    """Find two context flows attached to different source host nodes."""
    e = view["edge_index_dict"][("flow", "to", "host")]
    n = int(view["x_dict"]["flow"].shape[0])
    src = e[1, :n].detach().cpu().numpy().astype(np.int64)
    sup = np.asarray(to_numpy(view["supervised"]), dtype=bool)
    ctx = np.flatnonzero(~sup)
    for a in range(len(ctx)):
        i = int(ctx[a])
        for b in range(a + 1, len(ctx)):
            j = int(ctx[b])
            if int(src[i]) != int(src[j]):
                return i, j
    return None


def process_fold_views(fold: str, data: Mapping[str, Any], raw: np.ndarray,
                       expected: Mapping[str, Any], bound: Mapping[str, Any],
                       oof_exp: Mapping[str, Mapping[str, Any]],
                       checks: CheckBook, log) -> Dict[str, Any]:
    log(f"build verified views for {fold} through 122D G1 view factory")
    v = adapter.build_verified_views(g122.VIEW, data, fold, bound)
    detail = bound["detail"][fold]
    bound_ok = (bool(v.get("passed")) and v["combined_digest"] == bound["input_digests"][fold]
                and v["fit_digest"] == detail["fit_digest"]
                and v["val_digest"] == detail["val_digest"])
    checks.require(f"views.{fold}.bound", bound_ok,
                   {"built_from": v.get("built_from"), "combined_digest": v["combined_digest"],
                    "fit_digest": v["fit_digest"], "val_digest": v["val_digest"],
                    "n_fit": len(v["views_fit"]), "n_val": len(v["views_val"])})

    fold_windows = set()
    rows: List[Dict[str, Any]] = []
    split_summaries: Dict[str, Any] = {}
    selected: List[s130.WindowBinding] = []
    order_val: Optional[s130.ForwardOrder] = None
    all_bindings: Dict[str, List[s130.WindowBinding]] = {}
    for split in ("fit", "val"):
        views = v["views_" + split]
        exp_windows = list(detail[f"windows_{split}"])
        exp_orders = [int(x) for x in detail[f"target_orders_{split}"]]
        exp_components = list(detail[f"components_{split}"])
        if not (len(views) == len(exp_windows) == len(exp_orders) == len(exp_components)):
            raise RuntimeError(f"{fold}/{split} view list lengths differ from bound")
        order = s130.ForwardOrder(fold, split, tuple(exp_orders), tuple(exp_windows))
        order.check_meta()
        items = trainer._prepare_items(views, "gat")
        if [str(it["window_key"]) for it in items] != exp_windows:
            raise RuntimeError(f"{fold}/{split} actual item window order differs from bound")
        oof_fold_expected = fold if split == "val" else ("fold_b" if fold == "fold_a" else "fold_a")
        bindings: List[s130.WindowBinding] = []
        for i, (view, item) in enumerate(zip(views, items)):
            w = str(view["window_key"])
            if w != exp_windows[i]:
                raise s130.InputBindingError("window_key", "view window order differs from bound",
                                             window_key=w)
            e = expected["windows"][w]
            oe = oof_exp[w]
            if oe["fold"] != oof_fold_expected or oe["target_order"] != int(exp_orders[i]):
                raise s130.InputBindingError("supervision_keys",
                                             "OOF group fold/target_order differs from actual view",
                                             window_key=w,
                                             detail={"oof_fold": oe["fold"],
                                                     "expected_oof_fold": oof_fold_expected,
                                                     "oof_order": oe["target_order"],
                                                     "expected_order": int(exp_orders[i])})
            raw_slice = raw[int(e["first_row"]):int(e["first_row"]) + int(e["hosts"])]
            binding = s130.build_window_binding(
                view, item, raw_slice, e, fold=fold, split=split,
                expected_components=exp_components[i],
                expected_keys_sha256=oe["keys_sha256"], expected_y_sha256=oe["labels_sha256"],
                oof_fold=oof_fold_expected, target_order=int(exp_orders[i]), order_index=i)
            if not np.array_equal(binding.sup_idx.astype(np.int64), oe["node_index"]):
                raise s130.InputBindingError("supervised_slice",
                                             "actual view supervised slice differs from OOF node_index",
                                             window_key=w)
            bindings.append(binding)
            fold_windows.add(w)
            rows.append({
                "fold": fold, "split": split, "window_key": w,
                "target_order": int(binding.target_order),
                "first_row": int(e["first_row"]), "hosts": int(e["hosts"]),
                "nodes": int(e["nodes"]), "supervised": int(e["supervised"]),
                "n_context": int(e["nodes"]) - int(e["supervised"]),
                "counts_sha256": s130.sha256_int32(binding.history_raw),
                "local_sha256": s130.sha256_int32(binding.local_index),
                "global_sha256": s130.sha256_int32(binding.global_index),
                "sup_idx_sha256": s130.sha256_int32(binding.sup_idx),
                "keys_sha256": binding.oof_keys_sha256,
                "labels_sha256": binding.oof_y_sha256,
                "oof_fold": oof_fold_expected, "valid": True,
            })
        indices = s130.validate_forward_order(items, bindings, order, complete=True)
        if indices != list(range(len(bindings))):
            raise RuntimeError(f"{fold}/{split} complete forward order mismatch")
        nodes = sum(int(x["nodes"]) for x in [expected["windows"][w] for w in exp_windows])
        sup = sum(int(x["supervised"]) for x in [expected["windows"][w] for w in exp_windows])
        hosts = sum(int(x["hosts"]) for x in [expected["windows"][w] for w in exp_windows])
        if (len(views), nodes, sup) != (int(detail[f"n_{split}"]), nodes, sup):
            raise RuntimeError(f"{fold}/{split} counts inconsistent")
        summary = {"n_windows": len(views), "nodes": nodes, "supervised": sup,
                   "context": nodes - sup, "hosts": hosts,
                   "target_order_min": min(exp_orders), "target_order_max": max(exp_orders)}
        split_summaries[split] = summary
        all_bindings[split] = bindings
        checks.require(f"views.{fold}.{split}",
                       len(rows) > 0 and all(r["valid"] for r in rows if r["fold"] == fold and r["split"] == split),
                       {"n_windows": len(views), "nodes": nodes, "supervised": sup,
                        "context": nodes - sup, "hosts": hosts,
                        "all_nodes_validated": True})
        if split == "val":
            order_val = order

    if fold_windows != set(expected["windows"]):
        raise RuntimeError(f"{fold} views do not cover all 301 expected windows")

    # Pick two real val target windows for actual forward; both must allow the
    # context-host-swap negative case.  Order is bound target_order.
    val_bindings = all_bindings["val"]
    with_ctx = [(b, context_host_pair(b.view)) for b in val_bindings]
    cands = [(b, pair) for b, pair in with_ctx if pair is not None]
    if len(cands) < 2:
        raise RuntimeError(f"{fold} has fewer than 2 val windows with distinct context hosts")
    cands.sort(key=lambda z: (-int(z[0].expected["nodes"]), int(z[0].target_order)))
    selected = [x[0] for x in cands[:2]]
    selected.sort(key=lambda b: int(b.target_order))
    if len(selected) != 2 or not (selected[0].target_order < selected[1].target_order):
        raise RuntimeError(f"{fold} forward sample order invalid")
    summary = {"fold": fold, "combined_digest": v["combined_digest"],
               "fit_digest": v["fit_digest"], "val_digest": v["val_digest"],
               "fit": split_summaries["fit"], "val": split_summaries["val"],
               "selected_forward_windows": [b.window_key for b in selected],
               "selected_forward_target_orders": [int(b.target_order) for b in selected],
               "context_host_candidate_windows": len(cands)}
    return {"summary": summary, "rows": rows, "selected": selected,
            "order_val": order_val}


def gradient_digest(grads: Sequence[Tuple[str, Optional[torch.Tensor]]]) -> str:
    h = hashlib.sha256()
    for name, t in grads:
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        if t is None:
            h.update(b"None\n")
            continue
        arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
        h.update(str(tuple(arr.shape)).encode("ascii"))
        h.update(b"\n")
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def gradient_float_paths(obj: Any, prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            out.update(gradient_float_paths(v, f"{prefix}/{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(gradient_float_paths(v, f"{prefix}/{i}"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def run_model_checks(expected: Mapping[str, Any], checks: CheckBook, log) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    torch.set_num_threads(4)
    expected_rng = str(expected.get("post_base_cpu_rng_sha256_seed42"))
    if expected_rng != s130.EXPECTED_POST_BASE_CPU_RNG_SHA256_SEED42:
        raise RuntimeError("expected post-base RNG reference changed")
    log("build reference bases and T/S/U with post-base CPU RNG preserved")
    ref_g1, state_g1 = s130.build_historical_base("G1", 42)
    ref_ng, state_ng = s130.build_historical_base("G1_no_graph", 42)
    ref_rng_ok = (s130.rng_digest(state_g1) == expected_rng
                  and s130.rng_digest(state_ng) == expected_rng
                  and torch.equal(state_g1, state_ng))
    checks.require("model.reference_rng", ref_rng_ok,
                   {"expected": expected_rng, "g1": s130.rng_digest(state_g1),
                    "g1_no_graph": s130.rng_digest(state_ng), "states_equal": bool(torch.equal(state_g1, state_ng))})
    models = {k: s130.build_sequence_model(k, 42) for k in ("T", "S", "U")}
    arm_rng = {}
    arm_ok = True
    for arm, m in models.items():
        d = s130.rng_digest(torch.get_rng_state())
        eq = torch.equal(torch.get_rng_state(), state_g1 if arm != "U" else state_ng)
        eq_expected = d == expected_rng
        arm_rng[arm] = {"current_sha256": d, "expected": expected_rng,
                        "equals_post_base_state": bool(eq), "equals_reference": bool(eq_expected),
                        "factory_post_base_sha256": m.post_base_cpu_rng_sha256}
        arm_ok = arm_ok and eq and eq_expected and m.post_base_cpu_rng_sha256 == expected_rng
    checks.require("model.arm_rng", arm_ok, arm_rng)

    params = {arm: gs.parameter_counts(m) for arm, m in models.items()}
    params_ok = all(p["base"] == 91109 and p["gru"] == 264 and p["projection"] == 256
                    and p["new_total"] == 520 and p["total"] == 91629 for p in params.values())
    checks.require("model.params", params_ok, params)
    init = gs.initial_identity(models, {"T": ref_g1, "U": ref_ng})
    identity_ok = (init["base_all_equal"] and init["new_all_equal"]
                   and all(v["all_equal"] and v["max_abs_diff"] == 0.0
                           for v in init["against_reference_bases"].values()))
    checks.require("model.initial_identity", identity_ok, init)

    sgm = sg.multi_neighbor_graph(flow_dim=99, seed=42)
    x = sgm.x_dict
    e = sgm.edges("legacy")
    gen = torch.Generator().manual_seed(101)
    hist = (torch.rand((3, 60), generator=gen) * 5).round().clamp(min=1)
    idx = torch.tensor(sgm.src_idx, dtype=torch.long) % 3
    y = torch.tensor([0, 1, 2, 3, 4, 0, 1], dtype=torch.long)
    zero = torch.zeros((3, 60), dtype=torch.float32)

    synth = {}
    for arm, model in models.items():
        model.eval()
        counter = gs.GraphCallCounter(model.base)
        with torch.no_grad():
            logits = model(x, e, hist, idx)
        calls = gs.graph_call_counts(counter)
        counter.detach()
        shape_ok = tuple(logits.shape) == (7, 5)
        finite_ok = bool(torch.isfinite(logits).all())
        if arm == "U":
            graph_ok = len(calls) == 0
        else:
            graph_ok = int(calls.get("graph_proj", 0)) == 1 and len(calls) > 0
        synth[arm] = {"shape": [int(v) for v in logits.shape], "all_finite": finite_ok,
                      "graph_call_counts": calls, "graph_contract_ok": bool(graph_ok)}
        checks.require(f"model.synthetic_output.{arm}", bool(shape_ok and finite_ok and graph_ok),
                       synth[arm])

    # Order controls on the actual objects (eval mode).
    # Put the permutation near the end of the 60-minute window: early
    # differences are damped by the remaining zero-input GRU steps, so they
    # would not demonstrate T's order sensitivity at the model output.
    a = torch.tensor([0.0] * 54 + [9, 1, 4, 7, 2, 3], dtype=torch.float32)
    b = torch.tensor([0.0] * 54 + [4, 1, 9, 7, 2, 3], dtype=torch.float32)
    hist_a = hist.clone()
    hist_b = hist.clone()
    hist_a[0] = a
    hist_b[0] = b
    sorted_hist = torch.sort(hist, dim=1).values
    with torch.no_grad():
        t_a = models["T"](x, e, hist_a, idx)
        t_b = models["T"](x, e, hist_b, idx)
        s_a = models["S"](x, e, hist_a, idx)
        s_b = models["S"](x, e, hist_b, idx)
        t_srt = models["T"](x, e, sorted_hist, idx)
        s_srt = models["S"](x, e, sorted_hist, idx)
    s_in_equal = bool(torch.equal(gs.sequence_input(a.unsqueeze(0), True), gs.sequence_input(b.unsqueeze(0), True)))
    t_in_diff = bool(not torch.equal(gs.sequence_input(a.unsqueeze(0), False), gs.sequence_input(b.unsqueeze(0), False)))
    s_out_max_diff = float((s_a - s_b).abs().max())
    t_out_max_diff = float((t_a - t_b).abs().max())
    s_out_equal = s_out_max_diff <= 1e-7
    t_out_diff = t_out_max_diff > 1e-5
    ts_sorted_diff = float((t_srt - s_srt).abs().max())
    order_ok = s_in_equal and t_in_diff and s_out_equal and t_out_diff and ts_sorted_diff <= 1e-7
    checks.require("model.order_control", order_ok,
                   {"S_inputs_equal_for_permutations": s_in_equal,
                    "T_inputs_differ_for_permutations": t_in_diff,
                    "S_outputs_equal_for_permutations": s_out_equal,
                    "T_outputs_differ_for_permutations": t_out_diff,
                    "S_outputs_max_diff_for_permutations": s_out_max_diff,
                    "T_outputs_max_diff_for_permutations": t_out_max_diff,
                    "T_S_identical_on_same_sorted_input_max_diff": ts_sorted_diff})

    g_iso = sg.isolate_flows(sgm, [0])
    no_in = {}
    for arm, model in models.items():
        r = gs.no_incoming_history_check(model, g_iso.x_dict, g_iso.edges("legacy"), hist, idx, 0)
        no_in[arm] = r
    checks.require("model.no_incoming", all(v["retains_f_and_m"] for v in no_in.values()), no_in)

    cold_eval = {}
    for arm, model in models.items():
        r = gs.zero_history_reproduction(arm, model, x, e)
        cold_eval[arm] = r
    checks.require("model.zero_history_eval", all(v["passed"] for v in cold_eval.values()), cold_eval)

    # Forward must consume RNG when dropout is active (no per-window reset).
    tmodel = models["T"]
    tmodel.train()
    torch.set_rng_state(state_g1)
    before = torch.get_rng_state().clone()
    with torch.no_grad():
        o1 = tmodel(x, e, hist, idx)
    after1 = torch.get_rng_state().clone()
    with torch.no_grad():
        o2 = tmodel(x, e, hist, idx)
    after2 = torch.get_rng_state().clone()
    rng_adv_ok = (not torch.equal(before, after1) and not torch.equal(after1, after2)
                  and not torch.equal(o1, o2))
    checks.require("model.rng_advances", rng_adv_ok,
                   {"state_changed_first_forward": bool(not torch.equal(before, after1)),
                    "state_changed_second_forward": bool(not torch.equal(after1, after2)),
                    "same_input_outputs_differ": bool(not torch.equal(o1, o2)),
                    "note": "no per-forward reset; controlled checks reset RNG externally before each run"})

    zero_train = {}
    for arm, model in models.items():
        ref = ref_g1 if arm in ("T", "S") else ref_ng
        st = state_g1 if arm in ("T", "S") else state_ng
        model.train()
        ref.train()
        with torch.no_grad():
            torch.set_rng_state(st)
            out_ref = ref(x, e)
            torch.set_rng_state(st)
            out_arm = model(x, e, zero, idx)
        diff = float((out_ref - out_arm).abs().max())
        pdiff = float((torch.softmax(out_ref, 1) - torch.softmax(out_arm, 1)).abs().max())
        flips = int((out_ref.argmax(1) != out_arm.argmax(1)).sum())
        ok = diff <= 1e-6 and flips == 0
        zero_train[arm] = {"reference": "G1" if arm in ("T", "S") else "G1_no_graph",
                           "base_rng_sha256": s130.rng_digest(st), "base_rng_equals_expected": s130.rng_digest(st) == expected_rng,
                           "max_abs_logit_diff": diff, "max_abs_prob_diff": pdiff,
                           "class_flips": flips, "passed": bool(ok), "training_mode": "train"}
        checks.require(f"model.zero_history_train.{arm}", ok, zero_train[arm])

    # Controlled gradient runs: reset the same post-base state before each run.
    arms_grad: Dict[str, Any] = {}
    for arm, model in models.items():
        base_state = model.post_base_rng_state
        model.train()
        runs = []
        for rep in range(2):
            torch.set_rng_state(base_state)
            model.zero_grad(set_to_none=True)
            counter = gs.GraphCallCounter(model.base) if rep == 0 else None
            out = model(x, e, hist, idx)
            loss = F.cross_entropy(out, y)
            loss.backward()
            calls = gs.graph_call_counts(counter) if counter is not None else {}
            if counter is not None:
                counter.detach()
            grads = [(name, None if p.grad is None else p.grad.detach().clone())
                     for name, p in model.named_parameters()]
            runs.append({"out": out.detach().clone(), "loss": float(loss.detach()),
                         "grads": grads, "calls": calls})
        r0, r1 = runs[0], runs[1]
        out_equal = bool(torch.equal(r0["out"], r1["out"]))
        loss_equal = bool(r0["loss"] == r1["loss"])
        grads_equal = True
        max_gdiff = 0.0
        for (n0, g0), (n1, g1) in zip(r0["grads"], r1["grads"]):
            if n0 != n1:
                grads_equal = False
                continue
            if g0 is None or g1 is None:
                if g0 is not g1:
                    grads_equal = False
            else:
                if not torch.equal(g0, g1):
                    grads_equal = False
                max_gdiff = max(max_gdiff, float((g0 - g1).abs().max()))
        grads = r0["grads"]
        grad_norms = {n: (None if g is None else float(g.norm())) for n, g in grads}
        sequence_names = ["gru.weight_ih_l0", "gru.weight_hh_l0", "proj.weight"]
        seq = {n: grad_norms[n] for n in sequence_names}
        seq_ok = all(v is not None and np.isfinite(v) and v > 0 for v in seq.values())
        base_names = ["base.flow_encoder.weight", "base.flow_encoder.bias",
                      "base.classifier.weight", "base.classifier.bias",
                      "base.norm.weight", "base.norm.bias"]
        req = {n: grad_norms.get(n) for n in base_names}
        req_ok = all(v is not None and np.isfinite(v) and v > 0 for v in req.values())
        finite_all = all(torch.isfinite(g).all().item() for _, g in grads if g is not None)
        graph_grads = [(n, g) for n, g in grads
                       if n.startswith("base.graph_proj") or n.startswith("base.conv1") or n.startswith("base.conv2")]
        graph_nonzero = sum(1 for _, g in graph_grads if g is not None and float(g.norm()) > 0)
        graph_all_none_or_zero = all(g is None or float(g.norm()) == 0 for _, g in graph_grads)
        if arm == "U":
            graph_ok = graph_all_none_or_zero
            calls_ok = len(r0["calls"]) == 0
        else:
            graph_ok = graph_nonzero > 0 and grad_norms.get("base.graph_proj.weight") is not None
            calls_ok = int(r0["calls"].get("graph_proj", 0)) == 1 and len(r0["calls"]) > 0
        grad_ok = bool(finite_all and seq_ok and req_ok and graph_ok and calls_ok)
        repeat_ok = bool(out_equal and loss_equal and grads_equal and max_gdiff == 0.0)
        arms_grad[arm] = {
            "params": params[arm],
            "loss": r0["loss"], "output_shape": [int(v) for v in r0["out"].shape],
            "all_gradient_norms": grad_norms,
            "sequence": seq, "sequence_all_finite_nonzero": bool(seq_ok),
            "required_base_grads": req, "required_base_finite_nonzero": bool(req_ok),
            "all_gradient_finite": bool(finite_all),
            "graph_nonzero_count": int(graph_nonzero),
            "graph_all_none_or_zero": bool(graph_all_none_or_zero),
            "graph_call_counts": r0["calls"],
            "graph_contract_ok": bool(graph_ok and calls_ok),
            "gradient_sha256": gradient_digest(grads),
            "repeat": {"output_equal": out_equal, "loss_equal": loss_equal,
                       "gradients_equal": bool(grads_equal),
                       "max_abs_gradient_diff": float(max_gdiff)},
            "training_mode": "train",
            "optimizer_instantiated": False, "optimizer_step_calls": 0,
        }
        checks.require(f"model.gradients.{arm}", grad_ok,
                       {"sequence_all_finite_nonzero": bool(seq_ok),
                        "required_base_finite_nonzero": bool(req_ok),
                        "all_gradient_finite": bool(finite_all),
                        "graph_nonzero_count": int(graph_nonzero),
                        "graph_all_none_or_zero": bool(graph_all_none_or_zero),
                        "graph_contract_ok": bool(graph_ok and calls_ok),
                        "gradient_sha256": arms_grad[arm]["gradient_sha256"]})
        checks.require(f"model.repeat_gradients.{arm}", repeat_ok,
                       arms_grad[arm]["repeat"])
        checks.require(f"model.graph_calls.{arm}", bool(calls_ok),
                       {"graph_call_counts": r0["calls"]})
        model.zero_grad(set_to_none=True)
        model.eval()

    init_grad = {
        "seed": 42, "torch_version": torch.__version__,
        "expected_post_base_cpu_rng_sha256": expected_rng,
        "post_base_rng": {"reference_g1_sha256": s130.rng_digest(state_g1),
                          "reference_g1_no_graph_sha256": s130.rng_digest(state_ng),
                          "states_equal": bool(torch.equal(state_g1, state_ng)),
                          "arms": arm_rng},
        "parameter_counts": params,
        "initial_identity": init,
        "synthetic_graph": {"flows": int(sgm.n_flows), "hosts": int(sgm.n_hosts),
                            "services": int(sgm.n_services), "history_shape": [3, 60]},
        "synthetic_output": synth,
        "order_control": {"S_inputs_equal_for_permutations": s_in_equal,
                          "T_inputs_differ_for_permutations": t_in_diff,
                          "S_outputs_equal_for_permutations": s_out_equal,
                          "T_outputs_differ_for_permutations": t_out_diff,
                          "S_outputs_max_diff_for_permutations": s_out_max_diff,
                          "T_outputs_max_diff_for_permutations": t_out_max_diff,
                          "T_S_identical_on_same_sorted_input_max_diff": ts_sorted_diff},
        "no_incoming_with_history": no_in,
        "zero_history_eval": cold_eval,
        "zero_history_train": zero_train,
        "rng_forward_policy": {
            "factory": "historical G1/G1_no_graph base factory, then 200000+seed in fork_rng, then restore post-base state",
            "training_reset": "restore post-base CPU RNG once at task start; never reset per window/forward",
            "controlled_checks": "each comparison/repeat explicitly sets the same base state before its own run",
            "forward_consumes_rng": bool(rng_adv_ok),
        },
        "gradients": {"training_mode": "train", "arms": arms_grad,
                      "training_runs": 0, "optimizer_instantiated": False,
                      "optimizer_step_calls": 0},
        "training_runs": 0, "optimizer_step_calls": 0,
    }
    return init_grad, models


def compare_clean_run(prior_dir: Path, current_init_grad_path: Path, checks: CheckBook, log) -> Dict[str, Any]:
    prior = Path(prior_dir)
    if not (prior / "manifest.json").is_file():
        raise RuntimeError(f"prior clean run manifest missing: {prior}")
    if (prior / "failure.json").exists():
        raise RuntimeError(f"prior run is not clean (failure.json exists): {prior}")
    pm = read_json(prior / "manifest.json")
    if any(int(pm.get(k, -1)) != 0 for k in ("training_runs", "optimizer_step_calls", "formal_training")):
        raise RuntimeError("prior run training counters are not zero")
    prior_ig_path = prior / "init_grad.json"
    prior_bytes = prior_ig_path.read_bytes()
    current_bytes = current_init_grad_path.read_bytes()
    prior_ig = json.loads(prior_bytes)
    current_ig = json.loads(current_bytes)
    prior_grads = prior_ig.get("gradients", {})
    current_grads = current_ig.get("gradients", {})
    grads_equal = prior_grads == current_grads
    prior_f = gradient_float_paths(prior_grads)
    current_f = gradient_float_paths(current_grads)
    path_keys = set(prior_f) | set(current_f)
    max_diff = 0.0
    for k in path_keys:
        if k not in prior_f or k not in current_f:
            max_diff = float("inf")
        else:
            max_diff = max(max_diff, abs(prior_f[k] - current_f[k]))
    out = {
        "compared_to": str(prior), "prior_manifest_sha256": sha(prior / "manifest.json"),
        "prior_init_grad_sha256": hashlib.sha256(prior_bytes).hexdigest(),
        "current_init_grad_sha256": hashlib.sha256(current_bytes).hexdigest(),
        "init_grad_bytes_equal": bool(prior_bytes == current_bytes),
        "gradient_sections_equal": bool(grads_equal),
        "gradient_float_entries": len(path_keys),
        "max_abs_gradient_norm_diff": float(max_diff),
        "both_runs_clean_zero_training": True,
        "note": "independent clean runs; each starts from its own fresh post-base RNG state",
    }
    checks.require("clean_run.gradients_equal",
                   bool(prior_bytes == current_bytes and grads_equal and max_diff == 0.0), out)
    return out


def swap_context_hosts(view: Mapping[str, Any], pair: Tuple[int, int]) -> Dict[str, Any]:
    """Temporary in-place swap of two context flows' source host assignment."""
    i, j = int(pair[0]), int(pair[1])
    fh = view["edge_index_dict"][("flow", "to", "host")]
    n = int(view["x_dict"]["flow"].shape[0])
    old_i, old_j = int(fh[1, i]), int(fh[1, j])
    if old_i == old_j:
        raise RuntimeError("context host pair has identical hosts")
    fh[1, i] = old_j
    fh[1, j] = old_i
    # Keep the reverse relation structurally consistent with the modified fh.
    view["edge_index_dict"][("host", "rev_to", "flow")] = torch.stack([fh[1], fh[0]], dim=0)
    return {"flow_a": i, "flow_b": j, "host_node_a": old_i, "host_node_b": old_j,
            "host_node_a_after": old_j, "host_node_b_after": old_i}


def run_real_forward_and_faults(models: Mapping[str, Any], selected: Mapping[str, List[s130.WindowBinding]],
                                orders: Mapping[str, s130.ForwardOrder], shuf_raw: np.ndarray,
                                expected: Mapping[str, Any], checks: CheckBook, log) -> Dict[str, Any]:
    call_counter = s130.ForwardCallCounter(models)
    samples_out: List[Dict[str, Any]] = []
    orig_logits: Dict[Tuple[str, str, str], torch.Tensor] = {}
    for fold in ("fold_a", "fold_b"):
        bindings = selected[fold]
        items = [b.item for b in bindings]
        order = orders[fold]
        call_counter.reset()
        log(f"actual real-input forward {fold}: {len(bindings)} target windows, T/S/U")
        res = s130.forward_sequence(models, items, bindings, order, complete=False,
                                    return_logits=True, call_counter=call_counter)
        if call_counter.total() != len(bindings) * 3:
            raise RuntimeError(f"unexpected actual forward call count: {call_counter.total()}")
        arms_detail = {}
        for arm in ("T", "S", "U"):
            arm_res = res["arms"][arm]
            shape_ok = all(w["shape"] == [int(b.expected["nodes"]), 5]
                           for w, b in zip(arm_res["windows"], bindings))
            finite_ok = all(w["all_finite"] for w in arm_res["windows"])
            calls_ok = (len(arm_res["graph_call_counts"]) == 0 if arm == "U"
                        else int(arm_res["graph_call_counts"].get("graph_proj", 0)) == len(bindings))
            arms_detail[arm] = {"shapes": [w["shape"] for w in arm_res["windows"]],
                                "all_finite": finite_ok,
                                "graph_call_counts": arm_res["graph_call_counts"],
                                "graph_contract_ok": bool(calls_ok)}
            if not (shape_ok and finite_ok and calls_ok):
                raise s130.InputBindingError("model_output", f"real forward check failed for {fold}/{arm}")
        for b in bindings:
            for arm in ("T", "S", "U"):
                orig_logits[(fold, b.window_key, arm)] = res["logits"][(b.window_key, arm)]
        checks.require(f"forward.{fold}.output",
                       all(v["all_finite"] and all(sh[1] == 5 for sh in v["shapes"]) for v in arms_detail.values()),
                       {"windows": [b.window_key for b in bindings], "arms": arms_detail,
                        "model_forward_calls": call_counter.total()})
        samples_out.append({
            "fold": fold, "split": "val", "window_keys": [b.window_key for b in bindings],
            "target_orders": [int(b.target_order) for b in bindings],
            "n_flows": [int(b.expected["nodes"]) for b in bindings],
            "supervised": [int(b.expected["supervised"]) for b in bindings],
            "context": [int(b.expected["nodes"]) - int(b.expected["supervised"]) for b in bindings],
            "hosts": [int(b.expected["hosts"]) for b in bindings],
            "shapes": {b.window_key: {arm: arms_detail[arm]["shapes"][k] for arm in ("T", "S", "U")}
                       for k, b in enumerate(bindings)},
            "all_finite": {arm: arms_detail[arm]["all_finite"] for arm in ("T", "S", "U")},
            "graph_call_counts": {arm: arms_detail[arm]["graph_call_counts"] for arm in ("T", "S", "U")},
            "model_forward_calls": call_counter.total(),
        })

    # Four negative cases on temporary copies.  Each must reject before any call.
    fault_binding = None
    fault_pair: Optional[Tuple[int, int]] = None
    for b in selected["fold_a"]:
        p = context_host_pair(b.view)
        if p is not None:
            fault_binding, fault_pair = b, p
            break
    if fault_binding is None or fault_pair is None:
        raise RuntimeError("no actual forward binding available for fault injection")
    fold_f = fault_binding.fold
    order_f = orders[fold_f]
    cases: List[Dict[str, Any]] = []

    def run_negative(case: str, expected_detector: str, bindings_list: List[s130.WindowBinding]) -> Dict[str, Any]:
        call_counter.reset()
        try:
            s130.forward_sequence(models, [b.item for b in bindings_list], bindings_list,
                                  order_f, complete=False, return_logits=False,
                                  call_counter=call_counter)
            raise AssertionError(f"negative case {case} was not rejected")
        except s130.InputBindingError as exc:
            calls = call_counter.total()
            passed = bool(exc.detector == expected_detector and calls == 0)
            rec = {"case": case, "detector": exc.detector, "expected_detector": expected_detector,
                   "message": str(exc), "window_key": exc.window_key, "detail": exc.detail,
                   "model_forward_calls": int(calls), "passed": bool(passed)}
            return rec

    # 1) flip one supervision mask bit on a built view
    c1 = s130.clone_window_binding(fault_binding)
    s130.validate_forward_batch([c1.item], [c1], order_f, complete=False)
    c1.view["supervised"][0] = ~c1.view["supervised"][0]
    r1 = run_negative("supervised_mask", "supervised_slice", [c1])
    r1["pre_mutation_valid"] = True
    cases.append(r1)
    checks.require("faults.case.supervised_mask", r1["passed"], r1)

    # 2) swap two context flows across different source hosts
    c2 = s130.clone_window_binding(fault_binding)
    s130.validate_forward_batch([c2.item], [c2], order_f, complete=False)
    swap_detail = swap_context_hosts(c2.view, fault_pair)
    r2 = run_negative("context_host_swap", "flow_host_mapping", [c2])
    r2.update({"pre_mutation_valid": True, "swap": swap_detail})
    cases.append(r2)
    checks.require("faults.case.context_host_swap", r2["passed"], r2)

    # 3) change one history count AFTER full validation, immediately before use
    c3 = s130.clone_window_binding(fault_binding)
    s130.validate_forward_batch([c3.item], [c3], order_f, complete=False)
    c3.history_raw = c3.history_raw.copy()
    old = int(c3.history_raw[0, 0])
    c3.history_raw[0, 0] = old + 1
    r3 = run_negative("history_count", "history_counts_sha", [c3])
    r3.update({"pre_mutation_valid": True, "count_change": {"row": 0, "col": 0, "before": old, "after": old + 1}})
    cases.append(r3)
    checks.require("faults.case.history_count", r3["passed"], r3)

    # 4) swap two actual target windows in the forward order
    swap_b = [s130.clone_window_binding(b) for b in reversed(selected["fold_a"])]
    s130.validate_forward_batch([b.item for b in selected["fold_a"]], selected["fold_a"], order_f, complete=False)
    r4 = run_negative("forward_order", "forward_order", swap_b)
    r4["pre_mutation_valid"] = True
    cases.append(r4)
    checks.require("faults.case.forward_order", r4["passed"], r4)
    all_detected = all(c["passed"] for c in cases)
    checks.require("faults.all_detected", all_detected, {"cases": cases})

    # Legal source-row shuffle: rebuild one actual window per fold from shuffled
    # source rows via stable keys; binding and forward must still pass.
    legal: List[Dict[str, Any]] = []
    for fold in ("fold_a", "fold_b"):
        b0 = selected[fold][0]
        c = s130.clone_window_binding(b0)
        fr, hr = int(b0.expected["first_row"]), int(b0.expected["hosts"])
        c.history_raw = np.ascontiguousarray(shuf_raw[fr:fr + hr], dtype="<i4")
        call_counter.reset()
        res = s130.forward_sequence(models, [c.item], [c], orders[fold], complete=False,
                                    return_logits=True, call_counter=call_counter)
        equal = all(torch.equal(res["logits"][(c.window_key, arm)], orig_logits[(fold, c.window_key, arm)])
                    for arm in ("T", "S", "U"))
        rec = {"fold": fold, "window_key": c.window_key, "validation_passed": True,
               "outputs_equal_to_original": bool(equal),
               "model_forward_calls": call_counter.total(),
               "history_sha256": s130.sha256_int32(c.history_raw)}
        legal.append(rec)
        if not equal:
            raise s130.InputBindingError("legal_shuffle_control", "shuffled-source output differs")
    legal_ok = all(x["validation_passed"] and x["outputs_equal_to_original"] for x in legal)
    checks.require("faults.legal_shuffle", legal_ok, {"samples": legal})
    call_counter.detach()
    faults = {"negative_cases": cases, "all_detected": bool(all_detected),
              "legal_source_shuffle": {"passed": bool(legal_ok), "samples": legal},
              "note": "all negative cases used temporary deep copies; model forward calls were asserted 0",
              "training_runs": 0, "optimizer_step_calls": 0}
    return {"samples": samples_out, "faults": faults, "selected": selected,
            "orig_logits": orig_logits}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--compare-run", default=None,
                    help="prior clean sequence_130 result directory for deterministic gradient comparison")
    ap.add_argument("--simulate-measured-failure", default=None, metavar="CHECK_NAME",
                    help="test-only: force one measured check false AFTER unit tests pass, to verify nonzero rejection")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    if out.exists():
        raise SystemExit(f"REFUSE overwrite existing preflight directory: {out}")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    log_lines: List[str] = []
    checks = CheckBook()
    stage = "preflight"
    tests_rc: Optional[int] = None
    tests_passed: Optional[bool] = None
    test_files: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    try:
        log(f"start {time.strftime('%FT%T%z')} out={out}")
        git = git_state()
        stage = "input_hashes"
        log("verify pinned/reference input hashes before reading payloads")
        inv = validate_inputs(checks, log)
        raw = inv["raw"]
        expected = inv["expected"]
        bound = inv["bound"]
        reference = inv["reference"]
        input_validation = inv["input_validation"]

        stage = "source_alignment"
        log("replay source history, validate stable host order and legal source-row shuffle")
        grid = hs.load_grid(ROOT / GRID)
        pairs = hs.load_pairs(ROOT / PAIRS)
        folds_df = pd.read_csv(ROOT / FOLDS)
        src = validate_source_alignment(raw, expected, pairs, inv["target_rows"], grid, folds_df,
                                        checks, log)
        input_validation["source"] = src["summary"]
        shuf_raw = src["shuffled_raw"]

        stage = "model_checks"
        log("run actual-object RNG, initialization, zero-history, order, no-incoming and gradient checks")
        init_grad, models = run_model_checks(expected, checks, log)
        write_json(out / "init_grad.json", init_grad)

        comparison = None
        if args.compare_run:
            stage = "clean_run_comparison"
            log(f"compare gradients against prior clean run {args.compare_run}")
            comparison = compare_clean_run(Path(args.compare_run), out / "init_grad.json", checks, log)
            write_json(out / "clean_run_comparison.json", comparison)

        stage = "view_binding"
        log("load prepared caches; call 122D G1 factory + build_verified_views ONCE per fold")
        data, man = g122.load()
        oof_exp = prepare_oof_expectations(man, expected, checks, log)
        fold_summaries = {}
        all_rows: List[Dict[str, Any]] = []
        selected: Dict[str, List[s130.WindowBinding]] = {}
        orders: Dict[str, s130.ForwardOrder] = {}
        for fold in ("fold_a", "fold_b"):
            fr = process_fold_views(fold, data, raw, expected, bound, oof_exp, checks, log)
            fold_summaries[fold] = fr["summary"]
            all_rows.extend(fr["rows"])
            selected[fold] = fr["selected"]
            orders[fold] = fr["order_val"]
            gc.collect()
        all_windows = set()
        for fold in ("fold_a", "fold_b"):
            all_windows.update(
                r["window_key"] for r in all_rows if r["fold"] == fold)
        checks.require("views.unique_windows",
                       len(all_rows) == 602 and all_windows == set(expected["windows"])
                       and len(set((r["fold"], r["split"], r["window_key"]) for r in all_rows)) == 602,
                       {"rows": len(all_rows), "unique_windows": len(all_windows),
                        "note": "301 unique target windows x two prepared caches"})
        total = {
            "cache_views": len(all_rows),
            "unique_windows": len(all_windows),
            "nodes": int(sum(r["nodes"] for r in all_rows)),
            "supervised": int(sum(r["supervised"] for r in all_rows)),
            "context": int(sum(r["n_context"] for r in all_rows)),
            "hosts": int(sum(r["hosts"] for r in all_rows)),
        }
        totals_ok = (total == {"cache_views": 602, "unique_windows": 301,
                               "nodes": 1674748, "supervised": 1408384,
                               "context": 266364, "hosts": 57864}
                     and all(r["valid"] for r in all_rows))
        checks.require("views.totals", bool(totals_ok), total)
        view_summary = {
            "title": "130 actual view binding summary (no host names)",
            "bound": {"architecture": bound.get("architecture"),
                      "input_digests": bound.get("input_digests")},
            "folds": fold_summaries, "total": total,
            "selection_rule": "two val target windows per fold with >=2 context flows on distinct source hosts; "
                              "top by node count then ordered by bound target_order",
            "all_windows_bound": True,
            "note": "602 actual views (301 unique windows x 2 prepared caches); every node includes context flows",
        }
        write_json(out / "view_summary.json", view_summary)
        pd.DataFrame(all_rows).to_csv(out / "window_alignment.csv", index=False)
        log(f"all {len(all_rows)} cached views bound; nodes={total['nodes']} supervised={total['supervised']} context={total['context']}")

        del data, man, oof_exp
        gc.collect()

        stage = "real_forward"
        out_forward = run_real_forward_and_faults(models, selected, orders, shuf_raw,
                                                  expected, checks, log)
        write_json(out / "real_small_sample.json", {
            "selection_rule": "two val target windows per fold with >=2 context flows on distinct source hosts; "
                              "actual forward in bound target_order",
            "samples": out_forward["samples"], "training_runs": 0, "optimizer_step_calls": 0,
        })
        write_json(out / "fault_injection.json", out_forward["faults"])

        raw_unchanged = s130.sha256_int32(raw) == reference["counts_sha256"]
        checks.require("history.raw_unchanged", raw_unchanged,
                       {"counts_sha256": s130.sha256_int32(raw),
                        "expected": reference["counts_sha256"]})
        write_json(out / "input_validation.json", input_validation)

        stage = "unit_tests"
        log("run unit tests (legacy 129 + new 130); rejection test is run separately")
        test_files = LEGACY_TESTS + NEW_TESTS
        test_logs = []
        test_rc = 0
        for tfile in test_files:
            r = subprocess.run([sys.executable, "-B", tfile], cwd=str(ROOT),
                               capture_output=True, text=True)
            test_rc = test_rc or r.returncode
            test_logs.append(f"===== {tfile} rc={r.returncode} =====\n{r.stdout}\n{r.stderr}")
        (out / "tests.log").write_text("\n".join(test_logs), encoding="utf-8")
        tests_rc = int(test_rc)
        tests_passed = bool(test_rc == 0)
        checks.require("tests.unit", tests_passed,
                       {"rc": tests_rc, "files": test_files, "log": "tests.log"})
        log("unit tests passed")

        if args.simulate_measured_failure:
            log(f"TEST-ONLY: forcing measured check {args.simulate_measured_failure} false after passing tests")
            checks.force_false(args.simulate_measured_failure,
                               {"simulated": True,
                                "note": "test-only injection after genuine checks and passing unit tests"})

        required_checks = list(REQUIRED_CHECKS)
        if args.compare_run:
            required_checks.append("clean_run.gradients_equal")
        write_json(out / "measured_checks.json", checks.payload(required_checks))
        stage = "measured_assertion"
        checks.assert_all(required_checks)
        log(f"all {len(checks.items)} measured checks passed")

        stage = "finalize"
        prior_failures = prior_failed_attempts(out)
        write_json(out / "failure_record.json", {
            "prior_failed_attempts": prior_failures,
            "fault_injection": {"negative_cases": out_forward["faults"]["negative_cases"],
                                "legal_source_shuffle": out_forward["faults"]["legal_source_shuffle"],
                                "all_negative_cases_rejected": out_forward["faults"]["all_detected"]},
            "unexpected_failures": [], "training_runs": 0, "optimizer_step_calls": 0,
            "note": "fault-injection rejections are expected controls; the clean run itself had no failure",
        })
        log("preflight checks complete; writing manifest and checksums")
        (out / "preflight.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        outputs = []
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "checksums.txt" and p.name != "manifest.json":
                outputs.append({"path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": sha(p)})
        code_hashes = {}
        for p in OWN_FILES:
            code_hashes[p] = sha(ROOT / p)
        env = {"python": sys.version.split()[0], "platform": platform.platform(),
               "machine": platform.machine(), "torch": torch.__version__,
               "numpy": np.__version__, "pandas": pd.__version__}
        command = [sys.executable, "-B", "scripts/p2/sequence_130_preflight.py", "--out-dir", str(out)]
        if args.compare_run:
            command += ["--compare-run", str(args.compare_run)]
        if args.simulate_measured_failure:
            command += ["--simulate-measured-failure", args.simulate_measured_failure]
        manifest = {
            "task": "130 pre-training input binding and random-state revision preflight",
            "out_dir": str(out), "generated_at": time.strftime("%FT%T%z"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "git": git,
            "commands": {"run": command},
            "training_runs": 0, "optimizer_step_calls": 0, "formal_training": 0,
            "scope": "read-only 301-window input binding; synthetic forward/backward without optimizer; "
                     "eval real-input forward; no training",
            "architecture": {"architecture_yaml_sha256": code_hashes["configs/p2/architecture.yaml"],
                             "engineering_change": "RNG state restoration and pre-use input gate only",
                             "model_architecture_changed": False},
            "inputs": {
                "input_validation_path": "input_validation.json",
                "reference": inv["input_validation"]["reference"],
                "expected": inv["input_validation"]["expected"],
                "bound": inv["input_validation"]["bound"],
                "freeze": inv["input_validation"]["freeze"],
                "prior_129_manifest_sha256": inv["input_validation"]["prior_129_manifest_sha256"],
                "history_0025": inv["input_validation"]["history_0025"],
            },
            "code_and_config_hashes": code_hashes,
            "views": {"path": "view_summary.json", "alignment_csv": "window_alignment.csv",
                      "total": total, "folds": fold_summaries,
                      "selected_forward_windows": {f: fold_summaries[f]["selected_forward_windows"]
                                                   for f in ("fold_a", "fold_b")},
                      "all_windows_bound": True},
            "model": {"init_grad_path": "init_grad.json",
                      "rng_expected": expected["post_base_cpu_rng_sha256_seed42"],
                      "rng_arm_digests": {a: init_grad["post_base_rng"]["arms"][a]["current_sha256"]
                                          for a in ("T", "S", "U")},
                      "parameter_counts": init_grad["parameter_counts"],
                      "initial_identity_ok": bool(init_grad["initial_identity"]["base_all_equal"]
                                                  and init_grad["initial_identity"]["new_all_equal"]),
                      "zero_history_train": {a: init_grad["zero_history_train"][a]["passed"]
                                             for a in ("T", "S", "U")},
                      "repeat_gradients_equal": {a: init_grad["gradients"]["arms"][a]["repeat"]["gradients_equal"]
                                                 for a in ("T", "S", "U")}},
            "real_small_sample": {"path": "real_small_sample.json",
                                  "samples": out_forward["samples"],
                                  "training_runs": 0},
            "fault_injection": {"path": "fault_injection.json",
                                "all_detected": bool(out_forward["faults"]["all_detected"]),
                                "cases": out_forward["faults"]["negative_cases"],
                                "legal_source_shuffle": out_forward["faults"]["legal_source_shuffle"]},
            "clean_run_comparison": ({"path": "clean_run_comparison.json", **comparison}
                                     if comparison is not None else None),
            "tests": {"log": "tests.log", "rc": tests_rc, "passed": tests_passed,
                      "files": test_files,
                      "note": "rejection test tests/p2/test_sequence_130_rejection.py is run separately"},
            "measured_checks": {"path": "measured_checks.json", "count": len(checks.items),
                                "all_passed": True},
            "failures": {"prior_failed_attempts": prior_failures,
                         "fault_injection_expected_rejections": out_forward["faults"]["negative_cases"]},
            "outputs": outputs, "environment": env,
        }
        write_json(out / "manifest.json", manifest)
        files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "checksums.txt")
        (out / "checksums.txt").write_text(
            "\n".join(f"{sha(p)}  {p.relative_to(out).as_posix()}" for p in files) + "\n",
            encoding="utf-8")
        print(f"done {time.strftime('%FT%T%z')} elapsed={manifest['elapsed_s']}s", flush=True)
        return 0
    except Exception as e:
        (out / "preflight.log").write_text(
            "\n".join(log_lines + [f"ERROR {type(e).__name__}: {e}"]) + "\n", encoding="utf-8")
        payload: Dict[str, Any] = {
            "stage": "measured_assertion" if isinstance(e, MeasuredCheckError) else stage,
            "error_type": type(e).__name__, "message": str(e),
            "failed_checks": checks.false_names(),
            "failed_check_details": checks.false_details(),
            "training_runs": 0, "optimizer_step_calls": 0,
        }
        if isinstance(e, s130.InputBindingError):
            payload.update({"detector": e.detector, "window_key": e.window_key, "detail": e.detail})
        if isinstance(e, MeasuredCheckError):
            for name in e.failed_checks:
                if name not in payload["failed_checks"]:
                    payload["failed_checks"].append(name)
        if tests_rc is not None:
            payload["tests_rc"] = int(tests_rc)
            payload["tests_passed"] = bool(tests_passed)
            payload["tests_log"] = "tests.log"
        if args.simulate_measured_failure:
            payload["simulated_failure"] = args.simulate_measured_failure
        try:
            write_json(out / "failure.json", payload)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
