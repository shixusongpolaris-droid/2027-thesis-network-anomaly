#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 129 — cross-window sequence and model preflight (NO training).

Run from the repository root:
    PYTHONPATH=. .venv/bin/python -B scripts/p2/sequence_preflight.py --out-dir results/p2/sequence_129_<timestamp>

This script performs only read-only history construction, a synthetic
forward/backward probe (no optimizer step) and a small real-input consistency
check.  It never calls a trainer, optimizer or checkpoint writer.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import pickle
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

from scripts.p2 import host_sequence as hs  # noqa: E402
from scripts.p2 import g1_sequence as gs  # noqa: E402
from scripts.p2 import synthetic_graph as sg  # noqa: E402
from scripts.p2 import m3_train  # noqa: E402

GRID = Path("results/p2/m4b_nograph_120b_20261231_1045/temporal_index.csv")
PAIRS = Path("results/p2/m4b_nograph_120b_20261231_1045/temporal/host_window_pairs.csv")
FOLDS = Path("configs/p2/m3_folds.csv")
OOF = Path("results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz")
PREPARED = Path("results/p2/m3_20261230_1400/prepared")
STRICT = Path("results/p2/m2_strict_v2_foldcache_20261230_1326")
REFERENCE = Path("results/audit_128/reference.json")
SEQUENCE_CANDIDATE = {"id": "G1", "input": "full99", "service_view": "zero_attrs", "model": "gat"}
DEFAULT_OUT = Path("results/p2/sequence_129_20270101_0015")


def require(ok: Any, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path: Path) -> str:
    return hs.sha256_file(path)


def git_state() -> Dict[str, Any]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    return {"head": head, "status_short": status}


def reference_checks(reference: Mapping[str, Any]) -> Dict[str, Any]:
    inputs = {}
    for path_s, want in reference["inputs"].items():
        p = ROOT / path_s
        got = sha(p)
        inputs[path_s] = {"expected": want, "actual": got, "ok": bool(got == want)}
    return {"all_ok": all(v["ok"] for v in inputs.values()), "inputs": inputs,
            "reference_json_sha256": sha(REFERENCE)}


def prior_failed_attempts(out: Path) -> List[Dict[str, Any]]:
    """Record prior failed preflight directories without serializing host names."""
    found = []
    for d in sorted((ROOT / "results/p2").glob("sequence_129_*")):
        if d.resolve() == out.resolve():
            continue
        fp = d / "failure.json"
        if not fp.is_file():
            continue
        try:
            f = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            f = {}
        found.append({"path": str(d.relative_to(ROOT)), "stage": f.get("stage"),
                      "error_type": f.get("error_type", f.get("error")),
                      "training_runs": f.get("training_runs", 0)})
    return found


def write_target_rows_no_hosts(target_rows: pd.DataFrame, path: Path) -> None:
    """Save only numeric row metadata; never write plaintext host names."""
    t = target_rows.copy()
    t["host_ordinal"] = t.groupby("window_key", sort=False).cumcount().astype(int)
    cols = ["history_row", "segment_id", "seg_index", "window_key", "host_ordinal", "n_obs"]
    t[cols].to_csv(path, index=False)


def load_graph_for_sample(fold: str) -> Tuple[Mapping[str, Any], str]:
    with (PREPARED / f"fold_{fold}_prepared.pkl").open("rb") as f:
        pkl = pickle.load(f)
    require(str(pkl.get("fold")) == fold, "prepared fold identity")
    g = pkl["graphs_val"][0]
    return g, str(g["window_key"])


def real_sample_check(fold: str, graph: Mapping[str, Any], grid: pd.DataFrame, pairs: pd.DataFrame,
                      raw: np.ndarray, lookup: Mapping[Tuple[str, str], int],
                      target_counts: Mapping[Tuple[str, str], int],
                      oof: pd.DataFrame, oof_mapping: np.ndarray,
                      models_by_arm: Mapping[str, gs.SequenceG1]) -> Dict[str, Any]:
    w = str(graph["window_key"])
    hs.validate_graph_host_mapping(graph, target_counts, lookup)
    oof_by_window = {str(k): v for k, v in oof.groupby("window_key", sort=False)}
    hs.validate_graph_supervision(graph, fold, oof_by_window, lookup)
    views_fit, views_val, bucket = m3_train.build_view_pair([], [graph], SEQUENCE_CANDIDATE)
    require(not views_fit and len(views_val) == 1, "real view adapter output")
    view = views_val[0]
    require(list(view["flow_keys"]) == list(graph["flow_keys"]), "view flow order")
    flow_keys = list(graph["flow_keys"])
    hosts = np.asarray(graph["host_keys"], dtype=object)
    src = hosts[np.asarray(graph["src_idx"], dtype=int)]
    uniq = sorted(set(str(h) for h in src))
    host_map = {h: i for i, h in enumerate(uniq)}
    history_rows = [int(lookup[(w, h)]) for h in uniq]
    hist = torch.tensor(np.stack([raw[r] for r in history_rows], axis=0), dtype=torch.float32)
    hidx = torch.tensor([host_map[str(h)] for h in src], dtype=torch.long)
    # Actual OOF supervised slice and history-row indices, not just manifest columns.
    v = oof_by_window[w]
    pos = v["oof_order"].to_numpy(dtype=int) - int(oof["oof_order"].min())
    expected_history = oof_mapping[pos]
    row_to_local = {int(r): i for i, r in enumerate(history_rows)}
    expected_local = np.asarray([row_to_local[int(r)] for r in expected_history], dtype=np.int64)
    sup = np.asarray(graph["supervised"], dtype=bool)
    ix = np.asarray(v["node_index"], dtype=int)
    require(np.array_equal(np.sort(ix), np.flatnonzero(sup)), "actual supervised node indices")
    require(np.array_equal(hidx.numpy()[ix], expected_local), "actual history row index mismatch")
    require(np.array_equal(np.asarray(history_rows)[hidx.numpy()[ix]], expected_history),
            "actual global history row index mismatch")
    got = [(str(flow_keys[i][0]), int(flow_keys[i][1])) for i in ix]
    want = list(zip(v["session"].astype(str), v["record"].astype(int)))
    require(got == want, "actual supervised flow keys")
    out = {"fold": fold, "window_key": w, "view_adapter": "m3_train.build_view_pair",
           "n_flows": int(view["flow_x"].shape[0]), "n_hosts": int(view["x_dict"]["host"].shape[0]),
           "n_services": int(view["x_dict"]["service"].shape[0]),
           "supervised_rows": int(sup.sum()), "history_rows": int(len(uniq)),
           "supervised_history_row_match": True, "supervised_global_history_row_match": True,
           "view_flow_order_match": True,
           "shapes": {}, "all_finite": {}}
    for arm, model in models_by_arm.items():
        model.eval()
        with torch.no_grad():
            logits = model(view["x_dict"], view["edge_index_dict"], hist, hidx)
        require(bool(torch.isfinite(logits).all()), f"real sample non-finite {fold}/{arm}")
        out["shapes"][arm] = [int(logits.shape[0]), int(logits.shape[1])]
        out["all_finite"][arm] = True
    return out


def fault_injection(graph: Mapping[str, Any], fold: str, oof: pd.DataFrame,
                    target_rows: pd.DataFrame, pairs: pd.DataFrame,
                    target_counts: Mapping[Tuple[str, str], int],
                    lookup: Mapping[Tuple[str, str], int], raw: np.ndarray,
                    expected_counts_sha: str) -> Dict[str, Any]:
    """Temporary-copy tampering must be detected before any model uses the inputs."""
    oof_by_window = {str(k): v for k, v in oof.groupby("window_key", sort=False)}
    cases: List[Dict[str, Any]] = []
    # 1) one history count
    r2 = raw.copy(); r2[0, 0] = int(r2[0, 0]) + 1
    detected = hs.sha256_int32(r2) != expected_counts_sha
    cases.append({"case": "one_history_count", "detected": bool(detected),
                  "detector": "history_counts_sha256"})
    # 2) host ownership: change one source host key to a new name
    g2 = copy.deepcopy(graph)
    src_idx = np.asarray(g2["src_idx"], dtype=int)
    hk = list(g2["host_keys"])
    owner_idx = int(src_idx[0])
    hk[owner_idx] = "__tampered_host__"
    g2["host_keys"] = hk
    try:
        hs.validate_graph_host_mapping(g2, target_counts, lookup)
        host_detected = False
    except Exception:
        host_detected = True
    cases.append({"case": "host_ownership", "detected": bool(host_detected),
                  "detector": "validate_graph_host_mapping"})
    # 3) one supervision key
    g3 = copy.deepcopy(graph)
    sup = np.asarray(g3["supervised"], dtype=bool)
    ix = int(np.flatnonzero(sup)[0])
    fk = list(g3["flow_keys"])
    fk[ix] = ("__tampered__", -1)
    g3["flow_keys"] = fk
    try:
        hs.validate_graph_supervision(g3, fold, oof_by_window, lookup)
        sup_detected = False
    except Exception:
        sup_detected = True
    cases.append({"case": "supervision_key", "detected": bool(sup_detected),
                  "detector": "validate_graph_supervision"})
    # 4) target-window row order
    t2 = target_rows.copy()
    t2.iloc[[0, 1]] = t2.iloc[[1, 0]].to_numpy()
    try:
        hs.validate_target_order(t2, pairs)
        order_detected = False
    except Exception:
        order_detected = True
    cases.append({"case": "window_order", "detected": bool(order_detected),
                  "detector": "validate_target_order"})
    return {"all_detected": all(c["detected"] for c in cases), "cases": cases,
            "note": "temporary copies only; no model was called for these rejections"}


def model_preflight(models_by_arm: Mapping[str, gs.SequenceG1],
                    ref_g1: torch.nn.Module, ref_ng: torch.nn.Module) -> Dict[str, Any]:
    sgm = sg.multi_neighbor_graph(flow_dim=99, seed=42)
    x = sgm.x_dict; e = sgm.edges("legacy")
    gen = torch.Generator().manual_seed(101)
    hist = (torch.rand((3, 60), generator=gen) * 5).round().clamp(min=1)
    idx = torch.tensor(sgm.src_idx, dtype=torch.long) % 3
    y = torch.tensor([0, 1, 2, 3, 4, 0, 1], dtype=torch.long)
    init = gs.initial_identity(models_by_arm, {"T": ref_g1, "U": ref_ng})
    zero = torch.zeros((3, 60), dtype=torch.float32)
    arms: Dict[str, Any] = {}
    for arm, model in models_by_arm.items():
        counter = gs.GraphCallCounter(model.base)
        model.eval()
        with torch.no_grad():
            logits = model(x, e, hist, idx)
        calls = gs.graph_call_counts(counter); counter.detach()
        zero_rep = gs.zero_history_reproduction(arm, model, x, e)
        with torch.no_grad():
            out_zero = model(x, e, zero, idx)
            ref = ref_g1(x, e) if arm in ("T", "S") else ref_ng(x, e)
            ref_prob_diff = float((torch.softmax(out_zero, 1) - torch.softmax(ref, 1)).abs().max())
            ref_flips = int((out_zero.argmax(1) != ref.argmax(1)).sum())
        model.zero_grad(set_to_none=True); model.train()
        out = model(x, e, hist, idx); loss = F.cross_entropy(out, y); loss.backward()
        grads = {n: (None if p.grad is None else float(p.grad.detach().norm())) for n, p in model.named_parameters()}
        seq_grads = {k: grads.get(k) for k in ("gru.weight_ih_l0", "gru.weight_hh_l0", "proj.weight")}
        graph_grads = {k: v for k, v in grads.items()
                       if k.startswith("base.graph_proj") or k.startswith("base.conv1") or k.startswith("base.conv2")}
        arms[arm] = {
            "params": gs.parameter_counts(model),
            "graph_call_counts": calls,
            "graph_branch_calls_zero": len(calls) == 0,
            "forward_shape": [int(logits.shape[0]), int(logits.shape[1])],
            "all_finite": bool(torch.isfinite(logits).all()),
            "zero_history_vs_base": zero_rep,
            "zero_history_vs_reference_base": {"max_abs_prob_diff": ref_prob_diff,
                                                "class_flips": ref_flips,
                                                "passed": bool(ref_prob_diff <= 1e-5 and ref_flips == 0)},
            "gradients": {"sequence": seq_grads,
                          "sequence_all_finite_nonzero": all(v is not None and np.isfinite(v) and v > 0 for v in seq_grads.values()),
                          "graph_nonzero_count": int(sum(1 for v in graph_grads.values() if v is not None and v > 0)),
                          "graph_all_none_or_zero": all(v is None or v == 0 for v in graph_grads.values()),
                          "training_mode": "train",
                          "optimizer_instantiated": False, "optimizer_step_calls": 0},
        }
        model.zero_grad(set_to_none=True); model.eval()
    # no-incoming with history and order controls
    g_iso = sg.isolate_flows(sgm, [0])
    no_in = {}
    for arm, model in models_by_arm.items():
        model.eval()
        no_in[arm] = gs.no_incoming_history_check(model, g_iso.x_dict, g_iso.edges("legacy"), hist, idx, 0)
    a = torch.tensor([0, 0, 4, 1, 9, 7] + [0] * 54, dtype=torch.float32).unsqueeze(0)
    b = torch.tensor([0, 0, 9, 1, 4, 7] + [0] * 54, dtype=torch.float32).unsqueeze(0)
    order = {"S_inputs_equal_for_permutations": bool(torch.equal(gs.sequence_input(a, True), gs.sequence_input(b, True))),
             "T_inputs_differ_for_permutations": bool(not torch.equal(gs.sequence_input(a, False), gs.sequence_input(b, False)))}
    srt = torch.sort(hist, dim=1).values
    with torch.no_grad():
        for arm in ("T", "S"):
            models_by_arm[arm].eval()
        ot = models_by_arm["T"](x, e, srt, idx); os_ = models_by_arm["S"](x, e, srt, idx)
    order["T_S_identical_on_same_sorted_input_max_diff"] = float((ot - os_).abs().max())
    return {"synthetic_graph": {"flows": sgm.n_flows, "hosts": sgm.n_hosts, "services": sgm.n_services},
            "synthetic_history_shape": [3, 60], "initial_identity": init, "arms": arms,
            "no_incoming_with_history": no_in, "order_control": order,
            "optimizer_instantiated": False, "optimizer_step_calls": 0}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    if out.exists():
        raise SystemExit(f"REFUSE overwrite existing preflight directory: {out}")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    try:
        log(f"start {time.strftime('%FT%T%z')} out={out}")
        generic = git_state()
        log("read reference.json and verify input hashes")
        ref = hs.read_json(REFERENCE)
        ref_checks = reference_checks(ref)
        if not ref_checks["all_ok"]:
            raise RuntimeError("reference input SHA-256 mismatch")
        grid = hs.load_grid(GRID)
        pairs = hs.load_pairs(PAIRS)
        folds = pd.read_csv(FOLDS)
        log("validate grid/pairs")
        grid_info = hs.validate_grid(grid, folds)
        pair_info = hs.validate_pairs(grid, pairs)
        log("streaming history replay")
        rep = hs.replay_histories(grid, pairs)
        raw = rep["raw"]; sorted_counts = rep["sorted_counts"]
        if raw.shape != (28932, 60):
            raise RuntimeError(f"unexpected history shape {raw.shape}")
        target_counts = {(str(w), str(h)): int(n)
                         for w, h, n in pairs[pairs["is_target"]][["window_key", "host", "n_obs"]].itertuples(index=False, name=None)}
        log("build supervised history mapping from both prepared caches")
        mapped = hs.build_oof_history_mapping(PREPARED, OOF, target_counts, rep["lookup"])
        oof = mapped["oof"]; mapping = mapped["mapping"]
        measured = hs.fingerprints(raw, sorted_counts, mapping)
        expected = {"shape": ref["shape"], "counts_sha256": ref["counts_sha256"],
                    "sorted_sha256": ref["sorted_sha256"], "oof_to_history_sha256": ref["oof_to_history_sha256"]}
        fp_ok = all(measured[k] == expected[k] for k in expected)
        if not fp_ok:
            raise RuntimeError(f"fingerprints differ: measured={measured} expected={expected}")
        hw_stats = hs.stats_for_index(raw, sorted_counts)
        oof_stats = hs.overlap_stats(mapping, raw, sorted_counts, oof)
        stats_ok = (hw_stats == ref["host_windows"] and oof_stats["oof"] == ref["oof"]
                    and all(oof_stats["folds"][f] == ref["folds"][f] for f in ("fold_a", "fold_b")))
        if not stats_ok:
            raise RuntimeError("history statistics differ from reference")
        strict = hs.against_strict_v2(rep["lookup"], raw, STRICT)
        strict_ok = all(strict[f] == ref["against_strict_v2"][f] for f in ("fold_a", "fold_b"))
        if not strict_ok:
            raise RuntimeError("strict v2 temporal count comparison differs")
        log("write count matrix and mapping (no plaintext host list)")
        np.save(out / "history_counts.npy", raw)
        np.save(out / "history_sorted_counts.npy", sorted_counts)
        np.save(out / "oof_to_history.npy", mapping.astype("<i4"))
        write_target_rows_no_hosts(rep["target_rows"], out / "target_rows.csv")
        alignment = {
            "task": "129 cross-window sequence preflight",
            "grid": grid_info, "pairs": pair_info,
            "target_rows": 28932, "target_n_obs": int(pairs.loc[pairs.is_target, "n_obs"].sum()),
            "prepared_mapping": mapped["per_fold"],
            "fit_val_intersection": {f: mapped["per_fold"][f]["fit_val_intersection"] for f in ("fold_a", "fold_b")},
            "nodes": sum(mapped["per_fold"][f]["nodes"] for f in ("fold_a", "fold_b")) // 2,
            "supervised_rows": len(oof),
            "history_fingerprints": measured, "reference_fingerprints": expected,
            "fingerprints_ok": bool(fp_ok), "host_window_stats": hw_stats,
            "oof_stats": oof_stats["oof"], "fold_stats": oof_stats["folds"],
            "against_strict_v2": strict, "against_strict_v2_ok": bool(strict_ok),
            "host_names_serialized": False,
        }
        write_json(out / "alignment.json", alignment)

        # Full source-row shuffle: recover by keys; all three fingerprints stay equal.
        log("shuffled source rows recovery")
        gsh = grid.sample(frac=1.0, random_state=129).reset_index(drop=True)
        psh = pairs.sample(frac=1.0, random_state=130).reset_index(drop=True)
        reps = hs.replay_histories(gsh, psh)
        shuf_mapping = hs.build_oof_history_mapping(PREPARED, OOF, target_counts, reps["lookup"])["mapping"]
        shuf_ok = (hs.sha256_int32(reps["raw"]) == measured["counts_sha256"]
                   and hs.sha256_int32(reps["sorted_counts"]) == measured["sorted_sha256"]
                   and reps["lookup"] == rep["lookup"]
                   and hs.sha256_int32(shuf_mapping) == measured["oof_to_history_sha256"])
        if not shuf_ok:
            raise RuntimeError("shuffled source rows did not reproduce fingerprints/lookup")
        shuffle_info = {"grid_rows_shuffled": int(len(gsh)), "pair_rows_shuffled": int(len(psh)),
                        "counts_sorted_lookup_equal": True,
                        "shuffled_counts_sha256": hs.sha256_int32(reps["raw"]),
                        "shuffled_sorted_sha256": hs.sha256_int32(reps["sorted_counts"]),
                        "shuffled_oof_to_history_sha256": hs.sha256_int32(shuf_mapping),
                        "all_three_fingerprints_equal": True,
                        "note": "all three fingerprints recomputed from shuffled source rows and target lookup"}
        # fingerprints.json
        write_json(out / "fingerprints.json", {
            "measured": measured, "expected": expected, "match": bool(fp_ok),
            "shuffle": shuffle_info,
        })

        # Load one real target graph per fold for fault injection and small sample checks.
        log("fault injection on temporary copies (before model use)")
        graph_a, wa = load_graph_for_sample("fold_a")
        faults = fault_injection(graph_a, "fold_a", oof, rep["target_rows"], pairs, target_counts,
                                 rep["lookup"], raw, expected["counts_sha256"])
        write_json(out / "fault_injection.json", faults)
        if not faults["all_detected"]:
            raise RuntimeError(f"fault injection not fully detected: {faults}")

        log("build T/S/U and reference base models (seed 42)")
        models = {k: gs.build_sequence_model(k, 42) for k in ("T", "S", "U")}
        ref_g1 = gs.build_base("G1", 42); ref_ng = gs.build_base("G1_no_graph", 42)
        ref_g1.eval(); ref_ng.eval()
        init_grad = model_preflight(models, ref_g1, ref_ng)
        write_json(out / "init_grad.json", init_grad)

        log("real small-sample consistency (one held-out target graph per fold)")
        oof_by_window = {str(k): v for k, v in oof.groupby("window_key", sort=False)}
        sample_a = real_sample_check("fold_a", graph_a, grid, pairs, raw, rep["lookup"], target_counts,
                                     oof, mapping, models)
        del graph_a
        gc.collect()
        graph_b, wb = load_graph_for_sample("fold_b")
        sample_b = real_sample_check("fold_b", graph_b, grid, pairs, raw, rep["lookup"], target_counts,
                                     oof, mapping, models)
        del graph_b
        gc.collect()
        write_json(out / "real_small_sample.json", {"samples": [sample_a, sample_b],
                                                   "training_runs": 0})
        prior_failures = prior_failed_attempts(out)
        write_json(out / "failure_record.json", {"prior_failed_attempts": prior_failures,
                                                 "fault_injection": faults,
                                                 "training_runs": 0, "optimizer_step_calls": 0})

        log("run official sequence tests")
        test_logs = []
        test_rc = 0
        for tfile in ("tests/p2/test_host_sequence.py", "tests/p2/test_g1_sequence.py"):
            r = subprocess.run([sys.executable, "-B", tfile], cwd=str(ROOT), capture_output=True, text=True)
            test_rc = test_rc or r.returncode
            test_logs.append(f"===== {tfile} rc={r.returncode} =====\n{r.stdout}\n{r.stderr}")
        (out / "tests.log").write_text("\n".join(test_logs), encoding="utf-8")
        if test_rc != 0:
            raise RuntimeError("sequence tests failed; see tests.log")
        log("tests passed")

        # Manifest / outputs / checksums.
        code_files = ["scripts/p2/host_sequence.py", "scripts/p2/g1_sequence.py",
                      "scripts/p2/sequence_preflight.py", "tests/p2/test_host_sequence.py",
                      "tests/p2/test_g1_sequence.py", "scripts/p2/models.py",
                      "scripts/p2/m3_train.py", "scripts/p2/m3_features.py"]
        log("preflight checks complete; writing manifest and checksums")
        (out / "preflight.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        outputs = []
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "checksums.txt":
                outputs.append({"path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": sha(p)})
        manifest = {
            "task": "129 cross-window sequence and model preflight",
            "out_dir": str(out), "generated_at": time.strftime("%FT%T%z"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "git": generic,
            "commands": {"run": [sys.executable, "-B", "scripts/p2/sequence_preflight.py", "--out-dir", str(out)]},
            "training_runs": 0, "optimizer_step_calls": 0, "formal_training": 0,
            "scope": "read-only history construction; synthetic forward/backward without optimizer.step; small real-input consistency; no training",
            "reference": {"path": str(REFERENCE), "sha256": ref_checks["reference_json_sha256"],
                          "inputs": ref_checks["inputs"], "all_input_hashes_ok": ref_checks["all_ok"]},
            "code": {p: sha(ROOT / p) for p in code_files},
            "counts": {"grid": grid_info, "pairs": pair_info, "target_rows": 28932,
                       "history_shape": list(raw.shape), "history_counts_sha256": measured["counts_sha256"],
                       "history_sorted_sha256": measured["sorted_sha256"],
                       "oof_to_history_sha256": measured["oof_to_history_sha256"],
                       "history_npy": "history_counts.npy", "sorted_npy": "history_sorted_counts.npy",
                       "mapping_npy": "oof_to_history.npy", "target_rows_csv": "target_rows.csv"},
            "fingerprints": {"measured": measured, "expected": expected, "match": bool(fp_ok),
                             "stats": hw_stats, "oof_stats": oof_stats, "strict_v2": strict},
            "alignment": {"path": "alignment.json", "prepared_mapping": mapped["per_fold"],
                          "fit_val_intersection": {f: mapped["per_fold"][f]["fit_val_intersection"] for f in ("fold_a", "fold_b")}},
            "init_grad": {"path": "init_grad.json", "arms": {k: init_grad["arms"][k]["params"] for k in ("T", "S", "U")},
                          "initial_identity_ok": bool(init_grad["initial_identity"]["base_all_equal"] and init_grad["initial_identity"]["new_all_equal"])},
            "real_small_sample": {"path": "real_small_sample.json", "samples": [{"fold": s["fold"], "window_key": s["window_key"],
                                                                                 "n_flows": s["n_flows"], "n_hosts": s["n_hosts"],
                                                                                 "supervised_rows": s["supervised_rows"], "shapes": s["shapes"]} for s in (sample_a, sample_b)]},
            "fault_injection": {"path": "fault_injection.json", "all_detected": faults["all_detected"], "cases": faults["cases"]},
            "tests": {"log": "tests.log", "rc": test_rc},
            "failures": {"prior_failed_attempts": prior_failures,
                         "fault_injection_expected_rejections": faults["cases"]},
            "outputs": outputs, "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                                "machine": platform.machine(), "torch": torch.__version__,
                                                "numpy": np.__version__, "pandas": pd.__version__},
        }
        write_json(out / "manifest.json", manifest)
        files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "checksums.txt")
        (out / "checksums.txt").write_text("\n".join(f"{sha(p)}  {p.relative_to(out).as_posix()}" for p in files) + "\n", encoding="utf-8")
        print(f"done {time.strftime('%FT%T%z')} elapsed={manifest['elapsed_s']}s", flush=True)
        return 0
    except Exception as e:
        (out / "preflight.log").write_text("\n".join(log_lines + [f"ERROR {type(e).__name__}: {e}"]) + "\n", encoding="utf-8")
        try:
            write_json(out / "failure.json", {"stage": "preflight", "error_type": type(e).__name__,
                                              "message": str(e), "training_runs": 0,
                                              "optimizer_step_calls": 0})
        except Exception:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
