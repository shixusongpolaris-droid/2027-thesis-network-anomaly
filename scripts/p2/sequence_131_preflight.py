#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 131 — first optimizer update gate: task-scoped checks + preregistration.

Run before any formal 131 training:
    PYTHONPATH=. .venv/bin/python -B scripts/p2/sequence_131_preflight.py \
        --run-dir results/p2/sequence_131_<timestamp>

This entry never instantiates an optimizer step on the study data.  It validates
all 602 legal views in four complete task batches, all eight required negative
cases, legal positive forwards, three-seed factory/RNG behavior, frozen inputs
and baselines, then writes and freezes preregistration for 18 tasks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import g1_sequence as gs  # noqa: E402
from scripts.p2 import g3_122d as g122  # noqa: E402
from scripts.p2 import sequence_130 as s130  # noqa: E402
from scripts.p2 import sequence_131 as s  # noqa: E402
from scripts.p2 import synthetic_graph as sg  # noqa: E402

CFG = s.CFG
CFG_PATH = ROOT / "configs/p2/sequence_131.yaml"
TASKS_PATH = ROOT / CFG["tasks"]
PREV_130 = ROOT / "results/p2/sequence_130_20270101_0059"
PRIOR_129 = ROOT / "results/p2/sequence_129_20270101_0025"
REFERENCE_128 = ROOT / "results/audit_128/reference.json"
EXPECTED_129 = ROOT / "results/audit_129/expected.json"
EXPECTED_PY_129 = ROOT / "results/audit_129/expected.py"
AUDIT129_CHECKSUMS = ROOT / "results/audit_129/checksums.txt"
FREEZE_122D = ROOT / "results/p2/g3_122d/freeze.json"
BOUND_122D = ROOT / "results/p2/g3_122d/bound.json"
FOLD_CACHE_A = ROOT / "results/p2/m3_20261230_1400/prepared/fold_fold_a_prepared.pkl"
FOLD_CACHE_B = ROOT / "results/p2/m3_20261230_1400/prepared/fold_fold_b_prepared.pkl"
OOF_MANIFEST = ROOT / CFG["oof_manifest"]
HISTORY_COUNTS = ROOT / CFG["history_counts"]
PREPARED_CHECKSUMS = ROOT / "results/p2/m3_20261230_1400/prepared/prepared_checksums.txt"

FROZEN_122D_FILES = [
    "configs/p2/architecture.yaml", "configs/p2/g3_122d.yaml", "configs/p2/m4b_protocol.yaml",
    "scripts/p2/g3_122d.py", "scripts/p2/m4b_train_adapter.py",
    "scripts/p2/m4b_no_service_arch.py", "scripts/p2/m4b_arch.py",
    "scripts/p2/m4b_nograph_arch.py", "scripts/p2/m3_train.py", "scripts/p2/m3_models.py",
    "scripts/p2/m3_metrics.py", "scripts/p2/m3_features.py", "scripts/p2/models.py",
    "results/p2/g3_122d/bound.json", "results/p2/g3_122d/freeze.json",
]

CODE_CONFIG_FILES = [
    "configs/p2/sequence_131.yaml", "configs/p2/sequence_131_tasks.json",
    "configs/p2/architecture.yaml", "configs/p2/g3_122d.yaml", "configs/p2/m4b_protocol.yaml",
    "configs/p2/m3_folds.csv",
    "scripts/p2/sequence_131.py", "scripts/p2/sequence_131_preflight.py",
    "scripts/p2/sequence_131_train.py",
    "tests/p2/test_sequence_131.py", "tests/p2/test_sequence_130.py",
    "tests/p2/test_host_sequence.py", "tests/p2/test_g1_sequence.py",
    "scripts/p2/sequence_130.py", "scripts/p2/g1_sequence.py", "scripts/p2/host_sequence.py",
    "scripts/p2/sequence_130_preflight.py",
    "scripts/p2/g3_122d.py", "scripts/p2/m4b_train_adapter.py",
    "scripts/p2/m4b_no_service_arch.py", "scripts/p2/m4b_arch.py",
    "scripts/p2/m4b_nograph_arch.py", "scripts/p2/m3_models.py", "scripts/p2/m3_metrics.py",
    "scripts/p2/m3_train.py", "scripts/p2/m3_features.py", "scripts/p2/m3_common.py",
    "scripts/p2/models.py", "scripts/p2/synthetic_graph.py",
]

DOC_FILES = [
    "docs/128-下一阶段计划-G1跨窗时序增量验证.md",
    "docs/130A-训练前输入校验与随机状态独立验收.md",
    "docs/131-DeepSeek任务书-跨窗模型配对训练与开跑条件.md",
    "docs/127-DeepSeek与GPT实验分工及交付约定.md",
]


class PreflightError(RuntimeError):
    pass


def sha(path: Path) -> str:
    return s.sha256_file(path)


def read_json(path: Path) -> Any:
    return s.read_json(path)


def write_json(path: Path, obj: Any) -> None:
    s.write_json(path, obj)


def git_state() -> Dict[str, Any]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                          capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], cwd=str(ROOT),
                            capture_output=True, text=True).stdout.splitlines()
    return {"head": head, "status_short": status}


def verify_shasum_file(base: Path, filename: str = "checksums.txt") -> List[Dict[str, Any]]:
    rows = []
    for line in (base / filename).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        actual = sha(base / name.strip())
        rows.append({"file": name.strip(), "expected": digest, "actual": actual,
                     "ok": actual == digest})
    return rows


def context_host_pair(view: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
    e = view["edge_index_dict"][("flow", "to", "host")]
    n = int(view["x_dict"]["flow"].shape[0])
    src = e[1, :n].detach().cpu().numpy().astype(np.int64)
    sup = np.asarray(view["supervised"].detach().cpu().numpy(), dtype=bool)
    ctx = np.flatnonzero(~sup)
    for a in range(len(ctx)):
        i = int(ctx[a])
        for b in range(a + 1, len(ctx)):
            j = int(ctx[b])
            if int(src[i]) != int(src[j]):
                return i, j
    return None


def swap_context_hosts(view: Mapping[str, Any], pair: Tuple[int, int]) -> Dict[str, Any]:
    i, j = int(pair[0]), int(pair[1])
    fh = view["edge_index_dict"][("flow", "to", "host")]
    old_i, old_j = int(fh[1, i]), int(fh[1, j])
    if old_i == old_j:
        raise RuntimeError("context host pair has identical hosts")
    fh[1, i] = old_j
    fh[1, j] = old_i
    view["edge_index_dict"][("host", "rev_to", "flow")] = torch.stack([fh[1], fh[0]], dim=0)
    return {"flow_a": i, "flow_b": j, "host_node_a": old_i, "host_node_b": old_j}


def write_preflight_log(path: Path, lines: Sequence[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def freeze_key(path: Path) -> str:
    """Store repo-relative keys when possible, otherwise an absolute path."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    if run_dir.exists():
        raise SystemExit(f"REFUSE overwrite existing run directory: {run_dir}")
    run_dir.mkdir(parents=True)
    log_lines: List[str] = []
    checks: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    def must(name: str, ok: Any, detail: Any = None) -> None:
        passed = bool(ok)
        checks.append({"name": name, "passed": passed, "detail": detail})
        if not passed:
            raise PreflightError(f"preflight check failed: {name}: {detail}")

    stage = "start"
    try:
        torch.set_num_threads(int(CFG["recipe"]["torch_threads"]))
        log(f"start {time.strftime('%FT%T%z')} run_dir={run_dir}")
        git = git_state()
        tasks_info = s.load_task_manifest()
        tasks = tasks_info["tasks"]
        log(f"task manifest: {len(tasks)} tasks, pilot={sum(t.batch=='pilot' for t in tasks)}")

        # --- Input, code and reference hashes ---------------------------------
        stage = "input_hashes"
        log("hash code/config/docs and verify 122D freeze guard + prepared cache")
        code_hashes = {}
        for rel in CODE_CONFIG_FILES + DOC_FILES:
            p = ROOT / rel
            must("exists:" + rel, p.is_file())
            code_hashes[rel] = sha(p)
        g122.guard()
        checks.append({"name": "122d.guard", "passed": True,
                       "detail": {"frozen_files": len(read_json(FREEZE_122D)["hashes"]),
                                  "prepared_checksums_verified": True}})
        prev_shas = verify_shasum_file(PREV_130)
        must("130_0059.checksums", all(r["ok"] for r in prev_shas) and len(prev_shas) == 12,
             {"files": len(prev_shas), "bad": [r for r in prev_shas if not r["ok"]]})
        prev_manifest = read_json(PREV_130 / "manifest.json")
        prev_code = {}
        for rel, want in prev_manifest.get("code_and_config_hashes", {}).items():
            actual = sha(ROOT / rel)
            prev_code[rel] = {"expected": want, "actual": actual, "ok": actual == want}
        must("130_0059.code_hashes", all(v["ok"] for v in prev_code.values()), prev_code)

        audit_lines = {}
        for line in AUDIT129_CHECKSUMS.read_text(encoding="utf-8").splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                audit_lines[parts[1].strip()] = parts[0].strip()
        must("audit129.expected_json", audit_lines.get("expected.json") == s130.EXPECTED_AUDIT129_JSON_SHA256
             and sha(EXPECTED_129) == s130.EXPECTED_AUDIT129_JSON_SHA256)
        must("audit129.expected_py", audit_lines.get("expected.py") == s130.EXPECTED_AUDIT129_EXPECTED_PY_SHA256
             and sha(EXPECTED_PY_129) == s130.EXPECTED_AUDIT129_EXPECTED_PY_SHA256)
        freeze_122d = read_json(FREEZE_122D)
        must("122d.bound_hash", sha(BOUND_122D) == s130.EXPECTED_BOUND_SHA256
             and freeze_122d["hashes"].get("results/p2/g3_122d/bound.json") == s130.EXPECTED_BOUND_SHA256)
        ref = read_json(REFERENCE_128)
        ref_inputs = {}
        for rel, want in ref["inputs"].items():
            actual = sha(ROOT / rel)
            ref_inputs[rel] = {"expected": want, "actual": actual, "ok": actual == want}
        must("audit128.inputs", all(v["ok"] for v in ref_inputs.values()) and len(ref_inputs) == 8,
             ref_inputs)
        raw = np.load(HISTORY_COUNTS, allow_pickle=False)
        must("129.history_counts", raw.shape == (28932, 60)
             and s130.sha256_int32(raw) == ref["counts_sha256"],
             {"shape": list(raw.shape), "sha256": s130.sha256_int32(raw)})
        sorted_arr = np.load(PRIOR_129 / "history_sorted_counts.npy", allow_pickle=False)
        map_arr = np.load(PRIOR_129 / "oof_to_history.npy", allow_pickle=False)
        must("129.history_sorted", sorted_arr.shape == (28932, 60)
             and s130.sha256_int32(sorted_arr) == ref["sorted_sha256"])
        must("129.oof_mapping", map_arr.shape == (704192,)
             and s130.sha256_int32(map_arr) == ref["oof_to_history_sha256"])
        prepared = {}
        for line in PREPARED_CHECKSUMS.read_text(encoding="utf-8").splitlines():
            digest, name = line.split(maxsplit=1)
            p = PREPARED_CHECKSUMS.parent / name.strip()
            actual = sha(p)
            prepared[name.strip()] = {"expected": digest, "actual": actual, "ok": actual == digest}
        must("m3.prepared_checksums", all(v["ok"] for v in prepared.values()),
             {"files": prepared, "index_sha256": sha(PREPARED_CHECKSUMS)})
        expected = read_json(EXPECTED_129)
        bound = read_json(BOUND_122D)
        must("expected.windows", len(expected["windows"]) == 301
             and int(sum(v["hosts"] for v in expected["windows"].values())) == 28932
             and int(sum(v["nodes"] for v in expected["windows"].values())) == 837374
             and int(sum(v["supervised"] for v in expected["windows"].values())) == 704192)
        log("verify prepared data via 122D load, build four complete task batches")

        # --- All 602 legal views in four complete batches ---------------------
        stage = "full_batch_validation"
        data, man = s.load_all_data()
        oof_ref = s.build_oof_reference(man, expected)
        task_a = s.get_task(tasks, "seed42_T_fold_a")
        task_b = s.get_task(tasks, "seed42_T_fold_b")
        batches_a = s.build_task_batches(task_a, data, man, raw, expected, bound, oof_ref)
        batches_b = s.build_task_batches(task_b, data, man, raw, expected, bound, oof_ref)
        guard_a = s.TaskGuard(task_a, bound, batches_a.fit_bindings, batches_a.val_bindings)
        guard_b = s.TaskGuard(task_b, bound, batches_b.fit_bindings, batches_b.val_bindings)
        batch_rows = []
        total_nodes = total_sup = total_ctx = total_hosts = 0
        for fold, guard, batches_obj in (("fold_a", guard_a, batches_a), ("fold_b", guard_b, batches_b)):
            for split in ("fit", "val"):
                prepared_batch = s.check_task_batch(
                    fold, split, bound, guard.orders[split], guard.bindings[split],
                    complete=True, finite_check=True)
                info = batches_obj.view_info[split]
                total_nodes += int(info["nodes"]); total_sup += int(info["supervised"])
                total_ctx += int(info["nodes"]) - int(info["supervised"])
                total_hosts += int(info["hosts"])
                rec = {"fold": fold, "split": split, "n_windows": len(prepared_batch),
                       "nodes": int(info["nodes"]), "supervised": int(info["supervised"]),
                       "context": int(info["nodes"]) - int(info["supervised"]),
                       "hosts": int(info["hosts"]),
                       "order_sha256": guard.check_epoch_order(split)["order_sha256"],
                       "all_valid": True}
                batch_rows.append(rec)
                log(f"  {fold}/{split}: {len(prepared_batch)} windows, nodes={info['nodes']}, sup={info['supervised']}")
        unique_windows = {b.window_key for g in (guard_a, guard_b) for split in ("fit", "val") for b in g.bindings[split]}
        must("full.602", len(batch_rows) == 4 and sum(r["n_windows"] for r in batch_rows) == 602
             and unique_windows == set(expected["windows"])
             and (total_nodes, total_sup, total_ctx, total_hosts) == (1674748, 1408384, 266364, 57864),
             {"batches": batch_rows, "unique_windows": len(unique_windows),
              "nodes": total_nodes, "supervised": total_sup, "context": total_ctx, "hosts": total_hosts})
        key_stats = s.fold_key_stats(man)
        must("oof.keys", key_stats["fold_key_intersection"] == 0
             and key_stats["fold_rows"] == {"fold_a": 227699, "fold_b": 476493}
             and key_stats["total_rows"] == 704192,
             key_stats)
        # The two same-window pairs used by the fold-mixup negative test.
        must("order.same_window_pairs",
             guard_a.orders["val"].windows == guard_b.orders["fit"].windows
             and guard_a.orders["fit"].windows == guard_b.orders["val"].windows,
             {"a_val_eq_b_fit": guard_a.orders["val"].windows == guard_b.orders["fit"].windows,
              "a_fit_eq_b_val": guard_a.orders["fit"].windows == guard_b.orders["val"].windows})

        # --- Integrated training-entry negative and positive tests ------------
        stage = "training_entry_probes"
        log("run training-entry probes: 4 original + 4 extra negatives, legal positives")
        probe_model = s130.build_sequence_model("T", 42)
        probe_opt = s.CountingAdam(probe_model.parameters(), lr=float(CFG["recipe"]["lr"]),
                                   weight_decay=float(CFG["recipe"]["weight_decay"]))
        trainer_a = s.Sequence131Trainer(task_a, guard_a, probe_model, probe_opt,
                                         torch_threads=int(CFG["recipe"]["torch_threads"]))
        trainer_b = s.Sequence131Trainer(task_b, guard_b, probe_model, probe_opt,
                                         torch_threads=int(CFG["recipe"]["torch_threads"]))
        pre_counter = s.ForwardPreCounter(probe_model)
        positives = {}
        for tag, guard, trainer, bs in (
                ("fold_a_val", guard_a, trainer_a, guard_a.bindings["val"]),
                ("fold_b_val", guard_b, trainer_b, guard_b.bindings["val"])):
            guard.reset_pass("val")
            pre_counter.reset()
            before_opt = probe_opt.step_calls
            sup_logits, step = trainer.forward_only("val", 0, bs[0])
            passed = bool(pre_counter.calls > 0 and probe_opt.step_calls == before_opt
                          and bool(torch.isfinite(sup_logits).all()))
            positives[tag] = {"window_key": step.window_key, "pre_forward_calls": pre_counter.calls,
                              "optimizer_steps": probe_opt.step_calls - before_opt,
                              "finite": bool(torch.isfinite(sup_logits).all()), "passed": passed}
            must("positive." + tag, passed, positives[tag])
        log(f"  legal positive forwards: {positives}")

        cases: List[Dict[str, Any]] = []

        def run_negative(case: str, expected_detector: str, split: str, position: int,
                         binding: s130.WindowBinding, *,
                         order_override: Optional[s130.ForwardOrder] = None,
                         extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            pre_counter.reset()
            opt_before = probe_opt.step_calls
            guard_a.reset_pass(split)
            try:
                trainer_a.train_step(1, position, binding, split=split, order_override=order_override)
            except s130.InputBindingError as exc:
                calls = pre_counter.calls
                opt_delta = probe_opt.step_calls - opt_before
                rec = {"case": case, "detector": exc.detector, "expected_detector": expected_detector,
                       "message": str(exc), "window_key": exc.window_key, "detail": exc.detail,
                       "pre_forward_calls": int(calls), "optimizer_steps": int(opt_delta),
                       "passed": bool(exc.detector == expected_detector and calls == 0 and opt_delta == 0)}
                if extra:
                    rec.update(extra)
                return rec
            raise PreflightError(f"negative case was not rejected: {case}")

        # 1) supervision mask bit flip on an actual built view
        c1 = s130.clone_window_binding(guard_a.bindings["val"][0])
        c1.view["supervised"][0] = ~c1.view["supervised"][0]
        cases.append(run_negative("supervised_mask", "supervised_slice", "val", 0, c1))
        # 2) swap two context flows across different source hosts
        c2 = s130.clone_window_binding(guard_a.bindings["val"][0])
        pair = context_host_pair(c2.view)
        if pair is None:
            raise PreflightError("no context host pair available")
        swap_detail = swap_context_hosts(c2.view, pair)
        cases.append(run_negative("context_host_swap", "flow_host_mapping", "val", 0, c2,
                                  extra={"swap": swap_detail}))
        # 3) change one history count after full validation, just before use
        c3 = s130.clone_window_binding(guard_a.bindings["val"][0])
        c3.history_raw = c3.history_raw.copy()
        before_count = int(c3.history_raw[0, 0]); c3.history_raw[0, 0] = before_count + 1
        cases.append(run_negative("history_count", "history_counts_sha", "val", 0, c3,
                                  extra={"count_change": {"row": 0, "col": 0,
                                                          "before": before_count, "after": before_count + 1}}))
        # 4) swap two actual target windows in the forward order
        cases.append(run_negative("forward_order", "forward_order", "val", 0,
                                  guard_a.bindings["val"][1]))
        # 5) other-fold training batch masquerading as this fold's validation
        other_fit = s130.clone_window_binding(guard_b.bindings["fit"][0])
        batch_detector = None
        try:
            s.check_task_batch("fold_a", "val", bound, guard_a.orders["val"],
                               guard_b.bindings["fit"], complete=True)
        except s130.InputBindingError as exc:
            batch_detector = exc.detector
        cases.append(run_negative("other_fold_fit_as_val", "task_scope", "val", 0, other_fit,
                                  extra={"full_batch_detector": batch_detector,
                                         "full_batch_rejected": batch_detector is not None}))
        # 6) only fold/use fields changed, original components retained
        fake = s130.clone_window_binding(guard_b.bindings["fit"][0])
        fake.fold = "fold_a"; fake.split = "val"; fake.oof_fold = "fold_a"
        cases.append(run_negative("fold_fields_only", "task_bound_components", "val", 0, fake))
        # 7) order metadata from the other fold/split, same window list
        wrong_order = guard_b.orders["val"]  # fold_b/val; same windows+target orders as fold_a/fit
        cases.append(run_negative("order_metadata_wrong_fold", "task_schedule", "fit", 0,
                                  guard_a.bindings["fit"][0], order_override=wrong_order))
        # 8) fractional supervision position added to a real validation item
        frac = s130.clone_window_binding(guard_a.bindings["val"][0])
        frac.item["sup_idx"] = frac.item["sup_idx"].double() + 0.5
        cases.append(run_negative("fractional_sup_idx", "dtype_sup_idx", "val", 0, frac))

        for c in cases:
            must("negative." + c["case"], c["passed"], c)
        must("negative.all", all(c["passed"] for c in cases) and len(cases) == 8)
        legal = {"complete_batches": batch_rows, "positive_forwards": positives,
                 "all_batches_accepted": True}
        must("probes.optimizer_zero", probe_opt.step_calls == 0,
             {"optimizer_step_calls": probe_opt.step_calls})
        pre_counter.detach(); trainer_a.detach(); trainer_b.detach()
        negative_payload = {
            "cases": cases, "legal_positive": legal,
            "optimizer_step_calls": int(probe_opt.step_calls), "training_runs": 0,
            "note": "probe model/optimizer only; all eight rejections had zero pre-forward calls and zero optimizer steps",
        }
        write_json(run_dir / "negative_tests.json", negative_payload)
        log(f"  negatives rejected: {[(c['case'], c['detector']) for c in cases]}")

        # --- Three-seed factory / post-base RNG validation --------------------
        stage = "factory_validation"
        log("validate three-seed base weights, post-base CPU RNG and two consecutive zero-history forwards")
        q = sg.multi_neighbor_graph(flow_dim=99, seed=11)
        qx, qe = q.x_dict, q.edges("legacy")
        q_idx = torch.tensor(q.src_idx, dtype=torch.long) % 3
        zero_hist = torch.zeros((3, 60), dtype=torch.float32)
        factory_rows = []
        expected_rng = {}
        expected_init = {}
        for seed in tasks_info["seeds"]:
            ref_g1, state_g1 = s130.build_historical_base("G1", seed)
            ref_ng, state_ng = s130.build_historical_base("G1_no_graph", seed)
            must(f"factory.{seed}.ref_state_equal", torch.equal(state_g1, state_ng),
                 {"g1": s130.rng_digest(state_g1), "no_graph": s130.rng_digest(state_ng)})
            if seed == 42:
                must("factory.seed42_rng_reference",
                     s130.rng_digest(state_g1) == expected.get("post_base_cpu_rng_sha256_seed42"),
                     {"actual": s130.rng_digest(state_g1),
                      "expected": expected.get("post_base_cpu_rng_sha256_seed42")})
            expected_rng[str(seed)] = s130.rng_digest(state_g1)
            models = {}
            build_rng = {}
            for arm in s.MODELS:
                m = s130.build_sequence_model(arm, seed)
                build_rng[arm] = s130.rng_digest(torch.get_rng_state())
                models[arm] = m
            for arm in s.MODELS:
                base_ref = ref_g1 if arm in ("T", "S") else ref_ng
                state = state_g1 if arm in ("T", "S") else state_ng
                m = models[arm]
                base_equal = (set(m.base.state_dict().keys()) == set(base_ref.state_dict().keys())
                              and all(torch.equal(m.base.state_dict()[k], v) for k, v in base_ref.state_dict().items()))
                rng_equal = build_rng[arm] == s130.rng_digest(state)
                base_ref.train(); m.train()
                with torch.no_grad():
                    torch.set_rng_state(state); ref_o1 = base_ref(qx, qe); ref_o2 = base_ref(qx, qe)
                    ref_end = torch.get_rng_state().clone()
                    torch.set_rng_state(state); seq_o1 = m(qx, qe, zero_hist, q_idx); seq_o2 = m(qx, qe, zero_hist, q_idx)
                    seq_end = torch.get_rng_state().clone()
                d1 = float((ref_o1 - seq_o1).abs().max()); d2 = float((ref_o2 - seq_o2).abs().max())
                end_equal = torch.equal(ref_end, seq_end)
                init_hash = s.state_dict_sha256(m.state_dict())
                expected_init[f"{seed}_{arm}"] = init_hash
                pc = gs.parameter_counts(m)
                params_ok = pc["base"] == 91109 and pc["new_total"] == 520 and pc["total"] == 91629
                passed = bool(base_equal and rng_equal and d1 <= 1e-7 and d2 <= 1e-7 and end_equal and params_ok)
                row = {"seed": int(seed), "arm": arm, "base_weights_equal": base_equal,
                       "rng_after_build": build_rng[arm], "rng_equal_reference": rng_equal,
                       "params": pc, "params_ok": params_ok,
                       "zero_history_first_max_abs_diff": d1,
                       "zero_history_second_max_abs_diff": d2,
                       "end_rng_equal_reference": end_equal,
                       "end_rng_sha256": s130.rng_digest(seq_end),
                       "initial_state_sha256": init_hash, "passed": passed}
                factory_rows.append(row)
                must(f"factory.{seed}.{arm}", passed, row)
                log(f"  factory seed={seed} arm={arm} passed={passed} rng={build_rng[arm][:12]} init={init_hash[:12]}")
        factory_payload = {"rows": factory_rows, "expected_rng_by_seed": expected_rng,
                           "expected_initial_state_sha256_by_seed_arm": expected_init,
                           "synthetic_graph": {"flows": int(q.n_flows), "hosts": int(q.n_hosts),
                                              "services": int(q.n_services)},
                           "note": "independent preflight instances; not formal task RNG"}
        write_json(run_dir / "factory_validation.json", factory_payload)

        # --- Baseline replay file hashes and alignment ------------------------
        stage = "baseline_checks"
        log("verify and align six 122D baseline prediction files (hashes already guarded)")
        baseline_rows = []
        for seed in tasks_info["seeds"]:
            for arm in ("P", "N"):
                path = g122.baseline(arm, seed)
                rel = str(path)
                df = pd.read_parquet(ROOT / rel)
                aligned = g122.align(df, man)
                actual = sha(ROOT / rel)
                want = freeze_122d["hashes"].get(rel)
                rec = {"arm": arm, "seed": int(seed), "path": rel, "sha256": actual,
                       "freeze_sha256": want, "hash_ok": actual == want,
                       "rows": int(len(aligned)),
                       "folds": aligned.groupby("fold").size().astype(int).to_dict(),
                       "candidate": sorted(set(aligned["candidate"].astype(str))),
                       "keys_aligned_to_m3": True, "probabilities_valid": True}
                baseline_rows.append(rec)
                must(f"baseline.{arm}.{seed}", rec["hash_ok"] and rec["rows"] == 704192, rec)
                log(f"  baseline {arm} seed={seed}: {rec['rows']} rows, hash_ok={rec['hash_ok']}")
        baseline_payload = {"rows": baseline_rows, "all_ok": True,
                            "note": "P = G1 replayed baseline; N = independent no-graph baseline"}
        write_json(run_dir / "baseline_summary.json", baseline_payload)

        # --- Sample keys ------------------------------------------------------
        stage = "sample_keys"
        log("write sample_keys.csv.gz (704,192 M3 OOF keys, no host names)")
        sample_keys_path = run_dir / "sample_keys.csv.gz"
        man.to_csv(sample_keys_path, index=False, compression="gzip")
        sample_keys_sha = sha(sample_keys_path)
        sample_keys_info = {"path": "sample_keys.csv.gz", "sha256": sample_keys_sha,
                            "rows": int(len(man)), "columns": list(man.columns),
                            "unique_keys": int(key_stats["unique_keys"]),
                            "folds": key_stats["fold_rows"],
                            "note": "all M3 OOF keys/metadata; no host identifiers"}
        must("sample_keys", len(man) == 704192 and key_stats["unique_keys"] == 704192, sample_keys_info)

        # --- Regression tests -------------------------------------------------
        stage = "unit_tests"
        log("run regression tests")
        test_files = ["tests/p2/test_host_sequence.py", "tests/p2/test_g1_sequence.py",
                      "tests/p2/test_sequence_130.py", "tests/p2/test_sequence_131.py"]
        test_logs = []
        test_rc = 0
        for tfile in test_files:
            r = subprocess.run([sys.executable, "-B", tfile], cwd=str(ROOT),
                               capture_output=True, text=True)
            test_rc = test_rc or r.returncode
            test_logs.append(f"===== {tfile} rc={r.returncode} =====\n{r.stdout}\n{r.stderr}")
        tests_log_path = run_dir / "tests.log"
        tests_log_path.write_text("\n".join(test_logs), encoding="utf-8")
        must("tests.regression", test_rc == 0 and tests_log_path.is_file(),
             {"rc": int(test_rc), "files": test_files})
        log("regression tests passed")

        # --- Preregistration and freeze --------------------------------------
        stage = "preregistration"
        env = {"python": sys.version.split()[0], "platform": platform.platform(),
               "machine": platform.machine(), "torch": torch.__version__,
               "numpy": np.__version__, "pandas": pd.__version__, "yaml": yaml.__version__,
               "torch_threads": int(CFG["recipe"]["torch_threads"]),
               "device": CFG["recipe"]["device"], "dtype": CFG["recipe"]["dtype"]}
        tasks_copy = run_dir / "tasks.json"
        shutil.copyfile(TASKS_PATH, tasks_copy)
        preflight_checks_path = run_dir / "preflight_checks.json"
        write_json(preflight_checks_path, {
            "checks": checks, "all_passed": all(c["passed"] for c in checks),
            "full_batches": batch_rows, "total_views": 602, "unique_windows": 301,
            "key_stats": key_stats, "input_hashes": ref_inputs,
            "prepared_hashes": prepared, "code_config_hashes": code_hashes,
            "git": git, "environment": env,
        })
        prereg = {
            "task": "131 cross-window paired training preregistration",
            "created": time.strftime("%FT%T%z"),
            "run_dir": str(run_dir),
            "protocol": {"plan": "docs/128", "acceptance": "docs/130A", "task": "docs/131"},
            "git": git,
            "environment": env,
            "seeds": tasks_info["seeds"], "folds": tasks_info["folds"], "models": tasks_info["models"],
            "tasks": [t.as_dict() for t in tasks],
            "task_order": [t.task_id for t in tasks],
            "pilot_tasks": [t.task_id for t in tasks if t.batch == "pilot"],
            "rest_tasks": [t.task_id for t in tasks if t.batch == "rest"],
            "recipe": CFG["recipe"], "acceptance": CFG["acceptance"],
            "data": {
                "prepared": CFG["prepared"], "oof_manifest": CFG["oof_manifest"],
                "history_counts": CFG["history_counts"], "expected": CFG["expected"],
                "bound": CFG["bound"], "freeze_122d": CFG["freeze_122d"],
                "prepared_checksums_sha256": sha(PREPARED_CHECKSUMS),
                "history_counts_sha256": ref["counts_sha256"],
                "expected_sha256": sha(EXPECTED_129), "bound_sha256": sha(BOUND_122D),
                "freeze_122d_sha256": sha(FREEZE_122D),
            },
            "sample_keys": sample_keys_info,
            "baseline_predictions": baseline_payload,
            "factory_validation": {"path": "factory_validation.json",
                                   "expected_rng_by_seed": expected_rng,
                                   "expected_initial_state_sha256_by_seed_arm": expected_init},
            "negative_tests": {"path": "negative_tests.json", "count": len(cases), "all_rejected": True},
            "full_batch_checks": {"path": "preflight_checks.json", "total_views": 602,
                                  "unique_windows": 301, "batches": batch_rows},
            "code_and_config_hashes": {**code_hashes, **{rel: sha(ROOT / rel) for rel in DOC_FILES}},
            "input_hashes": {"reference_inputs": ref_inputs, "prepared": prepared,
                             "0059_checksums": prev_shas, "122d_freeze_files": len(freeze_122d["hashes"])},
            "tests": {"path": "tests.log", "files": test_files, "rc": int(test_rc)},
            "budget": {"total_formal_runs": 18, "pilot_runs": 6, "rest_runs": 12,
                       "optimizer_steps": "one per fit target window per epoch",
                       "stop_on_technical_failure": True},
        }
        prereg_path = run_dir / "preregistration.json"
        write_json(prereg_path, prereg)
        log("preregistration written; freezing code/config/input/baseline/prereg hashes")

        freeze_paths = set(CODE_CONFIG_FILES + DOC_FILES)
        freeze_paths.update(["results/audit_128/reference.json", "results/audit_129/expected.json",
                             "results/audit_129/expected.py", "results/audit_129/checksums.txt",
                             "results/p2/g3_122d/bound.json", "results/p2/g3_122d/freeze.json",
                             "results/p2/m3_20261230_1400/prepared/prepared_checksums.txt",
                             "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz",
                             "results/p2/m3_20261230_1400/prepared/fold_fold_a_prepared.pkl",
                             "results/p2/m3_20261230_1400/prepared/fold_fold_b_prepared.pkl",
                             "results/p2/m3_20261230_1400/prepared/fold_fold_a_meta.json",
                             "results/p2/m3_20261230_1400/prepared/fold_fold_b_meta.json",
                             "results/p2/sequence_129_20270101_0025/history_counts.npy",
                             "results/p2/sequence_129_20270101_0025/history_sorted_counts.npy",
                             "results/p2/sequence_129_20270101_0025/oof_to_history.npy",
                             "results/p2/sequence_129_20270101_0025/target_rows.csv",
                             "configs/p2/m3_folds.csv"])
        freeze_paths.update(str(r["path"]) for r in baseline_rows)
        freeze_paths.update(
            str(p.relative_to(ROOT)) for p in PREV_130.rglob("*") if p.is_file()
        )
        run_files = ["tasks.json", "sample_keys.csv.gz", "preflight_checks.json",
                     "negative_tests.json", "factory_validation.json", "baseline_summary.json",
                     "tests.log", "preregistration.json", "preflight.log"]
        freeze_hashes = {}
        for rel in sorted(freeze_paths):
            p = ROOT / rel
            if not p.is_file():
                raise PreflightError(f"freeze file missing: {rel}")
            freeze_hashes[rel] = sha(p)
        # preflight.log must be final before its hash is frozen.
        log("writing preflight.log and freeze.json")
        write_preflight_log(run_dir / "preflight.log", log_lines)
        for rel in run_files:
            p = run_dir / rel
            if not p.is_file():
                raise PreflightError(f"run evidence missing before freeze: {rel}")
            freeze_hashes[freeze_key(p)] = sha(p)
        freeze = {"version": "131", "created": time.strftime("%FT%T%z"),
                  "run_dir": str(run_dir), "git": git,
                  "preregistration_sha256": sha(prereg_path),
                  "preregistration_path": "preregistration.json",
                  "task_manifest": "configs/p2/sequence_131_tasks.json",
                  "n_tasks": len(tasks), "hashes": freeze_hashes,
                  "note": "all listed files must remain byte-identical throughout formal training"}
        freeze_path = run_dir / "freeze.json"
        write_json(freeze_path, freeze)
        # initial checksum list; the driver rewrites it after adding task outputs
        try:
            from scripts.p2.sequence_131_train import write_checksums
            write_checksums(run_dir)
        except Exception:
            pass
        print(f"FREEZE_OK {sha(freeze_path)} files={len(freeze_hashes)} elapsed={round(time.perf_counter()-t0,2)}s",
              flush=True)
        return 0
    except Exception as exc:
        log(f"ERROR {type(exc).__name__}: {exc}")
        write_preflight_log(run_dir / "preflight.log", log_lines)
        try:
            write_json(run_dir / "failure.json", {
                "stage": stage, "error_type": type(exc).__name__, "message": str(exc),
                "failed_checks": [c for c in checks if not c["passed"]],
                "training_runs": 0, "optimizer_step_calls": 0,
            })
        except Exception:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
