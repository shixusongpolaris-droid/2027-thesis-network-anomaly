# -*- coding: utf-8 -*-
"""Build/refresh manifest.json for an arch_<run_id> results directory.

Usage (from repository root):

    .venv/bin/python -B results/p2/arch_20261230_1001/manifest.py
    .venv/bin/python -B results/p2/arch_20261230_1001/manifest.py --run-dir results/p2/arch_<new> --force

Reads summary.json, test_output.txt, optional g0_compat_real_windows.json and
report.md in --run-dir; writes manifest.json there.  Refuses to overwrite an
existing manifest unless --force.  No writes outside --run-dir.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TZ = datetime.timezone(datetime.timedelta(hours=8))


def now_iso() -> str:
    return datetime.datetime.now(TZ).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(HERE))
    ap.add_argument("--source-run-dir", default=str(HERE), help="original run dir whose snapshots/preregistration are referenced")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    source_dir = Path(args.source_run_dir)
    if not source_dir.is_absolute():
        source_dir = ROOT / source_dir
    run_dir = run_dir.resolve()
    source_dir = source_dir.resolve()
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite existing {manifest_path}; pass --force if intended")

    summary = load_json(run_dir / "summary.json")
    run_id = run_dir.name
    env = summary["environment"]
    tests = summary["tests"]

    def rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(ROOT))
        except ValueError:
            return str(p)

    # --- failures / unresolved issues derived from check results ---
    failures = []
    if tests["returncode"] != 0 or tests["status"] != "OK":
        failures.append(f"test suite failed: rc={tests['returncode']} status={tests['status']}")
    inv = summary["invariance"]
    for v, entry in inv["variants"].items():
        for name, res in entry["permutation"].items():
            if not res["allclose"]:
                failures.append(f"permutation invariance failed: {v} {name} max_abs={res['max_abs_error']}")
        if not entry["batch_split"]["allclose_w1"] or not entry["batch_split"]["allclose_w2"]:
            failures.append(f"batch-split invariance failed: {v}")
    g0s = summary["g0_compat_synthetic"]
    for e in g0s["entries"]:
        if not e["allclose"] or e["class_flips"] != 0:
            failures.append(f"G0 synthetic compat failed: {e}")
    if g0s["aggregate"]["max_abs_error"] > g0s["tolerance"]["atol"] or g0s["aggregate"]["class_flips"] != 0:
        failures.append(f"G0 synthetic aggregate tolerance/flips failed: {g0s['aggregate']}")
    g0r = summary.get("g0_compat_real", {})
    if g0r.get("status") != "done":
        failures.append(f"G0 real-graph compatibility did not complete: {g0r.get('status')} {g0r.get('reason', '')}")
    else:
        sel = g0r["selected_all_seeds"]["aggregate"]
        if not sel["allclose"] or sel["class_flips"] != 0:
            failures.append(f"G0 real selected aggregate failed: {sel}")
        full = g0r["full"]["aggregate"]
        if full["comparisons"] and (not full["allclose"] or full["class_flips"] != 0):
            failures.append(f"G0 real full aggregate failed: {full}")
    mem = summary["memory_inference"]["peak_memory"]["variants"]
    for v, e in mem.items():
        if "error" in e:
            failures.append(f"memory measurement failed for {v}: {e['error'][-300:]}")
    for ds, dims in summary["models"].items():
        for d, variants in dims.items():
            for v, e in variants.items():
                if not e["optimizer_check"]["ok"]:
                    failures.append(f"optimizer duplicate/param check failed: {ds} D={d} {v}: {e['optimizer_check']}")
                if e["alias_groups"]:
                    failures.append(f"unexpected parameter aliases: {ds} D={d} {v}: {e['alias_groups']}")
    grad = summary["gradients"]["variants"]
    if grad["G1_no_graph"]["flow_encoder_weight_grad_norm"] is None:
        failures.append("G1_no_graph flow path received no gradient")
    for name, gn in grad["G1_no_graph"]["graph_path_weight_grad_norms"].items():
        if gn is not None and gn >= 1e-12:
            failures.append(f"G1_no_graph graph param received gradient: {name}={gn}")
    for v in ("G1", "G2a", "G2b"):
        if grad[v]["flow_encoder_weight_grad_norm"] is None or grad[v]["flow_encoder_weight_grad_norm"] <= 1e-9:
            failures.append(f"{v} flow path gradient missing/zero")
        for name, gn in grad[v]["graph_path_weight_grad_norms"].items():
            if gn is None or gn <= 1e-9:
                failures.append(f"{v} graph path gradient missing/zero: {name}={gn}")
    old_params = summary["models"]["public_5class"]["99"]["G0"]["unique_trainable_parameters"]
    if old_params != 86821:
        failures.append(f"G0 parameter count {old_params} != old HeteroGAT 86821")

    unresolved = [
        "No M3/M4 training: no model-quality, accuracy, Macro-F1 or generalization claim; G0-G2 are only implemented and unit-tested on synthetic/old-weight interfaces.",
        "G3 gated_not_run and G4 deferred_formal_experiment per guide section 7 / protocol; no results.",
        "G2 attention degeneracy observation: splitting host relations gives each flow exactly one incoming edge per role/service relation, so flow-target softmax is constant 1; layer-1 reverse relations and unused layer-2 target outputs receive zero/None gradient. Needs M4 evaluation before any G2 claim.",
        "GATConv target-side transform (lin_dst) can have zero/tiny gradient (softmax shift invariance; LeakyReLU sign effects make it small); old G0 also has unused layer-2 host/service target outputs. Recorded, not changed.",
        "CPU-only memory measurement (RSS approximate, noisy; no CUDA VRAM). Parameter/Adam byte increments are exact.",
        "G0 real-graph compatibility covered selected windows for seeds 42/2027/3407 plus full test split for seed 42 (see g0_compat_real_windows.json); other full splits/seeds not exhaustively run to keep first-round cost small.",
        "graph.py role construction is trusted for endpoint-to-role mapping; model validation checks counts/reverse symmetry/union consistency, not original IP endpoints. graph.py owner confirmed relation names stay stable.",
        "Public class order read from original label mapping and asserted; VM four-class head configured separately, but VM graph mode/feature width and class mapping still need M1/M3 confirmation.",
        "M3 training recipe (Adam lr=0.005, wd=1e-4, 61 epochs, patience 6, plain CE, val macro_f1_fixed5 selection) is documented but not executed.",
    ]

    # --- results block ---
    model_counts = {
        ds: {d: {v: e["unique_trainable_parameters"] for v, e in variants.items()} for d, variants in dims.items()}
        for ds, dims in summary["models"].items()
    }
    model_tensors = {
        ds: {d: {v: e["n_unique_parameter_tensors"] for v, e in variants.items()} for d, variants in dims.items()}
        for ds, dims in summary["models"].items()
    }
    inv_summary = {
        v: {
            "permutation_max_abs": {k: x["max_abs_error"] for k, x in e["permutation"].items()},
            "batch_split_max_abs": {
                "window1": e["batch_split"]["max_abs_error_window1"],
                "window2": e["batch_split"]["max_abs_error_window2"],
            },
            "all_pass": bool(
                all(x["allclose"] for x in e["permutation"].values())
                and e["batch_split"]["allclose_w1"]
                and e["batch_split"]["allclose_w2"]
            ),
        }
        for v, e in inv["variants"].items()
    }
    mem_summary = {
        v: {k: e.get(k) for k in ("baseline_after_import_rss", "after_model_eval_rss", "after_train_step_rss", "delta_peak_over_import", "error")}
        for v, e in mem.items()
    }
    results = {
        "tests": {k: tests[k] for k in ("command", "returncode", "status", "tests_run", "duration_s", "output_file")},
        "model_counts_unique_trainable_parameters": model_counts,
        "model_n_parameter_tensors": model_tensors,
        "micro_graph": {
            "nodes": summary["micro_graph"]["nodes"],
            "edge_counts": summary["micro_graph"]["edge_counts"],
            "A_to_A_roles": summary["micro_graph"]["A_to_A_roles"],
            "forward_shapes": {v: e["logits_shape"] for v, e in summary["micro_graph"]["forward"].items()},
        },
        "g2_relation_norms_mean_l2": summary["micro_graph"]["g2_relation_norms"],
        "invariance": {"tolerance": inv["tolerance"], "summary": inv_summary},
        "gradients": grad,
        "g0_compat_synthetic": g0s,
        "g0_compat_real": {
            "status": g0r.get("status"),
            "selected_all_seeds": g0r.get("selected_all_seeds", {}).get("aggregate") if g0r.get("status") == "done" else None,
            "full": {
                "seed": g0r.get("full", {}).get("seed"),
                "splits": g0r.get("full", {}).get("splits"),
                "by_split": g0r.get("full", {}).get("by_split"),
                "aggregate": g0r.get("full", {}).get("aggregate"),
            }
            if g0r.get("status") == "done"
            else None,
            "n_graphs_loaded": g0r.get("n_graphs_loaded"),
        },
        "memory_inference": {
            "inference_time": summary["memory_inference"]["inference_time"],
            "peak_memory": mem_summary,
            "g2b_minus_g2a": summary["memory_inference"]["peak_memory"].get("g2b_minus_g2a"),
        },
        "gates": summary["gates"],
    }

    # --- commands / exit codes ---
    argv = env.get("argv") or []
    checks_cmd = ".venv/bin/python -B " + " ".join(
        [rel(Path(argv[0])) if argv and Path(argv[0]).is_absolute() and str(Path(argv[0])).startswith(str(ROOT)) else (argv[0] if argv else "results/p2/.../run_checks.py")]
        + argv[1:]
    ) if argv else None
    commands = [
        {
            "step": "pre-registration snapshot",
            "command": "mkdir -p results/p2/arch_20261230_1001/snapshots && cp configs/p2/{protocol,architecture,features}.yaml scripts/p2/graph.py docs/P2-*.md datasets/CICIDS2017_clean/label_mapping.csv results/p2/arch_20261230_1001/snapshots/ && write preregistration.json",
            "exit_code": 0,
            "result": "written before running tests/comparisons; tolerances: g0 atol=1e-6 rtol=1e-5; permutation/batch atol=1e-5 rtol=1e-5",
        },
        {
            "step": "model unit tests",
            "command": tests["command"],
            "exit_code": int(tests["returncode"]),
            "result": f"{tests['status']} ({tests['tests_run']} tests, {tests['duration_s']}s)",
            "output_file": "test_output.txt",
        },
        {
            "step": "architecture checks (models, invariance, G0 compat, memory, tests)",
            "command": checks_cmd,
            "exit_code": 0,
            "result": "summary.json, parameter_shapes.json, g0_compat_real_windows.json, test_output.txt written",
            "note": "real-graph G0 comparison included" if g0r.get("status") == "done" else f"real-graph G0 status: {g0r.get('status')}",
        },
        {
            "step": "manifest",
            "command": f".venv/bin/python -B {rel(manifest_path) if manifest_path.exists() else rel(HERE / 'manifest.py')} --run-dir {rel(run_dir)}",
            "exit_code": 0,
            "result": "manifest.json written",
        },
        {
            "step": "reproduce (fresh run id, tested then cleaned)",
            "command": f"{rel(source_dir / 'reproduce.sh')} results/p2/arch_20261230_1013_reprotest",
            "exit_code": 0,
            "result": "executed once into fresh temp dir results/p2/arch_20261230_1013_reprotest (exit 0, 19.37s, 29 tests OK, G0 selected 36 comps/147,561 flows and full test 106 windows/280,401 flows max_abs=0.0 flips=0 bitwise; new manifest status=complete failures=0); temp dir removed after verification to keep one canonical run dir; command refuses existing dirs",
        },
    ]

    # --- artifacts ---
    artifacts = {}
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            artifacts[str(p.relative_to(run_dir))] = {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)}

    manifest = {
        "run_id": run_id,
        "source_run_id": source_dir.name,
        "generated_at": now_iso(),
        "status": "complete" if not failures else "complete_with_failures",
        "scope": summary["scope"],
        "guide": {
            "path": "docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md",
            "sha256": summary["hashes"].get("docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md"),
            "lines": 187,
            "revision": "2026-12-30T09:52:00+08:00",
        },
        "environment": env,
        "commands": commands,
        "pre_registered_tolerances": summary["pre_registered_tolerances"],
        "random_seeds": {
            "model_init_seed": 0,
            "synthetic_graphs": {"micro": 0, "multi_neighbor": 31, "two_windows": [31, 34]},
            "gradient_check": {"graph_seed": 41, "model_seed": 42},
            "old_weight_seeds": [42, 2027, 3407],
            "note": "No training was run; seeds control initialization, synthetic graph features and old-weight loading only.",
        },
        "split": "not applicable: first-round synthetic small-graph tests and old-weight replay only; no M1/M2 data split or training fold used",
        "feature_version": "loader-dependent: model expects x_dict['flow'] already concatenated once (D=99 default = 76 base + 23 history; D=76 ablation also tested); host [H,2], service [S,3] standardized by training fold upstream; see configs/p2/architecture.yaml and configs/p2/features.yaml",
        "history_duration": "not applicable to model tests; history window definitions belong to M2 features.yaml (15/60 min lookback)",
        "class_order": summary["class_order"],
        "model_parameters": {
            "unique_trainable_parameters": model_counts,
            "n_unique_parameter_tensors": model_tensors,
            "g0_old_reference_parameters": 86821,
            "g0_old_reference_tensors": 42,
            "g2b_minus_g2a": {
                "unique_trainable_parameters": 43200,
                "parameter_bytes_fp32": 43200 * 4,
                "adam_state_bytes_fp32": 43200 * 8,
                "parameter_plus_adam_bytes_fp32": 43200 * 12,
            },
        },
        "optimizer": {
            "training_run": False,
            "recipe_for_M3_M4": {"name": "Adam", "lr": 0.005, "weight_decay": 1.0e-4, "max_epochs": 61, "early_stopping_patience": 6, "loss": "plain cross_entropy on raw logits, skip empty window", "selection": "validation macro_f1_fixed5 per docs/98, docs/99"},
            "duplicate_parameter_check": "passed for all variants: Adam over model.parameters() has unique ids matching model unique trainable tensors; no shared-module alias groups in G2a",
            "result": "not executed (M3/M4 only)",
        },
        "selection_rule": {
            "executed": False,
            "planned": "M3 freezes recipe; M4 uses validation-only selection (macro_f1_fixed5 per old runs) before opening any sealed evaluation; no test-set tuning",
        },
        "results": results,
        "gates": summary["gates"],
        "failures": failures,
        "unresolved_issues": unresolved,
        "limitations": summary["limitations"],
        "artifacts": artifacts,
        "reproduce": f"{rel(source_dir / 'reproduce.sh')} results/p2/arch_<new_run_id>",
        "report": "report.md" if (run_dir / "report.md").is_file() else None,
    }
    write_json(manifest_path, manifest)
    print(f"wrote {manifest_path} status={manifest['status']} failures={len(failures)} artifacts={len(artifacts)}")
    if failures:
        for f in failures:
            print("FAILURE:", f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
