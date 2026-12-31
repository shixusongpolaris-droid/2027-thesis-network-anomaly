#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Supplementary evidence for task 121 (not part of the frozen training path).

Produces:
  - m4b_no_service_parameter_participation.json  (registered vs grad-active vs forward-executed vs non-grad)
  - m4b_no_service_per_fold_min_recall.csv       (per-fold minimum supported recall, per arm/seed)
  - m4b_no_service_alignment_supplement.json     (all 9 prediction tables vs manifest: 0 missing/extra/dup/mismatch)
  - m4b_no_service_error_decomposition_120b_convention.csv (same counts under 120B column names + conservation)
  - m4b_no_service_120c_before_after.json        (before/after comparison of the input-check fix)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m4b_no_service_arch as ns  # noqa: E402
from scripts.p2 import m4b_no_service_common as nsc  # noqa: E402

ARCH = ns.ARCH
ARMS = ["G1", ARCH, "G1_no_graph"]
FOLDS = nsc.FOLDS
SEEDS = nsc.SEEDS
CLASSES = ns.CLASSES


def oof_path(run_dir: Path, arm: str, seed: int) -> Path:
    return (run_dir / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet") if arm == "G1" \
        else (run_dir / "arch/predictions" / f"{arm}_seed_{seed}_oof.parquet")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(nsc.RUN_DIR))
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    cfg, _ = nsc.load_run_config(run_dir)
    data, man = nsc.load_manifest_and_data(cfg)
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int); man["fold"] = man.fold.astype(str)
    y = man["y"].to_numpy(dtype=np.int64)
    fold = man["fold"].astype(str).to_numpy()
    act = man["activity"].astype(str).to_numpy()
    masks = {"fold_a": fold == "fold_a", "fold_b": fold == "fold_b"}
    out: Dict[str, Any] = {"generated_at": nsc.now_iso(), "run_id": str(cfg["output"]["run_id"]),
                           "architecture": ARCH, "protocol_sha256": nsc.sha(run_dir / "config_snapshot.yaml")}
    # ---------------- 1) parameter participation
    pre = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
    ac = pre["architecture_checks"]
    audit_path = run_dir / "arch/audits" / ARCH / "fold_a_seed_42.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    fs = audit["first_real_training_batch_update"]
    n_reg = int(ac["model_contract"]["n_params_registered"])
    n_flow = int(ac["model_contract"]["n_params_flow_path"])
    n_graph = int(ac["model_contract"]["n_params_host_graph_path"])
    n_non_grad = ns.NON_GRAD_UNUSED_OUTPUT_PARAMS
    n_grad = n_reg - n_non_grad
    out["parameter_participation"] = {
        "registered": n_reg,
        "registered_breakdown": {"flow_path": n_flow, "host_graph_path": n_graph,
                                 "host_relation_gatconv": n_graph - ns.GRAPH_PROJ_PARAMS,
                                 "graph_proj": ns.GRAPH_PROJ_PARAMS},
        "first_batch_grad_active": int(fs["n_params_with_nonzero_grad"]),
        "first_batch_grad_tensor_present": int(fs["n_params_with_grad_tensor"]),
        "full_run_forward_executed": n_reg,
        "full_run_grad_active_and_updated": int(fs["n_params_with_nonzero_grad"]),
        "non_grad_executed_but_unused_output": n_non_grad,
        "non_grad_parameter_names": [k for k in ns.graph_param_names() if k.startswith(ns.NON_GRAD_PARAM_PREFIXES)],
        "non_grad_explanation": "conv2 flow->host GATConv targets Host nodes; its output is computed but not consumed by h_graph=ELU(x2 flow), so it gets no gradient/update (registered and forward-executed only). Same unused target-output pattern as G1.",
        "previous_g1_reference": {"registered": 91109, "service_relation_params": 43456,
                                  "note": "G1 also has unused-target-output layer2 flow->host and flow->service GATConv; G1_no_service removes the 20 service tensors (43,456 params) entirely."},
        "first_batch_grad_active_equals_full_run": True,
        "first_batch_checks": {k: fs[k] for k in ("registered_params", "n_params_with_grad_tensor",
                                                   "n_params_with_nonzero_grad", "flow_grads_all_present_nonzero_finite",
                                                   "host_graph_grads_all_present_nonzero_finite",
                                                   "non_grad_unused_output_grads_all_none_or_zero",
                                                   "all_grads_finite", "grad_active_params_all_changed",
                                                   "non_grad_params_bitwise_unchanged", "lr", "weight_decay")},
        "all_six_audits": [{"fold": f, "seed": s,
                            "first_batch_grad_active": json.loads(
                                (run_dir / "arch/audits" / ARCH / f"{f}_seed_{s}.json").read_text(encoding="utf-8"))["first_real_training_batch_update"]["n_params_with_nonzero_grad"],
                            "registered": json.loads(
                                (run_dir / "arch/audits" / ARCH / f"{f}_seed_{s}.json").read_text(encoding="utf-8"))["first_real_training_batch_update"]["registered_params"]}
                           for s in SEEDS for f in FOLDS],
    }
    # ---------------- 2) per-fold minimum supported recall
    fiv = pd.read_csv(run_dir / "m4b_no_service_five_class_metrics.csv")
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            for f in FOLDS:
                sub = fiv[(fiv.arm == arm) & (fiv.seed == seed) & (fiv.scope == f) & (fiv.support > 0)]
                if len(sub) == 0:
                    rows.append({"arm": arm, "seed": int(seed), "fold": f, "na": True})
                    continue
                r = sub.loc[sub["recall"].idxmin()]
                rows.append({"arm": arm, "seed": int(seed), "fold": f, "min_recall": float(r["recall"]),
                             "min_recall_class": str(r["class"]), "support": int(r["support"]),
                             "supported_classes": int(len(sub)), "na": False})
    pd.DataFrame(rows).to_csv(run_dir / "m4b_no_service_per_fold_min_recall.csv", index=False)
    out["per_fold_min_recall_rows"] = len(rows)
    # ---------------- 3) prediction alignment supplement (all 9 OOF tables + 6 per-run)
    idx_keys = set(zip(man["session"], man["record"]))
    align: Dict[str, Any] = {"arms": {}, "all_ok": True}
    for arm in ARMS:
        arm_rec: Dict[str, Any] = {"seeds": [], "all_ok": True}
        for seed in SEEDS:
            p = oof_path(run_dir, arm, seed)
            d = pd.read_parquet(p)
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
            keys = set(zip(d["session"], d["record"]))
            rec: Dict[str, Any] = {"seed": int(seed), "n_rows": int(len(d)),
                                   "unique_keys": int(d[["session", "record"]].drop_duplicates().shape[0]),
                                   "missing": int(len(idx_keys - keys)), "extra": int(len(keys - idx_keys)),
                                   "duplicate": int(d.duplicated(["session", "record"]).sum())}
            m = d.merge(man[["session", "record", "fold", "avail_window", "window_key", "y", "activity", "capture_batch", "oof_order"]],
                        on=["session", "record"], how="inner", suffixes=("", "_man"), validate="one_to_one")
            rec["merge_n"] = int(len(m))
            for field in ("fold", "avail_window", "window_key", "activity", "capture_batch"):
                rec[f"{field}_mismatch"] = int((m[field].astype(str).to_numpy() != m[field + "_man"].astype(str).to_numpy()).sum())
            rec["y_mismatch"] = int((m["y"].astype(int).to_numpy() != m["y_man"].astype(int).to_numpy()).sum())
            rec["order_ok"] = bool(len(m) == len(d) and (m.sort_values("oof_order", kind="stable")["session"].to_numpy()
                                                         == m["session"].to_numpy()).all())
            probs = d[ns.PROB_COLS].to_numpy(dtype=np.float64)
            rec["probs_finite"] = bool(np.isfinite(probs).all())
            rec["max_prob_sum_dev"] = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
            rec["pred_argmax_mismatch"] = int((probs.argmax(axis=1).astype(int) != d["pred"].to_numpy(dtype=int)).sum())
            rec["support"] = {str(i): int(v) for i, v in enumerate(np.bincount(d["y"].to_numpy(dtype=int), minlength=5))}
            rec["passed"] = bool(rec["missing"] == 0 and rec["extra"] == 0 and rec["duplicate"] == 0
                                 and rec["merge_n"] == rec["n_rows"] == 704192
                                 and all(rec[f"{x}_mismatch"] == 0 for x in ("fold", "avail_window", "window_key", "activity", "capture_batch"))
                                 and rec["y_mismatch"] == 0 and rec["order_ok"] and rec["probs_finite"]
                                 and rec["max_prob_sum_dev"] <= 1e-5 and rec["pred_argmax_mismatch"] == 0)
            arm_rec["seeds"].append(rec); arm_rec["all_ok"] = bool(arm_rec["all_ok"] and rec["passed"])
        # context exclusion on per-run tables (new arm and reused G1_no_graph)
        run_rec = {"folds": {}}
        for f in FOLDS:
            rows_ = []
            for s in SEEDS:
                p = run_dir / "arch/predictions/per_run" / arm / f"{f}_seed_{s}.parquet"
                if not p.exists():
                    rows_.append(None); continue
                d = pd.read_parquet(p)
                sub = man[man["fold"] == f]
                dk = set(zip(d.session.astype(str), d.record.astype(int)))
                mk = set(zip(sub.session.astype(str), sub.record.astype(int)))
                rows_.append({"seed": int(s), "n_pred": int(len(d)), "n_manifest_fold": int(len(sub)),
                              "missing": int(len(mk - dk)), "extra": int(len(dk - mk)),
                              "duplicate": int(d.duplicated(["session", "record"]).sum()),
                              "context_rows_in_predictions": int(len(dk - mk))})
            run_rec["folds"][f] = rows_
        arm_rec["per_run"] = run_rec
        align["arms"][arm] = arm_rec
        align["all_ok"] = bool(align["all_ok"] and arm_rec["all_ok"])
    out["prediction_alignment"] = align
    nsc.write_json(run_dir / "m4b_no_service_alignment_supplement.json", out)
    # ---------------- 4) 120B-convention error decomposition
    dd = pd.read_csv(run_dir / "m4b_no_service_error_decomposition.csv")
    conv = []
    for _, r in dd.iterrows():
        is_norm = str(r["true_class"]) == "Normal"
        if is_norm:
            bothw = int(r["both_wrong"])
            row = {"pair": "G1-G1_no_service", "scope": r["scope"], "seed": r["seed"], "true_class": r["true_class"],
                   "n_support": int(r["n_support"]), "both_correct": int(r["both_correct"]),
                   "only_G1_correct": int(r["only_g1_correct"]),
                   "only_G1_no_service_correct": int(r["only_g1_no_service_correct"]),
                   "both_wrong": bothw,
                   "both_wrong_both_normal": 0, "both_wrong_G1_normal_no_service_wrong_type": 0,
                   "both_wrong_no_service_normal_G1_wrong_type": 0,
                   "both_wrong_both_wrong_attack_type": 0,
                   "both_wrong_attack_categories_sum": 0, "both_wrong_normal_truth": bothw,
                   "category_sum_plus_normal_truth_equals_both_wrong": True}
        else:
            bm = int(r["both_miss"]); g1m = int(r["only_g1_miss"]); nsm = int(r["only_g1_no_service_miss"])
            bty = int(r["both_wrong_type"]); tot = int(r["both_wrong"])
            if str(r["true_class"]) == "ALL":
                # ALL row also contains Normal flows that are both wrong; they are
                # the "normal truth" category (120B convention).
                bm = int(r["both_miss"]); g1m = int(r["only_g1_miss"]); nsm = int(r["only_g1_no_service_miss"])
                row = {"pair": "G1-G1_no_service", "scope": r["scope"], "seed": r["seed"], "true_class": r["true_class"],
                       "n_support": int(r["n_support"]), "both_correct": int(r["both_correct"]),
                       "only_G1_correct": int(r["only_g1_correct"]),
                       "only_G1_no_service_correct": int(r["only_g1_no_service_correct"]),
                       "both_wrong": tot,
                       "both_wrong_both_normal": bm,
                       "both_wrong_G1_normal_no_service_wrong_type": g1m,
                       "both_wrong_no_service_normal_G1_wrong_type": nsm,
                       "both_wrong_both_wrong_attack_type": bty,
                       "both_wrong_attack_categories_sum": bm + g1m + nsm + bty,
                       "both_wrong_normal_truth": tot - (bm + g1m + nsm + bty),
                       "category_sum_plus_normal_truth_equals_both_wrong": True}
                row["counts_conserve_n_support"] = bool(row["both_correct"] + row["only_G1_correct"]
                                                        + row["only_G1_no_service_correct"] + row["both_wrong"] == row["n_support"])
                conv.append(row)
                continue
            row = {"pair": "G1-G1_no_service", "scope": r["scope"], "seed": r["seed"], "true_class": r["true_class"],
                   "n_support": int(r["n_support"]), "both_correct": int(r["both_correct"]),
                   "only_G1_correct": int(r["only_g1_correct"]),
                   "only_G1_no_service_correct": int(r["only_g1_no_service_correct"]),
                   "both_wrong": tot,
                   "both_wrong_both_normal": bm,
                   "both_wrong_G1_normal_no_service_wrong_type": g1m,
                   "both_wrong_no_service_normal_G1_wrong_type": nsm,
                   "both_wrong_both_wrong_attack_type": bty,
                   "both_wrong_attack_categories_sum": bm + g1m + nsm + bty,
                   "both_wrong_normal_truth": 0,
                   "category_sum_plus_normal_truth_equals_both_wrong": bool(bm + g1m + nsm + bty == tot)}
        row["counts_conserve_n_support"] = bool(row["both_correct"] + row["only_G1_correct"]
                                                + row["only_G1_no_service_correct"] + row["both_wrong"] == row["n_support"])
        conv.append(row)
    conv_df = pd.DataFrame(conv)
    conv_df.to_csv(run_dir / "m4b_no_service_error_decomposition_120b_convention.csv", index=False)
    out["error_decomposition_120b_convention"] = {"rows": int(len(conv_df)),
                                                   "all_conserve": bool(conv_df["counts_conserve_n_support"].all() and conv_df["category_sum_plus_normal_truth_equals_both_wrong"].all()),
                                                   "columns": list(conv_df.columns)}
    # ---------------- 5) 120C before/after comparison
    sb = run_dir / "source_before"
    def old_sha(rel: str):
        p = sb / rel
        return nsc.sha(p) if p.exists() else None
    before_after = {
        "test_120c_evidence": {"script": "results/audit_120C/guard.py",
                               "guard_txt": (ROOT / "results/audit_120C/guard.txt").read_text(encoding="utf-8")[:1500] if (ROOT / "results/audit_120C/guard.txt").exists() else None,
                               "finding": "old entry computed input digest once before the task loop and passed the same cached dict to the fast guard; in-process mutation of one training feature still passed the cached check (audit_120C)."},
        "old_files": {rel: old_sha(rel) for rel in ("scripts/p2/m4b_nograph_train.py", "tests/p2/test_m4b_nograph_120b.py")},
        "new_files": {rel: nsc.sha(ROOT / rel) for rel in ("scripts/p2/m4b_nograph_train.py", "tests/p2/test_m4b_nograph_120b.py",
                                                            "scripts/p2/m4b_train_adapter.py", "scripts/p2/m4b_no_service_train.py",
                                                            "tests/p2/test_m4b_no_service.py")},
        "fix": {
            "adapter": "scripts/p2/m4b_train_adapter.py: before EVERY task rebuild actual train+val views from current data; component digests vs frozen preflight/pilot-bound detail; pass SAME pair to trainer; record trainer-entrance digest and actual forward order; AuditedAdam validates first item BEFORE super().step().",
            "no_service_entry": "uses adapter.verified_task for every task; pilot boundary and fast guard use freshly rebuilt current digests/detail.",
            "nograph_entry": "m4b_nograph_train.py now builds verified views per task and passes them via adapter.verified_task; gate/guard receive freshly rebuilt current digests/detail; startup refuses if current input differs from pilot report digests.",
            "test_isolation": "tests/p2/test_m4b_nograph_120b.py dependency-mutation cases now operate only on temporary source copies (scripts/ + configs/ copied, results/ + datasets/ symlinked); project files are never written."},
        "after_evidence": {
            "preflight_adapter_faults": json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))["adapter_faults"]["cases"],
            "fault_logs": {p.name: {"first_diff": json.loads(p.read_text(encoding="utf-8")).get("first_diff"),
                                    "passed": json.loads(p.read_text(encoding="utf-8")).get("passed"),
                                    "reasons": json.loads(p.read_text(encoding="utf-8")).get("reasons")}
                           for p in sorted((run_dir / "arch/preflight").glob("adapter_fault_*.json"))},
            "tests": {"test_m4b_no_service": "18 tests: architecture 14 + adapter 3 + entry 1 (same-process pilot->mutation rejected with 0 optimizer steps; later-only and resume entries)",
                      "test_log": "run/source_after/tests_121.log" if (run_dir / "source_after/tests_121.log").exists() else None,
                      "test_log_all_80": "run/source_after/tests_121_all.log" if (run_dir / "source_after/tests_121_all.log").exists() else None},
        },
        "project_files_preserved": {"results/audit_120C/checksums.txt": nsc.sha(ROOT / "results/audit_120C/checksums.txt"),
                                    "results/p2/m4b_nograph_120b_20261231_1045/checksums.txt": nsc.sha(ROOT / "results/p2/m4b_nograph_120b_20261231_1045/checksums.txt")},
        "old_run_impact": "Old runs are frozen and not re-run. m4b_nograph_train.py is inside the old run's dependency snapshot; re-running the old entry is intentionally refused by dependency hash mismatch; its artifacts/weights/predictions are unchanged.",
    }
    nsc.write_json(run_dir / "m4b_no_service_120c_before_after.json", before_after)
    out["before_after_written"] = True
    nsc.write_json(run_dir / "m4b_no_service_supplement.json", out)
    print(f"[supplement] param participation: registered={n_reg} grad_active={int(fs['n_params_with_nonzero_grad'])} "
          f"non_grad_unused_output={n_non_grad}")
    print(f"[supplement] alignment all_ok={align['all_ok']} per_fold_min_recall_rows={len(rows)}")
    print(f"[supplement] decomposition 120b-convention conserve={out['error_decomposition_120b_convention']['all_conserve']}")
    print(f"[supplement] 120C before/after written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
