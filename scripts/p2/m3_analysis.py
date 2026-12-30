#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M3 companion analysis/reporting (does NOT alter frozen primary ranking).

Generates explicit reporting artifacts from saved OOF/fold predictions:
  per_seed_fold_class_metrics.csv   per seed x fold x class precision/recall/F1/support
  per_seed_fold_summary.csv         per seed x fold metrics + worst-fold summaries
  worst_fold_summary.csv            per seed worst-fold macro-F1/recall
  class_miss_flags.csv              whole-class miss flags per seed/fold/OOF (all classes)
  dos_bf_analysis.csv               dedicated DoS/DDoS + BruteForce per fold/OOF
  activity_coverage_by_fold.csv     class/activity coverage per fold (FTP vs SSH etc.)
  oof_verification.json             704,192 key/y/prob/argmax/support verification per model/seed
  selection_strict.json             frozen strict ranking (same rule; primary)
  selection_lenient_diagnostic.json lenient diagnostic view (NOT primary)
  run_status.csv                    all 90 task statuses/best epochs/timings/failures
  analysis_addendum.md              human-readable tables + 112A A/B warning + evidence boundary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_metrics as mm  # noqa: E402

GUARD = ["DoS/DDoS", "BruteForce"]
BF_ACTIVITY = {"fold_a": ["FTP-Patator"], "fold_b": ["SSH-Patator"]}


def _fold_metrics_map(y, probs, classes=mc.CLASSES):
    return mm.metrics_from_probs(y, probs, classes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3 companion reporting/analysis (read-only w.r.t. primary selection)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args(argv)
    run_id = str(args.run_id).replace("/", "_")
    out = Path(args.run_dir) if args.run_dir else ROOT / "results/p2" / f"m3_{run_id}"
    adir = out / "analysis"
    adir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    man = pd.read_csv(out / "prepared" / "oof_manifest.csv.gz")
    man["session"] = man["session"].astype(str); man["record"] = man["record"].astype(np.int64)
    man["y"] = man["y"].astype(np.int64); man["fold"] = man["fold"].astype(str)
    y_all = man["y"].to_numpy(dtype=np.int64)
    candidates = [c["id"] for c in mc.CANDIDATES]
    seeds = list(mc.SEEDS)

    # ---------------- activity coverage by fold ----------------
    cov_rows = []
    m2 = man.copy()
    m2["class"] = [mc.CLASSES[int(y)] for y in m2["y"]]
    for (fold, cls, act), n in m2.groupby(["fold", "class", "activity"], sort=True).size().items():
        cov_rows.append({"fold": fold, "class": cls, "activity": act, "support": int(n),
                         "capture_batches": ",".join(sorted(m2.loc[(m2["fold"] == fold) & (m2["class"] == cls) & (m2["activity"] == act), "capture_batch"].unique().tolist()))})
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(adir / "activity_coverage_by_fold.csv", index=False)

    fold_class_rows: List[Dict[str, Any]] = []
    fold_summary_rows: List[Dict[str, Any]] = []
    worst_rows: List[Dict[str, Any]] = []
    miss_rows: List[Dict[str, Any]] = []
    dos_rows: List[Dict[str, Any]] = []
    status_rows: List[Dict[str, Any]] = []
    verif: Dict[str, Any] = {}
    seed_metrics: Dict[str, Dict[int, Dict[str, Any]]] = {}
    seed_fold_metrics: Dict[str, Dict[int, Dict[str, Any]]] = {}
    failures: List[Dict[str, Any]] = []
    # fold class support for A/B share
    fold_support = {f: {c: int(((man["fold"] == f) & (man["y"] == i)).sum()) for i, c in enumerate(mc.CLASSES)} for f in mc.FOLDS}

    for cid in candidates:
        seed_metrics[cid] = {}
        seed_fold_metrics[cid] = {}
        for seed in seeds:
            per_fold: Dict[str, Dict[str, Any]] = {}
            per_fold_info: Dict[str, Dict[str, Any]] = {}
            for h in mc.FOLDS:
                rp = out / "results" / cid / f"{h}_seed_{seed}.json"
                pp = out / "predictions" / "per_run" / cid / f"{h}_seed_{seed}.parquet"
                if not rp.exists() or not pp.exists():
                    status_rows.append({"candidate": cid, "seed": int(seed), "fold": h, "status": "missing",
                                        "best_epoch": None, "epochs_run": None, "stop_reason": None,
                                        "train_seconds": None, "n_params": None})
                    failures.append({"candidate": cid, "seed": int(seed), "fold": h, "reason": "missing run artifacts"})
                    continue
                rj = json.loads(rp.read_text(encoding="utf-8"))
                status_rows.append({"candidate": cid, "seed": int(seed), "fold": h, "status": "ok",
                                    "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
                                    "stop_reason": rj.get("stop_reason"), "train_seconds": rj.get("train_seconds"),
                                    "n_params": rj.get("n_params"), "model": rj.get("model"),
                                    "selector": rj.get("selector"), "loss": rj.get("loss"),
                                    "training_order": rj.get("training_order"),
                                    "inference_seconds_per_1000_flows": rj.get("inference_seconds_per_1000_flows")})
                df = pd.read_parquet(pp)
                df["session"] = df["session"].astype(str); df["record"] = df["record"].astype(np.int64)
                # verify fold subset against manifest
                mf = man[man["fold"] == h]
                v = mm.verify_oof_predictions(df, mf)
                if not v["passed"]:
                    failures.append({"candidate": cid, "seed": int(seed), "fold": h, "reason": "fold prediction verify failed",
                                     "detail": {k: v[k] for k in ("missing", "extra", "duplicate_predictions", "y_mismatch",
                                                                  "fold_mismatch", "probs_finite", "pred_matches_argmax",
                                                                  "support_mismatch")}})
                y = mf["y"].to_numpy(dtype=np.int64)
                probs = df.set_index(["session", "record"]).loc[list(zip(mf["session"], mf["record"])), ["p_" + c for c in mc.CLASSES]].to_numpy(dtype=np.float64)
                met = mm.metrics_from_probs(y, probs)
                per_fold[h] = met
                per_fold_info[h] = {"best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
                                    "stop_reason": rj.get("stop_reason"), "run_json": mc.relpath(rp)}
                for c in mc.CLASSES:
                    pc = met["per_class"][c]
                    fold_class_rows.append({"candidate": cid, "seed": int(seed), "fold": h, "class": c,
                                            "support": pc["support"], "precision": pc["precision"],
                                            "recall": pc["recall"], "f1": pc["f1"],
                                            "pred_count": met["pred_counts"][c], "pred_share": met["pred_share"][c],
                                            "whole_class_miss": bool(pc["support"] > 0 and pc["recall"] == 0),
                                            "missing_support": bool(pc["support"] == 0)})
                    miss_rows.append({"candidate": cid, "seed": int(seed), "scope": h, "class": c,
                                      "support": pc["support"], "recall": pc["recall"],
                                      "pred_count": met["pred_counts"][c],
                                      "whole_class_miss": bool(pc["support"] > 0 and pc["recall"] == 0),
                                      "missing_support": bool(pc["support"] == 0)})
                fold_summary_rows.append({"candidate": cid, "seed": int(seed), "fold": h, "n": met["n"],
                                          "accuracy": met["accuracy"], "macro_f1_fixed5": met["macro_f1_fixed5"],
                                          "macro_f1_present": met["macro_f1_present"],
                                          "macro_recall_present": met["macro_recall_present"],
                                          "worst_class_recall": met["worst_class_recall"],
                                          "best_epoch": rj.get("best_epoch"), "epochs_run": rj.get("epochs_run"),
                                          "stop_reason": rj.get("stop_reason")})
            # OOF predictions for this candidate/seed
            op = out / "predictions" / f"{cid}_seed_{seed}_oof.parquet"
            if not op.exists():
                failures.append({"candidate": cid, "seed": int(seed), "fold": "OOF", "reason": "missing OOF predictions"})
                continue
            po = pd.read_parquet(op)
            po["session"] = po["session"].astype(str); po["record"] = po["record"].astype(np.int64)
            vo = mm.verify_oof_predictions(po, man)
            verif[f"{cid}/seed_{seed}"] = {k: vo[k] for k in ("passed", "n_manifest", "n_predictions", "missing", "extra",
                                                              "duplicate_predictions", "duplicate_manifest", "y_mismatch",
                                                              "fold_mismatch", "probs_finite", "probs_sum_max_abs_dev",
                                                              "pred_matches_argmax", "support_mismatch", "supports")}
            if not vo["passed"]:
                failures.append({"candidate": cid, "seed": int(seed), "fold": "OOF", "reason": "OOF prediction verify failed",
                                 "detail": {k: vo[k] for k in ("missing", "extra", "duplicate_predictions", "y_mismatch",
                                                              "fold_mismatch", "probs_finite", "pred_matches_argmax",
                                                              "support_mismatch")}})
            if len(per_fold) != 2:
                continue
            # sort OOF by manifest order
            po = po.sort_values("oof_order", kind="stable")
            probs_oof = po[["p_" + c for c in mc.CLASSES]].to_numpy(dtype=np.float64)
            y_oof = man["y"].to_numpy(dtype=np.int64)
            oof = mm.metrics_from_probs(y_oof, probs_oof)
            seed_metrics[cid][int(seed)] = oof
            seed_fold_metrics[cid][int(seed)] = per_fold
            # OOF class rows / miss flags
            for c in mc.CLASSES:
                pc = oof["per_class"][c]
                miss_rows.append({"candidate": cid, "seed": int(seed), "scope": "OOF", "class": c,
                                  "support": pc["support"], "recall": pc["recall"],
                                  "pred_count": oof["pred_counts"][c],
                                  "whole_class_miss": bool(pc["support"] > 0 and pc["recall"] == 0),
                                  "missing_support": bool(pc["support"] == 0)})
            # worst-fold summary
            f1s = {h: per_fold[h]["macro_f1_fixed5"] for h in mc.FOLDS}
            mrs = {h: per_fold[h]["macro_recall_present"] for h in mc.FOLDS}
            wf = min(mc.FOLDS, key=lambda h: f1s[h])
            wr = min(mc.FOLDS, key=lambda h: mrs[h])
            worst_rows.append({"candidate": cid, "seed": int(seed),
                               "fold_a_macro_f1_fixed5": f1s["fold_a"], "fold_b_macro_f1_fixed5": f1s["fold_b"],
                               "worst_fold_macro_f1_fixed5": f1s[wf], "worst_fold_by_macro_f1": wf,
                               "fold_a_macro_recall_present": mrs["fold_a"], "fold_b_macro_recall_present": mrs["fold_b"],
                               "worst_fold_macro_recall_present": mrs[wr], "worst_fold_by_recall": wr,
                               "oof_macro_f1_fixed5": oof["macro_f1_fixed5"], "oof_macro_recall_present": oof["macro_recall_present"],
                               "oof_worst_class_recall": oof["worst_class_recall"]})
            # dedicated DoS/BF analysis incl. 112A A/B pooled warning
            for c in GUARD:
                ra = per_fold["fold_a"]["per_class"][c]["recall"]
                rb = per_fold["fold_b"]["per_class"][c]["recall"]
                rp_ = oof["per_class"][c]["recall"]
                na = fold_support["fold_a"][c]; nb = fold_support["fold_b"][c]
                share_b = (nb / (na + nb)) if (na + nb) else None
                flag = bool(na > 0 and nb > 0 and ra == 0 and rb is not None and rb > 0 and rp_ is not None and rp_ > 0)
                dos_rows.append({
                    "candidate": cid, "seed": int(seed), "class": c,
                    "fold_a_support": na, "fold_a_recall": ra, "fold_a_precision": per_fold["fold_a"]["per_class"][c]["precision"],
                    "fold_a_f1": per_fold["fold_a"]["per_class"][c]["f1"],
                    "fold_b_support": nb, "fold_b_recall": rb, "fold_b_precision": per_fold["fold_b"]["per_class"][c]["precision"],
                    "fold_b_f1": per_fold["fold_b"]["per_class"][c]["f1"],
                    "fold_b_share_of_support": share_b,
                    "oof_support": oof["support"][c], "oof_recall": rp_,
                    "oof_precision": oof["per_class"][c]["precision"], "oof_f1": oof["per_class"][c]["f1"],
                    "fold_a_whole_class_miss": bool(na > 0 and ra == 0),
                    "fold_b_whole_class_miss": bool(nb > 0 and rb == 0),
                    "oof_whole_class_miss": bool(oof["support"][c] > 0 and rp_ == 0),
                    "warning_A_all_miss_B_all_hit_pooled_can_look_high_112A": flag,
                    "pooled_if_A_zero_equals_shareB_times_B": (float(share_b * rb) if (flag and share_b is not None and rb is not None) else None),
                })
        # summary status check
        for seed in seeds:
            if int(seed) not in seed_metrics[cid]:
                failures.append({"candidate": cid, "seed": int(seed), "reason": "incomplete candidate/seed"})

    # ---------------- write CSVs ----------------
    pd.DataFrame(fold_class_rows).to_csv(adir / "per_seed_fold_class_metrics.csv", index=False)
    pd.DataFrame(fold_summary_rows).to_csv(adir / "per_seed_fold_summary.csv", index=False)
    pd.DataFrame(worst_rows).to_csv(adir / "worst_fold_summary.csv", index=False)
    pd.DataFrame(miss_rows).to_csv(adir / "class_miss_flags.csv", index=False)
    pd.DataFrame(dos_rows).to_csv(adir / "dos_bf_analysis.csv", index=False)
    pd.DataFrame(status_rows).to_csv(adir / "run_status.csv", index=False)
    mc.write_json(adir / "oof_verification.json", {
        "n_models_checked": len(verif), "expected_models": len(candidates) * len(seeds),
        "all_passed": bool(all(v.get("passed") for v in verif.values()) and len(verif) == len(candidates) * len(seeds)),
        "expected_oof_n": int(len(man)), "expected_supports": {c: int((y_all == i).sum()) for i, c in enumerate(mc.CLASSES)},
        "per_model_seed": verif,
        "note": "Every candidate/seed OOF must have exactly 704,192 rows with keys/y/fold matching the canonical manifest, finite 5-class probabilities, pred=argmax and identical class supports.",
    })
    mc.write_json(adir / "failures.json", {"failures": failures, "n": len(failures)})

    # ---------------- strict vs lenient selection views ----------------
    rank_input = {}
    for cid in candidates:
        if len(seed_metrics.get(cid, {})) != len(seeds):
            continue
        sm = seed_metrics[cid]
        agg = mm.aggregate_seed_metrics(sm)
        # reuse primary summary entries for cost/params if available
        cost = None; npar = None
        try:
            sj = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            ce = sj["candidates"].get(cid, {})
            cost = ce.get("inference_seconds_per_1000_flows"); npar = ce.get("n_params")
        except Exception:
            pass
        rank_input[cid] = {"aggregate": agg, "seed_metrics": sm,
                           "inference_seconds_per_1000_flows": cost, "n_params": npar}
    strict = mm.selection_rank(rank_input, baseline_id="C0-GAT", zero_recall_strict=True) if rank_input else None
    lenient = mm.selection_rank(rank_input, baseline_id="C0-GAT", zero_recall_strict=False) if rank_input else None
    mc.write_json(adir / "selection_strict.json", strict)
    mc.write_json(adir / "selection_lenient_diagnostic.json", lenient)
    # compact strict/lenient candidate table
    rows = []
    if strict:
        for r in strict["eligible"] + strict["ineligible"]:
            rows.append({"view": "strict_primary", "rank": r.get("rank"), "candidate": r["candidate"],
                         "eligible": r["eligible"], "reasons": "; ".join(r["reasons"]),
                         "mean_macro_f1_fixed5": r["mean_macro_f1_fixed5"],
                         "worst_seed_macro_f1_fixed5": r["worst_seed_macro_f1_fixed5"],
                         "mean_recall_DoS_DDoS": r["mean_recall_DoS_DDoS"],
                         "mean_recall_BruteForce": r["mean_recall_BruteForce"],
                         "zero_recall_seeds_DoS_DDoS": ";".join(map(str, r["zero_recall_seeds_DoS_DDoS"])),
                         "zero_recall_seeds_BruteForce": ";".join(map(str, r["zero_recall_seeds_BruteForce"])),
                         "inference_seconds_per_1000_flows": r["inference_seconds_per_1000_flows"],
                         "n_params": r["n_params"]})
    if lenient:
        for r in lenient["eligible"]:
            rows.append({"view": "lenient_diagnostic_only", "rank": r.get("lenient_rank"), "candidate": r["candidate"],
                         "eligible": r["lenient_eligible"], "reasons": "; ".join(r["lenient_reasons"]),
                         "mean_macro_f1_fixed5": r["mean_macro_f1_fixed5"],
                         "worst_seed_macro_f1_fixed5": r["worst_seed_macro_f1_fixed5"],
                         "mean_recall_DoS_DDoS": r["mean_recall_DoS_DDoS"],
                         "mean_recall_BruteForce": r["mean_recall_BruteForce"],
                         "zero_recall_seeds_DoS_DDoS": ";".join(map(str, r["zero_recall_seeds_DoS_DDoS"])),
                         "zero_recall_seeds_BruteForce": ";".join(map(str, r["zero_recall_seeds_BruteForce"])),
                         "inference_seconds_per_1000_flows": r["inference_seconds_per_1000_flows"],
                         "n_params": r["n_params"]})
    pd.DataFrame(rows).to_csv(adir / "selection_strict_vs_lenient.csv", index=False)

    # ---------------- addendum markdown ----------------
    L: List[str] = []
    L.append(f"# M3 companion analysis addendum｜{out.name}")
    L.append("")
    L.append("- Generated after formal run; does NOT alter frozen primary ranking (strict rule). 113/final selection must use strict ranking.")
    L.append("- Strict rule: support>0 for DoS/DDoS & BruteForce; no seed with zero OOF recall for either; mean OOF recall each >= C0-GAT. Lenient view is diagnostic only.")
    L.append(f"- OOF manifest: {len(man):,}; supports: " + ", ".join(f"{c}={fold_support['fold_a'][c]+fold_support['fold_b'][c]}" for c in mc.CLASSES))
    L.append("- Fold A/B activity coverage (raw activity labels):")
    L.append("")
    L.append("| fold | class | activity | support | batches |")
    L.append("|---|---|---|---:|---|")
    for r in cov.to_dict("records"):
        L.append(f"| {r['fold']} | {r['class']} | {r['activity']} | {r['support']} | {r['capture_batches']} |")
    L.append("")
    L.append("## 1. Strict vs lenient selection (separate views)")
    L.append("")
    if strict:
        L.append(f"- Strict primary winner: **{strict.get('winner')}** (eligible {len(strict['eligible'])} / {len(strict['eligible'])+len(strict['ineligible'])}).")
        if strict.get("no_eligible_action"):
            L.append(f"- Strict no-eligible action: {strict['no_eligible_action']}")
    if lenient:
        L.append(f"- Lenient diagnostic winner: **{lenient.get('lenient_winner')}** (diagnostic only; not primary/promotable).")
    L.append("")
    L.append("| view | rank | candidate | eligible | mean Macro-F1 | worst seed | DoS recall | BF recall | zero-recall seeds (DoS/BF) | reasons |")
    L.append("|---|---:|---|---|---:|---:|---:|---:|---|---|")
    for r in rows:
        L.append(f"| {r['view']} | {r['rank']} | {r['candidate']} | {r['eligible']} | {r['mean_macro_f1_fixed5']:.6f} | {r['worst_seed_macro_f1_fixed5']:.6f} | "
                 f"{r['mean_recall_DoS_DDoS']:.6f} | {r['mean_recall_BruteForce']:.6f} | {r['zero_recall_seeds_DoS_DDoS']}/{r['zero_recall_seeds_BruteForce']} | {r['reasons']} |")
    L.append("")
    L.append("## 2. Per-seed worst-fold summary")
    L.append("")
    L.append("| candidate | seed | fold_a Macro-F1 | fold_b Macro-F1 | worst-fold Macro-F1 | worst fold | OOF Macro-F1 | OOF worst-class recall |")
    L.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for r in worst_rows:
        L.append(f"| {r['candidate']} | {r['seed']} | {r['fold_a_macro_f1_fixed5']:.6f} | {r['fold_b_macro_f1_fixed5']:.6f} | "
                 f"{r['worst_fold_macro_f1_fixed5']:.6f} | {r['worst_fold_by_macro_f1']} | {r['oof_macro_f1_fixed5']:.6f} | {r['oof_worst_class_recall']:.6f} |")
    L.append("")
    L.append("## 3. DoS/DDoS + BruteForce per-fold / OOF analysis (incl. 112A A/B warning)")
    L.append("")
    L.append("112A warning: fold_a DoS/DDoS is all-miss (recall 0) while fold_b is all/mostly hit can still produce a high pooled OOF recall, because fold_b has ~%s of DoS/DDoS support (fold_a ~%s). Pooled recall then equals fold_b support share × fold_b recall when fold_a recall = 0. Similarly BF: fold_a val = FTP-Patator, fold_b val = SSH-Patator (different raw activities), so a high pooled BF recall can hide complete miss on one service/activity." % (
        f"{fold_support['fold_b']['DoS/DDoS']/(fold_support['fold_a']['DoS/DDoS']+fold_support['fold_b']['DoS/DDoS']):.1%}",
        f"{fold_support['fold_a']['DoS/DDoS']/(fold_support['fold_a']['DoS/DDoS']+fold_support['fold_b']['DoS/DDoS']):.1%}"))
    L.append("")
    L.append("| candidate | seed | class | A recall | B recall | OOF recall | A miss | B miss | OOF miss | A/B pooled warning | B share of support |")
    L.append("|---|---:|---|---:|---:|---:|---|---|---|---|---:|")
    dosdf = pd.DataFrame(dos_rows)
    for r in dos_rows:
        L.append(f"| {r['candidate']} | {r['seed']} | {r['class']} | {('NA' if r['fold_a_recall'] is None else format(r['fold_a_recall'], '.6f'))} | "
                 f"{('NA' if r['fold_b_recall'] is None else format(r['fold_b_recall'], '.6f'))} | {('NA' if r['oof_recall'] is None else format(r['oof_recall'], '.6f'))} | "
                 f"{r['fold_a_whole_class_miss']} | {r['fold_b_whole_class_miss']} | {r['oof_whole_class_miss']} | "
                 f"{r['warning_A_all_miss_B_all_hit_pooled_can_look_high_112A']} | {r['fold_b_share_of_support']:.4f} |")
    L.append("")
    L.append("## 4. Whole-class miss flags (per seed/fold/OOF)")
    L.append("")
    missdf = pd.DataFrame(miss_rows)
    if len(missdf):
        for scope in ("fold_a", "fold_b", "OOF"):
            L.append(f"### scope={scope}")
            sub = missdf[missdf["scope"] == scope]
            counts = sub.groupby("class")["whole_class_miss"].sum().to_dict()
            L.append("- whole-class miss counts by class: " + ", ".join(f"{c}={int(counts.get(c,0))}" for c in mc.CLASSES))
            for c in GUARD:
                hits = sub[(sub["class"] == c) & (sub["whole_class_miss"])][["candidate", "seed"]]
                if len(hits):
                    L.append(f"- {c} whole-class misses: " + ", ".join(f"{r.candidate}/{r.seed}" for r in hits.itertuples()))
                else:
                    L.append(f"- {c} whole-class misses: none")
            L.append("")
    L.append("## 5. OOF verification")
    L.append("")
    vj = json.loads((adir / "oof_verification.json").read_text(encoding="utf-8"))
    L.append(f"- models/seeds checked: {vj['n_models_checked']} / {vj['expected_models']}; all_passed={vj['all_passed']}; every OOF row count = 704,192, keys/y/fold match manifest, finite 5-class probs, pred=argmax, identical supports (see oof_verification.json).")
    L.append("")
    L.append("Full per-seed × per-fold × per-class precision/recall/F1/support: `per_seed_fold_class_metrics.csv`; whole-class miss flags: `class_miss_flags.csv`; DoS/BF: `dos_bf_analysis.csv`; activity coverage: `activity_coverage_by_fold.csv`; status: `run_status.csv`.")
    L.append("")
    L.append("Evidence boundary: development 2-fold batch-grouped OOF only; no old sealed test; no independent final evaluation; no G1/G2 claim.")
    (adir / "analysis_addendum.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    mc.write_json(adir / "analysis_manifest.json", {
        "run_id": run_id, "generated_at": mc.now_iso(), "elapsed_s": round(time.time() - t0, 2),
        "code_sha256": {"m3_analysis.py": mc.sha256_file(__file__), "m3_metrics.py": mc.sha256_file(ROOT / "scripts/p2/m3_metrics.py")},
        "oof_manifest_sha256": mc.sha256_file(out / "prepared" / "oof_manifest.csv.gz"),
        "artifacts": sorted(p.name for p in adir.iterdir() if p.is_file()),
        "n_failures": len(failures),
        "note": "Companion reporting only; frozen primary ranking in summary.json/selection.json is unchanged.",
    })
    print(json.dumps({"out": str(adir), "failures": len(failures), "oof_verification_all_passed": vj["all_passed"],
                      "strict_winner": (strict or {}).get("winner"), "lenient_winner": (lenient or {}).get("lenient_winner"),
                      "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False))
    return 0 if not failures and vj["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
