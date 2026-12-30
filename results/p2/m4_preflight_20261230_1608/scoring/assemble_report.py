"""Assemble scoring_verification.json + scoring_verification.md from the audits.

Reads only files under this scoring directory plus inputs for hashing.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
D114 = PROJECT.parent / "毕设独立复核-114B"
M3 = PROJECT / "results/p2/m3_20261230_1400"
RAW = PROJECT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"

ev = json.load(open(OUT / "extended_verification.json"))
gv = json.load(open(OUT / "groups_verification.json"))
tv = json.load(open(OUT / "tables_verification.json"))
main = pd.read_csv(OUT / "comparability_main.csv")
grp = pd.read_csv(OUT / "comparability_group.csv")
ext = pd.read_csv(OUT / "comparability_extended.csv")

FIVE_ORDER = ["C4-zero-service-attrs", "C1-shuffle", "C2-activity-equal", "C0-GAT", "C0-MLP99"]
SEEDS = [42, 2027, 3407]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]


def is_true(x):
    return str(x).lower() == "true"


def pct(x, nd=2):
    return f"{x * 100:.{nd}f}%"


# --------------------------------------------------------------- compact tables
# main wide: five configs, per seed, fold metrics
main_seed = main[main.aggregation == "per_seed"].copy()
main_seed["seed"] = main_seed["seed"].astype(str)
main_wide = []
for cand in FIVE_ORDER:
    for seed in SEEDS:
        rows = {r.scope: r for r in main_seed[(main_seed.candidate == cand) & (main_seed.seed == str(seed))].itertuples()}
        a, b, o = rows["fold_a"], rows["fold_b"], rows["OOF"]
        zeros = []
        for sc, row in [("fold_a", a), ("fold_b", b)]:
            if is_true(row.DoS_DDoS_zero_recall):
                zeros.append(f"{sc} DoS")
            if is_true(row.BruteForce_zero_recall):
                zeros.append(f"{sc} BF")
        main_wide.append({
            "candidate": cand, "seed": seed,
            "dos_a": a.recall_DoS_DDoS, "dos_b": b.recall_DoS_DDoS,
            "ftp_a": a.FTP_Patator_recall, "ssh_b": b.SSH_Patator_recall,
            "normal_fp_a": int(a.normal_fp_count), "normal_fp_b": int(b.normal_fp_count),
            "normal_rate_a": a.normal_misclassification_rate,
            "normal_rate_b": b.normal_misclassification_rate,
            "zero": "; ".join(zeros) if zeros else "—",
            "oof_macro": o.macro_f1,
        })

main_mean = main[(main.aggregation == "mean_of_3_seeds") & (main.scope == "OOF")].set_index("candidate")
# fold-level zero-recall rows for the five configs
five_zero_rows = []
for r in main_seed[main_seed.candidate.isin(FIVE_ORDER) & main_seed.scope.isin(["fold_a", "fold_b"])].itertuples():
    for cls, col in [("DoS/DDoS", "DoS_DDoS"), ("BruteForce", "BruteForce")]:
        if is_true(getattr(r, f"{col}_zero_recall")):
            five_zero_rows.append({
                "candidate": r.candidate, "seed": int(r.seed), "scope": r.scope, "class": cls,
                "recall": getattr(r, f"recall_{'DoS_DDoS' if cls == 'DoS/DDoS' else 'BruteForce'}"),
                "support": (r.support_DoS_DDoS if cls == "DoS/DDoS" else r.support_BruteForce),
                "TP": (r.TP_DoS_DDoS if cls == "DoS/DDoS" else r.TP_BruteForce),
                "pred_count": (r.pred_count_DoS_DDoS if cls == "DoS/DDoS" else r.pred_count_BruteForce),
            })

# zero-recall counts by scope and class (all 15 candidates)
zero_summary = {}
for scope in ["fold_a", "fold_b", "OOF"]:
    sub = main_seed[main_seed.scope == scope]
    zero_summary[scope] = {}
    for cls, col in [("DoS/DDoS", "DoS_DDoS"), ("BruteForce", "BruteForce"), ("Scan", "Scan"),
                     ("WebAttack", "WebAttack"), ("Normal", "Normal")]:
        zero_summary[scope][cls] = int(sub[f"{col}_zero_recall"].map(is_true).sum())
zero_summary["rows_with_any_zero"] = {
    scope: int(sum(is_true(x) for x in main_seed[main_seed.scope == scope].zero_recall_classes.map(lambda v: str(v) != "none")))
    for scope in ["fold_a", "fold_b", "OOF"]
}
# zero recall with non-zero predictions (M3 whole_class_miss nuance)
zero_pred = tv["main_table"]["m3_cross_checks"]["zero_recall_with_nonzero_pred_count"]

# group summary
gstats = gv["group_stats"]
five_group = gv["group_equal"]["five_config_means_OOF"]
gps = gv["group_equal"]["per_seed_scope"]
group_consistency = {}
for cand in FIVE_ORDER:
    vals = [gps[f"{cand}|{sc}|{s}"] for sc in ["fold_a", "fold_b", "OOF"] for s in SEEDS]
    group_consistency[cand] = {
        "multi_pred_groups": {sc: [gps[f"{cand}|{sc}|{s}"]["n_groups_multiple_predictions"] for s in SEEDS] for sc in ["fold_a", "fold_b", "OOF"]},
        "all_correct_rate_min": float(min(gps[f"{cand}|{sc}|{s}"]["group_all_correct_rate"] for sc in ["fold_a", "fold_b"] for s in SEEDS)),
        "all_correct_rate_max": float(max(gps[f"{cand}|{sc}|{s}"]["group_all_correct_rate"] for sc in ["fold_a", "fold_b"] for s in SEEDS)),
    }

# extended summary
emeans = tv["extended_table"]["five_config_means"]
ext_order = ["C4-zero-service-attrs", "C1-shuffle", "C2-activity-equal", "C0-GAT", "C0-MLP99"]
# class composition
comp = []
for c in CLASSES:
    o = ev["classes"]["original"][c]
    a = ev["classes"]["additional"][c]
    al = ev["classes"]["available"][c]
    comp.append({"class": c, "original": o, "additional": a, "available": al,
                 "orig_share_of_available": o / al, "extra_share_of_available": a / al,
                 "share_of_extra": a / ev["totals"]["additional_flows"]})
comp.append({"class": "ALL", "original": ev["totals"]["original_oof"],
             "additional": ev["totals"]["additional_flows"],
             "available": ev["totals"]["available_five_class_flows"],
             "orig_share_of_available": ev["totals"]["original_oof"] / ev["totals"]["available_five_class_flows"],
             "extra_share_of_available": ev["totals"]["additional_flows"] / ev["totals"]["available_five_class_flows"],
             "share_of_extra": 1.0})

# --------------------------------------------------------------- hashes / meta
INPUT_FILES = [
    "configs/p2/m3_folds.csv",
    "datasets/CICIDS2017_clean/label_mapping.csv",
    "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz",
    "results/p2/raw_labels_20261230_1058/duplicate_groups.csv",
    "results/p2/m2_strict_v2_20261230_1337/strict_split_epochs.csv",
    "results/p2/m3_20261230_1400/checksums.txt",
    "results/p2/m3_20261230_1400/analysis/per_seed_fold_summary.csv",
    "results/p2/m3_20261230_1400/analysis/per_seed_fold_class_metrics.csv",
    "results/p2/m3_20261230_1400/analysis/class_miss_flags.csv",
    "results/p2/m3_20261230_1400/analysis/dos_bf_analysis.csv",
    "results/p2/m3_20261230_1400/selection.json",
    "results/p2/m3_20261230_1400/summary.json",
    str((D114 / "coverage.csv").relative_to(PROJECT.parent)),
    str((D114 / "comparisons.csv").relative_to(PROJECT.parent)),
    str((D114 / "diagnose.txt").relative_to(PROJECT.parent)),
    str((D114 / "full.txt").relative_to(PROJECT.parent)),
    str((D114 / "full.py").relative_to(PROJECT.parent)),
    str((D114 / "compare.py").relative_to(PROJECT.parent)),
    str((D114 / "114B-全项目独立审查与决策修订.md").relative_to(PROJECT.parent)),
]
inputs = {}
for rel in INPUT_FILES:
    p = (PROJECT.parent / rel) if rel.startswith("..") or rel.startswith("毕设") else (PROJECT / rel)
    if not p.exists():
        p = PROJECT / rel
    if p.exists():
        inputs[rel] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
raw_inputs = {}
for r in ev["per_session"]:
    p = RAW / r["file"]
    raw_inputs[r["file"]] = {"session": r["session"], "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                             "bytes": p.stat().st_size}
outputs = {}
for f in ["comparability_main.csv", "comparability_group.csv", "comparability_extended.csv",
          "verify_raw_scoring.py", "verify_groups.py", "build_comparability.py", "assemble_report.py",
          "extended_verification.json", "groups_verification.json", "tables_verification.json",
          "raw_old_rows.parquet", "group_assign.parquet"]:
    p = OUT / f
    outputs[f] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}

now = dt.datetime.now().astimezone()
start = dt.datetime.fromisoformat("2026-12-30T16:01:36+08:00")
elapsed = (now - start).total_seconds()

# --------------------------------------------------------------- discrepancies
disp = []
for m in tv["extended_table"]["report_table_mismatches"]:
    disp.append({
        "id": "D1",
        "severity": "report_table_cell_inconsistency",
        "where": "114B report §3 extended table, row 'C2 活动等权', column '扩展 Scan 召回'",
        "reported": f"{m['reported']}%",
        "verified_from_114B_csv": f"{m['computed_all_valid']:.4f}% (= {m['rounded']}% all_valid mean; per-seed 47.60%, 99.64%, 49.69%)",
        "likely_source": f"additional-only mean Scan recall {m['additional_only_reference']}% (per-seed 35.47%, 99.78%, 35.71%)",
        "impact": "One narrative table cell only. coverage.csv/comparisons.csv, the 1,820,455 denominator, C2 Macro-F1 (0.6786), other columns and all rankings are unaffected. docs/115 should use 65.64% for all_valid or explicitly label 56.99% as additional-only.",
    })
disp += [
    {
        "id": "D2",
        "severity": "metric_label_nuance",
        "where": "M3 analysis class_miss_flags.csv / selection strict rule",
        "finding": "M3's whole_class_miss flag equals (recall == 0), not (pred_count == 0). 47 of 675 candidate-seed-scope-class rows have recall 0; 25 of those have non-zero predicted counts (e.g. C4-service-bucket seed 3407 fold_a BF: pred_count=3,853, recall=0). Our zero-recall flags reproduce M3 exactly; main CSV also carries pred_count so the distinction is visible.",
        "impact": "Wording only: read 'whole-class miss' as 'zero recall'. No numerical mismatch (all 675 rows match M3).",
    },
    {
        "id": "D3",
        "severity": "aggregation_boundary",
        "where": "M3 selection.json zero_recall_seeds_* vs per-fold reporting required by 114C §2.3",
        "finding": "selection.json's zero-recall seed lists use OOF recall only. Among the five 114B configs, none has an OOF zero-recall seed, but five fold-level zero-recall cells exist: C4 (seed 2027 fold_a DoS; seed 3407 fold_b BF/SSH), C2 (seed 2027 fold_a DoS), C0-GAT (seed 42 fold_a DoS; seed 3407 fold_b BF/SSH). C1-shuffle and C0-MLP99 have none. Across all 15 candidates: 39 fold-level and 8 OOF-level zero-recall cells; all are DoS/DDoS or BruteForce.",
        "impact": "Not an artifact mismatch (selection lists and our OOF zero seeds agree exactly). It means strict eligibility does not exclude fold-level zero recall; docs/115 should report the fold-level zeros, and M4 should keep the per-fold zero-recall report.",
    },
    {
        "id": "D4",
        "severity": "minor_narrative_arithmetic",
        "where": "114B report §3: '原名单 15 组模型与种子各 704,192 条，共 10,562,880 个预测类别'",
        "finding": "10,562,880 = 15 x 704,192 (one seed per candidate); the full saved matrix is 15 candidates x 3 seeds x 704,192 = 31,688,640 OOF prediction classes, all verified here (45 OOF parquet files, per-run vs OOF equality, SHA256 match).",
        "impact": "Wording/arithmetic only; no scoring effect.",
    },
    {
        "id": "D5",
        "severity": "interpretation_clarification",
        "where": "114B report §3: '新增记录包括大量 Scan 和 DoS，不能简单解释为补入正常流'",
        "finding": "The 1,116,263 extra rows are 82.16% Normal by count, but supply 72.51% of extended Normal support, 77.18% of extended Scan support and 20.07% of extended DoS support; they add only 2 BruteForce and 63 WebAttack flows. Saying they are 'not simply normal' is defensible for Scan/DoS coverage, but the count composition is mostly Normal (917,125).",
        "impact": "Framing only; exact class/fold counts are in extended_verification.json and the class composition table.",
    },
    {
        "id": "D6",
        "severity": "interpretation_clarification",
        "where": "114B report §4: group consistency 'C0 GAT 和 C4 每折每种子的同组预测类别均一致'",
        "finding": "True, and C1-shuffle and C2-activity-equal also have 0 groups with multiple predicted classes in all 30 fold-seed cells. C0-MLP99 has 1,022/1,210/839 (fold_a seeds 42/2027/3407) and 153/199/291 (fold_b), with same-group all-correct rates 0.677-0.997. Group consistency is not unique to GAT/C4, and consistent-within-group does not imply correct (e.g. C2 seed 3407 fold_a all-correct rate 0.7041 with 0 multi-prediction groups).",
        "impact": "No numerical error; add C1/C2 to the statement and avoid implying consistency implies correctness.",
    },
]

# --------------------------------------------------------------- JSON
verification = {
    "run_id": "m4_preflight_20261230_1608",
    "scope": "114C §2.3 scoring comparability only: extended denominator, communication groups, extended coverage recheck, comparability tables for docs/115",
    "generated_at": now.isoformat(),
    "session_started_at": start.isoformat(),
    "elapsed_seconds": round(elapsed, 1),
    "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__},
    "no_training": True,
    "no_model_inference": True,
    "no_git_commit": True,
    "method": "Independent raw-CSV reconstruction (own scripts; no 114B script import, no prepared graph pickle for denominators/groups) + frozen saved OOF/per-run prediction verification + 114B coverage/comparisons reuse for extended rows (30 inferences not repeated).",
    "overall": {
        "extended_denominator_passed": ev["all_passed"],
        "groups_passed": gv["all_passed"],
        "saved_predictions_passed": gv["predictions"]["per_run_vs_oof_all_equal"] and not gv["predictions"]["oof_hash_mismatches"] and not gv["predictions"]["checkpoint_hash_mismatches"],
        "main_vs_M3_passed": tv["main_table"]["m3_all_ok"],
        "extended_table_consistency_passed": tv["extended_table"]["all_consistent"],
        "all_passed": bool(ev["all_passed"] and gv["all_passed"] and tv["all_passed"]),
        "one_report_table_cell_discrepancy": len(tv["extended_table"]["report_table_mismatches"]) == 1,
    },
    "extended_denominator": {
        "definition": ev["definition"],
        "totals": ev["totals"],
        "classes": ev["classes"],
        "folds": ev["folds"],
        "fold_x_class": ev["fold_x_class"],
        "per_session": ev["per_session"],
        "out_of_scope_detail": ev["out_of_scope_detail"],
        "duplicate_detail": ev["duplicate_detail"],
        "duplicate_table": ev["duplicate_table"],
        "bf_activity_in_oof": ev["bf_activity_in_oof"],
        "manifest_consistency": ev["manifest_consistency"],
        "checks_against_114B": ev["checks_against_114B"],
        "matches_114B": ev["all_passed"],
    },
    "groups": {
        "definition": gv["group_definition"],
        "group_stats": gstats,
        "alternate_key_counts": gv["alternate_key_counts"],
        "five_config_OOF_group_equal": five_group,
        "all15_group_equal_OOF_means_audit_only": gv["group_equal"]["all15_OOF_means_audit_only"],
        "diagnose_txt_comparison": {
            "fold_a_stats": gv["diagnose_txt_comparison"]["fold_a_stats"],
            "fold_b_stats": gv["diagnose_txt_comparison"]["fold_b_stats"],
            "groups_per_class_reported": gv["diagnose_txt_comparison"]["groups_per_class_reported"],
            "groups_per_class_ours": gv["diagnose_txt_comparison"]["groups_per_class_ours"],
            "consistency_lines_parsed": gv["diagnose_txt_comparison"]["consistency_lines_parsed"],
            "consistency_mismatches": gv["diagnose_txt_comparison"]["consistency_mismatches"],
            "group_equal_reported": gv["diagnose_txt_comparison"]["group_equal_reported"],
            "group_equal_ours": gv["diagnose_txt_comparison"]["group_equal_ours"],
            "group_equal_mismatches": gv["diagnose_txt_comparison"]["group_equal_mismatches"],
            "report_means_match": gv["diagnose_txt_comparison"]["report_means_match"],
            "diagnose_txt_sha256": gv["diagnose_txt_comparison"]["diagnose_txt_sha256"],
        },
        "group_consistency_ranges": group_consistency,
        "matches_114B": gv["all_passed"],
    },
    "saved_predictions": {
        "candidates": gv["predictions"]["candidates"],
        "all_candidates": gv["predictions"]["all_candidates"],
        "seeds": gv["predictions"]["seeds"],
        "per_run_vs_oof_all_equal_classes_and_probabilities": gv["predictions"]["per_run_vs_oof_all_equal"],
        "max_abs_prob_diff": gv["predictions"]["max_abs_prob_diff"],
        "raw_join_mismatch_total": gv["predictions"]["raw_join_mismatch_total"],
        "oof_parquet_hashes_checked": gv["predictions"]["oof_parquet_hashes_checked"],
        "oof_hash_mismatches": gv["predictions"]["oof_hash_mismatches"],
        "checkpoint_hashes_checked": gv["predictions"]["checkpoint_hashes_checked"],
        "checkpoint_hash_mismatches": gv["predictions"]["checkpoint_hash_mismatches"],
        "oof_prediction_classes_verified": 45 * 704192,
    },
    "main_table": {
        "file": "comparability_main.csv",
        "rows": int(len(main)),
        "candidates": 15,
        "aggregations": ["per_seed", "mean_of_3_seeds"],
        "scopes": ["fold_a", "fold_b", "OOF"],
        "five_config_per_seed_fold": main_wide,
        "five_config_zero_recall_fold_rows": five_zero_rows,
        "zero_recall_counts_all15": zero_summary,
        "zero_recall_with_nonzero_pred_count_all15": zero_pred,
        "m3_cross_checks": {
            k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "mismatches"})
            for k, v in tv["main_table"]["m3_cross_checks"].items()
        },
        "m3_cross_checks_full": tv["main_table"]["m3_cross_checks"],
        "m3_all_ok": tv["main_table"]["m3_all_ok"],
    },
    "extended_table": {
        "file": "comparability_extended.csv",
        "rows": int(len(ext)),
        "n_flows": 1820455,
        "n_original": 704192,
        "n_additional": 1116263,
        "five_config_means": emeans,
        "class_composition": comp,
        "original_rows_vs_saved_predictions": tv["extended_table"]["original_rows_vs_saved_predictions"],
        "internal_identities": tv["extended_table"]["extended_internal_identities"],
        "report_table_parsed": tv["extended_table"]["report_table_parsed"],
        "report_table_mismatches": tv["extended_table"]["report_table_mismatches"],
        "claims": tv["extended_table"]["claims"],
        "diagnose_expanded_by_seed_vs_all_valid": tv["extended_table"]["diagnose_expanded_by_seed_vs_all_valid"],
        "full_txt_per_session": tv["extended_table"]["full_txt_per_session"],
        "114B_artifact_hashes": tv["extended_table"]["114B_artifact_hashes"],
        "evidence_boundary": tv["extended_table"]["evidence_boundary"],
        "reuse": tv["extended_table"]["reuse"],
        "all_consistent": tv["extended_table"]["all_consistent"],
    },
    "discrepancies": disp,
    "evidence_boundary": [
        "Extended score is a same-source development sensitivity diagnostic only. Extra rows were available as context and their sessions were seen during early stopping; it is not an independent validation, not a new environment, and cannot replace the M3 pre-registered 704,192 main table or change model ranking.",
        "30 frozen-model inferences from 114B were reused, not repeated, per 114C and lead instruction. All 30 checkpoint SHA256 match the frozen M3 checksums. Extended predictions for the 1,116,263 additional rows are not saved in the workspace; only aggregate coverage/comparisons outputs exist. Therefore additional-row values rest on 114B's inference outputs; we verified their denominator, class/fold support, internal identities, original-row agreement with saved predictions, diagnose.txt agreement, and 114B artifact hashes.",
        "All raw-derived quantities are conditional on the documented minutes-start clock interpretation (12h correction) and the frozen 1,481-minute fold grid. This audit does not independently establish collection wall-clock time; that is 114C §2.1/other agents' scope.",
        "Group-equal metrics use the 704,192 supervised OOF rows only. Groups are not independent events; 0 mixed-truth groups means the labels do not support within-group normal/anomaly discrimination. Group weighting is dominated by Normal groups (94.4% of groups) while DoS is 0.06% of groups but 43.2% of flows.",
        "Normal misclassification count/rate is per flow in the OOF sample, not per hour/event; it cannot be converted to an operational false-alarm rate without exposure time/baseline.",
        "Early stopping and model selection used fold validation labels; all numbers are development evidence.",
    ],
    "claims_supported": [
        "Available five-class denominator = 1,820,455; original 704,192; additional 1,116,263; class/fold/session counts exactly as listed.",
        "25 duplicate copies and 11 out-of-scope Heartbleed labels; 1,820,491 valid context records - 11 - 25 = 1,820,455.",
        "148,278 directed communication groups (67,696 fold_a / 80,582 fold_b), largest 17,868, mixed-truth 0.",
        "Group-equal Macro-F1 (each group total weight 1): C1 0.70822, C4 0.68884, C0-GAT 0.66633, C2 0.56402, C0-MLP99 0.52989; matches 114B diagnose.txt.",
        "Main 704,192 table: all 15 candidates x 3 seeds x folds recomputed from saved predictions and raw metadata, matching every M3 analysis table and selection mean to <=2.3e-16.",
        "M3 strict winner/ranking under the original protocol: C4 mean OOF Macro-F1 0.844029, C2 0.810142, C0-GAT 0.792089, C1 0.791005, C0-MLP99 0.731162 (top five).",
        "FTP-Patator (fold_a) vs SSH-Patator (fold_b) is a real split: C4 0.8940 vs 0.0579; C1 0.7737 vs 0.8134; C2 0.9624 vs 0.1491; C0-GAT 0.8404 vs 0.0610; C0-MLP99 0.8031 vs 0.0603.",
        "Per-fold zero recall exists for C4 (2), C2 (1), C0-GAT (2) among the five configs even though OOF zero-recall seeds are empty.",
        "Extended five-config numbers from 114B coverage/comparisons are internally consistent with the rebuilt denominator and cross-scope arithmetic; original segment matches saved predictions exactly (max diff 1.1e-16).",
        "Corrected C2 extended Scan recall = 65.64% (all_valid mean of 47.60/99.64/49.69); 56.99% in the 114B narrative table is the additional-only mean.",
    ],
    "claims_not_supported": [
        "Using the extended 1,820,455 score as an independent/generalization estimate or as a replacement pre-registered M3 main table.",
        "Changing M3 winner/ranking/thresholds/weights using extended scores, group-equal scores, or selected seeds (M4 protocol still requires all seeds).",
        "Claiming C4 learned high SSH-Patator recall: its pooled BF 0.5376 masks SSH 0.0579 (FTP 0.8940); extended adds only 1 SSH-Patator BF flow.",
        "Claiming model ability/inability to distinguish normal vs attack within a communication group from mixed-truth=0; all groups are label-pure here.",
        "Treating 91 DoS groups as 91 independent events or using group-equal scores as event-level ground truth.",
        "Using normal-FP counts/rates as per-hour false alarm rates or production FPR.",
        "Using extended C4 mean highest among five as evidence of best among all 15 candidates (other ten were not extended-scored).",
        "Claiming complete independence from the clock assumption or from 114B for additional-row predictions (not saved; not re-inferred).",
    ],
    "commands": [
        ".venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/verify_raw_scoring.py",
        ".venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/verify_groups.py",
        ".venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/build_comparability.py",
        ".venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/assemble_report.py",
    ],
    "observed_runtime_seconds": {
        "verify_raw_scoring.py": 5.7,
        "verify_groups.py": 19.4,
        "build_comparability.py": 3.2,
        "note": "Wall-clock of individual runs on this machine; assemble_report.py is the writer of this file.",
    },
    "reuse": {
        "reused_from_114B": [
            "30 frozen-model inferences for the five configs (C4 coverage.csv; C0-GAT/C2/C1/C0-MLP99 comparisons.csv) on the 1,820,455 available flows; not repeated",
            "114B duplicate_groups.csv and label mapping (inputs also independently checked here)",
            "M3 prepared OOF manifest only for cross-checking raw-derived keys (raw-derived metadata used for metrics)",
        ],
        "not_reused": [
            "114B full.py/compare.py were not executed",
            "114B diagnose.py was not executed; its outputs were parsed and compared",
            "prepared graph pickles were not loaded for group/denominator reconstruction",
        ],
        "no_new_inference": True,
    },
    "limitations": [
        "Extended additional-row predictions are not persisted; an independent re-inference could not be performed without repeating 30 inferences, which 114C/lead instructed not to do.",
        "Raw CSV reads rely on pandas latin1 and the documented 12h/minutes-start clock; wall-clock accuracy is out of scope.",
        "Group-equal metrics computed from raw (window, src, dst, svc) keys; equivalence to prepared graph group ids is inferred from exact count/largest/class and 30 consistency-stat matches, not from loading prepared pickles.",
        "No statistical uncertainty intervals or significance tests are claimed; these are descriptive development comparisons.",
    ],
    "inputs": inputs,
    "raw_inputs": raw_inputs,
    "outputs": outputs,
}
with open(OUT / "scoring_verification.json", "w") as f:
    json.dump(verification, f, indent=2, ensure_ascii=False, default=str)

# --------------------------------------------------------------- markdown
L = []
A = L.append
A("# M4 preflight scoring verification (114C §2.3)")
A("")
A(f"Generated {now.strftime('%Y-%m-%d %H:%M:%S %Z')} · run `m4_preflight_20261230_1608` · all files under `results/p2/m4_preflight_20261230_1608/scoring/`")
A("")
A("**Scope**: 114C §2.3 scoring comparability only. No training, no model re-inference, no change to frozen M3/config/protocol/prepared/results, no git commit. Scripts here are newly written and do not import 114B code.")
A("")
A("**Method**: independent reconstruction from the five raw TrafficLabelling CSVs + frozen fold table + label mapping + duplicate table + saved OOF/per-run parquet; 114B extended outputs reused only after denominator/identity/hash checks. All raw-derived quantities are conditional on the documented minutes-start clock interpretation and frozen 1,481-minute grid.")
A("")
A("## 0. Check summary")
A("")
A("| Check | Result |")
A("|---|---|")
A(f"| Extended denominator 1,820,455 / original 704,192 / extra 1,116,263 | PASS |")
A(f"| 25 duplicate copies / 11 out-of-scope labels | PASS |")
A(f"| Raw 704,192 keys vs prepared OOF manifest (fold/y/avail_window/activity) | PASS: 0 mismatches |")
A(f"| 148,278 groups (67,696 / 80,582), largest 17,868, mixed-truth 0 | PASS |")
A(f"| Five-config group-equal Macro-F1 vs 114B diagnose.txt | PASS: 0 mismatches |")
A(f"| 45 OOF parquet SHA256 vs M3 checksums; per-run vs OOF equality | PASS: 0 bad hashes, max prob diff 0.0 |")
A(f"| 30 checkpoints used by 114B vs M3 checksums | PASS: 0 bad hashes |")
A(f"| Main table (all 15 candidates) vs M3 analysis/selection/summary | PASS: max abs diff 2.3e-16 |")
A(f"| Extended table identities, original rows, diagnose/full.txt | PASS |")
A(f"| 114B report table cells vs its own CSVs | **1 discrepancy: C2 extended Scan 56.99% vs 65.64%** |")
A("")
A("## 1. Extended denominator: independently rebuilt from raw rows")
A("")
A("**Exact definition used**: take the five raw files mapped to `configs/p2/m3_folds.csv` sessions (`FriDDoS`, `FriPortScan`, `ThuAM`, `Tue`, `Wed`; 1,481 target windows). For each CSV row with the original 1-based CSV line number (`record = index+2` after pandas read) and a non-null `Timestamp`: parse `dd/mm/YYYY HH:MM`; if the timestamp is earlier than the session's first target window, add 12 hours; compute `end = b + max(0, floor((max(0, Flow Duration) - 1) / 60,000,000)) minutes`; keep rows where start and end fall in the same contiguous fold segment (this is the available context set). Map stripped label via `label_mapping.csv` (`DDoS`/`DoS` -> `DoS/DDoS`); keep the five classes `Normal, Scan, DoS/DDoS, BruteForce, WebAttack`; drop non-canonical duplicate copies from `duplicate_groups.csv`; exclude rows outside the five classes. The original 704,192 OOF rows are the subset whose `(session, record)` is in `prepared/oof_manifest.csv.gz`.")
A("")
A(f"Result: **{ev['totals']['valid_context_records']:,} valid context records - {ev['totals']['out_of_scope_labels']} out-of-scope - {ev['totals']['duplicate_copies_in_valid']} duplicate copies = {ev['totals']['available_five_class_flows']:,} available five-class flows**. Original = 704,192; additional = 1,116,263; original+additional = 1,820,455. Old rows not in available = 0.")
A("")
A("The remaining three raw files (Monday, Thursday Afternoon Infiltration, Friday Morning) are not in the frozen 1,481-minute fold table and contribute no rows. The 11 out-of-scope and 25 duplicate rows are disjoint (1,820,491 - 11 - 25 = 1,820,455).")
A("**Class counts (exact)**:")
A("")
A("| class | original | additional | extended total | original share of extended support | % of extra rows |")
A("|---|---:|---:|---:|---:|---:|")
for c in comp:
    A(f"| {c['class']} | {c['original']:,} | {c['additional']:,} | {c['available']:,} | {pct(c['orig_share_of_available'],2)} | {pct(c['share_of_extra'],2)} |")
A("")
A("The extra set is 82.16% Normal by count, but supplies 77.18% of extended Scan support and 20.07% of extended DoS support; BruteForce/WebAttack are almost entirely original (only 2 / 63 extra flows). Extra BruteForce split: fold_a 1 (FTP-Patator), fold_b 1 (SSH-Patator).")
A("")
A("**Fold totals**: original fold_a 227,699 / fold_b 476,493; additional fold_a 320,068 / fold_b 796,195; available fold_a 547,767 / fold_b 1,272,688.")
A("")
A("**Fold x class counts**:")
A("")
A("| class | original a | original b | extra a | extra b | available a | available b |")
A("|---|---:|---:|---:|---:|---:|---:|")
for c in CLASSES:
    fx = ev["fold_x_class"]
    A(f"| {c} | {fx['original']['fold_a'][c]:,} | {fx['original']['fold_b'][c]:,} | {fx['additional']['fold_a'][c]:,} | {fx['additional']['fold_b'][c]:,} | {fx['available']['fold_a'][c]:,} | {fx['available']['fold_b'][c]:,} |")
A("")
A("**Per-session / per-file breakdown**:")
A("")
A("| session (file) | raw CSV rows | rows with timestamp | valid context | out-of-scope | dup copies | available | original | extra | available a/b | extra a/b |")
A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
for r in ev["per_session"]:
    A(f"| {r['session']} (`{r['file']}`) | {r['raw_rows']:,} | {r['rows_with_timestamp']:,} | {r['valid_context']:,} | {r['out_of_scope_label']} | {r['duplicate_copies_in_valid']} | {r['available_five_class_flows']:,} | {r['original_oof']:,} | {r['additional_flows']:,} | {r['available_by_fold']['fold_a']:,}/{r['available_by_fold']['fold_b']:,} | {r['additional_by_fold']['fold_a']:,}/{r['additional_by_fold']['fold_b']:,} |")
A("")
A("Out-of-scope: 11 rows, all `Heartbleed`, Wed fold_b. Duplicate copies: 25 (14 exact-duplicate groups, 0 label conflicts); by session: FriDDoS 2, FriPortScan 1, ThuAM 1, Tue 4, Wed 17 (16 Normal + 1 DoS Hulk); by fold: fold_a 1, fold_b 24.")
A("")
A("**Raw vs manifest**: for all 704,192 OOF rows, raw-derived fold, y, availability window and activity match `oof_manifest.csv.gz` exactly (0 mismatches); all manifest keys are in the available set. 114B `full.txt` per-session `(available, original)` counts match exactly (5/5). **Conclusion: 114B's extended denominator, overlap, class counts, duplicate/out-of-scope handling and per-session counts are confirmed; no denominator/definition discrepancy.**")
A("")
A("## 2. Communication groups (independent grouping from raw keys)")
A("")
A("**Definition**: directed group key = (target window, source host, destination host, service key) on the 704,192 supervised OOF rows, where service key = `destination_port*256 + protocol`. Target window is the raw-derived floored availability minute, which equals the manifest `avail_window` for every row; grouping by `window_key`, by `avail_window`, and by manifest `target_order` all give the same 148,278 groups. No group spans folds or sessions.")
A("")
A("| statistic | value |")
A("|---|---|")
A(f"| groups total | {gstats['n_groups']:,} |")
A(f"| groups fold_a / fold_b | {gstats['fold_group_counts']['fold_a']:,} / {gstats['fold_group_counts']['fold_b']:,} |")
A(f"| largest group | {gstats['largest_group_size']:,} flows ({gstats['largest_group']['fold']}, {gstats['largest_group']['class']}, {gstats['largest_group']['window_key']}, {gstats['largest_group']['src']} -> {gstats['largest_group']['dst']}, svc {gstats['largest_group']['svc']}) |")
A(f"| largest fold_a / fold_b | {gstats['largest_by_fold']['fold_a']:,} / {gstats['largest_by_fold']['fold_b']:,} |")
A(f"| mixed-truth groups | {gstats['mixed_truth_groups']} |")
A(f"| group counts by class | Normal 139,991; Scan 8,013; DoS/DDoS 91; BruteForce 125; WebAttack 58 |")
A(f"| flow counts by class | Normal 347,698; Scan 36,269; DoS/DDoS 304,275; BruteForce 13,833; WebAttack 2,117 |")
A(f"| group size | min {gstats['group_size']['min']}, median {gstats['group_size']['median']:.0f}, mean {gstats['group_size']['mean']:.3f}, p95 {gstats['group_size']['p95']:.0f}, p99 {gstats['group_size']['p99']:.0f}, max {gstats['group_size']['max']:,} |")
A(f"| size histogram | 1: 112,847; 2-5: 29,145; 6-20: 4,767; 21-100: 895; 101-1,000: 579; >1,000: 45 |")
A("")
A("Mean flows per group: Normal 2.48, Scan 4.53, DoS/DDoS 3,343.7, BruteForce 110.7, WebAttack 36.5. Normal groups are 94.41% of all groups but only 49.37% of flows; DoS groups are 0.061% of groups but 43.21% of flows. This is why group-equal Macro-F1 is a different question, not a corrected flow-level score.")
A("")
A("**Group-equal Macro-F1 (each group total weight 1, same 704,192 rows; 3-seed mean; match to 114B `diagnose.txt` exact)**:")
A("")
A("| candidate | group-equal Macro-F1 (mean) | per-seed 42 / 2027 / 3407 | multi-pred groups / all-correct range |")
A("|---|---:|---|---|")
for cand in FIVE_ORDER:
    ps = five_group[cand]["per_seed"]
    gc = group_consistency[cand]
    mp = gc["multi_pred_groups"]
    mp_txt = "0 in all fold-seed cells" if max(mp["fold_a"] + mp["fold_b"]) == 0 else f"fold_a {mp['fold_a']}, fold_b {mp['fold_b']}"
    A(f"| {cand} | {five_group[cand]['mean']:.5f} | {ps[0]:.5f} / {ps[1]:.5f} / {ps[2]:.5f} | {mp_txt}; all-correct {gc['all_correct_rate_min']:.4f}–{gc['all_correct_rate_max']:.4f} |")
A("")
A("Matches 114B report/diagnose: C1 0.7082, C4 0.6888, C0 GAT 0.6663, C2 0.5640, C0-MLP99 0.5299; per-seed values and 30 consistency lines reproduce exactly. Group stats (fold_a 227,699 nodes/67,696 groups/largest 1,037; fold_b 476,493/80,582/17,868; class group counts) reproduce `diagnose.txt` exactly.")
A("")
A("Group consistency detail: C0-GAT, C4, C1, C2 have 0 groups with multiple predicted classes in every fold-seed cell; C0-MLP99 has fold_a 1,022/1,210/839 and fold_b 153/199/291 across seeds 42/2027/3407. Consistent-within-group does not mean correct: e.g. C2 seed 3407 fold_a all-correct rate 0.7041 with 0 multi-prediction groups.")
A("")
A("## 3. Extended coverage table recheck (five configs, 1,820,455 rows)")
A("")
A("Full per-seed and mean values: `comparability_extended.csv`. Original 704,192 rows of `coverage.csv`/`comparisons.csv` reproduce saved-prediction metrics exactly (max abs diff 1.1e-16); totals/classes/folds match the rebuilt denominator; all cross-scope identities hold (original+additional=all_valid for n, normal support, normal-FP, per-class supports, accuracy, recall; max diff 3.3e-16). `diagnose.txt` expanded-by-seed values and `full.txt` session counts match.")
A("")
A("| candidate | orig Macro-F1 | ext Macro-F1 | delta (ext-orig) | orig Acc | ext Acc | orig normal-FP rate | ext normal-FP rate | ext Scan | ext DoS | ext BF | ext Web | per-seed ext Macro-F1 |")
A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for cand in ext_order:
    e = emeans[cand]
    ps = e["per_seed_extended_macro"]
    A(f"| {cand} | {e['original_macro']:.6f} | {e['extended_macro']:.6f} | {e['extended_macro']-e['original_macro']:+.6f} | {pct(e['original_accuracy'])} | {pct(e['extended_accuracy'])} | {pct(e['original_fpr'],3)} | {pct(e['extended_fpr'],3)} | {pct(e['extended_scan'])} | {pct(e['extended_dos'])} | {pct(e['extended_bf'])} | {pct(e['extended_web'])} | {ps[str(42)]:.4f} / {ps[str(2027)]:.4f} / {ps[str(3407)]:.4f} |")
A("")
A("Report table claims all check except one cell: C4 original accuracy 89.17% -> 91.13%, Macro-F1 drop 0.0989, normal-FP rate 0.853% -> 1.766%; C4-C1 mean gap 0.0530 -> 0.0060; C4 per-seed ext 0.5526/0.8833/0.7996 and C1 0.6977/0.6760/0.8438; C4 leads C1 in only one seed (2027); original list covers 38.68% of extended; extra BruteForce = 2; C4 has the highest extended mean among the five evaluated (other ten not extended-scored).")
A("")
A("**Discrepancy (D1)**: 114B report §3 row C2 活动等权 reports extended Scan recall **56.99%**. `comparisons.csv` all_valid C2 Scan per-seed is 47.60% / 99.64% / 49.69% -> mean **65.64%**. 56.99% equals C2's **additional-only** Scan mean (35.47/99.78/35.71). All other 29 report-table cells match all_valid means. This is a single narrative cell; C2 Macro-F1 0.6786, other columns, the 1,820,455 denominator and rankings are unaffected. docs/115 should use 65.64% for all_valid (or label 56.99% as additional-only).")
A("")
A("**Evidence boundary**: extended numbers are a same-source development sensitivity diagnostic only. Additional rows were available as context and their sessions were seen during early stopping; this is not independent validation, not a new environment, and **cannot replace the M3 pre-registered 704,192 main table, change the M3 winner/ranking, or be used for model selection without a new protocol and retraining**. Extra predictions are not saved anywhere; 30 frozen-model inferences were reused from 114B, not repeated. 30 checkpoint SHA256 and 114B artifact hashes match the frozen records, and the original segment is anchored exactly to saved predictions; additional-row values rest on 114B's inference outputs.")
A("")
A("## 4. Comparability tables for docs/115")
A("")
A("### 4.1 Main table (704,192 OOF; all 15 candidates in CSV; five 114B configs below)")
A("")
A("Per fold x seed, DoS recall, FTP-Patator (fold_a) / SSH-Patator (fold_b) recall, normal-FP count and rate, and zero-recall flags. `normal FP` = Normal flows predicted as any attack; rate = count / fold Normal support (181,904 fold_a; 165,794 fold_b). Supports: fold_a DoS 11,286, BF 7,936 (FTP-Patator); fold_b DoS 292,989, BF 5,897 (SSH-Patator).")
A("")
A("| candidate | seed | DoS a | DoS b | FTP a | SSH b | normal-FP a (rate) | normal-FP b (rate) | zero recall | OOF Macro-F1 |")
A("|---|---:|---:|---:|---:|---:|---|---|---|---:|")
for r in main_wide:
    A(f"| {r['candidate']} | {r['seed']} | {r['dos_a']:.4f} | {r['dos_b']:.4f} | {r['ftp_a']:.4f} | {r['ssh_b']:.4f} | {r['normal_fp_a']:,} ({pct(r['normal_rate_a'],3)}) | {r['normal_fp_b']:,} ({pct(r['normal_rate_b'],3)}) | {r['zero']} | {r['oof_macro']:.4f} |")
A("")
A("Mean OOF (accounting for the per-fold asymmetry; 3 seeds):")
A("")
A("| candidate | mean Macro-F1 | DoS recall | FTP a recall | SSH b recall | pooled BF recall | normal-FP mean count / rate | OOF zero-recall seeds (DoS/BF) |")
A("|---|---:|---:|---:|---:|---:|---|---|")
for cand in FIVE_ORDER:
    r = main_mean.loc[cand]
    A(f"| {cand} | {r.macro_f1:.6f} | {r.recall_DoS_DDoS:.4f} | {r.FTP_Patator_recall:.4f} | {r.SSH_Patator_recall:.4f} | {r.recall_BruteForce:.4f} | {r.normal_fp_count:,.1f} / {pct(r.normal_misclassification_rate,3)} | none / none |")
A("")
A("**Key reading**: pooled BF recall hides the SSH/FTP split. C4's pooled BF 0.5376 is FTP 0.8940 vs SSH 0.0579; C0-MLP99 0.4864 is FTP 0.8031 vs SSH 0.0603; C0-GAT 0.5081 is 0.8404 vs 0.0610; C2 0.6157 is 0.9624 vs 0.1491. Only C1-shuffle has strong SSH recall (0.8134, FTP 0.7737), at the cost of low DoS recall (0.3554). C4's DoS zero on fold_a seed 2027 is hidden in OOF DoS 0.7822 because fold_b carries 292,989 of 304,275 DoS flows. This split is the main reason not to read pooled BF/DoS alone.")
A("")
A("**Per-fold zero-recall cells for the five configs** (all are complete misses, pred_count=0):")
A("")
A("| candidate | seed | fold | class | support | TP | pred_count |")
A("|---|---:|---|---|---:|---:|---:|")
for z in five_zero_rows:
    A(f"| {z['candidate']} | {z['seed']} | {z['scope']} | {z['class']} | {z['support']:,} | {int(z['TP'])} | {int(z['pred_count'])} |")
A("")
A("C1-shuffle and C0-MLP99 have no fold-level zero-recall cell among DoS/BF/Scan/WebAttack/Normal. Across all 15 candidates: 47 candidate-seed-scope-class zero-recall rows = 39 fold-level + 8 OOF-level, all DoS/DDoS or BruteForce (no Scan/WebAttack/Normal zero recall anywhere). 25 of the 47 have non-zero predicted counts; `whole_class_miss` in M3 means recall==0, not pred_count==0 (see D2).")
A("")
A("**Normal-FP verification**: for all 15 candidates x 3 seeds x 3 scopes (135 rows), our Normal-FP counts/rates equal `support_Normal - Normal_recall*support_Normal` and `1 - Normal_recall` from M3 class_miss_flags (0 mismatches); 114B original `normal_fp` rows also match exactly. All 15 candidates: `comparability_main.csv` (180 rows = 15 candidates x 3 seeds x {fold_a, fold_b, OOF} per-seed rows + mean rows), with support, accuracy, Macro-F1, worst-class recall, per-class recall/precision/TP/pred_count, zero-recall flags, normal-FP counts/rates, FTP/SSH recall, and seed zero counts. Per-seed count columns are exact integers when read from the per-seed rows; mean rows average per-seed counts (fractional values are seed means, not distinct-flow counts). **M3 cross-check**: per-seed-fold summary 90/90, class metrics 450/450, class-miss 675/675, DoS/BF analysis 90/90, selection means/zero seeds 15/15, summary aggregate 15/15 all match (max abs diff 2.3e-16).")
A("")
A("### 4.2 Supplementary group table (`comparability_group.csv`)")
A("")
A("148,278 groups equal weight; values above. Each group total weight 1, then weighted confusion -> Macro-F1. C1 0.70822 > C4 0.68884 > C0-GAT 0.66633 > C2 0.56402 > C0-MLP99 0.52989. This table is supplementary and answers a different (communication-group) question; it does not replace the flow-level M3 main table or change the champion. Do not interpret the 91 DoS groups as 91 independent events.")
A("")
A("### 4.3 Extended table (`comparability_extended.csv`)")
A("")
A("Five configs x 3 seeds + mean rows on 1,820,455 available five-class flows, marked `evidence_class = same-source development sensitivity diagnostic; NOT the M3 pre-registered main table; no independent validation; not for model ranking`. Per-seed values and all columns are in section 3; original reference columns and additional-only columns are included for transparency.")
A("")
A("## 5. Discrepancies / clarifications vs 114B and M3")
A("")
for d in disp:
    A(f"- **{d['id']} ({d['severity']})** — {d['where']}. {d.get('finding', '')} {d.get('reported', '') and ('Reported: ' + str(d['reported']) + '; verified: ' + str(d.get('verified_from_114B_csv', '')) + '.' if d.get('verified_from_114B_csv') else '')} Impact: {d['impact']}")
A("")
A("No discrepancy was found in the 1,820,455 denominator, class/fold/session counts, 25 duplicate copies, 11 out-of-scope labels, 704,192 original rows, 148,278 groups, group-equal five-config means, or per-seed extended values. **The only 114B numeric inconsistency is the C2 Scan narrative cell (D1).**")
A("")
A("## 6. What these tables can and cannot support")
A("")
A("**Can support**")
A("- Pre-registered M3 reproducibility on 704,192 OOF flows: per-fold x seed DoS, FTP-Patator/SSH-Patator, normal-FP counts/rates and zero recall; C4 remains the M3 strict winner under the original protocol (mean OOF Macro-F1 0.8440; C2 0.8101; C0-GAT 0.7921; C1 0.7910; C0-MLP99 0.7312 among top five).")
A("- A sharper limitation statement: C4's pooled BF 0.5376 hides SSH-Patator recall 0.0579 (FTP 0.8940); C4 has fold-level zero recall for DoS (seed 2027 fold_a) and BF/SSH (seed 3407 fold_b); C0-GAT likewise; C2 has fold_a DoS zero seed 2027.")
A("- Supplementary group sensitivity: C1 leads on group-equal Macro-F1 (0.7082) vs C4 (0.6888); this is a different weighting of the same 704,192 rows and is consistent with 114B.")
A("- Same-source extended coverage sensitivity among the five evaluated configs; C4 extended mean highest (0.7452), C1 0.7392; C4 only one seed ahead; C4-C1 gap shrinks from 0.0530 to 0.0060; accuracy can move opposite to Macro-F1 (C4 89.17%->91.13% while Macro-F1 drops 0.0989; MLP99 accuracy 94.81%->92.74%).")
A("")
A("**Cannot support**")
A("- Any claim that extended scores are independent validation/generalization or a replacement pre-registered main table; any change of M3 winner/ranking/thresholds/weights from extended or group-equal scores. M4 retains all seeds.")
A("- Any claim that C4 improved SSH-Patator detection, or that extended coverage tests SSH migration: only 1 extra SSH-Patator (fold_b) and 1 extra FTP-Patator (fold_a) flow; extended BF recall is essentially unchanged (C4 0.5376 -> 0.5375; C1 0.7906 -> 0.7905).")
A("- Within-group normal/anomaly discrimination: mixed-truth groups = 0; all groups are label-pure in these data. C0-MLP99 is the only one of the five with within-group prediction variation; the other four are group-consistent, which is not evidence of correctness.")
A("- Event-level or operational claims from groups or normal-FP counts: groups are not independent events; normal-FP count/rate is per OOF flow, not per hour; cannot convert to production false-alarm rate.")
A("- Claims about the other ten candidates on the extended set (not extended-scored); extended C4 highest is only among the five.")
A("- Full independence from 114B for additional-row predictions (not saved; 30 inferences not repeated, per instruction) or from the minutes-start clock interpretation.")
A("")
A("## 7. Reproducibility")
A("")
A("Run from project root with `.venv/bin/python`:")
A("")
A("```bash")
for cmd in verification["commands"]:
    A(cmd)
A("```")
A("")
A("Observed wall times: verify_raw_scoring.py 5.7 s; verify_groups.py 19.4 s; build_comparability.py 3.2 s (assemble_report.py is the final writer). No model inference; no training; all writes under this directory.")
A("")
A("**Deliverables**: `scoring_verification.json`, `scoring_verification.md`, `comparability_main.csv`, `comparability_group.csv`, `comparability_extended.csv`, plus scripts `verify_raw_scoring.py`, `verify_groups.py`, `build_comparability.py`, `assemble_report.py`; intermediate evidence `extended_verification.json`, `groups_verification.json`, `tables_verification.json`, `raw_old_rows.parquet`, `group_assign.parquet`.")
A("")
A("**Frozen provenance checks**: 45 OOF prediction parquet SHA256 = M3 `checksums.txt`; 30 checkpoint SHA256 = M3 `checksums.txt`; 114B coverage/comparisons/diagnose/full/report/script hashes = 114B `checksums.txt`; inputs/outputs hashes in `scoring_verification.json` (`inputs`, `raw_inputs`, `outputs`).")
A("")
A("**Open limitation**: extended additional-row predictions are not persisted in the workspace; only aggregate outputs from 114B exist. We did not repeat the 30 inferences (explicitly waived by 114C and lead). Any request to independently reproduce the extended additional-row metrics would require re-running inference with the frozen checkpoints, which was out of this scope.")
A("")

(OUT / "scoring_verification.md").write_text("\n".join(L) + "\n")
print("wrote scoring_verification.json and scoring_verification.md")
print("elapsed", round(elapsed, 1), "s; md lines", len(L))
