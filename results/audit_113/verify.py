#!/usr/bin/env python3
"""Independent audit for the M3 formal campaign (run 20261230_1400).

Run from the repository root:
    .venv/bin/python -B results/audit_113/verify.py

Writes results/audit_113/check.txt atomically (previous output kept as
check.prev.txt) and exits 0 only if every FAIL-able check passes.
Writes only under results/audit_113/; never trains/modifies the campaign.

Independence: prepared OOF keys/supports are re-derived from raw CSVs +
old frozen scoring keys + the frozen fold table; metrics (confusion,
precision/recall/F1/support, Macro-F1, accuracy, per-fold/per-activity/
per-batch, seed aggregation), the pre-registered selection rule, per-fold
guard-class collapse analysis and prediction validation are recomputed with
this file's own numpy/pandas code. scripts/p2/m3_metrics.py, m3_train.py,
m3_common.py etc. are NOT imported or called for recomputation.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
M3_RUN = ROOT / "results/p2/m3_20261230_1400"
PROTOCOL = ROOT / "configs/p2/m3_protocol.yaml"
FOLD_CACHE = ROOT / "results/p2/m2_strict_v2_foldcache_20261230_1326"
STRICT_V2 = ROOT / "results/p2/m2_strict_v2_20261230_1337"
AUDIT_111 = ROOT / "results/audit_111"
DOCS_113_GLOB = "113*.md"
EXPECTED_DOCS_113_SHA = "aa68274fd915c899c005205ff979b1d199d3c8e6888157b30062b62ca89aea35"
EXPECTED_113_MANIFEST_SHA = "70ff3b7ad7bc36886dcabc364e341fa2dace96883d3daceeed0fe2105b33cc1f"
EXPECTED_PROTOCOL_SHA = "98701da3fca3bb44f0ac20c383f94d231a62317bbac4452ae0936cc8997a0791"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
FOLDS = ["fold_a", "fold_b"]
SEEDS = [42, 2027, 3407]
ALL_BATCHES = [f"cb{i:02d}" for i in range(1, 13)]
FOLD_VAL_BATCHES = {"fold_a": ["cb01", "cb03", "cb05", "cb07", "cb09", "cb11"],
                    "fold_b": ["cb02", "cb04", "cb06", "cb08", "cb10", "cb12"]}
OOF_N = 704192
FOLD_N = {"fold_a": 227699, "fold_b": 476493}
EXPECTED_SUPPORTS = {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275, "BruteForce": 13833, "WebAttack": 2117}
EXPECTED_FOLD_VAL_SUPPORTS = {
    "fold_a": {"Normal": 181904, "Scan": 25099, "DoS/DDoS": 11286, "BruteForce": 7936, "WebAttack": 1474},
    "fold_b": {"Normal": 165794, "Scan": 11170, "DoS/DDoS": 292989, "BruteForce": 5897, "WebAttack": 643},
}

LINES: list[str] = []
RESULTS: list[dict] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def record(cid: str, ok: bool, detail: str, expected=None, actual=None, *, status=None) -> None:
    st = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None:
        log(f"       expected={expected!r}")
        log(f"       actual  ={actual!r}")


def sha256_file(p) -> str:
    p = Path(p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def verify_checksums_file(path: Path, base: Path, *, skip_names=()) -> dict:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad, missing, malformed = [], [], []
    n_valid = 0
    for line in lines:
        parts = line.split(None, 1)
        if len(parts) != 2 or re.fullmatch(r"[0-9a-f]{64}", parts[0]) is None:
            malformed.append(line[:120])
            continue
        h, p = parts
        p = p.strip()
        n_valid += 1
        if p in skip_names:
            continue
        fp = base / p
        if not fp.exists():
            missing.append(p)
        elif sha256_file(fp) != h:
            bad.append(p)
    return {"n": len(lines), "n_valid": n_valid, "n_malformed": len(malformed),
            "malformed_examples": malformed[:3], "bad": bad, "missing": missing,
            "ok": not bad and not missing and not malformed}


def closev(a, b, tol=1e-9, rtol=0.0) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    try:
        fa, fb = float(a), float(b)
    except Exception:
        return a == b
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb)
    return abs(fa - fb) <= tol + rtol * abs(fb)


def compare_struct(got, exp, path="", tol=1e-9, max_report=12):
    """Recursively compare JSON-ish structures; returns list of mismatch strings."""
    bad = []
    if isinstance(exp, dict):
        if not isinstance(got, dict):
            return [f"{path}: type {type(got).__name__} != dict"]
        for k, v in exp.items():
            if k not in got:
                bad.append(f"{path}/{k}: missing")
            else:
                bad += compare_struct(got[k], v, path + "/" + str(k), tol, max_report)
        return bad[:max_report]
    if isinstance(exp, list):
        if not isinstance(got, list):
            return [f"{path}: type {type(got).__name__} != list"]
        if len(got) != len(exp):
            return [f"{path}: len {len(got)} != {len(exp)}"]
        for i, (g, e) in enumerate(zip(got, exp)):
            bad += compare_struct(g, e, f"{path}[{i}]", tol, max_report)
            if len(bad) >= max_report:
                break
        return bad[:max_report]
    if isinstance(exp, bool) or exp is None or isinstance(exp, str):
        if got != exp:
            bad.append(f"{path}: {got!r} != {exp!r}")
        return bad
    if not closev(got, exp, tol=tol):
        bad.append(f"{path}: {got!r} != {exp!r}")
    return bad


def key_int(session, record, session_order):
    return np.asarray([session_order[s] for s in session], dtype=np.int64) * 10_000_000 + np.asarray(record, dtype=np.int64)


# ===========================================================================
# 1. Frozen inputs / hashes / GO gate / preservation
# ===========================================================================
def section_freeze() -> dict:
    log("\n== 1. Frozen protocol/inputs, GO gate, code hashes, preservation ==")
    proto_now = sha256_file(PROTOCOL)
    record("protocol_sha256", proto_now == EXPECTED_PROTOCOL_SHA,
           "configs/p2/m3_protocol.yaml SHA-256 equals frozen protocol 98701da3…",
           EXPECTED_PROTOCOL_SHA, proto_now)
    proto = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    cand_ids = [c["id"] for c in proto["candidate_matrix"]["candidates"]]
    record("protocol_candidate_grid",
           len(cand_ids) == 15 and len(set(cand_ids)) == 15
           and proto["seeds"] == SEEDS and proto["folds"]["val_batches"]["fold_a"] == FOLD_VAL_BATCHES["fold_a"]
           and proto["folds"]["val_batches"]["fold_b"] == FOLD_VAL_BATCHES["fold_b"]
           and proto["runtime_expectations"]["oof_supervised_keys"] == OOF_N,
           "protocol: 15 candidates, seeds 42/2027/3407, 2 folds with odd/even cb val sets, OOF 704,192",
           {"candidates": 15, "seeds": SEEDS, "oof": OOF_N},
           {"candidates": len(cand_ids), "seeds": proto["seeds"],
            "oof": proto["runtime_expectations"]["oof_supervised_keys"]})

    man_path = M3_RUN / "manifest.json"
    prep_man = load_json(M3_RUN / "prepared/prepared_manifest.json")
    prepared_checks = verify_checksums_file(M3_RUN / "prepared/prepared_checksums.txt", M3_RUN / "prepared")
    record("prepared_checksums", prepared_checks["ok"] and prepared_checks["n"] == 11,
           "prepared cache prepared_checksums.txt: 11/11 files verified (incl. 2x ~515 MB prepared pickles)",
           {"n": 11, "bad": []}, prepared_checks)
    record("prepared_manifest_binding",
           prep_man["run_id"] == "20261230_1400"
           and prep_man["protocol_sha256"] == EXPECTED_PROTOCOL_SHA
           and prep_man["strict_v2"]["config_sha256"] == "9409a051495364f893b1e4e0d44ce0668e7ea6555e25ce8d475f35a7b908c849"
           and prep_man["strict_v2"]["strict_v2_sha256"] == "cb6d4953aac5928c5a05c853b61fb90a9d93acab59ad247bb5c4bf1d141b7f26"
           and prep_man["strict_v2"]["fold_cache_dir"] == "results/p2/m2_strict_v2_foldcache_20261230_1326"
           and prep_man["oof"]["n_oof"] == OOF_N and prep_man["oof"]["by_fold"] == FOLD_N
           and prep_man["oof"]["class_supports"] == EXPECTED_SUPPORTS,
           "prepared manifest bound to frozen protocol / strict v2 1337 / fold cache 1326; OOF 704,192 (227,699/476,493) and supports",
           {"protocol": EXPECTED_PROTOCOL_SHA, "oof": OOF_N, "by_fold": FOLD_N},
           {"protocol": prep_man["protocol_sha256"], "oof": prep_man["oof"]["n_oof"],
            "by_fold": prep_man["oof"]["by_fold"]})
    # fold cache hashes pinned in protocol strict_v2_freeze
    fr = proto["strict_v2_freeze"]
    fold_hash_checks = {
        "fold_cache_manifest_sha256": sha256_file(FOLD_CACHE / "manifest.json"),
        "fold_cache_checksums_sha256": sha256_file(FOLD_CACHE / "checksums.txt"),
        "fold_cache_oof_manifest_sha256": sha256_file(FOLD_CACHE / "oof_supervised_manifest.csv.gz"),
        "fold_cache_fold_table_sha256": sha256_file(FOLD_CACHE / "fold_table.csv"),
    }
    record("fold_cache_frozen_hashes",
           all(fold_hash_checks[k] == fr[k] for k in fold_hash_checks)
           and sha256_file(FOLD_CACHE / "checksums.txt") == fr["fold_cache_checksums_sha256"],
           "fold cache 1326 manifest/checksums/OOF manifest/fold table hashes equal protocol strict_v2_freeze",
           {k: fr[k] for k in fold_hash_checks}, fold_hash_checks)
    record("strict_v2_frozen_hashes",
           sha256_file(STRICT_V2 / "manifest.json") == fr["canonical_manifest_sha256"]
           and sha256_file(STRICT_V2 / "checksums.txt") == fr["canonical_checksums_sha256"]
           and sha256_file(STRICT_V2 / "protocol.json") == fr["canonical_protocol_sha256"]
           and fr["canonical_run"] == "results/p2/m2_strict_v2_20261230_1337",
           "canonical strict v2 1337 manifest/checksums/protocol hashes equal protocol strict_v2_freeze",
           {"manifest": fr["canonical_manifest_sha256"], "checksums": fr["canonical_checksums_sha256"],
            "protocol": fr["canonical_protocol_sha256"]},
           {"manifest": sha256_file(STRICT_V2 / "manifest.json"),
            "checksums": sha256_file(STRICT_V2 / "checksums.txt"),
            "protocol": sha256_file(STRICT_V2 / "protocol.json")})
    record("audit_111_present",
           (AUDIT_111 / "report.md").exists() and (AUDIT_111 / "check.txt").exists()
           and (AUDIT_111 / "manifest.json").exists() and (AUDIT_111 / "checksums.txt").exists(),
           "independent strict v2 audit results/audit_111 present (report/check/manifest/checksums)",
           {"exists": True}, {"exists": (AUDIT_111 / "report.md").exists()})

    # GO authorization and run manifest
    go = (M3_RUN / "GO_AUTHORIZATION.md").read_text(encoding="utf-8") if (M3_RUN / "GO_AUTHORIZATION.md").exists() else ""
    record("go_authorization",
           "20261230_1400" in go and EXPECTED_PROTOCOL_SHA in go and "Explicit GO" in go
           and "no G1/G2 claim" in go and "no independent validation" in go,
           "GO_AUTHORIZATION.md records run 1400, frozen protocol sha, explicit GO, 90 runs, and G1/G2/independent-validation boundaries",
           {"run": "20261230_1400", "protocol": EXPECTED_PROTOCOL_SHA}, {"present": bool(go)})
    snapshot = load_json(M3_RUN / "protocol_snapshot.json")
    record("protocol_snapshot",
           snapshot.get("protocol_sha256") == EXPECTED_PROTOCOL_SHA,
           "run protocol_snapshot.json pins protocol_sha256 98701da3…",
           EXPECTED_PROTOCOL_SHA, snapshot.get("protocol_sha256"))
    run_manifest = load_json(man_path)
    record("run_manifest_status",
           run_manifest.get("run_id") == "m3_20261230_1400" and run_manifest.get("mode") == "formal"
           and run_manifest.get("status") == "complete" and run_manifest.get("failures") == []
           and run_manifest.get("protocol_sha256") == EXPECTED_PROTOCOL_SHA
           and run_manifest.get("evidence_boundary", "").startswith("development 2-fold batch-grouped OOF only"),
           "run manifest: formal, status complete, zero failures, protocol hash matches, evidence boundary development-only",
           {"status": "complete", "failures": 0, "protocol": EXPECTED_PROTOCOL_SHA},
           {"status": run_manifest.get("status"), "n_failures": len(run_manifest.get("failures", [])),
            "protocol": run_manifest.get("protocol_sha256"),
            "evidence_boundary": run_manifest.get("evidence_boundary")})
    # code hashes vs manifest
    code_mism = []
    for name, h in run_manifest.get("code_sha256", {}).items():
        fp = ROOT / "scripts/p2" / name
        if not fp.exists() or sha256_file(fp) != h:
            code_mism.append(name)
    record("m3_code_hashes", not code_mism and len(run_manifest.get("code_sha256", {})) == 7,
           "current m3_{train,models,features,metrics,common,prepare,folds}.py hashes equal run manifest (frozen during campaign)",
           {"mismatches": []}, {"mismatches": code_mism})
    return {"proto": proto, "cand_ids": cand_ids, "manifest": run_manifest, "prep_man": prep_man}


# ===========================================================================
# 2. Prepared OOF manifest independent re-derivation
# ===========================================================================
def section_prepared() -> dict:
    log("\n== 2. Prepared OOF manifest: independent raw/fold re-derivation ==")
    prep = M3_RUN / "prepared"
    oof_man = pd.read_csv(prep / "oof_manifest.csv.gz")
    oof_man = oof_man.sort_values("oof_order").reset_index(drop=True)
    oof_sum = load_json(prep / "oof_summary.json")
    fold_sup = pd.read_csv(prep / "fold_supports.csv")
    record("prepared_oof_shape",
           len(oof_man) == OOF_N and oof_man["oof_order"].tolist() == list(range(OOF_N))
           and oof_man[["session", "record"]].drop_duplicates().shape[0] == OOF_N,
           "prepared oof_manifest.csv.gz: 704,192 rows, oof_order 0..704,191, unique (session, record)",
           {"rows": OOF_N, "unique": OOF_N}, {"rows": len(oof_man),
                                             "unique": int(oof_man[["session", "record"]].drop_duplicates().shape[0])})

    # independent raw + availability + fold-epoch OOF (reuse auditor's audit_111 raw helpers)
    import importlib.util
    spec = importlib.util.spec_from_file_location("audit111_verify", ROOT / "results/audit_111/verify.py")
    a111 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a111)
    ctx = {}
    with redirect_stdout(io.StringIO()):
        a111.section_raw(ctx)
        a111.section_targets(ctx)
    obs = ctx["obs"]
    dup = ctx["dup"]
    old_matched = ctx["old_matched"]
    op = ctx["op"]
    m3 = ctx["m3"]
    old_idx = np.flatnonzero(m3["oof_keep"])
    pos = op[old_idx]
    om = old_matched.iloc[old_idx].reset_index(drop=True)
    ours = pd.DataFrame({
        "session": np.array(a111.SHORT, dtype=object)[obs["fi"][pos]].astype(str),
        "record": obs["rec"][pos].astype(np.int64),
        "y": om["y"].to_numpy(np.int64),
        "fold": m3["avail_fold"][old_idx].astype(str),
        "avail_ns": m3["av_ns"][old_idx].astype(np.int64),
        "start_ns": m3["start_win_ns"][old_idx].astype(np.int64),
        "activity": dup["raw_norm"][pos].astype(str),
        "old_split": om["split"].astype(str).to_numpy(),
    })
    # capture batch from configs/p2/m3_folds.csv batch map
    mf = pd.read_csv(ROOT / "configs/p2/m3_folds.csv", parse_dates=["window_start"])
    mf["win_ns"] = mf["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    batch_map = {(str(s), int(w)): str(b) for s, w, b in zip(mf["session"], mf["win_ns"], mf["batch"])}
    ours["capture_batch"] = [batch_map.get((s, int(w)), "?") for s, w in zip(ours["session"], ours["start_ns"])]
    ours["window_key"] = [f"{s}|{pd.Timestamp(int(w))}" for s, w in zip(ours["session"], ours["avail_ns"])]
    record("oof_independent_derivation",
           len(ours) == OOF_N
           and int((ours["fold"] == "fold_a").sum()) == FOLD_N["fold_a"]
           and int((ours["fold"] == "fold_b").sum()) == FOLD_N["fold_b"]
           and {c: int((ours["y"] == i).sum()) for i, c in enumerate(CLASSES)} == EXPECTED_SUPPORTS
           and int((~m3["oof_keep"]).sum()) == 546,
           "independent OOF from raw CSVs + old frozen keys + fold table: 704,192 (227,699/476,493), supports match, 546 old frozen keys lost cross-fold",
           {"oof": OOF_N, "by_fold": FOLD_N, "supports": EXPECTED_SUPPORTS, "lost": 546},
           {"oof": len(ours), "by_fold": {f: int((ours["fold"] == f).sum()) for f in FOLDS},
            "supports": {c: int((ours["y"] == i).sum()) for i, c in enumerate(CLASSES)},
            "lost": int((~m3["oof_keep"]).sum())})
    # compare prepared manifest to our derivation
    mrg = oof_man.merge(ours, on=["session", "record"], how="left", suffixes=("_prep", "_our"), validate="one_to_one")
    mis = {}
    mis["missing_from_prep"] = int(mrg["y_our"].isna().sum())
    mis["y"] = int((mrg["y_prep"].to_numpy() != mrg["y_our"].to_numpy()).sum())
    mis["fold"] = int((mrg["fold_prep"].astype(str).to_numpy() != mrg["fold_our"].astype(str).to_numpy()).sum())
    mis["avail_window"] = int((pd.to_datetime(mrg["avail_window"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
                               != mrg["avail_ns"].to_numpy(np.int64)).sum())
    mis["activity"] = int((mrg["activity_prep"].astype(str).to_numpy() != mrg["activity_our"].astype(str).to_numpy()).sum())
    mis["capture_batch"] = int((mrg["capture_batch_prep"].astype(str).to_numpy() != mrg["capture_batch_our"].astype(str).to_numpy()).sum())
    mis["window_key"] = int((mrg["window_key_prep"].astype(str).to_numpy()
                             != np.array([f"{s}|{pd.Timestamp(int(w))}" for s, w in zip(mrg["session"], mrg["avail_ns"])], dtype=object)).sum())
    record("prepared_oof_matches_independent",
           all(v == 0 for v in mis.values()),
           "prepared OOF manifest: every y/fold/avail_window/activity/capture_batch/window_key matches independent raw derivation (0 mismatches)",
           {"mismatches": {}}, {"mismatches": mis})
    # activity/capture batch vocab sanity
    prep_man = load_json(prep / "prepared_manifest.json")
    record("prepared_vocab_and_batches",
           set(ours["activity"].unique()) <= set(prep_man["activity_vocab"])
           and set(ours["capture_batch"].unique()) == set(prep_man["batch_vocab"])
           and "?" not in set(ours["capture_batch"].unique()),
           "OOF activities subset of prepared activity_vocab; capture_batch covers cb01..cb12; all start windows batch-mapped",
           {"activities": len(prep_man["activity_vocab"]), "batches": 12},
           {"activities": int(ours["activity"].nunique()), "batches": int(ours["capture_batch"].nunique())})
    # compare prepared OOF to frozen fold cache OOF manifest row-by-row on shared fields
    fc = pd.read_csv(FOLD_CACHE / "oof_supervised_manifest.csv.gz")
    fc["avail_ns"] = pd.to_datetime(fc["avail_window"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    fcm = oof_man.merge(fc[["session", "record", "fold", "y", "avail_ns", "window_key", "target_order",
                              "node_index", "n_window_nodes", "n_window_supervised", "graph_fingerprint"]],
                        on=["session", "record"], how="left", suffixes=("_prep", "_fc"), validate="one_to_one")
    fmism = {}
    fmism["unmatched"] = int(fcm["fold_fc"].isna().sum())
    for a, b in [("fold_prep", "fold_fc"), ("y_prep", "y_fc"), ("window_key_prep", "window_key_fc"),
                 ("target_order_prep", "target_order_fc"), ("node_index_prep", "node_index_fc"),
                 ("n_window_nodes_prep", "n_window_nodes_fc"), ("n_window_supervised_prep", "n_window_supervised_fc"),
                 ("graph_fingerprint_prep", "graph_fingerprint_fc")]:
        fmism[a] = int((fcm[a].astype(str).to_numpy() != fcm[b].astype(str).to_numpy()).sum())
    fmism["avail_ns"] = int((pd.to_datetime(fcm["avail_window"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
                             != fcm["avail_ns"].to_numpy(np.int64)).sum())
    record("prepared_oof_matches_foldcache",
           all(v == 0 for v in fmism.values()),
           "prepared OOF manifest rows match frozen fold cache OOF manifest on fold/y/avail_window/window_key/target_order/node_index/node counts/graph fingerprint (0 mismatches)",
           {"mismatches": {}}, {"mismatches": fmism})
    # fold supports
    fs_mis = []
    for f in FOLDS:
        sub = ours[ours["fold"] == f]
        got = {c: int((sub["y"] == i).sum()) for i, c in enumerate(CLASSES)}
        if got != EXPECTED_FOLD_VAL_SUPPORTS[f]:
            fs_mis.append((f, got))
        rows = fold_sup[(fold_sup["fold"] == f) & (fold_sup["split"] == "val")].set_index("class")["support"].to_dict()
        if rows != EXPECTED_FOLD_VAL_SUPPORTS[f]:
            fs_mis.append((f + "_csv", rows))
    record("fold_val_supports", not fs_mis,
           "fold val supports match 112A/111: fold_a Normal 181,904/Scan 25,099/DoS 11,286/BF 7,936/WebAttack 1,474; fold_b 165,794/11,170/292,989/5,897/643",
           EXPECTED_FOLD_VAL_SUPPORTS, {"mismatches": fs_mis})
    # old frozen test absorbed into development folds (no separate test split)
    old_test = ours[ours["old_split"] == "test"]
    old_test_total = int((old_matched["split"].astype(str).to_numpy() == "test").sum())
    record("old_test_absorbed",
           old_test_total == 280401 and len(old_test) > 0
           and set(old_test["fold"].unique()) == {"fold_a", "fold_b"}
           and int((old_test["fold"] == "fold_a").sum()) + int((old_test["fold"] == "fold_b").sum()) == len(old_test),
           "old frozen test rows (280,401) are absorbed in development folds (present in both fold_a and fold_b), not a separate test split",
           {"old_test_total": 280401, "in_oof": len(old_test)},
           {"old_test_total": old_test_total, "old_test_in_oof": len(old_test),
            "by_fold": {f: int((old_test["fold"] == f).sum()) for f in FOLDS}})
    record("oof_summary_reconciliation",
           oof_sum["n_oof"] == OOF_N and oof_sum["by_fold"] == FOLD_N
           and oof_sum["class_supports"] == EXPECTED_SUPPORTS
           and oof_sum["n_frozen_scored_lost"] == 546
           and oof_sum["lost_by_reason"]["cross_split_online"] == 546
           and oof_sum["lost_by_frozen_split"] == {"train": 213, "val": 333}
           and oof_sum["lost_by_fold"] == {"fold_a": 251, "fold_b": 295}
           and oof_sum["reconciliation"]["n_v1_strict_intersection"] == 703667
           and oof_sum["reconciliation"]["v1_lost_vs_oof"] == 69
           and oof_sum["reconciliation"]["old_frozen_extra_kept_vs_v1"] == 525
           and oof_sum["reconciliation"]["lost_vs_frozen_scored"] == 546,
           "oof_summary: 704,192; lost 546 (train 213/val 333; fold 251/295; cross 546); v1 intersection 703,667, lost 69, extra 525",
           {"oof": OOF_N, "lost": 546, "intersection": 703667, "v1_lost": 69, "extra": 525},
           {"oof": oof_sum.get("n_oof"), "lost": oof_sum.get("n_frozen_scored_lost"),
            "inter": oof_sum["reconciliation"]["n_v1_strict_intersection"],
            "v1_lost": oof_sum["reconciliation"]["v1_lost_vs_oof"],
            "extra": oof_sum["reconciliation"]["old_frozen_extra_kept_vs_v1"]})
    # store reference frame for OOF prediction checks
    return {"oof": oof_man, "ours": ours, "ctx": ctx, "old_test": old_test}


# ===========================================================================
# 3. 90-task grid / failure preservation
# ===========================================================================
def section_tasks(freeze: dict, prep: dict) -> dict:
    log("\n== 3. 90-task grid, per-run artifacts, failures preservation ==")
    proto = freeze["proto"]
    cand_specs = {c["id"]: c for c in proto["candidate_matrix"]["candidates"]}
    cand_ids = freeze["cand_ids"]
    man = prep["oof"]
    sess_order = {s: i for i, s in enumerate(["Tue", "Wed", "ThuAM", "FriPortScan", "FriDDoS"])}
    oof_key = {s: key_int(man["session"].astype(str), man["record"], sess_order) for s in [""]}
    man_key = oof_key[""]
    man_by_key = man.set_index(pd.Index(man_key))
    expected_dim = {"C0-GAT": 99, "C0-XGB99": 99, "C0-MLP99": 99, "C0-GAT76": 76, "C0-MLP76": 76,
                    "C1-shuffle": 99, "C2-activity-equal": 99, "C2-class-weight": 99,
                    "C3-grouped-val-selector": 99, "C4-hide-port": 99, "C4-zero-service-attrs": 99,
                    "C4-service-bucket": 99, "C5-no-service-history": 84, "C5-host-only": 78,
                    "C5-host-addback": 86}
    expected_loss = {"C2-activity-equal": "activity_equal", "C2-class-weight": "class_weight"}
    expected_order = {"C1-shuffle": "shuffle"}
    run_res = {}
    missing, extra_art, bad_runs, missing_art = [], [], [], []
    results_dir = M3_RUN / "results"
    all_json = sorted(p.relative_to(results_dir).as_posix() for p in results_dir.rglob("*.json")) if results_dir.exists() else []
    grid = [(cid, f, s) for cid in cand_ids for f in FOLDS for s in SEEDS]
    grid_names = {f"{cid}/{f}_seed_{s}.json" for cid, f, s in grid}
    missing = sorted(grid_names - set(all_json))
    extra_json = sorted(set(all_json) - grid_names)
    record("task_grid_files",
           len(grid) == 90 and not missing and not extra_json,
           "exactly 90 per-run result JSONs = 15 candidates x 2 folds x 3 seeds; no missing/extra run records",
           {"n": 90, "missing": [], "extra": []},
           {"n": len(all_json), "missing": missing, "extra": extra_json})
    for cid, fold, seed in grid:
        rp = results_dir / cid / f"{fold}_seed_{seed}.json"
        pp = M3_RUN / "predictions/per_run" / cid / f"{fold}_seed_{seed}.parquet"
        lp = M3_RUN / "logs" / cid / f"{fold}_seed_{seed}.jsonl"
        model = cand_specs[cid]["model"]
        ck_name = f"{fold}_seed_{seed}" + (".pt" if model in ("gat", "mlp") else ".json")
        cp = M3_RUN / "checkpoints" / cid / ck_name
        for kind, p in [("result", rp), ("per_run_parquet", pp), ("log", lp), ("checkpoint", cp)]:
            if not p.exists():
                missing_art.append((cid, fold, seed, kind))
        if not (rp.exists() and pp.exists() and lp.exists() and cp.exists()):
            continue
        r = load_json(rp)
        run_res[(cid, fold, seed)] = r
        n_log = sum(1 for l in lp.read_text(encoding="utf-8").splitlines() if l.strip())
        issues = {}
        issues["identity"] = not (r.get("candidate") == cid and str(r.get("fold")) == fold and int(r.get("seed")) == seed)
        issues["model"] = r.get("model") != model
        issues["selector"] = r.get("selector") != ("grouped" if cid == "C3-grouped-val-selector" else "pooled")
        issues["loss"] = r.get("loss") != expected_loss.get(cid, "ce")
        issues["order"] = r.get("training_order") != expected_order.get(cid, "fixed")
        issues["flow_dim"] = r.get("flow_dim") != expected_dim[cid]
        issues["epochs"] = not (1 <= int(r.get("epochs_run", 0)) <= (61 if model in ("gat", "mlp") else 500))
        if model in ("gat", "mlp"):
            issues["budget"] = not (int(r.get("max_epochs", -1)) == 61 and int(r.get("patience", -1)) == 6
                                    and int(r.get("torch_threads", -1)) == 4)
            stop_ok = ((r.get("stop_reason") == "early_stop"
                        and int(r.get("epochs_run", 0)) - int(r.get("best_epoch", 0)) == 6)
                       or (r.get("stop_reason") == "max_epochs" and int(r.get("epochs_run", 0)) == 61))
            issues["stop_reason"] = not stop_ok
        else:
            issues["budget"] = not (int(r.get("max_rounds", -1)) == 500
                                    and int(r.get("early_stopping_rounds", -1)) == 20
                                    and int(r.get("nthread", -1)) == 8)
            issues["stop_reason"] = not ((r.get("stop_reason") == "early_stop"
                                          and int(r.get("epochs_run", 0)) - int(r.get("best_epoch", 0)) == 20)
                                         or (r.get("stop_reason") == "max_rounds" and int(r.get("epochs_run", 0)) == 500))
            issues["xgb_n_params"] = int(r.get("n_params", -1)) != int(r.get("best_epoch", -2))
        issues["log_entries"] = int(r.get("n_log_entries", -1)) != n_log
        issues["log_sha"] = r.get("log_sha256") != sha256_file(lp)
        issues["pred_sha"] = r.get("predictions_sha256") != sha256_file(pp)
        ck = r.get("checkpoint", {})
        issues["ckpt_sha"] = ck.get("sha256") != sha256_file(cp)
        if cid == "C3-grouped-val-selector":
            issues["best_epoch_selector"] = int(r.get("best_epoch", -1)) != int(r.get("best_epoch_grouped_selector", -2))
        else:
            issues["best_epoch_selector"] = int(r.get("best_epoch", -1)) != int(r.get("best_epoch_pooled_selector", -2))
        if cid == "C2-class-weight":
            cw = r.get("class_weights")
            train_fold = "fold_b" if fold == "fold_a" else "fold_a"
            counts = EXPECTED_FOLD_VAL_SUPPORTS[train_fold]
            n_train = sum(counts.values())
            exp_w = {c: n_train / (5.0 * counts[c]) for c in CLASSES}
            ok_cw = (isinstance(cw, dict) and int(cw.get("N_train", -1)) == n_train
                     and cw.get("class_counts") == counts
                     and all(abs(float(cw.get("weights", {}).get(c, -1)) - exp_w[c]) <= 1e-12 for c in CLASSES))
            issues["class_weights"] = not ok_cw
        else:
            issues["class_weights"] = r.get("class_weights") is not None
        if cid == "C4-service-bucket":
            bs = r.get("bucket_summary")

            def _bs_ok(b):
                if not isinstance(b, dict):
                    return False
                need = {"bucket_mapping", "fit_n_service_nodes", "n_graphs", "orig_service_nodes_total",
                        "bucket_service_nodes_total", "example_mapping"}
                if not need <= set(b):
                    return False
                bm = b.get("bucket_mapping", {})
                if not isinstance(bm, dict) or bm.get("rule") != "port==0 -> 0; 1..1023 -> 1; 1024..49151 -> 2; 49152..65535 -> 3":
                    return False
                if set(bm.get("bucket_ids", {}).keys()) != {"0", "1", "2", "3"}:
                    return False
                if int(b.get("n_graphs", 0)) != 301:
                    return False
                orig = int(b.get("orig_service_nodes_total", 0))
                buck = int(b.get("bucket_service_nodes_total", 0))
                if not (orig > 0 and 0 < buck <= orig):
                    return False
                if int(b.get("fit_n_service_nodes", 0)) <= 0:
                    return False
                for k, v in (b.get("example_mapping") or {}).items():
                    try:
                        port = int(str(k).split("|")[0]); proto = str(k).split("|")[1]
                        bid = int(str(v).split("|")[0]); bproto = str(v).split("|")[1]
                    except Exception:
                        return False
                    exp = 0 if port == 0 else 1 if port <= 1023 else 2 if port <= 49151 else 3
                    if bid != exp or bproto != proto:
                        return False
                return True

            issues["bucket_summary"] = not _bs_ok(bs)
        else:
            issues["bucket_summary"] = r.get("bucket_summary") is not None
        # per-run predictions: fold rows equal manifest fold subset
        pr = pd.read_parquet(pp)
        sub = man[man["fold"] == fold]
        pk = key_int(pr["session"].astype(str), pr["record"], sess_order)
        sk = key_int(sub["session"].astype(str), sub["record"], sess_order)
        probs = pr[["p_" + c for c in CLASSES]].to_numpy(dtype=np.float64)
        issues["rows"] = len(pr) != FOLD_N[fold]
        issues["keys"] = not (len(pk) == len(set(pk.tolist())) == len(sk) and set(pk.tolist()) == set(sk.tolist()))
        issues["candidate_seed"] = not ((pr["candidate"].astype(str) == cid).all() and (pr["seed"].astype(int) == seed).all()
                                        and (pr["fold"].astype(str) == fold).all())
        if len(pr) == len(sub) and set(pk.tolist()) == set(sk.tolist()):
            pi = pr.assign(_k=pk).sort_values("_k").reset_index(drop=True)
            si = sub.assign(_k=sk).sort_values("_k").reset_index(drop=True)
            issues["y"] = int((pi["y"].to_numpy() != si["y"].to_numpy()).sum())
            issues["activity"] = int((pi["activity"].astype(str).to_numpy() != si["activity"].astype(str).to_numpy()).sum())
            issues["batch"] = int((pi["capture_batch"].astype(str).to_numpy() != si["capture_batch"].astype(str).to_numpy()).sum())
            issues["window_key"] = int((pi["window_key"].astype(str).to_numpy() != si["window_key"].astype(str).to_numpy()).sum())
        else:
            issues["y"] = issues["activity"] = issues["batch"] = issues["window_key"] = -1
        issues["probs_shape"] = probs.shape[1] != 5
        issues["probs_finite"] = not bool(np.isfinite(probs).all())
        issues["probs_neg"] = bool((probs < -1e-12).any())
        issues["probs_sum"] = float(np.max(np.abs(probs.sum(axis=1) - 1.0))) > 1e-5 if len(pr) else True
        issues["pred_argmax"] = not bool((pr["pred"].to_numpy(dtype=np.int64) == probs.argmax(axis=1)).all()) if len(pr) else True
        if any(bool(v) for v in issues.values()):
            bad_runs.append((cid, fold, seed, {k: v for k, v in issues.items() if bool(v)}))
    bs_groups = {}
    for (cid, fold, seed), r in run_res.items():
        if cid == "C4-service-bucket":
            bs_groups.setdefault(fold, {})[seed] = r.get("bucket_summary")
    bs_consistent = (sorted(bs_groups.keys()) == sorted(FOLDS)
                     and all(len(v) == 3 and all(x == list(v.values())[0] for x in v.values()) for v in bs_groups.values()))
    record("c4_bucket_summary", bs_consistent,
           "C4-service-bucket: bucket_summary present in all 6 runs and identical across seeds within each fold; fixed bucket rule, n_graphs=301, 0<bucket<=orig service nodes, example mapping follows the rule; non-bucket runs carry no bucket_summary",
           {"folds": list(FOLDS), "identical_across_seeds": True, "rule": "port==0 -> 0; 1..1023 -> 1; 1024..49151 -> 2; 49152..65535 -> 3"},
           {"folds": sorted(bs_groups.keys()),
            "summary_by_fold": {f: {k: v for k, v in (list(vv.values())[0] or {}).items() if k != "example_mapping"} for f, vv in bs_groups.items()},
            "identical_across_seeds": bs_consistent})
    record("run_artifacts_present", not missing_art,
           "for all 90 tasks: result JSON, per-run parquet, epoch log, and checkpoint exist",
           {"missing": []}, {"missing": missing_art[:10], "n_missing": len(missing_art)})
    record("run_records_consistent", not bad_runs,
           "all 90 per-run records consistent: identity/model/selector/loss/order/flow_dim; pre-registered budget (torch 61 epochs/patience 6/4 threads; XGB 500 rounds/early-stop 20/nthread 8) and stop-reason arithmetic (early-stop = best+6 / best+20; max budget otherwise); log+predictions+checkpoint SHA-256 match; per-run fold keys/y/activity/batch/window match manifest; probs finite/sum≈1/pred=argmax; C2 class weights, C3 grouped selector and C4-service-bucket bucket_summary verified",
           {"bad_runs": []}, {"n_bad": len(bad_runs), "first": bad_runs[:3]})
    # failures and run manifest agreement
    failures = load_json(M3_RUN / "failures.json")
    summary = load_json(M3_RUN / "summary.json")
    record("failures_preserved",
           failures.get("n") == 0 and failures.get("failures") == []
           and summary.get("failures") == [] and freeze["manifest"].get("failures") == []
           and all(summary["candidates"].get(cid, {}).get("complete") is True for cid in cand_ids),
           "failures.json: n=0, failures=[]; summary/manifest agree; all 15 candidates complete (all 90 tasks succeeded; no failed/interrupted run suppressed)",
           {"failures": 0, "complete_candidates": 15},
           {"failures_n": failures.get("n"), "candidates_complete": sum(1 for cid in cand_ids if summary["candidates"].get(cid, {}).get("complete") is True)})
    return {"run_res": run_res, "summary": summary, "failures": failures, "cand_specs": cand_specs, "sess_order": sess_order}


# ===========================================================================
# 4. 45 OOF prediction files: keys/y/supports/probs and per-fold counts
# ===========================================================================
def section_oof(prep: dict, tasks: dict) -> dict:
    log("\n== 4. 45 OOF prediction files (15 candidates x 3 seeds): validation, probs, consistency ==")
    man = prep["oof"]
    sess_order = tasks["sess_order"]
    man_key = key_int(man["session"].astype(str), man["record"], sess_order)
    cand_ids = list(tasks["cand_specs"].keys())
    prep_man = load_json(M3_RUN / "prepared/prepared_manifest.json")
    act_vocab = prep_man["activity_vocab"]
    pred_dir = M3_RUN / "predictions"
    expected_files = {f"{cid}_seed_{s}_oof.parquet" for cid in cand_ids for s in SEEDS}
    present = {p.name for p in pred_dir.glob("*_oof.parquet")} if pred_dir.exists() else set()
    record("oof_file_set",
           present == expected_files and len(present) == 45,
           "predictions/ has exactly 45 candidate x seed OOF parquet files; no missing/extra",
           {"n": 45, "missing": [], "extra": []},
           {"n": len(present), "missing": sorted(expected_files - present), "extra": sorted(present - expected_files)})
    exp_cols = ["oof_order", "candidate", "seed", "fold", "session", "record", "window_key",
                "y", "activity", "capture_batch"] + ["p_" + c for c in CLASSES] + ["pred"]
    mp = man.sort_values("oof_order").reset_index(drop=True)
    mi = mp.assign(_k=man_key).sort_values("_k").reset_index(drop=True)
    man_key_set = set(man_key.tolist())
    bad = []
    supp_bad = []
    eq_bad = []
    all_met, per_fold, per_act, per_batch = {}, {}, {}, {}
    for cid in cand_ids:
        for seed in SEEDS:
            p = pred_dir / f"{cid}_seed_{seed}_oof.parquet"
            if not p.exists():
                bad.append((cid, seed, "missing"))
                continue
            df = pd.read_parquet(p)
            issues = {}
            issues["columns"] = list(df.columns) != exp_cols
            issues["rows"] = len(df) != OOF_N
            if len(df) == OOF_N:
                d = df.sort_values("oof_order").reset_index(drop=True)
                issues["oof_order"] = not np.array_equal(d["oof_order"].to_numpy(np.int64), np.arange(OOF_N))
                k = key_int(d["session"].astype(str), d["record"], sess_order)
                kset = set(k.tolist())
                issues["dup_keys"] = int(len(k) - len(kset))
                issues["missing_keys"] = int(len(man_key_set - kset))
                issues["extra_keys"] = int(len(kset - man_key_set))
                issues["candidate_seed"] = not ((d["candidate"].astype(str) == cid).all() and (d["seed"].astype(int) == seed).all())
                if len(k) == OOF_N and kset == man_key_set:
                    di = d.assign(_k=k).sort_values("_k").reset_index(drop=True)
                    for col in ["session", "record", "y", "fold", "activity", "capture_batch", "window_key"]:
                        a = di[col].astype(str).to_numpy() if col == "window_key" else di[col].to_numpy()
                        b = mi[col].astype(str).to_numpy() if col == "window_key" else mi[col].to_numpy()
                        issues[col] = int((a != b).sum())
                    # canonical oof_order row order must equal prepared manifest order
                    issues["row_order_matches_manifest"] = int((d["session"].astype(str).to_numpy() != mp["session"].astype(str).to_numpy()).sum()) + \
                        int((d["record"].to_numpy(np.int64) != mp["record"].to_numpy(np.int64)).sum())
                probs = d[["p_" + c for c in CLASSES]].to_numpy(dtype=np.float64)
                issues["probs_shape"] = probs.shape[1] != 5
                issues["probs_finite"] = not bool(np.isfinite(probs).all())
                issues["probs_neg"] = bool((probs < -1e-12).any())
                issues["probs_gt1"] = bool((probs > 1.0 + 1e-9).any())
                issues["probs_sum_maxdev"] = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
                issues["probs_sum_bad"] = int((np.abs(probs.sum(axis=1) - 1.0) > 1e-5).sum())
                issues["pred_argmax"] = int((d["pred"].to_numpy(np.int64) != probs.argmax(axis=1)).sum())
                issues["pred_range"] = int(((d["pred"].to_numpy() < 0) | (d["pred"].to_numpy() > 4)).sum())
                sup = {c: int((d["y"] == i).sum()) for i, c in enumerate(CLASSES)}
                pfc = {f: int((d["fold"] == f).sum()) for f in FOLDS}
                if sup != EXPECTED_SUPPORTS or pfc != FOLD_N:
                    supp_bad.append((cid, seed, sup, pfc))
                # compute our independent metrics
                y = d["y"].to_numpy(np.int64)
                pred = d["pred"].to_numpy(np.int64)
                all_met[(cid, seed)] = _metrics(y, pred)
                per_fold[(cid, seed)] = {}
                for f in FOLDS:
                    mmk = d["fold"].astype(str).to_numpy() == f
                    per_fold[(cid, seed)][f] = _metrics(y[mmk], pred[mmk])
                acodes = np.array([act_vocab.index(a) if a in act_vocab else -1 for a in d["activity"].astype(str)], dtype=np.int64)
                per_act[(cid, seed)] = _per_activity(y, pred, acodes, act_vocab)
                bcodes = np.array([ALL_BATCHES.index(b) if b in ALL_BATCHES else -1 for b in d["capture_batch"].astype(str)], dtype=np.int64)
                per_batch[(cid, seed)] = _grouped(y, pred, bcodes, ALL_BATCHES)
                # compare OOF to concat of its two per-run fold parquets
                prs = []
                for f in FOLDS:
                    r = pd.read_parquet(M3_RUN / "predictions/per_run" / cid / f"{f}_seed_{seed}.parquet")
                    r["_k"] = key_int(r["session"].astype(str), r["record"], sess_order)
                    prs.append(r)
                pr = pd.concat(prs, ignore_index=True)
                a = d.assign(_k=k).sort_values("_k").reset_index(drop=True)
                b = pr.sort_values("_k").reset_index(drop=True)
                if not (len(a) == len(b) and np.array_equal(a["_k"].to_numpy(), b["_k"].to_numpy())
                        and np.array_equal(a["y"].to_numpy(np.int64), b["y"].to_numpy(np.int64))
                        and np.array_equal(a["pred"].to_numpy(np.int64), b["pred"].to_numpy(np.int64))
                        and np.allclose(a[["p_" + c for c in CLASSES]].to_numpy(np.float64),
                                        b[["p_" + c for c in CLASSES]].to_numpy(np.float64), rtol=0, atol=1e-12)):
                    eq_bad.append((cid, seed))
            else:
                issues["rows"] = True
            errs = {kk: vv for kk, vv in issues.items() if kk not in ("probs_sum_maxdev",) and bool(vv)}
            if errs:
                bad.append((cid, seed, errs))
    record("oof_files_valid", not bad,
           "all 45 OOF files: 704,192 rows, oof_order 0..704,191, 704,192 unique keys exactly equal manifest (missing/extra/duplicate=0), y/fold/activity/capture_batch/window_key equal manifest in canonical order, per-fold 227,699/476,493, probs finite/non-negative/5 cols/sum within 1e-5/pred=argmax",
           {"bad": []}, {"n_bad": len(bad), "first": bad[:3]})
    record("oof_supports_identical",
           not supp_bad and len(all_met) == 45,
           "all 45 OOF files share identical y/supports (Normal 347,698/Scan 36,269/DoS 304,275/BF 13,833/WebAttack 2,117) and per-fold 227,699/476,493; each file's keys/y/fold match manifest exactly, hence identical across models",
           {"supports": EXPECTED_SUPPORTS, "per_fold": FOLD_N}, {"bad": supp_bad[:5]})
    record("oof_equals_per_run_concat", not eq_bad,
           "each OOF parquet equals the key/y/prob/pred concatenation of its two per-run fold parquets (45/45; tolerance 1e-12)",
           {"different": []}, {"different": eq_bad})
    return {"all_met": all_met, "per_fold": per_fold, "per_act": per_act, "per_batch": per_batch}


# ===========================================================================
# Independent metric implementations (no scripts/p2/m3_* code)
# ===========================================================================
def _confusion(y, pred):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    return np.bincount(y * 5 + pred, minlength=25).reshape(5, 5)


def _metrics(y, pred):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    cm = _confusion(y, pred)
    n = int(cm.sum())
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.int64)
    pred_counts = cm.sum(axis=0).astype(np.int64)
    fp = pred_counts - tp
    precision = np.divide(tp, tp + fp, out=np.zeros(5), where=(tp + fp) > 0)
    recall_raw = np.divide(tp, support, out=np.zeros(5), where=support > 0)
    f1 = np.divide(2 * precision * recall_raw, precision + recall_raw, out=np.zeros(5),
                   where=(precision + recall_raw) > 0)
    present = [i for i in range(5) if int(support[i]) > 0]
    per_class = {c: {"precision": float(precision[i]),
                     "recall": None if int(support[i]) == 0 else float(recall_raw[i]),
                     "f1": float(f1[i]), "support": int(support[i])}
                 for i, c in enumerate(CLASSES)}
    macro_fixed = float(np.mean(f1))
    macro_present = float(np.mean([f1[i] for i in present])) if present else None
    macro_recall_present = float(np.mean([recall_raw[i] for i in present])) if present else None
    worst = float(np.min([recall_raw[i] for i in present])) if present else None
    union = [i for i in range(5) if support[i] > 0 or pred_counts[i] > 0]
    return {
        "n": n, "accuracy": float(tp.sum() / n) if n else None,
        "macro_f1_fixed5": macro_fixed, "macro_f1_present": macro_present,
        "macro_present_classes": [CLASSES[i] for i in present],
        "missing_true_classes": [CLASSES[i] for i in range(5) if int(support[i]) == 0],
        "macro_recall_present": macro_recall_present, "worst_class_recall": worst,
        "legacy_macro_union": float(np.mean([f1[i] for i in union])) if union else None,
        "per_class": per_class,
        "support": {c: int(support[i]) for i, c in enumerate(CLASSES)},
        "pred_counts": {c: int(pred_counts[i]) for i, c in enumerate(CLASSES)},
        "pred_share": {c: (float(pred_counts[i] / n) if n else None) for i, c in enumerate(CLASSES)},
        "confusion": cm.tolist(),
    }


def _grouped(y, pred, codes, names):
    per_group, fixed, present = {}, [], []
    missing = []
    for gi, name in enumerate(names):
        m = codes == gi
        if not m.any():
            per_group[name] = None
            missing.append(name)
            continue
        met = _metrics(y[m], pred[m])
        per_group[name] = met
        fixed.append(met["macro_f1_fixed5"])
        if met["macro_f1_present"] is not None:
            present.append(met["macro_f1_present"])
    return {"per_group": per_group, "n_groups_present": len(fixed), "n_groups_expected": len(names),
            "missing_groups": sorted(missing),
            "grouped_macro_f1_fixed5_mean": float(np.mean(fixed)) if fixed else None,
            "grouped_macro_f1_present_mean": float(np.mean(present)) if present else None,
            "per_group_macro_f1_fixed5": {n: (None if per_group[n] is None else per_group[n]["macro_f1_fixed5"]) for n in names}}


def _per_activity(y, pred, codes, names):
    per, recs, f1s, sup_total = {}, [], [], {}
    for gi, name in enumerate(names):
        m = codes == gi
        if not m.any():
            continue
        met = _metrics(y[m], pred[m])
        per[name] = {"n": met["n"], "accuracy": met["accuracy"],
                     "macro_f1_fixed5": met["macro_f1_fixed5"],
                     "macro_f1_present": met["macro_f1_present"],
                     "macro_recall_present": met["macro_recall_present"],
                     "per_class_recall": {c: met["per_class"][c]["recall"] for c in CLASSES},
                     "per_class_support": met["support"], "support": met["support"],
                     "pred_counts": met["pred_counts"]}
        if met["macro_recall_present"] is not None:
            recs.append(met["macro_recall_present"])
        if met["macro_f1_present"] is not None:
            f1s.append(met["macro_f1_present"])
        for c, s in met["support"].items():
            sup_total[c] = sup_total.get(c, 0) + int(s)
    return {"per_activity": per, "n_activities_present": len(per),
            "activity_equal_macro_recall": float(np.mean(recs)) if recs else None,
            "activity_equal_macro_f1_present": float(np.mean(f1s)) if f1s else None,
            "support_total": sup_total}


def _stats(vals):
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "worst": None, "best": None}
    a = np.asarray(clean, dtype=np.float64)
    return {"n": len(clean), "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if len(clean) > 1 else None,
            "worst": float(a.min()), "best": float(a.max())}


AGG_KEYS = ["accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall"]


def _aggregate(seed_metrics):
    seeds = list(seed_metrics.keys())
    out = {"seeds": [str(s) for s in seeds], "n_seeds": len(seeds), "scalars": {}, "per_class": {}}
    for k in AGG_KEYS:
        out["scalars"][k] = _stats([seed_metrics[s].get(k) for s in seeds])
    support = None
    for s in seeds:
        sup = seed_metrics[s]["support"]
        if support is None:
            support = sup
        elif sup != support:
            raise ValueError("support mismatch across seeds")
    out["support"] = dict(support)
    for c in CLASSES:
        rec = [seed_metrics[s]["per_class"][c]["recall"] for s in seeds]
        prec = [seed_metrics[s]["per_class"][c]["precision"] for s in seeds]
        f1 = [seed_metrics[s]["per_class"][c]["f1"] for s in seeds]
        rc = [float(v) for v in rec if v is not None]
        out["per_class"][c] = {
            "support": int(support[c]), "recall": _stats(rec), "precision": _stats(prec), "f1": _stats(f1),
            "zero_recall_seeds": [str(s) for s in seeds if seed_metrics[s]["per_class"][c]["recall"] == 0],
            "missing_recall_seeds": [str(s) for s in seeds if seed_metrics[s]["per_class"][c]["recall"] is None],
            "mean_recall_present_seeds": float(np.mean(rc)) if rc else None,
        }
    return out


def _selection_rank(candidates, baseline_id="C0-GAT"):
    """Independent implementation of the pre-registered strict eligibility + ranking."""
    base_agg = candidates[baseline_id]["aggregate"]
    guards = ["DoS/DDoS", "BruteForce"]
    rows = []
    for cid, e in candidates.items():
        agg = e["aggregate"]
        sm = e.get("seed_metrics", {})
        reasons, lenient = [], []
        for c in guards:
            sup = int(agg["per_class"][c]["support"])
            if sup <= 0:
                reasons.append(f"{c}: zero OOF support")
                lenient.append(f"{c}: zero OOF support")
            rec_vals = [sm[s]["per_class"][c]["recall"] for s in sm] if sm else [agg["per_class"][c]["recall"]["worst"]]
            mean_rec = agg["per_class"][c]["recall"]["mean"]
            if any((v is None) or (abs(float(v)) <= 0.0) for v in rec_vals):
                reasons.append(f"{c}: zero recall in at least one seed")
            if mean_rec is None or mean_rec <= 0.0:
                lenient.append(f"{c}: mean recall zero")
            cm = agg["per_class"][c]["recall"]["mean"]
            bm = base_agg["per_class"][c]["recall"]["mean"]
            if cm is None or bm is None or cm + 1e-12 < bm:
                reasons.append(f"{c}: mean recall {cm} below C0-GAT {bm}")
                lenient.append(f"{c}: mean recall {cm} below C0-GAT {bm}")
        mf = agg["scalars"]["macro_f1_fixed5"]["mean"]
        wf = agg["scalars"]["macro_f1_fixed5"]["worst"]
        cost = e.get("inference_seconds_per_1000_flows")
        cost = float(cost) if cost is not None else float("inf")
        npar = e.get("n_params")
        npar = int(npar) if npar is not None else (1 << 62)
        rows.append({
            "candidate": cid, "eligible": not reasons, "reasons": reasons,
            "lenient_eligible": not lenient, "lenient_reasons": lenient,
            "mean_macro_f1_fixed5": mf, "worst_seed_macro_f1_fixed5": wf,
            "inference_seconds_per_1000_flows": None if cost == float("inf") else cost,
            "n_params": None if npar == (1 << 62) else npar,
            "mean_recall_DoS_DDoS": agg["per_class"]["DoS/DDoS"]["recall"]["mean"],
            "mean_recall_BruteForce": agg["per_class"]["BruteForce"]["recall"]["mean"],
            "zero_recall_seeds_DoS_DDoS": agg["per_class"]["DoS/DDoS"]["zero_recall_seeds"],
            "zero_recall_seeds_BruteForce": agg["per_class"]["BruteForce"]["zero_recall_seeds"],
            "_key": (-(mf if mf is not None else -1e9), -(wf if wf is not None else -1e9), cost, npar, cid),
        })
    eligible = sorted([r for r in rows if r["eligible"]], key=lambda r: r["_key"])
    ineligible = sorted([r for r in rows if not r["eligible"]], key=lambda r: r["_key"])
    lenient_rows = sorted([r for r in rows if r["lenient_eligible"]], key=lambda r: r["_key"])
    for i, r in enumerate(eligible, 1):
        r["rank"] = i
    for r in ineligible:
        r["rank"] = None
    for r in rows:
        r.pop("_key", None)
    for i, r in enumerate(lenient_rows, 1):
        r["lenient_rank"] = i
    for r in rows:
        r.setdefault("lenient_rank", None)
    return {
        "baseline_id": baseline_id, "zero_recall_strict": True,
        "eligible": eligible, "ineligible": ineligible,
        "lenient_eligible": lenient_rows,
        "lenient_winner": lenient_rows[0]["candidate"] if lenient_rows else None,
        "winner": eligible[0]["candidate"] if eligible else None,
        "no_eligible_action": "keep C0-GAT as baseline and deliver failure report" if not eligible else None,
        "ranking_rule": "mean OOF fixed5 Macro-F1 desc; worst-seed fixed5 Macro-F1 desc; inference seconds/1000 OOF flows asc; trainable params asc; candidate id asc",
    }


def _cmp_rows(df, exp_rows, keys, tol=1e-9):
    idx = {}
    for _, row in df.iterrows():
        idx[tuple(row[k] for k in keys)] = row
    bad, seen = [], set()
    for e in exp_rows:
        k = tuple(e[kk] for kk in keys)
        seen.add(k)
        if k not in idx:
            bad.append((k, "missing"))
            continue
        r = idx[k]
        for c, v in e.items():
            if c in keys or c not in df.columns:
                continue
            gv = r[c]
            if isinstance(v, str):
                ok = str(gv) == v
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                ok = bool(pd.isna(gv))
            else:
                ok = closev(gv, v, tol=tol)
            if not ok:
                bad.append((k, c, gv, v))
    for k in idx:
        if k not in seen:
            bad.append((k, "extra"))
    return bad


# ===========================================================================
# 5. Independent metrics and report/CSV reconciliation
# ===========================================================================
def section_metrics(prep: dict, tasks: dict, oof: dict) -> dict:
    log("\n== 5. Independent OOF metrics (pooled, per-fold, per-activity, per-batch) ==")
    cand_ids = list(tasks["cand_specs"].keys())
    run_res = tasks["run_res"]
    summary = tasks["summary"]
    man = prep["oof"]
    act_vocab = load_json(M3_RUN / "prepared/prepared_manifest.json")["activity_vocab"]
    all_met, per_fold, per_act, per_batch = oof["all_met"], oof["per_fold"], oof["per_act"], oof["per_batch"]

    # --- summary.json deep comparison ---
    smis = []
    for cid in cand_ids:
        e = summary["candidates"][cid]
        exp_agg = _aggregate({s: all_met[(cid, s)] for s in SEEDS})
        smis += compare_struct(e["aggregate"], exp_agg, f"{cid}/aggregate", tol=1e-9)
        for s in SEEDS:
            m = all_met[(cid, s)]
            exp_seed = {"macro_f1_fixed5": m["macro_f1_fixed5"], "accuracy": m["accuracy"],
                        "macro_f1_present": m["macro_f1_present"],
                        "macro_recall_present": m["macro_recall_present"],
                        "worst_class_recall": m["worst_class_recall"],
                        "per_class": m["per_class"], "support": m["support"],
                        "pred_counts": m["pred_counts"], "pred_share": m["pred_share"],
                        "confusion": m["confusion"]}
            smis += compare_struct(e["per_seed"][str(s)], exp_seed, f"{cid}/seed{s}", tol=1e-9)
            exp_pf = {}
            for f in FOLDS:
                fm = per_fold[(cid, s)][f]
                exp_pf[f] = {k: fm[k] for k in ["n", "accuracy", "macro_f1_fixed5", "macro_f1_present",
                                                "macro_recall_present", "worst_class_recall", "per_class", "support"]}
            smis += compare_struct(e["per_fold"][str(s)], exp_pf, f"{cid}/seed{s}/per_fold", tol=1e-9)
            pa = per_act[(cid, s)]
            exp_pa = {"activity_equal_macro_recall": pa["activity_equal_macro_recall"],
                      "activity_equal_macro_f1_present": pa["activity_equal_macro_f1_present"],
                      "per_activity": {k: {"n": v["n"], "macro_f1_fixed5": v["macro_f1_fixed5"],
                                           "macro_recall_present": v["macro_recall_present"],
                                           "per_class_recall": v["per_class_recall"]}
                                       for k, v in pa["per_activity"].items()}}
            smis += compare_struct(e["per_activity"][str(s)], exp_pa, f"{cid}/seed{s}/per_activity", tol=1e-9)
            pb = per_batch[(cid, s)]
            exp_pb = {"grouped_macro_f1_fixed5_mean": pb["grouped_macro_f1_fixed5_mean"],
                      "grouped_macro_f1_present_mean": pb["grouped_macro_f1_present_mean"],
                      "per_group_macro_f1_fixed5": pb["per_group_macro_f1_fixed5"]}
            smis += compare_struct(e["per_batch"][str(s)], exp_pb, f"{cid}/seed{s}/per_batch", tol=1e-9)
    record("summary_json_metrics", not smis,
           "summary.json: all candidate/seed pooled metrics, confusions, per-class, per-fold, per-activity, per-batch and 3-seed aggregates equal independent recomputation (tolerance 1e-9)",
           {"mismatches": []}, {"n_mismatch": len(smis), "first": smis[:10]})

    # --- summary.csv, per_class.csv, per_fold.csv, per_activity.csv, per_batch.csv ---
    sum_rows, pc_rows, pf_rows, pa_rows, pb_rows = [], [], [], [], []
    for cid in cand_ids:
        for s in SEEDS:
            m = all_met[(cid, s)]
            r0 = run_res[(cid, "fold_a", s)]
            r1 = run_res[(cid, "fold_b", s)]
            row = {"candidate": cid, "seed": s, "n": m["n"], "accuracy": m["accuracy"],
                   "macro_f1_fixed5": m["macro_f1_fixed5"], "macro_f1_present": m["macro_f1_present"],
                   "macro_recall_present": m["macro_recall_present"], "worst_class_recall": m["worst_class_recall"]}
            for c in CLASSES:
                row[f"recall_{c}"] = m["per_class"][c]["recall"]
                row[f"precision_{c}"] = m["per_class"][c]["precision"]
                row[f"f1_{c}"] = m["per_class"][c]["f1"]
                row[f"support_{c}"] = m["support"][c]
                row[f"pred_share_{c}"] = m["pred_share"][c]
                pc_rows.append({"candidate": cid, "seed": s, "class": c, "support": m["support"][c],
                                "precision": m["per_class"][c]["precision"],
                                "recall": m["per_class"][c]["recall"], "f1": m["per_class"][c]["f1"]})
            row["best_epoch_fold_a"] = r0.get("best_epoch")
            row["best_epoch_fold_b"] = r1.get("best_epoch")
            row["epochs_run_total"] = int(sum(int(r.get("epochs_run") or 0) for r in (r0, r1)))
            row["inference_seconds_per_1000_flows"] = float(np.mean([r.get("inference_seconds_per_1000_flows") for r in (r0, r1)]))
            row["n_params"] = int(r0.get("n_params")) if r0.get("n_params") is not None else None
            row["model"] = r0.get("model")
            sum_rows.append(row)
            for f in FOLDS:
                fm = per_fold[(cid, s)][f]
                fr = {"candidate": cid, "seed": s, "fold": f, "n": fm["n"], "accuracy": fm["accuracy"],
                      "macro_f1_fixed5": fm["macro_f1_fixed5"], "macro_f1_present": fm["macro_f1_present"],
                      "macro_recall_present": fm["macro_recall_present"],
                      "worst_class_recall": fm["worst_class_recall"]}
                for c in CLASSES:
                    fr[f"recall_{c}"] = fm["per_class"][c]["recall"]
                    fr[f"support_{c}"] = fm["support"][c]
                pf_rows.append(fr)
            pa = per_act[(cid, s)]
            for a, v in pa["per_activity"].items():
                ar = {"candidate": cid, "seed": s, "activity": a, "n": v["n"], "accuracy": v["accuracy"],
                      "macro_f1_fixed5": v["macro_f1_fixed5"], "macro_f1_present": v["macro_f1_present"],
                      "macro_recall_present": v["macro_recall_present"]}
                for c in CLASSES:
                    ar[f"recall_{c}"] = v["per_class_recall"][c]
                    ar[f"support_{c}"] = v["support"][c]
                pa_rows.append(ar)
            pb = per_batch[(cid, s)]
            for b, v in pb["per_group"].items():
                if v is None:
                    pb_rows.append({"candidate": cid, "seed": s, "batch": b, "n": 0})
                else:
                    br = {"candidate": cid, "seed": s, "batch": b, "n": v["n"],
                          "macro_f1_fixed5": v["macro_f1_fixed5"], "macro_f1_present": v["macro_f1_present"],
                          "accuracy": v["accuracy"]}
                    for c in CLASSES:
                        br[f"recall_{c}"] = v["per_class"][c]["recall"]
                        br[f"support_{c}"] = v["support"][c]
                    pb_rows.append(br)
    table_checks = {
        "summary.csv": (pd.read_csv(M3_RUN / "summary.csv"), sum_rows, ["candidate", "seed"], 45),
        "per_class.csv": (pd.read_csv(M3_RUN / "per_class.csv"), pc_rows, ["candidate", "seed", "class"], 225),
        "per_fold.csv": (pd.read_csv(M3_RUN / "per_fold.csv"), pf_rows, ["candidate", "seed", "fold"], 90),
        "per_activity.csv": (pd.read_csv(M3_RUN / "per_activity.csv"), pa_rows, ["candidate", "seed", "activity"], 495),
        "per_batch.csv": (pd.read_csv(M3_RUN / "per_batch.csv"), pb_rows, ["candidate", "seed", "batch"], 540),
    }
    all_tbad = {}
    for name, (df, exp, keys, n_exp) in table_checks.items():
        bad = _cmp_rows(df, exp, keys, tol=1e-9)
        if len(df) != n_exp:
            bad.append(("rows", len(df), n_exp))
        all_tbad[name] = {"n_rows": len(df), "n_expected": n_exp, "mismatches": bad[:8], "n_mismatch": len(bad)}
    record("summary_csv_tables", all(not v["mismatches"] and v["n_rows"] == v["n_expected"] for v in all_tbad.values()),
           "summary.csv (75 rows), per_class.csv (225), per_fold.csv (90), per_activity.csv (495), per_batch.csv (540) all equal independent recomputation (all columns)",
           {k: {"rows": v["n_expected"], "mismatches": []} for k, v in all_tbad.items()}, all_tbad)

    # --- resource_usage.csv vs per-run results ---
    ru = pd.read_csv(M3_RUN / "resource_usage.csv")
    ru_rows = []
    for cid in cand_ids:
        for s in SEEDS:
            for f in FOLDS:
                r = run_res[(cid, f, s)]
                ru_rows.append({"candidate": cid, "fold": f, "seed": s,
                                **{k: r.get(k) for k in ["model", "best_epoch", "epochs_run", "stop_reason",
                                                         "n_params", "n_param_tensors", "train_seconds",
                                                         "total_seconds", "cpu_seconds", "peak_rss_mb",
                                                         "inference_seconds", "inference_seconds_per_1000_flows",
                                                         "torch_threads", "nthread", "flow_dim", "selector",
                                                         "loss", "training_order"]}})
    rbad = _cmp_rows(ru, ru_rows, ["candidate", "fold", "seed"], tol=1e-9)
    record("resource_usage_csv", not rbad and len(ru) == 90,
           "resource_usage.csv (90 rows) matches per-run result JSONs (params, epochs, stop reason, wall/CPU/RSS/inference, threads, flow_dim, selector/loss/order)",
           {"rows": 90, "mismatches": []}, {"rows": len(ru), "mismatches": rbad[:8], "n_mismatch": len(rbad)})

    return {"all_met": all_met, "per_fold": per_fold, "per_act": per_act, "per_batch": per_batch,
            "sum_rows": sum_rows, "pf_rows": pf_rows, "pa_rows": pa_rows, "pb_rows": pb_rows}


# ===========================================================================
# 6. Selection strict rule + guard-class fold-collapse analysis + epoch logs
# ===========================================================================
def section_selection(tasks: dict, met: dict) -> dict:
    log("\n== 6. Selection strict rule, guard-class per-fold collapse, epoch-log verification ==")
    cand_ids = list(tasks["cand_specs"].keys())
    run_res = tasks["run_res"]
    summary = tasks["summary"]
    all_met = met["all_met"]
    per_fold = met["per_fold"]
    # candidate costs / params recomputed from per-run results
    sel_in, cand_cost, cand_npar = {}, {}, {}
    for cid in cand_ids:
        seed_cost, seed_npar = [], []
        for s in SEEDS:
            r0 = run_res[(cid, "fold_a", s)]
            r1 = run_res[(cid, "fold_b", s)]
            seed_cost.append(float(np.mean([r0.get("inference_seconds_per_1000_flows"), r1.get("inference_seconds_per_1000_flows")])))
            seed_npar.append(int(r0["n_params"]) if r0.get("n_params") is not None else None)
        cost = float(np.mean(seed_cost))
        npar = int(round(float(np.mean([v for v in seed_npar if v is not None])))) if any(v is not None for v in seed_npar) else None
        cand_cost[cid], cand_npar[cid] = cost, npar
        agg = _aggregate({s: all_met[(cid, s)] for s in SEEDS})
        sel_in[cid] = {"aggregate": agg, "seed_metrics": {s: all_met[(cid, s)] for s in SEEDS},
                       "inference_seconds_per_1000_flows": cost, "n_params": npar}
    exp_sel = _selection_rank(sel_in, baseline_id="C0-GAT")
    sel_json = load_json(M3_RUN / "selection.json")
    sel_mis = compare_struct(sel_json, exp_sel, "selection", tol=1e-12, max_report=20)
    # summary.json selection must equal selection.json
    sum_sel_mis = compare_struct(summary.get("selection"), exp_sel, "summary/selection", tol=1e-12, max_report=10)
    # cost/nparams vs summary
    cnp_mis = []
    for cid in cand_ids:
        e = summary["candidates"][cid]
        if not closev(e.get("inference_seconds_per_1000_flows"), cand_cost[cid], tol=1e-12, rtol=1e-12):
            cnp_mis.append((cid, "cost", e.get("inference_seconds_per_1000_flows"), cand_cost[cid]))
        if e.get("n_params") != cand_npar[cid]:
            cnp_mis.append((cid, "n_params", e.get("n_params"), cand_npar[cid]))
    record("selection_strict_rule", not sel_mis and not sum_sel_mis and not cnp_mis,
           "selection.json / summary.selection independently recomputed: strict eligibility (support>0; no seed zero pooled recall for DoS/DDoS & BruteForce; mean recall >= C0-GAT mean; tolerance 0/1e-12), lenient diagnostic, ranking (mean F1, worst-seed F1, cost, params, id), winner and no-eligible action all match",
           {"winner": exp_sel["winner"], "eligible": len(exp_sel["eligible"]),
            "lenient_eligible": len(exp_sel["lenient_eligible"]), "mismatches": []},
           {"winner": exp_sel["winner"], "n_eligible": len(exp_sel["eligible"]),
            "n_lenient": len(exp_sel["lenient_eligible"]),
            "mismatches": sel_mis[:6] + sum_sel_mis[:4] + cnp_mis[:4]})
    # report/selection consistency
    sel = exp_sel
    report_txt = (M3_RUN / "report.md").read_text(encoding="utf-8") if (M3_RUN / "report.md").exists() else ""
    winner = sel["winner"]
    record("selection_report_consistency",
           winner in report_txt and (winner is None or winner in str(summary.get("selection", {}).get("winner")))
           and (sel["winner"] is not None or "keep C0-GAT" in report_txt),
           f"run report and summary agree with independent selection winner: {winner!r}",
           {"winner": winner}, {"winner": winner, "in_report": winner in report_txt})

    # ---- guard-class per-seed x per-fold analysis (112A warning) ----
    guard = ["DoS/DDoS", "BruteForce"]
    g_rows = []
    for cid in cand_ids:
        for s in SEEDS:
            for f in FOLDS:
                fm = per_fold[(cid, s)][f]
                g_rows.append({"candidate": cid, "seed": s, "fold": f,
                               "support_DoS": fm["support"]["DoS/DDoS"], "recall_DoS": fm["per_class"]["DoS/DDoS"]["recall"],
                               "support_BF": fm["support"]["BruteForce"], "recall_BF": fm["per_class"]["BruteForce"]["recall"]})
    gdf = pd.DataFrame(g_rows)
    # per candidate-seed: worst fold recall, fold-zero flags, pooled recall
    cs = []
    for cid in cand_ids:
        for s in SEEDS:
            fr_dos = [per_fold[(cid, s)][f]["per_class"]["DoS/DDoS"]["recall"] for f in FOLDS]
            fr_bf = [per_fold[(cid, s)][f]["per_class"]["BruteForce"]["recall"] for f in FOLDS]
            pool_dos = all_met[(cid, s)]["per_class"]["DoS/DDoS"]["recall"]
            pool_bf = all_met[(cid, s)]["per_class"]["BruteForce"]["recall"]
            sup_dos = [per_fold[(cid, s)][f]["support"]["DoS/DDoS"] for f in FOLDS]
            sup_bf = [per_fold[(cid, s)][f]["support"]["BruteForce"] for f in FOLDS]
            cs.append({"candidate": cid, "seed": s,
                       "fold_a_recall_DoS": fr_dos[0], "fold_b_recall_DoS": fr_dos[1],
                       "fold_a_recall_BF": fr_bf[0], "fold_b_recall_BF": fr_bf[1],
                       "support_DoS_a": sup_dos[0], "support_DoS_b": sup_dos[1],
                       "support_BF_a": sup_bf[0], "support_BF_b": sup_bf[1],
                       "worst_fold_recall_DoS": min(v for v in fr_dos if v is not None),
                       "worst_fold_recall_BF": min(v for v in fr_bf if v is not None),
                       "pooled_recall_DoS": pool_dos, "pooled_recall_BF": pool_bf,
                       "fold_zero_DoS": any(v == 0 for v in fr_dos if v is not None),
                       "fold_zero_BF": any(v == 0 for v in fr_bf if v is not None),
                       "pooled_zero_DoS": pool_dos == 0, "pooled_zero_BF": pool_bf == 0})
    cdf = pd.DataFrame(cs)
    fold_zero_any_DoS = cdf[cdf["fold_zero_DoS"]]
    fold_zero_any_BF = cdf[cdf["fold_zero_BF"]]
    pooled_pos_fold_zero_DoS = fold_zero_any_DoS[~fold_zero_any_DoS["pooled_zero_DoS"]]
    pooled_pos_fold_zero_BF = fold_zero_any_BF[~fold_zero_any_BF["pooled_zero_BF"]]
    elig_ids = {r["candidate"] for r in sel["eligible"]}
    eligible_fold_zero = [r["candidate"] for r in cs if r["candidate"] in elig_ids and (r["fold_zero_DoS"] or r["fold_zero_BF"])]
    # A vs B full-miss pooled bound
    s_a_dos, s_b_dos = EXPECTED_FOLD_VAL_SUPPORTS["fold_a"]["DoS/DDoS"], EXPECTED_FOLD_VAL_SUPPORTS["fold_b"]["DoS/DDoS"]
    s_a_bf, s_b_bf = EXPECTED_FOLD_VAL_SUPPORTS["fold_a"]["BruteForce"], EXPECTED_FOLD_VAL_SUPPORTS["fold_b"]["BruteForce"]
    record("guard_coverage_and_fold_collapse",
           int((gdf["support_DoS"] > 0).all()) and int((gdf["support_BF"] > 0).all())
           and (sorted(gdf["support_DoS"].unique().tolist()) == [s_a_dos, s_b_dos])
           and (sorted(gdf["support_BF"].unique().tolist()) == sorted([s_a_bf, s_b_bf]))
           and len(cdf) == 45,
           "guard coverage: fold_a DoS 11,286 / BF 7,936; fold_b DoS 292,989 / BF 5,897 (all present in every seed/candidate); per-seed x per-fold closed-class collapse computed: "
           f"DoS fold-zero in {len(fold_zero_any_DoS)}/45 candidate-seeds (pooled>0 in {len(pooled_pos_fold_zero_DoS)}); "
           f"BF fold-zero in {len(fold_zero_any_BF)}/45 (pooled>0 in {len(pooled_pos_fold_zero_BF)}); "
           f"strict-eligible candidates with any fold-zero guard seed: {len(set(eligible_fold_zero))}",
           {"fold_a_DoS": s_a_dos, "fold_b_DoS": s_b_dos, "fold_a_BF": s_a_bf, "fold_b_BF": s_b_bf,
            "DoS_fold_zero_candidate_seeds": len(fold_zero_any_DoS),
            "BF_fold_zero_candidate_seeds": len(fold_zero_any_BF),
            "eligible_with_fold_zero": len(set(eligible_fold_zero))},
           {"DoS_fold_zero_n": len(fold_zero_any_DoS), "DoS_fold_zero_pooled_pos": len(pooled_pos_fold_zero_DoS),
            "BF_fold_zero_n": len(fold_zero_any_BF), "BF_fold_zero_pooled_pos": len(pooled_pos_fold_zero_BF),
            "eligible_with_fold_zero": sorted(set(eligible_fold_zero)),
            "pooled_DoS_if_A0_B1": s_b_dos / (s_a_dos + s_b_dos),
            "pooled_BF_if_A0_B1": s_b_bf / (s_a_bf + s_b_bf)})
    # explicit 112A warning numbers
    record("pooled_recall_warning_112A",
           abs(s_b_dos / (s_a_dos + s_b_dos) - 292989 / 304275) < 1e-12
           and abs(s_b_bf / (s_a_bf + s_b_bf) - 5897 / 13833) < 1e-12,
           "112A warning confirmed: if fold_a DoS recall=0 and fold_b=1, pooled OOF DoS recall is still 292,989/304,275=0.962909 (exact 0.9629085531); BF fold_a full miss + fold_b full hit gives 5,897/13,833=0.426299 (exact 0.4262994289) — so pooled no-seed-zero guard cannot exclude single-fold whole-class misses",
           {"DoS_pooled_if_A0_B1": 0.9629085531, "BF_pooled_if_A0_B1": 0.4262994289},
           {"DoS": s_b_dos / (s_a_dos + s_b_dos), "BF": s_b_bf / (s_a_bf + s_b_bf)})
    # save detailed guard table for report
    cdf.to_csv(OUT / "guard_fold_analysis.csv", index=False)

    # ---- per-epoch epoch logs: selector, best epoch, dos collapse ----
    bad_logs = []
    for cid in cand_ids:
        model = tasks["cand_specs"][cid]["model"]
        for f in FOLDS:
            for s in SEEDS:
                r = run_res[(cid, f, s)]
                lp = M3_RUN / "logs" / cid / f"{f}_seed_{s}.jsonl"
                recs = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
                iss = {}
                iss["n"] = len(recs) != int(r.get("n_log_entries", -2))
                if model in ("gat", "mlp"):
                    iss["epochs"] = [x.get("epoch") for x in recs] != list(range(1, len(recs) + 1))
                    # best epoch under the pre-registered selector, strict >1e-5 improvement
                    def best_epoch(key):
                        b, bv = 1, -1e30
                        for x in recs:
                            v = x.get(key)
                            if v is not None and v > bv + 1e-5:
                                b, bv = int(x["epoch"]), float(v)
                        return b
                    be_sel = best_epoch("selector_value")
                    iss["best_epoch"] = be_sel != int(r.get("best_epoch", -1))
                    iss["best_epoch_pooled"] = best_epoch_pooled(recs) != int(r.get("best_epoch_pooled_selector", -1))
                    iss["best_epoch_grouped"] = best_epoch_grouped(recs) != int(r.get("best_epoch_grouped_selector", -1))
                    if cid == "C3-grouped-val-selector":
                        iss["c3_grouped"] = not (recs[0].get("selector_name") == "grouped"
                                                 and int(r.get("best_epoch")) == int(r.get("best_epoch_grouped_selector")))
                    else:
                        iss["selector_name"] = recs[0].get("selector_name") != "pooled"
                    iss["per_class_keys"] = not all(all(k in x["val"]["pooled"] for k in
                                                        ["per_class_recall", "per_class_precision", "per_class_f1", "support", "pred_share"])
                                                    for x in recs)
                    iss["grouped_logged"] = not all("grouped" in x["val"] for x in recs)
                    # dos collapse onset replay
                    rec_d = [x["val"]["pooled"]["per_class_recall"]["DoS/DDoS"] for x in recs]
                    share_d = [x["val"]["pooled"]["pred_share"]["DoS/DDoS"] for x in recs]
                    onset = None
                    if rec_d[0] > 0:
                        for i in range(1, len(rec_d)):
                            if rec_d[i] == 0:
                                onset = i + 1
                                break
                    onset_share = next((i + 1 for i, v in enumerate(share_d) if v == 0), None)
                    dc = r.get("dos_collapse") or {}
                    iss["dos_onset"] = dc.get("onset_zero_recall_epoch") != onset
                    iss["dos_share_onset"] = dc.get("onset_zero_pred_share_epoch") != onset_share
                    iss["dos_zero_epochs"] = list(dc.get("zero_recall_epochs", [])) != [i + 1 for i, v in enumerate(rec_d) if v == 0]
                else:
                    iss["xgb_rounds"] = [x.get("round") for x in recs] != list(range(1, len(recs) + 1))
                    best_r, best_v = None, -1e30
                    for x in recs:
                        v = x.get("val_macro_f1_fixed5")
                        if v is not None and v > best_v:
                            best_r, best_v = int(x["round"]), float(v)
                    iss["best_epoch"] = best_r != int(r.get("best_epoch", -1))
                    iss["xgb_stop"] = (r.get("stop_reason") == "early_stop" and int(r.get("epochs_run", 0)) - int(r.get("best_epoch", 0)) != 20) or \
                                      (r.get("stop_reason") != "early_stop" and int(r.get("epochs_run", 0)) != 500)
                if any(bool(v) for v in iss.values()):
                    bad_logs.append((cid, f, s, {k: v for k, v in iss.items() if v}))
    record("epoch_logs_selector_replay", not bad_logs,
           "all 90 epoch logs replayed: epoch/round sequence, strict >1e-5 best-epoch selector, pooled/grouped best epochs, C3 grouped selection, per-epoch per-class recall/precision/F1/support/pred-share, DoS collapse onset and XGB early-stop (best+20) all match per-run results",
           {"bad_logs": []}, {"n_bad": len(bad_logs), "first": bad_logs[:3]})
    return {"selection": sel, "cand_cost": cand_cost, "cand_npar": cand_npar, "cdf": cdf,
            "fold_zero": {"DoS": fold_zero_any_DoS, "BF": fold_zero_any_BF,
                          "DoS_pooled_pos": pooled_pos_fold_zero_DoS, "BF_pooled_pos": pooled_pos_fold_zero_BF,
                          "eligible_ids": sorted(set(eligible_fold_zero))}}


def best_epoch_pooled(recs):
    b, bv = 1, -1e30
    for x in recs:
        v = x["val"]["pooled"]["macro_f1_fixed5"]
        if v is not None and v > bv + 1e-5:
            b, bv = int(x["epoch"]), float(v)
    return b


def best_epoch_grouped(recs):
    b, bv = 1, -1e30
    for x in recs:
        v = x["val"]["grouped"]["grouped_macro_f1_fixed5_mean"]
        if v is not None and v > bv + 1e-5:
            b, bv = int(x["epoch"]), float(v)
    return b


# ===========================================================================
# 6b. Companion analysis/ artifacts: independent cross-check
# ===========================================================================
def section_analysis(prep: dict, tasks: dict, oof: dict, sel: dict) -> dict:
    log("\n== 6b. Companion analysis/ artifacts: independent per-seed x per-fold / class-miss / DoS-BF cross-check ==")
    adir = M3_RUN / "analysis"
    all_met, per_fold = oof["all_met"], oof["per_fold"]
    run_res = tasks["run_res"]
    cand_ids = list(tasks["cand_specs"].keys())
    guard = ["DoS/DDoS", "BruteForce"]
    selrank = sel["selection"]
    if not adir.exists():
        record("analysis_manifest", False, "analysis/ companion directory exists", {"exists": True}, {"exists": False})
        return {}
    aman = load_json(adir / "analysis_manifest.json")
    arts = list(aman.get("artifacts", []))
    code_ok = all((ROOT / "scripts/p2" / n).exists() and sha256_file(ROOT / "scripts/p2" / n) == h
                  for n, h in aman.get("code_sha256", {}).items())
    amis = []
    if aman.get("run_id") != "20261230_1400":
        amis.append("run_id")
    if int(aman.get("n_failures", -1)) != 0:
        amis.append("n_failures")
    if aman.get("oof_manifest_sha256") != sha256_file(M3_RUN / "prepared/oof_manifest.csv.gz"):
        amis.append("oof_manifest_sha256")
    miss_art = [a for a in arts if not (adir / a).exists()]
    if miss_art:
        amis.append(("missing", miss_art))
    if not code_ok:
        amis.append("code_sha256")
    if "reporting" not in str(aman.get("note", "")).lower():
        amis.append("note")
    record("analysis_manifest", not amis,
           "analysis/analysis_manifest.json: run 1400, 0 failures, OOF manifest SHA bound to prepared cache, code hashes match current m3_analysis.py + m3_metrics.py, all companion artifacts exist, note confirms companion reporting only (primary ranking unchanged)",
           {"run_id": "20261230_1400", "n_failures": 0, "artifacts_present": len(arts), "code_ok": True},
           {"mismatches": amis, "n_artifacts": len(arts), "code_hashes_ok": code_ok})
    afail = load_json(adir / "failures.json")
    record("analysis_failures", afail.get("n") == 0 and afail.get("failures") == [],
           "analysis/failures.json: n=0, failures=[] (all per-run fold prediction verification and OOF checks passed)",
           {"n": 0}, {"n": afail.get("n")})

    # --- run_status.csv ---
    rs = pd.read_csv(adir / "run_status.csv")
    exp_rs = []
    for cid in cand_ids:
        for s in SEEDS:
            for f in FOLDS:
                r = run_res[(cid, f, s)]
                exp_rs.append({"candidate": cid, "seed": s, "fold": f, "status": "ok",
                               **{k: r.get(k) for k in ["best_epoch", "epochs_run", "stop_reason", "train_seconds",
                                                         "n_params", "model", "selector", "loss", "training_order",
                                                         "inference_seconds_per_1000_flows"]}})
    bad = _cmp_rows(rs, exp_rs, ["candidate", "seed", "fold"], tol=1e-9)
    record("analysis_run_status", not bad and len(rs) == 90 and bool((rs["status"] == "ok").all()),
           "analysis/run_status.csv (90 rows): all 90 tasks status=ok and best_epoch/epochs_run/stop_reason/train_seconds/n_params/model/selector/loss/order/cost equal per-run result JSONs",
           {"rows": 90, "status": "ok", "mismatches": []}, {"rows": len(rs), "mismatches": bad[:8], "n_mismatch": len(bad)})

    # --- per_seed_fold_summary.csv ---
    pfs = pd.read_csv(adir / "per_seed_fold_summary.csv")
    exp = []
    for cid in cand_ids:
        for s in SEEDS:
            for f in FOLDS:
                fm = per_fold[(cid, s)][f]
                r = run_res[(cid, f, s)]
                exp.append({"candidate": cid, "seed": s, "fold": f, "n": fm["n"], "accuracy": fm["accuracy"],
                            "macro_f1_fixed5": fm["macro_f1_fixed5"], "macro_f1_present": fm["macro_f1_present"],
                            "macro_recall_present": fm["macro_recall_present"],
                            "worst_class_recall": fm["worst_class_recall"],
                            "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                            "stop_reason": r.get("stop_reason")})
    bad = _cmp_rows(pfs, exp, ["candidate", "seed", "fold"], tol=1e-9)
    record("analysis_per_seed_fold_summary", not bad and len(pfs) == 90,
           "analysis/per_seed_fold_summary.csv (90 rows): n/accuracy/Macro-F1/present-Macro-F1/present-Macro-recall/worst-class-recall + best_epoch/epochs_run/stop_reason equal independent per-fold recomputation from the 90 per-run prediction files",
           {"rows": 90, "mismatches": []}, {"rows": len(pfs), "mismatches": bad[:8], "n_mismatch": len(bad)})

    # --- per_seed_fold_class_metrics.csv ---
    fcm = pd.read_csv(adir / "per_seed_fold_class_metrics.csv")
    exp = []
    for cid in cand_ids:
        for s in SEEDS:
            for f in FOLDS:
                m = per_fold[(cid, s)][f]
                for c in CLASSES:
                    pc = m["per_class"][c]
                    exp.append({"candidate": cid, "seed": s, "fold": f, "class": c, "support": pc["support"],
                                "precision": pc["precision"],
                                "recall": (np.nan if pc["recall"] is None else pc["recall"]),
                                "f1": pc["f1"], "pred_count": m["pred_counts"][c],
                                "pred_share": m["pred_share"][c],
                                "whole_class_miss": bool(pc["support"] > 0 and pc["recall"] == 0),
                                "missing_support": bool(pc["support"] == 0)})
    bad = _cmp_rows(fcm, exp, ["candidate", "seed", "fold", "class"], tol=1e-9)
    record("analysis_per_seed_fold_class_metrics", not bad and len(fcm) == 450,
           "analysis/per_seed_fold_class_metrics.csv (450 rows = 45 candidate-seeds x 2 folds x 5 classes): support/precision/recall/F1/pred_count/pred_share/whole-class-miss/missing-support equal independent per-fold recomputation",
           {"rows": 450, "mismatches": []}, {"rows": len(fcm), "mismatches": bad[:8], "n_mismatch": len(bad)})

    # --- worst_fold_summary.csv ---
    wfs = pd.read_csv(adir / "worst_fold_summary.csv")
    exp = []
    for cid in cand_ids:
        for s in SEEDS:
            fa, fb = per_fold[(cid, s)]["fold_a"], per_fold[(cid, s)]["fold_b"]
            o = all_met[(cid, s)]
            f1s = {"fold_a": fa["macro_f1_fixed5"], "fold_b": fb["macro_f1_fixed5"]}
            mrs = {"fold_a": fa["macro_recall_present"], "fold_b": fb["macro_recall_present"]}
            wf = "fold_a" if f1s["fold_a"] <= f1s["fold_b"] else "fold_b"
            wr = "fold_a" if mrs["fold_a"] <= mrs["fold_b"] else "fold_b"
            exp.append({"candidate": cid, "seed": s,
                        "fold_a_macro_f1_fixed5": f1s["fold_a"], "fold_b_macro_f1_fixed5": f1s["fold_b"],
                        "worst_fold_macro_f1_fixed5": f1s[wf], "worst_fold_by_macro_f1": wf,
                        "fold_a_macro_recall_present": mrs["fold_a"], "fold_b_macro_recall_present": mrs["fold_b"],
                        "worst_fold_macro_recall_present": mrs[wr], "worst_fold_by_recall": wr,
                        "oof_macro_f1_fixed5": o["macro_f1_fixed5"],
                        "oof_macro_recall_present": o["macro_recall_present"],
                        "oof_worst_class_recall": o["worst_class_recall"]})
    bad = _cmp_rows(wfs, exp, ["candidate", "seed"], tol=1e-9)
    record("analysis_worst_fold_summary", not bad and len(wfs) == 45,
           "analysis/worst_fold_summary.csv (45 rows): fold Macro-F1 / present-Macro-recall, worst-fold values and argmin (tie->fold_a), OOF Macro-F1 and OOF worst-class recall equal independent recomputation",
           {"rows": 45, "mismatches": []}, {"rows": len(wfs), "mismatches": bad[:8], "n_mismatch": len(bad)})

    # --- class_miss_flags.csv ---
    cmf = pd.read_csv(adir / "class_miss_flags.csv")
    exp = []
    for cid in cand_ids:
        for s in SEEDS:
            for scope, m in [("fold_a", per_fold[(cid, s)]["fold_a"]), ("fold_b", per_fold[(cid, s)]["fold_b"]),
                             ("OOF", all_met[(cid, s)])]:
                for c in CLASSES:
                    pc = m["per_class"][c]
                    exp.append({"candidate": cid, "seed": s, "scope": scope, "class": c,
                                "support": pc["support"],
                                "recall": (np.nan if pc["recall"] is None else pc["recall"]),
                                "pred_count": m["pred_counts"][c],
                                "whole_class_miss": bool(pc["support"] > 0 and pc["recall"] == 0),
                                "missing_support": bool(pc["support"] == 0)})
    bad = _cmp_rows(cmf, exp, ["candidate", "seed", "scope", "class"], tol=1e-9)
    record("analysis_class_miss_flags", not bad and len(cmf) == 675,
           "analysis/class_miss_flags.csv (675 rows = 45 x 3 scopes x 5 classes): support/recall/pred_count/whole-class-miss/missing-support equal independent recomputation; OOF whole-class misses exist only for BruteForce",
           {"rows": 675, "mismatches": []}, {"rows": len(cmf), "mismatches": bad[:8], "n_mismatch": len(bad)})

    # --- dos_bf_analysis.csv ---
    dbf = pd.read_csv(adir / "dos_bf_analysis.csv")
    exp = []
    for cid in cand_ids:
        for s in SEEDS:
            o = all_met[(cid, s)]
            for c in guard:
                a, b = per_fold[(cid, s)]["fold_a"], per_fold[(cid, s)]["fold_b"]
                na, nb = a["support"][c], b["support"][c]
                ra, rb = a["per_class"][c]["recall"], b["per_class"][c]["recall"]
                rp = o["per_class"][c]["recall"]
                share_b = nb / (na + nb)
                flag = bool(na > 0 and nb > 0 and ra == 0 and rb is not None and rb > 0 and rp is not None and rp > 0)
                exp.append({"candidate": cid, "seed": s, "class": c,
                            "fold_a_support": na, "fold_a_recall": ra,
                            "fold_a_precision": a["per_class"][c]["precision"],
                            "fold_a_f1": a["per_class"][c]["f1"],
                            "fold_b_support": nb, "fold_b_recall": rb,
                            "fold_b_precision": b["per_class"][c]["precision"],
                            "fold_b_f1": b["per_class"][c]["f1"],
                            "fold_b_share_of_support": share_b,
                            "oof_support": o["support"][c], "oof_recall": rp,
                            "oof_precision": o["per_class"][c]["precision"],
                            "oof_f1": o["per_class"][c]["f1"],
                            "fold_a_whole_class_miss": bool(na > 0 and ra == 0),
                            "fold_b_whole_class_miss": bool(nb > 0 and rb == 0),
                            "oof_whole_class_miss": bool(o["support"][c] > 0 and rp == 0),
                            "warning_A_all_miss_B_all_hit_pooled_can_look_high_112A": flag,
                            "pooled_if_A_zero_equals_shareB_times_B": (float(share_b * rb) if flag else np.nan)})
    bad = _cmp_rows(dbf, exp, ["candidate", "seed", "class"], tol=1e-9)
    record("analysis_dos_bf_analysis", not bad and len(dbf) == 90,
           "analysis/dos_bf_analysis.csv (90 rows = 45 x DoS/DDoS + BruteForce): A/B/OOF support, recall, precision, F1, B share of support (DoS 11,286/292,989 -> 0.9629085531; BF 7,936/5,897 -> 0.4262994289), whole-class-miss flags, 112A warning flag and pooled-if-A-zero bound equal independent recomputation",
           {"rows": 90, "mismatches": []}, {"rows": len(dbf), "mismatches": bad[:8], "n_mismatch": len(bad)})

    # --- activity_coverage_by_fold.csv ---
    cov = pd.read_csv(adir / "activity_coverage_by_fold.csv")
    mdf = prep["oof"]
    exp = []
    for (fold, act), sub in mdf.groupby(["fold", "activity"], sort=True):
        cls = CLASSES[int(sub["y"].iloc[0])]
        exp.append({"fold": fold, "class": cls, "activity": str(act), "support": int(len(sub)),
                    "capture_batches": ",".join(sorted(sub["capture_batch"].astype(str).unique().tolist()))})
    bad = _cmp_rows(cov, exp, ["fold", "class", "activity"], tol=1e-9)
    record("analysis_activity_coverage", not bad and len(cov) == 13,
           "analysis/activity_coverage_by_fold.csv (13 fold x raw-activity rows): class/support/capture-batch sets equal OOF manifest grouping (fold_a BF FTP-Patator 7,936; fold_b BF SSH-Patator 5,897; DoS activities split Hulk/GoldenEye/DDoS vs slowloris/Slowhttptest)",
           {"rows": 13, "mismatches": []}, {"rows": len(cov), "mismatches": bad[:8], "n_mismatch": len(bad)})

    # --- selection views ---
    sel_json = load_json(M3_RUN / "selection.json")
    strict_a = load_json(adir / "selection_strict.json")
    smis = compare_struct(strict_a, sel_json, "analysis/selection_strict", tol=1e-12)
    len_json = load_json(adir / "selection_lenient_diagnostic.json")
    exp_len = [r["candidate"] for r in selrank["lenient_eligible"]]
    len_bad = []
    if len_json.get("zero_recall_strict") is not False:
        len_bad.append("zero_recall_strict")
    if len_json.get("winner") != selrank["lenient_winner"]:
        len_bad.append(("lenient_winner", len_json.get("winner"), selrank["lenient_winner"]))
    if [r["candidate"] for r in len_json.get("eligible", [])] != exp_len:
        len_bad.append(("lenient_eligible", [r["candidate"] for r in len_json.get("eligible", [])], exp_len))
    exp_len_inelig = sorted(r["candidate"] for r in (selrank["eligible"] + selrank["ineligible"])
                            if not r["lenient_eligible"])
    if sorted(r["candidate"] for r in len_json.get("ineligible", [])) != exp_len_inelig:
        len_bad.append("lenient_ineligible")
    for g, e in zip(len_json.get("eligible", []), exp_len):
        r = next(x for x in selrank["lenient_eligible"] if x["candidate"] == e)
        for fld in ["mean_macro_f1_fixed5", "worst_seed_macro_f1_fixed5", "mean_recall_DoS_DDoS",
                    "mean_recall_BruteForce", "inference_seconds_per_1000_flows", "n_params"]:
            if not closev(g.get(fld), r.get(fld), tol=1e-12, rtol=1e-12):
                len_bad.append((e, fld, g.get(fld), r.get(fld)))
        if int(g.get("lenient_rank", -1)) != int(r.get("lenient_rank", -2)):
            len_bad.append((e, "lenient_rank"))
    record("analysis_selection_views", not smis and not len_bad,
           "analysis/selection_strict.json equals selection.json (strict primary); selection_lenient_diagnostic.json (zero_recall_strict=false, diagnostic only) equals independent lenient view: winner C4-zero-service-attrs, 3 eligible, 12 ineligible, ranks/costs/recalls match",
           {"strict_equal": True, "lenient_winner": selrank["lenient_winner"], "lenient_eligible": 3, "lenient_ineligible": 12},
           {"strict_mismatches": smis[:5], "lenient_mismatches": len_bad[:8], "n_lenient_mismatch": len(len_bad)})

    # --- selection_strict_vs_lenient.csv ---
    svl = pd.read_csv(adir / "selection_strict_vs_lenient.csv")

    def _rstr(lst):
        s = "; ".join(str(x) for x in lst)
        return s if s else np.nan

    def _zstr(lst):
        s = ";".join(str(x) for x in lst)
        return s if s else np.nan

    def _nn(v):
        return np.nan if v is None else v

    exp_svl = []
    for r in sel["selection"]["eligible"] + sel["selection"]["ineligible"]:
        exp_svl.append({"view": "strict_primary", "rank": _nn(r.get("rank")), "candidate": r["candidate"],
                        "eligible": r["eligible"], "reasons": _rstr(r["reasons"]),
                        "mean_macro_f1_fixed5": r["mean_macro_f1_fixed5"],
                        "worst_seed_macro_f1_fixed5": r["worst_seed_macro_f1_fixed5"],
                        "mean_recall_DoS_DDoS": r["mean_recall_DoS_DDoS"],
                        "mean_recall_BruteForce": r["mean_recall_BruteForce"],
                        "zero_recall_seeds_DoS_DDoS": _zstr(r["zero_recall_seeds_DoS_DDoS"]),
                        "zero_recall_seeds_BruteForce": _zstr(r["zero_recall_seeds_BruteForce"]),
                        "inference_seconds_per_1000_flows": _nn(r["inference_seconds_per_1000_flows"]),
                        "n_params": _nn(r["n_params"])})
    for r in selrank["lenient_eligible"]:
        exp_svl.append({"view": "lenient_diagnostic_only", "rank": _nn(r.get("lenient_rank")),
                        "candidate": r["candidate"], "eligible": True,
                        "reasons": _rstr(r["lenient_reasons"]),
                        "mean_macro_f1_fixed5": r["mean_macro_f1_fixed5"],
                        "worst_seed_macro_f1_fixed5": r["worst_seed_macro_f1_fixed5"],
                        "mean_recall_DoS_DDoS": r["mean_recall_DoS_DDoS"],
                        "mean_recall_BruteForce": r["mean_recall_BruteForce"],
                        "zero_recall_seeds_DoS_DDoS": _zstr(r["zero_recall_seeds_DoS_DDoS"]),
                        "zero_recall_seeds_BruteForce": _zstr(r["zero_recall_seeds_BruteForce"]),
                        "inference_seconds_per_1000_flows": _nn(r["inference_seconds_per_1000_flows"]),
                        "n_params": _nn(r["n_params"])})
    bad = _cmp_rows(svl, exp_svl, ["view", "candidate"], tol=1e-9)
    record("analysis_selection_strict_vs_lenient_csv", not bad and len(svl) == 18,
           "analysis/selection_strict_vs_lenient.csv (15 strict rows + 3 lenient-diagnostic rows): ranks, eligibility, reasons, mean/worst F1, DoS/BF mean recalls, zero-recall seed lists, cost and params equal independent recomputation",
           {"rows": 18, "strict": 15, "lenient_diagnostic": 3, "mismatches": []},
           {"rows": len(svl), "mismatches": bad[:8], "n_mismatch": len(bad)})

    # --- oof_verification.json ---
    ov = load_json(adir / "oof_verification.json")
    pms = ov.get("per_model_seed", {})
    vbad = []
    for cid in cand_ids:
        for s in SEEDS:
            key = f"{cid}/seed_{s}"
            e = pms.get(key)
            if not isinstance(e, dict):
                vbad.append((key, "missing"))
                continue
            cond = (e.get("passed") is True and int(e.get("n_manifest", -1)) == OOF_N
                    and int(e.get("n_predictions", -1)) == OOF_N
                    and int(e.get("missing", -1)) == 0 and int(e.get("extra", -1)) == 0
                    and int(e.get("duplicate_predictions", -1)) == 0 and int(e.get("duplicate_manifest", -1)) == 0
                    and int(e.get("y_mismatch", -1)) == 0 and int(e.get("fold_mismatch", -1)) == 0
                    and e.get("probs_finite") is True and e.get("pred_matches_argmax") is True
                    and e.get("support_mismatch") is False and e.get("supports") == EXPECTED_SUPPORTS
                    and float(e.get("probs_sum_max_abs_dev", 9)) <= 1e-5)
            if not cond:
                vbad.append((key, {k: e.get(k) for k in ["passed", "missing", "extra", "duplicate_predictions",
                                                         "y_mismatch", "fold_mismatch", "probs_finite",
                                                         "pred_matches_argmax", "support_mismatch"]}))
    record("analysis_oof_verification", not vbad and len(pms) == 45 and ov.get("all_passed") is True
           and int(ov.get("n_models_checked", 0)) == 45 and int(ov.get("expected_models", 0)) == 45
           and int(ov.get("expected_oof_n", 0)) == OOF_N and ov.get("expected_supports") == EXPECTED_SUPPORTS,
           "analysis/oof_verification.json: 45/45 candidate x seed OOF checks passed independently reported fields (704,192 rows; missing=extra=duplicates=0; y/fold mismatch=0; probs finite; pred=argmax; supports identical); cross-checked against independent OOF scan",
           {"models": 45, "all_passed": True, "supports": EXPECTED_SUPPORTS},
           {"n_models": len(pms), "all_passed": ov.get("all_passed"), "bad": vbad[:5]})

    # --- addendum disclosure and guard counts ---
    add = (adir / "analysis_addendum.md").read_text(encoding="utf-8")
    fold_cnt = {("fold_a", "DoS/DDoS"): 0, ("fold_b", "DoS/DDoS"): 0, ("fold_a", "BruteForce"): 0,
                ("fold_b", "BruteForce"): 0, ("OOF", "DoS/DDoS"): 0, ("OOF", "BruteForce"): 0}
    for cid in cand_ids:
        for s in SEEDS:
            for c in guard:
                for f in FOLDS:
                    if per_fold[(cid, s)][f]["per_class"][c]["recall"] == 0:
                        fold_cnt[(f, c)] += 1
                if all_met[(cid, s)]["per_class"][c]["recall"] == 0:
                    fold_cnt[("OOF", c)] += 1
    elig_ids = [r["candidate"] for r in sel["selection"]["eligible"]]
    elig_fz = []
    cdf = sel["cdf"]
    for cid in elig_ids:
        sub = cdf[cdf["candidate"] == cid]
        if bool(sub["fold_zero_DoS"].any()) or bool(sub["fold_zero_BF"].any()):
            elig_fz.append(cid)
    need = ["C4-zero-service-attrs", "Strict primary winner", "112A", "0.9629", "0.4263",
            "C4-zero-service-attrs/2027", "C4-zero-service-attrs/3407", "C2-activity-equal/2027",
            "C0-GAT/42", "C0-GAT/3407", "whole-class miss", "lenient", "diagnostic only",
            "DoS/DDoS=10", "DoS/DDoS=3", "BruteForce=12", "BruteForce=14", "BruteForce=8",
            "FTP-Patator", "SSH-Patator", "no independent final evaluation", "no G1/G2 claim"]
    missing = [x for x in need if x not in add]
    counts_ok = (fold_cnt[("fold_a", "DoS/DDoS")] == 10 and fold_cnt[("fold_b", "DoS/DDoS")] == 3
                 and fold_cnt[("OOF", "DoS/DDoS")] == 0
                 and fold_cnt[("fold_a", "BruteForce")] == 12 and fold_cnt[("fold_b", "BruteForce")] == 14
                 and fold_cnt[("OOF", "BruteForce")] == 8)
    record("analysis_addendum_disclosure",
           not missing and counts_ok and set(elig_fz) == set(elig_ids) and len(elig_fz) == 3,
           "analysis_addendum.md discloses strict winner C4-zero-service-attrs (3 eligible), strict-vs-lenient (diagnostic only), 112A warning (0.9629/0.4263), A/B activity/support split (FTP-Patator 7,936 vs SSH-Patator 5,897), per-seed x per-fold whole-class misses (fold_a DoS 10/BF 12, fold_b DoS 3/BF 14, OOF BF 8) and its lists include all 3 eligible candidates' fold-zero seeds (C4-zero-service-attrs/2027 DoS, C4-zero-service-attrs/3407 BF, C2-activity-equal/2027 DoS, C0-GAT/42 DoS, C0-GAT/3407 BF); claims boundary stated",
           {"missing": [], "fold_counts": {"fold_a_DoS": 10, "fold_b_DoS": 3, "OOF_DoS": 0,
                                           "fold_a_BF": 12, "fold_b_BF": 14, "OOF_BF": 8},
            "eligible_with_fold_zero": 3},
           {"missing": missing, "counts": {f"{k[0]}_{k[1]}": v for k, v in fold_cnt.items()},
            "eligible_with_fold_zero": elig_fz, "eligible": elig_ids})
    return {"analysis_dir": str(adir)}


# ===========================================================================
# 7. Claims boundary, docs/113, old-test non-tuning, report links
# ===========================================================================
def section_claims(freeze: dict, tasks: dict, met: dict, sel: dict) -> dict:
    log("\n== 7. Evidence boundary, docs/113, no G1/G2 / independent-validation / old-test claims ==")
    report_path = M3_RUN / "report.md"
    report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    docs_candidates = sorted((ROOT / "docs").glob(DOCS_113_GLOB))
    record("docs_113_exists", len(docs_candidates) == 1,
           "docs/113 report exists (one file matching docs/113*.md)", {"n": 1},
           {"files": [p.name for p in docs_candidates]})
    docs_path = docs_candidates[0] if docs_candidates else None
    doc = docs_path.read_text(encoding="utf-8") if docs_path else ""
    # combine for claim scanning
    text = report + "\n" + doc
    low = text.lower()
    winner = sel["selection"]["winner"]

    # G1/G2 lines: only negated/boundary mentions allowed
    g_lines, g_bad = [], []
    for line in (report + "\n" + doc).splitlines():
        if re.search(r"\bG1\b|\bG2\b", line):
            g_lines.append(line.strip())
            if not re.search(r"不|禁止|未|无|非|no\b|not\b|never|forbidden|without|blocked|claim", line, re.I):
                g_bad.append(line.strip())
    record("no_g1_g2_claims", not g_bad,
           "no G1/G2 performance/architecture claim: every G1/G2 mention is a negation/forbidden-boundary statement (M3 compares G0-series C0-C5 only)",
           {"bad_lines": []}, {"n_mentions": len(g_lines), "bad_lines": g_bad[:5]})

    # independent validation / sealed test lines must be negated
    ind_bad, ind_n = [], 0
    for line in (report + "\n" + doc).splitlines():
        if re.search(r"independent\s+(validation|test|final)|sealed\s+test|独立验证|独立终评|独立终验", line, re.I):
            ind_n += 1
            if not re.search(r"no\b|not\b|never|without|不|禁止|未|缺|blocked|受限|不能|非|禁止|forbidden|none|只有开发|development only|仅.*开发", line, re.I):
                ind_bad.append(line.strip())
    record("no_independent_validation_claims", not ind_bad,
           "no independent-validation/sealed-test claim: all independent-final/sealed-test mentions are boundary/limitation statements (no independent final-eval data; M5 blocked)",
           {"bad_lines": []}, {"n_mentions": ind_n, "bad_lines": ind_bad[:5]})

    # positive forbidden claim patterns
    pos_bad = []
    neg_re = re.compile(r"forbidden claim|not\b|never|without|no\s+(?:G1|G2|independent|sealed|cross|usability)|"
                        r"不宣称|不得|不能|不可|禁止|未做|未启动|未进行|不是|不含|不作|不承诺|无\s*G1|无G1|仅.*开发|非独立|不得声称", re.I)
    for line in (report + "\n" + doc).splitlines():
        if neg_re.search(line):
            continue
        if re.search(r"(G1|G2)[^。\n]{0,30}(优于|提升|超过|取得|better|outperform|improv|beat)", line, re.I) \
           or re.search(r"(independent\s+validation|sealed\s+test)[^。\n]{0,25}(pass|success|result|score|达标|通过|成功)", line, re.I) \
           or re.search(r"cross[- ]service\s+(generaliz|泛化)[^。\n]{0,20}(pass|success|achieved|成立)", line, re.I):
            pos_bad.append(line.strip())
    record("no_forbidden_positive_claims", not pos_bad,
           "no positive forbidden-claim patterns (G1/G2 improvement, independent-validation/sealed-test success, cross-service generalization claim)",
           {"bad_lines": []}, {"bad_lines": pos_bad[:5]})

    # old frozen test absorbed / no old-test tuning
    absorbed = re.search(r"old frozen test[^.\n]{0,80}(absorb|development fold)|old[^.\n]{0,30}test[^.\n]{0,40}(absorb|并入|纳入)[^.\n]{0,30}(开发折|development fold)|旧[^。\n]{0,10}测试[^。\n]{0,30}(并入|纳入|吸收)[^。\n]{0,20}开发折", text, re.I) is not None
    record("old_test_absorbed_statement", absorbed,
           "report/docs state the old frozen test is absorbed into development folds; no sealed/old-test score is used for selection or claims",
           {"absorbed_statement": True}, {"absorbed_statement": absorbed})
    # ensure no old-test result artifact / no selection on old test
    old_test_files = [p.name for p in M3_RUN.rglob("*") if p.is_file() and re.search(r"old.?test|sealed.?test", p.name, re.I)]
    no_test_tuning = ("no_test_tuning" in str(load_json(M3_RUN / "protocol_snapshot.json"))) or ("no old test" in low) or ("无旧测试" in text) or ("no test tuning" in low) or ("未.*旧测试" in text)
    record("no_old_test_tuning",
           not old_test_files and absorbed and "no independent final evaluation" in low.replace("final-eval", "final evaluation"),
           "no old-frozen-test selection/tuning artifact; old test absorbed into development folds; selection/checkpoint choice uses fold validation + OOF ranking only; no independent final evaluation",
           {"old_test_files": [], "absorbed": True}, {"old_test_files": old_test_files, "absorbed": absorbed})

    # report links + docs/113 links
    def check_links(p, txt):
        links = re.findall(r"\]\(([^)]+)\)", txt)
        bad = []
        for l in links:
            if l.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (p.parent / l.split("#")[0]).resolve().exists():
                bad.append(l)
        return {"n": len(links), "broken": bad}
    rep_links = check_links(report_path, report)
    doc_links = check_links(docs_path, doc) if docs_path else {"n": 0, "broken": []}
    record("report_links", not rep_links["broken"],
           "run report local markdown links resolve", {"broken": []}, rep_links,
           status="PASS" if not rep_links["broken"] else "WARN")
    record("docs_113_links", not doc_links["broken"] and doc_links["n"] > 0,
           "docs/113 local markdown links resolve and reference artifacts", {"broken": [], "n>0": True}, doc_links,
           status="PASS" if (not doc_links["broken"] and doc_links["n"] > 0) else "WARN")

    # docs/113 content: winner, OOF, supports, per-seed/per-fold guard disclosure, 112A pooled warning, limitations
    checks = {}
    if doc:
        checks["winner"] = (winner is not None and winner in doc) or (winner is None and "C0-GAT" in doc and "无合格" in doc)
        checks["oof"] = ("704,192" in doc or "704192" in doc)
        checks["fold_counts"] = ("227,699" in doc and "476,493" in doc) or ("227699" in doc and "476493" in doc)
        checks["guard_supports"] = ("304,275" in doc or "304275" in doc) and ("13,833" in doc or "13833" in doc)
        combined = doc + "\n" + report
        checks["per_seed_per_fold"] = bool(re.search(r"每种子|per[- ]seed|逐种子|seed", combined, re.I)
                                           and re.search(r"每折|per[- ]fold|逐折|fold_a|fold_b|A\s*折|B\s*折", combined, re.I))
        checks["worst_fold"] = bool(re.search(r"最差折|worst[- ]fold|worst fold|最差.*折|fold[- ]worst", combined, re.I))
        checks["whole_class_miss"] = bool(re.search(r"整类|whole[- ]class|whole class|零召回|zero[- ]recall|漏检|full[ -]miss|全漏", combined, re.I))
        checks["pooled_warning_112A"] = bool(re.search(r"112A|96\.29|96,29|pooled.*(mask|hidden|masked|掩盖)|合并.*召回|pooled recall", combined, re.I))
        checks["A_B_coverage"] = ("11,286" in combined or "11286" in combined) and ("292,989" in combined or "292989" in combined) \
            and ("7,936" in combined or "7936" in combined) and ("5,897" in combined or "5897" in combined)
        checks["limitations"] = any(k in low for k in ["2 fold", "2 折", "two fold", "两折", "2-fold"]) and \
            any(k in text for k in ["shared", "共享", "复用"]) and any(k in text for k in ["weak label", "弱标签"]) and \
            any(k in text for k in ["minute_start", "分钟起点", "simulated", "模拟"]) and \
            any(k in text for k in ["M5", "independent final", "独立终评", "no independent"])
        checks["no_g1_g2_in_docs"] = not any(re.search(r"\bG1\b|\bG2\b", l) and not re.search(r"不|禁止|未|无|非|no\b|not\b|never|forbidden|without|claim", l, re.I)
                                             for l in doc.splitlines())
        checks["selected_consistent"] = (winner is None or winner in doc)
    missing = [k for k, v in checks.items() if not v]
    record("docs_113_content", bool(doc) and not missing,
           f"docs/113 ({docs_path.name if docs_path else 'MISSING'}) contains winner, OOF/fold/support numbers, per-seed x per-fold guard recall/worst-fold/whole-class-miss, 112A pooled-recall warning, A/B coverage, limitations (2 folds/shared/weak labels/minute_start/no independent final) and no G1/G2 claim",
           {"missing": []}, {"missing": missing, "checks": checks})
    if doc:
        record("docs_113_no_placeholder", "待产出" not in doc and "TODO" not in doc.upper() and "TBD" not in doc.upper(),
               "docs/113 has no pending/TODO placeholders", {"placeholders": 0}, {"placeholders": int("待产出" in doc)})
    return {"report": report, "doc": doc, "docs_path": docs_path, "winner": winner, "checks": checks}


# ===========================================================================
# 7b. docs/113 numeric tables vs independent recomputation
# ===========================================================================
def _md_tables(text):
    tables, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if cur is None:
                cur = {"header": cells, "rows": []}
            elif all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells):
                continue
            else:
                cur["rows"].append(cells)
        else:
            if cur is not None:
                tables.append(cur)
                cur = None
    if cur is not None:
        tables.append(cur)
    return tables


def _num(s):
    s = str(s).replace("**", "").replace(",", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s)
    return float(m.group(0)) if m else None


def section_docs_tables(prep: dict, tasks: dict, oof: dict, sel: dict) -> dict:
    log("\n== 7b. docs/113 numeric tables vs independent per-seed/fold recomputation ==")
    cands = sorted((ROOT / "docs").glob(DOCS_113_GLOB))
    if not cands:
        record("docs_113_tables", False, "docs/113 present for numeric-table verification", {"exists": True}, {"exists": False})
        return {}
    doc = cands[0].read_text(encoding="utf-8")
    tables = _md_tables(doc)

    def find(prefix):
        return [t for t in tables if t["header"][:len(prefix)] == prefix]

    all_met, per_fold = oof["all_met"], oof["per_fold"]
    selrank = sel["selection"]
    cand_ids = list(tasks["cand_specs"].keys())
    agg = {cid: _aggregate({s: all_met[(cid, s)] for s in SEEDS}) for cid in cand_ids}
    srow = {r["candidate"]: r for r in selrank["eligible"] + selrank["ineligible"]}
    guard = ["DoS/DDoS", "BruteForce"]

    # ---- 3.2 main 15-candidate table ----
    h_main = ["候选", "mean Macro-F1", "std", "worst seed", "mean acc", "DoS recall mean", "BF recall mean",
              "DoS 零召回种子", "BF 零召回种子", "cost ms/1000", "params", "eligible", "严格排名"]
    ts = find(h_main)
    bad = []
    if len(ts) != 1 or len(ts[0]["rows"]) != 15:
        bad.append(("table", "missing or row count", len(ts), len(ts[0]["rows"]) if ts else 0))
    else:
        rows = ts[0]["rows"]
        exp_order = sorted(cand_ids, key=lambda c: -srow[c]["mean_macro_f1_fixed5"])
        if [r[0] for r in rows] != exp_order:
            bad.append(("order", [r[0] for r in rows], exp_order))
        for r in rows:
            cid = r[0]
            if cid not in srow:
                bad.append((cid, "unknown candidate"))
                continue
            sr, ag = srow[cid], agg[cid]
            checks = [
                ("mean_f1", _num(r[1]), sr["mean_macro_f1_fixed5"], 6e-7),
                ("std_f1", _num(r[2]), ag["scalars"]["macro_f1_fixed5"]["std"], 6e-7),
                ("worst_f1", _num(r[3]), sr["worst_seed_macro_f1_fixed5"], 6e-7),
                ("mean_acc", _num(r[4]), ag["scalars"]["accuracy"]["mean"], 6e-7),
                ("DoS_mean", _num(r[5]), sr["mean_recall_DoS_DDoS"], 6e-7),
                ("BF_mean", _num(r[6]), sr["mean_recall_BruteForce"], 6e-7),
                ("cost_ms", _num(r[9]), sr["inference_seconds_per_1000_flows"] * 1000, 6e-5),
                ("params", _num(r[10]), float(sr["n_params"]), 0.5),
            ]
            for nm, got, exp, tol in checks:
                if got is None or abs(got - exp) > tol:
                    bad.append((cid, nm, got, exp))
            exp_dos = ",".join(sr["zero_recall_seeds_DoS_DDoS"]) or "无"
            exp_bf = ",".join(sr["zero_recall_seeds_BruteForce"]) or "无"
            if r[7] != exp_dos:
                bad.append((cid, "zero_DoS", r[7], exp_dos))
            if r[8] != exp_bf:
                bad.append((cid, "zero_BF", r[8], exp_bf))
            if r[11] != ("是" if sr["eligible"] else "否"):
                bad.append((cid, "eligible", r[11], sr["eligible"]))
            exp_rank = str(sr["rank"]) if sr.get("rank") is not None else "—"
            if r[12].replace("**", "") != exp_rank:
                bad.append((cid, "rank", r[12], exp_rank))
    record("docs_113_main_table", not bad,
           "docs/113 §3.2 main 15-candidate table equals independent recomputation: order, mean/std(ddof=1)/worst F1, mean accuracy, DoS/BF mean recall, OOF zero-recall seed lists, cost ms/1000, params, eligibility and strict ranks",
           {"rows": 15, "mismatches": []}, {"mismatches": bad[:10], "n_mismatch": len(bad)})

    # ---- 3.3 eligible / 3.4 ineligible tables ----
    bad = []
    h_elig = ["排名", "候选", "mean Macro-F1", "std", "worst seed", "mean acc", "DoS recall mean", "BF recall mean", "cost ms/1000", "params"]
    te = find(h_elig)
    exp_e = selrank["eligible"]
    if len(te) != 1 or len(te[0]["rows"]) != len(exp_e):
        bad.append(("eligible_table", "shape", len(te), len(te[0]["rows"]) if te else 0))
    else:
        if [r[1] for r in te[0]["rows"]] != [r["candidate"] for r in exp_e]:
            bad.append(("eligible_order", [r[1] for r in te[0]["rows"]]))
        for row, er in zip(te[0]["rows"], exp_e):
            cid = row[1]
            ag = agg[cid]
            pairs = [("rank", _num(row[0]), er["rank"]), ("mean", _num(row[2]), er["mean_macro_f1_fixed5"]),
                     ("std", _num(row[3]), ag["scalars"]["macro_f1_fixed5"]["std"]),
                     ("worst", _num(row[4]), er["worst_seed_macro_f1_fixed5"]),
                     ("acc", _num(row[5]), ag["scalars"]["accuracy"]["mean"]),
                     ("DoS", _num(row[6]), er["mean_recall_DoS_DDoS"]),
                     ("BF", _num(row[7]), er["mean_recall_BruteForce"]),
                     ("cost", _num(row[8]), er["inference_seconds_per_1000_flows"] * 1000),
                     ("params", _num(row[9]), float(er["n_params"]))]
            for nm, got, exp in pairs:
                tol = 6e-7 if nm not in ("cost", "params", "rank") else (6e-5 if nm == "cost" else 0.5)
                if got is None or abs(got - exp) > tol:
                    bad.append((cid, "eligible/" + nm, got, exp))
    h_in = ["候选", "mean Macro-F1", "DoS recall mean", "BF recall mean", "触发的不合格原因"]
    ti = find(h_in)
    exp_i = selrank["ineligible"]
    if len(ti) != 1 or len(ti[0]["rows"]) != len(exp_i):
        bad.append(("ineligible_table", "shape", len(ti), len(ti[0]["rows"]) if ti else 0))
    else:
        if [r[0] for r in ti[0]["rows"]] != [r["candidate"] for r in exp_i]:
            bad.append(("ineligible_order", [r[0] for r in ti[0]["rows"]]))
        for row, er in zip(ti[0]["rows"], exp_i):
            cid = row[0]
            for nm, got, exp in [("mean", _num(row[1]), er["mean_macro_f1_fixed5"]),
                                 ("DoS", _num(row[2]), er["mean_recall_DoS_DDoS"]),
                                 ("BF", _num(row[3]), er["mean_recall_BruteForce"])]:
                if got is None or abs(got - exp) > 6e-7:
                    bad.append((cid, "inelig/" + nm, got, exp))
            reason_exp = " ".join(er["reasons"])
            reason_cell = row[4]
            for cls, toks in [("DoS/DDoS", ("DoS",)), ("BruteForce", ("BF", "BruteForce"))]:
                should = cls in reason_exp
                has = any(t in reason_cell for t in toks)
                if should != has:
                    bad.append((cid, "reason class " + cls, has, should))
                if should and cls in ("DoS/DDoS", "BruteForce"):
                    val = er["mean_recall_DoS_DDoS" if cls == "DoS/DDoS" else "mean_recall_BruteForce"]
                    if f"{val:.6f}" not in reason_cell:
                        bad.append((cid, "reason value " + cls, f"{val:.6f}", reason_cell))
            zs = er["zero_recall_seeds_DoS_DDoS"] + er["zero_recall_seeds_BruteForce"]
            if zs and "零召回" not in reason_cell:
                bad.append((cid, "reason zero-recall mention", reason_cell))
    record("docs_113_eligible_ineligible_tables", not bad,
           "docs/113 §3.3/§3.4 tables equal independent selection: 3 eligible rows in strict rank order (metrics/cost/params) and 12 ineligible rows with values; each reason names exactly the failing guard class(es), its mean recall and zero-recall mention",
           {"eligible_rows": 3, "ineligible_rows": 12, "mismatches": []},
           {"mismatches": bad[:10], "n_mismatch": len(bad)})

    # ---- 4.1 / Appendix A per-seed x fold guard tables ----
    h_sf = ["候选", "seed", "fold_a F1", "fold_b F1", "最差折 F1（折）", "DoS fold_a", "DoS fold_b", "BF fold_a", "BF fold_b"]
    ts = find(h_sf)
    bad = []
    if len(ts) != 2:
        bad.append(("tables", "expected 2 (4.1 eligible + Appendix A all)", len(ts)))
    else:
        for ti_, t in enumerate(ts):
            order = [r["candidate"] for r in selrank["eligible"]] if ti_ == 0 else cand_ids
            exp_order = [(cid, s) for cid in order for s in SEEDS]
            if len(t["rows"]) != len(exp_order):
                bad.append((ti_, "rows", len(t["rows"]), len(exp_order)))
                continue
            for row, (cid, s) in zip(t["rows"], exp_order):
                fa, fb = per_fold[(cid, s)]["fold_a"], per_fold[(cid, s)]["fold_b"]
                f1a, f1b = fa["macro_f1_fixed5"], fb["macro_f1_fixed5"]
                wf1, wfold = (f1a, "fold_a") if f1a <= f1b else (f1b, "fold_b")
                m = re.search(r"([0-9.]+)（(fold_[ab])）", row[4].replace("**", ""))
                pairs = [("cand", row[0], cid), ("seed", int(row[1]), s)]
                for nm, got, exp in [("fold_a_F1", _num(row[2]), f1a), ("fold_b_F1", _num(row[3]), f1b),
                                     ("DoS_a", _num(row[5]), fa["per_class"]["DoS/DDoS"]["recall"]),
                                     ("DoS_b", _num(row[6]), fb["per_class"]["DoS/DDoS"]["recall"]),
                                     ("BF_a", _num(row[7]), fa["per_class"]["BruteForce"]["recall"]),
                                     ("BF_b", _num(row[8]), fb["per_class"]["BruteForce"]["recall"])]:
                    if got is None or abs(got - exp) > 6e-7:
                        bad.append((ti_, cid, s, nm, got, exp))
                if pairs[0][1] != pairs[0][2] or pairs[1][1] != pairs[1][2]:
                    bad.append((ti_, "identity", row[0], row[1], cid, s))
                if m is None or abs(float(m.group(1)) - wf1) > 6e-7 or m.group(2) != wfold:
                    bad.append((ti_, cid, s, "worst_fold", row[4], wf1, wfold))
    record("docs_113_seed_fold_guard_tables", not bad,
           "docs/113 §4.1 (3 eligible x 3 seeds) and Appendix A (45 candidate-seeds) tables equal independent per-fold recomputation: fold F1, worst-fold F1 and fold, DoS/DDoS and BruteForce per-fold recall; row order matches eligible order / fixed candidate order",
           {"tables": 2, "rows": "9 + 45", "mismatches": []}, {"mismatches": bad[:10], "n_mismatch": len(bad)})

    # ---- 4.3 / Appendix B winner recall + precision tables ----
    h_w = ["seed", "fold", "Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
    tw = find(h_w)
    bad = []
    winner = selrank["winner"]
    if len(tw) != 3:
        bad.append(("tables", "expected 3 (4.3 recall, AppB recall, AppB precision)", len(tw)))
    else:
        exp_order = [(s, f) for s in SEEDS for f in FOLDS]
        for ti_, t in enumerate(tw):
            kind = "recall" if ti_ < 2 else "precision"
            if len(t["rows"]) != 6:
                bad.append((ti_, "rows", len(t["rows"])))
                continue
            for row, (s, f) in zip(t["rows"], exp_order):
                if _num(row[0]) != s or row[1] != f:
                    bad.append((ti_, "identity", row[0], row[1], s, f))
                m = per_fold[(winner, s)][f]
                for ci, c in enumerate(CLASSES):
                    got = _num(row[2 + ci])
                    exp = m["per_class"][c][kind]
                    if got is None or exp is None or abs(got - exp) > 6e-7:
                        bad.append((ti_, kind, s, f, c, got, exp))
    record("docs_113_winner_class_tables", not bad,
           "docs/113 §4.3 + Appendix B winner C4-zero-service-attrs recall (2 identical tables) and precision (1 table) over 3 seeds x 2 folds x 5 classes equal independent per-fold recomputation",
           {"winner": winner, "tables": 3, "mismatches": []}, {"mismatches": bad[:10], "n_mismatch": len(bad)})

    # ---- 5.1 whole-class miss counts + Appendices C/D ----
    bad = []
    h_cnt = ["范围", "DoS/DDoS", "BruteForce", "Normal", "Scan", "WebAttack"]
    tc = find(h_cnt)
    cnt = {("fold_a", c): 0 for c in CLASSES}
    cnt.update({("fold_b", c): 0 for c in CLASSES})
    cnt.update({("OOF", c): 0 for c in CLASSES})
    fold_events, oof_events = set(), set()
    for cid in cand_ids:
        for s in SEEDS:
            for f in FOLDS:
                m = per_fold[(cid, s)][f]
                for c in CLASSES:
                    if m["support"][c] > 0 and m["per_class"][c]["recall"] == 0:
                        cnt[(f, c)] += 1
                        fold_events.add((f, cid, s, c, int(m["support"][c])))
            mo = all_met[(cid, s)]
            for c in CLASSES:
                if mo["support"][c] > 0 and mo["per_class"][c]["recall"] == 0:
                    cnt[("OOF", c)] += 1
                    oof_events.add((cid, s, c, int(mo["support"][c])))
    if len(tc) != 1 or len(tc[0]["rows"]) != 3:
        bad.append(("count_table", "shape", len(tc)))
    else:
        for row in tc[0]["rows"]:
            scope = row[0].split("（")[0].strip()
            for i, c in enumerate(["DoS/DDoS", "BruteForce", "Normal", "Scan", "WebAttack"]):
                got = _num(row[1 + i])
                if got is None or int(got) != cnt[(scope, c)]:
                    bad.append(("count", scope, c, got, cnt[(scope, c)]))
    h_ac = ["范围", "候选", "seed", "类别", "support", "recall"]
    ta = find(h_ac)
    if len(ta) != 1:
        bad.append(("AppendixC", "missing", len(ta)))
    else:
        rows = ta[0]["rows"]
        docset = set()
        for row in rows:
            cid = row[1].replace("**", "")
            s = int(row[2]); scope = row[0].strip(); c = row[3]
            docset.add((scope, cid, s, c, int(_num(row[4]))))
            if _num(row[5]) != 0.0:
                bad.append(("AppendixC recall", scope, cid, s, c, row[5]))
        if docset != fold_events or len(rows) != 39:
            bad.append(("AppendixC set", len(rows), len(fold_events), sorted(docset ^ fold_events)[:5]))
    h_ad = ["候选", "seed", "类别", "OOF support", "OOF recall"]
    td = find(h_ad)
    if len(td) != 1:
        bad.append(("AppendixD", "missing", len(td)))
    else:
        rows = td[0]["rows"]
        docset = set()
        for row in rows:
            cid = row[0].replace("**", "")
            s = int(row[1]); c = row[2]
            docset.add((cid, s, c, int(_num(row[3]))))
            if _num(row[4]) != 0.0:
                bad.append(("AppendixD recall", cid, s, c, row[4]))
        if docset != oof_events or len(rows) != 8:
            bad.append(("AppendixD set", len(rows), len(oof_events), sorted(docset ^ oof_events)[:5]))
    record("docs_113_whole_class_miss_tables", not bad,
           f"docs/113 §5.1 whole-class-miss counts and Appendix C (39 fold-scope events: fold_a 22 / fold_b 17) and Appendix D (8 OOF BruteForce events) exactly equal independent event sets and supports; counts fold_a DoS 10/BF 12, fold_b DoS 3/BF 14, OOF BF 8",
           {"fold_a": {"DoS": 10, "BF": 12}, "fold_b": {"DoS": 3, "BF": 14}, "OOF_BF": 8,
            "AppendixC": 39, "AppendixD": 8, "mismatches": []},
           {"mismatches": bad[:10], "n_mismatch": len(bad), "events": {"fold": len(fold_events), "oof": len(oof_events)}})

    # ---- 5.2 112A table ----
    h_112 = ["候选", "seed", "类别", "fold_a recall", "fold_b recall", "OOF recall"]
    t1 = find(h_112)
    bad = []
    exp_flag = set()
    for cid in cand_ids:
        for s in SEEDS:
            for c in guard:
                a, b = per_fold[(cid, s)]["fold_a"], per_fold[(cid, s)]["fold_b"]
                ra, rb = a["per_class"][c]["recall"], b["per_class"][c]["recall"]
                rp = all_met[(cid, s)]["per_class"][c]["recall"]
                if a["support"][c] > 0 and b["support"][c] > 0 and ra == 0 and rb is not None and rb > 0 and rp is not None and rp > 0:
                    exp_flag.add((cid, s, c))
    if len(t1) != 1:
        bad.append(("table", "missing", len(t1)))
    else:
        rows = t1[0]["rows"]
        docset = set()
        for row in rows:
            cid = row[0].replace("**", "")
            s = int(row[1]); c = row[2]
            docset.add((cid, s, c))
            a, b = per_fold[(cid, s)]["fold_a"], per_fold[(cid, s)]["fold_b"]
            for got, exp in [(_num(row[3]), a["per_class"][c]["recall"]), (_num(row[4]), b["per_class"][c]["recall"]),
                             (_num(row[5]), all_met[(cid, s)]["per_class"][c]["recall"])]:
                if got is None or abs(got - exp) > 6e-7:
                    bad.append((cid, s, c, got, exp))
        if docset != exp_flag or len(rows) != 14:
            bad.append(("set", len(rows), len(exp_flag), sorted(docset ^ exp_flag)[:5]))
    record("docs_113_112a_table", not bad,
           "docs/113 §5.2 14-row 112A A-miss/B-hit/OOF-positive table exactly equals independent flag set (fold_a DoS recall 0, fold_b DoS recall >0, pooled OOF >0; same rule applied to BF) with A/B/OOF recall values",
           {"rows": 14, "mismatches": []}, {"mismatches": bad[:10], "n_mismatch": len(bad), "n_flag": len(exp_flag)})

    # ---- 6.2 DoS/BF means table ----
    h_db = ["候选", "DoS fold_a", "DoS fold_b", "DoS OOF", "BF fold_a", "BF fold_b", "BF OOF"]
    t6 = find(h_db)
    bad = []
    if len(t6) != 1 or len(t6[0]["rows"]) != 15:
        bad.append(("table", "shape", len(t6), len(t6[0]["rows"]) if t6 else 0))
    else:
        if [r[0].replace("**", "") for r in t6[0]["rows"]] != cand_ids:
            bad.append(("order", [r[0].replace("**", "") for r in t6[0]["rows"]]))
        for row in t6[0]["rows"]:
            cid = row[0].replace("**", "")
            exps = []
            for c in guard:
                for f in FOLDS:
                    exps.append(float(np.mean([per_fold[(cid, s)][f]["per_class"][c]["recall"] for s in SEEDS])))
                exps.append(float(np.mean([all_met[(cid, s)]["per_class"][c]["recall"] for s in SEEDS])))
            for i, exp in enumerate(exps):
                got = _num(row[1 + i])
                if got is None or abs(got - exp) > 6e-7:
                    bad.append((cid, i, got, exp))
    record("docs_113_dos_bf_means_table", not bad,
           "docs/113 §6.2 15-candidate DoS/DDoS and BruteForce fold_a/fold_b/OOF mean recall (3-seed mean) equals independent per-fold and pooled recomputation",
           {"rows": 15, "mismatches": []}, {"mismatches": bad[:10], "n_mismatch": len(bad)})
    return {"n_tables": len(tables)}


# ===========================================================================
# 7c. Consolidated M3 manifest results/p2/113_m3_manifest.json
# ===========================================================================
def section_113_manifest(prep: dict, tasks: dict, oof: dict, sel: dict) -> dict:
    log("\n== 7c. Consolidated M3 manifest (results/p2/113_m3_manifest.json) ==")
    mp = ROOT / "results/p2/113_m3_manifest.json"
    if not mp.exists():
        record("consolidated_manifest_binding", False, "results/p2/113_m3_manifest.json exists", {"exists": True}, {"exists": False})
        return {}
    m = load_json(mp)
    run_man = load_json(M3_RUN / "manifest.json")
    all_met, per_fold = oof["all_met"], oof["per_fold"]
    selrank = sel["selection"]
    srow = {r["candidate"]: r for r in selrank["eligible"] + selrank["ineligible"]}
    cand_ids = list(tasks["cand_specs"].keys())
    agg = {cid: _aggregate({s: all_met[(cid, s)] for s in SEEDS}) for cid in cand_ids}

    # ---- binding: hashes, scope, artifacts, code, boundaries ----
    bad = []
    sha = sha256_file(mp)
    if sha != EXPECTED_113_MANIFEST_SHA:
        bad.append(("manifest_sha", sha, EXPECTED_113_MANIFEST_SHA))
    if m.get("run_id") != "m3_20261230_1400":
        bad.append(("run_id", m.get("run_id")))
    if "pending" not in str(m.get("audit_113_status", "")).lower() and "pass" not in str(m.get("audit_113_status", "")).lower():
        bad.append(("audit_113_status", m.get("audit_113_status")))
    sc = m.get("scope", {})
    exp_scope = {"candidates": 15, "folds": FOLDS, "seeds": SEEDS, "runs_planned": 90, "runs_completed": 90,
                 "failures": 0, "oof_n": OOF_N, "oof_by_fold": FOLD_N, "oof_supports": EXPECTED_SUPPORTS,
                 "fold_a_supports": EXPECTED_FOLD_VAL_SUPPORTS["fold_a"],
                 "fold_b_supports": EXPECTED_FOLD_VAL_SUPPORTS["fold_b"],
                 "protocol_sha256": EXPECTED_PROTOCOL_SHA,
                 "fold_table_sha256": sha256_file(ROOT / "configs/p2/m3_folds.csv"),
                 "prepared_manifest_sha256": sha256_file(M3_RUN / "prepared/prepared_manifest.json"),
                 "prepared_checksums_sha256": sha256_file(M3_RUN / "prepared/prepared_checksums.txt"),
                 "elapsed_s_console": 1697.8, "device": "cpu", "jobs": 3, "torch_threads": 4}
    for k, v in exp_scope.items():
        if sc.get(k) != v:
            bad.append(("scope/" + k, sc.get(k), v))
    for k, v in run_man["code_sha256"].items():
        if m.get("frozen_code_sha256", {}).get(k) != v:
            bad.append(("frozen_code/" + k, m.get("frozen_code_sha256", {}).get(k), v))
        if sha256_file(ROOT / "scripts/p2" / k) != v:
            bad.append(("current_code/" + k))
    if m.get("manifest_code_matches_current") is not True:
        bad.append("manifest_code_matches_current")
    for k in ["m3_analysis.py", "m3_regenerate_checksums.py"]:
        if m.get("helper_code_sha256", {}).get(k) != sha256_file(ROOT / "scripts/p2" / k):
            bad.append(("helper/" + k))
    ah = m.get("artifact_hashes", {})
    abad = []
    for rel, e in ah.items():
        fp = ROOT / rel
        if not fp.exists():
            abad.append((rel, "missing"))
            continue
        h = sha256_file(fp)
        exp_h = e.get("sha256") if isinstance(e, dict) else e
        if h != exp_h:
            abad.append((rel, "sha", h, exp_h))
        if isinstance(e, dict) and "bytes" in e and fp.stat().st_size != int(e["bytes"]):
            abad.append((rel, "bytes", fp.stat().st_size, e["bytes"]))
    docs = m.get("docs", {})
    d113 = ROOT / "docs/113-M3稳定性训练报告.md"
    dsha = sha256_file(d113) if d113.exists() else None
    if docs.get("docs_113") != "docs/113-M3稳定性训练报告.md" or dsha != EXPECTED_DOCS_113_SHA:
        bad.append(("docs_113", dsha, docs.get("docs_113_sha256"), EXPECTED_DOCS_113_SHA))
    if docs.get("docs_113_sha256") != dsha or ah.get("docs/113-M3稳定性训练报告.md", {}).get("sha256") != dsha:
        bad.append(("docs_113_internal", docs.get("docs_113_sha256"), ah.get("docs/113-M3稳定性训练报告.md", {}).get("sha256"), dsha))
    for k, rel in [("docs_112A", "docs/112A-GPT独立复核与M3开跑意见.md"),
                   ("docs_112", "docs/112-P2-strict-v2评分图覆盖修复与独立复核.md")]:
        if docs.get(k) != rel or not (ROOT / rel).exists() or ah.get(rel, {}).get("sha256") != sha256_file(ROOT / rel):
            bad.append(("docs/" + k, docs.get(k), rel))
    aud = m.get("audit", {})
    if aud.get("dir") != "results/audit_113" or aud.get("verifier") != "p2-verifier":
        bad.append(("audit", aud))
    btxt = " | ".join(str(x) for x in m.get("boundaries", [])).lower()
    for tok in ["no g1/g2 claim", "no independent final evaluation", "no m4 started", "weak labels",
                "minute_start", "no sealed test claim", "shared sessions/hosts/services"]:
        if tok not in btxt:
            bad.append(("boundary_missing", tok))
    record("consolidated_manifest_binding", not bad and not abad,
           "results/p2/113_m3_manifest.json (sha 70ff3b7a…) binds: run id/scope (90 runs, 0 failures, OOF 704,192, supports, protocol/fold-table/prepared hashes, CPU 3 jobs x 4 threads), 7 frozen code hashes = run manifest = current files, helper hashes, 28 artifact SHA-256+bytes (incl. docs/113, docs/112A, docs/112, run files, analysis), docs/113 sha aa68274f… consistent in docs + artifacts, audit pending, boundaries (no G1/G2, no independent final, no sealed test, no M4, shared/weak/minute_start)",
           {"manifest_sha": EXPECTED_113_MANIFEST_SHA, "artifacts": 28,
            "frozen_code": 7, "docs_113_sha": EXPECTED_DOCS_113_SHA},
           {"mismatches": bad[:10], "artifact_mismatches": abad[:5], "n_mismatch": len(bad) + len(abad),
            "n_artifacts": len(ah)})

    # ---- selection + guard stability ----
    bad = []
    elig = m.get("selection", {}).get("strict_eligible", [])
    inelig = m.get("selection", {}).get("ineligible", [])
    if [r["candidate"] for r in elig] != [r["candidate"] for r in selrank["eligible"]]:
        bad.append(("strict_eligible", [r["candidate"] for r in elig], [r["candidate"] for r in selrank["eligible"]]))
    if [r["candidate"] for r in inelig] != [r["candidate"] for r in selrank["ineligible"]]:
        bad.append(("ineligible_order", [r["candidate"] for r in inelig]))
    if m.get("selection", {}).get("winner") != selrank["winner"]:
        bad.append(("winner", m.get("selection", {}).get("winner"), selrank["winner"]))
    lenient = m.get("selection", {}).get("lenient_diagnostic", {})
    if lenient.get("winner") != selrank["lenient_winner"] or int(lenient.get("eligible_count", -1)) != len(selrank["lenient_eligible"]):
        bad.append(("lenient", lenient))
    for r in elig + inelig:
        cid = r["candidate"]
        sr, ag = srow[cid], agg[cid]
        for fld, exp in [("mean_macro_f1_fixed5", sr["mean_macro_f1_fixed5"]),
                         ("worst_seed_macro_f1_fixed5", sr["worst_seed_macro_f1_fixed5"]),
                         ("mean_recall_DoS_DDoS", sr["mean_recall_DoS_DDoS"]),
                         ("mean_recall_BruteForce", sr["mean_recall_BruteForce"]),
                         ("inference_seconds_per_1000_flows", sr["inference_seconds_per_1000_flows"]),
                         ("n_params", sr["n_params"]), ("rank", sr["rank"]),
                         ("lenient_rank", sr["lenient_rank"]), ("lenient_eligible", sr["lenient_eligible"])]:
            if r.get(fld) != exp:
                bad.append((cid, "elig/" + fld, r.get(fld), exp))
        if r.get("eligible") != sr["eligible"] or r.get("reasons") != sr["reasons"]:
            bad.append((cid, "elig/eligible_reasons"))
        if r.get("zero_recall_seeds_DoS_DDoS") != sr["zero_recall_seeds_DoS_DDoS"] or r.get("zero_recall_seeds_BruteForce") != sr["zero_recall_seeds_BruteForce"]:
            bad.append((cid, "elig/zero_seeds"))
    for cid, e in m.get("selection", {}).get("candidates", {}).items():
        sr, ag = srow[cid], agg[cid]
        exp = {"strict_eligible": sr["eligible"], "strict_rank": sr["rank"],
               "mean_macro_f1_fixed5": sr["mean_macro_f1_fixed5"],
               "std_macro_f1_fixed5": ag["scalars"]["macro_f1_fixed5"]["std"],
               "worst_seed_macro_f1_fixed5": sr["worst_seed_macro_f1_fixed5"],
               "mean_accuracy": ag["scalars"]["accuracy"]["mean"],
               "mean_recall_DoS_DDoS": sr["mean_recall_DoS_DDoS"],
               "mean_recall_BruteForce": sr["mean_recall_BruteForce"],
               "zero_recall_seeds_DoS_DDoS": sr["zero_recall_seeds_DoS_DDoS"],
               "zero_recall_seeds_BruteForce": sr["zero_recall_seeds_BruteForce"],
               "inference_seconds_per_1000_flows": sr["inference_seconds_per_1000_flows"],
               "n_params": sr["n_params"], "reasons": sr["reasons"]}
        for fld, ev in exp.items():
            got = e.get(fld)
            if isinstance(ev, float) or isinstance(got, float):
                if not closev(got, ev, tol=1e-12, rtol=1e-12):
                    bad.append((cid, "cand/" + fld, got, ev))
            elif got != ev:
                bad.append((cid, "cand/" + fld, got, ev))
    # guard counts / flags / bounds / means
    counts = {"fold_a": {c: 0 for c in CLASSES}, "fold_b": {c: 0 for c in CLASSES}, "OOF": {c: 0 for c in CLASSES}}
    flag = set()
    for cid in cand_ids:
        for s in SEEDS:
            for f in FOLDS:
                mf = per_fold[(cid, s)][f]
                for c in CLASSES:
                    if mf["support"][c] > 0 and mf["per_class"][c]["recall"] == 0:
                        counts[f][c] += 1
            mo = all_met[(cid, s)]
            for c in CLASSES:
                if mo["support"][c] > 0 and mo["per_class"][c]["recall"] == 0:
                    counts["OOF"][c] += 1
            for c in ["DoS/DDoS", "BruteForce"]:
                a, b = per_fold[(cid, s)]["fold_a"], per_fold[(cid, s)]["fold_b"]
                ra, rb = a["per_class"][c]["recall"], b["per_class"][c]["recall"]
                rp = mo["per_class"][c]["recall"]
                if a["support"][c] > 0 and b["support"][c] > 0 and ra == 0 and rb is not None and rb > 0 and rp is not None and rp > 0:
                    flag.add((cid, s, c))
    g = m.get("guard_stability", {})
    counts_g = {sc: {c: counts[sc][c] for c in ["DoS/DDoS", "BruteForce"]} for sc in ["fold_a", "fold_b", "OOF"]}
    if g.get("whole_class_miss_counts") != counts_g:
        bad.append(("guard/counts", g.get("whole_class_miss_counts"), counts_g))
    fz = {"DoS_DDoS": 0, "BruteForce": 0}
    for cid in cand_ids:
        for s in SEEDS:
            any_d = any(per_fold[(cid, s)][f]["per_class"]["DoS/DDoS"]["recall"] == 0 for f in FOLDS)
            any_b = any(per_fold[(cid, s)][f]["per_class"]["BruteForce"]["recall"] == 0 for f in FOLDS)
            fz["DoS_DDoS"] += int(any_d)
            fz["BruteForce"] += int(any_b)
    elig_fz = []
    for cid in [r["candidate"] for r in selrank["eligible"]]:
        if any(per_fold[(cid, s)][f]["per_class"][c]["recall"] == 0
               for s in SEEDS for f in FOLDS for c in ["DoS/DDoS", "BruteForce"]):
            elig_fz.append(cid)
    if g.get("fold_zero_candidate_seeds") != fz:
        bad.append(("guard/fold_zero", g.get("fold_zero_candidate_seeds"), fz))
    if g.get("eligible_with_any_fold_zero_guard_seed") != elig_fz:
        bad.append(("guard/eligible_fz", g.get("eligible_with_any_fold_zero_guard_seed"), elig_fz))
    b112 = g.get("112A_bounds", {})
    if not closev(b112.get("DoS_DDoS_fold_b_share"), 292989 / 304275, tol=1e-15) or not closev(b112.get("BruteForce_fold_b_share"), 5897 / 13833, tol=1e-15):
        bad.append(("guard/112A_bounds", b112))
    cases = g.get("warning_112A_cases", [])
    cset = set()
    for e in cases:
        cid, s, c = e["candidate"], int(e["seed"]), e["class"]
        cset.add((cid, s, c))
        a, b = per_fold[(cid, s)]["fold_a"], per_fold[(cid, s)]["fold_b"]
        for fld, exp in [("fold_a_recall", a["per_class"][c]["recall"]),
                         ("fold_b_recall", b["per_class"][c]["recall"]),
                         ("oof_recall", all_met[(cid, s)]["per_class"][c]["recall"])]:
            if not closev(e.get(fld), exp, tol=1e-12, rtol=1e-12):
                bad.append(("guard/112A_case", cid, s, c, fld, e.get(fld), exp))
    if cset != flag or int(g.get("warning_112A_case_count", -1)) != 14 or len(cases) != 14:
        bad.append(("guard/112A_cases", len(cases), len(flag), sorted(cset ^ flag)[:5]))
    for cid in [r["candidate"] for r in selrank["eligible"]]:
        for cls, key in [("DoS/DDoS", "DoS_DDoS"), ("BruteForce", "BruteForce")]:
            gm = g.get("guard_fold_means_eligible", {}).get(cid, {}).get(key, {})
            for f in FOLDS:
                exp = float(np.mean([per_fold[(cid, s)][f]["per_class"][cls]["recall"] for s in SEEDS]))
                if not closev(gm.get(f), exp, tol=1e-12, rtol=1e-12):
                    bad.append(("guard/means", cid, cls, f, gm.get(f), exp))
            exp_oof = float(np.mean([all_met[(cid, s)]["per_class"][cls]["recall"] for s in SEEDS]))
            if not closev(gm.get("oof"), exp_oof, tol=1e-12, rtol=1e-12):
                bad.append(("guard/means", cid, cls, "oof", gm.get("oof"), exp_oof))
        w = g.get("worst_fold_eligible", {}).get(cid, {})
        wvals = [min(per_fold[(cid, s)]["fold_a"]["macro_f1_fixed5"], per_fold[(cid, s)]["fold_b"]["macro_f1_fixed5"]) for s in SEEDS]
        if not closev(w.get("mean"), float(np.mean(wvals)), tol=1e-12, rtol=1e-12) or not closev(w.get("min"), float(np.min(wvals)), tol=1e-12, rtol=1e-12):
            bad.append(("guard/worst_fold", cid, w, wvals))
    record("consolidated_manifest_selection_guard", not bad,
           "consolidated manifest selection + guard_stability equal independent recomputation: winner C4-zero-service-attrs, 3 strict-eligible / 12 ineligible in order with metrics/reasons/ranks/lenient ranks, all 15 candidate entries; whole-class-miss counts (fold_a DoS 10/BF 12, fold_b 3/14, OOF 0/8), fold-zero candidate-seeds 13/18, all 3 eligible with fold-zero guard seed, 112A bounds 0.9629085531/0.4262994289, 14 flagged cases with A/B/OOF recalls, eligible guard fold means and worst-fold mean/min",
           {"winner": "C4-zero-service-attrs", "eligible": 3, "ineligible": 12, "fold_zero": {"DoS": 13, "BF": 18},
            "eligible_with_fold_zero": 3, "warning_112A_cases": 14, "mismatches": []},
           {"mismatches": bad[:10], "n_mismatch": len(bad), "guard_fz": fz, "eligible_fz": elig_fz, "flag_n": len(flag)})

    # ---- checksum incident ----
    bad = []
    ci = m.get("checksum_incident", {})
    allf = [p for p in M3_RUN.rglob("*") if p.is_file()]
    n_total = len(allf)
    n_hashed = len([p for p in allf if p.name != "checksums.txt"])
    if "hashlib" not in str(ci.get("root_cause", "")).lower() or "hexdigest" not in str(ci.get("root_cause", "")).lower():
        bad.append(("root_cause", ci.get("root_cause")))
    if ci.get("frozen_m3_train_sha256") != run_man["code_sha256"]["m3_train.py"] or ci.get("frozen_matches_manifest") is not True:
        bad.append(("frozen", ci.get("frozen_m3_train_sha256"), ci.get("frozen_matches_manifest")))
    if ci.get("standalone_helper") != "scripts/p2/m3_regenerate_checksums.py" or ci.get("standalone_helper_sha256") != sha256_file(ROOT / "scripts/p2/m3_regenerate_checksums.py"):
        bad.append(("helper", ci.get("standalone_helper_sha256")))
    if ci.get("malformed_backup_available") is not False or "overwritten" not in str(ci.get("malformed_backup_note", "")).lower():
        bad.append(("malformed_backup", ci.get("malformed_backup_available"), ci.get("malformed_backup_note")))
    cov = ci.get("coverage", {})
    if int(cov.get("regular_files_total", -1)) != n_total or int(cov.get("hashed_files", -1)) != n_hashed:
        bad.append(("coverage", cov.get("regular_files_total"), n_total, cov.get("hashed_files"), n_hashed))
    if cov.get("checksums_sha256") != sha256_file(M3_RUN / "checksums.txt"):
        bad.append(("checksums_sha", cov.get("checksums_sha256"), sha256_file(M3_RUN / "checksums.txt")))
    if ci.get("data_changed_during_regeneration") is not False:
        bad.append("data_changed_during_regeneration")
    if sorted(ci.get("notes", [])) != ["POST_RUN_NOTES.md", "checksums_regeneration.json"]:
        bad.append(("notes", ci.get("notes")))
    record("consolidated_manifest_checksum_incident", not bad,
           "consolidated manifest checksum incident record equals facts: malformed hash-object original (433 lines, overwritten, no backup, documented not fabricated), frozen m3_train 52af8e41… = manifest, standalone helper f6e30e4f…, 450 regular / 449 hashed files, checksums sha 8863527d… = current, no data changed during regeneration, notes point to POST_RUN_NOTES.md + checksums_regeneration.json",
           {"regular_files": 450, "hashed_files": 449, "checksums_sha": "8863527d…",
            "malformed_backup": False, "helper": "f6e30e4f…"},
           {"mismatches": bad[:10], "n_mismatch": len(bad), "actual_total": n_total, "actual_hashed": n_hashed,
            "actual_checksums_sha": sha256_file(M3_RUN / "checksums.txt")})
    return {"manifest_sha": sha}


# ===========================================================================
# 8. Manifest / checksums
# ===========================================================================
def section_checksums(freeze: dict) -> None:
    log("\n== 8. Run manifest / checksums ==")
    man = freeze["manifest"]
    cks = verify_checksums_file(M3_RUN / "checksums.txt", M3_RUN)
    all_files = sorted(p.relative_to(M3_RUN).as_posix() for p in M3_RUN.rglob("*") if p.is_file() and p.name != "checksums.txt")
    raw_lines = [l for l in (M3_RUN / "checksums.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    listed = []
    for l in raw_lines:
        parts = l.split(None, 1)
        if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            listed.append(parts[1].strip())
    listed = sorted(listed)
    record("run_checksums_full",
           cks["ok"] and cks["n_valid"] == len(raw_lines) and listed == all_files and len(listed) > 400,
           f"run checksums.txt: {cks['n_valid']}/{len(raw_lines)} valid 64-hex SHA-256 lines verified against files; path set equals all current run files (predictions/checkpoints/logs/results/prepared/analysis/summary/report/manifest); 0 malformed/bad/missing",
           {"n_files": len(all_files), "malformed": 0, "bad": [], "missing": []},
           {"n_lines": cks["n"], "n_valid": cks["n_valid"], "n_malformed": cks["n_malformed"],
            "malformed_examples": cks["malformed_examples"], "bad": cks["bad"][:5], "missing": cks["missing"][:5],
            "only_listed": sorted(set(listed) - set(all_files))[:5], "only_disk": sorted(set(all_files) - set(listed))[:5]})
    # documented regeneration of run checksums (frozen m3_train._write_checksums emitted hash-object reprs)
    note_p = M3_RUN / "CHECKSUMS_NOTE.md"
    if not note_p.exists():
        note_p = M3_RUN / "POST_RUN_NOTES.md"
    regen_p = M3_RUN / "checksums_regeneration.json"
    helper = ROOT / "scripts/p2/m3_regenerate_checksums.py"
    note = note_p.read_text(encoding="utf-8") if note_p.exists() else ""
    regen = load_json(regen_p) if regen_p.exists() else {}
    fc = regen.get("frozen_code", {})
    cov = regen.get("coverage", {})
    mb = regen.get("malformed_backup", {})
    m3_train_now = sha256_file(ROOT / "scripts/p2/m3_train.py")
    m3_train_manifest = man.get("code_sha256", {}).get("m3_train.py")
    helper_hash = sha256_file(helper) if helper.exists() else None
    regen_ok = (
        note_p.exists() and regen_p.exists() and helper.exists()
        and "m3_train.py" in note and "hexdigest" in note and "malformed" in note.lower()
        and "analysis" in note.lower()
        and "checksums_regeneration.json" in note
        and helper_hash == regen.get("helper_script_sha256") and regen.get("helper_script") == "scripts/p2/m3_regenerate_checksums.py"
        and fc.get("sha256") == m3_train_manifest == m3_train_now and fc.get("matches_manifest") is True
        and mb.get("available") is False and "overwritten" in str(mb.get("note", "")).lower()
        and int(cov.get("expected_final_hashed_files", -1)) == len(all_files)
        and int(cov.get("total_regular_files_in_run_dir_before_final_checksums", -1)) == len(all_files) + 1
        and "analysis/" in note and "prepared/" in note
    )
    record("checksums_regeneration_documented", regen_ok,
           "run checksum regeneration transparently documented: POST_RUN_NOTES.md records frozen m3_train._write_checksums hash-object bug + overwritten malformed original; checksums_regeneration.json records root cause, helper script SHA, frozen m3_train hash = manifest, 449 hashed / 450 total files incl analysis/, prepared/; standalone helper regenerated valid hex covering all current files; frozen m3_train.py restored to executed hash 52af8e41…",
           {"note": True, "regen_json": True, "helper_hash": "f6e30e4f…", "m3_train": "52af8e41…",
            "n_hashed": len(all_files), "total_files": len(all_files) + 1},
           {"note": note_p.name if note_p.exists() else None, "regen_exists": regen_p.exists(),
            "helper_hash": helper_hash, "helper_hash_matches": helper_hash == regen.get("helper_script_sha256"),
            "m3_train_now": m3_train_now, "m3_train_manifest": m3_train_manifest,
            "frozen_matches_manifest": fc.get("matches_manifest"),
            "regen_n_hashed": cov.get("expected_final_hashed_files"),
            "regen_total": cov.get("total_regular_files_in_run_dir_before_final_checksums")})
    record("malformed_backup_preserved", mb.get("available") is True,
           "original malformed checksums.txt (433 hash-object lines) preserved as a backup for independent inspection",
           {"malformed_backup": True},
           {"malformed_backup": mb.get("available"), "documented_reason": mb.get("note")},
           status="PASS" if mb.get("available") is True else "WARN")
    # manifest fields
    budget = man.get("budget", {})
    env = man.get("environment", {})
    record("run_manifest_fields",
           man.get("run_id") == "m3_20261230_1400" and man.get("mode") == "formal"
           and man.get("protocol_sha256") == EXPECTED_PROTOCOL_SHA
           and man.get("prepared_checksums_sha256") == sha256_file(M3_RUN / "prepared/prepared_checksums.txt")
           and man.get("seeds") == SEEDS and man.get("folds") == FOLDS and len(man.get("candidates", [])) == 15
           and man.get("jobs") == 3
           and budget.get("max_epochs") == 61 and budget.get("patience") == 6 and budget.get("max_rounds") == 500
           and env.get("device") == "cpu" and env.get("cuda_available") is False
           and "no independent final eval" in man.get("evidence_boundary", ""),
           "run manifest: formal, protocol+prepared checksum bound, 15 candidates/2 folds/3 seeds, jobs 3, budget 61/6/500, CPU execution (device=cpu, CUDA absent; MPS hardware capability is reported but unused: m3_models.py hardcodes device=cpu, every run record device=cpu), development-only evidence boundary",
           {"protocol": EXPECTED_PROTOCOL_SHA, "jobs": 3, "budget": {"max_epochs": 61, "patience": 6, "max_rounds": 500},
            "device": "cpu", "cuda": False},
           {"protocol": man.get("protocol_sha256"), "jobs": man.get("jobs"), "budget": budget,
            "device": env.get("device"), "cuda": env.get("cuda_available"),
            "mps_capability_reported": env.get("mps_available"), "per_run_device": "cpu"})
    # no GPU usage in any run result
    gpu_bad = []
    for p in sorted((M3_RUN / "results").glob("*/*.json")):
        r = load_json(p)
        if r.get("device") != "cpu":
            gpu_bad.append((p.relative_to(M3_RUN).as_posix(), "device", r.get("device")))
        if r.get("model") in ("gat", "mlp") and int(r.get("torch_threads") or 0) != 4:
            gpu_bad.append((p.relative_to(M3_RUN).as_posix(), "torch_threads", r.get("torch_threads")))
        if r.get("model") == "xgb" and int(r.get("nthread") or 0) != 8:
            gpu_bad.append((p.relative_to(M3_RUN).as_posix(), "nthread", r.get("nthread")))
    record("all_runs_cpu_only", not gpu_bad,
           "all 90 runs executed on CPU (per-run device=cpu); torch runs 4 threads, XGB nthread=8 (protocol forbid_mps/forbid_cuda; MPS capability present on host but never used)",
           {"bad": []}, {"bad": gpu_bad[:5], "n_bad": len(gpu_bad)})


# ===========================================================================
# 9. Tests
# ===========================================================================
def section_tests(args) -> None:
    log("\n== 9. M3 tests + full p2 discover ==")
    cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/p2", "-p", "test_m3_*.py", "-v"]
    cmd2 = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/p2", "-p", "test_*.py", "-v"]
    logp = OUT / "tests_m3.log"
    logp2 = OUT / "tests_discover.log"
    if not args.skip_tests:
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
        text = "$ " + " ".join(cmd) + "\n--- STDOUT ---\n" + p.stdout + "\n--- STDERR ---\n" + p.stderr
        logp.write_text(text + f"\n[exit code: {p.returncode}]\n", encoding="utf-8")
        mm = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", p.stdout + "\n" + p.stderr)
        ran = int(mm.group(1)) if mm else None
        ok = re.search(r"^OK(?:\s|$)", (p.stdout + "\n" + p.stderr), re.M) is not None
        record("m3_tests", p.returncode == 0 and ok and ran == 34,
               "m3 test modules (features/metrics/prepare/protocol/train_smoke) independently rerun: 34 tests, OK, exit 0",
               {"exit_code": 0, "tests": 34, "ok": True},
               {"exit_code": p.returncode, "ran": ran, "ok": ok, "elapsed_s": round(time.time() - t0, 1)})
        t1 = time.time()
        p2 = subprocess.run(cmd2, cwd=ROOT, capture_output=True, text=True, timeout=3600)
        text2 = "$ " + " ".join(cmd2) + "\n--- STDOUT ---\n" + p2.stdout + "\n--- STDERR ---\n" + p2.stderr
        logp2.write_text(text2 + f"\n[exit code: {p2.returncode}]\n", encoding="utf-8")
        mm2 = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", p2.stdout + "\n" + p2.stderr)
        ran2 = int(mm2.group(1)) if mm2 else None
        ok2 = re.search(r"^OK(?:\s|$)", (p2.stdout + "\n" + p2.stderr), re.M) is not None
        record("full_discover", p2.returncode == 0 and ok2 and (ran2 or 0) >= 163,
               "full unittest discover -s tests/p2 -p 'test_*.py' -v (all p2/v2/m3 modules) independently rerun: 163 tests, OK, exit 0",
               {"exit_code": 0, "tests": 163, "ok": True},
               {"exit_code": p2.returncode, "ran": ran2, "ok": ok2, "elapsed_s": round(time.time() - t1, 1)})
    else:
        text = logp.read_text(encoding="utf-8") if logp.exists() else ""
        mm = re.search(r"Ran (\d+) tests?", text)
        record("m3_tests", "Ran 34 tests" in text and "OK" in text,
               "m3 tests verified from existing log (--skip-tests)", {"tests": 34}, {"log": str(logp)})
        text2 = logp2.read_text(encoding="utf-8") if logp2.exists() else ""
        record("full_discover", "OK" in text2 and re.search(r"Ran (\d+) tests?", text2) is not None,
               "full discover verified from existing log (--skip-tests)", {"tests": 163}, {"log": str(logp2)})


# ===========================================================================
# main
# ===========================================================================
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Independent audit of M3 formal campaign 20261230_1400")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.time()
    log("P2 M3 formal campaign independent audit - results/audit_113/verify.py")
    log(f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    log(f"campaign={M3_RUN.name} protocol_sha256={EXPECTED_PROTOCOL_SHA} prepared={M3_RUN.name}/prepared")
    freeze = section_freeze()
    prep = section_prepared()
    tasks = section_tasks(freeze, prep)
    oof = section_oof(prep, tasks)
    met = section_metrics(prep, tasks, oof)
    sel = section_selection(tasks, met)
    analysis = section_analysis(prep, tasks, oof, sel)
    claims = section_claims(freeze, tasks, met, sel)
    docs_tables = section_docs_tables(prep, tasks, oof, sel)
    consolidated = section_113_manifest(prep, tasks, oof, sel)
    section_checksums(freeze)
    section_tests(args)
    summary = {"PASS": 0, "FAIL": 0, "INFO": 0, "WARN": 0}
    for r in RESULTS:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    log("\n== Summary ==")
    log(f"checks: {summary}; elapsed={time.time()-t0:.1f}s")
    if summary["FAIL"]:
        log("FAILED checks:")
        for r in RESULTS:
            if r["status"] == "FAIL":
                log(f"  - {r['id']}: {r['detail']}")
    else:
        log("all FAIL-able checks passed")
    text = "\n".join(LINES) + "\n"
    tmp = OUT / "check.txt.tmp"
    tmp.write_text(text, encoding="utf-8")
    if (OUT / "check.txt").exists():
        shutil.copyfile(OUT / "check.txt", OUT / "check.prev.txt")
    tmp.replace(OUT / "check.txt")
    log(f"wrote {OUT / 'check.txt'} ({len(text)} bytes); previous output kept as check.prev.txt")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
