#!/usr/bin/env python3
"""Independent audit for docs/111: strict v2 target-window graph coverage.

Run from the repository root:
    .venv/bin/python -B results/audit_111/verify.py

Writes results/audit_111/check.txt atomically (previous output kept as
check.prev.txt) and exits 0 only if every FAIL-able check passes.
Reads only repository inputs/canonical artifacts; writes only under
results/audit_111/; never trains a model.

Independence: raw counts, 12h clock/availability, strict masks, target windows,
coverage gap, 303 target-window graphs (including full fingerprints, edges,
degrees, node features), host/service refits, 2-fold OOF keys/supports and
availability sensitivity are recomputed from the five raw CSVs, old
rows.csv.gz, M2 split_epochs.csv, the M3 fold table and saved raw 23-dim
payloads.  No scripts/p2/strict_v2.py, build_strict_v2.py, strict_v2_fold_cache.py
or time_precision_v2.py function is called; the raw/availability/graph/fit
helpers are the auditor's own code from results/audit_109/verify.py.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# --- canonical run dirs (override with CLI args) ---
RAW_RUN = ROOT / "results/p2/raw_labels_20261230_1058"
V1_STRICT = ROOT / "results/p2/m2_strict_20261230_1127"
V1_REPLAY = ROOT / "results/p2/m2_strict_20261230_1135"
V1_TIME = ROOT / "results/p2/time_precision_20261230_1134"
OLD_M2 = ROOT / "results/p2/m2_history_20261230_1023"
V2_STRICT = ROOT / "results/p2/m2_strict_v2_20261230_1337"
TIME_V2 = ROOT / "results/p2/time_precision_v2_20261230_1308"
FOLD_CACHE = None  # auto-detected non-dev foldcache run, or --fold-cache
V2_RAW = ROOT / "results/p2/raw_labels_20261230_1058"
M3_FOLDS = ROOT / "configs/p2/m3_folds.csv"
M3_PROTOCOL = ROOT / "configs/p2/m3_protocol.yaml"

# --- import the auditor's own independent helpers from the docs/109 audit ---
_spec = importlib.util.spec_from_file_location("audit109_verify", ROOT / "results/audit_109/verify.py")
a109 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a109)
sha256_file = a109.sha256_file
sha256_array = a109.sha256_array
sha256_keys = a109.sha256_keys
sha256_text = a109.sha256_text
load_json = a109.load_json
verify_checksums = a109.verify_checksums
read_x76_old_scored = a109.read_x76_old_scored
matrices_for_keys = a109.matrices_for_keys
fit_temporal_recompute = a109.fit_temporal_recompute
fit_flow76_recompute = a109.fit_flow76_recompute
fit_node_recompute = a109.fit_node_recompute
graph_from_positions = a109.graph_from_positions
aggregate_graph_recs = a109.aggregate_graph_recs
SESSIONS = a109.SESSIONS
SHORT = a109.SHORT
TCOLS23 = ["ss_prev15_count", "ss_prev15_windows", "ss_prev60_count", "ss_prev60_windows",
           "ss_last_gap", "ss_streak", "ss_gap_cv", "ds_prev15_count", "ds_prev15_windows",
           "ds_prev60_count", "ds_prev60_windows", "ds_last_gap", "ds_streak",
           "ds_prev15_extra_sum", "ds_gap_cv", "sd_prev15_count", "sd_prev15_windows",
           "sd_prev60_count", "sd_prev60_windows", "sd_last_gap", "sd_streak",
           "sh_prev15_windows", "sh_prev60_windows"]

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


def nz(d):
    return {k: v for k, v in d.items() if v != 0}


# ---------------------------------------------------------------------------
# 1. Frozen hashes, preservation of v1/raw/old-M2, v2 code identity
# ---------------------------------------------------------------------------
def section_hashes(args) -> None:
    log("\n== 1. Frozen hashes, v1/raw/old-M2 preservation, v2 code identity ==")
    runs = [
        ("raw_1058", RAW_RUN, 19),
        ("v1_strict_1127", V1_STRICT, 23),
        ("v1_replay_1135", V1_REPLAY, 23),
        ("v1_time_1134", V1_TIME, 24),
        ("old_m2_1023", OLD_M2, 34),
        ("v2_strict_1337", V2_STRICT, 1),
        ("time_v2_1308", TIME_V2, 1),
    ]
    if FOLD_CACHE is not None:
        runs.append(("fold_cache", FOLD_CACHE, 1))
    for key, run_dir, min_n in runs:
        if not run_dir.exists():
            record(f"checksums_{key}", False, f"run dir missing: {run_dir}", status="FAIL")
            continue
        r = verify_checksums(run_dir, key, min_n)
        expect_n = None
        if (run_dir / "manifest.json").exists():
            m = load_json(run_dir / "manifest.json")
            if isinstance(m.get("artifacts"), dict):
                expect_n = len(m["artifacts"]) + 2  # manifest + checksums
            elif isinstance(m.get("artifacts"), list):
                expect_n = len(m["artifacts"]) + 2
        n_ok = r["ok"] and (expect_n is None or r["n"] in (expect_n, expect_n - 1))
        record(f"checksums_{key}", n_ok,
               f"{r['n']} files checked (bad={r['bad']}; missing={r['missing']}; manifest expects ~{expect_n})",
               {"bad": [], "missing": []}, {"n": r["n"], "bad": r["bad"], "missing": r["missing"]})

    def check_map(cid, mapping, source):
        bad = []
        for rel, h in mapping.items():
            fp = ROOT / rel
            if not fp.exists():
                bad.append((rel, "missing"))
            elif sha256_file(fp) != h:
                bad.append((rel, f"{sha256_file(fp)} != {h}"))
        record(cid, not bad, f"current files vs {source}: {len(mapping)} hashes, mismatches={len(bad)}",
               {"mismatches": []}, {"mismatches": bad})

    v1_proto = load_json(V1_STRICT / "protocol.json")
    v1_time_proto = load_json(V1_TIME / "protocol.json")
    raw_manifest = load_json(RAW_RUN / "manifest.json")
    old_proto = load_json(OLD_M2 / "protocol.json")
    # v1 code/config unchanged (strict + time + raw + old M2)
    check_map("v1_code_hashes_strict", v1_proto["code_sha256_at_start"], "v1 1127 protocol")
    check_map("v1_code_hashes_time", v1_time_proto["code_sha256_at_start"], "v1 1134 protocol")
    old_code = dict(old_proto["code_sha256_at_start"])
    check_map("olds_code_hashes", old_code, "old M2 1023 protocol")
    raw_code = dict(raw_manifest.get("code_sha256", {}))
    raw_code.update(raw_manifest.get("new_code_sha256", {}))
    check_map("raw_code_hashes", raw_code, "raw 1058 manifest")
    # docs frozen (109/110/111/guide)
    docs = {
        "docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md": "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9",
        "docs/109-P2首轮独立复核与M3准入条件.md": "9d7f67770a248a76c4484829cb1effe7b6f8da45e700d444987733fa107c47c1",
        "docs/111-P2严格隔离复核与评分图覆盖审计.md": "353108322a606505d353a338b54c6a712850985b3c8f4be040bc21663ba3e82d",
    }
    check_map("docs_frozen", docs, "frozen guide/109/111 hashes")

    # v2 canonical identities
    v2_manifest = load_json(V2_STRICT / "manifest.json") if (V2_STRICT / "manifest.json").exists() else {}
    v2_proto = load_json(V2_STRICT / "protocol.json")
    time_v2_manifest = load_json(TIME_V2 / "manifest.json") if (TIME_V2 / "manifest.json").exists() else {}
    time_v2_proto = load_json(TIME_V2 / "protocol.json")
    check_map("v2_strict_code_hashes", v2_proto["code_sha256_at_start"], "canonical strict v2 protocol")
    check_map("v2_strict_manifest_hashes", v2_manifest.get("code_sha256", {}), "canonical strict v2 manifest")
    # time v2: build_strict_v2 snapshot may predate the report-only m3_rec fix; all files it actually uses must match
    tv2_code = dict(time_v2_proto["code_sha256_at_start"])
    pre_fix_build = tv2_code.pop("scripts/p2/build_strict_v2.py", None)
    check_map("time_v2_code_hashes", tv2_code, "time v2 protocol (excluding build_strict_v2 snapshot)")
    cur_build = sha256_file(ROOT / "scripts/p2/build_strict_v2.py")
    record("time_v2_build_snapshot_note",
           cur_build == v2_proto["code_sha256_at_start"]["scripts/p2/build_strict_v2.py"],
           "time v2 protocol snapshots build_strict_v2 as an earlier hash; time v2 only calls strict_v2.py CLI (hashes match) and canonical strict v2 uses the current fixed build_strict_v2",
           {"current_build": cur_build, "canonical_strict_v2": v2_proto["code_sha256_at_start"]["scripts/p2/build_strict_v2.py"]},
           {"time_v2_snapshot": pre_fix_build, "current": cur_build})
    tv2_man_code = dict(time_v2_manifest.get("code_sha256", {}))
    tv2_man_code.pop("scripts/p2/build_strict_v2.py", None)
    check_map("time_v2_manifest_hashes", tv2_man_code, "time v2 manifest (excluding build_strict_v2 snapshot)")
    if FOLD_CACHE is not None and (FOLD_CACHE / "protocol.json").exists():
        fc_proto = load_json(FOLD_CACHE / "protocol.json")
        check_map("foldcache_code_hashes", fc_proto.get("code_sha256_at_start", {}), "fold cache protocol")

    # canonical status / no training / no commit
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    record("canonical_v2_ids",
           V2_STRICT.name.endswith("_" + str(v2_proto.get("run_id")))
           and v2_manifest.get("status") == "completed"
           and v2_manifest.get("training_runs") == 0
           and v2_manifest.get("model_training") is False
           and time_v2_proto.get("run_id") == "20261230_1308"
           and time_v2_manifest.get("status") == "ok"
           and time_v2_manifest.get("training_runs") == 0,
           "canonical strict v2 run completed with training_runs=0; canonical time v2 1308 ok with training_runs=0",
           {"strict_run": str(V2_STRICT.name), "time_run": "20261230_1308", "training_runs": 0},
           {"strict_run": v2_proto.get("run_id"), "strict_status": v2_manifest.get("status"),
            "time_run": time_v2_proto.get("run_id"), "time_status": time_v2_manifest.get("status")})
    record("git_head_unchanged", head == "9f877fef4a39b259485d3ffc67479cfde6d7f1b5",
           "git HEAD unchanged at 9f877fe (no commit by v2 fixes/audit)", "9f877fef4a39b259485d3ffc67479cfde6d7f1b5", head)


# ---------------------------------------------------------------------------
# 2. Independent raw layer, baseline availability, strict scored set
# ---------------------------------------------------------------------------
def section_raw(ctx) -> None:
    log("\n== 2. Independent raw layer + baseline availability + strict scored keys ==")
    old = pd.read_csv(a109.OLD_ROWS)
    old["fi"] = old["file"].map({s: i for i, s in enumerate(SESSIONS)})
    old["rec"] = old["record"].astype(np.int64)
    old_records_by_fi = {fi: set(g["rec"].tolist()) for fi, g in old.groupby("fi")}
    raw = a109.raw_pass(old_records_by_fi)
    obs = raw["obs"]
    stats = raw["stats"]
    N = len(obs["rec"])
    dup = a109.analyze_duplicates_and_labels(obs)
    ds = dup["stats"]
    record("raw_counts",
           stats["raw_rows"] == 2109792 and stats["blank_rows"] == 288602
           and stats["nonblank_rows"] == 1821190 and stats["seconds_nonzero"] == 0,
           "raw rows / blank / observations / nonzero-seconds from five CSVs",
           {"raw_rows": 2109792, "blank": 288602, "obs": 1821190, "seconds_nonzero": 0},
           {"raw_rows": stats["raw_rows"], "blank": stats["blank_rows"],
            "obs": stats["nonblank_rows"], "seconds_nonzero": stats["seconds_nonzero"]})
    record("raw_duplicates_labels",
           ds["duplicate_exact_groups"] == 14 and ds["duplicate_extra_rows"] == 25
           and ds["canonical"] == 1821165 and ds["scorable"] == 1821154
           and ds["label_valid_rows"] == 1821179 and ds["label_conflict_groups"] == 0
           and ds["label_missing_in_obs_valid"] == 0 and ds["label_out_of_scope_rows"] == 11,
           "exact duplicate groups 14/25 extras; canonical 1,821,165; scorable 1,821,154; labels valid 1,821,179; conflict/missing 0; out-of-scope 11",
           {"dups": 14, "extras": 25, "canonical": 1821165, "scorable": 1821154,
            "valid": 1821179, "conflict": 0, "missing_obs": 0, "oos": 11},
           {"dups": ds["duplicate_exact_groups"], "extras": ds["duplicate_extra_rows"],
            "canonical": ds["canonical"], "scorable": ds["scorable"],
            "valid": ds["label_valid_rows"], "conflict": ds["label_conflict_groups"],
            "missing_obs": ds["label_missing_in_obs_valid"], "oos": ds["label_out_of_scope_rows"]})
    # old keys match raw observations
    key = obs["fi"].astype(np.int64) * 10_000_000 + obs["rec"]
    old_key = old["fi"].to_numpy(np.int64) * 10_000_000 + old["rec"].to_numpy(np.int64)
    pos = pd.Index(key).get_indexer(old_key)
    matched = pos >= 0
    op = pos[matched]
    old_matched = old.loc[matched].reset_index(drop=True)
    record("old_keys_match",
           int(matched.sum()) == 704738 and len(old) == 704738
           and int(np.sum(old_matched["y"].to_numpy() != dup["y"][op])) == 0
           and int(dup["canonical"][op].sum()) == 704738,
           "704,738 frozen old scoring keys all matched to raw observations, canonical, y identical",
           {"old": 704738, "matched": 704738, "y_mismatch": 0},
           {"old": len(old), "matched": int(matched.sum()),
            "y_mismatch": int(np.sum(old_matched["y"].to_numpy() != dup["y"][op])),
            "canonical": int(dup["canonical"][op].sum())})
    log(f"  raw pass: rows={stats['raw_rows']} obs={N} dups={ds['duplicate_exact_groups']}/{ds['duplicate_extra_rows']}")

    lookup = a109.build_epoch_lookup()
    old_pos_mask = np.zeros(N, dtype=bool)
    old_pos_mask[op] = True
    variants = {}
    for name, off in a109.TIME_OFFSETS_US.items():
        avail = a109.availability_ns(obs, off)
        flags = a109.assign_epochs(obs, lookup, avail_ns=avail)
        ms = a109.strict_masks(obs, flags)
        scored = old_pos_mask & dup["canonical"] & dup["label_valid"] & (~dup["conflict"]) & ms["valid"] & ms["strict_keep"]
        variants[name] = {"avail": avail, "flags": flags, "ms": ms, "scored": scored,
                          "scored_pos": np.flatnonzero(scored)}
    base = variants["minute_start"]
    our_pos = base["scored_pos"]
    our_rid = obs["row_id_of_pos"][our_pos]
    oo = np.argsort(our_rid)
    our_pos, our_rid = our_pos[oo], our_rid[oo]
    our_keys = [(SHORT[int(obs["fi"][p])], int(obs["rec"][p])) for p in our_pos]
    record("strict_scored_set",
           len(our_pos) == 703736
           and {sp: int(((old_matched["split"].astype(str).to_numpy() == sp) & base["ms"]["strict_keep"][op]).sum())
                for sp in ["train", "val", "test"]} == {"train": 201051, "val": 222284, "test": 280401}
           and sha256_keys(our_keys) == "31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829"
           and int(base["ms"]["strict_keep"].sum()) == 1820035,
           "independent baseline strict scored set: 201,051/222,284/280,401 = 703,736; context kept 1,820,035; key hash matches v1",
           {"scored": 703736, "by_split": {"train": 201051, "val": 222284, "test": 280401},
            "context_kept": 1820035, "key_sha256": "31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829"},
           {"scored": len(our_pos),
            "by_split": {sp: int(((old_matched["split"].astype(str).to_numpy() == sp)
                                   & base["ms"]["strict_keep"][op]).sum()) for sp in ["train", "val", "test"]},
            "context_kept": int(base["ms"]["strict_keep"].sum()), "key_sha256": sha256_keys(our_keys)})

    # v2 strict_scored_keys.csv.gz: exact match to independent set and v1
    keys_v2 = pd.read_csv(V2_STRICT / "strict_scored_keys.csv.gz")
    keys_v1 = pd.read_csv(V1_STRICT / "strict_scored_keys.csv.gz")
    mis = {}
    if len(keys_v2) == len(our_pos):
        k2 = keys_v2.sort_values("row_id").reset_index(drop=True)
        mis["row_id"] = int((k2["row_id"].to_numpy() != our_rid).sum())
        mis["session"] = int((k2["session"].astype(str).to_numpy() != np.array([k[0] for k in our_keys], dtype=object)).sum())
        mis["record"] = int((k2["record"].to_numpy() != np.array([k[1] for k in our_keys], dtype=np.int64)).sum())
        mis["split_start"] = int((k2["split_start"].astype(str).to_numpy() != base["flags"]["start_epoch"][our_pos].astype(str)).sum())
        mis["avail_window"] = int((pd.to_datetime(k2["avail_window"]).to_numpy(dtype="datetime64[ns]").astype(np.int64) != base["avail"][our_pos]).sum())
        mis["y"] = int((k2["y"].to_numpy() != dup["y"][our_pos]).sum())
    else:
        mis["rows"] = len(keys_v2) - len(our_pos)
    record("v2_scored_keys_csv", all(v == 0 for v in mis.values()) and len(keys_v2) == len(our_pos)
           and len(keys_v1) == 703736,
           "v2 strict_scored_keys.csv.gz equals independent strict scored set row-by-row (scored mask unchanged from v1)",
           {"rows": 703736, "mismatches": {}}, {"rows": len(keys_v2), "mismatches": mis})
    sc = load_json(V2_STRICT / "sample_counts.json")
    record("v2_sample_counts",
           sc["scored_strict"]["total"] == 703736
           and sc["scored_strict"]["by_split"] == {"train": 201051, "val": 222284, "test": 280401}
           and sc["scored_strict"]["key_sha256"] == "31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829"
           and sc["context_kept"]["total"] == 1820035 and sc["context_kept"]["canonical"] == 1820010
           and sc["scored_excluded"]["total"] == 1002 and sc["context_kept"]["context_only_duplicates"] == 25,
           "v2 sample_counts: strict scored 703,736; context kept 1,820,035; scored excluded 1,002; same as v1",
           {"scored": 703736, "context": 1820035, "scored_excluded": 1002},
           {"scored": sc["scored_strict"]["total"], "context": sc["context_kept"]["total"],
            "scored_excluded": sc["scored_excluded"]["total"]})

    ctx.update({"obs": obs, "dup": dup, "old": old, "old_matched": old_matched, "op": op,
                "old_pos_mask": old_pos_mask, "lookup": lookup, "variants": variants,
                "our_pos": our_pos, "our_rid": our_rid, "our_keys": our_keys, "our_scored": base["scored"],
                "N": N, "raw": raw})


# ---------------------------------------------------------------------------
# 3. Independent target windows + coverage gap (fixed 3-split, all 3 offsets)
# ---------------------------------------------------------------------------
def derive_our_targets(ctx, variant: str):
    """Independently derive unique (session, avail_window) target windows from scored keys."""
    obs = ctx["obs"]
    dup = ctx["dup"]
    v = ctx["variants"][variant]
    pos = v["scored_pos"]
    sess = np.array(SHORT, dtype=object)[obs["fi"][pos]]
    av = v["avail"][pos]
    st = obs["start_win_ns"][pos]
    split = v["flags"]["start_epoch"][pos].astype(str)
    y = dup["y"][pos]
    df = pd.DataFrame({"session": sess, "avail_ns": av, "start_ns": st, "split": split, "y": y})
    df["delayed"] = df["avail_ns"] != df["start_ns"]
    g = df.groupby(["session", "avail_ns"], sort=False).agg(
        n_scored=("split", "size"), n_delayed=("delayed", "sum"),
        n_epochs=("split", "nunique"), epoch=("split", "first")).reset_index()
    if not (g["n_epochs"] == 1).all():
        raise RuntimeError("target window spans multiple epochs")
    g = g.drop(columns=["n_epochs"])
    order = {s: i for i, s in enumerate(pd.unique(a109.pd.read_csv(a109.SPLIT_EPOCHS)["session"]))}
    g["_so"] = g["session"].map(order)
    g = g.sort_values(["_so", "avail_ns"], kind="stable").drop(columns=["_so"]).reset_index(drop=True)
    g["target_order"] = np.arange(len(g), dtype=np.int64)
    g["window_start"] = pd.to_datetime(g["avail_ns"])
    return g, df


def section_targets(ctx) -> None:
    log("\n== 3. Independent target windows, coverage gap, delayed flow placement ==")
    obs = ctx["obs"]
    dup = ctx["dup"]
    ep = pd.read_csv(a109.SPLIT_EPOCHS)
    ep["window_start"] = pd.to_datetime(ep["window_start"])
    ep["win_ns"] = ep["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    old_wins = ep[ep["scored"].astype(bool)]
    old_set = set(zip(old_wins["session"].astype(str), old_wins["win_ns"].astype(np.int64)))
    split_map = {(str(r.session), int(r.win_ns)): str(r.split_epoch) for r in ep.itertuples()}

    tgt, rows = derive_our_targets(ctx, "minute_start")
    counts = {str(k): int(v) for k, v in tgt["epoch"].value_counts().to_dict().items()}
    record("target_windows_counts",
           len(tgt) == 303 and counts == {"train": 144, "val": 49, "test": 110},
           "independent target (session, avail_window) windows from final scored keys: 144/49/110 = 303",
           {"total": 303, "by_split": {"train": 144, "val": 49, "test": 110}},
           {"total": len(tgt), "by_split": counts})
    # target windows CSV row-by-row
    tw = pd.read_csv(V2_STRICT / "target_windows.csv")
    tw["window_start"] = pd.to_datetime(tw["window_start"])
    tw["avail_ns"] = tw["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    tw = tw.sort_values("target_order").reset_index(drop=True)
    tw_mis = {}
    if len(tw) == len(tgt):
        tw_mis["target_order"] = int((tw["target_order"].to_numpy() != tgt["target_order"].to_numpy()).sum())
        tw_mis["session"] = int((tw["session"].astype(str).to_numpy() != tgt["session"].astype(str).to_numpy()).sum())
        tw_mis["window_start"] = int((tw["avail_ns"].to_numpy() != tgt["avail_ns"].to_numpy()).sum())
        tw_mis["epoch"] = int((tw["epoch"].astype(str).to_numpy() != tgt["epoch"].astype(str).to_numpy()).sum())
        exp_frozen = [split_map[(s, w)] for s, w in zip(tgt["session"], tgt["avail_ns"])]
        tw_mis["frozen_split"] = int((tw["frozen_split"].astype(str).to_numpy() != np.array(exp_frozen, dtype=object)).sum())
        exp_old = np.array([(s, w) in old_set for s, w in zip(tgt["session"], tgt["avail_ns"])], dtype=bool)
        tw_mis["old_start_scored"] = int((tw["old_start_scored"].astype(bool).to_numpy() != exp_old).sum())
        tw_mis["n_scored"] = int((tw["n_scored"].to_numpy() != tgt["n_scored"].to_numpy()).sum())
        tw_mis["n_delayed"] = int((tw["n_delayed"].to_numpy() != tgt["n_delayed"].to_numpy()).sum())
    else:
        tw_mis["rows"] = len(tw) - len(tgt)
    record("target_windows_csv", all(v == 0 for v in tw_mis.values()),
           "target_windows.csv equals independent target window list (all fields incl. n_scored/n_delayed/old_start_scored)",
           {"rows": 303, "mismatches": {}}, {"rows": len(tw), "mismatches": tw_mis})

    # coverage gap v1: scored flows whose avail_window is not an old start-window scored graph
    rows = rows.copy()
    rows["old_graph"] = [(s, int(w)) in old_set for s, w in zip(rows["session"], rows["avail_ns"])]
    gap = rows[~rows["old_graph"]]
    gap_by_split = {str(k): int(v) for k, v in gap.groupby("split").size().items()}
    gap_by_class = {}
    for sp in ["train", "val", "test"]:
        gg = gap[gap["split"] == sp]
        if len(gg):
            gap_by_class[sp] = {a109.CLASSES[int(y)]: int(c) for y, c in gg["y"].value_counts().sort_index().items()}
    gap_win = gap.groupby(["session", "avail_ns", "split"], sort=False).size().reset_index(name="n")
    gap_win_by_split = {str(k): int(v) for k, v in gap_win.groupby("split").size().items()}
    added = set(zip(tgt["session"], tgt["avail_ns"])) - old_set
    dropped = old_set - set(zip(tgt["session"], tgt["avail_ns"]))
    delayed = int(rows["delayed"].sum())
    record("v1_coverage_gap",
           len(gap) == 19348 and gap_by_split == {"train": 517, "val": 18399, "test": 432}
           and gap_by_class == {"train": {"Normal": 513, "Scan": 4},
                                "val": {"Normal": 1284, "DoS/DDoS": 17115},
                                "test": {"Normal": 432}}
           and len(gap_win) == 19 and gap_win_by_split == {"train": 9, "val": 6, "test": 4}
           and len(added) == 19 and len(dropped) == 0 and delayed == 167724,
           "v1 gap independently reproduced: 19,348 scored flows without start-window graph (517/18,399/432), 19 windows (9/6/4), classes Normal/Scan/DoS; 19 added target windows, 0 old dropped; delayed scored flows 167,724",
           {"gap_flows": 19348, "by_split": {"train": 517, "val": 18399, "test": 432},
            "missing_windows": 19, "added_targets": 19, "dropped_old": 0,
            "by_class": {"train": {"Normal": 513, "Scan": 4},
                         "val": {"Normal": 1284, "DoS/DDoS": 17115}, "test": {"Normal": 432}}},
           {"gap_flows": len(gap), "by_split": gap_by_split, "missing_windows": len(gap_win),
            "missing_by_split": gap_win_by_split, "added_targets": len(added), "dropped_old": len(dropped),
            "by_class": gap_by_class, "delayed": delayed})
    cg = load_json(V2_STRICT / "coverage_gap.json")
    record("coverage_gap_json",
           cg["v1_start_window_marker"]["graph_windows"] == 284
           and cg["v1_start_window_marker"]["by_frozen_split"] == {"test": 106, "train": 135, "val": 43}
           and cg["v2_target_window_marker"]["target_windows"] == 303
           and cg["v2_target_window_marker"]["by_epoch"] == {"test": 110, "train": 144, "val": 49}
           and cg["v2_target_window_marker"]["added_vs_v1"] == 19
           and cg["v2_target_window_marker"]["dropped_vs_v1"] == 0
           and cg["v2_target_window_marker"]["old_start_windows_not_target"] == []
           and cg["coverage_gap_v1"]["scored_flows_without_start_window_graph"] == 19348
           and cg["coverage_gap_v1"]["missing_windows"] == 19
           and cg["coverage_gap_v2"]["scored_flows_without_target_graph"] == 0
           and cg["delayed_scored_flows"]["avail_window_ne_start_window"] == delayed
           and cg["delayed_scored_flows"]["gap_subset_moved_to_unscored_start_window"] == 19348,
           "coverage_gap.json matches independent v1 gap / v2 target coverage / delayed flow accounting",
           {"v1_graphs": 284, "v2_targets": 303, "gap_flows": 19348, "gap_windows": 19,
            "v2_missing": 0, "delayed": delayed},
           {"v1_graphs": cg["v1_start_window_marker"]["graph_windows"],
            "v2_targets": cg["v2_target_window_marker"]["target_windows"],
            "gap_flows": cg["coverage_gap_v1"]["scored_flows_without_start_window_graph"],
            "gap_windows": cg["coverage_gap_v1"]["missing_windows"],
            "v2_missing": cg["coverage_gap_v2"]["scored_flows_without_target_graph"],
            "delayed": cg["delayed_scored_flows"]["avail_window_ne_start_window"]})
    # delayed flows are never moved back: every scored flow's target graph is at its avail_window,
    # and its start window is recorded only as metadata (not used as graph key when different).
    target_set = set(zip(tgt["session"], tgt["avail_ns"]))
    delayed_rows = rows[rows["delayed"]]
    moved_back = sum(1 for s, w in zip(delayed_rows["session"], delayed_rows["avail_ns"])
                     if (s, int(w)) not in target_set)
    gap_targeted = sum(1 for s, w in zip(gap["session"], gap["avail_ns"]) if (s, int(w)) in target_set)
    record("delayed_not_moved_back",
           moved_back == 0 and gap_targeted == len(gap) and int(tgt["n_delayed"].sum()) == delayed,
           "every delayed scored flow is assigned to a target graph at its avail_window (not its start window); n_delayed sum equals delayed rows",
           {"moved_back": 0, "gap_targeted": 19348, "n_delayed_sum": delayed},
           {"moved_back": moved_back, "gap_targeted": gap_targeted, "n_delayed_sum": int(tgt["n_delayed"].sum())})

    # time-assumption target counts (same generator under 3 offsets)
    tc = load_json(V2_STRICT / "time_assumption_coverage.json")
    exp = {"minute_start": {"train": 144, "val": 49, "test": 110},
           "minute_mid": {"train": 150, "val": 53, "test": 114},
           "minute_end": {"train": 150, "val": 52, "test": 113}}
    got = {}
    for name in ["minute_start", "minute_mid", "minute_end"]:
        tg, _ = derive_our_targets(ctx, name)
        got[name] = {str(k): int(v) for k, v in tg["epoch"].value_counts().to_dict().items()}
        got[name + "_total"] = int(len(tg))
        if name == "minute_start":
            continue
    record("time_target_counts",
           all(got[n] == exp[n] for n in exp)
           and got["minute_start_total"] == 303 and got["minute_mid_total"] == 317 and got["minute_end_total"] == 315
           and all(tc[n]["target_windows_by_split"] == exp[n] for n in exp)
           and tc["minute_start"]["v1_gap_flows"] == 19348
           and tc["minute_mid"]["v1_gap_flows"] == 20973
           and tc["minute_end"]["v1_gap_flows"] == 66002
           and tc["minute_end"]["old_start_windows_dropped"] == 2,
           "independent target windows under minute_mid/minute_end: 150/53/114 (317) and 150/52/113 (315); time_assumption_coverage.json matches",
           {"minute_start": [144, 49, 110], "minute_mid": [150, 53, 114], "minute_end": [150, 52, 113]},
           {"minute_start": got["minute_start"], "minute_mid": got["minute_mid"],
            "minute_end": got["minute_end"],
            "totals": [got["minute_start_total"], got["minute_mid_total"], got["minute_end_total"]]})

    # 2-fold OOF independent reconciliation (used by build_strict_v2 m3_rec, verified again from fold cache)
    fold = pd.read_csv(M3_FOLDS)
    fold["window_start"] = pd.to_datetime(fold["window_start"])
    fold_ns = fold["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    fold_map = {(str(s), int(w)): str(f) for s, w, f in zip(fold["session"], fold_ns, fold["fold"])}
    # fold of a scored row's start and avail windows
    om = ctx["old_matched"]
    om_fi = om["fi"].to_numpy(np.int64)
    om_rec = om["rec"].to_numpy(np.int64)
    start_ep = ctx["variants"]["minute_start"]["flags"]["start_epoch"][ctx["op"]]
    av_ns = ctx["variants"]["minute_start"]["avail"][ctx["op"]]
    start_win_ns = ctx["obs"]["start_win_ns"][ctx["op"]]
    sess_om = np.array(SHORT, dtype=object)[om_fi]
    start_fold = np.array([fold_map.get((s, int(w))) for s, w in zip(sess_om, start_win_ns)], dtype=object)
    avail_fold = np.array([fold_map.get((s, int(w))) for s, w in zip(sess_om, av_ns)], dtype=object)
    oof_keep = (start_fold == avail_fold) & pd.notna(avail_fold)
    ctx["fold_map"] = fold_map
    ctx["fold"] = fold
    ctx["m3"] = {"start_fold": start_fold, "avail_fold": avail_fold, "oof_keep": oof_keep,
                 "om_sess": sess_om, "om_fi": om_fi, "om_rec": om_rec,
                 "start_win_ns": start_win_ns, "av_ns": av_ns, "om_y": om["y"].to_numpy(np.int64)}
    n_oof = int(oof_keep.sum())
    by_fold = {f: int(((avail_fold == f) & oof_keep).sum()) for f in ["fold_a", "fold_b"]}
    y_oof = om["y"].to_numpy(np.int64)[oof_keep]
    sup = {a109.CLASSES[i]: int((y_oof == i).sum()) for i in range(5)}
    record("m3_oof_independent",
           n_oof == 704192 and by_fold == {"fold_a": 227699, "fold_b": 476493}
           and sup == {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275, "BruteForce": 13833, "WebAttack": 2117}
           and int((~oof_keep).sum()) == 546,
           "independent M3 2-fold OOF from raw avail + fold table: 704,192 keys (227,699 / 476,493), 546 old scoring keys lost, supports match frozen OOF",
           {"oof": 704192, "by_fold": {"fold_a": 227699, "fold_b": 476493}, "supports": sup, "lost": 546},
           {"oof": n_oof, "by_fold": by_fold, "supports": sup, "lost": int((~oof_keep).sum())})
    ctx["m3"].update({"n_oof": n_oof, "by_fold": by_fold, "supports": sup})


# ---------------------------------------------------------------------------
# 4. Strict v2: target-window graphs, host/service refit, temporal/flow identity,
#    supervised-node export, invariance
# ---------------------------------------------------------------------------
def build_graphs(obs, ctx, variant: str, windows: pd.DataFrame, scored_mask: np.ndarray):
    """Independently rebuild graphs for target windows (all strict-visible flows)."""
    v = ctx["variants"][variant]
    ms = v["ms"]
    avail = v["avail"]
    strict_keep = ms["strict_keep"]
    pos = np.flatnonzero(strict_keep)
    fi = obs["fi"][pos].astype(np.int64)
    av = avail[pos]
    key = av + fi * 10 ** 18
    order = np.argsort(key, kind="stable")
    key, pos = key[order], pos[order]
    uniq, starts = np.unique(key, return_index=True)
    ends = np.r_[starts[1:], len(key)]
    groups = {int(k): pos[a:b] for k, a, b in zip(uniq, starts, ends)}
    dup = ctx["dup"]
    old_pos_mask = ctx["old_pos_mask"]
    out = []
    for row in windows.itertuples():
        fi_i = SHORT.index(str(row.session))
        w_ns = int(row.avail_ns)
        idx = groups.get(w_ns + fi_i * 10 ** 18, np.empty(0, dtype=np.int64))
        idx_s = idx[np.argsort(obs["row_id_of_pos"][idx], kind="stable")]
        g = graph_from_positions(obs, idx_s, str(row.session), pd.Timestamp(row.window_start), str(row.epoch))
        sup = scored_mask[idx_s]
        ctxm = ~sup
        rec = {
            "session": str(row.session), "avail_ns": w_ns, "window_start": pd.Timestamp(row.window_start),
            "epoch": str(row.epoch), "target_order": int(row.target_order),
            "n_flows": int(len(idx_s)), "n_supervised": int(sup.sum()),
            "n_context": int(ctxm.sum()),
            "n_hosts": g["n_hosts"], "n_services": g["n_services"],
            "graph_fingerprint": g["graph_fingerprint"], "flow_keys_sha256": g["flow_keys_sha256"],
            "edges_sha256": g["edges_sha256"], "degree_sha256": g["degree_sha256"],
            "host_x_sha256": g["host_x_sha256"], "service_x_sha256": g["service_x_sha256"],
            "host_x": g["host_x"], "service_x": g["service_x"], "hosts": g["hosts"], "services": g["services"],
            "records": g["records"], "idx": idx_s,
            "context_only_duplicates": int((~dup["canonical"][idx_s][ctxm]).sum()),
            "label_invalid": int((~dup["label_valid"][idx_s][ctxm]).sum()),
            "label_conflict": int((dup["conflict"][idx_s][ctxm]).sum()),
            "unscored_canonical": int((~old_pos_mask[idx_s][ctxm]).sum()),
            "context_only_supervised": int((~dup["canonical"][idx_s][sup]).sum()),
        }
        out.append(rec)
    return out


def section_v2(ctx) -> None:
    log("\n== 4. Strict v2 target-window graphs, host/service refit, temporal/flow identity, supervision ==")
    obs = ctx["obs"]
    dup = ctx["dup"]
    base = ctx["variants"]["minute_start"]
    our_pos = ctx["our_pos"]
    our_rid = ctx["our_rid"]
    our_keys = ctx["our_keys"]
    our_scored = ctx["our_scored"]

    # ---- artifacts ----
    tw = pd.read_csv(V2_STRICT / "target_windows.csv")
    tw["window_start"] = pd.to_datetime(tw["window_start"])
    tw["avail_ns"] = tw["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    tw = tw.sort_values("target_order").reset_index(drop=True)
    tg_csv = pd.read_csv(V2_STRICT / "target_window_graphs.csv")
    tg_csv["window_start"] = pd.to_datetime(tg_csv["window_start"])
    gf_csv = pd.read_csv(V2_STRICT / "graph_fingerprints_v2.csv")
    gf_csv["window_start"] = pd.to_datetime(gf_csv["window_start"])
    align_json = load_json(V2_STRICT / "scoring_graph_alignment.json")
    tf_json = load_json(V2_STRICT / "temporal_flow_v1_equality.json")
    hs_json = load_json(V2_STRICT / "host_service_v1_vs_v2.json")
    fba = load_json(V2_STRICT / "fit_before_after.json")
    fbacsv = pd.read_csv(V2_STRICT / "fit_before_after.csv")
    fit2 = np.load(V2_STRICT / "fit_stats_v2.npz", allow_pickle=True)
    v1fit = np.load(V1_STRICT / "fit_stats.npz", allow_pickle=True)
    v1_pre = np.load(ROOT / "results/activity_clock/activity/preprocess_stats.npz", allow_pickle=True)
    old_fit = np.load(OLD_M2 / "fit_stats.npz", allow_pickle=True)
    pert = load_json(V2_STRICT / "perturbation_check.json")
    labinv = load_json(V2_STRICT / "label_invariance_strict.json")
    iso = load_json(V2_STRICT / "isolation_assertions.json")
    manifest = load_json(V2_STRICT / "manifest.json")
    check_table = pd.read_csv(V2_STRICT / "check_table.csv")

    # ---- rebuild all 303 target-window graphs ----
    t0 = time.time()
    graphs = build_graphs(obs, ctx, "minute_start", tw, our_scored)
    log(f"  rebuilt {len(graphs)} target-window graphs in {time.time()-t0:.1f}s")
    by_win = {(g["session"], g["avail_ns"]): g for g in graphs}
    # target_window_graphs.csv + graph_fingerprints_v2.csv field comparison
    tg_mis = defaultdict(int)
    gf_mis = defaultdict(int)
    for r in tg_csv.itertuples():
        g = by_win.get((str(r.session), int(pd.Timestamp(r.window_start).value)))
        if g is None:
            tg_mis["missing_window"] += 1
            continue
        exp = {"scope": "fit_train" if g["epoch"] == "train" else "aux_val_test",
               "epoch": g["epoch"], "n_flows": g["n_flows"], "n_supervised": g["n_supervised"],
               "n_context": g["n_context"], "n_hosts": g["n_hosts"], "n_services": g["n_services"],
               "graph_fingerprint": g["graph_fingerprint"], "flow_keys_sha256": g["flow_keys_sha256"],
               "edges_sha256": g["edges_sha256"], "degree_sha256": g["degree_sha256"],
               "host_x_sha256": g["host_x_sha256"], "service_x_sha256": g["service_x_sha256"]}
        for k, v in exp.items():
            if str(getattr(r, k)) != str(v):
                tg_mis[k] += 1
    for r in gf_csv.itertuples():
        g = by_win.get((str(r.session), int(pd.Timestamp(r.window_start).value)))
        if g is None:
            gf_mis["missing_window"] += 1
            continue
        exp = {"scope": "fit_train" if g["epoch"] == "train" else "aux_val_test",
               "epoch": g["epoch"], "n_flows": g["n_flows"], "n_hosts": g["n_hosts"],
               "n_services": g["n_services"], "graph_fingerprint": g["graph_fingerprint"],
               "flow_keys_sha256": g["flow_keys_sha256"], "edges_sha256": g["edges_sha256"],
               "degree_sha256": g["degree_sha256"], "host_x_sha256": g["host_x_sha256"],
               "service_x_sha256": g["service_x_sha256"]}
        for k, v in exp.items():
            if str(getattr(r, k)) != str(v):
                gf_mis[k] += 1
    record("v2_target_graphs_rebuilt",
           len(graphs) == 303 and len(tg_csv) == 303 and len(gf_csv) == 303
           and not tg_mis and not gf_mis,
           "all 303 v2 target-window graphs rebuilt independently from raw endpoints: n_flows/n_supervised/n_context/n_hosts/n_services, full fingerprint, flow/edge/degree/host_x/service_x hashes match target_window_graphs.csv and graph_fingerprints_v2.csv",
           {"windows": 303, "tg_mismatches": {}, "gf_mismatches": {}},
           {"windows": len(graphs), "tg_rows": len(tg_csv), "gf_rows": len(gf_csv),
            "tg_mismatches": dict(tg_mis), "gf_mismatches": dict(gf_mis)})

    # ---- completeness: every target graph contains ALL strict-visible flows at avail_window ----
    kept_all = obs["strict_keep"] if "strict_keep" in obs else None
    strict_keep = base["ms"]["strict_keep"]
    kept_by_win = defaultdict(int)
    for fi_i in range(len(SHORT)):
        m = strict_keep & (obs["fi"] == fi_i)
        for a, c in zip(*np.unique(base["avail"][m], return_counts=True)):
            kept_by_win[(fi_i, int(a))] = int(c)
    comp_bad = []
    for g in graphs:
        fi_i = SHORT.index(g["session"])
        exp = kept_by_win.get((fi_i, g["avail_ns"]), 0)
        if g["n_flows"] != exp:
            comp_bad.append((g["session"], str(g["window_start"]), exp, g["n_flows"]))
    record("v2_graph_completeness",
           not comp_bad and len(graphs) == 303,
           "every target-window graph contains ALL strict-kept observations visible at that avail_window (n_flows == strict-visible count); no context flow dropped",
           {"mismatched_windows": 0, "windows": 303}, {"mismatched_windows": len(comp_bad), "first": comp_bad[:3]})
    # context/unlabeled are not supervised: n_context = n_flows - scored-at-window; counts
    ctx_tot = {k: int(sum(g[k] for g in graphs)) for k in
               ["n_flows", "n_supervised", "n_context", "context_only_duplicates", "label_invalid",
                "label_conflict", "unscored_canonical", "context_only_supervised"]}
    record("v2_context_excluded_from_supervision",
           ctx_tot["n_flows"] == 838485 and ctx_tot["n_supervised"] == 703736
           and ctx_tot["n_context"] == 134749 and ctx_tot["context_only_supervised"] == 0
           and ctx_tot["context_only_duplicates"] == 6 and ctx_tot["label_invalid"] == 0
           and ctx_tot["label_conflict"] == 0 and ctx_tot["unscored_canonical"] == 134749
           and ctx_tot["n_flows"] - ctx_tot["n_supervised"] == ctx_tot["n_context"],
           "context/unlabeled/duplicate nodes stay graph nodes but are never supervised: 838,485 nodes = 703,736 supervised + 134,749 context (6 context-only duplicates); context_only_supervised=0",
           {"graph_nodes": 838485, "supervised": 703736, "context": 134749,
            "context_only_duplicates": 6, "context_only_supervised": 0}, ctx_tot)
    record("v2_readme_alignment_context",
           align_json["context"]["graph_nodes_total"] == ctx_tot["n_flows"]
           and align_json["context"]["n_context_nodes"] == ctx_tot["n_context"]
           and align_json["context"]["context_only_duplicates"] == ctx_tot["context_only_duplicates"]
           and align_json["context"]["label_invalid"] == ctx_tot["label_invalid"]
           and align_json["context"]["label_conflict"] == ctx_tot["label_conflict"]
           and align_json["context"]["unscored_canonical"] == ctx_tot["unscored_canonical"]
           and align_json["context_only_supervised"] == 0,
           "scoring_graph_alignment.json context counts equal independent target-graph classification",
           {"graph_nodes_total": ctx_tot["n_flows"], "n_context_nodes": ctx_tot["n_context"],
            "context_only_duplicates": ctx_tot["context_only_duplicates"]},
           {"graph_nodes_total": align_json["context"]["graph_nodes_total"],
            "n_context_nodes": align_json["context"]["n_context_nodes"],
            "context_only_duplicates": align_json["context"]["context_only_duplicates"]})

    # ---- host/service v2 refit on 144 training target-window graphs ----
    fit_graphs = [g for g in graphs if g["epoch"] == "train"]
    host_raw = np.concatenate([g["host_x"].astype(np.float64) for g in fit_graphs], axis=0)
    svc_raw = np.concatenate([g["service_x"].astype(np.float64) for g in fit_graphs], axis=0)
    host_fit = fit_node_recompute(host_raw)
    svc_fit = fit_node_recompute(svc_raw)
    record("v2_host_service_refit",
           len(fit_graphs) == 144 and host_fit["n"] == 28679 and svc_fit["n"] == 35345
           and int(fit2["host_n"]) == 28679 and int(fit2["service_n"]) == 35345
           and int(v1fit["host_n"]) == 27418 and int(v1fit["service_n"]) == 31733,
           "host/service v2 refit on 144 train target graphs: host 28,679 / service 35,345 rows (v1 27,418 / 31,733)",
           {"host_n": 28679, "service_n": 35345, "v1_host_n": 27418, "v1_service_n": 31733},
           {"host_n": host_fit["n"], "service_n": svc_fit["n"],
            "npz_host_n": int(fit2["host_n"]), "npz_service_n": int(fit2["service_n"])})
    v2_checks = {
        "host_mean": host_fit["mean"], "host_scale": host_fit["scale"], "host_median": host_fit["median"],
        "service_mean": svc_fit["mean"], "service_scale": svc_fit["scale"], "service_median": svc_fit["median"],
    }
    hsd = {k: float(np.max(np.abs(np.asarray(fit2[k], dtype=np.float64) - np.asarray(v, dtype=np.float64))))
           for k, v in v2_checks.items()}
    record("v2_fit_stats_npz_host_service", all(v <= 1e-9 for v in hsd.values()),
           "independent v2 host/service mean/scale/median match fit_stats_v2.npz (<=1e-9)",
           {"max_abs_diffs": {k: 0.0 for k in hsd}}, {"max_abs_diffs": hsd})
    # compare host_service_v1_vs_v2.json: n, mean/scale/median arrays and abs/max diffs
    hs_mis = []
    for grp_name, v2fit, v1keys, v2keys, cols in [
        ("host", host_fit, ("host_mean", "host_scale", "host_median"), None,
         ["log1p_degree", "degree"]),
        ("service", svc_fit, ("service_mean", "service_scale", "service_median"), None,
         ["log1p_port", "protocol", "log1p_degree"]),
    ]:
        v1m = np.asarray(v1fit[v1keys[0]], dtype=np.float64)
        v1s = np.asarray(v1fit[v1keys[1]], dtype=np.float64)
        v1med = np.asarray(v1fit[v1keys[2]], dtype=np.float64) if v1keys[2] in v1fit.files else None
        h = hs_json["groups"][grp_name]
        if h["v2_n"] != v2fit["n"] or h["v1_n"] != int(v1fit["host_n" if grp_name == "host" else "service_n"]):
            hs_mis.append((grp_name, "n", h["v2_n"], v2fit["n"]))
        for stat, arr, v1arr in [("mean", v2fit["mean"], v1m), ("scale", v2fit["scale"], v1s)]:
            if not np.allclose(h[stat]["v2"], arr, atol=1e-9) or not np.allclose(h[stat]["v1"], v1arr, atol=1e-9):
                hs_mis.append((grp_name, stat, "arrays"))
            if abs(h[stat]["max_abs_diff"] - float(np.max(np.abs(arr - v1arr)))) > 1e-9:
                hs_mis.append((grp_name, stat, "max_abs_diff", h[stat]["max_abs_diff"],
                               float(np.max(np.abs(arr - v1arr)))))
        if v1med is not None:
            if not np.allclose(h["median"]["v2"], v2fit["median"], atol=1e-9) or not np.allclose(h["median"]["v1"], v1med, atol=1e-9):
                hs_mis.append((grp_name, "median", "arrays"))
    record("v2_host_service_v1_vs_v2_json", not hs_mis,
           "host_service_v1_vs_v2.json matches independent v1/v2 node arrays, n, mean/scale/median and max|delta| (host mean 5.373552/scale 359.1888; service mean 0.155/scale ...; all changed vs v1)",
           {"mismatches": 0}, {"mismatches": hs_mis[:8], "n": len(hs_mis)})

    # ---- temporal / flow76 identity to v1 ----
    payload = np.load(TIME_V2 / "strict_minute_start/strict_features.npz", allow_pickle=True)
    feats = payload["features"]
    payload_rid = payload["row_id"]
    pos_by_rid = np.argsort(obs["row_id_of_pos"])
    our_sess_rid = np.array(SHORT, dtype=object)[obs["fi"]][pos_by_rid]
    our_rec_rid = obs["rec"][pos_by_rid]
    align = {
        "row_id": int(np.sum(payload_rid != np.arange(len(obs["rec"])))),
        "session": int(np.sum(payload["session"].astype(str) != our_sess_rid)),
        "record": int(np.sum(payload["record"].astype(np.int64) != our_rec_rid)),
        "strict_keep": int(np.sum(payload["strict_keep"].astype(bool) != base["ms"]["strict_keep"][pos_by_rid])),
        "split_start": int(np.sum(payload["split_start"].astype(str) != base["flags"]["start_epoch"][pos_by_rid].astype(str))),
    }
    record("v2_payload_alignment", all(v == 0 for v in align.values()),
           "time v2 minute_start raw 23-dim payload aligns to independent row/session/record/strict_keep/split over all 1,821,190 rows",
           {k: 0 for k in align}, align)
    feats_p = np.ascontiguousarray(feats)
    v1_payload = np.load(V1_TIME / "strict_minute_start/strict_features.npz", allow_pickle=True)
    record("v2_history_payload_equals_v1",
           sha256_array(feats_p) == sha256_array(np.ascontiguousarray(v1_payload["features"]))
           and int(np.sum(payload["strict_keep"].astype(bool) != v1_payload["strict_keep"].astype(bool))) == 0,
           "v2 raw history payload (23 dims, all rows) bit-identical to v1 1134 minute_start payload",
           {"features_sha256": sha256_array(np.ascontiguousarray(v1_payload["features"]))},
           {"v2_sha256": sha256_array(feats_p), "v1_sha256": sha256_array(np.ascontiguousarray(v1_payload["features"]))})
    # derive log1p indices from config
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/p2/features_strict_v2.yaml").read_text(encoding="utf-8"))
    tcols = list(fit2.get("feature_names", [])) if "feature_names" in fit2.files else None
    if tcols is None:
        # strict_analysis feature names from time v2 minute_start
        tcols = load_json(TIME_V2 / "strict_minute_start/strict_analysis.json").get("feature_names", [])
    if len(tcols) != 23:
        tcols = list(TCOLS23)
    log_cols = cfg["history"]["log1p_columns"]
    log_idx = np.array([tcols.index(c) for c in log_cols], dtype=np.int64)
    # our train rows (same as v1: 201,051, split train), sorted by row_id
    our_split = base["flags"]["start_epoch"][our_pos].astype(str)
    tr = our_split == "train"
    tr_rid = our_rid[tr]
    feats_fit = np.ascontiguousarray(feats[tr_rid])
    y_fit = dup["y"][our_pos[tr]].astype(np.int64)
    temporal = fit_temporal_recompute(feats_fit, log_idx)
    # x76 reread from raw for old scored rows; map to our train keys
    old_matched = ctx["old_matched"]
    op = ctx["op"]
    feats_cols, store = read_x76_old_scored(old_matched)
    old_keys = [(int(fi), int(rec)) for fi, rec in zip(old_matched["fi"].to_numpy(), old_matched["rec"].to_numpy())]
    x_old_all = matrices_for_keys(store, old_keys, len(feats_cols))
    old_key_index = pd.Index(old_matched["fi"].to_numpy(np.int64) * 10_000_000 + old_matched["rec"].to_numpy(np.int64))
    tr_key = old_matched["fi"].to_numpy(np.int64)[0:0]  # placeholder
    tr_pos = our_pos[tr]
    tr_fi = obs["fi"][tr_pos].astype(np.int64)
    tr_rec = obs["rec"][tr_pos].astype(np.int64)
    tr_old_idx = old_key_index.get_indexer(tr_fi * 10_000_000 + tr_rec)
    x_fit = x_old_all[tr_old_idx]
    flow = fit_flow76_recompute(x_fit.astype(np.float32))
    # fingerprints
    fp = {
        "fit_sample_keys_sha256": sha256_keys([(SHORT[int(fi)], int(rc)) for fi, rc in zip(tr_fi, tr_rec)]),
        "temporal_raw_sha256": sha256_array(feats_fit),
        "temporal_std_sha256": sha256_array(temporal["std"]),
        "flow_raw_sha256": sha256_array(x_fit.astype(np.float32)),
        "flow_std_sha256": sha256_array(flow["std"]),
        "y_fit_sha256": sha256_array(y_fit),
    }
    exp_fp = {"fit_sample_keys_sha256": "a28515656e3599f3ec5caec796a9bc7611cdfad5e044cd6577fb536fb545d5e8",
              "temporal_raw_sha256": "0e21b0aabad2bdee811d9e8fdf5b1411da880dfea4488409fcd09b63d944edc2",
              "temporal_std_sha256": "d96636f09aa0f6c604796110edc9b2723356616782857f19d0c472a2a6e1f585",
              "flow_raw_sha256": "3f18aa154613d17b0f06e2af1e8ea6b031b9d733d655f2e3b9bf9d9081b8a6d1",
              "flow_std_sha256": "c8e18e8ab5e87dcc428f4ccc87f8d51e29bb4acc3708a0a81c277a5b729e1223",
              "y_fit_sha256": "24e84ddb7049c6b5324ae2d849850f52a6862d1df77a788386af30d3446ac9b1"}
    record("v2_temporal_flow_identity",
           all(fp[k] == exp_fp[k] for k in exp_fp)
           and temporal["n"] == 201051 and flow["n"] == 201051
           and all(abs(float(np.max(np.abs(np.asarray(fit2[k], dtype=np.float64) - np.asarray(v, dtype=np.float64)))) <= 1e-9)
                   for k, v in {"temporal_mean": temporal["mean"], "temporal_scale": temporal["scale"],
                                "temporal_median_log1p": temporal["median_log1p"],
                                "flow_median": flow["median"], "flow_mean": flow["mean"],
                                "flow_scale": flow["scale"]}.items())
           and all(np.array_equal(np.asarray(fit2[k]), np.asarray(v1fit[k]))
                   for k in ["temporal_mean", "temporal_scale", "temporal_median_log1p",
                             "flow_median", "flow_mean", "flow_scale"])
           and all(np.array_equal(np.asarray(fit2["v1_" + k]), np.asarray(v1fit[k]))
                   for k in ["temporal_mean", "temporal_scale", "flow_median", "flow_mean", "flow_scale"])
           and bool(tf_json["all_equal"])
           and all(tf_json["fingerprints"][k]["equal"] for k in tf_json["fingerprints"]),
           "v2 temporal 23 / flow76 fits and fit fingerprints are bit-identical to v1 1127 (same 201,051 train rows, same payload, same hashes; n=201,051; flow missing/fallback identical)",
           {"n": 201051, "fingerprints_equal_to_v1": exp_fp, "all_equal": True},
           {"n": [temporal["n"], flow["n"]], "fingerprints": fp,
            "tf_all_equal": tf_json["all_equal"]})

    # ---- v2 fit_stats_v2 vs v1 arrays + fit_before_after (old M2 reference) ----
    record("v2_fit_stats_v1_fields",
           int(fit2["v1_host_n"]) == 27418 and int(fit2["v1_service_n"]) == 31733
           and int(fit2["v1_temporal_n"]) == 201051 and int(fit2["target_windows_total"]) == 303
           and int(fit2["target_windows_fit"]) == 144 and int(fit2["target_windows_aux"]) == 159
           and int(fit2["supervised_rows"]) == 703736 and int(fit2["scored_keys"]) == 703736,
           "fit_stats_v2 targets/v1 reference fields: targets 303=144+159; supervised/scored 703,736; v1 n 27,418/31,733/201,051",
           {"targets": [303, 144, 159], "supervised": 703736, "scored": 703736},
           {"targets": [int(fit2["target_windows_total"]), int(fit2["target_windows_fit"]), int(fit2["target_windows_aux"])],
            "supervised": int(fit2["supervised_rows"]), "scored": int(fit2["scored_keys"])})
    # fit_before_after summary vs old M2 refs
    old_t_mean = np.asarray(old_fit["online_mean"], dtype=np.float64)
    old_t_scale = np.asarray(old_fit["online_scale"], dtype=np.float64)
    old_flow_med = np.asarray(v1_pre["median"], dtype=np.float64)
    old_flow_mean = np.asarray(v1_pre["flow_mean"], dtype=np.float64)
    old_flow_scale = np.asarray(v1_pre["flow_scale"], dtype=np.float64)
    old_host_mean = np.asarray(v1_pre["host_mean"], dtype=np.float64)
    old_host_scale = np.asarray(v1_pre["host_scale"], dtype=np.float64)
    old_svc_mean = np.asarray(v1_pre["service_mean"], dtype=np.float64)
    old_svc_scale = np.asarray(v1_pre["service_scale"], dtype=np.float64)
    old_pre_t_mean = np.asarray(v1_pre["temporal_mean"], dtype=np.float64)
    old_pre_t_scale = np.asarray(v1_pre["temporal_scale"], dtype=np.float64)
    old_host_med = dict(zip(fbacsv[(fbacsv.group == "host") & (fbacsv.stat == "median")]["column"],
                            fbacsv[(fbacsv.group == "host") & (fbacsv.stat == "median")]["old_value"]))
    old_svc_med = dict(zip(fbacsv[(fbacsv.group == "service") & (fbacsv.stat == "median")]["column"],
                           fbacsv[(fbacsv.group == "service") & (fbacsv.stat == "median")]["old_value"]))
    old_host_med_arr = np.array([old_host_med["log1p_degree"], old_host_med["degree"]], dtype=np.float64)
    old_svc_med_arr = np.array([old_svc_med["log1p_port"], old_svc_med["protocol"], old_svc_med["log1p_degree"]], dtype=np.float64)
    our_diffs = {
        "temporal.mean": float(np.max(np.abs(old_t_mean - temporal["mean"]))),
        "temporal.scale": float(np.max(np.abs(old_t_scale - temporal["scale"]))),
        "temporal.median_log1p": float(np.max(np.abs(np.asarray(v1fit["before_temporal_median_log1p"], dtype=np.float64) - np.asarray(temporal["median_log1p"])))),
        "flow76.median": float(np.max(np.abs(old_flow_med - flow["median"]))),
        "flow76.mean": float(np.max(np.abs(old_flow_mean - flow["mean"]))),
        "flow76.scale": float(np.max(np.abs(old_flow_scale - flow["scale"]))),
        "host.mean": float(np.max(np.abs(old_host_mean - host_fit["mean"]))),
        "host.scale": float(np.max(np.abs(old_host_scale - host_fit["scale"]))),
        "host.median": float(np.max(np.abs(old_host_med_arr - host_fit["median"]))),
        "service.mean": float(np.max(np.abs(old_svc_mean - svc_fit["mean"]))),
        "service.scale": float(np.max(np.abs(old_svc_scale - svc_fit["scale"]))),
        "service.median": float(np.max(np.abs(old_svc_med_arr - svc_fit["median"]))),
        "temporal_old_preprocess_reference.mean": float(np.max(np.abs(old_pre_t_mean - temporal["mean"]))),
        "temporal_old_preprocess_reference.scale": float(np.max(np.abs(old_pre_t_scale - temporal["scale"]))),
    }
    rep_diffs = {k: v["max_abs_diff"] for k, v in fba["summary"].items() if k in our_diffs}
    fba_mis = {}
    for k in our_diffs:
        if k.endswith(".median") or k == "temporal.median_log1p":
            tol = 1e-6
        elif k.startswith("host.") or k.startswith("service."):
            tol = 1e-7  # old host/service reference recomputed from old graphs vs stored preprocess differs <=8.3e-9/6.6e-9
        else:
            tol = 1e-9
        if k not in rep_diffs or abs(our_diffs[k] - rep_diffs[k]) > tol:
            fba_mis[k] = {"recomputed": our_diffs[k], "reported": rep_diffs.get(k), "tol": tol}
    record("v2_fit_before_after",
           not fba_mis and len(our_diffs) == len(rep_diffs) == 14,
           "v2 fit_before_after.json summary (old M2 reference) recomputed: temporal/flow unchanged, host/service new with n 28,679/35,345; 14 rows match",
           {"mismatches": {}, "reported": rep_diffs}, {"mismatches": fba_mis})

    # ---- supervised nodes export vs strict scoring keys ----
    sup_df = pd.read_csv(V2_STRICT / "supervised_nodes.csv.gz")
    pred_df = pd.read_csv(V2_STRICT / "prediction_key_manifest.csv.gz")
    sup_cols = list(sup_df.columns)
    sup_df["avail_ns"] = pd.to_datetime(sup_df["avail_window"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    cols_expected = ["target_order", "split", "avail_window", "session", "file", "record", "row_id",
                     "y", "y_graph", "node_index", "n_window_nodes", "n_window_supervised",
                     "window_key", "graph_fingerprint", "graph_scope"]
    record("v2_supervised_schema",
           sup_cols == cols_expected and list(pred_df.columns) == cols_expected
           and len(sup_df) == 703736 and len(pred_df) == 703736,
           "supervised_nodes.csv.gz and prediction_key_manifest.csv.gz: expected 15 columns, 703,736 rows each",
           {"columns": cols_expected, "rows": 703736},
           {"sup_columns": sup_cols, "pred_columns": list(pred_df.columns),
            "sup_rows": len(sup_df), "pred_rows": len(pred_df)})
    # key equality with independent scored set
    sup_keys = list(zip(sup_df["session"].astype(str).tolist(), sup_df["record"].astype(np.int64).tolist()))
    our_key_set = set(our_keys)
    sup_key_set = set(sup_keys)
    record("v2_supervised_keys_vs_scored",
           len(sup_key_set) == 703736 and len(sup_keys) == 703736
           and sup_key_set == our_key_set
           and len(our_key_set - sup_key_set) == 0 and len(sup_key_set - our_key_set) == 0,
           "supervised nodes exported from actual target graphs equal independent strict scoring keys: missing=0, extra=0, duplicate=0 (703,736 unique)",
           {"missing": 0, "extra": 0, "duplicate": 0, "unique": 703736},
           {"missing": len(our_key_set - sup_key_set), "extra": len(sup_key_set - our_key_set),
            "duplicate": len(sup_keys) - len(sup_key_set), "unique": len(sup_key_set)})
    # per-row field checks: build independent lookup for scored keys
    key_to_our = {k: i for i, k in enumerate(our_keys)}
    idx_our = np.array([key_to_our.get(k, -1) for k in sup_keys], dtype=np.int64)
    ok_idx = idx_our >= 0
    s_pos = our_pos[idx_our[ok_idx]]
    sup_ok = sup_df.iloc[np.flatnonzero(ok_idx)].reset_index(drop=True)
    mis = {}
    mis["split"] = int((sup_ok["split"].astype(str).to_numpy() != base["flags"]["start_epoch"][s_pos].astype(str)).sum())
    mis["avail_window"] = int((sup_ok["avail_ns"].to_numpy() != base["avail"][s_pos]).sum())
    mis["y"] = int((sup_ok["y"].to_numpy() != dup["y"][s_pos]).sum())
    mis["y_graph"] = int((sup_ok["y_graph"].to_numpy() != dup["y"][s_pos]).sum())
    mis["row_id"] = int((sup_ok["row_id"].to_numpy() != obs["row_id_of_pos"][s_pos]).sum())
    mis["file"] = int((sup_ok["file"].astype(str).to_numpy() != np.array(SESSIONS, dtype=object)[obs["fi"][s_pos]]).sum())
    mis["record"] = int((sup_ok["record"].to_numpy() != obs["rec"][s_pos]).sum())
    # target_order / window / graph fields from our target window + graph
    tw_map = {(s, int(w)): int(o) for s, w, o in zip(tw["session"], tw["avail_ns"], tw["target_order"])}
    exp_to = np.array([tw_map[(s, int(w))] for s, w in zip(sup_ok["session"].astype(str), sup_ok["avail_ns"])], dtype=np.int64)
    mis["target_order"] = int((sup_ok["target_order"].to_numpy() != exp_to).sum())
    exp_wk = [f"{s}|{pd.Timestamp(int(w))}" for s, w in zip(sup_ok["session"].astype(str), sup_ok["avail_ns"])]
    mis["window_key"] = int((sup_ok["window_key"].astype(str).to_numpy() != np.array(exp_wk, dtype=object)).sum())
    exp_fp = [by_win[(s, int(w))]["graph_fingerprint"] for s, w in zip(sup_ok["session"].astype(str), sup_ok["avail_ns"])]
    mis["graph_fingerprint"] = int((sup_ok["graph_fingerprint"].astype(str).to_numpy() != np.array(exp_fp, dtype=object)).sum())
    exp_nn = [by_win[(s, int(w))]["n_flows"] for s, w in zip(sup_ok["session"].astype(str), sup_ok["avail_ns"])]
    exp_ns = [by_win[(s, int(w))]["n_supervised"] for s, w in zip(sup_ok["session"].astype(str), sup_ok["avail_ns"])]
    mis["n_window_nodes"] = int((sup_ok["n_window_nodes"].to_numpy() != np.array(exp_nn)).sum())
    mis["n_window_supervised"] = int((sup_ok["n_window_supervised"].to_numpy() != np.array(exp_ns)).sum())
    exp_scope = ["fit_train" if sp == "train" else "aux_val_test" for sp in sup_ok["split"].astype(str)]
    mis["graph_scope"] = int((sup_ok["graph_scope"].astype(str).to_numpy() != np.array(exp_scope, dtype=object)).sum())
    mis["node_index_bad"] = int(((sup_ok["node_index"].to_numpy() < 0)
                                 | (sup_ok["node_index"].to_numpy() >= sup_ok["n_window_nodes"].to_numpy())).sum())
    # duplicate node_index per window
    dup_node = sup_ok.groupby(["window_key", "node_index"]).size()
    mis["duplicate_node_index"] = int((dup_node > 1).sum())
    record("v2_supervised_fields",
           all(v == 0 for v in mis.values()),
           "every supervised node: split==start/avail epoch, avail_window==independent avail, y, row_id, file/record, target_order, window_key, graph fingerprint, node_index bounds, window node/supervised counts, scope all match independent rebuild",
           {"mismatches": {}, "cross_partition": 0, "avail_window_mismatch": 0},
           {"mismatches": mis})
    # cross-partition: every supervised node's split equals grid split of its avail window
    grid_split = {}
    ep = pd.read_csv(a109.SPLIT_EPOCHS)
    ep["window_start"] = pd.to_datetime(ep["window_start"])
    for r in ep.itertuples():
        grid_split[(str(r.session), int(pd.Timestamp(r.window_start).value))] = str(r.split_epoch)
    cp = sum(1 for s, w, sp in zip(sup_ok["session"].astype(str), sup_ok["avail_ns"], sup_ok["split"].astype(str))
             if grid_split.get((s, int(w))) != sp)
    record("v2_supervised_cross_partition", cp == 0,
           "cross-partition supervised nodes: split != grid/availability epoch of its target window = 0",
           {"cross_partition": 0}, {"cross_partition": cp})
    # supports (split x class) expected vs supervised
    exp_sup = {}
    for sp in ["train", "val", "test"]:
        for i, cls in enumerate(a109.CLASSES):
            exp_sup[f"{sp}|{cls}"] = int(((base["flags"]["start_epoch"][our_pos].astype(str) == sp) & (dup["y"][our_pos] == i)).sum())
    got_sup = {f"{sp}|{cls}": int(((sup_df["split"].astype(str) == sp) & (sup_df["y"].to_numpy() == i)).sum())
               for sp in ["train", "val", "test"] for i, cls in enumerate(a109.CLASSES)}
    exp_by_split = {sp: int((base["flags"]["start_epoch"][our_pos].astype(str) == sp).sum()) for sp in ["train", "val", "test"]}
    got_by_split = {sp: int((sup_df["split"].astype(str) == sp).sum()) for sp in ["train", "val", "test"]}
    record("v2_supports_identical",
           exp_sup == got_sup and exp_by_split == got_by_split and align_json["supports_identical"] is True
           and align_json["by_split_identical"] is True
           and align_json["expected_supports"] == exp_sup and align_json["supervised_supports"] == got_sup
           and align_json["expected_by_split"] == exp_by_split and align_json["supervised_by_split"] == got_by_split,
           "per-class/per-split supports of supervised export identical to strict scoring keys (train/val/test = 201,051/222,284/280,401; class supports match)",
           {"by_split": exp_by_split, "supports": exp_sup},
           {"by_split": got_by_split, "equal": exp_sup == got_sup})
    record("v2_scoring_graph_alignment_json",
           align_json["n_scored_keys"] == 703736
           and align_json["n_supervised_nodes_from_graphs"] == 703736
           and align_json["n_supervision_eligible_graph_nodes"] == 703736
           and align_json["missing"] == 0 and align_json["extra_candidates"] == 0
           and align_json["extra_supervised"] == 0 and align_json["duplicate"] == 0
           and align_json["cross_partition"] == 0 and align_json["avail_window_mismatch"] == 0
           and align_json["split_mismatch"] == 0 and align_json["y_mismatch"] == 0
           and align_json["missing_examples"] == [] and align_json["extra_examples"] == [],
           "scoring_graph_alignment.json: missing=extra_supervised=extra_candidates=duplicate=cross_partition=avail/split/y mismatch=0",
           {"missing": 0, "extra": 0, "duplicate": 0, "cross_partition": 0},
           {k: align_json.get(k) for k in ["n_scored_keys", "n_supervised_nodes_from_graphs", "missing",
                                           "extra_candidates", "extra_supervised", "duplicate",
                                           "cross_partition", "avail_window_mismatch", "split_mismatch", "y_mismatch"]})
    # prediction manifest identical to supervised nodes
    pred_same = (len(pred_df) == len(sup_df)
                 and all(pred_df[c].equals(sup_df[c]) for c in cols_expected))
    record("v2_prediction_key_manifest", pred_same,
           "prediction_key_manifest.csv.gz content identical to supervised_nodes.csv.gz (all 15 columns / 703,736 rows, same order); one canonical prediction key entry per scored flow",
           {"rows": 703736, "identical": True},
           {"rows": len(pred_df), "identical": pred_same})
    # delayed rows supervised at avail window (not moved back)
    delayed_mask = sup_df["avail_ns"].to_numpy() != obs["start_win_ns"][s_pos].astype(np.int64)
    record("v2_delayed_supervised_at_avail",
           int(delayed_mask.sum()) == 167724,
           "all 167,724 delayed scored flows are supervised in the graph of their avail_window (avail_window != flow_start_window; none moved back to start window)",
           {"delayed_supervised": 167724}, {"delayed_supervised": int(delayed_mask.sum())})
    # every supervised node is a graph node: key appears in our rebuilt graph flow records
    graph_key_sets = {}
    for g in graphs:
        graph_key_sets[(g["session"], g["avail_ns"])] = set(zip(
            [g["session"]] * g["n_flows"], g["records"].tolist()))
    not_in_graph = 0
    for s, w, rec in zip(sup_df["session"].astype(str), sup_df["avail_ns"], sup_df["record"].astype(np.int64)):
        if (s, int(rec)) not in graph_key_sets.get((s, int(w)), set()):
            not_in_graph += 1
    record("v2_supervised_nodes_in_actual_graphs", not_in_graph == 0,
           "every supervised node key appears in its independently rebuilt actual target graph's flow node set",
           {"not_in_graph": 0}, {"not_in_graph": not_in_graph})

    # ---- perturbation / label invariance ----
    p_assert = pert["passed"] is True and len(pert["assertions"]) == 10 and all(a["passed"] for a in pert["assertions"])
    ti = pert["training_invariants"]
    fp_eq = {k: (v["base"] == v["perturbed"] and v["equal"] is True) for k, v in ti["fingerprints"].items()}
    param_eq = {k: (abs(v["max_abs_diff"]) == 0.0 and v["equal"] is True) for k, v in ti["fitted_param_diffs"].items()}
    tg = ti["training_target_graphs"]
    record("v2_perturbation_10of10",
           p_assert and ti["training_supervised_equal"] is True and ti["target_windows_identical"] is True
           and ti["isolation_decisions_identical"] is True and ti["scored_mask_identical"] is True
           and all(fp_eq.values()) and len(fp_eq) == 20 and all(param_eq.values()) and len(param_eq) == 12
           and tg["n_base"] == 144 and tg["n_other"] == 144 and tg["only_base"] == 0 and tg["only_other"] == 0
           and all(v == 0 for v in tg["field_mismatches"].values()) and tg["n_windows_fingerprint_changed"] == 0,
           "v2 perturbation: 10/10 assertions; 20 training fingerprints equal, 12 params diff 0, 144/144 training target graphs identical, supervised nodes identical",
           {"assertions": 10, "fingerprints_equal": 20, "params_equal": 12, "train_graphs": 144},
           {"assertions": len(pert["assertions"]), "passed": sum(1 for a in pert["assertions"] if a["passed"]),
            "fingerprints_equal": sum(fp_eq.values()), "params_equal": sum(param_eq.values()),
            "train_graphs": [tg["n_base"], tg["n_other"]], "target_graph_mismatches": tg["field_mismatches"]})
    nte = pert["non_training_effect"]
    d = pert["definition"]
    record("v2_perturbation_effect",
           d["n_rows_perturbed"] == 1305996 and d["n_rows_untouched"] == 515194
           and nte["val_test_kept_rows"] == 1304841 and nte["val_test_x76_rows_changed"] == 1304841
           and nte["val_test_scoring_label_rows_changed"] == 502685
           and nte["excluded_rows_perturbed"] == 1155 and nte["excluded_rows_x76_changed"] == 1155
           and nte["aux_graph_rows"]["n_windows_fingerprint_changed"] == 159
           and nte["aux_graph_rows"]["n_base"] == 159,
           "v2 perturbation actually changes non-training side: 1,304,841 val/test x76 rows, 502,685 scoring labels, 159/159 aux target graphs, 1,155 excluded rows never in stream",
           {"val_test_x76_changed": 1304841, "aux_graphs_changed": 159, "excluded": 1155},
           {"val_test_x76_changed": nte["val_test_x76_rows_changed"],
            "aux_graphs_changed": nte["aux_graph_rows"]["n_windows_fingerprint_changed"],
            "excluded": nte["excluded_rows_x76_changed"]})
    l_assert = labinv["passed"] is True and len(labinv["assertions"]) == 10 and all(a["passed"] for a in labinv["assertions"])
    inv = labinv["invariants"]
    lfp = {k: (v["base"] == v["permuted"] and v["equal"] is True) for k, v in inv["fingerprints"].items()}
    lparam = {k: (abs(v["max_abs_diff"]) == 0.0 and v["equal"] is True) for k, v in inv["fitted_param_diffs"].items()}
    y_scored = np.zeros(0)
    record("v2_label_invariance_10of10",
           l_assert and all(lfp.values()) and len(lfp) == 24 and all(lparam.values()) and len(lparam) == 12
           and inv["history_features_equal"] and inv["history_max_abs_diff"] == 0.0
           and inv["reset_metadata_equal"] and inv["observation_keys_equal"] and inv["scored_mask_equal"]
           and inv["target_windows_equal"] and inv["supervised_keys_equal"]
           and inv["supports_expected_equal_supervised"].get("supports_identical") is True
           and inv["supports_expected_equal_supervised"].get("by_split_identical") is True
           and inv["scored_keys_sha256"]["base"] == inv["scored_keys_sha256"]["permuted"] == "31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829"
           and labinv["labels"]["scored_label_rows_changed"] == 703736,
           "v2 label permutation: 10/10 assertions; 24 fingerprints (incl. target windows/supervised keys), 12 params, history/reset/keys/masks/targets/supervised unchanged; all 703,736 scored labels changed",
           {"assertions": 10, "fingerprints_equal": 24, "params_equal": 12, "labels_changed": 703736},
           {"assertions": len(labinv["assertions"]), "passed": sum(1 for a in labinv["assertions"] if a["passed"]),
            "fingerprints_equal": sum(lfp.values()), "params_equal": sum(lparam.values()),
            "labels_changed": labinv["labels"]["scored_label_rows_changed"]})
    # check table / isolation assertions
    checks_ok = (len(check_table) == iso["n_checks"] == manifest["checks"]["n_checks"]
                 and int(check_table["passed"].astype(bool).sum()) == iso["n_passed"] == manifest["checks"]["n_passed"]
                 and iso["all_passed"] is True and manifest["checks"]["all_passed"] is True
                 and all(c["passed"] for c in iso["checks"]))
    record("v2_checks_all_passed", checks_ok,
           f"v2 check table / isolation assertions / manifest: {iso['n_passed']}/{iso['n_checks']} passed",
           {"n_checks": iso["n_checks"], "n_passed": iso["n_checks"]},
           {"check_table_rows": len(check_table), "check_table_passed": int(check_table["passed"].astype(bool).sum()),
            "iso": [iso["n_checks"], iso["n_passed"]], "manifest": [manifest["checks"]["n_checks"], manifest["checks"]["n_passed"]]})

    ctx["x_all"] = {"x": x_old_all, "index": old_key_index, "feats": feats_cols}
    ctx["v2"] = {"graphs": graphs, "by_win": by_win, "tw": tw, "tg_csv": tg_csv, "align": align_json,
                 "host_fit": host_fit, "svc_fit": svc_fit, "temporal": temporal, "flow": flow,
                 "fit2": fit2, "v1fit": v1fit, "fp": fp, "tf_json": tf_json, "hs_json": hs_json,
                 "fba": fba, "sup_df": sup_df, "pred_df": pred_df, "ctx_tot": ctx_tot,
                 "charts": {"check_table": check_table, "iso": iso, "manifest": manifest},
                 "manifest": manifest, "iso": iso}


# ---------------------------------------------------------------------------
# 5. M3 2-fold OOF / fold cache independent verification
# ---------------------------------------------------------------------------
def build_graphs_custom(obs, strict_keep, avail, windows, scored_mask, dup, old_pos_mask):
    pos = np.flatnonzero(strict_keep)
    fi = obs["fi"][pos].astype(np.int64)
    av = avail[pos]
    key = av + fi * 10 ** 18
    order = np.argsort(key, kind="stable")
    key, pos = key[order], pos[order]
    uniq, starts = np.unique(key, return_index=True)
    ends = np.r_[starts[1:], len(key)]
    groups = {int(k): pos[a:b] for k, a, b in zip(uniq, starts, ends)}
    out = []
    for row in windows.itertuples():
        fi_i = SHORT.index(str(row.session))
        w_ns = int(row.avail_ns)
        idx = groups.get(w_ns + fi_i * 10 ** 18, np.empty(0, dtype=np.int64))
        idx_s = idx[np.argsort(obs["row_id_of_pos"][idx], kind="stable")]
        g = graph_from_positions(obs, idx_s, str(row.session), pd.Timestamp(row.window_start), str(row.epoch))
        sup = scored_mask[idx_s]
        ctxm = ~sup
        out.append({
            "session": str(row.session), "avail_ns": w_ns, "window_start": pd.Timestamp(row.window_start),
            "epoch": str(row.epoch), "target_order": int(row.target_order),
            "old_start_scored": bool(row.old_start_scored) if "old_start_scored" in row._fields else False,
            "n_flows": int(len(idx_s)), "n_supervised": int(sup.sum()), "n_context": int(ctxm.sum()),
            "n_hosts": g["n_hosts"], "n_services": g["n_services"],
            "graph_fingerprint": g["graph_fingerprint"], "flow_keys_sha256": g["flow_keys_sha256"],
            "edges_sha256": g["edges_sha256"], "degree_sha256": g["degree_sha256"],
            "host_x_sha256": g["host_x_sha256"], "service_x_sha256": g["service_x_sha256"],
            "host_x": g["host_x"], "service_x": g["service_x"], "records": g["records"], "idx": idx_s,
        })
    return out


def section_foldcache(ctx) -> None:
    log("\n== 5. M3 2-fold OOF / fold cache independent verification ==")
    fc = FOLD_CACHE
    if fc is None or not fc.exists():
        record("fold_cache_present", False, "fold cache directory not available", "exists", str(fc))
        return
    obs = ctx["obs"]
    dup = ctx["dup"]
    old_matched = ctx["old_matched"]
    op = ctx["op"]
    old_pos_mask = ctx["old_pos_mask"]
    base = ctx["variants"]["minute_start"]
    avail = base["avail"]
    m3 = ctx["m3"]
    fold_df = pd.read_csv(fc / "fold_table.csv", parse_dates=["window_start"])
    fc_manifest = load_json(fc / "manifest.json")
    fc_proto = load_json(fc / "protocol.json")
    oof_sum = load_json(fc / "oof_summary.json")
    fold_meta = load_json(fc / "fold_meta.json")
    m3f = pd.read_csv(M3_FOLDS, parse_dates=["window_start"])
    # fold table vs configs/p2/m3_folds.csv
    fm = m3f.merge(fold_df, on=["session", "window_start"], suffixes=("_cfg", "_fc"), how="outer", indicator=True)
    mis = int((fm["_merge"] != "both").sum()) + int((fm["fold_cfg"].astype(str) != fm["fold_fc"].astype(str)).sum())
    counts = {str(k): int(v) for k, v in fold_df["fold"].value_counts().to_dict().items()}
    record("fold_table_vs_config", mis == 0 and len(fold_df) == 1481 and counts == {"fold_a": 386, "fold_b": 1095}
           and fold_meta["group_of_cb"] == {f"fold_cb{i:02d}": ("fold_a" if i % 2 == 1 else "fold_b") for i in range(1, 13)},
           "fold cache fold_table.csv equals configs/p2/m3_folds.csv on all 1,481 grid windows (fold_a 386 / fold_b 1,095; odd/even cb groups)",
           {"rows": 1481, "by_fold": {"fold_a": 386, "fold_b": 1095}}, {"rows": len(fold_df), "by_fold": counts, "mismatches": mis})
    # independent fold lookup + masks
    fold_map = ctx["fold_map"]
    lookup_fold = {}
    for s in SHORT:
        g = fold_df[fold_df["session"] == s].sort_values("window_start")
        wn = g["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        lookup_fold[s] = {"win_ns": wn, "epoch": g["fold"].astype(str).to_numpy(),
                          "scored": np.zeros(len(wn), dtype=bool), "min": int(wn.min()), "max": int(wn.max()), "n": int(len(wn))}
    flags_f = a109.assign_epochs(obs, lookup_fold, avail_ns=avail)
    ms_f = a109.strict_masks(obs, flags_f)
    fold_keep = ms_f["strict_keep"]
    scored_fold = old_pos_mask & dup["canonical"] & dup["label_valid"] & (~dup["conflict"]) & ms_f["valid"] & fold_keep
    oof_pos = np.flatnonzero(scored_fold)
    oof_rows = old_pos_mask & scored_fold
    oof_old_rows = oof_rows[op]
    record("fold_oof_keys_independent",
           int(scored_fold.sum()) == 704192 and int(oof_old_rows.sum()) == 704192,
           "independent fold-epoch strict scored (OOF) set: 704,192 keys; old-frozen keys kept under fold isolation",
           {"oof": 704192}, {"scored_fold": int(scored_fold.sum()), "old_kept": int(oof_old_rows.sum())})
    oof_keys = set(zip(np.array(SHORT, dtype=object)[obs["fi"][oof_pos]].astype(str),
                        obs["rec"][oof_pos].astype(np.int64)))
    # lost analysis
    lost_old = ~oof_old_rows
    lost_by_split = {str(k): int(v) for k, v in old_matched.loc[lost_old, "split"].value_counts().to_dict().items()}
    lost_by_fold = {str(k): int(v) for k, v in pd.Series(m3["start_fold"][lost_old]).value_counts().to_dict().items()}
    lost_reasons = {str(k): int(v) for k, v in pd.Series(ms_f["reason"][op][lost_old]).value_counts().to_dict().items()}
    # reconciliation with v1
    v1_keys = set(ctx["our_keys"])
    inter = len(v1_keys & oof_keys)
    v1_lost = v1_keys - oof_keys
    extra = oof_keys - v1_keys
    avail_fold = m3["avail_fold"]
    start_fold = m3["start_fold"]
    key_fold = {(str(s), int(r)): str(f) for s, r, f in zip(m3["om_sess"], m3["om_rec"], avail_fold)}
    old_key_start_fold = {(str(s), int(r)): str(f) for s, r, f in zip(m3["om_sess"], m3["om_rec"], m3["start_fold"])}
    v1_lost_by_fold = {str(k): int(v) for k, v in pd.Series([old_key_start_fold[k] for k in v1_lost]).value_counts().to_dict().items()}
    extra_by_fold = {str(k): int(v) for k, v in pd.Series([key_fold[k] for k in extra]).value_counts().to_dict().items()}
    extra_by_split = {str(k): int(v) for k, v in old_matched.loc[np.array([k in extra for k in zip(m3["om_sess"], m3["om_rec"])]), "split"].value_counts().to_dict().items()}
    rec = oof_sum["reconciliation"]
    record("fold_oof_lost_reconciliation",
           lost_by_split == {"train": 213, "val": 333} and lost_by_fold == {"fold_a": 251, "fold_b": 295}
           and lost_reasons == {"cross_split_online": 546}
           and inter == 703667 and len(v1_lost) == 69 and len(extra) == 525
           and v1_lost_by_fold == {"fold_a": 39, "fold_b": 30}
           and extra_by_fold == {"fold_a": 525} and extra_by_split == {"train": 525}
           and oof_sum["n_frozen_scored_lost"] == 546 and oof_sum["lost_by_reason"]["cross_split_online"] == 546
           and oof_sum["lost_by_frozen_split"] == {"train": 213, "val": 333}
           and oof_sum["lost_by_fold"] == {"fold_a": 251, "fold_b": 295}
           and rec["n_v1_strict_keys"] == 703736 and rec["n_v1_strict_intersection"] == 703667
           and rec["v1_lost_vs_oof"] == 69 and rec["old_frozen_extra_kept_vs_v1"] == 525
           and rec["lost_vs_frozen_scored"] == 546 and rec["n_oof_keys"] == 704192,
           "OOF accounting: 546 old-frozen keys lost to cross-fold isolation (old split train 213/val 333; by start fold 251/295); vs v1 703,736: intersection 703,667, v1 lost 69 (by start fold: fold_a 39 / fold_b 30), extra 525 (old train/fold_a); 704,738-546=704,192",
           {"lost": 546, "lost_by_split": {"train": 213, "val": 333}, "lost_by_fold": {"fold_a": 251, "fold_b": 295},
            "intersection": 703667, "v1_lost": 69, "extra": 525},
           {"lost_by_split": lost_by_split, "lost_by_fold": lost_by_fold, "lost_reasons": lost_reasons,
            "inter": inter, "v1_lost": len(v1_lost), "v1_lost_by_fold": v1_lost_by_fold,
            "extra": len(extra), "extra_by_fold": extra_by_fold, "extra_by_split": extra_by_split})

    # fold target windows: union of per-fold scored avail windows
    om_sess = m3["om_sess"]
    avail_fold_rows = m3["avail_fold"][oof_old_rows]
    oof_av = avail[op][oof_old_rows]
    oof_start = obs["start_win_ns"][op][oof_old_rows]
    oof_y = old_matched["y"].to_numpy(np.int64)[oof_old_rows]
    oof_sess = om_sess[oof_old_rows]
    tdf = pd.DataFrame({"session": oof_sess, "avail_ns": oof_av, "start_ns": oof_start,
                        "epoch": avail_fold_rows, "y": oof_y})
    tdf["delayed"] = tdf["avail_ns"] != tdf["start_ns"]
    ftg = tdf.groupby(["session", "avail_ns"], sort=False).agg(
        n_scored=("epoch", "size"), n_delayed=("delayed", "sum"),
        n_epochs=("epoch", "nunique"), epoch=("epoch", "first")).reset_index()
    if not (ftg["n_epochs"] == 1).all():
        raise RuntimeError("fold target spans epochs")
    order = {s: i for i, s in enumerate(pd.unique(pd.read_csv(a109.SPLIT_EPOCHS)["session"]))}
    ftg["_so"] = ftg["session"].map(order)
    ftg = ftg.sort_values(["_so", "avail_ns"], kind="stable").drop(columns=["_so", "n_epochs"]).reset_index(drop=True)
    ftg["target_order"] = np.arange(len(ftg), dtype=np.int64)
    ftg["window_start"] = pd.to_datetime(ftg["avail_ns"])
    ep_old = pd.read_csv(a109.SPLIT_EPOCHS)
    ep_old["window_start"] = pd.to_datetime(ep_old["window_start"])
    old_win_set = set(zip(ep_old.loc[ep_old["scored"].astype(bool), "session"].astype(str),
                          ep_old.loc[ep_old["scored"].astype(bool), "window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)))
    ftg["old_start_scored"] = [(s, int(w)) in old_win_set for s, w in zip(ftg["session"], ftg["avail_ns"])]
    fcounts = {str(k): int(v) for k, v in ftg["epoch"].value_counts().to_dict().items()}
    old_by_fold = {str(k): 0 for k in ["fold_a", "fold_b"]}
    for s, w in old_win_set:
        old_by_fold[fold_map[(s, int(w))]] += 1
    record("fold_target_windows_independent",
           len(ftg) == 301 and fcounts == {"fold_a": 159, "fold_b": 142}
           and old_by_fold == {"fold_a": 151, "fold_b": 133},
           "independent per-fold target windows: 301 total (fold_a 159 / fold_b 142); old start-window scored graphs 284 (151/133)",
           {"total": 301, "by_fold": {"fold_a": 159, "fold_b": 142}, "old_start": {"fold_a": 151, "fold_b": 133}},
           {"total": len(ftg), "by_fold": fcounts, "old_start": old_by_fold})
    ftw = pd.read_csv(fc / "target_windows.csv", parse_dates=["window_start"])
    ftw["avail_ns"] = ftw["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    ftw = ftw.sort_values("target_order").reset_index(drop=True)
    tw_mis = {}
    if len(ftw) == len(ftg):
        tw_mis["target_order"] = int((ftw["target_order"].to_numpy() != ftg["target_order"].to_numpy()).sum())
        tw_mis["session"] = int((ftw["session"].astype(str).to_numpy() != ftg["session"].astype(str).to_numpy()).sum())
        tw_mis["window_start"] = int((ftw["avail_ns"].to_numpy() != ftg["avail_ns"].to_numpy()).sum())
        tw_mis["epoch"] = int((ftw["epoch"].astype(str).to_numpy() != ftg["epoch"].astype(str).to_numpy()).sum())
        tw_mis["old_start_scored"] = int((ftw["old_start_scored"].astype(bool).to_numpy() != ftg["old_start_scored"].to_numpy()).sum())
        tw_mis["n_scored"] = int((ftw["n_scored"].to_numpy() != ftg["n_scored"].to_numpy()).sum())
        tw_mis["n_delayed"] = int((ftw["n_delayed"].to_numpy() != ftg["n_delayed"].to_numpy()).sum())
    else:
        tw_mis["rows"] = len(ftw) - len(ftg)
    record("fold_target_windows_csv", all(v == 0 for v in tw_mis.values()),
           "fold cache target_windows.csv equals independent per-fold target list (301 rows, all fields)",
           {"rows": 301, "mismatches": {}}, {"rows": len(ftw), "mismatches": tw_mis})

    # rebuild all 301 fold target graphs with fold isolation
    t0 = time.time()
    fold_graphs = build_graphs_custom(obs, fold_keep, avail, ftg, scored_fold, dup, old_pos_mask)
    log(f"  rebuilt {len(fold_graphs)} fold target graphs in {time.time()-t0:.1f}s")
    fby = {(g["session"], g["avail_ns"]): g for g in fold_graphs}
    gi_mis = defaultdict(int)
    gi_n = 0
    for h, other in [("fold_a", "fold_b"), ("fold_b", "fold_a")]:
        for kind, ep_exp, scope in [("fit", other, "fit_train"), ("val", h, "aux_val")]:
            gi = pd.read_csv(fc / f"fold_{h}_graph_index_{kind}.csv", parse_dates=["window_start"])
            gi_n += len(gi)
            for r in gi.itertuples():
                g = fby.get((str(r.session), int(pd.Timestamp(r.window_start).value)))
                if g is None:
                    gi_mis["missing"] += 1
                    continue
                exp = {"epoch": ep_exp, "scope": scope, "target_order": g["target_order"],
                       "old_start_scored": g["old_start_scored"], "n_flows": g["n_flows"],
                       "n_hosts": g["n_hosts"], "n_services": g["n_services"],
                       "n_supervised": g["n_supervised"], "n_context": g["n_context"],
                       "graph_fingerprint": g["graph_fingerprint"]}
                for k, v in exp.items():
                    if str(getattr(r, k)) != str(v):
                        gi_mis[k] += 1
    record("fold_graph_index_rebuilt",
           len(fold_graphs) == 301 and gi_n == 602 and not gi_mis,
           "all 301 per-fold target graphs rebuilt independently (fold-epoch isolation, all strict-visible context flows): 602 fit/val graph-index rows (each target appears once as val and once in the other fold's fit) match n_flows/n_hosts/n_services/n_supervised/n_context/fingerprint/epoch/scope",
           {"windows": 301, "index_rows": 602, "mismatches": {}},
           {"windows": len(fold_graphs), "index_rows": gi_n, "mismatches": dict(gi_mis)})

    # OOF manifest + fold val manifests
    oof_df = pd.read_csv(fc / "oof_supervised_manifest.csv.gz")
    oof_df["avail_ns"] = pd.to_datetime(oof_df["avail_window"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    oof_df_keys = set(zip(oof_df["session"].astype(str), oof_df["record"].astype(np.int64)))
    record("oof_manifest_keys",
           len(oof_df) == 704192 and len(oof_df_keys) == 704192 and oof_df_keys == oof_keys
           and int(oof_df["fold"].astype(str).eq("fold_a").sum()) == 227699
           and int(oof_df["fold"].astype(str).eq("fold_b").sum()) == 476493,
           "oof_supervised_manifest.csv.gz: 704,192 rows, unique keys, exactly the independent OOF set; fold_a 227,699 / fold_b 476,493",
           {"rows": 704192, "by_fold": {"fold_a": 227699, "fold_b": 476493}},
           {"rows": len(oof_df), "unique": len(oof_df_keys),
            "by_fold": {str(k): int(v) for k, v in oof_df["fold"].value_counts().to_dict().items()}})
    sup_oof = {a109.CLASSES[i]: int((oof_df["y"].to_numpy() == i).sum()) for i in range(5)}
    record("oof_supports",
           sup_oof == {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275, "BruteForce": 13833, "WebAttack": 2117}
           and oof_sum["n_oof_supervised_rows"] == 704192 and oof_sum["n_oof_unique_keys"] == 704192
           and oof_sum["missing_vs_scored_keys"] == 0 and oof_sum["extra_vs_scored_keys"] == 0
           and oof_sum["duplicate_oof_keys"] == 0 and oof_sum["by_fold"] == {"fold_a": 227699, "fold_b": 476493}
           and oof_sum["class_supports"] == sup_oof,
           "OOF class supports: Normal 347,698 / Scan 36,269 / DoS-DDoS 304,275 / BruteForce 13,833 / WebAttack 2,117; oof_summary zero missing/extra/duplicate",
           {"supports": {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275, "BruteForce": 13833, "WebAttack": 2117}},
           sup_oof)
    fold_val_sup = {"fold_a": {"Normal": 181904, "Scan": 25099, "DoS/DDoS": 11286, "BruteForce": 7936, "WebAttack": 1474},
                    "fold_b": {"Normal": 165794, "Scan": 11170, "DoS/DDoS": 292989, "BruteForce": 5897, "WebAttack": 643}}
    fold_train_sup = {"fold_a": fold_val_sup["fold_b"], "fold_b": fold_val_sup["fold_a"]}
    fv_ok = True
    fv_detail = {}
    for h in ["fold_a", "fold_b"]:
        fv = pd.read_csv(fc / f"fold_{h}_supervised_val.csv.gz")
        fv_keys = set(zip(fv["session"].astype(str), fv["record"].astype(np.int64)))
        exp_keys = set(zip(oof_df.loc[oof_df["fold"].astype(str) == h, "session"].astype(str),
                           oof_df.loc[oof_df["fold"].astype(str) == h, "record"].astype(np.int64)))
        sup = {a109.CLASSES[i]: int((fv["y"].to_numpy() == i).sum()) for i in range(5)}
        fv_detail[h] = {"rows": len(fv), "unique": len(fv_keys), "keys_eq_oof": fv_keys == exp_keys,
                        "supports": sup}
        fv_ok &= (fv_keys == exp_keys and len(fv) == len(exp_keys)
                  and sup == fold_val_sup[h] and fv["fold"].astype(str).eq(h).all())
    record("fold_val_manifests", fv_ok,
           "per-fold val supervised manifests: keys equal OOF fold rows (fold_a 227,699 / fold_b 476,493); class supports match fold_a/b frozen supports; all rows labelled with held-out fold",
           {"supports": fold_val_sup}, {h: {k: v for k, v in d.items() if k != "supports"} for h, d in fv_detail.items()})
    # also verify OOF manifest fold per key equals independent avail fold
    oof_fold_mis = 0
    for s, r, f, w in zip(oof_df["session"].astype(str), oof_df["record"].astype(np.int64),
                          oof_df["fold"].astype(str), oof_df["avail_ns"]):
        if key_fold.get((s, int(r))) != f:
            oof_fold_mis += 1
    # fold summary counts
    fs_ok = True
    fs_detail = {}
    for h, other in [("fold_a", "fold_b"), ("fold_b", "fold_a")]:
        sm = load_json(fc / f"fold_{h}_summary.json")
        exp = {"fit_rows": int(oof_df.loc[oof_df["fold"].astype(str) == other].shape[0]),
               "n_supervised_train": int(oof_df.loc[oof_df["fold"].astype(str) == other].shape[0]),
               "n_supervised_val": int(oof_df.loc[oof_df["fold"].astype(str) == h].shape[0]),
               "n_payload_fit_graphs": int(ftg.loc[ftg["epoch"] == other].shape[0]),
               "n_payload_aux_graphs": int(ftg.loc[ftg["epoch"] == h].shape[0])}
        got = {k: sm.get(k) for k in exp}
        sup = sm["supervision"]
        ok = (got == exp and sup["missing"] == 0 and sup["extra_candidates"] == 0
              and sup["extra_supervised"] == 0 and sup["duplicate"] == 0 and sup["cross_partition"] == 0
              and sup["supports_identical"] and sup["by_split_identical"]
              and sm["target_windows"]["all"] == 301 and sm["target_windows"]["fit"] == exp["n_payload_fit_graphs"]
              and sm["target_windows"]["aux"] == exp["n_payload_aux_graphs"])
        fs_ok &= ok
        fs_detail[h] = {"expected": exp, "got": got, "supervision_ok": ok}
    record("fold_summaries", fs_ok,
           "fold_<h>_summary.json: fit/val supervised counts and fit/aux target graph counts match independent fold computations; supervision alignment all zero",
           {"fold_a": {"fit_rows": 476493, "val_rows": 227699, "fit_graphs": 142, "aux_graphs": 159},
            "fold_b": {"fit_rows": 227699, "val_rows": 476493, "fit_graphs": 159, "aux_graphs": 142}},
           fs_detail)

    # per-fold fit stats: flow76 from raw x76 (independent) + host/service from rebuilt fold graphs;
    # temporal fold arrays are not independently rebuildable (fold-epoch history payload not saved)
    x_all = ctx["x_all"]["x"]
    old_idx = ctx["x_all"]["index"]
    feats_cols = ctx["x_all"]["feats"]
    fs_mis = defaultdict(int)
    fs_info = {}
    for h, other in [("fold_a", "fold_b"), ("fold_b", "fold_a")]:
        z = np.load(fc / f"fold_{h}_fit_stats.npz", allow_pickle=True)
        tr_df = oof_df[oof_df["fold"].astype(str) == other]
        tr_fi = tr_df["session"].astype(str).map({s: i for i, s in enumerate(SHORT)}).to_numpy(np.int64)
        tr_rec = tr_df["record"].to_numpy(np.int64)
        idx = old_idx.get_indexer(tr_fi * 10_000_000 + tr_rec)
        xf = x_all[idx].astype(np.float32)
        fl = fit_flow76_recompute(xf)
        gfit = [g for g in fold_graphs if g["epoch"] == other]
        host_f = fit_node_recompute(np.concatenate([g["host_x"].astype(np.float64) for g in gfit], axis=0))
        svc_f = fit_node_recompute(np.concatenate([g["service_x"].astype(np.float64) for g in gfit], axis=0))
        exp = {"temporal_n": int(len(tr_df)), "flow_n": int(len(tr_df)), "host_n": host_f["n"], "service_n": svc_f["n"]}
        got = {"temporal_n": int(z["temporal_n"]), "flow_n": int(z["flow_n"]),
               "host_n": int(z["host_n"]), "service_n": int(z["service_n"])}
        for k in exp:
            if exp[k] != got[k]:
                fs_mis[k + "_" + h] += 1
        for nm, arr in [("flow_median", fl["median"]), ("flow_mean", fl["mean"]), ("flow_scale", fl["scale"]),
                        ("host_mean", host_f["mean"]), ("host_scale", host_f["scale"]),
                        ("host_median", host_f["median"]), ("service_mean", svc_f["mean"]),
                        ("service_scale", svc_f["scale"]), ("service_median", svc_f["median"])]:
            stored = np.asarray(z[nm], dtype=np.float64)
            ours = np.asarray(arr, dtype=np.float64)
            rtol = 1e-12 if nm.startswith("flow_") else 0.0
            if not np.allclose(stored, ours, rtol=rtol, atol=1e-9):
                fs_mis[nm + "_" + h] += 1
        if not np.array_equal(np.asarray(z["flow_missing"]), fl["missing"]) or not np.array_equal(np.asarray(z["flow_fallback"]), fl["fallback"]):
            fs_mis["flow_missing_fallback_" + h] += 1
        fs_info[h] = {"n": exp, "n_got": got,
                      "temporal_mean_finite": bool(np.isfinite(z["temporal_mean"]).all()),
                      "temporal_scale_min": float(np.min(z["temporal_scale"]))}
    record("fold_fit_stats_recomputed",
           not fs_mis,
           "per-fold fit stats: n (fit rows) and flow76/host/service arrays independently recomputed from raw x76 + rebuilt fold target graphs match fold_<h>_fit_stats.npz (temporal fold mean/scale not independently rebuildable: fold-epoch history payload not saved)",
           {"mismatches": {}}, {"mismatches": dict(fs_mis), "info": fs_info})

    # OOF manifest field checks against independent fold graphs/targets
    oof_mis = defaultdict(int)
    tw_map = {(s, int(w)): int(o) for s, w, o in zip(ftg["session"], ftg["avail_ns"], ftg["target_order"])}
    for r in oof_df.itertuples():
        k = (str(r.session), int(r.record))
        g = fby.get((str(r.session), int(r.avail_ns)))
        if g is None:
            oof_mis["window_missing"] += 1
            continue
        if int(r.target_order) != tw_map.get((str(r.session), int(r.avail_ns)), -999):
            oof_mis["target_order"] += 1
        if str(r.fold) != g["epoch"]:
            oof_mis["fold"] += 1
        if str(r.fold) != str(r.split):
            oof_mis["split_fold"] += 1
        if str(r.graph_fingerprint) != g["graph_fingerprint"]:
            oof_mis["graph_fingerprint"] += 1
        if int(r.n_window_nodes) != g["n_flows"] or int(r.n_window_supervised) != g["n_supervised"]:
            oof_mis["window_counts"] += 1
        if str(r.window_key) != f"{r.session}|{pd.Timestamp(int(r.avail_ns))}":
            oof_mis["window_key"] += 1
    # y/avail/row_id compare to independent OOF arrays by key map
    oof_pos_map = {(str(SHORT[int(obs["fi"][p])]), int(obs["rec"][p])): p for p in oof_pos}
    ymis = avmis = rmis = 0
    for r in oof_df.itertuples():
        p = oof_pos_map.get((str(r.session), int(r.record)))
        if p is None:
            oof_mis["key_not_in_oof"] += 1
            continue
        ymis += int(int(r.y) != int(dup["y"][p]))
        avmis += int(int(r.avail_ns) != int(avail[p]))
        rmis += int(int(r.row_id) != int(obs["row_id_of_pos"][p]))
    oof_mis["y"] += ymis; oof_mis["avail"] += avmis; oof_mis["row_id"] += rmis
    record("oof_manifest_fields",
           all(v == 0 for v in oof_mis.values()) and oof_fold_mis == 0,
           "OOF manifest rows: target_order, fold/split, avail_window, y, row_id, window_key, graph fingerprint and node/supervised counts all match independent fold graphs/keys",
           {"mismatches": {}}, {"mismatches": dict(oof_mis), "fold_map_mismatch": oof_fold_mis})

    # m3 protocol expectations
    import yaml
    mp = yaml.safe_load(M3_PROTOCOL.read_text(encoding="utf-8"))
    rt = mp["runtime_expectations"]
    sup_a = {a109.CLASSES[i]: int(((avail_fold_rows == "fold_a") & (oof_y == i)).sum()) for i in range(5)}
    sup_b = {a109.CLASSES[i]: int(((avail_fold_rows == "fold_b") & (oof_y == i)).sum()) for i in range(5)}
    record("m3_protocol_expectations",
           rt["oof_supervised_keys"] == 704192 and rt["oof_by_fold"] == {"fold_a": 227699, "fold_b": 476493}
           and rt["oof_class_supports"] == sup_oof
           and rt["fold_a_val_supports"] == sup_a and rt["fold_b_val_supports"] == sup_b
           and rt["fold_a_train_supports"] == sup_b and rt["fold_b_train_supports"] == sup_a
           and rt["target_windows_total"] == 301 and rt["target_windows_fold_a"] == 159 and rt["target_windows_fold_b"] == 142
           and rt["old_start_scored_windows"] == {"total": 284, "fold_a": 151, "fold_b": 133}
           and rt["old_frozen_scored_lost_to_cross_fold"] == 546
           and rt["v1_canonical_intersection"] == 703667 and rt["v1_canonical_lost"] == 69
           and rt["oof_extra_vs_v1_canonical"] == 525,
           "M3 protocol runtime expectations independently reproduced: OOF 704,192 / folds 227,699+476,493 / supports; target windows 301 (159/142); old start 284 (151/133); lost 546; v1 intersection 703,667, lost 69, extra 525",
           {"oof": 704192, "by_fold": {"fold_a": 227699, "fold_b": 476493}, "target": 301,
            "old_start": {"total": 284, "fold_a": 151, "fold_b": 133}},
           {"oof": int(scored_fold.sum()), "by_fold": {str(k): int(v) for k, v in oof_df["fold"].value_counts().to_dict().items()},
            "target": len(ftg), "old_start": {"total": sum(old_by_fold.values()), **old_by_fold}})

    # prediction key manifest for M3: OOF keys/supports identical for every model? (manifest only)
    record("fold_cache_status",
           fc_manifest.get("status") == "completed" and fc_manifest.get("training_runs") == 0,
           "fold cache run completed with training_runs=0 (no model training)",
           {"status": "completed", "training_runs": 0},
           {"status": fc_manifest.get("status"), "training_runs": fc_manifest.get("training_runs")})
    ctx["fold"] = {"graphs": fold_graphs, "by_win": fby, "ftg": ftg, "oof_df": oof_df,
                   "oof_keys": oof_keys, "scored_fold": scored_fold, "fold_keep": fold_keep}


# ---------------------------------------------------------------------------
# 6. Time-precision v2 (canonical 1308)
# ---------------------------------------------------------------------------
def section_time_v2(ctx) -> None:
    log("\n== 6. Time-precision v2 sensitivity (canonical 1308) ==")
    obs = ctx["obs"]
    dup = ctx["dup"]
    base = ctx["variants"]["minute_start"]
    tm = load_json(TIME_V2 / "manifest.json")
    tp = load_json(TIME_V2 / "protocol.json")
    report = (TIME_V2 / "report.md").read_text(encoding="utf-8")
    tc = pd.read_csv(TIME_V2 / "v2_target_coverage.csv")
    v1v2 = pd.read_csv(TIME_V2 / "v1_v2_fit_comparison.csv")
    v2comp = load_json(TIME_V2 / "strict_variant_comparison.json")

    record("time_v2_status",
           tm.get("status") == "ok" and tm.get("training_runs") == 0 and tm.get("tests_exit_code") == 0
           and tm.get("model_training") == "not_run",
           "time v2 1308: status ok, tests_exit_code 0, training_runs 0",
           {"status": "ok", "tests_exit_code": 0, "training_runs": 0},
           {"status": tm.get("status"), "tests_exit_code": tm.get("tests_exit_code"),
            "training_runs": tm.get("training_runs")})
    # availability sensitivity unchanged vs v1
    a1 = load_json(V1_TIME / "availability_sensitivity.json")
    a2 = load_json(TIME_V2 / "availability_sensitivity.json")
    for d in (a1, a2):
        d.pop("run_id", None); d.pop("generated_at", None)
        for vv in d.get("variants", {}).values():
            for k in ("role", "rationale", "claim_limit"):
                vv.pop(k, None)
    r1 = load_json(V1_TIME / "raw_timestamp_precision.json")
    r2 = load_json(TIME_V2 / "raw_timestamp_precision.json")
    r1.pop("elapsed_s", None); r2.pop("elapsed_s", None)
    v1ref = a2.get("v1_reference_comparison", {})
    avail_equal = all(a1.get(k) == a2.get(k) for k in ["universes", "grid", "variants", "shift_definition", "same_flow_keys", "labels_used"])
    rawts_equal = all(r1.get(k) == r2.get(k) for k in ["scope", "raw_dir", "files", "aggregate", "conclusion", "interpretation"])
    record("time_v2_availability_v1_identical",
           sha256_file(V1_TIME / "availability_sensitivity.csv") == sha256_file(TIME_V2 / "availability_sensitivity.csv")
           and avail_equal and rawts_equal and v1ref.get("all_unchanged") is True
           and all(x.get("unchanged_vs_v1") is True for x in v1ref.get("counts_unchanged", {}).values()),
           "time v2 availability_sensitivity.csv byte-identical to v1 1134; all numeric availability JSON sections equal v1 (only role/rationale wording changed); raw timestamp precision files/aggregate/conclusion equal; v1_reference_comparison all_unchanged=true",
           {"csv_equal": True, "availability_numbers_equal": True, "rawts_equal": True, "v1_ref_all_unchanged": True},
           {"csv_equal": sha256_file(V1_TIME / "availability_sensitivity.csv") == sha256_file(TIME_V2 / "availability_sensitivity.csv"),
            "availability_numbers_equal": avail_equal, "rawts_equal": rawts_equal,
            "v1_ref_all_unchanged": v1ref.get("all_unchanged")})

    # baseline time v2 outputs must equal canonical strict v2 outputs
    eq_files = {}
    for f in ["target_windows.csv", "target_window_graphs.csv", "supervised_nodes.csv.gz",
              "prediction_key_manifest.csv.gz", "scoring_graph_alignment.json"]:
        p2 = TIME_V2 / "strict_minute_start" / f
        eq_files[f] = p2.exists() and sha256_file(p2) == sha256_file(V2_STRICT / f)
    # gzip headers may differ between runs; compare content for gz
    for f in ["supervised_nodes.csv.gz", "prediction_key_manifest.csv.gz"]:
        try:
            eq_files[f] = (gzip.open(TIME_V2 / "strict_minute_start" / f, "rb").read()
                           == gzip.open(V2_STRICT / f, "rb").read())
        except Exception:
            eq_files[f] = False
    record("time_v2_minute_start_equals_strict_v2", all(eq_files.values()),
           "time v2 strict_minute_start target windows/graphs/supervised export/alignment are identical to canonical strict v2 1337 (gzip compared decompressed)",
           {"all_equal": True}, eq_files)

    # per variant: rebuild target graphs, host/service fits, temporal/flow fits
    exp_targets = {"minute_start": {"train": 144, "val": 49, "test": 110},
                   "minute_mid": {"train": 150, "val": 53, "test": 114},
                   "minute_end": {"train": 150, "val": 52, "test": 113}}
    exp_scored = {"minute_start": {"train": 201051, "val": 222284, "test": 280401},
                  "minute_mid": {"train": 200815, "val": 222088, "test": 280401},
                  "minute_end": {"train": 193808, "val": 216627, "test": 280401}}
    tgt_stats = {}
    fit_stats = {}
    v1_cmp = {}
    for name in ["minute_start", "minute_mid", "minute_end"]:
        vdir = TIME_V2 / f"strict_{name}"
        analysis = load_json(vdir / "strict_analysis.json")
        npz = np.load(vdir / "strict_fit_stats.npz", allow_pickle=True)
        tg = pd.read_csv(vdir / "target_windows.csv", parse_dates=["window_start"])
        tg["avail_ns"] = tg["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        tg = tg.sort_values("target_order").reset_index(drop=True)
        v = ctx["variants"][name]
        scored = v["scored"]
        scored_pos = np.flatnonzero(scored)
        our_counts = {sp: int(((v["flags"]["start_epoch"][scored_pos].astype(str) == sp)).sum()) for sp in ["train", "val", "test"]}
        our_tcounts = {str(k): int(val) for k, val in tg["epoch"].value_counts().to_dict().items()}
        tgt_stats[name] = {"scored": our_counts, "targets": our_tcounts, "total": len(tg),
                           "old_start_scored": {str(k): int(x) for k, x in tg["old_start_scored"].value_counts().to_dict().items()}}
        # graphs for this variant (reuse baseline graphs for minute_start)
        if name == "minute_start":
            graphs = ctx["v2"]["graphs"]
            by = ctx["v2"]["by_win"]
        else:
            graphs = build_graphs(obs, ctx, name, tg, scored)
            by = {(g["session"], g["avail_ns"]): g for g in graphs}
        tg_csv = pd.read_csv(vdir / "target_window_graphs.csv", parse_dates=["window_start"])
        g_mis = defaultdict(int)
        for r in tg_csv.itertuples():
            g = by.get((str(r.session), int(pd.Timestamp(r.window_start).value)))
            if g is None:
                g_mis["missing"] += 1
                continue
            exp = {"n_flows": g["n_flows"], "n_supervised": g["n_supervised"], "n_context": g["n_context"],
                   "n_hosts": g["n_hosts"], "n_services": g["n_services"],
                   "graph_fingerprint": g["graph_fingerprint"], "flow_keys_sha256": g["flow_keys_sha256"],
                   "edges_sha256": g["edges_sha256"], "degree_sha256": g["degree_sha256"],
                   "host_x_sha256": g["host_x_sha256"], "service_x_sha256": g["service_x_sha256"]}
            for k, val in exp.items():
                if str(getattr(r, k)) != str(val):
                    g_mis[k] += 1
        # completeness: n_flows == strict_visible at avail window
        sk = v["ms"]["strict_keep"]
        kept_by_win = defaultdict(int)
        for fi_i in range(len(SHORT)):
            m = sk & (obs["fi"] == fi_i)
            for a, c in zip(*np.unique(v["avail"][m], return_counts=True)):
                kept_by_win[(fi_i, int(a))] = int(c)
        comp_bad = sum(1 for g in graphs if g["n_flows"] != kept_by_win.get((SHORT.index(g["session"]), g["avail_ns"]), 0))
        # host/service fit
        fitgs = [g for g in graphs if g["epoch"] == "train"]  # fixed 3-split fit epoch is always train
        host_raw = np.concatenate([g["host_x"].astype(np.float64) for g in fitgs], axis=0)
        svc_raw = np.concatenate([g["service_x"].astype(np.float64) for g in fitgs], axis=0)
        hf = fit_node_recompute(host_raw)
        sf = fit_node_recompute(svc_raw)
        # temporal/flow fit from payload + raw x76
        z = np.load(vdir / "strict_features.npz", allow_pickle=True)
        feats = z["features"]
        pos_by_rid = np.argsort(obs["row_id_of_pos"])
        tr = scored_pos[v["flags"]["start_epoch"][scored_pos].astype(str) == "train"]
        tr = tr[np.argsort(obs["row_id_of_pos"][tr], kind="stable")]
        tr_rid = obs["row_id_of_pos"][tr]
        # payload row order: row_id 0..N-1; ensure alignment
        feats_fit = np.ascontiguousarray(feats[tr_rid])
        import yaml
        cfg = yaml.safe_load((ROOT / "configs/p2/features_strict_v2.yaml").read_text(encoding="utf-8"))
        tcols = load_json(vdir / "strict_analysis.json").get("feature_names", [])
        if len(tcols) != 23:
            tcols = list(TCOLS23)
        log_idx = np.array([tcols.index(c) for c in cfg["history"]["log1p_columns"]], dtype=np.int64)
        temporal = fit_temporal_recompute(feats_fit, log_idx)
        x_all = ctx["x_all"]["x"]
        old_idx = ctx["x_all"]["index"]
        tr_fi = obs["fi"][tr].astype(np.int64)
        tr_rec = obs["rec"][tr].astype(np.int64)
        oi = old_idx.get_indexer(tr_fi * 10_000_000 + tr_rec)
        flow = fit_flow76_recompute(x_all[oi].astype(np.float32))
        a_mis = defaultdict(int)
        for k, arr in [("temporal_mean", temporal["mean"]), ("temporal_scale", temporal["scale"]),
                       ("temporal_median_log1p", temporal["median_log1p"]),
                       ("flow_median", flow["median"]), ("flow_mean", flow["mean"]),
                       ("flow_scale", flow["scale"]), ("host_mean", hf["mean"]), ("host_scale", hf["scale"]),
                       ("host_median", hf["median"]), ("service_mean", sf["mean"]),
                       ("service_scale", sf["scale"]), ("service_median", sf["median"])]:
            if float(np.max(np.abs(np.asarray(npz[k], dtype=np.float64) - np.asarray(arr, dtype=np.float64)))) > 1e-9:
                a_mis[k] += 1
        if int(npz["temporal_n"]) != temporal["n"] or int(npz["flow_n"]) != flow["n"] \
           or int(npz["host_n"]) != hf["n"] or int(npz["service_n"]) != sf["n"]:
            a_mis["n"] += 1
        fit_stats[name] = {"ok": not a_mis, "mismatches": dict(a_mis), "n": [temporal["n"], flow["n"], hf["n"], sf["n"]],
                           "host_n": hf["n"], "service_n": sf["n"], "graph_mis": dict(g_mis), "comp_bad": comp_bad,
                           "graphs": graphs, "by": by}
        # v1 comparison (v1 1134 same variant)
        v1dir = V1_TIME / f"strict_{name}"
        v1z = np.load(v1dir / "strict_fit_stats.npz", allow_pickle=True)
        v1_analysis = load_json(v1dir / "strict_analysis.json")
        v1_host_n = int(v1_analysis["fit"]["host"]["n"])
        v1_svc_n = int(v1_analysis["fit"]["service"]["n"])
        tmax_m = float(np.max(np.abs(np.asarray(npz["temporal_mean"]) - np.asarray(v1z["temporal_mean"]))))
        tmax_s = float(np.max(np.abs(np.asarray(npz["temporal_scale"]) - np.asarray(v1z["temporal_scale"]))))
        fmax_med = float(np.max(np.abs(np.asarray(npz["flow_median"]) - np.asarray(v1z["flow_median"]))))
        fmax_m = float(np.max(np.abs(np.asarray(npz["flow_mean"]) - np.asarray(v1z["flow_mean"]))))
        fmax_s = float(np.max(np.abs(np.asarray(npz["flow_scale"]) - np.asarray(v1z["flow_scale"]))))
        hmax_m = float(np.max(np.abs(np.asarray(npz["host_mean"]) - np.asarray(v1z["host_mean"]))))
        hmax_s = float(np.max(np.abs(np.asarray(npz["host_scale"]) - np.asarray(v1z["host_scale"]))))
        smax_m = float(np.max(np.abs(np.asarray(npz["service_mean"]) - np.asarray(v1z["service_mean"]))))
        smax_s = float(np.max(np.abs(np.asarray(npz["service_scale"]) - np.asarray(v1z["service_scale"]))))
        v1_payload = np.load(v1dir / "strict_features.npz", allow_pickle=True)
        v1_cmp[name] = {"temporal_max_mean": tmax_m, "temporal_max_scale": tmax_s,
                        "flow_max_median": fmax_med, "flow_max_mean": fmax_m, "flow_max_scale": fmax_s,
                        "host_n_v1": v1_host_n, "host_n_v2": hf["n"], "host_n_diff": hf["n"] - v1_host_n,
                        "host_max_mean": hmax_m, "host_max_scale": hmax_s,
                        "service_n_v1": v1_svc_n, "service_n_v2": sf["n"], "service_n_diff": sf["n"] - v1_svc_n,
                        "service_max_mean": smax_m, "service_max_scale": smax_s,
                        "history_payload_equal": sha256_array(np.ascontiguousarray(feats)) == sha256_array(np.ascontiguousarray(v1_payload["features"]))}
        del feats, z

    # per-variant counts / artifacts
    time_ok = True
    det = {}
    for name in ["minute_start", "minute_mid", "minute_end"]:
        analysis = load_json(TIME_V2 / f"strict_{name}/strict_analysis.json")
        sc = analysis["sample_counts"]
        ok = (sc["scored_strict"]["by_split"] == exp_scored[name]
              and sc["scored_strict"]["total"] == sum(exp_scored[name].values())
              and tgt_stats[name]["scored"] == exp_scored[name]
              and tgt_stats[name]["targets"] == exp_targets[name]
              and tgt_stats[name]["total"] == sum(exp_targets[name].values())
              and analysis["coverage"]["coverage_gap_v2"]["scored_flows_without_target_graph"] == 0
              and analysis["supervision"]["missing"] == 0 and analysis["supervision"]["extra_supervised"] == 0
              and analysis["supervision"]["extra_candidates"] == 0 and analysis["supervision"]["duplicate"] == 0
              and analysis["supervision"]["cross_partition"] == 0 and analysis["supervision"]["avail_window_mismatch"] == 0
              and analysis["supervision"]["split_mismatch"] == 0 and analysis["supervision"]["y_mismatch"] == 0
              and analysis["supervision"]["supports_identical"] and analysis["supervision"]["by_split_identical"]
              and fit_stats[name]["ok"] and not fit_stats[name]["graph_mis"] and fit_stats[name]["comp_bad"] == 0)
        time_ok &= ok
        det[name] = {"scored": tgt_stats[name]["scored"], "targets": tgt_stats[name]["targets"],
                     "total": tgt_stats[name]["total"], "fit_n": fit_stats[name]["n"],
                     "graph_mismatch": fit_stats[name]["graph_mis"], "fit_mismatch": fit_stats[name]["mismatches"]}
    record("time_v2_independent_all_variants", time_ok,
           "all three time v2 variants independently verified: scored/target counts (201,051/222,284/280,401; 200,815/222,088/280,401; 193,808/216,627/280,401 and 144/49/110, 150/53/114, 150/52/113), missing=0, supervision zero, all target graphs rebuilt, host/service and temporal/flow fits match",
           {"minute_start": {"scored": [201051, 222284, 280401], "targets": [144, 49, 110]},
            "minute_mid": {"scored": [200815, 222088, 280401], "targets": [150, 53, 114]},
            "minute_end": {"scored": [193808, 216627, 280401], "targets": [150, 52, 113]}}, det)

    # v1_v2_fit_comparison.csv row check
    v12_mis = []
    for r in v1v2.itertuples():
        c = v1_cmp[r.variant]
        exp = {"temporal_equal_to_v1": c["temporal_max_mean"] == 0.0 and c["temporal_max_scale"] == 0.0,
               "temporal_max_abs_mean_diff": c["temporal_max_mean"],
               "temporal_max_abs_scale_diff": c["temporal_max_scale"],
               "flow76_equal_to_v1": max(c["flow_max_median"], c["flow_max_mean"], c["flow_max_scale"]) == 0.0,
               "flow76_max_abs_median_diff": c["flow_max_median"],
               "flow76_max_abs_mean_diff": c["flow_max_mean"],
               "flow76_max_abs_scale_diff": c["flow_max_scale"],
               "host_n_v1": c["host_n_v1"], "host_n_v2": c["host_n_v2"], "host_n_diff": c["host_n_diff"],
               "host_max_abs_mean_diff": c["host_max_mean"], "host_max_abs_scale_diff": c["host_max_scale"],
               "service_n_v1": c["service_n_v1"], "service_n_v2": c["service_n_v2"], "service_n_diff": c["service_n_diff"],
               "service_max_abs_mean_diff": c["service_max_mean"], "service_max_abs_scale_diff": c["service_max_scale"],
               "history_payload_equal_to_v1": c["history_payload_equal"]}
        for k, v in exp.items():
            gv = getattr(r, k)
            if isinstance(v, bool):
                if bool(gv) != v:
                    v12_mis.append((r.variant, k, gv, v))
            elif isinstance(v, float):
                if abs(float(gv) - v) > 1e-9:
                    v12_mis.append((r.variant, k, float(gv), v))
            elif int(gv) != int(v):
                v12_mis.append((r.variant, k, int(gv), v))
    record("time_v2_v1_v2_fit_comparison", not v12_mis,
           "v1_v2_fit_comparison.csv rows independently recomputed: temporal/flow identical v1 in all 3 variants; host/service n and mean/scale diffs match (host 27,418→28,679 / 24,942→26,881 / 27,806→30,033; service 31,733→35,345 / 31,725→37,341 / 30,718→37,039)",
           {"mismatches": 0}, {"mismatches": v12_mis[:8], "n": len(v12_mis)})

    # v2_target_coverage.csv rows
    cov_mis = []
    for r in tc.itertuples():
        name = r.variant
        sp = r.split
        if sp == "total":
            exp = {"expected_target_windows": sum(exp_targets[name].values()),
                   "v2_target_window_graphs": tgt_stats[name]["total"],
                   "v2_target_windows_csv": tgt_stats[name]["total"],
                   "scored_strict_split": sum(exp_scored[name].values()),
                   "v2_missing_flow_count": 0, "graphs_cover_all_targets": True, "supervision_alignment_zero": True}
        else:
            exp = {"expected_target_windows": exp_targets[name][sp],
                   "v2_target_window_graphs": tgt_stats[name]["targets"].get(sp, 0),
                   "v2_target_windows_csv": tgt_stats[name]["targets"].get(sp, 0),
                   "scored_strict_split": exp_scored[name][sp],
                   "v2_missing_flow_count": 0, "graphs_cover_all_targets": True, "supervision_alignment_zero": True}
        for k, v in exp.items():
            gv = getattr(r, k)
            if isinstance(v, bool):
                if bool(gv) != v:
                    cov_mis.append((name, sp, k, gv, v))
            elif int(gv) != int(v):
                cov_mis.append((name, sp, k, int(gv), v))
    record("time_v2_target_coverage_csv", not cov_mis,
           "v2_target_coverage.csv: target windows, graphs, missing=0, coverage/supervision booleans and scored split counts all match independent recomputation",
           {"mismatches": 0}, {"mismatches": cov_mis[:8], "n": len(cov_mis)})

    # report claims
    phrases = ["144 / 49 / 110", "150 / 53 / 114", "150 / 52 / 113", "19,348",
               "28,679", "35,345", "missing_flow_count=0", "公开集", "模拟/最早起点假设", "条件上界",
               "20261230_1308"]
    miss = [p for p in phrases if p not in report]
    record("time_v2_report_claims", not miss,
           "time v2 report states target counts 144/49/110, 150/53/114, 150/52/113, v1 gap 19,348 resolved, v2 host/service n 28,679/35,345, missing=0, and the minute-only assumption caveats",
           {"missing": []}, {"missing": miss})
    ctx["time_v2"] = {"tgt_stats": tgt_stats, "fit_stats": {k: {kk: vv for kk, vv in v.items() if kk not in ("graphs", "by")} for k, v in fit_stats.items()},
                      "v1_cmp": v1_cmp, "report": report}


# ---------------------------------------------------------------------------
# 7. Tests, report links
# ---------------------------------------------------------------------------
def parse_unittest_log(text: str) -> dict:
    m = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", text)
    ran = int(m.group(1)) if m else None
    ok = re.search(r"^OK(?:\s|$)", text, re.M) is not None
    failed = re.search(r"^FAILED", text, re.M) is not None
    return {"ran": ran, "ok": ok and not failed, "failed": failed}


def run_suite(cmd, log_path, label, expected_ran):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=2400)
    text = "$ " + " ".join(cmd) + "\n--- STDOUT ---\n" + p.stdout + "\n--- STDERR ---\n" + p.stderr
    log_path.write_text(text + f"\n[exit code: {p.returncode}]\n", encoding="utf-8")
    parsed = parse_unittest_log(p.stdout + "\n" + p.stderr)
    parsed.update({"exit_code": p.returncode, "elapsed_s": round(time.time() - t0, 1),
                   "log": str(log_path.relative_to(ROOT)), "label": label})
    return parsed


def section_tests(args) -> None:
    log("\n== 7. Independent test runs ==")
    req_cmd = [sys.executable, "-B", "-m", "unittest", "tests.p2.test_strict_isolation",
               "tests.p2.test_refit", "tests.p2.test_strict_v2", "tests.p2.test_time_precision",
               "tests.p2.test_time_precision_v2", "-v"]
    disc_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/p2",
                "-p", "test_*.py", "-v"]
    if not args.skip_tests:
        req = run_suite(req_cmd, OUT / "tests_required_v2.log", "required_v2_modules", 71)
        txt = (OUT / "tests_required_v2.log").read_text(encoding="utf-8")
        new_ok = (re.search(r"test_fixture_flow_completes_in_same_split_unselected_window .*?\.\.\. ok", txt) is not None
                  and re.search(r"test_v2_creates_target_graph_at_avail_window_and_flow_supervised_there .*?\.\.\. ok", txt) is not None)
        record("tests_required_v2", req["exit_code"] == 0 and req["ok"] and req["ran"] == 71,
               "required v2 test modules: strict_isolation + refit + strict_v2 + time_precision + time_precision_v2 (71 tests)",
               {"exit_code": 0, "ran": 71, "ok": True},
               {"exit_code": req["exit_code"], "ran": req["ran"], "ok": req["ok"], "elapsed_s": req["elapsed_s"]})
        record("new_delayed_flow_unit_test", new_ok,
               "new regression test for flow starting in last old scored window and completing in a same-split unselected window ran and passed (test_fixture_flow_completes_in_same_split_unselected_window + test_v2_creates_target_graph_at_avail_window_and_flow_supervised_there)",
               {"present_and_ok": True}, {"present_and_ok": new_ok})
    else:
        txt = (OUT / "tests_required_v2.log").read_text(encoding="utf-8") if (OUT / "tests_required_v2.log").exists() else ""
        parsed = parse_unittest_log(txt)
        record("tests_required_v2", parsed["ok"] and parsed["ran"] == 71,
               "required v2 tests (verified from existing log; --skip-tests)", {"ran": 71, "ok": True}, parsed)
    if not args.skip_discover:
        disc = run_suite(disc_cmd, OUT / "tests_discover_v2.log", "full_discover", None)
        record("tests_discover_v2", disc["exit_code"] == 0 and disc["ok"] and (disc["ran"] or 0) >= 160,
               "full unittest discover -s tests/p2 -p 'test_*.py' -v (all p2/v2/m3 protocol tests)",
               {"exit_code": 0, "ok": True}, {"exit_code": disc["exit_code"], "ran": disc["ran"],
                                              "ok": disc["ok"], "elapsed_s": disc["elapsed_s"]})
    else:
        txt = (OUT / "tests_discover_v2.log").read_text(encoding="utf-8") if (OUT / "tests_discover_v2.log").exists() else ""
        parsed = parse_unittest_log(txt)
        record("tests_discover_v2", parsed["ok"] and (parsed["ran"] or 0) >= 160,
               "full discover (verified from existing log; --skip-discover)", {"ok": True}, parsed)


def section_links() -> None:
    log("\n== 8. Report links / referenced artifacts ==")
    specs = [("strict_v2", V2_STRICT / "report.md"), ("time_v2", TIME_V2 / "report.md")]
    if FOLD_CACHE is not None and (FOLD_CACHE / "report.md").exists():
        specs.append(("fold_cache", FOLD_CACHE / "report.md"))
    all_bad = {}
    for name, p in specs:
        text = p.read_text(encoding="utf-8")
        links = re.findall(r"\]\(([^)]+)\)", text)
        bad = []
        for l in links:
            if l.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = l.split("#")[0]
            if not target:
                continue
            if not (p.parent / target).resolve().exists():
                bad.append(l)
        all_bad[name] = {"n_links": len(links), "broken": bad}
    n_bad = sum(len(v["broken"]) for v in all_bad.values())
    record("v2_report_links", n_bad == 0,
           "local markdown links in strict v2 / time v2 / fold cache reports resolve to existing files",
           {"broken": []}, all_bad, status="PASS" if n_bad == 0 else "WARN")
    art_bad = {}
    for name, run in [("strict_v2", V2_STRICT), ("time_v2", TIME_V2)]:
        m = load_json(run / "manifest.json")
        a = m.get("artifacts", [])
        if isinstance(a, dict):
            paths = list(a.keys())
        else:
            paths = [x["path"] if isinstance(x, dict) else x for x in a]
        art_bad[name] = {"n": len(paths), "missing": [p for p in paths if not (run / p).exists()]}
    record("v2_manifest_artifacts_exist", all(not v["missing"] for v in art_bad.values()),
           "all artifacts listed in strict v2 / time v2 manifests exist on disk", {"missing": {}}, art_bad)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Independent audit of docs/111 strict v2")
    parser.add_argument("--strict-v2-run", default=None)
    parser.add_argument("--time-v2-run", default=None)
    parser.add_argument("--fold-cache", default=None)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-discover", action="store_true")
    args = parser.parse_args(argv)
    global V2_STRICT, TIME_V2, FOLD_CACHE
    if args.strict_v2_run:
        V2_STRICT = (ROOT / args.strict_v2_run) if not Path(args.strict_v2_run).is_absolute() else Path(args.strict_v2_run)
    if args.time_v2_run:
        TIME_V2 = (ROOT / args.time_v2_run) if not Path(args.time_v2_run).is_absolute() else Path(args.time_v2_run)
    if args.fold_cache:
        FOLD_CACHE = (ROOT / args.fold_cache) if not Path(args.fold_cache).is_absolute() else Path(args.fold_cache)
    else:
        cands = [p for p in sorted((ROOT / "results/p2").glob("m2_strict_v2_foldcache_*")) if "dev" not in p.name]
        if cands:
            FOLD_CACHE = cands[-1]
    t0 = time.time()
    log("P2 docs/111 strict v2 independent audit - results/audit_111/verify.py")
    log(f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    log(f"canonical: strict_v2={V2_STRICT.name} time_v2={TIME_V2.name} fold_cache={FOLD_CACHE.name if FOLD_CACHE else None}")
    ctx = {}
    section_hashes(args)
    section_raw(ctx)
    section_targets(ctx)
    section_v2(ctx)
    section_foldcache(ctx)
    section_time_v2(ctx)
    section_tests(args)
    section_links()
    # sections appended below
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
    # write check.txt atomically (keep previous output as check.prev.txt)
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
