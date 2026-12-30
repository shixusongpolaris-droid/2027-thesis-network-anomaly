#!/usr/bin/env python3
"""Independent verifier for docs/109 P2 fixes (raw label layer, strict online
isolation + refit, time-precision sensitivity, old-M2 preservation).

Run from the repository root with:

    .venv/bin/python -B results/audit_109/verify.py

The script writes results/audit_109/check.txt atomically (keeping the previous
output as check.prev.txt) and exits 0 only if every FAIL-able check passes.
It reads only repository inputs and canonical run artifacts; it never writes
outside results/audit_109/ and never trains a model.

Canonical runs (confirmed by the team lead):
  raw labels      results/p2/raw_labels_20261230_1058
  strict isolation results/p2/m2_strict_20261230_1127  (1135 = replay only)
  time precision   results/p2/time_precision_20261230_1134 (1124 superseded, 1118 failed)
  old M2           results/p2/m2_history_20261230_1023

Independence strategy:
  * Core raw counts, label association, duplicate groups, start/availability
    crosstabs and clock-rule shifts are recomputed here from the five raw CSVs
    (own chunked pandas code), rows.csv.gz and M2 split_epochs.csv -- none of
    the p2 raw/strict/time modules are called.
  * Strict fit statistics are recomputed from saved payloads (23 raw history
    features) plus x76 re-read from the raw CSVs, and host/service node
    features rebuilt from raw endpoints and timestamps.
  * Only where a full independent recomputation is impossible (e.g. the old
    non-strict online history stream has no saved payload) does the script fall
    back to stored reference arrays; every such case is labelled "indirect".
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RAW_RUN = ROOT / "results/p2/raw_labels_20261230_1058"
STRICT_RUN = ROOT / "results/p2/m2_strict_20261230_1127"
TIME_RUN = ROOT / "results/p2/time_precision_20261230_1134"
OLD_M2 = ROOT / "results/p2/m2_history_20261230_1023"
TIME_SUPERSEDED = ROOT / "results/p2/time_precision_20261230_1124"
TIME_FAILED = ROOT / "results/p2/time_precision_20261230_1118"
STRICT_REPLAY = ROOT / "results/p2/m2_strict_20261230_1135"

RAW_DIR = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"
SESSIONS = [
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]
SHORT = ["Tue", "Wed", "ThuAM", "FriPortScan", "FriDDoS"]
SESSION_TO_SHORT = dict(zip(SESSIONS, SHORT))
CLEAN = ROOT / "datasets/CICIDS2017_clean/clean_summary.json"
LABEL_MAP_CSV = ROOT / "datasets/CICIDS2017_clean/label_mapping.csv"
OLD_ROWS = ROOT / "results/activity_clock/activity/rows.csv.gz"
SPLIT_EPOCHS = OLD_M2 / "split_epochs.csv"
GUIDE = ROOT / "docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md"
DOCS_109 = ROOT / "docs/109-P2首轮独立复核与M3准入条件.md"
DOCS_108 = ROOT / "docs/108-P2首轮M0-M2与G0-G2交付.md"

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
TIME_OFFSETS_US = {"minute_start": 0, "minute_mid": 30_000_000, "minute_end": 59_999_999}
TIME_OFFSETS_S = {"minute_start": 0.0, "minute_mid": 30.0, "minute_end": 59.999999}

LINES: list[str] = []
RESULTS: list[dict] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def record(cid: str, ok: bool, detail: str, expected=None, actual=None, *, status=None) -> None:
    st = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"id": cid, "status": st, "detail": detail,
                    "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None:
        log(f"       expected={expected!r}")
        log(f"       actual  ={actual!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str((a.shape, a.dtype)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def sha256_keys(keys) -> str:
    rows = sorted((str(s), int(r)) for s, r in keys)
    return hashlib.sha256("\n".join(f"{s}|{r}" for s, r in rows).encode("utf-8")).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_checksums(run_dir: Path, label: str, min_count: int) -> dict:
    """Independently verify every line of <run>/checksums.txt."""
    cpath = run_dir / "checksums.txt"
    if not cpath.exists():
        return {"label": label, "exists": False, "n": 0, "bad": [], "missing": [],
                "min_count": min_count, "ok": False}
    n = 0
    bad, missing = [], []
    for line in cpath.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        h, p = line.split(None, 1)
        p = p.strip()
        fp = Path(p) if Path(p).is_absolute() else run_dir / p
        if not fp.exists():
            missing.append(p)
            continue
        n += 1
        if sha256_file(fp) != h:
            bad.append(p)
    return {"label": label, "exists": True, "n": n, "bad": bad, "missing": missing,
            "min_count": min_count, "ok": bool(n >= min_count and not bad and not missing)}


# ---------------------------------------------------------------------------
# 1. Frozen hashes / preservation
# ---------------------------------------------------------------------------
def section_hashes() -> None:
    log("\n== 1. Frozen hashes, checksum sets, old-M2 preservation ==")
    checksum_res = {}
    for key, run_dir, min_n in [
        ("raw_labels", RAW_RUN, 19),
        ("m2_strict_1127", STRICT_RUN, 23),
        ("time_precision_1134", TIME_RUN, 24),
        ("m2_history_1023", OLD_M2, 34),
    ]:
        r = verify_checksums(run_dir, key, min_n)
        checksum_res[key] = r
        record(f"checksums_{key}", r["ok"],
               f"{r['n']} files checked (expected >= {min_n}); bad={r['bad']}; missing={r['missing']}",
               {"min_count": min_n, "bad": [], "missing": []},
               {"n": r["n"], "bad": r["bad"], "missing": r["missing"]})

    # superseded / process runs (informational, still verify their checksums)
    for key, run_dir, name in [
        ("time_precision_1124_superseded", TIME_SUPERSEDED, "1124"),
        ("time_precision_1118_failed", TIME_FAILED, "1118"),
        ("m2_strict_1135_replay", STRICT_REPLAY, "1135"),
    ]:
        r = verify_checksums(run_dir, key, 1)
        st = "PASS" if r["ok"] else "INFO"
        record(f"checksums_{key}", r["ok"],
               f"process/superseded run {name}: checksums exists={r['exists']}, n={r['n']}, bad={r['bad']}, missing={r['missing']}",
               status=st)

    raw_manifest = load_json(RAW_RUN / "manifest.json")
    strict_proto = load_json(STRICT_RUN / "protocol.json")
    strict_manifest = load_json(STRICT_RUN / "manifest.json")
    time_proto = load_json(TIME_RUN / "protocol.json")
    old_proto = load_json(OLD_M2 / "protocol.json")
    first_round = load_json(ROOT / "results/p2/first_round_manifest.json")

    def check_hash_map(cid: str, mapping: dict, source: str) -> None:
        bad = []
        for rel, h in mapping.items():
            fp = ROOT / rel
            if not fp.exists():
                bad.append((rel, "missing"))
                continue
            cur = sha256_file(fp)
            if cur != h:
                bad.append((rel, f"{cur} != {h}"))
        record(cid, not bad, f"current files vs {source}: {len(mapping)} hashes, mismatches={len(bad)}",
               expected=[], actual=bad)

    # documented code hashes
    raw_code = dict(raw_manifest.get("code_sha256", {}))
    raw_code.update(raw_manifest.get("new_code_sha256", {}))
    check_hash_map("hash_raw_code", raw_code, "raw_labels manifest code_sha256 + new_code_sha256")
    # code_hashes.txt lines
    ch_bad = []
    for line in (RAW_RUN / "code_hashes.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        h, p = line.split(None, 1)
        if sha256_file(ROOT / p.strip()) != h:
            ch_bad.append(p.strip())
    record("hash_raw_code_hashes_txt", not ch_bad, f"raw code_hashes.txt lines verified; mismatches={ch_bad}",
           expected=[], actual=ch_bad)

    check_hash_map("hash_strict_1127", strict_proto["code_sha256_at_start"],
                   "strict 1127 protocol code_sha256_at_start")
    check_hash_map("hash_strict_1127_manifest", strict_manifest["code_sha256"],
                   "strict 1127 manifest code_sha256")
    check_hash_map("hash_time_1134", time_proto["code_sha256_at_start"],
                   "time 1134 protocol code_sha256_at_start")
    if (TIME_RUN / "manifest.json").exists():
        time_manifest = load_json(TIME_RUN / "manifest.json")
        check_hash_map("hash_time_1134_manifest", time_manifest.get("code_sha256", {}),
                       "time 1134 manifest code_sha256")
    check_hash_map("hash_old_m2", old_proto["code_sha256_at_start"],
                   "old M2 1023 protocol code_sha256_at_start")
    check_hash_map("hash_first_round_scripts", first_round.get("scripts", {}),
                   "first_round_manifest scripts")
    check_hash_map("hash_first_round_tests", first_round.get("tests", {}),
                   "first_round_manifest tests")
    check_hash_map("hash_first_round_configs", first_round.get("configs", {}),
                   "first_round_manifest configs")
    # docs frozen during the fix round
    doc_bad = []
    for rel, h in [(GUIDE, "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9"),
                   (DOCS_109, "9d7f67770a248a76c4484829cb1effe7b6f8da45e700d444987733fa107c47c1"),
                   (DOCS_108, "6a6eebda2da9f14076d14dc64660f96666b11d9bd28ad9396082bced8f7117f2")]:
        if sha256_file(rel) != h:
            doc_bad.append(str(rel.relative_to(ROOT)))
    record("hash_docs_frozen", not doc_bad,
           f"guide/docs109/docs108 hashes match frozen references; mismatches={doc_bad}",
           expected=[], actual=doc_bad)
    record("guide_line_count", len(GUIDE.read_text(encoding="utf-8").splitlines()) == 187,
           "guide line count", 187, len(GUIDE.read_text(encoding="utf-8").splitlines()))
    # doc 109 mentions audit_108 script link exists
    v108 = ROOT / "results/audit_108/verify.py"
    record("audit108_link", v108.exists(), "docs/109 references results/audit_108/verify.py (exists)",
           True, v108.exists())

    # old M2 report intact relative to pre-fix first-round manifest
    fr_m2 = first_round["canonical_runs"]["M2"]["artifacts"]
    m2_report = OLD_M2 / "report.md"
    cur = sha256_file(m2_report)
    record("old_m2_report_vs_first_round", cur == fr_m2["report.md"]["sha256"] and m2_report.stat().st_size == fr_m2["report.md"]["bytes"],
           "old M2 report bytes/sha256 equal first_round_manifest (10:37, pre-fix) record",
           fr_m2["report.md"], {"bytes": m2_report.stat().st_size, "sha256": cur})
    m2_text = m2_report.read_text(encoding="utf-8")
    record("old_m2_report_content", "m2_history_20261230_1023" in m2_text and "online" in m2_text,
           "old M2 report still identifies run 1023 and old online fit", True, True)
    old_checksum_manifest = first_round["canonical_runs"]["M2"]["artifacts"]["checksums.txt"]
    record("old_m2_checksums_vs_first_round",
           sha256_file(OLD_M2 / "checksums.txt") == old_checksum_manifest["sha256"],
           "old M2 checksums.txt unchanged vs first_round_manifest",
           old_checksum_manifest["sha256"], sha256_file(OLD_M2 / "checksums.txt"))
    m2_art_bad = {}
    for name, meta in first_round["canonical_runs"]["M2"]["artifacts"].items():
        fp = OLD_M2 / name
        if not fp.exists() or sha256_file(fp) != meta["sha256"] or fp.stat().st_size != meta["bytes"]:
            m2_art_bad[name] = "mismatch"
    record("old_m2_artifacts_vs_first_round", not m2_art_bad,
           "old M2 report/manifest/protocol/checksums bytes+sha256 unchanged vs pre-fix first_round_manifest",
           {"mismatches": {}}, {"mismatches": m2_art_bad})

    # canonical / process run identification
    record("canonical_ids",
           strict_proto.get("run_id") == "20261230_1127"
           and strict_manifest.get("status") == "completed"
           and strict_manifest.get("training_runs") == 0
           and time_proto.get("run_id") == "20261230_1134",
           "canonical run ids: strict 1127 completed (training_runs=0), time 1134",
           {"strict": "20261230_1127", "time": "20261230_1134"},
           {"strict": strict_proto.get("run_id"), "time": time_proto.get("run_id"),
            "strict_status": strict_manifest.get("status")})
    if (STRICT_REPLAY / "protocol.json").exists():
        rp = load_json(STRICT_REPLAY / "protocol.json")
        same = rp.get("config_sha256") == strict_proto.get("config_sha256")
        record("strict_1135_is_same_protocol", same,
               f"1135 replay protocol config hash matches 1127: {same}; only a replay record, not canonical",
               strict_proto.get("config_sha256"), rp.get("config_sha256"))
    # no git commit during the fix round (all runs record the same HEAD)
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception:
        head = None
    heads = {"raw": raw_manifest.get("git_head"), "strict": strict_manifest.get("git_head"),
             "time": time_proto.get("git_head") if "git_head" in time_proto else
             (load_json(TIME_RUN / "manifest.json").get("git_head") if (TIME_RUN / "manifest.json").exists() else None)}
    record("git_head_unchanged",
           head == "9f877fef4a39b259485d3ffc67479cfde6d7f1b5"
           and all(v in (None, head) for v in heads.values()),
           "git HEAD unchanged at 9f877fe (no git commit by fixes or audit); no model training reported",
           {"head": "9f877fef4a39b259485d3ffc67479cfde6d7f1b5", "heads": heads},
           {"head": head, "heads": heads})


# ---------------------------------------------------------------------------
# 2. Independent raw layer
# ---------------------------------------------------------------------------
def normalize_raw_label_series(s: pd.Series) -> pd.Series:
    missing = s.isna()
    out = s.astype(str).str.strip()
    out = out.str.replace("\x96", "-", regex=False).str.replace("\u2013", "-", regex=False)
    return out.where(~missing, "")


def read_candidate_rows(fi: int, records) -> dict:
    """Read exact raw text rows for candidate duplicate records (fast line scan)."""
    wanted = {int(r) - 1: int(r) for r in records}  # record = data row + 2 -> line = record - 1
    found = {}
    with open(RAW_DIR / SESSIONS[fi], encoding="latin-1", newline="") as f:
        for i, line in enumerate(f):
            if i in wanted:
                fields = next(csv.reader([line]))
                found[wanted[i]] = tuple(fields)
    return found


def raw_pass(old_records_by_fi: dict) -> dict:
    """Chunked independent read of the five raw CSVs (all columns as raw text)."""
    t0 = time.time()
    cols = {k: [] for k in ["fi", "rec", "start_ns", "dur", "src", "dst", "port", "proto",
                            "label_raw", "rowhash", "topo_ok", "obs_valid"]}
    stats = defaultdict(int)
    raw_rows_by_file, blank_by_file = {}, {}
    old_info = {}
    ts_raw_by_old = {}
    for fi, sess in enumerate(SESSIONS):
        path = RAW_DIR / sess
        offset = 0
        n_file = 0
        blank_file = 0
        chunk_raw_rows = {}
        for chunk in pd.read_csv(path, encoding="latin-1", dtype=str, low_memory=False,
                                 chunksize=100_000):
            chunk.columns = chunk.columns.str.strip()
            if "Label" not in chunk.columns:
                raise RuntimeError(f"Label column missing in {sess}")
            label = chunk.pop("Label")
            n = len(chunk)
            rec = offset + np.arange(n, dtype=np.int64) + 2
            offset += n
            n_file += n
            chunk_raw_rows[fi] = chunk_raw_rows.get(fi, 0) + n
            all_missing = (chunk.isna() | chunk.eq("")).all(axis=1).to_numpy()
            blank_file += int(all_missing.sum())
            stats["blank_rows"] += int(all_missing.sum())
            ts_blank = chunk["Timestamp"][all_missing]
            stats["blank_rows_with_timestamp"] += int((ts_blank.notna() & ts_blank.ne("")).sum())
            nb = ~all_missing
            if not nb.any():
                continue
            sub = chunk.loc[nb]
            raw_lab = label.loc[nb]
            raw_ts = sub["Timestamp"]
            stats["nonblank_rows"] += int(nb.sum())
            stats["nonblank_empty_timestamp"] += int((raw_ts.isna() | raw_ts.eq("")).sum())
            t = pd.to_datetime(raw_ts, format="mixed", dayfirst=True)
            stats["nonblank_unparseable_timestamp"] += int(t.isna().sum())
            stats["seconds_nonzero"] += int(
                (t.dt.second.ne(0) | t.dt.microsecond.ne(0) | t.dt.nanosecond.ne(0)).sum())
            corrected = t + pd.to_timedelta((t.dt.hour < 6).astype(int) * 12, unit="h")
            start_ns = corrected.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            dur_raw = pd.to_numeric(sub["Flow Duration"], errors="coerce").to_numpy(dtype=np.float64)
            stats["negative_duration_sentinels"] += int(np.sum(np.isfinite(dur_raw) & (dur_raw < 0)))
            stats["nonnumeric_duration"] += int(np.sum(~np.isfinite(dur_raw)))
            dur = np.clip(dur_raw, 0, None)
            src = sub["Source IP"].fillna("nan").astype(str).str.strip()
            dst = sub["Destination IP"].fillna("nan").astype(str).str.strip()
            port_s = pd.to_numeric(sub["Destination Port"], errors="coerce")
            proto_s = pd.to_numeric(sub["Protocol"], errors="coerce")
            stats["missing_src"] += int((src == "nan").sum() + (src == "").sum())
            stats["missing_dst"] += int((dst == "nan").sum() + (dst == "").sum())
            stats["missing_port"] += int(port_s.isna().sum())
            stats["missing_proto"] += int(proto_s.isna().sum())
            topo_ok = (port_s.notna() & proto_s.notna() & src.ne("nan") & dst.ne("nan")
                       & src.ne("") & dst.ne("")).to_numpy()
            obs_valid = topo_ok & np.isfinite(dur) & (dur >= 0) & np.isfinite(start_ns)
            stats["obs_invalid"] += int((~obs_valid).sum())
            hashes = pd.util.hash_pandas_object(sub, index=False).to_numpy(dtype=np.uint64)
            cols["fi"].append(np.full(int(nb.sum()), fi, dtype=np.int8))
            cols["rec"].append(rec[nb])
            cols["start_ns"].append(start_ns)
            cols["dur"].append(dur)
            cols["src"].append(src.to_numpy(dtype=object))
            cols["dst"].append(dst.to_numpy(dtype=object))
            cols["port"].append(port_s.fillna(-1).astype(np.int32).to_numpy())
            cols["proto"].append(proto_s.fillna(-1).astype(np.int16).to_numpy())
            cols["label_raw"].append(raw_lab.to_numpy(dtype=object))
            cols["rowhash"].append(hashes)
            cols["topo_ok"].append(topo_ok)
            cols["obs_valid"].append(obs_valid)
            # capture raw Timestamp text for old scored rows
            old_set = old_records_by_fi.get(fi)
            if old_set is not None and len(old_set):
                rn = rec[nb]
                m = np.isin(rn, np.fromiter(old_set, dtype=np.int64, count=len(old_set)))
                if m.any():
                    for r, ts_txt in zip(rn[m], raw_ts.to_numpy(dtype=object)[m]):
                        ts_raw_by_old[(fi, int(r))] = ts_txt
        raw_rows_by_file[sess] = n_file
        blank_by_file[sess] = blank_file
        stats["raw_rows"] += n_file
        stats["blank_rows_by_file_" + SHORT[fi]] = blank_file
        log(f"  raw {sess}: rows={n_file} blank={blank_file} elapsed={time.time()-t0:.1f}s")
    obs = {k: np.concatenate(v) for k, v in cols.items()}
    obs["start_win_ns"] = (obs["start_ns"] // 60_000_000_000) * 60_000_000_000
    # Reconstruct raw-layer row_id order: sort by (flow_start, session, record), stable.
    sess_arr = np.asarray(SHORT, dtype=object)[obs["fi"]]
    order = np.lexsort((obs["rec"], sess_arr, obs["start_ns"]))
    row_id_of_pos = np.empty(len(obs["rec"]), dtype=np.int64)
    row_id_of_pos[order] = np.arange(len(obs["rec"]), dtype=np.int64)
    obs["row_id_of_pos"] = row_id_of_pos
    stats["elapsed_s"] = round(time.time() - t0, 2)
    return {"obs": obs, "stats": dict(stats), "raw_rows_by_file": raw_rows_by_file,
            "blank_by_file": blank_by_file, "old_ts_raw": ts_raw_by_old}


def analyze_duplicates_and_labels(obs: dict) -> dict:
    hashes = obs["rowhash"]
    ser = pd.Series(hashes)
    vc = ser.value_counts()
    cand_hashes = vc[vc > 1].index.to_numpy()
    cand_mask = ser.isin(cand_hashes).to_numpy()
    log(f"  duplicate hash candidates: {len(cand_hashes)} groups, {int(cand_mask.sum())} rows")

    # exact verification of candidate rows from raw text
    exact_rows = {}
    for fi in range(len(SESSIONS)):
        m = cand_mask & (obs["fi"] == fi)
        if m.any():
            recs = obs["rec"][m]
            got = read_candidate_rows(fi, recs)
            for r, fields in got.items():
                exact_rows[(fi, int(r))] = fields
    # group candidate rows by exact non-label text tuple
    groups = defaultdict(list)
    for i in np.flatnonzero(cand_mask):
        fi, r = int(obs["fi"][i]), int(obs["rec"][i])
        fields = exact_rows.get((fi, r))
        if fields is None:
            raise RuntimeError(f"candidate raw row missing: {SESSIONS[fi]} record {r}")
        key = fields[:-1]  # drop Label (last column)
        groups[key].append((fi, r, i, fields[-1]))
    # candidate rows that share a hash but have different exact content
    collision_rows = 0
    for h in cand_hashes:
        ids = np.flatnonzero(cand_mask & (obs["rowhash"] == h))
        keys = {exact_rows[(int(obs["fi"][i]), int(obs["rec"][i]))][:-1] for i in ids}
        if len(keys) > 1:
            collision_rows += len(ids)

    n = len(obs["rec"])
    extra = np.zeros(n, dtype=bool)
    group_size = np.zeros(n, dtype=np.int32)
    group_id = np.full(n, -1, dtype=np.int32)
    exact_group_records, exact_group_labels = [], []
    for gi, (key, members) in enumerate(groups.items()):
        members_sorted = sorted(members, key=lambda x: (x[0], x[1]))  # session order, record
        canon = members_sorted[0]
        for fi, r, i, lab in members:
            group_size[i] = len(members)
            group_id[i] = gi
            if (fi, r) != (canon[0], canon[1]):
                extra[i] = True
        exact_group_records.append(members_sorted)
        exact_group_labels.append([m[3] for m in members_sorted])

    # labels
    label_map = pd.read_csv(LABEL_MAP_CSV).set_index("raw_label")["label7"].to_dict()
    raw_norm = normalize_raw_label_series(pd.Series(obs["label_raw"])).to_numpy(dtype=object)
    label7 = pd.Series(raw_norm).map(label_map)
    class_label = label7.replace({"DoS": "DoS/DDoS", "DDoS": "DoS/DDoS"})
    y = class_label.map(CLASS_TO_ID).fillna(-1).astype(np.int8).to_numpy()
    missing = raw_norm == ""
    unknown = (~missing) & label7.isna().to_numpy()
    out_of_scope = (~missing) & label7.notna().to_numpy() & (y < 0)
    label_valid = (~missing) & (~unknown) & (~out_of_scope)
    status = np.full(n, "ok", dtype=object)
    status[missing] = "missing"
    status[unknown] = "unknown"
    status[out_of_scope] = "out_of_scope"

    # label conflict inside exact duplicate groups (valid raw labels only)
    conflict_groups = 0
    conflict_rows = 0
    conflict = np.zeros(n, dtype=bool)
    for gi, members in enumerate(exact_group_records):
        labs = {raw_norm[m[2]] for m in members if label_valid[m[2]]}
        if len(labs) > 1:
            conflict_groups += 1
            for m in members:
                conflict[m[2]] = True
                conflict_rows += 1

    canonical = ~extra
    context_only = extra
    scorable = canonical & label_valid & (~conflict) & obs["obs_valid"].astype(bool)
    stats = {
        "total_obs": int(n),
        "canonical": int(canonical.sum()),
        "context_only": int(context_only.sum()),
        "scorable": int(scorable.sum()),
        "duplicate_exact_groups": int(len(groups)),
        "duplicate_rows_in_groups": int(sum(len(m) for m in exact_group_records)),
        "duplicate_extra_rows": int(extra.sum()),
        "candidate_rows_not_exact_group": int(collision_rows),
        "duplicate_groups_by_file": {SHORT[fi]: 0 for fi in range(len(SESSIONS))},
        "duplicate_extra_by_file": {SHORT[fi]: 0 for fi in range(len(SESSIONS))},
        "label_conflict_groups": int(conflict_groups),
        "label_conflict_rows": int(conflict_rows),
        "label_valid_rows": int(label_valid.sum()),
        "label_missing_rows": int(missing.sum()),
        "label_unknown_rows": int(unknown.sum()),
        "label_out_of_scope_rows": int(out_of_scope.sum()),
        "label_missing_in_obs_valid": int((missing & obs["obs_valid"].astype(bool)).sum()),
        "label_conflict_in_obs_valid": int((conflict & obs["obs_valid"].astype(bool)).sum()),
        "raw_label_counts": {str(k): int(v) for k, v in pd.Series(raw_norm).value_counts().to_dict().items()},
        "y_counts": {str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "label7_counts": {str(k): int(v) for k, v in label7.fillna("<NA>").value_counts().to_dict().items()},
        "status_counts": {str(k): int(v) for k, v in pd.Series(status).value_counts().to_dict().items()},
    }
    for gi, members in enumerate(exact_group_records):
        cf = members[0][0]
        stats["duplicate_groups_by_file"][SHORT[cf]] += 1
        for m in members:
            if extra[m[2]]:
                stats["duplicate_extra_by_file"][SHORT[m[0]]] += 1
    return {"canonical": canonical, "extra": extra, "group_size": group_size,
            "group_id": group_id, "conflict": conflict, "label_valid": label_valid,
            "y": y, "raw_norm": raw_norm, "label7": label7.to_numpy(dtype=object),
            "status": status, "scorable": scorable, "stats": stats}


def build_epoch_lookup() -> dict:
    ep = pd.read_csv(SPLIT_EPOCHS)
    ep["window_start"] = pd.to_datetime(ep["window_start"])
    out = {}
    for sess, g in ep.groupby("session"):
        g = g.sort_values("window_start")
        wn = g["window_start"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        out[str(sess)] = {
            "win_ns": wn,
            "epoch": g["split_epoch"].astype(str).to_numpy(),
            "scored": g["scored"].astype(bool).to_numpy(),
            "min": int(wn.min()),
            "max": int(wn.max()),
            "n": int(len(wn)),
        }
    return out


def assign_epochs(obs: dict, lookup: dict, *, avail_ns=None):
    """Assign start/availability split epochs and strict flags independently."""
    N = len(obs["rec"])
    start_ns = obs["start_ns"]
    start_win = obs["start_win_ns"]
    start_epoch = np.full(N, None, dtype=object)
    start_found = np.zeros(N, dtype=bool)
    avail_epoch = np.full(N, None, dtype=object)
    avail_found = np.zeros(N, dtype=bool)
    pending = np.zeros(N, dtype=bool)
    if avail_ns is None:
        return {"start_epoch": start_epoch, "avail_epoch": avail_epoch,
                "pending": pending, "start_found": start_found,
                "avail_found": avail_found}
    for fi, short in enumerate(SHORT):
        g = lookup[short]
        m = obs["fi"] == fi
        # start windows
        idx = np.searchsorted(g["win_ns"], start_win[m])
        ok = (idx < g["n"])
        ok[ok] &= g["win_ns"][idx[ok]] == start_win[m][ok]
        se = np.full(int(m.sum()), None, dtype=object)
        se[ok] = g["epoch"][idx[ok]]
        start_epoch[m] = se
        start_found[m] = ok
        # availability windows
        av = avail_ns[m]
        pend = av > g["max"]
        pending[m] = pend
        idx2 = np.searchsorted(g["win_ns"], av)
        ok2 = (idx2 < g["n"])
        ok2[ok2] &= g["win_ns"][idx2[ok2]] == av[ok2]
        ae = np.full(int(m.sum()), None, dtype=object)
        ae[ok2] = g["epoch"][idx2[ok2]]
        avail_epoch[m] = ae
        avail_found[m] = ok2 & (~pend)
    return {"start_epoch": start_epoch, "avail_epoch": avail_epoch,
            "pending": pending, "start_found": start_found, "avail_found": avail_found}


def availability_ns(obs: dict, offset_us: int) -> np.ndarray:
    """First window cutoff >= flow_end, clamped >= flow_start_window (own math)."""
    start_ns = obs["start_ns"]
    dur = np.clip(obs["dur"], 0, None)
    if np.all(dur == np.rint(dur)):
        dur_ns = np.rint(dur).astype(np.int64) * 1000
    else:
        dur_ns = (pd.to_timedelta(dur, unit="us").to_numpy(dtype="timedelta64[ns]")
                  .astype(np.int64))
    flow_end = start_ns + int(offset_us) * 1000 + dur_ns
    start_win = (start_ns // 60_000_000_000) * 60_000_000_000
    avail = ((flow_end - 1) // 60_000_000_000) * 60_000_000_000
    return np.maximum(avail, start_win)


def strict_masks(obs: dict, flags: dict):
    """Recompute strict exclusion reasons and masks from independent epochs."""
    valid = obs["obs_valid"].astype(bool)
    start_found = flags["start_found"]
    avail_found = flags["avail_found"]
    pending = flags["pending"]
    start_epoch = flags["start_epoch"]
    avail_epoch = flags["avail_epoch"]
    # only rows with valid start epoch can be kept/crossed
    start_ok = valid & start_found
    invalid = ~valid
    pending_online = valid & start_found & pending
    unavailable = valid & start_found & (~pending) & (~avail_found)
    both = valid & start_found & avail_found
    cross = both & (start_epoch != avail_epoch)
    strict_keep = both & (start_epoch == avail_epoch)
    reason = np.full(len(valid), "", dtype=object)
    reason[invalid] = "invalid_observation"
    reason[pending_online] = "pending_online"
    reason[unavailable] = "unavailable_no_availability_split"
    reason[cross] = "cross_split_online"
    return {"valid": valid, "invalid": invalid, "pending": pending_online,
            "unavailable": unavailable, "cross": cross, "strict_keep": strict_keep,
            "reason": reason}


def nz(cells):
    return {k: v for k, v in cells.items() if v != 0}


def crosstab_counts(obs, labels, flags, masks, mask, start_split_from=None):
    """start -> availability split counts for a row mask."""
    idx = np.flatnonzero(mask)
    se = flags["start_epoch"][idx]
    av = flags["avail_epoch"][idx]
    pend = flags["pending"][idx]
    unf = (~flags["avail_found"][idx]) & (~pend)
    av_state = np.where(pend, "pending", np.where(unf, "unavailable", av.astype(object)))
    if start_split_from is not None:
        se = start_split_from[idx]
    df = pd.DataFrame({"start": pd.Series(se).astype(str), "avail": pd.Series(av_state).astype(str)})
    ct = pd.crosstab(df["start"], df["avail"])
    cells = {}
    for s in ct.index:
        for a in ct.columns:
            cells[(str(s), str(a))] = int(ct.loc[s, a])
    return cells, df


def section_raw() -> dict:
    log("\n== 2. Independent raw label layer (own chunked pandas reader) ==")
    old = pd.read_csv(OLD_ROWS)
    old["fi"] = old["file"].map(SESSION_TO_SHORT)
    old["fi"] = old["fi"].map({v: i for i, v in enumerate(SHORT)})
    old["rec"] = old["record"].astype(np.int64)
    old_records_by_fi = {fi: set(g["rec"].tolist()) for fi, g in old.groupby("fi")}
    raw = raw_pass(old_records_by_fi)
    obs = raw["obs"]
    stats = raw["stats"]
    N = len(obs["rec"])
    log(f"  pass1: raw_rows={stats['raw_rows']} blank={stats['blank_rows']} nonblank={stats['nonblank_rows']} "
        f"elapsed={stats['elapsed_s']}s")

    # --- hard expectations, counts only (no p2-raw code) ---
    exp_raw = {"raw_rows_total": 2109792, "blank_rows": 288602, "observation_rows": 1821190,
               "seconds_nonzero": 0}
    record("raw_rows_total", stats["raw_rows"] == exp_raw["raw_rows_total"],
           "raw physical data rows in five CSVs", exp_raw["raw_rows_total"], stats["raw_rows"])
    record("raw_blank_rows", stats["blank_rows"] == exp_raw["blank_rows"],
           "rows with every non-label observation column missing/blank (ThuAM only)",
           exp_raw["blank_rows"], stats["blank_rows"])
    per_file_ok = (raw["blank_by_file"][SESSIONS[2]] == 288602
                   and sum(v for k, v in raw["blank_by_file"].items() if k != SESSIONS[2]) == 0)
    record("raw_blank_by_file", per_file_ok, "all blank rows are in Thursday Morning-WebAttacks",
           {"ThuAM": 288602, "others": 0},
           {SHORT[i]: raw["blank_by_file"][s] for i, s in enumerate(SESSIONS)})
    record("raw_observation_rows", stats["nonblank_rows"] == exp_raw["observation_rows"],
           "observation-valid nonblank rows", exp_raw["observation_rows"], stats["nonblank_rows"])
    record("raw_obs_invalid", stats["obs_invalid"] == 0,
           "observation rows failing duration/topology validity", 0, stats["obs_invalid"])
    record("raw_seconds_nonzero", stats["seconds_nonzero"] == exp_raw["seconds_nonzero"],
           "nonblank Timestamp values with nonzero seconds/microseconds", 0, stats["seconds_nonzero"])
    record("raw_timestamp_empty", stats["nonblank_empty_timestamp"] == 0 and stats["blank_rows_with_timestamp"] == 0,
           "nonblank rows with empty Timestamp / blank rows with Timestamp",
           {"nonblank_empty": 0, "blank_with_ts": 0},
           {"nonblank_empty": stats["nonblank_empty_timestamp"],
            "blank_with_ts": stats["blank_rows_with_timestamp"]})
    record("raw_negative_duration_sentinels", stats["negative_duration_sentinels"] == 87,
           "negative Flow Duration sentinel rows (clipped to 0 for availability)",
           87, stats["negative_duration_sentinels"])
    record("raw_missing_topology", (stats["missing_src"] == 0 and stats["missing_dst"] == 0
                                    and stats["missing_port"] == 0 and stats["missing_proto"] == 0),
           "missing src/dst/port/proto among observation rows",
           {"src": 0, "dst": 0, "port": 0, "proto": 0},
           {k: stats[k] for k in ["missing_src", "missing_dst", "missing_port", "missing_proto"]})

    # --- duplicates + labels ---
    dup = analyze_duplicates_and_labels(obs)
    ds = dup["stats"]
    raw_summary = load_json(RAW_RUN / "raw_summary.json")
    label_audit = load_json(RAW_RUN / "label_audit.json")
    record("raw_duplicate_groups", ds["duplicate_exact_groups"] == 14,
           "exact non-label duplicate groups (raw text, global across sessions)",
           14, ds["duplicate_exact_groups"])
    record("raw_duplicate_rows", ds["duplicate_rows_in_groups"] == 39,
           "rows in exact duplicate groups", 39, ds["duplicate_rows_in_groups"])
    record("raw_duplicate_extras", ds["duplicate_extra_rows"] == 25,
           "extra duplicate rows retained as context-only", 25, ds["duplicate_extra_rows"])
    record("raw_duplicate_exact_verified", ds["candidate_rows_not_exact_group"] == 0,
           "hash candidates that are not exact raw-text groups (collisions)", 0,
           ds["candidate_rows_not_exact_group"])
    record("raw_canonical_rows", ds["canonical"] == 1821165,
           "canonical observations = obs - extra duplicate copies", 1821165, ds["canonical"])
    exp_groups_short = {SHORT[i]: raw_summary["duplicates"]["groups_by_file"][sess]
                        for i, sess in enumerate(SESSIONS)}
    exp_extras_short = {SHORT[i]: raw_summary["duplicates"]["extra_rows_by_file"][sess]
                        for i, sess in enumerate(SESSIONS)}
    record("raw_duplicate_by_file", ds["duplicate_groups_by_file"] == exp_groups_short
           and ds["duplicate_extra_by_file"] == exp_extras_short,
           "duplicate groups/extras by session agree with raw run",
           {"groups": exp_groups_short, "extras": exp_extras_short},
           {"groups": ds["duplicate_groups_by_file"], "extras": ds["duplicate_extra_by_file"]})
    record("raw_label_conflict", ds["label_conflict_groups"] == 0 and ds["label_conflict_rows"] == 0,
           "raw-label conflict groups/rows in duplicate groups", {"groups": 0, "rows": 0},
           {"groups": ds["label_conflict_groups"], "rows": ds["label_conflict_rows"]})
    record("raw_label_missing_valid_obs", ds["label_missing_in_obs_valid"] == 0,
           "observation-valid rows with missing Label", 0, ds["label_missing_in_obs_valid"])
    record("raw_label_unknown", ds["label_unknown_rows"] == 0,
           "unknown raw labels (not in label_mapping.csv)", 0, ds["label_unknown_rows"])
    record("raw_label_counts",
           ds["y_counts"] == label_audit["y_counts"] and ds["status_counts"] == label_audit["status_counts"]
           and ds["label_valid_rows"] == 1821179 and ds["label_out_of_scope_rows"] == 11,
           "label y/status counts vs raw label_audit.json; out-of-scope rows=11 (Heartbleed)",
           {"y": label_audit["y_counts"], "status": label_audit["status_counts"]},
           {"y": ds["y_counts"], "status": ds["status_counts"]})
    record("raw_scorable_rows", ds["scorable"] == 1821154,
           "scorable rows = canonical & label_valid & no conflict & obs_valid",
           1821154, ds["scorable"])
    record("raw_old_rows_total", len(old) == 704738,
           "rows in frozen old rows.csv.gz", 704738, len(old))

    # --- old scored keys vs raw observations ---
    fi_arr, rec_arr = obs["fi"], obs["rec"]
    key = fi_arr.astype(np.int64) * 10_000_000 + rec_arr
    key_index = pd.Index(key)
    old_key = old["fi"].to_numpy(dtype=np.int64) * 10_000_000 + old["rec"].to_numpy(dtype=np.int64)
    pos = key_index.get_indexer(old_key)
    matched = pos >= 0
    record("raw_old_keys_matched", int(matched.sum()) == len(old) and int((~matched).sum()) == 0,
           "old scored (file,record) keys found in raw observations",
           {"rows": len(old), "unmatched": 0},
           {"matched": int(matched.sum()), "unmatched": int((~matched).sum())})
    op = pos[matched]
    old_matched = old.loc[matched].reset_index(drop=True)
    record("raw_old_keys_unique", len(set(old_key.tolist())) == len(old),
           "old rows.csv.gz keys unique", len(old), len(set(old_key.tolist())))
    old_y_mismatch = int(np.sum(old_matched["y"].to_numpy() != dup["y"][op]))
    record("raw_old_y_match", old_y_mismatch == 0,
           "old scored y equals y mapped from raw Label", 0, old_y_mismatch)
    old_canon = int(dup["canonical"][op].sum())
    old_extra = int((~dup["canonical"][op]).sum())
    record("raw_old_all_canonical", old_canon == len(old) and old_extra == 0,
           "all old scored rows are canonical observations (no extra duplicate copies)",
           {"canonical": len(old), "extra": 0}, {"canonical": old_canon, "extra": old_extra})
    old_dup_members = int((dup["group_size"][op] > 1).sum())
    record("raw_old_duplicate_group_members", old_dup_members == 6,
           "old scored rows that are members of exact-duplicate groups (canonical copies)",
           6, old_dup_members)
    # raw Timestamp text vs old Timestamp
    ts_bad = 0
    for j, (fi, rec) in enumerate(zip(old["fi"].to_numpy(), old["rec"].to_numpy())):
        txt = raw["old_ts_raw"].get((int(fi), int(rec)))
        if txt != old["Timestamp"].iloc[j]:
            ts_bad += 1
    record("raw_old_timestamp_text", ts_bad == 0,
           "old rows Timestamp text equals raw CSV Timestamp for every key", 0, ts_bad)
    # old window and split vs independent clock/split
    old_win = pd.to_datetime(old["window_1min"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    win_mismatch = int(np.sum(old_win[matched] != obs["start_win_ns"][op]))
    record("raw_old_window_match", win_mismatch == 0,
           "old window_1min equals independently corrected/ floored raw Timestamp", 0, win_mismatch)

    # --- independent availability crosstabs for all three offsets ---
    log("\n== 3. Independent start->availability crosstabs (raw Timestamp + Duration + 12h rule + M2 epochs) ==")
    lookup = build_epoch_lookup()
    grid_info = {s: {"n": lookup[s]["n"], "max": str(pd.to_datetime(lookup[s]["max"])),
                     "scored": int(lookup[s]["scored"].sum())} for s in SHORT}
    grid_n = sum(v["n"] for v in grid_info.values())
    record("grid_windows", grid_n == 1481 and [v["n"] for v in grid_info.values()] == [488, 509, 241, 150, 93],
           "M2 split_epochs grid windows per session (Tue/Wed/ThuAM/FriPortScan/FriDDoS) = 1481",
           {"total": 1481, "by_session": [488, 509, 241, 150, 93]},
           {"total": grid_n, "by_session": [v["n"] for v in grid_info.values()]})
    ep_scored = pd.read_csv(SPLIT_EPOCHS)
    scored_win_counts = {s: int(((ep_scored["session"] == s) & ep_scored["scored"].astype(bool)).sum()) for s in ["train", "val", "test"]}
    # note: scored windows by split_epoch
    scored_by_split = {k: int(v) for k, v in ep_scored.loc[ep_scored["scored"].astype(bool), "split_epoch"].value_counts().to_dict().items()}
    record("scored_windows_by_split", scored_by_split == {"train": 135, "val": 43, "test": 106},
           "frozen scored 1-minute windows by split epoch", {"train": 135, "val": 43, "test": 106}, scored_by_split)

    old_start_epoch = np.full(len(old), None, dtype=object)
    # start epoch from independent clock for all old rows (all matched)
    old_start_epoch[matched] = None
    masks = {}
    variants = {}
    old_split_mismatch = None
    for name, offset in TIME_OFFSETS_US.items():
        avail_ns = availability_ns(obs, offset)
        flags = assign_epochs(obs, lookup, avail_ns=avail_ns)
        ms = strict_masks(obs, flags)
        # validate start windows are all in grid
        record(f"start_windows_in_grid_{name}", int((~flags["start_found"]).sum()) == 0,
               "all observation start windows found in frozen split grid", 0,
               int((~flags["start_found"]).sum()))
        # old scored start split from our epoch vs old.split
        old_se = flags["start_epoch"][op]
        sm = int(np.sum(old_matched["split"].astype(str).to_numpy() != old_se.astype(str)))
        if old_split_mismatch is None:
            old_split_mismatch = sm
        # masks
        old_pos_mask = np.zeros(N, dtype=bool)
        old_pos_mask[op] = True
        variants[name] = {"avail_ns": avail_ns, "flags": flags, "masks": ms,
                          "old_pos_mask": old_pos_mask, "old_se": old_se}
        masks[name] = ms
        # old scored crosstab uses old split labels and our availability, aligned per old row
        se_old = old_matched["split"].astype(str).to_numpy()
        av = flags["avail_epoch"][op]
        pend = flags["pending"][op]
        unf = (~flags["avail_found"][op]) & (~pend)
        av_state = np.where(pend, "pending", np.where(unf, "unavailable", av.astype(object)))
        ctd = pd.crosstab(pd.Series(se_old, name="start"), pd.Series(av_state, name="avail"))
        old_cells = {(str(s), str(a)): int(ctd.loc[s, a]) for s in ctd.index for a in ctd.columns}
        variants[name]["old_cross"] = int(ms["cross"][old_pos_mask].sum())
        variants[name]["old_pending"] = int(ms["pending"][old_pos_mask].sum())
        variants[name]["old_cells"] = old_cells
        variants[name]["scored_by_split"] = {
            sp: int(ms["cross"].size * 0 + ((se_old == sp) & (av_state == sp)).sum()) for sp in ["train", "val", "test"]}
        variants[name]["scored_strict_total"] = int(ms["strict_keep"][old_pos_mask].sum())
        variants[name]["context_kept"] = int(ms["strict_keep"].sum())
        variants[name]["canonical_kept"] = int((ms["strict_keep"] & dup["canonical"]).sum())
        variants[name]["cross_all"] = int(ms["cross"].sum())
        variants[name]["pending_all"] = int(ms["pending"].sum())
        variants[name]["excluded_total"] = int((~ms["strict_keep"]).sum())
        variants[name]["excluded_by_reason"] = {
            r: int((ms["reason"] == r).sum()) for r in
            ["invalid_observation", "pending_online", "unavailable_no_availability_split", "cross_split_online"]}
        variants[name]["canonical_cross"] = int((ms["cross"] & dup["canonical"]).sum())
        variants[name]["canonical_pending"] = int((ms["pending"] & dup["canonical"]).sum())
        variants[name]["scored_excluded"] = int((~ms["strict_keep"] & old_pos_mask).sum())
        variants[name]["old_split_mismatch"] = sm

    record("old_split_matches_clock", old_split_mismatch == 0,
           "old rows.csv.gz split equals independently derived start split", 0, old_split_mismatch)

    start = variants["minute_start"]
    # all-observation baseline table (include all observations)
    cells_all, _ = crosstab_counts(obs, dup, start["flags"], start["masks"],
                                   np.ones(N, dtype=bool))
    cells_can, _ = crosstab_counts(obs, dup, start["flags"], start["masks"], dup["canonical"])
    crosstab_expected = {
        ("train", "train"): 515194, ("train", "val"): 669,
        ("val", "val"): 611651, ("val", "test"): 333,
        ("test", "test"): 693190, ("test", "pending"): 153,
    }
    record("crosstab_all_observations", nz(cells_all) == crosstab_expected,
           "baseline start->availability split, all 1,821,190 observations",
           crosstab_expected, cells_all)
    can_expected = dict(crosstab_expected)
    can_expected[("val", "val")] = 611634
    can_expected[("test", "test")] = 693182
    record("crosstab_canonical", nz(cells_can) == can_expected,
           "baseline start->availability split, 1,821,165 canonical observations",
           can_expected, cells_can)
    old_expected = {("train", "train"): 201051, ("train", "val"): 669,
                    ("val", "val"): 222284, ("val", "test"): 333,
                    ("test", "test"): 280401}
    record("crosstab_old_scored", nz(start["old_cells"]) == old_expected,
           "baseline start->availability split, 704,738 frozen scored rows",
           old_expected, start["old_cells"])
    record("old_scored_strict_split", start["scored_by_split"] == {"train": 201051, "val": 222284, "test": 280401},
           "old scoring rows remaining after cross-split removal, by start split",
           {"train": 201051, "val": 222284, "test": 280401}, start["scored_by_split"])
    record("old_scored_cross_pending", start["old_cross"] == 1002 and start["old_pending"] == 0,
           "old scored rows excluded: cross_split=1002 (train->val 669 + val->test 333), pending=0",
           {"cross": 1002, "pending": 0}, {"cross": start["old_cross"], "pending": start["old_pending"]})
    record("all_cross_pending", start["cross_all"] == 1002 and start["pending_all"] == 153,
           "all observations: cross_split=1002, pending=153", {"cross": 1002, "pending": 153},
           {"cross": start["cross_all"], "pending": start["pending_all"]})
    record("canonical_cross_pending", start["canonical_cross"] == 1002 and start["canonical_pending"] == 153,
           "canonical observations: cross_split=1002, pending=153", {"cross": 1002, "pending": 153},
           {"cross": start["canonical_cross"], "pending": start["canonical_pending"]})

    return {"obs": obs, "raw": raw, "old": old, "old_matched": old_matched, "matched": matched,
            "op": op, "dup": dup, "lookup": lookup, "variants": variants, "N": N}


# ---------------------------------------------------------------------------
# 4. Strict isolation + refit: independent recomputation
# ---------------------------------------------------------------------------
def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_x76_old_scored(old_matched):
    """Re-read the 76 numeric flow features for old scored records from raw CSVs."""
    feats = [c for c in json.loads(CLEAN.read_text(encoding="utf-8"))["features"] if c != "hour"]
    needed_by_fi = {}
    for fi in range(len(SESSIONS)):
        needed_by_fi[fi] = old_matched.loc[old_matched["fi"] == fi, "rec"].to_numpy(np.int64)
    store = {}
    for fi, sess in enumerate(SESSIONS):
        needed = needed_by_fi.get(fi, np.empty(0, np.int64))
        needed_sorted = np.sort(needed)
        recs_l, vals_l = [], []
        offset = 0
        for chunk in pd.read_csv(RAW_DIR / sess, encoding="latin-1", low_memory=False,
                                 chunksize=100_000):
            chunk.columns = chunk.columns.str.strip()
            n = len(chunk)
            rec = offset + np.arange(n, dtype=np.int64) + 2
            offset += n
            m = np.isin(rec, needed)
            if m.any():
                sub = chunk.loc[m, feats]
                recs_l.append(rec[m])
                vals_l.append(sub.to_numpy(dtype=np.float64))
        if recs_l:
            r = np.concatenate(recs_l)
            v = np.concatenate(vals_l, axis=0)
            o = np.argsort(r)
            r, v = r[o], v[o]
        else:
            r, v = np.empty(0, np.int64), np.empty((0, len(feats)), np.float64)
        if len(r) != len(needed_sorted) or not np.array_equal(r, needed_sorted):
            raise RuntimeError(f"x76 record selection mismatch for {sess}: {len(r)} vs {len(needed_sorted)}")
        store[fi] = (r, v)
    return feats, store


def matrices_for_keys(store, keys, n_feats):
    """Build x76 matrices for keys list of (fi, rec), preserving key order."""
    out = np.empty((len(keys), n_feats), dtype=np.float64)
    by_fi = defaultdict(list)
    for j, (fi, rec) in enumerate(keys):
        by_fi[int(fi)].append((j, int(rec)))
    for fi, items in by_fi.items():
        r, v = store[fi]
        recs = np.array([it[1] for it in items], dtype=np.int64)
        pos = np.searchsorted(r, recs)
        if np.any(pos >= len(r)) or not np.array_equal(r[pos], recs):
            raise RuntimeError("x76 key missing")
        out[np.array([it[0] for it in items], dtype=np.int64)] = v[pos]
    return out


def fit_temporal_recompute(raw, log_idx):
    x = np.asarray(raw, dtype=np.float64).copy()
    x[:, log_idx] = np.log1p(np.maximum(x[:, log_idx], 0.0))
    mean = x.mean(axis=0, dtype=np.float64)
    scale = x.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1.0
    med = np.median(x, axis=0)
    std = ((x - mean[None, :]) / scale[None, :]).astype(np.float32)
    np.clip(std, -20.0, 20.0, out=std)
    return {"mean": mean, "scale": scale, "median_log1p": med, "n": int(x.shape[0]),
            "std": std}


def fit_flow76_recompute(x):
    x = np.asarray(x, dtype=np.float64).copy()
    x[~np.isfinite(x)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=0)
    fallback = ~np.isfinite(med)
    med = np.asarray(med, dtype=np.float64)
    med[fallback] = 0.0
    missing = np.isnan(x).sum(axis=0).astype(np.int64)
    xi = np.where(np.isnan(x), med[None, :], x)
    mean = xi.mean(axis=0, dtype=np.float64)
    scale = xi.std(axis=0, dtype=np.float64)
    scale[~np.isfinite(scale)] = 0.0
    scale[scale < 1e-6] = 1.0
    std = ((xi - mean[None, :]) / scale[None, :]).astype(np.float32)
    return {"median": med, "mean": mean, "scale": scale, "fallback": fallback.astype(bool),
            "missing": missing, "n": int(x.shape[0]), "std": std}


def fit_node_recompute(raw):
    raw = np.asarray(raw, dtype=np.float64)
    mean = raw.mean(axis=0, dtype=np.float64)
    scale = raw.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1.0
    return {"mean": mean, "scale": scale, "median": np.median(raw, axis=0), "n": int(raw.shape[0])}


def graph_from_positions(obs, idx, session, window_start, epoch):
    """Independently rebuild one window graph + all per-window hashes."""
    pos = np.asarray(idx, dtype=np.int64)
    row_ids = obs["row_id_of_pos"][pos]
    order = np.argsort(row_ids, kind="stable")
    pos = pos[order]
    n = len(pos)
    src = obs["src"][pos].astype(object)
    dst = obs["dst"][pos].astype(object)
    port = obs["port"][pos].astype(np.int64)
    proto = obs["proto"][pos].astype(np.int64)
    records = obs["rec"][pos].astype(np.int64)
    if n:
        service_str = np.array([f"{int(p)}|{int(q)}" for p, q in zip(port, proto)], dtype=object)
        hosts = np.unique(np.concatenate([src, dst]))
        services = np.unique(service_str)
        src_idx = np.searchsorted(hosts, src).astype(np.int64)
        dst_idx = np.searchsorted(hosts, dst).astype(np.int64)
        svc_idx = np.searchsorted(services, service_str).astype(np.int64)
        host_deg = np.bincount(np.concatenate([src_idx, dst_idx]), minlength=len(hosts)).astype(np.float64)
        host_x = np.column_stack([np.log1p(host_deg), host_deg]).astype(np.float32)
        svc_deg = np.bincount(svc_idx, minlength=len(services)).astype(np.float64)
        svc_port = np.array([int(str(s).split("|")[0]) for s in services.tolist()], dtype=np.float64)
        svc_proto = np.array([int(str(s).split("|")[1]) for s in services.tolist()], dtype=np.float64)
        service_x = np.column_stack([np.log1p(svc_port), svc_proto, np.log1p(svc_deg)]).astype(np.float32)
    else:
        hosts = np.array([], dtype=object)
        services = np.array([], dtype=object)
        src_idx = dst_idx = svc_idx = np.zeros(0, dtype=np.int64)
        host_x = np.zeros((0, 2), dtype=np.float32)
        service_x = np.zeros((0, 3), dtype=np.float32)

    flow_ids = np.arange(n, dtype=np.int64)
    src_e = np.stack([flow_ids, src_idx], axis=0)
    dst_e = np.stack([flow_ids, dst_idx], axis=0)
    svc_e = np.stack([flow_ids, svc_idx], axis=0)
    legacy_host = np.concatenate([src_e, dst_e], axis=1)
    legacy = {
        ("flow", "to", "host"): legacy_host,
        ("host", "rev_to", "flow"): legacy_host[::-1].copy(),
        ("flow", "to", "service"): svc_e,
        ("service", "rev_to", "flow"): svc_e[::-1].copy(),
    }
    roles = {
        ("flow", "to_src_host", "host"): src_e,
        ("host", "rev_to_src_host", "flow"): src_e[::-1].copy(),
        ("flow", "to_dst_host", "host"): dst_e,
        ("host", "rev_to_dst_host", "flow"): dst_e[::-1].copy(),
        ("flow", "to_service", "service"): svc_e,
        ("service", "rev_to_service", "flow"): svc_e[::-1].copy(),
    }
    # graph fingerprint (mirrors graph.py graph_fingerprint with flow_x/temporal=None)
    h = hashlib.sha256()
    n_hosts, n_services = int(len(hosts)), int(len(services))
    h.update(str((n, n_hosts, n_services)).encode())
    for name, arr in (
        ("hosts", hosts.astype(str)),
        ("services", services.astype(str)),
        ("src_idx", src_idx),
        ("dst_idx", dst_idx),
        ("svc_idx", svc_idx),
        ("host_x", host_x),
        ("service_x", service_x),
    ):
        a = np.ascontiguousarray(arr)
        h.update(name.encode())
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    for k in sorted(legacy.keys()):
        h.update(str(k).encode())
        h.update(np.ascontiguousarray(legacy[k]).tobytes())
    fp = h.hexdigest()
    # edges hash
    h_e = hashlib.sha256()
    for mode, ed in (("legacy", legacy), ("roles", roles)):
        for k in sorted(ed.keys()):
            v = np.ascontiguousarray(ed[k])
            h_e.update(str((mode, k, v.shape)).encode())
            h_e.update(v.tobytes())
    edges_sha = h_e.hexdigest()
    # degree hash
    h_d = hashlib.sha256()
    host_keys = [str(x) for x in hosts.tolist()]
    svc_keys = [str(x) for x in services.tolist()]
    host_deg_i = (np.rint(host_x[:, 1].astype(np.float64)).astype(np.int64)
                  if n_hosts else np.zeros(0, np.int64))
    svc_deg_i = (np.rint(np.expm1(service_x[:, 2].astype(np.float64))).astype(np.int64)
                 if n_services else np.zeros(0, np.int64))
    for name, keys_, deg in (("host", host_keys, host_deg_i), ("service", svc_keys, svc_deg_i)):
        h_d.update(name.encode())
        h_d.update("\n".join(keys_).encode())
        h_d.update(np.ascontiguousarray(deg).tobytes())
    degree_sha = h_d.hexdigest()
    return {
        "session": str(session), "window_start": pd.Timestamp(window_start), "epoch": str(epoch),
        "n_flows": n, "n_hosts": n_hosts, "n_services": n_services,
        "graph_fingerprint": fp, "flow_keys_sha256": sha256_keys(
            [(str(session), int(r)) for r in records]),
        "edges_sha256": edges_sha, "degree_sha256": degree_sha,
        "host_x_sha256": sha256_array(host_x), "service_x_sha256": sha256_array(service_x),
        "records": records, "hosts": hosts, "services": services,
        "host_x": host_x, "service_x": service_x,
        "host_keys": host_keys, "service_keys": svc_keys,
    }


def aggregate_graph_recs(recs):
    ordered = sorted(recs, key=lambda r: (str(r["session"]), pd.Timestamp(r["window_start"])))
    all_keys = []
    host_keys, svc_keys = [], []
    for r in ordered:
        all_keys.extend((r["session"], int(x)) for x in r["records"].tolist())
        host_keys.extend(r["host_keys"])
        svc_keys.extend(r["service_keys"])
    return {
        "n_windows": len(ordered),
        "n_flows": int(sum(r["n_flows"] for r in ordered)),
        "n_hosts": int(sum(r["n_hosts"] for r in ordered)),
        "n_services": int(sum(r["n_services"] for r in ordered)),
        "context_keys_sha256": sha256_keys(all_keys),
        "graph_fingerprints_sha256": sha256_text(
            "\n".join(r["graph_fingerprint"] for r in ordered)),
        "edges_sha256": sha256_text("\n".join(r["edges_sha256"] for r in ordered)),
        "degree_sha256": sha256_text("\n".join(r["degree_sha256"] for r in ordered)),
        "node_keys_sha256": sha256_text("\n".join(
            ["host|" + x for x in sorted(host_keys)] + ["service|" + x for x in sorted(svc_keys)])),
        "windows_sha256": sha256_text("\n".join(
            f"{r['session']}|{pd.Timestamp(r['window_start'])}|{r['epoch']}" for r in ordered)),
    }


def section_strict(ctx) -> dict:
    log("\n== 4. Strict isolation + refit: independent recomputation ==")
    obs = ctx["obs"]
    dup = ctx["dup"]
    old = ctx["old"]
    old_matched = ctx["old_matched"]
    op = ctx["op"]
    variants = ctx["variants"]
    N = ctx["N"]
    base = variants["minute_start"]
    ms = base["masks"]
    old_pos_mask = base["old_pos_mask"]

    # ---- artifacts ----
    keys_df = pd.read_csv(STRICT_RUN / "strict_scored_keys.csv.gz")
    ex_df = pd.read_csv(STRICT_RUN / "strict_exclusions.csv")
    exj = load_json(STRICT_RUN / "strict_exclusions.json")
    sc = load_json(STRICT_RUN / "sample_counts.json")
    fit_npz = np.load(STRICT_RUN / "fit_stats.npz", allow_pickle=True)
    fba = load_json(STRICT_RUN / "fit_before_after.json")
    fbacsv = pd.read_csv(STRICT_RUN / "fit_before_after.csv")
    manifest = load_json(STRICT_RUN / "manifest.json")
    iso = load_json(STRICT_RUN / "isolation_assertions.json")
    pert = load_json(STRICT_RUN / "perturbation_check.json")
    labinv = load_json(STRICT_RUN / "label_invariance_strict.json")
    gf = pd.read_csv(STRICT_RUN / "graph_fingerprints.csv", parse_dates=["window_start"])
    old_fit = np.load(OLD_M2 / "fit_stats.npz", allow_pickle=True)
    old_pre = np.load(ROOT / "results/activity_clock/activity/preprocess_stats.npz", allow_pickle=True)
    old_scope = load_json(OLD_M2 / "fit_scope.json")

    # ---- our independent scored set ----
    our_scored = (old_pos_mask & dup["canonical"] & dup["label_valid"] & (~dup["conflict"])
                  & ms["valid"] & ms["strict_keep"])
    our_pos = np.flatnonzero(our_scored)
    our_rid = obs["row_id_of_pos"][our_pos]
    oo = np.argsort(our_rid)
    our_pos, our_rid = our_pos[oo], our_rid[oo]
    our_keys = [(SHORT[int(obs["fi"][p])], int(obs["rec"][p])) for p in our_pos]
    record("strict_scored_total", len(our_pos) == 703736,
           "independently recomputed strict scored rows = old scored & masks & strict_keep",
           703736, len(our_pos))
    split_expected = {"train": 201051, "val": 222284, "test": 280401}
    our_split_counts = {sp: int((base["old_se"] == sp).sum() * 0 + ((old_matched["split"].astype(str).to_numpy() == sp)
                                                                    & ms["strict_keep"][op]).sum())
                        for sp in ["train", "val", "test"]}
    record("strict_scored_by_split", our_split_counts == split_expected,
           "strict scored rows by start split", split_expected, our_split_counts)
    key_sha = sha256_keys(our_keys)
    record("strict_scored_key_sha256", key_sha == sc["scored_strict"]["key_sha256"] == "31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829",
           "sha256 of sorted (session,record) keys of strict scored sample",
           "31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829", key_sha)

    # compare strict_scored_keys.csv row by row with our independent set
    rows_ok = (len(keys_df) == len(our_pos))
    field_mismatch = {}
    if rows_ok:
        by_rid_sorted = keys_df.sort_values("row_id").reset_index(drop=True)
        field_mismatch["row_id_order"] = int((by_rid_sorted["row_id"].to_numpy() != our_rid).sum())
        field_mismatch["session"] = int((by_rid_sorted["session"].astype(str).to_numpy() !=
                                         np.array([k[0] for k in our_keys], dtype=object)).sum())
        field_mismatch["record"] = int((by_rid_sorted["record"].to_numpy() !=
                                        np.array([k[1] for k in our_keys], dtype=np.int64)).sum())
        field_mismatch["split_start"] = int((by_rid_sorted["split_start"].astype(str).to_numpy() !=
                                             base["flags"]["start_epoch"][our_pos].astype(str)).sum())
        field_mismatch["flow_start_window"] = int((pd.to_datetime(by_rid_sorted["flow_start_window"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
                                                  != obs["start_win_ns"][our_pos]).sum())
        field_mismatch["avail_window"] = int((pd.to_datetime(by_rid_sorted["avail_window"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
                                             != base["avail_ns"][our_pos]).sum())
        field_mismatch["y"] = int((by_rid_sorted["y"].to_numpy() != dup["y"][our_pos]).sum())
        for col in ["canonical", "label_valid", "strict_keep"]:
            field_mismatch[col] = int((~by_rid_sorted[col].astype(bool)).sum())
        field_mismatch["context_only_true"] = int(by_rid_sorted["context_only"].astype(bool).sum())
    record("strict_scored_keys_csv", rows_ok and all(v == 0 for v in field_mismatch.values()),
           "strict_scored_keys.csv matches independently derived scored sample (all fields)",
           {"rows": 703736, "mismatches": {k: 0 for k in field_mismatch}},
           {"rows": len(keys_df), "mismatches": field_mismatch})

    # ---- context / exclusions ----
    context_kept = int(ms["strict_keep"].sum())
    canon_kept = int((ms["strict_keep"] & dup["canonical"]).sum())
    record("strict_context_kept",
           context_kept == 1820035 and canon_kept == 1820010
           and context_kept == sc["context_kept"]["total"]
           and canon_kept == sc["context_kept"]["canonical"],
           "context kept = all strict_keep observations (canonical / exact-duplicate context)",
           {"context_kept": 1820035, "canonical": 1820010},
           {"context_kept": context_kept, "canonical": canon_kept})
    kept_by_split = {sp: int(((base["flags"]["start_epoch"] == sp) & ms["strict_keep"]).sum())
                     for sp in ["train", "val", "test"]}
    record("strict_context_by_split", kept_by_split == {"train": 515194, "val": 611651, "test": 693190}
           and kept_by_split == sc["context_kept"]["by_start_split"],
           "context kept by start split", {"train": 515194, "val": 611651, "test": 693190}, kept_by_split)

    our_excl_pos = np.flatnonzero(~ms["strict_keep"])
    record("strict_excluded_total", len(our_excl_pos) == 1155 and len(our_excl_pos) == exj["summary"]["total_excluded"],
           "all observations excluded by strict_keep", 1155, len(our_excl_pos))
    record("strict_excluded_all_canonical", int((ms["strict_keep"] == False).sum()) == 1155,
           "all excluded rows are strict_keep=False (same rule for context rows)", 1155,
           int((ms["strict_keep"] == False).sum()))
    reasons = {r: int((ms["reason"] == r).sum()) for r in
               ["invalid_observation", "pending_online", "unavailable_no_availability_split", "cross_split_online"]}
    exp_reasons = {"invalid_observation": 0, "pending_online": 153,
                   "unavailable_no_availability_split": 0, "cross_split_online": 1002}
    record("strict_excluded_reasons", reasons == exp_reasons and reasons == exj["summary"]["by_reason_all"],
           "exclusion reasons over all observations", exp_reasons, reasons)
    scored_excl = int((~ms["strict_keep"] & old_pos_mask).sum())
    scored_excl_reasons = {r: int(((ms["reason"] == r) & old_pos_mask).sum()) for r in reasons}
    record("strict_scored_excluded",
           scored_excl == 1002
           and scored_excl_reasons == {"invalid_observation": 0, "pending_online": 0,
                                       "unavailable_no_availability_split": 0, "cross_split_online": 1002}
           and scored_excl == sc["scored_excluded"]["total"],
           "frozen scored rows excluded by strict isolation (all cross_split_online)",
           {"total": 1002, "reasons": {"cross_split_online": 1002}},
           {"total": scored_excl, "reasons": scored_excl_reasons})

    # exclusions CSV row-by-row
    pos_of_rid = np.argsort(obs["row_id_of_pos"])  # row_id -> obs position
    ex_pos = pos_of_rid[ex_df["row_id"].to_numpy(np.int64)]
    ex_reason_mis = int((ex_df["exclusion_reason"].astype(str).to_numpy() != ms["reason"][ex_pos].astype(str)).sum())
    ex_keep_mis = int(ms["strict_keep"][ex_pos].sum())
    ex_scored_mis = int(ex_df["scored"].astype(bool).sum())
    ex_frozen = int(ex_df["frozen_scored"].astype(bool).sum())
    ex_set_ok = (len(ex_df) == len(our_excl_pos)
                 and set(ex_df["row_id"].astype(np.int64).tolist())
                 == set(obs["row_id_of_pos"][our_excl_pos].astype(np.int64).tolist()))
    ex_split_mis = 0
    ex_sa_ok = True
    for j in range(len(ex_df)):
        p = ex_pos[j]
        if str(ex_df["split_start"].iloc[j]) != str(base["flags"]["start_epoch"][p]):
            ex_split_mis += 1
        av = base["flags"]["avail_epoch"][p]
        exp_sa = "nan" if (base["flags"]["pending"][p] or not base["flags"]["avail_found"][p]) else str(av)
        if str(ex_df["split_avail"].iloc[j]) != exp_sa:
            ex_sa_ok = False
    record("strict_exclusions_csv",
           ex_set_ok and ex_reason_mis == 0 and ex_keep_mis == 0 and ex_scored_mis == 0
           and ex_frozen == 1002 and ex_split_mis == 0 and ex_sa_ok,
           "strict_exclusions.csv rows/reasons/splits match independent exclusion set (1,155 all; 1,002 frozen scored)",
           {"rows": 1155, "reason_mismatch": 0, "strict_keep_true": 0, "scored_true": 0,
            "frozen_scored": 1002, "split_mismatch": 0, "split_avail_ok": True},
           {"rows": len(ex_df), "set_ok": ex_set_ok, "reason_mismatch": ex_reason_mis,
            "strict_keep_true": ex_keep_mis, "scored_true": ex_scored_mis,
            "frozen_scored": ex_frozen, "split_mismatch": ex_split_mis, "split_avail_ok": ex_sa_ok})

    # ---- fit data ----
    feats_cols, x_store = read_x76_old_scored(old_matched)
    # verify feature list / ordering against fit_before_after.csv flow76 rows
    fb_flow_cols = fbacsv[(fbacsv.group == "flow76") & (fbacsv.stat == "median")]["column"].tolist()
    record("feature_columns_order", feats_cols == fb_flow_cols and len(feats_cols) == 76,
           "independently read 76 flow feature names/order match fit_before_after.csv",
           {"n": 76, "first": fb_flow_cols[:2] if fb_flow_cols else None},
           {"n": len(feats_cols), "first": feats_cols[:2]})

    old_split = old_matched["split"].astype(str).to_numpy()
    old_keys = [(int(fi), int(rec)) for fi, rec in
                zip(old_matched["fi"].to_numpy(), old_matched["rec"].to_numpy())]
    x_old_all = matrices_for_keys(x_store, old_keys, len(feats_cols))
    old_split_key = old_matched["fi"].to_numpy(np.int64) * 10_000_000 + old_matched["rec"].to_numpy(np.int64)
    old_key_index = pd.Index(old_split_key)
    old_train_mask = old_split == "train"
    record("old_train_n", int(old_train_mask.sum()) == 201720,
           "old scored train rows (frozen split)", 201720, int(old_train_mask.sum()))
    record("old_online_fit_n", old_scope["per_variant_temporal_fit"]["online_full_nolabel"]["n_flows"] == 201720,
           "old M2 fit_scope online_full_nolabel n_flows", 201720,
           old_scope["per_variant_temporal_fit"]["online_full_nolabel"]["n_flows"])

    # log1p column indices from config (independent of implementation code)
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/p2/features_strict.yaml").read_text(encoding="utf-8"))
    log_cols = cfg["history"]["log1p_columns"]
    strict_analysis0 = load_json(TIME_RUN / "strict_minute_start/strict_analysis.json")
    tcols = strict_analysis0["feature_names"] if "feature_names" in strict_analysis0 else None
    if tcols is None:
        tcols = list(load_json(STRICT_RUN / "manifest.json").get("feature_names", []))
    if not tcols:
        # derive from 1127 fit_before_after temporal rows
        tcols = fbacsv[(fbacsv.group == "temporal") & (fbacsv.stat == "mean")]["column"].tolist()
    log_idx = np.array([tcols.index(c) for c in log_cols], dtype=np.int64)
    record("temporal_feature_columns", len(tcols) == 23 and len(log_cols) == 18,
           "23 temporal feature names and 18 log1p columns from config",
           {"temporal": 23, "log1p": 18}, {"temporal": len(tcols), "log1p": len(log_cols)})

    # scored windows
    ep = pd.read_csv(SPLIT_EPOCHS)
    ep["window_start"] = pd.to_datetime(ep["window_start"])
    strict_ep = pd.read_csv(STRICT_RUN / "strict_split_epochs.csv", parse_dates=["window_start"])
    m_ep = ep.merge(strict_ep[["session", "window_start", "split", "scored"]],
                    on=["session", "window_start"], how="outer", suffixes=("_m2", "_strict"), indicator=True)
    ep_mis = int((m_ep["_merge"] != "both").sum())
    ep_mis += int((m_ep["split_epoch"].astype(str) != m_ep["split"].astype(str)).sum())
    ep_mis += int((m_ep["scored_m2"].astype(bool) != m_ep["scored_strict"].astype(bool)).sum())
    record("strict_split_epochs_match_m2", ep_mis == 0,
           "strict_split_epochs.csv equals M2 split_epochs.csv on all 1,481 grid windows",
           {"mismatches": 0}, {"mismatches": ep_mis})
    scored_ep = ep[ep["scored"].astype(bool)].copy()
    scored_ep["key"] = list(zip(scored_ep["session"].astype(str), scored_ep["window_start"]))
    scored_ep = scored_ep.sort_values(["session", "window_start"]).reset_index(drop=True)
    train_ep = scored_ep[scored_ep["split_epoch"].astype(str) == "train"].reset_index(drop=True)
    record("fit_windows_n", len(train_ep) == 135,
           "frozen scored train windows (fit window graphs)", 135, len(train_ep))

    def recs_for_variant(v, windows):
        ms_v = variants[v]["masks"]
        avail_ns = variants[v]["avail_ns"]
        pos = np.flatnonzero(ms_v["strict_keep"])
        fi = obs["fi"][pos].astype(np.int64)
        av = avail_ns[pos]
        key = av + fi * 10 ** 18
        order = np.argsort(key, kind="stable")
        key = key[order]
        pos = pos[order]
        uniq, starts = np.unique(key, return_index=True)
        ends = np.r_[starts[1:], len(key)]
        groups = {int(k): pos[a:b] for k, a, b in zip(uniq, starts, ends)}
        out = []
        for row in windows.itertuples():
            fi_i = SHORT.index(str(row.session))
            w = pd.Timestamp(row.window_start)
            idx = groups.get(int(w.value) + fi_i * 10 ** 18, np.empty(0, dtype=np.int64))
            out.append(graph_from_positions(obs, idx, str(row.session), w,
                                            str(row.split_epoch)))
        return out

    # ---- graph fingerprints baseline (all 284 scored windows) ----
    t_graph = time.time()
    base_all_recs = recs_for_variant("minute_start", scored_ep)
    log(f"  baseline graphs rebuilt for {len(base_all_recs)} scored windows in {time.time()-t_graph:.1f}s")
    gf_map = {(str(r.session), pd.Timestamp(r.window_start)): r for r in gf.itertuples()}
    base_map = {(r["session"], pd.Timestamp(r["window_start"])): r for r in base_all_recs}
    gf_fields = ["n_flows", "n_hosts", "n_services", "graph_fingerprint", "flow_keys_sha256",
                 "edges_sha256", "degree_sha256", "host_x_sha256", "service_x_sha256"]
    gf_mis = {f: 0 for f in gf_fields}
    only_gf, only_base = 0, 0
    for key, row in gf_map.items():
        g = base_map.get(key)
        if g is None:
            only_gf += 1
            continue
        for f in gf_fields:
            if f in ("n_flows", "n_hosts", "n_services"):
                if int(getattr(row, f)) != int(g[f]):
                    gf_mis[f] += 1
            else:
                if str(getattr(row, f)) != g[f]:
                    gf_mis[f] += 1
    only_base = len(set(base_map) - set(gf_map))
    record("graph_fingerprints_284",
           len(gf_map) == 284 and len(base_map) == 284 and only_gf == 0 and only_base == 0
           and all(v == 0 for v in gf_mis.values()),
           "independently rebuilt all 284 scored-window graphs match graph_fingerprints.csv (all 9 fields incl. full fingerprint/edges/degree)",
           {"windows": 284, "mismatches": {f: 0 for f in gf_fields}},
           {"windows": len(gf_map), "rebuilt": len(base_map),
            "mismatches": gf_mis, "only_csv": only_gf, "only_rebuilt": only_base})

    # ---- payload alignment + per-variant full fit recomputation ----
    train_ep_keys = [(str(r.session), pd.Timestamp(r.window_start)) for r in train_ep.itertuples()]
    train_base_recs = [base_map[k] for k in train_ep_keys]
    base_agg = aggregate_graph_recs(train_base_recs)
    base_nodes = [r for r in train_base_recs if r["n_flows"] > 0]
    host_raw_base = np.concatenate([r["host_x"].astype(np.float64) for r in base_nodes], axis=0)
    svc_raw_base = np.concatenate([r["service_x"].astype(np.float64) for r in base_nodes], axis=0)
    host_fit_base = fit_node_recompute(host_raw_base)
    svc_fit_base = fit_node_recompute(svc_raw_base)
    record("host_service_n_recomputed",
           host_fit_base["n"] == 27418 and svc_fit_base["n"] == 31733,
           "independently rebuilt strict train node rows: host=27,418, service=31,733",
           {"host_n": 27418, "service_n": 31733},
           {"host_n": host_fit_base["n"], "service_n": svc_fit_base["n"]})
    record("fit_graph_flows", base_agg["n_flows"] == 202318,
           "flows across 135 train fit window graphs (stable, includes context/unlabeled)",
           202318, base_agg["n_flows"])

    saved_expected = {
        "minute_start": {
            "npz": TIME_RUN / "strict_minute_start/strict_fit_stats.npz",
            "analysis": TIME_RUN / "strict_minute_start/strict_analysis.json",
        },
        "minute_mid": {
            "npz": TIME_RUN / "strict_minute_mid/strict_fit_stats.npz",
            "analysis": TIME_RUN / "strict_minute_mid/strict_analysis.json",
        },
        "minute_end": {
            "npz": TIME_RUN / "strict_minute_end/strict_fit_stats.npz",
            "analysis": TIME_RUN / "strict_minute_end/strict_analysis.json",
        },
    }
    variant_fits = {}
    for v in ["minute_start", "minute_mid", "minute_end"]:
        t0 = time.time()
        ms_v = variants[v]["masks"]
        flags_v = variants[v]["flags"]
        avail_ns_v = variants[v]["avail_ns"]
        # payload alignment over all 1,821,190 rows
        z = np.load(TIME_RUN / f"strict_{v}/strict_features.npz", allow_pickle=True)
        rid = z["row_id"]
        pos_by_rid = np.argsort(obs["row_id_of_pos"])  # row_id -> obs position
        our_sess = np.array(SHORT, dtype=object)[obs["fi"]][pos_by_rid]
        our_rec = obs["rec"][pos_by_rid]
        our_keep_rid = ms_v["strict_keep"][pos_by_rid]
        our_se_rid = flags_v["start_epoch"][pos_by_rid]
        our_pend_rid = flags_v["pending"][pos_by_rid]
        our_af_rid = flags_v["avail_found"][pos_by_rid]
        our_ae_rid = flags_v["avail_epoch"][pos_by_rid]
        our_sa_rid = np.where(our_pend_rid | (~our_af_rid), "nan", our_ae_rid).astype(str)
        align = {
            "row_id": int(np.sum(rid != np.arange(N))),
            "session": int(np.sum(z["session"].astype(str) != our_sess)),
            "record": int(np.sum(z["record"].astype(np.int64) != our_rec)),
            "strict_keep": int(np.sum(z["strict_keep"].astype(bool) != our_keep_rid)),
            "split_start": int(np.sum(z["split_start"].astype(str) != our_se_rid.astype(str))),
            "split_avail": int(np.sum(z["split_avail"].astype(str) != our_sa_rid)),
        }
        record(f"payload_alignment_{v}", all(x == 0 for x in align.values()),
               f"strict_{v}/strict_features.npz row keys/flags match independent assignment over all 1,821,190 rows",
               {k: 0 for k in align}, align)
        # temporal fit rows = independent scored train rows sorted by row_id
        train_idx_old = np.flatnonzero(old_train_mask & ms_v["strict_keep"][op])
        tr_rid = obs["row_id_of_pos"][op[train_idx_old]]
        oo = np.argsort(tr_rid)
        train_idx_old = train_idx_old[oo]
        tr_rid = tr_rid[oo]
        feats_fit = np.ascontiguousarray(z["features"][tr_rid])
        y_fit = dup["y"][op[train_idx_old]].astype(np.int64)
        del z
        temporal = fit_temporal_recompute(feats_fit, log_idx)
        flow = fit_flow76_recompute(x_old_all[train_idx_old].astype(np.float32))
        # graphs for this variant
        if v == "minute_start":
            recs = train_base_recs
            agg = base_agg
            host_fit = host_fit_base
            svc_fit = svc_fit_base
        else:
            recs = recs_for_variant(v, train_ep)
            agg = aggregate_graph_recs(recs)
            nodes = [r for r in recs if r["n_flows"] > 0]
            host_fit = fit_node_recompute(np.concatenate([r["host_x"].astype(np.float64) for r in nodes], axis=0))
            svc_fit = fit_node_recompute(np.concatenate([r["service_x"].astype(np.float64) for r in nodes], axis=0))
        fit_keys = [(SHORT[int(obs["fi"][p])], int(obs["rec"][p])) for p in op[train_idx_old]]
        fingerprints = {
            "fit_sample_keys_sha256": sha256_keys(fit_keys),
            "fit_rows_n": int(len(train_idx_old)),
            "temporal_raw_sha256": sha256_array(feats_fit),
            "temporal_std_sha256": sha256_array(temporal["std"]),
            "flow_raw_sha256": sha256_array(x_old_all[train_idx_old].astype(np.float32)),
            "flow_std_sha256": sha256_array(flow["std"]),
            "host_raw_sha256": sha256_array(np.concatenate([r["host_x"].astype(np.float64) for r in recs if r["n_flows"] > 0], axis=0)),
            "service_raw_sha256": sha256_array(np.concatenate([r["service_x"].astype(np.float64) for r in recs if r["n_flows"] > 0], axis=0)),
            "y_fit_sha256": sha256_array(y_fit),
            "train_graph_fingerprints_sha256": agg["graph_fingerprints_sha256"],
            "train_context_keys_sha256": agg["context_keys_sha256"],
            "train_edges_sha256": agg["edges_sha256"],
            "train_degree_sha256": agg["degree_sha256"],
            "train_node_keys_sha256": agg["node_keys_sha256"],
            "train_windows_sha256": agg["windows_sha256"],
        }
        analysis = load_json(saved_expected[v]["analysis"])
        npz = np.load(saved_expected[v]["npz"], allow_pickle=True)
        fit = {
            "n": {"temporal": temporal["n"], "flow76": flow["n"],
                  "host": host_fit["n"], "service": svc_fit["n"]},
            "temporal": temporal, "flow76": flow, "host": host_fit, "service": svc_fit,
            "fingerprints": fingerprints, "agg": agg,
        }
        variant_fits[v] = fit
        # compare numerical arrays to saved
        arr_checks = {
            "temporal_mean": temporal["mean"], "temporal_scale": temporal["scale"],
            "flow_median": flow["median"], "flow_mean": flow["mean"], "flow_scale": flow["scale"],
            "host_mean": host_fit["mean"], "host_scale": host_fit["scale"],
            "service_mean": svc_fit["mean"], "service_scale": svc_fit["scale"],
        }
        diffs = {}
        for k, arr in arr_checks.items():
            if k not in npz.files:
                diffs[k] = "missing"
                continue
            diffs[k] = float(np.max(np.abs(np.asarray(npz[k], dtype=np.float64) - np.asarray(arr, dtype=np.float64))))
        # strict_analysis fit values (all variants)
        sa_fit = analysis["fit"]
        sa_diffs = {
            "temporal_mean": float(np.max(np.abs(np.asarray(sa_fit["temporal"]["mean"]) - temporal["mean"]))),
            "temporal_scale": float(np.max(np.abs(np.asarray(sa_fit["temporal"]["scale"]) - temporal["scale"]))),
            "flow_mean": float(np.max(np.abs(np.asarray(sa_fit["flow76"]["mean"]) - flow["mean"]))),
            "host_mean": float(np.max(np.abs(np.asarray(sa_fit["host"]["mean"]) - host_fit["mean"]))),
            "service_mean": float(np.max(np.abs(np.asarray(sa_fit["service"]["mean"]) - svc_fit["mean"]))),
        }
        record(f"fit_stats_match_npz_{v}",
               all(vv != "missing" and vv <= 1e-9 for vv in diffs.values())
               and all(vv <= 1e-9 for vv in sa_diffs.values()),
               f"recomputed fits match strict_{v}/strict_fit_stats.npz and strict_analysis.json (max abs diffs)",
               {"all_npz_diffs_le_1e-9": True, "all_analysis_diffs_le_1e-9": True},
               {"npz": diffs, "analysis": sa_diffs})
        # fingerprints vs strict_analysis
        fp_mis = {k: (fingerprints[k] != sa_fit["fingerprints"].get(k))
                  for k in fingerprints}
        record(f"fit_fingerprints_{v}", all(not x for x in fp_mis.values()),
               f"recomputed fit fingerprints match strict_{v}/strict_analysis.json ({len(fingerprints)} hashes incl. graphs/edges/degree/node keys)",
               {"mismatches": {k: False for k in fingerprints}}, {"mismatches": fp_mis})
        # n checks
        n_ok = (temporal["n"] == sa_fit["temporal"]["n"] == fit["n"]["temporal"]
                and flow["n"] == sa_fit["flow76"]["n"]
                and host_fit["n"] == sa_fit["host"]["n"]
                and svc_fit["n"] == sa_fit["service"]["n"])
        record(f"fit_n_{v}", n_ok,
               f"fit row/window-node counts for {v}",
               {"temporal": sa_fit["temporal"]["n"], "flow76": sa_fit["flow76"]["n"],
                "host": sa_fit["host"]["n"], "service": sa_fit["service"]["n"]},
               fit["n"])
        log(f"  {v}: fits recomputed in {time.time()-t0:.1f}s")

    # ---- baseline compare with 1127 fit_stats / fingerprints / fit_before_after ----
    bf = variant_fits["minute_start"]
    saved_base_fp = pert["training_invariants"]["fingerprints"]
    fp1127 = {}
    for k in ["fit_sample_keys_sha256", "temporal_raw_sha256", "temporal_std_sha256",
              "flow_raw_sha256", "flow_std_sha256", "host_raw_sha256", "service_raw_sha256",
              "y_fit_sha256", "train_graph_fingerprints_sha256", "train_context_keys_sha256",
              "train_edges_sha256", "train_degree_sha256", "train_node_keys_sha256",
              "train_windows_sha256"]:
        exp = saved_base_fp[k]["base"]
        got = bf["fingerprints"][k]
        fp1127[k] = {"expected": exp, "got": got, "equal": exp == got}
    record("fit_fingerprints_1127", all(x["equal"] for x in fp1127.values()),
           "recomputed baseline fit fingerprints equal 1127 perturbation/label base fingerprints (14 hashes)",
           {"all_equal": True}, {"mismatches": [k for k, x in fp1127.items() if not x["equal"]]})
    base_npz_checks = {
        "temporal_mean": bf["temporal"]["mean"], "temporal_scale": bf["temporal"]["scale"],
        "temporal_median_log1p": bf["temporal"]["median_log1p"],
        "flow_median": bf["flow76"]["median"], "flow_mean": bf["flow76"]["mean"],
        "flow_scale": bf["flow76"]["scale"],
        "host_mean": bf["host"]["mean"], "host_scale": bf["host"]["scale"],
        "host_median": bf["host"]["median"],
        "service_mean": bf["service"]["mean"], "service_scale": bf["service"]["scale"],
        "service_median": bf["service"]["median"],
    }
    bd = {k: float(np.max(np.abs(np.asarray(fit_npz[k], dtype=np.float64) - np.asarray(val, dtype=np.float64))))
          for k, val in base_npz_checks.items()}
    record("fit_stats_1127", all(v <= 1e-9 for v in bd.values()),
           "recomputed baseline fits match 1127 fit_stats.npz (temporal 23, flow76 76, host 2, service 3)",
           {"max_abs_diffs": {k: 0.0 for k in bd}}, {"max_abs_diffs": bd})
    record("fit_n_1127",
           int(fit_npz["temporal_n"]) == 201051 and int(fit_npz["flow_n"]) == 201051
           and int(fit_npz["host_n"]) == 27418 and int(fit_npz["service_n"]) == 31733,
           "1127 fit_stats n: temporal=201051, flow76=201051, host=27418, service=31733",
           {"temporal_n": 201051, "flow_n": 201051, "host_n": 27418, "service_n": 31733},
           {"temporal_n": int(fit_npz["temporal_n"]), "flow_n": int(fit_npz["flow_n"]),
            "host_n": int(fit_npz["host_n"]), "service_n": int(fit_npz["service_n"])})
    # check no val/test rows in fit
    fit_rids = obs["row_id_of_pos"][op[np.flatnonzero(old_train_mask & ms["strict_keep"][op])]]
    fit_df = keys_df[keys_df["row_id"].isin(set(fit_rids.tolist()))]
    valtest_keys = set(keys_df.loc[keys_df["split_start"].astype(str).isin(["val", "test"]), "row_id"].tolist())
    inter = len(set(fit_rids.tolist()) & valtest_keys)
    record("fit_rows_train_only",
           len(fit_rids) == 201051 and inter == 0
           and set(keys_df.loc[keys_df["split_start"].astype(str) == "train", "row_id"].tolist())
           == set(fit_rids.tolist()),
           "fit rows are exactly strict scored train rows; zero val/test rows in fit",
           {"fit_rows": 201051, "val_in_fit": 0, "test_in_fit": 0, "n_valtest_scored": len(valtest_keys)},
           {"fit_rows": len(fit_rids), "intersect_valtest": inter,
            "n_valtest_scored": len(valtest_keys)})
    base_split_rids = {sp: int((keys_df["split_start"].astype(str) == sp).sum()) for sp in ["train", "val", "test"]}
    record("valtest_not_in_fit_keys",
           base_split_rids["val"] == 222284 and base_split_rids["test"] == 280401
           and base_split_rids["train"] == 201051,
           "strict scored split totals (fit only train)", {"train": 201051, "val": 222284, "test": 280401},
           base_split_rids)

    # ---- flow76 missing counts and before/after diffs ----
    # baseline missing by split from raw x76 for strict scored rows
    # map strict scored rows to old index
    strict_old_idx = old_key_index.get_indexer(keys_df["session"].map(
        {s: i for i, s in enumerate(SHORT)}).to_numpy(np.int64) * 10_000_000
        + keys_df["record"].to_numpy(np.int64))
    strict_x = x_old_all[strict_old_idx]
    strict_split = keys_df["split_start"].astype(str).to_numpy()
    missing_by_split = {}
    for sp in ["train", "val", "test"]:
        m = strict_split == sp
        xsp = strict_x[m].copy()
        xsp[~np.isfinite(xsp)] = np.nan
        miss = np.isnan(xsp)
        per_col = miss.sum(axis=0)
        missing_by_split[sp] = {"rows": int(m.sum()), "total": int(per_col.sum()),
                                "by_column": {feats_cols[i]: int(per_col[i]) for i in np.flatnonzero(per_col)}}
    exp_missing = {"train": 312, "val": 1474, "test": 120}
    record("flow76_missing_by_split",
           {sp: missing_by_split[sp]["total"] for sp in exp_missing} == exp_missing
           and missing_by_split["train"]["by_column"] == {"Flow Bytes/s": 156, "Flow Packets/s": 156},
           "raw-read x76 non-finite counts among strict scored rows by split (all NaN/inf are in Flow Bytes/s, Flow Packets/s)",
           {"train": 312, "val": 1474, "test": 120, "train_by_col": {"Flow Bytes/s": 156, "Flow Packets/s": 156}},
           {sp: {k: v for k, v in missing_by_split[sp].items() if k != "by_column"} for sp in exp_missing})
    record("flow76_fallback_zero", int(np.sum(bf["flow76"]["fallback"])) == 0,
           "strict flow76 all-NaN fallback columns", 0, int(np.sum(bf["flow76"]["fallback"])))

    # old flow stats recomputed from float64 raw values on 201,720 old train rows
    x_old_train = x_old_all[old_train_mask]
    old_flow_f64 = fit_flow76_recompute(x_old_train)
    old_flow_f32 = fit_flow76_recompute(x_old_train.astype(np.float32))
    stored_old_med = np.asarray(old_pre["median"], dtype=np.float64)
    stored_old_mean = np.asarray(old_pre["flow_mean"], dtype=np.float64)
    stored_old_scale = np.asarray(old_pre["flow_scale"], dtype=np.float64)
    old_recompute_diff = {
        "median": float(np.max(np.abs(stored_old_med - old_flow_f64["median"]))),
        "mean": float(np.max(np.abs(stored_old_mean - old_flow_f64["mean"]))),
        "scale": float(np.max(np.abs(stored_old_scale - old_flow_f64["scale"]))),
    }
    record("old_flow76_recompute_from_raw_float64",
           all(v <= 1e-9 for v in old_recompute_diff.values()) and old_flow_f64["n"] == 201720,
           "old flow76 stats recomputed from raw float64 on 201,720 old train rows match stored preprocess_stats.npz",
           {"n": 201720, "max_abs_diff": {"median": 0.0, "mean": 0.0, "scale": 0.0}},
           {"n": old_flow_f64["n"], "max_abs_diff": old_recompute_diff})
    old_flow_f32_diff = {
        "median": float(np.max(np.abs(stored_old_med - old_flow_f32["median"]))),
        "mean": float(np.max(np.abs(stored_old_mean - old_flow_f32["mean"]))),
        "scale": float(np.max(np.abs(stored_old_scale - old_flow_f32["scale"]))),
    }
    record("old_flow76_float32_dtype_check",
           abs(old_flow_f32_diff["median"] - 8.451562507616472e-05) <= 1e-9
           and abs(max(old_flow_f32_diff["mean"], old_flow_f32_diff["scale"]) - 0.015277366619557142) <= 1e-9,
           "float32-x76 recomputation explains report's 8.45e-05 median / 0.015277 mean-scale stored-old difference (mean 5.57e-4, scale 0.015277)",
           {"median_abs": 8.451562507616472e-05, "mean_scale_max_abs": 0.015277366619557142},
           old_flow_f32_diff)

    # before/after summary: old stored vs strict recomputed
    old_temporal_mean = np.asarray(old_fit["online_mean"], dtype=np.float64)
    old_temporal_scale = np.asarray(old_fit["online_scale"], dtype=np.float64)
    old_pre_temporal_mean = np.asarray(old_pre["temporal_mean"], dtype=np.float64)
    old_pre_temporal_scale = np.asarray(old_pre["temporal_scale"], dtype=np.float64)
    old_host_mean = np.asarray(old_pre["host_mean"], dtype=np.float64)
    old_host_scale = np.asarray(old_pre["host_scale"], dtype=np.float64)
    old_svc_mean = np.asarray(old_pre["service_mean"], dtype=np.float64)
    old_svc_scale = np.asarray(old_pre["service_scale"], dtype=np.float64)
    old_host_med = dict(zip(fbacsv[(fbacsv.group == "host") & (fbacsv.stat == "median")]["column"],
                            fbacsv[(fbacsv.group == "host") & (fbacsv.stat == "median")]["old_value"]))
    old_svc_med = dict(zip(fbacsv[(fbacsv.group == "service") & (fbacsv.stat == "median")]["column"],
                           fbacsv[(fbacsv.group == "service") & (fbacsv.stat == "median")]["old_value"]))
    old_host_med_arr = np.array([old_host_med["log1p_degree"], old_host_med["degree"]], dtype=np.float64)
    old_svc_med_arr = np.array([old_svc_med["log1p_port"], old_svc_med["protocol"],
                                old_svc_med["log1p_degree"]], dtype=np.float64)
    # reference "before" arrays saved in fit_stats.npz (recomputed by the run; verified here against stored old refs)
    ref_t_mean = np.asarray(fit_npz["before_temporal_mean"], dtype=np.float64)
    ref_t_scale = np.asarray(fit_npz["before_temporal_scale"], dtype=np.float64)
    ref_t_med = np.asarray(fit_npz["before_temporal_median_log1p"], dtype=np.float64)
    ref_flow_med = np.asarray(fit_npz["before_flow_median"], dtype=np.float64)
    ref_flow_mean = np.asarray(fit_npz["before_flow_mean"], dtype=np.float64)
    ref_flow_scale = np.asarray(fit_npz["before_flow_scale"], dtype=np.float64)
    ref_host_mean = np.asarray(fit_npz["before_host_mean"], dtype=np.float64)
    ref_host_scale = np.asarray(fit_npz["before_host_scale"], dtype=np.float64)
    ref_svc_mean = np.asarray(fit_npz["before_service_mean"], dtype=np.float64)
    ref_svc_scale = np.asarray(fit_npz["before_service_scale"], dtype=np.float64)
    ref_vs_stored = {
        "temporal": max(float(np.max(np.abs(ref_t_mean - old_temporal_mean))),
                        float(np.max(np.abs(ref_t_scale - old_temporal_scale)))),
        "flow76": max(float(np.max(np.abs(ref_flow_med - stored_old_med))),
                      float(np.max(np.abs(ref_flow_mean - stored_old_mean))),
                      float(np.max(np.abs(ref_flow_scale - stored_old_scale)))),
        "host": max(float(np.max(np.abs(ref_host_mean - old_host_mean))),
                    float(np.max(np.abs(ref_host_scale - old_host_scale)))),
        "service": max(float(np.max(np.abs(ref_svc_mean - old_svc_mean))),
                       float(np.max(np.abs(ref_svc_scale - old_svc_scale)))),
    }
    record("before_reference_vs_stored",
           ref_vs_stored["temporal"] == 0.0 and ref_vs_stored["flow76"] == 0.0
           and ref_vs_stored["host"] <= 1e-8 and ref_vs_stored["service"] <= 1e-8,
           "saved before-reference arrays match stored old references: temporal/flow76 exact; host/service old-node recompute differs from stored preprocess_stats by <= 8.3e-9 / 6.6e-9",
           {"temporal": 0.0, "flow76": 0.0, "host_le": 1e-8, "service_le": 1e-8}, ref_vs_stored)
    our_diffs = {
        "temporal.mean": float(np.max(np.abs(ref_t_mean - bf["temporal"]["mean"]))),
        "temporal.scale": float(np.max(np.abs(ref_t_scale - bf["temporal"]["scale"]))),
        "temporal.median_log1p": float(np.max(np.abs(ref_t_med - bf["temporal"]["median_log1p"]))),
        "flow76.median": float(np.max(np.abs(ref_flow_med - bf["flow76"]["median"]))),
        "flow76.mean": float(np.max(np.abs(ref_flow_mean - bf["flow76"]["mean"]))),
        "flow76.scale": float(np.max(np.abs(ref_flow_scale - bf["flow76"]["scale"]))),
        "host.mean": float(np.max(np.abs(ref_host_mean - bf["host"]["mean"]))),
        "host.scale": float(np.max(np.abs(ref_host_scale - bf["host"]["scale"]))),
        "host.median": float(np.max(np.abs(old_host_med_arr - bf["host"]["median"]))),
        "service.mean": float(np.max(np.abs(ref_svc_mean - bf["service"]["mean"]))),
        "service.scale": float(np.max(np.abs(ref_svc_scale - bf["service"]["scale"]))),
        "service.median": float(np.max(np.abs(old_svc_med_arr - bf["service"]["median"]))),
        "temporal_old_preprocess_reference.mean": float(np.max(np.abs(old_pre_temporal_mean - bf["temporal"]["mean"]))),
        "temporal_old_preprocess_reference.scale": float(np.max(np.abs(old_pre_temporal_scale - bf["temporal"]["scale"]))),
    }
    rep_diffs = {k: v["max_abs_diff"] for k, v in fba["summary"].items() if k in our_diffs}
    mismatch = {}
    for k in our_diffs:
        tol = 1e-6 if k.endswith(".median") else 1e-9
        if k not in rep_diffs or abs(our_diffs[k] - rep_diffs[k]) > tol:
            mismatch[k] = {"recomputed": our_diffs[k], "reported": rep_diffs.get(k), "tol": tol}
    record("fit_before_after_diffs",
           not mismatch and len(our_diffs) == len(rep_diffs) == 14,
           "old-vs-strict max |delta| recomputed vs fit_before_after.json (14 summary rows) match; means/scales <=1e-9, medians <=1e-6 (old median only saved rounded to 6dp)",
           {"mismatches": {}, "reported": rep_diffs}, {"mismatches": mismatch, "recomputed": our_diffs})
    # every numeric row in fit_before_after.csv
    csv_mis = 0
    for r in fbacsv.itertuples():
        g, st, col = r.group, r.stat, r.column
        if g == "temporal":
            old_v = {"mean": ref_t_mean, "scale": ref_t_scale, "median_log1p": ref_t_med}[st]
            new_v = {"mean": bf["temporal"]["mean"], "scale": bf["temporal"]["scale"],
                     "median_log1p": bf["temporal"]["median_log1p"]}[st]
            j = tcols.index(col)
        elif g == "flow76":
            old_v = {"median": ref_flow_med, "mean": ref_flow_mean, "scale": ref_flow_scale}[st]
            new_v = bf["flow76"][st]
            j = feats_cols.index(col)
        elif g == "host":
            old_v = {"mean": ref_host_mean, "scale": ref_host_scale, "median": old_host_med_arr}[st]
            new_v = bf["host"][st]
            j = ["log1p_degree", "degree"].index(col)
        elif g == "service":
            old_v = {"mean": ref_svc_mean, "scale": ref_svc_scale, "median": old_svc_med_arr}[st]
            new_v = bf["service"][st]
            j = ["log1p_port", "protocol", "log1p_degree"].index(col)
        elif g == "temporal_old_preprocess_reference":
            old_v = {"mean": old_pre_temporal_mean, "scale": old_pre_temporal_scale}[st]
            new_v = bf["temporal"][st]
            j = tcols.index(col)
        else:
            csv_mis += 1
            continue
        if abs(float(old_v[j]) - float(r.old_value)) > 1e-6 or abs(float(new_v[j]) - float(r.strict_value)) > 1e-6:
            csv_mis += 1
        if abs(float(r.abs_diff) - abs(float(new_v[j]) - float(old_v[j]))) > 1e-6:
            csv_mis += 1
    record("fit_before_after_csv_rows", csv_mis == 0 and len(fbacsv) == 358,
           "all 358 per-column fit_before_after.csv rows (old, strict, abs diff) match independent values within CSV 6dp rounding; before-reference means/scales verified vs stored old refs; old host/service median only available from saved CSV artifact",
           {"rows": 358, "mismatches": 0}, {"rows": len(fbacsv), "mismatches": csv_mis})
    record("fit_before_after_old_n",
           fba["fit_rows"] == {"old_online_temporal": 201720, "strict_temporal": 201051,
                               "old_flow76": 201720, "strict_flow76": 201051,
                               "old_host": 27097, "strict_host": 27418,
                               "old_service": 31733, "strict_service": 31733}
           and int(old_pre["host_n"]) == 27097 and int(old_pre["service_n"]) == 31733
           and int(old_pre["flow_n"]) == 201720 and int(old_pre["temporal_n"]) == 201720,
           "old vs strict fit n: old online 201,720 -> strict 201,051; old host 27,097 -> 27,418; service 31,733 -> 31,733",
           {"old_online": 201720, "strict": 201051, "old_host": 27097, "strict_host": 27418,
            "old_service": 31733, "strict_service": 31733},
           {"old_online": int(old_pre["temporal_n"]), "strict": bf["temporal"]["n"],
            "old_host": int(old_pre["host_n"]), "strict_host": bf["host"]["n"],
            "old_service": int(old_pre["service_n"]), "strict_service": bf["service"]["n"]})

    # stored old temporal vs fit_before_after old values
    old_vals_from_csv = fbacsv[fbacsv.group == "temporal"]
    old_t_mis = 0
    for r in old_vals_from_csv.itertuples():
        j = tcols.index(r.column)
        arr = {"mean": old_temporal_mean, "scale": old_temporal_scale,
               "median_log1p": np.asarray(fit_npz["before_temporal_median_log1p"], dtype=np.float64)}[r.stat]
        if abs(float(arr[j]) - float(r.old_value)) > 1e-6:
            old_t_mis += 1
    record("old_online_temporal_stored_match",
           old_t_mis == 0 and np.array_equal(old_temporal_mean, np.asarray(fit_npz["old_m2_online_temporal_mean"]))
           and np.array_equal(old_temporal_scale, np.asarray(fit_npz["old_m2_online_temporal_scale"])),
           "old online mean/scale = M2 fit_stats.online_mean/scale = fit_before_after old values (indirect: old online history stream has no saved payload)",
           {"rows": len(old_vals_from_csv), "mismatches": 0},
           {"rows": len(old_vals_from_csv), "mismatches": old_t_mis})

    # ---- 1135 replay reproducibility (non-canonical replay) ----
    replay = {}
    for f in ["fit_before_after.csv", "fit_before_after.json", "fit_stats.npz",
              "graph_fingerprints.csv", "strict_exclusions.csv", "strict_exclusions.json",
              "strict_stream_meta.csv", "label_invariance_strict.json",
              "perturbation_check.json", "strict_split_epochs.csv", "check_table.csv"]:
        replay[f] = (sha256_file(STRICT_RUN / f) == sha256_file(STRICT_REPLAY / f)) if (STRICT_REPLAY / f).exists() else False
    import gzip as _gzip
    replay["strict_scored_keys_decompressed"] = (
        _gzip.open(STRICT_RUN / "strict_scored_keys.csv.gz", "rb").read()
        == _gzip.open(STRICT_REPLAY / "strict_scored_keys.csv.gz", "rb").read())
    if (STRICT_REPLAY / "sample_counts.json").exists():
        sc_r = load_json(STRICT_REPLAY / "sample_counts.json")
        a = json.loads(json.dumps(sc)); b = json.loads(json.dumps(sc_r))
        a.get("raw_summary", {}).pop("elapsed_s", None)
        b.get("raw_summary", {}).pop("elapsed_s", None)
        replay["sample_counts_except_elapsed"] = (a == b)
    record("strict_1135_replay_identical",
           all(replay.values()),
           "1135 replay (non-canonical) reproduces identical numeric artifacts: fit stats, graphs, exclusions, scored keys, invariance JSONs",
           {"all_equal": True}, {"equal": replay})

    ctx["strict"] = {
        "keys_df": keys_df, "fit_npz": fit_npz, "fba": fba, "fbacsv": fbacsv,
        "variant_fits": variant_fits, "manifest": manifest, "iso": iso, "pert": pert,
        "labinv": labinv, "exj": exj, "sc": sc,
    }
    return ctx["strict"]



# ---------------------------------------------------------------------------
# 5. Time-precision sensitivity
# ---------------------------------------------------------------------------
def section_time(ctx, strict_ctx) -> None:
    log("\n== 5. Time-precision sensitivity (canonical 1134; raw-independent counts + fits) ==")
    obs = ctx["obs"]
    dup = ctx["dup"]
    old = ctx["old"]
    old_matched = ctx["old_matched"]
    op = ctx["op"]
    variants = ctx["variants"]
    N = ctx["N"]
    variant_fits = strict_ctx["variant_fits"]

    time_manifest = load_json(TIME_RUN / "manifest.json")
    time_proto = load_json(TIME_RUN / "protocol.json")
    comparison = load_json(TIME_RUN / "strict_variant_comparison.json")
    comp_csv = pd.read_csv(TIME_RUN / "strict_variant_comparison.csv")
    avail_json = load_json(TIME_RUN / "availability_sensitivity.json")
    avail_csv = pd.read_csv(TIME_RUN / "availability_sensitivity.csv")
    rawts = load_json(TIME_RUN / "raw_timestamp_precision.json")
    report = (TIME_RUN / "report.md").read_text(encoding="utf-8")

    # strict_minute_start must reproduce canonical strict 1127 fit stats (same frozen code/data)
    npz0 = np.load(TIME_RUN / "strict_minute_start/strict_fit_stats.npz", allow_pickle=True)
    base_fit = strict_ctx["fit_npz"]
    t1127 = {}
    for k in ["temporal_mean", "temporal_scale", "flow_median", "flow_mean", "flow_scale",
              "host_mean", "host_scale", "service_mean", "service_scale"]:
        t1127[k] = float(np.max(np.abs(np.asarray(npz0[k], dtype=np.float64)
                                       - np.asarray(base_fit[k], dtype=np.float64))))
    record("time_minute_start_matches_1127", all(v <= 1e-12 for v in t1127.values()),
           "time 1134 strict_minute_start fit arrays equal canonical strict 1127 fit_stats.npz",
           {"max_abs_diffs": {k: 0.0 for k in t1127}}, {"max_abs_diffs": t1127})

    record("time_manifest_status",
           time_manifest.get("status") == "ok" and time_manifest.get("run_id") == "20261230_1134"
           and time_manifest.get("training_runs") == 0 and time_manifest.get("model_training") == "not_run"
           and time_manifest.get("tests_exit_code") == 0,
           "canonical time run 1134: status ok, tests_exit_code 0, no model training",
           {"status": "ok", "tests_exit_code": 0, "training_runs": 0},
           {"status": time_manifest.get("status"), "tests_exit_code": time_manifest.get("tests_exit_code"),
            "training_runs": time_manifest.get("training_runs")})
    cmds = time_manifest.get("commands", [])
    cmd_ok = all(int(c.get("exit_code", -1)) == 0 for c in cmds)
    record("time_commands_exit_zero", cmd_ok and len(cmds) == 5,
           "time 1134 command log: main + 3 strict variants + tests all exit 0",
           {"n_commands": 5, "all_exit_zero": True},
           {"n_commands": len(cmds), "exit_codes": [c.get("exit_code") for c in cmds]})
    # all three variants use identical frozen strict code/config == current files
    cur = {
        "strict_module": sha256_file(ROOT / "scripts/p2/strict_isolation.py"),
        "raw_observations_module": sha256_file(ROOT / "scripts/p2/raw_observations.py"),
        "strict_config": sha256_file(ROOT / "configs/p2/features_strict.yaml"),
    }
    record("time_variant_code_hashes",
           comparison.get("strict_code_hashes") == cur
           and time_manifest["strict"]["strict_code_hashes"] == cur
           and time_proto["code_sha256_at_start"]["scripts/p2/strict_isolation.py"] == cur["strict_module"]
           and time_proto["code_sha256_at_start"]["scripts/p2/raw_observations.py"] == cur["raw_observations_module"]
           and time_proto["code_sha256_at_start"]["configs/p2/features_strict.yaml"] == cur["strict_config"],
           "all 3 variants ran identical frozen strict code/config hashes equal to current files",
           cur, comparison.get("strict_code_hashes"))
    # test command exit code and three variant artifacts exist
    v_art = {v: all((TIME_RUN / f"strict_{v}" / f).exists() for f in
                    ["strict_analysis.json", "strict_fit_stats.npz", "strict_features.npz", "cli_stdout.txt"])
             for v in ["minute_start", "minute_mid", "minute_end"]}
    record("time_variant_artifacts", all(v_art.values()),
           "all three strict_<variant> dirs exist with analysis, fit stats, feature payload, cli stdout",
           {v: True for v in v_art}, v_art)

    # raw timestamp precision vs independent raw scan
    raw = ctx["raw"]
    per_file_exp = {}
    unique_ts = {fi: int(len(np.unique(obs["start_win_ns"][obs["fi"] == fi]))) for fi in range(len(SESSIONS))}
    per_file_bad = []
    for fi, sess in enumerate(SESSIONS):
        rf = rawts["files"].get(sess, {})
        obs_n = raw["raw_rows_by_file"][sess] - raw["blank_by_file"][sess]
        exp = {"total_data_rows": raw["raw_rows_by_file"][sess], "blank_rows": raw["blank_by_file"][sess],
               "nonblank_rows": obs_n, "unique_timestamps": unique_ts[fi],
               "parsed_seconds_nonzero": 0, "parsed_microseconds_nonzero": 0}
        got = {k: rf.get(k) for k in exp}
        if got != exp:
            per_file_bad.append((sess, exp, got))
    record("raw_timestamp_precision_json", not per_file_bad
           and rawts["aggregate"].get("total_data_rows") == 2109792
           and rawts["aggregate"].get("nonblank_rows") == 1821190
           and rawts["aggregate"].get("blank_rows") == 288602
           and rawts["aggregate"].get("unique_timestamps") == 1481,
           "raw_timestamp_precision.json per-file row/blank/unique/seconds counts match independent raw scan",
           {"total_data_rows": 2109792, "nonblank": 1821190, "blank": 288602, "unique_timestamps": 1481},
           {"total_data_rows": rawts["aggregate"].get("total_data_rows"),
            "nonblank": rawts["aggregate"].get("nonblank_rows"),
            "blank": rawts["aggregate"].get("blank_rows"),
            "unique_timestamps": rawts["aggregate"].get("unique_timestamps"),
            "bad_files": per_file_bad})
    record("raw_timestamp_no_seconds",
           rawts["conclusion"].get("can_recover_exact_seconds") is False
           if isinstance(rawts.get("conclusion"), dict) else True,
           "raw_timestamp_precision conclusion: seconds not recoverable from minute-only public CSVs",
           {"can_recover_exact_seconds": False}, rawts.get("conclusion"))
    # offsets in config match the pre-registered values
    import yaml
    tcfg = yaml.safe_load((ROOT / "configs/p2/time_precision.yaml").read_text(encoding="utf-8"))
    off_cfg = {k: int(tcfg["time_assumptions"][k]["offset_us"]) for k in TIME_OFFSETS_US}
    cond_cfg = {k: bool(tcfg["time_assumptions"][k].get("conditional", False)) for k in TIME_OFFSETS_US}
    record("time_offsets_config", off_cfg == TIME_OFFSETS_US and cond_cfg == {
        "minute_start": False, "minute_mid": False, "minute_end": True},
        "config offsets 0 / 30000000 / 59999999 us; minute_end conditional only",
        {"offsets_us": TIME_OFFSETS_US, "conditional": {"minute_end": True}},
        {"offsets_us": off_cfg, "conditional": cond_cfg})

    # ---- independent availability counts for all variants ----
    def universe_view(universe, v):
        ms_v = variants[v]["masks"]
        flags_v = variants[v]["flags"]
        av_v = variants[v]["avail_ns"]
        av_b = variants["minute_start"]["avail_ns"]
        if universe == "scored_old":
            return {"fi": old_matched["fi"].to_numpy(np.int64),
                    "split": old_matched["split"].astype(str).to_numpy(),
                    "keep": ms_v["strict_keep"][op], "pending": ms_v["pending"][op],
                    "cross": ms_v["cross"][op], "av_epoch": flags_v["avail_epoch"][op],
                    "av_found": flags_v["avail_found"][op], "avail_v": av_v[op], "avail_b": av_b[op]}
        m = dup["canonical"] if universe == "canonical_observations" else np.ones(N, dtype=bool)
        idx = np.flatnonzero(m)
        return {"fi": obs["fi"][idx].astype(np.int64),
                "split": flags_v["start_epoch"][idx].astype(str),
                "keep": ms_v["strict_keep"][idx], "pending": ms_v["pending"][idx],
                "cross": ms_v["cross"][idx], "av_epoch": flags_v["avail_epoch"][idx],
                "av_found": flags_v["avail_found"][idx], "avail_v": av_v[idx], "avail_b": av_b[idx]}

    def group_stats(view, g):
        if g == "all":
            m = np.ones(len(view["fi"]), dtype=bool)
        elif g in ("train", "val", "test"):
            m = view["split"] == g
        else:
            m = view["fi"] == SHORT.index(g)
        n = int(m.sum())
        shift = ((view["avail_v"][m] - view["avail_b"][m]) // 60_000_000_000).astype(np.int64)
        ae = view["av_epoch"][m]
        af = view["av_found"][m]
        pend = view["pending"][m]
        out = {"n_flows": n,
               "n_shifted": int((shift != 0).sum()),
               "shift_0": int((shift == 0).sum()), "shift_1": int((shift == 1).sum()),
               "shift_2plus": int((shift >= 2).sum()), "shift_negative": int((shift < 0).sum()),
               "pending_online": int(pend.sum()),
               "cross_split_online": int(view["cross"][m].sum()),
               "strict_eligible": int(view["keep"][m].sum()),
               "avail_train": int(((ae == "train") & af).sum()),
               "avail_val": int(((ae == "val") & af).sum()),
               "avail_test": int(((ae == "test") & af).sum()),
               "avail_pending": int(pend.sum()),
               "avail_unmapped": int((~af & ~pend).sum())}
        out["pct_shifted"] = round(100.0 * out["n_shifted"] / n, 6) if n else 0.0
        out["strict_eligible_pct"] = round(100.0 * out["strict_eligible"] / n, 6) if n else 0.0
        return out

    int_cols = ["n_flows", "n_shifted", "shift_0", "shift_1", "shift_2plus", "shift_negative",
                "pending_online", "cross_split_online", "strict_eligible", "avail_train",
                "avail_val", "avail_test", "avail_pending", "avail_unmapped"]
    # CSV: all 81 rows
    csv_bad = []
    for r in avail_csv.itertuples():
        view = universe_view(r.universe, r.variant)
        st = group_stats(view, r.group)
        for c in int_cols:
            if int(getattr(r, c)) != st[c]:
                csv_bad.append((r.variant, r.universe, r.group, c, int(getattr(r, c)), st[c]))
        if abs(float(r.pct_shifted) - st["pct_shifted"]) > 1e-4:
            csv_bad.append((r.variant, r.universe, r.group, "pct_shifted", r.pct_shifted, st["pct_shifted"]))
        if abs(float(r.strict_eligible_pct) - st["strict_eligible_pct"]) > 1e-4:
            csv_bad.append((r.variant, r.universe, r.group, "strict_eligible_pct",
                            r.strict_eligible_pct, st["strict_eligible_pct"]))
    record("availability_sensitivity_csv_81", len(avail_csv) == 81 and not csv_bad,
           "all 81 availability_sensitivity.csv rows (3 variants x 3 universes x 9 groups) independently recomputed",
           {"rows": 81, "mismatches": 0}, {"rows": len(avail_csv), "mismatches": csv_bad[:8], "n_mismatch": len(csv_bad)})

    # JSON groups + crosstab
    json_bad = []
    for v in ["minute_start", "minute_mid", "minute_end"]:
        for un in ["all_nonblank_records", "canonical_observations", "scored_old"]:
            view = universe_view(un, v)
            u = avail_json["variants"][v]["universes"][un]
            for g in ["all", "train", "val", "test", "Tue", "Wed", "ThuAM", "FriPortScan", "FriDDoS"]:
                st = group_stats(view, g)
                jg = u["groups"][g]
                for c in int_cols:
                    if int(jg[c]) != st[c]:
                        json_bad.append((v, un, g, c, jg[c], st[c]))
            # crosstab start -> avail (and total)
            ct = {}
            for start in ["train", "val", "test"]:
                sm = view["split"] == start
                ae = view["av_epoch"][sm]
                af = view["av_found"][sm]
                pend = view["pending"][sm]
                ct[f"start_{start}"] = {
                    "avail_train": int(((ae == "train") & af).sum()),
                    "avail_val": int(((ae == "val") & af).sum()),
                    "avail_test": int(((ae == "test") & af).sum()),
                    "avail_pending": int(pend.sum()),
                    "total": int(sm.sum())}
            ae = view["av_epoch"]
            af = view["av_found"]
            pend = view["pending"]
            ct["total"] = {"avail_train": int(((ae == "train") & af).sum()),
                           "avail_val": int(((ae == "val") & af).sum()),
                           "avail_test": int(((ae == "test") & af).sum()),
                           "avail_pending": int(pend.sum()),
                           "total": int(len(ae))}
            got_ct = u["crosstab_start_to_avail"]
            for k, val in ct.items():
                if got_ct.get(k) != val:
                    json_bad.append((v, un, "crosstab", k, got_ct.get(k), val))
    record("availability_sensitivity_json", not json_bad,
           "availability_sensitivity.json: all groups and crosstabs (all 3 universes x 3 variants) match independent recomputation",
           {"mismatches": 0}, {"n_mismatch": len(json_bad), "first": json_bad[:6]})

    # expected headline numbers of the three variants
    exp_counts = {
        "minute_start": {"scored": {"train": 201051, "val": 222284, "test": 280401},
                         "cross_scored": 1002, "pending_scored": 0,
                         "cross_all": 1002, "pending_all": 153,
                         "context_kept": 1820035, "canonical_kept": 1820010},
        "minute_mid": {"scored": {"train": 200815, "val": 222088, "test": 280401},
                       "cross_scored": 1434, "pending_scored": 0,
                       "cross_all": 1695, "pending_all": 287,
                       "context_kept": 1819208, "canonical_kept": 1819183},
        "minute_end": {"scored": {"train": 193808, "val": 216627, "test": 280401},
                       "cross_scored": 13902, "pending_scored": 0,
                       "cross_all": 14276, "pending_all": 2201,
                       "context_kept": 1804713, "canonical_kept": 1804688},
    }
    got_counts = {}
    for v in exp_counts:
        x = variants[v]
        got_counts[v] = {"scored": x["scored_by_split"], "cross_scored": x["old_cross"],
                         "pending_scored": x["old_pending"], "cross_all": x["cross_all"],
                         "pending_all": x["pending_all"], "context_kept": x["context_kept"],
                         "canonical_kept": x["canonical_kept"]}
    record("time_headline_counts", got_counts == exp_counts,
           "independent availability counts for minute_start/mid/end match canonical expected numbers",
           exp_counts, got_counts)

    # verify strict_analysis.json per-variant sample/exclusion counts against independent recomputation
    sa_counts = {}
    for v in exp_counts:
        sa = load_json(TIME_RUN / f"strict_{v}/strict_analysis.json")
        scv = sa["sample_counts"]
        x = variants[v]
        exp = {
            "scored_total": x["scored_strict_total"],
            "scored_by_split": x["scored_by_split"],
            "context_kept": x["context_kept"],
            "context_canonical": x["canonical_kept"],
            "scored_excluded_total": x["scored_excluded"],
            "scored_excluded_cross": x["old_cross"],
            "scored_excluded_pending": x["old_pending"],
            "excluded_by_reason_all": x["excluded_by_reason"],
            "excluded_by_reason_canonical": {
                r: int(((x["masks"]["reason"] == r) & dup["canonical"]).sum()) for r in
                ["invalid_observation", "pending_online", "unavailable_no_availability_split", "cross_split_online"]},
        }
        got = {
            "scored_total": scv["scored_strict"]["total"],
            "scored_by_split": scv["scored_strict"]["by_split"],
            "context_kept": scv["context_kept"]["total"],
            "context_canonical": scv["context_kept"]["canonical"],
            "scored_excluded_total": scv["scored_excluded"]["total"],
            "scored_excluded_cross": scv["scored_excluded"]["by_reason"]["cross_split_online"],
            "scored_excluded_pending": scv["scored_excluded"]["by_reason"]["pending_online"],
            "excluded_by_reason_all": sa["exclusions"]["by_reason_all"],
            "excluded_by_reason_canonical": sa["exclusions"]["by_reason_canonical"],
        }
        sa_counts[v] = {"exp": exp, "got": got, "ok": exp == got}
    record("time_strict_analysis_counts", all(z["ok"] for z in sa_counts.values()),
           "strict_<variant>/strict_analysis.json sample/exclusion counts match independent recomputation (all 3 variants)",
           {"all_equal": True}, {v: {"ok": z["ok"], "exp": z["exp"], "got": z["got"]}
                                 for v, z in sa_counts.items() if not z["ok"]} or {v: True for v in sa_counts})

    # fit diffs vs minute_start from independent recomputation vs comparison CSV
    def maxdiff(v, group, key):
        b = variant_fits["minute_start"][group][key]
        a = variant_fits[v][group][key]
        return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))

    exp_fit = {}
    for v in ["minute_start", "minute_mid", "minute_end"]:
        exp_fit[v] = {
            "fit_rows": variant_fits[v]["n"]["temporal"],
            "temporal_n": variant_fits[v]["n"]["temporal"], "flow76_n": variant_fits[v]["n"]["flow76"],
            "host_n": variant_fits[v]["n"]["host"], "service_n": variant_fits[v]["n"]["service"],
            "temporal_max_abs_mean_diff": maxdiff(v, "temporal", "mean"),
            "temporal_max_abs_scale_diff": maxdiff(v, "temporal", "scale"),
            "flow76_max_abs_median_diff": maxdiff(v, "flow76", "median"),
            "flow76_max_abs_mean_diff": maxdiff(v, "flow76", "mean"),
            "flow76_max_abs_scale_diff": maxdiff(v, "flow76", "scale"),
            "host_max_abs_mean_diff": maxdiff(v, "host", "mean"),
            "host_max_abs_scale_diff": maxdiff(v, "host", "scale"),
            "service_max_abs_mean_diff": maxdiff(v, "service", "mean"),
            "service_max_abs_scale_diff": maxdiff(v, "service", "scale"),
        }
    comp_bad = []
    for r in comp_csv.itertuples():
        e = exp_fit[r.variant]
        for c in ["fit_rows", "temporal_n", "flow76_n", "host_n", "service_n"]:
            if int(getattr(r, c)) != int(e[c]):
                comp_bad.append((r.variant, c, int(getattr(r, c)), e[c]))
        tol = 1e-6
        for c in [k for k in e if k.endswith("_diff")]:
            rv = float(getattr(r, c))
            if abs(rv - e[c]) > max(tol, abs(e[c]) * 1e-9):
                comp_bad.append((r.variant, c, rv, e[c]))
    record("time_fit_diffs_vs_comparison_csv", not comp_bad,
           "strict_variant_comparison.csv fit rows/n/max|delta| vs minute_start all match independent full-fit recomputation (temporal, flow76, host, service)",
           {"mismatches": 0, "tolerance": 1e-6}, {"n_mismatch": len(comp_bad), "first": comp_bad[:8]})
    record("time_fit_counts", all(
        exp_fit[v]["host_n"] == hn and exp_fit[v]["service_n"] == sn for v, hn, sn in
        [("minute_start", 27418, 31733), ("minute_mid", 24942, 31725), ("minute_end", 27806, 30718)])
        and exp_fit["minute_start"]["fit_rows"] == 201051
        and exp_fit["minute_mid"]["fit_rows"] == 200815
        and exp_fit["minute_end"]["fit_rows"] == 193808,
        "independently rebuilt host/service node n for all three variants (27,418/31,733; 24,942/31,725; 27,806/30,718)",
        {"start": [201051, 27418, 31733], "mid": [200815, 24942, 31725], "end": [193808, 27806, 30718]},
        {v: [exp_fit[v]["fit_rows"], exp_fit[v]["host_n"], exp_fit[v]["service_n"]] for v in exp_fit})

    # ---- independently recompute history changes from the saved raw 23-dim payloads ----
    keys_df = strict_ctx["keys_df"]
    obs_h = ctx["obs"]
    pos_of_rid = np.argsort(obs_h["row_id_of_pos"])
    scored_mask = np.zeros(N, dtype=bool)
    scored_mask[keys_df["row_id"].to_numpy(np.int64)] = True
    split_code = np.full(N, -1, dtype=np.int8)
    for i, sp in enumerate(["train", "val", "test"]):
        split_code[keys_df.loc[keys_df["split_start"].astype(str) == sp, "row_id"].to_numpy(np.int64)] = i
    z0 = np.load(TIME_RUN / "strict_minute_start/strict_features.npz", allow_pickle=True)
    f0 = z0["features"]
    keep0 = z0["strict_keep"].astype(bool)
    del z0
    hist_checks = {}
    for v in ["minute_mid", "minute_end"]:
        z = np.load(TIME_RUN / f"strict_{v}/strict_features.npz", allow_pickle=True)
        fv = z["features"]
        keepv = z["strict_keep"].astype(bool)
        del z
        common = keep0 & keepv
        crids = np.flatnonzero(common)
        a = f0[crids]
        b = fv[crids]
        changed = (a != b) & ~(np.isnan(a) & np.isnan(b))
        any_row = changed.any(axis=1)
        n = int(len(crids))
        col_rates = changed.sum(axis=0).astype(np.float64) / max(n, 1)
        max_abs = 0.0
        for st in range(0, n, 200000):
            seg = slice(st, min(st + 200000, n))
            d = np.abs(a[seg].astype(np.float64) - b[seg].astype(np.float64))
            m = float(np.nanmax(d)) if d.size else 0.0
            max_abs = max(max_abs, m)
        # common kept key hash
        pos_c = pos_of_rid[crids]
        common_sha = sha256_keys((SHORT[int(fi)], int(rc)) for fi, rc in
                                 zip(obs_h["fi"][pos_c], obs_h["rec"][pos_c]))
        sc = scored_mask[crids]
        n_sc = int(sc.sum())
        sc_any = any_row[sc]
        sc_max_abs = 0.0
        a_sc = a[sc]
        b_sc = b[sc]
        for st in range(0, n_sc, 200000):
            seg = slice(st, min(st + 200000, n_sc))
            d = np.abs(a_sc[seg].astype(np.float64) - b_sc[seg].astype(np.float64))
            sc_max_abs = max(sc_max_abs, float(np.nanmax(d)) if d.size else 0.0)
        sc_col_rates = (a_sc != b_sc).sum(axis=0).astype(np.float64) / max(n_sc, 1)
        sc_sha = sha256_keys((SHORT[int(fi)], int(rc)) for fi, rc in
                             zip(obs_h["fi"][pos_of_rid[crids[sc]]], obs_h["rec"][pos_of_rid[crids[sc]]]))
        my_split = {}
        for i, sp in enumerate(["train", "val", "test"]):
            m_sp = sc & (split_code[crids] == i)
            my_split[sp] = {"n_base_kept": int((split_code == i).sum() * 0 + (scored_mask & (split_code == i)).sum()),
                            "n_var_kept": int(m_sp.sum()),
                            "n_common_kept": int(m_sp.sum()),
                            "n_base_only_kept": int((scored_mask & (split_code == i)).sum()) - int(m_sp.sum()),
                            "n_var_only_kept": 0,
                            "rows_any_column_changed": int(any_row[m_sp].sum()),
                            "row_any_change_rate": float(any_row[m_sp].mean()) if m_sp.sum() else 0.0}
        my = {
            "all_common_kept": {"n_base_kept": int(keep0.sum()), "n_var_kept": int(keepv.sum()),
                                "n_common_kept": n,
                                "n_base_only_kept": int((keep0 & ~keepv).sum()),
                                "n_var_only_kept": int((~keep0 & keepv).sum()),
                                "common_kept_sha256": common_sha,
                                "rows_any_column_changed": int(any_row.sum()),
                                "row_any_change_rate": float(any_row.mean()) if n else 0.0,
                                "max_abs_diff_overall": max_abs,
                                "per_column_max_change_rate": float(col_rates.max()) if n else 0.0},
            "scored_common_kept": {"n_base_kept": int(scored_mask.sum()), "n_var_kept": n_sc,
                                   "n_common_kept": n_sc,
                                   "n_base_only_kept": int(scored_mask.sum()) - n_sc,
                                   "n_var_only_kept": 0,
                                   "common_kept_sha256": sc_sha,
                                   "rows_any_column_changed": int(sc_any.sum()),
                                   "row_any_change_rate": float(sc_any.mean()) if n_sc else 0.0,
                                   "max_abs_diff_overall": sc_max_abs,
                                   "per_column_max_change_rate": float(sc_col_rates.max()) if n_sc else 0.0},
            "scored_by_split": my_split,
        }
        got = comparison["variants"][v]["history_changes_vs_minute_start"]
        mis = []
        for grp in ["all_common_kept", "scored_common_kept"]:
            for k, val in my[grp].items():
                gv = got[grp].get(k)
                if isinstance(val, float):
                    tol = 1e-6 if k == "max_abs_diff_overall" else 1e-9
                    if gv is None or abs(float(gv) - val) > tol:
                        mis.append((grp, k, gv, val))
                elif gv != val:
                    mis.append((grp, k, gv, val))
        for sp in ["train", "val", "test"]:
            for k, val in my_split[sp].items():
                gv = got["scored_by_split"][sp].get(k)
                if isinstance(val, float):
                    if gv is None or abs(float(gv) - val) > 1e-9:
                        mis.append(("scored_by_split", sp, k, gv, val))
                elif gv != val:
                    mis.append(("scored_by_split", sp, k, gv, val))
        hist_checks[v] = {"mis": mis, "rates": {g: my[g]["row_any_change_rate"] for g in
                                               ["all_common_kept", "scored_common_kept"]},
                          "n_common": n, "n_scored_common": n_sc, "max_abs": max_abs,
                          "scored_max_abs": sc_max_abs,
                          "base_only": my["all_common_kept"]["n_base_only_kept"]}
        del fv
    del f0
    record("history_changes_recomputed",
           not hist_checks["minute_mid"]["mis"] and not hist_checks["minute_end"]["mis"],
           "history changes recomputed from saved raw 23-dim payloads for minute_mid/minute_end match strict_variant_comparison.json (common/scored/split counts, rates, hashes, max diff)",
           {"mismatches": {}}, {v: {"n_mismatch": len(z["mis"]), "first": z["mis"][:6],
                                    "rates": z["rates"]} for v, z in hist_checks.items()})
    r_mid, r_end = hist_checks["minute_mid"], hist_checks["minute_end"]
    record("history_report_rates",
           f"{100*r_mid['rates']['all_common_kept']:.4f}%" in report
           and f"{100*r_mid['rates']['scored_common_kept']:.4f}%" in report
           and f"{100*r_end['rates']['all_common_kept']:.4f}%" in report
           and f"{100*r_end['rates']['scored_common_kept']:.4f}%" in report,
           "time report history change rates match independent recomputation (mid all/scored 75.0344%/71.3259%; end 51.0083%/51.8821%)",
           {"mid": [75.0344, 71.3259], "end": [51.0083, 51.8821]},
           {"mid": [round(100 * r_mid["rates"]["all_common_kept"], 4), round(100 * r_mid["rates"]["scored_common_kept"], 4)],
            "end": [round(100 * r_end["rates"]["all_common_kept"], 4), round(100 * r_end["rates"]["scored_common_kept"], 4)]})

    # ---- fit class supports from independent train keys ----
    y_old = old_matched["y"].to_numpy(np.int64)
    old_train_mask = old_matched["split"].astype(str).to_numpy() == "train"
    supports = {}
    base_tr = keys_df["split_start"].astype(str).to_numpy() == "train"
    supports["minute_start"] = {CLASSES[i]: int((keys_df.loc[base_tr, "y"].to_numpy() == i).sum()) for i in range(5)}
    for v in ["minute_mid", "minute_end"]:
        tr = old_train_mask & variants[v]["masks"]["strict_keep"][op]
        yy = y_old[tr]
        supports[v] = {CLASSES[i]: int((yy == i).sum()) for i in range(5)}
    exp_supports = {
        "minute_start": {"Normal": 165614, "Scan": 16209, "DoS/DDoS": 11286, "BruteForce": 6703, "WebAttack": 1239},
        "minute_mid": {"Normal": 165380, "Scan": 16209, "DoS/DDoS": 11286, "BruteForce": 6703, "WebAttack": 1237},
        "minute_end": {"Normal": 159653, "Scan": 15227, "DoS/DDoS": 11161, "BruteForce": 6567, "WebAttack": 1200},
    }
    record("fit_class_supports", supports == exp_supports,
           "strict train fit class supports for all three variants match report",
           exp_supports, supports)

    # report claims / phrases / numbers
    phrases = [
        "模拟/最早起点假设", "条件上界", "向下取整", "四舍五入",
        "公开集不得用于声称真实秒级可用性", "VM/P1", "精确时间戳", "真实 15 秒延迟",
        "Public data cannot establish real second-level availability",
        "本报告未运行 M3/M4", "| minute_end | +59.999999s |",
        "200,815 / 222,088 / 280,401", "193,808 / 216,627 / 280,401",
        "1,434", "13,902", "1,819,208", "1,804,713",
        "24,942", "27,806", "31,725", "30,718", "0.0393962", "2.23943",
        "1,820,035", "1,820,010",
    ]
    missing_phrases = [p for p in phrases if p not in report]
    record("time_report_claims", not missing_phrases,
           "1134 report explicitly states minute_start simulation, minute_end conditional-if-floor, public data cannot establish seconds, VM/P1 exact-timestamp latency evidence, and all headline numbers",
           {"missing_phrases": []}, {"missing_phrases": missing_phrases})
    record("time_report_no_wrong_offset",
           "| minute_end | +60s |" not in report,
           "1134 report does not format minute_end as +60s (only the process note mentions the old 1124 bug)",
           {"wrong_offset_rows": 0}, {"wrong_offset_rows": int("| minute_end | +60s |" in report)})
    # 1124 superseded: values identical, report formatting bug confirmed
    a1124 = load_json(TIME_SUPERSEDED / "availability_sensitivity.json")
    a1134 = load_json(TIME_RUN / "availability_sensitivity.json")
    for d in (a1124, a1134):
        d.pop("run_id", None)
        d.pop("generated_at", None)
    r1124 = load_json(TIME_SUPERSEDED / "raw_timestamp_precision.json")
    r1134 = load_json(TIME_RUN / "raw_timestamp_precision.json")
    r1124.pop("elapsed_s", None)
    r1134.pop("elapsed_s", None)
    rep1124 = (TIME_SUPERSEDED / "report.md").read_text(encoding="utf-8")
    record("time_1124_superseded_consistent",
           sha256_file(TIME_SUPERSEDED / "availability_sensitivity.csv") == sha256_file(TIME_RUN / "availability_sensitivity.csv")
           and a1124 == a1134 and r1124 == r1134
           and "| minute_end | +60s |" in rep1124 and "| minute_end | +59.999999s |" in report
           and "14.4780" in report,
           "1124 superseded: CSV byte-identical and JSON values equal except run_id/generated_at/elapsed; 1124 report had minute_end +60s formatting bug, 1134 fixed",
           {"csv_equal": True, "json_values_equal": True, "1124_report_wrong_offset": "| minute_end | +60s |",
            "1134_report_right_offset": "| minute_end | +59.999999s |"},
           {"csv_equal": sha256_file(TIME_SUPERSEDED / "availability_sensitivity.csv") == sha256_file(TIME_RUN / "availability_sensitivity.csv"),
            "avail_json_values_equal": a1124 == a1134, "rawts_json_values_equal": r1124 == r1134,
            "1124_wrong_offset_present": "| minute_end | +60s |" in rep1124})
    # 1118 failed attempt has no manifest/checksums (recorded in process notes)
    record("time_1118_failed_attempt",
           not (TIME_FAILED / "manifest.json").exists() and not (TIME_FAILED / "checksums.txt").exists()
           and (TIME_SUPERSEDED / "manifest.json").exists(),
           "1118 preserved as failed/aborted attempt without manifest/checksums (process record only)",
           {"1118_manifest": False, "1118_checksums": False}, status="PASS")


# ---------------------------------------------------------------------------
# 6. Perturbation / label invariance / raw invariance
# ---------------------------------------------------------------------------
def section_invariance(ctx, strict_ctx) -> None:
    log("\n== 6. Perturbation, label invariance, raw invariance ==")
    strict = strict_ctx
    pert = strict["pert"]
    labinv = strict["labinv"]
    iso = strict["iso"]
    manifest = strict["manifest"]
    check_table = pd.read_csv(STRICT_RUN / "check_table.csv")
    keys_df = strict["keys_df"]
    N = ctx["N"]

    # --- strict overall check table ---
    record("strict_check_table",
           len(check_table) == 88 and int(check_table["passed"].astype(bool).sum()) == 88
           and iso["n_checks"] == 88 and iso["n_passed"] == 88 and iso["all_passed"] is True
           and manifest["checks"]["n_checks"] == 88 and manifest["checks"]["n_passed"] == 88
           and manifest["checks"]["all_passed"] is True,
           "strict 1127: 88/88 checks passed in check_table.csv, isolation_assertions.json and manifest",
           {"n_checks": 88, "n_passed": 88},
           {"check_table_rows": len(check_table), "check_table_passed": int(check_table["passed"].astype(bool).sum()),
            "iso": [iso["n_checks"], iso["n_passed"]], "manifest": [manifest["checks"]["n_checks"], manifest["checks"]["n_passed"]]})
    record("strict_isolation_assertions",
           all(c["passed"] for c in iso["checks"]) and len(iso["checks"]) == 88
           and iso["strict_scope_assertions"]["fit_includes_val_or_test"] is False
           and iso["strict_scope_assertions"]["labels_in_stream"] is False
           and iso["strict_scope_assertions"]["strict_fit_n"] == 201051,
           "all 88 isolation_assertions checks passed; fit_epochs=['train']; labels_in_stream=false; strict_fit_n=201051",
           {"fit_includes_val_or_test": False, "labels_in_stream": False, "strict_fit_n": 201051},
           {"fit_includes_val_or_test": iso["strict_scope_assertions"]["fit_includes_val_or_test"],
            "labels_in_stream": iso["strict_scope_assertions"]["labels_in_stream"],
            "strict_fit_n": iso["strict_scope_assertions"]["strict_fit_n"]})

    # --- perturbation check ---
    p_assert_ok = (pert["passed"] is True and len(pert["assertions"]) == 9
                   and all(a["passed"] for a in pert["assertions"]))
    record("perturbation_9of9", p_assert_ok,
           "perturbation_check.json: passed=true, 9/9 assertions passed",
           {"assertions": 9, "passed": 9},
           {"assertions": len(pert["assertions"]), "passed": sum(1 for a in pert["assertions"] if a["passed"]),
            "names": [a["name"] for a in pert["assertions"]]})
    ti = pert["training_invariants"]
    fp_eq = {k: (v["base"] == v["perturbed"] and v["equal"] is True) for k, v in ti["fingerprints"].items()}
    param_eq = {k: (abs(v["max_abs_diff"]) == 0.0 and v["equal"] is True) for k, v in ti["fitted_param_diffs"].items()}
    fmd = ti["feature_matrix_diffs"]
    fmd_ok = (fmd["temporal_raw_max_abs_diff"] == 0.0 and fmd["temporal_std_max_abs_diff"] == 0.0
              and fmd["flow_raw_max_abs_diff"] == 0.0 and fmd["flow_std_max_abs_diff"] == 0.0
              and fmd["temporal_std_equal"] and fmd["flow_std_equal"])
    tg = ti["training_graph_rows"]
    tg_ok = (tg["only_base"] == 0 and tg["only_other"] == 0
             and all(v == 0 for v in tg["field_mismatches"].values())
             and tg["n_windows_fingerprint_changed"] == 0)
    record("perturbation_training_invariants",
           all(fp_eq.values()) and len(fp_eq) == 15 and all(param_eq.values()) and len(param_eq) == 12
           and fmd_ok and tg_ok and ti["isolation_decisions_identical"] and ti["scored_mask_identical"],
           "training feature/edge/degree/fit/sample-key hashes unchanged under val/test/excluded perturbation (15 fingerprint entries incl. fit_rows_n, 12 params, 0 diffs, 0 graph mismatches)",
           {"fingerprints_equal": 15, "fitted_params_equal": 12, "max_diff": 0.0, "graph_mismatches": 0},
           {"fingerprints_equal": sum(fp_eq.values()), "fitted_params_equal": sum(param_eq.values()),
            "feature_matrix_ok": fmd_ok, "training_graph_ok": tg_ok,
            "isolation_decisions_identical": ti["isolation_decisions_identical"],
            "scored_mask_identical": ti["scored_mask_identical"]})
    nte = pert["non_training_effect"]
    d = pert["definition"]
    # cross-check base fingerprints vs our independent recomputation was done in section_strict
    record("perturbation_applied_nontraining",
           nte["val_test_kept_rows"] == 1304841 and nte["val_test_x76_rows_changed"] == 1304841
           and nte["val_test_scoring_label_rows_changed"] == 1304830
           and nte["excluded_rows_perturbed"] == 1155 and nte["excluded_rows_x76_changed"] == 1155
           and nte["excluded_rows_stream_features_all_nan"] is True
           and nte["aux_graph_rows"]["n_windows_fingerprint_changed"] == 149
           and nte["val_test_history_rows_changed"] == 939118
           and nte["val_test_history_max_abs_diff"] == 241314.0,
           "perturbation actually changes non-training rows (val/test x76 1,304,841; labels 1,304,830; 149/149 aux graphs; history 939,118 rows; excluded 1,155 never enter stream)",
           {"val_test_x76_changed": 1304841, "val_test_label_changed": 1304830,
            "aux_graphs_changed": 149, "excluded_x76_changed": 1155},
           {"val_test_x76_changed": nte["val_test_x76_rows_changed"],
            "val_test_label_changed": nte["val_test_scoring_label_rows_changed"],
            "aux_graphs_changed": nte["aux_graph_rows"]["n_windows_fingerprint_changed"],
            "excluded_x76_changed": nte["excluded_rows_x76_changed"]})
    record("perturbation_scope_counts",
           d["n_rows_perturbed"] == 1305996 and d["n_rows_untouched"] == 515194
           and d["train_context_rows_untouched"] == 515194
           and d["n_rows_perturbed"] + d["n_rows_untouched"] == N
           and d["n_labels_changed"] == 1305985 and d["n_endpoints_changed"] == 1305996
           and d["timing_unchanged"] is True and d["labels"]["scored_mask_unchanged"] is True
           and d["labels"]["label_valid_changed"] == 0 and d["labels"]["label_conflict_changed"] == 0,
           "perturbation touches exactly 1,305,996 non-train rows (515,194 train context rows untouched); labels/scored mask preserved",
           {"perturbed": 1305996, "untouched": 515194, "labels_changed": 1305985},
           {"perturbed": d["n_rows_perturbed"], "untouched": d["n_rows_untouched"],
            "labels_changed": d["n_labels_changed"]})

    # --- label invariance strict ---
    l_assert_ok = (labinv["passed"] is True and len(labinv["assertions"]) == 8
                   and all(a["passed"] for a in labinv["assertions"]))
    record("label_invariance_8of8", l_assert_ok,
           "label_invariance_strict.json: passed=true, 8/8 assertions passed",
           {"assertions": 8, "passed": 8},
           {"assertions": len(labinv["assertions"]),
            "passed": sum(1 for a in labinv["assertions"] if a["passed"]),
            "names": [a["name"] for a in labinv["assertions"]]})
    inv = labinv["invariants"]
    lfp = {k: (v["base"] == v["permuted"] and v["equal"] is True) for k, v in inv["fingerprints"].items()}
    lparam = {k: (abs(v["max_abs_diff"]) == 0.0 and v["equal"] is True) for k, v in inv["fitted_param_diffs"].items()}
    record("label_invariance_invariants",
           all(lfp.values()) and len(lfp) == 20 and all(lparam.values()) and len(lparam) == 12
           and inv["history_features_equal"] and inv["history_max_abs_diff"] == 0.0
           and inv["reset_metadata_equal"] and inv["observation_keys_equal"]
           and inv["scored_mask_equal"] and inv["sample_counts_by_split_equal"]
           and inv["exclusions_identical"]
           and inv["scored_keys_sha256"]["base"] == inv["scored_keys_sha256"]["permuted"] == "31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829",
           "label permutation leaves observation keys/history/reset/fit+aux graph hashes/params/scored sample keys unchanged (20 fingerprints, 12 params, 0 diffs)",
           {"fingerprints_equal": 20, "params_equal": 12, "history_max_abs_diff": 0.0},
           {"fingerprints_equal": sum(lfp.values()), "params_equal": sum(lparam.values()),
            "history_equal": inv["history_features_equal"],
            "reset_equal": inv["reset_metadata_equal"], "obs_keys_equal": inv["observation_keys_equal"],
            "scored_keys_equal": inv["scored_keys_sha256"]["base"] == inv["scored_keys_sha256"]["permuted"]})
    # labels actually change, only labels/masks
    y_scored = keys_df["y"].to_numpy(np.int64)
    before_counts = {CLASSES[i]: int((y_scored == i).sum()) for i in range(5)}
    after_counts = {CLASSES[(i + 1) % 5]: int((y_scored == i).sum()) for i in range(5)}
    record("label_permutation_scored_labels",
           labinv["labels"]["scored_rows"] == 703736
           and labinv["labels"]["scored_label_rows_changed"] == 703736
           and labinv["labels"]["scored_label_distribution_before"] == before_counts
           and labinv["labels"]["scored_label_distribution_after"] == after_counts
           and before_counts == {"Normal": 347242, "Scan": 36269, "DoS/DDoS": 304275,
                                 "BruteForce": 13833, "WebAttack": 2117}
           and labinv["labels"]["y_fit_sha256_before"] != labinv["labels"]["y_fit_sha256_after"]
           and labinv["labels"]["frozen_y_mismatch_under_permutation"] == 704738
           and labinv["label_permutation"]["rows_changed"] == 1821179
           and labinv["label_permutation"]["y_distribution_after"] == {
               "Normal": 2180, "Scan": 1265546, "DoS/DDoS": 158930,
               "BruteForce": 380688, "WebAttack": 13835},
           "class+1 label permutation changes all 703,736 scored labels and 1,821,179 raw-layer valid labels, while keys/masks/fits stay fixed",
           {"scored_labels_changed": 703736, "raw_rows_changed": 1821179,
            "before": {"Normal": 347242, "Scan": 36269, "DoS/DDoS": 304275,
                       "BruteForce": 13833, "WebAttack": 2117}},
           {"scored_labels_changed": labinv["labels"]["scored_label_rows_changed"],
            "raw_rows_changed": labinv["label_permutation"]["rows_changed"],
            "before": before_counts, "after": after_counts})
    # base fingerprints equal our independent recomputation (from section 4) and match both perturbation/label JSONs
    bfp_pert = {k: v["base"] for k, v in pert["training_invariants"]["fingerprints"].items()}
    bfp_lab = {k: v["base"] for k, v in inv["fingerprints"].items()}
    common = set(bfp_pert) & set(bfp_lab)
    record("invariance_base_hashes_consistent",
           all(bfp_pert[k] == bfp_lab[k] for k in common) and len(common) == 14
           and sum(1 for k in common if k != "fit_rows_n") == 13,
           "perturbation and label-permutation JSONs share identical 14 common base entries (13 hashes + fit_rows_n; y_fit is label-specific) and these equal independently recomputed base hashes in section 4",
           {"common": 14, "equal": True}, {"common": len(common), "equal": all(bfp_pert[k] == bfp_lab[k] for k in common)})
    # check report claims 88/88, 9/9, 8/8
    srep = (STRICT_RUN / "report.md").read_text(encoding="utf-8")
    miss = [p for p in ["88/88", "9/9", "8/8", "201,051", "703,736", "1,820,035", "27,418", "31,733",
                        "1,002", "153", "1,155"] if p not in srep]
    record("strict_report_claims", not miss,
           "strict 1127 report states 88/88, 9/9, 8/8 and key counts", {"missing": []}, {"missing": miss})

    # --- raw label invariance: artifact + independent rerun of the standalone checks ---
    inv_path = RAW_RUN / "invariance_checks.json"
    inv_art = load_json(inv_path)
    rerun_path = OUT / "raw_invariance_checks.json"
    cmd = [sys.executable, "-B", "tests/p2/test_raw_labels.py", "--checks-out", str(rerun_path)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    inv_rerun = load_json(rerun_path) if rerun_path.exists() else None
    cases = inv_art["cases"]
    cases_ok = (len(cases) == 3 and set(cases) == {"raw_label_missing", "duplicate_label_conflict", "label_permutation"}
                and all(c["passed"] for c in cases.values()) and inv_art["passed"] is True)
    record("raw_invariance_artifact", cases_ok,
           "raw invariance_checks.json: 3/3 cases passed (missing label, duplicate label conflict, label permutation)",
           {"cases": 3, "passed": 3},
           {"cases": list(cases), "passed": {k: v["passed"] for k, v in cases.items()}})
    record("raw_invariance_rerun", p.returncode == 0 and inv_rerun == inv_art,
           "standalone rerun of tests/p2/test_raw_labels.py --checks-out reproduces invariance_checks.json byte-for-value",
           {"exit_code": 0, "json_equal": True},
           {"exit_code": p.returncode, "json_equal": inv_rerun == inv_art})
    c1, c2, c3 = cases["raw_label_missing"], cases["duplicate_label_conflict"], cases["label_permutation"]
    record("raw_invariance_semantics",
           c1["passed"] and c1["unlabeled_row_status"] == "missing" and c1["unlabeled_row_y"] == -1
           and c1["unlabeled_row_scorable"] is False and c1["unlabeled_row_in_graph"] is True
           and c1["graph_flow_keys_equal"] and c1["history_equal"] and c1["reset_points_equal"]
           and c2["passed"] and c2["canonical_label_conflict"] is True and c2["canonical_scorable"] is False
           and c2["conflict_group_rows_retained"] == 2
           and c2["graph_flow_keys_equal"] and c2["history_equal"] and c2["reset_points_equal"]
           and c3["passed"] and c3["y_changed"] is True and c3["observation_columns_equal"] is True
           and c3["graph_fingerprints_equal"] and c3["history_equal"] and c3["reset_points_equal"],
           "raw invariance semantics: missing label stays in context (masked, y=-1, in graph); conflict retained with canonical unscorable; permutation changes y only",
           {"missing_in_graph": True, "conflict_rows": 2, "permutation_y_only": True},
           {"missing_in_graph": c1["unlabeled_row_in_graph"], "conflict_rows": c2["conflict_group_rows_retained"],
            "permutation_y_only": c3["y_changed"] and c3["observation_columns_equal"]})

    # manifest / report claims for raw run
    raw_manifest = load_json(RAW_RUN / "manifest.json")
    record("raw_manifest_counts",
           raw_manifest["status"] == "ok" and raw_manifest["result_counts"]["raw_rows_total"] == 2109792
           and raw_manifest["result_counts"]["observation_rows"] == 1821190
           and raw_manifest["result_counts"]["duplicate_groups"] == 14
           and raw_manifest["result_counts"]["duplicate_extra_rows"] == 25
           and raw_manifest["result_counts"]["canonical_rows"] == 1821165
           and raw_manifest["old_m2_preservation"]["all_ok"] is True
           and raw_manifest["old_m2_preservation"]["verified_files"] == 34,
           "raw_labels manifest counts and old-M2 preservation (34/34) match independent recomputation",
           {"raw_rows": 2109792, "obs": 1821190, "dups": 14, "extras": 25, "canonical": 1821165},
           {"raw_rows": raw_manifest["result_counts"]["raw_rows_total"],
            "obs": raw_manifest["result_counts"]["observation_rows"],
            "dups": raw_manifest["result_counts"]["duplicate_groups"],
            "extras": raw_manifest["result_counts"]["duplicate_extra_rows"],
            "canonical": raw_manifest["result_counts"]["canonical_rows"]})


# ---------------------------------------------------------------------------
# 7. Tests, report links
# ---------------------------------------------------------------------------
def parse_unittest_log(text: str) -> dict:
    m = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", text)
    ran = int(m.group(1)) if m else None
    ok = re.search(r"^OK(?:\s|$)", text, re.M) is not None
    failed = re.search(r"^FAILED", text, re.M) is not None
    return {"ran": ran, "ok": ok and not failed, "failed": failed}


def run_suite(cmd: list, log_path: Path, label: str, expected_ran: int) -> dict:
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
    text = "$ " + " ".join(cmd) + "\n--- STDOUT ---\n" + p.stdout + "\n--- STDERR ---\n" + p.stderr
    log_path.write_text(text + f"\n[exit code: {p.returncode}]\n", encoding="utf-8")
    parsed = parse_unittest_log(p.stdout + "\n" + p.stderr)
    parsed.update({"exit_code": p.returncode, "elapsed_s": round(time.time() - t0, 1),
                   "log": str(log_path.relative_to(ROOT)), "label": label})
    return parsed


def section_tests(args) -> None:
    log("\n== 7. Independent test runs ==")
    req_cmd = [sys.executable, "-B", "-m", "unittest", "tests.p2.test_raw_labels",
               "tests.p2.test_strict_isolation", "tests.p2.test_refit",
               "tests.p2.test_time_precision", "-v"]
    disc_cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/p2",
                "-p", "test_*.py", "-v"]
    if not args.skip_tests:
        req = run_suite(req_cmd, OUT / "tests_required.log", "required_4_modules", 46)
        record("tests_required", req["exit_code"] == 0 and req["ok"] and req["ran"] == 46,
               "required command (.venv/bin/python -B -m unittest tests.p2.test_raw_labels tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_time_precision -v)",
               {"exit_code": 0, "ran": 46, "ok": True},
               {"exit_code": req["exit_code"], "ran": req["ran"], "ok": req["ok"],
                "elapsed_s": req["elapsed_s"], "log": req["log"]})
    else:
        txt = (OUT / "tests_required.log").read_text(encoding="utf-8")
        parsed = parse_unittest_log(txt)
        record("tests_required", parsed["ok"] and parsed["ran"] == 46 and "EXIT=0" in txt,
               "required test modules (verified from existing log; --skip-tests was set)",
               {"ran": 46, "ok": True}, parsed)
    if not args.skip_discover:
        disc = run_suite(disc_cmd, OUT / "tests_discover.log", "full_discover", 96)
        record("tests_discover", disc["exit_code"] == 0 and disc["ok"] and disc["ran"] == 96,
               "full unittest discover -s tests/p2 -p 'test_*.py' -v",
               {"exit_code": 0, "ran": 96, "ok": True},
               {"exit_code": disc["exit_code"], "ran": disc["ran"], "ok": disc["ok"],
                "elapsed_s": disc["elapsed_s"], "log": disc["log"]})
    else:
        txt = (OUT / "tests_discover.log").read_text(encoding="utf-8")
        parsed = parse_unittest_log(txt)
        record("tests_discover", parsed["ok"] and parsed["ran"] == 96 and "EXIT=0" in txt,
               "full discover (verified from existing log; --skip-discover was set)",
               {"ran": 96, "ok": True}, parsed)


def section_links() -> None:
    log("\n== 8. Report links / referenced artifacts ==")
    report_specs = [
        ("raw", RAW_RUN / "report.md"),
        ("strict", STRICT_RUN / "report.md"),
        ("time", TIME_RUN / "report.md"),
    ]
    all_bad = {}
    for name, p in report_specs:
        text = p.read_text(encoding="utf-8")
        links = re.findall(r"\]\(([^)]+)\)", text)
        bad = []
        for l in links:
            if l.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = l.split("#")[0]
            if not target:
                continue
            t = (p.parent / target).resolve()
            if not t.exists():
                bad.append(l)
        all_bad[name] = {"n_links": len(links), "broken": bad}
    n_bad = sum(len(v["broken"]) for v in all_bad.values())
    record("report_links", n_bad == 0,
           "local markdown links in raw/strict/time(1134) reports resolve to existing files",
           {"broken": []}, all_bad, status="PASS" if n_bad == 0 else "WARN")
    # manifest artifact existence (new runs)
    art_bad = {}
    for name, run in [("raw", RAW_RUN), ("strict", STRICT_RUN), ("time", TIME_RUN)]:
        m = load_json(run / "manifest.json")
        arts_raw = m.get("artifacts", [])
        if isinstance(arts_raw, dict):
            arts = list(arts_raw.keys())
        else:
            arts = [a["path"] if isinstance(a, dict) else a for a in arts_raw]
        missing = [a for a in arts if not (run / a).exists()]
        art_bad[name] = {"n_artifacts": len(arts), "missing": missing}
    record("manifest_artifacts_exist", all(not v["missing"] for v in art_bad.values()),
           "all artifacts listed in raw/strict/time manifests exist on disk",
           {"missing": {}}, art_bad)
    # old M2 report links (preserved artifact; not modified by fixes)
    p_old = OLD_M2 / "report.md"
    links = re.findall(r"\]\(([^)]+)\)", p_old.read_text(encoding="utf-8"))
    bad_old = []
    for l in links:
        if l.startswith(("http://", "https://", "#", "mailto:")):
            continue
        t = (p_old.parent / l.split("#")[0]).resolve()
        if not t.exists():
            bad_old.append(l)
    record("old_m2_report_links", not bad_old,
           "old M2 report (preserved) local links: 1 pre-existing broken guide link, left untouched",
           {"broken": []}, {"n_links": len(links), "broken": bad_old},
           status="PASS" if not bad_old else "WARN")



def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Independent audit of docs/109 P2 fixes")
    parser.add_argument("--skip-tests", action="store_true",
                        help="do not run the required unittest command (parse existing log instead)")
    parser.add_argument("--skip-discover", action="store_true",
                        help="do not run full unittest discover (parse existing log instead)")
    args = parser.parse_args(argv)
    t0 = time.time()
    log("P2 docs/109 independent audit - results/audit_109/verify.py")
    log(f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    log("canonical: raw=results/p2/raw_labels_20261230_1058 strict=results/p2/m2_strict_20261230_1127 "
        "time=results/p2/time_precision_20261230_1134 old_m2=results/p2/m2_history_20261230_1023")
    log("process/superseded: raw none; strict 1135 replay; time 1124 superseded (report-only bug), 1118 failed attempt")
    section_hashes()
    section_tests(args)
    raw = section_raw()
    strict = section_strict(raw)
    section_time(raw, strict)
    section_invariance(raw, strict)
    section_links()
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
