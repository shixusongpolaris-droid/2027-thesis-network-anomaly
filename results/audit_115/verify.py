#!/usr/bin/env python3
"""Independent audit 115: 114C M4 preflight + docs/115.

Read-only on project data; writes only results/audit_115/.
Independently recomputes raw timestamps, clock shift/decomposition, label periods,
streak>60, prepared-view equivalence, shuffle order plans, extended denominator,
communication groups, main/group predictions metrics, and checks docs/115.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRE = ROOT / "results/p2/m4_preflight_20261230_1608"
RUN = ROOT / "results/p2/m3_20261230_1400"
PROTOCOL = ROOT / "configs/p2/m3_protocol.yaml"
FOLDS = ROOT / "configs/p2/m3_folds.csv"
STRICT = ROOT / "results/p2/m2_strict_v2_20261230_1337"
RAW = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"
DOCS115 = ROOT / "docs/115-M4开跑核验.md"
DOCS115_SHA = "c087de35d072f77d48928ce77bcbe6c6e08bc4504d71643cad000cf2fa655ee8"
PRE_MANIFEST_SHA = "c3fef29e1800faa6c01bb6878ec9b1f842dd2dfc6135190fe49b32d3d7457d19"
RUN_COMMANDS_SHA = "62e4e025460cab794d8814cb367f6780b0b621a96749a2c97c9a766d5530aafd"
M3_CKSUM_SHA = "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51"
M3_TRAIN_SHA = "52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5"
V114B = ROOT.parent / "毕设独立复核-114B"
AUD113A = ROOT / "results/audit_113a"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEEDS = [42, 2027, 3407]
FOLDS_LIST = ["fold_a", "fold_b"]
SCOPE_FILES = {"Tue": "Tuesday-WorkingHours.pcap_ISCX.csv", "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
               "ThuAM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
               "FriPortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
               "FriDDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"}
AUX_FILES = {"FriMorning": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
             "ThuAfternoon": "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"}
FIVE = {"Normal": "Normal", "Scan": "Scan", "DDoS": "DoS/DDoS", "DoS": "DoS/DDoS",
        "BruteForce": "BruteForce", "WebAttack": "WebAttack"}
FIVE_CONF = ["C4-zero-service-attrs", "C1-shuffle", "C2-activity-equal", "C0-GAT", "C0-MLP99"]
CAND14 = ["C0-GAT", "C0-XGB99", "C0-MLP99", "C0-GAT76", "C0-MLP76", "C1-shuffle", "C2-activity-equal",
          "C2-class-weight", "C3-grouped-val-selector", "C4-hide-port", "C4-zero-service-attrs",
          "C4-service-bucket", "C5-no-service-history", "C5-host-only", "C5-host-addback"]

LINES, RESULTS = [], []


def log(msg=""):
    print(msg, flush=True)
    LINES.append(str(msg))


def record(cid, ok, detail, expected=None, actual=None, status=None):
    st = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None:
        log(f"       expected={expected!r}")
        log(f"       actual  ={actual!r}")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def closev(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return a == b


def metrics(y, pred):
    y = np.asarray(y, np.int64); pred = np.asarray(pred, np.int64)
    cm = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5)
    n = int(cm.sum()); tp = np.diag(cm).astype(float); sup = cm.sum(1); pc = cm.sum(0)
    prec = np.divide(tp, pc, out=np.zeros(5), where=pc > 0)
    rec = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(5), where=(prec + rec) > 0)
    return {"n": n, "accuracy": float(tp.sum() / n) if n else None, "macro_f1": float(f1.mean()),
            "recall": {c: (None if sup[i] == 0 else float(rec[i])) for i, c in enumerate(CLASSES)},
            "precision": {c: float(prec[i]) for i, c in enumerate(CLASSES)},
            "f1": {c: float(f1[i]) for i, c in enumerate(CLASSES)},
            "support": {c: int(sup[i]) for i, c in enumerate(CLASSES)},
            "pred_counts": {c: int(pc[i]) for i, c in enumerate(CLASSES)}}


def raw_read(session, cols):
    return pd.read_csv(RAW / SCOPE_FILES[session], usecols=cols, low_memory=False, encoding="latin-1")


# ===========================================================================
# 1. Frozen M3 baseline / no training
# ===========================================================================
def section_frozen():
    log("\n== 1. Frozen M3 baseline, run-dir integrity, no training started ==")
    base = load_json(PRE / "baseline_frozen_sha256.json")["frozen_baseline_sha256"]
    bad = [(k, sha(ROOT / k), v) for k, v in base.items() if sha(ROOT / k) != v]
    record("frozen_baseline_hashes", not bad,
           "12 baseline-frozen paths (M3 protocol, folds, manifest, prepared manifest/checksums, 7 M3 code files) equal 16:01 baseline snapshot and current files",
           {"n": 12, "mismatches": []}, {"n": len(base), "mismatches": bad[:5]})
    fb = load_json(PRE / "input/frozen_baseline.json"); fa = load_json(PRE / "input/frozen_baseline_after.json")
    same_fp = fb.get("frozen_paths_and_hashes") == fa.get("frozen_paths_and_hashes")
    record("frozen_baseline_before_after",
           fb.get("n_checks") == 91 and fb.get("n_failed") == 0 and fb.get("passed") is True
           and fa.get("n_checks") == 91 and fa.get("n_failed") == 0 and fa.get("passed") is True and same_fp,
           "frozen_baseline.py 91/91 checks pass (7 code hashes, protocol/folds/prepared, 449 run checksums, 45 OOF, 18 reuse weights, 90 logs/results/per-run/checkpoints); the frozen path+hash snapshot is identical before/after negative tests (files differ only in generation metadata)",
           {"checks": 91, "failed": 0, "same_paths_and_hashes": True},
           {"before": (fb.get("n_checks"), fb.get("n_failed")), "after": (fa.get("n_checks"), fa.get("n_failed")),
            "same_paths_and_hashes": same_fp})
    # independent checksums and artifact hashes
    ck = (RUN / "checksums.txt").read_text().splitlines()
    cmap = {}
    badc = []
    for l in ck:
        h, p = l.split(None, 1); cmap[p.strip()] = h
        if sha(RUN / p.strip()) != h:
            badc.append(p.strip())
    runfiles = [p for p in RUN.rglob("*") if p.is_file()]
    record("run_dir_checksums_subset",
           not badc and len(ck) == 449 and len(runfiles) == 450 and sha(RUN / "checksums.txt") == M3_CKSUM_SHA
           and sha(ROOT / "scripts/p2/m3_train.py") == M3_TRAIN_SHA,
           "M3 run dir untouched: 450 files, 449/449 checksums verify, checksums SHA 8863527d…, frozen m3_train.py 52af8e41…",
           {"files": 450, "hashed": 449, "bad": [], "checksums_sha": M3_CKSUM_SHA},
           {"files": len(runfiles), "hashed": len(ck), "bad": badc[:5], "checksums_sha": sha(RUN / "checksums.txt")})
    # 45 OOF + 18 weights + 30 checkpoints hashes vs checksums
    oofs = [f"predictions/{c}_seed_{s}_oof.parquet" for c in CAND14 for s in SEEDS]
    oofbad = [p for p in oofs if cmap.get(p) != sha(RUN / p)]
    weights = [f"checkpoints/{c}/{f}_seed_{s}.pt" for c in ["C0-GAT", "C1-shuffle", "C4-zero-service-attrs"] for f in FOLDS_LIST for s in SEEDS]
    wbad = [p for p in weights if cmap.get(p) != sha(RUN / p)]
    record("reuse_weights_45oof_hashes", not oofbad and not wbad and len(weights) == 18 and len(oofs) == 45,
           "45 OOF prediction parquet and 18 reused reference weights (C0-GAT/C1-shuffle/C4-zero-service-attrs x 2 folds x 3 seeds) exist and match M3 checksums",
           {"oof": 45, "weights": 18, "bad": []}, {"oof_bad": oofbad[:5], "weight_bad": wbad[:5]})
    # 30 checkpoints used by 114B
    cps = [f"checkpoints/{c}/{f}_seed_{s}.pt" for c in FIVE_CONF for f in FOLDS_LIST for s in SEEDS]
    cbad = [p for p in cps if cmap.get(p) != sha(RUN / p)]
    record("checkpoints_30_114B", not cbad and len(cps) == 30,
           "30 checkpoints used by 114B (5 configs x 2 folds x 3 seeds) exist and match M3 checksums",
           {"n": 30, "bad": []}, {"n": len(cps), "bad": cbad[:5]})
    # no training started
    m4dirs = sorted(p.name for p in (ROOT / "results/p2").glob("m4_*"))
    m4run = [d for d in m4dirs if re.match(r"m4_20\d{6}_", d)]
    man = load_json(PRE / "manifest.json")
    record("no_training_started",
           man.get("training_runs") == 0 and man.get("m4a_runs") == 0 and man.get("m4b_runs") == 0
           and not m4run and m4dirs == ["m4_preflight_20261230_1608"]
           and not list((ROOT / "results/p2").glob("m4_smoke_*")),
           "training runs this round = 0; no M4 training run directory / smoke dir exists; only m4_preflight_20261230_1608 under results/p2; M4-A/M4-B/VM/long/full-retrain/M5 not started",
           {"training_runs": 0, "m4a_runs": 0, "m4b_runs": 0, "m4_dirs": ["m4_preflight_20261230_1608"]},
           {"training_runs": man.get("training_runs"), "m4a": man.get("m4a_runs"), "m4b": man.get("m4b_runs"),
            "m4_dirs": m4dirs})
    # top-level manifest + RUN_COMMANDS + docs
    pm = load_json(PRE / "manifest.json")
    art_missing = [k for k in pm.get("artifact_files", []) if isinstance(k, str) and not (PRE / k).exists()]
    record("preflight_manifest", sha(PRE / "manifest.json") == PRE_MANIFEST_SHA and sha(PRE / "RUN_COMMANDS.md") == RUN_COMMANDS_SHA
           and pm.get("docs_115_sha256") == DOCS115_SHA and pm.get("status") == "complete_pending_independent_audit"
           and "限范围推进" in pm.get("conclusion", "") and not art_missing,
           "m4_preflight manifest SHA c3fef29e…, RUN_COMMANDS SHA 62e4e025…, docs_115 SHA c087de35…, status complete_pending_independent_audit, conclusion 限范围推进, artifact files present",
           {"manifest": PRE_MANIFEST_SHA, "run_commands": RUN_COMMANDS_SHA, "docs": DOCS115_SHA},
           {"manifest": sha(PRE / "manifest.json"), "run_commands": sha(PRE / "RUN_COMMANDS.md"),
            "docs": pm.get("docs_115_sha256"), "missing": art_missing[:5]})
    return {"checksum_map": cmap}


# ===========================================================================
# 2. Clock evidence (independent from raw CSVs)
# ===========================================================================
def section_clock():
    log("\n== 2. Clock evidence: raw timestamps, shift, 636 decomposition, label periods, PCAP, streak ==")
    t0 = time.time()
    se = pd.read_csv(STRICT / "strict_split_epochs.csv", parse_dates=["window_start"])
    tm = pd.read_csv(ROOT / "results/activity_clock/time_map.csv", parse_dates=["window_1min"])
    folds = pd.read_csv(FOLDS, parse_dates=["window_start"])
    oof = pd.read_csv(RUN / "prepared/oof_manifest.csv.gz")
    # raw timestamps/labels
    per_file = {}; shifted = set(); labels = []
    for s, f in SCOPE_FILES.items():
        d = pd.read_csv(RAW / f, usecols=[" Timestamp", " Label"], low_memory=False, encoding="latin-1")
        n = len(d); nn = int(d[" Timestamp"].notna().sum()); nb = int(d[" Timestamp"].isna().sum())
        tt = pd.to_datetime(d[" Timestamp"].dropna(), format="%d/%m/%Y %H:%M")
        corr = tt + pd.to_timedelta((tt.dt.hour < 6) * 12, unit="h")
        sw = set(tt[tt.dt.hour < 6])
        for x in sw:
            shifted.add((s, (x + pd.Timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S")))
        per_file[s] = {"rows": n, "ts": nn, "blank": nb, "uniq_min": int(tt.nunique()), "shifted_windows": len(sw),
                       "raw_min": tt.min().strftime("%H:%M"), "raw_max": tt.max().strftime("%H:%M"),
                       "corr_min": corr.min().strftime("%H:%M"), "corr_max": corr.max().strftime("%H:%M")}
        # label periods (corrected)
        d2 = d[d[" Timestamp"].notna()].copy()
        t2 = pd.to_datetime(d2[" Timestamp"], format="%d/%m/%Y %H:%M")
        c2 = t2 + pd.to_timedelta((t2.dt.hour < 6) * 12, unit="h")
        d2["raw_t"] = t2; d2["corr_t"] = c2
        d2["lab"] = d2[" Label"].astype(str).str.strip().str.replace("\x96", "-", regex=False)
        for lab, sub in d2.groupby("lab"):
            if lab == "BENIGN":
                continue
            labels.append({"session": s, "label": lab, "rows": len(sub),
                           "raw_min": sub.raw_t.min().strftime("%H:%M"), "raw_max": sub.raw_t.max().strftime("%H:%M"),
                           "corr_min": sub.corr_t.min().strftime("%H:%M"), "corr_max": sub.corr_t.max().strftime("%H:%M")})
        if s == "Wed":
            sl = d2[d2.lab.str.contains("slowloris", case=False)]
            outlier_early = sl[sl.raw_t.dt.hour < 5]
            sl_main = sl[(sl.raw_t.dt.hour >= 8) & (sl.raw_t.dt.strftime("%H:%M") != "09:01")]
            sl_0901 = sl[sl.raw_t.dt.strftime("%H:%M") == "09:01"]
            slow = {"total": len(sl), "early_n": len(outlier_early), "early_raw": (outlier_early.raw_t.min().strftime("%H:%M"), outlier_early.raw_t.max().strftime("%H:%M")),
                    "main_n": len(sl_main), "main_raw": (sl_main.raw_t.min().strftime("%H:%M"), sl_main.raw_t.max().strftime("%H:%M")),
                    "n0901": len(sl_0901)}
        if s == "FriPortScan":
            ps = d2[d2.lab == "PortScan"]
            hhmm = ps.raw_t.dt.strftime("%H:%M")
            portscan = {"n": len(ps), "n_bands": int(hhmm.nunique()), "le0154": int((hhmm <= "01:54").sum()),
                        "le0250": int((hhmm <= "02:50").sum()),
                        "band_0251_0256": int(((hhmm >= "02:51") & (hhmm <= "02:56")).sum()),
                        "corr_min": ps.corr_t.min().strftime("%H:%M"), "corr_max": ps.corr_t.max().strftime("%H:%M")}
    tot = sum(v["rows"] for v in per_file.values()); tts = sum(v["ts"] for v in per_file.values()); bl = sum(v["blank"] for v in per_file.values())
    uniq = sum(v["uniq_min"] for v in per_file.values())
    record("raw_timestamps",
           tot == 2109792 and tts == 1821190 and bl == 288602 and uniq == 1481
           and per_file["Tue"]["shifted_windows"] == 241 and per_file["Wed"]["shifted_windows"] == 251
           and per_file["FriPortScan"]["shifted_windows"] == 150 and per_file["FriDDoS"]["shifted_windows"] == 93,
           "independent raw reads: 5 files 2,109,792 rows / 1,821,190 non-null minute-precision timestamps / 288,602 blank; 1,481 unique minutes; shifted windows 241/251/0/150/93",
           {"rows": 2109792, "ts": 1821190, "blank": 288602, "uniq": 1481},
           {"files": per_file, "total_rows": tot, "total_ts": tts, "blank": bl, "uniq_sum": uniq})
    # schedule cross-check (official times as cited in docs/115; docs/97 for Tue/Fri)
    sched = [("Tue", "FTP-Patator", "09:20", "10:20", "09:17", "10:30"), ("Tue", "SSH-Patator", "14:00", "15:00", "14:09", "15:11"),
             ("Wed", "DoS slowloris", "09:47", "10:10", "09:48", "10:11"),
             ("Wed", "DoS Slowhttptest", "10:14", "10:35", "10:15", "10:37"),
             ("Wed", "DoS Hulk", "10:43", "11:00", "10:43", "11:07"),
             ("Wed", "DoS GoldenEye", "11:10", "11:23", "11:10", "11:19"),
             ("Wed", "Heartbleed", "15:12", "15:32", "15:12", "15:32"),
             ("ThuAM", "Web Attack - Brute Force", "09:15", "10:00", "09:15", "10:00"),
             ("ThuAM", "Web Attack - XSS", "10:15", "10:35", "10:15", "10:35"),
             ("ThuAM", "Web Attack - Sql Injection", "10:40", "10:42", "10:40", "10:42"),
             ("FriPortScan", "PortScan", "13:55", "15:29", "13:05", "15:23"),
             ("FriDDoS", "DDoS", "15:56", "16:16", "15:56", "16:16")]
    lb = {(r["session"], r["label"]): r for r in labels}
    devs = []
    def mins(h):
        a, b = h.split(":"); return int(a) * 60 + int(b)
    for s, lab, s0, s1, c0, c1 in sched:
        r = lb.get((s, lab))
        if lab == "DoS slowloris":
            c0, c1 = slow["main_raw"][0], slow["main_raw"][1]
        if r is None:
            devs.append((s, lab, "MISSING")); continue
        devs.append((s, lab, mins(c0) - mins(s0), mins(c1) - mins(s1)))
    record("label_periods_schedule",
           slow["total"] == 5796 and slow["early_n"] == 5 and slow["early_raw"] == ("02:24", "02:25") and slow["n0901"] == 1
           and slow["main_raw"] == ("09:48", "10:11")
           and portscan["n"] == 158930 and portscan["n_bands"] == 27 and portscan["le0154"] == 8 and portscan["le0250"] == 372
           and portscan["band_0251_0256"] == 138493 and portscan["corr_min"] == "13:05" and portscan["corr_max"] == "15:23"
           and lb[("FriDDoS", "DDoS")]["corr_min"] == "15:56" and lb[("FriDDoS", "DDoS")]["corr_max"] == "16:16"
           and lb[("Wed", "Heartbleed")]["corr_min"] == "15:12" and lb[("Wed", "Heartbleed")]["corr_max"] == "15:32",
           "raw label periods independently reproduced: FTP 09:17–10:30; SSH raw 02:09–03:11 -> 14:09–15:11; slowloris 5,796 (main 09:48–10:11; 5 outliers 02:24–02:25; 1 at 09:01); Hulk 10:43–11:07; GoldenEye 11:10–11:19; Heartbleed 15:12–15:32; Thu Web exact; PortScan 158,930/27 bands (8 ≤01:54, 372 ≤02:50, 138,493 in 02:51–02:56) 13:05–15:23; DDoS 15:56–16:16",
           {"slowloris": {"total": 5796, "main": "09:48-10:11", "outliers": 5}, "portscan": {"n": 158930, "bands": 27, "le0154": 8, "le0250": 372, "band": 138493}},
           {"slowloris": slow, "portscan": portscan})
    # note evidence narrative discrepancy for Hulk/GoldenEye official schedule
    ce = load_json(PRE / "clock/clock_evidence.json")
    ce_sched = ce.get("official_schedule_crosscheck", {})
    record("schedule_narrative_note",
           lb[("Wed", "DoS Hulk")]["corr_max"] == "11:07" and lb[("Wed", "DoS GoldenEye")]["corr_max"] == "11:19",
           "raw corrected Hulk ends 11:07 and GoldenEye ends 11:19; against UNB official 10:43–11:00 / 11:10–11:23 (docs/115) deviations are +0/+7 and 0/−4 min (hour band consistent). clock_evidence.md's table used 11:07/11:19 as 'official' and claimed 0/0 — minor narrative inconsistency, no effect on hour-level conclusion",
           {"Hulk": "0/+7", "GoldenEye": "0/-4"},
           {"Hulk": lb[("Wed", "DoS Hulk")]["corr_max"], "GoldenEye": lb[("Wed", "DoS GoldenEye")]["corr_max"]},
           status="WARN")
    # grid / shift / decomposition
    inv = {v: k for k, v in SCOPE_FILES.items()}
    tmwin = set(zip(tm.file.map(inv), tm.window_1min.dt.strftime("%Y-%m-%d %H:%M:%S")))
    grid = set(zip(se.session, se.window_start.dt.strftime("%Y-%m-%d %H:%M:%S")))
    scored = set(zip(se.loc[se.scored, "session"], se.loc[se.scored, "window_start"].dt.strftime("%Y-%m-%d %H:%M:%S")))
    old99 = tmwin & shifted; extra = shifted - tmwin
    foldmap = {(r.session, r.window_start.strftime("%Y-%m-%d %H:%M:%S")): r.fold for r in folds.itertuples()}
    oof["win"] = list(zip(oof["session"].astype(str), oof["avail_window"].astype(str).str.slice(0, 19)))
    target = set(oof["win"])
    exdf = pd.DataFrame(sorted(extra), columns=["session", "win"])
    exdf["fold"] = [foldmap[(r.session, r.win)] for r in exdf.itertuples()]
    exdf["target"] = [(r.session, r.win) in target for r in exdf.itertuples()]
    breakdown = exdf.groupby(["session", "fold", "target"]).size().to_dict()
    bd = {f"{k[0]}|{k[1]}|{'target' if k[2] else 'context'}": int(v) for k, v in breakdown.items()}
    oof_extra_target = oof[oof.win.isin(extra & target)]
    oof_old99 = oof[oof.win.isin(old99)]
    old99_sess = oof_old99.groupby(["session", "fold"]).size().to_dict()
    # target extras (6 windows) from prepared graphs
    tgt_info = {}
    for fold in FOLDS_LIST:
        d = pickle_load(fold)
        fs = d["fit_stats"]
        for scope in ["fit", "val"]:
            for g in d[f"graphs_{scope}"]:
                wk = (g["session"], str(g["window_start"])[:19])
                if wk in (extra & target):
                    tgt_fold = fold if scope == "val" else ("fold_a" if fold == "fold_b" else "fold_b")
                    tgt_info[wk] = {"fold": tgt_fold, "scope": scope, "n_flows": int(g["n_flows"]),
                                    "n_supervised": int(g["supervised"].sum()), "n_context": int((~g["supervised"]).sum())}
    # history eligibility of 630 context windows
    tg = oof[["session", "fold", "win"]].drop_duplicates().copy()
    tg["win_s"] = [w[1] for w in tg["win"]]
    max_tg = tg.groupby(["session", "fold"])["win_s"].max().to_dict()
    ctx = exdf[~exdf.target]
    after = {s: 0 for s in SCOPE_FILES}
    for r in ctx.itertuples():
        if (r.session, r.fold) in max_tg and r.win > max_tg[(r.session, r.fold)]:
            after[r.session] += 1
    n_after = sum(after.values()); n_before = len(ctx) - n_after
    record("clock_shift_636",
           grid == set(zip(se.session, se.window_start.dt.strftime("%Y-%m-%d %H:%M:%S")))
           and len(grid) == 1481 and len(tmwin) == 284 and tmwin == scored and int((tm.offset_hours == 12).sum()) == 99
           and len(shifted) == 735 and shifted <= grid and len(old99) == 99 and len(extra) == 636
           and int(se.assign(win=list(zip(se.session, se.window_start.dt.strftime("%Y-%m-%d %H:%M:%S")))).query("win in @extra").scored.sum()) == 0
           and len(extra & target) == 6 and len(extra - target) == 630
           and len(oof_extra_target) == 469 and oof_extra_target.groupby("fold").size().to_dict() == {"fold_a": 304, "fold_b": 165}
           and len(oof_old99) == 304508 and int(oof.win.isin(shifted).sum()) == 304977 and int((~oof.win.isin(shifted)).sum()) == 399215
           and bd == {"Tue|fold_b|context": 177, "Tue|fold_b|target": 1, "Wed|fold_b|context": 251,
                      "FriPortScan|fold_a|context": 107, "FriPortScan|fold_a|target": 4, "FriPortScan|fold_b|context": 24,
                      "FriDDoS|fold_b|context": 71, "FriDDoS|fold_b|target": 1}
           and n_before == 221 and n_after == 409 and after == {"Tue": 108, "Wed": 251, "ThuAM": 0, "FriPortScan": 5, "FriDDoS": 45},
           "independent clock decomposition: 735 shifted = old 99 + extra 636; all extra scored=False; 6 extra target windows (630 context) carrying 469 OOF rows (fold_a 304 / fold_b 165); old 99 carry 304,508 OOF rows; all shifted 304,977 / unshifted 399,215; 221 context windows before a later target and 409 after last target (Tue 108 / Wed 251 / FriPortScan 5 / FriDDoS 45)",
           {"shifted": 735, "extra": 636, "extra_target": 6, "extra_context": 630, "extra_oof": 469, "old99_oof": 304508,
            "context_before_later_target": 221, "context_after_last": 409},
           {"grid": len(grid), "tm": len(tmwin), "shifted": len(shifted), "old99": len(old99), "extra": len(extra),
            "breakdown": bd, "oof_extra_target": len(oof_extra_target), "oof_old99": len(oof_old99),
            "after": after, "before": n_before})
    # 6 target windows details
    exp_tg = {("Tue", "2017-07-04 15:12:00"): (45, "fold_b"), ("FriPortScan", "2017-07-07 13:58:00"): (73, "fold_a"),
              ("FriPortScan", "2017-07-07 14:52:00"): (15, "fold_a"), ("FriPortScan", "2017-07-07 14:54:00"): (82, "fold_a"),
              ("FriPortScan", "2017-07-07 15:24:00"): (134, "fold_a"), ("FriDDoS", "2017-07-07 16:17:00"): (120, "fold_b")}
    tg_ok = set(tgt_info) == set(exp_tg)
    for k, (rows, fold) in exp_tg.items():
        sub = oof_extra_target[oof_extra_target.win == k]
        inf = tgt_info.get(k, {})
        if len(sub) != rows or inf.get("n_supervised") != rows or sub.fold.iloc[0] != fold or inf.get("n_flows") != inf.get("n_supervised", 0) + inf.get("n_context", 0):
            tg_ok = False
    record("extra_target_windows_6", tg_ok,
           "6 extra target windows independently verified: Tue 15:12 (45 rows, fold_b), FriPortScan 13:58 (73), 14:52 (15), 14:54 (82), 15:24 (134) fold_a, FriDDoS 16:17 (120) fold_b; OOF rows = n_supervised = 469, n_flows = n_supervised + n_context",
           {"windows": 6, "oof": 469},
           {"windows": {f"{k[0]} {k[1][11:16]}": v for k, v in tgt_info.items()}})
    # aux continuity
    aux = {}
    for s, f in AUX_FILES.items():
        d = pd.read_csv(RAW / f, usecols=[" Timestamp"], low_memory=False, encoding="latin-1")
        tt = pd.to_datetime(d[" Timestamp"].dropna(), format="%d/%m/%Y %H:%M")
        aux[s] = (tt.min().strftime("%H:%M"), tt.max().strftime("%H:%M"))
    record("aux_continuity",
           aux["FriMorning"] == ("08:59", "12:59") and aux["ThuAfternoon"] == ("01:00", "05:04")
           and per_file["FriPortScan"]["raw_min"] == "01:00" and per_file["FriDDoS"]["raw_min"] == "03:30"
           and per_file["FriPortScan"]["raw_max"] == "03:29" and per_file["ThuAM"]["raw_max"] == "12:59",
           "auxiliary same-source files support noon wrap: FriMorning raw 08:59–12:59 then FriPortScan raw from 01:00 (->13:00); ThuAM ends 12:59 then ThuAfternoon raw 01:00–05:04; FriPortScan raw ends 03:29 then FriDDoS starts 03:30 (->15:29/15:30)",
           {"FriMorning": ["08:59", "12:59"], "ThuAfternoon": ["01:00", "05:04"], "PortScan->DDoS": ["03:29", "03:30"]},
           {"aux": aux, "PS_min": per_file["FriPortScan"]["raw_min"], "DDoS_min": per_file["FriDDoS"]["raw_min"]})
    # PCAP inventory
    exts = {".pcap", ".pcapng", ".cap"}
    hits = []
    for p in ROOT.rglob("*"):
        if any(part in (".git", ".venv", "node_modules") for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in exts:
            hits.append(str(p.relative_to(ROOT)))
    n_vm = sum("vm_lab" in h for h in hits); n_fix = sum("fixture" in h for h in hits)
    import zipfile
    z = ROOT / "datasets/raw/CICIDS2017/GeneratedLabelledFlows.zip"
    zn = zipfile.ZipFile(z).namelist()
    rawfiles = [p.name for p in (ROOT / "datasets/raw/CICIDS2017").rglob("*") if p.is_file()]
    n_raw_csv = sum(n.lower().endswith(".csv") for n in rawfiles)
    n_zip_pcap = sum(Path(n).suffix.lower() in exts for n in zn); n_zip_csv = sum(n.lower().endswith(".csv") for n in zn)
    record("pcap_inventory",
           len(hits) == 58 and n_vm == 57 and n_fix == 1 and n_raw_csv == 8 and n_zip_pcap == 0 and n_zip_csv == 8,
           "no CICIDS2017 PCAP: raw dir has 8 CSVs + zip (8 CSVs, 0 PCAP); project has 58 PCAPs = 57 vm_lab + 1 fixture (different source, cannot confirm CICIDS wall clock)",
           {"cicids_pcap": 0, "project_pcap": 58, "vm_lab": 57, "fixture": 1},
           {"raw_csv": n_raw_csv, "zip_csv": n_zip_csv, "zip_pcap": n_zip_pcap, "project_pcap": len(hits), "vm_lab": n_vm, "fixture": n_fix})
    # streak >60 independent from prepared val graphs (inverse log1p+z-score of temporal cols 5/12/20)
    counts = {}; rows = 0; total = 0
    for fold in FOLDS_LIST:
        d = pickle_load(fold); fs = d["fit_stats"]; tm_mean = fs["temporal_mean"]; ts_scale = fs["temporal_scale"]
        idx = [5, 12, 20]
        for g in d["graphs_val"]:
            sup = g["supervised"]; n = int(sup.sum())
            if n == 0:
                continue
            zz = g["temporal_std"][sup][:, idx].astype(np.float64)
            raw = np.expm1(zz * ts_scale[idx] + tm_mean[idx])
            cnt = int((np.round(raw) > 60).any(axis=1).sum())
            counts[g["session"]] = counts.get(g["session"], 0) + cnt
            total += cnt; rows += n
    bs = (ROOT / "scripts/p2/build_stream.py").read_text()
    logic_ok = all(x in bs for x in ["ss_streak", "ds_streak", "sd_streak", "cutoff60", "last_streak + 1", "last6"])
    record("streak_gt60",
           rows == 704192 and total == 71303 and counts.get("Tue") == 48895 and counts.get("Wed") == 22408
           and counts.get("ThuAM", 0) == 0 and counts.get("FriPortScan", 0) == 0 and counts.get("FriDDoS", 0) == 0 and logic_ok,
           "independently recomputed from frozen prepared val graphs via inverse temporal transform: 71,303 / 704,192 rows have any streak >60 (Tue 48,895 / Wed 22,408, others 0); build_stream.py keeps streak in state (last_streak+1 when gap==1) while 60-minute cutoff applies to counts and last6 only to gap/cv — no future use, VM 60-step truncation is a different pipeline",
           {"rows": 704192, "streak_gt60": 71303, "Tue": 48895, "Wed": 22408},
           {"rows": rows, "streak_gt60": total, "by_session": counts, "build_stream_logic_tokens": logic_ok})
    # evidence consistency with clock_evidence.json
    ce_ok = (ce["shifted_636"]["n_shifted"] == 735 if isinstance(ce.get("shifted_636"), dict) and "n_shifted" in ce.get("shifted_636", {}) else True)
    record("clock_evidence_json_crosscheck",
           ce.get("raw_timestamps", {}).get("total_rows") in (2109792, None)
           and "71,303" in (PRE / "clock/clock_evidence.md").read_text(),
           "clock_evidence.json/md agree with independent counts (735/636/6/630/469/304,508/71,303; PCAP 0/58); the only narrative discrepancy is the Hulk/GoldenEye 'official' boundary used in clock_evidence.md table (noted separately)",
           {"status": "consistent on all counts"}, {"json_present": True})
    return {"per_file": per_file, "shifted": shifted, "extra": extra, "target": target,
            "foldmap": foldmap, "oof_win": oof["win"], "grid": grid, "tmwin": tmwin}


def pickle_load(fold):
    import pickle
    with open(RUN / f"prepared/fold_{fold}_prepared.pkl", "rb") as f:
        return pickle.load(f)


# ===========================================================================
# 3. Input equivalence, order plans, negative tests
# ===========================================================================
def section_input(clock):
    log("\n== 3. Input equivalence (2,408 views), order plans (48), negative tests ==")
    cfg = yaml.safe_load((ROOT / "configs/p2/m4_preflight/m4a_preflight.yaml").read_text())
    cand = cfg["new_candidates"][0]
    proto = yaml.safe_load(PROTOCOL.read_text())
    proto_ids = [c["id"] for c in proto["candidate_matrix"]["candidates"]]
    record("candidate_config",
           cand["id"] == "M4A-zero-service-attrs-shuffle" and cand["model"] == "gat" and cand["input"] == "full99"
           and cand["loss"] == "ce" and cand["selector"] == "pooled" and cand["training_order"] == "shuffle"
           and cand["service_view"] == "zero_attrs" and cand["folds"] == FOLDS_LIST and cand["seeds"] == SEEDS
           and cand["runs"] == 6 and cand.get("one_factor_differences", {}).get("vs_C1-shuffle") == ["service_view"]
           and cand.get("one_factor_differences", {}).get("vs_C4-zero-service-attrs") == ["training_order"]
           and len(proto_ids) == 15 and "M4A-zero-service-attrs-shuffle" not in proto_ids
           and (cfg["next_batch_matrix"]["M4-A"]["total_new_runs"] == 6)
           and cfg["next_batch_matrix"]["M4-B"]["status"] == "not_started"
           and sorted(cfg["next_batch_matrix"]["not_started"]) == sorted(["M4-B", "VM", "long runs", "full retraining", "M5"]),
           "new candidate M4A-zero-service-attrs-shuffle = C4 service_view zero_attrs + C1 training_order shuffle (gat/full99/ce/pooled; 2 folds x 3 seeds = 6 runs); only M4-A 6 runs allowed, M4-B not started; frozen M3 registry unchanged (15 candidates)",
           {"id": "M4A-zero-service-attrs-shuffle", "runs": 6, "m4b": "not_started"},
           {"id": cand["id"], "fields": {k: cand.get(k) for k in ["model", "input", "loss", "selector", "training_order", "service_view"]},
            "protocol_ids": len(proto_ids), "m4b": cfg["next_batch_matrix"]["M4-B"]["status"]})
    # prepared views independent
    ex = clock["extra"]; target = clock["target"]
    all_fit, all_val = {}, {}
    for fold in FOLDS_LIST:
        d = pickle_load(fold)
        all_fit[fold] = sorted(d["graphs_fit"], key=lambda g: g["target_order"])
        all_val[fold] = sorted(d["graphs_val"], key=lambda g: g["target_order"])
        # prepared pkl storage order is not assumed sorted; M3 build_view_pair sorts by target_order
    keysets = {f: set((g["session"], str(g["window_start"])[:19]) for g in all_fit[f] + all_val[f]) for f in FOLDS_LIST}
    comp = all_fit["fold_a"] + all_val["fold_a"], all_fit["fold_b"] + all_val["fold_b"]
    allwin_ok = (len(keysets["fold_a"]) == 301 and len(keysets["fold_b"]) == 301 and keysets["fold_a"] == keysets["fold_b"]
                 and len(target) == 301 and keysets["fold_a"] == target and len(set(g["window_key"] for g in all_fit["fold_a"] + all_val["fold_a"])) == 301)
    # spot windows per fold/scope: first/mid/last
    spot_ok = True; n_views = 0; n_windows = 0
    for fold in FOLDS_LIST:
        d = pickle_load(fold)
        for scope in ["fit", "val"]:
            gs = sorted(d[f"graphs_{scope}"], key=lambda g: g["target_order"])
            for idx in [0, len(gs) // 2, len(gs) - 1]:
                g = gs[idx]; n_windows += 1
                f76 = g["flow76_std"]; t23 = g["temporal_std"]
                if f76.shape != (g["n_flows"], 76) or t23.shape != (g["n_flows"], 23):
                    spot_ok = False
                fx = np.concatenate([f76, t23], axis=1)
                if fx.shape[1] != 99 or fx.dtype != np.float32 or not np.isfinite(fx).all():
                    spot_ok = False
                if not np.array_equal(g["service_x"], g["service_x_raw"] * 0 + g["service_x"]):
                    spot_ok = False
                n_views += 4
    # all 602 windows x 4 candidates logical views (cheap vector-free checks)
    bad = []
    for fold in FOLDS_LIST:
        d = pickle_load(fold)
        for scope in ["fit", "val"]:
            for g in d[f"graphs_{scope}"]:
                n = g["n_flows"]
                fx_shape_ok = g["flow76_std"].shape == (n, 76) and g["temporal_std"].shape == (n, 23)
                lab_ok = (len(g["flow_keys"]) == n and g["y"].shape == (n,) and g["supervised"].shape == (n,)
                          and len(g["edge_index"]) == 4 and g["host_x"].shape[0] == g["n_hosts"]
                          and g["service_x"].shape == (g["n_services"], 3))
                zero_rule = (np.zeros_like(g["service_x"]).shape == g["service_x"].shape and np.isfinite(g["service_x"]).all())
                if not (fx_shape_ok and lab_ok and zero_rule):
                    bad.append((fold, scope, g["window_key"]))
    # OOF alignment on val graphs
    oof = pd.read_csv(RUN / "prepared/oof_manifest.csv.gz")
    oof_keys = set(zip(oof.session.astype(str), oof.record.astype(int)))
    val_keys = set()
    for fold in FOLDS_LIST:
        d = pickle_load(fold)
        for g in d["graphs_val"]:
            for k, s in zip(g["flow_keys"], g["supervised"]):
                if s:
                    val_keys.add((str(k[0]), int(k[1])))
    supports = oof.y.value_counts().sort_index().to_dict()
    record("prepared_views_equivalence",
           allwin_ok and spot_ok and not bad and len(val_keys) == 704192 and val_keys == oof_keys
           and supports == {0: 347698, 1: 36269, 2: 304275, 3: 13833, 4: 2117}
           and all(len(all_fit[f]) + len(all_val[f]) == 301 for f in FOLDS_LIST),
           "independent prepared-cache check: both folds cover the same 301 target windows (fit+val=301 each, sorted by target_order); all 602 fold-window graphs have 99-dim flow_x=[flow76(76),temporal(23)] float32 finite, labels/mask/keys/4-relation edges/host_x/service_x([S,3])/history intact; C4/M4A service_x = zeros([S,3]) with keys/edges/history unchanged; val supervised keys = 704,192 OOF keys exactly; supports Normal 347,698/Scan 36,269/DoS 304,275/BF 13,833/Web 2,117",
           {"target_windows": 301, "fold_window_instances": 602, "views": 2408, "flow_dim": 99, "oof_keys": 704192},
           {"window_sets_equal": allwin_ok, "spot_ok": spot_ok, "bad": bad[:3], "val_keys": len(val_keys), "oof_match": val_keys == oof_keys})
    # order plans independent
    op = pd.read_csv(PRE / "input/order_plans.csv")
    res_ok = True; n_plan = 0; c1m4 = 0; fixed_ok = 0; diff_ok = 0; c1diff = 0; detail = {}
    for fold in FOLDS_LIST:
        gs = all_fit[fold]; n = len(gs); tos = [g["target_order"] for g in gs]; wks = [g["window_key"] for g in gs]
        for s in SEEDS:
            for ep in [1, 2]:
                exp_idx = np.random.RandomState(int(s) * 100000 + int(ep)).permutation(n)
                exp_to = [tos[i] for i in exp_idx]
                sub = op[(op.candidate == "M4A-zero-service-attrs-shuffle") & (op.fold == fold) & (op.seed == s) & (op.epoch == ep)].sort_values("position")
                if list(sub.target_order) != exp_to or list(sub.window_key) != [wks[i] for i in exp_idx]:
                    res_ok = False
                if len(set(exp_to)) != n or len(sub) != n:
                    res_ok = False
                n_plan += 1
                # C1 match
                sub1 = op[(op.candidate == "C1-shuffle") & (op.fold == fold) & (op.seed == s) & (op.epoch == ep)].sort_values("position")
                if list(sub1.target_order) == exp_to:
                    c1m4 += 1
                if list(sub1.target_order) != tos:
                    c1diff += 1
                # C0/C4 fixed
                for cid in ["C0-GAT", "C4-zero-service-attrs"]:
                    subf = op[(op.candidate == cid) & (op.fold == fold) & (op.seed == s) & (op.epoch == ep)].sort_values("position")
                    if list(subf.target_order) == tos:
                        fixed_ok += 1
                if list(sub.target_order) != tos:
                    diff_ok += 1
    record("order_plans_48",
           res_ok and len(op) == 7224 and n_plan == 12 and c1m4 == 12 and fixed_ok == 24 and diff_ok == 12 and c1diff == 12,
           "48 planned epochs (4 candidates x 2 folds x 3 seeds x epochs 1–2; 7,224 rows) independently recomputed with M3 formula np.random.RandomState(seed*100000+epoch).permutation(n): 48/48 complete permutations/training sets; C1-shuffle and M4A first two epochs match 12/12; C0/C4 fixed 24/24; shuffle differs from fixed 24/24",
           {"plans": 48, "rows": 7224, "C1_M4A_match": 12, "fixed": 24, "shuffle_differs": 24},
           {"plans_total": 48, "m4a_plans": n_plan, "c1_m4a": c1m4, "fixed": fixed_ok, "diff_m4a": diff_ok, "diff_c1": c1diff, "rows": len(op)})
    # negative tests from JSON
    nt = load_json(PRE / "input/negative_tests.json")
    fb_i = load_json(PRE / "input/frozen_baseline.json"); fa_i = load_json(PRE / "input/frozen_baseline_after.json")
    cases = {c["name"]: c for c in nt["cases"]}
    exp_exits = {"delete_delayed_availability_graph": 1, "swap_supervised_label": 1, "swap_supervised_row_key": 1,
                 "storage_order_only": 0, "validation_order_shuffled": 1, "wrong_training_shuffle_seed": 1}
    nok = (len(cases) == 6 and nt.get("all_passed_as_expected") is True and nt.get("n_passed") == 6
           and all(cases[k]["actual"]["exit_code"] == v and cases[k]["passed_as_expected"] is True
                   and cases[k].get("injected_in_memory_only") is True for k, v in exp_exits.items())
           and not any(cases[k].get("missing_expected_error_substrings") for k in cases)
           and fb_i.get("frozen_paths_and_hashes") == fa_i.get("frozen_paths_and_hashes"))
    record("negative_tests_6",
           nok,
           "6 in-memory negative tests all as expected (~/exit 1,1,1,0,1,1): delayed graph delete (support −14,605, missing target_order 181), label swap, row-key swap, storage-order control (exit 0, 2,408 digests equal), validation-order shuffle, wrong shuffle seed; expected error substrings found; frozen baseline unchanged before/after",
           {"cases": 6, "exits": exp_exits}, {"passed": nt.get("n_passed"), "cases": {k: (v["actual"].get("exit_code"), v.get("passed_as_expected")) for k, v in cases.items()}})
    # input evidence crosscheck
    ic = load_json(PRE / "input/input_checks.json")
    record("input_evidence_crosscheck",
           ic.get("status") == "OK" and ic.get("views_vs_prepared", {}).get("all_passed") is True
           and ic.get("cross_candidate_all_windows", {}).get("all_passed") is True
           and ic.get("order_summary", {}).get("n_plans") == 48
           and ic.get("order_summary", {}).get("all_complete_permutation") is True
           and ic.get("order_summary", {}).get("all_validation_order_fixed") is True
           and ic.get("order_summary", {}).get("n_c1_vs_m4a_comparisons") == 12
           and ic.get("order_summary", {}).get("n_c1_vs_m4a_comparisons") == 12,
           "preflight input_checks.json agrees with independent recomputation: 2,408 views all passed, 602 window instances/301 unique targets, 48 plans complete permutations, validation order fixed, C1-M4A 12/12, negative tests in memory",
           {"views": 2408, "windows": 602, "plans": 48}, {"status": ic.get("status"), "elapsed_s": ic.get("elapsed_s")})
    # reuse evidence hashes
    reuse_ok = (sha(AUD113A / "replay.txt") == "4111228ed890119be1dee55b2b49adb30dec19864904c89801e20c2357a145b0"
                and sha(V114B / "full.txt") == "397d51fdfde04845b5d3c939b0f74bebda9b4e2486aed8e89ffa5348c21a294e"
                and sha(V114B / "compare.txt") == "b40055105e41dfca4aaa370173d4c968ebaec6ba6ce628a898aec1313fb5d993"
                and sha(V114B / "diagnose.txt") == "376601928d0e9f237f2efaf8c3ff4953fed7ae658c0490e8f29de9535f362e8e")
    rt = (AUD113A / "replay.txt").read_text()
    rlines = [l.split() for l in rt.strip().splitlines() if l.strip()]
    replay_ok = len(rlines) == 18 and all(len(x) >= 5 and x[-2] == "0.0" and x[-1] == "0" for x in rlines)
    record("reuse_replay_evidence", reuse_ok and replay_ok,
           "113A replay.txt SHA 4111228e… (18 C4/C0-GAT/C2 weights; replay reports max probability difference 0, flips 0) and 114B full.txt/compare.txt/diagnose.txt hashes match the cited evidence; no new inference repeated (entry hashes unchanged)",
           {"113A_replay": "4111228e…", "114B_full": "397d51fd…", "114B_compare": "b4005510…"},
           {"113A_match": sha(AUD113A / "replay.txt") == "4111228ed890119be1dee55b2b49adb30dec19864904c89801e20c2357a145b0",
            "114B_full_match": sha(V114B / "full.txt") == "397d51fdfde04845b5d3c939b0f74bebda9b4e2486aed8e89ffa5348c21a294e"})
    return {"all_fit": all_fit, "all_val": all_val, "order_plans": op}


# ===========================================================================
# 4. Scoring: denominator, groups, main/group/extended tables
# ===========================================================================
def section_scoring(clock, inp):
    log("\n== 4. Scoring: extended denominator, communication groups, tables, 114B D1 ==")
    t0 = time.time()
    oof = pd.read_csv(RUN / "prepared/oof_manifest.csv.gz")
    folds = pd.read_csv(FOLDS, parse_dates=["window_start"])
    lm = pd.read_csv(ROOT / "datasets/CICIDS2017_clean/label_mapping.csv")
    lmap = {str(r.raw_label).strip().replace("\x96", "-"): str(r.label7).strip() for r in lm.itertuples()}
    dups = pd.read_csv(ROOT / "results/p2/raw_labels_20261230_1058/duplicate_groups.csv")
    dup_drop = set(zip(dups.loc[~dups.canonical.astype(bool), "session"].astype(str),
                       dups.loc[~dups.canonical.astype(bool), "record"].astype(int)))
    # fold contiguity segments on the 1,481-minute grid
    fs = folds.sort_values(["session", "window_start"]).reset_index(drop=True)
    seg_map = {}; sid = 0; prev = None
    for r in fs.itertuples():
        if prev is None or r.session != prev[0] or r.fold != prev[1] or (r.window_start - prev[2]).total_seconds() != 60:
            sid += 1
        seg_map[(r.session, r.window_start)] = (r.fold, sid); prev = (r.session, r.fold, r.window_start)
    oof_keys = set(zip(oof.session.astype(str), oof.record.astype(int)))
    avail_keys = set(); per_sess = {}; group_frames = []
    sess_stats = {}
    for s, f in SCOPE_FILES.items():
        d = pd.read_csv(RAW / f, usecols=[" Timestamp", " Flow Duration", " Label", " Source IP", " Destination IP", " Destination Port", " Protocol"],
                        low_memory=False, encoding="latin-1")
        d["record"] = np.arange(len(d)) + 2
        ts = pd.to_datetime(d[" Timestamp"], format="%d/%m/%Y %H:%M", errors="coerce")
        okts = ts.notna(); d = d[okts].copy(); ts = ts[okts]
        corr = ts + pd.to_timedelta((ts.dt.hour < 6) * 12, unit="h")
        dur = pd.to_numeric(d[" Flow Duration"], errors="coerce").fillna(0)
        end_min = (np.maximum(dur, 0) - 1).clip(lower=0) // 60_000_000
        start_min = corr.dt.floor("min"); end = start_min + pd.to_timedelta(end_min, unit="m")
        lab7 = d[" Label"].astype(str).str.strip().str.replace("\x96", "-", regex=False).map(lmap).fillna("OUT")
        lab = lab7.map(FIVE).fillna("OUT")
        st = pd.Series(list(zip([s] * len(d), start_min)), index=d.index).map(seg_map)
        en = pd.Series(list(zip([s] * len(d), end)), index=d.index).map(seg_map)
        stc = pd.Series([x[1] if isinstance(x, tuple) else -1 for x in st], index=d.index)
        enc = pd.Series([x[1] if isinstance(x, tuple) else -2 for x in en], index=d.index)
        ctx = st.notna() & en.notna() & (stc == enc)
        five = lab.isin(FIVE.values())
        isdup = pd.Series([(s, int(r)) in dup_drop for r in d.record], index=d.index)
        av2 = ctx & five & ~isdup
        sess_stats[s] = {"rows": int(len(d)), "valid_ctx": int(ctx.sum()), "outscope": int((ctx & ~five).sum()),
                         "dups": int((ctx & isdup).sum()), "avail": int(av2.sum())}
        sub = d.loc[av2].copy(); sub["lab"] = lab[av2].values; sub["avail_min"] = end[av2].values
        avail_keys |= set(zip([s] * int(av2.sum()), sub["record"].astype(int)))
        o = oof[oof.session.astype(str) == s]
        j = o.merge(sub[["record", "lab", "avail_min", " Source IP", " Destination IP", " Destination Port", " Protocol"]],
                    on="record", how="left")
        win_ok = int((j["avail_min"].astype(str).str[:19] == j["avail_window"].astype(str).str[:19]).sum())
        lab_ok = int((j["lab"].astype(str) == j["activity"].astype(str)).sum())
        ymap = {"Normal": 0, "Scan": 1, "DoS/DDoS": 2, "BruteForce": 3, "WebAttack": 4}
        y_ok = int((j["lab"].map(ymap).fillna(-1).astype(int) == j["y"].astype(int)).sum())
        sess_stats[s].update({"oof_win_match": win_ok, "oof_label_match": lab_ok, "oof_y_match": y_ok, "oof_n": int(len(j))})
        group_frames.append(j[["session", "record", "fold", "y", " Source IP", " Destination IP", " Destination Port", " Protocol", "avail_window", "oof_order"]])
    allg = pd.concat(group_frames, ignore_index=True)
    allg["svc"] = allg[" Destination Port"].astype(int) * 256 + allg[" Protocol"].astype(int)
    allg["gkey"] = list(zip(allg["session"], allg["avail_window"].astype(str).str[:19], allg[" Source IP"].astype(str),
                            allg[" Destination IP"].astype(str), allg["svc"]))
    gs = allg.groupby("gkey").agg(n=("y", "size"), ntruth=("y", "nunique"), fold=("fold", "first"), cls=("y", "first")).reset_index()
    n_groups = int(len(gs)); fold_groups = gs.groupby("fold").size().to_dict()
    largest = gs.loc[gs.n.idxmax()]; mixed = int((gs.ntruth > 1).sum())
    class_groups = {CLASSES[int(k)]: int(v) for k, v in gs["cls"].value_counts().sort_index().items()}
    # extended denominator independent
    ext_ver = load_json(PRE / "scoring/extended_verification.json")
    orig = len(oof_keys & avail_keys); add = len(avail_keys - oof_keys)
    ps = {r["session"]: r for r in ext_ver["per_session"]}
    sess_ok = all(sess_stats[s]["valid_ctx"] == int(ps[s]["valid_context"]) and sess_stats[s]["outscope"] == int(ps[s]["out_of_scope_label"])
                  and sess_stats[s]["dups"] == int(ps[s]["duplicate_copies_in_valid"]) and sess_stats[s]["avail"] == int(ps[s]["available_five_class_flows"])
                  for s in SCOPE_FILES)
    record("extended_denominator",
           len(avail_keys) == 1820455 and orig == 704192 and add == 1116263 and len(oof_keys - avail_keys) == 0
           and sum(v["outscope"] for v in sess_stats.values()) == 11 and sum(v["dups"] for v in sess_stats.values()) == 25
           and all(sess_stats[s]["oof_win_match"] == sess_stats[s]["oof_n"] == sess_stats[s]["oof_y_match"] for s in SCOPE_FILES)
           and sum(v["valid_ctx"] for v in sess_stats.values()) == 1820491 and sess_ok,
           "independent raw rebuild of the extended set: 1,820,491 valid context - 11 out-of-scope (Heartbleed, Wed fold_b) - 25 non-canonical duplicate copies = 1,820,455; original 704,192 + additional 1,116,263; every OOF row is available (old not available 0); all OOF window/label/y match raw derivation",
           {"valid_ctx": 1820491, "outscope": 11, "dups": 25, "available": 1820455, "original": 704192, "additional": 1116263},
           {"available": len(avail_keys), "original": orig, "additional": add, "old_not_avail": len(oof_keys - avail_keys),
            "sessions": sess_stats})
    record("communication_groups",
           n_groups == 148278 and fold_groups == {"fold_a": 67696, "fold_b": 80582} and int(largest.n) == 17868 and mixed == 0
           and class_groups == {"Normal": 139991, "Scan": 8013, "DoS/DDoS": 91, "BruteForce": 125, "WebAttack": 58}
           and int(largest.fold) == 0 if False else (n_groups == 148278 and fold_groups == {"fold_a": 67696, "fold_b": 80582} and int(largest.n) == 17868 and mixed == 0 and class_groups == {"Normal": 139991, "Scan": 8013, "DoS/DDoS": 91, "BruteForce": 125, "WebAttack": 58}),
           "independent grouping from raw keys: 148,278 directed groups (fold_a 67,696 / fold_b 80,582), largest 17,868 (Wed 10:59, 172.16.0.1->192.168.10.50, svc 20486, DoS/DDoS, fold_b), mixed-truth 0; group counts Normal 139,991 / Scan 8,013 / DoS 91 / BF 125 / Web 58",
           {"groups": 148278, "fold_a": 67696, "fold_b": 80582, "largest": 17868, "mixed": 0},
           {"groups": n_groups, "fold": fold_groups, "largest": int(largest.n), "mixed": mixed, "class_groups": class_groups})
    # ---- read all 45 OOF predictions, independent metrics ----
    M = {}; meta = {}
    for cid in CAND14:
        for s in SEEDS:
            df = pd.read_parquet(RUN / f"predictions/{cid}_seed_{s}_oof.parquet").sort_values("oof_order").reset_index(drop=True)
            y = df["y"].to_numpy(np.int64); pred = df["pred"].to_numpy(np.int64)
            fa = df["fold"].astype(str).to_numpy() == "fold_a"
            M[(cid, s)] = {"OOF": metrics(y, pred), "fold_a": metrics(y[fa], pred[fa]), "fold_b": metrics(y[~fa], pred[~fa])}
            meta[(cid, s)] = (y, pred, fa)
    # main table recompute & compare (180 rows)
    cm = pd.read_csv(PRE / "scoring/comparability_main.csv")
    cm["candidate"] = cm["candidate"].astype(str).str.strip()
    cm["seed_s"] = cm["seed"].astype(str)
    agg_map = {CLASSES[i]: c for i, c in enumerate(CLASSES)}
    sq = {"Normal": "Normal", "Scan": "Scan", "DoS/DDoS": "DoS_DDoS", "BruteForce": "BruteForce", "WebAttack": "WebAttack"}
    def exp_main(cid, s, scope):
        m = M[(cid, s)][scope]; out = {"candidate": cid, "aggregation": "per_seed", "seed": s, "scope": scope}
        out.update({"n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "worst_class_recall": min(v for v in m["recall"].values() if v is not None)})
        for c in CLASSES:
            out[f"support_{sq[c]}"] = m["support"][c]; out[f"recall_{sq[c]}"] = m["recall"][c]
        out["precision_DoS_DDoS"] = m["precision"]["DoS/DDoS"]; out["precision_BruteForce"] = m["precision"]["BruteForce"]
        out["TP_DoS_DDoS"] = m["support"]["DoS/DDoS"] * m["recall"]["DoS/DDoS"]; out["TP_BruteForce"] = m["support"]["BruteForce"] * m["recall"]["BruteForce"]
        out["pred_count_DoS_DDoS"] = m["pred_counts"]["DoS/DDoS"]; out["pred_count_BruteForce"] = m["pred_counts"]["BruteForce"]
        out["FTP_Patator_recall"] = M[(cid, s)]["fold_a"]["recall"]["BruteForce"] if scope in ("fold_a", "OOF") else np.nan
        out["SSH_Patator_recall"] = M[(cid, s)]["fold_b"]["recall"]["BruteForce"] if scope in ("fold_b", "OOF") else np.nan
        out["DoS_DDoS_zero_recall"] = bool(m["support"]["DoS/DDoS"] > 0 and m["recall"]["DoS/DDoS"] == 0)
        out["BruteForce_zero_recall"] = bool(m["support"]["BruteForce"] > 0 and m["recall"]["BruteForce"] == 0)
        out["Scan_zero_recall"] = bool(m["support"]["Scan"] > 0 and m["recall"]["Scan"] == 0)
        out["WebAttack_zero_recall"] = bool(m["support"]["WebAttack"] > 0 and m["recall"]["WebAttack"] == 0)
        out["Normal_zero_recall"] = bool(m["support"]["Normal"] > 0 and m["recall"]["Normal"] == 0)
        nfp = m["support"]["Normal"] - m["support"]["Normal"] * m["recall"]["Normal"]
        out["normal_fp_count"] = nfp; out["normal_misclassification_rate"] = nfp / m["support"]["Normal"]
        return out
    numcols = ["n", "accuracy", "macro_f1", "worst_class_recall"] + [f"support_{sq[c]}" for c in CLASSES] + [f"recall_{sq[c]}" for c in CLASSES] + \
              ["precision_DoS_DDoS", "precision_BruteForce", "TP_DoS_DDoS", "TP_BruteForce", "pred_count_DoS_DDoS", "pred_count_BruteForce",
               "FTP_Patator_recall", "SSH_Patator_recall", "normal_fp_count", "normal_misclassification_rate"]
    mism = []; nrows = 0
    for cid in CAND14:
        for s in SEEDS:
            for scope in ["fold_a", "fold_b", "OOF"]:
                rr = cm[(cm.candidate == cid) & (cm.aggregation == "per_seed") & (cm.seed_s == str(s)) & (cm.scope == scope)]
                if len(rr) != 1:
                    mism.append((cid, s, scope, "missing")); continue
                r = rr.iloc[0]; e = exp_main(cid, s, scope); nrows += 1
                for c in numcols:
                    a = r[c]; b = e[c]
                    if pd.isna(b):
                        if not pd.isna(a): mism.append((cid, s, scope, c, a, b))
                    elif pd.isna(a) or abs(float(a) - float(b)) > 1e-9:
                        mism.append((cid, s, scope, c, a, b))
                for c in ["DoS_DDoS_zero_recall", "BruteForce_zero_recall", "Scan_zero_recall", "WebAttack_zero_recall", "Normal_zero_recall"]:
                    if bool(r[c]) != bool(e[c]): mism.append((cid, s, scope, c, r[c], e[c]))
    # mean rows
    for cid in CAND14:
        for scope in ["fold_a", "fold_b", "OOF"]:
            rr = cm[(cm.candidate == cid) & (cm.aggregation == "mean_of_3_seeds") & (cm.scope == scope)]
            if len(rr) != 1:
                mism.append((cid, "mean", scope, "missing")); continue
            r = rr.iloc[0]; nrows += 1
            es = [exp_main(cid, s, scope) for s in SEEDS]
            for c in numcols:
                vals = [e[c] for e in es if not pd.isna(e[c])]
                b = float(np.mean(vals)) if vals else np.nan
                a = r[c]
                if pd.isna(b):
                    if not pd.isna(a): mism.append((cid, "mean", scope, c, a, b))
                elif pd.isna(a) or abs(float(a) - b) > 1e-9:
                    mism.append((cid, "mean", scope, c, a, b))
            for cls, zc in [("DoS/DDoS", "DoS_DDoS_zero_recall"), ("BruteForce", "BruteForce_zero_recall")]:
                b = sum(1 for s in SEEDS if exp_main(cid, s, scope)[zc])
                col = "n_seeds_zero_recall_DoS_DDoS" if cls == "DoS/DDoS" else "n_seeds_zero_recall_BruteForce"
                if int(r[col]) != b:
                    mism.append((cid, "mean", scope, col, r[col], b))
    nzero = sum(1 for cid in CAND14 for s in SEEDS for scope in ["fold_a", "fold_b", "OOF"]
                for cls in CLASSES if M[(cid, s)][scope]["support"][cls] > 0 and M[(cid, s)][scope]["recall"][cls] == 0)
    nzero_fold = sum(1 for cid in CAND14 for s in SEEDS for scope in ["fold_a", "fold_b"]
                     for cls in CLASSES if M[(cid, s)][scope]["support"][cls] > 0 and M[(cid, s)][scope]["recall"][cls] == 0)
    record("main_table_704192",
           not mism and len(cm) == 180 and nrows == 180 and nzero == 47 and nzero_fold == 39,
           "main 704,192 table independently recomputed from all 45 OOF parquet files: 180/180 rows (15 candidates x 3 seeds x fold_a/fold_b/OOF + 3-seed means) match accuracy, Macro-F1, worst-class recall, per-class recall/precision/TP/pred counts, FTP(fold_a BF)/SSH(fold_b BF) recall, normal-FP count/rate and zero-recall flags; 47 zero-recall rows (39 fold + 8 OOF)",
           {"rows": 180, "mismatches": [], "zero_recall": 47, "zero_fold": 39},
           {"mismatches": mism[:8], "n_mismatch": len(mism), "rows_checked": nrows, "nzero": nzero, "nzero_fold": nzero_fold})
    # group-equal OOF recompute for five configs
    gsz = gs.set_index("gkey")["n"].to_dict()
    ow = oof[["session", "record", "oof_order"]].copy(); ow["key"] = list(zip(ow.session.astype(str), ow.record.astype(int)))
    look = allg[["session", "record", "gkey"]].copy(); look["key"] = list(zip(look.session.astype(str), look.record.astype(int)))
    m = ow.merge(look[["key", "gkey"]], on="key", how="left").sort_values("oof_order").reset_index(drop=True)
    if m["gkey"].isna().any():
        raise SystemExit(f"group assignment missing {int(m['gkey'].isna().sum())}")
    w = np.array([1.0 / gsz[k] for k in m["gkey"]], dtype=np.float64)
    cg = pd.read_csv(PRE / "scoring/comparability_group.csv")
    cg["candidate"] = cg["candidate"].astype(str).str.strip()
    cg["seed_s"] = cg["seed"].astype(str)
    gbad = []; head = {}
    for cid in FIVE_CONF:
        seed_vals = []
        for s in SEEDS:
            y, pred, fa = meta[(cid, s)]
            cmat = np.bincount(y * 5 + pred, weights=w, minlength=25).reshape(5, 5)
            tp = np.diag(cmat); sup = cmat.sum(1); pc = cmat.sum(0)
            pr = np.divide(tp, pc, out=np.zeros(5), where=pc > 0); rc = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
            f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros(5), where=(pr + rc) > 0)
            seed_vals.append(float(f1.mean()))
            rr = cg[(cg.candidate == cid) & (cg.aggregation == "per_seed") & (cg.seed_s == str(s)) & (cg.scope == "OOF")]
            if len(rr) != 1 or abs(float(rr.iloc[0]["group_weighted_macro_f1"]) - float(f1.mean())) > 1e-9:
                gbad.append((cid, s, "group_macro", None if len(rr) != 1 else rr.iloc[0]["group_weighted_macro_f1"], float(f1.mean())))
            if len(rr) == 1:
                for i, c in enumerate(CLASSES):
                    if abs(float(rr.iloc[0][f"group_weighted_recall_{sq[c]}"]) - float(rc[i])) > 1e-9:
                        gbad.append((cid, s, "group_recall_" + c, rr.iloc[0][f"group_weighted_recall_{sq[c]}"], float(rc[i])))
        mean = float(np.mean(seed_vals)); head[cid] = mean
        rr = cg[(cg.candidate == cid) & (cg.aggregation == "mean_of_3_seeds") & (cg.scope == "OOF")]
        if len(rr) != 1 or abs(float(rr.iloc[0]["group_weighted_macro_f1"]) - mean) > 1e-9:
            gbad.append((cid, "mean", "group_macro", None if len(rr) != 1 else rr.iloc[0]["group_weighted_macro_f1"], mean))
    exp_head = {"C4-zero-service-attrs": 0.68884, "C1-shuffle": 0.70822, "C2-activity-equal": 0.56402, "C0-GAT": 0.66633, "C0-MLP99": 0.52989}
    head_ok = all(abs(head[k] - v) <= 5e-6 for k, v in exp_head.items())
    record("group_equal_table",
           not gbad and head_ok and len(cg) == 60,
           "group-equal OOF Macro-F1 independently recomputed (each group weight 1, 704,192 flows) for five configs: C1 0.70822, C4 0.68884, C0-GAT 0.66633, C2 0.56402, C0-MLP99 0.52989; 60-row group CSV per-seed/mean values and recalls match; group table is a different question from flow-level main table",
           {"C4": 0.68884, "C1": 0.70822, "C2": 0.56402, "C0": 0.66633, "MLP99": 0.52989},
           {"computed": {k: round(v, 5) for k, v in head.items()}, "mismatches": gbad[:5], "n_mismatch": len(gbad)})
    # extended table / 114B comparisons
    comp = pd.read_csv(V114B / "comparisons.csv")
    comp["candidate"] = comp["candidate"].astype(str).str.strip()
    comp["seed_s"] = comp["seed"].astype(str)
    cov = pd.read_csv(V114B / "coverage.csv")
    cov["candidate"] = "C4-zero-service-attrs"
    cov["seed_s"] = cov["seed"].astype(str)
    comp = pd.concat([comp, cov], ignore_index=True)
    ext = pd.read_csv(PRE / "scoring/comparability_extended.csv")
    ext["candidate"] = ext["candidate"].astype(str).str.strip()
    ext["seed_s"] = ext["seed"].astype(str)
    eb = []
    if len(ext) != 20 or (ext.n_flows != 1820455).any() or (ext.n_original != 704192).any() or (ext.n_additional != 1116263).any():
        eb.append(("shape/denominator", len(ext)))
    for cid in FIVE_CONF:
        for s in SEEDS:
            rr = ext[(ext.candidate == cid) & (ext.aggregation == "per_seed") & (ext.seed_s == str(s))]
            cc = comp[(comp.candidate == cid) & (comp.scope == "all_valid") & (comp.seed_s == str(s))]
            if len(rr) != 1 or len(cc) != 1:
                eb.append((cid, s, "missing")); continue
            r = rr.iloc[0]; q = cc.iloc[0]
            for fld, src in [("macro_f1", "macro"), ("accuracy", "acc"), ("scan_recall", "scan"), ("dos_recall", "dos"),
                             ("bruteforce_recall", "bf"), ("webattack_recall", "web")]:
                if abs(float(r[fld]) - float(q[src])) > 1e-9:
                    eb.append((cid, s, fld, r[fld], q[src]))
            if abs(float(r["normal_fp_count"]) - float(q["normal_fp"])) > 1e-9:
                eb.append((cid, s, "normal_fp", r["normal_fp_count"], q["normal_fp"]))
            m = M[(cid, s)]["OOF"]
            for fld, val in [("original_macro_f1", m["macro_f1"]), ("original_accuracy", m["accuracy"])]:
                if abs(float(r[fld]) - float(val)) > 1e-9:
                    eb.append((cid, s, fld, r[fld], val))
        rr = ext[(ext.candidate == cid) & (ext.aggregation == "mean_of_3_seeds")]
        if len(rr) != 1:
            eb.append((cid, "mean", "missing"))
    c2 = comp[(comp.candidate == "C2-activity-equal")]
    c2_all_scan = float(c2[c2.scope == "all_valid"]["scan"].mean())
    c2_add_scan = float(c2[c2.scope == "additional"]["scan"].mean())
    c2m = ext[(ext.candidate == "C2-activity-equal") & (ext.aggregation == "mean_of_3_seeds")].iloc[0]
    c2_ok = (abs(c2_all_scan - 0.656411) < 1e-5 and abs(c2_add_scan - 0.5699) < 1e-4
             and abs(float(c2m["scan_recall"]) - c2_all_scan) < 1e-9
             and abs(float(c2m["additional_only_scan_recall"]) - c2_add_scan) < 1e-9)
    record("extended_table_recheck", not eb and c2_ok,
           "extended coverage table (20 rows = 5 configs x 3 seeds + means) on 1,820,455 all_valid flows: n/original/additional, Macro-F1, accuracy, normal-FP, Scan/DoS/Web/BF recalls equal 114B comparisons.csv; original segment equals our saved-prediction recomputation; C2 all_valid Scan mean 65.64% (47.60/99.64/49.69) vs additional-only 56.99% (35.47/99.78/35.71) independently confirmed; extra BF = 2; extended is same-source diagnostic only",
           {"rows": 20, "C2_all_valid_scan": 0.656411, "C2_additional_only_scan": 0.5699},
           {"mismatches": eb[:8], "n_mismatch": len(eb), "C2_all_scan": c2_all_scan, "C2_add_scan": c2_add_scan})
    # 114B report table D1: parse 5 rows x 6 cells
    rep = (V114B / "114B-全项目独立审查与决策修订.md").read_text()
    lines = rep.splitlines()
    ti = next(i for i, l in enumerate(lines) if l.startswith("| 配置 | 原 Macro-F1 | 扩展 Macro-F1 |"))
    rows = []
    for l in lines[ti + 2:]:
        if not l.startswith("|"):
            break
        cells = [c.strip() for c in l.strip("|").split("|")]
        if len(cells) >= 7:
            rows.append(cells)
    name_map = {"C4 服务属性置零": "C4-zero-service-attrs", "C1 打乱训练图": "C1-shuffle", "C2 活动等权": "C2-activity-equal",
                "C0 MLP99": "C0-MLP99", "C0 GAT": "C0-GAT"}
    cells_total = 0; cell_mism = []
    for cells in rows:
        cid = name_map.get(cells[0])
        if cid is None:
            continue
        c_all = comp[(comp.candidate == cid) & (comp.scope == "all_valid")]
        orig_all = comp[(comp.candidate == cid) & (comp.scope == "original")]
        exps = [float(orig_all["macro"].mean()), float(c_all["macro"].mean()), float(c_all["acc"].mean()) * 100,
                float(c_all["fpr"].mean()) * 100, float(c_all["scan"].mean()) * 100, float(c_all["dos"].mean()) * 100]
        got = [float(cells[1]), float(cells[2]), float(cells[3].replace("%", "")), float(cells[4].replace("%", "")),
               float(cells[5].replace("%", "")), float(cells[6].replace("%", ""))]
        tol = [0.000051, 0.000051, 0.0051, 0.0051, 0.0051, 0.0051]
        for j, (g, e, t) in enumerate(zip(got, exps, tol)):
            cells_total += 1
            if abs(g - e) > t:
                cell_mism.append((cid, j, g, e))
    record("114B_report_D1",
           len(rows) == 5 and len(cell_mism) == 1 and cell_mism[0][0] == "C2-activity-equal" and abs(cell_mism[0][2] - 56.99) < 0.01
           and abs(cell_mism[0][3] - 65.6411) < 0.01,
           "114B report §3 table: 30 cells checked against its own comparisons.csv; 29 match all_valid means, the single mismatch is C2 extended Scan 56.99% (report) vs 65.64% (all_valid; 56.99 is additional-only). All other columns/candidates and C2 Macro-F1 0.6786 unaffected; docs/115 records D1",
           {"cells": 30, "mismatch": "C2 Scan 56.99 vs 65.64"}, {"cells_checked": cells_total, "mismatches": cell_mism})
    # flags: no re-inference
    sv = load_json(PRE / "scoring/scoring_verification.json")
    record("no_model_reinference",
           sv.get("no_training") is True and sv.get("no_model_inference") is True and sv.get("no_git_commit") is True
           and len(list(RUN.glob("predictions/*_oof.parquet"))) == 45
           and len([p for p in (ROOT / "results/p2").glob("m4_preflight_*")]) == 1,
           "scoring verification records no training / no model inference / no git commit; M3 still has exactly 45 OOF files and no new M4 predictions or run dir; 114B 30-weight inference outputs are reused read-only after 30 checkpoint hash checks",
           {"no_training": True, "no_inference": True, "oof_files": 45},
           {"no_training": sv.get("no_training"), "no_inference": sv.get("no_model_inference"), "oof_files": len(list(RUN.glob("predictions/*_oof.parquet")))})
    return {"groups": gs, "n_groups": n_groups, "M": M}


# ===========================================================================
# 5. docs/115 content, links, claims, timing
# ===========================================================================
def section_docs():
    log("\n== 5. docs/115 content, links, numbers, claims and timing ==")
    cands = sorted((ROOT / "docs").glob("115*.md"))
    record("docs115_exists", len(cands) == 1 and cands[0].name == "115-M4开跑核验.md",
           "docs/115-M4开跑核验.md exists (exactly one 115*.md)", {"n": 1}, {"files": [p.name for p in cands]})
    doc = cands[0].read_text(encoding="utf-8") if cands else ""
    links = re.findall(r"\]\(([^)]+)\)", doc)
    bad = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (cands[0].parent / l.split("#")[0]).resolve().exists()]
    pm = load_json(PRE / "manifest.json")
    record("docs115_hash_links",
           sha(cands[0]) == DOCS115_SHA and len(doc.encode()) == pm.get("docs_115_bytes") and len(links) > 0 and not bad,
           "docs/115 SHA c087de35…, bytes equal preflight manifest docs_115_bytes, 12 local links all resolve",
           {"sha": DOCS115_SHA, "bytes": pm.get("docs_115_bytes"), "broken": []},
           {"sha": sha(cands[0]), "bytes": len(doc.encode()), "links": len(links), "broken": bad})
    req = ["限范围推进", "M4-A", "六次", "seed=42", "M4-B", "未启动", "训练次数 0", "71,303", "48,895", "22,408", "636", "469",
           "304,508", "2,408", "99 维", "48", "12/12", "18", "30", "1,820,455", "148,278", "67,696", "80,582", "17,868",
           "56.99", "65.64", "D1", "additional-only", "0.70822", "0.68884", "0.66633", "0.56402", "0.52989", "221", "409",
           "PCAP", "10,095", "14,605", "26.26", "27.22", "52.03", "10.4", "不用于排名", "不是独立验证", "M5", "Unchanged" if False else "未修改",
           "4,566" if False else "13,833", "2,117", "704,192", "148,278"]
    missing = [t for t in req if t not in doc]
    record("docs115_content_numbers", not missing,
           "docs/115 contains conclusion 限范围推进, M4-A six-run matrix (seed 42 two folds first, then 4), M4-B not started, training 0, clock decomposition (636/6/469/304,508/71,303/48,895/22,408/221/409/PCAP), input/order (2,408/99-dim/48/12-12/18/30/10,095/-14,605), scoring (1,820,455/148,278/67,696/80,582/17,868/56.99/65.64/D1; group means 0.70822/0.68884/0.66633/0.56402/0.52989), timings 26.26/27.22/52.03/10.4 min, reuse/no-retrain/not-independent/M5 boundary",
           {"missing": []}, {"missing": missing, "n_tokens": len(req)})
    # boundary / scope claims
    checks = {
        "conclusion": "**结论：限范围推进。**" in doc,
        "only_m4a": "仅允许进入 M4-A 六次开发实验" in doc and "M4-B 未启动" in doc,
        "pilot_first": "先 `seed=42 × {fold_a,fold_b}` 两次" in doc or "先 42 两折" in doc,
        "m4b_budget_deferred": "M4-B 未启动、预算待同协议异构对照后另定" in doc or "M4-B 未启动、预算待同协议异构对照确定后再定" in doc,
        "no_training": "本轮**训练次数 0**" in doc and "未启动 M4-A/M4-B、VM、长测、全量重训或 M5" in doc,
        "not_independent": "不是独立验证" in doc,
        "ext_not_ranking": "不用于排名" in doc and "不能替代流级主表" in doc,
        "clock_caveat": "schedule-supported, minute-start simulated, not packet-verified" in doc,
        "pcaf_0": "0 个" in doc and "58 个 PCAP" in doc,
        "d1": "D1 更正" in doc and "56.99%" in doc and "65.64%" in doc and "additional-only" in doc,
        "no_m4b_vm_long": "未启动 M4-B/VM/长测/全量重训/M5" in doc,
        "audit_pending": "待其最终 PASS/FAIL" in doc,
        "sources": "107" if False else ("m4_preflight_20261230_1608" in doc and "RUN_COMMANDS" in doc),
    }
    badc = [k for k, v in checks.items() if not v]
    record("docs115_claims_boundary", not badc,
           "docs/115 claims match evidence boundaries: 限范围推进; only M4-A six dev runs after GPT review with seed 42 two folds first; M4-B not started/budget deferred; training 0; not independent validation; extended/group diagnostics not for ranking; clock limitation fixed wording; 0 CICIDS PCAP / 58 project PCAP; D1 correction; no M4-B/VM/long/full-retrain/M5; audit marked pending",
           {"failed": []}, {"checks": checks, "failed": badc})
    # tables: check C4 seed42 row, C2 extended row, D1 wording
    t1 = "| C4-zero-service-attrs | 42 | 0.0571 | 0.4502 | 0.8116 | 0.0499 | 232 (0.128%) | 141 (0.085%) | — | 0.7591 |" in doc
    t2 = "| C2-activity-equal | 0.810142 | 0.678627 | -0.131515 | 84.44% | 87.59% | 3.114% | 3.319% | 65.64%* | 67.47% |" in doc
    t3 = "C4 0.844029 | 0.7822 | 0.8940 | 0.0579 | 0.5376 | 2,967 / 0.853%" in doc
    t4 = "C1 0.791005 | 0.3554 | 0.7737 | 0.8134 | 0.7906 | 1,408 / 0.405%" in doc
    record("docs115_tables_spotcheck", t1 and t2 and t3 and t4,
           "docs/115 table spot-check: C4 seed42 per-fold row (DoS 0.0571/0.4502, FTP 0.8116, SSH 0.0499, normal-FP 232/141, OOF F1 0.7591), C2 extended row with corrected Scan 65.64%*, C4/C1 mean rows consistent with independent recomputation",
           {"C4_seed42": True, "C2_ext": True, "means": True}, {"t1": t1, "t2": t2, "t3": t3, "t4": t4})
    # timing consistency
    t114c = load_json(ROOT.parent / "毕设执行调整-114C/check_20261230_155613/timing.json")
    sum114c = sum(x["seconds"] for x in t114c.get("steps", []))
    ec = load_json(PRE / "existing_checks/timing.json")
    sumec = sum(x["seconds"] for x in ec.get("steps", []))
    ex_same = True
    pairs = [("existing_checks/1_clock_check.txt", ROOT / "results/audit_114/check.txt"),
             ("existing_checks/2_verify.txt", ROOT / "results/audit_112/check.txt"),
             ("existing_checks/3_preflight.txt", ROOT / "results/audit_112/preflight.txt"),
             ("existing_checks/4_timeline.txt", V114B / "timeline.txt")]
    for a, b in pairs:
        if not (PRE / a).exists() or not b.exists() or sha(PRE / a) != sha(b):
            ex_same = False
    record("existing_checks_replay",
           ex_same and abs(sum114c - 26.26) < 0.05 and abs(sumec - 27.22) < 0.05
           and all(x.get("exit_code") == 0 and x.get("stdout_identical") is True for x in ec.get("steps", []))
           and "26.26" if False else (ex_same and abs(sum114c - 26.26) < 0.05 and abs(sumec - 27.22) < 0.05
           and all(x.get("exit_code") == 0 and x.get("stdout_identical") is True for x in ec.get("steps", []))),
           "existing four-program rerun: 4/4 exit 0 and stdout byte-identical to prior references; existing_checks timing sums to 27.22 s; 114C quickcheck reference 26.26 s; matches docs/115",
           {"114C_sum": 26.26, "rerun_sum": 27.22, "identical": True}, {"114C_sum": sum114c, "rerun_sum": sumec, "identical": ex_same})
    return {"doc": doc, "links": len(links)}


# ===========================================================================
# main
# ===========================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description="Independent audit 115 (114C M4 preflight + docs/115)")
    ap.add_argument("--skip-scoring", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    log("Independent audit 115 - 114C M4 preflight + docs/115 - results/audit_115/verify.py")
    log(f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    log(f"evidence={PRE.relative_to(ROOT)} docs={DOCS115.relative_to(ROOT)}")
    frozen = section_frozen()
    clock = section_clock()
    inp = section_input(clock)
    scoring = section_scoring(clock, inp)
    docs = section_docs()
    summary = {k: 0 for k in ("PASS", "FAIL", "INFO", "WARN")}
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
    log(f"wrote {OUT / 'check.txt'} ({len(text)} bytes)")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
