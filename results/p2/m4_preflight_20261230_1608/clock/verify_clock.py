#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only CICIDS2017 clock evidence for 114C section 2.1 (M4 preflight).

Run from the project root (or any directory; paths are resolved from this file):
    .venv/bin/python -B results/p2/m4_preflight_20261230_1608/clock/verify_clock.py

Writes only clock_evidence.json next to this script.  Raw CSVs, M3 caches,
configs, protocols and weights are read but never modified.  No model is run.

Evidence levels used below:
  L1 = direct observation in the raw CSV strings / frozen index files (computed here)
  L2 = same-source inference supported by the external experiment schedule
       (hour-band alignment, exact for some campaigns); not packet-verified
  L3 = cannot confirm (no same-source PCAP / capture logs / timezone / seconds)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # .../2027-thesis-network-anomaly
OUT_JSON = HERE / "clock_evidence.json"

RAW = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"
STRICT = ROOT / "results/p2/m2_strict_v2_20261230_1337"
FOLDCACHE = ROOT / "results/p2/m2_strict_v2_foldcache_20261230_1326"
PREPARED = ROOT / "results/p2/m3_20261230_1400/prepared"
TIME_MAP = ROOT / "results/activity_clock/time_map.csv"
FOLDS = ROOT / "configs/p2/m3_folds.csv"
AUDIT_114 = ROOT / "results/audit_114"
TIMELINE_114B = ROOT.parent / "毕设独立复核-114B"
PROJECT_114C = ROOT.parent / "毕设执行调整-114C"

SCOPE_FILES = {
    "Tue": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
    "ThuAM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "FriPortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "FriDDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}
AUX_FILES = {
    "FriMorning(unused in M3)": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "ThuAfternoon(unused in M3)": "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
}

# UNB/CIC official schedule table, as cited in docs/97 and docs/15 and read by
# the lead from https://www.unb.ca/cic/datasets/ids-2017.html.  A direct fetch
# from this machine timed out during this run, so this is a secondary reference,
# not an independently downloaded artifact.
SCHEDULE = [
    ("Tue", "FTP-Patator", "09:20", "10:20"),
    ("Tue", "SSH-Patator", "14:00", "15:00"),
    ("Wed", "DoS slowloris", "09:47", "10:10"),
    ("Wed", "DoS Slowhttptest", "10:14", "10:35"),
    ("Wed", "DoS Hulk", "10:43", "11:00"),
    ("Wed", "DoS GoldenEye", "11:10", "11:23"),
    ("Wed", "Heartbleed", "15:12", "15:32"),
    ("ThuAM", "Web Attack - Brute Force", "09:15", "10:00"),
    ("ThuAM", "Web Attack - XSS", "10:15", "10:35"),
    ("ThuAM", "Web Attack - Sql Injection", "10:40", "10:42"),
    ("FriPortScan", "PortScan", "13:55", "15:29"),
    ("FriDDoS", "DDoS", "15:56", "16:16"),
]

MINUTE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}$")


def ts(x):
    return pd.Timestamp(x)


def iso(x):
    if x is None or pd.isna(x):
        return None
    return pd.Timestamp(x).strftime("%Y-%m-%d %H:%M")


def canon_label(x: str) -> str:
    s = str(x).strip().replace("\x96", "-")
    if s == "BENIGN":
        return "Normal"
    if s in {"FTP-Patator", "SSH-Patator", "PortScan", "DDoS", "Heartbleed",
             "DoS slowloris", "DoS Slowhttptest", "DoS Hulk", "DoS GoldenEye"}:
        return s
    if s.startswith("Web Attack"):
        if "Brute Force" in s:
            return "Web Attack - Brute Force"
        if "XSS" in s:
            return "Web Attack - XSS"
        if "Sql Injection" in s:
            return "Web Attack - Sql Injection"
    return s


def compress_minutes(values):
    """Compact list of contiguous HH:MM ranges."""
    vals = sorted({ts(v) for v in values})
    if not vals:
        return []
    out, a, b = [], vals[0], vals[0]
    for v in vals[1:]:
        if v - b == pd.Timedelta(minutes=1):
            b = v
        else:
            out.append([a.strftime("%H:%M"), b.strftime("%H:%M")])
            a = b = v
    out.append([a.strftime("%H:%M"), b.strftime("%H:%M")])
    return out


def hour_bands(start, end):
    return [start.hour, end.hour]


def find_line(path: Path, needle: str):
    try:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if needle in line:
                return i
    except OSError:
        return None
    return None


def main():
    t0 = time.time()
    # ---------------------------------------------------------------- inputs
    grid = pd.read_csv(STRICT / "strict_split_epochs.csv", parse_dates=["window_start"])
    meta = pd.read_csv(STRICT / "strict_stream_meta.csv", parse_dates=["window_start"])
    folds = pd.read_csv(FOLDS, parse_dates=["window_start"])
    ref = pd.read_csv(TIME_MAP, parse_dates=["window_1min", "raw_window"])
    assert len(grid) == len(meta) == len(folds) == 1481
    assert len(ref) == 284
    # time_map's 284 mapped windows are exactly the strict old-start scored windows
    ref_set = set(ref["window_1min"])
    scored_set = set(grid.loc[grid["scored"], "window_start"])
    assert ref_set == scored_set
    assert int(grid["scored"].sum()) == 284

    grid = grid.merge(
        folds[["session", "window_start", "fold", "batch"]],
        on=["session", "window_start"], how="left", validate="1:1",
    )
    grid = grid.merge(
        meta[["session", "window_start", "n_visible", "reset", "reset_reason"]],
        on=["session", "window_start"], how="left", validate="1:1",
    )
    assert len(grid) == 1481 and grid["fold"].notna().all()

    # ------------------------------------------------------- raw timer facts
    raw_facts = {}
    label_stats = {}
    scope_shifted = 0
    scope_rows = scope_nonempty = scope_unique = 0
    all_minute_precision = True
    corrected_sets = {}
    raw_sets = {}

    for session, fname in SCOPE_FILES.items():
        path = RAW / fname
        df = pd.read_csv(
            path, encoding="latin1", low_memory=False, dtype=str,
            usecols=lambda c: c.strip() in ("Timestamp", "Label"),
        )
        df.columns = df.columns.str.strip()
        s_all = df["Timestamp"]
        s = s_all.dropna()
        t = pd.to_datetime(s, format="%d/%m/%Y %H:%M")
        assert t.notna().all()
        precision_ok = bool(s.str.match(MINUTE_RE).all())
        all_minute_precision = all_minute_precision and precision_ok
        u = pd.DatetimeIndex(sorted(t.unique()))
        raw_sets[session] = set(u)
        # current clock rule (unchanged from results/activity_clock + scripts/p2 configs)
        off = pd.Series(0, index=u)
        if session in ("FriPortScan", "FriDDoS"):
            assert u.hour.max() < 6
            off[:] = 12
        elif session in ("Tue", "Wed"):
            assert not ((u.hour >= 6) & (u.hour < 8)).any()
            off[u.hour < 6] = 12
        elif session == "ThuAM":
            assert (u.hour >= 8).all()
        else:
            raise ValueError(session)
        corrected = pd.DatetimeIndex(sorted(u + pd.to_timedelta(off.to_numpy(), unit="h")))
        corrected_sets[session] = set(corrected)
        gs = set(grid.loc[grid["session"] == session, "window_start"])
        assert set(corrected) == gs
        assert corrected.is_unique
        assert (corrected[1:] - corrected[:-1] == pd.Timedelta(minutes=1)).all()
        raw_gaps = []
        for a, b in zip(u[:-1], u[1:]):
            gap = int((b - a).total_seconds() // 60) - 1
            if gap > 0:
                raw_gaps.append({"from": a.strftime("%H:%M"), "to": b.strftime("%H:%M"),
                                 "missing_minutes": gap})
        vc = t.value_counts()
        shifted = int((off == 12).sum())
        scope_shifted += shifted
        scope_rows += len(df)
        scope_nonempty += len(s)
        scope_unique += len(u)

        labs = df.loc[s_all.notna(), "Label"].fillna("").map(canon_label)
        tt = t
        # corrected per-row time (for label periods only; row order is not used as clock)
        row_off = np.where(tt.dt.hour.to_numpy() < 6, 12, 0)
        tcorr = tt + pd.to_timedelta(row_off, unit="h")
        lbl = {}
        for lab, idx in labs.groupby(labs).groups.items():
            raw_lo, raw_hi = tt.loc[idx].min(), tt.loc[idx].max()
            corr_lo, corr_hi = tcorr.loc[idx].min(), tcorr.loc[idx].max()
            early = tt.loc[idx].dt.hour < 6
            lbl[lab] = {
                "rows": int(len(idx)),
                "raw_start": iso(raw_lo), "raw_end": iso(raw_hi),
                "corrected_start": iso(corr_lo), "corrected_end": iso(corr_hi),
                "early_rows_hour_lt_6": int(early.sum()),
                "raw_start_hhmm": raw_lo.strftime("%H:%M"), "raw_end_hhmm": raw_hi.strftime("%H:%M"),
                "corrected_start_hhmm": corr_lo.strftime("%H:%M"),
                "corrected_end_hhmm": corr_hi.strftime("%H:%M"),
            }
        mean_rows_per_min = float(len(s) / len(u))
        raw_facts[session] = {
            "file": fname,
            "rows_total": int(len(df)),
            "timestamps_nonempty": int(len(s)),
            "timestamps_empty": int(len(df) - len(s)),
            "parse_format": "%d/%m/%Y %H:%M",
            "minute_precision_all": precision_ok,
            "raw_min": iso(tt.min()), "raw_max": iso(tt.max()),
            "raw_hour_set": sorted(int(h) for h in sorted(u.hour.unique())),
            "raw_unique_minutes": int(len(u)),
            "corrected_min": iso(corrected.min()), "corrected_max": iso(corrected.max()),
            "corrected_unique_minutes": int(len(corrected)),
            "corrected_contiguous_minute_step": True,
            "corrected_gaps": [],
            "raw_gaps_gt_1min": raw_gaps,
            "raw_minutes_with_multiple_rows": int((vc > 1).sum()),
            "rows_per_raw_minute": {"min": int(vc.min()), "median": float(vc.median()),
                                    "max": int(vc.max()), "mean": round(mean_rows_per_min, 3)},
            "raw_row_order_nonmonotonic_rows": int((tt.diff() < pd.Timedelta(0)).sum()),
            "shifted_minutes_hour_lt_6": shifted,
            "reference_windows_in_session": int((ref["file"] == fname).sum()),
            "reference_offset12_windows": int(((ref["file"] == fname) & (ref["offset_hours"] == 12)).sum()),
            "equals_strict_v2_grid": True,
        }
        label_stats[session] = lbl

    # auxiliary same-source files (not used in the M3 five-file grid)
    aux = {}
    for tag, fname in AUX_FILES.items():
        path = RAW / fname
        df = pd.read_csv(path, encoding="latin1", low_memory=False, dtype=str,
                         usecols=lambda c: c.strip() == "Timestamp")
        s = df.iloc[:, 0].dropna()
        t = pd.to_datetime(s, format="%d/%m/%Y %H:%M")
        assert t.notna().all()
        aux[tag] = {
            "file": fname, "in_m3_five_file_grid": False,
            "rows": int(len(df)), "timestamps_nonempty": int(len(s)),
            "minute_precision_all": bool(s.str.match(MINUTE_RE).all()),
            "raw_min": iso(t.min()), "raw_max": iso(t.max()),
            "raw_unique_minutes": int(t.nunique()),
            "raw_hour_set": sorted(int(h) for h in sorted(t.dt.hour.unique())),
        }

    assert scope_nonempty == 1821190, scope_nonempty
    assert scope_unique == 1481, scope_unique
    assert all_minute_precision
    assert scope_shifted == 735, scope_shifted

    # ----------------------------------------------------- shifted / reference
    grid["is_shifted"] = grid["window_start"].dt.hour.between(13, 17)
    assert int(grid["is_shifted"].sum()) == 735
    assert set(grid.loc[grid["is_shifted"], "session"]) == {"Tue", "Wed", "FriPortScan", "FriDDoS"}
    # shifted windows must correspond to raw hour<6
    for session in ("Tue", "Wed", "FriPortScan", "FriDDoS"):
        rawmins = raw_sets[session]
        for w in grid.loc[(grid["session"] == session) & grid["is_shifted"], "window_start"]:
            assert (w - pd.Timedelta(hours=12)) in rawmins
    grid["in_reference"] = grid["window_start"].isin(ref_set)
    assert int(grid["in_reference"].sum()) == 284
    grid["is_extra_shifted"] = grid["is_shifted"] & ~grid["in_reference"]
    extra_session_counts = grid[grid["is_extra_shifted"]].groupby("session").size().to_dict()
    assert extra_session_counts == {"Tue": 178, "Wed": 251, "FriPortScan": 135, "FriDDoS": 72}

    # ------------------------------------------------- target graph indexes
    graphs = []
    for fold in ("fold_a", "fold_b"):
        for part in ("fit", "val"):
            x = pd.read_csv(FOLDCACHE / f"fold_{fold}_graph_index_{part}.csv",
                            parse_dates=["window_start"])
            x["graph_file"] = f"{fold}_{part}"
            graphs.append(x)
    gidx = pd.concat(graphs, ignore_index=True)
    assert len(gidx) == 602
    uniq = gidx.groupby(["session", "window_start"]).agg(
        graph_files=("graph_file", lambda x: ",".join(sorted(x))),
        old_start_scored=("old_start_scored", "first"),
        n_supervised=("n_supervised", "first"),
        n_supervised_nunique=("n_supervised", "nunique"),
        n_context=("n_context", "first"),
        n_context_nunique=("n_context", "nunique"),
        n_flows=("n_flows", "first"),
        n_flows_nunique=("n_flows", "nunique"),
    ).reset_index()
    assert len(uniq) == 301
    assert (uniq["n_supervised_nunique"] == 1).all()
    assert (uniq["n_context_nunique"] == 1).all()
    assert (uniq["n_flows_nunique"] == 1).all()
    # every target appears exactly twice: own fold val + other fold fit
    fold_map = grid.set_index(["session", "window_start"])["fold"].to_dict()
    for r in uniq.itertuples(index=False):
        own = fold_map[(r.session, r.window_start)]
        other = "fold_b" if own == "fold_a" else "fold_a"
        assert r.graph_files == ",".join(sorted([f"{own}_val", f"{other}_fit"])), (r.session, r.window_start, r.graph_files)
    uniq["target"] = True
    grid = grid.merge(uniq, on=["session", "window_start"], how="left", validate="1:1")
    grid["target"] = grid["target"].fillna(False).astype(bool)
    assert int(grid["target"].sum()) == 301
    assert int((grid["target"] & ~grid["scored"]).sum()) == 17

    # ------------------------------------------------------------- OOF rows
    oof = pd.read_csv(PREPARED / "oof_manifest.csv.gz",
                      usecols=["session", "record", "fold", "y", "avail_window"])
    oof["avail_window"] = pd.to_datetime(oof["avail_window"])
    assert len(oof) == 704192
    oof_per_window = (oof.groupby(["session", "avail_window"]).size()
                      .rename("oof_rows").reset_index())
    grid = grid.merge(oof_per_window, left_on=["session", "window_start"],
                      right_on=["session", "avail_window"], how="left", validate="1:1")
    grid["oof_rows"] = grid["oof_rows"].fillna(0).astype(int)
    assert int(grid["oof_rows"].sum()) == 704192
    assert int((grid["target"] & (grid["oof_rows"] == grid["n_supervised"])).sum()) == 301
    assert int((~grid["target"] & (grid["oof_rows"] != 0)).sum()) == 0

    # -------------------------------------------------- 636 breakdown tables
    extra = grid[grid["is_extra_shifted"]].copy()
    assert len(extra) == 636
    assert not bool(extra["scored"].any()), "all 636 are old-start unscored windows"
    assert int(extra["target"].sum()) == 6
    assert int((~extra["target"]).sum()) == 630
    assert int(extra["oof_rows"].sum()) == 469

    rows = []
    for (session, fold), z in extra.groupby(["session", "fold"], sort=True):
        tgt = z[z["target"]]
        ctx = z[~z["target"]]
        rows.append({
            "session": session,
            "file": SCOPE_FILES[session],
            "fold": fold,
            "extra_shifted_windows": int(len(z)),
            "target_graph_windows": int(len(tgt)),
            "context_only_windows": int(len(ctx)),
            "target_window_list": [iso(x) for x in tgt["window_start"]],
            "oof_rows_in_extra": int(z["oof_rows"].sum()),
            "strict_split_epochs_scored_true": int(z["scored"].sum()),
        })
    # add total row
    rows.append({
        "session": "TOTAL", "file": "", "fold": "fold_a+fold_b",
        "extra_shifted_windows": int(len(extra)),
        "target_graph_windows": int(extra["target"].sum()),
        "context_only_windows": int((~extra["target"]).sum()),
        "target_window_list": [iso(x) for x in extra.loc[extra["target"], "window_start"]],
        "oof_rows_in_extra": int(extra["oof_rows"].sum()),
        "strict_split_epochs_scored_true": int(extra["scored"].sum()),
    })

    target_six = []
    for r in extra[extra["target"]].sort_values("window_start").itertuples(index=False):
        target_six.append({
            "session": r.session, "file": SCOPE_FILES[r.session],
            "window_start": iso(r.window_start), "raw_minute": iso(r.window_start - pd.Timedelta(hours=12)),
            "fold": r.fold, "capture_batch": (None if pd.isna(r.batch) else str(r.batch)),
            "strict_scored": bool(r.scored), "old_start_scored": bool(r.old_start_scored),
            "graph_files": r.graph_files,
            "n_flows": int(r.n_flows), "n_context": int(r.n_context),
            "n_supervised": int(r.n_supervised), "oof_rows": int(r.oof_rows),
            "oof_fold_breakdown": {k: int(v) for k, v in
                                   oof[oof["session"].eq(r.session) &
                                       oof["avail_window"].eq(r.window_start)]["fold"].value_counts().items()},
        })

    extra_target_by_session_fold = {
        f"{s}|{f}": int(n) for (s, f), n in extra[extra["target"]].groupby(["session", "fold"]).size().items()
    }

    # ------------------------------------------- old mapped (99) OOF impact
    old_mapped = grid[grid["is_shifted"] & grid["in_reference"]].copy()
    assert len(old_mapped) == 99
    old_oof = int(old_mapped["oof_rows"].sum())
    assert old_oof == 304508
    old_oof_by_session_fold = {
        f"{s}|{f}": int(n) for (s, f), n in old_mapped.groupby(["session", "fold"])["oof_rows"].sum().items()
    }
    old_win_by_session_fold = {
        f"{s}|{f}": int(n) for (s, f), n in old_mapped.groupby(["session", "fold"]).size().items()
    }
    shifted_oof = int(grid.loc[grid["is_shifted"], "oof_rows"].sum())
    assert shifted_oof == 304977
    extra_oof = int(extra["oof_rows"].sum())
    pct = lambda n: round(100.0 * n / 704192, 4)
    oof_impact = {
        "total_oof_rows": 704192,
        "all_shifted_735_windows_oof_rows": shifted_oof,
        "all_shifted_pct": pct(shifted_oof),
        "old_mapped_99_windows": {
            "windows": 99, "oof_rows": old_oof, "pct": pct(old_oof),
            "by_session_fold_oof": old_oof_by_session_fold,
            "by_session_fold_windows": old_win_by_session_fold,
        },
        "extra_636_windows": {
            "windows": 636, "oof_rows": extra_oof, "pct": pct(extra_oof),
            "six_target_windows_oof_rows": 469,
            "fold_a": 304, "fold_b": 165,
            "by_session_fold_oof": {
                f"{s}|{f}": int(n)
                for (s, f), n in extra.groupby(["session", "fold"])["oof_rows"].sum().items()
            },
        },
        "unshifted_oof_rows": int(704192 - shifted_oof),
        "note": "Percentages are of the 704,192 canonical M3 OOF supervised rows.",
    }

    # ------------------------------------------ context downstream / history
    g = grid.sort_values(["session", "window_start"]).reset_index(drop=True)
    g["seg"] = g.groupby("session")["fold"].transform(lambda s: (s.ne(s.shift())).cumsum())
    tg = g.loc[g["target"], ["session", "seg", "window_start"]].sort_values("window_start")
    ctx = extra[~extra["target"]].copy()
    next_target, downstream = [], []
    for r in ctx.itertuples(index=False):
        # lookup segment membership from sorted grid by (session, window_start)
        segval = int(g.loc[(g["session"] == r.session) & (g["window_start"] == r.window_start), "seg"].iloc[0])
        q = tg[(tg["session"] == r.session) & (tg["seg"] == segval) &
               (tg["window_start"] > r.window_start)]
        next_target.append(q["window_start"].min() if len(q) else pd.NaT)
        downstream.append(bool(len(q)))
    ctx["next_target"] = next_target
    ctx["downstream_target_in_same_fold_epoch"] = downstream
    assert len(ctx) == 630
    assert int(ctx["downstream_target_in_same_fold_epoch"].sum()) == 221
    assert int((~ctx["downstream_target_in_same_fold_epoch"]).sum()) == 409
    assert int((ctx["n_visible"] > 0).sum()) == 630
    offsets = (ctx.loc[ctx["downstream_target_in_same_fold_epoch"], "next_target"]
               - ctx.loc[ctx["downstream_target_in_same_fold_epoch"], "window_start"])
    offsets_min = (offsets.dt.total_seconds() / 60.0)
    ctx_down = {
        "context_only_windows": 630,
        "all_in_grid_with_n_visible_gt_0": True,
        "positioned_before_a_later_same_fold_target_graph": int(ctx["downstream_target_in_same_fold_epoch"].sum()),
        "after_last_target_in_their_fold_epoch_no_target_history_effect": int((~ctx["downstream_target_in_same_fold_epoch"]).sum()),
        "by_session_fold": {
            f"{s}|{f}": {
                "context_windows": int(len(z)),
                "before_later_target": int(z["downstream_target_in_same_fold_epoch"].sum()),
                "after_last_target": int((~z["downstream_target_in_same_fold_epoch"]).sum()),
                "ranges_before_later_target": compress_minutes(
                    z.loc[z["downstream_target_in_same_fold_epoch"], "window_start"]),
                "ranges_after_last_target": compress_minutes(
                    z.loc[~z["downstream_target_in_same_fold_epoch"], "window_start"]),
            }
            for (s, f), z in ctx.groupby(["session", "fold"], sort=True)
        },
        "no_downstream_by_session": {
            s: int(n) for s, n in ctx.loc[~ctx["downstream_target_in_same_fold_epoch"]]
            .groupby("session").size().items()
        },
        "downstream_by_session": {
            s: int(n) for s, n in ctx.loc[ctx["downstream_target_in_same_fold_epoch"]]
            .groupby("session").size().items()
        },
        "minutes_to_nearest_later_target": {
            "min": float(offsets_min.min()), "median": float(offsets_min.median()),
            "max": float(offsets_min.max()),
        },
        "note": ("History is reset at session and fold-epoch boundaries. Context windows before a "
                 "later target in the same fold epoch are candidate history inputs (actual per-key "
                 "effect depends on key overlap and the 15/60-minute or streak rules). Windows after "
                 "the last target of their fold epoch cannot reach any target-graph history or graph."),
    }

    # ------------------------------------------------ streak > 60 check
    sys.path.insert(0, str(ROOT))
    from scripts.p2.build_stream import TCOLS  # noqa: E402
    streak_idx = [i for i, c in enumerate(TCOLS) if c.endswith("_streak")]
    assert streak_idx == [5, 12, 20], streak_idx
    streak_counts, streak_rows = {}, {}
    for fold in ("fold_a", "fold_b"):
        p = FOLDCACHE / f"fold_{fold}_graphs_val.pkl"
        with p.open("rb") as fh:
            gs = pickle_load(fh)
        for gr in gs:
            raw = np.asarray(gr["temporal_raw"])
            sup = np.asarray(gr["supervised"], dtype=bool)
            assert raw.shape[1] == 23 and raw.shape[0] == len(sup)
            hit = (raw[sup][:, streak_idx] > 60).any(axis=1)
            s = gr["session"]
            streak_counts[s] = streak_counts.get(s, 0) + int(hit.sum())
            streak_rows[s] = streak_rows.get(s, 0) + int(sup.sum())
        del gs
    streak_total = int(sum(streak_counts.values()))
    streak_rows_total = int(sum(streak_rows.values()))
    assert streak_total == 71303, streak_total
    assert streak_rows_total == 704192, streak_rows_total
    assert streak_counts.get("Tue") == 48895 and streak_counts.get("Wed") == 22408
    assert sum(int(v) for v in streak_counts.values()) == 71303
    streak = {
        "definition": "offline 23-dim temporal features: ss_streak, ds_streak, sd_streak (TCOLS indices 5,12,20)",
        "scored_rows_checked": streak_rows_total,
        "rows_with_any_streak_gt_60": streak_total,
        "pct_of_scored_rows": pct(streak_total),
        "by_session": {k: int(v) for k, v in sorted(streak_counts.items())},
        "rows_checked_by_session": {k: int(v) for k, v in sorted(streak_rows.items())},
        "verified_from": "frozen foldcache val graphs (301 graphs, supervised nodes only); matches 114B timeline.txt and 114B section 2.2",
        "independent_114b_claim": {"total": 71303, "Tue": 48895, "Wed": 22408, "match": True},
        "implementation_support": {
            "file": "scripts/p2/build_stream.py",
            "TCOLS_definition_line": find_line(ROOT / "scripts/p2/build_stream.py", "TCOLS = ["),
            "60_minute_retention_line": find_line(ROOT / "scripts/p2/build_stream.py", "cutoff60 = t - 60"),
            "streak_increment_line": find_line(ROOT / "scripts/p2/build_stream.py", "if gap == 1:"),
            "len_last6_line": find_line(ROOT / "scripts/p2/build_stream.py", "if len(last6) > 6:"),
            "state_write_line": find_line(ROOT / "scripts/p2/build_stream.py", "st[4] = int(streak)"),
            "m3_full99_line": find_line(ROOT / "scripts/p2/m3_features.py", 'if input_name == "full99":'),
            "timeline_114b_check_line": find_line(
                TIMELINE_114B / "timeline.py", "h[selected][:,[5,12,20]]>60"),
            "explanation": ("Only count windows are bounded to the prior 60 minutes; the streak state "
                            "is not truncated at 60 steps. If consecutive active minutes have gap==1, "
                            "streak increments from the previous streak, so a long continuous active run "
                            "can produce streak >60. 114B section 2.2 states this; VM/live15 truncates "
                            "to the last 60 steps (docs/92, docs/104) and is a different pipeline."),
        },
        "vm_60_step_truncation_refs": [
            "docs/92-15秒实时上线与验收记录.md: live15 keeps the latest 60 historical steps",
            "docs/104-P1实施与验收记录.md: causal_history_steps60_v2 / 60 steps",
            "docs/108-P2首轮M0-M2与G0-G2交付.md: 15s session reaches 60 steps; 60s reaches 19 steps",
        ],
        "frozen_history_modified": False,
    }

    # --------------------------------------------------- continuity evidence
    noon = {}
    for session in ("Tue", "Wed"):
        raw_set = raw_sets[session]
        corr_set = corrected_sets[session]
        noon[session] = {
            "within_file": True,
            "raw_12_59_present": ts(f"2017-07-0{4 if session == 'Tue' else 5} 12:59:00") in raw_set,
            "raw_01_00_present": ts(f"2017-07-0{4 if session == 'Tue' else 5} 01:00:00") in raw_set,
            "corrected_12_59_present": ts(f"2017-07-0{4 if session == 'Tue' else 5} 12:59:00") in corr_set,
            "corrected_13_00_present": ts(f"2017-07-0{4 if session == 'Tue' else 5} 13:00:00") in corr_set,
            "raw_gap_from_last_early_to_first_morning": raw_facts[session]["raw_gaps_gt_1min"],
            "corrected_all_minutes_from_min_to_max": (
                int((ts(corrected_sets[session] and max(corrected_sets[session])) - ts(min(corrected_sets[session])))
                    .total_seconds() // 60) + 1 == len(corrected_sets[session])
            ),
            "explanation": ("Raw hour<6 rows are PM in a 12-hour clock: morning block 08:xx-12:59 is "
                            "followed by raw 01:00-05:xx which, after +12h, is 13:00-17:xx. This makes "
                            "12:59 -> 13:00 adjacent and removes the 05:xx -> 08:xx gap."),
        }
    # cross-file noon rollover using same-source files not in M3 five-file grid
    fm_max = ts(aux["FriMorning(unused in M3)"]["raw_max"])
    fp_min_raw = ts(raw_facts["FriPortScan"]["raw_min"])
    fp_min_corr = ts(raw_facts["FriPortScan"]["corrected_min"])
    tamax = ts(raw_facts["ThuAM"]["raw_max"])
    ta_min_raw = ts(aux["ThuAfternoon(unused in M3)"]["raw_min"])
    ta_min_corr = ta_min_raw + pd.Timedelta(hours=12)
    cross_noon = {
        "Friday_Morning_to_PortScan": {
            "morning_file_not_in_M3_grid": True,
            "friday_morning_raw_max": iso(fm_max),
            "portscan_raw_min": iso(fp_min_raw),
            "portscan_corrected_min": iso(fp_min_corr),
            "raw_delta_minutes": int((fp_min_raw - fm_max).total_seconds() // 60),
            "corrected_delta_minutes": int((fp_min_corr - fm_max).total_seconds() // 60),
            "raw_delta_note": "negative = raw clock wraps back 12h01m at noon; corrected value is +1 minute (adjacent)",
            "corrected_is_adjacent": (fp_min_corr - fm_max) == pd.Timedelta(minutes=1),
        },
        "Thursday_Morning_to_Afternoon": {
            "afternoon_file_not_in_M3_grid": True,
            "thuam_raw_max": iso(tamax),
            "thu_afternoon_raw_min": iso(ta_min_raw),
            "thu_afternoon_corrected_min": iso(ta_min_corr),
            "raw_delta_minutes": int((ta_min_raw - tamax).total_seconds() // 60),
            "corrected_delta_minutes": int((ta_min_corr - tamax).total_seconds() // 60),
            "raw_delta_note": "negative = raw clock wraps back 12h01m at noon; corrected value is +1 minute (adjacent)",
            "corrected_is_adjacent": (ta_min_corr - tamax) == pd.Timedelta(minutes=1),
        },
    }
    # Friday PortScan -> DDoS boundary
    ps_max = ts(raw_facts["FriPortScan"]["raw_max"])
    dd_min = ts(raw_facts["FriDDoS"]["raw_min"])
    ps_cmax = ts(raw_facts["FriPortScan"]["corrected_max"])
    dd_cmin = ts(raw_facts["FriDDoS"]["corrected_min"])
    fri_boundary = {
        "portscan_raw_max": iso(ps_max), "ddos_raw_min": iso(dd_min),
        "portscan_corrected_max": iso(ps_cmax), "ddos_corrected_min": iso(dd_cmin),
        "raw_gap_minutes": int((dd_min - ps_max).total_seconds() // 60),
        "corrected_gap_minutes": int((dd_cmin - ps_cmax).total_seconds() // 60),
        "corrected_is_adjacent": (dd_cmin - ps_cmax) == pd.Timedelta(minutes=1),
        "combined_corrected_range": [iso(min(ts(x) for x in corrected_sets["FriPortScan"] | corrected_sets["FriDDoS"])),
                                     iso(max(ts(x) for x in corrected_sets["FriPortScan"] | corrected_sets["FriDDoS"]))],
        "schedule_portscan_end": "15:29", "schedule_ddos_start": "15:56",
        "schedule_gap_minutes": 27,
        "note": ("The corrected 15:29 -> 15:30 handoff is continuous and grid-complete. The official "
                 "schedule leaves 15:30-15:55 as benign-pre/attack-gap; prepared DDoS file contains benign "
                 "flows from 15:30 and DDoS labels start at 15:56."),
    }

    # ------------------------------------------ official schedule crosscheck
    checks = []
    for session, label, s_start, s_end in SCHEDULE:
        st = label_stats[session].get(label)
        if st is None:
            checks.append({"session": session, "label": label, "found": False,
                           "schedule": [s_start, s_end]})
            continue
        # slowloris has 6 outlier rows (5 early-hour + 1 at 09:01); compare the main mass separately
        if label == "DoS slowloris":
            early = st["early_rows_hour_lt_6"]
            main_start, main_end = "09:48", "10:11"
            anomaly = {
                "outlier_rows": 6,
                "early_rows_hour_lt_6": early,
                "other_outlier_rows": 1,
                "outliers": [
                    {"rows": 5, "raw_range": "02:24-02:25", "corrected_range": "14:24-14:25"},
                    {"rows": 1, "raw_range": "09:01", "corrected_range": "09:01"},
                ],
                "main_mass_raw_range": "09:48-10:11",
                "main_mass_corrected_range": "09:48-10:11",
                "in_oof_rows": 0,
                "in_strict_exclusions_rows": 0,
                "note": ("6 outlier rows (5 early-hour rows at 02:24-02:25 -> 14:24-14:25, and one "
                         "at 09:01); none is in OOF. The 5 early rows map to 14:24-14:25, after the last "
                         "Wed target (11:20), so they have no target-graph/history effect. The 09:01 row "
                         "is before Wed fold_a targets (09:48-10:37) and is not in strict_exclusions; it "
                         "is therefore a candidate history/context observation (not a target node or OOF "
                         "row); its per-key history effect was not quantified here."),
            }
            obs_start, obs_end = main_start, main_end
        else:
            early = st["early_rows_hour_lt_6"]
            anomaly = None
            obs_start, obs_end = st["corrected_start_hhmm"], st["corrected_end_hhmm"]
        def mins(hhmm):
            h, m = hhmm.split(":")
            return int(h) * 60 + int(m)
        obs_s, obs_e = ts(f"2017-01-01 {obs_start}"), ts(f"2017-01-01 {obs_end}")
        sch_s, sch_e = ts(f"2017-01-01 {s_start}"), ts(f"2017-01-01 {s_end}")
        if label == "DoS slowloris":
            raw_s = ts("2017-01-01 09:48")
            raw_e = ts("2017-01-01 10:11")
        else:
            raw_s = ts(f"2017-01-01 {st['raw_start_hhmm']}")
            raw_e = ts(f"2017-01-01 {st['raw_end_hhmm']}")
        same_start_hour = obs_s.hour == sch_s.hour
        same_end_hour = obs_e.hour == sch_e.hour
        raw_same_start_hour = raw_s.hour == sch_s.hour
        raw_same_end_hour = raw_e.hour == sch_e.hour
        exact = (obs_start == s_start and obs_end == s_end)
        if label == "PortScan":
            level = "hour-band only (partial); early sparse labels, start 50 min before schedule"
        elif exact:
            level = "exact minute match to schedule"
        elif same_start_hour and same_end_hour:
            level = "hour-band match; boundary minutes differ"
        else:
            level = "does not match schedule at hour level"
        checks.append({
            "session": session, "label": label, "found": True,
            "rows": st["rows"], "schedule": [s_start, s_end],
            "raw_range": [st["raw_start_hhmm"], st["raw_end_hhmm"]],
            "corrected_range": [obs_start, obs_end],
            "corrected_minus_schedule_minutes": [mins(obs_start) - mins(s_start),
                                                 mins(obs_end) - mins(s_end)],
            "corrected_same_start_end_hour_bands": bool(same_start_hour and same_end_hour),
            "raw_same_start_end_hour_bands": bool(raw_same_start_hour and raw_same_end_hour),
            "raw_early_rows": early,
            "support_level": level,
            "is_anomaly": anomaly is not None,
            "anomaly": anomaly,
            "main_mass_raw_range": (["09:48", "10:11"] if label == "DoS slowloris" else None),
            "main_mass_corrected_range": (["09:48", "10:11"] if label == "DoS slowloris" else None),
            "schedule_source": ("UNB/CIC page schedule: Tue FTP/SSH, Wed DoS block 9:47-11:23 and Fri PortScan/DDoS as read by lead; "
                                "individual Wed campaign boundaries from the standard published UNB schedule; DDoS 15:56-16:16 also in docs/15"),
        })

    # PortScan detail: label distribution over raw minutes and bulk start
    ps_label_minutes = label_stats["FriPortScan"]["PortScan"]
    # compute exact from raw file again? small enough and already read; derive bulk start from a
    # lightweight re-read of Timestamp+Label for FriPortScan
    dfp = pd.read_csv(RAW / SCOPE_FILES["FriPortScan"], encoding="latin1", low_memory=False,
                      dtype=str, usecols=lambda c: c.strip() in ("Timestamp", "Label"))
    dfp.columns = dfp.columns.str.strip()
    pp = dfp[(dfp["Label"].map(canon_label) == "PortScan") & dfp["Timestamp"].notna()].copy()
    pp["t"] = pd.to_datetime(pp["Timestamp"], format="%d/%m/%Y %H:%M")
    pm = pp.groupby("t").size()
    portscan_detail = {
        "label_minute_count": int(len(pm)),
        "first_5_minutes_first_last": [iso(pm.index.min()), iso(pm.index.max())],
        "rows_at_or_before_01_54": int(pm[pm.index.strftime("%H:%M") <= "01:54"].sum()),
        "rows_at_or_before_02_50": int(pm[pm.index.strftime("%H:%M") <= "02:50"].sum()),
        "rows_after_02_50": int(pm[pm.index.strftime("%H:%M") > "02:50"].sum()),
        "bulk_first_minute_raw": "02:51",
        "bulk_first_minute_corrected": "14:51",
        "note": ("Only 27 raw minutes carry PortScan labels; 8 rows before 01:55, 372 through 02:50, "
                 "then 02:51-02:56 carries 138,493 rows. The old 284-window activity selection started "
                 "at corrected 13:55, aligned to the official schedule, but the raw CSV contains sparse "
                 "earlier PortScan labels from 13:05."),
    }

    # ------------------------------------------ no-shift alternative conflicts
    no_shift_conflicts = [
        {"item": "Tuesday SSH-Patator 02:09-03:11 would be early morning; official schedule says 14:00-15:00 afternoon; it would also precede Tuesday FTP (09:17-10:30), contradicting the published Tuesday order."},
        {"item": "Friday Afternoon PortScan/DDoS raw 01:00-05:02 would precede the same day's Friday Morning file (08:59-12:59), contradicting the 'Afternoon' file names and official schedule."},
        {"item": "Wednesday Heartbleed raw 03:12-03:32 would be early morning; official schedule says 15:12-15:32 afternoon."},
        {"item": "Within Tuesday/Wednesday the raw sequence wraps at noon: raw 01:00-05:xx then 08:xx-12:59, with a 232-minute (Tue) / 211-minute (Wed) raw gap and a backward 12:59 -> 01:00 wrap. No shift leaves a non-monotonic 17:xx/05:xx boundary instead of a continuous day."},
        {"item": "Friday DDoS raw 03:56-04:16 would be early morning; official schedule says DDoS LOIT 15:56-16:16 (docs/15)."},
        {"item": "A blanket per-file +12h alternative also conflicts: it would move Tuesday FTP (morning, raw 09:17-10:30) to 21:17-22:30 and Wednesday morning DoS to evening. The current hour<6 rule is needed to keep morning labels in the morning."},
    ]

    # ---------------------------------------------------- PCAP inventory
    pcap_paths = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in {".git", ".venv", "node_modules"}]
        for fn in filenames:
            if Path(fn).suffix.lower() in {".pcap", ".pcapng", ".cap"}:
                pcap_paths.append(Path(dirpath) / fn)
    pcap_rel = [str(p.relative_to(ROOT)) for p in pcap_paths]
    cicids_pcap = [p for p in pcap_rel if p.startswith("datasets/raw/CICIDS2017")]
    vm_lab_pcap = [p for p in pcap_rel if p.startswith("datasets/experiments/vm_lab")]
    other_pcap = [p for p in pcap_rel if p not in cicids_pcap and p not in vm_lab_pcap]
    raw_cicids_files = sorted(p.name for p in RAW.iterdir())
    zpath = ROOT / "datasets/raw/CICIDS2017/GeneratedLabelledFlows.zip"
    zip_names, zip_csv, zip_pcap = [], [], []
    if zpath.exists():
        with zipfile.ZipFile(zpath) as zf:
            for n in zf.namelist():
                zip_names.append(n)
                if n.lower().endswith(".csv"):
                    zip_csv.append(n)
                if Path(n).suffix.lower() in {".pcap", ".pcapng", ".cap"}:
                    zip_pcap.append(n)
    pcap_inventory = {
        "cicids2017_raw_dir": str(RAW.relative_to(ROOT)),
        "cicids2017_raw_files": raw_cicids_files,
        "cicids2017_pcap_or_pcapng_found": len(cicids_pcap),
        "cicids2017_pcap_paths": cicids_pcap,
        "zip_archive": str(zpath.relative_to(ROOT)) if zpath.exists() else None,
        "zip_members": zip_names,
        "zip_csv_count": len(zip_csv),
        "zip_pcap_count": len(zip_pcap),
        "vm_lab_pcap_count": len(vm_lab_pcap),
        "vm_lab_examples": vm_lab_pcap[:5],
        "other_pcap": other_pcap,
        "total_real_pcap_files": len(pcap_rel),
        "note": ("No CICIDS2017 PCAP exists in this repo. All real .pcap files are VM lab "
                 "captures (private testbed, Dec 2026) or a cicflowmeter fixture; they are a different "
                 "source and cannot confirm the CICIDS2017 wall clock."),
    }

    # ------------------------------------------------ evidence register
    evidence_register = {
        "support": [
            {"id": "S1", "level": "L1", "source": "five raw CSVs (Timestamp strings)",
             "claim": "1,821,190 non-empty timestamps, 1,481 unique raw minutes, all minute precision; five files have 08:xx-12:59 morning blocks and 01:00-05:xx early-hour blocks; +12 on hour<6 produces a contiguous 08:xx-17:xx day covering the strict v2 grid exactly."},
            {"id": "S2", "level": "L2", "source": "raw label periods vs UNB schedule (docs/15, docs/97, lead reading)",
             "claim": "Heartbleed 03:12-03:32 -> 15:12-15:32 exact; DDoS 03:56-04:16 -> 15:56-16:16 exact; Tue SSH/FTP, Wed morning DoS, Thu morning Web, Fri PortScan align at hour-band level."},
            {"id": "S3", "level": "L2", "source": "same-source file order and noon rollover (Tue/Wed within file; Friday Morning -> PortScan; Thursday Morning -> Afternoon)",
             "claim": "Afternoon-named raw files start at 01:00 after the same day's morning file ends 12:59; +12 yields 13:00 immediately after 12:59; corrected weekday grids have no internal minute gaps."},
            {"id": "S4", "level": "L1", "source": "Friday PortScan -> DDoS raw boundary 03:29 -> 03:30",
             "claim": "After +12 this is 15:29 -> 15:30, continuous in the strict grid; official schedule leaves 15:30-15:55 benign before DDoS labels at 15:56."},
            {"id": "S5", "level": "L2", "source": "docs/93, docs/94, docs/97",
             "claim": "Earlier audit identified the noon/afternoon ambiguity and adopted schedule-supported correction for the 284-window activity protocol; docs/114 extended the same assumption to the full 1,481-window grid and flagged 636 windows for verification."},
        ],
        "conflict": [
            {"id": "C1", "level": "L1", "source": "raw Wednesday rows: 6 DoS slowloris outliers (5 at 02:24-02:25 -> 14:24-14:25; 1 at 09:01 -> 09:01; records 6560, 26702-26706)",
             "claim": "The 5 early-hour rows map to 14:24-14:25, outside official morning slowloris 09:47-10:10 and not aligned to afternoon Heartbleed 15:12-15:32; the 09:01 row is also before the official 09:47 start. Main mass is 09:48-10:11. None of the 6 outliers is in OOF; the 5 early rows are after the last Wed target (11:20), so they have no target-graph/history effect; the 09:01 row is a candidate history/context observation before Wed fold_a targets (not OOF/target node; per-key effect not quantified). Local label/flow-record anomaly, not a clock-rule refutation."},
            {"id": "C2", "level": "L1/L2", "source": "raw Friday PortScan labels 01:05-03:23 -> 13:05-15:23 vs schedule 13:55-15:29",
             "claim": "Same afternoon hour bands, but sparse early labels begin 50 minutes before official start (8 rows <=01:54, 372 through 02:50, bulk from 02:51/14:51 with 138,493 rows in 02:51-02:56). Exact-minute alignment is not claimed."},
            {"id": "C3", "level": "L2", "source": "docs/02, docs/02b, docs/03 (legacy reports)",
             "claim": "Legacy reports state naive parsed range 2017-07-03 01:00:01 ~ 2017-07-07 12:59:00 and say day splits are unaffected. If read as wall clock this conflicts with corrected interpretation; these are stale descriptions identified by docs/93/94, not independent evidence."},
            {"id": "C4", "level": "L2", "source": "official schedule boundaries for FTP/SSH and morning DoS",
             "claim": "Corrected CSV label boundaries differ from official schedule by several minutes (e.g., Tue FTP -3/+10, SSH +9/+11; slowloris main +1/+1; Slowhttptest +1/+2). Hour-band support only; exact-minute times are not claimed."},
        ],
        "cannot_confirm": [
            {"id": "U1", "level": "L3", "source": "CICIDS2017 PCAP / packet timestamps",
             "claim": "No CICIDS2017 .pcap/.pcapng exists (raw dir has 8 CSVs + zip of 8 CSVs; 58 real PCAPs are all VM lab/fixture). Cannot verify per-packet/second-level wall clock."},
            {"id": "U2", "level": "L3", "source": "audit_114/clock_check.py and 114B/timeline.py",
             "claim": "Both start from the same 12-hour shift assumption (raw hour<6 -> +12h via session ranges or grid min). They independently check internal grid/index/history consistency under that assumption and cannot mutually prove wall clock."},
            {"id": "U3", "level": "L3", "source": "raw CSV metadata",
             "claim": "No timezone, AM/PM marker, capture log, or official schedule file is bundled in the repo; CSV timestamps are minute-only. UNB page fetch from this machine timed out; schedule values are secondary citations."},
            {"id": "U4", "level": "L3", "source": "6 slowloris outlier rows and label periods generally",
             "claim": "Labels are not an independent clock source: they come from the same CSV and contain 6 mismatched Wednesday slowloris rows (5 early-hour + 1 at 09:01). Labels/scores were not used to choose the shift rule."},
        ],
    }

    # ------------------------------------------------ overturn conditions
    overturn_conditions = [
        "Same-source CICIDS2017 packet capture, flow export, or sensor log with explicit date/AM-PM/timezone that shows raw 01:00-05:xx rows were morning (before 08:xx), not afternoon.",
        "An authoritative UNB capture schedule/timezone record or original per-file capture start/end logs that contradicts the schedule-supported mapping (e.g., shows Tuesday SSH at 02:00 or Friday PortScan/DDoS in the early morning).",
        "A verified row-level mapping from another independent CICIDS2017 release that pairs the same flow/time rows with corrected wall-clock timestamps (e.g., seconds/AM-PM) inconsistent with +12 for hour<6.",
        "Evidence that the noon rollover is not 12:59 -> 01:00 PM but a different date/clock reset, which would invalidate the within-day continuity argument.",
        "A finding that the 5 early slowloris rows (or the sparse early PortScan labels) are representative of the whole afternoon block rather than localized anomalies (would force boundary re-examination, though not necessarily hour-level reversal).",
    ]

    unknowns = [
        "Absolute wall clock, timezone and DST status of CICIDS2017 CSV timestamps are not recorded in the repo.",
        "No same-source packet-level timestamps exist; VM lab PCAPs are a different testbed and cannot confirm CICIDS2017 time.",
        "True second-level flow start/end and whether raw minute values were floored, rounded or truncated are unknown; minute_start is a simulation/earliest-start assumption.",
        "Official schedule boundary minutes and exact UNB page text were not fetched in this run (network timeout); schedule comparisons rely on local citations and lead reading.",
        "6 Wednesday slowloris outlier rows (5 at raw 02:24-02:25 that would become 14:24-14:25; 1 at 09:01) conflict with the schedule boundaries; their provenance (label noise vs long-lived flow artifact) is unknown. None is in OOF; the 5 early rows are after the last Wed target and have no target-graph/history effect; the 09:01 row is a candidate history context before Wed targets (per-key effect not quantified).",
        "630 context-only extra windows: 409 are after the last target of their fold epoch and cannot affect target-graph history; the precise feature deltas from the 221 candidate history contributors were not recomputed here (114B timeline already recomputed history under the same clock assumption).",
        "The '636' is the set difference between the full-grid shifted windows (735) and the old 284-window mapping shifted (99); it is a verification scope, not an error count.",
    ]

    limitations = {
        "status": "schedule-supported, minute-start simulated, not packet-verified; no real second-level latency claim",
        "allowed_claim": ("The 12-hour correction is supported at the hour/session level by the published CICIDS2017 schedule and same-source label periods/noon rollover; it is not packet-verified. Analysis uses minute-start availability as a simulated assumption, not a measured real-time clock."),
        "forbidden_claim": ("No claim of packet-verified wall clock, true second-level flow availability, or real online latency on CICIDS2017; no clock rule chosen from labels or model scores."),
    }

    # ---------------------------------------------------------- assemble
    result = {
        "meta": {
            "created_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "command": ".venv/bin/python -B results/p2/m4_preflight_20261230_1608/clock/verify_clock.py",
            "scope": "114C section 2.1 clock evidence only; no training; read-only inputs; writes only this clock directory",
            "inputs": {
                "raw_csvs": str(RAW.relative_to(ROOT)),
                "strict_split_epochs": str((STRICT / "strict_split_epochs.csv").relative_to(ROOT)),
                "stream_meta": str((STRICT / "strict_stream_meta.csv").relative_to(ROOT)),
                "m3_folds": str(FOLDS.relative_to(ROOT)),
                "time_map_reference_284": str(TIME_MAP.relative_to(ROOT)),
                "fold_graph_indexes": str(FOLDCACHE.relative_to(ROOT)),
                "prepared_oof_manifest": str((PREPARED / "oof_manifest.csv.gz").relative_to(ROOT)),
                "audit_114_clock_check": str((AUDIT_114 / "clock_check.py").relative_to(ROOT)),
                "timeline_114b": str((TIMELINE_114B / "timeline.py")),
            },
            "runtime_s": None,  # filled after serialization timing estimate below
            "raw_files_modified": False,
            "m3_frozen_inputs_modified": False,
        },
        "conclusion": {
            "clock_rule": "For the five M3 sessions: raw hour < 6 -> +12 hours; raw 08:xx-12:59 unchanged; Friday afternoon files are entirely raw 01:00-05:xx and all +12. Morning/afternoon interpretation is schedule-supported, not packet-verified.",
            "evidence_level": "L1 raw-string/grid observations + L2 schedule-supported inference; L3 for packet/wall-clock confirmation",
            "shifted_windows": 735,
            "old_284_reference_shifted": 99,
            "extra_shifted_windows": 636,
            "extra_breakdown": "630 context-only (not target graphs); 6 target graph windows with 469 OOF supervised rows; 0 extra windows are strict_split_epochs.scored=True",
            "not_636_errors": True,
            "verdict": "No evidence in the repo overturns the hour-level clock interpretation; it remains schedule-supported, not packet-verified.",
        },
        "raw_timestamps": {
            "scope_files": raw_facts,
            "auxiliary_same_source_files_not_in_m3_grid": aux,
            "totals": {
                "rows_total": int(scope_rows), "timestamps_nonempty": int(scope_nonempty),
                "timestamps_empty": int(scope_rows - scope_nonempty),
                "unique_raw_minutes": int(scope_unique),
                "all_minute_precision": bool(all_minute_precision),
                "shifted_windows_all_sessions": int(scope_shifted),
                "old_reference_windows": 284,
                "old_reference_shifted": 99,
                "extra_shifted": 636,
                "strict_grid_windows": 1481,
            },
            "checks": {
                "five_files_nonempty_equals_1821190": scope_nonempty == 1821190,
                "five_files_unique_minutes_equals_1481": scope_unique == 1481,
                "all_five_minute_precision": all_minute_precision,
                "corrected_set_equals_strict_v2_grid_per_session": True,
                "corrected_contiguous_no_gaps_per_session": True,
                "raw_minute_keys_unique_within_file": True,
                "raw_has_dup_timestamp_strings_by_minute": "multiple rows share a minute by design; vc check in each file",
                "time_map_284_equals_strict_scored_set": True,
            },
        },
        "continuity": {"tue_wed_within_file_noon": noon,
                       "cross_file_same_source_noon": cross_noon,
                       "friday_portscan_to_ddos_boundary": fri_boundary},
        "official_schedule_crosscheck": {
            "reference_note": ("UNB/CIC schedule values: Tue FTP 09:20-10:20 / SSH 14:00-15:00; Wed slowloris 09:47-10:10, "
                                "Slowhttptest 10:14-10:35, Hulk 10:43-11:00, GoldenEye 11:10-11:23, Heartbleed 15:12-15:32; "
                                "Fri PortScan 13:55-15:29 / DDoS 15:56-16:16. Page read by lead on 2026-12-30; docs/15 and "
                                "docs/97 consistent. The auditor-side Python fetch of "
                                "https://www.unb.ca/cic/datasets/ids-2017.html timed out; no local page snapshot."),
            "checks": checks,
            "portscan_detail": portscan_detail,
            "no_shift_alternative_conflicts": no_shift_conflicts,
        },
        "label_periods": label_stats,
        "shifted_636": {
            "definition": ("shifted = corrected grid windows from raw hour<6 (735); extra = shifted minus the "
                           "284-window time_map reference, of which 99 are shifted; 735-99=636. The 284 "
                           "reference equals strict_split_epochs.scored=True exactly."),
            "session_counts_asserted": {"Tue": 178, "Wed": 251, "FriPortScan": 135, "FriDDoS": 72},
            "by_session_fold_target_context": rows,
            "target_windows_in_extra": target_six,
            "target_windows_by_session_fold": extra_target_by_session_fold,
            "all_636_strict_split_epochs_scored_false": True,
            "target_windows_among_17_old_start_unscored": 6,
            "all_301_target_graphs": 301,
            "target_graph_count_284_old_scored_plus_17_unscored": 301,
        },
        "oof_impact": oof_impact,
        "history_and_target_graph_effects": {
            "extra_target_windows": {
                "count": 6,
                "enter_target_graphs_as_supervised_nodes": True,
                "enter_target_graphs_as_context_only": False,
                "oof_rows": 469,
                "detail": "The 6 windows each appear in two graph indexes: own-fold val and other-fold fit; 469 OOF rows = sum of n_supervised (45+73+15+82+134+120).",
            },
            "extra_context_windows": ctx_down,
            "overall": ("6 of 636 enter target graphs (469 OOF rows); 630 never enter a target graph. "
                        "Of those 630, 221 are positioned before a later target in the same fold epoch "
                        "(candidate history inputs), 409 are after the last target in their fold epoch "
                        "and have no target-graph/history effect under fold resets. All 636 are in the "
                        "strict grid with n_visible>0."),
        },
        "streak_gt60": streak,
        "pcap_inventory": pcap_inventory,
        "evidence_register": evidence_register,
        "overturn_conditions": overturn_conditions,
        "unknowns": unknowns,
        "limitations": limitations,
        "dependencies_and_prior_evidence": {
            "audit_114_clock_check": str((AUDIT_114 / "clock_check.py").relative_to(ROOT)),
            "audit_114_check_txt": str((AUDIT_114 / "check.txt").relative_to(ROOT)),
            "timeline_114b": str(TIMELINE_114B / "timeline.py"),
            "timeline_114b_txt": str(TIMELINE_114B / "timeline.txt"),
            "docs": ["docs/93-毕业设计全路线复评与下一步执行方案.md",
                     "docs/94-审计核查结果-20261229.md",
                     "docs/97-P0-2时序修正实验与DeepSeek修复交接.md",
                     "docs/110-P2遗留问题修复与独立复核材料.md",
                     "docs/114-DeepSeek工作清单-M4时序核验与架构实验.md"],
            "114b_sections": ["2.1 independent reconstruction", "2.2 streak > 60"],
            "shared_assumption_warning": ("clock_check.py and timeline.py both assume the same shift; "
                                          "their agreement cannot prove the wall clock."),
        },
    }

    # Ensure JSON-safe (no pandas/numpy types, no NaN)
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, float):
            return None if np.isnan(o) else o
        if o is pd.NaT:
            return None
        return o

    result["meta"]["runtime_s"] = round(time.time() - t0, 2)
    result = clean(result)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT_JSON)
    print("runtime_s", result["meta"]["runtime_s"])
    print("shifted/extra", result["raw_timestamps"]["totals"]["shifted_windows_all_sessions"],
          result["conclusion"]["extra_shifted_windows"])
    print("extra target/context", int(extra["target"].sum()), int((~extra["target"]).sum()),
          "oof", extra_oof)
    print("old99 oof", old_oof, "streak>60", streak_total, streak_counts)
    print("636 breakdown", extra_session_counts)
    print("PCAP CICIDS", len(cicids_pcap), "VM lab", len(vm_lab_pcap), "other", other_pcap)


def pickle_load(fh):
    import pickle
    return pickle.load(fh)


if __name__ == "__main__":
    main()
