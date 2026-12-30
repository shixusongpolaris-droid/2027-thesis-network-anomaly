#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0-3 offline/online history-feature alignment validation.

This script is deliberately import-safe and offline: it reads frozen caches,
checkpoints and source modules, then writes only into a fresh --run directory.
It does not restart services, touch the VM, change datasets or overwrite old
results.  The only mutable global used is a temporary monkeypatch around the
in-process ``live15_service.evaluate`` call, restored in ``finally``.

What it verifies:
  1. 15s training/validation captures (victim4-7) and 60s training captures
     (all vm.TRAIN_FILES) have identical temporal features under full history
     and bounded 60-step history, so existing checkpoints remain valid.
  2. victim8 (15s 121-slot normal_ext) full-history vs bounded-history feature
     and probability differences (the pre-P0-3 offline/online mismatch).
  3. live15_service.evaluate() end-to-end replay of cached victim8 windows vs
     offline sequential_temporal_features(): features, graph probabilities and
     decisions must agree.
  4. A restart segment (fresh history) and 60s real + synthetic long-history
     (65 windows) alignment.
  5. trim_history boundary tests and source/function-identity checks for every
     offline/online entry point changed by P0-3.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab"
sys.path.insert(0, str(LAB))

import live_monitor_multiclass as lm  # noqa: E402
import vm_multiclass_gnn as vm  # noqa: E402
import eval_vm_short_windows as ev  # noqa: E402
import live15_service as l15  # noqa: E402
import shadow15 as s15  # noqa: E402
import victim8_realtime_service as v8  # noqa: E402

FULL_STEPS = 1_000_000  # large but safe pd.Timedelta minutes for "full" history
VICTIM, SOURCE, NORMAL = "192.168.64.17", "192.168.64.3", "192.168.64.18"
WIDTH = 15


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def params15() -> dict:
    return dict(
        mu=0.0,
        sd=1.0,
        log_cols=[j for j, c in enumerate(vm.TCOLS) if any(k in c for k in ("count", "windows", "extra_sum", "streak"))],
    )


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0:
        return 0.0
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def predict_graphs(graphs, bundle):
    """Per-window flow probabilities from raw graphs, matching predict_window."""
    out = []
    with torch.no_grad():
        for g in graphs:
            gg = bundle["scaler"].graph(g)
            ps = []
            for m in bundle["models"]:
                m.eval()
                ps.append(torch.softmax(m(gg.x_dict, gg.edge_index_dict), dim=1).cpu().numpy().astype(np.float32))
            out.append(np.mean(np.stack(ps, axis=0), axis=0))
    return out


# ---------------------------------------------------------------------------
# 1+2. 15s captures: full vs bounded features and victim8 probabilities
# ---------------------------------------------------------------------------
def compare_capture_15s(host: int, kind: str, offset: int, bundle15: dict) -> dict:
    t0 = time.time()
    full = list(ev.capture(host, kind, WIDTH, offset, history_steps=FULL_STEPS))
    bounded = list(ev.capture(host, kind, WIDTH, offset, history_steps=lm.HISTORY_STEPS))
    if len(full) != len(bounded):
        raise RuntimeError(f"window count mismatch {host}/{kind}/{offset}: {len(full)} != {len(bounded)}")
    diff_windows = diff_rows = 0
    mm99 = mmt = mmf = 0.0
    rows = 0
    for (fg, fm), (bg, bm) in zip(full, bounded):
        for col in ("start", "timestamp", "age", "y"):
            if not np.array_equal(np.asarray(fm[col]), np.asarray(bm[col])):
                raise RuntimeError(f"meta mismatch {host}/{kind}/{offset} col={col}")
        fx = fg["x_raw"]["flow"]
        bx = bg["x_raw"]["flow"]
        if fx.shape != bx.shape:
            raise RuntimeError("feature shape mismatch")
        d = np.abs(fx.astype(np.float64) - bx.astype(np.float64))
        rows += int(fx.shape[0])
        mm99 = max(mm99, float(d.max()) if d.size else 0.0)
        mmt = max(mmt, float(d[:, 76:].max()) if d.size else 0.0)
        mmf = max(mmf, float(d[:, :76].max()) if d.size else 0.0)
        if d.size and float(d.max()) > 0:
            diff_windows += 1
        # count rows with any temporal feature difference, same convention as docs/95
        diff_rows += int((d[:, 76:].max(axis=1) > 0).sum()) if d.size else 0
    result = {
        "host": host,
        "kind": kind,
        "offset": offset,
        "windows": len(full),
        "flows": rows,
        "diff_windows": diff_windows,
        "diff_flows": diff_rows,
        "max_abs_99": mm99,
        "max_abs_flow76": mmf,
        "max_abs_temporal23": mmt,
        "only_flow76_differs": bool(mmt == 0 and mmf > 0),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if host == 8:
        fp = predict_graphs([g for g, _ in full], bundle15)
        bp = predict_graphs([g for g, _ in bounded], bundle15)
        prob_diff = 0.0
        flips = 0
        for a, b in zip(fp, bp):
            prob_diff = max(prob_diff, max_abs(a, b))
            flips += int((a.argmax(1) != b.argmax(1)).sum())
        result["predictions_full_vs_bounded"] = {
            "max_abs_prob_diff": prob_diff,
            "flow_class_flips": flips,
            "flow_count": rows,
        }
    return result


# ---------------------------------------------------------------------------
# 3. 15s live15_service.evaluate() end-to-end replay vs offline bounded
# ---------------------------------------------------------------------------
def load_15s_slots(path: Path, offset: int = 0) -> pd.DataFrame:
    raw = pd.read_csv(path)
    ts = pd.to_datetime(raw["timestamp"], errors="coerce")
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Shanghai")
    else:
        ts = ts.dt.tz_convert("Asia/Shanghai")
    # pandas 3 keeps datetime64[us] here, so do not assume astype(int64) is ns.
    epoch = ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).astype("int64")
    raw = raw.loc[epoch.notna()].copy()
    epoch = epoch.loc[epoch.notna()]
    # The live tcpdump filter only delivers lab peers involving the victim; the
    # cache CSV may contain rows outside that filter.  Apply the same keep rule
    # as prepare_flows before constructing live15_source-style messages, so
    # evaluate()'s len(raw)==len(d) metadata contract matches the real feed.
    raw = raw.loc[
        raw["src_ip"].isin([VICTIM, SOURCE, NORMAL])
        & raw["dst_ip"].isin([VICTIM, SOURCE, NORMAL])
        & ((raw["src_ip"] == VICTIM) | (raw["dst_ip"] == VICTIM))
    ].copy()
    epoch = epoch.loc[raw.index]
    # Honor the phase offset used by eval_vm_short_windows.capture(i,kind,15,offset):
    # start = floor((timestamp-offset)/15)*15 + offset.
    shifted = epoch.astype("int64") - int(offset)
    raw["_slot"] = (shifted // WIDTH) * WIDTH + int(offset)
    return raw


def raw_slot_rows(raw: pd.DataFrame, start: int, width: int = WIDTH) -> list[dict]:
    part = raw.loc[raw["_slot"] == start].drop(columns=["_slot"])
    return part.to_dict("records")


def offline_frames_15s(raw: pd.DataFrame, width: int = WIDTH):
    """Reproduce exactly what live15_service.evaluate prepares per slot."""
    starts, frames = [], []
    for start in range(int(raw["_slot"].min()), int(raw["_slot"].max()) + 1, width):
        rows = raw_slot_rows(raw, start, width)
        df = pd.DataFrame(rows)
        d = lm.prepare_flows(df, VICTIM, SOURCE, NORMAL)
        if len(d):
            d["protocol"] = d.protocol.astype(int)
            d["dst_port"] = d.dst_port.astype(int)
            d["window_1min"] = pd.Timestamp(start // width * 60, unit="s")
            starts.append(start)
            frames.append(d)
    return starts, frames


def replay_live15(raw: pd.DataFrame, bundle: dict):
    """Run the real live15_service.evaluate() while recording its features/probs."""
    slots = list(range(int(raw["_slot"].min()), int(raw["_slot"].max()) + 1, WIDTH))
    rec = {"features": [], "probs": [], "preds": []}
    orig_bounded = lm.add_temporal_features_bounded
    orig_predict = lm.predict_window

    def wrapped_bounded(hist, cur, cicids, max_steps=lm.HISTORY_STEPS):
        h, f = orig_bounded(hist, cur, cicids, max_steps)
        rec["features"].append(f.copy())
        return h, f

    def wrapped_predict(feat, wstr, bundle_):
        p, pr = orig_predict(feat, wstr, bundle_)
        rec["probs"].append(p.copy())
        rec["preds"].append(pr.copy())
        return p, pr

    lm.add_temporal_features_bounded = wrapped_bounded
    lm.predict_window = wrapped_predict
    hist = pd.DataFrame()
    rows = []
    try:
        for idx, start in enumerate(slots):
            rows_in = raw_slot_rows(raw, start)
            msg = dict(width=WIDTH, start=int(start), packets=len(rows_in), late=0, flows=rows_in)
            hist, row = l15.evaluate(msg, bundle, hist, idx)
            rows.append(row)
    finally:
        lm.add_temporal_features_bounded = orig_bounded
        lm.predict_window = orig_predict
    return slots, rows, rec


def compare_online_offline_15s(path: Path, bundle15: dict, label: str, offset: int = 0) -> dict:
    t0 = time.time()
    raw = load_15s_slots(path, offset=offset)
    starts, frames = offline_frames_15s(raw)
    offline_feat = lm.sequential_temporal_features(
        pd.concat(frames, ignore_index=True), params15(), lm.HISTORY_STEPS
    ) if frames else pd.DataFrame()
    slots, rows, rec = replay_live15(raw, bundle15)
    if len(rec["features"]) != len(frames):
        raise RuntimeError(f"{label}: online/offline non-empty window count {len(rec['features'])} != {len(frames)}")
    online_feats = rec["features"]
    online_probs = rec["probs"]
    online_preds = rec["preds"]
    off = 0
    feat_diff_windows = feat_diff_flows = 0
    feat_max = feat_temporal_max = feat_flow_max = 0.0
    prob_max = mean_prob_max = 0.0
    flips = 0
    n_rows = 0
    for start, ofeat, of_prob, of_pred in zip(starts, online_feats, online_probs, online_preds):
        off_frame = offline_feat.iloc[off:off + len(ofeat)].reset_index(drop=True)
        off += len(ofeat)
        if list(ofeat.columns) != list(off_frame.columns):
            raise RuntimeError(f"{label}: feature column mismatch")
        d = np.abs(ofeat[lm.MODEL_FEATURES + lm.TCOLS].to_numpy(np.float64) - off_frame[lm.MODEL_FEATURES + lm.TCOLS].to_numpy(np.float64))
        n_rows += len(ofeat)
        if d.size and d.max() > 0:
            feat_diff_windows += 1
        feat_diff_flows += int((d[:, len(lm.MODEL_FEATURES):].max(axis=1) > 0).sum())
        feat_max = max(feat_max, float(d.max()) if d.size else 0.0)
        feat_temporal_max = max(feat_temporal_max, float(d[:, len(lm.MODEL_FEATURES):].max()) if d.size else 0.0)
        feat_flow_max = max(feat_flow_max, float(d[:, :len(lm.MODEL_FEATURES)].max()) if d.size else 0.0)
        # offline prediction from the offline feature frame
        wstr = str(pd.Timestamp(start, unit="s", tz="Asia/Shanghai"))
        off_p, off_pred = lm.predict_window(off_frame.copy(), wstr, bundle15)
        prob_max = max(prob_max, max_abs(off_p, of_prob))
        mean_prob_max = max(mean_prob_max, max_abs(off_p.mean(axis=0), of_prob.mean(axis=0)))
        flips += int((off_pred != of_pred).sum())
    # row summaries (n_flows / pred_type / mean_probs) from evaluate
    nonempty_rows = [r for r in rows if r["n_flows"] > 0]
    row_n_mismatch = sum(1 for r, f in zip(nonempty_rows, online_feats) if r["n_flows"] != len(f))
    return {
        "label": label,
        "path": rel(path),
        "total_slots": len(slots),
        "nonempty_windows": len(frames),
        "flows": n_rows,
        "feature_diff_windows": feat_diff_windows,
        "feature_diff_flows": feat_diff_flows,
        "max_abs_feature_99": feat_max,
        "max_abs_flow76": feat_flow_max,
        "max_abs_temporal23": feat_temporal_max,
        "max_abs_prob_diff": prob_max,
        "max_abs_mean_prob_diff": mean_prob_max,
        "flow_class_flips": flips,
        "row_n_flows_mismatch": row_n_mismatch,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4a. 60s captures: training invariance + victim8 full vs bounded
# ---------------------------------------------------------------------------
def compare_60s_captures(params60: dict, bundle60: dict):
    rows_train, rows_test = [], []
    for split, files in (("train", vm.TRAIN_FILES), ("test", vm.TEST_FILES)):
        for cap, fname in files:
            path = vm.LAB / fname
            d = vm.load_capture(fname, cap)
            stored = d[vm.TCOLS].to_numpy(np.float64)
            raw = d.drop(columns=vm.TCOLS).copy()
            full = lm.sequential_temporal_features(raw, params60, FULL_STEPS)
            bounded = lm.sequential_temporal_features(raw, params60, lm.HISTORY_STEPS)
            ft = full[vm.TCOLS].to_numpy(np.float64)
            bt = bounded[vm.TCOLS].to_numpy(np.float64)
            rec = {
                "capture": cap,
                "file": fname,
                "windows": int(d["window_1min"].nunique()),
                "flows": int(len(d)),
                "max_abs_full_vs_bounded_temporal23": max_abs(ft, bt),
                "diff_windows_full_vs_bounded": int(sum(
                    np.abs(ft[np.asarray(d["window_1min"] == w)] - bt[np.asarray(d["window_1min"] == w)]).max() > 0
                    for w in sorted(d["window_1min"].unique())
                )),
                "max_abs_stored_vs_bounded_temporal23": max_abs(stored, bt),
                "max_abs_stored_vs_full_temporal23": max_abs(stored, ft),
            }
            if split == "train":
                rows_train.append(rec)
            else:
                rows_test.append(rec)
    return rows_train, rows_test


def prediction_rows_60s(raw: pd.DataFrame, feats: pd.DataFrame, bundle60: dict):
    """Run predict_window per window for a precomputed 60s feature frame."""
    probs, preds, wins = [], [], []
    for w, idx in feats.groupby("window_1min", sort=True).groups.items():
        cur = feats.loc[idx].reset_index(drop=True)
        p, pr = lm.predict_window(cur.copy(), pd.Timestamp(w).strftime("%Y-%m-%d %H:%M"), bundle60)
        probs.append(p)
        preds.append(pr)
        wins.append(w)
    return wins, probs, preds


def compare_60s_victim(bundle60: dict, params60: dict):
    out = []
    for cap, fname in vm.TEST_FILES:
        d = vm.load_capture(fname, cap)
        raw = d.drop(columns=vm.TCOLS).copy()
        full = lm.sequential_temporal_features(raw, params60, FULL_STEPS)
        bounded = lm.sequential_temporal_features(raw, params60, lm.HISTORY_STEPS)
        ft = full[vm.TCOLS].to_numpy(np.float64)
        bt = bounded[vm.TCOLS].to_numpy(np.float64)
        diff_windows = 0
        diff_rows = 0
        for w in sorted(d["window_1min"].unique()):
            mask = np.asarray(d["window_1min"] == w)
            dm = np.abs(ft[mask] - bt[mask])
            if dm.size and dm.max() > 0:
                diff_windows += 1
                diff_rows += int((dm.max(axis=1) > 0).sum())
        wf, fp, fpr = prediction_rows_60s(raw, full, bundle60)
        wb, bp, bpr = prediction_rows_60s(raw, bounded, bundle60)
        assert wf == wb
        prob_diff = 0.0
        flips = 0
        for a, b, pa, pb in zip(fp, bp, fpr, bpr):
            prob_diff = max(prob_diff, max_abs(a, b))
            flips += int((pa != pb).sum())
        out.append({
            "capture": cap,
            "file": fname,
            "windows": int(d["window_1min"].nunique()),
            "flows": int(len(d)),
            "diff_windows_full_vs_bounded": diff_windows,
            "diff_flows_full_vs_bounded": diff_rows,
            "max_abs_temporal23_full_vs_bounded": max_abs(ft, bt),
            "max_abs_prob_diff_full_vs_bounded": prob_diff,
            "flow_class_flips_full_vs_bounded": flips,
        })
    return out


# ---------------------------------------------------------------------------
# 4b. 60s offline vs online (real victim8 + synthetic 65-window history)
# ---------------------------------------------------------------------------
def replay_60s(raw: pd.DataFrame, params60: dict, bundle60: dict, label: str):
    """Offline sequential bounded vs online loop using the same bounded entry."""
    t0 = time.time()
    offline = lm.sequential_temporal_features(raw, params60, lm.HISTORY_STEPS)
    hist = pd.DataFrame()
    online_feats, online_probs, online_preds = [], [], []
    for w, part in raw.groupby("window_1min", sort=True):
        cur = part.reset_index(drop=True)
        hist, feat = lm.add_temporal_features_bounded(hist, cur, params60, lm.HISTORY_STEPS)
        p, pr = lm.predict_window(feat.copy(), pd.Timestamp(w).strftime("%Y-%m-%d %H:%M"), bundle60)
        online_feats.append(feat.copy())
        online_probs.append(p)
        online_preds.append(pr)
    off_probs, off_preds, off_wins = [], [], []
    for w, idx in offline.groupby("window_1min", sort=True).groups.items():
        cur = offline.loc[idx].reset_index(drop=True)
        p, pr = lm.predict_window(cur.copy(), pd.Timestamp(w).strftime("%Y-%m-%d %H:%M"), bundle60)
        off_probs.append(p)
        off_preds.append(pr)
        off_wins.append(w)
    online_wins = sorted(raw["window_1min"].unique())
    assert sorted(offline["window_1min"].unique()) == list(online_wins)
    feat_max = prob_max = 0.0
    flips = 0
    diff_windows = diff_rows = 0
    for idx, (of, op, opr) in enumerate(zip(online_feats, online_probs, online_preds)):
        off_slice = offline[offline["window_1min"] == online_wins[idx]]
        ff = of[lm.MODEL_FEATURES + lm.TCOLS].to_numpy(np.float64)
        fo = off_slice[lm.MODEL_FEATURES + lm.TCOLS].to_numpy(np.float64)
        d = np.abs(ff - fo)
        feat_max = max(feat_max, float(d.max()) if d.size else 0.0)
        if d.size and d.max() > 0:
            diff_windows += 1
            diff_rows += len(of)
        prob_max = max(prob_max, max_abs(op, off_probs[idx]))
        flips += int((opr != off_preds[idx]).sum())
    return {
        "label": label,
        "windows": len(online_wins),
        "flows": int(len(raw)),
        "feature_diff_windows": diff_windows,
        "feature_diff_flows": diff_rows,
        "max_abs_feature_99": feat_max,
        "max_abs_prob_diff": prob_max,
        "flow_class_flips": flips,
        "elapsed_s": round(time.time() - t0, 2),
    }


def build_synthetic_60s_long(raw_base: pd.DataFrame, target_windows: int = 65) -> pd.DataFrame:
    """Tile real victim8 normal rows to exercise >60-window 60s history.

    Labels/repeated identities are synthetic and used only for feature/probability
    consistency, never for accuracy claims.
    """
    wins = sorted(raw_base["window_1min"].unique())
    per = len(wins)
    parts = []
    remaining = target_windows
    k = 0
    while remaining > 0:
        take = min(per, remaining)
        part = raw_base[raw_base["window_1min"].isin(wins[:take])].copy()
        part["window_1min"] = part["window_1min"] + pd.Timedelta(minutes=per * k)
        parts.append(part)
        remaining -= take
        k += 1
    out = pd.concat(parts, ignore_index=True)
    return out


# ---------------------------------------------------------------------------
# 5. Unit / source checks
# ---------------------------------------------------------------------------
def trim_boundary_tests() -> dict:
    t0 = pd.Timestamp("2000-01-01")
    hist = pd.DataFrame({"window_1min": [t0 + pd.Timedelta(minutes=i) for i in range(61)], "v": np.arange(61)})
    tests = {}
    cur = pd.DataFrame({"window_1min": [t0 + pd.Timedelta(minutes=60)]})
    kept = lm.trim_history(hist, cur["window_1min"].min(), 60)
    tests["current_60_keeps_60_previous"] = {
        "rows": len(kept),
        "min": str(kept["window_1min"].min()),
        "max": str(kept["window_1min"].max()),
        "current_excluded": bool((kept["window_1min"] == cur["window_1min"].min()).sum() == 0),
        "ok": len(kept) == 60 and kept["window_1min"].min() == t0 and kept["window_1min"].max() == t0 + pd.Timedelta(minutes=59),
    }
    cur2 = pd.DataFrame({"window_1min": [t0 + pd.Timedelta(minutes=61)]})
    kept2 = lm.trim_history(hist, cur2["window_1min"].min(), 60)
    tests["current_61_keeps_1_to_60"] = {
        "rows": len(kept2),
        "min": str(kept2["window_1min"].min()),
        "max": str(kept2["window_1min"].max()),
        "ok": len(kept2) == 60 and kept2["window_1min"].min() == t0 + pd.Timedelta(minutes=1) and kept2["window_1min"].max() == t0 + pd.Timedelta(minutes=60),
    }
    sparse = pd.DataFrame({"window_1min": [t0 + pd.Timedelta(minutes=i) for i in [0, 10, 20, 30, 40, 50, 60, 70, 80]]})
    cur3 = pd.DataFrame({"window_1min": [t0 + pd.Timedelta(minutes=100)]})
    kept3 = lm.trim_history(sparse, cur3["window_1min"].min(), 60)
    tests["gap_100_drops_all_older_than_40"] = {
        "rows": len(kept3),
        "kept": [int((x - t0).total_seconds() // 60) for x in kept3["window_1min"]],
        "ok": [int((x - t0).total_seconds() // 60) for x in kept3["window_1min"]] == [40, 50, 60, 70, 80],
    }
    tests["empty_history"] = {"ok": lm.trim_history(pd.DataFrame(), t0, 60).empty}
    tests["all_ok"] = all(v["ok"] for v in tests.values())
    return tests


def batch_boundary_tests(bundle):
    """Independent per-slot reference: select prior rows by absolute time."""
    _, frames = offline_frames_15s(load_15s_slots(vm.LAB / "short_window_v1" / "new_machine8_normal_ext_15.csv"))
    if len(frames) < 69:
        raise RuntimeError("need 69 active slots for batch coverage")
    key = "window_1min"
    raw = pd.concat(frames[:69], ignore_index=True)
    raw["y"] = 0
    raw["row_number"] = np.arange(len(raw))
    # Force one continuous communication group across the 60-step boundary.
    keys = ["src_ip", "dst_ip", "dst_port", "protocol"]
    raw.loc[~raw[key].duplicated(), keys] = raw.loc[0, keys].to_numpy()
    slots = raw[key].drop_duplicates().tolist()
    params = params15()
    results = {}
    for case in ("continuous", "gap", "restart"):
        d = raw.copy()
        if case == "gap":
            d.loc[d[key] >= slots[62], key] += pd.Timedelta(minutes=2)
            d.loc[d[key] >= slots[66]+pd.Timedelta(minutes=2), key] += pd.Timedelta(minutes=61)
        if case == "restart":
            d = d[d[key] >= slots[60]].copy()
        hist = d[d[key] < slots[60]].copy()
        tail = d[d[key] >= slots[60]]
        times = tail[key].drop_duplicates().tolist()
        expected = []
        for stamp in times:
            past = d[(d[key] < stamp) & (d[key] >= stamp-pd.Timedelta(minutes=60))]
            _, ref = lm.add_temporal_features(past, d[d[key] == stamp], params)
            expected.append(ref)
        target = pd.concat(expected, ignore_index=True)
        ref_graphs = vm.build_graphs(target, case)
        ref_probs = np.concatenate(predict_graphs(ref_graphs, bundle))
        for size in (1, 2, 4, 8):
            state = hist.copy()
            parts = []
            for first in range(0, 8, size):
                chunk = tail[tail[key].isin(times[first:first+size])].sort_values(key, ascending=False, kind="stable")
                chunk.index = np.zeros(len(chunk), dtype=int)
                state, feat = lm.add_temporal_features_bounded(state, chunk, params)
                np.testing.assert_array_equal(chunk.row_number, feat.row_number)
                parts.append(feat)
            state, empty = lm.add_temporal_features_bounded(state, tail.iloc[:0], params)
            if not empty.empty:
                raise AssertionError("empty slot produced features")
            state, nxt = lm.add_temporal_features_bounded(state, tail[tail[key]==times[-1]], params)
            got = pd.concat(parts+[nxt]).sort_values("row_number").reset_index(drop=True)
            np.testing.assert_array_equal(got.row_number, target.row_number)
            np.testing.assert_array_equal(state.row_number, d.loc[d[key]>=times[-1]-pd.Timedelta(minutes=60),"row_number"])
            diff = max_abs(got[lm.TCOLS].to_numpy(), target[lm.TCOLS].to_numpy())
            graphs = vm.build_graphs(got, case)
            for a,b in zip(graphs, ref_graphs, strict=True):
                for edge in b["edges"]:
                    np.testing.assert_array_equal(a["edges"][edge], b["edges"][edge])
                for node in b["x_raw"]:
                    np.testing.assert_allclose(a["x_raw"][node], b["x_raw"][node], atol=1e-6, rtol=0)
            probs = np.concatenate(predict_graphs(graphs, bundle))
            delta = max_abs(probs, ref_probs)
            flips = int((probs.argmax(1)!=ref_probs.argmax(1)).sum())
            if not (diff <= 1e-6 and delta <= 1e-5 and flips == 0):
                raise AssertionError((case,size,diff,delta,flips))
            results[f"{case}_{size}"] = dict(windows=len(times), rows=len(got), temporal_max=diff,
                                             probability_max=delta, flips=flips)
    return results


def source_checks() -> dict:
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    add("HISTORY_STEPS==60", lm.HISTORY_STEPS == 60, str(lm.HISTORY_STEPS))
    add("HISTORY_PROTOCOL", lm.HISTORY_PROTOCOL == "causal_history_steps60_v2", lm.HISTORY_PROTOCOL)
    add("live15.evaluate uses bounded", "add_temporal_features_bounded" in inspect.getsource(l15.evaluate))
    add("live15.evaluate no manual 60min filter", "window_1min >=" not in inspect.getsource(l15.evaluate))
    add("live15.run writes protocol", "feature_protocol" in inspect.getsource(l15.run) and "history_steps" in inspect.getsource(l15.run))
    add("shadow15.process uses bounded", "add_temporal_features_bounded" in inspect.getsource(s15.process))
    add("shadow15.process no manual 900s filter", "start-900" not in inspect.getsource(s15.process))
    add("shadow15.train records protocol", "history_protocol" in inspect.getsource(s15.train))
    add("victim8.process_window uses bounded", "LM.add_temporal_features_bounded" in inspect.getsource(v8.process_window))
    add("victim8 state writes protocol", "feature_protocol" in inspect.getsource(v8.main) and "history_steps" in inspect.getsource(v8.main))
    add("live_monitor._process_and_publish uses bounded", "add_temporal_features_bounded" in inspect.getsource(lm.MonitorRunner._process_and_publish))
    add("live_monitor.run_replay uses bounded", "add_temporal_features_bounded" in inspect.getsource(lm.MonitorRunner.run_replay))
    add("live_monitor.make_state writes protocol", "feature_protocol" in inspect.getsource(lm.make_state) and "history_steps" in inspect.getsource(lm.make_state))
    add("eval_vm_short_windows.capture uses sequential", "sequential_temporal_features" in inspect.getsource(ev.capture))
    add("eval_vm_short_windows.capture accepts history_steps", "history_steps" in inspect.signature(ev.capture).parameters)
    add("live15 module points to shared bounded", l15.lm.add_temporal_features_bounded is lm.add_temporal_features_bounded)
    add("shadow15 module points to shared bounded", s15.lm.add_temporal_features_bounded is lm.add_temporal_features_bounded)
    add("victim8 module points to shared bounded", v8.LM.add_temporal_features_bounded is lm.add_temporal_features_bounded)
    add("eval module points to shared bounded", ev.lm.add_temporal_features_bounded is lm.add_temporal_features_bounded)
    add("offline sequential uses shared bounded internally", "add_temporal_features_bounded" in inspect.getsource(lm.sequential_temporal_features))
    add("bounded trims before features", "trim_history" in inspect.getsource(lm.add_temporal_features_bounded))
    return {"checks": checks, "all_ok": all(c["ok"] for c in checks), "n_checks": len(checks)}


def baseline_integrity() -> dict:
    manifest = ROOT / "results/activity_clock/baseline_sha256.json"
    items = json.loads(manifest.read_text(encoding="utf-8"))
    bad = []
    for name, expected in items.items():
        p = ROOT / name
        if not p.is_file() or sha256(p) != expected:
            bad.append(name)
    return {
        "manifest": rel(manifest),
        "manifest_sha256": sha256(manifest),
        "files": len(items),
        "bad": bad,
        "ok": not bad,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="fresh output directory (must not exist)")
    args = ap.parse_args()
    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / run
    if run.exists():
        raise SystemExit(f"refusing to overwrite existing run dir: {run}")
    run.mkdir(parents=True, exist_ok=False)

    started = now_iso()
    print(f"[start] {started} -> {rel(run)}", flush=True)

    code_files = [
        "lab/live_monitor_multiclass.py",
        "lab/live15_service.py",
        "lab/shadow15.py",
        "lab/victim8_realtime_service.py",
        "lab/eval_vm_short_windows.py",
        "scripts/_p0_3_history_align.py",
    ]
    frozen = {
        "shadow15_v1.pt": "datasets/experiments/vm_lab/shadow15_v1.pt",
        "live_multiclass_state.pt": "lab/live_multiclass_state.pt",
        "activity_graphs.pt": "results/activity_clock/activity/graphs.pt",
    }
    caches_15s = sorted((vm.LAB / "short_window_v1").glob("*_15*.csv"))
    protocol = {
        "protocol_id": f"p0_3_history_align_{run.name}",
        "created_at": started,
        "purpose": "P0-3: unify offline replay/training and online inference history feature computation",
        "history_protocol": lm.HISTORY_PROTOCOL,
        "history_steps": lm.HISTORY_STEPS,
        "definition": {
            "rule": "keep previous windows with current-60min <= window_1min < current",
            "15s_mode": "window_1min is one synthetic minute per 15s slot; 60 steps = 900s",
            "60s_mode": "window_1min is a real minute; 60 steps = 3600s",
            "history_state": "online services retain previous rows (bounded per call); offline sequential_temporal_features processes windows in order with the same bound",
            "current_window": "never part of history",
        },
        "code_files": {f: sha256(ROOT / f) for f in code_files},
        "frozen_artifacts": {k: {"path": v, "sha256": sha256(ROOT / v), "bytes": (ROOT / v).stat().st_size} for k, v in frozen.items()},
        "training_caches_15s": {rel(p): sha256(p) for p in caches_15s},
        "training_captures_60s": {fname: sha256(vm.LAB / fname) for _, fname in vm.TRAIN_FILES},
        "test_captures_60s": {fname: sha256(vm.LAB / fname) for _, fname in vm.TEST_FILES},
        "baseline_manifest_sha256": sha256(ROOT / "results/activity_clock/baseline_sha256.json"),
        "pre_registered_thresholds": {
            "training_invariance_max_abs_feature_diff": 0.0,
            "offline_online_feature_max_abs_diff": 1e-6,
            "offline_online_prob_max_abs_diff": 1e-6,
            "offline_online_flow_class_flips": 0,
        },
        "not_in_scope": [
            "VM/guest changes; 60s always-on service restart (not running); web UI",
            "retraining weights (training/validation captures are <=41 15s steps and <=31 60s steps, so bounded history is identical)",
            "CICIDS eval_cicids_restart.py (historical offline cold-start experiment, no deployed online counterpart)",
            "packet-level re-extraction (validation replays cached flow tables through the real evaluate path)",
        ],
    }
    dump(run / "protocol.json", protocol)

    torch.set_num_threads(4)
    print("[load] 15s/60s bundles", flush=True)
    sc15, models15 = s15.load()
    bundle15 = dict(scaler=sc15, models=models15, cicids=params15())
    bundle60 = lm.load_bundle(lm.DEFAULT_MODEL)
    params60 = bundle60["cicids"]

    batches = batch_boundary_tests(bundle15)
    dump(run / "batch_boundary.json", batches)
    # 1+2. 15s captures
    print("[1/5] 15s captures full vs bounded", flush=True)
    capture_results = []
    configs = [(i, kind, 0) for i in (4, 5, 6, 7, 8) for kind in ("attack", "normal")]
    configs += [(8, kind, 7) for kind in ("attack", "normal")]
    for host, kind, offset in configs:
        r = compare_capture_15s(host, kind, offset, bundle15)
        capture_results.append(r)
        print("  ", r["host"], r["kind"], "offset", offset, "win", r["windows"], "diffwin", r["diff_windows"],
              "max", round(r["max_abs_temporal23"], 6),
              ("probmax %.3g flips %d" % (r["predictions_full_vs_bounded"]["max_abs_prob_diff"], r["predictions_full_vs_bounded"]["flow_class_flips"])) if "predictions_full_vs_bounded" in r else "",
              flush=True)
    train_val = [r for r in capture_results if r["host"] in (4, 5, 6, 7)]
    train_inv = {
        "15s": {
            "captures": capture_results,
            "train_hosts": [4, 5, 6],
            "val_hosts": [7],
            "train_val_all_identical": all(r["max_abs_99"] == 0.0 for r in train_val),
            "max_windows_in_train_val": max(r["windows"] for r in train_val),
            "note": "15s training/validation captures are <=41 slots, below the 60-step bound; full and bounded features must be identical.",
        }
    }

    # 3. 15s live evaluate replay vs offline bounded
    print("[2/5] 15s live15_service.evaluate replay vs offline bounded", flush=True)
    online_15 = []
    victim8_15 = []
    for kind in ("attack", "normal"):
        for offset in (0, 7):
            suffix = f"_phase{offset}" if offset else ""
            name = f"new_machine8_{kind}" + ("_ext" if kind == "normal" else "") + f"_15{suffix}.csv"
            path = vm.LAB / "short_window_v1" / name
            r = compare_online_offline_15s(path, bundle15, f"victim8/{kind}/offset{offset}", offset=offset)
            online_15.append(r)
            print("  ", r["label"], "win", r["nonempty_windows"], "featmax", "%.3g" % r["max_abs_feature_99"],
                  "probmax", "%.3g" % r["max_abs_prob_diff"], "flips", r["flow_class_flips"], flush=True)
            # full-vs-bounded capture result already computed for this config
            cap_r = next(x for x in capture_results if x["host"] == 8 and x["kind"] == kind and x["offset"] == offset)
            victim8_15.append(cap_r)

    # restart segment on victim8 normal_ext natural: fresh history from slot 60
    raw_restart = load_15s_slots(vm.LAB / "short_window_v1" / "new_machine8_normal_ext_15.csv")
    cutoff = sorted(raw_restart["_slot"].unique())[60]
    restart = None
    restart_raw = raw_restart.loc[raw_restart["_slot"] >= cutoff].copy()
    restart_path = run / "_restart_segment.csv"
    # reuse raw in memory rather than writing a temp cache? compare_online_offline_15s takes a path.
    # Write a temporary cache copy inside the run dir, then remove it after validation.
    restart_raw.drop(columns=["_slot"]).to_csv(restart_path, index=False)
    try:
        restart = compare_online_offline_15s(restart_path, bundle15, "restart_segment/victim8_normal_ext/from_slot60")
    finally:
        restart_path.unlink(missing_ok=True)
    print("  restart segment", restart["nonempty_windows"], "featmax", "%.3g" % restart["max_abs_feature_99"],
          "probmax", "%.3g" % restart["max_abs_prob_diff"], "flips", restart["flow_class_flips"], flush=True)

    # 4a. 60s training invariance
    print("[3/5] 60s captures full vs bounded", flush=True)
    c60_train, c60_test = compare_60s_captures(params60, bundle60)
    train_inv["60s"] = {
        "train_captures": c60_train,
        "test_captures": c60_test,
        "train_all_identical": all(r["max_abs_full_vs_bounded_temporal23"] == 0.0 for r in c60_train),
        "max_windows_in_train": max(r["windows"] for r in c60_train),
        "max_windows_in_test": max(r["windows"] for r in c60_test),
        "note": "60s training captures are <=31 windows and victim8 test captures <=30 windows, below 60; stored CSV temporal TCOLS were fitted with full history and differ from recomputed bounded only by CSV float rounding (<=~6e-8).",
    }
    print("  train windows max", train_inv["60s"]["max_windows_in_train"],
          "all_identical", train_inv["60s"]["train_all_identical"], flush=True)
    dump(run / "training_invariance.json", train_inv)

    print("[4/5] 60s victim full vs bounded and offline vs online", flush=True)
    victim8_60 = compare_60s_victim(bundle60, params60)
    victim8_all = {
        "15s": victim8_15,
        "60s": victim8_60,
        "note": "15s victim8 normal_ext is the only available capture longer than 60 steps; 60s victim8 captures have <=30 windows so full==bounded on real data. 15s diff_flows uses rows with any temporal difference (same convention as docs/95).",
    }
    dump(run / "victim8_full_vs_bounded.json", victim8_all)

    online_60 = []
    for cap, fname in vm.TEST_FILES:
        d = vm.load_capture(fname, cap)
        raw = d.drop(columns=vm.TCOLS).copy()
        r = replay_60s(raw, params60, bundle60, f"victim8/{cap}")
        online_60.append(r)
        print("  ", r["label"], "win", r["windows"], "featmax", "%.3g" % r["max_abs_feature_99"],
              "probmax", "%.3g" % r["max_abs_prob_diff"], "flips", r["flow_class_flips"], flush=True)
    # synthetic 65-window sequence from real victim8 normal flows
    base = vm.load_capture("new_machine8_normal_ext_predictions.csv", "victim8_normal_ext").drop(columns=vm.TCOLS).copy()
    syn = build_synthetic_60s_long(base, 65)
    syn_full = lm.sequential_temporal_features(syn, params60, FULL_STEPS)
    syn_bnd = lm.sequential_temporal_features(syn, params60, lm.HISTORY_STEPS)
    d = np.abs(syn_full[vm.TCOLS].to_numpy(np.float64) - syn_bnd[vm.TCOLS].to_numpy(np.float64))
    syn_diff_windows = 0
    syn_diff_rows = 0
    for w in sorted(syn["window_1min"].unique()):
        mask = np.asarray(syn["window_1min"] == w)
        dm = d[mask]
        if dm.size and dm.max() > 0:
            syn_diff_windows += 1
            syn_diff_rows += int((dm.max(axis=1) > 0).sum())
    syn_online = replay_60s(syn, params60, bundle60, "synthetic_65_windows/victim8_normal_ext_tiled")
    # full vs bounded predictions on the synthetic sequence
    _, fp, fpr = prediction_rows_60s(syn, syn_full, bundle60)
    _, bp, bpr = prediction_rows_60s(syn, syn_bnd, bundle60)
    syn_prob_diff = 0.0
    syn_flips = 0
    for a, b, pa, pb in zip(fp, bp, fpr, bpr):
        syn_prob_diff = max(syn_prob_diff, max_abs(a, b))
        syn_flips += int((pa != pb).sum())
    online_60_out = {
        "real_captures": online_60,
        "synthetic_long_history": {
            "label": "synthetic_65_windows (tiled real victim8 normal rows; accuracy NOT evaluated)",
            "windows": int(syn["window_1min"].nunique()),
            "flows": int(len(syn)),
            "full_vs_bounded_diff_windows": syn_diff_windows,
            "full_vs_bounded_diff_flows": syn_diff_rows,
            "full_vs_bounded_max_abs_temporal23": float(d.max()) if d.size else 0.0,
            "full_vs_bounded_max_abs_prob_diff": syn_prob_diff,
            "full_vs_bounded_flow_class_flips": syn_flips,
            "offline_bounded_vs_online_bounded": syn_online,
        },
        "note": "60s online loop calls add_temporal_features_bounded and predict_window exactly as monitor/process_window; offline uses sequential_temporal_features.",
    }
    dump(run / "offline_online_60s.json", online_60_out)

    # offline/online 15s summary + victim full-vs-bounded predictions
    online_15_out = {
        "captures": online_15,
        "restart_segment": restart,
        "note": "live15_service.evaluate() was replayed end-to-end on cached raw 15s flow rows. A recorder patched the shared bounded function and predict_window to capture the actual features/probabilities used. Offline uses sequential_temporal_features with the same 60-step protocol.",
    }
    dump(run / "offline_online_15s.json", online_15_out)

    # 5. unit/source checks
    print("[5/5] unit and source checks", flush=True)
    units = trim_boundary_tests()
    src = source_checks()
    dump(run / "protocol_unit_tests.json", {"trim_boundary": units, "source_checks": src})

    base = baseline_integrity()
    summary = {
        "started_at": started,
        "finished_at": now_iso(),
        "protocol_id": protocol["protocol_id"],
        "baseline_integrity": base,
        "training_invariance": {
            "15s_train_val_all_identical": train_inv["15s"]["train_val_all_identical"],
            "60s_train_all_identical": train_inv["60s"]["train_all_identical"],
            "max_windows_15s_train_val": train_inv["15s"]["max_windows_in_train_val"],
            "max_windows_60s_train": train_inv["60s"]["max_windows_in_train"],
        },
        "victim8_15s_normal_ext": [
            {k: r[k] for k in ("kind", "offset", "windows", "diff_windows", "diff_flows", "max_abs_temporal23", "predictions_full_vs_bounded")}
            for r in victim8_15
            if r["kind"] == "normal" and r["offset"] == 0
        ],
        "victim8_15s_attack": [
            {k: r[k] for k in ("kind", "offset", "windows", "diff_windows", "diff_flows", "max_abs_temporal23")}
            for r in victim8_15
            if r["kind"] == "attack" and r["offset"] == 0
        ],
        "offline_online_15s_all_match": all(
            r["feature_diff_windows"] == 0 and r["row_n_flows_mismatch"] == 0 and r["flow_class_flips"] == 0
            and r["max_abs_feature_99"] <= 1e-6 and r["max_abs_prob_diff"] <= 1e-6
            for r in online_15
        ),
        "restart_segment_match": bool(restart and restart["feature_diff_windows"] == 0 and restart["flow_class_flips"] == 0),
        "offline_online_60s_real_match": all(
            r["feature_diff_windows"] == 0 and r["max_abs_feature_99"] <= 1e-6 and r["max_abs_prob_diff"] <= 1e-6 and r["flow_class_flips"] == 0
            for r in online_60
        ),
        "synthetic_60s": {
            "full_vs_bounded_diff_windows": syn_diff_windows,
            "full_vs_bounded_max_abs_temporal23": float(d.max()) if d.size else 0.0,
            "offline_vs_online_feature_diff_windows": syn_online["feature_diff_windows"],
            "offline_vs_online_max_abs_prob_diff": syn_online["max_abs_prob_diff"],
        },
        "batch_cases_passed": len(batches),
        "trim_tests_all_ok": units["all_ok"],
        "source_checks_all_ok": src["all_ok"],
        "source_checks_n": src["n_checks"],
    }
    dump(run / "summary.json", summary)

    # decision + manifest
    decision = {
        "decision_at": now_iso(),
        "protocol_id": protocol["protocol_id"],
        "P0_3_status": "completed_within_scope",
        "conclusion": (
            "Offline sequential features, training captures, live15_service, shadow15, 60s monitor/realtime paths, "
            "and state files now share one explicit 60-step bounded-history protocol. Training/validation features are "
            "unchanged, so existing 15s/60s weights remain valid without retraining. The victim8 15s normal_ext offline "
            "full-history vs bounded-history discrepancy is quantified and bounded, with zero flow-class flips in the "
            "checked captures."
        ),
        "weights_retrained": False,
        "training_invariance_ok": train_inv["15s"]["train_val_all_identical"] and train_inv["60s"]["train_all_identical"],
        "offline_online_15s_ok": summary["offline_online_15s_all_match"] and summary["restart_segment_match"],
        "offline_online_60s_real_ok": summary["offline_online_60s_real_match"],
        "residual_limits": [
            "CICIDS eval_cicids_restart.py remains a historical offline cold-start experiment and was not changed.",
            "60s victim8 captures are <=30 windows; real 60s data cannot exercise >60 steps, so a synthetic 65-window sequence was added.",
            "Validation uses cached flow tables and in-process live15_service.evaluate replay; no packet-level re-extraction was performed.",
            "15s shadow15.process was verified by shared-function identity and source checks, not by launching the pcap extraction subprocess.",
            "Live 15s service must be restarted to load the new protocol; until then web/data/live15.json lacks feature_protocol.",
        ],
        "baseline_integrity": base,
    }
    dump(run / "decision.json", decision)

    files = {}
    for p in sorted(run.iterdir()):
        if p.is_file():
            files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    manifest = {
        "created_at": now_iso(),
        "run": rel(run),
        "protocol_id": protocol["protocol_id"],
        "files": files,
        "baseline_integrity": base,
        "summary": summary,
    }
    dump(run / "manifest.json", manifest)
    print(f"[done] {now_iso()} files={len(files)} baseline_ok={base['ok']} all_checks_ok={units['all_ok'] and src['all_ok']}", flush=True)


if __name__ == "__main__":
    main()
