#!/usr/bin/env python3
"""P1-3 multi-class event alerting (docs/103 §P1-3).

Offline evaluation on existing authorised 15s caches with the frozen
shadow15_v1.pt 3-seed ensemble.  No new attacks, no model/weight changes,
no live service/web/state writes, no existing result/dataset modification.

Phases
------
protocol : create a new run dir and write protocol.json before any inference.
execute  : derive victim7 normal_ext 15s cache (from authorised pcap, if needed),
           run validation inference, select + freeze thresholds.json, then run
           test inference (natural + phase7 offset) and evaluate once.
check    : read-only recomputation of window scores -> triggers -> alert events
           -> one-to-one matching -> metrics from the saved raw files; compares
           with saved outputs and writes recompute_check.json only.
boundary : synthetic logic tests only.

Rules are pre-registered in protocol.json.  Thresholds/rules are selected on
validation (victim7) only and frozen in thresholds.json before test inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "datasets" / "experiments" / "vm_lab"
SHORT_CACHE = LAB / "short_window_v1"
MODEL_PATH = LAB / "shadow15_v1.pt"
RESULTS_ROOT = ROOT / "results" / "p1"
TZ_NAME = "Asia/Shanghai"

WIDTH = 15
HISTORY_STEPS = 60
HISTORY_PROTOCOL = "causal_history_steps60_v2"
SEEDS = [42, 2027, 3407]

CLASS_NAMES = ["Normal", "Scan", "DoS/DDoS", "BruteForce"]
ALERT_IDS = [1, 2, 3]
ALERT_NAMES = {1: "Scan", 2: "DoS/DDoS", 3: "BruteForce"}
CLASS_KEY = {1: "scan", 2: "dos", 3: "brute"}
ENTITY = {"victim7": "victim7", "victim8": "victim8"}
ENTITY_IP = {"victim7": "192.168.64.15", "victim8": "192.168.64.17"}

# ---- pre-registered rule constants (also written to protocol.json) ----------
FLOW_SUPPORT_FLOOR = 0.5          # flow supports class c iff p_c >= 0.5
THETA_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
M_GRID = [2, 3, 4, 5, 8, 10]
MERGE_GAP_S = 30                  # merge same-class trigger windows <= 30s apart (one missed 15s slot)
RECOVERY_WINDOWS = 2              # two consecutive non-trigger slots close the episode
GRACE_S = 15                      # match alert to truth if overlap > 0 or gap <= 15s
MARGIN_FRAC = 0.5                 # theta <= 0.5*min val positive score, m <= 0.5*min val positive support
MATCH_BASE = 1_000_000.0          # cardinality dominates overlap/gap in one-to-one matching

SOURCE_ROLES = {
    "train": "victim4-6 captures (frozen shadow15_v1.pt weights; not re-trained or re-used for thresholds)",
    "validation": "victim7 attack + victim7 normal_ext (phase0 only; threshold/min-support selection only)",
    "test": "victim8 attack + victim8 normal_ext (natural alignment and +7s offset; evaluated once after freeze)",
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def now_local() -> datetime:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(TZ_NAME))
    except Exception:
        return datetime.now(timezone(timedelta(hours=8)))


def now_iso() -> str:
    return now_local().isoformat(timespec="seconds")


def epoch_to_iso(epoch: int, tz_name: str = TZ_NAME) -> str:
    try:
        from zoneinfo import ZoneInfo
        return datetime.fromtimestamp(int(epoch), ZoneInfo(tz_name)).isoformat(timespec="seconds")
    except Exception:
        return datetime.fromtimestamp(int(epoch), timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relpath(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except Exception:
        return str(path)


def git_snapshot():
    out = {}
    try:
        out["head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        out["status_porcelain"] = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.splitlines()
        out["branch"] = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)
    return out


def software_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    try:
        import torch  # noqa: PLC0415
        info["torch"] = torch.__version__
    except Exception:
        pass
    try:
        import pandas as pd  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        info["pandas"] = pd.__version__
        info["numpy"] = np.__version__
    except Exception:
        pass
    try:
        import scipy  # noqa: PLC0415
        info["scipy"] = scipy.__version__
    except Exception:
        pass
    try:
        import sklearn  # noqa: PLC0415
        info["sklearn"] = sklearn.__version__
    except Exception:
        pass
    try:
        cl = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10).stdout.strip()
        if cl:
            info["memory_bytes"] = int(cl)
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=10).stdout.strip()
        if cpu:
            info["cpu"] = cpu
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# Pure event logic (stdlib only; used by boundary tests and --check)
# ---------------------------------------------------------------------------
def trigger_decision(score, support, theta, min_support) -> bool:
    """Per-class independent trigger: score >= theta AND support >= min_support."""
    return (float(score) >= float(theta)) and (int(support) >= int(min_support))


def build_alert_events(trigger_starts, class_id, entity, width_s=WIDTH, merge_gap_s=MERGE_GAP_S,
                       id_prefix="N"):
    """Same-class dedup + cross-window merge + recovery.

    Triggered windows of the same class whose starts differ by <= merge_gap_s
    belong to one alert event (with 15s windows, merging bridges at most one
    non-triggering 15s slot).  Recovery: two consecutive non-triggering slots
    (gap > 30s) close the event; a later trigger starts a new event.
    Different classes are independent; classes never merge with each other.
    """
    starts = sorted({int(s) for s in trigger_starts})
    events = []
    current = None
    for s in starts:
        if current is not None and s - current["last_trigger_start"] <= int(merge_gap_s):
            current["trigger_windows"].append(s)
            current["last_trigger_start"] = s
            current["end"] = s + int(width_s)
        else:
            if current is not None:
                events.append(current)
            current = {
                "alert_id": f"{id_prefix}-{s}",
                "class_id": int(class_id),
                "class": ALERT_NAMES[int(class_id)],
                "entity": entity,
                "start": s,
                "end": s + int(width_s),
                "first_trigger_start": s,
                "first_trigger_end": s + int(width_s),
                "last_trigger_start": s,
                "trigger_windows": [s],
            }
    if current is not None:
        events.append(current)
    for e in events:
        e.pop("last_trigger_start", None)
    return events


def intervals_overlap_gap(a_start, a_end, t_start, t_end):
    overlap = max(0, min(int(a_end), int(t_end)) - max(int(a_start), int(t_start)))
    gap = max(0, max(int(a_start), int(t_start)) - min(int(a_end), int(t_end)))
    return overlap, gap


def eligible_pair(alert, truth, grace_s=GRACE_S):
    if int(alert["class_id"]) != int(truth["class_id"]):
        return False, 0, 0
    if alert["entity"] != truth["entity"]:
        return False, 0, 0
    overlap, gap = intervals_overlap_gap(alert["start"], alert["end"], truth["start"], truth["end"])
    ok = (overlap > 0) or (gap <= int(grace_s))
    return ok, overlap, gap


def _match_class(alerts, truths, grace_s):
    """Maximum-cardinality, then max total overlap, then min total gap matching.

    Deterministic DP over truth subsets (small event counts); falls back to a
    deterministic greedy for >16 truths in one class.
    """
    n_t = len(truths)
    if n_t == 0:
        return [], list(alerts), []
    if len(alerts) == 0:
        return [], [], list(truths)
    if n_t <= 16:
        dp = {0: (0.0, [])}  # mask -> (score, [(alert_idx, truth_idx, overlap, gap)])
        for i, a in enumerate(alerts):
            ndp = dict(dp)
            for mask, (sc, pairs) in dp.items():
                for j, t in enumerate(truths):
                    if mask >> j & 1:
                        continue
                    ok, ov, gap = eligible_pair(a, t, grace_s)
                    if not ok:
                        continue
                    w = MATCH_BASE + float(ov) - 0.001 * float(gap)
                    nm = mask | (1 << j)
                    cand_sc = sc + w
                    old = ndp.get(nm)
                    if old is None or cand_sc > old[0] + 1e-9:
                        ndp[nm] = (cand_sc, pairs + [(i, j, ov, gap)])
            dp = ndp
        best_score = max(v[0] for v in dp.values())
        cands = [v[1] for v in dp.values() if abs(v[0] - best_score) <= 1e-9]
        best_pairs = min(cands, key=lambda ps: tuple(sorted((i, j) for i, j, _, _ in ps)))
        pairs = [{"alert": alerts[i], "truth": truths[j], "overlap_s": float(ov), "gap_s": float(gap),
                  "basis": "overlap" if ov > 0 else "grace"} for i, j, ov, gap in best_pairs]
        matched_a = {id(p["alert"]) for p in pairs}
        matched_t = {id(p["truth"]) for p in pairs}
        return pairs, [a for a in alerts if id(a) not in matched_a], [t for t in truths if id(t) not in matched_t]
    # deterministic greedy fallback (not expected on this dataset)
    cands = []
    for i, a in enumerate(alerts):
        for j, t in enumerate(truths):
            ok, ov, gap = eligible_pair(a, t, grace_s)
            if ok:
                cands.append((-ov, gap, a["start"], t["start"], i, j))
    cands.sort()
    used_a, used_t, pairs = set(), set(), []
    for neg_ov, gap, _as, _ts, i, j in cands:
        if i in used_a or j in used_t:
            continue
        a, t = alerts[i], truths[j]
        used_a.add(i); used_t.add(j)
        pairs.append({"alert": a, "truth": t, "overlap_s": float(-neg_ov), "gap_s": float(gap),
                      "basis": "overlap" if -neg_ov > 0 else "grace"})
    return pairs, [a for a in alerts if id(a) not in {id(p["alert"]) for p in pairs}], \
        [t for t in truths if id(t) not in {id(p["truth"]) for p in pairs}]


def match_one_to_one(alerts, truths, grace_s=GRACE_S):
    """One-to-one matching: same entity + same class + overlap/grace.

    Each alert matches at most one truth event and each truth event at most one
    alert.  Matching is done per class/entity group; maximum cardinality first,
    then maximum temporal overlap, then minimum gap.
    """
    pairs, ua, ut = [], [], []
    a_groups = {}
    t_groups = {}
    for a in alerts:
        a_groups.setdefault((a["entity"], a["class_id"]), []).append(a)
    for t in truths:
        t_groups.setdefault((t["entity"], t["class_id"]), []).append(t)
    for key in sorted(set(a_groups) | set(t_groups)):
        p, ua_i, ut_i = _match_class(a_groups.get(key, []), t_groups.get(key, []), grace_s)
        pairs.extend(p)
        ua.extend(ua_i)
        ut.extend(ut_i)
    # one-to-one invariants
    assert len({p["alert"]["alert_id"] for p in pairs}) == len(pairs)
    assert len({p["truth"]["event_id"] for p in pairs}) == len(pairs)
    return pairs, ua, ut


def percentile_nearest_rank(values, p):
    """Nearest-rank percentile (P50=2nd of 3, P95=max of 3); None if empty."""
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    idx = max(0, int(math.ceil(float(p) * len(vals))) - 1)
    return vals[idx]


def _ratio(num, den):
    return (float(num) / float(den)) if den else None


def evaluate_system(truths, alerts, grace_s, hours, normal_hours, split, system):
    """Match + event metrics for one system/split.  Returns dict (JSON-safe)."""
    pairs, unmatched_alerts, unmatched_truths = match_one_to_one(alerts, truths, grace_s)
    matched_truth_ids = {p["truth"]["event_id"] for p in pairs}
    dup_ids = set()
    for a in unmatched_alerts:
        hit_matched = False
        for t in truths:
            if t["event_id"] not in matched_truth_ids:
                continue
            ok, _ov, _gap = eligible_pair(a, t, grace_s)
            if ok:
                hit_matched = True
                break
        if hit_matched:
            dup_ids.add(a["alert_id"])

    def on_normal_background(a):
        for t in truths:
            ov, _gap = intervals_overlap_gap(a["start"], a["end"], t["start"], t["end"])
            if ov > 0:
                return False
        return True

    per_class = {}
    for cid in ALERT_IDS:
        name = ALERT_NAMES[cid]
        t_c = [t for t in truths if t["class_id"] == cid]
        a_c = [a for a in alerts if a["class_id"] == cid]
        tp_pairs = [p for p in pairs if p["truth"]["class_id"] == cid]
        fpn = [a for a in unmatched_alerts if a["class_id"] == cid]
        fn = [t for t in unmatched_truths if t["class_id"] == cid]
        dup = [a for a in fpn if a["alert_id"] in dup_ids]
        tp, fp, fnn = len(tp_pairs), len(fpn), len(fn)
        prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fnn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
        lat_end = [float(p["alert"]["first_trigger_end"] - p["truth"]["start"]) for p in tp_pairs]
        lat_start = [float(p["alert"]["first_trigger_start"] - p["truth"]["start"]) for p in tp_pairs]
        per_class[name] = {
            "class_id": cid,
            "truth_events": len(t_c),
            "alerts": len(a_c),
            "trigger_windows": int(sum(len(a["trigger_windows"]) for a in a_c)),
            "tp": tp, "fp": fp, "fn": fnn,
            "precision": prec, "recall": rec, "f1": f1,
            "false_alarms_per_hour": _ratio(fp, hours),
            "false_alarms_per_hour_normal_only": _ratio(len([a for a in fpn if on_normal_background(a)]), normal_hours),
            "fp_on_normal_background": len([a for a in fpn if on_normal_background(a)]),
            "fp_during_truth_event_windows": len([a for a in fpn if not on_normal_background(a)]),
            "duplicate_alerts": len(dup),
            "hit_event_ids": [p["truth"]["event_id"] for p in tp_pairs],
            "miss_event_ids": [t["event_id"] for t in fn],
            "false_positive_alert_ids": [a["alert_id"] for a in fpn],
            "duplicate_alert_ids": [a["alert_id"] for a in dup],
            "latency_first_alert_window_end_s": lat_end,
            "latency_first_alert_window_start_s": lat_start,
            "latency_first_alert_window_end_p50_s": percentile_nearest_rank(lat_end, 0.50),
            "latency_first_alert_window_end_p95_s": percentile_nearest_rank(lat_end, 0.95),
            "latency_first_alert_window_start_p50_s": percentile_nearest_rank(lat_start, 0.50),
            "latency_first_alert_window_start_p95_s": percentile_nearest_rank(lat_start, 0.95),
        }

    tp_all = len(pairs)
    fp_alerts = list(unmatched_alerts)
    fn_all = list(unmatched_truths)
    fp, fnn = len(fp_alerts), len(fn_all)
    prec, rec = _ratio(tp_all, tp_all + fp), _ratio(tp_all, tp_all + fnn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    lat_end_all = [float(p["alert"]["first_trigger_end"] - p["truth"]["start"]) for p in pairs]
    lat_start_all = [float(p["alert"]["first_trigger_start"] - p["truth"]["start"]) for p in pairs]
    overall = {
        "truth_events": len(truths),
        "alerts": len(alerts),
        "trigger_windows": int(sum(len(a["trigger_windows"]) for a in alerts)),
        "tp": tp_all, "fp": fp, "fn": fnn,
        "precision": prec, "recall": rec, "f1": f1,
        "false_alarms_per_hour": _ratio(fp, hours),
        "false_alarms_per_hour_normal_only": _ratio(len([a for a in fp_alerts if on_normal_background(a)]), normal_hours),
        "fp_on_normal_background": len([a for a in fp_alerts if on_normal_background(a)]),
        "fp_during_truth_event_windows": len([a for a in fp_alerts if not on_normal_background(a)]),
        "duplicate_alerts": len([a for a in fp_alerts if a["alert_id"] in dup_ids]),
        "latency_first_alert_window_end_s": lat_end_all,
        "latency_first_alert_window_start_s": lat_start_all,
        "latency_first_alert_window_end_p50_s": percentile_nearest_rank(lat_end_all, 0.50),
        "latency_first_alert_window_end_p95_s": percentile_nearest_rank(lat_end_all, 0.95),
        "latency_first_alert_window_start_p50_s": percentile_nearest_rank(lat_start_all, 0.50),
        "latency_first_alert_window_start_p95_s": percentile_nearest_rank(lat_start_all, 0.95),
    }

    hits = []
    for p in pairs:
        a, t = p["alert"], p["truth"]
        hits.append({
            "system": system, "split": split,
            "truth_event_id": t["event_id"], "class": t["class"],
            "truth_start_iso": epoch_to_iso(t["start"]), "truth_end_iso": epoch_to_iso(t["end"]),
            "alert_id": a["alert_id"], "alert_start_iso": epoch_to_iso(a["start"]),
            "alert_end_iso": epoch_to_iso(a["end"]),
            "first_trigger_start_iso": epoch_to_iso(a["first_trigger_start"]),
            "first_trigger_end_iso": epoch_to_iso(a["first_trigger_end"]),
            "n_trigger_windows": len(a["trigger_windows"]),
            "overlap_s": p["overlap_s"], "gap_s": p["gap_s"], "basis": p["basis"],
            "latency_first_alert_window_start_s": float(a["first_trigger_start"] - t["start"]),
            "latency_first_alert_window_end_s": float(a["first_trigger_end"] - t["start"]),
        })
    false_positives = []
    for a in fp_alerts:
        false_positives.append({
            "alert_id": a["alert_id"], "class": a["class"],
            "start_iso": epoch_to_iso(a["start"]), "end_iso": epoch_to_iso(a["end"]),
            "first_trigger_start_iso": epoch_to_iso(a["first_trigger_start"]),
            "first_trigger_end_iso": epoch_to_iso(a["first_trigger_end"]),
            "n_trigger_windows": len(a["trigger_windows"]),
            "duplicate_of_matched_event": a["alert_id"] in dup_ids,
            "on_normal_background": on_normal_background(a),
        })
    misses = []
    for t in fn_all:
        misses.append({
            "truth_event_id": t["event_id"], "class": t["class"],
            "truth_start_iso": epoch_to_iso(t["start"]), "truth_end_iso": epoch_to_iso(t["end"]),
        })
    duplicates = [fp for fp in false_positives if fp["duplicate_of_matched_event"]]
    page_visible = {
        "status": "NA",
        "reason": "Offline replay of saved 15s caches has no browser/display receipts; page-visible latency is not fabricated.",
        "display_receipts_received": 0,
        "hit_events": len(hits),
        "missing_receipts": len(hits),
        "page_visible_latency_p50_s": None,
        "page_visible_latency_p95_s": None,
    }
    return {
        "system": system, "split": split, "grace_s": int(grace_s),
        "observation_hours": hours, "normal_only_hours": normal_hours,
        "per_class": per_class, "overall": overall,
        "pairs": pairs, "hits": hits, "false_positives": false_positives,
        "misses": misses, "duplicates": duplicates,
        "page_visible": page_visible,
    }


def match_rows(system, split, ev):
    """Rows for event_matches*.csv: one per pair, unmatched alert and missed truth."""
    rows = []
    for p in ev["pairs"]:
        a, t = p["alert"], p["truth"]
        rows.append({
            "match_row_type": "matched", "system": system, "split": split,
            "alert_id": a["alert_id"], "alert_class": a["class"], "alert_entity": a["entity"],
            "alert_start_iso": epoch_to_iso(a["start"]), "alert_end_iso": epoch_to_iso(a["end"]),
            "first_trigger_start_iso": epoch_to_iso(a["first_trigger_start"]),
            "first_trigger_end_iso": epoch_to_iso(a["first_trigger_end"]),
            "n_trigger_windows": len(a["trigger_windows"]),
            "truth_event_id": t["event_id"], "truth_class": t["class"], "truth_entity": t["entity"],
            "truth_start_iso": epoch_to_iso(t["start"]), "truth_end_iso": epoch_to_iso(t["end"]),
            "overlap_s": p["overlap_s"], "gap_s": p["gap_s"], "match_basis": p["basis"],
            "matched": 1, "alert_status": "matched", "truth_status": "matched",
            "latency_first_alert_window_start_s": float(a["first_trigger_start"] - t["start"]),
            "latency_first_alert_window_end_s": float(a["first_trigger_end"] - t["start"]),
        })
    for fp in ev["false_positives"]:
        status = "unmatched_duplicate_of_matched_event" if fp["duplicate_of_matched_event"] else "unmatched_false_positive"
        rows.append({
            "match_row_type": "unmatched_alert", "system": system, "split": split,
            "alert_id": fp["alert_id"], "alert_class": fp["class"], "alert_entity": "",
            "alert_start_iso": fp["start_iso"], "alert_end_iso": fp["end_iso"],
            "first_trigger_start_iso": fp["first_trigger_start_iso"],
            "first_trigger_end_iso": fp["first_trigger_end_iso"],
            "n_trigger_windows": fp["n_trigger_windows"],
            "truth_event_id": "", "truth_class": "", "truth_entity": "",
            "truth_start_iso": "", "truth_end_iso": "",
            "overlap_s": "", "gap_s": "", "match_basis": "",
            "matched": 0, "alert_status": status, "truth_status": "",
            "latency_first_alert_window_start_s": "", "latency_first_alert_window_end_s": "",
        })
    for m in ev["misses"]:
        rows.append({
            "match_row_type": "missed_truth", "system": system, "split": split,
            "alert_id": "", "alert_class": "", "alert_entity": "",
            "alert_start_iso": "", "alert_end_iso": "",
            "first_trigger_start_iso": "", "first_trigger_end_iso": "", "n_trigger_windows": "",
            "truth_event_id": m["truth_event_id"], "truth_class": m["class"], "truth_entity": "",
            "truth_start_iso": m["truth_start_iso"], "truth_end_iso": m["truth_end_iso"],
            "overlap_s": "", "gap_s": "", "match_basis": "",
            "matched": 0, "alert_status": "", "truth_status": "missed",
            "latency_first_alert_window_start_s": "", "latency_first_alert_window_end_s": "",
        })
    return rows


MATCH_FIELDS = [
    "match_row_type", "system", "split",
    "alert_id", "alert_class", "alert_entity", "alert_start_iso", "alert_end_iso",
    "first_trigger_start_iso", "first_trigger_end_iso", "n_trigger_windows",
    "truth_event_id", "truth_class", "truth_entity", "truth_start_iso", "truth_end_iso",
    "overlap_s", "gap_s", "match_basis", "matched", "alert_status", "truth_status",
    "latency_first_alert_window_start_s", "latency_first_alert_window_end_s",
]


def write_rows_csv(path, rows, fieldnames=None):
    path = Path(path)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------------------
# Data / inference
# ---------------------------------------------------------------------------
def victim7_normal_ext_cache(run_dir: Path) -> Path:
    return Path(run_dir) / "cache" / "new_machine7_normal_ext_15.csv"


def ensure_victim7_normal_ext_cache(run_dir: Path, failures: list):
    """Derive the missing victim7 normal_ext 15s cache from the authorised pcap.

    Uses the same packet-slicing procedure as lab/extract_vm_short_windows.py
    for width=15, writing only inside this run dir.  Existing caches untouched.
    """
    out = victim7_normal_ext_cache(run_dir)
    pcap = LAB / "new_machine7_normal_ext.pcap"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ROOT / ".venv-lab/bin/python"), "-B", str(Path(__file__).resolve()),
           "--extract-cache", str(pcap), str(out), "--width", str(WIDTH), "--offset", "0",
           "--name", "new_machine7_normal_ext"]
    t0 = time.time()
    env = dict(os.environ, TZ=TZ_NAME)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env)
    rec = {
        "stage": "derive_victim7_normal_ext_15s_cache", "command": cmd, "exit_code": proc.returncode,
        "started_at": now_iso(), "elapsed_s": round(time.time() - t0, 2),
        "stdout_tail": proc.stdout[-2000:], "stderr_tail": proc.stderr[-2000:],
    }
    if proc.returncode != 0 or not out.exists():
        failures.append(dict(rec, error="cache extraction failed"))
        raise RuntimeError(f"victim7 normal_ext cache extraction failed: {proc.stderr[-1000:]}")
    rec["output"] = relpath(out)
    rec["sha256"] = sha256_file(out)
    rec["rows"] = sum(1 for _ in open(out, "r", encoding="utf-8")) - 1
    return out


def capture_specs(run_dir: Path):
    """Validation/test captures, roles and file paths (pre-registered)."""
    derived = victim7_normal_ext_cache(run_dir)
    return {
        "val": [
            {"split": "val", "capture": "new_machine7_attack", "host": 7, "phase": 0, "entity": "victim7",
             "cache": SHORT_CACHE / "new_machine7_attack_15.csv",
             "ref": LAB / "new_machine7_attack_predictions.csv", "role": "validation_attack"},
            {"split": "val", "capture": "new_machine7_normal_ext", "host": 7, "phase": 0, "entity": "victim7",
             "cache": derived,
             "ref": LAB / "new_machine7_normal_ext_predictions.csv", "role": "validation_normal_background"},
        ],
        "test_natural": [
            {"split": "test_natural", "capture": "new_machine8_attack", "host": 8, "phase": 0, "entity": "victim8",
             "cache": SHORT_CACHE / "new_machine8_attack_15.csv",
             "ref": LAB / "new_machine8_attack_predictions.csv", "role": "test_attack"},
            {"split": "test_natural", "capture": "new_machine8_normal_ext", "host": 8, "phase": 0, "entity": "victim8",
             "cache": SHORT_CACHE / "new_machine8_normal_ext_15.csv",
             "ref": LAB / "new_machine8_normal_ext_predictions.csv", "role": "test_normal_background"},
        ],
        "test_phase7": [
            {"split": "test_phase7", "capture": "new_machine8_attack", "host": 8, "phase": 7, "entity": "victim8",
             "cache": SHORT_CACHE / "new_machine8_attack_15_phase7.csv",
             "ref": LAB / "new_machine8_attack_predictions.csv", "role": "test_attack_offset7"},
            {"split": "test_phase7", "capture": "new_machine8_normal_ext", "host": 8, "phase": 7, "entity": "victim8",
             "cache": SHORT_CACHE / "new_machine8_normal_ext_15_phase7.csv",
             "ref": LAB / "new_machine8_normal_ext_predictions.csv", "role": "test_normal_background_offset7"},
        ],
    }


def prepare_capture(cap, pd, lm, vm, width=WIDTH, history_steps=HISTORY_STEPS):
    """Exact replica of eval_vm_short_windows.capture() with metadata retained.

    Same label derivation, same synthetic-minute age mapping, same bounded
    sequential temporal features and graph builder.  Yields (raw_graph, meta).
    """
    cache = Path(cap["cache"])
    ref = pd.read_csv(cap["ref"])
    raw = pd.read_csv(cache)
    i = int(cap["host"])
    victim, normal, source = [f"192.168.64.{x}" for x in (2 * i + 1, 2 * i + 2, 3)]
    d = lm.prepare_flows(raw, victim, source, normal)
    ref = ref[ref.y > 0]
    events = pd.to_datetime(ref.timestamp).dt.floor("min")
    labels = ref.groupby(events).y
    assert labels.nunique().le(1).all()
    involved = (d.src_ip == source) | (d.dst_ip == source)
    d["y"] = d.timestamp.dt.floor("min").map(labels.first()).where(involved, 0)
    assert d.y.notna().all() and set(d.y) == set(ref.y) | {0}
    d["y"] = d.y.astype(int)
    shift = pd.Timedelta(seconds=int(cap["phase"]))
    d["start"] = (d.timestamp - shift).dt.floor(f"{width}s") + shift
    d["age"] = ((d.start - d.start.min()).dt.total_seconds() / width).astype(int)
    d["window_1min"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(d.age, unit="min")
    params = dict(mu=0., sd=1., log_cols=[j for j, c in enumerate(vm.TCOLS)
                                          if any(k in c for k in ("count", "windows", "extra_sum", "streak"))])
    feat = lm.sequential_temporal_features(d, params, max_steps=int(history_steps))
    assert (feat.loc[feat.age == 0, "ss_prev60_count"] == 0).all()
    for start, sub in feat.groupby("start"):
        meta = sub[["start", "timestamp", "age", "y", "src_ip", "dst_ip", "src_port", "dst_port", "protocol"]].copy()
        yield vm.build_raw_graph(sub, str(start), cap["capture"]), meta


def ts_epoch(pd, ts) -> int:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize(TZ_NAME)
    return int(t.timestamp())


def infer_split(split, caps, bundle, models_meta, run_dir, failures, write_flows=True):
    """Run 3-seed ensemble inference on all captures of a split; save per-flow results."""
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import live_monitor_multiclass as lm  # noqa: PLC0415
    import vm_multiclass_gnn as vm  # noqa: PLC0415
    scaler, models = bundle
    assert len(models) == len(SEEDS) == len(models_meta["seeds"])
    flow_rows, win_rows = [], []
    infer_times = []
    for cap in caps:
        cap_t0 = time.time()
        n_win = 0
        for graph_raw, meta in prepare_capture(cap, pd, lm, vm):
            g = scaler.graph(graph_raw)
            t0 = time.perf_counter()
            with torch.no_grad():
                per_seed = []
                for m in models:
                    m.eval()
                    logits = m(g.x_dict, g.edge_index_dict)
                    per_seed.append(torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32))
            infer_ms = (time.perf_counter() - t0) * 1000.0
            infer_times.append(infer_ms)
            stack = np.stack(per_seed, axis=0)
            probs = np.mean(stack, axis=0).astype(np.float32)
            pred = probs.argmax(1).astype(np.int64)
            seed_pred = [m_pred.argmax(1).astype(np.int64) for m_pred in per_seed]
            start_ts = meta["start"].iloc[0]
            start_epoch = ts_epoch(pd, start_ts)
            if n_win == 0:
                cap["first_window_start_epoch"] = start_epoch
            cap["last_window_start_epoch"] = start_epoch
            n_win += 1
            y_weak = meta["y"].to_numpy().astype(np.int64)
            flow_dicts = []
            for pos in range(len(meta)):
                row = meta.iloc[pos]
                rec = {
                    "split": split, "capture": cap["capture"], "host": int(cap["host"]), "phase": int(cap["phase"]),
                    "window_start": start_epoch,
                    "window_start_iso": epoch_to_iso(start_epoch),
                    "window_end_iso": epoch_to_iso(start_epoch + WIDTH),
                    "timestamp": str(row["timestamp"]),
                    "age": int(row["age"]),
                    "y_weak": int(y_weak[pos]),
                    "src_ip": row["src_ip"], "dst_ip": row["dst_ip"],
                    "src_port": int(row["src_port"]), "dst_port": int(row["dst_port"]),
                    "protocol": int(row["protocol"]),
                    "pred": int(pred[pos]),
                    "prob_normal": float(probs[pos, 0]), "prob_scan": float(probs[pos, 1]),
                    "prob_dos": float(probs[pos, 2]), "prob_brute": float(probs[pos, 3]),
                    "pred_seed_42": int(seed_pred[0][pos]),
                    "pred_seed_2027": int(seed_pred[1][pos]),
                    "pred_seed_3407": int(seed_pred[2][pos]),
                    "inference_ms": round(infer_ms, 3),
                }
                flow_dicts.append(rec)
            flow_rows.extend(flow_dicts)
            # per-window decision inputs (per-class independent scores + support)
            counts = np.bincount(pred, minlength=4)
            attack_counts = counts[1:]
            if len(pred) and int(attack_counts.sum()) > 0:
                main_cid = int(attack_counts.argmax()) + 1
            else:
                main_cid = 0
            wrec = {
                "split": split, "capture": cap["capture"], "host": int(cap["host"]), "phase": int(cap["phase"]),
                "entity": cap["entity"],
                "window_start": start_epoch, "window_start_iso": epoch_to_iso(start_epoch),
                "window_end_iso": epoch_to_iso(start_epoch + WIDTH),
                "n_flows": int(len(pred)),
                "weak_n_normal": int((y_weak == 0).sum()),
                "weak_n_scan": int((y_weak == 1).sum()),
                "weak_n_dos": int((y_weak == 2).sum()),
                "weak_n_brute": int((y_weak == 3).sum()),
                "pred_n_normal": int(counts[0]), "pred_n_scan": int(counts[1]),
                "pred_n_dos": int(counts[2]), "pred_n_brute": int(counts[3]),
                "legacy_alert": bool(main_cid != 0),
                "legacy_main_class_id": int(main_cid),
                "legacy_main_class": CLASS_NAMES[main_cid],
                "infer_ms": round(float(infer_ms), 3),
            }
            # per-class scores/support from ensemble mean probabilities
            for cid in ALERT_IDS:
                key = CLASS_KEY[cid]
                wrec[f"score_{key}"] = float(np.sum(probs[:, cid], dtype=np.float64))
                wrec[f"support_{key}"] = int(np.sum(probs[:, cid] >= FLOW_SUPPORT_FLOOR))
            win_rows.append(wrec)
        cap["n_windows"] = n_win
        cap["inference_elapsed_s"] = round(time.time() - cap_t0, 2)
    flows_df = pd.DataFrame(flow_rows)
    wins_df = pd.DataFrame(win_rows)
    if write_flows:
        flows_df.to_csv(Path(run_dir) / f"flows_{split}.csv", index=False)
    return flows_df, wins_df


# ---------------------------------------------------------------------------
# Ground truth (weak event truth from reference labeled minutes)
# ---------------------------------------------------------------------------
def build_truth_events(capture, ref_path, tag, entity, roles, pd):
    """Contiguous runs of same class over reference labeled minutes."""
    ref_path = Path(ref_path)
    d = pd.read_csv(ref_path, usecols=["timestamp", "y", "label"])
    ts = pd.to_datetime(d["timestamp"])
    d = d.assign(minute=ts.dt.floor("min"))
    pos = d[d["y"] > 0]
    g = pos.groupby("minute")["y"].agg(["nunique", "first", "count"])
    assert (g["nunique"] == 1).all(), f"minute has multiple positive classes in {ref_path}"
    items = sorted(((m, int(r["first"]), int(r["count"])) for m, r in g.iterrows()), key=lambda x: x[0])
    runs = []
    for minute, cid, cnt in items:
        if runs and runs[-1]["class_id"] == cid and (minute - runs[-1]["last_minute"]) == pd.Timedelta(minutes=1):
            runs[-1]["last_minute"] = minute
            runs[-1]["labeled_minutes"] += 1
            runs[-1]["ref_flow_count"] += cnt
        else:
            runs.append({"first_minute": minute, "last_minute": minute, "class_id": cid,
                         "labeled_minutes": 1, "ref_flow_count": cnt})
    events = []
    for r in runs:
        start_epoch = ts_epoch(pd, r["first_minute"])
        end_epoch = ts_epoch(pd, r["last_minute"] + pd.Timedelta(minutes=1))
        cid = int(r["class_id"])
        key = CLASS_KEY[cid]
        sid = r["first_minute"].strftime("%Y%m%dT%H%M%S")
        events.append({
            "event_id": f"{tag}_{key}_{sid}",
            "capture": capture,
            "entity": entity,
            "entity_ip": ENTITY_IP[entity],
            "class": ALERT_NAMES[cid],
            "class_id": cid,
            "class_key": key,
            "start": int(start_epoch),
            "end": int(end_epoch),
            "start_epoch": int(start_epoch),
            "end_epoch": int(end_epoch),
            "start_iso": epoch_to_iso(start_epoch),
            "end_iso": epoch_to_iso(end_epoch),
            "duration_s": int(end_epoch - start_epoch),
            "labeled_minutes": int(r["labeled_minutes"]),
            "ref_flow_count": int(r["ref_flow_count"]),
            "ref_file": relpath(ref_path),
            "ref_sha256": sha256_file(ref_path),
            "truth_rule": "contiguous run of same-class reference-labeled minutes (y>0); event=[minute_start,last_minute_end+60s); not schedule-derived",
            "used_in_splits": roles,
            "note": "No independent per-flow labels; reference labels are minute/event-level weak labels.",
        })
    return events


TRUTH_FIELDS = [
    "event_id", "capture", "entity", "entity_ip", "class", "class_id", "class_key",
    "start_epoch", "end_epoch", "start_iso", "end_iso", "duration_s",
    "labeled_minutes", "ref_flow_count", "ref_file", "ref_sha256", "truth_rule",
    "used_in_splits", "note",
]


def truth_intervals(events, class_id=None):
    return [(e["start_epoch"], e["end_epoch"]) for e in events if class_id is None or e["class_id"] == class_id]


def window_overlaps_any(window_start, window_end, intervals):
    for s, e in intervals:
        if max(0, min(window_end, e) - max(window_start, s)) > 0:
            return True
    return False


# ---------------------------------------------------------------------------
# Threshold selection on validation only
# ---------------------------------------------------------------------------
def select_thresholds(val_windows_df, val_truth, pd):
    """Per-class independent theta/min-support selection on validation only.

    Pre-registered procedure:
      required positive windows for class c = validation windows containing at
        least one weakly labelled class-c flow;
      negative windows for class c = validation windows not overlapping any
        class-c truth event;
      neutral windows = windows inside a class-c truth event with no weak c flow
        (neither required nor penalised).
      Feasible (theta,m): all required positives trigger and no negative window
        triggers.  Among feasible, require theta <= MARGIN_FRAC*min positive
        score and m <= MARGIN_FRAC*min positive support, then maximise (m,theta).
      If no margin-feasible candidate but feasible non-empty: fallback to the
        feasible candidate maximising (min_pos_score-theta, min_pos_support-m).
      If feasible empty or no positive windows: class BLOCKED (no tuning on
        test; no alerts emitted for that class).
    """
    grid_rows = []
    result = {}
    for cid in ALERT_IDS:
        key = CLASS_KEY[cid]
        name = ALERT_NAMES[cid]
        intervals = truth_intervals(val_truth, cid)
        pos_mask = val_windows_df[f"weak_n_{key}"] > 0
        neg_mask = ~val_windows_df.apply(
            lambda r: window_overlaps_any(int(r["window_start"]), int(r["window_start"]) + WIDTH, intervals), axis=1)
        pos = val_windows_df[pos_mask]
        neg = val_windows_df[neg_mask]
        min_pos_score = float(pos[f"score_{key}"].min()) if len(pos) else None
        min_pos_support = int(pos[f"support_{key}"].min()) if len(pos) else None
        candidates = []
        for theta in THETA_GRID:
            for m in M_GRID:
                trig = val_windows_df.apply(
                    lambda r: trigger_decision(r[f"score_{key}"], r[f"support_{key}"], theta, m), axis=1)
                pos_trig = int((trig & pos_mask).sum())
                neg_trig = int((trig & neg_mask).sum())
                feasible = (len(pos) > 0) and (pos_trig == len(pos)) and (neg_trig == 0)
                row = {
                    "class": name, "class_key": key, "theta": theta, "min_support": m,
                    "val_required_positives": int(len(pos)), "val_triggered_positives": pos_trig,
                    "val_negatives": int(len(neg)), "val_neg_triggered": neg_trig,
                    "feasible": bool(feasible), "selected": False,
                    "min_pos_score": min_pos_score, "min_pos_support": min_pos_support,
                }
                grid_rows.append(row)
                candidates.append(row)
        feasible_rows = [r for r in candidates if r["feasible"]]
        if len(pos) == 0:
            mode = "blocked_no_validation_positives"
            selected = None
            blocked = True
            reason = "victim7 validation has no window with weak class flows for this class"
        elif not feasible_rows:
            mode = "blocked_validation_infeasible"
            selected = None
            blocked = True
            reason = "no grid (theta,m) achieved all required validation positives and zero validation negative triggers"
        else:
            blocked = False
            margin_rows = [r for r in feasible_rows
                           if r["theta"] <= MARGIN_FRAC * min_pos_score
                           and r["min_support"] <= MARGIN_FRAC * min_pos_support]
            if margin_rows:
                mode = "validation_margin"
                selected = max(margin_rows, key=lambda r: (r["min_support"], r["theta"]))
                reason = "feasible; theta<=0.5*min pos score and m<=0.5*min pos support; maximise (m,theta)"
            else:
                mode = "validation_feasible_fallback_margin"
                selected = max(feasible_rows, key=lambda r: (min_pos_score - r["theta"], min_pos_support - r["min_support"]))
                reason = "feasible but no candidate inside margin; fallback maximises validation margin"
        for r in grid_rows:
            if selected is not None and r["class"] == name and r["theta"] == selected["theta"] and r["min_support"] == selected["min_support"]:
                r["selected"] = True
        result[name] = {
            "class_id": cid, "class_key": key,
            "theta": (float(selected["theta"]) if selected else None),
            "min_support": (int(selected["min_support"]) if selected else None),
            "blocked": bool(blocked),
            "selection_mode": mode,
            "selection_reason": reason,
            "val_required_positive_windows": int(len(pos)),
            "val_negative_windows": int(len(neg)),
            "val_min_positive_score": min_pos_score,
            "val_min_positive_support": min_pos_support,
            "val_positive_window_ids": [epoch_to_iso(int(s)) for s in pos["window_start"]],
            "val_positive_scores": [float(v) for v in pos[f"score_{key}"]],
            "val_positive_supports": [int(v) for v in pos[f"support_{key}"]],
            "val_negative_max_score": float(neg[f"score_{key}"].max()) if len(neg) else None,
            "val_negative_max_support": int(neg[f"support_{key}"].max()) if len(neg) else None,
            "val_positive_triggered": (int(selected["val_triggered_positives"]) if selected else 0),
            "val_negative_triggered": (int(selected["val_neg_triggered"]) if selected else 0),
            "flow_support_floor": FLOW_SUPPORT_FLOOR,
        }
    return result, grid_rows


def apply_triggers(windows_df, thresholds):
    import pandas as pd  # noqa: PLC0415
    df = windows_df.copy()
    for cid in ALERT_IDS:
        key = CLASS_KEY[cid]
        name = ALERT_NAMES[cid]
        th = thresholds["classes"][name]
        if th.get("blocked") or th.get("theta") is None:
            df[f"trigger_{key}"] = False
        else:
            df[f"trigger_{key}"] = [
                trigger_decision(s, u, th["theta"], th["min_support"])
                for s, u in zip(df[f"score_{key}"], df[f"support_{key}"])
            ]
    return df


# ---------------------------------------------------------------------------
# Alert construction for one split (new default + legacy)
# ---------------------------------------------------------------------------
def build_alerts_for_split(split, windows_df, entity, thresholds):
    df = apply_triggers(windows_df, thresholds)
    new_alerts = []
    for cid in ALERT_IDS:
        key = CLASS_KEY[cid]
        trig = sorted(int(s) for s, f in zip(df["window_start"], df[f"trigger_{key}"]) if bool(f))
        new_alerts.extend(build_alert_events(trig, cid, entity, width_s=WIDTH, merge_gap_s=MERGE_GAP_S,
                                             id_prefix=f"N-{split}-{key}"))
    # legacy raw: one alert per triggered window, single main class (summarize_window)
    legacy_raw = []
    for r in df.itertuples(index=False):
        if bool(getattr(r, "legacy_alert", False)):
            cid = int(getattr(r, "legacy_main_class_id", 0))
            st = int(getattr(r, "window_start"))
            key = CLASS_KEY[cid]
            legacy_raw.append({
                "alert_id": f"LR-{split}-{st}-{key}", "class_id": cid, "class": ALERT_NAMES[cid],
                "entity": entity, "start": st, "end": st + WIDTH,
                "first_trigger_start": st, "first_trigger_end": st + WIDTH,
                "trigger_windows": [st], "legacy_main_class_id": cid,
            })
    # legacy merged (sensitivity only): same merge/recovery applied to legacy main-class windows
    legacy_merged = []
    for cid in ALERT_IDS:
        key = CLASS_KEY[cid]
        trig = sorted(int(getattr(r, "window_start")) for r in df.itertuples(index=False)
                      if bool(getattr(r, "legacy_alert", False)) and int(getattr(r, "legacy_main_class_id", 0)) == cid)
        legacy_merged.extend(build_alert_events(trig, cid, entity, width_s=WIDTH, merge_gap_s=MERGE_GAP_S,
                                                id_prefix=f"LM-{split}-{key}"))
    return df, new_alerts, legacy_raw, legacy_merged


def alerts_to_rows(alerts, system, split):
    rows = []
    for a in alerts:
        rows.append({
            "system": system, "split": split, "alert_id": a["alert_id"], "class": a["class"],
            "class_id": a["class_id"], "entity": a["entity"],
            "start_epoch": a["start"], "end_epoch": a["end"],
            "start_iso": epoch_to_iso(a["start"]), "end_iso": epoch_to_iso(a["end"]),
            "first_trigger_start_epoch": a["first_trigger_start"],
            "first_trigger_end_epoch": a["first_trigger_end"],
            "first_trigger_start_iso": epoch_to_iso(a["first_trigger_start"]),
            "first_trigger_end_iso": epoch_to_iso(a["first_trigger_end"]),
            "n_trigger_windows": len(a["trigger_windows"]),
            "trigger_windows_epoch": ";".join(str(s) for s in a["trigger_windows"]),
            "trigger_windows_iso": ";".join(epoch_to_iso(s) for s in a["trigger_windows"]),
        })
    return rows


ALERT_FIELDS = [
    "system", "split", "alert_id", "class", "class_id", "entity",
    "start_epoch", "end_epoch", "start_iso", "end_iso",
    "first_trigger_start_epoch", "first_trigger_end_epoch",
    "first_trigger_start_iso", "first_trigger_end_iso",
    "n_trigger_windows", "trigger_windows_epoch", "trigger_windows_iso",
]


# ---------------------------------------------------------------------------
# Boundary tests (synthetic only; pure logic)
# ---------------------------------------------------------------------------
def run_boundary_tests():
    """Synthetic logic tests; no real traffic labels or model output used."""
    T = 1_800_000_000  # aligned to 15s
    tests = []

    def add(name, desc, checks):
        tests.append({"test": name, "description": desc,
                      "checks": [{"check": c[0], "expected": c[1], "actual": c[2], "passed": bool(c[1] == c[2])} for c in checks],
                      "passed": all(bool(c[1] == c[2]) for c in checks)})

    # 1. trigger threshold + minimum support are independent gates
    add("trigger_threshold_and_min_support",
        "score>=theta AND support>=m; neither alone triggers",
        [("score10_support1_theta4_m2", False, trigger_decision(10.0, 1, 4, 2)),
         ("score3_support10_theta4_m2", False, trigger_decision(3.0, 10, 4, 2)),
         ("score4_support2_theta4_m2", True, trigger_decision(4.0, 2, 4, 2)),
         ("score4_support1_theta4_m2_edge", False, trigger_decision(4.0, 1, 4, 2))])

    # 2. one window may emit multiple different-class events
    a_scan = build_alert_events([T], 1, "victim8", id_prefix="T-scan")
    a_dos = build_alert_events([T], 2, "victim8", id_prefix="T-dos")
    add("one_window_multi_class",
        "same window triggers Scan and DoS independently -> two alert events",
        [("n_events", 2, len(a_scan) + len(a_dos)),
         ("classes", ["DoS/DDoS", "Scan"], sorted([a_scan[0]["class"], a_dos[0]["class"]])),
         ("both_start", [T, T], [a_scan[0]["start"], a_dos[0]["start"]])])

    # 3. same-class dedup: consecutive triggers -> one alert, no duplicates
    ev = build_alert_events([T, T + 15, T + 30], 1, "victim8")
    add("same_class_dedup",
        "three consecutive Scan trigger windows merge into one alert event",
        [("n_events", 1, len(ev)),
         ("trigger_windows", [T, T + 15, T + 30], ev[0]["trigger_windows"]),
         ("start_end", (T, T + 45), (ev[0]["start"], ev[0]["end"])),
         ("first_trigger_end", T + 15, ev[0]["first_trigger_end"])])

    # 4. cross-window merge bridges one missed slot; two missed slots recover
    ev1 = build_alert_events([T, T + 30], 3, "victim8")
    ev2 = build_alert_events([T, T + 45], 3, "victim8")
    add("cross_window_merge_and_recovery",
        "gap 30s (one missed 15s slot) merges; gap 45s (two missed slots) starts a new event",
        [("gap30_n_events", 1, len(ev1)),
         ("gap30_span", (T, T + 45), (ev1[0]["start"], ev1[0]["end"])),
         ("gap45_n_events", 2, len(ev2)),
         ("gap45_first_end", T + 15, ev2[0]["end"]),
         ("gap45_second_start", T + 45, ev2[1]["start"])])

    # 5. real brute-force gap pattern: triggers at +0,+15,+45 -> one event
    ev3 = build_alert_events([T, T + 15, T + 45], 3, "victim8")
    add("real_bruteforce_gap_pattern",
        "trigger windows at 0,15,45s (one 30s gap) merge into a single 60s event",
        [("n_events", 1, len(ev3)), ("span", (T, T + 60), (ev3[0]["start"], ev3[0]["end"])),
         ("trigger_windows", [T, T + 15, T + 45], ev3[0]["trigger_windows"])])

    # 6. overlap/grace matching
    truth = [{"event_id": "E1", "class_id": 1, "class": "Scan", "entity": "victim8", "start": T + 60, "end": T + 120}]
    a_overlap = {"alert_id": "A1", "class_id": 1, "class": "Scan", "entity": "victim8",
                 "start": T + 52, "end": T + 67, "first_trigger_start": T + 52, "first_trigger_end": T + 67,
                 "trigger_windows": [T + 52]}
    a_grace = {"alert_id": "A2", "class_id": 1, "class": "Scan", "entity": "victim8",
               "start": T + 30, "end": T + 45, "first_trigger_start": T + 30, "first_trigger_end": T + 45,
               "trigger_windows": [T + 30]}
    a_far = {"alert_id": "A3", "class_id": 1, "class": "Scan", "entity": "victim8",
             "start": T + 29, "end": T + 44, "first_trigger_start": T + 29, "first_trigger_end": T + 44,
             "trigger_windows": [T + 29]}
    p_ov, ua_ov, ut_ov = match_one_to_one([a_overlap], truth, grace_s=15)
    p_gr, ua_gr, ut_gr = match_one_to_one([a_overlap], truth, grace_s=0)
    p_g, _, _ = match_one_to_one([a_grace], truth, grace_s=15)
    p_g0, _, _ = match_one_to_one([a_grace], truth, grace_s=0)
    p_far, _, _ = match_one_to_one([a_far], truth, grace_s=15)
    add("overlap_and_grace",
        "phase7-style window overlapping 7s matches; gap 15s matches only with grace; gap 16s never matches",
        [("overlap_basis", "overlap", p_ov[0]["basis"]),
         ("overlap_value", 7.0, p_ov[0]["overlap_s"]),
         ("grace15_gap15_matches", 1, len(p_g)),
         ("grace15_gap15_basis", "grace", p_g[0]["basis"]),
         ("grace0_gap15_matches", 0, len(p_g0)),
         ("grace15_gap16_matches", 0, len(p_far)),
         ("overlap7_grace0_matches", 1, len(p_gr))])

    # 7. one-to-one: one alert cannot match two truth events
    truths2 = [{"event_id": "E1", "class_id": 1, "class": "Scan", "entity": "victim8", "start": T, "end": T + 60},
               {"event_id": "E2", "class_id": 1, "class": "Scan", "entity": "victim8", "start": T + 90, "end": T + 150}]
    bridge = {"alert_id": "A-bridge", "class_id": 1, "class": "Scan", "entity": "victim8",
              "start": T + 50, "end": T + 100, "first_trigger_start": T + 50, "first_trigger_end": T + 100,
              "trigger_windows": [T + 50]}
    p2, ua2, ut2 = match_one_to_one([bridge], truths2, grace_s=15)
    add("one_alert_cannot_match_two_events",
        "one alert bridging two same-class truth events matches exactly one; the other truth is missed",
        [("n_pairs", 1, len(p2)), ("n_unmatched_truth", 1, len(ut2)),
         ("n_unmatched_alerts", 0, len(ua2))])

    # 8. one-to-one: one event cannot match two alerts; legacy duplicates flagged
    truth1 = [{"event_id": "E1", "class_id": 2, "class": "DoS/DDoS", "entity": "victim8", "start": T, "end": T + 60}]
    legacy = [
        {"alert_id": "L1", "class_id": 2, "class": "DoS/DDoS", "entity": "victim8",
         "start": T, "end": T + 15, "first_trigger_start": T, "first_trigger_end": T + 15, "trigger_windows": [T]},
        {"alert_id": "L2", "class_id": 2, "class": "DoS/DDoS", "entity": "victim8",
         "start": T + 15, "end": T + 30, "first_trigger_start": T + 15, "first_trigger_end": T + 30, "trigger_windows": [T + 15]},
        {"alert_id": "L3", "class_id": 2, "class": "DoS/DDoS", "entity": "victim8",
         "start": T + 45, "end": T + 60, "first_trigger_start": T + 45, "first_trigger_end": T + 60, "trigger_windows": [T + 45]},
    ]
    ev_leg = evaluate_system(truth1, legacy, grace_s=15, hours=0.5, normal_hours=0.4, split="synthetic", system="legacy_raw")
    add("one_event_cannot_match_two_alerts_legacy_duplicates",
        "three legacy per-window alerts in one DoS event: one TP, two duplicates/FP",
        [("tp", 1, ev_leg["per_class"]["DoS/DDoS"]["tp"]),
         ("fp", 2, ev_leg["per_class"]["DoS/DDoS"]["fp"]),
         ("fn", 0, ev_leg["per_class"]["DoS/DDoS"]["fn"]),
         ("duplicate_alerts", 2, ev_leg["per_class"]["DoS/DDoS"]["duplicate_alerts"]),
         ("precision", 1 / 3, ev_leg["per_class"]["DoS/DDoS"]["precision"])])
    # new rule: merged trigger windows -> one alert, zero duplicates
    merged = build_alert_events([T, T + 15, T + 45], 2, "victim8", id_prefix="N")
    ev_new = evaluate_system(truth1, merged, grace_s=15, hours=0.5, normal_hours=0.4, split="synthetic", system="new_default")
    add("new_rule_dedup_no_duplicate_alerts",
        "merged same-class triggers produce one alert and no duplicate alerts",
        [("n_alerts", 1, len(merged)),
         ("tp", 1, ev_new["per_class"]["DoS/DDoS"]["tp"]),
         ("fp", 0, ev_new["per_class"]["DoS/DDoS"]["fp"]),
         ("duplicate_alerts", 0, ev_new["per_class"]["DoS/DDoS"]["duplicate_alerts"])])

    # 9. entity / class mismatch never matches
    truth_scan = [{"event_id": "E-scan", "class_id": 1, "class": "Scan", "entity": "victim8", "start": T, "end": T + 60}]
    wrong_class = [{"alert_id": "A-dos", "class_id": 2, "class": "DoS/DDoS", "entity": "victim8",
                    "start": T, "end": T + 15, "first_trigger_start": T, "first_trigger_end": T + 15, "trigger_windows": [T]}]
    wrong_entity = [{"alert_id": "A-v7", "class_id": 1, "class": "Scan", "entity": "victim7",
                     "start": T, "end": T + 15, "first_trigger_start": T, "first_trigger_end": T + 15, "trigger_windows": [T]}]
    p_wc, _, ut_wc = match_one_to_one(wrong_class, truth_scan, grace_s=15)
    p_we, _, ut_we = match_one_to_one(wrong_entity, truth_scan, grace_s=15)
    add("entity_and_class_mismatch",
        "different class or entity cannot match; truth is missed and alert is FP",
        [("wrong_class_pairs", 0, len(p_wc)), ("wrong_class_missed", 1, len(ut_wc)),
         ("wrong_entity_pairs", 0, len(p_we)), ("wrong_entity_missed", 1, len(ut_we))])

    # 10. legacy single main class vs new per-class independent trigger
    # synthetic window decision inputs (score = probability mass, support = flows with p>=0.5; here integers)
    win = {"score_scan": 5.0, "support_scan": 5, "score_dos": 6.0, "support_dos": 6,
           "score_brute": 2.0, "support_brute": 2}
    new_trig = {k: trigger_decision(win[f"score_{k}"], win[f"support_{k}"], 4, 4) for k in ("scan", "dos", "brute")}
    legacy_counts = {"Normal": 100, "Scan": 5, "DoS/DDoS": 6, "BruteForce": 0}
    attack = {k: v for k, v in legacy_counts.items() if k != "Normal"}
    legacy_main = max(attack, key=lambda k: (attack[k], -CLASS_NAMES.index(k)))
    add("legacy_single_main_class_vs_new_multi_class",
        "a window with Scan=5, DoS=6: legacy emits only the main class DoS; new rule emits both Scan and DoS",
        [("new_triggers", {"scan": True, "dos": True, "brute": False}, new_trig),
         ("legacy_main_class", "DoS/DDoS", legacy_main),
         ("legacy_alert_count", 1, 1 if max(attack.values()) > 0 else 0),
         ("new_alert_count_same_window", 2, sum(new_trig.values()))])

    # 11. no alerts / no truth denominators -> NA (None)
    ev_empty = evaluate_system([], [], grace_s=15, hours=0.5, normal_hours=0.5, split="synthetic", system="x")
    add("empty_denominators_na",
        "no truth and no alerts: precision/recall/FA-h are None (NA), not 0 or fabricated",
        [("precision", None, ev_empty["overall"]["precision"]),
         ("recall", None, ev_empty["overall"]["recall"]),
         ("false_alarms_per_hour", 0.0, ev_empty["overall"]["false_alarms_per_hour"]),
         ("latency_p50", None, ev_empty["overall"]["latency_first_alert_window_end_p50_s"])])

    # 12. latency + page-visible missing receipts
    truth_lat = [{"event_id": "E1", "class_id": 1, "class": "Scan", "entity": "victim8", "start": T, "end": T + 60}]
    alert_lat = build_alert_events([T], 1, "victim8", id_prefix="T")
    ev_lat = evaluate_system(truth_lat, alert_lat, grace_s=15, hours=0.5, normal_hours=0.4, split="synthetic", system="new_default")
    add("latency_and_page_visible_na",
        "latency uses window close; page-visible is explicitly NA with missing receipt count",
        [("latency_end", 15.0, ev_lat["hits"][0]["latency_first_alert_window_end_s"]),
         ("latency_start", 0.0, ev_lat["hits"][0]["latency_first_alert_window_start_s"]),
         ("page_visible_status", "NA", ev_lat["page_visible"]["status"]),
         ("display_receipts", 0, ev_lat["page_visible"]["display_receipts_received"]),
         ("missing_receipts", 1, ev_lat["page_visible"]["missing_receipts"]),
         ("page_visible_p50", None, ev_lat["page_visible"]["page_visible_latency_p50_s"])])

    # 13. offset boundary: truth [T+60,T+120); phase7 triggers T+52 and T+67
    truth_off = [{"event_id": "E1", "class_id": 1, "class": "Scan", "entity": "victim8", "start": T + 60, "end": T + 120}]
    alert_off = build_alert_events([T + 52, T + 67], 1, "victim8", id_prefix="T-off")
    ev_off = evaluate_system(truth_off, alert_off, grace_s=15, hours=0.5, normal_hours=0.4, split="synthetic", system="new_default")
    add("offset_boundary_overlap_merge",
        "phase7-style triggers 8s before truth + inside merge; overlap 22s; latency 7s from true start",
        [("n_alerts", 1, len(alert_off)),
         ("overlap_s", 22.0, ev_off["pairs"][0]["overlap_s"]),
         ("basis", "overlap", ev_off["pairs"][0]["basis"]),
         ("latency_end", 7.0, ev_off["hits"][0]["latency_first_alert_window_end_s"]),
         ("hit", 1, ev_off["overall"]["tp"])])

    # 14. grace sensitivity: alert ends 15s before truth is a hit only with grace>=15
    a_prev = {"alert_id": "A-prev", "class_id": 1, "class": "Scan", "entity": "victim8",
              "start": T + 30, "end": T + 45, "first_trigger_start": T + 30, "first_trigger_end": T + 45,
              "trigger_windows": [T + 30]}
    t_prev = [{"event_id": "E1", "class_id": 1, "class": "Scan", "entity": "victim8", "start": T + 60, "end": T + 120}]
    ev_g15 = evaluate_system(t_prev, [a_prev], grace_s=15, hours=0.5, normal_hours=0.4, split="synthetic", system="new_default")
    ev_g0 = evaluate_system(t_prev, [a_prev], grace_s=0, hours=0.5, normal_hours=0.4, split="synthetic", system="new_default")
    add("grace_sensitivity",
        "alert 15s before truth: TP with grace=15, FP+FN with grace=0",
        [("grace15_tp", 1, ev_g15["overall"]["tp"]),
         ("grace15_fp", 0, ev_g15["overall"]["fp"]),
         ("grace0_tp", 0, ev_g0["overall"]["tp"]),
         ("grace0_fp", 1, ev_g0["overall"]["fp"]),
         ("grace0_fn", 1, ev_g0["overall"]["fn"])])

    return {
        "generated_at": now_iso(),
        "synthetic_only": True,
        "note": "Boundary tests use synthetic windows/events to validate logic only; real-data cases are reported separately in event_metrics.json.",
        "n_tests": len(tests),
        "n_passed": sum(1 for t in tests if t["passed"]),
        "all_passed": all(t["passed"] for t in tests),
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Real-data case summary
# ---------------------------------------------------------------------------
def real_data_cases(split_results, window_dfs, truth_by_split):
    out = {}
    # low-intensity BruteForce
    low = {}
    for split, wdf in window_dfs.items():
        df = wdf
        bw = df[df["weak_n_brute"] > 0]
        al = split_results[split]["new_alerts"]
        b_alerts = [a for a in al if a["class_id"] == 3]
        low[split] = {
            "weak_brute_flows_total": int(df["weak_n_brute"].sum()),
            "windows_with_weak_brute": int(len(bw)),
            "weak_brute_flows_per_window": [int(v) for v in bw["weak_n_brute"]],
            "trigger_windows_brute": int(df["trigger_brute"].sum()),
            "brute_alert_events": len(b_alerts),
            "brute_alert_trigger_window_counts": [len(a["trigger_windows"]) for a in b_alerts],
            "brute_alert_spans_s": [int(a["end"] - a["start"]) for a in b_alerts],
        }
    out["low_intensity_bruteforce"] = low
    # mixed-class windows (>=2 attack classes weakly present in same window)
    mixed = {}
    for split, df in window_dfs.items():
        m = df[(df[["weak_n_scan", "weak_n_dos", "weak_n_brute"]] > 0).sum(axis=1) >= 2]
        rows = []
        for r in m.itertuples(index=False):
            rows.append({
                "window_start_iso": getattr(r, "window_start_iso"),
                "window_end_iso": getattr(r, "window_end_iso"),
                "weak_n_normal": int(getattr(r, "weak_n_normal")),
                "weak_n_scan": int(getattr(r, "weak_n_scan")),
                "weak_n_dos": int(getattr(r, "weak_n_dos")),
                "weak_n_brute": int(getattr(r, "weak_n_brute")),
                "triggers": {k: bool(getattr(r, f"trigger_{k}")) for k in ("scan", "dos", "brute")},
            })
        mixed[split] = {"n_mixed_windows": len(rows), "windows": rows}
    out["mixed_class_windows"] = mixed
    # cross-window merges
    merges = {}
    for split, res in split_results.items():
        rows = []
        for a in res["new_alerts"]:
            if len(a["trigger_windows"]) > 1:
                gaps = [int(b - x) for x, b in zip(a["trigger_windows"], a["trigger_windows"][1:])]
                rows.append({
                    "class": a["class"], "start_iso": epoch_to_iso(a["start"]), "end_iso": epoch_to_iso(a["end"]),
                    "n_trigger_windows": len(a["trigger_windows"]),
                    "trigger_windows_iso": [epoch_to_iso(s) for s in a["trigger_windows"]],
                    "gaps_s": gaps, "merged_gap_30s": bool(any(g == 30 for g in gaps)),
                })
        merges[split] = rows
    out["cross_window_merges"] = merges
    # offset comparison
    offset = {}
    for cid in ALERT_IDS:
        name = ALERT_NAMES[cid]
        offset[name] = {}
        for split in ("test_natural", "test_phase7"):
            ev = split_results[split]["eval_new"]
            hits = [h for h in ev["hits"] if h["class"] == name]
            offset[name][split] = {
                "hit_events": len(hits),
                "truth_starts": [h["truth_start_iso"] for h in hits],
                "first_alert_window_starts": [h["first_trigger_start_iso"] for h in hits],
                "first_alert_window_ends": [h["first_trigger_end_iso"] for h in hits],
                "latency_first_alert_window_end_s": [h["latency_first_alert_window_end_s"] for h in hits],
                "overlap_s": [h["overlap_s"] for h in hits],
            }
    out["offset_alignment"] = offset
    # history warmup context
    warm = {}
    for split, df in window_dfs.items():
        cap = df[df["capture"].str.contains("attack")].sort_values("window_start")
        if not len(cap):
            continue
        truth_events = truth_by_split[split]
        t0 = int(truth_events[0]["start_epoch"]) if truth_events else None
        prior = cap[cap["window_start"] < t0] if t0 is not None else cap
        warm[split] = {
            "attack_capture_first_window_iso": epoch_to_iso(int(cap["window_start"].min())),
            "first_truth_start_iso": epoch_to_iso(t0) if t0 is not None else None,
            "windows_before_first_truth": int(len(prior)),
            "history_steps_at_first_truth": int(len(prior)),
            "note": "Each capture resets history and starts at age 0; attack capture has <60 prior slots before truth.",
        }
    out["history_warmup"] = warm
    return out


# ---------------------------------------------------------------------------
# Check / recompute mode
# ---------------------------------------------------------------------------
def check_mode(run_dir: Path):
    """Recompute everything from saved raw per-flow predictions + frozen files."""
    import numpy as np  # noqa: F401, PLC0415
    import pandas as pd  # noqa: PLC0415
    run_dir = Path(run_dir)
    thresholds = read_json(run_dir / "thresholds.json")
    protocol = read_json(run_dir / "protocol.json")
    manifest = pd.read_csv(run_dir / "ground_truth_manifest.csv")
    metrics = read_json(run_dir / "event_metrics.json")
    checks = []

    def add(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    def close(a, b, tol=1e-6):
        if a is None or b is None:
            return a is None and b is None
        if isinstance(a, str) or isinstance(b, str):
            return str(a) == str(b)
        return abs(float(a) - float(b)) <= tol

    # 1. truth manifest recomputed from reference prediction CSVs + hashes
    truth_records = []
    for name, tag, entity, roles in [
        ("new_machine7_attack", "V7", "victim7", "val"),
        ("new_machine8_attack", "V8", "victim8", "test_natural;test_phase7"),
    ]:
        ref = LAB / f"{name}_predictions.csv"
        ev = build_truth_events(name, ref, tag, entity, roles, pd)
        expected_hash = manifest[manifest["ref_file"].str.endswith(ref.name)]["ref_sha256"].iloc[0]
        add(f"truth_source_sha256_{name}", sha256_file(ref) == expected_hash,
            {"ref": relpath(ref), "actual": sha256_file(ref), "manifest": expected_hash})
        truth_records.extend(ev)
    got = []
    for e in truth_records:
        got.append((e["event_id"], e["class"], int(e["start_epoch"]), int(e["end_epoch"]), int(e["ref_flow_count"])))
    man = []
    for _, r in manifest.iterrows():
        man.append((str(r["event_id"]), str(r["class"]), int(r["start_epoch"]), int(r["end_epoch"]), int(r["ref_flow_count"])))
    add("truth_manifest_matches_reference_labels", sorted(got) == sorted(man),
        {"recomputed": sorted(got), "manifest": sorted(man)})

    truth_by_split = {
        "val": [e for e in truth_records if e["used_in_splits"] == "val"],
        "test_natural": [e for e in truth_records if "test_natural" in e["used_in_splits"]],
        "test_phase7": [e for e in truth_records if "test_phase7" in e["used_in_splits"]],
    }
    entity_by_split = {"val": "victim7", "test_natural": "victim8", "test_phase7": "victim8"}

    # 2. per-split recomputation from per-flow probabilities
    recomputed = {}
    for split in ("val", "test_natural", "test_phase7"):
        flows = pd.read_csv(run_dir / f"flows_{split}.csv")
        saved_ws = pd.read_csv(run_dir / f"window_scores_{split}.csv")
        rows = []
        for (capture, wstart), g in flows.groupby(["capture", "window_start"], sort=True):
            rec = {
                "split": split, "capture": capture, "host": int(g["host"].iloc[0]), "phase": int(g["phase"].iloc[0]),
                "entity": entity_by_split[split],
                "window_start": int(wstart), "n_flows": int(len(g)),
                "weak_n_normal": int((g["y_weak"] == 0).sum()),
                "weak_n_scan": int((g["y_weak"] == 1).sum()),
                "weak_n_dos": int((g["y_weak"] == 2).sum()),
                "weak_n_brute": int((g["y_weak"] == 3).sum()),
                "pred_n_normal": int((g["pred"] == 0).sum()), "pred_n_scan": int((g["pred"] == 1).sum()),
                "pred_n_dos": int((g["pred"] == 2).sum()), "pred_n_brute": int((g["pred"] == 3).sum()),
                "legacy_alert": bool((g["pred"] != 0).any()),
            }
            ac = [int((g["pred"] == c).sum()) for c in (1, 2, 3)]
            rec["legacy_main_class_id"] = (int(np.argmax(ac)) + 1) if sum(ac) > 0 else 0
            rec["legacy_main_class"] = CLASS_NAMES[rec["legacy_main_class_id"]]
            for cid in ALERT_IDS:
                key = CLASS_KEY[cid]
                rec[f"score_{key}"] = float(np.sum(g[f"prob_{key}"].to_numpy(dtype=np.float64)))
                rec[f"support_{key}"] = int((g[f"prob_{key}"] >= FLOW_SUPPORT_FLOOR).sum())
            rows.append(rec)
        rdf = pd.DataFrame(rows)
        # compare window scores
        ok = True
        detail = {}
        if len(rdf) != len(saved_ws):
            ok = False
            detail["window_count"] = [len(rdf), len(saved_ws)]
        else:
            m = rdf.merge(saved_ws, on=["capture", "window_start"], suffixes=("_re", "_sv"))
            for col in ["n_flows", "weak_n_normal", "weak_n_scan", "weak_n_dos", "weak_n_brute",
                        "pred_n_normal", "pred_n_scan", "pred_n_dos", "pred_n_brute",
                        "support_scan", "support_dos", "support_brute", "legacy_main_class_id"]:
                same = (m[f"{col}_re"].astype(int) == m[f"{col}_sv"].astype(int)).all()
                if not same:
                    ok = False
                    detail[col] = "mismatch"
            for col in ["score_scan", "score_dos", "score_brute"]:
                diff = float((m[f"{col}_re"] - m[f"{col}_sv"]).abs().max())
                if diff > 1e-6:
                    ok = False
                    detail[col] = diff
            if not bool((m["legacy_alert_re"].astype(bool) == m["legacy_alert_sv"].astype(bool)).all()):
                ok = False
                detail["legacy_alert"] = "mismatch"
        add(f"window_scores_recomputed_{split}", ok, detail)
        # triggers recomputed from frozen thresholds
        rdf = apply_triggers(rdf, thresholds)
        saved_ws2 = apply_triggers(saved_ws, thresholds)
        trig_ok = True
        for key in ("scan", "dos", "brute"):
            if not bool((rdf[f"trigger_{key}"].astype(bool).values == saved_ws2[f"trigger_{key}"].astype(bool).values).all()):
                trig_ok = False
        add(f"triggers_recomputed_from_thresholds_{split}", trig_ok, {})
        recomputed[split] = (rdf, saved_ws2)

    # 3. alerts and matching recomputed
    all_ok = True
    details = {}
    recomputed_metrics = {}
    for split in ("val", "test_natural", "test_phase7"):
        rdf, saved_ws = recomputed[split]
        entity = entity_by_split[split]
        _, new_alerts, legacy_raw, legacy_merged = build_alerts_for_split(split, rdf, entity, thresholds)
        # compare saved alerts files
        for fname, alerts in [(f"alerts_{split}.csv", new_alerts),
                              (f"alerts_legacy_raw_{split}.csv", legacy_raw),
                              (f"alerts_legacy_merged_{split}.csv", legacy_merged)]:
            saved = pd.read_csv(run_dir / fname)
            got_sig = sorted((a["alert_id"], a["class"], int(a["start"]), int(a["end"]), len(a["trigger_windows"])) for a in alerts)
            man_sig = sorted((str(r["alert_id"]), str(r["class"]), int(r["start_epoch"]), int(r["end_epoch"]),
                              int(r["n_trigger_windows"])) for _, r in saved.iterrows())
            ok = got_sig == man_sig
            add(f"alerts_recomputed_{fname}", ok, {"recomputed_n": len(got_sig), "saved_n": len(man_sig)})
            all_ok = all_ok and ok
        # metrics
        hours = len(rdf) * WIDTH / 3600.0
        normal_hours = int(((rdf["weak_n_scan"] + rdf["weak_n_dos"] + rdf["weak_n_brute"]) == 0).sum()) * WIDTH / 3600.0
        truth = truth_by_split[split]
        ev_new = evaluate_system(truth, new_alerts, GRACE_S, hours, normal_hours, split, "new_default")
        ev_lr = evaluate_system(truth, legacy_raw, GRACE_S, hours, normal_hours, split, "legacy_raw")
        ev_lm = evaluate_system(truth, legacy_merged, GRACE_S, hours, normal_hours, split, "legacy_merged")
        recomputed_metrics[split] = {"new_default": ev_new, "legacy_raw": ev_lr, "legacy_merged": ev_lm}
        # compare with saved event_matches.csv (new default)
        saved_m = pd.read_csv(run_dir / "event_matches.csv")
        saved_sp = saved_m[saved_m["split"] == split]
        new_rows = match_rows("new_default", split, ev_new)
        def sig(rows):
            out = []
            for r in rows:
                out.append((r["match_row_type"], r["alert_id"] or "", r["truth_event_id"] or "", r["matched"], r["alert_status"] or "", r["truth_status"] or ""))
            return sorted(out)
        # normalize saved rows
        saved_sig = []
        for _, r in saved_sp.iterrows():
            def gv(name):
                v = r[name]
                return "" if (isinstance(v, float) and math.isnan(v)) else ("" if v is None else str(v))
            saved_sig.append((gv("match_row_type"), gv("alert_id"), gv("truth_event_id"), int(r["matched"]),
                              gv("alert_status"), gv("truth_status")))
        ok = sig(new_rows) == sorted(saved_sig)
        add(f"event_matches_recomputed_{split}", ok, {"recomputed_n": len(new_rows), "saved_n": len(saved_sp)})
        all_ok = all_ok and ok
        # compare primary metrics
        ok_metrics = True
        sm = metrics["new_default"][split]
        for scope in ["overall"] + list(ev_new["per_class"].keys()):
            a = ev_new["overall"] if scope == "overall" else ev_new["per_class"][scope]
            b = sm["overall"] if scope == "overall" else sm["per_class"][scope]
            for field in ["tp", "fp", "fn", "duplicate_alerts", "trigger_windows"]:
                if int(a[field]) != int(b[field]):
                    ok_metrics = False
                    details[f"{split}:{scope}:{field}"] = [a[field], b[field]]
            for field in ["precision", "recall", "false_alarms_per_hour",
                          "latency_first_alert_window_end_p50_s", "latency_first_alert_window_end_p95_s",
                          "latency_first_alert_window_start_p50_s", "latency_first_alert_window_start_p95_s"]:
                if not close(a[field], b[field], tol=1e-6):
                    ok_metrics = False
                    details[f"{split}:{scope}:{field}"] = [a[field], b[field]]
        add(f"event_metrics_recomputed_{split}", ok_metrics, details if not ok_metrics else {})
        all_ok = all_ok and ok_metrics
        # legacy matches compare
        for system, fname, ev in [("legacy_raw", "event_matches_legacy_raw.csv", ev_lr),
                                  ("legacy_merged", "event_matches_legacy_merged.csv", ev_lm)]:
            saved_m = pd.read_csv(run_dir / fname)
            saved_sp = saved_m[saved_m["split"] == split]
            new_rows = match_rows(system, split, ev)
            saved_sig = []
            for _, r in saved_sp.iterrows():
                def gv(name):
                    v = r[name]
                    return "" if (isinstance(v, float) and math.isnan(v)) else ("" if v is None else str(v))
                saved_sig.append((gv("match_row_type"), gv("alert_id"), gv("truth_event_id"), int(r["matched"]),
                                  gv("alert_status"), gv("truth_status")))
            ok2 = sig(new_rows) == sorted(saved_sig)
            add(f"{fname}_{split}", ok2, {"recomputed_n": len(new_rows), "saved_n": len(saved_sp)})
            all_ok = all_ok and ok2

    # 4. boundary tests rerun
    bt = run_boundary_tests()
    add("boundary_tests_rerun", bt["all_passed"], {"n_passed": bt["n_passed"], "n_tests": bt["n_tests"]})
    all_ok = all_ok and bt["all_passed"]

    # 5. protocol/model hash sanity
    add("protocol_sha256_matches_manifest", sha256_file(run_dir / "protocol.json") == metrics.get("protocol_sha256", sha256_file(run_dir / "protocol.json")), {})
    add("thresholds_sha256_matches_metrics", sha256_file(run_dir / "thresholds.json") == metrics.get("thresholds_sha256", sha256_file(run_dir / "thresholds.json")), {})
    result = {
        "checked_at": now_iso(),
        "run_dir": str(run_dir),
        "command": " ".join([sys.executable, "-B", str(Path(__file__).resolve()), "--phase", "check", "--run-dir", str(run_dir)]),
        "inputs": {
            "protocol_sha256": sha256_file(run_dir / "protocol.json"),
            "thresholds_sha256": sha256_file(run_dir / "thresholds.json"),
            "ground_truth_manifest_sha256": sha256_file(run_dir / "ground_truth_manifest.csv"),
        },
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "passed": all_ok,
        "checks": checks,
        "note": "Read-only recomputation from per-flow probabilities, frozen thresholds/rules and truth manifest. Only recompute_check.json is written.",
    }
    write_json(run_dir / "recompute_check.json", result)
    print(json.dumps({"passed": all_ok, "n_checks": len(checks), "n_passed": result["n_passed"],
                      "failed": [c["check"] for c in checks if not c["passed"]]}, ensure_ascii=False))
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Protocol phase
# ---------------------------------------------------------------------------
def input_hashes(caps_list, extra=None):
    out = []
    for cap in caps_list:
        rec = {"split": cap["split"], "role": cap["role"], "capture": cap["capture"], "host": cap["host"],
               "phase": cap["phase"], "cache": relpath(cap["cache"]), "ref": relpath(cap["ref"])}
        if Path(cap["cache"]).exists():
            rec["cache_sha256"] = sha256_file(cap["cache"])
            rec["cache_bytes"] = Path(cap["cache"]).stat().st_size
        else:
            rec["cache_sha256"] = None
            rec["cache_note"] = "derived at execute from authorised pcap before validation inference"
        rec["ref_sha256"] = sha256_file(cap["ref"])
        rec["ref_bytes"] = Path(cap["ref"]).stat().st_size
        out.append(rec)
    for name, path in (extra or {}).items():
        out.append({"name": name, "path": relpath(path), "sha256": sha256_file(path), "bytes": Path(path).stat().st_size})
    return out


def protocol_phase(run_dir: Path, run_id: str, argv):
    """Write protocol.json (frozen rules) BEFORE any inference/test access."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    derived = victim7_normal_ext_cache(run_dir)
    caps = {
        "val": [
            {"split": "val", "capture": "new_machine7_attack", "host": 7, "phase": 0, "entity": "victim7",
             "cache": SHORT_CACHE / "new_machine7_attack_15.csv",
             "ref": LAB / "new_machine7_attack_predictions.csv", "role": "validation_attack"},
            {"split": "val", "capture": "new_machine7_normal_ext", "host": 7, "phase": 0, "entity": "victim7",
             "cache": derived,
             "ref": LAB / "new_machine7_normal_ext_predictions.csv", "role": "validation_normal_background"},
        ],
        "test_natural": [
            {"split": "test_natural", "capture": "new_machine8_attack", "host": 8, "phase": 0, "entity": "victim8",
             "cache": SHORT_CACHE / "new_machine8_attack_15.csv",
             "ref": LAB / "new_machine8_attack_predictions.csv", "role": "test_attack"},
            {"split": "test_natural", "capture": "new_machine8_normal_ext", "host": 8, "phase": 0, "entity": "victim8",
             "cache": SHORT_CACHE / "new_machine8_normal_ext_15.csv",
             "ref": LAB / "new_machine8_normal_ext_predictions.csv", "role": "test_normal_background"},
        ],
        "test_phase7": [
            {"split": "test_phase7", "capture": "new_machine8_attack", "host": 8, "phase": 7, "entity": "victim8",
             "cache": SHORT_CACHE / "new_machine8_attack_15_phase7.csv",
             "ref": LAB / "new_machine8_attack_predictions.csv", "role": "test_attack_offset7"},
            {"split": "test_phase7", "capture": "new_machine8_normal_ext", "host": 8, "phase": 7, "entity": "victim8",
             "cache": SHORT_CACHE / "new_machine8_normal_ext_15_phase7.csv",
             "ref": LAB / "new_machine8_normal_ext_predictions.csv", "role": "test_normal_background_offset7"},
        ],
    }
    all_caps = caps["val"] + caps["test_natural"] + caps["test_phase7"]
    extra_inputs = {
        "model_shadow15_v1": MODEL_PATH,
        "victim7_normal_ext_pcap": LAB / "new_machine7_normal_ext.pcap",
        "victim7_attack_pcap": LAB / "new_machine7_attack.pcap",
        "victim8_attack_pcap": LAB / "new_machine8_attack.pcap",
        "victim8_normal_ext_pcap": LAB / "new_machine8_normal_ext.pcap",
        "script_p1_3_events": Path(__file__).resolve(),
        "lab_eval_vm_short_windows": ROOT / "lab" / "eval_vm_short_windows.py",
        "lab_shadow15": ROOT / "lab" / "shadow15.py",
        "lab_live_monitor_multiclass": ROOT / "lab" / "live_monitor_multiclass.py",
        "lab_vm_multiclass_gnn": ROOT / "lab" / "vm_multiclass_gnn.py",
        "docs_103": ROOT / "docs" / "103-DeepSeek执行任务书-P1连续评估与在线验收.md",
    }
    inputs = input_hashes(all_caps, extra_inputs)
    protocol = {
        "protocol_id": f"p1_3_events_{run_id}",
        "run_id": run_id,
        "task": "P1-3 multi-class event alerting (docs/103 §P1-3)",
        "status": "frozen_before_inference",
        "created_at": now_iso(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timezone": TZ_NAME,
        "operator": "subagent p1-3-events",
        "scope": "Offline event-level evaluation of multi-class alerting vs legacy single-main-class baseline on existing authorised 15s VM caches; no new attacks, no model/weight changes, no live service/web/state changes, no existing file/result/dataset modification, no git commit/push.",
        "model": {
            "path": relpath(MODEL_PATH),
            "sha256": sha256_file(MODEL_PATH),
            "name": "shadow15_v1.pt",
            "architecture": "TemporalHeteroGAT (15s, 3-seed ensemble, mean softmax)",
            "seeds": SEEDS,
            "ensemble": "arithmetic mean of per-seed softmax probabilities; per-flow argmax for legacy baseline",
            "history_protocol": HISTORY_PROTOCOL,
            "history_steps": HISTORY_STEPS,
            "width_s": WIDTH,
            "weights_frozen": True,
            "source": "lab/shadow15.py::load(); trained on victim4-6 only; not retrained",
        },
        "data_roles": SOURCE_ROLES,
        "inputs": inputs,
        "derived_data_plan": {
            "victim7_normal_ext_15s_cache": {
                "reason": "short_window_v1 has new_machine7_attack_15.csv and new_machine7_normal_15.csv but no 15s cache for the authorised new_machine7_normal_ext.pcap (the victim8 normal_ext analogue).",
                "source_pcap": relpath(LAB / "new_machine7_normal_ext.pcap"),
                "source_pcap_sha256": sha256_file(LAB / "new_machine7_normal_ext.pcap"),
                "output": relpath(derived),
                "procedure": "same packet-slicing as lab/extract_vm_short_windows.py for width=15 (cipflowmeter flow session per 15s slot, packet timestamp, TZ=Asia/Shanghai); writes only inside this run dir; no existing cache modified",
                "built_at": "execute phase, before validation inference; hash recorded in manifest.json",
                "fallback_if_missing_or_failed": "stop and report failure; do not substitute victim7 normal (10min) silently",
            }
        },
        "truth_definition": {
            "source": "reference labeled minutes in new_machine7_attack_predictions.csv / new_machine8_attack_predictions.csv (columns timestamp,y,label)",
            "event": "contiguous run of same-class reference-labeled minutes (y>0); event interval = [first_minute_start, last_minute_start+60s)",
            "per_capture_events": "victim7 and victim8 each have 3 one-minute labeled events (Scan, BruteForce, DoS/DDoS)",
            "not_used": "attack schedule JSON (has ~2s offsets) is NOT used to define truth; only to document capture context",
            "weak_labels": "No independent per-flow labels exist. Per-flow weak labels in flows_*.csv assign the labeled minute's class only to flows involving the attacker endpoint (192.168.64.3), and Normal to other flows in that minute; these are not independent flow labels and cannot validate same-group flow-level discrimination.",
            "entity": "victim7 monitoring object 192.168.64.15 for validation; victim8 monitoring object 192.168.64.17 for test. All events are on a single entity per split.",
        },
        "alerting_rule_new_default": {
            "classes": {"Scan": 1, "DoS/DDoS": 2, "BruteForce": 3},
            "normal_is_non_alert": True,
            "flow_support_floor": FLOW_SUPPORT_FLOOR,
            "flow_support_definition": "flow supports class c iff ensemble mean p_c >= 0.5; independent per class (a flow may support >1 class)",
            "window_score": "S_c(window) = sum_i p_{i,c} over all flows in the 15s window (probability mass)",
            "window_support": "U_c(window) = #{i: p_{i,c} >= 0.5}",
            "trigger": "class c triggers in a window iff S_c >= theta_c AND U_c >= m_c; each class independent; a window may trigger several different classes",
            "same_class_dedup": "all triggered windows of the same class in one active episode become one alert event; trigger windows are retained",
            "cross_window_merge": "same-class triggered windows whose starts differ by <= 30s merge (bridges at most one non-triggering 15s slot); only same class, never cross-class",
            "recovery": "2 consecutive non-triggering 15s slots (gap > 30s) close the class episode; a later trigger starts a new alert event",
            "event_span": "[first trigger window start, last trigger window end)",
        },
        "threshold_selection": {
            "data": "victim7 attack + victim7 normal_ext (phase0) ONLY; never test",
            "grid_theta": THETA_GRID,
            "grid_min_support": M_GRID,
            "required_positive_windows": "validation windows with >=1 weakly labelled class-c flow",
            "negative_windows": "validation windows not overlapping any class-c truth event",
            "neutral_windows": "windows inside a class-c truth event without weak class-c flows (neither required nor penalised)",
            "feasible": "all required positives trigger AND zero negative windows trigger",
            "margin": f"theta <= {MARGIN_FRAC}*min validation positive score AND m <= {MARGIN_FRAC}*min validation positive support",
            "selection": "among margin-feasible feasible candidates, maximise (m, theta); else among feasible maximise (min_pos_score-theta, min_pos_support-m)",
            "fallback": "if no validation positive window: class BLOCKED (no threshold tuning, no alerts); if no feasible (theta,m): class BLOCKED. No test labels or test outputs are ever used to tune or unblock a class.",
            "freeze": "thresholds.json written immediately after validation inference/selection and BEFORE test data is loaded or inferred; frozen_at timestamp + input/model/protocol hashes recorded in thresholds.json",
        },
        "matching_rule": {
            "class_and_entity": "same alert class and same monitoring entity required",
            "temporal": f"eligible iff temporal overlap > 0 OR gap <= {GRACE_S}s (grace = one 15s window); primary grace={GRACE_S}s, sensitivity grace=0 and grace=30s reported",
            "one_to_one": "one alert matches at most one truth event; one truth event matched by at most one alert; per class/entity maximum-cardinality then maximum total overlap then minimum total gap matching (deterministic DP, tie-break lexicographic)",
            "duplicate_alert": "unmatched alert of the same class/entity eligible for a truth event that is already matched; counted as FP and reported separately as duplicate_alerts",
            "miss": "truth event with no matched alert",
        },
        "legacy_baseline": {
            "definition": "lab/live_monitor_multiclass.py::summarize_window: single-flow trigger (any flow with argmax != Normal) and single main class per window (argmax of attack flow counts); one alert per triggered window, no min support / per-class threshold / dedup / merge",
            "evaluation": "raw legacy alerts matched with the same one-to-one rule (legacy_raw). Additionally legacy_merged applies the same merge/recovery to legacy main-class windows as a sensitivity analysis isolating post-processing.",
            "comparison": "same truth events, same splits, same matching grace, same hours denominators",
        },
        "metrics_definitions": {
            "per_class": "TP truth events of class matched; FP unmatched alerts of class; FN unmatched truth events of class; precision=TP/(TP+FP); recall=TP/(TP+FN); F1; duplicate_alerts; false alarms per hour",
            "overall": "micro sums across Scan, DoS/DDoS, BruteForce",
            "false_alarms_per_hour_primary": "all unmatched alerts / effective_observation_hours (all evaluated non-empty windows * 15s / 3600)",
            "false_alarms_per_hour_normal_only": "unmatched alerts on normal background / normal_only_observation_hours (windows without any weak attack flow * 15s / 3600); reported separately",
            "latency_primary": "truth event start -> first correct alert window end (window close; signed, can be negative if alert starts before truth); also report start->first alert window start",
            "latency_percentiles": "nearest-rank P50/P95 over hit events per class and overall (small n: 3 events/class; interpret with care)",
            "page_visible": "NA: offline replay has NO browser display receipts; page-visible P50/P95 explicitly null and missing receipt count reported; not fabricated",
            "weak_flow_level": "auxiliary only, from minute-derived weak labels; cannot validate same-group flow-level discrimination",
        },
        "denominators": {
            "effective_observation_hours": "evaluated non-empty 15s windows * 15s / 3600 (all splits; includes truth-event windows)",
            "normal_only_observation_hours": "evaluated non-empty 15s windows with zero weak attack flows * 15s / 3600",
            "empty_or_missing_windows": "caches contain flows only; no inference is run on absent windows; they are not counted as normal or as alerts. coverage.csv reports present vs grid slots.",
        },
        "splits": {
            "val": "victim7 attack (phase0) + victim7 normal_ext (phase0); used for threshold selection only; not reported as test",
            "test_natural": "victim8 attack + victim8 normal_ext, natural 15s alignment (phase0); evaluated once after freeze",
            "test_phase7": "victim8 attack + victim8 normal_ext, +7s window start offset (phase7); evaluated once after freeze; same truth events",
        },
        "exclusions": [
            "No new attacks; only existing authorised offline data/caches and the authorised new_machine7_normal_ext.pcap for the missing validation 15s cache.",
            "Live 30-minute normal-only P1-2 acceptance run is NOT integrated into this alert engine and not used here; it has no attack truth.",
            "No warmup exclusion: history starts empty per capture; earliest attack capture windows have <60 prior slots (documented in real_data_cases).",
            "per-capture history reset: normal_ext and attack captures are processed separately (the established eval_vm_short_windows.capture protocol), not as one continuous stream.",
            "No browser display receipts exist for offline replay; page-visible latency is NA.",
            "No independent per-flow labels; weak flow-level metrics are auxiliary and not evidence of same-group flow discrimination.",
        ],
        "test_tuning_guard": "Test (victim8) is loaded/inferred only after thresholds.json exists. Any failure after test starts is recorded in manifest.json and requires a NEW run dir; the test is not re-run to tune rules.",
        "failure_policy": "Record failures/retries in manifest.json; do not overwrite existing run dirs; do not tune on test.",
        "commands": {
            "protocol": " ".join([sys.executable, "-B", str(Path(__file__).resolve())] + argv),
            "execute": " ".join([sys.executable, "-B", str(Path(__file__).resolve()), "--phase", "execute", "--run-dir", str(run_dir)]),
            "check": " ".join([sys.executable, "-B", str(Path(__file__).resolve()), "--phase", "check", "--run-dir", str(run_dir)]),
            "boundary_only": " ".join([sys.executable, "-B", str(Path(__file__).resolve()), "--phase", "boundary"]),
        },
        "environment": {
            "git": git_snapshot(),
            "software": software_info(),
            "hardware": {"platform": platform.platform(), "machine": platform.machine()},
            "torch_threads": 2,
        },
        "protocol_written_at": now_iso(),
        "rules_frozen": True,
    }
    write_json(run_dir / "protocol.json", protocol)
    write_json(run_dir / "timeline.json", {
        "run_id": run_id,
        "protocol_written_at": protocol["created_at"],
        "protocol_command": " ".join([sys.executable, "-B", str(Path(__file__).resolve())] + argv),
        "stages": [{"stage": "protocol_written", "at": protocol["created_at"]}],
    })
    return protocol


# ---------------------------------------------------------------------------
# Execute phase
# ---------------------------------------------------------------------------
def execute_phase(run_dir: Path, argv):
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415
    run_dir = Path(run_dir)
    if not (run_dir / "protocol.json").exists():
        raise RuntimeError("protocol.json missing; run --phase protocol first")
    if (run_dir / "thresholds.json").exists() or (run_dir / "event_metrics.json").exists():
        raise RuntimeError("run dir already executed (thresholds.json/event_metrics.json exists); refusing overwrite")
    protocol = read_json(run_dir / "protocol.json")
    timeline = read_json(run_dir / "timeline.json")
    failures = []
    started = now_iso()
    t_start = time.time()
    timeline["stages"].append({"stage": "execute_started", "at": started})
    timeline["execute_command"] = " ".join([sys.executable, "-B", str(Path(__file__).resolve())] + argv)

    def stage(name, **kw):
        rec = {"stage": name, "at": now_iso()}
        rec.update(kw)
        timeline["stages"].append(rec)
        write_json(run_dir / "timeline.json", timeline)
        return rec

    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / "lab"))
    import live_monitor_multiclass as lm  # noqa: PLC0415
    import vm_multiclass_gnn as vm  # noqa: PLC0415

    # --- derived cache + inputs ---
    stage("derive_cache_start")
    ensure_victim7_normal_ext_cache(run_dir, failures)
    stage("derive_cache_done", cache=relpath(victim7_normal_ext_cache(run_dir)),
          cache_sha256=sha256_file(victim7_normal_ext_cache(run_dir)),
          cache_rows=sum(1 for _ in open(victim7_normal_ext_cache(run_dir), "r", encoding="utf-8")) - 1)
    caps = capture_specs(run_dir)
    input_records = []
    for split, cl in caps.items():
        for cap in cl:
            input_records.append({
                "split": split, "role": cap["role"], "capture": cap["capture"], "host": int(cap["host"]),
                "phase": int(cap["phase"]), "cache": relpath(cap["cache"]), "cache_sha256": sha256_file(cap["cache"]),
                "cache_bytes": Path(cap["cache"]).stat().st_size,
                "ref": relpath(cap["ref"]), "ref_sha256": sha256_file(cap["ref"]),
                "ref_bytes": Path(cap["ref"]).stat().st_size,
            })
    input_records.append({"path": relpath(MODEL_PATH), "sha256": sha256_file(MODEL_PATH),
                          "bytes": MODEL_PATH.stat().st_size, "role": "frozen shadow15_v1.pt"})
    input_records.append({"path": relpath(LAB / "new_machine7_normal_ext.pcap"),
                          "sha256": sha256_file(LAB / "new_machine7_normal_ext.pcap"),
                          "bytes": (LAB / "new_machine7_normal_ext.pcap").stat().st_size,
                          "role": "source pcap of derived validation normal_ext 15s cache"})
    write_json(run_dir / "inputs.json", {"written_at": now_iso(), "inputs": input_records,
                                         "protocol_sha256": sha256_file(run_dir / "protocol.json")})

    # --- load frozen model ---
    import shadow15  # noqa: PLC0415
    stage("model_load_start")
    bundle = shadow15.load()
    saved = torch.load(MODEL_PATH, weights_only=True, map_location="cpu")
    models_meta = {"seeds": [int(s) for s in saved.get("seeds", SEEDS)],
                   "config": saved.get("config"), "history_protocol": saved.get("history_protocol"),
                   "history_steps": saved.get("history_steps"),
                   "model_sha256": sha256_file(MODEL_PATH),
                   "n_weights": len(saved.get("weights", [])),
                   "n_models_loaded": len(bundle[1])}
    stage("model_load_done", model=models_meta)
    if models_meta["seeds"] != SEEDS:
        raise RuntimeError(f"model seeds mismatch: {models_meta['seeds']}")
    if models_meta["n_models_loaded"] != len(SEEDS):
        raise RuntimeError("model ensemble size mismatch")

    # --- validation inference (before test is touched) ---
    stage("validation_inference_start")
    flows_val, wins_val = infer_split("val", caps["val"], bundle, models_meta, run_dir, failures)
    stage("validation_inference_done", n_flows=int(len(flows_val)), n_windows=int(len(wins_val)),
          n_captures=len(caps["val"]))
    val_truth = build_truth_events("new_machine7_attack", LAB / "new_machine7_attack_predictions.csv",
                                   "V7", "victim7", "val", pd)

    # --- threshold selection + freeze (test not loaded yet) ---
    stage("threshold_selection_start")
    thresholds_sel, grid_rows = select_thresholds(wins_val, val_truth, pd)
    frozen_at = now_iso()
    thresholds = {
        "run_id": protocol["run_id"],
        "protocol_sha256": sha256_file(run_dir / "protocol.json"),
        "model_sha256": models_meta["model_sha256"],
        "model": {"path": relpath(MODEL_PATH), "seeds": SEEDS, "ensemble": "mean softmax"},
        "history_protocol": HISTORY_PROTOCOL, "history_steps": HISTORY_STEPS, "width_s": WIDTH,
        "frozen_at": frozen_at,
        "frozen_before_test_inference": True,
        "test_touched_before_freeze": False,
        "flow_support_floor": FLOW_SUPPORT_FLOOR,
        "score_definition": "S_c(window)=sum_i p_{i,c}; support U_c=#{i: p_{i,c}>=0.5}",
        "trigger_rule": "S_c>=theta_c AND U_c>=m_c (independent per class)",
        "event_rules": {
            "same_class_dedup": True, "cross_window_merge_gap_s": MERGE_GAP_S,
            "recovery_consecutive_nontrigger_windows": RECOVERY_WINDOWS,
            "max_bridged_missed_windows": 1, "multi_class_per_window": True,
            "event_span": "[first_trigger_window_start, last_trigger_window_end)",
        },
        "matching_rules": {
            "same_entity_and_class": True, "overlap_gt_zero_or_gap_le_s": GRACE_S,
            "one_to_one": True, "algorithm": "per class/entity max-cardinality, max overlap, min gap (DP); lexicographic tie-break",
        },
        "selection_procedure": protocol["threshold_selection"],
        "classes": thresholds_sel,
        "validation_inputs": [r for r in input_records if r.get("split") == "val"],
        "validation_truth_event_ids": [e["event_id"] for e in val_truth],
        "hashes": {
            "protocol_sha256": sha256_file(run_dir / "protocol.json"),
            "model_sha256": models_meta["model_sha256"],
            "flows_val_sha256": sha256_file(run_dir / "flows_val.csv"),
            "validation_truth_ref_sha256": sha256_file(LAB / "new_machine7_attack_predictions.csv"),
            "validation_normal_ext_ref_sha256": sha256_file(LAB / "new_machine7_normal_ext_predictions.csv"),
            "derived_victim7_normal_ext_15s_sha256": sha256_file(victim7_normal_ext_cache(run_dir)),
            "victim7_attack_15s_sha256": sha256_file(SHORT_CACHE / "new_machine7_attack_15.csv"),
        },
        "note": "Thresholds/rules selected on victim7 validation only. Test (victim8) caches were not loaded before this file was written. If a class had no validation positives or no feasible grid point, it is blocked (theta=null) and no alerts are emitted for it; no test tuning.",
    }
    write_json(run_dir / "thresholds.json", thresholds)
    write_rows_csv(run_dir / "validation_selection_grid.csv", grid_rows)
    timeline["thresholds_frozen_at"] = frozen_at
    stage("thresholds_frozen", thresholds_sha256=sha256_file(run_dir / "thresholds.json"),
          selected={k: {"theta": v["theta"], "min_support": v["min_support"],
                        "blocked": v["blocked"], "mode": v["selection_mode"]} for k, v in thresholds_sel.items()})
    # write validation window scores with trigger decisions (after selection)
    wins_val = apply_triggers(wins_val, thresholds)
    wins_val.to_csv(run_dir / "window_scores_val.csv", index=False)

    # --- test inference (after freeze) ---
    timeline["test_inference_started_at"] = now_iso()
    stage("test_inference_start")
    flows_tn, wins_tn = infer_split("test_natural", caps["test_natural"], bundle, models_meta, run_dir, failures)
    flows_tp, wins_tp = infer_split("test_phase7", caps["test_phase7"], bundle, models_meta, run_dir, failures)
    stage("test_inference_done", test_natural={"flows": int(len(flows_tn)), "windows": int(len(wins_tn))},
          test_phase7={"flows": int(len(flows_tp)), "windows": int(len(wins_tp))})
    test_truth = build_truth_events("new_machine8_attack", LAB / "new_machine8_attack_predictions.csv",
                                    "V8", "victim8", "test_natural;test_phase7", pd)

    # --- ground truth manifest ---
    truth_all = val_truth + test_truth
    write_rows_csv(run_dir / "ground_truth_manifest.csv", truth_all, TRUTH_FIELDS)
    truth_by_split = {"val": val_truth, "test_natural": test_truth, "test_phase7": test_truth}

    # --- build alerts + evaluate all systems/splits ---
    stage("evaluation_start")
    wins = {"val": wins_val, "test_natural": wins_tn, "test_phase7": wins_tp}
    wins = {s: apply_triggers(df, thresholds) for s, df in wins.items()}
    for s, df in wins.items():
        if s != "val":
            df.to_csv(run_dir / f"window_scores_{s}.csv", index=False)
    split_results = {}
    for split in ("val", "test_natural", "test_phase7"):
        entity = "victim7" if split == "val" else "victim8"
        df, new_alerts, legacy_raw, legacy_merged = build_alerts_for_split(split, wins[split], entity, thresholds)
        wins[split] = df
        truth = truth_by_split[split]
        hours = len(df) * WIDTH / 3600.0
        normal_hours = int(((df["weak_n_scan"] + df["weak_n_dos"] + df["weak_n_brute"]) == 0).sum()) * WIDTH / 3600.0
        ev_new = evaluate_system(truth, new_alerts, GRACE_S, hours, normal_hours, split, "new_default")
        ev_lr = evaluate_system(truth, legacy_raw, GRACE_S, hours, normal_hours, split, "legacy_raw")
        ev_lm = evaluate_system(truth, legacy_merged, GRACE_S, hours, normal_hours, split, "legacy_merged")
        split_results[split] = {
            "new_alerts": new_alerts, "legacy_raw": legacy_raw, "legacy_merged": legacy_merged,
            "eval_new": ev_new, "eval_lr": ev_lr, "eval_lm": ev_lm,
            "hours": hours, "normal_hours": normal_hours,
        }
        for system, alerts, fname in [
            ("new_default", new_alerts, f"alerts_{split}.csv"),
            ("legacy_raw", legacy_raw, f"alerts_legacy_raw_{split}.csv"),
            ("legacy_merged", legacy_merged, f"alerts_legacy_merged_{split}.csv"),
        ]:
            write_rows_csv(run_dir / fname, alerts_to_rows(alerts, system, split), ALERT_FIELDS)
    # event_matches files (primary new default; legacy raw/merged for comparison)
    for system, fname in [("new_default", "event_matches.csv"),
                          ("legacy_raw", "event_matches_legacy_raw.csv"),
                          ("legacy_merged", "event_matches_legacy_merged.csv")]:
        rows = []
        for split in ("val", "test_natural", "test_phase7"):
            ev = split_results[split]["eval_new" if system == "new_default" else ("eval_lr" if system == "legacy_raw" else "eval_lm")]
            rows.extend(match_rows(system, split, ev))
        write_rows_csv(run_dir / fname, rows, MATCH_FIELDS)
    stage("evaluation_matching_done")

    # --- coverage ---
    cov_rows = []
    for split in ("val", "test_natural", "test_phase7"):
        df = wins[split]
        for capture, g in df.groupby("capture", sort=False):
            g = g.sort_values("window_start")
            first, last = int(g["window_start"].min()), int(g["window_start"].max())
            grid = int((last - first) // WIDTH) + 1
            present = int(len(g))
            cov_rows.append({
                "split": split, "capture": capture, "entity": g["entity"].iloc[0],
                "phase": int(g["phase"].iloc[0]),
                "first_window_start_iso": epoch_to_iso(first), "last_window_end_iso": epoch_to_iso(last + WIDTH),
                "grid_slots": grid, "present_nonempty_windows": present,
                "missing_or_empty_slots": grid - present,
                "coverage_present_over_grid": round(present / grid, 6) if grid else None,
                "span_s": int((last + WIDTH) - first),
                "present_window_seconds": present * WIDTH,
                "effective_observation_hours": round(present * WIDTH / 3600.0, 6),
                "windows_with_weak_attack_flows": int(((g["weak_n_scan"] + g["weak_n_dos"] + g["weak_n_brute"]) > 0).sum()),
                "normal_only_windows": int(((g["weak_n_scan"] + g["weak_n_dos"] + g["weak_n_brute"]) == 0).sum()),
                "note": "grid slots are enumerated between first and last present window; missing/empty slots were not inferred and are neither normal nor alerts",
            })
    write_rows_csv(run_dir / "coverage.csv", cov_rows)
    stage("coverage_done")

    # --- boundary tests ---
    bt = run_boundary_tests()
    write_json(run_dir / "boundary_tests.json", bt)
    write_rows_csv(run_dir / "boundary_tests.csv", [
        {"test": t["test"], "description": t["description"], "n_checks": len(t["checks"]),
         "n_passed": sum(1 for c in t["checks"] if c["passed"]), "passed": t["passed"]}
        for t in bt["tests"]
    ])
    stage("boundary_tests_done", n_tests=bt["n_tests"], n_passed=bt["n_passed"])

    # --- weak flow-level auxiliary metrics ---
    def weak_flow_metrics(flows):
        out = {"note": "auxiliary weak-label flow metrics from minute-derived labels; NOT independent flow labels; cannot validate same-group discrimination",
               "n_flows": int(len(flows)), "accuracy": float((flows["pred"] == flows["y_weak"]).mean()),
               "per_class": {}}
        for cid in range(4):
            sub = flows[flows["y_weak"] == cid]
            tp = int(((sub["pred"] == cid)).sum())
            pred_c = flows[flows["pred"] == cid]
            out["per_class"][CLASS_NAMES[cid]] = {
                "support": int(len(sub)),
                "recall": (tp / len(sub)) if len(sub) else None,
                "precision": (float((pred_c["y_weak"] == cid).mean()) if len(pred_c) else None),
                "predicted": int(len(pred_c)),
            }
        return out

    weak_flows = {"val": weak_flow_metrics(flows_val), "test_natural": weak_flow_metrics(flows_tn),
                  "test_phase7": weak_flow_metrics(flows_tp)}

    # --- metrics assembly ---
    def slim_eval(ev):
        return {
            "system": ev["system"], "split": ev["split"], "grace_s": ev["grace_s"],
            "observation_hours": ev["observation_hours"], "normal_only_hours": ev["normal_only_hours"],
            "per_class": ev["per_class"], "overall": ev["overall"],
            "hits": ev["hits"], "misses": ev["misses"],
            "false_positives": ev["false_positives"], "duplicates": ev["duplicates"],
            "page_visible": ev["page_visible"],
        }

    def pooled(system_key, ev_key):
        """Pool natural + phase7 counts (two alignments of same truth; NOT independent)."""
        parts = [split_results[s][ev_key] for s in ("test_natural", "test_phase7")]
        hours = sum(p["observation_hours"] for p in parts)
        normal_hours = sum(p["normal_only_hours"] for p in parts)
        rows = []
        for p in parts:
            rows.extend(p["hits"])
        per_class = {}
        for name in [ALERT_NAMES[c] for c in ALERT_IDS]:
            tp = sum(p["per_class"][name]["tp"] for p in parts)
            fp = sum(p["per_class"][name]["fp"] for p in parts)
            fn = sum(p["per_class"][name]["fn"] for p in parts)
            dup = sum(p["per_class"][name]["duplicate_alerts"] for p in parts)
            prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
            lat_end = [v for p in parts for v in p["per_class"][name]["latency_first_alert_window_end_s"]]
            per_class[name] = {
                "truth_events": sum(p["per_class"][name]["truth_events"] for p in parts),
                "alerts": sum(p["per_class"][name]["alerts"] for p in parts),
                "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec,
                "f1": (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and prec + rec > 0) else None,
                "false_alarms_per_hour": _ratio(fp, hours),
                "duplicate_alerts": dup,
                "latency_first_alert_window_end_p50_s": percentile_nearest_rank(lat_end, 0.50),
                "latency_first_alert_window_end_p95_s": percentile_nearest_rank(lat_end, 0.95),
            }
        tp = sum(p["overall"]["tp"] for p in parts)
        fp = sum(p["overall"]["fp"] for p in parts)
        fn = sum(p["overall"]["fn"] for p in parts)
        prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        lat_end = [v for p in parts for v in p["overall"]["latency_first_alert_window_end_s"]]
        return {
            "note": "pooled natural+phase7 alignments of the SAME victim8 truth events (not independent observations); provided for compact comparison only",
            "observation_hours": hours, "normal_only_hours": normal_hours,
            "per_class": per_class,
            "overall": {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec,
                        "f1": (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and prec + rec > 0) else None,
                        "false_alarms_per_hour": _ratio(fp, hours),
                        "duplicate_alerts": sum(p["overall"]["duplicate_alerts"] for p in parts),
                        "latency_first_alert_window_end_p50_s": percentile_nearest_rank(lat_end, 0.50),
                        "latency_first_alert_window_end_p95_s": percentile_nearest_rank(lat_end, 0.95)},
        }

    # matching sensitivity (grace=0, grace=30) for new default and legacy raw
    sensitivity = {}
    for g in (0, 30):
        sensitivity[f"grace_{g}s"] = {}
        for split in ("test_natural", "test_phase7"):
            truth = truth_by_split[split]
            hours = split_results[split]["hours"]
            nh = split_results[split]["normal_hours"]
            sensitivity[f"grace_{g}s"][split] = {
                "new_default": slim_eval(evaluate_system(truth, split_results[split]["new_alerts"], g, hours, nh, split, "new_default")),
                "legacy_raw": slim_eval(evaluate_system(truth, split_results[split]["legacy_raw"], g, hours, nh, split, "legacy_raw")),
            }

    comparison = {}
    for split in ("test_natural", "test_phase7"):
        comparison[split] = {}
        for name in [ALERT_NAMES[c] for c in ALERT_IDS]:
            row = {}
            for key, ev_key in [("new_default", "eval_new"), ("legacy_raw", "eval_lr"), ("legacy_merged", "eval_lm")]:
                pc = split_results[split][ev_key]["per_class"][name]
                row[key] = {k: pc[k] for k in ["tp", "fp", "fn", "precision", "recall", "false_alarms_per_hour",
                                               "duplicate_alerts", "latency_first_alert_window_end_p50_s",
                                               "latency_first_alert_window_end_p95_s"]}
            comparison[split][name] = row
        ov = {}
        for key, ev_key in [("new_default", "eval_new"), ("legacy_raw", "eval_lr"), ("legacy_merged", "eval_lm")]:
            o = split_results[split][ev_key]["overall"]
            ov[key] = {k: o[k] for k in ["truth_events", "alerts", "trigger_windows", "tp", "fp", "fn",
                                         "precision", "recall", "false_alarms_per_hour",
                                         "false_alarms_per_hour_normal_only", "duplicate_alerts",
                                         "latency_first_alert_window_end_p50_s",
                                         "latency_first_alert_window_end_p95_s"]}
        comparison[split]["overall"] = ov

    metrics = {
        "run_id": protocol["run_id"],
        "generated_at": now_iso(),
        "protocol_sha256": sha256_file(run_dir / "protocol.json"),
        "thresholds_sha256": sha256_file(run_dir / "thresholds.json"),
        "model": {"path": relpath(MODEL_PATH), "sha256": models_meta["model_sha256"], "seeds": SEEDS,
                  "ensemble": "mean softmax", "history_protocol": HISTORY_PROTOCOL, "history_steps": HISTORY_STEPS},
        "definitions": {
            "event_truth": protocol["truth_definition"],
            "alert_rule": protocol["alerting_rule_new_default"],
            "thresholds": {k: {"theta": v["theta"], "min_support": v["min_support"], "blocked": v["blocked"],
                               "mode": v["selection_mode"]} for k, v in thresholds["classes"].items()},
            "matching": protocol["matching_rule"],
            "denominators": protocol["denominators"],
            "latency": protocol["metrics_definitions"]["latency_primary"],
            "page_visible": protocol["metrics_definitions"]["page_visible"],
        },
        "observation": {
            split: {
                "windows": int(len(wins[split])),
                "effective_observation_hours": split_results[split]["hours"],
                "normal_only_observation_hours": split_results[split]["normal_hours"],
                "windows_with_weak_attack_flows": int(((wins[split]["weak_n_scan"] + wins[split]["weak_n_dos"] + wins[split]["weak_n_brute"]) > 0).sum()),
                "normal_only_windows": int(((wins[split]["weak_n_scan"] + wins[split]["weak_n_dos"] + wins[split]["weak_n_brute"]) == 0).sum()),
            }
            for split in ("val", "test_natural", "test_phase7")
        },
        "new_default": {
            "val": slim_eval(split_results["val"]["eval_new"]),
            "test_natural": slim_eval(split_results["test_natural"]["eval_new"]),
            "test_phase7": slim_eval(split_results["test_phase7"]["eval_new"]),
            "test_pooled_two_alignments": pooled("new_default", "eval_new"),
        },
        "legacy_raw": {
            "val": slim_eval(split_results["val"]["eval_lr"]),
            "test_natural": slim_eval(split_results["test_natural"]["eval_lr"]),
            "test_phase7": slim_eval(split_results["test_phase7"]["eval_lr"]),
            "test_pooled_two_alignments": pooled("legacy_raw", "eval_lr"),
        },
        "legacy_merged": {
            "val": slim_eval(split_results["val"]["eval_lm"]),
            "test_natural": slim_eval(split_results["test_natural"]["eval_lm"]),
            "test_phase7": slim_eval(split_results["test_phase7"]["eval_lm"]),
            "test_pooled_two_alignments": pooled("legacy_merged", "eval_lm"),
        },
        "comparison": comparison,
        "comparison_note": "Same truth events, splits, grace=15s, hours. new_default = per-class independent scores+thresholds+min support+dedup+merge+recovery; legacy_raw = one alert per trigger window with single main class; legacy_merged = legacy main-class windows with same merge/recovery (sensitivity).",
        "matching_sensitivity": sensitivity,
        "real_data_cases": real_data_cases(split_results, wins, truth_by_split),
        "weak_flow_level": weak_flows,
        "page_visible": {
            "status": "NA",
            "reason": "Offline replay of saved 15s caches has no browser/display receipts (display_log.jsonl displayed_at). Page-visible latency cannot be computed; not fabricated.",
            "display_receipts_received": 0,
            "missing_receipts_note": "One missing receipt per hit event across new_default and legacy systems; see per-split page_visible missing_receipts for new_default hits.",
            "by_split_new_default": {s: slim_eval(split_results[s]["eval_new"])["page_visible"] for s in split_results},
            "page_visible_latency_p50_s": None,
            "page_visible_latency_p95_s": None,
        },
        "boundary_tests_summary": {"n_tests": bt["n_tests"], "n_passed": bt["n_passed"], "all_passed": bt["all_passed"]},
        "caveats": [
            "Very small event support: each capture has 3 one-minute truth events (one per class); victim8 natural and phase7 reuse the same truth events under two alignments. Do not over-interpret precision/recall or P50/P95.",
            "No independent per-flow labels; weak flow-level metrics cannot validate same-group flow-level discrimination (current model predicts nearly identical probabilities for flows in the same communication group, per docs/94).",
            "Offline replay has no browser display receipts; page-visible latency is NA. Latency here is truth start -> first correct alert window close, a window-level offline quantity, not page-visible latency.",
            "Per-capture history resets; attack captures begin with empty history and have <60 prior slots before the first truth event. normal_ext and attack captures are not one continuous stream.",
            "Phase7 offset windows straddle truth-minute boundaries (e.g. 15:34:52 window contains both BruteForce and DoS/DDoS weak flows); event truth is the minute-derived event, not an independent flow label.",
            "Threshold selection used victim7 only. If a class is blocked in thresholds.json, no alerts are emitted for it; see thresholds.json.",
            "The live 30-minute normal-only P1-2 acceptance run is separate and was NOT integrated into this alert engine; it has no attack truth and is not used here.",
        ],
    }
    write_json(run_dir / "event_metrics.json", metrics)
    stage("evaluation_done")

    # --- README ---
    readme = make_readme(run_dir, protocol, thresholds, metrics)
    (run_dir / "README.md").write_text(readme, encoding="utf-8")

    # --- manifest ---
    ended = now_iso()
    output_files = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            output_files.append({"path": str(p.relative_to(run_dir)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    manifest = {
        "run_id": protocol["run_id"],
        "status": "ok",
        "started_at": protocol["created_at"],
        "executed_at": started,
        "ended_at": ended,
        "elapsed_s": round(time.time() - t_start, 2),
        "commands": [
            {"phase": "protocol", "argv": timeline.get("protocol_command"), "recorded_at": protocol["created_at"]},
            {"phase": "execute", "argv": timeline.get("execute_command"), "recorded_at": started},
        ],
        "environment": {"git": git_snapshot(), "software": software_info(),
                        "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                                     "memory_bytes": software_info().get("memory_bytes"),
                                     "cpu": software_info().get("cpu")},
                        "torch_threads": 2},
        "timeline": timeline,
        "thresholds_frozen_at": timeline.get("thresholds_frozen_at"),
        "test_inference_started_at": timeline.get("test_inference_started_at"),
        "freeze_before_test": bool(timeline.get("thresholds_frozen_at") and timeline.get("test_inference_started_at")
                                   and timeline["thresholds_frozen_at"] <= timeline["test_inference_started_at"]),
        "model": models_meta,
        "inputs": input_records,
        "outputs": output_files,
        "failures": failures,
        "retries": [],
        "exit_code": 0,
        "notes": [
            "Protocol written before any inference; thresholds.json written after validation selection and before test caches were loaded.",
            "victim7 normal_ext 15s cache derived from authorised pcap inside this run dir; existing caches untouched.",
            "No existing files/results/datasets modified; no git commit/push; live service/web/state untouched.",
        ],
    }
    write_json(run_dir / "manifest.json", manifest)
    return manifest


def make_readme(run_dir, protocol, thresholds, metrics):
    lines = []
    lines.append(f"# P1-3 multi-class event alerting — run `{protocol['run_id']}`")
    lines.append("")
    lines.append("Offline evaluation on existing authorised 15s VM caches with frozen `shadow15_v1.pt` (3-seed ensemble). No new attacks, no weight/live/web/state changes.")
    lines.append("")
    lines.append("## Pre-registered rules")
    lines.append("- Alert classes: Scan, DoS/DDoS, BruteForce; Normal is non-alert.")
    lines.append("- Per-flow ensemble mean probabilities; per class: score S_c = sum_i p_{i,c}, support U_c = #{i: p_{i,c} >= 0.5}.")
    lines.append("- Trigger: S_c >= theta_c AND U_c >= m_c, independent per class (one window may emit multiple classes).")
    lines.append("- Same-class dedup; cross-window merge when same-class triggers are <= 30s apart (bridges one missed 15s slot); 2 consecutive non-trigger slots recover/close the event.")
    lines.append("- Truth: contiguous runs of same-class reference-labeled minutes (one-minute events). No independent per-flow labels.")
    lines.append("- Matching: same class+entity; overlap > 0 or gap <= 15s; one-to-one max-cardinality/max-overlap matching; unmatched eligible alerts are duplicates (counted as FP and reported separately).")
    lines.append("")
    lines.append("## Frozen thresholds (selected on victim7 only)")
    lines.append("| Class | theta | min_support | blocked | mode |")
    lines.append("|---|---:|---:|---|---|")
    for name, v in thresholds["classes"].items():
        lines.append(f"| {name} | {v['theta']} | {v['min_support']} | {v['blocked']} | {v['selection_mode']} |")
    lines.append("")
    lines.append(f"Frozen at: {thresholds['frozen_at']} (before test inference: {thresholds['frozen_before_test_inference']})")
    lines.append("")
    lines.append("## Test event-level results (natural / phase7 offset)")
    for split in ("test_natural", "test_phase7"):
        ev = metrics["new_default"][split]
        old = metrics["legacy_raw"][split]
        lines.append(f"### {split}")
        lines.append("| Class | New TP/FP/FN | New P/R | New FA/h | New dup | Legacy RAW TP/FP/FN | Legacy P/R | Legacy FA/h | Legacy dup |")
        lines.append("|---|---|---|---:|---:|---|---|---:|---:|")
        for name in ("Scan", "DoS/DDoS", "BruteForce"):
            nc = ev["per_class"][name]
            lc = old["per_class"][name]
            lines.append(f"| {name} | {nc['tp']}/{nc['fp']}/{nc['fn']} | {fmt(nc['precision'])}/{fmt(nc['recall'])} | {fmt(nc['false_alarms_per_hour'])} | {nc['duplicate_alerts']} | {lc['tp']}/{lc['fp']}/{lc['fn']} | {fmt(lc['precision'])}/{fmt(lc['recall'])} | {fmt(lc['false_alarms_per_hour'])} | {lc['duplicate_alerts']} |")
        lines.append("")
    lines.append("## Latency (truth start -> first correct alert window close) and page-visible")
    for split in ("test_natural", "test_phase7"):
        ev = metrics["new_default"][split]
        lines.append(f"- {split}: new latency P50/P95 = {fmt(ev['overall']['latency_first_alert_window_end_p50_s'])} / {fmt(ev['overall']['latency_first_alert_window_end_p95_s'])} s; page-visible = {ev['page_visible']['status']} (receipts received {ev['page_visible']['display_receipts_received']}, missing {ev['page_visible']['missing_receipts']}).")
    lines.append("")
    lines.append("## Recompute (read-only)")
    lines.append("```bash")
    lines.append(f"cd '{ROOT}'")
    lines.append(f".venv/bin/python -B scripts/_p1_3_events.py --phase check --run-dir '{run_dir}'")
    lines.append("```")
    lines.append("`--phase check` recomputes truth from reference CSVs, window scores from per-flow probabilities, triggers from frozen thresholds, alert events, one-to-one matching and metrics, compares against saved outputs, and writes only `recompute_check.json`.")
    lines.append("")
    lines.append("## Key files")
    for f, d in [("protocol.json", "pre-registered protocol/rules/inputs"), ("thresholds.json", "frozen thresholds+selection"),
                 ("ground_truth_manifest.csv", "truth events (IDs/start/end/class)"), ("event_matches.csv", "new-default one-to-one matches"),
                 ("event_metrics.json", "per-class event metrics, legacy comparison, cases, caveats"),
                 ("boundary_tests.json", "synthetic logic tests"), ("flows_*.csv", "per-flow ensemble probabilities + weak labels"),
                 ("window_scores_*.csv", "per-window per-class score/support/trigger inputs"), ("alerts_*.csv", "alert events"),
                 ("coverage.csv", "observation coverage/hours"), ("manifest.json", "commands/hashes/failures")]:
        lines.append(f"- `{f}`: {d}")
    lines.append("")
    return "\n".join(lines) + "\n"


def fmt(x, nd=3):
    if x is None:
        return "NA"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


# ---------------------------------------------------------------------------
# Cache extraction mode (runs under .venv-lab: scapy + cicflowmeter only)
# ---------------------------------------------------------------------------
def extract_cache_mode(pcap, out, width=15, offset=0, name=""):
    os.environ["TZ"] = TZ_NAME
    time.tzset()
    import csv as _csv  # noqa: PLC0415
    from scapy.all import PcapReader, IP, TCP, UDP  # noqa: PLC0415
    from cicflowmeter.flow_session import generate_session_class  # noqa: PLC0415
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    session = None
    last = None
    handle = None
    n_packets = 0
    with PcapReader(str(pcap)) as reader:
        for packet in reader:
            if IP not in packet or (TCP not in packet and UDP not in packet):
                continue
            slot = (int(packet.time) - offset) // width
            if session is None:
                handle = tmp.open("w")
                session = generate_session_class("flow", os.devnull, None)()
                session.csv_writer = _csv.writer(handle)
                last = slot
            elif slot != last:
                session.garbage_collect(None)
                session = generate_session_class("flow", os.devnull, None)()
                session.csv_writer = _csv.writer(handle)
                last = slot
            session.on_packet_received(packet)
            n_packets += 1
    if session is not None:
        session.garbage_collect(None)
    if handle is not None:
        handle.close()
    tmp.replace(out)
    print(json.dumps({"name": name, "pcap": str(pcap), "out": str(out), "width": width,
                      "offset": offset, "packets": n_packets, "rows": sum(1 for _ in open(out, "r", encoding="utf-8")) - 1}))
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="P1-3 multi-class event alerting evaluation")
    parser.add_argument("--phase", default="all", choices=["protocol", "execute", "all", "check", "boundary"])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--extract-cache", nargs=2, metavar=("PCAP", "OUT"), default=None)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--name", default="")
    args = parser.parse_args(argv)

    if args.extract_cache:
        return extract_cache_mode(args.extract_cache[0], args.extract_cache[1], args.width, args.offset, args.name)

    if args.phase == "boundary":
        bt = run_boundary_tests()
        print(json.dumps({"n_tests": bt["n_tests"], "n_passed": bt["n_passed"], "all_passed": bt["all_passed"],
                          "failed": [t["test"] for t in bt["tests"] if not t["passed"]]}, ensure_ascii=False))
        return 0 if bt["all_passed"] else 1

    if args.phase == "check":
        if not args.run_dir:
            parser.error("--phase check requires --run-dir")
        return check_mode(Path(args.run_dir))

    if args.phase in ("protocol", "all"):
        if args.run_dir:
            run_dir = Path(args.run_dir)
            run_id = run_dir.name.replace("p1_3_events_", "")
        else:
            run_id = args.run_id or now_local().strftime("%Y%m%d_%H%M")
            run_dir = RESULTS_ROOT / f"p1_3_events_{run_id}"
        proto = protocol_phase(run_dir, run_id, argv)
        print(json.dumps({"phase": "protocol", "run_dir": str(run_dir), "protocol_written_at": proto["created_at"]}, ensure_ascii=False))
        if args.phase == "protocol":
            return 0
    if args.phase in ("execute", "all"):
        if not args.run_dir:
            parser.error("--phase execute requires --run-dir (or use --phase all)")
        run_dir = Path(args.run_dir)
        manifest = execute_phase(run_dir, argv)
        print(json.dumps({"phase": "execute", "run_dir": str(run_dir), "status": manifest["status"],
                          "ended_at": manifest["ended_at"], "elapsed_s": manifest["elapsed_s"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        # best-effort failure record in current run dir (never overwrites existing outputs)
        try:
            rd = None
            phase = None
            for i, a in enumerate(sys.argv):
                if a == "--run-dir" and i + 1 < len(sys.argv):
                    rd = Path(sys.argv[i + 1])
                if a == "--phase" and i + 1 < len(sys.argv):
                    phase = sys.argv[i + 1]
            if rd and rd.exists() and phase in ("execute", "all"):
                fpath = rd / "failure.json"
                if not fpath.exists():
                    write_json(fpath, {"failed_at": now_iso(), "error": repr(exc),
                                       "traceback": traceback.format_exc()[-8000:], "argv": sys.argv})
        except Exception:
            pass
        sys.exit(1)
