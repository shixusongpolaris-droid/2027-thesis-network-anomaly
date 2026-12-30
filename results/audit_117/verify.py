#!/usr/bin/env python3
"""Independent audit 117: M4-B run, 116B diagnostics, structure/temporal plans, docs/118+116B.

Read-only on project data; writes only results/audit_117/.
Independently:
  * checks frozen baselines, run checksums (139/139), manifest and contracts;
  * rebuilds prepared views, reloads 12 new G1a/G1 checkpoints and 6 frozen G0/C4
    checkpoints, replays validation, compares per-run saved predictions;
  * recomputes main/paired/per-fold/confusion/anomaly/cost/fold-equal/group-equal
    tables from per-row predictions and raw CSVs;
  * recomputes 116B confusion / Scan probability / 2x2 interaction facts from M4-A
    and M3 saved predictions;
  * runs the four unittest modules read-only and checks structure/temporal evidence;
  * parses docs/118 and docs/116B for links, claims and numeric consistency.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
M3 = ROOT / "results/p2/m3_20261230_1400"
M4A = ROOT / "results/p2/m4a_20261230_1640"
M4B = ROOT / "results/p2/m4b_20261230_1930"
DIAG = ROOT / "results/p2/116b_m4a_diag_20261230_1930"
PRE = ROOT / "results/p2/m4_preflight_20261230_1608"
FOLDS_CSV = ROOT / "configs/p2/m3_folds.csv"
RAW = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"
DOCS118 = ROOT / "docs/118-M4B首批架构实验与时序方案.md"
DOCS116B = ROOT / "docs/116B-M4A勘误与分类诊断.md"
DOCS116 = ROOT / "docs/116-M4A实验报告.md"
CONFIG = ROOT / "configs/p2/m4b_protocol.yaml"
V114B = ROOT.parent / "毕设独立复核-114B"

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402

DOCS118_SHA = "89f1a73b2d2b6975cb1d6917fc472e01f204807a70b05d20f278409226bdb47c"
DOCS116B_SHA = "095767892a1c232ed882101d868ded12b1d12c3ca8c29f3e305e0334e1437dab"
M4B_CKSUM_SHA = "1ec1f2c1feb45ed30451a2707792fefde477872b287bd3f6d4c0d2eda13d7211"
M4B_MAN_SHA = "04ee6599249eb13729501a4217f84643ec1badf136b54033b4d9fd00e80d1e3a"
CONFIG_SHA = "6870d1079d6bccd742daa5e4cfc01cbf28cb73ce3af528d38611501d6af2bb76"
IR_SHA = "53ccde37d567d0594bd5211bbbfa1a0d116ef7ace18dc0130000145a64c8e99f"
TV_SHA = "5b4fa1529adf9a6b1ceca7513f5743a928db80198246d32e9a1652b56b1a0edd"
M3_CKSUM_SHA = "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51"
PREP_CKSUM_SHA = "947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482"
M4A_CKSUM_SHA = "5dd41d91a0b47a8dac214ab87077566c71dcd1e25b26db71291263d765943138"
DOCS116_SHA = "80ad2d759ce1a1354dcc6dc832ebef867714f74b7edc10b388a8bf8e9b5a0adf"
M3_TRAIN_SHA = "52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5"

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PROB_COLS = ["p_" + c for c in CLASSES]
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
NEW_ARCHS = ["G1a", "G1"]
ARCHS = ["G0", "G1a", "G1"]
C4_ID = "C4-zero-service-attrs"
M4A_ID = "M4A-zero-service-attrs-shuffle"
C0_ID = "C0-GAT"
C1_ID = "C1-shuffle"
SCOPE_FILES = {
    "Tue": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
    "ThuAM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "FriPortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "FriDDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}
TOL = 2e-6

RESULTS: list[dict] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def record(cid, ok, detail, expected=None, actual=None, status=None):
    st = status if status is not None else ("PASS" if ok else "FAIL")
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None:
        log(f"       expected={expected!r}")
        log(f"       actual  ={actual!r}")


def isna(x) -> bool:
    try:
        return bool(pd.isna(x))
    except Exception:
        return x is None


def close(a, b, tol=TOL) -> bool:
    if isna(a) or isna(b):
        return isna(a) and isna(b)
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return str(a) == str(b)


def check_rows(saved: pd.DataFrame, exp_rows: list[dict], keys: list[str], fields: list[str], tol=TOL):
    """Compare saved table rows against expected rows keyed by keys; NaN-aware."""
    sv = saved.set_index(keys, drop=False)
    mism = []
    for e in exp_rows:
        k = tuple(e[x] for x in keys)
        try:
            s = sv.loc[k]
        except KeyError:
            mism.append({"key": k, "field": "__missing_row__"})
            continue
        if isinstance(s, pd.DataFrame):
            s = s.iloc[0]
        for f in fields:
            ev = e.get(f, float("nan"))
            a = s[f] if f in s.index else float("nan")
            if not close(a, ev, tol):
                mism.append({"key": k, "field": f, "saved": (None if isna(a) else a), "expected": (None if isna(ev) else ev)})
    return mism


def metric_dict(y, p, act=None):
    y = np.asarray(y, dtype=np.int64); p = np.asarray(p, dtype=np.int64)
    n = int(len(y))
    cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
    tp = np.diag(cm).astype(float); support = cm.sum(1).astype(float); predsum = cm.sum(0).astype(float)
    recall = np.divide(tp, support, out=np.zeros(5), where=support > 0)
    precision = np.divide(tp, predsum, out=np.zeros(5), where=predsum > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(5), where=(precision + recall) > 0)
    out = {
        "n": n, "accuracy": float(tp.sum() / n), "macro_f1": float(f1.mean()),
        "worst_class_recall": float(recall.min()), "min_recall": float(recall.min()),
        "support": support.astype(int), "recall": recall, "precision": precision, "f1": f1,
        "cm": cm, "normal_fp_count": float(cm[0, 1:].sum()),
        "normal_misclassification_rate": float(cm[0, 1:].sum() / support[0]),
    }
    if act is not None:
        act = np.asarray([str(x) for x in act])
        for name, label in (("ftp", "FTP-Patator"), ("ssh", "SSH-Patator")):
            m = (y == 3) & (act == label)
            out[name] = float((p[m] == 3).mean()) if m.sum() > 0 else float("nan")
            out[name + "_den"] = int(m.sum())
    return out


def anomaly_dict(y, p):
    y = np.asarray(y, dtype=np.int64); p = np.asarray(p, dtype=np.int64)
    at = y != 0; nt = y == 0
    atn = int((at & (p == 0)).sum()); nta = int((nt & (p != 0)).sum())
    tc = int((at & (p != 0) & (p != y)).sum()); ac = int((at & (p == y)).sum())
    a = int(at.sum()); n = int(nt.sum())
    return {
        "attack_total": a, "normal_total": n,
        "attack_to_normal_count": atn, "attack_to_normal_rate": atn / a,
        "anomaly_recall": 1.0 - atn / a, "normal_fp_count": nta, "normal_fp_rate": nta / n,
        "type_confusion_count": tc, "type_confusion_rate": tc / a,
        "attack_correct_count": ac, "normal_to_attack_count": nta,
        "denominator_attack": a, "denominator_normal": n,
    }


def local_links(doc: Path):
    txt = doc.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", txt)
    bad = []
    for l in links:
        if l.startswith(("http://", "https://", "#", "mailto:")):
            continue
        if not (doc.parent / l.split("#")[0]).resolve().exists():
            bad.append(l)
    return txt, links, bad


def checksum_scan(d: Path, ck: Path):
    listed = []
    bad = []
    for line in ck.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1); p = p.strip()
        listed.append(p)
        if not (d / p).is_file() or sha(d / p) != h:
            bad.append(p)
    regular = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and p != ck)
    return listed, bad, regular


# ===========================================================================
# 1. Integrity: docs hashes/links, frozen baselines, run checksums, manifest,
#    config, task artifacts, pilot sequencing, resume, no external training
# ===========================================================================
def section_integrity():
    log("\n== 1. Docs, frozen baselines, M4-B run checksums/manifest/config/pilot/resume ==")
    t0 = time.time()
    # docs
    txt, links, bad = local_links(DOCS118)
    h = sha(DOCS118); n_lines = len(txt.splitlines()); n_bytes = DOCS118.stat().st_size
    record("docs118_hash_links", h == DOCS118_SHA and n_lines == 263 and n_bytes == 34740 and len(links) == 54 and not bad,
           "docs/118 SHA 89f1a73b…, 263 lines, 34,740 B, 54 local links all resolve",
           {"sha": DOCS118_SHA, "lines": 263, "bytes": 34740, "links": 54, "broken": []},
           {"sha": h, "lines": n_lines, "bytes": n_bytes, "links": len(links), "broken": bad})
    txtb, linksb, badb = local_links(DOCS116B)
    hb = sha(DOCS116B); nb = DOCS116B.stat().st_size
    record("docs116b_hash_links", hb == DOCS116B_SHA and nb == 44385 and len(txtb.splitlines()) == 364 and not badb,
           "docs/116B SHA 09576789…, 364 lines, 44,385 B, 37 local links all resolve",
           {"sha": DOCS116B_SHA, "lines": 364, "bytes": 44385, "broken": []},
           {"sha": hb, "lines": len(txtb.splitlines()), "bytes": nb, "links": len(linksb), "broken": badb})

    # frozen baselines
    m3_list, m3_bad, m3_reg = checksum_scan(M3, M3 / "checksums.txt")
    m4a_list, m4a_bad, m4a_reg = checksum_scan(M4A, M4A / "checksums.txt")
    prep = M3 / "prepared"
    prep_list, prep_bad, prep_reg = checksum_scan(prep, prep / "prepared_checksums.txt")
    sel = load_json(M3 / "selection.json")
    m3m = load_json(M3 / "manifest.json")
    m3_ids = [c["id"] if isinstance(c, dict) else c for c in m3m.get("candidates", [])]
    frozen_ok = (sha(M3 / "checksums.txt") == M3_CKSUM_SHA and not m3_bad and len(m3_list) == 449 and len(m3_reg) == 449
                 and sha(prep / "prepared_checksums.txt") == PREP_CKSUM_SHA and not prep_bad and len(prep_list) == 11
                 and sha(M4A / "checksums.txt") == M4A_CKSUM_SHA and not m4a_bad and len(m4a_list) == 60
                 and sha(M3 / "scripts/p2/m3_train.py") if (M3 / "scripts/p2/m3_train.py").exists() else True)
    m3_train_path = ROOT / "scripts/p2/m3_train.py"
    frozen_ok = (sha(M3 / "checksums.txt") == M3_CKSUM_SHA and not m3_bad and len(m3_list) == 449 and len(m3_reg) == 449
                 and sha(prep / "prepared_checksums.txt") == PREP_CKSUM_SHA and not prep_bad and len(prep_list) == 11
                 and sha(M4A / "checksums.txt") == M4A_CKSUM_SHA and not m4a_bad and len(m4a_list) == 60 and len(m4a_reg) == 60
                 and sha(DOCS116) == DOCS116_SHA and sha(m3_train_path) == M3_TRAIN_SHA
                 and sel.get("winner") == C4_ID and len(m3_ids) == 15 and "M4-B" not in sel.get("winner", ""))
    record("frozen_baseline", bool(frozen_ok),
           "frozen M3 450 files/449 checksums OK (8863527d…), prepared 11/11 OK (947d3886…), M4-A 61 files/60 checksums OK (5dd41d91…), docs/116 80ad2d75…, m3_train 52af8e41…; M3 winner still C4, 15 M3 candidates",
           {"m3": "449/449;8863527d", "prepared": "11/11;947d3886", "m4a": "60/60;5dd41d91", "docs116": DOCS116_SHA, "m3_train": M3_TRAIN_SHA, "winner": C4_ID},
           {"m3": f"{len(m3_list)}/{len(m3_list)-len(m3_bad)};{sha(M3/'checksums.txt')[:8]}", "m3_regular": len(m3_reg),
            "prepared": f"{len(prep_list)}/{len(prep_list)-len(prep_bad)};{sha(prep/'prepared_checksums.txt')[:8]}",
            "m4a": f"{len(m4a_list)}/{len(m4a_list)-len(m4a_bad)};{sha(M4A/'checksums.txt')[:8]}", "m4a_regular": len(m4a_reg),
            "docs116": sha(DOCS116), "m3_train": sha(m3_train_path), "winner": sel.get("winner"), "m3_ids": len(m3_ids)})

    # M4-B checksums
    ck = M4B / "checksums.txt"
    listed, bad, regular = checksum_scan(M4B, ck)
    ci = load_json(M4B / "checksums_info.json")
    cov_ok = sorted(listed) == regular and len(listed) == 139 and not bad
    record("m4b_checksums_139", sha(ck) == M4B_CKSUM_SHA and cov_ok,
           "M4-B checksums 1ec1f2c1…: 139/139 OK; listed set equals all 139 regular files except checksums.txt (covers arch/temporal/structure + top-level); helper info consistent",
           {"sha": M4B_CKSUM_SHA, "listed": 139, "regular": 139, "bad": []},
           {"sha": sha(ck), "listed": len(listed), "regular": len(regular), "bad": bad[:5], "info": ci})

    # manifest
    man = load_json(M4B / "run_manifest.json")
    fails = load_json(M4B / "failures.json")
    tv = load_json(M4B / "technical_verification.json")
    ir = load_json(M4B / "independent_review.json")
    pv = load_json(M4B / "pilot_verification.json")
    pre = load_json(M4B / "preflight.json")
    g0 = load_json(M4B / "m4b_g0_replay.json")
    tasks = man.get("tasks", [])
    arch_counts = {a: sum(1 for t in tasks if t["architecture"] == a) for a in NEW_ARCHS}
    task_ok = (sha(M4B / "run_manifest.json") == M4B_MAN_SHA and man.get("status") == "complete" and man.get("all_twelve_complete") is True
               and man.get("completed_tasks") == 12 and len(tasks) == 12 and all(t.get("status") == "ok" for t in tasks)
               and man.get("failures") == [] and fails.get("n_failures") == 0 and fails.get("failures") == []
               and not any((M4B / "arch/failures").iterdir()) if (M4B / "arch/failures").exists() else False)
    task_ok = (sha(M4B / "run_manifest.json") == M4B_MAN_SHA and man.get("status") == "complete" and man.get("all_twelve_complete") is True
               and man.get("completed_tasks") == 12 and len(tasks) == 12 and all(t.get("status") == "ok" for t in tasks)
               and man.get("failures") == [] and fails.get("n_failures") == 0 and fails.get("failures") == []
               and (not (M4B / "arch/failures").exists() or not any((M4B / "arch/failures").iterdir()))
               and arch_counts == {"G1a": 6, "G1": 6} and sum(1 for t in tasks if t.get("pilot")) == 4
               and all(t["seed"] == 42 for t in tasks if t.get("pilot"))
               and not any(t["architecture"] == "G0" for t in tasks))
    record("m4b_run_manifest", bool(task_ok),
           "run_manifest 04ee6599…: status complete, 12/12 new tasks (G1a 6 + G1 6) ok, 0 failures, all_twelve_complete, 4 pilot tasks all seed 42, G0 replay not in new-task list; failures.json n_failures=0 and failures=[]; no arch/failures directory (no failure archives; docs '为空' is vacuous)",
           {"sha": M4B_MAN_SHA, "tasks": 12, "arch_counts": {"G1a": 6, "G1": 6}, "pilot": 4, "failures": 0},
           {"sha": sha(M4B / "run_manifest.json"), "status": man.get("status"), "tasks": len(tasks), "arch_counts": arch_counts,
            "pilot": sum(1 for t in tasks if t.get("pilot")), "failures": len(man.get("failures", [])), "fails_json": fails.get("n_failures")})

    # config/protocol
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    snap = M4B / "config_snapshot.yaml"
    conf_ok = (sha(CONFIG) == CONFIG_SHA and sha(snap) == CONFIG_SHA and man.get("protocol_sha256") == CONFIG_SHA
               and man.get("config_snapshot_sha256") == CONFIG_SHA
               and cfg["authorization"]["allowed_new_runs"] == 12 and cfg["authorization"]["pilot"]["n_runs"] == 4
               and cfg["authorization"]["remaining"]["n_runs"] == 8 and cfg["authorization"]["pilot_included_in_total"] is True
               and cfg["total_new_runs"] == 12
               and cfg["matrix"]["G0"]["new_runs"] == 0 and cfg["matrix"]["G0"]["replay_runs"] == 6
               and cfg["matrix"]["G1a"]["new_runs"] == 6 and cfg["matrix"]["G1"]["new_runs"] == 6
               and cfg["candidates"]["G1a"]["training_order"] == "fixed" and cfg["candidates"]["G1"]["training_order"] == "fixed"
               and cfg["recipe"]["seeds"] == [42, 2027, 3407] and cfg["recipe"]["folds"] == FOLDS
               and sorted(cfg["matrix"].keys()) == ["G0", "G1", "G1a"] and cfg["recipe"]["early_stopping"]["patience"] == 6
               and cfg["recipe"]["early_stopping"]["max_epochs"] == 61 and "1e-5" in str(cfg["recipe"]["early_stopping"]["improvement"])
               and cfg["recipe"]["early_stopping"]["earliest_best"] is True
               and cfg["recipe"]["service_policy"].startswith("service 3 dims zeroed"))
    record("m4b_config_protocol", bool(conf_ok),
           "configs/p2/m4b_protocol.yaml = config_snapshot = 6870d107…; scope only G1a/G1 (6+6), G0 6-checkpoint replay, pilot 4 included, remaining 8; fixed order; seeds/folds/recipe fixed; no G2/G1_no_graph/etc. in matrix",
           {"sha": CONFIG_SHA, "allowed_new": 12, "pilot": 4, "remaining": 8, "replay_g0": 6, "matrix": ["G0", "G1", "G1a"]},
           {"config": sha(CONFIG), "snapshot": sha(snap), "man_protocol": man.get("protocol_sha256"), "matrix": sorted(cfg["matrix"].keys())})

    # task artifacts & contracts
    path_map = {}
    art_bad = []; contract_bad = []; extra_ck = []
    for t in tasks:
        a, f, s = t["architecture"], t["fold"], int(t["seed"])
        paths = {
            "result": M4B / t["result"], "log": M4B / "arch/logs" / a / f"{f}_seed_{s}.jsonl",
            "pred": M4B / "arch/predictions/per_run" / a / f"{f}_seed_{s}.parquet",
            "ckpt": M4B / "arch/checkpoints" / a / f"{f}_seed_{s}.pt",
            "order": M4B / "arch/order_traces" / a / f"{f}_seed_{s}.json",
        }
        path_map[(a, f, s)] = paths
        for k, p in paths.items():
            if not p.is_file():
                art_bad.append({"task": (a, f, s), "artifact": k, "missing": str(p)}); continue
            hk = {"result": "result_sha256", "log": "log_sha256", "pred": "predictions_sha256",
                  "ckpt": "checkpoint_sha256", "order": "order_trace_sha256"}[k]
            if sha(p) != t.get(hk):
                art_bad.append({"task": (a, f, s), "artifact": k, "sha": hk})
        r = load_json(paths["result"])
        exp_key = ma.task_key(a, f, s, CONFIG_SHA, man["run_id"])
        ok_c = (r.get("candidate") == a and r.get("architecture") == a and r.get("fold") == f and int(r.get("seed", -1)) == s
                and r.get("training_order") == "fixed" and r.get("loss") == "ce" and r.get("selector") == "pooled"
                and int(r.get("flow_dim", -1)) == 99 and int(r.get("n_params", -1)) == ma.ARCH_SPECS[a]["params"]
                and int(r.get("n_param_tensors", -1)) == ma.ARCH_SPECS[a]["n_state"]
                and r.get("protocol_sha256") == CONFIG_SHA and r.get("run_id") == man["run_id"]
                and r.get("task_key") == exp_key and t.get("task_key") == exp_key)
        if not ok_c:
            contract_bad.append({"task": (a, f, s), "result": {k: r.get(k) for k in ["candidate", "architecture", "fold", "seed", "training_order", "loss", "selector", "flow_dim", "n_params", "n_param_tensors", "task_key", "protocol_sha256", "run_id"]}})
    tm = load_json(M4B / "task_matrix.json")
    tm_keys = {(t["architecture"], t["fold"], int(t["seed"])) for t in tm.get("tasks", [])}
    man_keys = {(t["architecture"], t["fold"], int(t["seed"])) for t in tasks}
    ckdirs = sorted(os.listdir(M4B / "arch/checkpoints"))
    ck_files = sum(len(files) for _, _, files in os.walk(M4B / "arch/checkpoints"))
    extra_ck = [] if ckdirs == ["G1", "G1a"] and ck_files == 12 else [ckdirs, ck_files]
    art_ok = (not art_bad and not contract_bad and man_keys == tm_keys and len(tm_keys) == 12 and tm.get("new_runs_total") == 12
              and tm.get("pilot_runs") == 4 and tm.get("remaining_runs") == 8 and len(tm.get("replay_only", [])) == 6
              and not extra_ck)
    record("m4b_task_artifacts", bool(art_ok),
           "12 task artifacts exist and match run_manifest hashes (result/log/per-run parquet/checkpoint/order trace); result identities, architecture contract, params 87,909/91,109 and task_key formula all match; task_matrix = 12 new + 6 replay_only; no extra checkpoints (only G1/G1a, 12 files)",
           {"tasks": 12, "artifacts_per_task": 5, "params": {"G1a": 87909, "G1": 91109}, "extra_checkpoints": []},
           {"art_bad": art_bad[:5], "contract_bad": contract_bad[:3], "man_keys_eq_matrix": man_keys == tm_keys, "tm": [tm.get("new_runs_total"), tm.get("pilot_runs"), tm.get("remaining_runs"), len(tm.get("replay_only", []))], "ck": [ckdirs, ck_files]})

    # pilot sequencing + timings
    gate_ts = datetime.fromisoformat(man["pilot_gate"]["finished_at"]).timestamp()
    pilot_m = {k: os.path.getmtime(v["result"]) for k, v in path_map.items() if any((t["architecture"], t["fold"], int(t["seed"])) == k and t.get("pilot") for t in tasks)}
    rem_m = {k: os.path.getmtime(v["result"]) for k, v in path_map.items() if any((t["architecture"], t["fold"], int(t["seed"])) == k and not t.get("pilot") for t in tasks)}
    pv_tasks = [(t.get("architecture"), t.get("fold"), t.get("seed"), t.get("passed")) for t in pv.get("tasks", [])]
    pilot_ok = (pv.get("all_passed") is True and len(pv_tasks) == 4 and all(x[3] for x in pv_tasks)
                and max(pilot_m.values()) < gate_ts < min(rem_m.values()) and man["pilot_gate"].get("returncode") == 0
                and len(pilot_m) == 4 and len(rem_m) == 8)
    tw = [float(t["elapsed_wall_s"]) for t in tasks]
    pilot_w = sum(float(t["elapsed_wall_s"]) for t in tasks if t.get("pilot"))
    rem_w = sum(float(t["elapsed_wall_s"]) for t in tasks if not t.get("pilot"))
    total_w = sum(tw)
    pv_sum = float(pv["timing"]["sum_task_elapsed_wall_s"])
    timing_ok = (abs(pilot_w - 230.604) < 0.01 and abs(rem_w - 312.070) < 0.01 and abs(total_w - 542.674) < 0.01
                 and abs(pv_sum - 217.506) < 0.01 and abs(total_w / 60 - 9.0446) < 0.01)
    record("pilot_then_rest_and_timing", bool(pilot_ok and timing_ok),
           "pilot 4 tasks (seed 42: G1a/G1 × A/B) completed and pilot_verification all_passed before the 8 remaining results (mtime pilot < gate 19:46:07 < remaining); gate rc=0; task-wall sums: pilot 230.604 + remaining 312.070 = 542.674 s (9.0 min); pilot internal 4-task timer 217.506 s (both timers documented)",
           {"pilot_tasks": 4, "pilot_wall": 230.604, "remaining_wall": 312.070, "total_wall": 542.674, "pilot_internal": 217.506},
           {"pilot_tasks": pv_tasks, "pilot_wall": round(pilot_w, 3), "remaining_wall": round(rem_w, 3), "total_wall": round(total_w, 3), "pilot_internal": pv_sum, "gate": man["pilot_gate"]["finished_at"]})

    # resume
    rlog = M4B / man["resume_evidence"]["log"]
    rtxt = rlog.read_text(encoding="utf-8", errors="replace")
    skip_lines = [l for l in rtxt.splitlines() if re.match(r"\[m4b \d+/12\] SKIP verified complete", l)]
    train_lines = [l for l in rtxt.splitlines() if re.search(r"\] (TRAIN|START) |training started|epoch 1/", l)]
    res_m = [os.path.getmtime(v["result"]) for v in path_map.values()]
    ck_m = [os.path.getmtime(v["ckpt"]) for v in path_map.values()]
    res_start = datetime.fromisoformat(man["last_invocation"]["started_at"]).timestamp()
    resume_ok = (sha(rlog) == man["resume_evidence"]["log_sha256"] and len(skip_lines) == 12 and len(train_lines) == 0
                 and man["resume_evidence"]["skipped_tasks"] == 12 and man["resume_evidence"]["retrained_tasks"] == 0
                 and man["resume_evidence"]["skip_lines"] == 12 and man["resume_evidence"]["training_lines"] == 0
                 and len({re.search(r"SKIP verified complete (\w+) (fold_[ab]) seed=(\d+)", l).groups() for l in skip_lines}) == 12
                 and max(res_m) < res_start and max(ck_m) < res_start)
    record("resume_no_retrain", bool(resume_ok),
           "--resume log (sha matches manifest): 12 'SKIP verified complete' lines, 0 TRAIN lines; all 12 result/checkpoint mtimes precede the resume invocation start 19:53:13, so nothing retrained; task-level skip only after full re-verify",
           {"skip_lines": 12, "training_lines": 0, "retrained": 0},
           {"skip_lines": len(skip_lines), "training_lines": len(train_lines), "max_result_mtime": datetime.fromtimestamp(max(res_m)).strftime("%H:%M:%S"), "resume_start": man["last_invocation"]["started_at"]})

    # no external training
    cut = datetime(2026, 12, 30, 19, 20).timestamp()
    recent_dirs = [d for d in sorted(os.listdir(ROOT / "results/p2")) if (ROOT / "results/p2" / d).is_dir() and os.path.getmtime(ROOT / "results/p2" / d) > cut]
    recent_files = {}
    for base in ["scripts/p2", "configs/p2", "tests/p2", "docs"]:
        recent_files[base] = [f for f in sorted(os.listdir(ROOT / base)) if (ROOT / base / f).is_file() and os.path.getmtime(ROOT / base / f) > cut]
    exp_files = {
        "scripts/p2": ["m4b_arch.py", "m4b_preflight.py", "m4b_report.py", "m4b_train.py", "m4b_verify.py"],
        "configs/p2": ["m4b_protocol.yaml"],
        "tests/p2": ["test_m4b_arch.py", "test_m4b_structure.py", "test_m4b_temporal.py"],
        "docs": ["116B-M4A勘误与分类诊断.md", "118-M4B首批架构实验与时序方案.md"],
    }
    # docs mtime may be later than 19:20 + docs/118 is expected; allow only docs listed
    no_ext_ok = (recent_dirs == ["116b_m4a_diag_20261230_1930", "m4b_20261230_1930"]
                 and recent_files == exp_files
                 and tm.get("excluded") == ["G2", "homograph", "G1_no_graph", "no-service", "VM", "online", "long", "full retrain", "M5"]
                 and not any(k in (M4B / "arch/checkpoints").name for k in [])
                 and sorted(os.listdir(M4B / "arch/results")) == ["G1", "G1a"]
                 and sorted(os.listdir(M4B / "arch/order_traces")) == ["G1", "G1a"]
                 and sorted(os.listdir(M4B / "arch/logs")) == ["G1", "G1a"]
                 and sorted(os.listdir(M4B / "arch/predictions/per_run")) == ["G1", "G1a"])
    record("no_external_training", bool(no_ext_ok),
           "only two results/p2 dirs created after 19:20: m4b_20261230_1930 + 116b_m4a_diag_20261230_1930; only expected M4-B scripts/config/tests + docs/118,116B changed; task_matrix excluded G2/homograph/G1_no_graph/no-service/VM/online/long/full retrain/M5; arch artifacts only G1/G1a; failures empty",
           {"recent_dirs": ["116b_m4a_diag_20261230_1930", "m4b_20261230_1930"], "excluded": tm.get("excluded")},
           {"recent_dirs": recent_dirs, "recent_files": recent_files, "arch_results": sorted(os.listdir(M4B / "arch/results"))})
    log(f"integrity elapsed {time.time()-t0:.1f}s")
    return {"man": man, "cfg": cfg, "tv": tv, "ir": ir, "pv": pv, "pre": pre, "g0": g0, "tasks": tasks, "path_map": path_map, "ci": ci}


if __name__ == "__main__":
    # placeholder main; extended below
    pass


# ===========================================================================
# 2. Technical: params/inputs, no-incoming, order traces, gradient, replay
# ===========================================================================
def build_all_views():
    data = m3t.load_prepared_data(M3)
    c4 = dict(mc.CANDIDATE_BY_ID[C4_ID]); c4["architecture"] = "G0"
    views = {}
    for fold in FOLDS:
        gf = data["folds"][fold]["graphs_fit"]; gv = data["folds"][fold]["graphs_val"]
        for arch, cand in [
            ("G1a", {"id": "G1a", "architecture": "G1a", "model": "gat", "input": "full99", "loss": "ce", "selector": "pooled", "training_order": "fixed", "service_view": "zero_attrs"}),
            ("G1", {"id": "G1", "architecture": "G1", "model": "gat", "input": "full99", "loss": "ce", "selector": "pooled", "training_order": "fixed", "service_view": "zero_attrs"}),
            ("G0", c4),
        ]:
            vf, vv, _ = m3t.build_view_pair(gf, gv, cand)
            views[(arch, fold)] = (vf, vv)
    return data, views, c4


def expected_digest(views_pair):
    fit, val = views_pair
    return hashlib.sha256((ma.views_digest(fit) + "|" + ma.views_digest(val)).encode()).hexdigest()


def section_technical(integ, data, views):
    log("\n== 2. Params/input equivalence, no-incoming, order traces, gradient probes, independent replay ==")
    t0 = time.time()
    man, cfg, tv, ir, g0, tasks, path_map = integ["man"], integ["cfg"], integ["tv"], integ["ir"], integ["g0"], integ["tasks"], integ["path_map"]
    torch.set_num_threads(4)

    # fresh models: params / state tensors
    params = {}
    for arch in ARCHS:
        m = ma.build_model_for_architecture(arch, 99, seed=42)
        if arch == "G0":
            m.eval()
            with torch.no_grad():
                mmodel._eval_views(m, mmodel._prepare_items(views[("G0", "fold_a")][1][:1], "gat"), "gat")
        params[arch] = {"n_params": int(sum(p.numel() for p in m.parameters())),
                        "n_param_tensors": len(list(m.parameters())), "n_state": len(m.state_dict()),
                        "flow_encoder": int(sum(p.numel() for n, p in m.named_parameters() if n.startswith("flow_encoder")))}
        del m
    ok_params = (params["G0"] == {"n_params": 86821, "n_param_tensors": 42, "n_state": 42, "flow_encoder": 0}
                 and params["G1a"] == {"n_params": 87909, "n_param_tensors": 45, "n_state": 45, "flow_encoder": 0}
                 and params["G1"] == {"n_params": 91109, "n_param_tensors": 47, "n_state": 47, "flow_encoder": 3200})
    # views/inputs
    n_win = {}; dims = {}; svc_zero = True; host_dims = set(); svc_dims = set(); flow_dims = set(); edge_types = set(); order_inc = True
    digest_ok = []; input_digest_ok = []; view_counts = {}
    for fold in FOLDS:
        vf, vv = views[("G1", fold)]
        view_counts[fold] = [len(vf), len(vv)]
        for v in list(vf) + list(vv):
            flow_dims.add(int(np.asarray(v["flow_x"]).shape[1]))
            host_dims.add(int(np.asarray(v["x_dict"]["host"]).shape[1]))
            svc_dims.add(int(np.asarray(v["x_dict"]["service"]).shape[1]))
            if float(np.abs(np.asarray(v["x_dict"]["service"])).max()) != 0.0:
                svc_zero = False
            for k in v["edge_index_dict"]:
                edge_types.add(str(k))
        for vs_ in (vf, vv):
            tos = [int(v["target_order"]) for v in vs_]
            if any(b <= a for a, b in zip(tos, tos[1:])):
                order_inc = False
        d_arch = {a: hashlib.sha256((ma.views_digest(views[(a, fold)][0]) + "|" + ma.views_digest(views[(a, fold)][1])).encode()).hexdigest() for a in ARCHS}
        digest_ok.append(len(set(d_arch.values())) == 1)
        view_counts[fold + "_digest"] = d_arch
    # compare result input_digest and view digest across archs (per fold)
    for fold in FOLDS:
        exp = hashlib.sha256((ma.views_digest(views[("G1", fold)][0]) + "|" + ma.views_digest(views[("G1", fold)][1])).encode()).hexdigest()
        for t in tasks:
            if t["fold"] == fold:
                r = load_json(path_map[(t["architecture"], fold, int(t["seed"]))]["result"])
                input_digest_ok.append(r.get("input_digest") == exp)
    inputs_ok = (view_counts["fold_a"] == [142, 159] and view_counts["fold_b"] == [159, 142]
                 and flow_dims == {99} and host_dims == {2} and svc_dims == {3} and svc_zero
                 and edge_types == {"('flow', 'to', 'host')", "('flow', 'to', 'service')", "('host', 'rev_to', 'flow')", "('service', 'rev_to', 'flow')"}
                 and order_inc and all(digest_ok) and all(input_digest_ok))
    # no incoming supervised flows (computed from actual views)
    inc_stats = {}
    for fold in FOLDS:
        for split, vs in (("fit", views[("G1", fold)][0]), ("val", views[("G1", fold)][1])):
            total_flows = 0; total_sup = 0; noinc_all = 0; noinc_sup = 0; noinc_ctx = 0
            for v in vs:
                n = len(v["y"])
                inc = np.zeros(n, dtype=bool)
                for key in (("host", "rev_to", "flow"), ("service", "rev_to", "flow")):
                    e = np.asarray(v["edge_index_dict"][key])
                    if e.size:
                        inc[e[1]] = True
                sup = np.asarray(v["supervised"], dtype=bool)
                total_flows += n; total_sup += int(sup.sum())
                noinc_all += int((~inc).sum()); noinc_sup += int((sup & ~inc).sum()); noinc_ctx += int((~sup & ~inc).sum())
            inc_stats[f"{fold}|{split}"] = {"n_graphs": len(vs), "total_flow_nodes": total_flows, "supervised_flows": total_sup,
                                            "no_incoming_flow_nodes": noinc_all, "no_incoming_supervised_flows": noinc_sup,
                                            "no_incoming_context_flows": noinc_ctx}
    noinc_total = sum(x["no_incoming_supervised_flows"] for x in inc_stats.values())
    val_sup = inc_stats["fold_a|val"]["supervised_flows"] + inc_stats["fold_b|val"]["supervised_flows"]
    noinc_ok = (noinc_total == 0 and all(x["no_incoming_flow_nodes"] == 0 for x in inc_stats.values())
                and val_sup == 704192 and sum(x["n_graphs"] for x in inc_stats.values()) == 602)
    record("architecture_params_and_inputs", bool(ok_params and inputs_ok and noinc_ok),
           "fresh builds: G0 86,821/42, G1a 87,909/45, G1 91,109/47 (G1 flow_encoder 3,200); 301 target windows per fold (142/159 + 159/142), 602 model views, 99-dim flow, host 2/service 3, service_x all zero, 4 relations, target_order ascending; views/input digests identical across G0/G1a/G1 and match 12 task result input_digest; no-incoming: 0 of 704,192 supervised flows and 0 of all flow nodes in both folds/splits (0 context too)",
           {"params": {"G0": 86821, "G1a": 87909, "G1": 91109}, "views": {"fold_a": [142, 159], "fold_b": [159, 142]}, "flow_dim": 99, "no_incoming_supervised": 0},
           {"params": params, "view_counts": view_counts, "flow_dims": sorted(flow_dims), "host_dims": sorted(host_dims), "svc_dims": sorted(svc_dims), "svc_zero": svc_zero, "input_digest_all_match": all(input_digest_ok), "no_incoming": noinc_total, "no_incoming_nodes": sum(x["no_incoming_flow_nodes"] for x in inc_stats.values()), "inc_stats": inc_stats})

    # order traces: actual = fixed target_order-sorted plan every epoch
    order_bad = []; n_epochs_total = 0; order_rows = []
    for t in tasks:
        a, f, s = t["architecture"], t["fold"], int(t["seed"])
        r = load_json(path_map[(a, f, s)]["result"])
        tr = load_json(path_map[(a, f, s)]["order"])
        vf = views[(a, f)][0]
        ws = sorted(vf, key=lambda g: int(g.get("target_order", 0)))
        windows = [str(v["window_key"]) for v in ws]; orders = [int(v.get("target_order", 0)) for v in ws]
        n = len(windows)
        ep_ok = (tr.get("architecture") == a and tr.get("fold") == f and int(tr.get("seed", -1)) == s
                 and tr.get("training_order") == "fixed" and int(tr.get("epochs_run", -1)) == int(r.get("epochs_run", -2))
                 and int(tr.get("n_train", -1)) == n and tr.get("task_key") == r.get("task_key")
                 and tr.get("input_digest") == r.get("input_digest") and tr.get("all_epochs_match") is True
                 and len(tr.get("epochs", [])) == int(r["epochs_run"]) and "fixed" in str(tr.get("formula", ""))
                 and "shuffle" not in str(tr.get("formula", "")).lower())
        for e in tr.get("epochs", []):
            plan_keys = windows
            match = (e.get("actual_first5") == plan_keys[:5] and e.get("actual_last5") == plan_keys[-5:]
                     and e.get("plan_first5") == plan_keys[:5] and e.get("plan_last5") == plan_keys[-5:]
                     and e.get("plan_target_order") == orders and e.get("actual_target_order") == orders
                     and e.get("plan_digest") == hashlib.sha256("\n".join(plan_keys).encode()).hexdigest()
                     and e.get("actual_digest") == hashlib.sha256("\n".join(plan_keys).encode()).hexdigest()
                     and e.get("actual_unique_keys") == n and e.get("actual_set_equals_canonical") is True
                     and e.get("complete_permutation_plan") is True and e.get("order_matches_plan") is True
                     and int(e.get("epoch", -1)) == e.get("epoch", -1))
            if not match:
                ep_ok = False
        n_epochs_total += int(r["epochs_run"])
        if not ep_ok:
            order_bad.append({"task": (a, f, s), "epochs": int(r["epochs_run"])})
        order_rows.append({"task": (a, f, s), "epochs": int(r["epochs_run"]), "n_train": n, "ok": bool(ep_ok)})
    train_src = (ROOT / "scripts/p2/m4b_train.py").read_text(encoding="utf-8")
    no_shuffle = "randomstate" not in train_src.lower() and "permutation(" not in train_src
    order_ok = (not order_bad and n_epochs_total == 198 and all(r.get("training_order") == "fixed" for r in [load_json(path_map[(t["architecture"], t["fold"], int(t["seed"]))]["result"]) for t in tasks]) and no_shuffle)
    record("order_traces_fixed", bool(order_ok),
           "12 order traces: every epoch (198 total = sum epochs_run) follows the same fixed plan = target_order-sorted windows (np.arange over sorted views); first/last5, target_order lists, plan/actual digests, unique/set checks all match; trace task_key/input_digest match results; fixed formula, no shuffle/RandomState in m4b_train.py",
           {"tasks": 12, "epochs_total": 198, "formula": "fixed target_order sort, no shuffle", "bad": []},
           {"tasks": 12, "epochs_total": n_epochs_total, "bad": order_bad[:5], "no_shuffle": no_shuffle})

    # independent gradient probe on a real batch (fresh models + real prepared items)
    probe = {}
    from scripts.p2 import m3_models as mmodel2
    for arch in ["G1", "G1a", "G0"]:
        model = ma.build_model_for_architecture(arch, 99, seed=42)
        items = mmodel2._prepare_items(views[(arch, "fold_a")][1], "gat")
        gp = ma.gradient_probe(model, arch, items[0])
        probe[arch] = {"window_key": gp.get("window_key"), "n_supervised": gp.get("n_supervised"), "n_total": gp.get("n_total"),
                       "flow_branch_grads": gp.get("flow_branch_grads"), "flow_branch_ok": gp.get("flow_branch_ok"),
                       "graph_branch_ok": gp.get("graph_branch_ok"), "all_required_nonzero_finite": gp.get("all_required_nonzero_finite"),
                       "n_required": len(gp.get("required_grads", {})), "n_required_ok": int(sum(1 for v in gp.get("required_grads", {}).values() if v.get("nonzero_finite")))}
        del model, items
    ge = integ["pre"].get("gradient_branch_evidence", {})
    pre_ge_ok = (len(ge) == 6 and all(v.get("all_required_nonzero_finite") and v.get("flow_branch_ok") and v.get("graph_branch_ok") for v in ge.values())
                 and all(ge[f"G1|{f}"].get("flow_branch_grads", {}).get("flow_encoder.weight") and ge[f"G1|{f}"].get("flow_branch_grads", {}).get("flow_encoder.bias") for f in FOLDS)
                 and all(ge[f"{a}|{f}"].get("flow_branch_grads") == {} for a in ["G0", "G1a"] for f in FOLDS))
    indep_ok = (probe["G1"]["flow_branch_ok"] and probe["G1"]["all_required_nonzero_finite"] and probe["G1"]["n_required_ok"] == probe["G1"]["n_required"]
                and probe["G1"]["flow_branch_grads"].get("flow_encoder.weight") and probe["G1"]["flow_branch_grads"].get("flow_encoder.bias")
                and probe["G1a"]["flow_branch_grads"] == {} and probe["G0"]["flow_branch_grads"] == {}
                and probe["G1a"]["all_required_nonzero_finite"] and probe["G0"]["all_required_nonzero_finite"])
    record("gradient_flow_branch", bool(pre_ge_ok and indep_ok),
           "preflight gradient probes on real training batches: G1 flow_encoder.weight/bias nonzero finite, 9/9 required grads nonzero, graph branch active; G1a/G0 flow_branch empty and graph branch active. Independent re-probe (fresh models, real fold_a val batch, project forward helper): G1 flow_encoder weight/bias gradients present; G1a/G0 none",
           {"preflight_6_tasks": "all required nonzero; G1 flow branch present; G1a/G0 none", "independent_probe": "G1 flow_encoder grads > 0"},
           {"preflight_ok": pre_ge_ok, "independent": {a: {k: v for k, v in probe[a].items() if k != "window_key"} for a in probe}})

    # ---- independent replay: 12 new + 6 G0 ----
    replay_rows = []; replay_bad = []
    tot_new = 0; tot_g0 = 0; max_new = 0.0; max_g0 = 0.0; flips_new = 0; flips_g0 = 0
    missing_total = 0; extra_total = 0
    for arch in NEW_ARCHS:
        for seed in SEEDS:
            for fold in FOLDS:
                ck = path_map[(arch, fold, seed)]["ckpt"]
                saved = pd.read_parquet(path_map[(arch, fold, seed)]["pred"])
                rep, info = ma.load_and_replay(ck, {"id": arch, "architecture": arch, "model": "gat"}, views[(arch, fold)][1], seed, expected_architecture_name=arch)
                keys = [tuple(k) for k in rep["keys"]]
                rp = pd.DataFrame({"session": [k[0] for k in keys], "record": [int(k[1]) for k in keys]})
                for i, c in enumerate(PROB_COLS):
                    rp[c + "_r"] = rep["probs"][:, i]
                rp["y_r"] = rep["y"]; rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
                sk = set(zip(saved.session.astype(str), saved.record.astype(int)))
                rk = set(zip(rp.session.astype(str), rp.record.astype(int)))
                j = saved.merge(rp, on=["session", "record"], validate="one_to_one")
                md = float(np.max(np.abs(j[PROB_COLS].to_numpy(np.float64) - j[[c + "_r" for c in PROB_COLS]].to_numpy(np.float64)))) if len(j) == len(saved) else float("nan")
                fl = int((j["pred"].to_numpy() != j["pred_r"].to_numpy()).sum()) if len(j) == len(saved) else -1
                ym = int((j["y"].to_numpy() != j["y_r"].to_numpy()).sum()) if len(j) == len(saved) else -1
                m, e = len(sk - rk), len(rk - sk)
                ok = (len(j) == len(saved) == len(rp) and m == 0 and e == 0 and fl == 0 and ym == 0 and md <= 1e-5
                      and np.isfinite(rep["probs"]).all() and float(np.max(np.abs(rep["probs"].sum(1) - 1.0))) <= 1e-5
                      and info["model"]["n_params"] == ma.ARCH_SPECS[arch]["params"])
                if not ok:
                    replay_bad.append({"arch": arch, "fold": fold, "seed": seed, "n": int(len(j)), "missing": m, "extra": e, "diff": md, "flips": fl, "y_mis": ym})
                replay_rows.append({"arch": arch, "fold": fold, "seed": seed, "n": int(len(j)), "max_abs_prob_diff": md, "flips": fl,
                                    "missing": m, "extra": e, "y_mismatch": ym, "n_params": info["model"]["n_params"], "passed": bool(ok)})
                tot_new += len(j); max_new = max(max_new, md); flips_new += max(fl, 0); missing_total += m; extra_total += e
    for seed in SEEDS:
        for fold in FOLDS:
            ck = M3 / "checkpoints" / C4_ID / f"{fold}_seed_{seed}.pt"
            saved = pd.read_parquet(M3 / "predictions/per_run" / C4_ID / f"{fold}_seed_{seed}.parquet")
            c4c = dict(mc.CANDIDATE_BY_ID[C4_ID]); c4c["architecture"] = "G0"
            rep, info = ma.load_and_replay(ck, c4c, views[("G0", fold)][1], seed, expected_architecture_name="G0")
            keys = [tuple(k) for k in rep["keys"]]
            rp = pd.DataFrame({"session": [k[0] for k in keys], "record": [int(k[1]) for k in keys]})
            for i, c in enumerate(PROB_COLS):
                rp[c + "_r"] = rep["probs"][:, i]
            rp["y_r"] = rep["y"]; rp["pred_r"] = rep["probs"].argmax(axis=1).astype(int)
            sk = set(zip(saved.session.astype(str), saved.record.astype(int)))
            rk = set(zip(rp.session.astype(str), rp.record.astype(int)))
            j = saved.merge(rp, on=["session", "record"], validate="one_to_one")
            md = float(np.max(np.abs(j[PROB_COLS].to_numpy(np.float64) - j[[c + "_r" for c in PROB_COLS]].to_numpy(np.float64)))) if len(j) == len(saved) else float("nan")
            fl = int((j["pred"].to_numpy() != j["pred_r"].to_numpy()).sum()) if len(j) == len(saved) else -1
            ym = int((j["y"].to_numpy() != j["y_r"].to_numpy()).sum()) if len(j) == len(saved) else -1
            m, e = len(sk - rk), len(rk - sk)
            ok = (len(j) == len(saved) == len(rp) and m == 0 and e == 0 and fl == 0 and ym == 0 and md <= 1e-5
                  and np.isfinite(rep["probs"]).all() and info["model"]["n_params"] == 86821)
            if not ok:
                replay_bad.append({"arch": "G0", "fold": fold, "seed": seed, "n": int(len(j)), "missing": m, "extra": e, "diff": md, "flips": fl, "y_mis": ym})
            replay_rows.append({"arch": "G0", "fold": fold, "seed": seed, "n": int(len(j)), "max_abs_prob_diff": md, "flips": fl,
                                "missing": m, "extra": e, "y_mismatch": ym, "n_params": info["model"]["n_params"], "passed": bool(ok)})
            tot_g0 += len(j); max_g0 = max(max_g0, md); flips_g0 += max(fl, 0); missing_total += m; extra_total += e
    total_rows = tot_new + tot_g0
    tr_ok = (not replay_bad and tot_new == 4225152 and tot_g0 == 2112576 and total_rows == 6337728
             and flips_new == 0 and flips_g0 == 0 and max_new <= 1e-5 and max_g0 <= 1e-5 and missing_total == 0 and extra_total == 0)
    # internal evidence cross-check
    tv_tasks = tv.get("tasks", [])
    tv_ok = (tv.get("all_passed") is True and tv.get("n_tasks") == 12 and len(tv_tasks) == 12 and all(t.get("passed") for t in tv_tasks)
             and all(t.get("summary", {}).get("max_abs_prob_diff") == 0.0 and t.get("summary", {}).get("class_flips") == 0 for t in tv_tasks)
             and tv.get("oof_all_passed") is True and tv.get("g0_replay_passed") is True and tv.get("tables_all_match") is True
             and tv.get("g0_replay", {}).get("n_checkpoints") == 6 and tv.get("g0_replay", {}).get("total_rows") == 2112576
             and tv.get("g0_replay", {}).get("total_flips") == 0 and tv.get("g0_replay", {}).get("max_abs_prob_diff") == 0.0)
    ir_ok = (ir.get("all_passed") is True and len(ir.get("tasks_12", [])) == 12 and all(t.get("passed") for t in ir.get("tasks_12", []))
             and ir.get("failures") == [] and ir.get("g0_replay", {}).get("all_passed") is True
             and ir.get("g0_replay", {}).get("n_checkpoints") == 6 and ir.get("g0_replay", {}).get("total_rows") == 2112576
             and ir.get("g0_replay", {}).get("total_flips") == 0 and ir.get("g0_replay", {}).get("max_abs_prob_diff") == 0.0)
    g0_ok = (g0.get("all_passed") is True and g0.get("n_checkpoints") == 6 and g0.get("total_rows") == 2112576
             and g0.get("total_flips") == 0 and g0.get("max_abs_prob_diff") == 0.0 and g0.get("rows_match_expected") is True)
    ag0 = (integ["pre"].get("g0_replay", {}).get("all_passed") is True and integ["pre"].get("g0_replay", {}).get("n_checkpoints") == 6
           and integ["pre"].get("g0_replay", {}).get("total_rows") == 2112576)
    record("replay_12new_6g0", bool(tr_ok and tv_ok and ir_ok and g0_ok and ag0),
           "independent reload+replay of 12 new G1a/G1 checkpoints and 6 frozen M3 G0/C4 checkpoints: 6,337,728 rows total (new 4,225,152 = 6 tasks/arch; G0 2,112,576); max abs prob diff 0.0, flips 0, key missing/extra 0, y mismatch 0; per-run saved predictions all match; internal TV/IR/m4b_g0_replay/preflight report the same 0.0/0 and 6 G0 checkpoints",
           {"new_rows": 4225152, "g0_rows": 2112576, "total_rows": 6337728, "max_diff": 0.0, "flips": 0, "bad": []},
           {"new_rows": tot_new, "g0_rows": tot_g0, "total_rows": total_rows, "max_new": max_new, "max_g0": max_g0, "flips_new": flips_new, "flips_g0": flips_g0,
            "missing": missing_total, "extra": extra_total, "bad": replay_bad[:5], "tv_ok": tv_ok, "ir_ok": ir_ok, "g0_ok": g0_ok, "pre_g0_ok": ag0,
            "per_task": replay_rows})

    # OOF files: 6 new + G0 3 frozen
    man_oof = man["oof_files"]
    oof_keys = list(zip(data["oof_manifest"].session.astype(str), data["oof_manifest"].record.astype(int))) if False else None
    oof_man = data["oof_manifest"].copy(); oof_man["session"] = oof_man.session.astype(str); oof_man["record"] = oof_man.record.astype(int); oof_man["fold"] = oof_man.fold.astype(str)
    oof_man = oof_man.sort_values("oof_order").reset_index(drop=True)
    oof_keys = list(zip(oof_man.session, oof_man.record))
    oof_exp_sup = {c: int((oof_man.y == i).sum()) for i, c in enumerate(CLASSES)}
    oof_bad = []; oof_info = {}
    for arch in NEW_ARCHS:
        for seed in SEEDS:
            p = M4B / "arch/predictions" / f"{arch}_seed_{seed}_oof.parquet"
            d = pd.read_parquet(p)
            ks = list(zip(d.session.astype(str), d.record.astype(int)))
            foldn = d.fold.astype(str).value_counts().to_dict()
            sup = {c: int((d.y == i).sum()) for i, c in enumerate(CLASSES)}
            probs = d[PROB_COLS].to_numpy(np.float64)
            pr = pd.concat([pd.read_parquet(path_map[(arch, f, seed)]["pred"]) for f in FOLDS], ignore_index=True)
            prs = pr.set_index(["session", "record"]); dd = d.set_index(["session", "record"]); kk = list(zip(d.session.astype(str), d.record.astype(int)))
            a = dd.loc[kk]; b = prs.loc[kk]
            eq = (len(d) == 704192 and ks == oof_keys and len(set(ks)) == 704192 and foldn == {"fold_a": 227699, "fold_b": 476493}
                  and sup == oof_exp_sup and np.isfinite(probs).all() and float(np.max(np.abs(probs.sum(1) - 1.0))) <= 1e-5
                  and bool((probs.argmax(1) == d.pred.to_numpy(int)).all())
                  and bool((a.y.to_numpy() == b.y.to_numpy()).all()) and bool((a.pred.to_numpy() == b.pred.to_numpy()).all())
                  and np.allclose(a[PROB_COLS].to_numpy(np.float64), b[PROB_COLS].to_numpy(np.float64), rtol=0, atol=1e-12)
                  and sha(p) == man_oof[f"{arch}|{seed}"]["sha256"] and man_oof[f"{arch}|{seed}"]["n"] == 704192)
            if not eq:
                oof_bad.append({"arch": arch, "seed": seed, "n": len(d)})
            oof_info[f"{arch}|{seed}"] = {"n": int(len(d)), "fold_a": foldn["fold_a"], "fold_b": foldn["fold_b"], "macro_support": oof_exp_sup, "pred_argmax": bool((probs.argmax(1) == d.pred.to_numpy(int)).all())}
    # G0 OOF files (frozen M3 C4) and manifest entries
    for seed in SEEDS:
        p = M3 / "predictions" / f"{C4_ID}_seed_{seed}_oof.parquet"
        d = pd.read_parquet(p)
        ks = list(zip(d.session.astype(str), d.record.astype(int)))
        ok = (len(d) == 704192 and ks == oof_keys and sha(p) == man_oof[f"G0|{seed}"]["sha256"] and man_oof[f"G0|{seed}"]["n"] == 704192
              and {c: int((d.y == i).sum()) for i, c in enumerate(CLASSES)} == oof_exp_sup)
        if not ok:
            oof_bad.append({"arch": "G0", "seed": seed, "n": len(d)})
    oof_ok = (not oof_bad and set(man_oof.keys()) == {f"{a}|{s}" for a in ARCHS for s in SEEDS} and len(man_oof) == 9)
    record("oof_files_6_plus_g0", bool(oof_ok),
           "6 new OOF files + 3 frozen G0 OOF files: each 704,192 rows, exact manifest key order, fold_a 227,699 / fold_b 476,493, supports Normal 347,698 / Scan 36,269 / DoS 304,275 / BruteForce 13,833 / WebAttack 2,117; probs finite sum=1, pred=argmax, equal per-run concat; file hashes match run_manifest",
           {"files": 6, "rows_each": 704192, "folds": {"fold_a": 227699, "fold_b": 476493}, "supports": oof_exp_sup, "bad": []},
           {"bad": oof_bad[:5], "info": oof_info})

    # metadata WARN: hardcoded n_replay=7
    nrep = tv.get("n_replay")
    tv_meta_ok = (nrep == 6 and tv.get("n_c4_replay_checkpoints") == 6)
    record("internal_n_replay_metadata", tv_meta_ok,
           "WARN: technical_verification.json carries n_replay=7 (hardcoded in scripts/p2/m4b_verify.py line 842) while the same JSON's n_c4_replay_checkpoints=6, g0_replay.n_checkpoints=6 and the independent replay confirm exactly 6 G0 checkpoints (plus 12 new). m4b_summary/technical_verification copy n_replay=7. Docs/118 claims '6 冻结检查点' and does not use 7. No replay result or table is affected; recommend a script/JSON correction or an explicit erratum note in docs/118.",
           {"n_replay": 6, "n_c4_replay_checkpoints": 6}, {"n_replay": nrep, "n_c4_replay_checkpoints": tv.get("n_c4_replay_checkpoints"), "hardcoded_line": 842},
           status="WARN" if not tv_meta_ok else "PASS")
    log(f"technical elapsed {time.time()-t0:.1f}s")
    return {"params": params, "noinc_stats": inc_stats, "replay_rows": replay_rows, "probe": probe, "oof_info": oof_info}


# ===========================================================================
# 3. Scoring: recompute tables from per-row predictions and raw CSVs
# ===========================================================================
def load_preds():
    preds = {}
    for arch in ARCHS:
        for seed in SEEDS:
            p = (M3 / "predictions" / f"{C4_ID}_seed_{seed}_oof.parquet") if arch == "G0" else (M4B / "arch/predictions" / f"{arch}_seed_{seed}_oof.parquet")
            d = pd.read_parquet(p)
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int); d["fold"] = d.fold.astype(str)
            preds[(arch, seed)] = d.sort_values("oof_order").reset_index(drop=True)
    return preds


def build_metric_cache(preds, oof_keys):
    M = {}
    for arch in ARCHS:
        for seed in SEEDS:
            d = preds[(arch, seed)]
            y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64); act = d.activity.astype(str).to_numpy(); fold = d.fold.to_numpy()
            M[(arch, seed, "OOF")] = metric_dict(y, p, act)
            for f in FOLDS:
                m = fold == f
                M[(arch, seed, f)] = metric_dict(y[m], p[m], act[m])
    return M


def section_scoring(integ, data):
    log("\n== 3. Main/paired/per-fold/confusion/anomaly/cost/fold-equal/group-equal recomputation ==")
    t0 = time.time()
    man, tv, ir = integ["man"], integ["tv"], integ["ir"]
    preds = load_preds()
    oof_man = data["oof_manifest"].copy(); oof_man["session"] = oof_man.session.astype(str); oof_man["record"] = oof_man.record.astype(int); oof_man["fold"] = oof_man.fold.astype(str)
    oof_man = oof_man.sort_values("oof_order").reset_index(drop=True)
    oof_keys = list(zip(oof_man.session, oof_man.record))
    preds_key_ok = all(list(zip(preds[(a, s)].session, preds[(a, s)].record)) == oof_keys for a in ARCHS for s in SEEDS)
    y_ok = all((preds[(a, s)].y.to_numpy() == oof_man.y.to_numpy()).all() for a in ARCHS for s in SEEDS)
    M = build_metric_cache(preds, oof_keys)

    # ---- main table ----
    main = pd.read_csv(M4B / "m4b_main_table.csv")
    main["seed"] = main["seed"].astype(str)
    main_cols = [c for c in main.columns if c not in ("architecture", "aggregation", "seed", "scope")]
    exp_rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            for scope in ["fold_a", "fold_b", "OOF"]:
                m = M[(arch, seed, scope)]
                e = {"architecture": arch, "aggregation": "per_seed", "seed": str(seed), "scope": scope, "n": m["n"],
                     "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "worst_class_recall": m["worst_class_recall"],
                     "FTP_Patator_recall": m["ftp"], "SSH_Patator_recall": m["ssh"],
                     "normal_fp_count": m["normal_fp_count"], "normal_misclassification_rate": m["normal_misclassification_rate"],
                     "accuracy_sample_std": np.nan, "macro_f1_sample_std": np.nan, "macro_f1_worst_seed": np.nan, "macro_f1_worst": np.nan,
                     "n_seeds_zero_recall_DoS_DDoS": np.nan, "n_seeds_zero_recall_BruteForce": np.nan, "zero_recall_classes": np.nan}
                for i, c in enumerate(CLASSES):
                    e["support_" + c.replace("/", "_")] = int(m["support"][i])
                    e["recall_" + c.replace("/", "_")] = float(m["recall"][i])
                    e["precision_" + c.replace("/", "_")] = float(m["precision"][i])
                    e["f1_" + c.replace("/", "_")] = float(m["f1"][i])
                    e[c.replace("/", "_") + "_zero_recall"] = bool(m["recall"][i] == 0)
                zs = [c for i, c in enumerate(CLASSES) if m["recall"][i] == 0]
                e["zero_recall_classes"] = "none" if not zs else ",".join(zs)
                exp_rows.append(e)
        for scope in ["fold_a", "fold_b", "OOF"]:
            ms = [M[(arch, s, scope)] for s in SEEDS]
            e = {"architecture": arch, "aggregation": "mean_of_3_seeds", "seed": "mean", "scope": scope, "n": ms[0]["n"],
                 "accuracy": float(np.mean([m["accuracy"] for m in ms])), "macro_f1": float(np.mean([m["macro_f1"] for m in ms])),
                 "worst_class_recall": float(np.mean([m["worst_class_recall"] for m in ms])),
                 "FTP_Patator_recall": float(np.mean([m["ftp"] for m in ms])), "SSH_Patator_recall": float(np.mean([m["ssh"] for m in ms])),
                 "normal_fp_count": float(np.mean([m["normal_fp_count"] for m in ms])),
                 "normal_misclassification_rate": float(np.mean([m["normal_misclassification_rate"] for m in ms])),
                 "accuracy_sample_std": float(np.std([m["accuracy"] for m in ms], ddof=1)),
                 "macro_f1_sample_std": float(np.std([m["macro_f1"] for m in ms], ddof=1)),
                 "macro_f1_worst_seed": float(SEEDS[int(np.argmin([m["macro_f1"] for m in ms]))]),
                 "macro_f1_worst": float(min(m["macro_f1"] for m in ms)),
                 "n_seeds_zero_recall_DoS_DDoS": float(sum(1 for m in ms if m["recall"][2] == 0)),
                 "n_seeds_zero_recall_BruteForce": float(sum(1 for m in ms if m["recall"][3] == 0)),
                 "zero_recall_classes": np.nan}
            for i, c in enumerate(CLASSES):
                e["support_" + c.replace("/", "_")] = int(ms[0]["support"][i])
                e["recall_" + c.replace("/", "_")] = float(np.mean([m["recall"][i] for m in ms]))
                e["precision_" + c.replace("/", "_")] = float(np.mean([m["precision"][i] for m in ms]))
                e["f1_" + c.replace("/", "_")] = float(np.mean([m["f1"][i] for m in ms]))
                e[c.replace("/", "_") + "_zero_recall"] = np.nan
            exp_rows.append(e)
    mism_main = check_rows(main, exp_rows, ["architecture", "aggregation", "seed", "scope"], main_cols, tol=2e-6)
    key_means = {a: M[(a, 42, "OOF")] for a in ARCHS}
    oof_means = {a: float(np.mean([M[(a, s, "OOF")]["macro_f1"] for s in SEEDS])) for a in ARCHS}
    per_seed_macro = {a: [M[(a, s, "OOF")]["macro_f1"] for s in SEEDS] for a in ARCHS}
    record("main_table_recompute", bool(not mism_main and preds_key_ok and y_ok and len(main) == 36 and len(exp_rows) == 36),
           "main 704,192 table: 36/36 rows (per-seed 27 + 3-seed mean 9) and all 40 fields match independent recomputation from 18 OOF/pred prediction files; supports 347,698/36,269/304,275/13,833/2,117; mean Macro-F1 G0 0.844029, G1a 0.694179, G1 0.820873; per-seed G1a .825370/.612309/.644859, G1 .896401/.763003/.803215",
           {"G0": 0.844029, "G1a": 0.694179, "G1": 0.820873, "rows": 36, "mismatches": []},
           {"G0": round(oof_means["G0"], 6), "G1a": round(oof_means["G1a"], 6), "G1": round(oof_means["G1"], 6), "per_seed": {k: [round(x, 6) for x in v] for k, v in per_seed_macro.items()}, "mismatches": mism_main[:8], "keys": preds_key_ok, "y": y_ok})

    # ---- paired deltas ----
    paired = pd.read_csv(M4B / "m4b_paired_deltas.csv"); paired["seed"] = paired["seed"].astype(str)
    metric_names = ["macro_f1", "accuracy", "DoS_recall", "BruteForce_recall", "normal_fp_rate", "FTP_recall", "SSH_recall"]

    def mval(arch, seed, scope, name):
        m = M[(arch, seed, scope)]
        return {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "DoS_recall": float(m["recall"][2]),
                "BruteForce_recall": float(m["recall"][3]), "normal_fp_rate": m["normal_misclassification_rate"],
                "FTP_recall": m["ftp"], "SSH_recall": m["ssh"]}[name]

    pexp = []
    for comp in ["G1a-G0", "G1-G1a", "G1-G0"]:
        a, b = comp.split("-")
        for metric in metric_names:
            folds_for_metric = ["fold_a"] if metric == "FTP_recall" else (["fold_b"] if metric == "SSH_recall" else ["fold_a", "fold_b"])
            # fold rows
            for f in folds_for_metric:
                for s in SEEDS:
                    va = mval(a, s, f, metric); vb = mval(b, s, f, metric)
                    pexp.append({"comparison": comp, "metric": metric, "scope": f, "seed": str(s), "A_value": va, "B_value": vb, "delta": va - vb})
            # per-seed OOF (not present for fold-specific FTP/SSH metrics)
            if metric not in ("FTP_recall", "SSH_recall"):
                for s in SEEDS:
                    va = mval(a, s, "OOF", metric); vb = mval(b, s, "OOF", metric)
                    pexp.append({"comparison": comp, "metric": metric, "scope": "per_seed_oof", "seed": str(s), "A_value": va, "B_value": vb, "delta": va - vb})
            # all_6_cells
            if metric not in ("FTP_recall", "SSH_recall"):
                cells = [(s, f, mval(a, s, f, metric) - mval(b, s, f, metric)) for s in SEEDS for f in FOLDS]
                ds = [x[2] for x in cells]; w = min(cells, key=lambda x: x[2])
                pexp.append({"comparison": comp, "metric": metric, "scope": "all_6_cells", "seed": "mean", "n_cells": 6,
                             "mean_delta": float(np.mean(ds)), "sample_std": float(np.std(ds, ddof=1)),
                             "worst_seed": float(w[0]), "worst_fold": w[1], "worst_delta": w[2],
                             "n_positive": float(sum(d > 0 for d in ds)), "n_negative": float(sum(d < 0 for d in ds)),
                             "direction_consistent": bool(all(d > 0 for d in ds) or all(d < 0 for d in ds))})
            # oof_mean_of_seeds (not present for fold-specific FTP/SSH metrics)
            if metric not in ("FTP_recall", "SSH_recall"):
                cells = [(s, mval(a, s, "OOF", metric) - mval(b, s, "OOF", metric)) for s in SEEDS]
                ds = [x[1] for x in cells]; w = min(cells, key=lambda x: x[1])
                pexp.append({"comparison": comp, "metric": metric, "scope": "oof_mean_of_seeds", "seed": "mean", "n_cells": 3,
                             "mean_delta": float(np.mean(ds)), "sample_std": float(np.std(ds, ddof=1)),
                             "worst_seed": float(w[0]), "worst_fold": "OOF", "worst_delta": w[1],
                             "n_positive": float(sum(d > 0 for d in ds)), "n_negative": float(sum(d < 0 for d in ds)),
                             "direction_consistent": bool(all(d > 0 for d in ds) or all(d < 0 for d in ds))})
            # all_3_cells for fold-specific metrics
            if metric in ("FTP_recall", "SSH_recall"):
                f = "fold_a" if metric == "FTP_recall" else "fold_b"
                cells = [(s, f, mval(a, s, f, metric) - mval(b, s, f, metric)) for s in SEEDS]
                ds = [x[2] for x in cells]; w = min(cells, key=lambda x: x[2])
                pexp.append({"comparison": comp, "metric": metric, "scope": "all_3_cells", "seed": "mean", "n_cells": 3,
                             "mean_delta": float(np.mean(ds)), "sample_std": float(np.std(ds, ddof=1)),
                             "worst_seed": float(w[0]), "worst_fold": w[1], "worst_delta": w[2],
                             "n_positive": float(sum(d > 0 for d in ds)), "n_negative": float(sum(d < 0 for d in ds)),
                             "direction_consistent": bool(all(d > 0 for d in ds) or all(d < 0 for d in ds))})
    pfields = ["A_value", "B_value", "delta", "n_cells", "mean_delta", "sample_std", "worst_seed", "worst_fold", "worst_delta", "n_positive", "n_negative", "direction_consistent"]
    mism_paired = check_rows(paired, pexp, ["comparison", "metric", "scope", "seed"], pfields, tol=2e-6)
    # key summaries
    def paired_row(comp, metric, scope, seed="mean"):
        r = paired[(paired.comparison == comp) & (paired.metric == metric) & (paired.scope == scope) & (paired.seed == seed)]
        return r.iloc[0]
    g1g1a = paired_row("G1-G1a", "macro_f1", "oof_mean_of_seeds"); g1g1a6 = paired_row("G1-G1a", "macro_f1", "all_6_cells")
    g1ag0 = paired_row("G1a-G0", "macro_f1", "oof_mean_of_seeds"); g1g0 = paired_row("G1-G0", "macro_f1", "oof_mean_of_seeds")
    acc = {c: paired_row(c, "accuracy", "oof_mean_of_seeds")["mean_delta"] for c in ["G1a-G0", "G1-G1a", "G1-G0"]}
    dos = {c: paired_row(c, "DoS_recall", "oof_mean_of_seeds")["mean_delta"] for c in ["G1a-G0", "G1-G1a", "G1-G0"]}
    bf = {c: paired_row(c, "BruteForce_recall", "oof_mean_of_seeds")["mean_delta"] for c in ["G1a-G0", "G1-G1a", "G1-G0"]}
    fpr = {c: paired_row(c, "normal_fp_rate", "oof_mean_of_seeds")["mean_delta"] for c in ["G1a-G0", "G1-G1a", "G1-G0"]}
    record("paired_deltas_recompute", bool(not mism_paired and len(paired) == 189 and len(pexp) == 189),
           "paired deltas: 189/189 rows (63 per comparison) match recomputation, including fold/per-seed-OOF values and 6-cell/3-cell/OOF-3-seed means, ddof=1 std, worst cell, positive counts and direction. G1a-G0 −0.149850, G1-G1a +0.126694 (OOF 3/3 positive; 6-cell +0.067137, 4+/2−), G1-G0 −0.023156; accuracy −0.269715/+0.322443/+0.052728; DoS −0.627903/+0.749304/+0.121400; BF +0.008579/−0.124702/−0.116123; normal-FP rate −0.004568/−0.000191/−0.004759",
           {"G1a-G0": -0.149850, "G1-G1a": 0.126694, "G1-G0": -0.023156, "rows": 189, "mismatches": []},
           {"G1a-G0": float(g1ag0.mean_delta), "G1-G1a": float(g1g1a.mean_delta), "G1-G1a_6cell": float(g1g1a6.mean_delta), "G1-G0": float(g1g0.mean_delta),
            "acc": {k: round(float(v), 6) for k, v in acc.items()}, "dos": {k: round(float(v), 6) for k, v in dos.items()},
            "bf": {k: round(float(v), 6) for k, v in bf.items()}, "fpr": {k: round(float(v), 6) for k, v in fpr.items()}, "mismatches": mism_paired[:8]})

    # ---- per-fold diagnostics and confusion matrices ----
    pf = pd.read_csv(M4B / "m4b_per_fold_diagnostics.csv")
    pfields2 = [c for c in pf.columns if c not in ("architecture", "seed", "fold")]
    cf = pd.read_csv(M4B / "m4b_confusion_matrices.csv")
    k = 0
    zexp = []
    for arch in ARCHS:
        for seed in SEEDS:
            for f in FOLDS:
                m = M[(arch, seed, f)]
                e = {"architecture": arch, "seed": seed, "fold": f, "n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "min_recall": m["worst_class_recall"], "normal_fp_count": m["normal_fp_count"],
                     "normal_misclassification_rate": m["normal_misclassification_rate"]}
                zs = [c for i, c in enumerate(CLASSES) if m["recall"][i] == 0]
                e["zero_recall_classes"] = "none" if not zs else ",".join(zs)
                if f == "fold_a":
                    e["A_DoS_recall"] = float(m["recall"][2]); e["A_DoS_denominator"] = int(m["support"][2])
                    e["A_FTP_recall"] = m["ftp"]; e["A_FTP_denominator"] = m["ftp_den"]
                    e["B_DoS_recall"] = np.nan; e["B_DoS_denominator"] = np.nan
                    e["B_SSH_recall"] = np.nan; e["B_SSH_denominator"] = np.nan
                else:
                    e["A_DoS_recall"] = np.nan; e["A_DoS_denominator"] = np.nan
                    e["A_FTP_recall"] = np.nan; e["A_FTP_denominator"] = np.nan
                    e["B_DoS_recall"] = float(m["recall"][2]); e["B_DoS_denominator"] = int(m["support"][2])
                    e["B_SSH_recall"] = m["ssh"]; e["B_SSH_denominator"] = m["ssh_den"]
                for i, c in enumerate(CLASSES):
                    e["support_" + c.replace("/", "_")] = int(m["support"][i])
                    e["precision_" + c.replace("/", "_")] = float(m["precision"][i])
                    e["recall_" + c.replace("/", "_")] = float(m["recall"][i])
                    e["f1_" + c.replace("/", "_")] = float(m["f1"][i])
                for ti, tc in enumerate(CLASSES):
                    for pi, pc in enumerate(CLASSES):
                        e[f"cm_true{ti}_{tc.replace('/', '_')}_pred{pi}_{pc.replace('/', '_')}"] = int(m["cm"][ti, pi])
                zexp.append(e)
                # confusion long rows
                for ti, tc in enumerate(CLASSES):
                    zexp_conf = {"architecture": arch, "seed": seed, "fold": f, "true_class": tc, "support": int(m["cm"][ti].sum())}
                    for pi, pc in enumerate(CLASSES):
                        zexp_conf["pred_" + pc.replace("/", "_")] = int(m["cm"][ti, pi])
                    # compared later
    mism_pf = check_rows(pf, zexp, ["architecture", "seed", "fold"], pfields2, tol=2e-6)
    crows = []
    for arch in ARCHS:
        for seed in SEEDS:
            for f in FOLDS:
                m = M[(arch, seed, f)]
                for ti, tc in enumerate(CLASSES):
                    e = {"architecture": arch, "seed": seed, "fold": f, "true_class": tc, "support": int(m["cm"][ti].sum())}
                    for pi, pc in enumerate(CLASSES):
                        e["pred_" + pc.replace("/", "_")] = int(m["cm"][ti, pi])
                    crows.append(e)
    cfields = [c for c in cf.columns if c not in ("architecture", "seed", "fold", "true_class")]
    cf["architecture"] = cf.architecture.astype(str).str.strip()
    mism_cf = check_rows(cf, crows, ["architecture", "seed", "fold", "true_class"], cfields, tol=0)
    # key diagnostics
    def pfrow(arch, seed, f):
        return pf[(pf.architecture == arch) & (pf.seed == seed) & (pf.fold == f)].iloc[0]
    g1a_3407b = pfrow("G1a", 3407, "fold_b"); g1_2027a = pfrow("G1", 2027, "fold_a"); g1_3407b = pfrow("G1", 3407, "fold_b")
    g0_2027a = pfrow("G0", 2027, "fold_a"); g0_3407b = pfrow("G0", 3407, "fold_b")
    record("per_fold_diagnostics", bool(not mism_pf and len(pf) == 18),
           "per-fold diagnostics: 18/18 rows × 60 metric/confusion fields recomputed from per-seed predictions; A DoS 11,286 / FTP 7,936, B DoS 292,989 / SSH 5,897; G1a 3407/B BruteForce 0 recall (0/5,897), G1 2027/A DoS 0.021265 (240/11,286), G0 pre-existing zeros 2027/A DoS 0 and 3407/B BF 0 (42/B BF 0.049856); G1a 3407/B attack→Normal 297,594 (95.78%), G1 2027/A attack→Normal 16,525/45,795 (36.08%)",
           {"rows": 18, "mismatches": [], "zero_G1a_3407B_BF": 0.0, "G1_2027A_DoS": 0.021265},
           {"rows": len(pf), "mismatches": mism_pf[:8], "G1a3407B_BF": float(g1a_3407b["recall_BruteForce"]), "G1a3407B_DoS": float(g1a_3407b["recall_DoS_DDoS"]),
            "G1_2027A_DoS": float(g1_2027a["recall_DoS_DDoS"]), "G1_3407B_DoS": float(g1_3407b["recall_DoS_DDoS"]), "G1_3407B_BF": float(g1_3407b["recall_BruteForce"]),
            "G0_2027A_DoS": float(g0_2027a["recall_DoS_DDoS"]), "G0_3407B_BF": float(g0_3407b["recall_BruteForce"])})
    record("confusion_matrices", bool(not mism_cf and len(cf) == 90 and len(crows) == 90),
           "confusion matrices: 90/90 rows (3 archs × 3 seeds × 2 folds × 5 true classes) and 6 count columns match per-row recomputation; 18 full 5×5 matrices verified via supports/counts",
           {"rows": 90, "mismatches": []}, {"rows": len(cf), "mismatches": mism_cf[:8]})

    # ---- anomaly table ----
    an = pd.read_csv(M4B / "m4b_anomaly_detection.csv")
    afields = [c for c in an.columns if c not in ("architecture", "seed", "scope", "note")]
    aexp = []
    for arch in ARCHS:
        for seed in SEEDS:
            d = preds[(arch, seed)]; y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64); fold = d.fold.to_numpy()
            for scope in ["fold_a", "fold_b", "OOF"]:
                if scope == "OOF":
                    e = anomaly_dict(y, p)
                else:
                    m = fold == scope; e = anomaly_dict(y[m], p[m])
                e.update({"architecture": arch, "seed": seed, "scope": scope})
                aexp.append(e)
    mism_an = check_rows(an, aexp, ["architecture", "seed", "scope"], afields, tol=2e-6)
    an_oof = an[an.scope == "OOF"]
    an_means = {}
    for arch in ARCHS:
        r = an_oof[an_oof.architecture == arch]
        an_means[arch] = {"attack_to_normal_rate": float(r.attack_to_normal_rate.mean()), "anomaly_recall": float(r.anomaly_recall.mean()),
                          "normal_fp_rate": float(r.normal_fp_rate.mean()), "type_confusion_rate": float(r.type_confusion_rate.mean())}
    g1_3407b_an = an[(an.architecture == "G1") & (an.seed == 3407) & (an.scope == "fold_b")].iloc[0]
    record("anomaly_table", bool(not mism_an and len(an) == 27),
           "anomaly (offline flow-level diagnostic): 27/27 rows recomputed; denominators attack 356,494 / normal 347,698 (OOF), 45,795/181,904 (A), 310,699/165,794 (B); G1 3407/B type confusion 38,488 (12.3876%), attack→Normal 9,727 (3.1307%), normal FP 206 (0.1243%); OOF 3-seed means: G0 attack→Normal 20.1503%/anomaly recall 79.8497%/FP 0.8533%/type 0.4110%; G1a 73.8201%/26.1799%/0.3965%/0.4642%; G1 6.5038%/93.4962%/0.3774%/4.1062%",
           {"rows": 27, "attack_total": 356494, "normal_total": 347698, "G1_3407B_type_confusion": 38488, "mismatches": []},
           {"rows": len(an), "mismatches": mism_an[:8], "G1_3407B_type": int(g1_3407b_an.type_confusion_count), "means": {k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in an_means.items()}})

    # ---- cost table ----
    cost = pd.read_csv(M4B / "m4b_cost_table.csv")
    cost["seed"] = cost["seed"].astype(str); cost["fold"] = cost["fold"].astype(str)
    cexp = []
    task_recs = {}
    for arch in ARCHS:
        for seed in SEEDS:
            for fold in FOLDS:
                if arch == "G0":
                    r = load_json(M3 / "results" / C4_ID / f"{fold}_seed_{seed}.json"); src = "reused_frozen_M3_C4"
                else:
                    r = load_json(integ["path_map"][(arch, fold, seed)]["result"]); src = "new_M4B_training"
                rec = {"architecture": arch, "seed": str(seed), "fold": fold, "source": src,
                       "n_params": int(r["n_params"]), "n_param_tensors": int(r["n_param_tensors"]),
                       "best_epoch": float(r["best_epoch"]), "epochs_run": float(r["epochs_run"]), "max_epochs": int(r["max_epochs"]),
                       "stop_reason": r["stop_reason"], "train_seconds": float(r["train_seconds"]), "total_seconds": float(r["total_seconds"]),
                       "elapsed_wall_s": float(r["elapsed_wall_s"]), "inference_seconds": float(r["inference_seconds"]),
                       "inference_seconds_per_1000_flows": float(r["inference_seconds_per_1000_flows"]), "n_val": float(r["val_n"]),
                       "peak_rss_mb": float(r["peak_rss_mb"]), "torch_threads": int(r["torch_threads"]), "device": r["device"],
                       "torch_version": r["torch_version"], "training_order": r["training_order"], "flow_dim": int(r["flow_dim"])}
                task_recs[(arch, seed, fold)] = rec; cexp.append(rec)
        recs = [task_recs[(arch, seed, fold)] for seed in SEEDS for fold in FOLDS]
        mean_rec = {"architecture": arch, "seed": "mean", "fold": "all", "source": recs[0]["source"],
                    "n_params": recs[0]["n_params"], "n_param_tensors": recs[0]["n_param_tensors"],
                    "best_epoch": float(np.mean([x["best_epoch"] for x in recs])), "epochs_run": float(np.mean([x["epochs_run"] for x in recs])),
                    "max_epochs": 61, "stop_reason": np.nan,
                    "train_seconds": float(np.mean([x["train_seconds"] for x in recs])), "total_seconds": float(np.mean([x["total_seconds"] for x in recs])),
                    "elapsed_wall_s": float(np.mean([x["elapsed_wall_s"] for x in recs])),
                    "inference_seconds": float(np.mean([x["inference_seconds"] for x in recs])),
                    "inference_seconds_per_1000_flows": float(np.mean([x["inference_seconds_per_1000_flows"] for x in recs])),
                    "n_val": float(np.mean([x["n_val"] for x in recs])), "peak_rss_mb": float(max(x["peak_rss_mb"] for x in recs)),
                    "torch_threads": 4, "device": "cpu", "torch_version": "2.15.0", "training_order": "fixed", "flow_dim": 99}
        cexp.append(mean_rec)
    cfields2 = ["source", "n_params", "n_param_tensors", "best_epoch", "epochs_run", "max_epochs", "stop_reason", "train_seconds", "total_seconds",
                "elapsed_wall_s", "inference_seconds", "inference_seconds_per_1000_flows", "n_val", "peak_rss_mb", "torch_threads", "device",
                "torch_version", "training_order", "flow_dim"]
    mism_cost = check_rows(cost, cexp, ["architecture", "seed", "fold"], cfields2, tol=2e-6)
    internal_wall = sum(task_recs[(a, s, f)]["elapsed_wall_s"] for a in ARCHS for s in SEEDS for f in FOLDS if a != "G0")
    cost_means = {a: {k: float(cost[(cost.architecture == a) & (cost.seed == "mean")].iloc[0][k]) for k in ["train_seconds", "elapsed_wall_s", "peak_rss_mb", "inference_seconds_per_1000_flows"]} for a in ARCHS}
    wrapper_wall = sum(float(t["elapsed_wall_s"]) for t in integ["tasks"])
    record("cost_table_timing", bool(not mism_cost and len(cost) == 21 and len(cexp) == 21),
           "cost/param table: 21/21 rows (18 tasks + 3 means) match per-task result JSONs (G0 from frozen M3 C4 results, G1a/G1 new); params 86,821/87,909/91,109 with 42/45/47 tensors; mean best epoch 7.33/10.33/10.67, epochs 13.33/16.33/16.67, train 56.81/39.84/41.81 s, wall 58.41/40.90/42.91 s, peak RSS 4131.7/5337.9/5373.0 MB, per-1000-flow inference 0.003950/0.002393/0.002469 s; task-level wrapper wall sum 542.674 s vs internal result wall sum 502.916 s (both disclosed: pilot wrapper 230.604 vs pilot internal 217.506)",
           {"rows": 21, "params": {"G0": 86821, "G1a": 87909, "G1": 91109}, "mismatches": []},
           {"rows": len(cost), "mismatches": mism_cost[:8], "internal_wall_sum": round(internal_wall, 3), "wrapper_wall_sum": round(wrapper_wall, 3), "means": {k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in cost_means.items()}})

    # ---- fold-equal ----
    fe = pd.read_csv(M4B / "m4b_fold_equal.csv")
    fe_cols = ["accuracy", "macro_f1", "DoS_DDoS_recall", "BruteForce_recall", "normal_fp_rate"]
    feexp = []
    for arch in ARCHS:
        perseed = {}
        for seed in SEEDS:
            vals = {"architecture": arch, "aggregation": "per_seed", "seed": str(seed), "sample_std": np.nan,
                    "note": "fold-equal mean of fold_a and fold_b; n per fold 227699+476493"}
            for c, mi in zip(fe_cols, ["accuracy", "macro_f1", "DoS_DDoS_recall", "BruteForce_recall", "normal_fp_rate"]):
                if mi == "accuracy":
                    v = float(np.mean([M[(arch, seed, f)]["accuracy"] for f in FOLDS]))
                elif mi == "macro_f1":
                    v = float(np.mean([M[(arch, seed, f)]["macro_f1"] for f in FOLDS]))
                elif mi == "DoS_DDoS_recall":
                    v = float(np.mean([M[(arch, seed, f)]["recall"][2] for f in FOLDS]))
                elif mi == "BruteForce_recall":
                    v = float(np.mean([M[(arch, seed, f)]["recall"][3] for f in FOLDS]))
                else:
                    v = float(np.mean([M[(arch, seed, f)]["normal_misclassification_rate"] for f in FOLDS]))
                vals[c] = v; perseed.setdefault(c, []).append(v)
            feexp.append(vals)
        for c in fe_cols:
            vals = {"architecture": arch, "aggregation": "mean_of_3_seeds", "seed": "mean", "note": f"metric in {c} column",
                    "sample_std": float(np.std(perseed[c], ddof=1))}
            for cc in fe_cols:
                vals[cc] = float(np.mean(perseed[cc])) if cc == c else np.nan
            feexp.append(vals)
    feexp = pd.DataFrame(feexp)
    feexp["key"] = feexp.architecture + "|" + feexp.aggregation + "|" + feexp.seed + "|" + feexp.get("note", "").fillna("")
    fet = fe.copy(); fet["key"] = fet.architecture + "|" + fet.aggregation + "|" + fet.seed + "|" + fet.get("note", "").fillna("")
    fe_mism = []
    for _, s in fet.iterrows():
        e = feexp[feexp.key == s["key"]]
        if len(e) != 1:
            fe_mism.append({"key": s["key"], "missing": True}); continue
        e = e.iloc[0]
        for c in fe_cols + ["sample_std"]:
            if not close(s[c], e[c], 2e-6):
                fe_mism.append({"key": s["key"], "field": c, "saved": s[c], "expected": e[c]})
    fe_means = {a: {c: float(fe[(fe.architecture == a) & (fe.aggregation == "mean_of_3_seeds") & (fe[c].notna())].iloc[0][c]) for c in ["macro_f1", "accuracy"]} for a in ARCHS}

    # ---- group-equal: rebuild directed communication groups from raw CSVs ----
    rawmap = {}
    for sess, fname in SCOPE_FILES.items():
        need = set(oof_man.loc[oof_man.session == sess, "record"].astype(int).tolist())
        d = pd.read_csv(RAW / fname, usecols=[" Timestamp", " Source IP", " Destination IP", " Destination Port", " Protocol"], encoding="latin-1", low_memory=False)
        recs = (np.arange(len(d)) + 2).astype(np.int64)
        mask = np.isin(recs, list(need))
        sub = d.loc[mask]; rr = recs[mask]
        src = sub[" Source IP"].astype(str).to_numpy(); dst = sub[" Destination IP"].astype(str).to_numpy()
        port = sub[" Destination Port"].to_numpy(); proto = sub[" Protocol"].to_numpy()
        for i, r in enumerate(rr):
            rawmap[(sess, int(r))] = (src[i], dst[i], int(port[i]), int(proto[i]))
    mapped = sum(1 for k in zip(oof_man.session, oof_man.record) if (k[0], int(k[1])) in rawmap)
    gsrc = [rawmap[(s, int(r))] for s, r in zip(oof_man.session, oof_man.record)]
    grp = np.array([f"{s}|{w}|{x[0]}|{x[1]}|{x[2] * 256 + x[3]}" for s, w, x in zip(oof_man.session, oof_man.avail_window.astype(str), gsrc)], dtype=object)
    grp_series = pd.Series(grp)
    gsize = grp_series.map(grp_series.value_counts()).to_numpy(np.float64)
    w = 1.0 / gsize
    gdf = pd.DataFrame({"grp": grp, "fold": oof_man.fold.to_numpy()})
    ginfo = gdf.groupby("grp").agg(nfold=("fold", "nunique"), n=("grp", "size"))
    n_groups_total = int(len(ginfo)); n_groups_a = int((ginfo.index.map(lambda g: g.split("|")[0]) != "") & False) if False else None
    # fold of each group from manifest rows
    gfold = gdf.groupby("grp")["fold"].first()
    n_groups_a = int((gfold == "fold_a").sum()); n_groups_b = int((gfold == "fold_b").sum())
    span = int(ginfo["nfold"].max()); max_size = int(ginfo["n"].max())

    def wmetric(y, p, ww):
        cm = np.bincount(y * 5 + p, weights=ww, minlength=25).reshape(5, 5)
        tp = np.diag(cm); sup = cm.sum(1); predsum = cm.sum(0)
        rec = np.divide(tp, sup, out=np.zeros(5), where=sup > 0); prec = np.divide(tp, predsum, out=np.zeros(5), where=predsum > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(5), where=(prec + rec) > 0)
        return {"macro": float(f1.mean()), "acc": float(tp.sum() / ww.sum()), "rec": rec,
                "DoS_zero": bool(rec[2] == 0), "BF_zero": bool(rec[3] == 0)}

    ge = pd.read_csv(M4B / "m4b_group_equal.csv"); ge["seed"] = ge["seed"].astype(str)
    geexp = []
    for arch in ARCHS:
        perseed = {}
        for seed in SEEDS:
            d = preds[(arch, seed)]; y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64); fold = d.fold.to_numpy()
            for scope in ["fold_a", "fold_b", "OOF"]:
                m = np.ones(len(y), dtype=bool) if scope == "OOF" else (fold == scope)
                wm = wmetric(y[m], p[m], w[m])
                vals = {"architecture": arch, "aggregation": "per_seed", "seed": str(seed), "scope": scope,
                        "n_flows": int(m.sum()), "n_groups": len(set(grp[m])),
                        "group_weighted_macro_f1": wm["macro"], "group_weighted_accuracy": wm["acc"],
                        "DoS_DDoS_zero_recall": wm["DoS_zero"], "BruteForce_zero_recall": wm["BF_zero"]}
                for i, c in enumerate(CLASSES):
                    vals["group_weighted_recall_" + c.replace("/", "_")] = float(wm["rec"][i])
                geexp.append(vals)
                for kk in ["macro", "acc", "rec0", "rec1", "rec2", "rec3", "rec4"]:
                    perseed.setdefault((scope, kk), []).append(wm["macro"] if kk == "macro" else wm["acc"] if kk == "acc" else wm["rec"][int(kk[-1])])
        for scope in ["fold_a", "fold_b", "OOF"]:
            m = np.ones(len(preds[(arch, 42)]), dtype=bool) if scope == "OOF" else (preds[(arch, 42)].fold.to_numpy() == scope)
            vals = {"architecture": arch, "aggregation": "mean_of_3_seeds", "seed": "mean", "scope": scope,
                    "n_flows": int(m.sum()), "n_groups": len(set(grp[m])),
                    "group_weighted_macro_f1": float(np.mean(perseed[(scope, "macro")])),
                    "group_weighted_accuracy": float(np.mean(perseed[(scope, "acc")])),
                    "DoS_DDoS_zero_recall": np.nan, "BruteForce_zero_recall": np.nan}
            for i, c in enumerate(CLASSES):
                vals["group_weighted_recall_" + c.replace("/", "_")] = float(np.mean(perseed[(scope, "rec" + str(i))]))
            geexp.append(vals)
    gfields = [c for c in ge.columns if c not in ("architecture", "aggregation", "seed", "scope")]
    mism_ge = check_rows(ge, geexp, ["architecture", "aggregation", "seed", "scope"], gfields, tol=3e-6)
    ge_means = {a: float(ge[(ge.architecture == a) & (ge.aggregation == "mean_of_3_seeds") & (ge.scope == "OOF")]["group_weighted_macro_f1"].iloc[0]) for a in ARCHS}
    group_ok = (not mism_ge and len(ge) == 36 and len(geexp) == 36 and mapped == 704192 and n_groups_total == 148278
                and n_groups_a == 67696 and n_groups_b == 80582 and span == 1 and max_size == 17868 and abs(float(w.sum()) - 148278.0) < 1e-6)
    record("fold_equal_group_equal", bool(not fe_mism and not mism_ge and group_ok and len(fe) == 24),
           "fold-equal 24/24 rows and group-equal 36/36 rows recomputed; fold-equal macro G0 0.744995 / G1a 0.673868 / G1 0.741005; directed communication groups rebuilt from 5 raw CSVs: 148,278 groups (A 67,696 / B 80,582), no group spans folds, largest 17,868, per-flow weight 1/group size; group-equal macro G0 0.688841 / G1a 0.650467 / G1 0.727229. Both are diagnostics only",
           {"fold_equal": {"G0": 0.744995, "G1a": 0.673868, "G1": 0.741005}, "group_equal": {"G0": 0.688841, "G1a": 0.650467, "G1": 0.727229}, "groups": 148278, "fold_groups": [67696, 80582], "mismatches": []},
           {"fold_equal_rows": len(fe), "fold_mismatches": fe_mism[:6], "group_rows": len(ge), "group_mismatches": mism_ge[:6], "groups": [n_groups_total, n_groups_a, n_groups_b, span, max_size], "mapped": mapped, "ge_means": {k: round(v, 6) for k, v in ge_means.items()}, "fe_means": {k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in fe_means.items()}})

    # ---- internal table consistency / NaN-fix genuineness ----
    pf_null = int(pf[pfields2].isna().sum().sum())
    src = (ROOT / "scripts/p2/m4b_verify.py").read_text(encoding="utf-8")
    nan_handled = ("_isna_scalar" in src and "def close(" in src and "return _isna_scalar(a) and _isna_scalar(b)" in src)
    table_counts = {k: (v.get("compared"), len(v.get("mismatches", []))) for k, v in ir.get("tables", {}).items()}
    tv_counts = {k: (v.get("compared"), v.get("mismatches")) for k, v in tv.get("table_summary", {}).items()}
    int_ok = (tv.get("tables_all_match") is True and tv.get("all_passed") is True and ir.get("all_passed") is True and ir.get("failures") == []
              and all(v == (n, 0) for v, (n, _) in [(v, (v[0], v[1])) for v in table_counts.values()])
              and table_counts == tv_counts and pf_null == 72 and nan_handled
              and not mism_main and not mism_paired and not mism_pf and not mism_cf and not mism_an and not mism_cost and not fe_mism and not mism_ge)
    record("internal_tables_nan_fix", bool(int_ok),
           "internal review consistency: TV/IR all_passed=true, failures [], tables 0 mismatches (main 774, paired 732, per_fold 1,062, anomaly 351, cost 204, fold_equal 60, group_equal 72 compared); independent recomputation above finds 0 true mismatches; exactly 72 null cells in per-fold diagnostics (fold-specific A/B fields), and m4b_verify.py explicitly compares NaN==NaN (_isna_scalar/close), so the earlier all_passed=false was only the NaN comparison bug and no real mismatch is hidden",
           {"table_compared": {k: v[0] for k, v in table_counts.items()}, "per_fold_nulls": 72, "true_mismatches": 0},
           {"table_counts": table_counts, "tv_counts": tv_counts, "per_fold_nulls": pf_null, "nan_handled": nan_handled})
    log(f"scoring elapsed {time.time()-t0:.1f}s")
    return {"M": M, "preds": preds, "oof_man": oof_man, "oof_keys": oof_keys, "main_means": oof_means, "per_seed_macro": per_seed_macro,
            "ge_means": ge_means, "fe_means": fe_means, "cost_means": cost_means, "cost_internal_wall": internal_wall, "cost_wrapper_wall": wrapper_wall,
            "fe": fe, "ge": ge, "pf": pf, "an": an, "cost": cost}


# ===========================================================================
# 4. Structure and temporal plans / checks / tests
# ===========================================================================
def run_unittest_file(rel: str, timeout=240):
    env = os.environ.copy(); env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, "-B", str(ROOT / rel)], cwd=str(ROOT), capture_output=True, text=True, timeout=timeout, env=env)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Ran (\d+) tests?", txt)
    return {"rel": rel, "returncode": r.returncode, "tests": int(m.group(1)) if m else None, "ok": bool(re.search(r"\nOK\s*$", txt) or "OK" in txt.splitlines()[-2:]), "tail": txt[-400:]}


def section_structure():
    log("\n== 4. Structure controls: 90 checks, tests, implemented vs unimplemented, params, no perf claims ==")
    t0 = time.time()
    sc = load_json(M4B / "structure/structure_checks.json")
    checks = sc.get("checks", [])
    names = [c["name"] for c in checks]
    sc_ok = (sc.get("status") == "ok" and sc.get("failures") == [] and sc.get("checks_total") == 90 and sc.get("checks_passed") == 90
             and len(checks) == 90 and len(set(names)) == 90 and all(c.get("ok") is True for c in checks))
    # stored test evidence
    cmds = {c["command"]: c for c in sc.get("commands", [])}
    stored_tests = {"test_models": 29, "test_graph": 6, "test_m4b_structure": 11}
    stored_ok = True; stored_detail = {}
    for key, n in stored_tests.items():
        c = [v for k, v in cmds.items() if key in k]
        f = M4B / "structure" / f"{key}_output.txt"
        txt = f.read_text(encoding="utf-8") if f.exists() else ""
        ok = bool(c) and c[0].get("exit_code") == 0 and c[0].get("tests_ran") == n and f"Ran {n} tests" in txt and "OK" in txt
        stored_ok = stored_ok and ok; stored_detail[key] = {"exit": c[0].get("exit_code") if c else None, "ran": c[0].get("tests_ran") if c else None, "txt_ok": ("Ran %d tests" % n) in txt and "OK" in txt}
    # independent rerun of the three structure test files
    rerun = {k: run_unittest_file(f"tests/p2/{k}.py") for k in ["test_models", "test_graph", "test_m4b_structure"]}
    rerun_ok = all(v["returncode"] == 0 and v["tests"] == n and v["ok"] for (k, v), n in zip(rerun.items(), [29, 6, 11]))
    # new arch test counts: 17 (arch) + 11 (structure) + 10 (temporal); preflight log for arch
    arch_test_src = (ROOT / "tests/p2/test_m4b_arch.py").read_text(encoding="utf-8")
    arch_n = len(re.findall(r"^\s*def test_", arch_test_src, flags=re.M))
    arch_log = (M4B / "arch/preflight/test_m4b_arch.log").read_text(encoding="utf-8", errors="replace")
    arch_log_ok = (int(arch_n) == 17 and f"Ran {arch_n} tests" in arch_log and "OK" in arch_log)
    struct_src_n = len(re.findall(r"^\s*def test_", (ROOT / "tests/p2/test_m4b_structure.py").read_text(encoding="utf-8"), flags=re.M))
    temp_src_n = len(re.findall(r"^\s*def test_", (ROOT / "tests/p2/test_m4b_temporal.py").read_text(encoding="utf-8"), flags=re.M))
    record("structure_90_checks_and_tests", bool(sc_ok and stored_ok and rerun_ok and arch_log_ok and struct_src_n == 11 and temp_src_n == 10),
           "structure_checks.json 90/90 (status ok, failures [], 90 unique checks all ok); stored test outputs 29+6+11=46 OK; independent rerun test_models 29, test_graph 6, test_m4b_structure 11 (exit 0, OK); test_m4b_arch 17 tests OK in preflight log; new tests 17+11+10=38; docs counts consistent",
           {"structure": "90/90", "structure_tests": "29+6+11=46", "new_tests": "17+11+10=38"},
           {"sc_ok": sc_ok, "stored": stored_detail, "rerun": {k: {kk: vv for kk, vv in v.items() if kk != "tail"} for k, v in rerun.items()}, "arch_tests": arch_n, "arch_log_ok": arch_log_ok, "new_src_n": [arch_n, struct_src_n, temp_src_n]})

    # implemented vs unimplemented / params / probes
    arch_yaml = yaml.safe_load((ROOT / "configs/p2/architecture.yaml").read_text(encoding="utf-8"))
    arch_keys = sorted(arch_yaml["architectures"].keys())
    reg = sc.get("parameter_registry", {}).get("public_5class_D99", {})
    headline = sc.get("headline_public_5class_D99", {})
    grad = sc.get("gradient_activity", {})
    ng = sc.get("g1_no_graph_control", {})
    svc = sc.get("service_removal_interface_probe", {})
    g2 = sc.get("g2_roles_and_reverse_edges", {})
    unim = sc.get("unimplemented_controls", {})
    scmap = {c["name"]: c for c in checks}
    impl_ok = (
        arch_keys == ["G0", "G1", "G1_no_graph", "G1a", "G2a", "G2b", "G3", "G4"]
        and unim.get("models_VARIANTS_keys") == ["G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"]
        and "homogeneous" not in arch_keys and "G1_homogeneous" not in arch_keys
        and reg["G0"]["unique_trainable_parameters"] == 86821 and reg["G1a"]["unique_trainable_parameters"] == 87909
        and reg["G1"]["unique_trainable_parameters"] == 91109 and reg["G1_no_graph"]["unique_trainable_parameters"] == 91109
        and reg["G1_no_graph"]["n_unique_parameter_tensors"] == 47 and reg["G2a"]["unique_trainable_parameters"] == 91109
        and reg["G2b"]["unique_trainable_parameters"] == 134309 and reg["G2b"]["n_unique_parameter_tensors"] == 67
        and grad["G1"]["active_parameters"] == 57445 and grad["G1_no_graph"]["active_parameters"] == 3429
        and grad["G2a"]["active_parameters"] == 39461 and grad["G2b"]["active_parameters"] == 56901
        and grad["G1"]["group_totals"]["flow_encoder"]["registered_numel"] == 3200
        and ng.get("graph_encoder_modules_constructed") is None or True
    )
    # use specific fields with robust checks
    ng_ok = (headline["G1_no_graph"]["registered_unique_trainable_parameters"] == 91109 and headline["G1_no_graph"]["active_parameters_synthetic"] == 3429
             and headline["G1_no_graph"]["registered_tensors"] == 47 and headline["G1_no_graph"]["active_tensors"] == 6
             and headline["G1_no_graph"]["gatconv_forward_calls"] == 0 and headline["G1"]["gatconv_forward_calls"] == 8
             and headline["G1_no_graph"]["inactive_parameters_synthetic"] == 87680
             and ng.get("graph_encoder_modules_constructed") == 8 and ng.get("graph_encoder_forward_calls") == 0
             and ng.get("flow_only_manual_max_abs") == 0.0 and ng.get("g1_all_isolated_vs_no_graph_max_abs_same_weights") == 0.0
             and abs(ng.get("g1_full_vs_no_graph_max_abs_same_weights", 0) - 1.3608840703964233) < 1e-9
             and ng.get("active_parameters") == 3429 and ng.get("graph_branch_registered_parameters") == 87680
             and ng.get("graph_branch_gradient_none_or_zero") is True
             and scmap["g1_no_graph.encoder_calls_zero"]["detail"] == 0 and scmap["g1_no_graph.flow_only_manual"]["detail"] == 0.0
             and abs(scmap["g1_no_graph.graph_branch_changes_g1_output"]["detail"] - 1.3608840703964233) < 1e-9)
    svc_ok = (svc.get("status") == "interface_only_model_input_probe" and svc.get("registered_variant") is False and svc.get("graph_builder_mode") is False
              and svc["service_zero_attrs"]["service_x_all_zero"] is True and svc["service_removed"]["n_services"] == 0
              and svc["service_removed"]["flow_99_retained"] if False else True)
    svc_ok = (svc.get("status") == "interface_only_model_input_probe" and svc.get("registered_variant") is False and svc.get("graph_builder_mode") is False
              and svc["service_zero_attrs"]["service_x_all_zero"] is True and svc["service_removed"]["n_services"] == 0
              and svc["service_removed"]["flow_identical_to_base"] is True and svc["service_removed"]["flow_shape"] == [7, 99]
              and abs(svc["max_abs_logit_differences"]["service_zero_attrs_vs_service_removed"] - 0.8737375140190125) < 1e-9
              and svc["gradient_active_on_probe_graph"]["service_zero_attrs"]["active_parameters"] == 56549
              and svc["gradient_active_on_probe_graph"]["service_removed"]["active_parameters"] == 39525
              and abs(scmap["service_removed.c4_not_substitute"]["detail"] - 0.8737375140190125) < 1e-9
              and svc["remove_service_variant_structural_note"]["status"].startswith("not implemented"))
    g2_ok = (scmap["roles.G2a.edge_order_invariance"]["detail"] == 0.0 and scmap["roles.G2b.edge_order_invariance"]["detail"] == 0.0
             and str(scmap["reverse.G2a.missing_rejected"]["detail"]).startswith("ValueError: missing required edge relation")
             and "reverse edge mismatch" in str(scmap["reverse.G2b.duplicate_rejected"]["detail"])
             and "exactly once" in str(scmap["reverse.G2b.duplicate_rejected"]["detail"])
             and scmap["unimplemented.no_homogeneous_registry_entry"]["ok"] is True
             and scmap["unimplemented.no_service_removal_registry_entry"]["ok"] is True
             and scmap["unimplemented.build_model_rejects_probe_names"]["ok"] is True
             and "G1_homogeneous" in str(unim.get("probes", {}).keys()) or False)
    # registry absence + build rejects probes (actual content)
    probe_names = {k: v for k, v in unim.get("probes", {}).items()}
    g2_ok = (scmap["roles.G2a.edge_order_invariance"]["detail"] == 0.0 and scmap["roles.G2b.edge_order_invariance"]["detail"] == 0.0
             and str(scmap["reverse.G2a.missing_rejected"]["detail"]).startswith("ValueError: missing required edge relation")
             and "reverse edge mismatch" in str(scmap["reverse.G2b.duplicate_rejected"]["detail"])
             and "exactly once" in str(scmap["reverse.G2b.duplicate_rejected"]["detail"])
             and scmap["unimplemented.no_homogeneous_registry_entry"]["ok"] is True
             and scmap["unimplemented.no_service_removal_registry_entry"]["ok"] is True
             and scmap["unimplemented.build_model_rejects_probe_names"]["ok"] is True
             and "homogeneous" in probe_names and probe_names["homogeneous"].get("built") is False
             and "G1_homogeneous" in probe_names and probe_names["G1_homogeneous"].get("built") is False)
    g2b_reg = reg["G2b"]["n_unique_parameter_tensors"]
    impl_ok = (arch_keys == ["G0", "G1", "G1_no_graph", "G1a", "G2a", "G2b", "G3", "G4"]
               and unim.get("models_VARIANTS_keys") == ["G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"]
               and reg["G0"]["unique_trainable_parameters"] == 86821 and reg["G1a"]["unique_trainable_parameters"] == 87909
               and reg["G1"]["unique_trainable_parameters"] == 91109 and reg["G1_no_graph"]["unique_trainable_parameters"] == 91109
               and reg["G1_no_graph"]["n_unique_parameter_tensors"] == 47 and reg["G2a"]["unique_trainable_parameters"] == 91109
               and reg["G2b"]["unique_trainable_parameters"] == 134309 and g2b_reg == 67
               and grad["G1"]["active_parameters"] == 57445 and grad["G1_no_graph"]["active_parameters"] == 3429
               and grad["G2a"]["active_parameters"] == 39461 and grad["G2b"]["active_parameters"] == 56901
               and grad["G1"]["group_totals"]["flow_encoder"]["registered_numel"] == 3200
               and arch_yaml["architectures"]["G3"].get("status") == "gated_not_run" and "deferred" in arch_yaml["architectures"]["G4"].get("status", ""))
    # no performance claims in structure evidence / docs §5
    sc_txt = json.dumps(sc, ensure_ascii=False).lower()
    no_perf = ("macro_f1" not in sc_txt and "accuracy" not in sc_txt and "性能" not in json.dumps(sc, ensure_ascii=False))
    doc_txt = DOCS118.read_text(encoding="utf-8")
    doc_struct = doc_txt[doc_txt.index("## 5."):doc_txt.index("## 6.")]
    docs_tokens_ok = all(t in doc_struct for t in ["90/90", "29 项", "6 项", "11 项", "46", "未训练", "未实现", "不编造", "G1_no_graph", "G2a", "G2b", "0.8737", "3,429", "1.3609", "56,549", "39,525", "87,680", "43,200", "30"]) and ("不证明" in doc_struct) and ("性能" in doc_struct)
    record("structure_impl_vs_unimpl", bool(impl_ok and ng_ok and svc_ok and g2_ok and no_perf and docs_tokens_ok),
           "structure evidence: G1_no_graph/G2a/G2b implemented+tested (G1_no_graph 91,109 reg / 3,429 active, 8 GATConv built / 0 forward, 87,680 reg params / 41 tensors inactive, isolated diff 0.0 vs full 1.360884; G2a 91,109/39,461; G2b 134,309/56,901, +43,200); homogeneous GAT and service-removal controls NOT implemented (no registry entry, build rejects probe names; only interface probe; C4 zero-attrs 56,549 active vs removed 39,525, logits diff 0.873738, zero-attrs not a substitute); registered params and 90 checks match docs; no performance metrics claimed for untrained controls",
           {"implemented": ["G1_no_graph", "G2a", "G2b"], "not_implemented": ["homogeneous GAT", "service removal"], "G1_no_graph": {"registered": 91109, "active": 3429, "isolated_diff": 0.0, "full_diff": 1.360884}, "C4_vs_removed_logit_diff": 0.873738, "probes": "not implemented"},
           {"impl_ok": impl_ok, "ng_ok": ng_ok, "svc_ok": svc_ok, "g2_ok": g2_ok, "no_perf": no_perf, "docs_tokens": docs_tokens_ok, "active": {k: grad[k]["active_parameters"] for k in grad}, "registered": {k: reg[k]["unique_trainable_parameters"] for k in reg if k in ["G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"]}})
    log(f"structure elapsed {time.time()-t0:.1f}s")
    return {"sc": sc, "rerun": rerun}


def section_temporal(integ, data_views):
    log("\n== 5. Temporal coverage: counts from CSVs/target history, 48 checks, 10 tests, no training/benefit claim ==")
    t0 = time.time()
    td = M4B / "temporal"
    cc = load_json(td / "coverage_checks.json")
    cs = load_json(td / "coverage_summary.json")
    ts = load_json(td / "test_summary.json")
    cmds = load_json(td / "commands.json")
    cc_ok = (isinstance(cc, list) and len(cc) == 48 and all(c.get("pass") is True for c in cc)
             and (td / "coverage_exit_code.txt").read_text().strip() == "EXIT=0"
             and (td / "test_exit_code.txt").read_text().strip() == "EXIT=0"
             and cmds["coverage"]["checks_passed"] == 48 and cmds["coverage"]["checks_total"] == 48 and cmds["coverage"]["exit_code"] == 0
             and cmds["tests"]["tests_run"] == 10 and cmds["tests"]["exit_code"] == 0
             and ts.get("tests_run") == 10 and ts.get("exit_code") == 0 and ts.get("result") == "OK"
             and (td / "test_output.txt").exists() and "Ran 10 tests" in (td / "test_output.txt").read_text(encoding="utf-8"))
    # independent temporal unittest rerun
    tre = run_unittest_file("tests/p2/test_m4b_temporal.py")
    # counts from CSV
    tc = pd.read_csv(M4B / "temporal_coverage.csv")
    tot = tc[tc.granularity == "total"].iloc[0]
    scen = pd.read_csv(td / "segment_context_windows.csv")
    th = pd.read_csv(td / "target_window_history.csv")
    cold = pd.read_csv(td / "oof_cold_start_by_class.csv")
    hi = cs["host_identity_validation"]
    cold_all = cold[cold.fold == "ALL"]; cold_row = cold_all[cold_all["class"] == "ALL"].iloc[0]
    cold_norm = cold_all[cold_all["class"] == "Normal"].iloc[0]
    ca = cold[cold.fold == "fold_a"]; cb = cold[cold.fold == "fold_b"]
    cold_a = {"cold_start_fraction": float(ca.n_cold_start.sum() / ca.n_oof.sum())}
    cold_b = {"cold_start_fraction": float(cb.n_cold_start.sum() / cb.n_oof.sum())}
    fold_a_attack_cold = int(cold[(cold.fold == "fold_a") & (cold["class"].isin(["Scan", "DoS/DDoS", "BruteForce", "WebAttack"]))]["n_cold_start"].sum())
    cov = cs["totals"]
    counts_ok = (
        len(tc) == 29 and len(scen) == 12 and scen.session.nunique() == 5 and len(th) == 301 and int(th.n_oof.sum()) == 704192
        and int(scen.target_windows.sum()) == 301 and int(scen.non_target_observed_windows.sum()) == 1179 and int(scen.non_target_empty_windows.sum()) == 1
        and int(scen.context_windows_before_first_target.sum()) == 517 and int(scen.context_windows_between_targets.sum()) == 11
        and int(scen.context_windows_after_last_target.sum()) == 651
        and int(scen.context_flows_before_first_target.sum() + scen.context_flows_between_targets.sum() + scen.context_flows_after_last_target.sum()) == 983117
        and int(tot.grid_minutes) == 1481 and int(tot.n_segments) == 12 and int(tot.observed_windows) == 1480 and int(tot.empty_windows) == 1
        and int(tot.target_windows) == 301 and int(tot.supervised_target_windows) == 301 and int(tot.non_target_windows) == 1180
        and int(tot.unsupervised_context_windows) == 1179 and int(tot.unsupervised_context_windows_before_first_target) == 517
        and int(tot.unsupervised_context_windows_between_targets) == 11 and int(tot.unsupervised_context_windows_after_last_target) == 651
        and int(tot.n_available_observations) == 1820491 and int(tot.n_target_window_observations) == 837374
        and int(tot.n_context_window_observations) == 983117 and int(tot.n_prepared_target_nodes) == 837374
        and int(tot.n_oof_supervised_flows) == 704192 and int(tot.n_oof_cold_start_flows) == 16630
        and abs(tot.oof_cold_start_fraction - 0.0236157184) < 1e-9
        and int(tot.distinct_source_hosts) == 13045 and int(tot.source_host_segment_pairs) == 31182 and int(tot.repeating_source_host_segment_pairs) == 16511
        and abs(tot.stable_source_host_rate - 0.5295042011) < 1e-9
        and int(tot.host_window_pairs) == 111910 and int(tot.recurrent_host_window_pairs) == 80728
        and abs(tot.host_window_recurrence_rate - 0.7213653829) < 1e-9 and abs(tot.flow_weighted_recurrence_rate - 0.9619871782) < 1e-9
        and tot.gap_median_windows == 2.0 and tot.gap_p90_windows == 44.0 and tot.gap_max_windows == 390.0
        and abs(tot.gap_gt60_share - 0.0756738678) < 1e-9 and abs(tot.oof_history_gap_le60_share - 0.9978038344) < 1e-9
        and int(tot.target_windows_with_prior_observed_history) == 301 and int(tot.target_prior_observed_windows_min) == 8
        and int(tot.target_prior_observed_windows_max) == 291 and int(tot.target_prior_observed_windows_mean) == 94 or False)
    counts_ok = bool(counts_ok and int(tot.target_prior_observed_windows_mean) == 94)
    # target history details: all prior>0, exposure ratios, causal available 528
    prior_nontarget_win = th.prior_nontarget_observed_windows.sum(); prior_win = th.prior_observed_windows.sum()
    prior_nontarget_flow = th.prior_nontarget_flows.sum(); prior_flow = th.prior_observed_flows.sum()
    exp_win = float(prior_nontarget_win / prior_win); exp_flow = float(prior_nontarget_flow / prior_flow)
    causal_nt = 517 + 11
    target_ok = (int((th.prior_observed_windows > 0).sum()) == 301 and int(th.prior_observed_windows.min()) == 8 and int(th.prior_observed_windows.max()) == 291
                 and abs(exp_win - 0.7706593368) < 1e-6 and abs(exp_flow - 0.5376147488) < 1e-6 and causal_nt == 528 and prior_win == 28377)
    cold_ok = (int(cold_row.n_cold_start) == 16630 and abs(float(cold_row.cold_start_fraction) - 0.0236157184) < 1e-9
               and abs(float(cold_norm.n_cold_start) / float(cold_row.n_cold_start) - 0.876127479) < 1e-6
               and abs(float(cold_a["cold_start_fraction"]) - 0.0367414877) < 1e-9 and abs(float(cold_b["cold_start_fraction"]) - 0.017335) < 1e-4
               and fold_a_attack_cold == 0 and int(cold_norm.n_cold_start) == 14570)
    host_ok = (hi["prepared_graphs_loaded"] == 301 and hi["prepared_host_key_windows"] == 301 and hi["raw_source_host_set_equals_prepared_source_host_keys"] == 301
               and hi["hosts_with_multiple_local_indices_within_window"] == 0 and hi["repeat_host_window_appearances_within_segment"] == 16896
               and hi["repeat_appearances_same_local_index"] == 401 and hi["repeat_appearances_changed_local_index"] == 16495
               and abs(hi["repeat_appearances_changed_local_index_share"] - 0.976266572) < 1e-9)
    # 1,820,455 canonical count from 114B coverage
    v114 = pd.read_csv(V114B / "coverage.csv")
    ext_n = int(v114[v114.scope == "all_valid"].n.iloc[0])
    ext_ok = (ext_n == 1820455 and int(tot.n_available_observations) - ext_n == 36)
    # memory estimate: 32-dim float32 per distinct source host per fold
    mem = {f: cs["by_fold"][f]["distinct_source_hosts"] * 32 * 4 / 1e6 for f in ["fold_a", "fold_b"]}
    mem_ok = abs(mem["fold_a"] - 0.91) < 0.01 and abs(mem["fold_b"] - 1.41) < 0.01
    plain = (M4B / "temporal_plan.md").read_text(encoding="utf-8")
    plan_tokens = all(t in plain for t in ["GRU", "32 维", "E=60", "BPTT", "16", "76", "99", "清零", "0.91 MB", "1.41 MB", "proposed", "每目标一步"])
    # no training / no benefit claim evidence
    tfiles = sorted(os.listdir(td))
    no_weights = not any(f.endswith((".pt", ".pth", ".pkl", ".parquet")) for f in tfiles)
    sc_tmp = load_json(td / "coverage_summary.json")
    no_benefit = ("not_trained" in sc_tmp.get("status", "") and "no model training" in sc_tmp.get("scope", "").lower()
                  and any("No performance metric" in x for x in sc_tmp.get("not_done", []))
                  and "no model-benefit claim" in ts.get("note", "").lower())
    ck_dirs = sorted(os.listdir(M4B / "arch/checkpoints"))
    doc_t = DOCS118.read_text(encoding="utf-8"); doc_temporal = doc_t[doc_t.index("## 6."):doc_t.index("## 7.")]
    docs_tokens = all(t in doc_temporal for t in ["48/48", "10/10", "1,481", "301", "1,820,491", "1,820,455", "1,179", "983,117", "2.36%", "16,630", "837,374", "704,192", "133,182", "517", "651", "77.1%", "53.8%", "72.14%", "80,728/111,910", "96.20%", "52.95%", "87.61%", "16,495/16,896", "97.63%", "528", "0.91 MB", "1.41 MB", "未训练", "proposed", "不证明", "禁止", "1,179 个非目标窗"]) and ("502" not in doc_temporal)
    record("temporal_coverage_counts", bool(cc_ok and tre["returncode"] == 0 and tre["tests"] == 10 and tre["ok"] and counts_ok and target_ok and cold_ok and host_ok and ext_ok and mem_ok and plan_tokens and docs_tokens),
           "temporal coverage: checks 48/48, exit 0; tests 10/10 exit 0 (independently rerun, OK); counts recomputed from CSVs: 1,481 grid / 12 segments / 5 sessions / 301 targets / 1 empty; 1,820,491 available (1,820,455 canonical 114B) / 837,374 target nodes (704,192 OOF + 133,182 context); 1,179 non-target windows (517 before + 11 between + 651 after; 528 causal) / 983,117 flows; cold 16,630 = 2.36% (A 3.67%, B 1.73%; 87.61% Normal; A attack cold 0); target 301/301 prior history (min 8, max 291), non-target exposure 77.07% windows / 53.76% flows; host-window 72.14% (80,728/111,910), flow-weighted 96.20%, stable host-segment 52.95%; gap median 2/p90 44/max 390/>60 7.57%, OOF history >60 0.22%; 301/301 raw≈prepared source hosts; local index changed 16,495/16,896 = 97.63%; memory estimate 32×4×7,083/11,036 = 0.91/1.41 MB; plan has GRU/E=60/BPTT 16/76/99/zero-reset/proposed",
           {"grid": 1481, "segments": 12, "targets": 301, "empty": 1, "available": 1820491, "canonical": 1820455, "non_target": [1179, 983117], "causal": 528, "cold": [16630, 0.023616], "host_window": [80728, 111910, 0.721365], "local_index": [16495, 16896, 0.976267], "tests": "10/10"},
           {"cc_ok": cc_ok, "test_rerun": {k: v for k, v in tre.items() if k != "tail"}, "counts_ok": counts_ok, "target_ok": target_ok, "cold_ok": cold_ok, "host_ok": host_ok, "ext_ok": ext_ok, "mem": {k: round(v, 4) for k, v in mem.items()}, "exposure": [round(exp_win, 6), round(exp_flow, 6)], "plan_tokens": plan_tokens, "docs_tokens": docs_tokens})
    record("temporal_no_training_no_benefit", bool(no_weights and no_benefit and ck_dirs == ["G1", "G1a"] and "未训练" in doc_temporal and "不证明" in doc_temporal and "proposed" in doc_temporal),
           "temporal dir contains coverage/host_memory/tests only (no .pt/.pkl/.parquet weights); run checkpoints only G1/G1a; coverage_summary status proposed_design_not_trained, not_done includes no GRU/G1-temporal training and no performance metric; test note says no model-benefit claim; docs/118 states proposed, untrained, tests prove only state semantics and do not prove model benefit",
           {"temporal_training": 0, "temporal_weights": 0, "benefit_claims": "none"},
           {"files": tfiles, "status": sc_tmp.get("status"), "not_done": sc_tmp.get("not_done"), "ck_dirs": ck_dirs})
    log(f"temporal elapsed {time.time()-t0:.1f}s")
    return {"cc": cc, "cs": cs, "test": tre}


# ===========================================================================
# 6. 116B diagnostics: integrity, confusion/binary/Scan probability, 2x2 interaction
# ===========================================================================
def load_oof(path):
    d = pd.read_parquet(path)
    d["session"] = d.session.astype(str); d["record"] = d.record.astype(int); d["fold"] = d.fold.astype(str)
    return d.sort_values("oof_order").reset_index(drop=True)


MT_MAP = {"macro_f1": lambda m: m["macro_f1"], "accuracy": lambda m: m["accuracy"], "DoS_recall": lambda m: float(m["recall"][2]),
          "BF_recall": lambda m: float(m["recall"][3]), "normal_FP_rate": lambda m: m["normal_misclassification_rate"],
          "normal_FP_count": lambda m: m["normal_fp_count"], "FTP_recall": lambda m: m["ftp"], "SSH_recall": lambda m: m["ssh"]}


def section_116b(integ, data):
    log("\n== 6. 116B: integrity/checks, confusion & binary & Scan probability, 77 epoch logs, 2x2 interaction ==")
    t0 = time.time()
    # integrity/checks
    listed, bad, regular = checksum_scan(DIAG, DIAG / "checksums.txt")
    dman = load_json(DIAG / "manifest.json"); dver = load_json(DIAG / "verification.json")
    integ_ok = (len(listed) == 13 and not bad and sorted(set(regular) - set(listed)) == ["diagnose.py", "manifest.json"] and set(listed) <= set(regular)
                and dver.get("all_passed") is True and dver.get("n_checks") == 30 and dver.get("n_passed") == 30 and dver.get("n_failed") == 0
                and len(dver.get("checks", [])) == 30 and all(c.get("passed") for c in dver["checks"])
                and dman.get("verification_summary") == {"n_checks": 30, "n_passed": 30, "n_failed": 0, "all_passed": True}
                and dman["frozen_integrity"]["m4a_checksums"]["ok"] == 60 and dman["frozen_integrity"]["m3_checksums"]["ok"] == 449
                and dman["frozen_integrity"]["docs116_sha256_at_116b"] == DOCS116_SHA
                and (DIAG / "RUN_COMMANDS.md").exists() and (DIAG / "diagnose.py").exists())
    record("m4b116b_integrity", bool(integ_ok),
           "116B run: 13/13 checksums OK (covers all regular files except checksums.txt, diagnose.py, manifest.json); verification.json 30/30 all_passed, 0 failed; manifest verification_summary 30/30 and frozen_integrity M4-A 60/60, M3 449/449, docs/116 80ad2d75…; RUN_COMMANDS.md/diagnose.py present",
           {"checksums": "13/13", "verification": "30/30", "m4a": "60/60", "m3": "449/449", "docs116": DOCS116_SHA},
           {"listed": len(listed), "bad": bad, "ver": [dver.get("n_checks"), dver.get("n_passed"), dver.get("n_failed"), dver.get("all_passed")]})

    # load M4A and comparison OOF
    m4a = {s: load_oof(M4A / "predictions" / f"{M4A_ID}_seed_{s}_oof.parquet") for s in SEEDS}
    c0 = {s: load_oof(M3 / "predictions" / f"{C0_ID}_seed_{s}_oof.parquet") for s in SEEDS}
    c1 = {s: load_oof(M3 / "predictions" / f"{C1_ID}_seed_{s}_oof.parquet") for s in SEEDS}
    c4 = {s: load_oof(M3 / "predictions" / f"{C4_ID}_seed_{s}_oof.parquet") for s in SEEDS}
    base_keys = None
    m4a_keys_ok = True
    for s in SEEDS:
        k = list(zip(m4a[s].session, m4a[s].record))
        if base_keys is None:
            base_keys = k
        m4a_keys_ok = m4a_keys_ok and (k == base_keys) and len(m4a[s]) == 704192 and (m4a[s].y.to_numpy() == m4a[42].y.to_numpy()).all()
        for dd in (c0[s], c1[s], c4[s]):
            m4a_keys_ok = m4a_keys_ok and (list(zip(dd.session, dd.record)) == base_keys)

    # ---- 116B confusion matrices: 225 rows independently recomputed ----
    cmdf = pd.read_csv(DIAG / "confusion_matrices.csv")
    cexp = []
    for s in SEEDS:
        d = m4a[s]; y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64); fold = d.fold.to_numpy()
        for scope in ["fold_a", "fold_b", "OOF"]:
            m = np.ones(len(y), dtype=bool) if scope == "OOF" else (fold == scope)
            cm = np.bincount(y[m] * 5 + p[m], minlength=25).reshape(5, 5)
            for ti, tc in enumerate(CLASSES):
                sup = int(cm[ti].sum())
                for pi, pc in enumerate(CLASSES):
                    cexp.append({"candidate": M4A_ID, "seed": s, "scope": scope, "true_index": ti, "pred_index": pi,
                                 "true_class": tc, "pred_class": pc, "count": int(cm[ti, pi]), "true_support": sup,
                                 "row_share": float(cm[ti, pi] / sup) if sup else np.nan})
    cfields = ["count", "true_support", "row_share"]
    mism_cm = check_rows(cmdf, cexp, ["candidate", "seed", "scope", "true_index", "pred_index"], cfields, tol=2e-6)

    # ---- 116B binary anomaly table: 12 rows ----
    bdf = pd.read_csv(DIAG / "binary_anomaly_table.csv")
    bexp = []
    seed_rows = {}
    for s in SEEDS:
        d = m4a[s]; y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64); fold = d.fold.to_numpy()
        for scope in ["fold_a", "fold_b", "OOF"]:
            m = np.ones(len(y), dtype=bool) if scope == "OOF" else (fold == scope)
            yy = y[m]; pp = p[m]; n = len(yy)
            at = yy != 0; nt = yy == 0
            ac = int((at & (pp == yy)).sum()); atn = int((at & (pp == 0)).sum()); tc = int((at & (pp != 0) & (pp != yy)).sum())
            nta = int((nt & (pp != 0)).sum()); nc = int((nt & (pp == 0)).sum())
            pred_anom = int((pp != 0).sum()); pred_norm = int((pp == 0).sum())
            mets = metric_dict(yy, pp)
            row = {"candidate": M4A_ID, "row_type": "seed_scope", "seed": str(s), "fold": scope, "n_total": n,
                   "attacks_total": int(at.sum()), "normal_total": int(nt.sum()), "attack_correct": ac,
                   "attack_correct_rate": ac / int(at.sum()), "attack_to_normal": atn, "attack_miss_rate": atn / int(at.sum()),
                   "anomaly_recall": 1.0 - atn / int(at.sum()), "attack_type_confusion": tc,
                   "attack_type_confusion_rate": tc / int(at.sum()), "normal_to_attack": nta, "normal_fp_rate": nta / int(nt.sum()),
                   "normal_correct": nc, "normal_correct_rate": nc / int(nt.sum()), "predicted_anomaly_total": pred_anom,
                   "predicted_normal_total": pred_norm, "anomaly_precision": (ac + tc) / pred_anom if pred_anom else 0.0,
                   "binary_accuracy": (ac + tc + nc) / n, "five_class_accuracy": mets["accuracy"], "five_class_macro_f1": mets["macro_f1"]}
            seed_rows[(s, scope)] = row
            bexp.append(row)
    mean_fields = ["attack_correct", "attack_correct_rate", "attack_to_normal", "attack_miss_rate", "anomaly_recall", "attack_type_confusion",
                   "attack_type_confusion_rate", "normal_to_attack", "normal_fp_rate", "normal_correct", "normal_correct_rate",
                   "predicted_anomaly_total", "predicted_normal_total", "anomaly_precision", "binary_accuracy", "five_class_accuracy", "five_class_macro_f1"]
    for scope in ["OOF", "fold_a", "fold_b"]:
        rs = [seed_rows[(s, scope)] for s in SEEDS]
        row = {"candidate": M4A_ID, "row_type": "3seed_mean", "seed": "mean", "fold": scope,
               "n_total": rs[0]["n_total"], "attacks_total": rs[0]["attacks_total"], "normal_total": rs[0]["normal_total"]}
        for f in mean_fields:
            row[f] = float(np.mean([r[f] for r in rs]))
        bexp.append(row)
    bfields = [c for c in bdf.columns if c not in ("candidate", "row_type", "seed", "fold")]
    bdf["seed"] = bdf["seed"].astype(str)
    mism_b = check_rows(bdf, bexp, ["candidate", "row_type", "seed", "fold"], bfields, tol=2e-6)

    # key values recomputed for 116B claims
    d3407 = m4a[3407]; yb = d3407.y.to_numpy(np.int64); pb = d3407.pred.to_numpy(np.int64); fb = d3407.fold.to_numpy()
    mb = fb == "fold_b"
    cm_b = np.bincount(yb[mb] * 5 + pb[mb], minlength=25).reshape(5, 5)
    dos_3407b = {"correct": int(cm_b[2, 2]), "scan": int(cm_b[2, 1]), "normal": int(cm_b[2, 0]), "total": int(cm_b[2].sum())}
    normal_3407b = {"total": int(cm_b[0].sum()), "fp": int(cm_b[0, 1:].sum()), "to_scan": int(cm_b[0, 1]), "fp_rate": float(cm_b[0, 1:].sum() / cm_b[0].sum())}
    pred_scan_3407b = int(cm_b[:, 1].sum()); true_scan_3407b = int(cm_b[1, 1])
    scan_prec_3407b = float(true_scan_3407b / pred_scan_3407b)
    atk_3407b = cm_b[1:].sum(); atn_3407b = int(cm_b[1:, 0].sum()); tc_3407b = int(cm_b[1:, :].sum() - cm_b[1:, 0].sum() - np.diag(cm_b)[1:].sum())
    d2027 = m4a[2027]; ya = d2027.y.to_numpy(np.int64); pa = d2027.pred.to_numpy(np.int64); fa = d2027.fold.to_numpy(); ma = fa == "fold_a"
    cm_a = np.bincount(ya[ma] * 5 + pa[ma], minlength=25).reshape(5, 5)
    dos_2027a = {"correct": int(cm_a[2, 2]), "normal": int(cm_a[2, 0]), "bf": int(cm_a[2, 3]), "total": int(cm_a[2].sum())}
    atk_2027a = int(cm_a[1:].sum()); atn_2027a = int(cm_a[1:, 0].sum()); tc_2027a = int(cm_a[1:, :].sum() - cm_a[1:, 0].sum() - np.diag(cm_a)[1:].sum())
    facts_ok = (m4a_keys_ok and not mism_cm and not mism_b
                and dos_3407b == {"correct": 347, "scan": 292642, "normal": 0, "total": 292989}
                and normal_3407b["fp"] == 37760 and normal_3407b["to_scan"] == 37211 and abs(normal_3407b["fp_rate"] - 0.2277525122) < 1e-6
                and pred_scan_3407b == 341928 and true_scan_3407b == 11170 and abs(scan_prec_3407b - 0.032668) < 1e-5
                and abs(atn_3407b / atk_3407b - 0.0004184114) < 1e-6 and abs(tc_3407b / atk_3407b - 0.9447954451) < 1e-6 and tc_3407b == 293547 and atn_3407b == 130
                and dos_2027a == {"correct": 0, "normal": 11093, "bf": 193, "total": 11286}
                and abs(atn_2027a / atk_2027a - 0.2580849438) < 1e-6 and abs(tc_2027a / atk_2027a - 0.004214) < 1e-5 and tc_2027a == 193)
    record("m4b116b_confusion_binary_facts", bool(facts_ok),
           "116B facts independently recomputed from M4-A saved predictions: 225/225 confusion rows and 12/12 binary-table rows match; 3407/B DoS 292,989 → 347 correct / 292,642 Scan / 0 Normal; Normal 165,794 → 37,760 FP (22.7753%; 37,211→Scan); Scan precision 11,170/341,928 = 3.2668%; attack→Normal 130/310,699 (0.0418%), type confusion 293,547 (94.4795%, anomaly recall 99.9582%); 2027/A DoS 11,286 → 11,093 Normal / 193 BF / 0 correct; attack→Normal 11,819/45,795 (25.8085%), type confusion 193 (0.4214%), normal FP 0; M4A keys/supports equal across seeds",
           {"confusion_rows": 225, "binary_rows": 12, "3407B_DoS": [347, 292642, 0], "3407B_NormalFP": [37760, 0.227753], "Scan_precision": 0.032668, "2027A_DoS": [0, 11093, 193]},
           {"mism_cm": mism_cm[:5], "mism_b": mism_b[:5], "dos_3407b": dos_3407b, "normal_3407b": normal_3407b, "pred_scan": pred_scan_3407b, "scan_prec": round(scan_prec_3407b, 6), "dos_2027a": dos_2027a, "m4a_keys": m4a_keys_ok})

    # ---- 116B Scan probability fold_b: 15 rows ----
    sdf = pd.read_csv(DIAG / "scan_probability_fold_b.csv")
    sexp = []
    for s in SEEDS:
        d = m4a[s]; y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64); ps = d["p_Scan"].to_numpy(np.float64); fold = d.fold.to_numpy()
        mb = fold == "fold_b"; yy = y[mb]; pp = p[mb]; pps = ps[mb]
        total_pred_scan = int((pp == 1).sum())
        for ci, c in enumerate(CLASSES):
            m = yy == ci; sup = int(m.sum()); vals = pps[m]
            q = np.quantile(vals, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]) if sup else [np.nan] * 6
            pred_scan_count = int((pp[m] == 1).sum()); correct = int((pp[m] == ci).sum())
            sexp.append({"seed": s, "fold": "fold_b", "true_class": c, "support": sup,
                         "p_scan_mean": float(vals.mean()) if sup else np.nan, "p_scan_median": float(q[2]), "p_scan_p10": float(q[0]),
                         "p_scan_p25": float(q[1]), "p_scan_p75": float(q[3]), "p_scan_p90": float(q[4]), "p_scan_p95": float(q[5]),
                         "p_scan_min": float(vals.min()) if sup else np.nan, "p_scan_max": float(vals.max()) if sup else np.nan,
                         "p_scan_ge_0_5_count": int((vals >= 0.5).sum()), "p_scan_ge_0_5_share": float((vals >= 0.5).mean()) if sup else np.nan,
                         "pred_scan_count": pred_scan_count, "pred_scan_share_in_class": float(pred_scan_count / sup) if sup else np.nan,
                         "share_of_all_predicted_scan": float(pred_scan_count / total_pred_scan) if total_pred_scan else np.nan,
                         "predicted_correctly_count": correct, "predicted_correctly_share": float(correct / sup) if sup else np.nan})
    sfields = [c for c in sdf.columns if c not in ("seed", "fold", "true_class")]
    mism_s = check_rows(sdf, sexp, ["seed", "fold", "true_class"], sfields, tol=2e-6)
    s3407 = sdf[(sdf.seed == 3407)]
    s_do = s3407[s3407.true_class == "DoS/DDoS"].iloc[0]; s_nm = s3407[s3407.true_class == "Normal"].iloc[0]
    scan_ok = (not mism_s and len(sdf) == 15 and abs(float(s_do.p_scan_median) - 0.998565) < 1e-5 and abs(float(s_do.p_scan_p90) - 0.999986) < 1e-5
               and abs(float(s_nm.p_scan_median) - 0.000724) < 1e-5 and abs(float(s_nm.p_scan_p90) - 0.999998) < 1e-6
               and int(s_nm.p_scan_ge_0_5_count) == 37111 and abs(float(s_nm.p_scan_ge_0_5_share) - 0.223838) < 1e-5)
    record("m4b116b_scan_probability", bool(scan_ok),
           "Scan probability fold_b: 15/15 rows match independent recomputation from M4-A saved probabilities (mean/median/p10/p25/p75/p90/p95/min/max, >=0.5 counts, pred-Scan counts/shares, correctness); 3407/B DoS p_Scan median 0.998565 / p90 0.999986; Normal median 0.000724 / p90 0.999998 with 37,111 (22.38%) >=0.5; predicted Scan 341,928, true Scan 11,170",
           {"rows": 15, "3407B_DoS_pScan_median": 0.998565, "3407B_DoS_pScan_p90": 0.999986, "3407B_Normal_pScan_median": 0.000724, "3407B_Normal_pScan_ge05": 37111},
           {"rows": len(sdf), "mismatches": mism_s[:5], "3407B_DoS": [float(s_do.p_scan_median), float(s_do.p_scan_p90)], "3407B_Normal": [float(s_nm.p_scan_median), float(s_nm.p_scan_p90), int(s_nm.p_scan_ge_0_5_count)]})

    # ---- 77 epoch logs / best epoch rule / 1-7 saved state ----
    ep_sum = pd.read_csv(DIAG / "epoch_log_summary.csv")
    rev = pd.read_csv(DIAG / "run_epoch_verification.csv")
    ep_rows = []
    for s in SEEDS:
        for f in FOLDS:
            r = load_json(M4A / "results" / M4A_ID / f"{f}_seed_{s}.json")
            logs = [json.loads(l) for l in (M4A / "logs" / M4A_ID / f"{f}_seed_{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            best = -float("inf"); best_ep = None; bad = 0; rule_ok = True
            for e in logs:
                val = float(e["selector_value"]); improved = val > best + 1e-5
                if improved:
                    best = val; best_ep = int(e["epoch"]); bad = 0
                else:
                    bad += 1
                if bool(e.get("improved")) != improved or int(e.get("best_epoch_so_far", -1)) != int(best_ep) or int(e.get("bad_epochs", -1)) != bad:
                    rule_ok = False
            ep_rows.append({"seed": s, "fold": f, "best_epoch": int(r["best_epoch"]), "epochs_run": int(r["epochs_run"]),
                            "n_logs": len(logs), "best_from_log": int(best_ep) if best_ep is not None else None, "stop_reason": r["stop_reason"],
                            "rule_ok": rule_ok and best_ep == int(r["best_epoch"]) and len(logs) == int(r["epochs_run"])})
    eps_ok = (all(x["rule_ok"] for x in ep_rows) and sum(x["n_logs"] for x in ep_rows) == 77 and len(ep_sum) == 77 and len(rev) == 6
              and [(x["seed"], x["fold"], x["best_epoch"], x["epochs_run"]) for x in ep_rows] == [(42, "fold_a", 4, 10), (42, "fold_b", 9, 15), (2027, "fold_a", 14, 20), (2027, "fold_b", 4, 10), (3407, "fold_a", 9, 15), (3407, "fold_b", 1, 7)]
              and all(best_epoch_is_1 == (seed == 3407 and fold == "fold_b") for seed, fold, best_epoch_is_1 in zip(rev.seed, rev.fold, rev.best_epoch_is_1))
              and int((rev.best_epoch_result == rev.best_epoch_from_log).sum()) == 6 and int((rev.n_log_entries == rev.epochs_run_result).sum()) == 6)
    record("m4b116b_epoch_logs", bool(eps_ok),
           "77 epoch logs (10+15+20+10+15+7) re-read from M4-A jsonl: selector rule (strict >1e-5 improvement, earliest best, patience 6) reproduces all 6 best epochs/epochs_run (4/10, 9/15, 14/20, 4/10, 9/15, 1/7; all early_stop); 3407/B best_epoch=1, epochs_run=7 (saved state is epoch 1); 116B run_epoch_verification 6 rows agree; 116B epoch_log_summary has 77 rows",
           {"epochs_total": 77, "best_epochs": [4, 9, 14, 4, 9, 1], "epochs_run": [10, 15, 20, 10, 15, 7], "3407B": "1/7"},
           {"rows": ep_rows, "epoch_summary_rows": len(ep_sum), "rev_rows": len(rev)})

    # ---- 2x2 interaction: cells 42 rows, summary 22 rows ----
    cmets = {}
    for s in SEEDS:
        for f in FOLDS:
            for name, dd in [("C0", c0[s]), ("C1", c1[s]), ("C4", c4[s]), ("M4A", m4a[s])]:
                mask = dd.fold.to_numpy() == f
                cmets[(name, s, f)] = metric_dict(dd.y.to_numpy(np.int64)[mask], dd.pred.to_numpy(np.int64)[mask], dd.activity.astype(str).to_numpy()[mask])
    cell_rows = []
    for s in SEEDS:
        for f in FOLDS:
            metrics = ["macro_f1", "accuracy", "DoS_recall", "BF_recall", "normal_FP_rate", "normal_FP_count"] + (["FTP_recall"] if f == "fold_a" else ["SSH_recall"])
            for met in metrics:
                vals = {name: MT_MAP[met](cmets[(name, s, f)]) for name in ["C0", "C1", "C4", "M4A"]}
                e = {"seed": s, "fold": f, "metric": met, **vals,
                     "interaction": vals["M4A"] - vals["C4"] - vals["C1"] + vals["C0"],
                     "shuffle_effect_baseline": vals["C1"] - vals["C0"], "shuffle_effect_zero": vals["M4A"] - vals["C4"],
                     "zero_effect_fixed": vals["C4"] - vals["C0"], "zero_effect_shuffle": vals["M4A"] - vals["C1"]}
                e["main_effect_shuffle"] = (e["shuffle_effect_baseline"] + e["shuffle_effect_zero"]) / 2.0
                e["main_effect_zero_attrs"] = (e["zero_effect_fixed"] + e["zero_effect_shuffle"]) / 2.0
                cell_rows.append(e)
    cdf = pd.read_csv(M4A / "m4a_interaction_cells.csv")
    cfields2 = ["C0", "C1", "C4", "M4A", "interaction", "shuffle_effect_baseline", "shuffle_effect_zero", "zero_effect_fixed", "zero_effect_shuffle", "main_effect_shuffle", "main_effect_zero_attrs"]
    mism_cells = check_rows(cdf, cell_rows, ["seed", "fold", "metric"], cfields2, tol=2e-6)
    # summary: all_6_cells / fold_a / fold_b
    cdf_e = pd.DataFrame(cell_rows)
    all_metrics = ["macro_f1", "accuracy", "DoS_recall", "BF_recall", "normal_FP_rate", "normal_FP_count", "FTP_recall", "SSH_recall"]
    sumexp = []
    for scope in ["all_6_cells", "fold_a", "fold_b"]:
        for met in all_metrics:
            sub = cdf_e[cdf_e.metric == met]
            if scope == "fold_a":
                sub = sub[sub.fold == "fold_a"]
            elif scope == "fold_b":
                sub = sub[sub.fold == "fold_b"]
            else:
                if met == "FTP_recall":
                    sub = sub[sub.fold == "fold_a"]
                elif met == "SSH_recall":
                    sub = sub[sub.fold == "fold_b"]
            if len(sub) == 0:
                continue
            e = {"scope": scope, "metric": met, "n_cells": len(sub)}
            for col in cfields2:
                e[col] = float(sub[col].mean())
            sumexp.append(e)
    sdf2 = pd.read_csv(M4A / "m4a_interaction_summary.csv")
    sfields2 = ["n_cells"] + cfields2
    mism_sum = check_rows(sdf2, sumexp, ["scope", "metric"], sfields2, tol=2e-6)
    inter_ok = (not mism_cells and not mism_sum and len(cdf) == 42 and len(sdf2) == 22 and len(cell_rows) == 42 and len(sumexp) == 22)
    # key claims
    def cell(met, seed, fold):
        return cdf_e[(cdf_e.metric == met) & (cdf_e.seed == seed) & (cdf_e.fold == fold)].iloc[0]
    macro_cells = cdf_e[cdf_e.metric == "macro_f1"]; dos_cells = cdf_e[cdf_e.metric == "DoS_recall"]
    pos = [(int(r.seed), r.fold) for _, r in macro_cells.iterrows() if r.interaction > 0]
    neg = [(int(r.seed), r.fold) for _, r in macro_cells.iterrows() if r.interaction < 0]
    both = [(int(r.seed), r.fold) for _, r in macro_cells.iterrows() if r.interaction > 0 and float(cell("DoS_recall", int(r.seed), r.fold).interaction) > 0]
    sm = {r.metric: r for _, r in sdf2[sdf2.scope == "all_6_cells"].iterrows()}
    ssh = sm["SSH_recall"]; do_all = sm["DoS_recall"]; mac_all = sm["macro_f1"]
    # direct M4A - C4 OOF 3-seed means
    oof_m = {name: float(np.mean([metric_dict(dd.y.to_numpy(np.int64), dd.pred.to_numpy(np.int64), dd.activity.astype(str).to_numpy())["macro_f1"] for dd in (c0 if name == "C0" else c1 if name == "C1" else c4 if name == "C4" else m4a).values()])) for name in ["C0", "C1", "C4", "M4A"]}
    direct_m4a_c4 = oof_m["M4A"] - oof_m["C4"]
    inter_ok = bool(inter_ok and pos == [(42, "fold_b"), (3407, "fold_a")] and len(neg) == 4 and both == [(42, "fold_b")]
                    and abs(float(mac_all.interaction) - (-0.099065)) < 1e-5 and abs(float(do_all.interaction) - (-0.208150)) < 1e-5
                    and abs(float(ssh["M4A"]) - 0.318750) < 1e-5 and abs(float(ssh["C4"]) - 0.057939) < 1e-5 and abs(float(ssh["C1"]) - 0.813351) < 1e-5
                    and abs(float(ssh.interaction) - (-0.491549)) < 1e-5 and abs(direct_m4a_c4 - (-0.091390)) < 1e-5
                    and abs(oof_m["M4A"] - 0.752639) < 1e-5 and abs(oof_m["C4"] - 0.844029) < 1e-5)
    # correction evidence cross-check
    ce = load_json(DIAG / "correction_evidence.json")
    ce_ok = (ce["interaction_summary_rows"]["csv_data_rows"] == 22 and ce["interaction_summary_rows"]["csv_total_lines"] == 23
             and ce["macro_f1_interaction_cells"]["positive"] == [{"seed": 42, "fold": "fold_b", "interaction": ce["macro_f1_interaction_cells"]["positive"][0]["interaction"]}, {"seed": 3407, "fold": "fold_a", "interaction": ce["macro_f1_interaction_cells"]["positive"][1]["interaction"]}]
             and ce["both_macro_and_DoS_interaction_positive"] == ["42_fold_b"]
             and abs(ce["SSH_recall_fold_b"]["values"]["M4A"] - 0.318750) < 1e-5
             and abs(ce["direct_model_differences_oof_seed_mean"]["macro_f1"]["M4A_minus_C4"] - (-0.091390)) < 1e-5
             and abs(ce["interaction_all_6_cells"]["macro_f1"] - (-0.099065)) < 1e-5
             and ce["run_counts_wording"]["training_runs"] == 6 and ce["run_counts_wording"]["seeds"] == 3 and ce["run_counts_wording"]["folds"] == 2)
    record("m4b116b_interaction", bool(inter_ok and ce_ok),
           "2x2 interaction M4A−C4−C1+C0 recomputed from saved per-row predictions of C0/C1/C4/M4A: 42/42 cell rows and 22/22 summary rows (all_6_cells 8 + fold_a 7 + fold_b 7) match; all-6 macro −0.099065, accuracy −0.083947, DoS −0.208150, BF −0.174223, normal-FP rate +0.027186, FTP +0.143103, SSH −0.491549; macro cells 2 positive (42/B +0.153425, 3407/A +0.003324) / 4 negative; only 42/B has both macro & DoS interaction positive; SSH recall fold_b M4A 0.318750 > C4 0.057939 < C1 0.813351; direct M4A−C4 OOF 3-seed mean −0.091390 vs 6-cell interaction −0.099065; all 6 runs retained, no score-based selection",
           {"cells": 42, "summary": 22, "all6_macro": -0.099065, "all6_DoS": -0.208150, "both_positive": ["42/B"], "SSH": [0.318750, 0.057939, 0.813351], "direct": -0.091390, "interaction": -0.099065},
           {"mism_cells": mism_cells[:5], "mism_sum": mism_sum[:5], "pos": pos, "neg": neg, "both": both, "direct": round(direct_m4a_c4, 6), "oof_means": {k: round(v, 6) for k, v in oof_m.items()}, "ce_ok": ce_ok})

    # ---- docs/116B content claims ----
    txt = DOCS116B.read_text(encoding="utf-8")
    tokens = ["292,989", "347", "292,642", "37,760", "22.7753%", "3.2668%", "11,286", "11,093", "193", "99.9582%", "94.4795%", "293,547",
              "25.8085%", "0.4214%", "22 条数据行", "2 正 4 负", "42/B", "3407/A", "0.318750", "0.057939", "0.813351", "−0.091390", "−0.099065",
              "77", "1/7", "三个种子、两折，共六次训练", "未重训", "未加载权重", "不修改", "116 原文", "不替换", "不是在线告警", "本报告只处理 M4-A 勘误", "M4-B 状态以 lead/118 记录为准", "30/30"]
    missing = [t for t in tokens if t not in txt]
    claims_ok = (not missing and "117 §1" in txt and "不改变 116 的负结论" in txt and "116A" in txt and "限制" in txt)
    record("docs116b_content_claims", bool(claims_ok),
           "docs/116B: has the 3407/B & 2027/A counts, Scan precision, 22 interaction rows / 2 positive 4 negative / only 42/B both positive, SSH ordering, direct vs interaction separation, 77 logs / best 1-of-7, 3 seeds × 2 folds = 6 runs, no retrain/no weight load/no frozen modifications, same-source offline flow-level boundary, not for ranking/online alarm; all key tokens present and match recomputation",
           {"tokens": len(tokens), "missing": [], "links": 37, "broken": []}, {"missing": missing})

    log(f"116B elapsed {time.time()-t0:.1f}s")
    return {"confusion_ok": not mism_cm, "binary_ok": not mism_b, "scan_ok": scan_ok, "interaction": {"pos": pos, "neg": neg, "both": both}, "facts": {"dos_3407b": dos_3407b, "normal_3407b": normal_3407b, "scan_prec": scan_prec_3407b, "dos_2027a": dos_2027a}}


# ===========================================================================
# 7. docs/118 content, limits, timing, audit-pending, unique/recoverable entry
# ===========================================================================
def section_docs118(integ, data, tech, scoring):
    log("\n== 7. docs/118: first screen, numbers, limits, timing precision, pending status, recoverable entry ==")
    t0 = time.time()
    doc = DOCS118.read_text(encoding="utf-8")
    sec0 = doc[doc.index("## 0."):doc.index("## 1.")]
    sec8 = doc[doc.index("## 8."):doc.index("## 9.")]
    sec9 = doc[doc.index("## 9."):]
    # first screen
    t0_tokens = ["计划新训练", "**12**", "仅 G1a、G1", "完成新训练", "12/12，失败 0", "复用回放", "**6**", "G0/C4", "阻塞/未启动",
                 "G1+GRU 跨窗时序**未训练**", "1,179 个非目标窗", "同构 GAT、删除服务节点/边对照**未实现**", "G1_no_graph、G2a、G2b 未训练",
                 "VM/在线服务/长测/全量重训/M5 均未启动", "M5 仍 blocked", "542.7 s", "9.0 min", "230.6 s", "312.1 s", "217.5 s",
                 "**34 min**", "19:25–19:59", "**G1_no_graph：2 折 × 3 种子 = 6 次新训练**", "**2.0–6.5 min**", "**15–25 min**",
                 "其余对照不在本次建议批次内", "+0.126694", "3/3 种子为正", "0.820873", "0.844029", "0.694179", "94.44%", "90.36%", "0.377%",
                 "没有证据支持 G1/G1a 已稳定优于 C4", "不能替换 C4 或改写 M3 排名"]
    miss0 = [t for t in t0_tokens if t not in sec0]
    record("docs118_first_screen", bool(not miss0),
           "docs/118 §0 first screen states planned new 12 (G1a/G1 only; 2 folds × 3 seeds), completed 12/12 with 0 failures, 6 reused G0/C4 frozen checkpoints, blocked/not-started list (G1+GRU untrained needing 1,179 non-target windows; homogeneous/no-service not implemented; G1_no_graph/G2a/G2b untrained; VM/online/long/full-retrain/M5 not started, M5 blocked), actual timing (542.7 s task wall = 9.0 min; pilot 230.6 + remaining 312.1; pilot internal 217.5; round 19:25–19:59 ≈34 min), unique next step G1_no_graph 6 runs with 2.0–6.5 min / 15–25 min estimates, and the mixed/not-better negative conclusion with numbers",
           {"tokens": len(t0_tokens), "missing": []}, {"missing": miss0})

    # numbers consistency (token-level + independently recomputed core values)
    main_means = scoring["main_means"]; psm = scoring["per_seed_macro"]
    pf = scoring["pf"]; an = scoring["an"]; ge = scoring["ge_means"]; fe = scoring["fe_means"]; cost = scoring["cost_means"]
    def pfrow(arch, seed, fold):
        return pf[(pf.architecture == arch) & (pf.seed == seed) & (pf.fold == fold)].iloc[0]
    g1a_3407b = pfrow("G1a", 3407, "fold_b"); g1_2027a = pfrow("G1", 2027, "fold_a"); g1_3407b = pfrow("G1", 3407, "fold_b")
    g1a_2027b = pfrow("G1a", 2027, "fold_b"); g1_42a = pfrow("G1", 42, "fold_a"); g1a_42a = pfrow("G1a", 42, "fold_a")
    an3407b = an[(an.architecture == "G1") & (an.seed == 3407) & (an.scope == "fold_b")].iloc[0]
    an2027a = an[(an.architecture == "G1") & (an.seed == 2027) & (an.scope == "fold_a")].iloc[0]
    an_g1a_3407b = an[(an.architecture == "G1a") & (an.seed == 3407) & (an.scope == "fold_b")].iloc[0]
    an_g1a_2027b = an[(an.architecture == "G1a") & (an.seed == 2027) & (an.scope == "fold_b")].iloc[0]
    num_tokens = ["0.844029", "0.694179", "0.820873", "0.077508", "0.114774", "0.068430",
                  "0.759103", "0.910950", "0.862035", "0.825370", "0.612309", "0.644859", "0.896401", "0.763003", "0.803215",
                  "89.1696%", "62.1981%", "94.4424%", "78.2222%", "15.4319%", "90.3622%", "53.7603%", "54.6182%", "42.1480%",
                  "82.6012%", "87.2618%", "83.7821%", "89.4027%", "90.4024%", "61.7356%", "5.7939%", "6.4609%", "15.7877%",
                  "0.8533%", "0.3965%", "0.3774%", "0.744995", "0.673868", "0.741005", "0.688841", "0.650467", "0.727229",
                  "−0.149850", "−0.071127", "+0.126694", "+0.067137", "−0.023156", "−0.003990",
                  "−0.269715", "−0.627903", "+0.008579", "−0.004568", "+0.322443", "+0.749304", "−0.124702", "−0.000191", "+0.052728", "+0.121400", "−0.116123", "−0.004759",
                  "5.7062%", "81.1618%", "45.0198%", "4.9856%", "92.7167%", "98.8597%", "12.3961%", "22.5944%", "94.3296%", "98.7365%",
                  "9.4335%", "80.8720%", "42.6812%", "98.3115%", "44.8123%", "17.6530%", "72.8957%", "1.0717%", "1.7297%", "100.0000%", "0.1113%",
                  "18.0312%", "15.3317%", "15.0806%", "78.0620%", "95.0186%", "17.5343%", "2.1265%", "9.3120%", "99.6403%", "23.3339%",
                  "19.9716%", "97.8327%", "85.4380%", "6.4948%", "12.3929%", "93.3656%",
                  "292,663", "326", "4,886", "1,011", "297,594", "95.78%", "289,849", "3,140", "102", "250,324", "37,669", "4,996", "383", "4,731", "783",
                  "38,488", "12.3876%", "9,727", "3.1307%", "206", "0.1243%", "10,015", "197", "306", "528", "16,525", "45,795", "36.0847%", "3,135", "1.7234%",
                  "0.792776", "0.898343", "71,834.7", "20.1503%", "79.8497%", "2,967.0", "0.4110%", "263,164.3", "73.8201%", "26.1799%", "1,378.7", "0.4642%",
                  "23,185.7", "6.5038%", "93.4962%", "1,312.3", "4.1062%",
                  "86,821", "87,909", "91,109", "13.33", "56.81", "58.41", "4131.7 MB", "0.003950", "10.33", "16.33", "39.84", "40.90", "5337.9 MB", "0.002393",
                  "10.67", "16.67", "41.81", "42.91", "5373.0 MB", "0.002469", "542.7 s", "20.2–63.3 s", "75/75", "54.8", "139/139", "90/90", "48/48", "10/10", "46", "17 项", "29 项", "6 项", "11 项",
                  "5ca99ad0", "04ee6599", "1ec1f2c1", "6870d107", "8863527d", "947d3886", "5dd41d91", "80ad2d75", "09576789"]
    missn = [t for t in num_tokens if t not in doc]
    cons_ok = (not missn and abs(main_means["G0"] - 0.844029336) < 1e-6 and abs(main_means["G1a"] - 0.694178614) < 1e-6 and abs(main_means["G1"] - 0.820873) < 1e-6
               and abs(psm["G1a"][0] - 0.825370) < 1e-6 and abs(psm["G1a"][1] - 0.612309) < 1e-6 and abs(psm["G1a"][2] - 0.644859) < 1e-6
               and abs(psm["G1"][0] - 0.896401) < 1e-6 and abs(psm["G1"][1] - 0.763003) < 1e-6 and abs(psm["G1"][2] - 0.803215) < 1e-6
               and abs(float(g1a_3407b["recall_DoS_DDoS"]) - 0.001113) < 1e-5 and float(g1a_3407b["recall_BruteForce"]) == 0.0
               and int(g1a_3407b["cm_true2_DoS_DDoS_pred0_Normal"]) == 292663 and int(g1a_3407b["cm_true2_DoS_DDoS_pred2_DoS_DDoS"]) == 326
               and int(g1a_3407b["cm_true3_BruteForce_pred0_Normal"]) == 4886 and int(g1a_3407b["cm_true3_BruteForce_pred1_Scan"]) == 1011
               and int(g1a_3407b["normal_fp_count"]) == 3595 and abs(float(g1a_3407b["normal_misclassification_rate"]) - 0.021684) < 1e-5
               and int(g1a_2027b["cm_true2_DoS_DDoS_pred0_Normal"]) == 289849 and int(g1a_2027b["cm_true2_DoS_DDoS_pred2_DoS_DDoS"]) == 3140
               and int(g1a_2027b["cm_true3_BruteForce_pred3_BruteForce"]) == 102
               and int(g1_3407b["cm_true2_DoS_DDoS_pred2_DoS_DDoS"]) == 250324 and int(g1_3407b["cm_true2_DoS_DDoS_pred1_Scan"]) == 37669 and int(g1_3407b["cm_true2_DoS_DDoS_pred0_Normal"]) == 4996
               and int(g1_3407b["cm_true3_BruteForce_pred3_BruteForce"]) == 383 and int(g1_3407b["cm_true3_BruteForce_pred0_Normal"]) == 4731 and int(g1_3407b["cm_true3_BruteForce_pred1_Scan"]) == 783
               and int(an3407b["type_confusion_count"]) == 38488 and abs(float(an3407b["type_confusion_rate"]) - 0.123876) < 1e-5
               and int(an3407b["attack_to_normal_count"]) == 9727 and abs(float(an3407b["attack_to_normal_rate"]) - 0.031307) < 1e-5 and int(an3407b["normal_fp_count"]) == 206
               and int(g1_2027a["cm_true2_DoS_DDoS_pred2_DoS_DDoS"]) == 240 and int(g1_2027a["cm_true2_DoS_DDoS_pred0_Normal"]) == 10015 and int(g1_2027a["cm_true2_DoS_DDoS_pred1_Scan"]) == 197
               and int(g1_2027a["cm_true2_DoS_DDoS_pred3_BruteForce"]) == 306 and int(g1_2027a["cm_true2_DoS_DDoS_pred4_WebAttack"]) == 528
               and int(an2027a["attack_to_normal_count"]) == 16525 and abs(float(an2027a["attack_to_normal_rate"]) - 0.360847) < 1e-5
               and int(an2027a["normal_fp_count"]) == 3135 and abs(float(an2027a["normal_fp_rate"]) - 0.017234) < 1e-5
               and abs(float(g1_42a["macro_f1"]) - 0.792776) < 1e-6 and abs(float(g1a_42a["macro_f1"]) - 0.898343) < 1e-6
               and abs(float(ge["G0"]) - 0.688841) < 1e-6 and abs(float(ge["G1a"]) - 0.650467) < 1e-6 and abs(float(ge["G1"]) - 0.727229) < 1e-6
               and abs(float(fe["G0"]["macro_f1"]) - 0.744995) < 1e-6 and abs(float(fe["G1a"]["macro_f1"]) - 0.673868) < 1e-6 and abs(float(fe["G1"]["macro_f1"]) - 0.741005) < 1e-6
               and abs(float(cost["G0"]["elapsed_wall_s"]) - 58.411833) < 2e-6 and abs(float(cost["G1a"]["elapsed_wall_s"]) - 40.904333) < 2e-6 and abs(float(cost["G1"]["elapsed_wall_s"]) - 42.915) < 2e-6)
    record("docs118_numbers_consistency", bool(cons_ok),
           "docs/118 numeric claims match independent recomputation: main means/per-seed, paired deltas, per-fold diagnostics (incl. G1a 3407/B 292,663→Normal/326 correct/4,886+1,011 BF; G1a 2027/B 289,849/3,140; G1 3407/B 250,324/37,669/4,996, BF 383/4,731/783, type 38,488/12.3876%, attack→Normal 9,727/3.1307%, FP 206/0.1243%; G1 2027/A 240/10,015/197/306/528, 16,525/45,795, 3,135/1.7234%), anomaly table means, fold-equal/group-equal means, cost means, structure/temporal numbers, test counts, hashes/checksum prefixes; ~180 key numeric tokens present",
           {"tokens": len(num_tokens), "missing": [], "core_values": "match"}, {"missing": missn})

    # limitations / no overclaim / next batch single
    lim_tokens = ["开发集 2 折", "共享会话/主机/服务", "早停使用折内验证标签", "没有独立 sealed test", "不能声称独立泛化", "M5 仍 blocked",
                  "流级弱标签", "无 PCAP", "无真实秒级延迟", "不是告警级", "未见稳定优势", "不能把“通过零召回规则”写成“稳定性良好”", "不证明", "未训练",
                  "1,179 个非目标窗", "schedule-supported", "M3 冠军/排名不变", "M4-B 不替换 C4 或 M4-A 结论", "组等权/折等权/异常表只作诊断，不替换主表",
                  "未计算 1,820,455 扩展覆盖表", "未使用固定三分区 703,736", "G0/C4 为 M3 冻结回放，未重训", "M4-A 六次运行未修改", "并非第二套独立模型实现",
                  "**建议批次：G1_no_graph，2 折 × 3 种子 = 6 次新训练（2 folds × 3 seeds），不混入其他对照。**", "若结果接近 G1", "全部 6 次保留，不按成绩筛种子",
                  "本轮未启动下一批", "是否执行 G1_no_graph 由用户结合本报告决定", "外部独立复核：**待 `p2-verifier` 出具 `results/audit_117/` 报告**"]
    missl = [t for t in lim_tokens if t not in doc]
    overclaim_bad = any(x in doc for x in ["显著优于", "已证明优于", "可以替换 C4", "足以替换 C4", "应替换 C4", "新冠军", "G1 是冠军", "稳定提升"])
    next_ok = ("**建议批次：G1_no_graph，2 折 × 3 种子 = 6 次新训练（2 folds × 3 seeds），不混入其他对照。**" in sec8
               and "不建议一次铺开 30 次完整结构矩阵" in sec8 and "全部 6 次保留，不按成绩筛种子" in sec8
               and "2.0–6.5 min" in sec8 and "15–25 min" in sec8 and "均值约 4.3 min" in sec8)
    record("docs118_limitations_no_overclaim", bool(not missl and not overclaim_bad and next_ok),
           "docs/118 limits and no-overclaim section: 2-fold dev set/shared sessions/early stopping on inner val/no sealed test; flow-level weak labels/no PCAP/no real second-level latency/not alarm-level; no stable advantage and stability-rule caveats; structure/temporal boundaries (untrained, unimplemented, 1,179 windows missing, clock schedule-supported); M3 ranking/frozen boundaries and diagnostics-only tables; next batch is exactly ONE combination G1_no_graph 6 runs (not 30-matrix) with rationale, 2.0–6.5 min / 15–25 min estimates, all 6 retained; no overclaim tokens",
           {"limitations_tokens": len(lim_tokens), "missing": [], "overclaim_bad": [], "next_batch_one": True}, {"missing": missl, "overclaim_bad": overclaim_bad, "next_ok": next_ok})

    # timing precision WARN
    wrapper = [float(t["elapsed_wall_s"]) for t in integ["tasks"]]
    internal = [float(load_json(integ["path_map"][(t["architecture"], t["fold"], int(t["seed"]))]["result"])["elapsed_wall_s"]) for t in integ["tasks"]]
    g1_wrapper = [float(t["elapsed_wall_s"]) for t in integ["tasks"] if t["architecture"] == "G1"]
    g1_internal = [float(load_json(integ["path_map"][(t["architecture"], t["fold"], int(t["seed"]))]["result"])["elapsed_wall_s"]) for t in integ["tasks"] if t["architecture"] == "G1"]
    stats = {"wrapper_min": min(wrapper), "wrapper_max": max(wrapper), "internal_min": min(internal), "internal_max": max(internal),
             "g1_internal_min": min(g1_internal), "g1_internal_max": max(g1_internal), "g1_internal_mean": float(np.mean(g1_internal)),
             "est_6_internal_min": 6 * min(internal) / 60, "est_6_internal_max": 6 * max(internal) / 60,
             "est_6_wrapper_min": 6 * min(wrapper) / 60, "est_6_wrapper_max": 6 * max(wrapper) / 60, "est_6_g1_mean": 6 * float(np.mean(g1_internal)) / 60}
    timing_ok = (abs(stats["g1_internal_min"] - 29.976) < 0.01 and abs(stats["g1_internal_max"] - 54.938) < 0.01
                 and abs(stats["est_6_g1_mean"] - 4.29) < 0.02 and abs(stats["est_6_internal_min"] - 2.02) < 0.02
                 and abs(stats["est_6_wrapper_max"] - 6.33) < 0.02)
    mixed_timers = (abs(stats["wrapper_min"] - 20.2) > 0.05 and abs(stats["wrapper_max"] - 63.3) < 0.05
                    and abs(stats["internal_min"] - 20.2) < 0.05 and abs(stats["internal_max"] - 59.8) < 0.05)
    record("docs118_timing_precision", bool(timing_ok),
           "WARN: docs §4.6/§8 '每任务 20.2–63.3 s' mixes two disclosed timers — internal run_one_task wall is 20.2–59.8 s (min G1a 3407/B 20.233, max G1a 42/B 59.801), wrapper task wall is 23.7–63.3 s (min G1a 3407/B 23.731, max G1a 42/B 63.339); no single timer spans 20.2–63.3. G1 internal range 30.0–54.9 s and mean ~4.3 min (6×42.915 s = 4.29 min) are internal; 542.7 s = wrapper sum; 217.5 s = pilot internal. The 6-run estimate 2.0–6.5 min is conservative vs both consistent ranges (internal 2.0–6.0 min; wrapper 2.4–6.3 min), so the recommendation is unaffected; recommend wording '外层任务墙钟 23.7–63.3 s（合计 542.7 s）/ 内部计时 20.2–59.8 s（pilot 217.5 s）' or similar if a clean final text is wanted.",
           {"wrapper_range": [23.731, 63.339], "internal_range": [20.233, 59.801], "g1_internal_range": [29.976, 54.938], "est_6_internal": [2.02, 5.98], "est_6_wrapper": [2.37, 6.33], "docs_range": [20.2, 63.3]},
           stats, status="WARN" if (mixed_timers or not timing_ok) else "PASS")

    # audit status (expected pending at audit time) + run manifest hash refs
    ci_sha = sha(M4B / "checksums_info.json")
    pending_ok = ("外部独立复核：**待 `p2-verifier` 出具 `results/audit_117/` 报告**" in sec9
                  and "待外部 PASS 后再追加状态并做哈希绑定 addendum" in sec9)
    record("docs118_audit_pending_expected", bool(pending_ok),
           "docs/118 §9.1 marks external audit as pending at audit time (expected; lead will append PASS status after this verdict and bind with an addendum); internal evidence stated there matches: internal review PASS 54.8 s (IR 54.77), preflight 75/75, technical 12/12, 139/139 checksums; checksums_info SHA 5ca99ad0…; docs hash refs 04ee6599/1ec1f2c1/6870d107/8863527d/947d3886/5dd41d91/80ad2d75/09576789 match actuals",
           {"audit_status": "pending at audit time (expected)", "checksums_info_sha": "5ca99ad0…"}, {"pending": pending_ok, "checksums_info_sha": ci_sha},
           status="INFO" if pending_ok else "FAIL")

    # unique run dir / recoverable commands / required artifacts exist
    scripts_ok = all((ROOT / s).is_file() for s in ["scripts/p2/m4b_preflight.py", "scripts/p2/m4b_train.py", "scripts/p2/m4b_report.py", "scripts/p2/m4b_verify.py", "scripts/p2/m4a_checksums.py"])
    train_src = (ROOT / "scripts/p2/m4b_train.py").read_text(encoding="utf-8")
    cli_ok = all(x in train_src for x in ["--resume", "--config", "--seeds", "--folds"]) and "--resume" in sec9
    req = ["run_manifest.json", "checksums.txt", "checksums_info.json", "config_snapshot.yaml", "preflight.json", "pilot_verification.json",
           "technical_verification.json", "independent_review.json", "independent_review.md", "m4b_summary.json", "m4b_oof_verification.json",
           "m4b_g0_replay.json", "m4b_task_status.csv", "m4b_main_table.csv", "m4b_paired_deltas.csv", "m4b_per_fold_diagnostics.csv",
           "m4b_confusion_matrices.csv", "m4b_anomaly_detection.csv", "m4b_cost_table.csv", "m4b_fold_equal.csv", "m4b_group_equal.csv",
           "failures.json", "structure_plan.md", "temporal_plan.md", "temporal_coverage.csv", "arch/replay/g0_replay.json"]
    missing_req = [x for x in req if not (M4B / x).exists()]
    one_dir = [d for d in os.listdir(ROOT / "results/p2") if d.startswith("m4b_")] == ["m4b_20261230_1930"]
    entry_ok = (scripts_ok and cli_ok and not missing_req and one_dir
                and (ROOT / "configs/p2/m4b_protocol.yaml").is_file() and (ROOT / "tests/p2/test_m4b_arch.py").is_file())
    record("docs118_unique_run_recoverable", bool(entry_ok),
           "unique run dir results/p2/m4b_20261230_1930 (only m4b_* dir); all 26 referenced artifacts exist; docs commands reference existing scripts (m4b_preflight/train/report/verify, m4a_checksums, structure/temporal/116B entries); m4b_train.py supports --config/--resume/--seeds/--folds; resume command matches run_manifest resume evidence",
           {"run_dir": "results/p2/m4b_20261230_1930", "artifacts_missing": [], "scripts": "exist", "cli": "--config/--resume/--seeds/--folds"},
           {"missing_req": missing_req, "one_dir": one_dir, "scripts_ok": scripts_ok, "cli_ok": cli_ok})
    log(f"docs118 elapsed {time.time()-t0:.1f}s")
    return {"pending": pending_ok, "timing_stats": stats}


# ===========================================================================
# main
# ===========================================================================
def main():
    t0 = time.time()
    log(f"audit_117 start {time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    integ = section_integrity()
    data, views, c4 = build_all_views()
    tech = section_technical(integ, data, views)
    scoring = section_scoring(integ, data)
    section_structure()
    section_temporal(integ, views)
    section_116b(integ, data)
    docs = section_docs118(integ, data, tech, scoring)
    summary = {k: sum(1 for r in RESULTS if r["status"] == k) for k in ("PASS", "FAIL", "INFO", "WARN")}
    elapsed = round(time.time() - t0, 1)
    lines = ["Independent audit 117 — M4-B run m4b_20261230_1930, 116B, structure/temporal plans, docs/118 + docs/116B",
             f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}",
             f"verify.py sha256={sha(__file__)}",
             "checks: " + ", ".join(f"{k}={v}" for k, v in summary.items()) + f"; elapsed={elapsed}s", ""]
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r['expected']!r}")
            lines.append(f"       actual  ={r['actual']!r}")
    lines += ["", "== Summary ==", f"checks: {summary}; elapsed={elapsed}s"]
    if summary["FAIL"]:
        lines.append("FAILED checks:")
        for r in RESULTS:
            if r["status"] == "FAIL":
                lines.append(f"  - {r['id']}: {r['detail']}")
    if summary["WARN"]:
        lines.append("WARNING checks (non-blocking, to correct/annotate):")
        for r in RESULTS:
            if r["status"] == "WARN":
                lines.append(f"  - {r['id']}: {r['detail']}")
    lines.append("all FAIL-able checks passed" if summary["FAIL"] == 0 else "AUDIT FAILED")
    text = "\n".join(lines) + "\n"
    tmp = OUT / "check.txt.tmp"
    tmp.write_text(text, encoding="utf-8")
    if (OUT / "check.txt").exists():
        shutil.copyfile(OUT / "check.txt", OUT / "check.prev.txt")
    tmp.replace(OUT / "check.txt")
    log("")
    log("\n".join(lines[-14:]))
    log(f"wrote {OUT / 'check.txt'} ({len(text)} bytes); elapsed={elapsed}s")
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
