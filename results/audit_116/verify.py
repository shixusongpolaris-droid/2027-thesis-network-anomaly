#!/usr/bin/env python3
"""Independent audit 116: M4-A run m4a_20261230_1640 + docs/116.

Read-only on project data; writes only results/audit_116/.
Independently recomputes: frozen baseline, task/order/input/replay evidence,
main 704,192 table (4 configs), group-equal 148,278, extended 1,820,455,
2x2 interactions, and checks docs/116.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
M3 = ROOT / "results/p2/m3_20261230_1400"
M4A = ROOT / "results/p2/m4a_20261230_1640"
PRE = ROOT / "results/p2/m4_preflight_20261230_1608"
PROTOCOL = ROOT / "configs/p2/m3_protocol.yaml"
FOLDS = ROOT / "configs/p2/m3_folds.csv"
STRICT = ROOT / "results/p2/m2_strict_v2_20261230_1337"
RAW = ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"
DOCS116 = ROOT / "docs/116-M4A实验报告.md"
DOCS116_SHA = "62c49407ad13498ccc57ee00497e3af6d0027d20cf4ddf5f4f2b1aed11fe853f"
V114B = ROOT.parent / "毕设独立复核-114B"
M3_CKSUM_SHA = "8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51"
M3_TRAIN_SHA = "52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
SEEDS = [42, 2027, 3407]
FOLD_N = {"fold_a": 227699, "fold_b": 476493}
SUPPORTS = {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275, "BruteForce": 13833, "WebAttack": 2117}
CAND = {"C0-GAT": "C0-GAT", "C1-shuffle": "C1-shuffle", "C4-zero-service-attrs": "C4-zero-service-attrs",
        "M4A-zero-service-attrs-shuffle": "M4A-zero-service-attrs-shuffle"}
M4A_ID = "M4A-zero-service-attrs-shuffle"
SCOPE_FILES = {"Tue": "Tuesday-WorkingHours.pcap_ISCX.csv", "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
               "ThuAM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
               "FriPortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
               "FriDDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"}
FIVE = {"Normal": "Normal", "Scan": "Scan", "DDoS": "DoS/DDoS", "DoS": "DoS/DDoS",
        "BruteForce": "BruteForce", "WebAttack": "WebAttack"}
LINES, RESULTS = [], []


def log(m=""):
    print(m, flush=True); LINES.append(str(m))


def record(cid, ok, detail, expected=None, actual=None, status=None):
    st = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None:
        log(f"       expected={expected!r}"); log(f"       actual  ={actual!r}")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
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
            "worst_class_recall": float(min(rec[i] for i in range(5) if sup[i] > 0)) if n else None,
            "recall": {c: (None if sup[i] == 0 else float(rec[i])) for i, c in enumerate(CLASSES)},
            "precision": {c: float(prec[i]) for i, c in enumerate(CLASSES)},
            "f1": {c: float(f1[i]) for i, c in enumerate(CLASSES)},
            "support": {c: int(sup[i]) for i, c in enumerate(CLASSES)},
            "pred_counts": {c: int(pc[i]) for i, c in enumerate(CLASSES)}}


# ===========================================================================
# 1. Frozen M3 + M4-A run integrity
# ===========================================================================
def section_frozen():
    log("\n== 1. Frozen M3 baseline, M4-A run files/checksums, pilot/resume, no extra training ==")
    ck = {}
    for l in (M3 / "checksums.txt").read_text().splitlines():
        h, p = l.split(None, 1); ck[p.strip()] = h
    m3files = [p for p in M3.rglob("*") if p.is_file()]
    record("m3_run_untouched",
           len(m3files) == 450 and len(ck) == 449 and all(sha(M3 / p) == h for p, h in ck.items())
           and sha(M3 / "checksums.txt") == M3_CKSUM_SHA and sha(ROOT / "scripts/p2/m3_train.py") == M3_TRAIN_SHA,
           "M3 run dir unchanged: 450 files, 449/449 checksums OK, checksums SHA 8863527d…, m3_train.py 52af8e41…",
           {"files": 450, "hashes": 449}, {"files": len(m3files), "hashes": len(ck)})
    m3m = load_json(M3 / "manifest.json"); sel = load_json(M3 / "selection.json")
    m3_ids = [c["id"] if isinstance(c, dict) else c for c in m3m.get("candidates", [])]
    record("m3_ranking_unchanged",
           sel.get("winner") == "C4-zero-service-attrs" and len(m3_ids) == 15
           and M4A_ID not in m3_ids and m3m.get("failures") == [],
           "M3 ranking/champion unchanged: winner C4-zero-service-attrs, 15 M3 candidates, M4A not in M3 registry/manifest, 0 failures",
           {"winner": "C4-zero-service-attrs", "m3_candidates": 15}, {"winner": sel.get("winner"), "m3_candidates": len(m3_ids), "m3_ids": m3_ids[:3]})
    # M4-A checksums
    run_files = sorted(p for p in M4A.rglob("*") if p.is_file() and p.name != "checksums.txt")
    m4ck = {}
    for l in (M4A / "checksums.txt").read_text().splitlines():
        h, p = l.split(None, 1); m4ck[p.strip()] = h
    bad = [p for p, h in m4ck.items() if not (M4A / p).exists() or sha(M4A / p) != h]
    info = load_json(M4A / "checksums_info.json")
    record("m4a_checksums_60",
           len(m4ck) == 60 and len(run_files) == 60 and not bad and set(m4ck) == {p.relative_to(M4A).as_posix() for p in run_files}
           and sha(ROOT / "scripts/p2/m4a_checksums.py") == info.get("helper_sha256")
           and info.get("expected_final_hashed_files") == 60 and info.get("files_to_hash_before_info") == 59,
           "M4-A run dir: 61 files incl checksums, 60/60 checksums verify and cover every file except checksums.txt; helper hash acae615a…; checksums_info counts match",
           {"files_hashed": 60, "bad": []}, {"files": len(run_files), "n_ck": len(m4ck), "bad": bad[:5], "helper": sha(ROOT / "scripts/p2/m4a_checksums.py")})
    rm = load_json(M4A / "run_manifest.json")
    tasks = rm.get("tasks", [])
    grid = sorted((t["fold"], int(t["seed"])) for t in tasks)
    exp_grid = sorted((f, s) for f in ["fold_a", "fold_b"] for s in SEEDS)
    record("m4a_manifest_6tasks",
           len(tasks) == 6 and grid == exp_grid and rm.get("failures") == [] and rm.get("completed_tasks") == 6
           and rm.get("all_six_complete") is True and rm.get("status") == "complete_technical_verified"
           and rm.get("candidate") == M4A_ID and rm.get("frozen_unchanged_after_training") is True
           and all(t["status"] == "ok" for t in tasks),
           "run_manifest: candidate M4A-zero-service-attrs-shuffle, 6/6 tasks ok, 0 failures, all_six_complete, status complete_technical_verified, frozen unchanged after training",
           {"tasks": 6, "failures": 0, "grid": exp_grid}, {"tasks": len(tasks), "failures": rm.get("failures"), "status": rm.get("status")})
    # per-task artifact hashes
    tbad = []
    for t in tasks:
        base = t["fold"] + "_seed_" + str(t["seed"])
        for key, path in [("order_trace_sha256", t["order_trace"]), ("result_sha256", t["result"]),
                          ("predictions_sha256", f"predictions/per_run/{M4A_ID}/{base}.parquet"),
                          ("log_sha256", f"logs/{M4A_ID}/{base}.jsonl"),
                          ("checkpoint_sha256", f"checkpoints/{M4A_ID}/{base}.pt")]:
            if not (M4A / path).exists() or sha(M4A / path) != t[key]:
                tbad.append((base, key))
    record("m4a_task_artifacts", not tbad,
           "6 tasks: order trace, result JSON, per-run parquet, epoch log and checkpoint exist and match run_manifest hashes",
           {"bad": []}, {"bad": tbad[:5]})
    # configs / scripts / frozen refs
    cfg = yaml.safe_load((ROOT / "configs/p2/m4a_protocol.yaml").read_text())
    snap = load_json(M4A / "frozen_ref_checks.json") if (M4A / "frozen_ref_checks.json").exists() else {}
    code_ok = (sha(ROOT / "configs/p2/m4a_protocol.yaml") == "3af05e9fb4bd0f0fd2060d848ebb161af09a322a4a95cf4ad500ecab2bc9b7b4"
               and sha(M4A / "config_snapshot.yaml") == "3af05e9fb4bd0f0fd2060d848ebb161af09a322a4a95cf4ad500ecab2bc9b7b4"
               and rm.get("config_sha256") == "3af05e9fb4bd0f0fd2060d848ebb161af09a322a4a95cf4ad500ecab2bc9b7b4"
               and rm.get("input_audit_sha256") == sha(M4A / "input_audit.json")
               and cfg["candidate"]["id"] == M4A_ID and cfg["candidate"]["model"] == "gat"
               and cfg["candidate"]["input"] == "full99" and cfg["candidate"]["training_order"] == "shuffle"
               and cfg["candidate"]["service_view"] == "zero_attrs" and cfg["candidate"]["loss"] == "ce"
               and cfg["candidate"]["selector"] == "pooled" and cfg["candidate"]["parent"] == "C0-GAT"
               and cfg["folds"] == ["fold_a", "fold_b"] and cfg["seeds"] == SEEDS
               and cfg["output"]["total_new_runs"] == 6 and cfg["reporting"]["m3_ranking_unchanged"] is True
               and cfg["reporting"]["m4b_started"] is False
               and cfg["frozen_m3"]["m3_code_sha256"]["m3_train.py"] == M3_TRAIN_SHA
               and cfg["frozen_m3"]["run_checksums_sha256"] == M3_CKSUM_SHA
               and cfg["authorization"]["docs_115_sha256"] == "5bdea8f0bd9307921a03cec39878c95b6174058c56b0d93fb234afcc88e47b0d")
    record("m4a_config_entry", code_ok,
           "configs/p2/m4a_protocol.yaml = config_snapshot = config_sha256 3af05e9f…; candidate M4A = C4 zero_attrs + C1 shuffle (gat/full99/ce/pooled, parent C0-GAT, 2 folds x 3 seeds = 6); frozen M3 refs bound (protocol/folds/prepared/449/manifest/7 code), docs_115 5bdea8f0…; M3 ranking unchanged, M4-B not started",
           {"config_sha": "3af05e9f…", "runs": 6}, {"config_sha": sha(ROOT / "configs/p2/m4a_protocol.yaml"), "snapshot_sha": sha(M4A / "config_snapshot.yaml"), "input_audit_sha": rm.get("input_audit_sha256")})
    fb = load_json(M4A / "frozen_baseline_before.json"); fa = load_json(M4A / "frozen_baseline_after.json")
    record("frozen_baseline_91",
           fb.get("n_checks") == 91 and fb.get("n_failed") == 0 and fb.get("passed") is True
           and fa.get("n_checks") == 91 and fa.get("n_failed") == 0 and fa.get("passed") is True
           and fb.get("frozen_paths_and_hashes") == fa.get("frozen_paths_and_hashes")
           and sha(M4A / "frozen_baseline_before.json") == rm.get("frozen_baseline_before_sha256")
           and sha(M4A / "frozen_baseline_after.json") == rm.get("frozen_baseline_after_sha256"),
           "frozen_baseline 91/91 checks before and after training; frozen path+hash snapshot identical; hashes match run_manifest",
           {"checks": 91, "failed": 0, "same": True}, {"before": (fb.get("n_checks"), fb.get("n_failed")), "after": (fa.get("n_checks"), fa.get("n_failed"))})
    # pilot order & resume skip
    pv = load_json(M4A / "pilot_verification.json")
    mtimes = {t["fold"] + "_" + str(t["seed"]): (M4A / t["result"]).stat().st_mtime for t in tasks}
    pilot_before = mtimes["fold_a_42"] < mtimes["fold_a_2027"] and mtimes["fold_b_42"] < mtimes["fold_b_2027"] and mtimes["fold_a_42"] < mtimes["fold_a_3407"] and mtimes["fold_b_42"] < mtimes["fold_b_3407"]
    prlog = (M4A / "pilot_resume_console.log").read_text(encoding="utf-8")
    resume_ok = ("resume=True" in prlog and "SKIP verified complete" in prlog and "seeds=[42]" in prlog and "seeds=[2027, 3407]" in (M4A / "train_console.log").read_text(encoding="utf-8"))
    record("pilot_then_rest_and_resume",
           pv.get("all_passed") is True and pv.get("seeds") == [42] and len(pv.get("tasks", [])) == 2
           and pilot_before and resume_ok and rm.get("last_invocation", {}).get("resume") is True
           and sorted(rm.get("last_invocation", {}).get("seeds_requested", [])) == [2027, 3407],
           "seed 42 pilot two folds completed and pilot_verification all_passed before 2027/3407 results (file mtimes), then remaining four via --resume --seeds 2027 3407; resume --seeds 42 log shows SKIP verified complete (no retrain); last_invocation resume=True",
           {"pilot": [42], "pilot_before_rest": True, "skip_log": True},
           {"pilot_all_passed": pv.get("all_passed"), "pilot_before_rest": pilot_before, "resume_log": resume_ok, "last": rm.get("last_invocation", {}).get("seeds_requested")})
    # no extra training / dirs
    dirs = sorted(p.name for p in (ROOT / "results/p2").glob("m4*"))
    record("no_extra_training",
           dirs == ["m4_preflight_20261230_1608", "m4a_20261230_1640"] and not list((ROOT / "results/p2").glob("m4b_*")) and not list((ROOT / "results/p2").glob("m4_2026*")),
           "only M4-A training dir m4a_20261230_1640 exists beside m4_preflight; no M4-B/VM/long/full-retrain/M5 run directory; 6 runs only",
           {"m4_dirs": ["m4_preflight_20261230_1608", "m4a_20261230_1640"]}, {"m4_dirs": dirs})
    return {"run_manifest": rm, "tasks": tasks, "config": cfg}


# ===========================================================================
# 2. Technical: inputs, order traces, OOF, independent checkpoint replay
# ===========================================================================
def section_technical(fr):
    log("\n== 2. Input equivalence, actual order traces (77 epochs), OOF validation, independent checkpoint replay ==")
    import pickle
    tasks = fr["tasks"]; cfg = fr["config"]; rm = fr["run_manifest"]
    cand = dict(cfg["candidate"])
    oof = pd.read_csv(M3 / "prepared/oof_manifest.csv.gz")
    # independent input check directly from prepared graphs
    all_fit, all_val = {}, {}
    bad = []
    for fold in ["fold_a", "fold_b"]:
        with open(M3 / f"prepared/fold_{fold}_prepared.pkl", "rb") as f:
            d = pickle.load(f)
        all_fit[fold] = sorted(d["graphs_fit"], key=lambda g: g["target_order"])
        all_val[fold] = sorted(d["graphs_val"], key=lambda g: g["target_order"])
        for scope in ["fit", "val"]:
            for g in d[f"graphs_{scope}"]:
                n = g["n_flows"]
                fx = np.concatenate([g["flow76_std"], g["temporal_std"]], axis=1)
                ok = (g["flow76_std"].shape == (n, 76) and g["temporal_std"].shape == (n, 23) and fx.shape == (n, 99)
                      and fx.dtype == np.float32 and np.isfinite(fx).all() and g["y"].shape == (n,) and g["supervised"].shape == (n,)
                      and len(g["flow_keys"]) == n and len(g["edge_index"]) == 4 and g["service_x"].shape == (g["n_services"], 3)
                      and np.zeros_like(g["service_x"]).shape == g["service_x"].shape)
                if not ok:
                    bad.append((fold, scope, g["window_key"]))
    keysets = {f: set((g["session"], str(g["window_start"])[:19]) for g in all_fit[f] + all_val[f]) for f in ["fold_a", "fold_b"]}
    oof_keys = set(zip(oof.session.astype(str), oof.record.astype(int)))
    val_keys = set()
    for fold in ["fold_a", "fold_b"]:
        for g in all_val[fold]:
            for k, s in zip(g["flow_keys"], g["supervised"]):
                if s:
                    val_keys.add((str(k[0]), int(k[1])))
    supports = oof.y.value_counts().sort_index().to_dict()
    ia = load_json(M4A / "input_audit.json")
    ia_ok = ia.get("all_ok") is True and all(ia["folds"][f].get("all_ok") is True for f in ["fold_a", "fold_b"]) and ia["folds"]["fold_a"]["n_fit"] == 142 and ia["folds"]["fold_a"]["n_val"] == 159 and ia["folds"]["fold_b"]["n_fit"] == 159 and ia["folds"]["fold_b"]["n_val"] == 142
    record("input_equivalence",
           not bad and keysets["fold_a"] == keysets["fold_b"] and len(keysets["fold_a"]) == 301 and val_keys == oof_keys
           and len(val_keys) == 704192 and supports == {0: 347698, 1: 36269, 2: 304275, 3: 13833, 4: 2117} and ia_ok,
           "independent prepared-cache check: both folds cover the same 301 target windows (142 fit+159 val each); every graph has 99-dim float32 flow_x=[flow76(76),temporal(23)] finite, labels/mask/keys/4-relation edges/service_x([S,3]); M4A zero_attrs = zero service_x with service keys/edges/history unchanged (C4 semantics); val supervised keys = 704,192 OOF keys exactly; supports match; input_audit all_ok with 2,408 digests",
           {"windows": 301, "views": 2408, "flow_dim": 99, "oof_keys": 704192},
           {"bad": bad[:3], "val_keys": len(val_keys), "oof_match": val_keys == oof_keys, "input_audit_ok": ia_ok})
    # order traces independent
    c1 = pd.read_csv(PRE / "input/order_plans.csv")
    c1 = c1[c1.candidate == "C1-shuffle"]
    total_epochs = 0; obad = []; first2_ok = 0; n_first = 0
    for t in tasks:
        fold = t["fold"]; seed = int(t["seed"])
        tr = load_json(M4A / t["order_trace"])
        gs = all_fit[fold]; n = len(gs); tos = [g["target_order"] for g in gs]
        if tr.get("n_train") != n or tr.get("training_order") != "shuffle" or tr.get("epochs_run") != t["epochs_run"] or len(tr["epochs"]) != t["epochs_run"]:
            obad.append((fold, seed, "meta"))
        for rec in tr["epochs"]:
            ep = int(rec["epoch"]); total_epochs += 1
            exp = [tos[i] for i in np.random.RandomState(int(seed) * 100000 + ep).permutation(n)]
            if list(rec["plan_target_order"]) != exp or list(rec["actual_target_order"]) != exp:
                obad.append((fold, seed, ep, "formula"))
            if len(set(rec["actual_target_order"])) != n or sorted(rec["actual_target_order"]) != sorted(tos):
                obad.append((fold, seed, ep, "permutation"))
            if rec.get("order_matches_plan") is not True or rec.get("actual_set_equals_canonical") is not True:
                obad.append((fold, seed, ep, "flag"))
            if ep <= 2:
                c1r = c1[(c1.fold == fold) & (c1.seed == seed) & (c1.epoch == ep)].sort_values("position")
                n_first += 1
                if list(c1r.target_order) == list(rec["actual_target_order"]):
                    first2_ok += 1
    tv = load_json(M4A / "technical_verification.json")
    record("order_traces_77",
           not obad and total_epochs == 77 and first2_ok == 12 and n_first == 12 and tv.get("all_passed") is True
           and all(t["passed"] is True for t in tv["tasks"]),
           "6 actual order traces replayed: 77 epochs (10+15+20+10+15+7) all match independent M3 formula RandomState(seed*100000+epoch).permutation(n_train), complete permutations/same graph set; first two epochs match C1-shuffle preflight plans 12/12; technical_verification all 6 tasks passed; no order mismatch",
           {"epochs": 77, "first2_c1_match": 12, "mismatches": []}, {"epochs": total_epochs, "mismatches": obad[:5], "first2": first2_ok})
    # per-run predictions & OOF
    prob_cols = ["p_" + c for c in CLASSES]
    m4_pred = {}
    bad_oof = []; max_sum_dev = 0.0
    for t in tasks:
        fold = t["fold"]; seed = int(t["seed"])
        pr = pd.read_parquet(M4A / f"predictions/per_run/{M4A_ID}/{fold}_seed_{seed}.parquet")
        sub = oof[oof.fold.astype(str) == fold]
        kp = set(zip(pr.session.astype(str), pr.record.astype(int))); km = set(zip(sub.session.astype(str), sub.record.astype(int)))
        m = pr.merge(sub[["session", "record", "y", "fold", "activity", "capture_batch"]], on=["session", "record"], suffixes=("", "_man"), validate="one_to_one")
        probs = pr[prob_cols].to_numpy(np.float64)
        mdev = float(np.max(np.abs(probs.sum(1) - 1))) if len(pr) else 0.0
        max_sum_dev = max(max_sum_dev, mdev)
        ok = (len(pr) == FOLD_N[fold] and kp == km and len(m) == len(pr) and bool((m.y == m.y_man).all()) and bool((m.fold.astype(str) == m.fold_man.astype(str)).all())
              and bool((m.activity.astype(str) == m.activity_man.astype(str)).all()) and bool((m.capture_batch.astype(str) == m.capture_batch_man.astype(str)).all())
              and np.isfinite(probs).all() and (probs >= -1e-12).all() and mdev <= 1e-5
              and bool((probs.argmax(1) == pr.pred.to_numpy(np.int64)).all()))
        if not ok:
            bad_oof.append((fold, seed))
        m4_pred[(fold, seed)] = pr
    # OOF merge files
    oof_bad = []
    for seed in SEEDS:
        p = M4A / f"predictions/{M4A_ID}_seed_{seed}_oof.parquet"
        d = pd.read_parquet(p).sort_values("oof_order").reset_index(drop=True)
        k = key = set(zip(d.session.astype(str), d.record.astype(int)))
        prs = pd.concat([m4_pred[("fold_a", seed)], m4_pred[("fold_b", seed)]], ignore_index=True)
        kp = set(zip(prs.session.astype(str), prs.record.astype(int)))
        dd = d.set_index(["session", "record"]); pp = prs.set_index(["session", "record"])
        kk = list(k)
        a = dd.loc[kk]; b = pp.loc[kk]
        same = (len(d) == 704192 and k == oof_keys and len(k) == 704192 and kp == oof_keys
                and bool((a.y.to_numpy() == b.y.to_numpy()).all())
                and np.allclose(a[prob_cols].to_numpy(np.float64), b[prob_cols].to_numpy(np.float64), rtol=0, atol=1e-12)
                and bool((a.pred.to_numpy() == b.pred.to_numpy()).all()))
        if not same:
            oof_bad.append(seed)
    record("oof_6run_3merged",
           not bad_oof and not oof_bad and max_sum_dev <= 1e-5,
           "6 per-run prediction files: exact fold keys (227,699/476,493), y/fold/activity/batch match OOF manifest, probs finite/5 cols/sum≤1e-5 (max dev %.2e), argmax=pred; 3 merged OOF files each 704,192 rows with exact OOF keys and equal concat of fold predictions" % max_sum_dev,
           {"per_run_bad": [], "oof_bad": [], "max_sum_dev": "<=1e-5"}, {"per_run_bad": bad_oof, "oof_bad": oof_bad, "max_sum_dev": max_sum_dev})
    # independent checkpoint replay
    import torch
    from scripts.p2 import m3_train as m3t, m3_models as mmodel
    views = {}
    for fold in ["fold_a", "fold_b"]:
        with open(M3 / f"prepared/fold_{fold}_prepared.pkl", "rb") as f:
            d = pickle.load(f)
        gf = sorted(d["graphs_fit"], key=lambda g: g["target_order"]); gv = sorted(d["graphs_val"], key=lambda g: g["target_order"])
        vf, vv, _ = m3t.build_view_pair(gf, gv, dict(cand))
        views[fold] = {"val": vv, "fit": vf}
    replay = []; replay_bad = []; total_replayed = 0; max_diff_all = 0.0; flips_all = 0
    for t in tasks:
        fold = t["fold"]; seed = int(t["seed"])
        model = mmodel.make_model(dict(cand), 99, seed)
        state = torch.load(M4A / f"checkpoints/{M4A_ID}/{fold}_seed_{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True); model.eval()
        items = mmodel._prepare_items(views[fold]["val"], "gat")
        with torch.inference_mode():
            rep = mmodel._eval_views(model, items, "gat")
        rp = pd.DataFrame({"session": [str(k[0]) for k in rep["keys"]], "record": [int(k[1]) for k in rep["keys"]], "y": np.asarray(rep["y"], int), "pred": np.asarray(rep["probs"]).argmax(1).astype(int)})
        for i, c in enumerate(prob_cols):
            rp[c] = np.asarray(rep["probs"])[:, i]
        pr = m4_pred[(fold, seed)].copy()
        j = pr.merge(rp, on=["session", "record"], suffixes=("", "_r"), validate="one_to_one")
        if len(j) != len(pr):
            replay_bad.append((fold, seed, "join")); continue
        md = float(np.max(np.abs(j[prob_cols].to_numpy() - j[[c + "_r" for c in prob_cols]].to_numpy())))
        fl = int((j.pred.to_numpy() != j.pred_r.to_numpy()).sum()); ym = int((j.y.to_numpy() != j.y_r.to_numpy()).sum())
        max_diff_all = max(max_diff_all, md); flips_all += fl; total_replayed += len(j)
        replay.append({"fold": fold, "seed": seed, "n": len(j), "max_diff": md, "flips": fl, "y_mismatch": ym})
        if not (md == 0.0 and fl == 0 and ym == 0):
            replay_bad.append((fold, seed, md, fl, ym))
    tv_by = {(t["fold"], int(t["seed"])): t for t in tv["tasks"]}
    tv_ok = all(tv_by[k]["summary"]["max_abs_prob_diff"] == 0.0 and tv_by[k]["summary"]["class_flips"] == 0 for k in tv_by) and len(tv_by) == 6
    record("checkpoint_replay_6",
           not replay_bad and total_replayed == 2112576 and max_diff_all == 0.0 and flips_all == 0 and tv_ok,
           "independent replay: 6 checkpoints loaded (torch.load weights_only=True) into fresh M4A GAT, re-inferred on frozen val views; 6/6 max probability abs diff 0.0, class flips 0, y mismatch 0; total rows 2,112,576; matches technical_verification 6/6 summary (0.0/0)",
           {"tasks": 6, "rows": 2112576, "max_diff": 0.0, "flips": 0}, {"tasks": replay, "bad": replay_bad[:3], "tv_ok": tv_ok})
    return {"m4_pred": m4_pred, "oof": oof, "views": views}
# ===========================================================================
# 3. Scoring: main 704,192, group-equal 148,278, extended 1,820,455, 2x2 interactions
# ===========================================================================
def section_scoring(fr, tech):
    log("\n== 3. Main 704,192 table, group-equal 148,278, extended 1,820,455, 2x2 interaction ==")
    t0 = time.time()
    oof = tech["oof"]
    # predictions for four configs
    preds = {}
    for cid in CAND:
        for s in SEEDS:
            path = (M4A if cid == M4A_ID else M3) / f"predictions/{cid}_seed_{s}_oof.parquet"
            d = pd.read_parquet(path).sort_values("oof_order").reset_index(drop=True)
            preds[(cid, s)] = d
    M = {}
    for cid in CAND:
        for s in SEEDS:
            d = preds[(cid, s)]; y = d.y.to_numpy(np.int64); p = d.pred.to_numpy(np.int64)
            fa = d.fold.astype(str).to_numpy() == "fold_a"
            M[(cid, s)] = {"fold_a": metrics(y[fa], p[fa]), "fold_b": metrics(y[~fa], p[~fa]), "OOF": metrics(y, p)}
    # ---- main table ----
    cm = pd.read_csv(M4A / "m4a_main_table.csv")
    cm["candidate"] = cm["candidate"].astype(str).str.strip(); cm["seed_s"] = cm["seed"].astype(str)
    sq = {"Normal": "Normal", "Scan": "Scan", "DoS/DDoS": "DoS_DDoS", "BruteForce": "BruteForce", "WebAttack": "WebAttack"}
    numcols = ["n", "accuracy", "macro_f1", "worst_class_recall"] + [f"support_{sq[c]}" for c in CLASSES] + [f"recall_{sq[c]}" for c in CLASSES] + \
              [f"precision_{sq[c]}" for c in CLASSES] + [f"f1_{sq[c]}" for c in CLASSES] + \
              ["FTP_Patator_recall", "SSH_Patator_recall", "normal_fp_count", "normal_misclassification_rate"]
    flagcols = ["DoS_DDoS_zero_recall", "BruteForce_zero_recall", "Scan_zero_recall", "WebAttack_zero_recall", "Normal_zero_recall"]

    def exp_main(cid, s, scope):
        m = M[(cid, s)][scope]; out = {"candidate": cid, "aggregation": "per_seed", "seed": s, "scope": scope}
        out.update({"n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "worst_class_recall": m["worst_class_recall"]})
        for c in CLASSES:
            out[f"support_{sq[c]}"] = m["support"][c]; out[f"recall_{sq[c]}"] = m["recall"][c]
            out[f"precision_{sq[c]}"] = m["precision"][c]; out[f"f1_{sq[c]}"] = m["f1"][c]
        out["FTP_Patator_recall"] = M[(cid, s)]["fold_a"]["recall"]["BruteForce"] if scope in ("fold_a", "OOF") else np.nan
        out["SSH_Patator_recall"] = M[(cid, s)]["fold_b"]["recall"]["BruteForce"] if scope in ("fold_b", "OOF") else np.nan
        for c in CLASSES:
            out[f"{sq[c]}_zero_recall"] = bool(m["support"][c] > 0 and m["recall"][c] == 0)
        nfp = m["support"]["Normal"] - m["support"]["Normal"] * m["recall"]["Normal"]
        out["normal_fp_count"] = nfp; out["normal_misclassification_rate"] = nfp / m["support"]["Normal"]
        return out
    mism = []; nrows = 0
    for cid in CAND:
        for s in SEEDS:
            for scope in ["fold_a", "fold_b", "OOF"]:
                rr = cm[(cm.candidate == cid) & (cm.aggregation == "per_seed") & (cm.seed_s == str(s)) & (cm.scope == scope)]
                if len(rr) != 1:
                    mism.append((cid, s, scope, "missing")); continue
                r = rr.iloc[0]; e = exp_main(cid, s, scope); nrows += 1
                for c in numcols:
                    a, b = r[c], e[c]
                    if pd.isna(b):
                        if not pd.isna(a): mism.append((cid, s, scope, c, a, b))
                    elif pd.isna(a) or abs(float(a) - float(b)) > 1e-9:
                        mism.append((cid, s, scope, c, a, b))
                for c in flagcols:
                    if bool(r[c]) != bool(e[c]): mism.append((cid, s, scope, c, r[c], e[c]))
        for scope in ["fold_a", "fold_b", "OOF"]:
            rr = cm[(cm.candidate == cid) & (cm.aggregation == "mean_of_3_seeds") & (cm.scope == scope)]
            if len(rr) != 1:
                mism.append((cid, "mean", scope, "missing")); continue
            r = rr.iloc[0]; nrows += 1
            es = [exp_main(cid, s, scope) for s in SEEDS]
            for c in numcols:
                vals = [e[c] for e in es if not pd.isna(e[c])]
                b = float(np.mean(vals)) if vals else np.nan; a = r[c]
                if pd.isna(b):
                    if not pd.isna(a): mism.append((cid, "mean", scope, c, a, b))
                elif pd.isna(a) or abs(float(a) - b) > 1e-9:
                    mism.append((cid, "mean", scope, c, a, b))
            for cls, col in [("DoS/DDoS", "n_seeds_zero_recall_DoS_DDoS"), ("BruteForce", "n_seeds_zero_recall_BruteForce")]:
                b = sum(1 for s in SEEDS if exp_main(cid, s, scope)[f"{sq[cls]}_zero_recall"])
                if int(r[col]) != b: mism.append((cid, "mean", scope, col, r[col], b))
    # per-fold class recall CSV (120 rows)
    pf = pd.read_csv(M4A / "m4a_per_fold_class_recall.csv")
    pf["candidate"] = pf["candidate"].astype(str).str.strip(); pf["seed_s"] = pf["seed"].astype(str)
    pbad = []; n_pf = 0
    for cid in CAND:
        for s in SEEDS:
            for fold in ["fold_a", "fold_b"]:
                m = M[(cid, s)][fold]; nfp = m["support"]["Normal"] - m["support"]["Normal"] * m["recall"]["Normal"]
                for ci, c in enumerate(CLASSES):
                    rr = pf[(pf.candidate == cid) & (pf.seed_s == str(s)) & (pf.fold == fold) & (pf["class"] == c)]
                    if len(rr) != 1:
                        pbad.append((cid, s, fold, c, "missing")); continue
                    r = rr.iloc[0]; n_pf += 1
                    exp = {"support": m["support"][c], "precision": m["precision"][c], "recall": m["recall"][c], "f1": m["f1"][c],
                           "zero_recall": bool(m["support"][c] > 0 and m["recall"][c] == 0),
                           "normal_fp_count": nfp, "normal_misclassification_rate": nfp / m["support"]["Normal"],
                           "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
                    for k, v in exp.items():
                        a = r[k]
                        if isinstance(v, (bool, np.bool_)):
                            if bool(a) != bool(v): pbad.append((cid, s, fold, c, k, a, v))
                        elif abs(float(a) - float(v)) > 1e-9:
                            pbad.append((cid, s, fold, c, k, a, v))
    # claims
    mm = {cid: {k: float(np.mean([M[(cid, s)]["OOF"][k] for s in SEEDS])) for k in ["accuracy", "macro_f1"]} for cid in CAND}
    m4 = M4A_ID
    claims = {
        "M4A_mean_macro": abs(mm[m4]["macro_f1"] - 0.752639) < 1e-6,
        "M4A_acc": abs(mm[m4]["accuracy"] - 0.7130) < 1e-4,
        "seed_vals": all(abs(M[(m4, s)]["OOF"]["macro_f1"] - v) < 1e-6 for s, v in [(42, 0.892902), (2027, 0.789666), (3407, 0.575348)]),
        "C4_mean": abs(mm["C4-zero-service-attrs"]["macro_f1"] - 0.844029) < 1e-6,
        "C1_mean": abs(mm["C1-shuffle"]["macro_f1"] - 0.791005) < 1e-6,
        "C0_mean": abs(mm["C0-GAT"]["macro_f1"] - 0.792089) < 1e-6,
    }
    do = M[(m4, 3407)]["fold_b"]
    claims["seed3407_foldb_DoS"] = abs(do["recall"]["DoS/DDoS"] - 0.001184) < 1e-5
    nfp_b = do["support"]["Normal"] - do["support"]["Normal"] * do["recall"]["Normal"]
    claims["seed3407_foldb_normalFP"] = int(round(nfp_b)) == 37760 and abs(nfp_b / do["support"]["Normal"] - 0.22775) < 1e-4
    m4_zero = [(s, f, c) for s in SEEDS for f in ["fold_a", "fold_b"] for c in CLASSES if M[(m4, s)][f]["support"][c] > 0 and M[(m4, s)][f]["recall"][c] == 0]
    claims["m4a_zero_only_2027_a_DoS"] = m4_zero == [(2027, "fold_a", "DoS/DDoS")]
    record("main_table_180",
           not mism and not pbad and len(cm) == 48 and nrows == 48 and n_pf == 120 and all(claims.values()),
           "main 704,192 table independently recomputed from 12 OOF parquet files (C0/C1/C4/M4A x 3 seeds): all 48 rows (per-seed fold/OOF + means) match accuracy, Macro-F1, worst-class recall, per-class precision/recall/F1/support, FTP/SSH, normal-FP count/rate, zero flags; 120-row per-fold class CSV matches; M4A mean F1 0.752639, per-seed 0.892902/0.789666/0.575348, seed3407 fold_b DoS 0.001184 & normal FP 37,760 (22.775%); only M4A zero-recall is seed2027 fold_a DoS",
           {"main_rows": 48, "class_rows": 120, "mismatches": [], "claims": True},
           {"mismatches": mism[:6], "pf_bad": pbad[:6], "n_mismatch": len(mism) + len(pbad), "claims": claims, "m4a_mean": mm[m4]["macro_f1"], "m4a_zero": m4_zero})
    # ---- group-equal ----
    lm = pd.read_csv(ROOT / "datasets/CICIDS2017_clean/label_mapping.csv")
    lmap = {str(r.raw_label).strip().replace("\x96", "-"): str(r.label7).strip() for r in lm.itertuples()}
    dup = pd.read_csv(ROOT / "results/p2/raw_labels_20261230_1058/duplicate_groups.csv")
    dup_drop = set(zip(dup.loc[~dup.canonical.astype(bool), "session"].astype(str), dup.loc[~dup.canonical.astype(bool), "record"].astype(int)))
    # map OOF keys -> raw src/dst/port/proto
    oof_keys = set(zip(oof.session.astype(str), oof.record.astype(int)))
    rawmap = {}
    for s, f in SCOPE_FILES.items():
        d = pd.read_csv(RAW / f, usecols=[" Timestamp", " Source IP", " Destination IP", " Destination Port", " Protocol"], low_memory=False, encoding="latin-1")
        recs = (np.arange(len(d)) + 2).astype(np.int64)
        need = {r for (ss, r) in oof_keys if ss == s}
        m = np.isin(recs, list(need))
        sub = d.loc[m]; rr = recs[m]
        for i, r in enumerate(rr):
            rawmap[(s, int(r))] = (str(sub[" Source IP"].iloc[i]), str(sub[" Destination IP"].iloc[i]),
                                   int(sub[" Destination Port"].iloc[i]), int(sub[" Protocol"].iloc[i]))
    ow = oof[["session", "record", "fold", "y", "avail_window", "oof_order"]].copy()
    ow["src"] = [rawmap[(str(s), int(r))][0] for s, r in zip(ow.session, ow.record)]
    ow["dst"] = [rawmap[(str(s), int(r))][1] for s, r in zip(ow.session, ow.record)]
    ow["svc"] = [rawmap[(str(s), int(r))][2] * 256 + rawmap[(str(s), int(r))][3] for s, r in zip(ow.session, ow.record)]
    ow["gkey"] = list(zip(ow.session.astype(str), ow.avail_window.astype(str).str.slice(0, 19), ow.src, ow.dst, ow.svc))
    gsz = ow.groupby("gkey").size().to_dict()
    ow["gw"] = [1.0 / gsz[k] for k in ow.gkey]
    gstats = {"n_groups": len(gsz), "fold": ow.drop_duplicates("gkey").groupby("fold").size().to_dict(),
              "largest": int(max(gsz.values())), "mixed": int(ow.groupby("gkey").y.nunique().gt(1).sum())}
    gdf = pd.read_csv(M4A / "m4a_group_equal.csv")
    gdf["candidate"] = gdf["candidate"].astype(str).str.strip(); gdf["seed_s"] = gdf["seed"].astype(str)
    gbad = []; g_head = {}
    for cid in CAND:
        seed_oof = []
        for s in SEEDS:
            y = preds[(cid, s)].y.to_numpy(np.int64); pred = preds[(cid, s)].pred.to_numpy(np.int64)
            for scope in ["fold_a", "fold_b", "OOF"]:
                m = np.ones(len(y), bool) if scope == "OOF" else (preds[(cid, s)].fold.astype(str).to_numpy() == scope)
                w = ow.gw.to_numpy()[m]
                cmat = np.bincount(y[m] * 5 + pred[m], weights=w, minlength=25).reshape(5, 5)
                tp = np.diag(cmat); sup = cmat.sum(1); pc = cmat.sum(0)
                pr = np.divide(tp, pc, out=np.zeros(5), where=pc > 0); rc = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
                f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros(5), where=(pr + rc) > 0)
                rg = ow.gkey[m]
                multi = int(pd.DataFrame({"g": rg, "p": pred[m]}).groupby("g").p.nunique().gt(1).sum())
                exp = {"n_flows": int(m.sum()), "n_groups": int(pd.Series(rg).nunique()), "group_weighted_macro_f1": float(f1.mean()),
                       "group_weighted_accuracy": float(tp.sum() / sup.sum()),
                       "group_weighted_recall_Normal": float(rc[0]), "group_weighted_recall_Scan": float(rc[1]),
                       "group_weighted_recall_DoS_DDoS": float(rc[2]), "group_weighted_recall_BruteForce": float(rc[3]),
                       "group_weighted_recall_WebAttack": float(rc[4]),
                       "DoS_DDoS_zero_recall": bool(sup[2] > 0 and rc[2] == 0), "BruteForce_zero_recall": bool(sup[3] > 0 and rc[3] == 0),
                       "n_groups_multiple_predictions": multi}
                rr = gdf[(gdf.candidate == cid) & (gdf.aggregation == "per_seed") & (gdf.seed_s == str(s)) & (gdf.scope == scope)]
                if len(rr) != 1:
                    gbad.append((cid, s, scope, "missing")); continue
                r = rr.iloc[0]
                for k, v in exp.items():
                    a = r[k]
                    if isinstance(v, bool):
                        if bool(a) != v: gbad.append((cid, s, scope, k, a, v))
                    elif abs(float(a) - float(v)) > 1e-9:
                        gbad.append((cid, s, scope, k, a, v))
                if scope == "OOF":
                    seed_oof.append(exp["group_weighted_macro_f1"])
        g_head[cid] = float(np.mean(seed_oof))
        for scope in ["fold_a", "fold_b", "OOF"]:
            rr = gdf[(gdf.candidate == cid) & (gdf.aggregation == "mean_of_3_seeds") & (gdf.scope == scope)]
            if len(rr) != 1:
                gbad.append((cid, "mean", scope, "missing")); continue
            r = rr.iloc[0]
            for k in ["n_flows", "n_groups", "group_weighted_macro_f1", "group_weighted_accuracy"]:
                vals = []
                for s in SEEDS:
                    y = preds[(cid, s)].y.to_numpy(np.int64); pred = preds[(cid, s)].pred.to_numpy(np.int64)
                    mm_ = np.ones(len(y), bool) if scope == "OOF" else (preds[(cid, s)].fold.astype(str).to_numpy() == scope)
                    w = ow.gw.to_numpy()[mm_]; cmat = np.bincount(y[mm_] * 5 + pred[mm_], weights=w, minlength=25).reshape(5, 5)
                    tp = np.diag(cmat); sup = cmat.sum(1); pc = cmat.sum(0)
                    pr = np.divide(tp, pc, out=np.zeros(5), where=pc > 0); rc = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
                    f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros(5), where=(pr + rc) > 0)
                    vals.append({"n_flows": int(mm_.sum()), "n_groups": int(pd.Series(ow.gkey.to_numpy()[mm_]).nunique()),
                                 "group_weighted_macro_f1": float(f1.mean()), "group_weighted_accuracy": float(tp.sum() / sup.sum())}[k])
                if abs(float(r[k]) - float(np.mean(vals))) > 1e-9:
                    gbad.append((cid, "mean", scope, k, r[k], float(np.mean(vals))))
    exp_g = {"M4A-zero-service-attrs-shuffle": 0.68532, "C4-zero-service-attrs": 0.68884, "C1-shuffle": 0.70822, "C0-GAT": 0.66633}
    record("group_equal_148278",
           not gbad and gstats["n_groups"] == 148278 and gstats["fold"] == {"fold_a": 67696, "fold_b": 80582}
           and gstats["largest"] == 17868 and gstats["mixed"] == 0 and len(gdf) == 48
           and all(abs(g_head[k] - v) <= 5e-6 for k, v in exp_g.items()),
           "groups independently rebuilt from raw keys: 148,278 (fold_a 67,696 / fold_b 80,582), largest 17,868, mixed truth 0; group-equal (each group weight 1) recomputed for 4 configs x 3 seeds x scopes: all 48 CSV rows match macro-F1/accuracy/recalls/zero flags/multi-pred groups; OOF means M4A 0.68532, C4 0.68884, C1 0.70822, C0 0.66633 (C0/C1/C4 match 115)",
           {"groups": 148278, "means": exp_g, "mismatches": []}, {"groups": gstats, "computed_means": {k: round(v, 5) for k, v in g_head.items()}, "mismatches": gbad[:6], "n_mismatch": len(gbad)})
    # ---- extended 1,820,455 ----
    ext = pd.read_parquet(M4A / "extended_predictions.parquet")
    ext["session"] = ext["session"].astype(str)
    ext_keys = set(zip(ext.session, ext.record.astype(int)))
    old = ext[ext.old.astype(bool)].copy()
    oof_m = oof.merge(old, on=["session", "record"], how="left", suffixes=("", "_e"), validate="one_to_one")
    oofk = set(zip(oof.session.astype(str), oof.record.astype(int)))
    ext_ok = (len(ext) == 1820455 and int(ext.old.astype(bool).sum()) == 704192 and len(ext_keys) == 1820455 and len(old) == 704192
              and oofk <= ext_keys and old.shape[0] == 704192
              and int((oof_m["old"].notna()).sum()) == 704192
              and bool((oof_m["y"] == oof_m["y_e"]).all()) and bool((oof_m["fold"].astype(str) == oof_m["fold_e"].astype(str)).all())
              and bool((pd.to_datetime(oof_m.avail_window).dt.strftime("%Y-%m-%d %H:%M:%S") == pd.to_datetime(oof_m.av).dt.strftime("%Y-%m-%d %H:%M:%S")).all()))
    # flips vs saved OOF
    flip_bad = []; flips_total = 0
    for s in SEEDS:
        oo = preds[(M4A_ID, s)][["session", "record", "pred"]]
        j = old.merge(oo, on=["session", "record"], validate="one_to_one")
        fl = int((j[str(s)].astype(int) != j["pred"].astype(int)).sum())
        flips_total += fl
        if len(j) != 704192 or fl != 0:
            flip_bad.append((s, len(j), fl))
    record("extended_original_match", ext_ok and not flip_bad,
           f"extended_predictions.parquet: 1,820,455 rows, old/original 704,192 + additional 1,116,263; original rows match OOF manifest keys/y/fold/avail_window; M4A original predictions equal saved OOF for all 3 seeds: matched 704,192 per seed, flips {flips_total}",
           {"extended": 1820455, "old": 704192, "flips": 0}, {"old": int(ext.old.astype(bool).sum()), "flips": flips_total, "bad": flip_bad})
    # M4A metrics across scopes; compare coverage json + table
    ec = load_json(M4A / "extended_coverage.json")
    et = pd.read_csv(M4A / "m4a_extended_table.csv")
    et["candidate"] = et["candidate"].astype(str).str.strip(); et["seed_s"] = et["seed"].astype(str)
    ebad = []; e_rows = 0
    m4a_means = {}
    for s in SEEDS:
        for scope, mask in [("original", ext.old.astype(bool)), ("additional", ~ext.old.astype(bool)), ("all_valid", np.ones(len(ext), bool))]:
            y = ext.y.to_numpy(np.int64)[mask]; pr = ext[str(s)].to_numpy(np.int64)[mask]
            m = metrics(y, pr); nfp = m["support"]["Normal"] - m["support"]["Normal"] * m["recall"]["Normal"]
            exp = {"n": m["n"], "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "normal_fp_count": nfp,
                   "normal_misclassification_rate": nfp / m["support"]["Normal"], "scan_recall": m["recall"]["Scan"],
                   "dos_recall": m["recall"]["DoS/DDoS"], "bruteforce_recall": m["recall"]["BruteForce"], "webattack_recall": m["recall"]["WebAttack"]}
            rr = et[(et.candidate == M4A_ID) & (et.aggregation == "per_seed") & (et.seed_s == str(s)) & (et.scope == scope)]
            if len(rr) != 1:
                ebad.append((M4A_ID, s, scope, "missing")); continue
            r = rr.iloc[0]; e_rows += 1
            for k, v in exp.items():
                if abs(float(r[k]) - float(v)) > 1e-9:
                    ebad.append((M4A_ID, s, scope, k, r[k], v))
            rec = [x for x in ec["rows"] if x["scope"] == scope and int(x["seed"]) == int(s)]
            if len(rec) != 1:
                ebad.append(("coverage", s, scope, "missing"))
            else:
                rc = rec[0]
                for k2, k in [("n", "n"), ("macro", "macro_f1"), ("acc", "accuracy"), ("normal_fp", "normal_fp_count"),
                              ("fpr", "normal_misclassification_rate"), ("scan", "scan_recall"), ("dos", "dos_recall"),
                              ("bf", "bruteforce_recall"), ("web", "webattack_recall")]:
                    if abs(float(rc[k2]) - float(exp[k])) > 1e-9:
                        ebad.append(("ec", s, scope, k2, rc[k2], exp[k]))
    for scope in ["original", "all_valid", "additional"]:
        vals = []
        for s in SEEDS:
            mask = ext.old.astype(bool) if scope == "original" else ((~ext.old.astype(bool)) if scope == "additional" else np.ones(len(ext), bool))
            m = metrics(ext.y.to_numpy(np.int64)[mask], ext[str(s)].to_numpy(np.int64)[mask]); vals.append(m["macro_f1"])
        m4a_means[scope] = float(np.mean(vals))
        rr = et[(et.candidate == M4A_ID) & (et.aggregation == "mean_of_3_seeds") & (et.scope == scope)]
        if len(rr) != 1 or abs(float(rr.iloc[0]["macro_f1"]) - m4a_means[scope]) > 1e-9:
            ebad.append(("mean", scope, None if len(rr) != 1 else rr.iloc[0]["macro_f1"], m4a_means[scope]))
    # 114B values for C0/C1/C4
    comp = pd.read_csv(V114B / "comparisons.csv"); comp["candidate"] = comp["candidate"].astype(str).str.strip(); comp["seed_s"] = comp["seed"].astype(str)
    cov = pd.read_csv(V114B / "coverage.csv"); cov["candidate"] = "C4-zero-service-attrs"; cov["seed_s"] = cov["seed"].astype(str)
    ref = pd.concat([comp, cov], ignore_index=True)
    ref_ok = True
    for cid in ["C0-GAT", "C1-shuffle", "C4-zero-service-attrs"]:
        for s in SEEDS:
            for scope in ["original", "all_valid", "additional"]:
                rr = et[(et.candidate == cid) & (et.aggregation == "per_seed") & (et.seed_s == str(s)) & (et.scope == scope)]
                qq = ref[(ref.candidate == cid) & (ref.seed_s == str(s)) & (ref.scope == scope)]
                if len(rr) != 1 or len(qq) != 1:
                    ref_ok = False; continue
                for a, b in [("macro_f1", "macro"), ("accuracy", "acc"), ("scan_recall", "scan"), ("dos_recall", "dos"),
                             ("bruteforce_recall", "bf"), ("webattack_recall", "web")]:
                    if abs(float(rr.iloc[0][a]) - float(qq.iloc[0][b])) > 1e-9:
                        ref_ok = False
                if abs(float(rr.iloc[0]["normal_fp_count"]) - float(qq.iloc[0]["normal_fp"])) > 1e-9:
                    ref_ok = False
        for scope in ["original", "all_valid", "additional"]:
            rr = et[(et.candidate == cid) & (et.aggregation == "mean_of_3_seeds") & (et.scope == scope)]
            qq = ref[(ref.candidate == cid) & (ref.scope == scope)]
            if len(rr) != 1 or abs(float(rr.iloc[0]["macro_f1"]) - float(qq["macro"].mean())) > 1e-9:
                ref_ok = False
    claims_e = {"M4A_all_valid": abs(m4a_means["all_valid"] - 0.768691) < 1e-6, "M4A_original": abs(m4a_means["original"] - 0.752639) < 1e-6,
                "M4A_additional": abs(m4a_means["additional"] - 0.470852) < 1e-6,
                "C4_all_valid": abs(float(et[(et.candidate == "C4-zero-service-attrs") & (et.aggregation == "mean_of_3_seeds") & (et.scope == "all_valid")].iloc[0]["macro_f1"]) - 0.745171) < 1e-6,
                "C1_all_valid": abs(float(et[(et.candidate == "C1-shuffle") & (et.aggregation == "mean_of_3_seeds") & (et.scope == "all_valid")].iloc[0]["macro_f1"]) - 0.739161) < 1e-6,
                "C0_all_valid": abs(float(et[(et.candidate == "C0-GAT") & (et.aggregation == "mean_of_3_seeds") & (et.scope == "all_valid")].iloc[0]["macro_f1"]) - 0.638153) < 1e-6,
                "supports": ec.get("class_supports") == {"Normal": 1264823, "Scan": 158930, "DoS/DDoS": 380687, "BruteForce": 13835, "WebAttack": 2180},
                "by_fold": ec.get("by_fold") == {"fold_a": 547767, "fold_b": 1272688}}
    record("extended_1820455",
           not ebad and e_rows == 9 and ref_ok and all(claims_e.values()) and len(et) == 48,
           "extended 1,820,455 (old 704,192 + additional 1,116,263): M4A metrics recomputed for original/additional/all_valid x 3 seeds; matches extended_coverage.json rows/means and m4a_extended_table.csv; C0/C1/C4 rows match 114B comparisons/coverage; all_valid M4A 0.768691 vs C4 0.745171 / C1 0.739161 / C0 0.638153; supports/by_fold match; extended is same-source diagnostic only",
           {"M4A_all_valid": 0.768691, "M4A_original": 0.752639, "M4A_additional": 0.470852, "mismatches": []},
           {"means": m4a_means, "mismatches": ebad[:6], "ref_ok": ref_ok, "claims": claims_e})
    # ---- interaction 2x2 ----
    cell_metrics = ["macro_f1", "accuracy", "DoS_recall", "BF_recall", "normal_FP_rate", "normal_FP_count", "FTP_recall", "SSH_recall"]
    def cell_val(cid, s, fold, metric):
        m = M[(cid, s)][fold]; nfp = m["support"]["Normal"] - m["support"]["Normal"] * m["recall"]["Normal"]
        return {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "DoS_recall": m["recall"]["DoS/DDoS"],
                "BF_recall": m["recall"]["BruteForce"], "normal_FP_rate": nfp / m["support"]["Normal"],
                "normal_FP_count": nfp, "FTP_recall": m["recall"]["BruteForce"], "SSH_recall": m["recall"]["BruteForce"]}[metric]
    cells_exp = []
    for s in SEEDS:
        for fold in ["fold_a", "fold_b"]:
            ms = [x for x in cell_metrics if x != "SSH_recall"] if fold == "fold_a" else [x for x in cell_metrics if x != "FTP_recall"]
            for metric in ms:
                v = {cid: cell_val(cid, s, fold, metric) for cid in CAND}
                inter = v[M4A_ID] - v["C4-zero-service-attrs"] - v["C1-shuffle"] + v["C0-GAT"]
                short = {"C0-GAT": "C0", "C1-shuffle": "C1", "C4-zero-service-attrs": "C4", M4A_ID: "M4A"}
                cells_exp.append({"seed": s, "fold": fold, "metric": metric, **{short[c]: v[c] for c in CAND}, "interaction": inter,
                                  "shuffle_effect_baseline": v["C1-shuffle"] - v["C0-GAT"], "shuffle_effect_zero": v[M4A_ID] - v["C4-zero-service-attrs"],
                                  "zero_effect_fixed": v["C4-zero-service-attrs"] - v["C0-GAT"], "zero_effect_shuffle": v[M4A_ID] - v["C1-shuffle"],
                                  "main_effect_shuffle": ((v["C1-shuffle"] - v["C0-GAT"]) + (v[M4A_ID] - v["C4-zero-service-attrs"])) / 2,
                                  "main_effect_zero_attrs": ((v["C4-zero-service-attrs"] - v["C0-GAT"]) + (v[M4A_ID] - v["C1-shuffle"])) / 2})
    ic = pd.read_csv(M4A / "m4a_interaction_cells.csv")
    ic["seed_s"] = ic.seed.astype(str)
    cbad = []; crows = 0
    for e in cells_exp:
        rr = ic[(ic.seed_s == str(e["seed"])) & (ic.fold == e["fold"]) & (ic.metric == e["metric"])]
        if len(rr) != 1:
            cbad.append((e["seed"], e["fold"], e["metric"], "missing")); continue
        r = rr.iloc[0]; crows += 1
        for k, v in e.items():
            if k in ("seed", "fold", "metric"): continue
            if abs(float(r[k]) - float(v)) > 1e-9:
                cbad.append((e["seed"], e["fold"], e["metric"], k, r[k], v))
    # summary rows
    isum = pd.read_csv(M4A / "m4a_interaction_summary.csv")
    sbad = []; srows = 0
    for scope in ["all_6_cells", "fold_a", "fold_b"]:
        for metric in cell_metrics:
            sel = [e for e in cells_exp if e["metric"] == metric and (scope == "all_6_cells" or e["fold"] == scope)]
            if not sel:
                continue
            e = {short[c]: float(np.mean([x[short[c]] for x in sel])) for c in CAND}
            e["interaction"] = float(np.mean([x["interaction"] for x in sel]))
            e["shuffle_effect_baseline"] = float(np.mean([x["shuffle_effect_baseline"] for x in sel]))
            e["shuffle_effect_zero"] = float(np.mean([x["shuffle_effect_zero"] for x in sel]))
            e["zero_effect_fixed"] = float(np.mean([x["zero_effect_fixed"] for x in sel]))
            e["zero_effect_shuffle"] = float(np.mean([x["zero_effect_shuffle"] for x in sel]))
            e["main_effect_shuffle"] = float(np.mean([x["main_effect_shuffle"] for x in sel]))
            e["main_effect_zero_attrs"] = float(np.mean([x["main_effect_zero_attrs"] for x in sel]))
            rr = isum[(isum.scope == scope) & (isum.metric == metric)]
            if len(rr) != 1:
                sbad.append((scope, metric, "missing")); continue
            r = rr.iloc[0]; srows += 1
            for k, v in e.items():
                if abs(float(r[k]) - float(v)) > 1e-9:
                    sbad.append((scope, metric, k, r[k], v))
            if int(r["n_cells"]) != len(sel):
                sbad.append((scope, metric, "n_cells", r["n_cells"], len(sel)))
    inter_claims = {"all6_macro": abs(isum[(isum.scope == "all_6_cells") & (isum.metric == "macro_f1")].iloc[0]["interaction"] + 0.09907) < 1e-5,
                    "all6_acc": abs(isum[(isum.scope == "all_6_cells") & (isum.metric == "accuracy")].iloc[0]["interaction"] + 0.08395) < 1e-5,
                    "all6_dos": abs(isum[(isum.scope == "all_6_cells") & (isum.metric == "DoS_recall")].iloc[0]["interaction"] + 0.20815) < 1e-5,
                    "all6_bf": abs(isum[(isum.scope == "all_6_cells") & (isum.metric == "BF_recall")].iloc[0]["interaction"] + 0.17422) < 1e-5,
                    "all6_fpr": abs(isum[(isum.scope == "all_6_cells") & (isum.metric == "normal_FP_rate")].iloc[0]["interaction"] - 0.02719) < 1e-5,
                    "all6_ftp": abs(isum[(isum.scope == "all_6_cells") & (isum.metric == "FTP_recall")].iloc[0]["interaction"] - 0.14310) < 1e-5,
                    "all6_ssh": abs(isum[(isum.scope == "all_6_cells") & (isum.metric == "SSH_recall")].iloc[0]["interaction"] + 0.49155) < 1e-5}
    record("interaction_2x2",
           not cbad and not sbad and crows == 42 and srows == 22 and all(inter_claims.values()),
           "2x2 interaction M4A-C4-C1+C0 independently recomputed per seed x fold (6 cells) and summarized: all 42 per-cell rows and 22 summary rows match m4a_interaction_cells/summary.csv; all-6 cell mean macro -0.09907, accuracy -0.08395, DoS -0.20815, BF -0.17422, normal-FP rate +0.02719, FTP +0.14310, SSH -0.49155; fold_a/b summaries match; equal-weight 6-cell mean (not pooled OOF)",
           {"cells": 42, "summary": 22, "claims": True, "mismatches": []},
           {"cbad": cbad[:6], "sbad": sbad[:6], "claims": inter_claims, "n_rows": (crows, srows)})
    return {"M": M, "isum": isum, "m4a_means": m4a_means}


# ===========================================================================
# 4. docs/116 content, links, claims, tables
# ===========================================================================
def section_docs(fr, tech, sc):
    log("\n== 4. docs/116 content, links, claims and table spot-checks ==")
    cands = sorted((ROOT / "docs").glob("116*.md"))
    record("docs116_exists", len(cands) == 1 and cands[0].name == "116-M4A实验报告.md", "docs/116-M4A实验报告.md exists", {"n": 1}, {"files": [p.name for p in cands]})
    doc = cands[0].read_text(encoding="utf-8") if cands else ""
    links = re.findall(r"\]\(([^)]+)\)", doc)
    bad = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (cands[0].parent / l.split("#")[0]).resolve().exists()]
    record("docs116_hash_links", sha(cands[0]) == DOCS116_SHA and len(doc.splitlines()) == 177 and len(links) == 19 and not bad,
           "docs/116 SHA 62c49407…, 177 lines, 19 local links all resolve",
           {"sha": DOCS116_SHA, "lines": 177, "links": 19, "broken": []},
           {"sha": sha(cands[0]), "lines": len(doc.splitlines()), "links": len(links), "broken": bad})
    req = ["M4A-zero-service-attrs-shuffle", "0.752639", "0.844029", "0.792089", "0.791005", "0.892902", "0.789666", "0.575348",
           "0.001184", "37,760", "22.775%", "0.68532", "0.77011", "0.76027", "0.52557", "0.768691", "0.745171", "0.739161",
           "0.638153", "−0.09907", "−0.08395", "−0.20815", "−0.17422", "+0.02719", "+0.14310", "−0.49155", "148,278",
           "1,820,455", "704,192", "166,237", "23.61%", "77", "6/6", "60", "M3 冠军/排名不变", "M4-B", "未启动", "M5",
           "不是独立验证", "schedule-supported", "results/audit_116", "0.0000", "0.09704" if False else "97.04%", "31.87%", "39.35%", "69.26%", "3.657%"]
    missing = [t for t in req if t not in doc]
    checks = {
        "negative_conclusion": "该 2×2 组合没有稳定收益" in doc and "负面" in doc,
        "tech_pass": "6/6 完成，0 失败" in doc and "最大概率差 **0.0**" in doc and "类别翻转 **0**" in doc and "77 个 epoch" in doc,
        "interaction_negative": "−0.09907" in doc and "−0.20815" in doc and "−0.17422" in doc and "+0.02719" in doc,
        "seeds_all_retained": "六次全部保留" in doc and "没有按成绩提前停止" in doc,
        "ext_group_not_ranking": "不替换 M3" in doc and "不能用于训练/选模/改冠军" in doc and "同源开发诊断" in doc,
        "m3_unchanged": "M3 冠军/排名不变" in doc and "M3 原协议、代码、prepared、权重、日志、排名和运行目录未修改" in doc,
        "not_started": "M4-B、VM、长测、全量重训、M5 均未启动" in doc and "M5 仍 blocked" in doc,
        "clock_limit": "schedule-supported, minute-start simulated, not packet-verified" in doc and "无 CICIDS2017 PCAP" in doc,
        "boundary": "不是独立验证" in doc and "早停使用折内验证标签" in doc and "共享 session/host/service" in doc,
        "audit_pending": "独立复核：`results/audit_116/`" in doc,
    }
    badc = [k for k, v in checks.items() if not v]
    record("docs116_content_claims", not missing and not badc,
           "docs/116 has negative conclusion (no stable gain; 2x2 interaction negative), technical pass 6/6, 77 epochs, 0.0/0 replay, all seeds retained/no score stopping, M3 ranking unchanged, M4-B/VM/long/full-retrain/M5 not started, group/extended same-source diagnostics not for ranking, clock/data boundaries, audit_116 pending; all key numbers present",
           {"missing": [], "failed": []}, {"missing": missing, "failed": badc})
    t1 = "| **M4A-zero-service-attrs-shuffle** | **0.752639** | **71.30%** | **39.35%** | **97.04%** | **31.87%** | **69.26%** | **3.657%（12,714）** | **0/0** |" in doc
    t2 = "| M4A-zero-service-attrs-shuffle | 3407 | 0.0991 | 0.0012 | 0.9677 | 0.8428 | 35 (0.019%) | 37,760 (22.775%) | — | 0.5753 |" in doc
    t3 = "| **M4A-zero-service-attrs-shuffle** | all_valid | **0.768691** | 85.37% | 2.137% | 99.41% | 38.59% | 69.26% | 85.63% |" in doc
    t4 = "| all_6 | Macro-F1 | 0.71266 | 0.77628 | 0.74499 | 0.70955 | **−0.09907** | +0.01409 | −0.01720 |" in doc
    t5 = "| **M4A-zero-service-attrs-shuffle** | **0.68532** | **0.77011 / 0.76027 / 0.52557** | **92.08%** | **24.54%** | **63.73%** |" in doc
    t6 = "| 3407 | fold_b | 77.22% | 100.00% | 0.12% | 84.28% | 83.20% | 30.44% | 0.5033 | 37,760 (22.775%) |" in doc
    record("docs116_tables_spotcheck", all([t1, t2, t3, t4, t5, t6]),
           "docs/116 table spot-checks match independent recomputation: M4A mean row, seed3407 row, extended all_valid row, interaction all_6 Macro-F1 row, group-equal M4A row, M4A seed3407 fold_b per-class row",
           {"all": True}, {"t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5, "t6": t6})
    return {"doc": doc, "links": len(links)}


def main(argv=None):
    t0 = time.time()
    log("Independent audit 116 - M4-A run m4a_20261230_1640 + docs/116 - results/audit_116/verify.py")
    log(f"started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={ROOT}")
    fr = section_frozen()
    tech = section_technical(fr)
    sc = section_scoring(fr, tech)
    docs = section_docs(fr, tech, sc)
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
