#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Technical verification for M4-A trained tasks (no retraining, no M3 overwrite).

Verifies for requested seeds/folds:
  * actual input audit (99-dim, service_x zero, M4A/C4 digest equality)
  * actual per-epoch training order trace vs independent M3 shuffle formula
  * prediction parquet keys/y/support/probability/argmax against canonical OOF manifest
  * checkpoint reload into a fresh model and independent replay of validation predictions
  * result/log/prediction/checkpoint hashes and log/best-epoch consistency
  * frozen M3 baseline before/after unchanged
Outputs pilot/technical verification JSON+MD under the M4-A run dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/m4a_protocol.yaml"
PROB_COLS = ["p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]
TOL = 0.0


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_task(cid: str, fold: str, seed: int, cfg: Dict[str, Any], run_dir: Path,
                data: Dict[str, Any], views: Dict[str, Any], oof: pd.DataFrame) -> Dict[str, Any]:
    res_path = run_dir / "results" / cid / f"{fold}_seed_{seed}.json"
    log_path = run_dir / "logs" / cid / f"{fold}_seed_{seed}.jsonl"
    pred_path = run_dir / "predictions" / "per_run" / cid / f"{fold}_seed_{seed}.parquet"
    ckpt_path = run_dir / "checkpoints" / cid / f"{fold}_seed_{seed}.pt"
    trace_path = run_dir / "order_traces" / cid / f"{fold}_seed_{seed}.json"
    out: Dict[str, Any] = {"candidate": cid, "fold": fold, "seed": int(seed), "checks": {}}
    def rec(name, ok, **detail):
        out["checks"][name] = {"passed": bool(ok), **detail}
        if not ok:
            out.setdefault("failed", []).append(name)

    for p in (res_path, log_path, pred_path, ckpt_path, trace_path):
        rec(f"exists_{p.name}", p.exists(), path=str(p))
    if out.get("failed"):
        out["passed"] = False
        return out
    r = json.loads(res_path.read_text(encoding="utf-8"))
    tr = json.loads(trace_path.read_text(encoding="utf-8"))
    rec("result_identity", r.get("candidate") == cid and r.get("fold") == fold and int(r.get("seed", -1)) == int(seed)
        and r.get("training_order") == "shuffle" and r.get("loss") == "ce" and r.get("selector") == "pooled"
        and int(r.get("flow_dim", -1)) == 99, best_epoch=r.get("best_epoch"), epochs_run=r.get("epochs_run"),
        training_order=r.get("training_order"), flow_dim=r.get("flow_dim"))
    rec("pred_hash_matches_result", r.get("predictions_sha256") == sha(pred_path))
    rec("log_hash_matches_result", r.get("log_sha256") == sha(log_path))
    rec("ckpt_hash_matches_result", r.get("checkpoint", {}).get("sha256") == sha(ckpt_path))

    # log entries / best epoch
    logs = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    sel = [float(x["selector_value"]) for x in logs]
    rec("log_entries", len(logs) == int(r.get("epochs_run", -1)), n_logs=len(logs), epochs_run=r.get("epochs_run"))
    rec("log_best_epoch", 1 <= int(r.get("best_epoch", 0)) <= len(logs) and abs(max(sel) - float(r.get("best_selector_value", -1))) <= 1e-12,
        best_epoch=r.get("best_epoch"), max_selector=max(sel))
    rec("stop_reason", r.get("stop_reason") in ("early_stop", "max_epochs"), stop_reason=r.get("stop_reason"))

    # order trace independently recomputed from M3 formula
    windows = sorted([(int(v.get("target_order", 0)), str(v.get("window_key"))) for v in views["fit"]], key=lambda x: x[0])
    n = len(windows)
    plan_checks = []
    for e in range(1, int(r.get("epochs_run", 0)) + 1):
        plan = np.random.RandomState(int(seed) * 100000 + int(e)).permutation(n)
        expected = [windows[int(i)][0] for i in plan]
        got = tr["epochs"][e - 1]["actual_target_order"] if e - 1 < len(tr.get("epochs", [])) else None
        plan_checks.append(got == expected)
    rec("order_trace_matches_independent_formula", all(plan_checks) and bool(tr.get("all_epochs_match"))
        and int(tr.get("epochs_run", -1)) == int(r.get("epochs_run", -2)) and int(tr.get("n_train", -1)) == n,
        n_train=n, epochs=len(plan_checks), all_epochs_match=tr.get("all_epochs_match"), per_epoch=plan_checks)
    rec("order_first_two_epochs_present", len(tr.get("epochs", [])) >= 2 and all(x.get("order_matches_plan") for x in tr["epochs"][:2]),
        first5=[tr["epochs"][0]["actual_first5"] if tr.get("epochs") else None])

    # predictions vs canonical OOF
    pred = pd.read_parquet(pred_path)
    sub = oof[oof["fold"].astype(str) == fold].copy()
    rec("pred_n", len(pred) == len(sub), n_pred=len(pred), n_manifest=len(sub))
    keys_p = set(zip(pred["session"].astype(str), pred["record"].astype(int)))
    keys_m = set(zip(sub["session"].astype(str), sub["record"].astype(int)))
    rec("pred_keys_exact", keys_p == keys_m and pred[["session", "record"]].duplicated().sum() == 0,
        missing=len(keys_m - keys_p), extra=len(keys_p - keys_m), duplicate=int(pred[["session", "record"]].duplicated().sum()))
    m = pred.merge(sub[["session", "record", "y", "fold", "activity", "capture_batch"]], on=["session", "record"], suffixes=("", "_man"), validate="one_to_one")
    rec("pred_y_fold_exact", len(m) == len(pred) and bool((m["y"] == m["y_man"]).all()) and bool((m["fold"].astype(str) == m["fold_man"].astype(str)).all()),
        y_mismatch=int((m["y"] != m["y_man"]).sum()), n_joined=len(m))
    probs = pred[PROB_COLS].to_numpy(dtype=np.float64)
    rec("probs_finite_sum", bool(np.isfinite(probs).all()) and float(np.max(np.abs(probs.sum(axis=1) - 1.0))) <= 1e-5,
        max_abs_sum_dev=float(np.max(np.abs(probs.sum(axis=1) - 1.0))))
    pred_arg = probs.argmax(axis=1).astype(int)
    rec("pred_argmax", bool((pred_arg == pred["pred"].to_numpy(dtype=int)).all()), flips=int((pred_arg != pred["pred"].to_numpy(dtype=int)).sum()))
    sup = pred["y"].value_counts().sort_index().to_dict()
    exp_sup = sub["y"].value_counts().sort_index().to_dict()
    rec("support_exact", {int(k): int(v) for k, v in sup.items()} == {int(k): int(v) for k, v in exp_sup.items()}, supports={int(k): int(v) for k, v in sup.items()})

    # checkpoint reload and independent validation replay
    cand = dict(cfg["candidate"])
    model = mmodel.make_model(cand, 99, int(seed))
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    items_val = mmodel._prepare_items(views["val"], "gat")
    with torch.inference_mode():
        rep = mmodel._eval_views(model, items_val, "gat")
    keys = [tuple(k) for k in rep["keys"]]
    rp = pd.DataFrame({"session": [k[0] for k in keys], "record": [int(k[1]) for k in keys], "y_replay": rep["y"]})
    for i, col in enumerate(PROB_COLS):
        rp[col + "_replay"] = rep["probs"][:, i]
    rp["pred_replay"] = rep["probs"].argmax(axis=1).astype(int)
    j = pred.merge(rp, on=["session", "record"], validate="one_to_one")
    max_diff = float(np.max(np.abs(j[PROB_COLS].to_numpy() - j[[c + "_replay" for c in PROB_COLS]].to_numpy()))) if len(j) == len(pred) else float("nan")
    flips = int((j["pred"].to_numpy() != j["pred_replay"].to_numpy()).sum()) if len(j) == len(pred) else -1
    pred_mismatch = int((j["pred"].to_numpy() != j["pred_replay"].to_numpy()).sum()) if len(j) == len(pred) else -1
    rec("weight_reload_replay", len(j) == len(pred) and max_diff <= TOL and flips == 0,
        n_replayed=len(j), max_abs_prob_diff=max_diff, class_flips=flips, pred_mismatch=pred_mismatch, tolerance=TOL,
        note="fresh model + torch.load(checkpoint, weights_only=True) + mmodel._eval_views; compared to saved per-run parquet")
    rec("replay_y", bool((j["y"].to_numpy() == j["y_replay"].to_numpy()).all()) if len(j) == len(pred) else False)

    out["passed"] = not out.get("failed")
    out["summary"] = {"best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                      "n": int(len(pred)), "max_abs_prob_diff": max_diff, "class_flips": flips,
                      "fold": fold, "seed": int(seed)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cid = cfg["candidate"]["id"]
    run_dir = Path(args.run_dir).resolve() if args.run_dir else ROOT / cfg["output"]["run_dir"]
    seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
    folds = args.folds if args.folds is not None else list(cfg["folds"])
    out_path = Path(args.out).resolve() if args.out else run_dir / ("pilot_verification.json" if set(seeds) == {42} else "technical_verification.json")
    t0 = datetime.now().astimezone()
    data = m3t.load_prepared_data(ROOT / cfg["frozen_m3"]["run_dir"])
    oof = data["oof_manifest"]
    c4 = dict(mc.CANDIDATE_BY_ID["C4-zero-service-attrs"])
    cand = dict(cfg["candidate"])
    views = {}
    for fold in folds:
        gf = data["folds"][fold]["graphs_fit"]; gv = data["folds"][fold]["graphs_val"]
        vm_f, vm_v, _ = m3t.build_view_pair(gf, gv, cand)
        vc_f, vc_v, _ = m3t.build_view_pair(gf, gv, c4)
        views[fold] = {"fit": vm_f, "val": vm_v, "c4_fit": vc_f, "c4_val": vc_v}
    results = []
    for seed in seeds:
        for fold in folds:
            print(f"[verify] {cid} {fold} seed={seed}", flush=True)
            results.append(verify_task(cid, fold, int(seed), cfg, run_dir, data, views[fold], oof))
    # frozen baseline before/after unchanged
    fb_b = json.loads((run_dir / "frozen_baseline_before.json").read_text(encoding="utf-8"))
    fb_a = json.loads((run_dir / "frozen_baseline_after.json").read_text(encoding="utf-8"))
    frozen_ok = bool(fb_b.get("passed") and fb_a.get("passed") and fb_b.get("frozen_paths_and_hashes") == fb_a.get("frozen_paths_and_hashes")
                     and fb_b.get("oof_predictions_45") == fb_a.get("oof_predictions_45") and fb_b.get("frozen_weights_18") == fb_a.get("frozen_weights_18"))
    # input audit file consistency
    ia = json.loads((run_dir / "input_audit.json").read_text(encoding="utf-8"))
    ia_ok = bool(ia.get("all_ok")) and all(v.get("all_ok") for v in ia.get("folds", {}).values())
    # independent digest check for views vs input_audit? Recompute digest from prepared views and compare fit/val digests.
    # (uses digest_view from m4a_train; no training)
    from scripts.p2.m4a_train import digest_view
    dig_ok = True
    dig_detail = {}
    for fold in folds:
        for tag in ("fit", "val"):
            got = [digest_view(v) for v in views[fold][tag]]
            exp = [x["digest"] for x in ia["folds"][fold][f"{tag}_window_digests"]]
            dig_detail[f"{fold}_{tag}"] = got == exp
            dig_ok = dig_ok and (got == exp)
    rec_all = {
        "generated_at": t0.isoformat(timespec="seconds"), "candidate": cid, "run_dir": str(run_dir),
        "seeds": [int(s) for s in seeds], "folds": folds, "tolerance": TOL,
        "tasks": results, "frozen_baseline_unchanged": frozen_ok,
        "input_audit_ok": ia_ok, "input_digest_matches_audit": dig_ok,
        "input_digest_detail": dig_detail,
        "all_passed": all(x.get("passed") for x in results) and frozen_ok and ia_ok and dig_ok,
        "note": "No retraining. Checkpoint reload only. Actual order trace from training-time forward hook; plan independently recomputed here with M3 formula.",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec_all, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [f"# M4-A technical verification ({'pilot' if set(seeds) == {42} else 'all requested'})", "",
          f"- generated: {rec_all['generated_at']}", f"- candidate: `{cid}`", f"- run_dir: `{run_dir}`",
          f"- seeds: {seeds}; folds: {folds}; tolerance: {TOL}",
          f"- **all_passed: {rec_all['all_passed']}**", "", "| fold | seed | best epoch | epochs | n | max abs prob diff | flips | passed |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for x in results:
        s = x.get("summary", {})
        md.append(f"| {x['fold']} | {x['seed']} | {s.get('best_epoch')} | {s.get('epochs_run')} | {s.get('n')} | {s.get('max_abs_prob_diff')} | {s.get('class_flips')} | {x.get('passed')} |")
    md += ["", f"- frozen baseline unchanged: {frozen_ok}; input audit: {ia_ok}; input digest matches audit: {dig_ok}", ""]
    out_path.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": rec_all["all_passed"], "frozen_unchanged": frozen_ok, "input_audit_ok": ia_ok, "digest_ok": dig_ok,
                      "tasks": [{"fold": x["fold"], "seed": x["seed"], "passed": x.get("passed"), "summary": x.get("summary"), "failed": x.get("failed")} for x in results]}, ensure_ascii=False, indent=2), flush=True)
    return 0 if rec_all["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
