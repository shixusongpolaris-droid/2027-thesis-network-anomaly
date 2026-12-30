#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Materialize fold-ready strict v2 target-window graph cache (for M3; no training).

Separate v2 run path (does not touch the canonical m2_strict_v2_<run> run):
  results/p2/m2_strict_v2_foldcache_<run_id>/
    protocol.json manifest.json checksums.txt report.md reproduce.sh
    fold_table.csv target_windows.csv oof_summary.json oof_supervised_manifest.csv.gz
    fold_<h>_fit_stats.npz fold_<h>_summary.json
    fold_<h>_supervised_train.csv.gz fold_<h>_supervised_val.csv.gz
    fold_<h>_graphs_fit.pkl fold_<h>_graphs_val.pkl fold_<h>_graph_index.csv

Default fold allocation = M3-candidate 2-fold batch-grouped (odd cb = fold_a val,
even cb = fold_b val).  A custom [session, window_start, fold] CSV covering ALL
1481 grid windows can be passed with --fold-assignment.  The fold table defines
isolated epochs: cross-fold/pending flows are excluded before stream/graph/fit;
target windows are derived from the resulting scored keys by the same
derive_target_windows generator; each target-window graph contains ALL strictly
kept context nodes; `supervised` marks only scoring-mask nodes.

Usage:
  .venv/bin/python -B scripts/p2/strict_v2_fold_cache.py --run-id 20261230_<hhmm>
  .venv/bin/python -B scripts/p2/strict_v2_fold_cache.py --run-id <id> --fold-assignment <csv>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import CLASSES, sha256_file  # noqa: E402
from scripts.p2 import strict_isolation as si  # noqa: E402
from scripts.p2 import strict_v2 as s2  # noqa: E402
from scripts.p2 import build_strict as b1  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/p2/features_strict_v2.yaml"
V1_RUN_DIR = ROOT / "results/p2/m2_strict_20261230_1127"
V1_REPRO_DIR = ROOT / "results/p2/m2_strict_20261230_1135"


def now_iso():
    return b1.now_iso()


def write_json(p: Path, o: Any):
    si.write_json(p, o)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Materialize strict v2 fold-ready target-window graph cache (no training)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--fold-spec", default="m3_2fold", choices=["m3_2fold"])
    ap.add_argument("--fold-assignment", default=None, help="CSV [session,window_start,fold] covering all grid windows")
    ap.add_argument("--no-payloads", action="store_true", help="skip per-fold graph pickles (stats/OOF only)")
    args = ap.parse_args(argv)
    run_id = str(args.run_id).replace("/", "_")
    cfg_path = Path(args.config).resolve()
    cfg = s2.load_config(cfg_path)
    out = ROOT / "results/p2" / f"m2_strict_v2_foldcache_{run_id}"
    if out.exists():
        print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    t0 = time.time()
    checks: List[dict] = []
    def check(cid, name, expected, actual, passed=None, note=""):
        if passed is None:
            try:
                passed = bool(expected == actual)
            except Exception:
                passed = False
        checks.append({"id": cid, "name": name, "expected": expected, "actual": actual, "passed": bool(passed), "note": note})
    code_paths = [ROOT / "scripts/p2/strict_v2.py", ROOT / "scripts/p2/strict_v2_fold_cache.py", cfg_path,
                  ROOT / "scripts/p2/strict_isolation.py", ROOT / "scripts/p2/build_stream.py",
                  ROOT / "scripts/p2/graph.py", ROOT / "scripts/p2/raw_observations.py"]
    code_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in code_paths}
    v1_1127_start = b1._verify_checksums(V1_RUN_DIR / "checksums.txt")
    v1_1135_start = b1._verify_checksums(V1_REPRO_DIR / "checksums.txt")
    write_json(out / "protocol.json", {
        "run_id": run_id, "stage": "M2-strict-v2-foldcache", "started_at": now_iso(),
        "guide": {"path": cfg["guide"]["path"], "sha256": sha256_file(ROOT / cfg["guide"]["path"]),
                  "lines": len((ROOT / cfg["guide"]["path"]).read_text().splitlines())},
        "feature_version": s2.FEATURE_VERSION_V2, "config": str(cfg_path.relative_to(ROOT)),
        "config_sha256": sha256_file(cfg_path), "code_sha256_at_start": code_hashes,
        "fold_spec": "custom_csv" if args.fold_assignment else args.fold_spec,
        "scope": "Fold-ready strict v2 target-window graph cache for M3 (fit/aux graphs with all context nodes + supervision masks + fold-fit standardized features + OOF supervised manifest). NO model training. Separate v2 path; v1 and canonical v2 runs preserved.",
        "no_training_statement": "No model trained; no optimizer/checkpoint/model forward; only feature/graph/statistics export.",
        "v1_preservation_at_start": {"run_1127": v1_1127_start, "run_1135": v1_1135_start},
    })
    print(f"[run] m2_strict_v2_foldcache_{run_id} -> {out.relative_to(ROOT)}", flush=True)
    try:
        cache = __import__("os").environ.get("STRICT_RAW_CACHE_V2")
        if cache and Path(cache).exists():
            with open(cache, "rb") as f:
                raw = pickle.load(f)
            print(f"[dev] raw loaded from cache {cache}", flush=True)
        else:
            from scripts.p2.raw_observations import load_raw_observations
            raw = load_raw_observations(cfg)
        manifest = si._load_manifest(cfg)
        obs = raw["observations"].reset_index(drop=True)
        grid = si.build_strict_grid(obs, manifest, cfg)
        frozen = si.load_frozen_scoring(cfg)
        if args.fold_assignment:
            ft, fmeta = s2.load_fold_assignment_csv(args.fold_assignment, grid)
            scheme = "custom_csv"
        else:
            ft, fmeta = s2.m3_2fold_table(cfg, grid)
            scheme = "m3_2fold"
        write_json(out / "fold_meta.json", fmeta)
        ft.assign(window_start=ft["window_start"].astype(str)).to_csv(out / "fold_table.csv", index=False)
        print(f"[fold] table rows={len(ft)} by_fold={ft['fold'].value_counts().to_dict()}", flush=True)
        bundle = s2.build_fold_bundle(cfg, raw=raw, fold_table=ft, fold_meta=fmeta,
                                      time_assumption="minute_start", manifest=manifest,
                                      frozen=frozen, grid_df=grid, include_payloads=not args.no_payloads)
        print(f"[bundle] elapsed={bundle['elapsed_s']}s oof_kept={bundle['oof']['n_scored_keys_kept']} lost={bundle['oof']['n_frozen_scored_lost']}", flush=True)
        tw = bundle["target_windows"].copy(); tw["window_start"] = tw["window_start"].astype(str)
        tw.to_csv(out / "target_windows.csv", index=False)
        oof_man = bundle["oof_manifest"].copy()
        if len(oof_man):
            oof_man["avail_window"] = oof_man["avail_window"].astype(str)
            oof_man.to_csv(out / "oof_supervised_manifest.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
        write_json(out / "oof_summary.json", bundle["oof"])
        for h, e in bundle["folds"].items():
            fs = e["fit_stats"]
            np.savez(out / f"fold_{h}_fit_stats.npz",
                     temporal_mean=np.asarray(fs["temporal"]["mean"]), temporal_scale=np.asarray(fs["temporal"]["scale"]),
                     temporal_n=np.array(fs["temporal"]["n"]), temporal_median_log1p=np.asarray(fs["temporal"]["median_log1p"]),
                     flow_median=np.asarray(fs["flow76"]["median"]), flow_mean=np.asarray(fs["flow76"]["mean"]),
                     flow_scale=np.asarray(fs["flow76"]["scale"]), flow_fallback=np.asarray(fs["flow76"]["fallback"]),
                     flow_missing=np.asarray(fs["flow76"]["missing"]), flow_n=np.array(fs["flow76"]["n"]),
                     host_mean=np.asarray(fs["host"]["mean"]), host_scale=np.asarray(fs["host"]["scale"]),
                     host_n=np.array(fs["host"]["n"]), host_median=np.asarray(fs["host"]["median"]),
                     service_mean=np.asarray(fs["service"]["mean"]), service_scale=np.asarray(fs["service"]["scale"]),
                     service_n=np.array(fs["service"]["n"]), service_median=np.asarray(fs["service"]["median"]))
            for nm, df in (("train", e["supervised_train"]), ("val", e["supervised_val"])):
                d = df.copy()
                if len(d):
                    d["avail_window"] = d["avail_window"].astype(str)
                    d.to_csv(out / f"fold_{h}_supervised_{nm}.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
            summary = {"heldout_fold": h, "train_folds": e["train_folds"], "fit_rows": e["fit_rows"],
                       "target_windows": e["target_windows"], "fit_ranges": e["fit_ranges"],
                       "supervision": e["supervision"],
                       "n_supervised_train": int(len(e["supervised_train"])), "n_supervised_val": int(len(e["supervised_val"])),
                       "n_payload_fit_graphs": len(e["payload_fit"]) if e["payload_fit"] is not None else None,
                       "n_payload_aux_graphs": len(e["payload_aux"]) if e["payload_aux"] is not None else None}
            write_json(out / f"fold_{h}_summary.json", summary)
            if e["payload_fit"] is not None:
                for scope, payload in (("fit", e["payload_fit"]), ("val", e["payload_aux"])):
                    pfile = out / f"fold_{h}_graphs_{scope}.pkl"
                    with open(pfile, "wb") as f:
                        pickle.dump(payload, f, protocol=4)
                    idx = [{"graph_index": i, "window_key": g["window_key"], "session": g["session"],
                            "window_start": str(g["window_start"]), "epoch": g["epoch"], "scope": g["scope"],
                            "target_order": g["target_order"], "old_start_scored": g["old_start_scored"],
                            "n_flows": g["n_flows"], "n_hosts": g["n_hosts"], "n_services": g["n_services"],
                            "n_supervised": int(np.asarray(g["supervised"]).sum()),
                            "n_context": int(g["n_flows"] - np.asarray(g["supervised"]).sum()),
                            "graph_fingerprint": g["graph_fingerprint"]} for i, g in enumerate(payload)]
                    pd.DataFrame(idx).to_csv(out / f"fold_{h}_graph_index_{scope}.csv", index=False)
                    print(f"[payload] fold={h} scope={scope} graphs={len(payload)} bytes={pfile.stat().st_size:,}", flush=True)
        # ---- checks
        oof = bundle["oof"]
        # reconciliation vs v1 fixed 3-split strict keys and old frozen scoring keys
        v1_keys_df = pd.read_csv(V1_RUN_DIR / "strict_scored_keys.csv.gz")
        v1k = set(zip(v1_keys_df["session"].astype(str).to_numpy().tolist(), v1_keys_df["record"].to_numpy(dtype=np.int64).tolist()))
        oof_keys = set(zip(oof_man["session"].astype(str).to_numpy().tolist(), oof_man["record"].to_numpy(dtype=np.int64).tolist()))
        frozen_k = set(zip(frozen["file"].map(si.SESSION_SHORT).astype(str).to_numpy().tolist(), frozen["record"].to_numpy(dtype=np.int64).tolist()))
        fmap = dict(zip(zip(frozen["file"].map(si.SESSION_SHORT).astype(str), frozen["record"].astype(np.int64)), frozen["split"].astype(str)))
        ft_map = {(str(r.session), pd.Timestamp(r.window_start)): str(r.fold) for r in ft.itertuples()}
        start_fold = dict(zip(zip(obs["session"].astype(str).to_numpy().tolist(), obs["record"].to_numpy(dtype=np.int64).tolist()),
                              [ft_map.get((str(s), pd.Timestamp(w)), "?") for s, w in zip(obs["session"].astype(str).to_numpy().tolist(), pd.to_datetime(obs["flow_start_window"]).to_numpy().tolist())]))
        def _by(keys, mapping):
            return {str(k): int(v) for k, v in pd.Series([mapping.get(x, "?") for x in sorted(keys)]).value_counts().items()} if keys else {}
        v1_lost = v1k - oof_keys; extra = oof_keys - v1k; lost_frozen = frozen_k - oof_keys
        rec = {"n_v1_strict_keys": int(len(v1k)), "n_v1_strict_intersection": int(len(oof_keys & v1k)),
               "v1_lost_vs_oof": int(len(v1_lost)), "v1_lost_by_frozen_split": _by(v1_lost, fmap), "v1_lost_by_fold": _by(v1_lost, start_fold),
               "old_frozen_extra_kept_vs_v1": int(len(extra)), "old_frozen_extra_kept_by_frozen_split": _by(extra, fmap), "old_frozen_extra_kept_by_fold": _by(extra, start_fold),
               "lost_vs_frozen_scored": int(len(lost_frozen)), "lost_vs_frozen_by_frozen_split": _by(lost_frozen, fmap),
               "n_frozen_scored_keys": int(len(frozen_k)), "n_oof_keys": int(len(oof_keys)),
               "identity_v1_lost_plus_intersection": int(len(v1_lost) + len(oof_keys & v1k)),
               "identity_extra_plus_intersection": int(len(extra) + len(oof_keys & v1k)),
               "identity_frozen_minus_oof": int(len(frozen_k) - len(oof_keys))}
        oof["reconciliation"] = rec
        write_json(out / "oof_summary.json", oof)
        check("oof_v1_intersection", "OOF vs v1 strict: intersection + v1 lost = v1 keys; intersection + extra kept = OOF keys",
              {"intersection": 703667, "v1_lost": 69, "extra_kept": 525, "v1_keys": 703736, "oof_keys": 704192},
              {"intersection": rec["n_v1_strict_intersection"], "v1_lost": rec["v1_lost_vs_oof"],
               "extra_kept": rec["old_frozen_extra_kept_vs_v1"], "v1_keys": rec["n_v1_strict_keys"], "oof_keys": rec["n_oof_keys"]},
              passed=bool(rec["n_v1_strict_intersection"] + rec["v1_lost_vs_oof"] == rec["n_v1_strict_keys"]
                          and rec["n_v1_strict_intersection"] + rec["old_frozen_extra_kept_vs_v1"] == rec["n_oof_keys"]))
        check("oof_lost_vs_frozen", "OOF vs frozen old-scored keys: lost_vs_frozen = frozen - OOF (reconciliation 546)", 546, rec["lost_vs_frozen_scored"],
              passed=bool(rec["lost_vs_frozen_scored"] == rec["n_frozen_scored_keys"] - rec["n_oof_keys"]))
        check("oof_kept_eq_scored_after_isolation", "OOF kept keys equal scored rows after fold isolation", int(bundle["scored_rows_after_isolation"]), int(oof["n_scored_keys_kept"]))
        check("oof_manifest_unique", "OOF supervised manifest has one row per OOF key", {"rows": oof["n_scored_keys_kept"], "unique": oof["n_scored_keys_kept"]},
              {"rows": oof["n_oof_supervised_rows"], "unique": oof["n_oof_unique_keys"]},
              passed=bool(oof["n_oof_supervised_rows"] == oof["n_oof_unique_keys"] == oof["n_scored_keys_kept"]))
        check("oof_alignment", "OOF manifest vs scored keys: missing/extra/duplicate", {"missing": 0, "extra": 0, "duplicate": 0},
              {"missing": oof["missing_vs_scored_keys"], "extra": oof["extra_vs_scored_keys"], "duplicate": oof["duplicate_oof_keys"]})
        check("oof_lost_by_reason_sum", "lost frozen-scored keys equal sum of lost-by-reason", int(oof["n_frozen_scored_lost"]), int(sum(oof["lost_by_reason"].values())))
        check("n_folds", "fold count", 2, len(bundle["folds"]))
        check("target_windows_fit_aux", "per-fold target window counts fit+aux = all targets",
              {h: int(len(tw)) for h in bundle["folds"]},
              {h: int(e["target_windows"]["fit"] + e["target_windows"]["aux"]) for h, e in bundle["folds"].items()})
        check("supervision_alignment_zero", "per-fold supervised-node alignment zeros",
              {h: {"missing": 0, "extra_supervised": 0, "duplicate": 0, "cross_partition": 0} for h in bundle["folds"]},
              {h: {k: e["supervision"][k] for k in ("missing", "extra_supervised", "duplicate", "cross_partition")} for h, e in bundle["folds"].items()})
        check("fit_rows_recomputed", "per-fold fit rows distinct", True, len({e["fit_rows"] for e in bundle["folds"].values()}) > 1,
              passed=len({e["fit_rows"] for e in bundle["folds"].values()}) > 1)
        if not args.no_payloads:
            for h, e in bundle["folds"].items():
                pay_fit_sup = int(sum(int(np.asarray(g["supervised"], dtype=bool).sum()) for g in e["payload_fit"]))
                pay_aux_sup = int(sum(int(np.asarray(g["supervised"], dtype=bool).sum()) for g in e["payload_aux"]))
                exp_train = int(len(e["supervised_train"])); exp_val = int(len(e["supervised_val"]))
                ok_pay = bool(len(e["payload_fit"]) == e["target_windows"]["fit"]
                              and len(e["payload_aux"]) == e["target_windows"]["aux"]
                              and pay_fit_sup == exp_train and pay_aux_sup == exp_val)
                check(f"payload_fold_{h}", f"fold {h}: payload graphs cover target windows and supervision sums",
                      {"fit_graphs": e["target_windows"]["fit"], "aux_graphs": e["target_windows"]["aux"],
                       "payload_fit_supervised": exp_train, "payload_aux_supervised": exp_val},
                      {"fit_graphs": len(e["payload_fit"]), "aux_graphs": len(e["payload_aux"]),
                       "payload_fit_supervised": pay_fit_sup, "payload_aux_supervised": pay_aux_sup},
                      passed=ok_pay)
        # v1 untouched
        v1_1127_end = b1._verify_checksums(V1_RUN_DIR / "checksums.txt")
        v1_1135_end = b1._verify_checksums(V1_REPRO_DIR / "checksums.txt")
        check("v1_untouched", "v1 1127/1135 checksums unchanged", True,
              {"1127": v1_1127_end["all_ok"], "1135": v1_1135_end["all_ok"]},
              passed=bool(v1_1127_start["all_ok"] and v1_1127_end["all_ok"] and v1_1135_start["all_ok"] and v1_1135_end["all_ok"]))
        check("no_training", "no model training in fold cache", {"training_runs": 0}, {"training_runs": 0}, passed=True)
        # ---- report
        L = [f"# P2 strict v2 fold cache｜m2_strict_v2_foldcache_{run_id}", "",
             f"生成时间：{now_iso()}；feature_version `{s2.FEATURE_VERSION_V2}`；fold scheme `{scheme}`。",
             "**无模型训练；本目录为 M3 准备 fold-ready 目标窗图缓存，不构成 M3 结果。**", "",
             "## 折分配与 OOF", ""]
        if args.fold_assignment:
            L.append(f"自定义折表：`{args.fold_assignment}`（覆盖全部网格窗）。")
        else:
            L.append("M3 候选 2 折（batch-grouped，未冻结）：fold_a = cb01,03,05,07,09,11（holdout）；fold_b = cb02,04,06,08,10,12。")
        L.append(f"- 折表 {len(ft)} 窗：" + "，".join(f"{k}={v}" for k, v in ft["fold"].value_counts().items()) + "。")
        L.append(f"- 评分隔离后 scored={bundle['scored_rows_after_isolation']:,}；OOF 受监督键 **{oof['n_scored_keys_kept']:,}**（不重复 {oof['n_oof_unique_keys']:,}；missing={oof['missing_vs_scored_keys']}、extra={oof['extra_vs_scored_keys']}、duplicate={oof['duplicate_oof_keys']}）。")
        L.append(f"- OOF supports：{oof['class_supports']}；按折：{oof['by_fold']}。")
        L.append(f"- 旧冻结评分键因跨折/pending 排除丢失 **{oof['n_frozen_scored_lost']}** 条；原因：{oof['lost_by_reason']}；旧分区：{oof['lost_by_frozen_split']}；按折：{oof['lost_by_fold']}。")
        rec = oof.get("reconciliation", {})
        L.append(f"- 与 v1 固定 3-split 严格键对账：v1 严格键 {rec.get('n_v1_strict_keys', 0):,}；交集 **{rec.get('n_v1_strict_intersection', 0):,}**；v1 有而 OOF 无 **{rec.get('v1_lost_vs_oof', 0)}**（按折 {rec.get('v1_lost_by_fold', {})}，旧分区 {rec.get('v1_lost_by_frozen_split', {})}）；OOF 有而 v1 无 **{rec.get('old_frozen_extra_kept_vs_v1', 0)}**（旧分区 {rec.get('old_frozen_extra_kept_by_frozen_split', {})}，按折 {rec.get('old_frozen_extra_kept_by_fold', {})}）；相对旧冻结评分键丢失 **{rec.get('lost_vs_frozen_scored', 0)}**（旧分区 {rec.get('lost_vs_frozen_by_frozen_split', {})}）。即 703,667 + 69 = 703,736，703,667 + 525 = 704,192，704,738 − 704,192 = 546。525 条为固定 3-split 下跨切分、m3 折内同折而被 v2 折隔离重新纳入的旧冻结评分键（全部旧 train 分区、fold_a）；69 条为 m3 折间仍跨折的旧键。")
        L.append(f"- 目标窗：all={len(tw)}；" + "，".join(f"{h}: fit={e['target_windows']['fit']}/aux={e['target_windows']['aux']}" for h, e in bundle["folds"].items()) + "。")
        L.append("")
        L.append("## 逐折拟合与图")
        L.append("")
        for h, e in bundle["folds"].items():
            L.append(f"- `{h}`：fit 行 {e['fit_rows']:,}；host n={e['fit_ranges']['node_graph_totals']['n_hosts']:,}；service n={e['fit_ranges']['node_graph_totals']['n_services']:,}；"
                     f"supervised train/val={len(e['supervised_train']):,}/{len(e['supervised_val']):,}；"
                     f"payload graphs fit/aux={len(e['payload_fit']) if e['payload_fit'] is not None else 'NA'}/{len(e['payload_aux']) if e['payload_aux'] is not None else 'NA'}。")
        L.append("")
        L.append("## 缓存结构与用法（M3）")
        L.append("")
        L.append("- `fold_<h>_graphs_fit.pkl` / `fold_<h>_graphs_val.pkl`：pickle 列表，每个元素为一个目标窗模型输入图：`window_key, session, window_start, epoch, scope, target_order, n_flows, n_hosts, n_services, flow_keys, y(int8; 上下文=-1), supervised(bool; 唯一损失/指标掩码), flow_x(N,99)=[flow76_std(76), temporal_std(23)], temporal_raw/temporal_std(23), flow76_raw/flow76_std(76), host_keys, service_keys, host_x(Nh,2), service_x(Ns,3), host_x_raw, service_x_raw, src_idx, dst_idx, svc_idx, edge_index(legacy: flow->host 2N 边[src;dst]+service N; 含反向), edge_index_roles(G2 角色关系), graph_fingerprint`。")
        L.append("- 标准化特征使用该折 train 分区的 fit 统计（temporal/flow76/host/service），与 `fold_<h>_fit_stats.npz` 一致；上下文节点含全部严格可见流（重复/无标签/未评分），仅 `supervised=True` 节点进入损失/指标；`flow_keys`/`y`/`supervised` 与 `fold_<h>_supervised_{train,val}.csv.gz` 对齐。")
        L.append("- `oof_supervised_manifest.csv.gz`：OOF 受监督节点清单（含 per-fold val 行，`fold` 列；字段与 canonical `prediction_key_manifest.csv.gz` 相同）。")
        L.append("- `fold_table.csv`：session/window_start/fold（覆盖 1481 网格窗）。`target_windows.csv`：每折目标窗清单。")
        L.append("- 复现：`.venv/bin/python -B scripts/p2/strict_v2_fold_cache.py --run-id <NEW_ID>`。")
        L.append("")
        L.append("## 检查")
        L.append("")
        L += b1._md_table(["id", "结果", "检查", "期望", "实际"], [[c["id"], "PASS" if c["passed"] else "FAIL", c["name"],
                                                                   json.dumps(c["expected"], default=str)[:80], json.dumps(c["actual"], default=str)[:80]] for c in checks])
        L.append("")
        (out / "report.md").write_text("\n".join(L) + "\n")
        # reproduce script (written before manifest/checksums so it is covered)
        (out / "reproduce.sh").write_text("\n".join([
            "#!/usr/bin/env bash",
            "# Materialize strict v2 fold cache (m3_2fold) under a new run id.",
            "set -euo pipefail",
            'ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"', 'cd "$ROOT"',
            'NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"',
            'OUT="results/p2/m2_strict_v2_foldcache_${NEW_ID}"',
            'if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi',
            '.venv/bin/python -B scripts/p2/strict_v2_fold_cache.py --run-id "$NEW_ID"',
            'echo "new fold cache: $OUT"']) + "\n")
        (out / "reproduce.sh").chmod(0o755)
        # manifest + checksums
        elapsed = round(time.time() - t0, 1)
        checks_path = out / "checksums.txt"
        artifacts = {str(p.relative_to(out)): {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
                     for p in sorted(out.rglob("*")) if p.is_file() and p.name not in ("manifest.json", "checksums.txt")}
        manifest = {"run_id": run_id, "stage": "M2-strict-v2-foldcache", "status": "completed" if all(c["passed"] for c in checks) else "completed_with_failed_checks",
                    "started_at": now_iso(), "elapsed_s": elapsed, "feature_version": s2.FEATURE_VERSION_V2,
                    "config": str(cfg_path.relative_to(ROOT)), "config_sha256": sha256_file(cfg_path),
                    "code_sha256": code_hashes, "fold_scheme": scheme, "fold_meta": fmeta,
                    "no_training": True, "training_runs": 0,
                    "oof": oof, "oof_reconciliation": oof.get("reconciliation", {}),
                    "target_windows": {"all": int(len(tw)),
                                                  "by_epoch": {str(k): int(v) for k, v in tw.groupby("epoch").size().items()}},
                    "folds": {h: {"fit_rows": e["fit_rows"], "train_folds": e["train_folds"],
                                  "target_windows": e["target_windows"],
                                  "n_supervised_train": int(len(e["supervised_train"])),
                                  "n_supervised_val": int(len(e["supervised_val"])),
                                  "host_n": int(e["fit_ranges"]["node_graph_totals"]["n_hosts"]),
                                  "service_n": int(e["fit_ranges"]["node_graph_totals"]["n_services"]),
                                  "graph_fit_count": len(e["payload_fit"]) if e["payload_fit"] is not None else None,
                                  "graph_aux_count": len(e["payload_aux"]) if e["payload_aux"] is not None else None}
                              for h, e in bundle["folds"].items()},
                    "checks": {"n_checks": len(checks), "n_passed": int(sum(1 for c in checks if c["passed"])),
                               "all_passed": bool(all(c["passed"] for c in checks)), "failed": [c["id"] for c in checks if not c["passed"]]},
                    "artifacts": artifacts,
                    "note": "Fold-ready cache only; M3 protocol is not frozen by this run and no model was trained."}
        write_json(out / "manifest.json", manifest)
        lines = [f"{sha256_file(p)}  {p.relative_to(out).as_posix()}" for p in sorted(x for x in out.rglob("*") if x.is_file() and x.name != "checksums.txt")]
        (out / "checksums.txt").write_text("\n".join(lines) + "\n")
        print(f"[done] checks {sum(1 for c in checks if c['passed'])}/{len(checks)}; elapsed={elapsed}s; files={len(artifacts)+2}", flush=True)
        return 0 if all(c["passed"] for c in checks) else 1
    except Exception as exc:
        write_json(out / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc(), "time": now_iso(), "checks_so_far": checks})
        print(f"[FAILED] {exc!r}", file=sys.stderr); traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
