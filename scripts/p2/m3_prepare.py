#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M3 prepare: materialize the M3 fold cache from the frozen strict v2 fold cache.

Inputs (read-only):
  * results/p2/m2_strict_v2_foldcache_<id>/ (p2-strict v2 fold cache, no training):
      fold_table.csv, fold_<h>_graphs_{fit,val}.pkl, fold_<h>_fit_stats.npz,
      fold_<h>_summary.json, fold_<h>_supervised_{train,val}.csv.gz,
      oof_supervised_manifest.csv.gz, oof_summary.json
  * strict v2 raw observations (or --raw-cache pickle) for activity / capture batch /
    causal source-host behavior features and fold-epoch verification
  * configs/p2/m3_folds.csv (frozen M3 fold table: session, window_start, fold, batch)

Outputs under results/p2/m3_<runid>/prepared/:
  fold_<h>_prepared.pkl   {graphs_fit, graphs_val, fit_stats, hb_fit, meta}
  oof_manifest.csv.gz     canonical OOF keys/order + y/activity/batch/window
  oof_keys.csv.gz         canonical OOF keys with fold/y
  fold_supports.csv, fold_intersections.json, oof_summary.json,
  prepared_manifest.json / prepared_checksums.txt

NO model training happens here. Formal prepare is GO-gated (see m3_common.go_gate).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_features as mf  # noqa: E402
from scripts.p2 import strict_isolation as si  # noqa: E402
from scripts.p2 import strict_v2 as sv2  # noqa: E402

KEEP_GRAPH_FIELDS = [
    "window_key", "session", "window_start", "epoch", "scope", "target_order", "old_start_scored",
    "n_flows", "n_hosts", "n_services", "flow_keys", "y", "supervised",
    "flow76_std", "temporal_std", "host_keys", "service_keys", "host_x", "service_x",
    "service_x_raw", "src_idx", "dst_idx", "svc_idx", "edge_index", "graph_fingerprint",
]


def _slim_graph(g: Dict[str, Any]) -> Dict[str, Any]:
    return {k: g[k] for k in KEEP_GRAPH_FIELDS if k in g}


def light_fold_isolation(cfg: dict, obs: pd.DataFrame, grid: pd.DataFrame,
                         fold_table: pd.DataFrame, frozen: pd.DataFrame) -> Dict[str, Any]:
    """Same fold-epoch isolation as strict v2 (no stream/graph build, light)."""
    grid_fold = si.grid_with_epochs(grid, fold_table)
    obs_prep = si.apply_time_assumption(obs, "minute_start")
    obs_flags = si.assign_epochs(obs_prep, grid_fold, cfg)
    os_scored, scoring_report = si.mark_scored(obs_flags, frozen)
    scored = os_scored["scored"].to_numpy(dtype=bool)
    keep = os_scored["strict_keep"].to_numpy(dtype=bool)
    return {"grid_fold": grid_fold, "obs_scored": os_scored, "scored": scored, "strict_keep": keep,
            "scoring_report": scoring_report}


def canonical_oof_manifest(man: pd.DataFrame, obs_scored: pd.DataFrame,
                           activity_vocab: List[str], batch_vocab: List[str],
                           fold_table_full: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Add oof_order, activity, capture_batch and node/window fields to OOF manifest."""
    d = man.copy()
    d["session"] = d["session"].astype(str)
    d["record"] = d["record"].astype(np.int64)
    d["y"] = d["y"].astype(np.int64)
    d["fold"] = d["fold"].astype(str)
    # lookups from obs
    key_index = mf.build_obs_key_index(obs_scored)
    obs = obs_scored.reset_index(drop=True)
    sess = obs["session"].astype(str).to_numpy()
    rec = obs["record"].to_numpy(dtype=np.int64)
    # activity/batch names from obs-scored attached arrays (recomputed cheaply)
    ft = fold_table_full if fold_table_full is not None else _fold_table_with_batch
    if ft is None:
        raise ValueError("canonical_oof_manifest requires fold_table_full")
    ab = mf.assign_activity_and_batch(obs_scored, ft)
    pos = np.array([key_index[(s, int(r))] for s, r in zip(d["session"], d["record"])], dtype=np.int64)
    d["obs_index"] = pos
    d["activity_code"] = ab["activity_code"][pos]
    d["batch_code"] = ab["batch_code"][pos]
    d["activity"] = [activity_vocab[int(c)] for c in ab["activity_code"][pos]]
    d["capture_batch"] = [batch_vocab[int(c)] if int(c) >= 0 else "" for c in ab["batch_code"][pos]]
    # canonical order: session order then record
    so = {s: i for i, s in enumerate(mc.SESSION_ORDER)}
    d["_so"] = d["session"].map(so).fillna(99).astype(int)
    d = d.sort_values(["_so", "record"], kind="stable").drop(columns=["_so"]).reset_index(drop=True)
    d["oof_order"] = np.arange(len(d), dtype=np.int64)
    return d


_fold_table_with_batch: Optional[pd.DataFrame] = None  # set by prepare_run for helper reuse


def load_fold_cache(fold_cache_dir: Path) -> Dict[str, Any]:
    d = Path(fold_cache_dir)
    if not d.exists():
        raise FileNotFoundError(f"fold cache dir not found: {d}")
    out: Dict[str, Any] = {"dir": str(d)}
    ft_path = d / "fold_table.csv"
    out["fold_table"] = pd.read_csv(ft_path, parse_dates=["window_start"])
    out["oof_summary"] = json.loads((d / "oof_summary.json").read_text(encoding="utf-8")) if (d / "oof_summary.json").exists() else {}
    man_path = d / "oof_supervised_manifest.csv.gz"
    out["oof_manifest"] = pd.read_csv(man_path) if man_path.exists() else pd.DataFrame()
    out["folds"] = {}
    for h in mc.FOLDS:
        e: Dict[str, Any] = {"heldout_fold": h}
        for scope in ("fit", "val"):
            p = d / f"fold_{h}_graphs_{scope}.pkl"
            if not p.exists():
                raise FileNotFoundError(f"missing fold cache payload: {p}")
            with open(p, "rb") as f:
                e[f"graphs_{scope}"] = pickle.load(f)
        sp = d / f"fold_{h}_summary.json"
        e["summary"] = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        fsp = d / f"fold_{h}_fit_stats.npz"
        if fsp.exists():
            z = np.load(fsp, allow_pickle=True)
            e["fit_stats"] = {k: z[k] for k in z.files}
        else:
            e["fit_stats"] = {}
        for nm in ("train", "val"):
            pp = d / f"fold_{h}_supervised_{nm}.csv.gz"
            e[f"supervised_{nm}"] = pd.read_csv(pp) if pp.exists() else pd.DataFrame()
        out["folds"][h] = e
    # optional manifest for source hashes
    mp = d / "manifest.json"
    out["manifest"] = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    return out


def prepare_fold_cache_data(fold_cache: Dict[str, Any], cfg: dict, raw: dict,
                            grid: pd.DataFrame, fold_table_full: pd.DataFrame,
                            frozen: pd.DataFrame, manifest_df: pd.DataFrame) -> Dict[str, Any]:
    """Build prepared per-fold payloads and OOF manifest from fold cache + raw metadata."""
    global _fold_table_with_batch
    t0 = time.time()
    _fold_table_with_batch = fold_table_full
    obs = raw["observations"].reset_index(drop=True)
    light = light_fold_isolation(cfg, obs, grid, fold_table_full, frozen)
    obs_scored = light["obs_scored"]
    scored = light["scored"]; keep = light["strict_keep"]
    grid_fold = light["grid_fold"]
    folds_arr = obs_scored["split_start"].astype(str).to_numpy()
    oof_mask = scored & keep
    oof_keys = set(zip(obs_scored.loc[oof_mask, "session"].astype(str),
                       obs_scored.loc[oof_mask, "record"].astype(np.int64)))
    # activity / batch / host behavior on all observations
    ab = mf.assign_activity_and_batch(obs_scored, fold_table_full)
    activity_vocab = ab["activity_vocab"]; batch_vocab = ab["batch_vocab"]
    key_index = mf.build_obs_key_index(obs_scored)
    hb_raw, hb_meta = mf.compute_host_behavior_features(obs_scored, grid_fold, timeout_min=int(cfg["reset"]["on_gap_gt_min"]))
    print(f"[prepare] hb computed nonzero_rows={hb_meta['nonzero_rows']} resets={hb_meta['n_resets']} "
          f"elapsed={round(time.time()-t0,1)}s", flush=True)
    # canonical OOF manifest from fold cache
    man = fold_cache["oof_manifest"].copy()
    if man.empty:
        raise RuntimeError("fold cache oof manifest is empty")
    man["session"] = man["session"].astype(str); man["record"] = man["record"].astype(np.int64)
    man["y"] = man["y"].astype(np.int64); man["fold"] = man["fold"].astype(str)
    man_keys = set(zip(man["session"], man["record"]))
    if len(man) != len(man_keys):
        raise RuntimeError("fold cache OOF manifest has duplicate keys")
    if man_keys != oof_keys:
        raise RuntimeError(f"fold cache OOF keys ({len(man_keys)}) != light v2 fold OOF ({len(oof_keys)}); "
                           f"missing={len(oof_keys-man_keys)} extra={len(man_keys-oof_keys)}")
    # verify all OOF keys are scored & strict_keep and fold matches
    oof_pos = np.array([key_index[(s, int(r))] for s, r in zip(man["session"], man["record"])], dtype=np.int64)
    if not oof_mask[oof_pos].all():
        raise RuntimeError("OOF manifest contains non-scored/non-kept keys")
    y_obs = obs_scored["y"].to_numpy(dtype=np.int64)
    if int((y_obs[oof_pos] != man["y"].to_numpy()).sum()):
        raise RuntimeError("OOF manifest y disagrees with observations")
    # OOF manifest sorted canonically
    man = canonical_oof_manifest(man, obs_scored, activity_vocab, batch_vocab, fold_table_full)
    # verify activity/batch for OOF
    if (man["activity_code"] < 0).any() or (man["capture_batch"] == "").any():
        raise RuntimeError("OOF keys without activity or capture batch")
    # fold supports
    oof_by_fold = {}
    for f in mc.FOLDS:
        m = man["fold"].to_numpy() == f
        oof_by_fold[f] = {
            "n": int(m.sum()),
            "supports": {c: int(((man["y"].to_numpy() == i) & m).sum()) for i, c in enumerate(mc.CLASSES)},
            "missing_classes": [c for i, c in enumerate(mc.CLASSES) if int(((man["y"].to_numpy() == i) & m).sum()) == 0],
        }
    # prepare per fold
    prepared_folds: Dict[str, Any] = {}
    for h in mc.FOLDS:
        e = fold_cache["folds"][h]
        train_folds = [f for f in mc.FOLDS if f != h]
        # host behavior fit on training fold supervised rows only
        fit_mask = scored & keep & np.isin(folds_arr, train_folds)
        hb_fit = mf.fit_host_behavior(hb_raw, fit_mask)
        hb_std = mf.transform_host_behavior(hb_raw, hb_fit)
        # Normalize context labels to -1: strict v2 payloads keep raw y for context
        # nodes (unscored/unlabeled rows), but M3 supervision is ONLY the supervised
        # mask. Context labels are never used; make that explicit in the prepared cache.
        def _norm_context_y(g):
            g2 = _slim_graph(g)
            sup = np.asarray(g2["supervised"], dtype=bool)
            y = np.asarray(g2["y"], dtype=np.int64).copy()
            n_labeled_context = int(((~sup) & (y >= 0)).sum())
            y[~sup] = -1
            g2["y"] = y.astype(np.int8)
            return g2, n_labeled_context
        fit_norm = [_norm_context_y(g) for g in e["graphs_fit"]]
        val_norm = [_norm_context_y(g) for g in e["graphs_val"]]
        n_labeled_ctx_fit = int(sum(n for _, n in fit_norm))
        n_labeled_ctx_val = int(sum(n for _, n in val_norm))
        graphs_fit = mf.attach_graph_metadata([g for g, _ in fit_norm],
                                              obs_scored, key_index, ab["activity_code"], ab["batch_code"],
                                              hb_raw=hb_raw, hb_std=hb_std)
        graphs_val = mf.attach_graph_metadata([g for g, _ in val_norm],
                                              obs_scored, key_index, ab["activity_code"], ab["batch_code"],
                                              hb_raw=hb_raw, hb_std=hb_std)
        # ---- structural verification against fold cache supervised manifests
        sup_fit = e["supervised_train"]; sup_val = e["supervised_val"]
        def _keys(df):
            return set(zip(df["session"].astype(str), df["record"].astype(np.int64))) if len(df) else set()
        def _graph_sup(graphs, which):
            keys = []
            ys = []
            bad_ctx = 0
            for g in graphs:
                sup = np.asarray(g["supervised"], dtype=bool)
                y = np.asarray(g["y"], dtype=np.int64)
                if (y[~sup] != -1).any():
                    bad_ctx += 1
                for (s, r), yy in zip([g["flow_keys"][i] for i in np.flatnonzero(sup)], y[sup].tolist()):
                    keys.append((str(s), int(r))); ys.append(int(yy))
            return keys, ys, bad_ctx
        fit_keys, fit_ys, bad_ctx_fit = _graph_sup(graphs_fit, "fit")
        val_keys, val_ys, bad_ctx_val = _graph_sup(graphs_val, "val")
        exp_train = _keys(sup_fit); exp_val = _keys(sup_val)
        if set(fit_keys) != exp_train or set(val_keys) != exp_val:
            raise RuntimeError(f"fold {h}: graph supervised keys != fold cache supervised manifests "
                               f"(fit {len(set(fit_keys))}/{len(exp_train)}, val {len(set(val_keys))}/{len(exp_val)})")
        if len(fit_keys) != len(set(fit_keys)) or len(val_keys) != len(set(val_keys)):
            raise RuntimeError(f"fold {h}: duplicate supervised nodes across graphs")
        # (context y normalized to -1 above; original labeled-context count recorded)
        # y agreement
        def _y_map(df):
            return {(str(s), int(r)): int(y) for s, r, y in
                    zip(df["session"].astype(str), df["record"].astype(np.int64), df["y"].astype(np.int64))} if len(df) else {}
        ym_fit = _y_map(sup_fit); ym_val = _y_map(sup_val)
        if any(ym_fit[k] != int(y) for k, y in zip(fit_keys, fit_ys)):
            raise RuntimeError(f"fold {h}: train y mismatch")
        if any(ym_val[k] != int(y) for k, y in zip(val_keys, val_ys)):
            raise RuntimeError(f"fold {h}: val y mismatch")
        # partition/fold/avail checks from obs
        for graphs, expected_folds, which in ((graphs_fit, train_folds, "train"), (graphs_val, [h], "val")):
            for g in graphs:
                pos = g["obs_index"]
                sup = np.asarray(g["supervised"], dtype=bool)
                if not (np.isin(obs_scored["split_start"].astype(str).to_numpy()[pos[sup]], expected_folds)).all():
                    raise RuntimeError(f"fold {h}: {which} supervised node in wrong fold")
                if not (pd.to_datetime(obs_scored["avail_window"]).to_numpy()[pos] == pd.Timestamp(g["window_start"])).all():
                    raise RuntimeError(f"fold {h}: graph node avail_window != target window")
        # batch partition check for val keys
        val_batches = set(mc.FOLD_VAL_BATCHES[h])
        val_man = man[man["fold"] == h]
        if not set(val_man["capture_batch"]).issubset(val_batches):
            raise RuntimeError(f"fold {h}: val capture batches outside fold: {sorted(set(val_man['capture_batch']) - val_batches)}")
        # target windows / graphs count
        n_fit = len(graphs_fit); n_val = len(graphs_val)
        # host/service overlap between train and val
        fit_hosts = set(x for g in graphs_fit for x in map(str, g["host_keys"]))
        val_hosts = set(x for g in graphs_val for x in map(str, g["host_keys"]))
        fit_svcs = set(x for g in graphs_fit for x in map(str, g["service_keys"]))
        val_svcs = set(x for g in graphs_val for x in map(str, g["service_keys"]))
        meta = {
            "heldout_fold": h, "train_folds": train_folds,
            "n_fit_graphs": n_fit, "n_val_graphs": n_val,
            "n_supervised_train": int(len(fit_keys)), "n_supervised_val": int(len(val_keys)),
            "n_context_train": int(sum(len(g["y"]) - int(np.asarray(g["supervised"]).sum()) for g in graphs_fit)),
            "n_context_val": int(sum(len(g["y"]) - int(np.asarray(g["supervised"]).sum()) for g in graphs_val)),
            "n_context_labeled_raw_train": n_labeled_ctx_fit,
            "n_context_labeled_raw_val": n_labeled_ctx_val,
            "context_label_policy": "context nodes carry raw labels in strict v2 payloads but are excluded by supervised mask; prepared cache sets context y=-1 for safety; only supervised nodes enter loss/metrics/denominators",
            "hb_fit": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in hb_fit.items()},
            "fit_rows_scored": int(((scored & keep) & np.isin(folds_arr, train_folds)).sum()),
            "fold_cache_summary": e.get("summary", {}),
            "supervision": e.get("summary", {}).get("supervision", {}),
            "overlap": {
                "sessions_shared": sorted(set(str(g["session"]) for g in graphs_fit) & set(str(g["session"]) for g in graphs_val)),
                "n_hosts_train": len(fit_hosts), "n_hosts_val": len(val_hosts),
                "n_hosts_shared": len(fit_hosts & val_hosts),
                "n_services_train": len(fit_svcs), "n_services_val": len(val_svcs),
                "n_services_shared": len(fit_svcs & val_svcs),
                "val_windows": sorted(f"{g['session']}|{g['window_start']}" for g in graphs_val),
                "train_windows": sorted(f"{g['session']}|{g['window_start']}" for g in graphs_fit),
                "n_windows_shared": len(set((g["session"], str(g["window_start"])) for g in graphs_fit) &
                                       set((g["session"], str(g["window_start"])) for g in graphs_val)),
            },
        }
        prepared_folds[h] = {
            "fold": h, "train_folds": train_folds,
            "graphs_fit": graphs_fit, "graphs_val": graphs_val,
            "fit_stats": e.get("fit_stats", {}), "hb_fit": hb_fit, "meta": meta,
        }
        print(f"[prepare] fold={h} fit_graphs={n_fit} val_graphs={n_val} sup_train={len(fit_keys)} sup_val={len(val_keys)} "
              f"hosts_shared={meta['overlap']['n_hosts_shared']} svcs_shared={meta['overlap']['n_services_shared']}",
              flush=True)
    # fold cache oof_summary reconciliation (report exact)
    oof_summary = dict(fold_cache.get("oof_summary", {}))
    oof_summary.update({
        "m3_source": "strict v2 fold cache (fold epochs); scored & strict_keep under m3_2fold",
        "n_oof": int(len(man)),
        "n_oof_unique": int(man[["session", "record"]].drop_duplicates().shape[0]),
        "by_fold": {f: oof_by_fold[f]["n"] for f in mc.FOLDS},
        "class_supports": {c: int((man["y"].to_numpy() == i).sum()) for i, c in enumerate(mc.CLASSES)},
        "by_fold_supports": {f: oof_by_fold[f]["supports"] for f in mc.FOLDS},
        "lost_vs_frozen_scored": int(fold_cache.get("oof_summary", {}).get("n_frozen_scored_lost", -1)),
        "v1_strict_comparison": fold_cache.get("oof_summary", {}).get("reconciliation", {}),
    })
    return {
        "prepared_folds": prepared_folds,
        "oof_manifest": man,
        "oof_by_fold": oof_by_fold,
        "oof_summary": oof_summary,
        "activity_vocab": activity_vocab,
        "batch_vocab": batch_vocab,
        "host_behavior_meta": hb_meta,
        "light_isolation": {
            "scored_rows_after_fold_isolation": int(scored.sum()),
            "oof_n": int(oof_mask.sum()),
            "lost_vs_frozen_scored": int((obs_scored["frozen_scored"].astype(bool).to_numpy() & ~oof_mask).sum()),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }


def _write_checksums(out: Path, extra_exclude: Tuple[str, ...] = ()) -> None:
    import hashlib

    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("prepared_checksums.txt", "checksums.txt") and p.name not in extra_exclude:
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}")
    (out / "prepared_checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prepare M3 fold cache from frozen strict v2 fold cache (no training)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--fold-cache-dir", required=True)
    ap.add_argument("--config-v2", default=str(ROOT / mc.STRICT_V2_CONFIG))
    ap.add_argument("--raw-cache", default=None, help="pickle raw_observations dict for a fast load")
    ap.add_argument("--go", action="store_true", help="explicit GO for formal prepare (also M3_GO=1)")
    ap.add_argument("--skip-go-gate", action="store_true", help="internal dev/testing only; refuses unless M3_DEV_ALLOW=1")
    args = ap.parse_args(argv)
    proto = mc.load_protocol()
    # Preparation is non-training: allowed once the frozen v2 code/caches are
    # recorded (protocol status ready_for_GO_pending_audit or frozen). Formal
    # training remains blocked by m3_common.go_gate until audit PASS + lead GO.
    gate = mc.prepare_gate(proto)
    if args.skip_go_gate:
        if __import__("os").environ.get("M3_DEV_ALLOW") != "1":
            print("REFUSE: --skip-go-gate requires M3_DEV_ALLOW=1", file=sys.stderr)
            return 2
        gate = {"allowed": True, "reasons": ["dev override"], "go": True}
    if not gate["allowed"]:
        print("REFUSE: M3 prepare requires frozen v2 code/cache hashes in protocol strict_v2_freeze; reasons: "
              + "; ".join(gate["reasons"]), file=sys.stderr)
        return 3
    run_id = str(args.run_id).replace("/", "_")
    out = ROOT / "results/p2" / f"m3_{run_id}"
    if out.exists():
        print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
        return 2
    fold_cache_dir = Path(args.fold_cache_dir)
    if not fold_cache_dir.is_absolute():
        fold_cache_dir = ROOT / fold_cache_dir
    if not (fold_cache_dir / "manifest.json").exists():
        print(f"REFUSE: fold cache dir missing or incomplete (no manifest.json): {fold_cache_dir}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    prep = out / "prepared"; prep.mkdir()
    t0 = time.time()
    cfg = sv2.load_config(args.config_v2)
    fold_cache = load_fold_cache(fold_cache_dir)
    # verify frozen hashes recorded in protocol against the fold-cache manifest
    fg = mc.prepare_gate(proto, freeze_manifest=fold_cache.get("manifest", {}))
    if not fg["allowed"]:
        raise RuntimeError("fold-cache manifest vs protocol strict_v2_freeze mismatch: " + "; ".join(fg["reasons"]))
    if args.raw_cache and Path(args.raw_cache).exists():
        with open(args.raw_cache, "rb") as f:
            raw = pickle.load(f)
    else:
        from scripts.p2.raw_observations import load_raw_observations
        raw = load_raw_observations(cfg)
    obs = raw["observations"].reset_index(drop=True)
    manifest_df = si._load_manifest(cfg)
    frozen = si.load_frozen_scoring(cfg)
    grid = si.build_strict_grid(obs, manifest_df, cfg)
    # M3 fold table with batch column
    ft_full = pd.read_csv(ROOT / mc.FOLDS_PATH, parse_dates=["window_start"])
    ft_full["batch"] = ft_full["batch"].fillna("").astype(str)
    ft_v2 = fold_cache["fold_table"][["session", "window_start", "fold"]].copy()
    ft_v2["session"] = ft_v2["session"].astype(str)
    ft_v2["window_start"] = pd.to_datetime(ft_v2["window_start"])
    chk = ft_full[["session", "window_start", "fold"]].merge(ft_v2, on=["session", "window_start"],
                                                             suffixes=("_m3", "_cache"), how="outer", indicator=True)
    if not ((chk["_merge"] == "both").all() and (chk["fold_m3"].astype(str) == chk["fold_cache"].astype(str)).all()):
        raise RuntimeError("M3 fold table does not match strict v2 fold cache fold_table")
    res = prepare_fold_cache_data(fold_cache, cfg, raw, grid, ft_full, frozen, manifest_df)
    # verify frozen OOF expectations from protocol (data-derived assertions; stop before writing if mismatch)
    exp = proto.get("runtime_expectations", {})
    if exp:
        got_oof = res["oof_summary"]
        checks = {
            "oof_n": (int(exp["oof_supervised_keys"]), int(got_oof["n_oof"])),
            "fold_a_val": (int(exp["oof_by_fold"]["fold_a"]), int(got_oof["by_fold"]["fold_a"])),
            "fold_b_val": (int(exp["oof_by_fold"]["fold_b"]), int(got_oof["by_fold"]["fold_b"])),
        }
        for c in mc.CLASSES:
            checks[f"support_{c}"] = (int(exp["oof_class_supports"][c]), int(got_oof["class_supports"][c]))
        for h in mc.FOLDS:
            got_n = int(res["prepared_folds"][h]["meta"]["n_val_graphs"])
            key = "target_windows_fold_a" if h == "fold_a" else "target_windows_fold_b"
            checks[f"n_val_graphs_{h}"] = (int(exp[key]), got_n)
        bad = {k: v for k, v in checks.items() if v[0] != v[1]}
        if bad:
            raise RuntimeError(f"prepared OOF/expectations mismatch vs protocol runtime_expectations: {bad}")
        print(f"[prepare] OOF/expectation assertions passed ({len(checks)} checks)", flush=True)
    # save
    for h, pf in res["prepared_folds"].items():
        with open(prep / f"fold_{h}_prepared.pkl", "wb") as f:
            pickle.dump(pf, f, protocol=4)
        mc.write_json(prep / f"fold_{h}_meta.json", {k: v for k, v in pf.items() if k not in ("graphs_fit", "graphs_val", "fit_stats")})
    man = res["oof_manifest"]
    # keep compact canonical OOF manifest
    cols = ["oof_order", "session", "record", "fold", "y", "activity", "capture_batch",
            "avail_window", "window_key", "target_order", "node_index", "n_window_nodes",
            "n_window_supervised", "graph_fingerprint"]
    man_out = man[[c for c in cols if c in man.columns]].copy()
    man_out.to_csv(prep / "oof_manifest.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    man_out[["oof_order", "session", "record", "fold", "y", "activity", "capture_batch"]].to_csv(
        prep / "oof_keys.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    rows = []
    for f in mc.FOLDS:
        for split in ("val", "train"):
            src = res["oof_by_fold"][f] if split == "val" else res["oof_by_fold"][("fold_b" if f == "fold_a" else "fold_a")]
            for c in mc.CLASSES:
                rows.append({"fold": f, "split": split, "class": c, "support": src["supports"][c]})
    pd.DataFrame(rows).to_csv(prep / "fold_supports.csv", index=False)
    intersections = {h: pf["meta"]["overlap"] for h, pf in res["prepared_folds"].items()}
    mc.write_json(prep / "fold_intersections.json", intersections)
    mc.write_json(prep / "oof_summary.json", res["oof_summary"])
    mc.write_json(prep / "host_behavior_meta.json", res["host_behavior_meta"])
    mc.write_json(prep / "prepared_manifest.json", {
        "run_id": run_id, "stage": "m3_prepare_no_training", "created_at": mc.now_iso(),
        "elapsed_s": res["elapsed_s"],
        "strict_v2": {
            "config": mc.relpath(ROOT / args.config_v2),
            "config_sha256": mc.sha256_file(ROOT / args.config_v2),
            "strict_v2_sha256": mc.sha256_file(ROOT / "scripts/p2/strict_v2.py"),
            "fold_cache_dir": mc.relpath(fold_cache_dir),
            "fold_cache_manifest_sha256": mc.sha256_file(fold_cache_dir / "manifest.json") if (fold_cache_dir / "manifest.json").exists() else None,
            "fold_cache_checksums_sha256": mc.sha256_file(fold_cache_dir / "checksums.txt") if (fold_cache_dir / "checksums.txt").exists() else None,
        },
        "m3_code_sha256": {
            "m3_prepare.py": mc.sha256_file(__file__),
            "m3_features.py": mc.sha256_file(ROOT / "scripts/p2/m3_features.py"),
            "m3_common.py": mc.sha256_file(ROOT / "scripts/p2/m3_common.py"),
            "m3_metrics.py": mc.sha256_file(ROOT / "scripts/p2/m3_metrics.py"),
            "m3_folds.py": mc.sha256_file(ROOT / "scripts/p2/m3_folds.py"),
            "m3_folds_csv": mc.sha256_file(ROOT / mc.FOLDS_PATH),
        },
        "protocol_sha256": mc.protocol_sha256(),
        "oof": {k: res["oof_summary"][k] for k in ("n_oof", "by_fold", "class_supports", "lost_vs_frozen_scored") if k in res["oof_summary"]},
        "activity_vocab": res["activity_vocab"], "batch_vocab": res["batch_vocab"],
        "host_behavior": {k: res["host_behavior_meta"][k] for k in ("features", "reset_policy", "read_before_update", "labels_used", "nonzero_rows", "n_resets")},
        "light_isolation": res["light_isolation"],
        "prepared_folds": {h: {k: v for k, v in pf["meta"].items() if k in
                              ("heldout_fold", "train_folds", "n_fit_graphs", "n_val_graphs",
                               "n_supervised_train", "n_supervised_val", "n_context_train", "n_context_val",
                               "n_context_labeled_raw_train", "n_context_labeled_raw_val")}
                           for h, pf in res["prepared_folds"].items()},
        "note": "No model training; OOF canonical manifest and per-fold prepared graphs; prepared checksums cover this directory.",
    })
    _write_checksums(prep)
    mc.write_json(out / "protocol_snapshot.json", {"protocol_path": mc.relpath(mc.PROTOCOL_PATH),
                                                   "protocol_sha256": mc.protocol_sha256(),
                                                   "protocol": proto})
    print(f"[prepare] wrote {mc.relpath(prep)} elapsed={round(time.time()-t0,1)}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
