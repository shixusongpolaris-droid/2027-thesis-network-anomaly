#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M3 fold table builder and light OOF/support probe (no model training).

Produces:
  configs/p2/m3_folds.csv                      [session, window_start, fold, batch]
  results/p2/m3_folds_<runid>/fold_table.csv  same frozen table
  results/p2/m3_folds_<runid>/fold_supports.csv
  results/p2/m3_folds_<runid>/fold_summary.json
  results/p2/m3_folds_<runid>/manifest.json / checksums.txt

The fold allocation is the pre-registered 2-fold batch-grouped design:
  fold_a val = cb01, cb03, cb05, cb07, cb09, cb11
  fold_b val = cb02, cb04, cb06, cb08, cb10, cb12
It is derived from strict_v2.m3_2fold_table (read-only) and the M1 batch table.
The light probe applies strict_v2 isolation on fold epochs and reports OOF keys/
supports and target windows; it does NOT build target graphs and does NOT train.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import strict_isolation as si  # noqa: E402


def capture_batch_windows(cfg: dict, grid: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Map each grid window inside an M1 capture batch range to its batch id."""
    cv = pd.read_csv(ROOT / mc.M1_CV_BATCHES)
    cutoff = int(cfg["clock"]["shift_cutoff_hour"])
    shift = int(cfg["clock"]["shift_hours"])
    rows = []
    meta: Dict[str, Any] = {}
    assigned = {}
    for _, row in cv.iterrows():
        batch = str(row["heldout_batch"])
        short = si.M1_FOLD_FILE_TO_SHORT[str(row["file"])]
        a = pd.Timestamp(row["raw_start"])
        b = pd.Timestamp(row["raw_end"])
        if a.hour < cutoff:
            a = a + pd.Timedelta(hours=shift)
        if b.hour < cutoff:
            b = b + pd.Timedelta(hours=shift)
        g = grid[grid["session"] == short]
        in_range = (g["window_start"] >= a) & (g["window_start"] <= b)
        old_scored_in = int((in_range & g["scored"]).sum())
        if old_scored_in != int(row["windows"]):
            raise ValueError(f"{batch}: old scored windows in range {old_scored_in} != M1 table {row['windows']}")
        sub = g.loc[in_range, ["session", "window_start"]].copy()
        for w in sub["window_start"]:
            key = (short, pd.Timestamp(w))
            if key in assigned and assigned[key] != batch:
                raise ValueError(f"window {key} assigned to two batches {assigned[key]} and {batch}")
            assigned[key] = batch
        sub["batch"] = batch
        rows.append(sub)
        meta[batch] = {
            "heldout_batch": batch, "file_label": str(row["file"]), "session": short,
            "corrected_start": str(a), "corrected_end": str(b),
            "old_scored_windows": int(row["windows"]),
            "old_val_flows": int(row["val_flows"]),
            "val_class_supports_old": {
                c: int(row[f"val_{c}_flows"]) for c in mc.CLASSES
            },
        }
    bmap = pd.concat(rows, ignore_index=True)
    if bmap.duplicated(["session", "window_start"]).any():
        raise ValueError("duplicate (session, window_start) in capture batch map")
    # all 284 old scored windows must be covered exactly once
    old_scored = grid[grid["scored"].astype(bool)][["session", "window_start"]]
    m = old_scored.merge(bmap, on=["session", "window_start"], how="left", indicator=True)
    if (m["_merge"] != "both").any():
        miss = m.loc[m["_merge"] != "both", ["session", "window_start"]].head(5).to_dict("records")
        raise ValueError(f"old scored windows without capture batch: {miss}")
    if set(meta) != set(mc.ALL_BATCHES):
        raise ValueError(f"batch ids mismatch: {sorted(meta)}")
    # per-fold old supports (pre-isolation) must contain all 5 classes
    for fold, batches in mc.FOLD_VAL_BATCHES.items():
        sup = {c: sum(meta[b]["val_class_supports_old"][c] for b in batches) for c in mc.CLASSES}
        if any(v <= 0 for v in sup.values()):
            raise ValueError(f"{fold}: old val batches missing class: {sup}")
        meta.setdefault("_fold_old_supports", {})[fold] = sup
    return bmap, meta


def make_fold_table(cfg: dict, grid: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    from scripts.p2 import strict_v2 as sv2

    ftab, fmeta = sv2.m3_2fold_table(cfg, grid)
    ftab = ftab[["session", "window_start", "fold"]].copy()
    ftab["window_start"] = pd.to_datetime(ftab["window_start"])
    bmap, bmeta = capture_batch_windows(cfg, grid)
    bmap["window_start"] = pd.to_datetime(bmap["window_start"])
    full = ftab.merge(bmap, on=["session", "window_start"], how="left", validate="one_to_one")
    full["batch"] = full["batch"].fillna("").astype(str)
    # verify fold of every batch window equals pre-registered batch fold
    bfold = {}
    for fold, batches in mc.FOLD_VAL_BATCHES.items():
        for b in batches:
            bfold[b] = fold
    mb = full[full["batch"] != ""]
    bad = mb[mb["fold"].astype(str) != mb["batch"].map(bfold)]
    if len(bad):
        raise ValueError(f"batch fold mismatch rows={len(bad)}")
    # verify coverage and disjointness
    if len(full) != len(grid) or set(zip(full["session"], full["window_start"])) != set(zip(grid["session"], grid["window_start"])):
        raise ValueError("fold table does not cover grid exactly")
    if set(full["fold"].astype(str)) != set(mc.FOLDS):
        raise ValueError(f"unexpected folds {sorted(full['fold'].unique())}")
    for fold, vals in mc.FOLD_VAL_BATCHES.items():
        got = sorted(full.loc[full["fold"] == fold, "batch"].replace("", np.nan).dropna().unique().tolist())
        if got != sorted(vals):
            raise ValueError(f"{fold} batches {got} != pre-registered {sorted(vals)}")
    # both folds hold all 5 classes in old batch supports; sessions shared
    shared_sessions = sorted(set(full.loc[full["fold"] == "fold_a", "session"]) &
                             set(full.loc[full["fold"] == "fold_b", "session"]))
    meta = {
        "scheme": "m3_2fold_batch_grouped",
        "description": "2-fold batch-grouped development CV; odd capture batches = fold_a val, even = fold_b val; target-window fold = forward-filled M1 batch fold of the avail window.",
        "fold_val_batches": mc.FOLD_VAL_BATCHES,
        "fold_train_batches": mc.FOLD_TRAIN_BATCHES,
        "windows_by_fold_and_session": {
            f"{s}|{f}": int(n) for (s, f), n in full.groupby(["session", "fold"]).size().items()
        },
        "windows_by_fold": {str(k): int(v) for k, v in full["fold"].value_counts().items()},
        "batches": {k: v for k, v in bmeta.items() if not k.startswith("_")},
        "old_supports_by_fold_pre_isolation": bmeta.get("_fold_old_supports", {}),
        "sessions_shared": shared_sessions,
        "sessions_disjoint": not shared_sessions,
        "m1_fold_table_summary": fmeta.get("m1_fold_table_summary", {}),
        "note": "Only 2 folds; sessions/hosts/services remain shared; not independent replicates. Target windows and fold isolation are computed by strict v2 at prepare.",
    }
    return full, meta


def light_oof_summary(cfg: dict, raw: dict, fold_table: pd.DataFrame,
                      grid: Optional[pd.DataFrame] = None,
                      manifest: Optional[pd.DataFrame] = None,
                      frozen: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Light v2 fold-isolation probe: OOF keys/supports and target windows only."""
    from scripts.p2 import strict_v2 as sv2

    obs = raw["observations"].reset_index(drop=True)
    if manifest is None:
        manifest = si._load_manifest(cfg)
    if grid is None:
        grid = si.build_strict_grid(obs, manifest, cfg)
    if frozen is None:
        frozen = si.load_frozen_scoring(cfg)
    grid_fold = si.grid_with_epochs(grid, fold_table)
    obs_prep = si.apply_time_assumption(obs, "minute_start")
    obs_flags = si.assign_epochs(obs_prep, grid_fold, cfg)
    os_scored, scoring_report = si.mark_scored(obs_flags, frozen)
    scored = os_scored["scored"].to_numpy(dtype=bool)
    keep = os_scored["strict_keep"].to_numpy(dtype=bool)
    oof = scored & keep
    folds = os_scored["split_start"].astype(str).to_numpy()
    y = os_scored["y"].to_numpy(dtype=np.int64)
    oof_keys = set(zip(os_scored.loc[oof, "session"].astype(str), os_scored.loc[oof, "record"].astype(np.int64)))
    supports_oof = {c: int(((y == i) & oof).sum()) for i, c in enumerate(mc.CLASSES)}
    by_fold = {}
    for f in mc.FOLDS:
        m = oof & (folds == f)
        by_fold[f] = {
            "n": int(m.sum()),
            "supports": {c: int(((y == i) & m).sum()) for i, c in enumerate(mc.CLASSES)},
            "missing_classes": [c for i, c in enumerate(mc.CLASSES) if int(((y == i) & m).sum()) == 0],
        }
    # train partition supports = other fold
    train_by_fold = {f: by_fold[("fold_b" if f == "fold_a" else "fold_a")] for f in mc.FOLDS}
    lost = os_scored[os_scored["frozen_scored"].astype(bool).to_numpy() & ~(scored & keep)]
    lost_by_reason = {str(k): int(v) for k, v in lost["exclusion_reason"].value_counts().items()}
    lost_by_fold = {str(k): int(v) for k, v in lost["split_start"].astype(str).value_counts().items()}
    lost_supports = {c: int((lost["y"].to_numpy() == i).sum()) for i, c in enumerate(mc.CLASSES)}
    # v1 fixed-3-split strict scored keys (703,736) comparison
    v1_path = ROOT / "results/p2/m2_strict_20261230_1127/strict_scored_keys.csv.gz"
    v1_info: Dict[str, Any] = {"path": mc.relpath(v1_path), "available": v1_path.exists()}
    if v1_path.exists():
        k = pd.read_csv(v1_path, usecols=["session", "record"])
        v1 = set(zip(k["session"].astype(str), k["record"].astype(np.int64)))
        inter = v1 & oof_keys
        v1_lost = v1 - oof_keys
        extra = oof_keys - v1
        mask_lost = np.array([(s, r) in v1_lost for s, r in
                              zip(os_scored["session"].astype(str), os_scored["record"].astype(np.int64))])
        trans = os_scored.loc[mask_lost, ["split_start", "split_avail"]].astype(str).value_counts().to_dict()
        v1_info.update({
            "n_v1_strict_keys": int(len(v1)),
            "intersection_with_oof": int(len(inter)),
            "v1_lost_in_fold_oof": int(len(v1_lost)),
            "v1_lost_supports": {c: int((os_scored.loc[mask_lost, "y"].to_numpy() == i).sum())
                                 for i, c in enumerate(mc.CLASSES)},
            "v1_lost_transitions_start_to_avail": {f"{k1}->{k2}": int(v) for (k1, k2), v in trans.items()},
            "oof_extra_vs_v1": int(len(extra)),
            "note": "v1_lost are old canonical strict keys excluded by fold-boundary isolation; oof_extra are old frozen-scored keys cross-split under fixed 3-split but intra-fold under the M3 2-fold assignment (re-admitted by v2 per-fold scoring).",
        })
    targets = sv2.derive_target_windows(os_scored, oof, grid_fold)
    tw_by_epoch = {str(k): int(v) for k, v in targets.groupby("epoch").size().items()}
    old_scored = grid_fold[grid_fold["scored"].astype(bool)]
    old_by_epoch = {str(k): int(v) for k, v in old_scored.groupby("epoch").size().items()}
    return {
        "time_assumption": "minute_start",
        "fold_table_rows": int(len(fold_table)),
        "grid_windows": int(len(grid)),
        "scored_rows_after_fold_isolation": int(scored.sum()),
        "oof_n": int(oof.sum()),
        "oof_unique_keys": int(len(oof_keys)),
        "oof_supports": supports_oof,
        "oof_by_fold": by_fold,
        "train_by_fold": train_by_fold,
        "lost_vs_frozen_scored": int(len(lost)),
        "lost_by_reason": lost_by_reason,
        "lost_by_start_fold": lost_by_fold,
        "lost_supports": lost_supports,
        "v1_strict_comparison": v1_info,
        "target_windows_total": int(len(targets)),
        "target_windows_by_epoch": tw_by_epoch,
        "old_start_scored_windows_by_epoch": old_by_epoch,
        "frozen_scored_matched": int(os_scored["frozen_scored"].astype(bool).sum()),
        "scoring_report": {k: scoring_report[k] for k in scoring_report if k in
                           ("frozen_rows", "matched_rows", "unmatched_frozen", "extra_matched",
                            "scored_rows", "scored_before_keep", "scored_excluded")},
        "note": "Light probe: no target graphs built, no training. Per-fold preprocessing fit and graph/supervision alignment are computed by strict v2 build_fold_bundle at M3 prepare.",
    }


def _write_checksums(out: Path) -> None:
    import hashlib

    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("checksums.txt",):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.relative_to(out)}")
    (out / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build M3 fold table + light OOF probe (no training)")
    ap.add_argument("--config-v2", default=str(ROOT / mc.STRICT_V2_CONFIG))
    ap.add_argument("--raw-cache", default=None, help="pickle of raw_observations.load_raw_observations for a fast probe")
    ap.add_argument("--out-csv", default=str(ROOT / mc.FOLDS_PATH), help="write frozen fold table CSV")
    ap.add_argument("--write-config", action="store_true", help="write --out-csv (refuses to overwrite unless --force)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--run-dir", default=None, help="results/p2/m3_folds_<runid> to write probe artifacts")
    ap.add_argument("--probe", action="store_true", help="run the light v2 fold-isolation probe")
    args = ap.parse_args(argv)

    from scripts.p2 import strict_v2 as sv2

    cfg = sv2.load_config(args.config_v2)
    raw = None
    if args.raw_cache:
        with open(args.raw_cache, "rb") as f:
            raw = pickle.load(f)
    else:
        from scripts.p2.raw_observations import load_raw_observations
        raw = load_raw_observations(cfg)
    obs = raw["observations"].reset_index(drop=True)
    manifest = si._load_manifest(cfg)
    grid = si.build_strict_grid(obs, manifest, cfg)
    ftab, fmeta = make_fold_table(cfg, grid)
    if args.write_config or args.out_csv:
        out_csv = Path(args.out_csv)
        if out_csv.exists() and not args.force:
            # verify existing file matches; do not silently overwrite a frozen config
            old = pd.read_csv(out_csv, parse_dates=["window_start"])
            old["batch"] = old.get("batch", "").fillna("").astype(str)
            cmp_cols = ["session", "window_start", "fold", "batch"]
            merged = ftab[cmp_cols].merge(old[cmp_cols], on=["session", "window_start"], how="outer",
                                          suffixes=("_new", "_old"), indicator=True)
            ok = (len(merged) == len(ftab) and
                  (merged["_merge"] == "both").all() and
                  (merged["fold_new"].astype(str) == merged["fold_old"].astype(str)).all() and
                  (merged["batch_new"].astype(str) == merged["batch_old"].astype(str)).all())
            if not ok:
                print(f"REFUSE: existing {out_csv} differs from derived fold table; use --force only with a pre-registered reason", file=sys.stderr)
                return 2
            print(f"[folds] existing {out_csv} matches derived table")
        else:
            ftab.to_csv(out_csv, index=False)
            print(f"[folds] wrote {out_csv} ({len(ftab)} rows)")
    result: Dict[str, Any] = {"fold_meta": fmeta, "fold_table_rows": int(len(ftab))}
    if args.probe or args.run_dir:
        t0 = time.time()
        probe = light_oof_summary(cfg, raw, ftab, grid=grid, manifest=manifest)
        probe["elapsed_s"] = round(time.time() - t0, 2)
        result["probe"] = probe
        print(json.dumps({k: probe[k] for k in ("oof_n", "oof_supports", "target_windows_by_epoch",
                                                "lost_vs_frozen_scored", "elapsed_s")}, ensure_ascii=False))
        if args.run_dir:
            out = Path(args.run_dir)
            if out.exists():
                print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
                return 2
            out.mkdir(parents=True)
            ftab.to_csv(out / "fold_table.csv", index=False)
            rows = []
            for f in mc.FOLDS:
                for split in ("val", "train"):
                    src = probe["oof_by_fold"][f] if split == "val" else probe["train_by_fold"][f]
                    for c in mc.CLASSES:
                        rows.append({"fold": f, "split": split, "class": c, "support": src["supports"][c]})
            # train supports from other fold; above train_by_fold already maps fold's train partition
            pd.DataFrame(rows).to_csv(out / "fold_supports.csv", index=False)
            mc.write_json(out / "fold_summary.json", {"fold_meta": fmeta, "probe": probe})
            mc.write_json(out / "manifest.json", {
                "run_id": out.name, "stage": "m3_folds_light_probe_no_training",
                "created_at": mc.now_iso(),
                "code_sha256": {"m3_folds.py": mc.sha256_file(__file__), "m3_common.py": mc.sha256_file(mc.ROOT / "scripts/p2/m3_common.py")},
                "strict_v2_sha256": mc.sha256_file(ROOT / "scripts/p2/strict_v2.py"),
                "strict_v2_config_sha256": mc.sha256_file(ROOT / mc.STRICT_V2_CONFIG),
                "fold_table_sha256": mc.sha256_file(out / "fold_table.csv"),
                "raw_cache": args.raw_cache,
                "go_gate": "light probe only; no model training; formal training still blocked pending GO",
            })
            _write_checksums(out)
    if not args.probe and not args.run_dir:
        print(json.dumps({"fold_table_rows": len(ftab), "windows_by_fold": fmeta["windows_by_fold"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
