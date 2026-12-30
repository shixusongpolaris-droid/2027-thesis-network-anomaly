#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 strict v2: scoring-key / target-window graph coverage (docs/111).

v1 (strict_isolation.py, frozen) selected graph windows by the old start-window
marker (grid.scored) while scoring flows by their availability window.  v2 splits
those two markers:

  * old start-window marker  : grid.scored (retained for audit / v1 comparison)
  * supervised target marker : unique (session, avail_window, split) derived from
                               the FINAL scored keys after isolation, label-validity
                               and conflict masks

The SAME generator (`derive_target_windows`) is used for fixed 3-split fit/aux
graphs, per-fold fit/aux graphs and time-assumption sensitivity.  Each target
window graph contains ALL strictly kept observations visible at that avail_window
(scored rows + unscored canonical context + context-only duplicates + out-of-scope
label rows).  Only nodes inside the supervision mask enter loss/metrics/denominators.
Delayed flows are never moved back to their start window and never deleted.

v1 code/config/results are imported read-only and are not modified.

Public API (for p2-time / p2-m3 / tests):
  derive_target_windows(obs_scored, scored_mask, grid_df) -> DataFrame
  analyze_strict_v2(cfg, *, raw=None, time_assumption="minute_start", ...) -> dict
  run_fold_refit_v2(cfg, obs, x76, grid_df, frozen, fold_table, ...) -> dict
  m3_2fold_table(cfg, grid_df) / fold_table_from_cb_groups(cfg, grid_df, groups)
  build_target_graph_payload(obs_scored, features, x76, grid_df, scored, fit,
                             fit_epochs, feature_names) -> list[dict]
CLI:
  .venv/bin/python -B scripts/p2/strict_v2.py \
    --config configs/p2/features_strict_v2.yaml --time-assumption minute_start \
    --out-dir results/p2/<your_dir> [--write-features] [--fold-spec grouped_2fold|m1_cv_batch|m3_2fold]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import CLASSES, TCOLS, sha256_file  # noqa: E402
from scripts.p2 import strict_isolation as si  # noqa: E402
from scripts.p2.graph import build_window_graph, graph_fingerprint  # noqa: E402

FEATURE_VERSION_V2 = "p2_history_fullgrid_strict_v2"
FEATURE_VERSION_V1 = si.FEATURE_VERSION
DEFAULT_CONFIG = ROOT / "configs/p2/features_strict_v2.yaml"
M3_2FOLD_GROUPS = {
    "fold_cb01": "fold_a", "fold_cb03": "fold_a", "fold_cb05": "fold_a",
    "fold_cb07": "fold_a", "fold_cb09": "fold_a", "fold_cb11": "fold_a",
    "fold_cb02": "fold_b", "fold_cb04": "fold_b", "fold_cb06": "fold_b",
    "fold_cb08": "fold_b", "fold_cb10": "fold_b", "fold_cb12": "fold_b",
}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_config(path: Any = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_json(path: Path, obj: Any) -> None:
    si.write_json(path, obj)


def _ks(df: pd.DataFrame, s: str = "session", r: str = "record") -> set:
    """Fast (session, record) key set from a DataFrame (avoids pyarrow scalar iteration)."""
    return set(zip(df[s].astype(str).to_numpy().tolist(), df[r].to_numpy(dtype=np.int64).tolist()))


def _kl(df: pd.DataFrame, s: str = "session", r: str = "record") -> list:
    return list(zip(df[s].astype(str).to_numpy().tolist(), df[r].to_numpy(dtype=np.int64).tolist()))


def _ts_ns(x: Any) -> np.ndarray:
    return pd.to_datetime(x).astype("datetime64[ns]").astype(np.int64).to_numpy()


# ---------------------------------------------------------------------------
# Target-window generator (single source of truth for every v2 consumer)
# ---------------------------------------------------------------------------
def derive_target_windows(obs_scored: pd.DataFrame, scored: np.ndarray,
                          grid_df: pd.DataFrame) -> pd.DataFrame:
    """Derive unique (session, avail_window, epoch) target windows from FINAL scored keys.

    This is the only v2 target-window generator: fixed 3-split fit/aux graphs,
    per-fold fit/aux graphs and time-assumption sensitivity all call it.
    `epoch` is the start split (= availability split for every strictly kept row),
    i.e. train/val/test for the fixed 3-split or the fold label for per-fold refits.
    The returned `epoch` is validated against the grid epoch of the avail window.
    """
    obs = obs_scored.reset_index(drop=True)
    scored = np.asarray(scored, dtype=bool)
    if not scored.any():
        raise ValueError("no scored rows: cannot derive target windows")
    sub = obs.loc[scored, ["session", "avail_window", "split_start", "flow_start_window"]].copy()
    sub["delayed"] = sub["avail_window"].to_numpy() != sub["flow_start_window"].to_numpy()
    agg = sub.groupby(["session", "avail_window"], sort=False).agg(
        n_scored=("delayed", "size"),
        n_delayed=("delayed", "sum"),
        n_epochs=("split_start", "nunique"),
        epoch=("split_start", "first"),
    ).reset_index().rename(columns={"avail_window": "window_start"})
    if not (agg["n_epochs"] == 1).all():
        raise ValueError("scored flows in one avail window span multiple epochs")
    gm = grid_df[["session", "window_start", "file", "split", "scored", "epoch"]].rename(columns={
        "split": "frozen_split", "scored": "old_start_scored", "epoch": "grid_epoch"})
    gm = gm.copy()
    gm["window_start"] = pd.to_datetime(gm["window_start"])
    agg["window_start"] = pd.to_datetime(agg["window_start"])
    out = agg.merge(gm, on=["session", "window_start"], how="left", validate="one_to_one")
    if out["grid_epoch"].isna().any():
        miss = out.loc[out["grid_epoch"].isna(), ["session", "window_start"]].head(5).to_dict("records")
        raise ValueError(f"target window outside session grid: {miss}")
    out["epoch"] = out["epoch"].astype(str)
    if not (out["epoch"].to_numpy() == out["grid_epoch"].astype(str).to_numpy()).all():
        bad = out.loc[out["epoch"].to_numpy() != out["grid_epoch"].astype(str).to_numpy(),
                      ["session", "window_start", "epoch", "grid_epoch"]].head(5)
        raise ValueError(f"target epoch != grid epoch: {bad.to_dict('records')}")
    # session order from grid_df, then chronological within session
    order = {s: i for i, s in enumerate(grid_df["session"].drop_duplicates().tolist())}
    out["_so"] = out["session"].map(order)
    out = out.sort_values(["_so", "window_start"], kind="stable").drop(columns=["_so"]).reset_index(drop=True)
    out["target_order"] = np.arange(len(out), dtype=np.int64)
    out["old_start_scored"] = out["old_start_scored"].astype(bool)
    return out[["target_order", "session", "file", "window_start", "epoch", "frozen_split",
                "old_start_scored", "n_scored", "n_delayed"]]


def coverage_summary(obs_scored: pd.DataFrame, scored: np.ndarray,
                     grid_df: pd.DataFrame) -> dict:
    """v1 start-window graph coverage gap + v2 target-window coverage, computed from data."""
    obs = obs_scored.reset_index(drop=True)
    scored = np.asarray(scored, dtype=bool)
    targets = derive_target_windows(obs, scored, grid_df)
    old_scored = grid_df[grid_df["scored"].astype(bool)]
    old_set = set(zip(old_scored["session"].astype(str).to_numpy().tolist(), _ts_ns(old_scored["window_start"]).tolist()))
    target_set = set(zip(targets["session"].astype(str).to_numpy().tolist(), _ts_ns(targets["window_start"]).tolist()))
    sc = obs.loc[scored, ["session", "avail_window", "split_start", "flow_start_window", "y", "record"]].copy()
    sc_sess = sc["session"].astype(str).to_numpy().tolist()
    sc_av = _ts_ns(sc["avail_window"]).tolist()
    sc["old_graph"] = [(s, w) in old_set for s, w in zip(sc_sess, sc_av)]
    sc["v2_graph"] = [(s, w) in target_set for s, w in zip(sc_sess, sc_av)]
    gap = sc[~sc["old_graph"]]
    gap_win = gap.groupby(["session", "avail_window", "split_start"], sort=False).size().reset_index(name="n")
    added = target_set - old_set
    dropped = old_set - target_set
    def _by_split(df: pd.DataFrame, col: str = "split_start") -> dict:
        return {str(k): int(v) for k, v in df.groupby(col).size().items()}
    gap_classes = {}
    for sp in ("train", "val", "test"):
        g = gap[gap["split_start"].astype(str) == sp]
        if len(g):
            gap_classes[sp] = {CLASSES[int(y)]: int(c) for y, c in g["y"].value_counts().sort_index().items()}
    out = {
        "v1_start_window_marker": {
            "graph_windows": int(len(old_set)),
            "by_frozen_split": _by_split(old_scored, "split"),
            "note": "v1 fit+aux graphs were selected by the old start-window marker grid.scored (135/43/106); fit 135, aux 149.",
        },
        "v2_target_window_marker": {
            "target_windows": int(len(target_set)),
            "by_epoch": {str(k): int(v) for k, v in targets.groupby("epoch").size().items()},
            "by_frozen_split": {str(k): int(v) for k, v in targets.groupby("frozen_split").size().items()},
            "added_vs_v1": int(len(added)), "dropped_vs_v1": int(len(dropped)),
            "added_by_epoch": {str(k): int(v) for k, v in targets[targets["old_start_scored"] == False].groupby("epoch").size().items()},
            "old_start_windows_not_target": sorted(f"{s}|{w}" for s, w in dropped),
        },
        "coverage_gap_v1": {
            "scored_flows_without_start_window_graph": int(len(gap)),
            "by_split": _by_split(gap),
            "by_split_class": gap_classes,
            "missing_windows": int(len(gap_win)),
            "missing_windows_by_split": _by_split(gap_win),
            "missing_window_list": sorted(f"{r.session}|{r.avail_window}|{r.split_start}" for r in gap_win.itertuples()),
            "note": "flows scored by avail_window but absent from v1 graphs (old start-window marker).",
        },
        "coverage_gap_v2": {
            "scored_flows_without_target_graph": int((~sc["v2_graph"]).sum()),
            "missing_windows": int(len(set(zip(sc.loc[~sc["v2_graph"], "session"].astype(str).to_numpy().tolist(),
                                                _ts_ns(sc.loc[~sc["v2_graph"], "avail_window"]).tolist())))),
            "note": "by construction every scored flow's avail_window is a target window; asserted in canonical checks.",
        },
        "delayed_scored_flows": {
            "avail_window_ne_start_window": int((sc["avail_window"].to_numpy() != sc["flow_start_window"].to_numpy()).sum()),
            "gap_subset_moved_to_unscored_start_window": int(len(gap)),
            "note": "delayed scored flows are supervised in the target graph of their avail_window; none is moved back to the start window.",
        },
    }
    return out


def _target_keys(targets: pd.DataFrame) -> List[Tuple[str, pd.Timestamp]]:
    return [(str(r.session), pd.Timestamp(r.window_start)) for r in targets.itertuples()]


# ---------------------------------------------------------------------------
# Graph export / supervised node alignment
# ---------------------------------------------------------------------------
def _export_supervised(obs_flags: pd.DataFrame, targets: pd.DataFrame,
                       recs_by_scope: Sequence[Tuple[str, List[dict]]],
                       scored: np.ndarray, grid_df: pd.DataFrame) -> dict:
    """Export supervised nodes from ACTUAL target-window graphs and align to scoring keys.

    Vectorized over graph nodes: every node's observation row is looked up by
    (session, record); supervision eligibility is the full scoring mask.
    """
    obs = obs_flags.reset_index(drop=True)
    scored = np.asarray(scored, dtype=bool)
    keys_arr = list(zip(obs["session"].astype(str).tolist(), obs["record"].astype(np.int64).tolist()))
    scored_keys = {keys_arr[i] for i in np.flatnonzero(scored)}
    key_to_pos = {k: i for i, k in enumerate(keys_arr)}
    # per-observation arrays for vectorized lookup
    a_file = obs["file"].astype(str).to_numpy()
    a_row = obs["row_id"].to_numpy(dtype=np.int64)
    a_y = obs["y"].to_numpy(dtype=np.int64)
    a_avail = pd.to_datetime(obs["avail_window"]).to_numpy()
    a_split = obs["split_start"].astype(str).to_numpy()
    a_can = obs["canonical"].astype(bool).to_numpy()
    a_lv = obs["label_valid"].astype(bool).to_numpy()
    a_lc = obs["label_conflict"].astype(bool).to_numpy()
    a_co = obs["context_only"].astype(bool).to_numpy()
    a_fs = obs["frozen_scored"].astype(bool).to_numpy()
    a_ov = obs["obs_valid"].astype(bool).to_numpy()
    cand_mask = a_fs & a_can & a_lv & ~a_lc & ~a_co & a_ov  # graph nodes are strict_keep by construction
    torder = {(str(r.session), pd.Timestamp(r.window_start)): int(r.target_order) for r in targets.itertuples()}
    parts = {k: [] for k in ("target_order", "split", "avail_window", "session", "file", "record",
                             "row_id", "y", "y_graph", "node_index", "n_window_nodes",
                             "n_window_supervised", "window_key", "graph_fingerprint", "graph_scope")}
    cand_pos_parts = []
    context = {"n_context_nodes": 0, "context_only_duplicates": 0, "label_invalid": 0,
               "unscored_canonical": 0, "label_conflict": 0, "graph_nodes_total": 0}
    avail_mismatch = split_mismatch = y_mismatch = cross_partition = 0
    for scope, recs in recs_by_scope:
        for r in sorted(recs, key=lambda x: (str(x["session"]), pd.Timestamp(x["window_start"]))):
            sess = str(r["session"]); w = pd.Timestamp(r["window_start"])
            g = r["graph"]; keys = r["flow_keys"]
            if g.flow_y is None:
                raise RuntimeError("target graphs must be built with y for supervised export")
            ys = np.asarray(g.flow_y, dtype=np.int64)
            n = len(keys)
            if n != len(ys):
                raise RuntimeError("graph flow_keys/flow_y length mismatch")
            if n == 0:
                continue
            pos = np.fromiter((key_to_pos[k] for k in keys), dtype=np.int64, count=n)
            is_scored = scored[pos]
            is_cand = cand_mask[pos]
            if not np.array_equal(is_scored, is_cand):
                bad = int((is_scored != is_cand).sum())
                raise RuntimeError(f"supervision eligibility mismatch for {bad} graph nodes in {sess}|{w}")
            context["graph_nodes_total"] += n
            cand_pos_parts.append(pos[is_cand])
            ctx = ~is_scored
            if ctx.any():
                context["n_context_nodes"] += int(ctx.sum())
                context["context_only_duplicates"] += int((~a_can[pos][ctx]).sum())
                context["label_invalid"] += int((~a_lv[pos][ctx]).sum())
                context["label_conflict"] += int(a_lc[pos][ctx].sum())
                context["unscored_canonical"] += int((~a_fs[pos][ctx]).sum())
            if not is_scored.any():
                continue
            sp_pos = pos[is_scored]
            wk = f"{sess}|{pd.Timestamp(w)}"
            fp = r["graph_fingerprint"]
            n_sup_w = int(is_scored.sum())
            yg = ys[is_scored]
            y_obs = a_y[sp_pos]
            if not np.array_equal(yg, y_obs):
                y_mismatch += int((yg != y_obs).sum())
            av_ok = (a_avail[sp_pos] == np.datetime64(pd.Timestamp(w)))
            if not av_ok.all():
                avail_mismatch += int((~av_ok).sum())
            sp_ok = a_split[sp_pos] == str(r["epoch"])
            if not sp_ok.all():
                split_mismatch += int((~sp_ok).sum())
                cross_partition += int((~sp_ok).sum())
            node_idx = np.arange(n, dtype=np.int64)[is_scored]
            m = int(is_scored.sum())
            parts["target_order"].append(np.full(m, int(torder[(sess, w)]), dtype=np.int64))
            parts["split"].append(np.full(m, str(r["epoch"]), dtype=object))
            parts["avail_window"].append(np.full(m, pd.Timestamp(w), dtype="datetime64[ns]"))
            parts["session"].append(np.full(m, sess, dtype=object))
            parts["file"].append(a_file[sp_pos])
            parts["record"].append(obs["record"].to_numpy(dtype=np.int64)[sp_pos])
            parts["row_id"].append(a_row[sp_pos])
            parts["y"].append(y_obs)
            parts["y_graph"].append(yg)
            parts["node_index"].append(node_idx)
            parts["n_window_nodes"].append(np.full(m, n, dtype=np.int64))
            parts["n_window_supervised"].append(np.full(m, n_sup_w, dtype=np.int64))
            parts["window_key"].append(np.full(m, wk, dtype=object))
            parts["graph_fingerprint"].append(np.full(m, fp, dtype=object))
            parts["graph_scope"].append(np.full(m, scope, dtype=object))
    cand_keys = set()
    if cand_pos_parts:
        cand_pos = np.concatenate(cand_pos_parts)
        cand_keys = {keys_arr[int(i)] for i in cand_pos}
    manifest = pd.DataFrame({k: np.concatenate(v) if v else np.zeros(0) for k, v in parts.items()})
    if len(manifest):
        manifest = manifest.sort_values(["target_order", "node_index"], kind="stable").reset_index(drop=True)
    sup_keys = _ks(manifest) if len(manifest) else set()
    missing = scored_keys - sup_keys
    extra_candidates = cand_keys - scored_keys
    extra_supervised = sup_keys - scored_keys
    duplicate = int(len(manifest) - len(sup_keys))
    sc = obs.loc[scored]
    expected_sup = {(str(sp), int(y)): int(c) for (sp, y), c in
                    sc.groupby([sc["split_start"].astype(str), sc["y"].astype(int)]).size().items()}
    got_sup = {(str(sp), int(y)): int(c) for (sp, y), c in
               manifest.groupby(["split", manifest["y"].astype(int)]).size().items()} if len(manifest) else {}
    expected_by_split = {str(sp): int((sc["split_start"].astype(str) == sp).sum()) for sp in sorted(sc["split_start"].astype(str).unique())}
    got_by_split = {str(sp): int(c) for sp, c in manifest.groupby("split").size().items()} if len(manifest) else {}
    alignment = {
        "n_scored_keys": int(len(scored_keys)),
        "n_supervised_nodes_from_graphs": int(len(manifest)),
        "n_supervision_eligible_graph_nodes": int(len(cand_keys)),
        "missing": int(len(missing)), "extra_candidates": int(len(extra_candidates)),
        "extra_supervised": int(len(extra_supervised)), "duplicate": int(duplicate),
        "cross_partition": int(cross_partition), "avail_window_mismatch": int(avail_mismatch),
        "split_mismatch": int(split_mismatch), "y_mismatch": int(y_mismatch),
        "missing_examples": [f"{s}|{r}" for s, r in sorted(missing)[:5]],
        "extra_examples": [f"{s}|{r}" for s, r in sorted(extra_candidates)[:5]],
        "expected_supports": {f"{sp}|{CLASSES[y] if 0 <= y < len(CLASSES) else y}": n for (sp, y), n in sorted(expected_sup.items())},
        "supervised_supports": {f"{sp}|{CLASSES[y] if 0 <= y < len(CLASSES) else y}": n for (sp, y), n in sorted(got_sup.items())},
        "supports_identical": bool(expected_sup == got_sup),
        "expected_by_split": expected_by_split, "supervised_by_split": got_by_split,
        "by_split_identical": bool(expected_by_split == got_by_split),
        "context": context,
        "context_only_supervised": int(((~a_can) & scored).sum()),
        "note": "supervised nodes are exported from the actual target-window graphs (fit+aux); only scoring-mask nodes are supervised; context nodes in the same graphs are excluded.",
    }
    return {"manifest": manifest, "alignment": alignment}


# ---------------------------------------------------------------------------
# strict fit v2 (target windows; temporal/flow identical to v1)
# ---------------------------------------------------------------------------
def strict_fit_v2(obs_flags: pd.DataFrame, features: np.ndarray, x76: np.ndarray,
                  grid_df: pd.DataFrame, scored: np.ndarray, cfg: dict, *,
                  fit_epochs: Sequence[str] = ("train",),
                  feature_names: Optional[Sequence[str]] = None,
                  with_y: bool = True) -> dict:
    """Refit v2 statistics on strict training TARGET-window graphs; export supervised nodes."""
    fit_epochs = [str(e) for e in fit_epochs]
    obs = obs_flags.reset_index(drop=True)
    scored = np.asarray(scored, dtype=bool)
    strict_keep = obs["strict_keep"].to_numpy(dtype=bool)
    split_start = obs["split_start"].astype(str).to_numpy()
    fit_rows = scored & strict_keep & np.isin(split_start, fit_epochs)
    fit_idx = np.flatnonzero(fit_rows)
    if len(fit_idx) == 0:
        raise ValueError(f"empty strict fit set for epochs {fit_epochs}")
    # ---- temporal / flow76 (same functions, same fit rows as v1)
    temporal = si.fit_temporal_strict(features, fit_rows)
    temporal_std = si.transform_temporal(features[fit_idx], temporal["mean"], temporal["scale"])
    if not np.isfinite(temporal_std).all():
        raise RuntimeError("non-finite standardized temporal features")
    flow = si._fit_flow76(x76, fit_rows)
    flow_std = si.transform_flow76(x76[fit_idx], flow["median"], flow["mean"], flow["scale"])
    if not np.isfinite(flow_std).all():
        raise RuntimeError("non-finite standardized flow76 features")
    # ---- target windows from final scored keys (single generator)
    targets = derive_target_windows(obs, scored, grid_df)
    fit_targets = targets[targets["epoch"].astype(str).isin(fit_epochs)].reset_index(drop=True)
    aux_targets = targets[~targets["epoch"].astype(str).isin(fit_epochs)].reset_index(drop=True)
    if fit_targets.empty:
        raise ValueError(f"no target windows in fit epochs {fit_epochs}")
    epoch_lookup = {(str(s), pd.Timestamp(w)): str(e) for s, w, e in
                    zip(grid_df["session"], grid_df["window_start"], grid_df["epoch"])}
    fit_recs = si._graph_records(obs, grid_df, _target_keys(fit_targets), epoch_lookup, with_y=with_y)
    aux_recs = si._graph_records(obs, grid_df, _target_keys(aux_targets), epoch_lookup, with_y=with_y)
    # ---- graph completeness: every target graph must contain ALL strict-kept visible flows
    kept = obs[obs["strict_keep"].astype(bool)]
    kept_cnt = kept.groupby(["session", "avail_window"], sort=False).size().to_dict()
    def _complete(recs):
        bad = []
        for r in recs:
            exp = int(kept_cnt.get((str(r["session"]), pd.Timestamp(r["window_start"])), 0))
            if exp != r["n_flows"]:
                bad.append((r["session"], str(r["window_start"]), exp, r["n_flows"]))
        return bad
    fit_bad = _complete(fit_recs); aux_bad = _complete(aux_recs)
    if fit_bad or aux_bad:
        raise RuntimeError(f"target graph completeness failure: fit={fit_bad[:3]} aux={aux_bad[:3]}")
    fit_graphs = [r for r in fit_recs if r["n_flows"] > 0]
    host_raw = np.concatenate([r["graph"].host_x.astype(np.float64) for r in fit_graphs], axis=0)
    service_raw = np.concatenate([r["graph"].service_x.astype(np.float64) for r in fit_graphs], axis=0)
    host = si._fit_node(host_raw)
    service = si._fit_node(service_raw)
    # ---- supervised node export from actual graphs + alignment
    sup = _export_supervised(obs, targets, [("fit_train", fit_recs), ("aux_val_test", aux_recs)], scored, grid_df)
    manifest = sup["manifest"]; align = sup["alignment"]
    # ---- aggregates / fingerprints
    agg_fit = si._aggregate_graphs(fit_recs)
    agg_aux = si._aggregate_graphs(aux_recs) if aux_recs else None
    obs_fit = obs.iloc[fit_idx]
    fit_keys = list(zip(obs_fit["session"].astype(str).tolist(), obs_fit["record"].astype(np.int64).tolist()))
    t_order = {(str(r.session), pd.Timestamp(r.window_start)): int(r.target_order) for r in targets.itertuples()}
    all_target_keys = _target_keys(targets); fit_target_keys = _target_keys(fit_targets); aux_target_keys = _target_keys(aux_targets)
    def _keys_hash(keys):
        rows = sorted((str(s), str(pd.Timestamp(w))) for s, w in keys)
        return si.sha256_text("\n".join(f"{s}|{w}" for s, w in rows))
    if len(manifest):
        sup_keys_sorted = sorted(_kl(manifest))
        sup_y = manifest.set_index([manifest["session"].astype(str).to_numpy().tolist(), manifest["record"].to_numpy(dtype=np.int64).tolist()])["y"].astype(np.int64)
        y_by_key = np.array([int(sup_y.loc[k]) for k in sup_keys_sorted], dtype=np.int64)
        fit_man = manifest[manifest["split"].astype(str).isin(fit_epochs)]
        fit_keys_sorted = sorted(_kl(fit_man))
        fit_y = fit_man.set_index([fit_man["session"].astype(str).to_numpy().tolist(), fit_man["record"].to_numpy(dtype=np.int64).tolist()])["y"].astype(np.int64)
        y_fit_by_key = np.array([int(fit_y.loc[k]) for k in fit_keys_sorted], dtype=np.int64) if fit_keys_sorted else np.zeros(0, np.int64)
    else:
        sup_keys_sorted = []; y_by_key = np.zeros(0, np.int64); y_fit_by_key = np.zeros(0, np.int64)
    fingerprints = {
        "fit_sample_keys_sha256": si.sha256_keys(fit_keys),
        "fit_rows_n": int(fit_idx.size),
        "temporal_raw_sha256": si.sha256_array(features[fit_idx]),
        "temporal_std_sha256": si.sha256_array(temporal_std),
        "flow_raw_sha256": si.sha256_array(np.asarray(x76, dtype=np.float32)[fit_idx]),
        "flow_std_sha256": si.sha256_array(flow_std),
        "host_raw_sha256": si.sha256_array(host_raw),
        "service_raw_sha256": si.sha256_array(service_raw),
        "y_fit_sha256": si.sha256_array(obs_fit["y"].to_numpy(dtype=np.int64)),
        "train_graph_fingerprints_sha256": agg_fit["graph_fingerprints_sha256"],
        "train_context_keys_sha256": agg_fit["context_keys_sha256"],
        "train_edges_sha256": agg_fit["edges_sha256"],
        "train_degree_sha256": agg_fit["degree_sha256"],
        "train_node_keys_sha256": agg_fit["node_keys_sha256"],
        "train_windows_sha256": agg_fit["windows_sha256"],
        "aux_graph_fingerprints_sha256": agg_aux["graph_fingerprints_sha256"] if agg_aux else None,
        "aux_context_keys_sha256": agg_aux["context_keys_sha256"] if agg_aux else None,
        "aux_edges_sha256": agg_aux["edges_sha256"] if agg_aux else None,
        "aux_degree_sha256": agg_aux["degree_sha256"] if agg_aux else None,
        "aux_node_keys_sha256": agg_aux["node_keys_sha256"] if agg_aux else None,
        "aux_windows_sha256": agg_aux["windows_sha256"] if agg_aux else None,
        "train_target_windows_sha256": _keys_hash(fit_target_keys),
        "aux_target_windows_sha256": _keys_hash(aux_target_keys),
        "all_target_windows_sha256": _keys_hash(all_target_keys),
        "supervised_keys_sha256": si.sha256_keys(sup_keys_sorted),
        "supervised_y_by_key_sha256": si.sha256_array(y_by_key),
        "supervised_fit_y_by_key_sha256": si.sha256_array(y_fit_by_key),
    }
    # ---- ranges
    def _range(df: pd.DataFrame) -> dict:
        if df.empty:
            return {}
        w = pd.to_datetime(df["flow_start_window"])
        return {
            "n_rows": int(len(df)), "windows_min": str(w.min()), "windows_max": str(w.max()),
            "n_unique_windows": int(w.nunique()),
            "sessions": {str(k): int(v) for k, v in df["session"].value_counts().sort_index().items()},
            "class_supports": {CLASSES[i]: int((df["y"].to_numpy() == i).sum()) for i in range(len(CLASSES))},
        }
    fit_windows_by_session = {}
    for r in fit_recs:
        d = fit_windows_by_session.setdefault(r["session"], {"n_windows": 0, "min": str(r["window_start"]),
                                                              "max": str(r["window_start"]), "n_flows": 0})
        d["n_windows"] += 1; d["n_flows"] += r["n_flows"]
        d["min"] = min(d["min"], str(r["window_start"])); d["max"] = max(d["max"], str(r["window_start"]))
    aux_windows_by_session = {}
    for r in aux_recs:
        d = aux_windows_by_session.setdefault(r["session"], {"n_windows": 0, "min": str(r["window_start"]),
                                                              "max": str(r["window_start"]), "n_flows": 0})
        d["n_windows"] += 1; d["n_flows"] += r["n_flows"]
        d["min"] = min(d["min"], str(r["window_start"])); d["max"] = max(d["max"], str(r["window_start"]))
    old_scored_all = grid_df[grid_df["scored"].astype(bool)]
    old_fit = old_scored_all[old_scored_all["epoch"].astype(str).isin(fit_epochs)]
    old_aux = old_scored_all[~old_scored_all["epoch"].astype(str).isin(fit_epochs)]
    tgt_counts = {
        "target_windows_all": int(len(targets)),
        "target_windows_fit": int(len(fit_targets)),
        "target_windows_aux": int(len(aux_targets)),
        "target_windows_by_epoch": {str(k): int(v) for k, v in targets.groupby("epoch").size().items()},
        "fit_target_windows_by_epoch": {str(k): int(v) for k, v in fit_targets.groupby("epoch").size().items()},
        "aux_target_windows_by_epoch": {str(k): int(v) for k, v in aux_targets.groupby("epoch").size().items()},
        "old_start_scored_windows_all": int(len(old_scored_all)),
        "old_start_scored_windows_fit": int(len(old_fit)),
        "old_start_scored_windows_aux": int(len(old_aux)),
        "added_target_windows_vs_old_start": int((~targets["old_start_scored"]).sum()),
        "added_fit_target_windows_vs_old_start": int((~fit_targets["old_start_scored"]).sum()),
        "added_aux_target_windows_vs_old_start": int((~aux_targets["old_start_scored"]).sum()),
    }
    fit_ranges = {
        "fit_epochs": fit_epochs,
        "scoring_fit_rows": _range(obs_fit),
        "node_graph_windows": fit_windows_by_session,
        "node_graph_totals": agg_fit,
        "aux_node_graph_windows": aux_windows_by_session,
        "aux_graph_totals": agg_aux,
        "target_window_counts": tgt_counts,
    }
    graph_key_sets = {
        "fit_sessions": sorted({r["session"] for r in fit_recs}),
        "fit_hosts": sorted({str(x) for r in fit_recs for x in r["graph"].hosts.tolist()}),
        "fit_services": sorted({str(x) for r in fit_recs for x in r["graph"].services.tolist()}),
        "fit_windows": [(r["session"], str(r["window_start"])) for r in fit_recs],
        "aux_sessions": sorted({r["session"] for r in aux_recs}),
        "aux_hosts": sorted({str(x) for r in aux_recs for x in r["graph"].hosts.tolist()}),
        "aux_services": sorted({str(x) for r in aux_recs for x in r["graph"].services.tolist()}),
        "aux_windows": [(r["session"], str(r["window_start"])) for r in aux_recs],
    }
    # per-window target rows with supervision/context counts
    scored_key_set = _ks(obs.loc[scored])
    manifest_by_win = manifest.groupby("window_key").size().to_dict() if len(manifest) else {}
    target_rows = []
    for scope, recs, tdf in (("fit_train", fit_recs, fit_targets), ("aux_val_test", aux_recs, aux_targets)):
        for r in sorted(recs, key=lambda x: (str(x["session"]), pd.Timestamp(x["window_start"]))):
            wk = f"{r['session']}|{pd.Timestamp(r['window_start'])}"
            n_flows = int(r["n_flows"]); n_sup = int(manifest_by_win.get(wk, 0))
            target_rows.append({
                "scope": scope, "session": r["session"], "window_start": pd.Timestamp(r["window_start"]),
                "epoch": r["epoch"], "n_flows": n_flows, "n_supervised": n_sup,
                "n_context": n_flows - n_sup, "n_hosts": int(r["n_hosts"]), "n_services": int(r["n_services"]),
                "graph_fingerprint": r["graph_fingerprint"], "flow_keys_sha256": r["flow_keys_sha256"],
                "edges_sha256": r["edges_sha256"], "degree_sha256": r["degree_sha256"],
                "host_x_sha256": r["host_x_sha256"], "service_x_sha256": r["service_x_sha256"],
                "old_start_scored": bool(tdf.loc[tdf["session"].astype(str).eq(str(r["session"]))
                                                 & tdf["window_start"].eq(pd.Timestamp(r["window_start"])), "old_start_scored"].iloc[0]),
            })
    # context-only / label-invalid node counts in target graphs from alignment
    return {
        "fit_epochs": fit_epochs,
        "fit_rows": int(fit_idx.size),
        "temporal": temporal, "flow76": flow, "host": host, "service": service,
        "fingerprints": fingerprints,
        "fit_ranges": fit_ranges,
        "graph_key_sets": graph_key_sets,
        "graph_rows_fit": si._graph_rows_public(fit_recs),
        "graph_rows_aux": si._graph_rows_public(aux_recs),
        "target_windows": targets,
        "target_rows": target_rows,
        "supervised_manifest": manifest,
        "supervision_alignment": align,
        "with_y": bool(with_y),
        "feature_version": FEATURE_VERSION_V2,
    }


# ---------------------------------------------------------------------------
# analyze_strict_v2
# ---------------------------------------------------------------------------
def analyze_strict_v2(cfg: dict, *, raw: Optional[dict] = None,
                      time_assumption: str = "minute_start",
                      time_offset_us: Optional[int] = None,
                      obs_override: Optional[pd.DataFrame] = None,
                      x76_override: Optional[np.ndarray] = None,
                      grid_df: Optional[pd.DataFrame] = None,
                      frozen: Optional[pd.DataFrame] = None,
                      manifest: Optional[pd.DataFrame] = None,
                      fit_epochs: Sequence[str] = ("train",),
                      feature_names: Optional[Sequence[str]] = None,
                      collect_features: bool = False,
                      return_obs: bool = False,
                      align_session: Optional[str] = None,
                      with_y: bool = True,
                      raw_summary: Optional[dict] = None,
                      aux_windows: Any = None) -> dict:
    """Full strict v2 analysis: isolation -> stream -> scored mask -> target-window fit.

    Same semantics as v1 analyze_strict for isolation/stream/scoring; graphs and
    host/service fits are driven by target windows derived from the final scored keys.
    `aux_windows` is accepted for call compatibility and ignored (v2 derives aux
    target windows from scored keys).
    """
    t0 = time.time()
    if raw is None and obs_override is None:
        from scripts.p2.raw_observations import load_raw_observations
        raw = load_raw_observations(cfg)
    if obs_override is not None:
        obs = obs_override.reset_index(drop=True)
        x76 = np.asarray(x76_override if x76_override is not None else raw["x76"])
    else:
        obs = raw["observations"].reset_index(drop=True)
        x76 = np.asarray(x76_override if x76_override is not None else raw["x76"])
    if raw_summary is None and raw is not None:
        raw_summary = raw.get("raw_summary")
    feature_names = list(feature_names) if feature_names is not None else si._feature_names(cfg, raw)
    if x76.shape[0] != len(obs) or x76.shape[1] != len(feature_names):
        raise ValueError(f"x76 shape {x76.shape} != obs {len(obs)} x features {len(feature_names)}")
    if manifest is None:
        manifest = si._load_manifest(cfg)
    if grid_df is None:
        grid_df = si.build_strict_grid(obs, manifest, cfg)
    if frozen is None:
        frozen = si.load_frozen_scoring(cfg)
    obs_prepared = si.apply_time_assumption(obs, time_assumption, time_offset_us=time_offset_us)
    obs_flags = si.assign_epochs(obs_prepared, grid_df, cfg)
    stream = si.stream_strict(obs_flags, grid_df, cfg, align_session=align_session)
    features = stream["features"]
    obs_scored, scoring_report = si.mark_scored(obs_flags, frozen)
    scored = obs_scored["scored"].to_numpy(dtype=bool)
    fit = strict_fit_v2(obs_scored, features, x76, grid_df, scored, cfg,
                        fit_epochs=fit_epochs, feature_names=feature_names, with_y=with_y)
    ex = si.exclusion_summary(obs_scored)
    counts = si.sample_counts(obs_scored, frozen, grid_df, scoring_report)
    cov = coverage_summary(obs_scored, scored, grid_df)
    payload = si.extract_feature_payload(obs_scored, features) if collect_features else None
    result = {
        "feature_version": FEATURE_VERSION_V2, "previous_feature_version": FEATURE_VERSION_V1,
        "time_assumption": time_assumption,
        "time_offset_us": int(time_offset_us if time_offset_us is not None else si.TIME_ASSUMPTIONS_US[time_assumption]),
        "fit_epochs": [str(e) for e in fit_epochs],
        "feature_names": feature_names,
        "grid_df": grid_df,
        "obs": obs_scored if return_obs else None,
        "scored": scored,
        "features": features if collect_features else None,
        "feature_payload": payload,
        "stream": {"kept_row_ids": stream["kept_row_ids"], "meta": stream["meta"],
                   "input_columns": stream["input_columns"],
                   "input_has_label_column": stream["input_has_label_column"],
                   "n_kept": stream["n_kept"], "alignment": stream["alignment"]},
        "fit": fit,
        "targets": fit["target_windows"],
        "coverage": cov,
        "supervision": fit["supervision_alignment"],
        "scoring_report": scoring_report,
        "sample_counts": counts,
        "exclusions": ex,
        "raw_summary": raw_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return result


# ---------------------------------------------------------------------------
# Fold tables (custom fold assignments)
# ---------------------------------------------------------------------------
def fold_table_from_cb_groups(cfg: dict, grid_df: pd.DataFrame,
                              group_of_cb: Dict[str, str], *,
                              name: str = "custom") -> Tuple[pd.DataFrame, dict]:
    """Combine the M1 12 capture-batch folds into arbitrary fold groups.

    group_of_cb maps fold_cbXX -> fold label (e.g. M3's fold_a/fold_b).  Every
    grid window (scored or unscored pre-roll) gets the group of its M1 batch fold.
    """
    m1tab, m1meta = si.m1_cv_fold_table(cfg, grid_df)
    table = m1tab.copy()
    missing = sorted(set(table["fold"].astype(str)) - set(group_of_cb))
    if missing:
        raise ValueError(f"group_of_cb missing M1 folds: {missing}")
    table["fold"] = table["fold"].astype(str).map(lambda x: str(group_of_cb[x]))
    table = table[["session", "window_start", "fold"]].sort_values(["session", "window_start"]).reset_index(drop=True)
    if table["fold"].isna().any():
        raise ValueError("fold grouping produced NaN")
    meta = {
        "name": name,
        "description": "Fold assignment grouped from M1 cv_folds_batch.csv capture-batch folds; windows inherit their M1 batch fold's group; epochs = fold label.",
        "group_of_cb": {str(k): str(v) for k, v in group_of_cb.items()},
        "folds": sorted(table["fold"].unique().tolist()),
        "m1_fold_table_summary": m1meta.get("_summary", {}),
        "windows_by_fold": {str(k): int(v) for k, v in table.groupby("fold").size().items()},
    }
    return table, meta


def m3_2fold_table(cfg: dict, grid_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Proposed M3 2-fold batch-grouped allocation (odd cb = fold_a val, even = fold_b val)."""
    table, meta = fold_table_from_cb_groups(cfg, grid_df, M3_2FOLD_GROUPS, name="m3_2fold")
    meta["description"] = ("M3-candidate 2-fold batch-grouped assignment: fold_a = cb01,03,05,07,09,11; "
                           "fold_b = cb02,04,06,08,10,12. Per-fold val = held-out fold target windows; "
                           "train = other fold target windows. Not a frozen M3 protocol; statistics only.")
    return table, meta


def load_fold_assignment_csv(path: Any, grid_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Load a custom session/window->fold assignment CSV [session, window_start, fold]."""
    t = pd.read_csv(path, parse_dates=["window_start"])
    need = {"session", "window_start", "fold"}
    if not need.issubset(t.columns):
        raise ValueError(f"fold assignment needs columns {need}; got {list(t.columns)}")
    t = t[["session", "window_start", "fold"]].copy()
    t["fold"] = t["fold"].astype(str)
    m = grid_df[["session", "window_start"]].merge(t, on=["session", "window_start"], how="left")
    if m["fold"].isna().any():
        raise ValueError("fold assignment does not cover all grid windows; missing windows must be filled (forward)")
    table = t.sort_values(["session", "window_start"]).reset_index(drop=True)
    meta = {"name": "custom_csv", "description": f"custom fold assignment from {path}", "folds": sorted(table["fold"].unique().tolist()),
            "windows_by_fold": {str(k): int(v) for k, v in table.groupby("fold").size().items()}}
    return table, meta


# ---------------------------------------------------------------------------
# Per-fold refit v2 (target windows; same generator)
# ---------------------------------------------------------------------------
def run_fold_refit_v2(cfg: dict, obs: pd.DataFrame, x76: np.ndarray, grid_df: pd.DataFrame,
                      frozen: pd.DataFrame, fold_table: pd.DataFrame, *, scheme: str,
                      feature_names: Sequence[str], heldout_folds: Optional[Sequence[str]] = None,
                      time_assumption: str = "minute_start", fold_meta: Optional[dict] = None,
                      include_graph_rows: bool = False,
                      manifest: Optional[pd.DataFrame] = None) -> dict:
    """Per-fold strict v2 refit: fold epochs -> isolation -> scored mask -> target windows
    -> fit/aux target graphs -> temporal/flow76/host/service statistics.

    Each fold is an isolated epoch: cross-fold and pending flows are excluded before
    stream/graph/fit; target windows are derived per fold from the resulting scored
    keys with the same derive_target_windows generator.  No model is trained.
    """
    t0 = time.time()
    grid_fold = si.grid_with_epochs(grid_df, fold_table)
    obs_prepared = si.apply_time_assumption(obs, time_assumption)
    obs_flags = si.assign_epochs(obs_prepared, grid_fold, cfg)
    stream = si.stream_strict(obs_flags, grid_fold, cfg)
    features = stream["features"]
    obs_scored, scoring_report = si.mark_scored(obs_flags, frozen)
    scored = obs_scored["scored"].to_numpy(dtype=bool)
    folds = sorted(pd.unique(fold_table["fold"].astype(str)).tolist())
    if heldout_folds is None:
        heldout_folds = folds
    heldout_folds = [str(f) for f in heldout_folds]
    ex = si.exclusion_summary(obs_scored)
    sp = obs_scored["split_start"].astype(str).to_numpy()
    keep = obs_scored["strict_keep"].to_numpy(dtype=bool)
    man = manifest if manifest is not None else si._load_manifest(cfg)
    dwin = dict(zip(pd.to_datetime(man["window_1min"]), man["dominant_6"].astype(str)))
    all_targets = derive_target_windows(obs_scored, scored, grid_fold)
    result_folds: Dict[str, Any] = {}
    for h in heldout_folds:
        train_folds = [f for f in folds if f != h]
        fit = strict_fit_v2(obs_scored, features, x76, grid_fold, scored, cfg,
                            fit_epochs=train_folds, feature_names=feature_names, with_y=True)
        targets = fit["target_windows"]
        val_targets = targets[targets["epoch"].astype(str) == h].reset_index(drop=True)
        train_targets = targets[targets["epoch"].astype(str).isin(train_folds)].reset_index(drop=True)
        val_mask = scored & keep & (sp == h)
        val_rows = obs_scored.loc[val_mask]
        val_supports = {CLASSES[i]: int((val_rows["y"].to_numpy() == i).sum()) for i in range(len(CLASSES))}
        train_rows = obs_scored.loc[scored & keep & np.isin(sp, train_folds)]
        train_supports = {CLASSES[i]: int((train_rows["y"].to_numpy() == i).sum()) for i in range(len(CLASSES))}
        gks = fit["graph_key_sets"]
        fit_hosts, fit_svcs = set(gks["fit_hosts"]), set(gks["fit_services"])
        aux_hosts, aux_svcs = set(gks["aux_hosts"]), set(gks["aux_services"])
        val_windows = [(s, w) for s, w in gks["aux_windows"]]
        train_windows = [(s, w) for s, w in gks["fit_windows"]]
        val_dom = sorted({dwin.get(pd.Timestamp(w), "?") for s, w in val_windows})
        train_dom = sorted({dwin.get(pd.Timestamp(w), "?") for s, w in train_windows})
        train_keys = _ks(train_rows)
        val_keys = _ks(val_rows)
        val_excl = obs_scored.loc[keep & (sp == h) & (obs_scored["frozen_scored"].astype(bool)) & ~scored]
        fm = (fold_meta or {}).get(h, {}) if isinstance(fold_meta, dict) else {}
        old_val_windows = int(((grid_fold["scored"].astype(bool)) & (grid_fold["epoch"].astype(str) == h)).sum())
        old_train_windows = int(((grid_fold["scored"].astype(bool)) & (grid_fold["epoch"].astype(str).isin(train_folds))).sum())
        val_man = fit["supervised_manifest"]
        val_man = val_man[val_man["split"].astype(str) == h] if len(val_man) else val_man
        train_man = fit["supervised_manifest"]
        train_man = train_man[train_man["split"].astype(str).isin(train_folds)] if len(train_man) else train_man
        fold_entry = {
            "heldout_fold": h, "train_folds": train_folds,
            "fit_rows": fit["fit_rows"],
            "fit_stats": {
                "temporal": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["temporal"].items()},
                "flow76": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["flow76"].items()},
                "host": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["host"].items()},
                "service": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["service"].items()},
            },
            "fit_ranges": fit["fit_ranges"],
            "fit_fingerprints": {k: v for k, v in fit["fingerprints"].items()
                                 if k.startswith(("fit_", "temporal_", "flow_", "host_", "service_", "train_target", "aux_target", "all_target"))},
            "target_windows": {
                "all": int(len(targets)), "fit": int(len(train_targets)), "aux": int(len(val_targets)),
                "by_epoch": {str(k): int(v) for k, v in targets.groupby("epoch").size().items()},
                "fit_target_windows": int(len(train_targets)), "aux_target_windows": int(len(val_targets)),
                "old_start_scored_windows_fit": old_train_windows,
                "old_start_scored_windows_aux": old_val_windows,
                "added_target_windows_vs_old_start": int((~targets["old_start_scored"]).sum()),
            },
            "supervision": fit["supervision_alignment"],
            "supervised": {
                "val_rows": int(len(val_man)), "train_rows": int(len(train_man)),
                "val_keys_sha256": si.sha256_keys(_kl(val_man)) if len(val_man) else None,
                "train_keys_sha256": si.sha256_keys(_kl(train_man)) if len(train_man) else None,
            },
            "val": {
                "fold": h, "n_scored_rows": int(val_mask.sum()),
                "n_windows": int(len(val_windows)),
                "windows_expected_table": fm.get("windows"),
                "val_flows_expected_table": fm.get("val_flows_expected"),
                "heldout_batch": fm.get("heldout_batch"),
                "heldout_dominant_class": fm.get("heldout_dominant_class"),
                "old_start_scored_windows_in_fold": old_val_windows,
                "windows": [f"{s}|{w}" for s, w in val_windows],
                "class_supports": val_supports,
                "missing_classes": [c for c in CLASSES if val_supports[c] == 0],
                "frozen_scored_excluded_cross_or_pending": int(len(val_excl)),
            },
            "train_partition": {
                "n_scored_rows": int(len(train_rows)),
                "class_supports": train_supports,
                "n_windows": int(len(train_windows)),
                "old_start_scored_windows": old_train_windows,
                "sessions": sorted({s for s, w in train_windows}),
                "dominant_classes": train_dom,
            },
            "intersection": {
                "val_windows": [f"{s}|{w}" for s, w in val_windows],
                "val_sessions": sorted({s for s, w in val_windows}),
                "train_sessions": sorted({s for s, w in train_windows}),
                "sessions_shared": sorted({s for s, w in val_windows} & {s for s, w in train_windows}),
                "n_hosts_train": len(fit_hosts), "n_hosts_val": len(aux_hosts),
                "n_hosts_shared": len(fit_hosts & aux_hosts),
                "n_services_train": len(fit_svcs), "n_services_val": len(aux_svcs),
                "n_services_shared": len(fit_svcs & aux_svcs),
                "val_dominant_classes": val_dom, "train_dominant_classes": train_dom,
                "dominant_shared": sorted(set(val_dom) & set(train_dom)),
                "n_scored_flow_keys_shared": int(len(train_keys & val_keys)),
                "n_scored_windows_shared": int(len(set(train_windows) & set(val_windows))),
                "note": "Per-fold v2: target windows per epoch derived from scored keys; sessions/hosts/services overlap by design (time blocks); scored flow keys and graph windows are disjoint (0 shared); per-fold missing classes are NA, not 0/1.",
            },
            "exclusions_for_heldout": {
                "by_reason_scored_keys": {r: int((ex["table"]["frozen_scored"].astype(bool) & (ex["table"]["exclusion_reason"] == r) & (ex["table"]["split_start"].astype(str) == h)).sum()) for r in si.EXCLUSION_REASONS},
            },
        }
        if include_graph_rows:
            fold_entry["graph_rows_fit"] = fit["graph_rows_fit"]
            fold_entry["graph_rows_aux"] = fit["graph_rows_aux"]
            fold_entry["target_rows"] = fit["target_rows"]
        result_folds[h] = fold_entry
    # OOF keys/supports under this fold assignment (all folds as heldout)
    oof_mask = scored & keep
    oof_rows = obs_scored.loc[oof_mask]
    oof_supports = {CLASSES[i]: int((oof_rows["y"].to_numpy() == i).sum()) for i in range(len(CLASSES))}
    oof_lost = obs_scored.loc[obs_scored["frozen_scored"].astype(bool).to_numpy() & ~oof_mask]
    oof_lost_by_reason = {r: int((oof_lost["exclusion_reason"].astype(str) == r).sum()) for r in si.EXCLUSION_REASONS}
    oof_lost_by_frozen_split = {str(k): int(v) for k, v in oof_lost.groupby(oof_lost["frozen_split"].astype(str)).size().items()} if len(oof_lost) else {}
    oof_by_fold = {str(k): int(v) for k, v in oof_rows.groupby(oof_rows["split_start"].astype(str)).size().items()}
    res = {
        "scheme": scheme,
        "description": (fold_meta or {}).get("description", ""),
        "n_folds": int(len(folds)),
        "folds": folds,
        "heldout_folds_run": heldout_folds,
        "feature_version": FEATURE_VERSION_V2,
        "strict_stream": {
            "n_kept": int(stream["n_kept"]),
            "n_excluded": int((~obs_scored["strict_keep"].astype(bool)).sum()),
            "by_reason_all": ex["summary"]["by_reason_all"],
            "by_reason_scored_keys": ex["summary"]["by_reason_scored_keys"],
            "by_reason_canonical": ex["summary"]["by_reason_canonical"],
            "crosstab_start_avail_all": ex["summary"]["crosstab_start_avail_all"],
            "crosstab_start_avail_canonical": ex["summary"]["crosstab_start_avail_canonical"],
            "crosstab_start_avail_scored_keys": ex["summary"]["crosstab_start_avail_scored_keys"],
        },
        "scored_rows_after_isolation": int(scored.sum()),
        "all_target_windows": int(len(all_targets)),
        "target_windows_by_epoch": {str(k): int(v) for k, v in all_targets.groupby("epoch").size().items()},
        "old_start_scored_windows": int(grid_fold["scored"].astype(bool).sum()),
        "added_target_windows_vs_old_start": int((~all_targets["old_start_scored"]).sum()),
        "oof": {
            "n_scored_keys_kept": int(oof_mask.sum()),
            "by_fold": oof_by_fold,
            "class_supports": oof_supports,
            "n_frozen_scored_lost": int(len(oof_lost)),
            "lost_by_reason": oof_lost_by_reason,
            "lost_by_frozen_split": oof_lost_by_frozen_split,
            "lost_by_fold": {str(k): int(v) for k, v in oof_lost.groupby(oof_lost["split_start"].astype(str)).size().items()} if len(oof_lost) else {},
            "lost_examples": [f"{s}|{r}" for s, r in sorted(_kl(oof_lost))[:10]],
            "note": "OOF supervised keys under this fold assignment = scored & strict_keep; frozen old-scored keys lost to cross-fold/pending exclusions are reported by reason/fold. Under fold epochs some old cross-split flows (e.g. old val->test) may be kept when both windows share a fold.",
        },
        "fold_results": result_folds,
        "fold_meta": {k: v for k, v in (fold_meta or {}).items() if k != "_summary"},
        "fold_meta_summary": (fold_meta or {}).get("_summary"),
        "elapsed_s": round(time.time() - t0, 2),
        "note": "Per-fold v2 refit only; no model training, no M3 CV execution. Each fold is an isolated epoch; target windows re-derived from scored keys with fold epochs; cross-fold/pending flows excluded before stream/graph/fit.",
    }
    return res


# ---------------------------------------------------------------------------
# Fold cache payload for M3 (model-input graphs + standardized features)
# ---------------------------------------------------------------------------
def build_target_graph_payload(obs_scored: pd.DataFrame, features: np.ndarray, x76: np.ndarray,
                               grid_df: pd.DataFrame, scored: np.ndarray, fit: dict,
                               fit_epochs: Sequence[str], feature_names: Sequence[str],
                               *, scope_filter: str = "all") -> List[dict]:
    """Build model-input target-window graphs with fold-fit standardized features.

    Returns a list of dicts, one per target window in `scope_filter` ("fit", "aux" or "all"):
      window_key, session, window_start, epoch, scope, target_order, n_flows, n_hosts, n_services,
      flow_keys (list of (session, record)), y (int8, -1 for unsupervised context),
      supervised (bool per flow), flow_x (N,99 float32 = [flow76 std, temporal std]),
      temporal_raw (N,23 float32), temporal_std (N,23), flow76_std (N,76),
      host_keys, service_keys, host_x (H,2 std), service_x (S,3 std),
      src_idx, dst_idx, svc_idx (local int64), edge_index (dict relation -> int64 [2,E], legacy+roles),
      graph_fingerprint, old_start_scored
    Context-only/unlabeled/duplicate rows are included as graph nodes; `supervised`
    marks only scoring-mask nodes.
    """
    obs = obs_scored.reset_index(drop=True)
    scored = np.asarray(scored, dtype=bool)
    targets = fit["target_windows"]
    fit_epochs = [str(e) for e in fit_epochs]
    sel = targets[targets["epoch"].astype(str).isin(fit_epochs)] if scope_filter == "fit" else (
        targets[~targets["epoch"].astype(str).isin(fit_epochs)] if scope_filter == "aux" else targets)
    sel = sel.reset_index(drop=True)
    if sel.empty:
        return []
    epoch_lookup = {(str(s), pd.Timestamp(w)): str(e) for s, w, e in
                    zip(grid_df["session"], grid_df["window_start"], grid_df["epoch"])}
    recs = si._graph_records(obs, grid_df, _target_keys(sel), epoch_lookup, with_y=True)
    # standardized features from fold fit stats
    t_std = si.transform_temporal(features, fit["temporal"]["mean"], fit["temporal"]["scale"])
    f_std = si.transform_flow76(x76, fit["flow76"]["median"], fit["flow76"]["mean"], fit["flow76"]["scale"])
    h_mean, h_scale = np.asarray(fit["host"]["mean"]), np.asarray(fit["host"]["scale"])
    s_mean, s_scale = np.asarray(fit["service"]["mean"]), np.asarray(fit["service"]["scale"])
    scored_keys = _ks(obs.loc[scored])
    key_to_pos = {(s, r): i for i, (s, r) in enumerate(zip(obs["session"].astype(str).to_numpy().tolist(),
                                                            obs["record"].to_numpy(dtype=np.int64).tolist()))}
    torder = {(str(r.session), pd.Timestamp(r.window_start)): int(r.target_order) for r in targets.itertuples()}
    oldstart = {(str(r.session), pd.Timestamp(r.window_start)): bool(r.old_start_scored) for r in targets.itertuples()}
    out = []
    for r in sorted(recs, key=lambda x: (str(x["session"]), pd.Timestamp(x["window_start"]))):
        g = r["graph"]; sess = str(r["session"]); w = pd.Timestamp(r["window_start"])
        keys = r["flow_keys"]; n = len(keys)
        pos = np.array([key_to_pos[k] for k in keys], dtype=np.int64)
        y = np.asarray(g.flow_y, dtype=np.int8) if g.flow_y is not None else np.full(n, -1, np.int8)
        sup = np.array([k in scored_keys for k in keys], dtype=bool)
        ecl = str(r["epoch"])
        out.append({
            "window_key": f"{sess}|{w}", "session": sess, "window_start": w, "epoch": ecl,
            "scope": "fit_train" if ecl in fit_epochs else "aux_val",
            "target_order": int(torder[(sess, w)]), "old_start_scored": bool(oldstart[(sess, w)]),
            "n_flows": int(n), "n_hosts": int(g.n_hosts), "n_services": int(g.n_services),
            "flow_keys": keys, "y": y, "supervised": sup,
            "flow_keys_session": np.array([k[0] for k in keys], dtype="U16"),
            "flow_keys_record": np.array([k[1] for k in keys], dtype=np.int64),
            "flow_x": np.concatenate([f_std[pos], t_std[pos]], axis=1).astype(np.float32),
            "temporal_raw": np.asarray(features[pos], dtype=np.float32),
            "temporal_std": t_std[pos].astype(np.float32),
            "flow76_std": f_std[pos].astype(np.float32),
            "flow76_raw": np.asarray(x76[pos], dtype=np.float32),
            "host_keys": [str(x) for x in g.hosts.tolist()],
            "service_keys": [str(x) for x in g.services.tolist()],
            "host_x_raw": g.host_x.astype(np.float32),
            "host_x": ((g.host_x.astype(np.float64) - h_mean) / h_scale).astype(np.float32),
            "service_x_raw": g.service_x.astype(np.float32),
            "service_x": ((g.service_x.astype(np.float64) - s_mean) / s_scale).astype(np.float32),
            "src_idx": g.src_idx.astype(np.int64), "dst_idx": g.dst_idx.astype(np.int64),
            "svc_idx": g.svc_idx.astype(np.int64),
            "edge_index": {k: v.astype(np.int64) for k, v in g.edge_index_dict("legacy").items()},
            "edge_index_roles": {k: v.astype(np.int64) for k, v in g.edge_index_dict("roles").items()},
            "graph_fingerprint": r["graph_fingerprint"],
        })
    return out


# ---------------------------------------------------------------------------
# One-call fold bundle for M3 (fit/aux target graphs + stats + OOF manifest)
# ---------------------------------------------------------------------------
def build_fold_bundle(cfg: dict, *, raw: Optional[dict] = None,
                      fold_table: Optional[pd.DataFrame] = None,
                      heldout_folds: Optional[Sequence[str]] = None,
                      fold_meta: Optional[dict] = None,
                      time_assumption: str = "minute_start",
                      feature_names: Optional[Sequence[str]] = None,
                      manifest: Optional[pd.DataFrame] = None,
                      frozen: Optional[pd.DataFrame] = None,
                      grid_df: Optional[pd.DataFrame] = None,
                      include_payloads: bool = True,
                      include_obs: bool = False) -> dict:
    """Build fold-ready v2 cache in one call: per-fold fit/aux target graphs,
    refit temporal/flow76/host/service statistics, per-fold supervised manifests
    and the OOF supervised manifest.

    The stream/isolation/scored mask are computed once for the fold assignment;
    each held-out fold's statistics and target graphs come from
    strict_fit_v2(fit_epochs=other folds) + build_target_graph_payload, i.e. the
    exact same target-window semantics as the canonical v2 run.

    Returns dict with fold_table, target_windows, folds{h: {fit_stats, fit_ranges,
    supervision, supervised_train, supervised_val, payload_fit, payload_aux}},
    oof_manifest, oof summary, obs_scored (optional), stream/exclusion summaries.
    """
    t0 = time.time()
    if raw is None:
        from scripts.p2.raw_observations import load_raw_observations
        raw = load_raw_observations(cfg)
    obs = raw["observations"].reset_index(drop=True)
    x76 = np.asarray(raw["x76"])
    feature_names = list(feature_names) if feature_names is not None else list(raw["features76"])
    if manifest is None:
        manifest = si._load_manifest(cfg)
    if grid_df is None:
        grid_df = si.build_strict_grid(obs, manifest, cfg)
    if frozen is None:
        frozen = si.load_frozen_scoring(cfg)
    if fold_table is None:
        raise ValueError("fold_table is required")
    grid_fold = si.grid_with_epochs(grid_df, fold_table)
    obs_prepared = si.apply_time_assumption(obs, time_assumption)
    obs_flags = si.assign_epochs(obs_prepared, grid_fold, cfg)
    stream = si.stream_strict(obs_flags, grid_fold, cfg)
    features = stream["features"]
    obs_scored, scoring_report = si.mark_scored(obs_flags, frozen)
    scored = obs_scored["scored"].to_numpy(dtype=bool)
    folds = sorted(pd.unique(fold_table["fold"].astype(str)).tolist())
    if heldout_folds is None:
        heldout_folds = folds
    heldout_folds = [str(f) for f in heldout_folds]
    targets = derive_target_windows(obs_scored, scored, grid_fold)
    ex = si.exclusion_summary(obs_scored)
    result_folds: Dict[str, Any] = {}
    oof_parts = []
    for h in heldout_folds:
        train_folds = [f for f in folds if f != h]
        fit = strict_fit_v2(obs_scored, features, x76, grid_fold, scored, cfg,
                            fit_epochs=train_folds, feature_names=feature_names, with_y=True)
        man = fit["supervised_manifest"].copy()
        val_man = man[man["split"].astype(str) == h].copy() if len(man) else man.copy()
        train_man = man[man["split"].astype(str).isin(train_folds)].copy() if len(man) else man.copy()
        if len(val_man):
            val_man["fold"] = h; oof_parts.append(val_man)
        if len(train_man):
            train_man["fold"] = h
        payload_fit = payload_aux = None
        if include_payloads:
            payload_fit = build_target_graph_payload(obs_scored, features, x76, grid_fold, scored, fit,
                                                     train_folds, feature_names, scope_filter="fit")
            payload_aux = build_target_graph_payload(obs_scored, features, x76, grid_fold, scored, fit,
                                                     train_folds, feature_names, scope_filter="aux")
        val_tg = targets[targets["epoch"].astype(str) == h]
        train_tg = targets[targets["epoch"].astype(str).isin(train_folds)]
        result_folds[h] = {
            "heldout_fold": h, "train_folds": train_folds, "fit_rows": fit["fit_rows"],
            "fit_stats": {"temporal": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["temporal"].items()},
                          "flow76": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["flow76"].items()},
                          "host": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["host"].items()},
                          "service": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["service"].items()}},
            "fit_ranges": fit["fit_ranges"],
            "fit_fingerprints": fit["fingerprints"],
            "target_windows": {"all": int(len(targets)), "fit": int(len(train_tg)), "aux": int(len(val_tg)),
                               "by_epoch": {str(k): int(v) for k, v in targets.groupby("epoch").size().items()}},
            "supervision": fit["supervision_alignment"],
            "supervised_train": train_man, "supervised_val": val_man,
            "payload_fit": payload_fit, "payload_aux": payload_aux,
        }
    oof_manifest = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()
    if len(oof_manifest):
        oof_manifest = oof_manifest.sort_values(["target_order", "node_index"], kind="stable").reset_index(drop=True)
    oof_keys = _ks(oof_manifest) if len(oof_manifest) else set()
    scored_keys = _ks(obs_scored.loc[scored])
    oof_rows = oof_manifest
    oof_supports = {CLASSES[i]: int((oof_rows["y"].to_numpy() == i).sum()) for i in range(len(CLASSES))} if len(oof_rows) else {}
    lost = obs_scored.loc[obs_scored["frozen_scored"].astype(bool).to_numpy() & ~scored]
    oof = {
        "n_scored_keys_kept": int(len(scored_keys)),
        "n_oof_supervised_rows": int(len(oof_manifest)),
        "n_oof_unique_keys": int(len(oof_keys)),
        "missing_vs_scored_keys": int(len(scored_keys - oof_keys)),
        "extra_vs_scored_keys": int(len(oof_keys - scored_keys)),
        "duplicate_oof_keys": int(len(oof_manifest) - len(oof_keys)),
        "by_fold": {str(k): int(v) for k, v in oof_manifest.groupby("fold").size().items()} if len(oof_manifest) else {},
        "class_supports": oof_supports,
        "n_frozen_scored_lost": int(len(lost)),
        "lost_by_reason": {r: int((lost["exclusion_reason"].astype(str) == r).sum()) for r in si.EXCLUSION_REASONS},
        "lost_by_frozen_split": {str(k): int(v) for k, v in lost.groupby(lost["frozen_split"].astype(str)).size().items()} if len(lost) else {},
        "lost_by_fold": {str(k): int(v) for k, v in lost.groupby(lost["split_start"].astype(str)).size().items()} if len(lost) else {},
        "lost_examples": [f"{s}|{r}" for s, r in sorted(_kl(lost))[:10]],
        "note": "OOF supervised keys = scored & strict_keep under the fold assignment; per-fold val supervised manifests concatenated. Old frozen-scored keys lost to cross-fold/pending exclusions are reported by reason/fold; under fold epochs some old cross-split misses may be kept when both windows share a fold.",
    }
    out = {
        "feature_version": FEATURE_VERSION_V2, "time_assumption": time_assumption,
        "fold_table": fold_table, "fold_meta": fold_meta or {},
        "target_windows": targets,
        "folds": result_folds,
        "heldout_folds": heldout_folds,
        "oof_manifest": oof_manifest, "oof": oof,
        "exclusions": {"summary": ex["summary"]}, "scoring_report": scoring_report,
        "strict_stream": {"n_kept": int(stream["n_kept"]), "by_reason_all": ex["summary"]["by_reason_all"],
                          "by_reason_scored_keys": ex["summary"]["by_reason_scored_keys"]},
        "scored_rows_after_isolation": int(scored.sum()),
        "obs_scored": obs_scored if include_obs else None,
        "elapsed_s": round(time.time() - t0, 2),
        "note": "Fold bundle for M3: fit/aux target graphs with all context nodes, standardized features from fold-fit stats, supervision masks and OOF manifest. No model training.",
    }
    return out


# ---------------------------------------------------------------------------
# CLI (for p2-time / p2-m3 / ad-hoc v2 runs)
# ---------------------------------------------------------------------------
def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P2 strict v2 target-window analysis (no training)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--time-assumption", default="minute_start", choices=sorted(si.TIME_ASSUMPTIONS_US))
    ap.add_argument("--out-dir", default=None, help="write outputs here (refuses overwrite); default: no writes")
    ap.add_argument("--fold-spec", default=None, choices=["grouped_2fold", "m1_cv_batch", "m3_2fold"],
                    help="also run per-fold v2 refit for this fold table (no training)")
    ap.add_argument("--fold-assignment", default=None, help="CSV [session,window_start,fold] custom fold assignment")
    ap.add_argument("--write-features", action="store_true", help="save raw 23 history features for all observations")
    ap.add_argument("--align-session", default=None, help="session short name for batch-vs-replay check")
    ap.add_argument("--no-graph-exports", action="store_true", help="skip supervised_nodes / prediction manifest exports")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.out_dir:
        out = Path(args.out_dir).resolve()
        if out.exists():
            print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
            return 2
        out.mkdir(parents=True)
    else:
        out = None
    t0 = time.time()
    from scripts.p2.raw_observations import load_raw_observations
    raw = load_raw_observations(cfg)
    res = analyze_strict_v2(cfg, raw=raw, time_assumption=args.time_assumption,
                            collect_features=bool(args.write_features or args.fold_spec or args.fold_assignment),
                            return_obs=False, align_session=args.align_session)
    fit = res["fit"]
    fit_json = {
        "feature_version": res["feature_version"], "previous_feature_version": res["previous_feature_version"],
        "time_assumption": res["time_assumption"], "time_offset_us": res["time_offset_us"],
        "fit_epochs": res["fit_epochs"], "fit_rows": fit["fit_rows"],
        "temporal": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["temporal"].items()},
        "flow76": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["flow76"].items()},
        "host": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["host"].items()},
        "service": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit["service"].items()},
        "fit_ranges": fit["fit_ranges"], "fingerprints": fit["fingerprints"],
    }
    summary = {
        "feature_version": res["feature_version"], "previous_feature_version": res["previous_feature_version"],
        "time_assumption": res["time_assumption"], "time_offset_us": res["time_offset_us"],
        "elapsed_s": round(time.time() - t0, 1),
        "sample_counts": res["sample_counts"], "exclusions": res["exclusions"]["summary"],
        "coverage": res["coverage"],
        "targets": {
            "n_target_windows": int(len(res["targets"])),
            "by_epoch": {str(k): int(v) for k, v in res["targets"].groupby("epoch").size().items()},
            "fit_target_windows": int(fit["fit_ranges"]["target_window_counts"]["target_windows_fit"]),
            "aux_target_windows": int(fit["fit_ranges"]["target_window_counts"]["target_windows_aux"]),
            "target_windows": [
                {"target_order": int(r.target_order), "session": str(r.session), "window_start": str(r.window_start),
                 "epoch": str(r.epoch), "old_start_scored": bool(r.old_start_scored),
                 "n_scored": int(r.n_scored), "n_delayed": int(r.n_delayed)}
                for r in res["targets"].itertuples()],
        },
        "supervision": res["supervision"],
        "fit": fit_json,
        "alignment": res["stream"]["alignment"],
        "stream_input_columns": res["stream"]["input_columns"],
        "raw_summary": res.get("raw_summary"),
    }
    if out is not None:
        write_json(out / "strict_analysis.json", summary)
        np.savez(out / "strict_fit_stats.npz",
                 temporal_mean=fit["temporal"]["mean"], temporal_scale=fit["temporal"]["scale"],
                 temporal_n=np.array(fit["temporal"]["n"]), temporal_median_log1p=fit["temporal"]["median_log1p"],
                 flow_median=fit["flow76"]["median"], flow_mean=fit["flow76"]["mean"],
                 flow_scale=fit["flow76"]["scale"], flow_fallback=fit["flow76"]["fallback"],
                 flow_missing=fit["flow76"]["missing"], flow_n=np.array(fit["flow76"]["n"]),
                 host_mean=fit["host"]["mean"], host_scale=fit["host"]["scale"], host_n=np.array(fit["host"]["n"]),
                 host_median=fit["host"]["median"], service_mean=fit["service"]["mean"],
                 service_scale=fit["service"]["scale"], service_n=np.array(fit["service"]["n"]),
                 service_median=fit["service"]["median"])
        write_json(out / "coverage_gap.json", res["coverage"])
        write_json(out / "scoring_graph_alignment.json", res["supervision"])
        tw = res["targets"].copy()
        tw["window_start"] = tw["window_start"].astype(str)
        tw.to_csv(out / "target_windows.csv", index=False)
        pd.DataFrame(fit["target_rows"]).assign(window_start=lambda d: d["window_start"].astype(str)).to_csv(
            out / "target_window_graphs.csv", index=False)
        if not args.no_graph_exports:
            man = fit["supervised_manifest"].copy()
            man["avail_window"] = man["avail_window"].astype(str)
            man.to_csv(out / "supervised_nodes.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
            man.to_csv(out / "prediction_key_manifest.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
        if args.write_features:
            payload = res["feature_payload"]
            np.savez_compressed(out / "strict_features.npz",
                                row_id=payload["row_id"], session=payload["session"].astype("U16"),
                                record=payload["record"], split_start=payload["split_start"].astype("U16"),
                                split_avail=payload["split_avail"].astype("U16"),
                                strict_keep=payload["strict_keep"], features=payload["features"])
        if args.fold_spec or args.fold_assignment:
            grid = res["grid_df"]
            obs_raw = raw["observations"].reset_index(drop=True)
            frozen = si.load_frozen_scoring(cfg)
            if args.fold_assignment:
                ftab, fmeta = load_fold_assignment_csv(args.fold_assignment, grid)
                scheme = "custom"
            elif args.fold_spec == "grouped_2fold":
                ftab = si.grouped_2fold_table(grid)
                fmeta = {"description": cfg["fold_specs"]["grouped_2fold"]["description"]}
                scheme = "grouped_2fold"
            elif args.fold_spec == "m3_2fold":
                ftab, fmeta = m3_2fold_table(cfg, grid)
                scheme = "m3_2fold"
            else:
                ftab, fmeta = si.m1_cv_fold_table(cfg, grid)
                scheme = "m1_cv_batch"
            fg = run_fold_refit_v2(cfg, obs_raw, raw["x76"], grid, frozen, ftab, scheme=scheme,
                                   feature_names=raw["features76"], fold_meta=fmeta,
                                   time_assumption=args.time_assumption, manifest=si._load_manifest(cfg))
            write_json(out / "fold_isolation_v2.json", fg)
        print(json.dumps({"out": str(out), "elapsed_s": summary["elapsed_s"],
                          "scored_strict": res["sample_counts"]["scored_strict"]["by_split"],
                          "target_windows": summary["targets"]["by_epoch"]}, ensure_ascii=False))
    else:
        print(json.dumps({"scored_strict": res["sample_counts"]["scored_strict"]["by_split"],
                          "target_windows": summary["targets"]["by_epoch"],
                          "supervision_missing": res["supervision"]["missing"],
                          "elapsed_s": summary["elapsed_s"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
