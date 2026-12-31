#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M3 feature views and causal host-behavior features.

Implements the pre-registered C4/C5 input views on top of strict v2 target-graph
payloads (read-only):
  * C4-hide-port           : standardized service port column -> 0 (all else unchanged)
  * C4-zero-service-attrs  : all standardized service columns -> 0 (edges kept)
  * C4-service-bucket      : rebuild service nodes/edges/attrs into 4 port buckets;
                             bucket service statistics refit on fold training graphs
  * C5-no-service-history  : flow dim 84 = flow76 + temporal sd(6)+sh(2)
  * C5-host-only           : flow dim 78 = flow76 + temporal sh(2)
  * C5-host-addback        : flow dim 86 = flow76 + temporal sh(2) + 8 causal
                             source-host behavior features (log1p + train-fit z-score)

All functions are deterministic and label-free. No labels enter graph construction,
service bucketing, host behavior, imputation or standardization.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from scripts.p2.m3_common import ALL_BATCHES, CANDIDATE_BY_ID, CLASSES
from scripts.p2.build_stream import TCOLS
from scripts.p2.raw_observations import normalize_raw_label

# ---- history schema slices (TCOLS order is frozen by build_stream) ----
assert len(TCOLS) == 23
SD_COLS = [c for c in TCOLS if c.startswith("sd_")]
SH_COLS = [c for c in TCOLS if c.startswith("sh_")]
SS_COLS = [c for c in TCOLS if c.startswith("ss_")]
DS_COLS = [c for c in TCOLS if c.startswith("ds_")]
assert len(SD_COLS) == 6 and len(SH_COLS) == 2 and len(SS_COLS) == 7 and len(DS_COLS) == 8
SD_SH_IDX = [TCOLS.index(c) for c in SD_COLS + SH_COLS]  # 8 cols, preserves TCOLS order
SH_IDX = [TCOLS.index(c) for c in SH_COLS]                # 2 cols
SERVICE_HISTORY_IDX = [TCOLS.index(c) for c in SS_COLS + DS_COLS]  # 15 removed by no-service-history

HB_FEATURES = [
    "h_src_flow_count_15", "h_src_flow_count_60",
    "h_src_active_windows_15", "h_src_active_windows_60",
    "h_src_dst_fanout_15", "h_src_dst_fanout_60",
    "h_src_service_fanout_15", "h_src_service_fanout_60",
]

# ---- service bucket mapping (pre-registered) ----
BUCKET_NAMES = ["port0", "well_known_1_1023", "registered_1024_49151", "ephemeral_49152_65535"]


def bucket_id_for_ports(ports: Any) -> np.ndarray:
    p = np.asarray(ports, dtype=np.int64)
    if (p < 0).any() or (p > 65535).any():
        raise ValueError("ports outside 0..65535")
    b = np.empty(len(p), dtype=np.int64)
    b[p == 0] = 0
    b[(p >= 1) & (p <= 1023)] = 1
    b[(p >= 1024) & (p <= 49151)] = 2
    b[p >= 49152] = 3
    return b


def bucket_port_map() -> Dict[str, Any]:
    return {
        "rule": "port==0 -> 0; 1..1023 -> 1; 1024..49151 -> 2; 49152..65535 -> 3",
        "bucket_ids": {str(i): n for i, n in enumerate(BUCKET_NAMES)},
        "service_key": "f'{bucket_id}|{protocol}'",
        "attr_raw": "[log1p(bucket_id), protocol, log1p(degree_in_window)]",
        "fit_scope": "unique service nodes of the fold's training target graphs only (ddof=0; scale<1e-6 -> 1)",
        "history": "unchanged: ss/ds history keys still use exact port|proto (residual identity cue; handled by C5)",
    }


def flow_x_for_input(graph: Mapping[str, Any], input_name: str) -> np.ndarray:
    """Return float32 flow feature matrix for the pre-registered input view."""
    f76 = np.asarray(graph["flow76_std"], dtype=np.float32)
    t = np.asarray(graph["temporal_std"], dtype=np.float32)
    if input_name == "full99":
        x = np.concatenate([f76, t], axis=1)
    elif input_name == "full76":
        x = f76
    elif input_name == "no_service_history84":
        x = np.concatenate([f76, t[:, SD_SH_IDX]], axis=1)
    elif input_name == "host_only78":
        x = np.concatenate([f76, t[:, SH_IDX]], axis=1)
    elif input_name == "host_addback86":
        if "hb_std" not in graph:
            raise KeyError("host_addback86 requires graph['hb_std'] (causal host behavior, train-fold standardized)")
        x = np.concatenate([f76, t[:, SH_IDX], np.asarray(graph["hb_std"], dtype=np.float32)], axis=1)
    else:
        raise ValueError(f"unknown input view {input_name!r}")
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("non-finite flow features in input view")
    return x


# ---------------------------------------------------------------------------
# Causal source-host behavior features (C5-host-addback)
# ---------------------------------------------------------------------------
def compute_host_behavior_features(obs_scored: pd.DataFrame, grid_fold: pd.DataFrame,
                                   *, timeout_min: int = 5) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute 8 causal source-host behavior features for every observation.

    Read-before-update, mirroring FeatureStream:
      * process every grid window in session order;
      * reset state at session change, fold-epoch change, or grid gap > timeout_min;
      * features at window t use only prior windows tt with t-60 <= tt <= t-1;
      * then update state with ALL strict-kept flows visible at window t
        (scored + unscored canonical context + context-only duplicates + out-of-scope rows);
      * state is per source host; flow_count=sum flows from src, active_windows=#prior
        windows with >=1 flow from src, dst_fanout=#distinct dst hosts, service_fanout=#distinct services.
    Labels are never read. The output array has shape (len(obs_scored), 8); rows not
    strictly kept stay 0 and never enter graphs/loss.
    """
    obs = obs_scored.reset_index(drop=True)
    n = len(obs)
    out = np.zeros((n, len(HB_FEATURES)), dtype=np.float32)
    keep = obs["strict_keep"].astype(bool).to_numpy()
    kept_idx = np.flatnonzero(keep)
    meta: Dict[str, Any] = {
        "features": list(HB_FEATURES), "timeout_min": int(timeout_min),
        "n_obs": int(n), "n_kept": int(len(kept_idx)),
        "read_before_update": True, "labels_used": False,
        "reset_policy": "session change or fold epoch change or gap > timeout_min between grid windows",
        "state_update_scope": "all strict-kept observations (scored + context), source host only",
        "source_only_note": "destination-host and edge-level behavior features are out of scope for this round",
    }
    if len(kept_idx) == 0:
        meta.update({"nonzero_rows": 0, "n_resets": 0})
        return out, meta
    sess_all = obs["session"].astype(str).to_numpy()
    avail_all = pd.to_datetime(obs["avail_window"]).to_numpy()
    src_all = obs["src_code"].to_numpy(dtype=np.int64)
    dst_all = obs["dst_code"].to_numpy(dtype=np.int64)
    svc_all = obs["svc_code"].to_numpy(dtype=np.int64)
    # group kept positions by (session, avail_window)
    key_df = pd.DataFrame({
        "session": sess_all[kept_idx],
        "avail": avail_all[kept_idx],
        "pos": kept_idx,
    })
    groups: Dict[Tuple[str, pd.Timestamp], np.ndarray] = {}
    for (s, w), grp in key_df.groupby(["session", "avail"], sort=False):
        groups[(str(s), pd.Timestamp(w))] = grp["pos"].to_numpy(dtype=np.int64)
    state: Dict[int, List[Tuple[int, int, frozenset, frozenset]]] = {}
    last_session: Optional[str] = None
    last_epoch: Optional[str] = None
    last_t: Optional[int] = None
    n_resets = 0
    n_updates = 0
    grid = grid_fold.copy()
    grid["window_start"] = pd.to_datetime(grid["window_start"])
    for sess in grid["session"].drop_duplicates().tolist():
        sess = str(sess)
        g = grid[grid["session"].astype(str) == sess].sort_values("window_start")
        for r in g.itertuples(index=False):
            w = pd.Timestamp(r.window_start)
            t = int((w - pd.Timestamp("1970-01-01")).total_seconds() // 60)
            epoch = str(getattr(r, "epoch", getattr(r, "fold", "")))
            if last_session is None or sess != last_session or epoch != last_epoch or \
                    (last_t is not None and (t - last_t) > timeout_min):
                state = {}
                n_resets += 1
            last_session, last_epoch, last_t = sess, epoch, t
            pos = groups.get((sess, w))
            if pos is None or len(pos) == 0:
                continue
            s = src_all[pos]
            d = dst_all[pos]
            v = svc_all[pos]
            uniq_src, inv = np.unique(s, return_inverse=True)
            counts = np.bincount(inv, minlength=len(uniq_src)).astype(np.int64)
            # distinct dst/service sets per source host in this window
            dst_sets: Dict[int, frozenset] = {}
            svc_sets: Dict[int, frozenset] = {}
            for u in range(len(uniq_src)):
                m = inv == u
                dst_sets[u] = frozenset(d[m].tolist())
                svc_sets[u] = frozenset(v[m].tolist())
            feat = np.zeros((len(uniq_src), len(HB_FEATURES)), dtype=np.float64)
            for u, sc in enumerate(uniq_src):
                entries = state.get(int(sc))
                if not entries:
                    continue
                c15 = c60 = w15 = w60 = 0
                d15: set = set()
                d60: set = set()
                s15: set = set()
                s60: set = set()
                for tt, cnt, dfs, sfs in reversed(entries):
                    age = t - tt
                    if age > 60:
                        break
                    c60 += cnt
                    w60 += 1
                    d60.update(dfs)
                    s60.update(sfs)
                    if age <= 15:
                        c15 += cnt
                        w15 += 1
                        d15.update(dfs)
                        s15.update(sfs)
                feat[u] = [c15, c60, w15, w60, len(d15), len(d60), len(s15), len(s60)]
            out[pos] = feat[inv].astype(np.float32)
            # update state AFTER features
            for u, sc in enumerate(uniq_src):
                entries = state.get(int(sc))
                if entries is None:
                    entries = []
                    state[int(sc)] = entries
                entries.append((t, int(counts[u]), dst_sets[u], svc_sets[u]))
                while entries and entries[0][0] < t - 60:
                    entries.pop(0)
                n_updates += 1
    nonzero_rows = int((out[kept_idx] > 0).any(axis=1).sum())
    meta.update({
        "nonzero_rows": nonzero_rows, "n_resets": int(n_resets), "n_updates": int(n_updates),
        "raw_summary": {name: {
            "nonzero": int((out[kept_idx, j] > 0).sum()),
            "max": float(out[kept_idx, j].max()) if len(kept_idx) else 0.0,
            "mean_nonzero": float(out[kept_idx, j][out[kept_idx, j] > 0].mean()) if (out[kept_idx, j] > 0).any() else None,
        } for j, name in enumerate(HB_FEATURES)},
    })
    return out, meta


def fit_host_behavior(raw_hb: np.ndarray, fit_mask: np.ndarray) -> Dict[str, Any]:
    """log1p + train-fold z-score (ddof=0), fit on training supervised rows only."""
    x = np.asarray(raw_hb, dtype=np.float64)
    fit = x[np.asarray(fit_mask, dtype=bool)]
    if fit.shape[0] == 0:
        raise ValueError("empty host-behavior fit set")
    if not np.isfinite(fit).all():
        raise ValueError("non-finite raw host behavior in fit rows")
    fit_l = np.log1p(np.maximum(fit, 0.0))
    mean = fit_l.mean(axis=0, dtype=np.float64)
    scale = fit_l.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1.0
    return {"mean": mean, "scale": scale, "n": int(fit.shape[0]), "transform": "log1p then z-score ddof=0, clip +-20"}


def transform_host_behavior(raw_hb: np.ndarray, fit: Mapping[str, Any]) -> np.ndarray:
    x = np.asarray(raw_hb, dtype=np.float64)
    x = np.log1p(np.maximum(x, 0.0))
    mean = np.asarray(fit["mean"], dtype=np.float64)
    scale = np.asarray(fit["scale"], dtype=np.float64)
    out = ((x - mean[None, :]) / scale[None, :]).astype(np.float32)
    np.clip(out, -20.0, 20.0, out=out)
    return out


# ---------------------------------------------------------------------------
# Metadata attachment (activity, capture batch, host behavior, row position)
# ---------------------------------------------------------------------------
def build_obs_key_index(obs_scored: pd.DataFrame) -> Dict[Tuple[str, int], int]:
    """(session, record) -> positional index into obs_scored for strict-kept rows."""
    keep = obs_scored["strict_keep"].astype(bool).to_numpy()
    idx = np.flatnonzero(keep)
    sess = obs_scored["session"].astype(str).to_numpy()
    rec = obs_scored["record"].to_numpy(dtype=np.int64)
    return {(str(sess[i]), int(rec[i])): int(i) for i in idx}


def assign_activity_and_batch(obs_scored: pd.DataFrame, fold_table: pd.DataFrame) -> Dict[str, Any]:
    """Attach activity_code and batch_code arrays to all observations.

    Batch = capture batch of flow_start_window from the frozen M3 fold table
    (best-effort for context rows; required for every supervised/scored flow).
    Activity = normalized raw label; BENIGN stays BENIGN; fallback only if a
    supervised flow's raw label is empty/unknown: UNKNOWN|<batch>. Batch codes:
    ALL_BATCHES order, -1 = no batch (context only).
    """
    obs = obs_scored.reset_index(drop=True)
    n = len(obs)
    ft = fold_table[["session", "window_start", "batch"]].copy()
    ft["session"] = ft["session"].astype(str)
    ft["window_start"] = pd.to_datetime(ft["window_start"])
    ft = ft[ft["batch"].astype(str) != ""]
    tmp = pd.DataFrame({"session": obs["session"].astype(str).to_numpy(),
                        "flow_start_window": pd.to_datetime(obs["flow_start_window"]).to_numpy()})
    m = tmp.merge(ft.rename(columns={"window_start": "flow_start_window", "batch": "_batch"}),
                  on=["session", "flow_start_window"], how="left", validate="many_to_one")
    if len(m) != n:
        raise RuntimeError("batch merge changed row count")
    batch_names = m["_batch"].astype(str).to_numpy()
    batch_code = np.array([ALL_BATCHES.index(b) if b in ALL_BATCHES else -1 for b in batch_names], dtype=np.int16)
    batch_vocab = list(ALL_BATCHES)
    # activity keys
    raw = obs["raw_label"].map(normalize_raw_label).astype(str).to_numpy()
    raw = np.where((raw == "") | (raw == "nan") | (raw == "None"), "", raw)
    scored = obs["scored"].astype(bool).to_numpy()
    fallback = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(scored):
        if raw[i] == "":
            b = batch_names[i] if batch_names[i] in ALL_BATCHES else "NO_BATCH"
            raw[i] = f"UNKNOWN|{b}"
            fallback[i] = True
    if fallback.any():
        # only allowed if fallback rows are supervised; they become their own activity
        pass
    # vocab from supervised activities; context rows keep -1 unless raw is in vocab
    sup_acts = sorted(set(raw[scored].tolist()))
    activity_vocab = sup_acts
    act_to_code = {a: i for i, a in enumerate(activity_vocab)}
    activity_code = np.array([act_to_code.get(a, -1) for a in raw], dtype=np.int16)
    if not (activity_code[scored] >= 0).all():
        raise RuntimeError("supervised rows with unmapped activity")
    # batch sanity for supervised rows
    if not (batch_code[scored] >= 0).all():
        raise RuntimeError("supervised rows without a capture batch")
    return {
        "batch_vocab": batch_vocab, "batch_code": batch_code,
        "activity_vocab": activity_vocab, "activity_code": activity_code,
        "fallback_activity_rows": int(fallback.sum()),
        "supervised_rows": int(scored.sum()),
        "failed": None,
    }


def attach_graph_metadata(graphs: Sequence[Mapping[str, Any]], obs_scored: pd.DataFrame,
                          key_index: Mapping[Tuple[str, int], int],
                          activity_code: np.ndarray, batch_code: np.ndarray,
                          hb_raw: Optional[np.ndarray] = None,
                          hb_std: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """Attach obs index, activity/batch codes and host-behavior arrays to graph payloads.

    Returns new dicts (input payloads not mutated). Flow order is preserved exactly.
    """
    out: List[Dict[str, Any]] = []
    for g in graphs:
        g2 = dict(g)
        keys = list(g["flow_keys"])
        try:
            pos = np.array([key_index[(str(s), int(r))] for s, r in keys], dtype=np.int64)
        except KeyError as e:
            raise KeyError(f"graph flow key not found in strict-kept observations: {e}")
        g2["obs_index"] = pos
        g2["activity_code"] = np.asarray(activity_code, dtype=np.int16)[pos]
        g2["batch_code"] = np.asarray(batch_code, dtype=np.int16)[pos]
        if hb_raw is not None:
            g2["hb_raw"] = np.asarray(hb_raw, dtype=np.float32)[pos]
        if hb_std is not None:
            g2["hb_std"] = np.asarray(hb_std, dtype=np.float32)[pos]
        # consistency: supervised mask must be exactly the scored keys and y aligned
        sup = np.asarray(g["supervised"], dtype=bool)
        if not (g2["activity_code"][sup] >= 0).all():
            raise RuntimeError(f"{g.get('window_key')}: supervised node with no activity")
        if not (g2["batch_code"][sup] >= 0).all():
            raise RuntimeError(f"{g.get('window_key')}: supervised node with no capture batch")
        out.append(g2)
    return out


# ---------------------------------------------------------------------------
# C4 service features / bucket rebuild
# ---------------------------------------------------------------------------
def apply_service_view(graphs: Sequence[Mapping[str, Any]], service_view: str) -> List[Dict[str, Any]]:
    """Apply hide-port / zero-service-attrs to graph service_x (baseline graphs)."""
    out: List[Dict[str, Any]] = []
    for g in graphs:
        g2 = dict(g)
        sx = np.array(g["service_x"], dtype=np.float32, copy=True)
        if service_view == "baseline":
            pass
        elif service_view == "hide_port":
            if sx.shape[1] != 3:
                raise ValueError("service_x must be [S,3]")
            sx[:, 0] = 0.0  # standardized log1p(port) column -> train mean 0
        elif service_view == "zero_attrs":
            sx[:] = 0.0
        else:
            raise ValueError(f"service_view {service_view!r} not handled by apply_service_view")
        g2["service_x"] = sx
        out.append(g2)
    return out


def _parse_service_keys(service_keys: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    ports = np.empty(len(service_keys), dtype=np.int64)
    protos = np.empty(len(service_keys), dtype=np.int64)
    for i, k in enumerate(service_keys):
        a, b = str(k).split("|", 1)
        ports[i] = int(a)
        protos[i] = int(b)
    return ports, protos


def rebuild_service_bucket_graphs(graphs: Sequence[Mapping[str, Any]],
                                  fit_graphs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Rebuild service nodes/edges/attrs into pre-registered port buckets.

    Returns {"graphs": transformed graphs, "fit": bucket service fit stats,
             "summary": node/edge/key statistics}. fit_graphs define the training
    target-window graphs used to fit bucket service statistics; the same stats
    transform both training and held-out graphs.
    """
    def rebuild_one(g: Mapping[str, Any]) -> Dict[str, Any]:
        g2 = dict(g)
        orig_keys = list(g["service_keys"])
        ports, protos = _parse_service_keys(orig_keys)
        old_bucket = bucket_id_for_ports(ports)
        old_bkey = [f"{int(b)}|{int(p)}" for b, p in zip(old_bucket, protos)]
        # per-flow original service index -> bucket key -> new service index (sorted by bucket, proto)
        svc_old = np.asarray(g["svc_idx"], dtype=np.int64)
        flow_bkey = [old_bkey[int(j)] for j in svc_old.tolist()]
        uniq_bkeys = sorted(set(flow_bkey), key=lambda s: (int(s.split("|")[0]), int(s.split("|")[1])))
        b_to_new = {k: i for i, k in enumerate(uniq_bkeys)}
        new_svc_idx = np.array([b_to_new[k] for k in flow_bkey], dtype=np.int64)
        n_flows = int(g["n_flows"])
        if len(new_svc_idx) != n_flows:
            raise RuntimeError("bucket svc_idx length != n_flows")
        b_ids = np.array([int(k.split("|")[0]) for k in uniq_bkeys], dtype=np.int64)
        b_protos = np.array([int(k.split("|")[1]) for k in uniq_bkeys], dtype=np.int64)
        deg = np.bincount(new_svc_idx, minlength=len(uniq_bkeys)).astype(np.float64)
        raw = np.column_stack([np.log1p(b_ids), b_protos.astype(np.float64), np.log1p(deg)]).astype(np.float32)
        g2["service_keys_original"] = orig_keys
        g2["service_keys"] = uniq_bkeys
        g2["svc_idx"] = new_svc_idx
        g2["n_services"] = int(len(uniq_bkeys))
        g2["service_x_raw"] = raw
        # rebuild edge_index (legacy) service edges; host edges unchanged
        ed = dict(g["edge_index"])
        flow_ids = np.arange(n_flows, dtype=np.int64)
        ed[("flow", "to", "service")] = np.stack([flow_ids, new_svc_idx], axis=0).astype(np.int64)
        ed[("service", "rev_to", "flow")] = np.stack([new_svc_idx, flow_ids], axis=0).astype(np.int64)
        g2["edge_index"] = ed
        return g2

    fit_b = [rebuild_one(g) for g in fit_graphs]
    raw_all = np.concatenate([g["service_x_raw"].astype(np.float64) for g in fit_b], axis=0) if fit_b else np.zeros((0, 3))
    if raw_all.shape[0] == 0:
        raise ValueError("empty bucket fit set")
    mean = raw_all.mean(axis=0, dtype=np.float64)
    scale = raw_all.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1.0
    fit = {"mean": mean, "scale": scale, "n": int(raw_all.shape[0]),
           "fit_scope": "unique bucket service nodes of fold training target graphs"}
    def transform(g: Dict[str, Any]) -> Dict[str, Any]:
        sx = ((g["service_x_raw"].astype(np.float64) - mean[None, :]) / scale[None, :]).astype(np.float32)
        g["service_x"] = sx
        return g
    fit_t = [transform(g) for g in fit_b]
    # for graphs not in fit_graphs (aux) rebuild with same fit
    fit_ids = {id(g) for g in fit_graphs}
    out_graphs = []
    for g in graphs:
        # rebuild every graph fresh; fit graphs can reuse computed result by matching window_key
        pass
    # rebuild all graphs, cache fit results by window_key for exact reuse
    fit_by_key = {g.get("window_key"): g for g in fit_t}
    for g in graphs:
        wk = g.get("window_key")
        if wk in fit_by_key:
            out_graphs.append(fit_by_key[wk])
        else:
            out_graphs.append(transform(rebuild_one(g)))
    summary = {
        "bucket_mapping": bucket_port_map(),
        "fit_n_service_nodes": int(raw_all.shape[0]),
        "fit_mean": mean.tolist(), "fit_scale": scale.tolist(),
        "n_graphs": len(out_graphs),
        "orig_service_nodes_total": int(sum(int(g["n_services"]) for g in graphs)),
        "bucket_service_nodes_total": int(sum(int(g["n_services"]) for g in out_graphs)),
        "example_mapping": {"21|6": f"{int(bucket_id_for_ports([21])[0])}|6",
                            "22|6": f"{int(bucket_id_for_ports([22])[0])}|6",
                            "80|6": f"{int(bucket_id_for_ports([80])[0])}|6",
                            "0|6": f"{int(bucket_id_for_ports([0])[0])}|6"},
    }
    return {"graphs": out_graphs, "fit": fit, "summary": summary}


# ---------------------------------------------------------------------------
# Model-ready view tensors
# ---------------------------------------------------------------------------
def graph_to_model_view(g: Mapping[str, Any], input_name: str, service_view: str,
                        *, need_graph: bool = True) -> Dict[str, Any]:
    import torch

    flow_x = flow_x_for_input(g, input_name)
    gsx = np.asarray(g["service_x"], dtype=np.float32)
    if service_view == "hide_port":
        gsx = gsx.copy(); gsx[:, 0] = 0.0
    elif service_view == "zero_attrs":
        gsx = np.zeros_like(gsx)
    elif service_view not in ("baseline", "bucket"):
        raise ValueError(service_view)
    y = np.asarray(g["y"], dtype=np.int64)
    sup = np.asarray(g["supervised"], dtype=bool)
    view: Dict[str, Any] = {
        "window_key": g.get("window_key"), "session": g.get("session"),
        "window_start": str(g.get("window_start")), "epoch": g.get("epoch"),
        "target_order": int(g.get("target_order", 0)),
        "flow_x": torch.from_numpy(np.ascontiguousarray(flow_x)),
        "y": torch.from_numpy(np.ascontiguousarray(y)),
        "supervised": torch.from_numpy(np.ascontiguousarray(sup)),
        "activity": torch.from_numpy(np.ascontiguousarray(np.asarray(g.get("activity_code", np.full(len(y), -1)), dtype=np.int64))),
        "batch": torch.from_numpy(np.ascontiguousarray(np.asarray(g.get("batch_code", np.full(len(y), -1)), dtype=np.int64))),
        "flow_keys": list(g["flow_keys"]),
    }
    if need_graph:
        ex = {k: torch.from_numpy(np.ascontiguousarray(np.asarray(v, dtype=np.int64)))
              for k, v in g["edge_index"].items()}
        view["x_dict"] = {
            "flow": view["flow_x"],
            "host": torch.from_numpy(np.ascontiguousarray(np.asarray(g["host_x"], dtype=np.float32))),
            "service": torch.from_numpy(np.ascontiguousarray(gsx)),
        }
        view["edge_index_dict"] = ex
        view["n_flows"] = int(len(y)); view["n_hosts"] = int(len(g["host_x"])); view["n_services"] = int(len(gsx))
    return view


__all__ = [
    "TCOLS", "SD_COLS", "SH_COLS", "SS_COLS", "DS_COLS", "SD_SH_IDX", "SH_IDX",
    "SERVICE_HISTORY_IDX", "HB_FEATURES", "BUCKET_NAMES", "bucket_id_for_ports",
    "bucket_port_map", "flow_x_for_input", "compute_host_behavior_features",
    "fit_host_behavior", "transform_host_behavior", "build_obs_key_index",
    "assign_activity_and_batch", "attach_graph_metadata", "apply_service_view",
    "rebuild_service_bucket_graphs", "graph_to_model_view",
]
