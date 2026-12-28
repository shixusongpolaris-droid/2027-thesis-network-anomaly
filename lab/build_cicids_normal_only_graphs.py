#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the pure-normal CICIDS2017 1-min window hetero-graph dataset.

Why this script exists
----------------------
The existing graph sets (``window_graphs_6class`` / ``window_graphs_7class``) only
contain 307 *mixed* windows (>=20 attack flows and >=20 normal flows).  The
1,934 pure-normal 1-min windows in ``datasets/CICIDS2017_clean`` were never
turned into graphs, so normal-only VGAE pretraining had no label-free source
domain.  Those windows cannot be derived by filtering normal flows out of the
existing graphs: the two window sets are disjoint (verified below).  This script
therefore rebuilds pure-normal graphs from the cleaned per-flow CSVs.

Graph convention
----------------
Matches ``lab/vgae_anomaly_proto.py`` (the normal-only VGAE prototype) so the
graphs can be fed to it directly, while keeping the HeteroData layout of
``window_graphs_6class``:

* ``flow``    : 99 dims = 76 CICFlowMeter features (``MODEL_FEATURES`` order)
                + 23 causal cross-window temporal features (same definitions and
                order as ``window_graphs_7class/temporal_features.pkl``; count-like
                columns are log1p'd).
* ``host``    : 8 structural dims (no IP value is ever a feature):
                out_cnt/N, in_cnt/N, log1p(out_cnt), log1p(in_cnt),
                n_distinct_services_as_source, n_distinct_services_as_dest,
                is_source, is_sink.
* ``service`` : 2 dims = log1p(dst_port), protocol.  Service key = dst_port|protocol.
* edges       : canonical ``flow -> host`` (both source and destination incidence,
                laid out as [src incidences (N), dst incidences (N)]) and
                ``flow -> service`` (N).  ``ToUndirected`` adds the reverse
                relations, exactly like ``six_window_graphs.pt``.
* attributes  : ``window`` (full datetime string), ``n`` (flow count),
                ``n_flows``, ``n_hosts``, ``n_services``, ``split`` (suggested),
                ``host_ips``, ``service_keys``,
                ``flow.src_host`` / ``flow.dst_host`` (long indices) and
                ``host_talks_to`` (unique host->host pairs) so that the four
                canonical VGAE relations can be reconstructed without ambiguity.
* ``host.x_sixclass`` / ``service.x_sixclass`` : optional 2-dim / 3-dim features
                in the old ``six_window_graphs`` convention, standardised with
                the same train-normal nodes.

Feature standardisation
-----------------------
Fit ONLY on the suggested train split (first 70% of pure-normal windows
chronologically), per node type, then ``clip(±8)`` - identical to
``FeatureScaler`` in ``vgae_anomaly_proto.py``.  The old mixed-window scaler
(``scaler_6class.npz``) is deliberately NOT applied: it was fit on attack flows
(docs/70 S7).  Temporal feature *definitions* are reused; the existing
``temporal_features.pkl`` only covers the 307 mixed windows, so the 23 causal
features are recomputed over the full cleaned timeline (including attack minutes
as causal history) and cross-checked against the existing pkl on mixed windows.

No attack labels are stored; every graph is pure normal by construction.

Usage
-----
    .venv/bin/python lab/build_cicids_normal_only_graphs.py
    .venv/bin/python lab/build_cicids_normal_only_graphs.py --skip-vgae-check

Writes (under ``datasets/experiments/cicids2017_normal_only_graphs/``):
    cicids2017_normal_only_graphs.pt   list[HeteroData], chronological order
    scaler.npz                         flow/host/svc mu + sd, clip
    window_split_normal.csv            suggested split + per-window counts
    summary.json                       counts, schema, stats, validation, caveats
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from _lab_flow_columns import MODEL_FEATURES  # noqa: E402
from _paths import CICIDS2017_CLEAN, EXPERIMENTS  # noqa: E402

# Causal temporal feature order: MUST equal temporal_features.pkl columns (minus
# "window") and vgae_anomaly_proto.TCOLS.  Checked at runtime.
TCOLS = [
    "ss_prev15_count", "ss_prev15_windows", "ss_prev60_count", "ss_prev60_windows",
    "ss_last_gap", "ss_streak", "ss_gap_cv",
    "ds_prev15_count", "ds_prev15_windows", "ds_prev60_count", "ds_prev60_windows",
    "ds_last_gap", "ds_streak", "ds_prev15_extra_sum", "ds_gap_cv",
    "sd_prev15_count", "sd_prev15_windows", "sd_prev60_count", "sd_prev60_windows",
    "sd_last_gap", "sd_streak", "sh_prev15_windows", "sh_prev60_windows",
]
LOG_TCOLS = [i for i, c in enumerate(TCOLS) if any(x in c for x in ("count", "windows", "extra_sum", "streak"))]
FEAT_DIM = len(MODEL_FEATURES) + len(TCOLS)
assert FEAT_DIM == 99, FEAT_DIM

HOST_DIM = 8
SVC_DIM = 2
HOST6_DIM = 2
SVC6_DIM = 3
CLIP = 8.0
SD_FLOOR = 1e-8
META_COLS = ["window_1min", "Source IP", "Destination IP", "Destination Port", "Protocol", "is_attack"]


# ---------------------------------------------------------------------------
# Causal temporal history features (copied from scripts/_build_temporal_features.py)
# ---------------------------------------------------------------------------
def group_ids(df, keys):
    changed = df[keys].ne(df[keys].shift()).any(axis=1).to_numpy()
    return np.flatnonzero(changed), np.r_[np.flatnonzero(changed)[1:], len(df)]


def history_features(df, keys, prefix, extra_sum_col=None, with_cv=False):
    """Return per-row causal history features for one group-by key family."""
    df = df.sort_values(keys + ["window_1min"]).reset_index(drop=True)
    n = len(df)
    t = (df["window_1min"].astype("datetime64[ns]").astype("int64") // 60_000_000_000).to_numpy()
    cnt = df["n"].to_numpy(dtype=np.float32)
    extra = df[extra_sum_col].to_numpy(dtype=np.float32) if extra_sum_col else None
    starts, ends = group_ids(df, keys)

    out = {
        f"{prefix}_prev15_count": np.zeros(n, np.float32),
        f"{prefix}_prev15_windows": np.zeros(n, np.float32),
        f"{prefix}_prev60_count": np.zeros(n, np.float32),
        f"{prefix}_prev60_windows": np.zeros(n, np.float32),
        f"{prefix}_last_gap": np.full(n, 61.0, np.float32),
        f"{prefix}_streak": np.zeros(n, np.float32),
    }
    if extra is not None:
        out[f"{prefix}_prev15_extra_sum"] = np.zeros(n, np.float32)
    if with_cv:
        out[f"{prefix}_gap_cv"] = np.zeros(n, np.float32)

    for a, b in zip(starts, ends):
        tt = t[a:b]
        cc = cnt[a:b]
        pref = np.r_[0.0, np.cumsum(cc, dtype=np.float64)]
        ex_pref = np.r_[0.0, np.cumsum(extra[a:b], dtype=np.float64)] if extra is not None else None
        l15 = l60 = 0
        streak_run = 0
        for i in range(b - a):
            ti = tt[i]
            while l15 < i and ti - tt[l15] > 15:
                l15 += 1
            while l60 < i and ti - tt[l60] > 60:
                l60 += 1
            gi = a + i
            out[f"{prefix}_prev15_count"][gi] = pref[i] - pref[l15]
            out[f"{prefix}_prev15_windows"][gi] = i - l15
            out[f"{prefix}_prev60_count"][gi] = pref[i] - pref[l60]
            out[f"{prefix}_prev60_windows"][gi] = i - l60
            if ex_pref is not None:
                out[f"{prefix}_prev15_extra_sum"][gi] = ex_pref[i] - ex_pref[l15]
            if i > 0:
                gap = int(tt[i] - tt[i - 1])
                out[f"{prefix}_last_gap"][gi] = min(gap, 61)
                streak_run = streak_run + 1 if gap == 1 else 0
            out[f"{prefix}_streak"][gi] = streak_run
            if with_cv and i >= 2:
                gaps = np.diff(tt[max(0, i - 5):i + 1]).astype(np.float32)
                mean = float(gaps.mean())
                if mean > 0:
                    out[f"{prefix}_gap_cv"][gi] = float(gaps.std() / mean)
    df = df.copy()
    for k, v in out.items():
        df[k] = v
    return df[["window_1min"] + keys + list(out)]


def stat_dict(a) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {
        "min": float(a.min()), "p25": float(np.percentile(a, 25)), "median": float(np.median(a)),
        "mean": float(a.mean()), "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99)),
        "max": float(a.max()), "sum": float(a.sum()),
    }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_counts(keys_sorted, split: str, flow_counts) -> dict:
    mask = np.asarray(split) == keys_sorted
    return {
        "windows": int(mask.sum()),
        "flows": int(sum(flow_counts[i] for i in np.flatnonzero(mask))),
    }


# ---------------------------------------------------------------------------
# Pass A: metadata + pure-normal window identification
# ---------------------------------------------------------------------------
def collect_metadata(clean_dir: Path, ref_windows: pd.DataFrame):
    files = sorted(glob.glob(str(clean_dir / "*.csv.gz")))
    assert files, f"no clean csv.gz under {clean_dir}"
    counts_parts, ss_parts, ds_parts, sd_parts, sh_parts = [], [], [], [], []
    total_rows = 0
    for fi, p in enumerate(files, 1):
        t0 = time.time()
        d = pd.read_csv(p, usecols=META_COLS, low_memory=False)
        d["window_1min"] = pd.to_datetime(d["window_1min"])
        total_rows += len(d)
        cnt = (
            d.groupby("window_1min", observed=True)
            .agg(flows=("is_attack", "size"), attack_flows=("is_attack", "sum"))
            .reset_index()
        )
        cnt["attack_flows"] = cnt["attack_flows"].astype(np.int64)
        counts_parts.append(cnt)

        f = d[["window_1min", "Source IP", "Destination IP", "Destination Port", "Protocol"]].copy()
        f["service"] = f["Destination Port"].astype("int64").astype(str) + "|" + f["Protocol"].astype(str)
        ss_parts.append(
            f.groupby(["window_1min", "Source IP", "service"], observed=True).size().rename("n").reset_index()
        )
        ds_parts.append(
            f.groupby(["window_1min", "Destination IP", "service"], observed=True)
            .agg(n=("Source IP", "size"), src_unique=("Source IP", "nunique"))
            .reset_index()
        )
        sd_parts.append(
            f.groupby(["window_1min", "Source IP", "Destination IP"], observed=True).size().rename("n").reset_index()
        )
        sh_parts.append(
            f.groupby(["window_1min", "Source IP"], observed=True).size().rename("n").reset_index()
        )
        print(
            f"[meta {fi}/{len(files)}] {Path(p).name}: rows={len(d)} windows={len(cnt)} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        del d, f

    counts = pd.concat(counts_parts, ignore_index=True).sort_values("window_1min").reset_index(drop=True)
    counts["benign_flows"] = counts["flows"] - counts["attack_flows"]
    assert counts["window_1min"].is_unique
    # Cross-check against the canonical windows_1min.csv.
    ref = ref_windows[["window_1min", "flows", "attack_flows", "benign_flows"]].copy()
    ref["window_1min"] = pd.to_datetime(ref["window_1min"])
    m = counts.merge(ref, on="window_1min", how="outer", suffixes=("_clean", "_ref"), indicator=True)
    assert (m["_merge"] == "both").all(), m["_merge"].value_counts().to_dict()
    for c in ["flows", "attack_flows", "benign_flows"]:
        assert np.array_equal(m[f"{c}_clean"].to_numpy(), m[f"{c}_ref"].to_numpy()), c
    ref_check = {"windows_match_windows_1min_csv": True, "all_window_counts_match": True}

    pure = counts[counts["attack_flows"] == 0].sort_values("window_1min").reset_index(drop=True)
    print(
        f"all windows={len(counts)} flows={int(counts.flows.sum())}; "
        f"pure-normal windows={len(pure)} flows={int(pure.flows.sum())} ({time.time():.0f})",
        flush=True,
    )
    groups = {
        "ss": pd.concat(ss_parts, ignore_index=True),
        "ds": pd.concat(ds_parts, ignore_index=True),
        "sd": pd.concat(sd_parts, ignore_index=True),
        "sh": pd.concat(sh_parts, ignore_index=True),
    }
    return counts, pure, groups, ref_check, files, total_rows


# ---------------------------------------------------------------------------
# Temporal check against the existing mixed-window pkl
# ---------------------------------------------------------------------------
def temporal_reuse_check(ssf, dsf, sdf, shf, exp_dir: Path):
    """Recompute the 23 features for a few existing mixed windows and compare."""
    ref_dir = exp_dir / "window_graphs_7class"
    graph_dir = exp_dir / "window_graphs_6class"
    pkl = ref_dir / "temporal_features.pkl"
    if not pkl.exists():
        return {"skipped": f"missing {pkl}"}
    tf = pd.read_pickle(pkl)
    tcols = [c for c in tf.columns if c != "window"]
    assert tcols == TCOLS, f"temporal columns differ: {tcols} != {TCOLS}"
    graphs = torch.load(graph_dir / "six_window_graphs.pt", weights_only=False)
    offsets = np.r_[0, np.cumsum([int(g["flow"].num_nodes) for g in graphs])]
    picks = sorted(set([0, len(graphs) // 2, len(graphs) - 1]))
    picks = [i for i in picks if 0 <= i < len(graphs)]
    checks = []
    for gi in picks:
        g = graphs[gi]
        n = int(g["flow"].num_nodes)
        a, b = int(offsets[gi]), int(offsets[gi + 1])
        ref = tf.iloc[a:b][TCOLS].to_numpy(dtype=np.float32)
        he = g["flow", "to", "host"].edge_index.numpy()
        se = g["flow", "to", "service"].edge_index.numpy()
        si, di, svi = he[1, :n], he[1, n:2 * n], se[1, :n]
        hosts = np.asarray(g.host_ips, dtype=object)
        svcs = np.asarray(g.service_keys, dtype=object)
        w = pd.Timestamp(g.window)
        rows = pd.DataFrame({
            "window_1min": w,
            "Source IP": hosts[si],
            "Destination IP": hosts[di],
            "service": svcs[svi],
        })
        for hist, keys in [
            (ssf, ["window_1min", "Source IP", "service"]),
            (dsf, ["window_1min", "Destination IP", "service"]),
            (sdf, ["window_1min", "Source IP", "Destination IP"]),
            (shf, ["Source IP", "window_1min"]),
        ]:
            hw = hist[hist["window_1min"] == w]
            rows = rows.merge(hw, on=keys, how="left")
        assert not rows[TCOLS].isna().any().any(), rows[TCOLS].isna().sum().to_dict()
        ours = rows[TCOLS].to_numpy(dtype=np.float32)
        diff = np.abs(ours - ref)
        checks.append({
            "graph_index": int(gi),
            "window": str(w),
            "rows": int(n),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "allclose_1e-4": bool(np.allclose(ours, ref, atol=1e-4, rtol=0)),
        })
        print(
            f"[temporal check] {w} rows={n} max_abs_diff={diff.max():.3g} allclose={checks[-1]['allclose_1e-4']}",
            flush=True,
        )
    return {
        "reference": str(pkl),
        "columns_equal_existing_pkl": True,
        "columns_equal_vgae_proto": None,  # filled by caller if importable
        "windows_checked": checks,
        "all_match": all(c["allclose_1e-4"] for c in checks),
        "note": "same 23 definitions/order; existing pkl only covers the 307 mixed windows",
    }


# ---------------------------------------------------------------------------
# Pass B: load 76 features for pure-normal flows + merge temporal features
# ---------------------------------------------------------------------------
def load_normal_flows(clean_dir: Path, files, normal_windows: pd.DatetimeIndex, expected_flows: int):
    parts = []
    for fi, p in enumerate(files, 1):
        t0 = time.time()
        d = pd.read_csv(p, usecols=META_COLS + MODEL_FEATURES, low_memory=False)
        d["window_1min"] = pd.to_datetime(d["window_1min"])
        d = d[d["window_1min"].isin(normal_windows)].copy()
        assert (d["is_attack"].to_numpy() == 0).all(), f"{p}: attack flow in pure-normal window"
        for c in MODEL_FEATURES:
            d[c] = d[c].astype(np.float32)
        parts.append(d)
        print(
            f"[flows {fi}/{len(files)}] {Path(p).name}: normal_rows={len(d)} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    fl = pd.concat(parts, ignore_index=True)
    del parts
    assert len(fl) == expected_flows, (len(fl), expected_flows)
    for c in META_COLS + MODEL_FEATURES:
        assert fl[c].notna().all(), c
    X76 = fl[MODEL_FEATURES].to_numpy(dtype=np.float32)
    assert np.isfinite(X76).all(), "non-finite 76-dim features"
    fl = fl.drop(columns=MODEL_FEATURES)
    fl["service"] = fl["Destination Port"].astype("int64").astype(str) + "|" + fl["Protocol"].astype(str)
    return fl, X76


def merge_temporal(fl: pd.DataFrame, X76: np.ndarray, ss, ds, sd, sh):
    n0 = len(fl)
    ss_n = ss[ss["window_1min"].isin(pd.DatetimeIndex(fl["window_1min"].unique()))]
    ds_n = ds[ds["window_1min"].isin(pd.DatetimeIndex(fl["window_1min"].unique()))]
    sd_n = sd[sd["window_1min"].isin(pd.DatetimeIndex(fl["window_1min"].unique()))]
    sh_n = sh[sh["window_1min"].isin(pd.DatetimeIndex(fl["window_1min"].unique()))]
    m = fl
    for hist, keys in [
        (ss_n, ["window_1min", "Source IP", "service"]),
        (ds_n, ["window_1min", "Destination IP", "service"]),
        (sd_n, ["window_1min", "Source IP", "Destination IP"]),
        (sh_n, ["Source IP", "window_1min"]),
    ]:
        m = m.merge(hist, on=keys, how="left", validate="many_to_one")
    assert len(m) == n0, (len(m), n0)
    assert not m[TCOLS].isna().any().any(), m[TCOLS].isna().sum().to_dict()
    T = m[TCOLS].to_numpy(dtype=np.float32, copy=True)
    T[:, LOG_TCOLS] = np.log1p(np.maximum(T[:, LOG_TCOLS], 0))
    assert np.isfinite(T).all(), "non-finite temporal features"
    X99 = np.hstack([X76, T]).astype(np.float32)
    meta = m[["window_1min", "Source IP", "Destination IP", "Destination Port", "Protocol", "service"]].copy()
    return meta, X99


# ---------------------------------------------------------------------------
# Per-window structural features
# ---------------------------------------------------------------------------
def featurize_window(meta: pd.DataFrame, a: int, b: int) -> dict:
    sub = meta.iloc[a:b]
    n = b - a
    src = sub["Source IP"].to_numpy()
    dst = sub["Destination IP"].to_numpy()
    ports = sub["Destination Port"].to_numpy(dtype=np.float32)
    protos = sub["Protocol"].to_numpy(dtype=np.float32)
    svc = sub["service"].to_numpy()

    # pd.factorize keeps first-appearance order, same as pd.unique in the existing builders.
    hcodes, hosts = pd.factorize(np.concatenate([src, dst]))
    si = hcodes[:n].astype(np.int64)
    di = hcodes[n:].astype(np.int64)
    h = len(hosts)

    scodes, services = pd.factorize(svc)
    svi = scodes.astype(np.int64)
    s = len(services)

    out_cnt = np.bincount(si, minlength=h).astype(np.float32)
    in_cnt = np.bincount(di, minlength=h).astype(np.float32)
    # distinct services per host role, vectorised over unique (host, service) pairs
    n_out_svc = np.bincount(np.unique(si * s + svi) // s, minlength=h).astype(np.float32)
    n_in_svc = np.bincount(np.unique(di * s + svi) // s, minlength=h).astype(np.float32)
    host_x = np.stack(
        [
            out_cnt / max(n, 1),
            in_cnt / max(n, 1),
            np.log1p(out_cnt),
            np.log1p(in_cnt),
            n_out_svc,
            n_in_svc,
            (out_cnt > 0).astype(np.float32),
            (in_cnt > 0).astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)

    # First port/protocol per service (service key already encodes them; keep first-row semantics).
    _, first_idx = np.unique(svi, return_index=True)
    port_first = ports[first_idx]
    proto_first = protos[first_idx]
    svc_x = np.stack([np.log1p(np.maximum(port_first, 0)), proto_first], axis=1).astype(np.float32)

    # Old six_window_graphs conventions (optional compatibility features).
    hdeg = out_cnt + in_cnt
    host_x6 = np.stack([np.log1p(hdeg), hdeg], axis=1).astype(np.float32)
    sdeg = np.bincount(svi, minlength=s).astype(np.float32)
    svc_x6 = np.stack([np.log1p(np.maximum(port_first, 0)), proto_first, np.log1p(sdeg)], axis=1).astype(np.float32)

    hh = np.unique(si * h + di)
    hh_src, hh_dst = hh // h, hh % h
    return {
        "n": n, "si": si, "di": di, "svi": svi, "h": h, "s": s,
        "hosts": hosts, "services": services,
        "host_x": host_x, "svc_x": svc_x,
        "host_x6": host_x6, "svc_x6": svc_x6,
        "hh_src": hh_src.astype(np.int64), "hh_dst": hh_dst.astype(np.int64),
    }


# ---------------------------------------------------------------------------
# VGAE-prototype compatibility
# ---------------------------------------------------------------------------
def graph_to_vgae_dict(g):
    """Convert one HeteroData graph to the dict layout of vgae_anomaly_proto.py.

    ``x`` is already standardised (same semantics as ``FeatureScaler`` output), so
    pass it straight through; ``x_raw`` is set to the same tensor to keep the
    prototype's helper functions (which expect a dict) happy.
    """
    n = int(g["flow"].num_nodes)
    x = {"flow": g["flow"].x, "host": g["host"].x, "service": g["service"].x}
    fid = torch.arange(n, dtype=torch.long)
    edges = {
        "flow_from_host": torch.stack([fid, g["flow"].src_host.long()], dim=0),
        "flow_to_host": torch.stack([fid, g["flow"].dst_host.long()], dim=0),
        "flow_uses": torch.stack([fid, g["flow", "to", "service"].edge_index[1, :n].long()], dim=0),
        "host_talks_to": g.host_talks_to.long(),
    }
    return {
        "window": str(g.window),
        "time": str(g.window)[11:16],
        "n_flows": n,
        "n_hosts": int(g["host"].num_nodes),
        "n_services": int(g["service"].num_nodes),
        "x": x,
        "x_raw": x,
        "edges": edges,
        "y_flow": np.zeros(n, dtype=np.int64),
        "y4_flow": np.zeros(n, dtype=np.int64),
        "has_attack": False,
        "attack_types": [],
    }


def vgae_compat_check(graphs):
    spec = importlib.util.spec_from_file_location("vgae_anomaly_proto", REPO / "lab" / "vgae_anomaly_proto.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert list(mod.TCOLS) == TCOLS, "VGAE TCOLS differ"
    assert mod.IN_DIMS == {"flow": FEAT_DIM, "host": HOST_DIM, "service": SVC_DIM}, mod.IN_DIMS
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model = mod.HeteroVGAE()
    model.eval()
    sizes = [int(g.n) for g in graphs]
    order = np.argsort(sizes)
    picks = sorted({int(order[0]), int(order[len(order) // 2]), int(order[-1])})
    checks = []
    with torch.no_grad():
        for gi in picks:
            g = graphs[gi]
            d = graph_to_vgae_dict(g)
            out = model.forward_loss(d["x"], mod.all_edge_index(d), d, rng)
            checks.append({
                "graph_index": int(gi),
                "window": str(g.window),
                "n_flows": int(g.n),
                "loss": float(out["loss"]),
                "finite": bool(np.isfinite(float(out["loss"]))),
            })
    return {
        "vgae_proto": str(REPO / "lab" / "vgae_anomaly_proto.py"),
        "TCOLS_equal": True,
        "IN_DIMS_equal": {"flow": FEAT_DIM, "host": HOST_DIM, "service": SVC_DIM},
        "forward_loss_checks": checks,
        "all_finite": all(c["finite"] for c in checks),
        "note": "x is pre-standardised (scaler.npz, clip ±8); feed x directly, do not re-fit FeatureScaler",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", default=str(CICIDS2017_CLEAN))
    ap.add_argument("--out", default=str(Path(EXPERIMENTS) / "cicids2017_normal_only_graphs"))
    ap.add_argument("--min-flows", type=int, default=0, help="drop normal windows with fewer flows (default 0 = all 1934)")
    ap.add_argument("--skip-vgae-check", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    clean_dir = Path(args.clean_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 0) reference windows
    ref = pd.read_csv(clean_dir / "windows_1min.csv")
    ref["window_1min"] = pd.to_datetime(ref["window_1min"])
    print(f"reference windows_1min.csv: {len(ref)} windows, {int(ref.flows.sum())} flows", flush=True)

    # 1) metadata pass -> all windows, pure-normal windows, group tables (full timeline)
    counts, pure, groups, ref_check, files, total_rows = collect_metadata(clean_dir, ref)
    assert total_rows == int(counts.flows.sum())
    pure_keys = pure["window_1min"].tolist()
    pure_set = set(pure_keys)
    print(f"[pass A done] {time.time()-t_start:.1f}s", flush=True)

    # 2) history features over the FULL timeline, then check vs existing pkl, then filter
    t0 = time.time()
    ssf = history_features(groups["ss"], ["Source IP", "service"], "ss", with_cv=True)
    dsf = history_features(groups["ds"], ["Destination IP", "service"], "ds", extra_sum_col="src_unique", with_cv=True)
    sdf = history_features(groups["sd"], ["Source IP", "Destination IP"], "sd")
    shf = history_features(groups["sh"], ["Source IP"], "sh")[
        ["Source IP", "window_1min", "sh_prev15_windows", "sh_prev60_windows"]
    ]
    print(
        f"[history] ss={len(ssf)} ds={len(dsf)} sd={len(sdf)} sh={len(shf)} rows ({time.time()-t0:.1f}s)",
        flush=True,
    )
    temporal_check = temporal_reuse_check(ssf, dsf, sdf, shf, Path(EXPERIMENTS))
    del groups
    gc.collect()

    # Filter history tables to pure-normal windows only (values already computed on full timeline).
    win_index = pd.DatetimeIndex(pure_keys)
    ssf_n = ssf[ssf["window_1min"].isin(win_index)]
    dsf_n = dsf[dsf["window_1min"].isin(win_index)]
    sdf_n = sdf[sdf["window_1min"].isin(win_index)]
    shf_n = shf[shf["window_1min"].isin(win_index)]
    del ssf, dsf, sdf, shf
    gc.collect()

    # 3) features pass
    t0 = time.time()
    fl, X76 = load_normal_flows(clean_dir, files, win_index, int(pure.flows.sum()))
    print(f"[pass B] flows={len(fl)} feature_cols={X76.shape[1]} ({time.time()-t0:.1f}s)", flush=True)
    t0 = time.time()
    meta, X99 = merge_temporal(fl, X76, ssf_n, dsf_n, sdf_n, shf_n)
    del fl, X76, ssf_n, dsf_n, sdf_n, shf_n
    gc.collect()
    print(f"[merge temporal] X99={X99.shape} ({time.time()-t0:.1f}s)", flush=True)
    print(
        f"[raw] feature min={X99.min():.4g} max={X99.max():.4g}; temporal log1p'd cols={len(LOG_TCOLS)}",
        flush=True,
    )

    # 4) chronological order + split suggestion
    win_arr = meta["window_1min"].to_numpy(dtype="datetime64[ns]")
    order = np.argsort(win_arr, kind="stable")
    meta = meta.iloc[order].reset_index(drop=True)
    X99 = X99[order]
    win_sorted = win_arr[order]
    starts = np.r_[0, np.flatnonzero(win_sorted[1:] != win_sorted[:-1]) + 1]
    ends = np.r_[starts[1:], len(win_sorted)]
    windows = pd.to_datetime(win_sorted[starts])
    n_win_all = len(windows)
    assert n_win_all == len(pure)
    flow_per_window = ends - starts
    assert int(flow_per_window.sum()) == len(meta)

    # optional min-flows filter (default keeps all 1934)
    keep = flow_per_window >= args.min_flows
    if not keep.all():
        keep_rows = np.concatenate([np.arange(starts[i], ends[i]) for i in np.flatnonzero(keep)])
        meta = meta.iloc[keep_rows].reset_index(drop=True)
        X99 = X99[keep_rows]
        windows = windows[keep]
        flow_per_window = flow_per_window[keep]
        starts = np.r_[0, np.cumsum(flow_per_window)[:-1]].astype(np.int64)
        ends = np.cumsum(flow_per_window).astype(np.int64)
    n_win = len(windows)

    n_train = int(n_win * 0.70)
    n_val = int(n_win * 0.15)
    split_labels = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * (n_win - n_train - n_val), dtype=object)
    assert len(split_labels) == n_win
    split_map = {str(pd.Timestamp(w)): s for w, s in zip(windows, split_labels)}
    print(f"windows={n_win} train={n_train} val={n_val} test={n_win-n_train-n_val}", flush=True)

    # 5) pass 1 over windows: train-normal scaler stats
    t0 = time.time()
    f_sum = np.zeros(FEAT_DIM, dtype=np.float64)
    f_sq = np.zeros(FEAT_DIM, dtype=np.float64)
    n_train_flows = 0
    host_list, svc_list, host6_list, svc6_list = [], [], [], []
    for wi in range(n_win):
        if split_labels[wi] != "train":
            continue
        a, b = int(starts[wi]), int(ends[wi])
        fa = featurize_window(meta, a, b)
        xw = X99[a:b]
        f_sum += xw.sum(axis=0, dtype=np.float64)
        f_sq += (xw.astype(np.float64) ** 2).sum(axis=0)
        n_train_flows += b - a
        host_list.append(fa["host_x"])
        svc_list.append(fa["svc_x"])
        host6_list.append(fa["host_x6"])
        svc6_list.append(fa["svc_x6"])
    assert n_train_flows > 0
    f_mu = (f_sum / n_train_flows).astype(np.float32)
    var = np.maximum(f_sq / n_train_flows - f_mu.astype(np.float64) ** 2, 0.0)
    f_sd = np.sqrt(var)
    constant_dims = np.flatnonzero(f_sd < SD_FLOOR).tolist()
    f_sd = np.where(f_sd < SD_FLOOR, 1.0, f_sd).astype(np.float32)

    def stats_from_list(lst):
        arr = np.concatenate(lst, axis=0)
        mu = arr.mean(axis=0).astype(np.float32)
        sd = arr.std(axis=0).astype(np.float32)
        sd = np.where(sd < SD_FLOOR, 1.0, sd).astype(np.float32)
        return mu, sd

    h_mu, h_sd = stats_from_list(host_list)
    s_mu, s_sd = stats_from_list(svc_list)
    h6_mu, h6_sd = stats_from_list(host6_list)
    s6_mu, s6_sd = stats_from_list(svc6_list)
    del host_list, svc_list, host6_list, svc6_list
    gc.collect()
    print(
        f"[scaler] train_flows={n_train_flows} constant_dims={len(constant_dims)} "
        f"({[MODEL_FEATURES[i] if i < len(MODEL_FEATURES) else TCOLS[i-len(MODEL_FEATURES)] for i in constant_dims[:12]]}...) "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 6) pass 2: build graphs
    t0 = time.time()
    graphs = []
    clipped_flow = np.zeros(FEAT_DIM, dtype=np.int64)
    clipped_host = np.zeros(HOST_DIM, dtype=np.int64)
    clipped_svc = np.zeros(SVC_DIM, dtype=np.int64)
    n_host_total = n_svc_total = n_hh_total = 0
    for wi in range(n_win):
        a, b = int(starts[wi]), int(ends[wi])
        fa = featurize_window(meta, a, b)
        n, h, s = fa["n"], fa["h"], fa["s"]
        assert n == b - a

        xf = (X99[a:b] - f_mu) / f_sd
        clipped_flow += (np.abs(xf) > CLIP).sum(axis=0)
        xf = np.clip(xf, -CLIP, CLIP).astype(np.float32)
        xh_raw = (fa["host_x"] - h_mu) / h_sd
        clipped_host += (np.abs(xh_raw) > CLIP).sum(axis=0)
        xh = np.clip(xh_raw, -CLIP, CLIP).astype(np.float32)
        xs_raw = (fa["svc_x"] - s_mu) / s_sd
        clipped_svc += (np.abs(xs_raw) > CLIP).sum(axis=0)
        xs = np.clip(xs_raw, -CLIP, CLIP).astype(np.float32)
        xh6 = ((fa["host_x6"] - h6_mu) / h6_sd).astype(np.float32)
        xs6 = ((fa["svc_x6"] - s6_mu) / s6_sd).astype(np.float32)

        fid = torch.arange(n, dtype=torch.long)
        si_t = torch.from_numpy(fa["si"])
        di_t = torch.from_numpy(fa["di"])
        svi_t = torch.from_numpy(fa["svi"])
        d = HeteroData()
        d["flow"].x = torch.from_numpy(xf)
        d["host"].x = torch.from_numpy(xh)
        d["service"].x = torch.from_numpy(xs)
        d["host"].x_sixclass = torch.from_numpy(xh6)
        d["service"].x_sixclass = torch.from_numpy(xs6)
        d["flow", "to", "host"].edge_index = torch.stack(
            [torch.cat([fid, fid]), torch.cat([si_t, di_t])], dim=0
        )
        d["flow", "to", "service"].edge_index = torch.stack([fid, svi_t], dim=0)
        d = ToUndirected()(d)
        d.window = str(pd.Timestamp(windows[wi]))
        d.n = int(n)
        d.n_flows = int(n)
        d.n_hosts = int(h)
        d.n_services = int(s)
        d.split = str(split_labels[wi])
        d.host_ips = [str(x) for x in fa["hosts"]]
        d.service_keys = [str(x) for x in fa["services"]]
        d["flow"].src_host = si_t
        d["flow"].dst_host = di_t
        d.host_talks_to = torch.stack(
            [torch.from_numpy(fa["hh_src"]), torch.from_numpy(fa["hh_dst"])], dim=0
        )
        graphs.append(d)
        n_host_total += h
        n_svc_total += s
        n_hh_total += len(fa["hh_src"])
        if (wi + 1) % 200 == 0 or wi + 1 == n_win:
            print(f"[graphs] {wi+1}/{n_win} ({time.time()-t0:.1f}s)", flush=True)

    # invariants on a sample covering first/middle/last and smallest/largest
    sizes = np.array([int(g["flow"].num_nodes) for g in graphs])
    sample_idx = sorted(set([0, n_win // 2, n_win - 1, int(np.argmin(sizes)), int(np.argmax(sizes))]))
    for gi in sample_idx:
        g = graphs[gi]
        n = int(g["flow"].num_nodes)
        assert tuple(g["flow"].x.shape) == (n, FEAT_DIM)
        assert tuple(g["host"].x.shape) == (g["host"].num_nodes, HOST_DIM)
        assert tuple(g["service"].x.shape) == (g["service"].num_nodes, SVC_DIM)
        he = g["flow", "to", "host"].edge_index
        se = g["flow", "to", "service"].edge_index
        assert he.shape == (2, 2 * n) and se.shape == (2, n)
        assert torch.equal(he[1, :n], g["flow"].src_host)
        assert torch.equal(he[1, n:], g["flow"].dst_host)
        assert int(he[1].max()) < g["host"].num_nodes
        assert int(se[1].max()) < g["service"].num_nodes
        assert torch.isfinite(g["flow"].x).all() and torch.isfinite(g["host"].x).all() and torch.isfinite(g["service"].x).all()
        assert len(set(g.host_ips)) == g["host"].num_nodes
        assert len(set(g.service_keys)) == g["service"].num_nodes
        assert bool(((g.host_talks_to[0] * g["host"].num_nodes + g.host_talks_to[1]).unique().numel()) == g.host_talks_to.shape[1])
    print("graph invariants ok", flush=True)

    # 7) save graphs + scaler + split csv
    t0 = time.time()
    graphs_path = out / "cicids2017_normal_only_graphs.pt"
    torch.save(graphs, graphs_path)
    np.savez(
        out / "scaler.npz",
        flow_mu=f_mu, flow_sd=f_sd, host_mu=h_mu, host_sd=h_sd, svc_mu=s_mu, svc_sd=s_sd,
        host6_mu=h6_mu, host6_sd=h6_sd, svc6_mu=s6_mu, svc6_sd=s6_sd,
        clip=np.float32(CLIP), feat_dim=np.int32(FEAT_DIM),
    )
    split_df = pd.DataFrame({
        "window_1min": windows,
        "split": split_labels,
        "n_flows": flow_per_window.astype(int),
        "n_hosts": [int(g.n_hosts) for g in graphs],
        "n_services": [int(g.n_services) for g in graphs],
        "day": windows.strftime("%Y-%m-%d"),
    })
    split_df.to_csv(out / "window_split_normal.csv", index=False)
    print(f"[saved] {graphs_path} ({graphs_path.stat().st_size/1e6:.0f} MB) in {time.time()-t0:.1f}s", flush=True)
    sha = {
        "graphs_pt": sha256_file(graphs_path),
        "scaler_npz": sha256_file(out / "scaler.npz"),
        "window_split_csv": sha256_file(out / "window_split_normal.csv"),
    }

    # 8) validation: VGAE forward check (no training)
    if args.skip_vgae_check:
        vgae_check = {"skipped": True}
    else:
        try:
            vgae_check = vgae_compat_check(graphs)
            if temporal_check.get("columns_equal_existing_pkl"):
                temporal_check["columns_equal_vgae_proto"] = True
            print("VGAE compatibility check ok", flush=True)
        except Exception as e:  # noqa: BLE001
            vgae_check = {"error": f"{type(e).__name__}: {e}"}
            print("VGAE check FAILED:", vgae_check, flush=True)

    # 9) summary
    all_ids = np.arange(len(meta))
    hl = [int(g.n_hosts) for g in graphs]
    sl = [int(g.n_services) for g in graphs]
    hh_l = [int(g.host_talks_to.shape[1]) for g in graphs]

    def per_split(k):
        idx = np.flatnonzero(split_labels == k)
        return {
            "windows": int(len(idx)),
            "flows": int(flow_per_window[idx].sum()),
            "host_nodes": int(sum(hl[i] for i in idx)),
            "service_nodes": int(sum(sl[i] for i in idx)),
            "flow_host_edges": int(2 * flow_per_window[idx].sum()),
            "flow_service_edges": int(flow_per_window[idx].sum()),
            "host_talks_to_edges": int(sum(hh_l[i] for i in idx)),
            "first_window": str(pd.Timestamp(windows[idx[0]])) if len(idx) else None,
            "last_window": str(pd.Timestamp(windows[idx[-1]])) if len(idx) else None,
            "days": pd.Series(windows[idx].strftime("%Y-%m-%d")).value_counts().sort_index().to_dict(),
        }

    # alternative split suggestions
    min20 = flow_per_window >= 20
    n20 = int(min20.sum())
    tr20, va20 = int(n20 * 0.70), int(n20 * 0.15)
    day = windows.strftime("%Y-%m-%d").to_numpy()
    day_holdout = {}
    for d in sorted(set(day)):
        m = day == d
        day_holdout[d] = {"windows": int(m.sum()), "flows": int(flow_per_window[m].sum())}

    day_split = {
        "method": "day holdout: train=2017-07-03..05, val=2017-07-06, test=2017-07-07",
        "train": {d: day_holdout[d] for d in ["2017-07-03", "2017-07-04", "2017-07-05"] if d in day_holdout},
        "val": {d: day_holdout[d] for d in ["2017-07-06"] if d in day_holdout},
        "test": {d: day_holdout[d] for d in ["2017-07-07"] if d in day_holdout},
    }
    for part in ["train", "val", "test"]:
        day_split[part] = {
            "windows": int(sum(v["windows"] for v in day_split[part].values())),
            "flows": int(sum(v["flows"] for v in day_split[part].values())),
            "days": list(day_split[part].keys()),
        }

    # existing graphs overlap check
    existing_split = Path(EXPERIMENTS) / "window_graphs_6class" / "window_split_6class.csv"
    existing_info = {}
    if existing_split.exists():
        ex = pd.read_csv(existing_split)
        ex_set = set(pd.to_datetime(ex["window_1min"]).astype(str))
        our_set = set(windows.astype(str))
        existing_info = {
            "existing_graph_dir": str(Path(EXPERIMENTS) / "window_graphs_6class"),
            "existing_windows": int(len(ex_set)),
            "overlap_with_pure_normal_windows": int(len(ex_set & our_set)),
            "can_derive_by_filtering_normal_flows": bool(len(ex_set & our_set) > 0),
            "note": "existing 307 graphs are mixed (attack>=20 & normal>=20); zero overlap with pure-normal windows, so rebuilt from clean CSVs",
        }

    summary = {
        "dataset": "CICIDS2017 pure-normal 1-min window hetero graphs (normal-only VGAE pretraining source)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scripts": {
            "builder": str(REPO / "lab" / "build_cicids_normal_only_graphs.py"),
            "temporal_reuse_reference": str(Path(EXPERIMENTS) / "window_graphs_7class" / "temporal_features.pkl"),
            "vgae_proto": str(REPO / "lab" / "vgae_anomaly_proto.py"),
        },
        "source": {
            "clean_dir": str(clean_dir),
            "clean_files": [Path(p).name for p in files],
            "clean_flows_total": int(total_rows),
            "reference_windows_csv": str(clean_dir / "windows_1min.csv"),
        },
        "counts": {
            "all_windows": int(len(counts)),
            "mixed_windows": int((counts["attack_flows"] > 0).sum()),
            "pure_normal_windows": int(len(pure)),
            "pure_normal_flows": int(pure["flows"].sum()),
            "min_flows_filter": int(args.min_flows),
            "windows_built": int(n_win),
            "flows_built": int(len(meta)),
            "windows_by_min_flows": {
                "ge20": int((pure["flows"] >= 20).sum()),
                "ge40": int((pure["flows"] >= 40).sum()),
                "le100": int((pure["flows"] <= 100).sum()),
                "le200": int((pure["flows"] <= 200).sum()),
            },
            "flows_per_window": stat_dict(flow_per_window),
            "by_day": {
                str(d): {"windows": int((day == d).sum()), "flows": int(flow_per_window[day == d].sum())}
                for d in sorted(set(day))
            },
        },
        "files": {
            "graphs": str(graphs_path),
            "graphs_size_mb": round(graphs_path.stat().st_size / 1e6, 1),
            "scaler": str(out / "scaler.npz"),
            "split_csv": str(out / "window_split_normal.csv"),
            "summary": str(out / "summary.json"),
            "sha256": sha,
        },
        "graph_schema": {
            "node_types": ["flow", "host", "service"],
            "flow_x_dim": FEAT_DIM,
            "flow_features": {"raw_76": MODEL_FEATURES, "temporal_23": TCOLS},
            "temporal_log1p_columns": [TCOLS[i] for i in LOG_TCOLS],
            "host_x_dim": HOST_DIM,
            "host_features": [
                "out_cnt/N", "in_cnt/N", "log1p(out_cnt)", "log1p(in_cnt)",
                "n_out_services", "n_in_services", "is_source", "is_sink",
            ],
            "service_x_dim": SVC_DIM,
            "service_features": ["log1p(dst_port)", "protocol"],
            "optional_sixclass_compat": {
                "host.x_sixclass": ["log1p(deg)", "deg"],
                "service.x_sixclass": ["log1p(dst_port)", "protocol", "log1p(sdeg)"],
                "note": "standardised with train-normal stats, no clip; provided only for comparability with window_graphs_6class",
            },
            "stored_edge_types": [
                ["flow", "to", "host"], ["flow", "to", "service"],
                ["host", "rev_to", "flow"], ["service", "rev_to", "flow"],
            ],
            "canonical_edges": {
                "flow_to_host": "2N (first N = source-host incidence, next N = destination-host incidence)",
                "flow_to_service": "N",
                "host_talks_to": "unique (src_host, dst_host) pairs, attribute `host_talks_to` (not an edge type)",
            },
            "vgae_relation_mapping": {
                "flow_from_host": "flow -> flow.src_host",
                "flow_to_host": "flow -> flow.dst_host",
                "flow_uses": "flow -> flow_to_service edge destination",
                "host_talks_to": "host_talks_to attribute",
            },
            "attributes": ["window", "n", "n_flows", "n_hosts", "n_services", "split", "host_ips", "service_keys", "host_talks_to", "flow.src_host", "flow.dst_host"],
            "labels": "none stored; every flow in every graph is Normal (pure-normal by construction)",
            "window_key": "full datetime string YYYY-MM-DD HH:MM:SS (no HH:MM collisions)",
        },
        "normalization": {
            "protocol": "VGAE FeatureScaler semantics: per node type, mu/sd fit on suggested train split only, sd<1e-8 -> 1.0, clip ±8",
            "fit_on": "suggested train split (chronological first 70% of pure-normal windows)",
            "train_windows": int(n_train),
            "train_flows": int(n_train_flows),
            "clip": CLIP,
            "sd_floor": SD_FLOOR,
            "constant_flow_dims": [
                {"index": int(i), "name": MODEL_FEATURES[i] if i < len(MODEL_FEATURES) else TCOLS[i - len(MODEL_FEATURES)]}
                for i in constant_dims
            ],
            "clip_fraction_per_dim": {
                "flow": {str(i): round(float(clipped_flow[i]) / len(meta), 6) for i in range(FEAT_DIM) if clipped_flow[i] > 0},
                "host": {str(i): round(float(clipped_host[i]) / n_host_total, 6) for i in range(HOST_DIM) if clipped_host[i] > 0},
                "service": {str(i): round(float(clipped_svc[i]) / n_svc_total, 6) for i in range(SVC_DIM) if clipped_svc[i] > 0},
            },
            "existing_mixed_scaler_reused": False,
            "why_not": "scaler_6class.npz was fit on mixed windows incl. attack flows (docs/70 S7); normal-only source scaler keeps attack statistics out of pretraining. Temporal feature definitions/order are reused and verified.",
        },
        "split_suggestion": {
            "primary": {
                "name": "chronological_70_15_15",
                "method": "sort pure-normal windows by full datetime; first 70% train, next 15% val, last 15% test (used to fit the saved scaler)",
                "train": per_split("train"),
                "val": per_split("val"),
                "test": per_split("test"),
            },
            "alternatives": {
                "min_flows_ge20_chronological_70_15_15": {
                    "note": "drop the 8 windows with <20 flows (1,926 left); chronological 70/15/15",
                    "windows": n20,
                    "flows": int(flow_per_window[min20].sum()),
                    "train_windows": tr20, "val_windows": va20, "test_windows": n20 - tr20 - va20,
                },
                "day_holdout": day_split,
                "leave_one_day_out": {"by_day": day_holdout, "note": "5 folds, each day held out once; days differ in size"},
                "vm_scale_subsampling": {
                    "materialized": False,
                    "note": "CICIDS normal windows are ~10x larger than VM windows (median 725 vs 35-76 flows). For VM-matched pretraining, subsample 50-100 flows per window (e.g. 5 x 64-flow subgraphs per window ~ 9,670 graphs) or rerun builder with --min-flows plus subsampling. Current graphs keep all flows.",
                },
            },
            "scaler_coupled_to_primary_split": True,
            "note": "g.split stores the primary split. The saved x is standardised with the train split above; if you use another split, refit on raw features (rerun builder) rather than reusing these x blindly.",
        },
        "stats": {
            "nodes_per_graph": {
                "flow": stat_dict(flow_per_window),
                "host": stat_dict(hl),
                "service": stat_dict(sl),
            },
            "edges_per_graph": {
                "flow_to_host": stat_dict(2 * flow_per_window),
                "flow_to_service": stat_dict(flow_per_window),
                "host_talks_to": stat_dict(hh_l),
                "stored_edge_index_total": stat_dict(2 * (2 * flow_per_window + flow_per_window + hh_l)),
            },
            "node_totals": {"flow": int(len(meta)), "host": int(n_host_total), "service": int(n_svc_total)},
            "edge_totals": {
                "flow_to_host": int(2 * len(meta)),
                "flow_to_service": int(len(meta)),
                "host_talks_to": int(n_hh_total),
                "stored_edge_index_total": int(2 * (2 * len(meta) + len(meta) + n_hh_total)),
            },
            "flows_by_split": {k: int(flow_per_window[split_labels == k].sum()) for k in ["train", "val", "test"]},
        },
        "validation": {
            "windows_match_windows_1min_csv": bool(ref_check["windows_match_windows_1min_csv"]),
            "all_window_counts_match": bool(ref_check["all_window_counts_match"]),
            "all_flows_is_attack_zero": True,
            "features_finite": True,
            "temporal_features_no_nan": True,
            "graph_invariants_checked": True,
            "temporal_reuse_check": temporal_check,
            "existing_mixed_graphs": existing_info,
            "vgae_compat": vgae_check,
        },
        "caveats": [
            "Pure-normal = zero attack-labelled flows in the 1-min window; all 1,934 windows / 1,694,593 flows match docs/69 and windows_1min.csv exactly.",
            "Temporal features are causal and computed over the FULL clean timeline (attack minutes included as history), same convention as existing temporal_features.pkl. No labels enter the features; a normal window after an attack minute can carry elevated history counts.",
            "The existing temporal_features.pkl covers only the 307 mixed windows (731,174 rows); it was reused for definitions/order and cross-checked, not for rows. Existing 307 mixed graphs have zero window overlap with these pure-normal windows.",
            "Normal graphs are much larger than VM graphs (median 725 vs 35-76 flows). This is a domain/size shift for VM pretraining; subsample 50-100 flows/window before VM-matched pretraining (docs/69/70).",
            "Small windows are included (min 1 flow; 59 windows <=100 flows, 8 windows <20 flows). Filter by g.n or --min-flows if unstable.",
            "Host features are structural counts only (no IP value); IPs are topology/bipartite incidence only. Service = dst_port|protocol. No attacker IP or label exists in this dataset by construction.",
            "Scaler is fit on the suggested chronological train split only (first 70%); existing mixed-window scaler was deliberately not reused. If using another split, rerun/refit.",
            "No attack labels are stored. For source-domain attack evaluation use the existing 307 mixed-window graphs (window_graphs_6class), not this dataset.",
            "CICIDS2017 is a 2017 lab capture; normal-only pretraining is a source-domain prior and does not replace VM normal baselines (docs/66/69/70).",
        ],
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print("=" * 70, flush=True)
    print(f"n_windows={n_win} n_flows={len(meta)} graph_file={graphs_path}", flush=True)
    print(f"node totals: flow={len(meta)} host={n_host_total} service={n_svc_total}", flush=True)
    print(f"edge totals: flow_host={2*len(meta)} flow_service={len(meta)} host_talks_to={n_hh_total}", flush=True)
    print(f"temporal reuse check: {temporal_check.get('all_match')} ; vgae compat: {vgae_check.get('all_finite', vgae_check)}", flush=True)
    print(f"total time {time.time()-t_start:.1f}s ; summary -> {out/'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
