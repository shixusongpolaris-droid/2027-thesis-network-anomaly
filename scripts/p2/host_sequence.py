#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 129 — independent per-window host history replay and key/mapping helpers.

No model is imported or trained here.  The history is a 60-minute ring buffer
indexed by the stable source-host key; every segment resets all state.  The
count for minute t is read into history before it is written (t-60..t-1 only).
No label, activity, supervision mask, target flag, local host index or current
count is used as a sequence value.
"""
from __future__ import annotations

import gc
import hashlib
import json
import pickle
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HISTORY_LEN = 60


def require(ok: Any, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_int32(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array, dtype="<i4")
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


class HostHistoryBuffer:
    """Per-segment stable-host ring buffers (last 60 minutes, including zeros)."""

    def __init__(self, length: int = HISTORY_LEN):
        self.length = int(length)
        self._state: Dict[str, deque] = {}

    def history(self, host: str) -> List[int]:
        d = self._state.get(str(host))
        return [0] * self.length if d is None else list(d)

    def advance(self, observed: Mapping[str, int], export_hosts: Iterable[str] = ()) -> Dict[str, List[int]]:
        """Read export histories before writing the current minute."""
        hosts = [str(h) for h in export_hosts]
        out = {h: self.history(h) for h in hosts}
        # Advance existing hosts by one minute; observed hosts overwrite the new
        # last slot, unobserved hosts keep the appended zero.
        for h in list(self._state.keys()):
            self._state[h].append(0)
        for h, n in observed.items():
            h = str(h); n = int(n)
            require(n > 0, "observed count must be positive")
            if h in self._state:
                self._state[h][-1] = n
            else:
                # A first observation at t has left-padded zeros, then n at t.
                self._state[h] = deque([0] * (self.length - 1) + [n], maxlen=self.length)
        return out


def load_grid(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_pairs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def validate_grid(grid: pd.DataFrame, folds: pd.DataFrame) -> Dict[str, Any]:
    need = ["window_key", "session", "fold", "window_start", "segment_id", "seg_index", "seg_len",
            "is_target", "observed", "empty_window", "n_obs"]
    require(all(c in grid.columns for c in need), "grid missing required columns")
    require(len(grid) == 1481, f"grid rows {len(grid)} != 1481")
    require(grid["window_key"].is_unique, "grid window_key not unique")
    require(not grid.duplicated(["session", "window_start"]).any(), "grid session/window_start duplicated")
    merged = grid.merge(folds, on=["session", "window_start", "fold"], how="left", validate="1:1", indicator=True)
    require(len(merged) == len(grid) and (merged["_merge"] == "both").all(), "grid/folds mismatch")
    require(int((grid["n_obs"] < 0).sum()) == 0, "negative grid n_obs")
    require(np.array_equal(grid["observed"].to_numpy(bool), (grid["n_obs"].to_numpy(int) > 0)),
            "observed != n_obs>0")
    require(np.array_equal(grid["empty_window"].to_numpy(bool), (grid["n_obs"].to_numpy(int) == 0)),
            "empty_window != n_obs==0")
    require(int(grid["segment_id"].nunique()) == 12, "segment count")
    require(int(grid["is_target"].sum()) == 301, "target windows")
    require(int(grid["observed"].sum()) == 1480, "observed windows")
    require(int((grid["observed"] & ~grid["is_target"]).sum()) == 1179, "non-target observed")
    require(int(grid["empty_window"].sum()) == 1, "empty windows")
    segment_stats = {}
    for sid, z in grid.groupby("segment_id", sort=True):
        z = z.sort_values("seg_index")
        require(str(sid).isdigit(), "segment_id not numeric")
        require(z["fold"].nunique() == 1 and z["session"].nunique() == 1, f"segment {sid} fold/session")
        require(z["seg_index"].tolist() == list(range(len(z))), f"segment {sid} seg_index continuity")
        require(int(z["seg_len"].iloc[0]) == len(z), f"segment {sid} seg_len")
        ts = pd.to_datetime(z["window_start"])
        if len(ts) > 1:
            require(ts.diff().dropna().eq(pd.Timedelta("1min")).all(), f"segment {sid} minute continuity")
        segment_stats[str(int(sid))] = {"rows": len(z), "fold": str(z["fold"].iloc[0]),
                                        "session": str(z["session"].iloc[0]),
                                        "targets": int(z["is_target"].sum())}
    return {"rows": 1481, "segments": 12, "targets": 301, "observed": 1480,
            "non_target_observed": 1179, "empty": 1, "segment_stats": segment_stats}


def validate_pairs(grid: pd.DataFrame, pairs: pd.DataFrame) -> Dict[str, Any]:
    need = ["segment_id", "seg_index", "window_key", "session", "fold", "host", "n_obs", "is_target"]
    require(all(c in pairs.columns for c in need), "pairs missing required columns")
    require(len(pairs) == 111910, f"pair rows {len(pairs)} != 111910")
    require(pairs["host"].notna().all(), "pair host missing")
    require((pairs["n_obs"] > 0).all(), "pair n_obs must be positive")
    require(pairs["n_obs"].map(lambda x: int(x) == x).all(), "pair n_obs not integer")
    require(not pairs.duplicated(["window_key", "host"]).any(), "duplicate window_key+host")
    g = grid[["segment_id", "seg_index", "window_key", "session", "fold", "is_target", "n_obs"]].rename(
        columns={"n_obs": "grid_n_obs"})
    m = pairs.merge(g, on=["segment_id", "seg_index", "window_key", "session", "fold"], how="left",
                    validate="many_to_one", indicator=True)
    require(len(m) == len(pairs) and (m["_merge"] == "both").all(), "pair window/fold/session mismatch")
    if "is_target_y" in m.columns:
        require(np.array_equal(m["is_target_x"].to_numpy(bool), m["is_target_y"].to_numpy(bool)),
                "pair is_target mismatch")
    sums = pairs.groupby("window_key", sort=False)["n_obs"].sum()
    grid_sum = grid.set_index("window_key")["n_obs"]
    for w, n in grid_sum.items():
        got = int(sums.get(w, 0))
        require(got == int(n), f"window n_obs sum mismatch at {w}: pairs {got} grid {int(n)}")
    require(int(pairs.loc[pairs["is_target"], "n_obs"].sum()) == 837374, "target pair n_obs sum")
    require(int(pairs.loc[~pairs["is_target"], "n_obs"].sum()) == 983117, "non-target pair n_obs sum")
    target_rows = pairs[pairs["is_target"]]
    require(len(target_rows) == 28932, "target host-window rows")
    require(int(target_rows["n_obs"].sum()) == 837374, "target rows total")
    return {"pair_rows": len(pairs), "pair_n_obs": int(pairs["n_obs"].sum()),
            "target_rows": int(len(target_rows)), "target_n_obs": int(target_rows["n_obs"].sum()),
            "non_target_n_obs": int(pairs.loc[~pairs["is_target"], "n_obs"].sum())}


def target_row_table(grid: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Internal target-row table (contains host only in memory; callers must not serialize it)."""
    p = pairs[pairs["is_target"]].copy()
    p["segment_id"] = p["segment_id"].astype(int)
    p["seg_index"] = p["seg_index"].astype(int)
    p["host"] = p["host"].astype(str)
    p = p.sort_values(["segment_id", "seg_index", "host"], kind="stable").reset_index(drop=True)
    p["history_row"] = np.arange(len(p), dtype=np.int64)
    return p


def target_keys_from_pairs(pairs: pd.DataFrame) -> List[Tuple[int, int, str, str]]:
    p = pairs[pairs["is_target"]]
    return sorted([(int(s), int(i), str(w), str(h))
                   for s, i, w, h in p[["segment_id", "seg_index", "window_key", "host"]].itertuples(index=False, name=None)],
                  key=lambda x: (x[0], x[1], x[2], x[3]))


def validate_target_order(target_rows: pd.DataFrame, pairs: pd.DataFrame) -> Dict[str, Any]:
    keys = [(int(r.segment_id), int(r.seg_index), str(r.window_key), str(r.host))
            for r in target_rows.itertuples(index=False)]
    expected = target_keys_from_pairs(pairs)
    require(keys == expected, "target row order/keys do not match sorted target combinations")
    require(int(target_rows["history_row"].iloc[0]) == 0 and
            list(target_rows["history_row"]) == list(range(len(target_rows))), "history_row not 0..n-1")
    return {"rows": len(keys), "sorted_by": ["segment_id_numeric", "seg_index_numeric", "host_lexicographic"]}


def replay_histories(grid: pd.DataFrame, pairs: pd.DataFrame, history_len: int = HISTORY_LEN) -> Dict[str, Any]:
    """Streaming ring-buffer replay over every grid window (including empty/non-target)."""
    g = grid.sort_values(["segment_id", "seg_index", "window_key"], kind="stable").reset_index(drop=True)
    p = pairs.copy()
    p["window_key"] = p["window_key"].astype(str)
    p["host"] = p["host"].astype(str)
    pair_maps: Dict[str, Dict[str, int]] = {}
    for w, z in p.groupby("window_key", sort=False):
        pair_maps[str(w)] = {str(h): int(n) for h, n in zip(z["host"], z["n_obs"])}
    target_rows = target_row_table(grid, p)
    target_hosts: Dict[str, List[str]] = {}
    for w, z in target_rows.groupby("window_key", sort=False):
        target_hosts[str(w)] = sorted(z["host"].astype(str).tolist())
    raw_by_key: Dict[Tuple[str, str], List[int]] = {}
    for sid, z in g.groupby("segment_id", sort=True):
        buf = HostHistoryBuffer(history_len)
        for row in z.sort_values("seg_index", kind="stable").itertuples(index=False):
            w = str(row.window_key)
            export = target_hosts.get(w, []) if bool(row.is_target) else []
            got = buf.advance(pair_maps.get(w, {}), export)
            if export:
                for h in export:
                    raw_by_key[(w, h)] = got[h]
    keys = target_keys_from_pairs(p)
    require(len(keys) == len(target_rows), "target row count mismatch")
    raw = np.stack([raw_by_key[(w, h)] for _, _, w, h in keys], axis=0).astype("<i4")
    sorted_counts = np.sort(raw, axis=1).astype("<i4")
    # target_rows is already in the required sorted order; align its keys.
    ordered = target_rows.set_index(["segment_id", "seg_index", "window_key", "host"]).loc[
        pd.MultiIndex.from_tuples([(s, i, w, h) for s, i, w, h in keys],
                                  names=["segment_id", "seg_index", "window_key", "host"])].reset_index()
    ordered["history_row"] = np.arange(len(ordered), dtype=np.int64)
    validate_target_order(ordered, p)
    lookup = {(str(w), str(h)): int(i) for i, (w, h) in enumerate(zip(ordered["window_key"], ordered["host"]))}
    return {"raw": raw, "sorted_counts": sorted_counts, "target_rows": ordered, "lookup": lookup,
            "keys": keys, "observed_grid_rows": len(g), "history_len": int(history_len)}


def stats_for_index(raw: np.ndarray, sorted_counts: np.ndarray, index: Optional[np.ndarray] = None) -> Dict[str, Any]:
    r = raw if index is None else raw[index]
    s = sorted_counts if index is None else sorted_counts[index]
    nz = (r > 0).sum(axis=1)
    return {"rows": int(len(r)), "valid": int((nz > 0).sum()), "cold": int((nz == 0).sum()),
            "at_least_two_active": int((nz >= 2).sum()),
            "differs_from_sorted": int((r != s).any(axis=1).sum())}


def fingerprints(raw: np.ndarray, sorted_counts: np.ndarray, oof_mapping: np.ndarray) -> Dict[str, Any]:
    require(raw.shape == (28932, HISTORY_LEN), f"raw shape {raw.shape}")
    require(sorted_counts.shape == raw.shape, "sorted shape")
    require(oof_mapping.shape == (704192,) and oof_mapping.min() >= 0, "oof mapping shape/range")
    return {"shape": [int(raw.shape[0]), int(raw.shape[1])],
            "counts_sha256": sha256_int32(raw),
            "sorted_sha256": sha256_int32(sorted_counts),
            "oof_to_history_sha256": sha256_int32(oof_mapping)}


def validate_graph_host_mapping(g: Mapping[str, Any], target_counts: Mapping[Tuple[str, str], int],
                                lookup: Mapping[Tuple[str, str], int]) -> Dict[str, Any]:
    w = str(g["window_key"])
    host_keys = np.asarray(g["host_keys"], dtype=object)
    src = host_keys[np.asarray(g["src_idx"], dtype=int)]
    cnt = Counter(str(h) for h in src)
    expected = {str(h): int(n) for (win, h), n in target_counts.items() if str(win) == w}
    require(dict(cnt) == expected, f"graph host ownership/count mismatch at window {w}")
    require(all((w, str(h)) in lookup for h in cnt), f"graph host missing from target history lookup at window {w}")
    return {"window_key": w, "flow_nodes": int(len(src)), "distinct_source_hosts": int(len(cnt))}


def validate_graph_supervision(g: Mapping[str, Any], fold: str, oof_by_window: Mapping[str, pd.DataFrame],
                               lookup: Mapping[Tuple[str, str], int]) -> Dict[str, Any]:
    w = str(g["window_key"])
    v = oof_by_window.get(w)
    require(v is not None and len(v) > 0, f"OOF rows missing for window {w}")
    scope = str(g.get("scope", ""))
    if "val" in scope:
        require(v["fold"].astype(str).eq(fold).all(), f"val fold mismatch at window {w}")
    elif "fit" in scope or "train" in scope:
        require((~v["fold"].astype(str).eq(fold)).all(), f"fit fold mismatch at window {w}")
    else:
        raise RuntimeError(f"unknown graph scope at window {w}: {scope!r}")
    flow_keys = list(g["flow_keys"])
    sup = np.asarray(g["supervised"], dtype=bool)
    ix = v["node_index"].to_numpy(dtype=int)
    require(np.array_equal(np.sort(ix), np.flatnonzero(sup)), f"supervised node_index mismatch at window {w}")
    got_keys = [tuple(flow_keys[i]) for i in ix]
    want_keys = list(zip(v["session"].astype(str), v["record"].astype(int)))
    require(got_keys == want_keys, f"supervision key mismatch/order at window {w}")
    src = np.asarray(g["host_keys"], dtype=object)[np.asarray(g["src_idx"], dtype=int)]
    for i, key in zip(ix, want_keys):
        h = str(src[i])
        require((w, h) in lookup, f"supervised row missing history mapping at window {w}")
    return {"window_key": w, "supervised_rows": int(len(ix))}


def load_oof_manifest(path: Path) -> pd.DataFrame:
    oof = pd.read_csv(path).sort_values("oof_order", kind="stable").reset_index(drop=True)
    require(len(oof) == 704192 and not oof.duplicated(["session", "record"]).any(), "oof manifest rows/keys")
    require(oof["oof_order"].is_unique, "oof_order not unique")
    return oof


def scan_prepared_mapping(pkl_path: Path, fold: str, oof: pd.DataFrame,
                          target_counts: Mapping[Tuple[str, str], int],
                          lookup: Mapping[Tuple[str, str], int]) -> Dict[str, Any]:
    """Read actual prepared fit/val graphs and build the supervised-row history map."""
    with Path(pkl_path).open("rb") as f:
        pkl = pickle.load(f)
    require(str(pkl.get("fold")) == str(fold), f"pkl fold mismatch for {pkl_path.name}")
    oof_by_window = {str(w): z for w, z in oof.groupby("window_key", sort=False)}
    oof_min = int(oof["oof_order"].min())
    mapping = np.full(len(oof), -1, dtype="<i4")
    seen = set()
    fit_keys: set = set()
    val_keys: set = set()
    nodes = 0
    supervised = 0
    graph_count = 0
    window_count = 0
    for key in ("graphs_fit", "graphs_val"):
        for g in pkl[key]:
            w = str(g["window_key"])
            require(w not in seen, f"duplicate prepared window {w}")
            seen.add(w)
            window_count += 1
            is_val = key == "graphs_val"
            v = oof_by_window.get(w)
            require(v is not None, f"OOF window missing {w}")
            require(bool(v["fold"].astype(str).eq(fold).all()) == is_val, f"prepared fold/window mismatch {w}")
            # Actual host ownership/counts and supervision keys, not just the manifest.
            validate_graph_host_mapping(g, target_counts, lookup)
            sup = np.asarray(g["supervised"], dtype=bool)
            flow_keys = list(g["flow_keys"])
            ix = v["node_index"].to_numpy(dtype=int)
            require(np.array_equal(np.sort(ix), np.flatnonzero(sup)), f"node_index/supervised mismatch {w}")
            got_keys = [tuple(flow_keys[i]) for i in ix]
            want_keys = list(zip(v["session"].astype(str), v["record"].astype(int)))
            require(got_keys == want_keys, f"supervised key mismatch/order {w}")
            src = np.asarray(g["host_keys"], dtype=object)[np.asarray(g["src_idx"], dtype=int)]
            rows = [int(lookup[(w, str(src[i]))]) for i in ix]
            pos = v["oof_order"].to_numpy(dtype=int) - oof_min
            require(pos.min() >= 0 and pos.max() < len(mapping), f"oof_order range {w}")
            mapping[pos] = np.asarray(rows, dtype="<i4")
            kset = set(got_keys)
            if is_val:
                val_keys |= kset
            else:
                fit_keys |= kset
            nodes += len(flow_keys)
            supervised += int(sup.sum())
            graph_count += 1
    require(len(seen) == 301 and graph_count == 301, "prepared graph count")
    require(int((mapping < 0).sum()) == 0, "unfilled mapping")
    require(len(fit_keys & val_keys) == 0, "prepared fit/val supervised key intersection")
    expected_val = set(zip(oof.loc[oof["fold"].astype(str) == fold, "session"].astype(str),
                           oof.loc[oof["fold"].astype(str) == fold, "record"].astype(int)))
    expected_fit = set(zip(oof.loc[oof["fold"].astype(str) != fold, "session"].astype(str),
                           oof.loc[oof["fold"].astype(str) != fold, "record"].astype(int)))
    require(val_keys == expected_val, "actual val supervised keys != OOF")
    require(fit_keys == expected_fit, "actual fit supervised keys != OOF")
    out = {"fold": fold, "graphs": graph_count, "windows": len(seen), "nodes": int(nodes),
           "supervised": int(supervised), "fit_supervised": len(fit_keys), "val_supervised": len(val_keys),
           "fit_val_intersection": len(fit_keys & val_keys),
           "fit_matches_oof_other_fold": True, "val_matches_oof_fold": True}
    metadata = {"mapping": mapping, "info": out}
    del pkl, oof_by_window
    gc.collect()
    return metadata


def build_oof_history_mapping(prepared_dir: Path, oof_manifest_path: Path,
                              target_counts: Mapping[Tuple[str, str], int],
                              lookup: Mapping[Tuple[str, str], int]) -> Dict[str, Any]:
    oof = load_oof_manifest(oof_manifest_path)
    maps = {}
    infos = {}
    for fold in ("fold_a", "fold_b"):
        rec = scan_prepared_mapping(Path(prepared_dir) / f"fold_{fold}_prepared.pkl", fold, oof,
                                    target_counts, lookup)
        maps[fold] = rec["mapping"]; infos[fold] = rec["info"]
    require(np.array_equal(maps["fold_a"], maps["fold_b"]), "mapping differs between two prepared caches")
    mapping = maps["fold_a"].astype("<i4")
    return {"mapping": mapping, "per_fold": infos, "oof": oof}


def against_strict_v2(lookup: Mapping[Tuple[str, str], int], raw: np.ndarray,
                      cache_dir: Path = Path("results/p2/m2_strict_v2_foldcache_20261230_1326")) -> Dict[str, Any]:
    out = {}
    for fold in ("fold_a", "fold_b"):
        path = Path(cache_dir) / f"fold_{fold}_graphs_val.pkl"
        with path.open("rb") as f:
            graphs = pickle.load(f)
        bad15 = bad60 = 0
        n = 0
        for g in graphs:
            w = str(g["window_key"])
            src = np.asarray(g["host_keys"], dtype=object)[np.asarray(g["src_idx"], dtype=int)]
            rows = [int(lookup[(w, str(h))]) for h in src]
            sh = np.stack([(raw[rows, -k:] > 0).sum(1) for k in (15, 60)], axis=1)
            ref = np.asarray(g["temporal_raw"])[:, -2:]
            bad15 += int((sh[:, 0] != ref[:, 0]).sum())
            bad60 += int((sh[:, 1] != ref[:, 1]).sum())
            n += len(rows)
        out[fold] = {"nodes": int(n), "mismatch15": bad15, "mismatch60": bad60}
        del graphs
        gc.collect()
    return out


def overlap_stats(mapping: np.ndarray, raw: np.ndarray, sorted_counts: np.ndarray, oof: pd.DataFrame) -> Dict[str, Any]:
    require(len(mapping) == len(oof) == 704192, "mapping/oof rows")
    return {"oof": stats_for_index(raw, sorted_counts, mapping),
            "folds": {fold: stats_for_index(raw, sorted_counts,
                                            mapping[oof["fold"].astype(str).to_numpy() == fold])
                      for fold in ("fold_a", "fold_b")}}
