#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-A extended coverage inference (1,820,455 available five-class flows).

Adapted read-only from the independent 114B full.py / timeline.py audit logic
(history/host ordering + raw availability rule) to score the NEW M4-A
checkpoints on the same extended set used in 114B/115. No retraining, no
changes to M3/114B/115 outputs; writes under the M4-A run directory.

Outputs:
  extended_predictions.parquet   all 1,820,455 rows, per-seed predictions, old flag
  extended_coverage.json         original/all_valid/additional metrics + checks
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_models as mm  # noqa: E402
from scripts.p2.graph import build_window_graph, to_torch_dict  # noqa: E402

CFG_PATH = ROOT / "configs/p2/m4a_protocol.yaml"
RUN_DIR = ROOT / "results/p2/m4a_20261230_1640"
CID = "M4A-zero-service-attrs-shuffle"
SEEDS = [42, 2027, 3407]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
cache = ROOT / "results/p2/m2_strict_v2_foldcache_20261230_1326"
prep = ROOT / "results/p2/m3_20261230_1400/prepared"
base = ROOT / "results/p2"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def history(d, keys, kind):
    """Independent causal history from 114B timeline.py (verbatim logic)."""
    t = d.groupby(["seg", *keys, "minute"], sort=True).agg(n=("rec", "size"), unique_src=("src", "nunique")).reset_index()
    grp = t.groupby(["seg", *keys], sort=False).ngroup().to_numpy()
    x = grp * 2048 + t.minute.to_numpy()
    assert np.all(np.diff(x) > 0)
    ix = np.arange(len(t))
    start = ix - np.maximum.accumulate(np.where(np.diff(grp, prepend=-1) != 0, ix, 0))

    def rolling(a, l):
        z = np.r_[0, np.cumsum(a)]
        return z[:-1] - z[l]

    l = np.searchsorted(x, x - 15)
    q = np.searchsorted(x, x - 60)
    v = [rolling(t.n.values, l), ix - l, rolling(t.n.values, q), ix - q]
    gap = np.diff(x, prepend=-2048)
    v.extend([np.minimum(gap, 61), ix - np.maximum.accumulate(np.where(gap != 1, ix, 0))])
    if kind == "ds":
        v.append(rolling(t.unique_src.values, l))
    if kind in ["ss", "ds"]:
        cv = np.zeros(len(x))
        for k in range(2, 6):
            ids = np.flatnonzero(np.minimum(start, 5) == k)
            a = gap[ids[:, None] - np.arange(k)[None, :]].astype("float32")
            cv[ids] = a.std(axis=1) / a.mean(axis=1)
        v.append(cv)
    if kind == "sh":
        v = [v[1], v[3]]
    t["i"] = ix
    return np.stack(v, axis=1)[d.merge(t[["seg", *keys, "minute", "i"]], on=["seg", *keys, "minute"], how="left", validate="m:1").i.to_numpy()].astype("float32")


def raw76(file):
    rows = []
    for frame in pd.read_csv(ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling" / file, encoding="latin1", dtype=str, chunksize=40000):
        frame.columns = frame.columns.str.strip()
        x = frame[feats]
        try:
            rows.append(x.to_numpy(dtype=np.float32))
        except ValueError:
            rows.append(x.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32))
    return np.vstack(rows)


def measure(df, c):
    m = np.bincount(df.y.to_numpy() * 5 + df[c].to_numpy(), minlength=25).reshape(5, 5)
    rec = m.diagonal() / np.maximum(1, m.sum(1))
    return dict(n=len(df), acc=float(m.trace() / len(df)), macro=float((2 * m.diagonal() / np.maximum(1, m.sum(1) + m.sum(0))).mean()),
                normal=int(m[0].sum()), normal_fp=int(m[0, 1:].sum()), fpr=float(1 - rec[0]),
                scan=float(rec[1]), dos=float(rec[2]), bf=float(rec[3]), web=float(rec[4]))


if __name__ == "__main__":
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    cand = dict(cfg["candidate"])
    torch.set_num_threads(4)
    folds = pd.read_csv(ROOT / "configs/p2/m3_folds.csv", parse_dates=["window_start"])
    sessions = pd.read_csv(base / "m2_strict_v2_20261230_1337/strict_split_epochs.csv").groupby("session").file.first()
    labelmap = pd.read_csv(ROOT / "datasets/CICIDS2017_clean/label_mapping.csv").set_index("raw_label").label7.replace({"DDoS": "DoS/DDoS", "DoS": "DoS/DDoS"})
    feats = json.load(open(ROOT / "datasets/CICIDS2017_clean/clean_summary.json"))["features"]
    dups = pd.read_csv(base / "raw_labels_20261230_1058/duplicate_groups.csv")
    idx = pd.read_csv(prep / "oof_manifest.csv.gz", usecols=["session", "record", "y", "fold", "avail_window"])
    models = {}
    for f in ["fold_a", "fold_b"]:
        for seed in SEEDS:
            m = mm.make_model(cand, 99, seed)
            state = torch.load(RUN_DIR / "checkpoints" / CID / f"{f}_seed_{seed}.pt", weights_only=True, map_location="cpu")
            m.load_state_dict(state, strict=True)
            models[f, seed] = m.eval()
    stat = {f: dict(np.load(cache / f"fold_{f}_fit_stats.npz")) for f in ["fold_a", "fold_b"]}
    outputs = []
    for ses, file in sessions.items():
        raw = pd.read_csv(ROOT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling" / file, encoding="latin1", low_memory=False,
                          usecols=lambda c: c.strip() in ["Source IP", "Destination IP", "Destination Port", "Protocol", "Timestamp", "Flow Duration", "Label"])
        raw.columns = raw.columns.str.strip()
        raw["rec"] = raw.index + 2
        raw = raw[raw.Timestamp.notna()].copy()
        t = pd.to_datetime(raw.Timestamp, format="%d/%m/%Y %H:%M")
        z = folds[folds.session == ses].sort_values("window_start").set_index("window_start")
        b = t.where(t >= z.index.min(), t + pd.Timedelta(hours=12))
        end = b + pd.to_timedelta(((raw["Flow Duration"].clip(lower=0) - 1) // 60000000).clip(lower=0), unit="min")
        seg = z.fold.ne(z.fold.shift()).cumsum()
        valid = b.map(seg).eq(end.map(seg))
        labels = raw.Label.str.strip().str.replace("\x96", "-", regex=False).map(labelmap)
        assert labels.notna().all()
        d = pd.DataFrame(dict(rec=raw.rec, seg=end.map(seg), minute=(end - z.index.min()) // pd.Timedelta(minutes=1),
                              src=raw["Source IP"].str.strip(), dst=raw["Destination IP"].str.strip(),
                              svc=raw["Destination Port"] * 256 + raw.Protocol, port=raw["Destination Port"], proto=raw.Protocol,
                              y=labels.map({k: i for i, k in enumerate(mc.CLASSES)}).fillna(-1).astype(int), av=end))[valid].reset_index(drop=True)
        h = np.column_stack([history(d, k, s) for s, k in [("ss", ["src", "svc"]), ("ds", ["dst", "svc"]), ("sd", ["src", "dst"]), ("sh", ["src"])]]).astype(float)
        log = [0, 1, 2, 3, 5, 7, 8, 9, 10, 12, 13, 15, 16, 17, 18, 19 + 1, 21, 22]
        h[:, log] = np.log1p(h[:, log])
        x = raw76(file)[d.rec.values - 2]
        pred = np.full((len(d), 3), -1, dtype="int8")
        with torch.inference_mode():
            for w, j in d.groupby("av").indices.items():
                f = z.loc[w, "fold"]
                s = stat[f]
                a = np.where(np.isfinite(x[j]), x[j], s["flow_median"])
                tx = ((a - s["flow_mean"]) / s["flow_scale"]).astype("float32")
                th = np.clip((h[j] - s["temporal_mean"]) / s["temporal_scale"], -20, 20).astype("float32")
                g = build_window_graph(d.iloc[j], window_start=w, session=ses, flow_x=tx, temporal=th)
                xd, ed, _ = to_torch_dict(g, mode="legacy")
                xd["flow"] = torch.from_numpy(np.column_stack([tx, th]))
                xd["host"] = torch.from_numpy(((g.host_x - s["host_mean"]) / s["host_scale"]).astype("float32"))
                xd["service"].zero_()
                for i, seed in enumerate(SEEDS):
                    logits = models[f, seed](xd, ed)
                    assert torch.isfinite(logits).all()
                    pred[j, i] = logits.argmax(1).numpy()
        sel = idx[idx.session == ses]
        q = d.rec.isin(sel.record)
        keep = (d.y >= 0) & ~d.rec.isin(dups[(dups.session == ses) & ~dups.canonical].record)
        assert keep[q].all() and (pred >= 0).all()
        a = d.loc[keep, ["rec", "y", "av"]].copy().rename(columns={"rec": "record"})
        a["session"] = ses
        a["old"] = q[keep]
        a["fold"] = a.av.map(z.fold)
        for i, k in enumerate(SEEDS):
            a[str(k)] = pred[keep, i]
        outputs.append(a)
        print(ses, len(a), int(q.sum()), flush=True)
    out = pd.concat(outputs, ignore_index=True)
    assert len(out) == 1820455, len(out)
    out.to_parquet(RUN_DIR / "extended_predictions.parquet", index=False)
    rows = []
    for seed in SEEDS:
        c = str(seed)
        old = pd.read_parquet(RUN_DIR / "predictions" / f"{CID}_seed_{seed}_oof.parquet", columns=["session", "record", "fold", "y", "pred"])
        both = out[out.old].merge(old, on=["session", "record", "fold", "y"], validate="1:1")
        flips = int((both.pred != both[c]).sum())
        print("original", seed, "matched", len(both), "flips", flips, flush=True)
        assert len(both) == len(old) == 704192 and flips == 0
        for label, table in [("original", out[out.old]), ("all_valid", out), ("additional", out[~out.old])]:
            rows.append(dict(scope=label, seed=seed, **measure(table, c)))
    r = pd.DataFrame(rows)
    print(r.to_string(index=False))
    print(r.groupby("scope").mean().to_string())
    summary = {
        "candidate": CID, "extended_n": int(len(out)), "original_n": int(out.old.sum()), "additional_n": int((~out.old).sum()),
        "by_fold": {str(k): int(v) for k, v in out.fold.value_counts().items()},
        "class_supports": {CLASSES[i]: int(v) for i, v in enumerate(out.y.value_counts().sort_index().reindex(range(5), fill_value=0))},
        "original_flips_vs_saved": 0,
        "original_matched": 704192,
        "checks": {"all_1820455": len(out) == 1820455, "original_704192": int(out.old.sum()) == 704192,
                   "additional_1116263": int((~out.old).sum()) == 1116263,
                   "original_predictions_match_saved": True,
                   "five_classes": True},
        "rows": rows,
        "means": r.groupby("scope").mean(numeric_only=True).to_dict(),
        "extended_predictions_sha256": sha(RUN_DIR / "extended_predictions.parquet"),
        "evidence_boundary": "same-source development sensitivity only; additional rows were context and their sessions influenced early stopping; not independent validation; not for M3 ranking",
    }
    (RUN_DIR / "extended_coverage.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", RUN_DIR / "extended_coverage.json")
